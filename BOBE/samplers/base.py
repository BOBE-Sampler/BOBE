"""Base classes and shared helpers for BOBE surrogate samplers.

All samplers operate purely in the GP unit hypercube ``[0, 1]^ndim``
(matching :class:`~BOBE.surrogate.Surrogate`).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
import math
import time
from typing import Any, Callable, Dict, Optional, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from ..surrogate import ClassifierMixin, Surrogate
from ..utils.core import renormalise_log_weights, resample_equal
from ..utils.log import get_logger
from ..utils.seed import get_new_jax_key, get_numpy_rng

log = get_logger("sampler")


# helper function taken from dynesty
def compute_integrals(logl, logvol, reweight=None, squared=False):
    """Trapezoidal nested-sampling evidence integral over ``(logl, logvol)``."""
    loglstar_pad = np.concatenate([[-1.0e300], logl])
    dlogvol = np.diff(logvol, prepend=0)
    logdvol = logvol - dlogvol + np.log1p(-np.exp(dlogvol))
    if squared:
        logdvol = 2 * logdvol
    saved_logwt = np.logaddexp(loglstar_pad[1:], loglstar_pad[:-1]) + logdvol + math.log(0.5)
    if reweight is not None:
        saved_logwt = saved_logwt + reweight
    return np.logaddexp.accumulate(saved_logwt)


def build_surrogate_loglike(
    gp: Surrogate,
    *,
    smooth_infeasible: bool = True,
) -> Callable[[jnp.ndarray], jnp.ndarray]:
    """Build a pure-JAX surrogate log-likelihood callable on ``[0, 1]^ndim``.

    Non-finite predictions are mapped to ``-inf``. When ``smooth_infeasible=True``
    on a fitted :class:`ClassifierMixin`, the constant ``minus_inf`` plateau in
    infeasible regions is replaced by a deterministic quadratic funnel toward
    the best GP training point (``minus_inf - scale * mean((u - u_anchor)**2)``),
    preserving ``logZ`` and the feasible posterior while avoiding plateau ties.
    """
    if not (smooth_infeasible and isinstance(gp, ClassifierMixin) and gp.use_clf):
        def _loglike(u):
            val = gp.predict_mean(u)
            return jnp.where(jnp.isfinite(val), val, -jnp.inf)

        return _loglike

    minus_inf = float(gp.minus_inf)
    scale = max(abs(minus_inf) * 0.1, 1.0)
    u_anchor = gp.train_x[int(jnp.argmax(gp.train_y))]

    def _smooth_loglike(u):
        raw = gp.predict_mean(u)
        dist_sq = jnp.mean((u - u_anchor) ** 2, axis=-1)
        val = jnp.where(raw <= minus_inf, minus_inf - scale * dist_sq, raw)
        return jnp.where(jnp.isfinite(val), val, -jnp.inf)

    return _smooth_loglike


def _compute_gp_logz_dict(
    gp: Surrogate,
    *,
    x: np.ndarray,
    logl: np.ndarray,
    eq_x: np.ndarray,
    mean_logz: float,
    dlogz_sampler: float,
    logz_err_method: str,
    logvol: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Compute ``logz_dict`` including GP-induced predictive uncertainty."""
    if logz_err_method not in ("mean_std", "integral"):
        raise ValueError(
            f"logz_err_method must be 'mean_std' or 'integral', got {logz_err_method!r}"
        )

    mean = float(mean_logz)
    logz_err = float(dlogz_sampler)

    if logz_err_method == "mean_std":
        n_std = min(512, len(eq_x))
        if n_std == 0:
            mean_gp_std = float("nan")
        else:
            gp_var = np.asarray(gp.predict_var(jnp.asarray(eq_x[:n_std])))
            mean_gp_std = float(np.mean(np.sqrt(np.clip(gp_var, 1e-12, None))))
        return {
            "mean": mean,
            "dlogz_sampler": logz_err,
            "upper": mean + mean_gp_std,
            "lower": mean - mean_gp_std,
            "var": mean_gp_std ** 2,
            "std": mean_gp_std,
        }

    if logvol is None:
        raise ValueError(
            "logz_err_method='integral' requires logvol, which is unavailable "
            "for this sampler configuration. Use logz_err_method='mean_std'."
        )

    var = np.asarray(jax.lax.map(gp.predict_var, jnp.asarray(x), batch_size=256))
    std = np.sqrt(np.clip(var, 1e-12, None))
    upper = compute_integrals(logl=logl + std, logvol=logvol)
    lower = compute_integrals(logl=logl - std, logvol=logvol)

    varintegrand = 2 * logl + np.log(np.clip(var, 1e-12, 1e12))
    log_var_delta = compute_integrals(logl=varintegrand, logvol=logvol, squared=True)[-1]
    var_logz = float(np.exp(np.clip(log_var_delta - 2 * mean, -100.0, 100.0)))
    return {
        "mean": mean,
        "dlogz_sampler": logz_err,
        "upper": float(upper[-1]),
        "lower": float(lower[-1]),
        "var": var_logz,
        "std": float(2.0 * np.sqrt(var_logz)),
    }


class NestedSampler(ABC):
    """Abstract base class for nested samplers operating on a :class:`Surrogate`.

    Subclasses implement :meth:`_sample` to return a raw dict containing
    ``x``, ``logl``, ``weights``, ``logz``, ``logz_err``, and optionally
    ``eq_x``, ``eq_logl``, ``logvol``, and ``diagnostics``. All common setup,
    timing, equal-weight resampling, GP ``logZ`` uncertainty estimation, and
    output assembly are handled by :meth:`run`.

    Parameters
    ----------
    nlive : int, optional
        Number of live points. When ``None``, scales with ``ndim`` as
        ``max(500, 40 * ndim)``.
    dlogz : float, optional
        Log-evidence stopping tolerance. Default is ``0.05``.
    logz_err_method : {'mean_std', 'integral'}, optional
        GP-induced ``logZ`` uncertainty estimator. Default is ``'mean_std'``.
    smooth_infeasible : bool, optional
        Replace flat ``ClassifierGP`` infeasible plateaus with a deterministic
        quadratic funnel toward the best GP training point. Default is ``True``.
    """

    name: str = "nested_sampler"

    def __init__(
        self,
        *,
        nlive: Optional[int] = None,
        dlogz: float = 0.05,
        logz_err_method: str = "mean_std",
        smooth_infeasible: bool = True,
    ) -> None:
        if dlogz <= 0.0:
            raise ValueError(f"dlogz must be > 0, got {dlogz}")
        if logz_err_method not in ("mean_std", "integral"):
            raise ValueError(
                f"logz_err_method must be 'mean_std' or 'integral', got {logz_err_method!r}"
            )
        self.nlive = nlive
        self.dlogz = float(dlogz)
        self.logz_err_method = logz_err_method
        self.smooth_infeasible = smooth_infeasible
        self.reset()

    def reset(self) -> None:
        """Clear cached nested-sampling outputs."""
        self.samples: Optional[Dict[str, Any]] = None
        self.logz: Optional[Dict[str, Any]] = None

    @abstractmethod
    def _sample(
        self,
        gp: Surrogate,
        loglike: Callable[[jnp.ndarray], jnp.ndarray],
        *,
        nlive: int,
        dlogz: float,
        rng: np.random.Generator,
        rng_key: jax.Array,
    ) -> Dict[str, Any]:
        """Backend-specific nested sampling in ``[0, 1]^ndim``."""
        ...

    def run(
        self,
        gp: Surrogate,
        *,
        rng=None,
        rng_key=None,
    ) -> Tuple[Dict[str, Any], Dict[str, Any], bool]:
        """Run nested sampling on ``gp`` in the unit cube ``[0, 1]^ndim``."""
        ndim = gp.ndim
        eff_nlive = int(self.nlive) if self.nlive is not None else max(500, 40 * ndim)
        eff_dlogz = self.dlogz

        np_rng = rng if rng is not None else get_numpy_rng()
        jax_key = rng_key if rng_key is not None else get_new_jax_key()
        loglike = build_surrogate_loglike(gp, smooth_infeasible=self.smooth_infeasible)

        start = time.time()
        raw = self._sample(
            gp,
            loglike,
            nlive=eff_nlive,
            dlogz=eff_dlogz,
            rng=np_rng,
            rng_key=jax_key,
        )
        runtime = time.time() - start

        x = raw["x"]
        logl = raw["logl"]
        weights = raw["weights"]
        mean_logz = float(raw["logz"])
        dlogz_sampler = float(raw["logz_err"])

        if "eq_x" in raw:
            eq_x, eq_logl = raw["eq_x"], raw["eq_logl"]
        else:
            eq_x, eq_logl = resample_equal(x, logl, weights=weights, rng=np_rng)

        success = bool(
            np.isfinite(mean_logz) and len(logl) > 0 and not np.all(logl == logl[0])
        )
        logz_dict = _compute_gp_logz_dict(
            gp,
            x=x,
            logl=logl,
            eq_x=eq_x,
            mean_logz=mean_logz,
            dlogz_sampler=dlogz_sampler,
            logz_err_method=self.logz_err_method,
            logvol=raw.get("logvol"),
        )

        sum_w2 = float(np.sum(weights ** 2))
        diagnostics = {
            "sampler": self.name,
            "runtime": runtime,
            "nlive": eff_nlive,
            "n_dead": len(logl),
            "ess": (1.0 / sum_w2) if (np.isfinite(sum_w2) and sum_w2 > 0.0) else 0.0,
            **raw.get("diagnostics", {}),
        }
        best_pt = eq_x[np.argmax(eq_logl)] if len(eq_logl) > 0 else x[np.argmax(logl)]
        samples_dict = {
            "x": x,
            "weights": weights,
            "logl": logl,
            "eq_x": eq_x,
            "eq_logl": eq_logl,
            "best": best_pt,
            "method": "nested",
            "diagnostics": diagnostics,
        }
        if success:
            self.samples = samples_dict
            self.logz = logz_dict
        return samples_dict, logz_dict, success


def _predict_mean_batched(gp: Surrogate, x: np.ndarray, batch_size: int = 1024) -> np.ndarray:
    """Evaluate ``gp.predict_mean`` over a 2D array in fixed-size chunks."""
    n = x.shape[0]
    if n <= batch_size:
        return np.asarray(gp.predict_mean(x))
    chunks = [
        np.asarray(gp.predict_mean(x[i : i + batch_size]))
        for i in range(0, n, batch_size)
    ]
    return np.concatenate(chunks, axis=0)


def _gp_structure_signature(gp: Surrogate) -> Tuple[Any, ...]:
    """Fingerprint GP hyperparameters, kernel rotation, and classifier activation."""
    kernel = getattr(gp, "kernel", None)
    if kernel is None:
        kernel_sig = None
    else:
        ls = getattr(kernel, "lengthscales", None)
        kv = getattr(kernel, "kernel_variance", None)
        noise = getattr(kernel, "noise", None)
        kernel_sig = (
            None if ls is None else tuple(np.asarray(ls).ravel().tolist()),
            None if kv is None else float(kv),
            None if noise is None else float(noise),
        )
    rot = getattr(gp, "kernel_rotation", None)
    rot_count = getattr(rot, "update_count", 0) if rot is not None else 0
    use_clf = bool(getattr(gp, "use_clf", False))
    return (gp.ndim, kernel_sig, rot_count, use_clf)


class MCMCSampler(ABC):
    """Abstract base class for MCMC samplers operating on a :class:`Surrogate`.

    Subclasses implement :meth:`_sample` to draw fresh unit-cube posterior
    samples from ``exp(gp.predict_mean(x) / temp)``. When ``reweight=True``,
    :meth:`run` caches the latest flat chain internally and attempts importance
    reweighting against the updated surrogate, falling back to fresh sampling
    whenever the effective sample size, consecutive-reweight cap, or
    ``resample_on_refit`` structure check requires it.

    Parameters
    ----------
    temp : float, optional
        Sampling temperature (``log p(x) = gp.predict_mean(x) / temp``).
        Default is ``1.0``.
    reweight : bool, optional
        If ``True``, try importance-reweighting cached chains instead of
        running fresh MCMC every step. Default is ``False``.
    ess_threshold : float, optional
        Minimum relative Kish effective sample size (``ESS / N`` in ``(0, 1]``)
        required to accept reweighted samples. Default is ``0.5``.
    min_ess : int, optional
        Optional absolute Kish ESS floor. Overrides ``min_ess_floor`` passed to
        :meth:`run`. Default is ``None``.
    max_reweight_steps : int, optional
        Maximum consecutive reweighting steps before forcing a fresh MCMC run.
        Set to ``None`` for no cap. Default is ``2``.
    resample_on_refit : bool, optional
        Force fresh sampling when GP hyperparameters, kernel rotation, or
        classifier activation change between calls. Default is ``True``.
    """

    name: str = "mcmc_sampler"

    def __init__(
        self,
        *,
        temp: float = 1.0,
        reweight: bool = False,
        ess_threshold: float = 0.5,
        min_ess: Optional[int] = None,
        max_reweight_steps: Optional[int] = 2,
        resample_on_refit: bool = True,
    ) -> None:
        if temp <= 0.0:
            raise ValueError(f"temp must be > 0, got {temp}")
        if not (0.0 < ess_threshold <= 1.0):
            raise ValueError(f"ess_threshold must be in (0, 1], got {ess_threshold}")
        if min_ess is not None and min_ess < 1:
            raise ValueError(f"min_ess must be >= 1 or None, got {min_ess}")
        if max_reweight_steps is not None and max_reweight_steps < 1:
            raise ValueError(
                f"max_reweight_steps must be >= 1 or None, got {max_reweight_steps}"
            )
        self.temp = float(temp)
        self.reweight = bool(reweight)
        self.ess_threshold = float(ess_threshold)
        self.min_ess = None if min_ess is None else int(min_ess)
        self.max_reweight_steps = (
            None if max_reweight_steps is None else int(max_reweight_steps)
        )
        self.resample_on_refit = bool(resample_on_refit)
        self.reset()

    def reset(self) -> None:
        """Clear cached chains and call/reweight counters."""
        self.samples: Optional[Dict[str, Any]] = None
        self._last_gp_sig: Optional[Tuple[Any, ...]] = None
        self.fresh_calls: int = 0
        self.reweight_hits: int = 0

    def seed_samples(
        self,
        x: np.ndarray,
        logp: np.ndarray,
        *,
        gp: Optional[Surrogate] = None,
        proposal_temp: float = 1.0,
        method: str = "external",
    ) -> Dict[str, Any]:
        """Seed the reweighting cache with externally drawn equal-weighted samples."""
        n = x.shape[0]
        samples: Dict[str, Any] = {
            "x": x,
            "logp": logp,
            "weights": np.full(n, 1.0 / n) if n > 0 else np.empty(0),
            "proposal_logp": logp / proposal_temp,
            "ess": float(n),
            "ess_fraction": 1.0 if n > 0 else 0.0,
            "n_reweights": 0,
            "reweighted": False,
            "method": method,
        }
        if n > 0:
            samples["best"] = x[int(np.argmax(logp))]
        self.samples = samples
        self._last_gp_sig = _gp_structure_signature(gp) if gp is not None else None
        return samples

    def resolve_settings(self, ndim: int) -> Dict[str, Any]:
        """Return resolved dimension-dependent sampler settings for ``ndim``."""
        del ndim
        return {}

    @abstractmethod
    def _sample(
        self,
        gp: Surrogate,
        *,
        rng: np.random.Generator,
        rng_key: jax.Array,
        flat: bool = True,
        num_samples: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Backend-specific fresh MCMC sampling in ``[0, 1]^ndim``."""
        ...

    def reweight_samples(
        self,
        gp: Surrogate,
        prev_samples: Optional[Dict[str, Any]] = None,
        *,
        min_ess_floor: Optional[int] = None,
    ) -> Optional[Dict[str, Any]]:
        """Attempt importance reweighting of ``prev_samples`` (or cached samples) under ``gp``.

        Returns an updated ``samples_dict`` with normalized ``weights`` if all
        acceptance criteria pass, or ``None`` if fresh sampling is needed.
        """
        src = self.samples if prev_samples is None else prev_samples
        if not src or "x" not in src:
            return None

        n_reweights = int(src.get("n_reweights", 0))
        if self.max_reweight_steps is not None and n_reweights >= self.max_reweight_steps:
            log.debug(
                f"Reweighting skipped: reached max_reweight_steps ({self.max_reweight_steps})"
            )
            return None

        x = src["x"]
        if x.ndim != 2 or x.shape[0] == 0 or x.shape[1] != gp.ndim:
            return None

        proposal_logp = src.get("proposal_logp", src.get("logp"))
        if proposal_logp is None or proposal_logp.shape != (x.shape[0],):
            return None

        n = x.shape[0]
        logp_new = _predict_mean_batched(gp, x)

        valid = np.isfinite(logp_new) & np.isfinite(proposal_logp)
        if isinstance(gp, ClassifierMixin) and gp.use_clf:
            minus_inf = float(gp.minus_inf)
            valid &= (proposal_logp > minus_inf / self.temp) & (logp_new > minus_inf)
        if not np.any(valid):
            log.debug("Reweighting rejected: no valid samples under updated GP.")
            return None

        log_w = np.full(n, -np.inf)
        log_w[valid] = (logp_new[valid] / self.temp) - proposal_logp[valid]
        weights = renormalise_log_weights(log_w)
        if not np.all(np.isfinite(weights)):
            log.debug("Reweighting rejected: non-finite importance weights.")
            return None

        sum_w2 = float(np.sum(weights ** 2))
        if not np.isfinite(sum_w2) or sum_w2 <= 0.0:
            return None
        ess = 1.0 / sum_w2
        ess_fraction = ess / n

        if ess_fraction < self.ess_threshold:
            log.info(
                f"Reweighting rejected: ESS/N = {ess_fraction:.3f} < {self.ess_threshold:.3f} "
                f"(ESS = {ess:.1f}/{n})"
            )
            return None

        eff_min_ess = self.min_ess if self.min_ess is not None else min_ess_floor
        if eff_min_ess is not None and ess < eff_min_ess:
            log.info(
                f"Reweighting rejected: ESS = {ess:.1f} < min_ess = {eff_min_ess}"
            )
            return None

        # NOTE: A max_peak_shift guard (checking if gp.train_y peak rose sharply
        # above max(logp_new) due to a newly discovered mode outside the proposal's
        # support) can be added here if needed in a future change.

        best_idx = int(np.argmax(logp_new))
        new_n_reweights = n_reweights + 1
        cap_str = str(self.max_reweight_steps) if self.max_reweight_steps is not None else "inf"
        log.info(
            f"Reweighted MC chain ({new_n_reweights}/{cap_str}): "
            f"ESS = {ess:.1f}/{n} ({ess_fraction:.1%}), max logl = {float(logp_new[best_idx]):.4f}"
        )
        return {
            "x": x,
            "logp": logp_new,
            "weights": weights,
            "proposal_logp": proposal_logp,
            "best": x[best_idx],
            "ess": ess,
            "ess_fraction": ess_fraction,
            "n_reweights": new_n_reweights,
            "reweighted": True,
            "method": src.get("method", "MCMC"),
        }

    def run(
        self,
        gp: Surrogate,
        *,
        force_resample: bool = False,
        min_ess_floor: Optional[int] = None,
        rng=None,
        rng_key=None,
        flat: bool = True,
        num_samples: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Sample ``gp`` in ``[0, 1]^ndim``, optionally reweighting cached samples."""
        gp_sig = _gp_structure_signature(gp)
        structure_changed = (
            self._last_gp_sig is not None and gp_sig != self._last_gp_sig
        )
        if (
            flat
            and self.reweight
            and not force_resample
            and self.samples is not None
            and not (self.resample_on_refit and structure_changed)
        ):
            reweighted = self.reweight_samples(
                gp, self.samples, min_ess_floor=min_ess_floor
            )
            if reweighted is not None:
                self.samples = reweighted
                self._last_gp_sig = gp_sig
                self.reweight_hits += 1
                return reweighted

        np_rng = rng if rng is not None else get_numpy_rng()
        jax_key = rng_key if rng_key is not None else get_new_jax_key()
        res = self._sample(
            gp,
            rng=np_rng,
            rng_key=jax_key,
            flat=flat,
            num_samples=num_samples,
        )
        self.fresh_calls += 1

        if flat:
            x = res["x"]
            logp = res["logp"]
            valid = np.all(np.isfinite(x), axis=1) & np.isfinite(logp)
            if not np.all(valid):
                n_bad = int(np.sum(~valid))
                log.warning(
                    f"Filtered {n_bad} non-finite samples from MC chain "
                    f"({n_bad / len(x) * 100:.1f}%)"
                )
                x = x[valid]
                logp = logp[valid]
            n = x.shape[0]
            res["x"] = x
            res["logp"] = logp
            res["weights"] = np.full(n, 1.0 / n) if n > 0 else np.empty(0)
            res["proposal_logp"] = logp / self.temp
            res["ess"] = float(n)
            res["ess_fraction"] = 1.0 if n > 0 else 0.0
            if n > 0:
                res["best"] = x[int(np.argmax(logp))]

        res["n_reweights"] = 0
        res["reweighted"] = False
        if flat:
            self.samples = res
            self._last_gp_sig = gp_sig
        return res
