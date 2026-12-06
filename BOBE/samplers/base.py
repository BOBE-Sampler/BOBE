"""Base class and shared helpers for BOBE nested samplers.

All nested samplers operate purely in the GP unit hypercube ``[0, 1]^ndim``
(matching :class:`~BOBE.surrogate.Surrogate` and :func:`sample_GP_NUTS`) and
return BOBE's standard ``(samples_dict, logz_dict, success)`` 3-tuple.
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
from ..utils.core import resample_equal
from ..utils.seed import get_new_jax_key, get_numpy_rng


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
        Number of live points. When ``None``, scales with ``ndim`` and ``mode``
        (``max(100, min(500, 20 * ndim))`` for ``'acq'``, ``max(500, 40 * ndim)``
        otherwise).
    dlogz : float, optional
        Log-evidence stopping tolerance (defaults to ``0.1`` for ``'acq'`` and
        ``0.025`` otherwise).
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
        dlogz: Optional[float] = None,
        logz_err_method: str = "mean_std",
        smooth_infeasible: bool = True,
    ) -> None:
        if logz_err_method not in ("mean_std", "integral"):
            raise ValueError(
                f"logz_err_method must be 'mean_std' or 'integral', got {logz_err_method!r}"
            )
        self.nlive = nlive
        self.dlogz = dlogz
        self.logz_err_method = logz_err_method
        self.smooth_infeasible = smooth_infeasible

    @abstractmethod
    def _sample(
        self,
        gp: Surrogate,
        loglike: Callable[[jnp.ndarray], jnp.ndarray],
        *,
        nlive: int,
        dlogz: float,
        mode: str,
        rng: np.random.Generator,
        rng_key: jax.Array,
    ) -> Dict[str, Any]:
        """Backend-specific nested sampling in ``[0, 1]^ndim``."""
        ...

    def run(
        self,
        gp: Surrogate,
        *,
        mode: str = "conv",
        rng=None,
        rng_key=None,
        dlogz: Optional[float] = None,
        nlive: Optional[int] = None,
    ) -> Tuple[Dict[str, Any], Dict[str, Any], bool]:
        """Run nested sampling on ``gp`` in the unit cube ``[0, 1]^ndim``."""
        ndim = gp.ndim

        if nlive is not None:
            eff_nlive = int(nlive)
        elif self.nlive is not None:
            eff_nlive = int(self.nlive)
        else:
            eff_nlive = max(100, min(500, 20 * ndim)) if mode == "acq" else max(500, 40 * ndim)

        if dlogz is not None:
            eff_dlogz = float(dlogz)
        elif self.dlogz is not None:
            eff_dlogz = float(self.dlogz)
        else:
            eff_dlogz = 0.1 if mode == "acq" else 0.025

        np_rng = rng if rng is not None else get_numpy_rng()
        jax_key = rng_key if rng_key is not None else get_new_jax_key()
        loglike = build_surrogate_loglike(gp, smooth_infeasible=self.smooth_infeasible)

        start = time.time()
        raw = self._sample(
            gp,
            loglike,
            nlive=eff_nlive,
            dlogz=eff_dlogz,
            mode=mode,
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
        return samples_dict, logz_dict, success
