"""Nessai (normalising-flow nested sampling) for BOBE surrogates.

Always evaluates the GP surrogate using JIT-compiled, padded fixed-size JAX
batches so XLA compiles at most two shapes: single-point ``(D,)`` and one
batch shape ``(n_batch, D)``.
"""

from __future__ import annotations

import logging
import tempfile
from typing import Any, Callable, Dict, Optional

import jax
import jax.numpy as jnp
import numpy as np

from ..surrogate import Surrogate
from ..utils.core import renormalise_log_weights
from ..utils.log import get_logger
from .base import NestedSampler

log = get_logger("sampler")


class NessaiSampler(NestedSampler):
    """Nested sampler backed by ``nessai.flowsampler.FlowSampler`` in ``[0, 1]^ndim``.

    Requires ``ndim >= 2``.

    Parameters
    ----------
    nlive : int, optional
        Number of live points (defaults to BOBE's dimension-based scaling).
    dlogz : float, optional
        Stopping criterion forwarded as ``stopping`` to ``FlowSampler``.
        Default is ``0.05``.
    n_batch : int, optional
        Fixed padded batch size for JIT-compiled JAX evaluation (default ``512``).
    importance_nested_sampler : bool, optional
        Use nessai's importance nested sampler (i-nessai). Default is ``False``.
    smooth_infeasible : bool, optional
        Replace flat ``ClassifierGP`` infeasible plateaus with a smooth funnel
        toward the best GP point. Default is ``True``.
    max_nsamples_logz_err : int, optional
        Maximum number of equal-weighted posterior samples used to estimate
        GP-induced ``logZ`` uncertainty. Default is ``512``.
    seed : int, optional
        RNG seed forwarded to nessai (defaults to a draw from ``rng``).
    flow_kwargs : dict
        Extra keyword arguments forwarded to ``FlowSampler``.
    """

    name = "nessai"

    def __init__(
        self,
        *,
        nlive: Optional[int] = None,
        dlogz: float = 0.05,
        n_batch: int = 512,
        importance_nested_sampler: bool = False,
        smooth_infeasible: bool = True,
        max_nsamples_logz_err: int = 512,
        include_noise: bool = False,
        seed: Optional[int] = None,
        **flow_kwargs,
    ) -> None:
        super().__init__(
            nlive=nlive,
            dlogz=dlogz,
            smooth_infeasible=smooth_infeasible,
            max_nsamples_logz_err=max_nsamples_logz_err,
            include_noise=include_noise,
        )
        try:
            from nessai.flowsampler import FlowSampler  # type: ignore
            from nessai.model import Model  # type: ignore
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "NessaiSampler requires nessai. Install with "
                "`pip install 'BOBE[samplers]'`."
            ) from exc
        self._FlowSampler = FlowSampler
        self._Model = Model
        self.n_batch = int(n_batch)
        self.importance_nested_sampler = importance_nested_sampler
        self.seed = seed
        self.flow_kwargs = flow_kwargs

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
        del rng_key
        FlowSampler = self._FlowSampler
        Model = self._Model

        ndim = gp.ndim
        if ndim < 2:
            raise ValueError(f"NessaiSampler requires ndim >= 2 (got ndim={ndim}).")

        eff_seed = (
            int(self.seed)
            if self.seed is not None
            else int(rng.integers(0, 2**31 - 1))
        )
        log.info(
            f"Running Nested Sampling using Nessai "
            f"(nlive={nlive}, stopping={dlogz}, "
            f"ins={self.importance_nested_sampler}, n_batch={self.n_batch})..."
        )
        logging.getLogger("nessai").setLevel(logging.ERROR)

        cube_names = [f"u{i}" for i in range(ndim)]
        bounds = {c: [0.0, 1.0] for c in cube_names}
        chunk = self.n_batch
        eval_jit = jax.jit(loglike)

        def _evaluate_cube(u: np.ndarray) -> np.ndarray:
            n = u.shape[0]
            if n == 0:
                return np.empty(0)
            if n == 1:
                return np.array([float(eval_jit(jnp.asarray(u[0])))])
            out = np.empty(n)
            for start_i in range(0, n, chunk):
                sub = u[start_i : start_i + chunk]
                m = sub.shape[0]
                if m < chunk:
                    padded = np.concatenate([sub, np.repeat(sub[-1:], chunk - m, axis=0)], axis=0)
                    out[start_i : start_i + m] = np.asarray(eval_jit(jnp.asarray(padded)))[:m]
                else:
                    out[start_i : start_i + m] = np.asarray(eval_jit(jnp.asarray(sub)))
            return out

        class _GPModel(Model):
            def __init__(self) -> None:
                self.names = cube_names
                self.bounds = bounds

            def log_prior(self, x):
                return np.where(self.in_bounds(x), 0.0, -np.inf)

            def log_likelihood(self, x):
                scalar = np.ndim(x) == 0
                x_arr = np.atleast_1d(x)
                vals = _evaluate_cube(np.column_stack([x_arr[c] for c in cube_names]))
                return float(vals[0]) if scalar else vals

        extra_kwargs = dict(self.flow_kwargs)
        extra_kwargs.setdefault("stopping", dlogz)
        if not self.importance_nested_sampler:
            extra_kwargs.setdefault("nlive", nlive)

        with tempfile.TemporaryDirectory(prefix="bobe_nessai_") as out_dir:
            sampler = FlowSampler(
                _GPModel(),
                output=out_dir,
                importance_nested_sampler=self.importance_nested_sampler,
                resume=False,
                seed=eff_seed,
                plot=False,
                checkpointing=False,
                signal_handling=False,
                **extra_kwargs,
            )
            sampler.run(plot=False, save=False)

            posterior = sampler.posterior_samples
            eq_x = np.column_stack([posterior[c] for c in cube_names])
            eq_logl = np.asarray(posterior["logL"])
            # Shuffle posterior draws (nessai orders them by logL) so subsets are unbiased
            perm = rng.permutation(len(eq_x))
            eq_x, eq_logl = eq_x[perm], eq_logl[perm]

            nested = getattr(sampler, "nested_samples", None)
            ns = getattr(sampler, "ns", None)
            ns_state = getattr(ns, "state", None)

            logvol = None
            x, logl = eq_x, eq_logl
            weights = np.full(len(eq_x), 1.0 / max(len(eq_x), 1))
            if nested is not None and len(nested) > 0:
                log_pw = getattr(ns_state, "log_posterior_weights", None)
                if log_pw is not None and len(log_pw) == len(nested):
                    x = np.column_stack([nested[c] for c in cube_names])
                    logl = np.asarray(nested["logL"])
                    weights = renormalise_log_weights(np.asarray(log_pw))
                elif "logW" in nested.dtype.names:
                    x = np.column_stack([nested[c] for c in cube_names])
                    logl = np.asarray(nested["logL"])
                    weights = renormalise_log_weights(np.asarray(nested["logW"]))
                raw_vols = getattr(ns_state, "log_vols", None)
                if raw_vols is not None and len(raw_vols) == len(x):
                    logvol = np.asarray(raw_vols)

            logz = sampler.log_evidence
            logz_err = sampler.log_evidence_error
            niter = getattr(ns, "iteration", None)
            ncall = getattr(ns, "total_likelihood_evaluations", None)

        log.debug(
            f"Nessai finished (ncall={ncall}, "
            f"max logl = {float(np.max(logl)) if len(logl) else float('nan'):.4f})"
        )

        diagnostics: Dict[str, Any] = {}
        if niter is not None:
            diagnostics["niter"] = int(niter)
        if ncall is not None:
            diagnostics["ncall"] = int(ncall)

        return {
            "x": x,
            "logl": logl,
            "weights": weights,
            "eq_x": eq_x,
            "eq_logl": eq_logl,
            "logz": logz,
            "logz_err": logz_err,
            "logvol": logvol,
            "diagnostics": diagnostics,
        }
