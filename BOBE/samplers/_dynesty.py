"""Dynesty nested sampler for BOBE surrogates."""

from __future__ import annotations

from typing import Any, Callable, Dict, Optional

import jax
import jax.numpy as jnp
import numpy as np
from dynesty import NestedSampler as StaticNestedSampler

from ..surrogate import Surrogate
from ..utils.core import is_cluster_environment, renormalise_log_weights
from ..utils.log import get_logger
from .base import NestedSampler

log = get_logger("sampler")


def _identity_prior(u):
    return u


class DynestySampler(NestedSampler):
    """Nested sampler backed by ``dynesty.NestedSampler`` in ``[0, 1]^ndim``.

    Parameters
    ----------
    nlive : int, optional
        Number of live points (defaults to BOBE's dimension-based scaling).
    dlogz : float, optional
        Log-evidence stopping tolerance. Default is ``0.05``.
    maxcall : int, optional
        Maximum log-likelihood calls (default ``5_000_000``).
    sample_method : str, optional
        Dynesty proposal method (default ``'rwalk'``).
    print_progress : bool, optional
        Show Dynesty progress bar (auto-disabled in non-TTY/cluster environments).
    smooth_infeasible : bool, optional
        Replace flat ``ClassifierGP`` infeasible plateaus with a smooth funnel
        toward the best GP point. Default is ``True``.
    max_nsamples_logz_err : int, optional
        Maximum number of equal-weighted posterior samples used to estimate
        GP-induced ``logZ`` uncertainty. Default is ``512``.
    dynesty_kwargs : dict
        Extra keyword arguments forwarded to ``dynesty.NestedSampler``.
    """

    name = "dynesty"

    def __init__(
        self,
        *,
        nlive: Optional[int] = None,
        dlogz: float = 0.05,
        maxcall: Optional[int] = int(5e6),
        sample_method: str = "rwalk",
        print_progress: bool = True,
        smooth_infeasible: bool = True,
        max_nsamples_logz_err: int = 512,
        include_noise: bool = False,
        **dynesty_kwargs,
    ) -> None:
        super().__init__(
            nlive=nlive,
            dlogz=dlogz,
            smooth_infeasible=smooth_infeasible,
            max_nsamples_logz_err=max_nsamples_logz_err,
            include_noise=include_noise,
        )
        self.maxcall = maxcall
        self.sample_method = sample_method
        self.print_progress = print_progress
        self.dynesty_kwargs = dynesty_kwargs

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
        eff_maxcall = self.maxcall
        show_progress = False if is_cluster_environment() else self.print_progress

        log.info("Running Nested Sampling using Dynesty...")
        sampler = StaticNestedSampler(
            jax.jit(loglike),
            _identity_prior,
            ndim=gp.ndim,
            blob=False,
            sample=self.sample_method,
            nlive=nlive,
            rstate=rng,
            **self.dynesty_kwargs,
        )
        sampler.run_nested(print_progress=show_progress, dlogz=dlogz, maxcall=eff_maxcall)

        res = sampler.results
        logl = np.asarray(res["logl"])
        ncall = int(np.sum(res["ncall"]))
        log.debug(f"Dynesty finished ({ncall} calls, max logl = {np.max(logl):.4f})")

        return {
            "x": np.asarray(res["samples"]),
            "logl": logl,
            "weights": renormalise_log_weights(res["logwt"]),
            "logz": res["logz"][-1],
            "logz_err": res["logzerr"][-1],
            "logvol": res["logvol"],
            "diagnostics": {"niter": int(res["niter"]), "ncall": ncall},
        }
