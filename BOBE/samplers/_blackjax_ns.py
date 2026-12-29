"""BlackJAX nested slice sampling (``blackjax.ns.nss``) for BOBE surrogates.

The entire nested-sampling step is JIT-compiled and vectorised over
``num_delete`` particles per iteration via JAX.
"""

from __future__ import annotations

import time
from typing import Any, Callable, Dict, Optional

import jax
import jax.numpy as jnp
import numpy as np

from ..surrogate import Surrogate
from ..utils.log import get_logger
from .base import NestedSampler

log = get_logger("sampler")


class BlackjaxNSSampler(NestedSampler):
    """Nested sampler backed by ``blackjax.ns.nss`` (nested slice sampling).

    Parameters
    ----------
    nlive : int, optional
        Number of live points (default ``1500``; pass ``None`` for dimension-based
        scaling).
    num_delete : int, optional
        Particles replaced per iteration (JAX vmap batch size). Defaults to
        ``max(1, int(nlive * delete_fraction))``.
    delete_fraction : float, optional
        Fraction of ``nlive`` replaced per iteration when ``num_delete`` is
        ``None``. Default is ``0.25``.
    num_inner_steps : int, optional
        Slice steps per replacement particle. Defaults to ``max(20, 3 * ndim)``.
    dlogz : float, optional
        Stopping tolerance in nats of remaining log-evidence. Default is ``0.05``.
    max_iterations : int, optional
        Hard cap on nested-sampling iterations. Default is ``100_000``.
    n_evidence_draws : int, optional
        Stochastic ``log dX`` realisations for ``logZ`` and ``dlogz_sampler``.
        Default is ``100``.
    smooth_infeasible : bool, optional
        Replace flat ``ClassifierGP`` infeasible plateaus with a smooth funnel
        toward the best GP point. Default is ``True``.
    max_nsamples_logz_err : int, optional
        Maximum number of equal-weighted posterior samples used to estimate
        GP-induced ``logZ`` uncertainty. Default is ``512``.
    seed : int, optional
        Fixed JAX PRNG seed (overrides ``rng_key`` passed to :meth:`run` when set).
    """

    name = "blackjax_ns"

    def __init__(
        self,
        *,
        nlive: Optional[int] = 1500,
        num_delete: Optional[int] = None,
        delete_fraction: float = 0.25,
        num_inner_steps: Optional[int] = None,
        dlogz: float = 0.05,
        max_iterations: int = 100_000,
        n_evidence_draws: int = 100,
        smooth_infeasible: bool = True,
        max_nsamples_logz_err: int = 512,
        include_noise: bool = False,
        seed: Optional[int] = None,
    ) -> None:
        super().__init__(
            nlive=nlive,
            dlogz=dlogz,
            smooth_infeasible=smooth_infeasible,
            max_nsamples_logz_err=max_nsamples_logz_err,
            include_noise=include_noise,
        )
        try:
            import blackjax.ns.nss as nss
            from blackjax.ns import utils as ns_utils
            from blackjax.ns.base import NSInfo, NSState
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "BlackjaxNSSampler requires blackjax >= 1.6 with the `ns` module. "
                "Install with `pip install 'BOBE[samplers]'` (or `pip install 'blackjax>=1.6.0'`)."
            ) from exc
        self._nss = nss
        self._ns_utils = ns_utils
        self._NSInfo = NSInfo
        self._NSState = NSState
        self.num_delete = num_delete
        self.delete_fraction = delete_fraction
        self.num_inner_steps = num_inner_steps
        self.max_iterations = max_iterations
        self.n_evidence_draws = n_evidence_draws
        self.seed = seed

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
        del rng
        nss = self._nss
        ns_utils = self._ns_utils
        NSInfo = self._NSInfo
        NSState = self._NSState

        ndim = gp.ndim
        eff_num_delete = (
            int(self.num_delete)
            if self.num_delete is not None
            else max(1, int(nlive * self.delete_fraction))
        )
        if eff_num_delete >= nlive:
            raise ValueError(f"num_delete ({eff_num_delete}) must be < nlive ({nlive}).")
        eff_inner_steps = (
            int(self.num_inner_steps)
            if self.num_inner_steps is not None
            else max(20, 3 * ndim)
        )
        key = jax.random.PRNGKey(self.seed) if self.seed is not None else rng_key

        log.info(
            f"Running Nested Sampling using BlackJAX NSS "
            f"(nlive={nlive}, num_delete={eff_num_delete}, "
            f"num_inner_steps={eff_inner_steps}, dlogz={dlogz})..."
        )

        def logprior_fn(u):
            return jnp.where(jnp.all((u >= 0.0) & (u <= 1.0)), 0.0, -jnp.inf)

        algorithm = nss.as_top_level_api(
            logprior_fn=logprior_fn,
            loglikelihood_fn=loglike,
            num_inner_steps=eff_inner_steps,
            num_delete=eff_num_delete,
        )

        key, init_key = jax.random.split(key)
        state = algorithm.init(jax.random.uniform(init_key, (nlive, ndim)))

        @jax.jit
        def step_and_stats(step_key, st):
            new_st, info = algorithm.step(step_key, st)
            evals = jnp.sum(
                info.update_info.num_expansions + info.update_info.num_shrink + 2
            )
            return new_st, info.particles, evals

        dead = []
        iterations = 0
        ncall = nlive
        compile_and_first_step = 0.0

        while iterations < self.max_iterations:
            key, step_key = jax.random.split(key)
            t0 = time.time() if iterations == 0 else 0.0
            state, dead_particles, step_evals = step_and_stats(step_key, state)
            if iterations == 0:
                compile_and_first_step = time.time() - t0
            dead.append(NSInfo(dead_particles, None))
            ncall += int(step_evals)
            iterations += 1

            log_z = float(state.integrator.logZ)
            log_z_live = float(state.integrator.logZ_live)
            if not np.isfinite(log_z_live):
                break
            if np.isfinite(log_z) and (np.logaddexp(log_z, log_z_live) - log_z) < dlogz:
                break

        final = ns_utils.finalise(NSState(state.particles), dead, update_info=False)
        sort_idx = jnp.argsort(final.particles.loglikelihood)
        final_sorted = jax.tree.map(lambda x: x[sort_idx], final)

        key, weight_key = jax.random.split(key)
        logX_draws, logdX_draws = ns_utils.logX(
            weight_key, final_sorted, shape=self.n_evidence_draws
        )
        logl_jax = final_sorted.particles.loglikelihood
        log_w = logdX_draws + logl_jax[:, None]
        log_z_draws = jax.scipy.special.logsumexp(log_w, axis=0)
        mean_log_w = jax.scipy.special.logsumexp(log_w, axis=-1)
        weights = np.asarray(
            jnp.exp(mean_log_w - jax.scipy.special.logsumexp(mean_log_w))
        )
        logl = np.asarray(logl_jax)

        log.debug(
            f"BlackJAX NSS finished ({iterations} iters, ~{ncall} evals, "
            f"max logl = {float(np.max(logl)):.4f})"
        )

        return {
            "x": np.asarray(final_sorted.particles.position),
            "logl": logl,
            "weights": weights,
            "logz": float(jnp.mean(log_z_draws)),
            "logz_err": float(jnp.std(log_z_draws)) if log_z_draws.size > 1 else 0.0,
            "logvol": np.asarray(jnp.mean(logX_draws, axis=1)),
            "diagnostics": {
                "compile_and_first_step_time": compile_and_first_step,
                "num_delete": eff_num_delete,
                "num_inner_steps": eff_inner_steps,
                "niter": iterations,
                "ncall": ncall,
            },
        }
