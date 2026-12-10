"""NumPyro NUTS (Hamiltonian Monte Carlo) sampler for BOBE surrogates."""

from __future__ import annotations

from typing import Any, Dict, Optional

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS
from numpyro.infer.initialization import init_to_value

from ..surrogate import Surrogate
from ..utils.core import get_R
from ..utils.log import get_logger
from .base import MCMCSampler

log = get_logger("sampler")


class NUTSSampler(MCMCSampler):
    """MCMC sampler backed by NumPyro's No-U-Turn Sampler (NUTS).

    Parameters
    ----------
    warmup_steps : int, optional
        Number of NUTS warmup steps per chain. When ``None``, scales with
        ``ndim`` (``256`` for ``ndim <= 6``, ``512`` otherwise).
    num_samples : int, optional
        Number of NUTS post-warmup steps per chain (before thinning). When
        ``None``, scales with ``ndim`` (``min(5000, max(512, int(4096 * ndim / 20)))``).
    thinning : int, optional
        Thinning factor applied to NUTS chains. Default is ``4``.
    num_chains : int, optional
        Number of parallel chains. Default is ``4``.
    dense_mass : bool, optional
        Use a dense mass matrix during NUTS adaptation. Default is ``True``.
    max_tree_depth : int, optional
        Maximum NUTS binary tree depth. Default is ``6``.
    temp : float, optional
        Sampling temperature. Default is ``1.0``.
    reweight : bool, optional
        If ``True``, importance-reweight previous chains instead of running
        fresh NUTS at every BO step. Default is ``False``.
    ess_threshold : float, optional
        Minimum relative Kish ESS (``ESS / N``) to accept reweighted samples.
        Default is ``0.5``.
    min_ess : int, optional
        Optional absolute Kish ESS floor. Default is ``None``.
    max_reweight_steps : int, optional
        Maximum consecutive reweighting steps before forcing fresh NUTS.
        Default is ``2``.
    resample_on_refit : bool, optional
        Force fresh NUTS after GP hyperparameter refit, kernel rotation
        update, or classifier activation. Default is ``True``.
    """

    name = "nuts"

    def __init__(
        self,
        *,
        warmup_steps: Optional[int] = None,
        num_samples: Optional[int] = None,
        thinning: int = 4,
        num_chains: int = 4,
        dense_mass: bool = True,
        max_tree_depth: int = 6,
        temp: float = 1.0,
        reweight: bool = False,
        ess_threshold: float = 0.5,
        min_ess: Optional[int] = None,
        max_reweight_steps: Optional[int] = 2,
        resample_on_refit: bool = True,
    ) -> None:
        super().__init__(
            temp=temp,
            reweight=reweight,
            ess_threshold=ess_threshold,
            min_ess=min_ess,
            max_reweight_steps=max_reweight_steps,
            resample_on_refit=resample_on_refit,
        )
        if warmup_steps is not None and warmup_steps < 1:
            raise ValueError(f"warmup_steps must be >= 1 or None, got {warmup_steps}")
        if num_samples is not None and num_samples < 1:
            raise ValueError(f"num_samples must be >= 1 or None, got {num_samples}")
        if thinning < 1:
            raise ValueError(f"thinning must be >= 1, got {thinning}")
        if num_chains < 1:
            raise ValueError(f"num_chains must be >= 1, got {num_chains}")
        if max_tree_depth < 1:
            raise ValueError(f"max_tree_depth must be >= 1, got {max_tree_depth}")

        self.warmup_steps = None if warmup_steps is None else int(warmup_steps)
        self.num_samples = None if num_samples is None else int(num_samples)
        self.thinning = int(thinning)
        self.num_chains = int(num_chains)
        self.dense_mass = bool(dense_mass)
        self.max_tree_depth = int(max_tree_depth)

    def resolve_settings(self, ndim: int) -> Dict[str, int]:
        """Resolve NUTS settings for ``ndim``."""
        return {
            "warmup_steps": (
                self.warmup_steps
                if self.warmup_steps is not None
                else (256 if ndim <= 6 else 512)
            ),
            "num_samples": (
                self.num_samples
                if self.num_samples is not None
                else min(5000, max(512, int(4096 * (ndim / 20))))
            ),
            "num_chains": self.num_chains,
        }

    def _sample(
        self,
        gp: Surrogate,
        *,
        rng: np.random.Generator,
        rng_key: jax.Array,
        flat: bool = True,
        num_samples: Optional[int] = None,
    ) -> Dict[str, Any]:
        
        ndim = gp.ndim
        cfg = self.resolve_settings(ndim)
        eff_warmup = cfg["warmup_steps"]
        eff_samples = int(num_samples) if num_samples is not None else cfg["num_samples"]
        eff_chains = cfg["num_chains"]
        thinning = self.thinning
        dense_mass = self.dense_mass
        max_tree_depth = self.max_tree_depth
        temp = self.temp

        def model():
            x = numpyro.sample(
                "x", dist.Uniform(low=jnp.zeros(ndim), high=jnp.ones(ndim))
            )
            mean = gp.predict_mean(x)
            numpyro.factor("y", mean / temp)
            numpyro.deterministic("logp", mean)

        @jax.jit
        def run_single_chain(key, init_x):
            kernel = NUTS(
                model,
                dense_mass=dense_mass,
                max_tree_depth=max_tree_depth,
                init_strategy=init_to_value(values={"x": init_x}),
            )
            mcmc = MCMC(
                kernel,
                num_warmup=eff_warmup,
                num_samples=eff_samples,
                num_chains=1,
                progress_bar=False,
                thinning=thinning,
            )
            mcmc.run(key)
            samples = mcmc.get_samples()
            return samples["x"], samples["logp"]

        num_devices = jax.device_count()
        rng_keys = jax.random.split(rng_key, eff_chains)

        if eff_chains == 1:
            inits = jnp.array([gp.get_random_point(rng=rng,nstd=5)])
        else:
            inits = jnp.vstack(
                [gp.get_random_point(rng=rng,nstd=5) for _ in range(eff_chains - 1)]
                + [gp.train_x[jnp.argmax(gp.train_y)]]
            )

        log.debug(
            f"Running NUTS with {eff_chains} chains on {num_devices} devices "
            f"(warmup={eff_warmup}, num_samples={eff_samples}, thinning={thinning})."
        )

        if num_devices == 1 or eff_chains == 1:
            chains_x, chains_logp = zip(
                *(run_single_chain(rng_keys[i], inits[i]) for i in range(eff_chains))
            )
            chains_x = jnp.stack(chains_x, axis=0)
            chains_logp = jnp.stack(chains_logp, axis=0)
        elif num_devices >= eff_chains:
            chains_x, chains_logp = jax.pmap(run_single_chain)(rng_keys, inits)
        else:
            pmapped = jax.pmap(run_single_chain)
            chunks = [
                pmapped(rng_keys[i : i + num_devices], inits[i : i + num_devices])
                for i in range(0, eff_chains, num_devices)
            ]
            chains_x = jnp.concatenate([c[0] for c in chunks], axis=0)
            chains_logp = jnp.concatenate([c[1] for c in chunks], axis=0)

        chains_x_np = np.asarray(chains_x)
        chains_logp_np = np.asarray(chains_logp)
        r_hat = get_R(chains_x_np)

        flat_x = chains_x_np.reshape(-1, ndim)
        flat_logp = chains_logp_np.reshape(-1)
        best_pt = flat_x[int(np.argmax(flat_logp))]

        log.info(
            f"NUTS sampling: max logl = {float(np.max(flat_logp)):.4f}, R = {r_hat:.4f}"
        )
        return {
            "x": flat_x if flat else chains_x_np,
            "logp": flat_logp if flat else chains_logp_np,
            "best": best_pt,
            "R": r_hat,
            "method": "MCMC",
        }
