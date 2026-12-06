"""NumPyro NUTS (Hamiltonian Monte Carlo) sampler for BOBE surrogates."""

from __future__ import annotations

from typing import Any, Dict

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
from ..utils.seed import get_new_jax_key

log = get_logger("sampler")


def sample_GP_NUTS(
    gp: Surrogate,
    np_rng=None,
    rng_key=None,
    num_chains: int = 4,
    temp: float = 1.0,
    flat: bool = True,
    **kwargs,
) -> Dict[str, Any]:
    """Obtain posterior samples from the GP mean using NumPyro NUTS."""
    warmup_steps = kwargs.get("warmup_steps", 512)
    num_samples = kwargs.get("num_samples", 1024)
    thinning = kwargs.get("thinning", 4)
    dense_mass = kwargs.get("dense_mass", True)
    max_tree_depth = kwargs.get("max_tree_depth", 6)

    shape = gp.train_x.shape[1]

    def model():
        x = numpyro.sample(
            "x", dist.Uniform(low=jnp.zeros(shape), high=jnp.ones(shape))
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
            num_warmup=warmup_steps,
            num_samples=num_samples,
            num_chains=1,
            progress_bar=False,
            thinning=thinning,
        )
        mcmc.run(key)
        samples = mcmc.get_samples()
        return samples["x"], samples["logp"]

    num_devices = jax.device_count()
    rng_key = rng_key if rng_key is not None else get_new_jax_key()
    rng_keys = jax.random.split(rng_key, num_chains)

    if num_chains == 1:
        inits = jnp.array([gp.get_random_point(rng=np_rng)])
    else:
        inits = jnp.vstack(
            [gp.get_random_point(rng=np_rng) for _ in range(num_chains - 1)]
            + [gp.train_x[jnp.argmax(gp.train_y)]]
        )

    log.debug(f"Running MCMC with {num_chains} chains on {num_devices} devices.")

    if num_devices == 1 or num_chains == 1:
        chains_x, chains_logp = zip(
            *(run_single_chain(rng_keys[i], inits[i]) for i in range(num_chains))
        )
        chains_x = jnp.stack(chains_x, axis=0)
        chains_logp = jnp.stack(chains_logp, axis=0)
    elif num_devices >= num_chains:
        chains_x, chains_logp = jax.pmap(run_single_chain)(rng_keys, inits)
    else:
        pmapped = jax.pmap(run_single_chain)
        chunks = [
            pmapped(rng_keys[i : i + num_devices], inits[i : i + num_devices])
            for i in range(0, num_chains, num_devices)
        ]
        chains_x = jnp.concatenate([c[0] for c in chunks], axis=0)
        chains_logp = jnp.concatenate([c[1] for c in chunks], axis=0)

    r_hat = get_R(np.asarray(chains_x))
    flat_x = jnp.reshape(chains_x, (-1, shape))
    flat_logp = jnp.reshape(chains_logp, (-1,))
    best_pt = flat_x[jnp.argmax(flat_logp)]

    log.info(
        f"NUTS sampling: max logl = {float(jnp.max(flat_logp)):.4f}, R = {r_hat:.4f}"
    )
    return {
        "x": flat_x if flat else chains_x,
        "logp": flat_logp if flat else chains_logp,
        "best": best_pt,
        "R": r_hat,
        "method": "MCMC",
    }
