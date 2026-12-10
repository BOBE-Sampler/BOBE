"""Shared pytest configuration, fixtures, and custom CLI options for the BOBE test suite."""

import numpy as np
import pytest

from BOBE import MCMCSampler


class _FastMCMCSampler(MCMCSampler):
    """Lightweight deterministic MCMC sampler for fast unit tests (no NUTS compile)."""

    name = "fast_test_mcmc"

    def __init__(self, *, n_pts: int = 128, **kwargs):
        super().__init__(**kwargs)
        self.n_pts = n_pts
        self.sample_calls = 0

    def _sample(self, gp, *, rng, rng_key, flat=True, num_samples=None):
        del rng_key, flat
        self.sample_calls += 1
        n = self.n_pts if num_samples is None else min(self.n_pts, int(num_samples))
        x = np.clip(0.5 + 0.12 * rng.normal(size=(n, gp.ndim)), 0.0, 1.0)
        logp = np.asarray(gp.predict_mean(x))
        return {"x": x, "logp": logp, "best": x[int(np.argmax(logp))], "method": "MCMC"}


@pytest.fixture
def fast_mcmc_sampler_cls():
    return _FastMCMCSampler


@pytest.fixture
def fast_mcmc_sampler():
    return _FastMCMCSampler()


def pytest_addoption(parser):
    parser.addoption(
        "--runslow",
        action="store_true",
        default=False,
        help="Run slow end-to-end BO and determinism tests.",
    )


def pytest_collection_modifyitems(config, items):
    if config.getoption("--runslow"):
        return
    markexpr = (config.getoption("-m") or "").strip()
    if "slow" in markexpr and "not slow" not in markexpr:
        return
    skip_slow = pytest.mark.skip(reason="slow test (pass --runslow or -m slow to run)")
    for item in items:
        if "slow" in item.keywords:
            item.add_marker(skip_slow)
