"""Tests for GP surrogate samplers (Dynesty, BlackJAX NS, Nessai, and NumPyro NUTS)."""

import jax
import numpy as np
import pytest

from BOBE import (
    BOBE,
    BlackjaxNSSampler,
    ClassifierGP,
    DynestySampler,
    GP,
    NessaiSampler,
    RBFKernel,
    SVMClassifier,
)
from BOBE.samplers import build_surrogate_loglike, sample_GP_NUTS


def _make_gp(seed=0, n=20, ndim=2):
    rng = np.random.default_rng(seed)
    X = rng.uniform(0.0, 1.0, size=(n, ndim))
    Y = np.array([[-0.5 * np.sum(((pt - 0.5) * 4.0) ** 2)] for pt in X])
    return GP(train_x=X, train_y=Y, kernel=RBFKernel(noise=1e-5))


def _make_clf_gp(seed=0, n=40, ndim=2):
    rng = np.random.default_rng(seed)
    X = rng.uniform(0.0, 1.0, size=(n, ndim))
    r2 = np.sum((X - 0.5) ** 2, axis=1)
    Y = np.where(r2 <= 0.12, -0.5 * r2 / 0.015, -500.0).reshape(-1, 1)
    return ClassifierGP(
        train_x=X,
        train_y=Y,
        kernel=RBFKernel(noise=1e-5),
        classifier=SVMClassifier(),
        clf_use_size=10,
        clf_threshold=50.0,
        gp_threshold=100.0,
        minus_inf=-1e5,
    )


def _make_sampler(backend, nlive=150, dlogz=0.2, logz_err_method="mean_std"):
    if backend == "dynesty":
        return DynestySampler(
            nlive=nlive, dlogz=dlogz, maxcall=20_000,
            print_progress=False, logz_err_method=logz_err_method,
        )
    if backend == "blackjax_ns":
        pytest.importorskip("blackjax.ns.nss")
        return BlackjaxNSSampler(
            nlive=nlive, num_delete=nlive // 4, num_inner_steps=20,
            dlogz=dlogz, seed=10, logz_err_method=logz_err_method,
        )
    if backend == "nessai":
        pytest.importorskip("nessai")
        return NessaiSampler(
            nlive=nlive, dlogz=dlogz, n_batch=128, seed=10,
            logz_err_method=logz_err_method,
        )
    raise ValueError(backend)


def _assert_nested_outputs(samples, logz, ok, ndim):
    assert ok
    for key in ("x", "weights", "logl", "eq_x", "eq_logl", "best", "method", "diagnostics"):
        assert key in samples
    assert samples["method"] == "nested"
    assert samples["x"].shape[1] == ndim and samples["eq_x"].shape[1] == ndim
    assert samples["best"].shape == (ndim,)
    assert np.all(samples["x"] >= 0.0) and np.all(samples["x"] <= 1.0)
    assert np.all(samples["eq_x"] >= 0.0) and np.all(samples["eq_x"] <= 1.0)
    assert np.isclose(np.sum(samples["weights"]), 1.0, atol=1e-6)
    for key in ("mean", "dlogz_sampler", "upper", "lower", "var", "std"):
        assert key in logz
    assert np.isfinite(logz["mean"]) and np.isfinite(logz["std"]) and logz["std"] >= 0.0


@pytest.mark.parametrize("backend", ["dynesty", "blackjax_ns", "nessai"])
def test_nested_sampler_gp_and_logz_err_methods(backend):
    gp = _make_gp(seed=1)
    sampler = _make_sampler(backend)

    samples, logz, ok = sampler.run(
        gp, rng=np.random.default_rng(10), rng_key=jax.random.PRNGKey(10)
    )
    _assert_nested_outputs(samples, logz, ok, ndim=2)
    assert samples["diagnostics"]["sampler"] == backend
    assert np.isclose(logz["upper"] - logz["mean"], logz["std"])
    assert np.isclose(logz["mean"] - logz["lower"], logz["std"])
    assert np.isclose(logz["var"], logz["std"] ** 2)

    if backend in ("dynesty", "blackjax_ns"):
        sampler_int = _make_sampler(backend, logz_err_method="integral")
        _, logz_int, ok_int = sampler_int.run(
            gp,
            rng=np.random.default_rng(11),
            rng_key=jax.random.PRNGKey(11),
        )
        assert ok_int and np.isfinite(logz_int["std"]) and logz_int["upper"] >= logz_int["lower"]


@pytest.mark.parametrize("backend", ["dynesty", "blackjax_ns", "nessai"])
def test_nested_sampler_classifier_gp(backend):
    clf_gp = _make_clf_gp(seed=4)
    sampler = _make_sampler(backend)
    samples, logz, ok = sampler.run(
        clf_gp, rng=np.random.default_rng(14), rng_key=jax.random.PRNGKey(14)
    )
    _assert_nested_outputs(samples, logz, ok, ndim=2)


def test_smooth_infeasible_preserves_feasible_and_breaks_ties():
    gp = _make_clf_gp(seed=4)
    pts = np.random.default_rng(4).uniform(0.0, 1.0, size=(200, 2))
    raw_vals = np.asarray(build_surrogate_loglike(gp, smooth_infeasible=False)(pts))
    smooth_vals = np.asarray(build_surrogate_loglike(gp, smooth_infeasible=True)(pts))

    feasible = raw_vals > gp.minus_inf
    assert np.any(feasible) and np.any(~feasible)
    assert np.allclose(smooth_vals[feasible], raw_vals[feasible])
    assert np.all(smooth_vals[~feasible] <= gp.minus_inf)
    assert len(np.unique(smooth_vals[~feasible])) == int(np.sum(~feasible))


def test_sampler_validation_and_bobe_composition():
    with pytest.raises(ValueError, match="logz_err_method"):
        DynestySampler(logz_err_method="invalid")

    bounds = np.array([[-2.0, -4.0], [2.0, 4.0]])
    sampler = DynestySampler(nlive=100, dlogz=0.5, print_progress=False)

    with pytest.raises(TypeError, match="NestedSampler"):
        BOBE(
            loglikelihood=lambda x: float(-0.5 * np.sum(x**2)),
            param_list=["x0", "x1"],
            param_bounds=bounds,
            gp=GP(kernel=RBFKernel()),
            nested_sampler="invalid",
            save=False,
        )

    bobe_default = BOBE(
        loglikelihood=lambda x: float(-0.5 * np.sum(x**2)),
        param_list=["x0", "x1"],
        param_bounds=bounds,
        gp=GP(kernel=RBFKernel()),
        n_sobol_init=8,
        seed=0,
        save=False,
    )
    assert isinstance(bobe_default.nested_sampler, BlackjaxNSSampler)
    assert bobe_default.nested_sampler.nlive == 1500
    assert bobe_default.results_manager.settings["nested_sampler"] == "blackjax_ns"
    bobe_default.close()

    bobe = BOBE(
        loglikelihood=lambda x: float(-0.5 * np.sum(x**2)),
        param_list=["x0", "x1"],
        param_bounds=bounds,
        gp=GP(kernel=RBFKernel()),
        nested_sampler=sampler,
        n_sobol_init=8,
        seed=0,
        save=False,
    )
    assert bobe.nested_sampler is sampler
    assert bobe.results_manager.settings["nested_sampler"] == "dynesty"
    bobe.close()


def test_sample_gp_nuts_flat_and_r_hat():
    gp = _make_gp(seed=2)
    rng = np.random.default_rng(20)

    res_flat = sample_GP_NUTS(
        gp, np_rng=rng, num_chains=2, warmup_steps=32, num_samples=64, thinning=2, flat=True
    )
    assert res_flat["x"].shape == (64, 2) and res_flat["logp"].shape == (64,)
    assert np.isfinite(res_flat["R"]) and res_flat["R"] > 0.0

    res_chains = sample_GP_NUTS(
        gp, np_rng=rng, num_chains=2, warmup_steps=32, num_samples=64, thinning=2, flat=False
    )
    assert res_chains["x"].shape == (2, 32, 2) and np.isfinite(res_chains["R"])

    res_single = sample_GP_NUTS(
        gp, np_rng=rng, num_chains=1, warmup_steps=16, num_samples=32, thinning=2, flat=False
    )
    assert res_single["x"].shape == (1, 16, 2) and np.isnan(res_single["R"])
