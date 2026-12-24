"""Essential tests for BOBE surrogate samplers (nested samplers, NUTS, and reweighting)."""

import jax
import numpy as np
import pytest

from BOBE import (
    BOBE,
    BlackjaxNSSampler,
    ClassifierGP,
    DynestySampler,
    GP,
    NUTSSampler,
    NessaiSampler,
    RBFKernel,
    SVMClassifier,
)
from BOBE.samplers import build_surrogate_loglike
from BOBE.samplers.base import _compute_gp_logz_dict


def _make_gp(seed=0, n=20, ndim=2, center=0.5, scale=0.25):
    rng = np.random.default_rng(seed)
    X = rng.uniform(0.0, 1.0, size=(n, ndim))
    Y = np.array([[-0.5 * np.sum(((pt - center) / scale) ** 2)] for pt in X])
    return GP(train_x=X, train_y=Y, kernel=RBFKernel())


def _make_clf_gp(seed=0, n=40, ndim=2):
    rng = np.random.default_rng(seed)
    X = rng.uniform(0.0, 1.0, size=(n, ndim))
    r2 = np.sum((X - 0.5) ** 2, axis=1)
    Y = np.where(r2 <= 0.12, -0.5 * r2 / 0.015, -500.0).reshape(-1, 1)
    return ClassifierGP(
        train_x=X,
        train_y=Y,
        kernel=RBFKernel(),
        classifier=SVMClassifier(),
        clf_use_size=10,
        clf_threshold=50.0,
        gp_threshold=100.0,
        minus_inf=-1e5,
    )


def _make_nested_sampler(backend, nlive=150, dlogz=0.2):
    if backend == "dynesty":
        return DynestySampler(
            nlive=nlive, dlogz=dlogz, maxcall=20_000,
            print_progress=False,
        )
    if backend == "blackjax_ns":
        pytest.importorskip("blackjax.ns.nss")
        return BlackjaxNSSampler(
            nlive=nlive, num_delete=nlive // 4, num_inner_steps=20,
            dlogz=dlogz, seed=10,
        )
    if backend == "nessai":
        pytest.importorskip("nessai")
        return NessaiSampler(
            nlive=nlive, dlogz=dlogz, n_batch=128, seed=10,
        )
    raise ValueError(backend)


def _assert_nested_outputs(samples, logz, ok, ndim=2):
    assert ok and samples["method"] == "nested"
    for key in ("x", "weights", "logl", "eq_x", "eq_logl", "best", "diagnostics"):
        assert key in samples
    assert samples["x"].shape[1] == ndim and samples["eq_x"].shape[1] == ndim
    assert samples["best"].shape == (ndim,)
    assert np.all((samples["x"] >= 0.0) & (samples["x"] <= 1.0))
    assert np.isclose(np.sum(samples["weights"]), 1.0, atol=1e-6)
    assert all(k in logz for k in ("mean", "dlogz_sampler", "upper", "lower", "var", "std"))
    assert np.isfinite(logz["mean"]) and np.isfinite(logz["std"]) and logz["std"] >= 0.0


@pytest.mark.parametrize("backend", ["dynesty", "blackjax_ns", "nessai"])
def test_nested_sampler_gp(backend):
    gp = _make_gp(seed=1)
    samples, logz, ok = _make_nested_sampler(backend).run(
        gp, rng=np.random.default_rng(10), rng_key=jax.random.PRNGKey(10)
    )
    _assert_nested_outputs(samples, logz, ok)
    assert samples["diagnostics"]["sampler"] == backend
    assert np.isclose(logz["upper"] - logz["mean"], logz["std"])
    assert np.isclose(logz["mean"] - logz["lower"], logz["std"])
    assert np.isclose(logz["var"], logz["std"] ** 2)


def test_compute_gp_logz_dict_include_noise():
    rng = np.random.default_rng(3)
    X = rng.uniform(0.0, 1.0, size=(30, 2))
    Y = np.array([[-0.5 * np.sum(((pt - 0.5) / 0.25) ** 2)] for pt in X])
    gp = GP(train_x=X, train_y=Y, kernel=RBFKernel(), noise_std=0.2)
    eq_x = rng.uniform(0.3, 0.7, size=(64, 2))
    d_default = _compute_gp_logz_dict(gp, eq_x=eq_x, mean_logz=-1.0, dlogz_sampler=0.05)
    d_noisy = _compute_gp_logz_dict(gp, eq_x=eq_x, mean_logz=-1.0, dlogz_sampler=0.05, include_noise=True)
    d_latent = _compute_gp_logz_dict(gp, eq_x=eq_x, mean_logz=-1.0, dlogz_sampler=0.05, include_noise=False)
    assert np.isclose(d_default["std"], d_latent["std"])
    assert d_noisy["std"] >= 0.2 - 1e-12
    assert d_latent["std"] < d_noisy["std"]


@pytest.mark.parametrize("backend", ["dynesty", "blackjax_ns", "nessai"])
def test_nested_sampler_classifier_gp(backend):
    samples, logz, ok = _make_nested_sampler(backend).run(
        _make_clf_gp(seed=4), rng=np.random.default_rng(14), rng_key=jax.random.PRNGKey(14)
    )
    _assert_nested_outputs(samples, logz, ok)


def test_smooth_infeasible_preserves_feasible_and_breaks_ties():
    gp = _make_clf_gp(seed=4)
    pts = np.random.default_rng(4).uniform(0.0, 1.0, size=(200, 2))
    raw = np.asarray(build_surrogate_loglike(gp, smooth_infeasible=False)(pts))
    smooth = np.asarray(build_surrogate_loglike(gp, smooth_infeasible=True)(pts))
    feasible = raw > gp.minus_inf
    assert np.any(feasible) and np.any(~feasible)
    assert np.allclose(smooth[feasible], raw[feasible])
    assert np.all(smooth[~feasible] <= gp.minus_inf)
    assert len(np.unique(smooth[~feasible])) == int(np.sum(~feasible))


def test_bobe_sampler_composition_and_validation():
    bounds = np.array([[-2.0, -4.0], [2.0, 4.0]])
    ll = lambda x: float(-0.5 * np.sum(x**2))

    for bad_kw in ({"nested_sampler": "invalid"}, {"mcmc_sampler": "invalid"}):
        with pytest.raises(TypeError):
            BOBE(loglikelihood=ll, param_list=["x0", "x1"], param_bounds=bounds, gp=GP(kernel=RBFKernel()), save=False, **bad_kw)

    bobe_def = BOBE(loglikelihood=ll, param_list=["x0", "x1"], param_bounds=bounds, gp=GP(kernel=RBFKernel()), n_sobol_init=8, seed=0, save=False)
    assert isinstance(bobe_def.nested_sampler, DynestySampler)
    assert bobe_def.results_manager.settings["nested_sampler"] == "dynesty"
    assert isinstance(bobe_def.mcmc_sampler, NUTSSampler) and bobe_def.mcmc_sampler.reweight is False
    assert bobe_def.mcmc_sampler.max_reweight_steps == 2 and bobe_def.mcmc_sampler.ess_threshold == 0.5
    bobe_def.close()

    ns = DynestySampler(nlive=100, dlogz=0.5, print_progress=False)
    mcmc = NUTSSampler(warmup_steps=32, num_samples=64, thinning=2, num_chains=2, reweight=True)
    bobe = BOBE(loglikelihood=ll, param_list=["x0", "x1"], param_bounds=bounds, gp=GP(kernel=RBFKernel()), nested_sampler=ns, mcmc_sampler=mcmc, n_sobol_init=8, seed=0, save=False)
    assert bobe.nested_sampler is ns and bobe.mcmc_sampler is mcmc
    assert bobe.results_manager.settings["nested_sampler"] == "dynesty"
    assert bobe.results_manager.settings["mcmc_reweight"] is True
    bobe.close()


def test_nuts_sampler_outputs():
    gp = _make_gp(seed=2)
    sampler = NUTSSampler(warmup_steps=32, num_samples=64, thinning=2, num_chains=2)

    res_flat = sampler.run(gp, rng=np.random.default_rng(20), rng_key=jax.random.PRNGKey(20), flat=True)
    assert res_flat["x"].shape == (64, 2) and res_flat["logp"].shape == (64,)
    assert np.isclose(np.sum(res_flat["weights"]), 1.0)
    assert np.allclose(res_flat["proposal_logp"], res_flat["logp"])
    assert res_flat["reweighted"] is False and np.isfinite(res_flat["R"])

    res_chains = sampler.run(gp, rng=np.random.default_rng(21), rng_key=jax.random.PRNGKey(21), flat=False)
    assert res_chains["x"].shape == (2, 32, 2) and np.isfinite(res_chains["R"])


def test_mcmc_reweighting_and_bobe_integration(fast_mcmc_sampler_cls, tmp_path):
    # Reweighting exactness, multi-step anchoring, and ESS/cap/refit/ClassifierGP guards
    X = np.random.default_rng(0).uniform(0.0, 1.0, size=(40, 2))
    gp_at = lambda c, s=0.15, ls=0.5: GP(
        train_x=X,
        train_y=np.array([[-0.5 * np.sum(((pt - c) / s) ** 2)] for pt in X]),
        kernel=RBFKernel(lengthscales=np.full(2, ls)),
    )
    gp0, gp1, gp2, gp_far = gp_at(0.50), gp_at(0.53), gp_at(0.55), gp_at(0.90, 0.10)

    sampler = fast_mcmc_sampler_cls(n_pts=400, reweight=True, ess_threshold=0.5, max_reweight_steps=2)
    s0 = sampler.run(gp0, rng=np.random.default_rng(1))
    s1 = sampler.run(gp1, rng=np.random.default_rng(2))
    s2 = sampler.run(gp2, rng=np.random.default_rng(3))
    assert sampler.sample_calls == 1 and sampler.reweight_hits == 2
    assert s1["n_reweights"] == 1 and s2["n_reweights"] == 2
    assert np.all(np.average(s1["x"], axis=0, weights=s1["weights"]) > np.average(s0["x"], axis=0, weights=s0["weights"]))
    np.testing.assert_allclose(s2["weights"], sampler.reweight_samples(gp2, s0)["weights"], rtol=1e-12)

    # Cap (max_reweight_steps=2), refit detection, ESS/min_ess rejection, force_resample, and seed_samples
    s3 = sampler.run(gp2, rng=np.random.default_rng(4))
    assert sampler.sample_calls == 2 and s3["reweighted"] is False
    assert sampler.run(gp_at(0.55, ls=0.8), rng=np.random.default_rng(5))["reweighted"] is False
    assert sampler.sample_calls == 3
    assert sampler.reweight_samples(gp_far, s0) is None
    assert sampler.reweight_samples(gp1, s0, min_ess_floor=500) is None
    assert sampler.run(gp1, force_resample=True, rng=np.random.default_rng(6))["reweighted"] is False

    seeded = sampler.seed_samples(s0["x"], s0["logp"], gp=gp0, method="nested")
    assert seeded["reweighted"] is False and sampler.run(gp1, rng=np.random.default_rng(7))["reweighted"] is True

    # ClassifierGP: infeasible proposal points stay zero-weighted
    clf_gp = _make_clf_gp(seed=4)
    s_clf = sampler.run(clf_gp, rng=np.random.default_rng(8))
    feas_idx = int(np.where(np.asarray(clf_gp.predict_mean(s_clf["x"])) > clf_gp.minus_inf)[0][0])
    bad_prop = s_clf["proposal_logp"].copy()
    bad_prop[feas_idx] = float(clf_gp.minus_inf)
    rw_clf = sampler.reweight_samples(clf_gp, {**s_clf, "proposal_logp": bad_prop})
    if rw_clf is not None:
        assert rw_clf["weights"][feas_idx] == 0.0

    # End-to-end BO loop: reweights between refits and resets on refit
    s_bo = fast_mcmc_sampler_cls(n_pts=64, reweight=True, ess_threshold=0.1, max_reweight_steps=2, resample_on_refit=True)
    bobe = BOBE(
        loglikelihood=lambda x: float(-0.5 * np.sum(np.asarray(x) ** 2)),
        param_list=["x0", "x1"],
        param_bounds=np.array([[-2.0, -2.0], [2.0, 2.0]]),
        gp=GP(kernel=RBFKernel(), noise_std=0.01),
        mcmc_sampler=s_bo,
        n_sobol_init=8,
        seed=0,
        save=False,
        save_dir=str(tmp_path),
        verbosity="WARNING",
    )
    res = bobe.run(acq="wipstd", min_evals=100, max_evals=16, batch_size=2, fit_n_points=100, ns_n_points=100, mc_points_size=16)
    assert res["results_manager"].gp_info["mcmc_reweight_hits"] == 2
    assert res["results_manager"].gp_info["mcmc_fresh_calls"] == s_bo.sample_calls == 4
