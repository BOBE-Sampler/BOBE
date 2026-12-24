"""Unit tests for BOBE.utils.plot."""

from getdist import MCSamples
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

from BOBE.kernels import RBFKernel
from BOBE.surrogate import GP
from BOBE.utils import (
    BOBEResults,
    BOBESummaryPlotter,
    PosteriorEnsemble,
    compute_posterior_ensemble,
    plot_posterior_uncertainty,
    scale_to_unit,
)


def _make_populated_results(tmp_path) -> BOBEResults:
    bounds = np.array([[-2.0, -1.0, 0.0], [2.0, 3.0, 4.0]])
    res = BOBEResults(
        param_names=["a", "b", "c"],
        param_labels=["a", r"\beta", "c"],
        param_bounds=bounds,
        output_file="demo_run",
        save_dir=str(tmp_path),
        likelihood_name="synthetic_3d",
    )
    for it in range(1, 5):
        res.update_gp_hyperparams(
            iteration=it,
            lengthscales=[0.5 + 0.05 * it, 1.0, 0.8],
            kernel_variance=2.0,
        )
        res.update_best_loglike(iteration=it, best_loglike=-10.0 + it)
        acq_name = "LogEI" if it <= 2 else "WIPStd"
        acq_val = -2.0 * it if acq_name == "LogEI" else 1.0 / it
        res.update_acquisition(iteration=it, acquisition_value=acq_val, acquisition_function=acq_name)

    res.update_convergence(
        iteration=4,
        logz_dict={"mean": -5.0, "std": 0.1, "var": 0.01, "upper": -4.9, "lower": -5.1, "dlogz_sampler": 0.04},
        converged=True,
        threshold=0.2,
        delta=0.1,
    )
    res.update_kl_divergences(
        iteration=4,
        successive_kl={"forward": 0.05, "reverse": 0.06, "symmetric": 0.055},
    )
    res.phase_times["GP Training"] = 1.5
    res.final_logz_dict = {"mean": -5.0, "std": 0.1, "upper": -4.9, "lower": -5.1}
    res.gp_info = {"gp_training_set_size": 25, "classifier_used": False}
    res.converged = True
    res.termination_reason = "LogZ converged"
    return res


def test_summary_plotter_dashboard_and_save(tmp_path):
    with pytest.raises(TypeError, match="BOBEResults"):
        BOBESummaryPlotter("some_run.pkl")

    plotter = BOBESummaryPlotter(_make_populated_results(tmp_path))
    dash_path = tmp_path / "summary.png"
    fig = plotter.create_summary_dashboard(save_path=dash_path)
    assert dash_path.exists()
    plt.close(fig)

    saved = plotter.save_all_plots(output_dir=tmp_path / "all_plots", file_format="png")
    assert len(saved) == 9
    assert all(p.exists() for p in saved)


def test_acquisition_plot_transforms(tmp_path):
    plotter = BOBESummaryPlotter(_make_populated_results(tmp_path))
    acq_data = {
        "iterations": [1, 2, 3, 4],
        "values": [-np.log(10.0), -2.0 * np.log(10.0), 10.0, 0.1],
        "functions": ["LogEI", "LogEI", "WIPStd", "WIPStd"],
    }
    ax = plotter.plot_acquisition_evolution(acquisition_data=acq_data)
    lines = {line.get_label(): line.get_ydata() for line in ax.get_lines()}
    np.testing.assert_allclose(lines["LogEI"], [-1.0, -2.0])
    np.testing.assert_allclose(lines["WIPStd"], [1.0, -1.0])
    plt.close(ax.figure)


def test_empty_results_dashboard(tmp_path):
    res = BOBEResults(
        param_names=["x"],
        param_labels=["x"],
        param_bounds=np.array([[0.0], [1.0]]),
        output_file="empty_run",
        save_dir=str(tmp_path),
    )
    res.end_time = res.start_time
    fig = BOBESummaryPlotter(res).create_summary_dashboard()
    assert isinstance(fig, plt.Figure)
    plt.close(fig)


def _make_2d_gp_and_results(tmp_path):
    rng = np.random.default_rng(0)
    bounds = np.array([[-2.0, -2.0], [2.0, 2.0]])
    train_u = rng.uniform(0.1, 0.9, size=(20, 2))
    train_x = bounds[0] + train_u * (bounds[1] - bounds[0])
    train_y = -0.5 * np.sum(train_x ** 2, axis=1, keepdims=True)

    gp = GP(kernel=RBFKernel(), train_x=train_u, train_y=train_y, noise_std=0.02)
    gp.fit(maxiter=80)

    samples = np.clip(rng.normal(0.0, 0.7, size=(300, 2)), -1.95, 1.95)
    logl = -0.5 * np.sum(samples ** 2, axis=1)
    weights = np.exp(logl - np.max(logl))
    weights /= weights.sum()

    res = BOBEResults(
        param_names=["x1", "x2"],
        param_labels=["x_1", "x_2"],
        param_bounds=bounds,
        output_file="gauss_2d",
        save_dir=str(tmp_path),
    )
    res.final_samples = samples
    res.final_weights = weights
    res.final_loglikes = logl
    return gp, res


def test_compute_posterior_ensemble(tmp_path):
    gp, res = _make_2d_gp_and_results(tmp_path)
    ens = compute_posterior_ensemble(gp, res, n_draws=25, rng=np.random.default_rng(42))

    assert isinstance(ens, PosteriorEnsemble)
    assert ens.n_draws == 25 and ens.ndim == 2
    assert ens.draw_weights.shape == (len(ens.samples), 25)
    np.testing.assert_allclose(ens.base_weights.sum(), 1.0)
    np.testing.assert_allclose(ens.draw_weights.sum(axis=0), np.ones(25))
    np.testing.assert_allclose(ens.averaged_weights.sum(), 1.0)
    assert np.all(ens.ess_draws > 1.0)

    # Also accepts GetDist MCSamples directly (matching BOBEResults with same RNG)
    mc = res.get_getdist_samples()
    ens_mc = compute_posterior_ensemble(gp, mc, n_draws=25, rng=np.random.default_rng(42))
    np.testing.assert_allclose(ens_mc.draw_weights, ens.draw_weights)
    assert isinstance(ens.to_getdist_samples(ens.averaged_weights), MCSamples)

    summary = ens.summary()
    assert set(summary.keys()) == {"x1", "x2"}
    assert summary["x1"]["gp_mean_std"] >= 0.0

    # Full-covariance logZ uncertainty (default include_noise=False) vs GP-draws logZ uncertainty
    u = scale_to_unit(ens.samples, ens.param_bounds)
    cov = np.asarray(gp.predict_cov(u, include_noise=False))
    expected_var = float(ens.base_weights @ cov @ ens.base_weights)
    np.testing.assert_allclose(ens.logz_var, expected_var)
    np.testing.assert_allclose(ens.logz_std, np.sqrt(expected_var))
    assert ens.logz_var > float(np.sum((ens.base_weights ** 2) * np.diag(cov)))

    ens_noisy = compute_posterior_ensemble(
        gp, res, n_draws=25, include_noise=True, rng=np.random.default_rng(42)
    )
    cov_noisy = np.asarray(gp.predict_cov(u, include_noise=True))
    np.testing.assert_allclose(ens_noisy.logz_var, float(ens_noisy.base_weights @ cov_noisy @ ens_noisy.base_weights))

    ens_draws = compute_posterior_ensemble(
        gp, res, n_draws=25, logz_method="draws", rng=np.random.default_rng(42)
    )
    np.testing.assert_allclose(ens_draws.logz_std, np.std(ens_draws.delta_logz))
    np.testing.assert_allclose(ens_draws.logz_var, np.var(ens_draws.delta_logz))


def test_plot_posterior_uncertainty_modes_and_plotter(tmp_path):
    gp, res = _make_2d_gp_and_results(tmp_path)
    ens = compute_posterior_ensemble(gp, res, n_draws=15, rng=np.random.default_rng(7))
    ref = MCSamples(
        samples=ens.samples,
        weights=ens.base_weights,
        names=ens.param_names,
        labels=ens.param_labels,
        ignore_rows=0,
    )

    for mode in ("bands", "spaghetti"):
        out = tmp_path / f"post_{mode}.png"
        fig, axes = plot_posterior_uncertainty(
            ens,
            mode=mode,
            reference_samples=ref,
            show_averaged=True,
            scatter_training=True,
            n_spaghetti=10,
            grid_size_1d=60,
            grid_size_2d=40,
            save_path=out,
        )
        assert out.exists()
        assert axes.shape == (2, 2)
        plt.close(fig)

    # Convenience method on BOBESummaryPlotter
    plotter = BOBESummaryPlotter(res)
    fig, axes = plotter.plot_posterior_uncertainty(
        gp=gp, n_draws=10, grid_size_1d=50, grid_size_2d=30, rng=np.random.default_rng(1)
    )
    assert axes.shape == (2, 2)
    plt.close(fig)
