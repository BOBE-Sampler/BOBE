"""Unit tests for BOBE.utils.plot."""

import importlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

import BOBE.utils.plot as plot_mod
from BOBE.utils.plot import BOBESummaryPlotter
from BOBE.utils.results import BOBEResults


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
    for it in range(1, 6):
        res.update_gp_hyperparams(
            iteration=it,
            lengthscales=[0.5 + 0.05 * it, 1.0 + 0.1 * it, 0.8],
            kernel_variance=2.0 + 0.2 * it,
        )
        res.update_best_loglike(iteration=it, best_loglike=-10.0 + it)
        acq_name = "LogEI" if it <= 2 else "WIPStd"
        acq_val = -2.0 * it if acq_name == "LogEI" else 1.0 / it
        res.update_acquisition(iteration=it, acquisition_value=acq_val, acquisition_function=acq_name)

    res.update_convergence(
        iteration=3,
        logz_dict={"mean": -5.2, "std": 0.4, "var": 0.16, "upper": -4.8, "lower": -5.6, "dlogz_sampler": 0.05},
        converged=False,
        threshold=0.2,
        delta=0.4,
    )
    res.update_convergence(
        iteration=5,
        logz_dict={"mean": -5.0, "std": 0.1, "var": 0.01, "upper": -4.9, "lower": -5.1, "dlogz_sampler": 0.04},
        converged=True,
        threshold=0.2,
        delta=0.1,
    )
    res.update_kl_divergences(
        iteration=5,
        successive_kl={"forward": 0.05, "reverse": 0.06, "symmetric": 0.055},
    )
    res.phase_times["GP Training"] = 1.5
    res.phase_times["Nested Sampling"] = 2.5
    res.final_logz_dict = {
        "mean": -5.0,
        "std": 0.1,
        "var": 0.01,
        "upper": -4.9,
        "lower": -5.1,
        "dlogz_sampler": 0.04,
    }
    res.gp_info = {"gp_training_set_size": 25, "classifier_used": False}
    res.converged = True
    res.termination_reason = "LogZ converged"
    return res


def test_import_does_not_mutate_global_rcparams():
    original_font = plt.rcParams["font.family"]
    original_usetex = plt.rcParams["text.usetex"]
    try:
        plt.rcParams["font.family"] = ["sans-serif"]
        plt.rcParams["text.usetex"] = False
        importlib.reload(plot_mod)
        assert plt.rcParams["font.family"] == ["sans-serif"]
        assert plt.rcParams["text.usetex"] is False
    finally:
        plt.rcParams["font.family"] = original_font
        plt.rcParams["text.usetex"] = original_usetex


def test_plotter_requires_bobe_results_instance(tmp_path):
    with pytest.raises(TypeError, match="BOBEResults"):
        BOBESummaryPlotter("some_run.pkl")
    with pytest.raises(TypeError, match="BOBEResults"):
        BOBESummaryPlotter(tmp_path / "some_run.pkl")


def test_summary_plotter_defaults_from_results(tmp_path):
    res = _make_populated_results(tmp_path)
    plotter = BOBESummaryPlotter(res)

    for method in (
        plotter.plot_evidence_evolution,
        plotter.plot_gp_lengthscales,
        plotter.plot_gp_kernel_variance,
        plotter.plot_best_loglike_evolution,
        plotter.plot_acquisition_evolution,
        plotter.plot_timing_breakdown,
        plotter.plot_convergence_diagnostics,
        plotter.plot_kl_divergences,
        plotter.plot_summary_stats,
    ):
        ax = method()
        assert isinstance(ax, plt.Axes)
        plt.close(ax.figure)


def test_acquisition_plot_transforms_wipstd_and_logei(tmp_path):
    res = _make_populated_results(tmp_path)
    plotter = BOBESummaryPlotter(res)
    acq_data = {
        "iterations": [1, 2, 3, 4],
        "values": [-np.log(10.0), -2.0 * np.log(10.0), 10.0, 0.1],
        "functions": ["LogEI", "LogEI", "WIPStd", "WIPStd"],
    }
    ax = plotter.plot_acquisition_evolution(acquisition_data=acq_data)
    assert isinstance(ax, plt.Axes)

    lines_by_label = {line.get_label(): line.get_ydata() for line in ax.get_lines()}
    np.testing.assert_allclose(lines_by_label["LogEI"], [-1.0, -2.0])
    np.testing.assert_allclose(lines_by_label["WIPStd"], [1.0, -1.0])
    plt.close(ax.figure)


def test_empty_results_render_cleanly(tmp_path):
    res = BOBEResults(
        param_names=["x"],
        param_labels=["x"],
        param_bounds=np.array([[0.0], [1.0]]),
        output_file="empty_run",
        save_dir=str(tmp_path),
    )
    res.previous_runtime = 0.0
    res.end_time = res.start_time

    plotter = BOBESummaryPlotter(res)
    fig = plotter.create_summary_dashboard()
    assert isinstance(fig, plt.Figure)
    plt.close(fig)


def test_create_dashboard_and_save_all_plots(tmp_path):
    res = _make_populated_results(tmp_path)
    plotter = BOBESummaryPlotter(res)

    dash_path = tmp_path / "dash" / "summary.png"
    fig = plotter.create_summary_dashboard(save_path=dash_path)
    assert dash_path.exists()
    plt.close(fig)

    out_dir = tmp_path / "all_plots"
    saved = plotter.save_all_plots(output_dir=out_dir, file_format="png")
    assert len(saved) == 9
    assert all(p.exists() for p in saved)
