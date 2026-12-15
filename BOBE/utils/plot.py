"""
Summary plotting module for BOBE runtime visualization.

This module provides plotting utilities for analyzing BOBE runs, including
evidence evolution, GP hyperparameters, timing information, and convergence
diagnostics.

Plotting functions do not modify global ``matplotlib.rcParams``, so any style
configured by the user (e.g. ``seaborn.set_theme(...)`` or
``plt.style.use(...)``) is respected automatically.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.ticker import MaxNLocator
import numpy as np

from .log import get_logger
from .results import BOBEResults

log = get_logger("plot")


def _get_conv_field(entry: Any, field: str, default: Any = None) -> Any:
    """Read a field from either a ``ConvergenceInfo`` object or a dict."""
    if isinstance(entry, dict):
        return entry.get(field, default)
    return getattr(entry, field, default)


class BOBESummaryPlotter:
    """
    Comprehensive plotting class for BOBE run analysis and diagnostics.
    """

    def __init__(self, results: BOBEResults, figsize_scale: float = 1.0):
        """
        Initialize the plotter with a :class:`~BOBE.utils.results.BOBEResults` instance.

        Args:
            results: ``BOBEResults`` instance (use ``BOBEResults.load_results(path)``
                to load one from a saved ``.pkl`` file).
            figsize_scale: Scale factor for figure sizes (default: ``1.0``).
        """
        if not isinstance(results, BOBEResults):
            raise TypeError(
                f"results must be a BOBEResults instance, got {type(results).__name__}. "
                "Use BOBEResults.load_results(path) to load from disk."
            )

        self.results = results
        self.output_file = results.output_file
        self.figsize_scale = figsize_scale
        self.param_names = self.results.param_names
        self.param_labels = self.results.param_labels
        self.ndim = self.results.ndim

        log.info(f"Initialized summary plotter for {self.ndim}D problem: {self.output_file}")

    def _format_latex_label(self, label: str) -> str:
        """Wrap a parameter label in math delimiters if not already wrapped."""
        if not (label.startswith("$") and label.endswith("$")):
            return f"${label}$"
        return label

    def _render_empty(self, ax: plt.Axes, message: str, title: Optional[str] = None) -> plt.Axes:
        """Display a centered placeholder message on an axes with no data."""
        ax.text(0.5, 0.5, message, transform=ax.transAxes, ha="center", va="center")
        if title:
            ax.set_title(title)
        return ax

    def plot_evidence_evolution(
        self,
        logz_data: Optional[Dict[str, Any]] = None,
        ax: Optional[plt.Axes] = None,
        show_convergence: bool = True,
    ) -> plt.Axes:
        """
        Plot the evolution of log evidence (``log Z``) with uncertainty bounds.

        Args:
            logz_data: Optional dict with ``'logz_evolution'`` (uses ``self.results`` if ``None``).
            ax: Matplotlib axes to plot on (creates a new figure if ``None``).
            show_convergence: Whether to mark converged iterations.

        Returns:
            The matplotlib axes object.
        """
        if ax is None:
            _, ax = plt.subplots(
                1, 1, figsize=(8 * self.figsize_scale, 5 * self.figsize_scale)
            )

        logz_evolution = (
            logz_data.get("logz_evolution", [])
            if logz_data is not None
            else self.results.logz_evolution
        )

        if not logz_evolution:
            return self._render_empty(ax, "No logZ evolution data available", "Evidence Evolution")

        iterations = np.array([entry["iteration"] for entry in logz_evolution])
        logz_values = np.array([entry["logz"] for entry in logz_evolution], dtype=float)
        logz_upper = np.array(
            [entry.get("logz_upper", entry["logz"] + entry.get("logz_err", 0.0)) for entry in logz_evolution],
            dtype=float,
        )
        logz_lower = np.array(
            [entry.get("logz_lower", entry["logz"] - entry.get("logz_err", 0.0)) for entry in logz_evolution],
            dtype=float,
        )

        ax.plot(iterations, logz_values, color="C0", linewidth=2, label=r"Mean $\log Z$", alpha=0.9)
        ax.plot(iterations, logz_upper, color="C3", linestyle="--", linewidth=1.5, alpha=0.7, label="Upper bound")
        ax.plot(iterations, logz_lower, color="C2", linestyle="--", linewidth=1.5, alpha=0.7, label="Lower bound")
        ax.fill_between(
            iterations, logz_lower, logz_upper, alpha=0.2, color="C0", label="Uncertainty region"
        )

        if show_convergence:
            convergence_history = (
                logz_data.get("convergence_history", [])
                if logz_data is not None
                else self.results.convergence_history
            )
            if convergence_history:
                conv_iterations = [
                    _get_conv_field(conv, "iteration")
                    for conv in convergence_history
                    if _get_conv_field(conv, "converged", False)
                ]
                iter_to_idx = {int(it): idx for idx, it in enumerate(iterations)}
                labeled = False
                for conv_iter in conv_iterations:
                    idx = iter_to_idx.get(int(conv_iter))
                    if idx is not None:
                        ax.axvline(conv_iter, color="C3", linestyle="--", alpha=0.7)
                        ax.scatter(
                            conv_iter,
                            logz_values[idx],
                            color="C3",
                            s=50,
                            marker="o",
                            zorder=5,
                            label="Convergence" if not labeled else "",
                        )
                        labeled = True

        final_logz_dict = (
            logz_data.get("final_logz_dict", {})
            if logz_data is not None
            else self.results.final_logz_dict
        )
        if final_logz_dict:
            final_logz = final_logz_dict.get("mean", np.nan)
            if np.isfinite(final_logz):
                ax.axhline(
                    final_logz,
                    color="C2",
                    linestyle="-",
                    alpha=0.7,
                    linewidth=2,
                    label=rf"Final $\log Z = {final_logz:.3f}$",
                )

        ax.set_xlabel("Iteration")
        ax.set_ylabel(r"$\log Z$")
        ax.set_title("Evidence Evolution")
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        return ax

    def plot_gp_lengthscales(
        self,
        gp_data: Optional[Dict[str, Any]] = None,
        ax: Optional[plt.Axes] = None,
    ) -> plt.Axes:
        """
        Plot evolution of GP lengthscales per parameter.

        Args:
            gp_data: Optional dict with ``'iterations'`` and ``'lengthscales'``
                (falls back to ``self.results.get_gp_data()`` if ``None``).
            ax: Matplotlib axes to plot on (creates a new figure if ``None``).

        Returns:
            The matplotlib axes object.
        """
        if ax is None:
            _, ax = plt.subplots(
                1, 1, figsize=(10 * self.figsize_scale, 6 * self.figsize_scale)
            )

        if gp_data is None:
            gp_data = self.results.get_gp_data()

        if not gp_data or "iterations" not in gp_data or "lengthscales" not in gp_data:
            return self._render_empty(
                ax,
                'Invalid GP data format\nNeed "iterations" and "lengthscales" keys',
                "GP Lengthscale Evolution",
            )

        iterations = np.asarray(gp_data["iterations"])
        lengthscales = np.asarray(gp_data["lengthscales"])

        if len(iterations) == 0 or len(lengthscales) == 0:
            return self._render_empty(ax, "No GP lengthscale data available", "GP Lengthscale Evolution")

        if lengthscales.ndim == 1:
            if self.ndim == 1:
                lengthscales = lengthscales[:, None]
            else:
                return self._render_empty(
                    ax,
                    "GP lengthscale data has incorrect shape\nExpected 2D array [n_iterations, n_params]",
                    "GP Lengthscale Evolution",
                )

        log.debug(f"GP lengthscales shape: {lengthscales.shape}")

        n_cols = min(self.ndim, lengthscales.shape[1])
        for i in range(n_cols):
            label = self._format_latex_label(self.param_labels[i])
            ax.plot(iterations, lengthscales[:, i], linewidth=2, label=label)

        ax.set_xlabel("Iteration")
        ax.set_ylabel("Lengthscale")
        ax.set_title("GP Lengthscale Evolution")
        ax.set_yscale("log")
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        return ax

    def plot_gp_kernel_variance(
        self,
        gp_data: Optional[Dict[str, Any]] = None,
        ax: Optional[plt.Axes] = None,
    ) -> plt.Axes:
        """
        Plot evolution of GP kernel variance.

        Args:
            gp_data: Optional dict with ``'iterations'`` and ``'kernel_variances'``
                (falls back to ``self.results.get_gp_data()`` if ``None``).
            ax: Matplotlib axes to plot on (creates a new figure if ``None``).

        Returns:
            The matplotlib axes object.
        """
        if ax is None:
            _, ax = plt.subplots(
                1, 1, figsize=(10 * self.figsize_scale, 6 * self.figsize_scale)
            )

        if gp_data is None:
            gp_data = self.results.get_gp_data()

        if not gp_data or "iterations" not in gp_data or "kernel_variances" not in gp_data:
            return self._render_empty(
                ax,
                'Invalid GP data format\nNeed "iterations" and "kernel_variances" keys',
                "GP Kernel Variance Evolution",
            )

        iterations = np.asarray(gp_data["iterations"])
        kernel_variances = np.asarray(gp_data["kernel_variances"], dtype=float)

        if len(iterations) == 0 or len(kernel_variances) == 0:
            return self._render_empty(
                ax, "No GP kernel variance data available", "GP Kernel Variance Evolution"
            )

        ax.plot(iterations, kernel_variances, color="C4", linewidth=2, label="Kernel Variance", alpha=0.85)
        ax.set_xlabel("Iteration")
        ax.set_ylabel("Kernel Variance")
        ax.set_title("GP Kernel Variance Evolution")
        ax.set_yscale("log")
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        return ax

    def plot_best_loglike_evolution(
        self,
        best_loglike_data: Optional[Dict[str, Any]] = None,
        ax: Optional[plt.Axes] = None,
        scatter_improvements: bool = False,
    ) -> plt.Axes:
        """
        Plot evolution of the best log-likelihood found so far.

        Args:
            best_loglike_data: Optional dict with ``'iterations'`` and ``'best_loglike'``
                (falls back to ``self.results.get_best_loglike_data()`` if ``None``).
            ax: Matplotlib axes to plot on (creates a new figure if ``None``).
            scatter_improvements: Highlight iterations where the best value improved.

        Returns:
            The matplotlib axes object.
        """
        if ax is None:
            _, ax = plt.subplots(
                1, 1, figsize=(8 * self.figsize_scale, 5 * self.figsize_scale)
            )

        if best_loglike_data is None:
            best_loglike_data = self.results.get_best_loglike_data()

        if (
            not best_loglike_data
            or "iterations" not in best_loglike_data
            or "best_loglike" not in best_loglike_data
        ):
            return self._render_empty(
                ax,
                'Invalid best log-likelihood data format\nNeed "iterations" and "best_loglike" keys',
                "Best Log-likelihood Evolution",
            )

        iterations = np.asarray(best_loglike_data["iterations"])
        best_loglike = np.asarray(best_loglike_data["best_loglike"], dtype=float)

        if len(iterations) == 0 or len(best_loglike) == 0:
            return self._render_empty(
                ax, "No best log-likelihood data available", "Best Log-likelihood Evolution"
            )

        ax.plot(iterations, best_loglike, color="C2", linewidth=2, label="Best log-likelihood", alpha=0.85)

        if scatter_improvements and len(best_loglike) > 1:
            improvements = np.diff(best_loglike) > 0
            if np.any(improvements):
                ax.scatter(
                    iterations[1:][improvements],
                    best_loglike[1:][improvements],
                    color="C3",
                    s=18,
                    marker="o",
                    alpha=0.7,
                    label="Improvements",
                )

        final_val = best_loglike[-1]
        ax.axhline(
            final_val,
            color="C2",
            linestyle="--",
            alpha=0.5,
            label=f"Final best = {final_val:.3f}",
        )

        ax.set_xlabel("Iteration")
        ax.set_ylabel("Best log-likelihood")
        ax.set_title("Best Log-likelihood Evolution")
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        return ax

    def plot_acquisition_evolution(
        self,
        acquisition_data: Optional[Dict[str, Any]] = None,
        ax: Optional[plt.Axes] = None,
    ) -> plt.Axes:
        """
        Plot the evolution of acquisition function values (on a base-10 log scale).

        Args:
            acquisition_data: Optional dict with ``'iterations'``, ``'values'``,
                and ``'functions'`` (falls back to ``self.results.get_acquisition_data()``).
            ax: Matplotlib axes to plot on (creates a new figure if ``None``).

        Returns:
            The matplotlib axes object.
        """
        if ax is None:
            _, ax = plt.subplots(
                1, 1, figsize=(10 * self.figsize_scale, 6 * self.figsize_scale)
            )

        if acquisition_data is None:
            acquisition_data = self.results.get_acquisition_data()

        if (
            not acquisition_data
            or "iterations" not in acquisition_data
            or len(acquisition_data["iterations"]) == 0
        ):
            return self._render_empty(
                ax, "No acquisition function data available", "Acquisition Function Evolution"
            )

        iterations = np.asarray(acquisition_data["iterations"])
        values = np.asarray(acquisition_data["values"], dtype=float)
        functions = list(acquisition_data["functions"])

        unique_functions = list(dict.fromkeys(functions))
        func_arr = np.asarray(functions)

        y_values: List[float] = []
        for func_name in unique_functions:
            mask = func_arr == func_name
            func_iterations = iterations[mask]
            func_values = values[mask]

            # LogEI is recorded in natural-log space; EI, WIPV, WIPStd are positive linear values.
            if func_name == "LogEI":
                plot_vals = func_values / np.log(10.0)
            else:
                plot_vals = np.log10(np.maximum(func_values, 1e-100))

            y_values.extend(plot_vals[np.isfinite(plot_vals)].tolist())
            ax.plot(
                func_iterations,
                plot_vals,
                "o-",
                label=func_name,
                alpha=0.8,
                markersize=4,
                linewidth=1.2,
            )

        if len(unique_functions) > 1:
            switch_points = [
                iterations[i]
                for i in range(1, len(functions))
                if functions[i] != functions[i - 1]
            ]
            for i, switch_iter in enumerate(switch_points):
                ax.axvline(
                    switch_iter,
                    color="C3",
                    linestyle="--",
                    alpha=0.5,
                    label="Function switch" if i == 0 else "",
                )

        if y_values:
            y_min, y_max = float(np.min(y_values)), float(np.max(y_values))
            ax.set_ylim(max(y_min - 1.0, -20.0), min(y_max + 1.0, 5.0))

        ax.set_xlabel("Iteration")
        ax.set_ylabel(r"Acquisition Value ($\log_{10}$)")
        ax.set_title("Acquisition Function Evolution")
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        return ax

    def plot_timing_breakdown(
        self,
        timing_data: Optional[Dict[str, Any]] = None,
        ax: Optional[plt.Axes] = None,
    ) -> plt.Axes:
        """
        Plot timing breakdown of different phases of the algorithm.

        Args:
            timing_data: Optional mapping of phase names to seconds, or a timing
                summary dict containing ``'phase_times'`` (falls back to
                ``self.results.get_timing_summary()`` if ``None``).
            ax: Matplotlib axes to plot on (creates a new figure if ``None``).

        Returns:
            The matplotlib axes object.
        """
        if ax is None:
            _, ax = plt.subplots(
                1, 1, figsize=(8 * self.figsize_scale, 6 * self.figsize_scale)
            )

        if timing_data is None:
            timing_summary = self.results.get_timing_summary()
            phase_times = {
                phase: float(t)
                for phase, t in timing_summary["phase_times"].items()
                if t > 0
            }
            if timing_summary["total_runtime"] > 0:
                phase_times["Total Runtime"] = float(timing_summary["total_runtime"])
        elif "phase_times" in timing_data:
            phase_times = {
                phase: float(t)
                for phase, t in timing_data["phase_times"].items()
                if t > 0
            }
        else:
            phase_times = {phase: float(t) for phase, t in timing_data.items() if t > 0}

        if not phase_times:
            return self._render_empty(ax, "No timing data available", "Runtime Breakdown")

        phases = list(phase_times.keys())
        times = list(phase_times.values())
        max_time = max(times)

        bar_colors = [f"C{i % 10}" for i in range(len(phases))]
        bars = ax.bar(range(len(phases)), times, color=bar_colors, alpha=0.8)

        for bar, time_val in zip(bars, times):
            height = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                height + max_time * 0.015,
                f"{time_val:.1f}s",
                ha="center",
                va="bottom",
            )

        ax.set_xticks(range(len(phases)))
        ax.set_xticklabels(
            phases,
            rotation=45 if len(phases) > 1 else 0,
            ha="right" if len(phases) > 1 else "center",
        )
        ax.set_ylim(0, max_time * 1.12)
        ax.set_ylabel("Time (seconds)")
        ax.set_title("Runtime Breakdown" if len(phases) > 1 else "Runtime Information")
        ax.grid(True, alpha=0.3, axis="y")
        return ax

    def plot_convergence_diagnostics(
        self,
        convergence_data: Optional[Dict[str, Any]] = None,
        ax: Optional[plt.Axes] = None,
    ) -> plt.Axes:
        """
        Plot convergence diagnostics including thresholds and ``delta`` evolution.

        Args:
            convergence_data: Optional dict with ``'convergence_history'``
                (uses ``self.results`` if ``None``).
            ax: Matplotlib axes to plot on (creates a new figure if ``None``).

        Returns:
            The matplotlib axes object.
        """
        if ax is None:
            _, ax = plt.subplots(
                1, 1, figsize=(8 * self.figsize_scale, 5 * self.figsize_scale)
            )

        convergence_history = (
            convergence_data.get("convergence_history", [])
            if convergence_data is not None
            else self.results.convergence_history
        )

        if not convergence_history:
            return self._render_empty(
                ax, "No convergence history available", "Convergence Diagnostics"
            )

        iterations = [_get_conv_field(c, "iteration") for c in convergence_history]
        deltas = [_get_conv_field(c, "delta") for c in convergence_history]
        thresholds = [_get_conv_field(c, "threshold") for c in convergence_history]
        converged_flags = [_get_conv_field(c, "converged", False) for c in convergence_history]

        ax.plot(iterations, deltas, color="C0", linewidth=2, label=r"$\Delta \log Z$", alpha=0.85)
        ax.plot(iterations, thresholds, color="C3", linestyle="--", linewidth=2, label="Threshold", alpha=0.75)

        conv_points = [
            (it, delta)
            for it, delta, conv in zip(iterations, deltas, converged_flags)
            if conv
        ]
        if conv_points:
            conv_its, conv_deltas = zip(*conv_points)
            ax.scatter(
                conv_its,
                conv_deltas,
                color="C2",
                s=50,
                marker="o",
                zorder=5,
                label="Converged points",
            )

        ax.set_xlabel("Iteration")
        ax.set_ylabel(r"$\Delta \log Z$")
        ax.set_title("Convergence Diagnostics")
        ax.set_yscale("log")
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        return ax

    def plot_kl_divergences(
        self,
        kl_data: Optional[Dict[str, Any]] = None,
        ax: Optional[plt.Axes] = None,
        annotate: bool = False,
    ) -> plt.Axes:
        """
        Plot successive KL divergences between nested-sampling iterations.

        Args:
            kl_data: Optional dict with ``'successive_kl'`` (uses ``self.results`` if ``None``).
            ax: Matplotlib axes to plot on (creates a new figure if ``None``).
            annotate: Whether to display an explanatory text box on the axes.

        Returns:
            The matplotlib axes object.
        """
        if ax is None:
            _, ax = plt.subplots(
                1, 1, figsize=(8 * self.figsize_scale, 5 * self.figsize_scale)
            )

        def _cap_kl(val: float, cap: float = 1e3) -> float:
            if np.isfinite(val) and val >= 0:
                return min(float(val), cap)
            return cap

        sources = [
            ("reverse", "Reverse KL", "C3"),
            ("forward", "Forward KL", "C0"),
            ("symmetric", "Symmetric KL", "C2"),
        ]

        successive_kl = (
            kl_data.get("successive_kl", [])
            if kl_data is not None
            else getattr(self.results, "successive_kl", [])
        )

        if not successive_kl:
            return self._render_empty(
                ax, "No successive KL divergence data available", "Successive KL Divergences"
            )

        for value_key, label, color in sources:
            iterations = [entry.get("iteration", 0) for entry in successive_kl]
            values = [_cap_kl(entry.get(value_key, np.nan)) for entry in successive_kl]
            ax.plot(
                iterations,
                values,
                "o-",
                color=color,
                label=label,
                linewidth=2,
                markersize=5,
                alpha=0.85,
            )

        ax.set_xlabel("Iteration")
        ax.set_ylabel("KL Divergence")
        ax.set_title("Successive KL Divergences")
        ax.set_yscale("log")
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))

        if annotate:
            ax.text(
                0.02,
                0.98,
                "KL divergences between successive NS iterations\nInvalid values capped at 1000",
                transform=ax.transAxes,
                va="top",
                ha="left",
                bbox=dict(boxstyle="round", facecolor="C1", alpha=0.15),
            )

        return ax

    def plot_summary_stats(self, ax: Optional[plt.Axes] = None) -> plt.Axes:
        """
        Plot key summary statistics as a formatted text panel.

        Args:
            ax: Matplotlib axes to plot on (creates a new figure if ``None``).

        Returns:
            The matplotlib axes object.
        """
        if ax is None:
            _, ax = plt.subplots(
                1, 1, figsize=(6 * self.figsize_scale, 4 * self.figsize_scale)
            )

        stats_lines = [
            f"Dimensions: {self.ndim}D",
            f"Likelihood: {self.results.likelihood_name}",
        ]

        gp_size = self.results.gp_info.get("gp_training_set_size", "N/A")
        stats_lines.append(f"GP size: {gp_size}")

        classifier_used = self.results.gp_info.get("classifier_used", False)
        classifier_type = self.results.gp_info.get("classifier_type", "N/A")
        if classifier_used:
            stats_lines.append(f"Classifier: {classifier_type}")
            total_evals = self.results.gp_info.get("classifier_training_set_size", "N/A")
        else:
            stats_lines.append("Classifier: No")
            total_evals = gp_size

        stats_lines.append(f"Total evaluations: {total_evals}")

        if self.results.final_logz_dict:
            logz_data = self.results.final_logz_dict
            logz = logz_data.get("mean", np.nan)
            logz_err = logz_data.get("std", np.nan)
            if np.isnan(logz_err) and "upper" in logz_data and "lower" in logz_data:
                logz_err = (logz_data["upper"] - logz_data["lower"]) / 2.0

            if np.isfinite(logz):
                if np.isfinite(logz_err):
                    stats_lines.append(f"log Z = {logz:.4f} ± {logz_err:.4f}")
                else:
                    stats_lines.append(f"log Z = {logz:.4f}")

        timing_summary = self.results.get_timing_summary()
        total_runtime = timing_summary["total_runtime"]
        if total_runtime > 0:
            runtime_str = (
                f"{total_runtime / 3600:.2f} hours"
                if total_runtime > 3600
                else f"{total_runtime:.1f} seconds"
            )
            stats_lines.append(f"Runtime: {runtime_str}")

        stats_lines.extend(
            [
                f"Converged: {'Yes' if self.results.converged else 'No'}",
                f"Termination: {self.results.termination_reason}",
            ]
        )

        ax.text(
            0.08,
            0.92,
            "\n".join(stats_lines),
            transform=ax.transAxes,
            fontsize=11 * self.figsize_scale,
            verticalalignment="top",
            bbox=dict(boxstyle="round,pad=0.4", facecolor="C0", alpha=0.12),
        )
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")
        ax.set_title("Run Summary", loc="center")
        return ax

    def create_summary_dashboard(
        self,
        logz_data: Optional[Dict[str, Any]] = None,
        convergence_data: Optional[Dict[str, Any]] = None,
        kl_data: Optional[Dict[str, Any]] = None,
        gp_data: Optional[Dict[str, Any]] = None,
        best_loglike_data: Optional[Dict[str, Any]] = None,
        acquisition_data: Optional[Dict[str, Any]] = None,
        timing_data: Optional[Dict[str, Any]] = None,
        save_path: Optional[Union[str, Path]] = None,
        title: Optional[str] = None,
    ) -> plt.Figure:
        """
        Create a 3x3 diagnostic summary dashboard for a BOBE run.

        All data arguments are optional and automatically default to the
        corresponding tracking data stored on ``self.results``.

        Args:
            logz_data: Optional log evidence evolution data override.
            convergence_data: Optional convergence diagnostics data override.
            kl_data: Optional KL divergence data override.
            gp_data: Optional GP hyperparameter evolution data override.
            best_loglike_data: Optional best log-likelihood evolution data override.
            acquisition_data: Optional acquisition function evolution data override.
            timing_data: Optional timing breakdown data override.
            save_path: Optional path to save the figure.
            title: Optional custom title suffix (defaults to ``self.output_file``).

        Returns:
            The matplotlib figure object.
        """
        fig = plt.figure(figsize=(18 * self.figsize_scale, 18 * self.figsize_scale))
        gs = GridSpec(3, 3, figure=fig, hspace=0.35, wspace=0.3)

        # Top row: Evidence, GP lengthscales, GP kernel variance
        self.plot_evidence_evolution(logz_data=logz_data, ax=fig.add_subplot(gs[0, 0]))
        self.plot_gp_lengthscales(gp_data=gp_data, ax=fig.add_subplot(gs[0, 1]))
        self.plot_gp_kernel_variance(gp_data=gp_data, ax=fig.add_subplot(gs[0, 2]))

        # Middle row: Convergence, Best log-likelihood, Acquisition
        self.plot_convergence_diagnostics(
            convergence_data=convergence_data, ax=fig.add_subplot(gs[1, 0])
        )
        self.plot_best_loglike_evolution(
            best_loglike_data=best_loglike_data, ax=fig.add_subplot(gs[1, 1])
        )
        self.plot_acquisition_evolution(
            acquisition_data=acquisition_data, ax=fig.add_subplot(gs[1, 2])
        )

        # Bottom row: KL divergences, Timing breakdown, Summary stats
        self.plot_kl_divergences(kl_data=kl_data, ax=fig.add_subplot(gs[2, 0]))
        self.plot_timing_breakdown(timing_data=timing_data, ax=fig.add_subplot(gs[2, 1]))
        self.plot_summary_stats(ax=fig.add_subplot(gs[2, 2]))

        title_str = title if title is not None else self.output_file
        fig.suptitle(
            f"BOBE Summary: {title_str}",
            fontsize=18 * self.figsize_scale,
            y=0.95,
        )

        if save_path is not None:
            save_path = Path(save_path)
            save_path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(save_path, bbox_inches="tight")
            log.info(f"Saved summary dashboard to {save_path}")

        return fig

    def save_all_plots(
        self,
        output_dir: Optional[Union[str, Path]] = None,
        file_format: str = "pdf",
        **data_kwargs,
    ) -> List[Path]:
        """
        Save all individual diagnostic plots and the summary dashboard.

        Args:
            output_dir: Directory to save plots (defaults to ``self.results.save_dir``).
            file_format: File extension / format (default: ``'pdf'``).
            **data_kwargs: Optional data overrides forwarded to each plot method
                (``logz_data``, ``convergence_data``, ``kl_data``, ``gp_data``,
                ``best_loglike_data``, ``acquisition_data``, ``timing_data``).

        Returns:
            List of saved file paths.
        """
        out_dir = Path(self.results.save_dir) if output_dir is None else Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        base_name = Path(self.output_file).stem
        ext = file_format.lstrip(".")

        individual_specs = [
            ("evidence_evolution", lambda ax: self.plot_evidence_evolution(logz_data=data_kwargs.get("logz_data"), ax=ax)),
            ("convergence_diagnostics", lambda ax: self.plot_convergence_diagnostics(convergence_data=data_kwargs.get("convergence_data"), ax=ax)),
            ("kl_divergences", lambda ax: self.plot_kl_divergences(kl_data=data_kwargs.get("kl_data"), ax=ax)),
            ("gp_lengthscales", lambda ax: self.plot_gp_lengthscales(gp_data=data_kwargs.get("gp_data"), ax=ax)),
            ("gp_kernel_variance", lambda ax: self.plot_gp_kernel_variance(gp_data=data_kwargs.get("gp_data"), ax=ax)),
            ("best_loglike_evolution", lambda ax: self.plot_best_loglike_evolution(best_loglike_data=data_kwargs.get("best_loglike_data"), ax=ax)),
            ("acquisition_evolution", lambda ax: self.plot_acquisition_evolution(acquisition_data=data_kwargs.get("acquisition_data"), ax=ax)),
            ("timing_breakdown", lambda ax: self.plot_timing_breakdown(timing_data=data_kwargs.get("timing_data"), ax=ax)),
        ]

        saved_paths: List[Path] = []
        for plot_name, plot_fn in individual_specs:
            fig, ax = plt.subplots(
                1, 1, figsize=(8 * self.figsize_scale, 6 * self.figsize_scale)
            )
            plot_fn(ax)
            fig.tight_layout()
            save_path = out_dir / f"{base_name}_{plot_name}.{ext}"
            fig.savefig(save_path, bbox_inches="tight")
            plt.close(fig)
            saved_paths.append(save_path)
            log.info(f"Saved {plot_name} to {save_path}")

        dashboard_path = out_dir / f"{base_name}_summary_dashboard.{ext}"
        dashboard_fig = self.create_summary_dashboard(
            logz_data=data_kwargs.get("logz_data"),
            convergence_data=data_kwargs.get("convergence_data"),
            kl_data=data_kwargs.get("kl_data"),
            gp_data=data_kwargs.get("gp_data"),
            best_loglike_data=data_kwargs.get("best_loglike_data"),
            acquisition_data=data_kwargs.get("acquisition_data"),
            timing_data=data_kwargs.get("timing_data"),
            save_path=dashboard_path,
            title=data_kwargs.get("title"),
        )
        plt.close(dashboard_fig)
        saved_paths.append(dashboard_path)

        return saved_paths
