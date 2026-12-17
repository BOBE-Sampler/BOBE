"""
Summary plotting module for BOBE runtime visualization.

This module provides plotting utilities for analyzing BOBE runs, including
evidence evolution, GP hyperparameters, timing information, and convergence
diagnostics.
"""

from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple, Union

from getdist import MCSamples
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
import numpy as np
from scipy.interpolate import RegularGridInterpolator

from .log import get_logger
from .results import BOBEResults
from .uncertainty import PosteriorEnsemble, compute_posterior_ensemble

log = get_logger("plot")


def _get_conv_field(entry: Any, field: str, default: Any = None) -> Any:
    """Read a field from either a ``ConvergenceInfo`` object or a dict."""
    if isinstance(entry, dict):
        return entry.get(field, default)
    return getattr(entry, field, default)


def _format_latex_label(label: str) -> str:
    """Wrap a parameter label in math delimiters if not already wrapped."""
    if not (label.startswith("$") and label.endswith("$")):
        return f"${label}$"
    return label


def _hpd_levels_on_grid(density: np.ndarray, levels: Sequence[float]) -> List[float]:
    """Compute highest-posterior-density thresholds on a uniform 2D grid."""
    flat = np.sort(density.ravel())[::-1]
    total = float(flat.sum())
    if total <= 0.0:
        return [0.0 for _ in levels]
    cdf = np.cumsum(flat) / total
    thresholds = []
    for lv in levels:
        idx = min(int(np.searchsorted(cdf, lv)), len(flat) - 1)
        thresholds.append(float(flat[idx]))
    return thresholds


def _weighted_quantiles(
    values: np.ndarray, weights: np.ndarray, qs: Tuple[float, float]
) -> Tuple[float, float]:
    """Compute weighted lower/upper quantiles for a 1D sample array."""
    order = np.argsort(values)
    v = values[order]
    cdf = np.cumsum(weights[order])
    cdf /= cdf[-1]
    return float(np.interp(qs[0], cdf, v)), float(np.interp(qs[1], cdf, v))


def _evaluate_getdist_grids(
    mc_samples: MCSamples,
    param_names: Sequence[str],
    grids_1d: List[np.ndarray],
    grids_2d: Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray]],
    contour_levels: Sequence[float],
) -> Tuple[List[np.ndarray], Dict[Tuple[int, int], np.ndarray], Dict[Tuple[int, int], List[float]]]:
    """Evaluate 1D normalised KDEs and 2D KDEs + HPD thresholds from an ``MCSamples``."""
    ndim = len(param_names)
    p1_list: List[np.ndarray] = []
    for i, name in enumerate(param_names):
        d1 = mc_samples.get1DDensityGridData(name)
        xg = grids_1d[i]
        y = np.interp(xg, d1.x, d1.P, left=0.0, right=0.0)
        area = np.trapezoid(y, xg)
        if area > 0.0:
            y = y / area
        p1_list.append(y)

    p2_dict: Dict[Tuple[int, int], np.ndarray] = {}
    lvls_dict: Dict[Tuple[int, int], List[float]] = {}
    for row in range(1, ndim):
        for col in range(row):
            d2 = mc_samples.get2DDensityGridData(param_names[col], param_names[row])
            interp2d = RegularGridInterpolator(
                (d2.y, d2.x), d2.P, bounds_error=False, fill_value=0.0
            )
            X, Y = grids_2d[(row, col)]
            density = np.maximum(
                interp2d(np.column_stack([Y.ravel(), X.ravel()])).reshape(X.shape),
                0.0,
            )
            p2_dict[(row, col)] = density
            lvls_dict[(row, col)] = _hpd_levels_on_grid(density, contour_levels)

    return p1_list, p2_dict, lvls_dict


def plot_posterior_uncertainty(
    ensemble: PosteriorEnsemble,
    *,
    mode: Literal["bands", "spaghetti"] = "bands",
    params: Optional[Sequence[str]] = None,
    reference_samples: Optional[MCSamples] = None,
    reference_label: str = "Reference",
    show_averaged: bool = False,
    scatter_training: bool = False,
    contour_levels: Tuple[float, float] = (0.68, 0.95),
    band_quantiles: Tuple[Tuple[float, float], Tuple[float, float]] = ((0.16, 0.84), (0.05, 0.95)),
    n_spaghetti: int = 40,
    grid_size_1d: int = 200,
    grid_size_2d: int = 110,
    smooth_scale_1D: float = 0.3,
    smooth_scale_2D: float = 0.3,
    param_limits: Optional[Dict[str, Tuple[float, float]]] = None,
    figsize: Optional[Tuple[float, float]] = None,
    save_path: Optional[Union[str, Path]] = None,
) -> Tuple[plt.Figure, np.ndarray]:
    """
    Visualise GP-induced posterior uncertainty as a corner (triangle) plot.

    Supports two visualisation modes built from a :class:`PosteriorEnsemble`:

    - ``mode="bands"``: Shaded 1D marginal density ribbons (inner/outer
      ``band_quantiles``) and 2D contour uncertainty bands (excursion
      inclusion-probability annuli around each credible contour).
    - ``mode="spaghetti"``: Translucent ensemble of individual GP-draw
      1D marginals and 2D credible contours overlaid behind the GP mean.

    Parameters
    ----------
    ensemble : PosteriorEnsemble
        Reweighted posterior ensemble returned by
        :func:`~BOBE.utils.uncertainty.compute_posterior_ensemble`.
    mode : {'bands', 'spaghetti'}, optional
        Visualisation mode. Default is ``'bands'``.
    params : sequence of str, optional
        Subset (and ordering) of ``ensemble.param_names`` to plot. Defaults to
        all parameters in ``ensemble``.
    reference_samples : MCSamples, optional
        Optional GetDist ``MCSamples`` (e.g. MCMC reference) to overlay.
    reference_label : str, optional
        Legend label for ``reference_samples``. Default is ``'Reference'``.
    show_averaged : bool, optional
        Overlay the Bayesian posterior average (``ensemble.averaged_weights``).
        Default is ``False``.
    scatter_training : bool, optional
        Scatter ``ensemble.train_x_phys`` on 2D panels. Default is ``False``.
    contour_levels : tuple of float, optional
        Credible mass levels for 2D contours (inner, outer). Default is ``(0.68, 0.95)``.
    band_quantiles : tuple of (low, high) pairs, optional
        Inner and outer quantile intervals for ``mode='bands'``. Default is
        ``((0.16, 0.84), (0.05, 0.95))``.
    n_spaghetti : int, optional
        Maximum number of individual draw contours/curves drawn in
        ``mode='spaghetti'``. Default is ``40``.
    grid_size_1d : int, optional
        Number of grid points per 1D marginal axis. Default is ``200``.
    grid_size_2d : int, optional
        Number of grid points per axis for 2D KDE evaluation. Default is ``110``.
    smooth_scale_1D : float, optional
        GetDist ``smooth_scale_1D`` setting shared across all draws. Default is ``0.3``.
    smooth_scale_2D : float, optional
        GetDist ``smooth_scale_2D`` setting shared across all draws. Default is ``0.3``.
    param_limits : dict, optional
        Optional per-parameter ``(low, high)`` axis limits.
    figsize : tuple of float, optional
        Explicit ``(width, height)`` in inches. Defaults to scaling with ``len(params)``.
    save_path : str or Path, optional
        Optional path to save the figure via ``fig.savefig``.

    Returns
    -------
    (fig, axes) : tuple of (matplotlib.figure.Figure, np.ndarray)
        The matplotlib figure and 2D array of axes of shape ``(D_plot, D_plot)``.
    """
    if mode not in ("bands", "spaghetti"):
        raise ValueError(f"mode must be 'bands' or 'spaghetti', got {mode!r}")

    if params is None:
        plot_params = list(ensemble.param_names)
    else:
        plot_params = list(params)
        unknown = [p for p in plot_params if p not in ensemble.param_names]
        if unknown:
            raise ValueError(f"Unknown parameter(s) in params: {unknown}")
        if len(plot_params) == 0:
            raise ValueError("params must contain at least one parameter.")

    col_indices = [ensemble.param_names.index(p) for p in plot_params]
    plot_labels = [ensemble.param_labels[i] for i in col_indices]
    plot_bounds = ensemble.param_bounds[:, col_indices]
    x_sub = ensemble.samples[:, col_indices]
    ndim = len(plot_params)
    n_draws = ensemble.n_draws

    ref_sub = None
    ref_weights = None
    if reference_samples is not None:
        ref_names = reference_samples.getParamNames().list()
        missing = [p for p in plot_params if p not in ref_names]
        if missing:
            raise KeyError(f"reference_samples is missing parameters: {missing}")
        ref_cols = [ref_names.index(p) for p in plot_params]
        ref_sub = reference_samples.samples[:, ref_cols]
        ref_weights = reference_samples.weights / np.sum(reference_samples.weights)

    # Determine common per-parameter plot limits and evaluation grids
    param_limits = param_limits or {}
    limits: List[Tuple[float, float]] = []
    grids_1d: List[np.ndarray] = []
    for i, name in enumerate(plot_params):
        if name in param_limits:
            lo, hi = param_limits[name]
        else:
            b_lo, b_hi = _weighted_quantiles(x_sub[:, i], ensemble.base_weights, (0.002, 0.998))
            if ref_sub is not None:
                r_lo, r_hi = _weighted_quantiles(ref_sub[:, i], ref_weights, (0.002, 0.998))
                lo, hi = min(b_lo, r_lo), max(b_hi, r_hi)
            else:
                lo, hi = b_lo, b_hi
            pad = 0.18 * max(hi - lo, 1e-12)
            lo = max(plot_bounds[0, i], lo - pad)
            hi = min(plot_bounds[1, i], hi + pad)
        limits.append((lo, hi))
        grids_1d.append(np.linspace(lo, hi, grid_size_1d))

    grids_2d: Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray]] = {}
    for row in range(1, ndim):
        for col in range(row):
            xg = np.linspace(limits[col][0], limits[col][1], grid_size_2d)
            yg = np.linspace(limits[row][0], limits[row][1], grid_size_2d)
            grids_2d[(row, col)] = np.meshgrid(xg, yg, indexing="ij")

    mc_settings = {"smooth_scale_1D": smooth_scale_1D, "smooth_scale_2D": smooth_scale_2D}

    p1_mean, p2_mean, lvls_mean = _evaluate_getdist_grids(
        ensemble.to_getdist_samples(params=plot_params, settings=mc_settings),
        plot_params, grids_1d, grids_2d, contour_levels,
    )

    p1_avg = p2_avg = lvls_avg = None
    if show_averaged:
        p1_avg, p2_avg, lvls_avg = _evaluate_getdist_grids(
            ensemble.to_getdist_samples(ensemble.averaged_weights, params=plot_params, settings=mc_settings),
            plot_params, grids_1d, grids_2d, contour_levels,
        )

    p1_ref = p2_ref = lvls_ref = None
    if reference_samples is not None:
        p1_ref, p2_ref, lvls_ref = _evaluate_getdist_grids(
            reference_samples, plot_params, grids_1d, grids_2d, contour_levels,
        )

    # Evaluate GP draws on the shared grids
    p1_draws = [np.empty((n_draws, grid_size_1d)) for _ in range(ndim)]
    n_spag_draw = min(n_spaghetti, n_draws)
    pair_keys = [(r, c) for r in range(1, ndim) for c in range(r)]
    if mode == "bands":
        in_inner = {k: np.zeros((grid_size_2d, grid_size_2d), dtype=float) for k in pair_keys}
        in_outer = {k: np.zeros((grid_size_2d, grid_size_2d), dtype=float) for k in pair_keys}
        p2_draws = lvls_draws = None
    else:
        in_inner = in_outer = None
        p2_draws = {k: np.empty((n_spag_draw, grid_size_2d, grid_size_2d)) for k in pair_keys}
        lvls_draws = {k: np.empty((n_spag_draw, len(contour_levels))) for k in pair_keys}

    n_eval = n_draws if mode == "bands" else n_spag_draw
    for s in range(n_eval):
        draw_mc = ensemble.to_getdist_samples(
            ensemble.draw_weights[:, s], params=plot_params, settings=mc_settings
        )
        p1_s, p2_s, lvls_s = _evaluate_getdist_grids(
            draw_mc, plot_params, grids_1d, grids_2d, contour_levels,
        )
        for i in range(ndim):
            p1_draws[i][s] = p1_s[i]
        for key in pair_keys:
            if mode == "bands":
                in_inner[key] += (p2_s[key] >= lvls_s[key][0]).astype(float)
                in_outer[key] += (p2_s[key] >= lvls_s[key][1]).astype(float)
            else:
                p2_draws[key][s] = p2_s[key]
                lvls_draws[key][s] = lvls_s[key]

    if mode == "bands":
        q_inner = {k: v / n_draws for k, v in in_inner.items()}
        q_outer = {k: v / n_draws for k, v in in_outer.items()}

    if figsize is None:
        side = max(4.5, 2.2 * ndim)
        figsize = (side, side)

    fig, axes = plt.subplots(ndim, ndim, figsize=figsize, squeeze=False)
    fig.subplots_adjust(hspace=0.08, wspace=0.08)

    (inner_lo, inner_hi), (outer_lo, outer_hi) = band_quantiles
    pct_inner_lbl = f"{int(round(100 * contour_levels[0]))}%"
    pct_outer_lbl = f"{int(round(100 * contour_levels[1]))}%"

    for row in range(ndim):
        for col in range(ndim):
            ax = axes[row, col]
            if col > row:
                ax.axis("off")
                continue

            if row == col:
                xg = grids_1d[row]
                if mode == "bands":
                    lo_out, lo_in, hi_in, hi_out = np.percentile(
                        p1_draws[row],
                        [100 * outer_lo, 100 * inner_lo, 100 * inner_hi, 100 * outer_hi],
                        axis=0,
                    )
                    ax.fill_between(xg, lo_out, hi_out, color="C0", alpha=0.20, lw=0)
                    ax.fill_between(xg, lo_in, hi_in, color="C0", alpha=0.40, lw=0)
                else:
                    for s in range(n_spag_draw):
                        ax.plot(xg, p1_draws[row][s], color="C0", lw=0.7, alpha=0.25)

                ax.plot(xg, p1_mean[row], color="C0", lw=1.8)
                if p1_avg is not None:
                    ax.plot(xg, p1_avg[row], color="C1", lw=1.5, ls="--")
                if p1_ref is not None:
                    ax.plot(xg, p1_ref[row], color="k", lw=1.4)

                ax.set_xlim(*limits[row])
                ax.set_ylim(bottom=0)
                ax.set_yticks([])
                ax.xaxis.set_major_locator(MaxNLocator(4))
                if row < ndim - 1:
                    ax.set_xticklabels([])
                else:
                    ax.set_xlabel(_format_latex_label(plot_labels[col]))
                    if ndim > 2:
                        ax.tick_params(axis="x", labelrotation=35)
            else:
                X, Y = grids_2d[(row, col)]
                if mode == "bands":
                    qi = q_inner[(row, col)]
                    qo = q_outer[(row, col)]
                    ax.contourf(X, Y, qo, levels=[outer_hi, 1.01], colors=["C0"], alpha=0.10)
                    ax.contourf(X, Y, qi, levels=[outer_hi, 1.01], colors=["C0"], alpha=0.14)
                    ax.contourf(X, Y, qo, levels=[outer_lo, outer_hi], colors=["C0"], alpha=0.22)
                    ax.contourf(X, Y, qo, levels=[inner_lo, inner_hi], colors=["C0"], alpha=0.30)
                    ax.contourf(X, Y, qi, levels=[outer_lo, outer_hi], colors=["C0"], alpha=0.32)
                    ax.contourf(X, Y, qi, levels=[inner_lo, inner_hi], colors=["C0"], alpha=0.45)
                else:
                    for s in range(n_spag_draw):
                        ax.contour(
                            X, Y, p2_draws[(row, col)][s],
                            levels=sorted(lvls_draws[(row, col)][s]),
                            colors=["C0"],
                            linewidths=0.6,
                            alpha=0.24,
                        )

                ax.contour(
                    X, Y, p2_mean[(row, col)],
                    levels=sorted(lvls_mean[(row, col)]),
                    colors=["C0"],
                    linewidths=1.5,
                )
                if p2_avg is not None:
                    ax.contour(
                        X, Y, p2_avg[(row, col)],
                        levels=sorted(lvls_avg[(row, col)]),
                        colors=["C1"],
                        linewidths=1.35,
                        linestyles="--",
                    )
                if p2_ref is not None:
                    ax.contour(
                        X, Y, p2_ref[(row, col)],
                        levels=sorted(lvls_ref[(row, col)]),
                        colors=["k"],
                        linewidths=1.25,
                    )
                if scatter_training and ensemble.train_x_phys is not None:
                    tp = ensemble.train_x_phys[:, col_indices]
                    ax.scatter(tp[:, col], tp[:, row], s=12, color="C3", alpha=0.75, zorder=5)

                ax.set_xlim(*limits[col])
                ax.set_ylim(*limits[row])
                ax.xaxis.set_major_locator(MaxNLocator(4))
                ax.yaxis.set_major_locator(MaxNLocator(4))
                if row < ndim - 1:
                    ax.set_xticklabels([])
                else:
                    ax.set_xlabel(_format_latex_label(plot_labels[col]))
                    if ndim > 2:
                        ax.tick_params(axis="x", labelrotation=35)
                if col > 0:
                    ax.set_yticklabels([])
                else:
                    ax.set_ylabel(_format_latex_label(plot_labels[row]))

    # Build legend
    handles: List[Any] = [Line2D([0], [0], color="C0", lw=1.8, label="GP mean")]
    if mode == "bands":
        handles.append(
            Patch(
                facecolor="C0",
                alpha=0.45,
                label=f"{pct_inner_lbl} contour / 1D {int(round(100*inner_lo))}–{int(round(100*inner_hi))}% band",
            )
        )
        handles.append(
            Patch(
                facecolor="C0",
                alpha=0.22,
                label=f"{pct_outer_lbl} contour / 1D {int(round(100*outer_lo))}–{int(round(100*outer_hi))}% band",
            )
        )
    else:
        handles.append(
            Line2D([0], [0], color="C0", lw=1.0, alpha=0.5, label=f"GP draws ({n_spag_draw}/{n_draws})")
        )
    if show_averaged:
        handles.append(Line2D([0], [0], color="C1", lw=1.5, ls="--", label="Posterior average"))
    if reference_samples is not None:
        handles.append(Line2D([0], [0], color="k", lw=1.4, label=reference_label))
    if scatter_training and ensemble.train_x_phys is not None:
        handles.append(
            Line2D([0], [0], marker="o", color="w", markerfacecolor="C3", markersize=5.5, label="GP training pts")
        )

    if ndim == 1:
        axes[0, 0].legend(handles=handles, frameon=False)
    elif ndim == 2:
        axes[0, 1].legend(handles=handles, loc="center left", frameon=False)
    else:
        fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(0.90, 0.88), frameon=False)

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, bbox_inches="tight")
        log.info(f"Saved posterior uncertainty plot to {save_path}")

    return fig, axes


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
        return _format_latex_label(label)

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

    def plot_posterior_uncertainty(
        self,
        gp=None,
        *,
        ensemble: Optional[PosteriorEnsemble] = None,
        n_draws: int = 100,
        weight_threshold: float = 1e-10,
        max_points: Optional[int] = None,
        include_noise: bool = False,
        rng: Optional[np.random.Generator] = None,
        **plot_kwargs,
    ) -> Tuple[plt.Figure, np.ndarray]:
        """
        Visualise GP-induced posterior uncertainty for ``self.results``.

        Provide either a fitted surrogate ``gp`` (to compute a new
        :class:`PosteriorEnsemble` on the fly) or a precomputed ``ensemble``.
        Additional keyword arguments are forwarded to
        :func:`plot_posterior_uncertainty`.
        """
        if ensemble is None:
            if gp is None:
                raise ValueError("Provide either `gp` or a precomputed `ensemble`.")
            ensemble = compute_posterior_ensemble(
                gp,
                self.results,
                n_draws=n_draws,
                weight_threshold=weight_threshold,
                max_points=max_points,
                include_noise=include_noise,
                rng=rng,
            )
        return plot_posterior_uncertainty(ensemble, **plot_kwargs)
