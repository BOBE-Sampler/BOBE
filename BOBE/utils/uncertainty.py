"""
Posterior and evidence uncertainty propagation for BOBE surrogates.

Propagates GP surrogate uncertainty onto posterior samples using exact
correlated function realisations and importance reweighting, and computes
full-covariance log-evidence uncertainty.
"""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Union

from getdist import MCSamples
import numpy as np
from scipy.special import logsumexp

from .core import scale_from_unit, scale_to_unit
from .log import get_logger
from .results import BOBEResults
from .seed import get_numpy_rng

log = get_logger("uncertainty")


@dataclass
class PosteriorEnsemble:
    """
    Ensemble of importance-reweighted posteriors induced by correlated GP draws.

    Attributes
    ----------
    samples : np.ndarray, shape (M, D)
        Retained posterior sample coordinates in physical parameter space.
    base_weights : np.ndarray, shape (M,)
        Normalised baseline (GP-mean) posterior weights.
    draw_weights : np.ndarray, shape (M, S)
        Normalised importance-reweighted posterior weights for each of ``S``
        correlated GP function realisations.
    averaged_weights : np.ndarray, shape (M,)
        Bayesian posterior-averaged weights ``draw_weights.mean(axis=1)``.
    ess_base : float
        Effective sample size of ``base_weights``.
    ess_draws : np.ndarray, shape (S,)
        Importance-sampling effective sample size for each GP draw.
    delta_logz : np.ndarray, shape (S,)
        Correlated log-evidence shift ``log(sum_i w_i exp(delta_f_i^(s)))``
        for each GP draw relative to the baseline GP mean.
    logz_std : float
        GP-induced log-evidence standard deviation estimated according to
        ``logz_method`` (``'covariance'`` or ``'draws'``).
    logz_var : float
        GP-induced log-evidence variance (``logz_std ** 2``).
    param_names : list of str
        Parameter names matching the columns of ``samples``.
    param_labels : list of str
        LaTeX parameter labels (without surrounding ``$`` delimiters).
    param_bounds : np.ndarray, shape (2, D)
        Lower and upper physical parameter bounds.
    train_x_phys : np.ndarray, shape (N, D), optional
        GP training points mapped to physical parameter space.
    """

    samples: np.ndarray
    base_weights: np.ndarray
    draw_weights: np.ndarray
    averaged_weights: np.ndarray
    ess_base: float
    ess_draws: np.ndarray
    delta_logz: np.ndarray
    logz_std: float
    logz_var: float
    param_names: List[str]
    param_labels: List[str]
    param_bounds: np.ndarray
    train_x_phys: Optional[np.ndarray] = None

    @property
    def n_draws(self) -> int:
        """Number of correlated GP posterior realisations ``S``."""
        return int(self.draw_weights.shape[1])

    @property
    def ndim(self) -> int:
        """Parameter space dimensionality ``D``."""
        return int(self.samples.shape[1])

    def summary(self) -> Dict[str, Dict[str, float]]:
        """
        Compute per-parameter GP uncertainty summary statistics.

        Returns
        -------
        dict
            Mapping ``param_name -> {'mean', 'std', 'gp_mean_std',
            'gp_mean_std_frac', 'averaged_std', 'averaged_std_inflation'}``.
        """
        base_mean = self.base_weights @ self.samples
        base_std = np.sqrt(self.base_weights @ (self.samples - base_mean) ** 2)

        draw_means = self.draw_weights.T @ self.samples  # (S, D)
        gp_mean_std = draw_means.std(axis=0)

        avg_mean = self.averaged_weights @ self.samples
        avg_std = np.sqrt(self.averaged_weights @ (self.samples - avg_mean) ** 2)

        stats: Dict[str, Dict[str, float]] = {}
        for j, name in enumerate(self.param_names):
            sd = float(base_std[j])
            stats[name] = {
                "mean": float(base_mean[j]),
                "std": sd,
                "gp_mean_std": float(gp_mean_std[j]),
                "gp_mean_std_frac": float(gp_mean_std[j] / sd) if sd > 0.0 else 0.0,
                "averaged_std": float(avg_std[j]),
                "averaged_std_inflation": float(avg_std[j] / sd - 1.0) if sd > 0.0 else 0.0,
            }
        return stats

    def to_getdist_samples(
        self,
        weights: Optional[np.ndarray] = None,
        *,
        params: Optional[Sequence[str]] = None,
        label: str = "BOBE",
        settings: Optional[Dict[str, Any]] = None,
    ) -> MCSamples:
        """
        Wrap the ensemble samples (with chosen weights) as a GetDist ``MCSamples``.

        Parameters
        ----------
        weights : np.ndarray, shape (M,), optional
            Sample weights to use. Defaults to ``self.base_weights`` (pass
            ``self.averaged_weights`` or ``self.draw_weights[:, s]`` for the
            posterior average or an individual GP draw).
        params : sequence of str, optional
            Subset (and ordering) of ``self.param_names`` to include.
        label : str, optional
            GetDist sample label. Default is ``'BOBE'``.
        settings : dict, optional
            Optional GetDist analysis settings (e.g. ``smooth_scale_1D``).

        Returns
        -------
        getdist.MCSamples
        """
        w = self.base_weights if weights is None else weights
        if params is None:
            names = list(self.param_names)
            labels = list(self.param_labels)
            samples = self.samples
            bounds = self.param_bounds
        else:
            names = list(params)
            idx = [self.param_names.index(p) for p in names]
            labels = [self.param_labels[i] for i in idx]
            samples = self.samples[:, idx]
            bounds = self.param_bounds[:, idx]

        ranges = {name: (bounds[0, i], bounds[1, i]) for i, name in enumerate(names)}
        return MCSamples(
            samples=samples,
            weights=w,
            names=names,
            labels=labels,
            ranges=ranges,
            label=label,
            settings=settings,
        )


def _unpack_samples_source(
    source: Union[BOBEResults, MCSamples],
    param_bounds: Optional[np.ndarray] = None,
):
    """Extract samples, weights, names, labels, and bounds from BOBEResults or MCSamples."""
    if isinstance(source, BOBEResults):
        if source.final_samples is None or source.final_weights is None or len(source.final_samples) == 0:
            raise ValueError("results must contain non-empty final_samples and final_weights.")
        bounds = source.param_bounds if param_bounds is None else np.asarray(param_bounds)
        return (
            source.final_samples,
            source.final_weights,
            list(source.param_names),
            list(source.param_labels),
            bounds,
        )

    if isinstance(source, MCSamples):
        if source.samples is None or len(source.samples) == 0:
            raise ValueError("MCSamples must contain non-empty samples.")
        param_infos = source.getParamNames().names
        names = [p.name for p in param_infos]
        labels = [p.label or p.name for p in param_infos]
        if param_bounds is not None:
            bounds = np.asarray(param_bounds)
        else:
            lows = [source.ranges.getLower(n) for n in names]
            highs = [source.ranges.getUpper(n) for n in names]
            if any(lo is None or hi is None for lo, hi in zip(lows, highs)):
                raise ValueError(
                    "MCSamples is missing finite parameter ranges; pass `param_bounds` explicitly."
                )
            bounds = np.array([lows, highs])
        return source.samples, source.weights, names, labels, bounds

    raise TypeError(
        f"results must be a BOBEResults or getdist.MCSamples instance, got {type(source).__name__}."
    )


def compute_posterior_ensemble(
    gp,
    results: Union[BOBEResults, MCSamples],
    *,
    param_bounds: Optional[np.ndarray] = None,
    n_draws: int = 100,
    weight_threshold: float = 1e-10,
    max_points: Optional[int] = None,
    include_noise: bool = False,
    logz_method: str = "covariance",
    rng: Optional[np.random.Generator] = None,
) -> PosteriorEnsemble:
    """
    Propagate GP surrogate uncertainty onto posterior samples via importance
    reweighting of exact correlated GP function realisations.

    Draws ``n_draws`` correlated log-likelihood realisations
    ``f^(s) ~ GP(mu, Sigma_GP)`` at the retained posterior sample points using
    :meth:`~BOBE.surrogate.Surrogate.sample_function_realisations`, and
    reweights each baseline weight ``w_i`` by ``exp(f^(s)(theta_i) - mu(theta_i))``.

    Parameters
    ----------
    gp : Surrogate
        Fitted surrogate model implementing ``predict_mean`` and ``predict_cov``.
    results : BOBEResults or getdist.MCSamples
        Finalised BOBE results or GetDist ``MCSamples`` (e.g. loaded via
        ``getdist.loadMCSamples`` or ``results.get_getdist_samples()``).
    param_bounds : np.ndarray, shape (2, D), optional
        Physical parameter bounds used to map samples into the GP unit cube.
        Inferred automatically from ``results.param_bounds`` or
        ``MCSamples.ranges`` when ``None``.
    n_draws : int, optional
        Number of correlated GP posterior realisations to draw. Default is ``100``.
    weight_threshold : float, optional
        Retain baseline samples with normalised weight strictly greater than
        this threshold. Default is ``1e-10``.
    max_points : int, optional
        If provided and more than ``max_points`` samples pass
        ``weight_threshold``, uniformly subsample without replacement to
        ``max_points`` before forming the covariance matrix. ``None`` (default)
        uses all retained points with no approximation.
    include_noise : bool, optional
        Whether to include observation noise in the GP realisations. Default
        is ``False`` (latent epistemic GP uncertainty).
    logz_method : {'covariance', 'draws'}, optional
        Method used to populate ``logz_std`` and ``logz_var`` on the returned
        :class:`PosteriorEnsemble`:

        - ``'covariance'`` (default): analytical first-order full-covariance
          integral ``Var(logZ) = w^T Sigma_GP w`` via ``gp.predict_cov``.
        - ``'draws'``: empirical variance/std of the nonlinear GP-draw shifts
          ``delta_logz``.
    rng : numpy.random.Generator, optional
        Random number generator. Defaults to BOBE's global NumPy RNG.

    Returns
    -------
    PosteriorEnsemble
        Reweighted posterior ensemble and importance-sampling diagnostics.
    """
    if n_draws < 1:
        raise ValueError(f"n_draws must be >= 1, got {n_draws}")
    if logz_method not in ("covariance", "draws"):
        raise ValueError(
            f"logz_method must be 'covariance' or 'draws', got {logz_method!r}"
        )

    samples, weights, param_names, param_labels, bounds = _unpack_samples_source(
        results, param_bounds=param_bounds
    )
    total_w = np.sum(weights)
    if total_w <= 0.0 or not np.isfinite(total_w):
        raise ValueError("results weights must have a finite positive sum.")
    weights = weights / total_w

    mask = weights > weight_threshold
    if not np.any(mask):
        raise ValueError(
            f"No samples have normalised weight > weight_threshold ({weight_threshold})."
        )

    x_phys = samples[mask]
    w_base = weights[mask]

    np_rng = rng if rng is not None else get_numpy_rng()
    if max_points is not None and len(x_phys) > max_points:
        if max_points < 2:
            raise ValueError(f"max_points must be >= 2, got {max_points}")
        idx = np_rng.choice(len(x_phys), size=max_points, replace=False)
        x_phys = x_phys[idx]
        w_base = w_base[idx]

    w_base = w_base / np.sum(w_base)
    ess_base = float(1.0 / np.sum(w_base ** 2))

    u = scale_to_unit(x_phys, bounds)

    mu = np.asarray(gp.predict_mean(u))
    draws = gp.sample_function_realisations(
        u,
        n_realisations=n_draws,
        include_noise=include_noise,
        rng=np_rng,
    )
    delta_f = (draws - mu[None, :]).T  # shape (M, S)

    log_w = np.log(w_base)[:, None] + delta_f
    delta_logz = logsumexp(log_w, axis=0)
    draw_weights = np.exp(log_w - delta_logz[None, :])
    draw_weights /= draw_weights.sum(axis=0, keepdims=True)

    if logz_method == "covariance":
        cov = np.asarray(gp.predict_cov(u, include_noise=include_noise))
        logz_var = float(np.maximum(w_base @ cov @ w_base, 0.0))
        logz_std = float(np.sqrt(logz_var))
    else:
        logz_var = float(np.var(delta_logz))
        logz_std = float(np.sqrt(logz_var))

    ess_draws = 1.0 / np.sum(draw_weights ** 2, axis=0)
    averaged_weights = draw_weights.mean(axis=1)
    averaged_weights /= np.sum(averaged_weights)

    train_x_phys = None
    if getattr(gp, "train_x", None) is not None and len(gp.train_x) > 0:
        train_x_phys = scale_from_unit(np.asarray(gp.train_x), bounds)

    log.info(
        f"Computed posterior ensemble: M={len(x_phys)} pts, S={n_draws} draws, "
        f"logZ std={logz_std:.5f} ({logz_method}), "
        f"IS ESS median={np.median(ess_draws):.1f} / min={ess_draws.min():.1f} "
        f"(baseline ESS={ess_base:.1f})"
    )

    return PosteriorEnsemble(
        samples=x_phys,
        base_weights=w_base,
        draw_weights=draw_weights,
        averaged_weights=averaged_weights,
        ess_base=ess_base,
        ess_draws=ess_draws,
        delta_logz=delta_logz,
        logz_std=logz_std,
        logz_var=logz_var,
        param_names=param_names,
        param_labels=param_labels,
        param_bounds=bounds,
        train_x_phys=train_x_phys,
    )
