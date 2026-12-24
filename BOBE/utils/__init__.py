"""
Utilities package for BOBE.

This package contains utility modules for results management, plotting, 
logging, timing, and other helper functions.
"""

# Import key utilities for easy access
from .results import BOBEResults
from .uncertainty import PosteriorEnsemble, compute_posterior_ensemble
from .plot import BOBESummaryPlotter, plot_posterior_uncertainty
from .core import (
    DummyDistribution,
    make_distribution,
    scale_to_unit, 
    scale_from_unit, 
    renormalise_log_weights, 
    resample_equal,
    is_cluster_environment,
    get_R,
)
from .log import get_logger, setup_logging
from .seed import get_numpy_rng, get_jax_key, set_global_seed

__all__ = [
    # Results management
    'BOBEResults',
    # Plotting & posterior uncertainty
    'BOBESummaryPlotter', 'plot_posterior_uncertainty',
    'PosteriorEnsemble', 'compute_posterior_ensemble',
    # Core utilities
    'DummyDistribution', 'make_distribution',
    'scale_to_unit', 'scale_from_unit',
    'renormalise_log_weights', 'resample_equal', 'is_cluster_environment', 'get_R',
    # Logging
    'get_logger', 'setup_logging',
    # Random number generation
    'get_numpy_rng', 'get_jax_key', 'set_global_seed',
]
