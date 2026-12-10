"""
Surrogate models and feasibility classifiers for BOBE.

Provides:

- :class:`Surrogate` and :class:`ClassifierMixin` abstract base classes
- :class:`GP` exact Gaussian Process surrogate
- :class:`ClassifierGP` GP surrogate coupled with a feasibility classifier
- :class:`Classifier`, :class:`SVMClassifier`, :class:`MLPClassifier`,
  and :class:`EllipsoidClassifier`
"""

from .base import SURROGATE_REGISTRY, ClassifierMixin, Surrogate
from .clf import (
    CLASSIFIER_REGISTRY,
    Classifier,
    EllipsoidClassifier,
    MLPClassifier,
    SVMClassifier,
)
from .clf_gp import ClassifierGP
from .gp import GP, FantasyCache, fast_update_cholesky, gp_mll, safe_noise_floor

__all__ = [
    "SURROGATE_REGISTRY",
    "Surrogate",
    "ClassifierMixin",
    "GP",
    "FantasyCache",
    "ClassifierGP",
    "CLASSIFIER_REGISTRY",
    "Classifier",
    "SVMClassifier",
    "MLPClassifier",
    "EllipsoidClassifier",
    "gp_mll",
    "fast_update_cholesky",
    "safe_noise_floor",
]
