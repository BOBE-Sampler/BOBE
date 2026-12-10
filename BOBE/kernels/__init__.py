"""
Kernel implementations for Gaussian Process models.

All kernels inherit from the base :class:`Kernel` class and implement the
``covariance()`` method. JAX JIT compilation is handled at higher levels
(acquisition functions, optimization).
"""

from .base import (
    KERNEL_REGISTRY,
    DummyDistribution,
    Kernel,
    make_distribution,
    saas_prior_logprob,
)
from .matern import MaternKernel
from .rbf import RBFKernel, rbf_from_sqdist

__all__ = [
    "KERNEL_REGISTRY",
    "DummyDistribution",
    "Kernel",
    "RBFKernel",
    "MaternKernel",
    "make_distribution",
    "saas_prior_logprob",
    "rbf_from_sqdist",
]
