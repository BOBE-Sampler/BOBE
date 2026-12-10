"""Object-composition surrogate samplers for BOBE.

Nested samplers:
- :class:`DynestySampler` (default, ``dynesty.NestedSampler``)
- :class:`BlackjaxNSSampler` (vectorised JAX nested slice sampling via ``blackjax.ns.nss``)
- :class:`NessaiSampler` (normalising-flow nested sampling with vectorised JAX batches)

MCMC samplers:
- :class:`NUTSSampler` (default, NumPyro NUTS with optional importance reweighting)

Optional backends (``blackjax``, ``nessai``) are imported on instantiation.
"""

from ._blackjax_ns import BlackjaxNSSampler
from ._dynesty import DynestySampler
from ._nessai import NessaiSampler
from ._nuts import NUTSSampler
from .base import MCMCSampler, NestedSampler, build_surrogate_loglike, compute_integrals

__all__ = [
    "NestedSampler",
    "DynestySampler",
    "BlackjaxNSSampler",
    "NessaiSampler",
    "MCMCSampler",
    "NUTSSampler",
    "build_surrogate_loglike",
    "compute_integrals",
]
