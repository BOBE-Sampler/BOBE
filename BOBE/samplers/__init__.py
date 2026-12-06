"""Object-composition surrogate samplers for BOBE.

Nested samplers:
- :class:`DynestySampler` (default, ``dynesty.NestedSampler``)
- :class:`BlackjaxNSSampler` (vectorised JAX nested slice sampling via ``blackjax.ns.nss``)
- :class:`NessaiSampler` (normalising-flow nested sampling with vectorised JAX batches)

Optional backends (``blackjax``, ``nessai``) are imported lazily inside ``run()``.
"""

from ._blackjax_ns import BlackjaxNSSampler
from ._dynesty import DynestySampler
from ._nessai import NessaiSampler
from ._nuts import sample_GP_NUTS
from .base import NestedSampler, build_surrogate_loglike, compute_integrals

__all__ = [
    "NestedSampler",
    "DynestySampler",
    "BlackjaxNSSampler",
    "NessaiSampler",
    "sample_GP_NUTS",
    "build_surrogate_loglike",
    "compute_integrals",
]
