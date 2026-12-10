Sampling the likelihood surrogate
==================================

BOBE uses an object-composition architecture for surrogate samplers: nested samplers
and MCMC samplers are configured as standalone objects and passed into
:class:`~BOBE.bo.BOBE` via ``nested_sampler`` and ``mcmc_sampler``.

Nested Samplers
---------------

Nested samplers evaluate the GP surrogate to estimate the Bayesian log-evidence
(``logZ``) and posterior samples.

.. autoclass:: BOBE.samplers.NestedSampler
   :members:
   :undoc-members:
   :show-inheritance:

.. autoclass:: BOBE.samplers.DynestySampler
   :members:
   :undoc-members:
   :show-inheritance:

.. autoclass:: BOBE.samplers.BlackjaxNSSampler
   :members:
   :undoc-members:
   :show-inheritance:

.. autoclass:: BOBE.samplers.NessaiSampler
   :members:
   :undoc-members:
   :show-inheritance:

MCMC Samplers
-------------

MCMC samplers generate posterior Monte Carlo samples from the GP surrogate for
``WIPStd`` / ``WIPV`` acquisition evaluation and final posterior fallback.

.. autoclass:: BOBE.samplers.MCMCSampler
   :members:
   :undoc-members:
   :show-inheritance:

.. autoclass:: BOBE.samplers.NUTSSampler
   :members:
   :undoc-members:
   :show-inheritance:

Utility Functions
-----------------

.. autofunction:: BOBE.samplers.build_surrogate_loglike

.. autofunction:: BOBE.samplers.compute_integrals
