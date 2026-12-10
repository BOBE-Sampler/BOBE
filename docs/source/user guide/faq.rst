Frequently Asked Questions
==========================

When should I use BOBE instead of standard nested sampling or MCMC?
-------------------------------------------------------------------

BOBE is most beneficial when each likelihood evaluation takes ~1 second or more and you have no more than
~15–20 parameters (higher dimensions can still work for simple posteriors). If your likelihood evaluates
in milliseconds, the GP training and acquisition overhead will outweigh the savings in likelihood calls.

Why do I get ``ValueError: A surrogate instance (gp) must be provided``?
------------------------------------------------------------------------

BOBE uses an object-composition API. On a fresh start (``resume=False``), you must explicitly pass
an empty surrogate instance such as ``gp=GP(kernel=RBFKernel())`` or
``gp=ClassifierGP(kernel=RBFKernel())`` to :class:`~BOBE.bo.BOBE`.
Passing ``use_clf=True`` or ``clf_type=...`` directly to ``BOBE(...)`` is no longer supported.

When should I use ``ClassifierGP`` instead of ``GP``?
-----------------------------------------------------

Use :class:`~BOBE.surrogate.clf_gp.ClassifierGP` whenever your likelihood can fail, return ``-inf`` /
``minus_inf``, or span extreme dynamic ranges (such as cosmological likelihoods through Cobaya).
:class:`~BOBE.surrogate.clf.EllipsoidClassifier` (the default) and
:class:`~BOBE.surrogate.clf.SVMClassifier` both work out of the box with no extra dependencies;
:class:`~BOBE.surrogate.clf.MLPClassifier` is available after installing ``pip install 'BOBE[nn]'``.

How do I configure the nested sampler or MCMC sampler?
------------------------------------------------------

Pass a :class:`~BOBE.samplers.NestedSampler` instance (default :class:`~BOBE.samplers.DynestySampler`;
also :class:`~BOBE.samplers.BlackjaxNSSampler` and :class:`~BOBE.samplers.NessaiSampler` with
``pip install 'BOBE[samplers]'``) via ``nested_sampler`` and an :class:`~BOBE.samplers.MCMCSampler`
instance (default :class:`~BOBE.samplers.NUTSSampler`, with optional importance reweighting via
``NUTSSampler(reweight=True)``) via ``mcmc_sampler`` when initializing :class:`~BOBE.bo.BOBE`.

How do I choose ``run()`` settings for my problem?
--------------------------------------------------

All major ``run()`` parameters default to dimension-scaled values via
:func:`~BOBE.bo.get_dimension_based_defaults`:

.. code-block:: python

   from BOBE import get_dimension_based_defaults

   print(get_dimension_based_defaults(ndim=6))

Start with these defaults and override ``logz_threshold``, ``max_evals``, or ``batch_size`` as
needed. For higher-dimensional problems (10+ parameters), relaxing ``logz_threshold`` to
``0.1``–``0.5`` is often practical.

How do I run a two-phase workflow (e.g. ``LogEI`` then ``WIPStd``)?
-------------------------------------------------------------------

``acq`` accepts a single string (passing a list raises ``TypeError``). Chain sequential
:meth:`~BOBE.bo.BOBE.run` calls with ``close_pool=False`` on all phases except the last:

.. code-block:: python

   bobe.run(acq="logei", max_evals=40, close_pool=False)
   results = bobe.run(acq="wipstd", max_evals=200, close_pool=True)

Why does ``results`` equal ``None`` when running with MPI?
----------------------------------------------------------

In MPI mode, only rank 0 orchestrates the loop and returns the ``results`` dictionary; worker
ranks return ``None``. Always wrap post-processing in ``if results is not None:``.

My resumed run exited immediately without running new evaluations — why?
------------------------------------------------------------------------

If the checkpoint recorded that the previous run had already converged at some threshold
``prev_threshold``, calling ``run(logz_threshold=...)`` with ``logz_threshold >= prev_threshold``
skips the optimization loop and returns the saved results. Pass a strictly smaller
``logz_threshold`` to continue refining the surrogate.

How do I handle strongly correlated or degenerate parameters?
-------------------------------------------------------------

Attach a :class:`~BOBE.transforms.PrincipalAxesTransform` to your kernel — either statically from
an approximate covariance matrix (``PrincipalAxesTransform(covariance=cov)``) or adaptively
(``PrincipalAxesTransform(max_updates=3)``). See :doc:`gp` for examples.
