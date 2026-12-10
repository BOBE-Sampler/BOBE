Acquisition Functions
=====================

Acquisition functions decide which point(s) in parameter space to evaluate next. BOBE supports
four built-in acquisition functions selected via the ``acq`` string argument to :meth:`~BOBE.bo.BOBE.run`:

* ``'wipstd'`` (:class:`~BOBE.acquisition.WIPStd`, **default**): Weighted Integrated Posterior
  Standard Deviation. Minimizes the expected GP predictive standard deviation weighted by the GP
  posterior. Its value acts as a fast proxy for the log-evidence uncertainty.
* ``'wipv'`` (:class:`~BOBE.acquisition.WIPV`): Weighted Integrated Posterior Variance. Minimizes
  the expected GP predictive variance weighted by the GP posterior.
* ``'ei'`` (:class:`~BOBE.acquisition.EI`): Expected Improvement over the current best observed
  value (controlled by exploration parameter ``zeta_ei``, default ``0.0``).
* ``'logei'`` (:class:`~BOBE.acquisition.LogEI`): Numerically stable logarithmic Expected
  Improvement [Ament et al. 2023], preferred over ``'ei'`` when EI values become very small.

Monte Carlo Integration Points (``WIPStd`` / ``WIPV``)
------------------------------------------------------

``WIPStd`` and ``WIPV`` approximate an integral over the emulated GP posterior using Monte Carlo samples
drawn at each iteration by the ``mcmc_sampler`` configured on :class:`~BOBE.bo.BOBE`:

* ``mcmc_sampler`` (passed to ``BOBE(...)``): Defaults to :class:`~BOBE.samplers.NUTSSampler`,
  which runs parallel NumPyro NUTS-HMC chains on the GP mean (configured via ``warmup_steps``,
  ``num_samples``, ``thinning``, ``num_chains``, and optional importance reweighting with
  ``reweight=True``, ``max_reweight_steps``, and ``ess_threshold``).
* Whenever periodic nested sampling happens, its equal-weighted posterior samples also seed
  the MCMC sampler for the subsequent acquisition step.
* ``mc_points_size`` (passed to ``run()``): Number of posterior samples subsampled for each
  acquisition evaluation (dimension-based default: ``min(512, 32 * ndim)``).

Batch Acquisition & Fantasy Conditioning
----------------------------------------

For ``WIPStd`` and ``WIPV``, setting ``batch_size > 1`` selects multiple points per iteration
using greedy kriging-believer batching so the true likelihood can be evaluated in parallel (e.g.
with MPI).

Exact GP surrogates (``GP`` and ``ClassifierGP``) implement ``condition_fantasy_cache``, using
exact rank-1 Schur-complement updates to condition on fantasised batch points without copying or
refactorising the GP Cholesky factor:

* ``share_mc_points=False`` (default): Draws a fresh subset of ``mc_points_size`` MC points for
  each point in the batch, encouraging broader coverage.
* ``share_mc_points=True``: Reuses the same MC subset across the batch via :math:`O(M^2)` rank-1
  downdates (faster, slightly less exploratory).

Note that ``EI`` and ``LogEI`` always acquire 1 point per iteration inside :meth:`~BOBE.bo.BOBE.run`.

Sequential Multi-Phase Runs
---------------------------

``acq`` must be a single string. To chain multiple phases — for example, a short ``'logei'``
warm-up to locate the mode followed by ``'wipstd'`` for evidence estimation — pass
``close_pool=False`` on all phases except the final one (or call :meth:`~BOBE.bo.BOBE.close`
explicitly afterward):

.. code-block:: python

   # Phase 1: locate the high-likelihood region with LogEI
   bobe.run(acq="logei", max_evals=40, close_pool=False)

   # Phase 2: refine the posterior and evidence with WIPStd
   results = bobe.run(acq="wipstd", max_evals=200, logz_threshold=0.05, close_pool=True)

Acquisition Optimizer
---------------------

Pass ``optimizer='scipy'`` (default, L-BFGS-B via ``scipy.optimize.minimize`` using JAX gradients)
or ``optimizer='optax'`` (requires ``optax``, installed with ``BOBE[nn]``) when initializing
:class:`~BOBE.bo.BOBE`.
