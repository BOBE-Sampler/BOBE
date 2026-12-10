Changelog
=========

All notable changes to BOBE will be documented in this file.

The format is based on `Keep a Changelog <https://keepachangelog.com/en/1.0.0/>`_,
and this project adheres to `Semantic Versioning <https://semver.org/spec/v2.0.0.html>`_.

[1.0.0] - 2026-12-10
--------------------

Changed
~~~~~~~
- Refactored ``BOBE``, ``GP``, ``ClassifierGP``, ``Kernel``, ``Classifier``, and samplers to an object-composition API (``BOBE(gp=GP(kernel=...), nested_sampler=..., mcmc_sampler=...)``) backed by ``Surrogate``, ``ClassifierMixin``, ``Kernel``, ``Classifier``, ``InputTransform``, ``NestedSampler``, and ``MCMCSampler`` ABCs
- Reorganized surrogates, kernels, and samplers into ``BOBE.surrogate``, ``BOBE.kernels``, and ``BOBE.samplers`` subpackages (all public classes remain re-exported at top-level ``BOBE``)
- Migrated ``MLPClassifier`` from Flax to Equinox + Optax (``BOBE[nn]``), rewrote ``EllipsoidClassifier`` with SciPy L-BFGS-B + analytic gradients and pure-JAX prediction (no Optax dependency), and made ``EllipsoidClassifier`` the default classifier for ``ClassifierGP``
- Dropped support for Python 3.10 (now requires Python >= 3.11, < 3.14)
- Removed the ``tensorflow-probability`` dependency and relaxed the upper ``jax`` / ``jaxlib`` version pin
- Generalized ``MaternKernel(n=...)`` to support any positive odd integer ``n`` (smoothness ``nu = n / 2``, default ``n = 5``)
- Updated ``BOBE.run()`` so ``acq`` accepts a single string; multi-phase workflows now chain ``run(..., close_pool=False)`` calls followed by ``bobe.close()``
- Consolidated checkpointing into a single unified ``.pkl`` file alongside ``_summary.json`` and GetDist chain/``.minimum`` files
- Made static round-robin MPI dispatch (``dynamic_dispatch=False``) the default for reproducible parallel runs
- Upgraded WIPV/WIPStd batch selection with an exact rank-1 Schur-complement ``FantasyCache`` and ``share_mc_points`` option

Added
~~~~~
- Composable surrogate samplers: :class:`~BOBE.samplers.DynestySampler` (default nested sampler), :class:`~BOBE.samplers.BlackjaxNSSampler` and :class:`~BOBE.samplers.NessaiSampler` (optional via ``BOBE[samplers]``), and :class:`~BOBE.samplers.NUTSSampler` (default MCMC sampler with optional importance reweighting)
- Static and adaptive principal-axes kernel rotation (:class:`~BOBE.transforms.PrincipalAxesTransform`)
- Dual convergence criterion requiring both ``logz_std < logz_threshold`` and symmetric Gaussian KL divergence ``< kl_convergence_threshold``
- Configurable ``logz_err_method`` (``'mean_std'`` or ``'integral'``) on :class:`~BOBE.samplers.NestedSampler` instances for GP-induced evidence uncertainty
- GetDist-compatible ``.minimum`` and ``.minimum.txt`` best-fit output files
- Fast vs. slow pytest test suite split (``pytest`` vs. ``pytest --runslow``)

[0.1.0] - 2026-01
-----------------

Initial release of BOBE (Bayesian Optimization for Bayesian Evidence).

Added
~~~~~
- Bayesian optimization for efficient Bayesian evidence estimation
- JAX-powered Gaussian Process surrogates with RBF and Matérn kernels
- GP lengthscale priors: DSLP (Dimensionality-Scaled Log-Normal Prior) and SAAS (Sparse Axis-Aligned Subspace)
- Classifier-augmented GP (SVM, neural network, ellipsoid) for filtering low-likelihood regions
- Acquisition functions: WIPV, WIPStd, EI, LogEI
- Nested sampling via Dynesty for evidence computation on GP surrogate
- Cobaya integration for cosmological likelihoods
- MPI parallelization for likelihood evaluations and GP fitting
- Result saving and visualization utilities
- Convergence monitoring via KL divergence and log-evidence thresholds
