# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.0.0] - 2026-12-10

### Changed
- Refactored `BOBE`, `GP`, `ClassifierGP`, `Kernel`, `Classifier`, and samplers to an object-composition API (`BOBE(gp=GP(kernel=...), nested_sampler=..., mcmc_sampler=...)`) with `Surrogate`, `ClassifierMixin`, `Kernel`, `Classifier`, `InputTransform`, `NestedSampler`, and `MCMCSampler` ABCs.
- Reorganized surrogates, kernels, and samplers into `BOBE.surrogate`, `BOBE.kernels`, and `BOBE.samplers` subpackages (re-exported at top-level `BOBE`).
- Migrated `MLPClassifier` from Flax to Equinox + Optax (`BOBE[nn]`), rewrote `EllipsoidClassifier` with SciPy L-BFGS-B + analytic gradients and pure-JAX prediction (no Optax dependency), and made `EllipsoidClassifier` the default classifier for `ClassifierGP`.
- Dropped support for Python 3.10 (now requires Python >= 3.11, < 3.14).
- Removed the `tensorflow-probability` dependency and relaxed the upper `jax`/`jaxlib` version cap.
- Generalized `MaternKernel(n=...)` to support any half-integer smoothness `nu = n / 2` (default `n = 5`).
- Updated `BOBE.run()` so `acq` accepts a single string; multi-phase workflows now chain `run(..., close_pool=False)` calls followed by `bobe.close()`.
- Consolidated run checkpointing into a single unified `.pkl` file alongside `_summary.json` and GetDist chain/`.minimum` outputs.
- Made static round-robin MPI dispatch (`dynamic_dispatch=False`) the default for reproducible parallel runs.
- Upgraded WIPV/WIPStd batch selection with an exact rank-1 Schur-complement `FantasyCache` and `share_mc_points` option.

### Added
- Composable surrogate samplers: `DynestySampler` (default nested sampler), `BlackjaxNSSampler` and `NessaiSampler` (optional via `BOBE[samplers]`), and `NUTSSampler` (default MCMC sampler with optional importance reweighting).
- Static and adaptive principal-axes kernel rotation (`PrincipalAxesTransform`).
- Dual convergence criterion combining `logz_std < logz_threshold` with symmetric Gaussian KL divergence (`kl_convergence_threshold`).
- Configurable `logz_err_method` (`'mean_std'` or `'integral'`) on `NestedSampler` instances for GP-induced evidence uncertainty.
- GetDist-compatible `.minimum` and `.minimum.txt` best-fit output files.
- Fast vs. slow pytest split (`pytest` vs. `pytest --runslow`).

## [0.1.0] - 2026-01

### Added
- Initial release of BOBE
- Bayesian Optimization for Bayesian Evidence computation
- Gaussian Process surrogates with RBF and Matérn kernels
- Dimensionality-Scaled Log-Normal Prior (DSLP) and SAAS prior support for GP hyperparameters
- Classifier-enhanced GPs (SVM, Neural Network, Ellipsoid)
- Multiple acquisition functions (EI, LogEI, WIPV, WIPStd)
- MPI parallelization support for expensive likelihoods
- Cobaya integration for cosmological likelihoods
- Dynesty-based nested sampling on GP surrogates
- Comprehensive results management and visualization
- Example scripts for various test functions and cosmological likelihoods
