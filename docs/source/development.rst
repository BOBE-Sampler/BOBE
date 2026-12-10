Development Guide
=================

This guide covers architecture, extension points, and testing guidelines for BOBE contributors.

Architecture Overview
---------------------

BOBE is built around clean abstract interfaces and object composition:

Core Modules
~~~~~~~~~~~~

* **Optimization Engine** (``BOBE/bo.py``): :class:`~BOBE.bo.BOBE` orchestrates initialization,
  GP refitting, acquisition batching, adaptive kernel rotation, periodic nested sampling,
  convergence checks, and unified checkpointing.
* **Surrogate Interfaces & Models** (``BOBE/surrogate/``):
  :class:`~BOBE.surrogate.Surrogate` and :class:`~BOBE.surrogate.ClassifierMixin` ABCs (``base.py``),
  implemented by :class:`~BOBE.surrogate.gp.GP` (with rank-1 :class:`~BOBE.surrogate.gp.FantasyCache`)
  and :class:`~BOBE.surrogate.clf_gp.ClassifierGP`.
* **Kernels & Input Transforms** (``BOBE/kernels/``, ``BOBE/transforms.py``):
  :class:`~BOBE.kernels.Kernel` ABC (``RBFKernel``, ``MaternKernel``) and
  :class:`~BOBE.transforms.InputTransform` ABC (``PrincipalAxesTransform``).
* **Feasibility Classifiers** (``BOBE/surrogate/clf.py``): :class:`~BOBE.surrogate.clf.Classifier` ABC
  implemented by ``EllipsoidClassifier`` (SciPy L-BFGS-B + pure-JAX prediction, default),
  ``SVMClassifier`` (scikit-learn + pure-JAX prediction), and ``MLPClassifier`` (Equinox + Optax).
* **Acquisition Functions** (``BOBE/acquisition.py``): ``AcquisitionFunction``,
  ``WeightedIntegratedPosteriorBase``, ``WIPStd``, ``WIPV``, ``EI``, ``LogEI``.
* **Samplers & Optimizers** (``BOBE/samplers/``, ``BOBE/optim.py``): :class:`~BOBE.samplers.NestedSampler`
  implementations (``DynestySampler``, ``BlackjaxNSSampler``, ``NessaiSampler``),
  :class:`~BOBE.samplers.MCMCSampler` (``NUTSSampler`` with optional importance reweighting),
  and SciPy / Optax gradient-based optimizers.
* **Likelihoods & Parallel Pool** (``BOBE/likelihood.py``, ``BOBE/pool.py``):
  ``Likelihood``, ``CobayaLikelihood``, and ``MPI_Pool``.
* **Utilities** (``BOBE/utils/``): ``results.py`` (``BOBEResults``), ``plot.py``
  (``BOBESummaryPlotter``), ``core.py``, ``log.py``, and ``seed.py``.

Extending BOBE
--------------

Custom Kernels
~~~~~~~~~~~~~~

Subclass :class:`~BOBE.kernels.Kernel` and implement ``covariance(self, xa, xb, include_noise=True)``.
Subclasses are automatically registered in ``KERNEL_REGISTRY`` for checkpoint serialization.
If your kernel introduces additional positive hyperparameters, declare ``extra_hyperparam_names``
and ``extra_hyperparam_bounds`` (and override ``state_dict`` / ``_init_kwargs_from_state`` if
needed):

.. code-block:: python

   import jax.numpy as jnp
   from BOBE.kernels import Kernel

   class CustomKernel(Kernel):
       def covariance(self, xa, xb, include_noise=True):
           xa = self._transform_inputs(xa) / self.lengthscales
           xb = self._transform_inputs(xb) / self.lengthscales
           dsq = self.sq_dist(xa, xb)
           K = self.kernel_variance * jnp.exp(-0.5 * dsq)
           if include_noise:
               K = K + self.noise * jnp.eye(K.shape[0])
           return K

Custom Classifiers
~~~~~~~~~~~~~~~~~~

Subclass :class:`~BOBE.surrogate.clf.Classifier` and implement ``is_fitted``, ``fit``,
``_predict_proba_single`` (pure JAX so it works inside ``jit``/``vmap``/``grad``),
``state_dict``, and ``from_state_dict``. Subclasses auto-register in ``CLASSIFIER_REGISTRY``.

Custom Surrogates
~~~~~~~~~~~~~~~~~

Subclass :class:`~BOBE.surrogate.Surrogate` (and optionally :class:`~BOBE.surrogate.ClassifierMixin`)
and implement all abstract methods (``npoints``, ``predict_mean``, ``predict``,
``precompute_fantasy_cache``, ``fantasy_var``, ``get_random_point``, ``update``, ``fit``,
``update_hyperparams``, ``state_dict``, ``from_state_dict``, ``hyperparams_dict``,
``get_hyperparams``, ``get_hyperparam_bounds``). Subclasses auto-register in ``SURROGATE_REGISTRY``.

Custom Acquisition Functions
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Subclass :class:`~BOBE.acquisition.AcquisitionFunction` (or
:class:`~BOBE.acquisition.WeightedIntegratedPosteriorBase` for posterior-integrated criteria),
implement ``fun`` and ``get_next_point``, and register the key in ``_acq_funcs`` in ``BOBE/bo.py``.

JAX Guidelines
--------------

* **64-bit precision**: ``BOBE/__init__.py`` enables ``jax.config.update("jax_enable_x64", True)``
  at import time. Keep likelihood and GP math compatible with ``float64``.
* **Pure functions**: Keep kernel evaluations, classifier ``_predict_proba_single``, and
  acquisition objectives pure JAX so ``jax.jit``, ``jax.vmap``, and ``jax.value_and_grad`` work.
* **Randomness**: Draw keys/RNGs via ``BOBE.utils.seed`` (``get_new_jax_key()`` and
  ``get_numpy_rng()``) so runs remain deterministic under ``seed``.
* **Debugging NaNs/Infs**:

.. code-block:: python

   import jax
   jax.config.update("jax_debug_nans", True)
   jax.config.update("jax_debug_infs", True)

Testing
-------

Install development dependencies and run ``pytest``:

.. code-block:: bash

   pip install -e ".[dev,nn]"

   # Fast unit tests (default; skips tests marked @pytest.mark.slow)
   pytest

   # Include slow end-to-end BO and determinism tests
   pytest --runslow

   # Run only slow tests
   pytest -m slow

Example unit test using the current API:

.. code-block:: python

   import jax.numpy as jnp
   from BOBE import GP, RBFKernel

   def test_gp_predict():
       X = jnp.array([[0.1, 0.2], [0.8, 0.9]])
       y = jnp.array([[-1.0], [-2.0]])
       gp = GP(kernel=RBFKernel(), train_x=X, train_y=y)
       gp.fit()
       mean, var = gp.predict(X)
       assert mean.shape == (2,)
       assert var.shape == (2,)

Documentation Standards
-----------------------

* Use NumPy-style docstrings with type annotations.
* Build docs locally before opening a PR:

.. code-block:: bash

   pip install -e ".[docs]"
   cd docs && make clean html

Release Checklist
-----------------

1. Update ``version`` in ``pyproject.toml``, ``BOBE/__init__.py``, and ``docs/source/conf.py``
2. Update ``CHANGELOG.md`` and ``docs/source/changelog.rst``
3. Run the full test suite (``pytest --runslow``)
4. Build and check the Sphinx documentation (``cd docs && make clean html``)
5. Tag and publish the release
