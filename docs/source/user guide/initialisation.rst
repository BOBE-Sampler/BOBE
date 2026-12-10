Initialization Strategies
=========================

Before starting the Bayesian optimization loop, BOBE constructs an initial training set to fit
the Gaussian Process surrogate. You can combine up to three initialization sources in
:class:`~BOBE.bo.BOBE`:

1. **Sobol quasi-random points** (``n_sobol_init``, default ``4``):
   Space-filling scrambled Sobol sequence across the full prior box ``param_bounds``.
   When ``n_sobol_init > 0``, at least 2 points are drawn and evaluated in parallel across the MPI pool.

2. **Cobaya reference distribution points** (``n_cobaya_init``, default ``4``):
   Used automatically when ``loglikelihood`` is a :class:`~BOBE.likelihood.CobayaLikelihood`
   (or Cobaya YAML path/dict) and ``n_cobaya_init > 0``. Samples valid points from the ``ref``
   distributions defined in the Cobaya input file, helping seed the surrogate near the high-likelihood
   region in higher-dimensional cosmological models.

3. **User-provided warm-start points** (``init_train_x`` and ``init_train_y``):
   Pass pre-evaluated points in **physical parameter space** (shape ``(N, ndim)``) together with
   their log-likelihood values (shape ``(N,)`` or ``(N, 1)``). Both arguments must be supplied
   together; BOBE scales ``init_train_x`` into the unit cube automatically.

.. code-block:: python

   import numpy as np
   from BOBE import BOBE, GP, RBFKernel

   # Example: warm-start with pre-computed points plus 4 Sobol points
   init_x = np.array([[0.1, 0.2], [0.5, -0.3]])
   init_y = np.array([-1.2, -0.8])

   bobe = BOBE(
       loglikelihood=my_loglike,
       param_list=["x1", "x2"],
       param_bounds=np.array([[-4, 4], [-4, 4]]).T,
       gp=GP(kernel=RBFKernel()),
       n_sobol_init=4,
       init_train_x=init_x,
       init_train_y=init_y,
   )

Notes on Initialization
-----------------------

* **Empty surrogate required**: Pass an empty ``GP`` or ``ClassifierGP`` instance to ``BOBE``.
  Passing a surrogate that already contains training points raises ``ValueError`` — use
  ``init_train_x`` / ``init_train_y`` for custom starting data, or ``resume=True`` to continue
  from a checkpoint.
* **Duplicate filtering**: Any duplicate points across Sobol, Cobaya, and user-provided arrays
  are automatically removed before GP training.
* **At least one source required**: On a fresh start (``resume=False``), at least one of
  ``n_sobol_init > 0``, ``n_cobaya_init > 0`` (for Cobaya likelihoods), or
  ``init_train_x`` / ``init_train_y`` must provide initial points.
* **Initial GP fit**: After collecting initial points, BOBE trains the classifier (if using
  ``ClassifierGP`` and enough points are available) and runs a multi-restart GP hyperparameter fit.
