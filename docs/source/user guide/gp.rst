Gaussian Process Models, Kernels, Classifiers & Transforms
==========================================================

BOBE uses an **object-composition API** for surrogate models: you configure a
:class:`~BOBE.kernels.Kernel` (optionally with a :class:`~BOBE.transforms.PrincipalAxesTransform`),
wrap it in :class:`~BOBE.surrogate.gp.GP` or :class:`~BOBE.surrogate.clf_gp.ClassifierGP` (with an optional
:class:`~BOBE.surrogate.clf.Classifier`), and pass that empty surrogate into :class:`~BOBE.bo.BOBE`.

Dimension-dependent setup (such as default lengthscales and dimension-scaled priors) is deferred
automatically until :class:`~BOBE.bo.BOBE` supplies the problem dimensionality, parameter bounds,
and parameter names.

Kernels
-------

Kernels manage their hyperparameters (``lengthscales``, ``kernel_variance``),
optimization bounds, prior specifications, and optional input transforms. Observation noise
(``noise_std``, in raw target units) is configured on :class:`~BOBE.surrogate.gp.GP` /
:class:`~BOBE.surrogate.clf_gp.ClassifierGP`.

RBF and Generalized Matérn Kernels
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* :class:`~BOBE.kernels.RBFKernel`: Squared-exponential (infinitely differentiable) kernel.
* :class:`~BOBE.kernels.MaternKernel`: Half-integer Matérn-:math:`(n/2)` kernel for any positive
  odd integer ``n`` (default ``n=5``, i.e. Matérn-5/2; also supports ``n=1``, ``3``, ``7``, etc.).

.. code-block:: python

   from BOBE import GP, RBFKernel, MaternKernel

   # Standard RBF kernel with default bounds and Uniform priors
   gp_rbf = GP(kernel=RBFKernel())

   # Matérn-3/2 kernel with DSLP lengthscale prior and fitted raw observation noise
   kernel = MaternKernel(n=3, lengthscale_prior="DSLP")
   gp_matern = GP(
       kernel=kernel,
       noise_std=0.05,
       noise_std_prior=None,        # Uniform prior over noise_std_bounds (default is "fixed")
       noise_std_bounds=(1e-4, 1.0),
   )

Hyperparameter Priors and Bounds
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

All kernels accept the following keyword arguments:

* ``lengthscale_bounds`` (default ``(0.01, 5.0)``), ``kernel_variance_bounds`` (default ``(1e-4, 1e4)``).
* ``lengthscale_prior``:

  * ``None`` (default): Uniform over ``lengthscale_bounds``.
  * ``'DSLP'``: Dimensionality-Scaled Log-Normal Prior :math:`\text{LogNormal}(\sqrt{2} + \tfrac{1}{2}\ln D, \sqrt{3})` [Hvarfner et. al. 2024].
  * ``'SAAS'``: Sparse Axis-Aligned Subspace hierarchical shrinkage prior (adds a ``tausq`` hyperparameter) [Eriksson and Jankowiak 2021].
  * ``dict``: Any NumPyro distribution specification, e.g. ``{"name": "LogNormal", "loc": 0.0, "scale": 1.0}``.

* ``kernel_variance_prior``: ``None`` (Uniform), ``'fixed'`` (do not optimize), or a NumPyro distribution ``dict``.

Observation noise is configured on ``GP`` / ``ClassifierGP`` in raw (physical) target standard-deviation units:

* ``noise_std`` (default ``0.0`` — noiseless, stabilized by standardised numerical jitter ``1e-8 + 1e-10 * kernel_variance``).
* ``noise_std_bounds`` (default ``(1e-4, 1e1)``).
* ``noise_std_prior``: ``'fixed'`` (default), ``None`` (Uniform over ``noise_std_bounds``), or a NumPyro distribution ``dict``.

Predictive variances and covariances (``predict``, ``predict_var``, ``predict_cov``,
``sample_function_realisations``), acquisition functions (``WIPStd`` / ``WIPV``), nested-sampling
``logZ`` uncertainty, and :func:`~BOBE.utils.uncertainty.compute_posterior_ensemble` all default to
``include_noise=False`` (epistemic uncertainty on the latent log-likelihood function). Note that
even when ``include_noise=False``, ``noise_std`` is still present in the GP training covariance
matrix :math:`K(X, X) + (\sigma_{\mathrm{obs}}^2 / y_{\mathrm{std}}^2 + \text{jitter}) I`, so it
still regularises the fit and widens the latent posterior uncertainty; setting
``include_noise=False`` only omits adding :math:`\sigma_{\mathrm{obs}}^2` onto the predictive
variance/covariance at test points (pass ``include_noise=True`` when predicting noisy observations).

Feasibility Classifiers (``ClassifierGP``)
------------------------------------------

When a likelihood can return ``-inf``, fail, or span huge dynamic ranges (common in cosmology),
use :class:`~BOBE.surrogate.clf_gp.ClassifierGP` instead of :class:`~BOBE.surrogate.gp.GP`. It trains a binary
feasibility classifier on all evaluated points (labelling points within ``clf_threshold`` of the
current maximum as feasible) and trains the GP only on points within ``gp_threshold`` of the
current maximum.

Three classifiers are built in:

* :class:`~BOBE.surrogate.clf.EllipsoidClassifier` (**default**): Quadratic/ellipsoidal decision boundary centered at the current best point, fitted with SciPy L-BFGS-B and analytic gradients with pure-JAX prediction. Always available (no optional extras).
* :class:`~BOBE.surrogate.clf.SVMClassifier`: RBF-kernel scikit-learn SVC with pure-JAX prediction. Always available (no optional extras).
* :class:`~BOBE.surrogate.clf.MLPClassifier`: Equinox multi-layer perceptron trained with Optax (requires ``pip install 'BOBE[nn]'``).

.. code-block:: python

   from BOBE import ClassifierGP, SVMClassifier, MLPClassifier, EllipsoidClassifier, RBFKernel

   # Uses EllipsoidClassifier() by default
   gp_default = ClassifierGP(
       kernel=RBFKernel(),
       clf_use_size=10,
       clf_threshold=100.0,
       gp_threshold=150.0,
   )

   gp_svm = ClassifierGP(
       kernel=RBFKernel(),
       classifier=SVMClassifier(gamma="scale", C=1e7),
   )

   # Requires pip install 'BOBE[nn]'
   gp_mlp = ClassifierGP(
       kernel=RBFKernel(),
       classifier=MLPClassifier(hidden_dims=(32, 32), dropout_rate=0.1),
   )

Kernel Rotation (``PrincipalAxesTransform``)
--------------------------------------------

Standard ARD kernels align lengthscales with the coordinate axes, which can struggle when
parameters exhibit strong linear degeneracies. :class:`~BOBE.transforms.PrincipalAxesTransform`
rotates the kernel metric into the principal axes of a covariance matrix (scaled to the unit cube)
while leaving the GP input coordinates unchanged.

Static Rotation
~~~~~~~~~~~~~~~

Provide a physical-space covariance matrix (for example, from a Fisher matrix or a preliminary run).
You may optionally restrict the rotation to a subset of parameters via ``rotation_dims`` (indices or parameter names):

.. code-block:: python

   import numpy as np
   from BOBE import GP, RBFKernel, PrincipalAxesTransform

   cov = np.array([[1.0, 0.9], [0.9, 1.0]])
   transform = PrincipalAxesTransform(covariance=cov)
   gp = GP(kernel=RBFKernel(input_transform=transform))

Adaptive Rotation
~~~~~~~~~~~~~~~~~

Set ``max_updates > 0`` to learn and update the rotation matrix from posterior MC samples during
the optimization loop. Updates are gated by:

1. ``current_evals >= min_evals`` and ``mean_acq_val <= acq_threshold`` (defaults to ``min(5, 2 * ndim / 10)``).
2. At least ``update_step`` iterations since the previous update, with a strictly smaller acquisition value.
3. Symmetric Gaussian KL divergence between the new and reference posterior covariances exceeding ``kl_threshold`` (default ``0.1``).

Whenever an update is accepted, BOBE forces a GP hyperparameter refit and saves a checkpoint.

.. code-block:: python

   from BOBE import GP, RBFKernel, PrincipalAxesTransform

   adaptive_transform = PrincipalAxesTransform(
       max_updates=3,
       update_dims=["ombh2", "omch2", "H0"],  # or omit to rotate all dimensions
       update_step=10,
       kl_threshold=0.1,
   )
   gp = GP(kernel=RBFKernel(input_transform=adaptive_transform))
