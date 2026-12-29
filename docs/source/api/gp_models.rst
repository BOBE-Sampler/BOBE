Gaussian Process & Surrogate Models
===================================

BOBE uses an object-composition architecture for surrogate models: kernels, input transforms, and feasibility classifiers are configured as standalone objects and passed into :class:`~BOBE.surrogate.gp.GP` or :class:`~BOBE.surrogate.clf_gp.ClassifierGP`.

Surrogate Interfaces
--------------------

Abstract base classes defining the surrogate contract required by :class:`~BOBE.bo.BOBE`.

.. autoclass:: BOBE.surrogate.Surrogate
   :members:
   :undoc-members:
   :show-inheritance:

.. autoclass:: BOBE.surrogate.ClassifierMixin
   :members:
   :undoc-members:
   :show-inheritance:

Base GP Class
-------------

.. autoclass:: BOBE.surrogate.gp.GP
   :members:
   :undoc-members:
   :show-inheritance:

.. autoclass:: BOBE.surrogate.gp.FantasyCache
   :members:
   :undoc-members:

Gaussian Process with Classifier
---------------------------------

For handling constraints and invalid (``-inf``) likelihood regions.

.. autoclass:: BOBE.surrogate.clf_gp.ClassifierGP
   :members:
   :undoc-members:
   :show-inheritance:

Kernel Functions
----------------

BOBE uses object-oriented kernel implementations that own their hyperparameters, priors, bounds, and optional input transforms. Observation noise is owned by ``GP`` / ``ClassifierGP``.

.. autoclass:: BOBE.kernels.Kernel
   :members:
   :undoc-members:
   :show-inheritance:

.. autoclass:: BOBE.kernels.RBFKernel
   :members:
   :undoc-members:
   :show-inheritance:

.. autoclass:: BOBE.kernels.MaternKernel
   :members:
   :undoc-members:
   :show-inheritance:

Kernel Input Transforms
-----------------------

Static and adaptive principal-axes metric rotations for strongly correlated posteriors.

.. automodule:: BOBE.transforms
   :members:
   :undoc-members:
   :show-inheritance:

Classifier Module
-----------------

.. automodule:: BOBE.surrogate.clf
   :members:
   :undoc-members:
   :show-inheritance:


