"""
Abstract base classes for BOBE surrogate models.

Defines the ``Surrogate`` ABC and the optional ``ClassifierMixin`` ABC that
together specify the full interface required by the BOBE optimisation loop.
Custom surrogate implementations should subclass ``Surrogate`` (and optionally
``ClassifierMixin``) and implement all abstract methods.
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, Optional

import jax
import jax.numpy as jnp
import numpy as np

from ..utils.seed import get_numpy_rng

SURROGATE_REGISTRY: Dict[str, type] = {}


class Surrogate(ABC):
    """
    Abstract base class defining what BOBE requires from a surrogate model.

    Subclass this to create a custom surrogate. All ``@abstractmethod``
    members must be implemented; instantiation will raise ``TypeError``
    otherwise. ``isinstance(obj, Surrogate)`` works via normal inheritance.

    Concrete subclasses must also set the following instance attributes
    during ``__init__`` (or deferred initialization):

    Attributes
    ----------
    train_x : jnp.ndarray, shape (N, D)
        Training inputs in the unit cube.
    train_y : jnp.ndarray, shape (N, 1)
        Standardised training targets.
    y_mean : float
        Mean of the raw (unstandardised) training targets.
    y_std : float
        Std of the raw (unstandardised) training targets.
    ndim : int
        Input dimensionality.
    """

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        SURROGATE_REGISTRY[cls.__name__] = cls

    def initialize(self, ndim=None, param_bounds=None, param_names=None) -> None:
        """
        Optional deferred initialization hook called by ``BOBE`` with problem
        dimensionality, parameter bounds, and parameter names before initial
        data are added. Default is a no-op.
        """
        return None

    # --- Properties ---

    @property
    @abstractmethod
    def npoints(self) -> int:
        """Number of training points currently in the surrogate."""
        ...

    # --- Predictions ---

    @abstractmethod
    def predict_mean(self, x: jnp.ndarray) -> jnp.ndarray:
        """
        Predict the mean in *physical* (unstandardised) space.

        Accepts either a single point ``(D,)`` (returning a scalar) or a batch
        ``(M, D)`` (returning shape ``(M,)``). Kept separate from ``predict``
        so samplers (NUTS / Nested Sampling) can evaluate means without paying
        the cost of predictive variances.

        Parameters
        ----------
        x : jnp.ndarray, shape (D,) or (M, D)

        Returns
        -------
        jnp.ndarray
            Scalar for 1D input, or shape ``(M,)`` for 2D input.
        """
        ...

    @abstractmethod
    def predict(
        self,
        x: jnp.ndarray,
        *,
        standardized: bool = False,
        include_noise: bool = False,
    ) -> tuple[jnp.ndarray, jnp.ndarray]:
        """
        Predict ``(mean, var)`` for a single point ``(D,)`` or batch ``(M, D)``.

        Parameters
        ----------
        x : jnp.ndarray, shape (D,) or (M, D)
        standardized : bool, optional
            If ``False`` (default), return mean and variance in physical
            (unstandardised) space. If ``True``, return standardised mean and
            variance (used by EI / LogEI acquisition functions).
        include_noise : bool, optional
            If ``False`` (default), return latent function variance only.
            If ``True``, include observation noise variance in ``var``.

        Returns
        -------
        (mean, var) : tuple of jnp.ndarray
            Scalars for 1D input, or arrays of shape ``(M,)`` for 2D input.
        """
        ...

    def predict_var(
        self,
        x: jnp.ndarray,
        *,
        standardized: bool = False,
        include_noise: bool = False,
    ) -> jnp.ndarray:
        """
        Predict variance for a single point ``(D,)`` or batch ``(M, D)``.

        Defaults to ``self.predict(x, standardized=standardized, include_noise=include_noise)[1]``.
        """
        return self.predict(x, standardized=standardized, include_noise=include_noise)[1]

    def predict_cov(
        self,
        x: jnp.ndarray,
        *,
        include_noise: bool = False,
        standardized: bool = False,
    ) -> jnp.ndarray:
        """
        Predict the full posterior covariance matrix at a point ``(D,)`` or
        batch of points ``(M, D)`` in the unit cube.

        Parameters
        ----------
        x : jnp.ndarray, shape (D,) or (M, D)
            Evaluation points in unit-cube coordinates.
        include_noise : bool, optional
            If ``False`` (default), return the latent function covariance.
            If ``True``, include observation noise on the diagonal.
        standardized : bool, optional
            If ``False`` (default), return covariance in physical
            (unstandardised) units. If ``True``, return standardised covariance.

        Returns
        -------
        jnp.ndarray, shape (M, M)
            Symmetric posterior covariance matrix (shape ``(1, 1)`` for 1D input).
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not implement full posterior covariance prediction."
        )

    def sample_function_realisations(
        self,
        x: jnp.ndarray,
        n_realisations: int = 1,
        *,
        include_noise: bool = False,
        rng: Optional[np.random.Generator] = None,
    ) -> np.ndarray:
        """
        Draw correlated function realisations from the surrogate posterior in
        physical (unstandardised) space at points ``x`` in the unit cube.

        Samples are drawn using an exact symmetric eigendecomposition of
        :meth:`predict_cov` (clipping negative numerical round-off eigenvalues
        to zero), which handles singular or near-singular covariance matrices
        (e.g. duplicate points, noiseless training points, or infeasible
        classifier regions) without adding artificial jitter.

        Parameters
        ----------
        x : array-like, shape (D,) or (M, D)
            Evaluation points in unit-cube coordinates.
        n_realisations : int, optional
            Number of correlated function realisations to draw. Default is ``1``.
        include_noise : bool, optional
            If ``False`` (default), sample realisations of the latent function only.
            If ``True``, include observation noise.
        rng : numpy.random.Generator, optional
            Random number generator. Defaults to BOBE's global NumPy RNG
            (from :func:`~BOBE.utils.seed.get_numpy_rng`).

        Returns
        -------
        np.ndarray
            Function realisations with shape ``(n_realisations, M)`` for 2D input
            ``(M, D)``, or ``(n_realisations,)`` for 1D input ``(D,)``.
        """
        if n_realisations < 1:
            raise ValueError(f"n_realisations must be >= 1, got {n_realisations}")

        mean = np.asarray(self.predict_mean(x))
        single = mean.ndim == 0
        mean_1d = np.atleast_1d(mean)

        cov = np.asarray(self.predict_cov(x, include_noise=include_noise))
        evals, evecs = np.linalg.eigh(0.5 * (cov + cov.T))
        evals = np.clip(evals, 0.0, None)

        np_rng = rng if rng is not None else get_numpy_rng()
        z = np_rng.standard_normal((n_realisations, len(evals)))
        draws = mean_1d[None, :] + (z * np.sqrt(evals)[None, :]) @ evecs.T

        return draws[:, 0] if single else draws

    # --- Fantasy predictions for acquisition functions ---

    @abstractmethod
    def precompute_fantasy_cache(self, mc_points: jnp.ndarray) -> Any:
        """
        Precompute whatever the surrogate needs to efficiently evaluate
        ``fantasy_var`` for many candidate points against the same set of
        MC integration points.

        For an exact GP this is a ``FantasyCache`` (the posterior restricted to
        the MC points; see ``BOBE.surrogate.gp``).  For a sparse GP it might be
        inducing-point cross-covariances.  For a non-GP surrogate this
        can return ``None``.

        Parameters
        ----------
        mc_points : jnp.ndarray, shape (M, D)

        Returns
        -------
        Any
            Opaque cache object passed straight through to ``fantasy_var``.
        """
        ...

    @abstractmethod
    def fantasy_var(
        self,
        new_x: jnp.ndarray,
        mc_points: jnp.ndarray,
        cache: Any,
        *,
        include_noise: bool = False,
    ) -> jnp.ndarray:
        """
        Predictive variance at *mc_points* after hypothetically adding *new_x*
        to the training set (fantasy / one-step-lookahead prediction).

        Parameters
        ----------
        new_x : jnp.ndarray, shape (D,) or (1, D)
            Candidate point to add.
        mc_points : jnp.ndarray, shape (M, D)
            Points at which to evaluate the fantasy variance.
        cache : Any
            Output of ``precompute_fantasy_cache(mc_points)``.
        include_noise : bool, optional
            If ``False`` (default), return latent fantasy variance only.
            If ``True``, include observation noise variance.

        Returns
        -------
        jnp.ndarray, shape (M,)
            Fantasy variances in *physical* scale.
        """
        ...

    #: Set to ``True`` by surrogates that implement ``condition_fantasy_cache``.
    #: WIPV/WIPStd then select batches by conditioning the cache in place instead
    #: of copying the surrogate as a ``GP`` and calling ``update`` per batch point.
    supports_fantasy_conditioning: bool = False

    def fantasy_var_scan(
        self,
        mc_points: jnp.ndarray,
        cache: Any,
        *,
        include_noise: bool = False,
    ) -> jnp.ndarray:
        """
        Fantasy variances with every point in ``mc_points`` as the candidate,
        shape ``(M, M)``; row ``j`` equals
        ``fantasy_var(mc_points[j], mc_points, cache, include_noise=include_noise)``.

        Defaults to mapping ``fantasy_var`` over ``mc_points``; exact GP
        subclasses override this with an O(M^2) Schur-complement scan.
        """
        @jax.jit
        def mapped_fn(x):
            return self.fantasy_var(x, mc_points, cache, include_noise=include_noise)

        return jax.lax.map(mapped_fn, mc_points)

    def condition_fantasy_cache(
        self,
        cache: Any,
        new_x: jnp.ndarray,
        mc_points: Optional[jnp.ndarray] = None,
        *,
        new_mc_points: Optional[jnp.ndarray] = None,
    ) -> Any:
        """
        Optional. Return ``cache`` updated as if ``new_x`` had been added to the
        training set (the fantasised value is irrelevant for variances).

        If ``new_mc_points`` is provided, the conditioned posterior is built
        directly for ``new_mc_points``; otherwise ``cache`` is updated in place
        for the existing ``mc_points``.
        """
        raise NotImplementedError

    @abstractmethod
    def get_random_point(self, rng=None, nstd=None) -> np.ndarray:
        """
        Return a random point in the unit cube, optionally biased toward
        high-likelihood regions (used for acquisition warm-starts and
        sampler initialisation).

        Parameters
        ----------
        rng : numpy.random.Generator, optional
        nstd : float, optional
            Number of std deviations for biased sampling.

        Returns
        -------
        np.ndarray, shape (D,)
        """
        ...

    # --- Mutation ---

    @abstractmethod
    def update(self, new_x: jnp.ndarray, new_y: jnp.ndarray) -> None:
        """
        Add new training points, re-standardise targets, and recompute
        internal caches (e.g. Cholesky factor).
        """
        ...

    @abstractmethod
    def fit(self, x0: np.ndarray = None, maxiter: int = 500) -> dict:
        """
        Optimise hyperparameters.

        Returns
        -------
        dict
            Must contain at least ``'params'`` (best hyperparameters in log
            space) and ``'mll'`` (marginal log-likelihood at those params).
        """
        ...

    @abstractmethod
    def update_hyperparams(self, hyperparams: jnp.ndarray) -> None:
        """Set hyperparameters from a log-space vector returned by ``fit()``."""
        ...

    # --- Serialisation ---

    @abstractmethod
    def state_dict(self) -> Dict[str, Any]:
        """Return a complete, serialisable state dict for checkpointing."""
        ...

    @classmethod
    @abstractmethod
    def from_state_dict(cls, state: Dict[str, Any]) -> "Surrogate":
        """
        Reconstruct a surrogate instance from a state dict returned by
        ``state_dict()``.

        When called directly on ``Surrogate``, dispatches to the concrete
        subclass recorded in ``state['gp_class']``.
        """
        if cls is Surrogate:
            gp_class = state.get("gp_class")
            target_cls = SURROGATE_REGISTRY.get(gp_class)
            if target_cls is None:
                raise ValueError(
                    f"Unknown surrogate class '{gp_class}'. "
                    f"Registered surrogates: {list(SURROGATE_REGISTRY)}."
                )
            return target_cls.from_state_dict(state)
        raise NotImplementedError

    def save(self, filename: str = "gp") -> None:
        """Save the surrogate state to an ``.npz`` file using ``state_dict()``."""
        if not filename.endswith(".npz"):
            filename += ".npz"
        np.savez(filename, **self.state_dict())

    @classmethod
    def load(cls, filename: str, **kwargs) -> "Surrogate":
        """
        Load a surrogate from an ``.npz`` file saved with ``save()``.

        When called on ``Surrogate``, automatically dispatches to the concrete
        subclass recorded in the file's ``gp_class`` field.
        """
        if not filename.endswith(".npz"):
            filename += ".npz"
        try:
            data = np.load(filename, allow_pickle=True)
        except FileNotFoundError:
            raise FileNotFoundError(f"Could not find file {filename}")

        state = {}
        for key in data.files:
            value = data[key]
            if isinstance(value, np.ndarray) and value.shape == ():
                state[key] = value.item()
            else:
                state[key] = value
        state.update(kwargs)
        return cls.from_state_dict(state)

    def copy(self) -> "Surrogate":
        """Create an independent deep copy via ``state_dict()``."""
        return self.__class__.from_state_dict(self.state_dict())

    @abstractmethod
    def hyperparams_dict(self) -> Dict[str, Any]:
        """Return human-readable hyperparameters for logging."""
        ...

    @abstractmethod
    def get_hyperparams(self) -> jnp.ndarray:
        """Return current hyperparameters as a flat array (for fit restarts)."""
        ...

    @abstractmethod
    def get_hyperparam_bounds(self) -> jnp.ndarray:
        """Return log-space bounds for all optimisable hyperparameters, shape ``(2, P)``."""
        ...


class ClassifierMixin(ABC):
    """
    Optional abstract mixin for surrogates that embed a classifier.

    BOBE detects classifier support via
    ``isinstance(gp, ClassifierMixin)`` or ``hasattr(gp, 'train_classifier')``.

    Concrete subclasses must set the following instance attributes:

    Attributes
    ----------
    use_clf : bool
    clf_type : str
    clf_data_size : int
    clf_use_size : int
    probability_threshold : float
    """

    @abstractmethod
    def train_classifier(self) -> None:
        """Train or retrain the internal classifier."""
        ...
