"""
Feasibility classifiers for ClassifierGP.

Provides a common ``Classifier`` ABC with auto-registration and three concrete
implementations:

- ``SVMClassifier``: RBF-kernel scikit-learn SVC with pure-JAX prediction.
- ``MLPClassifier``: Equinox MLP trained with Optax (requires ``BOBE[nn]``).
- ``EllipsoidClassifier``: Quadratic/ellipsoidal boundary trained with SciPy
  L-BFGS-B and pure-JAX prediction (default classifier for ``ClassifierGP``).

All classifiers expose ``fit(x, y, **kwargs)``, pure-JAX ``predict_proba(x)``
(supporting both 1D ``(D,)`` and 2D ``(M, D)`` inputs inside ``jax.jit`` /
``jax.vmap`` / ``jax.grad``), and ``state_dict()`` / ``from_state_dict()``.
"""

from abc import ABC, abstractmethod
import io
from typing import Any, Dict, Optional, Sequence, Tuple, Union

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.svm import SVC

from ..utils.log import get_logger
from ..utils.seed import get_new_jax_key, get_numpy_rng

log = get_logger("clf")

try:
    import equinox as eqx
    EQX_AVAILABLE = True
except ImportError:
    EQX_AVAILABLE = False
    eqx = None
    log.debug("Equinox is not available. MLPClassifier requires it.")

try:
    import optax
    OPTAX_AVAILABLE = True
except ImportError:
    OPTAX_AVAILABLE = False
    optax = None
    log.debug("Optax is not available. MLPClassifier requires it.")


CLASSIFIER_REGISTRY: Dict[str, type] = {}


class Classifier(ABC):
    """Abstract base class for binary feasibility classifiers used by ``ClassifierGP``."""

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        CLASSIFIER_REGISTRY[cls.__name__] = cls

    @property
    @abstractmethod
    def is_fitted(self) -> bool:
        """Whether the classifier has been fitted and can make predictions."""
        ...

    @abstractmethod
    def fit(self, x: jnp.ndarray, y: jnp.ndarray, **kwargs) -> Dict[str, Any]:
        """Fit the classifier on unit-cube points ``x`` and binary labels ``y`` (0/1).

        Returns a dictionary of training metrics (also stored in ``self.metrics``).
        """
        ...

    @abstractmethod
    def _predict_proba_single(self, x: jnp.ndarray) -> jnp.ndarray:
        """Pure-JAX feasibility probability for a single point ``x`` of shape ``(D,)``."""
        ...

    def predict_proba(self, x: jnp.ndarray) -> jnp.ndarray:
        """Predict feasibility probability for a single point ``(D,)`` or batch ``(M, D)``."""
        if not self.is_fitted:
            raise RuntimeError(f"{type(self).__name__} has not been fitted yet.")
        x = jnp.asarray(x)
        if x.ndim == 1:
            return self._predict_proba_single(x)
        return jax.vmap(self._predict_proba_single)(x)

    @abstractmethod
    def state_dict(self) -> Dict[str, Any]:
        """Return a serializable dictionary capturing configuration and fitted state."""
        ...

    @classmethod
    def from_state_dict(cls, state: Dict[str, Any]) -> "Classifier":
        """Reconstruct a ``Classifier`` from a dict returned by ``state_dict()``.

        When called on ``Classifier``, dispatches to the concrete subclass recorded
        in ``state['classifier_class']``.
        """
        if cls is Classifier:
            clf_class = state.get("classifier_class")
            target_cls = CLASSIFIER_REGISTRY.get(clf_class)
            if target_cls is None:
                raise ValueError(
                    f"Unknown classifier class '{clf_class}'. "
                    f"Registered classifiers: {list(CLASSIFIER_REGISTRY)}."
                )
            return target_cls.from_state_dict(state)
        raise NotImplementedError


# -----------------------------------------------------------------------------
# SVMClassifier (scikit-learn SVC fit + pure-JAX RBF prediction)
# -----------------------------------------------------------------------------


class SVMClassifier(Classifier):
    """RBF-kernel Support Vector Machine classifier with pure-JAX prediction.

    Parameters
    ----------
    kernel : str, optional
        SVC kernel type. Only ``'rbf'`` is supported by the JAX evaluator.
    gamma : str or float, optional
        Kernel coefficient passed to ``sklearn.svm.SVC``. Default is ``'scale'``.
    C : float, optional
        Regularization parameter passed to ``sklearn.svm.SVC``. Default is ``1e7``.
    """

    def __init__(
        self,
        kernel: str = "rbf",
        gamma: Union[str, float] = "scale",
        C: float = 1e7,
    ):
        if kernel != "rbf":
            raise ValueError(
                f"SVMClassifier only supports kernel='rbf', got '{kernel}'."
            )
        self.kernel = kernel
        self.gamma = gamma
        self.C = float(C)

        self.support_vectors: Optional[np.ndarray] = None
        self.dual_coef: Optional[np.ndarray] = None
        self.intercept: Optional[float] = None
        self.gamma_eff: Optional[float] = None
        self.metrics: Dict[str, Any] = {}

    @property
    def is_fitted(self) -> bool:
        return self.support_vectors is not None

    def fit(self, x: jnp.ndarray, y: jnp.ndarray, **kwargs) -> Dict[str, Any]:
        x_np = np.asarray(x)
        y_np = np.asarray(y).reshape(-1)

        rng = get_numpy_rng()
        random_state = int(rng.integers(0, 2**31 - 1))
        clf = SVC(
            kernel=self.kernel,
            gamma=self.gamma,
            C=self.C,
            random_state=random_state,
        )
        clf.fit(x_np, y_np)

        self.support_vectors = clf.support_vectors_.copy()
        self.dual_coef = clf.dual_coef_[0].copy()
        self.intercept = float(clf.intercept_[0])
        self.gamma_eff = float(clf._gamma)

        self.metrics = {
            "n_support_vectors": int(self.support_vectors.shape[0]),
            "gamma": f"{self.gamma_eff:.2e}",
            "C": f"{self.C:.2e}",
            "intercept": f"{self.intercept:.2e}",
        }
        return self.metrics

    def _predict_proba_single(self, x: jnp.ndarray) -> jnp.ndarray:
        diff = self.support_vectors - x
        norm_sq = jnp.sum(diff ** 2, axis=1)
        kernel_vals = jnp.exp(-self.gamma_eff * norm_sq)
        decision = jnp.sum(self.dual_coef * kernel_vals) + self.intercept
        return jnp.where(decision >= 0, 1.0, 0.0)

    def state_dict(self) -> Dict[str, Any]:
        return {
            "classifier_class": type(self).__name__,
            "kernel": self.kernel,
            "gamma": self.gamma,
            "C": self.C,
            "support_vectors": (
                self.support_vectors.copy()
                if self.support_vectors is not None
                else None
            ),
            "dual_coef": (
                self.dual_coef.copy() if self.dual_coef is not None else None
            ),
            "intercept": self.intercept,
            "gamma_eff": self.gamma_eff,
            "metrics": dict(self.metrics),
        }

    @classmethod
    def from_state_dict(cls, state: Dict[str, Any]) -> "SVMClassifier":
        clf = cls(
            kernel=state.get("kernel", "rbf"),
            gamma=state.get("gamma", "scale"),
            C=state.get("C", 1e7),
        )
        if state.get("support_vectors") is not None:
            clf.support_vectors = np.asarray(state["support_vectors"], dtype=np.float64)
            clf.dual_coef = np.asarray(state["dual_coef"], dtype=np.float64)
            clf.intercept = float(state["intercept"])
            clf.gamma_eff = float(state["gamma_eff"])
        clf.metrics = dict(state.get("metrics") or {})
        return clf


# -----------------------------------------------------------------------------
# MLPClassifier (Equinox + Optax)
# -----------------------------------------------------------------------------

if EQX_AVAILABLE:
    class _EquinoxMLP(eqx.Module):
        """Internal Equinox MLP module; passing ``key=None`` disables dropout."""

        linear_layers: list
        dropout_rate: float = eqx.field(static=True)

        def __init__(
            self,
            input_dim: int,
            hidden_dims: tuple,
            dropout_rate: float,
            *,
            key: jax.Array,
        ):
            self.dropout_rate = float(dropout_rate)
            dims = [int(input_dim)] + [int(h) for h in hidden_dims] + [1]
            keys = jax.random.split(key, len(dims) - 1)
            self.linear_layers = [
                eqx.nn.Linear(dims[i], dims[i + 1], key=keys[i])
                for i in range(len(dims) - 1)
            ]

        def __call__(self, x: jnp.ndarray, key: Optional[jax.Array] = None) -> jnp.ndarray:
            for linear in self.linear_layers[:-1]:
                x = jax.nn.relu(linear(x))
                if key is not None and self.dropout_rate > 0.0:
                    key, subkey = jax.random.split(key)
                    mask = jax.random.bernoulli(subkey, 1.0 - self.dropout_rate, x.shape)
                    x = jnp.where(mask, x / (1.0 - self.dropout_rate), 0.0)
            return self.linear_layers[-1](x)
else:
    _EquinoxMLP = None


class MLPClassifier(Classifier):
    """Multi-layer perceptron binary classifier built with Equinox and Optax.

    Parameters
    ----------
    hidden_dims : sequence of int, optional
        Hidden layer widths. Default is ``(32, 32)``.
    dropout_rate : float, optional
        Dropout probability applied after hidden ReLU activations during
        training. Default is ``0.1``.
    lr : float, optional
        Learning rate for ``optax.adamw``. Default is ``1e-3``.
    weight_decay : float, optional
        Weight decay for ``optax.adamw``. Default is ``1e-4``.
    n_epochs : int, optional
        Maximum number of training epochs per restart. Default is ``1000``.
    batch_size : int, optional
        Mini-batch size. If ``None``, chooses ``64`` for ``N < 500`` and
        ``128`` otherwise.
    early_stop_patience : int, optional
        Stop a restart if validation loss does not improve for this many
        epochs. Set to ``0`` to disable early stopping. Default is ``50``.
    n_restarts : int, optional
        Number of training restarts; the first warm-starts from previous
        weights when dimensions match. Default is ``2``.
    val_frac : float, optional
        Fraction of samples held out for early stopping. Default is ``0.2``.
    """

    def __init__(
        self,
        hidden_dims: Sequence[int] = (32, 32),
        dropout_rate: float = 0.1,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        n_epochs: int = 1000,
        batch_size: Optional[int] = None,
        early_stop_patience: int = 50,
        n_restarts: int = 2,
        val_frac: float = 0.2,
    ):
        if not EQX_AVAILABLE or not OPTAX_AVAILABLE:
            missing = [
                name
                for name, avail in (("Equinox", EQX_AVAILABLE), ("Optax", OPTAX_AVAILABLE))
                if not avail
            ]
            raise ImportError(
                f"{' and '.join(missing)} {'is' if len(missing) == 1 else 'are'} required for MLPClassifier. "
                "Install with: pip install 'BOBE[nn]'"
            )
        if not (0.0 <= dropout_rate < 1.0):
            raise ValueError(f"dropout_rate must be in [0, 1), got {dropout_rate}.")
        if not (0.0 <= val_frac < 1.0):
            raise ValueError(f"val_frac must be in [0, 1), got {val_frac}.")
        if n_epochs < 1:
            raise ValueError(f"n_epochs must be >= 1, got {n_epochs}.")
        if n_restarts < 1:
            raise ValueError(f"n_restarts must be >= 1, got {n_restarts}.")
        if batch_size is not None and batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}.")

        self.hidden_dims = tuple(int(h) for h in hidden_dims)
        self.dropout_rate = float(dropout_rate)
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.n_epochs = int(n_epochs)
        self.batch_size = None if batch_size is None else int(batch_size)
        self.early_stop_patience = int(early_stop_patience)
        self.n_restarts = int(n_restarts)
        self.val_frac = float(val_frac)

        self._model = None
        self._input_dim: Optional[int] = None
        self.metrics: Dict[str, Any] = {}

    @property
    def is_fitted(self) -> bool:
        return self._model is not None

    def fit(self, x: jnp.ndarray, y: jnp.ndarray, **kwargs) -> Dict[str, Any]:
        x_arr = jnp.asarray(x)
        y_arr = jnp.asarray(y, dtype=x_arr.dtype).reshape(-1)
        n_samples, d = x_arr.shape

        batch_size = (
            self.batch_size
            if self.batch_size is not None
            else (64 if n_samples < 500 else 128)
        )
        rng = get_numpy_rng()

        use_early_stopping = (
            self.early_stop_patience > 0 and self.val_frac > 0.0 and n_samples > 4
        )
        if use_early_stopping:
            n_val = max(1, min(n_samples - 1, int(n_samples * self.val_frac)))
            val_idx = rng.choice(n_samples, size=n_val, replace=False)
            train_mask = np.ones(n_samples, dtype=bool)
            train_mask[val_idx] = False
            x_tr, y_tr = x_arr[train_mask], y_arr[train_mask]
            x_val, y_val = x_arr[val_idx], y_arr[val_idx]
        else:
            x_tr, y_tr = x_arr, y_arr
            x_val, y_val = None, None

        n_tr = int(x_tr.shape[0])
        steps = max(1, n_tr // batch_size)
        optimizer = optax.adamw(self.lr, weight_decay=self.weight_decay)

        @eqx.filter_jit
        def loss_fn(model, batch_x, batch_y, key):
            keys = jax.random.split(key, batch_x.shape[0])
            logits = jax.vmap(lambda xi, ki: model(xi, key=ki))(batch_x, keys)
            return optax.sigmoid_binary_cross_entropy(logits.squeeze(-1), batch_y).mean()

        @eqx.filter_jit
        def inference_loss(model, bx, by):
            logits = jax.vmap(model)(bx)
            return optax.sigmoid_binary_cross_entropy(logits.squeeze(-1), by).mean()

        @eqx.filter_jit
        def train_step(model, opt_state, batch_x, batch_y, key):
            loss_val, grads = eqx.filter_value_and_grad(loss_fn)(
                model, batch_x, batch_y, key
            )
            updates, new_opt_state = optimizer.update(
                grads, opt_state, eqx.filter(model, eqx.is_array)
            )
            return eqx.apply_updates(model, updates), new_opt_state, loss_val

        best_overall_loss = float("inf")
        best_overall_model = None
        best_overall_metrics: Dict[str, Any] = {}

        for restart in range(self.n_restarts):
            if restart == 0 and self._model is not None and self._input_dim == d:
                current_model = self._model
                log.debug(
                    f"[MLP Restart {restart + 1}/{self.n_restarts}] Warm-starting from previous weights"
                )
            else:
                current_model = _EquinoxMLP(
                    input_dim=d,
                    hidden_dims=self.hidden_dims,
                    dropout_rate=self.dropout_rate,
                    key=get_new_jax_key(),
                )
                log.debug(
                    f"[MLP Restart {restart + 1}/{self.n_restarts}] Random initialization"
                )

            opt_state = optimizer.init(eqx.filter(current_model, eqx.is_array))
            key = get_new_jax_key()

            best_val_loss = float("inf")
            best_restart_model = current_model
            patience_counter = 0
            epochs_trained = 0

            for epoch in range(self.n_epochs):
                perm = rng.permutation(n_tr)
                for step in range(steps):
                    idx = perm[step * batch_size : (step + 1) * batch_size]
                    key, subkey = jax.random.split(key)
                    current_model, opt_state, _ = train_step(
                        current_model, opt_state, x_tr[idx], y_tr[idx], subkey
                    )

                epochs_trained = epoch + 1

                if use_early_stopping:
                    val_loss = float(inference_loss(current_model, x_val, y_val))
                    if val_loss < best_val_loss:
                        best_val_loss = val_loss
                        best_restart_model = current_model
                        patience_counter = 0
                    else:
                        patience_counter += 1
                        if patience_counter >= self.early_stop_patience:
                            log.debug(
                                f"Early stopping at epoch {epochs_trained} "
                                f"(patience={self.early_stop_patience})"
                            )
                            break
                else:
                    best_restart_model = current_model

            final_loss = float(inference_loss(best_restart_model, x_arr, y_arr))
            metrics = {
                "train_loss": f"{final_loss:.2e}",
                "epochs": epochs_trained,
            }
            if use_early_stopping:
                metrics["val_loss"] = f"{best_val_loss:.2e}"

            if final_loss < best_overall_loss:
                best_overall_loss = final_loss
                best_overall_model = best_restart_model
                best_overall_metrics = metrics
                log.debug(
                    f"[MLP Restart {restart + 1}/{self.n_restarts}] "
                    f"New best train_loss: {final_loss:.4e}"
                )

        self._model = best_overall_model
        self._input_dim = int(d)
        self.metrics = best_overall_metrics
        return self.metrics

    def _predict_proba_single(self, x: jnp.ndarray) -> jnp.ndarray:
        return jax.nn.sigmoid(self._model(x).squeeze(-1))

    def state_dict(self) -> Dict[str, Any]:
        model_bytes = None
        if self._model is not None:
            buf = io.BytesIO()
            eqx.tree_serialise_leaves(buf, self._model)
            model_bytes = np.frombuffer(buf.getvalue(), dtype=np.uint8).copy()
        return {
            "classifier_class": type(self).__name__,
            "hidden_dims": list(self.hidden_dims),
            "dropout_rate": self.dropout_rate,
            "lr": self.lr,
            "weight_decay": self.weight_decay,
            "n_epochs": self.n_epochs,
            "batch_size": self.batch_size,
            "early_stop_patience": self.early_stop_patience,
            "n_restarts": self.n_restarts,
            "val_frac": self.val_frac,
            "input_dim": self._input_dim,
            "model_bytes": model_bytes,
            "metrics": dict(self.metrics),
        }

    @classmethod
    def from_state_dict(cls, state: Dict[str, Any]) -> "MLPClassifier":
        clf = cls(
            hidden_dims=state["hidden_dims"],
            dropout_rate=state["dropout_rate"],
            lr=state["lr"],
            weight_decay=state["weight_decay"],
            n_epochs=state["n_epochs"],
            batch_size=state.get("batch_size"),
            early_stop_patience=state["early_stop_patience"],
            n_restarts=state["n_restarts"],
            val_frac=state["val_frac"],
        )
        model_bytes = state.get("model_bytes")
        if model_bytes is not None:
            raw = np.asarray(model_bytes, dtype=np.uint8)
            if raw.size > 0:
                input_dim = int(state["input_dim"])
                template = _EquinoxMLP(
                    input_dim=input_dim,
                    hidden_dims=clf.hidden_dims,
                    dropout_rate=clf.dropout_rate,
                    key=jax.random.PRNGKey(0),
                )
                clf._model = eqx.tree_deserialise_leaves(io.BytesIO(raw.tobytes()), template)
                clf._input_dim = input_dim
        clf.metrics = dict(state.get("metrics") or {})
        return clf


# -----------------------------------------------------------------------------
# EllipsoidClassifier (SciPy L-BFGS-B fit + pure-JAX prediction)
# -----------------------------------------------------------------------------


_ELLIPSOID_REGULARIZATIONS = ("adaptive_floor", "wishart")
_DEFAULT_ELLIPSOID_REG_STRENGTH = {
    "adaptive_floor": 1e-6,
    "wishart": 0.6,
}


def _inv_softplus_scalar(y: float) -> float:
    """Numerically stable inverse of ``softplus(x) = log(1 + exp(x))`` for ``y > 0``."""
    y = max(float(y), 1e-6)
    if y > 35.0:
        return y
    return float(np.log(np.expm1(y)))


def _ellipsoid_unpack_L_np(flat_L: np.ndarray, d: int) -> np.ndarray:
    """Build lower-triangular Cholesky-like factor ``L`` with positive diagonal."""
    rows, cols = np.tril_indices(d)
    diag_mask = rows == cols
    processed = np.where(diag_mask, np.logaddexp(0.0, flat_L) + 1e-4, flat_L)
    L = np.zeros((d, d), dtype=np.float64)
    L[rows, cols] = processed
    return L


def _ellipsoid_val_and_grad_np(
    params: np.ndarray,
    dx: np.ndarray,
    dx2: np.ndarray,
    y: np.ndarray,
    d: int,
    rows: np.ndarray,
    cols: np.ndarray,
    diag_mask: np.ndarray,
    regularization: str,
    reg_strength: float,
    beta_reg: float,
    iso_floor: float,
    prior_radius: float,
) -> Tuple[float, np.ndarray]:
    """Analytic BCE + geometric regularization loss/gradient in normalized form.

    Parameterizes ``logit(x) = beta * (1 - (||L^T dx||^2 + iso_floor * ||dx||^2))``
    with ``beta = softplus(raw_beta) + 1e-2``.
    """
    tril = rows.size
    flat_L = params[:tril]
    raw_beta = params[tril]
    beta = float(np.logaddexp(0.0, raw_beta) + 1e-2)
    dbeta = float(expit(raw_beta))

    processed = np.where(diag_mask, np.logaddexp(0.0, flat_L) + 1e-4, flat_L)
    L = np.zeros((d, d), dtype=np.float64)
    L[rows, cols] = processed

    z = dx @ L
    md2 = np.einsum("ij,ij->i", z, z)
    if iso_floor > 0.0:
        md2_eff = md2 + iso_floor * dx2
    else:
        md2_eff = md2

    logits = beta * (1.0 - md2_eff)
    bce = np.maximum(logits, 0.0) - logits * y + np.log1p(np.exp(-np.abs(logits)))
    loss = float(bce.mean())

    probs = expit(logits)
    dlogits = (probs - y) / dx.shape[0]
    g_raw_beta = float(np.sum(dlogits * (1.0 - md2_eff)) * dbeta)
    dz = (-2.0 * beta * dlogits)[:, None] * z
    g_L = dx.T @ dz
    g_proc = g_L[rows, cols].copy()

    if reg_strength > 0.0:
        if regularization == "adaptive_floor":
            loss += 0.5 * reg_strength * float(np.sum(processed ** 2))
            g_proc += reg_strength * processed
        elif regularization == "wishart":
            # 1/N MAP-scaled isotropic Wishart / Stein divergence prior on P = L L^T:
            # (reg_strength / (N * d)) * (tr(r0^2 P) - logdet(r0^2 P) - d)
            eff_w = reg_strength / (float(dx.shape[0]) * d)
            r0_sq = prior_radius ** 2
            diag_L = processed[diag_mask]
            tr_term = r0_sq * float(np.sum(processed ** 2))
            logdet_term = float(d * np.log(r0_sq) + 2.0 * np.sum(np.log(diag_L)))
            loss += eff_w * (tr_term - logdet_term - d)
            g_proc += eff_w * (2.0 * r0_sq * processed)
            g_proc[diag_mask] -= eff_w * (2.0 / diag_L)

    if beta_reg > 0.0:
        loss += 0.5 * beta_reg * float(raw_beta ** 2)
        g_raw_beta += beta_reg * float(raw_beta)

    g_flat_L = np.where(diag_mask, g_proc * expit(flat_L), g_proc)
    grad = np.empty_like(params)
    grad[:tril] = g_flat_L
    grad[tril] = g_raw_beta
    return loss, grad


class EllipsoidClassifier(Classifier):
    """Ellipsoidal feasibility classifier fitted with SciPy L-BFGS-B and pure-JAX prediction.

    Models feasibility via a normalized quadratic decision boundary centered at ``mu``
    (typically the current best point ``best_pt``):
    ``logit(x) = beta * (1 - (||L^T (x - mu)||^2 + iso_floor * ||x - mu||^2))``,
    where ``beta = softplus(raw_beta) + 1e-2 > 0``.

    Parameters
    ----------
    init_scale : float, optional
        Standard deviation for random perturbation of the packed lower-triangular
        matrix ``flat_L`` on secondary restarts. Default is ``0.1``.
    maxiter : int, optional
        Maximum L-BFGS-B iterations per restart. Default is ``200``.
    ftol : float, optional
        Function tolerance passed to ``scipy.optimize.minimize(..., method="L-BFGS-B")``.
        Default is ``1e-9``.
    n_restarts : int, optional
        Number of optimization restarts; the first warm-starts from previous
        parameters when dimensions match. Default is ``2``.
    regularization : {'adaptive_floor', 'wishart'}, optional
        Geometric regularization strategy to prevent unconstrained slab axes
        on sparse datasets.

        - ``'adaptive_floor'`` (default): adds an isotropic minimum-precision
          floor ``iso_floor = 1 / r_max^2`` with
          ``r_max = max(prior_radius, prior_scale * max_pos_r)``, guaranteeing
          every semi-axis ``r_k <= r_max`` while allowing constrained axes to
          shrink freely with a weak L2 tie-breaker on ``L``.
        - ``'wishart'``: 1/N MAP-scaled isotropic Wishart (Log-Det / Stein
          divergence) prior pulling unconstrained semi-axes toward
          ``prior_radius``.
    reg_strength : float, optional
        Regularization strength. If ``None`` (default), uses ``1e-6`` for
        ``'adaptive_floor'`` (weak L2 on ``L``) and ``0.6`` for ``'wishart'``
        (numerator of the ``reg_strength / (N * d)`` MAP weight).
    prior_radius : float, optional
        Minimum adaptive radius cap (``'adaptive_floor'``) or target isotropic
        semi-axis radius (``'wishart'``) in unit-cube coordinates. Default is ``0.35``.
    prior_scale : float, optional
        Expansion multiplier applied to the maximum Euclidean distance of known
        feasible points when computing ``r_max`` for ``'adaptive_floor'``.
        Default is ``1.35``.
    beta_reg : float, optional
        Weak L2 regularization on the margin sharpness parameter ``raw_beta``.
        Default is ``1e-4``.
    """

    def __init__(
        self,
        init_scale: float = 0.1,
        maxiter: int = 200,
        ftol: float = 1e-9,
        n_restarts: int = 2,
        regularization: str = "adaptive_floor",
        reg_strength: Optional[float] = None,
        prior_radius: float = 0.35,
        prior_scale: float = 1.35,
        beta_reg: float = 1e-4,
    ):
        if maxiter < 1:
            raise ValueError(f"maxiter must be >= 1, got {maxiter}.")
        if ftol < 0.0:
            raise ValueError(f"ftol must be >= 0, got {ftol}.")
        if n_restarts < 1:
            raise ValueError(f"n_restarts must be >= 1, got {n_restarts}.")
        if regularization not in _ELLIPSOID_REGULARIZATIONS:
            raise ValueError(
                f"regularization must be one of {_ELLIPSOID_REGULARIZATIONS}, "
                f"got {regularization!r}."
            )
        resolved_reg_strength = (
            _DEFAULT_ELLIPSOID_REG_STRENGTH[regularization]
            if reg_strength is None
            else float(reg_strength)
        )
        if resolved_reg_strength < 0.0:
            raise ValueError(
                f"reg_strength must be >= 0, got {resolved_reg_strength}."
            )
        if prior_radius <= 0.0:
            raise ValueError(f"prior_radius must be > 0, got {prior_radius}.")
        if prior_scale <= 0.0:
            raise ValueError(f"prior_scale must be > 0, got {prior_scale}.")
        if beta_reg < 0.0:
            raise ValueError(f"beta_reg must be >= 0, got {beta_reg}.")

        self.init_scale = float(init_scale)
        self.maxiter = int(maxiter)
        self.ftol = float(ftol)
        self.n_restarts = int(n_restarts)
        self.regularization = str(regularization)
        self.reg_strength = float(resolved_reg_strength)
        self.prior_radius = float(prior_radius)
        self.prior_scale = float(prior_scale)
        self.beta_reg = float(beta_reg)

        self._flat_L: Optional[np.ndarray] = None
        self._L: Optional[np.ndarray] = None
        self._alpha: Optional[float] = None
        self._beta: Optional[float] = None
        self._raw_beta: Optional[float] = None
        self._iso_floor: float = 0.0
        self._mu: Optional[np.ndarray] = None
        self._ndim: Optional[int] = None
        self.metrics: Dict[str, Any] = {}

    @property
    def is_fitted(self) -> bool:
        return self._L is not None

    def fit(
        self,
        x: jnp.ndarray,
        y: jnp.ndarray,
        *,
        best_pt: Optional[jnp.ndarray] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        x_np = np.asarray(x, dtype=np.float64)
        y_np = np.asarray(y, dtype=np.float64).reshape(-1)
        _, d = x_np.shape
        d = int(d)

        if best_pt is not None:
            mu_np = np.asarray(best_pt, dtype=np.float64).reshape(-1)
            if mu_np.shape != (d,):
                raise ValueError(f"best_pt must have shape ({d},), got {mu_np.shape}.")
        else:
            mu_np = np.full(d, 0.5, dtype=np.float64)

        dx = x_np - mu_np
        dx2 = np.einsum("ij,ij->i", dx, dx)
        rows, cols = np.tril_indices(d)
        diag_mask = rows == cols
        tril = rows.size
        rng = get_numpy_rng()

        pos_dx = dx[y_np > 0.5]
        max_pos_r = (
            float(np.max(np.linalg.norm(pos_dx, axis=1)))
            if len(pos_dx) > 1
            else self.prior_radius
        )
        if self.regularization == "adaptive_floor":
            r_max = max(self.prior_radius, self.prior_scale * max_pos_r)
            iso_floor = 1.0 / (r_max ** 2)
        else:
            iso_floor = 0.0

        sphere_diag = np.full(
            d, _inv_softplus_scalar(max(1.0 / self.prior_radius, 0.1)), dtype=np.float64
        )
        data_r = float(np.clip(max_pos_r, 1e-3, self.prior_radius))
        data_sphere_diag = np.full(
            d, _inv_softplus_scalar(max(1.0 / data_r, 0.1)), dtype=np.float64
        )

        best_obj = float("inf")
        best_params: Optional[np.ndarray] = None
        best_metrics: Dict[str, Any] = {}

        for restart in range(self.n_restarts):
            if (
                restart == 0
                and self.is_fitted
                and self._ndim == d
                and self._raw_beta is not None
            ):
                p0 = np.concatenate([self._flat_L, [self._raw_beta]])
                log.debug(
                    f"[Ellipsoid Restart {restart + 1}/{self.n_restarts}] Warm-starting from previous params"
                )
            elif restart == 0:
                flat_init = np.zeros(tril, dtype=np.float64)
                flat_init[diag_mask] = (
                    data_sphere_diag
                    if self.regularization == "adaptive_floor"
                    else sphere_diag
                )
                p0 = np.concatenate([flat_init, [2.0]])
            else:
                flat_init = rng.normal(0.0, self.init_scale, size=tril)
                flat_init[diag_mask] = sphere_diag + rng.normal(
                    0.0, self.init_scale, size=d
                )
                p0 = np.concatenate([flat_init, [2.0]])

            res = minimize(
                _ellipsoid_val_and_grad_np,
                p0,
                args=(
                    dx,
                    dx2,
                    y_np,
                    d,
                    rows,
                    cols,
                    diag_mask,
                    self.regularization,
                    self.reg_strength,
                    self.beta_reg,
                    iso_floor,
                    self.prior_radius,
                ),
                method="L-BFGS-B",
                jac=True,
                options={"maxiter": self.maxiter, "ftol": self.ftol},
            )

            bce_loss, _ = _ellipsoid_val_and_grad_np(
                res.x,
                dx,
                dx2,
                y_np,
                d,
                rows,
                cols,
                diag_mask,
                self.regularization,
                0.0,
                0.0,
                iso_floor,
                self.prior_radius,
            )
            obj_val = float(res.fun)
            metrics = {
                "train_loss": f"{bce_loss:.2e}",
                "reg_loss": f"{obj_val:.2e}",
                "nit": int(res.nit),
            }
            if obj_val < best_obj:
                best_obj = obj_val
                best_params = res.x.copy()
                best_metrics = metrics
                log.debug(
                    f"[Ellipsoid Restart {restart + 1}/{self.n_restarts}] "
                    f"New best reg_loss: {obj_val:.4e} (bce={bce_loss:.4e}, nit={res.nit})"
                )

        best_flat_L = best_params[:tril]
        raw_beta = float(best_params[tril])
        beta = float(np.logaddexp(0.0, raw_beta) + 1e-2)

        self._flat_L = best_flat_L.copy()
        self._L = _ellipsoid_unpack_L_np(best_flat_L, d)
        self._alpha = beta
        self._beta = beta
        self._raw_beta = raw_beta
        self._iso_floor = float(iso_floor)
        self._mu = mu_np.copy()
        self._ndim = d
        self.metrics = best_metrics
        return self.metrics

    def _predict_proba_single(self, x: jnp.ndarray) -> jnp.ndarray:
        dx = x - self._mu
        z = dx @ self._L
        md2 = jnp.dot(z, z)
        if self._iso_floor > 0.0:
            md2 = md2 + self._iso_floor * jnp.dot(dx, dx)
        return jax.nn.sigmoid(-self._alpha * md2 + self._beta)

    def predict_proba(self, x: jnp.ndarray) -> jnp.ndarray:
        """Predict feasibility probability for a single point ``(D,)`` or batch ``(M, D)``."""
        if not self.is_fitted:
            raise RuntimeError(f"{type(self).__name__} has not been fitted yet.")
        x = jnp.asarray(x)
        if x.ndim == 1:
            return self._predict_proba_single(x)
        dx = x - self._mu
        z = dx @ self._L
        md2 = jnp.sum(z * z, axis=-1)
        if self._iso_floor > 0.0:
            md2 = md2 + self._iso_floor * jnp.sum(dx * dx, axis=-1)
        return jax.nn.sigmoid(-self._alpha * md2 + self._beta)

    def state_dict(self) -> Dict[str, Any]:
        return {
            "classifier_class": type(self).__name__,
            "init_scale": self.init_scale,
            "maxiter": self.maxiter,
            "ftol": self.ftol,
            "n_restarts": self.n_restarts,
            "regularization": self.regularization,
            "reg_strength": self.reg_strength,
            "prior_radius": self.prior_radius,
            "prior_scale": self.prior_scale,
            "beta_reg": self.beta_reg,
            "flat_L": self._flat_L.copy() if self._flat_L is not None else None,
            "alpha": self._alpha,
            "beta": self._beta,
            "raw_beta": self._raw_beta,
            "iso_floor": self._iso_floor,
            "mu": self._mu.copy() if self._mu is not None else None,
            "ndim": self._ndim,
            "metrics": dict(self.metrics),
        }

    @classmethod
    def from_state_dict(cls, state: Dict[str, Any]) -> "EllipsoidClassifier":
        reg = state.get("regularization", "adaptive_floor")
        if reg not in _ELLIPSOID_REGULARIZATIONS:
            reg = "adaptive_floor"
        clf = cls(
            init_scale=state["init_scale"],
            maxiter=state["maxiter"],
            ftol=state["ftol"],
            n_restarts=state["n_restarts"],
            regularization=reg,
            reg_strength=state.get("reg_strength"),
            prior_radius=state.get("prior_radius", 0.35),
            prior_scale=state.get("prior_scale", 1.35),
            beta_reg=state.get("beta_reg", 1e-4),
        )
        if state.get("flat_L") is not None:
            flat_L_np = np.asarray(state["flat_L"], dtype=np.float64)
            ndim = int(state["ndim"])
            clf._flat_L = flat_L_np
            clf._L = _ellipsoid_unpack_L_np(flat_L_np, ndim)
            clf._alpha = float(state["alpha"])
            clf._beta = float(state["beta"])
            clf._raw_beta = (
                float(state["raw_beta"])
                if state.get("raw_beta") is not None
                else None
            )
            clf._iso_floor = float(state.get("iso_floor", 0.0))
            clf._mu = np.asarray(state["mu"], dtype=np.float64)
            clf._ndim = ndim
        clf.metrics = dict(state.get("metrics") or {})
        return clf
