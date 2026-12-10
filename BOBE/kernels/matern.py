"""
Half-integer Matérn kernel implementation.
"""

from math import sqrt
import jax.numpy as jnp
import numpy as np

from .base import Kernel


class MaternKernel(Kernel):
    """
    Half-integer Matérn-(n/2) kernel (default ``n=5``, i.e. Matérn-5/2).

    For odd integer ``n = 2p + 1`` (so smoothness ``nu = n / 2``),

    k(x, x') = σ² * exp(-r) * sum_{k=0}^p c_k * r^k,   r = sqrt(n) * ||x - x'|| / ℓ

    where σ² is ``kernel_variance`` and ℓ is ``lengthscales``.

    Parameters
    ----------
    n : int, optional
        Positive odd integer specifying smoothness ``nu = n / 2``
        (e.g. ``1``, ``3``, ``5``, ``7``). Default is ``5`` (Matérn-5/2).
    """

    def __init__(
        self,
        lengthscales=None,
        kernel_variance: float = 1.0,
        noise: float = 1e-4,
        *,
        n: int = 5,
        **kwargs,
    ):
        if (
            isinstance(n, (bool, np.bool_))
            or not isinstance(n, (int, np.integer))
            or n <= 0
            or n % 2 == 0
        ):
            raise ValueError(
                f"n must be a positive odd integer (1, 3, 5, ...), got {n!r}."
            )
        self.n = int(n)
        self.nu = self.n / 2.0
        self._sqrt_n = sqrt(self.n)
        p = (self.n - 1) // 2
        coeffs = [1.0]
        for k in range(1, p + 1):
            coeffs.append(coeffs[-1] * 2.0 * (p - k + 1) / (k * (2 * p - k + 1)))
        self._poly_coeffs = tuple(coeffs)
        super().__init__(
            lengthscales=lengthscales,
            kernel_variance=kernel_variance,
            noise=noise,
            **kwargs,
        )

    def state_dict(self):
        state = super().state_dict()
        state["n"] = self.n
        return state

    @classmethod
    def _init_kwargs_from_state(cls, state):
        kwargs = super()._init_kwargs_from_state(state)
        kwargs["n"] = state["n"]
        return kwargs

    def covariance(self, xa, xb, include_noise=True):
        """
        Compute Matérn covariance matrix.

        Parameters
        ----------
        xa : jnp.ndarray
            First set of input points, shape (n1, d).
        xb : jnp.ndarray
            Second set of input points, shape (n2, d).
        include_noise : bool, optional
            Whether to include noise on diagonal. Default is True.

        Returns
        -------
        jnp.ndarray
            Kernel matrix of shape (n1, n2).
        """
        xa = self._transform_inputs(xa)
        xb = self._transform_inputs(xb)

        # Scale inputs by lengthscales
        xa_scaled = xa / self.lengthscales
        xb_scaled = xb / self.lengthscales

        # Compute squared distances (safe sqrt to avoid infinite gradient at d=0)
        dsq = self.sq_dist(xa_scaled, xb_scaled)
        small = dsq < 1e-30
        r = self._sqrt_n * jnp.sqrt(jnp.where(small, 1e-30, dsq))

        # Half-integer Matérn polynomial via Horner's method
        poly = self._poly_coeffs[-1]
        for c in reversed(self._poly_coeffs[:-1]):
            poly = poly * r + c
        K = self.kernel_variance * jnp.where(small, 1.0, poly * jnp.exp(-r))

        # Add noise to diagonal if needed
        if include_noise:
            K += self.noise * jnp.eye(K.shape[0])

        return K
