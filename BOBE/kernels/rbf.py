"""
Radial Basis Function (RBF) / Squared Exponential kernel.
"""

import jax.numpy as jnp

from .base import Kernel


def rbf_from_sqdist(dsq):
    """Unit-variance RBF correlation from squared scaled distances."""
    return jnp.exp(-0.5 * dsq)


class RBFKernel(Kernel):
    """
    Radial Basis Function (RBF) / Squared Exponential kernel.

    k(x, x') = σ² * exp(-0.5 * ||x - x'||²/ℓ²)

    where σ² is kernel_variance and ℓ is lengthscale.
    """

    def covariance(self, xa, xb, include_noise=True):
        """
        Compute RBF covariance matrix.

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

        # Compute squared distances
        sq_dist = self.sq_dist(xa_scaled, xb_scaled)

        # Apply RBF kernel
        K = self.kernel_variance * rbf_from_sqdist(sq_dist)

        # Add noise to diagonal if needed
        if include_noise:
            K += self.noise * jnp.eye(K.shape[0])

        return K
