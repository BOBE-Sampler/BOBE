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

    def covariance(self, xa, xb):
        """
        Compute latent RBF covariance matrix.

        Parameters
        ----------
        xa : jnp.ndarray
            First set of input points, shape (n1, d).
        xb : jnp.ndarray
            Second set of input points, shape (n2, d).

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

        return self.kernel_variance * rbf_from_sqdist(sq_dist)
