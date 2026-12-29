Understanding BOBE Uncertainty
==============================

When BOBE emulates an expensive log-likelihood :math:`\log \mathcal{L}(\theta)` with a Gaussian
Process (GP) surrogate

.. math::

   f(\theta) \sim \mathcal{GP}\!\left(\mu(\theta),\, \Sigma_{\mathrm{GP}}(\theta, \theta')\right),

the finite set of true likelihood evaluations induces a **surrogate uncertainty** in both
the Bayesian log-evidence :math:`\log Z` and the inferred parameter posterior :math:`p(\theta)`.
This GP uncertainty is distinct from the Monte Carlo / nested-sampling error
(``dlogz_sampler``) of sampling the surrogate mean :math:`\mu(\theta)`.

.. figure:: gp_draws_to_posterior.svg
   :align: center
   :width: 96%

   **Left**: A 1D GP surrogate fitted to 7 log-likelihood evaluations (red points), showing the
   predictive mean :math:`\mu(\theta)`, :math:`\pm 1\sigma_{\mathrm{GP}},\, 2\sigma_{\mathrm{GP}}`
   predictive bands, and individual correlated GP function draws :math:`f^{(s)}(\theta)` that
   spread out across the unsampled region (:math:`\theta \in [0, 2]`). **Right**: Mapping each GP
   draw to its normalised posterior :math:`p^{(s)}(\theta) \propto e^{f^{(s)}(\theta)}\pi(\theta)`
   shows how surrogate uncertainty propagates into the posterior, alongside the GP predictive mean
   posterior :math:`p_\mu(\theta)` and the Bayesian posterior average :math:`\bar{p}(\theta)`.

**Definitions**

- **Pointwise GP standard deviation**: :math:`\sigma_{\mathrm{GP}}(\theta) = \sqrt{\Sigma_{\mathrm{GP}}(\theta, \theta)}` is the marginal GP predictive standard deviation at :math:`\theta`.
- **GP predictive mean posterior**: :math:`p_\mu(\theta) \propto e^{\mu(\theta)}\,\pi(\theta)` is the baseline (GP-mean) posterior obtained by plugging the GP predictive mean :math:`\mu(\theta)` into the likelihood.
- **Individual realisation posterior**: :math:`p_f(\theta) \propto e^{f(\theta)}\,\pi(\theta)` is the posterior induced by a specific GP surrogate realisation :math:`f(\theta)` (written :math:`p^{(s)}(\theta) \equiv p_{f^{(s)}}(\theta)` for the :math:`s`-th sampled draw :math:`f^{(s)}`).
- **Bayesian posterior average**: :math:`\bar{p}(\theta) = \mathbb{E}_{f \sim \mathcal{GP}(\mu, \Sigma_{\mathrm{GP}})}\!\left[p_f(\theta)\right]` is the posterior marginalised over GP surrogate function realisations.

Log-Evidence Uncertainty (:math:`\log Z`)
-----------------------------------------

For a given GP function realisation :math:`f(\theta) = \mu(\theta) + \delta f(\theta)`, with
:math:`\delta f \sim \mathcal{GP}(0, \Sigma_{\mathrm{GP}})`, the corresponding evidence is

.. math::

   Z[f] = \int e^{f(\theta)}\,\pi(\theta)\,\mathrm{d}\theta,

while the baseline (GP-mean) evidence and posterior are

.. math::

   Z_\mu = \int e^{\mu(\theta)}\,\pi(\theta)\,\mathrm{d}\theta, \qquad
   p_\mu(\theta) = \frac{e^{\mu(\theta)}\,\pi(\theta)}{Z_\mu}.

Dividing :math:`Z[f]` by :math:`Z_\mu`, both :math:`Z_\mu` and the prior normalisation cancel out,
so the log-evidence shift relative to the GP mean is an expectation purely under the normalised
GP-mean posterior :math:`p_\mu(\theta)`:

.. math::

   \Delta \log Z[f]
   = \log \frac{Z[f]}{Z_\mu}
   = \log \int p_\mu(\theta)\, e^{\delta f(\theta)}\,\mathrm{d}\theta
   = \log \mathbb{E}_{\theta \sim p_\mu}\!\left[e^{\delta f(\theta)}\right].

Expanding to first order in :math:`\delta f` (valid when :math:`\sigma_{\mathrm{GP}} \lesssim 1`
over the posterior bulk) gives :math:`\Delta \log Z[f] \approx \int p_\mu(\theta)\,\delta f(\theta)\,\mathrm{d}\theta`,
whose variance under the GP posterior is the full-covariance double integral:

.. math::

   \mathrm{Var}_f(\log Z)
   \approx \iint p_\mu(\theta)\, p_\mu(\theta')\, \Sigma_{\mathrm{GP}}(\theta, \theta')\,\mathrm{d}\theta\,\mathrm{d}\theta'
   = \mathbb{E}_{\theta, \theta' \sim p_\mu}\!\left[\Sigma_{\mathrm{GP}}(\theta, \theta')\right].

Discretised over weighted posterior samples :math:`\{(\theta_i, w_i)\}_{i=1}^M` (with
:math:`\sum_{i=1}^M w_i = 1`), this is the quadratic form

.. math::

   \mathrm{Var}_f(\log Z) \approx \sum_{i, j=1}^M w_i w_j\, \Sigma_{\mathrm{GP}}(\theta_i, \theta_j)
   = \mathbf{w}^\top \Sigma_{\mathrm{GP}} \mathbf{w}.

Keeping only the diagonal terms (:math:`\sum_{i=1}^M w_i^2\, \Sigma_{\mathrm{GP}}(\theta_i, \theta_i)`)
drops all spatial GP correlations and severely underestimates the uncertainty (vanishing as
:math:`O(1/\mathrm{ESS})` as more posterior samples are drawn). Evaluating the full covariance
:math:`\Sigma_{\mathrm{GP}}` captures how correlated surrogate errors add coherently within a GP
lengthscale and partially cancel across separated regions of the posterior.

Alternatively, without linearising :math:`e^{\delta f(\theta)}`, one can draw :math:`S` correlated
GP function realisations :math:`f^{(s)} \sim \mathcal{GP}(\mu, \Sigma_{\mathrm{GP}})` at the
weighted posterior samples and evaluate the nonlinear log-evidence shift for each draw:

.. math::

   \Delta \log Z^{(s)} = \log \sum_{i=1}^M w_i\, \exp\!\left(f^{(s)}(\theta_i) - \mu(\theta_i)\right),

estimating :math:`\mathrm{Var}_f(\log Z)` directly from the empirical variance across
:math:`\{\Delta \log Z^{(s)}\}_{s=1}^S` (``logz_method='draws'`` in
:func:`~BOBE.utils.uncertainty.compute_posterior_ensemble`). When the GP is well converged
(:math:`\sigma_{\mathrm{GP}} \ll 1`), the draws and full-covariance estimates closely agree;
when :math:`\sigma_{\mathrm{GP}} \gtrsim 1` in the tails, the draws capture nonlinear and
asymmetric shifts in :math:`\log Z` (at the cost of Monte Carlo draw noise and sensitivity to
low-ESS tail draws).

.. note::

   Because :math:`Z_\mu` cancels out of :math:`Z[f] / Z_\mu`, both :math:`\Delta \log Z[f]` and
   :math:`\mathbf{w}^\top \Sigma_{\mathrm{GP}} \mathbf{w}` depend only on weighted samples from
   :math:`p_\mu(\theta)`. They therefore remain valid GP :math:`\log Z` uncertainty estimates even
   when computed from MCMC posterior chains (at unit temperature targeting :math:`p_\mu`), even
   though MCMC does not compute :math:`\log Z_\mu` itself.

``WIPStd`` and the Default Nested-Sampling Bound
------------------------------------------------

BOBE's default acquisition function (:class:`~BOBE.acquisition.WIPStd`) and default nested-sampling
evidence uncertainty (``logz_dict['std']``) use the **Weighted Integrated Posterior Standard
Deviation**:

.. math::

   \mathrm{WIPStd}
   = \int p_\mu(\theta)\, \sigma_{\mathrm{GP}}(\theta)\,\mathrm{d}\theta
   = \mathbb{E}_{\theta \sim p_\mu}\!\left[\sigma_{\mathrm{GP}}(\theta)\right],

where :math:`\sigma_{\mathrm{GP}}(\theta) = \sqrt{\Sigma_{\mathrm{GP}}(\theta, \theta)}` is the
pointwise GP predictive standard deviation evaluated via
:meth:`~BOBE.surrogate.Surrogate.predict_var` (latent function uncertainty by default,
``include_noise=False``).

By the Cauchy--Schwarz inequality, the posterior covariance satisfies
:math:`\Sigma_{\mathrm{GP}}(\theta, \theta') \le \sigma_{\mathrm{GP}}(\theta)\,\sigma_{\mathrm{GP}}(\theta')`
for all :math:`(\theta, \theta')`, which yields the conservative upper bound

.. math::

   \sqrt{\mathrm{Var}_f(\log Z)}
   \approx \sqrt{\iint p_\mu(\theta)\, p_\mu(\theta')\, \Sigma_{\mathrm{GP}}(\theta, \theta')\,\mathrm{d}\theta\,\mathrm{d}\theta'}
   \le \int p_\mu(\theta)\, \sigma_{\mathrm{GP}}(\theta)\,\mathrm{d}\theta
   = \mathrm{WIPStd}.

Equality holds only in the worst case of 100% positive spatial correlation across the entire
posterior (i.e. a uniform constant shift of :math:`\log \mathcal{L}` everywhere).

BOBE uses this ``mean_std`` estimate by default during optimisation and nested sampling because:

* **Speed**: it requires only pointwise variances via :meth:`~BOBE.surrogate.Surrogate.predict_var`
  (:math:`O(M)` evaluations across up to ``max_nsamples_logz_err`` equal-weighted samples, default
  ``512``) rather than constructing an :math:`M \times M` covariance matrix at every check.
* **Conservativeness**: terminating once ``logz_dict['std'] < logz_threshold`` guarantees that the
  correlated first-order :math:`\log Z` uncertainty is at least as small as the chosen threshold.

Relation to :func:`~BOBE.utils.uncertainty.compute_posterior_ensemble`
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

After a run finishes (or at any saved checkpoint),
:func:`~BOBE.utils.uncertainty.compute_posterior_ensemble` computes the correlated :math:`\log Z`
uncertainty and stores it on the returned :class:`~BOBE.utils.uncertainty.PosteriorEnsemble` as
``ensemble.logz_std`` and ``ensemble.logz_var``, controlled by ``logz_method``:

* ``logz_method='covariance'`` (default): evaluates the analytical full-covariance integral
  :math:`\mathbf{w}^\top \Sigma_{\mathrm{GP}} \mathbf{w}` via ``gp.predict_cov`` (controlled by
  ``include_noise``, default ``False``). Even with ``include_noise=False``, observation noise
  ``noise_std`` remains in the GP training covariance matrix and propagates into the latent
  posterior covariance :math:`\Sigma_{\mathrm{GP}}`; ``include_noise=False`` simply avoids adding
  i.i.d. observation noise onto the test-point predictive covariance/draws. It is deterministic and
  unaffected by Monte Carlo draw noise.
* ``logz_method='draws'``: computes the empirical variance and standard deviation of the exact
  nonlinear GP-draw shifts
  :math:`\Delta \log Z^{(s)} = \log \sum_{i=1}^M w_i\, \exp\!\left(f^{(s)}(\theta_i) - \mu(\theta_i)\right)`
  stored in ``ensemble.delta_logz``.

When the GP is well converged (:math:`\sigma_{\mathrm{GP}} \ll 1` across the posterior), the
``'covariance'`` and ``'draws'`` estimates closely agree, and both are typically smaller than the
conservative nested-sampling ``mean_std`` bound (particularly in higher dimensions where posterior
regions span multiple GP lengthscales, or if ``include_noise=True`` is enabled with a
non-negligible observation noise floor).

Posterior Uncertainty
---------------------

Surrogate uncertainty in :math:`\log \mathcal{L}(\theta)` also propagates into the inferred
parameter posterior. Each correlated GP function realisation
:math:`f^{(s)} \sim \mathcal{GP}(\mu, \Sigma_{\mathrm{GP}})` defines a plausible posterior
distribution consistent with the true likelihood evaluations collected so far:

.. math::

   p^{(s)}(\theta)
   = \frac{e^{f^{(s)}(\theta)}\,\pi(\theta)}{Z[f^{(s)}]}
   \propto p_\mu(\theta)\, e^{f^{(s)}(\theta) - \mu(\theta)}.

Propagating GP Uncertainty via Importance Reweighting
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:func:`~BOBE.utils.uncertainty.compute_posterior_ensemble` propagates this uncertainty without
re-running nested sampling or MCMC:

1. Evaluates the GP mean :math:`\mu` and draws :math:`S` correlated latent function realisations
   :math:`f^{(s)}` at the retained posterior sample points using
   :meth:`~BOBE.surrogate.Surrogate.sample_function_realisations` (via an exact symmetric
   eigendecomposition of :meth:`~BOBE.surrogate.Surrogate.predict_cov`).
2. Importance-reweights the baseline posterior weights :math:`w_i` for each draw :math:`s`:

   .. math::

      w_i^{(s)} = \frac{w_i\, \exp\!\left(f^{(s)}(\theta_i) - \mu(\theta_i)\right)}
                       {\sum_{k=1}^M w_k\, \exp\!\left(f^{(s)}(\theta_k) - \mu(\theta_k)\right)}.

3. Forms the Bayesian posterior-averaged weights
   :math:`\bar{w}_i = \frac{1}{S}\sum_{s=1}^S w_i^{(s)}` (approximating the Bayesian posterior
   average :math:`\bar{p}(\theta) = \mathbb{E}_f[p_f(\theta)]`), and records the per-draw
   importance-sampling effective sample size ``ess_draws``.

.. note::

   Inspect ``ensemble.ess_draws`` as a diagnostic: when the GP is well trained, ``ess_draws`` stays
   close to ``ensemble.ess_base``. Very early in a run (when :math:`\sigma_{\mathrm{GP}} \gtrsim 1`
   in the tails), individual GP draws can shift significant mass to sparsely sampled points,
   lowering ``ess_draws`` and indicating that more likelihood evaluations are needed before the
   posterior has converged.

Visualising Posterior Uncertainty
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:func:`~BOBE.utils.plot.plot_posterior_uncertainty` renders a corner plot from a
:class:`~BOBE.utils.uncertainty.PosteriorEnsemble` in two modes:

* ``mode='bands'`` (default):

  * **1D diagonal panels**: pointwise quantile ribbons (default 16--84% and 5--95%) across the
    ensemble of 1D marginal densities :math:`p^{(s)}(\theta_a)` for each parameter coordinate
    :math:`\theta_a`.
  * **2D off-diagonal panels**: contour uncertainty bands based on the empirical **coverage
    probability**

    .. math::

       q_\alpha(\theta_a, \theta_b)
       = \frac{1}{S} \sum_{s=1}^S \mathbf{1}\!\left[(\theta_a, \theta_b) \in C_\alpha^{(s)}\right],

    the fraction of GP draws whose 68% or 95% highest-density credible region
    :math:`C_\alpha^{(s)}` contains the parameter pair :math:`(\theta_a, \theta_b)`. Shaded bands
    between quantiles of :math:`q_\alpha` (default ``0.16``--``0.84`` and ``0.05``--``0.95``)
    directly show the spatial region over which the 68% and 95% contour boundaries fluctuate due to
    GP uncertainty.

* ``mode='spaghetti'``: overlays individual translucent 1D marginal curves and 2D credible contours
  from sampled GP draws, making correlated shifts, tilts, or mode-weight trade-offs visible.

Both modes optionally overlay the Bayesian posterior average (``show_averaged=True``), a reference
GetDist ``MCSamples`` chain (``reference_samples=...``), and the GP training points
(``scatter_training=True``).

.. figure:: gaussian2d_uncertainty_bands.svg
   :align: center
   :width: 72%

   Mid-run GP posterior uncertainty (``mode='bands'``) on a correlated 2D Gaussian likelihood after
   12 evaluations (conservative nested-sampling ``mean_std`` :math:`\approx 0.36`, full-covariance
   ``logz_std`` :math:`\approx 0.15`). The shaded 1D ribbons and 2D contour uncertainty rings widen
   in regions lacking training points (such as the lower-left lobe and the peak of :math:`x_2`) and
   bracket the true Gaussian contours (black).

.. figure:: gaussian2d_uncertainty_spaghetti.svg
   :align: center
   :width: 72%

   Same mid-run 2D Gaussian posterior visualised with ``mode='spaghetti'``, showing 35 individual
   correlated GP-draw posteriors behind the GP mean (solid blue), posterior average (dashed
   orange), and true Gaussian (black).

Example Usage
~~~~~~~~~~~~~

.. code-block:: python

   from BOBE.utils import compute_posterior_ensemble, plot_posterior_uncertainty

   # Accepts either a BOBEResults instance or a GetDist MCSamples object
   ensemble = compute_posterior_ensemble(
       gp,
       results,
       n_draws=100,
       logz_method="covariance",  # or "draws"
   )

   print(f"Correlated logZ std: {ensemble.logz_std:.4f}")
   print(f"Conservative NS std: {results.final_logz_dict['std']:.4f}")
   print(ensemble.summary())

   fig, axes = plot_posterior_uncertainty(
       ensemble,
       mode="bands",
       show_averaged=True,
   )

See :doc:`../examples/detailed_usage` for a complete worked example comparing mid-run and converged
posterior uncertainty bands on the Himmelblau likelihood.
