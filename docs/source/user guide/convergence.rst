Convergence Criteria
====================

BOBE monitors convergence differently depending on whether you are running a posterior-integrated
acquisition function (``'wipstd'`` / ``'wipv'``) or an improvement-based acquisition function
(``'ei'`` / ``'logei'``), while always respecting evaluation and GP size budgets.

Budget Limits
-------------

Every run stops when any of the following limits is reached:

* ``max_evals``: Maximum total number of true likelihood evaluations (including initial points).
* ``max_gp_size``: Maximum number of points stored in the GP training set (for ``ClassifierGP``,
  only points within ``gp_threshold`` of the maximum enter the GP, so ``total_objective_evals``
  can exceed ``gp.train_x.shape[0]``).

Use :func:`~BOBE.bo.get_dimension_based_defaults` to inspect the automatic defaults for your
problem's dimensionality.

Evidence Convergence (``WIPStd`` / ``WIPV``)
--------------------------------------------

Periodic nested sampling is triggered once **all three** conditions hold:

1. ``total_objective_evals >= min_evals``
2. The mean acquisition value at the newly selected batch satisfies ``mean_acq_val <= logz_threshold``
3. At least ``ns_n_points`` objective evaluations have elapsed since the previous nested sampling check.

At each periodic nested sampling check, BOBE runs the configured ``nested_sampler``
(:class:`~BOBE.samplers.DynestySampler` by default, or :class:`~BOBE.samplers.BlackjaxNSSampler` /
:class:`~BOBE.samplers.NessaiSampler`) on the GP surrogate and evaluates **two** convergence
conditions simultaneously:

* **Log-evidence uncertainty**: ``logz_dict['std'] < logz_threshold``
* **Posterior stability**: Symmetric Gaussian KL divergence between the current and previous
  nested-sampling posteriors satisfies ``KL_sym < kl_convergence_threshold`` (default ``0.05``).
  (Because two consecutive NS runs are needed to compute ``KL_sym``, at least two periodic NS
  checks occur before convergence is declared.)

Both conditions must hold for ``convergence_n_iters`` (default ``1``) consecutive checks to
declare convergence and terminate the loop.

Estimating GP-Induced ``logZ`` Uncertainty (``logz_err_method``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The ``logz_err_method`` argument on :class:`~BOBE.samplers.NestedSampler` instances (e.g.
``DynestySampler(logz_err_method='mean_std')``) selects how GP uncertainty is propagated into
``logz_dict['std']``, ``'upper'``, and ``'lower'``:

* ``'mean_std'`` (default): Mean GP predictive standard deviation across up to 512 equal-weighted
  posterior samples from nested sampling (``upper = mean + std``, ``lower = mean - std``).
* ``'integral'``: Integrates ``logl ± std`` and the second-order variance integrand across all
  nested-sampling points via :func:`~BOBE.samplers.compute_integrals`.

Final Posterior Samples
~~~~~~~~~~~~~~~~~~~~~~~

When the loop finishes (either via convergence or on reaching ``max_evals`` / ``max_gp_size``):

* If periodic nested sampling succeeded at least once, BOBE returns the most recent nested
  sampling posterior samples and ``logZ`` estimate.
* If the budget was reached before any periodic nested sampling ran, BOBE draws final posterior
  samples from the GP using ``mcmc_sampler`` (``8 * num_samples``).

Improvement Convergence (``EI`` / ``LogEI``)
--------------------------------------------

For ``'ei'`` and ``'logei'``, convergence is reached when all acquisition values in the step drop
below ``ei_goal`` (default ``1e-10``; compared in log space) for ``convergence_n_iters``
consecutive iterations.
