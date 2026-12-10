Glossary
========

.. glossary::

   Acquisition Function
      A function that determines where to sample next in the parameter space during Bayesian optimization. In BOBE, ``WIPStd`` and ``WIPV`` target integrated posterior uncertainty for evidence estimation, while ``EI`` and ``LogEI`` target maximum-likelihood exploration.

   Bayesian Evidence
      The marginal likelihood of a model, computed by integrating the likelihood over the prior distribution of parameters:

      .. math::

         Z = P(D \mid M) = \int \mathcal{L}(\theta) \, \pi(\theta) \, \mathrm{d}\theta

      where :math:`\mathcal{L}(\theta) = P(D \mid \theta, M)` is the likelihood and :math:`\pi(\theta) = P(\theta \mid M)` is the prior distribution of the parameters :math:`\theta`. Also known as the model evidence or partition function.

   Bayesian Optimization
      A global optimization technique for expensive-to-evaluate functions. It uses a probabilistic model (typically a Gaussian Process) to make decisions about where to sample next.

   BOBE
      Bayesian Optimization for Bayesian Evidence - the core algorithm implemented here for efficiently estimating the Bayesian evidence of expensive likelihoods.

   ClassifierGP
      A Gaussian Process surrogate coupled with a binary feasibility classifier (``SVMClassifier``, ``MLPClassifier``, or ``EllipsoidClassifier``) that filters out ``-inf`` or very low-likelihood regions and trains the GP only on points within ``gp_threshold`` of the current maximum.

   Cobaya
      A framework for cosmological parameter estimation that handles theory codes, likelihoods, and sampling algorithms in a modular way. See `cobaya <https://cobaya.readthedocs.io/en/latest/>`_.

   Dimensionality-Scaled Log-Normal Prior (DSLP)
      A lengthscale prior for Gaussian Processes that scales with input dimensionality ``D`` via ``LogNormal(loc=sqrt(2) + 0.5 * log(D), scale=sqrt(3))`` (Hvarfner et al. 2024), improving GP performance in moderate to high dimensions.

   Expected Improvement (EI)
      A popular acquisition function that computes the expected improvement over the current best observation.

   Gaussian Process (GP)
      A collection of random variables, any finite number of which have a joint Gaussian distribution. Used as a probabilistic surrogate model for functions in Bayesian optimization.

   JAX
      A Python library for high-performance numerical computing that provides automatic differentiation and XLA JIT compilation.

   Kernel Rotation
      An orthogonal transformation of the kernel input coordinates (``PrincipalAxesTransform``) aligned with the principal axes of the posterior covariance, either static (from a supplied covariance matrix) or updated adaptively from posterior MC samples.

   Log Evidence
      The natural logarithm of the Bayesian evidence, often easier to work with numerically and the primary quantity estimated by BOBE.

   Log Expected Improvement (LogEI)
      A numerically stable logarithmic formulation of Expected Improvement (Ament et al. 2023) that avoids vanishing gradients in flat regions.

   Marginal Likelihood
      Another term for Bayesian evidence - the probability of the observed data given a model, marginalized over all possible parameter values.

   Nested Sampling
      A Monte Carlo method for computing Bayesian evidence and posterior samples simultaneously, commonly used in cosmology. BOBE uses Dynesty to run nested sampling on the GP surrogate.

   NumPyro
      A probabilistic programming library built on JAX, used in BOBE for NUTS-HMC sampling of the GP posterior and hyperparameter prior distributions.

   Posterior
      The probability distribution of model parameters given the observed data, computed using Bayes' theorem.

   Prior
      The probability distribution expressing beliefs about model parameters before observing data.

   Sparse Axis-Aligned Subspace (SAAS)
      A hierarchical GP lengthscale prior (Eriksson & Jankowiak 2021) using Half-Cauchy shrinkage to identify relevant parameter dimensions in high-dimensional problems.

   Surrogate Model
      A computationally cheap approximation of an expensive function, used in optimization to guide the search. In BOBE, Gaussian Processes (``GP`` and ``ClassifierGP``) implement the ``Surrogate`` interface.

   Weighted Integrated Posterior Standard Deviation (WIPStd)
      The default acquisition function in BOBE, minimizing the expected GP predictive standard deviation weighted by the GP posterior. Provides a fast approximation to the evidence uncertainty.

   Weighted Integrated Posterior Variance (WIPV)
      An acquisition function that minimizes the expected GP predictive variance weighted by the posterior probability, particularly useful for evidence estimation.
