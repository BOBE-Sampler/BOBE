# BOBE

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![Documentation Status](https://readthedocs.org/projects/BOBE/badge/?version=latest)](https://BOBE.readthedocs.io/en/latest/?badge=latest)

BOBE (Bayesian Optimization for Bayesian Evidence) is a high-performance package for performing Bayesian model comparison with expensive likelihood functions, developed for applications to cosmology. It uses Bayesian Optimization to train a Gaussian process surrogate for the expensive likelihood function and runs Nested sampling/MCMC on the surrogate instead of the underlying likelihood. Training the surrogate typically requires around ~100x fewer true likelihood evaluations compared to running Nested sampling/MCMC on the true likelihood, leading to significant speed-ups for slow (t>1s per evaluation) likelihoods. BOBE uses acquisition functions that minimise the integrated uncertainty of the surrogate, prioritising regions that matter the most for the evidence. The algorithm is explained in more detail in our [paper](https://arxiv.org/abs/2601.11150) and code documentation is available at [https://BOBE.readthedocs.io](https://BOBE.readthedocs.io).

Use BOBE if:

- **Your likelihood function is expensive to evaluate (t~1s or more)**
- **You need Bayesian evidence estimates and/or posterior samples efficiently**

BOBE works best for problems with up to 15-20 parameters, although this can vary based on the specific problem and likelihood structure. 
It has been tested to work well up to 30 dimensions for simple multivariate Gaussian likelihoods and up to 16 dimensions for cosmological likelihoods (LCDM + curvature) with the Planck Camspec likelihood.
BOBE may not be necessary if your likelihood already evaluates in milliseconds, as the overhead of training the GP surrogate and running Bayesian optimization
may not be worth the speedup. For such cases, there is generally no need to go beyond standard MCMC/nested sampling tools.

For cosmological likelihoods with a large number of nuisance parameters (e.g. SPT, Planck-plik etc.) and a fast-slow parameter hierarchy, BOBE can work by focusing on the slow parameters and numerically marginalizing over the fast ones.
We recommend you check out our related package [marg_fast_slow](https://github.com/BOBE-Sampler/marginalise_fast_slow) for more details and examples.


BOBE is under active development, and we welcome bug reports, patches, feature requests, and other comments via the GitHub issue tracker.


## Key Features

- **Efficient Bayesian Evidence Estimation**: Train GP surrogates for expensive likelihoods and compute evidence and parameter posteriors
- **GP Uncertainty Quantification**: Propagate and visualise GP-induced uncertainty on both log-evidence and parameter posteriors
- **Modular Surrogate & Sampler Architecture**: Compose `GP` or `ClassifierGP` surrogates with `RBFKernel` or half-integer `MaternKernel(n=...)`, `PrincipalAxesTransform` static/adaptive kernel rotation, feasibility classifiers (`EllipsoidClassifier`, `SVMClassifier`, `MLPClassifier`), and pluggable samplers (`DynestySampler`, `BlackjaxNSSampler`, `NessaiSampler`, `NUTSSampler`)
- **JAX-Powered Performance**: Leverages JAX for automatic differentiation and JIT compilation
- **MPI Parallelization**: Distribute likelihood evaluations and GP fitting across multiple processes
- **Flexible Likelihood Interface**: Built-in support for cosmological likelihoods through [Cobaya](https://cobaya.readthedocs.io/en/latest/index.html) or your own custom Python functions

## Requirements

- Python >=3.11 and <3.14
- JAX & JAXlib
- NumPy & SciPy
- NumPyro
- Dynesty
- scikit-learn
- GetDist
- Matplotlib & tqdm

### Optional:
- `cobaya` (for cosmological likelihoods, `BOBE[cobaya]`)
- `mpi4py` (for MPI parallelization, `BOBE[mpi]`)
- `equinox` and `optax` (for `MLPClassifier` and `optimizer='optax'`, `BOBE[nn]`)
- `nessai` and `blackjax` (for `NessaiSampler` and `BlackjaxNSSampler`, `BOBE[samplers]`)

See `pyproject.toml` and the [documentation](https://BOBE.readthedocs.io) for the full list of dependencies.

## Installation

### From Source (Recommended)

BOBE is under active development and the PyPI release can lag behind the GitHub repository. Installing from source is recommended:

```bash
git clone https://github.com/BOBE-Sampler/BOBE.git
cd BOBE
pip install -e .
```

### Optional Dependencies

BOBE has several optional extras for extended functionality (replace `-e '.[extra]'` with `'BOBE[extra]'` if installing from PyPI):

- **Cosmology Suite**: Install with `pip install -e '.[cosmo]'`
  - Installs Cobaya, needed for cosmological likelihoods (you will still need to download and install the data for some likelihoods — see the [Cobaya documentation](https://cobaya.readthedocs.io/en/latest/) for details).
  - Also installs `mpi4py` (requires a system MPI implementation such as OpenMPI or MPICH) for parallel likelihood evaluation and GP fitting across multiple processes.
- **Cobaya Only**: `pip install -e '.[cobaya]'`
- **MPI Only**: `pip install -e '.[mpi]'`
- **Neural Networks & Optax**: `pip install -e '.[nn]'`
- **Additional Nested Samplers** (`nessai`, `blackjax`): `pip install -e '.[samplers]'`
- **All Optional Dependencies**: `pip install -e '.[all]'`

### From PyPI

BOBE is also available on PyPI (note that releases there may lag behind `main` on GitHub):

```bash
pip install BOBE
```

## Quick Start

```python
import numpy as np
from BOBE import BOBE, GP, RBFKernel

# Define your likelihood function
def my_likelihood(X):
    x, y = X[0], X[1]
    logpdf = -0.25 * (5 * (0.2 - x))**2 - (20 * (y/4 - x**4))**2 # Example: a likelihood with a curved degeneracy
    return logpdf 

# Create the GP surrogate
gp = GP(kernel=RBFKernel(noise=1e-6))

# Initialize BOBE with setup parameters
sampler = BOBE(
    loglikelihood=my_likelihood,
    param_list=['x1', 'x2'], # list of parameter names
    param_bounds=np.array([[-1, 1], [-1, 2]]).T, # lower and upper bounds for parameters (2, ndim) shaped
    gp=gp,
    n_sobol_init=2, # number of initial Sobol samples to start the run from
    save_dir='./results',
)

# Run optimization with convergence settings.
# BOBE also has other run settings which you can specify, otherwise dimension-based defaults will be used. See the docs for more details.
results = sampler.run(
    logz_threshold=0.05, # target log-evidence uncertainty for convergence
)


# Access the evidence and posterior samples
print(
    f"Log Evidence: {results['logz']['mean']:.2f} "
    f"+/- {results['logz']['std']:.2f} (GP) "
    f"+/- {results['logz']['dlogz_sampler']:.2f} (NS)"
)
samples = results['samples'] # dictionary containing keys 'x', 'logl', 'weights'

# Propagate and visualise GP-induced posterior uncertainty
from BOBE.utils import compute_posterior_ensemble, plot_posterior_uncertainty
ensemble = compute_posterior_ensemble(results['gp'], results['results_manager'])
plot_posterior_uncertainty(ensemble, mode="bands", scatter_training=True)
```

![Mid-run and converged GP posterior and log-evidence uncertainty on the Quick Start example](https://raw.githubusercontent.com/BOBE-Sampler/BOBE/main/docs/source/examples/quickstart_uncertainty.svg)

*Mid-run (left, 24 likelihood evaluations) and converged (right, 58 likelihood evaluations) results for the Quick Start example above, compared against a reference Dynesty run on the true likelihood (black contours). Shaded 1D ribbons and 2D contour bands show the posterior uncertainty induced by the GP surrogate; evidence (log Z) uncertainties are separated into GP surrogate uncertainty (GP) and nested-sampling stochastic error (NS). See the [Uncertainty Quantification guide](https://BOBE.readthedocs.io/en/latest/user%20guide/uncertainty.html) in the documentation for more details.*

### Cosmology Example with Cobaya

For cosmological likelihoods you will need to have [Cobaya](https://cobaya.readthedocs.io/en/latest/index.html) installed. Then, simply pass the Cobaya YAML file path in your script to the BOBE sampler.

```python
from BOBE import BOBE, ClassifierGP, RBFKernel

# Use ClassifierGP (defaults to EllipsoidClassifier; recommended for cosmological examples where the likelihood can return -inf)
gp = ClassifierGP(kernel=RBFKernel())

# Initialize BOBE with Cobaya YAML file, prepare it the same way you would for running MCMC/Nested Sampling through Cobaya
sampler = BOBE(
    loglikelihood='path/to/cobaya_input.yaml',
    gp=gp,
    n_sobol_init=4,
    n_cobaya_init=4,  # We can also specify reference dists in the Cobaya yaml file to generate additional initial points
    likelihood_name='quickstart_cobaya_example', # name for output files
    save_dir='./results',
)

# Run with optimization settings
results = sampler.run(
    logz_threshold=0.1,
)

# rest of the run remains the same as above
```

Full documentation is available at [https://BOBE.readthedocs.io](https://BOBE.readthedocs.io). The `examples/` folder also contains several scripts on how to run the code with different likelihoods, including cosmological likelihoods interfaced through the Cobaya package or your own custom likelihoods. These scripts have been used to produce the results in our [paper](https://arxiv.org/abs/2601.11150). Run them using

```bash
python your_chosen_example.py
```

### MPI Parallelization

For expensive likelihoods (evaluation time > 1 second), you can also use MPI to parallelize likelihood evaluations at points proposed by the batched acquisition function. Make sure you have mpi4py installed.

```bash
mpirun -n 4 python your_chosen_example.py
```

where `-n 4` specifies the number of MPI processes. In MPI mode, the code distributes the computation of the likelihood function at several candidate points across different MPI processes, significantly reducing wall-clock time for expensive likelihoods. It also distributes GP fitting by running multiple restarts across the different MPI processes. Note that on SLURM clusters you might need to substitute `mpirun` with `srun`.

## Citation

If you use BOBE in your research, please cite:

```bibtex
@article{Cohen:2026iij,
    author = "Cohen, Nathan and Hamann, Jan and Malhotra, Ameek",
    title = "{Bayesian optimisation for Bayesian evidence (BOBE) -- a fast and efficient likelihood emulator for model selection}",
    eprint = "2601.11150",
    archivePrefix = "arXiv",
    primaryClass = "astro-ph.CO",
    month = "1",
    year = "2026"
}
```

## Troubleshooting

In case you run into installation issues related to incompatible versions of packages, you can also set up an environment with the exact package versions BOBE was developed and tested with:

```bash
# Create environment from the minimal essential packages
conda env create -f environment.yml

# Activate the environment
conda activate BOBE

# Install BOBE
pip install .
```


## Support

- **Documentation**: [https://BOBE.readthedocs.io](https://BOBE.readthedocs.io)
- **Issues**: [https://github.com/BOBE-Sampler/BOBE/issues](https://github.com/BOBE-Sampler/BOBE/issues)
- **Repository**: [https://github.com/BOBE-Sampler/BOBE](https://github.com/BOBE-Sampler/BOBE)



## License

BOBE is released under the [MIT License](LICENSE).
