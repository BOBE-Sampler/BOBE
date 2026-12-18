# BOBE

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![Documentation Status](https://readthedocs.org/projects/BOBE/badge/?version=latest)](https://BOBE.readthedocs.io/en/latest/?badge=latest)

**BOBE** (Bayesian Optimization for Bayesian Evidence) is a JAX-powered package for efficient Bayesian model comparison and posterior inference with expensive likelihoods (roughly 0.1s or more per evaluation). It trains a Gaussian process (GP) surrogate of the true posterior using Bayesian optimization, typically taking ~100x fewer likelihood evaluations compared to running nested sampling or MCMC on the true likelihood. BOBE also quantifies GP-induced uncertainty on both the evidence and parameter posteriors. See our [paper](https://arxiv.org/abs/2601.11150) for the algorithm and [https://BOBE.readthedocs.io](https://BOBE.readthedocs.io) for full documentation.

BOBE is best suited for expensive likelihoods with up to ~15–20 parameters (tested up to 30D on Gaussians and 16D on Planck Camspec cosmology - LCDM + curvature); for fast likelihoods, standard MCMC/nested sampling is usually sufficient. For cosmological likelihoods with many fast nuisance parameters (e.g. SPT, Planck-plik), see our companion package [marg_fast_slow](https://github.com/BOBE-Sampler/marginalise_fast_slow).

## Key Features

- **Efficient Evidence & Posteriors**: Train GP surrogates with integrated-uncertainty acquisition functions to estimate log-evidence and posteriors 
- **GP Uncertainty Quantification**: Propagate and visualise GP-induced uncertainty on both log-evidence and parameter posteriors
- **Modular Architecture**: Compose `GP` or `ClassifierGP` surrogates (`RBFKernel`, `MaternKernel`, `PrincipalAxesTransform`), feasibility classifiers (`EllipsoidClassifier`, `SVMClassifier`, `MLPClassifier`), and samplers (`DynestySampler`, `BlackjaxNSSampler`, `NessaiSampler`, `NUTSSampler`)
- **JAX & MPI Performance**: Automatic differentiation, JIT compilation, and MPI parallelization across likelihood evaluations and GP fits
- **Flexible Likelihoods**: Built-in [Cobaya](https://cobaya.readthedocs.io/en/latest/index.html) interface for cosmology or any custom Python callable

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

## Installation

### From Source (Recommended)

BOBE is under active development and the PyPI release can lag behind the GitHub repository. Installing from source is recommended:

```bash
git clone https://github.com/BOBE-Sampler/BOBE.git
cd BOBE
pip install -e .
```

A separate conda environment or python virtual environment is recommended to avoid dependency conflicts.

### From PyPI

BOBE is also available on PyPI (note that releases there may lag behind `main` on GitHub):

```bash
pip install BOBE
```


## Requirements

Core dependencies (installed automatically): Python >=3.11 and <3.14, JAX & JAXlib, NumPy, SciPy, NumPyro, Dynesty, scikit-learn, GetDist, Matplotlib, and tqdm. See `pyproject.toml` and the [documentation](https://BOBE.readthedocs.io) for exact version constraints.

### Optional Dependencies

Install optional extras with `pip install -e '.[extra]'` (or `pip install 'BOBE[extra]'` from PyPI):

- **Cosmology Suite** (`cosmo`): Installs `cobaya` and `mpi4py` for cosmological likelihoods and MPI parallelization (cosmology data must be installed separately — see the [Cobaya documentation](https://cobaya.readthedocs.io/en/latest/); `mpi4py` requires a system MPI such as OpenMPI or MPICH).
- **Cobaya Only** (`cobaya`): Installs `cobaya` for cosmological likelihoods.
- **MPI Only** (`mpi`): Installs `mpi4py` for multi-process likelihood evaluation and GP fitting.
- **Neural Networks & Optax** (`nn`): Installs `equinox` and `optax` for `MLPClassifier` and `optimizer='optax'`.
- **Additional Nested Samplers** (`samplers`): Installs `nessai` and `blackjax` for `NessaiSampler` and `BlackjaxNSSampler`.
- **All Optional Dependencies** (`all`): Installs all of the above.

## MPI Parallelization

For expensive likelihoods, you can also use MPI to parallelize likelihood evaluations at points proposed by the batched acquisition function. Make sure you have mpi4py and an MPI library (e.g. Open MPI, MPICH...) installed.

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

BOBE is under active development, and we welcome bug reports, patches, feature requests, and other comments via the GitHub issue tracker.

- **Documentation**: [https://BOBE.readthedocs.io](https://BOBE.readthedocs.io)
- **Issues**: [https://github.com/BOBE-Sampler/BOBE/issues](https://github.com/BOBE-Sampler/BOBE/issues)
- **Repository**: [https://github.com/BOBE-Sampler/BOBE](https://github.com/BOBE-Sampler/BOBE)



## License

BOBE is released under the [MIT License](LICENSE).
