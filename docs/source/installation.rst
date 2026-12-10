Installation Guide
==================

Requirements
------------

BOBE requires Python 3.10 or higher (but less than 3.14) and has the following core dependencies:

Core Dependencies
~~~~~~~~~~~~~~~~~

- **JAX**: For automatic differentiation and jit compilation (and in the future GPU/TPU acceleration...)
- **JAXlib**: JAX's XLA-based backend
- **NumPy**: Numerical computing
- **SciPy**: Scientific computing and optimization
- **NumPyro**: Probabilistic programming library
- **Dynesty**: Nested sampling
- **scikit-learn**: SVM classifiers
- **GetDist**: Analysis and plotting of Monte Carlo samples
- **Matplotlib**: Visualization
- **tqdm**: Progress bars

Optional Dependencies
~~~~~~~~~~~~~~~~~~~~~

BOBE has several optional extras for extended functionality (installable from source with ``pip install -e '.[<extra>]'`` or from PyPI with ``pip install 'BOBE[<extra>]'``):

- **Cosmology Suite** (``cosmo``): Installs both Cobaya and ``mpi4py``.
- **Cobaya Likelihoods** (``cobaya``): Enables :class:`~BOBE.likelihood.CobayaLikelihood` for cosmological models.
- **MPI Parallelization** (``mpi``): Installs ``mpi4py`` (requires a system MPI library such as OpenMPI or MPICH) for parallel likelihood evaluation and GP fitting.
- **Neural Network Classifier / Optax** (``nn``): Installs ``equinox`` and ``optax``, enabling :class:`~BOBE.surrogate.clf.MLPClassifier` and ``optimizer='optax'``.
- **Additional Nested Samplers** (``samplers``): Installs ``nessai`` and ``blackjax``, enabling :class:`~BOBE.samplers.NessaiSampler` and :class:`~BOBE.samplers.BlackjaxNSSampler`.
- **All Optional Dependencies** (``all``): Installs ``cobaya``, ``mpi4py``, ``equinox``, ``optax``, ``nessai``, and ``blackjax``.

.. note::
   By default, :class:`~BOBE.surrogate.clf.EllipsoidClassifier` (default for :class:`~BOBE.surrogate.clf_gp.ClassifierGP`), :class:`~BOBE.surrogate.clf.SVMClassifier`, :class:`~BOBE.samplers.DynestySampler`, :class:`~BOBE.samplers.NUTSSampler`, and ``optimizer='scipy'`` work out of the box without any optional extras.

Installation Methods
--------------------

From Source (Recommended)
~~~~~~~~~~~~~~~~~~~~~~~~~

BOBE is under active development and the PyPI release can lag behind the GitHub repository.
Installing from source is recommended to get the latest features and bug fixes:

1. Clone the repository:

.. code-block:: bash

   git clone https://github.com/BOBE-Sampler/BOBE.git
   cd BOBE

2. Install in editable mode (or run ``pip install .`` for a standard install):

.. code-block:: bash

   pip install -e .

3. (Optional) Install with additional features:

.. code-block:: bash

   pip install -e '.[cosmo]'    # Cobaya + MPI
   pip install -e '.[cobaya]'   # Cobaya only
   pip install -e '.[mpi]'      # MPI only
   pip install -e '.[nn]'       # Neural networks & optax
   pip install -e '.[samplers]' # Additional nested samplers (nessai, blackjax)
   pip install -e '.[all]'      # Everything

From PyPI
~~~~~~~~~

BOBE is also available on PyPI, though releases there may lag behind the latest version on GitHub:

.. code-block:: bash

   pip install BOBE

Optional extras can be installed from PyPI using:

.. code-block:: bash

   # For cosmological likelihoods through Cobaya + MPI support
   pip install 'BOBE[cosmo]'

   # For Cobaya only
   pip install 'BOBE[cobaya]'

   # For MPI support only
   pip install 'BOBE[mpi]'

   # For neural network classifiers and optax optimizer
   pip install 'BOBE[nn]'

   # For additional nested samplers (nessai, blackjax)
   pip install 'BOBE[samplers]'

   # For all optional dependencies
   pip install 'BOBE[all]'

Virtual Environment Setup
--------------------------

It's typically recommended to use a virtual environment to avoid dependency conflicts:

Using conda
~~~~~~~~~~~

.. code-block:: bash

   conda create -n BOBE python=3.12
   conda activate BOBE
   git clone https://github.com/BOBE-Sampler/BOBE.git
   cd BOBE
   pip install -e .

Using venv
~~~~~~~~~~

.. code-block:: bash

   python -m venv BOBE_env
   source BOBE_env/bin/activate
   git clone https://github.com/BOBE-Sampler/BOBE.git
   cd BOBE
   pip install -e .

GPU/TPU Support
---------------
In progress...

.. For GPU acceleration, you'll need to install the appropriate JAXlib version:

.. CUDA Support
.. ~~~~~~~~~~~~

.. .. code-block:: bash

..    # Install CUDA-compatible JAX (check JAX documentation for latest versions)
..    pip install --upgrade "jax[cuda12]"

.. .. note::
..    JAX GPU support requires NVIDIA GPU with CUDA installed. See the 
..    `JAX documentation <https://jax.readthedocs.io/en/latest/installation.html>`_ 
..    for detailed GPU installation instructions.

.. TPU Support
.. ~~~~~~~~~~~

.. .. code-block:: bash

..    # For TPU support (Google Cloud Platform)
..    pip install --upgrade "jax[tpu]" -f https://storage.googleapis.com/jax-releases/libtpu_releases.html

Verification
------------

To verify your installation, run:

.. code-block:: python

   import BOBE
   print(f"BOBE version: {BOBE.__version__}")
   
Troubleshooting
~~~~~~~~~~~~~~~~~~~~~~~~~~

In case of installation issues, you can also create a virtual environment with the exact package versions BOBE was developed and tested with:

.. code-block:: bash

   git clone https://github.com/BOBE-Sampler/BOBE.git
   cd BOBE

   # Create environment from the minimal essential packages
   conda env create -f environment.yml
   
   # Activate the environment
   conda activate BOBE
   
   # Install BOBE in development mode
   pip install -e .

.. Troubleshooting
.. ---------------

.. Common Issues
.. ~~~~~~~~~~~~~

.. **ImportError: No module named 'jax'**
..    Ensure JAX is properly installed. Try reinstalling with:
   
..    .. code-block:: bash
   
..       pip install --upgrade jax jaxlib

.. **CUDA/GPU not detected**
..    Make sure you have the correct CUDA-compatible JAXlib version installed.
..    Check your CUDA version with ``nvidia-smi`` and install the corresponding JAXlib.

.. **Memory issues**
..    If you encounter out-of-memory errors:
   
..    - Reduce the ``max_gp_size`` parameter in BOBE
..    - Enable JAX memory preallocation: ``export XLA_PYTHON_CLIENT_PREALLOCATE=false``

.. Platform-Specific Notes
.. ~~~~~~~~~~~~~~~~~~~~~~~~

.. **macOS with Apple Silicon**
..    JAX has native support for Apple Silicon. No special installation required.

.. **Windows**
..    GPU support on Windows requires WSL2 for CUDA functionality.

Getting Help
------------

If you encounter installation issues:

1. Check the `JAX installation guide <https://jax.readthedocs.io/en/latest/installation.html>`_
2. Review the `GitHub Issues <https://github.com/BOBE-Sampler/BOBE/issues>`_, create a new issue if needed
3. Contact the developers (see main documentation page)
