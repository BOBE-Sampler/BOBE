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

.. Optional Dependencies
.. ~~~~~~~~~~~~~~~~~~~~~

.. JaxBO has several optional dependencies for extended functionality:

.. **Neural Network Classifiers (Flax + Optax)**
..   Install with: ``pip install 'jaxbo[nn]'``
  
..   - Enables MLPClassifier and EllipsoidClassifier for GP filtering
..   - Required for using ``clf_type='nn'`` or ``clf_type='ellipsoid'``
  
.. **Cobaya Likelihoods**
..   Install with: ``pip install 'jaxbo[cobaya]'``
  
..   - Enables CobayaLikelihood class for cosmological likelihoods
..   - Required for interfacing with Cobaya cosmological models
  
.. **MPI Parallelization**
..   Install with: ``pip install 'jaxbo[mpi]'``
  
..   - Enables parallel likelihood evaluation and gp fitting across multiple processes
..   - Highly recommended for expensive likelihoods (evaluation time > 1 second)

.. **All Optional Dependencies**
..   Install with: ``pip install 'jaxbo[all]'``

..    By default, only SVM classifiers are available. The core BO functionality 
..    works with scipy optimization and does not require optax.

Installation Methods
--------------------

From PyPI (Recommended)
~~~~~~~~~~~~~~~~~~~~~~~

BOBE is available on PyPI and can be installed with pip:

.. code-block:: bash

   pip install BOBE

Optional Dependencies
~~~~~~~~~~~~~~~~~~~~~

BOBE has several optional dependencies for extended functionality:

.. code-block:: bash
   
   # For cosmological likelihoods through Cobaya + MPI support
   pip install BOBE[cosmo]
   
   # For Cobaya only
   pip install BOBE[cobaya]
   
   # For MPI support only
   pip install BOBE[mpi]

   # For neural network classifiers
   pip install BOBE[nn]
   
   # For all optional dependencies
   pip install BOBE[all]

From Source (Development)
~~~~~~~~~~~~~~~~~~~~~~~~~

For development or to use the latest unreleased features:

1. Clone the repository:

.. code-block:: bash

   git clone https://github.com/Ameek94/BOBE.git
   cd BOBE

2. Install in editable mode:

.. code-block:: bash

   pip install -e .

3. (Optional) Install with additional features:

.. code-block:: bash
   
   pip install -e '.[cosmo]'   # Cobaya + MPI
   pip install -e '.[cobaya]'  # Cobaya only
   pip install -e '.[mpi]'     # MPI only
   pip install -e '.[nn]'      # Neural networks
   pip install -e '.[all]'     # Everything

Virtual Environment Setup
--------------------------

It's typically recommended to use a virtual environment to avoid dependency conflicts:

Using conda
~~~~~~~~~~~

.. code-block:: bash

   conda create -n BOBE python=3.12
   conda activate BOBE
   pip install BOBE

Using venv
~~~~~~~~~~

.. code-block:: bash

   python -m venv BOBE_env
   source BOBE_env/bin/activate
   pip install BOBE

GPU/TPU Support
---------------
In progress...

.. For GPU acceleration, you'll need to install the appropriate JAXlib version:

.. CUDA Support
.. ~~~~~~~~~~~~

.. .. code-block:: bash

..    # Install CUDA-compatible JAX (check JAX documentation for latest versions)
..    pip install --upgrade "jax[cuda12]"

.. note::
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

   git clone https://github.com/Ameek94/BOBE.git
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
2. Review the `GitHub Issues <https://github.com/Ameek94/BOBE/issues>`_, create a new issue if needed
3. Contact the developers (see main documentation page)
