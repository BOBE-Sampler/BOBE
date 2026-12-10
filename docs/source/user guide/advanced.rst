Advanced Topics
===============

MPI Parallelization
-------------------

For expensive likelihoods (evaluation time > ~1 s), install ``BOBE[mpi]`` (or ``BOBE[cosmo]``)
and run your script with ``mpirun`` or ``srun``:

.. code-block:: bash

   mpirun -n 4 python my_bobe_script.py

MPI is handled transparently inside :class:`~BOBE.bo.BOBE`:

* **Worker ranks** (``rank > 0``) enter a wait loop inside ``BOBE.__init__`` and receive
  likelihood evaluation, Cobaya initialization, and GP fitting restart tasks from rank 0.
* **Return value**: Only rank 0 returns the ``results`` dictionary from :meth:`~BOBE.bo.BOBE.run`;
  worker ranks return ``None``. Guard post-processing code with ``if results is not None:``.
* **Batch size adjustment**: In MPI mode, ``batch_size`` is automatically adjusted to a multiple
  of the number of MPI processes (at least ``nprocs``) for load balancing.
* **Static vs. dynamic dispatch**: By default (``dynamic_dispatch=False``), BOBE uses static
  round-robin assignment across all ranks (including rank 0), which is deterministic for a fixed
  ``seed`` and process count. Pass ``dynamic_dispatch=True`` to assign tasks to the first available
  worker when individual likelihood evaluations have highly variable runtimes.

JAX Multi-Device CPU Parallelism
--------------------------------

NumPyro NUTS chains can run in parallel across CPU cores via ``jax.pmap``. Set ``XLA_FLAGS``
**before** importing ``BOBE`` (or ``jax``):

.. code-block:: python

   import os
   os.environ["XLA_FLAGS"] = f"--xla_force_host_platform_device_count={os.cpu_count()}"

   from BOBE import BOBE, GP, RBFKernel

Checkpointing, Outputs & Resuming
---------------------------------

When ``save=True`` (the default), BOBE writes the following files under ``save_dir`` using
``likelihood_name`` as the file root:

* ``<name>.pkl``: Unified checkpoint updated every ``save_step`` iterations and at run completion,
  storing the full surrogate state (kernel, transforms, classifier, training data), iteration
  counters, convergence history, timing breakdown, and posterior samples.
* ``<name>_summary.json``: Human-readable final summary (evidence, convergence status, timing,
  GP metadata, and weighted parameter means/stds/quantiles).
* ``<name>.txt``, ``<name>.paramnames``, ``<name>.ranges``: GetDist-compatible posterior chain files.
* ``<name>.minimum`` and ``<name>.minimum.txt``: GetDist-compatible best-fit (maximum log-likelihood) files.

Resuming from a Checkpoint
~~~~~~~~~~~~~~~~~~~~~~~~~~

Pass ``resume=True`` and ``resume_file`` (with or without the ``.pkl`` suffix). The surrogate is
reconstructed automatically from the checkpoint, so ``gp`` does not need to be passed:

.. code-block:: python

   bobe = BOBE(
       loglikelihood=my_loglike,
       param_list=param_list,
       param_bounds=param_bounds,
       likelihood_name="my_run",
       save_dir="./results",
       resume=True,
       resume_file="./results/my_run.pkl",
   )
   results = bobe.run(logz_threshold=0.02, max_evals=300)

.. note::
   If the previous run already converged, BOBE skips the optimization loop unless you provide a
   strictly smaller ``logz_threshold`` than the previously converged threshold.

Diagnostics & Summary Plotting
------------------------------

Load any saved run with :meth:`~BOBE.utils.results.BOBEResults.load_results` and visualize
evidence evolution, GP hyperparameters, acquisition values, KL divergences, and timing with
:class:`~BOBE.utils.plot.BOBESummaryPlotter`:

.. code-block:: python

   from BOBE import BOBEResults, BOBESummaryPlotter

   res = BOBEResults.load_results("./results/my_run.pkl")
   plotter = BOBESummaryPlotter(res)
   fig = plotter.create_summary_dashboard(
       gp_data=res.get_gp_data(),
       best_loglike_data=res.get_best_loglike_data(),
       acquisition_data=res.get_acquisition_data(),
       save_path="./results/my_run_dashboard.pdf",
   )

Reproducibility
---------------

Pass an integer ``seed`` to :class:`~BOBE.bo.BOBE` to seed Python, NumPy, and JAX RNGs globally.
In serial mode or MPI mode with static dispatch (``dynamic_dispatch=False``) at a fixed process
count, runs with the same ``seed`` are reproducible.
