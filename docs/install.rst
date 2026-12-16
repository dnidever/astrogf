Installation and quick start
============================

Install
-------

.. code-block:: bash

   git clone https://github.com/dnidever/astrogf
   cd astrogf
   pip install -e .              # or: pip install git+https://github.com/dnidever/astrogf
   pip install -e ".[docs]"      # also Sphinx, to build these pages

This installs the ``astrogf`` package with numpy, scipy, matplotlib and astropy. Python 3.9 or later.

Not installed by pip, and needed for any synthesis:

- **synspec**: the synple-derived Python package and the ``synspec54`` binary, built with the ExoMol
  partition-function fix (``IPFEXO=2`` default; without it CN and OH come out too weak). Point ``AGF_SYNSPEC`` at
  the install, which must contain ``python/`` (the package, with ``synspec/linelists/``) and ``bin/``. The
  starting atomic list ``gfATO.19.11`` and the molecular lists are read from ``python/synspec/linelists/``.
- **MARCS model atmospheres**, 2016 release, in ``AGF_MARCS/mod_z*/``.
- The **observed spectra** and **laboratory gf tables**: ``python -m astrogf.download all --dest data`` fetches
  every downloadable input (about 100 MB, slowly). The four prepared spectra are also in the repository's
  ``spectra/`` directory as FITS tables. See ``DATA.md`` in the repository for every source.

Running the steps
-----------------

Every pipeline step is a module run as a script:

.. code-block:: bash

   python -m astrogf.STEP [arguments]      # e.g. python -m astrogf.setup
   astrogf-STEP [arguments]                # the same, as a console script (e.g. astrogf-setup)
   python -m astrogf.STEP -h               # its options

The module docstrings (see :doc:`api`) describe every step's arguments, inputs and outputs. Commands work from
any directory: a fit's files live in ``AGF_ROOT`` (default: the current directory). Run the steps that read
downloaded files (``obs``, ``fts_reduce``, ``labgf``) with ``python -I``, which keeps Python from importing code
that sits next to the data.

Quick start
-----------

A minimal Sun-only calibration of a few chunks, to check an installation:

.. code-block:: bash

   export AGF_SYNSPEC=$HOME/projects/synspec AGF_MARCS=$HOME/atmos/MARCS_v3_2016
   export AGF_ROOT=$PWD/test AGF_STARS=sun

   # observed spectrum -> $AGF_ROOT/obs/sun.npz
   python -m astrogf.download nso --dest data
   python -I -m astrogf.obs sun data/nso_niratl data/nso_photatl

   # candidates, families, chunks, iteration 0 state -> setup/, state/iter00.npz
   python -m astrogf.setup

   # one Gauss-Newton iteration on chunks 300-305 with 8 processes
   python -m astrogf.run 0 8 --chunks 300:305       # synspec runs -> runs/iter00/
   python -m astrogf.solve 0 --chunks 300:305       # -> state/iter01.npz, diag/iter00_*.txt
   python -m astrogf.run 1 8 --chunks 300:305
   python -m astrogf.solve 1 --chunks 300:305

   # look at the fit
   python -m astrogf.qa 1 --chunks 300:305          # -> diag/qa_iter01/index.html

   # write the calibrated list
   python -m astrogf.apply 2 test/gfATOastro.19.11

A full calibration runs ``astrogf.run`` with all chunks on a cluster node: about 450 chunks, each with several
corner models and finite-difference runs per star. The SLURM scripts ``agf_iter.sbatch`` (one iteration) and
``agf_chain.sbatch`` (several iterations in one job) in the repository do that; their ``#SBATCH`` account,
partition and conda lines are site-specific. Set ``AGF_CONDA_ENV`` to the conda environment that has astrogf
installed, and submit from the directory that should hold ``logs/`` (create it first). See :doc:`pipeline`.

Building these docs
-------------------

.. code-block:: bash

   pip install -e ".[docs]"
   cd docs && make html          # sphinx-build -W -b html . _build/html

The API pages import every module; ``synspec`` is mocked, so no synspec install is needed to build them.
