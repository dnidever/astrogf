Pipeline
========

Overview of the steps, in order. Each is ``python -m astrogf.STEP``; the module pages in :doc:`api` list every
option. ``ITER`` is an iteration number; state ``N`` is ``state/iterNN.npz`` in ``AGF_ROOT``.

=======================  =========================================================================================
step                     what it does
=======================  =========================================================================================
``download``             fetch the atlases, archive FTS spectra and lab gf tables
``obs``                  Sun and Arcturus atlases to ``obs/STAR.npz`` (air, rest frame, telluric masks)
``fts_reduce``           co-add Kitt Peak FTS archive spectra of one star to ``obs/STAR.npz``
``labgf``                lab gf priors: ``setup/prior_override.txt``
``setup``                candidate families, chunks, starting parameters: ``setup/``, ``state/iter00.npz``
``run``                  synthesis of one iteration (base + finite differences): ``runs/iterNN/``
``solve``                Gauss-Newton step: ``state/iter{N+1}.npz``, ``diag/iterNN_*.txt``
``stepfit``              one star's atmosphere and abundances against a fixed list: ``stars/STAR.json``
``apply``                the calibrated full list (``.11`` + ``.00`` + change tables)
``qa``, ``slider``       HTML reports of an iteration
``listcmp``              compare whole lists on all stars
``rescue``, ``missing``  absorption the model cannot explain; lines to rescue or add
=======================  =========================================================================================

1. Prepare the observations
---------------------------

Run where the downloaded data are; then copy ``obs/`` to the cluster.

.. code-block:: bash

   python -m astrogf.download all --dest data
   python -I -m astrogf.obs arcturus data/arcturus
   python -I -m astrogf.obs sun data/nso_niratl data/nso_photatl
   python -I -m astrogf.fts_reduce aldebaran "alf Tau" arcturus data/sparc/fits    # needs obs/sun.npz
   python -I -m astrogf.fts_reduce epseri "eps Eri" sun data/sparc/fits

Any other star needs an ``obs/STAR.npz`` with the same keys (``wave`` in air Angstrom in the star's rest frame,
``flux`` roughly normalized, ``ok`` usable-pixel mask, ``tell`` telluric transmission; optionally ``sigma``, the
per-pixel noise). See :ref:`adding-a-star`.

2. Lab gf priors (optional)
---------------------------

.. code-block:: bash

   python -m astrogf.setup                                      # families first: labgf matches to them
   python -I -m astrogf.labgf data/labgf/nist --apogee data/labgf/apogee/linelist.20200921.nlte.txt
   python -m astrogf.setup                                      # again: reads setup/prior_override.txt

3. Step 0: the Sun alone
------------------------

.. code-block:: bash

   export AGF_ROOT=$PWD/fit0 AGF_STARS=sun
   python -m astrogf.setup [--rescue RESCUE.txt]
   sbatch --export=ALL agf_chain.sbatch - "0:jac 1:jac 2:base 3:jac 4:base 5:jac 6:base"

``agf_chain.sbatch`` runs ``astrogf.run`` then ``astrogf.solve`` for each ``ITER:jac`` (full Jacobian) or
``ITER:base`` (base spectra only, reusing the last Jacobian: cheap) in one job. On a single machine, the same
by hand:

.. code-block:: bash

   python -m astrogf.run 0 NCPU            # iteration 0: full Jacobian
   python -m astrogf.solve 0               # prunes insensitive / degenerate parameters -> iter01
   python -m astrogf.run 1 NCPU            # full Jacobian again (after pruning)
   python -m astrogf.solve 1
   python -m astrogf.run 2 NCPU --base-only
   python -m astrogf.solve 2               # ... alternate jac and base iterations

Test on a few chunks first with ``--chunks I0:I1`` (passed to both ``run`` and ``solve``; ``AGF_CHUNKS`` for
``agf_chain.sbatch``). Converged when ``diag/iterNN_chunks.txt`` chi2 and the median steps printed by
``solve`` stop changing.

4. Step 1: the other stars
--------------------------

Each other star against the step-0 list (``N`` = last iteration of step 0): [M/H], vmicro, broadening and
[X/M] (C, N, O included), with Teff and log g held at the literature values:

.. code-block:: bash

   python -m astrogf.stepfit arcturus N 64 --every 2 --fix teff,logg --out fit1/starfit/arcturus.json
   python -m astrogf.stepfit aldebaran N 64 --every 2 --fix teff,logg --out fit1/starfit/aldebaran.json

Scratch only: nothing in ``runs/`` or ``state/`` of step 0 is changed.

5. Step 2: all stars
--------------------

A new ``AGF_ROOT``, warm-started from step 0, with the stars' atmospheres and abundances from step 1:

.. code-block:: bash

   export AGF_ROOT=$PWD/fit1 AGF_STARS=sun,arcturus,aldebaran,epseri AGF_STARFIT=$PWD/fit1/starfit
   python -m astrogf.setup --init-state fit0/state/iterN.npz --init-families fit0/setup/families.npz
   sbatch --export=ALL agf_chain.sbatch - "0:jac 1:jac 2:base 3:jac 4:base 5:jac 6:base"

With ``AGF_STARFIT`` set, the model structure is taken at the MARCS [M/H] node nearest the fitted [M/H], the
abundances exactly. Repeat steps 1-2 until the stars' parameters stop changing.

6. Write the calibrated list
----------------------------

.. code-block:: bash

   python -m astrogf.solve N --broadening STAR --dry          # optional: weak-line FWHM scan of a star
   python -m astrogf.apply N lists/gfATOastro.19.11 --average 4 --dmp-species

``--average 4`` averages the last four states (oscillating blends); ``--dmp-species`` gives lines without a
damping parameter their species' median fitted damping offset. Ranges calibrated in separate fits (e.g. Y/J and
H bands) are joined with ``scripts/merge_lists.py``.

Diagnostics
-----------

.. code-block:: bash

   python -m astrogf.qa N --ref 0                      # diag/qa_iterNN/index.html: every chunk, every star
   python -m astrogf.slider N --inline                 # diag/slider_iterNN/index.html: what-if sliders
   python -m astrogf.try changes.json                  # exact synspec check of slider changes
   python -m astrogf.listcmp run 64 start=gfATO.19.11 final=lists/gfATOastro.19.11 --iter N
   python -m astrogf.listcmp chi2                      # chi2 of each list, per chunk and star
   python -m astrogf.rescue final rescue.txt           # far-too-weak lines -> setup --rescue
   python -m astrogf.missing final missing.txt         # absorption with no line in the list
   python -m astrogf.carrier N 64 features.txt carrier/  # which species could make a feature
