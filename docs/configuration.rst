Configuration
=============

All settings are in :mod:`astrogf.config`: site paths from environment variables, the wavelength range and
chunking, thresholds, priors and bounds, and the stars. The environment variables are read when
``astrogf.config`` is first imported, so set them before running a step.

Environment variables
---------------------

.. list-table::
   :header-rows: 1
   :widths: 18 52 30

   * - variable
     - meaning
     - default
   * - ``AGF_ROOT``
     - working directory of a fit: ``setup/``, ``obs/``, ``runs/``, ``state/``, ``work/``, ``diag/``,
       ``stars/``. Use one per fit (e.g. one per calibration step).
     - the current directory
   * - ``AGF_SYNSPEC``
     - synspec install: ``python/`` (synple-derived package, with ``synspec/linelists/``) and ``bin/``
       (``synspec54``)
     - ``~/projects/synspec``
   * - ``AGF_MARCS``
     - MARCS 2016 model atmospheres (``mod_z*/`` subdirectories)
     - ``~/atmos/MARCS_v3_2016``
   * - ``AGF_ATOMLIST``
     - starting atomic list; all fitted offsets are relative to it (e.g. a list with added lines from
       :mod:`astrogf.addlines`)
     - ``AGF_SYNSPEC/python/synspec/linelists/gfATO.19.11``
   * - ``AGF_STARS``
     - stars of the run, comma separated (keys of ``STARS``)
     - ``sun,arcturus,aldebaran,epseri``
   * - ``AGF_STARFIT``
     - directory of ``STAR.json`` from :mod:`astrogf.stepfit`: each star's atmosphere, vmicro, broadening and
       abundances (step 2 of the calibration)
     - unset
   * - ``AGF_ABU_FIXED``
     - extra atomic numbers whose abundance is never freed in the line-list solve, e.g. ``23,58,60`` (C, N, O
       are always fixed there)
     - unset
   * - ``AGF_FEATMASK``
     - file of rest-frame windows excluded from the fit, one per line: ``wave_A half_width_A [star] [# comment]``
       (unidentified features, so they cannot pull neighbouring lines)
     - unset
   * - ``AGF_SUN_ABU``
     - solar C/N/O as absolute log epsilon, ``6:8.56,7:7.98``; ``gas07`` for the plain Grevesse+2007 mix
     - ``SUN_ABU_DEFAULT`` (C 8.40, N 8.04, O 8.92)
   * - ``AGF_ARCMOL``
     - molecular list of the giants (Arcturus-calibrated CN/CO/OH)
     - ``~/turbo/arcturus/gfMOLarc.20.11``
   * - ``AGF_SUNMOL``
     - molecular list of the Sun and eps Eri
     - ``AGF_SYNSPEC/python/synspec/linelists/gfMOLsun.20.11``
   * - ``AGF_DR17``
     - APOGEE DR17 atomic list in synspec binary form (only :mod:`astrogf.compare_dr17`,
       :mod:`astrogf.dr17_extra`)
     - ``~/dr17_linelists/dr17atoms.11``
   * - ``AGF_CONDA_ENV``
     - conda environment activated by the ``.sbatch`` scripts
     - unset
   * - ``AGF_CHUNKS``
     - chunk range ``I0:I1`` for ``agf_chain.sbatch``
     - all chunks

The stars
---------

``astrogf.config.ALL_STARS`` holds every configured star; ``STARS`` only those selected by ``AGF_STARS``.
Configured: ``sun`` (NSO disk-centre atlas), ``arcturus`` (Hinkle+1995 atlas), ``aldebaran`` and ``epseri``
(Kitt Peak FTS archive co-adds, mostly H band), ``muleo`` (check star), ``dubhe`` (one Y/J/H archive scan) and
``tenleo`` (CRIRES-POP). Each entry is a dict:

.. list-table::
   :header-rows: 1
   :widths: 18 82

   * - key
     - meaning
   * - ``corners``
     - list of (MARCS model file, weight). The base spectrum is their weighted sum. ``_bilin(teff, logg, t0, t1,
       g0, g1, mh, am, pp)`` builds the four corners of a bilinear Teff / log g cell (``pp=True``:
       plane-parallel dwarf models, else spherical).
   * - ``jac_corner``
     - index of the corner used for the finite-difference (Jacobian) runs; usually the one of largest weight
   * - ``mh``, ``am``
     - [M/H] and [alpha/M] of the synthesis (abundances scale with them)
   * - ``vmicro``
     - microturbulence (km/s)
   * - ``mu1``
     - True: disk-centre intensity (solar atlases); False: flux
   * - ``molists``
     - molecular line lists for synspec
   * - ``dw``
     - synthesis step; negative = uniform in ln lambda, abs(dw) Angstrom at mid-chunk
   * - ``fwhm``
     - Gaussian broadening after synthesis (km/s): instrument, macroturbulence, rotation
   * - ``vsys``
     - prior centre of the per-chunk velocity (km/s); 0 when ``obs/STAR.npz`` is in the rest frame
   * - ``sigma``, ``floor``
     - pixel noise and model-error floor of the weight 1/(sigma**2 + floor**2); ``sigma`` 0 uses the per-pixel
       ``sigma`` of the obs file
   * - ``fit_abund``
     - free per-element abundances in the line-list solve (False for the Sun: it sets the gf scale)
   * - ``xh``, ``cno``
     - start [X/H] per element (``{Z: value}``) and absolute log epsilon of C, N, O
   * - ``proxy_t``
     - (T, log Pe) of a representative line-forming layer, for the strength proxy (:func:`astrogf.setup.proxy`)
   * - ``proxy_min``, ``strong_proxy``
     - candidate threshold, and threshold above which a family also gets a damping parameter
   * - ``mask_resid``
     - residual above which pixels no parameter can explain are masked
   * - ``feat``
     - (feature threshold, line match tolerance in Angstrom, depth at ``proxy_min``) for :mod:`astrogf.rescue`
       and :mod:`astrogf.missing`

.. _adding-a-star:

Adding a star
-------------

1. **Prepare the spectrum** as ``AGF_ROOT/obs/NAME.npz`` with keys ``wave`` (air, Angstrom, star's rest frame,
   sorted), ``flux`` (normalized to roughly 1; a linear continuum is fitted per chunk), ``ok`` (boolean usable
   pixels: mask tellurics, gaps and artefacts), ``tell`` (telluric transmission, informational) and, if known,
   ``sigma`` (per-pixel noise of the normalized flux). Kitt Peak FTS archive spectra can be reduced with
   :mod:`astrogf.fts_reduce`; ``scripts/tenleo_build.py`` is an example for a published, already reduced
   spectrum.
2. **Add an entry to** ``STARS`` in ``astrogf/config.py``. Copy the most similar star (a giant or a dwarf) and
   change:

   - ``corners`` with ``_bilin``: the star's Teff and log g and the MARCS grid nodes around them, at the [M/H]
     node nearest the star's and its [alpha/M]; ``jac_corner`` = the corner of largest weight;
   - ``mh``, ``am``, ``vmicro`` from the literature (start values; step 1 fits them);
   - ``mu1=False``, the molecular lists (``AGF_ARCMOL`` for cool giants), ``dw``;
   - ``fwhm``: instrumental FWHM plus a guess for macroturbulence (fitted by :mod:`astrogf.stepfit`);
   - ``vsys=0.0`` if the spectrum is in the rest frame;
   - ``sigma`` (0 if the obs file has ``sigma``) and a ``floor`` that sets how much the star counts against the
     others;
   - ``fit_abund=True``, ``xh={}``, ``cno={}`` (or literature values), ``proxy_t`` (about Teff and a log Pe of the
     line-forming layer), and the thresholds of a similar star.

   For example, a K giant observed at R ~ 50 000 in its rest frame:

   .. code-block:: python

      "mystar": dict(
          corners=_bilin(4600, 2.4, 4500, 4750, 2.0, 2.5, 0.0, 0.0, False),
          jac_corner=1,                 # 4750/2.0 ... pick the largest weight
          mh=-0.1, am=0.0, vmicro=1.4,
          mu1=False,
          molists=[_env("AGF_ARCMOL", "~/turbo/arcturus/gfMOLarc.20.11"), LD+"gfTiO.20.11", LD+"H2O-8.20.11"],
          dw=-0.02,
          fwhm=9.0,                     # 6 km/s instrumental + macroturbulence: fitted by stepfit
          vsys=0.0,
          sigma=0.0, floor=0.010,
          fit_abund=True, xh={}, cno={},
          proxy_t=(4600.0, 0.3), proxy_min=-14.0, strong_proxy=-12.0, mask_resid=0.05,
          feat=(0.03, 0.10, 0.01)),

3. **Check the MARCS models exist** (``config._marcs`` builds the file names under ``AGF_MARCS``).
4. **Fit the star's parameters** against the current list (step 1), and use them in the next line-list round:

   .. code-block:: bash

      python -m astrogf.stepfit mystar N 64 --fix teff,logg --out FIT/starfit/mystar.json
      export AGF_STARS=sun,arcturus,mystar AGF_STARFIT=FIT/starfit

   A new star can also be held out: fit its parameters but leave it out of ``AGF_STARS``, and compare the
   starting and calibrated lists on it with :mod:`astrogf.listcmp`.

Other settings
--------------

Module-level constants of :mod:`astrogf.config` (edit the file to change them):

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - name
     - meaning
   * - ``WMIN``, ``WMAX``
     - air wavelength range (Angstrom) of lines that may be calibrated (9000, 18000)
   * - ``CHUNK``, ``SYNPAD``, ``FITPAD``, ``SUBLIST_PAD``
     - nominal chunk width, synthesis padding, fit padding, and the distance within which lines go into a
       chunk's sub-list (Angstrom)
   * - ``FAM_DE``, ``FAM_DW``
     - family grouping: level energies within ``FAM_DE`` cm-1, wavelengths within ``FAM_DW`` Angstrom
   * - ``HALF_GF``, ``HALF_DMP``, ``COLOR_GAP``
     - influence half-widths of gf and damping perturbations beyond a family's extent, and the gap between
       intervals perturbed in one run (Angstrom)
   * - ``DGF``, ``DDMP``
     - finite-difference steps (dex)
   * - ``GF_PRIOR_SIG``, ``GF_BOUNDS``, ``DMP_PRIOR_SIG``, ``DMP_BOUNDS``
     - priors and hard bounds of the gf and damping offsets (dex) without a lab value
   * - ``GF_RESCUE_HI``, ``GF_RESCUE_SIG``, ``RESCUE_PROTECT``
     - upper gf bound and prior of rescued families; region around them never masked
   * - ``ABU_PRIOR_SIG``, ``ABU_FIXED``, ``ABU_MIN_FAM``
     - abundance prior (dex), elements never freed, minimum active gf families to free an element
   * - ``VEL_PRIOR_SIG``, ``VEL_MAX``
     - per-chunk velocity prior and hard limit around ``vsys`` (km/s)
   * - ``SENS_MAX_SIG``, ``RHO_TIE``
     - pruning: data-only sigma above which a parameter is frozen; correlation above which the weaker of two
       parameters is frozen
   * - ``LM_DAMP``, ``MAXSTEP``
     - Levenberg-Marquardt damping; per-iteration step limits (dex)
   * - ``DEEP_CORE``
     - pixels where the model is below this are not fitted (NLTE / chromospheric cores)
   * - ``OBS_MINRUN``
     - usable-pixel runs shorter than this are dropped
   * - ``PER_ANGSTROM``, ``REF_DLAM``
     - weight pixels by their spacing relative to ``REF_DLAM``
