Using the calibrated line list
==============================

Most users will not rerun the calibration: they want to synthesize spectra with the calibrated list. This page
says what the list is, how to use it, and what to keep consistent so that it does what it was calibrated to do.

What it is
----------

A synspec binary atomic list (``.11`` with its ``.00`` stats file) covering 9000-18000 Angstrom (air). It is the
starting list (synspec's ``gfATO.19``) with, for each calibrated line family, the fitted offsets in log gf and log
gamma6 (van der Waals) applied, ten lines moved to corrected wavelengths, and a few dozen pseudo-lines for
absorption no known line accounts for. The final release combines the Y/J calibration (9000-14000 Angstrom; Sun,
Arcturus, Dubhe, 10 Leo) and the H calibration (14000-18000 Angstrom; Sun, Arcturus, Aldebaran, eps Eri). A plain
text table lists the starting and calibrated values of every changed family (``OUTNAME_changes.txt``, see
:doc:`outputs`).

Outside 9000-18000 Angstrom the list is the starting list, unchanged.

Synthesizing with it
--------------------

Pass it to synspec like any other atomic list, together with the molecular lists. With the synple-derived
``synspec`` Python package:

.. code-block:: python

   from synspec import synthesis
   import numpy as np

   model = "s4000_g+1.0_m1.0_t02_x3_z-0.50_a+0.25_c+0.00_n+0.00_o+0.25_r+0.00_s+0.00.mod"   # MARCS
   lists = ["gfATOastro.19.11",                        # the calibrated atomic list
            "gfMOLsun.20.11", "gfTiO.20.11", "H2O-8.20.11"]   # giants: a CN/CO list with your 12C/13C
   flux, cont, wave = synthesis.do_synspec("run", model, lists, -0.5, 0.25, abundances,
                                           [15000.0, 15200.0], dw=-0.02, vmicro=1.8)
   spec = flux / cont

``abundances`` is the 99-element array of number abundances relative to H that synspec takes (see
:func:`astrogf.config.abundances` for how the calibration builds it).

Keep these consistent with the calibration
------------------------------------------

The fitted log gf values absorb the systematic errors of the modelling they were fitted with. The list
reproduces the benchmark spectra best, and gives the most accurate abundances, when it is used the same way:

* **synspec in 1D LTE on MARCS model atmospheres** (plane-parallel for dwarfs, spherical for giants). Other codes
  (Turbospectrum, MOOG, Korg) can read a converted list, but their continuous opacities, partition functions and
  damping treatment differ; expect offsets of a few hundredths of a dex in some lines.
* **The solar abundance scale.** The Sun was fitted with Grevesse, Asplund & Sauval (2007) abundances, except
  C, N and O, which use the "1D-molecular" values C 8.40, N 8.04, O 8.92 fitted from the solar CN, CO and OH lines
  (:data:`astrogf.config.SUN_ABU_DEFAULT`). Abundances derived with the list are on that scale: report [X/H]
  relative to it.
* **The molecular lists.** CN, CO and OH lines were held fixed at synspec's lists with the ExoMol partition
  function fix (synspec ``IPFEXO`` default). A synspec build without that fix makes CN and OH up to a factor of two
  too weak, and the calibration would then be inconsistent with the molecular blends around the atomic lines. The
  giants were calibrated with synspec's molecular list rescaled to 12C/13C = 7.5.
* **Microturbulence and broadening** are fitted per star; use your own analysis's values.

How much it matters
-------------------

At JWST/NIRSpec G140H resolution (R about 2700), for M31-like giants (4000-4500 K, log g 1.0-1.5, [M/H] -0.5 to
-1.0), the calibrated and starting lists differ by only 0.2-0.5% rms per pixel, but the difference is systematic.
Analysing calibrated-list spectra with the starting list gives Fe 0.08-0.12 dex too low, Ca about 0.15 dex too
low, Ti and Cr 0.03-0.09 dex too low and Al about 0.1 dex too high; C, N, O, Mg and Si change by less than
0.03 dex. See ``scripts/nirspec_test.py`` and the paper for the setup.

At high resolution the gains are larger: the solar chi-square per pixel drops from 26.2 to 3.2 in the H band and
from 3.7 to 1.9 in Y/J, and that of 10 Leo, a giant held out of the H-band fit, from 32.9 to 8.0.

Limitations
-----------

* Four stars constrain each band. Lines that are weak or blended in all of them keep their starting values.
* The calibration is effective, not physical: a gf that absorbs a 1D LTE or non-LTE error is right for 1D LTE
  synspec work and wrong as an atomic constant. Lines with laboratory gf are held near them by their lab
  uncertainties.
* Stars far from the benchmarks' parameters (M giants much cooler than Aldebaran, very metal-poor stars, dwarfs
  much hotter than the Sun) are extrapolations.
