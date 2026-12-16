Method
======

The idea
--------

The wavelength range is cut into chunks of about 20 Angstrom, with edges placed in gaps between lines. For each
chunk, every star is synthesized with the current list (the *base* spectrum). Then it is synthesized again with
lines perturbed, by +0.2 dex in log gf or, for strong lines, in log gamma6. The difference is each parameter's
**response**, a column of the Jacobian. Lines whose influence intervals do not overlap are perturbed in the same
synspec run ("colouring"), so a chunk needs about as many runs as its deepest overlap, not one per line.

A linearized least-squares fit against all stars then solves all parameters of the chunk at once:

- log gf and log gamma6 of each line *family* (HFS and isotope components of one transition move together);
- per star, a velocity and a linear continuum;
- globally, the per-element abundances of every star other than the Sun.

The fit has Gaussian priors and hard bounds on every parameter. The spectra are re-synthesized with the new
values and the step repeated (Gauss-Newton). gf and damping separate because gf sets the core and the strength,
while damping sets the wings. The Sun, with known abundances, pins gf; the other stars' abundances are free per
element, and lines invisible in the Sun are calibrated in the giants at those abundances.

Model of an observed pixel of star *s* in chunk *c*:

.. math::

   M(\lambda) = (a_0 + a_1 x)\,\bigl[G_s * B\bigr]\!\left(\frac{\lambda}{1 + v/c}\right), \qquad
   B = \sum_k w_k\,\mathrm{base}_k

where the base spectrum *B* is the weighted sum of syntheses at the corners of a bilinear Teff / log g cell of
MARCS models, :math:`G_s` a Gaussian of the star's broadening FWHM (instrument, macroturbulence, rotation), and
*x* the normalized wavelength within the chunk. Pixel weights are :math:`1/(\sigma^2 + \mathrm{floor}^2)`, times
the pixel spacing over 0.01 Angstrom so that dense FTS sampling is not over-weighted. The floor (0.5 % for the
Sun, 0.8-2 % for the other stars) stands for model error and keeps any one star from dominating. See
:mod:`astrogf.solve` for the solver (Schur complement for the global abundances, active-set bounds, step
limits, a per-parameter trust region, pruning of insensitive and degenerate parameters).

Calibration strategy: the Sun as the anchor
-------------------------------------------

The line list and the non-solar stars' parameters depend on each other. A gf calibrated against a star with
wrong parameters absorbs that error, and a star's parameters fitted with wrong gf absorb those errors. Taking
the stars' parameters from the literature would make the calibration depend on other analyses (other codes,
models, line lists, solar scales). The calibration is therefore staged so that the Sun is the only fixed input:

.. list-table::
   :header-rows: 1
   :widths: 14 30 26 30

   * - step
     - fitted
     - held fixed
     - how
   * - 0. Sun only
     - gf and damping of every family the Sun constrains
     - the Sun: Teff, log g, abundances (the solar scale)
     - the pipeline with ``AGF_STARS=sun``, from the raw list
   * - 1. stars
     - for each other star: [M/H] of the atmosphere, vmicro, C/N/O, per-element abundances, broadening (Teff and
       log g fixed or with priors)
     - the line list
     - :mod:`astrogf.stepfit` (re-synthesis with MARCS models)
   * - 2. line list
     - gf and damping with all stars; per-element abundances (free per star)
     - the Sun; the other stars' atmospheres from step 1 (``AGF_STARFIT``)
     - the pipeline with all stars, warm-started from step 0
   * - 3. repeat
     - steps 1-2 until converged
     -
     -

Notes:

- **What the Sun can and cannot fix (step 0).** With the solar abundances fixed, a line's gf is determined in
  the Sun. Damping is constrained only by the wings of strong solar lines; for weak lines it has no effect and
  stays at its start value. Blends constrain only the summed strength of their components, and lines too weak in
  the Sun are not constrained at all: they stay at their raw values (priors), to be fixed by the giants in step 2,
  where other temperatures change relative line strengths.
- **Teff and log g** of benchmark stars come from interferometric diameters and bolometric fluxes, or from mass
  and radius, which are more fundamental than anything an infrared spectrum gives. They enter step 1 as priors
  or are held fixed (``--fix teff,logg``): a prior alone does not hold log g, because the giants' H-band spectra
  pull it 0.2-1 dex low.
- **[M/H], vmicro, C, N, O and the abundances** are model-dependent spectroscopic quantities, so they are fitted
  with this code, line list and atmospheres rather than taken from the literature.
- **Iteration.** Per-element abundances stay free in every line-list solve (they are cheap there). The
  atmosphere-level parameters need re-synthesis and are updated every few line-list iterations. Convergence:
  every star's parameters change by less than ~0.02 dex ([M/H], CNO) and 0.05 km/s (vmicro) between outer
  iterations, and the gf no longer drift.
- **Solar abundance scale.** Grevesse, Asplund & Sauval (2007), from synspec's ``atomic.solar()`` (the scale of
  the MARCS 2008 grid), with C, N and O on a "1D-molecular" scale fitted to the solar CN, CO and OH lines
  (``SUN_ABU_DEFAULT`` in :mod:`astrogf.config`; ``AGF_SUN_ABU`` overrides it). The calibrated gf are tied to
  this scale: with another solar scale, shift each element's gf by the difference in its solar abundance.
- **Limits.** A self-consistent fit makes 1D LTE and MARCS systematics consistent; it does not remove them. If
  the models cannot reproduce a star, the iteration converges to a compromise, and the residual appears in the
  star's abundance pattern.

Laboratory gf and missing lines
-------------------------------

- **Lab gf priors** (:mod:`astrogf.labgf`): lines with NIST ASD or APOGEE DR17 laboratory gf get a prior centred
  on the lab value with sigma = the lab error and bounds of +-2 sigma, and start there. Without one, each gf has
  a 0.5 dex soft prior inside ``GF_BOUNDS``.
- **Rescue** (:mod:`astrogf.rescue`): a line whose starting gf is 1-2 dex too low barely responds to a 0.2 dex
  perturbation and would be frozen at the first Jacobian iteration. ``astrogf.rescue`` looks for absorption the
  model cannot explain and the weak list lines that could explain it; ``astrogf.setup --rescue`` makes them
  candidates and starts them at a curve-of-growth estimate.
- **Missing lines** (:mod:`astrogf.missing`, :mod:`astrogf.carrier`): absorption features with no carrier in the
  list are catalogued; a carrier test asks which species and lower-level energy reproduce a feature in every
  star with one gf. Features without a carrier are masked (``AGF_FEATMASK``), so they cannot pull the gf of
  neighbouring lines; lines from another list can be added with :mod:`astrogf.addlines`.

Approximations to know about
----------------------------

- **Approximate Jacobian, exact residual.** Responses come from one model corner (``jac_corner``), while the
  base spectrum is the corner interpolation, and responses from earlier iterations are reused by base-only
  iterations. Both affect the convergence rate, not where it converges, unless the Jacobian is badly off.
- **Abundances.** The abundance derivative is the sum of the gf responses of that element's active families.
  This neglects electron-donor and continuum effects and the element's weak, unparameterized lines. C, N and O
  are fixed in the line-list solve (set by the molecules; fitted in step 1).
- **Molecules and H lines** are never adjusted: they are part of the base spectrum.
- **Strength proxy.** Candidate selection uses a crude opacity ratio (:func:`astrogf.setup.proxy`); thresholds
  are generous, and iteration 0 prunes insensitive parameters. ``diag/iter00_proxy.txt`` shows the fraction kept
  per proxy bin: if the lowest bins still keep a large fraction, lower ``proxy_min`` and rerun setup.
- **Archive spectra** (Aldebaran, eps Eri, Dubhe) are corrected with a telluric model from the solar atlas and
  masked where the correction is large, and degraded to a common instrumental FWHM; their ``fwhm`` in
  ``STARS`` adds macroturbulence and is fitted by :mod:`astrogf.stepfit` or set by the broadening scan.
