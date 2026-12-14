# astrogf: astrophysical log gf and vdW damping from FTS spectra of the Sun, Arcturus and other benchmark stars (Jacobian least squares)

Calibrates the log gf and van der Waals damping of a synspec atomic line list against FTS atlases of the Sun
(disk centre) and Arcturus, plus co-added Kitt Peak FTS archive spectra of Aldebaran and ε Eri (mostly the H band).
Every star is an entry of `STARS` in `astrogf.config`; `AGF_STARS` (e.g. `sun,arcturus`) selects the stars of a run
(default: all four). The first goal is an astrophysically adjusted list from 9000 Å to 2 µm. The current
configuration (`WMIN`, `WMAX` in `astrogf.config`) and prepared spectra cover 9000–18000 Å. Synthesis runs on a SLURM
cluster. External inputs (atlases, atmospheres, synspec) are described in [DATA.md](DATA.md).

## Data products
The four prepared spectra (Sun, Arcturus, Aldebaran, ε Eri; 0.76–1.82 µm, normalized, air wavelengths, rest
frame, with usable-pixel masks) are in [`spectra/`](spectra/) as gzipped FITS tables, readable with
`astropy.io.fits`. See [spectra/README.md](spectra/README.md).

## Installation
```
git clone https://github.com/dnidever/astrogf
cd astrogf
pip install -e .          # or: pip install git+https://github.com/dnidever/astrogf
```
This installs the `astrogf` package (numpy, scipy, matplotlib and astropy come with it). Every pipeline step is a
module run as a script, `python -m astrogf.STEP ...`, and most also have a console script `astrogf-STEP`
(e.g. `astrogf-setup`, `astrogf-solve`, `astrogf-stepfit`; `astrogf.apply`, `astrogf.compare_dr17` and
`astrogf.plot` only as `python -m`). Commands work from any directory: the fit's files live in `AGF_ROOT`.

Not installed by pip: synspec (the synple-derived python package and the synspec54 binary with the ExoMol
partition-function fix; set `AGF_SYNSPEC`), the MARCS atmospheres (`AGF_MARCS`), the line lists and the atlases
(see [DATA.md](DATA.md)).

## Setup
Paths come from environment variables; the defaults are in parentheses:

| variable | what | default |
|---|---|---|
| `AGF_ROOT` | working directory for `setup/`, `obs/`, `runs/`, `state/`, `diag/` | the current directory |
| `AGF_SYNSPEC` | synspec install with `bin/` and `python/` | `~/projects/synspec` |
| `AGF_MARCS` | MARCS atmospheres | `~/atmos/MARCS_v3_2016` |
| `AGF_ARCMOL` | Arcturus molecular list (also used for Aldebaran) | `~/turbo/arcturus/gfMOLarc.20.11` |
| `AGF_STARS` | stars of the run, comma separated | `sun,arcturus,aldebaran,epseri` |
| `AGF_DR17` | DR17 atomic list, for the comparison script only | `~/dr17_linelists/dr17atoms.11` |

The `.sbatch` files carry site-specific account, partition and conda lines; set `AGF_CONDA_ENV` to the
conda environment to activate (astrogf must be installed there). Submit them from the directory the
logs should go to (`logs/`, create it first).

## The idea in one paragraph
For each ~20 Å chunk, synthesise the Sun (disk-centre intensity) and Arcturus (flux) with the current list. Then
synthesise again with lines perturbed (+0.2 dex in log gf, or in log γ6 for strong lines). The difference is
each parameter's **response** (a column of the Jacobian). Lines whose influence intervals don't overlap are
perturbed in the **same** run, so a chunk needs about as many runs as the deepest overlap, not one per line.
A linearised least-squares fit against both atlases then solves **all** parameters of the chunk at once:
- gf and damping of each line;
- per star, a velocity and a linear continuum;
- globally, Arcturus's per-element abundances.

The fit includes Gaussian priors and hard bounds. Re-synthesise with the new values and repeat (Gauss–Newton).
gf and damping separate because gf sets the core and strength, while damping sets the wings. The Sun pins gf
(known abundances), Arcturus's abundances are free per element, and lines invisible in the Sun are calibrated in
Arcturus at those abundances.

## Calibration strategy: the Sun as the anchor, then alternate stars and line list
The line list and the non-solar stars' parameters depend on each other. A gf calibrated against a star with wrong
parameters absorbs that error, and a star's parameters fitted with wrong gf absorb those errors. Taking the stars'
parameters from the literature makes the calibration depend on other analyses (other codes, models, line lists,
solar scales). The calibration is therefore staged so that the Sun is the only fixed input:

| step | what is fitted | what is held fixed | how |
|---|---|---|---|
| **0. Sun only** | gf and damping of every family the Sun constrains | the Sun: Teff, log g, abundances (the solar scale) | the pipeline with `AGF_STARS=sun`, starting from the raw list |
| **1. stars** | for each other star: [M/H] of the model atmosphere, vmicro, C/N/O, per-element abundances, broadening; Teff and log g with priors | the line list | `astrogf.starfit` (re-synthesis with MARCS models) |
| **2. line list** | gf and damping with all stars; per-element abundances (free per star, as in every iteration) | the Sun; the other stars' atmospheres from step 1 | the pipeline with all stars |
| **3. repeat 1–2** | until converged | | |

Notes:
- **What the Sun can and cannot fix (step 0).** With the solar abundances fixed, a line's gf is fully determined in
  the Sun (gf and abundance are degenerate only in a single star with free abundances). Damping is constrained only
  by the wings of strong solar lines; for weak lines it has no effect, so it is left at its start value. Blends
  constrain only the summed strength of their components, and lines too weak in the Sun are not constrained at
  all; they stay at their raw values (priors), to be fixed by the giants in step 2, where other temperatures change
  relative line strengths. The rescue list for step 0 keeps only lines rescued because of the Sun.
- **Teff and log g** of the benchmark stars come from interferometric diameters + bolometric flux and from
  mass and radius, which are more fundamental than anything an H-band spectrum gives: they enter step 1 as
  Gaussian priors (about ±50–80 K, ±0.1–0.2 dex), not as free parameters. Spectroscopic Teff in the infrared is
  weakly constrained and degenerate with excitation-dependent gf errors.
- **[M/H], vmicro, C, N, O and the abundances** are model-dependent spectroscopic quantities, so they are fitted
  with this code, line list and atmospheres rather than taken from the literature. [M/H] sets the model
  atmosphere, so it must be consistent with the fitted abundances.
- **Iteration.** Per-element abundances stay in every line-list solve (they are cheap there). The outer loop
  updates only the atmosphere-level parameters, which need re-synthesis, every few line-list iterations, with
  damped steps (about half the indicated change). Convergence: every star's parameters change by less than
  ~0.02 dex ([M/H], CNO) and 0.05 km/s (vmicro) between outer iterations and the gf no longer drift. Starting
  a star from two different points (literature and grid minimum) and reaching the same answer checks that the
  result is set by the data.
- **Solar abundance scale**: Grevesse, Asplund & Sauval (2007), from synspec's `atomic.solar()` (the scale of the
  MARCS 2008 grid). Because the solar abundances are fixed and gf are calibrated against them, an error in a solar
  abundance moves that element's gf, and other stars' [X/H] are effectively differential to the Sun. The
  calibrated gf are tied to this scale: with another solar scale, shift each element's gf by the difference in its
  solar abundance.
- **Limits.** A self-consistent fit makes 1D LTE and MARCS systematics consistent; it does not remove them. If
  the models cannot reproduce a star (e.g. Aldebaran), the iteration converges to a compromise, and the residual
  appears in the star's abundance pattern.

Status: step 0 (pilot chunks 264:450) is the run `fit6s/`. `astrogf.starfit` is still a grid search with the
relative abundances fixed; it becomes the step-1 fitter (priors on Teff and log g, free abundances) next.

## Files
| module | what |
|---|---|
| `astrogf.config` | all settings: paths, chunking, thresholds, priors, bounds, stars (models, abundances, broadening, weights) |
| `astrogf.lines` | synspec binary list I/O (108-byte records; `.00` stats), families (HFS/isotope groups), offsets |
| `astrogf.obs` | **local**: atlases → `obs/{sun,arcturus}.npz` (air wavelengths in the synthesis frame, telluric masks) |
| `astrogf.fts_reduce` | **local**: Kitt Peak FTS archive (SpArc) spectra of one star → `obs/STAR.npz` (apodization, telluric mask, rest frame, weighted co-add, per-pixel σ) |
| `astrogf.setup` | candidate families (strength proxy + atlas coverage), chunk edges placed in gaps, initial state `state/iter00.npz` |
| `astrogf.synth` | one synspec run (flux, or μ=1 intensity via an extra `fort.55` record → `fort.10`/`fort.18`) |
| `astrogf.run` | cluster worker: base corners plus coloured finite-difference runs, for each chunk and star → `runs/iterNN/` |
| `astrogf.solve` | Gauss–Newton step: per-chunk normal equations, pruning, Schur complement for the abundances, bounds → `state/iter{N+1}.npz`, `diag/` |
| `astrogf.apply` | writes the calibrated full list (`.11` + `.00` + change table); `--average N`, `--dmp-species` |
| `astrogf.compare_dr17` | per-species comparison of the fitted offsets with APOGEE DR17's adjustments |
| `astrogf.plot` | plots a chunk dump (`astrogf.solve --chunks I:J --dump --dry`) |
| `astrogf.qa` | QA report: `python -m astrogf.qa ITER --ref 0` → `diag/qa_iterNN/index.html`, one plot per chunk (all stars), the chunk table, and per-line starting / changed gf and γ6 (also `lines.csv`) |
| `astrogf.slider` | interactive what-if page: `python -m astrogf.slider ITER [--chunks I:J] [--inline]` → `diag/slider_iterNN/`. Sliders for each fitted line's gf / damping and each star's free abundances redraw all stars' models from the fit's own Jacobian (linear, or curve of growth where opacity scales as 10^Δ); "Copy changes" gives JSON for `astrogf.try`. Without `--inline` it loads `data/cNNNN.json` (serve the directory); with it, one self-contained file (~60 kB per chunk) |
| `astrogf.try` | exact check of slider changes: `python -m astrogf.try changes.json` re-synthesizes the affected chunks with synspec (scratch dir, nothing in runs/ or state/ is touched) → `diag/try/try_cNNNN.png` with fit, exact and slider models, and the rms of each |
| `astrogf.labgf` | lab gf priors → `setup/prior_override.txt`: `python -I -m astrogf.labgf labgf/nist --apogee labgf/apogee/linelist.20200921.nlte.txt [--free diag/iterNN_params.txt]`. Matches NIST ASD lines (graded) and the APOGEE DR17 master list's lab gf (Ruffoni, Pickering, Lawler, Wood, ...; they supersede NIST) to the families member by member (species, wavelength, both levels; HFS components counted once). Each lab family gets a prior centred on the lab gf with σ = the lab error and bounds ±2σ, and starts there. `--free`: a fit without lab priors; lab gf it rejects at > 3σ (data pinning the gf, grades better than A exempt) are dropped and listed in `*_review.txt` |
| `astrogf.stepfit` | step 1: one star's [M/H], vmicro, broadening and [X/M] (Teff / log g fixed or with priors) against a fixed line list; trilinear MARCS interpolation, per-chunk velocity and continuum → `stars/STAR.json` |
| `astrogf.starfit` | a star's atmosphere with the line list fixed: `python -m astrogf.starfit STAR ITER NCPU --teff=... --logg=... --mh=... --vmicro=... --dc=... --dn=... --do=...` synthesizes every grid point (MARCS model at Teff / log g / [M/H], all abundances scaled by [M/H], C/N/O offsets on the star's configured values), fits velocity and continuum, and prints χ² (all pixels, and pixels the reference model fits within 0.10) and a quadratic-surface minimum → `diag/starfit_STAR.npz` (also χ² per chunk). Scratch only |
| `agf_iter.sbatch` | one iteration (run + solve) on one node |
| `agf_chain.sbatch` | several iterations in one job: `sbatch agf_chain.sbatch - "8:jac 9:base 10:jac"` |

## Pipeline
```
# prepare observations (wherever the atlases are; copy obs/ to the cluster)
python -m astrogf.download all --dest data     # atlases, SpArc spectra, NIST/APOGEE lab gf (see DATA.md)
python -I -m astrogf.obs arcturus ARCTURUS_DIR
python -I -m astrogf.obs sun NSO_NIRATL_DIR NSO_PHOTATL_DIR
python -I -m astrogf.fts_reduce aldebaran "alf Tau" arcturus SPARC_FITS_DIR    # needs obs/sun.npz (telluric model)
python -I -m astrogf.fts_reduce epseri "eps Eri" sun SPARC_FITS_DIR

# cluster
python -m astrogf.setup                         # -> setup/, state/iter00.npz
sbatch agf_iter.sbatch 0                    # full Jacobian; prunes insensitive/degenerate params -> iter01
python -m astrogf.solve 0 --broadening sun      # optional: chi2 vs FWHM, then set STARS[...]["fwhm"]
sbatch agf_iter.sbatch 1                    # full Jacobian again (after pruning)
sbatch agf_iter.sbatch 2 --base-only        # cheap: base spectra only, reuse the iteration-1 Jacobian
sbatch agf_iter.sbatch 3                    # refresh the Jacobian ...
python -m astrogf.solve N --broadening STAR --dry       # weak-line FWHM scan after convergence (any star)
python -m astrogf.apply N lists/gfATOastro.19.11 --average 4 --dmp-species   # when steps are small
```
Test on a few chunks with `--chunks I0:I1` (passed through to both run and solve).

The staged calibration (see "Calibration strategy") with separate `AGF_ROOT` per step:
```
# step 0: Sun only, raw list
export AGF_ROOT=$PWD/fit6s AGF_STARS=sun
python -m astrogf.setup --rescue fit6s/setup/rescue_sun.txt     # rescue lines with "sun" in their stars column
sbatch --export=ALL agf_chain.sbatch - "0:jac 1:jac 2:base 3:jac 4:base 5:jac 6:base"
# step 1: each other star against the step-0 list (N = last iteration of fit6s): [M/H], vmicro, broadening, [X/M]
# (C, N, O included) with Teff and log g held at the literature values (--fix: a prior alone does not hold log g,
# the giants' H-band spectra pull it 0.2-1 dex low)
python -m astrogf.stepfit arcturus N 64 --chunks 264:450 --every 2 --fix teff,logg --out fit6s/stars/arcturus.json
# step 2: all stars, warm start from step 0, star parameters from step 1 (AGF_STARFIT: a directory of STAR.json;
# the model structure is taken at the MARCS [M/H] node nearest the fitted [M/H], the abundances exactly)
export AGF_ROOT=$PWD/fit7 AGF_STARS=sun,arcturus,aldebaran,epseri AGF_STARFIT=$PWD/fit7/starfit
python -m astrogf.setup --rescue fit7/setup/rescue_final.txt --init-state fit6s/state/iterN.npz --init-families fit6s/setup/families.npz
```

## Approximations to know about
- **Approximate Jacobian, exact residual.**
  - Responses come from one model corner (`jac_corner`), while the base spectrum is the 4-corner interpolation.
  - Responses from earlier iterations are reused with `--base-only`.
  - Both only affect the convergence rate, not where it converges. The exception is where the Jacobian is badly off.
- **Abundances**: the Sun's are fixed (they set the gf scale); every other star with `fit_abund` has free
  per-element abundances (C, N, O fixed in the line-list solve: they are set by the molecules, and fitted in step 1 with `astrogf.starfit`). The abundance derivative is the sum of the gf responses of that element's active families. This
  neglects electron-donor and continuum effects and the element's weak, unparameterised lines.
- **Molecules and H lines** are never adjusted. They are part of the base spectrum.
- **Families** (same species and levels within 0.5 cm⁻¹, within 2 Å) move together.
- **Proxy thresholds** in `astrogf.config` are rough. `diag/iter00_proxy.txt` shows the fraction of
  parameters kept per proxy bin: if the lowest bins still keep a large fraction, lower `PROXY_MIN` and rerun setup.
- **Weights**: per pixel, `1/(sigma² + floor²)` times the pixel spacing over 0.01 Å, so dense FTS sampling isn't
  over-weighted. `sigma` 0 in `STARS` means the per-pixel σ of the obs file (the co-added archive spectra). The
  floors (0.5% Sun, 0.8–1% the others) stand for model error and keep any one star from dominating.
- **Archive spectra** (Aldebaran, ε Eri) are masked, not corrected, for tellurics, and degraded to a common
  6 km/s instrumental FWHM; their `fwhm` in `STARS` adds macroturbulence and should be set by the broadening scan.
- **Prior overrides**: `setup/prior_override.txt` takes lines of `wave(A) code sigma lo hi [centre]` (written by
  `astrogf.labgf`). A centre moves the prior (and the start) to the lab gf. Without it, each gf has a 0.5 dex soft prior
  inside `GF_BOUNDS`. Damping of a lab line is never frozen for a gf at its (lab) bound, and lab priors count in the
  gf/damping correlation test, so a strong lab line's width is taken up by damping.

## Outputs to look at
- `diag/iterNN_chunks.txt`: χ²/pixel and velocity per chunk and star.
- `diag/iterNN_params.txt`: every parameter's value, step and data-only σ.
- The fitted abundances of each star are printed in the job log.
- `diag/qa_iterNN/index.html` (`astrogf.qa`): browse every chunk's fit, with the line table.
- `diag/slider_iterNN/index.html` (`astrogf.slider`): move single lines and see all stars respond. The linear model is good to
  ~0.2% of the continuum for ±0.3 dex on a moderate line, the curve-of-growth form better for decreases; a line that the fit
  computed no derivative for in some star (too weak or not covered there) shows no effect in that star's panel (flagged).
