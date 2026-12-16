# astrogf: astrophysical log gf and vdW damping from FTS spectra of the Sun, Arcturus and other benchmark stars (Jacobian least squares)

Calibrates the log gf and van der Waals damping of a synspec atomic line list against high-resolution spectra of
benchmark stars: FTS atlases of the Sun (disk centre) and Arcturus, co-added Kitt Peak FTS archive spectra of
Aldebaran, ε Eri and Dubhe, and the CRIRES-POP spectrum of 10 Leo. Every star is an entry of `STARS` in
`astrogf.config`; `AGF_STARS` (e.g. `sun,arcturus`) selects the stars of a run (default:
`sun,arcturus,aldebaran,epseri`). The current configuration (`WMIN`, `WMAX` in `astrogf.config`) and prepared
spectra cover 9000–18000 Å. Synthesis runs on a SLURM cluster. External inputs (atlases, atmospheres, synspec) are
described in [DATA.md](DATA.md).

It was written for JWST/NIRSpec G140H spectra of M31 giants, but any synspec list, wavelength range and set of
well-observed stars can be calibrated the same way.

## Documentation
The full documentation (installation, method, pipeline, configuration, file formats and the API reference from
the docstrings) is a Sphinx tree in [`docs/`](docs/). Build it with
```
pip install -e ".[docs]"
cd docs && make html          # -> docs/_build/html/index.html
```
Every module's docstring also describes its command line (`python -m astrogf.STEP -h` lists the options).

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
module run as a script, `python -m astrogf.STEP ...`, and also a console script `astrogf-STEP`
(e.g. `astrogf-setup`, `astrogf-solve`, `astrogf-stepfit`, `astrogf-apply`). Commands work from any directory:
the fit's files live in `AGF_ROOT`.

Not installed by pip: synspec (the synple-derived python package and the synspec54 binary with the ExoMol
partition-function fix; set `AGF_SYNSPEC`), the MARCS atmospheres (`AGF_MARCS`), the line lists and the atlases
(see [DATA.md](DATA.md)).

## Configuration
All settings are in `astrogf/config.py`. Site paths come from environment variables, read when `astrogf.config`
is first imported (defaults in the last column):

| variable | what | default |
|---|---|---|
| `AGF_ROOT` | working directory of a fit: `setup/`, `obs/`, `runs/`, `state/`, `work/`, `diag/`, `stars/` | the current directory |
| `AGF_SYNSPEC` | synspec install with `bin/` (synspec54) and `python/` (with `synspec/linelists/`) | `~/projects/synspec` |
| `AGF_MARCS` | MARCS 2016 atmospheres (`mod_z*/`) | `~/atmos/MARCS_v3_2016` |
| `AGF_ATOMLIST` | starting atomic list; fitted offsets are relative to it | `$AGF_SYNSPEC/python/synspec/linelists/gfATO.19.11` |
| `AGF_STARS` | stars of the run, comma separated | `sun,arcturus,aldebaran,epseri` |
| `AGF_STARFIT` | directory of `STAR.json` from `astrogf.stepfit`: atmospheres and abundances of step 1 | unset |
| `AGF_ABU_FIXED` | extra atomic numbers whose abundance is never freed in the line-list solve (e.g. `23,58,60`) | unset |
| `AGF_FEATMASK` | file of rest-frame windows excluded from the fit: `wave_A half_width_A [star] [# comment]` | unset |
| `AGF_SUN_ABU` | solar C/N/O override (`6:8.56,7:7.98`, or `gas07`) | C 8.40, N 8.04, O 8.92 (`SUN_ABU_DEFAULT`) |
| `AGF_ARCMOL` | molecular list of the giants (Arcturus-calibrated CN/CO/OH) | `~/turbo/arcturus/gfMOLarc.20.11` |
| `AGF_SUNMOL` | molecular list of the Sun and ε Eri | `$AGF_SYNSPEC/python/synspec/linelists/gfMOLsun.20.11` |
| `AGF_DR17` | DR17 atomic list, for `astrogf.compare_dr17` and `astrogf.dr17_extra` only | `~/dr17_linelists/dr17atoms.11` |
| `AGF_CONDA_ENV` | conda environment the `.sbatch` scripts activate (astrogf must be installed there) | unset |
| `AGF_CHUNKS` | chunk range `I0:I1` for `agf_chain.sbatch` | all chunks |

The `.sbatch` files carry site-specific account, partition and conda lines. Submit them from the directory the
logs should go to (`logs/`, create it first).

### Adding a star
1. Prepare `AGF_ROOT/obs/NAME.npz` with `wave` (air Å, the star's rest frame), `flux` (roughly normalized), `ok`
   (usable pixels), `tell` (telluric transmission) and, if known, `sigma` (per-pixel noise). Kitt Peak FTS archive
   spectra: `astrogf.fts_reduce`; a published reduced spectrum: see `scripts/tenleo_build.py`.
2. Add an entry to `STARS` in `astrogf/config.py`, copied from the most similar star: `corners` (MARCS Teff /
   log g cell via `_bilin`), `jac_corner` (largest weight), `mh`, `am`, `vmicro`, `mu1=False`, `molists`, `fwhm`
   (instrumental + macroturbulence guess), `vsys=0.0` if in the rest frame, `sigma` / `floor` (the floor sets how
   much the star counts), `fit_abund=True`, `proxy_t` and the thresholds.
3. Fit its parameters against the current list with `astrogf.stepfit` and add it to `AGF_STARS` (with
   `AGF_STARFIT`) for the next line-list round, or keep it out as a held-out check.

The documentation's configuration page lists every key of a star and every tunable.

## The idea in one paragraph
For each ~20 Å chunk, synthesise the Sun (disk-centre intensity) and the other stars (flux) with the current list.
Then synthesise again with lines perturbed (+0.2 dex in log gf, or in log γ6 for strong lines). The difference is
each parameter's **response** (a column of the Jacobian). Lines whose influence intervals don't overlap are
perturbed in the **same** run, so a chunk needs about as many runs as the deepest overlap, not one per line.
A linearised least-squares fit against all stars then solves **all** parameters of the chunk at once:
- gf and damping of each line;
- per star, a velocity and a linear continuum;
- globally, every non-solar star's per-element abundances.

The fit includes Gaussian priors and hard bounds. Re-synthesise with the new values and repeat (Gauss–Newton).
gf and damping separate because gf sets the core and strength, while damping sets the wings. The Sun pins gf
(known abundances), the other stars' abundances are free per element, and lines invisible in the Sun are
calibrated in the giants at those abundances.

## Calibration strategy: the Sun as the anchor, then alternate stars and line list
The line list and the non-solar stars' parameters depend on each other. A gf calibrated against a star with wrong
parameters absorbs that error, and a star's parameters fitted with wrong gf absorb those errors. Taking the stars'
parameters from the literature makes the calibration depend on other analyses (other codes, models, line lists,
solar scales). The calibration is therefore staged so that the Sun is the only fixed input:

| step | what is fitted | what is held fixed | how |
|---|---|---|---|
| **0. Sun only** | gf and damping of every family the Sun constrains | the Sun: Teff, log g, abundances (the solar scale) | the pipeline with `AGF_STARS=sun`, starting from the raw list |
| **1. stars** | for each other star: [M/H] of the model atmosphere, vmicro, C/N/O, per-element abundances, broadening; Teff and log g fixed or with priors | the line list | `astrogf.stepfit` (re-synthesis with MARCS models) |
| **2. line list** | gf and damping with all stars; per-element abundances (free per star, as in every iteration) | the Sun; the other stars' atmospheres from step 1 | the pipeline with all stars (`AGF_STARFIT`) |
| **3. repeat 1–2** | until converged | | |

Notes:
- **What the Sun can and cannot fix (step 0).** With the solar abundances fixed, a line's gf is fully determined in
  the Sun (gf and abundance are degenerate only in a single star with free abundances). Damping is constrained only
  by the wings of strong solar lines; for weak lines it has no effect, so it is left at its start value. Blends
  constrain only the summed strength of their components, and lines too weak in the Sun are not constrained at
  all; they stay at their raw values (priors), to be fixed by the giants in step 2, where other temperatures change
  relative line strengths. The rescue list for step 0 keeps only lines rescued because of the Sun.
- **Teff and log g** of the benchmark stars come from interferometric diameters + bolometric flux and from
  mass and radius, which are more fundamental than anything an H-band spectrum gives. In step 1 they are held
  fixed (`--fix teff,logg`) or enter as Gaussian priors (about ±50–80 K, ±0.1–0.2 dex). A prior alone does not
  hold log g: the giants' H-band spectra pull it 0.2–1 dex low. Spectroscopic Teff in the infrared is weakly
  constrained and degenerate with excitation-dependent gf errors.
- **[M/H], vmicro, C, N, O and the abundances** are model-dependent spectroscopic quantities, so they are fitted
  with this code, line list and atmospheres rather than taken from the literature. [M/H] sets the model
  atmosphere, so it must be consistent with the fitted abundances.
- **Iteration.** Per-element abundances stay in every line-list solve (they are cheap there). The outer loop
  updates only the atmosphere-level parameters, which need re-synthesis, every few line-list iterations.
  Convergence: every star's parameters change by less than ~0.02 dex ([M/H], CNO) and 0.05 km/s (vmicro) between
  outer iterations and the gf no longer drift. Starting a star from two different points (literature and grid
  minimum) and reaching the same answer checks that the result is set by the data.
- **Solar abundance scale**: Grevesse, Asplund & Sauval (2007), from synspec's `atomic.solar()` (the scale of the
  MARCS 2008 grid), with C, N and O on a "1D-molecular" scale fitted to the solar CN/CO/OH pixels (C 8.40, N 8.04,
  O 8.92; `AGF_SUN_ABU=gas07` restores GAS07). Because the solar abundances are fixed and gf are calibrated against
  them, an error in a solar abundance moves that element's gf, and other stars' [X/H] are effectively differential
  to the Sun. The calibrated gf are tied to this scale: with another solar scale, shift each element's gf by the
  difference in its solar abundance.
- **Limits.** A self-consistent fit makes 1D LTE and MARCS systematics consistent; it does not remove them. If
  the models cannot reproduce a star (e.g. Aldebaran), the iteration converges to a compromise, and the residual
  appears in the star's abundance pattern.

`astrogf.stepfit` is the step-1 fitter (Gauss–Newton with priors). `astrogf.starfit` is the older grid search
with the relative abundances fixed, kept as a χ²-surface check.

## Files
| module | what |
|---|---|
| `astrogf.config` | all settings: paths, chunking, thresholds, priors, bounds, stars (models, abundances, broadening, weights) |
| `astrogf.lines` | synspec binary list I/O (108-byte records; `.00` stats), families (HFS/isotope groups), offsets |
| `astrogf.synth` | one synspec run (flux, or μ=1 intensity via an extra `fort.55` record → `fort.10`/`fort.18`) |
| `astrogf.download` | fetches the atlases, SpArc archive spectra and NIST / APOGEE lab gf tables (see DATA.md) |
| `astrogf.obs` | **local**: atlases → `obs/{sun,arcturus}.npz` (air wavelengths in the synthesis frame, telluric masks) |
| `astrogf.fts_reduce` | **local**: Kitt Peak FTS archive (SpArc) spectra of one star → `obs/STAR.npz` (apodization, telluric correction, rest frame, weighted co-add, per-pixel σ) |
| `astrogf.export` | `obs/STAR.npz` → `spectra/astrogf_STAR.fits.gz` for distribution |
| `astrogf.labgf` | lab gf priors → `setup/prior_override.txt`: `python -I -m astrogf.labgf labgf/nist --apogee labgf/apogee/linelist.20200921.nlte.txt [--free diag/iterNN_params.txt]`. Matches NIST ASD lines (graded) and the APOGEE DR17 master list's lab gf (Ruffoni, Pickering, Lawler, Wood, ...; they supersede NIST) to the families member by member (species, wavelength, both levels; HFS components counted once). Each lab family gets a prior centred on the lab gf with σ = the lab error and bounds ±2σ, and starts there. `--free`: a fit without lab priors; lab gf it rejects at > 3σ (data pinning the gf, grades better than A exempt) are dropped and listed in `*_review.txt` |
| `astrogf.setup` | candidate families (strength proxy + atlas coverage), chunk edges placed in gaps, initial state `state/iter00.npz` |
| `astrogf.run` | cluster worker: base corners plus coloured finite-difference runs, for each chunk and star → `runs/iterNN/` |
| `astrogf.solve` | Gauss–Newton step: per-chunk normal equations, pruning, Schur complement for the abundances, bounds → `state/iter{N+1}.npz`, `diag/` |
| `astrogf.stepfit` | step 1: one star's [M/H], vmicro, broadening and [X/M] (Teff / log g fixed or with priors) against a fixed line list; trilinear MARCS interpolation, per-chunk velocity and continuum → `stars/STAR.json` |
| `astrogf.starfit` | grid search of a star's atmosphere with the line list fixed (χ² per grid point and a quadratic-surface minimum) → `diag/starfit_STAR.npz`. Scratch only |
| `astrogf.apply` | writes the calibrated full list (`.11` + `.00` + change table); `--average N`, `--dmp-species` |
| `astrogf.qa` | QA report: `python -m astrogf.qa ITER --ref 0` → `diag/qa_iterNN/index.html`, one plot per chunk (all stars), the chunk table, and per-line starting / changed gf and γ6 (also `lines.csv`) |
| `astrogf.plot` | plots a chunk dump (`astrogf.solve --chunks I:J --dump --dry`) |
| `astrogf.slider` | interactive what-if page: `python -m astrogf.slider ITER [--chunks I:J] [--inline]` → `diag/slider_iterNN/`. Sliders for each fitted line's gf / damping and each star's free abundances redraw all stars' models from the fit's own Jacobian (linear, or curve of growth where opacity scales as 10^Δ); "Copy changes" gives JSON for `astrogf.try`. Without `--inline` it loads `data/cNNNN.json` (serve the directory); with it, one self-contained file (~60 kB per chunk) |
| `astrogf.try` | exact check of slider changes: `python -m astrogf.try changes.json` re-synthesizes the affected chunks with synspec (scratch dir, nothing in runs/ or state/ is touched) → `diag/try/try_cNNNN.png` with fit, exact and slider models, and the rms of each |
| `astrogf.listcmp` | compares whole lists (e.g. start / calibrated / DR17) on all stars: `run` (synthesis), `chi2`, `plot` |
| `astrogf.rescue` | absorption the model cannot explain and the far-too-weak list lines that could explain it → `astrogf.setup --rescue` |
| `astrogf.missing` | catalogue of missing / poor / weak / spurious features of a list's model |
| `astrogf.carrier` | carrier test for unidentified features (species × lower-level energy, one gf in every star); `--line`: wavelength check of known lines |
| `astrogf.addlines` | adds lines of another list (e.g. DR17) that the starting list lacks → a merged list for `AGF_ATOMLIST` |
| `astrogf.dr17_extra` | DR17 lines with no counterpart in the starting list that are strong enough to matter |
| `astrogf.compare_dr17` | per-species comparison of the fitted offsets with APOGEE DR17's adjustments |
| `astrogf.linewidth` | each star's broadening from Gaussian fits to isolated lines |
| `astrogf.atlasvel` | per-block, per-season velocity corrections of the Arcturus atlas (used by `astrogf.obs`) |
| `agf_iter.sbatch` | one iteration (run + solve) on one node |
| `agf_chain.sbatch` | several iterations in one job: `sbatch agf_chain.sbatch - "8:jac 9:base 10:jac"` |
| `scripts/` | helpers: `merge_lists.py` (join a Y/J and an H list), `tenleo_build.py` (10 Leo obs file), `paper_figs.py` (paper figures) |

## Pipeline
```
# prepare observations (wherever the atlases are; copy obs/ to the cluster)
python -m astrogf.download all --dest data     # atlases, SpArc spectra, NIST/APOGEE lab gf (see DATA.md)
python -I -m astrogf.obs arcturus data/arcturus
python -I -m astrogf.obs sun data/nso_niratl data/nso_photatl
python -I -m astrogf.fts_reduce aldebaran "alf Tau" arcturus data/sparc/fits    # needs obs/sun.npz (telluric model)
python -I -m astrogf.fts_reduce epseri "eps Eri" sun data/sparc/fits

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
python -m astrogf.stepfit arcturus N 64 --chunks 264:450 --every 2 --fix teff,logg --out fit7/starfit/arcturus.json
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
  per-element abundances (C, N, O fixed in the line-list solve: they are set by the molecules, and fitted in step 1
  with `astrogf.stepfit`; `AGF_ABU_FIXED` fixes more). The abundance derivative is the sum of the gf responses of
  that element's active families. This neglects electron-donor and continuum effects and the element's weak,
  unparameterised lines.
- **Molecules and H lines** are never adjusted. They are part of the base spectrum.
- **Families** (same species and levels within 0.5 cm⁻¹, within 2 Å) move together.
- **Proxy thresholds** in `astrogf.config` are rough. `diag/iter00_proxy.txt` shows the fraction of
  parameters kept per proxy bin: if the lowest bins still keep a large fraction, lower `proxy_min` and rerun setup.
- **Weights**: per pixel, `1/(sigma² + floor²)` times the pixel spacing over 0.01 Å, so dense FTS sampling isn't
  over-weighted. `sigma` 0 in `STARS` means the per-pixel σ of the obs file (the co-added archive spectra). The
  floors (0.5% Sun, 0.8–2% the others) stand for model error and keep any one star from dominating.
- **Archive spectra** (Aldebaran, ε Eri, Dubhe) are corrected for tellurics with the Kitt Peak transmission of the
  solar atlas and masked where the correction is large, and degraded to a common instrumental FWHM; their `fwhm`
  in `STARS` adds macroturbulence and is fitted by `astrogf.stepfit` or set by the broadening scan.
- **Prior overrides**: `setup/prior_override.txt` takes lines of `wave(A) code sigma lo hi [centre]` (written by
  `astrogf.labgf`). A centre moves the prior (and the start) to the lab gf. Without it, each gf has a 0.5 dex soft prior
  inside `GF_BOUNDS`. Damping of a lab line is never frozen for a gf at its (lab) bound, and lab priors count in the
  gf/damping correlation test, so a strong lab line's width is taken up by damping.
- **Unidentified features**: windows listed in `AGF_FEATMASK` are excluded from the fit, so absorption with no
  carrier in the list cannot pull the gf / damping of neighbouring lines.

## Outputs to look at
- `diag/iterNN_chunks.txt`: χ²/pixel and velocity per chunk and star.
- `diag/iterNN_params.txt`: every parameter's value, step and data-only σ.
- The fitted abundances of each star are printed in the job log.
- `diag/qa_iterNN/index.html` (`astrogf.qa`): browse every chunk's fit, with the line table.
- `diag/slider_iterNN/index.html` (`astrogf.slider`): move single lines and see all stars respond. The linear model is good to
  ~0.2% of the continuum for ±0.3 dex on a moderate line, the curve-of-growth form better for decreases; a line that the fit
  computed no derivative for in some star (too weak or not covered there) shows no effect in that star's panel (flagged).
