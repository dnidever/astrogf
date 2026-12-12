# astrogf: astrophysical log gf and vdW damping from FTS spectra of the Sun, Arcturus and other benchmark stars (Jacobian least squares)

Calibrates the log gf and van der Waals damping of a synspec atomic line list against FTS atlases of the Sun
(disk centre) and Arcturus, plus co-added Kitt Peak FTS archive spectra of Aldebaran and ε Eri (mostly the H band).
Every star is an entry of `STARS` in `agf_config.py`; `AGF_STARS` (e.g. `sun,arcturus`) selects the stars of a run
(default: all four). The first goal is an astrophysically adjusted list from 9000 Å to 2 µm. The current
configuration (`WMIN`, `WMAX` in `agf_config.py`) and prepared spectra cover 9000–18000 Å. Synthesis runs on a SLURM
cluster. External inputs (atlases, atmospheres, synspec) are described in [DATA.md](DATA.md).

## Setup
Paths come from environment variables; the defaults are in parentheses:

| variable | what | default |
|---|---|---|
| `AGF_ROOT` | working directory for `setup/`, `obs/`, `runs/`, `state/`, `diag/` | this directory |
| `AGF_SYNSPEC` | synspec install with `bin/` and `python/` | `~/projects/synspec` |
| `AGF_MARCS` | MARCS atmospheres | `~/atmos/MARCS_v3_2016` |
| `AGF_ARCMOL` | Arcturus molecular list (also used for Aldebaran) | `~/turbo/arcturus/gfMOLarc.20.11` |
| `AGF_STARS` | stars of the run, comma separated | `sun,arcturus,aldebaran,epseri` |
| `AGF_DR17` | DR17 atomic list, for the comparison script only | `~/dr17_linelists/dr17atoms.11` |

The `.sbatch` files carry site-specific account, partition and conda lines; set `AGF_CONDA_ENV` to the
conda environment to activate. Submit them from the repository
directory: logs go to `logs/`, so create it first.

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

## Files
| file | what |
|---|---|
| `agf_config.py` | all settings: paths, chunking, thresholds, priors, bounds, stars (models, abundances, broadening, weights) |
| `agf_lines.py` | synspec binary list I/O (108-byte records; `.00` stats), families (HFS/isotope groups), offsets |
| `agf_obs.py` | **local**: atlases → `obs/{sun,arcturus}.npz` (air wavelengths in the synthesis frame, telluric masks) |
| `agf_fts_reduce.py` | **local**: Kitt Peak FTS archive (SpArc) spectra of one star → `obs/STAR.npz` (apodization, telluric mask, rest frame, weighted co-add, per-pixel σ) |
| `agf_setup.py` | candidate families (strength proxy + atlas coverage), chunk edges placed in gaps, initial state `state/iter00.npz` |
| `agf_synth.py` | one synspec run (flux, or μ=1 intensity via an extra `fort.55` record → `fort.10`/`fort.18`) |
| `agf_run.py` | cluster worker: base corners plus coloured finite-difference runs, for each chunk and star → `runs/iterNN/` |
| `agf_solve.py` | Gauss–Newton step: per-chunk normal equations, pruning, Schur complement for the abundances, bounds → `state/iter{N+1}.npz`, `diag/` |
| `agf_apply.py` | writes the calibrated full list (`.11` + `.00` + change table); `--average N`, `--dmp-species` |
| `agf_compare_dr17.py` | per-species comparison of the fitted offsets with APOGEE DR17's adjustments |
| `agf_plot.py` | plots a chunk dump (`agf_solve.py --chunks I:J --dump --dry`) |
| `agf_qa.py` | QA report: `python agf_qa.py ITER --ref 0` → `diag/qa_iterNN/index.html`, one plot per chunk (all stars), the chunk table, and per-line starting / changed gf and γ6 (also `lines.csv`) |
| `agf_slider.py` | interactive what-if page: `python agf_slider.py ITER [--chunks I:J] [--inline]` → `diag/slider_iterNN/`. Sliders for each fitted line's gf / damping and each star's free abundances redraw all stars' models from the fit's own Jacobian (linear, or curve of growth where opacity scales as 10^Δ); "Copy changes" gives JSON for `agf_try.py`. Without `--inline` it loads `data/cNNNN.json` (serve the directory); with it, one self-contained file (~60 kB per chunk) |
| `agf_try.py` | exact check of slider changes: `python agf_try.py changes.json` re-synthesizes the affected chunks with synspec (scratch dir, nothing in runs/ or state/ is touched) → `diag/try/try_cNNNN.png` with fit, exact and slider models, and the rms of each |
| `agf_iter.sbatch` | one iteration (run + solve) on one node |
| `agf_chain.sbatch` | several iterations in one job: `sbatch agf_chain.sbatch - "8:jac 9:base 10:jac"` |

## Pipeline
```
# prepare observations (wherever the atlases are; copy obs/ to the cluster)
python -I agf_obs.py arcturus ARCTURUS_DIR
python -I agf_obs.py sun NSO_NIRATL_DIR NSO_PHOTATL_DIR
python -I agf_fts_reduce.py aldebaran "alf Tau" arcturus SPARC_FITS_DIR    # needs obs/sun.npz (telluric model)
python -I agf_fts_reduce.py epseri "eps Eri" sun SPARC_FITS_DIR

# cluster
python agf_setup.py                         # -> setup/, state/iter00.npz
sbatch agf_iter.sbatch 0                    # full Jacobian; prunes insensitive/degenerate params -> iter01
python agf_solve.py 0 --broadening sun      # optional: chi2 vs FWHM, then set STARS[...]["fwhm"]
sbatch agf_iter.sbatch 1                    # full Jacobian again (after pruning)
sbatch agf_iter.sbatch 2 --base-only        # cheap: base spectra only, reuse the iteration-1 Jacobian
sbatch agf_iter.sbatch 3                    # refresh the Jacobian ...
python agf_solve.py N --broadening STAR --dry       # weak-line FWHM scan after convergence (any star)
python agf_apply.py N lists/gfATOastro.19.11 --average 4 --dmp-species   # when steps are small
```
Test on a few chunks with `--chunks I0:I1` (passed through to both run and solve).

## Approximations to know about
- **Approximate Jacobian, exact residual.**
  - Responses come from one model corner (`jac_corner`), while the base spectrum is the 4-corner interpolation.
  - Responses from earlier iterations are reused with `--base-only`.
  - Both only affect the convergence rate, not where it converges. The exception is where the Jacobian is badly off.
- **Abundances**: the Sun's are fixed (they set the gf scale); every other star with `fit_abund` has free
  per-element abundances (C, N, O fixed: they are set by the molecules). The abundance derivative is the sum of the gf responses of that element's active families. This
  neglects electron-donor and continuum effects and the element's weak, unparameterised lines.
- **Molecules and H lines** are never adjusted. They are part of the base spectrum.
- **Families** (same species and levels within 0.5 cm⁻¹, within 2 Å) move together.
- **Proxy thresholds** in `agf_config.py` are rough. `diag/iter00_proxy.txt` shows the fraction of
  parameters kept per proxy bin: if the lowest bins still keep a large fraction, lower `PROXY_MIN` and rerun setup.
- **Weights**: per pixel, `1/(sigma² + floor²)` times the pixel spacing over 0.01 Å, so dense FTS sampling isn't
  over-weighted. `sigma` 0 in `STARS` means the per-pixel σ of the obs file (the co-added archive spectra). The
  floors (0.5% Sun, 0.8–1% the others) stand for model error and keep any one star from dominating.
- **Archive spectra** (Aldebaran, ε Eri) are masked, not corrected, for tellurics, and degraded to a common
  6 km/s instrumental FWHM; their `fwhm` in `STARS` adds macroturbulence and should be set by the broadening scan.
- **Prior overrides**: `setup/prior_override.txt` takes lines of `wave(A) code sigma lo hi`, for example 2× the NIST
  grade for lab lines. Without it, each gf has a 0.5 dex soft prior inside [−2, +0.75].

## Outputs to look at
- `diag/iterNN_chunks.txt`: χ²/pixel and velocity per chunk and star.
- `diag/iterNN_params.txt`: every parameter's value, step and data-only σ.
- The fitted abundances of each star are printed in the job log.
- `diag/qa_iterNN/index.html` (`agf_qa.py`): browse every chunk's fit, with the line table.
- `diag/slider_iterNN/index.html` (`agf_slider.py`): move single lines and see all stars respond. The linear model is good to
  ~0.2% of the continuum for ±0.3 dex on a moderate line, the curve-of-growth form better for decreases; a line that the fit
  computed no derivative for in some star (too weak or not covered there) shows no effect in that star's panel (flagged).
