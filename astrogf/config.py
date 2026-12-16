"""Configuration of the calibration: site paths, chunking, thresholds, priors, bounds and the stars.

Everything tunable lives here. Site paths come from environment variables, read at import:

=================  ===========================================================  ================================
variable           meaning                                                      default
=================  ===========================================================  ================================
``AGF_ROOT``       working directory: ``setup/``, ``obs/``, ``runs/``,          the current directory
                   ``state/``, ``work/``, ``diag/``
``AGF_SYNSPEC``    synspec install with ``python/`` (synple-derived package)    ``~/projects/synspec``
                   and ``bin/`` (synspec54)
``AGF_MARCS``      MARCS model atmospheres (``mod_z*/`` subdirectories)         ``~/atmos/MARCS_v3_2016``
``AGF_ATOMLIST``   starting atomic list (offsets are relative to it)            synspec's ``gfATO.19.11``
``AGF_ARCMOL``     molecular list of the giants (Arcturus-calibrated CN/CO/OH)  ``~/turbo/arcturus/gfMOLarc.20.11``
``AGF_SUNMOL``     molecular list of the Sun and eps Eri                        synspec's ``gfMOLsun.20.11``
``AGF_STARS``      stars of the run, comma separated                            ``sun,arcturus,aldebaran,epseri``
``AGF_STARFIT``    directory of ``STAR.json`` from :mod:`astrogf.stepfit`:      unset
                   atmospheres and abundances of step 1
``AGF_ABU_FIXED``  extra atomic numbers whose abundance is never freed in the   unset
                   line-list solve (e.g. ``23,58,60``)
``AGF_FEATMASK``   file of rest-frame windows excluded from the fit             unset
                   (``wave_A half_width_A [star] [# comment]``)
``AGF_SUN_ABU``    solar C/N/O override (``6:8.56,7:7.98``, or ``gas07``)        ``SUN_ABU_DEFAULT``
=================  ===========================================================  ================================

Notes
-----
``STARS`` holds one dict per star; ``ALL_STARS`` keeps every configured star and ``STARS`` only those selected by
``AGF_STARS``. Keys of a star:

- ``corners``: list of (MARCS model file, weight); the base spectrum is the weighted sum (bilinear in Teff and
  log g, see ``_bilin``).
- ``jac_corner``: index of the corner used for the finite-difference runs (usually the largest weight).
- ``mh``, ``am``, ``vmicro``: [M/H], [alpha/M] and microturbulence (km/s) of the synthesis.
- ``mu1``: True for disk-centre intensity (the solar atlases), False for flux.
- ``molists``: molecular line lists.
- ``dw``: synthesis step (negative: uniform in ln lambda, abs(dw) Angstrom at mid-chunk).
- ``fwhm``: Gaussian broadening after synthesis (km/s): instrument, macroturbulence, rotation.
- ``vsys``: prior centre (km/s) of the per-chunk velocity.
- ``sigma``, ``floor``: noise (0: per-pixel sigma of the obs file) and model-error floor of the pixel weight.
- ``fit_abund``, ``xh``, ``cno``: free per-element abundances in the line-list solve; start [X/H] per element;
  absolute log epsilon of C, N, O.
- ``proxy_t``, ``proxy_min``, ``strong_proxy``, ``mask_resid``: (T, log Pe) of the strength proxy, candidate and
  damping thresholds, residual mask level.
- ``feat``: (feature threshold, line match tolerance in Angstrom, depth at ``proxy_min``) for
  :mod:`astrogf.rescue` and :mod:`astrogf.missing`.

To add a star, add an entry to ``STARS`` (copy the most similar one), prepare ``obs/STAR.npz`` and select it with
``AGF_STARS``; see the documentation's configuration page.
"""
import os

# ---------------------------------------------------------------- paths
# Site-specific locations come from environment variables (defaults in parentheses):
#   AGF_ROOT     working directory for setup/, obs/, runs/, state/, diag/   (the current directory)
#   AGF_SYNSPEC  synspec install with python/ (synple-derived package) and bin/ (synspec54)   (~/projects/synspec)
#   AGF_MARCS    MARCS model atmospheres (mod_z*/ subdirectories)   (~/atmos/MARCS_v3_2016)
#   AGF_ATOMLIST starting atomic list   (synspec's gfATO.19.11)
#   AGF_ARCMOL   Arcturus molecular list (CN/CO/OH with the Arcturus calibration)   (~/turbo/arcturus/gfMOLarc.20.11)
#   AGF_SUNMOL   molecular list of the Sun and eps Eri   (SYNPY/synspec/linelists/gfMOLsun.20.11)
HOME = os.path.expanduser("~")
_env = lambda k, d: os.path.expanduser(os.environ.get(k, d))
ROOT = _env("AGF_ROOT", os.getcwd()).rstrip("/") + "/"
_SYN = _env("AGF_SYNSPEC", "~/projects/synspec").rstrip("/")
SYNPY = _SYN + "/python"                                  # synple-derived python package
SYNBIN = _SYN + "/bin"                                    # synspec54 with the ExoMol PF fix (IPFEXO=2 default)
LD = SYNPY + "/synspec/linelists/"
ATOMLIST = _env("AGF_ATOMLIST", LD + "gfATO.19.11")      # starting atomic list (offsets are relative to this);
                                                         # AGF_ATOMLIST e.g. for a list with added lines
SETUPDIR = ROOT + "setup/"                               # families, chunks, initial parameters
OBSDIR = ROOT + "obs/"                                   # prepared observed spectra (astrogf.obs output)
RUNDIR = ROOT + "runs/"                                  # synthesis output per iteration
STATEDIR = ROOT + "state/"                               # parameters per iteration (iterNN.npz)
WORKDIR = ROOT + "work/"                                 # synspec scratch (one temp dir per run)

# ---------------------------------------------------------------- wavelength range and chunks
WMIN, WMAX = 9000.0, 18000.0          # air, A: range of lines that may be calibrated
CHUNK = 20.0                          # nominal chunk width (A); boundaries moved into gaps between parameters
SYNPAD = 9.0                          # synthesis padding each side of a chunk (wings of neighbours)
FITPAD = 0.5                          # fit window = chunk +- FITPAD
SUBLIST_PAD = 250.0                   # lines within this distance of the synthesis range go into the sub-list
                                      # (synspec's cutoff0 for giants is 250 A)

# ---------------------------------------------------------------- line families and candidate selection
FAM_DE = 0.5                          # cm-1: lines with same species and E_low/E_up within this are one family
FAM_DW = 2.0                          # A: (HFS / isotope components move together)
PROXY_MIN = None                               # per star (STARS proxy_min), filled below: candidate threshold on the strength proxy (agf_setup.proxy);
                                               # rough guesses for depth ~0.003 (Sun) / ~0.01 (Arcturus), kept
                                               # generous: iteration 0 prunes insensitive params. Check with the
                                               # pilot (agf_solve prints sensitivity vs proxy).
STRONG_PROXY = None                   # per star (STARS strong_proxy), filled below: families above this in a star that sees them get a damping param
HALF_GF = 0.8                         # A: influence half-width of a gf perturbation beyond the family's extent
HALF_DMP = 3.0                        # A: same for a damping perturbation (wings)
COLOR_GAP = 0.3                       # A: extra gap between influence intervals sharing one synspec run

# ---------------------------------------------------------------- parameters, priors, bounds
DGF = 0.2                             # finite-difference step, dex (gf)
DDMP = 0.2                            # finite-difference step, dex (log gamma6)
GF_RESCUE_HI = 3.5                    # upper gf bound for rescued families (starting gf far too low)
GF_RESCUE_SIG = 1.5                   # their gf prior sigma: the starting (theoretical) gf is known to be wrong
RESCUE_PROTECT = 0.15                 # A around a rescued family whose pixels the residual mask never zeroes
GF_PRIOR_SIG = 0.5                    # soft prior on Delta log gf (no lab grade known); overridden per line
GF_BOUNDS = (-2.0, 2.5)               # upper end well above APOGEE's +0.75: many predicted (theoretical) gfs
                                      # in the starting list are 1-2 dex too low (e.g. Fe I 16075.9, 15967.7)
DMP_PRIOR_SIG = 0.5                   # soft prior on Delta log gamma6 around the starting list (0.2 in the
                                      # first fit held damping ~0.1 dex low vs DR17)
DMP_BOUNDS = (-1.0, 1.0)
PRIOR_OVERRIDE = SETUPDIR + "prior_override.txt"   # optional: wave(A) code sigma lo hi  (e.g. 2x NIST grade)
ABU_PRIOR_SIG = 0.15                  # per-star, per-element abundance prior (dex) around the starting value
ABU_FIXED = [6, 7, 8]                 # C, N, O: set by molecules (Smith+13), never freed
ABU_FIXED += [int(z) for z in os.environ.get("AGF_ABU_FIXED", "").split(",") if z]   # e.g. 23,58,60: set in step 1
ABU_MIN_FAM = 5                       # free a star's abundance (fit_abund stars) only if >= this many active gf families
VEL_PRIOR_SIG = 0.5                   # km/s, per-chunk velocity shift prior around the star's systemic value
# AGF_FEATMASK=FILE: rest-frame windows (wave_A half_width_A [star] [# comment]) excluded from the fit (every star's,
# or only STAR's): confirmed
# absorption features with no identified carrier (astrogf.missing + review), so they cannot pull the gf / damping
# of neighbouring lines
FEATURE_MASK = []
if os.environ.get("AGF_FEATMASK"):
    for _l in open(os.path.expanduser(os.environ["AGF_FEATMASK"])):
        _q = _l.split("#")[0].split()
        if len(_q) >= 2:                  # optional third column: the one star the window applies to
            FEATURE_MASK.append((float(_q[0]), float(_q[1]), _q[2] if len(_q) > 2 else None))
OBS_MINRUN = 6                        # usable-pixel runs shorter than this are dropped (telluric-mask slivers)
VEL_MAX = 2.0                         # km/s, hard limit on a chunk velocity about vsys (in sparse chunks the velocity
                                      # can lock onto the wrong line: +-10 km/s at 17643 / 17900 A in Arcturus)
SENS_MAX_SIG = {"gf": 0.3, "dmp": 0.3}   # prune a parameter if its data-only sigma exceeds this (dex)
RHO_TIE = 0.95                        # |correlation| above which the weaker of two parameters is frozen
LM_DAMP = 1e-3                        # Levenberg-Marquardt damping (fraction of the diagonal)
DEEP_CORE = 0.5                       # pixels where the model (normalized) is below this are not fit
MASK_RESID = None                     # per star (STARS mask_resid), filled below: mask |resid| above this where no parameter acts
MAXSTEP = {"gf": 0.5, "dmp": 0.3, "abu": 0.15}   # per-iteration step limits (dex)

# ---------------------------------------------------------------- stars
# corners: (model file, weight) -- the base spectrum is the weighted sum of corner spectra (bilinear in Teff/logg);
# JAC_CORNER: index of the corner used for the finite-difference runs (the Jacobian is approximate, the residual exact)
_A = _env("AGF_MARCS", "~/atmos/MARCS_v3_2016").rstrip("/") + "/"
def _marcs(t, g, z, a, pp=False):
    geo, mt = ("p", "m0.0") if pp else ("s", "m1.0")
    vt = "t01" if pp else "t02"
    zs = "{:+.2f}".format(z)
    return _A + "mod_z{}/{}{:d}_g{:+3.1f}_{}_{}_x3_z{}_a{:+.2f}_c+0.00_n+0.00_o{:+.2f}_r+0.00_s+0.00.mod".format(
        zs, geo, t, g, mt, vt, zs, a, a)
def _bilin(t, g, t0, t1, g0, g1, z, a, pp):
    wt, wg = (t-t0)/(t1-t0), (g-g0)/(g1-g0)
    return [(_marcs(t0, g0, z, a, pp), (1-wt)*(1-wg)), (_marcs(t1, g0, z, a, pp), wt*(1-wg)),
            (_marcs(t0, g1, z, a, pp), (1-wt)*wg), (_marcs(t1, g1, z, a, pp), wt*wg)]

# Arcturus abundances: start values (log eps). RA11 [X/H] on the Grevesse+2007 scale, C/N/O Smith+2013, as in the
# earlier calibration (arcrun.py). These are only prior centres: abundances of well-sampled elements are fit.
ARC_XH = {11: -0.41, 12: -0.15, 13: -0.18, 14: -0.19, 19: -0.32, 20: -0.41, 21: -0.29, 22: -0.28, 23: -0.32,
          24: -0.57, 25: -0.73, 26: -0.52, 27: -0.43, 28: -0.46, 30: -0.30}
ARC_CNO = {6: 7.96, 7: 7.64, 8: 8.64}
# Aldebaran: Gaia FGK benchmark (Heiter+2015 Teff/logg, Jofre+2014 [Fe/H], vmic); CNO Tsuji 2008 (H/K/L-band CO,
# CN, OH; 12C/13C ~ 10, close to Arcturus's, so Arcturus's molecular list is used).
ALD_CNO = {6: 8.38, 7: 8.05, 8: 8.79}

STARS = {
    "sun": dict(
        corners=_bilin(5777, 4.44, 5750, 6000, 4.0, 4.5, 0.0, 0.0, True),
        jac_corner=2,                 # 5750/4.5 has the largest weight (0.78)
        mh=0.0, am=0.0, vmicro=1.0,   # disk-centre microturbulence: check with weak Fe I widths
        mu1=True,                     # disk-centre specific intensity (NSO atlases are disk centre)
        molists=[_env("AGF_SUNMOL", LD+"gfMOLsun.20.11")],
        dw=-0.01,                     # synthesis step (negative: uniform in ln lambda, |dw| A at mid-chunk)
        fwhm=4.25,                    # km/s Gaussian (macroturbulence + FTS): weak-line scan at iter 7 (all lines at iter 0: 4.5)
        vsys=0.3,                     # km/s prior centre for the chunk velocity (grav. redshift - conv. blueshift)
        sigma=0.002, floor=0.005,     # noise and model-error floor (normalized flux) -> pixel weight
        fit_abund=False, xh={}, cno={},
        proxy_t=(5000.0, 1.0),        # (T, log Pe) of a representative line-forming layer (agf_setup.proxy)
        proxy_min=-14.3, strong_proxy=-12.0, mask_resid=0.03,
        feat=(0.015, 0.06, 0.003)),   # rescue / missing: (feature threshold, line match tolerance A, depth at proxy_min)
    "arcturus": dict(
        corners=_bilin(4286, 1.66, 4250, 4500, 1.5, 2.0, -0.5, 0.25, False),
        jac_corner=0,                 # 4250/1.5 has the largest weight (0.58)
        mh=-0.52, am=0.25, vmicro=1.74,
        mu1=False,
        molists=[_env("AGF_ARCMOL", "~/turbo/arcturus/gfMOLarc.20.11"), LD+"gfTiO.20.11", LD+"H2O-8.20.11"],
        dw=-0.02,
        fwhm=6.0,                     # Gaussian fits to 300 isolated lines (astrogf.linewidth, fit5p2 iter 4): 5.9, 6.1 after
                                      # the method's bias; the weak-line chi2 scan (5.0) is degenerate with line depth
        vsys=0.0,                     # obs already shifted by V0 = 82.0 km/s (astrogf.obs)
        sigma=0.005, floor=0.010,
        fit_abund=True, xh=ARC_XH, cno=ARC_CNO,
        proxy_t=(4286.0, 0.0), proxy_min=-14.0, strong_proxy=-12.0, mask_resid=0.05,
        feat=(0.03, 0.10, 0.01)),
    "aldebaran": dict(                # Mayall FTS archive (astrogf.fts_reduce): mostly 14300-18170 A, S/N ~230
        corners=_bilin(3927, 1.11, 3900, 4000, 1.0, 1.5, -0.25, 0.0, False),
        jac_corner=0,                 # 3900/1.0: weight 0.58
        mh=-0.37, am=0.0, vmicro=1.63,
        mu1=False,
        molists=[_env("AGF_ARCMOL", "~/turbo/arcturus/gfMOLarc.20.11"), LD+"gfTiO.20.11", LD+"H2O-8.20.11"],
        dw=-0.02,
        fwhm=8.0,                     # Gaussian fits to 165 isolated lines (astrogf.linewidth, fit5p2 iter 4): 7.3, 8.2 after the
                                      # method's bias, same for weak and strong lines (the chi2 scan is degenerate with depth)
        vsys=0.0,                     # obs in the rest frame (CCF against Arcturus)
        sigma=0.0, floor=0.020,       # sigma 0: per-pixel noise from the obs file. Floor 2% (was 1%): the model needs ~+0.3 dex
                                      # in every element (atmosphere?), so Aldebaran is down-weighted until that is understood
        fit_abund=True, xh={}, cno=ALD_CNO,
        proxy_t=(3927.0, -0.2), proxy_min=-14.0, strong_proxy=-12.0, mask_resid=0.05,
        feat=(0.03, 0.10, 0.01)),
    "epseri": dict(                   # Mayall FTS archive: mostly 14960-17000 A, S/N ~125
        corners=_bilin(5076, 4.61, 5000, 5250, 4.5, 5.0, 0.0, 0.0, True),
        jac_corner=0,                 # 5000/4.5: weight 0.53
        mh=-0.09, am=0.0, vmicro=1.14,
        mu1=False,
        molists=[_env("AGF_SUNMOL", LD+"gfMOLsun.20.11")],
        dw=-0.01,
        fwhm=8.5,                     # 6 km/s instrumental + v sin i + macroturbulence: weak-line scan, base-only iter 0
        vsys=0.0,                     # obs in the rest frame (CCF against the Sun)
        sigma=0.0, floor=0.008,
        fit_abund=True, xh={}, cno={},
        proxy_t=(4600.0, 1.2), proxy_min=-14.0, strong_proxy=-12.0, mask_resid=0.04,
        feat=(0.03, 0.08, 0.008)),
    "muleo": dict(                    # check star, not in the default AGF_STARS. Mayall FTS archive: 2 scans (1978, 1980),
                                      # 14200-18270 A, S/N ~45-60. Gaia FGK benchmark (Heiter+2015 Teff/logg, Jofre+2014 [Fe/H])
        corners=_bilin(4474, 2.51, 4250, 4500, 2.5, 3.0, 0.25, 0.0, False),
        jac_corner=1,                 # 4500/2.5: weight 0.88
        mh=0.25, am=0.0, vmicro=1.28,
        mu1=False,
        molists=[_env("AGF_ARCMOL", "~/turbo/arcturus/gfMOLarc.20.11"), LD+"gfTiO.20.11", LD+"H2O-8.20.11"],
        dw=-0.02,
        fwhm=8.0,                     # starting guess (6 km/s common instrumental + macroturbulence): fitted by stepfit
        vsys=0.0,                     # obs in the rest frame (CCF against Aldebaran)
        sigma=0.0, floor=0.010,
        fit_abund=True, xh={}, cno={},
        proxy_t=(4474.0, 0.3), proxy_min=-14.0, strong_proxy=-12.0, mask_resid=0.05,
        feat=(0.03, 0.10, 0.01)),
    "dubhe": dict(                    # alf UMa, K0 III. Mayall 1.8 m FTS archive, one RG715 scan (1979, SpArc #1317), 0.40 cm-1
                                      # (R ~24k at 1.05 um, ~15k at 1.6 um), 9000-18170 A, S/N ~55-80, Kitt Peak telluric divided
                                      # out (astrogf.fts_reduce --fwhm 16 --cont-bin 8). The only broad Y/J FTS spectrum of a
                                      # third FGK star in SpArc. Teff / log g: interferometric R (~28 Rsun) and L (~316 Lsun),
                                      # M ~4 Msun -> ~4630 K, ~2.2 (approximate: a prior, not a benchmark). F-type companion
                                      # (alf UMa B) contributes a few % of the J/H flux.
        corners=_bilin(4630, 2.2, 4500, 4750, 2.0, 2.5, -0.25, 0.0, False),
        jac_corner=1,
        mh=-0.2, am=0.0, vmicro=1.5,
        mu1=False,
        molists=[_env("AGF_ARCMOL", "~/turbo/arcturus/gfMOLarc.20.11"), LD+"gfTiO.20.11", LD+"H2O-8.20.11"],
        dw=-0.02,
        fwhm=17.0,                    # starting guess (16 km/s common instrumental + macroturbulence): fitted by stepfit
        vsys=0.0,                     # obs in the rest frame (CCF against Arcturus)
        sigma=0.0, floor=0.015,       # per-pixel noise from the obs file; floor 1.5%: one scan, R ~20k, the per-pixel
                                      # noise is correlated over ~10 grid pixels, so it is down-weighted against the atlases
        fit_abund=True, xh={}, cno={},
        proxy_t=(4630.0, 0.2), proxy_min=-14.0, strong_proxy=-12.0, mask_resid=0.05,
        feat=(0.03, 0.10, 0.01)),
    "tenleo": dict(                   # 10 Leo (HD 83240), K1 III. CRIRES-POP (VLT/CRIRES, R ~96k), Nicholls+2017 (VizieR
                                      # J/A+A/598/A79): telluric-corrected, normalised, vacuum, rest frame; 9624-13446 and
                                      # 14087-18114 A. Air, common grid (scripts_tenleo_build.py): usable where the Kitt Peak
                                      # transmission > 0.95; gap edges and flux > 1.06 cut.
                                      # Parameters (2026-12-15 literature check): Teff 4682 (Mishenina+2006, line-depth
                                      # ratios) vs 4801+-89 (da Silva+2011, Fe excitation) -> adopt 4740 (midpoint, +-60).
                                      # log g: spectroscopic 2.45 (Mishenina) / 2.83+-0.23 (da Silva; flagged inconsistent by
                                      # Zendel+2023); trigonometric from L ~63 Lsun (59.35 at 75 pc scaled to Gaia EDR3
                                      # 77.3 pc), M ~2 Msun (Mishenina+2006), Teff 4740 -> 2.60. [Fe/H] -0.02 / -0.03.
        corners=_bilin(4740, 2.60, 4500, 4750, 2.5, 3.0, 0.0, 0.0, False),
        jac_corner=1,                 # 4750/2.5: weight 0.77
        mh=-0.02, am=0.0, vmicro=1.3,
        mu1=False,
        molists=[_env("AGF_ARCMOL", "~/turbo/arcturus/gfMOLarc.20.11"), LD+"gfTiO.20.11", LD+"H2O-8.20.11"],
        dw=-0.02,
        fwhm=7.0,                     # starting guess (resolution matches the Arcturus atlas): fitted by stepfit
        vsys=0.0,                     # obs in the rest frame (CN-line velocity -0.25 km/s)
        sigma=0.0, floor=0.008,       # per-pixel noise from the file (0.002-0.005); floor for telluric/continuum residuals
        fit_abund=True, xh={}, cno={},
        proxy_t=(4740.0, 0.3), proxy_min=-14.0, strong_proxy=-12.0, mask_resid=0.05,
        feat=(0.03, 0.10, 0.01)),
}


def _apply_starfit(d):
    """Take each star's atmosphere and abundances from ``DIR/STAR.json`` (``AGF_STARFIT``).

    Called at import when ``AGF_STARFIT`` is set. The JSON files are the output of :mod:`astrogf.stepfit` (step 1).
    The model structure is bilinear in Teff and log g at the MARCS [M/H] node nearest the fitted [M/H]; the
    abundances, vmicro and broadening are taken exactly. The Sun is never changed.

    Parameters
    ----------
    d : str
        Directory with one ``STAR.json`` per star.
    """
    import json
    tn = [2800, 2900, 3000, 3100, 3200, 3300, 3400, 3500, 3600, 3700, 3800, 3900, 4000] + list(range(4250, 8001, 250))
    for star, s in STARS.items():
        fn = os.path.join(d, star + ".json")
        if star == "sun" or not os.path.exists(fn):
            continue
        q = json.load(open(fn))["params"]
        t, g, mh = q["teff"], q["logg"], q["mh"]
        pp = os.path.basename(s["corners"][0][0]).startswith("p")
        i = max(0, min(len(tn) - 2, sum(x <= t for x in tn) - 1))
        g0 = min(max(int(g / 0.5) * 0.5, 3.5 if pp else -0.5), 5.0 if pp else 2.5)
        z = round(mh / 0.25) * 0.25
        s["corners"] = _bilin(t, g, tn[i], tn[i + 1], g0, g0 + 0.5, z, s["am"], pp)
        s["jac_corner"] = max(range(4), key=lambda k: s["corners"][k][1])
        xm = {int(k): v for k, v in q["xm"].items()}
        s.update(mh=mh, vmicro=q["vt"], fwhm=q["fwhm"], starfit=fn,
                 xh={k: mh + v for k, v in xm.items() if k not in (6, 7, 8)},
                 cno={k: _SOL_CNO[k] + mh + xm[k] for k in (6, 7, 8) if k in xm})


_SOL_CNO = {6: 8.39, 7: 7.78, 8: 8.66}      # Grevesse, Asplund & Sauval 2007 (synspec atomic.solar)
if os.environ.get("AGF_STARFIT"):
    _apply_starfit(_env("AGF_STARFIT", ""))
SUN_ABU_DEFAULT = "6:8.40,7:8.04,8:8.92"   # 1D-molecular solar C/N/O, fitted 2026-12-15 (fit19c/fit20c)

ALL_STARS = STARS
STARS = {k: ALL_STARS[k] for k in os.environ.get("AGF_STARS", "sun,arcturus,aldebaran,epseri").split(",") if k}
PROXY_MIN = {k: v["proxy_min"] for k, v in ALL_STARS.items()}
STRONG_PROXY = {k: v["strong_proxy"] for k, v in ALL_STARS.items()}
MASK_RESID = {k: v["mask_resid"] for k, v in ALL_STARS.items()}
ABU_STARS = [k for k in STARS if STARS[k]["fit_abund"]]   # stars with free per-element abundances


def load_families(fn=None):
    """Read the families file of a setup.

    Parameters
    ----------
    fn : str, optional
        Path of ``families.npz`` (default ``SETUPDIR/families.npz``).

    Returns
    -------
    dict
        Arrays of the file. Older files with ``p_sun``/``p_arc``, ``c_sun``/``c_arc`` also get the per-star keys
        ``p_STAR`` / ``c_STAR``.
    """
    import numpy as np
    fam = dict(np.load(fn or SETUPDIR + "families.npz"))
    for old, new in (("sun", "sun"), ("arc", "arcturus")):
        for k in "pc":
            if k + "_" + old in fam and k + "_" + new not in fam:
                fam[k + "_" + new] = fam[k + "_" + old]
    return fam


def state_abund(st, star):
    """A star's fitted abundance offsets in a state.

    Parameters
    ----------
    st : dict
        A state (``state/iterNN.npz`` contents).
    star : str
        Star name.

    Returns
    -------
    dict
        ``{Z: offset_dex}`` of the nonzero offsets; empty for stars without ``fit_abund``. Older states, whose
        ``abu_val`` is Arcturus's, are understood.
    """
    if not ALL_STARS[star]["fit_abund"]:
        return {}
    key = "abu_val_" + star
    if key in st:
        val = st[key]
    elif star == "arcturus" and "abu_val" in st:
        val = st["abu_val"]
    else:
        return {}
    return {int(z): float(v) for z, v in zip(st["abu_z"], val) if v != 0.0}
PER_ANGSTROM = True                   # weight pixels by their spacing (dense FTS sampling doesn't buy extra weight)
REF_DLAM = 0.01                       # A: reference spacing for PER_ANGSTROM


def abundances(star, abu_offsets=None):
    """log epsilon abundances (99 elements) of a star.

    Parameters
    ----------
    star : str
        Key of ``ALL_STARS``.
    abu_offsets : dict, optional
        ``{Z: dex}`` added on top (the abundances fitted in the line-list solve).

    Returns
    -------
    numpy.ndarray
        log epsilon (H = 12), floored at -5.

    Notes
    -----
    Start from synspec's solar mix (Grevesse, Asplund & Sauval 2007, ``synspec.atomic.solar``). For stars other
    than the Sun: all metals are scaled by ``mh``; the alpha elements (O, Ne, Mg, Si, S, Ar, Ca, Ti) get ``am`` on
    top; ``xh`` sets [X/H] per element and ``cno`` sets absolute log epsilon of C, N, O.

    For the Sun, C, N and O default to the 1D-molecular values of ``SUN_ABU_DEFAULT``. ``AGF_SUN_ABU`` overrides them
    (e.g. ``"6:8.56,7:7.98"``, absolute log epsilon); ``AGF_SUN_ABU=gas07`` restores the plain GAS07 mix.
    """
    import sys
    sys.path.insert(0, SYNPY)
    import numpy as np
    from synspec import atomic
    sol = atomic.solar().copy()
    ab = sol.copy()
    s = ALL_STARS[star]
    if star != "sun":
        ab[2:] += s["mh"]
        for z in [8, 10, 12, 14, 16, 18, 20, 22]:
            ab[z-1] += s["am"]
        for z, v in s["xh"].items():
            ab[z-1] = sol[z-1] + v
        for z, v in s["cno"].items():
            ab[z-1] = v
    else:
        # Solar C/N/O default to the "1D-molecular" scale fitted from the solar CN/CO/OH pixels
        # (2026-12-15: C 8.40 N 8.04 O 8.92; everything else is synspec's GAS07 mix).
        # AGF_SUN_ABU="6:8.56,7:7.98" overrides with absolute log eps; AGF_SUN_ABU=gas07 restores pure GAS07.
        spec = os.environ.get("AGF_SUN_ABU", SUN_ABU_DEFAULT)
        if spec.strip().lower() in ("gas07", "none"):
            spec = ""
        for t in spec.split(","):
            if t:
                z, v = t.split(":"); ab[int(z)-1] = float(v)
    if abu_offsets:
        for z, v in abu_offsets.items():
            ab[int(z)-1] += v
    return np.maximum(ab, -5.0)
