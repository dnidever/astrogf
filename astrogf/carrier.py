"""Carrier test for unidentified absorption features: which species and lower-level energy reproduce a feature in every star with one log gf?

Usage
-----
::

    python -m astrogf.carrier ITER NCPU FEATFILE OUTDIR [--stars sun,arcturus,aldebaran,epseri] [--only N,N] [--line]

``FEATFILE``: one feature per line, ``label wave_A(air,rest) [remove_code]``. ``remove_code`` (e.g. 26.00)
first removes the family of the nearest list line of that species within 0.05 Angstrom (controls: known lines the
test must recover blind).

``--line``: wavelength check of known lines instead. ``FEATFILE`` gives ``label wave code`` of a list line; its
family is removed from the baseline and the line itself (its own species, energies, damping, list + fitted gf)
is the only hypothesis; fitted are log gf (+-1.5 dex) and a wavelength shift (+-0.5 Angstrom) common to all
stars. The chunk velocity is the median of the two neighbouring chunks on each side.

Notes
-----
For each feature and star (atmosphere, abundances and broadening as in the line-list fit: ``AGF_STARFIT``, state
ITER of ``AGF_ROOT``; every corner of the bilinear model):

- baseline: synthesis of a 3 Angstrom window with the current line list (feature absent);
- hypotheses: a test line at the feature's wavelength, species x lower-level energy chi (0.5 eV grid, up to
  0.8 eV below the ionisation potential), at three log gf around the weak-line estimate (:func:`astrogf.setup.proxy`,
  calibrated on the DR17 Fe I lines), synthesized alone (no other lines or molecules); its transmission
  multiplies the baseline (blend approximation), log transmission interpolated quadratically in log gf.

Fit per hypothesis: one log gf and one wavelength shift (+-0.04 Angstrom) common to all stars, a linear
continuum per star, pixels within 0.6 Angstrom. Also each star alone (shift fixed at the joint value). Writes
``OUTDIR/LABEL.npz`` and ``OUTDIR/LABEL.txt`` (hypotheses ranked by the joint chi2).
"""
import os, sys, shutil, tempfile, argparse, time
from multiprocessing import Pool
import numpy as np
from scipy.ndimage import convolve1d
from . import config as C
from . import run as R
from . import solve as SV
from . import synth as S
from . import lines as L
from .setup import proxy

SV.DRY = True
CL = 299792.458
EV = 8065.544
HALF_SYN, HALF_FIT, CORE = 1.5, 0.6, 0.10
DSHIFT = np.round(np.arange(-0.04, 0.0401, 0.01), 3)
GSTEP = 1.0
CHI_STEP = 0.5
SPACE = 1.5                           # A between test lines in one synthesis
TWIN = 0.75                           # A: a test line's transmission is used within this distance (1 outside)
ZP = {"sun": -1.39, "arcturus": -0.19, "aldebaran": 0.31, "epseri": -1.34}   # astrogf carriers: DR17 Fe I calibration
# species: (ionisation potential eV, chi range)
SPECIES = {6.00: 11.26, 7.00: 14.53, 8.00: 13.62, 11.00: 5.14, 12.00: 7.65, 13.00: 5.99, 14.00: 8.15, 16.00: 10.36,
           19.00: 4.34, 20.00: 6.11, 22.00: 6.83, 24.00: 6.77, 26.00: 7.90, 28.00: 7.64,
           20.01: 11.87, 22.01: 13.58, 26.01: 16.19}
CHI_MIN = {7.00: 7, 8.00: 7, 20.01: 3, 26.01: 2}
CHI_MAX = {22.01: 10, 26.01: 12}
SYM = {6: "C", 7: "N", 8: "O", 11: "Na", 12: "Mg", 13: "Al", 14: "Si", 16: "S", 19: "K", 20: "Ca", 22: "Ti", 24: "Cr",
       21: "Sc", 23: "V", 25: "Mn", 26: "Fe", 27: "Co", 28: "Ni"}
G = {}


def spname(code):
    """Species name (e.g. ``"Fe I"``) of a code."""
    return SYM[int(code)] + (" II" if round(code % 1, 2) > 0 else " I")


def hypotheses():
    """All (species code, chi_low eV) pairs tested: ``CHI_STEP`` grid up to 0.8 eV below the ionisation potential.

    Returns
    -------
    list of tuple
    """
    out = []
    for code, ip in SPECIES.items():
        top = min(np.floor((ip - 0.8) / CHI_STEP) * CHI_STEP, CHI_MAX.get(code, 99))
        for chi in np.arange(CHI_MIN.get(code, 0), top + 0.01, CHI_STEP):
            out.append((code, float(chi)))
    return out


def group(code):
    """Test lines of one species.

    Parameters
    ----------
    code : float
        Species code.

    Returns
    -------
    hl : list of tuple
        ``(hypothesis, gf_index)`` in wavelength order.
    off : numpy.ndarray
        Their offsets (Angstrom) from the feature, ``SPACE`` apart.
    """
    hl = [(h, j) for h, (c, _) in enumerate(G["hyp"]) if c == code for j in range(3)]
    return hl, (np.arange(len(hl)) - (len(hl) - 1) / 2) * SPACE


def task(job):
    """Synthesize the baseline or one species' test lines (pool worker).

    Parameters
    ----------
    job : tuple
        ``(feature, star, corner, None)``: baseline with the current list. ``(feature, star, corner, species)``: all
        test lines of that species (every chi, three log gf), ``SPACE`` Angstrom apart, alone (no other lines, no
        molecules).

    Returns
    -------
    tuple
        The job key and the synthesis (or an error).
    """
    fi, star, k, code = job
    s = C.STARS[star]
    lrec = G.get("linerec", {}).get(fi)
    w = G["feat"][fi][1]
    mol = s["molists"]
    if code is None:
        sub, w0, w1 = G["base"][fi], w - HALF_SYN, w + HALF_SYN
    else:
        hl, off = group(code)
        r = np.repeat(G["tmpl"][code][None], len(hl))
        for m, (h, j) in enumerate(hl):
            chi = G["hyp"][h][1]
            r["v"][m, 0] = (w + off[m]) / 10.0
            if lrec is not None:                               # --line: the list line itself, moved and rescaled
                r[m] = lrec
                r["v"][m, 0] = (w + off[m]) / 10.0
                r["v"][m, 2] = G["gfs"][fi][h, j]
            else:
                r["v"][m, 1:10] = [code, G["gfs"][fi][h, j], chi * EV, 1.0, chi * EV + 1e8 / (w * 1.00027), 1.0, 0, 0, 0]
        pad = np.repeat(r[:1], 6)                              # synspec ignores the last list records: dummies
        pad["v"][:, 0] = (w + np.array([off[0] - 6, off[-1] + 6, off[-1] + 7, off[-1] + 8, off[-1] + 9, off[-1] + 10])) / 10
        pad["v"][:, 2] = -30.0
        sub = np.concatenate([pad[:1], r, pad[1:], G["base"][fi][-1:]])
        w0, w1 = w + off[0] - 1.5, w + off[-1] + 1.5
        s["molists"] = []
    wd = tempfile.mkdtemp(prefix="car", dir=G["work"])
    try:
        fn = wd + "/sub.11"
        L.write(fn, sub)
        wave, spec = S.run(star, fn, w0, w1, k, G["abund"][star], workroot=wd)
    except Exception as e:                                       # noqa: BLE001
        return job, repr(e), None
    finally:
        s["molists"] = mol
        shutil.rmtree(wd, ignore_errors=True)
    return job, wave, spec


def combine(rr, star, key):
    """Corner-weighted spectrum on corner 0's grid.

    Parameters
    ----------
    rr : dict
        Syntheses keyed by job key + (corner,).
    star : str
    key : tuple

    Returns
    -------
    wave, spec : numpy.ndarray
    """
    cor = C.STARS[star]["corners"]
    wave = rr[key + (0,)][0]
    return wave, sum(wt * np.interp(wave, *rr[key + (k,)]) for k, (_, wt) in enumerate(cor))


def chi2_lin(m, f, wq, x):
    """chi2 after the best linear continuum, for many models at once.

    Parameters
    ----------
    m : numpy.ndarray
        Models (G x n).
    f, wq, x : numpy.ndarray
        Flux, weights and normalized wavelength (n).

    Returns
    -------
    numpy.ndarray
        chi2 per model.
    """
    a11 = (wq * m * m).sum(1); a12 = (wq * x * m * m).sum(1); a22 = (wq * x * x * m * m).sum(1)
    b1 = (wq * m * f).sum(1); b2 = (wq * x * m * f).sum(1)
    det = a11 * a22 - a12 * a12
    c1 = (a22 * b1 - a12 * b2) / det; c2 = (a11 * b2 - a12 * b1) / det
    return (wq * f * f).sum() - (c1 * b1 + c2 * b2)


def main():
    """Command-line entry point (``python -m astrogf.carrier``); see the module docstring."""
    ap = argparse.ArgumentParser()
    ap.add_argument("iter", type=int)
    ap.add_argument("ncpu", type=int)
    ap.add_argument("featfile")
    ap.add_argument("outdir")
    ap.add_argument("--stars", default="sun,arcturus,aldebaran,epseri")
    ap.add_argument("--only", default="")
    ap.add_argument("--line", action="store_true")
    arg = ap.parse_args()
    global HALF_FIT, DSHIFT
    if arg.line:
        HALF_FIT, DSHIFT = 1.0, np.round(np.arange(-0.5, 0.5001, 0.01), 3)
    stars = arg.stars.split(",")
    os.makedirs(arg.outdir, exist_ok=True)
    work = C.ROOT + "work/carrier/"
    os.makedirs(work, exist_ok=True)
    st = SV.load_state(arg.iter)
    fam, ch = SV.DATA.fam, SV.DATA.ch
    a = L.read(C.ATOMLIST)
    dgf, ddm = R.line_offsets(a, st, fam)
    fam_of = np.full(len(a), -1)
    for f in range(len(fam["off"]) - 1):
        fam_of[fam["flat"][fam["off"][f]:fam["off"][f + 1]]] = f
    code_all = np.round(a["v"][:, 1], 2)
    tmpl = {}
    for code in SPECIES:
        j = np.where(code_all == round(code, 2))[0]
        tmpl[code] = a[j[len(j) // 2]] if len(j) else a[np.where(code_all == 26.00)[0][0]]
    feats, base, info, linerec, linehyp = [], [], [], {}, {}
    only = set(filter(None, arg.only.split(",")))
    for l in open(arg.featfile):
        q = l.split("#")[0].split()
        if not q or (only and q[0] not in only):
            continue
        lab, w = q[0], float(q[1])
        if os.path.exists(arg.outdir + lab + ".npz"):
            continue
        idx = L.sublist(a, w - HALF_SYN - C.SUBLIST_PAD, w + HALF_SYN + C.SUBLIST_PAD)
        sub = np.concatenate([a[idx], a[-1:]])
        sub["v"][:-1, L.GF] += dgf[idx]
        sub["v"][:-1, L.GW] += ddm[idx]
        note = ""
        if len(q) > 2 and q[2] != "-":
            m = idx[(code_all[idx] == round(float(q[2]), 2)) & (np.abs(a["v"][idx, 0] * 10 - w) < 0.05)]
            if not len(m):
                sys.exit("{}: no {} line within 0.05 A".format(lab, q[2]))
            j = m[np.argmin(np.abs(a["v"][m, 0] * 10 - w))]
            rm = fam["flat"][fam["off"][fam_of[j]]:fam["off"][fam_of[j] + 1]] if fam_of[j] >= 0 else np.array([j])
            sub["v"][rm - idx[0], L.GF] -= 30.0
            note = "removed {} line(s): {} {:.3f} chi {:.2f} eV log gf {:+.2f} (list + fit)".format(
                len(rm), spname(code_all[j]), a["v"][j, 0] * 10, min(abs(a["v"][j, 3]), abs(a["v"][j, 5])) / EV, a["v"][j, 2] + dgf[j])
            if arg.line:
                rec = a[j].copy(); rec["v"][L.GF] += dgf[j]; rec["v"][L.GW] += ddm[j]
                linerec[len(feats)] = rec
                linehyp[len(feats)] = (round(float(code_all[j]), 2), min(abs(a["v"][j, 3]), abs(a["v"][j, 5])) / EV)
                tmpl.setdefault(round(float(code_all[j]), 2), a[j])   # species outside SPECIES (V, Sc, Mn, Co ...)
                w = a["v"][j, 0] * 10
        feats.append((lab, w)); base.append(sub); info.append(note)
    if not feats:
        print("nothing to do"); return
    hyp = hypotheses()
    abund = {s: C.abundances(s, C.state_abund(st, s)) for s in stars}
    G.update(feat=feats, base=base, hyp=hyp, tmpl=tmpl, work=work, abund=abund, linerec=linerec)
    print("{} features, {} hypotheses, stars {}".format(len(feats), len(hyp), " ".join(stars)), flush=True)
    for s in stars:
        print("  {}: {} | vmicro {:.2f} fwhm {:.2f} [M/H] {:+.2f}".format(
            s, " ".join("{}:{:.2f}".format(os.path.basename(m)[:15], wt) for m, wt in C.STARS[s]["corners"]),
            C.STARS[s]["vmicro"], C.STARS[s]["fwhm"], C.STARS[s]["mh"]), flush=True)
    pool = Pool(arg.ncpu)
    # phase A: baselines of every feature
    t0 = time.time()
    RA = {}
    jobs = [(fi, s, k, None) for fi in range(len(feats)) for s in stars for k in range(4)]
    for job, wave, spec in pool.imap_unordered(task, jobs, chunksize=1):
        if isinstance(wave, str):
            print("FAIL", job, wave, flush=True); continue
        RA[job[:3]] = (wave, spec)
    print("baselines: {} syntheses in {:.0f} s".format(len(jobs), time.time() - t0), flush=True)
    pool.close()
    dmin = {s: C.ALL_STARS[s]["feat"][2] for s in stars}
    for fi, (lab, w) in enumerate(feats):
        t0 = time.time()
        if arg.line:
            hyp = [linehyp[fi]]
            G["hyp"] = hyp
        obs = {}
        for s in stars:
            if any((fi, s, k) not in RA for k in range(4)):
                continue
            wave, B0 = combine(RA, s, (fi, s))
            c = int(np.argmin(np.where((ch["f0"] < w - 0.6) & (ch["f1"] > w + 0.6), np.abs(0.5 * (ch["f0"] + ch["f1"]) - w), 1e9)))
            v = float(st["vel_" + s][c])
            if arg.line:
                nb = [k_ for k_ in (c - 2, c - 1, c + 1, c + 2) if 0 <= k_ < len(ch["f0"])]
                v = float(np.median(st["vel_" + s][nb]))
            ow, of, owt = SV.obs_window(s, w - HALF_FIT, w + HALF_FIT)
            lm = ow / (1 + v / CL)
            if (np.abs(lm - w) < CORE).sum() < 4 or len(ow) < 15:
                continue
            x = (lm - w) / HALF_FIT
            k = SV.kernel(C.STARS[s]["fwhm"], np.log(wave[1] / wave[0]))
            B0c = convolve1d(B0, k, mode="nearest")
            m0 = np.interp(lm, wave, B0c)
            chi0 = float(chi2_lin(m0[None], of, owt, x)[0])
            # observed depth of the feature below the baseline model (continuum from the wings)
            wing = np.abs(lm - w) > 0.15
            cf = np.linalg.lstsq(np.vstack([m0, x * m0]).T[wing] * np.sqrt(owt[wing])[:, None],
                                 of[wing] * np.sqrt(owt[wing]), rcond=None)[0]
            cont = cf[0] + cf[1] * x
            rr = (cont * m0 - of) / cont
            core = np.abs(lm - w) < 0.08
            dep = float(np.max(np.convolve(rr, np.ones(3) / 3, "same")[core])) if core.any() else np.nan
            obs[s] = dict(wave=wave, B0=B0, B0c=B0c, k=k, lm=lm, of=of, wq=owt, x=x, chi0=chi0, dep=dep, v=v)
        if len(obs) < 2:
            print("{}: fewer than 2 stars with data, skipped".format(lab), flush=True)
            continue
        # weak-line log gf estimate per hypothesis (stars where the feature is seen)
        seen = [s for s in obs if obs[s]["dep"] > dmin[s]]
        gc = np.zeros(len(hyp))
        for h, (code, chi) in enumerate(hyp):
            r = tmpl[code].copy()
            r["v"][0] = w / 10; r["v"][1] = code; r["v"][2] = 0.0; r["v"][3] = chi * EV
            r["v"][5] = chi * EV + 1e8 / w
            arr = {"v": np.array([r["v"]])}
            ys = [np.log10(obs[s]["dep"] / dmin[s]) - ZP[s] - (proxy(arr, np.arange(1), s)[0] - C.PROXY_MIN[s])
                  for s in (seen or obs)]
            gc[h] = np.clip(np.mean(ys), -12, 6)
            if arg.line:
                gc[h] = float(linerec[fi]["v"][L.GF])
        gfs = gc[:, None] + GSTEP * np.array([-1.0, 0.0, 1.0])[None]
        G["gfs"] = {fi: gfs}
        codes = sorted(set(c for c, _ in hyp))
        jobs = [(fi, s, k, code) for code in codes for s in obs for k in range(4)]
        RB = {}
        nfail = 0
        with Pool(arg.ncpu) as pool:                         # fresh workers: they need G["gfs"]
            for job, wave, spec in pool.imap_unordered(task, jobs, chunksize=1):
                if isinstance(wave, str):
                    nfail += 1; print("FAIL", job, wave[:200], flush=True); continue
                _, s, k, code = job
                hl, off = group(code)
                for m, (h, j) in enumerate(hl):
                    ow_ = obs[s]["wave"]
                    T = np.interp(ow_ + off[m], wave, spec)
                    T[np.abs(ow_ - w) > TWIN] = 1.0
                    RB[(s, h, j, k)] = (ow_, T)
        gg = np.round(np.arange(-1.5, 1.5001, 0.05), 3)
        lag = np.array([[(u - 0) * (u - 1) / 2, -(u + 1) * (u - 1), (u + 1) * u / 2] for u in gg / GSTEP])   # nodes -1,0,1
        nh = len(hyp)
        SL = list(obs)
        chi = np.full((nh, len(SL), len(gg), len(DSHIFT)), np.nan)
        for h in range(nh):
            for si, s in enumerate(SL):
                o = obs[s]
                if any((s, h, j, k) not in RB for j in range(3) for k in range(4)):
                    continue
                Lj = []
                for j in range(3):
                    wv_, T = combine(RB, s, (s, h, j))
                    Lj.append(np.log(np.clip(np.interp(o["wave"], wv_, T), 1e-4, 1.0)))
                Lg = lag @ np.array(Lj)
                dB = convolve1d(o["B0"][None] * (np.exp(Lg) - 1.0), o["k"], axis=1, mode="nearest")
                for di, d in enumerate(DSHIFT):
                    t = np.interp(o["lm"] - d, o["wave"], np.arange(len(o["wave"])))
                    i0 = np.clip(np.floor(t).astype(int), 0, len(o["wave"]) - 2); u = t - i0
                    m = np.interp(o["lm"], o["wave"], o["B0c"])[None] + dB[:, i0] * (1 - u) + dB[:, i0 + 1] * u
                    chi[h, si, :, di] = chi2_lin(m, o["of"], o["wq"], o["x"])
        ok = np.all(np.isfinite(chi), axis=(1, 2, 3))
        joint = chi.sum(1)                                        # h x g x shift
        chi0 = np.array([obs[s]["chi0"] for s in SL])
        res = []
        for h in range(nh):
            if not ok[h]:
                continue
            gi, di = np.unravel_index(np.argmin(joint[h]), joint[h].shape)
            alone = chi[h, :, :, di]
            ga = np.argmin(alone, axis=1)
            sstar = DSHIFT[np.argmin(chi[h].min(axis=1), axis=1)]           # each star alone: best shift
            res.append(dict(h=h, code=hyp[h][0], chi=hyp[h][1], gf=gc[h] + gg[gi], shift=DSHIFT[di],
                            edge=gi in (0, len(gg) - 1), chi2=joint[h, gi, di], gain=chi0.sum() - joint[h, gi, di],
                            tension=joint[h, gi, di] - alone[np.arange(len(SL)), ga].sum(),
                            gstar=gc[h] + gg[ga], gedge=(ga == 0) | (ga == len(gg) - 1), sstar=sstar,
                            cstar=chi[h, :, gi, di], c0=chi0))
        res.sort(key=lambda r: r["chi2"])
        np.savez(arg.outdir + lab + ".npz", stars=SL, hyp=np.array(hyp), gc=gc, gg=gg, shift=DSHIFT, chi=chi, chi0=chi0,
                 dep=np.array([obs[s]["dep"] for s in SL]), wave=w, note=info[fi])
        with open(arg.outdir + lab + ".txt", "w") as fo:
            fo.write("# {} {:.3f} A  {}\n".format(lab, w, info[fi]))
            fo.write("# stars {} | depth below baseline {} | baseline chi2 {} | {} syntheses failed\n".format(
                " ".join(SL), " ".join("{:.3f}".format(obs[s]["dep"]) for s in SL),
                " ".join("{:.1f}".format(c) for c in chi0), nfail))
            fo.write("# rank species chi_eV  logGF  shift  chi2  dchi2_best  gain  tension | per-star logGF alone"
                     " ('*' at grid edge) | per-star chi2 at the joint fit | per-star best shift (A) alone\n")
            for i, r in enumerate(res):
                fo.write("{:3d} {:6s} {:4.1f} {:+6.2f}{} {:+.2f} {:8.1f} {:7.1f} {:7.1f} {:7.1f} | {} | {}\n".format(
                    i + 1, spname(r["code"]), r["chi"], r["gf"], "*" if r["edge"] else " ", r["shift"], r["chi2"],
                    r["chi2"] - res[0]["chi2"], r["gain"], r["tension"],
                    " ".join("{:+6.2f}{}".format(g, "*" if e else " ") for g, e in zip(r["gstar"], r["gedge"])),
                    " ".join("{:.1f}".format(c) for c in r["cstar"])) .rstrip("\n")
                    + " | shift alone " + " ".join("{:+.2f}".format(x) for x in r["sstar"]) + "\n")
        b = res[0]
        print("{} {:.3f}: best {} chi {:.1f} eV log gf {:+.2f} (gain {:.1f}, tension {:.1f}); next other species: {}  [{:.0f} s]".format(
            lab, w, spname(b["code"]), b["chi"], b["gf"], b["gain"], b["tension"],
            next(("{} {:.1f} eV d={:.1f}".format(spname(r["code"]), r["chi"], r["chi2"] - b["chi2"])
                  for r in res if r["code"] != b["code"]), "-"), time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
