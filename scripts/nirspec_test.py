"""NIRSpec-resolution abundance test: how much would the starting (uncalibrated) atomic list bias abundances of M31-like
giants measured from G140H spectra (R ~ 2700), if the calibrated list is right?

usage (from the astrogf directory, AGF_ROOT = an empty test directory):
  python scripts/nirspec_test.py synth NCPU OUT [--pieces a:b]   synspec runs -> OUT/STAR_VARIANT.npz
  python scripts/nirspec_test.py fit OUT                         degrade, fit, print the bias table -> OUT/bias.txt

Stars: two synthetic giants on MARCS nodes (no interpolation), [alpha/M] = +0.25, scaled-solar (GAS07) abundances,
the Arcturus molecular list (CN/CO/OH) + TiO + H2O.
Variants: 'cal' (calibrated list: the mock data), 'raw' (starting list: the analysis model), 'raw_Z' (starting list,
element Z +DZ dex: the model's abundance response).
Fit: mock data = cal degraded to R and sampled at 2.2 pixels per FWHM; model = raw + sum_Z dX_Z * dF/dX_Z plus a
linear continuum (multiplicative, linearised) per SEG A. The fitted dX_Z is the abundance error the starting list
would cause. Joint fit of all elements, and per band (Y/J < 13500 A, H >= 14500 A).
"""
import os, sys, argparse, time
from multiprocessing import Pool
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from astrogf import config as C       # noqa: E402

CL = 299792.458
W0, W1, PIECE, PAD = 9700.0, 18000.0, 100.0, 6.0
DLN = 0.6 / CL                          # common ln-lambda grid step (0.6 km/s)
ELEM = [6, 7, 8, 11, 12, 13, 14, 19, 20, 22, 23, 24, 25, 26, 28]
SYM = {6: "C", 7: "N", 8: "O", 11: "Na", 12: "Mg", 13: "Al", 14: "Si", 19: "K", 20: "Ca", 22: "Ti", 23: "V",
       24: "Cr", 25: "Mn", 26: "Fe", 28: "Ni"}
DZ = 0.2
RES, PPF, SEG = 2700.0, 2.2, 200.0
SNR = 100.0
LISTS = {"cal": C.ROOT.rstrip("/") + "/../lists/gfATOastro_full5.19.11", "raw": C.LD + "gfATO.19.11"}
_A = os.path.expanduser(os.environ.get("AGF_MARCS", "~/atmos/MARCS_v3_2016")).rstrip("/") + "/"
GIANTS = {"g4000": (4000, 1.0, -0.5, 0.25, 1.8), "g4500": (4500, 1.5, -1.0, 0.25, 1.6)}
MOL = [os.path.expanduser(os.environ.get("AGF_ARCMOL", "~/turbo/arcturus/gfMOLarc.20.11")),
       C.LD + "gfTiO.20.11", C.LD + "H2O-8.20.11"]
for _k, (_t, _g, _z, _a, _vt) in GIANTS.items():
    C.STARS[_k] = C.ALL_STARS[_k] = dict(
        corners=[(C._marcs(_t, _g, _z, _a), 1.0)], jac_corner=0, mh=_z, am=_a, vmicro=_vt, mu1=False, molists=MOL,
        dw=-0.03, fit_abund=False, xh={}, cno={})
G = {}


def abund(star, z=None):
    ab = C.abundances(star)            # GAS07 + [M/H], alpha (O ... Ti) + am
    if z is not None:
        ab[z - 1] += DZ
    return ab


def variants():
    return ["cal", "raw"] + ["raw_%d" % z for z in ELEM]


def task(job):
    from astrogf import synth as S, lines as L
    star, var, p = job
    a = G[var.split("_")[0]]
    w0, w1 = W0 + p * PIECE - PAD, W0 + (p + 1) * PIECE + PAD
    idx = L.sublist(a, w0 - C.SUBLIST_PAD, w1 + C.SUBLIST_PAD)
    wd = G["work"] + "/%s_%s_%03d" % (star, var, p)
    os.makedirs(wd, exist_ok=True)
    fn = wd + "/sub.11"
    L.write(fn, a[idx])
    z = int(var.split("_")[1]) if "_" in var else None
    t = time.time()
    try:
        wave, spec = S.run(star, fn, w0, w1, 0, abund(star, z), workroot=wd)
    except Exception as e:             # noqa: BLE001
        return job, repr(e), None, 0
    finally:
        os.system("rm -rf " + wd)
    return job, wave, spec, time.time() - t


def grid():
    return np.exp(np.arange(np.log(W0), np.log(W1), DLN))


def synth(a):
    from astrogf import lines as L
    os.makedirs(a.out, exist_ok=True)
    G["work"] = os.path.abspath(a.out) + "/work"
    os.makedirs(G["work"], exist_ok=True)
    for k, fn in LISTS.items():
        G[k] = L.read(fn)
    npc = int(round((W1 - W0) / PIECE))
    p0, p1 = (int(x) for x in a.pieces.split(":")) if a.pieces else (0, npc)
    stars = a.stars.split(",")
    jobs = [(s, v, p) for s in stars for v in variants() for p in range(p0, p1)
            if not os.path.exists("%s/%s_%s.npz" % (a.out, s, v))]
    jobs.sort(key=lambda j: -j[2])     # long-wavelength pieces first (more lines in H? keep the pool busy)
    print(len(jobs), "runs", flush=True)
    wg = grid()
    res = {}
    t0 = time.time()
    with Pool(a.ncpu) as pool:
        for n, (job, wave, spec, dt) in enumerate(pool.imap_unordered(task, jobs)):
            if spec is None:
                print("FAIL", job, wave, flush=True)
                continue
            res[job] = (wave, spec)
            if n % 50 == 0:
                print(n, job, "%.0f s" % dt, "%.0f min" % ((time.time() - t0) / 60), flush=True)
    for s in stars:
        for v in variants():
            if os.path.exists("%s/%s_%s.npz" % (a.out, s, v)):
                continue
            f = np.full(len(wg), np.nan, np.float32)
            ok = True
            for p in range(p0, p1):
                if (s, v, p) not in res:
                    ok = False
                    continue
                wave, spec = res[(s, v, p)]
                lo, hi = W0 + p * PIECE, W0 + (p + 1) * PIECE
                m = (wg >= lo) & (wg < hi)
                f[m] = np.interp(wg[m], wave, spec)
            if ok and p0 == 0 and p1 == npc:
                np.savez("%s/%s_%s.npz" % (a.out, s, v), wave=wg, flux=f)
            else:
                np.savez("%s/%s_%s_part%d_%d.npz" % (a.out, s, v, p0, p1), wave=wg, flux=f)


def degrade(wg, f):
    """Gaussian LSF R=RES on the ln-lambda grid, sampled at PPF pixels per FWHM"""
    from scipy.ndimage import gaussian_filter1d
    sig = (1.0 / RES) / 2.3548 / DLN
    g = gaussian_filter1d(np.nan_to_num(f, nan=1.0), sig)
    step = int(round((1.0 / RES) / PPF / DLN))
    return wg[::step], g[::step]


def fit(a, wl, d, m0, R, sl):
    """least squares of d - m0 on element responses R (k x n) + linear continuum per SEG; returns dX, sigma, rms"""
    w, dd, mm, RR = wl[sl], d[sl], m0[sl], R[:, sl]
    cols = list(RR)
    seg = np.floor((w - W0) / SEG).astype(int)
    for k in np.unique(seg):
        s = seg == k
        x = np.where(s, (w - w[s].mean()) / SEG, 0.0)
        cols += [mm * s, mm * x]
    A = np.array(cols).T
    sol, *_ = np.linalg.lstsq(A, dd - mm, rcond=None)
    cov = np.linalg.inv(A.T @ A) / SNR**2
    ne = len(RR)
    res = dd - mm - A @ sol
    return sol[:ne], np.sqrt(np.diag(cov)[:ne]), np.std(res), np.std(dd - mm)


def analyse(a):
    out = []
    for star in GIANTS:
        sp = {}
        for v in variants():
            q = np.load("%s/%s_%s.npz" % (a.out, star, v))
            sp[v] = degrade(q["wave"], q["flux"])
        wl = sp["cal"][0]
        d, m0 = sp["cal"][1], sp["raw"][1]
        R = np.array([(sp["raw_%d" % z][1] - m0) / DZ for z in ELEM])
        bands = {"all": wl > 0, "YJ": wl < 13500, "H": wl >= 14500}
        tab = {}
        for b, sl in bands.items():
            tab[b] = fit(a, wl, d, m0, R, sl)
        out.append("# %s  Teff/logg/[M/H]/[a/M] = %s   R=%d, %.1f pix/FWHM, S/N %d (for sigma)" % (
            star, GIANTS[star][:4], RES, PPF, SNR))
        out.append("# rms(cal-raw) all/YJ/H: " + " ".join("%.4f" % tab[b][3] for b in bands)
                   + "   rms after fit: " + " ".join("%.4f" % tab[b][2] for b in bands))
        out.append("%-3s %8s %8s %8s %8s  %s" % ("el", "all", "YJ", "H", "sig_all", "(dex; abundance error from the starting list)"))
        for i, z in enumerate(ELEM):
            out.append("%-3s %+8.3f %+8.3f %+8.3f %8.3f" % (SYM[z], tab["all"][0][i], tab["YJ"][0][i], tab["H"][0][i],
                                                          tab["all"][1][i]))
        # one element at a time (others fixed): the common practice when each element is fit in its own windows
        out.append("# single-element fits (others held at truth), all bands:")
        one = []
        for i, z in enumerate(ELEM):
            one.append("%s %+.3f" % (SYM[z], fit(a, wl, d, m0, R[i:i + 1], bands["all"])[0][0]))
        out.append("#  " + ", ".join(one))
        out.append("")
    txt = "\n".join(out)
    print(txt)
    open(a.out + "/bias.txt", "w").write(txt + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["synth", "fit"])
    ap.add_argument("ncpu_or_out")
    ap.add_argument("out", nargs="?")
    ap.add_argument("--pieces", default="")
    ap.add_argument("--stars", default=",".join(GIANTS))
    a = ap.parse_args()
    if a.cmd == "synth":
        a.ncpu = int(a.ncpu_or_out)
        synth(a)
    else:
        a.out = a.ncpu_or_out
        analyse(a)


if __name__ == "__main__":
    main()
