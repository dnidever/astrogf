"""Broadening of each star from Gaussian fits to individual lines.

Usage
-----
::

    python -m astrogf.linewidth ITER [--stars a,b] [--chunks I0:I1] [--out PNG]

Notes
-----
For every chunk with a synthesis in ``runs/iterNN``, finds absorption lines in the observed spectrum (local
minima, depth 0.05-0.5, no comparable neighbour within the fit window) and fits a Gaussian + linear continuum
to the same line in (a) the observed spectrum, (b) the corner-interpolated synspec model without the extra
broadening and (c) that model convolved with the star's configured ``fwhm`` (a check: it should return the
configured value). Gaussian widths add in quadrature, so each line gives
FWHM_b = sqrt(FWHM_obs**2 - FWHM_model**2) in km/s: the broadening (macroturbulence + rotation + instrument)
beyond what synspec already puts in the line (thermal, microturbulence, damping, saturation). It is independent
of the line's depth, so of gf and abundances. Lines are kept where all fits converge, the residual rms is below
15 % of the depth, and the observed and model centres agree.
"""
import os, sys, argparse
import numpy as np
from scipy.optimize import curve_fit
from . import config as C
from . import solve as SV

CL = 299792.458


def g(x, c0, c1, d, mu, s):
    """Gaussian absorption line on a linear continuum: c0 + c1 x - d exp(-(x - mu)**2 / (2 s**2))."""
    return c0 + c1 * x - d * np.exp(-0.5 * ((x - mu) / s) ** 2)


def fitg(x, y, mu0, s0):
    """Fit :func:`g` to a line.

    Parameters
    ----------
    x, y : numpy.ndarray
        Pixels.
    mu0, s0 : float
        Start centre and sigma.

    Returns
    -------
    tuple or None
        ``(params, rms_residual)``, None if the fit fails or depth / sigma are not positive.
    """
    try:
        p, _ = curve_fit(g, x, y, p0=[np.max(y), 0.0, np.max(y) - np.min(y), mu0, s0], maxfev=4000)
    except Exception:                                  # noqa: BLE001
        return None
    r = y - g(x, *p)
    if p[2] <= 0 or p[4] <= 0:
        return None
    return p, np.std(r)


def main():
    """Command-line entry point (``python -m astrogf.linewidth``); see the module docstring."""
    ap = argparse.ArgumentParser()
    ap.add_argument("iter", type=int)
    ap.add_argument("--stars", default=",".join(C.STARS))
    ap.add_argument("--chunks", default=None)
    ap.add_argument("--out", default=None)
    arg = ap.parse_args()
    it = arg.iter
    st = SV.load_state(it)
    nc = len(SV.DATA.ch["c0"])
    c0, c1 = (0, nc) if arg.chunks is None else map(int, arg.chunks.split(":"))
    res = {}
    for star in arg.stars.split(","):
        S = C.STARS[star]
        rows = []
        for c in range(c0, c1):
            rf = C.RUNDIR + "iter{:02d}/{}_c{:04d}.npz".format(it, star, c)
            if not os.path.exists(rf):
                continue
            run = np.load(rf)
            wave = run["wave"]
            B = np.tensordot(np.array([w for _, w in S["corners"]]), run["base"].astype(float), 1)
            Bb = SV.conv(B, SV.kernel(S["fwhm"], np.log(wave[1] / wave[0])))
            ow, of, owt = SV.obs_window(star, SV.DATA.ch["f0"][c], SV.DATA.ch["f1"][c])
            if len(ow) < 50:
                continue
            v = float(st["vel_" + star][c])
            lr = ow / (1 + v / CL)                       # observed pixels in the model's frame
            dl = np.median(np.diff(lr))
            # candidate lines: local minima of the observed spectrum
            for i in range(3, len(lr) - 3):
                if not (of[i] < of[i - 1] and of[i] <= of[i + 1] and of[i] < of[i - 3] and of[i] < of[i + 3]):
                    continue
                lam = lr[i]
                hw = lam * 22.0 / CL                         # fit window +-22 km/s
                m = np.abs(lr - lam) < hw
                if m.sum() < 15 or np.any(np.diff(lr[m]) > 4 * dl):
                    continue
                top = np.percentile(of[m], 90)
                depth = top - of[i]
                if not (0.05 < depth < 0.5):
                    continue
                # isolation: no other minimum in the window deeper than 40% of this one
                inner = m & (np.abs(lr - lam) > lam * 6.0 / CL)
                if np.any(top - of[inner] > 0.4 * depth):
                    continue
                s0 = lam * 4.0 / CL
                fo = fitg(lr[m] - lam, of[m], 0.0, s0)
                xm = wave[(wave > lam - hw) & (wave < lam + hw)]
                if fo is None or len(xm) < 15:
                    continue
                ym = np.interp(xm, wave, B); yb = np.interp(xm, wave, Bb)
                fm = fitg(xm - lam, ym, fo[0][3], s0)
                fb = fitg(xm - lam, yb, fo[0][3], s0)
                if fm is None or fb is None:
                    continue
                po, ro = fo; pm, rm = fm; pb, rb = fb
                kv = lambda s: 2.3548 * s / lam * CL       # Gaussian sigma (A) -> FWHM (km/s)
                if ro > 0.15 * po[2] or rm > 0.15 * pm[2] or abs(po[3] - pm[3]) / lam * CL > 3.0 or pm[2] < 0.03:
                    continue
                if not (abs(po[3]) < lam * 4 / CL and kv(po[4]) < 40):
                    continue
                rows.append((lam, po[2], kv(po[4]), kv(pm[4]), kv(pb[4]), pm[2]))
        a = np.array(rows) if rows else np.zeros((0, 6))
        res[star] = a
        if len(a) == 0:
            print(star, "no lines"); continue
        bo = np.sqrt(np.clip(a[:, 2] ** 2 - a[:, 3] ** 2, 0, None))
        bb = np.sqrt(np.clip(a[:, 4] ** 2 - a[:, 3] ** 2, 0, None))
        neg = np.mean(a[:, 2] < a[:, 3])
        q = lambda x: "{:5.2f} [{:5.2f} {:5.2f}]".format(*np.percentile(x, [50, 25, 75]))
        print("{:10s} {:4d} lines | FWHM obs {} model {} | broadening from obs {} (obs narrower than model: {:.0%}) "
              "| check: model*{} km/s gives {}".format(star, len(a), q(a[:, 2]), q(a[:, 3]), q(bo), neg, S["fwhm"], q(bb)))
        for lo, hi in ((0.05, 0.15), (0.15, 0.3), (0.3, 0.5)):
            k = (a[:, 1] >= lo) & (a[:, 1] < hi)
            if k.sum() > 5:
                print("     depth {:.2f}-{:.2f}: {:4d} lines, broadening {}".format(lo, hi, k.sum(), q(bo[k])))
    if arg.out:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, len(res), figsize=(4.2 * len(res), 3.6), squeeze=False)
        for x, (star, a) in zip(ax[0], res.items()):
            if len(a) == 0:
                continue
            bo = np.sqrt(np.clip(a[:, 2] ** 2 - a[:, 3] ** 2, 0, None))
            bb = np.sqrt(np.clip(a[:, 4] ** 2 - a[:, 3] ** 2, 0, None))
            bins = np.arange(0, 20.5, 0.5)
            x.hist(bo, bins, color="C0", alpha=0.7, label="observed")
            x.hist(bb, bins, histtype="step", color="k", label="check: model * {} km/s".format(C.STARS[star]["fwhm"]))
            x.axvline(np.median(bo), color="C0", ls="--"); x.axvline(C.STARS[star]["fwhm"], color="C3", ls=":", label="config fwhm")
            x.set_title("{}: {} lines, median {:.1f} km/s".format(star, len(a), np.median(bo)), fontsize=10)
            x.set_xlabel("extra broadening FWHM (km/s)")
        ax[0, 0].legend(fontsize=7)
        fig.tight_layout(); fig.savefig(arg.out, dpi=90)
        print("wrote", arg.out)


if __name__ == "__main__":
    main()
