"""Prepare the atlas spectra (Sun, Arcturus) as compact npz files: ``obs/STAR.npz``.

Run locally, where the atlases are, then copy ``obs/`` to the cluster.

Usage
-----
::

    python -I -m astrogf.obs arcturus ARCTURUS_DIR      # dir with atlas/ab*. (python -m astrogf.download arcturus)
    python -I -m astrogf.obs sun NSO_DIR [NSO_DIR ...]   # dirs with NSO ph*/wn* files

Outputs
-------
``AGF_ROOT/obs/STAR.npz``: ``wave`` (Angstrom, in the synthesis frame: air, star at rest up to a small residual
velocity), ``flux`` (roughly normalized; the solver fits a linear continuum per chunk), ``ok`` (usable pixel),
``tell`` (telluric transmission).

Notes
-----
- Arcturus (Hinkle+1995, vacuum wavenumbers): summer and winter spectra of every page averaged on one grid (see
  :func:`arcturus`), with the per-block / per-season corrections of :mod:`astrogf.atlasvel`, then
  model_air (1 + V0/c) = atlas with V0 = 82.0 km/s, i.e. wave = atlas / (1 + V0/c).
- Sun (NSO disk-centre atlases, vacuum wavenumbers): vacuum to air with the IAU (Morton 2000) formula; the solar
  residual velocity (gravitational redshift minus convective blueshift) is left to the fitted velocity (prior
  ``STARS`` ``vsys``).
"""
import sys, os, glob
import numpy as np

CL = 299792.458
V0_ARC = 82.0
TMIN = {"arcturus": 0.95, "sun": 0.97}
OUT = os.path.join(os.environ.get("AGF_ROOT", os.getcwd()), "obs")    # AGF_ROOT/obs (as config.OBSDIR)


def vac2air(w):
    """Vacuum to air wavelengths (IAU, Morton 2000).

    Parameters
    ----------
    w : numpy.ndarray
        Vacuum wavelengths (Angstrom).

    Returns
    -------
    numpy.ndarray
        Air wavelengths (Angstrom).
    """
    s2 = (1e4 / w) ** 2
    n = 1 + 0.0000834254 + 0.02406147 / (130 - s2) + 0.00015998 / (38.9 - s2)
    return w / n


def _box(y, n):
    k = np.ones(n) / n
    yp = np.concatenate([np.full(n // 2, y[0]), y, np.full(n // 2, y[-1])])
    return np.convolve(yp, k, "valid")


def arcturus(d, dlnl=2.0e-6, trim=0.5, ntap=7, maxdiff=0.04):
    """Merge the Hinkle+1995 Arcturus atlas pages onto one ln-lambda grid.

    Each page and season (summer, winter; telluric-corrected) gets the per-block velocity correction of
    :mod:`astrogf.atlasvel`, loses its edges (`trim` cm-1) and is usable where T > ``TMIN`` and 0.02 < flux < 1.15.
    Contributions are weighted by T**2, tapered to zero over `ntap` pixels towards every mask or page edge. Where
    the contributions disagree (abs(summer - winter) > `maxdiff`) the pixel is masked: a telluric residual in one
    season.

    Parameters
    ----------
    d : str
        Directory with ``atlas/ab*.`` pages.
    dlnl : float, optional
        Grid step in ln lambda.
    trim : float, optional
        Page edges dropped (cm-1).
    ntap : int, optional
        Taper length (pixels).
    maxdiff : float, optional
        Summer-winter disagreement that masks a pixel.

    Returns
    -------
    wave, flux, ok, tell : numpy.ndarray
        Air wavelength (rest frame), normalized flux, usable mask, telluric transmission.
    """
    from .atlasvel import sigfac
    segs = []
    for f in sorted(glob.glob(os.path.join(d, "atlas", "ab*."))):
        s0 = float(f.split("ab")[-1][:-1])
        if s0 < 5500 or s0 > 10900:
            continue
        a = np.loadtxt(f)
        for ses, (io, it, ir) in dict(summer=(1, 2, 3), winter=(4, 5, 6)).items():
            sig = a[:, 0] * sigfac(s0, ses)
            inner = (a[:, 0] > a[:, 0].min() + trim) & (a[:, 0] < a[:, 0].max() - trim)
            ok = inner & (a[:, it] > TMIN["arcturus"]) & (a[:, ir] > 0.02) & (a[:, ir] < 1.15)
            w = 1e8 / sig / (1 + V0_ARC / CL)
            o = np.argsort(w)
            segs.append((w[o], a[o, ir], ok[o], a[o, it]))
    lo = min(x[0][0] for x in segs); hi = max(x[0][-1] for x in segs)
    grid = np.exp(np.arange(np.log(lo), np.log(hi), dlnl))
    S = np.zeros(len(grid)); W = np.zeros(len(grid)); T = np.zeros(len(grid)); TW = np.zeros(len(grid))
    parts = []
    for w, fl, ok, t in segs:
        i0, i1 = np.searchsorted(grid, [w[0], w[-1]])
        g = grid[i0:i1]
        if len(g) < 2 * ntap:
            continue
        fi = np.interp(g, w, fl); ti = np.interp(g, w, t)
        oi = np.interp(g, w, ok.astype(float)) > 0.999
        tap = np.where(oi, _box(oi.astype(float), ntap), 0.0) ** 2
        wi = tap * np.clip(ti, 0, 1) ** 2
        S[i0:i1] += wi * fi; W[i0:i1] += wi
        T[i0:i1] += ti; TW[i0:i1] += 1
        parts.append((i0, i1, fi, wi))
    F = np.where(W > 0, S / np.maximum(W, 1e-300), 1.0)
    # disagreement between contributions (summer vs winter, page overlaps)
    dev = np.zeros(len(grid)); ncon = np.zeros(len(grid), int)
    for i0, i1, fi, wi in parts:
        u = wi > 0.05
        dd = np.where(u, np.abs(_box(np.where(u, fi - F[i0:i1], 0.0), 5)), 0.0)
        dev[i0:i1] = np.maximum(dev[i0:i1], dd); ncon[i0:i1] += u
    bad = (ncon >= 2) & (dev > maxdiff / 2)
    bad = _box(bad.astype(float), ntap) > 0
    ok = (W > 0.05) & ~bad & (F > 0.02) & (F < 1.15)
    # the atlas's deleted stretches (water bands, H-band gaps) end in near-zero pixels that pass the cuts above:
    # drop 4 pixels next to every no-data gap (F filled with 1.0) and usable runs shorter than 10 pixels
    ok &= ~(_box((W <= 0).astype(float), 9) > 0)       # +-4 pixels (odd width keeps the length)
    d = np.diff(np.r_[0, ok.astype(int), 0]); st, en = np.where(d == 1)[0], np.where(d == -1)[0]
    for a, b in zip(st, en):
        if b - a < 10:
            ok[a:b] = False
    tell =np.where(TW > 0, T / np.maximum(TW, 1), 0.0)
    print("arcturus: {} grid points, usable {:.1%}, {:.1%} with both seasons, {:.2%} masked for summer/winter "
          "disagreement > {}".format(len(grid), ok.mean(), (ncon >= 2).mean(), bad.mean(), maxdiff))
    return grid, F, ok, tell


def _read_nso(f):
    rows = [l.split() for l in open(f)]
    hdr = None
    if len(rows[0]) == 3:
        hdr, rows = np.array(rows[0], float), rows[1:]
    a = np.array([r[:4] for r in rows if len(r) >= 4], float)
    return hdr, a


def sun(dirs):
    """Read and merge the NSO disk-centre atlases.

    Parameters
    ----------
    dirs : list of str
        Directories with NSO ``ph*`` / ``wn*`` files.

    Returns
    -------
    wave, flux, ok, tell : numpy.ndarray
        Concatenated (unsorted) air wavelength, normalized intensity, usable mask, telluric transmission.
        Interpolated stretches of photatl (runs of zero second difference) are masked.
    """
    W, F, OK, T = [], [], [], []
    for d in dirs:
        for f in sorted(glob.glob(os.path.join(d, "ph*")) + glob.glob(os.path.join(d, "wn*"))):
            name = os.path.basename(f)
            s0 = float(name[2:])
            hdr, a = _read_nso(f)
            sig, sol, atm = a[:, 0], a[:, 1], a[:, 2]
            main = (sig >= s0) & (sig < s0 + 25.0)            # drop the 2 cm-1 overlaps
            if hdr is not None:
                csol, catm = hdr[0], hdr[1]
            else:
                csol, catm = np.percentile(sol[sol > 0], 95), np.percentile(atm[atm > 0], 95)
            fl, tt = sol / csol, atm / catm
            ok = main & (sol > 0) & (tt > TMIN["sun"]) & (fl > 0.02) & (fl < 1.3)
            # photatl: where the solar component was undetermined it is a linear interpolation -> mask runs of
            # >= 8 points with ~zero second difference
            d2 = np.abs(np.diff(sol, 2)) < 1e-6 * max(np.median(np.abs(sol)), 1e-30)
            lin = np.zeros(len(sol), bool)
            run = 0
            for i, v in enumerate(d2):
                run = run + 1 if v else 0
                if run >= 8:
                    lin[i - run + 1:i + 3] = True
            ok &= ~lin
            wv = vac2air(1e8 / sig)
            W.append(wv[main]); F.append(fl[main]); OK.append(ok[main]); T.append(tt[main])
    return [np.concatenate(x) for x in (W, F, OK, T)]


def main():
    """Command-line entry point (``python -I -m astrogf.obs``); see the module docstring."""
    star = sys.argv[1]
    w, f, ok, t = arcturus(sys.argv[2]) if star == "arcturus" else sun(sys.argv[2:])
    o = np.argsort(w, kind="stable")
    w, f, ok, t = w[o], f[o], ok[o], t[o]
    if star == "sun":
        # merged photatl + niratl: next to NSO missing values (flux <= 0) the edge pixels ramp from ~0, and where the
        # two atlases overlap and disagree the sorted merge zig-zags point by point. Drop +-4 pixels around missing
        # values, +-2 pixels around spikes (|flux - 5-point median| > 0.05) and usable runs shorter than 10 pixels.
        from scipy.ndimage import median_filter, binary_dilation
        ok &= ~binary_dilation(f <= 0, np.ones(9, bool))
        ok &= ~binary_dilation(np.abs(f - median_filter(f, 5, mode="nearest")) > 0.05, np.ones(5, bool))
        d = np.diff(np.r_[0, ok.astype(int), 0]); st, en = np.where(d == 1)[0], np.where(d == -1)[0]
        for a, b in zip(st, en):
            if b - a < 10:
                ok[a:b] = False
    os.makedirs(OUT, exist_ok=True)
    np.savez_compressed(os.path.join(OUT, star + ".npz"), wave=w, flux=f.astype(np.float32), ok=ok,
                        tell=t.astype(np.float32))
    print(star, len(w), "points", "{:.1f}-{:.1f} A".format(w[0], w[-1]), "usable {:.1%}".format(ok.mean()))


if __name__ == "__main__":
    main()
