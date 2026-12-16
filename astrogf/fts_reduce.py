"""Reduce Kitt Peak Mayall FTS archive spectra (SpArc, ``*_NormRes.fits``) of one star to ``obs/STAR.npz``.

Usage
-----
::

    python -I -m astrogf.fts_reduce STAR OBJECT TEMPLATE FITS_DIR [options]

- ``STAR``: output name (``obs/STAR.npz``) and log (``obs/STAR_reduce.txt``).
- ``OBJECT``: the FITS ``OBJECT`` keyword to select (e.g. ``"alf Tau"``, ``"eps Eri"``).
- ``TEMPLATE``: an existing obs star in its rest frame for the velocity cross-correlation (``arcturus``, ``sun``).
- ``FITS_DIR``: directory with the SpArc FITS files (untrusted download: run with ``python -I``).

Options: ``--fwhm`` (common instrumental FWHM, km/s, default 6.0), ``--min-snr`` (per-pixel S/N from the scan
difference, default 20), ``--max-sampling`` (cm-1, default 0.2: coarser spectra are skipped), ``--tmin``
(telluric transmission threshold for the first continuum, default 0.97), ``--tcut`` (corrected-pixel
transmission, default 0.90), ``--wmin`` / ``--wmax`` (Angstrom, default 9000 / 18170: the telluric model ends at
18177), ``--cont-bin`` (first-continuum bin, default 3 Angstrom), ``--min-cc`` (minimum CCF peak, default 0.5).
Needs ``obs/sun.npz`` (its telluric transmission).

Notes
-----
Per spectrum:

1. Forward and reverse scans averaged; white noise (per point) from their difference (MAD / sqrt 2); S/N is the
   90th-percentile flux over that noise. Spectra with one scan get the median noise of the others.
2. Gaussian apodization (FWHM 2 points), vacuum wavenumber to air wavelength (Morton 2000).
3. Tellurics: the Kitt Peak transmission from the NSO solar atlas, smoothed to the common FWHM and raised to a
   power fitted per spectrum (airmass, humidity), is divided out; pixels where the corrected transmission is
   below ``--tcut`` are masked.
4. Continuum: first the 90th percentile of the usable flux in bins; then, iterated with the co-add, a smooth
   (5 Angstrom bins) ratio of each spectrum to the co-add, so all spectra share one continuum; filter edges
   masked.
5. Velocity: cross-correlation of 1 - flux with the template on usable pixels; parabolic peak. Spectra whose
   CCF peak is below ``--min-cc`` are rejected.
6. Broadened to the common instrumental FWHM, shifted to the rest frame and resampled to a common grid
   (uniform in ln lambda, 2.5e-6).
7. Four iterations of: co-add, telluric power, continuum, 5-sigma clipping against the co-add.

Co-add: weighted mean with weights (continuum x transmission / noise)**2 on usable pixels, tapered to zero over
~2 FWHM towards each spectrum's mask edges; final normalization by a smooth upper envelope (95th percentile in
4 Angstrom bins). Output keys as the other obs files (``wave``, ``flux``, ``ok``, ``tell``) plus ``sigma``
(per-pixel noise of the normalized co-add) and ``nspec``.
"""
import sys, os, glob, argparse
import numpy as np

CL = 299792.458
HERE = os.environ.get("AGF_ROOT", os.getcwd())
OUT = os.path.join(HERE, "obs")
DLNL = 2.5e-6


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


def gauss_kernel(sigma_pts):
    """Normalized Gaussian kernel.

    Parameters
    ----------
    sigma_pts : float
        Sigma in pixels.

    Returns
    -------
    numpy.ndarray
    """
    x = np.arange(-int(5 * sigma_pts) - 1, int(5 * sigma_pts) + 2)
    k = np.exp(-0.5 * (x / sigma_pts) ** 2)
    return k / k.sum()


def conv(y, k):
    """Convolve with edge padding (constant end values).

    Parameters
    ----------
    y : numpy.ndarray
        Spectrum.
    k : numpy.ndarray
        Kernel (odd length).

    Returns
    -------
    numpy.ndarray
        Same length as `y`.
    """
    n = len(k) // 2
    yp = np.concatenate([np.full(n, y[0]), y, np.full(n, y[-1])])
    return np.convolve(yp, k, "valid")


def read(fn):
    """Read one SpArc ``*_NormRes.fits`` spectrum.

    Parameters
    ----------
    fn : str

    Returns
    -------
    dict
        ``obj``, ``date``, wavenumbers ``sig`` (cm-1, vacuum), sampling ``dsig``, the scans, ``airmass``,
        ``coadds`` and ``file``.
    """
    from astropy.io import fits
    import warnings
    warnings.filterwarnings("ignore")
    with fits.open(fn, memmap=False) as h:
        h0 = h[0].header
        ext = [x for x in h[1:] if x.data is not None and x.data.ndim == 1]
        d = ext[0].header
        n = int(d["NAXIS1"])
        sig = float(d["CRVAL1"]) + float(d["CDELT1"]) * np.arange(n)
        scans = [np.asarray(x.data, float) for x in ext[:2]]
        return dict(obj=str(h0.get("OBJECT", "")).strip(), date=str(h0.get("DATE-OBS", "")), sig=sig,
                    dsig=float(d["CDELT1"]), scans=scans, airmass=float(d.get("AIRMASS", 0) or 0),
                    coadds=h0.get("COADDS"), file=os.path.basename(fn))


def continuum(w, f, ok, binw=3.0):
    """First continuum: 90th percentile of the usable flux in bins, interpolated.

    Parameters
    ----------
    w, f : numpy.ndarray
        Wavelength and flux.
    ok : numpy.ndarray
        Usable pixels.
    binw : float, optional
        Bin width (Angstrom); a bin needs >= 20 usable points.

    Returns
    -------
    numpy.ndarray or None
        Continuum, or None with fewer than 3 bins.
    """
    edges = np.arange(w[0], w[-1] + binw, binw)
    cx, cy = [], []
    for a, b in zip(edges[:-1], edges[1:]):
        m = ok & (w >= a) & (w < b)
        if m.sum() >= 20:
            cx.append(0.5 * (a + b)); cy.append(np.percentile(f[m], 90))
    if len(cx) < 3:
        return None
    return np.interp(w, cx, cy)


def ccf(w, f, ok, tw, tf, vgrid):
    """Velocity by cross-correlation with a rest-frame template.

    Parameters
    ----------
    w, f, ok : numpy.ndarray
        Spectrum (normalized) and usable mask.
    tw, tf : numpy.ndarray
        Template wavelength and flux.
    vgrid : numpy.ndarray
        Velocities (km/s).

    Returns
    -------
    v : float
        Velocity at the parabolic peak (km/s).
    ccmax : float
        Peak correlation.
    """
    m = ok & (w > tw[0]) & (w < tw[-1])
    x = 1 - f[m]; x = x - x.mean()
    cc = []
    for v in vgrid:
        t = 1 - np.interp(w[m] / (1 + v / CL), tw, tf)
        t = t - t.mean()
        cc.append(np.sum(x * t) / np.sqrt(np.sum(x * x) * np.sum(t * t)))
    cc = np.array(cc)
    i = int(np.argmax(cc))
    if 0 < i < len(cc) - 1:
        a, b, c = cc[i - 1], cc[i], cc[i + 1]
        di = 0.5 * (a - c) / (a - 2 * b + c) if (a - 2 * b + c) != 0 else 0.0
    else:
        di = 0.0
    return vgrid[i] + di * (vgrid[1] - vgrid[0]), cc[i]


def main():
    """Command-line entry point (``python -I -m astrogf.fts_reduce``); see the module docstring."""
    ap = argparse.ArgumentParser()
    ap.add_argument("star"); ap.add_argument("object"); ap.add_argument("template"); ap.add_argument("fitsdir")
    ap.add_argument("--fwhm", type=float, default=6.0)
    ap.add_argument("--min-snr", type=float, default=20.0)
    ap.add_argument("--max-sampling", type=float, default=0.2)
    ap.add_argument("--tmin", type=float, default=0.97, help="transmission above which pixels set the first continuum "
                                                             "and velocity")
    ap.add_argument("--tcut", type=float, default=0.90, help="corrected pixels need (smoothed) transmission >= this")
    ap.add_argument("--wmin", type=float, default=9000.0)
    ap.add_argument("--wmax", type=float, default=18170.0)
    ap.add_argument("--cont-bin", type=float, default=3.0, help="first-continuum bin (A); needs >= 20 usable points "
                    "per bin, so coarsely sampled spectra need wider bins")
    ap.add_argument("--min-cc", type=float, default=0.5, help="reject spectra whose velocity CCF peak is lower")
    arg = ap.parse_args()

    sun = np.load(os.path.join(OUT, "sun.npz"))
    tw_tell, tt = sun["wave"], sun["tell"].astype(float)
    tpl = np.load(os.path.join(OUT, arg.template + ".npz"))
    tok = tpl["ok"]
    tw, tf = tpl["wave"][tok], tpl["flux"][tok].astype(float)

    specs = []
    for fn in sorted(glob.glob(os.path.join(arg.fitsdir, "*.fits"))):
        try:
            s = read(fn)
        except Exception as e:                                  # malformed file: skip, report
            print("skip (unreadable)", os.path.basename(fn), type(e).__name__); continue
        if s["obj"] != arg.object:
            continue
        w_lo, w_hi = 1e8 / s["sig"][-1], 1e8 / s["sig"][0]
        if s["dsig"] > arg.max_sampling or w_hi < arg.wmin or w_lo > arg.wmax:
            continue
        specs.append(s)
    noise_med = []
    for s in specs:
        if len(s["scans"]) == 2:
            dd = s["scans"][0] - s["scans"][1]
            s["noise"] = 1.4826 * np.median(np.abs(dd - np.median(dd))) / np.sqrt(2) / np.sqrt(2)  # of the mean
            noise_med.append(s["noise"] / np.percentile(np.mean(s["scans"], 0), 90))
    for s in specs:
        f = np.mean(s["scans"], 0)
        if "noise" not in s:
            s["noise"] = np.median(noise_med) * np.percentile(f, 90) if noise_med else np.nan
        s["snr"] = np.percentile(f, 90) / s["noise"]

    grid = np.exp(np.arange(np.log(arg.wmin), np.log(arg.wmax), DLNL))
    log, eps = [], []
    vgrid = np.arange(-150.0, 150.0, 0.25)
    for s in specs:
        if not np.isfinite(s["snr"]) or s["snr"] < arg.min_snr:
            log.append((s, None, "S/N {:.0f} < {:.0f}".format(s["snr"], arg.min_snr))); continue
        f = np.mean(s["scans"], 0)
        f = conv(f, gauss_kernel(2.0 / 2.3548))                 # apodization: Gaussian, FWHM 2 points
        w = vac2air(1e8 / s["sig"])[::-1]; f = f[::-1]
        X = s["airmass"] if s["airmass"] > 0.5 else 1.5
        T0 = np.interp(w, tw_tell, tt, left=0.0, right=0.0) ** X
        inr = (w >= arg.wmin) & (w <= arg.wmax) & np.isfinite(f) & (np.interp(w, tw_tell, tt, left=-1, right=-1) >= 0)
        ok = inr & (T0 >= arg.tmin)
        cont = continuum(w, f, ok, arg.cont_bin)
        if cont is None:
            log.append((s, None, "no usable pixels")); continue
        edge = cont > 0.3 * np.max(conv(cont, np.ones(51) / 51))   # filter edges
        ok &= edge & (f / cont > 0.02) & (f / cont < 1.3)
        if ok.sum() < 500:
            log.append((s, None, "too few usable pixels ({})".format(ok.sum()))); continue
        v, cmax = ccf(w, f / cont, ok, tw, tf, vgrid)
        if cmax < arg.min_cc:
            log.append((s, None, "velocity CCF peak {:.2f} < {:.2f} (v {:+.1f})".format(cmax, arg.min_cc, v))); continue
        # uniform ln-lambda grid (observer frame), broadened to the common instrumental FWHM; the telluric
        # transmission (atlas resolution, zenith-ish) is broadened to the full FWHM
        lnw = np.log(w)
        u = np.arange(lnw[0], lnw[-1], DLNL)
        fu = np.interp(u, lnw, f)
        base = np.interp(u, lnw, (inr & edge).astype(float)) > 0.999
        own = 2 * s["dsig"] / np.median(s["sig"]) * CL
        extra = np.sqrt(max(arg.fwhm ** 2 - own ** 2, 0.0))
        if extra > 0:
            k = gauss_kernel(extra / CL / 2.3548 / DLNL)
            fu = conv(fu, k)
            base &= ~(conv((~base).astype(float), np.ones(len(k)) / len(k)) > 1e-6)
        tu = np.clip(np.interp(np.exp(u), tw_tell, tt, left=1.0, right=1.0), 1e-3, 1.0)
        tu = np.clip(conv(tu, gauss_kernel(arg.fwhm / CL / 2.3548 / DLNL)), 1e-3, 1.0)
        eps.append(dict(s=s, u=u, x=np.exp(u), rest=np.exp(u) / (1 + v / CL), f=fu, base=base, tb=tu, a=X,
                        cont=np.interp(u, lnw, cont), v=v, cc=cmax, own=own, extra=extra))
    if not eps:
        sys.exit("no usable spectra")

    def smooth_cont(x, r, ok, binw=5.0):
        """robust smooth curve through r(x): median in binw bins (>= 30% usable), interpolated, 3-bin running mean"""
        edges = np.arange(x[0], x[-1] + binw, binw)
        cx, cy = [], []
        for a, b in zip(edges[:-1], edges[1:]):
            i0, i1 = np.searchsorted(x, [a, b])
            m = ok[i0:i1]
            if i1 - i0 > 10 and m.mean() >= 0.3:
                cx.append(0.5 * (a + b)); cy.append(np.median(r[i0:i1][m]))
        if len(cx) < 2:
            return None
        cy = np.array(cy)
        if len(cy) >= 3:
            cy = np.concatenate([cy[:1], (cy[:-2] + cy[1:-1] + cy[2:]) / 3, cy[-1:]])
        return np.interp(x, cx, cy)

    def coadd():
        S = np.zeros(len(grid)); W = np.zeros(len(grid)); T = np.zeros(len(grid)); N = np.zeros(len(grid), int)
        for e in eps:
            tc = e["tb"] ** e["a"]
            g = e["f"] / (e["cont"] * tc)
            use = e["base"] & (tc >= arg.tcut) & np.isfinite(g) & (g > 0.02) & (g < 1.4)
            # taper the weight to zero over ~2 FWHM towards every mask edge, so a spectrum entering or leaving the
            # average (with its own small continuum / telluric residual) leaves no step in the co-add
            nt = 2 * max(1, int(round(arg.fwhm / CL / DLNL))) + 1                   # odd: same-length convolution
            tap = np.where(use, conv(use.astype(float), np.ones(nt) / nt), 0.0) ** 2
            wt_o = np.where(use, tap * (e["cont"] * tc / e["s"]["noise"]) ** 2, 0.0)
            gi = np.interp(grid, e["rest"], g, left=np.nan, right=np.nan)
            wi = np.interp(grid, e["rest"], wt_o, left=0, right=0)
            oi = np.interp(grid, e["rest"], use.astype(float), left=0, right=0) > 0.999
            wi = np.where(oi & np.isfinite(gi), wi, 0.0)
            if "clip" in e and e["clip"].any():                 # clipped pixels: widened and tapered as well
                box = np.ones(nt) / nt
                keep = ~(conv(e["clip"].astype(float), box) > 1e-6)
                wi = np.where(keep, wi * conv(keep.astype(float), box) ** 2, 0.0)
            e["gi"], e["wi"] = gi, wi
            S += wi * np.nan_to_num(gi); W += wi; T += wi * np.interp(grid, e["rest"], tc); N += (wi > 0)
        F = np.where(W > 0, S / np.maximum(W, 1e-300), np.nan)
        return F, W, T, N

    for it in range(4):
        F, W, T, N = coadd()
        for e in eps:
            Fo = np.interp(e["rest"], grid, np.nan_to_num(F, nan=0.0), left=0, right=0)
            Wo = np.interp(e["rest"], grid, W, left=0, right=0)
            good = e["base"] & (Fo > 0.3) & (Wo > 0)
            # telluric strength: power of the transmission, fitted where tellurics matter
            tm = good & (e["tb"] < 0.995) & (e["tb"] > 0.3)
            if tm.sum() > 200:
                pa = np.arange(0.2, 4.01, 0.05)
                chi = [np.sum((e["f"][tm] - e["cont"][tm] * Fo[tm] * e["tb"][tm] ** a) ** 2) for a in pa]
                e["a"] = float(pa[int(np.argmin(chi))])
            # continuum: smooth ratio of the spectrum to the co-add (shared continuum: no steps in the co-add)
            tc = e["tb"] ** e["a"]
            sel = good & (tc >= arg.tcut) & (Fo > 0.7)
            c = smooth_cont(e["x"], e["f"] / np.maximum(Fo * tc, 1e-3), sel)
            if c is not None:
                e["cont"] = c
        # outliers (residual tellurics, spikes): |deviation| > 5 sigma and > 0.03 from the co-add of the others
        F, W, T, N = coadd()
        for e in eps:
            sg = 1 / np.sqrt(np.maximum(e["wi"], 1e-300))
            d = e["gi"] - F
            e["clip"] = (e["wi"] > 0) & (N > 1) & (np.abs(d) > 5 * sg) & (np.abs(d) > 0.03)
    F, W, T, N = coadd()
    good = W > 0
    # final normalization: smooth upper envelope (95th percentile in 4 A bins, 5-bin running median)
    cx, cy = [], []
    for a in np.arange(grid[0], grid[-1], 4.0):
        i0, i1 = np.searchsorted(grid, [a, a + 4.0])
        m = good[i0:i1]
        if m.sum() > 20:
            cx.append(a + 2.0); cy.append(np.percentile(F[i0:i1][m], 95))
    cy = np.array(cy)
    cy = np.array([np.median(cy[max(0, k - 2):k + 3]) for k in range(len(cy))])
    env = np.interp(grid, cx, cy)
    flux = np.where(good, F / env, 1.0)
    sigma = np.where(good, 1 / np.sqrt(np.maximum(W, 1e-300)) / env, np.inf)
    tell = np.where(good, T / np.maximum(W, 1e-300), 0.0)
    ok = good & (flux > 0.02) & (flux < 1.3)
    for e in eps:
        log.append((e["s"], dict(v=e["v"], cc=e["cc"], own=e["own"], extra=e["extra"], a=e["a"],
                                 usable=float((e["wi"] > 0).sum()) / max(1, ((grid >= e["rest"][0]) & (grid <= e["rest"][-1])).sum()),
                                 nclip=int(e["clip"].sum()), lo=float(e["x"][0]), hi=float(e["x"][-1])), "used"))
    os.makedirs(OUT, exist_ok=True)
    np.savez_compressed(os.path.join(OUT, arg.star + ".npz"), wave=grid, flux=flux.astype(np.float32), ok=ok,
                        tell=tell.astype(np.float32), sigma=sigma.astype(np.float32), nspec=N.astype(np.int16))
    with open(os.path.join(OUT, arg.star + "_reduce.txt"), "w") as fh:
        fh.write("# {} ({}), template {}, common FWHM {} km/s, telluric cut (corrected transmission) {}\n".format(
            arg.star, arg.object, arg.template, arg.fwhm, arg.tcut))
        fh.write("# file date airmass coadds sampling(cm-1) S/N v(km/s) ccmax own_fwhm(km/s) range(A) usable "
                 "telluric_power clipped status\n")
        for s, r, st in log:
            if r:
                fh.write("{} {} {:.2f} {} {:.3f} {:.0f} {:+.2f} {:.3f} {:.1f} {:.0f}-{:.0f} {:.2f} {:.2f} {} {}\n".format(
                    s["file"], s["date"], s["airmass"], s["coadds"], s["dsig"], s["snr"], r["v"], r["cc"], r["own"],
                    r["lo"], r["hi"], r["usable"], r["a"], r["nclip"], st))
            else:
                fh.write("{} {} {:.2f} {} {:.3f} {:.0f} - - - - - {}\n".format(
                    s["file"], s["date"], s["airmass"], s["coadds"], s["dsig"], s["snr"], st))
    print(open(os.path.join(OUT, arg.star + "_reduce.txt")).read())
    for a, b in [(9000, 11300), (11300, 13500), (13500, 15000), (15000, 17000), (17000, 18170)]:
        m = (grid >= a) & (grid < b)
        if ok[m].any():
            print("  {:5d}-{:5d}: usable {:5.1%}  median S/N per pixel {:5.0f}  spectra per pixel {:.1f}".format(
                a, b, ok[m].mean(), np.median(1 / sigma[m][ok[m]]), N[m][ok[m]].mean()))
        else:
            print("  {:5d}-{:5d}: no data".format(a, b))
    print("wrote", os.path.join(OUT, arg.star + ".npz"))


if __name__ == "__main__":
    main()
