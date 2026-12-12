"""Reduce Kitt Peak Mayall 4 m FTS archive spectra (SpArc, *_NormRes.fits) of one star to obs/STAR.npz.

usage: python -I agf_fts_reduce.py STAR OBJECT TEMPLATE FITS_DIR [options]
  STAR      output name (obs/STAR.npz) and log (obs/STAR_reduce.txt)
  OBJECT    the FITS OBJECT keyword to select (e.g. "alf Tau", "eps Eri")
  TEMPLATE  an existing obs star in its rest frame for the velocity cross-correlation (arcturus, sun)
  FITS_DIR  directory with the SpArc FITS files (untrusted download: run with python -I)
options: --fwhm KMS (common instrumental FWHM, default 6.0), --min-snr (per-pixel S/N from the scan difference,
  default 20), --max-sampling CM-1 (default 0.2: coarser spectra are skipped), --tmin (telluric transmission
  threshold, default 0.97), --wmin/--wmax A (default 9000 / 18170: the telluric model ends at 18177 A)

Per spectrum:
  1. forward and reverse scans averaged; white noise (per point, absolute) from their difference (MAD / sqrt 2);
     S/N is the 90th-percentile flux over that noise. Spectra with one scan get the median noise of the others.
  2. Gaussian apodization (FWHM 2 points, as the archive paper recommends some apodization of these unapodized
     data), vacuum wavenumber -> air wavelength (Morton 2000).
  3. tellurics: Kitt Peak transmission from the NSO solar atlas (obs/sun.npz "tell", observer frame), scaled to the
     spectrum's airmass (T ** X, X = 1.5 when the header has none) and compared with --tmin; masked pixels are
     widened by one resolution element. Tellurics are masked, not divided out: most spectra have no same-night
     standard, and the epochs' different stellar velocities fill each other's gaps in the co-add.
  4. continuum: 90th percentile of the usable flux in 3 A bins, interpolated; filter edges (continuum below 30% of
     its maximum) masked.
  5. velocity: cross-correlation of 1 - flux with the template (rest frame) on usable pixels; parabolic peak.
     Spectra whose CCF peak is below --min-cc (default 0.5) are rejected (no reliable velocity).
  6. broadened to the common instrumental FWHM (Gaussian, quadrature; the spectrum's own resolution is taken as two
     points), shifted to the rest frame and resampled to a common grid (uniform in ln lambda, 2.5e-6).
Co-add: weighted mean with weights (continuum / noise)^2 on usable pixels. Output keys as the other obs files
(wave, flux, ok, tell) plus sigma (per-pixel noise of the co-add, normalized flux) and nspec.
"""
import sys, os, glob, argparse
import numpy as np

CL = 299792.458
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "obs")
DLNL = 2.5e-6


def vac2air(w):
    s2 = (1e4 / w) ** 2
    n = 1 + 0.0000834254 + 0.02406147 / (130 - s2) + 0.00015998 / (38.9 - s2)
    return w / n


def gauss_kernel(sigma_pts):
    x = np.arange(-int(5 * sigma_pts) - 1, int(5 * sigma_pts) + 2)
    k = np.exp(-0.5 * (x / sigma_pts) ** 2)
    return k / k.sum()


def conv(y, k):
    n = len(k) // 2
    yp = np.concatenate([np.full(n, y[0]), y, np.full(n, y[-1])])
    return np.convolve(yp, k, "valid")


def read(fn):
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
    ap = argparse.ArgumentParser()
    ap.add_argument("star"); ap.add_argument("object"); ap.add_argument("template"); ap.add_argument("fitsdir")
    ap.add_argument("--fwhm", type=float, default=6.0)
    ap.add_argument("--min-snr", type=float, default=20.0)
    ap.add_argument("--max-sampling", type=float, default=0.2)
    ap.add_argument("--tmin", type=float, default=0.97)
    ap.add_argument("--wmin", type=float, default=9000.0)
    ap.add_argument("--wmax", type=float, default=18170.0)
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
    S = np.zeros(len(grid)); W = np.zeros(len(grid)); T = np.zeros(len(grid)); N = np.zeros(len(grid), int)
    log = []
    vgrid = np.arange(-150.0, 150.0, 0.25)
    for s in specs:
        if not np.isfinite(s["snr"]) or s["snr"] < arg.min_snr:
            log.append((s, None, "S/N {:.0f} < {:.0f}".format(s["snr"], arg.min_snr))); continue
        f = np.mean(s["scans"], 0)
        f = conv(f, gauss_kernel(2.0 / 2.3548))                 # apodization: Gaussian, FWHM 2 points
        w = vac2air(1e8 / s["sig"])[::-1]; f = f[::-1]
        X = s["airmass"] if s["airmass"] > 0.5 else 1.5
        T0 = np.interp(w, tw_tell, tt, left=0.0, right=0.0) ** X
        ok = (T0 >= arg.tmin) & (w >= arg.wmin) & (w <= arg.wmax) & np.isfinite(f)
        res_pts = max(1, int(round(2 * s["dsig"] / np.median(np.abs(np.diff(s["sig"]))))))
        ok &= ~(conv((~ok).astype(float), np.ones(2 * res_pts + 1) / (2 * res_pts + 1)) > 1e-6)
        cont = continuum(w, f, ok)
        if cont is None:
            log.append((s, None, "no usable pixels")); continue
        ok &= cont > 0.3 * np.max(conv(cont, np.ones(51) / 51))
        fn_ = f / cont
        ok &= (fn_ > 0.02) & (fn_ < 1.3)
        if ok.sum() < 500:
            log.append((s, None, "too few usable pixels ({})".format(ok.sum()))); continue
        v, cmax = ccf(w, fn_, ok, tw, tf, vgrid)
        if cmax < arg.min_cc:
            log.append((s, None, "velocity CCF peak {:.2f} < {:.2f} (v {:+.1f})".format(cmax, arg.min_cc, v))); continue
        # broaden to the common instrumental FWHM; own resolution ~ 2 points
        lnw = np.log(w)
        u = np.arange(lnw[0], lnw[-1], DLNL)
        fu = np.interp(u, lnw, fn_); oku = np.interp(u, lnw, ok.astype(float)) > 0.999
        tu = np.interp(u, lnw, T0); cu = np.interp(u, lnw, cont)
        own = 2 * s["dsig"] / np.median(s["sig"]) * CL
        extra = np.sqrt(max(arg.fwhm ** 2 - own ** 2, 0.0))
        if extra > 0:
            k = gauss_kernel(extra / CL / 2.3548 / DLNL)
            fu = conv(fu, k)
            oku &= ~(conv((~oku).astype(float), np.ones(len(k)) / len(k)) > 1e-6)
        rest = np.exp(u) / (1 + v / CL)
        fi = np.interp(grid, rest, fu, left=np.nan, right=np.nan)
        oi = np.interp(grid, rest, oku.astype(float), left=0, right=0) > 0.999
        ci = np.interp(grid, rest, cu, left=0, right=0)
        ti = np.interp(grid, rest, tu, left=0, right=0)
        wt = np.where(oi & np.isfinite(fi), (ci / s["noise"]) ** 2, 0.0)
        S += wt * np.nan_to_num(fi); W += wt; T += wt * ti; N += (wt > 0)
        log.append((s, dict(v=v, cc=cmax, own=own, extra=extra, usable=oku.mean(),
                            lo=float(np.exp(u[0])), hi=float(np.exp(u[-1]))), "used"))

    good = W > 0
    flux = np.where(good, S / np.maximum(W, 1e-300), 1.0)
    sigma = np.where(good, 1 / np.sqrt(np.maximum(W, 1e-300)), np.inf)
    tell = np.where(good, T / np.maximum(W, 1e-300), 0.0)
    ok = good & (flux > 0.02) & (flux < 1.3)
    os.makedirs(OUT, exist_ok=True)
    np.savez_compressed(os.path.join(OUT, arg.star + ".npz"), wave=grid, flux=flux.astype(np.float32), ok=ok,
                        tell=tell.astype(np.float32), sigma=sigma.astype(np.float32), nspec=N.astype(np.int16))
    with open(os.path.join(OUT, arg.star + "_reduce.txt"), "w") as fh:
        fh.write("# {} ({}), template {}, common FWHM {} km/s, tmin {}\n".format(arg.star, arg.object, arg.template,
                                                                               arg.fwhm, arg.tmin))
        fh.write("# file date airmass coadds sampling(cm-1) S/N v(km/s) ccmax own_fwhm(km/s) range(A) usable status\n")
        for s, r, st in log:
            if r:
                fh.write("{} {} {:.2f} {} {:.3f} {:.0f} {:+.2f} {:.3f} {:.1f} {:.0f}-{:.0f} {:.2f} {}\n".format(
                    s["file"], s["date"], s["airmass"], s["coadds"], s["dsig"], s["snr"], r["v"], r["cc"], r["own"],
                    r["lo"], r["hi"], r["usable"], st))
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
