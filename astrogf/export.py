"""Export the prepared spectra (obs/STAR.npz) as gzipped FITS tables for distribution.

Usage
-----
::

    python -m astrogf.export [STAR ...] [--obs DIR] [--out DIR]

Default: the four stars of ``SRC``, ``obs/`` to ``spectra/``.

Outputs
-------
``OUT/astrogf_STAR.fits.gz``: a primary HDU with the provenance header and one binary table ``SPECTRUM``:

=========  ==================================================================================================
``WAVE``   air wavelength (Angstrom) in the star's rest frame (residual per-region velocities below 1 km/s)
``FLUX``   normalized flux (Sun: disk-centre intensity; stars: flux); NaN where there are no data
``MASK``   1 = usable pixel (telluric, gap and artefact masks; 2-5 pixel islands between masked regions removed)
``TELL``   telluric transmission at the pixel (Sun: NSO model; Arcturus: atlas mean of the seasons; Aldebaran
           and eps Eri: the corrected transmission of the co-add, 0 where nothing was co-added)
``SIGMA``  per-pixel 1-sigma noise of the normalized flux (co-adds; NaN where unknown / for the atlases)
``NSPEC``  number of spectra co-added at the pixel (co-adds; 0 for the atlases)
=========  ==================================================================================================
"""
import os, argparse, subprocess
import numpy as np

SRC = {
    "sun": dict(
        OBJECT="Sun", ORIGIN="NSO/KPNO FTS solar atlases (disk centre)",
        REF1="Livingston & Wallace 1991, NSO Tech. Rep. 91-001 (niratl)",
        REF2="Wallace, Hinkle & Livingston 1998/2007 (photatl)",
        FRAME="air, solar rest frame up to grav. redshift - convective shift",
        QUANT="disk-centre intensity / continuum (mu = 1)"),
    "arcturus": dict(
        OBJECT="Arcturus", ORIGIN="Hinkle, Wallace, Livingston & Ayres 1995 IR atlas (KPNO FTS, via NOIRLab)",
        REF1="Hinkle, Wallace, Livingston & Ayres 1995, PASP 107, 1042",
        REF2="summer + winter telluric-corrected spectra averaged; V0 = 82.0 km/s",
        FRAME="air, rest frame (V0 82.0 km/s removed, per-block season velocities)",
        QUANT="flux / continuum"),
    "aldebaran": dict(
        OBJECT="Aldebaran (alf Tau)", ORIGIN="Kitt Peak Mayall FTS archive (SpArc), co-added",
        REF1="SpArc archive, https://sparc.sca.iu.edu",
        REF2="astrogf.fts_reduce co-add; spectra in astrogf_aldebaran_reduce.txt",
        FRAME="air, rest frame (cross-correlation against Arcturus)",
        QUANT="flux / continuum (telluric-corrected)"),
    "epseri": dict(
        OBJECT="eps Eri", ORIGIN="Kitt Peak Mayall FTS archive (SpArc), co-added",
        REF1="SpArc archive, https://sparc.sca.iu.edu",
        REF2="astrogf.fts_reduce co-add; spectra in astrogf_epseri_reduce.txt",
        FRAME="air, rest frame (cross-correlation against the Sun)",
        QUANT="flux / continuum (telluric-corrected)"),
}


def clean_mask(ok, minrun):
    """Drop usable runs shorter than `minrun` pixels.

    Parameters
    ----------
    ok : numpy.ndarray
        Usable-pixel mask.
    minrun : int
        Minimum run length.

    Returns
    -------
    numpy.ndarray
        Cleaned boolean mask.
    """
    ok = ok.astype(bool).copy()
    d = np.diff(np.concatenate([[0], ok.astype(int), [0]]))
    for a, b in zip(np.where(d == 1)[0], np.where(d == -1)[0]):
        if b - a < minrun:
            ok[a:b] = False
    return ok


def export(star, obsdir, outdir, version):
    """Write one star's prepared spectrum as a gzipped FITS table.

    Parameters
    ----------
    star : str
        Star (a key of ``SRC``).
    obsdir : str
        Directory with ``STAR.npz`` (and ``STAR_reduce.txt``, copied along).
    outdir : str
        Output directory: ``astrogf_STAR.fits.gz``.
    version : str
        Written to the ``CREATOR`` keyword.
    """
    from astropy.io import fits
    from . import config as C
    o = np.load(os.path.join(obsdir, star + ".npz"))
    w, f, ok, t = o["wave"], o["flux"].astype(np.float32), o["ok"], o["tell"].astype(np.float32)
    n = len(w)
    nodata = (f == 1.0) & ~ok                      # the prepared files fill pixels without data with exactly 1
    f = np.where(nodata, np.nan, f).astype(np.float32)
    sig = o["sigma"].astype(np.float32) if "sigma" in o else np.full(n, np.nan, np.float32)
    sig = np.where(np.isfinite(sig), sig, np.nan).astype(np.float32)
    nsp = o["nspec"].astype(np.int16) if "nspec" in o else np.zeros(n, np.int16)
    mask = clean_mask(ok, C.OBS_MINRUN).astype(np.uint8)
    cols = [fits.Column("WAVE", "D", "Angstrom", array=w), fits.Column("FLUX", "E", array=f),
            fits.Column("MASK", "B", array=mask), fits.Column("TELL", "E", array=t),
            fits.Column("SIGMA", "E", array=sig), fits.Column("NSPEC", "I", array=nsp)]
    tab = fits.BinTableHDU.from_columns(cols, name="SPECTRUM")
    s = SRC[star]
    ph = fits.PrimaryHDU()
    h = ph.header
    h["OBJECT"] = s["OBJECT"]
    h["ORIGIN"] = (s["ORIGIN"][:68], "source of the data")
    h["REF1"] = s["REF1"][:68]; h["REF2"] = s["REF2"][:68]
    h["QUANTITY"] = s["QUANT"][:68]
    h["WAVEFRAM"] = (s["FRAME"][:60], "wavelength frame")
    h["AIRORVAC"] = ("air", "wavelengths in air (IAU / Morton 2000)")
    h["WAVEMIN"] = (round(float(w[0]), 3), "A"); h["WAVEMAX"] = (round(float(w[-1]), 3), "A")
    h["NPIX"] = n
    h["NUSABLE"] = (int(mask.sum()), "pixels with MASK = 1")
    h["CREATOR"] = ("astrogf " + version, "https://github.com/dnidever/astrogf")
    h["DATE"] = __import__("datetime").date.today().isoformat()
    for line in ("Prepared for the astrophysical log gf / damping calibration astrogf.",
                 "WAVE: A, air. FLUX: normalized, NaN where no data. MASK: 1 usable.",
                 "TELL: telluric transmission. SIGMA: 1-sigma noise (FTS co-adds).",
                 "NSPEC: spectra co-added. Fit only pixels with MASK = 1.",
                 "Please cite the original data source (REF1) when using this spectrum."):
        h.add_comment(line)
    for k in ("ORIGIN", "OBJECT"):
        tab.header[k] = h[k]
    os.makedirs(outdir, exist_ok=True)
    rl = os.path.join(obsdir, star + "_reduce.txt")
    if os.path.exists(rl):                                     # which archive spectra went into the co-add
        import shutil
        shutil.copy(rl, os.path.join(outdir, "astrogf_{}_reduce.txt".format(star)))
    fn = os.path.join(outdir, "astrogf_{}.fits.gz".format(star))
    fits.HDUList([ph, tab]).writeto(fn, overwrite=True)
    print("{:10s} {:8d} pixels, {:6.1%} usable, {:.1f}-{:.1f} A -> {} ({:.1f} MB)".format(
        star, n, mask.mean(), w[0], w[-1], fn, os.path.getsize(fn) / 1e6))


def main():
    """Command-line entry point (``python -m astrogf.export``); see the module docstring."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("stars", nargs="*", default=list(SRC))
    ap.add_argument("--obs", default="obs")
    ap.add_argument("--out", default="spectra")
    arg = ap.parse_args()
    try:
        here = os.path.dirname(os.path.abspath(__file__))
        version = subprocess.run(["git", "-C", here, "describe", "--always", "--dirty"], capture_output=True,
                                 text=True).stdout.strip()
    except Exception:                                          # noqa: BLE001
        version = ""
    from . import __version__
    version = __version__ + ("+" + version if version else "")
    for s in arg.stars:
        export(s, arg.obs, arg.out, version)


if __name__ == "__main__":
    main()
