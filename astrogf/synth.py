"""One synspec run for one chunk: flux, or disk-centre specific intensity (mu = 1).

Notes
-----
Disk-centre intensity: an extra ``fort.55`` record ``"NMU0 ANG0 IFLUX" = "1 1.0 1"`` makes synspec write the
mu = 1 intensity to unit 10 (records: wave, flux, I) and the continuum intensity to unit 18. With one angle and
zero weight the flux columns (``fort.7`` and ``fort.10`` column 2) are 0, so only ``fort.10`` / ``fort.18`` are
used. Importing this module patches ``synspec.synthesis.write55`` to add that record for ``mu1`` stars, and puts
``AGF_SYNSPEC/bin`` on the ``PATH``.
"""
import os, sys, io, shutil, tempfile, contextlib
import numpy as np
from . import config as C
sys.path.insert(0, C.SYNPY)
from synspec import synthesis   # noqa: E402

_MODE = {"mu1": False}
_w55 = synthesis.write55


def _write55(*a, **k):
    _w55(*a, **k)
    if _MODE["mu1"]:
        with open("fort.55", "a") as f:
            f.write(" 1 1.0 1\n")


synthesis.write55 = _write55
os.environ["PATH"] = C.SYNBIN + ":" + os.environ.get("PATH", "")
os.environ.setdefault("OMP_NUM_THREADS", "1")


def _read_records(fn, ncol):
    x = np.array(open(fn).read().replace("D", "E").split(), dtype=float)
    return x[: len(x) // ncol * ncol].reshape(-1, ncol)


def run(star, atomfile, w0, w1, corner, abund, workroot=None):
    """Synthesize one wavelength range of one star with synspec.

    Parameters
    ----------
    star : str
        Key of ``config.STARS``: sets the model atmospheres, molecular lists, vmicro, [M/H], [alpha/M], step and
        whether the flux or the disk-centre intensity is computed (``mu1``).
    atomfile : str
        Atomic line list (``.11`` with its ``.00``).
    w0, w1 : float
        Air wavelength range (Angstrom).
    corner : int
        Index into the star's ``corners`` (model atmosphere).
    abund : numpy.ndarray
        log epsilon of 99 elements (see :func:`astrogf.config.abundances`).
    workroot : str, optional
        Parent of the temporary run directory (default ``config.WORKDIR``). The directory is removed afterwards.

    Returns
    -------
    wave : numpy.ndarray
        Wavelengths (Angstrom), uniform in ln lambda.
    spec : numpy.ndarray
        Continuum-normalized flux, or disk-centre intensity for ``mu1`` stars (float32).
    """
    s = C.STARS[star]
    atmod = s["corners"][corner][0]
    lists = [atomfile] + list(s["molists"])
    wd = tempfile.mkdtemp(prefix="agf", dir=workroot or C.WORKDIR)
    cwd = os.getcwd()
    os.chdir(wd)
    try:
        _MODE["mu1"] = bool(s["mu1"])
        with contextlib.redirect_stdout(io.StringIO()):
            flux, cont, wave = synthesis.do_synspec("a", atmod, lists, s["mh"], s["am"], 10**(abund-12.0),
                                                    [w0, w1], dw=s["dw"], vmicro=s["vmicro"])
        if s["mu1"]:
            r = _read_records("fort.10", 3)
            c = _read_records("fort.18", 3)
            rw, ri = r[:, 0], r[:, 2]
            o = np.argsort(rw, kind="stable")
            rw, ri = rw[o], ri[o]
            rw, u = np.unique(rw, return_index=True)
            ri = ri[u]
            cw, ci = c[:, 0], c[:, 2]
            o = np.argsort(cw)
            cw, ci = cw[o], ci[o]
            spec = np.interp(wave, rw, ri) / np.interp(wave, cw, ci)
        else:
            spec = flux / cont
    finally:
        _MODE["mu1"] = False
        os.chdir(cwd)
        shutil.rmtree(wd, ignore_errors=True)
    return wave.astype(np.float64), spec.astype(np.float32)
