"""Synspec binary atomic line lists (``.11`` + ``.00``): reading, writing, families, sub-lists, offsets.

Notes
-----
Binary record (``list2bin``, Fortran unformatted, 108 bytes): int32 marker, 10 float64, 7 int32, int32 marker.
The float64 columns are:

====  ==========================================
0     wavelength (nm, air)
1     species code (Z.ion, e.g. 26.01 = Fe II)
2     log gf
3     E_low (cm-1)
4     J_low
5     E_up (cm-1)
6     J_up
7     log gamma_rad
8     log gamma_Stark
9     log gamma_vdW (0 = synspec's own value)
====  ==========================================

Negative energies flag predicted levels (Kurucz convention): use ``abs()``. The ``.00`` file is read only by the
python wrapper (line count, first and last record give the allowed range). ``GF`` and ``GW`` are the column
indices of log gf and log gamma_vdW.
"""
import numpy as np

DT = np.dtype([("m1", "<i4"), ("v", "<f8", 10), ("i", "<i4", 7), ("m2", "<i4")])
GF, GW = 2, 9


def read(fn):
    """Read a synspec binary line list.

    Parameters
    ----------
    fn : str
        Path of the binary list (``.11``).

    Returns
    -------
    numpy.ndarray
        Structured array with dtype :data:`DT`: ``v`` (10 float64 columns: wavelength in nm (air), species code,
        log gf, E_low, J_low, E_up, J_up, log gamma_rad, log gamma_Stark, log gamma_vdW) and ``i`` (7 int32).

    Examples
    --------
    >>> from astrogf import lines as L
    >>> a = L.read("gfATO.19.11")                     # doctest: +SKIP
    >>> L.wave_air_A(a)[:3]                           # doctest: +SKIP
    """
    return np.fromfile(fn, dtype=DT)


def _rec_text(r):
    v, i = r["v"], r["i"]
    return ("{:11.4f}{:7.2f}{:7.3f}{:12.3f}{:6.1f}{:12.3f}{:6.1f}{:7.2f}{:7.2f}{:7.2f}".format(*v)
            + "".join(" {:d}".format(int(x)) for x in i))


def write(fn, a):
    """Write a binary list and its stats file.

    Parameters
    ----------
    fn : str
        Output name; must end in ``.11``. The ``.00`` stats file (line count, first and last record) is written next
        to it, as the synspec python wrapper expects.
    a : numpy.ndarray
        Records with dtype :data:`DT`. The Fortran record markers are set to 108.
    """
    assert fn.endswith(".11")
    a = np.ascontiguousarray(a)
    a["m1"] = 108
    a["m2"] = 108
    a.tofile(fn)
    with open(fn[:-3] + ".00", "w") as f:
        f.write("{:9d} {:9d} {:9d} {}\n".format(len(a), 0, 0, fn[:-3]))
        f.write(_rec_text(a[0]) + "\n")
        f.write(_rec_text(a[-1]) + "\n")


def wave_air_A(a):
    """Air wavelengths of the records in Angstrom.

    Parameters
    ----------
    a : numpy.ndarray
        Records with dtype :data:`DT`.

    Returns
    -------
    numpy.ndarray
        ``a["v"][:, 0] * 10`` (the list stores nm).
    """
    return a["v"][:, 0] * 10.0


def families(a, idx, de=0.5, dw=2.0):
    """Group lines into families that move together in the fit.

    A family is a set of lines with the same species code, abs(E_low) and abs(E_up) within `de` cm-1 and wavelengths within
    `dw` Angstrom of the family's first member: hyperfine and isotopic components of one transition.

    Parameters
    ----------
    a : numpy.ndarray
        The full list (dtype :data:`DT`).
    idx : numpy.ndarray
        Indices into `a` of the lines to group, sorted by wavelength.
    de : float, optional
        Energy tolerance (cm-1) for both levels. Default 0.5 (``config.FAM_DE``).
    dw : float, optional
        Wavelength extent (Angstrom). Default 2.0 (``config.FAM_DW``).

    Returns
    -------
    list of numpy.ndarray
        One index array (into `a`) per family, ordered by the wavelength of the first member.
    """
    v = a["v"][idx]
    w = v[:, 0] * 10.0
    code = np.round(v[:, 1], 2)
    el, eu = np.abs(v[:, 3]), np.abs(v[:, 5])
    lo, hi = np.minimum(el, eu), np.maximum(el, eu)
    key = np.round(code * 100).astype(np.int64)
    out = []
    order = np.lexsort((w, np.round(hi / de), np.round(lo / de), key))
    cur = [order[0]]
    for j in order[1:]:
        k = cur[-1]
        if (key[j] == key[k] and abs(lo[j]-lo[k]) < de and abs(hi[j]-hi[k]) < de and abs(w[j]-w[cur[0]]) < dw):
            cur.append(j)
        else:
            out.append(idx[np.array(cur)])
            cur = [j]
    out.append(idx[np.array(cur)])
    out.sort(key=lambda f: a["v"][f[0], 0])
    return out


def sublist(a, w0, w1):
    """Indices of the lines in a wavelength range.

    Parameters
    ----------
    a : numpy.ndarray
        Line list sorted by wavelength.
    w0, w1 : float
        Range in Angstrom (air).

    Returns
    -------
    numpy.ndarray
        Contiguous indices of the lines with ``w0 <= lambda <= w1``.
    """
    w = a["v"][:, 0]
    i0, i1 = np.searchsorted(w, [w0 / 10.0, w1 / 10.0])
    return np.arange(i0, i1)


def apply_offsets(a, fam_idx, dgf, ddmp, copy=True):
    """Add per-family log gf and log gamma6 offsets to a list.

    Parameters
    ----------
    a : numpy.ndarray
        Line list.
    fam_idx : list of numpy.ndarray
        Member indices of each family.
    dgf, ddmp : array_like
        Offsets (dex) of log gf and log gamma_vdW, one per family.
    copy : bool, optional
        Work on a copy of `a` (default) or in place.

    Returns
    -------
    numpy.ndarray
        The modified list.

    Notes
    -----
    Damping offsets are not applied to lines whose log gamma_vdW is 0: synspec computes its own value for those.
    """
    b = a.copy() if copy else a
    for f, g, d in zip(fam_idx, dgf, ddmp):
        if g != 0.0:
            b["v"][f, GF] += g
        if d != 0.0:
            m = b["v"][f, GW] != 0.0
            b["v"][f[m], GW] += d
    return b
