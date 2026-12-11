"""Synspec binary atomic line lists (.11 + .00): reading, families, sub-lists, applying parameter offsets.

Binary record (list2bin, Fortran unformatted, 108 bytes): int32 marker, 10 float64, 7 int32, int32 marker.
float64 columns: 0 wavelength (nm, air), 1 species code (Z.ion), 2 log gf, 3 E_low (cm-1), 4 J_low,
                 5 E_up (cm-1), 6 J_up, 7 log gamma_rad, 8 log gamma_Stark, 9 log gamma_vdW (0 = synspec default)
Negative energies flag predicted levels (Kurucz convention): use abs().
The .00 file is only read by the python wrapper (line count, first and last record -> allowed range).
"""
import numpy as np

DT = np.dtype([("m1", "<i4"), ("v", "<f8", 10), ("i", "<i4", 7), ("m2", "<i4")])
GF, GW = 2, 9


def read(fn):
    return np.fromfile(fn, dtype=DT)


def _rec_text(r):
    v, i = r["v"], r["i"]
    return ("{:11.4f}{:7.2f}{:7.3f}{:12.3f}{:6.1f}{:12.3f}{:6.1f}{:7.2f}{:7.2f}{:7.2f}".format(*v)
            + "".join(" {:d}".format(int(x)) for x in i))


def write(fn, a):
    """Write a binary list fn (.11) and its stats file (.00)."""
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
    return a["v"][:, 0] * 10.0


def families(a, idx, de=0.5, dw=2.0):
    """Group lines idx (indices into a, sorted by wavelength) into families: same species code, |E_low| and |E_up|
    within de cm-1, wavelengths within dw A (HFS / isotopic components). Returns a list of index arrays."""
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
    """Indices of lines with wavelength (A) in [w0, w1]; a must be sorted by wavelength."""
    w = a["v"][:, 0]
    i0, i1 = np.searchsorted(w, [w0 / 10.0, w1 / 10.0])
    return np.arange(i0, i1)


def apply_offsets(a, fam_idx, dgf, ddmp, copy=True):
    """Add per-family offsets: fam_idx list of index arrays, dgf / ddmp arrays (dex). Damping offsets are not applied
    to lines whose gamma_vdW is 0 (synspec computes its own value there)."""
    b = a.copy() if copy else a
    for f, g, d in zip(fam_idx, dgf, ddmp):
        if g != 0.0:
            b["v"][f, GF] += g
        if d != 0.0:
            m = b["v"][f, GW] != 0.0
            b["v"][f[m], GW] += d
    return b
