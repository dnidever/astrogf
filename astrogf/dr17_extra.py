"""Lines of the APOGEE DR17 atomic list (15000-17000 A) with no counterpart in the starting list.

Usage
-----
::

    python -m astrogf.dr17_extra [DR17.11] [--missing diag/missing_X.txt] [--out diag/dr17_extra.txt]

Notes
-----
A DR17 line has a counterpart if our list has a line of the same species within 0.05 Angstrom whose lower-level
energy agrees within 50 cm-1 (the smaller of the two stored energies is used). Only lines that matter are listed:
strength proxy (:func:`astrogf.setup.proxy`, at DR17's gf) above ``PROXY_MIN`` in the Sun or in Arcturus. With
``--missing`` (:mod:`astrogf.missing` output), each is flagged if an unexplained absorption feature lies within
0.1 Angstrom, i.e. the atlases support it.
"""
import os, argparse
import numpy as np
from . import config as C
from . import lines as L
from .setup import proxy
from .listcmp import species


def main():
    """Command-line entry point (``python -m astrogf.dr17_extra``); see the module docstring."""
    ap = argparse.ArgumentParser()
    ap.add_argument("dr17", nargs="?", default=os.path.expanduser(os.environ.get("AGF_DR17", "~/dr17_linelists/dr17atoms.11")))
    ap.add_argument("--missing", default=None)
    ap.add_argument("--out", default=C.ROOT + "diag/dr17_extra.txt")
    arg = ap.parse_args()
    d = L.read(arg.dr17); a = L.read(C.ATOMLIST)
    d = d[d["v"][:, 0] < 9e5]
    ia = L.sublist(a, 14990, 17010)
    A = a["v"][ia]
    aw, ac, ae = A[:, 0] * 10, np.round(A[:, 1], 2), np.minimum(np.abs(A[:, 3]), np.abs(A[:, 5]))
    D = d["v"]
    dw, dc, de = D[:, 0] * 10, np.round(D[:, 1], 2), np.minimum(np.abs(D[:, 3]), np.abs(D[:, 5]))
    j0 = np.searchsorted(aw, dw - 0.05); j1 = np.searchsorted(aw, dw + 0.05)
    match = np.array([np.any((ac[x:y] == c) & (np.abs(ae[x:y] - e) < 50)) for x, y, c, e in zip(j0, j1, dc, de)])
    idx = np.arange(len(d))
    pr = {s: proxy(d, idx, s) for s in C.STARS}
    strong = (pr["sun"] > C.PROXY_MIN["sun"]) | (pr["arcturus"] > C.PROXY_MIN["arcturus"])
    extra = np.where(~match & strong)[0]
    feat = None
    if arg.missing:
        f = np.genfromtxt(arg.missing, dtype=None, encoding=None, usecols=(0, 1, 2, 3),
                          names=["w", "t", "ds", "da"])
        feat = f[f["t"] != "spurious"]
    print("DR17 lines: {}; without a counterpart in our list: {}; of those strong enough to matter: {}".format(
        len(d), int((~match).sum()), len(extra)))
    rows = []
    for i in extra:
        sup = ""
        if feat is not None:
            k = np.where(np.abs(feat["w"] - dw[i]) < 0.1)[0]
            if len(k):
                kk = k[np.argmin(np.abs(feat["w"][k] - dw[i]))]
                sup = "{}:{:.3f}/{:.3f}".format(feat["t"][kk], feat["ds"][kk], feat["da"][kk])
        rows.append((dw[i], species(D[i, 1]), D[i, 2], de[i] / 8065.54, pr["sun"][i], pr["arcturus"][i], sup))
    with open(arg.out, "w") as fh:
        fh.write("# wave(A) species loggf Elow(eV) proxy_sun proxy_arc atlas_feature(type:depth_sun/depth_arc)\n")
        for r in rows:
            fh.write("{:.3f} {:8s} {:+.3f} {:.3f} {:+.2f} {:+.2f} {}\n".format(r[0], r[1].replace(" ", "_"), *r[2:]))
    sp = {}
    for r in rows:
        sp[r[1]] = sp.get(r[1], 0) + 1
    print("by species:", ", ".join("{} {}".format(k, v) for k, v in sorted(sp.items(), key=lambda q: -q[1])[:15]))
    if feat is not None:
        print("with an unexplained atlas feature within 0.1 A:", sum(1 for r in rows if r[6]))
    print("strongest:")
    for r in sorted(rows, key=lambda r: -max(r[4] - C.PROXY_MIN["sun"], r[5] - C.PROXY_MIN["arcturus"]))[:20]:
        print("  {:.3f} {:7s} loggf {:+.2f} Elow {:.2f} eV  proxy sun {:+.1f} arc {:+.1f}  {}".format(*r))
    print("wrote", arg.out)


if __name__ == "__main__":
    main()
