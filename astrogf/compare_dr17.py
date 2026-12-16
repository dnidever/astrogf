"""Compare the fitted offsets with APOGEE DR17's astrophysical synspec list (H band: DR17 covers 15000-17000 A).

Usage
-----
::

    python -m astrogf.compare_dr17 ITER [DR17_BINARY]

``DR17_BINARY`` defaults to ``AGF_DR17`` (``~/dr17_linelists/dr17atoms.11``).

Notes
-----
For every active parameter whose family's strongest member matches a DR17 line (same species,
abs(dlambda) < 0.02 Angstrom, abs(dE_low) < 1 cm-1): DR17 - start (gf or log gamma6) against our fitted offset.
Prints per-species medians and writes ``diag/iterNN_vs_dr17.txt``.
"""
import sys, os
import numpy as np
from collections import defaultdict
from . import config as C
from . import lines as L



def main():
    """Command-line entry point (``python -m astrogf.compare_dr17``); see the module docstring."""
    it = int(sys.argv[1])
    dfn = sys.argv[2] if len(sys.argv) > 2 else os.path.expanduser(os.environ.get("AGF_DR17", "~/dr17_linelists/dr17atoms.11"))
    st = dict(np.load(C.STATEDIR + "iter{:02d}.npz".format(it)))
    fam = dict(np.load(C.SETUPDIR + "families.npz"))
    a = L.read(C.ATOMLIST)
    d = L.read(dfn)
    dw = d["v"][:, 0] * 10
    o = np.argsort(dw)
    d, dw = d[o], dw[o]
    rows = []
    for p in np.where(st["p_active"])[0]:
        f = st["p_fam"][p]
        mem = fam["flat"][fam["off"][f]:fam["off"][f+1]]
        k = mem[np.argmax(a["v"][mem, L.GF])]
        w, code, el = a["v"][k, 0] * 10, a["v"][k, 1], min(abs(a["v"][k, 3]), abs(a["v"][k, 5]))
        i0, i1 = np.searchsorted(dw, [w - 0.02, w + 0.02])
        best = None
        for j in range(i0, i1):
            if abs(d["v"][j, 1] - code) < 0.005 and abs(min(abs(d["v"][j, 3]), abs(d["v"][j, 5])) - el) < 1.0:
                best = j
                break
        if best is None:
            continue
        col = L.GF if st["p_type"][p] == 0 else L.GW
        if col == L.GW and (d["v"][best, L.GW] == 0 or a["v"][k, L.GW] == 0):
            continue
        rows.append((w, code, int(st["p_type"][p]), d["v"][best, col] - a["v"][k, col], st["p_val"][p]))
    rows = np.array(rows)
    with open(C.ROOT + "diag/iter{:02d}_vs_dr17.txt".format(it), "w") as fh:
        fh.write("# wave code type(0gf/1dmp) DR17-start ours\n")
        for r in rows:
            fh.write("{:.3f} {:.2f} {} {:+.3f} {:+.3f}\n".format(*r))
    for t, name in ((0, "log gf"), (1, "log gamma6")):
        s = rows[rows[:, 2] == t] if len(rows) else rows
        print("\n{}: {} matched parameters".format(name, len(s)))
        if not len(s):
            continue
        by = defaultdict(list)
        for r in s:
            by["{:.2f}".format(r[1])].append(r)
        print("{:>7s} {:>4s} {:>10s} {:>8s} {:>10s} {:>10s}".format("code", "n", "DR17-start", "ours", "ours-DR17", "scatter"))
        for k, v in sorted(by.items(), key=lambda x: -len(x[1])):
            v = np.array(v)
            dd = v[:, 4] - v[:, 3]
            print("{:>7s} {:4d} {:+10.3f} {:+8.3f} {:+10.3f} {:10.3f}".format(k, len(v), np.median(v[:, 3]),
                  np.median(v[:, 4]), np.median(dd), 1.4826*np.median(np.abs(dd - np.median(dd)))))
        dd = s[:, 4] - s[:, 3]
        print("all     {:4d} {:+10.3f} {:+8.3f} {:+10.3f} {:10.3f}".format(len(s), np.median(s[:, 3]), np.median(s[:, 4]),
              np.median(dd), 1.4826*np.median(np.abs(dd - np.median(dd)))))


if __name__ == "__main__":
    main()
