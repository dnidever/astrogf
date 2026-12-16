"""Add lines from another list (e.g. APOGEE DR17, 15000-17000 A) that the starting list lacks: a merged list.

Usage
-----
::

    python -m astrogf.addlines BASE.11 OTHER.11 OUT.11 [--report OUT_added.txt]

Notes
-----
A line of OTHER has a counterpart in BASE if BASE has a line of the same species within 0.05 Angstrom whose
lower-level energy agrees within 50 cm-1 (the smaller of the two stored energies is used: BASE sometimes stores
them swapped). Lines without a counterpart are added with OTHER's parameters, except "pairs": BASE has the same
species and lower level (within 50 cm-1) within 3 Angstrom but at another wavelength. Those are probably one
transition with a wavelength error in one of the lists; they are not added but listed in the report (type
``pair``) to be checked on the atlases. The merged list is sorted by wavelength and keeps BASE's end record; the
``.00`` is rewritten. Use the merged list as ``AGF_ATOMLIST``.
"""
import argparse
import numpy as np
from . import lines as L
from .listcmp import species


def main():
    """Command-line entry point (``python -m astrogf.addlines``); see the module docstring."""
    ap = argparse.ArgumentParser()
    ap.add_argument("base"); ap.add_argument("other"); ap.add_argument("out")
    ap.add_argument("--report", default=None)
    arg = ap.parse_args()
    a = L.read(arg.base); o = L.read(arg.other)
    o = o[o["v"][:, 0] < 9e5]
    end = a[a["v"][:, 0] > 9e5]
    a_ = a[a["v"][:, 0] < 9e5]
    aw = a_["v"][:, 0] * 10; ac = np.round(a_["v"][:, 1], 2)
    ae = np.minimum(np.abs(a_["v"][:, 3]), np.abs(a_["v"][:, 5]))
    ow = o["v"][:, 0] * 10; oc = np.round(o["v"][:, 1], 2)
    oe = np.minimum(np.abs(o["v"][:, 3]), np.abs(o["v"][:, 5]))
    add, rep = [], []
    for i in range(len(o)):
        j0, j1 = np.searchsorted(aw, [ow[i] - 3.0, ow[i] + 3.0])
        same = (ac[j0:j1] == oc[i]) & (np.abs(ae[j0:j1] - oe[i]) < 50)
        near = np.abs(aw[j0:j1] - ow[i]) < 0.05
        if np.any(same & near):
            continue
        if np.any(same):
            k = j0 + np.where(same)[0][np.argmin(np.abs(aw[j0:j1][same] - ow[i]))]
            rep.append(("pair", ow[i], species(oc[i]), o["v"][i, 2], oe[i] / 8065.54,
                        "base {:.3f} loggf {:+.3f}".format(aw[k], a_["v"][k, 2])))
            continue
        add.append(i)
        rep.append(("added", ow[i], species(oc[i]), o["v"][i, 2], oe[i] / 8065.54, ""))
    m = np.concatenate([a_, o[add]])
    m = m[np.argsort(m["v"][:, 0], kind="stable")]
    m = np.concatenate([m, end])
    L.write(arg.out, m)
    print("base {} lines, other {}: added {}, pairs (not added) {}; wrote {} ({} lines)".format(
        len(a_), len(o), len(add), sum(r[0] == "pair" for r in rep), arg.out, len(m)))
    if arg.report:
        with open(arg.report, "w") as fh:
            fh.write("# type wave(A) species loggf Elow(eV) note\n")
            for r in rep:
                fh.write("{} {:.3f} {} {:+.3f} {:.3f} {}\n".format(r[0], r[1], r[2].replace(" ", "_"), r[3], r[4], r[5]))


if __name__ == "__main__":
    main()
