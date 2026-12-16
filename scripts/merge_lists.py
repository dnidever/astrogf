"""Full list from a Y/J list and an H list that may differ in record count (pseudo-lines): records below EDGE
from YJ, the rest from H, concatenated in wavelength order. usage: python scripts_merge2.py YJ.11 H.11 OUT.11 [EDGE]"""
import sys, numpy as np
from astrogf import lines as L
fyj, fh, fout = sys.argv[1:4]; edge = float(sys.argv[4]) if len(sys.argv) > 4 else 14280.0
a = L.read(fyj); b = L.read(fh)
wa = a["v"][:, 0] * 10; wb = b["v"][:, 0] * 10
out = np.concatenate([a[wa < edge], b[wb >= edge]])
assert np.all(np.diff(out["v"][:, 0]) >= 0), "not sorted"
print("Y/J records", (wa < edge).sum(), "H records", (wb >= edge).sum(), "total", len(out))
L.write(fout, out); print("wrote", fout)
