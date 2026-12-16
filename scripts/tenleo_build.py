"""10 Leo (CRIRES-POP, Nicholls+2017, VizieR J/A+A/598/A79) -> obs npz on the common FTS grid.
usage: python -I build.py YJ.tsv.gz H.tsv.gz GRID.npz OUT.npz [TCUT]"""
import sys, gzip, numpy as np
fyj, fh, fgrid, fout = sys.argv[1:5]; tcut = float(sys.argv[5]) if len(sys.argv) > 5 else 0.95
def read(f):
    w, fl = [], []
    for l in gzip.open(f, "rt"):
        t = l.rstrip("\n").split("\t")
        try: x = float(t[0])
        except ValueError: continue
        w.append(x); fl.append(float(t[1]) if len(t) > 1 and t[1].strip() else np.nan)
    w = np.array(w) * 1e4; s2 = 1e4 / w**2
    n = 1 + 0.0000834254 + 0.02406147 / (130 - s2) + 0.00015998 / (38.9 - s2)       # vacuum -> air
    return w / n, np.array(fl)
G = np.load(fgrid); gw, tell = G["wave"], G["tell"]
flux = np.full(gw.size, np.nan, np.float32); sig = np.full(gw.size, np.nan, np.float32)
for f in (fyj, fh):
    w, fl = read(f)
    good = np.isfinite(fl)
    # local noise: robust second-difference scatter in 200-point windows
    d2 = np.full(fl.size, np.nan); d2[1:-1] = fl[1:-1] - 0.5 * (fl[:-2] + fl[2:])
    loc = np.full(fl.size, np.nan)
    for i in range(0, fl.size, 200):
        q = d2[i:i+200]; q = q[np.isfinite(q)]
        if q.size > 50: loc[i:i+200] = 1.4826 * np.median(np.abs(q)) / np.sqrt(1.5)
    m = (gw >= w[0]) & (gw <= w[-1])
    j = np.clip(np.searchsorted(w, gw[m]), 1, w.size - 1)
    both = good[j - 1] & good[j] & ((w[j] - w[j - 1]) < 2.5 * np.median(np.diff(w)))
    u = (gw[m] - w[j - 1]) / (w[j] - w[j - 1])
    v = np.where(both, fl[j - 1] * (1 - u) + fl[j] * u, np.nan)
    flux[m] = v; sig[m] = np.where(both, loc[j], np.nan) / np.where(np.isfinite(v), np.maximum(v, 0.05), 1)
# usable: data present, telluric transmission above the cut (Kitt Peak scale: conservative for Paranal),
# 3-pixel margin at gap edges, no flux above 1.06 (telluric overcorrection) and its +-5-pixel neighbourhood
ok = np.isfinite(flux) & (tell > tcut) & np.isfinite(sig)
bad = ~np.isfinite(flux) | (np.nan_to_num(flux) > 1.06)
k = np.convolve(bad.astype(float), np.ones(11), "same") > 0
ok &= ~k
flux = np.where(np.isfinite(flux), flux, 1.0).astype(np.float32); sig = np.where(np.isfinite(sig), sig, 1.0).astype(np.float32)
np.savez_compressed(fout, wave=gw, flux=flux, ok=ok, tell=tell, sigma=sig, nspec=np.ones(gw.size, np.int16))
for lo in range(9000, 18500, 1000):
    mm = (gw >= lo) & (gw < lo + 1000)
    print("%5d-%5d usable %.2f  median sigma %.4f" % (lo, lo + 1000, ok[mm].mean(), np.median(sig[mm & ok]) if (mm & ok).any() else np.nan))
print("wrote", fout, "usable pixels", ok.sum())
