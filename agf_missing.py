"""Catalogue the atlas features a list's model gets wrong: missing absorption and spurious absorption.

usage: python agf_missing.py NAME OUT.txt [--iter N] [--max-boost 2.5]
  NAME: a list synthesized by agf_listcmp.py run (e.g. "fit2"); the models (velocity + continuum fit per chunk,
  agf_listcmp.chunk_models) are compared with the atlases. --iter: state whose active parameters count as "fitted"
  (its setup must be the one in AGF_ROOT).

Per star and chunk, the residual r = atlas - model on usable pixels (no telluric, no deep cores) is smoothed over
~0.05 A. Local extrema beyond THR (Sun 0.015, Arcturus 0.03) are features, at rest wavelength lambda / (1 + v/c):
  missing   r < -THR, and no line of the starting list within TOL could reach the feature's depth with
            <= MAX_BOOST dex more gf (proxy + MAX_BOOST <= PROXY_MIN + log10(depth / DMIN)), and no fitted line is
            within TOL. Most likely a line absent from the list (or one with a wrong wavelength).
  poor      r < -THR next to a fitted parameter (gf / damping already free): wrong wavelength, blend, bound, NLTE...
  weak      r < -THR, unfitted lines within TOL could make it (agf_rescue.py candidates)
  spurious  r > +THR where the model itself absorbs (model < 1 - THR): absorption the atlas does not show
Features of the two stars are merged when their rest wavelengths agree within 0.04 A. Output columns:
  wave  type  depth_sun  depth_arc  (negative = model too deep for spurious)  nearest list lines (species gf Elow)
The ratio of the Arcturus and Sun depths is a hint of the carrier: much deeper in Arcturus -> low excitation /
neutral of a low-ionisation element / molecule; comparable -> high-excitation neutral; deeper in the Sun -> ion.
"""
import argparse
import numpy as np
import agf_config as C
import agf_lines as L
import agf_listcmp as X
from agf_setup import proxy

CL = 299792.458
THR = {"sun": 0.015, "arcturus": 0.03}
TOL = {"sun": 0.06, "arcturus": 0.10}
DMIN = {"sun": 0.003, "arcturus": 0.01}


def extrema(ow, res, thr):
    dl = np.median(np.diff(ow))
    n = max(1, int(round(0.05 / dl)))
    ker = np.ones(n) / n
    good = np.isfinite(res)
    wn = np.convolve(good, ker, "same")
    rs = np.convolve(np.where(good, res, 0), ker, "same") / np.maximum(wn, 1e-9)
    rs[wn < 0.7] = np.nan
    lo = np.where((rs[1:-1] < rs[:-2]) & (rs[1:-1] <= rs[2:]) & (rs[1:-1] < -thr))[0] + 1
    hi = np.where((rs[1:-1] > rs[:-2]) & (rs[1:-1] >= rs[2:]) & (rs[1:-1] > thr))[0] + 1
    return rs, lo, hi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name"); ap.add_argument("out")
    ap.add_argument("--iter", type=int, default=None)
    ap.add_argument("--max-boost", type=float, default=2.5)
    arg = ap.parse_args()
    X.G["obs"] = {s: dict(np.load(C.OBSDIR + s + ".npz")) for s in C.STARS}
    a = L.read(C.ATOMLIST)
    idx = L.sublist(a, C.WMIN - 5, C.WMAX + 5)
    w = a["v"][idx, 0] * 10.0
    prs = {s: proxy(a, idx, s) for s in C.STARS}
    fitted = np.zeros(len(idx), bool)
    if arg.iter is not None:
        fam = dict(np.load(C.SETUPDIR + "families.npz"))
        st = dict(np.load(C.STATEDIR + "iter{:02d}.npz".format(arg.iter)))
        for f in np.unique(st["p_fam"][st["p_active"]]):
            m = fam["flat"][fam["off"][f]:fam["off"][f + 1]] - idx[0]
            fitted[m[(m >= 0) & (m < len(idx))]] = True
    # the comparison synthesis uses the chunking it was run with (runs/listcmp in this AGF_ROOT)
    ch = dict(np.load(C.SETUPDIR + "chunks.npz"))
    have = X.available()
    feats = []                                              # (wave, star, type, depth)
    for star, ab in (("sun", "start"), ("arcturus", "fit")):
        for c in sorted(have.get((arg.name, star, ab), [])):
            r = X.chunk_models(c, star, [(arg.name, ab)], ch["f0"][c], ch["f1"][c])
            if r is None:
                continue
            ow, of, owt, use, mods = r
            M, v = mods[(arg.name, ab)]
            rs, lo, hi = extrema(ow, np.where(use, of - M, np.nan), THR[star])
            for i in lo:
                if not (ch["c0"][c] <= ow[i] < ch["c1"][c]):
                    continue
                lr = ow[i] / (1 + v / CL); D = float(-rs[i])
                k = np.where(np.abs(w - lr) < TOL[star])[0]
                if np.any(fitted[k]):
                    typ = "poor"
                elif np.any(prs[star][k] + arg.max_boost > C.PROXY_MIN[star] + np.log10(max(D, DMIN[star]) / DMIN[star])):
                    typ = "weak"
                else:
                    typ = "missing"
                feats.append((float(lr), star, typ, D))
            for i in hi:
                if not (ch["c0"][c] <= ow[i] < ch["c1"][c]):
                    continue
                if M[i] / np.median(M[max(0, i - 200):i + 200]) > 1 - THR[star]:
                    continue                                 # model has no absorption here: continuum issue
                feats.append((float(ow[i] / (1 + v / CL)), star, "spurious", -float(rs[i])))
    # one broad or noisy feature gives several extrema: within a star keep the deepest of same-sign features
    # closer than 0.2 A (the type of the deepest wins)
    feats.sort(key=lambda f: (f[1], f[2] == "spurious", f[0]))
    merged = []
    for f in feats:
        p = merged[-1] if merged else None
        if p and p[1] == f[1] and (p[2] == "spurious") == (f[2] == "spurious") and f[0] - p[0] < 0.2:
            if f[3] > p[3]:
                merged[-1] = f
            continue
        merged.append(f)
    feats = merged
    # merge the two stars
    feats.sort()
    rows, used = [], np.zeros(len(feats), bool)
    rank = {"missing": 0, "poor": 1, "weak": 2, "spurious": 3}
    for i, (wv, star, typ, D) in enumerate(feats):
        if used[i]:
            continue
        grp = [i]
        for j in range(i + 1, len(feats)):
            if feats[j][0] - wv > 0.04:
                break
            if not used[j] and feats[j][1] != star and (feats[j][2] == "spurious") == (typ == "spurious"):
                grp.append(j); break
        used[grp] = True
        ds = {feats[g][1]: feats[g][3] for g in grp}
        t = min((feats[g][2] for g in grp), key=lambda q: rank[q])
        k = np.argsort(np.abs(w - wv))[:3]
        near = ";".join("{:.3f}:{}:{:+.2f}:{:.2f}eV".format(w[q], X.species(a["v"][idx[q], 1]) if hasattr(X, "species") else a["v"][idx[q], 1],
                                                          a["v"][idx[q], 2], min(abs(a["v"][idx[q], 3]), abs(a["v"][idx[q], 5])) / 8065.54)
                        for q in k)
        rows.append((np.mean([feats[g][0] for g in grp]), t, ds.get("sun", np.nan), ds.get("arcturus", np.nan), near))
    with open(arg.out, "w") as fh:
        fh.write("# wave(A,air,rest) type depth_sun depth_arc nearest_list_lines(wave:species:loggf:Elow)\n")
        for r in rows:
            fh.write("{:.3f} {:8s} {:6.3f} {:6.3f} {}\n".format(*r))
    print("features by type (either star / both stars):")
    for t in ("missing", "poor", "weak", "spurious"):
        rr = [r for r in rows if r[1] == t]
        both = sum(1 for r in rr if np.isfinite(r[2]) and np.isfinite(r[3]))
        print("  {:8s} {:5d}  (both stars {:4d}, Sun only {:4d}, Arcturus only {:4d})".format(
            t, len(rr), both, sum(1 for r in rr if np.isfinite(r[2]) and not np.isfinite(r[3])),
            sum(1 for r in rr if np.isfinite(r[3]) and not np.isfinite(r[2]))))
    print("by band (missing / poor / spurious):")
    for b0, b1 in ((9000, 11300), (11300, 13500), (13500, 15000), (15000, 17000), (17000, 18000)):
        rr = [r for r in rows if b0 <= r[0] < b1]
        print("  {:5d}-{:5d}  {:4d} {:4d} {:4d}".format(b0, b1, sum(r[1] == "missing" for r in rr),
                                                     sum(r[1] == "poor" for r in rr), sum(r[1] == "spurious" for r in rr)))
    print("strongest missing features seen in both stars:")
    rr = sorted([r for r in rows if r[1] == "missing" and np.isfinite(r[2]) and np.isfinite(r[3])],
                key=lambda r: -(r[2] + r[3]))
    for r in rr[:20]:
        print("  {:.3f}  Sun {:.3f}  Arc {:.3f}".format(*r[:1], r[2], r[3]))
    print("wrote", arg.out, len(rows), "features")


if __name__ == "__main__":
    main()
