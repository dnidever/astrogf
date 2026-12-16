"""Catalogue the atlas features a list's model gets wrong: missing absorption and spurious absorption.

Usage
-----
::

    python -m astrogf.missing NAME OUT.txt [--iter N] [--max-boost 2.5]

``NAME`` is a list synthesized by ``astrogf.listcmp run`` (e.g. ``fit2``); its models (velocity + continuum fit
per chunk, :func:`astrogf.listcmp.chunk_models`) are compared with the atlases. ``--iter``: state whose active
parameters count as "fitted" (its setup must be the one in ``AGF_ROOT``).

Notes
-----
Per star and chunk, the residual r = atlas - model on usable pixels (no tellurics, no deep cores) is smoothed
over ~0.05 Angstrom. Local extrema beyond ``THR`` (star ``feat``: Sun 0.015, giants 0.03) are features, at rest
wavelength lambda / (1 + v/c):

- ``missing``: r < -THR, no line of the starting list within ``TOL`` could reach the feature's depth with at
  most ``MAX_BOOST`` dex more gf, and no fitted line is within ``TOL``. Most likely a line absent from the list
  (or one with a wrong wavelength).
- ``poor``: r < -THR next to a fitted parameter: wrong wavelength, blend, bound, NLTE, ...
- ``weak``: r < -THR, and unfitted lines within ``TOL`` could make it (:mod:`astrogf.rescue` candidates).
- ``spurious``: r > +THR where the model itself absorbs: absorption the atlas does not show.

Features are merged across stars when their rest wavelengths agree within 0.04 Angstrom. Output columns: wave,
type, depth per star (negative = model too deep, for spurious), nearest list lines (species, gf, E_low). The
ratio of the giant and solar depths hints at the carrier: much deeper in the giants means low excitation, a
neutral of a low-ionisation element or a molecule; comparable means a high-excitation neutral; deeper in the Sun
means an ion.
"""
import argparse
import numpy as np
from . import config as C
from . import lines as L
from . import listcmp as X
from .setup import proxy

CL = 299792.458
SL = list(C.STARS)
THR = {s: v["feat"][0] for s, v in C.ALL_STARS.items()}      # per star: agf_config STARS "feat"
TOL = {s: v["feat"][1] for s, v in C.ALL_STARS.items()}
DMIN = {s: v["feat"][2] for s, v in C.ALL_STARS.items()}


def extrema(ow, res, thr):
    """Local extrema of a smoothed residual.

    Parameters
    ----------
    ow : numpy.ndarray
        Wavelengths.
    res : numpy.ndarray
        Residual (NaN where unusable).
    thr : float
        Threshold.

    Returns
    -------
    rs : numpy.ndarray
        Residual smoothed over ~0.05 Angstrom (NaN where < 70 % of the box is usable).
    lo, hi : numpy.ndarray
        Indices of minima below -thr and maxima above +thr.
    """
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
    """Command-line entry point (``python -m astrogf.missing``); see the module docstring."""
    ap = argparse.ArgumentParser()
    ap.add_argument("name"); ap.add_argument("out")
    ap.add_argument("--iter", type=int, default=None)
    ap.add_argument("--max-boost", type=float, default=2.5)
    arg = ap.parse_args()
    X.G["obs"] = X.load_obs()
    a = L.read(C.ATOMLIST)
    idx = L.sublist(a, C.WMIN - 5, C.WMAX + 5)
    w = a["v"][idx, 0] * 10.0
    prs = {s: proxy(a, idx, s) for s in X.ABL}
    fitted = np.zeros(len(idx), bool)
    if arg.iter is not None:
        fam = C.load_families()
        st = dict(np.load(C.STATEDIR + "iter{:02d}.npz".format(arg.iter)))
        for f in np.unique(st["p_fam"][st["p_active"]]):
            m = fam["flat"][fam["off"][f]:fam["off"][f + 1]] - idx[0]
            fitted[m[(m >= 0) & (m < len(idx))]] = True
    # the comparison synthesis uses the chunking it was run with (runs/listcmp in this AGF_ROOT)
    ch = X.load_chunks()
    have = X.available()
    feats = []                                              # (wave, star, type, depth)
    for star in X.ABL:
        ab = X.ABL[star][-1]                                # "fit" where the star's abundances are fitted
        for c in sorted(have.get((arg.name, star, ab), [])):
            r = X.chunk_models(c, star, [(arg.name, ab)], ch["f0"][c], ch["f1"][c])
            if r is None:
                continue
            ow, of, owt, use, mods = r
            M, v = mods[(arg.name, ab)]
            o = X.G["obs"][star]
            T = np.interp(ow, o["wave"], o["tell"].astype(float)) if "tell" in o else np.ones(len(ow))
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
                feats.append((float(lr), star, typ, D, float(T[i])))
            for i in hi:
                if not (ch["c0"][c] <= ow[i] < ch["c1"][c]):
                    continue
                if M[i] / np.median(M[max(0, i - 200):i + 200]) > 1 - THR[star]:
                    continue                                 # model has no absorption here: continuum issue
                feats.append((float(ow[i] / (1 + v / CL)), star, "spurious", -float(rs[i]), float(T[i])))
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
    for i, (wv, star, typ, D, T) in enumerate(feats):
        if used[i]:
            continue
        grp, seen = [i], {star}
        for j in range(i + 1, len(feats)):
            if feats[j][0] - wv > 0.04:
                break
            if not used[j] and feats[j][1] not in seen and (feats[j][2] == "spurious") == (typ == "spurious"):
                grp.append(j); seen.add(feats[j][1])
        used[grp] = True
        ds = {feats[g][1]: feats[g][3] for g in grp}
        t = min((feats[g][2] for g in grp), key=lambda q: rank[q])
        k = np.argsort(np.abs(w - wv))[:3]
        near = ";".join("{:.3f}:{}:{:+.2f}:{:.2f}eV".format(w[q], X.species(a["v"][idx[q], 1]) if hasattr(X, "species") else a["v"][idx[q], 1],
                                                          a["v"][idx[q], 2], min(abs(a["v"][idx[q], 3]), abs(a["v"][idx[q], 5])) / 8065.54)
                        for q in k)
        tmin = min(feats[g][4] for g in grp)
        rows.append((np.mean([feats[g][0] for g in grp]), t, [ds.get(s, np.nan) for s in SL], near, tmin))
    with open(arg.out, "w") as fh:
        fh.write("# wave(A,air,rest) type " + " ".join("depth_" + s for s in SL) +
                 " tell_min nearest_list_lines(wave:species:loggf:Elow)\n"
                 "# tell_min: lowest telluric transmission at the feature among the stars that show it (< 0.9: suspect)\n")
        for r in rows:
            fh.write("{:.3f} {:8s} {} {:5.2f} {}\n".format(r[0], r[1], " ".join("{:6.3f}".format(d) for d in r[2]), r[4], r[3]))
    nst = lambda r: int(np.isfinite(r[2]).sum())
    print("features by type (total; seen in 1 / 2 / 3+ stars; per star):")
    for t in ("missing", "poor", "weak", "spurious"):
        rr = [r for r in rows if r[1] == t]
        print("  {:8s} {:5d}  ({:4d} / {:4d} / {:4d})  ".format(t, len(rr), sum(nst(r) == 1 for r in rr),
              sum(nst(r) == 2 for r in rr), sum(nst(r) >= 3 for r in rr)) +
              " ".join("{} {}".format(s, sum(np.isfinite(r[2][k]) for r in rr)) for k, s in enumerate(SL)))
    print("by band (missing / poor / spurious):")
    for b0, b1 in ((9000, 11300), (11300, 13500), (13500, 15000), (15000, 17000), (17000, 18000)):
        rr = [r for r in rows if b0 <= r[0] < b1]
        print("  {:5d}-{:5d}  {:4d} {:4d} {:4d}".format(b0, b1, sum(r[1] == "missing" for r in rr),
                                                     sum(r[1] == "poor" for r in rr), sum(r[1] == "spurious" for r in rr)))
    print("missing features by number of stars, telluric-clean (tell_min >= 0.9) / suspect:")
    for n in (1, 2, 3, 4):
        rr = [r for r in rows if r[1] == "missing" and nst(r) == n]
        print("  {} star(s): {:4d} clean, {:4d} suspect".format(n, sum(r[4] >= 0.9 for r in rr), sum(r[4] < 0.9 for r in rr)))
    print("strongest missing features seen in two or more stars:")
    rr = sorted([r for r in rows if r[1] == "missing" and nst(r) >= 2], key=lambda r: -np.nansum(r[2]))
    for r in rr[:20]:
        print("  {:.3f}  T {:4.2f}  ".format(r[0], r[4]) + "  ".join("{} {:.3f}".format(s, d) for s, d in zip(SL, r[2]) if np.isfinite(d)))
    print("wrote", arg.out, len(rows), "features")


if __name__ == "__main__":
    main()
