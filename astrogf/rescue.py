"""Find absorption the current model cannot explain and the (far too weak) lines that could explain it.

Usage
-----
::

    python -m astrogf.rescue NAME OUT.txt [--iter N] [--max-boost 2.5] [--allow-uncovered]

``NAME`` is a list synthesized by ``astrogf.listcmp run`` (e.g. ``final``); its models are compared with the
atlases. The output feeds ``astrogf.setup --rescue``.

Notes
-----
Why: a line whose starting log gf is too low by 1-2 dex barely responds to a 0.2 dex perturbation, so the first
Jacobian iteration judges it unconstrained and freezes it (or it never passes the candidate threshold), and the
residual mask then hides the missing absorption. This step looks for that absorption directly.

Per star and chunk: residual r = atlas - model on usable pixels, smoothed over ~0.05 Angstrom. Each local
minimum below -THR is a deficit feature. Lines of the starting list within +-TOL of it (in the star's rest
frame) that are not already active parameters are candidates if they could reach the detection level with at
most ``MAX_BOOST`` dex more gf. The candidate with the largest proxy wins (a feature already next to an active
parameter is left to the fit). Its starting boost comes from a linear curve of growth,
depth ~ DMIN 10**(proxy - PROXY_MIN), DMIN being the depth at the candidate threshold: boost = log10((D + d) / d);
a line that would need more than ``MAX_BOOST`` is not taken. Lines found in several stars get the mean boost. A
line found in one star only is dropped if, at that boost, it would exceed the detection level in another star, or
if no other star has usable pixels there (such features are often telluric residuals in one atlas).
"""
import sys, argparse
import numpy as np
from . import config as C
from . import lines as L
from . import listcmp as X
from .setup import proxy

CL = 299792.458
THR = {s: v["feat"][0] for s, v in C.ALL_STARS.items()}      # per star: agf_config STARS "feat"
TOL = {s: v["feat"][1] for s, v in C.ALL_STARS.items()}
DMIN = {s: v["feat"][2] for s, v in C.ALL_STARS.items()}


def main():
    """Command-line entry point (``python -m astrogf.rescue``); see the module docstring."""
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("out")
    ap.add_argument("--iter", type=int, default=18, help="state whose active parameters are left to the fit")
    ap.add_argument("--max-boost", type=float, default=2.5)
    ap.add_argument("--allow-uncovered", action="store_true",
                    help="keep one-star detections where the other star has no usable pixels (default: drop them)")
    arg = ap.parse_args()
    X.G["obs"] = X.load_obs()
    ch = X.load_chunks()
    fam = C.load_families()
    st = dict(np.load(C.STATEDIR + "iter{:02d}.npz".format(arg.iter)))
    a = L.read(C.ATOMLIST)
    active_lines = set()
    for f in np.unique(st["p_fam"][st["p_active"] & (st["p_type"] == 0)]):
        active_lines.update(fam["flat"][fam["off"][f]:fam["off"][f + 1]].tolist())
    cur = np.zeros(len(a))                                  # current gf offsets of every line (state ITER)
    for f, t, v in zip(st["p_fam"], st["p_type"], st["p_val"]):
        if t == 0:
            cur[fam["flat"][fam["off"][f]:fam["off"][f + 1]]] += v
    idx = L.sublist(a, C.WMIN - 5, C.WMAX + 5)
    w = a["v"][idx, 0] * 10.0
    found = {}                                              # line index -> list of (star, depth, boost, wave)
    have = X.available()
    prs = {s: proxy(a, idx, s) + cur[idx] for s in X.ABL}
    for star in X.ABL:
        ab = X.ABL[star][-1]                                # "fit" where the star's abundances are fitted
        pr = prs[star]
        chunks = sorted(have.get((arg.name, star, ab), []))
        nfeat = nres = 0
        for c in chunks:
            r = X.chunk_models(c, star, [(arg.name, ab)], ch["f0"][c], ch["f1"][c])
            if r is None:
                continue
            ow, of, owt, use, mods = r
            M, v = mods[(arg.name, ab)]
            res = np.where(use, of - M, np.nan)
            dl = np.median(np.diff(ow))
            n = max(1, int(round(0.05 / dl)))
            ker = np.ones(n) / n
            good = np.isfinite(res)
            rs = np.convolve(np.where(good, res, 0), ker, "same") / np.maximum(np.convolve(good, ker, "same"), 1e-9)
            rs[np.convolve(good, ker, "same") < 0.7] = np.nan
            mn = (rs[1:-1] < rs[:-2]) & (rs[1:-1] <= rs[2:]) & (rs[1:-1] < -THR[star])
            for i in np.where(mn)[0] + 1:
                if not (ch["c0"][c] <= ow[i] < ch["c1"][c]):
                    continue
                nfeat += 1
                lr = ow[i] / (1 + v / CL)
                k = np.where(np.abs(w - lr) < TOL[star])[0]
                if len(k) == 0:
                    continue
                if any(int(idx[j]) in active_lines and pr[j] > C.PROXY_MIN[star] - 0.5 for j in k):
                    continue                                 # an active parameter is there: the fit's business
                k = k[(pr[k] + arg.max_boost > C.PROXY_MIN[star]) & np.array([int(idx[j]) not in active_lines for j in k])]
                if len(k) == 0:
                    continue
                j = k[np.argmax(pr[k])]
                D = float(-rs[i])
                d = DMIN[star] * 10 ** (pr[j] - C.PROXY_MIN[star])
                boost = float(max(np.log10((D + d) / d), 0.1))
                if boost > arg.max_boost:
                    continue                                 # this line cannot make the feature
                found.setdefault(int(idx[j]), []).append((star, D, boost, float(lr)))
                nres += 1
        print("{}: {} chunks, {} deficit features, {} assigned to a candidate line".format(star, len(chunks), nfeat, nres))
    # consistency with the other stars: a line found in some stars must stay below the detection level in every
    # other star that has usable pixels at the line, at the boost the detecting stars ask for. A line found in
    # one star only, with no other star covering it, cannot be confirmed and is dropped (e.g. Arcturus-only in a
    # telluric band where the Sun atlas has a gap), unless --allow-uncovered.
    nrej = nunc = 0
    for li in list(found):
        ent = found[li]
        boost = np.mean([e[2] for e in ent])
        j = li - idx[0]
        ncov, rej = len({e[0] for e in ent}), False
        for s in X.G["obs"]:
            if any(e[0] == s for e in ent):
                continue
            o = X.G["obs"][s]
            i0, i1 = np.searchsorted(o["wave"], [w[j] - 0.1, w[j] + 0.1])
            if i1 - i0 < 5 or o["ok"][i0:i1].mean() < 0.5:
                continue
            ncov += 1
            if DMIN[s] * 10 ** (prs[s][j] + boost - C.PROXY_MIN[s]) > THR[s]:
                rej = True
                break
        if rej:
            del found[li]; nrej += 1
        elif ncov < 2 and not arg.allow_uncovered:
            del found[li]; nunc += 1
    print("rejected {} lines that would appear where the other star shows no deficit, {} found in one star where the "
          "other has no usable pixels; {} left".format(nrej, nunc, len(found)))
    with open(arg.out, "w") as fh:
        fh.write("# line_index wave(A) code Elow(cm-1) loggf_start cur_offset boost_total stars depths\n")
        for li in sorted(found, key=lambda q: a["v"][q, 0]):
            ent = found[li]
            boost = np.mean([e[2] for e in ent])
            tot = float(np.clip(cur[li] + boost, None, arg.max_boost))
            fh.write("{} {:.3f} {:.2f} {:.1f} {:+.3f} {:+.3f} {:+.3f} {} {}\n".format(
                li, a["v"][li, 0] * 10, a["v"][li, 1], min(abs(a["v"][li, 3]), abs(a["v"][li, 5])), a["v"][li, 2],
                cur[li], tot, ",".join(e[0] for e in ent), ",".join("{:.3f}".format(e[1]) for e in ent)))
    print("wrote", arg.out, len(found), "lines")


if __name__ == "__main__":
    main()
