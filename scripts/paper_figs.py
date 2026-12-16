"""Paper figures for the astrogf line-list paper. Run on Tempest from ~/turbo/astrogf.
usage: python scripts/paper_figs.py coverage|cn|dgf|chi2|lab|exyj|exh OUTDIR
"""
import os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.linewidth": 0.6, "xtick.direction": "in",
                     "ytick.direction": "in", "xtick.top": True, "ytick.right": True, "legend.frameon": False,
                     "axes.titlesize": 9, "savefig.dpi": 200})
# fixed star -> colour assignment (categorical order, never cycled)
STARC = {"sun": "#257de0", "arcturus": "#f47230", "aldebaran": "#00b894", "epseri": "#f2a600",
         "dubhe": "#ee7fac", "tenleo": "#008a17"}
NAME = {"sun": "Sun", "arcturus": "Arcturus", "aldebaran": "Aldebaran", "epseri": r"$\epsilon$ Eri",
        "dubhe": "Dubhe", "tenleo": "10 Leo"}
INK, INK2 = "#191919", "#666666"
G140H = (9700, 18900)


def save(fig, out, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, name + "." + ext), bbox_inches="tight")
    print("wrote", os.path.join(out, name + ".pdf"))


def coverage(out):
    stars = ["sun", "arcturus", "aldebaran", "epseri", "dubhe", "tenleo"]
    fig, axs = plt.subplots(len(stars), 1, figsize=(7.0, 5.2), sharex=True)
    edges = np.arange(9000, 18201, 20.0)
    for ax, s in zip(axs, stars):
        d = np.load("obs_v2/%s.npz" % s)
        w, ok = d["wave"], d["ok"]
        idx = np.digitize(w, edges) - 1
        n = np.bincount(idx[(idx >= 0) & (idx < len(edges) - 1)], minlength=len(edges) - 1)
        k = np.bincount(idx[ok & (idx >= 0) & (idx < len(edges) - 1)], minlength=len(edges) - 1)
        frac = np.where(n > 0, k / np.maximum(n, 1), 0)
        ax.fill_between(edges[:-1], 0, frac, step="post", color=STARC[s], lw=0)
        ax.set_ylim(0, 1.05); ax.set_yticks([0, 1])
        tot = ok[(w >= 9000) & (w < 18000)].mean()
        ax.text(1.01, 0.62, NAME[s], transform=ax.transAxes, color=INK, fontsize=8.5, va="center")
        ax.text(1.01, 0.25, "%.0f%%" % (100 * tot), transform=ax.transAxes, color=INK2, fontsize=7.5, va="center")
        for x in G140H:
            ax.axvline(x, color=INK2, lw=0.5, ls=":")
    axs[len(stars) // 2].set_ylabel("usable fraction (20 Å bins)")
    axs[-1].set_xlabel("wavelength (Å, air)")
    axs[0].set_title("usable pixels per star (percentage: 9000\u201318000 \u00c5); dotted: G140H/F100LP blue limit", color=INK2, fontsize=8, loc="left")
    axs[-1].set_xlim(9000, 18200)
    fig.subplots_adjust(hspace=0.08)
    save(fig, out, "fig_coverage")


def cn(out):
    os.environ["AGF_ROOT"] = os.path.expanduser("~/turbo/astrogf/fit18")
    os.environ["AGF_STARS"] = "sun,arcturus"
    os.environ["AGF_STARFIT"] = os.path.expanduser("~/turbo/astrogf/fit18/starfit")
    from astrogf import listcmp as LC
    LC.G["obs"] = LC.load_obs()
    ch = LC.load_chunks()
    rec = np.load("fit18/diag/cnwave_yj_fit18.npy", allow_pickle=True).item()["sun"]
    rec = rec[np.argsort(-rec[:, 2])]
    pick = []
    for r in rec:
        if all(abs(r[0] - p[0]) > 30 for p in pick):
            pick.append(r)
        if len(pick) == 4:
            break
    pick = sorted(pick, key=lambda r: r[0])
    variants = [("fit18", "GAS07 (C 8.39, N 7.78, O 8.66)", "#666666", "--"),
                ("m22", "Magg+22 (C 8.56, N 7.98, O 8.77)", "#f47230", "-"),
                ("cnoy2B", "1D-molecular (C 8.36, N 8.09, O 8.92)", "#257de0", "-")]
    fig, axs = plt.subplots(1, 4, figsize=(7.2, 2.3), sharey=True)
    for ax, r in zip(axs, pick):
        wc, c = r[0], int(r[-1])
        f0, f1 = wc - 0.9, wc + 0.9
        cm = LC.chunk_models(c, "sun", [(v[0], "start") for v in variants], f0, f1)
        ow, of, owt, use, mods = cm
        ax.plot(ow - wc, of, color=INK, lw=0.9, label="Sun (NSO disk centre)")
        for v in variants:
            ax.plot(ow - wc, mods[(v[0], "start")][0], color=v[2], ls=v[3], lw=0.9, label=v[1])
        ax.axvline(0, color=INK2, lw=0.4, ls=":")
        ax.set_xlim(-0.9, 0.9)
        ax.set_title("CN %.2f Å" % wc)
        ax.set_xlabel(r"$\Delta\lambda$ (Å)")
    axs[0].set_ylabel("normalized intensity")
    axs[0].legend(loc="lower left", bbox_to_anchor=(0.0, 1.13), ncol=2, fontsize=7.5)
    fig.subplots_adjust(wspace=0.06)
    save(fig, out, "fig_cn")


def dgf(out):
    from astrogf import lines as L
    sets = [("Y/J (fit22)", "lists/gfATO_dr17yjp.19.11", "lists/gfATOfit22.19.11", (9000, 14280)),
            ("H (fit20c)", "lists/gfATO_dr17pslw2.19.11", "lists/gfATOfit20c.19.11", (14280, 18000))]
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.6))
    bins = np.arange(-2.5, 3.51, 0.1)
    for (lab, f0, f1, (w0, w1)), col in zip(sets, ["#257de0", "#f47230"]):
        a, b = L.read(f0), L.read(f1)
        w = a["v"][:, 0] * 10
        d = b["v"][:, 2] - a["v"][:, 2]
        m = (w >= w0) & (w < w1) & (np.abs(d) > 1e-3)
        # one entry per family: identical (species, Elow, shift) within 2 A count once
        key = np.round(w[m] / 2).astype(int) * 1e6 + np.round(a["v"][m, 1] * 100) * 10 + np.round(d[m], 3)
        _, u = np.unique(key, return_index=True)
        dd = d[m][u]; el = a["v"][m, 3][u] / 8065.54
        axs[0].hist(dd, bins=bins, histtype="step", color=col, lw=1.0, label="%s: %d, median %+.2f" % (lab, len(dd), np.median(dd)))
        axs[1].scatter(el, dd, s=3, color=col, alpha=0.35, lw=0, label=lab, rasterized=True)
        print(lab, "families changed", len(dd), "median", np.median(dd), "|d|>1:", (np.abs(dd) > 1).mean())
    axs[0].set_yscale("log"); axs[0].set_xlabel(r"$\Delta\log gf$ (calibrated $-$ starting)"); axs[0].set_ylabel("line families")
    axs[0].legend(loc="upper right", fontsize=7)
    axs[1].axhline(0, color=INK2, lw=0.5)
    axs[1].set_xlabel(r"$E_{\rm low}$ (eV)"); axs[1].set_ylabel(r"$\Delta\log gf$")
    axs[1].legend(loc="upper left", fontsize=7, markerscale=3)
    fig.subplots_adjust(wspace=0.3)
    save(fig, out, "fig_dgf")


def readchunks(f):
    rows = [l.split() for l in open(f) if not l.startswith("#")]
    out = {}
    for r in rows:
        if r[2] != "start":
            continue
        out.setdefault((r[0], r[1]), []).append((int(r[3]), 0.5 * (float(r[4]) + float(r[5])), int(r[6]), float(r[7]), float(r[8])))
    return {k: np.array(v) for k, v in out.items()}


def chi2fig(out):
    """chi2/pixel per chunk, starting vs calibrated list, one row per star"""
    yj, h = readchunks("fit22/diag/cmpfull_chunks.txt"), readchunks("fit20c/diag/cmpfull_chunks.txt")
    stars = ["sun", "arcturus", "aldebaran", "epseri", "dubhe", "tenleo"]
    calib = {"sun": "YJ,H", "arcturus": "YJ,H", "aldebaran": "H", "epseri": "H", "dubhe": "YJ", "tenleo": "YJ"}
    fig, axs = plt.subplots(len(stars), 1, figsize=(7.0, 7.2), sharex=True)
    for ax, s in zip(axs, stars):
        tot = []
        for band, D in (("YJ", yj), ("H", h)):
            if (s, "raw") not in D:
                continue
            r, c = D[(s, "raw")], D[(s, "cal")]
            assert np.all(r[:, 0] == c[:, 0])
            q = np.maximum(r[:, 2], 1)
            ax.scatter(r[:, 1], r[:, 3] / q, s=4, color="#b5b5b5", lw=0, rasterized=True, label="starting list" if band == "H" or s in ("dubhe", "tenleo") else None)
            ax.scatter(c[:, 1], c[:, 3] / q, s=4, color=STARC[s], lw=0, rasterized=True)
            ratio = r[:, 3].sum() / c[:, 3].sum()
            held = band not in calib[s]
            x0 = 11600 if band == "YJ" else 16200
            ax.text(x0, 1.03, (r"$\times$%.1f" % ratio) + (" (held out)" if held else ""), transform=ax.get_xaxis_transform(),
                    va="bottom", ha="center", fontsize=7.5, color=INK2 if not held else INK, fontweight="bold" if held else "normal")
            if held:
                lo, hi = (9000, 14280) if band == "YJ" else (14280, 18000)
                ax.axvspan(lo, hi, color="#f2f2f2", zorder=-5, lw=0)
        ax.set_yscale("log"); ax.set_ylim(0.3, 300)
        ax.text(1.01, 0.5, NAME[s], transform=ax.transAxes, color=INK, fontsize=8.5, va="center")
        ax.axvline(14280, color=INK2, lw=0.5, ls=":")
    axs[len(stars) // 2].set_ylabel(r"$\chi^2$ / pixel per chunk")
    axs[-1].set_xlabel("chunk centre wavelength (Å, air)")
    axs[-1].set_xlim(9000, 18100)
    fig.subplots_adjust(hspace=0.28)
    save(fig, out, "fig_chi2")


def examples(out, band):
    root, stars, chunks = (("fit22", ["sun", "arcturus", "dubhe", "tenleo"], (0, 264)) if band == "yj" else
                           ("fit20c", ["sun", "arcturus", "aldebaran", "epseri", "dubhe", "tenleo"], (264, 450)))
    os.environ["AGF_ROOT"] = os.path.expanduser("~/turbo/astrogf/" + root)
    os.environ["AGF_STARFIT"] = os.path.expanduser("~/turbo/astrogf/%s/starfit" % root)
    os.environ["AGF_STARS"] = ",".join(stars)
    from astrogf import listcmp as LC
    LC.G["obs"] = LC.load_obs()
    ch = LC.load_chunks()
    D = readchunks("%s/diag/cmpfull_chunks.txt" % root)
    # chunk with the largest worst-star improvement among chunks that every star covers well
    best = None
    for c in range(*chunks):
        rat = []
        for s in stars:
            r, k = D.get((s, "raw")), D.get((s, "cal"))
            if r is None or c not in r[:, 0]:
                rat = None; break
            i = np.where(r[:, 0] == c)[0][0]
            if r[i, 2] < 0.6 * len(np.where(r[:, 0] == c)[0]) * 300:
                pass
            if r[i, 2] < 250:
                rat = None; break
            rat.append(r[i, 3] / k[i, 3])
        if rat and (best is None or np.min(rat) > best[0]):
            best = (np.min(rat), c)
    c = int(os.environ.get("FIGCHUNK", best[1]))
    f0, f1 = ch["f0"][c], ch["f1"][c]
    # 6 A window with the largest summed squared difference between the two lists
    res = {}
    for s in stars:
        res[s] = LC.chunk_models(c, s, [("raw", "start"), ("cal", "start")], f0, f1)
    grid = np.arange(f0, f1 - 6, 0.25)
    score = [sum(np.sum((res[s][4][("raw", "start")][0] - res[s][4][("cal", "start")][0])[(res[s][0] >= g) & (res[s][0] < g + 6)] ** 2)
                 for s in stars if res[s] is not None) for g in grid]
    g = grid[int(np.argmax(score))]
    w0 = float(os.environ.get("FIGW0", g))
    fig, ax = plt.subplots(1, 1, figsize=(7.0, 0.9 + 0.8 * len(stars)))
    ax.ticklabel_format(useOffset=False, axis="x")
    for j, s in enumerate(stars):
        ow, of, owt, use, mods = res[s]
        m = (ow >= w0) & (ow < w0 + 6)
        off = -0.75 * j
        brk = np.where(np.diff(ow[m]) > 0.1)[0] + 1
        for seg in np.split(np.arange(m.sum()), brk):
            ax.plot(ow[m][seg], of[m][seg] + off, color=INK, lw=0.8, label="observed" if j == 0 and seg[0] == 0 else None)
        for seg in np.split(np.arange(m.sum()), brk):
            first = j == 0 and seg[0] == 0
            ax.plot(ow[m][seg], mods[("raw", "start")][0][m][seg] + off, color="#9a9a9a", lw=0.8, ls="--", label="starting list" if first else None)
            ax.plot(ow[m][seg], mods[("cal", "start")][0][m][seg] + off, color=STARC[s], lw=1.0, label="calibrated list" if first else None)
        ax.text(w0 + 6.05, 1.0 + off, NAME[s], color=INK, fontsize=8.5, va="center")
    ax.set_xlim(w0, w0 + 6)
    ax.set_xlabel("wavelength (Å, air)"); ax.set_ylabel("normalized flux + offset")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, fontsize=7.5)
    print("chunk", c, "window", w0, "min ratio", best)
    save(fig, out, "fig_ex_" + band)


def labfig(out):
    """left: pulls of lab-prior families against their lab values; right: our H-band offsets vs APOGEE DR17's"""
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.8))
    bins = np.arange(-3, 3.01, 0.25)
    for r, lab, col in (("fit22", "Y/J", "#257de0"), ("fit20c", "H", "#f47230")):
        st = np.load(r + "/state/iter07.npz")
        m = (st["p_type"] == 0) & st["p_active"] & st["p_lab"]
        pull = (st["p_val"] - st["p_cen"])[m] / st["p_sig"][m]
        axs[0].hist(np.clip(pull, -2.99, 2.99), bins=bins, histtype="step", lw=1.0, color=col,
                    label="%s: %d lines, rms %.2f" % (lab, m.sum(), np.sqrt(np.mean(pull ** 2))))
    axs[0].set_xlabel(r"(fitted $-$ laboratory) / $\sigma_{\rm lab}$")
    axs[0].set_ylabel("lab-prior families")
    axs[0].set_yscale("log"); axs[0].set_ylim(0.8, 600)
    axs[0].legend(loc="upper left", fontsize=7)
    axs[0].axvline(-2, color=INK2, lw=0.5, ls=":"); axs[0].axvline(2, color=INK2, lw=0.5, ls=":")
    d = np.loadtxt("fit20c/diag/iter07_vs_dr17.txt")
    g = d[d[:, 2] == 0]
    m = np.abs(g[:, 3]) > 0.05
    x, y = g[m, 3], g[m, 4]
    axs[1].scatter(x, y, s=4, color="#f47230", alpha=0.4, lw=0, rasterized=True)
    lim = (-1.6, 1.6)
    axs[1].plot(lim, lim, color=INK2, lw=0.6, ls="--")
    axs[1].axhline(0, color=INK2, lw=0.4); axs[1].axvline(0, color=INK2, lw=0.4)
    axs[1].set_xlim(lim); axs[1].set_ylim(lim)
    axs[1].set_xlabel(r"APOGEE DR17 $-$ starting $\log gf$")
    axs[1].set_ylabel(r"this work $-$ starting $\log gf$")
    axs[1].text(0.04, 0.96, "H band, %d families\n$r=%.2f$, same sign %.0f%%" % (m.sum(), np.corrcoef(x, y)[0, 1],
                100 * np.mean((np.sign(x) == np.sign(y)) & (np.abs(y) > 0.02))), transform=axs[1].transAxes, va="top", fontsize=7.5)
    fig.subplots_adjust(wspace=0.3)
    save(fig, out, "fig_lab")


if __name__ == "__main__":
    what, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    {"coverage": coverage, "cn": cn, "dgf": dgf, "chi2": chi2fig, "lab": labfig,
     "exyj": lambda o: examples(o, "yj"), "exh": lambda o: examples(o, "h")}[what](out)
