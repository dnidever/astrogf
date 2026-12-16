"""Compare whole atomic lists on the benchmark-star atlases (STARS) (e.g. starting list vs calibrated list vs APOGEE DR17).

usage:
  python -m astrogf.listcmp run NCPU name=LIST.11[@W0:W1] [name=LIST.11 ...] [--iter N] [--chunks I0:I1]
      Synthesizes every model corner of each chunk with each list (lines within the list's own wavelength coverage
      W0:W1 only, e.g. dr17=dr17atoms.11@15000:17000). Lists without the 999999.9999 nm end record get one. Stars with fitted abundances (fit_abund) are synthesized
      twice per list: with the starting abundances ("start") and with the abundances fitted at state ITER ("fit").
  python -m astrogf.listcmp chi2 [--out diag/listcmp] [--lists a,b,c]
      Per chunk and per star: corner interpolation, Gaussian broadening (STARS fwhm), then a fit of velocity and a
      linear continuum for each list separately. chi2 uses one common pixel set for all lists: usable atlas pixels
      that are not deep cores (< DEEP_CORE) in any list's model. No residual clipping. Writes OUT_chunks.txt and
      prints the totals.
  python -m astrogf.listcmp plot W0 W1 [--out FILE.png] [--lists a,b,c] [--abund start|fit] [--changes LIST.11 [--base BASE.11]]
      Atlas and each list's model (after the same nuisance fit) for both stars over [W0, W1], with residuals.
      --changes LIST.11 (a calibrated list from astrogf.apply) marks every line that differs from the starting
      list (see mark_changes).

The molecular lists, atmospheres and broadening are the same for every atomic list (agf_config), so differences
come from the atomic list alone.
"""
import os, sys, argparse, shutil, tempfile, time, glob
from multiprocessing import Pool
import numpy as np
from . import config as C
from . import lines as L

CL = 299792.458
OUT = C.RUNDIR + "listcmp/"
ABL = {s: (["start", "fit"] if C.STARS[s]["fit_abund"] else ["start"]) for s in C.STARS}   # abundance modes per star


def load_obs():
    return {s: dict(np.load(C.OBSDIR + s + ".npz")) for s in C.STARS if os.path.exists(C.OBSDIR + s + ".npz")}


def load_chunks():
    """The chunking the comparison synthesis was run with (saved in OUT on the first run), so that a later setup
    in the same AGF_ROOT, or another AGF_ROOT reading these models, uses the right windows."""
    f = OUT + "chunks.npz"
    return dict(np.load(f if os.path.exists(f) else C.SETUPDIR + "chunks.npz"))
G = {}


def kernel(fwhm, dlnl):
    s = fwhm / CL / 2.3548 / dlnl
    x = np.arange(-int(5*s) - 1, int(5*s) + 2)
    k = np.exp(-0.5 * (x / s) ** 2)
    return k / k.sum()


def conv(y, k):
    n = len(k) // 2
    return np.convolve(np.concatenate([np.full(n, y[0]), y, np.full(n, y[-1])]), k, "valid")


# ------------------------------------------------------------------------------------------------ synthesis
def task(job):
    name, c, star, ab, corner = job
    out = OUT + "tmp/{}_{}_{}_c{:04d}_k{}.npz".format(name, star, ab, c, corner)
    if os.path.exists(out):
        return job, True
    from . import synth as S
    a = G["lists"][name]
    s0, s1 = float(G["ch"]["s0"][c]), float(G["ch"]["s1"][c])
    idx = L.sublist(a, s0 - C.SUBLIST_PAD, s1 + C.SUBLIST_PAD)
    sub = np.concatenate([a[idx], G["sentinel"]])           # end record at 999999.9999 nm
    wd = tempfile.mkdtemp(prefix="lcm", dir=C.WORKDIR)
    try:
        fn = wd + "/sub.11"
        L.write(fn, sub)
        wave, spec = S.run(star, fn, s0, s1, corner, G["abund"][(star, ab)])
        np.savez(out, wave=wave, spec=spec)
        ok = True
    except Exception as e:                                   # noqa: BLE001
        ok = repr(e)
    finally:
        shutil.rmtree(wd, ignore_errors=True)
    return job, ok


def run(arg):
    ch = load_chunks()
    if not os.path.exists(OUT + "chunks.npz"):
        os.makedirs(OUT, exist_ok=True)
        np.savez(OUT + "chunks.npz", **ch)
    st = dict(np.load(C.STATEDIR + "iter{:02d}.npz".format(arg.iter)))
    lists, cover = {}, {}
    for spec in arg.lists:
        name, rest = spec.split("=", 1)
        fn, _, rng = rest.partition("@")
        lists[name] = L.read(os.path.expanduser(fn))
        if lists[name]["v"][-1, 0] > 9e5:
            G["sentinel"] = lists[name][-1:].copy()
        cover[name] = tuple(map(float, rng.split(":"))) if rng else (C.WMIN, C.WMAX)
    if "sentinel" not in G:
        G["sentinel"] = L.read(C.ATOMLIST)[-1:].copy()
    G.update(ch=ch, lists=lists, abund={(s, ab): C.abundances(s, C.state_abund(st, s) if ab == "fit" else None)
                                        for s in C.STARS for ab in ABL[s]})
    os.makedirs(OUT + "tmp/", exist_ok=True); os.makedirs(C.WORKDIR, exist_ok=True)
    nc = len(ch["c0"])
    c0, c1 = (0, nc) if arg.chunks is None else map(int, arg.chunks.split(":"))
    jobs = []
    for name in lists:
        w0, w1 = cover[name]
        for c in range(c0, c1):
            if ch["c0"][c] < w0 or ch["c1"][c] > w1:
                continue
            for star, abl in ABL.items():
                for ab in abl:
                    for k in range(len(C.STARS[star]["corners"])):
                        jobs.append((name, c, star, ab, k))
    print("jobs", len(jobs), flush=True)
    t0 = time.time(); nf = 0
    with Pool(arg.ncpu) as pool:
        for i, (job, ok) in enumerate(pool.imap_unordered(task, jobs, chunksize=2)):
            if ok is not True:
                nf += 1
                print("FAILED", job, ok, flush=True)
            if (i + 1) % 500 == 0:
                print("{} / {} done, {:.0f} s".format(i + 1, len(jobs), time.time() - t0), flush=True)
    print("finished {} jobs, {} failed, {:.0f} s".format(len(jobs), nf, time.time() - t0))


# ------------------------------------------------------------------------------------------------ comparison
def available():
    """{(name, star, ab): set(chunks)} with all corners present"""
    have = {}
    for f in glob.glob(OUT + "tmp/*_k0.npz"):
        name, star, ab, cs, _ = os.path.basename(f)[:-4].rsplit("_", 4)
        c = int(cs[1:])
        if all(os.path.exists(f.replace("_k0.npz", "_k{}.npz".format(k))) for k in range(len(C.STARS[star]["corners"]))):
            have.setdefault((name, star, ab), set()).add(c)
    return have


def model(name, star, ab, c):
    s = C.STARS[star]
    sp = [np.load(OUT + "tmp/{}_{}_{}_c{:04d}_k{}.npz".format(name, star, ab, c, k)) for k in range(len(s["corners"]))]
    wave = sp[0]["wave"]
    B = sum(w * x["spec"].astype(float) for (_, w), x in zip(s["corners"], sp))
    return wave, conv(B, kernel(s["fwhm"], np.log(wave[1] / wave[0])))


def obs_window(star, f0, f1):
    o = G["obs"][star]
    i0, i1 = np.searchsorted(o["wave"], [f0, f1])
    w, f, ok = o["wave"][i0:i1], o["flux"][i0:i1].astype(float), o["ok"][i0:i1]
    sg = o["sigma"][i0:i1].astype(float) if "sigma" in o and C.STARS[star]["sigma"] <= 0 else C.STARS[star]["sigma"]
    wt = np.full(len(w), 1.0) / (sg**2 + C.STARS[star]["floor"]**2)
    if C.PER_ANGSTROM and len(w) > 2:
        wt *= np.clip(np.gradient(w), 0, 5*C.REF_DLAM) / C.REF_DLAM
    return w[ok], f[ok], wt[ok]


def nuisance(wave, Bb, ow, of, owt, vsys):
    """fit velocity and linear continuum; returns model on ow"""
    dB = np.gradient(Bb, wave)
    x = (ow - ow.mean()) / max(np.ptp(ow) / 2, 1e-6)
    v = vsys
    for _ in range(6):
        lm = ow / (1 + v / CL)
        m = np.interp(lm, wave, Bb)
        A = np.vstack([m, x * m]).T
        cf = np.linalg.lstsq(A * np.sqrt(owt)[:, None], of * np.sqrt(owt), rcond=None)[0]
        cont = cf[0] + cf[1] * x
        dv = -cont * np.interp(lm, wave, dB) * lm / CL
        res = of - cont * m
        num = np.sum(owt * dv * res) - (v - vsys) / C.VEL_PRIOR_SIG**2
        den = np.sum(owt * dv * dv) + 1 / C.VEL_PRIOR_SIG**2
        v += float(np.clip(num / den, -1.0, 1.0))
        v = float(np.clip(v, vsys - C.VEL_MAX, vsys + C.VEL_MAX))   # same limit as the line-list fit (solve)
    lm = ow / (1 + v / CL)
    m = np.interp(lm, wave, Bb)
    A = np.vstack([m, x * m]).T
    cf = np.linalg.lstsq(A * np.sqrt(owt)[:, None], of * np.sqrt(owt), rcond=None)[0]
    return (cf[0] + cf[1] * x) * m, m, v


def chunk_models(c, star, keys, f0, f1):
    ow, of, owt = obs_window(star, f0, f1)
    if len(ow) < 20:
        return None
    mods, use = {}, owt > 0
    for key in keys:
        wave, Bb = model(key[0], star, key[1], c)
        M, m, v = nuisance(wave, Bb, ow, of, owt, C.STARS[star]["vsys"])
        mods[key] = (M, v)
        use &= m >= C.DEEP_CORE
    return ow, of, owt, use, mods


def chi2(arg):
    G["obs"] = load_obs()
    ch = load_chunks()
    have = available()
    names = sorted({k[0] for k in have})
    if arg.lists:
        names = [n for n in names if n in arg.lists.split(",")]
    rows = []
    for star, abl in ABL.items():
        keys_all = [(n, ab) for n in names for ab in abl if (n, star, ab) in have]
        if not keys_all or star not in G["obs"]:
            continue
        for c in sorted(set.union(*[have[(n, star, ab)] for n, ab in keys_all])):
            keys = [k for k in keys_all if c in have[(k[0], star, k[1])]]
            r = chunk_models(c, star, keys, ch["f0"][c], ch["f1"][c])
            if r is None:
                continue
            ow, of, owt, use, mods = r
            for k in keys:
                M, v = mods[k]
                rows.append((star, k[0], k[1], c, float(ch["c0"][c]), float(ch["c1"][c]), int(use.sum()),
                             float(np.sum((owt * (of - M)**2)[use])), float(np.sqrt(np.mean(((of - M)**2)[use])))
                             if use.any() else np.nan, v, tuple(sorted(keys))))
    with open(arg.out + "_chunks.txt", "w") as fh:
        fh.write("# star list abund chunk w0 w1 npix chi2 rms vel\n")
        for r in rows:
            fh.write("{} {} {} {} {:.2f} {:.2f} {} {:.2f} {:.5f} {:+.3f}\n".format(*r[:10]))
    # totals over chunk sets common to the lists being compared
    def total(star, keys, sel=None):
        sets = [{r[3] for r in rows if r[0] == star and (r[1], r[2]) == k} for k in keys]
        common = set.intersection(*sets)
        if sel:
            common = {c for c in common if sel[0] <= ch["c0"][c] and ch["c1"][c] <= sel[1]}
        out = []
        for k in keys:
            rr = [r for r in rows if r[0] == star and (r[1], r[2]) == k and r[3] in common]
            n = sum(r[6] for r in rr); x = sum(r[7] for r in rr)
            out.append((k, len(common), n, x / max(n, 1), np.sqrt(sum(r[8]**2 * r[6] for r in rr) / max(n, 1))))
        return out
    print("chi2 per pixel (common pixels per chunk, nuisance fit per list, no clipping)")
    for star, abl in ABL.items():
        for ab in abl:
            ks = [(n, ab) for n in names if (n, star, ab) in have]
            if not ks:
                continue
            for lab, sel in (("all common chunks", None),):
                for k, nch, n, x, rms in total(star, ks, sel):
                    print("  {:8s} abund={:5s} list={:8s} chunks {:3d} npix {:7d}  chi2/pix {:7.3f}  rms {:.4f}".format(
                        star, ab, k[0], nch, n, x, rms))


SYM = {1: "H", 2: "He", 3: "Li", 4: "Be", 5: "B", 6: "C", 7: "N", 8: "O", 9: "F", 10: "Ne", 11: "Na", 12: "Mg",
       13: "Al", 14: "Si", 15: "P", 16: "S", 17: "Cl", 18: "Ar", 19: "K", 20: "Ca", 21: "Sc", 22: "Ti", 23: "V",
       24: "Cr", 25: "Mn", 26: "Fe", 27: "Co", 28: "Ni", 29: "Cu", 30: "Zn", 37: "Rb", 38: "Sr", 39: "Y", 40: "Zr",
       56: "Ba", 57: "La", 58: "Ce", 60: "Nd", 63: "Eu"}


def species(code):
    z = int(np.floor(code + 1e-6)); ion = int(round((code - z) * 100))
    return "{} {}".format(SYM.get(z, str(z)), "I" * (ion + 1))


def mark_changes(axes, stars, listfile, w0, w1, thr=0.02, base=None):
    """Ticks at every line that differs between the starting list and `listfile`, at the line's own wavelength,
    in each star's panel where the line is strong enough to see (proxy > PROXY_MIN - 0.5, at the new gf).
      red      gf changed (own parameter; label: species, delta gf, delta log gamma6)
      green    damping changed (own parameter)
      magenta  rescued line (was far too weak; started from astrogf.rescue)
      dashed   damping changed by the species-wide offset only (agf_apply --dmp-species), unlabelled
      cyan     line added to the starting list (astrogf.addlines; needs base=the merged list the fit started from,
               since listfile is compared with base line by line); label "+species"
    Labels go above the top panel; nearby lines of one species with the same changes share a label."""
    import matplotlib.transforms as mt
    from .setup import proxy
    a = L.read(base or C.ATOMLIST); b = L.read(listfile)
    idx = L.sublist(a, w0, w1)
    added = np.zeros(len(idx), bool)
    if base:
        s0 = L.read(C.ATOMLIST); i0 = L.sublist(s0, w0 - 1, w1 + 1)
        key0 = {(round(float(s0["v"][i, 1]), 2), int(round(s0["v"][i, 0] * 10000))) for i in i0}
        added = np.array([(round(float(a["v"][i, 1]), 2), int(round(a["v"][i, 0] * 10000))) not in key0
                          for i in idx], bool)
    dg = b["v"][idx, L.GF] - a["v"][idx, L.GF]
    dd = b["v"][idx, L.GW] - a["v"][idx, L.GW]
    ch = (np.abs(dg) > thr) | (np.abs(dd) > thr) | added
    rf = listfile[:-3] + "_rescued.npy"
    resc = set(np.load(rf).tolist()) if os.path.exists(rf) else set()
    spf = listfile[:-3] + "_species.txt"
    spo = {}
    if os.path.exists(spf):
        for l in open(spf):
            if not l.startswith("#"):
                t = l.split(); spo[round(float(t[0]), 2)] = float(t[1])
    vis = {s: proxy(b, idx, s) > C.PROXY_MIN[s] - 0.5 for s in stars}
    labels = []
    for k in np.where(ch)[0]:
        li, w = int(idx[k]), b["v"][idx[k], 0] * 10
        code = round(float(b["v"][idx[k], 1]), 2)
        sp_only = abs(dg[k]) <= thr and code in spo and abs(dd[k] - spo[code]) < 1e-3
        sp_only = sp_only and not added[k]
        col = "c" if added[k] else ("m" if li in resc else ("C2" if abs(dg[k]) <= thr else "C3"))
        for ax, s in zip(axes, stars):
            if not vis[s][k]:
                continue
            tr = mt.blended_transform_factory(ax.transData, ax.transAxes)
            if sp_only:
                ax.plot([w, w], [0.93, 1.0], color="C2", lw=0.8, ls=":", alpha=0.7, transform=tr, clip_on=False)
            else:
                ax.plot([w, w], [0.90, 1.0], color=col, lw=1.2, transform=tr, clip_on=False)
        if not sp_only and any(vis[s][k] for s in stars):
            txt = ("+" if added[k] else "") + species(code) + (" gf{:+.2f}".format(dg[k]) if abs(dg[k]) > thr else "") + \
                (" γ{:+.2f}".format(dd[k]) if abs(dd[k]) > thr else "")
            if labels and labels[-1][2] == txt and w - labels[-1][0] < 0.15:
                continue
            labels.append((w, col, txt))
    tr = mt.blended_transform_factory(axes[0].transData, axes[0].transAxes)
    for w, col, txt in labels:
        axes[0].text(w, 1.02, txt, rotation=90, fontsize=6, color=col, transform=tr, ha="center", va="bottom")


def plot(arg):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    G["obs"] = load_obs()
    ch = load_chunks()
    have = available()
    names = arg.lists.split(",")
    cols = {"start": "0.55", "final": "C8", "fit2": "C1", "fit3": "C4", "fit4": "C3", "dr17": "C0"}
    labs = {"start": "starting list", "final": "fit 1", "fit2": "fit 2 (+rescue, +DR17 lines)",
            "fit3": "fit 3 (rescued lines protected)",
            "fit4": "fit 4 (unconfirmed rescues dropped)", "dr17": "APOGEE DR17"}
    c = int(np.searchsorted(ch["c0"], 0.5 * (arg.w0 + arg.w1)) - 1)
    pst = [s for s in C.STARS if s in G["obs"]]
    fig, ax = plt.subplots(2 * len(pst), 1, figsize=(13, (9.5 if arg.changes else 8.5) * len(pst) / 2), sharex=True,
                           gridspec_kw=dict(height_ratios=[3, 1.2] * len(pst)))
    for j, star in enumerate(pst):
        ab = arg.abund if arg.abund in ABL[star] else "start"
        keys = [(n, ab) for n in names if (n, star, ab) in have and c in have[(n, star, ab)]]
        r = chunk_models(c, star, keys, ch["f0"][c], ch["f1"][c])
        if r is None:
            continue
        ow, of, owt, use, mods = r
        w = (ow >= arg.w0) & (ow <= arg.w1)
        a0, a1 = ax[2*j], ax[2*j + 1]
        a0.plot(ow[w], of[w], "k.", ms=2.5, label="atlas")
        for k in keys:
            M = mods[k][0]
            uu = w & use
            x2 = np.sum((owt * (of - M)**2)[uu]) / max(uu.sum(), 1)
            a0.plot(ow[w], M[w], color=cols.get(k[0]), lw=1.1, label="{}  ($\\chi^2$/pix {:.2f})".format(labs.get(k[0], k[0]), x2))
            a1.plot(ow[w], (of - M)[w], ".", color=cols.get(k[0]), ms=1.8)
        a1.axhline(0, color="k", lw=0.5)
        a0.set_ylabel({"sun": "Sun (disk centre)", "epseri": "ε Eri"}.get(star, star.capitalize()))
        a1.set_ylabel("obs − model"); a1.set_ylim(-0.08, 0.08)
        a0.legend(fontsize=8, loc="lower left", ncol=2)
    if arg.changes:
        mark_changes(list(ax[::2]), pst, arg.changes, arg.w0, arg.w1, base=arg.base)
    ax[-1].set_xlabel("air wavelength (Å)")
    if arg.changes:
        ax[0].set_title("{:.0f}–{:.0f} Å".format(arg.w0, arg.w1), pad=70)
    else:
        ax[0].set_title("{:.0f}–{:.0f} Å".format(arg.w0, arg.w1))
    fig.tight_layout()
    fig.savefig(arg.out, dpi=110)
    print("wrote", arg.out)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("run"); r.add_argument("ncpu", type=int); r.add_argument("lists", nargs="+")
    r.add_argument("--iter", type=int, default=18); r.add_argument("--chunks", default=None)
    x = sp.add_parser("chi2"); x.add_argument("--out", default=C.ROOT + "diag/listcmp")
    x.add_argument("--lists", default=None, help="comma-separated list names (default: all synthesized)")
    p = sp.add_parser("plot"); p.add_argument("w0", type=float); p.add_argument("w1", type=float)
    p.add_argument("--out", default=None); p.add_argument("--lists", default="start,final,dr17")
    p.add_argument("--abund", default="fit"); p.add_argument("--changes", default=None)
    p.add_argument("--base", default=None, help="list the --changes list was fitted from, if not the starting list")
    arg = ap.parse_args()
    if arg.cmd == "run":
        run(arg)
    elif arg.cmd == "chi2":
        chi2(arg)
    else:
        arg.out = arg.out or C.ROOT + "diag/listcmp_{:.0f}_{:.0f}.png".format(arg.w0, arg.w1)
        plot(arg)


if __name__ == "__main__":
    main()
