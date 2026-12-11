"""Compare whole atomic lists on the Sun and Arcturus atlases (e.g. starting list vs calibrated list vs APOGEE DR17).

usage:
  python agf_listcmp.py run NCPU name=LIST.11[@W0:W1] [name=LIST.11 ...] [--iter N] [--chunks I0:I1]
      Synthesizes every model corner of each chunk with each list (lines within the list's own wavelength coverage
      W0:W1 only, e.g. dr17=dr17atoms.11@15000:17000). Lists without the 999999.9999 nm end record get one. Arcturus is synthesized twice per list: with the starting
      abundances ("start") and with the abundances fitted at state ITER ("fit").
  python agf_listcmp.py chi2 [--out diag/listcmp]
      Per chunk and per star: corner interpolation, Gaussian broadening (STARS fwhm), then a fit of velocity and a
      linear continuum for each list separately. chi2 uses one common pixel set for all lists: usable atlas pixels
      that are not deep cores (< DEEP_CORE) in any list's model. No residual clipping. Writes OUT_chunks.txt and
      prints the totals.
  python agf_listcmp.py plot W0 W1 [--out FILE.png] [--lists a,b,c] [--abund start|fit]
      Atlas and each list's model (after the same nuisance fit) for both stars over [W0, W1], with residuals.

The molecular lists, atmospheres and broadening are the same for every atomic list (agf_config), so differences
come from the atomic list alone.
"""
import os, sys, argparse, shutil, tempfile, time, glob
from multiprocessing import Pool
import numpy as np
import agf_config as C
import agf_lines as L

CL = 299792.458
OUT = C.RUNDIR + "listcmp/"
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
    import agf_synth as S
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
    ch = dict(np.load(C.SETUPDIR + "chunks.npz"))
    st = dict(np.load(C.STATEDIR + "iter{:02d}.npz".format(arg.iter)))
    fitoff = {int(z): float(v) for z, v in zip(st["abu_z"], st["abu_val"]) if v != 0.0}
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
    G.update(ch=ch, lists=lists, abund={("sun", "start"): C.abundances("sun"),
                                         ("arcturus", "start"): C.abundances("arcturus"),
                                         ("arcturus", "fit"): C.abundances("arcturus", fitoff)})
    os.makedirs(OUT + "tmp/", exist_ok=True); os.makedirs(C.WORKDIR, exist_ok=True)
    nc = len(ch["c0"])
    c0, c1 = (0, nc) if arg.chunks is None else map(int, arg.chunks.split(":"))
    jobs = []
    for name in lists:
        w0, w1 = cover[name]
        for c in range(c0, c1):
            if ch["c0"][c] < w0 or ch["c1"][c] > w1:
                continue
            for star, abl in (("sun", ["start"]), ("arcturus", ["start", "fit"])):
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
    wt = np.full(len(w), 1.0 / (C.STARS[star]["sigma"]**2 + C.STARS[star]["floor"]**2))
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
    G["obs"] = {s: dict(np.load(C.OBSDIR + s + ".npz")) for s in C.STARS}
    ch = dict(np.load(C.SETUPDIR + "chunks.npz"))
    have = available()
    names = sorted({k[0] for k in have})
    rows = []
    for star, abl in (("sun", ["start"]), ("arcturus", ["start", "fit"])):
        keys_all = [(n, ab) for n in names for ab in abl if (n, star, ab) in have]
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
    for star, abl in (("sun", ["start"]), ("arcturus", ["start", "fit"])):
        for ab in abl:
            ks = [(n, ab) for n in names if (n, star, ab) in have]
            for lab, sel in (("all common chunks", None),):
                for k, nch, n, x, rms in total(star, ks, sel):
                    print("  {:8s} abund={:5s} list={:8s} chunks {:3d} npix {:7d}  chi2/pix {:7.3f}  rms {:.4f}".format(
                        star, ab, k[0], nch, n, x, rms))


def plot(arg):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    G["obs"] = {s: dict(np.load(C.OBSDIR + s + ".npz")) for s in C.STARS}
    ch = dict(np.load(C.SETUPDIR + "chunks.npz"))
    have = available()
    names = arg.lists.split(",")
    cols = {"start": "0.55", "final": "C3", "dr17": "C0"}
    labs = {"start": "starting list", "final": "calibrated (this work)", "dr17": "APOGEE DR17"}
    c = int(np.searchsorted(ch["c0"], 0.5 * (arg.w0 + arg.w1)) - 1)
    fig, ax = plt.subplots(4, 1, figsize=(13, 8.5), sharex=True, gridspec_kw=dict(height_ratios=[3, 1.2, 3, 1.2]))
    for j, star in enumerate(("sun", "arcturus")):
        ab = "start" if star == "sun" else arg.abund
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
        a0.set_ylabel("Sun (disk centre)" if star == "sun" else "Arcturus")
        a1.set_ylabel("obs − model"); a1.set_ylim(-0.08, 0.08)
        a0.legend(fontsize=8, loc="lower left", ncol=2)
    ax[-1].set_xlabel("air wavelength (Å)")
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
    p = sp.add_parser("plot"); p.add_argument("w0", type=float); p.add_argument("w1", type=float)
    p.add_argument("--out", default=None); p.add_argument("--lists", default="start,final,dr17")
    p.add_argument("--abund", default="fit")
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
