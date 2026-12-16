"""Grid search of a star's atmospheric parameters (Teff, log g, [M/H], vmicro, C/N/O) with the line list fixed.

Usage
-----
::

    python -m astrogf.starfit STAR ITER NCPU [--chunks I0:I1] [--teff=3700,3800,...] [--logg=...] [--mh=...]
                              [--vmicro=...] [--dc=...] [--dn=...] [--do=...] [--every N] [--out NPZ]

Notes
-----
Superseded for step 1 by :mod:`astrogf.stepfit`; kept as a chi2-surface check. For every grid point (MARCS model
at Teff / log g / z = [M/H], alpha 0, the star's geometry) the chunks are synthesized with the line list of state
ITER and the star's abundances: all elements scaled by [M/H], the star's C/N/O from ``STARS`` plus the grid
offsets dC / dN / dO (dex), [X/H] from ``STARS``, and no fitted abundance offsets. Each chunk is broadened,
fitted for velocity and a linear continuum only, and compared with the atlas. chi2 is summed over chunks with
(a) all pixels and (b) pixels where the reference model (the grid point nearest the configured parameters) fits
within 0.10, the same pixels for every model. Prints the chi2 table and a quadratic-surface minimum; writes
``OUT`` (default ``ROOT/diag/starfit_STAR.npz``). Nothing in ``runs/`` or ``state/`` is written.
"""
import os, sys, shutil, tempfile, argparse, itertools
from multiprocessing import Pool
import numpy as np
from . import config as C
from . import run as R
from . import solve as SV
from . import synth as S
from . import lines as L

SV.DRY = True
CL = 299792.458
G = {}


BASE = {k: dict(v) for k, v in C.ALL_STARS.items()}             # pristine copies: task() overwrites C.ALL_STARS[star]


def model_star(star, t, g, z, vt, dc=0.0, dn=0.0, do=0.0):
    """A star's ``STARS`` entry for one grid point.

    Parameters
    ----------
    star : str
        Star.
    t, g, z : float
        Teff, log g, [M/H] of the MARCS model (alpha 0, the star's geometry).
    vt : float
        Microturbulence (km/s).
    dc, dn, do : float, optional
        Offsets (dex) added to the star's C, N, O.

    Returns
    -------
    dict
        A copy of the pristine entry with one corner.
    """
    s = dict(BASE[star])                                       # never the (patched) C.ALL_STARS entry: offsets would accumulate
    pp = os.path.basename(s["corners"][0][0]).startswith("p")
    cno = dict(s["cno"])
    for zz, d in ((6, dc), (7, dn), (8, do)):
        if zz in cno:
            cno[zz] = cno[zz] + float(d)
    s.update(corners=[(C._marcs(int(t), float(g), float(z), 0.0, pp), 1.0)], mh=float(z), vmicro=float(vt), cno=cno)
    return s


def task(job):
    """Synthesize one chunk at one grid point and return its chi2 (pool worker).

    Parameters
    ----------
    job : tuple
        ``(grid_index, (t, g, z, vt, dc, dn, do), chunk)``.

    Returns
    -------
    tuple
        ``(grid_index, chunk, result)``: result is None (model missing), an error string, or the residual
        (observed - model after the velocity and continuum fit) on the chunk's usable pixels.
    """
    k, p, c = job
    star = G["star"]
    s = model_star(star, *p)
    if not os.path.exists(s["corners"][0][0]):
        return k, c, None
    C.ALL_STARS[star] = s; C.STARS[star] = s
    a, st, fam, ch = G["a"], G["st"], G["fam"], G["ch"]
    s0, s1 = float(ch["s0"][c]), float(ch["s1"][c])
    idx = L.sublist(a, s0 - C.SUBLIST_PAD, s1 + C.SUBLIST_PAD)
    sub = np.concatenate([a[idx], a[-1:]])
    sub["v"][:-1, L.GF] += G["dgf"][idx]
    sub["v"][:-1, L.GW] += G["ddm"][idx]
    wd = tempfile.mkdtemp(prefix="sf", dir=C.WORKDIR)
    try:
        fn = wd + "/sub.11"
        L.write(fn, sub)
        wave, spec = S.run(star, fn, s0, s1, 0, C.abundances(star), workroot=wd)
    except Exception as e:                                     # noqa: BLE001
        return k, c, repr(e)
    finally:
        shutil.rmtree(wd, ignore_errors=True)
    # broaden, velocity + linear continuum (as agf_solve.star_block, no line parameters, no residual mask)
    ow, of, owt = G["obs"][c]
    Bb = SV.conv(spec.astype(float), SV.kernel(s["fwhm"], np.log(wave[1] / wave[0])))
    dB = np.gradient(Bb, wave)
    x = (ow - ow.mean()) / max(np.ptp(ow) / 2, 1e-6)
    v = float(st["vel_" + star][c])
    for _ in range(4):
        lm = ow / (1 + v / CL)
        m = np.interp(lm, wave, Bb)
        A = np.vstack([m, x * m]).T
        cf = np.linalg.lstsq(A * np.sqrt(owt)[:, None], of * np.sqrt(owt), rcond=None)[0]
        cont = cf[0] + cf[1] * x
        dv = -cont * np.interp(lm, wave, dB) * lm / CL
        res = of - cont * m
        v += float(np.clip(np.sum(owt * dv * res) / max(np.sum(owt * dv * dv), 1e-30), -1, 1))
    lm = ow / (1 + v / CL)
    m = np.interp(lm, wave, Bb)
    A = np.vstack([m, x * m]).T
    cf = np.linalg.lstsq(A * np.sqrt(owt)[:, None], of * np.sqrt(owt), rcond=None)[0]
    r = of - (cf[0] + cf[1] * x) * m
    return k, c, r.astype(np.float32)


def quadmin(P, chi):
    """Minimum of a full quadratic fitted to the lowest chi2 points.

    Parameters
    ----------
    P : numpy.ndarray
        Grid points (n x ndim).
    chi : numpy.ndarray
        chi2 per point.

    Returns
    -------
    tuple or None
        ``(best_point, is_minimum)``: `is_minimum` is True when the fitted Hessian is positive definite. None if
        singular.
    """
    free = [j for j in range(P.shape[1]) if len(np.unique(P[:, j])) > 1]
    X = P[:, free]
    sc = X.std(0); mu = X.mean(0)
    Xn = (X - mu) / sc
    n = len(free)
    cols = [np.ones(len(Xn))] + [Xn[:, i] for i in range(n)] + [Xn[:, i] * Xn[:, j] for i in range(n) for j in range(i, n)]
    use = np.argsort(chi)[:max(4 * len(cols), 1)]
    M = np.vstack(cols).T
    cf = np.linalg.lstsq(M[use], chi[use], rcond=None)[0]
    b = cf[1:1 + n]; H = np.zeros((n, n)); q = 1 + n
    for i in range(n):
        for j in range(i, n):
            H[i, j] += cf[q] if i == j else cf[q] / 2; H[j, i] = H[i, j] if i != j else H[i, j]; q += 1
    try:
        xn = np.linalg.solve(2 * H, -b)
    except np.linalg.LinAlgError:
        return None
    best = P[np.argmin(chi)].astype(float).copy()
    best[free] = xn * sc + mu
    return best, np.all(np.linalg.eigvalsh(H) > 0)


def main():
    """Command-line entry point (``python -m astrogf.starfit``); see the module docstring."""
    ap = argparse.ArgumentParser()
    ap.add_argument("star"); ap.add_argument("iter", type=int); ap.add_argument("ncpu", type=int)
    ap.add_argument("--chunks", default=None)
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--teff", default="3700,3800,3900,4000,4250")
    ap.add_argument("--logg", default="0.5,1.0,1.5,2.0")
    ap.add_argument("--mh", default="-0.5,-0.25,0.0")
    ap.add_argument("--vmicro", default=None)
    ap.add_argument("--dc", default="0"); ap.add_argument("--dn", default="0"); ap.add_argument("--do", default="0")
    ap.add_argument("--out", default=None)
    arg = ap.parse_args()
    star, it = arg.star, arg.iter
    s0 = C.ALL_STARS[star]
    st = SV.load_state(it)
    fam = SV.DATA.fam
    a = L.read(C.ATOMLIST)
    dgf, ddm = R.line_offsets(a, st, fam)
    nc = len(SV.DATA.ch["c0"])
    c0, c1 = (0, nc) if arg.chunks is None else map(int, arg.chunks.split(":"))
    chunks = [c for c in range(c0, c1, arg.every)
              if os.path.exists(C.RUNDIR + "iter{:02d}/{}_c{:04d}.npz".format(it, star, c))]
    obs = {}
    for c in chunks:
        ow, of, owt = SV.obs_window(star, SV.DATA.ch["f0"][c], SV.DATA.ch["f1"][c])
        if len(ow) >= 50:
            obs[c] = (ow, of, owt)
    chunks = sorted(obs)
    fl = lambda q: [float(x) for x in q.split(",")]
    grid = list(itertools.product(fl(arg.teff), fl(arg.logg), fl(arg.mh), fl(arg.vmicro) if arg.vmicro else [s0["vmicro"]],
                                  fl(arg.dc), fl(arg.dn), fl(arg.do)))
    print("{}: {} models x {} chunks = {} syntheses (line list of iteration {}, no abundance offsets)".format(
        star, len(grid), len(chunks), len(grid) * len(chunks), it), flush=True)
    os.makedirs(C.WORKDIR, exist_ok=True)
    G.update(star=star, a=a, st=st, fam=fam, ch=SV.DATA.ch, dgf=dgf, ddm=ddm, obs=obs)
    jobs = [(k, p, c) for k, p in enumerate(grid) for c in chunks]
    RES = {}
    with Pool(arg.ncpu) as pool:
        for n, (k, c, r) in enumerate(pool.imap_unordered(task, jobs, chunksize=4)):
            if isinstance(r, str):
                print("FAIL", grid[k], c, r, flush=True)
            elif r is not None:
                RES[(k, c)] = r
            if (n + 1) % 2000 == 0:
                print("  {} / {}".format(n + 1, len(jobs)), flush=True)
    ok = [k for k in range(len(grid)) if all((k, c) in RES for c in chunks)]
    missing = [grid[k] for k in range(len(grid)) if k not in ok]
    if missing:
        print("models missing (no MARCS file or failures):", missing)
    P = np.array([grid[k] for k in ok])
    tref = sum(w * float(os.path.basename(m)[1:5]) for m, w in s0["corners"])
    gref = sum(w * float(os.path.basename(m).split("_g")[1][:4]) for m, w in s0["corners"])
    d = ((P[:, 0] - tref) / 100) ** 2 + ((P[:, 1] - gref) / 0.5) ** 2 + ((P[:, 2] - s0["mh"]) / 0.25) ** 2 + (P[:, 3] - s0["vmicro"]) ** 2
    d = d + P[:, 4] ** 2 + P[:, 5] ** 2 + P[:, 6] ** 2
    ref = int(np.argmin(d))
    chi_all = np.zeros(len(ok)); chi_m = np.zeros(len(ok)); npx = 0; npm = 0
    chi_c = np.zeros((len(ok), len(chunks))); npm_c = np.zeros(len(chunks), int)
    for jc, c in enumerate(chunks):
        wt = obs[c][2]
        good = np.abs(RES[(ok[ref], c)]) < 0.10
        npx += len(wt); npm += good.sum(); npm_c[jc] = good.sum()
        for i, k in enumerate(ok):
            r = RES[(k, c)]
            chi_all[i] += np.sum(wt * r * r); chi_m[i] += np.sum((wt * r * r)[good]); chi_c[i, jc] = np.sum((wt * r * r)[good])
    rms = np.array([np.sqrt(np.mean(np.concatenate([RES[(k, c)] for c in chunks]) ** 2)) for k in ok])
    print("reference model (nearest the configured {:.0f} / {:.2f} / {:+.2f} / {:.2f}): {}; {} of {} pixels within 0.10 of it".format(
        tref, gref, s0["mh"], s0["vmicro"], tuple(P[ref]), npm, npx))
    o = np.argsort(chi_m)
    print("  Teff  logg   [M/H] vmicro    dC    dN    dO   chi2/px(masked)  chi2/px(all)   rms(all)")
    for i in o:
        print("  {:5.0f} {:5.2f} {:+6.2f} {:5.2f} {:+5.2f} {:+5.2f} {:+5.2f}   {:12.3f}   {:12.3f}   {:7.4f}{}".format(
            *P[i], chi_m[i] / npm, chi_all[i] / npx, rms[i], "   <- reference" if i == ref else ""))
    for nm, chi in (("masked", chi_m), ("all", chi_all)):
        q = quadmin(P, chi)
        if q:
            print("quadratic minimum ({} pixels): Teff {:.0f}  logg {:.2f}  [M/H] {:+.2f}  vmicro {:.2f}  dC {:+.2f}  dN {:+.2f}  dO {:+.2f}  {}".format(
                nm, *q[0], "" if q[1] else "(not a minimum: surface not convex, use the grid minimum)"))
    out = arg.out or C.ROOT + "diag/starfit_{}.npz".format(star)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    np.savez(out, params=P, chi_masked=chi_m, chi_all=chi_all, rms=rms, npix_masked=npm, npix=npx, chunks=chunks, ref=ref,
             chi_chunk=chi_c, npix_chunk=npm_c, cols=np.array(["teff", "logg", "mh", "vmicro", "dC", "dN", "dO"]))
    print("wrote", out)


if __name__ == "__main__":
    main()
