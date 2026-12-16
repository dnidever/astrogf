"""Exact check of slider changes: re-synthesize the affected chunk(s) with synspec and compare with the slider.

Usage
-----
::

    python -m astrogf.try CHANGES.json [--ncpu N] [--out DIR] [--chunks I0:I1]

``CHANGES.json`` is what the slider page's "Copy changes" button gives (iteration, changes, abund).

Notes
-----
For every chunk with a changed line (and, for abundance changes, every chunk of ``--chunks``), each star's corner
models are synthesized with the changed line list / abundances (the task of :mod:`astrogf.run`, in a scratch
directory), broadened and put on the observed pixels with the fit's own velocity and continuum
(:func:`astrogf.solve.star_block`, as the slider does). Writes ``DIR/try_cNNNN.png`` (default
``ROOT/diag/try/``) and prints the rms per star: fit model, exact new model, slider prediction (both forms).
Nothing in ``runs/`` or ``state/`` is written.
"""
import os, sys, json, shutil, argparse
from multiprocessing import Pool
import numpy as np
from . import config as C
from . import run as R
from . import solve as SV
from . import lines as L

SV.DRY = True


def predict(B, d, gl, abund_d, typ):
    """Slider prediction from :func:`astrogf.solve.star_block` pieces.

    Parameters
    ----------
    B : dict
        Star block.
    d : array_like
        Change (dex) of each line parameter of the block.
    gl : list
        Global parameters (unused).
    abund_d : dict
        ``{global_index: dex}`` abundance changes.
    typ : numpy.ndarray
        Parameter type (0 gf, 1 damping).

    Returns
    -------
    linear, cog : numpy.ndarray
        Model (times the continuum) from the linear and curve-of-growth forms.
    """
    m, cont = B["m"], B["cont"]
    lin = m.copy(); A = -np.log(np.maximum(m, 1e-4))
    cols = [(B["J"][:, j] / cont, dd, typ[j] == 0) for j, dd in enumerate(d) if dd]
    cols += [(B["Jg"][:, gi] / cont, dd, True) for gi, dd in abund_d.items() if dd]
    for col, dd, isgf in cols:
        lin += dd * col
        g = (10 ** dd - 1) / np.log(10) if isgf else dd
        A -= g * col / np.maximum(m, 1e-4)
    return cont * lin, cont * np.exp(-A)


def main():
    """Command-line entry point (``python -m astrogf.try``); see the module docstring."""
    ap = argparse.ArgumentParser()
    ap.add_argument("changes")
    ap.add_argument("--ncpu", type=int, default=8)
    ap.add_argument("--out", default=None)
    ap.add_argument("--chunks", default=None)
    arg = ap.parse_args()
    J = json.load(open(arg.changes))
    it = int(J["iteration"])
    out = (arg.out or C.ROOT + "diag/try").rstrip("/") + "/"
    os.makedirs(out, exist_ok=True)
    st0 = SV.load_state(it)
    st = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in st0.items()}
    fam = SV.DATA.fam
    dval = {}
    for ch in J.get("changes", []):
        p = int(ch["pid"])
        dval[p] = float(ch["new"]) - float(st0["p_val"][p])
        st["p_val"][p] = float(ch["new"])
    dab = {}
    for a in J.get("abund", []):
        i = int(np.where(st["abu_z"] == int(a["z"]))[0][0])
        st["abu_val_" + a["star"]][i] = float(a["new"])
        dab[(a["star"], int(a["z"]))] = float(a["new"]) - float(st0["abu_val_" + a["star"]][i])
    chunks = sorted({int(fam["chunk"][st["p_fam"][p]]) for p in dval})
    if arg.chunks:
        c0, c1 = map(int, arg.chunks.split(":"))
        chunks = sorted(set(chunks) | (set(range(c0, c1)) if dab else set()))
    if not chunks:
        sys.exit("no chunk to check (abundance-only changes need --chunks I0:I1)")
    tag = "try_{}".format(os.getpid())
    rd = C.ROOT + "try/" + tag + "/"
    os.makedirs(rd + "tmp/", exist_ok=True); os.makedirs(C.WORKDIR, exist_ok=True)
    a = L.read(C.ATOMLIST)
    dgf, ddm = R.line_offsets(a, st, fam)
    R.G.update(a=a, st=st, fam=fam, ch=SV.DATA.ch, dgf=dgf, ddm=ddm, tmp=rd + "tmp/",
               abund={s: C.abundances(s, C.state_abund(st, s)) for s in C.STARS})
    jobs = []
    for c in chunks:
        for s in C.STARS:
            if len(R.star_params(st0, fam, c, s)) == 0:
                continue
            for k in range(len(C.STARS[s]["corners"])):
                jobs.append((it, c, s, k, k, (), -1, 0.0))
    print(len(chunks), "chunks,", len(jobs), "syntheses", flush=True)
    with Pool(arg.ncpu) as pool:
        for job, ok in pool.imap_unordered(R.task, jobs):
            if ok is not True:
                print("FAIL", job[1:4], ok, flush=True)
    # exact new runs, as a base-only run file in a scratch RUNDIR
    newdir = rd + "runs/"
    os.makedirs(newdir + "iter{:02d}/".format(it), exist_ok=True)
    for c in chunks:
        for s in C.STARS:
            ncor = len(C.STARS[s]["corners"])
            fs = [rd + "tmp/{}_c{:04d}_r{:03d}.npz".format(s, c, k) for k in range(ncor)]
            if not all(os.path.exists(f) for f in fs):
                continue
            d = [np.load(f) for f in fs]
            w = d[0]["wave"]
            np.savez(newdir + "iter{:02d}/{}_c{:04d}.npz".format(it, s, c), wave=w,
                     base=np.array([np.interp(w, x["wave"], x["spec"]) for x in d], np.float32),
                     runs=np.zeros((0, len(w)), np.float32), run_flat=np.zeros(0, int), run_off=np.zeros(1, int),
                     run_kind=np.zeros(0, int), run_delta=np.zeros(0), jac_corner=C.STARS[s]["jac_corner"],
                     base_only=True)
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    gl = SV.glob_list(st0)
    for c in chunks:
        pids = np.where(st0["p_active"] & (fam["chunk"][st0["p_fam"]] == c))[0]
        d = np.array([dval.get(int(p), 0.0) for p in pids])
        ab = {gi: dab.get((gs, z), 0.0) for gi, (gs, z) in enumerate(gl)}
        rows = []
        for s in C.STARS:
            B0 = SV.star_block(it, st0, c, s, pids, gl)
            if B0 is None:
                continue
            # exact model with the fit's own velocity and continuum (as the slider assumes)
            run = np.load(newdir + "iter{:02d}/{}_c{:04d}.npz".format(it, s, c))
            wv = run["wave"]
            Bn = np.tensordot(np.array([w for _, w in C.STARS[s]["corners"]]), run["base"].astype(float), 1)
            Bn = SV.conv(Bn, SV.kernel(C.STARS[s]["fwhm"], np.log(wv[1] / wv[0])))
            m1 = np.interp(B0["w"] / (1 + B0["v"] / SV.CL), wv, Bn)
            B1 = dict(cont=B0["cont"], m=m1)
            lin, cog = predict(B0, d, gl, ab, st0["p_type"][pids])
            rows.append((s, B0, B1, lin, cog))
        if not rows:
            continue
        fig, ax = plt.subplots(len(rows), 1, figsize=(14, 3.3 * len(rows)), squeeze=False)
        print("chunk {}  {:.2f}-{:.2f} A".format(c, SV.DATA.ch["c0"][c], SV.DATA.ch["c1"][c]))
        for x, (s, B0, B1, lin, cog) in zip(ax[:, 0], rows):
            w, f, wt = B0["w"], B0["f"], B0["wt"] > 0
            M0 = B0["cont"] * B0["m"]; M1 = B1["cont"] * B1["m"]
            rm = lambda M: 100 * np.sqrt(np.mean((f - M)[wt] ** 2))
            dev = lambda M: 100 * np.max(np.abs(M - M1))
            print("  {:10s} rms fit {:.2f}%  exact new {:.2f}%  slider lin {:.2f}% (max |dev from exact| {:.2f}%)  "
                  "cog {:.2f}% ({:.2f}%)".format(s, rm(M0), rm(M1), rm(lin), dev(lin), rm(cog), dev(cog)))
            x.plot(w, np.where(wt, f, np.nan), "k.", ms=2); x.plot(w, np.where(wt, np.nan, f), ".", color="0.75", ms=2)
            x.plot(w, M0, color="0.6", lw=1, label="fit (iteration {})".format(it))
            x.plot(w, M1, color="C3", lw=1.4, label="exact, with changes")
            x.plot(w, cog, "--", color="C0", lw=1, label="slider (curve of growth)")
            x.plot(w, lin, ":", color="C2", lw=1, label="slider (linear)")
            x.set_title("{}: rms fit {:.2f}% / exact {:.2f}% / slider {:.2f}%".format(s, rm(M0), rm(M1), rm(cog)), fontsize=10)
        ax[0, 0].legend(fontsize=8, ncol=4)
        fig.tight_layout(); fig.savefig(out + "try_c{:04d}.png".format(c), dpi=80); plt.close(fig)
    shutil.rmtree(rd, ignore_errors=True)
    print("plots in", out)


if __name__ == "__main__":
    main()
