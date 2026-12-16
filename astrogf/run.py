"""Synthesis worker of one iteration: ``runs/iterNN/STAR_cCCCC.npz`` for every chunk and star.

Usage
-----
::

    python -m astrogf.run ITER NCPU [--base-only] [--chunks I0:I1] [--stars sun,arcturus,...]

``--stars`` defaults to ``AGF_STARS``. Run on a cluster node (see ``agf_iter.sbatch``).

Notes
-----
For each chunk and star:

- the base spectrum at every model corner, with the current parameters (``state/iterNN.npz``);
- unless ``--base-only``: finite-difference runs at the Jacobian corner. Each run perturbs a *set* of parameters
  (gf by ``DGF`` or log gamma6 by ``DDMP``) whose influence intervals do not overlap ("colouring"), so each
  parameter's response can be read off its own interval: the number of runs per chunk is about the maximum
  overlap depth, not the number of lines.

Every synspec run uses a small sub-list (lines within ``SUBLIST_PAD`` of the chunk) written with the current
offsets. Resumable: finished runs are kept in ``runs/iterNN/tmp/`` and skipped.
"""
import os, sys, time, shutil, tempfile, argparse
import numpy as np
from multiprocessing import Pool
from . import config as C
from . import lines as L
from . import synth as S

G = {}       # shared (fork) data: full list, setup, current per-line offsets


def colour(ids, ilo, ihi, gap):
    """Greedy interval colouring of parameters.

    Parameters
    ----------
    ids : numpy.ndarray
        Parameter ids to group.
    ilo, ihi : numpy.ndarray
        Influence interval (Angstrom) of every parameter, indexed by id.
    gap : float
        Minimum distance (Angstrom) between intervals in one group (``config.COLOR_GAP``).

    Returns
    -------
    list of list
        Groups of ids whose influence intervals do not overlap: each group is perturbed in one synspec run.
    """
    order = np.argsort(ilo[ids])
    groups, ends = [], []
    for k in order:
        p = ids[k]
        for g, e in enumerate(ends):
            if ilo[p] > e + gap:
                groups[g].append(p); ends[g] = ihi[p]
                break
        else:
            groups.append([p]); ends.append(ihi[p])
    return groups


def load(it):
    """Read the state of an iteration and the setup files.

    Parameters
    ----------
    it : int
        Iteration number.

    Returns
    -------
    st : dict
        ``state/iterNN.npz``.
    fam : dict
        ``setup/families.npz`` (see :func:`astrogf.config.load_families`).
    ch : dict
        ``setup/chunks.npz``.
    """
    st = dict(np.load(C.STATEDIR + "iter{:02d}.npz".format(it)))
    fam = C.load_families()
    ch = dict(np.load(C.SETUPDIR + "chunks.npz"))
    return st, fam, ch


def fam_members(fam, k):
    """Line indices (into the starting list) of family `k`.

    Parameters
    ----------
    fam : dict
        Families (``flat`` and ``off`` arrays).
    k : int
        Family index.

    Returns
    -------
    numpy.ndarray
    """
    return fam["flat"][fam["off"][k]:fam["off"][k+1]]


def line_offsets(a, st, fam):
    """Per-line log gf and log gamma6 offsets of a state.

    Parameters
    ----------
    a : numpy.ndarray
        Starting list (``config.ATOMLIST``).
    st : dict
        State.
    fam : dict
        Families.

    Returns
    -------
    dgf, ddm : numpy.ndarray
        Offsets (dex) for every line of `a`. Damping offsets are zero where the list has gamma_vdW = 0.
    """
    dgf = np.zeros(len(a)); ddm = np.zeros(len(a))
    for f, t, v in zip(st["p_fam"], st["p_type"], st["p_val"]):
        if v != 0.0:
            (dgf if t == 0 else ddm)[fam_members(fam, f)] += v
    ddm[a["v"][:, L.GW] == 0.0] = 0.0
    return dgf, ddm


def star_params(st, fam, c, star):
    """Active parameters of a chunk that a star can constrain.

    Parameters
    ----------
    st : dict
        State.
    fam : dict
        Families.
    c : int
        Chunk index.
    star : str
        Star name.

    Returns
    -------
    numpy.ndarray
        Parameter ids of chunk `c` whose family has atlas coverage >= 0.3 in the star and a strength proxy above
        ``PROXY_MIN[star] - 0.5``.
    """
    pk, ck = "p_" + star, "c_" + star
    if pk not in fam:
        return np.zeros(0, int)                            # star not in this setup
    f = st["p_fam"]
    m = (st["p_active"] & (fam["chunk"][f] == c) & (fam[ck][f] >= 0.3) & (fam[pk][f] > C.PROXY_MIN[star] - 0.5))
    return np.where(m)[0]


def task(job):
    """Run one synspec job (worker of the multiprocessing pool).

    Parameters
    ----------
    job : tuple
        ``(iter, chunk, star, run_index, corner, pids, kind, delta)``. `pids` are perturbed by `delta` in log gf
        (`kind` 0) or log gamma6 (`kind` 1); an empty `pids` is a base run.

    Returns
    -------
    job : tuple
        The input job.
    ok : True or str
        True on success (or when the output already exists), else the error's repr.
    """
    it, c, star, r, corner, pids, kind, delta = job
    out = G["tmp"] + "{}_c{:04d}_r{:03d}.npz".format(star, c, r)
    if os.path.exists(out):
        return job, True
    a, st, fam, ch = G["a"], G["st"], G["fam"], G["ch"]
    s0, s1 = float(ch["s0"][c]), float(ch["s1"][c])
    idx = L.sublist(a, s0 - C.SUBLIST_PAD, s1 + C.SUBLIST_PAD)
    i0 = idx[0]
    sub = np.concatenate([a[idx], a[-1:]])                    # keep the list's end sentinel record
    sub["v"][:-1, L.GF] += G["dgf"][idx]
    sub["v"][:-1, L.GW] += G["ddm"][idx]
    col = L.GF if kind == 0 else L.GW
    for p in pids:
        m = fam_members(fam, st["p_fam"][p]) - i0
        if col == L.GW:
            m = m[sub["v"][m, L.GW] != 0.0]
        sub["v"][m, col] += delta
    wd = tempfile.mkdtemp(prefix="lst", dir=C.WORKDIR)
    try:
        fn = wd + "/sub.11"
        L.write(fn, sub)
        wave, spec = S.run(star, fn, s0, s1, corner, G["abund"][star])
        np.savez(out, wave=wave, spec=spec)
        ok = True
    except Exception as e:                                     # noqa: BLE001
        ok = repr(e)
    finally:
        shutil.rmtree(wd, ignore_errors=True)
    return job, ok


def main():
    """Command-line entry point (``python -m astrogf.run``); see the module docstring."""
    ap = argparse.ArgumentParser()
    ap.add_argument("iter", type=int)
    ap.add_argument("ncpu", type=int)
    ap.add_argument("--base-only", action="store_true")
    ap.add_argument("--chunks", default=None)
    ap.add_argument("--stars", default=",".join(C.STARS))
    arg = ap.parse_args()
    it = arg.iter
    st, fam, ch = load(it)
    a = L.read(C.ATOMLIST)
    dgf, ddm = line_offsets(a, st, fam)
    rd = C.RUNDIR + "iter{:02d}/".format(it)
    G.update(a=a, st=st, fam=fam, ch=ch, dgf=dgf, ddm=ddm, tmp=rd + "tmp/",
             abund={s: C.abundances(s, C.state_abund(st, s)) for s in C.STARS})
    for d in (rd + "tmp/", C.WORKDIR):
        os.makedirs(d, exist_ok=True)
    nc = len(ch["c0"])
    c0, c1 = (0, nc) if arg.chunks is None else map(int, arg.chunks.split(":"))
    jobs, meta = [], {}
    for c in range(c0, c1):
        for star in arg.stars.split(","):
            ids = star_params(st, fam, c, star)
            if len(ids) == 0:
                continue
            ncor = len(C.STARS[star]["corners"])
            runs = [(None, -1, 0.0, k) for k in range(ncor)]                 # base corners
            if not arg.base_only:
                jc = C.STARS[star]["jac_corner"]
                for kind, delta, half in ((0, C.DGF, None), (1, C.DDMP, None)):
                    kid = ids[st["p_type"][ids] == kind]
                    if len(kid) == 0:
                        continue
                    for grp in colour(kid, fam["ilo"][st["p_fam"]], fam["ihi"][st["p_fam"]], C.COLOR_GAP):
                        runs.append((tuple(grp), kind, delta, jc))
            meta[(c, star)] = runs
            for r, (pids, kind, delta, corner) in enumerate(runs):
                jobs.append((it, c, star, r, corner, pids or (), kind, delta))
    print("iteration", it, "chunks", c0, c1, "jobs", len(jobs), flush=True)
    t0 = time.time(); nf = 0; nd = 0
    with Pool(arg.ncpu) as pool:
        for job, ok in pool.imap_unordered(task, jobs, chunksize=1):
            nd += 1
            if ok is not True:
                nf += 1
                if nf <= 10:
                    print("FAIL", job[1:5], ok, flush=True)
            if nd % 500 == 0:
                print("  {} / {} done, {:.0f} s".format(nd, len(jobs), time.time()-t0), flush=True)
    print("synthesis done: {} jobs, {} failures, {:.0f} s".format(len(jobs), nf, time.time()-t0), flush=True)
    # gather per chunk and star
    for (c, star), runs in meta.items():
        fs = [rd + "tmp/{}_c{:04d}_r{:03d}.npz".format(star, c, r) for r in range(len(runs))]
        if not all(os.path.exists(f) for f in fs):
            print("incomplete", star, c); continue
        d = [np.load(f) for f in fs]
        wave = d[0]["wave"]
        sp = np.array([np.interp(wave, x["wave"], x["spec"]) for x in d], dtype=np.float32)
        ncor = len(C.STARS[star]["corners"])
        pids = [r[0] or () for r in runs[ncor:]]
        np.savez(rd + "{}_c{:04d}.npz".format(star, c), wave=wave, base=sp[:ncor], runs=sp[ncor:],
                 run_flat=np.array([p for g in pids for p in g], int),
                 run_off=np.concatenate([[0], np.cumsum([len(g) for g in pids])]).astype(int),
                 run_kind=np.array([r[1] for r in runs[ncor:]], int),
                 run_delta=np.array([r[2] for r in runs[ncor:]]), jac_corner=C.STARS[star]["jac_corner"],
                 base_only=arg.base_only)
        for f in fs:
            os.remove(f)
    print("gathered", len(meta), "chunk-star files into", rd, flush=True)


if __name__ == "__main__":
    main()
