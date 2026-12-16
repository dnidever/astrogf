"""Candidate lines, families, chunks, coverage and initial parameters: ``setup/`` and ``state/iter00.npz``.

Usage
-----
::

    python -m astrogf.setup [--rescue RESCUE.txt] [--init-state STATE.npz --init-families FAMILIES.npz]
                            [--init-list LIST.11] [--reset RESET.txt]

Rerun whenever ``obs/`` changes, before the first real iteration.

- ``--rescue``: lines from :mod:`astrogf.rescue` (far too weak in the starting list): their families become
  candidates and start at the rescue offset.
- ``--init-state``: start values (gf, damping, abundances) from an earlier fit, matched line by line on species
  and wavelength, so they carry over to a list with added lines. ``--init-list``: that fit's starting list, if
  not ``ATOMLIST``. ``--reset``: lines (rescue format) whose warm-start values are ignored.

Notes
-----
Candidates are families whose strength proxy (a crude log line-to-continuum opacity ratio, see :func:`proxy`)
exceeds ``PROXY_MIN`` in some star and that have usable atlas pixels in at least one star. The proxy only needs
to be generous: iteration 0 measures each parameter's real sensitivity from its Jacobian and prunes the useless
ones. Every family gets a gf parameter; families above ``STRONG_PROXY`` with a vdW constant also get a damping
parameter. Chunk edges are placed in gaps between influence intervals. Lab gf priors are read from
``setup/prior_override.txt`` (``wave code sigma lo hi [centre]``, see :mod:`astrogf.labgf`).

Outputs: ``setup/families.npz``, ``setup/chunks.npz``, ``setup/rescued.npz``, ``setup/summary.json`` and
``state/iter00.npz``.
"""
import os, sys, json, argparse
import numpy as np
from . import config as C
from . import lines as L

IP = {1: 13.6, 2: 24.6, 3: 5.39, 4: 9.32, 5: 8.30, 6: 11.26, 7: 14.53, 8: 13.62, 9: 17.42, 10: 21.56, 11: 5.14,
      12: 7.65, 13: 5.99, 14: 8.15, 15: 10.49, 16: 10.36, 17: 12.97, 18: 15.76, 19: 4.34, 20: 6.11, 21: 6.56,
      22: 6.83, 23: 6.75, 24: 6.77, 25: 7.43, 26: 7.90, 27: 7.88, 28: 7.64, 29: 7.73, 30: 9.39, 31: 6.0, 32: 7.9,
      37: 4.18, 38: 5.69, 39: 6.22, 40: 6.63, 56: 5.21, 57: 5.58, 58: 5.54, 60: 5.53, 63: 5.67, 66: 5.94, 70: 6.25}


def proxy(a, idx, star):
    """Strength proxy of lines in a star.

    A crude log10 line-to-continuum opacity ratio:
    log gf + log(N_X/N_H) + log(ionisation fraction) - theta chi_low + log(lambda / 1 micron), with theta = 5040/T at
    the star's representative layer ``proxy_t`` = (T, log Pe). Partition functions and the continuum's wavelength
    dependence are ignored. Ions above the first and hydrogen get -99.

    Parameters
    ----------
    a : numpy.ndarray
        Line list.
    idx : numpy.ndarray
        Indices of the lines.
    star : str
        Star name (``config.ALL_STARS``).

    Returns
    -------
    numpy.ndarray
        Proxy per line. Compared with ``PROXY_MIN`` (candidate) and ``STRONG_PROXY`` (damping parameter).
    """
    v = a["v"][idx]
    ab = C.abundances(star)
    Z = np.floor(v[:, 1] + 1e-6).astype(int)
    ion = np.round((v[:, 1] - Z) * 100).astype(int)
    T, lpe = C.ALL_STARS[star]["proxy_t"]
    th = 5040.0 / T
    lr = np.array([-0.18 + 2.5*np.log10(T) - th*IP.get(z, 8.0) - lpe for z in Z])    # log N+/N0
    frac = np.where(ion == 0, -np.log10(1 + 10**lr), lr - np.log10(1 + 10**lr))
    chi = np.minimum(np.abs(v[:, 3]), np.abs(v[:, 5])) / 8065.54
    p = v[:, 2] + (ab[np.clip(Z-1, 0, 98)] - 12.0) + frac - th*chi + np.log10(v[:, 0]*10/1e4)
    p[(ion > 1) | (Z == 1)] = -99.0
    return p


def coverage(obs, lo, hi, pad=0.3):
    """Fraction of usable atlas pixels around a family.

    Parameters
    ----------
    obs : dict
        Prepared spectrum (``wave``, ``ok``).
    lo, hi : float
        Wavelength extent of the family (Angstrom).
    pad : float, optional
        Padding on each side (Angstrom).

    Returns
    -------
    float
        Mean of ``ok`` in [lo - pad, hi + pad]; 0 if there are fewer than 5 pixels.
    """
    w, ok = obs["wave"], obs["ok"]
    i0, i1 = np.searchsorted(w, [lo - pad, hi + pad])
    return ok[i0:i1].mean() if i1 - i0 >= 5 else 0.0


def place_boundaries(lo_all, hi_all):
    """Chunk edges placed in gaps between influence intervals.

    Parameters
    ----------
    lo_all, hi_all : numpy.ndarray
        Influence intervals of all candidate parameters (Angstrom).

    Returns
    -------
    numpy.ndarray
        Edges from ``WMIN`` to ``WMAX``: nominal edges every ``CHUNK`` Angstrom, each moved within +-5 Angstrom to the
        point covered by the fewest intervals.
    """
    grid = np.arange(C.WMIN - 10, C.WMAX + 10, 0.05)
    cov = np.zeros(len(grid))
    i0 = np.searchsorted(grid, lo_all)
    i1 = np.searchsorted(grid, hi_all)
    np.add.at(cov, i0, 1)
    np.add.at(cov, np.minimum(i1, len(grid)-1), -1)
    cov = np.cumsum(cov)
    edges = [C.WMIN]
    for e in np.arange(C.WMIN + C.CHUNK, C.WMAX, C.CHUNK):
        s = (grid > e - 5) & (grid < e + 5)
        g, c = grid[s], cov[s]
        best = g[np.argmin(c + 1e-3*np.abs(g - e))]
        edges.append(float(best))
    edges.append(C.WMAX)
    return np.array(edges)


def main():
    """Command-line entry point (``python -m astrogf.setup``); see the module docstring."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--rescue", default=None)
    ap.add_argument("--init-state", default=None)
    ap.add_argument("--init-families", default=None)
    ap.add_argument("--init-list", default=None, help="starting list of the earlier fit, if not ATOMLIST")
    ap.add_argument("--reset", default=None, help="lines (astrogf.rescue format) whose warm-start gf and damping are "
                                                  "ignored: they start from the list's own values")
    arg = ap.parse_args()
    os.makedirs(C.SETUPDIR, exist_ok=True)
    os.makedirs(C.STATEDIR, exist_ok=True)
    a = L.read(C.ATOMLIST)
    w = a["v"][:, 0]
    assert np.all(np.diff(w[:-1]) >= 0), "atomic list not sorted by wavelength"
    idx = L.sublist(a, C.WMIN - C.FAM_DW, C.WMAX + C.FAM_DW)
    print(len(idx), "lines in range")
    ps = {s: proxy(a, idx, s) for s in C.STARS}
    # families over all lines in range (weak HFS components belong to the family of their strong siblings)
    pos = {int(j): k for k, j in enumerate(idx)}
    fams = L.families(a, idx, C.FAM_DE, C.FAM_DW)
    print(len(fams), "families")
    obs = {s: dict(np.load(C.OBSDIR + s + ".npz")) for s in C.STARS if os.path.exists(C.OBSDIR + s + ".npz")}
    # rescue lines and warm-start values are matched by line identity (species, wavelength to 0.001 A), not by
    # position, so they survive lines being added to the list
    lkey = lambda lst, i: (round(float(lst["v"][i, 1]), 2), int(round(lst["v"][i, 0] * 10000)))
    rescue = {}
    if arg.rescue:
        for l in open(arg.rescue):
            if not l.startswith("#") and l.strip():
                t = l.split()
                rescue[(round(float(t[2]), 2), int(round(float(t[1]) * 1000)))] = float(t[6])
        print(len(rescue), "rescue lines")
    init_gf, init_dm, init_abu = {}, {}, {}
    if arg.init_state:
        ost, ofam = np.load(arg.init_state), np.load(arg.init_families)
        ol = L.read(arg.init_list) if arg.init_list else a
        fv = {}
        for f, t, v in zip(ost["p_fam"], ost["p_type"], ost["p_val"]):
            fv.setdefault(int(f), [0.0, None])[t] = float(v)
        for f, (g, d) in fv.items():
            for i in ofam["flat"][ofam["off"][f]:ofam["off"][f + 1]]:
                k = lkey(ol, i)
                init_gf[k] = g
                if d is not None:
                    init_dm[k] = d
        if arg.reset:
            nr = 0
            for l in open(arg.reset):
                if not l.startswith("#"):
                    t = l.split(); q = (round(float(t[2]), 2), int(round(float(t[1]) * 1000)))
                    nr += (init_gf.pop(q, None) is not None); init_dm.pop(q, None)
            print(nr, "warm-start values reset")
        if os.environ.get("AGF_STARFIT"):                 # step 1 (agf_stepfit) already holds the full abundances
            print("abundance offsets of", arg.init_state, "not carried over (AGF_STARFIT supplies the abundances)")
        else:
            init_abu = {s: C.state_abund(ost, s) for s in C.ABU_STARS}
        print("start values from", arg.init_state, ":", len(fv), "families")
    keep = []
    for f in fams:
        k = np.array([pos[int(j)] for j in f])
        keys = [lkey(a, j) for j in f]
        r = [rescue[q] for q in keys if q in rescue]
        g0 = [init_gf[q] for q in keys if q in init_gf]
        d0 = [init_dm[q] for q in keys if q in init_dm]
        off = max(r + g0[:1]) if r else (g0[0] if g0 else 0.0)   # rescue boost, or the warm value if larger
        dm0 = d0[0] if d0 else 0.0
        off = float(np.clip(off, C.GF_BOUNDS[0], C.GF_RESCUE_HI if r else C.GF_BOUNDS[1]))
        # proxy at the starting value, but never below the starting list's: a family the earlier fit weakened
        # stays a candidate (otherwise it would silently return to its starting gf)
        fp = {s: np.log10(np.sum(10.0**ps[s][k])) + max(off, 0.0) for s in C.STARS}
        if not any(fp[s] > C.PROXY_MIN[s] for s in C.STARS):
            continue
        wl = a["v"][f, 0] * 10.0
        lo, hi = wl.min(), wl.max()
        if hi < C.WMIN or lo > C.WMAX:
            continue
        cv = {s: (coverage(obs[s], lo, hi) if s in obs else 0.0) for s in C.STARS}
        vis = [s for s in C.STARS if cv[s] >= 0.3 and fp[s] > C.PROXY_MIN[s]]
        if not vis:
            continue
        strong = any(fp[s] > C.STRONG_PROXY[s] for s in vis) and np.any(a["v"][f, L.GW] != 0.0)
        keep.append(dict(idx=f, dm0=dm0, off=off, rescued=bool(r), lo=lo, hi=hi, code=float(np.round(a["v"][f[0], 1], 2)),
                         fp=fp, cv=cv, strong=bool(strong)))
    nf = len(keep)
    print(nf, "candidate families,", sum(k["strong"] for k in keep), "with damping parameters,",
          sum(k["rescued"] for k in keep), "rescued")
    lo = np.array([k["lo"] for k in keep])
    hi = np.array([k["hi"] for k in keep])
    strong = np.array([k["strong"] for k in keep])
    ilo = np.where(strong, lo - C.HALF_DMP, lo - C.HALF_GF)
    ihi = np.where(strong, hi + C.HALF_DMP, hi + C.HALF_GF)
    edges = place_boundaries(ilo, ihi)
    cen = 0.5 * (lo + hi)
    chunk = np.clip(np.searchsorted(edges, cen) - 1, 0, len(edges) - 2)
    # families: flat member indices + offsets
    flat = np.concatenate([k["idx"] for k in keep])
    off = np.concatenate([[0], np.cumsum([len(k["idx"]) for k in keep])])
    np.savez(C.SETUPDIR + "families.npz", flat=flat, off=off, lo=lo, hi=hi, ilo=ilo, ihi=ihi, chunk=chunk,
             code=np.array([k["code"] for k in keep]), strong=strong,
             **{"p_" + s: np.array([k["fp"][s] for k in keep]) for s in C.STARS},
             **{"c_" + s: np.array([k["cv"][s] for k in keep]) for s in C.STARS})
    nc = len(edges) - 1
    flo = np.array([min(edges[c], ilo[chunk == c].min() if np.any(chunk == c) else edges[c]) for c in range(nc)])
    fhi = np.array([max(edges[c+1], ihi[chunk == c].max() if np.any(chunk == c) else edges[c+1]) for c in range(nc)])
    np.savez(C.SETUPDIR + "chunks.npz", c0=edges[:-1], c1=edges[1:], f0=flo - C.FITPAD, f1=fhi + C.FITPAD,
             s0=flo - C.FITPAD - C.SYNPAD, s1=fhi + C.FITPAD + C.SYNPAD, nfam=np.bincount(chunk, minlength=nc))
    # parameters: one gf per family, one damping per strong family
    pf = np.concatenate([np.arange(nf), np.where(strong)[0]])
    pt = np.concatenate([np.zeros(nf, int), np.ones(strong.sum(), int)])
    sig = np.where(pt == 0, C.GF_PRIOR_SIG, C.DMP_PRIOR_SIG)
    plo = np.where(pt == 0, C.GF_BOUNDS[0], C.DMP_BOUNDS[0])
    phi = np.where(pt == 0, C.GF_BOUNDS[1], C.DMP_BOUNDS[1])
    resc = np.array([keep[f]["rescued"] for f in pf]) & (pt == 0)
    phi[resc] = C.GF_RESCUE_HI
    sig[resc] = C.GF_RESCUE_SIG
    pcen = np.zeros(len(pf))                        # prior centre (Delta log gf): 0 = the starting list
    lab = np.zeros(len(pf), bool)
    if os.path.exists(C.PRIOR_OVERRIDE):            # wave(A) code sigma lo hi [centre]
        n = 0
        codes = np.array([k["code"] for k in keep])[pf]
        for l in open(C.PRIOR_OVERRIDE):
            if l.startswith("#") or not l.strip():
                continue
            q = l.split()
            wv, cd, s_, l_, h_ = map(float, q[:5])
            m = np.where((pt == 0) & (np.abs(cen[pf] - wv) < 0.05) & (np.abs(codes - cd) < 0.005))[0]
            sig[m], plo[m], phi[m] = s_, l_, h_
            if len(q) > 5 and not q[5].startswith("#"):
                pcen[m] = float(q[5]); lab[m] = True
            n += len(m)
        print(n, "gf priors overridden,", int(lab.sum()), "with a prior centre (lab gf)")
    zs = np.array(sorted(set(int(np.floor(k["code"] + 1e-6)) for k in keep)))
    val = np.array([keep[f]["off"] if t == 0 else keep[f]["dm0"] for f, t in zip(pf, pt)])
    val = np.where(lab & (pt == 0), pcen, val)      # lab lines start at the lab gf
    val = np.clip(val, plo, phi)
    print("start values: {} gf nonzero, {} damping nonzero".format(int(((pt == 0) & (val != 0)).sum()),
                                                                    int(((pt == 1) & (val != 0)).sum())))
    np.savez(C.SETUPDIR + "rescued.npz", fam=np.array([q for q in range(nf) if keep[q]["rescued"]], int))
    np.savez(C.STATEDIR + "iter00.npz", p_fam=pf, p_type=pt, p_val=val, p_sig=sig, p_lo=plo,
             p_hi=phi, p_cen=pcen, p_lab=lab, p_active=np.ones(len(pf), bool), abu_z=zs,
             **{"abu_val_" + s: np.array([init_abu.get(s, {}).get(int(z), 0.0) for z in zs]) for s in C.ABU_STARS},
             **{"abu_free_" + s: np.zeros(len(zs), bool) for s in C.ABU_STARS},
             **{"vel_" + s: np.full(nc, C.STARS[s]["vsys"]) for s in C.STARS},
             stars=np.array(list(C.STARS)), iteration=0, jac_iter=-1, pruned=False)
    json.dump(dict(nfam=nf, nchunk=nc, nparam=len(pf), edges=[float(e) for e in edges]),
              open(C.SETUPDIR + "summary.json", "w"), indent=1)
    print(nc, "chunks;", len(pf), "parameters;", "families per chunk: median", int(np.median(np.bincount(chunk))),
          "max", int(np.bincount(chunk).max()))


if __name__ == "__main__":
    main()
