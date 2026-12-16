r"""Gauss-Newton update from one iteration's synthesis: ``state/iter{N+1}.npz`` and ``diag/iterNN_*.txt``.

Usage
-----
::

    python -m astrogf.solve ITER [--no-prune] [--broadening STAR] [--chunks I0:I1] [--dump] [--dry]

- ``--broadening STAR``: chi2 of weak lines against the broadening FWHM (no state written).
- ``--dump``: save observed / model / predicted spectra per chunk (``diag/iterNN_dump_cCCCC.npz``).
- ``--dry``: diagnostics only (no state, Jacobian cache or diag tables written).

Notes
-----
Model of an observed pixel (star s, chunk c):

.. math::

    M = (a_0 + a_1 x)\,[G_s * B](\lambda / (1 + v/c)), \qquad B = \sum_k w_k\,\mathrm{base}_k

with :math:`G_s` the Gaussian broadening (``STARS`` ``fwhm``). The derivative in a line parameter is
:math:`(a_0 + a_1 x)[G_s * R_p]` with :math:`R_p = (\mathrm{run} - \mathrm{base}_{jac})/\delta` on the
parameter's influence interval. The derivative in the abundance of element X in star s (``fit_abund`` stars) is
approximated by the sum of the gf responses of X's active families (line opacity scales as N_X gf for trace
species; electron and continuum effects are ignored).

Local parameters per chunk: the gf / damping offsets of its families, and per star the velocity and a linear
continuum (a0, a1). Global parameters: the free per-star abundances (the Sun's are fixed: they set the gf
scale). The global step is solved with the Schur complement, :math:`\sum_c (A_{gg} - A_{gl} A_{ll}^{-1}
A_{lg})`, then each chunk's local step. Gaussian priors on every line parameter (centre 0 = starting list, or
the lab gf), velocity and abundance; hard bounds by an active-set re-solve; per-iteration step limits
(``MAXSTEP``) and a per-parameter trust region that shrinks when steps oscillate.

Pruning (first iteration with a Jacobian): parameters whose data-only sigma exceeds ``SENS_MAX_SIG`` are frozen,
then of any pair with abs(rho) > ``RHO_TIE`` the less constrained one. A non-lab gf pinned at a bound freezes
its family's damping at the start value.
"""
import os, sys, argparse
import numpy as np
from . import config as C

CL = 299792.458


def load_state(it):
    """State of an iteration, with older layouts converted.

    Parameters
    ----------
    it : int
        Iteration.

    Returns
    -------
    dict
        ``state/iterNN.npz``. A single Arcturus abundance vector (``abu_val``) becomes ``abu_val_arcturus``; missing
        per-star abundance and velocity arrays are filled with zeros / ``vsys``.
    """
    st = dict(np.load(C.STATEDIR + "iter{:02d}.npz".format(it)))
    nz = len(st["abu_z"])
    if "abu_val" in st and "abu_val_arcturus" not in st:
        st["abu_val_arcturus"], st["abu_free_arcturus"] = st.pop("abu_val"), st.pop("abu_free")
    for s in C.ABU_STARS:
        st.setdefault("abu_val_" + s, np.zeros(nz)); st.setdefault("abu_free_" + s, np.zeros(nz, bool))
    nc = len(DATA.ch["c0"])
    for s in C.STARS:
        st.setdefault("vel_" + s, np.full(nc, C.STARS[s]["vsys"]))
    return st


def glob_list(st):
    """The global (abundance) parameters.

    Parameters
    ----------
    st : dict
        State.

    Returns
    -------
    list of tuple
        ``[(star, Z), ...]`` for the ``fit_abund`` stars in ``STARS`` order and the elements ``abu_z``.
    """
    return [(s, int(z)) for s in C.ABU_STARS for z in st["abu_z"]]


class Data:
    """The fit's setup and observations: families, chunks, prepared spectra and rescued families.

    Read through the module-level ``DATA`` object on first use.

    Attributes
    ----------
    fam : dict
        ``setup/families.npz``.
    ch : dict
        ``setup/chunks.npz``.
    obs : dict
        ``{star: prepared spectrum}`` (see :func:`load_obs`).
    rescued : numpy.ndarray
        Boolean per family: started from :mod:`astrogf.rescue`.
    """
    def __init__(self):
        self.fam = C.load_families()
        self.ch = dict(np.load(C.SETUPDIR + "chunks.npz"))
        self.obs = {s: load_obs(s) for s in C.STARS if os.path.exists(C.OBSDIR + s + ".npz")}
        rf = C.SETUPDIR + "rescued.npz"          # families started by astrogf.rescue (far too weak at the start)
        self.rescued = np.zeros(len(self.fam["lo"]), bool)
        if os.path.exists(rf):
            self.rescued[np.load(rf)["fam"]] = True


def kernel(fwhm, dlnl):
    """Normalized Gaussian kernel on a uniform ln-lambda grid.

    Parameters
    ----------
    fwhm : float
        FWHM in km/s.
    dlnl : float
        Grid step in ln lambda.

    Returns
    -------
    numpy.ndarray
        Kernel of odd length (+-5 sigma).
    """
    s = fwhm / CL / 2.3548 / dlnl
    x = np.arange(-int(5*s) - 1, int(5*s) + 2)
    k = np.exp(-0.5 * (x / s) ** 2)
    return k / k.sum()


def conv(y, k):
    """Convolve with edge padding (constant end values).

    Parameters
    ----------
    y : numpy.ndarray
        Spectrum.
    k : numpy.ndarray
        Kernel (odd length).

    Returns
    -------
    numpy.ndarray
        Same length as `y`.
    """
    n = len(k) // 2
    yp = np.concatenate([np.full(n, y[0]), y, np.full(n, y[-1])])
    return np.convolve(yp, k, "valid")


def responses(it, st, c, star, run):
    """Responses (Jacobian columns) of the parameters of one chunk and star.

    From this iteration's finite-difference runs when present (also cached as ``runs/iterNN/jac_STAR_cCCCC.npz``),
    otherwise from the cached Jacobian of iteration ``st["jac_iter"]``.

    Parameters
    ----------
    it : int
        Iteration.
    st : dict
        State.
    c : int
        Chunk.
    star : str
        Star.
    run : numpy.lib.npyio.NpzFile
        ``runs/iterNN/STAR_cCCCC.npz``.

    Returns
    -------
    dict
        ``{pid: (i0, i1, values)}``: the response per dex on synthesis pixels ``i0:i1`` (the influence interval).
        Empty if no Jacobian exists yet.
    """
    cache = C.RUNDIR + "iter{:02d}/jac_{}_c{:04d}.npz".format(it, star, c)
    fam = DATA.fam
    if not bool(run["base_only"]):
        wave = run["wave"]
        bj = run["base"][int(run["jac_corner"])].astype(float)
        R = {}
        for r in range(len(run["runs"])):
            d = (run["runs"][r] - bj) / run["run_delta"][r]
            for p in run["run_flat"][run["run_off"][r]:run["run_off"][r+1]]:
                f = st["p_fam"][p]
                i0, i1 = np.searchsorted(wave, [fam["ilo"][f], fam["ihi"][f]])
                R[int(p)] = (i0, i1, d[i0:i1].astype(np.float32))
        pid = np.array(sorted(R), int)
        if DRY or os.path.exists(cache):
            return R
        np.savez(cache, pid=pid, i0=[R[p][0] for p in pid], i1=[R[p][1] for p in pid],
                 val=np.concatenate([R[p][2] for p in pid]) if len(pid) else np.zeros(0, np.float32))
        return R
    jf = C.RUNDIR + "iter{:02d}/jac_{}_c{:04d}.npz".format(int(st["jac_iter"]), star, c)
    if int(st["jac_iter"]) < 0 or not os.path.exists(jf):
        return {}                                   # no Jacobian yet (base-only test run): residuals only
    z = np.load(jf)
    R, o = {}, 0
    for p, i0, i1 in zip(z["pid"], z["i0"], z["i1"]):
        R[int(p)] = (int(i0), int(i1), z["val"][o:o + i1 - i0]); o += i1 - i0
    return R


def load_obs(star):
    """Prepared spectrum of a star, with short usable runs dropped.

    Parameters
    ----------
    star : str
        Star.

    Returns
    -------
    dict
        ``obs/STAR.npz`` with ``ok`` cleared on usable runs shorter than ``OBS_MINRUN`` pixels (slivers between
        masked telluric regions).
    """
    o = dict(np.load(C.OBSDIR + star + ".npz"))
    ok = o["ok"].astype(bool).copy()
    d = np.diff(np.concatenate([[0], ok.astype(int), [0]]))
    for a, b in zip(np.where(d == 1)[0], np.where(d == -1)[0]):
        if b - a < C.OBS_MINRUN:
            ok[a:b] = False
    o["ok"] = ok
    return o


def obs_window(star, f0, f1):
    """Usable observed pixels and weights in a fit window.

    Parameters
    ----------
    star : str
        Star.
    f0, f1 : float
        Window (Angstrom).

    Returns
    -------
    w, f, wt : numpy.ndarray
        Wavelength, flux and weight of the usable pixels. Weight = 1 / (sigma**2 + floor**2), times the pixel
        spacing over ``REF_DLAM`` when ``PER_ANGSTROM``; ``FEATURE_MASK`` windows are removed.
    """
    o = DATA.obs[star]
    i0, i1 = np.searchsorted(o["wave"], [f0, f1])
    w, f, ok = o["wave"][i0:i1], o["flux"][i0:i1].astype(float), o["ok"][i0:i1]
    sg = o["sigma"][i0:i1].astype(float) if "sigma" in o and C.STARS[star]["sigma"] <= 0 else C.STARS[star]["sigma"]
    wt = np.full(len(w), 1.0) / (sg**2 + C.STARS[star]["floor"]**2)
    if C.PER_ANGSTROM and len(w) > 2:
        wt *= np.clip(np.gradient(w), 0, 5*C.REF_DLAM) / C.REF_DLAM
    ok = ok.astype(bool).copy()
    for wm, hw, ms in C.FEATURE_MASK:        # unidentified features (obs are in the rest frame to < 1 km/s)
        if (ms is None or ms == star) and f0 - hw <= wm <= f1 + hw:
            ok &= np.abs(w - wm) > hw
    return w[ok], f[ok], wt[ok]


def star_block(it, st, c, star, pids_all, gl, fwhm=None):
    """Linearized model of one star in one chunk.

    Builds the corner-interpolated, broadened base model, fits the nuisance parameters (velocity, linear continuum)
    with the line parameters fixed, masks pixels no parameter can explain (``MASK_RESID``; rescued lines protected)
    and deep cores (``DEEP_CORE``), and assembles the Jacobian.

    Parameters
    ----------
    it : int
        Iteration.
    st : dict
        State.
    c : int
        Chunk.
    star : str
        Star.
    pids_all : numpy.ndarray
        Active parameter ids of the chunk.
    gl : list of tuple
        Global parameters (:func:`glob_list`).
    fwhm : float, optional
        Broadening (km/s) instead of the star's ``fwhm`` (used by :func:`broadening`).

    Returns
    -------
    dict or None
        ``J`` (npix x [len(pids_all) + 3]: line parameters, then velocity, a0, a1), ``Jg`` (npix x len(gl)), residual
        ``r``, weights ``wt``, velocity ``v``, ``have`` (parameters with a response), pixel arrays ``w``, ``f``,
        ``cont``, ``m`` and counts. None when there is no synthesis or fewer than 20 usable pixels.
    """
    rf = C.RUNDIR + "iter{:02d}/{}_c{:04d}.npz".format(it, star, c)
    if not os.path.exists(rf) or star not in DATA.obs:
        return None
    run = np.load(rf)
    s = C.STARS[star]
    wave = run["wave"]
    wts = np.array([w for _, w in s["corners"]])
    B = np.tensordot(wts, run["base"].astype(float), 1)
    ow, of, owt = obs_window(star, DATA.ch["f0"][c], DATA.ch["f1"][c])
    if len(ow) < 20:
        return None
    k = kernel(fwhm or s["fwhm"], np.log(wave[1] / wave[0]))
    Bb = conv(B, k)
    dB = np.gradient(Bb, wave)
    R = responses(it, st, c, star, run)
    x = (ow - ow.mean()) / max(np.ptp(ow) / 2, 1e-6)
    v = float(st["vel_" + star][c])
    # pixels no parameter can explain get zero weight (as APOGEE masked bad / unidentified / molecular-misfit
    # regions): |resid| > MASK_RESID and the largest single-parameter response there (per dex, broadened) is too
    # small to produce half of the residual with a 1 dex change. Decided after two nuisance passes.
    env = np.zeros(len(wave))
    for p in pids_all:
        if p in R:
            i0, i1, val = R[p]
            env[i0:i1] = np.maximum(env[i0:i1], np.abs(val))
    env = conv(env, k)
    # pixels of rescued families are never masked: their model can still be far too weak (the rescue boost is a
    # rough curve-of-growth guess), and masking would remove the very data that constrains them
    prot = np.zeros(len(ow), bool)
    lr = ow / (1 + v / CL)
    for p in pids_all:
        f = st["p_fam"][p]
        if st["p_type"][p] == 0 and DATA.rescued[f]:
            prot |= (lr >= DATA.fam["lo"][f] - C.RESCUE_PROTECT) & (lr <= DATA.fam["hi"][f] + C.RESCUE_PROTECT)
    # very deep cores (NLTE / chromosphere / 3D, e.g. Sr II 10327) are not fit: strong lines count by their wings
    owt0 = np.where(np.interp(ow / (1 + v / CL), wave, Bb) < C.DEEP_CORE, 0.0, owt)
    owt = owt0.copy()
    # nuisance-only fit (velocity, linear continuum) with line parameters fixed
    for it_n in range(5):
        if it_n == 2:
            rr = np.abs(of - cont * np.interp(ow / (1 + v / CL), wave, Bb))
            bad = (rr > C.MASK_RESID[star]) & (np.interp(ow / (1 + v / CL), wave, env) < 0.5 * rr)
            bad &= ~prot                                     # never hide the absorption a rescued line is for
            owt = np.where(bad, 0.0, owt0)
        lm = ow / (1 + v / CL)
        m = np.interp(lm, wave, Bb)
        A = np.vstack([m, x * m]).T
        cf = np.linalg.lstsq(A * np.sqrt(owt)[:, None], of * np.sqrt(owt), rcond=None)[0]
        cont = cf[0] + cf[1] * x
        dv = -cont * np.interp(lm, wave, dB) * lm / CL
        res = of - cont * m
        num = np.sum(owt * dv * res) - (v - s["vsys"]) / C.VEL_PRIOR_SIG**2
        den = np.sum(owt * dv * dv) + 1 / C.VEL_PRIOR_SIG**2
        v += float(np.clip(num / den, -1.0, 1.0))
        v = float(np.clip(v, s["vsys"] - C.VEL_MAX, s["vsys"] + C.VEL_MAX))
    lm = ow / (1 + v / CL)
    m = np.interp(lm, wave, Bb)
    A = np.vstack([m, x * m]).T
    cf = np.linalg.lstsq(A * np.sqrt(owt)[:, None], of * np.sqrt(owt), rcond=None)[0]
    cont = cf[0] + cf[1] * x
    r = of - cont * m
    J = np.zeros((len(ow), len(pids_all) + 3))
    for j, p in enumerate(pids_all):
        if p not in R:
            continue
        i0, i1, val = R[p]
        full = np.zeros(len(wave)); full[i0:i1] = val
        J[:, j] = cont * np.interp(lm, wave, conv(full, k))
    J[:, -3] = -cont * np.interp(lm, wave, dB) * lm / CL     # velocity (km/s)
    J[:, -2] = m                                               # a0
    J[:, -1] = x * m                                           # a1
    Jg = np.zeros((len(ow), len(gl)))
    if s["fit_abund"]:
        Z = np.floor(DATA.fam["code"][st["p_fam"][pids_all]] + 1e-6).astype(int)
        gfm = st["p_type"][pids_all] == 0
        for iz, (gs, z) in enumerate(gl):
            if gs != star:
                continue
            sel = np.where(gfm & (Z == z) & np.isin(pids_all, list(R)))[0]
            if len(sel):
                Jg[:, iz] = J[:, sel].sum(axis=1)
    return dict(J=J, Jg=Jg, r=r, wt=owt, v=v, nmask=int((owt == 0).sum()), have=np.array([p in R for p in pids_all]), npix=len(ow), w=ow, f=of,
                cont=cont, m=m)


def chunk_system(it, st, c, gl, prune):
    """Normal equations of one chunk (all stars), with pruning.

    Parameters
    ----------
    it : int
        Iteration.
    st : dict
        State.
    c : int
        Chunk.
    gl : list of tuple
        Global parameters.
    prune : bool
        Freeze insensitive (data-only sigma > ``SENS_MAX_SIG``) and degenerate (abs(rho) > ``RHO_TIE``) parameters.

    Returns
    -------
    dict or None
        Local matrix ``A``, local-global block ``Ag``, global block ``Agg``, right-hand sides ``b``, ``bg`` (priors
        included), parameter bookkeeping (``pids``, ``keep``, ``frozen``, ``sig_data``) and per-star chi2,
        velocities and pixel counts. None if the chunk has no data or no parameters.
    """
    pids = np.where(st["p_active"] & (DATA.fam["chunk"][st["p_fam"]] == c))[0]
    blocks = {s: star_block(it, st, c, s, pids, gl) for s in C.STARS}
    blocks = {s: b for s, b in blocks.items() if b is not None}
    if not blocks or len(pids) == 0:
        return None
    nl = len(pids)
    stars = list(blocks)
    n = nl + 3 * len(stars)
    ng = len(gl)

    def assemble(keep):
        A = np.zeros((n, n)); Ag = np.zeros((n, ng)); Agg = np.zeros((ng, ng)); b = np.zeros(n); bg = np.zeros(ng)
        for k, s in enumerate(stars):
            B = blocks[s]
            Jl = np.zeros((B["npix"], n))
            Jl[:, np.where(keep)[0]] = B["J"][:, :nl][:, keep]
            Jl[:, nl + 3*k:nl + 3*k + 3] = B["J"][:, -3:]
            Jw = Jl * B["wt"][:, None]
            A += Jl.T @ Jw; Ag += Jw.T @ B["Jg"]; Agg += B["Jg"].T @ (B["Jg"] * B["wt"][:, None])
            b += Jw.T @ B["r"]; bg += B["Jg"].T @ (B["wt"] * B["r"])
        return A, Ag, Agg, b, bg

    keep = np.ones(nl, bool)
    A, Ag, Agg, b, bg = assemble(keep)
    F = np.diag(A)[:nl].copy()
    sig_data = np.where(F > 0, 1 / np.sqrt(np.maximum(F, 1e-300)), np.inf)
    frozen = np.zeros(nl, bool)
    if prune:
        smax = np.array([C.SENS_MAX_SIG["gf" if t == 0 else "dmp"] for t in st["p_type"][pids]])
        frozen |= (sig_data > smax) & ~DATA.rescued[st["p_fam"][pids]]   # rescued families are kept
        # strongly correlated pairs: freeze the weaker. The priors count: a lab gf (tight prior) breaks the gf /
        # damping degeneracy of a strong line, so its damping stays free (with data alone it would be frozen)
        prior = 1 / st["p_sig"][pids] ** 2
        while True:
            kk = np.where(~frozen)[0]
            if len(kk) < 2:
                break
            Fm = A[np.ix_(kk, kk)] + np.diag(prior[kk] + 1e-6 * np.diag(A)[kk] + 1e-12)
            Cv = np.linalg.pinv(Fm)
            d = np.sqrt(np.abs(np.diag(Cv)))
            rho = Cv / np.outer(d, d)
            np.fill_diagonal(rho, 0)
            i, j = np.unravel_index(np.argmax(np.abs(rho)), rho.shape)
            if abs(rho[i, j]) < C.RHO_TIE:
                break
            frozen[kk[i] if F[kk[i]] < F[kk[j]] else kk[j]] = True
        keep = ~frozen
        A, Ag, Agg, b, bg = assemble(keep)
    # priors (line params centred on p_cen: 0, or the lab value for lab lines; velocity on vsys) and drop frozen rows
    val = st["p_val"][pids]
    cen = st["p_cen"][pids] if "p_cen" in st else np.zeros(nl)
    for j in range(nl):
        if keep[j]:
            w = 1 / st["p_sig"][pids[j]]**2
            A[j, j] += w; b[j] -= (val[j] - cen[j]) * w
    for k, s in enumerate(stars):
        j = nl + 3*k
        A[j, j] += 1 / C.VEL_PRIOR_SIG**2
        b[j] -= (blocks[s]["v"] - C.STARS[s]["vsys"]) / C.VEL_PRIOR_SIG**2
    idx = np.concatenate([np.where(keep)[0], nl + np.arange(3 * len(stars))])
    A, Ag, b = A[np.ix_(idx, idx)], Ag[idx], b[idx]
    A[np.diag_indices_from(A)] *= (1 + C.LM_DAMP)
    chi2 = {s: float(np.sum(blocks[s]["wt"] * blocks[s]["r"]**2)) for s in stars}
    npx = {s: int((blocks[s]["wt"] > 0).sum()) for s in stars}
    out = dict(c=c, pids=pids, keep=keep, frozen=frozen, sig_data=sig_data, A=A, Ag=Ag, Agg=Agg, b=b, bg=bg,
               stars=stars, vel={s: blocks[s]["v"] for s in stars}, chi2=chi2, npix=npx,
               have={s: blocks[s]["have"] for s in stars})
    if DUMP:
        out["blocks"] = blocks
    return out


def solve_local(S, dg, st):
    """Local step of a chunk given the global step.

    Parameters
    ----------
    S : dict
        Output of :func:`chunk_system`.
    dg : numpy.ndarray
        Global (abundance) step.
    st : dict
        State.

    Returns
    -------
    numpy.ndarray
        Step of the kept line parameters followed by the nuisance parameters, within the bounds and the
        per-iteration step limits (``MAXSTEP``, ``p_trust``), by an active-set re-solve.
    """
    A, b = S["A"], S["b"] - S["Ag"] @ dg
    kp = S["pids"][S["keep"]]
    nl = len(kp)
    val = st["p_val"][kp]
    lim = np.array([C.MAXSTEP["gf" if t == 0 else "dmp"] for t in st["p_type"][kp]])
    if "p_trust" in st:
        lim = np.minimum(lim, st["p_trust"][kp])
    lo = np.maximum(st["p_lo"][kp] - val, -lim)
    hi = np.minimum(st["p_hi"][kp] - val, lim)
    fixed = np.zeros(len(b), bool)
    x = np.zeros(len(b))
    for _ in range(6):
        fr = ~fixed
        rhs = b[fr] - A[np.ix_(fr, fixed)] @ x[fixed]
        x[fr] = np.linalg.solve(A[np.ix_(fr, fr)], rhs)
        xl = x[:nl]
        bad = (~fixed[:nl]) & ((xl < lo) | (xl > hi))
        if not bad.any():
            break
        x[:nl] = np.clip(xl, lo, hi)
        fixed[:nl] |= bad
    return x


def broadening(it, star, grid):
    """Chi2 of weak lines against the broadening FWHM (prints a table and the best value).

    Only pixels away (> 1.5 Angstrom) from strong families and with model depth < 0.3 count, so that damping does
    not drive the width.

    Parameters
    ----------
    it : int
        Iteration (needs its synthesis in ``runs/``).
    star : str
        Star.
    grid : numpy.ndarray
        FWHM values (km/s).
    """
    st = load_state(it)
    tot = np.zeros(len(grid))
    for c in range(len(DATA.ch["c0"])):
        pids = np.where(st["p_active"] & (DATA.fam["chunk"][st["p_fam"]] == c))[0]
        for i, fw in enumerate(grid):
            B = star_block(it, st, c, star, pids, [], fwhm=fw)
            if B is not None:
                # weak lines only: away (> 1.5 A) from strong families, and model depth < 0.3, so that damping
                # (degenerate with broadening in strong lines) does not drive the width
                sc = 0.5 * (DATA.fam["lo"] + DATA.fam["hi"])[DATA.fam["strong"]]
                sc = sc[(sc > B["w"][0] - 5) & (sc < B["w"][-1] + 5)]
                far = np.ones(len(B["w"]), bool) if len(sc) == 0 else \
                    np.min(np.abs(B["w"][:, None] - sc[None, :]), axis=1) > 1.5
                use = far & ((B["f"] - B["r"]) > 0.7)
                tot[i] += np.sum((B["wt"] * B["r"]**2)[use])
    for fw, t in zip(grid, tot):
        print("{} fwhm {:5.2f} km/s  chi2 {:.6g}".format(star, fw, t))
    print("best", grid[np.argmin(tot)])


def main():
    """Command-line entry point (``python -m astrogf.solve``); see the module docstring."""
    ap = argparse.ArgumentParser()
    ap.add_argument("iter", type=int)
    ap.add_argument("--no-prune", action="store_true")
    ap.add_argument("--broadening", default=None)
    ap.add_argument("--chunks", default=None)
    ap.add_argument("--dump", action="store_true", help="save obs / model / predicted model per chunk to diag/")
    ap.add_argument("--dry", action="store_true", help="diagnostics only: write no state, cache or diag tables")
    arg = ap.parse_args()
    it = arg.iter
    global DUMP, DRY
    DUMP, DRY = arg.dump, arg.dry
    if arg.broadening:
        broadening(it, arg.broadening, np.arange(0.5, 5.01, 0.25) if arg.broadening == "sun"
                   else np.arange(1.0, 14.01, 0.5))
        return
    st = load_state(it)
    first_jac = not bool(st["pruned"]) and not arg.no_prune
    gl = glob_list(st)
    nc = len(DATA.ch["c0"])
    c0, c1 = (0, nc) if arg.chunks is None else map(int, arg.chunks.split(":"))
    systems = []
    for c in range(c0, c1):
        S = chunk_system(it, st, c, gl, first_jac)
        if S is not None:
            systems.append(S)
    print(len(systems), "chunks with data", flush=True)
    new = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in st.items()}
    # pruning bookkeeping and free abundances
    for S in systems:
        new["p_active"][S["pids"][S["frozen"]]] = False
    Zp = np.floor(DATA.fam["code"][st["p_fam"]] + 1e-6).astype(int)
    gval = np.array([st["abu_val_" + s][list(st["abu_z"]).index(z)] for s, z in gl])
    if gl:
        cnt = []
        for s, z in gl:
            n = 0
            for S in systems:
                if s in S["have"]:
                    m = S["keep"] & S["have"][s] & (Zp[S["pids"]] == z) & (st["p_type"][S["pids"]] == 0)
                    n += int(m.sum())
            cnt.append(n)
        free = (np.array(cnt) >= C.ABU_MIN_FAM) & ~np.isin([z for _, z in gl], C.ABU_FIXED)
        nz = len(st["abu_z"])
        for k, s in enumerate(C.ABU_STARS):
            new["abu_free_" + s] = free[k * nz:(k + 1) * nz]
    else:
        free = np.zeros(0, bool)
    fz = np.where(free)[0]
    # global (abundance) step via Schur complement
    dg = np.zeros(len(gl))
    if len(fz):
        Sg = np.zeros((len(fz), len(fz))); sg = np.zeros(len(fz))
        for S in systems:
            Ag = S["Ag"][:, fz]
            X = np.linalg.solve(S["A"], np.column_stack([Ag, S["b"]]))
            Sg += S["Agg"][np.ix_(fz, fz)] - Ag.T @ X[:, :-1]
            sg += S["bg"][fz] - Ag.T @ X[:, -1]
        Sg += np.eye(len(fz)) / C.ABU_PRIOR_SIG**2
        sg -= gval[fz] / C.ABU_PRIOR_SIG**2
        d = np.clip(np.linalg.solve(Sg, sg), -C.MAXSTEP["abu"], C.MAXSTEP["abu"])
        dg[fz] = d
        nz = len(st["abu_z"])
        for k, s in enumerate(C.ABU_STARS):
            new["abu_val_" + s] = st["abu_val_" + s] + dg[k * nz:(k + 1) * nz]
        cov = np.linalg.inv(Sg)
    os.makedirs(C.ROOT + "diag", exist_ok=True)
    sfx = "_dry" if DRY else ""
    fc = open(C.ROOT + "diag/iter{:02d}_chunks{}.txt".format(it, sfx), "w")
    fp = open(C.ROOT + "diag/iter{:02d}_params{}.txt".format(it, sfx), "w")
    fc.write("# chunk c0 c1 nparam nfrozen " + " ".join("chi2nu_{0} npix_{0} v_{0}".format(s) for s in C.STARS) + "\n")
    fp.write("# pid fam centre code type value step sig_data active\n")
    tot = {s: [0.0, 0] for s in C.STARS}
    for S in systems:
        c = S["c"]
        dgl = dg if len(dg) else np.zeros(0)
        x = solve_local(S, dgl, st)
        kp = S["pids"][S["keep"]]
        nl = len(kp)
        new["p_val"][kp] = st["p_val"][kp] + x[:nl]
        for k, s in enumerate(S["stars"]):
            vs = C.STARS[s]["vsys"]                      # a chunk velocity is a small wavelength-scale correction:
            new["vel_" + s][c] = np.clip(S["vel"][s] + np.clip(x[nl + 3*k], -1.0, 1.0), vs - C.VEL_MAX, vs + C.VEL_MAX)
            tot[s][0] += S["chi2"][s]; tot[s][1] += S["npix"][s]
        step = dict(zip(kp, x[:nl]))
        if DUMP:
            dd = {}
            for k, s in enumerate(S["stars"]):
                B = S["blocks"][s]
                xl = np.zeros(B["J"].shape[1])
                xl[:len(S["pids"])][S["keep"]] = x[:nl]
                xl[-3:] = x[nl + 3*k:nl + 3*k + 3]
                pred = (B["f"] - B["r"]) + B["J"] @ xl + (B["Jg"][:, fz] @ dg[fz] if len(fz) else 0.0)
                dd.update({s + "_w": B["w"], s + "_f": B["f"], s + "_m": B["f"] - B["r"], s + "_p": pred,
                           s + "_wt": B["wt"], s + "_v": B["v"], s + "_have": B["have"]})
            pf = st["p_fam"][S["pids"]]
            cen = 0.5 * (DATA.fam["lo"][pf] + DATA.fam["hi"][pf])
            np.savez(C.ROOT + "diag/iter{:02d}_dump_c{:04d}.npz".format(it, c), cen=cen, typ=st["p_type"][S["pids"]],
                     code=DATA.fam["code"][pf], step=np.array([step.get(p, 0.0) for p in S["pids"]]),
                     keep=S["keep"], pid=S["pids"], val=st["p_val"][S["pids"]], sig_data=S["sig_data"],
                     lo=DATA.fam["lo"][pf], hi=DATA.fam["hi"][pf], rescued=DATA.rescued[pf],
                     prior_sig=st["p_sig"][S["pids"]], at_bound=(st["p_val"][S["pids"]] >= st["p_hi"][S["pids"]] - 1e-3) |
                     (st["p_val"][S["pids"]] <= st["p_lo"][S["pids"]] + 1e-3),
                     c0=DATA.ch["c0"][c], c1=DATA.ch["c1"][c], stars=np.array(S["stars"]), iteration=it, **dd)
        for j, p in enumerate(S["pids"]):
            f = st["p_fam"][p]
            fp.write("{} {} {:.3f} {:.2f} {} {:+.3f} {:+.3f} {:.3f} {}\n".format(
                p, f, 0.5*(DATA.fam["lo"][f] + DATA.fam["hi"][f]), DATA.fam["code"][f],
                "gf" if st["p_type"][p] == 0 else "dmp", new["p_val"][p], step.get(p, 0.0), S["sig_data"][j],
                int(new["p_active"][p])))
        fc.write("{} {:.2f} {:.2f} {} {} ".format(c, DATA.ch["c0"][c], DATA.ch["c1"][c], len(S["pids"]),
                                                  int(S["frozen"].sum())))
        fc.write(" ".join("{:.3f} {} {:+.3f}".format(S["chi2"][s] / S["npix"][s], S["npix"][s], S["vel"][s])
                          if s in S["chi2"] else "nan 0 nan" for s in C.STARS) + "\n")
    fc.close(); fp.close()
    for s, (ch2, n) in tot.items():
        if n:
            print("{:9s} chi2/npix (before step) {:.4f}  ~rms {:.4f}  npix {}".format(
                s, ch2 / n, np.sqrt(ch2 / n / (1 / (C.STARS[s]["sigma"]**2 + C.STARS[s]["floor"]**2))), n))
    if len(fz):
        print("abundances (offset from start, sigma):")
        for k, i in enumerate(fz):
            s, z = gl[i]
            print("  {:9s} Z={:2d} {:+.3f} (+-{:.3f}) step {:+.3f}".format(s, z, gval[i] + dg[i], np.sqrt(cov[k, k]),
                                                                          dg[i]))
    if first_jac:
        new["pruned"] = True
        a0 = st["p_active"].sum(); a1 = new["p_active"].sum()
        print("pruned {} of {} parameters -> {} active".format(a0 - a1, a0, a1))
        # sensitivity vs proxy, to tune PROXY_MIN
        with open(C.ROOT + "diag/iter{:02d}_proxy.txt".format(it), "w") as f:
            for s in C.STARS:
                if "p_" + s not in DATA.fam:
                    continue
                pr = DATA.fam["p_" + s][st["p_fam"]]
                for lo in np.arange(-16, -8, 0.5):
                    m = (pr >= lo) & (pr < lo + 0.5) & (st["p_type"] == 0) & st["p_active"]
                    if m.sum():
                        f.write("{} proxy {:+.1f} n {:5d} kept {:.2f}\n".format(s, lo, m.sum(),
                                                                               new["p_active"][m].mean()))
    # a family whose gf is pinned at a bound is not described by this line (missing / misidentified opacity):
    # its damping must not absorb the rest -> reset damping to the starting value and freeze it.
    # Not for lab gf: their bounds are the lab error, so a gf at its bound is expected, and damping is then the
    # free parameter that must take up the line width.
    lab = new["p_lab"] if "p_lab" in new else np.zeros(len(new["p_type"]), bool)
    atb = (new["p_type"] == 0) & new["p_active"] & ~lab & ((new["p_val"] >= new["p_hi"] - 1e-3) |
                                                            (new["p_val"] <= new["p_lo"] + 1e-3))
    dm = (new["p_type"] == 1) & np.isin(new["p_fam"], new["p_fam"][atb]) & new["p_active"]
    new["p_val"][dm] = 0.0
    new["p_active"][dm] = False
    if dm.any():
        print("froze {} damping parameters whose family gf is at a bound ({} gf at bounds)".format(int(dm.sum()),
                                                                                           int(atb.sum())))
    # per-parameter trust: halve when a step reverses sign (oscillation), grow back when steps keep direction
    steps = new["p_val"] - st["p_val"]
    mx = np.where(st["p_type"] == 0, C.MAXSTEP["gf"], C.MAXSTEP["dmp"])
    trust = st["p_trust"].copy() if "p_trust" in st else mx.copy()
    prev = st["p_step"] if "p_step" in st else np.zeros_like(steps)
    flip = (np.sign(steps) * np.sign(prev) < 0) & (np.abs(steps) > 0.02)
    hit = np.abs(steps) >= 0.9 * trust                   # grow only when the limit actually bound
    trust = np.where(flip, 0.5 * trust, np.where(hit, np.minimum(1.5 * trust, mx), trust))
    trust = np.maximum(trust, 0.01)
    new["p_trust"], new["p_step"] = trust, steps
    print("trust: {} steps reversed sign; median trust gf {:.3f} dmp {:.3f}".format(
        int(flip.sum()), np.median(trust[st["p_type"] == 0]), np.median(trust[st["p_type"] == 1])))
    new["iteration"] = it + 1
    if os.path.exists(C.RUNDIR + "iter{:02d}/".format(it)) and any(
            not bool(np.load(C.RUNDIR + "iter{:02d}/{}_c{:04d}.npz".format(it, s, S["c"]))["base_only"])
            for S in systems[:1] for s in S["stars"]):
        new["jac_iter"] = it
    if DRY:
        print("dry run: no state written")
        return
    np.savez(C.STATEDIR + "iter{:02d}.npz".format(it + 1), **new)
    m = new["p_active"]
    print("wrote state iter{:02d}: active {} (gf {}, dmp {}); median |dgf| {:.3f}, |ddmp| {:.3f}".format(
        it + 1, m.sum(), (m & (new["p_type"] == 0)).sum(), (m & (new["p_type"] == 1)).sum(),
        np.median(np.abs(new["p_val"][m & (new["p_type"] == 0)])) if m.any() else 0,
        np.median(np.abs(new["p_val"][m & (new["p_type"] == 1)])) if (m & (new["p_type"] == 1)).any() else 0))


class _LazyData:
    """Proxy for :class:`Data` that reads the setup files on first attribute access, so the module imports (and
    ``--help`` works) outside a fit directory.
    """
    _d = None

    def __getattr__(self, k):
        if _LazyData._d is None:
            _LazyData._d = Data()
        return getattr(_LazyData._d, k)


DATA = _LazyData()
DUMP = False
DRY = False
if __name__ == "__main__":
    main()
