"""Step 1 of the staged calibration: fit one star's atmosphere and abundances with the line list fixed.

Usage
-----
::

    python -m astrogf.stepfit STAR ITER NCPU [--chunks I0:I1] [--every N] [--niter 8] [--out JSON]
                              [--teff-sig 80] [--logg-sig 0.15] [--xm-sig 0.3] [--fix teff,logg]
                              [--lab-only Z,Z] [--labfile FILE] [--lab-win 0.5]
                              [--xh-prior Z:v:s,...] [--xm-prior Z:v:s,...] [--maskres 0.10] [--start JSON]

The line list is the starting list plus the gf / damping offsets of state ITER in ``AGF_ROOT`` (e.g. the
Sun-only step 0). Writes ``OUT`` (default ``ROOT/stars/STAR.json``): parameters, errors, the history and
per-chunk chi2. A directory of these files is what ``AGF_STARFIT`` reads. Scratch only: nothing in ``runs/`` or
``state/`` is touched.

Notes
-----
Parameters (Gauss-Newton with priors):

- Teff, log g: Gaussian priors on the configured (literature) values, which are interferometric /
  asteroseismic and more fundamental than an H-band spectrum (``--teff-sig``, ``--logg-sig``); or held with
  ``--fix``.
- [M/H]: model-atmosphere metallicity; every abundance scales with it and [Fe/M] = 0, so [M/H] = [Fe/H].
- vmicro: microturbulence (km/s).
- fwhm: Gaussian broadening after synthesis (km/s): instrument, macroturbulence, rotation.
- [X/M]: per element with lines in the star (C, N, O included; Fe tied to [M/H]); prior 0 +- ``--xm-sig``
  around the start value, or ``--xm-prior`` / ``--xh-prior`` (literature). ``--lab-only`` elements take their
  abundance from lab-gf lines only.

Model: in every chunk the spectrum is the trilinear interpolation of the 8 MARCS corners around
(Teff, log g, [M/H]) (alpha fixed at the star's ``am``); the derivatives in Teff, log g and [M/H] (atmosphere)
are analytic from the corner weights. The vmicro and abundance derivatives are finite differences at the corner
of largest weight (approximate Jacobian, exact residual, as in the line-list fit). [M/H] also moves every
abundance: its derivative adds all element derivatives of the chunk. Per chunk, a velocity and a linear
continuum are fitted and projected out. Pixels: the star's usable pixels (weights as in the line-list fit),
without deep cores and without pixels the first model misses by more than ``--maskres``.
"""
import os, sys, json, shutil, tempfile, argparse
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
T_NODES = np.array([2800, 2900, 3000, 3100, 3200, 3300, 3400, 3500, 3600, 3700, 3800, 3900, 4000] +
                   list(range(4250, 8001, 250)), float)
ZFREE = [6, 7, 8, 11, 12, 13, 14, 15, 16, 19, 20, 21, 22, 23, 24, 25, 27, 28, 29, 58, 60]
ALPHA = (8, 10, 12, 14, 16, 18, 20, 22)
DVT, DAB, DFW = 0.25, 0.15, 0.5


def cell(t, g, z, pp):
    """MARCS grid cell around a point, with trilinear weights and their derivatives.

    Parameters
    ----------
    t, g, z : float
        Teff (K), log g, [M/H].
    pp : bool
        Plane-parallel (dwarf) grid; else spherical.

    Returns
    -------
    list of dict
        The 8 corners: ``t``, ``g``, ``z``, weight ``w`` and the weight derivatives ``dt``, ``dg``, ``dz``.
    """
    i = int(np.clip(np.searchsorted(T_NODES, t) - 1, 0, len(T_NODES) - 2))
    t0, t1 = T_NODES[i], T_NODES[i + 1]
    gl = (3.5, 5.5) if pp else (-0.5, 3.0)
    g0 = float(np.clip(np.floor(g / 0.5) * 0.5, gl[0], gl[1] - 0.5)); g1 = g0 + 0.5
    z0 = float(np.clip(np.floor(z / 0.25) * 0.25, -2.5, 0.75)); z1 = z0 + 0.25
    ut, ug, uz = (t - t0) / (t1 - t0), (g - g0) / 0.5, (z - z0) / 0.25
    out = []
    for kt, tt in ((0, t0), (1, t1)):
        for kg, gg in ((0, g0), (1, g1)):
            for kz, zz in ((0, z0), (1, z1)):
                ft, fg, fz = (ut if kt else 1 - ut), (ug if kg else 1 - ug), (uz if kz else 1 - uz)
                st_, sg_, sz_ = (1 if kt else -1) / (t1 - t0), (1 if kg else -1) / 0.5, (1 if kz else -1) / 0.25
                out.append(dict(t=int(tt), g=gg, z=zz, w=ft * fg * fz,
                                dt=st_ * fg * fz, dg=ft * sg_ * fz, dz=ft * fg * sz_))
    return out


def abund(P):
    """log epsilon (99) for stepfit parameters.

    Parameters
    ----------
    P : dict
        Parameters with ``mh`` and ``xm`` ({Z: [X/M]}); the alpha enhancement is the star's ``am``.

    Returns
    -------
    numpy.ndarray
    """
    sys.path.insert(0, C.SYNPY)
    from synspec import atomic
    sol = atomic.solar().copy()
    ab = sol.copy()
    ab[2:] += P["mh"]
    for z in ALPHA:
        ab[z - 1] += G["am"]
    for z, v in P["xm"].items():
        ab[int(z) - 1] = sol[int(z) - 1] + P["mh"] + v
    return np.maximum(ab, -5.0)


def task(job):
    """Synthesize one chunk for one model and abundance set (pool worker).

    Parameters
    ----------
    job : tuple
        ``(chunk, kind, model_file, abund, vmicro)``.

    Returns
    -------
    tuple
        ``(chunk, kind, wave, spec)``; `wave` is the error's repr on failure.
    """
    c, kind, model, ab, vt = job
    star = G["star"]
    s = dict(G["base"]); s.update(corners=[(model, 1.0)], vmicro=float(vt), mh=0.0)
    C.ALL_STARS[star] = s; C.STARS[star] = s
    wd = tempfile.mkdtemp(prefix="sf", dir=G["work"])
    try:
        wave, spec = S.run(star, G["sub"][c], G["s0"][c], G["s1"][c], 0, ab, workroot=wd)
    except Exception as e:                                     # noqa: BLE001
        return c, kind, repr(e), None
    finally:
        shutil.rmtree(wd, ignore_errors=True)
    return c, kind, wave, spec


def chunk_elements(a, idx, star):
    """Elements with lines the star can see in a sub-list.

    Parameters
    ----------
    a : numpy.ndarray
        Line list.
    idx : numpy.ndarray
        Lines of the chunk.
    star : str
        Star.

    Returns
    -------
    list of int
        Atomic numbers among ``ZFREE`` with a line above ``PROXY_MIN - 0.5``, plus C, N, O and Fe.
    """
    from . import setup as agf_setup
    v = a["v"][idx]
    Z = np.floor(v[:, 1] + 1e-6).astype(int)
    p = agf_setup.proxy(a, idx, star)
    seen = set(Z[p > C.PROXY_MIN[star] - 0.5].tolist())
    return sorted((seen & set(ZFREE)) | {6, 7, 8, 26})


def main():
    """Command-line entry point (``python -m astrogf.stepfit``); see the module docstring."""
    ap = argparse.ArgumentParser()
    ap.add_argument("star"); ap.add_argument("iter", type=int); ap.add_argument("ncpu", type=int)
    ap.add_argument("--chunks", default=None)
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--niter", type=int, default=8)
    ap.add_argument("--teff-sig", type=float, default=80.0)
    ap.add_argument("--logg-sig", type=float, default=0.15)
    ap.add_argument("--xm-sig", type=float, default=0.3)
    ap.add_argument("--fix", default="", help="comma list of parameters held fixed, e.g. teff,logg")
    ap.add_argument("--lab-only", default="", help="comma list of Z whose abundance comes only from lab-gf lines "
                    "(the prior file's lines with a centre): their derivative is kept only within --lab-win of those lines")
    ap.add_argument("--labfile", default=None, help="prior override file with the lab lines (default setup/prior_override.txt)")
    ap.add_argument("--lab-win", type=float, default=0.5, help="A, half-width of a lab line's window")
    ap.add_argument("--xh-prior", default="", help="literature priors on [X/H] (GAS07 scale): Z:value:sigma,...")
    ap.add_argument("--xm-prior", default="", help="priors on [X/M] (= [X/Fe]): Z:value:sigma,... (replace the default)")
    ap.add_argument("--maskres", type=float, default=0.10)
    ap.add_argument("--start", default=None, help="JSON of an earlier stepfit run to start from")
    ap.add_argument("--out", default=None)
    arg = ap.parse_args()
    star, it = arg.star, arg.iter
    base = dict(C.ALL_STARS[star])
    C.STARS[star] = base
    if star not in SV.DATA.obs:
        SV.DATA.obs[star] = SV.load_obs(star)
    pp = os.path.basename(base["corners"][0][0]).startswith("p")
    # literature (configured) parameters: priors for Teff / log g, start for the rest
    tlit = sum(w * float(os.path.basename(m)[1:5]) for m, w in base["corners"])
    glit = sum(w * float(os.path.basename(m).split("_g")[1][:4]) for m, w in base["corners"])
    sys.path.insert(0, C.SYNPY)
    from synspec import atomic
    sol = atomic.solar()
    xm0 = {}
    for z in ZFREE:
        if z in base.get("cno", {}):
            xm0[z] = base["cno"][z] - sol[z - 1] - base["mh"]
        elif z in base.get("xh", {}):
            xm0[z] = base["xh"][z] - base["mh"]
        else:
            xm0[z] = base["am"] if z in ALPHA else 0.0
    if 26 in base.get("xh", {}):
        mh0 = base["xh"][26]
    else:
        mh0 = base["mh"]
    P = dict(teff=tlit, logg=glit, mh=mh0, vt=base["vmicro"], fwhm=base["fwhm"], xm=xm0)
    if arg.start:
        q = json.load(open(arg.start))["params"]
        P = dict(teff=q["teff"], logg=q["logg"], mh=q["mh"], vt=q["vt"], fwhm=q["fwhm"],
                 xm={int(k): v for k, v in q["xm"].items()})
    P0 = json.loads(json.dumps(P, default=float)); P0["xm"] = {int(k): v for k, v in P0["xm"].items()}
    G.update(star=star, base=base, am=base["am"])
    # line list of state ITER, one sub-list per chunk
    st = SV.load_state(it)
    fam = SV.DATA.fam
    a = L.read(C.ATOMLIST)
    dgf, ddm = R.line_offsets(a, st, fam)
    # --lab-only elements: their lab lines go back to the lab gf (the prior centre of the lab file), so that the
    # abundance is measured on the lab scale, not on gf values the line-list fit may have traded against it
    labz0 = [int(z) for z in filter(None, arg.lab_only.split(","))]
    if labz0:
        cen = 0.5 * (fam["lo"] + fam["hi"])
        code = a["v"][fam["flat"][fam["off"][:-1]], 1]
        nset = 0
        for l in open(arg.labfile or C.SETUPDIR + "prior_override.txt"):
            q = l.split("#")[0].split()
            if len(q) < 6 or int(float(q[1])) not in labz0:
                continue
            for f in np.where((np.abs(cen - float(q[0])) < 0.05) & (np.abs(code - float(q[1])) < 0.005))[0]:
                j = fam["flat"][fam["off"][f]:fam["off"][f + 1]]
                dgf[j] = float(q[5]); nset += 1
        print("lab-only elements: {} lab families set to their lab gf".format(nset), flush=True)
    ch = SV.DATA.ch
    nc = len(ch["c0"])
    c0, c1 = (0, nc) if arg.chunks is None else map(int, arg.chunks.split(":"))
    work = C.ROOT + "work/stepfit_{}/".format(star)
    os.makedirs(work, exist_ok=True)
    obs, sub, s0, s1, els = {}, {}, {}, {}, {}
    for c in range(c0, c1, arg.every):
        ow, of, owt = SV.obs_window(star, ch["f0"][c], ch["f1"][c])
        if len(ow) < 50:
            continue
        obs[c] = (ow, of, owt)
        s0[c], s1[c] = float(ch["s0"][c]), float(ch["s1"][c])
        idx = L.sublist(a, s0[c] - C.SUBLIST_PAD, s1[c] + C.SUBLIST_PAD)
        sl = np.concatenate([a[idx], a[-1:]])
        sl["v"][:-1, L.GF] += dgf[idx]
        sl["v"][:-1, L.GW] += ddm[idx]
        sub[c] = work + "c{:04d}.11".format(c)
        L.write(sub[c], sl)
        ii = L.sublist(a, s0[c], s1[c])
        els[c] = chunk_elements(a, ii, star)
    chunks = sorted(obs)
    G.update(sub=sub, s0=s0, s1=s1, work=work)
    zall = sorted(set(z for c in chunks for z in els[c]))
    zfit = [z for z in zall if z != 26]
    print("{}: {} chunks; line list = state {} of {}; elements fitted: {}".format(
        star, len(chunks), it, C.ROOT, " ".join(str(z) for z in zfit)), flush=True)
    print("start / prior: Teff {:.0f} +- {:.0f}, log g {:.2f} +- {:.2f}, [M/H] {:+.2f}, vmicro {:.2f}, fwhm {:.1f}".format(
        P["teff"], arg.teff_sig, P["logg"], arg.logg_sig, P["mh"], P["vt"], P["fwhm"]), flush=True)
    names = ["teff", "logg", "mh", "vt", "fwhm"] + ["X{}".format(z) for z in zfit]
    npar = len(names)
    prior_sig = np.array([arg.teff_sig, arg.logg_sig, 1.0, 1.0, 3.0] + [arg.xm_sig] * len(zfit))
    prior_cen = np.array([tlit, glit, P0["mh"], P0["vt"], P0["fwhm"]] + [P0["xm"][z] for z in zfit])
    maxstep = np.array([100.0, 0.2, 0.15, 0.3, 1.5] + [0.15] * len(zfit))
    for q in filter(None, arg.xm_prior.split(",")):
        z, v, sg = q.split(":")
        if int(z) in zfit:
            prior_cen[5 + zfit.index(int(z))], prior_sig[5 + zfit.index(int(z))] = float(v), float(sg)
            print("prior [X/M] Z={} {:+.2f}+-{:.2f}".format(z, float(v), float(sg)), flush=True)
    # literature [X/H] priors: a pseudo-observation of [M/H] + [X/M]; they replace the [X/M] prior of that element
    xhp = {}
    for q in filter(None, arg.xh_prior.split(",")):
        z, v, sg = q.split(":")
        if int(z) in zfit:
            xhp[int(z)] = (float(v), float(sg))
            prior_sig[5 + zfit.index(int(z))] = 10.0
    # lab-gf lines of the --lab-only elements: the abundance derivative is kept only in their windows
    labz = [int(z) for z in filter(None, arg.lab_only.split(","))]
    labw = {z: [] for z in labz}
    if labz:
        for l in open(arg.labfile or C.SETUPDIR + "prior_override.txt"):
            q = l.split("#")[0].split()
            if len(q) >= 6 and int(float(q[1])) in labw:
                labw[int(float(q[1]))].append(float(q[0]))
        print("lab-only abundances:", ", ".join("Z={} from {} lab lines".format(z, len(v)) for z, v in labw.items()),
              flush=True)
    labw = {z: np.array(v) for z, v in labw.items()}
    if xhp:
        print("literature [X/H] priors:", ", ".join("Z={} {:+.2f}+-{:.2f}".format(z, *v) for z, v in xhp.items()), flush=True)
    mask = {}
    hist = []
    os.makedirs(C.WORKDIR, exist_ok=True)
    for n in range(arg.niter):
        cor = cell(P["teff"], P["logg"], P["mh"], pp)
        models = [C._marcs(k["t"], k["g"], k["z"], G["am"], pp) for k in cor]
        miss = [m for m in models if not os.path.exists(m)]
        if miss:
            sys.exit("missing MARCS models: {}".format(miss))
        jc = int(np.argmax([k["w"] for k in cor]))
        ab = abund(P)
        jobs = []
        for c in chunks:
            for k, m in enumerate(models):
                jobs.append((c, ("corner", k), m, ab, P["vt"]))
            jobs.append((c, ("vt",), models[jc], ab, P["vt"] + DVT))
            for z in els[c]:
                ab2 = ab.copy(); ab2[z - 1] += DAB
                jobs.append((c, ("ab", z), models[jc], ab2, P["vt"]))
        RES = {c: {} for c in chunks}
        with Pool(arg.ncpu) as pool:
            for c, kind, wave, spec in pool.imap_unordered(task, jobs, chunksize=2):
                if isinstance(wave, str):
                    print("FAIL", c, kind, wave, flush=True)
                    continue
                RES[c][kind] = (wave, spec)
        A = np.zeros((npar, npar)); b = np.zeros(npar); chi = 0.0; npx = 0; chic = {}
        for c in chunks:
            rr = RES[c]
            if any(("corner", k) not in rr for k in range(8)) or ("vt",) not in rr:
                continue
            wave = rr[("corner", 0)][0]
            Sk = np.array([np.interp(wave, *rr[("corner", k)]) for k in range(8)], float)
            Bm = np.tensordot([k["w"] for k in cor], Sk, 1)
            dlnl = np.log(wave[1] / wave[0])
            ker = SV.kernel(P["fwhm"], dlnl)
            cols = {"teff": np.tensordot([k["dt"] for k in cor], Sk, 1),
                    "logg": np.tensordot([k["dg"] for k in cor], Sk, 1),
                    "mh": np.tensordot([k["dz"] for k in cor], Sk, 1),
                    "vt": (np.interp(wave, *rr[("vt",)]) - Sk[jc]) / DVT}
            for z in els[c]:
                if ("ab", z) in rr:
                    d = (np.interp(wave, *rr[("ab", z)]) - Sk[jc]) / DAB
                    if z in labw:                                # only the lab lines measure this abundance
                        lw = labw[z][(labw[z] > wave[0] - 1) & (labw[z] < wave[-1] + 1)]
                        win = np.zeros(len(wave), bool)
                        for x in lw:
                            win |= np.abs(wave - x) < arg.lab_win
                        d = np.where(win, d, 0.0)
                    cols["mh"] = cols["mh"] + d                 # [M/H] moves every abundance
                    if z != 26:
                        cols["X{}".format(z)] = d
            Bb = SV.conv(Bm, ker)
            fw1 = SV.conv(Bm, SV.kernel(P["fwhm"] + DFW, dlnl))
            ow, of, owt = obs[c]
            x = (ow - ow.mean()) / max(np.ptp(ow) / 2, 1e-6)
            v = G.get("vel", {}).get(c, float(base["vsys"]))
            dB = np.gradient(Bb, wave)
            for _ in range(4):                                   # velocity + linear continuum at the current model
                lm = ow / (1 + v / CL)
                m = np.interp(lm, wave, Bb)
                Am = np.vstack([m, x * m]).T
                wq = owt * mask.get(c, 1.0)
                cf = np.linalg.lstsq(Am * np.sqrt(wq)[:, None], of * np.sqrt(wq), rcond=None)[0]
                cont = cf[0] + cf[1] * x
                dv = -cont * np.interp(lm, wave, dB) * lm / CL
                res = of - cont * m
                v += float(np.clip(np.sum(wq * dv * res) / max(np.sum(wq * dv * dv), 1e-30), -1, 1))
            G.setdefault("vel", {})[c] = v
            lm = ow / (1 + v / CL)
            m = np.interp(lm, wave, Bb)
            Am = np.vstack([m, x * m]).T
            if c not in mask:                                    # fixed pixel mask from the first model
                cf = np.linalg.lstsq(Am * np.sqrt(owt)[:, None], of * np.sqrt(owt), rcond=None)[0]
                r0 = of - (cf[0] + cf[1] * x) * m
                mask[c] = ((np.abs(r0) < arg.maskres) & (m > C.DEEP_CORE)).astype(float)
            wq = owt * mask[c]
            cf = np.linalg.lstsq(Am * np.sqrt(wq)[:, None], of * np.sqrt(wq), rcond=None)[0]
            cont = cf[0] + cf[1] * x
            r = of - cont * m
            J = np.zeros((len(ow), npar))
            for j, nm in enumerate(names):
                if nm == "fwhm":
                    J[:, j] = cont * (np.interp(lm, wave, fw1) - m) / DFW
                elif nm in cols:
                    J[:, j] = cont * np.interp(lm, wave, SV.conv(cols[nm], ker))
            N = np.vstack([-cont * np.interp(lm, wave, dB) * lm / CL, m, x * m]).T     # nuisance: v, a0, a1
            NW = N * wq[:, None]
            Pn = np.linalg.pinv(N.T @ NW)
            Jp = J - N @ (Pn @ (NW.T @ J)); rp = r - N @ (Pn @ (NW.T @ r))
            A += Jp.T @ (Jp * wq[:, None]); b += Jp.T @ (wq * rp)
            chic[c] = (float(np.sum(wq * r * r)), int((wq > 0).sum()))
            chi += chic[c][0]; npx += chic[c][1]
        th = np.array([P["teff"], P["logg"], P["mh"], P["vt"], P["fwhm"]] + [P["xm"][z] for z in zfit])
        Ap = A + np.diag(1 / prior_sig ** 2)
        bp = b - (th - prior_cen) / prior_sig ** 2
        for z, (v, sg) in xhp.items():
            e = np.zeros(npar); e[2] = 1.0; e[5 + zfit.index(z)] = 1.0
            Ap = Ap + np.outer(e, e) / sg ** 2
            bp = bp + e * (v - th[2] - th[5 + zfit.index(z)]) / sg ** 2
        Ap[np.diag_indices_from(Ap)] *= 1 + 1e-3
        fr = np.array([nm not in arg.fix.split(",") for nm in names])
        dth = np.zeros(npar)
        dth[fr] = np.linalg.solve(Ap[np.ix_(fr, fr)], bp[fr])
        sc = np.max(np.abs(dth) / maxstep)
        if sc > 1:
            dth /= sc
        cov = np.zeros((npar, npar))
        cov[np.ix_(fr, fr)] = np.linalg.inv(Ap[np.ix_(fr, fr)])
        err = np.sqrt(np.diag(cov))
        err[~fr] = 1e-30
        hist.append(dict(iter=n, chi2_px=chi / max(npx, 1), npix=npx,
                         params={nm: float(v) for nm, v in zip(names, th)}, step={nm: float(d) for nm, d in zip(names, dth)}))
        print("iter {}: chi2/px {:.3f} ({} px)  Teff {:.0f} logg {:.2f} [M/H] {:+.3f} vt {:.2f} fwhm {:.2f} | step {}".format(
            n, chi / max(npx, 1), npx, P["teff"], P["logg"], P["mh"], P["vt"], P["fwhm"],
            " ".join("{}:{:+.3g}".format(nm, d) for nm, d in zip(names, dth) if abs(d) > 0.01 * maxstep[names.index(nm)])),
            flush=True)
        th = th + dth
        P = dict(teff=float(th[0]), logg=float(th[1]), mh=float(th[2]), vt=float(max(th[3], 0.3)), fwhm=float(max(th[4], 1.0)),
                 xm={**P["xm"], **{z: float(th[5 + i]) for i, z in enumerate(zfit)}})
        if np.all(np.abs(dth) < 0.05 * maxstep):
            print("converged", flush=True)
            break
    # errors: data + prior, scaled by sqrt(chi2/px) (the floors make chi2/px ~ 1-5)
    s = np.sqrt(max(chi / max(npx, 1), 1.0))
    out = dict(star=star, line_list=dict(root=C.ROOT, iter=it, atomlist=C.ATOMLIST), chunks=chunks,
               priors=dict(teff=[tlit, arg.teff_sig], logg=[glit, arg.logg_sig], xm_sig=arg.xm_sig,
                           xh={str(z): list(v) for z, v in xhp.items()}, xm=arg.xm_prior, lab_only=labz, fixed=arg.fix),
               start=dict(P0, xm={str(k): v for k, v in P0["xm"].items()}),
               params=dict(P, xm={str(k): v for k, v in P["xm"].items()}),
               errors={nm: float(e * s) for nm, e in zip(names, err)},
               corr={nm: {nm2: float(cov[i, j] / err[i] / err[j]) for j, nm2 in enumerate(names) if j < 5}
                     for i, nm in enumerate(names) if i < 5},
               fitted_elements=zfit, history=hist,
               chunk_chi2={str(c): v for c, v in chic.items()})
    fn = arg.out or C.ROOT + "stars/{}.json".format(star)
    os.makedirs(os.path.dirname(fn), exist_ok=True)
    json.dump(out, open(fn, "w"), indent=1)
    sym = "H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn".split() + [""] * 70
    sym[57], sym[59] = "Ce", "Nd"
    print("\n{} final: Teff {:.0f} +- {:.0f}  log g {:.2f} +- {:.2f}  [M/H] {:+.3f} +- {:.3f}  vmicro {:.2f} +- {:.2f}  fwhm {:.2f} +- {:.2f}".format(
        star, P["teff"], out["errors"]["teff"], P["logg"], out["errors"]["logg"], P["mh"], out["errors"]["mh"],
        P["vt"], out["errors"]["vt"], P["fwhm"], out["errors"]["fwhm"]))
    print("  [X/M] (start -> fit +- err): " + "  ".join("{} {:+.2f}->{:+.2f}+-{:.2f}".format(
        sym[z - 1], P0["xm"][z], P["xm"][z], out["errors"]["X{}".format(z)]) for z in zfit))
    print("wrote", fn)
    shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
