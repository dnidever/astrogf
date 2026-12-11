"""Prepare observed spectra as compact npz files (run locally, where the atlases are; then copy obs/ to Tempest).

usage: python -I agf_obs.py arcturus ARCTURUS_DIR      (dir with atlas/ab*. and atlasvel.py)
       python -I agf_obs.py sun NSO_DIR [NSO_DIR ...]   (dirs with NSO ph*/wn* files)

Output obs/{star}.npz: wave (A, in the synthesis frame: air, star at rest up to a small residual velocity),
flux (roughly normalized; the solver fits a linear continuum per chunk), ok (usable pixel), tell (telluric T).

Frames:
- Arcturus (Hinkle+1995, vacuum wavenumbers): same convention as the earlier calibration: per-block / per-season
  corrections from atlasvel.py, then model_air * (1 + V0/c) = atlas, V0 = 82.0 km/s -> wave = atlas / (1 + V0/c).
- Sun (NSO disk-centre atlases, vacuum wavenumbers): vacuum -> air with the IAU (Morton 2000) formula; the solar
  residual velocity (grav. redshift - convective blueshift) is left to the fitted velocity (prior STARS vsys).
"""
import sys, os, glob
import numpy as np

CL = 299792.458
V0_ARC = 82.0
TMIN = {"arcturus": 0.95, "sun": 0.97}
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "obs")


def vac2air(w):
    s2 = (1e4 / w) ** 2
    n = 1 + 0.0000834254 + 0.02406147 / (130 - s2) + 0.00015998 / (38.9 - s2)
    return w / n


def arcturus(d):
    ns = {}
    exec(open(os.path.join(d, "atlasvel.py")).read(), ns)
    sigfac = ns["sigfac"]
    W, F, OK, T = [], [], [], []
    for f in sorted(glob.glob(os.path.join(d, "atlas", "ab*."))):
        s0 = float(f.split("ab")[-1][:-1])
        if s0 < 5500 or s0 > 10900:
            continue
        a = np.loadtxt(f)
        for ses, (io, it, ir) in dict(summer=(1, 2, 3), winter=(4, 5, 6)).items():
            sig = a[:, 0] * sigfac(s0, ses)
            ok = (a[:, it] > TMIN["arcturus"]) & (a[:, ir] > 0.02) & (a[:, ir] < 1.3)
            W.append(1e8 / sig / (1 + V0_ARC / CL)); F.append(a[:, ir]); OK.append(ok); T.append(a[:, it])
    return [np.concatenate(x) for x in (W, F, OK, T)]


def _read_nso(f):
    rows = [l.split() for l in open(f)]
    hdr = None
    if len(rows[0]) == 3:
        hdr, rows = np.array(rows[0], float), rows[1:]
    a = np.array([r[:4] for r in rows if len(r) >= 4], float)
    return hdr, a


def sun(dirs):
    W, F, OK, T = [], [], [], []
    for d in dirs:
        for f in sorted(glob.glob(os.path.join(d, "ph*")) + glob.glob(os.path.join(d, "wn*"))):
            name = os.path.basename(f)
            s0 = float(name[2:])
            hdr, a = _read_nso(f)
            sig, sol, atm = a[:, 0], a[:, 1], a[:, 2]
            main = (sig >= s0) & (sig < s0 + 25.0)            # drop the 2 cm-1 overlaps
            if hdr is not None:
                csol, catm = hdr[0], hdr[1]
            else:
                csol, catm = np.percentile(sol[sol > 0], 95), np.percentile(atm[atm > 0], 95)
            fl, tt = sol / csol, atm / catm
            ok = main & (sol > 0) & (tt > TMIN["sun"]) & (fl > 0.02) & (fl < 1.3)
            # photatl: where the solar component was undetermined it is a linear interpolation -> mask runs of
            # >= 8 points with ~zero second difference
            d2 = np.abs(np.diff(sol, 2)) < 1e-6 * max(np.median(np.abs(sol)), 1e-30)
            lin = np.zeros(len(sol), bool)
            run = 0
            for i, v in enumerate(d2):
                run = run + 1 if v else 0
                if run >= 8:
                    lin[i - run + 1:i + 3] = True
            ok &= ~lin
            wv = vac2air(1e8 / sig)
            W.append(wv[main]); F.append(fl[main]); OK.append(ok[main]); T.append(tt[main])
    return [np.concatenate(x) for x in (W, F, OK, T)]


if __name__ == "__main__":
    star = sys.argv[1]
    w, f, ok, t = arcturus(sys.argv[2]) if star == "arcturus" else sun(sys.argv[2:])
    o = np.argsort(w, kind="stable")
    w, f, ok, t = w[o], f[o], ok[o], t[o]
    os.makedirs(OUT, exist_ok=True)
    np.savez_compressed(os.path.join(OUT, star + ".npz"), wave=w, flux=f.astype(np.float32), ok=ok,
                        tell=t.astype(np.float32))
    print(star, len(w), "points", "{:.1f}-{:.1f} A".format(w[0], w[-1]), "usable {:.1%}".format(ok.mean()))
