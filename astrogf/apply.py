"""Write the calibrated full atomic list from the final state(s).

Usage
-----
::

    python -m astrogf.apply ITER OUTNAME.11 [--average N] [--dmp-species]

- ``--average N``: parameter values are the mean over states ITER-N+1 .. ITER (APOGEE averaged oscillating
  blends the same way); converged parameters are unaffected.
- ``--dmp-species``: lines in ``WMIN``-``WMAX`` without a damping parameter of their own get their species'
  median fitted damping offset (from well-constrained parameters: data-only sigma < 0.1 dex, at least 10 of
  them). The gamma6 scale error is systematic per species, and medium lines in cool giants feel it.

Outputs
-------
``OUTNAME.11`` + ``.00``; ``OUTNAME_changes.txt`` (per family; rescued = started from :mod:`astrogf.rescue`);
``OUTNAME_species.txt`` (damping offsets, with ``--dmp-species``); ``OUTNAME_rescued.npy`` (indices of lines in
rescued families).
"""
import os, sys, argparse
import numpy as np
from . import config as C
from . import lines as L



def main():
    """Command-line entry point (``python -m astrogf.apply``); see the module docstring."""
    ap = argparse.ArgumentParser()
    ap.add_argument("iter", type=int)
    ap.add_argument("out")
    ap.add_argument("--average", type=int, default=1)
    ap.add_argument("--dmp-species", action="store_true")
    arg = ap.parse_args()
    sts = [dict(np.load(C.STATEDIR + "iter{:02d}.npz".format(i))) for i in range(arg.iter - arg.average + 1, arg.iter + 1)]
    st = sts[-1]
    val = np.mean([s["p_val"] for s in sts], axis=0)
    fam = dict(np.load(C.SETUPDIR + "families.npz"))
    a = L.read(C.ATOMLIST)
    members = [fam["flat"][fam["off"][k]:fam["off"][k+1]] for k in range(len(fam["lo"]))]
    nf = len(members)
    dgf, ddm = np.zeros(nf), np.zeros(nf)
    for f, t, v in zip(st["p_fam"], st["p_type"], val):
        (dgf if t == 0 else ddm)[f] += v
    b = L.apply_offsets(a, members, dgf, ddm)
    spec_off = {}
    if arg.dmp_species:
        # data-only sigma of damping parameters from the last solve's diagnostics
        p = np.genfromtxt(C.ROOT + "diag/iter{:02d}_params.txt".format(arg.iter - 1), dtype=None, encoding=None,
                          names=["pid", "fam", "cen", "code", "typ", "val", "step", "sig", "act"])
        sig = dict(zip(p["pid"], p["sig"]))
        dm = np.where((st["p_type"] == 1) & st["p_active"])[0]
        good = [q for q in dm if sig.get(q, 9) < 0.1]
        codes = np.round(fam["code"][st["p_fam"][good]], 2)
        has_dmp = set(st["p_fam"][dm].tolist())
        fitted_lines = np.zeros(len(a), bool)
        for f in has_dmp:
            fitted_lines[members[f]] = True
        w = a["v"][:, 0] * 10
        rng = (w > C.WMIN - 50) & (w < C.WMAX + 50) & (b["v"][:, L.GW] != 0.0) & ~fitted_lines
        acode = np.round(a["v"][:, 1], 2)
        for cd in np.unique(codes):
            v = val[np.array(good)[codes == cd]]
            if len(v) < 10:
                continue
            off = float(np.median(v))
            spec_off[cd] = (off, len(v), 1.4826 * float(np.median(np.abs(v - off))))
            m = rng & (acode == cd)
            b["v"][m, L.GW] += off
        with open(arg.out[:-3] + "_species.txt", "w") as fh:
            fh.write("# code median_dlog_gamma6 n_wellconstrained robust_sd (applied to lines without own damping param)\n")
            for cd, (o, n, s) in sorted(spec_off.items()):
                fh.write("{:.2f} {:+.3f} {} {:.3f}\n".format(cd, o, n, s))
                print("species {:.2f}: damping offset {:+.3f} (n={}, sd {:.3f})".format(cd, o, n, s))
    L.write(arg.out, b)
    with open(arg.out[:-3] + "_changes.txt", "w") as fh:
        rf = C.SETUPDIR + "rescued.npz"
        resc = set(np.load(rf)["fam"].tolist()) if os.path.exists(rf) else set()
        fh.write("# family centre(A) code dloggf dlog_gamma6 nlines rescued\n")
        for k in np.where((dgf != 0) | (ddm != 0))[0]:
            fh.write("{} {:.3f} {:.2f} {:+.3f} {:+.3f} {} {}\n".format(k, 0.5*(fam["lo"][k]+fam["hi"][k]), fam["code"][k],
                                                                      dgf[k], ddm[k], len(members[k]), int(k in resc)))
    if resc:
        np.save(arg.out[:-3] + "_rescued.npy", np.concatenate([members[k] for k in sorted(resc)]))   # line indices
    print("wrote", arg.out, "families changed:", int(((dgf != 0) | (ddm != 0)).sum()))


if __name__ == "__main__":
    main()
