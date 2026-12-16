"""Plot a solve dump: atlas, current model and linearized prediction after the step, for every star.

Usage
-----
::

    python -m astrogf.plot DUMPFILE [OUT.png]

``DUMPFILE`` is ``diag/iterNN_dump_cCCCC.npz`` from ``astrogf.solve --dump``. Parameter positions are marked (gf
blue, damping red; dotted = frozen). Default output: the dump name with ``.png``.
"""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    """Command-line entry point (``python -m astrogf.plot``); see the module docstring."""
    z = np.load(sys.argv[1])
    stars = [k[:-2] for k in z.files if k.endswith("_w")]
    fig, ax = plt.subplots(2 * len(stars), 1, figsize=(16, 4.2 * len(stars)), sharex=True,
                           gridspec_kw=dict(height_ratios=[3, 1] * len(stars)))
    for k, s in enumerate(stars):
        a, r = ax[2*k], ax[2*k+1]
        w, f, m, p = z[s + "_w"], z[s + "_f"], z[s + "_m"], z[s + "_p"]
        a.plot(w, f, "k.", ms=1.5, label="atlas")
        a.plot(w, m, "C0-", lw=0.8, label="model (current)")
        a.plot(w, p, "C3-", lw=0.8, label="predicted after step")
        r.plot(w, f - m, "C0.", ms=1); r.plot(w, f - p, "C3.", ms=1); r.axhline(0, color="k", lw=0.5)
        a.set_ylabel(s); r.set_ylabel("resid"); r.set_ylim(-0.08, 0.08)
        a.set_title("{}: rms {:.4f} -> {:.4f}".format(s, np.std(f - m), np.std(f - p)), fontsize=9)
        for c, t, kp, st, cd in zip(z["cen"], z["typ"], z["keep"], z["step"], z["code"]):
            a.axvline(c, color="C0" if t == 0 else "C3", lw=0.6, ls="-" if kp else ":", alpha=0.6)
            if kp and k == 0:
                a.text(c, 1.02 + 0.04*t, "{:.2f}\n{:+.2f}".format(cd, st), fontsize=6, ha="center",
                       color="C0" if t == 0 else "C3")
    ax[0].legend(fontsize=8, loc="lower left")
    ax[-1].set_xlabel("air wavelength (A)")
    plt.tight_layout()
    plt.savefig(sys.argv[2] if len(sys.argv) > 2 else sys.argv[1].replace(".npz", ".png"), dpi=110)


if __name__ == "__main__":
    main()
