"""Laboratory gf priors: match NIST ASD (and APOGEE DR17 lab) lines to the candidate families.

Writes ``setup/prior_override.txt``, read by :mod:`astrogf.setup`.

Usage
-----
::

    python -I -m astrogf.labgf NIST_DIR [--apogee LINELIST.txt] [--out FILE] [--sigfac 1.0] [--bndfac 2.0]
                               [--maxgrade D] [--dw 0.04] [--de 1.5]
                               [--free diag/iterNN_params.txt [--nsig 3] [--keep-grade A]]

Notes
-----
``NIST_DIR`` holds one tab-delimited NIST ASD lines query per spectrum (``Fe_I.tsv``, ...: air wavelengths in
Angstrom, log_gf, Acc, Ei, Ek, tp_ref). Each NIST line with a log gf and an accuracy grade at least ``MAXGRADE``
is matched to a family when every member of the family matches a NIST line (same species, within ``DW``
Angstrom, lower level within ``DE`` cm-1; HFS components share a NIST line; upper levels must agree too, where
known). Lab gf of the APOGEE DR17 master list (Ruffoni, Pickering, Lawler, Wood, ...) supersede NIST. The
family's lab offset is log(sum of the matched lab gf) - log(sum of the members' gf). Written per family::

    wave(A) code sigma lo hi centre   # species grade ref dloggf

sigma = ``SIGFAC`` x the grade's uncertainty in dex (at least 0.02); bounds centre +- ``BNDFAC`` x the grade's
uncertainty (at least 0.05): the fit can move a lab gf only within its quoted error. ``--free``: a fit without
lab priors; lab gf it rejects at > ``--nsig`` sigma (NIST grades at least ``--keep-grade`` exempt) are dropped and listed in
``*_review.txt``. Run with ``-I`` (it reads downloaded files).
"""
import os, sys, glob, argparse
import numpy as np
from . import config as C
from . import lines as L

# NIST ASD accuracy grades for line strengths: fractional uncertainty
GRADE = {"AAA": 0.003, "AA": 0.01, "A+": 0.02, "A": 0.03, "B+": 0.07, "B": 0.10, "C+": 0.18, "C": 0.25,
         "D+": 0.40, "D": 0.50, "E": 1.0}
ORDER = list(GRADE)
SYM = ["H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne", "Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar", "K", "Ca",
       "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn", "Ga", "Ge", "As", "Se", "Br", "Kr", "Rb", "Sr", "Y",
       "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn", "Sb", "Te", "I", "Xe", "Cs", "Ba", "La", "Ce",
       "Pr", "Nd"]
ROMAN = {"I": 0, "II": 1, "III": 2}


def fnum(x):
    """Parse a NIST table number (quotes, brackets and flags stripped).

    Parameters
    ----------
    x : str

    Returns
    -------
    float
        NaN if not a number.
    """
    x = x.strip().strip('"').strip("[]()+?*")
    try:
        return float(x)
    except ValueError:
        return np.nan


def read_nist(fn):
    """Read one NIST ASD lines table (``EL_ION.tsv``).

    Parameters
    ----------
    fn : str

    Returns
    -------
    list of dict
        Electric-dipole lines with a log gf and an accuracy grade: ``code``, ``w`` (air, Angstrom), ``lgf``,
        ``grade``, ``err`` (dex), ``el``, ``eu`` (cm-1), ``ref``, ``sp``.
    """
    el, ion = os.path.basename(fn)[:-4].split("_")
    code = SYM.index(el) + 1 + ROMAN[ion] / 100.0
    lines = open(fn, errors="replace").read().splitlines()
    if not lines or not lines[0].startswith("obs_wl"):
        return []
    hdr = lines[0].split("\t")
    col = {h: i for i, h in enumerate(hdr)}
    out = []
    for l in lines[1:]:
        q = l.split("\t")
        if len(q) < len(hdr) - 1:
            continue
        g = q[col["Acc"]].strip().strip('"')
        lgf = fnum(q[col["log_gf"]])
        if g not in GRADE or not np.isfinite(lgf):
            continue
        if "Type" in col and q[col["Type"]].strip().strip('"') not in ("", "E1"):   # forbidden (M1, E2, ...)
            continue
        w = fnum(q[col["obs_wl_air(A)"]])
        if not np.isfinite(w):
            w = fnum(q[col["ritz_wl_air(A)"]])
        ei, ek = fnum(q[col["Ei(cm-1)"]]), fnum(q[col["Ek(cm-1)"]])
        if not (np.isfinite(w) and np.isfinite(ei)):
            continue
        out.append(dict(code=code, w=w, lgf=lgf, grade=g, err=np.log10(1 + GRADE[g]), el=min(ei, ek) if np.isfinite(ek) else ei,
                        eu=max(ei, ek) if np.isfinite(ek) else np.nan,
                        ref=q[col["tp_ref"]].strip().strip('"') if "tp_ref" in col else "", sp=el + "_" + ion))
    return out


def read_apogee(fn):
    """Read the lab gf of the APOGEE DR17 master line list.

    Lines with an improved lab log gf (``newgf``, cols 19-25), its error (``enewgf``, 27-30) and source
    (``snewgf``, 32-34). Wavelengths in nm, air. Hyperfine components (fraction in cols 137-142) carry the line's
    total lab gf: components of one line (same species, lab gf and lower level, within 1 Angstrom) share a group id
    ``grp``, so the line's gf is counted once. Its NIST (NIS) values are used only for lines missing from the NIST
    tables.

    Parameters
    ----------
    fn : str
        ``linelist.YYYYMMDD*.txt``.

    Returns
    -------
    list of dict
        As :func:`read_nist`, with grade ``"L"``, plus ``grp`` and ``hfs``.
    """
    out = []
    for l in open(fn, errors="replace"):
        if len(l) < 142:
            continue
        ng, e, src = fnum(l[18:25]), fnum(l[26:30]), l[31:34].strip()
        if not (np.isfinite(ng) and np.isfinite(e)) or src == "":
            continue
        code = fnum(l[46:54]); z = int(code); ion = int(round((code - z) * 100))
        if z > len(SYM) or ion > 2:
            continue
        e1, e2 = abs(fnum(l[54:66])), abs(fnum(l[82:94]))
        x = dict(code=round(code, 2), w=fnum(l[0:9]) * 10, lgf=ng, err=max(e, 0.01), grade="L", el=min(e1, e2), eu=max(e1, e2),
                 ref="APOGEE:" + src, sp=SYM[z - 1] + "_" + ["I", "II", "III"][ion])
        p = out[-1] if out else None
        hfs = abs(fnum(l[136:142]) or 0) > 0
        if hfs and p and p["hfs"] and p["code"] == x["code"] and p["lgf"] == ng and abs(p["el"] - x["el"]) < 2 \
                and abs(p["w"] - x["w"]) < 1.0:
            x["grp"] = p["grp"]
        else:
            x["grp"] = "apg{}".format(len(out))
        x["hfs"] = hfs
        out.append(x)
    return out


def main():
    """Command-line entry point (``python -I -m astrogf.labgf``); see the module docstring."""
    ap = argparse.ArgumentParser()
    ap.add_argument("nist_dir")
    ap.add_argument("--out", default=None)
    ap.add_argument("--sigfac", type=float, default=1.0)
    ap.add_argument("--bndfac", type=float, default=2.0)
    ap.add_argument("--maxgrade", default="D")
    ap.add_argument("--dw", type=float, default=0.04)
    ap.add_argument("--de", type=float, default=1.5)
    ap.add_argument("--apogee", default=None, help="APOGEE master line list: its non-NIST lab gf replace NIST's")
    ap.add_argument("--free", default=None, help="params table (diag/iterNN_params.txt) of a fit without lab priors: "
                    "lab gf it rejects by more than --nsig x the lab error are dropped (listed in OUT_review.txt)")
    ap.add_argument("--nsig", type=float, default=3.0)
    ap.add_argument("--keep-grade", default="A", help="NIST grades at least this good are never dropped")
    arg = ap.parse_args()
    nist = [x for f in sorted(glob.glob(arg.nist_dir.rstrip("/") + "/*.tsv")) for x in read_nist(f)
            if ORDER.index(x["grade"]) <= ORDER.index(arg.maxgrade)]
    print(len(nist), "NIST lines with log gf and grade <=", arg.maxgrade)
    if arg.apogee:
        apg = read_apogee(arg.apogee)
        same = lambda x, y: (y["code"] == x["code"] and abs(y["w"] - x["w"]) < arg.dw and abs(y["el"] - x["el"]) < 2
                             and not abs(y["eu"] - x["eu"]) >= arg.de)
        own = [x for x in apg if not x["ref"].endswith("NIS")]
        nis = [x for x in apg if x["ref"].endswith("NIS") and not any(same(x, y) for y in nist)]
        drop = {i for x in own for i, y in enumerate(nist) if same(x, y)}   # a dedicated measurement supersedes NIST
        nist = [y for i, y in enumerate(nist) if i not in drop] + own + nis
        print(len(own), "APOGEE non-NIST lab gf;", len(drop), "NIST entries superseded;", len(nis),
              "APOGEE copies of NIST values missing from the NIST tables")
    a = L.read(C.ATOMLIST)
    fam = C.load_families()
    flat, off, codes = fam["flat"], fam["off"], np.round(fam["code"], 2)
    v = a["v"]
    # member-level matching: every member of a family must match a NIST line (same species, within DW A, lower level
    # within DE cm-1). HFS / isotope components share one NIST line; families that bundle several transitions match
    # several. The family's lab offset compares the summed gf of the distinct matched NIST lines with the summed gf
    # of all members; the grade is the worst of the matched lines.
    bysp = {}
    for i, x in enumerate(nist):
        bysp.setdefault(round(x["code"], 2), []).append(i)
    for i, x in enumerate(nist):
        x.setdefault("grp", "n{}".format(i))
    nw = np.array([x["w"] for x in nist]); ne = np.array([x["el"] for x in nist]); nu = np.array([x["eu"] for x in nist])
    out = {}
    nmatch = 0; npart = 0
    for f in range(len(codes)):
        idx = bysp.get(round(float(codes[f]), 2))
        if not idx:
            continue
        idx = np.array(idx)
        m = flat[off[f]:off[f + 1]]
        hit = []
        for j in m:
            el, eu = min(abs(v[j, 3]), abs(v[j, 5])), max(abs(v[j, 3]), abs(v[j, 5]))
            ok = idx[(np.abs(nw[idx] - v[j, 0] * 10) < arg.dw) & (np.abs(ne[idx] - el) < arg.de) &
                     ~(np.abs(nu[idx] - eu) >= arg.de)]          # upper level too (when known): one transition each
            if len(ok):                                 # nearest; entries at the same wavelength (unresolved J) by gf
                lg = np.array([nist[i]["lgf"] for i in ok])
                ok = ok[np.lexsort((np.abs(lg - v[j, 2]), np.round(np.abs(nw[ok] - v[j, 0] * 10), 3)))]
            hit.append(ok[0] if len(ok) else -1)
        hit = np.array(hit)
        if np.all(hit < 0):
            continue
        if np.any(hit < 0):
            npart += 1
            continue
        u = list({nist[i]["grp"]: i for i in np.unique(hit)}.values())   # one entry per line (HFS components: once)
        nmatch += len(u)
        k = max(u, key=lambda i: nist[i]["err"])
        g = nist[k]["grade"]
        d = np.log10(np.sum([10 ** nist[i]["lgf"] for i in u])) - np.log10(np.sum(10 ** v[m, 2]))
        x = dict(nist[u[0]]); x.update(grade=g, ref=",".join(sorted(set(nist[i]["ref"] for i in u if nist[i]["ref"]))))
        out[f] = dict(x, d=d, e=nist[k]["err"], wc=0.5 * (fam["lo"][f] + fam["hi"][f]), n=len(u), nm=len(m))
    print(npart, "families only partly matched (skipped)")
    print(nmatch, "NIST lines matched,", len(out), "families with a lab gf")
    fn = arg.out or C.SETUPDIR + "prior_override.txt"
    if arg.free:
        # the free fit's gf offset (relative to the starting list, like d) and its data-only sigma, by family centre
        fr = {}
        for l in open(arg.free):
            q = l.split()
            if l.startswith("#") or len(q) < 9 or q[4] != "gf" or q[8] != "1":
                continue
            fr.setdefault(round(float(q[3]), 2), []).append((float(q[2]), float(q[5]), float(q[7])))
        rev = []
        for f in list(out):
            o = out[f]
            cand = [x for x in fr.get(round(float(codes[f]), 2), []) if abs(x[0] - o["wc"]) < 0.01]
            if not cand or o["grade"] in ORDER[:ORDER.index(arg.keep_grade) + 1]:
                continue
            _, val, sd = min(cand, key=lambda x: abs(x[0] - o["wc"]))
            dev = val - o["d"]
            if abs(dev) > arg.nsig * o["e"] and sd < o["e"]:         # the data pin the gf, away from the lab value
                rev.append((o, codes[f], val, sd, dev))
                del out[f]
        rn = os.path.splitext(fn)[0] + "_review.txt"
        with open(rn, "w") as fo:
            fo.write("# lab gf rejected by the free fit ({}) at > {} x the lab error (grades better than {} kept)\n"
                     "# wave(A) species grade ref  lab-list  free-list  free-lab  lab_err  free_sigma(data)\n".format(
                         arg.free, arg.nsig, arg.keep_grade))
            for o, cd, val, sd, dev in sorted(rev, key=lambda r: r[0]["wc"]):
                fo.write("{:10.3f} {:6s} {:3s} {:24s} {:+7.3f} {:+7.3f} {:+7.3f} {:6.3f} {:6.3f}\n".format(
                    o["wc"], o["sp"], o["grade"], o["ref"] or "-", o["d"], val, dev, o["e"], sd))
        print(len(rev), "lab gf rejected by the free fit at >", arg.nsig, "sigma: dropped, listed in", rn)
    with open(fn, "w") as fo:
        fo.write("# wave(A) code sigma lo hi centre   # species grade ref dloggf nNIST/nmembers  (astrogf.labgf, NIST ASD + APOGEE lab (grade L); sigfac {} bndfac {})\n"
                 .format(arg.sigfac, arg.bndfac))
        for f in sorted(out, key=lambda f: out[f]["wc"]):
            o = out[f]
            s = max(arg.sigfac * o["e"], 0.02)
            b = max(arg.bndfac * o["e"], 0.05)
            fo.write("{:10.3f} {:5.2f} {:6.3f} {:+7.3f} {:+7.3f} {:+7.3f}   # {} {} {} {:+.3f} {}/{}\n".format(
                o["wc"], codes[f], s, o["d"] - b, o["d"] + b, o["d"], o["sp"], o["grade"], o["ref"] or "-", o["d"], o["n"], o["nm"]))
    print("wrote", fn)
    # summary per species: count, median and spread of the lab - list offset
    sp = sorted(set(o["sp"] for o in out.values()), key=lambda s: (SYM.index(s.split("_")[0]), s))
    print("species   n   median(lab-list)  max|lab-list|  grades")
    for s in sp:
        d = np.array([o["d"] for o in out.values() if o["sp"] == s])
        g = [o["grade"] for o in out.values() if o["sp"] == s]
        print("{:7s} {:4d}   {:+7.3f}        {:6.3f}       {}".format(
            s, len(d), np.median(d), np.max(np.abs(d)), " ".join("{}:{}".format(k, g.count(k)) for k in ORDER + ["L"] if k in g)))


if __name__ == "__main__":
    main()
