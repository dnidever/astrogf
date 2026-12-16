"""Download every external input of the calibration (the atlases, the archive FTS spectra and the lab gf tables).

Usage
-----
::

    python -m astrogf.download SOURCE [SOURCE ...] [--dest DIR] [--sleep S] [--dry]

=============  ==============================================================================================
SOURCE
=============  ==============================================================================================
``nso``        NSO/KPNO solar disk-centre atlases: niratl (all pages, 1.1-5.4 um) and photatl pages
               wn5500-wn8975 (0.74-1.8 um) from nispdata.nso.edu, about 50 MB; to ``DEST/nso_niratl``,
               ``DEST/nso_photatl``
``arcturus``   Hinkle+1995 Arcturus IR atlas: pages ab5500.-ab10900. (0.92-1.82 um) and the documentation,
               from NOIRLab's Google Drive folder, about 16 MB; to ``DEST/arcturus/atlas``
``sparc``      Kitt Peak Mayall FTS archive (SpArc) spectra of Aldebaran and eps Eri (57 tar files of
               ``*_NormRes.fits``, by SpArc id), about 15 MB; to ``DEST/sparc/fits``
``nist``       NIST ASD line tables (tab-separated, 8900-21000 A, with accuracy grades) for the 34 species of
               the lab gf priors, about 1.5 MB; to ``DEST/labgf/nist``
``apogee``     APOGEE DR17 master line list with lab gf (``linelist.20200921.nlte.txt``) and its README,
               10 MB; to ``DEST/labgf/apogee``
``all``        all of the above
=============  ==============================================================================================

- ``--dest``: where to put them (default ``./data``); each source goes into its own new directory.
- ``--sleep``: seconds between requests (default 3): the NSO server blocks fast downloads (HTTP 403).
- ``--dry``: list what would be fetched.

Files already present (non-empty) are skipped, so a stopped download can be resumed. Downloads stop at the first
HTTP error. Everything fetched is data, never code: read it with ``python -I``. Then::

    python -I -m astrogf.obs arcturus DEST/arcturus
    python -I -m astrogf.obs sun DEST/nso_niratl DEST/nso_photatl
    python -I -m astrogf.fts_reduce aldebaran "alf Tau" arcturus DEST/sparc/fits
    python -I -m astrogf.fts_reduce epseri "eps Eri" sun DEST/sparc/fits
    python -I -m astrogf.labgf DEST/labgf/nist --apogee DEST/labgf/apogee/linelist.20200921.nlte.txt
"""
import os, re, sys, time, html, tarfile, argparse, urllib.parse, urllib.request

UA = {"User-Agent": "astrogf-download"}
NSO = "https://nispdata.nso.edu/ftp/pub/atlas/"
GDRIVE_ARCTURUS_IR = "1cuCSsuTE_t0tON-lC2ZRXXsLEyrMZa73"     # NOIRLab "Arcturus atlas" folder (1m7Vstoh6uTMmPb7b5FcflDA_OqWf19M9), IR part
ARC_DOCS = ("readme.dat", "appendix.a", "appendix.b", "appendix.c", "table.doc", "abstract.doc", "change.log")
SPARC = "https://sparc.sca.iu.edu/spectra/bulkdl?ids="
# SpArc ids of the alf Tau and eps Eri spectra (found with the SpArc search page, OBJECT = "alf Tau" / "eps Eri";
# astrogf.fts_reduce picks the usable ones and lists them in obs/STAR_reduce.txt)
SPARC_IDS = [2295, 10915, 12307, 12271, 12367, 12369, 14192, 14216, 14220, 14194, 14196, 14200, 11872, 12121, 12175,
             11981, 11879, 12111, 11880, 11931,
             224, 249, 252, 1003, 1178, 1487, 3974, 2204, 2562, 3242, 3243, 3312, 3444, 4191, 10478, 10480, 10483,
             11658, 11674, 11740, 11867, 11811, 11812, 11813, 11935, 11919, 12728, 12675, 12821, 12732, 12813, 12871,
             12956, 12854, 12924, 12955, 14760]
NIST = "https://physics.nist.gov/cgi-bin/ASD/lines1.pl"
NIST_SPECIES = ["C I", "O I", "Na I", "Mg I", "Mg II", "Al I", "Si I", "P I", "S I", "K I", "Ca I", "Ca II", "Sc I",
                "Ti I", "Ti II", "V I", "V II", "Cr I", "Mn I", "Fe I", "Fe II", "Co I", "Ni I", "Cu I", "Ge I",
                "Sr II", "Y I", "Y II", "Zr I", "Zr II", "Nb I", "Cs I", "Ce II", "Nd II"]
NIST_PARAMS = dict(low_w=8900, upp_w=21000, unit=0, de=0, format=3, line_out=0, en_unit=0, output=0, page_size=15,
                   show_obs_wl=1, show_calc_wl=1, order_out=0, show_av=2, A_out=0, f_out="on", loggf_out="on",
                   enrg_out="on", J_out="on", conf_out="on", term_out="on", bibrefs=1, allowed_out=1, forbid_out=1,
                   remove_js="on", submit="Retrieve Data")
APOGEE = "https://data.sdss.org/sas/dr17/apogee/spectro/speclib/linelists/"
APOGEE_FILES = ["synspec/linelist.20200921.nlte.txt", "README.txt"]


def get(url, timeout=300):
    """Fetch a URL.

    Parameters
    ----------
    url : str
    timeout : float, optional
        Seconds.

    Returns
    -------
    bytes
    """
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


class Fetcher:
    """Polite, resumable downloader.

    Parameters
    ----------
    sleep : float
        Seconds to wait after each download.
    dry : bool
        Only print what would be fetched.
    """
    def __init__(self, sleep, dry):
        self.sleep, self.dry, self.n, self.nbytes = sleep, dry, 0, 0

    def file(self, url, fn):
        """Download `url` to `fn` unless `fn` exists and is non-empty.

        Parameters
        ----------
        url : str
        fn : str
            Output path (written via ``fn.part`` and renamed).

        Returns
        -------
        bool
            True if something was (or, dry, would be) fetched. Exits at the first HTTP error.
        """
        if os.path.exists(fn) and os.path.getsize(fn) > 0:
            return False
        if self.dry:
            print("would get", url, "->", fn)
            return True
        os.makedirs(os.path.dirname(fn) or ".", exist_ok=True)
        try:
            b = get(url)
        except Exception as e:                                 # noqa: BLE001
            sys.exit("STOP: {} ({}); rerun later to resume".format(url, e))
        with open(fn + ".part", "wb") as f:
            f.write(b)
        os.replace(fn + ".part", fn)
        self.n += 1; self.nbytes += len(b)
        time.sleep(self.sleep)
        return True


def index(url):
    """File names of an Apache-style directory listing.

    Parameters
    ----------
    url : str

    Returns
    -------
    list of str
    """
    t = get(url).decode("latin-1")
    return [h for h in re.findall(r'href="([^"?/][^"/]*)"', t)]


def nso(F, dest):
    """NSO solar atlases (niratl, photatl pages from 5500 cm-1) into ``DEST/nso_*``.

    Parameters
    ----------
    F : Fetcher
    dest : str
    """
    for d in ("niratl", "photatl"):
        out = os.path.join(dest, "nso_" + d)
        names = index(NSO + d + "/")
        keep = [n for n in names if n == "README" or (d == "niratl" and n.startswith("ph")) or
                (d == "photatl" and re.fullmatch(r"wn\d+", n) and int(n[2:]) >= 5500)]
        print("nso", d, len(keep), "files")
        for n in keep:
            F.file(NSO + d + "/" + n, os.path.join(out, n))


def gdrive_folder(fid):
    """Files of a public Google Drive folder.

    Parameters
    ----------
    fid : str
        Folder id.

    Returns
    -------
    list of tuple
        ``(file_id, name)``.
    """
    t = get("https://drive.google.com/embeddedfolderview?id=" + fid).decode("utf-8")
    return [(m.group(1), html.unescape(m.group(2))) for m in
            re.finditer(r'href="https://drive\.google\.com/file/d/([^/"?]+)[^"]*".*?flip-entry-title">([^<]+)<', t, re.S)]


def arcturus(F, dest):
    """Hinkle+1995 Arcturus IR atlas pages (ab5500.-ab10900.) and documentation into ``DEST/arcturus/atlas``.

    Parameters
    ----------
    F : Fetcher
    dest : str
    """
    out = os.path.join(dest, "arcturus", "atlas")
    keep = []
    for i, n in gdrive_folder(GDRIVE_ARCTURUS_IR):
        if n in ARC_DOCS or (re.fullmatch(r"ab\d+\.", n) and 5500 <= int(n[2:-1]) <= 10900):
            keep.append((i, n))
    print("arcturus", len(keep), "files")
    for i, n in keep:
        if "/" in n or n.startswith("."):
            continue
        F.file("https://drive.google.com/uc?export=download&id=" + i, os.path.join(out, n))


def sparc(F, dest):
    """SpArc archive spectra (``SPARC_IDS``) as tar files, extracted into ``DEST/sparc/fits``.

    Parameters
    ----------
    F : Fetcher
    dest : str
    """
    tard, out = os.path.join(dest, "sparc", "tar"), os.path.join(dest, "sparc", "fits")
    print("sparc", len(SPARC_IDS), "spectra")
    for i in SPARC_IDS:
        fn = os.path.join(tard, "dl_{}.tar".format(i))
        F.file(SPARC + str(i), fn)
        if F.dry:
            continue
        with tarfile.open(fn) as tf:
            for m in tf.getmembers():
                if not m.isfile() or m.name.startswith("/") or ".." in m.name or "/" in m.name:
                    sys.exit("unexpected member {} in {}".format(m.name, fn))
            os.makedirs(out, exist_ok=True)
            for m in tf.getmembers():
                if not os.path.exists(os.path.join(out, m.name)):
                    tf.extract(m, out)


def nist(F, dest):
    """NIST ASD line tables of ``NIST_SPECIES`` into ``DEST/labgf/nist``.

    Parameters
    ----------
    F : Fetcher
    dest : str
    """
    out = os.path.join(dest, "labgf", "nist")
    print("nist", len(NIST_SPECIES), "species")
    for sp in NIST_SPECIES:
        q = urllib.parse.urlencode(dict(NIST_PARAMS, spectra=sp))
        F.file(NIST + "?" + q, os.path.join(out, sp.replace(" ", "_") + ".tsv"))


def apogee(F, dest):
    """APOGEE DR17 master line list and README into ``DEST/labgf/apogee``.

    Parameters
    ----------
    F : Fetcher
    dest : str
    """
    out = os.path.join(dest, "labgf", "apogee")
    for f in APOGEE_FILES:
        F.file(APOGEE + f, os.path.join(out, os.path.basename(f)))


SOURCES = dict(nso=nso, arcturus=arcturus, sparc=sparc, nist=nist, apogee=apogee)


def main():
    """Command-line entry point (``python -m astrogf.download``); see the module docstring."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("sources", nargs="+", choices=list(SOURCES) + ["all"])
    ap.add_argument("--dest", default="data")
    ap.add_argument("--sleep", type=float, default=3.0)
    ap.add_argument("--dry", action="store_true")
    arg = ap.parse_args()
    F = Fetcher(arg.sleep, arg.dry)
    for s in (list(SOURCES) if "all" in arg.sources else arg.sources):
        SOURCES[s](F, arg.dest)
    print("fetched {} files, {:.1f} MB".format(F.n, F.nbytes / 1e6))


if __name__ == "__main__":
    main()
