# Data and external inputs

Nothing here is in the repository. Each input is listed with where it comes from and which step uses it.
`python -m astrogf.download all --dest data` fetches all the downloadable inputs (atlases, SpArc spectra, NIST and
APOGEE lab gf tables; about 100 MB, slowly: the NSO server blocks fast downloads), each into its own directory, and
its help (`-h`) lists the commands that turn them into `obs/` and the lab gf priors. Synspec, MARCS and the line lists are not
included.

## Observed spectra (`astrogf.obs` → `obs/{sun,arcturus}.npz`)
- **Arcturus**: Hinkle, Wallace, Livingston & Ayres (1995), *Infrared Atlas of the Arcturus Spectrum, 0.9–5.3 µm*
  (KPNO FTS), the `ab*` page files. `astrogf.obs` applies `astrogf.atlasvel` (per-block and per-season velocity
  corrections, derived from the atlas against the models). The result is shifted to the star's rest frame with V0 = 82.0 km/s.
- **Sun, disk centre**: NSO/KPNO FTS atlases, ftp/https from NSO (`ftp.nso.edu`, `pub/atlas/`):
  - `photatl` (Wallace, Hinkle & Livingston, photospheric atlas, `wn*` files): about 0.74–1.8 µm.
  - `niratl` (Livingston & Wallace 1991, near-IR atlas): about 1.1–5.4 µm.
  The two are merged, with telluric transmission and interpolated-gap masks applied.

- **Aldebaran, ε Eri**: Kitt Peak Mayall FTS archive (SpArc, https://sparc.sca.iu.edu), the `*_NormRes.fits`
  files (forward and reverse scans, vacuum wavenumber, unapodized, no telluric correction). `astrogf.fts_reduce`
  co-adds them into `obs/aldebaran.npz` and `obs/epseri.npz`, with `obs/STAR_reduce.txt` listing every spectrum
  used (date, airmass, S/N, velocity). Coverage is mostly 14300–18170 Å (Aldebaran also one spectrum at
  10125–11390 Å).

Run `astrogf.obs` and `astrogf.fts_reduce` with `python -I` on these downloaded files. They are untrusted input, and `-I` keeps Python from
importing code that sits next to them.

## Synthesis inputs
- **synspec54** plus the synple-derived python package (`$AGF_SYNSPEC/bin`, `$AGF_SYNSPEC/python`).
  - Build synspec with the ExoMol partition-function fix (IPFEXO=2 default). Without it, CN and OH come out too weak.
  - The starting atomic list `gfATO.19.11` and the molecular lists are read from `$AGF_SYNSPEC/python/synspec/linelists/`.
- **Arcturus molecular list** `gfMOLarc.20.11`, with Arcturus-calibrated CN/CO/OH (`$AGF_ARCMOL`).
- **MARCS model atmospheres**, 2016 release (`$AGF_MARCS/mod_z*/`):
  - Sun: plane-parallel models at 5750 and 6000 K, log g 4.0 and 4.5.
  - Arcturus: spherical models at 4250 and 4500 K, log g 1.5 and 2.0, [M/H] −0.5, [α/M] +0.25.
  - Aldebaran: spherical models at 3900 and 4000 K, log g 1.0 and 1.5, [M/H] −0.25 (Heiter+2015 3927 K, 1.11;
    abundances scaled to [Fe/H] −0.37, CNO from Tsuji 2008).
  - ε Eri: plane-parallel models at 5000 and 5250 K, log g 4.5 and 5.0, [M/H] 0 (Heiter+2015 5076 K, 4.61;
    [Fe/H] −0.09).

## Comparison
- **APOGEE DR17 atomic list** (`synspec.20200921nlte.atoms`), converted to synspec binary as `dr17atoms.11`
  (`$AGF_DR17`). Used only by `astrogf.compare_dr17`.
