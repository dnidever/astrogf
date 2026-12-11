# Data and external inputs

Nothing here is in the repository. Each input is listed with where it comes from and which step uses it.

## Observed spectra (`agf_obs.py` → `obs/{sun,arcturus}.npz`)
- **Arcturus**: Hinkle, Wallace, Livingston & Ayres (1995), *Infrared Atlas of the Arcturus Spectrum, 0.9–5.3 µm*
  (KPNO FTS), the `ab*` page files. `agf_obs.py` also needs `atlasvel.py` (per-block and per-season velocity
  corrections) in the same directory. The result is shifted to the star's rest frame with V0 = 82.0 km/s.
- **Sun, disk centre**: NSO/KPNO FTS atlases, ftp/https from NSO (`ftp.nso.edu`, `pub/atlas/`):
  - `photatl` (Wallace, Hinkle & Livingston, photospheric atlas, `wn*` files): about 0.74–1.8 µm.
  - `niratl` (Livingston & Wallace 1991, near-IR atlas): about 1.1–5.4 µm.
  The two are merged, with telluric transmission and interpolated-gap masks applied.

Run `agf_obs.py` with `python -I` on these downloaded files. They are untrusted input, and `-I` keeps Python from
importing code that sits next to them.

## Synthesis inputs
- **synspec54** plus the synple-derived python package (`$AGF_SYNSPEC/bin`, `$AGF_SYNSPEC/python`).
  - Build synspec with the ExoMol partition-function fix (IPFEXO=2 default). Without it, CN and OH come out too weak.
  - The starting atomic list `gfATO.19.11` and the molecular lists are read from `$AGF_SYNSPEC/python/synspec/linelists/`.
- **Arcturus molecular list** `gfMOLarc.20.11`, with Arcturus-calibrated CN/CO/OH (`$AGF_ARCMOL`).
- **MARCS model atmospheres**, 2016 release (`$AGF_MARCS/mod_z*/`):
  - Sun: plane-parallel models at 5750 and 6000 K, log g 4.0 and 4.5.
  - Arcturus: spherical models at 4250 and 4500 K, log g 1.5 and 2.0, [M/H] −0.5, [α/M] +0.25.

## Comparison
- **APOGEE DR17 atomic list** (`synspec.20200921nlte.atoms`), converted to synspec binary as `dr17atoms.11`
  (`$AGF_DR17`). Used only by `agf_compare_dr17.py`.
