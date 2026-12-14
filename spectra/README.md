# Prepared spectra

The four spectra the calibration fits, as gzipped FITS tables, written by `python -m astrogf.export` from the
`obs/` files (`astrogf.obs`, `astrogf.fts_reduce`). Read them with astropy:

```python
from astropy.io import fits
d = fits.getdata("astrogf_arcturus.fits.gz", "SPECTRUM")
good = d["MASK"] == 1
wave, flux = d["WAVE"][good], d["FLUX"][good]
```

| file | star | data | range (Å) | pixels | size |
|---|---|---|---|---|---|
| `astrogf_sun.fits.gz` | Sun, disk centre | NSO/KPNO FTS atlases (niratl + photatl) | 7631–18177 | 942572 | 12 MB |
| `astrogf_arcturus.fits.gz` | Arcturus | Hinkle et al. (1995) IR atlas, KPNO FTS | 9127–18188 | 344778 | 4.5 MB |
| `astrogf_aldebaran.fits.gz` | Aldebaran | Kitt Peak Mayall FTS archive (SpArc), co-add | 9000–18170 (mostly 14300–18170) | 281019 | 2.8 MB |
| `astrogf_epseri.fits.gz` | ε Eri | Kitt Peak Mayall FTS archive (SpArc), co-add | 9000–18170 (mostly 14960–17000) | 281019 | 2.7 MB |

HDU 0 holds the provenance header (source, references, wavelength frame, `CREATOR` = the astrogf version that
wrote it); HDU 1, `SPECTRUM`, the table:

| column | unit | meaning |
|---|---|---|
| `WAVE` | Å | air wavelength (IAU / Morton 2000 conversion), in the star's rest frame (residual velocities < 1 km/s) |
| `FLUX` | | normalized flux (Sun: disk-centre intensity, μ = 1); NaN where there are no data |
| `MASK` | | 1 = usable; 0 = telluric, gap, season-disagreement or artefact pixel |
| `TELL` | | telluric transmission at the pixel (informational; see the header of `astrogf.export`) |
| `SIGMA` | | 1σ noise of the normalized flux: Aldebaran and ε Eri only (NaN for the atlases) |
| `NSPEC` | | number of archive spectra co-added at the pixel (0 for the atlases) |

`astrogf_{aldebaran,epseri}_reduce.txt` list every archive spectrum considered for the co-add (date, airmass,
S/N, velocity, used or why not).

The normalization is approximate: the calibration fits a linear continuum in every 20 Å chunk. The Aldebaran and
ε Eri co-adds are telluric-corrected with a transmission model from the solar atlas; pixels where the correction
is large are masked.

**Please cite the original data** when you use these: Livingston & Wallace (1991) and Wallace, Hinkle &
Livingston (NSO solar atlases); Hinkle, Wallace, Livingston & Ayres (1995, PASP 107, 1042) for Arcturus; the
SpArc archive (https://sparc.sca.iu.edu) and the Kitt Peak FTS for Aldebaran and ε Eri.
`python -m astrogf.download` fetches the original files.
