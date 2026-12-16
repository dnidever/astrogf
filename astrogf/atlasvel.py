"""Empirical per-block, per-season velocity correction for the Hinkle+1995 Arcturus atlas.

Notes
-----
The atlas readme's Doppler factors (summer 1.0000478, winter 0.9999129) are only the worked example for a 2.2
micron page. Against the models, the DOP-corrected seasons sit at different velocities in different page blocks
(per-page fits, IQR 0.1-0.2 km/s). ``VBLK`` holds the block medians (km/s, atlas vacuum vs model air) for
15040-18180, 11560-13510 and 9170-11530 Angstrom; ``VREF`` is the common reference velocity.
"""
VBLK = [((5500, 6650), dict(summer=81.8, winter=81.8)),    # 15040-18180 A
        ((7400, 8650), dict(summer=82.0, winter=77.7)),    # 11560-13510 A
        ((8675, 10900), dict(summer=79.0, winter=77.3))]   # 9170-11530 A
VREF = 81.9
DOP = dict(summer=1.0000478, winter=0.9999129)
def sigfac(page, ses):
    """Factor that takes the atlas file's wavenumbers to rest-frame wavenumbers aligned to ``VREF``.

    Parameters
    ----------
    page : float
        Page start wavenumber (cm-1).
    ses : {"summer", "winter"}

    Returns
    -------
    float
    """
    for (a, b), v in VBLK:
        if a <= page <= b: return DOP[ses]*(1 + (v[ses]-VREF)/299792.458)
    raise ValueError(page)
