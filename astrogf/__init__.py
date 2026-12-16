"""astrogf: astrophysical log gf and van der Waals damping calibration of atomic line lists.

The log gf and damping constants of a synspec atomic list are fitted against high-resolution FTS spectra of
benchmark stars (Sun, Arcturus, Aldebaran, eps Eri, ...) by Jacobian (Gauss-Newton) least squares.

Each pipeline step is a module run as a script, ``python -m astrogf.STEP`` (most also as a console script
``astrogf-STEP``). Configuration (site paths from ``AGF_*`` environment variables, the stars, all tunables) is
in :mod:`astrogf.config`; a fit's files live in the working directory ``AGF_ROOT`` (default: the current
directory). See the documentation for the method and the pipeline.
"""
__version__ = "0.1.0"
