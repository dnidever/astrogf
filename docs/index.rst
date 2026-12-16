astrogf
=======

**Astrophysical log gf and van der Waals damping for synspec atomic line lists.**

astrogf calibrates the oscillator strengths (log gf) and van der Waals damping constants of a
synspec-format atomic line list against high-resolution Fourier-transform
spectra of benchmark stars: the Sun (disk centre), Arcturus, Aldebaran, eps Eri, Dubhe and 10 Leo, over
9000-18000 Angstrom. Every line parameter of a ~20 Angstrom chunk is fitted at once by linearized (Jacobian)
least squares against all stars, with Gaussian priors (including laboratory gf), hard bounds and Gauss-Newton
iterations. The Sun, with fixed abundances, sets the gf scale; the other stars' atmospheres and abundances are
fitted with the same code, line list and model atmospheres.

It was written for the JWST/NIRSpec G140H analysis of red giants in M31, but nothing in it is specific to that:
any synspec list, wavelength range and set of well-observed stars can be calibrated the same way.

.. toctree::
   :maxdepth: 2
   :caption: User guide

   install
   using
   method
   pipeline
   configuration
   outputs
   citing

.. toctree::
   :maxdepth: 2
   :caption: Reference

   api

Indices
-------

* :ref:`genindex`
* :ref:`modindex`
