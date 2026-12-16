API reference
=============

Every module is importable (``import astrogf.solve``); modules with a ``main()`` are pipeline steps, run as
``python -m astrogf.MODULE``. Most functions work on the files of the fit in ``AGF_ROOT`` and the settings
of :mod:`astrogf.config`.

Line lists and synthesis
------------------------

.. toctree::
   :maxdepth: 1

   api/config
   api/lines
   api/synth

Pipeline steps
--------------

.. toctree::
   :maxdepth: 1

   api/setup
   api/run
   api/solve
   api/stepfit
   api/apply

Preparing observations and inputs
---------------------------------

.. toctree::
   :maxdepth: 1

   api/download
   api/obs
   api/atlasvel
   api/fts_reduce
   api/export
   api/labgf
   api/addlines

Diagnostics and missing lines
-----------------------------

.. toctree::
   :maxdepth: 1

   api/qa
   api/plot
   api/slider
   api/try
   api/listcmp
   api/missing
   api/rescue
   api/carrier
   api/linewidth
   api/starfit
   api/compare_dr17
   api/dr17_extra
