Files and outputs
=================

Everything a fit writes is under ``AGF_ROOT``:

=====================================  =====================================================================
path                                   contents
=====================================  =====================================================================
``obs/STAR.npz``                       prepared spectrum: ``wave``, ``flux``, ``ok``, ``tell`` (+ ``sigma``,
                                       ``nspec`` for co-adds); ``obs/STAR_reduce.txt``: co-add log
``setup/families.npz``                 candidate families: members (``flat``, ``off``), extent (``lo``,
                                       ``hi``), influence interval (``ilo``, ``ihi``), ``chunk``, ``code``,
                                       ``strong``, per-star proxy ``p_STAR`` and coverage ``c_STAR``
``setup/chunks.npz``                   chunk edges ``c0``/``c1``, fit windows ``f0``/``f1``, synthesis ranges
                                       ``s0``/``s1``
``setup/prior_override.txt``           lab gf priors (:mod:`astrogf.labgf`): ``wave code sigma lo hi [centre]``
``setup/rescued.npz``                  families started from :mod:`astrogf.rescue`
``state/iterNN.npz``                   parameters of iteration NN: per parameter ``p_fam``, ``p_type`` (0 gf,
                                       1 damping), ``p_val`` (dex offset from the starting list), prior
                                       ``p_sig``/``p_cen``, bounds ``p_lo``/``p_hi``, ``p_active``,
                                       ``p_lab``, ``p_trust``; per star ``abu_val_STAR``, ``abu_free_STAR``,
                                       ``vel_STAR``; ``jac_iter`` (iteration of the Jacobian in use)
``runs/iterNN/STAR_cCCCC.npz``         syntheses of one chunk: ``base`` (one per corner), ``runs``
                                       (finite differences) and which parameters each run perturbs
``runs/iterNN/jac_STAR_cCCCC.npz``     cached responses (reused by base-only iterations)
``diag/iterNN_chunks.txt``             chi2 per pixel, pixel count and velocity per chunk and star
``diag/iterNN_params.txt``             every parameter's value, step and data-only sigma
``diag/iterNN_proxy.txt``              fraction of parameters kept per proxy bin (first pruning)
``diag/iterNN_dump_cCCCC.npz``         ``solve --dump``: observed, model and predicted spectra (for ``qa``,
                                       ``plot``, ``slider``)
``diag/qa_iterNN/``                    :mod:`astrogf.qa` report
``diag/slider_iterNN/``                :mod:`astrogf.slider` page
``stars/STAR.json``                    :mod:`astrogf.stepfit` result (what ``AGF_STARFIT`` reads)
``work/``                              synspec scratch directories (removed after each run)
=====================================  =====================================================================

The fitted abundances of each star are printed in the ``solve`` log. The calibrated list from
:mod:`astrogf.apply` goes where its ``OUTNAME`` says, with ``OUTNAME_changes.txt`` (per family: centre, species
code, delta log gf, delta log gamma6, number of lines, rescued) and, with ``--dmp-species``,
``OUTNAME_species.txt``.

Line parameters are always offsets from the starting list (``AGF_ATOMLIST``): a state can only be applied to the
list it was fitted from. ``astrogf.setup --init-state`` carries offsets to a new setup by matching lines on species
and wavelength, so they survive lines being added.

The prepared spectra of the repository's ``spectra/`` directory are ``obs/`` files exported as FITS tables by
:mod:`astrogf.export`.
