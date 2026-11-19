# -*- coding: utf-8 -*-
"""usc_tools — validated USC-TIMIT processing modules.

Functional modules (one capability each, see TECHNIQUES.md for status):

  io         USC-TIMIT readers (.mat/.trans) + AVI audio extraction
  inversion  SPARC wrappers: wav -> EMA 12 channels @ 50 Hz (with .npy cache)
  align      inter-session DTW/CTW alignment (signals + MRI video frames)
  render     composite EMA/MRI video (dots recipe, head registration, mux)
  polar      EMA -> ellipses / polar coordinates + animations
  analysis   effective dimensionality + oscillation-artefact validation
  warp       audio-driven video warping and slow-motion utilities

Scripts stay runnable as modules, e.g.::

    python -m usc_tools.align.batch_ctw2ema --speaker F1 --limit 1
"""
