# experimental/ — confined techniques

Scripts kept for reference only: **not maintained, not tested in CI**. Each
one is listed in `TECHNIQUES.md` (root) with the evidence that led to its
confinement. See `TECHNIQUES.md` for the validated replacements.

Contents (by origin):

- `batch_dynacorr.py` — windowed dynamic correlations/dimensionality; the
  `.mat` mode works, the SPARC modes consume output trees of dropped chains.
- `batch_2mask.py` (+ `mask_680x680.png`, `param6.json`) — mask + Maeda
  overlay; inputs `ARTIP3/*.npy` are produced by no script in this repo.
- `plot2irm.py` — historical EMA-on-MRI overlay; its calibrated recipe
  (mirrored MRI, scale/offset, silence dimming) lives on inside
  `usc_tools/render/video_ema_irm.py`.
- `ema_fields.py` — receptive-field contour reconstruction study
  (see `AUDIT_PROJECTION_EMA_IRM.md` §5).
- `run_inversion_dtw.py` — one-pair SPARC + DTW diagnostics (mutual
  information / best channel); superseded by the batch pipelines.
- `CTWimprove.py`, `remixref.py`, `verifdur.py` — reference CTW helpers
  (the validated variants are inlined in the kept pipelines), ffmpeg audio
  remix, duration diagnostics of the historical inversion chain.
- `plotmat.py` — corpus scatter plots; crashes at the
  `find_triplet_extrema_balanced` call site (3 masks passed to a 1-mask
  signature).
- `plotphase.py` — polar-phase separability study; needs corpus-scale data
  (LDA fails below ~2 members/class).
- `readema.py`, `vocema.py`, `BSpca.py` — MOCHA-corpus readers (corpus not
  shipped with this repository).
- `projectR2C.py`, `drawellipse.py` — symbolic/geometry studies.
- `compact.py` (+ `../ema2polar/ellipse_clicks*.json`) — interactive
  triplet-picking UI.
- `icalangue.py` — ICA of the tongue matrix (downstream of `cumlangue`).
- `associerIRM.py`, `convert2mp4.py` — montage / conversion utilities.
- `View3DMRIema.py`, `View3DEMAsimplified.py`, `Ref3Dchoice.py` —
  interactive 3D views (see `demos/demo_d_view3d.md`).
- `CausalDim.py` — causal dimensionality; overlaps `usc_tools/analysis/`.
- `synth/` — Maeda/VLAM articulatory synthesis (interactive research toys).
