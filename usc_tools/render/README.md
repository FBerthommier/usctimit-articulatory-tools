# render — composite EMA/MRI video

Purpose: the flagship demo — render one sentence as a composite MP4:
SPARC + CTW realignment of the 25 Hz MRI video onto the EMA timeline,
left panel = measured EMA + PCA ellipses + current phoneme, right panel =
EMA pellets projected on the mirrored MRI (calibrated recipe + automatic
head registration), slowed-down normalized soundtrack, ffmpeg mux
(H.264 + AAC 44100 Hz stereo).

```
tests/ or corpus ──► SPARC ×2 ─► CTW (MRI → EMA) ─► per-frame MRI index
.mat/.trans ──► channels + phonemes ──► left figure (matplotlib, 800×600)
recipe.py: EMA(mm) → panel px (plot2irm scales/offsets + head shift)
            ──► right panel (OpenCV, 600×600 mirrored) + pellets
AVI + slowed wav ── ffmpeg ──► MP4 1400×600 with soundtrack
```

Reusable pieces (`recipe.py`): `RECIPE_TONGUE/RECIPE_JAWLIP` (calibrated
mm→px), `estimate_head_shift()` (phase correlation), `build_ema_to_frame_maps()`,
`draw_ema_on_frame()` (silence dimming), `load_pca_objects()` /
`transform_with_pca()`.

Reproducible example (committed test data):

```bash
python usc_tools/render/video_ema_irm.py                    # F1 001_005, ×4
python usc_tools/render/video_ema_irm.py --fps-out 100 --slowdown 1   # fast
# or on Windows: make_video_ema_irm.bat 006_010 F1 (full corpus)
```

Known limits: the MRI video must come from `avi_25Hz` (25 fps), never the
23.x Hz `avi_withaudio`; the physical scale is 2.9 mm/px → 3.04 px/mm on
the 600-px panel (audit A2); the receptive-field contour study is
deliberately NOT wired here (see `AUDIT_PROJECTION_EMA_IRM.md` §5).

Diagnostic only (no render, no video): `--diagnostic [--ref-npy R
--tar-npy T]` runs the CTW + `test_alignment` offset/correlation check on
two SPARC .npy trajectories; when the paths are omitted they are chosen
through file pickers (`usc_tools/gui.py`). Outputs in
`outputs/video_ema_irm/diagnostic/`.

Tests: `tests/test_render_composite.py` [slow] — MP4 contract (h264, AAC
44100 stereo, 1400×600, duration vs audio ±0.5 s, peak > −10 dBFS); the
recipe is also exercised in-memory by `tests/test_full_pipeline.py` [slow].

Reference: [docs/TECHNICAL_MANUAL.md](../../docs/TECHNICAL_MANUAL.md)
(§3.4 recipe, §5 CLI), [docs/TUTORIAL.md](../../docs/TUTORIAL.md)
lesson 3.
