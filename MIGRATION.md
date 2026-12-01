# MIGRATION — from the SPARC and Ema2polar working copies to this repository

This document records the renames performed (iteration suffixes removed)
and the paths to reconfigure after migration, then the second-wave
restructure into functional modules.

## 1. Origins

| Historical zone | Contents | Destination |
|---|---|---|
| `<SPARC-working-copy>\Speech-Articulatory-Coding-main\` | SPARC pipeline + experimental scripts | `sparc/`, `usc_tools/`, `experimental/` |
| `<Ema2polar-working-copy>\` | EMA→polar conversion, readers | `usc_tools/polar/`, `usc_tools/io/` |
| `<Ema2polar-working-copy>\USC-TIMIT\` | scripts running next to the corpus | idem |

The copy was made by a reproducible build script (`build_repo.py`,
kept in the SPARC working copy, not redistributed).

## 2. Renames (iteration suffixes removed)

### realign/ (from Speech-Articulatory-Coding-main\)
| Before | After (final location) |
|---|---|
| `apply_dtw_video7.py` | deleted (op. 1 triage — superseded by `batch_ctw2video`) |
| `batch_ctw2video4.py` | `usc_tools/align/batch_ctw2video.py` |
| `run_inversion_dtw11.py` | `experimental/run_inversion_dtw.py` |
| `batch_2mask2.py` | `experimental/batch_2mask.py` |
| `plot2irm5.py` | `experimental/plot2irm.py` |
| `comparema8b.py` | deleted (op. 1 — superseded by `batch_ctw2ema`/`batch_estimEMA`) |
| `batch_dynacorr3.py` | `experimental/batch_dynacorr.py` |
| `animelaudio8.py` | deleted (op. 1 — superseded by `video_ema_irm`) |
| `verifdur3.py` | `experimental/verifdur.py` |
| `extractavi2wav2.py` | `usc_tools/io/extractavi2wav.py` |
| `batch_ctw2ema.py`, `batch_dtw2ema.py`, `batch_estimEMA.py` | `usc_tools/align/` (names unchanged) |
| `CTWimprove.py`, `remixref.py` | `experimental/` |
| `video_ema_irm.py` | `usc_tools/render/video_ema_irm.py` (new script: consolidates `animelaudio.py` left panel + `plot2irm.py` overlay recipe + `batch_ctw2video.py` frame application; launcher `make_video_ema_irm.bat`) |

### view3d/
| Before | After (final location) |
|---|---|
| `View3DEMAsimplified6.py` | `experimental/View3DEMAsimplified.py` |
| `View3DMRIema4.py` | `experimental/View3DMRIema.py` |
| `EffectiveDim2.py` | `usc_tools/analysis/EffectiveDim.py` |
| `CausalDim4.py` | `experimental/CausalDim.py` |
| `DetectHoarseShoes7.py` | `usc_tools/analysis/DetectHoarseShoes.py` |
| `Ref3Dchoice.py` | `experimental/Ref3Dchoice.py` |

### ema2polar/ (from Ema2polar\ and Ema2polar\USC-TIMIT\)
| Before | After (final location) |
|---|---|
| `ema2polar3g.py` | `usc_tools/polar/ema2polar.py` |
| `drawellipse6.py` | `experimental/drawellipse.py` |
| `projectR2C2.py` | `experimental/projectR2C.py` |
| `readema8.py` | `experimental/readema.py` |
| `readmat4.py` | `usc_tools/io/readmat.py` |
| `readtrans3.py` | `usc_tools/io/readtrans.py` |
| `plotmat12.py` | `experimental/plotmat.py` |
| `plotphase6.py` | `experimental/plotphase.py` |
| `compact4.py` | `experimental/compact.py` |
| `cumlangue2.py` | `usc_tools/polar/cumlangue.py` |
| `icalangue3.py` | `experimental/icalangue.py` |
| `associerIRM6.py` | `experimental/associerIRM.py` |
| `wrapvideo9.py` | `usc_tools/warp/wrapvideo.py` |
| `slowirm3.py` | `usc_tools/warp/slowirm.py` |
| `sidebyside4.py` | `usc_tools/warp/sidebyside.py` |
| `extractframes2.py` | `usc_tools/warp/extractframes.py` |
| `warp_video_to_audio.py` | deleted (op. 1 — broken ffmpeg probe, superseded by `wrapvideo`) |
| `convert2mp4.py`, `vocema.py`, `BSpca.py` | `experimental/` |

### synth/
Moved as a whole to `experimental/synth/` (op. 1 — confined):
`synthSYL.py`, `Maeda/synthSYLVcourtes.py` (ex-3), `Maeda/VLAMvidmaker.py`
(ex-2), `Maeda/VLAMmetrics.py` (ex-5), `Maeda/superpose.py` (ex-2).

### sparc/ (upstream intact, backups excluded)
The `*_sau.py` / `src_extractor-sau.py` files (local backup copies) were
**not** carried over; the upstream package is otherwise unchanged. Assets
added next to the scripts that load them: `mask_680x680.png`,
`param6.json` (now `experimental/`), `pca_objects_f1.json` (now
`usc_tools/render/`), `ellipse_clicks.json`, `ellipse_clicks_tng2.json`
(now `usc_tools/polar/`).

## 3. Paths to reconfigure

All machine-specific absolute paths (local ffmpeg location, working-copy
roots, corpus root) were replaced by the CLI >
environment variable > default resolution (see `common/usc.py`):

| Old hard-coded value | New |
|---|---|
| a local `<ffmpeg-path>` | `--ffmpeg` / `$FFMPEG_PATH` / `ffmpeg` from the PATH |
| `...\Ema2polar\USC-TIMIT\OneDrive_1_16-06-2025\...` | `--usc-timit-root` / `$USCTIMIT_ROOT` (default `<repo>/USC-TIMIT/OneDrive_1_16-06-2025`) |
| `<SPARC-working-copy>\outputs\...` | `--outputs-dir` / `$OUTPUTS_DIR` (default `<repo>/outputs`) |
| `...models\wavlm_large-9_cut-10_mngu_linear.pkl` | `$SPARC_LINEAR_MODEL` (default `<repo>/models/...`, see `models/README.md`) |
| `Maeda\vlm_output.avi`, `vlm_output_25fps_dubbed.mp4` | produced by `experimental/synth/Maeda/VLAMvidmaker.py` in the script folder |
| cwd `Ema2polar\USC-TIMIT` (relative `OneDrive_...` paths) | resolved via `usc_dir()`; working files (warps, GIF) → `<repo>/outputs/` or cwd |

Output mapping: `<SPARC-working-copy>\outputs\video\F1ctw\...` becomes
`<repo>/outputs/video/<speaker>ctw/...` (speaker configurable via
`--speaker`).

## 4. API compatibility adjustments

- `dtw-python`: `_, _, _, path = dtw(...)` (old unpack) replaced by the
  returned object (`alignment.index1/.index2`) in `batch_dtw2ema.py`,
  `batch_ctw2ema.py` and `demos/demo_b_dtw_ctw.py`.
- numpy 2.x: `ndarray.ptp()` → `np.ptp()` (demo b).
- `moviepy` pinned `<2.0` (the `moviepy.editor` API was removed in 2.x).
- `wrapvideo.py`: automatic media-player opening disabled via `--no-open`.
- `ema2polar.py`: `--stride`/`--fps` options (lightweight real-time GIF).

## 5. Not migrated (see RAPPORT_PACKAGING.md)

jPCA block, numbered intermediate versions, regenerable heavy binaries,
`MOCHA/`, `PB/`, the `D:\USC-TIMIT\` zip, `F1cut/`, `alvocbase/`
(non-existent), `F01_B01_S01_R01_F.mov` (corrupted file — OneDrive
placeholder).

## 6. Second wave — functional modules (2026-11-19)

After the triage (see `TECHNIQUES.md`), the kept scripts were regrouped by
capability into the `usc_tools/` package; confined studies moved to
`experimental/` (not maintained, excluded from CI):

| Old path | New path |
|---|---|
| `ema2polar/readmat.py`, `readtrans.py` | `usc_tools/io/` |
| `realign/ref/extractavi2wav.py` | `usc_tools/io/` (ffmpeg now resolved via `common.usc.find_ffmpeg`: `--ffmpeg` > `$FFMPEG_PATH` > PATH) |
| `realign/batch_dtw2ema.py`, `batch_ctw2ema.py`, `batch_ctw2video.py`, `batch_estimEMA.py` | `usc_tools/align/` |
| `realign/video_ema_irm.py` (+ `pca_objects_f1.json`) | `usc_tools/render/` |
| `ema2polar/ema2polar.py`, `cumlangue.py` (+ `ellipse_clicks*.json`) | `usc_tools/polar/` |
| `view3d/EffectiveDim.py`, `DetectHoarseShoes.py` | `usc_tools/analysis/` |
| `ema2polar/wrapvideo.py`, `slowirm.py`, `sidebyside.py`, `extractframes.py` | `usc_tools/warp/` |
| confined techniques (see `TECHNIQUES.md`) | `experimental/` |

Reusable logic extracted into importable modules (identical numerics,
no algorithm change):

- `usc_tools/inversion/api.py` — `sparc_inversion(wav, cache, device)`
  (from `video_ema_irm.py`);
- `usc_tools/align/ctw.py` — `ctw_ref_to_tar()`, `test_alignment()`
  (from `video_ema_irm.py`);
- `usc_tools/io/ema.py` — `load_usctimit_channels()`,
  `extract_phoneme_labels_per_frame()` (from `video_ema_irm.py`);
- `usc_tools/render/recipe.py` — dots recipe (`RECIPE_TONGUE/JAWLIP`,
  `build_ema_to_frame_maps()`), head registration (`estimate_head_shift()`),
  PCA objects (`load_pca_objects()`, `transform_with_pca()`),
  `draw_ema_on_frame()` (from `video_ema_irm.py`).

Batch scripts remain CLI-runnable: `python -m usc_tools.align.batch_ctw2ema
--speaker F1 --limit 1` (or direct path `python
usc_tools/align/batch_ctw2ema.py`). All moved scripts had their repo-root
`sys.path` anchor bumped one level (`parents[1]` → `parents[2]`);
`make_video_ema_irm.bat`, the demos and the CI compile/lint paths now point
at `usc_tools/`.
