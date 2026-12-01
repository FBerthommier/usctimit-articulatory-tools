# Programs — final catalog (post-restructure)

This catalog describes every program of the repository with a short,
didactic summary: what it does, what it reads/writes, how it is validated,
and where it lives after the 2026-11 consolidation (triage + functional
restructure, see `TECHNIQUES.md` for the decision record and
`MIGRATION.md` §6 for the path mapping).

Status codes:
- **tested** — executed end-to-end on USC-TIMIT data in this workspace;
- **pytest** — covered by the automated suite (`tests/`, marker `slow`
  for the SPARC-dependent ones);
- **smoke** — import/compile and paths checked only;
- **confined** — in `experimental/`, not maintained, not tested in CI.

---

## common/ — shared foundations

| Program | What it does | Status |
|---|---|---|
| `common/usc.py` | Single source of truth: EMA channel constants (USC sensors, SPARC 12-channel order, derived 9-parameter set with `ema12_to_9()`), sampling rates (.mat ≈100.08 Hz, SPARC 50 Hz, MRI video 25 Hz), path resolution CLI > env > default (`USCTIMIT_ROOT`, `FFMPEG_PATH`, `OUTPUTS_DIR`, linear model). | pytest (`test_readers.py`) |
| `usc_tools/gui.py` | **v0.2** — tkinter file/directory pickers shared by every menu mode: pre-filters per data kind, last-directory memory (`~/.usc_tools_gui.json`), explicit exit when headless, `USC_TOOLS_GUI_SCRIPT` test hook. | pytest (`test_gui.py`) |

## sparc/ — upstream articulatory coding (vendored, MIT)

| Program | What it does | Status |
|---|---|---|
| `sparc/sparc/` (package) | SPARC: WavLM-based speech → 12-channel EMA @ 50 Hz + loudness/pitch (encode), articulatory synthesis (decode), voice conversion. Powers every inversion step. | pytest (`test_inversion.py` [slow]) |
| `sparc/scripts/, configs/, notebooks/, models/*.yaml` | Upstream training configs, feature-extraction script, demo notebook. | smoke |

## usc_tools/io/ — readers + AVI audio extraction

| Program | What it does | Status |
|---|---|---|
| `readmat.py` | Reads a USC-TIMIT .mat (channels + AUDIO), plots all tracks. | pytest (`test_readers.py`) |
| `readtrans.py` | Parses .trans phonetic timelines (CSV: start,end,phone). | pytest (`test_readers.py`) |
| `ema.py` | Importable readers: `load_usctimit_channels()` (NaN-interp + Butterworth), `extract_phoneme_labels_per_frame()`. | pytest (`test_full_pipeline.py` [slow]) |
| `extractavi2wav.py` | Extracts the audio of the `avi_withaudio` MRI files into `wav2/` (20 kHz mono, ffmpeg). | pytest (`test_io.py`) |

## usc_tools/inversion/ — SPARC wrappers

| Program | What it does | Status |
|---|---|---|
| `api.py` | `sparc_inversion(wav, cache, device)` — wav → EMA (L,12) @ 50 Hz with `.npy` caching; lazy torch/SPARC import. | pytest (`test_inversion.py` [slow]) |

## usc_tools/align/ — inter-session realignment

| Program | What it does | Status |
|---|---|---|
| `batch_dtw2ema.py` | Whole-corpus pipeline: SPARC inversion of the EMA/MRI wav pairs, DTW between the estimated trajectories, warping of the measured EMA (.mat), aligned .npy per sentence. | tested (`--limit 1`, 92 pairs); core pytest (`test_align_dtw.py`) |
| `batch_ctw2ema.py` | Same with CTW (tslearn); output tree `outputs/video/<spk>ctw/EMA/`. Mean \|r\| 0.77 / max 0.85. | tested (`--limit 1`); module-mode re-tested 2026-11-19; core pytest |
| `batch_ctw2video.py` | Applies the CTW path to the 25 Hz MRI videos (frame re-timing) → aligned AVI/MP4 trees. | mini-run 2026-11-19 (459 frames @ 25 fps + muxed MP4; mkdir-before-VideoWriter fix); pytest (`test_align_video.py`) |
| `batch_estimEMA.py` | Quality of the aligned EMA: per-channel correlations, sign-flip when r<0, resynthesis figures; echoed by `video_ema_irm.py` diagnostics. **Menu mode (v0.2)**: no argument → pick one (wav, .mat) pair through `usc_tools/gui.py` dialogs. | tested (logic reviewed + echoed; menu mode validated 2026-11-20) |
| `ctw.py` | Importable core: `ctw_ref_to_tar()` (path → per-ref-frame target index), `test_alignment()` (absorbed offset + correlations). | pytest (`test_align_video.py`) |
| `corr_viewer.py` | **v0.2** — local correlation explorer: reference .mat vs estimated .npy (+ optional aligned .npy); per-channel r, sliding-window \|r\|, local xcorr lag, PNG/CSV export; menu mode + `--no-show` headless export. | pytest (`test_gui.py`) |
| `console/` | **v0.2** — on-demand realignment console (see `docs/CONSOLE_DESIGN.md`): `pipeline.py` per-sentence inversion (SPARC loaded once, cached) + realignment identical to the batches at the same output paths; `cli.py` stdlib REPL (`load/sentences/invert/align/diag/report/export/cache`), journaled in `outputs/console/log.md`. | pytest (`test_console.py`, incl. [slow] real-SPARC chain); real-corpus session validated 2026-11-20 |

## usc_tools/render/ — composite video

| Program | What it does | Status |
|---|---|---|
| `video_ema_irm.py` | **Flagship demo**: one sentence → composite MP4. SPARC ×2 + CTW (MRI→EMA), left panel EMA+PCA ellipses+phoneme, right panel pellets on the mirrored MRI, automatic head registration, ×4 slow-down, phase-vocoder audio (normalized), ffmpeg AAC 44100 stereo mux. `--diagnostic` (v0.2): offset/correlation check only, `.npy` paths or file pickers. | tested (3 sequences + fast-mode rerun 2026-11-19; menu/diagnostic pytest `test_gui.py`); pytest (`test_render_composite.py` [slow]) |
| `recipe.py` | Importable recipe: `RECIPE_TONGUE/JAWLIP` (calibrated mm→px), `estimate_head_shift()` (phase correlation), `build_ema_to_frame_maps()`, `draw_ema_on_frame()` (silence dimming), `load_pca_objects()`. | pytest (`test_full_pipeline.py` [slow]) |
| `pca_objects_f1.json` | PCA ellipses per sensor (speaker F1) for the left panel. | — |

## usc_tools/polar/ — ellipses / polar coordinates

| Program | What it does | Status |
|---|---|---|
| `ema2polar.py` | EMA → ellipses/polar transform (SVD 3-point method) + per-sensor animation GIF with phoneme labels; CLI `--mat/--trans/--clicks/--stride/--fps`. | tested (demo e); pytest (`test_polar.py`) |
| `cumlangue.py` | Tongue-sensor matrix at vowel mid-points → `langue_matrix.npy` (7, N). | mini-run 2026-11-19 ((7,5) on 1 sentence); pytest (`test_polar.py`) |
| `ellipse_clicks*.json` | Manually clicked ellipse triplets (2 speakers). | — |

## usc_tools/analysis/ — dimensionality & validation

| Program | What it does | Status |
|---|---|---|
| `EffectiveDim.py` | 5 effective-dimensionality estimators on sliding windows (SVD ratio, correlation dim, entropy, MLE, participation ratio) + noise control. **Menu mode (v0.2)**: no argument → pick the .mat. | tested (headless); pytest (`test_analysis.py`) |
| `DetectHoarseShoes.py` | 13-test validation battery for oscillation artefacts (white-noise control, phase randomisation, IAAFT surrogates...). **Menu mode (v0.2)**: no argument → pick the .mat. | tested (headless); pytest (`test_analysis.py`) |

## usc_tools/warp/ — video warping / slow-motion

| Program | What it does | Status |
|---|---|---|
| `wrapvideo.py` | **Video warping**: DTW on MFCC with silence weighting, OpenCV re-timing, ffmpeg audio mux; CLI `--input-video/--ref-audio/--no-open`. Powers demo (c). | tested (demo c); pytest (`test_warp_video.py`); moviepy→ffmpeg mux fix 2026-11-19 |
| `slowirm.py` | Linear ×N slow-motion of an MRI video + time-stretched audio (video core OpenCV; mux ffmpeg). | mini-run 2026-11-19 (442→1765 frames ×4) |
| `sidebyside.py` | Side-by-side montage of two videos with audio (OpenCV + ffmpeg mux). | mini-run 2026-11-19 (3530 frames) |
| `extractframes.py` | Extracts a short EMA segment + audio window (.npy/.wav). | mini-run 2026-11-19 |

## demos/ — guided demonstrations (a–e)

| Program | What it does | Status |
|---|---|---|
| `demo_a_sparc_inversion.py` | SPARC extraction + inversion on `tests/` wav → .npy + figure. | tested (re-tested after restructure) |
| `demo_b_dtw_ctw.py` | DTW/CTW between sessions; applies the path to the reference .mat; per-sensor correlations. **Menu mode (v0.2)**: no argument → pick wav/wav/.mat through dialogs; `--tests` = committed sentence (previous default). | tested (re-tested after restructure; `--tests` regression 2026-11-20) |
| `demo_c_video_realign.py` | Video warping via `usc_tools/warp/wrapvideo.py` on `tests/` files. | tested (re-tested after restructure) |
| `demo_d_view3d.md` | How to run the interactive 3D views (confined) and the analyses. | doc |
| `demo_e_ema2polar.py` | Polar/ellipse animation GIF from a test .mat. | tested (re-tested after restructure) |
| `../make_video_ema_irm.bat` | One-command composite video (sequence as argument). | tested |

## tests/ — data & automated suite

| Item | What it is |
|---|---|
| `conftest.py` + `test_*.py` (12 files, 36 tests) | pytest end-to-end suite; `slow` marker for SPARC-dependent tests. |
| wavs/avi/mat/trans F1-F5 samples (13.5 MB) | Demo inputs for a–e; the only committed corpus excerpts. |
| `fixtures/sparc_{ref,tar}_ema.npy` | SPARC outputs of sentence F1 001_005 (EMA/MRI sessions) — align fixtures. |
| figures (`ema-mri-alignement*.png`, `emasynt*.png`, `compare_ctw.png`) | Historical result figures kept as reference outputs. |

## tools/ — qualification & release harnesses (v0.2.1 campaign)

Not part of the scientific pipeline; they encode the pre-release test
campaign (see `docs/qualification/` reports) and the release audit.

| Program | What it does |
|---|---|
| `tools/run_logged.py` | Runs a batch script as a torch-free subprocess with a timestamped log (per-line timestamps → per-pair durations). |
| `tools/qualify_corpus.py` | Systematic post-run verification of the batch outputs on a whole speaker: per-tree integrity (92/92…), frame/NaN/size bounds, quality recoupment (r_brut / r_warp / xcorr lag), performance parsing. |
| `tools/edge_cases.py` | Directed bad-input battery (console errors, corrupt .mat/.npy, empty wav, oversized `--limit`, 23.18 fps AVI, paths with spaces, external CWD) with CLEAN/RAW verdicts. |
| `tools/t2_sampling.py` | F5 sampling + determinism driver (bit-exact array re-runs, F5 naming fix, cumlangue matrix). |
| `tools/t3_interactive.py` | Interactive-surface driver: scripted GUI menus (demo_b, estimEMA, EffectiveDim, DetectHoarseShoes, diagnostic), corr_viewer headless exports, console REPL session + DTW-vs-CTW prototype (CONSOLE_DESIGN §7.3), tkinter smoke. |
| `tools/t4_rendering.py` | Composite/warp driver: `make_video_ema_irm.bat` on 3 sentences + ffprobe contract, wrapvideo→slowirm→sidebyside chain, ema2polar GIFs, extractframes, cumlangue. |
| `tools/check_docs.py` | Docs consistency: cited scripts exist, entry points documented, cited `--options` exist in the scripts' `--help`. |
| `tools/audit_release.py` | Pre-publication hygiene: personal paths, excluded data in the index, size < 40 MB, LICENSE/CITATION/credits. |
| `tools/corr_viewer_slider_test.py` | Automated sweep of the corr_viewer sliders (66 channel/window/position states through the widget callbacks) — caught and regression-guards the short-window crash. |

## experimental/ — confined techniques

Not maintained, not tested in CI — see `experimental/README.md` and
`TECHNIQUES.md` for the evidence behind each confinement: `batch_dynacorr`,
`batch_2mask` (+ assets), `plot2irm`, `ema_fields`, `run_inversion_dtw`,
`CTWimprove`, `remixref`, `verifdur`, `plotmat`, `plotphase`, MOCHA readers
(`readema`, `vocema`, `BSpca`), `projectR2C`, `drawellipse`, `compact`,
`icalangue`, `associerIRM`, `convert2mp4`, interactive 3D views
(`View3DMRIema`, `View3DEMAsimplified`, `Ref3Dchoice`), `CausalDim`,
`synth/` (Maeda/VLAM).
