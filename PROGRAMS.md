# Programs — purpose, I/O, test status, GitHub selection

This catalog describes every program in the repository with a short,
didactic summary: what it does, what it reads/writes, whether it has been
tested on real data, and whether it is recommended for the GitHub release.

Selection codes:
- **[CORE]** — keep on GitHub: tested here, or upstream reference package.
- **[KEEP]** — keep: useful utility, not exercised by the automated tests.
- **[OPT]** — optional: interactive/research tool, works but requires GUI or
  heavy pipeline outputs.
- **[HOLD]** — keep out of the release for now (experimental or superseded).

Test status: **tested** = executed end-to-end on USC-TIMIT data in this
workspace (see RAPPORT_PACKAGING.md §3); **smoke** = import/compile and
paths checked; **untested** = not run here.

---

## common/ — shared foundations

| Program | What it does | Status | Selection |
|---|---|---|---|
| `common/usc.py` | Single source of truth: EMA channel constants (USC sensors TT/TD/TB/JAW/UL/LL, SPARC 12-channel order, derived 9-parameter set TTx..LA with `ema12_to_9()`), sampling rates (.mat ≈100.08 Hz, SPARC 50 Hz, video 25 Hz), and path resolution for CLI > environment variable > default (`USCTIMIT_ROOT`, `FFMPEG_PATH`, `OUTPUTS_DIR`, linear model). | tested (pytest) | **[CORE]** |

## sparc/ — upstream articulatory coding (vendored, MIT)

| Program | What it does | Status | Selection |
|---|---|---|---|
| `sparc/sparc/` (package) | SPARC: WavLM-based speech → 12-channel EMA @ 50 Hz + loudness/pitch (encode), articulatory synthesis (decode), voice conversion. Used by every inversion step of `realign/`. | tested (inversion) | **[CORE]** — upstream, do not modify |
| `sparc/scripts/, configs/, notebooks/, models/*.yaml` | Upstream training configs, feature-extraction script, demo notebook. | smoke | **[CORE]** |

## realign/ — EMA/MRI re-alignment pipelines (DTW & CTW)

| Program | What it does | Status | Selection |
|---|---|---|---|
| `batch_dtw2ema.py` | Whole-corpus pipeline: SPARC inversion of EMA-session and MRI-session wav pairs, DTW between estimated trajectories, warping of the measured EMA (.mat) onto the target timeline, saving aligned .npy per sentence. | tested (`--limit 1`, 92 pairs) | **[CORE]** |
| `batch_ctw2ema.py` | Same as above using CTW (tslearn) instead of DTW; output tree `outputs/video/<spk>ctw/EMA/`. | tested (`--limit 1`) | **[CORE]** |
| `run_inversion_dtw.py` | SPARC inversion + cross-DTW diagnostics for EMA/MRI pairs (correlation-driven best channel). | smoke | [KEEP] |
| `batch_estimEMA.py` | Quality estimation of aligned EMA: correlation per channel between measured .mat and SPARC estimates, sign-flip when r<0, resynthesis figures. Its checks are echoed by `video_ema_irm.py --limit` diagnostics. | smoke (logic reviewed) | **[CORE]** |
| `batch_ctw2video.py` | Applies the CTW path to the 25 Hz MRI videos (frame re-timing), producing aligned MP4/AVI trees. | untested (heavy) | **[CORE]** |
| `apply_dtw_video.py` | Applies a saved DTW path to a single MRI video (frame re-timing + clamping). | smoke | [KEEP] |
| `video_ema_irm.py` | **Flagship demo**: one sentence → composite MP4. SPARC inversion of both sessions, CTW (MRI→EMA timeline), left panel EMA+PCA ellipses, right panel dots projected on the mirrored MRI, head-shift auto-registration, ×4 slow-down, phase-vocoder audio (normalized), silence dimming. Prints inter-session offset diagnostic + per-channel correlations. | tested (3 sequences) | **[CORE]** |
| `batch_2mask.py` | Overlays a mask image + Maeda parameters on aligned AVI videos. | smoke | [OPT] |
| `plot2irm.py` | Historical overlay recipes (dots or PCA ellipses on MRI video); source of the calibrated dot placement used by `video_ema_irm.py`. | smoke | [KEEP] (recipe reference) |
| `comparema.py` | Reference vs SPARC EMA comparison videos/figures (MRI-session wav2 as reference). | untested | [OPT] |
| `batch_dynacorr.py` | Windowed dynamic correlations between measured and estimated EMA streams. | untested | [OPT] |
| `animelaudio.py` | Batch animated EMA figures (PCA projection) + slowed audio; ancestor of `video_ema_irm.py`. | smoke | [HOLD] (superseded by `video_ema_irm.py`) |
| `ema_fields.py` | Study prototype: receptive-field contours (tongue/lips/jaw) from coil displacements + anchors + Kalman; regularity metrics (jerk −64…−71 %). NOT wired into the video renderer (visual quality insufficient — see AUDIT_PROJECTION_EMA_IRM.md §5). | tested (metrics+figure) | [HOLD] (study only) |
| `ref/CTWimprove.py` | Robust CTW application helpers (dedup, interpolation, monotonicity) for video and EMA signals. | smoke | [KEEP] |
| `ref/remixref.py` | Muxes the EMA reference wav onto an aligned video via ffmpeg. | smoke | [KEEP] |
| `ref/verifdur.py` | Video/DTW-path duration diagnostics. | smoke | [KEEP] |
| `ref/extractavi2wav.py` | Extracts 20 kHz mono wav from `avi_withaudio` MRI files into `wav2/` (ffmpeg). | smoke | [KEEP] |
| assets: `mask_680x680.png`, `param6.json`, `pca_objects_f1.json` | Required by `batch_2mask.py`, `animelaudio.py`, `plot2irm.py`. | — | keep with their scripts |

## view3d/ — 3D views & dimensionality analyses

| Program | What it does | Status | Selection |
|---|---|---|---|
| `View3DMRIema.py` | Interactive 3-panel view: EMA trajectories + MRI overlay video + VLAM model animation, synchronized sliders. | smoke (GUI) | [OPT] |
| `View3DEMAsimplified.py` | Simplified interactive view + correlation/dimensionality panels. | smoke (GUI) | [OPT] |
| `EffectiveDim.py` | Compares 5 effective-dimensionality estimators on EMA windows (SVD ratio, correlation dim, Shannon entropy, MLE, participation ratio). | tested (headless) | **[CORE]** |
| `DetectHoarseShoes.py` | 13-test validation battery for oscillation artefacts in EMA trajectories (white-noise control, phase randomisation, IAAFT surrogates...). | tested (headless) | **[CORE]** |
| `CausalDim.py` | Causal dimensionality (lag-optimised correlation metrics). | smoke | [OPT] |
| `Ref3Dchoice.py` | Helper for choosing 3-point reference triplets. | smoke | [HOLD] |

## ema2polar/ — readers, polar conversion, video warping

| Program | What it does | Status | Selection |
|---|---|---|---|
| `readmat.py` | Reads a USC-TIMIT .mat (channels + AUDIO), plots all tracks. | tested (pytest) | **[CORE]** |
| `readtrans.py` | Parses .trans phonetic timelines (CSV: start,end,phone). | tested (pytest) | **[CORE]** |
| `ema2polar.py` | EMA → ellipses/polar transform (SVD 3-point method) + per-sensor animation GIF with phoneme labels; CLI (--mat/--trans/--clicks/--stride/--fps). | tested (demo e) | **[CORE]** |
| `plotmat.py` | Corpus-wide i/a/u sensor scatter plots with vowel masks. | smoke | [KEEP] |
| `plotphase.py` | Phase analysis of polar coordinates: distributions, separability (PCA/LDA/t-SNE/SVM). | smoke | [OPT] |
| `compact.py` | Interactive click-based selection of ellipse triplets → JSON. | smoke (GUI) | [OPT] |
| `cumlangue.py` | Extracts tongue-sensor matrix at vowel mid-points → `langue_matrix.npy`. | smoke | [KEEP] |
| `icalangue.py` | ICA of the tongue matrix (after PCA). | smoke | [OPT] |
| `drawellipse.py` | Standalone 3-point ellipse drawing utility. | smoke | [HOLD] |
| `projectR2C.py` | Symbolic (sympy) study of the R²→ℂ transform. | smoke | [HOLD] |
| `BSpca.py` | PCA on MOCHA-derived accumulations. | smoke | [HOLD] (MOCHA not shipped) |
| `readema.py`, `vocema.py` | MOCHA .ema readers / EMA vocoding. | smoke | [HOLD] (corpus not shipped) |
| `wrapvideo.py` | **Video warping**: DTW on MFCC with silence weighting, OpenCV re-timing, audio mux; CLI (--input-video/--ref-audio/--no-open). Powers demo (c). | tested (demo c) | **[CORE]** |
| `warp_video_to_audio.py` | Simpler chroma-DTW video warp (ffmpeg minterpolate). | smoke (probe bug noted) | [HOLD] (superseded by wrapvideo.py) |
| `slowirm.py` | Linear slow-down of an MRI video + time-stretched audio. | smoke | [KEEP] |
| `associerIRM.py` | Combines slow/warped IRM with reference video, stereo mix, side-by-side montage. | smoke | [OPT] |
| `sidebyside.py` | Side-by-side montage of warped + interpolated videos with audio. | smoke | [KEEP] |
| `extractframes.py` | Extracts a short EMA segment + audio window as reference sample (.npy/.wav). | smoke | [KEEP] |
| `convert2mp4.py` | AVI→MP4 conversion helper (moviepy). | smoke | [KEEP] |

## synth/ — articulatory synthesis (Maeda / VLAM)

| Program | What it does | Status | Selection |
|---|---|---|---|
| `synthSYL.py` | Articulatory synthesis of word sequences (Maeda parameters, source-filter); interactive input, video+wav output. | smoke (interactive) | [OPT] |
| `Maeda/synthSYLVcourtes.py` | Variant for short utterances (latest revision). | smoke | [OPT] |
| `Maeda/VLAMvidmaker.py` | Turns 6-parameter trajectories into VLAM videos (25 fps + audio dub via ffmpeg). | smoke | [OPT] |
| `Maeda/VLAMmetrics.py` | Spectral/envelope metrics between synthesized and reference audio. | smoke | [OPT] |
| `Maeda/superpose.py` | ffmpeg overlay of the VLAM video (half-size) on MRI video. | smoke | [KEEP] |

## demos/ — guided demonstrations (a–e)

| Program | What it does | Status | Selection |
|---|---|---|---|
| `demo_a_sparc_inversion.py` | SPARC extraction + inversion on `tests/` wav → .npy + figure. | tested | **[CORE]** |
| `demo_b_dtw_ctw.py` | DTW (dtw-python) / CTW (tslearn) between sessions; applies path to reference .mat; per-sensor correlations. | tested | **[CORE]** |
| `demo_c_video_realign.py` | Video warping via `wrapvideo.py` on `tests/` files. | tested | **[CORE]** |
| `demo_d_view3d.md` | How to run the interactive 3D views. | doc | **[CORE]** |
| `demo_e_ema2polar.py` | Polar/ellipse animation GIF from a test .mat. | tested | **[CORE]** |
| `../make_video_ema_irm.bat` | One-command composite video (sentence as argument). | tested | **[CORE]** |

## tests/ — data & unit tests

| Item | What it is | Selection |
|---|---|---|
| `test_readers.py` | pytest: constants, 12→9 reduction, .mat reader (~100.08 Hz), .trans parser. | **[CORE]** |
| wavs/avi/mat/trans F1-F5 samples (~9.4 MB) | Demo inputs for a–e; only committed corpus excerpts. | **[CORE]** |
| figures (`ema-mri-alignement*.png`, `emasynt*.png`, `compare_ctw.png`) | Historical result figures kept as reference outputs. | [KEEP] |

## Suggested GitHub selection (one line)

Ship **[CORE]** + [KEEP] (≈40 scripts): the full re-alignment pipeline
(batch DTW/CTW → video → composite demo), readers, polar conversion, the
two headless analyses, demos and tests. Keep [OPT] interactive/synthesis
tools in the repo but marked as such. Exclude [HOLD]
(`animelaudio.py`, `ema_fields.py` as renderer, `warp_video_to_audio.py`,
MOCHA readers, symbolic studies) — they remain in the repository history
and in `AUDIT_PROJECTION_EMA_IRM.md` for reference.
