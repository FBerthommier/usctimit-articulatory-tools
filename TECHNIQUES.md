# TECHNIQUES.md — Decision record: what is validated, confined, or dropped

This file is the authoritative triage of every technique developed in this
repository. Each row records the evidence (measured figures or automated
test) on which the decision rests, the development quality, and the outcome:

- **RETENU (kept)** — validated technique, lives in `usc_tools/` (see
  operation 2 restructure), covered by an automated test in `tests/`.
- **CONFINÉ (confined)** — kept for reference in `experimental/`, marked
  "not maintained, not tested in CI".
- **ABANDONNÉ (dropped)** — removed from the working tree; history remains
  in git.

Evidence codes: *tested* = end-to-end run on USC-TIMIT data in this
workspace; *pytest* = covered by the automated suite; *mini-run* = one
sentence re-run during this triage (F1 `001_005` from `tests/`, corpus root
emulated); *review* = code inspection finding (documented below).

| Technique | File(s) | Evidence | Quality | Decision | Rationale |
|---|---|---|---|---|---|
| SPARC inversion wav→EMA 12 ch @ 50 Hz | `sparc/` (upstream), `usc_tools/inversion/` | demo a: 919×12 @ 50 Hz; pytest `test_inversion.py` | production | **RETENU** | Core capability; upstream MIT package intact. |
| Inter-session DTW realignment (EMA .mat) | `usc_tools/align/batch_dtw2ema.py` | `--limit 1` on 92-pair corpus, per-sensor correlations; pytest `test_align_dtw.py` | production | **RETENU** | Whole-corpus pipeline, dtw-python API fixed. |
| Inter-session CTW realignment (EMA .mat) | `usc_tools/align/batch_ctw2ema.py` | `--limit 1`; mean corr 0.77 / max 0.85 (ref .mat vs warped) | production | **RETENU** | Best-performing alignment (see RAPPORT_PACKAGING §3). |
| CTW realignment of MRI video (25 Hz frames) | `usc_tools/align/batch_ctw2video.py` | mini-run 2026-11-19: 1 pair → AVI 459 frames @ 25 fps + MP4 (EMA-session audio muxed); bug fix: output dirs are created **before** `cv2.VideoWriter` (silent no-write otherwise); pytest `test_align_video.py` | production | **RETENU** | Frame re-timing via CTW path, monotonic indices clamped to video bounds. |
| Composite EMA/MRI render + soundtrack | `usc_tools/render/video_ema_irm.py` | 3 sequences rendered (F1 001_005, 006_010, F5 346_350); pytest `test_render_composite.py` | production | **RETENU** | Flagship demo: SPARC+CTW, EMA/PCA/ellipse panel, dots on mirrored MRI, ×4 slowdown, normalized audio, ffmpeg AAC 44100 stereo mux. |
| Head auto-registration (phase correlation) | part of `video_ema_irm.py` | registration confidences 0.93–0.99 on 3 sequences | production | **RETENU** | Absorbs inter-session head translation before dot overlay. |
| EMA dot placement recipe on mirrored MRI | part of `video_ema_irm.py` | calibrated scale/offset sets, audit A2 (3.04 px/mm on 600-px panel) | production | **RETENU** | Historical `plot2irm.py` recipe, now embedded and calibrated. |
| MFCC video warping (DTW + silence weighting) | `usc_tools/warp/wrapvideo.py` | demo c; pytest `test_warp_video.py` | production | **RETENU** | Audio-driven video re-timing independent of SPARC. |
| EMA→ellipse/polar conversion + animation | `usc_tools/polar/ema2polar.py` | demo e (GIF, phoneme labels); pytest `test_polar.py` | production | **RETENU** | SVD 3-point method, CLI `--stride/--fps`. |
| Tongue matrix at vowel mid-points | `usc_tools/polar/cumlangue.py` | mini-run 2026-11-19: `langue_matrix.npy` (7, 5) on 1 sentence (5 vowels); (7, ~2300) on full corpus; pytest `test_polar.py` | production | **RETENU** | Feeds icalangue/polar studies; tiny and robust. |
| USC-TIMIT readers (.mat/.trans) | `usc_tools/io/readmat.py`, `readtrans.py` | pytest `test_readers.py` 4/4 (FS ≈ 100.08 Hz, channel names) | production | **RETENU** | Foundation of every pipeline. |
| AVI audio extraction (avi_withaudio → wav2) | `usc_tools/io/extractavi2wav.py` | mini-run 2026-11-19: 1 wav, 20 kHz mono, ffmpeg; pytest `test_io.py` | production | **RETENU** | Required by CTW pipelines (MRI-session audio). |
| Aligned-EMA quality estimation (corr per channel, sign-flip) | `usc_tools/align/batch_estimEMA.py` | checks echoed by `video_ema_irm.py --limit` diagnostics (logic reviewed) | production | **RETENU** | Quality gate of the align module. |
| Effective dimensionality (5 estimators) | `usc_tools/analysis/EffectiveDim.py` | headless run on corpus .mat; pytest `test_analysis.py` | production | **RETENU** | SVD ratio, corr dim, entropy, MLE, participation ratio. |
| Oscillation-artefact validation battery (13 tests) | `usc_tools/analysis/DetectHoarseShoes.py` | headless run; report keys `global_score`/`score`; pytest `test_analysis.py` | production | **RETENU** | White-noise control, phase randomisation, IAAFT surrogates. |
| Cross-session DTW diagnostics (best-channel corr) | `experimental/run_inversion_dtw.py` | mini-run 2026-11-19: 1 pair OK — `*_aligned.npy/.csv` + `*_dtw_path.npy` (1143 pts, ref 0–918 / tar 0–952), per-dim correlations printed | prototype | **CONFINÉ** | Diagnostics largely echoed by `batch_estimEMA`/`video_ema_irm --limit`; heavy (2 SPARC calls/pair, `N=1` hardcoded). |
| Windowed dynamic correlations + dim. | `experimental/batch_dynacorr.py` | mini-run 2026-11-19: .mat mode OK (`EMAcor2/*.npy`, window 25); SPARC modes orphaned (inputs `SPARCema/`, `SPARCdtw2/` produced by no kept script) | prototype | **CONFINÉ** | Overlaps `EffectiveDim`; SPARC-dependent modes reference the dropped `comparema` chain. |
| Receptive-field contour reconstruction | `experimental/ema_fields.py` | audit AUDIT_PROJECTION_EMA_IRM.md §5: metrics OK (jerk −64…−71 %), visual quality insufficient | experimental | **CONFINÉ** | Study prototype, not wired into the renderer. |
| Mask + Maeda overlay on aligned videos | `experimental/batch_2mask.py` | review: inputs `ARTIP3/*.npy` produced by no script in the repo → cannot run end-to-end | prototype | **CONFINÉ** | Orphan dependency; assets `mask_680x680.png`, `param6.json` kept beside it. |
| Historical EMA-on-MRI overlay recipes | `experimental/plot2irm.py` | review: consumes `EMA2IRMdtw/*_slow_EMA2IRM.mp4` (no producer in repo); its calibrated recipe (scale/offset, silence dimming) is embedded in `video_ema_irm.py` | prototype | **CONFINÉ** | Recipe reference only. |
| Robust CTW application helpers | `experimental/CTWimprove.py` | review: not imported anywhere; the validated variants are inlined in `batch_ctw2video.py` / `video_ema_irm.py` | prototype | **CONFINÉ** | Reference implementations (dedup, monotonicity, smoothing). |
| Apply saved DTW path to one MRI video | *(deleted)* `realign/apply_dtw_video.py` | mini-run 2026-11-19: OK — 477→459 frames (ratio 0.964), same output length as the CTW variant; needs a manually staged `.avi` in `outputs/inversion/` | prototype | **ABANDONNÉ** | Works, but fully superseded by `batch_ctw2video.py` (CTW, batch, tested) — identical 459-frame re-timing. |
| Ref-vs-SPARC EMA comparison batch | `realign/comparema.py` | review: whole-corpus loop without limit, dead commented blocks, `plt.show()` inside batch loop, path-inversion comment "left by inadvertence" | experimental | **ABANDONNÉ** | Superseded by `batch_ctw2ema.py` + `batch_estimEMA.py` which produce the same `.npy` trees with tested code. |
| Animated EMA figures + slowed audio (batch) | `realign/animelaudio.py` | review: ancestor of `video_ema_irm.py` | prototype | **ABANDONNÉ** | Fully superseded by the composite renderer. |
| Chroma-DTW video warp (ffmpeg minterpolate) | `ema2polar/warp_video_to_audio.py` | review: ffmpeg probe broken; superseded by `wrapvideo.py` (MFCC, OpenCV) | experimental | **ABANDONNÉ** | Never produced a validated output here. |
| Corpus scatter plots + triplet selection | `experimental/plotmat.py` | mini-run 2026-11-19: crash at `plotmat.py:483` — call passes 3 masks to `find_triplet_extrema_balanced(all_data, mask)` (KMeans receives a mask as `random_state`) | experimental | **CONFINÉ** | Notebook-style script, call-site bug documented. |
| Phase analysis of polar coordinates | `experimental/plotphase.py` | mini-run 2026-11-19: LDA fails below ~2 members/class ("Classes with too few members: ['a','u']") — corpus-scale data required | prototype | **CONFINÉ** | Not runnable on test data alone. |
| Slow-motion MRI + time-stretched audio | `usc_tools/warp/slowirm.py` | mini-run 2026-11-19: video OK (442→1765 frames ×4); audio dub expects a pre-existing `audio_ralenti.wav` | prototype | **RETENU** (video core) | Kept in warp/ for its validated OpenCV interpolation core. |
| Side-by-side video montage | `usc_tools/warp/sidebyside.py` | mini-run 2026-11-19: montage OK (3530 frames); audio mux needs inputs with an audio track | prototype | **RETENU** | Simple OpenCV utility. |
| EMA segment + audio extraction | `usc_tools/warp/extractframes.py` | mini-run 2026-11-19: `.npy` (15 frames) + `.wav` (0.15 s) | prototype | **RETENU** | Small sampling helper. |
| Maeda/VLAM articulatory synthesis | `experimental/synth/` | smoke (interactive) | experimental | **CONFINÉ** | Research toys; not part of the validated chain. |
| MOCHA readers / EMA vocoding | `experimental/readema.py`, `vocema.py`, `BSpca.py` | review: corpus not shipped | experimental | **CONFINÉ** | Cannot be exercised without MOCHA data. |
| Symbolic R²→ℂ study, ellipse drawing | `experimental/projectR2C.py`, `drawellipse.py` | review: standalone studies | experimental | **CONFINÉ** | Study material. |
| Interactive 3D views (EMA/MRI/VLAM) | `experimental/View3DMRIema.py`, `View3DEMAsimplified.py`, `Ref3Dchoice.py` | smoke (GUI, documented in demos/demo_d_view3d.md) | prototype | **CONFINÉ** | GUI tools, kept out of CI. |
| Causal dimensionality | `experimental/CausalDim.py` | smoke | prototype | **CONFINÉ** | Overlaps `EffectiveDim` (retained). |
| ICA of tongue matrix, click UI, IRM association, mp4 conversion | `experimental/icalangue.py`, `compact.py`, `associerIRM.py`, `convert2mp4.py` | smoke | prototype | **CONFINÉ** | Utilities downstream of confined techniques. |
| Audio remix on aligned video | `experimental/remixref.py` | mini-run 2026-11-19: MP4+audio exported on the DTW chain output | prototype | **CONFINÉ** | ffmpeg mux identical to the one embedded in `batch_ctw2video.py`; kept for the confined inversion chain. |
| Video/DTW duration diagnostics | `experimental/verifdur.py` | mini-run 2026-11-19: DTW-path analysis OK (1143 pts, ref 0–918 / tar 0–952); expected video filenames stale (`*_arcresample.avi`) | prototype | **CONFINÉ** | Diagnostic of the confined inversion chain. |

## Mini-run log (2026-11-19, sentence F1 001_005, corpus root emulated from `tests/`)

- `extractavi2wav`: wav2 = usctimit_mri_f1_001_005.wav (20 kHz mono) — OK.
- `batch_dynacorr`: `EMAcor2/usctimit_ema_f1_001_005_25.npy` (correlations +
  dimensionality, window 25) — OK; SPARC modes: 0 input file (orphan dirs).
- `batch_ctw2video`: SPARC ×2 → CTW → AVI 459 frames @ 25 fps + MP4 with
  EMA-session audio — OK (after the mkdir-before-VideoWriter fix).
- `run_inversion_dtw`: aligned `.npy`/`.csv` + DTW path 1143 pts
  (ref 0–918 / tar 0–952), per-dim correlations — OK.
- `apply_dtw_video` (since deleted): 477→459 frames, ratio 0.964 — OK.
- `remixref`: `*_aligned_final_with_audio.mp4` — OK.
- `verifdur`: path analysis OK; stale video filename expectations.
- `plotmat`: crash (masked-KMeans call-site bug). `plotphase`: LDA class
  size. `slowirm`/`sidebyside`: video core OK, audio paths noted.

Note on paths: RETENU rows point to their final `usc_tools/` location
(operation 2 restructure); CONFINÉ rows to `experimental/`.
