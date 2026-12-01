# Packaging report — usctimit-articulatory-tools

Historical record (2026-10-21; paths below are pre-restructure, see
MIGRATION.md §6 for the current layout). Sources:
`<SPARC-working-copy>\Speech-Articulatory-Coding-main\` ("SPARC" below) and
`<Ema2polar-working-copy>\` + `<Ema2polar-working-copy>\USC-TIMIT\`
("Ema2polar"). Copy made by a reproducible build script (`build_repo.py`,
98 files), followed by path cleanup and the addition of `common/`,
`demos/`, docs, tests, CI.

## 1. Files retained (49 scripts + assets)

### sparc/ — upstream intact (MIT, Berkeley Speech Group)
sparc/{block,generator,inversion,sparc,speech,spk_encoder,src_extractor,__init__}.py,
scripts/{encode_audio.py, extract_librittsr.sh}, configs/*.yaml,
models/*.yaml, notebooks/demo.ipynb, setup.py, requirements-minimal.txt,
README.md, images/articulatory_coding.png, sample_audio/*.wav.
**Excluded from the source zone**: `inversion_sau.py`, `sparc_sau.py`,
`spk_encoder_sau.py`, `src_extractor-sau.py` (local backups of upstream
files).

### realign/ (15)
`batch_ctw2ema`, `batch_dtw2ema`, `batch_estimEMA`, `apply_dtw_video`
(ex-7), `batch_ctw2video` (ex-4), `run_inversion_dtw` (ex-11),
`batch_2mask` (ex-2), `plot2irm` (ex-5), `comparema` (ex-8b),
`batch_dynacorr` (ex-3), `animelaudio` (ex-8); ref/: `CTWimprove`,
`remixref`, `verifdur` (ex-3), `extractavi2wav` (ex-2).
Assets: `mask_680x680.png`, `param6.json`, `pca_objects_f1.json`.

### view3d/ (6)
`View3DEMAsimplified` (ex-6), `View3DMRIema` (ex-4), `EffectiveDim` (ex-2),
`CausalDim` (ex-4), `DetectHoarseShoes` (ex-7), `Ref3Dchoice`.

### ema2polar/ (20 + 2 JSON)
`ema2polar` (ex-3g), `drawellipse` (ex-6), `projectR2C` (ex-2), `readema`
(ex-8), `readmat` (ex-4), `readtrans` (ex-3), `plotmat` (ex-12),
`plotphase` (ex-6), `compact` (ex-4), `cumlangue` (ex-2), `icalangue`
(ex-3), `associerIRM` (ex-6), `warp_video_to_audio`, `wrapvideo` (ex-9),
`slowirm` (ex-3), `sidebyside` (ex-4), `convert2mp4`, `vocema`,
`extractframes` (ex-2), `BSpca`.
Assets: `ellipse_clicks.json`, `ellipse_clicks_tng2.json`.
NB: `readema.py` and `vocema.py` read the **MOCHA** corpus (out of scope,
not included); kept as utilities with `--mocha-dir`.

### synth/ (5)
`synthSYL` (SPARC root), Maeda/`synthSYLVcourtes` (ex-3, final 04/2026
revision of the synthSYL* family), Maeda/`VLAMvidmaker` (ex-2),
Maeda/`VLAMmetrics` (ex-5), Maeda/`superpose` (ex-2).

### tests/ (~9.4 MB committed)
F1/F5 EMA+MRI wavs (`usctimit_{ema,mri}_{f1,f5}_001_005.wav`,
`f1_036_040`), `usctimit_ema_f1_001_005.{mat,trans}` (+
`usctimit_ema_f5_001_005.mat`), `usctimit_mri_f1_001_005.avi` (100 KB) and
`usctimit_mri_f1_001_005_withaudio.avi` (6.9 MB — demo c input), existing
figures (ema-mri-alignement*.png, emasynt*.png,
usctimit_mri_f1_046_050_compare_ctw.png), `sample1/2.wav`, `001.wav`,
`001-synth.wav`, `test_readers.py`.

### New additions
`common/usc.py` (EMA 12→9 constants: TTx,TTy,TDx,TDy,TBx,TBy,JAW,LP,LA with
JAW=‖LIx,LIy‖, LP=(ULx+LLx)/2, LA=‖UL−LL‖; FS_EMA_USC=100.08 Hz,
FS_EMA_SPARC=50 Hz, FS_VIDEO_MRI=25 Hz; USCTIMIT_ROOT/FFMPEG_PATH/
OUTPUTS_DIR resolution), `demos/` (a–e), `README.md`, `requirements.txt`,
`.gitignore`, `models/README.md`, `LICENSE`, `MIGRATION.md`, GitHub
Actions CI (compileall + reader pytest + ruff E9,F).

## 2. Files excluded (with reason)

| Category | Examples | Reason |
|---|---|---|
| Full jPCA block | `JpcaBasic*.py` (5), `jPCAfeed*.py` (3), `jPCATestboucle*.py` (9), `ijPCABasic*.py` (5), `jpca_results_corriges.npz`, `jpca_*.png`, `Comp-jPCA*.png`, `jPCAtrajectories*.png` | explicit scope directive |
| Numbered intermediate versions (~150 files) | `comparema` 1–8a, `View3DEMA` 2–6b, `View3DEMAsimplified` 1–5, `View3DMRIema` 1–3b, `run_inversion_dtw` 1–10 + dummy/sau, `plotmat` 1–11, `wrapvideo` 1–8, `associerIRM` 1–5, `drawellipse` 1–5, `readema` 1–7, `readmat` 1–3, `readtrans` 1–2, `compact` 1–3, `plotphase` 1–5, `cumlangue` 1, `icalangue` 1–2, `slowirm` 1–2, `sidebyside` 1–3, `batch_ctw2video` 1–3, `apply_dtw_video` 1–6, `plot2irm` 1–4, `batch_dynacorr` 1–2 + `dynacorr*`, `batch_2mask` 1, `animelaudio` 1–7, `verifdur` 1–2, `extractavi2wav` 1, `ema2polar` 1–4 + 3–3f, `synthSYLVcourtes` 1–2, `VLAMmetrics` 1–4, `VLAMvidmaker` 1, `Maeda/VLAMaudmaker`, `VLAMgifmaker2`, obsolete `synthSYLVcourtes*`, `batch_ctwinv2ROI*` (7), `batch_compare2ctwROI*`, `analyzeParam*`, `batch2param*`, `make6P*`, `Checkcorr*`, `analyseCorr*`, `visu*`, `isomix`, `riemann`, `LspEMA`, `MfccEMA`, `testcorr7`, `testson`, `click*`, `addAtoV`, `convert_video_dtw`, `batch_dtw2video`, `batch_plot2irm`, `batchrealign`, `associerIRMbatch`, `anim6ellipse`, `animellipse`, `addAudio2ellipse`, `createjson`, `testphase`, `testellipse3pt` | only the final version of each family is retained |
| Throwaway prototypes | `gauss2polar.py`, `trialsvd.py`, `essaiclick.py`, `drawmatlab.py`, `vocemaclick.py`, `run_inversion_dummy.py`, `run_inversion_sau.py`, `dummy_linear_model.pkl`, `rgr_obs)` folder (stray parenthesis), `warp_video_to_audio..py` (double extension) | disposable or editor accidents |
| Regenerable heavy binaries | `Speech-Articulatory-Coding-main.zip`, `vs_BuildTools.zip`, `__pycache__`, `.pytest_cache`, `*.egg-info`, output videos (`video_comparative_final_stereo.avi` 980 MB, `SVD_Deff\Test_OhmanK3\` ~88 MB, `essai*.mp4`, `output*.avi/mp4`, `audio_video*.mp4`, `12secondes.avi`, `Ohman.avi`, `vlm_output*`, overlays), root intermediate `.npy` (ema_segments*, corr*, Ohman*, usctimit_*_ctw_aligned...), `files/librittsr/train.txt` (43 MB), `Kasper\` (~200 MB), root `.pth`/`scaler_*.pkl` checkpoints | regenerable or private; regeneration commands documented (demos/README.md) |
| Versioned models | `model_english_1500k.ckpt` (66 MB), `wavlm_large-9_cut-10_mngu_linear.pkl` | downloadable (models/README.md, HF `cheoljun95/Speech-Articulatory-Coding`); gitignored `models/*.ckpt|*.pkl` |
| Corpora / out-of-scope projects | `Ema2polar\MOCHA\` (+ `mocha-timit.txt`), `Ema2polar\PB\`, `D:\USC-TIMIT\OneDrive_1_16-06-2025.zip` (14.2 GB), extracted corpus (8.3 GB) | explicit directive; the corpus stays local, pointed to by `$USCTIMIT_ROOT` |
| Miscellaneous | `F1cut\` (9.3 MB, derived cuts of corpus wavs), `alvocbase/` (not found), `F01_B01_S01_R01_F.mov` (corrupted: "moov atom not found"), non-pipeline working figures (BSextract*.png, Triangle*, phase-distrib*, XY-separation*, jpca_*...), USC-TIMIT GIFs/videos | regenerable, non-existent or invalid |

## 3. Tests performed (2026-10-21, Python 3.14.7, Windows)

| Test | Result |
|---|---|
| `python -m compileall` on the 58 .py files of the repository | ✅ 0 errors |
| `pytest tests/test_readers.py` | ✅ 4/4 (constants, ema12_to_9, .mat reading 100.08 Hz, .trans) |
| Demo a — SPARC + inversion | ✅ (919×12 @ 50 Hz over 18.4 s; figure + .npy) |
| Demo b — DTW/CTW + .mat realignment | ✅ (DTW r̄=0.663; CTW 1141 pts; .mat 1831→1898 frames; per-sensor \|r\|=0.44–0.79) |
| Demo c — MRI video warping (wrapvideo) | ✅ (MFCC DTW 1643×1586; 442→427 frames; final .avi with EMA audio) |
| Demo e — ema2polar + GIF | ✅ (14 MB GIF at --stride 10; 104 MB full resolution — option added) |
| `view3d/EffectiveDim.py --mat tests/...` | ✅ headless (1831×12; ranking of the 5 methods) |
| `view3d/DetectHoarseShoes.py --mat tests/...` | ✅ headless (full 13-test report — strict verdict by design) |
| `realign/batch_dtw2ema.py --limit 1` (real corpus via `$USCTIMIT_ROOT`) | ✅ (92 pairs detected; output `outputs/video/F1/EMA/usctimit_ema_f1_001_005.npy`) |
| `realign/batch_ctw2ema.py --limit 1` (idem) | ✅ (tslearn CTW path) |
| Interactive view3d, synth/, batch video chains | not executed at the time: interactive (GUI/sound) or requiring full-corpus upstream outputs; compilation + paths checked |

## 4. Viability analysis

- **End-to-end functional**: SPARC extraction → inversion → DTW/CTW →
  .mat/video realignment → polar conversion/GIF, standalone (tests/) as
  well as full-corpus mode (`--usc-timit-root`).
- **Reference vs SPARC correlations**: \|r\| = 0.44–0.79 per axis
  depending on the sensor (demo b). The x axes are systematically
  *negative*: x-axis inversion between the SPARC frame (MNGU style) and
  the USC-TIMIT (MRI) frame — once normalized, the correspondence is good
  (JAW \|r\|≈0.79).
- **API compatibilities fixed along the way**: dtw-python (object instead
  of tuple — `batch_dtw2ema`, `batch_ctw2ema`), numpy 2 (`np.ptp`),
  moviepy<2 (`moviepy.editor`), invalid ffmpeg probe of
  `warp_video_to_audio.py` (`ffmpeg -i` without output, exit 1) — demo c
  uses the proven warper `wrapvideo.py` (OpenCV).
- **Watch points**:
  - the inversion pickle comes from scikit-learn 1.1.2
    (InconsistentVersionWarning on 1.9): observed working, but pinning
    `scikit-learn` or regenerating the pickle would be safer;
  - `moviepy==1.0.3` pulls `decorator<5` in conflict with recent librosa
    (observed without functional impact at the time); note (2026-11-19):
    with decorator 5.x on Python 3.14 `write_videofile` breaks — the kept
    scripts now mux through ffmpeg directly;
  - `batch_estimEMA.py` & co. process the whole corpus (no inherited
    `--limit`) — plan time or override the input folders;
  - WavLM (~1.2 GB) is downloaded on the first SPARC call from the HF Hub;
  - `DetectHoarseShoes.py` returns an "INVALID" verdict even on real data:
    the 13-test battery is deliberately strict (veto); it is a diagnostic
    tool, not a pipeline gate.

## 5. Regeneration commands for the excluded heavy files

- Aligned `.npy` (`usctimit_*_ctw_aligned.npy`, `outputs/video/.../EMA/*.npy`):
  `python usc_tools/align/batch_ctw2ema.py --speaker F1 --limit N` (or
  `batch_dtw2ema.py`).
- Re-timed videos: `python usc_tools/align/batch_ctw2video.py --speaker F1 ...`.
- Warped videos: `python usc_tools/warp/wrapvideo.py --input-video ... --ref-audio ...`.
- VLAM model videos: `python experimental/synth/Maeda/VLAMvidmaker.py params.npy`.
- jPCA figures: not migrated (out of scope).
