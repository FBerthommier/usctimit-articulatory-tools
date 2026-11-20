# Step-by-step demos

Five independent demonstrations, runnable **without the USC-TIMIT corpus**
(using `tests/` only), following the pipeline order:

| Demo | Command | Illustrated step | Outputs |
|---|---|---|---|
| (a) | `python demo_a_sparc_inversion.py` | SPARC extraction (WavLM) + wav→EMA inversion | `outputs/demo_a/`: 12-channel `.npy` @ 50 Hz + figure |
| (b) | `python demo_b_dtw_ctw.py --tests` | DTW (dtw-python) / CTW (tslearn) between the EMA and MRI sessions, applied to the reference `.mat` | `outputs/demo_b/`: realigned EMA, DTW path, correlations + figure |
| (c) | `python demo_c_video_realign.py` | time warping of an MRI video onto the EMA audio | `outputs/demo_c/`: realigned `.avi` video |
| (d) | `demo_d_view3d.md` (to read) | interactive 3D views EMA/MRI/VLAM (confined tools) | matplotlib window (needs upstream data or the corpus) |
| (e) | `python demo_e_ema2polar.py` | EMA → ellipses → polar coordinates (ema2polar) | `outputs/demo_e/`: animated GIF per sensor |
| (f) | `python ../usc_tools/render/video_ema_irm.py` | composite EMA/MRI video: CTW MRI→EMA (SPARC), PCA/ellipse + MRI projection, ×4 slow-down, MP4 with soundtrack | `outputs/video_ema_irm/<stem>/`: MP4 + AVI + CTW path |

## Requirements

- (a) and (b): `torch>=2.6`, `transformers`,
  `models/wavlm_large-9_cut-10_mngu_linear.pkl` (see `../models/README.md`);
  the first call downloads WavLM from the Hugging Face Hub.
- (c): `ffmpeg` in the `PATH` (or `$FFMPEG_PATH`), `librosa`.
- (e): `matplotlib` (PillowWriter).
- All: run from this `demos/` folder or from the repository root (paths
  are resolved relative to the repository).

## Menu mode (file pickers)

Demo (b) launched **without any argument** opens file pickers
(`usc_tools/gui.py`, tkinter) instead of running the committed test
sentence: pick the EMA-session wav, the MRI-session wav, the measured
`.mat`, and an output folder (Cancel = `outputs/demo_b`). `--tests`
(or explicit `--ref-wav/--tar-wav/--mat/--out-dir`) keeps the scripted
behaviour for automation.

## Full-pipeline equivalents

Each demo is the single-sentence version of a production script:

| Demo | Full scripts |
|---|---|
| (a) | `usc_tools/align/batch_dtw2ema.py`, `usc_tools/align/batch_ctw2ema.py` (inversion included) |
| (b) | `usc_tools/align/batch_dtw2ema.py`, `usc_tools/align/batch_ctw2ema.py`, `usc_tools/align/batch_estimEMA.py` |
| (c) | `usc_tools/warp/wrapvideo.py`; full MRI pipeline: `usc_tools/align/batch_ctw2video.py` |
| (d) | analyses: `usc_tools/analysis/*`; interactive views (confined): `experimental/*` |
| (e) | `usc_tools/polar/ema2polar.py`, `usc_tools/polar/cumlangue.py` |

Those scripts process the entire corpus:
`--usc-timit-root /path/OneDrive_1_16-06-2025 --speaker F1`.
