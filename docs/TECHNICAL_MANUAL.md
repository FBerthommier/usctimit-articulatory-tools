# Technical manual — usctimit-articulatory-tools

Reference documentation for the validated toolkit: architecture, data
formats, algorithms, complete CLI and importable-API reference, known
pitfalls, measured performance and compatibility. Every command quoted
below was executed on the committed `tests/` data (Python 3.14, Windows,
torch 2.14 CPU) unless stated otherwise; the numbers shown are the real
outputs of those runs.

Companion documents: [TUTORIAL.md](TUTORIAL.md) (step-by-step learning
path), [../TECHNIQUES.md](../TECHNIQUES.md) (decision record),
[../PROGRAMS.md](../PROGRAMS.md) (program catalog).

---

## 1. Architecture

Seven modules under `usc_tools/`, one capability each, plus shared
constants in `common/usc.py`. Data flow:

```
               ┌─────────────────────────────────────────────────────────┐
 audio (.wav) ─┤  SPARC (WavLM)  →  estimated EMA, 12 channels @ 50 Hz    │
               │  usc_tools/inversion/   (vendored sparc/, MIT)           │
               └───────┬─────────────────────────────────────────────────┘
                       │
               ┌───────▼─────────────────────────────────────────────────┐
               │  Inter-session realignment DTW / CTW                     │
               │  EMA-session wav ↔ MRI-session wav → measured EMA (.mat) │
               │  and 25 Hz MRI video frames                              │
               │  usc_tools/align/                                         │
               └───────┬───────────────────────────┬─────────────────────┘
                       │                           │
            ┌──────────▼──────────┐     ┌──────────▼──────────────────────┐
            │ composite EMA/MRI   │     │ MFCC video warping, slow-mo     │
            │ video + soundtrack  │     │ usc_tools/warp/                 │
            │ usc_tools/render/   │     └─────────────────────────────────┘
            └─────────────────────┘
                       │
     ┌─────────────────┼───────────────────┐
     ▼                 ▼                   ▼
 ellipses/polar   dimensionality &    readers .mat/.trans/.ema
 usc_tools/polar/ oscillation tests   usc_tools/io/
                  usc_tools/analysis/
```

Design rules (from the v0.1 consolidation):

- every kept technique is covered by an automated test in `tests/`
  (17 tests; SPARC-dependent ones carry the `slow` marker);
- `sparc/` is vendored **unmodified** (upstream MIT);
- outputs always go under `outputs/` (gitignored), never into the corpus;
- paths resolve CLI argument > environment variable > default
  (`common/usc.py`).

## 2. Data formats

### 2.1 USC-TIMIT EMA `.mat`

MATLAB v5 file with one struct array per file (key = the first
non-`__` variable, typically `EMA`), one element per channel:

| Field | Content |
|---|---|
| `NAME` | channel name: `TT, TD, TB, JAW, UL, LL` (sensors, each `(N, 2)` in mm) + `AUDIO` |
| `SRATE` | sampling rate ≈ **100.08 Hz** (read from each file; constant per corpus) |
| `SIGNAL` | `(N, 2)` sensor track (x, y); `AUDIO` carries the soundtrack |

Sentence file = **5 sentences**: a stem such as `001_005` covers
sentences 001–005 (≈920 SPARC frames, ≈1831 native frames). The unit of
every pipeline is the file.

### 2.2 Phonetic `.trans`

CSV, one row per phone: `start_seconds, end_seconds, ARPABET_phone`
(e.g. `1.240,1.340,IY`). Silence labels: `sil`, `sp`.

### 2.3 Audio and video

| Kind | Path (under corpus root) | Rate | Notes |
|---|---|---|---|
| EMA-session wav | `EMA/Data/<spk>/wav/` | 20 kHz | reference audio |
| measured EMA | `EMA/Data/<spk>/mat/` | ≈100.08 Hz | the `.mat` above |
| MRI-session wav | `MRI/Data/<spk>/wav/` | 20 kHz | |
| MRI audio (extracted) | `MRI/Data/<spk>/wav2/` | 20 kHz mono | produced by `io/extractavi2wav.py`, required by `batch_ctw2video` |
| MRI video | `MRI/Data/<spk>/avi_25Hz/` | **25 fps** | the only video usable by the pipelines |
| MRI video (with audio) | `MRI/Data/<spk>/avi_withaudio/` | **23.18 fps** | never render from these — header fps is wrong for re-timing |

### 2.4 SPARC and aligned-EMA `.npy`

- **SPARC inversion cache** (e.g. `outputs/features/*.npy`): plain
  `(L, 12)` float array at 50 Hz, channel order
  `TDX,TDY,TBX,TBY,TTX,TTY,LIX,LIY,ULX,ULY,LLX,LLY`
  (`common/usc.py::SPARC_EMA_CHANNELS_12`).
- **Aligned measured EMA** (`outputs/video/<spk>[ctw]/EMA/*.npy`):
  pickled dict from `batch_dtw2ema`/`batch_ctw2ema`
  (`save_ema_npy`): `{'ema_blocks': {sensor: (N,2)}, 'metadata': {...},
  'sensor_order': [...], 'format_version': '1.0', 'timestamp': ...}` —
  load with `np.load(path, allow_pickle=True).item()`.
- **ESTIM quality tree** (`outputs/video/<spk>ctw/ESTIM/*.npy`):
  dict `{sensor: (N,2)}` at 100 Hz from `batch_estimEMA`.
- **Committed fixtures** (`tests/fixtures/sparc_{ref,tar}_ema.npy`):
  SPARC outputs of the EMA (919, 12) and MRI (953, 12) sessions of
  sentence F1 `001_005` — let the alignment core be tested without
  torch. The render test seeds its SPARC caches from these (see §7).

## 3. Algorithms

### 3.1 SPARC inversion (wav → EMA)

Upstream **SPARC** — *Coding Speech through Vocal Tract Kinematics*
([arXiv:2406.12998](https://arxiv.org/abs/2406.12998)), Berkeley Speech
Group, MIT — vendored in `sparc/`. Two stages: a **WavLM** speech
representation (transformer features, ~1.2 GB downloaded from the
Hugging Face Hub on first use) followed by the shipped **linear
inversion** model (`models/wavlm_large-9_cut-10_mngu_linear.pkl`,
110 KB, sklearn `LinearRegression` pickled with sklearn 1.1.2) mapping
WavLM features to 12 EMA channels at 50 Hz.

`usc_tools/inversion/api.py::sparc_inversion(wav, cache, device)` wraps
both stages with `.npy` caching (second call < 1 s) and lazy torch
imports. Measured on the committed sentence (CPU):
`(919, 12)` @ 50 Hz for an 18.4 s wav.

### 3.2 Inter-session realignment (DTW / CTW)

Problem: the EMA and MRI sessions of USC-TIMIT are **separate
recordings** of the same 5-sentence block; durations differ (919 vs 953
SPARC frames here) and the speaker drifts within the block. The
pipelines estimate both trajectories with SPARC (same 50 Hz grid),
compute a warping path between them, and apply that path to the
*measured* data (.mat or 25 Hz video).

- **DTW** (`batch_dtw2ema`, `dtw-python`): univariate DTW per channel;
  the path retained is the one from the channel with the best mean
  correlation after warping (`best_dtw_iterative`). The dtw-python API
  returns an object — use `alignment.index1/index2`, not a tuple.
- **CTW** (`batch_ctw2ema`, `batch_ctw2video`, tslearn `ctw_path`):
  multichannel alignment; robust to a channel-axis sign flip, best
  performer on this corpus.
- **Path → EMA** (both `batch_*2ema`): arc-length resampling of the
  path (`resample_dtw_path`) to `n_mat * (ref_span / tar_span)` points,
  min–max scaling to the .mat index range, rounding + clipping, then
  row-gather `sig[indices, :]` per sensor; saved as aligned `.npy`
  (§2.4).
- **Path → video** (`batch_ctw2video`): z-score per channel, decimation
  ×2 (50→25 Hz grid), `apply_ctw_alignment('source_to_target')` — per
  source frame the mean target index, linearly interpolated and rounded
  — then `np.clip(indices, 0, n_frames-1)` and frame gather; writes
  XVID AVI at the source fps, muxes the EMA-session wav with ffmpeg
  (H.264 + AAC). Output dirs are created **before** `cv2.VideoWriter`
  opens (it silently writes nothing otherwise).
- **Reusable core** `usc_tools/align/ctw.py`:
  `ctw_ref_to_tar(ref, tar)` → per-ref-frame float target index (mean
  target index per source frame + monotone interpolation + clip), and
  `test_alignment(ref, tar, ref2tar)` → prints the absorbed offset
  (deviation from identity at start/end) and the 12-channel
  correlations (|r| mean/max/min, count of negatively correlated
  channels whose axes are opposed), returns mean |r|.

Reference diagnostics on sentence F1 001_005 (committed fixtures /
composite renderer):

```
[test] inter-session shift absorbed by the CTW: start +0 fr. (+0.00 s),
       end +34 fr. (+0.68 s), mean deviation from no-realignment 46.0 fr.
[test] correlations ref EMA vs warped MRI (12 channels, |r|):
       mean 0.762, max 0.843, min 0.672 ; inverted channels: 0/12
```

Corpus-level reference: mean |r| = **0.77**, max **0.85** (measured
.mat vs warped MRI session).

![Reference result: measured EMA vs warped-MRI session, sentence F1 001_005](images/ema_mri_alignement_001_005.png)

*Reference alignment figure (kept historical output, downscaled copy;
original in `tests/ema-mri-alignement001-005.png`).*

### 3.3 MFCC video warping (`warp/wrapvideo.py`)

Audio-driven re-timing independent of SPARC: DTW between **MFCC**
sequences (librosa, 60 coefficients) of the source-video audio and a
reference wav, with **silence-aware weighting**: RMS silence masks
(`top_db=25`, short silences < 0.1 s filtered), then a penalty matrix —
matched silences weighted (`MATCHED_WEIGHT`), silence/speech
mismatches penalized (`MISMATCH_PENALTY`, half penalty one-way), long
reference silences boosted (`LONG_SILENCE_BONUS`) — before the DP.
Frame re-timing with OpenCV, final audio mux through **ffmpeg directly**
(moviepy `write_videofile` is broken on Python 3.14, §7).
Measured on the committed files: source 442 frames @ 23.18 fps →
427 output frames for an 18.40 s reference.

### 3.4 EMA-on-MRI projection recipe (`render/recipe.py`)

The historical `plot2irm` calibration, embedded and unit-tested:

- `RECIPE_TONGUE = {sx: 3.5, sy: -2.70, ox: 1220, oy: 103}` (TT/TD/TB),
  `RECIPE_JAWLIP = {sx: 2.5, sy: -2.5, ox: 1200, oy: 100}`
  (JAW/UL/LL): `px = x_mm*sx + (ox-800)`, `py = y_mm*sy + oy` in the
  1400×600 composite (800-px figure + 600-px **x-mirrored** MRI panel).
  Physical scale: 2.9 mm/px → 3.04 px/mm on the 600-px panel (audit A2
  in `AUDIT_PROJECTION_EMA_IRM.md`).
- `estimate_head_shift(frames, ref_frames)`: **phase correlation**
  (`cv2.phaseCorrelate`, Hanning window) between mean mirrored gray
  frames; returns the panel-pixel translation + confidence. Measured
  confidences 0.93–0.99 across the three validated sequences.
- `draw_ema_on_frame()`: pellets attenuated — never erased — during
  silences (`--sil-brightness 0.25`), labels clamped inside the panel.

### 3.5 Ellipses / polar coordinates (`polar/ema2polar.py`)

Per sensor, three manually clicked anchor points (committed JSONs
`ellipse_clicks*.json`) define a reference ellipse via an **exact SVD
construction** (`build_transform_trunc`): barycenter, consistent
triangle orientation, whitening by `sqrt(2/3)·SVD`, rotation by
`π/3 − arg(first column)` to the canonical axis. Any tracked point is
mapped to `phase = atan2` in that frame and projected back onto the
unit ellipse — the animated GIF shows raw vs projected points with the
current phoneme. `LIP = midpoint(UL, LL)` and
`TNG = normalized(TD − TT)` are derived virtual sensors.

### 3.6 Tongue matrix at vowel mid-points (`polar/cumlangue.py`)

For each sentence file: parse the `.trans`, keep the mid-frame of each
`IY/AA/UW` vowel, gather the 6 tongue coordinates (TT/TB/TD x/y) and a
class row (i=1, a=2, u=3) → `langue_matrix.npy` of shape **(7, N)**
((7, 5) on a single 5-sentence file; (7, ~2300) on the full corpus).

### 3.7 Effective dimensionality (`analysis/EffectiveDim.py`)

Five estimators computed on sliding windows (default 25 samples = 250 ms
at 100 Hz) with per-method quality and robustness scores, plus a
structured-data and a white-noise control. Measured ranking on the
committed .mat:

```
1. Ratio SVD                 | Quality: 0.614 | Robustness: 0.922
2. Correlation dimension     | Quality: 0.503 | Robustness: 1.000
3. Shannon entropy           | Quality: 0.632 | Robustness: 0.198
4. Maximum Likelihood Estimation | Quality: 0.662 | Robustness: 0.000
5. Participation Ratio       | Quality: 0.588 | Robustness: 0.000
```

![Reference result: synthetic EMA dimensionality comparison](images/ema_synth_dim.png)

*Estimator comparison on synthetic control data (downscaled copy;
original `tests/emasynt2.png`).*

![Reference result: DTW vs CTW comparison on sentence F1 046_050](images/compare_ctw.png)

*DTW/CTW comparison figure (downscaled copy; original
`tests/usctimit_mri_f1_046_050_compare_ctw.png`).*

### 3.8 Oscillation-artefact battery (`analysis/DetectHoarseShoes.py`)

Ten named tests scored as **13 weighted criteria** (window 15 samples =
150 ms): white-noise control, constant-signal control, window
robustness (frequency + amplitude variability), spectral coherence,
frequency plausibility (0.2–10 Hz physiological range), phase
randomization, horseshoe effect, IAAFT surrogates, stationarity,
spectral SNR. Verdict logic: weighted score + 3 critical tests + **veto**
(`white_noise > 0.8`, `phase_randomization > 0.8`,
`critical_tests < 2/3`). The battery is deliberately strict — on real
EMA data expect low confidence (committed .mat: `global_score 0.100`,
4.0/13 weighted, verdict INVALID); it is a diagnostic, not a gate.

## 4. Constants (`common/usc.py`)

| Constant | Value | Meaning |
|---|---|---|
| `USC_EMA_SENSORS` | TT, TD, TB, JAW, UL, LL | .mat sensor order |
| `SPARC_EMA_CHANNELS_12` | TDX…LLY | SPARC output order @ 50 Hz |
| `EMA_CHANNELS_9` + `ema12_to_9()` | TTx,TTy,TDx,TDy,TBx,TBy,JAW,LP,LA | derived 9-param set (JAW = ‖JAW‖, LP = lip protrusion, LA = lip aperture) |
| `FS_EMA_USC` | 100.08 Hz | native .mat rate |
| `FS_EMA_SPARC` | 50 Hz | SPARC rate |
| `FS_VIDEO_MRI` | 25 Hz | `avi_25Hz` |
| `usc_dir(kind, speaker)` | — | corpus subfolder resolution (8 kinds) |
| `find_ffmpeg()` / `outputs_dir()` / `linear_model_path()` | — | CLI > env > default |

## 5. CLI reference

All scripts run from the repository root; `--usc-timit-root` defaults
to `$USCTIMIT_ROOT` then `<repo>/USC-TIMIT/OneDrive_1_16-06-2025`,
outputs go to `$OUTPUTS_DIR` or `<repo>/outputs`.

### io

- **`usc_tools/io/readmat.py [mat]`** — read a .mat, print channels,
  plot all tracks (matplotlib). Default: the committed test .mat.
- **`usc_tools/io/readtrans.py [trans]`** — print the phone timeline:

  ```
  IH from 1.000s to 1.030s
  AH from 1.120s to 1.190s
  IY from 1.240s to 1.340s  ...
  ```

- **`usc_tools/io/extractavi2wav.py --usc-timit-root R --speaker F1`**
  — ffmpeg extraction of every `avi_withaudio/*.avi` into `wav2/*.wav`
  (20 kHz mono). Output: `Extraction done. OK: 1 Failures: 0`.

### inversion

- **`usc_tools/inversion/api.py`** — importable only (§6).

### align

Shared options: `--usc-timit-root`, `--speaker` (F1), `--outputs-dir`,
`--device` (cpu), `--limit N` (single N-th pair, 1-based; all by
default). All require torch + models; MRI audio must exist in `wav2/`
first (`extractavi2wav`).

- **`batch_dtw2ema.py`** — DTW pipeline; outputs
  `outputs/video/<spk>/EMA/<stem>.npy` (aligned measured EMA, §2.4).
- **`batch_ctw2ema.py`** — CTW pipeline; outputs
  `outputs/video/<spk>ctw/EMA/<stem>.npy`; reference mean |r| 0.77.
- **`batch_ctw2video.py`** — CTW re-timing of the 25 Hz videos;
  outputs `outputs/video/<spk>ctw/{AVI,MP4}/<stem>.avi|.mp4` (MP4 =
  H.264 + EMA-session audio). Reads `wav2/`, never `avi_withaudio`.
- **`batch_estimEMA.py`** — per-channel correlation quality (sign-flip
  when r < 0), renormalized 100 Hz estimates in
  `outputs/video/<spk>ctw/ESTIM/<stem>.npy`.

### render

- **`usc_tools/render/video_ema_irm.py [--speaker F1] [--fname 001_005]
  [--slowdown 4] [--fps-out 25] [--usc-timit-root R] [--outputs-dir D]
  [--device cpu] [--ref-avi V] [--no-autoshift] [--dx/--dy-tongue F]
  [--dx/--dy-jawlip F] [--sil-brightness 0.25]
  [--normal-brightness 1.0]`** — flagship composite (tests/ data by
  default): SPARC ×2 → CTW → left panel EMA+PCA ellipses+phoneme, right
  panel pellets on the mirrored MRI, slowed normalized audio, MP4
  (libx264 + AAC 44100 stereo). Outputs under
  `outputs/video_ema_irm/<stem>/`: CTW path `.npy`, silent AVI, slowed
  wav, final MP4. Fast iteration: `--fps-out 100 --slowdown 1`.
  Windows one-liner: `make_video_ema_irm.bat [fname] [spk]`.

### polar

- **`ema2polar.py [--mat M] [--trans T] [--clicks JSON]
  [--out-gif G] [--stride 1] [--fps 100]`** — per-sensor ellipse/polar
  animation (`--stride 40 --fps 5` keeps GIFs under a few MB).
- **`cumlangue.py --usc-timit-root R [--speaker F5] [--n-max 460]`** —
  tongue matrix at vowel mid-points → `langue_matrix.npy` (7, N) in the
  working directory.

### analysis

- **`EffectiveDim.py [--mat M] [--usc-timit-root R] [--speaker F1]`**
  — 5-estimator comparison (§3.7).
- **`DetectHoarseShoes.py [--mat M] ...`** — 13-criterion oscillation
  battery (§3.8).

### warp

- **`wrapvideo.py --input-video V --ref-audio A --output-video O
  [--fps-out 23.18] [--no-open]`** — MFCC+silence warping (§3.3).
- **`slowirm.py --usc-timit-root R --speaker F1 --name f1_226_230
  [--output-avi interpolated_slowmotion.avi] [--slowdown 4]`** —
  linear ×N slow-motion (video core validated; audio dub expects a
  pre-existing `audio_ralenti.wav`).
- **`sidebyside.py --video-dtw A.avi --video-irm B.avi
  [--output-video side_by_side.avi]`** — OpenCV montage + ffmpeg mux.
- **`extractframes.py --usc-timit-root R --speaker F1
  --stem usctimit_ema_f1_041_045 [--time-ms 1517] [--nb-frames 15]
  [--output-prefix ref_example]`** — short .npy segment + .wav window.

### tools

- **`tools/check_english.py [--scope P ...] [--all] [--strict]`** —
  CI gate for US-English output (accents + French stop words); default
  scope = the enforced paths, exit 1 on any hit.

### console (v0.2)

- **`python -m usc_tools.console.cli [--speaker F1]
  [--usc-timit-root R] [--outputs-dir D]`** — on-demand realignment
  REPL (`load/sentences/invert/align/diag/report/export/cache`;
  stdin may be piped). Design record:
  [CONSOLE_DESIGN.md](CONSOLE_DESIGN.md). Importable per-sentence entry
  points: `usc_tools.console.pipeline.{Console, invert_sentence,
  align_sentence}` — SPARC models loaded once per session, inversions
  cached in `outputs/console/cache/`, alignment outputs at the exact
  batch paths.

## 6. Importable API

```python
from usc_tools.inversion.api import sparc_inversion
ema = sparc_inversion("tests/usctimit_ema_f1_001_005.wav", "cache.npy")
# -> (919, 12) @ 50 Hz (torch + models required; cached then < 1 s)

from usc_tools.align.ctw import ctw_ref_to_tar, test_alignment
import numpy as np
ref = np.load("tests/fixtures/sparc_ref_ema.npy")   # (919, 12) EMA session
tar = np.load("tests/fixtures/sparc_tar_ema.npy")   # (953, 12) MRI session
mapping = ctw_ref_to_tar(ref, tar)   # len 919, floats in [0, 952]
mean_abs_r = test_alignment(ref, tar, mapping)      # prints diagnostics

from usc_tools.io.ema import (load_usctimit_channels,
                              extract_phoneme_labels_per_frame)
channels, srate = load_usctimit_channels("tests/usctimit_ema_f1_001_005.mat")
# {sensor: (N, 2) mm, NaN-interpolated + Butterworth-2 @ 8 Hz}, srate ≈ 100.08
labels = extract_phoneme_labels_per_frame("tests/..._001_005.trans", N, srate)

from usc_tools.render.recipe import (SENSOR_NAMES, RECIPE_TONGUE,
    RECIPE_JAWLIP, build_ema_to_frame_maps, draw_ema_on_frame,
    estimate_head_shift, load_pca_objects, transform_with_pca)
maps = build_ema_to_frame_maps(shift=(dx, dy))       # mm -> panel px
frame = draw_ema_on_frame(frame, channels, maps, idx, phoneme)
```

## 7. Reliability — known pitfalls and workarounds

| Pitfall | Symptom | Workaround (in place) |
|---|---|---|
| moviepy 1.0.3 + decorator 5.x on Python 3.14 | `write_videofile` crashes | final mux through **ffmpeg directly** (`wrapvideo`, `slowirm`, `sidebyside`, `video_ema_irm`, `batch_ctw2video`); moviepy < 2 kept for **audio reading only** |
| SPARC subprocess from a torch-loaded pytest parent | segfault `0xC0000005` | the render test **seeds SPARC caches from the committed fixtures** and runs the renderer as a subprocess (keep this motif) |
| matplotlib interactive backend in tests | suite blocks on a Qt/Tk `plt.show()` window | `tests/conftest.py` forces `MPLBACKEND=Agg` **before any pyplot import**; batch/pipeline shells should set it too (the `.bat` does) |
| sklearn version mismatch on the SPARC linear model | `InconsistentVersionWarning` (pickle from sklearn 1.1.2) | warning only, results validated; do not "fix" by re-pickling |
| first SPARC call | ~1.2 GB WavLM download | one-time, cached by the HF hub |
| ffmpeg not on PATH | `FileNotFoundError` from `find_ffmpeg()` | set `FFMPEG_PATH` (e.g. `C:\tools\ffmpeg\bin\ffmpeg.exe`) or `--ffmpeg` |
| `cv2.VideoWriter` into a missing folder | silent no-write | output dirs `mkdir(parents=True)` **before** opening the writer (`batch_ctw2video` fix) |
| `avi_withaudio` 23.18 fps | wrong re-timing | pipelines read `avi_25Hz` only |
| cmd `set VAR=value && ...` | value gets a trailing space (broke `MPLBACKEND='Agg '`) | quote: `set "VAR=value" && ...`; avoid multi-line `python -c` under cmd — write a script file |

## 8. Performance (measured, Python 3.14, CPU only)

| Operation | Measured |
|---|---|
| fast test suite (`pytest -m "not slow"`, 14 tests) | ≈76 s |
| slow test suite (3 tests, torch CPU + WavLM) | ≈3 min |
| demo a — SPARC inversion of one sentence (first call / cached) | ≈1 min / < 1 s |
| demo b — DTW+CTW + .mat application | ≈1–2 min (one SPARC call if demo a cached) |
| demo c — MFCC warping, 442→427 frames | ≈40 s |
| demo e — ema2polar GIF (stride 10) | ≈30 s |
| composite render, fast mode (`--fps-out 100 --slowdown 1`, 1831 frames) | ≈3 min |
| composite render, default ×4 @ 25 fps (v0.1 measurements) | ≈6–8 min |
| `cumlangue` on one 5-sentence file | < 5 s |
| `EffectiveDim` / `DetectHoarseShoes` on one .mat | ≈5–20 s |

## 9. Compatibility

- **Python** ≥ 3.9 (CI: 3.11; local validation: 3.14.7).
- **torch** ≥ 2.6 (WavLM loading), CPU or CUDA (`--device cuda:0`);
  the fast suite and the align core run **without torch**.
- **tslearn** ≥ 4.3 (`ctw_path`), **dtw-python** ≥ 1.3 (object return:
  `index1/index2`), **moviepy** ≥ 1.0.3 < 2.0 (audio reading only),
  OpenCV (`opencv-python[-headless]`), librosa, scikit-learn (linear
  model unpickles from ≥ 1.9 with a warning).
- **ffmpeg** with `libx264`/`aac` encoders in the PATH or `FFMPEG_PATH`.
- Windows: launcher `make_video_ema_irm.bat`; path handling is
  `pathlib`-based throughout, no POSIX-only constructs in `usc_tools/`.
