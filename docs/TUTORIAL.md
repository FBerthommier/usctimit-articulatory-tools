# Tutorial — from a wav to a composite EMA/MRI video

A hands-on introduction to `usctimit-articulatory-tools`. Every lesson
runs on the data committed in `tests/` — **no USC-TIMIT corpus needed**
until lesson 6. Expected outputs below are the real values measured on
the committed sentence F1 `001_005` (Python 3.14, CPU).

Short on time? The [technical manual](TECHNICAL_MANUAL.md) has the
complete CLI/API reference; this tutorial is the learning path.

---

## 0. Glossary

- **EMA** (electromagnetic articulography): tiny coils glued on the
  tongue, jaw and lips track articulator positions in mm over time —
  here 6 sensors (`TT` tongue tip, `TD` tongue dorsum, `TB` tongue
  back, `JAW`, `UL`/`LL` upper/lower lip), each `(x, y)`, ≈100 Hz.
- **rtMRI** (real-time magnetic resonance imaging): a 25 fps midsagittal
  video of the vocal tract ("IRM" in some file names).
- **USC-TIMIT**: the corpus (Byrd & Narayanan, USC). Each *file* (stem
  like `001_005`) holds **5 sentences** recorded in **two separate
  sessions**: an EMA session (wav + .mat + .trans) and an MRI session
  (wav + 25 fps avi + .trans). Same text, re-spoken — so the sessions
  must be **re-aligned** before comparison.
- **SPARC**: speech-to-articulation inversion (WavLM + linear model,
  [arXiv:2406.12998](https://arxiv.org/abs/2406.12998)) — turns any wav
  into a 12-channel EMA estimate @ 50 Hz.
- **DTW / CTW**: dynamic time warping / canonical time warping —
  computes the time mapping between two trajectories. DTW aligns one
  channel at a time; CTW aligns all channels jointly.
- **|r|**: absolute Pearson correlation per channel between reference
  and warped signals — the standard quality metric here (0 = noise,
  1 = identical shape).
- **Inversion cache**: SPARC output saved as `.npy`, so the second run
  on the same sentence is instantaneous.

## 1. Installation

```bash
pip install -r requirements.txt          # numpy, scipy, librosa, tslearn, ...
# SPARC checkpoints (once, ~66 MB + 110 KB):
huggingface-cli download cheoljun95/Speech-Articulatory-Coding \
    model_english_1500k.ckpt wavlm_large-9_cut-10_mngu_linear.pkl --local-dir models
```

ffmpeg must be reachable: in the `PATH` or via `FFMPEG_PATH`
(Windows example: `set "FFMPEG_PATH=C:\tools\ffmpeg\bin\ffmpeg.exe"`
— adapt to your install).
If you later process the full corpus:

```bash
set "USCTIMIT_ROOT=C:\path\to\USC-TIMIT\OneDrive_1_16-06-2025"
```

**Exercise**: `python -c "import torch; print(torch.__version__)`
`"` (≥ 2.6 required). Then run the fast test suite:
`pytest -m "not slow"` → `14 passed`.

## 2. Lesson 1 — your first inversion (demo a)

*Goal: turn one wav into a 12-channel EMA trajectory.*

```bash
cd demos
python demo_a_sparc_inversion.py
```

Expected output (first call downloads WavLM, ~1.2 GB, one time):

```
[demo_a] wav         : ...\tests\usctimit_ema_f1_001_005.wav
[demo_a] model       : ...\models\wavlm_large-9_cut-10_mngu_linear.pkl
[demo_a] WavLM feature extraction + linear inversion ...
[demo_a] estimated EMA: shape (919, 12) @ 50 Hz (~18.4 s), 12 channels
[demo_a] outputs     : ...\outputs\demo_a
```

**Interpretation**: 18.4 s of audio → 919 frames (50 Hz) × 12 channels
(x/y of 6 articulators, SPARC channel order). The figure
`figure_inversion.png` shows every track. Run it again: the cache
(`usctimit_ema_f1_001_005_inversion.npy`) makes it instantaneous.

**Exercise**: open `outputs/demo_a/usctimit_ema_f1_001_005_inversion.npy`
with `np.load` and plot channels 8–9 (UL x/y) — watch the lips move.

## 3. Lesson 2 — reading an inter-session correlation (demo b)

*Goal: understand what DTW/CTW alignment does and how to read |r|.*

USC-TIMIT records the same 5 sentences twice (EMA session, then MRI
session). Demo b estimates **both** wavs with SPARC, warps one onto the
other, applies the path to the *measured* .mat, and scores the result:

```bash
python demo_b_dtw_ctw.py
```

Expected output (excerpt):

```
[demo_b] reusing usctimit_ema_f1_001_005_inversion.npy
[demo_b] SPARC inversion of the MRI wav (target) ...
[demo_b] ref (919, 12) / target (953, 12) @ 50 Hz
[demo_b] DTW: best mean correlation = 0.663
[demo_b] CTW: 1141 path points
[demo_b] reference EMA realigned: 1831 -> 1898 frames @ ~100 Hz
[demo_b] per-sensor correlations (ref vs SPARC, x/y):
    TT-x: r = -0.59    TT-y: r = +0.44
    TD-x: r = -0.61    TD-y: r = +0.67
    TB-x: r = -0.54    TB-y: r = +0.54
    JAW-x: r = -0.78   JAW-y: r = +0.79
    UL-x: r = -0.45    UL-y: r = +0.64
    LL-x: r = -0.57    LL-y: r = +0.61
```

**How to read this:**

- **919 vs 953 frames**: the MRI session is ~0.7 s longer — that is
  the inter-session drift the warping must absorb.
- **|r| per channel** between the measured .mat and the SPARC estimate
  of the same session: |r| ≈ 0.4–0.8 is the realistic range for
  wav→EMA inversion; jaw and tongue-dorsum tracks are the most
  predictable (0.78–0.79), tongue-tip x the least (0.59).
- **negative r on x channels**: SPARC and USC-TIMIT use opposite x-axis
  conventions — pipelines flip the sign (count reported as
  "inverted channels").
- Corpus-level reference after CTW: **mean |r| = 0.77, max 0.85**
  (measured .mat vs warped MRI session), with the inter-session offset
  absorbed ≈ **+34 frames at the end** of this sentence (+0.68 s at
  50 Hz) — i.e. left uncorrected, the last sentence of the MRI session
  would lag by more than half a second. That +34 fr is your
  sanity check that the alignment did its job (see lesson 4).

**Exercise**: compare the DTW (0.663 best-channel) and CTW
(multichannel) philosophies — why can DTW beat CTW on one channel
while losing on the 12-channel mean? (Answer: DTW optimizes a single
channel; CTW optimizes the joint trajectory, which generalizes better
to channels it did not see.)

## 4. Lesson 3 — your first composite video (demo f)

*Goal: render the flagship EMA/MRI composite on the test sentence.*

```bash
cd ..                      # repository root
python usc_tools/render/video_ema_irm.py --fps-out 100 --slowdown 1   # fast
# or the default ×4 slow-motion at 25 fps (~6-8 min on CPU):
python usc_tools/render/video_ema_irm.py
# Windows one-liner on the real corpus:
make_video_ema_irm.bat 006_010 F1
```

What happens (see the console): SPARC ×2 (cached) → CTW → per-frame MRI
index → 1400×600 frames → MP4. Expected diagnostics:

```
[ctw] SPARC ref (919, 12) / target (953, 12) @ 50 Hz
[test] inter-session shift absorbed by the CTW: start +0 fr. (+0.00 s),
       end +34 fr. (+0.68 s), mean deviation from no-realignment 46.0 fr.
[test] correlations ref EMA vs warped MRI (12 channels, |r|):
       mean 0.762, max 0.843, min 0.672 ; inverted channels: 0/12
[vid] 477 MRI frames @ 25.0 Hz
[out] effective slowdown x1.00 (1831 frames @ 100.08 Hz -> 100 fps)
```

**Interpretation**: the left panel shows the measured EMA tracks with
their PCA ellipses (clouds calibrated per sensor) and the current
phoneme; the right panel shows the **mirrored** MRI frame with the 6
EMA pellets projected by the calibrated mm→px recipe (automatic head
registration absorbs the repositioning between sessions). During
silences (`sil`/`sp` in the .trans) the pellets are dimmed to 25 %
brightness, never erased. Play the MP4 — the two panels are on the same
(realigned) timeline; audio is the EMA session, phase-vocoder slowed by
the same factor.

**Exercise**: rerun with `--sil-brightness 1.0` and compare how the
silences read; then `--no-autoshift` to see how far the head moved
between sessions.

## 5. Lesson 4 — analyses on a single .mat

*Goal: dimensionality and signal-quality diagnostics, no torch needed.*

```bash
python usc_tools/analysis/EffectiveDim.py --mat tests/usctimit_ema_f1_001_005.mat
```

Expected (excerpt) — five estimators ranked, quality ∈ [0, 1]:

```
📊 Data shape = (1831, 12)
1. Ratio SVD                 | Quality: 0.614 | Robustness: 0.922 | CV: 0.159
2. Correlation dimension     | Quality: 0.503 | Robustness: 1.000 | CV: 2.036
3. Shannon entropy           | Quality: 0.632 | Robustness: 0.198 | CV: 0.252
4. Maximum Likelihood Estimation | Quality: 0.662 | ...
5. Participation Ratio       | Quality: 0.588 | ...
```

**Reading**: "Ratio SVD" is the only estimator both accurate *and*
stable across windows (robustness 0.92) on real EMA — the recommended
default; correlation dimension is stable but biased low.

```bash
python usc_tools/analysis/DetectHoarseShoes.py --mat tests/usctimit_ema_f1_001_005.mat
```

Expected verdict on this file:

```
OVERALL VERDICT: ❌ INVALID DATA - Dominant artifacts
CONFIDENCE SCORE: 10.0%
  • global_score: 0.100
  • weighted_tests_passed: 4.0/13
  • veto_active: YES
```

**Do not panic**: the battery is intentionally severe (13 weighted
criteria: white-noise control, phase randomization, IAAFT surrogates,
horseshoe effect, ...). Real, clean EMA data routinely scores low —
treat it as a *comparative* diagnostic between two analyses, not as a
pass/fail gate (see the manual §3.8).

**Exercise**: which single criterion sank the score here? (Answer:
`WHITE_NOISE_TEST` ratio 1.514 ≫ 0.15 — the windowed oscillation
extractor reacts to noise; compare with the structured-data control in
the same output.)

## 6. Lesson 5 — going further (corpus required)

With `$USCTIMIT_ROOT` set (or `--usc-timit-root`):

```bash
# extract the MRI-session audio once (20 kHz mono -> wav2/)
python usc_tools/io/extractavi2wav.py --speaker F1
# CTW realignment of every F1 sentence (aligned .mat per file)
python -m usc_tools.align.batch_ctw2ema --speaker F1 --limit 1
# ...and of the 25 Hz videos (AVI + MP4 trees)
python -m usc_tools.align.batch_ctw2video --speaker F1 --limit 1
# per-channel quality report + renormalized estimates
python -m usc_tools.align.batch_estimEMA --speaker F1
```

- **Polar/ellipse view** of any sentence:
  `python usc_tools/polar/ema2polar.py --mat ... --trans ... --stride 40 --fps 5`
  (GIF, raw vs ellipse-projected points, phoneme captions).
- **Tongue matrix** for the vowel study:
  `python usc_tools/polar/cumlangue.py --speaker F5` →
  `langue_matrix.npy` (7, ~2300) on the full corpus.
- **Audio-driven video warp without SPARC** (MFCC + silence
  weighting): see demo c and `usc_tools/warp/wrapvideo.py`.
- **English check** (what CI enforces):
  `python tools/check_english.py` → `0 hit(s)`.

## 7. FAQ / troubleshooting

- **`ffmpeg not found`** — set `FFMPEG_PATH` (quoted!):
  `set "FFMPEG_PATH=C:\tools\ffmpeg\bin\ffmpeg.exe"`. Unquoted
  `set FFMPEG_PATH=x && ...` adds a trailing space to the value.
- **First SPARC call is slow / downloads something** — WavLM (~1.2 GB)
  is fetched once from the Hugging Face Hub, then cached. Subsequent
  sentences load the model in seconds and the per-sentence inversion
  caches as `.npy`.
- **`AssertionError: ... 23.18 FPS`** or skewed video — you fed an
  `avi_withaudio` file. Pipelines must read `avi_25Hz` (25 fps); the
  23.18 Hz header of the with-audio variant breaks re-timing.
- **A matplotlib window blocks my terminal** — an interactive backend
  was selected. Export `MPLBACKEND=Agg` (the pytest suite forces it;
  `make_video_ema_irm.bat` sets it).
- **sklearn `InconsistentVersionWarning`** when loading the linear
  model — expected (pickle from sklearn 1.1.2); validated as harmless.
- **Slow suite segfaults (0xC0000005)** — running SPARC as a
  subprocess from a torch-loaded pytest parent; the suite avoids it by
  seeding SPARC caches from `tests/fixtures/` (do not "simplify" that).
- **`No file found in EMA or MRI`** — corpus root wrong; check
  `$USCTIMIT_ROOT` exposes `EMA/Data/<spk>/{wav,mat,trans}` and
  `MRI/Data/<spk>/{wav,wav2,trans,avi_25Hz,avi_withaudio}`.
- **Where are my outputs?** — always under `outputs/` (gitignored);
  the composite goes to `outputs/video_ema_irm/<stem>/`.
