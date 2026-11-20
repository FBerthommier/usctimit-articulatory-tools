# align — inter-session DTW/CTW realignment

Purpose: realign the two recording sessions of USC-TIMIT (EMA session vs
MRI session, same sentences re-spoken) by aligning their SPARC-estimated
EMA trajectories, then applying the warping path to the measured EMA
(`batch_dtw2ema` / `batch_ctw2ema`) or to the 25 Hz MRI video frames
(`batch_ctw2video`). `batch_estimEMA` estimates the aligned quality
(per-channel correlations).

```
EMA wav ─┐
         ├─ SPARC (50 Hz) ─► DTW (dtw-python) or CTW (tslearn) ─► path
MRI wav ─┘                                                       │
 .mat (measured EMA) ── apply path ──► aligned .npy per sentence (batch_*2ema)
 MRI avi 25 Hz ─────── apply path ──► re-timed AVI/MP4 tree     (batch_ctw2video)
```

Reusable core: `ctw.ctw_ref_to_tar()` (path → per-ref-frame float index in
the target timeline) and `ctw.test_alignment()` (absorbed inter-session
offset + per-channel correlations, cf. `batch_estimEMA`).

Interactive loading (v0.2): `batch_estimEMA.py` launched without any
argument scores one (reference wav, measured .mat) pair picked through
file dialogs (`usc_tools/gui.py`); `corr_viewer.py` — the local
correlation explorer (per-channel |r|, sliding window, local xcorr lag,
PNG/CSV export, optional aligned trace) — opens the same pickers, and
`video_ema_irm.py --diagnostic` picks the two SPARC .npy trajectories
to score when `--ref-npy/--tar-npy` are omitted. Any CLI argument keeps
the scripted behaviour unchanged.

Reproducible example (committed fixtures, no torch):

```python
import numpy as np
from usc_tools.align.ctw import ctw_ref_to_tar
ref = np.load("tests/fixtures/sparc_ref_ema.npy")   # EMA session (919, 12)
tar = np.load("tests/fixtures/sparc_tar_ema.npy")   # MRI session (953, 12)
mapping = ctw_ref_to_tar(ref, tar)                  # len 919, bounded
```

Whole corpus: `python -m usc_tools.align.batch_ctw2ema --speaker F1
--usc-timit-root <root> [--limit N]` (same for `batch_dtw2ema`,
`batch_ctw2video`), then `batch_estimEMA` for the quality report.

Known limits: MRI-session audio must be extracted first
(`usc_tools/io/extractavi2wav.py` → `wav2/`); reference figures: mean |r| ≈
0.77 (max 0.85) EMA .mat vs warped; inter-session offset absorbed ≈ +34
frames at the end of sentence F1 001_005.

Tests: `tests/test_align_dtw.py` (DTW/CTW paths on the committed fixtures),
`tests/test_align_video.py` (mapping bounds, +34 ±10 fr offset, 25 fps
re-timed video); corpus pipelines re-exercised by the demos.

Reference: [docs/TECHNICAL_MANUAL.md](../../docs/TECHNICAL_MANUAL.md)
(§3.2 algorithms, §5 CLI), [docs/TUTORIAL.md](../../docs/TUTORIAL.md)
lesson 2.
