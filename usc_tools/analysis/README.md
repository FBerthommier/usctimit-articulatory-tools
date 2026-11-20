# analysis — dimensionality and oscillation validation

Purpose: two headless analyses of the EMA trajectories.

- `EffectiveDim.py` — compares 5 effective-dimensionality estimators on
  sliding windows (SVD ratio, correlation dimension, Shannon entropy, MLE,
  participation ratio), with a white-noise control and per-method quality
  scores.
- `DetectHoarseShoes.py` — 13-test validation battery for spurious
  oscillation artefacts (white-noise control, phase randomisation, IAAFT
  surrogates, horseshoe curvature, spectral SNR...); returns a confidence
  score and an intentionally strict verdict (diagnostic tool, not a
  pipeline gate).

```
.mat ──read_ema_npy_or_mat──► (n_samples, 12) ──► sliding windows ──►
  EffectiveDim: {entropy, participation, mle, correlation, svd} reports
  DetectHoarseShoes: ValidationReport (confidence_score, detailed_results)
```

Reproducible example (committed test data):

```bash
python usc_tools/analysis/EffectiveDim.py --mat tests/usctimit_ema_f1_001_005.mat
python usc_tools/analysis/DetectHoarseShoes.py --mat tests/usctimit_ema_f1_001_005.mat
```

Known limits: `--mat` analyses a single sentence; without it the script
defaults to a corpus sentence via `--usc-timit-root`; the IAAFT battery is
deliberately severe (real data often get a low-confidence verdict).

Menu mode (v0.2): launched **without any argument**, both scripts open a
file picker (`usc_tools/gui.py`) to choose the .mat to analyse; any CLI
argument keeps the scripted behaviour unchanged.

Tests: `tests/test_analysis.py` — the 5 estimator reports with quality
scores in [0, 1] and the English report keys (`global_score`,
`confidence_score`) are asserted (regression guard on the renamed keys).

Reference: [docs/TECHNICAL_MANUAL.md](../../docs/TECHNICAL_MANUAL.md)
(§3.7–3.8), [docs/TUTORIAL.md](../../docs/TUTORIAL.md) lesson 4.
