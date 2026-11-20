# polar — EMA → ellipses / polar coordinates

Purpose: convert the 2-D EMA sensor tracks into per-sensor reference
ellipses (SVD 3-point method) + polar coordinates, animate them with the
phonetic labels, and extract the tongue-sensor matrix at vowel mid-points.

```
.mat ──ema2polar.py──► per-sensor ellipse + polar phase ──► GIF animation
       (click triplets: ellipse_clicks*.json; phonemes from .trans)
.mat + .trans ──cumlangue.py──► langue_matrix.npy (7, N vowels)
```

Reproducible example (committed test data):

```bash
python usc_tools/polar/ema2polar.py --mat tests/usctimit_ema_f1_001_005.mat \
    --trans tests/usctimit_ema_f1_001_005.trans --stride 40 --fps 5 \
    --out-gif outputs/ema2polar.gif
# cumlangue needs a corpus-shaped root (EMA/Data/F1/mat + trans):
python usc_tools/polar/cumlangue.py --usc-timit-root <root> --speaker F1
```

Known limits: the ellipse triplets come from manually clicked JSON files
(`ellipse_clicks_tng2.json` default); `cumlangue` yields (7, ~5) columns on
a single sentence and (7, ~2300) on the full corpus.

Tests: `tests/test_polar.py` — GIF produced < 5 MB, tongue matrix shape
(7, N ≥ 5), finite values.

Reference: [docs/TECHNICAL_MANUAL.md](../../docs/TECHNICAL_MANUAL.md)
(§3.5–3.6, §5 CLI), [docs/TUTORIAL.md](../../docs/TUTORIAL.md) lesson 5.
