# inversion — SPARC wrappers (wav → EMA)

Purpose: wrap the vendored SPARC model (WavLM feature extraction + linear
inversion) into a single importable call, with `.npy` caching so a second
call on the same sentence is instantaneous.

```
.wav ──api.sparc_inversion(wav, cache, device)──► EMA (L, 12) @ 50 Hz
                                                  (SPARC channel order,
                                                   see common/usc.py)
```

Reproducible example (committed test data):

```python
from usc_tools.inversion.api import sparc_inversion
ema = sparc_inversion("tests/usctimit_ema_f1_001_005.wav", "cache.npy")
# → (919, 12) @ ~50 Hz on the committed sentence
```

Known limits: requires torch ≥ 2.6 + the SPARC checkpoints (see
`models/README.md`; WavLM ~1.2 GB is downloaded on the first call). The
batch pipelines (`usc_tools/align/batch_*.py`) embed their own SPARC setup
and remain the reference for whole-corpus processing.

Tests: `tests/test_inversion.py` [slow] — shape (L, 12), effective rate in
(49, 51) Hz, cache reuse < 1 s; also exercised end-to-end by
`tests/test_full_pipeline.py` [slow].

Reference: [docs/TECHNICAL_MANUAL.md](../../docs/TECHNICAL_MANUAL.md)
(§3.1, §6 API), [docs/TUTORIAL.md](../../docs/TUTORIAL.md) lesson 1.
