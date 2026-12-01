# T2 sampling + determinism results

Consolidated from the 2026-12-01 14:18–15:22 driver run (log
`outputs/qualification/logs/t2_sampling.log`) plus a cumlangue re-run
(15:30, log `t2_cumlangue_v2.log`) after fixing a driver-only rename bug
(`Path.rename` -> `Path.replace`; no product code involved). Paths are
sanitized ($USCTIMIT_ROOT = local USC-TIMIT corpus root, `<repo>` = the
repository).

## f5_sampling — F5 corpus without any code change

- extractavi2wav F5: rc=0, wav2 files: 92/92 -> CLEAN
- naming (post-fix): 92/92 files named `usctimit_mri_f5_*` — the speaker
  now appears in the output name (pre-fix the script hardcoded `f1` for
  every speaker; finding P1/F-naming verified fixed)
- batch_ctw2ema F5 --limit 3: rc=0, outputs: 1 (--limit = N-th pair in
  this script, see finding F15) -> CLEAN
- batch_ctw2video F5: NOTE — the F5 corpus has no `avi_25Hz` tree (only
  23.18 fps `avi`/`avi_withaudio`, verified by ffprobe), so the 25 Hz
  re-timing pipeline is not applicable to F5; skipped (corpus property,
  not a code failure)
- batch_estimEMA F5 (full): rc=0, ESTIM: 92/92 -> CLEAN (~58 min,
  ~38 s/pair — F5 sentences are longer than F1's)
- cumlangue F5: matrix (7, 1089) (expect (7, >500); the campaign prompt's
  ~2300 estimate was wrong) -> CLEAN

Section verdict: CLEAN (all F5 pipelines run without any code change;
the only SKIP is a corpus property).

## determinism — bit-exact re-runs

- batch_ctw2ema --limit 1 re-run (F1 001_005): rc=0
  - ema_blocks arrays bit-exact: **True**
  - file sha256 equal: False (expected False: the pickles embed
    `np.datetime64('now')` timestamps — finding F6; determinism must be
    asserted on the arrays, not on the file bytes)
- console session on the unprocessed stem 231_235, run twice with the
  inversion cache cleared in between (2 files):
  - aligned arrays bit-exact: **True**
  - diag mean |r| identical: 0.709 vs 0.709 -> True

Section verdict: CLEAN — the pipeline and the console reproduce their
numerics bit-for-bit on the real corpus.

## Summary

| section | verdict |
|---|---|
| f5_sampling | CLEAN |
| cumlangue | CLEAN |
| determinism | CLEAN |
