# T2 edge-case battery — 2026-11-27 23:28:40

corpus root: `$USCTIMIT_ROOT` ; work folder: `<repo>\outputs\qualification\t2`

### console_missing_stem — invert 999_999
expected: clean error, session still alive; got: **CLEAN** — `(usc) [console] bye`

### console_bad_root — load F1 --root <nowhere>
expected: clean 'corpus not found' error, session alive; got: **CLEAN** — `(usc) [console] bye`

### console_unknown_spk — load F9
expected: clean error (no such speaker); got: **CLEAN** — `(usc) [console] bye`

### console_unknown_method — align --method bogus
expected: clean 'unknown method' error, session alive; got: **CLEAN** — `(usc) [console] bye`

### console_apply_video — align --apply video
expected: clean 'not implemented in the MVP'; got: **CLEAN** — `(usc) [console] bye`

### console_bad_cache — truncated .npy cache
expected: clean error mentioning the cache, session alive; got: **CLEAN** — `(usc) [console] bye`

### console_corrupt_mat — truncated .mat + align
expected: clean error about the unreadable .mat; got: **CLEAN** — `(usc) [console] bye`

### batch_corrupt_mat — batch_estimEMA on truncated .mat
expected: clean error, non-zero exit, no traceback; got: **CLEAN** (rc=1) — `   usctimit_ema_f1_001_005.mat: could not read bytes`

### batch_limit_oversize — batch_ctw2ema --limit 200 (92 pairs)
expected: clean message (limit clamped or explicit error); got: **CLEAN** (rc=0) — `🎯 Processing completed successfully.`

### batch_empty_wav — 0-second wav through SPARC
expected: clean message (empty input rejected), no traceback; got: **CLEAN** (rc=1) — `   usctimit_ema_f1_001_005.wav: 0 audio frame`

### batch_avi_23hz — 23.18 fps AVI to batch_ctw2video
expected: documented behaviour (fps guard or explicit warning); got: **CLEAN** (rc=1) — reported/failed — `🎵 EMA target    : usctimit_mri_f1_001_005.wav`

### path_with_spaces — corpus root containing spaces
expected: same results as without spaces; got: **CLEAN** — `(usc) [console] bye`

### cwd_outside_repo — corr_viewer from an unrelated CWD
expected: PNG+CSV exported; got: **CLEAN** (files: True) — `[corr_viewer] exported <repo>\outputs\qualification\t2\outside_cwd\corr_out.png / <repo>\outputs\qualification\t2\outside_cwd\corr_out.csv`

## Summary

| case | verdict |
|---|---|
| console_missing_stem | CLEAN |
| console_bad_root | CLEAN |
| console_unknown_spk | CLEAN |
| console_unknown_method | CLEAN |
| console_apply_video | CLEAN |
| console_bad_cache | CLEAN |
| console_corrupt_mat | CLEAN |
| batch_corrupt_mat | CLEAN |
| batch_limit_oversize | CLEAN |
| batch_empty_wav | CLEAN |
| batch_avi_23hz | CLEAN |
| path_with_spaces | CLEAN |
| cwd_outside_repo | CLEAN |

RAW findings: 0
