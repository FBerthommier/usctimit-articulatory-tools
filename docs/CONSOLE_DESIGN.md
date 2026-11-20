# Console design — on-demand DTW/CTW realignment (v0.2 MVP)

Design record for `usc_tools/console/`: an interactive, sentence-level
console on top of the validated inversion + alignment cores. The MVP
ships `pipeline.py` (per-sentence entry points) and `cli.py` (stdlib
REPL, `cmd.Cmd`); no new dependency.

## 1. Sentence model

USC-TIMIT stores **5 sentences per file**; the stem is the unit of every
pipeline:

```
stem    = "001_005"                 # sentences 001..005 of speaker F1
file    = usctimit_ema_f1_001_005.{wav,mat,trans}     (EMA session)
        = usctimit_mri_f1_001_005.{wav,avi,trans}     (MRI session)
label   = stem + optional ":k" (k = 1..5) — display only, e.g. "001_005:3"
```

Processing is **always per file**; the `:k` index never selects a
sub-segment (extraction inside a file is not implemented — see the
roadmap).

## 2. Model lifecycle

The console loads SPARC **once per session**: `Console.load_models()`
instantiates `SourceExtractor` (WavLM, ~1.2 GB after the first download)
and `Inversion` (linear model) a single time; every `invert` reuses
them. The per-sentence numerical chain is exactly
`usc_tools/inversion/api.py::sparc_inversion` (same calls, same output),
so results are identical to the batch pipelines.

## 3. Cache strategy

- Inversions are cached at
  `outputs/console/cache/<spk>_<session>_<stem>.npy` ((L, 12) @ 50 Hz).
  A second `invert` of the same sentence is a cache hit (< 1 s);
  aligning a *new* sentence after the first costs only the new pair
  (seconds on CPU once WavLM is loaded).
- `cache list` inventories the tree; `cache clear` removes it.
- Alignment outputs go to the **same paths as the batches**
  (`outputs/video/<spk>ctw/EMA/<stem>.npy` for CTW,
  `outputs/video/<spk>/EMA/<stem>.npy` for DTW, same pickled format), so
  `batch_estimEMA` and the renderers can consume them unchanged.
- Tests seed the cache with the committed fixtures
  (`tests/fixtures/sparc_{ref,tar}_ema.npy`) — the whole chain then runs
  without torch (same motif as the render test).

## 4. Command catalogue (MVP)

| Command | Effect |
|---|---|
| `load <speaker> [--root DIR]` | select the speaker (F1, F5...), resolve the corpus root (arg > `$USCTIMIT_ROOT` > default), count the available stems; loads nothing heavy yet |
| `sentences` | list the stems found in the corpus (first 10 + total) |
| `invert <stem>` | SPARC inversion of both sessions of the stem (cached) |
| `align <stem> [--method ctw\|dtw] [--apply ema\|video]` | compute the warping path between the two estimated trajectories and apply it to the measured .mat (`--apply ema`); `--apply video` is reserved (roadmap) |
| `diag <stem>` | `align.ctw.test_alignment` diagnostics: absorbed inter-session offset (+34 fr reference on sentence 001_005) + 12-channel \|r\| |
| `report` | session summary: stems inverted/aligned, cache hits, timings |
| `export` | write `outputs/console/report.md` |
| `cache list\|clear` | inventory / delete the inversion cache |
| `help`, `quit` | usual |

`usc_tools/console/cli.py < command.txt` works as a batch script (stdin
piped), which is how the tests drive it.

## 5. Error handling

| Situation | Behaviour |
|---|---|
| stem not found in the corpus | `no files for stem <s> (looked in <dirs>)`, command aborted, session alive |
| corpus root missing / not mounted | at `load`: message naming the tried root + `--root`/`$USCTIMIT_ROOT` hint |
| models not loaded at `invert` | auto `load_models()` with a progress message |
| missing SPARC checkpoints | explicit message pointing to `models/README.md`, command aborted |
| `--apply video` | "not implemented in the MVP — see docs/CONSOLE_DESIGN.md §7" |
| 23.18 Hz `avi_withaudio` input | N/A in the MVP (video apply is roadmap); documented refusal, never silently re-timed |

Every command appends one line to the run journal
`outputs/console/log.md`: timestamp, command, outcome (ok / error +
reason).

## 6. Numerical contract

- `invert` = `api.sparc_inversion` (shared models): (L, 12) @ 50 Hz.
- `align --method ctw` reproduces `batch_ctw2ema` per pair: `ctw_path`
  path → reversed `(tar, ref)` → arc-length resampling to
  `n_mat * (ref_span / tar_span)` → min–max scaling to the .mat range →
  rounding + clipping → row gather per sensor → pickled `.npy` at the
  batch path.
- `align --method dtw` reproduces `batch_dtw2ema` per pair: univariate
  DTW per channel, path of the best mean-correlation channel, same
  application as above.
- `diag` = `ctw_ref_to_tar` + `test_alignment` (the exact functions the
  render and `test_align_video.py` use); reference values on sentence
  F1 001_005: end offset +34 ±10 fr, mean |r| ≈ 0.77.
- The batch scripts keep their own loops (module-level torch, corpus
  iteration, prints); the console ports their per-pair math in
  `pipeline.py` and the parity is guarded by `tests/test_console.py`
  (mapping bounds, end offset, output paths, pickle format).

## 7. Roadmap (post-MVP)

1. **Batch multi-sentence**: `align 006_010 011_015 ...` or `align --all`.
2. **Video apply** (`--apply video`): re-time the 25 Hz AVI along the
   console path (port of `batch_ctw2video` per pair, mkdir before
   VideoWriter, ffmpeg mux) and `export` a summary video.
3. **DTW vs CTW side-by-side** on one sentence: both paths, both
   correlation tables, mapping overlay figure.
4. Sentence sub-indexing (`:k`) for display-level tagging of the five
   sentences inside a stem.
