# console — on-demand DTW/CTW realignment (v0.2 MVP)

Interactive, sentence-level access to the validated inversion +
realignment cores. Full design record:
[docs/CONSOLE_DESIGN.md](../../docs/CONSOLE_DESIGN.md).

```
load F1 ─► sentences ─► invert 001_005 ─► align 001_005 [--method dtw]
                                          └► diag 001_005   (+34 fr / |r|)
```

- `pipeline.py` — `Console` (speaker session): SPARC/WavLM loaded **once
  per session**, inversions cached in
  `outputs/console/cache/<spk>_<session>_<stem>.npy` (second call < 1 s);
  `align()` reproduces the batch per-pair warping of the measured .mat
  **at the same output paths** (`outputs/video/<spk>[ctw]/EMA/`,
  same pickled format); `diag()` = `usc_tools.align.ctw`
  (`ctw_ref_to_tar` + `test_alignment`). torch is imported lazily: with
  warm caches the whole chain runs torch-free (same motif as the render
  test). Module-level shortcuts: `invert_sentence()`,
  `align_sentence()`.
- `cli.py` — stdlib REPL (`cmd.Cmd`, no new dependency): `load`,
  `sentences`, `invert`, `align [--method ctw|dtw] [--apply ema|video]`,
  `diag`, `report`, `export`, `cache list|clear`, `help`, `quit`; every
  command is journaled in `outputs/console/log.md`. Piped stdin works
  for batch scripts and tests.

Reproducible example (committed test data, no torch — caches seeded from
the SPARC fixtures):

```bash
python -m usc_tools.console.cli --speaker F1 --usc-timit-root <root>
(usc) load F1
(usc) invert 001_005
(usc) align 001_005 --method ctw
(usc) diag 001_005
```

Known limits: `--apply video` is roadmap (refused with an explicit
message); the optional `:k` sentence index is a display label only —
processing is per file (5 sentences).

Tests: `tests/test_console.py` — command parsing + stems (fast), full
piped session `load → invert → align → diag` on seeded caches with the
mapping bounded and the end offset within +34 ±10 fr (fast), and the
same chain with a **real** SPARC inversion on the committed wav [slow].
