# T3 interactive-surface qualification — 2026-12-01 15:31:33

corpus root: `$USCTIMIT_ROOT` ; work folder: `<repo>\outputs\qualification\t3`

(running gui_demo_b ...)
## gui_demo_b — demo_b menu mode, scripted pickers, real F1 001_005

- exit code 0, figure_dtw_ctw.png: True, raw traceback: False -> CLEAN
- CTW path points: 1141
- per-sensor r (EN labels):
```
per-sensor correlations (ref vs SPARC, x/y):
    TT-x: r = -0.59
    TT-y: r = +0.44
    TD-x: r = -0.61
    TD-y: r = +0.67
    TB-x: r = -0.54
    TB-y: r = +0.54
    JAW-x: r = -0.78
    JAW-y: r = +0.79
    UL-x: r = -0.45
    UL-y: r = +0.64
    LL-x: r = -0.57
    LL-y: r = +0.61
[demo_b] outputs: <repo>\outputs\qualification\t3\demo_b_menu
```

(section gui_demo_b: True, 95 s)

(running gui_estimema ...)
## gui_estimema — batch_estimEMA menu mode, F5 001_005, byte-compare vs CLI

- exit code 0, raw traceback: False -> CLEAN
- menu output: True
- byte-identical with the CLI whole-corpus output (usctimit_ema_f5_001_005.npy): **True**

(section gui_estimema: True, 55 s)

(running gui_analysis ...)
## gui_analysis — EffectiveDim + DetectHoarseShoes menu modes, F5 001_005 .mat

### effective_dim
- exit code 0, raw traceback: False -> CLEAN
- first output lines:
```
==================================================
TEST 1: EMA DATA
==================================================
📁 Reading data...
📊 Data shape = (1920, 12)
🔍 Analyzing oscillations...
```
### hoarse_shoes
- exit code 0, raw traceback: False -> CLEAN
- first output lines:
```
======================================================================
TEST 1: EMA DATA
======================================================================
📁 Reading data...
📊 Data shape = (1920, 12)
🔍 Analyzing oscillations...
```

(section gui_analysis: True, 80 s)

(running gui_diagnostic ...)
## gui_diagnostic — video_ema_irm --diagnostic, menu vs CLI, same caches

- menu mode: rc=0, mean |r| = 0.762
- CLI mode:   rc=0, mean |r| = 0.762
- identical figures of merit: True -> CLEAN

(section gui_diagnostic: True, 17 s)

(running corr_viewer ...)
## corr_viewer — headless exports on real pairs (+ coherence with estimEMA)

- 001_005: rc=0, PNG=True, CSV=True, whole-file |r| mean = 0.555 -> CLEAN
  - batch_estimEMA (50 Hz, no realignment) mean |r| = 0.567 (coherent scale)
- 246_250: rc=0, PNG=True, CSV=True, whole-file |r| mean = 0.557 -> CLEAN
  - batch_estimEMA (50 Hz, no realignment) mean |r| = 0.572 (coherent scale)
- 456_460: rc=0, PNG=True, CSV=True, whole-file |r| mean = 0.534 -> CLEAN
  - batch_estimEMA (50 Hz, no realignment) mean |r| = 0.550 (coherent scale)

(section corr_viewer: True, 6 s)

(running console_session ...)
## console_session — REPL on the unprocessed sentence 206_210

- exit code 0, raw traceback: False -> CLEAN
  - console printed 'loading SPARC': False
  - console printed '[console] aligned EMA (dtw)': True
  - console printed '[console] aligned EMA (ctw)': True
  - console printed 'inter-session shift absorbed': True
  - console printed 'report written': True
- session report exported: True
- inversion cache files for 206_210: 2 (expect 2)
- console CTW .npy arrays bit-identical with the batch output (same output path, parity): **True**
  (snapshot kept: batch_snapshot_206_210.npy)

- console output present at the batch path (consumable downstream): True

(section console_session: True, 9 s)

(running dtw_vs_ctw ...)
## dtw_vs_ctw — CONSOLE_DESIGN §7.3 prototype on 206_210

- CTW: mean |r| = 0.706, path points = 1330, end offset = 27 fr (test_alignment print: [test] inter-session shift absorbed by the CTW: start +0 fr. (+0.00 s), end +27 fr. (+0.54 s), mean deviation from no-realignment 13.2 fr.)
- DTW: mean |r| = 0.624, path points = 1940, end offset = 24 fr (test_alignment print: [test] inter-session shift absorbed by the CTW: start +0 fr. (+0.00 s), end +24 fr. (+0.49 s), mean deviation from no-realignment 18.8 fr.)
- overlay figure: dtw_vs_ctw_206_210.png, table: dtw_vs_ctw_206_210.md

(section dtw_vs_ctw: True, 10 s)

(running tkinter_smoke ...)
## tkinter_smoke — import, gui.available(), corr_viewer window

- `python -c "import tkinter"`: rc=0, output=tk ok
- `gui.available()`: gui.available: True
- corr_viewer interactive: window was alive at the 30 s timeout (killed by the battery) — sliders NOT exercised: real interaction is manual-only, deferred to the user (see QUALIFICATION.md)

(section tkinter_smoke: True, 31 s)

## Summary

| section | verdict |
|---|---|
| gui_demo_b | CLEAN |
| gui_estimema | CLEAN |
| gui_analysis | CLEAN |
| gui_diagnostic | CLEAN |
| corr_viewer | CLEAN |
| console_session | CLEAN |
| dtw_vs_ctw | CLEAN |
| tkinter_smoke | CLEAN |
