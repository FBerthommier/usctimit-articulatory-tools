# T4 composite/warp rendering results

Consolidated from the 2026-12-01 runs: composites re-run 16:08–16:16
(log `outputs/qualification/logs/t4_composites_v3.log`, driver with the
corrected ffprobe entries), warp chain + polar from the 15:46 run (log
`t4_rendering.log`). Paths sanitized ($USCTIMIT_ROOT = local USC-TIMIT
corpus root). Two PRODUCT bugs found by this operation were fixed and
are part of the same commit (see "Product fixes" below).

## composites — make_video_ema_irm.bat, x4 @ 25 fps, real F1 sentences

Rendered 001_005 (start), 146_150 (middle), 346_350 (end — the known
~+1.64 s inter-session offset case). Each MP4 passes the FULL contract:

| check | 001_005 | 146_150 | 346_350 |
|---|---|---|---|
| h264 / yuv420p | true | true | true |
| 1400x600 | true | true | true |
| AAC 44100 stereo | true | true | true |
| duration ±0.5 s vs AVI | true | true | true |
| audio peak > -10 dBFS | true (-4.0) | true (-4.0) | true (-4.0) |

Section verdict: **CLEAN** (3/3; render wall 118–196 s per sentence).

Frame evidence (`outputs/qualification/t4/frames/<stem>/`, 5+ frames per
video): programmatic probe PASS on all frames of the 3 videos — both
panels non-blank and pellet pixels present on the mirrored MRI panel in
every frame. Frames where the pellets look dimmed are the documented
silence-dimming behaviour (`--sil-brightness 0.25` during sil/sp).
Human visual confirmation of the pellet placement on the anatomy is
deferred to the user (manual-only item, see QUALIFICATION.md).

## warp_chain — wrapvideo -> slowirm -> sidebyside on F1 226_230

- wrapvideo: rc=0, output AVI produced — CLEAN
- slowirm: rc=0, output AVI produced — CLEAN
- sidebyside: rc=0, output video produced — CLEAN

The three utilities chain end-to-end on a real corpus sentence.

## polar — ema2polar, extractframes, cumlangue

- ema2polar F1 001_005, stride 40: GIF 1.14 MB — CLEAN
- ema2polar F5 001_005, stride 40: GIF 0.77 MB — CLEAN
- ema2polar F1 346_350, stride 40: GIF **5.12 MB > 5 MB budget** — FAIL
  (see finding below); mitigation verified: stride 50 -> **2.79 MB**
- extractframes F1 001_005: .npy + .wav produced — CLEAN
- cumlangue F5 (full corpus): matrix (7, 1089) — CLEAN

**Finding (minor, accepted):** the 5 MB GIF budget at stride 40 does not
hold for the longest sentence of the corpus (346_350, ~2.4% over).
GIF size scales with sentence length; a length-adaptive stride (or
palette optimization) is recommended in a future version. Mitigation
demonstrated: stride 50 gives 2.79 MB.

## Product fixes found by this operation (same commit)

1. `usc_tools/warp/slowirm.py` — `--slowdown` is a float CLI value but
   `interpolate_frames_linear` used it directly in `range()`:
   `TypeError: 'float' object cannot be interpreted as an integer` on
   every CLI run. Fixed by rounding to an int at function entry.
2. `usc_tools/polar/ema2polar.py` — the GIF update loop iterated
   `clicked_triplets` while `pts` was built over the matched labels
   only; with a clicks file using the legacy `UL`/`LL` naming
   (`ellipse_clicks.json`), `LIP`/`TNG` are skipped during pts
   construction and the loop indexed past the array
   (`IndexError: index 4 out of bounds ... size 4`). Fixed by returning
   the matched labels from `make_transformed_signals` and iterating the
   same list in `update()`; with a legacy file the GIF now covers the
   4 matched sensors and warns about `LIP`/`TNG` instead of crashing.

Driver-side fixes (harness only): ffprobe entries now request `pix_fmt`
(the first run's only contract failure was this missing field — the
MP4s were yuv420p on disk); extractframes needs the FULL file stem
(`usctimit_ema_f1_001_005`); cumlangue runs from a scratch CWD (it
writes `langue_matrix.npy` in its working directory).

Fast pytest suite after the product fixes: 31 passed.
