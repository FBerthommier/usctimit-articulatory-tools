# QUALIFICATION — v0.2.1 pre-release campaign (2026-11-27 → 2026-12-01)

Pre-publication qualification of the usctimit-articulatory-tools toolset
against the full USC-TIMIT corpus (speaker F1, 92 sentence-files; speaker
F5 as a probe), executed before the first public push. Operations T1–T5
of `docs/qualification/` (campaign prompt of 2026-11-20, moved out of the
repository — see Finding F10). One commit per operation:

| commit | operation |
|---|---|
| `f18fedc` | T1 — full-corpus F1 load test + `tools/qualify_corpus.py` harness |
| `ebcda6d` | T2 — edge-case battery + robustness fixes + drivers |
| `1c87178` | T2 — F5 sampling + determinism results |
| `7ec960e` | T3 — interactive surfaces (scripted GUI, corr_viewer, console) |
| `96a600a` | T4 — composite/warp rendering (+2 product fixes) |
| `4ea39c1` | clean-checkout proof fix (piped console session caches) |
| `6d017f8` | T5 — pre-publication audit + this report |

## Verdict: **GO**

Zero blocking findings remain. Every pipeline ran 92/92 on the real
corpus, determinism is proven bit-exact, the full pytest suite is green
(31 fast + 4 slow), `tools/check_english.py` reports 0 hits,
`tools/audit_release.py` reports 0 blocking problems and
`tools/check_docs.py` is green. All failures encountered during the
campaign were either fixed and regression-tested or documented with a
minor/accepted severity below. The push (T6) is executed only after
explicit user validation.

Manual-only items left to the user (not automatable in this campaign):
1. visual confirmation of pellet placement on the composite frames
   (`outputs/qualification/t4/frames/`) — **confirmed clean by the user
   on 2026-12-01**;
2. regeneration of `docs/TUTORIAL.pdf` / `docs/TECHNICAL_MANUAL.pdf` —
   **done on 2026-12-01** (TUTORIAL rebuilt with XeLaTeX from the
   sanitized source; the manual's source was unchanged, so its PDF
   stands); during this pass three remaining `P:\ffmpeg` occurrences
   were sanitized (TUTORIAL.tex/.md, TECHNICAL_MANUAL.md), the PDFs
   verified free of personal paths, and the USC-TIMIT citation was
   corrected to the canonical JASA 136(4) reference (see "Credits
   audit" below);
3. the push decision itself (T6) and the GitHub-side checks.

The corr_viewer sliders, initially left as a manual item, were later
exercised by an automated sweep (`tools/corr_viewer_slider_test.py`):
66 channel/window/position states driven through the widgets'
on_changed -> refresh -> draw_state path. The sweep caught a real crash
— any window shorter than 1.0 s (the slider's 0.5 s minimum) exceeded
the xcorr search range and broke the redraw — fixed with a lag clamp +
regression test (`test_local_lag_short_window`); the full sweep now
passes (66/66, evidence PNGs in outputs/qualification/t3/slider_states/).

## Credits audit (2026-12-01)

- CITATION.cff was stale at version 0.1.0 (2026-11-19); updated to
  **0.2.1 / 2026-12-01**.
- The USC-TIMIT reference cited a phantom paper (Byrd & Narayanan,
  "USC-TIMIT: an MRI-based articulatory speech corpus", ICASSP 2014 —
  no such publication). Replaced by the canonical database paper:
  Narayanan, Toutios, Ramanarayanan, Lammert, Kim, Lee, Nayak, Kim,
  Zhu, Goldstein, Byrd et al., "Real-time magnetic resonance imaging
  and electromagnetic articulography database for speech production
  research (TC)", JASA 136(4), 1787-1801, 2014,
  DOI 10.1121/1.4894181 — in CITATION.cff and README (intro + credits).
  The other references (SPARC InterSpeech 2024 arXiv:2406.12998;
  Kim/Lammert/Ghosh/Narayanan JASA-EL co-registration, DOI
  10.1121/1.4862880) were verified against public records and kept.
- No USC-TIMIT corpus data beyond the documented committed test
  excerpts is tracked: 12 files, 13.5 MB, all under tests/ and listed
  as demo/pytest inputs (README/PROGRAMS sizes corrected from the
  stale ~9.4 MB claim).

## T1 — full-corpus F1 load test (92 pairs, no `--limit`)

| step | pipeline | result | wall | per-pair |
|---|---|---|---|---|
| 1 | extractavi2wav (wav2/) | 92/92 | 1:26 | ~0.9 s |
| 2 | batch_ctw2ema | 92/92 | 55:21 | 36 s |
| 3 | batch_ctw2video | 92/92 AVI+MP4 | 56:23 | 36 s |
| 4 | batch_estimEMA | 92/92 | 26:16 | 17 s |
| 5 | batch_dtw2ema | 92/92 | 1:52:01 | 73 s (max 114) |

`tools/qualify_corpus.py`: **0 structural FAIL, 0 quality flag** across
the five output trees (presence, sizes, frame counts, NaN bounds, length
ratios, pairing by sentence key). Slowest pairs are consistent across
steps (316_320, 281_285, 296_300 — the longest sentences). Disk: 344 MB
in `outputs/` after the full chain.

Quality recoupment (fresh artifacts, no SPARC re-run):
- SPARC inversion quality, semantic sensor pairing (cf. demo_b
  `sparc_col`): mean |r| **0.601**, median 0.595, min 0.517, max 0.702;
  per-sensor 0.50 (TBx) … 0.76 (JAWy). The tool-native estimEMA figure
  (positional pairing) is 0.573 — a conservative cross-sensor
  underestimate (Finding F14).
- Absorbed inter-session offset (ESTIM vs aligned, per-channel best-lag,
  50 Hz frames): median **+41**, mean +41, p5 +17, p95 +65 — consistent
  with the single-file reference (+34 fr end offset, +30 ±20 band);
  no sentence beyond ±80 fr.
- Post-warp ESTIM-vs-aligned agreement at best lag: mean 0.275 (zero-lag
  0.074 is expectedly low: two different recording sessions).

## T2 — F5 probe, edge cases, determinism

**F5 corpus without any code change**: extractavi2wav 92/92 (speaker
suffix now correct — the script previously hardcoded `f1`),
batch_ctw2ema rc=0, batch_estimEMA 92/92 (~38 s/pair, F5 sentences are
longer), cumlangue matrix (7, 1089). batch_ctw2video is **not
applicable** to F5: the corpus ships no `avi_25Hz` tree for F5 (23.18
fps only, verified with ffprobe) — a corpus property, not a failure.

**Edge-case battery** (`tools/edge_cases.py`, 13 directed cases): 13/13
CLEAN. The first run exposed **6 raw crashes**, all fixed in the T2
commit: unknown console method (ValueError escaped the REPL), corrupt
inversion cache (raw unpickling error), truncated .mat via console and
via batch_estimEMA (raw scipy error mid-corpus), `--limit 200`
(IndexError), 23.18 fps AVI into batch_ctw2video (IndexError on frames).
Fixes: input pre-flight (unreadable .mat / empty wav reported up front,
exit 1), `--limit` clamping with a warning, 25 fps guard + decoded-frame
count in batch_ctw2video, corrupt-cache recovery in the console, REPL
error handling that keeps the session alive. Windows-specifics: corpus
paths with spaces and execution from an unrelated CWD both CLEAN.

**Determinism (bit-exact)**: batch_ctw2ema `--limit 1` re-run produces
**identical `ema_blocks` arrays** (file sha256 differs only because the
pickles embed `np.datetime64('now')` timestamps — Finding F6). Console
session on an unprocessed sentence (231_235), run twice with the cache
cleared in between: aligned arrays bit-exact, diag mean |r| identical
(0.709 vs 0.709).

## T3 — interactive surfaces (all 8 sections CLEAN)

- Scripted GUI menus (USC_TOOLS_GUI_SCRIPT hook) on real corpus files:
  demo_b (figure + per-sensor r), batch_estimEMA (output **byte-identical**
  with the whole-corpus CLI run), EffectiveDim, DetectHoarseShoes,
  video_ema_irm `--diagnostic` (menu vs CLI mean |r| **0.762 = 0.762**).
- corr_viewer `--no-show --export-prefix` on 3 real pairs: PNG+CSV
  produced; whole-file |r| 0.534–0.557, coherent with the estimEMA log
  (0.550–0.572). Note: this uses the corrected dict loading (F7 fix).
- Console REPL on a real sentence: invert → align dtw → align ctw →
  diag → export → cache list all CLEAN; the console CTW output is
  **bit-identical** with the batch output at the same path (parity).
- DTW vs CTW prototype (CONSOLE_DESIGN §7.3 roadmap item): on the same
  sentence, CTW mean |r| **0.706** (1330 path points) vs DTW **0.624**
  (1940 points); mapping-overlay figure + table exported
  (`outputs/console/dtw_vs_ctw_206_210.*`).
- tkinter smoke: `import tkinter` ok, `gui.available()` True, corr_viewer
  window opened and stayed alive (sliders: manual-only, item 1 above).

## T4 — composite/warp rendering on real sentences

- `make_video_ema_irm.bat` x4 @ 25 fps on 001_005 / 146_150 / 346_350:
  **3/3 CLEAN** on the full ffprobe contract (h264 yuv420p, 1400x600,
  AAC 44100 stereo, duration ±0.5 s of the AVI, audio peak -4.0 dBFS).
  Frame evidence PASS (programmatic; silence frames show the documented
  dimmed pellets; visual confirmation = user item 1).
- Warp chain wrapvideo → slowirm → sidebyside on 226_230: CLEAN
  end-to-end.
- ema2polar stride 40: 001_005 1.14 MB and F5 001_005 0.77 MB within the
  5 MB budget; 346_350 (longest sentence) **5.12 MB — budget exceeded**;
  mitigation verified at stride 50 (2.79 MB). Minor accepted finding.
- extractframes and cumlangue F5 (7, 1089): CLEAN.

**Two product bugs found and fixed** (same commit, fast suite green):
slowirm `--slowdown` float crashed in `range()` on every CLI run;
ema2polar crashed (`IndexError`) with legacy `UL`/`LL` clicks files —
the GIF now covers the matched sensors and warns for `LIP`/`TNG`.

## T5 — pre-publication audit

- Personal paths: **0 blocking** (was 18 hits). MIGRATION.md and
  RAPPORT_PACKAGING.md now use `<SPARC-working-copy>` /
  `<Ema2polar-working-copy>` / `<ffmpeg-path>` placeholders (historical
  origin paths); docs/TUTORIAL.md and docs/latex/TUTORIAL.tex now give
  generic `C:\path\to\...` environment examples. Accepted notes: the
  documented `TO ADAPT` fallback in make_video_ema_irm.bat and
  commented-out paths inside confined `experimental/` code.
- Internal campaign document: docs/CAMPAIGN_QUALIFICATION_PROMPT.md
  (French, added at c1773ab after the last english-check pass — it made
  `tools/check_english.py` silently red) **removed from the repository**
  and kept out-of-tree (Finding F10).
- `tools/check_docs.py` (new): cited scripts resolve, all 38 entry
  points documented (PROGRAMS.md gained a `tools/` section), 9
  script+option doc lines verified against the real `--help` — green.
- `tools/audit_release.py` (new): no corpus/ckpt/pkl/outputs in the
  index, tracked payload **25.5 MB < 40 MB**, LICENSE + CITATION.cff +
  credits (SPARC MIT Berkeley; USC-TIMIT not distributed) +
  experimental/ unmaintained labelling — green.
- Clean-checkout proof: `git worktree` at HEAD, then compileall +
  english-check + `pytest -m "not slow"` (31 passed) + ruff E9,F — all
  green from the bare checkout (local note: the warp test needs ffmpeg
  via PATH or `$FFMPEG_PATH`; CI installs ffmpeg).
  **The proof caught a CI-breaking latent bug**: `test_cli_piped_session`
  never seeded the subprocess caches, so on a bare checkout (no
  `models/` checkpoints — exactly the CI fast-job situation) the piped
  `invert` attempted a real torch inversion and printed no shapes. In
  the main working copy the test silently passed BY PERFORMING a real
  SPARC inversion (the "torch-free" fast suite was secretly
  torch-dependent there, +80 s). Fixed in `4ea39c1` (fixtures seeded for
  the subprocess, same motif as the other console tests); from the clean
  checkout the fast suite now passes twice in ~88 s.
- Full slow suite in the main checkout: **4 passed** (5:05, torch CPU).
- Fast suite after every code change: **31 passed** (incl. the new F7
  regression test).

## Findings (consolidated)

| id | severity | status |
|---|---|---|
| F1 batches persist no per-file quality artifact | minor | accepted (recommendation: per-pair metrics JSON in a future version) |
| F2 canonical 0.77 not reproducible post-hoc | accepted | harness metrics defined (r_brut / r_warp / lag) |
| F3 v0.2 leftovers in output trees | accepted | every T1 step rewrote its tree |
| F4 wav2 regenerated for a real extraction test | accepted | backup kept in outputs/qualification/wav2_backup/ |
| F5 sklearn 1.1.2 pkl vs 1.9.1 env warning | minor | accepted (consider pinning) |
| F6 timestamps embedded in pickles | minor | accepted (determinism asserted on arrays; proven bit-exact) |
| F7 corr_viewer loaded pickled dicts at 50 Hz (real bug) | major | **fixed** + regression test (dicts are measured-rate ~100 Hz) |
| F8 18 personal paths in maintained docs | blocking for release | **fixed** (placeholders; audit green) |
| F9 French campaign doc invisible in CI scope assumptions | minor | resolved by F10 (the scanner does scan all .md; the doc predated the last check run) |
| F10 internal French campaign prompt in an EN-US release | minor / decision | **removed from the repository** (kept out-of-tree) |
| F11 personal paths in confined experimental/ code | accepted | warnings only (unmaintained label) |
| F12 batch_ctw2video MP4 audio un-normalized (-21.5 dBFS) | minor | accepted (video_ema_irm normalizes) |
| F13 step 3 recomputes both inversions (no cache) | accepted | inherent to the linear-script design |
| F14 batch_estimEMA positional channel labels (tongue sensors permuted) | major | **documented, not changed** (see below) |
| F15 `--limit` = N-th pair in ctw2ema/dtw2ema vs first N in ctw2video | minor | documented (inconsistent semantics; not changed mid-campaign) |
| F16 warp scripts / cumlangue drop outputs in the CWD | minor | documented (run from a scratch dir; --output-dir recommended) |
| F17 slowirm float slowdown + ema2polar legacy clicks crashes | major | **fixed** (T4 commit) |
| GIF budget exceeded at stride 40 on the longest sentence (5.12 MB) | minor | accepted (stride 50 mitigation verified: 2.79 MB) |

F14 detail (the one substantive open item): `batch_estimEMA` slices the
12 SPARC columns under the USC sensor labels, but the SPARC output order
starts with TD, TB, TT — so the ESTIM .npy files carry mislabeled tongue
sensors, and estimEMA's own printed correlations pair tongue sensors
cross-wise (its corpus-wide 0.573 is therefore a conservative
underestimate of the true per-sensor inversion quality, 0.601 with the
correct pairing). **Not release-blocking**: the flagship outputs are
unaffected (aligned EMA = measured .mat; CTW/DTW paths compare SPARC to
SPARC where the permutation cancels; composite rendering draws the
measured .mat). Changing the ESTIM labelling mid-campaign would alter
consumed artifacts and is deferred to a documented v0.2.2+ decision.

## T6 - release (2026-12-01, executed after user GO)

Repository created at
https://github.com/FBerthommier/usctimit-articulatory-tools ; main
pushed with tags v0.1.0, v0.2.0, v0.2.1.

First GitHub CI runs were red, with a crash invisible on the Windows
dev machine: on Ubuntu the committed usctimit_mri_f1_001_005_withaudio.avi
(rawvideo bgr24 + PCM audio, the corpus avi_withaudio kind) crashed the
fast suite test_wrapvideo_output subprocess with glibc heap corruption -
first inside moviepy 1.0.3 audio writer, then (after moviepy was removed
from that path) inside OpenCV ffmpeg demuxer at cv2.VideoCapture.read(),
even on a stream-copied file. Diagnosed via a native-import probe plus a
full-CLI faulthandler probe added to the workflow (kept as a cheap
regression guard). Fixes, one per CI iteration:
1. wrapvideo audio extraction/mux moved from moviepy to direct ffmpeg
   (moviepy write path corrupts the heap on Linux);
2. robust extraction: PATH ffmpeg, then the imageio-ffmpeg bundled
   binary, then fall back to the reference audio as source track;
3. warp_video_opencv reads through a clean MP4/H.264 re-encode of the
   input (audio-free), never through the raw AVI - consistent with the
   established corpus doctrine (avi_25Hz in, avi_withaudio never fed to
   a renderer).
CI green on the final commit (fast-tests 31 passed + english-check +
lint, Python 3.11 Ubuntu); tag v0.2.1 moved onto that commit before
anything consumed it.
