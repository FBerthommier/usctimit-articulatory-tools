# Findings journal — campaign v0.2.1 (working notes, not committed)

Format: [T#] ID — severity (blocking / major / minor / accepted) — status.
Updated as operations progress; consolidated in QUALIFICATION.md at T5.

## Established during setup / T1

- [T1] F1 — **mineur** — batch pipelines (ctw2ema, ctw2video, dtw2ema,
  estimEMA) persist no per-file quality artifact: correlations / CTW path /
  absorbed offset are printed at best (estimEMA), never saved; corpus-wide
  quality recoupment cannot be done post-hoc without SPARC re-runs.
  Recommendation: save a per-pair metrics JSON in a future version.
- [T1] F2 — **accepted (method)** — the canonical 0.77 reference number is
  est-vs-est (SPARC space, CTW'd, cf. ctw.test_alignment); it is NOT
  reproducible from the saved artifacts alone (est-tar not persisted).
  T1 quality uses: r_brut (mat vs ESTIM), r_warp (ESTIM vs aligned),
  per-channel best-lag |r| and xcorr lag; thresholds documented in
  tools/qualify_corpus.py.
- [T1] F3 — **accepted** — outputs/video/F1ctw contained leftovers from the
  v0.2 campaign before this run; every T1 step rewrites its tree, and the
  reports are generated from fresh runs (steps 2-5 rerun all 92).
- [T1] F4 — **accepted** — wav2/ was regenerated from scratch (previous
  files backed up in outputs/qualification/wav2_backup/) to make step 1 a
  real extraction test: 92/92 OK, 0 failure, 1 min 26 s wall.
- [T1] F5 — **mineur** — scikit-learn InconsistentVersionWarning on every
  SPARC model load (pkl serialized with sklearn 1.1.2, env runs 1.9.1);
  loads anyway. Consider pinning/documenting the sklearn version.
- [T1] F6 — **mineur** — aligned .npy pickles embed np.datetime64('now')
  timestamps (metadata + 'timestamp') -> file-level byte determinism is
  impossible BY DESIGN; determinism checks must compare the ema_blocks
  arrays (bit-exact) instead. Also affects console pipeline.save_ema_npy.
- [T1] F7 — **major (real bug, corr_viewer affected)** —
  corr_viewer.load_any_ema labels EVERY pickled {sensor:(N,2)} dict as
  50 Hz. All pipeline-produced dicts are measured-rate ~100 Hz
  (batch_ctw2ema/dtw2ema aligned = warped .mat; batch_estimEMA ESTIM =
  50->100 Hz upsampled). Consequence (quantified during T1): resampling
  with the wrong 50 Hz source rate reads only the first half of the
  signal -> correlations collapse (r_brut 0.086 instead of ~0.6, |r| at
  best lag 0.19). The shipped corr_viewer produces wrong whole-file |
  r| numbers whenever --est/--aligned is a pickled pipeline dict (its
  plain (L,12) SPARC-array inputs, e.g. tests/fixtures, are fine).
  T1 harness works around it by resampling with the true 100 Hz rate.
  Fix (T3 scope, with regression test): detect dict pickles as
  measured-rate in load_any_ema.

## Established during T5 audit dry-run (early)

- [T5] F8 — **release-blocking, fixed in T5** — 18
  personal-path hits in maintained docs: MIGRATION.md (9),
  RAPPORT_PACKAGING.md (3), docs/CAMPAIGN_QUALIFICATION_PROMPT.md (3+),
  docs/TUTORIAL.md:52 + docs/latex/TUTORIAL.tex:76 (concrete user
  instruction with P:\ paths). Plan: sanitize (placeholder wording).
- [T5] F9 — **minor / resolved by F10** — tools/check_english.py DOES
  scan every .md in the repository (root-files glob), so the French
  campaign doc WAS in scope; it was added at c1773ab AFTER the last
  english-check pass and made the check silently red ever since.
  english-check is now 0 hits (prompt removed, drivers de-Frenchified).
- [T5] F10 — **mineur / user decision** —
  docs/CAMPAIGN_QUALIFICATION_PROMPT.md is a French internal campaign
  document in an all-English-US release. Options: remove from the release,
  or keep + declare exclusion. To ask the user before push.
- [T5] F11 — **accepted** — personal paths in confined experimental/ code
  (commented-out lines) are warnings, not blockers (unmaintained label).

- [T1] F14 — **major (documented, not blocking)** — channel permutation in
  batch_estimEMA: it labels the SPARC columns positionally
  (labels TT,TD,TB,JAW,UL,LL over SPARC contents TD,TB,TT,LI,UL,LL —
  cf. common/usc.py SPARC_EMA_CHANNELS_12). Consequences:
  (a) the ESTIM .npy files carry mislabeled tongue sensors (their "TT"
  holds SPARC TD, "TD" holds TB, "TB" holds TT);
  (b) batch_estimEMA's own printed "correlations" pair USC TT-x with
  SPARC TDX etc. — cross-sensor pairs for the 3 tongue sensors, so the
  corpus-wide figure (mean 0.573) is a CONSERVATIVE underestimate of the
  per-channel inversion quality;
  (c) demos/demo_b_dtw_ctw.py uses the correct semantic pairing
  (sparc_col = {'TD':0,'TB':2,'TT':4,'JAW':6,...}) — the repo contains
  both pairings in different tools (inconsistency).
  NOT release-blocking: the flagship outputs are unaffected (aligned
  EMA = measured .mat relabelled nothing; CTW/DTW paths are
  SPARC-vs-SPARC so the permutation cancels; composite renders the
  measured .mat). The harness reports both metrics (positional/semantic).

## T1 results (live)

- Step 2 (batch_ctw2ema, full F1): 92/92 aligned .npy, rc=0, wall 55:21,
  median ~35 s/pair. All shapes sane. One sklearn PLS ConvergenceWarning
  (pair 146_150) — output still produced (fold into F5 note).
- Step 3 (batch_ctw2video, full F1): 92/92 AVI+MP4, rc=0, wall 56:23
  (~37 s/pair). MP4 contract: 68x68 h264 + AAC 22050 mono; audio
  max -21.5 dBFS (F12 below); durations consistent with the EMA wavs.
- Step 4 (batch_estimEMA, full F1): 92/92 ESTIM .npy, rc=0, wall 26:16
  (~17 s/pair, one SPARC inversion per pair).
- Step 5 (batch_dtw2ema, full F1): 92/92 aligned .npy, rc=0, wall
  1:52:01 (~73 s/pair: 12-channel univariate-DTW scan with Python
  loops — the documented slow chain; per-pair probe 001_005 = 40 s net).
- [T1] F12 — **mineur** — batch_ctw2video MP4s carry the un-normalized EMA
  soundtrack (peak ~-21.5 dBFS, AAC 22050 mono): quiet playback. Only
  video_ema_irm normalizes its soundtrack (to ~-1 dB). Consider applying
  the same normalization when muxing.
- [T1] F13 — **accepted** — step 3 recomputes both SPARC inversions per pair
  (no reuse of step-2 results, no cache): ~45 s/pair duplicated compute is
  inherent to the linear-script design (documented in PROGRAMS.md).

- [T4] F16 — **mineur** — the warp chain scripts (wrapvideo/slowirm/
  sidebyside) and cumlangue drop diagnostic figures / outputs in the
  CURRENT WORKING DIRECTORY (dtw_matrix.png, time_mapping.png,
  silence_masks_comparison.png, langue_matrix.npy): running them from a
  repository checkout pollutes it with untracked files. Run them from a
  scratch directory; consider an --output-dir option in a future version.
- [T4] F17 — **fixed during the campaign** — slowirm `--slowdown` float
  crashed in range(); ema2polar GIF crashed on legacy UL/LL clicks files
  (loop/pts mismatch). Fixed in the T4 commit; fast suite 31 passed.

## T1 final results (2026-11-27)

- Structural: 0 FAIL, 0 FLAG across all 5 trees (92/92 wav2, aligned CTW,
  ESTIM, AVI+MP4, aligned DTW).
- Quality (fresh artifacts): SPARC inversion r_brut semantic pairing
  mean 0.601 / min 0.517 / max 0.702; per-sensor 0.50 (TBx) .. 0.76
  (JAWy). Tool-native log r 0.573 (cross-sensor pairing, conservative).
- Absorbed inter-session offset (ESTIM vs aligned best lag, 50 Hz fr):
  median +41, mean +41, p5 +17, p95 +65 -> consistent with the
  single-file reference (+34 fr end offset, +30 +/-20 expected band);
  no extreme outlier (no |lag| > 80).
- r_warp at zero lag 0.074 (expected, two sessions); at best lag 0.275.
- Performance (92 pairs): step1 1:26 ; step2 55:21 (36 s/pair) ;
  step3 56:23 (36 s/pair) ; step4 26:16 (17 s/pair) ;
  step5 1:52:01 (73 s/pair, max 114 s) ; total ~4h11.
- Disk: outputs/ 344.3 MB after the full chain.

## T2 predictions to verify (from code reading, not yet tested)

- [T2] P1 — extractavi2wav hardcodes `usctimit_mri_f1_` in output names ->
  F5 wav2 files named "f1" (pairing still correct by sort). Verify in T2.
- [T2] P2 — batch --limit N>N_pairs -> IndexError raw traceback
  (pairs = [(files[N-1], ...)]). Verify.
- [T2] P3 — console `align --method bogus` -> ValueError uncaught by
  do_align -> REPL dies with traceback. Verify.
- [T2] P4 — console invert on a corrupted cache .npy -> raw traceback
  (only FileNotFoundError caught). Verify.
- [T2] P5 — corrupt/truncated .mat kills a whole batch run mid-way with a
  raw traceback (no per-pair try/except in the batch loops). Verify.
- [T2] P6 — batch_ctw2video has no 25 fps guard (video_ema_irm does):
  a 23.18 fps AVI is processed silently. Verify.
