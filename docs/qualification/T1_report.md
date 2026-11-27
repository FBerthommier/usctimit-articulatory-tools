# T1 qualification report — speaker F1

Generated 2026-11-27 23:19:24  
corpus root: `($USCTIMIT_ROOT)`  
outputs: `<repo>\outputs`  
corpus keys: 92 .mat / 92 ema wav / 92 avi_25Hz

## wav2 (extractavi2wav) — $USCTIMIT_ROOT\MRI\Data\F1\wav2

0 defective / 92 expected files.

## aligned EMA (batch_ctw2ema) — <repo>\outputs\video\F1ctw\EMA

0 defective / 92 expected files.

## ESTIM (batch_estimEMA) — <repo>\outputs\video\F1ctw\ESTIM

0 defective / 92 expected files.

## aligned EMA (batch_dtw2ema) — <repo>\outputs\video\F1\EMA

0 defective / 92 expected files.

## video AVI (batch_ctw2video) — <repo>\outputs\video\F1ctw\AVI

0 defective / 92 expected files.

## video MP4 (batch_ctw2video) — <repo>\outputs\video\F1ctw\MP4

0 defective / 92 expected files.

## Quality recoupment (saved artifacts, no SPARC re-run)

Metrics: r_brut = measured .mat vs ESTIM (same session, no realignment) ; r_warp = ESTIM vs CTW-aligned measured (both on the .mat grid) ; lag = per-channel xcorr best lag (+/-1 s search, 50 Hz frames) ; log r = batch_estimEMA's printed correlations. Each ESTIM-based metric is reported twice: with the positional labels as shipped (batch_estimEMA slices SPARC columns under USC labels) and with the semantic pairing of demos/demo_b (sparc_col: USC TT<->SPARC TTX etc.).


- r_brut (mat vs ESTIM, positional labels as shipped): mean 0.561, median 0.557, min 0.479, max 0.668
- r_brut (semantic pairing, cf. demo_b sparc_col): mean 0.601, median 0.595, min 0.517, max 0.702
- per-sensor mean |r| brut, semantic pairing (12 channels): TTx 0.57, TTy 0.58, TDx 0.58, TDy 0.62, TBx 0.50, TBy 0.57, JAWx 0.68, JAWy 0.76, ULx 0.57, ULy 0.51, LLx 0.66, LLy 0.63
- r_warp (ESTIM vs aligned, semantic pairing, ZERO lag): mean 0.074, median 0.075, min 0.000, max 0.138 — expected LOW: two recording sessions; the CTW absorbs a real inter-session offset, so zero-lag agreement is small by construction
- r_warp (ESTIM vs aligned, semantic pairing, per-channel BEST lag +/-2 s): mean 0.275, median 0.265, min 0.198, max 0.527
- absorbed inter-session offset (ESTIM vs aligned best lag, 50 Hz frames): median +41, mean +41, p5 +17, p95 +65 (single-file reference: +34 fr end offset, 46 fr mean deviation)
- |r| at per-channel best lag: mean 0.589, median 0.587, min 0.498, max 0.686
- absorbed offset lag (50 Hz frames): median +1, mean +1, p5 -1, p95 +3 (single-file reference: +34 fr end offset, 46 fr mean deviation)
- batch_estimEMA log correlations (tool-native pairing, sign-flipped): mean 0.573, median 0.570, min 0.490, max 0.675

## Performance (parsed from run_logged.py timestamps)

### t1_step1_extractavi2wav.log
- wall 00:01:25.9 ; pairs: 0

### t1_step2_ctw2ema.log
- wall 00:55:20.8 ; pairs: 92
- per-pair duration: median 36 s, mean 36 s, min 26 s, max 49 s
- slowest pairs: 316_320 49 s, 281_285 45 s, 296_300 45 s, 311_315 45 s, 301_305 44 s

### t1_step3_ctw2video.log
- wall 00:56:23.2 ; pairs: 92
- per-pair duration: median 36 s, mean 37 s, min 28 s, max 50 s
- slowest pairs: 316_320 50 s, 281_285 45 s, 296_300 45 s, 311_315 45 s, 326_330 45 s

### t1_step4_estimema.log
- wall 00:26:15.8 ; pairs: 92
- per-pair duration: median 17 s, mean 17 s, min 12 s, max 23 s
- slowest pairs: 316_320 23 s, 296_300 21 s, 311_315 21 s, 391_395 21 s, 281_285 20 s

### t1_step5_dtw2ema.log
- wall 01:52:01.4 ; pairs: 92
- per-pair duration: median 73 s, mean 73 s, min 45 s, max 114 s
- slowest pairs: 316_320 114 s, 281_285 99 s, 296_300 98 s, 326_330 98 s, 301_305 94 s

### t1_step5_probe_limit1.log
- wall 00:01:05.2 ; pairs: 1
## Disk memo

`<repo>\outputs` total: 344.3 MB

## Verdict

- structural FAILs: 0  
- quality flags: 0

