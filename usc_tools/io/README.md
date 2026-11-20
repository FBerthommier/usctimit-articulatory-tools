# io — USC-TIMIT readers and AVI audio extraction

Purpose: read the USC-TIMIT EMA (.mat) and phonetic (.trans) files, and
extract the audio track of the MRI `avi_withaudio` files into `wav2/`
(20 kHz mono, required by the CTW pipelines that use the MRI-session
audio).

```
.mat ──readmat.py──► channels {TT,TD,TB,JAW,UL,LL} + AUDIO, srate ≈ 100.08 Hz
.trans ──readtrans.py──► (phone, start, end) rows
.mat ──ema.load_usctimit_channels()──► {sensor: (N,2) mm filtered}, srate
.trans ──ema.extract_phoneme_labels_per_frame()──► label per frame
avi_withaudio/*.avi ──extractavi2wav.py (ffmpeg)──► wav2/*.wav (20 kHz mono)
```

Reproducible example (committed test data only):

```bash
python usc_tools/io/readmat.py                      # plots tests/usctimit_ema_f1_001_005.mat
python usc_tools/io/readtrans.py
python usc_tools/io/extractavi2wav.py --usc-timit-root <root> --speaker F1
```

Known limits: `extractavi2wav.py` needs ffmpeg (`--ffmpeg`/`$FFMPEG_PATH`/PATH);
the file-name pattern `usctimit_mri_<spk>_<fname>_withaudio.avi` is required.

Tests: `tests/test_readers.py` (readers), `tests/test_io.py` (AVI audio
extraction, duration checked against the source stream).

Reference: [docs/TECHNICAL_MANUAL.md](../../docs/TECHNICAL_MANUAL.md)
(§2 data formats, §5 CLI), [docs/TUTORIAL.md](../../docs/TUTORIAL.md).
