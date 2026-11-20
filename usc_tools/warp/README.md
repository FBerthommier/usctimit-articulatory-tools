# warp — audio-driven video warping and slow-motion

Purpose: re-time videos onto an audio reference and produce slow-motion
variants. `wrapvideo.py` is the validated warper: DTW on MFCC with silence
weighting, OpenCV frame re-timing, ffmpeg audio mux. The other three are
light utilities kept for their video cores (see TECHNIQUES.md).

```
video + ref audio ──wrapvideo.py──► warped video re-timed onto the audio
MRI avi ──slowirm.py──► ×N interpolated slow-motion AVI (+ stretched audio)
2 videos ──sidebyside.py──► side-by-side montage with audio
.mat ──extractframes.py──► short EMA segment (.npy) + audio window (.wav)
```

Reproducible example (committed test data):

```bash
python usc_tools/warp/wrapvideo.py --no-open \
    --input-video tests/usctimit_mri_f1_001_005_withaudio.avi \
    --ref-audio tests/usctimit_ema_f1_001_005.wav \
    --output-video outputs/warped.avi
```

Known limits: the final mux goes through ffmpeg directly (moviepy 1.0.3
`write_videofile` is broken under Python 3.14 / decorator 5.x — same fix
as `usc_tools/render`); `slowirm` expects its input in the corpus layout
(`avi_withaudio`) and writes `audio_ralenti.wav`/`final_with_audio.mp4` in
the working directory; `sidebyside` needs inputs that carry an audio track.

Tests: `tests/test_warp_video.py` — output file with audio stream,
duration within 1 s of the reference audio.

Reference: [docs/TECHNICAL_MANUAL.md](../../docs/TECHNICAL_MANUAL.md)
(§3.3 MFCC warping, §5 CLI), [docs/TUTORIAL.md](../../docs/TUTORIAL.md)
lesson 5.
