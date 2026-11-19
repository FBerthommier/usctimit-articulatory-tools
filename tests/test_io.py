# -*- coding: utf-8 -*-
"""End-to-end test of the io module: AVI audio extraction (extractavi2wav).

The .mat/.trans readers are covered by tests/test_readers.py.
Requires ffmpeg (skipped if absent)."""
import soundfile as sf

from conftest import REPO, TESTS, ffprobe_json, ffmpeg, mini_corpus, run_py


def test_extractavi2wav(mini_corpus, tmp_path):
    """Audio of the with-audio MRI AVI is extracted to wav2/, 20 kHz mono."""
    script = REPO / "usc_tools" / "io" / "extractavi2wav.py"
    ffmpeg()  # skip if unavailable
    res = run_py(script, "--usc-timit-root", mini_corpus, "--speaker", "F1")
    assert res.returncode == 0, res.stderr[-2000:]

    wav = mini_corpus / "MRI" / "Data" / "F1" / "wav2" / "usctimit_mri_f1_001_005.wav"
    assert wav.exists(), "wav2/ output missing"

    data, sr = sf.read(str(wav))
    assert sr == 20000, f"expected 20 kHz mono, got {sr} Hz"
    dur = len(data) / sr

    # duration must match the audio stream of the source AVI within 0.1 s
    src = ffprobe_json(TESTS / "usctimit_mri_f1_001_005_withaudio.avi")
    audio_streams = [s for s in src["streams"] if s["codec_type"] == "audio"]
    assert audio_streams, "source AVI has no audio stream"
    src_dur = float(audio_streams[0].get("duration") or src["format"]["duration"])
    assert abs(dur - src_dur) < 0.1, f"duration {dur:.2f}s vs source {src_dur:.2f}s"
