# -*- coding: utf-8 -*-
"""End-to-end test of the warp module: wrapvideo (MFCC DTW video warping).

Warps the with-audio MRI AVI of tests/ onto the EMA-session audio
(same setup as demo c) and checks the output contract: file produced with
an audio stream, duration within 1 s of the reference audio."""
import soundfile as sf

from conftest import REPO, TESTS, ffprobe_json


def test_wrapvideo_output(tmp_path):
    script = REPO / "usc_tools" / "warp" / "wrapvideo.py"
    out = tmp_path / "warped.avi"
    import subprocess, sys, os
    env = dict(os.environ, MPLBACKEND="Agg")
    res = subprocess.run(
        [sys.executable, str(script),
         "--input-video", str(TESTS / "usctimit_mri_f1_001_005_withaudio.avi"),
         "--ref-audio", str(TESTS / "usctimit_ema_f1_001_005.wav"),
         "--output-video", str(out),
         "--no-open"],
        cwd=str(tmp_path), env=env, capture_output=True, text=True,
        errors="replace", timeout=900)
    assert res.returncode == 0, res.stdout[-3000:] + res.stderr[-3000:]
    assert out.exists(), "warped video not produced"

    info = ffprobe_json(out)
    kinds = {s["codec_type"] for s in info["streams"]}
    assert "video" in kinds and "audio" in kinds, f"streams: {kinds}"

    dur = float(info["format"]["duration"])
    ref_dur = sf.info(str(TESTS / "usctimit_ema_f1_001_005.wav")).duration
    assert abs(dur - ref_dur) < 1.0, f"duration {dur:.2f}s vs ref audio {ref_dur:.2f}s"
