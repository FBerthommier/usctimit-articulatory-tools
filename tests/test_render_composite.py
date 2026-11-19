# -*- coding: utf-8 -*-
"""End-to-end test of the render module: composite EMA/MRI MP4 (slow).

Renders video_ema_irm.py on tests/ at --fps-out 100 --slowdown 1 (no
slow-down, quick render). The SPARC step is seeded with the committed
fixtures (the inversion itself is covered by test_inversion and
test_full_pipeline; seeding also avoids reloading WavLM in a subprocess
while the parent pytest process already holds torch, which can crash on
memory-constrained Windows hosts). Checks the MP4 contract: h264 + AAC
44100 Hz stereo, 1400x600, duration within 0.5 s of the source audio,
audio peak above -10 dBFS (normalized soundtrack)."""
import shutil
import subprocess
import sys

import numpy as np
import pytest
import soundfile as sf

from conftest import FIX_REF, FIX_TAR, REPO, TESTS, ffprobe_json, ffmpeg

pytestmark = [pytest.mark.slow]


def test_composite_mp4(tmp_path):
    ffmpeg()
    # seed the SPARC caches of the renderer with the committed fixtures
    out_dir = tmp_path / "video_ema_irm" / "usctimit_ema_f1_001_005"
    out_dir.mkdir(parents=True)
    shutil.copy(FIX_REF, out_dir / "sparc_ref_ema.npy")
    shutil.copy(FIX_TAR, out_dir / "sparc_tar_ema.npy")

    script = REPO / "usc_tools" / "render" / "video_ema_irm.py"
    res = subprocess.run(
        [sys.executable, str(script),
          "--fps-out", "100", "--slowdown", "1",
          "--outputs-dir", str(tmp_path)],
        cwd=str(REPO), capture_output=True, text=True, timeout=1200)
    assert res.returncode == 0, res.stdout[-3000:] + res.stderr[-3000:]

    mp4 = tmp_path / "video_ema_irm" / "usctimit_ema_f1_001_005" / \
        "usctimit_ema_f1_001_005_ema_irm.mp4"
    assert mp4.exists(), "composite MP4 not produced"

    info = ffprobe_json(mp4)
    video = [s for s in info["streams"] if s["codec_type"] == "video"][0]
    audio = [s for s in info["streams"] if s["codec_type"] == "audio"][0]
    assert video["codec_name"] == "h264"
    assert (video["width"], video["height"]) == (1400, 600)
    assert audio["codec_name"] == "aac"
    assert audio["sample_rate"] == "44100"
    assert audio["channels"] == 2

    dur = float(info["format"]["duration"])
    ref_dur = sf.info(str(TESTS / "usctimit_ema_f1_001_005.wav")).duration
    assert abs(dur - ref_dur) < 0.5, f"duration {dur:.2f}s vs audio {ref_dur:.2f}s"

    # audio normalization: peak above -10 dBFS
    wav_out = tmp_path / "probe.wav"
    subprocess.run([ffmpeg(), "-y", "-v", "error", "-i", str(mp4),
                    "-vn", str(wav_out)], check=True)
    y, _ = sf.read(str(wav_out))
    peak = float(np.max(np.abs(y)))
    assert peak > 10 ** (-10 / 20), f"audio peak {20 * np.log10(peak):.1f} dBFS <= -10 dBFS"
