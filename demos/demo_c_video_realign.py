# -*- coding: utf-8 -*-
"""Demo (c) — Time warping of an MRI video onto the reference EMA audio.

Standalone mode (default): uses the files in tests/ — the MRI video
*with audio* of sentence f1_001_005 is time-warped (DTW on the
MFCC with silence reinforcement, OpenCV warping — cf.
ema2polar/wrapvideo.py, ex-wrapvideo9.py) to follow the audio of the EMA
session of the same sentence.

Outputs (outputs/demo_c/): warped `.avi` video (EMA audio as track) +
diagnostics (dtw_matrix.png, time_mapping.png, silence_masks_comparison.png).

Full pipeline (USC-TIMIT corpus required):
    python realign/batch_ctw2video.py --speaker F1 --usc-timit-root ...
    python realign/apply_dtw_video.py  --stem usctimit_mri_f1_011_015
"""
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
VIDEO = REPO / "tests" / "usctimit_mri_f1_001_005_withaudio.avi"
REF_AUDIO = REPO / "tests" / "usctimit_ema_f1_001_005.wav"
OUT_DIR = REPO / "outputs" / "demo_c"
OUT_VIDEO = OUT_DIR / "usctimit_mri_f1_001_005_warped.avi"

SCRIPT = REPO / "ema2polar" / "wrapvideo.py"


def main():
    if not VIDEO.exists() or not REF_AUDIO.exists():
        sys.exit(f"Missing inputs: {VIDEO} / {REF_AUDIO}")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    cmd = [
        sys.executable, str(SCRIPT),
        "--input-video", str(VIDEO),
        "--ref-audio", str(REF_AUDIO),
        "--output-video", str(OUT_VIDEO),
        "--no-open",
    ]
    print("[demo_c]", " ".join(cmd))
    # cwd=OUT_DIR: the diagnostic PNGs (dtw_matrix, time_mapping...) are written there
    ret = subprocess.call(cmd, cwd=OUT_DIR)
    if ret != 0:
        sys.exit(ret)

    print(f"[demo_c] warped video: {OUT_VIDEO if OUT_VIDEO.exists() else OUT_DIR}")
    print("[demo_c] for the full pipeline (USC-TIMIT corpus), see the header of this script.")


if __name__ == "__main__":
    main()
