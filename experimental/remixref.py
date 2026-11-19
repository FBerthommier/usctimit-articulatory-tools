import subprocess
import sys
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.usc import find_ffmpeg, outputs_dir, usc_dir

_parser = argparse.ArgumentParser(
    description="Remix the reference EMA audio onto the realigned MRI video (ffmpeg).")
_parser.add_argument("--usc-timit-root", default=None)
_parser.add_argument("--speaker", default="F1")
_parser.add_argument("--outputs-dir", default=None)
_parser.add_argument("--stem", default="usctimit_mri_f1_011_015",
                     help="Prefix of the aligned video (.avi in outputs/inversion)")
_args, _ = _parser.parse_known_args()

# paths
video_aligned = outputs_dir(_args.outputs_dir) / "inversion" / f"{_args.stem}_aligned_final.avi"

ema_wav_dir = usc_dir("ema_wav", speaker=_args.speaker, cli_root=_args.usc_timit_root)

audio_ref = ema_wav_dir / f"{_args.stem.replace('mri', 'ema')}.wav"

video_out = video_aligned.with_name(video_aligned.stem + "_with_audio.mp4")

import cv2

# get the fps of the aligned video
cap = cv2.VideoCapture(str(video_aligned))
fps = cap.get(cv2.CAP_PROP_FPS)
cap.release()

# ffmpeg: $FFMPEG_PATH / PATH (see common/usc.py)
ffmpeg_path = Path(find_ffmpeg())

cmd = [
    str(ffmpeg_path),
    "-y",                        # overwrite
    "-i", str(video_aligned),    # aligned video
    # "-itsoffset", "1.0",
    "-i", str(audio_ref),        # reference wav
    "-c:v", "libx264",           # H.264 video codec
    "-c:a", "aac",               # AAC audio codec
    "-r", f"{fps:.2f}",          # keep the same fps as the video
    "-shortest",                 # cut at the shortest of the two streams
    str(video_out)
]

print(" ".join(cmd))
subprocess.run(cmd, check=True)

print(f"🎬 Final video exported: {video_out}")
