import subprocess
import sys
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.usc import find_ffmpeg, outputs_dir, usc_dir

_parser = argparse.ArgumentParser(
    description="Remixer l'audio EMA de référence sur la vidéo IRM réalignée (ffmpeg).")
_parser.add_argument("--usc-timit-root", default=None)
_parser.add_argument("--speaker", default="F1")
_parser.add_argument("--outputs-dir", default=None)
_parser.add_argument("--stem", default="usctimit_mri_f1_011_015",
                     help="Préfixe de la vidéo alignée (.avi dans outputs/inversion)")
_args, _ = _parser.parse_known_args()

# chemins
video_aligned = outputs_dir(_args.outputs_dir) / "inversion" / f"{_args.stem}_aligned_final.avi"

ema_wav_dir = usc_dir("ema_wav", speaker=_args.speaker, cli_root=_args.usc_timit_root)

audio_ref = ema_wav_dir / f"{_args.stem.replace('mri', 'ema')}.wav"

video_out = video_aligned.with_name(video_aligned.stem + "_with_audio.mp4")

import cv2

# récupérer le fps de la vidéo alignée
cap = cv2.VideoCapture(str(video_aligned))
fps = cap.get(cv2.CAP_PROP_FPS)
cap.release()

# ffmpeg : $FFMPEG_PATH / PATH (voir common/usc.py)
ffmpeg_path = Path(find_ffmpeg())

cmd = [
    str(ffmpeg_path),
    "-y",                        # overwrite
    "-i", str(video_aligned),    # vidéo alignée
    # "-itsoffset", "1.0",
    "-i", str(audio_ref),        # wav de référence
    "-c:v", "libx264",           # codec vidéo H.264
    "-c:a", "aac",               # codec audio AAC
    "-r", f"{fps:.2f}",          # garder le même fps que la vidéo
    "-shortest",                 # coupe à la plus courte des deux pistes
    str(video_out)
]

print(" ".join(cmd))
subprocess.run(cmd, check=True)

print(f"🎬 Vidéo finale exportée : {video_out}")
