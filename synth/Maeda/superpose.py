import subprocess
import sys
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.usc import find_ffmpeg, usc_dir

_p = argparse.ArgumentParser(
    description="Superposition ffmpeg de la vidéo modèle EMA (demi-taille, transparente) sur la vidéo IRM.")
_p.add_argument("--usc-timit-root", default=None)
_p.add_argument("--speaker", default="F1")
_p.add_argument("--fname", default="016_020", help="Suffixe du fichier IRM (ex. 016_020)")
_p.add_argument("--ema-video", default=None,
                help="Vidéo modèle EMA (défaut : synth/Maeda/vlm_output_25fps_dubbed.mp4)")
_a, _ = _p.parse_known_args()

# ------------------------------
# PARAMÈTRES
# ------------------------------
FFMPEG_EXE = find_ffmpeg()

_here = Path(__file__).resolve().parent
EMA_VIDEO = Path(_a.ema_video) if _a.ema_video else _here / "vlm_output_25fps_dubbed.mp4"
fname = _a.fname
# MRI_VIDEO = outputs_dir / f"video/{_a.speaker}ctw/MP4/usctimit_mri_f1_{fname}.mp4"
MRI_VIDEO = usc_dir("mri_avi", speaker=_a.speaker, cli_root=_a.usc_timit_root) / f"usctimit_mri_f1_{fname}.avi"
  

OUT_VIDEO = EMA_VIDEO.with_name(f"overlay_transparent_halfsize_{fname}.mp4")


# ------------------------------
# SUPERPOSITION EMA demi-taille
# ------------------------------
print("Création de la superposition EMA demi-taille...")

filter_complex = (
    # 1) Redimensionner MRI
    "[1:v]fps=25,scale=-1:480[mri];"
    
    # 2) Redimensionner EMA à la même hauteur, puis réduire d'un facteur 2
    "[0:v]fps=25,scale=-1:480,scale=iw/2:ih/2,format=rgba,"
    "colorchannelmixer=aa=0.40[ema_small];"
    
    # 3) Superposer EMA réduite sur MRI
    "[mri][ema_small]overlay=0:0[v]"
)

cmd = [
    FFMPEG_EXE,
    "-y",
    "-i", str(EMA_VIDEO),
    "-i", str(MRI_VIDEO),
    "-filter_complex", filter_complex,
    "-map", "[v]",
    "-map", "0:a?",
    "-c:v", "libx264",
    "-c:a", "aac",
    "-pix_fmt", "yuv420p",
    "-shortest",
    str(OUT_VIDEO)
]

subprocess.run(cmd, check=True)

print(f"Vidéo créée : {OUT_VIDEO}")
