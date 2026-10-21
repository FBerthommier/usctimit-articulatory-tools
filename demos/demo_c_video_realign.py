# -*- coding: utf-8 -*-
"""Démo (c) — Réalignement (warping) d'une vidéo IRM sur l'audio EMA de référence.

Mode autonome (par défaut) : utilise les fichiers de tests/ — la vidéo IRM
*avec audio* de la phrase f1_001_005 est warpée temporellement (DTW sur les
MFCC avec renforcement des silences, warping OpenCV — cf.
ema2polar/wrapvideo.py, ex-wrapvideo9.py) pour suivre l'audio de la session
EMA de la même phrase.

Sorties (outputs/demo_c/) : vidéo warpée `.avi` (audio EMA en piste) +
diagnostics (dtw_matrix.png, time_mapping.png, silence_masks_comparison.png).

Pipeline complet (base USC-TIMIT requise) :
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
        sys.exit(f"Entrées manquantes : {VIDEO} / {REF_AUDIO}")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    cmd = [
        sys.executable, str(SCRIPT),
        "--input-video", str(VIDEO),
        "--ref-audio", str(REF_AUDIO),
        "--output-video", str(OUT_VIDEO),
        "--no-open",
    ]
    print("[demo_c]", " ".join(cmd))
    # cwd=OUT_DIR : les PNG de diagnostic (dtw_matrix, time_mapping...) y sont écrits
    ret = subprocess.call(cmd, cwd=OUT_DIR)
    if ret != 0:
        sys.exit(ret)

    print(f"[demo_c] vidéo warpée : {OUT_VIDEO if OUT_VIDEO.exists() else OUT_DIR}")
    print("[demo_c] pour le pipeline complet (base USC-TIMIT), voir l'en-tête de ce script.")


if __name__ == "__main__":
    main()
