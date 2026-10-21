# -*- coding: utf-8 -*-
"""Démo (e) — ema2polar : EMA → ellipses / coordonnées polaires + animation GIF.

Lance ema2polar/ema2polar.py (ex-ema2polar3g.py) sur le .mat F1 de tests/.
L'animation montre, pour chaque capteur (TT, TD, TB, JAW, LIP, TNG), le point
bruit et le point projeté sur l'ellipse de référence, annoté du phonème
courant (.trans).

Sortie : outputs/demo_e/ema2polar_animation.gif
"""
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
MAT = REPO / "tests" / "usctimit_ema_f1_001_005.mat"
TRANS = REPO / "tests" / "usctimit_ema_f1_001_005.trans"
OUT_DIR = REPO / "outputs" / "demo_e"
SCRIPT = REPO / "ema2polar" / "ema2polar.py"


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable, str(SCRIPT),
        "--mat", str(MAT),
        "--trans", str(TRANS),
        "--out-gif", str(OUT_DIR / "ema2polar_animation.gif"),
        "--stride", "10",   # 1 trame sur 10 (~100 Hz -> 10 fps) : vitesse réelle, GIF léger
        "--fps", "10",
    ]
    print("[demo_e]", " ".join(cmd))
    sys.exit(subprocess.call(cmd))


if __name__ == "__main__":
    main()
