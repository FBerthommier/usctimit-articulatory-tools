# -*- coding: utf-8 -*-
"""Démo (a) — Extraction SPARC + inversion wav→EMA sur usctimit_ema_f1_001_005.wav.

Équivalent mono-fichier de l'étape d'inversion de realign/batch_dtw2ema.py.
Sorties dans outputs/demo_a/ :
  - usctimit_ema_f1_001_005_inversion.npy  (EMA 12 canaux @ 50 Hz)
  - figure_inversion.png

Prérequis : torch>=2.6, transformers (WavLM téléchargé au premier appel),
models/wavlm_large-9_cut-10_mngu_linear.pkl (voir models/README.md).
"""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "sparc"))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common.usc import SPARC_EMA_CHANNELS_12, linear_model_path

import torch
if torch.__version__ < "2.6":
    raise RuntimeError(f"PyTorch {torch.__version__} < 2.6 requis pour WavLM.")

from sparc.src_extractor import SourceExtractor
from sparc.inversion import Inversion

WAV = REPO / "tests" / "usctimit_ema_f1_001_005.wav"
OUT_DIR = REPO / "outputs" / "demo_a"


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"[demo_a] wav         : {WAV}")
    print(f"[demo_a] modèle      : {linear_model_path()}")
    if not linear_model_path().exists():
        sys.exit("Modèle linéaire manquant — voir models/README.md")

    device = "cpu"
    feature_extractor = SourceExtractor(device=device)
    inversion_model = Inversion(linear_model_path=str(linear_model_path()), device=device)

    print("[demo_a] extraction des features WavLM + inversion linéaire ...")
    features = feature_extractor([WAV])
    ema_out = inversion_model._extract_ema(wavs=features.get("wav"), outputs=features)
    ema = ema_out.get("ema")
    if ema.ndim == 3 and ema.shape[0] == 1:
        ema = ema[0]
    print(f"[demo_a] EMA estimés : shape {ema.shape} @ 50 Hz "
          f"(~{ema.shape[0] / 50:.1f} s), 12 canaux")

    np.save(OUT_DIR / "usctimit_ema_f1_001_005_inversion.npy", ema)

    # Figure : les 12 canaux (ordre SPARC)
    fig, axes = plt.subplots(6, 2, figsize=(12, 9), sharex=True)
    for k, (name, ax) in enumerate(zip(SPARC_EMA_CHANNELS_12, axes.flat)):
        ax.plot(ema[:, k], lw=0.8)
        ax.set_title(name, fontsize=9)
        ax.grid(alpha=0.3)
    fig.suptitle("EMA estimés par SPARC — usctimit_ema_f1_001_005.wav (50 Hz)")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "figure_inversion.png", dpi=120)
    print(f"[demo_a] sorties     : {OUT_DIR}")


if __name__ == "__main__":
    main()
