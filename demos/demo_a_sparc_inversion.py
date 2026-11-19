# -*- coding: utf-8 -*-
"""Demo (a) — SPARC extraction + wav→EMA inversion on usctimit_ema_f1_001_005.wav.

Single-file equivalent of the inversion step of usc_tools/align/batch_dtw2ema.py
(now also available as usc_tools.inversion.api.sparc_inversion).
Outputs in outputs/demo_a/:
  - usctimit_ema_f1_001_005_inversion.npy  (12-channel EMA @ 50 Hz)
  - figure_inversion.png

Prerequisites: torch>=2.6, transformers (WavLM downloaded on first call),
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
    raise RuntimeError(f"PyTorch {torch.__version__} < 2.6 required for WavLM.")

from sparc.src_extractor import SourceExtractor
from sparc.inversion import Inversion

WAV = REPO / "tests" / "usctimit_ema_f1_001_005.wav"
OUT_DIR = REPO / "outputs" / "demo_a"


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"[demo_a] wav         : {WAV}")
    print(f"[demo_a] model      : {linear_model_path()}")
    if not linear_model_path().exists():
        sys.exit("Missing linear model — see models/README.md")

    device = "cpu"
    feature_extractor = SourceExtractor(device=device)
    inversion_model = Inversion(linear_model_path=str(linear_model_path()), device=device)

    print("[demo_a] WavLM feature extraction + linear inversion ...")
    features = feature_extractor([WAV])
    ema_out = inversion_model._extract_ema(wavs=features.get("wav"), outputs=features)
    ema = ema_out.get("ema")
    if ema.ndim == 3 and ema.shape[0] == 1:
        ema = ema[0]
    print(f"[demo_a] estimated EMA: shape {ema.shape} @ 50 Hz "
          f"(~{ema.shape[0] / 50:.1f} s), 12 channels")

    np.save(OUT_DIR / "usctimit_ema_f1_001_005_inversion.npy", ema)

    # Figure: the 12 channels (SPARC order)
    fig, axes = plt.subplots(6, 2, figsize=(12, 9), sharex=True)
    for k, (name, ax) in enumerate(zip(SPARC_EMA_CHANNELS_12, axes.flat)):
        ax.plot(ema[:, k], lw=0.8)
        ax.set_title(name, fontsize=9)
        ax.grid(alpha=0.3)
    fig.suptitle("EMA estimated by SPARC — usctimit_ema_f1_001_005.wav (50 Hz)")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "figure_inversion.png", dpi=120)
    print(f"[demo_a] outputs     : {OUT_DIR}")


if __name__ == "__main__":
    main()
