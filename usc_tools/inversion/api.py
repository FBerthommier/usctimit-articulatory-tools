# -*- coding: utf-8 -*-
"""SPARC inversion API: wav -> EMA (L, 12) @ 50 Hz, with .npy caching.

Extracted from usc_tools/render/video_ema_irm.py (operation 2 restructure);
the numerical pipeline is identical to the batch scripts (SourceExtractor +
Inversion on the vendored sparc package). torch / WavLM are imported lazily
so that this module can be imported on torch-free environments (the call
still requires them).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np


def sparc_inversion(wav_path, cache_path, device="cpu"):
    """SPARC inversion of one wav -> EMA trajectory (L, 12) @ 50 Hz.

    wav_path : audio file of one sentence (EMA or MRI session).
    cache_path: .npy file; if it exists the inversion is skipped and the
      cached array is returned (second call < 1 s), otherwise it is written.
    device: "cpu" or "cuda:0" (torch device for WavLM).
    """
    cache_path = Path(cache_path)
    if cache_path.exists():
        print(f"[ctw] cache: {cache_path.name}")
        return np.load(cache_path)

    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from common.usc import add_repo_to_path
    add_repo_to_path()   # vendored sparc package + repo root

    from sparc.src_extractor import SourceExtractor
    from sparc.inversion import Inversion

    fx = SourceExtractor(device=device)
    inv = Inversion(linear_model_path=_linear_model(), device=device)
    feats = fx([str(wav_path)])
    ema = inv._extract_ema(wavs=feats.get("wav"), outputs=feats).get("ema")
    ema = ema[0] if ema.ndim == 3 else ema
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache_path, ema)
    return ema


def _linear_model():
    """Path of the SPARC linear model (CLI > $SPARC_LINEAR_MODEL > models/)."""
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from common.usc import linear_model_path
    return str(linear_model_path())