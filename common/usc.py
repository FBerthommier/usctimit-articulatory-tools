# -*- coding: utf-8 -*-
"""Shared constants and path resolution for usctimit-articulatory-tools.

Centralizes:
  - the root of the USC-TIMIT corpus (CLI > ``USCTIMIT_ROOT`` env variable >
    ``<repo>/USC-TIMIT/OneDrive_1_16-06-2025``) ;
  - the ffmpeg path (CLI > ``FFMPEG_PATH`` > PATH) ;
  - the output directory (CLI > ``OUTPUTS_DIR`` > ``<repo>/outputs``) ;
  - the EMA constants duplicated across scripts: USC-TIMIT sensors,
    SPARC channels (12), 9-parameter selection (TTx..LA), sampling
    frequencies (native EMA .mat 200 Hz, SPARC 50 Hz, MRI video 25 Hz).
"""
from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SPARC_PKG_DIR = REPO_ROOT / "sparc"          # folder containing the ``sparc`` package
DEFAULT_USC_ROOT = REPO_ROOT / "USC-TIMIT" / "OneDrive_1_16-06-2025"

# ------------------------------------------------------------------
# EMA constants / frequencies
# ------------------------------------------------------------------

# Sensors of the USC-TIMIT .mat (EMA structure order), each sensor (N, 2) -> 12 raw channels
USC_EMA_SENSORS = ["TT", "TD", "TB", "JAW", "UL", "LL"]

# EMA channels estimated by SPARC (model output order, 50 Hz)
SPARC_EMA_CHANNELS_12 = ["TDX", "TDY", "TBX", "TBY", "TTX", "TTY",
                         "LIX", "LIY", "ULX", "ULY", "LLX", "LLY"]

# 9-parameter selection derived from the 12 channels (cf. experimental/View3DMRIema.py)
EMA_CHANNELS_9 = ["TTx", "TTy", "TDx", "TDy", "TBx", "TBy", "JAW", "LP", "LA"]
#   JAW = norm(JAWx, JAWy) ; LP = (ULx + LLx) / 2 ; LA = ||UL - LL||

FS_EMA_USC = 100.08   # Hz, native frequency of the USC-TIMIT .mat files (SRATE read from each file)
FS_EMA_SPARC = 50.0   # Hz, SPARC output (articulatory features)
FS_VIDEO_MRI = 25.0   # Hz, MRI videos avi_25Hz


def ema12_to_9(data12: np.ndarray) -> np.ndarray:
    """Reduce 12 SPARC/USC channels to the 9 EMA_CHANNELS_9 parameters.

    data12 : array (12, n) ordered as SPARC_EMA_CHANNELS_12
    (TDX, TDY, TBX, TBY, TTX, TTY, LIX, LIY, ULX, ULY, LLX, LLY).
    Returns (9, n): TTx, TTy, TDx, TDy, TBx, TBy, JAW, LP, LA.
    """
    TDX, TDY, TBX, TBY, TTX, TTY, LIX, LIY, ULX, ULY, LLX, LLY = data12
    JAW = np.sqrt(LIX**2 + LIY**2)                      # jaw opening
    LP = (ULX + LLX) / 2                                # lip protrusion
    LA = np.sqrt((ULX - LLX)**2 + (ULY - LLY)**2)       # lip aperture
    return np.vstack([TTX, TTY, TDX, TDY, TBX, TBY, JAW, LP, LA])


def lip_params(UL: np.ndarray, LL: np.ndarray):
    """LP / LA from the lip sensors (N, 2) of a USC-TIMIT .mat."""
    ULx, ULy = UL[:, 0], UL[:, 1]
    LLx, LLy = LL[:, 0], LL[:, 1]
    LP = (ULx + LLx) / 2
    LA = np.sqrt((ULx - LLx)**2 + (ULy - LLy)**2)
    return LP, LA


# ------------------------------------------------------------------
# Path resolution (CLI > environment variable > default)
# ------------------------------------------------------------------


def usc_timit_root(cli_value=None) -> Path:
    """Root of the extracted USC-TIMIT corpus."""
    if cli_value:
        return Path(cli_value)
    env = os.environ.get("USCTIMIT_ROOT")
    if env:
        return Path(env)
    return DEFAULT_USC_ROOT


_USC_SUBDIRS = {
    # key        subfolder (relative to <root>/{EMA,MRI}/Data/<speaker>)
    "ema_wav": ("EMA", "wav"),
    "mat": ("EMA", "mat"),
    "trans": ("EMA", "trans"),
    "mri_wav": ("MRI", "wav"),
    "mri_wav2": ("MRI", "wav2"),
    "mri_trans": ("MRI", "trans"),
    "mri_avi": ("MRI", "avi_25Hz"),
    "mri_avi_audio": ("MRI", "avi_withaudio"),
}


def usc_dir(kind: str, speaker: str = "F1", root=None, cli_root=None) -> Path:
    """Standard subfolder of the USC-TIMIT corpus.

    kind : ema_wav | mat | trans | mri_wav | mri_wav2 | mri_trans |
           mri_avi | mri_avi_audio
    """
    try:
        modality, sub = _USC_SUBDIRS[kind]
    except KeyError:
        raise ValueError(f"unknown kind: {kind!r} (expected: {sorted(_USC_SUBDIRS)})")
    base = root if root is not None else usc_timit_root(cli_root)
    return Path(base) / modality / "Data" / speaker / sub


def linear_model_path(cli_value=None) -> Path:
    """SPARC linear inversion model (wavlm_large-9_cut-10_mngu_linear.pkl)."""
    if cli_value:
        return Path(cli_value)
    env = os.environ.get("SPARC_LINEAR_MODEL")
    if env:
        return Path(env)
    return REPO_ROOT / "models" / "wavlm_large-9_cut-10_mngu_linear.pkl"


def find_ffmpeg(cli_value=None) -> str:
    """Path to the ffmpeg executable (CLI > FFMPEG_PATH > PATH)."""
    if cli_value:
        return str(Path(cli_value))
    env = os.environ.get("FFMPEG_PATH")
    if env:
        return env
    found = shutil.which("ffmpeg")
    if found:
        return found
    raise FileNotFoundError(
        "ffmpeg not found: install it, add it to the PATH, or set "
        "FFMPEG_PATH / --ffmpeg."
    )


def outputs_dir(cli_value=None) -> Path:
    """Output directory of the pipelines (gitignored)."""
    if cli_value:
        return Path(cli_value)
    env = os.environ.get("OUTPUTS_DIR")
    if env:
        return Path(env)
    return REPO_ROOT / "outputs"


def add_repo_to_path() -> None:
    """Make the ``sparc`` package (vendored) and ``common`` importable."""
    for p in (str(SPARC_PKG_DIR), str(REPO_ROOT)):
        if p not in sys.path:
            sys.path.insert(0, p)
