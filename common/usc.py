# -*- coding: utf-8 -*-
"""Constantes et résolution de chemins partagées pour usctimit-articulatory-tools.

Centralise :
  - la racine de la base USC-TIMIT (CLI > variable d'env ``USCTIMIT_ROOT`` >
    ``<dépôt>/USC-TIMIT/OneDrive_1_16-06-2025``) ;
  - le chemin de ffmpeg (CLI > ``FFMPEG_PATH`` > PATH) ;
  - le répertoire de sortie (CLI > ``OUTPUTS_DIR`` > ``<dépôt>/outputs``) ;
  - les constantes EMA dupliquées entre scripts : capteurs USC-TIMIT,
    canaux SPARC (12), sélection 9 paramètres (TTx..LA), fréquences
    d'échantillonnage (EMA .mat 200 Hz natif, SPARC 50 Hz, vidéo MRI 25 Hz).
"""
from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SPARC_PKG_DIR = REPO_ROOT / "sparc"          # dossier contenant le package ``sparc``
DEFAULT_USC_ROOT = REPO_ROOT / "USC-TIMIT" / "OneDrive_1_16-06-2025"

# ------------------------------------------------------------------
# Constantes EMA / fréquences
# ------------------------------------------------------------------

# Capteurs du .mat USC-TIMIT (ordre de la structure EMA), chaque capteur (N, 2) -> 12 canaux bruts
USC_EMA_SENSORS = ["TT", "TD", "TB", "JAW", "UL", "LL"]

# Canaux EMA estimés par SPARC (ordre de sortie du modèle, 50 Hz)
SPARC_EMA_CHANNELS_12 = ["TDX", "TDY", "TBX", "TBY", "TTX", "TTY",
                         "LIX", "LIY", "ULX", "ULY", "LLX", "LLY"]

# Sélection 9 paramètres dérivés des 12 canaux (cf. view3d/View3DMRIema.py)
EMA_CHANNELS_9 = ["TTx", "TTy", "TDx", "TDy", "TBx", "TBy", "JAW", "LP", "LA"]
#   JAW = norme(JAWx, JAWy) ; LP = (ULx + LLx) / 2 ; LA = ||UL - LL||

FS_EMA_USC = 100.08   # Hz, fréquence native des .mat USC-TIMIT (SRATE lu dans chaque fichier)
FS_EMA_SPARC = 50.0   # Hz, sortie SPARC (features articulatoires)
FS_VIDEO_MRI = 25.0   # Hz, vidéos IRM avi_25Hz


def ema12_to_9(data12: np.ndarray) -> np.ndarray:
    """Réduit 12 canaux SPARC/USC vers les 9 paramètres EMA_CHANNELS_9.

    data12 : array (12, n) ordonné comme SPARC_EMA_CHANNELS_12
    (TDX, TDY, TBX, TBY, TTX, TTY, LIX, LIY, ULX, ULY, LLX, LLY).
    Retourne (9, n) : TTx, TTy, TDx, TDy, TBx, TBy, JAW, LP, LA.
    """
    TDX, TDY, TBX, TBY, TTX, TTY, LIX, LIY, ULX, ULY, LLX, LLY = data12
    JAW = np.sqrt(LIX**2 + LIY**2)                      # ouverture mâchoire
    LP = (ULX + LLX) / 2                                # protrusion labiale
    LA = np.sqrt((ULX - LLX)**2 + (ULY - LLY)**2)       # ouverture labiale
    return np.vstack([TTX, TTY, TDX, TDY, TBX, TBY, JAW, LP, LA])


def lip_params(UL: np.ndarray, LL: np.ndarray):
    """LP / LA depuis les capteurs lèvres (N, 2) d'un .mat USC-TIMIT."""
    ULx, ULy = UL[:, 0], UL[:, 1]
    LLx, LLy = LL[:, 0], LL[:, 1]
    LP = (ULx + LLx) / 2
    LA = np.sqrt((ULx - LLx)**2 + (ULy - LLy)**2)
    return LP, LA


# ------------------------------------------------------------------
# Résolution de chemins (CLI > variable d'environnement > défaut)
# ------------------------------------------------------------------


def usc_timit_root(cli_value=None) -> Path:
    """Racine de la base USC-TIMIT décompressée."""
    if cli_value:
        return Path(cli_value)
    env = os.environ.get("USCTIMIT_ROOT")
    if env:
        return Path(env)
    return DEFAULT_USC_ROOT


_USC_SUBDIRS = {
    # clé        sous-dossier (relatif à <root>/{EMA,MRI}/Data/<speaker>)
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
    """Sous-dossier standard de la base USC-TIMIT.

    kind : ema_wav | mat | trans | mri_wav | mri_wav2 | mri_trans |
           mri_avi | mri_avi_audio
    """
    try:
        modality, sub = _USC_SUBDIRS[kind]
    except KeyError:
        raise ValueError(f"kind inconnu : {kind!r} (attendu : {sorted(_USC_SUBDIRS)})")
    base = root if root is not None else usc_timit_root(cli_root)
    return Path(base) / modality / "Data" / speaker / sub


def linear_model_path(cli_value=None) -> Path:
    """Modèle linéaire d'inversion SPARC (wavlm_large-9_cut-10_mngu_linear.pkl)."""
    if cli_value:
        return Path(cli_value)
    env = os.environ.get("SPARC_LINEAR_MODEL")
    if env:
        return Path(env)
    return REPO_ROOT / "models" / "wavlm_large-9_cut-10_mngu_linear.pkl"


def find_ffmpeg(cli_value=None) -> str:
    """Chemin de l'exécutable ffmpeg (CLI > FFMPEG_PATH > PATH)."""
    if cli_value:
        return str(Path(cli_value))
    env = os.environ.get("FFMPEG_PATH")
    if env:
        return env
    found = shutil.which("ffmpeg")
    if found:
        return found
    raise FileNotFoundError(
        "ffmpeg introuvable : installez-le, ajoutez-le au PATH, ou définissez "
        "FFMPEG_PATH / --ffmpeg."
    )


def outputs_dir(cli_value=None) -> Path:
    """Répertoire de sortie des pipelines (gitignoré)."""
    if cli_value:
        return Path(cli_value)
    env = os.environ.get("OUTPUTS_DIR")
    if env:
        return Path(env)
    return REPO_ROOT / "outputs"


def add_repo_to_path() -> None:
    """Rend importables le package ``sparc`` (vendorisé) et ``common``."""
    for p in (str(SPARC_PKG_DIR), str(REPO_ROOT)):
        if p not in sys.path:
            sys.path.insert(0, p)
