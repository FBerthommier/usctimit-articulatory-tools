import sys
import subprocess
import torch
import numpy as np
import pandas as pd
from pathlib import Path
import warnings
from scipy.interpolate import interp1d
from scipy.signal import decimate
import cv2
import scipy.io
from scipy.stats import pearsonr, zscore

# -------------------------------
# Vérification version PyTorch
# -------------------------------
if torch.__version__ < "2.6":
    raise RuntimeError(
        f"PyTorch version {torch.__version__} détectée. Il faut PyTorch >= 2.6 pour charger WavLM."
    )

warnings.filterwarnings("ignore", message="Support for mismatched key_padding_mask and attn_mask is deprecated")

# -------------------------------
# Imports SPARC (package vendorisé dans <dépôt>/sparc) + configuration
# -------------------------------
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.usc import (add_repo_to_path, find_ffmpeg, linear_model_path,
                        outputs_dir, usc_dir)

add_repo_to_path()

import argparse

_parser = argparse.ArgumentParser(
    description="Estimation de qualité des EMA réalignés (corrélation EMA réf vs estimé).")
_parser.add_argument("--usc-timit-root", default=None,
                     help="Racine USC-TIMIT (défaut : $USCTIMIT_ROOT ou <dépôt>/USC-TIMIT/OneDrive_1_16-06-2025)")
_parser.add_argument("--speaker", default="F1", help="Locuteur USC-TIMIT (F1, F5, M1...)")
_parser.add_argument("--outputs-dir", default=None, help="Répertoire de sortie (défaut : $OUTPUTS_DIR ou <dépôt>/outputs)")
_parser.add_argument("--device", default="cpu", help="cpu ou cuda:0")
_args, _ = _parser.parse_known_args()

from sparc.src_extractor import SourceExtractor
from sparc.spk_encoder import SpeakerEncoder
from sparc.inversion import Inversion

ffmpeg_path = Path(find_ffmpeg())

# -------------------------------
# Chemins des modèles et données
# -------------------------------
linear_model_path = str(linear_model_path())
output_dir = outputs_dir(_args.outputs_dir)
device = _args.device

ema_wav_dir = usc_dir("ema_wav", speaker=_args.speaker, cli_root=_args.usc_timit_root)
tar_dir = usc_dir("mat", speaker=_args.speaker, cli_root=_args.usc_timit_root)

ESTIM_DIR = output_dir / "video" / f"{_args.speaker}ctw" / "ESTIM"
ESTIM_DIR.mkdir(parents=True, exist_ok=True)

feature_extractor = SourceExtractor(device=device)
speaker_encoder = SpeakerEncoder(spk_ft_ckpt=None, device=device)
inversion_model = Inversion(linear_model_path=linear_model_path, device=device)

# -------------------------------
# Fonctions utilitaires
# -------------------------------
def read_ema_file_usctimit(filepath):
    mat = scipy.io.loadmat(filepath)
    ema_key = [k for k in mat.keys() if not k.startswith("__")][0]
    ema_struct = mat[ema_key]

    channel_dict = {}
    for i in range(ema_struct.shape[1]):
        name_chan = ema_struct[0, i]['NAME'][0]
        if name_chan != 'AUDIO':
            srate = float(np.squeeze(ema_struct[0, i]['SRATE']))
            signal = np.array(ema_struct[0, i]['SIGNAL'], dtype=float)
            channel_dict[name_chan] = {'srate': srate, 'signal': signal}

    ema_blocks = {}
    for name in ['TT', 'TD', 'TB', 'JAW', 'UL', 'LL']:
        if name in channel_dict:
            sig = channel_dict[name]['signal'][:, :2]
            ema_blocks[name] = sig
        else:
            print(f"⚠️ Canal manquant : {name}")
    return ema_blocks, channel_dict


def normalize_per_track(x):
    x_norm = np.copy(x)
    for i in range(x.shape[1]):
        xi = x[:, i]
        m = np.nanmean(xi)
        s = np.nanstd(xi)
        x_norm[:, i] = (xi - m) / s if s > 0 else np.zeros_like(xi)
    return x_norm


def interpolate_nans(x):
    x_interp = np.copy(x)
    for i in range(x.shape[1]):
        xi = x[:, i]
        idx = np.arange(len(xi))
        mask = ~np.isnan(xi)
        if np.sum(mask) >= 2:
            x_interp[:, i] = np.interp(idx, idx[mask], xi[mask])
        else:
            x_interp[:, i] = np.zeros_like(xi)
    return x_interp


def upsample_ema_to_100Hz(tar_ema, fs_in=50, fs_out=100):
    n_in = len(tar_ema)
    t_in = np.arange(n_in) / fs_in
    t_out = np.arange(int(n_in * fs_out / fs_in)) / fs_out
    tar_ema_100Hz = np.zeros((len(t_out), tar_ema.shape[1]))
    for k in range(tar_ema.shape[1]):
        tar_ema_100Hz[:, k] = np.interp(t_out, t_in, tar_ema[:, k])
    return tar_ema_100Hz

# -------------------------------
# Boucle principale
# -------------------------------
ema_files = sorted(ema_wav_dir.glob("*.wav"))
tar_files = sorted(tar_dir.glob("*.mat"))
N = None
pairs = list(zip(ema_files[:N], tar_files[:N]))

for ref_wav_file, tar_file in pairs:
    print(f"\n🎵 Traitement paire : ref={ref_wav_file.name}  |  tar={tar_file.name}")

    # 1️⃣ Estimation SPARC (≈50 Hz)
    features_ref = feature_extractor([ref_wav_file])
    ref_ema_outputs = inversion_model._extract_ema(wavs=features_ref.get("wav"), outputs=features_ref)
    ref_ema = ref_ema_outputs.get("ema")
    if ref_ema.ndim == 3 and ref_ema.shape[0] == 1:
        ref_ema = ref_ema[0]

    # 2️⃣ Lecture EMA réelle (100 Hz)
    tar_ema_dict, _ = read_ema_file_usctimit(str(tar_file))
    tar_ema = np.hstack([tar_ema_dict[k] for k in ['TT', 'TD', 'TB', 'JAW', 'UL', 'LL']])
    tar_ema = interpolate_nans(tar_ema)

    # Décimation du tar_ema à 50 Hz pour comparaison
    tar_ema_50Hz = decimate(tar_ema, 2, axis=0, zero_phase=True)

    # Normalisation
    ref_norm = normalize_per_track(ref_ema)
    # On supprime la renormalisation
    # tar_norm = normalize_per_track(tar_ema_50Hz)

    # Alignement
    L = min(len(ref_norm), len(tar_ema_50Hz))
    n_channels = min(ref_norm.shape[1], tar_ema_50Hz.shape[1])
    ref, tar = ref_norm[:L, :n_channels], tar_ema_50Hz[:L, :n_channels]

    # Corrélations et inversion
    corrs = []
    for i in range(n_channels):
        r = np.corrcoef(ref[:, i], tar[:, i])[0, 1]
        if np.isnan(r): r = 0
        if r < 0:
            ref[:, i] = -ref[:, i]
            r = -r
        corrs.append(r)
    print("→ Corrélations (après inversion éventuelle) :", np.round(corrs, 3))

    # 🔁 Renormalisation sur l’échelle tar_ema
    ref_renorm = np.copy(ref)
    for i in range(n_channels):
        m_t, s_t = np.nanmean(tar[:, i]), np.nanstd(tar[:, i])
        m_r, s_r = np.nanmean(ref[:, i]), np.nanstd(ref[:, i])
        ref_renorm[:, i] = (ref[:, i] - m_r) / s_r * s_t + m_t if s_r > 0 else m_t

    # Suréchantillonnage 50 → 100 Hz
    ref_100Hz = upsample_ema_to_100Hz(ref_renorm, fs_in=50, fs_out=100)

    # Reconstruction par canaux
    estim_dict = {}
    labels = ["TT", "TD", "TB", "JAW", "UL", "LL"]
    for i, name in enumerate(labels):
        estim_dict[name] = ref_100Hz[:, 2*i:2*i+2]

    out_file = ESTIM_DIR / (ref_wav_file.stem + ".npy")
    np.save(out_file, estim_dict)
    print(f"✅ Sauvegardé : {out_file}")

print("\n🎯 Traitement terminé avec succès.")
