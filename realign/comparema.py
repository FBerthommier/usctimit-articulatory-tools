import sys
import subprocess
import torch
import numpy as np
import pandas as pd
from pathlib import Path
import warnings
from scipy.interpolate import interp1d
from scipy.signal import decimate, resample
from scipy.stats import pearsonr, zscore
import matplotlib.pyplot as plt
import cv2
import scipy.io
from dtw import dtw
from tslearn.metrics import ctw_path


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
    description="Comparaison EMA de référence vs EMA SPARC/DTW (figures et corrélations).")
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
output_dir = outputs_dir(_args.outputs_dir) / "video" / f"{_args.speaker}ctw" / "SPARCdtw2"

output_dir.mkdir(parents=True, exist_ok=True)

device = _args.device

# -------------------------------
# Dossiers EMA (réf) et MRI (cible)
# -------------------------------

# ON INVERSE CIBLE ET TARGET : la référence est le wav2 extrait des avi MRI
ema_wav_dir = usc_dir("mri_wav2", speaker=_args.speaker, cli_root=_args.usc_timit_root)

# La cible est le wav EMA
tar_dir = usc_dir("ema_wav", speaker=_args.speaker, cli_root=_args.usc_timit_root)
    
# -------------------------------
# Initialisation des extracteurs
# -------------------------------
feature_extractor = SourceExtractor(device=device)
speaker_encoder = SpeakerEncoder(spk_ft_ckpt=None, device=device)
inversion_model = Inversion(linear_model_path=linear_model_path, device=device)

# -------------------------------
# Normalisation (z-score par piste)
# -------------------------------
def normalize_per_track(x):
    """Z-score par colonne, en ignorant les NaN."""
    if x is None:
        return None
    x_norm = np.array(x, dtype=float, copy=True)
    if x_norm.ndim == 1:
        x_norm = x_norm[:, None]
    for i in range(x_norm.shape[1]):
        xi = x_norm[:, i]
        m = np.nanmean(xi)
        s = np.nanstd(xi)
        if s == 0 or np.isnan(s):
            x_norm[:, i] = 0
        else:
            x_norm[:, i] = (xi - m) / s
    return x_norm

# -------------------------------
# Interpolation NaN
# -------------------------------
def interpolate_nans(x):
    """Interpolation simple sur NaN par colonne."""
    if x is None:
        return None
    x_interp = np.array(x, dtype=float, copy=True)
    if x_interp.ndim == 1:
        x_interp = x_interp[:, None]
    for i in range(x_interp.shape[1]):
        xi = x_interp[:, i]
        n = len(xi)
        idx = np.arange(n)
        mask = ~np.isnan(xi)
        if np.sum(mask) < 2:
            x_interp[:, i] = np.zeros_like(xi)
        else:
            x_interp[:, i] = np.interp(idx, idx[mask], xi[mask])
    return x_interp


# -------------------------------
# Lecture EMA USC-TIMIT (.mat)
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

# -------------------------------
# Application du chemin CTW
# -------------------------------

def apply_ctw_path(ref_ema, target_ema, return_path=False):
    """
    Version CTW où le signal aligné est reconstruit sur la grille temporelle de target_ema.
    Autrement dit : ref_ema est warpé vers target_ema.
    """
    # CTW path
    result = ctw_path(ref_ema, target_ema)
    path = result[0] if isinstance(result, tuple) else result
    path = path.path_ if hasattr(path, 'path_') else path
    path_list = list(path)

    # Décomposition des index ref/target
    idx_ref, idx_tar = zip(*path_list)
    idx_ref = np.array(idx_ref)
    idx_tar = np.array(idx_tar)

    T_tar = target_ema.shape[0]
    D = ref_ema.shape[1]

    # aligné = ref_ema warpé vers la temporalité de target_ema
    aligned = np.zeros((T_tar, D))

    # Pour chaque frame de target, moyennage des frames ref correspondantes
    for t in range(T_tar):
        indices = np.where(idx_tar == t)[0]
        if len(indices) > 0:
            aligned[t] = np.mean(ref_ema[idx_ref[indices]], axis=0)
        else:
            aligned[t] = np.nan  # trou, sera interpolé

    # Interpolation des trous
    for d in range(D):
        column = aligned[:, d]
        valid = ~np.isnan(column)
        if not valid.any():
            continue
        if valid.sum() < T_tar:
            aligned[:, d] = np.interp(
                np.arange(T_tar),
                np.where(valid)[0],
                column[valid]
            )

    # Format du chemin renvoyé
    # path_matrix = np.vstack([idx_tar, idx_ref]).T  # ATTENTION RENVERSEMENT
    path_matrix = np.vstack([idx_ref, idx_tar]).T  # RENVERSEMENT LAISSE PAR INADVERTENCE

    if return_path:
        return aligned, path_matrix
    else:
        return aligned, path_matrix

def compare_and_plot(ref, tar_aligned, ref_wav_file, tar_file, fps=50.0):
    """
    Compare ref_ema et tar_aligned (qui a la longueur du target)
    Affiche les signaux + corrélations canal par canal.
    """

    # ------------------------------
    # 1) Mise à l’échelle temporelle de ref vers la taille de tar_aligned
    # ------------------------------
    T_tar = tar_aligned.shape[0]
    T_ref = ref.shape[0]
    n_channels = ref.shape[1]

    t_ref_original = np.arange(T_ref)
    t_ref_warped = np.linspace(0, T_ref - 1, T_tar)

    ref_resampled = np.zeros((T_tar, n_channels))
    for ch in range(n_channels):
        ref_resampled[:, ch] = np.interp(t_ref_warped, t_ref_original, ref[:, ch])

    # ------------------------------
    # 2) Corrélations canal-par-canal
    #    après mise à l’échelle de ref
    # ------------------------------
    corrs = []
    for ch in range(n_channels):
        r = np.corrcoef(ref_resampled[:, ch], tar_aligned[:, ch])[0, 1]
        corrs.append(r)

        # 🔄 Inversion si r < 0
        if r < 0:
            ref_resampled[:, ch] = -ref_resampled[:, ch]

    corrs = np.array(corrs)
    print("Corrélations canal-par-canal :", corrs)

    # ------------------------------
    # 3) Temps
    # ------------------------------
    t = np.arange(T_tar) / fps  # même longueur pour les deux signaux

    # ------------------------------
    # 4) AFFICHAGE
    # ------------------------------
    ncols = 2
    nrows = int(np.ceil(n_channels / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(12, 2.3 * nrows), sharex=True)
    axes = np.array(axes).reshape(-1)

    for ch in range(n_channels):
        ax = axes[ch]
        ax.plot(t, ref_resampled[:, ch], label="ref_ema (resampled)", color="tab:blue", alpha=0.8)
        ax.plot(t, tar_aligned[:, ch], label="tar_ema (CTW target-length)", color="tab:green", alpha=0.7)
        ax.set_ylabel(f"Ch{ch+1}")
        ax.legend(loc="upper right", fontsize=8)
        ax.grid(True)

    # Cacher les éventuels axes inutilisés
    for j in range(n_channels, len(axes)):
        axes[j].axis("off")

    for ax in axes[-ncols:]:
        ax.set_xlabel("Temps (s)")

    plt.suptitle(f"Alignement CTW (ref → target) : {ref_wav_file.name} → {tar_file.name}", fontsize=12)
    plt.tight_layout()
    plt.show()

    return corrs, ref_resampled

# -------------------------------
# Boucle principale
# -------------------------------
ema_files = sorted(ema_wav_dir.glob("*.wav"))
tar_files = sorted(tar_dir.glob("*.wav"))

assert len(ema_files) ==  len(tar_files), \
    "Mismatch entre le nombre de fichiers ref wav / tar wav"

doublets = list(zip(ema_files, tar_files))
print(f"{len(doublets)} doublets trouvés.")

for ref_wav_file, tar_file in doublets:

    print(f"\n🎵 Traitement :")
    print(f"   ref wav : {ref_wav_file.name}")
    print(f"   tar wav : {tar_file.name}")

    # ============================================================
    # 1) EMA estimée – REF
    # ============================================================
    features_ref = feature_extractor([ref_wav_file])
    ref_ema_outputs = inversion_model._extract_ema(
        wavs=features_ref.get("wav"),
        outputs=features_ref
    )
    ref_ema = ref_ema_outputs.get("ema", None)
    if ref_ema is not None and ref_ema.ndim == 3:
        ref_ema = ref_ema[0]

    # ============================================================
    # 2) EMA estimée – TAR
    # ============================================================
    features_tar = feature_extractor([tar_file])
    tar_ema_outputs = inversion_model._extract_ema(
        wavs=features_tar.get("wav"),
        outputs=features_tar
    )
    tar_ema = tar_ema_outputs.get("ema", None)
    if tar_ema is not None and tar_ema.ndim == 3:
        tar_ema = tar_ema[0]

    if ref_ema is None or tar_ema is None:
        raise RuntimeError("Impossible d'extraire les EMA estimées ref/tar.")

    # ============================================================
    # 5) Prétraitement pour CTW
    # ============================================================
    ref_ema = interpolate_nans(ref_ema)
    tar_ema = interpolate_nans(tar_ema)
    
    # ============================================================
    # Ajustement des longueurs AVANT CTW
    # ============================================================
    len_ref_est = ref_ema.shape[0]
    len_tar = tar_ema.shape[0]

    print(f"📏 Longueurs temporelles :")
    print(f"   EMA estimée REF : {len_ref_est}")
    print(f"   EMA estimée TAR : {len_tar}")

    ref = normalize_per_track(ref_ema)
    tar = normalize_per_track(tar_ema)
    
    # REMPLACEMENT DU BLOC D'application externe
    ref_ema_on_tar, path_ctw = apply_ctw_path(ref_ema, tar_ema, return_path=True)
    # if 1: # Démarche argumentée
        # # ============================================================
        # # 6) CTW : calcul du chemin à partir de l'EMA estimée
        # # ============================================================
        # # ref -> source à warpé
        # # tar -> target (grille finale)
        # _, path_ctw = apply_ctw_path(ref_ema, tar_ema, return_path=True)

        # # Indices de correspondance
        # source_idx = path_ctw[:, 0]
        # target_idx = path_ctw[:, 1]

        # # ============================================================
        # # 7) Application du chemin CTW à l’EMA réelle
        # #    → projection sur la timeline de tar_ema (grille target)
        # # ============================================================
        # ref_ema_on_tar = np.zeros((tar_ema.shape[0], ref_ema.shape[1]))

        # for t in range(tar_ema.shape[0]):
            # hits = np.where(target_idx == t)[0]
            # if len(hits) > 0:
                # ref_ema_on_tar[t] = np.mean(ref_ema[source_idx[hits]], axis=0)
            # else:
                # ref_ema_on_tar[t] = np.nan  # trou, sera interpolé ensuite

        # # Interpolation des NaN pour combler les trous
        # for d in range(ref_ema_on_tar.shape[1]):
            # column = ref_ema_on_tar[:, d]
            # valid = ~np.isnan(column)
            # if valid.sum() < len(column):
                # ref_ema_on_tar[:, d] = np.interp(
                    # np.arange(len(column)),
                    # np.where(valid)[0],
                    # column[valid]
                # )
        # # (optionnel mais recommandé)
        # ref_ema_on_tar = interpolate_nans(ref_ema_on_tar)
    # else:
        # # ============================================================
        # # 6) CTW (chemin uniquement)
        # #    ref → tar  (CTW utilisé comme mapping)
        # # ============================================================
        # _, path_ctw = apply_ctw_path(ref, tar)

        # idx_ref = path_ctw[:, 0]
        # idx_tar = path_ctw[:, 1]

        # # ============================================================
        # # 7) Application du chemin CTW à l’EMA réelle
        # #    → reconstruction explicite sur la timeline TAR
        # # ============================================================
        # T_tar = tar_ema.shape[0]
        # D = ref_ema_mat.shape[1]

        # ref_ema_mat_on_tar = np.zeros((T_tar, D), dtype=ref_ema_mat.dtype)
        # ref_ema_mat_on_tar[:] = np.nan

        # for t in range(T_tar):
            # hits = np.where(idx_tar == t)[0]

            # if len(hits) > 0:
                # r_idx = idx_ref[hits]

                # # Sécurité indices
                # r_idx = r_idx[r_idx < ref_ema_mat.shape[0]]

                # if len(r_idx) > 0:
                    # ref_ema_mat_on_tar[t] = np.mean(ref_ema_mat[r_idx], axis=0)
            # else:
                # # propagation temporelle (comme MRI → EMA)
                # if t > 0:
                    # ref_ema_mat_on_tar[t] = ref_ema_mat_on_tar[t - 1]

        # # (optionnel mais recommandé)
        # ref_ema_mat_on_tar = interpolate_nans(ref_ema_mat_on_tar)

    # ============================================================
    # 8) Sauvegarde
    # ============================================================
    output_name = tar_file.stem + ".npy"
    output_path = output_dir / output_name

    np.save(output_path, ref_ema_on_tar)

    print(f"💾 Sauvegardé : {output_path}")

print("\n🎯 Traitement batch terminé avec alignement CTW cohérent.")

# ema_files = sorted(ema_wav_dir.glob("*.wav"))

# ema_mat_files = sorted(ema_mat_dir.glob("*.mat"))
    
# tar_files = sorted(tar_dir.glob("*.wav"))
# # pairs = list(zip(ema_files[:1], tar_files[:1]))  # 1 paire pour test
# pairs = list(zip(ema_files, tar_files))
# print(f"{len(pairs)} paires trouvées.")

# for ref_wav_file, tar_file in pairs:
    # print(f"\n🎵 Traitement paire : ref={ref_wav_file.name}  |  tar={tar_file.name}")

    # # --- Extraction EMA estimée ---    
    # features_ref = feature_extractor([ref_wav_file])
    # ref_ema_outputs = inversion_model._extract_ema(wavs=features_ref.get("wav"), outputs=features_ref)
    # ref_ema = ref_ema_outputs.get("ema", None)
    # if ref_ema is not None and ref_ema.ndim == 3 and ref_ema.shape[0] == 1:
        # ref_ema = ref_ema[0]

    # features_tar = feature_extractor([tar_file])
    # tar_ema_outputs = inversion_model._extract_ema(wavs=features_tar.get("wav"), outputs=features_tar)
    # tar_ema = tar_ema_outputs.get("ema", None)
    # if tar_ema is not None and tar_ema.ndim == 3 and tar_ema.shape[0] == 1:
        # tar_ema = tar_ema[0]
        
    # # --- Extraction EMA réelle ---
    # # Lecture ref_ema (100 Hz - Fichier mat)
    # # ref_ema_dict, ref_meta = read_ema_file_usctimit(str(ema_files))
    # ref_ema_dict, ref_meta = read_ema_file_usctimit(ema_files[0])
    # ref_ema_raw = np.hstack([ref_ema_dict[k] for k in ['TT', 'TD', 'TB', 'JAW', 'UL', 'LL']])
    # # Interpolation NaN
    # ref_ema_interp = interpolate_nans(ref_ema_raw)
    # # Décimation 100 → 50 Hz
    # ref_ema_mat = decimate(ref_ema_interp, 2, axis=0, zero_phase=True)

    # if ref_ema is None or tar_ema is None:
        # raise RuntimeError("Impossible d'extraire les EMA ref/tar.")

    # # --- Interpolation NaN ---
    # ref_ema = interpolate_nans(ref_ema)
    # tar_ema = interpolate_nans(tar_ema)

    # # --- Normalisation ---
    # ref = normalize_per_track(ref_ema)
    # tar = normalize_per_track(tar_ema)
    # n_channels = min(ref.shape[1], tar.shape[1])
    
    # # Extraction du pathway et application
    # _ , ctw_path = apply_ctw_path(ref, tar)
    # # print(ctw_path.shape[0])
    # # print(len(tar_aligned)); print(len(ref)); print(len(tar))
    
    # assert ref_ema_mat.shape[0] == ref_ema.shape[0], \
    # "ref_ema_true et ref_ema doivent avoir la même longueur temporelle"
    
    # ref_idx = ctw_path[:, 0]
    # tar_idx = ctw_path[:, 1]

    # ref_ema_mat_on_tar = np.zeros_like(tar_ema)

    # for r_i, t_i in zip(ref_idx, tar_idx):
        # ref_ema_mat_on_tar[t_i] = ref_ema_mat[r_i]

    
    # if 0: # version d'essai
        # compare_and_plot(tar, tar_aligned, ref_wav_file, tar_file, fps=50.0) 

        # output_name = tar_file.stem + "_ctw_aligned.npy"

        # np.save(output_name, tar_aligned)  # fichier utilisé pour la visualisation
    # else: # Version batch
        # # Nom du fichier aligné basé sur tar_file.stem
        # # output_name = tar_file.stem + ".npy"  # "_ctw_aligned.npy" # SPARC vs. SPARCdtw
        # # output_name = ref_wav_file.stem + ".npy"  # SPARCema
        # output_name = ref_ema_file.stem + ".npy"  # EMA

        # # Chemin complet du fichier à sauvegarder
        # output_path = output_dir / output_name

        # # Sauvegarde
        # # np.save(output_path, tar_aligned) # SPARCdtw
        # # np.save(output_path, tar) # SPARC
        # # np.save(output_path, ref) # SPARCema
        # np.save(output_path, ref_ema_mat_on_tar) # EMA
        
# print(f"Fichier sauvegardé dans : {output_path}")
        
    # # --- Sauvegarde ---
    # # np.save(tar_file.with_name(tar_file.stem + "_ctw_aligned.npy"), tar_aligned)
    # # print(f"💾 Fichier aligné sauvegardé : {tar_file.stem}_ctw_aligned.npy")
    # # output_name = tar_file.stem + "_ctw_aligned.npy"
    # # np.save(output_name, tar_aligned)
    # # Sauvegarde de la référence
    # # output_name = ref_wav_file.stem + "_ref.npy"
    # # np.save(output_name, ref)

# print("\n🎯 Traitement batch terminé avec alignement CTW cohérent.")
