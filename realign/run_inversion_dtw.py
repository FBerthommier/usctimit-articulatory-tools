import sys
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
# from dtw import dtw
import warnings
from sklearn.metrics import mutual_info_score
from dtaidistance import dtw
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
from common.usc import (add_repo_to_path, linear_model_path,
                        outputs_dir, usc_dir)

add_repo_to_path()

import argparse

_parser = argparse.ArgumentParser(
    description="Inversion SPARC + DTW croisé EMA/MRI (sorties .npy alignés).")
_parser.add_argument("--usc-timit-root", default=None,
                     help="Racine USC-TIMIT (défaut : $USCTIMIT_ROOT ou <dépôt>/USC-TIMIT/OneDrive_1_16-06-2025)")
_parser.add_argument("--speaker", default="F1", help="Locuteur USC-TIMIT (F1, F5, M1...)")
_parser.add_argument("--outputs-dir", default=None, help="Répertoire de sortie (défaut : $OUTPUTS_DIR ou <dépôt>/outputs)")
_parser.add_argument("--device", default="cpu", help="cpu ou cuda:0")
_args, _ = _parser.parse_known_args()

from sparc.src_extractor import SourceExtractor
from sparc.spk_encoder import SpeakerEncoder
from sparc.inversion import Inversion

# -------------------------------
# Chemins des modèles et données
# -------------------------------
linear_model_path = str(linear_model_path())

output_dir = outputs_dir(_args.outputs_dir)
device = _args.device  # "cpu" ou "cuda:0" si GPU dispo

# sous-dossiers de sortie
ft_save_dir = output_dir / "features"
inversion_save_dir = output_dir / "inversion"
for d in [ft_save_dir, inversion_save_dir]:
    d.mkdir(parents=True, exist_ok=True)

# -------------------------------
# Dossiers EMA (réf) et MRI (cible)
# -------------------------------
ema_wav_dir = usc_dir("ema_wav", speaker=_args.speaker, cli_root=_args.usc_timit_root)
mri_wav_dir = usc_dir("mri_wav", speaker=_args.speaker, cli_root=_args.usc_timit_root)

# -------------------------------
# Initialisation des extracteurs
# -------------------------------
feature_extractor = SourceExtractor(device=device)
speaker_encoder = SpeakerEncoder(spk_ft_ckpt=None, device=device)
inversion_model = Inversion(linear_model_path=linear_model_path, device=device)

# -------------------------------
# Filtrage zéro-phase
# -------------------------------

from scipy.signal import butter, filtfilt

def zero_phase_lowpass_filter(data, cutoff_freq=15, fs=50, order=5):
    """
    Applique un filtre passe-bas zéro-phase préservant la longueur du signal.
    
    Args:
        data: Signal à filtrer (1D array ou 2D array où chaque colonne est un canal)
        cutoff_freq: Fréquence de coupure en Hz
        fs: Fréquence d'échantillonnage en Hz
        order: Ordre du filtre
    
    Returns:
        Signal filtré avec la même forme que l'entrée
    """
    # Normalisation de la fréquence de coupure
    nyquist = 0.5 * fs
    normal_cutoff = cutoff_freq / nyquist
    
    # Conception du filtre Butterworth
    b, a = butter(order, normal_cutoff, btype='low', analog=False)
    
    # Application du filtre zéro-phase
    if data.ndim == 1:
        # Signal 1D
        filtered_data = filtfilt(b, a, data)
    else:
        # Signal 2D - filtre chaque canal séparément
        filtered_data = np.zeros_like(data)
        for i in range(data.shape[1]):
            filtered_data[:, i] = filtfilt(b, a, data[:, i])
    
    return filtered_data

# -------------------------------
# Fonction DTW avec inversion du chemin
# -------------------------------

def mutual_information(x, y, bins=32):
    """Estimation simple de l'information mutuelle entre deux séries."""
    c_xy = np.histogram2d(x, y, bins)[0]
    return mutual_info_score(None, None, contingency=c_xy)

def best_dtw_iterative_mi(ref_ema, target_ema, return_path=False):
    n_ref, n_dims = ref_ema.shape
    best_score = -np.inf
    best_path = None
    best_dim = None
    score_per_dim = []

    for d in range(n_dims):
        ref = ref_ema[:, d]
        tar = target_ema[:, d]

        # 🔄 Alignement avec dtaidistance
        path = dtw.warping_path(ref, tar)

        idx_ref, idx_tar = zip(*path)
        idx_ref, idx_tar = np.array(idx_ref), np.array(idx_tar)

        # 🔧 Reconstruction de la séquence alignée
        aligned = np.zeros((n_ref, n_dims))
        for dd in range(n_dims):
            tar_dd = target_ema[:, dd]
            for i in range(n_ref):
                matches = [j for r, j in zip(idx_ref, idx_tar) if r == i]
                if matches:
                    aligned[i, dd] = np.mean([tar_dd[j] for j in matches])
                else:
                    aligned[i, dd] = np.nan
            if np.isnan(aligned[:, dd]).any():
                valid = ~np.isnan(aligned[:, dd])
                aligned[:, dd] = np.interp(
                    np.arange(n_ref),
                    np.flatnonzero(valid),
                    aligned[valid, dd]
                )

        # 📊 Score basé sur l’information mutuelle
        scores = [
            mutual_information(ref_ema[:, dd], aligned[:, dd])
            for dd in range(n_dims)
        ]
        mean_score = np.nanmean(scores)
        score_per_dim.append((d, mean_score))

        if mean_score > best_score:
            best_score = mean_score
            best_path = path
            best_dim = d

    print("📊 Informations mutuelles moyennes par dimension candidate :")
    for d, s in score_per_dim:
        print(f"   - Dim {d+1}: {s:.3f}")
    print(f"✅ Meilleur chemin : dimension {best_dim+1}, score = {best_score:.3f}")

    # ⚡ Reconstruction finale avec le meilleur chemin
    idx_ref, idx_tar = zip(*best_path)
    idx_ref, idx_tar = np.array(idx_ref), np.array(idx_tar)

    aligned = np.zeros((n_ref, n_dims))
    for d in range(n_dims):
        tar = target_ema[:, d]
        for i in range(n_ref):
            matches = [j for r, j in zip(idx_ref, idx_tar) if r == i]
            if matches:
                aligned[i, d] = np.mean([tar[j] for j in matches])
            else:
                aligned[i, d] = np.nan
        if np.isnan(aligned[:, d]).any():
            valid = ~np.isnan(aligned[:, d])
            aligned[:, d] = np.interp(
                np.arange(n_ref),
                np.flatnonzero(valid),
                aligned[valid, d]
            )

    if return_path:
        # 🔄 inverser chemin (tar → ref au lieu de ref → tar)
        return aligned, np.array([idx_tar, idx_ref]).T
    else:
        return aligned

def best_dtw_iterative(ref_ema, target_ema, return_path=False):
    """
    Version ultra-simplifiée de l'alignement CTW.
    """
    # Obtenir le chemin d'alignement
    result = ctw_path(ref_ema, target_ema)
    
    # Extraire le chemin (gestion des différents formats de retour)
    path = result[0] if isinstance(result, tuple) else result
    path = path.path_ if hasattr(path, 'path_') else path
    path_list = list(path)
    
    # Alignement simple
    idx_ref, idx_tar = zip(*path_list)
    aligned = np.zeros_like(ref_ema)
    
    for d in range(ref_ema.shape[1]):
        for i in range(len(ref_ema)):
            indices = [j for r, j in zip(idx_ref, idx_tar) if r == i]
            aligned[i, d] = np.mean(target_ema[indices, d]) if indices else np.nan
        
        # Interpolation
        if np.isnan(aligned[:, d]).any():
            valid = ~np.isnan(aligned[:, d])
            aligned[:, d] = np.interp(np.arange(len(aligned)), np.where(valid)[0], aligned[valid, d])
    
    if return_path:
        return aligned, np.array([idx_tar, idx_ref]).T
    else:
        return aligned, np.array([idx_ref, idx_tar]).T
   
def best_dtw_iterative_long(ref_ema, target_ema, return_path=False):
    """
    Alignement multivoies en utilisant CTW (Canonical Time Warping).
    
    Paramètres
    ----------
    ref_ema : ndarray (n_ref, n_dims)
        Séquence de référence
    target_ema : ndarray (n_tar, n_dims)
        Séquence cible
    return_path : bool, default=False
        Si True, retourne aussi le chemin d'alignement
    invert_path : bool, default=False
        Si True et return_path=True, inverse l'ordre du chemin (tar → ref au lieu de ref → tar)
    """
    result = ctw_path(ref_ema, target_ema)

    # -- extraction du chemin comme avant --
    if isinstance(result, tuple):
        if len(result) == 2:
            item1, item2 = result
            if hasattr(item1, "transform"):
                cca, path = item1, item2
            elif hasattr(item2, "transform"):
                path, cca = item1, item2
            else:
                path, cca = item1, item2
        else:
            path = result[0] if len(result) >= 1 else result
            cca = None
    else:
        path, cca = result, None

    if hasattr(path, "transform"):
        if hasattr(path, "path_"):
            cca, path = path, path.path_
        else:
            raise ValueError("Impossible d'extraire le chemin depuis l'objet CCA")

    path_list = list(path)
    if not path_list or not isinstance(path_list[0], (tuple, list)):
        raise ValueError("Format de chemin invalide")

    idx_ref, idx_tar = zip(*path_list)
    idx_ref, idx_tar = np.array(idx_ref), np.array(idx_tar)

    n_ref, n_dims = ref_ema.shape
    aligned = np.zeros((n_ref, n_dims))

    for d in range(n_dims):
        tar_d = target_ema[:, d]
        for i in range(n_ref):
            matches = [j for r, j in zip(idx_ref, idx_tar) if r == i]
            if matches:
                aligned[i, d] = np.mean([tar_d[j] for j in matches])
            else:
                aligned[i, d] = np.nan

        if np.isnan(aligned[:, d]).any():
            valid = ~np.isnan(aligned[:, d])
            aligned[:, d] = np.interp(
                np.arange(n_ref),
                np.flatnonzero(valid),
                aligned[valid, d]
            )

    if cca is not None and hasattr(cca, "score"):
        print(f"📊 CTW alignment score (CCA): {cca.score:.3f}")
    else:
        cost = np.mean((ref_ema[idx_ref] - target_ema[idx_tar])**2)
        print(f"📊 CTW alignment cost: {cost:.3f}")

    if return_path:
        return aligned, np.array([idx_tar, idx_ref]).T
    else:
        return aligned, np.array([idx_ref, idx_tar]).T

def best_dtw_iterative_deepseek(ref_ema, target_ema, return_path=False):
    """
    Alignement multivoies en utilisant CTW (Canonical Time Warping) de tslearn.
    Version robuste qui gère les différentes signatures de retour.
    """
    result = ctw_path(ref_ema, target_ema)

    # Debug: afficher le type et la structure du résultat
    print(f"🔍 Type du résultat: {type(result)}")
    if hasattr(result, '__len__'):
        print(f"🔍 Longueur du résultat: {len(result)}")
    
    # Gestion des différents cas de retour
    if isinstance(result, tuple):
        if len(result) == 2:
            # Cas (path, cca) ou (cca, path)
            item1, item2 = result
            
            # Déterminer lequel est le path et lequel est le CCA
            if hasattr(item1, 'transform'):  # item1 est un objet CCA
                cca, path = item1, item2
            elif hasattr(item2, 'transform'):  # item2 est un objet CCA
                path, cca = item1, item2
            else:
                # Aucun n'est CCA, on suppose que le premier est le path
                path, cca = item1, item2
        else:
            # Tuple d'une seule valeur ou plus de 2 valeurs
            path = result[0] if len(result) >= 1 else result
            cca = None
    else:
        # Résultat unique (probablement le path directement)
        path = result
        cca = None

    # Si path est encore un objet CCA, essayons une autre approche
    if hasattr(path, 'transform'):
        print("⚠️  Path est un objet CCA, tentative d'extraction alternative...")
        # Essayons d'accéder au chemin via les attributs de l'objet
        if hasattr(path, 'path_'):
            true_path = path.path_
            cca = path
            path = true_path
        else:
            # Si aucune méthode ne fonctionne, utilisons une approche différente
            raise ValueError("Impossible d'extraire le chemin d'alignement de l'objet CCA")

    # Vérification que path est bien itérable
    if not hasattr(path, '__iter__'):
        raise TypeError(f"Le chemin d'alignement n'est pas itérable: {type(path)}")

    # Conversion en liste de tuples
    try:
        path_list = list(path)
        # Vérifier que le premier élément est un tuple (pour confirmer le format)
        if path_list and not isinstance(path_list[0], (tuple, list)):
            raise ValueError(f"Format de chemin invalide: {type(path_list[0])}")
    except Exception as e:
        raise ValueError(f"Erreur lors de la conversion du chemin: {e}")

    print(f"✅ Format du chemin: {len(path_list)} points d'alignement")

    # Séparer les indices
    idx_ref, idx_tar = zip(*path_list)
    idx_ref = np.array(idx_ref)
    idx_tar = np.array(idx_tar)

    n_ref, n_dims = ref_ema.shape
    aligned = np.zeros((n_ref, n_dims))
    
    for d in range(n_dims):
        tar_d = target_ema[:, d]
        for i in range(n_ref):
            matches = [j for r, j in zip(idx_ref, idx_tar) if r == i]
            if matches:
                aligned[i, d] = np.mean([tar_d[j] for j in matches])
            else:
                aligned[i, d] = np.nan
        
        # Interpolation des valeurs manquantes
        if np.isnan(aligned[:, d]).any():
            valid = ~np.isnan(aligned[:, d])
            aligned[:, d] = np.interp(
                np.arange(n_ref),
                np.flatnonzero(valid),
                aligned[valid, d]
            )

    # Indicateur de qualité d'alignement
    if cca is not None and hasattr(cca, "score"):
        print(f"📊 CTW alignment score (CCA): {cca.score:.3f}")
    else:
        cost = np.sum((ref_ema[idx_ref] - target_ema[idx_tar])**2)
        cost /= len(idx_ref)
        print(f"📊 CTW alignment cost: {cost:.3f}")

    if return_path:
        return aligned, path_list
    else:
        return aligned        
        
def best_dtw_iterative_cor(ref_ema, target_ema, return_path=False):
    n_ref, n_dims = ref_ema.shape
    best_corr = -np.inf
    best_path = None
    best_dim = None
    corr_per_dim = []

    for d in range(n_dims):
        ref = ref_ema[:, d]
        tar = target_ema[:, d]

        # 🔄 Alignement avec dtaidistance
        path = dtw.warping_path(ref, tar)

        idx_ref, idx_tar = zip(*path)
        idx_ref, idx_tar = np.array(idx_ref), np.array(idx_tar)

        aligned = np.zeros((n_ref, n_dims))
        for dd in range(n_dims):
            tar_dd = target_ema[:, dd]
            for i in range(n_ref):
                matches = [j for r, j in zip(idx_ref, idx_tar) if r == i]
                if matches:
                    aligned[i, dd] = np.mean([tar_dd[j] for j in matches])
                else:
                    aligned[i, dd] = np.nan
            if np.isnan(aligned[:, dd]).any():
                valid = ~np.isnan(aligned[:, dd])
                aligned[:, dd] = np.interp(
                    np.arange(n_ref),
                    np.flatnonzero(valid),
                    aligned[valid, dd]
                )

        corrs = [
            np.corrcoef(ref_ema[:, dd], aligned[:, dd])[0, 1]
            for dd in range(n_dims)
        ]
        mean_corr = np.nanmean(corrs)
        corr_per_dim.append((d, mean_corr))

        if mean_corr > best_corr:
            best_corr = mean_corr
            best_path = path
            best_dim = d

    print("📊 Corrélations moyennes par dimension candidate :")
    for d, c in corr_per_dim:
        print(f"   - Dim {d+1}: {c:.3f}")
    print(f"✅ Meilleur chemin : dimension {best_dim+1}, corrélation moyenne = {best_corr:.3f}")

     # ⚡ Reconstruction finale avec le meilleur chemin
    idx_ref, idx_tar = zip(*best_path)
    idx_ref, idx_tar = np.array(idx_ref), np.array(idx_tar)

    aligned = np.zeros((n_ref, n_dims))
    for d in range(n_dims):
        tar = target_ema[:, d]
        for i in range(n_ref):
            matches = [j for r, j in zip(idx_ref, idx_tar) if r == i]
            if matches:
                aligned[i, d] = np.mean([tar[j] for j in matches])
            else:
                aligned[i, d] = np.nan
        if np.isnan(aligned[:, d]).any():
            valid = ~np.isnan(aligned[:, d])
            aligned[:, d] = np.interp(
                np.arange(n_ref),
                np.flatnonzero(valid),
                aligned[valid, d]
            )

    if return_path:
        # 🔄 inverser le chemin : (tar → ref) au lieu de (ref → tar)
        return aligned, np.array([idx_tar, idx_ref]).T
    else:
        return aligned

# -------------------------------
# Préparation des paires EMA/MRI
# -------------------------------
ema_files = sorted(ema_wav_dir.glob("*.wav"))
mri_files = sorted(mri_wav_dir.glob("*.wav"))

if not ema_files or not mri_files:
    print("❌ Aucun fichier trouvé dans EMA ou MRI.")
    sys.exit(0)

nb_pairs = min(len(ema_files), len(mri_files))
print(f"📂 {len(ema_files)} fichiers EMA / {len(mri_files)} fichiers MRI -> {nb_pairs} paires disponibles")

# Paramètre N (1 = une seule paire pour test, None = toutes les paires)
N = 1


# if N is not None:
    # pairs = [(ema_files[N-1], mri_files[N-1])]
# else:
    # pairs = list(zip(ema_files[:nb_pairs], mri_files[:nb_pairs]))
###### INVERSION A CE NIVEAU LA 
if N is not None:
    pairs = [(mri_files[N-1], ema_files[N-1])]
else:
    pairs = list(zip(mri_files[:nb_pairs], ema_files[:nb_pairs]))

# -------------------------------
# Boucle sur les paires
# -------------------------------
nofilt = 1

for ref_wav_file, tar_wav_file in pairs:
    # print(f"\n🎵 Référence EMA : {ref_wav_file.name}")
    # print(f"🎵 Cible MRI     : {tar_wav_file.name}")
###### INVERSION A CE NIVEAU LA    
    print(f"\n🎵 Référence MRI : {ref_wav_file.name}")
    print(f"🎵 Cible EMA     : {tar_wav_file.name}")

    # Extraction EMA ref
    features_ref = feature_extractor([ref_wav_file])
    ref_ema_outputs = inversion_model._extract_ema(wavs=features_ref.get("wav"), outputs=features_ref)
    ref_ema = ref_ema_outputs.get("ema")
    if ref_ema.ndim == 3 and ref_ema.shape[0] == 1:
        ref_ema = ref_ema[0]

    # Extraction EMA tar
    features_tar = feature_extractor([tar_wav_file])
    tar_ema_outputs = inversion_model._extract_ema(wavs=features_tar.get("wav"), outputs=features_tar)
    tar_ema = tar_ema_outputs.get("ema")
    if tar_ema.ndim == 3 and tar_ema.shape[0] == 1:
        tar_ema = tar_ema[0]

    if nofilt:
        # Alignement DTW simple
        aligned_ema, dtw_path = best_dtw_iterative(ref_ema, tar_ema, return_path=True)
    else:
        # Application du filtre zéro-phase au signal de référence
        # ref_ema_filtered = zero_phase_lowpass_filter(ref_ema, cutoff_freq=5, fs=50, order=5)
        ref_ema_filtered = np.sign(ref_ema) * zero_phase_lowpass_filter(ref_ema, cutoff_freq=5, fs=50, order=5) ** 2
        # Application du filtre zéro-phase au signal cible
        # tar_ema_filtered = zero_phase_lowpass_filter(tar_ema, cutoff_freq=5, fs=50, order=5)
        tar_ema_filtered = np.sign(tar_ema) * zero_phase_lowpass_filter(tar_ema, cutoff_freq=5, fs=50, order=5) ** 2
        # Alignement DTW avec les signaux filtrés
        aligned_ema, dtw_path = best_dtw_iterative(0.5*ref_ema_filtered+0.5*ref_ema, 0.5*tar_ema_filtered+0.5*tar_ema, return_path=True)
        
    # Sauvegardes
    fname_ref = ref_wav_file.stem
    fname_tar = tar_wav_file.stem

    np.save(inversion_save_dir / f"{fname_tar}_aligned.npy", aligned_ema)
    pd.DataFrame(aligned_ema).to_csv(inversion_save_dir / f"{fname_tar}_aligned.csv", index=False)
    np.save(inversion_save_dir / f"{fname_tar}_dtw_path.npy", dtw_path)

    print(f"✅ Alignement terminé pour {fname_ref} (ref) et {fname_tar} (tar)")

    # Visualisation rapide
    n_dims = aligned_ema.shape[1]
    fig, axes = plt.subplots(n_dims, 1, figsize=(12, 2*n_dims), sharex=True)
    for i in range(n_dims):
        
        if nofilt:
            print(f"Corrélation Dim {i+1} : {np.corrcoef(ref_ema[:, i], aligned_ema[:, i])[0, 1]}")
            axes[i].plot(ref_ema[:, i], color='black', alpha=0.6, label="Référence" if i == 0 else "")
        else:
            axes[i].plot(ref_ema_filtered[:, i], color='black', alpha=0.6, label="Référence" if i == 0 else "")

        axes[i].plot(aligned_ema[:, i], color='red', alpha=0.7, label="Aligné" if i == 0 else "")
        axes[i].set_ylabel(f"Dim {i+1}")
        if i == 0:
            axes[i].legend()
    axes[-1].set_xlabel("Frames")
    plt.suptitle(f"EMA alignement DTW - {fname_tar}")
    plt.tight_layout()
    plt.show()

print("\n🎯 Traitement terminé avec succès.")
