import sys
import subprocess
import torch
import numpy as np
import pandas as pd
from pathlib import Path
from dtw import dtw
import warnings
from scipy.interpolate import interp1d
import cv2
import scipy.io
import matplotlib.pyplot as plt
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
    description="Réalignement CTW : EMA estimés (SPARC) vers EMA de référence (.mat USC-TIMIT).")
_parser.add_argument("--usc-timit-root", default=None,
                     help="Racine USC-TIMIT (défaut : $USCTIMIT_ROOT ou <dépôt>/USC-TIMIT/OneDrive_1_16-06-2025)")
_parser.add_argument("--speaker", default="F1", help="Locuteur USC-TIMIT (F1, F5, M1...)")
_parser.add_argument("--outputs-dir", default=None, help="Répertoire de sortie (défaut : $OUTPUTS_DIR ou <dépôt>/outputs)")
_parser.add_argument("--device", default="cpu", help="cpu ou cuda:0")
_parser.add_argument("--limit", type=int, default=None,
                     help="Limiter à N paires (debug) ; défaut : toutes")
_args, _ = _parser.parse_known_args()

from sparc.src_extractor import SourceExtractor
from sparc.spk_encoder import SpeakerEncoder
from sparc.inversion import Inversion

# ffmpeg : $FFMPEG_PATH / PATH (voir common/usc.py)
ffmpeg_path = Path(find_ffmpeg())

# -------------------------------
# Chemins des modèles et données
# -------------------------------
linear_model_path = str(linear_model_path())

output_dir = outputs_dir(_args.outputs_dir)
device = _args.device  # "cpu" ou "cuda:0" si GPU dispo

# sous-dossiers de sortie
ft_save_dir = output_dir / "features"
tar_save_dir = output_dir / "video"
for d in [ft_save_dir, tar_save_dir]:
    d.mkdir(parents=True, exist_ok=True)

# -------------------------------
# Dossiers EMA (réf) et MRI (cible)
# -------------------------------
ema_wav_dir = usc_dir("ema_wav", speaker=_args.speaker, cli_root=_args.usc_timit_root)
mri_wav_dir = usc_dir("mri_wav", speaker=_args.speaker, cli_root=_args.usc_timit_root)
tar_dir = usc_dir("mat", speaker=_args.speaker, cli_root=_args.usc_timit_root)

# -------------------------------
# Initialisation des extracteurs
# -------------------------------
feature_extractor = SourceExtractor(device=device)
speaker_encoder = SpeakerEncoder(spk_ft_ckpt=None, device=device)
inversion_model = Inversion(linear_model_path=linear_model_path, device=device)

# -------------------------------
# Fonction DTW avec inversion du chemin
# -------------------------------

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
 
def best_dtw_iterative_true(ref_ema, target_ema, return_path=False):
    n_ref, n_dims = ref_ema.shape
    best_corr = -np.inf
    best_path = None
    best_dim = None
    corr_per_dim = []

    for d in range(n_dims):
        ref = ref_ema[:, d]
        tar = target_ema[:, d]

        dist_fun = lambda x, y: abs(x - y)
        alignment = dtw(ref.reshape(-1, 1), tar.reshape(-1, 1), dist_method="euclidean")
        idx_ref, idx_tar = np.asarray(alignment.index1), np.asarray(alignment.index2)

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
            best_path = (idx_ref, idx_tar)
            best_dim = d

    # print("📊 Corrélations moyennes par dimension candidate :")
    # for d, c in corr_per_dim:
        # print(f"   - Dim {d+1}: {c:.3f}")
    # print(f"✅ Meilleur chemin : dimension {best_dim+1}, corrélation moyenne = {best_corr:.3f}")

    idx_ref, idx_tar = best_path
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

# Rééchantillonnage du chemin DTW
def resample_dtw_path(dtw_path, n_samples):
    """Rééchantillonne le chemin DTW pour avoir n_samples points"""
    pts = np.asarray(dtw_path, dtype=float)
    
    # Calcul de la distance cumulative (arc-length)
    diffs = np.sqrt(np.diff(pts[:, 0])**2 + np.diff(pts[:, 1])**2)
    cum = np.concatenate(([0.0], np.cumsum(diffs)))
    total = cum[-1]
    
    if total == 0 or len(cum) == 1:
        return np.full(n_samples, pts[0, 0]), np.full(n_samples, pts[0, 1])
    
    # Paramétrisation par arc-length
    t = cum / total
    
    # Interpolation
    f_ref = interp1d(t, pts[:, 0], kind='linear', bounds_error=False, fill_value=(pts[0, 0], pts[-1, 0]))
    f_tar = interp1d(t, pts[:, 1], kind='linear', bounds_error=False, fill_value=(pts[0, 1], pts[-1, 1]))
    
    t_new = np.linspace(0.0, 1.0, n_samples)
    new_ref = f_ref(t_new)
    new_tar = f_tar(t_new)
    
    return new_ref, new_tar

def read_ema_file_usctimit(filepath):
    """
    Lecture d'un fichier EMA USC-TIMIT (.mat).
    Retourne :
      - ema_blocks : dict {canal: np.ndarray (N,2)} 
      - channel_dict : dict complet {canal: {'srate': float, 'signal': np.ndarray}}
    """
    mat = scipy.io.loadmat(filepath)
    ema_key = [k for k in mat.keys() if not k.startswith("__")][0]
    ema_struct = mat[ema_key]

    channel_dict = {}
    for i in range(ema_struct.shape[1]):
        name_chan = ema_struct[0, i]['NAME'][0]
        if name_chan != 'AUDIO':
            srate = float(ema_struct[0, i]['SRATE'][0][0])
            signal = np.array(ema_struct[0, i]['SIGNAL'])
            channel_dict[name_chan] = {'srate': srate, 'signal': signal}

    try:
        TT = channel_dict['TT']['signal'][:, :2]
        TB = channel_dict['TB']['signal'][:, :2]
        TD = channel_dict['TD']['signal'][:, :2]
        JAW = channel_dict['JAW']['signal'][:, :2]
        UL = channel_dict['UL']['signal'][:, :2]
        LL = channel_dict['LL']['signal'][:, :2]

        # print(len(TT))
        
        ema_blocks = {
            'TT': TT,
            'TD': TD,
            'TB': TB,
            'JAW': JAW,
            'UL': UL,
            'LL': LL
        }
    except KeyError as e:
        print(f"⚠️ Clé manquante dans channel_dict: {e}")
        ema_blocks = {}

    return ema_blocks, channel_dict
 
def save_ema_usctimit(filepath, ema_blocks, channel_dict=None):
    """
    Sauvegarde un fichier EMA USC-TIMIT dans le format exact.
    
    Parameters
    ----------
    filepath : str ou Path
        Chemin du fichier de sortie (.mat)
    ema_blocks : dict
        Dictionnaire {'TT': np.array(N,2), ...} avec les données réalignées
    channel_dict : dict, optional
        Métadonnées originales (SRATE, etc.), sinon utilisation de valeurs par défaut
    """
    # Liste complète des capteurs attendus
    all_keys = ['TT', 'TD', 'TB', 'JAW', 'UL', 'LL']
    
    # Déterminer la longueur N (prendre la longueur maximale)
    if ema_blocks:
        N = max([ema_blocks[key].shape[0] for key in all_keys if key in ema_blocks])
    else:
        N = 1
    
    # Créer la structure MATLAB
    out_list = []
    
    for name in all_keys:
        # Préparer les données du canal
        if name in ema_blocks and ema_blocks[name].size > 0:
            signal = ema_blocks[name].astype(np.float64)
            # S'assurer de la bonne dimension (N, 2)
            if signal.shape[0] != N:
                padded = np.zeros((N, 2), dtype=np.float64)
                L = min(signal.shape[0], N)
                padded[:L, :] = signal[:L, :]
                signal = padded
        else:
            # Créer un signal de zeros si le capteur est manquant
            signal = np.zeros((N, 2), dtype=np.float64)
            print(f"⚠️ Capteur manquant '{name}' remplacé par des zéros.")
        
        # Récupérer le SRATE (priorité: channel_dict > valeur par défaut)
        srate = 200.0  # valeur par défaut
        if channel_dict and name in channel_dict:
            srate = channel_dict[name].get('srate', 200.0)
        
        # Créer la structure du canal dans le format exact
        chan_dict = {
            'NAME': np.array([name], dtype='<U16'),
            'SRATE': np.array([[srate]], dtype=np.float64),
            'SIGNAL': signal
        }
        
        out_list.append(chan_dict)
    
    # Convertir en array MATLAB de shape (1, n_capteurs)
    out_array = np.array([(item['NAME'], item['SRATE'], item['SIGNAL']) for item in out_list], 
                        dtype=[('NAME', 'O'), ('SRATE', 'O'), ('SIGNAL', 'O')])
    out_array = out_array.reshape(1, -1)
    
    # Sauvegarder
    scipy.io.savemat(
        filepath, 
        {"EMA": out_array}, 
        format='5',
        do_compression=False
    )
    print(f"✅ Fichier sauvegardé: {filepath}") 

def save_ema_npy(filepath, ema_blocks, metadata=None):
    """
    Sauvegarde les données EMA dans un fichier .npy avec métadonnées.
    
    Parameters
    ----------
    filepath : str ou Path
        Chemin du fichier de sortie (.npy)
    ema_blocks : dict
        Dictionnaire {'TT': np.array(N,2), ...} avec les données réalignées
    metadata : dict, optional
        Métadonnées supplémentaires à sauvegarder
    """
    # Préparer les données pour la sauvegarde
    save_data = {
        'ema_blocks': ema_blocks,
        'metadata': metadata if metadata is not None else {},
        'sensor_order': ['TT', 'TD', 'TB', 'JAW', 'UL', 'LL'],
        'format_version': '1.0',
        'timestamp': np.datetime64('now')
    }
    
    # Sauvegarde en format .npy
    np.save(filepath, save_data, allow_pickle=True)
    # print(f"✅ Fichier sauvegardé: {filepath}")

def read_ema_npy(filepath):
    """
    Lecture d'un fichier EMA au format .npy
    
    Returns
    -------
    ema_blocks : dict
        Dictionnaire des signaux EMA
    metadata : dict
        Métadonnées sauvegardées
    """
    data = np.load(filepath, allow_pickle=True).item()
    return data['ema_blocks'], data['metadata']
  
# -------------------------------
# Préparation des paires EMA/MRI
# -------------------------------
ema_files = sorted(ema_wav_dir.glob("*.wav"))
mri_files = sorted(mri_wav_dir.glob("*.wav"))
tar_files = sorted(tar_dir.glob("*.mat"))

if not ema_files or not mri_files:
    print("❌ Aucun fichier trouvé dans EMA ou MRI.")
    sys.exit(0)

nb_pairs = min(len(ema_files), len(mri_files))
print(f"📂 {len(ema_files)} fichiers EMA / {len(mri_files)} fichiers MRI -> {nb_pairs} paires disponibles")

if not tar_files:
    print("❌ Aucun fichier ema trouvé.")
    sys.exit(0)
    
print(f"📂 {len(tar_files)} fichiers ema")

# Paramètre N (1 = une seule paire pour test, None = toutes les paires) ; --limit en CLI
N = _args.limit


if N is not None:
    pairs = [(ema_files[N-1], mri_files[N-1])]
else:
    pairs = list(zip(ema_files[:nb_pairs], mri_files[:nb_pairs]))
    
###### INVERSION A CE NIVEAU LA 
# if N is not None:
    # pairs = [(mri_files[N-1], ema_files[N-1])]
# else:
    # pairs = list(zip(mri_files[:nb_pairs], ema_files[:nb_pairs]))

# -------------------------------
# Boucle sur les paires
# -------------------------------
# for ref_wav_file, tar_wav_file in pairs:
for (ref_wav_file, tar_wav_file), tar_file in zip(pairs, tar_files):
    print(f"\n🎵 Référence EMA : {ref_wav_file.name}")
    print(f"🎵 Cible EMA     : {tar_wav_file.name}")
###### INVERSION A CE NIVEAU LA    
    # print(f"\n🎵 Référence MRI : {ref_wav_file.name}")
    # print(f"🎵 Cible EMA     : {tar_wav_file.name}")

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

    # Alignement DTW
    aligned_ema, dtw_path = best_dtw_iterative(ref_ema, tar_ema, return_path=True)
    
    ####################################################################    
    # APPLICATION SUR L'EMA
    
    # Lecture fichier EMA
    tar_ema, tar_meta = read_ema_file_usctimit(str(tar_file))

    # Extraction des indices DTW
    ref = dtw_path[:, 0]
    tar = dtw_path[:, 1]

    # Durées
    ref_min, ref_max = ref.min(), ref.max()
    tar_min, tar_max = tar.min(), tar.max()
    
    duration_ref = ref_max - ref_min
    duration_tar = tar_max - tar_min
    ratio = duration_ref / duration_tar

    # Nombre d'échantillons cible (réalignés)
    n_samples_tar = list(tar_ema.values())[0].shape[0]
    n_samples_output = int(n_samples_tar * ratio)

    # print(n_samples_tar)
    
    # Rééchantillonnage du chemin DTW
    new_ref, new_tar = resample_dtw_path(dtw_path, n_samples_output)

    # Mise à l’échelle des indices cible EMA
    tar_min, tar_max = new_tar.min(), new_tar.max()
    if tar_max == tar_min:
        tar_scaled = np.zeros_like(new_tar)
    else:
        tar_scaled = (new_tar - tar_min) / (tar_max - tar_min) * (n_samples_tar - 1)

    ema_indices = np.rint(tar_scaled).astype(int)
    ema_indices = np.clip(ema_indices, 0, n_samples_tar - 1)

    # Après le réalignement
    aligned_ema = {}
    for key, sig in tar_ema.items():
        aligned_ema[key] = sig[ema_indices, :]

    
    # Changer l'extension de .mat à .npy # ATENTION MODIF CTW
    tar_out = tar_save_dir / f"{_args.speaker}ctw" / "EMA" / f"{tar_file.stem}.npy"
    tar_out.parent.mkdir(parents=True, exist_ok=True)

    # DEBUG: Vérifier le contenu de aligned_ema avant sauvegarde
    print("🔍 Contenu de aligned_ema avant sauvegarde:")
    for key, value in aligned_ema.items():
        print(f"  {key}: shape {value.shape}, dtype {value.dtype}")

    # Préparer les métadonnées
    metadata = {
        'original_file': str(tar_file),
        'ema_indices_shape': ema_indices.shape,
        'processing_date': np.datetime64('now'),
        'sensor_info': {key: {'shape': value.shape, 'dtype': str(value.dtype)} 
                       for key, value in aligned_ema.items()}
    }
    # break
    # Sauvegarde en format .npy
    save_ema_npy(str(tar_out), aligned_ema, metadata)
    
    
    if 0:
        # Relecture pour vérification
        try:
            ema_aligned, metadata_loaded = read_ema_npy(str(tar_out))
            print(f"✅ Fichier relu avec succès: {len(ema_aligned)} capteurs")
            print(f"📋 Métadonnées: {list(metadata_loaded.keys())}")
            
            # Vérification détaillée
            for sensor_name in ['TT', 'TD', 'TB', 'JAW', 'UL', 'LL']:
                if sensor_name in ema_aligned:
                    shape = ema_aligned[sensor_name].shape
                    print(f"  {sensor_name}: shape {shape}")
                    if shape[1] >= 2:
                        print(f"    X-range: [{ema_aligned[sensor_name][:, 0].min():.2f}, {ema_aligned[sensor_name][:, 0].max():.2f}]")
                        print(f"    Y-range: [{ema_aligned[sensor_name][:, 1].min():.2f}, {ema_aligned[sensor_name][:, 1].max():.2f}]")
                else:
                    print(f"  {sensor_name}: ❌ MANQUANT")
                    
        except Exception as e:
            print(f"❌ Erreur lors de la relecture: {e}")
            import traceback
            traceback.print_exc()

        # Plot des données
        if 'ema_aligned' in locals() and ema_aligned:
            fig, axes = plt.subplots(6, 2, figsize=(12, 10), sharex=True)
            axes = axes.flatten()
            
            sensor_order = ['TT', 'TD', 'TB', 'JAW', 'UL', 'LL']
            
            for i, sensor_name in enumerate(sensor_order):
                if sensor_name in ema_aligned and ema_aligned[sensor_name].size > 0:
                    sig = ema_aligned[sensor_name]
                    
                    # Composante X
                    axes[2*i].plot(sig[:, 0], label=f"{sensor_name}-X", color='blue', linewidth=1)
                    axes[2*i].set_ylabel(f"{sensor_name}-X")
                    axes[2*i].grid(True, alpha=0.3)
                    axes[2*i].legend(loc="upper right", fontsize=8)
                    
                    # Composante Y
                    if sig.shape[1] > 1:
                        axes[2*i+1].plot(sig[:, 1], label=f"{sensor_name}-Y", color='red', linewidth=1)
                        axes[2*i+1].set_ylabel(f"{sensor_name}-Y")
                    else:
                        axes[2*i+1].plot([], label=f"{sensor_name}-Y (missing)")
                        axes[2*i+1].set_ylabel(f"{sensor_name}-Y ❌")
                    axes[2*i+1].grid(True, alpha=0.3)
                    axes[2*i+1].legend(loc="upper right", fontsize=8)
                else:
                    # Capteur manquant
                    axes[2*i].text(0.5, 0.5, f"{sensor_name}-X: missing", 
                                  transform=axes[2*i].transAxes, ha='center', va='center')
                    axes[2*i+1].text(0.5, 0.5, f"{sensor_name}-Y: missing", 
                                    transform=axes[2*i+1].transAxes, ha='center', va='center')
            
            axes[-2].set_xlabel("Frame index")
            axes[-1].set_xlabel("Frame index")
            plt.suptitle(f"Signaux EMA alignés - {tar_file.stem}")
            plt.tight_layout()
            plt.show()
        else:
            print("❌ Impossible de plotter: aucun capteur trouvé dans le fichier sauvegardé")
           
print("\n🎯 Traitement terminé avec succès.")
