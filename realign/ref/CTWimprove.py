# CTW unifiée avec améliorations

# BLOC 1 > amélioration de batch_ctw2video3.py

import numpy as np
from scipy.interpolate import interp1d
import cv2

def apply_ctw_to_video_with_interpolation(vid_file, ref_dec, tar_dec):
    """
    Applique le chemin CTW pour synchroniser référence avec vidéo.
    Retourne les indices de frames avec interpolation robuste.
    """
    # Information vidéo
    cap = cv2.VideoCapture(str(vid_file))
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    
    # Obtenir le chemin CTW
    tar_aligned, path = apply_ctw_path(ref_dec, tar_dec, return_path=True)
    
    idx_ref = path[:, 0]
    idx_tar = path[:, 1]
    
    # 1. Nettoyer les doublons et garder la première occurrence
    # (ou moyenne selon le besoin)
    unique_indices, indices = np.unique(idx_ref, return_index=True)
    unique_targets = np.zeros_like(unique_indices, dtype=float)
    
    for i, src_idx in enumerate(unique_indices):
        matches = idx_tar[idx_ref == src_idx]
        unique_targets[i] = np.mean(matches)  # ou np.median pour plus de robustesse
    
    # 2. Créer fonction d'interpolation
    # Extrapolation linéaire pour les bords
    interp_func = interp1d(unique_indices, unique_targets,
                          kind='linear',
                          bounds_error=False,
                          fill_value=(unique_targets[0], unique_targets[-1]))
    
    # 3. Générer tous les indices de référence
    all_ref_indices = np.arange(len(ref_dec))
    
    # 4. Interpoler
    frame_positions = interp_func(all_ref_indices)
    
    # 5. Convertir en indices de frame (entiers) avec arrondi adaptatif
    frame_indices = np.round(frame_positions).astype(int)
    
    # 6. Clamp avec sécurité
    frame_indices = np.clip(frame_indices, 0, n_frames - 1)
    
    # 7. Optionnel : lissage pour éviter les sauts brusques
    if len(frame_indices) > 10:
        from scipy.ndimage import uniform_filter1d
        frame_indices_smoothed = uniform_filter1d(frame_indices.astype(float), 
                                                  size=3, mode='nearest')
        frame_indices = np.round(frame_indices_smoothed).astype(int)
        frame_indices = np.clip(frame_indices, 0, n_frames - 1)
    
    # 8. Validation : vérifier la monotonie (les indices doivent croître)
    if not np.all(np.diff(frame_indices) >= 0):
        print("Avertissement : indices non monotones détectés, application d'un lissage supplémentaire")
        # Forcer la monotonie
        for i in range(1, len(frame_indices)):
            if frame_indices[i] < frame_indices[i-1]:
                frame_indices[i] = frame_indices[i-1]
    
    cap.release()
    
    return frame_indices, frame_positions, fps

# BLOC 2 > amélioration de comparema5.py

import numpy as np
from scipy.interpolate import interp1d
from scipy import ndimage

def apply_ctw_to_ema_signals(ref_ema, tar_ema, ref_ema_mat, interpolate_nan=True, smooth_result=True):
    """
    Applique le chemin CTW pour aligner les signaux EMA.
    Projette ref_ema_mat sur la timeline de tar_ema.
    """
    # Obtenir le chemin CTW
    _, path_ctw = apply_ctw_path(ref_ema, tar_ema, return_path=True)
    
    source_idx = path_ctw[:, 0]
    target_idx = path_ctw[:, 1]
    
    # Dimensions
    n_target_points = tar_ema.shape[0]
    n_features = ref_ema_mat.shape[1]
    
    # 1. Nettoyer et regrouper les correspondances
    # Grouper par index cible pour éviter les boucles
    unique_targets = np.unique(target_idx)
    mapping_dict = {}
    
    for t in unique_targets:
        source_matches = source_idx[target_idx == t]
        if len(source_matches) > 0:
            mapping_dict[t] = source_matches
    
    # 2. Initialiser la matrice résultat
    ref_ema_mat_on_tar = np.full((n_target_points, n_features), np.nan)
    
    # 3. Remplir avec les valeurs moyennes
    for t, src_matches in mapping_dict.items():
        # Moyenne pondérée ou simple moyenne
        ref_ema_mat_on_tar[t] = np.mean(ref_ema_mat[src_matches.astype(int)], axis=0)
    
    # 4. Interpolation des valeurs manquantes (NaN)
    if interpolate_nan and np.isnan(ref_ema_mat_on_tar).any():
        ref_ema_mat_on_tar = interpolate_nan_values(ref_ema_mat_on_tar)
    
    # 5. Lissage optionnel pour réduire le bruit d'alignement
    if smooth_result and n_target_points > 5:
        ref_ema_mat_on_tar = smooth_aligned_signal(ref_ema_mat_on_tar)
    
    # 6. Validation de la qualité
    check_alignment_quality(ref_ema_mat_on_tar, path_ctw)
    
    return ref_ema_mat_on_tar, path_ctw

def interpolate_nan_values(signal, method='linear'):
    """
    Interpole les valeurs NaN dans un signal multi-dimensionnel.
    """
    n_points, n_features = signal.shape
    signal_interp = signal.copy()
    
    for feat in range(n_features):
        column = signal[:, feat]
        nan_mask = np.isnan(column)
        
        if nan_mask.all():
            # Toutes les valeurs sont NaN, remplir avec zéros
            signal_interp[:, feat] = 0
        elif nan_mask.any():
            # Interpoler seulement si certains points sont NaN
            valid_indices = np.where(~nan_mask)[0]
            valid_values = column[~nan_mask]
            
            if len(valid_indices) > 1:
                # Interpolation
                interp_func = interp1d(valid_indices, valid_values,
                                     kind=method,
                                     bounds_error=False,
                                     fill_value="extrapolate")
                
                all_indices = np.arange(n_points)
                signal_interp[:, feat] = interp_func(all_indices)
            else:
                # Une seule valeur valide, remplir avec cette valeur
                signal_interp[:, feat] = valid_values[0]
    
    return signal_interp

def smooth_aligned_signal(signal, window_size=5):
    """
    Applique un lissage pour réduire les artefacts d'alignement.
    """
    from scipy.ndimage import gaussian_filter1d
    
    n_points, n_features = signal.shape
    
    # Choisir la taille du noyau (impair)
    if window_size % 2 == 0:
        window_size += 1
    
    # Appliquer un filtre gaussien sur chaque feature
    signal_smoothed = np.zeros_like(signal)
    
    for feat in range(n_features):
        # Gaussian smoothing avec sigma adaptatif
        sigma = window_size / 3.0
        signal_smoothed[:, feat] = gaussian_filter1d(signal[:, feat], 
                                                    sigma=sigma,
                                                    mode='nearest')
    
    return signal_smoothed

def check_alignment_quality(aligned_signal, path_ctw, threshold=0.3):
    """
    Vérifie la qualité de l'alignement.
    """
    # 1. Vérifier les NaN résiduels
    nan_ratio = np.isnan(aligned_signal).sum() / aligned_signal.size
    if nan_ratio > 0.01:  # Plus de 1% de NaN
        print(f"Avertissement : {nan_ratio*100:.2f}% de valeurs NaN après interpolation")
    
    # 2. Vérifier la continuité du chemin CTW
    source_idx = path_ctw[:, 0]
    target_idx = path_ctw[:, 1]
    
    # Vérifier si le chemin est monotone
    if not np.all(np.diff(target_idx) >= 0):
        non_monotonic = np.sum(np.diff(target_idx) < 0)
        print(f"Avertissement : {non_monotonic} segments non monotones dans le chemin")
    
    # 3. Calculer la densité de correspondance
    unique_targets = np.unique(target_idx)
    coverage = len(unique_targets) / (np.max(target_idx) + 1)
    
    if coverage < threshold:
        print(f"Avertissement : couverture temporelle faible ({coverage*100:.1f}%)")
    
    return {
        'nan_ratio': nan_ratio,
        'coverage': coverage,
        'path_length': len(path_ctw)
    }

# VERSION UNIFIEE

def apply_ctw_alignment(ref_signal, tar_signal, ref_data=None, 
                       direction='source_to_target', interpolate=True):
    """
    Applique l'alignement CTW dans la direction spécifiée.
    
    Parameters:
    -----------
    direction : 'source_to_target' (BLOC 1) ou 'target_to_source' (BLOC 2)
    ref_data : données à projeter (pour target_to_source seulement)
    """
    _, path = apply_ctw_path(ref_signal, tar_signal, return_path=True)
    
    source_idx = path[:, 0]
    target_idx = path[:, 1]
    
    if direction == 'source_to_target':
        # Mapping: chaque point source → point cible
        unique_src, indices = np.unique(source_idx, return_index=True)
        unique_tar = target_idx[indices]
        
        # Interpolation pour tous les points source
        interp_func = interp1d(unique_src, unique_tar,
                              kind='linear',
                              bounds_error=False,
                              fill_value=(unique_tar[0], unique_tar[-1]))
        
        all_src = np.arange(len(ref_signal))
        mapped_indices = interp_func(all_src)
        
        return np.round(mapped_indices).astype(int)
    
    elif direction == 'target_to_source' and ref_data is not None:
        # Mapping: chaque point cible → données source
        n_target = len(tar_signal)
        n_features = ref_data.shape[1]
        
        # Créer mapping direct
        aligned_data = np.zeros((n_target, n_features))
        
        # Grouper par cible
        for t in range(n_target):
            src_matches = source_idx[target_idx == t]
            if len(src_matches) > 0:
                aligned_data[t] = np.mean(ref_data[src_matches.astype(int)], axis=0)
        
        # Interpolation des trous
        if interpolate:
            aligned_data = interpolate_nan_values(aligned_data)
        
        return aligned_data
    
    else:
        raise ValueError("Direction non supportée ou ref_data manquant")

# Fonction unifiée sophistiquée
import numpy as np
from scipy.interpolate import interp1d
from scipy.ndimage import gaussian_filter1d, uniform_filter1d
import cv2

def apply_ctw_alignment_advanced(ref_signal, tar_signal, ref_data=None,
                                direction='source_to_target',
                                video_file=None,
                                interpolate=True,
                                smooth=False,
                                smooth_window=3,
                                force_monotonic=True,
                                clamp_output=True,
                                return_raw=False):
    """
    Applique l'alignement CTW avec toutes les fonctionnalités des versions originales.
    
    Parameters:
    -----------
    ref_signal : signal de référence (pour calcul du chemin CTW)
    tar_signal : signal cible (pour calcul du chemin CTW)
    ref_data : données à projeter (nécessaire pour direction='target_to_source')
    direction : 'source_to_target' ou 'target_to_source'
    video_file : chemin vers fichier vidéo (pour clamp automatique)
    interpolate : interpoler les valeurs manquantes
    smooth : appliquer un lissage
    smooth_window : taille de la fenêtre de lissage
    force_monotonic : forcer la monotonie pour source_to_target
    clamp_output : limiter les indices aux bornes valides
    return_raw : retourner aussi les valeurs interpolées brutes
    
    Returns:
    --------
    Selon la direction et les paramètres
    """
    # 1. Obtenir le chemin CTW
    _, path = apply_ctw_path(ref_signal, tar_signal, return_path=True)
    
    source_idx = path[:, 0]
    target_idx = path[:, 1]
    
    # 2. Gestion des limites vidéo si fourni
    n_frames = None
    if video_file is not None:
        cap = cv2.VideoCapture(str(video_file))
        n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        cap.release()
    
    if direction == 'source_to_target':
        return apply_source_to_target(source_idx, target_idx, 
                                     len(ref_signal), n_frames,
                                     interpolate, smooth, smooth_window,
                                     force_monotonic, clamp_output, return_raw)
    
    elif direction == 'target_to_source':
        if ref_data is None:
            raise ValueError("ref_data est requis pour direction='target_to_source'")
        return apply_target_to_source(source_idx, target_idx,
                                     tar_signal, ref_data,
                                     interpolate, smooth, smooth_window)
    
    else:
        raise ValueError(f"Direction non supportée: {direction}")

def apply_source_to_target(source_idx, target_idx, n_source_points, n_frames=None,
                          interpolate=True, smooth=False, smooth_window=3,
                          force_monotonic=True, clamp_output=True, return_raw=False):
    """
    Version optimisée de BLOC 1 : source → target
    """
    # 1. Nettoyer et préparer les données uniques
    # Supprimer les doublons en gardant la meilleure correspondance
    unique_src, indices = np.unique(source_idx, return_index=True)
    unique_tar = np.zeros_like(unique_src, dtype=float)
    
    # Pour chaque source unique, prendre la médiane des correspondances
    for i, src_val in enumerate(unique_src):
        matches = target_idx[source_idx == src_val]
        unique_tar[i] = np.median(matches)  # Médiane plus robuste que moyenne
    
    # 2. Interpolation
    if interpolate and len(unique_src) > 1:
        # Créer fonction d'interpolation
        interp_func = interp1d(unique_src, unique_tar,
                              kind='linear',
                              bounds_error=False,
                              fill_value=(unique_tar[0], unique_tar[-1]))
        
        # Générer tous les points source
        all_src = np.arange(n_source_points)
        mapped_values = interp_func(all_src)
    else:
        # Mapping direct (peut avoir des trous)
        mapped_values = np.zeros(n_source_points)
        for t in range(n_source_points):
            hits = np.where(source_idx == t)[0]
            if len(hits) > 0:
                mapped_values[t] = np.median(target_idx[hits])
            elif t > 0:
                mapped_values[t] = mapped_values[t-1]
    
    # 3. Lissage
    if smooth and len(mapped_values) > smooth_window:
        if smooth_window % 2 == 0:
            smooth_window += 1
        
        # Filtre gaussien adaptatif
        sigma = max(0.5, smooth_window / 3.0)
        mapped_values_smoothed = gaussian_filter1d(mapped_values, 
                                                  sigma=sigma,
                                                  mode='nearest')
        mapped_values = mapped_values_smoothed
    
    # 4. Conversion en indices entiers
    frame_indices = np.round(mapped_values).astype(int)
    
    # 5. Forcer la monotonie (pour vidéo)
    if force_monotonic:
        for i in range(1, len(frame_indices)):
            if frame_indices[i] < frame_indices[i-1]:
                frame_indices[i] = frame_indices[i-1]
    
    # 6. Clamping aux bornes
    if clamp_output:
        if n_frames is not None:
            frame_indices = np.clip(frame_indices, 0, n_frames - 1)
        else:
            # Clamp basé sur les données
            max_val = np.max(target_idx) if len(target_idx) > 0 else 0
            frame_indices = np.clip(frame_indices, 0, max_val)
    
    # 7. Retour
    if return_raw:
        return frame_indices, mapped_values
    return frame_indices

def apply_target_to_source(source_idx, target_idx, tar_signal, ref_data,
                          interpolate=True, smooth=False, smooth_window=3):
    """
    Version optimisée de BLOC 2 : target → source
    """
    n_target_points = len(tar_signal) if hasattr(tar_signal, '__len__') else tar_signal.shape[0]
    n_features = ref_data.shape[1]
    
    # 1. Initialisation avec NaN pour identification des trous
    aligned_data = np.full((n_target_points, n_features), np.nan)
    
    # 2. Utiliser un dictionnaire pour un accès rapide
    # Pré-calculer les correspondances
    from collections import defaultdict
    target_to_sources = defaultdict(list)
    
    for src, tgt in zip(source_idx, target_idx):
        target_to_sources[int(tgt)].append(int(src))
    
    # 3. Remplir avec les moyennes (vectorisé quand possible)
    valid_targets = list(target_to_sources.keys())
    valid_targets.sort()
    
    for t in valid_targets:
        if t < n_target_points:
            src_indices = target_to_sources[t]
            if src_indices:
                # Éviter les indices hors limites
                valid_src = [s for s in src_indices if s < len(ref_data)]
                if valid_src:
                    aligned_data[t] = np.mean(ref_data[valid_src], axis=0)
    
    # 4. Interpolation des NaN
    if interpolate and np.isnan(aligned_data).any():
        aligned_data = interpolate_nan_matrix(aligned_data)
    
    # 5. Lissage optionnel
    if smooth and n_target_points > smooth_window:
        aligned_data = smooth_ema_signal(aligned_data, smooth_window)
    
    return aligned_data

def interpolate_nan_matrix(matrix, method='linear'):
    """
    Interpolation efficace d'une matrice avec NaN.
    """
    n_points, n_features = matrix.shape
    result = matrix.copy()
    
    for feat in range(n_features):
        col = matrix[:, feat]
        nan_mask = np.isnan(col)
        
        if nan_mask.any() and not nan_mask.all():
            valid_idx = np.where(~nan_mask)[0]
            valid_vals = col[~nan_mask]
            
            if len(valid_idx) > 1:
                # Interpolation
                interp_func = interp1d(valid_idx, valid_vals,
                                     kind=method,
                                     bounds_error=False,
                                     fill_value=(valid_vals[0], valid_vals[-1]))
                
                result[:, feat] = interp_func(np.arange(n_points))
            elif len(valid_idx) == 1:
                # Une seule valeur, remplir avec cette valeur
                result[:, feat] = valid_vals[0]
    
    return result

def smooth_ema_signal(signal, window_size=5):
    """
    Lissage adaptatif pour signaux EMA.
    """
    if window_size % 2 == 0:
        window_size += 1
    
    n_points, n_features = signal.shape
    smoothed = np.zeros_like(signal)
    
    for feat in range(n_features):
        # Filtre médian pour préserver les bords
        from scipy.signal import medfilt
        smoothed[:, feat] = medfilt(signal[:, feat], kernel_size=window_size)
    
    return smoothed

# Fonction spécialisée pour la vidéo (conservant toutes les fonctionnalités)
def apply_ctw_to_video_unified(vid_file, ref_dec, tar_dec, **kwargs):
    """
    Version unifiée pour la synchronisation vidéo.
    """
    # Appel à la fonction principale
    frame_indices = apply_ctw_alignment_advanced(
        ref_signal=ref_dec,
        tar_signal=tar_dec,
        direction='source_to_target',
        video_file=vid_file,
        force_monotonic=True,
        clamp_output=True,
        smooth=True,
        smooth_window=5,
        **kwargs
    )
    
    # Informations vidéo supplémentaires si besoin
    cap = cv2.VideoCapture(str(vid_file))
    fps = cap.get(cv2.CAP_PROP_FPS)
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    
    return {
        'frame_indices': frame_indices,
        'fps': fps,
        'n_frames': n_frames,
        'video_duration': n_frames / fps if fps > 0 else 0
    }