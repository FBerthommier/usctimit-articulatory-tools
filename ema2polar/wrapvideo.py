import cv2
import numpy as np
from moviepy.editor import AudioFileClip
import os, sys, tempfile
import numpy as np
import librosa
from scipy.spatial.distance import cdist
from scipy.interpolate import interp1d
from moviepy.editor import VideoFileClip, AudioFileClip
from scipy.ndimage import gaussian_filter1d
import shutil
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

SR = 22050
CHROMA_HOP = 512
SMOOTH_SIGMA = 9

def plot_dtw_matrix(dist_matrix, path, output_path, chroma_src=None, chroma_ref=None):
    """Affiche une visualisation détaillée de l'alignement DTW"""
    plt.figure(figsize=(16, 12))
    gs = plt.GridSpec(3, 2, width_ratios=[1, 0.05], height_ratios=[1, 1, 1])
    
    # 1. Matrice de coût avec chemin
    ax1 = plt.subplot(gs[0, 0])
    norm = mcolors.PowerNorm(gamma=0.5, vmin=dist_matrix.min(), vmax=dist_matrix.max())
    im = ax1.imshow(dist_matrix.T, origin='lower', aspect='auto', cmap='viridis', norm=norm)
    
    if len(path) > 0:
        ax1.plot(path[:, 0], path[:, 1], 'r-', linewidth=1.2, alpha=0.7)
    
    ax1.set_title('Matrice de coût DTW avec chemin optimal')
    ax1.set_xlabel('Trames source')
    ax1.set_ylabel('Trames référence')
    
    # Barre de couleur
    cax = plt.subplot(gs[0, 1])
    plt.colorbar(im, cax=cax)
    
    # 2. Chromagrammes alignés (si disponibles)
    if chroma_src is not None and chroma_ref is not None:
        # Chromagramme source
        ax2 = plt.subplot(gs[1, 0])
        ax2.imshow(chroma_src.T, aspect='auto', origin='lower', cmap='magma')
        ax2.set_title('Chromagramme source')
        ax2.set_ylabel('Notes')
        ax2.set_xlim(0, len(chroma_src))
        
        # Chromagramme référence
        ax3 = plt.subplot(gs[2, 0])
        ax3.imshow(chroma_ref.T, aspect='auto', origin='lower', cmap='magma')
        ax3.set_title('Chromagramme référence')
        ax3.set_xlabel('Trames')
        ax3.set_ylabel('Notes')
        ax3.set_xlim(0, len(chroma_ref))
        
        # Ajouter des lignes d'alignement
        if len(path) > 0:
            for i, j in path[::max(1, len(path)//100)]:  # Un point sur 100
                ax2.axvline(x=i, color='cyan', alpha=0.1, linewidth=0.5)
                ax3.axvline(x=j, color='cyan', alpha=0.1, linewidth=0.5)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"DTW visualization saved to {output_path}")

def plot_time_mapping(time_map, output_path, fps_out):
    """Affiche la courbe de mapping temporel"""
    plt.figure(figsize=(12, 8))
    
    # Temps de sortie (référence)
    out_times = np.arange(len(time_map)) / fps_out
    
    # Courbe de mapping
    plt.plot(out_times, time_map, 'b-', linewidth=2, label='Mapping temporel')
    
    # Courbe idéale
    max_time = max(time_map.max(), out_times.max())
    plt.plot([0, max_time], [0, max_time], 'g--', alpha=0.7, label='Temps linéaire')
    
    plt.title('Mapping temporel source -> référence')
    plt.xlabel('Temps référence (s)')
    plt.ylabel('Temps source (s)')
    plt.legend()
    plt.grid(alpha=0.3)
    
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Time mapping plot saved to {output_path}")


def extract_audio(input_video, output_wav):
    video = VideoFileClip(input_video)
    video.audio.write_audiofile(output_wav, fps=SR, nbytes=2, codec='pcm_s16le')

def compute_chroma(path):
    y, _ = librosa.load(path, sr=SR)
    chroma = librosa.feature.chroma_stft(y=y, sr=SR, hop_length=CHROMA_HOP)
    chroma /= (chroma.max(axis=0, keepdims=True) + 1e-8)
    return chroma.T

def dtw_path(x, y):
    dist = cdist(x, y, metric="cosine")
    N, M = dist.shape
    acc = np.zeros((N+1, M+1))
    acc[0, 1:] = np.inf
    acc[1:, 0] = np.inf
    acc[1:, 1:] = dist
    for i in range(1, N+1):
        for j in range(1, M+1):
            acc[i, j] += min(acc[i-1, j], acc[i, j-1], acc[i-1, j-1])
    path = []
    i, j = N, M
    while i > 0 and j > 0:
        path.append((i-1, j-1))
        dirs = np.argmin([acc[i-1, j-1], acc[i-1, j], acc[i, j-1]])
        if dirs == 0: i -= 1; j -= 1
        elif dirs == 1: i -= 1
        else: j -= 1
    path.reverse()
    return np.array(path)

def smooth_dtw2(path, sigma):
    x = gaussian_filter1d(path[:, 0].astype(float), sigma=sigma)
    y = gaussian_filter1d(path[:, 1].astype(float), sigma=sigma)
    return np.column_stack([x, y])
    
def smooth_dtw(path, sigma, ref_silence_mask=None):
    """Lissage adaptatif préservant les régions silencieuses"""
    if ref_silence_mask is None or sigma == 0:
        return path
    
    # Identifier les indices de début/fin des silences
    silence_edges = []
    for i in range(1, len(ref_silence_mask)):
        if ref_silence_mask[i] != ref_silence_mask[i-1]:
            silence_edges.append(i)
    
    # Appliquer un lissage adaptatif
    x = path[:, 0].astype(float)
    y = path[:, 1].astype(float)
    
    # Lissage global léger
    x_smooth = gaussian_filter1d(x, sigma=max(1, sigma//2))
    y_smooth = gaussian_filter1d(y, sigma=max(1, sigma//2))
    
    # Renforcer les régions autour des silences
    for edge in silence_edges:
        edge_idx = np.argmin(np.abs(y - edge))
        start = max(0, edge_idx - 10)
        end = min(len(x), edge_idx + 10)
        x_smooth[start:end] = x[start:end]
        y_smooth[start:end] = y[start:end]
    
    return np.column_stack([x_smooth, y_smooth])
    
def create_time_map2(dtw_path, fps_out):
    try:
        hop_sec = CHROMA_HOP / SR
        ref_sec = dtw_path[:, 1] * hop_sec
        src_sec = dtw_path[:, 0] * hop_sec
        
        # Vérification des doublons
        if len(ref_sec) != len(np.unique(ref_sec)):
            _, unique_idx = np.unique(ref_sec, return_index=True)
            ref_sec = ref_sec[unique_idx]
            src_sec = src_sec[unique_idx]
        
        # Vérification de l'ordre
        if not np.all(ref_sec[:-1] <= ref_sec[1:]):
            sorted_idx = np.argsort(ref_sec)
            ref_sec = ref_sec[sorted_idx]
            src_sec = src_sec[sorted_idx]
        
        # Interpolation
        f = interp1d(
            ref_sec, 
            src_sec, 
            kind='linear',
            bounds_error=False, 
            fill_value=(src_sec[0], src_sec[-1]))
        
        out_dur = ref_sec[-1]
        n_out = int(np.round(out_dur * fps_out))
        out_times = np.arange(n_out) / fps_out
        in_times = f(out_times)
        
        return np.clip(in_times, 0, src_sec[-1])
    
    except Exception as e:
        print(f"Erreur dans create_time_map: {str(e)}")
        # Solution de repli
        duration = ref_sec[-1] if len(ref_sec) > 0 else 10.0
        n_out = int(np.round(duration * fps_out))
        return np.linspace(0, duration, n_out)

# def create_time_map(dtw_path, fps_in, fps_out):
    # hop_sec = CHROMA_HOP / SR
    # ref_sec = dtw_path[:, 1] * hop_sec
    # src_sec = dtw_path[:, 0] * hop_sec
    # f = interp1d(ref_sec, src_sec, kind='linear',
                 # bounds_error=False, fill_value=(src_sec[0], src_sec[-1]))
    # out_dur = ref_sec[-1]
    # n_out = int(np.round(out_dur * fps_out))
    # out_times = np.arange(n_out) / fps_out
    # in_times = f(out_times)
    # return in_times

def warp_video_opencv2(input_video, time_map, output_path, ref_audio=None, target_fps=30):
    cap = cv2.VideoCapture(input_video)
    fps_in = cap.get(cv2.CAP_PROP_FPS)
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = n_frames / fps_in

    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)
    cap.release()
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    h, w, _ = frames[0].shape
    out = cv2.VideoWriter(output_path, fourcc, target_fps, (w, h))
    
    src_times = np.linspace(0, duration, n_frames)
    n_out = len(time_map)
    time_map = np.clip(time_map, 0, duration)

    for idx, t in enumerate(time_map):
        if t >= duration:
            frame = frames[-1]
        else:
            idx_left = np.searchsorted(src_times, t) - 1
            idx_right = min(idx_left + 1, n_frames -1)

            t_left = src_times[max(idx_left,0)]
            t_right = src_times[min(idx_right, n_frames -1)]
            
            if t_right == t_left:
                alpha = 0
            else:
                alpha = (t - t_left) / (t_right - t_left)

            frame = cv2.addWeighted(frames[idx_left], 1 - alpha, frames[idx_right], alpha, 0)

        out.write(frame)

    out.release()
    
    if ref_audio:
        video_no_audio = output_path
        final_output = output_path.replace('.mp4', '_with_audio.mp4')
        
        # Utilisation de MoviePy pour combiner audio et vidéo
        video_clip = VideoFileClip(video_no_audio)
        audio_clip = AudioFileClip(ref_audio)
        video_clip = video_clip.set_audio(audio_clip)
        video_clip.write_videofile(final_output, codec='libx264', audio_codec='aac')
        
        # Suppression du fichier temporaire sans audio
        if os.path.exists(video_no_audio):
            os.remove(video_no_audio)
            
        return final_output
    return output_path

# =====================================================================
# PARAMÈTRES À AJUSTER POUR AMÉLIORER LES RÉSULTATS
# =====================================================================

# Paramètres audio
SR = 22050                     # Fréquence d'échantillonnage (peut être augmentée à 44100 pour plus de précision)
HOP_LENGTH = 256               # Réduire pour augmenter la résolution temporelle (256, 128, 512)
N_FFT = 2048                   # Taille de la FFT (1024, 2048, 4096)

# Paramètres MFCC
N_MFCC = 20                    # Nombre de coefficients (13-40). Augmenter pour plus de détails
USE_DELTAS = True              # Inclure les dérivées premières et secondes
USE_DELTA_DELTAS = True        # Inclure les dérivées secondes
N_MELS = 64                    # Nombre de bandes Mel (32-128)

# Paramètres DTW
DTW_METRIC = 'euclidean'       # Métrique de distance ('euclidean', 'cosine', 'mahalanobis')
DTW_STEP_PATTERN = 'symmetric2'# Modèle de chemin ('symmetric1', 'symmetric2', 'asymmetric')
DTW_WINDOW = 50                # Contrainte de fenêtre pour DTW (None pour désactiver)

# Paramètres de lissage
SMOOTH_SIGMA = 15              # Intensité du lissage gaussien (0-30). Augmenter pour plus de fluidité

# Paramètres vidéo
INTERPOLATION = 'cubic'        # Méthode d'interpolation ('linear', 'quadratic', 'cubic')
WARP_METHOD = 'opencv'         # Méthode de warp vidéo ('opencv', 'moviepy')

# =====================================================================
# FONCTIONS MODIFIÉES POUR PRENDRE EN COMPTE LES PARAMÈTRES
# =====================================================================

def compute_mfcc(path):
    y, _ = librosa.load(path, sr=SR)
    
    # Extraction des MFCC de base
    mfcc = librosa.feature.mfcc(
        y=y, 
        sr=SR, 
        n_mfcc=N_MFCC,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        n_mels=N_MELS
    )
    
    features = [mfcc]
    
    # Ajout des dérivées si activé
    if USE_DELTAS:
        delta1 = librosa.feature.delta(mfcc, order=1)
        features.append(delta1)
        
    if USE_DELTA_DELTAS:
        delta2 = librosa.feature.delta(mfcc, order=2)
        features.append(delta2)
    
    # Combinaison des caractéristiques
    features = np.vstack(features) if len(features) > 1 else mfcc
    features = features.T
    
    # Normalisation robuste
    features = (features - np.mean(features, axis=0)) / (np.std(features, axis=0) + 1e-8)
    return features
    
def detect_silence2(audio_path, top_db=25, hop_length=HOP_LENGTH):
    """Détecte les périodes silencieuses dans l'audio"""
    y, sr = librosa.load(audio_path, sr=SR)
    intervals = librosa.effects.split(y, top_db=top_db, hop_length=hop_length)
    
    # Créer un masque de silence (1=silence, 0=son)
    mask = np.ones(len(y))
    for start, end in intervals:
        mask[start:end] = 0
    
    # Réduire la résolution au niveau des trames MFCC
    frame_mask = []
    for i in range(0, len(y), hop_length):
        frame_slice = mask[i:i+hop_length]
        frame_mask.append(np.mean(frame_slice) > 0.5)
    
    return np.array(frame_mask)
    
def adjust_mask(mask, target_length):
    """Ajuste précisément un masque à la longueur cible"""
    current_length = len(mask)
    if current_length == target_length:
        return mask
    
    # Interpolation précise avec préservation des transitions
    x_old = np.linspace(0, 1, current_length)
    x_new = np.linspace(0, 1, target_length)
    
    # Utilisation d'interpolation linéaire pour les masques binaires
    f = interp1d(x_old, mask.astype(float), kind='linear')
    adjusted = f(x_new) > 0.5
    
    return adjusted

def find_silence_segments(mask):
    """Identifie les segments silencieux continus avec leur durée"""
    segments = []
    in_silence = False
    start_idx = 0
    
    for i, is_silent in enumerate(mask):
        if is_silent and not in_silence:
            start_idx = i
            in_silence = True
        elif not is_silent and in_silence:
            duration = i - start_idx
            segments.append((start_idx, i-1, duration))
            in_silence = False
    
    if in_silence:
        duration = len(mask) - start_idx
        segments.append((start_idx, len(mask)-1, duration))
    
    return segments

def detect_silence(audio_path, top_db=25, hop_length=512, n_fft=2048, min_duration=0.1):
    """Détection robuste avec filtrage des courts silences"""
    y, sr = librosa.load(audio_path, sr=SR)
    
    # Calculer l'énergie
    S = np.abs(librosa.stft(y, n_fft=n_fft, hop_length=hop_length))
    rms = librosa.feature.rms(S=S)
    
    # Détection basée sur l'énergie
    min_rms = np.percentile(rms, 10)
    silence_threshold = min_rms * (10 ** (top_db / 20))
    raw_mask = (rms < silence_threshold)[0]
    
    # Filtrer les courts silences
    min_frames = int(min_duration * SR / hop_length)
    filtered_mask = np.zeros_like(raw_mask)
    
    i = 0
    while i < len(raw_mask):
        if raw_mask[i]:
            j = i
            while j < len(raw_mask) and raw_mask[j]:
                j += 1
            if (j - i) >= min_frames:
                filtered_mask[i:j] = True
            i = j
        else:
            i += 1
    
    return filtered_mask
    
def dtw_path2(x, y, silence_weight=3.0, ref_silence_mask=None):
    """DTW avec pondération des régions silencieuses"""
    dist = cdist(x, y, metric=DTW_METRIC)
    
    # Appliquer le poids aux régions silencieuses
    if ref_silence_mask is not None:
        # Créer une matrice de poids
        weights = np.ones_like(dist)
        for j in range(len(ref_silence_mask)):
            if ref_silence_mask[j]:
                weights[:, j] = silence_weight
        dist *= weights
    
    # Initialisation de la matrice d'accumulation
    N, M = dist.shape
    acc = np.full((N+1, M+1), np.inf)
    acc[0, 0] = 0
    
    # Remplissage de la matrice avec fenêtrage
    for i in range(1, N+1):
        j_min = max(1, i - DTW_WINDOW) if DTW_WINDOW else 1
        j_max = min(M, i + DTW_WINDOW) if DTW_WINDOW else M
        
        for j in range(j_min, j_max+1):
            cost = dist[i-1, j-1]
            
            if DTW_STEP_PATTERN == 'symmetric2':
                min_prev = min(acc[i-1, j-1], acc[i-1, j], acc[i, j-1])
            elif DTW_STEP_PATTERN == 'asymmetric':
                min_prev = min(acc[i-1, j-1], acc[i-1, j])
            else:  # symmetric1
                min_prev = min(acc[i-1, j-1], acc[i, j-1], acc[i-1, j])
            
            acc[i, j] = cost + min_prev
    
    # Backtracking
    path = []
    i, j = N, M
    while i > 0 and j > 0:
        path.append((i-1, j-1))
        
        if DTW_STEP_PATTERN == 'symmetric2':
            dirs = [acc[i-1, j-1], acc[i-1, j], acc[i, j-1]]
        elif DTW_STEP_PATTERN == 'asymmetric':
            dirs = [acc[i-1, j-1], acc[i-1, j], np.inf]
        else:
            dirs = [acc[i-1, j-1], acc[i, j-1], acc[i-1, j]]
            
        min_idx = np.argmin(dirs)
        
        if min_idx == 0:
            i -= 1
            j -= 1
        elif min_idx == 1:
            if DTW_STEP_PATTERN == 'asymmetric':
                i -= 1
            else:
                j -= 1
        else:
            i -= 1
            
    path.reverse()
    return np.array(path), dist
    
def dtw_path(x, y, silence_params, ref_silence_mask=None, src_silence_mask=None):
    """DTW avec pondération renforcée des silences et pénalisation des mismatches"""
    dist = cdist(x, y, metric=DTW_METRIC)
    
    if ref_silence_mask is not None and src_silence_mask is not None:
        # Vérification et ajustement des dimensions
        if len(ref_silence_mask) != dist.shape[1]:
            ref_silence_mask = adjust_mask(ref_silence_mask, dist.shape[1])
        if len(src_silence_mask) != dist.shape[0]:
            src_silence_mask = adjust_mask(src_silence_mask, dist.shape[0])
        
        # Création de la matrice de pénalités
        penalty_matrix = np.ones_like(dist)
        
        # 1. Renforcement des régions silencieuses correspondantes
        for j in range(dist.shape[1]):
            if ref_silence_mask[j]:
                # Poids fort pour les silences alignés
                penalty_matrix[:, j] = silence_params['MATCHED_WEIGHT']
                
        # 2. Pénalisation des mismatches silence/parole
        for i in range(dist.shape[0]):
            for j in range(dist.shape[1]):
                if ref_silence_mask[j] and not src_silence_mask[i]:
                    # Très forte pénalité si silence ref vs parole source
                    penalty_matrix[i, j] = silence_params['MISMATCH_PENALTY']
                elif not ref_silence_mask[j] and src_silence_mask[i]:
                    # Pénalité si parole ref vs silence source
                    penalty_matrix[i, j] = silence_params['MISMATCH_PENALTY'] * 0.5
        
        # 3. Application des pénalités
        dist *= penalty_matrix
        
        # 4. Bonus pour les longs silences
        silence_segments = find_silence_segments(ref_silence_mask)
        for start, end, duration in silence_segments:
            if duration > silence_params['LONG_SILENCE_THRESHOLD']:
                for j in range(start, end+1):
                    penalty_matrix[:, j] *= silence_params['LONG_SILENCE_BONUS']
    
    return dist
    
def standard_dtw_path(dist_matrix):
    """DTW standard optimisé pour grandes matrices"""
    N, M = dist_matrix.shape
    acc = np.full((N+1, M+1), np.inf)
    acc[0, 0] = 0
    
    # Remplissage de la matrice
    for i in range(1, N+1):
        for j in range(1, M+1):
            cost = dist_matrix[i-1, j-1]
            acc[i, j] = cost + min(acc[i-1, j], acc[i, j-1], acc[i-1, j-1])
    
    # Backtracking
    path = []
    i, j = N, M
    while i > 0 and j > 0:
        path.append((i-1, j-1))
        if i == 1:
            j -= 1
        elif j == 1:
            i -= 1
        else:
            idx = np.argmin([acc[i-1, j-1], acc[i-1, j], acc[i, j-1]])
            if idx == 0: i -= 1; j -= 1
            elif idx == 1: i -= 1
            else: j -= 1
    
    path.reverse()
    return np.array(path)  
    
def create_time_map3(dtw_path, fps_out):
    hop_sec = HOP_LENGTH / SR
    ref_sec = dtw_path[:, 1] * hop_sec
    src_sec = dtw_path[:, 0] * hop_sec
    
    # Dédoublonnage et tri
    sorted_idx = np.argsort(ref_sec)
    ref_sec = ref_sec[sorted_idx]
    src_sec = src_sec[sorted_idx]
    
    # Interpolation avec gestion des valeurs uniques
    _, unique_idx = np.unique(ref_sec, return_index=True)
    ref_sec = ref_sec[unique_idx]
    src_sec = src_sec[unique_idx]
    
    # Choix de la méthode d'interpolation
    kind = INTERPOLATION if len(ref_sec) > 3 else 'linear'
    
    f = interp1d(
        ref_sec, 
        src_sec, 
        kind=kind,
        bounds_error=False, 
        fill_value="extrapolate"
    )
    
    out_dur = ref_sec[-1]
    n_out = int(np.round(out_dur * fps_out))
    out_times = np.arange(n_out) / fps_out
    in_times = f(out_times)
    
    return np.clip(in_times, 0, src_sec[-1])

def create_time_map(dtw_path, fps_out):
    """Crée une carte temporelle robuste avec gestion des erreurs"""
    try:
        hop_sec = HOP_LENGTH / SR
        
        # Vérification de la validité du chemin DTW
        if len(dtw_path) < 2:
            raise ValueError("Chemin DTW trop court pour l'interpolation")
            
        ref_sec = dtw_path[:, 1] * hop_sec
        src_sec = dtw_path[:, 0] * hop_sec
        
        # Vérifier et corriger l'ordre chronologique
        if not np.all(np.diff(ref_sec) >= 0):
            sorted_idx = np.argsort(ref_sec)
            ref_sec = ref_sec[sorted_idx]
            src_sec = src_sec[sorted_idx]
        
        # Éliminer les doublons
        _, unique_idx = np.unique(ref_sec, return_index=True)
        ref_sec = ref_sec[unique_idx]
        src_sec = src_sec[unique_idx]
        
        # Vérifier à nouveau après le traitement
        if len(ref_sec) < 2:
            raise ValueError("Pas assez de points uniques après traitement")
        
        # Créer la fonction d'interpolation
        interp_func = interp1d(
            ref_sec, 
            src_sec, 
            kind='linear',
            bounds_error=False,
            fill_value=(src_sec[0], src_sec[-1]))
        
        # Calculer la durée totale basée sur l'audio référence
        out_dur = ref_sec[-1]
        n_out = int(np.ceil(out_dur * fps_out))  # Utiliser ceil pour couvrir toute la durée
        
        # Créer les points temporels de sortie
        out_times = np.linspace(0, out_dur, n_out)
        in_times = interp_func(out_times)
        
        # Journalisation de débogage
        print(f"Durée référence: {out_dur:.2f}s, Frames sortie: {n_out}")
        print(f"Temps source min: {min(in_times):.2f}s, max: {max(in_times):.2f}s")
        
        return in_times
    
    except Exception as e:
        print(f"Erreur dans create_time_map: {e}")
        # Solution de repli: mapping linéaire
        duration = 10.0  # Durée par défaut
        return np.linspace(0, duration, int(duration * fps_out))

def warp_video_opencv(input_video, time_map, output_path, ref_audio=None, target_fps=30):
    """Fonction de warping vidéo améliorée avec journalisation"""
    cap = cv2.VideoCapture(input_video)
    if not cap.isOpened():
        raise IOError(f"Impossible d'ouvrir la vidéo: {input_video}")
    
    fps_in = cap.get(cv2.CAP_PROP_FPS)
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    print(f"Vidéo source: {n_frames} frames, {fps_in:.2f} FPS, {width}x{height}")
    print(f"Time_map: {len(time_map)} points, durée estimée: {len(time_map)/target_fps:.2f}s")
    
    # Lire toutes les frames
    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)
    cap.release()
    
    if not frames:
        raise ValueError("Aucune frame lue dans la vidéo source")
    
    # Créer le writer de sortie
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, target_fps, (width, height))
    
    if not out.isOpened():
        raise IOError(f"Impossible de créer: {output_path}")
    
    # Calculer les temps source
    duration = len(frames) / fps_in
    src_times = np.linspace(0, duration, len(frames))
    
    # Warping frame par frame
    for i, t in enumerate(time_map):
        # Vérifier les limites
        t = max(0, min(t, duration - 0.001))
        
        # Trouver les frames adjacentes
        idx = np.searchsorted(src_times, t)
        idx_left = max(0, min(idx - 1, len(frames) - 1))
        idx_right = max(0, min(idx, len(frames) - 1))
        
        # Cas spéciaux aux limites
        if idx_left == idx_right:
            frame = frames[idx_left]
        else:
            # Interpolation linéaire
            t_left = src_times[idx_left]
            t_right = src_times[idx_right]
            alpha = (t - t_left) / (t_right - t_left)
            frame = cv2.addWeighted(frames[idx_left], 1 - alpha, frames[idx_right], alpha, 0)
        
        out.write(frame)
        
        # Journalisation périodique
        if i % 100 == 0:
            print(f"Frame {i}/{len(time_map)}: t={t:.2f}s, frame={idx_left}-{idx_right}")
    
    out.release()
    print(f"Vidéo warpée sauvegardée: {output_path}")
    
    # Ajouter l'audio si nécessaire
    if ref_audio:
        final_output = output_path.replace('.mp4', '_with_audio.mp4')
        print(f"Ajout de l'audio: {ref_audio}")
        
        video_clip = VideoFileClip(output_path)
        audio_clip = AudioFileClip(ref_audio)
        
        # Ajuster la durée audio à la vidéo
        if audio_clip.duration > video_clip.duration:
            audio_clip = audio_clip.subclip(0, video_clip.duration)
        
        video_clip = video_clip.set_audio(audio_clip)
        video_clip.write_videofile(
            final_output, 
            codec='libx264', 
            audio_codec='aac',
            fps=target_fps
        )
        return final_output
        
    # Vérification par affichage de l'alignement des silences
    if ref_audio:
        # Calculer l'énergie audio synchronisée
        audio_clip = AudioFileClip(ref_audio)
        audio_energy = []
        for t in out_times:
            start = max(0, t - 0.1)
            end = min(audio_clip.duration, t + 0.1)
            segment = audio_clip.subclip(start, end)
            energy = np.sqrt(np.mean(segment.to_soundarray()**2))
            audio_energy.append(energy)
        
        # Visualiser l'alignement
        plt.figure(figsize=(12, 4))
        plt.plot(audio_energy, 'b-', label='Énergie audio')
        plt.plot(time_map, 'r-', label='Mapping temporel')
        plt.title('Vérification alignement silences')
        plt.legend()
        plt.savefig('alignment_validation.png')
        plt.close()

    
    return output_path
    
 
# =====================================================================
# EXEMPLE DE CONFIGURATION OPTIMISÉE POUR DIFFÉRENTS CAS
# =====================================================================

# SILENCE_CONFIG = {
    # 'SILENCE_THRESHOLD': 30,      # dB (plus bas = plus sensible)
    # 'SILENCE_WEIGHT': 5.0,        # Facteur de pondération
    # 'MIN_SILENCE_DURATION': 0.1   # Durée minimale pour considérer un silence (secondes)
# }
SILENCE_CONFIG = {
    'MATCHED_WEIGHT': 0.1,          # Poids fort pour les silences alignés
    'MISMATCH_PENALTY': 100.0,       # Pénalité énorme pour les mismatches
    'LONG_SILENCE_BONUS': 0.05,      # Bonus supplémentaire pour longs silences
    'LONG_SILENCE_THRESHOLD': 20,    # Nombre de trames pour un "long" silence (∼1s)
    'TOP_DB': 25,                    # Seuil de détection des silences
    'MIN_SILENCE_DURATION': 0.1      # Durée minimale (s)
}

def get_optimized_config(scenario):
    """Retourne une configuration optimisée pour différents cas"""
    configs = {
        'default': {
            'SR': 22050,
            'HOP_LENGTH': 256,
            'N_MFCC': 20,
            'USE_DELTAS': True,
            'USE_DELTA_DELTAS': True,
            'DTW_METRIC': 'euclidean',
            'DTW_STEP_PATTERN': 'symmetric2',
            'SMOOTH_SIGMA': 10,
            'INTERPOLATION': 'cubic'
        },
        'high_precision': {
            'SR': 44100,
            'HOP_LENGTH': 128,
            'N_MFCC': 30,
            'N_MELS': 128,
            'DTW_WINDOW': 100,
            'SMOOTH_SIGMA': 5,
            'INTERPOLATION': 'cubic'
        },
        'fast_processing': {
            'HOP_LENGTH': 512,
            'N_MFCC': 13,
            'USE_DELTAS': False,
            'USE_DELTA_DELTAS': False,
            'DTW_WINDOW': 30,
            'SMOOTH_SIGMA': 20,
            'INTERPOLATION': 'linear'
        },
        'noisy_audio': {
            'N_MFCC': 40,
            'N_MELS': 128,
            'DTW_METRIC': 'cosine',
            'SMOOTH_SIGMA': 25,
            'DTW_WINDOW': 80
        },
        'silence_sensitive': {
            'SILENCE_THRESHOLD': 20.0,
            'SILENCE_WEIGHT': 1.0,
            'MIN_SILENCE_DURATION': 1.0
        },
        'strong_silence': {
            'MATCHED_WEIGHT': 8.0,          # Poids fort pour les silences alignés
            'MISMATCH_PENALTY': 5.0,       # Pénalité énorme pour les mismatches
            'LONG_SILENCE_BONUS': 0.5,      # Bonus supplémentaire pour longs silences
            'LONG_SILENCE_THRESHOLD': 50,    # Nombre de trames pour un "long" silence (∼1s)
            'TOP_DB': 25,                    # Seuil de détection des silences
            'MIN_SILENCE_DURATION': 0.5      # Durée minimale (s)
        }
    }
    return configs.get(scenario, configs['default'])

# Utilisation dans main():
def main():
    # Charger une configuration optimisée
    # config = get_optimized_config('high_precision')
    # config['DTW_STEP_PATTERN'] = 'asymmetric'  # Pour les vidéos plus longues que l'audio
    # config['INTERPOLATION'] = 'quadratic'       # Interpolation plus précise

    # config = get_optimized_config('noisy_audio')
    # config['N_MFCC'] = 40       # Plus de caractéristiques pour mieux résister au bruit
    # config['DTW_WINDOW'] = 200  # Fenêtre large pour éviter les faux alignements   
    # config = get_optimized_config('silence_sensitive')
    # Charger la configuration silencieuse
    config = get_optimized_config('strong_silence')
     
    # Appliquer la configuration
    # global SR, HOP_LENGTH, N_MFCC, USE_DELTAS, USE_DELTA_DELTAS
    # global DTW_METRIC, DTW_STEP_PATTERN, DTW_WINDOW, SMOOTH_SIGMA, INTERPOLATION
    
    # SR = config.get('SR', SR)
    # HOP_LENGTH = config.get('HOP_LENGTH', HOP_LENGTH)
    # N_MFCC = config.get('N_MFCC', N_MFCC)
    # USE_DELTAS = config.get('USE_DELTAS', USE_DELTAS)
    # USE_DELTA_DELTAS = config.get('USE_DELTA_DELTAS', USE_DELTA_DELTAS)
    # DTW_METRIC = config.get('DTW_METRIC', DTW_METRIC)
    # DTW_STEP_PATTERN = config.get('DTW_STEP_PATTERN', DTW_STEP_PATTERN)
    # DTW_WINDOW = config.get('DTW_WINDOW', DTW_WINDOW)
    # SMOOTH_SIGMA = config.get('SMOOTH_SIGMA', SMOOTH_SIGMA)
    # INTERPOLATION = config.get('INTERPOLATION', INTERPOLATION)
    
    # Chemins corrigés avec vérification (paramétrables par CLI)
    import argparse
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from common.usc import outputs_dir

    _p = argparse.ArgumentParser(
        description="Warping temporel d'une vidéo IRM sur un audio de référence (DTW MFCC).")
    _p.add_argument("--input-video", default=None, help="Vidéo d'entrée (avec audio)")
    _p.add_argument("--ref-audio", default=None, help="Audio de référence (.wav)")
    _p.add_argument("--output-video", default=None, help="Vidéo warpée en sortie (.avi)")
    _p.add_argument("--fps-out", type=float, default=23.18)
    _p.add_argument("--no-open", action="store_true", help="Ne pas ouvrir le lecteur média à la fin")
    _a, _ = _p.parse_known_args()

    base_dir = outputs_dir() / "ema2polar"
    base_dir.mkdir(parents=True, exist_ok=True)
    # input_video = usc_dir('mri_avi_audio') / 'usctimit_mri_f1_221_225_withaudio.avi'
    input_video = _a.input_video or os.path.join(base_dir, 'final_with_audio.mp4')
    ref_audio = _a.ref_audio or os.path.join(base_dir, 'slow_audio.wav')
    output_video = _a.output_video or os.path.join(base_dir, 'testvideowarp.avi')
    fps_out = _a.fps_out

 
    # Vérification des chemins
    if not os.path.exists(input_video):
        print(f"ERREUR: Fichier vidéo introuvable: {input_video}")
        sys.exit(1)
        
    if not os.path.exists(ref_audio):
        print(f"ERREUR: Fichier audio introuvable: {ref_audio}")
        sys.exit(1)

    try:
        with tempfile.TemporaryDirectory() as tmp_dir:
            print(f"Répertoire temporaire: {tmp_dir}")
            
            # Extraction audio
            src_wav = os.path.join(tmp_dir, "src.wav")
            extract_audio(input_video, src_wav)
            print("Audio extrait")
            
            # chroma_src = compute_chroma(src_wav)
            # chroma_ref = compute_chroma(ref_audio)
            # # Calcul des caractéristiques
            mfcc_src = compute_mfcc(src_wav)
            mfcc_ref = compute_mfcc(ref_audio)
            print(f"MFCC source: {mfcc_src.shape}, référence: {mfcc_ref.shape}")
    
            # Détection des silences dans les deux audios
            ref_silence_mask = detect_silence(
                ref_audio,
                top_db=config['TOP_DB'],
                hop_length=HOP_LENGTH,
                n_fft=N_FFT,
                min_duration=config['MIN_SILENCE_DURATION']
            )
            
            src_silence_mask = detect_silence(
                src_wav,
                top_db=config['TOP_DB'],
                hop_length=HOP_LENGTH,
                n_fft=N_FFT,
                min_duration=config['MIN_SILENCE_DURATION']
            )
            
            # Visualisation des masques
            plt.figure(figsize=(15, 6))
            plt.subplot(211)
            plt.plot(ref_silence_mask, 'r-')
            plt.title('Masque de silence - Référence')
            plt.subplot(212)
            plt.plot(src_silence_mask, 'b-')
            plt.title('Masque de silence - Source')
            plt.savefig('silence_masks_comparison.png')
            
            # Calcul de la matrice de distance avec renforcement des silences
            dist = dtw_path(
                mfcc_src, 
                mfcc_ref,
                config,
                ref_silence_mask,
                src_silence_mask
            )
            
            # DTW standard sur la matrice modifiée
            path = standard_dtw_path(dist)
            
            # Visualisation
            plot_dtw_matrix(dist, path, "dtw_matrix.png", mfcc_src, mfcc_ref)
            
            # Lissage
            path = smooth_dtw(path, SMOOTH_SIGMA)
            
            # Création de la carte temporelle
            time_map = create_time_map(path, fps_out)
            print(f"Time_map créé: {len(time_map)} points")
            
            # Visualisation
            plot_time_mapping(time_map, 'time_mapping.png', fps_out)
            
            # Warping vidéo
            warped_no_audio = os.path.join(tmp_dir, "warped_no_audio.mp4")
            final_output = warp_video_opencv(
                input_video, 
                time_map, 
                warped_no_audio, 
                ref_audio=ref_audio,
                target_fps=fps_out
            )
            
            # Copie du résultat
            if final_output and os.path.exists(final_output):
                shutil.copy(final_output, output_video)
                print(f"Vidéo finale copiée: {output_video}")
                
                # Ouvrir le résultat pour vérification (sauf --no-open)
                if sys.platform == 'win32' and not _a.no_open:
                    os.startfile(output_video)
    
    except Exception as e:
        print(f"ERREUR: {str(e)}")
        traceback.print_exc()

if __name__ == "__main__":
    main()