# Version intégrée du code avec fenêtre vidéo MRI 256x256

import os
import csv
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.widgets import Slider
from pathlib import Path
import scipy.io
import scipy.io.wavfile as wavfile
from matplotlib.patches import Rectangle
from scipy.linalg import svd
from scipy import signal
import imageio

# ================================================================
# CONFIGURATION
# ================================================================

FULL = 0
if FULL:
    SENSOR_NAMES = ['TTx', 'TTy', 'TDx', 'TDy', 'TBx', 'TBy', 'JAWx', 'JAWy', 'ULx', 'ULy', 'LLx', 'LLy']
else:
    # SENSOR_NAMES = ['TTx', 'TTy', 'TBv', 'TBh', 'JAW', 'LP', 'LA'] # 7 variables
    SENSOR_NAMES = ['Tip', 'Drsm', 'Body', 'JAW', 'LP', 'LA'] # 6 variables

SRATE = 100
CRATE = 25 # 25 / 23.17

# ================================================================
# Chargement vidéo
# ================================================================

def load_mri_video(video_path):
    if not video_path.exists():
        print("⚠ Vidéo MRI introuvable :", video_path)
        return None
    try:
        vid = imageio.get_reader(video_path)
        return vid
    except Exception as e:
        print("Erreur lecture vidéo MRI:", e)
        return None

# ================================================================
# FONCTIONS DE LECTURE
# ================================================================

def reduce_to_9vars_old(data12):
    """
    data12 : array shape (12, n_frames)
    Retourne un array (9, n_frames) dans l'ordre :
        ['TTx','TTy','TDx','TDy','TBx','TBy','JAW','LP','LA']
    """
    TTx, TTy, TDx, TDy, TBx, TBy, JAWx, JAWy, ULx, ULy, LLx, LLy = data12

    JAW = np.sqrt(JAWx**2 + JAWy**2)
    LP  = (ULx + LLx) / 2
    LA  = np.sqrt((ULx - LLx)**2 + (ULy - LLy)**2)
    TBh = (TBx + TDx) / 2
    TBv = (TBy + TDy) / 2

    # data9 = np.vstack([TTx, TTy, TDx, TDy, TBx, TBy, JAW, LP, LA])
    data9 = np.vstack([TTx, TTy, TBv, TBh, JAW, LP, LA])
    return data9
    
def reduce_to_9vars(data12):
    """
    data12 : array shape (12, n_frames)
    Retourne un array (9, n_frames) dans l'ordre :
        ['TTx','TTy','TDx','TDy','TBx','TBy','JAW','LP','LA']
    """
    TTx, TTy, TDx, TDy, TBx, TBy, JAWx, JAWy, ULx, ULy, LLx, LLy = data12

    JAW = - np.sqrt(JAWx**2 + JAWy**2)
    LP  = (ULx + LLx) / 2
    LA  = np.sqrt((ULx - LLx)**2 + (ULy - LLy)**2)
    Body = (TTx + TBx + TDx) / 3 # position de la langue avant/arriere
    
    # Drsm = -((TBy - np.mean(TBy)) + (TDy - np.mean(TDy)))   # position de la langue Haut/bas
    Drsm = -(TBy + TDy) / 2   # position de la langue Haut/bas

    Tip = (TTx + TTy) / 2
    # Tip = np.sqrt((TTx - max(TTx))**2 + (TTy - max(TTy))**2) # recherche de la distance par rapport au point de contact
    # Tip = tip_curvature(TTx, TTy, TBx, TBy, TBx, TBy) # TTx / np.sqrt(TTx**2 + TTy**2)
    # plt.plot(Tip)
    # plt.show()
    # data9 = np.vstack([Tip, Drsm, Body, JAW, LP, LA])
    
    # data9 = np.vstack([TTx, TTy, TDx, TDy, TBx, TBy, JAW, LP, LA])
    data9 = np.vstack([Tip, Drsm, Body, JAW, LP, LA])
    
    
    return data9


def reduce_to_9vars_model(data12):
    """
    data12 : array shape (12, n_frames)
    Retourne un array (9, n_frames) dans l'ordre :
        ['TTx','TTy','TDx','TDy','TBx','TBy','JAW','LP','LA']
    """
    TTx, TTy, TDx, TDy, TBx, TBy, JAWx, JAWy, ULx, ULy, LLx, LLy = data12

    JAW = - np.sqrt(JAWx**2 + JAWy**2)
    LP  = - (ULx + LLx) / 2
    LA  = np.sqrt((ULx - LLx)**2 + (ULy - LLy)**2)
    Body = - np.sqrt(TBx**2 + TDx**2)  # (TTx + TBx + TDx) / 3 # position de la langue avant/arriere
    
    Tip = - (TTx + TTy) / 2 # - np.sqrt(TTx**2 + TTy**2) Seule différence avec Tip = TTy
    
    Drsm = (TBy + TDy) / 2  # position de la langue Haut/bas

    # data9 = np.vstack([TTx, TTy, TDx, TDy, TBx, TBy, JAW, LP, LA])
    data9 = np.vstack([Tip, Drsm, Body, JAW, LP, LA])
    return data9

def interpolate_nans(data):
    """Interpolation linéaire sur les NaN dans un tableau 2D."""
    for i in range(data.shape[1]):
        col = data[:, i]
        nans = np.isnan(col)
        if np.any(nans):
            not_nans = ~nans
            col[nans] = np.interp(np.flatnonzero(nans),
                                  np.flatnonzero(not_nans), col[not_nans])
        data[:, i] = col
    return data


def read_audio_waveform(audio_path):
    """Lit un fichier WAV et retourne le signal normalisé + fréquence d’échantillonnage."""
    sr, audio = wavfile.read(audio_path)
    if len(audio.shape) > 1:
        audio = audio[:, 0]
    audio = audio.astype(np.float32)
    if np.max(np.abs(audio)) > 0:
        audio /= np.max(np.abs(audio))
    return audio, sr

def read_ema_npy_or_mat(file_path):
    """
    Lit un fichier .npy ou .mat contenant des données EMA ou articulatoires.
    Retourne :
        data : np.ndarray de dimensions (n_sensors, n_frames)
        n_frames : int
    """

    if file_path.suffix == '.npy':
        ema_dict = np.load(file_path, allow_pickle=True).item()

        # Cas 1 : format 'params_phase_100' ou 'params_100' (ancienne version)
        if 'params_phase_100' in ema_dict:
            data = np.array(ema_dict['params_phase_100'])
            n_frames = data.shape[0]
            print(f"→ {file_path.name}: format 'params_phase_100', shape = {data.shape}")
            # data shape (n_frames, n_params) -> return transposed (n_params, n_frames)
            data12 = data.T
            data9 = reduce_to_9vars(data12)
            return data9, n_frames
        elif 'params_100' in ema_dict:
            data = np.array(ema_dict['params_100'])
            n_frames = data.shape[0]
            print(f"→ {file_path.name}: format 'params_100', shape = {data.shape}")
            data = np.hstack(arr_list)
            data12 = data.T
            data9 = reduce_to_9vars(data12)
            return data9, n_frames
        # Cas 2 : format par capteurs (clé = 'TT', 'UL', 'LL', etc.)
        else:
            channels = list(ema_dict.keys())
            arr_list = []
            for ch in channels:
                arr = np.array(ema_dict[ch])
                if arr.ndim == 1:
                    arr = arr[:, None]
                arr_list.append(arr)
            data = np.hstack(arr_list)
            n_frames = data.shape[0] # Attention à la transposition
            print(f"→ {file_path.name}: {len(channels)} capteurs, shape = {data.shape}")
            data12 = data.T
            data9 = reduce_to_9vars(data12)
            return data9, n_frames
    elif file_path.suffix == '.mat':
        mat = scipy.io.loadmat(file_path)
        ema_key = [k for k in mat.keys() if not k.startswith("__")][0]
        ema_struct = mat[ema_key]

        channels = ['TT', 'TD', 'TB', 'JAW', 'UL', 'LL']
        arr_list = []
        for ch in channels:
            try:
                names = [ema_struct[0, j]['NAME'][0] for j in range(ema_struct.shape[1])]
            except Exception:
                names = []
            if ch in names:
                idx = names.index(ch)
                sig = np.array(ema_struct[0, idx]['SIGNAL'], dtype=float)
                if sig.ndim == 1:
                    sig = sig[:, None]
                arr_list.append(sig[:, :2])  # on ne garde que X,Y
        # Interpolation des NaNs
        if len(arr_list) == 0:
            raise ValueError("Aucun capteur trouvé dans le .mat selon les noms attendus.")
        data_brut = np.hstack(arr_list)
        data = interpolate_nans(data_brut)
        n_frames = data.shape[0]
        print(f"→ {file_path.name}: {len(arr_list)} capteurs, shape = {data.shape}")
        data = interpolate_nans(data_brut)
        data12 = np.array(data).T
        data9 = reduce_to_9vars(data12)
        return data9, n_frames
    else:
        raise ValueError(f"Format non supporté : {file_path.suffix}")

def read_ema_npy_or_mat_full(file_path):
    """
    Lit un fichier .npy ou .mat contenant des données EMA ou articulatoires.
    Retourne :
        data : np.ndarray de dimensions (n_frames, n_channels)
        n_frames : int
    """

    if file_path.suffix == '.npy':
        ema_dict = np.load(file_path, allow_pickle=True).item()

        # Cas 1 : format 'params_phase_100' ou 'params_100' (ancienne version)
        if 'params_phase_100' in ema_dict:
            data = np.array(ema_dict['params_phase_100'])
            n_frames = data.shape[0]
            print(f"→ {file_path.name}: format 'params_phase_100', shape = {data.shape}")
            return data, n_frames

        elif 'params_100' in ema_dict:
            data = np.array(ema_dict['params_100'])
            n_frames = data.shape[0]
            print(f"→ {file_path.name}: format 'params_100', shape = {data.shape}")
            return data, n_frames

        # Cas 2 : format par capteurs (clé = 'TT', 'UL', 'LL', etc.)
        else:
            channels = list(ema_dict.keys())
            arr_list = []
            for ch in channels:
                arr = np.array(ema_dict[ch])
                if arr.ndim == 1:
                    arr = arr[:, None]
                arr_list.append(arr)
            data = np.hstack(arr_list)
            n_frames = data.shape[0] # Attention à la transposition
            print(f"→ {file_path.name}: {len(channels)} capteurs, shape = {data.shape}")
            return data.T, n_frames

    elif file_path.suffix == '.mat':
        mat = scipy.io.loadmat(file_path)
        ema_key = [k for k in mat.keys() if not k.startswith("__")][0]
        ema_struct = mat[ema_key]

        channels = ['TT', 'TD', 'TB', 'JAW', 'UL', 'LL']
        arr_list = []
        for ch in channels:
            names = [ema_struct[0, j]['NAME'][0] for j in range(ema_struct.shape[1])]
            if ch in names:
                idx = names.index(ch)
                sig = np.array(ema_struct[0, idx]['SIGNAL'], dtype=float)
                if sig.ndim == 1:
                    sig = sig[:, None]
                arr_list.append(sig[:, :2])  # on ne garde que X,Y
        # Interpolation des NaNs
        data_brut = np.hstack(arr_list)
        data = interpolate_nans(data_brut)
        n_frames = data.shape[0]
        print(f"→ {file_path.name}: {len(arr_list)} capteurs, shape = {data.shape}")
        return np.array(data).T, n_frames

    else:
        raise ValueError(f"Format non supporté : {file_path.suffix}")

def extract_phoneme_labels_per_frame(trans_path, n_frames, srate):
    labels = [''] * n_frames
    with open(trans_path, 'r') as f:
        reader = csv.reader(f)
        for row in reader:
            if len(row) < 3:
                continue
            try:
                start_idx = int(float(row[0]) * srate)
                end_idx = min(int(float(row[1]) * srate), n_frames)
                label = row[2].strip()
                for i in range(start_idx, end_idx):
                    labels[i] = label
            except:
                continue
    return labels

# ================================================================
# ANALYSE & VISUALISATION
# ================================================================
def compute_projection_ratio_3D(ema_segment, sensor_names=SENSOR_NAMES):
    """Analyse de la projection 3D des capteurs EMA."""
    n_sensors = ema_segment.shape[0]
    
    corr_matrix = np.corrcoef(ema_segment)
    eigenvalues, eigenvectors = np.linalg.eigh(corr_matrix)
    idx = eigenvalues.argsort()[::-1]
    eigenvalues, eigenvectors = eigenvalues[idx], eigenvectors[:, idx]
    eigenvalues = np.maximum(eigenvalues, 0)
    # print(eigenvalues / np.sum(eigenvalues))
    positions_full = eigenvectors * np.sqrt(eigenvalues)
    positions_3d = positions_full[:, :3]
    projection_ratios = np.linalg.norm(positions_3d, axis=1) / \
                        (np.linalg.norm(positions_full, axis=1) + 1e-10)
    variance_explained = np.sum(eigenvalues[:3]) / np.sum(eigenvalues)
    # Ajout du calcul du rang            
    # U, s, Vt = svd(ema_segment, full_matrices=False)
    s = eigenvalues
    s /= np.sum(s)
    # print(s[0])
    # print(s)
    entropy = -np.sum(s * np.log(s + 1e-10))
    eff_rank = np.exp(entropy)
    # print(eff_rank)
  
    return {
        "projection_ratios": projection_ratios,
        "variance_explained": variance_explained,
        "positions_3d": positions_3d,
        "sensor_names": sensor_names,
        "effective rank": eff_rank
    }

def compute_projection_ratio(ema_segment, sensor_names=SENSOR_NAMES):
    """Analyse de la projection 2D des capteurs EMA (affichage 3D conservé)."""
    n_sensors = ema_segment.shape[0]
    
    corr_matrix = np.corrcoef(ema_segment)
    eigenvalues, eigenvectors = np.linalg.eigh(corr_matrix)
    idx = eigenvalues.argsort()[::-1]
    eigenvalues, eigenvectors = eigenvalues[idx], eigenvectors[:, idx]
    eigenvalues = np.maximum(eigenvalues, 0)
    
    positions_full = eigenvectors * np.sqrt(eigenvalues)
    positions_3d = positions_full[:, :3]  # CONSERVÉ pour l'affichage 3D
    
    # MODIFICATION CRITIQUE : Calcul du ratio en 2D au lieu de 3D
    positions_2d = positions_full[:, :1]  # Projection 2D pour le ratio - Projection 1D = 1
    projection_ratios = np.linalg.norm(positions_2d, axis=1) / \
                        (np.linalg.norm(positions_full, axis=1) + 1e-10)
    
    # Variance expliquée par les 2 premières composantes (pour la métrique 2D)
    variance_explained = np.sum(eigenvalues[:1]) / np.sum(eigenvalues) # Projection 2D pour le ratio - Projection 1D = 1
    
    # Calcul du rang effectif
    s = eigenvalues
    s /= np.sum(s)
    entropy = -np.sum(s * np.log(s + 1e-10))
    eff_rank = np.exp(entropy)
  
    return {
        "projection_ratios": projection_ratios,  # Maintenant en 2D
        "variance_explained": variance_explained,  # Maintenant pour 2D
        "positions_3d": positions_3d,  # CONSERVÉ pour l'affichage 3D
        "sensor_names": sensor_names,
        "effective rank": eff_rank
    }

# ================================================================
# PLOT PRINCIPAL + INTÉGRATION FENÊTRE MRI
# ================================================================

def plot_3d_with_projection_slider(ema_data,
                                         sensor_names=None,
                                         ema_sample_rate=SRATE,
                                         window_size=25, mri_video=None,
                                         model_video=None,
                                         phoneme_labels=None):
    """
    Affichage 3D + 12 paramètres EMA avec surbrillance progressive de la fenêtre courante.
    Zoom automatique sur la fenêtre en cours.
    """
    n_sensors, n_timepoints = ema_data.shape
    if sensor_names is None:
        sensor_names = [f"S{i+1}" for i in range(n_sensors)]

    fig = plt.figure(figsize=(18, 10))
    gs = gridspec.GridSpec(
        3, 2,
        # width_ratios=[2.5, 2.5, 1],  # vidéo nettement agrandie
        width_ratios=[3, 1.5],  # vidéo nettement agrandie
        height_ratios=[4, 1.5, 0.8],
        hspace=0.05,
        wspace=0.25
    )

    ax_mri = fig.add_subplot(gs[0, 0])
    ax_mri.set_title("EMA & IRM-ctw (trame courante)")
    ax_mri.axis("off")

    # Lire la 1ère frame de la vidéo (pour connaître taille/canaux)
    first_frame = mri_video.get_data(0)

    # Affichage couleur si la vidéo est RGB, sinon en niveaux de gris
    if first_frame.ndim == 3 and first_frame.shape[2] == 3:
        mri_img = ax_mri.imshow(first_frame, interpolation="nearest")
    else:
        mri_img = ax_mri.imshow(first_frame, cmap="gray", vmin=0, vmax=255, interpolation="nearest")

    ax_model = fig.add_subplot(gs[0, 1])
    ax_model.set_title("Maeda Model (trame courante)")
    ax_model.axis("off")

    # Lire la 1ère frame de la vidéo (pour connaître taille/canaux)
    first_frame_model = model_video.get_data(0)

    # Affichage couleur si la vidéo est RGB, sinon en niveaux de gris
    if first_frame_model.ndim == 3 and first_frame_model.shape[2] == 3:
        model_img = ax_model.imshow(first_frame_model, interpolation="nearest")
    else:
        model_img = ax_model.imshow(first_frame_model, cmap="gray", vmin=0, vmax=255, interpolation="nearest")

    ax_params = fig.add_subplot(gs[1, :])
    ax_slider = fig.add_subplot(gs[2, :])

    current_start = 0
    current_time_line = None
    window_rect = None
    ema_duration = n_timepoints / ema_sample_rate
    ema_duration_global = ema_duration

    t_params = np.arange(n_timepoints) / ema_sample_rate
    ema_norm = (ema_data - np.mean(ema_data, axis=1, keepdims=True)) / \
               (np.std(ema_data, axis=1, keepdims=True) + 1e-9)

    # Tracer toutes les courbes EMA en gris clair
    colors = plt.cm.tab20(np.linspace(0, 1, n_sensors))
    base_lines = []
    highlight_lines = []
    for i in range(n_sensors):
        line, = ax_params.plot(t_params, ema_norm[i], color=colors[i], lw=1.5) # color='lightgray', lw=0.8)
        base_lines.append(line)
        # hl_line, = ax_params.plot([], [], color=colors[i], lw=1.5)
        # highlight_lines.append(hl_line)
    

    # --- Superposition des phonèmes ---
    if phoneme_labels is not None and len(phoneme_labels) > 0:
        current_label = None
        start_idx = 0
        for i, label in enumerate(phoneme_labels + ['_END_']):
            if label != current_label:
                if current_label and current_label != '':
                    t_start = start_idx / SRATE
                    t_end = i / SRATE
                    ax_params.axvspan(t_start, t_end, color='lightblue', alpha=0.3)
                    y_pos = ax_params.get_ylim()[1] * 0.9
                    ax_params.text((t_start + t_end) / 2, y_pos, current_label,
                                  ha='center', va='top', fontsize=8,
                                  color='darkred', rotation=0)
                    # A VOIR POUR EVITER LE DEBORDEMENT              
                    # if center_x >= slmin and center_x <= slmax:
                    #    ax_params.text(center_x, y_pos, current_label,
                    #    ha='center', va='top', fontsize=8,
                    #    color='darkred', rotation=0,
                    #    path_effects=[path_effects.withStroke(linewidth=2, foreground='black')])
                  
                current_label = label
                start_idx = i

    # Définir les limites de l'axe
    ax_params.set_xlim(0, ema_duration_global)
    ax_params.set_ylim(-4.1, 4.1)
    ax_params.set_xlabel("Temps (s)")
    ax_params.set_ylabel("Paramètres EMA normalisés")
    ax_params.grid(True, alpha=0.3)

    slider = Slider(ax=ax_slider,
                    label='Fenêtre',
                    valmin=0,
                    valmax=max(0, n_timepoints - window_size),
                    valinit=current_start,
                    valstep=max(1, window_size // 10),
                    color='orange')
                    
    # Coordonnées x fixes pour captions, juste à droite du cadre MRI
    x_right = 1.05  # en coordonnées axes (1.0 = bord droit)
    y_positions = np.linspace(1, 0, n_sensors)  # coordonnées normalisées de haut (1) vers bas (0)

    for i, name in enumerate(sensor_names):
        ax_mri.text(
            x_right,                  # légèrement à droite du cadre
            y_positions[i],
            name,
            transform=ax_mri.transAxes,  # coordonnées relatives à l'axe MRI
            fontsize=9,
            color=colors[i],
            ha='left',
            va='center',
            bbox=dict(facecolor='white', alpha=0.5, edgecolor='none', pad=1),
            zorder=30
        )

    def update_plot(val):
        nonlocal current_time_line, window_rect
        window_start = int(val)
        window_end = window_start + window_size
        window_data = ema_data[:, window_start:window_end]
        metrics = compute_projection_ratio(window_data, sensor_names=sensor_names)

        # MRI update ------------------------------------------------------------
        if mri_video is not None:
            frame_index = min(window_start + window_size // 2, n_timepoints - 1)
            try:
                frame = mri_video.get_data(frame_index)
                # si frame est RGB → on le garde tel quel
                if frame.ndim == 3 and frame.shape[2] == 3:
                    mri_img.set_data(frame)
                else:
                    mri_img.set_data(frame.astype(np.uint8))
            except Exception:
                pass

        # MODEL update ------------------------------------------------------------
        if model_video is not None:
            frame_index = min(window_start + window_size // 2, n_timepoints - 1)
            try:
                frame_model = model_video.get_data(frame_index)
                # si frame est RGB → on le garde tel quel
                if frame_model.ndim == 3 and frame_model.shape[2] == 3:
                    model_img.set_data(frame_model)
                else:
                    model_img.set_data(frame_model.astype(np.uint8))
            except Exception:
                pass


        # Paramètres / indicateurs temporels (remplace l'indicateur audio)
        center_sample = window_start + window_size // 2
        center_time = center_sample / ema_sample_rate

        # ligne verticale sur la piste paramètres
        if current_time_line is None:
            current_time_line = ax_params.axvline(center_time, color='red', linewidth=2, zorder=10)
        else:
            current_time_line.set_xdata([center_time, center_time])
        try:
            if window_rect is not None:
                if window_rect in ax_params.patches:
                    window_rect.remove()
            start_t = window_start / ema_sample_rate
            end_t = (window_start + window_size) / ema_sample_rate
            window_rect = ax_params.axvspan(start_t, end_t, alpha=0.25, color='orange', zorder=5)
        except Exception:
            window_rect = ax_params.axvspan(window_start / ema_sample_rate,
                                            (window_start + window_size) / ema_sample_rate,
                                            alpha=0.25, color='orange', zorder=5)

        
        # recentrer la vue paramètres si nécessaire (comportement identique à l'audio d'origine)
        view_margin = 0.5
        ax_params.set_xlim(max(0, center_time - view_margin),
                     min(ema_duration_global, center_time + view_margin + (window_size / ema_sample_rate)))

        fig.canvas.draw_idle()

    slider.on_changed(update_plot)
    update_plot(current_start)
    return fig, slider

def zero_phase_lowpass_filter(data, cutoff_freq=8.0, sample_rate=100.0, order=4):
    b, a = signal.butter(order, cutoff_freq / (sample_rate / 2), btype='low')
    return signal.filtfilt(b, a, data, axis=-1)
# ================================================================
# Exemple d’utilisation :
# ================================================================

# Exemple d'utilisation
if __name__ == "__main__":
    import sys
    import argparse
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from common.usc import outputs_dir, usc_dir

    _p = argparse.ArgumentParser(description="Vue 3D EMA + IRM + modèle VLAM (matplotlib interactif).")
    _p.add_argument("--usc-timit-root", default=None)
    _p.add_argument("--speaker", default="F1")
    _p.add_argument("--outputs-dir", default=None)
    _p.add_argument("--fname", default="106_110", help="Suffixe des fichiers (ex. 106_110)")
    _a, _ = _p.parse_known_args()

    # 🔧 Chemins des fichiers
    fname = _a.fname
    _VID = outputs_dir(_a.outputs_dir) / "video" / f"{_a.speaker}ctw"
    # EMA_FILE_PATH = _VID / f"ESTIM/usctimit_ema_f1_{fname}.npy"
    EMA_FILE_PATH = usc_dir("mat", speaker=_a.speaker, cli_root=_a.usc_timit_root) / f"usctimit_ema_f1_{fname}.mat"
    TRANS_FILE_PATH = usc_dir("trans", speaker=_a.speaker, cli_root=_a.usc_timit_root) / f"usctimit_ema_f1_{fname}.trans"
    # VIDEO_FILE_PATH = _VID / f"sIRMdtw/usctimit_mri_f1_{fname}_slow.mp4"
    # VIDEO_FILE_PATH = outputs_dir(_a.outputs_dir) / f"video/F1/EMAfig/usctimit_ema_f1_{fname}_slow.mp4"

    VIDEO_FILE_PATH = _VID / "EMA2IRMdtwSuperpose" / f"usctimit_ema_f1_{fname}_overlay.mp4"
    # Passer par la transformation VLAMvidmaker.py (sortie synth/Maeda)
    MODEL_FILE_PATH = Path(__file__).resolve().parents[1] / "synth" / "Maeda" / "vlm_output.avi"

    # Lecture des données EMA
    if FULL:
        ema_data_brut, n_frames = read_ema_npy_or_mat_full(EMA_FILE_PATH)
    else:
        ema_data_brut, n_frames = read_ema_npy_or_mat(EMA_FILE_PATH)
    
    # Enregistrement des données modifiées avec chemin complet
    # output_path = os.path.join("P:/Pythoncode/SPARC/Speech-Articulatory-Coding-main/Maeda", 'essai.npy')
    # np.save(output_path, ema_data_brut.T)

    # print(f"Shape data EMA = {ema_data.shape}")
    ema_data = zero_phase_lowpass_filter(ema_data_brut)

    # Lecture de la video
    print("\nChargement de la video...")
    vid = load_mri_video(VIDEO_FILE_PATH)
    print("Nombre de trames video :", vid.count_frames())

    # Lecture de la video du modèle
    print("\nChargement de la video du modèle...")
    vidmodel = load_mri_video(MODEL_FILE_PATH)
    print("Nombre de trames modèle :", vidmodel.count_frames())

    # Lecture du fichier trans 
    # trans = read_trans_file(TRANS_FILE_PATH)
    # --- Chargement des étiquettes phonétiques ---
    if os.path.exists(TRANS_FILE_PATH):
        phoneme_labels = extract_phoneme_labels_per_frame(TRANS_FILE_PATH, n_frames, SRATE)
    else:
        print(f"⚠️ Pas de .trans trouvé pour {new_filename}")
        phoneme_labels = [''] * n_frames


    # Vérifier la cohérence entre les données et les noms de capteurs
    n_sensors_data = ema_data.shape[0]
    if n_sensors_data != len(SENSOR_NAMES):
        print(f"Attention: {n_sensors_data} capteurs dans les données mais {len(SENSOR_NAMES)} noms fournis")
        if n_sensors_data < len(SENSOR_NAMES):
            sensor_names_adj = SENSOR_NAMES[:n_sensors_data]
        else:
            sensor_names_adj = SENSOR_NAMES + [f'S{i+1}' for i in range(len(SENSOR_NAMES), n_sensors_data)]
    else:
        sensor_names_adj = SENSOR_NAMES

    # Utiliser la fréquence d'échantillonnage EMA (100Hz) pour la synchronisation
    print(f"\nCréation de la visualisation interactive...")
    print(f"Données EMA: {ema_data.shape[1]} échantillons à {SRATE}Hz")

    # Créer la visualisation interactive
    fig, slider = plot_3d_with_projection_slider(
        ema_data,
        ema_sample_rate=SRATE,
        sensor_names=SENSOR_NAMES,
        window_size=15, # 10
        mri_video=vid,
        model_video=vidmodel,
        phoneme_labels=phoneme_labels
    )

    plt.show()

