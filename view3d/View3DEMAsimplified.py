import os
import csv
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.widgets import Slider
from pathlib import Path
import scipy.io
import scipy.io.wavfile as wavfile
from scipy import signal
import imageio

# ================================================================
# CONFIGURATION
# ================================================================

SRATE = 100
SENSOR_NAMES = ['Tip', 'Drsm', 'Body', 'JAW', 'LP', 'LA']


# ================================================================
# FONCTIONS POUR CHARGER LES DONNÉES DE CORRÉLATION ET DIMENSIONNALITÉ
# ================================================================

def load_correlation_and_dimensionality(file_path):
    """
    Charge les données de corrélation et dimensionnalité pour un fichier donné.
    
    Args:
        file_path: chemin complet du fichier à charger
    
    Returns:
        correlations: vecteur des corrélations
        dimensionality: vecteur des rangs effectifs
        success: booléen indiquant si le chargement a réussi
    """
    
    if not file_path.exists():
        print(f"⚠️ Fichier de corrélation/dimensionnalité non trouvé : {file_path}")
        return None, None, False
    
    try:
        # Déterminer le format du fichier par son extension
        if file_path.suffix == '.npy':
            data = np.load(file_path, allow_pickle=True).item()
        else:
            print(f"✗ Format de fichier non supporté : {file_path.suffix}")
            return None, None, False
        
        # Extraire les données
        correlations = data['correlations'].flatten()
        dimensionality = data['dimensionality'].flatten()
        
        print(f"✓ Données de corrélation/dimensionnalité chargées depuis : {file_path.name}")
        return correlations, dimensionality, True
        
    except Exception as e:
        print(f"✗ Erreur lors du chargement des données de corrélation/dimensionnalité : {e}")
        return None, None, False

# ================================================================
# UTILITAIRES
# ================================================================

def reduce_to_6vars(data12):
    TTx, TTy, TDx, TDy, TBx, TBy, JAWx, JAWy, ULx, ULy, LLx, LLy = data12
    TTx = - TTx
    TDx = - TDx
    TBx = - TBx
    JAWx = - JAWx
    ULx = - ULx
    LLx = - LLx
    
    Tip  = (TTx + TTy) / 2
    Drsm = - (TBy + TDy) / 2
    Body = (TTx + TBx + TDx) / 3
    JAW  = - np.sqrt(JAWx**2 + JAWy**2)
    LP   = (ULx + LLx) / 2
    LA   = np.sqrt((ULx - LLx)**2 + (ULy - LLy)**2)

    return np.vstack([Tip, Drsm, Body, JAW, LP, LA])


def reduce_to_6vars_mat(data12):
    TTx, TTy, TDx, TDy, TBx, TBy, JAWx, JAWy, ULx, ULy, LLx, LLy = data12

    Tip  = (TTx + TTy) / 2
    Drsm = - (TBy + TDy) / 2
    Body = (TTx + TBx + TDx) / 3 
    JAW  = - np.sqrt(JAWx**2 + JAWy**2)
    LP   = (ULx + LLx) / 2
    LA   = np.sqrt((ULx - LLx)**2 + (ULy - LLy)**2)

    return np.vstack([Tip, Drsm, Body, JAW, LP, LA])


# Ces fonctions en l'état ne servent à rien
def read_ema_npy(file_path, reduce_data=True):
    data = np.load(file_path, allow_pickle=True)
    if isinstance(data, np.ndarray) and data.ndim == 2:
        data12 = data.T
        if reduce_data:
            data_return = reduce_to_6vars(data12)
        else:
            data_return = data12   
        return data_return
    # elif isinstance(data, np.ndarray) and data.size == 1:
        # data = data.item()['ema']
        # return reduce_to_6vars(data.T)
    else:
        raise ValueError("Format EMA non reconnu")


def read_ema_npy_old(file_path):
    data = np.load(file_path, allow_pickle=True)
    if isinstance(data, np.ndarray) and data.ndim == 2:
        data12 = data.T
        return reduce_to_6vars_mat(data12)
    elif isinstance(data, np.ndarray) and data.size == 1:
        data = data.item()['ema']
        return reduce_to_6vars_mat(data.T)
    else:
        raise ValueError("Format EMA non reconnu")


def upsample_ema(data, fs_in=50, fs_out=100):
    n_sensors, n = data.shape
    t_in = np.arange(n) / fs_in
    t_out = np.arange(int(n * fs_out / fs_in)) / fs_out
    out = np.zeros((n_sensors, len(t_out)))
    for i in range(n_sensors):
        out[i] = np.interp(t_out, t_in, data[i])
    return out


def lowpass(data, cutoff=8.0, fs=100.0, order=4):
    b, a = signal.butter(order, cutoff / (fs / 2), btype='low')
    return signal.filtfilt(b, a, data, axis=1)


def extract_phonemes(trans_path, n_frames, srate):
    labels = [''] * n_frames
    with open(trans_path) as f:
        reader = csv.reader(f)
        for row in reader:
            if len(row) < 3:
                continue
            i0 = int(float(row[0]) * srate)
            i1 = min(int(float(row[1]) * srate), n_frames)
            for i in range(i0, i1):
                labels[i] = row[2]
    return labels

# ================================================================
# VIEWER MULTI-PISTES AVEC CORRÉLATION/DIMENSION
# ================================================================

def plot_correlation_dimensionality_viewer(
    correlations1, dimensionality1,
    correlations2, dimensionality2,
    correlations3, dimensionality3,
    ema_sample_rate=SRATE,
    window_size=25,
    mri_video=None,
    phoneme_labels=None,
    piste_names=["SPARC", "SPARCdtw", "EMA"]
):
    
    # ------------------------------------------------------------------
    # Vérification et préparation des données
    # ------------------------------------------------------------------
    # S'assurer que toutes les données ont la même longueur
    min_length = min(
        len(correlations1), len(dimensionality1),
        len(correlations2), len(dimensionality2),
        len(correlations3), len(dimensionality3)
    )
    
    # Tronquer toutes les données à la même longueur
    corr1 = correlations1[:min_length]
    dim1 = dimensionality1[:min_length]
    corr2 = correlations2[:min_length]
    dim2 = dimensionality2[:min_length]
    corr3 = correlations3[:min_length]
    dim3 = dimensionality3[:min_length]
    
    if 1: # affichage des corrélations
        # r = np.corrcoef(corr1, corr2)[0, 1]
        r = np.corrcoef(dim1, dim2)[0, 1]
 
        print("Corrélations canal-par-canal 1-2 :", r)

        # r = np.corrcoef(corr1, corr3)[0, 1]
        r = np.corrcoef(dim1, dim3)[0, 1]

        print("Corrélations canal-par-canal 1-3 :", r)

        # r = np.corrcoef(corr2, corr3)[0, 1]
        r = np.corrcoef(dim2, dim3)[0, 1]

        print("Corrélations canal-par-canal 2-3 :", r)

    n_timepoints = min_length
    ema_duration = n_timepoints / ema_sample_rate
    
    # ------------------------------------------------------------------
    # Calcul des limites pour la dimensionnalité
    # ------------------------------------------------------------------
    dim_data = np.concatenate([dim1, dim2, dim3])
    dim_min = np.nanmin(dim_data) if len(dim_data) > 0 else 1.0
    dim_max = np.nanmax(dim_data) if len(dim_data) > 0 else 6.0
    
    # Ajouter une marge de 10%
    margin = (dim_max - dim_min) * 0.1 if dim_max > dim_min else 0.1
    dim_min = max(1.0, dim_min - margin)
    dim_max = min(6.0, dim_max + margin)
    
    # ------------------------------------------------------------------
    # Figure & layout
    # ------------------------------------------------------------------
    fig = plt.figure(figsize=(18, 12))

    gs = gridspec.GridSpec(
        5, 3,
        width_ratios=[4, 1.5, 0.5],
        height_ratios=[4, 1.2, 1.2, 1.2, 0.8],
        hspace=0.1,
        wspace=0.25
    )

    # Axe pour la vidéo MRI
    ax_mri = fig.add_subplot(gs[0, 1])
    ax_mri.set_title("Vidéo MRI (trame courante)")
    ax_mri.axis("off")

    # Lecture première frame
    first_frame = mri_video.get_data(0)
    if first_frame.ndim == 3:
        mri_img = ax_mri.imshow(first_frame, interpolation="nearest")
    else:
        mri_img = ax_mri.imshow(first_frame, cmap="gray", vmin=0, vmax=255)

    # Axe pour les statistiques globales
    ax_stats = fig.add_subplot(gs[0, 0])
    ax_stats.axis("off")
    
    # --- Pistes de corrélation/dimensionnalité empilées ---
    ax_piste1 = fig.add_subplot(gs[1, :])
    ax_piste2 = fig.add_subplot(gs[2, :], sharex=ax_piste1)
    ax_piste3 = fig.add_subplot(gs[3, :], sharex=ax_piste1)
    ax_slider = fig.add_subplot(gs[4, :])

    piste_axes = [ax_piste1, ax_piste2, ax_piste3]
    corr_data = [corr1, corr2, corr3]
    dim_data = [dim1, dim2, dim3]

    # ------------------------------------------------------------------
    # Tracé des courbes de corrélation et dimensionnalité
    # ------------------------------------------------------------------
    t_corr = np.arange(n_timepoints) / ema_sample_rate
    ax_dim_list = []  # Pour stocker les axes secondaires
    
    for k, ax in enumerate(piste_axes):
        # Courbe de corrélation (axe gauche)
        line_corr, = ax.plot(t_corr, corr_data[k], color='tab:blue', lw=1.5, label="Corrélation")
        ax.set_ylabel(f"{piste_names[k]}", color='tab:blue')
        ax.tick_params(axis='y', labelcolor='tab:blue')
        ax.set_ylim(0, 1)
        
        # Courbe de dimensionnalité (axe droit)
        ax_dim = ax.twinx()
        line_dim, = ax_dim.plot(t_corr, dim_data[k], color='tab:green', lw=1.5, label="Dimension")
        ax_dim.set_ylabel("Dimension", color='tab:green')
        ax_dim.tick_params(axis='y', labelcolor='tab:green')
        ax_dim.set_ylim(dim_min, dim_max)
        
        ax_dim_list.append(ax_dim)
        
        # Grid et légende
        ax.grid(True, alpha=0.3)
        ax.tick_params(axis='x', which='both', 
                      bottom=False, top=False, 
                      labelbottom=False, labeltop=False)
        
        # Légende combinée
        lines = [line_corr, line_dim]
        labels = [l.get_label() for l in lines]
        ax.legend(lines, labels, loc='upper right')

    # Ajouter les étiquettes de temps sur la dernière piste
    ax_piste3.tick_params(axis='x', which='both', 
                         bottom=True, top=False, 
                         labelbottom=True, labeltop=False)
    ax_piste3.set_xlabel("Temps (s)")

    # ------------------------------------------------------------------
    # Phonèmes sur la première piste
    # ------------------------------------------------------------------
    if phoneme_labels is not None and len(phoneme_labels) > 0:
        current_label = None
        start_idx = 0
        
        # Tronquer les labels à la longueur des données
        phoneme_labels = phoneme_labels[:min_length]
        
        for i, label in enumerate(phoneme_labels + ['_END_']):
            if label != current_label:
                if current_label and current_label != '':
                    t0 = start_idx / ema_sample_rate
                    t1 = i / ema_sample_rate
                    
                    ax_piste1.axvspan(t0, t1, color='lightblue', alpha=0.3, zorder=0)
                    
                    # Positionner le texte au centre du segment
                    y_pos = ax_piste1.get_ylim()[1] * 0.9
                    ax_piste1.text((t0 + t1) / 2, y_pos, current_label,
                                  ha='center', va='top',
                                  fontsize=8, color='darkred')
                
                current_label = label
                start_idx = i

    # ------------------------------------------------------------------
    # Slider
    # ------------------------------------------------------------------
    slider = Slider(
        ax=ax_slider,
        label='Fenêtre',
        valmin=0,
        valmax=max(0, n_timepoints - window_size),
        valinit=0,
        valstep=max(1, window_size // 10),
        color='orange'
    )

    current_time_lines = [None, None, None]
    window_rects = [None, None, None]

    # ------------------------------------------------------------------
    # Fonction de mise à jour
    # ------------------------------------------------------------------
    def update_plot(val):
        window_start = int(val)
        window_end = window_start + window_size
        
        # Mise à jour de la vidéo MRI
        if mri_video is not None:
            idx = min(window_start + window_size // 2, n_timepoints - 1)
            try:
                mri_img.set_data(mri_video.get_data(idx))
            except Exception:
                pass
        
        # Calcul des statistiques pour la fenêtre courante
        if window_end <= n_timepoints:
            # Corrélations moyennes dans la fenêtre
            corr_window1 = np.mean(corr1[window_start:window_end])
            corr_window2 = np.mean(corr2[window_start:window_end])
            corr_window3 = np.mean(corr3[window_start:window_end])
            
            # Dimensions moyennes dans la fenêtre
            dim_window1 = np.mean(dim1[window_start:window_end])
            dim_window2 = np.mean(dim2[window_start:window_end])
            dim_window3 = np.mean(dim3[window_start:window_end])
            
            # Mise à jour des statistiques
            stats_text = (
                f"Statistiques fenêtre {window_start}-{window_end}\n"
                f"Corrélations moyennes:\n"
                f"  {piste_names[0]}: {corr_window1:.3f}\n"
                f"  {piste_names[1]}: {corr_window2:.3f}\n"
                f"  {piste_names[2]}: {corr_window3:.3f}\n\n"
                f"Dimensions moyennes:\n"
                f"  {piste_names[0]}: {dim_window1:.3f}\n"
                f"  {piste_names[1]}: {dim_window2:.3f}\n"
                f"  {piste_names[2]}: {dim_window3:.3f}"
            )
            
            ax_stats.clear()
            ax_stats.text(0.1, 0.5, stats_text, transform=ax_stats.transAxes,
                         verticalalignment='center', fontsize=9)
            ax_stats.axis("off")
        
        # Temps central
        center_sample = window_start + window_size // 2
        center_time = center_sample / ema_sample_rate
        
        # Zoom sur les pistes
        view_margin = 0.5
        xmin = max(0, center_time - view_margin)
        xmax = min(ema_duration, center_time + view_margin + window_size / ema_sample_rate)
        
        for ax in piste_axes:
            ax.set_xlim(xmin, xmax)
        
        # Mise à jour des lignes verticales et fenêtres
        for k, ax in enumerate(piste_axes):
            if current_time_lines[k] is None:
                current_time_lines[k] = ax.axvline(center_time, color='red', lw=2, zorder=10)
            else:
                current_time_lines[k].set_xdata([center_time, center_time])
            
            # Supprimer l'ancien rectangle s'il existe
            if window_rects[k] is not None and window_rects[k] in ax.patches:
                window_rects[k].remove()
            
            # Créer un nouveau rectangle
            window_rects[k] = ax.axvspan(
                window_start / ema_sample_rate,
                window_end / ema_sample_rate,
                alpha=0.25,
                color='orange',
                zorder=5
            )
        
        fig.canvas.draw_idle()
    
    slider.on_changed(update_plot)
    update_plot(0)

    return fig, slider

# ================================================================
# MAIN
# ================================================================

if __name__ == "__main__":
    import sys
    import argparse
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from common.usc import outputs_dir, usc_dir

    _p = argparse.ArgumentParser(description="Vue 3D simplifiée EMA/vidéo IRM (matplotlib interactif).")
    _p.add_argument("--usc-timit-root", default=None)
    _p.add_argument("--speaker", default="F1")
    _p.add_argument("--outputs-dir", default=None)
    _p.add_argument("--fname", default="006_010", help="Suffixe des fichiers (ex. 006_010)")
    _a, _ = _p.parse_known_args()

    fname = _a.fname
    window_size_calc = 25  # Taille de fenêtre utilisée pour le calcul
    _VID = outputs_dir(_a.outputs_dir) / "video" / f"{_a.speaker}ctw"

    # Chemins des fichiers EMA
    # EMA_FILE1 = _VID / f"SPARC/usctimit_mri_f1_{fname}.npy"
    # EMA_FILE2 = _VID / f"SPARCdtw/usctimit_mri_f1_{fname}_ctw_aligned.npy"
    # EMA_FILE3 = _VID / f"EMAok/usctimit_ema_f1_{fname}.npy"

    if 0:  # ema > mri
        label_names = ["SPARC", "SPARCdtw", "EMA"]
        # Chemins des fichiers de transcription et vidéo
        TRANS_FILE = usc_dir("mri_trans", speaker=_a.speaker, cli_root=_a.usc_timit_root) / f"usctimit_mri_f1_{fname}.trans"
        VIDEO_FILE = _VID / "sIRM" / f"usctimit_mri_f1_{fname}_slow.mp4"

        # Chargement des données de corrélation/dimensionnalité
        print("\nChargement des données de corrélation/dimensionnalité...")

        # Répertoires pour les données de corrélation et dimensionnalité
        EMA_COR_DIR = _VID / "EMAcor"
        SPARC_COR_DIR1 = _VID / "SPARCemacor"
        SPARC_COR_DIR2 = _VID / "SPARCdtwcor"

        # Construire les chemins des fichiers de corrélation/dimensionnalité
        suffix = f"_{window_size_calc}"

        # SPARC (.npy format)
        file_path1 = SPARC_COR_DIR1 / f"usctimit_mri_f1_{fname}{suffix}.npy"
        corr1, dim1, success1 = load_correlation_and_dimensionality(file_path1)
        
        # SPARCdtw (.npy format)
        file_path2 = SPARC_COR_DIR2 / f"usctimit_mri_f1_{fname}_ctw_aligned{suffix}.npy"  # Remplacer par SPARCdtw
        corr2, dim2, success2 = load_correlation_and_dimensionality(file_path2)
        
        # EMA (.npy format)
        file_path3 = EMA_COR_DIR / f"usctimit_ema_f1_{fname}{suffix}.npy"
        corr3, dim3, success3 = load_correlation_and_dimensionality(file_path3)
    else:   # mri > ema
        label_names = ["SPARCema", "SPARCdtw2", "EMA"]
        # Chemins des fichiers de transcription et vidéo
        TRANS_FILE = usc_dir("trans", speaker=_a.speaker, cli_root=_a.usc_timit_root) / f"usctimit_ema_f1_{fname}.trans"
        VIDEO_FILE = _VID / "sIRMdtw" / f"usctimit_mri_f1_{fname}_slow.mp4"

        # Chargement des données de corrélation/dimensionnalité
        print("\nChargement des données de corrélation/dimensionnalité...")

        # Répertoires pour les données de corrélation et dimensionnalité
        EMA_COR_DIR = _VID / "EMAcor2"
        SPARC_COR_DIR1 = _VID / "SPARCemacor2"
        SPARC_COR_DIR2 = _VID / "SPARCdtwcor2"

        # Construire les chemins des fichiers de corrélation/dimensionnalité
        suffix = f"_{window_size_calc}"

        # SPARCema (.npy format)
        file_path1 = SPARC_COR_DIR1 / f"usctimit_ema_f1_{fname}{suffix}.npy"
        corr1, dim1, success1 = load_correlation_and_dimensionality(file_path1)
        
        # SPARCdtw2 (.npy format)
        # file_path2 = SPARC_COR_DIR2 / f"usctimit_mri_f1_{fname}_ctw_aligned{suffix}.npy"  # Remplacer par SPARCdtw
        file_path2 = SPARC_COR_DIR2 / f"usctimit_ema_f1_{fname}{suffix}.npy"  # Remplacer par SPARCdtw
        corr2, dim2, success2 = load_correlation_and_dimensionality(file_path2)
        
        # EMA d'origine (.npy format)
        file_path3 = EMA_COR_DIR / f"usctimit_ema_f1_{fname}{suffix}.npy"
        corr3, dim3, success3 = load_correlation_and_dimensionality(file_path3)
     
 
    # Vérifier que toutes les données sont chargées
    if not all([success1, success2, success3]):
        print("❌ Erreur: Impossible de charger toutes les données de corrélation/dimensionnalité")
        exit(1)
    
    print(f"✓ Toutes les données chargées avec succès")
    print(f"  - Corrélations 1: {len(corr1)} points")
    print(f"  - Dimensions 1: {len(dim1)} points")
    print(f"  - Corrélations 2: {len(corr2)} points")
    print(f"  - Dimensions 2: {len(dim2)} points")
    print(f"  - Corrélations 3: {len(corr3)} points")
    print(f"  - Dimensions 3: {len(dim3)} points")
    
    # Chargement des phonèmes
    if TRANS_FILE.exists():
        # Estimer le nombre de frames à partir des données de corrélation
        n_frames = len(corr1)
        phonemes = extract_phonemes(TRANS_FILE, n_frames, SRATE)
        print(f"✓ Phonèmes chargés: {len(phonemes)} labels")
    else:
        phonemes = None
        print("⚠️ Aucun fichier de transcription trouvé")
    
    # Chargement de la vidéo
    vid = imageio.get_reader(VIDEO_FILE, format='ffmpeg')
    
    try:
        n_video_frames = vid.count_frames()
        print(f"✓ Vidéo chargée: {n_video_frames} frames")
    except Exception as e:
        print(f"Erreur lors du comptage des frames vidéo: {e}")
        n_video_frames = sum(1 for _ in vid)
        print(f"✓ Vidéo chargée (fallback): {n_video_frames} frames")
    
    # Création de la visualisation
    print("\nCréation de la visualisation interactive...")
    
    fig, slider = plot_correlation_dimensionality_viewer(
        correlations1=corr1, dimensionality1=dim1,
        correlations2=corr2, dimensionality2=dim2,
        correlations3=corr3, dimensionality3=dim3,
        ema_sample_rate=SRATE,
        window_size=window_size_calc,  # Fenêtre pour l'affichage interactif
        mri_video=vid,
        phoneme_labels=phonemes,
        piste_names=label_names
    )
    
    plt.show()