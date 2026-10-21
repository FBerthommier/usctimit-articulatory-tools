import os
import numpy as np
import scipy.io
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from moviepy.editor import VideoFileClip, AudioFileClip
import matplotlib.patches as patches
from matplotlib.backends.backend_agg import FigureCanvasAgg as FigureCanvas
import json
import csv
import cv2
import librosa
import soundfile as sf
from sklearn.decomposition import PCA
from scipy.signal import butter, filtfilt

DTWIRM = 1  # switch entre méthodes
# === CHEMINS (paramétrables : --usc-timit-root / --outputs-dir / --speaker) ===
import sys
import argparse
from pathlib import Path as _P
sys.path.insert(0, str(_P(__file__).resolve().parents[1]))
from common.usc import outputs_dir, usc_dir

_parser = argparse.ArgumentParser(
    description="Animation EMA + audio (figures par phrase, sortie vidéo).")
_parser.add_argument("--usc-timit-root", default=None)
_parser.add_argument("--speaker", default="F1")
_parser.add_argument("--outputs-dir", default=None)
_args, _ = _parser.parse_known_args()

_OUT = outputs_dir(_args.outputs_dir) / "video"
if DTWIRM:  # dtw sur irm (EMA originaux en .mat)
    mat_dir = usc_dir("mat", speaker=_args.speaker, cli_root=_args.usc_timit_root)
    trans_dir = usc_dir("trans", speaker=_args.speaker, cli_root=_args.usc_timit_root)
    wav_dir = usc_dir("ema_wav", speaker=_args.speaker, cli_root=_args.usc_timit_root)
    out_dir = _OUT / _args.speaker / "EMAfig2"
    # répertoire contenant les .npy d'estimations EMA (produits par batch_estimEMA)
    ESTIM_DIR = _OUT / f"{_args.speaker}ctw" / "ESTIM"
else:  # dtw sur ema (EMA estimés en .npy)
    mat_dir = _OUT / f"{_args.speaker}ctw" / "EMA"  # EMA estimés (npy)
    trans_dir = usc_dir("mri_trans", speaker=_args.speaker, cli_root=_args.usc_timit_root)
    wav_dir = usc_dir("mri_wav", speaker=_args.speaker, cli_root=_args.usc_timit_root)
    out_dir = _OUT / f"{_args.speaker}ctw" / "EMAdtwfig"


# La structure statistique est supposée être la même après dtw
pca_file = str(_P(__file__).resolve().parent / "pca_objects_f1.json")
os.makedirs(out_dir, exist_ok=True)

# === PARAMÈTRES ===
slowdown_factor = 4.0
fps = 25

# === FONCTIONS UTILITAIRES ===

# --- Fonction filtre passe-bas Butterworth zéro-phase ---
def lowpass_filter_zero_phase(x, cutoff=8.0, fs=100.0, order=4):
    """Filtre passe-bas Butterworth zéro-phase sur chaque colonne du signal x."""
    b, a = butter(order, cutoff / (fs / 2), btype="low")
    x_filt = np.zeros_like(x)
    for i in range(x.shape[1]):
        x_filt[:, i] = filtfilt(b, a, x[:, i], padlen=3 * (max(len(b), len(a)) - 1))
    return x_filt

def load_pca_objects(filename):
    with open(filename, 'r') as f:
        pca_dict = json.load(f)
    pca_objects = {}
    for param, data in pca_dict.items():
        pca = PCA(n_components=2)
        pca.mean_ = np.array(data['mean'])
        pca.components_ = np.array(data['components'])
        pca.explained_variance_ = np.array(data['explained_variance'])
        pca_objects[param] = pca
    return pca_objects

def load_usctimit_channels(mat_path):
    mat = scipy.io.loadmat(mat_path)
    ema_key = [k for k in mat.keys() if not k.startswith("__")][0]
    ema_struct = mat[ema_key]
    channel_dict = {}
    for i in range(ema_struct.shape[1]):
        name = ema_struct[0, i]['NAME'][0]
        if name != 'AUDIO':
            srate = float(ema_struct[0, i]['SRATE'][0][0])
            signal = np.array(ema_struct[0, i]['SIGNAL'])[:, :2]
            channel_dict[name] = signal
    return channel_dict, srate


def read_ema_npy(filepath):
    """
    Lecture d'un fichier EMA .npy.
    - Gère format attendu : {'ema_blocks': { 'TT':..., ... }, 'metadata': ...}
    - Ou format simplifié : { 'TT':..., 'TD': ..., ... }
    Retourne : dictionnaire { 'TT': ndarray (N,2), ... }
    """
    data = np.load(filepath, allow_pickle=True)
    # si c'est un array dtype=object encapsulant le dict
    if hasattr(data, "item"):
        try:
            data_item = data.item()
        except Exception:
            data_item = data
    else:
        data_item = data

    # Cas 1 : ancien format avec 'ema_blocks'
    if isinstance(data_item, dict) and 'ema_blocks' in data_item:
        ema_blocks = data_item['ema_blocks']
        return ema_blocks

    # Cas 2 : format direct dict {'TT':..., ...}
    if isinstance(data_item, dict) and all(isinstance(v, (np.ndarray, list)) for v in data_item.values()):
        return data_item

    # Si format inattendu : tenter d'interpréter comme ndarray 2D concaténée (T, D)
    arr = np.array(data_item)
    if arr.ndim == 2:
        # supposer colonnes concaténées (Nx12), construire dict TT,TD,...
        noms = ['TT','TD','TB','JAW','UL','LL']
        out = {}
        if arr.shape[1] % 2 == 0 and arr.shape[1] // 2 >= len(noms):
            # prendre les 6 premiers paires de colonnes
            for i, n in enumerate(noms):
                out[n] = arr[:, 2*i:2*i+2]
            return out
    raise ValueError(f"Format .npy inattendu pour {filepath}")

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

def make_transformed_signals(channel_dict, pca_objects):
    noms = ['TT','TD','TB','JAW','UL','LL']
    pts = []
    datas = []
    for n in noms:
        # si la clé absente, on lève une erreur plus explicite
        if n not in channel_dict:
            raise KeyError(f"Capteur attendu '{n}' absent dans channel_dict")
        signal = np.asarray(channel_dict[n])
        datas.append(signal)
        pt_ellipse = np.array([transform_with_pca(pca_objects[n], point, 2) for point in signal])
        pts.append(pt_ellipse)
    return np.array(pts), np.array(datas)

def make_transformed_signals_npy(channel_dict, pca_objects):
    """
    Transforme les signaux EMA (format .npy) en points projetés sur les ellipses PCA + données brutes.
    Identique à make_transformed_signals mais tolère la forme déjà en npy.
    """
    noms = ['TT', 'TD', 'TB', 'JAW', 'UL', 'LL']
    pts = []
    datas = []

    for n in noms:
        if n not in channel_dict:
            print(f"⚠️ Capteur {n} absent dans channel_dict")
            continue

        signal = channel_dict[n]   # déjà un np.array (N,2)
        datas.append(signal)

        # Projection PCA point par point
        pt_ellipse = np.array([
            transform_with_pca(pca_objects[n], point, 2)
            for point in signal
        ])
        pts.append(pt_ellipse)

    return np.array(pts), np.array(datas)

def transform_with_pca(pca_obj, point, k=2):
    point = np.asarray(point)
    centered = point - pca_obj.mean_
    proj = pca_obj.components_ @ centered
    phase = np.arctan2(proj[1], proj[0])
    u = np.array([np.cos(phase), np.sin(phase)])
    scaled_u = u * np.sqrt(pca_obj.explained_variance_) * k
    return pca_obj.components_.T @ scaled_u + pca_obj.mean_

def plot_all_articulators_with_pca(ax, channel_dict, pca_objects, colors):
    noms = ['TT','TD','TB','JAW','UL','LL']
    for i, param in enumerate(noms):
        data = np.asarray(channel_dict[param])
        ax.plot(data[:,0], data[:,1], lw=0.5, color=colors(i), label=param)
        # Ellipse PCA
        if param in pca_objects:
            pca = pca_objects[param]
            angle = np.degrees(np.arctan2(pca.components_[0,1], pca.components_[0,0]))
            width = 4*np.sqrt(pca.explained_variance_[0])
            height = 4*np.sqrt(pca.explained_variance_[1])
            ellipse = patches.Ellipse(pca.mean_, width, height, angle=angle,
                                      edgecolor='r', linestyle='--', fill=False, alpha=0.8)
            ax.add_patch(ellipse)
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.axis('equal')
    ax.legend(loc='best')
    
def colors(index):
    cmap = plt.get_cmap('tab10')
    return cmap(index)

def render_video_opencv(fig, update_func, output_path, n_frames, fps=25):
    fourcc = cv2.VideoWriter_fourcc(*'XVID')
    video = None
    for frame in range(n_frames):
        update_func(frame)
        canvas = FigureCanvas(fig)
        canvas.draw()
        img = np.frombuffer(canvas.buffer_rgba(), dtype='uint8').reshape(
            fig.canvas.get_width_height()[::-1]+(4,))[:,:,:3]
        if video is None:
            h,w,_ = img.shape
            video = cv2.VideoWriter(output_path, fourcc, fps, (w,h))
        video.write(cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    if video:
        video.release()
        print(f"✅ AVI généré : {output_path}")

def slow_down_audio_librosa(input_wav, output_wav, factor=4.0):
    y,sr = librosa.load(input_wav, sr=None)
    D = librosa.stft(y)
    D_slow = librosa.phase_vocoder(D, rate=1/factor, hop_length=512)
    y_slow = librosa.istft(D_slow, hop_length=512)
    sf.write(output_wav, y_slow, sr)
    print(f"✅ Audio ralenti sauvegardé : {output_wav}")
    
def extract_audio_from_mat(mat_path, wav_path):
    mat = scipy.io.loadmat(mat_path)
    ema_key = [k for k in mat.keys() if not k.startswith("__")][0]
    ema_struct = mat[ema_key]
    for i in range(ema_struct.shape[1]):
        name_chan = ema_struct[0,i]['NAME'][0]
        if name_chan.upper()=='AUDIO':
            signal = ema_struct[0,i]['SIGNAL'].squeeze()
            srate = int(ema_struct[0,i]['SRATE'][0][0])
            signal = signal/np.max(np.abs(signal))
            sf.write(wav_path, signal, srate)
            return srate
    raise ValueError("Canal AUDIO non trouvé")

def add_slow_audio_and_convert(avi_path, mat_path, mp4_path, factor=4.0):
    temp_wav = "temp_audio.wav"
    slowed_wav = "temp_audio_slow.wav"
    extract_audio_from_mat(mat_path, temp_wav)
    slow_down_audio_librosa(temp_wav, slowed_wav, factor)
    video = VideoFileClip(avi_path)
    audio = AudioFileClip(slowed_wav)
    final = video.set_audio(audio)
    final.write_videofile(mp4_path, codec="libx264", audio_codec="aac")
    os.remove(temp_wav)
    os.remove(slowed_wav)

def add_slow_audio_and_convert_npy(avi_path, wav_name, mp4_path, factor=4.0):
    slowed_wav = "temp_audio_slow.wav"
    slow_down_audio_librosa(wav_name, slowed_wav, factor)
    video = VideoFileClip(avi_path)
    audio = AudioFileClip(slowed_wav)
    final = video.set_audio(audio)
    final.write_videofile(mp4_path, codec="libx264", audio_codec="aac")
    os.remove(slowed_wav)

# === SCRIPT BATCH ===

if DTWIRM:
    mat_files = sorted([f for f in os.listdir(mat_dir) if f.lower().endswith(".mat")])
else: # attention les mat_files sont maintenant des npy pour ne pas tout réécrire
    mat_files = sorted([f for f in os.listdir(mat_dir) if f.lower().endswith(".npy")])

wav_files = sorted([f for f in os.listdir(wav_dir) if f.lower().endswith(".wav")])
trans_files = sorted([f for f in os.listdir(trans_dir) if f.lower().endswith(".trans")])

pairs = zip(mat_files, trans_files, wav_files)

pca_objects = load_pca_objects(pca_file)

for mat_name, trans_name, wav_name in pairs:
    mat_path = os.path.join(mat_dir, mat_name)
    trans_path = os.path.join(trans_dir, trans_name)
    wav_path = os.path.join(wav_dir, wav_name)
    
    print(f"\n▶ Traitement : {mat_name} + {trans_name} + {wav_name}")
    
    # Charger données EMA (origine .mat ou npy selon DTWIRM)
    if DTWIRM:
        # EMA originaux à partir du .mat
        channel_dict, srate = load_usctimit_channels(mat_path)
        # Transformer avec PCA
        pts, datas = make_transformed_signals(channel_dict, pca_objects)
        phoneme_labels = extract_phoneme_labels_per_frame(trans_path, pts.shape[1], srate)   
    else:
        # EMA estimés (déjà en .npy)
        channel_dict = read_ema_npy(mat_path)   # renvoie un dict avec TT, TD, TB, etc.
        pts, datas = make_transformed_signals_npy(channel_dict, pca_objects)
        phoneme_labels = extract_phoneme_labels_per_frame(trans_path, pts.shape[1], 100)   

    # --- Charger estimations SPARC (séparé) et projet PCA pour superposition ---
    # on cherche un fichier .npy d'estimations correspondant au même stem que mat_name
    base_stem = os.path.splitext(mat_name)[0]
    estim_path = os.path.join(ESTIM_DIR, base_stem + ".npy")
    pts_estim, datas_estim = None, None
    if os.path.exists(estim_path):
        try:
            estim_dict = read_ema_npy(estim_path)  # renvoie dict {'TT':(N,2), ...}

            # --- Filtrage passe-bas 8 Hz zéro phase ---
            for key in estim_dict:
                data = estim_dict[key]
                if data is not None and data.ndim == 2 and data.shape[0] > 10:
                    estim_dict[key] = lowpass_filter_zero_phase(data, cutoff=4.0, fs=100.0, order=4)

            # --- Transformation PCA ou autre traitement ensuite ---
            pts_estim, datas_estim = make_transformed_signals_npy(estim_dict, pca_objects)

            # si la longueur diffère, on aligne (troncature au minimum)
            if pts_estim.shape[1] != pts.shape[1]:
                Nmin = min(pts_estim.shape[1], pts.shape[1])
                pts_estim = pts_estim[:, :Nmin, :]
                datas_estim = datas_estim[:, :Nmin, :]
                pts = pts[:, :Nmin, :]
                datas = datas[:, :Nmin, :]
                phoneme_labels = phoneme_labels[:Nmin]
        except Exception as e:
            print(f"⚠️ Problème lecture estimations {estim_path} : {e}")
            pts_estim, datas_estim = None, None

    # Créer figure (mêmes affichages que version d'origine)
    fig, ax = plt.subplots(figsize=(8,6))
    plot_all_articulators_with_pca(ax, channel_dict, pca_objects, colors)
    
    n_channels = 6    
    # --- Initialisation des couches graphiques ---
    lines, lines2, lines_estim, lines_estim_data, text_annotations, distance_lines = [], [], [], [], [], []

    for i in range(n_channels):
        # Points EMA PCA (réel)
        (line,) = ax.plot([], [], 'ro', markersize=10, label=f'EMA {i}' if i == 0 else "")
        lines.append(line)

        # Points EMA transformés
        (line2,) = ax.plot([], [], 'bo', markersize=5, label=f'TRANS {i}' if i == 0 else "")
        lines2.append(line2)

        # Points estimés PCA (si disponibles)
        (line_est,) = ax.plot([], [], 'o', color='orange', markersize=10, label=f'ESTIM {i}' if i == 0 else "")
        lines_estim.append(line_est)

        # Données estimées reconstruites (datas_estim)
        (line_est_data,) = ax.plot([], [], 'o', color='purple', markersize=5, label=f'ESTIM_DATA {i}' if i == 0 else "")
        lines_estim_data.append(line_est_data)

        # --- Ligne reliant les 2 points non projetés (distance visuelle) ---
        (dist_line,) = ax.plot([], [], '-', color='gray', linewidth=4, alpha=0.6)
        distance_lines.append(dist_line)
    
        # Annotation texte
        text = ax.text(0, 0, "", fontsize=20, color='black')
        text_annotations.append(text)

    # for i in range(n_channels):
        # line, = ax.plot([], [], 'ro', markersize=10)   # origine (proj PCA)
        # line2, = ax.plot([], [], 'bo', markersize=5)   # données brutes
        # text = ax.text(0,0,'',fontsize=20,color='black',ha='center',va='bottom')
        # lines.append(line)
        # lines2.append(line2)
        # text_annotations.append(text)
        # # point estimations (si présentes) en vert pour bien distinguer
        # line_est, = ax.plot([], [], 'go', markersize=6)
        # lines_estim.append(line_est)
    
    N = pts.shape[1]
      
    def update(frame):
        for i in range(n_channels):
            x_e, y_e = pts[i][frame % N]
            x_d, y_d = datas[i][frame % N]
            lines[i].set_data([x_e], [y_e])
            lines2[i].set_data([x_d], [y_d])

            # --- Estimations si disponibles ---
            if pts_estim is not None:
                x_est, y_est = pts_estim[i][frame % N]
                lines_estim[i].set_data([x_est], [y_est])

            if datas_estim is not None:
                x_dest, y_dest = datas_estim[i][frame % N]
                lines_estim_data[i].set_data([x_dest], [y_dest])

                # --- Tracer une ligne épaisse entre les deux points non projetés ---
                # On dessine une ligne reliant datas (bleu) et datas_estim (violet)
                if i >= len(distance_lines):
                    (dist_line,) = ax.plot(
                        [x_d, x_dest], [y_d, y_dest],
                        color='black', linewidth=4, alpha=0.6,
                        label='Distance' if i == 0 else ""
                    )
                    distance_lines.append(dist_line)
                else:
                    distance_lines[i].set_data([x_d, x_dest], [y_d, y_dest])

            # --- Texte du phonème ---
            phon = phoneme_labels[frame % N]
            text_annotations[i].set_position((x_e, y_e + 0.5))
            text_annotations[i].set_text(phon)

        return lines + lines2 + lines_estim + text_annotations + lines_estim_data + distance_lines
 
    avi_out = os.path.join(out_dir, os.path.splitext(mat_name)[0]+".avi")
    mp4_out = os.path.join(out_dir, os.path.splitext(mat_name)[0]+"_slow.mp4")
    
    render_video_opencv(fig, update, avi_out, N, fps=fps)
    if DTWIRM:
        add_slow_audio_and_convert(avi_out, mat_path, mp4_out, factor=slowdown_factor)
    else:
        add_slow_audio_and_convert_npy(avi_out, wav_path, mp4_out, factor=slowdown_factor)
        
    plt.close(fig)
    
    # break
print("\n🎬 Traitement batch terminé !")
