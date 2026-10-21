import moviepy.editor as mp
import numpy as np
import librosa
import tempfile
import os
import soundfile as sf
import scipy.signal as signal
import matplotlib.pyplot as plt
import cv2
from moviepy.editor import VideoFileClip, concatenate_videoclips, ColorClip
from moviepy.video.fx.all import resize, mirror_x
from moviepy.audio.fx.all import audio_normalize
import moviepy.editor as mp
from scipy.signal import resample
import librosa
from moviepy.editor import AudioFileClip
from moviepy.editor import AudioClip, concatenate_audioclips

# from utils import (
    # extract_audio_as_array,
    # estimate_offset_mmcc,
    # align_signals,
    # read_all_frames,
    # interpolate_frames_linear,
    # write_video,
    # shift_video_to_avi
# )

def extract_audio_as_array(video_or_wav_path, sr_target=16000):
    if video_or_wav_path.lower().endswith(".wav"):
        y, sr = librosa.load(video_or_wav_path, sr=sr_target, mono=True)
        return y, sr
    else:
        # Crée un fichier temporaire sans suppression automatique
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            temp_path = tmp.name  # Sauvegarde du chemin

        # Écrit l'audio dans le fichier temporaire
        audio = mp.VideoFileClip(video_or_wav_path).audio
        audio.write_audiofile(temp_path, fps=sr_target, verbose=False, logger=None)

        # Charge le fichier puis le supprime
        y, sr = librosa.load(temp_path, sr=sr_target, mono=True)
        try:
            os.unlink(temp_path)
        except PermissionError:
            print(f"⚠️ Impossible de supprimer {temp_path}, fichier verrouillé.")
        return y, sr

def normalize_signal(y, win_size=1024):
    # Centrage local (fenêtre glissante)
    y_mean = signal.convolve(y, np.ones(win_size)/win_size, mode='same')
    y_centered = y - y_mean
    y_std = np.sqrt(signal.convolve(y_centered**2, np.ones(win_size)/win_size, mode='same')) + 1e-8
    return y_centered / y_std

def bandpass_filter(y, sr, low=200, high=2000):
    # Filtrage passe-bande typique pour la parole
    sos = signal.butter(4, [low, high], btype='bandpass', fs=sr, output='sos')
    return signal.sosfilt(sos, y)

def estimate_offset_mmcc_not_limited(y1, y2, sr, win_size=1024):
    # Étape 1 : filtrage (optionnel mais recommandé)
    y1 = bandpass_filter(y1, sr)
    y2 = bandpass_filter(y2, sr)

    # Étape 2 : normalisation locale
    y1 = normalize_signal(y1, win_size=win_size)
    y2 = normalize_signal(y2, win_size=win_size)

    # Étape 3 : corrélation croisée
    corr = signal.correlate(y1, y2, mode='valid')
    lags = signal.correlation_lags(len(y1), len(y2), mode='valid')

    # Étape 4 : trouver le lag maximal
    lag = lags[np.argmax(corr)]
    offset = lag / sr
    return offset
    
def estimate_offset_mmcc(y1, y2, sr, win_size=1024, max_offset_sec=1.5):
    # Étape 1 : filtrage
    y1 = bandpass_filter(y1, sr)
    y2 = bandpass_filter(y2, sr)

    # Étape 2 : normalisation locale
    y1 = normalize_signal(y1, win_size=win_size)
    y2 = normalize_signal(y2, win_size=win_size)

    # Étape 3 : corrélation croisée
    corr = signal.correlate(y1, y2, mode='valid')
    lags = signal.correlation_lags(len(y1), len(y2), mode='valid')

    # Étape 4 : restreindre les lags autour de 0 (±max_offset_sec)
    max_lag = int(max_offset_sec * sr)
    mask = (lags >= -max_lag) & (lags <= max_lag)

    lags_limited = lags[mask]
    corr_limited = corr[mask]

    # Étape 5 : lag optimal
    lag = lags_limited[np.argmax(corr_limited)]
    offset = lag / sr
    return offset

def estimate_offset_mmcc_visual(y1, y2, sr, win_size=1024, max_lag_sec=5):
    # Filtrage bande de parole
    y1_filt = bandpass_filter(y1, sr)
    y2_filt = bandpass_filter(y2, sr)

    # Normalisation locale
    y1_norm = normalize_signal(y1_filt, win_size)
    y2_norm = normalize_signal(y2_filt, win_size)

    # Corrélation croisée limitée
    max_lag = int(max_lag_sec * sr)
    corr = signal.correlate(y1_norm, y2_norm, mode='valid')
    lags = signal.correlation_lags(len(y1_norm), len(y2_norm), mode='valid')

    # Restriction aux lags ±max_lag
    valid_idx = np.abs(lags) <= max_lag
    corr = corr[valid_idx]
    lags = lags[valid_idx]

    # Calcul du décalage
    lag_samples = lags[np.argmax(corr)]
    offset_sec = lag_samples / sr

    # Affichage
    fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=False)

    times = np.arange(len(y1)) / sr
    axes[0].plot(times, y1_norm, label='Signal 1 (normalisé)')
    axes[0].plot(times, y2_norm[:len(y1)], label='Signal 2 (normalisé)', alpha=0.7)
    axes[0].set_title("Signaux normalisés")
    axes[0].legend()

    lag_times = lags / sr
    axes[1].plot(lag_times, corr)
    axes[1].axvline(offset_sec, color='red', linestyle='--', label=f'Décalage estimé: {offset_sec:.3f} s')
    axes[1].set_title("Corrélation croisée (MMCC)")
    axes[1].set_xlabel("Décalage (s)")
    axes[1].legend()

    # Zoom sur la région autour du pic
    idx_peak = np.argmax(corr)
    zoom_range = 100
    axes[2].plot(lag_times[idx_peak-zoom_range:idx_peak+zoom_range],
                 corr[idx_peak-zoom_range:idx_peak+zoom_range])
    axes[2].axvline(offset_sec, color='red', linestyle='--')
    axes[2].set_title("Zoom autour du pic de corrélation")
    axes[2].set_xlabel("Décalage (s)")

    plt.tight_layout()
    plt.show()

    return offset_sec

# Offset à partir de l'enveloppe
def compute_envelope_energy(y, sr, frame_length=2048, hop_length=256):
    # Calcul de l'enveloppe d'énergie
    energy = librosa.feature.rms(y=y, frame_length=frame_length, hop_length=hop_length)[0]
    times = librosa.frames_to_time(np.arange(len(energy)), sr=sr, hop_length=hop_length)
    return energy, times

def estimate_offset_from_envelopes(y1, y2, sr):
    env1, t1 = compute_envelope_energy(y1, sr)
    env2, t2 = compute_envelope_energy(y2, sr)

    # Centrer et réduire pour corrélation robuste
    env1 = (env1 - np.mean(env1)) / (np.std(env1) + 1e-8)
    env2 = (env2 - np.mean(env2)) / (np.std(env2) + 1e-8)

    corr = signal.correlate(env1, env2, mode='full')
    lags = signal.correlation_lags(len(env1), len(env2), mode='full')
    lag = lags[np.argmax(corr)]

    offset_sec = lag * (t1[1] - t1[0])  # Durée d'un pas temporel
    return offset_sec

# Filtrage 100-3000
def preprocess_audio_for_alignment(y, sr):
    # Bande vocale typique : 100 Hz – 3000 Hz
    sos = signal.butter(4, [100, 3000], btype='band', fs=sr, output='sos')
    y_filtered = signal.sosfilt(sos, y)
    y_normalized = (y_filtered - np.mean(y_filtered)) / (np.std(y_filtered) + 1e-8)
    return y_normalized

def estimate_audio_offset(y1, y2, sr):
    y1_filt = preprocess_audio_for_alignment(y1, sr)
    y2_filt = preprocess_audio_for_alignment(y2, sr)

    corr = signal.correlate(y1_filt, y2_filt, mode='full')
    lags = signal.correlation_lags(len(y1_filt), len(y2_filt), mode='full')
    lag = lags[np.argmax(corr)]
    offset_sec = lag / sr
    return offset_sec

# Estimation directe
# def estimate_audio_offset(y1, y2, sr):
    # corr = np.correlate(y1, y2, mode='full')
    # lag = np.argmax(corr) - len(y2) + 1
    # return lag / sr  # en secondes
    
def align_signals(y1, y2, sr, offset_sec):
    """
    Aligne y2 sur y1 (référence), en tenant compte du décalage estimé.
    - y1 n’est jamais modifié à gauche (c’est la référence)
    - y2 est décalé par padding à gauche (si en retard) ou troncature (si en avance)
    - Padding à droite si nécessaire pour égaliser les durées
    """

    offset_samples = int(round(offset_sec * sr))

    if offset_samples > 0:
        # y2 est en retard → on insère des zéros en début de y2
        y2_aligned = np.pad(y2, (offset_samples, 0))
    elif offset_samples < 0:
        # y2 est en avance → on coupe le début de y2
        y2_aligned = y2[-offset_samples:] if -offset_samples < len(y2) else np.array([])
    else:
        # Pas de décalage
        y2_aligned = y2

    # Padding à droite de y1 ou y2 pour égaliser les longueurs
    len_diff = len(y1) - len(y2_aligned)
    if len_diff > 0:
        # y2 est trop court
        y2_aligned = np.pad(y2_aligned, (0, len_diff))
    elif len_diff < 0:
        # y2 est trop long
        y2_aligned = y2_aligned[:len(y1)]

    y1_aligned = y1  # On garde y1 tel quel

    return y1_aligned, y2_aligned

#########################################
# inspiré de animelaudio3.py
#########################################

def slow_down_array_librosa(y, sr, factor=4.0):
    """Ralentit un signal audio numpy avec phase vocoder"""
    D = librosa.stft(y)
    D_slow = librosa.phase_vocoder(D, rate=1/factor, hop_length=512)
    y_slow = librosa.istft(D_slow, hop_length=512)
    return y_slow
 
# === Création de la stéréo ===

def extract_audio_from_video(video_path, output_wav):
    audio = AudioFileClip(video_path)
    audio.write_audiofile(output_wav)
    print(f"✅ Audio extrait : {output_wav}")

def create_stereo_audio(y_ref_slow, y_irm_slow, sr, output_wav):

    # Alignement des longueurs (tronquer ou zero-pad IRM)
    min_len = min(len(y_ref_slow), len(y_irm_slow))
    y_ref_slow = y_ref_slow[:min_len]
    y_irm_slow = y_irm_slow[:min_len]

    stereo = np.stack([y_ref_slow, y_irm_slow], axis=1)
    sf.write(output_wav, stereo, sr)
    print(f"✅ Audio stéréo EMA/IRM sauvegardé : {output_wav}")

#########################################
# A partir de slowirm2.py
#########################################

def interpolate_frames_linear(frames, factor=4):
    """
    Ralentir une séquence de frames en interpolant entre les frames originales.
    """
    interpolated = []
    for i in range(len(frames) - 1):
        frame1 = frames[i].astype(np.float32)
        frame2 = frames[i + 1].astype(np.float32)
        interpolated.append(frames[i])  # frame originale

        for j in range(1, factor):
            alpha = j / factor
            interp_frame = cv2.addWeighted(frame1, 1 - alpha, frame2, alpha, 0)
            interpolated.append(interp_frame.astype(np.uint8))

    interpolated.append(frames[-1])  # dernière frame
    return interpolated

def read_all_frames(video_path):
    cap = cv2.VideoCapture(video_path)
    frames = []
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)
    cap.release()
    return frames

def write_video(frames, output_path, fps):
    height, width = frames[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*'XVID')  # ou 'MJPG' pour compatibilité large
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    for f in frames:
        out.write(f)
    out.release()

###############################################################
# Sortie mp4
###############################################################

def shift_video(video_path, offset_seconds, output_path, slow_factor=4.0, fps=None):
    """
    Décale temporellement une vidéo selon un offset audio multiplié par le facteur de ralentissement.
    """
    # Charger la vidéo
    clip = VideoFileClip(video_path)
    video_duration = clip.duration

    # Décalage à appliquer
    shift_time = slow_factor * offset_seconds  # Ex: 4 × 2 = 8 s

    if fps is None:
        fps = clip.fps

    if shift_time > 0:
        # Décalage vers l'avant : supprimer les premières secondes
        if shift_time >= video_duration:
            raise ValueError("Décalage trop grand, la vidéo serait entièrement supprimée.")
        clip_shifted = clip.subclip(shift_time)
    elif shift_time < 0:
        # Décalage vers l'arrière : ajouter padding noir
        padding_duration = abs(shift_time)
        w, h = clip.size
        black = ColorClip(size=(w, h), color=(0, 0, 0), duration=padding_duration)
        black = black.set_fps(fps)
        clip_shifted = concatenate_videoclips([black, clip])
    else:
        # Aucun décalage
        clip_shifted = clip

    # Sauvegarder la vidéo réalignée
    clip_shifted.write_videofile(output_path, codec="libx264", fps=fps)
    print(f"✅ Vidéo réalignée sauvegardée : {output_path}")

def shift_video_to_avi(video_path, offset_seconds, output_path_avi, slow_factor=4.0, fps=None):
    """
    Décale temporellement une vidéo selon un offset audio multiplié par le facteur de ralentissement.
    Sortie au format .avi.
    """
    clip = VideoFileClip(video_path)
    video_duration = clip.duration

    shift_time = slow_factor * offset_seconds

    if fps is None:
        fps = clip.fps

    if shift_time > 0:
        if shift_time >= video_duration:
            raise ValueError("Décalage trop grand, la vidéo serait entièrement supprimée.")
        clip_shifted = clip.subclip(shift_time)
    elif shift_time < 0:
        padding_duration = abs(shift_time)
        w, h = clip.size
        black = ColorClip(size=(w, h), color=(0, 0, 0), duration=padding_duration).set_fps(fps)
        clip_shifted = concatenate_videoclips([black, clip])
    else:
        clip_shifted = clip

    # ✳️ Export en .avi avec codec compatible
    clip_shifted.write_videofile(
        output_path_avi,
        codec='png',         # ou 'libx264rgb', mais 'png' est plus sûr pour AVI
        fps=fps,
        audio=False,
        preset='ultrafast'
    )
    print(f"✅ Vidéo réalignée exportée au format AVI : {output_path_avi}")

def mux_video_with_stereo_audio(video_path, stereo_wav, output_path):
    video = VideoFileClip(video_path)
    audio = AudioFileClip(stereo_wav).subclip(0, video.duration)
    video_with_audio = video.set_audio(audio)
    video_with_audio.write_videofile(
        output_path,
        codec="libx264",
        audio_codec="aac",
        fps=video.fps
    )
    print(f"✅ Vidéo finale exportée : {output_path}")


temp_files = [
    "ema_slow.wav",
    "stereo_slow.wav",
    "irm_aligned.avi",
    "interpolated_slowmotion.avi",
    # Ajoute ici tous les fichiers temporaires utilisés
]
# === Configuration (CLI ; voir common/usc.py) ===
import sys
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.usc import usc_dir

_p = argparse.ArgumentParser(
    description="Association vidéo IRM / audio EMA : ralentissement, réalignement, stéréo et montage comparatif.")
_p.add_argument("--usc-timit-root", default=None)
_p.add_argument("--speaker", default="M1")
_p.add_argument("--name", default="m1_226_230", help="Suffixe des fichiers (ex. m1_226_230)")
_p.add_argument("--video-ref", default="audio_video11.mp4", help="Vidéo de référence (avec audio)")
_p.add_argument("--input-avi", default="testvideowarp.avi", help="Vidéo IRM warpée en entrée")
_a, _ = _p.parse_known_args()

# === Extraction des audios ===
name = _a.name
y_ref, _ = extract_audio_as_array(usc_dir("ema_wav", speaker=_a.speaker, cli_root=_a.usc_timit_root) / f"usctimit_ema_{name}.wav")

# === Estimation du décalage ===
offset = 0 #  estimate_offset_mmcc(y_ref, y_irm, sr_ref)
print(f"Décalage estimé : {offset:.3f} secondes")

# Ralentissement de l'IRM (cf. slowirm.py)
# === Main ===
input_avi = _a.input_avi

output_avi = "interpolated_slowmotion.avi"
original_fps = 23.18
slowdown_factor = 4
new_duration_fps = original_fps  # garder le même FPS, durée ×4
output_realigned = "irm_aligned.avi"

# 1. Lire les frames originales
frames = read_all_frames(input_avi)

# 2. Interpoler pour ralentir la vidéo
slow_frames = interpolate_frames_linear(frames, factor=slowdown_factor)

# 3. Sauvegarder la vidéo sans audio
write_video(slow_frames, output_avi, fps=new_duration_fps)

# Realignement de la video IRM et enregistrement
shift_video_to_avi(output_avi, offset_seconds=-offset, output_path_avi=output_realigned, slow_factor=4.0)

#########################################
# A partir de associerIRM2.py
#########################################

# === PARAMÈTRES ===
video_ref_path = _a.video_ref
video_irm_path = output_realigned  # "interpolated_slowmotion.avi"  # ou .mp4
# output_path = "video_comparative_final3.mp4"

# === CHARGEMENT DES VIDÉOS ===
ref_clip = mp.VideoFileClip(video_ref_path)
irm_clip = mp.VideoFileClip(video_irm_path)

# === TRAITEMENT DE LA VIDÉO IRM ===
# 1. Flip horizontal
irm_clip_flipped = mirror_x(irm_clip)

# 2. Mise à l’échelle de l’IRM pour avoir la même hauteur que la vidéo de référence
irm_resized = resize(irm_clip_flipped, height=ref_clip.h)

# === ALIGNER DURÉES DES VIDÉOS ===
min_duration = min(ref_clip.duration, irm_resized.duration)
ref_clip = ref_clip.subclip(0, min_duration)
irm_resized = irm_resized.subclip(0, min_duration)

# === COMBINAISON HORIZONTALE ===
combined_clip = mp.clips_array([[ref_clip, irm_resized]])

# 2. Ralentir y_irm_aligned, générer stéréo
target_sr = 44100  # Pour le mixage avec y_ref_slow
irm_sr = 16000     # Fréquence de l'IRM à l'origine

# === 1. Charger y_ref_slow (extrait du .wav ralenti)
# 1. Extraire l’audio EMA ralenti
extract_audio_from_video(video_ref_path, "ema_slow.wav")
y_ref_slow, _ = librosa.load("ema_slow.wav", sr=None)

# === 2. Ralentir y_irm_aligned
# === Réalignement ===
# y_irm_resampled = librosa.resample(y_irm, orig_sr=irm_sr, target_sr=target_sr)
# y_irm_slow = librosa.effects.time_stretch(y_irm_resampled, rate=1/slowdown_facto#r)
# y_ref_slow, y_irm_aligned = align_signals(y_ref_slow, y_irm_slow, target_sr, 4*offset)

# === 5. Créer stéréo et sauvegarder
stereo = np.stack([y_ref_slow, y_ref_slow], axis=-1) # np.stack([y_ref_slow, y_irm_aligned], axis=-1)
sf.write("stereo_slow.wav", stereo, samplerate=target_sr)

# # === AJOUT AUDIO STÉRÉO FINAL ===

# # Charger l'audio
stereo_audio = AudioFileClip("stereo_slow.wav")

# # Calcul du padding nécessaire
# silence_duration = min_duration - stereo_audio.duration

# # Créer un clip silencieux stéréo de cette durée
# silence = AudioClip(lambda t: np.array([0.0, 0.0]), duration=silence_duration, fps=stereo_audio.fps)

# # Fusionner avec l'audio
# stereo_audio_padded = concatenate_audioclips([stereo_audio, silence])

# # # Tronquer ou étendre l'audio à la durée de la vidéo
# # if stereo_audio.duration < min_duration:
    # # # Padding avec du silence
    # # silence = mp.AudioClip(lambda t: np.zeros((len(t), 2)), duration=(min_duration - stereo_audio.duration), fps=stereo_audio.fps)
    # # stereo_audio = mp.concatenate_audioclips([stereo_audio, silence])
# # else:
    # # stereo_audio = stereo_audio.subclip(0, min_duration)

# Associer à la vidéo
combined_clip = combined_clip.set_audio(stereo_audio)

# === EXPORT FICHIER FINAL ===
combined_clip.write_videofile(
    "video_comparative_final_stereo4.mp4",
    codec="libx264",
    audio_codec="aac",
    fps=ref_clip.fps
)

ref_clip.close()
irm_clip.close()
irm_clip_flipped.close()
irm_resized.close()
combined_clip.close()
stereo_audio.close()

for file in temp_files:
    if os.path.exists(file):
        os.remove(file)
        print(f"Fichier temporaire supprimé : {file}")
    else:
        print(f"Fichier non trouvé (déjà supprimé ?) : {file}")

