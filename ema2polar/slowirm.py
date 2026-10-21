
import cv2
import numpy as np
import os
import librosa
import tempfile
import soundfile as sf
from moviepy.editor import VideoFileClip, AudioFileClip

def interpolate_frames_linear(frames, factor=4):
    """Ralentit une séquence de frames en interpolant entre les frames originales."""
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
    """Lit toutes les frames d'une vidéo avec OpenCV."""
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
    """Écrit une séquence de frames dans une vidéo avec OpenCV."""
    height, width = frames[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*'XVID')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    for f in frames:
        out.write(f)
    out.release()

def extract_audio_as_array(video_path, sr_target=16000):
    """Extrait l'audio d'une vidéo et retourne le signal audio."""
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        temp_wav = tmp.name
    
    # Extraction de l'audio avec moviepy
    audio_clip = AudioFileClip(video_path)
    audio_clip.write_audiofile(temp_wav, fps=sr_target, verbose=False)
    audio_clip.close()
    
    # Lecture avec librosa
    y, sr = librosa.load(temp_wav, sr=sr_target, mono=True)
    os.unlink(temp_wav)  # Supprime le fichier temporaire
    return y, sr

# === Paramètres principaux (CLI) ===
import sys
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.usc import usc_dir

_p = argparse.ArgumentParser(
    description="Ralentissement (interpolation) d'une vidéo IRM et de son audio (facteur configurable).")
_p.add_argument("--usc-timit-root", default=None)
_p.add_argument("--speaker", default="F1")
_p.add_argument("--name", default="f1_226_230", help="Suffixe des fichiers (ex. f1_226_230)")
_p.add_argument("--output-avi", default="interpolated_slowmotion.avi")
_p.add_argument("--slowdown", type=float, default=4)
_a, _ = _p.parse_known_args()

name = _a.name
# Chemin vers l'audio de référence
ref_audio_path = usc_dir("ema_wav", speaker=_a.speaker, cli_root=_a.usc_timit_root) / f"usctimit_ema_{name}.wav"
input_avi = usc_dir("mri_avi_audio", speaker=_a.speaker, cli_root=_a.usc_timit_root) / f"usctimit_mri_{name}_withaudio.avi"
output_avi = _a.output_avi
original_fps = 23.18
slowdown_factor = _a.slowdown
new_fps = original_fps  # Conserve le FPS d'origine (vidéo plus longue)

# 1. Lire les frames originales
frames = read_all_frames(input_avi)
print(f"✅ {len(frames)} frames lues")

# 2. Interpoler pour ralentir la vidéo
slow_frames = interpolate_frames_linear(frames, factor=slowdown_factor)
print(f"✅ {len(slow_frames)} frames après interpolation")

# 3. Sauvegarder la vidéo sans audio
write_video(slow_frames, output_avi, fps=new_fps)
print(f"✅ Vidéo interpolée sauvegardée: {output_avi}")

# 4. Traitement audio (exemple d'utilisation)
try:
    # Extraction de l'audio de la vidéo d'origine
    audio, sr = extract_audio_as_array(input_avi)
    print(f"✅ Audio extrait - Durée: {len(audio)/sr:.2f}s - Sample rate: {sr}Hz")
    
    # Exemple: Ralentir l'audio avec time stretching
    audio_slow = librosa.effects.time_stretch(audio, rate=1/slowdown_factor)
    
    # Sauvegarde de l'audio ralenti (optionnel)
    sf.write("audio_ralenti.wav", audio_slow, sr)
    print("✅ Audio ralenti sauvegardé: audio_ralenti.wav")
    
except Exception as e:
    print(f"❌ Erreur traitement audio: {str(e)}")

# Après avoir créé la vidéo interpolée et l'audio ralenti

# Charger la vidéo sans audio
video = VideoFileClip(output_avi)

# Charger l'audio ralenti
audio = AudioFileClip("audio_ralenti.wav")

# Combiner les deux
final_clip = video.set_audio(audio)
final_clip.write_videofile("final_with_audio.mp4", codec='libx264')

################### Traitement de l'audio de référence 
if not os.path.exists(ref_audio_path):
    print(f"❌ Fichier audio de référence introuvable: {ref_audio_path}")
    exit(1)

# Chargement et ralentissement de l'audio
y, sr = librosa.load(ref_audio_path, sr=None, mono=True)
print(f"✅ Audio de référence chargé - Durée: {len(y)/sr:.2f}s - Sample rate: {sr}Hz")

# Ralentissement avec préservation de la hauteur
y_slow = librosa.effects.time_stretch(y, rate=1/slowdown_factor)
slow_audio_path = f"slow_audio.wav"
sf.write(slow_audio_path, y_slow, sr)
print(f"✅ Audio ralenti sauvegardé: {slow_audio_path}")