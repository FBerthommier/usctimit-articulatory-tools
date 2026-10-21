import cv2
import numpy as np
import os
import librosa
from moviepy.editor import VideoFileClip, AudioFileClip, ImageSequenceClip
from moviepy.audio.AudioClip import AudioArrayClip
import tempfile

def combine_videos_side_by_side(video1_path, video2_path):
    """
    Combine deux vidéos côte à côte dans une nouvelle vidéo.
    """
    # Ouvrir les deux vidéos
    cap1 = cv2.VideoCapture(video1_path)
    cap2 = cv2.VideoCapture(video2_path)
    
    # Vérifier que les vidéos sont ouvertes
    if not cap1.isOpened() or not cap2.isOpened():
        print("❌ Erreur: Impossible d'ouvrir un des fichiers vidéo")
        return
    
    # Obtenir les propriétés des vidéos
    fps = cap1.get(cv2.CAP_PROP_FPS)
    width1 = int(cap1.get(cv2.CAP_PROP_FRAME_WIDTH))
    height1 = int(cap1.get(cv2.CAP_PROP_FRAME_HEIGHT))
    width2 = int(cap2.get(cv2.CAP_PROP_FRAME_WIDTH))
    height2 = int(cap2.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    # Déterminer la hauteur commune (la plus grande des deux)
    common_height = max(height1, height2)
    
    # Calculer les nouvelles dimensions pour conserver les proportions
    new_width1 = int(width1 * common_height / height1)
    new_width2 = int(width2 * common_height / height2)
    
    # Créer le writer vidéo
    total_width = new_width1 + new_width2
    
    frames_combined = []
    frame_count = 0
    while True:
        # Lire les frames des deux vidéos
        ret1, frame1 = cap1.read()
        ret2, frame2 = cap2.read()
        
        # Vérifier si une des vidéos est terminée
        if not ret1 or not ret2:
            break
        
        # Redimensionner les frames à la hauteur commune en conservant les proportions
        frame1_resized = cv2.resize(frame1, (new_width1, common_height))
        frame2_resized = cv2.resize(frame2, (new_width2, common_height))
        
        # Combiner côte à côte
        combined = np.hstack((frame1_resized, frame2_resized))
        
        frames_combined.append(combined)
        
        frame_count += 1
        if frame_count % 50 == 0:
            print(f"Traitement frame {frame_count}")
        frame_count += 1
    
    # Libérer les ressources
    cap1.release()
    cap2.release()
    
    print(f"→ Nombre total de frames: {frame_count}")
    print(f"→ Dimensions: {total_width}x{common_height}")
    print(f"→ FPS: {fps}")
    return frames_combined, fps

def extract_audio(video_path):
    """Extrait l'audio d'une vidéo et retourne le signal audio et le sample rate"""
    # Créer un fichier temporaire
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        temp_audio_path = tmp.name
    
    # Extraire l'audio avec moviepy
    video_clip = VideoFileClip(video_path)
    audio_clip = video_clip.audio
    audio_clip.write_audiofile(temp_audio_path, verbose=False, logger=None)
    
    # Charger l'audio avec librosa
    y, sr = librosa.load(temp_audio_path, sr=None, mono=True)
    
    # Nettoyer
    video_clip.close()
    audio_clip.close()
    os.unlink(temp_audio_path)
    
    print(f"✅ Audio extrait - Durée: {len(y)/sr:.2f}s")
    return y, sr

def create_video_with_audio(frames, fps, audio_signal, sample_rate, output_path):
    """Crée une vidéo à partir des frames et ajoute l'audio"""
    # Créer un clip vidéo à partir des frames
    video_clip = ImageSequenceClip(frames, fps=fps)
    
    # Calculer les durées
    audio_duration = len(audio_signal) / sample_rate
    video_duration = len(frames) / fps
    print(f"Durée audio: {audio_duration:.2f}s, Durée vidéo: {video_duration:.2f}s")
    
    # Ajuster l'audio à la durée de la vidéo
    if audio_duration > video_duration:
        print("Troncature audio pour correspondre à la vidéo")
        audio_signal = audio_signal[:int(video_duration * sample_rate)]
    elif audio_duration < video_duration:
        print("Ajout de silence pour correspondre à la vidéo")
        silence = np.zeros(int((video_duration - audio_duration) * sample_rate))
        audio_signal = np.concatenate((audio_signal, silence))
    
    # Créer le clip audio (CORRECTION ICI)
    # Convertir en format attendu: (n_samples, n_channels)
    audio_array = np.array(audio_signal).reshape((-1, 1))
    audio_clip = AudioArrayClip(audio_array, fps=sample_rate)
    
    # Combiner vidéo et audio
    final_clip = video_clip.set_audio(audio_clip)
    
    # Écrire la vidéo finale
    print("Encodage de la vidéo finale...")
    final_clip.write_videofile(
        output_path,
        codec='libx264',
        audio_codec='aac',
        fps=fps,
        verbose=False,
        logger=None,
        threads=4  # Accélérer l'encodage
    )
    
    # Fermer les clips pour libérer les ressources
    video_clip.close()
    audio_clip.close()
    final_clip.close()
    
    print(f"✅ Vidéo finale avec audio créée: {output_path}")

# Chemins des vidéos (paramétrables)
import sys
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

_p = argparse.ArgumentParser(
    description="Mise côte à côte de la vidéo warpée (DTW) et de la vidéo IRM interpolée, avec audio.")
_p.add_argument("--video-dtw", default="testvideowarp.avi", help="Vidéo issue de la DTW")
_p.add_argument("--video-irm", default="interpolated_slowmotion.avi", help="Vidéo IRM interpolée")
_p.add_argument("--output-video", default="comparaison_cote_a_cote.avi")
_a, _ = _p.parse_known_args()

video_dtw = _a.video_dtw  # Vidéo issue de la DTW
video_irm = _a.video_irm  # Vidéo IRM interpolée
output_video = _a.output_video

# =================================================================
# Traitement principal
# =================================================================
try:
    print("Début du traitement...")
    
    # 1. Combiner les vidéos côte à côte
    print("\nCombinaison des vidéos côte à côte...")
    combined_frames, fps = combine_videos_side_by_side(video_dtw, video_irm)
    
    # 2. Extraire l'audio de la vidéo DTW
    print("\nExtraction de l'audio...")
    audio_signal, sample_rate = extract_audio(video_dtw)
    
    # 3. Créer la vidéo finale avec audio
    print("\nCréation de la vidéo finale...")
    create_video_with_audio(combined_frames, fps, audio_signal, sample_rate, output_video)
    
    print("\n✅ Traitement terminé avec succès!")

except Exception as e:
    print(f"\n❌ Erreur: {str(e)}")
    import traceback
    traceback.print_exc()     
    
# Combiner les vidéos
# combine_videos_side_by_side(video_dtw, video_irm, output_video)

# Avant
# fourcc = cv2.VideoWriter_fourcc(*'XVID')
# output_video = "comparaison.mp4"
# Après
# fourcc = cv2.VideoWriter_fourcc(*'mp4v')  # ou 'avc1' pour H.264
# output_video = "comparaison.mp4"
