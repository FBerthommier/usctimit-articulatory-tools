# video_frame_analysis.py
import cv2
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt

def analyze_video_frames(video_path, video_name):
    """Analyse détaillée d'une vidéo"""
    video_path = Path(video_path)
    
    if not video_path.exists():
        print(f"❌ Le fichier {video_path} n'existe pas")
        return None
        
    cap = cv2.VideoCapture(str(video_path))
    
    if not cap.isOpened():
        print(f"❌ Impossible d'ouvrir la vidéo {video_path}")
        return None
        
    # Propriétés de base
    frame_count_property = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    # Compter les frames manuellement
    frame_count_actual = 0
    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_count_actual += 1
        frames.append(frame)
    
    cap.release()
    
    duration = frame_count_actual / fps if fps > 0 else 0
    
    print(f"📊 {video_name} ({video_path.name}):")
    print(f"   - Frames (propriété OpenCV): {frame_count_property}")
    print(f"   - Frames (comptés manuellement): {frame_count_actual}")
    print(f"   - FPS: {fps:.2f}")
    print(f"   - Résolution: {width}x{height}")
    print(f"   - Durée: {duration:.2f} secondes")
    print(f"   - Taille du fichier: {video_path.stat().st_size / (1024*1024):.2f} MB")
    
    return {
        'frame_count': frame_count_actual,
        'fps': fps,
        'duration': duration,
        'width': width,
        'height': height,
        'frames': frames
    }

def analyze_dtw_path(dtw_path):
    """Analyse du chemin DTW"""
    dtw_data = np.load(dtw_path)
    print(f"📈 Analyse du chemin DTW ({dtw_path.name}):")
    print(f"   - Nombre de points: {len(dtw_data)}")
    print(f"   - Indice référence min/max: {dtw_data[:,0].min():.0f} / {dtw_data[:,0].max():.0f}")
    print(f"   - Indice cible min/max: {dtw_data[:,1].min():.0f} / {dtw_data[:,1].max():.0f}")
    print(f"   - Durée référence (échantillons): {dtw_data[:,0].max() - dtw_data[:,0].min():.0f}")
    print(f"   - Durée cible (échantillons): {dtw_data[:,1].max() - dtw_data[:,1].min():.0f}")
    
    return dtw_data

if __name__ == "__main__":
    # Chemins des fichiers (paramétrables)
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from common.usc import outputs_dir

    import argparse

    _p = argparse.ArgumentParser(description="Vérification des durées vidéo / chemin DTW.")
    _p.add_argument("--outputs-dir", default=None)
    _p.add_argument("--stem", default="usctimit_mri_f5_001_005")
    _a, _ = _p.parse_known_args()

    base_path = outputs_dir(_a.outputs_dir) / "inversion"
    input_video = base_path / f"{_a.stem}.avi"
    output_video = base_path / f"{_a.stem}_aligned_arcresample.avi"

    dtw_path = base_path / f"{_a.stem}_dtw_path.npy"
    
    print("="*60)
    print("ANALYSE COMPLÈTE DES VIDÉOS ET DU CHEMIN DTW")
    print("="*60)
    
    # Analyser la vidéo d'entrée
    input_info = analyze_video_frames(input_video, "Vidéo d'entrée")
    
    print("-" * 40)
    
    # Analyser la vidéo de sortie
    output_info = analyze_video_frames(output_video, "Vidéo de sortie")
    
    print("-" * 40)
    
    # Analyser le chemin DTW
    dtw_data = analyze_dtw_path(dtw_path)
    
    print("="*60)
    print("ANALYSE COMPARATIVE")
    print("="*60)
    
    if input_info and output_info:
        print(f"📋 Comparaison des vidéos:")
        print(f"   - Frames d'entrée vs sortie: {input_info['frame_count']} → {output_info['frame_count']}")
        print(f"   - Différence de frames: {abs(input_info['frame_count'] - output_info['frame_count'])}")
        print(f"   - Ratio frames: {output_info['frame_count']/input_info['frame_count']:.3f}")
        print(f"   - Durée d'entrée vs sortie: {input_info['duration']:.2f}s → {output_info['duration']:.2f}s")
        
        if input_info['frame_count'] == output_info['frame_count']:
            print("   - ⚠️  Même nombre de frames - Cela explique pourquoi la durée semble identique")
            print("   - 📝 Raison probable: Votre code conserve le même nombre de frames que la vidéo d'entrée")
            print("   - 💡 Solution: Modifiez le code pour ajuster le nombre de frames selon le chemin DTW")
    
    print("\n" + "="*60)
    print("RECOMMANDATIONS")
    print("="*60)
    print("1. Vérifiez que votre code DTW ajuste correctement le nombre de frames")
    print("2. Assurez-vous que le chemin DTW est correctement interprété")
    print("3. Vérifiez les fréquences d'échantillonnage des signaux EMG")
    print("4. Ajustez le code pour que le nombre de frames de sortie corresponde à la durée du signal de référence")
    
    # Visualisation du chemin DTW
    plt.figure(figsize=(10, 6))
    plt.plot(dtw_data[:,0], dtw_data[:,1], 'b-', alpha=0.7)
    plt.xlabel('Indice référence (EMG ref)')
    plt.ylabel('Indice cible (EMG mri)')
    plt.title('Chemin DTW entre les signaux EMG')
    plt.grid(True)
    
    # Ajouter la diagonale pour référence
    max_val = max(dtw_data[:,0].max(), dtw_data[:,1].max())
    plt.plot([0, max_val], [0, max_val], 'r--', alpha=0.5, label='Diagonale (égalité)')
    plt.legend()
    
    plt.tight_layout()
    plt.show()