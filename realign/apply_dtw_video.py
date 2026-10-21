import cv2
import soundfile as sf
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d
import argparse
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.usc import outputs_dir, usc_dir

_parser = argparse.ArgumentParser(
    description="Application d'un chemin DTW (EMA->IRM) à une vidéo IRM pour la réaligner sur l'audio EMA.")
_parser.add_argument("--usc-timit-root", default=None,
                     help="Racine USC-TIMIT (défaut : $USCTIMIT_ROOT ou <dépôt>/USC-TIMIT/OneDrive_1_16-06-2025)")
_parser.add_argument("--speaker", default="F1", help="Locuteur USC-TIMIT")
_parser.add_argument("--outputs-dir", default=None, help="Répertoire de sortie (défaut : $OUTPUTS_DIR ou <dépôt>/outputs)")
_parser.add_argument("--stem", default="usctimit_mri_f1_011_015",
                     help="Préfixe des fichiers (vidéo .avi, audio .wav, chemin dtw .npy)")
_args, _ = _parser.parse_known_args()

_out = outputs_dir(_args.outputs_dir) / "inversion"
_stem = _args.stem

# Chemins des fichiers
video_path = _out / f"{_stem}.avi"
ema_wav_dir = usc_dir("ema_wav", speaker=_args.speaker, cli_root=_args.usc_timit_root)
mri_wav_dir = usc_dir("mri_wav", speaker=_args.speaker, cli_root=_args.usc_timit_root)
audio_ema = ema_wav_dir / f"{_stem.replace('mri', 'ema')}.wav"
audio_mri = mri_wav_dir / f"{_stem}.wav"
dtw_path_file = _out / f"{_stem.replace('mri', 'ema')}_dtw_path.npy"

# Paramètres
fs_ema = 50  # Fréquence d'échantillonnage des EMA (Hz)
output_video_path = _out / f"{_stem}_aligned_final.avi"

# Information vidéo
cap = cv2.VideoCapture(str(video_path))
n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
duration_video = n_frames / fps
cap.release()

# Information audio
y1, sr = sf.read(str(audio_ema))
duration_audio1 = len(y1) / sr
y2, sr = sf.read(str(audio_mri))
duration_audio2 = len(y2) / sr

print("Video frames:", n_frames, "FPS:", fps, "Duration (s):", duration_video)
print("Audio EMA samples:", len(y1), "SR:", sr, "Duration (s):", duration_audio1)
print("Audio MRI samples:", len(y2), "SR:", sr, "Duration (s):", duration_audio2)

# Chargement du chemin DTW
dtw = np.load(dtw_path_file)
print("DTW shape:", dtw.shape)
print("Ref min/max:", dtw[:, 0].min(), dtw[:, 0].max())
print("Tar min/max:", dtw[:, 1].min(), dtw[:, 1].max())

# Extraction des indices de référence et cible
ref = dtw[:, 0]
tar = dtw[:, 1]

# Calcul des durées basées sur les indices EMA
ref_min, ref_max = ref.min(), ref.max()
tar_min, tar_max = tar.min(), tar.max()

duration_ref_ema = (ref_max - ref_min) / fs_ema
duration_tar_ema = (tar_max - tar_min) / fs_ema
ratio =  duration_ref_ema / duration_tar_ema

# Calcul du nouveau nombre de frames
n_frames_output = int(n_frames * ratio)
print(f"Duration ratio (ref/tar): {ratio:.3f}")
print(f"Output frames: {n_frames_output}")

# Lecture de tous les frames de la vidéo d'entrée
cap = cv2.VideoCapture(str(video_path))
frames = []
while True:
    ret, frame = cap.read()
    if not ret:
        break
    frames.append(frame)
cap.release()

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

# Rééchantillonnage du chemin DTW pour avoir n_frames_output points
new_ref, new_tar = resample_dtw_path(dtw, n_frames_output)

# Mise à l'échelle des indices cibles pour correspondre aux frames d'entrée
tar_min, tar_max = new_tar.min(), new_tar.max()
if tar_max == tar_min:
    tar_scaled = np.zeros_like(new_tar)
else:
    tar_scaled = (new_tar - tar_min) / (tar_max - tar_min) * (n_frames - 1)

# Conversion en indices de frames entiers
frame_indices = np.rint(tar_scaled).astype(int)
frame_indices = np.clip(frame_indices, 0, n_frames - 1)

# Écriture de la vidéo de sortie
fourcc = cv2.VideoWriter_fourcc(*'XVID')
out = cv2.VideoWriter(str(output_video_path), fourcc, fps, (width, height))

for idx in frame_indices:
    out.write(frames[idx])

out.release()

print(f"Video alignée sauvegardée: {output_video_path}")

# Visualisation
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(ref, tar, '.', ms=1, alpha=0.5, label='Chemin DTW original')
plt.plot([ref_min, ref_max], [tar_min, tar_max], '--', color='gray', label='Plage originale')
plt.xlabel('Indices référence (EMA)')
plt.ylabel('Indices cible (vidéo)')
plt.title('Chemin DTW original')
plt.legend()
plt.grid(True)

plt.subplot(1, 2, 2)
plt.plot(new_ref, new_tar, '.', ms=1, alpha=0.5, label='Chemin DTW rééchantillonné')
plt.xlabel('Indices référence (rééchantillonnés)')
plt.ylabel('Indices cible (rééchantillonnés)')
plt.title(f'Chemin DTW rééchantillonné ({n_frames_output} points)')
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.show()

# Affichage des informations finales
print("\nRésumé de l'alignement:")
print(f"- Frames d'entrée: {n_frames}")
print(f"- Frames de sortie: {n_frames_output}")
print(f"- Ratio de durée: {ratio:.3f}")
print(f"- Durée vidéo entrée: {duration_video:.3f}s")
print(f"- Durée vidéo sortie: {n_frames_output / fps:.3f}s")