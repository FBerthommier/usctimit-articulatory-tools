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
    description="Applying a DTW path (EMA->MRI) to an MRI video to realign it on the EMA audio.")
_parser.add_argument("--usc-timit-root", default=None,
                     help="USC-TIMIT root (default: $USCTIMIT_ROOT or <repo>/USC-TIMIT/OneDrive_1_16-06-2025)")
_parser.add_argument("--speaker", default="F1", help="USC-TIMIT speaker")
_parser.add_argument("--outputs-dir", default=None, help="Output directory (default: $OUTPUTS_DIR or <repo>/outputs)")
_parser.add_argument("--stem", default="usctimit_mri_f1_011_015",
                     help="File prefix (.avi video, .wav audio, dtw .npy path)")
_args, _ = _parser.parse_known_args()

_out = outputs_dir(_args.outputs_dir) / "inversion"
_stem = _args.stem

# File paths
video_path = _out / f"{_stem}.avi"
ema_wav_dir = usc_dir("ema_wav", speaker=_args.speaker, cli_root=_args.usc_timit_root)
mri_wav_dir = usc_dir("mri_wav", speaker=_args.speaker, cli_root=_args.usc_timit_root)
audio_ema = ema_wav_dir / f"{_stem.replace('mri', 'ema')}.wav"
audio_mri = mri_wav_dir / f"{_stem}.wav"
dtw_path_file = _out / f"{_stem.replace('mri', 'ema')}_dtw_path.npy"

# Parameters
fs_ema = 50  # EMA sampling frequency (Hz)
output_video_path = _out / f"{_stem}_aligned_final.avi"

# Video information
cap = cv2.VideoCapture(str(video_path))
n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
duration_video = n_frames / fps
cap.release()

# Audio information
y1, sr = sf.read(str(audio_ema))
duration_audio1 = len(y1) / sr
y2, sr = sf.read(str(audio_mri))
duration_audio2 = len(y2) / sr

print("Video frames:", n_frames, "FPS:", fps, "Duration (s):", duration_video)
print("Audio EMA samples:", len(y1), "SR:", sr, "Duration (s):", duration_audio1)
print("Audio MRI samples:", len(y2), "SR:", sr, "Duration (s):", duration_audio2)

# Loading the DTW path
dtw = np.load(dtw_path_file)
print("DTW shape:", dtw.shape)
print("Ref min/max:", dtw[:, 0].min(), dtw[:, 0].max())
print("Tar min/max:", dtw[:, 1].min(), dtw[:, 1].max())

# Extracting reference and target indices
ref = dtw[:, 0]
tar = dtw[:, 1]

# Computing durations based on EMA indices
ref_min, ref_max = ref.min(), ref.max()
tar_min, tar_max = tar.min(), tar.max()

duration_ref_ema = (ref_max - ref_min) / fs_ema
duration_tar_ema = (tar_max - tar_min) / fs_ema
ratio =  duration_ref_ema / duration_tar_ema

# Computing the new number of frames
n_frames_output = int(n_frames * ratio)
print(f"Duration ratio (ref/tar): {ratio:.3f}")
print(f"Output frames: {n_frames_output}")

# Reading all frames of the input video
cap = cv2.VideoCapture(str(video_path))
frames = []
while True:
    ret, frame = cap.read()
    if not ret:
        break
    frames.append(frame)
cap.release()

# Resampling the DTW path
def resample_dtw_path(dtw_path, n_samples):
    """Resample the DTW path to get n_samples points"""
    pts = np.asarray(dtw_path, dtype=float)

    # Compute the cumulative distance (arc-length)
    diffs = np.sqrt(np.diff(pts[:, 0])**2 + np.diff(pts[:, 1])**2)
    cum = np.concatenate(([0.0], np.cumsum(diffs)))
    total = cum[-1]
    
    if total == 0 or len(cum) == 1:
        return np.full(n_samples, pts[0, 0]), np.full(n_samples, pts[0, 1])
    
    # Arc-length parametrization
    t = cum / total

    # Interpolation
    f_ref = interp1d(t, pts[:, 0], kind='linear', bounds_error=False, fill_value=(pts[0, 0], pts[-1, 0]))
    f_tar = interp1d(t, pts[:, 1], kind='linear', bounds_error=False, fill_value=(pts[0, 1], pts[-1, 1]))
    
    t_new = np.linspace(0.0, 1.0, n_samples)
    new_ref = f_ref(t_new)
    new_tar = f_tar(t_new)
    
    return new_ref, new_tar

# Resampling the DTW path to get n_frames_output points
new_ref, new_tar = resample_dtw_path(dtw, n_frames_output)

# Scaling the target indices to match the input frames
tar_min, tar_max = new_tar.min(), new_tar.max()
if tar_max == tar_min:
    tar_scaled = np.zeros_like(new_tar)
else:
    tar_scaled = (new_tar - tar_min) / (tar_max - tar_min) * (n_frames - 1)

# Converting to integer frame indices
frame_indices = np.rint(tar_scaled).astype(int)
frame_indices = np.clip(frame_indices, 0, n_frames - 1)

# Writing the output video
fourcc = cv2.VideoWriter_fourcc(*'XVID')
out = cv2.VideoWriter(str(output_video_path), fourcc, fps, (width, height))

for idx in frame_indices:
    out.write(frames[idx])

out.release()

print(f"Aligned video saved: {output_video_path}")

# Visualization
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(ref, tar, '.', ms=1, alpha=0.5, label='Original DTW path')
plt.plot([ref_min, ref_max], [tar_min, tar_max], '--', color='gray', label='Original range')
plt.xlabel('Reference indices (EMA)')
plt.ylabel('Target indices (video)')
plt.title('Original DTW path')
plt.legend()
plt.grid(True)

plt.subplot(1, 2, 2)
plt.plot(new_ref, new_tar, '.', ms=1, alpha=0.5, label='Resampled DTW path')
plt.xlabel('Reference indices (resampled)')
plt.ylabel('Target indices (resampled)')
plt.title(f'Resampled DTW path ({n_frames_output} points)')
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.show()

# Final information display
print("\nAlignment summary:")
print(f"- Input frames: {n_frames}")
print(f"- Output frames: {n_frames_output}")
print(f"- Duration ratio: {ratio:.3f}")
print(f"- Input video duration: {duration_video:.3f}s")
print(f"- Output video duration: {n_frames_output / fps:.3f}s")