import sys
import subprocess
import torch
import numpy as np
import pandas as pd
from pathlib import Path
from dtw import dtw
import warnings
from scipy.interpolate import interp1d
import cv2
# modification from run_inversion_dtw11.py
from tslearn.metrics import ctw_path
from scipy.signal import resample
from scipy.stats import pearsonr, zscore
import matplotlib.pyplot as plt

# -------------------------------
# PyTorch version check
# -------------------------------
if torch.__version__ < "2.6":
    raise RuntimeError(
        f"PyTorch version {torch.__version__} detected. PyTorch >= 2.6 is required to load WavLM."
    )

warnings.filterwarnings("ignore", message="Support for mismatched key_padding_mask and attn_mask is deprecated")

# -------------------------------
# SPARC imports (vendored package in <repo>/sparc) + configuration
# -------------------------------
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.usc import (add_repo_to_path, find_ffmpeg, linear_model_path,
                        outputs_dir, usc_dir)

add_repo_to_path()

import argparse

_parser = argparse.ArgumentParser(
    description="CTW realignment of MRI videos (avi_25Hz) to the reference EMA audio.")
_parser.add_argument("--usc-timit-root", default=None,
                     help="USC-TIMIT root (default: $USCTIMIT_ROOT or <repo>/USC-TIMIT/OneDrive_1_16-06-2025)")
_parser.add_argument("--speaker", default="F1", help="USC-TIMIT speaker (F1, F5, M1...)")
_parser.add_argument("--outputs-dir", default=None, help="Output directory (default: $OUTPUTS_DIR or <repo>/outputs)")
_parser.add_argument("--device", default="cpu", help="cpu or cuda:0")
_parser.add_argument("--limit", type=int, default=None,
                     help="Limit to N pairs (debug); default: all")
_args, _ = _parser.parse_known_args()

from sparc.src_extractor import SourceExtractor
from sparc.spk_encoder import SpeakerEncoder
from sparc.inversion import Inversion

# ffmpeg: $FFMPEG_PATH / PATH (see common/usc.py)
ffmpeg_path = Path(find_ffmpeg())

# -------------------------------
# Paths of models and data
# -------------------------------
linear_model_path = str(linear_model_path())

output_dir = outputs_dir(_args.outputs_dir)
device = _args.device  # "cpu" or "cuda:0" if GPU available

# output subdirectories
ft_save_dir = output_dir / "features"
inversion_save_dir = output_dir / "inversion"
video_save_dir = output_dir / "video"
for d in [ft_save_dir, inversion_save_dir, video_save_dir]:
    d.mkdir(parents=True, exist_ok=True)

# -------------------------------
# EMA (ref) and MRI (target) folders
# -------------------------------
ema_wav_dir = usc_dir("ema_wav", speaker=_args.speaker, cli_root=_args.usc_timit_root)
mri_wav_dir = usc_dir("mri_wav2", speaker=_args.speaker, cli_root=_args.usc_timit_root)
video_dir = usc_dir("mri_avi", speaker=_args.speaker, cli_root=_args.usc_timit_root)

# -------------------------------
# Extractor initialization
# -------------------------------
feature_extractor = SourceExtractor(device=device)
speaker_encoder = SpeakerEncoder(spk_ft_ckpt=None, device=device)
inversion_model = Inversion(linear_model_path=linear_model_path, device=device)

# -------------------------------
# Normalization (z-score per track)
# -------------------------------
def normalize_per_track(x):
    """Z-score per column, ignoring NaNs."""
    if x is None:
        return None
    x_norm = np.array(x, dtype=float, copy=True)
    if x_norm.ndim == 1:
        x_norm = x_norm[:, None]
    for i in range(x_norm.shape[1]):
        xi = x_norm[:, i]
        m = np.nanmean(xi)
        s = np.nanstd(xi)
        if s == 0 or np.isnan(s):
            x_norm[:, i] = 0
        else:
            x_norm[:, i] = (xi - m) / s
    return x_norm

# -------------------------------
# NaN interpolation
# -------------------------------
def interpolate_nans(x):
    """Simple interpolation over NaNs per column."""
    if x is None:
        return None
    x_interp = np.array(x, dtype=float, copy=True)
    if x_interp.ndim == 1:
        x_interp = x_interp[:, None]
    for i in range(x_interp.shape[1]):
        xi = x_interp[:, i]
        n = len(xi)
        idx = np.arange(n)
        mask = ~np.isnan(xi)
        if np.sum(mask) < 2:
            x_interp[:, i] = np.zeros_like(xi)
        else:
            x_interp[:, i] = np.interp(idx, idx[mask], xi[mask])
    return x_interp

def decimate_multichannel(x, factor):
    """
    x: array of shape (T, D) where D = number of EMA sensors x 2 (x,y,...)
    factor: decimation factor (e.g. 2 to divide by two)
    """
    T = x.shape[0]
    t = np.arange(T)
    T_new = T // factor
    t_new = np.linspace(0, T-1, T_new)

    # multichannel interpolation
    f = interp1d(t, x, axis=0, kind='linear')
    return f(t_new)

# -------------------------------
# Applying the CTW path
# -------------------------------

# ALIGNING TAR TO THE REFERENCE DURATION
def apply_ctw_path_first(ref_ema, target_ema, return_path=False):
    """
    Ultra-simplified version of the CTW alignment.
    """
    # Get the alignment path
    # The ctw_path function from tslearn.metrics uses a default of 100 iterations
    result = ctw_path(ref_ema, target_ema)

    # Extract the path (handle the different return formats)
    path = result[0] if isinstance(result, tuple) else result
    path = path.path_ if hasattr(path, 'path_') else path
    path_list = list(path)
    
    # Simple alignment
    idx_ref, idx_tar = zip(*path_list)
    aligned = np.zeros_like(ref_ema)
    
    for d in range(ref_ema.shape[1]):
        for i in range(len(ref_ema)):
            indices = [j for r, j in zip(idx_ref, idx_tar) if r == i]
            aligned[i, d] = np.mean(target_ema[indices, d]) if indices else np.nan
        
        # Interpolation
        if np.isnan(aligned[:, d]).any():
            valid = ~np.isnan(aligned[:, d])
            aligned[:, d] = np.interp(np.arange(len(aligned)), np.where(valid)[0], aligned[valid, d])
    
    if return_path:
        return aligned, np.array([idx_tar, idx_ref]).T
    else:
        return aligned, np.array([idx_ref, idx_tar]).T

def apply_ctw_path_tar(ref_ema, target_ema, return_path=False):
    """
    CTW version where the aligned signal is reconstructed on the time grid of target_ema.
    In other words: ref_ema is warped to target_ema.
    """
    # CTW path
    result = ctw_path(ref_ema, target_ema)
    path = result[0] if isinstance(result, tuple) else result
    path = path.path_ if hasattr(path, 'path_') else path
    path_list = list(path)

    # Decomposition of ref/target indices
    idx_ref, idx_tar = zip(*path_list)
    idx_ref = np.array(idx_ref)
    idx_tar = np.array(idx_tar)

    T_tar = target_ema.shape[0]
    D = ref_ema.shape[1]

    # aligned = ref_ema warped to the temporal extent of target_ema
    aligned = np.zeros((T_tar, D))

    # For each target frame, average the corresponding ref frames
    for t in range(T_tar):
        indices = np.where(idx_tar == t)[0]
        if len(indices) > 0:
            aligned[t] = np.mean(ref_ema[idx_ref[indices]], axis=0)
        else:
            aligned[t] = np.nan  # gap, will be interpolated

    # Interpolate the gaps
    for d in range(D):
        column = aligned[:, d]
        valid = ~np.isnan(column)
        if not valid.any():
            continue
        if valid.sum() < T_tar:
            aligned[:, d] = np.interp(
                np.arange(T_tar),
                np.where(valid)[0],
                column[valid]
            )

    # Format of the returned path
    path_matrix = np.vstack([idx_tar, idx_ref]).T

    if return_path:
        return aligned, path_matrix
    else:
        return aligned
        
def apply_ctw_path(ref_ema, tar_ema, return_path=False):
    """
    CTW where tar_ema is warped onto the timeline of ref_ema.
    Final timeline = ref_ema.shape[0]
    """

    # CTW path (ref ↔ tar)
    result = ctw_path(ref_ema, tar_ema)
    path = result[0] if isinstance(result, tuple) else result
    path = path.path_ if hasattr(path, "path_") else path
    path_list = list(path)

    idx_ref, idx_tar = zip(*path_list)
    idx_ref = np.array(idx_ref)
    idx_tar = np.array(idx_tar)

    T_ref = ref_ema.shape[0]
    D = ref_ema.shape[1]

    # aligned[t] = tar_ema warped to ref_ema
    aligned = np.zeros((T_ref, D)) * np.nan

    for t in range(T_ref):
        hits = np.where(idx_ref == t)[0]
        if len(hits) > 0:
            aligned[t] = np.mean(tar_ema[idx_tar[hits]], axis=0)

    # Interpolate the gaps
    for d in range(D):
        col = aligned[:, d]
        valid = ~np.isnan(col)
        if valid.any():
            aligned[:, d] = np.interp(
                np.arange(T_ref),
                np.where(valid)[0],
                col[valid]
            )

    if return_path:
        path_matrix = np.vstack([idx_ref, idx_tar]).T
        return aligned, path_matrix

    return aligned

# UNIFIED VERSION
def apply_ctw_alignment(ref_signal, tar_signal, ref_data=None, 
                       direction='source_to_target', interpolate=True):
    """
    Applies the CTW alignment in the specified direction.

    Parameters:
    -----------
    direction : 'source_to_target' (BLOCK 1) or 'target_to_source' (BLOCK 2)
    ref_data : data to project (for target_to_source only)
    """
    _, path = apply_ctw_path(ref_signal, tar_signal, return_path=True)
    
    source_idx = path[:, 0]
    target_idx = path[:, 1]
    
    if direction == 'source_to_target':
        # Mapping: each source point → target point
        unique_src, indices = np.unique(source_idx, return_index=True)
        unique_tar = target_idx[indices]
        
        # Interpolation for all source points
        interp_func = interp1d(unique_src, unique_tar,
                              kind='linear',
                              bounds_error=False,
                              fill_value=(unique_tar[0], unique_tar[-1]))
        
        all_src = np.arange(len(ref_signal))
        mapped_indices = interp_func(all_src)
        
        return np.round(mapped_indices).astype(int)
    
    elif direction == 'target_to_source' and ref_data is not None:
        # Mapping: each target point → source data
        n_target = len(tar_signal)
        n_features = ref_data.shape[1]
        
        # Create direct mapping
        aligned_data = np.zeros((n_target, n_features))
        
        # Group by target
        for t in range(n_target):
            src_matches = source_idx[target_idx == t]
            if len(src_matches) > 0:
                aligned_data[t] = np.mean(ref_data[src_matches.astype(int)], axis=0)
        
        # Interpolate the gaps
        if interpolate:
            aligned_data = interpolate_nan_values(aligned_data)
        
        return aligned_data
    
    else:
        raise ValueError("Unsupported direction or missing ref_data")

def synthesize_aligned_video(mri_video, tar_ema, dtw_path_decimated, save_path, fps=25):
    """
    Creates a video where each MRI frame is matched with the aligned EMA frame
    via the decimated DTW path.
    Assumption: tar_ema, dtw_path_decimated and the video have EXACTLY
    the same temporal length.
    """

    n_frames = len(dtw_path_decimated)
    assert len(tar_ema) == n_frames, "tar_ema must be decimated to have the same duration as the video"
    assert mri_video.count_frames() == n_frames, "The MRI video must be decimated to the same number of frames"

    # MRI video dimensions
    h, w = mri_video[0].shape[:2]

    # Video writer creation
    fourcc = cv2.VideoWriter_fourcc(*"XVID")
    out = cv2.VideoWriter(str(save_path), fourcc, fps, (w, h))

    for i in range(n_frames):
        # MRI frame
        frame_mri = mri_video[i]

        # Retrieve the aligned EMA frame via the decimated DTW
        idx = dtw_path_decimated[i]
        frame_ema = tar_ema[idx]

        out.write(frame_overlay)

    out.release()
    print(f"Aligned video saved to: {save_path}")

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

def plot_dtw_path(dtw_path, title="DTW path"):
    """
    Plots the DTW path as a curve
    comparing the ref indices (x axis) and tar indices (y axis).

    dtw_path: array of shape (L, 2) containing the (i, j) pairs
    """

    dtw_path = np.asarray(dtw_path)
    if dtw_path.ndim != 2 or dtw_path.shape[1] != 2:
        raise ValueError("dtw_path must be of shape (L, 2).")

    i = dtw_path[:, 0]
    j = dtw_path[:, 1]

    plt.figure(figsize=(7, 7))
    plt.plot(i, j, linewidth=1.5)
    plt.plot([0, max(i)], [0, max(i)], 'k--', alpha=0.5)  # ideal diagonal

    plt.xlabel("Index REF")
    plt.ylabel("Index TAR")
    plt.title(title)
    plt.grid(True)
    plt.gca().set_aspect('equal', adjustable='box')
    plt.tight_layout()
    plt.show()


def compare_and_plot(ref, tar_aligned, fps=25):
    """
    Compares ref_ema and tar_aligned (which has the target length)
    Displays the signals + correlations channel by channel.
    """

    # ------------------------------
    # 1) Time scaling of ref to the size of tar_aligned
    # ------------------------------
    T_tar = tar_aligned.shape[0]
    T_ref = ref.shape[0]
    n_channels = ref.shape[1]

    t_ref_original = np.arange(T_ref)
    t_ref_warped = np.linspace(0, T_ref - 1, T_tar)

    ref_resampled = np.zeros((T_tar, n_channels))
    for ch in range(n_channels):
        ref_resampled[:, ch] = np.interp(t_ref_warped, t_ref_original, ref[:, ch])

    # ------------------------------
    # 2) Channel-by-channel correlations
    #    after scaling ref
    # ------------------------------
    corrs = []
    for ch in range(n_channels):
        r = np.corrcoef(ref_resampled[:, ch], tar_aligned[:, ch])[0, 1]
        corrs.append(r)

        # 🔄 Inversion if r < 0
        if r < 0:
            ref_resampled[:, ch] = -ref_resampled[:, ch]

    corrs = np.array(corrs)
    print("Channel-by-channel correlations:", corrs)

    # ------------------------------
    # 3) Time
    # ------------------------------
    t = np.arange(T_tar) / fps  # same length for both signals

    # ------------------------------
    # 4) DISPLAY
    # ------------------------------
    ncols = 2
    nrows = int(np.ceil(n_channels / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(12, 2.3 * nrows), sharex=True)
    axes = np.array(axes).reshape(-1)

    for ch in range(n_channels):
        ax = axes[ch]
        ax.plot(t, ref_resampled[:, ch], label="ref_ema (resampled)", color="tab:blue", alpha=0.8)
        ax.plot(t, tar_aligned[:, ch], label="tar_ema (CTW target-length)", color="tab:green", alpha=0.7)
        ax.set_ylabel(f"Ch{ch+1}")
        ax.legend(loc="upper right", fontsize=8)
        ax.grid(True)

    # Hide any unused axes
    for j in range(n_channels, len(axes)):
        axes[j].axis("off")

    for ax in axes[-ncols:]:
        ax.set_xlabel("Time (s)")

    # plt.suptitle(f"CTW alignment (ref → target): {ref_wav_file.name} → {tar_file.name}", fontsize=12)
    plt.tight_layout()
    plt.show()

    return corrs, ref_resampled

# -------------------------------
# Preparing the EMA/MRI pairs
# -------------------------------
ema_files = sorted(ema_wav_dir.glob("*.wav"))
tar_files = sorted(mri_wav_dir.glob("*.wav"))
vid_files = sorted(video_dir.glob("*.avi"))

if not ema_files or not tar_files:
    print("❌ No file found in EMA or MRI.")
    sys.exit(0)

nb_pairs = min(len(ema_files), len(tar_files))
print(f"📂 {len(ema_files)} EMA files / {len(tar_files)} MRI files -> {nb_pairs} available pairs")

if not vid_files or not tar_files:
    print("❌ No video file found.")
    sys.exit(0)

print(f"📂 {len(vid_files)} video files")
pairs = list(zip(ema_files[:nb_pairs], tar_files[:nb_pairs]))  # [:nb_pairs] 1 pair for test
if _args.limit:
    pairs = pairs[:_args.limit]
# pairs = list(zip(tar_files[:nb_pairs], ema_files[:nb_pairs]))  # [:nb_pairs] 1 pair for test

# -------------------------------
# Loop over the pairs
# -------------------------------

for (ref_wav_file, tar_wav_file), vid_file in zip(pairs, vid_files):
    print(f"\n🎵 EMA reference: {ref_wav_file.name}")
    print(f"🎵 EMA target    : {tar_wav_file.name}")

    # EMA ref extraction
    features_ref = feature_extractor([ref_wav_file])
    ref_ema_outputs = inversion_model._extract_ema(wavs=features_ref.get("wav"), outputs=features_ref)
    ref_ema = ref_ema_outputs.get("ema")
    if ref_ema.ndim == 3 and ref_ema.shape[0] == 1:
        ref_ema = ref_ema[0]

    # EMA tar extraction
    features_tar = feature_extractor([tar_wav_file])
    tar_ema_outputs = inversion_model._extract_ema(wavs=features_tar.get("wav"), outputs=features_tar)
    tar_ema = tar_ema_outputs.get("ema")
    if tar_ema.ndim == 3 and tar_ema.shape[0] == 1:
        tar_ema = tar_ema[0]

    if ref_ema is None or tar_ema is None:
        raise RuntimeError("Cannot extract ref/tar EMA.")

    # --- NaN interpolation ---
    ref_ema = interpolate_nans(ref_ema)
    tar_ema = interpolate_nans(tar_ema)

    # --- Normalization ---
    ref = normalize_per_track(ref_ema)
    tar = normalize_per_track(tar_ema)
    
    ref_dec = decimate_multichannel(ref, 2)
    tar_dec = decimate_multichannel(tar, 2)
    # n_frames = len(ref_dec)
 
    # Video information
    cap = cv2.VideoCapture(str(vid_file))
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
       
    frame_indices = apply_ctw_alignment(ref_dec, tar_dec, ref_data=None, 
                                    direction='source_to_target', interpolate=True)

    # Clamp
    frame_indices = np.clip(frame_indices, 0, n_frames-1)

    if 0: # diagnostics
        print("n_frames video:", n_frames)
        print("n_frames ref:", len(ref_dec))
        print("n_frames tar:", len(tar_dec))
        print("n_frames aligned:", len(tar_aligned))
        print("len(dtw_path):", len(path))
        # print("min/max tar_idx:", tar_idx.min(), tar_idx.max())
        # print("min/max ref_idx:", ref_idx.min(), ref_idx.max())
        print("frame_indices unique count:", np.unique(frame_indices).size)
        print("first indices:", frame_indices[:10])
        print("last indices:", frame_indices[-10:])
 
    if 1:    
        # Reading all frames of the input video
        # cap = cv2.VideoCapture(str(video_path))
        frames = []
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frames.append(frame)
        cap.release()

        # Writing the output video # CTW CHANGE HERE
        video_out = video_save_dir / f"{_args.speaker}ctw" / "MP4" / f"{vid_file.stem}.mp4"
        temp_vid  = video_save_dir / f"{_args.speaker}ctw" / "AVI" / f"{vid_file.stem}.avi"

        # create the directories BEFORE opening the VideoWriter
        # (cv2.VideoWriter silently fails on a missing parent directory)
        video_out.parent.mkdir(parents=True, exist_ok=True)
        temp_vid.parent.mkdir(parents=True, exist_ok=True)

        fourcc = cv2.VideoWriter_fourcc(*'XVID')
        out = cv2.VideoWriter(str(temp_vid), fourcc, fps, (width, height))

        for idx in frame_indices:
            out.write(frames[idx])

        out.release()
     
        cmd = [
            str(ffmpeg_path),
            "-y",                        # overwrite
            "-i", str(temp_vid),              # aligned video
            # "-itsoffset", "1.0",
            "-i", str(ref_wav_file),     # target wav EMA
            "-c:v", "libx264",           # H.264 video codec
            "-c:a", "aac",               # AAC audio codec
            "-r", f"{fps:.2f}",          # keep the same fps as the video
            "-shortest",                 # cut at the shortest of the two streams
            str(video_out)
        ]

        subprocess.run(cmd, check=True)

print("\n🎯 Processing completed successfully.")
