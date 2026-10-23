import sys
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
# from dtw import dtw
import warnings
from sklearn.metrics import mutual_info_score
from dtaidistance import dtw
from tslearn.metrics import ctw_path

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
from common.usc import (add_repo_to_path, linear_model_path,
                        outputs_dir, usc_dir)

add_repo_to_path()

import argparse

_parser = argparse.ArgumentParser(
    description="SPARC inversion + cross DTW EMA/MRI (aligned .npy outputs).")
_parser.add_argument("--usc-timit-root", default=None,
                     help="USC-TIMIT root (default: $USCTIMIT_ROOT or <repo>/USC-TIMIT/OneDrive_1_16-06-2025)")
_parser.add_argument("--speaker", default="F1", help="USC-TIMIT speaker (F1, F5, M1...)")
_parser.add_argument("--outputs-dir", default=None, help="Output directory (default: $OUTPUTS_DIR or <repo>/outputs)")
_parser.add_argument("--device", default="cpu", help="cpu or cuda:0")
_args, _ = _parser.parse_known_args()

from sparc.src_extractor import SourceExtractor
from sparc.spk_encoder import SpeakerEncoder
from sparc.inversion import Inversion

# -------------------------------
# Paths of models and data
# -------------------------------
linear_model_path = str(linear_model_path())

output_dir = outputs_dir(_args.outputs_dir)
device = _args.device  # "cpu" or "cuda:0" if GPU available

# output subdirectories
ft_save_dir = output_dir / "features"
inversion_save_dir = output_dir / "inversion"
for d in [ft_save_dir, inversion_save_dir]:
    d.mkdir(parents=True, exist_ok=True)

# -------------------------------
# EMA (ref) and MRI (target) folders
# -------------------------------
ema_wav_dir = usc_dir("ema_wav", speaker=_args.speaker, cli_root=_args.usc_timit_root)
mri_wav_dir = usc_dir("mri_wav", speaker=_args.speaker, cli_root=_args.usc_timit_root)

# -------------------------------
# Extractor initialization
# -------------------------------
feature_extractor = SourceExtractor(device=device)
speaker_encoder = SpeakerEncoder(spk_ft_ckpt=None, device=device)
inversion_model = Inversion(linear_model_path=linear_model_path, device=device)

# -------------------------------
# Zero-phase filtering
# -------------------------------

from scipy.signal import butter, filtfilt

def zero_phase_lowpass_filter(data, cutoff_freq=15, fs=50, order=5):
    """
    Applies a zero-phase low-pass filter preserving the signal length.

    Args:
        data: Signal to filter (1D array or 2D array where each column is a channel)
        cutoff_freq: Cutoff frequency in Hz
        fs: Sampling frequency in Hz
        order: Filter order

    Returns:
        Filtered signal with the same shape as the input
    """
    # Normalize the cutoff frequency
    nyquist = 0.5 * fs
    normal_cutoff = cutoff_freq / nyquist

    # Butterworth filter design
    b, a = butter(order, normal_cutoff, btype='low', analog=False)

    # Apply the zero-phase filter
    if data.ndim == 1:
        # 1D signal
        filtered_data = filtfilt(b, a, data)
    else:
        # 2D signal - filter each channel separately
        filtered_data = np.zeros_like(data)
        for i in range(data.shape[1]):
            filtered_data[:, i] = filtfilt(b, a, data[:, i])

    return filtered_data

# -------------------------------
# DTW function with reversed path
# -------------------------------

def mutual_information(x, y, bins=32):
    """Simple estimation of the mutual information between two series."""
    c_xy = np.histogram2d(x, y, bins)[0]
    return mutual_info_score(None, None, contingency=c_xy)

def best_dtw_iterative_mi(ref_ema, target_ema, return_path=False):
    n_ref, n_dims = ref_ema.shape
    best_score = -np.inf
    best_path = None
    best_dim = None
    score_per_dim = []

    for d in range(n_dims):
        ref = ref_ema[:, d]
        tar = target_ema[:, d]

        # 🔄 Alignment with dtaidistance
        path = dtw.warping_path(ref, tar)

        idx_ref, idx_tar = zip(*path)
        idx_ref, idx_tar = np.array(idx_ref), np.array(idx_tar)

        # 🔧 Reconstruction of the aligned sequence
        aligned = np.zeros((n_ref, n_dims))
        for dd in range(n_dims):
            tar_dd = target_ema[:, dd]
            for i in range(n_ref):
                matches = [j for r, j in zip(idx_ref, idx_tar) if r == i]
                if matches:
                    aligned[i, dd] = np.mean([tar_dd[j] for j in matches])
                else:
                    aligned[i, dd] = np.nan
            if np.isnan(aligned[:, dd]).any():
                valid = ~np.isnan(aligned[:, dd])
                aligned[:, dd] = np.interp(
                    np.arange(n_ref),
                    np.flatnonzero(valid),
                    aligned[valid, dd]
                )

        # 📊 Score based on mutual information
        scores = [
            mutual_information(ref_ema[:, dd], aligned[:, dd])
            for dd in range(n_dims)
        ]
        mean_score = np.nanmean(scores)
        score_per_dim.append((d, mean_score))

        if mean_score > best_score:
            best_score = mean_score
            best_path = path
            best_dim = d

    print("📊 Mean mutual informations per candidate dimension:")
    for d, s in score_per_dim:
        print(f"   - Dim {d+1}: {s:.3f}")
    print(f"✅ Best path: dimension {best_dim+1}, score = {best_score:.3f}")

    # ⚡ Final reconstruction with the best path
    idx_ref, idx_tar = zip(*best_path)
    idx_ref, idx_tar = np.array(idx_ref), np.array(idx_tar)

    aligned = np.zeros((n_ref, n_dims))
    for d in range(n_dims):
        tar = target_ema[:, d]
        for i in range(n_ref):
            matches = [j for r, j in zip(idx_ref, idx_tar) if r == i]
            if matches:
                aligned[i, d] = np.mean([tar[j] for j in matches])
            else:
                aligned[i, d] = np.nan
        if np.isnan(aligned[:, d]).any():
            valid = ~np.isnan(aligned[:, d])
            aligned[:, d] = np.interp(
                np.arange(n_ref),
                np.flatnonzero(valid),
                aligned[valid, d]
            )

    if return_path:
        # 🔄 reverse path (tar → ref instead of ref → tar)
        return aligned, np.array([idx_tar, idx_ref]).T
    else:
        return aligned

def best_dtw_iterative(ref_ema, target_ema, return_path=False):
    """
    Ultra-simplified version of the CTW alignment.
    """
    # Get the alignment path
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
   
def best_dtw_iterative_long(ref_ema, target_ema, return_path=False):
    """
    Multi-way alignment using CTW (Canonical Time Warping).

    Parameters
    ----------
    ref_ema : ndarray (n_ref, n_dims)
        Reference sequence
    target_ema : ndarray (n_tar, n_dims)
        Target sequence
    return_path : bool, default=False
        If True, also returns the alignment path
    invert_path : bool, default=False
        If True and return_path=True, reverses the path order (tar → ref instead of ref → tar)
    """
    result = ctw_path(ref_ema, target_ema)

    # -- path extraction as before --
    if isinstance(result, tuple):
        if len(result) == 2:
            item1, item2 = result
            if hasattr(item1, "transform"):
                cca, path = item1, item2
            elif hasattr(item2, "transform"):
                path, cca = item1, item2
            else:
                path, cca = item1, item2
        else:
            path = result[0] if len(result) >= 1 else result
            cca = None
    else:
        path, cca = result, None

    if hasattr(path, "transform"):
        if hasattr(path, "path_"):
            cca, path = path, path.path_
        else:
            raise ValueError("Cannot extract the path from the CCA object")

    path_list = list(path)
    if not path_list or not isinstance(path_list[0], (tuple, list)):
        raise ValueError("Invalid path format")

    idx_ref, idx_tar = zip(*path_list)
    idx_ref, idx_tar = np.array(idx_ref), np.array(idx_tar)

    n_ref, n_dims = ref_ema.shape
    aligned = np.zeros((n_ref, n_dims))

    for d in range(n_dims):
        tar_d = target_ema[:, d]
        for i in range(n_ref):
            matches = [j for r, j in zip(idx_ref, idx_tar) if r == i]
            if matches:
                aligned[i, d] = np.mean([tar_d[j] for j in matches])
            else:
                aligned[i, d] = np.nan

        if np.isnan(aligned[:, d]).any():
            valid = ~np.isnan(aligned[:, d])
            aligned[:, d] = np.interp(
                np.arange(n_ref),
                np.flatnonzero(valid),
                aligned[valid, d]
            )

    if cca is not None and hasattr(cca, "score"):
        print(f"📊 CTW alignment score (CCA): {cca.score:.3f}")
    else:
        cost = np.mean((ref_ema[idx_ref] - target_ema[idx_tar])**2)
        print(f"📊 CTW alignment cost: {cost:.3f}")

    if return_path:
        return aligned, np.array([idx_tar, idx_ref]).T
    else:
        return aligned, np.array([idx_ref, idx_tar]).T

def best_dtw_iterative_deepseek(ref_ema, target_ema, return_path=False):
    """
    Multi-way alignment using CTW (Canonical Time Warping) from tslearn.
    Robust version that handles the different return signatures.
    """
    result = ctw_path(ref_ema, target_ema)

    # Debug: display the type and structure of the result
    print(f"🔍 Result type: {type(result)}")
    if hasattr(result, '__len__'):
        print(f"🔍 Result length: {len(result)}")

    # Handling the different return cases
    if isinstance(result, tuple):
        if len(result) == 2:
            # Case (path, cca) or (cca, path)
            item1, item2 = result

            # Determine which is the path and which is the CCA
            if hasattr(item1, 'transform'):  # item1 is a CCA object
                cca, path = item1, item2
            elif hasattr(item2, 'transform'):  # item2 is a CCA object
                path, cca = item1, item2
            else:
                # Neither is a CCA, assume the first is the path
                path, cca = item1, item2
        else:
            # Tuple of a single value or more than 2 values
            path = result[0] if len(result) >= 1 else result
            cca = None
    else:
        # Unique result (probably the path directly)
        path = result
        cca = None

    # If path is still a CCA object, try another approach
    if hasattr(path, 'transform'):
        print("⚠️  Path is a CCA object, trying alternative extraction...")
        # Try to access the path via the object attributes
        if hasattr(path, 'path_'):
            true_path = path.path_
            cca = path
            path = true_path
        else:
            # If nothing works, use a different approach
            raise ValueError("Cannot extract the alignment path from the CCA object")

    # Check that path is indeed iterable
    if not hasattr(path, '__iter__'):
        raise TypeError(f"The alignment path is not iterable: {type(path)}")

    # Convert to a list of tuples
    try:
        path_list = list(path)
        # Check that the first element is a tuple (to confirm the format)
        if path_list and not isinstance(path_list[0], (tuple, list)):
            raise ValueError(f"Invalid path format: {type(path_list[0])}")
    except Exception as e:
        raise ValueError(f"Error while converting the path: {e}")

    print(f"✅ Path format: {len(path_list)} alignment points")

    # Separate the indices
    idx_ref, idx_tar = zip(*path_list)
    idx_ref = np.array(idx_ref)
    idx_tar = np.array(idx_tar)

    n_ref, n_dims = ref_ema.shape
    aligned = np.zeros((n_ref, n_dims))
    
    for d in range(n_dims):
        tar_d = target_ema[:, d]
        for i in range(n_ref):
            matches = [j for r, j in zip(idx_ref, idx_tar) if r == i]
            if matches:
                aligned[i, d] = np.mean([tar_d[j] for j in matches])
            else:
                aligned[i, d] = np.nan
        
        # Interpolate missing values
        if np.isnan(aligned[:, d]).any():
            valid = ~np.isnan(aligned[:, d])
            aligned[:, d] = np.interp(
                np.arange(n_ref),
                np.flatnonzero(valid),
                aligned[valid, d]
            )

    # Alignment quality indicator
    if cca is not None and hasattr(cca, "score"):
        print(f"📊 CTW alignment score (CCA): {cca.score:.3f}")
    else:
        cost = np.sum((ref_ema[idx_ref] - target_ema[idx_tar])**2)
        cost /= len(idx_ref)
        print(f"📊 CTW alignment cost: {cost:.3f}")

    if return_path:
        return aligned, path_list
    else:
        return aligned        
        
def best_dtw_iterative_cor(ref_ema, target_ema, return_path=False):
    n_ref, n_dims = ref_ema.shape
    best_corr = -np.inf
    best_path = None
    best_dim = None
    corr_per_dim = []

    for d in range(n_dims):
        ref = ref_ema[:, d]
        tar = target_ema[:, d]

        # 🔄 Alignment with dtaidistance
        path = dtw.warping_path(ref, tar)

        idx_ref, idx_tar = zip(*path)
        idx_ref, idx_tar = np.array(idx_ref), np.array(idx_tar)

        aligned = np.zeros((n_ref, n_dims))
        for dd in range(n_dims):
            tar_dd = target_ema[:, dd]
            for i in range(n_ref):
                matches = [j for r, j in zip(idx_ref, idx_tar) if r == i]
                if matches:
                    aligned[i, dd] = np.mean([tar_dd[j] for j in matches])
                else:
                    aligned[i, dd] = np.nan
            if np.isnan(aligned[:, dd]).any():
                valid = ~np.isnan(aligned[:, dd])
                aligned[:, dd] = np.interp(
                    np.arange(n_ref),
                    np.flatnonzero(valid),
                    aligned[valid, dd]
                )

        corrs = [
            np.corrcoef(ref_ema[:, dd], aligned[:, dd])[0, 1]
            for dd in range(n_dims)
        ]
        mean_corr = np.nanmean(corrs)
        corr_per_dim.append((d, mean_corr))

        if mean_corr > best_corr:
            best_corr = mean_corr
            best_path = path
            best_dim = d

    print("📊 Mean correlations per candidate dimension:")
    for d, c in corr_per_dim:
        print(f"   - Dim {d+1}: {c:.3f}")
    print(f"✅ Best path: dimension {best_dim+1}, mean correlation = {best_corr:.3f}")

     # ⚡ Final reconstruction with the best path
    idx_ref, idx_tar = zip(*best_path)
    idx_ref, idx_tar = np.array(idx_ref), np.array(idx_tar)

    aligned = np.zeros((n_ref, n_dims))
    for d in range(n_dims):
        tar = target_ema[:, d]
        for i in range(n_ref):
            matches = [j for r, j in zip(idx_ref, idx_tar) if r == i]
            if matches:
                aligned[i, d] = np.mean([tar[j] for j in matches])
            else:
                aligned[i, d] = np.nan
        if np.isnan(aligned[:, d]).any():
            valid = ~np.isnan(aligned[:, d])
            aligned[:, d] = np.interp(
                np.arange(n_ref),
                np.flatnonzero(valid),
                aligned[valid, d]
            )

    if return_path:
        # 🔄 reverse the path: (tar → ref) instead of (ref → tar)
        return aligned, np.array([idx_tar, idx_ref]).T
    else:
        return aligned

# -------------------------------
# Preparing the EMA/MRI pairs
# -------------------------------
ema_files = sorted(ema_wav_dir.glob("*.wav"))
mri_files = sorted(mri_wav_dir.glob("*.wav"))

if not ema_files or not mri_files:
    print("❌ No file found in EMA or MRI.")
    sys.exit(0)

nb_pairs = min(len(ema_files), len(mri_files))
print(f"📂 {len(ema_files)} EMA files / {len(mri_files)} MRI files -> {nb_pairs} available pairs")

# Parameter N (1 = single pair for testing, None = all pairs)
N = 1


# if N is not None:
    # pairs = [(ema_files[N-1], mri_files[N-1])]
# else:
    # pairs = list(zip(ema_files[:nb_pairs], mri_files[:nb_pairs]))
###### INVERSION AT THIS LEVEL
if N is not None:
    pairs = [(mri_files[N-1], ema_files[N-1])]
else:
    pairs = list(zip(mri_files[:nb_pairs], ema_files[:nb_pairs]))

# -------------------------------
# Loop over the pairs
# -------------------------------
nofilt = 1

for ref_wav_file, tar_wav_file in pairs:
    # print(f"\n🎵 EMA reference: {ref_wav_file.name}")
    # print(f"🎵 MRI target    : {tar_wav_file.name}")
###### INVERSION AT THIS LEVEL
    print(f"\n🎵 MRI reference: {ref_wav_file.name}")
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

    if nofilt:
        # Simple DTW alignment
        aligned_ema, dtw_path = best_dtw_iterative(ref_ema, tar_ema, return_path=True)
    else:
        # Apply the zero-phase filter to the reference signal
        # ref_ema_filtered = zero_phase_lowpass_filter(ref_ema, cutoff_freq=5, fs=50, order=5)
        ref_ema_filtered = np.sign(ref_ema) * zero_phase_lowpass_filter(ref_ema, cutoff_freq=5, fs=50, order=5) ** 2
        # Apply the zero-phase filter to the target signal
        # tar_ema_filtered = zero_phase_lowpass_filter(tar_ema, cutoff_freq=5, fs=50, order=5)
        tar_ema_filtered = np.sign(tar_ema) * zero_phase_lowpass_filter(tar_ema, cutoff_freq=5, fs=50, order=5) ** 2
        # DTW alignment with the filtered signals
        aligned_ema, dtw_path = best_dtw_iterative(0.5*ref_ema_filtered+0.5*ref_ema, 0.5*tar_ema_filtered+0.5*tar_ema, return_path=True)
        
    # Saving
    fname_ref = ref_wav_file.stem
    fname_tar = tar_wav_file.stem

    np.save(inversion_save_dir / f"{fname_tar}_aligned.npy", aligned_ema)
    pd.DataFrame(aligned_ema).to_csv(inversion_save_dir / f"{fname_tar}_aligned.csv", index=False)
    np.save(inversion_save_dir / f"{fname_tar}_dtw_path.npy", dtw_path)

    print(f"✅ Alignment done for {fname_ref} (ref) and {fname_tar} (tar)")

    # Quick visualization
    n_dims = aligned_ema.shape[1]
    fig, axes = plt.subplots(n_dims, 1, figsize=(12, 2*n_dims), sharex=True)
    for i in range(n_dims):
        
        if nofilt:
            print(f"Correlation Dim {i+1}: {np.corrcoef(ref_ema[:, i], aligned_ema[:, i])[0, 1]}")
            axes[i].plot(ref_ema[:, i], color='black', alpha=0.6, label="Reference" if i == 0 else "")
        else:
            axes[i].plot(ref_ema_filtered[:, i], color='black', alpha=0.6, label="Reference" if i == 0 else "")

        axes[i].plot(aligned_ema[:, i], color='red', alpha=0.7, label="Aligned" if i == 0 else "")
        axes[i].set_ylabel(f"Dim {i+1}")
        if i == 0:
            axes[i].legend()
    axes[-1].set_xlabel("Frames")
    plt.suptitle(f"EMA DTW alignment - {fname_tar}")
    plt.tight_layout()
    plt.show()

print("\n🎯 Processing completed successfully.")
