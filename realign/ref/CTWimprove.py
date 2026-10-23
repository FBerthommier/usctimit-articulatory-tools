# Unified CTW with improvements

# BLOCK 1 > improvement of batch_ctw2video3.py

import numpy as np
from scipy.interpolate import interp1d
import cv2

def apply_ctw_to_video_with_interpolation(vid_file, ref_dec, tar_dec):
    """
    Applies the CTW path to synchronize the reference with the video.
    Returns the frame indices with robust interpolation.
    """
    # Video information
    cap = cv2.VideoCapture(str(vid_file))
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    
    # Get the CTW path
    tar_aligned, path = apply_ctw_path(ref_dec, tar_dec, return_path=True)
    
    idx_ref = path[:, 0]
    idx_tar = path[:, 1]
    
    # 1. Clean the duplicates and keep the first occurrence
    # (or the mean as needed)
    unique_indices, indices = np.unique(idx_ref, return_index=True)
    unique_targets = np.zeros_like(unique_indices, dtype=float)
    
    for i, src_idx in enumerate(unique_indices):
        matches = idx_tar[idx_ref == src_idx]
        unique_targets[i] = np.mean(matches)  # or np.median for more robustness

    # 2. Create the interpolation function
    # Linear extrapolation for the edges
    interp_func = interp1d(unique_indices, unique_targets,
                          kind='linear',
                          bounds_error=False,
                          fill_value=(unique_targets[0], unique_targets[-1]))
    
    # 3. Generate all the reference indices
    all_ref_indices = np.arange(len(ref_dec))
    
    # 4. Interpolate
    frame_positions = interp_func(all_ref_indices)
    
    # 5. Convert to frame indices (integers) with adaptive rounding
    frame_indices = np.round(frame_positions).astype(int)
    
    # 6. Clamp with safety
    frame_indices = np.clip(frame_indices, 0, n_frames - 1)
    
    # 7. Optional: smoothing to avoid abrupt jumps
    if len(frame_indices) > 10:
        from scipy.ndimage import uniform_filter1d
        frame_indices_smoothed = uniform_filter1d(frame_indices.astype(float), 
                                                  size=3, mode='nearest')
        frame_indices = np.round(frame_indices_smoothed).astype(int)
        frame_indices = np.clip(frame_indices, 0, n_frames - 1)
    
    # 8. Validation: check monotonicity (indices must grow)
    if not np.all(np.diff(frame_indices) >= 0):
        print("Warning: non-monotonic indices detected, applying additional smoothing")
        # Force monotonicity
        for i in range(1, len(frame_indices)):
            if frame_indices[i] < frame_indices[i-1]:
                frame_indices[i] = frame_indices[i-1]
    
    cap.release()
    
    return frame_indices, frame_positions, fps

# BLOCK 2 > improvement of comparema5.py

import numpy as np
from scipy.interpolate import interp1d
from scipy import ndimage

def apply_ctw_to_ema_signals(ref_ema, tar_ema, ref_ema_mat, interpolate_nan=True, smooth_result=True):
    """
    Applies the CTW path to align the EMA signals.
    Projects ref_ema_mat onto the tar_ema timeline.
    """
    # Get the CTW path
    _, path_ctw = apply_ctw_path(ref_ema, tar_ema, return_path=True)
    
    source_idx = path_ctw[:, 0]
    target_idx = path_ctw[:, 1]
    
    # Dimensions
    n_target_points = tar_ema.shape[0]
    n_features = ref_ema_mat.shape[1]
    
    # 1. Clean and group the matches
    # Group by target index to avoid loops
    unique_targets = np.unique(target_idx)
    mapping_dict = {}
    
    for t in unique_targets:
        source_matches = source_idx[target_idx == t]
        if len(source_matches) > 0:
            mapping_dict[t] = source_matches
    
    # 2. Initialize the result matrix
    ref_ema_mat_on_tar = np.full((n_target_points, n_features), np.nan)
    
    # 3. Fill with the mean values
    for t, src_matches in mapping_dict.items():
        # Weighted mean or simple mean
        ref_ema_mat_on_tar[t] = np.mean(ref_ema_mat[src_matches.astype(int)], axis=0)
    
    # 4. Interpolate the missing values (NaN)
    if interpolate_nan and np.isnan(ref_ema_mat_on_tar).any():
        ref_ema_mat_on_tar = interpolate_nan_values(ref_ema_mat_on_tar)
    
    # 5. Optional smoothing to reduce alignment noise
    if smooth_result and n_target_points > 5:
        ref_ema_mat_on_tar = smooth_aligned_signal(ref_ema_mat_on_tar)
    
    # 6. Quality validation
    check_alignment_quality(ref_ema_mat_on_tar, path_ctw)
    
    return ref_ema_mat_on_tar, path_ctw

def interpolate_nan_values(signal, method='linear'):
    """
    Interpolates the NaN values in a multi-dimensional signal.
    """
    n_points, n_features = signal.shape
    signal_interp = signal.copy()
    
    for feat in range(n_features):
        column = signal[:, feat]
        nan_mask = np.isnan(column)
        
        if nan_mask.all():
            # All values are NaN, fill with zeros
            signal_interp[:, feat] = 0
        elif nan_mask.any():
            # Interpolate only if some points are NaN
            valid_indices = np.where(~nan_mask)[0]
            valid_values = column[~nan_mask]
            
            if len(valid_indices) > 1:
                # Interpolation
                interp_func = interp1d(valid_indices, valid_values,
                                     kind=method,
                                     bounds_error=False,
                                     fill_value="extrapolate")
                
                all_indices = np.arange(n_points)
                signal_interp[:, feat] = interp_func(all_indices)
            else:
                # A single valid value, fill with this value
                signal_interp[:, feat] = valid_values[0]
    
    return signal_interp

def smooth_aligned_signal(signal, window_size=5):
    """
    Applies smoothing to reduce alignment artifacts.
    """
    from scipy.ndimage import gaussian_filter1d
    
    n_points, n_features = signal.shape
    
    # Choose the kernel size (odd)
    if window_size % 2 == 0:
        window_size += 1
    
    # Apply a gaussian filter on each feature
    signal_smoothed = np.zeros_like(signal)
    
    for feat in range(n_features):
        # Gaussian smoothing with adaptive sigma
        sigma = window_size / 3.0
        signal_smoothed[:, feat] = gaussian_filter1d(signal[:, feat], 
                                                    sigma=sigma,
                                                    mode='nearest')
    
    return signal_smoothed

def check_alignment_quality(aligned_signal, path_ctw, threshold=0.3):
    """
    Checks the alignment quality.
    """
    # 1. Check residual NaNs
    nan_ratio = np.isnan(aligned_signal).sum() / aligned_signal.size
    if nan_ratio > 0.01:  # More than 1% NaN
        print(f"Warning: {nan_ratio*100:.2f}% of NaN values after interpolation")

    # 2. Check the CTW path continuity
    source_idx = path_ctw[:, 0]
    target_idx = path_ctw[:, 1]
    
    # Check if the path is monotone
    if not np.all(np.diff(target_idx) >= 0):
        non_monotonic = np.sum(np.diff(target_idx) < 0)
        print(f"Warning: {non_monotonic} non-monotonic segments in the path")

    # 3. Compute the match density
    unique_targets = np.unique(target_idx)
    coverage = len(unique_targets) / (np.max(target_idx) + 1)
    
    if coverage < threshold:
        print(f"Warning: low temporal coverage ({coverage*100:.1f}%)")
    
    return {
        'nan_ratio': nan_ratio,
        'coverage': coverage,
        'path_length': len(path_ctw)
    }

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

# Sophisticated unified function
import numpy as np
from scipy.interpolate import interp1d
from scipy.ndimage import gaussian_filter1d, uniform_filter1d
import cv2

def apply_ctw_alignment_advanced(ref_signal, tar_signal, ref_data=None,
                                direction='source_to_target',
                                video_file=None,
                                interpolate=True,
                                smooth=False,
                                smooth_window=3,
                                force_monotonic=True,
                                clamp_output=True,
                                return_raw=False):
    """
    Applies the CTW alignment with all the features of the original versions.

    Parameters:
    -----------
    ref_signal : reference signal (for CTW path computation)
    tar_signal : target signal (for CTW path computation)
    ref_data : data to project (required for direction='target_to_source')
    direction : 'source_to_target' or 'target_to_source'
    video_file : path to a video file (for automatic clamp)
    interpolate : interpolate missing values
    smooth : apply smoothing
    smooth_window : smoothing window size
    force_monotonic : force monotonicity for source_to_target
    clamp_output : limit the indices to valid bounds
    return_raw : also return the raw interpolated values

    Returns:
    --------
    Depending on the direction and parameters
    """
    # 1. Get the CTW path
    _, path = apply_ctw_path(ref_signal, tar_signal, return_path=True)
    
    source_idx = path[:, 0]
    target_idx = path[:, 1]
    
    # 2. Handle video bounds if provided
    n_frames = None
    if video_file is not None:
        cap = cv2.VideoCapture(str(video_file))
        n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        cap.release()
    
    if direction == 'source_to_target':
        return apply_source_to_target(source_idx, target_idx, 
                                     len(ref_signal), n_frames,
                                     interpolate, smooth, smooth_window,
                                     force_monotonic, clamp_output, return_raw)
    
    elif direction == 'target_to_source':
        if ref_data is None:
            raise ValueError("ref_data is required for direction='target_to_source'")
        return apply_target_to_source(source_idx, target_idx,
                                     tar_signal, ref_data,
                                     interpolate, smooth, smooth_window)
    
    else:
        raise ValueError(f"Unsupported direction: {direction}")

def apply_source_to_target(source_idx, target_idx, n_source_points, n_frames=None,
                          interpolate=True, smooth=False, smooth_window=3,
                          force_monotonic=True, clamp_output=True, return_raw=False):
    """
    Optimized version of BLOCK 1: source → target
    """
    # 1. Clean and prepare the unique data
    # Remove duplicates keeping the best match
    unique_src, indices = np.unique(source_idx, return_index=True)
    unique_tar = np.zeros_like(unique_src, dtype=float)
    
    # For each unique source, take the median of the matches
    for i, src_val in enumerate(unique_src):
        matches = target_idx[source_idx == src_val]
        unique_tar[i] = np.median(matches)  # Median more robust than mean

    # 2. Interpolation
    if interpolate and len(unique_src) > 1:
        # Create the interpolation function
        interp_func = interp1d(unique_src, unique_tar,
                              kind='linear',
                              bounds_error=False,
                              fill_value=(unique_tar[0], unique_tar[-1]))
        
        # Generate all the source points
        all_src = np.arange(n_source_points)
        mapped_values = interp_func(all_src)
    else:
        # Direct mapping (may have gaps)
        mapped_values = np.zeros(n_source_points)
        for t in range(n_source_points):
            hits = np.where(source_idx == t)[0]
            if len(hits) > 0:
                mapped_values[t] = np.median(target_idx[hits])
            elif t > 0:
                mapped_values[t] = mapped_values[t-1]
    
    # 3. Smoothing
    if smooth and len(mapped_values) > smooth_window:
        if smooth_window % 2 == 0:
            smooth_window += 1
        
        # Adaptive gaussian filter
        sigma = max(0.5, smooth_window / 3.0)
        mapped_values_smoothed = gaussian_filter1d(mapped_values, 
                                                  sigma=sigma,
                                                  mode='nearest')
        mapped_values = mapped_values_smoothed
    
    # 4. Conversion to integer indices
    frame_indices = np.round(mapped_values).astype(int)
    
    # 5. Force monotonicity (for video)
    if force_monotonic:
        for i in range(1, len(frame_indices)):
            if frame_indices[i] < frame_indices[i-1]:
                frame_indices[i] = frame_indices[i-1]
    
    # 6. Clamping to bounds
    if clamp_output:
        if n_frames is not None:
            frame_indices = np.clip(frame_indices, 0, n_frames - 1)
        else:
            # Clamp based on the data
            max_val = np.max(target_idx) if len(target_idx) > 0 else 0
            frame_indices = np.clip(frame_indices, 0, max_val)
    
    # 7. Return
    if return_raw:
        return frame_indices, mapped_values
    return frame_indices

def apply_target_to_source(source_idx, target_idx, tar_signal, ref_data,
                          interpolate=True, smooth=False, smooth_window=3):
    """
    Optimized version of BLOCK 2: target → source
    """
    n_target_points = len(tar_signal) if hasattr(tar_signal, '__len__') else tar_signal.shape[0]
    n_features = ref_data.shape[1]

    # 1. Initialize with NaN to identify the gaps
    aligned_data = np.full((n_target_points, n_features), np.nan)
    
    # 2. Use a dictionary for fast access
    # Pre-compute the matches
    from collections import defaultdict
    target_to_sources = defaultdict(list)
    
    for src, tgt in zip(source_idx, target_idx):
        target_to_sources[int(tgt)].append(int(src))
    
    # 3. Fill with the means (vectorized when possible)
    valid_targets = list(target_to_sources.keys())
    valid_targets.sort()
    
    for t in valid_targets:
        if t < n_target_points:
            src_indices = target_to_sources[t]
            if src_indices:
                # Avoid out-of-bounds indices
                valid_src = [s for s in src_indices if s < len(ref_data)]
                if valid_src:
                    aligned_data[t] = np.mean(ref_data[valid_src], axis=0)
    
    # 4. Interpolate the NaNs
    if interpolate and np.isnan(aligned_data).any():
        aligned_data = interpolate_nan_matrix(aligned_data)
    
    # 5. Optional smoothing
    if smooth and n_target_points > smooth_window:
        aligned_data = smooth_ema_signal(aligned_data, smooth_window)
    
    return aligned_data

def interpolate_nan_matrix(matrix, method='linear'):
    """
    Efficient interpolation of a matrix with NaN.
    """
    n_points, n_features = matrix.shape
    result = matrix.copy()
    
    for feat in range(n_features):
        col = matrix[:, feat]
        nan_mask = np.isnan(col)
        
        if nan_mask.any() and not nan_mask.all():
            valid_idx = np.where(~nan_mask)[0]
            valid_vals = col[~nan_mask]
            
            if len(valid_idx) > 1:
                # Interpolation
                interp_func = interp1d(valid_idx, valid_vals,
                                     kind=method,
                                     bounds_error=False,
                                     fill_value=(valid_vals[0], valid_vals[-1]))
                
                result[:, feat] = interp_func(np.arange(n_points))
            elif len(valid_idx) == 1:
                # A single value, fill with this value
                result[:, feat] = valid_vals[0]
    
    return result

def smooth_ema_signal(signal, window_size=5):
    """
    Adaptive smoothing for EMA signals.
    """
    if window_size % 2 == 0:
        window_size += 1
    
    n_points, n_features = signal.shape
    smoothed = np.zeros_like(signal)
    
    for feat in range(n_features):
        # Median filter to preserve edges
        from scipy.signal import medfilt
        smoothed[:, feat] = medfilt(signal[:, feat], kernel_size=window_size)
    
    return smoothed

# Specialized function for the video (keeping all the features)
def apply_ctw_to_video_unified(vid_file, ref_dec, tar_dec, **kwargs):
    """
    Unified version for video synchronization.
    """
    # Call the main function
    frame_indices = apply_ctw_alignment_advanced(
        ref_signal=ref_dec,
        tar_signal=tar_dec,
        direction='source_to_target',
        video_file=vid_file,
        force_monotonic=True,
        clamp_output=True,
        smooth=True,
        smooth_window=5,
        **kwargs
    )
    
    # Additional video information if needed
    cap = cv2.VideoCapture(str(vid_file))
    fps = cap.get(cv2.CAP_PROP_FPS)
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    
    return {
        'frame_indices': frame_indices,
        'fps': fps,
        'n_frames': n_frames,
        'video_duration': n_frames / fps if fps > 0 else 0
    }