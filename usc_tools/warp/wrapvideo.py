import cv2
import numpy as np
import os, sys, tempfile, traceback
import faulthandler  # native-crash (SIGABRT) diagnostics on Linux CI
faulthandler.enable()
import librosa
from scipy.spatial.distance import cdist
from scipy.interpolate import interp1d
from scipy.ndimage import gaussian_filter1d
import shutil
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

SR = 22050
CHROMA_HOP = 512
SMOOTH_SIGMA = 9

def plot_dtw_matrix(dist_matrix, path, output_path, chroma_src=None, chroma_ref=None):
    """Display a detailed visualization of the DTW alignment"""
    plt.figure(figsize=(16, 12))
    gs = plt.GridSpec(3, 2, width_ratios=[1, 0.05], height_ratios=[1, 1, 1])

    # 1. Cost matrix with path
    ax1 = plt.subplot(gs[0, 0])
    norm = mcolors.PowerNorm(gamma=0.5, vmin=dist_matrix.min(), vmax=dist_matrix.max())
    im = ax1.imshow(dist_matrix.T, origin='lower', aspect='auto', cmap='viridis', norm=norm)

    if len(path) > 0:
        ax1.plot(path[:, 0], path[:, 1], 'r-', linewidth=1.2, alpha=0.7)

    ax1.set_title('DTW cost matrix with optimal path')
    ax1.set_xlabel('Source frames')
    ax1.set_ylabel('Reference frames')

    # Color bar
    cax = plt.subplot(gs[0, 1])
    plt.colorbar(im, cax=cax)

    # 2. Aligned chromagrams (if available)
    if chroma_src is not None and chroma_ref is not None:
        # Source chromagram
        ax2 = plt.subplot(gs[1, 0])
        ax2.imshow(chroma_src.T, aspect='auto', origin='lower', cmap='magma')
        ax2.set_title('Source chromagram')
        ax2.set_ylabel('Notes')
        ax2.set_xlim(0, len(chroma_src))

        # Reference chromagram
        ax3 = plt.subplot(gs[2, 0])
        ax3.imshow(chroma_ref.T, aspect='auto', origin='lower', cmap='magma')
        ax3.set_title('Reference chromagram')
        ax3.set_xlabel('Frames')
        ax3.set_ylabel('Notes')
        ax3.set_xlim(0, len(chroma_ref))

        # Add alignment lines
        if len(path) > 0:
            for i, j in path[::max(1, len(path)//100)]:  # One point out of 100
                ax2.axvline(x=i, color='cyan', alpha=0.1, linewidth=0.5)
                ax3.axvline(x=j, color='cyan', alpha=0.1, linewidth=0.5)

    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"DTW visualization saved to {output_path}")

def plot_time_mapping(time_map, output_path, fps_out):
    """Display the time mapping curve"""
    plt.figure(figsize=(12, 8))

    # Output times (reference)
    out_times = np.arange(len(time_map)) / fps_out

    # Mapping curve
    plt.plot(out_times, time_map, 'b-', linewidth=2, label='Time mapping')

    # Ideal curve
    max_time = max(time_map.max(), out_times.max())
    plt.plot([0, max_time], [0, max_time], 'g--', alpha=0.7, label='Linear time')

    plt.title('Source -> reference time mapping')
    plt.xlabel('Reference time (s)')
    plt.ylabel('Source time (s)')
    plt.legend()
    plt.grid(alpha=0.3)

    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Time mapping plot saved to {output_path}")


def extract_audio(input_video, output_wav):
    """ffmpeg direct (moviepy 1.0.3 corrupts the heap on Linux CI).

    Tries the PATH ffmpeg, then the imageio-ffmpeg bundled binary (the
    two builds differ in demuxing tolerance for the rawvideo+bgr24 AVIs
    of the corpus). Returns True on success, False when no build could
    demux an audio stream (caller decides the fallback)."""
    import subprocess
    from common.usc import find_ffmpeg
    exes = [find_ffmpeg()]
    try:
        import imageio_ffmpeg
        exes.append(imageio_ffmpeg.get_ffmpeg_exe())
    except Exception:
        pass
    for exe in exes:
        proc = subprocess.run([exe, "-y", "-v", "error",
                               "-i", input_video, "-vn",
                               "-ar", str(SR), "-ac", "1",
                               "-c:a", "pcm_s16le", output_wav])
        if proc.returncode == 0:
            return True
    return False

def compute_chroma(path):
    y, _ = librosa.load(path, sr=SR)
    chroma = librosa.feature.chroma_stft(y=y, sr=SR, hop_length=CHROMA_HOP)
    chroma /= (chroma.max(axis=0, keepdims=True) + 1e-8)
    return chroma.T

def smooth_dtw2(path, sigma):
    x = gaussian_filter1d(path[:, 0].astype(float), sigma=sigma)
    y = gaussian_filter1d(path[:, 1].astype(float), sigma=sigma)
    return np.column_stack([x, y])

def smooth_dtw(path, sigma, ref_silence_mask=None):
    """Adaptive smoothing preserving silent regions"""
    if ref_silence_mask is None or sigma == 0:
        return path

    # Identify the start/end indices of the silences
    silence_edges = []
    for i in range(1, len(ref_silence_mask)):
        if ref_silence_mask[i] != ref_silence_mask[i-1]:
            silence_edges.append(i)

    # Apply adaptive smoothing
    x = path[:, 0].astype(float)
    y = path[:, 1].astype(float)

    # Light global smoothing
    x_smooth = gaussian_filter1d(x, sigma=max(1, sigma//2))
    y_smooth = gaussian_filter1d(y, sigma=max(1, sigma//2))

    # Reinforce the regions around the silences
    for edge in silence_edges:
        edge_idx = np.argmin(np.abs(y - edge))
        start = max(0, edge_idx - 10)
        end = min(len(x), edge_idx + 10)
        x_smooth[start:end] = x[start:end]
        y_smooth[start:end] = y[start:end]

    return np.column_stack([x_smooth, y_smooth])

def create_time_map2(dtw_path, fps_out):
    try:
        hop_sec = CHROMA_HOP / SR
        ref_sec = dtw_path[:, 1] * hop_sec
        src_sec = dtw_path[:, 0] * hop_sec

        # Check for duplicates
        if len(ref_sec) != len(np.unique(ref_sec)):
            _, unique_idx = np.unique(ref_sec, return_index=True)
            ref_sec = ref_sec[unique_idx]
            src_sec = src_sec[unique_idx]

        # Check the ordering
        if not np.all(ref_sec[:-1] <= ref_sec[1:]):
            sorted_idx = np.argsort(ref_sec)
            ref_sec = ref_sec[sorted_idx]
            src_sec = src_sec[sorted_idx]

        # Interpolation
        f = interp1d(
            ref_sec,
            src_sec,
            kind='linear',
            bounds_error=False,
            fill_value=(src_sec[0], src_sec[-1]))

        out_dur = ref_sec[-1]
        n_out = int(np.round(out_dur * fps_out))
        out_times = np.arange(n_out) / fps_out
        in_times = f(out_times)

        return np.clip(in_times, 0, src_sec[-1])

    except Exception as e:
        print(f"Error in create_time_map: {str(e)}")
        # Fallback solution
        duration = ref_sec[-1] if len(ref_sec) > 0 else 10.0
        n_out = int(np.round(duration * fps_out))
        return np.linspace(0, duration, n_out)

# def create_time_map(dtw_path, fps_in, fps_out):
    # hop_sec = CHROMA_HOP / SR
    # ref_sec = dtw_path[:, 1] * hop_sec
    # src_sec = dtw_path[:, 0] * hop_sec
    # f = interp1d(ref_sec, src_sec, kind='linear',
                 # bounds_error=False, fill_value=(src_sec[0], src_sec[-1]))
    # out_dur = ref_sec[-1]
    # n_out = int(np.round(out_dur * fps_out))
    # out_times = np.arange(n_out) / fps_out
    # in_times = f(out_times)
    # return in_times

def warp_video_opencv2(input_video, time_map, output_path, ref_audio=None, target_fps=30):
    cap = cv2.VideoCapture(input_video)
    fps_in = cap.get(cv2.CAP_PROP_FPS)
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = n_frames / fps_in

    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)
    cap.release()

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    h, w, _ = frames[0].shape
    out = cv2.VideoWriter(output_path, fourcc, target_fps, (w, h))

    src_times = np.linspace(0, duration, n_frames)
    time_map = np.clip(time_map, 0, duration)

    for idx, t in enumerate(time_map):
        if t >= duration:
            frame = frames[-1]
        else:
            idx_left = np.searchsorted(src_times, t) - 1
            idx_right = min(idx_left + 1, n_frames -1)

            t_left = src_times[max(idx_left,0)]
            t_right = src_times[min(idx_right, n_frames -1)]

            if t_right == t_left:
                alpha = 0
            else:
                alpha = (t - t_left) / (t_right - t_left)

            frame = cv2.addWeighted(frames[idx_left], 1 - alpha, frames[idx_right], alpha, 0)

        out.write(frame)

    out.release()

    if ref_audio:
        video_no_audio = output_path
        final_output = output_path.replace('.mp4', '_with_audio.mp4')

        # mux via ffmpeg directly (same doctrine as warp_video_opencv):
        # moviepy write_videofile is broken (decorator 5.x / heap crash)
        import subprocess
        from common.usc import find_ffmpeg
        cmd = [find_ffmpeg(), "-y", "-v", "error",
               "-i", video_no_audio, "-i", ref_audio,
               "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
               "-c:a", "aac", "-b:a", "192k", "-shortest", final_output]
        subprocess.run(cmd, check=True)

        # Delete the temporary file without audio
        if os.path.exists(video_no_audio):
            os.remove(video_no_audio)

        return final_output
    return output_path

# =====================================================================
# PARAMETERS TO TUNE TO IMPROVE THE RESULTS
# =====================================================================

# Audio parameters
SR = 22050                     # Sampling rate (can be raised to 44100 for more precision)
HOP_LENGTH = 256               # Lower it to increase temporal resolution (256, 128, 512)
N_FFT = 2048                   # FFT size (1024, 2048, 4096)

# MFCC parameters
N_MFCC = 20                    # Number of coefficients (13-40). Increase for more detail
USE_DELTAS = True              # Include the first and second derivatives
USE_DELTA_DELTAS = True        # Include the second derivatives
N_MELS = 64                    # Number of Mel bands (32-128)

# DTW parameters
DTW_METRIC = 'euclidean'       # Distance metric ('euclidean', 'cosine', 'mahalanobis')
DTW_STEP_PATTERN = 'symmetric2'# Path model ('symmetric1', 'symmetric2', 'asymmetric')
DTW_WINDOW = 50                # Window constraint for DTW (None to disable)

# Smoothing parameters
SMOOTH_SIGMA = 15              # Gaussian smoothing strength (0-30). Increase for more smoothness

# Video parameters
INTERPOLATION = 'cubic'        # Interpolation method ('linear', 'quadratic', 'cubic')
WARP_METHOD = 'opencv'         # Video warp method ('opencv', 'moviepy')

# =====================================================================
# FUNCTIONS UPDATED TO TAKE THE PARAMETERS INTO ACCOUNT
# =====================================================================

def compute_mfcc(path):
    y, _ = librosa.load(path, sr=SR)

    # Extract the base MFCCs
    mfcc = librosa.feature.mfcc(
        y=y,
        sr=SR,
        n_mfcc=N_MFCC,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        n_mels=N_MELS
    )

    features = [mfcc]

    # Add the derivatives if enabled
    if USE_DELTAS:
        delta1 = librosa.feature.delta(mfcc, order=1)
        features.append(delta1)

    if USE_DELTA_DELTAS:
        delta2 = librosa.feature.delta(mfcc, order=2)
        features.append(delta2)

    # Combine the features
    features = np.vstack(features) if len(features) > 1 else mfcc
    features = features.T

    # Robust normalization
    features = (features - np.mean(features, axis=0)) / (np.std(features, axis=0) + 1e-8)
    return features

def detect_silence2(audio_path, top_db=25, hop_length=HOP_LENGTH):
    """Detect the silent periods in the audio"""
    y, sr = librosa.load(audio_path, sr=SR)
    intervals = librosa.effects.split(y, top_db=top_db, hop_length=hop_length)

    # Create a silence mask (1=silence, 0=sound)
    mask = np.ones(len(y))
    for start, end in intervals:
        mask[start:end] = 0

    # Reduce the resolution to the MFCC frame level
    frame_mask = []
    for i in range(0, len(y), hop_length):
        frame_slice = mask[i:i+hop_length]
        frame_mask.append(np.mean(frame_slice) > 0.5)

    return np.array(frame_mask)

def adjust_mask(mask, target_length):
    """Precisely adjust a mask to the target length"""
    current_length = len(mask)
    if current_length == target_length:
        return mask

    # Precise interpolation preserving transitions
    x_old = np.linspace(0, 1, current_length)
    x_new = np.linspace(0, 1, target_length)

    # Use linear interpolation for binary masks
    f = interp1d(x_old, mask.astype(float), kind='linear')
    adjusted = f(x_new) > 0.5

    return adjusted

def find_silence_segments(mask):
    """Identify the continuous silent segments with their duration"""
    segments = []
    in_silence = False
    start_idx = 0

    for i, is_silent in enumerate(mask):
        if is_silent and not in_silence:
            start_idx = i
            in_silence = True
        elif not is_silent and in_silence:
            duration = i - start_idx
            segments.append((start_idx, i-1, duration))
            in_silence = False

    if in_silence:
        duration = len(mask) - start_idx
        segments.append((start_idx, len(mask)-1, duration))

    return segments

def detect_silence(audio_path, top_db=25, hop_length=512, n_fft=2048, min_duration=0.1):
    """Robust detection with filtering of short silences"""
    y, sr = librosa.load(audio_path, sr=SR)

    # Compute the energy
    S = np.abs(librosa.stft(y, n_fft=n_fft, hop_length=hop_length))
    rms = librosa.feature.rms(S=S)

    # Energy-based detection
    min_rms = np.percentile(rms, 10)
    silence_threshold = min_rms * (10 ** (top_db / 20))
    raw_mask = (rms < silence_threshold)[0]

    # Filter out the short silences
    min_frames = int(min_duration * SR / hop_length)
    filtered_mask = np.zeros_like(raw_mask)

    i = 0
    while i < len(raw_mask):
        if raw_mask[i]:
            j = i
            while j < len(raw_mask) and raw_mask[j]:
                j += 1
            if (j - i) >= min_frames:
                filtered_mask[i:j] = True
            i = j
        else:
            i += 1

    return filtered_mask

def dtw_path2(x, y, silence_weight=3.0, ref_silence_mask=None):
    """DTW with weighting of silent regions"""
    dist = cdist(x, y, metric=DTW_METRIC)

    # Apply the weight to the silent regions
    if ref_silence_mask is not None:
        # Create a weight matrix
        weights = np.ones_like(dist)
        for j in range(len(ref_silence_mask)):
            if ref_silence_mask[j]:
                weights[:, j] = silence_weight
        dist *= weights

    # Initialize the accumulation matrix
    N, M = dist.shape
    acc = np.full((N+1, M+1), np.inf)
    acc[0, 0] = 0

    # Fill the matrix with windowing
    for i in range(1, N+1):
        j_min = max(1, i - DTW_WINDOW) if DTW_WINDOW else 1
        j_max = min(M, i + DTW_WINDOW) if DTW_WINDOW else M

        for j in range(j_min, j_max+1):
            cost = dist[i-1, j-1]

            if DTW_STEP_PATTERN == 'symmetric2':
                min_prev = min(acc[i-1, j-1], acc[i-1, j], acc[i, j-1])
            elif DTW_STEP_PATTERN == 'asymmetric':
                min_prev = min(acc[i-1, j-1], acc[i-1, j])
            else:  # symmetric1
                min_prev = min(acc[i-1, j-1], acc[i, j-1], acc[i-1, j])

            acc[i, j] = cost + min_prev

    # Backtracking
    path = []
    i, j = N, M
    while i > 0 and j > 0:
        path.append((i-1, j-1))

        if DTW_STEP_PATTERN == 'symmetric2':
            dirs = [acc[i-1, j-1], acc[i-1, j], acc[i, j-1]]
        elif DTW_STEP_PATTERN == 'asymmetric':
            dirs = [acc[i-1, j-1], acc[i-1, j], np.inf]
        else:
            dirs = [acc[i-1, j-1], acc[i, j-1], acc[i-1, j]]

        min_idx = np.argmin(dirs)

        if min_idx == 0:
            i -= 1
            j -= 1
        elif min_idx == 1:
            if DTW_STEP_PATTERN == 'asymmetric':
                i -= 1
            else:
                j -= 1
        else:
            i -= 1

    path.reverse()
    return np.array(path), dist

def dtw_path(x, y, silence_params, ref_silence_mask=None, src_silence_mask=None):
    """DTW with reinforced silence weighting and penalty for mismatches"""
    dist = cdist(x, y, metric=DTW_METRIC)

    if ref_silence_mask is not None and src_silence_mask is not None:
        # Check and adjust the dimensions
        if len(ref_silence_mask) != dist.shape[1]:
            ref_silence_mask = adjust_mask(ref_silence_mask, dist.shape[1])
        if len(src_silence_mask) != dist.shape[0]:
            src_silence_mask = adjust_mask(src_silence_mask, dist.shape[0])

        # Create the penalty matrix
        penalty_matrix = np.ones_like(dist)

        # 1. Reinforce the matching silent regions
        for j in range(dist.shape[1]):
            if ref_silence_mask[j]:
                # Strong weight for aligned silences
                penalty_matrix[:, j] = silence_params['MATCHED_WEIGHT']

        # 2. Penalize silence/speech mismatches
        for i in range(dist.shape[0]):
            for j in range(dist.shape[1]):
                if ref_silence_mask[j] and not src_silence_mask[i]:
                    # Very strong penalty if reference silence vs source speech
                    penalty_matrix[i, j] = silence_params['MISMATCH_PENALTY']
                elif not ref_silence_mask[j] and src_silence_mask[i]:
                    # Penalty if reference speech vs source silence
                    penalty_matrix[i, j] = silence_params['MISMATCH_PENALTY'] * 0.5

        # 3. Apply the penalties
        dist *= penalty_matrix

        # 4. Bonus for long silences
        silence_segments = find_silence_segments(ref_silence_mask)
        for start, end, duration in silence_segments:
            if duration > silence_params['LONG_SILENCE_THRESHOLD']:
                for j in range(start, end+1):
                    penalty_matrix[:, j] *= silence_params['LONG_SILENCE_BONUS']

    return dist

def standard_dtw_path(dist_matrix):
    """Standard DTW optimized for large matrices"""
    N, M = dist_matrix.shape
    acc = np.full((N+1, M+1), np.inf)
    acc[0, 0] = 0

    # Fill the matrix
    for i in range(1, N+1):
        for j in range(1, M+1):
            cost = dist_matrix[i-1, j-1]
            acc[i, j] = cost + min(acc[i-1, j], acc[i, j-1], acc[i-1, j-1])

    # Backtracking
    path = []
    i, j = N, M
    while i > 0 and j > 0:
        path.append((i-1, j-1))
        if i == 1:
            j -= 1
        elif j == 1:
            i -= 1
        else:
            idx = np.argmin([acc[i-1, j-1], acc[i-1, j], acc[i, j-1]])
            if idx == 0: i -= 1; j -= 1
            elif idx == 1: i -= 1
            else: j -= 1

    path.reverse()
    return np.array(path)

def create_time_map3(dtw_path, fps_out):
    hop_sec = HOP_LENGTH / SR
    ref_sec = dtw_path[:, 1] * hop_sec
    src_sec = dtw_path[:, 0] * hop_sec

    # Deduplicate and sort
    sorted_idx = np.argsort(ref_sec)
    ref_sec = ref_sec[sorted_idx]
    src_sec = src_sec[sorted_idx]

    # Interpolation with handling of unique values
    _, unique_idx = np.unique(ref_sec, return_index=True)
    ref_sec = ref_sec[unique_idx]
    src_sec = src_sec[unique_idx]

    # Choose the interpolation method
    kind = INTERPOLATION if len(ref_sec) > 3 else 'linear'

    f = interp1d(
        ref_sec,
        src_sec,
        kind=kind,
        bounds_error=False,
        fill_value="extrapolate"
    )

    out_dur = ref_sec[-1]
    n_out = int(np.round(out_dur * fps_out))
    out_times = np.arange(n_out) / fps_out
    in_times = f(out_times)

    return np.clip(in_times, 0, src_sec[-1])

def create_time_map(dtw_path, fps_out):
    """Create a robust time map with error handling"""
    try:
        hop_sec = HOP_LENGTH / SR

        # Check the validity of the DTW path
        if len(dtw_path) < 2:
            raise ValueError("DTW path too short for interpolation")

        ref_sec = dtw_path[:, 1] * hop_sec
        src_sec = dtw_path[:, 0] * hop_sec

        # Check and fix the chronological ordering
        if not np.all(np.diff(ref_sec) >= 0):
            sorted_idx = np.argsort(ref_sec)
            ref_sec = ref_sec[sorted_idx]
            src_sec = src_sec[sorted_idx]

        # Remove duplicates
        _, unique_idx = np.unique(ref_sec, return_index=True)
        ref_sec = ref_sec[unique_idx]
        src_sec = src_sec[unique_idx]

        # Check again after processing
        if len(ref_sec) < 2:
            raise ValueError("Not enough unique points after processing")

        # Create the interpolation function
        interp_func = interp1d(
            ref_sec,
            src_sec,
            kind='linear',
            bounds_error=False,
            fill_value=(src_sec[0], src_sec[-1]))

        # Compute the total duration based on the reference audio
        out_dur = ref_sec[-1]
        n_out = int(np.ceil(out_dur * fps_out))  # Use ceil to cover the whole duration

        # Create the output time points
        out_times = np.linspace(0, out_dur, n_out)
        in_times = interp_func(out_times)

        # Debug logging
        print(f"Reference duration: {out_dur:.2f}s, Output frames: {n_out}")
        print(f"Source time min: {min(in_times):.2f}s, max: {max(in_times):.2f}s")

        return in_times

    except Exception as e:
        print(f"Error in create_time_map: {e}")
        # Fallback solution: linear mapping
        duration = 10.0  # Default duration
        return np.linspace(0, duration, int(duration * fps_out))

def warp_video_opencv(input_video, time_map, output_path, ref_audio=None, target_fps=30):
    """Improved video warping function with logging"""
    cap = cv2.VideoCapture(input_video)
    if not cap.isOpened():
        raise IOError(f"Cannot open the video: {input_video}")

    fps_in = cap.get(cv2.CAP_PROP_FPS)
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    print(f"Source video: {n_frames} frames, {fps_in:.2f} FPS, {width}x{height}")
    print(f"Time_map: {len(time_map)} points, estimated duration: {len(time_map)/target_fps:.2f}s")

    # The with-audio corpus AVIs (rawvideo + PCM audio) crash OpenCV's
    # ffmpeg demuxer on Linux inside cap.read() (glibc heap corruption) —
    # even through a stream copy, so re-encode into a clean MP4/H.264 and
    # read from that (same doctrine as the corpus: avi_25Hz in,
    # avi_withaudio never fed to a renderer). Falls back to the direct
    # read when ffmpeg is unavailable.
    tmp_vid = None
    try:
        import subprocess
        from common.usc import find_ffmpeg
        fd, tmp_vid = tempfile.mkstemp(suffix=".mp4")
        os.close(fd)
        proc = subprocess.run([find_ffmpeg(), "-y", "-v", "error",
                               "-i", input_video, "-an",
                               "-c:v", "libx264", "-pix_fmt", "yuv420p",
                               tmp_vid])
        if proc.returncode == 0 and os.path.getsize(tmp_vid) > 0:
            cap.release()
            cap = cv2.VideoCapture(tmp_vid)
        else:
            os.remove(tmp_vid)
            tmp_vid = None
    except Exception as exc:
        print(f"Video-only pre-copy skipped ({exc}); reading directly")
        if tmp_vid and os.path.exists(tmp_vid):
            os.remove(tmp_vid)
            tmp_vid = None

    try:
        # Read all the frames
        frames = []
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frames.append(frame)
        cap.release()
    finally:
        if tmp_vid and os.path.exists(tmp_vid):
            os.remove(tmp_vid)

    if not frames:
        raise ValueError("No frame read from the source video")

    # Create the output writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, target_fps, (width, height))

    if not out.isOpened():
        raise IOError(f"Cannot create: {output_path}")

    # Compute the source times
    duration = len(frames) / fps_in
    src_times = np.linspace(0, duration, len(frames))

    # Frame-by-frame warping
    for i, t in enumerate(time_map):
        # Bounds check
        t = max(0, min(t, duration - 0.001))

        # Find the adjacent frames
        idx = np.searchsorted(src_times, t)
        idx_left = max(0, min(idx - 1, len(frames) - 1))
        idx_right = max(0, min(idx, len(frames) - 1))

        # Special cases at the boundaries
        if idx_left == idx_right:
            frame = frames[idx_left]
        else:
            # Linear interpolation
            t_left = src_times[idx_left]
            t_right = src_times[idx_right]
            alpha = (t - t_left) / (t_right - t_left)
            frame = cv2.addWeighted(frames[idx_left], 1 - alpha, frames[idx_right], alpha, 0)

        out.write(frame)

        # Periodic logging
        if i % 100 == 0:
            print(f"Frame {i}/{len(time_map)}: t={t:.2f}s, frame={idx_left}-{idx_right}")

    out.release()
    print(f"Warped video saved: {output_path}")

    # Add the audio if needed
    if ref_audio:
        final_output = output_path.replace('.mp4', '_with_audio.mp4')
        print(f"Adding the audio: {ref_audio}")
        # mux via ffmpeg directly: moviepy 1.0.3 write_videofile loses the
        # fps argument under Python 3.14 / decorator 5.x
        # ("must be real number, not NoneType"), same fix as video_ema_irm
        import subprocess
        from common.usc import find_ffmpeg
        cmd = [find_ffmpeg(), "-y", "-v", "error",
               "-i", output_path, "-i", ref_audio,
               "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
               "-c:a", "aac", "-b:a", "192k", "-ar", "44100", "-ac", "2",
               "-r", "%.2f" % target_fps, "-shortest", final_output]
        subprocess.run(cmd, check=True)
        return final_output

    return output_path


# =====================================================================
# EXAMPLE OF CONFIGURATION OPTIMIZED FOR DIFFERENT CASES
# =====================================================================

# SILENCE_CONFIG = {
    # 'SILENCE_THRESHOLD': 30,      # dB (lower = more sensitive)
    # 'SILENCE_WEIGHT': 5.0,        # Weighting factor
    # 'MIN_SILENCE_DURATION': 0.1   # Minimum duration to consider a silence (seconds)
# }
SILENCE_CONFIG = {
    'MATCHED_WEIGHT': 0.1,          # Strong weight for aligned silences
    'MISMATCH_PENALTY': 100.0,      # Huge penalty for mismatches
    'LONG_SILENCE_BONUS': 0.05,     # Extra bonus for long silences
    'LONG_SILENCE_THRESHOLD': 20,   # Number of frames for a "long" silence (~1s)
    'TOP_DB': 25,                   # Silence detection threshold
    'MIN_SILENCE_DURATION': 0.1     # Minimum duration (s)
}

def get_optimized_config(scenario):
    """Return a configuration optimized for different cases"""
    configs = {
        'default': {
            'SR': 22050,
            'HOP_LENGTH': 256,
            'N_MFCC': 20,
            'USE_DELTAS': True,
            'USE_DELTA_DELTAS': True,
            'DTW_METRIC': 'euclidean',
            'DTW_STEP_PATTERN': 'symmetric2',
            'SMOOTH_SIGMA': 10,
            'INTERPOLATION': 'cubic'
        },
        'high_precision': {
            'SR': 44100,
            'HOP_LENGTH': 128,
            'N_MFCC': 30,
            'N_MELS': 128,
            'DTW_WINDOW': 100,
            'SMOOTH_SIGMA': 5,
            'INTERPOLATION': 'cubic'
        },
        'fast_processing': {
            'HOP_LENGTH': 512,
            'N_MFCC': 13,
            'USE_DELTAS': False,
            'USE_DELTA_DELTAS': False,
            'DTW_WINDOW': 30,
            'SMOOTH_SIGMA': 20,
            'INTERPOLATION': 'linear'
        },
        'noisy_audio': {
            'N_MFCC': 40,
            'N_MELS': 128,
            'DTW_METRIC': 'cosine',
            'SMOOTH_SIGMA': 25,
            'DTW_WINDOW': 80
        },
        'silence_sensitive': {
            'SILENCE_THRESHOLD': 20.0,
            'SILENCE_WEIGHT': 1.0,
            'MIN_SILENCE_DURATION': 1.0
        },
        'strong_silence': {
            'MATCHED_WEIGHT': 8.0,          # Strong weight for aligned silences
            'MISMATCH_PENALTY': 5.0,        # Huge penalty for mismatches
            'LONG_SILENCE_BONUS': 0.5,      # Extra bonus for long silences
            'LONG_SILENCE_THRESHOLD': 50,   # Number of frames for a "long" silence (~1s)
            'TOP_DB': 25,                   # Silence detection threshold
            'MIN_SILENCE_DURATION': 0.5     # Minimum duration (s)
        }
    }
    return configs.get(scenario, configs['default'])

# Use in main():
def main():
    # Load an optimized configuration
    # config = get_optimized_config('high_precision')
    # config['DTW_STEP_PATTERN'] = 'asymmetric'  # For videos longer than the audio
    # config['INTERPOLATION'] = 'quadratic'      # More precise interpolation

    # config = get_optimized_config('noisy_audio')
    # config['N_MFCC'] = 40       # More features to better resist noise
    # config['DTW_WINDOW'] = 200  # Wide window to avoid false alignments
    # config = get_optimized_config('silence_sensitive')
    # Load the silence configuration
    config = get_optimized_config('strong_silence')

    # Apply the configuration
    # global SR, HOP_LENGTH, N_MFCC, USE_DELTAS, USE_DELTA_DELTAS
    # global DTW_METRIC, DTW_STEP_PATTERN, DTW_WINDOW, SMOOTH_SIGMA, INTERPOLATION

    # SR = config.get('SR', SR)
    # HOP_LENGTH = config.get('HOP_LENGTH', HOP_LENGTH)
    # N_MFCC = config.get('N_MFCC', N_MFCC)
    # USE_DELTAS = config.get('USE_DELTAS', USE_DELTAS)
    # USE_DELTA_DELTAS = config.get('USE_DELTA_DELTAS', USE_DELTA_DELTAS)
    # DTW_METRIC = config.get('DTW_METRIC', DTW_METRIC)
    # DTW_STEP_PATTERN = config.get('DTW_STEP_PATTERN', DTW_STEP_PATTERN)
    # DTW_WINDOW = config.get('DTW_WINDOW', DTW_WINDOW)
    # SMOOTH_SIGMA = config.get('SMOOTH_SIGMA', SMOOTH_SIGMA)
    # INTERPOLATION = config.get('INTERPOLATION', INTERPOLATION)

    # Paths with verification (configurable via CLI)
    import argparse
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from common.usc import outputs_dir

    _p = argparse.ArgumentParser(
        description="Time warping of an MRI video onto a reference audio (MFCC DTW).")
    _p.add_argument("--input-video", default=None, help="Input video (with audio)")
    _p.add_argument("--ref-audio", default=None, help="Reference audio (.wav)")
    _p.add_argument("--output-video", default=None, help="Output warped video (.avi)")
    _p.add_argument("--fps-out", type=float, default=23.18)
    _p.add_argument("--no-open", action="store_true", help="Do not open the media player at the end")
    _a, _ = _p.parse_known_args()

    base_dir = outputs_dir() / "ema2polar"
    base_dir.mkdir(parents=True, exist_ok=True)
    # input_video = usc_dir('mri_avi_audio') / 'usctimit_mri_f1_221_225_withaudio.avi'
    input_video = _a.input_video or os.path.join(base_dir, 'final_with_audio.mp4')
    ref_audio = _a.ref_audio or os.path.join(base_dir, 'slow_audio.wav')
    output_video = _a.output_video or os.path.join(base_dir, 'testvideowarp.avi')
    fps_out = _a.fps_out


    # Path checks
    if not os.path.exists(input_video):
        print(f"ERROR: Video file not found: {input_video}")
        sys.exit(1)

    if not os.path.exists(ref_audio):
        print(f"ERROR: Audio file not found: {ref_audio}")
        sys.exit(1)

    try:
        # manual temp dir + tolerant cleanup: on Windows moviepy/ffmpeg may
        # still hold a handle on the intermediate mp4 when the with-block
        # exits, which would crash TemporaryDirectory cleanup
        tmp_dir = tempfile.mkdtemp()
        print(f"Temporary directory: {tmp_dir}")
        try:

            # Audio extraction
            src_wav = os.path.join(tmp_dir, "src.wav")
            if not extract_audio(input_video, src_wav):
                print("WARNING: no audio stream could be demuxed from the "
                      "input video (ffmpeg build tolerance); using the "
                      "reference audio as the source track")
                shutil.copyfile(ref_audio, src_wav)
            print("Audio extracted")

            # chroma_src = compute_chroma(src_wav)
            # chroma_ref = compute_chroma(ref_audio)
            # # Compute the features
            mfcc_src = compute_mfcc(src_wav)
            mfcc_ref = compute_mfcc(ref_audio)
            print(f"Source MFCC: {mfcc_src.shape}, reference: {mfcc_ref.shape}")

            # Detect the silences in both audios
            ref_silence_mask = detect_silence(
                ref_audio,
                top_db=config['TOP_DB'],
                hop_length=HOP_LENGTH,
                n_fft=N_FFT,
                min_duration=config['MIN_SILENCE_DURATION']
            )

            src_silence_mask = detect_silence(
                src_wav,
                top_db=config['TOP_DB'],
                hop_length=HOP_LENGTH,
                n_fft=N_FFT,
                min_duration=config['MIN_SILENCE_DURATION']
            )

            # Visualize the masks
            plt.figure(figsize=(15, 6))
            plt.subplot(211)
            plt.plot(ref_silence_mask, 'r-')
            plt.title('Silence mask - Reference')
            plt.subplot(212)
            plt.plot(src_silence_mask, 'b-')
            plt.title('Silence mask - Source')
            plt.savefig('silence_masks_comparison.png')

            # Compute the distance matrix with silence reinforcement
            dist = dtw_path(
                mfcc_src,
                mfcc_ref,
                config,
                ref_silence_mask,
                src_silence_mask
            )

            # Standard DTW on the modified matrix
            path = standard_dtw_path(dist)

            # Visualization
            plot_dtw_matrix(dist, path, "dtw_matrix.png", mfcc_src, mfcc_ref)

            # Smoothing
            path = smooth_dtw(path, SMOOTH_SIGMA)

            # Create the time map
            time_map = create_time_map(path, fps_out)
            print(f"Time_map created: {len(time_map)} points")

            # Visualization
            plot_time_mapping(time_map, 'time_mapping.png', fps_out)

            # Video warping
            warped_no_audio = os.path.join(tmp_dir, "warped_no_audio.mp4")
            final_output = warp_video_opencv(
                input_video,
                time_map,
                warped_no_audio,
                ref_audio=ref_audio,
                target_fps=fps_out
            )

            # Copy the result
            if final_output and os.path.exists(final_output):
                shutil.copy(final_output, output_video)
                print(f"Final video copied: {output_video}")

                # Open the result for checking (unless --no-open)
                if sys.platform == 'win32' and not _a.no_open:
                    os.startfile(output_video)
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    except Exception:
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    main()
