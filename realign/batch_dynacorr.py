import os
import sys
import argparse
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.usc import outputs_dir, usc_dir

_parser = argparse.ArgumentParser(
    description="Dynamic correlations between reference EMA and SPARC EMA (DTW/CTW).")
_parser.add_argument("--usc-timit-root", default=None,
                     help="USC-TIMIT root (default: $USCTIMIT_ROOT or <repo>/USC-TIMIT/OneDrive_1_16-06-2025)")
_parser.add_argument("--speaker", default="F1", help="USC-TIMIT speaker")
_parser.add_argument("--outputs-dir", default=None, help="Output directory (default: $OUTPUTS_DIR or <repo>/outputs)")
_args, _ = _parser.parse_known_args()

import scipy.io
from scipy.linalg import svd
from scipy import signal

# ================================================================
# CONFIGURATION
# ================================================================
SRATE = 100.0  # sampling frequency (Hz)

# Output paths
_VID = outputs_dir(_args.outputs_dir) / "video" / f"{_args.speaker}ctw"
EMA_COR_DIR = _VID / "EMAcor2"
SPARC_COR_DIR1 = _VID / "SPARCemacor2"  # SPARC ema
SPARC_COR_DIR2 = _VID / "SPARCdtwcor2"  # SPARC mri > ema

# Create the output folders if necessary
EMA_COR_DIR.mkdir(parents=True, exist_ok=True)
SPARC_COR_DIR1.mkdir(parents=True, exist_ok=True)
SPARC_COR_DIR2.mkdir(parents=True, exist_ok=True)

# ================================================================
# UTILITY FUNCTIONS
# ================================================================

def reduce_to_6vars(data12):
    """Reduce the 12 EMA variables to the 6 standard variables."""
    if data12.shape[1] != 12:
        print(f"⚠️ Warning: {data12.shape[1]} columns instead of 12")
        if data12.shape[1] > 12:
            data12 = data12[:, :12]
    
    TTx, TTy, TDx, TDy, TBx, TBy, JAWx, JAWy, ULx, ULy, LLx, LLy = data12.T
    
    TTx = - TTx
    TDx = - TDx
    TBx = - TBx
    JAWx = - JAWx
    ULx = - ULx
    LLx = - LLx
    
    Tip = (TTx + TTy) / 2
    Drsm = - (TBy + TDy) / 2
    Body = (TTx + TBx + TDx) / 3
    JAW = - np.sqrt(JAWx**2 + JAWy**2)
    LP = (ULx + LLx) / 2
    LA = np.sqrt((ULx - LLx)**2 + (ULy - LLy)**2)

    return np.vstack([Tip, Drsm, Body, JAW, LP, LA]).T

def reduce_to_6vars_mat(data12):
    """Version for .mat data."""
    TTx, TTy, TDx, TDy, TBx, TBy, JAWx, JAWy, ULx, ULy, LLx, LLy = data12

    Tip = (TTx + TTy) / 2
    Drsm = - (TBy + TDy) / 2
    Body = (TTx + TBx + TDx) / 3
    JAW = - np.sqrt(JAWx**2 + JAWy**2)
    LP = (ULx + LLx) / 2
    LA = np.sqrt((ULx - LLx)**2 + (ULy - LLy)**2)

    return np.vstack([Tip, Drsm, Body, JAW, LP, LA]).T

def upsample_ema(data, fs_in, fs_out):
    """Upsample an EMA signal with linear interpolation."""
    fs_in = float(fs_in)
    fs_out = float(fs_out)

    if fs_out == fs_in:
        return data.copy()

    ratio = fs_out / fs_in
    if not ratio.is_integer():
        raise ValueError(f"upsample_ema: fs_out ({fs_out}) must be an integer multiple of fs_in ({fs_in})")

    ratio = int(ratio)
    T, D = data.shape
    T_new = int(T * ratio)
    t_in = np.arange(T)
    t_out = np.linspace(0, T - 1, T_new)

    data_up = np.zeros((T_new, D))
    for d in range(D):
        x = data[:, d]
        mask = ~np.isnan(x)
        if mask.sum() < 2:
            data_up[:, d] = 0.0
            continue
        x_interp = np.interp(t_in, t_in[mask], x[mask])
        data_up[:, d] = np.interp(t_out, t_in, x_interp)

    return data_up

def interpolate_nans(x):
    """Interpolate NaN values."""
    x_interp = np.copy(x)
    for i in range(x.shape[1]):
        xi = x[:, i]
        idx = np.arange(len(xi))
        mask = ~np.isnan(xi)
        if np.sum(mask) >= 2:
            x_interp[:, i] = np.interp(idx, idx[mask], xi[mask])
        else:
            x_interp[:, i] = np.zeros_like(xi)
    return x_interp

def zero_phase_lowpass_filter(data, cutoff_freq=8.0, sample_rate=100.0, order=4):
    """Low-pass filter without phase shift."""
    b, a = signal.butter(order, cutoff_freq / (sample_rate / 2), btype='low')
    return signal.filtfilt(b, a, data, axis=-1)

def read_ema_npy_or_mat(file_path, reduce_param=True):
    """Read a .npy or .mat file containing EMA data."""
    file_path = Path(file_path)

    if file_path.suffix == ".npy":
        data_loaded = np.load(file_path, allow_pickle=True)

        if isinstance(data_loaded, np.ndarray) and data_loaded.ndim == 2:
            data = data_loaded
            data = upsample_ema(data, 50, SRATE)
            if reduce_param == True:
                return reduce_to_6vars(data), data.shape[0]
            else:
                return data, data.shape[0]

        if isinstance(data_loaded, np.ndarray) and data_loaded.size == 1:
            ema_dict = data_loaded.item()
            channels = list(ema_dict.keys())
            arr_list = []
            for ch in channels:
                arr = np.asarray(ema_dict[ch])
                if arr.ndim == 1:
                    arr = arr[:, None]
                arr_list.append(arr)
            data = np.hstack(arr_list)
            data = upsample_ema(data, 50, SRATE)
            if reduce_param == True:
                return reduce_to_6vars(data), data.shape[0]
            else:
                return data, data.shape[0]

        raise ValueError(f"{file_path.name}: unrecognized .npy format")

    elif file_path.suffix == ".mat":
        mat = scipy.io.loadmat(file_path)
        ema_key = [k for k in mat.keys() if not k.startswith("__")][0]
        ema_struct = mat[ema_key]

        channels = ["TT", "TD", "TB", "JAW", "UL", "LL"]
        names = [ema_struct[0, j]["NAME"][0] for j in range(ema_struct.shape[1])]

        arr_list = []
        for ch in channels:
            if ch in names:
                idx = names.index(ch)
                sig = np.asarray(ema_struct[0, idx]["SIGNAL"], dtype=float)
                if sig.ndim == 1:
                    sig = sig[:, None]
                arr_list.append(sig[:, :2])

        if not arr_list:
            raise ValueError(f"{file_path.name}: no EMA channel found")

        data_brut = np.hstack(arr_list)
        data = interpolate_nans(data_brut)
        if reduce_param == True:
            return reduce_to_6vars_mat(data.T), data.shape[0]
        else:
            return data, data.shape[0]

    else:
        raise ValueError(f"Unsupported format: {file_path.suffix}")

def compute_correlations_and_dimensionality(data, window_size, step=1):
    """
    Compute the mean correlations and the effective dimensionality
    over sliding windows.

    Returns:
        mean_corrs: vector of mean correlations per window
        ranks: vector of effective ranks per window
    """
    n_frames, n_channels = data.shape
    mean_corrs = []
    ranks = []
    
    for start in range(0, n_frames - window_size + 1, step):
        # Correlations
        window = data[start:start + window_size]
        if np.all(np.std(window, axis=0) > 0):
            C = np.corrcoef(window, rowvar=False)
            iu = np.triu_indices_from(C, k=1)
            mean_corrs.append(np.mean(np.abs(C[iu])))
        else:
            mean_corrs.append(0.0)
        
        # Dimensionality
        segment = window.T  # Transpose for corr_matrix
        corr_matrix = np.corrcoef(segment)
        eigenvalues, eigenvectors = np.linalg.eigh(corr_matrix)
        idx = eigenvalues.argsort()[::-1]
        eigenvalues = eigenvalues[idx]
        s = np.maximum(eigenvalues, 0)
        s /= np.sum(s)
        entropy = -np.sum(s * np.log(s + 1e-10))
        eff_rank = np.exp(entropy)
        ranks.append(eff_rank)
    
    return np.array(mean_corrs), np.array(ranks)

def align_with_original_data(corr_vector, rank_vector, window_size, step=1, n_frames=None):
    """
    Realigns the correlation and dimensionality vectors
    with the original data by adding NB/2 elements at the beginning and end.

    Args:
        corr_vector: vector of correlations (length L)
        rank_vector: vector of ranks (length L)
        window_size: window size (NB)
        step: shift step
        n_frames: total number of frames (if None, estimated from the vectors)

    Returns:
        corr_aligned: realigned vector (length = n_frames)
        rank_aligned: realigned vector (length = n_frames)
    """
    if n_frames is None:
        # Estimate the original number of frames
        n_frames = len(corr_vector) * step + window_size - step

    # Number of windows
    n_windows = len(corr_vector)

    # Create empty vectors of the original length
    corr_aligned = np.full(n_frames, np.nan)
    rank_aligned = np.full(n_frames, np.nan)
    
    # Fill the positions corresponding to window centers
    for i in range(n_windows):
        center_idx = min(i * step + window_size // 2, n_frames - 1)
        corr_aligned[center_idx] = corr_vector[i]
        rank_aligned[center_idx] = rank_vector[i]
    
    # Interpolate missing values
    # For the beginning: fill with the first valid value
    first_valid_idx = np.where(~np.isnan(corr_aligned))[0]
    if len(first_valid_idx) > 0:
        first_idx = first_valid_idx[0]
        corr_aligned[:first_idx] = corr_aligned[first_idx]
        rank_aligned[:first_idx] = rank_aligned[first_idx]
    
    # For the end: fill with the last valid value
    last_valid_idx = np.where(~np.isnan(corr_aligned))[0]
    if len(last_valid_idx) > 0:
        last_idx = last_valid_idx[-1]
        corr_aligned[last_idx:] = corr_aligned[last_idx]
        rank_aligned[last_idx:] = rank_aligned[last_idx]
    
    # Linear interpolation for missing intermediate values
    valid_idx = np.where(~np.isnan(corr_aligned))[0]
    if len(valid_idx) > 1:
        xp = valid_idx
        fp_corr = corr_aligned[valid_idx]
        fp_rank = rank_aligned[valid_idx]
        x = np.arange(n_frames)
        corr_aligned = np.interp(x, xp, fp_corr)
        rank_aligned = np.interp(x, xp, fp_rank)
    
    return corr_aligned, rank_aligned

def process_file(fpath, window_size, use_npy, reduce_param=True):
    """
    Process an EMA file and save the correlations and dimensionality.

    Args:
        fpath: path of the file to process
        window_size: sliding window size (NB)
        use_npy: boolean indicating the output format (True: .npy, False: .mat)
    """
    print(f"\nProcessing file: {fpath.name}")

    try:
        # Read the data
        ema_data_brut, n_frames = read_ema_npy_or_mat(fpath,reduce_param)
        data = zero_phase_lowpass_filter(ema_data_brut.T).T
        
        # Compute correlations and dimensionality
        mean_corrs, ranks = compute_correlations_and_dimensionality(data, window_size)

        # Realign with the original data
        corr_aligned, rank_aligned = align_with_original_data(
            mean_corrs, ranks, window_size, n_frames=n_frames
        )
        
        # Prepare the output file name
        base_name = fpath.stem
        suffix = f"_{window_size}"
        output_name = f"{base_name}{suffix}"
        
        # Prepare the data to save
        # Two long vectors: corr_aligned and rank_aligned
        output_data = {
            'correlations': corr_aligned,
            'dimensionality': rank_aligned,
            'window_size': window_size,
            'srate': SRATE,
            'original_frames': n_frames
        }
        
        if use_npy == 1:
            output_path = EMA_COR_DIR / f"{output_name}.npy"
            np.save(output_path, output_data)
            print(f"✓ Data saved to: {output_path}")

        if use_npy == 2:
            output_path = SPARC_COR_DIR1 / f"{output_name}.npy"
            np.save(output_path, output_data)
            print(f"✓ Data saved to: {output_path}")

        if use_npy == 3:
            output_path = SPARC_COR_DIR2 / f"{output_name}.npy"
            np.save(output_path, output_data)
            print(f"✓ Data saved to: {output_path}")

        return True

    except Exception as e:
        print(f"✗ Error while processing {fpath.name}: {e}")
        return False

# ================================================================
# MAIN FUNCTION
# ================================================================

def main():
    # --- Configuration ---
    window_size = 25  # NB - can be changed
    reduce_param = False
    
    # --- Source file selection ---
    use_npy = 1
    # Source: EMA .mat files
    source_dir = usc_dir("mat", speaker=_args.speaker, cli_root=_args.usc_timit_root)
    files = sorted(source_dir.glob("*.mat"))
    print(f"MAT mode: processing {len(files)} files from {source_dir}")

    if not files:
        print("✗ No file found in the source folder.")
        return

    # --- Batch processing ---
    success_count = 0
    for fpath in files:
        if process_file(fpath, window_size, use_npy, reduce_param):
            success_count += 1
    
    # --- Summary ---
    print(f"\n{'='*50}")
    print(f"Processing done:")
    print(f"  - Files processed successfully: {success_count}/{len(files)}")
    print(f"  - Window size used: {window_size}")
    print(f"  - EMA output folder: {EMA_COR_DIR}")
    print(f"{'='*50}")


    # --- Source file selection ---
    use_npy = 2
    # Source: SPARC (MRI) .npy files
    source_dir = _VID / "SPARCema"

    files = sorted(source_dir.glob("*.npy"))
    print(f"NPY mode: processing {len(files)} files from {source_dir}")

    if not files:
        print("✗ No file found in the source folder.")
        return

    # --- Batch processing ---
    success_count = 0
    for fpath in files:
        if process_file(fpath, window_size, use_npy, reduce_param):
            success_count += 1

    # --- Summary ---
    print(f"\n{'='*50}")
    print(f"Processing done:")
    print(f"  - Files processed successfully: {success_count}/{len(files)}")
    print(f"  - Window size used: {window_size}")
    print(f"  - NPY output folder: {SPARC_COR_DIR1}")
    print(f"{'='*50}")


    # --- Source file selection
    use_npy = 3
    # Source: SPARC > EMA files
    source_dir = _VID / "SPARCdtw2"

    files = sorted(source_dir.glob("*.npy"))
    print(f"NPY mode: processing {len(files)} files from {source_dir}")

    if not files:
        print("✗ No file found in the source folder.")
        return

    # --- Batch processing ---
    success_count = 0
    for fpath in files:
        if process_file(fpath, window_size, use_npy, reduce_param):
            success_count += 1

    # --- Summary ---
    print(f"\n{'='*50}")
    print(f"Processing done:")
    print(f"  - Files processed successfully: {success_count}/{len(files)}")
    print(f"  - Window size used: {window_size}")
    print(f"  - NPY output folder: {SPARC_COR_DIR2}")
    print(f"{'='*50}")

# def main():
    # # --- Configuration ---
    # use_npy = True  # True for .npy, False for .mat
    # window_size = 25  # NB - can be changed

    # # --- Source file selection ---
    # if use_npy:
        # # Source: SPARC .npy files
        # # source_dir = Path(r"P:\Pythoncode\SPARC\outputs\video\F1ctw\SPARCema")
        # # source_dir = Path(r"P:\Pythoncode\SPARC\outputs\video\F1ctw\SPARC")
        # source_dir = Path(r"P:\Pythoncode\SPARC\outputs\video\F1ctw\SPARCdtw")

        # # source_dir = Path(r"P:\Pythoncode\SPARC\outputs\video\F1ctw\EMA") # Source EMA ctw to mri

        # files = sorted(source_dir.glob("*.npy"))
        # print(f"NPY mode: processing {len(files)} files from {source_dir}")
    # else:
        # # Source: EMA .mat files
        # source_dir = Path(r"P:\Pythoncode\Ema2polar\USC-TIMIT\OneDrive_1_16-06-2025\EMA\Data\F1\mat")
        # files = sorted(source_dir.glob("*.mat"))
        # print(f"MAT mode: processing {len(files)} files from {source_dir}")

    # if not files:
        # print("✗ No file found in the source folder.")
        # return

    # # --- Batch processing ---
    # success_count = 0
    # for fpath in files:
        # if process_file(fpath, window_size, use_npy):
            # success_count += 1

    # # --- Summary ---
    # print(f"\n{'='*50}")
    # print(f"Processing done:")
    # print(f"  - Files processed successfully: {success_count}/{len(files)}")
    # print(f"  - Window size used: {window_size}")
    # print(f"  - Output format: {'NPY' if use_npy else 'MAT'}")
    # print(f"  - NPY output folder: {SPARC_COR_DIR}")
    # print(f"  - MAT output folder: {EMA_COR_DIR}")
    # print(f"{'='*50}")

if __name__ == "__main__":
    main()