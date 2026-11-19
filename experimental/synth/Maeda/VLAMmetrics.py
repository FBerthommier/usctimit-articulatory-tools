"""
Formant-structure comparison between the original and resynthesized signal
Author: Assistant
Date: 2025
"""

import numpy as np
import librosa
import scipy.signal as sig
from scipy.interpolate import interp1d
from dataclasses import dataclass, field
from typing import Tuple, Optional, Dict, List
import warnings

warnings.filterwarnings('ignore')

@dataclass
class FormantMetrics:
    """Formant comparison results"""
    rmse_f1: float  # RMSE on F1 (Hz)
    rmse_f2: float  # RMSE on F2 (Hz)
    rmse_f3: float  # RMSE on F3 (Hz)
    rmse_global: float  # Global RMSE over all formants (Hz)
    correlation_f1: float  # F1 trajectory correlation (Pearson)
    correlation_f2: float  # F2 trajectory correlation (Pearson)
    correlation_f3: float  # F3 trajectory correlation (Pearson)
    mae_f1: float  # Mean Absolute Error F1 (Hz)
    mae_f2: float  # Mean Absolute Error F2 (Hz)
    mae_f3: float  # Mean Absolute Error F3 (Hz)
    spectral_distortion: float  # Mean spectral distortion (dB)
    valid_frames: int  # Number of valid voiced frames
    # New shape-correlation metrics
    correlation_shape_f1: float  # F1 shape correlation (shift-invariant)
    correlation_shape_f2: float  # F2 shape correlation
    correlation_shape_f3: float  # F3 shape correlation
    f1_mean_shift: float  # Mean F1 shift (Hz)
    f2_mean_shift: float  # Mean F2 shift (Hz)
    f3_mean_shift: float  # Mean F3 shift (Hz)
    f1_scale_factor: float  # F1 scale factor
    f2_scale_factor: float  # F2 scale factor
    f3_scale_factor: float  # F3 scale factor
    spectrogram_correlation: float  # Global broadband spectrogram correlation
    time_correlations: List[float] = field(default_factory=list)  # Time trace of the correlations
    time_axis: List[float] = field(default_factory=list)  # Time axis in seconds

    def __str__(self):
        return f"""
=== Formant comparison metrics ===
Voiced frames analyzed: {self.valid_frames}

RMSE (Hz) - Absolute distances:
F1: {self.rmse_f1:.2f} Hz
F2: {self.rmse_f2:.2f} Hz
F3: {self.rmse_f3:.2f} Hz
Global: {self.rmse_global:.2f} Hz

MAE (Hz) - Absolute errors:
F1: {self.mae_f1:.2f} Hz
F2: {self.mae_f2:.2f} Hz
F3: {self.mae_f3:.2f} Hz

Pearson correlation - Raw trajectories:
F1: {self.correlation_f1:.3f}
F2: {self.correlation_f2:.3f}
F3: {self.correlation_f3:.3f}

Shape correlation - Normalized trajectories (shift-invariant):
F1: {self.correlation_shape_f1:.3f}
F2: {self.correlation_shape_f2:.3f}
F3: {self.correlation_shape_f3:.3f}

Systematic shifts (Maeda model bias):
F1: {self.f1_mean_shift:+.2f} Hz (scale factor: {self.f1_scale_factor:.3f})
F2: {self.f2_mean_shift:+.2f} Hz (scale factor: {self.f2_scale_factor:.3f})
F3: {self.f3_mean_shift:+.2f} Hz (scale factor: {self.f3_scale_factor:.3f})

Spectral distortion: {self.spectral_distortion:.2f} dB
Broadband spectrogram correlation: {self.spectrogram_correlation:.3f}

Shape correlation interpretation:
> 0.90 : Excellent reproduction of the trajectories
> 0.80 : Good reproduction despite frequency shifts
> 0.70 : Acceptable reproduction
> < 0.70 : Articulatory control problems
"""

    def plot_time_correlations(self, save_path: Optional[str] = None):
        """
        Plot the time correlation between spectrograms
        
        Args:
            save_path: Path to save the plot (None = display only)
        """
        if not self.time_correlations or not self.time_axis:
            print("No time data to plot")
            return
        
        # Import matplotlib only if necessary
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            print("Matplotlib is not installed. Unable to draw the plot.")
            print("Install it with: pip install matplotlib")
            return
        
        fig, ax = plt.subplots(figsize=(12, 6))
        
        # Plot the time correlation
        ax.plot(self.time_axis, self.time_correlations, 
                linewidth=2, color='darkblue', label='Instantaneous spectral correlation')
        
        # Horizontal line at the mean value
        mean_corr = np.mean(self.time_correlations)
        ax.axhline(y=mean_corr, color='red', linestyle='--', 
                  label=f'Mean: {mean_corr:.3f}', alpha=0.7)
        
        # Fill under the curve
        ax.fill_between(self.time_axis, 0, self.time_correlations, 
                       alpha=0.3, color='lightblue')
        
        ax.set_xlabel('Time (s)', fontsize=12)
        ax.set_ylabel('Spectral correlation', fontsize=12)
        ax.set_title('Time evolution of the spectral correlation', fontsize=14)
        ax.set_ylim(0, 1)
        ax.grid(True, alpha=0.3)
        ax.legend(loc='best')
        
        # Add statistics in the corner
        stats_text = f"Mean: {mean_corr:.3f}\nMax: {np.max(self.time_correlations):.3f}\nMin: {np.min(self.time_correlations):.3f}"
        ax.text(0.02, 0.02, stats_text, transform=ax.transAxes, fontsize=10,
                verticalalignment='bottom', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150)
            print(f"Plot saved: {save_path}")
        else:
            plt.show()
        
        plt.close()


def extract_formants_lpc(signal: np.ndarray, sr: int, frame_length: int = 512,
                         hop_length: int = 128, lpc_order: int = 12,
                         n_formants: int = 3) -> Tuple[np.ndarray, np.ndarray]:
    """
    Formant extraction by LPC analysis

    Args:
        signal: Audio signal
        sr: Sampling frequency
        frame_length: Frame length (samples)
        hop_length: Hop between frames
        lpc_order: Ordre de l'analyse LPC
        n_formants: Number of formants to extract

    Returns:
        formants: Array (n_frames, n_formants) in Hz
        voicing: Boolean Array (n_frames,) indicating voiced frames
    """
    # Pre-emphasis
    signal_preemph = np.append(signal[0], signal[1:] - 0.97 * signal[:-1])

    # Windowing
    n_frames = 1 + (len(signal_preemph) - frame_length) // hop_length
    formants = np.zeros((n_frames, n_formants))
    voicing = np.zeros(n_frames, dtype=bool)

    window = np.hamming(frame_length)

    for i in range(n_frames):
        start = i * hop_length
        end = start + frame_length

        if end > len(signal_preemph):
            break

        frame = signal_preemph[start:end] * window

        # Voicing detection (energy + ZCR)
        energy = np.sum(frame**2)
        zcr = np.sum(np.abs(np.diff(np.sign(frame)))) / (2 * frame_length)

        # Adaptive thresholds
        is_voiced = energy > 0.01 * np.max(signal_preemph**2) and zcr < 0.3
        voicing[i] = is_voiced

        if not is_voiced:
            formants[i, :] = np.nan
            continue

        # Analyse LPC
        try:
            # Compute LPC coefficients
            lpc_coeffs = librosa.lpc(frame, order=lpc_order)

            # Compute the roots
            roots = np.roots(lpc_coeffs)

            # Select the roots on the unit circle (formants)
            roots = roots[np.abs(roots) > 0.9]  # Close to the unit circle
            roots = roots[np.imag(roots) >= 0]  # Upper half

            # Convert to frequencies
            angles = np.angle(roots)
            freqs = angles * (sr / (2 * np.pi))
            freqs = np.sort(freqs)

            # Filtering: keep only formants in a reasonable range
            freqs = freqs[(freqs > 200) & (freqs < sr/2 - 200)]

            # Fill the first n formants
            n_found = min(len(freqs), n_formants)
            formants[i, :n_found] = freqs[:n_found]

            if n_found < n_formants:
                formants[i, n_found:] = np.nan

        except Exception:
            formants[i, :] = np.nan
            voicing[i] = False

    return formants, voicing


def smooth_formants(formants: np.ndarray, voicing: np.ndarray,
                    window_length: int = 5) -> np.ndarray:
    """
    Median smoothing of formant trajectories

    Args:
        formants: Array (n_frames, n_formants)
        voicing: Array (n_frames,) voicing mask
        window_length: Smoothing window size (odd)

    Returns:
        formants_smooth: Smoothed formants
    """
    formants_smooth = formants.copy()

    if window_length % 2 == 0:
        window_length += 1

    for i in range(formants.shape[1]):
        # Extract the formant trajectory
        traj = formants[:, i].copy()

        # Interpolate NaNs in voiced regions
        valid = ~np.isnan(traj) & voicing
        if np.sum(valid) > 2:
            indices = np.where(valid)[0]
            values = traj[valid]

            # Linear interpolation
            f_interp = interp1d(indices, values, kind='linear',
                                bounds_error=False, fill_value='extrapolate')

            # Apply to the voiced regions
            voiced_indices = np.where(voicing)[0]
            traj[voiced_indices] = f_interp(voiced_indices)

        # Median filtering
        traj_smooth = sig.medfilt(traj, kernel_size=window_length)

        # Restore the original NaNs in unvoiced regions
        traj_smooth[~voicing] = np.nan

        formants_smooth[:, i] = traj_smooth

    return formants_smooth


def compute_shape_correlation(traj_orig: np.ndarray, traj_synth: np.ndarray) -> Tuple[float, float, float]:
    """
    Compute the shape correlation between two formant trajectories
    (invariant to frequency and scale shifts)

    This metric evaluates whether the Maeda model reproduces the relative VARIATIONS
    of the formants, even if the absolute values are shifted
    (which is expected with a vocal tract of different geometry).

    Args:
        traj_orig: Original formant trajectory (n_frames,)
        traj_synth: Synthesized formant trajectory (n_frames,)

    Returns:
        correlation_shape: Normalized shape correlation (0-1)
        mean_shift: Mean shift in Hz (synth - orig)
        scale_factor: Scale factor (std_synth / std_orig)

    Method:
        1. Z-score normalization (centering + reduction)
        2. Pearson correlation on normalized trajectories
        3. Compute the affine transformation parameters
    """
    if len(traj_orig) < 2 or len(traj_synth) < 2:
        return np.nan, np.nan, np.nan

    # Compute the statistics
    mean_orig = np.mean(traj_orig)
    mean_synth = np.mean(traj_synth)
    std_orig = np.std(traj_orig)
    std_synth = np.std(traj_synth)

    # Mean shift (bias)
    mean_shift = mean_synth - mean_orig

    # Scale factor (ratio of variabilities)
    scale_factor = std_synth / std_orig if std_orig > 0 else np.nan

    # Z-score normalization for shift and scale invariance
    if std_orig > 1e-6 and std_synth > 1e-6:
        traj_orig_norm = (traj_orig - mean_orig) / std_orig
        traj_synth_norm = (traj_synth - mean_synth) / std_synth

        # Pearson correlation on normalized trajectories
        correlation_shape = np.corrcoef(traj_orig_norm, traj_synth_norm)[0, 1]
    else:
        correlation_shape = np.nan

    return correlation_shape, mean_shift, scale_factor


def analyze_correlation_peaks(time_correlations: List[float], time_axis: List[float], 
                              threshold: float = 0.85) -> List[Tuple[float, float]]:
    """
    Analysis of high-correlation peaks
    
    Args:
        time_correlations: List of per-frame correlations
        time_axis: Time axis in seconds
        threshold: Threshold to consider a correlation peak (0.85 default)
    
    Returns:
        List of (time, correlation) where the correlation exceeds the threshold
    """
    peaks = []
    for i, corr in enumerate(time_correlations):
        if corr > threshold:
            peaks.append((time_axis[i], corr))
    
    return peaks


def compute_dynamic_time_warping_correlation(traj_orig: np.ndarray,
                                             traj_synth: np.ndarray,
                                             window_size: Optional[int] = None) -> float:
    """
    Compute a robust correlation with dynamic time alignment (DTW)
    Useful if the trajectories have slight temporal misalignments

    Args:
        traj_orig: Original trajectory
        traj_synth: Synthesized trajectory
        window_size: Maximum time-warping size (None = no limit)

    Returns:
        dtw_correlation: Correlation after optimal alignment
    """
    from scipy.spatial.distance import euclidean

    if len(traj_orig) < 2 or len(traj_synth) < 2:
        return np.nan

    # Normalization
    traj_orig_norm = (traj_orig - np.mean(traj_orig)) / (np.std(traj_orig) + 1e-8)
    traj_synth_norm = (traj_synth - np.mean(traj_synth)) / (np.std(traj_synth) + 1e-8)

    n, m = len(traj_orig_norm), len(traj_synth_norm)

    # DTW cost matrix
    dtw_matrix = np.full((n + 1, m + 1), np.inf)
    dtw_matrix[0, 0] = 0

    # Window constraint (if specified)
    if window_size is None:
        window_size = max(n, m)

    for i in range(1, n + 1):
        for j in range(max(1, i - window_size), min(m + 1, i + window_size)):
            cost = abs(traj_orig_norm[i-1] - traj_synth_norm[j-1])
            dtw_matrix[i, j] = cost + min(dtw_matrix[i-1, j],    # insertion
                                          dtw_matrix[i, j-1],      # deletion
                                          dtw_matrix[i-1, j-1])    # match

    # Normalized DTW distance
    dtw_distance = dtw_matrix[n, m] / (n + m)

    # Convert to correlation (1 = perfect, 0 = very different)
    dtw_correlation = np.exp(-dtw_distance)

    return dtw_correlation


def analyze_formant_shift(traj_orig: np.ndarray, traj_synth: np.ndarray) -> Dict:
    """
    Detailed analysis of the frequency shift between trajectories

    Returns:
        dict with: mean_shift, median_shift, std_shift, percentile_95
    """
    if len(traj_orig) < 2:
        return {'mean_shift': np.nan, 'median_shift': np.nan,
                'std_shift': np.nan, 'percentile_95': np.nan}

    shifts = traj_synth - traj_orig

    return {
        'mean_shift': np.mean(shifts),
        'median_shift': np.median(shifts),
        'std_shift': np.std(shifts),
        'percentile_95': np.percentile(np.abs(shifts), 95)
    }


def compute_spectral_distortion(signal1: np.ndarray, signal2: np.ndarray,
                                sr: int, frame_length: int = 512,
                                hop_length: int = 128, n_mfcc: int = 13) -> float:
    """
    Compute the mean spectral distortion between two signals

    Args:
        signal1, signal2: Audio signals
        sr: Sampling frequency
        frame_length, hop_length: Windowing parameters
        n_mfcc: Number of MFCC coefficients

    Returns:
        distortion: Spectral distortion in dB
    """
    # MFCC extraction
    mfcc1 = librosa.feature.mfcc(y=signal1, sr=sr, n_mfcc=n_mfcc,
                                 n_fft=frame_length, hop_length=hop_length)
    mfcc2 = librosa.feature.mfcc(y=signal2, sr=sr, n_mfcc=n_mfcc,
                                 n_fft=frame_length, hop_length=hop_length)

    # Align the lengths
    min_len = min(mfcc1.shape[1], mfcc2.shape[1])
    mfcc1 = mfcc1[:, :min_len]
    mfcc2 = mfcc2[:, :min_len]

    # Mean Euclidean distortion
    distortion = np.sqrt(np.mean((mfcc1 - mfcc2)**2))

    return distortion


def compute_spectrogram_correlation(signal1: np.ndarray, signal2: np.ndarray,
                                    sr: int, bandwidth_hz: float = 300.0,
                                    hop_length: int = 256) -> Tuple[float, List[float], List[float]]:
    """
    Compute the correlation between two broadband spectrograms
    and also return the time trace of the correlations

    Args:
        signal1, signal2: Audio signals
        sr: Sampling frequency
        bandwidth_hz: Desired bandwidth in Hz (default 300 Hz)
        hop_length: Frame hop for the spectrogram

    Returns:
        global correlation: Pearson correlation between the two spectrograms
        time_correlations: List of per-frame correlations temporelle
        time_axis: Time axis in seconds
    """
    # Compute the FFT size to obtain the desired bandwidth
    n_fft = int(sr / bandwidth_hz)
    n_fft = int(2 ** np.ceil(np.log2(n_fft)))  # Power of 2
    
    # Compute the spectrograms (magnitude in dB)
    spectrogram1 = np.abs(librosa.stft(signal1, n_fft=n_fft, hop_length=hop_length))
    spectrogram2 = np.abs(librosa.stft(signal2, n_fft=n_fft, hop_length=hop_length))
    
    # Convert to dB for a better perceptual match
    spectrogram1_db = librosa.amplitude_to_db(spectrogram1, ref=np.max)
    spectrogram2_db = librosa.amplitude_to_db(spectrogram2, ref=np.max)
    
    # Align the dimensions
    min_freq = min(spectrogram1_db.shape[0], spectrogram2_db.shape[0])
    min_time = min(spectrogram1_db.shape[1], spectrogram2_db.shape[1])
    
    spectrogram1_db = spectrogram1_db[:min_freq, :min_time]
    spectrogram2_db = spectrogram2_db[:min_freq, :min_time]
    
    # 1. Global correlation (all frames)
    flat1 = spectrogram1_db.flatten()
    flat2 = spectrogram2_db.flatten()
    
    if len(flat1) > 1 and np.std(flat1) > 0 and np.std(flat2) > 0:
        global_correlation = np.corrcoef(flat1, flat2)[0, 1]
    else:
        global_correlation = np.nan
    
    # 2. Time correlation (per frame)
    time_correlations = []
    n_frames = spectrogram1_db.shape[1]
    
    for i in range(n_frames):
        frame1 = spectrogram1_db[:, i]
        frame2 = spectrogram2_db[:, i]
        
        if len(frame1) > 1 and np.std(frame1) > 0 and np.std(frame2) > 0:
            corr = np.corrcoef(frame1, frame2)[0, 1]
            time_correlations.append(corr)
        else:
            time_correlations.append(np.nan)
    
    # 3. Time axis
    time_axis = librosa.frames_to_time(range(n_frames), sr=sr, hop_length=hop_length)
    
    # Interpolation to replace the NaNs
    valid_indices = ~np.isnan(time_correlations)
    if np.sum(valid_indices) > 1:
        valid_times = np.array(time_axis)[valid_indices]
        valid_corrs = np.array(time_correlations)[valid_indices]
        
        if len(valid_times) > 1:
            interp_func = interp1d(valid_times, valid_corrs, kind='linear', 
                                  bounds_error=False, fill_value=np.nan)
            time_correlations = interp_func(time_axis).tolist()
    
    # Replace the remaining NaNs with 0
    time_correlations = [0 if np.isnan(c) else c for c in time_correlations]
    
    return global_correlation, time_correlations, time_axis.tolist()


def compute_average_spectra_segments(signal: np.ndarray, sr: int, 
                                     segments: List[List[Tuple[float, float]]],
                                     bandwidth_hz: float = 300.0,
                                     hop_length: int = 128) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute the average spectrum of the segments of a signal
    
    Args:
        signal: Audio signal
        sr: Sampling frequency
        segments: List of segments (each is a list of (time, correlation))
        bandwidth_hz: Bandwidth for the spectrum computation
        hop_length: Hop between frames
    
    Returns:
        freq_axis: Frequency axis
        average_spectrum: Average spectrum in dB
    """
    if not segments:
        # If no segment, return empty arrays
        return np.array([]), np.array([])
    
    # Compute the FFT size
    n_fft = int(sr / bandwidth_hz)
    n_fft = int(2 ** np.ceil(np.log2(n_fft)))  # Power of 2
    
    all_spectra = []
    
    for segment in segments:
        # Extract the start and end times
        start_time = segment[0][0]
        end_time = segment[-1][0]
        
        # Make sure the duration is positive
        if end_time <= start_time:
            continue
            
        # Convert to indices
        start_sample = int(start_time * sr)
        end_sample = int(end_time * sr)
        
        # Check the bounds
        start_sample = max(0, min(start_sample, len(signal)-1))
        end_sample = max(1, min(end_sample, len(signal)))
        
        # Make sure end_sample > start_sample
        if end_sample <= start_sample:
            end_sample = min(start_sample + n_fft, len(signal))
            if end_sample <= start_sample:
                continue
        
        # Extract the segment
        segment_signal = signal[start_sample:end_sample]
        
        # Make sure the segment is long enough
        if len(segment_signal) < n_fft:
            # Padding if necessary
            segment_signal = np.pad(segment_signal, (0, max(0, n_fft - len(segment_signal))), mode='constant')
        
        # Compute the spectrogram
        try:
            stft = librosa.stft(segment_signal, n_fft=n_fft, hop_length=hop_length)
            spectrogram = np.abs(stft)
            
            # Compute the average spectrum of the segment (average over time)
            segment_spectrum = np.mean(spectrogram, axis=1)
            
            # Convert to dB
            segment_spectrum_db = librosa.amplitude_to_db(segment_spectrum, ref=np.max)
            all_spectra.append(segment_spectrum_db)
        except Exception as e:
            print(f"  Warning: error in segment {start_time:.2f}s-{end_time:.2f}s: {e}")
            continue
    
    if not all_spectra:
        return np.array([]), np.array([])
    
    # Average of all the spectra
    average_spectrum = np.mean(all_spectra, axis=0)
    
    # Frequency axis
    freq_axis = np.linspace(0, sr/2, len(average_spectrum))
    
    return freq_axis, average_spectrum


def plot_comparative_spectra(y_orig: np.ndarray, y_synth: np.ndarray, sr: int,
                             segments: List[List[Tuple[float, float]]],
                             bandwidth_hz: float = 300.0,
                             hop_length: int = 128,
                             save_path: Optional[str] = None,
                             threshold: float = 0.85):
    """
    Plot a comparison of the average spectra of the high-correlation segments
    
    Args:
        y_orig, y_synth: Audio signals
        sr: Sampling frequency
        segments: List of high-correlation segments
        bandwidth_hz: Bandwidth for the computation
        hop_length: Hop between frames
        save_path: Path to save the figure
        threshold: Correlation threshold used
    """
    if not segments:
        print("No segment to display, using the full signal as fallback...")
        # Create a single segment covering the whole signal
        total_duration = len(y_orig) / sr
        segments = [[(0.0, 1.0), (total_duration, 1.0)]]
        print(f"Analyzing the full signal ({total_duration:.2f}s)")
    
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("Matplotlib is not installed. Unable to plot.")
        return
    
    # Compute the average spectra
    freq_orig, spec_orig = compute_average_spectra_segments(
        y_orig, sr, segments, bandwidth_hz, hop_length)
    
    freq_synth, spec_synth = compute_average_spectra_segments(
        y_synth, sr, segments, bandwidth_hz, hop_length)
    
    if len(freq_orig) == 0 or len(freq_synth) == 0:
        print("Unable to compute the average spectra")
        return
    
    # Create the figure
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(14, 10), height_ratios=[1, 1, 0.5])
    
    # 1. Original spectrum
    ax1.plot(freq_orig, spec_orig, label='Original', color='blue', linewidth=2, alpha=0.8)
    ax1.set_xlabel('Frequency (Hz)')
    ax1.set_ylabel('Amplitude (dB)')
    ax1.set_title(f'Original average spectrum (segments > {threshold})')
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    ax1.set_xlim(0, min(8000, sr/2))
    
    # 2. Synthesis spectrum
    ax2.plot(freq_synth, spec_synth, label='Synthesis', color='red', linewidth=2, alpha=0.8)
    ax2.set_xlabel('Frequency (Hz)')
    ax2.set_ylabel('Amplitude (dB)')
    ax2.set_title(f'Synthesis average spectrum (segments > {threshold})')
    ax2.grid(True, alpha=0.3)
    ax2.legend()
    ax2.set_xlim(0, min(8000, sr/2))
    
    # 3. Difference
    diff = spec_synth - spec_orig
    ax3.plot(freq_orig, diff, label='Difference (synthesis - original)', 
             color='purple', linewidth=2, alpha=0.8)
    ax3.axhline(y=0, color='black', linestyle='--', alpha=0.5)
    ax3.fill_between(freq_orig, 0, diff, where=(diff >= 0), 
                     color='green', alpha=0.3, label='Synthesis > Original')
    ax3.fill_between(freq_orig, 0, diff, where=(diff < 0), 
                     color='red', alpha=0.3, label='Synthesis < Original')
    ax3.set_xlabel('Frequency (Hz)')
    ax3.set_ylabel('Difference (dB)')
    ax3.set_title('Difference between average spectra')
    ax3.grid(True, alpha=0.3)
    ax3.legend()
    ax3.set_xlim(0, min(8000, sr/2))
    
    # Difference statistics
    mean_diff = np.mean(diff)
    max_diff = np.max(diff)
    min_diff = np.min(diff)
    std_diff = np.std(diff)
    
    # Display the statistics
    stats_text = (f"Mean difference: {mean_diff:.2f} dB\n"
                  f"Max: {max_diff:.2f} dB, Min: {min_diff:.2f} dB\n"
                  f"Standard deviation: {std_diff:.2f} dB\n"
                  f"Number of segments: {len(segments)}")
    
    fig.text(0.02, 0.02, stats_text, transform=fig.transFigure, fontsize=10,
             verticalalignment='bottom', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Comparative figure saved: {save_path}")
    else:
        plt.show()
    
    plt.close()
    
    # Display the main information
    print(f"\n=== SPECTRAL COMPARISON (segments > {threshold}) ===")
    print(f"Number of segments analyzed: {len(segments)}")
    
    # Compute the RMS spectral error
    spectral_error_rms = np.sqrt(np.mean(diff**2))
    spectral_error_mae = np.mean(np.abs(diff))
    
    print(f"RMS spectral error: {spectral_error_rms:.2f} dB")
    print(f"MAE spectral error: {spectral_error_mae:.2f} dB")
    
    # Analyze the differences by frequency bands
    bands = [
        (0, 500, 'Low (0-500 Hz)'),
        (500, 2000, 'Mid (500-2000 Hz)'),
        (2000, 5000, 'High (2-5 kHz)'),
        (5000, sr/2, 'Very high (>5 kHz)')
    ]
    
    print("\nAnalysis by frequency bands:")
    for low, high, name in bands:
        mask = (freq_orig >= low) & (freq_orig < high)
        if np.sum(mask) > 0:
            band_diff = diff[mask]
            band_mean = np.mean(band_diff)
            band_std = np.std(band_diff)
            print(f"  {name}: {band_mean:+.2f} ± {band_std:.2f} dB")


def resample_to_match(signal_to_resample: np.ndarray,
                      sr_source: int,
                      target_length: int,
                      sr_target: int,
                      method: str = 'kaiser_best') -> np.ndarray:
    """
    Resample a signal to exactly match the target frequency and duration

    Args:
        signal_to_resample: Signal to resample
        sr_source: Source sampling frequency
        target_length: Target number of samples (exact duration)
        sr_target: Target sampling frequency
        method: Resampling method
                - 'kaiser_best': high quality (default)
                - 'kaiser_fast': fast
                - 'scipy': uses scipy.signal.resample
                - 'linear': simple linear interpolation

    Returns:
        signal_resampled: Resampled signal with exact length
    """
    # Case 1: Same sampling frequency
    if sr_source == sr_target:
        # Adjust only the length
        if len(signal_to_resample) == target_length:
            return signal_to_resample
        elif len(signal_to_resample) < target_length:
            # Zero-padding
            return np.pad(signal_to_resample,
                         (0, target_length - len(signal_to_resample)),
                         mode='constant')
        else:
            # Truncation
            return signal_to_resample[:target_length]

    # Case 2: Different frequencies - resampling needed

    if method == 'scipy':
        # Method 1: scipy.signal.resample (FFT-based, very precise)
        # Resample directly to the target length
        signal_resampled = sig.resample(signal_to_resample, target_length)

    elif method == 'linear':
        # Method 2: Simple linear interpolation (fast but lower quality)
        old_indices = np.linspace(0, len(signal_to_resample) - 1,
                                 len(signal_to_resample))
        new_indices = np.linspace(0, len(signal_to_resample) - 1,
                                 target_length)
        signal_resampled = np.interp(new_indices, old_indices, signal_to_resample)

    else:
        # Method 3: librosa.resample (kaiser window, high quality)
        # Step 1: Resampling to the target frequency
        signal_resampled = librosa.resample(signal_to_resample,
                                           orig_sr=sr_source,
                                           target_sr=sr_target,
                                           res_type=method)

        # Step 2: Fine adjustment of the length
        current_length = len(signal_resampled)

        if current_length == target_length:
            pass  # Perfect!
        elif current_length < target_length:
            # Slightly too short: padding
            signal_resampled = np.pad(signal_resampled,
                                     (0, target_length - current_length),
                                     mode='edge')  # repeat last value
        else:
            # Slightly too long: adjust by interpolation
            old_indices = np.linspace(0, current_length - 1, current_length)
            new_indices = np.linspace(0, current_length - 1, target_length)
            signal_resampled = np.interp(new_indices, old_indices, signal_resampled)

    return signal_resampled


def compare_formant_structure(wav_original: str, wav_synthesis: str,
                              sr: Optional[int] = None,
                              frame_length: int = 512,
                              hop_length: int = 128,
                              lpc_order: int = 12,
                              smooth_window: int = 5,
                              distance_metric: str = 'rmse',
                              n_formants: int = 3,
                              auto_resample: bool = True,
                              resample_method: str = 'kaiser_best',
                              spectrogram_bandwidth: float = 300.0,
                              plot_spectrogram_correlation: bool = False,
                              analyze_peaks_threshold: float = 0.85,
                              show_comparative_spectra: bool = False) -> FormantMetrics:
    """
    Compare the formant structure of two audio signals
    
    Args:
        wav_original: Path to the original WAV file
        wav_synthesis: Path to the synthesized WAV file
        sr: Sampling frequency (None = auto, uses that of the original file)
        frame_length: Frame length for analysis (samples)
        hop_length: Hop between frames (samples)
        lpc_order: LPC analysis order (typically sr/1000 + 2)
        smooth_window: Formant smoothing window size
        distance_metric: 'rmse', 'mae', 'correlation' (determines the main metric)
        n_formants: Number of formants to compare (1-4)
        auto_resample: If True, automatically resample the synthesis signal
                       to match the original signal (exact frequency AND duration)
        resample_method: Resampling method ('kaiser_best', 'kaiser_fast',
                        'scipy', 'linear')
        spectrogram_bandwidth: Bandwidth for the spectrogram correlation computation (Hz)
        plot_spectrogram_correlation: If True, generate a plot of the time correlation
        analyze_peaks_threshold: Threshold to analyze high-correlation peaks (0.85 default)
        show_comparative_spectra: If True, generate a comparison of the average spectra of the high-correlation segments
    
    Returns:
        FormantMetrics: Object containing all the metrics
    """
    # Load the signals (without librosa automatic resampling)
    y_orig, sr_orig = librosa.load(wav_original, sr=None)
    y_synth, sr_synth = librosa.load(wav_synthesis, sr=None)

    print(f"Original signal: {len(y_orig)} samples @ {sr_orig} Hz")
    print(f"Synthesis signal: {len(y_synth)} samples @ {sr_synth} Hz")

    # Automatic resampling if requested
    if auto_resample and (sr_synth != sr_orig or len(y_synth) != len(y_orig)):
        print(f"Resampling the synthesis signal ({resample_method})...")
        y_synth = resample_to_match(y_synth, sr_synth, len(y_orig), sr_orig,
                                   method=resample_method)
        sr_synth = sr_orig
        print(f"After resampling: {len(y_synth)} samples @ {sr_synth} Hz")

    # Consistency check
    if sr_orig != sr_synth:
        raise ValueError(f"Different sampling rates: {sr_orig} vs {sr_synth}. "
                        f"Use auto_resample=True to correct it automatically.")

    sr = sr_orig

    # Apply the forced sr if specified (for analysis at a different frequency)
    if sr is not None and sr != sr_orig:
        print(f"Resampling both signals to {sr} Hz for analysis...")
        y_orig = librosa.resample(y_orig, orig_sr=sr_orig, target_sr=sr)
        y_synth = librosa.resample(y_synth, orig_sr=sr_synth, target_sr=sr)

    # Time alignment (just in case)
    min_len = min(len(y_orig), len(y_synth))
    y_orig = y_orig[:min_len]
    y_synth = y_synth[:min_len]

    # Automatic adjustment of lpc_order if necessary
    if lpc_order < 8:
        lpc_order = int(sr / 1000) + 2

    print(f"Analysis with sr={sr} Hz, LPC order={lpc_order}")

    # Formant extraction
    print("Extracting formants of the original signal...")
    formants_orig, voicing_orig = extract_formants_lpc(
        y_orig, sr, frame_length, hop_length, lpc_order, n_formants
    )

    print("Extracting formants of the synthesized signal...")
    formants_synth, voicing_synth = extract_formants_lpc(
        y_synth, sr, frame_length, hop_length, lpc_order, n_formants
    )

    # Trajectory smoothing
    print("Smoothing the formant trajectories...")
    formants_orig = smooth_formants(formants_orig, voicing_orig, smooth_window)
    formants_synth = smooth_formants(formants_synth, voicing_synth, smooth_window)

    # Mask for valid frames (voiced in both signals)
    valid_mask = voicing_orig & voicing_synth

    # Per-formant mask (remove NaN)
    valid_f1 = valid_mask & ~np.isnan(formants_orig[:, 0]) & ~np.isnan(formants_synth[:, 0])
    valid_f2 = valid_mask & ~np.isnan(formants_orig[:, 1]) & ~np.isnan(formants_synth[:, 1])
    valid_f3 = valid_mask & ~np.isnan(formants_orig[:, 2]) & ~np.isnan(formants_synth[:, 2])

    # Compute the per-formant metrics
    def compute_metrics(orig, synth, mask):
        if np.sum(mask) < 2:
            return np.nan, np.nan, np.nan, np.nan, np.nan, np.nan

        o = orig[mask]
        s = synth[mask]

        rmse = np.sqrt(np.mean((o - s)**2))
        mae = np.mean(np.abs(o - s))

        # Pearson correlation (raw trajectories)
        if np.std(o) > 0 and np.std(s) > 0:
            corr = np.corrcoef(o, s)[0, 1]
        else:
            corr = np.nan

        # Shape correlation (invariant to shift and scale)
        corr_shape, mean_shift, scale_factor = compute_shape_correlation(o, s)

        return rmse, mae, corr, corr_shape, mean_shift, scale_factor

    print("Computing the metrics...")
    rmse_f1, mae_f1, corr_f1, corr_shape_f1, shift_f1, scale_f1 = compute_metrics(
        formants_orig[:, 0], formants_synth[:, 0], valid_f1
    )
    rmse_f2, mae_f2, corr_f2, corr_shape_f2, shift_f2, scale_f2 = compute_metrics(
        formants_orig[:, 1], formants_synth[:, 1], valid_f2
    )
    rmse_f3, mae_f3, corr_f3, corr_shape_f3, shift_f3, scale_f3 = compute_metrics(
        formants_orig[:, 2], formants_synth[:, 2], valid_f3
    )

    # Global RMSE (over all frames valid for at least one formant)
    valid_any = valid_f1 | valid_f2 | valid_f3
    if np.sum(valid_any) > 0:
        diffs = []
        for i in range(n_formants):
            mask = valid_mask & ~np.isnan(formants_orig[:, i]) & ~np.isnan(formants_synth[:, i])
            if np.sum(mask) > 0:
                diffs.extend((formants_orig[mask, i] - formants_synth[mask, i]).tolist())
        rmse_global = np.sqrt(np.mean(np.array(diffs)**2))
    else:
        rmse_global = np.nan

    # Spectral distortion
    print("Computing the spectral distortion...")
    spectral_dist = compute_spectral_distortion(y_orig, y_synth, sr, frame_length, hop_length)

    # Broadband spectrogram correlation (with time trace)
    print("Computing the broadband spectrogram correlation...")
    spectrogram_corr, time_correlations, time_axis = compute_spectrogram_correlation(
        y_orig, y_synth, sr, bandwidth_hz=spectrogram_bandwidth, hop_length=hop_length
    )

    # Analysis of the high-correlation peaks
    high_corr_segments = []
    current_segment = []
    if time_correlations:
        peaks = analyze_correlation_peaks(time_correlations, time_axis, 
                                         threshold=analyze_peaks_threshold)
        
        if peaks:
            print(f"\n{'='*60}")
            print("ANALYSIS OF HIGH SPECTRAL CORRELATION PEAKS")
            print(f"{'='*60}")
            
            print(f"Threshold: {analyze_peaks_threshold}")
            print(f"Number of peaks detected: {len(peaks)}")
            print(f"Percentage of time above threshold: {100*len(peaks)/len(time_correlations):.1f}%")
            
            # Peak statistics
            peak_correlations = [corr for _, corr in peaks]
            peak_times = [time for time, _ in peaks]
            
            print(f"Peak mean: {np.mean(peak_correlations):.3f}")
            print(f"Maximum: {np.max(peak_correlations):.3f}")
            print(f"Median: {np.median(peak_correlations):.3f}")
            
            # Group contiguous peaks into segments
            # current_segment = []
            
            for time, corr in peaks:
                if not current_segment or time - current_segment[-1][0] < 0.05:  # 50ms gap
                    current_segment.append((time, corr))
                else:
                    if len(current_segment) >= 2:
                        high_corr_segments.append(current_segment)
                    current_segment = [(time, corr)]
            
            if len(current_segment) >= 2:
                high_corr_segments.append(current_segment)
            
            # DEBUG: Display what was found
            print(f"\nDEBUG: Number of segments detected: {len(high_corr_segments)}")
            if high_corr_segments:
                for i, seg in enumerate(high_corr_segments[:3]):
                    print(f"  Segment {i}: {len(seg)} points, duration: {seg[-1][0]-seg[0][0]:.3f}s")
            
            # Display the detected segments
            if high_corr_segments:
                print(f"\nHigh-correlation segments (≥ {analyze_peaks_threshold}):")
                segments_sorted = sorted(high_corr_segments, key=lambda x: np.mean([c for _, c in x]), reverse=True)
                
                for i, seg in enumerate(segments_sorted[:5]):
                    start_time = seg[0][0]
                    end_time = seg[-1][0]
                    duration = end_time - start_time
                    avg_corr = np.mean([corr for _, corr in seg])
                    
                    print(f"  Segment {i+1}: {start_time:.2f}s → {end_time:.2f}s "
                          f"(duration: {duration:.2f}s, mean corr: {avg_corr:.3f})")
                
                # Identify the longest segments
                longest_segments = sorted(high_corr_segments, key=len, reverse=True)[:3]
                print(f"\nLongest segments:")
                for i, seg in enumerate(longest_segments):
                    start_time = seg[0][0]
                    end_time = seg[-1][0]
                    duration = end_time - start_time
                    avg_corr = np.mean([corr for _, corr in seg])
                    print(f"  {i+1}. {duration:.2f}s at {start_time:.2f}-{end_time:.2f}s "
                          f"(mean corr: {avg_corr:.3f})")
            else:
                print(f"\nNo continuous segment found (need at least 2 consecutive points).")
                print(f"Isolated points detected: {len(peaks)}")
            
            # Comparison with the other metrics
            print(f"\nInterpretation:")
            if len(peaks) > 0.3 * len(time_correlations):
                print("  ✓ Excellent micro-temporal reproduction")
                print("  ✓ The acoustic details are well captured")
            elif len(peaks) > 0.1 * len(time_correlations):
                print("  ✓ Good reproduction on some segments")
                print("  ✓ The important transients are preserved")
            else:
                print("  ⚠ Low proportion of micro-temporal similarity")
                print("  ⚠ The fine details are poorly reproduced")
        else:
            print(f"\nNo correlation peak > {analyze_peaks_threshold} detected.")
            print(f"Maximum correlation: {np.max(time_correlations):.3f}")
            print(f"Mean correlation: {np.mean(time_correlations):.3f}")

    # Visualization generation
    if show_comparative_spectra:
        print(f"\n{'='*60}")
        print("GENERATING THE SPECTRAL VISUALIZATIONS")
        print(f"{'='*60}")
        
        if high_corr_segments:
            print(f"Generating the spectral comparison of the high-correlation segments...")
            print(f"Number of segments to analyze: {len(high_corr_segments)}")
            base_name = wav_synthesis.replace('.wav', '').replace('.WAV', '')
            save_path = f"{base_name}_comparative_spectra.png"
            
            plot_comparative_spectra(
                y_orig, y_synth, sr, 
                segments=high_corr_segments,
                bandwidth_hz=spectrogram_bandwidth,
                hop_length=hop_length,
                save_path=save_path,
                threshold=analyze_peaks_threshold
            )
        else:
            print("No high-correlation segment found for the spectral comparison.")
            print("Try lowering the threshold with the 'threshold' parameter.")
    
    # Create the result object
    metrics = FormantMetrics(
        rmse_f1=rmse_f1,
        rmse_f2=rmse_f2,
        rmse_f3=rmse_f3,
        rmse_global=rmse_global,
        correlation_f1=corr_f1,
        correlation_f2=corr_f2,
        correlation_f3=corr_f3,
        mae_f1=mae_f1,
        mae_f2=mae_f2,
        mae_f3=mae_f3,
        spectral_distortion=spectral_dist,
        valid_frames=int(np.sum(valid_mask)),
        correlation_shape_f1=corr_shape_f1,
        correlation_shape_f2=corr_shape_f2,
        correlation_shape_f3=corr_shape_f3,
        f1_mean_shift=shift_f1,
        f2_mean_shift=shift_f2,
        f3_mean_shift=shift_f3,
        f1_scale_factor=scale_f1,
        f2_scale_factor=scale_f2,
        f3_scale_factor=scale_f3,
        spectrogram_correlation=spectrogram_corr,
        time_correlations=time_correlations,
        time_axis=time_axis
    )

    # Display the time-correlation plot if requested
    if plot_spectrogram_correlation:
        print("\nGenerating the time-correlation plot...")
        base_name = wav_synthesis.replace('.wav', '').replace('.WAV', '')
        save_path = f"{base_name}_spectrogram_correlation.png"
        metrics.plot_time_correlations(save_path=save_path)

    return metrics


def export_metrics_to_dict(metrics: FormantMetrics) -> Dict:
    """Export the metrics as a dictionary"""
    return {
        'rmse_f1': metrics.rmse_f1,
        'rmse_f2': metrics.rmse_f2,
        'rmse_f3': metrics.rmse_f3,
        'rmse_global': metrics.rmse_global,
        'correlation_f1': metrics.correlation_f1,
        'correlation_f2': metrics.correlation_f2,
        'correlation_f3': metrics.correlation_f3,
        'mae_f1': metrics.mae_f1,
        'mae_f2': metrics.mae_f2,
        'mae_f3': metrics.mae_f3,
        'spectral_distortion': metrics.spectral_distortion,
        'valid_frames': metrics.valid_frames,
        'correlation_shape_f1': metrics.correlation_shape_f1,
        'correlation_shape_f2': metrics.correlation_shape_f2,
        'correlation_shape_f3': metrics.correlation_shape_f3,
        'f1_mean_shift': metrics.f1_mean_shift,
        'f2_mean_shift': metrics.f2_mean_shift,
        'f3_mean_shift': metrics.f3_mean_shift,
        'f1_scale_factor': metrics.f1_scale_factor,
        'f2_scale_factor': metrics.f2_scale_factor,
        'f3_scale_factor': metrics.f3_scale_factor,
        'spectrogram_correlation': metrics.spectrogram_correlation,
        'time_correlations_stats': {
            'mean': np.mean(metrics.time_correlations) if metrics.time_correlations else np.nan,
            'median': np.median(metrics.time_correlations) if metrics.time_correlations else np.nan,
            'std': np.std(metrics.time_correlations) if metrics.time_correlations else np.nan,
            'max': np.max(metrics.time_correlations) if metrics.time_correlations else np.nan,
            'min': np.min(metrics.time_correlations) if metrics.time_correlations else np.nan,
            'peaks_above_085': sum(1 for c in metrics.time_correlations if c > 0.85) if metrics.time_correlations else 0,
            'peaks_above_090': sum(1 for c in metrics.time_correlations if c > 0.90) if metrics.time_correlations else 0,
            'percent_time_above_085': 100 * sum(1 for c in metrics.time_correlations if c > 0.85) / len(metrics.time_correlations) if metrics.time_correlations else 0,
            'percent_time_above_090': 100 * sum(1 for c in metrics.time_correlations if c > 0.90) / len(metrics.time_correlations) if metrics.time_correlations else 0,
        }
    }


if __name__ == "__main__":
    import sys
    import os

    if len(sys.argv) >= 3:
        wav_orig = sys.argv[1]
        wav_synth = sys.argv[2]
        
        # Optional parameters with default values
        plot_graph = False
        peak_threshold = 0.85
        plot_spectra = False
        
        # Parameter 3: correlation plot display
        if len(sys.argv) >= 4:
            plot_arg = sys.argv[3].lower()
            plot_graph = plot_arg in ['true', '1', 'yes', 'y', 'plot', 'show']
        
        # Parameter 4: threshold for the peak analysis
        if len(sys.argv) >= 5:
            try:
                peak_threshold = float(sys.argv[4])
            except ValueError:
                print(f"Warning: invalid threshold '{sys.argv[4]}', using 0.85 default")
        
        # Parameter 5: spectral comparison display
        if len(sys.argv) >= 6:
            spectra_arg = sys.argv[5].lower()
            plot_spectra = spectra_arg in ['true', '1', 'yes', 'y', 'spectra', 'spectral']

        print(f"\n{'='*60}")
        print(f"Formant comparison with peak analysis (> {peak_threshold})")
        print(f"Original  : {wav_orig}")
        print(f"Synthesis : {wav_synth}")
        print(f"{'='*60}\n")

        metrics = compare_formant_structure(
            wav_orig,
            wav_synth,
            frame_length=512,
            hop_length=128,
            lpc_order=14,
            smooth_window=5,
            spectrogram_bandwidth=300.0,
            plot_spectrogram_correlation=plot_graph,
            analyze_peaks_threshold=peak_threshold,
            show_comparative_spectra=True # plot_spectra
        )

        print(metrics)
        
        # Automatically save the correlation plot
        if not plot_graph and metrics.time_correlations:
            print("\nAutomatic save of the time-correlation plot...")
            base_name = wav_synth.replace('.wav', '').replace('.WAV', '')
            save_path = f"{base_name}_spectrogram_correlation.png"
            metrics.plot_time_correlations(save_path=save_path)

    else:
        print("Usage: python VLAMmetrics5.py original.wav synthesis.wav [plot_corr] [threshold] [plot_spectra]")
        print("\nArguments:")
        print("  original.wav  : Path to the original audio file")
        print("  synthesis.wav : Path to the synthesized audio file")
        print("  plot_corr     : (optional) 'true' to display the correlation plot (default: false)")
        print("  threshold     : (optional) Threshold for the peak analysis (default: 0.85)")
        print("  plot_spectra  : (optional) 'true' to display the spectral comparison (default: false)")
        print("\nExemples:")
        print("  python VLAMmetrics5.py essai.wav essai_env.wav")
        print("  python VLAMmetrics5.py essai.wav essai_env.wav true 0.7")
        print("  python VLAMmetrics5.py essai.wav essai_env.wav true 0.7 true")
        print("\nOr import into your code:")
        print("  from VLAMmetrics5 import compare_formant_structure")
        print("  metrics = compare_formant_structure('orig.wav', 'synth.wav',")
        print("              plot_spectrogram_correlation=True,")
        print("              analyze_peaks_threshold=0.7,")
        print("              show_comparative_spectra=True)")