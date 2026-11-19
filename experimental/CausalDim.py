import numpy as np
import matplotlib.pyplot as plt
from scipy import signal, stats
from scipy.fft import fft, fftfreq
from sklearn.decomposition import PCA
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional
import warnings
from scipy.stats import pearsonr
import scipy.io
from pathlib import Path
from scipy.io import wavfile
from scipy.interpolate import interp1d
import librosa

def interpolate_nans(data):
    for i in range(data.shape[1]):
        col = data[:, i]
        nans = np.isnan(col)
        if np.any(nans):
            not_nans = ~nans
            col[nans] = np.interp(np.flatnonzero(nans), np.flatnonzero(not_nans), col[not_nans])
            data[:, i] = col
    return data

def read_audio_waveform(audio_path):
    """Reads a WAV file and returns the normalized signal + sampling rate."""
    sr, audio = wavfile.read(audio_path)
    if len(audio.shape) > 1:
        audio = audio[:, 0]
    audio = audio.astype(np.float32)
    if np.max(np.abs(audio)) > 0:
        audio /= np.max(np.abs(audio))
    return audio, sr

def read_ema_npy_or_mat(file_path):
    file_path = Path(file_path)
    if file_path.suffix == ".npy":
        ema_dict = np.load(file_path, allow_pickle=True).item()
        if "params_phase_100" in ema_dict:
            data = np.array(ema_dict["params_phase_100"])
            print(f"→ {file_path.name}: format params_phase_100 {data.shape}")
            return data
        elif "params_100" in ema_dict:
            data = np.array(ema_dict["params_100"])
            print(f"→ {file_path.name}: format params_100 {data.shape}")
            return data
        else:
            arr_list = []
            for ch in ema_dict.keys():
                arr = np.array(ema_dict[ch])
                if arr.ndim == 1:
                    arr = arr[:, None]
                arr_list.append(arr[:, :2])
            data = np.hstack(arr_list)
            print(f"→ {file_path.name}: {len(arr_list)} sensors, shape={data.shape}")
            return data

    elif file_path.suffix == ".mat":
        mat = scipy.io.loadmat(file_path)
        ema_key = [k for k in mat.keys() if not k.startswith("__")][0]
        ema_struct = mat[ema_key]
        channels = ["TT", "TD", "TB", "JAW", "UL", "LL"]
        arr_list = []
        for ch in channels:
            names = [ema_struct[0, j]["NAME"][0] for j in range(ema_struct.shape[1])]
            if ch in names:
                idx = names.index(ch)
                sig = np.array(ema_struct[0, idx]["SIGNAL"], dtype=float)
                if sig.ndim == 1:
                    sig = sig[:, None]
                arr_list.append(sig[:, :2])
        data = np.hstack(arr_list)
        return interpolate_nans(data)
    else:
        raise ValueError(f"Unsupported format: {file_path.suffix}")

def read_audio_waveform(audio_path):
    """
    Reads an audio file and returns the data and the sampling rate
    """
    sr, audio = wavfile.read(audio_path)
    return audio, sr

def extract_mfcc_features(audio_data, audio_sample_rate, target_fs=100, n_mfcc=12):
    """
    Extracts the MFCCs and resamples them to the target frequency
    """
    # Convert to mono if necessary
    if len(audio_data.shape) > 1:
        audio_data = np.mean(audio_data, axis=1)
    
    # Normalize the audio signal
    audio_data = audio_data.astype(np.float32)
    audio_data /= np.max(np.abs(audio_data))
    
    # Parameters for MFCC extraction
    hop_length = int(audio_sample_rate / target_fs)  # To get ~100 Hz
    n_fft = min(2048, len(audio_data))  # Suitable FFT size
    
    # MFCC extraction
    mfccs = librosa.feature.mfcc(
        y=audio_data,
        sr=audio_sample_rate,
        n_mfcc=n_mfcc,
        n_fft=n_fft,
        hop_length=hop_length,
        htk=True
    )
    
    return mfccs, hop_length

def align_mfcc_to_ema(mfccs, ema_length, original_hop_length, audio_sample_rate, target_fs=100):
    """
    Aligns the MFCCs to the length of the EMA data
    """
    n_coeffs, n_frames = mfccs.shape
    
    # Compute the time of each MFCC frame
    frame_times = np.arange(n_frames) * (original_hop_length / audio_sample_rate)
    
    # Target times for the EMA
    target_times = np.linspace(0, frame_times[-1], ema_length)
    
    # Interpolate each MFCC coefficient
    mfcc_aligned = np.zeros((n_coeffs, ema_length))
    
    for i in range(n_coeffs):
        interpolator = interp1d(frame_times, mfccs[i, :], 
                              kind='linear', 
                              bounds_error=False, 
                              fill_value=(mfccs[i, 0], mfccs[i, -1]))
        mfcc_aligned[i, :] = interpolator(target_times)
    
    return mfcc_aligned.T  # Transpose to get (ema_length, n_coeffs)

def complete_mfcc_extraction(audio_data, audio_sample_rate, ema_shape, target_fs=100, n_mfcc=12):
    """
    Full pipeline for MFCC extraction and alignment
    WITHOUT the delta coefficients
    """
    print("Extracting MFCCs...")
    
    # Extract the raw MFCCs
    mfccs, hop_length = extract_mfcc_features(audio_data, audio_sample_rate, target_fs, n_mfcc)
    
    print(f"Raw MFCCs: {mfccs.shape} (coeffs x frames)")
    
    # Align to the EMA length
    ema_length = ema_shape[0]
    mfcc_aligned = align_mfcc_to_ema(mfccs, ema_length, hop_length, audio_sample_rate, target_fs)
    
    print(f"Aligned MFCCs: {mfcc_aligned.shape}")
    
    return mfcc_aligned

def compare_audio_ema_dimensionality(audio_file_path, ema_data, n_mfcc=12):
    """
    Main function to compare audio-EMA dimensionality
    """
    # Load the audio
    audio_data, audio_sample_rate = read_audio_waveform(audio_file_path)
    
    print(f"Audio loaded: {len(audio_data)} points at {audio_sample_rate} Hz")
    print(f"EMA data: {ema_data.shape}")
    
    # Extract the aligned MFCCs
    mfcc_features = complete_mfcc_extraction(
        audio_data, 
        audio_sample_rate, 
        ema_data.shape,
        n_mfcc=n_mfcc
    )
    
    return mfcc_features

@dataclass
class CausalValidationReport:
    """Causal validation report between EMA and MFCC dimensionality"""
    is_causal: bool
    confidence: float
    correlation_metrics: Dict[str, float]
    temporal_alignment: Dict[str, float]
    spectral_coherence: Dict[str, float]
    granger_causality: Optional[Dict[str, float]]
    recommendations: List[str]

def causal_oscillation_validation_mfcc(
    ema_data: np.ndarray,
    mfcc_features: np.ndarray,
    window_size: int,
    step_size: int,
    fs: float = 100.0
) -> CausalValidationReport:
    """
    Causal validation of dimensionality oscillations by matching with MFCCs

    Parameters:
    -----------
    ema_data : ndarray (n_samples, n_sensors)
        EMA articulatory data
    mfcc_features : ndarray (n_samples, 12)
        12 extracted MFCC coefficients
    window_size : int
        Window size in EMA samples
    step_size : int
        Sliding step in EMA samples
    fs : float
        EMA sampling frequency (Hz)
    """
    
    # ============================================================================
    # PREPROCESSING AND TEMPORAL ALIGNMENT
    # ============================================================================
    
    print("🔍 MFCC CAUSAL VALIDATION - Temporal alignment...")
    
    # Ensure the same length
    min_length = min(ema_data.shape[0], mfcc_features.shape[0])
    ema_data = ema_data[:min_length, :]
    mfcc_features = mfcc_features[:min_length, :]
    
    # Compute the EMA effective dimensionality
    d_eff_ema, times_ema = compute_entropy_dimensionality(ema_data.T, window_size, step_size, fs)
    
    # Compute the MFCC effective dimensionality
    d_eff_mfcc, times_mfcc = compute_entropy_dimensionality(mfcc_features.T, window_size, step_size, fs)
    
    # Ensure temporal alignment
    min_time_length = min(len(d_eff_ema), len(d_eff_mfcc))
    d_eff_ema = d_eff_ema[:min_time_length]
    d_eff_mfcc = d_eff_mfcc[:min_time_length]
    
    print(f"EMA dimensionality: {len(d_eff_ema)} points")
    print(f"MFCC dimensionality: {len(d_eff_mfcc)} points")
    
    # ============================================================================
    # TEMPORAL CORRELATION ANALYSIS
    # ============================================================================
    
    print("📊 Temporal correlation analysis...")
    
    correlation_metrics = {}
    
    # 1. Direct correlation between dimensionalities
    direct_corr = np.corrcoef(d_eff_ema, d_eff_mfcc)[0, 1]
    correlation_metrics['correlation_directe'] = direct_corr
    
    # 2. Cross-correlation with optimal lag search
    max_lag = int(0.5 * fs / step_size)  # Max lag of 500ms
    lags = np.arange(-max_lag, max_lag + 1)
    cross_corr = np.array([
        np.corrcoef(
            np.roll(d_eff_ema, lag)[max_lag:-max_lag] if lag != 0 else d_eff_ema[max_lag:-max_lag],
            d_eff_mfcc[max_lag:-max_lag]
        )[0, 1] 
        for lag in lags
    ])
    
    best_lag_idx = np.argmax(np.abs(cross_corr))
    best_lag = lags[best_lag_idx]
    best_cross_corr = cross_corr[best_lag_idx]
    
    correlation_metrics['correlation_croisee_max'] = best_cross_corr
    correlation_metrics['decalage_optimal_ech'] = best_lag
    correlation_metrics['decalage_optimal_ms'] = best_lag * step_size * 1000 / fs
    
    # 3. Correlation on the derivatives (changes)
    d_eff_ema_diff = np.diff(d_eff_ema)
    d_eff_mfcc_diff = np.diff(d_eff_mfcc)
    min_diff_length = min(len(d_eff_ema_diff), len(d_eff_mfcc_diff))
    if min_diff_length > 1:
        diff_corr = np.corrcoef(d_eff_ema_diff[:min_diff_length], 
                               d_eff_mfcc_diff[:min_diff_length])[0, 1]
    else:
        diff_corr = 0
    correlation_metrics['correlation_derivees'] = diff_corr
    
    # ============================================================================
    # ADVANCED TEMPORAL ANALYSIS
    # ============================================================================
    
    print("⏱️ Advanced temporal analysis...")
    
    temporal_alignment = {}
    
    # 1. Temporal coherence of peaks
    d_eff_ema_peaks = find_significant_peaks(d_eff_ema, height_ratio=0.3)
    d_eff_mfcc_peaks = find_significant_peaks(d_eff_mfcc, height_ratio=0.3)
    
    if len(d_eff_ema_peaks) > 0 and len(d_eff_mfcc_peaks) > 0:
        # Compute the delays between peaks
        peak_delays = []
        for ema_peak in d_eff_ema_peaks[:min(10, len(d_eff_ema_peaks))]:
            closest_mfcc_peak = find_closest_peak(d_eff_mfcc_peaks, ema_peak)
            if closest_mfcc_peak is not None:
                delay = (closest_mfcc_peak - ema_peak) * step_size * 1000 / fs
                peak_delays.append(delay)
        
        if peak_delays:
            temporal_alignment['delai_moyen_pics_ms'] = np.mean(peak_delays)
            temporal_alignment['std_delai_pics_ms'] = np.std(peak_delays)
            temporal_alignment['proportion_pics_alignes'] = len(peak_delays) / len(d_eff_ema_peaks)
    
    # 2. Phase analysis
    phase_sync = compute_phase_synchronization(d_eff_ema, d_eff_mfcc)
    temporal_alignment['synchronisation_phase'] = phase_sync
    
    # ============================================================================
    # SPECTRAL AND COHERENCE ANALYSIS
    # ============================================================================
    
    print("📡 Spectral analysis and coherence...")
    
    spectral_coherence = {}
    
    # 1. Spectral coherence
    freq_coherence, coh_magnitude = compute_spectral_coherence(
        d_eff_ema, d_eff_mfcc, fs/step_size
    )
    
    # Coherence in the frequency bands relevant to speech
    freq_bands = {
        'rythme_phrastique': (0.2, 0.5),
        'rythme_syllabique': (0.5, 2.0),
        'micro_prosodie': (2.0, 10.0)
    }
    
    for band_name, (f_low, f_high) in freq_bands.items():
        band_mask = (freq_coherence >= f_low) & (freq_coherence <= f_high)
        if np.any(band_mask):
            band_coherence = np.mean(coh_magnitude[band_mask])
            spectral_coherence[f'coherence_{band_name}'] = band_coherence
    
    spectral_coherence['coherence_moyenne'] = np.mean(coh_magnitude)
    spectral_coherence['coherence_max'] = np.max(coh_magnitude)
    spectral_coherence['frequence_coherence_max'] = freq_coherence[np.argmax(coh_magnitude)]
    
    # 2. Spectral similarity
    d_eff_ema_freq, d_eff_ema_psd = compute_spectrum(d_eff_ema, fs/step_size)
    d_eff_mfcc_freq, d_eff_mfcc_psd = compute_spectrum(d_eff_mfcc, fs/step_size)
    
    # Interpolation to compare over the same frequencies
    if len(d_eff_ema_freq) > 0 and len(d_eff_mfcc_freq) > 0:
        common_freq = np.linspace(0, min(d_eff_ema_freq[-1], d_eff_mfcc_freq[-1]), 100)
        d_eff_ema_psd_interp = np.interp(common_freq, d_eff_ema_freq, d_eff_ema_psd)
        d_eff_mfcc_psd_interp = np.interp(common_freq, d_eff_mfcc_freq, d_eff_mfcc_psd)
        
        spectral_similarity = np.corrcoef(d_eff_ema_psd_interp, d_eff_mfcc_psd_interp)[0, 1]
        spectral_coherence['similarite_spectrale'] = spectral_similarity
    else:
        spectral_coherence['similarite_spectrale'] = 0.0
    
    # ============================================================================
    # GRANGER CAUSALITY TEST (SIMPLIFIED)
    # ============================================================================
    
    print("🔗 Causality test (simplified Granger)...")
    
    granger_causality = {}
    
    try:
        # Simplified causality test based on prediction
        granger_score_ema_to_mfcc = compute_granger_causality_simple(d_eff_ema, d_eff_mfcc)
        granger_score_mfcc_to_ema = compute_granger_causality_simple(d_eff_mfcc, d_eff_ema)
        
        granger_causality['score_causalite_ema_vers_mfcc'] = granger_score_ema_to_mfcc
        granger_causality['score_causalite_mfcc_vers_ema'] = granger_score_mfcc_to_ema
        granger_causality['causalite_dominante'] = 'EMA → MFCC' if granger_score_ema_to_mfcc > granger_score_mfcc_to_ema else 'MFCC → EMA'
        granger_causality['difference_causalite'] = abs(granger_score_ema_to_mfcc - granger_score_mfcc_to_ema)
        
    except Exception as e:
        granger_causality['erreur'] = str(e)
    
    # ============================================================================
    # SUMMARY AND DECISION
    # ============================================================================
    
    print("🎯 Summarizing results...")
    
    # Composite confidence score
    confidence_indicators = []
    
    # 1. Temporal correlation (strong weight)
    if abs(best_cross_corr) > 0.7:
        confidence_indicators.append(0.9)
    elif abs(best_cross_corr) > 0.5:
        confidence_indicators.append(0.7)
    elif abs(best_cross_corr) > 0.3:
        confidence_indicators.append(0.4)
    else:
        confidence_indicators.append(0.1)
    
    # 2. Spectral coherence (medium weight)
    if spectral_coherence['coherence_moyenne'] > 0.6:
        confidence_indicators.append(0.8)
    elif spectral_coherence['coherence_moyenne'] > 0.4:
        confidence_indicators.append(0.6)
    elif spectral_coherence['coherence_moyenne'] > 0.2:
        confidence_indicators.append(0.3)
    else:
        confidence_indicators.append(0.1)
    
    # 3. Temporal alignment (medium weight)
    if 'proportion_pics_alignes' in temporal_alignment:
        if temporal_alignment['proportion_pics_alignes'] > 0.7:
            confidence_indicators.append(0.8)
        elif temporal_alignment['proportion_pics_alignes'] > 0.5:
            confidence_indicators.append(0.6)
        else:
            confidence_indicators.append(0.3)
    
    # 4. Granger causality (weak weight)
    if granger_causality.get('difference_causalite', 0) > 0.2:
        confidence_indicators.append(0.7)
    elif granger_causality.get('difference_causalite', 0) > 0.1:
        confidence_indicators.append(0.5)
    else:
        confidence_indicators.append(0.2)
    
    confidence = np.mean(confidence_indicators) if confidence_indicators else 0.0
    
    # Decision based on strict criteria
    is_causal = (
        abs(best_cross_corr) > 0.5 and
        spectral_coherence['coherence_moyenne'] > 0.3 and
        confidence > 0.6
    )
    
    # ============================================================================
    # RECOMMENDATIONS
    # ============================================================================
    
    recommendations = []
    
    if is_causal:
        dominant_direction = granger_causality.get('causalite_dominante', 'Indeterminate')
        if dominant_direction == 'EMA → MFCC':
            recommendations.append("✅ Strong evidence of a causal relationship: EMA → MFCC")
            recommendations.append("🎯 Articulatory dimensionality precedes acoustic dimensionality")
        else:
            recommendations.append("✅ Inverse relationship detected: MFCC → EMA")
            recommendations.append("🎯 Acoustic dimensionality precedes articulatory dimensionality")
        
        if spectral_coherence['coherence_moyenne'] > 0.6:
            recommendations.append("📊 Excellent spectral coherence in the speech bands")
    else:
        if abs(best_cross_corr) < 0.3:
            recommendations.append("❌ Low correlation between EMA and MFCC dimensionalities")
        if spectral_coherence['coherence_moyenne'] < 0.2:
            recommendations.append("❌ Low spectral coherence")
        if confidence < 0.4:
            recommendations.append("💡 Consider other acoustic representations (formants, prosody)")
    
    # Specific recommendation on the delay
    if 'delai_moyen_pics_ms' in temporal_alignment:
        delay = temporal_alignment['delai_moyen_pics_ms']
        if abs(delay) < 50:
            recommendations.append("⏱️ Short temporal delay - direct relationship likely")
        elif delay > 0:
            recommendations.append(f"⏱️ EMA dimensionality precedes MFCC by {delay:.0f}ms")
        else:
            recommendations.append(f"⏱️ MFCC dimensionality precedes EMA by {abs(delay):.0f}ms")
    
    # Recommendation based on Granger
    if 'difference_causalite' in granger_causality:
        diff = granger_causality['difference_causalite']
        if diff > 0.3:
            dom_dir = granger_causality['causalite_dominante']
            recommendations.append(f"🔗 Causality {dom_dir} strongly suggested (Δ={diff:.2f})")
    
    return CausalValidationReport(
        is_causal=is_causal,
        confidence=confidence,
        correlation_metrics=correlation_metrics,
        temporal_alignment=temporal_alignment,
        spectral_coherence=spectral_coherence,
        granger_causality=granger_causality,
        recommendations=recommendations
    )

# ============================================================================
# MFCC-SPECIFIC ANALYSIS FUNCTIONS
# ============================================================================

def compute_mfcc_dimensionality(mfcc_features: np.ndarray, window_size: int, step_size: int, fs: float = 100.0):
    """
    Compute the effective dimensionality of the MFCC features
    """
    # Transpose to get (n_channels, n_samples)
    mfcc_transposed = mfcc_features.T
    
    # Compute the effective dimensionality
    d_eff, times = compute_entropy_dimensionality(mfcc_transposed, window_size, step_size, fs)
    
    return d_eff, times

def analyze_mfcc_ema_correlations(mfcc_features: np.ndarray, ema_data: np.ndarray):
    """
    Analyze the correlations between each MFCC coefficient and each EMA sensor
    """
    n_mfcc = mfcc_features.shape[1]
    n_ema = ema_data.shape[1]
    
    correlation_matrix = np.zeros((n_mfcc, n_ema))
    
    for i in range(n_mfcc):
        for j in range(n_ema):
            corr, _ = pearsonr(mfcc_features[:, i], ema_data[:, j])
            correlation_matrix[i, j] = corr
    
    return correlation_matrix

# ============================================================================
# HELPER FUNCTIONS (kept from the original version)
# ============================================================================

def compute_entropy_dimensionality(data, window_size, step_size, fs):
    """Compute the effective dimension via Shannon entropy"""
    n_channels, n_samples = data.shape
    
    if window_size > n_samples:
        window_size = max(10, n_samples // 2)
    if step_size <= 0:
        step_size = 1
    
    n_windows = max(1, (n_samples - window_size) // step_size + 1)
    
    d_effs = []
    times = []
    
    for i in range(n_windows):
        start = i * step_size
        end = start + window_size
        
        if end > n_samples:
            break
            
        window = data[:, start:end]
        
        try:
            window_centered = window - np.mean(window, axis=1, keepdims=True)
            pca = PCA()
            pca.fit(window_centered.T)
            eigvals = pca.explained_variance_ratio_
            eigvals = eigvals[eigvals > 1e-10]
            
            if len(eigvals) == 0:
                d_effs.append(np.nan)
            else:
                p = eigvals / eigvals.sum()
                H = -np.sum(p * np.log(p + 1e-10))
                d_eff = np.exp(H)
                d_effs.append(d_eff)
                
            times.append((start + end) / 2)
            
        except Exception:
            d_effs.append(np.nan)
            times.append((start + end) / 2)
    
    valid_mask = ~np.isnan(d_effs)
    if np.any(valid_mask):
        d_effs = np.array(d_effs)[valid_mask]
        times = np.array(times)[valid_mask]
    else:
        d_effs = np.array([])
        times = np.array([])
        
    return d_effs, times

def find_significant_peaks(signal_data, height_ratio=0.3, min_distance=5):
    """Find the significant peaks in a signal"""
    if len(signal_data) == 0:
        return []
    
    height_threshold = np.max(signal_data) * height_ratio
    peaks, _ = signal.find_peaks(signal_data, height=height_threshold, distance=min_distance)
    
    return peaks

def find_closest_peak(peaks_array, target_index, max_distance=20):
    """Find the peak closest to a target index"""
    if len(peaks_array) == 0:
        return None
    
    distances = np.abs(peaks_array - target_index)
    min_distance_idx = np.argmin(distances)
    
    if distances[min_distance_idx] <= max_distance:
        return peaks_array[min_distance_idx]
    else:
        return None

def compute_phase_synchronization(signal1, signal2):
    """Compute the phase synchronization between two signals"""
    if len(signal1) != len(signal2) or len(signal1) < 10:
        return 0.0
    
    # Compute the instantaneous phase via the Hilbert transform
    analytic_signal1 = signal.hilbert(signal1)
    analytic_signal2 = signal.hilbert(signal2)
    
    phase1 = np.unwrap(np.angle(analytic_signal1))
    phase2 = np.unwrap(np.angle(analytic_signal2))
    
    # Phase difference
    phase_diff = phase1 - phase2
    
    # Phase synchronization (1 = perfect, 0 = none)
    phase_sync = np.abs(np.mean(np.exp(1j * phase_diff)))
    
    return phase_sync

def compute_spectral_coherence(signal1, signal2, fs):
    """Compute the spectral coherence between two signals"""
    min_len = min(len(signal1), len(signal2))
    if min_len < 8:
        return np.array([0]), np.array([0])
    
    signal1 = signal1[:min_len]
    signal2 = signal2[:min_len]
    
    try:
        freqs, coh = signal.coherence(signal1, signal2, fs=fs, nperseg=min(64, min_len//4))
        return freqs, coh
    except:
        return np.array([0]), np.array([0])

def compute_spectrum(signal_data, fs):
    """Compute the power spectrum"""
    if len(signal_data) == 0:
        return np.array([]), np.array([])
    
    try:
        signal_detrended = signal.detrend(signal_data)
        freqs, psd = signal.welch(signal_detrended, fs=fs, nperseg=min(64, len(signal_data)//4))
        return freqs, psd
    except:
        n = len(signal_data)
        freqs = np.fft.rfftfreq(n, 1/fs)
        psd = np.abs(np.fft.rfft(signal_detrended))**2 / n
        return freqs, psd

def compute_granger_causality_simple(x, y, max_lag=5):
    """
    Simplified Granger causality test
    Returns a score between 0 and 1 indicating to what extent x causes y
    """
    if len(x) != len(y) or len(x) < max_lag * 3:
        return 0.5
    
    n = len(x)
    
    try:
        # Model 1: y(t) = f(y(t-1), y(t-2), ...)
        X_lag = np.zeros((n - max_lag, max_lag))
        for lag in range(1, max_lag + 1):
            X_lag[:, lag-1] = y[max_lag - lag:n - lag]
        
        y_target = y[max_lag:]
        
        # Model fitting
        coeffs_y = np.linalg.lstsq(X_lag, y_target, rcond=None)[0]
        y_pred_y = X_lag @ coeffs_y
        mse_y = np.mean((y_target - y_pred_y)**2)
        
        # Model 2: y(t) = f(y(t-1), y(t-2), ..., x(t-1), x(t-2), ...)
        X_lag_combined = np.zeros((n - max_lag, 2 * max_lag))
        for lag in range(1, max_lag + 1):
            X_lag_combined[:, lag-1] = y[max_lag - lag:n - lag]
            X_lag_combined[:, max_lag + lag - 1] = x[max_lag - lag:n - lag]
        
        coeffs_combined = np.linalg.lstsq(X_lag_combined, y_target, rcond=None)[0]
        y_pred_combined = X_lag_combined @ coeffs_combined
        mse_combined = np.mean((y_target - y_pred_combined)**2)
        
        # Causality score (relative improvement)
        if mse_y > 0:
            granger_score = max(0, (mse_y - mse_combined) / mse_y)
        else:
            granger_score = 0.5
            
        return min(1.0, granger_score)
    
    except:
        return 0.5

# ============================================================================
# MFCC-SPECIFIC VISUALIZATION
# ============================================================================

def plot_mfcc_causal_validation_results(ema_data, mfcc_features, d_eff_ema, d_eff_mfcc, times, report):
    """Generate full visualizations of the MFCC causal validation results"""
    
    fig, axes = plt.subplots(3, 2, figsize=(15, 12))
    
    # 1. Superimposed temporal signals
    ax1 = axes[0, 0]
    time_axis = times * 1000 / 100  # Convert to ms (if fs=100Hz)
    
    ax1.plot(time_axis, d_eff_ema, 'b-', linewidth=2, label='EMA effective dimension')
    ax1.set_ylabel('EMA dimension', color='b')
    ax1.tick_params(axis='y', labelcolor='b')
    ax1.grid(True, alpha=0.3)
    
    ax1_twin = ax1.twinx()
    ax1_twin.plot(time_axis, d_eff_mfcc, 'r-', alpha=0.7, label='MFCC effective dimension')
    ax1_twin.set_ylabel('MFCC dimension', color='r')
    ax1_twin.tick_params(axis='y', labelcolor='r')
    
    ax1.set_xlabel('Time (ms)')
    ax1.set_title('EMA vs MFCC effective dimension')
    ax1.legend(loc='upper left')
    ax1_twin.legend(loc='upper right')
    
    # 2. Cross-correlation
    ax2 = axes[0, 1]
    max_lag = int(0.5 * 100 / 2)  # 500ms at 100Hz with step=2
    lags = np.arange(-max_lag, max_lag + 1)
    lag_times = lags * 2 * 1000 / 100  # Convert to ms
    
    cross_corr = []
    for lag in lags:
        corr = np.corrcoef(
            np.roll(d_eff_ema, lag)[max_lag:-max_lag] if lag != 0 else d_eff_ema[max_lag:-max_lag],
            d_eff_mfcc[max_lag:-max_lag]
        )[0, 1]
        cross_corr.append(corr)
    
    ax2.plot(lag_times, cross_corr, 'g-', linewidth=2)
    ax2.axvline(0, color='k', linestyle='--', alpha=0.5)
    best_lag_ms = report.correlation_metrics['decalage_optimal_ms']
    ax2.axvline(best_lag_ms, color='r', linestyle='--', 
                label=f'Optimal lag: {best_lag_ms:.0f}ms')
    ax2.set_xlabel('Lag (ms)')
    ax2.set_ylabel('Correlation')
    ax2.set_title('EMA-MFCC Cross-Correlation')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # 3. Spectral coherence
    ax3 = axes[1, 0]
    freqs, coh = compute_spectral_coherence(d_eff_ema, d_eff_mfcc, 100/2)
    ax3.plot(freqs, coh, 'purple', linewidth=2)
    ax3.set_xlabel('Frequency (Hz)')
    ax3.set_ylabel('Coherence')
    ax3.set_title('EMA-MFCC Spectral Coherence')
    ax3.set_xlim([0, 10])
    ax3.grid(True, alpha=0.3)
    
    # 4. Compared spectra
    ax4 = axes[1, 1]
    d_eff_ema_freq, d_eff_ema_psd = compute_spectrum(d_eff_ema, 100/2)
    d_eff_mfcc_freq, d_eff_mfcc_psd = compute_spectrum(d_eff_mfcc, 100/2)
    
    ax4.semilogy(d_eff_ema_freq, d_eff_ema_psd, 'b-', label='EMA', alpha=0.7)
    ax4.semilogy(d_eff_mfcc_freq, d_eff_mfcc_psd, 'r-', label='MFCC', alpha=0.7)
    ax4.set_xlabel('Frequency (Hz)')
    ax4.set_ylabel('Spectral Density')
    ax4.set_title('Power Spectra of the Dimensionalities')
    ax4.set_xlim([0, 10])
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    # 5. Scatter plot with regression line
    ax5 = axes[2, 0]
    ax5.scatter(d_eff_ema, d_eff_mfcc, alpha=0.5, s=20)
    
    # Regression line
    if len(d_eff_ema) > 1:
        slope, intercept, r_value, p_value, std_err = stats.linregress(d_eff_ema, d_eff_mfcc)
        x_fit = np.linspace(np.min(d_eff_ema), np.max(d_eff_ema), 100)
        y_fit = slope * x_fit + intercept
        ax5.plot(x_fit, y_fit, 'r-', linewidth=2, 
                label=f'R² = {r_value**2:.3f}')
    
    ax5.set_xlabel('EMA effective dimension')
    ax5.set_ylabel('MFCC effective dimension')
    ax5.set_title('EMA-MFCC Dimensionality Relationship')
    ax5.legend()
    ax5.grid(True, alpha=0.3)
    
    # 6. Text summary
    ax6 = axes[2, 1]
    ax6.axis('off')
    
    status = "✅ CAUSAL RELATIONSHIP DETECTED" if report.is_causal else "❌ CAUSAL RELATIONSHIP NOT CONFIRMED"
    conf_str = f"Confidence: {report.confidence:.1%}"
    
    summary_text = f"{status}\n{conf_str}\n\n"
    summary_text += "KEY METRICS:\n"
    summary_text += f"• Max correlation: {report.correlation_metrics['correlation_croisee_max']:.3f}\n"
    summary_text += f"• Optimal lag: {report.correlation_metrics['decalage_optimal_ms']:.0f} ms\n"
    summary_text += f"• Mean coherence: {report.spectral_coherence['coherence_moyenne']:.3f}\n"
    
    if 'delai_moyen_pics_ms' in report.temporal_alignment:
        summary_text += f"• Peak delay: {report.temporal_alignment['delai_moyen_pics_ms']:.0f} ms\n"
    
    summary_text += f"• Phase synchronization: {report.temporal_alignment['synchronisation_phase']:.3f}\n"
    
    if 'score_causalite_ema_vers_mfcc' in report.granger_causality:
        granger_ema_mfcc = report.granger_causality['score_causalite_ema_vers_mfcc']
        granger_mfcc_ema = report.granger_causality['score_causalite_mfcc_vers_ema']
        summary_text += f"• Causality EMA→MFCC: {granger_ema_mfcc:.3f}\n"
        summary_text += f"• Causality MFCC→EMA: {granger_mfcc_ema:.3f}\n"
        summary_text += f"• Direction: {report.granger_causality['causalite_dominante']}\n"
    
    ax6.text(0.1, 0.95, summary_text, transform=ax6.transAxes, 
             fontsize=10, verticalalignment='top', family='monospace',
             bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.3))
    
    plt.tight_layout()
    plt.show()

# ============================================================================
# USAGE EXAMPLE WITH MFCC
# ============================================================================

if __name__ == "__main__":
    # Configuration to avoid warnings
    warnings.filterwarnings('ignore', category=RuntimeWarning)
    warnings.filterwarnings('ignore', category=UserWarning)

    # Configuration
    fs = 100.0
    WSIZE=32

    print("🔬 MFCC CAUSAL VALIDATION - MODEL data")
    print("="*60)
   
    # data = np.load('1000Syllabes.npy', allow_pickle=True).item()
    data = np.load('100Syllabes.npy', allow_pickle=True).item()
    # data = np.load('1000Syllabes-K1000.npy', allow_pickle=True).item()

    # Choice between Frequencies and articulatory Parameters
    mfcc_features = np.squeeze(data['fval']).T
    ema_data = np.squeeze(data['Pv'])
   
    print(f"\nFinal result:")
    print(f"MFCC features shape: {mfcc_features.shape} (same as EMA)")
    print(f"EMA data shape: {ema_data.shape}")
      
    
    # np.random.seed(42)   
    # # Generation of simulated data
    # n_ema_channels = 12
    # n_mfcc_coeffs = 12
    # duration = 20  # secondes
    # n_samples = int(duration * fs)
    
    # t = np.linspace(0, duration, n_samples)
    
    # # Simulated EMA data with a structural oscillation
    # ema_data = np.random.randn(n_samples, n_ema_channels) * 0.3
    # for i in range(n_ema_channels):
        # phase_shift = i * 0.5
        # structural_oscillation = 0.4 * np.sin(2 * np.pi * 1.5 * t + phase_shift)
        # ema_data[:, i] += structural_oscillation
    
    # # Simulated MFCC data (correlated with the EMA data but with a lag)
    # mfcc_features = np.random.randn(n_samples, n_mfcc_coeffs) * 0.3
    # for i in range(n_mfcc_coeffs):
        # phase_shift = i * 0.5 + 0.2  # Slight phase lag
        # structural_oscillation = 0.4 * np.sin(2 * np.pi * 1.5 * t + phase_shift)
        # mfcc_features[:, i] += structural_oscillation
    
    # print("🔬 MFCC CAUSAL VALIDATION - Simulated data")
    # print("="*60)
    
    # Causal validation
    report = causal_oscillation_validation_mfcc(
        ema_data=ema_data,
        mfcc_features=mfcc_features,
        window_size=25,  # 250ms at 100Hz
        step_size=2,     # 20ms
        fs=fs
    )
    
    # Display the results
    print(f"Result: {'✅ CAUSAL' if report.is_causal else '❌ NON CAUSAL'}")
    print(f"Confidence: {report.confidence:.1%}")
    print(f"Max correlation: {report.correlation_metrics['correlation_croisee_max']:.3f}")
    print(f"Optimal lag: {report.correlation_metrics['decalage_optimal_ms']:.0f} ms")
    print(f"Spectral coherence: {report.spectral_coherence['coherence_moyenne']:.3f}")
    
    if 'score_causalite_ema_vers_mfcc' in report.granger_causality:
        print(f"Causality EMA→MFCC: {report.granger_causality['score_causalite_ema_vers_mfcc']:.3f}")
        print(f"Causality MFCC→EMA: {report.granger_causality['score_causalite_mfcc_vers_ema']:.3f}")
        print(f"Dominant direction: {report.granger_causality['causalite_dominante']}")
    
    print("\nRecommendations:")
    for rec in report.recommendations:
        print(f"  • {rec}")
    
    # Compute the dimensionalities for the visualization
    d_eff_ema, times_ema = compute_entropy_dimensionality(ema_data.T, 25, 2, fs)
    d_eff_mfcc, times_mfcc = compute_entropy_dimensionality(mfcc_features.T, 25, 2, fs)
    
    # Temporal alignment
    min_time_length = min(len(d_eff_ema), len(d_eff_mfcc))
    d_eff_ema = d_eff_ema[:min_time_length]
    d_eff_mfcc = d_eff_mfcc[:min_time_length]
    times = times_ema[:min_time_length]
    
    # Visualization
    plot_mfcc_causal_validation_results(ema_data, mfcc_features, d_eff_ema, d_eff_mfcc, times, report)