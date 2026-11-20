import numpy as np
from scipy import signal
from scipy.fft import fft
from dataclasses import dataclass
from typing import Dict, List, Any
import warnings
from sklearn.decomposition import PCA
import scipy.io
from pathlib import Path

# ==============================================================================
# EMA reading (unchanged)
# ==============================================================================
def interpolate_nans(data):
    for i in range(data.shape[1]):
        col = data[:, i]
        nans = np.isnan(col)
        if np.any(nans):
            not_nans = ~nans
            col[nans] = np.interp(np.flatnonzero(nans), np.flatnonzero(not_nans), col[not_nans])
            data[:, i] = col
    return data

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

@dataclass
class ValidationReport:
    """Full oscillation validation report"""
    window_size: int  # in samples (100Hz -> window_size=25 for 250ms)
    step_size: int    # in samples
    overall_verdict: str
    confidence_score: float
    detailed_results: Dict[str, Any]
    recommendations: List[str]
    
    def __str__(self):
        report = f"\n{'='*80}\n"
        report += "COMPREHENSIVE OSCILLATION VALIDATION REPORT\n"
        report += f"Window: {self.window_size} samples ({self.window_size*10}ms), Step: {self.step_size} samples\n"
        report += f"{'='*80}\n\n"
        
        report += f"OVERALL VERDICT: {self.overall_verdict}\n"
        report += f"CONFIDENCE SCORE: {self.confidence_score:.1%}\n\n"
        
        report += "DETAILED RESULTS:\n"
        for test_name, result in self.detailed_results.items():
            report += f"\n{test_name.upper()}:\n"
            if isinstance(result, dict):
                for key, value in result.items():
                    report += f"  • {key}: {value}\n"
            else:
                report += f"  {result}\n"
        
        if self.recommendations:
            report += "\nRECOMMENDATIONS:\n"
            for rec in self.recommendations:
                report += f"  → {rec}\n"
        
        report += f"\n{'='*80}\n"
        return report

def comprehensive_oscillation_validation(
    data: np.ndarray,
    window_size: int,  # in samples (100Hz)
    step_size: int,    # in samples  
    fs: float = 100.0  # 100Hz
) -> ValidationReport:
    """
    Exhaustive validation of oscillations in short windows
    with strict safety mechanisms against artifacts
    """
    
    n_channels, n_samples = data.shape
    detailed_results = {}
    recommendations = []
    test_scores = []
    
    print(f"🔬 STARTING EXHAUSTIVE VALIDATION - Window: {window_size}samp ({window_size*10}ms)")
    
    # ============================================================================
    # 1. BASIC METHODOLOGICAL TEST
    # ============================================================================
    
    print("1. Basic methodological tests...")
    
    # 1.1 White-noise test
    noise_data = np.random.randn(*data.shape)
    d_eff_real, times = compute_d_eff_sliding(data, window_size, step_size, fs)
    d_eff_noise, _ = compute_d_eff_sliding(noise_data, window_size, step_size, fs)
    
    if len(d_eff_real) > 0 and len(d_eff_noise) > 0:
        spectrum_real = compute_spectrum(d_eff_real, fs/step_size)
        spectrum_noise = compute_spectrum(d_eff_noise, fs/step_size)
        noise_ratio = np.sum(spectrum_noise[1]) / (np.sum(spectrum_real[1]) + 1e-10)
    else:
        noise_ratio = 1.0  # Unfavorable case
    
    # MUCH STRICTER THRESHOLD
    noise_test_passed = noise_ratio < 0.15  # Reduced from 0.3 to 0.15
    test_scores.append(1.0 if noise_test_passed else 0.0)
    
    detailed_results["white_noise_test"] = {
        "noise_to_signal_oscillation_ratio": f"{noise_ratio:.3f}",
        "threshold": "< 0.15",  # Threshold updated
        "status": "✅ PASSED" if noise_test_passed else "❌ FAILED",
        "interpretation": "Low oscillation generation on random noise" if noise_test_passed 
                         else "Significant oscillations on white noise"
    }
    
    # 1.2 Constant-signal test
    const_data = np.ones_like(data) * np.mean(data, axis=1, keepdims=True)
    d_eff_const, _ = compute_d_eff_sliding(const_data, window_size, step_size, fs)
    
    if len(d_eff_const) > 0:
        const_variability = np.std(d_eff_const) / (np.mean(d_eff_const) + 1e-10)
    else:
        const_variability = 1.0
    
    const_test_passed = const_variability < 0.05
    test_scores.append(1.0 if const_test_passed else 0.0)
    
    detailed_results["constant_signal_test"] = {
        "coefficient_of_variation": f"{const_variability:.3f}",
        "threshold": "< 0.05", 
        "status": "✅ PASSED" if const_test_passed else "❌ FAILED",
        "interpretation": "Good stability on a constant signal" if const_test_passed
                         else "Artificial variations on a constant signal"
    }
    
    # ============================================================================
    # 2. PARAMETRIC ROBUSTNESS TESTS
    # ============================================================================
    
    print("2. Parametric robustness tests...")
    
    # 2.1 Sensitivity to window size
    window_sizes = [int(window_size * 0.7), window_size, int(window_size * 1.3)]
    dominant_freqs = []
    amplitude_variations = []
    
    for ws in window_sizes:
        if ws >= 10 and ws <= n_samples:  # Valid size
            d_eff_test, _ = compute_d_eff_sliding(data, ws, step_size, fs)
            if len(d_eff_test) > 0:
                freqs, psd = compute_spectrum(d_eff_test, fs/step_size)
                if len(psd) > 0:
                    peak_idx = np.argmax(psd)
                    dominant_freqs.append(freqs[peak_idx])
                    amplitude_variations.append(np.std(d_eff_test))
    
    if len(dominant_freqs) >= 2:
        freq_variability = np.std(dominant_freqs) / (np.mean(dominant_freqs) + 1e-10)
        amp_variability = np.std(amplitude_variations) / (np.mean(amplitude_variations) + 1e-10)
    else:
        freq_variability = 1.0
        amp_variability = 1.0
    
    robustness_passed = freq_variability < 0.3 and amp_variability < 0.4
    robustness_score = 1.0 if robustness_passed else max(0, 1 - (freq_variability + amp_variability))
    test_scores.append(robustness_score)
    
    detailed_results["window_robustness_test"] = {
        "frequency_variability": f"{freq_variability:.3f}",
        "amplitude_variability": f"{amp_variability:.3f}",
        "thresholds": "< 0.3 (freq), < 0.4 (amp)",
        "status": "✅ PASSED" if robustness_passed else "⚠️ BORDERLINE",
        "dominant_frequencies": [f"{f:.2f}Hz" for f in dominant_freqs],
        "interpretation": "Oscillations stable across parameters" if robustness_passed
                         else "Sensitivity to window parameters"
    }
    
    # ============================================================================
    # 3. PHYSIOLOGICAL VALIDATION TESTS
    # ============================================================================
    
    print("3. Physiological validation tests...")
    
    # 3.1 Spectral coherence with source data
    coherence_scores = []
    for i in range(min(3, n_channels)):
        if len(d_eff_real) * step_size <= len(data[i]):
            coh_freqs, coh_vals = compute_coherence(
                data[i, :len(d_eff_real)*step_size:step_size], 
                d_eff_real, fs/step_size
            )
            coherence_scores.append(np.max(coh_vals))
    
    mean_coherence = np.mean(coherence_scores) if coherence_scores else 0.0
    
    # STRICTER THRESHOLD
    coherence_passed = mean_coherence > 0.5  # Increased from 0.4 to 0.5
    coherence_score = min(1.0, mean_coherence / 0.6)  # Normalized
    test_scores.append(coherence_score)
    
    detailed_results["spectral_coherence_test"] = {
        "mean_coherence": f"{mean_coherence:.3f}",
        "threshold": "> 0.5",  # Threshold updated
        "status": "✅ PASSED" if coherence_passed else "❌ FAILED",
        "interpretation": "Strong correlation with source data" if coherence_passed
                         else "Weak link with articulatory dynamics"
    }
    
    # 3.2 Frequency plausibility
    if len(d_eff_real) > 0:
        freqs, psd = compute_spectrum(d_eff_real, fs/step_size)
        if len(psd) > 0:
            dominant_freq = freqs[np.argmax(psd)]
            # Physiological range widened for speech
            plausible_range = (0.2, 10.0)  # 0.2-10Hz to cover phrasal rhythm to micro-prosody
            freq_plausible = plausible_range[0] <= dominant_freq <= plausible_range[1]
            
            # Precise classification
            if dominant_freq <= 0.5:
                freq_type = "phrasal_rhythm"
            elif dominant_freq <= 2.0:
                freq_type = "syllabic_rhythm" 
            else:
                freq_type = "micro_prosody"
        else:
            dominant_freq = np.nan
            freq_plausible = False
            freq_type = "indeterminate"
    else:
        dominant_freq = np.nan
        freq_plausible = False
        freq_type = "indeterminate"
    
    freq_score = 1.0 if freq_plausible else 0.0
    test_scores.append(freq_score)
    
    detailed_results["frequency_plausibility_test"] = {
        "dominant_frequency": f"{dominant_freq:.2f} Hz" if not np.isnan(dominant_freq) else "N/A",
        "physiological_range": f"{plausible_range[0]}-{plausible_range[1]} Hz",
        "rhythm_type": freq_type,
        "status": "✅ PASSED" if freq_plausible else "❌ FAILED",
        "interpretation": f"Frequency compatible with {freq_type}" if freq_plausible
                         else "Frequency outside the physiological ranges"
    }
    
    # ============================================================================
    # 4. TESTS AGAINST KNOWN ARTIFACTS
    # ============================================================================
    
    print("4. Tests against known artifacts...")
    
    # 4.1 Phase randomization
    data_shuffled = phase_randomize(data, axis=1)
    d_eff_shuffled, _ = compute_d_eff_sliding(data_shuffled, window_size, step_size, fs)
    
    if len(d_eff_shuffled) > 0:
        spectrum_shuffled = compute_spectrum(d_eff_shuffled, fs/step_size)
        shuffle_ratio = np.sum(spectrum_shuffled[1]) / (np.sum(spectrum_real[1]) + 1e-10)
    else:
        shuffle_ratio = 1.0
    
    # MUCH STRICTER THRESHOLD
    shuffle_passed = shuffle_ratio < 0.4  # Reduced from 0.5 to 0.4
    shuffle_score = max(0, 1 - shuffle_ratio)  # Invert the ratio
    test_scores.append(shuffle_score)
    
    detailed_results["phase_randomization_test"] = {
        "persistence_ratio": f"{shuffle_ratio:.3f}",
        "threshold": "< 0.4",  # Threshold updated
        "status": "✅ PASSED" if shuffle_passed else "❌ FAILED", 
        "interpretation": "Oscillations depend on the temporal structure" if shuffle_passed
                         else "Oscillations persist after destroying the temporal structure"
    }
    
    # 4.2 Horseshoe effect
    horseshoe_score = compute_horseshoe_effect(data, window_size, step_size)
    horseshoe_passed = horseshoe_score < 0.3
    horseshoe_score_norm = max(0, 1 - horseshoe_score / 0.5)  # Normalized [0,1]
    test_scores.append(horseshoe_score_norm)
    
    detailed_results["horseshoe_effect_test"] = {
        "horseshoe_score": f"{horseshoe_score:.3f}",
        "threshold": "< 0.3",
        "status": "✅ PASSED" if horseshoe_passed else "❌ FAILED",
        "interpretation": "Low artificial curvature of the data" if horseshoe_passed
                         else "Presence of a horseshoe effect (PCA curvature)"
    }
    
    # 4.3 Test IAAFT (Algorithm Theiler)
    iaaft_ratio = perform_iaaft_test(data, window_size, step_size, fs)
    
    # STRICTER THRESHOLD
    iaaft_passed = iaaft_ratio < 0.5  # Reduced from 0.6 to 0.5
    iaaft_score = max(0, 1 - iaaft_ratio)
    test_scores.append(iaaft_score)
    
    detailed_results["iaaft_surrogates_test"] = {
        "iaaft_ratio": f"{iaaft_ratio:.3f}",
        "threshold": "< 0.5",  # Threshold updated
        "status": "✅ PASSED" if iaaft_passed else "❌ FAILED",
        "interpretation": "Oscillations different from IAAFT surrogates" if iaaft_passed
                         else "Similarity with signals preserving spectrum+distribution"
    }
    
    # ============================================================================
    # 5. STATISTICAL TESTS
    # ============================================================================
    
    print("5. Statistical tests...")
    
    # 5.1 Stationarity test (simplified ADF)
    if len(d_eff_real) > 10:
        # Differencing for stationarity
        d_eff_diff = np.diff(d_eff_real)
        stationarity_score = 1 - (np.std(d_eff_diff) / (np.std(d_eff_real) + 1e-10))
    else:
        stationarity_score = 0.5
    
    stationarity_passed = stationarity_score > 0.3
    test_scores.append(stationarity_score)
    
    detailed_results["stationarity_test"] = {
        "stationarity_score": f"{stationarity_score:.3f}",
        "threshold": "> 0.3",
        "status": "✅ PASSED" if stationarity_passed else "⚠️ BORDERLINE",
        "interpretation": "Stationary behavior" if stationarity_passed
                         else "Potential trend or breakpoint"
    }
    
    # 5.2 Spectral significance test
    if len(d_eff_real) > 0:
        spectral_snr = compute_spectral_snr(d_eff_real, fs/step_size)
    else:
        spectral_snr = 0.0
    
    # STRICTER THRESHOLD AND REASONABLE RANGE
    # A very high SNR on white noise is suspicious
    spectral_passed = spectral_snr > 5.0 and spectral_snr < 100.0  # Reasonable range
    spectral_score = min(1.0, spectral_snr / 20.0)  # Normalized differently
    test_scores.append(spectral_score)
    
    detailed_results["spectral_significance_test"] = {
        "spectral_snr_ratio": f"{spectral_snr:.2f}",
        "threshold": "5.0 < SNR < 100.0",  # Threshold updated
        "status": "✅ PASSED" if spectral_passed else "❌ FAILED",
        "interpretation": "Significant and reasonable spectral peak" if spectral_passed
                         else "Suspicious spectral peak (too low or too high)"
    }
    
    # ============================================================================
    # STRICT SAFETY MECHANISMS
    # ============================================================================
    
    # Initial global confidence score
    confidence_score = np.mean(test_scores)
    
    # VETO 1: If the method generates oscillations on white noise
    veto_active = False
    if noise_ratio > 0.8:  # Critical threshold
        confidence_score = 0.1  # Force a very low score
        veto_active = True
        recommendations.insert(0, "🚨 CRITICAL: The method generates oscillations on white noise - Review the analysis")
    
    # VETO 2: If the oscillations strongly persist after randomization
    elif shuffle_ratio > 0.8:
        confidence_score = max(0.2, confidence_score * 0.5)  # Drastic reduction
        veto_active = True
        recommendations.insert(0, "🚨 CRITICAL: Oscillations independent of the temporal structure")
    
    # MANDATORY CRITICAL TESTS
    critical_tests = [
        ("white_noise", noise_test_passed, noise_ratio),
        ("phase_randomization", shuffle_passed, shuffle_ratio),
        ("spectral_coherence", coherence_passed, mean_coherence)
    ]
    
    # Count the critical tests passed
    critical_tests_passed = sum(1 for name, passed, value in critical_tests if passed)
    
    # VETO 3: If fewer than 2 critical tests out of 3
    if critical_tests_passed < 2 and not veto_active:
        confidence_score = max(0.1, confidence_score * 0.3)
        veto_active = True
        recommendations.insert(0, f"🚨 CRITICAL: Only {critical_tests_passed}/3 critical tests validated")
    
    # ============================================================================
    # COUNTING WITH CRITICAL WEIGHTING
    # ============================================================================
    
    test_statuses = [
        noise_test_passed,           # white_noise_test
        const_test_passed,           # constant_signal_test  
        robustness_passed,           # window_robustness_test
        coherence_passed,            # spectral_coherence_test
        freq_plausible,              # frequency_plausibility_test
        shuffle_passed,              # phase_randomization_test
        horseshoe_passed,            # horseshoe_effect_test
        iaaft_passed,                # iaaft_surrogates_test
        stationarity_passed,         # stationarity_test
        spectral_passed              # spectral_significance_test
    ]
    
    # Weighting: critical tests count double
    test_weights = [2, 1, 1, 2, 1, 2, 1, 1, 1, 1]  # Critical tests ×2
    
    weighted_score = 0
    max_points = 0
    
    for i, (passed, weight) in enumerate(zip(test_statuses, test_weights)):
        weighted_score += (1 if passed else 0) * weight
        max_points += weight
    
    weighted_tests_passed = f"{weighted_score:.1f}/{max_points}"
    
    # Final score with weighting
    confidence_score_final = min(confidence_score, weighted_score / max_points)
    
    # ============================================================================
    # MUCH STRICTER FINAL VERDICT
    # ============================================================================
    
    if veto_active:
        overall_verdict = "❌ INVALID DATA - Dominant artifacts"
    elif confidence_score_final >= 0.8 and critical_tests_passed >= 2:
        overall_verdict = "🎯 HIGH CONFIDENCE - Oscillations validated"
    elif confidence_score_final >= 0.6 and critical_tests_passed >= 2:
        overall_verdict = "✅ GOOD CONFIDENCE - Oscillations likely"  
    elif confidence_score_final >= 0.4:
        overall_verdict = "⚠️  VERY LIMITED CONFIDENCE - Mixed signals"
    else:
        overall_verdict = "❌ INVALID DATA - Dominant artifacts"
    
    # Test-based specific recommendations
    if not noise_test_passed and not veto_active:
        recommendations.append("Increase the window size to reduce artifacts")
    
    if not coherence_passed and not veto_active:
        recommendations.append("Check the temporal alignment with the source data")
    
    if shuffle_ratio > 0.5 and not veto_active:
        recommendations.append("The oscillations could be structure artifacts")
    
    # Add detailed scores with safety information
    detailed_results["detailed_scores"] = {
        "global_score": f"{confidence_score_final:.3f}",
        "weighted_tests_passed": weighted_tests_passed,
        "critical_tests_passed": f"{critical_tests_passed}/3",
        "veto_active": "YES" if veto_active else "NO",
        "veto_conditions": ["white_noise > 0.8", "phase_randomization > 0.8", "critical_tests < 2/3"]
    }
    
    return ValidationReport(
        window_size=window_size,
        step_size=step_size,
        overall_verdict=overall_verdict,
        confidence_score=confidence_score_final,
        detailed_results=detailed_results,
        recommendations=recommendations
    )

def comprehensive_oscillation_validation_old2(
    data: np.ndarray,
    window_size: int,  # in samples (100Hz)
    step_size: int,    # in samples  
    fs: float = 100.0  # 100Hz
) -> ValidationReport:
    """
    Exhaustive validation of oscillations in short windows

    Parameters:
    -----------
    data : ndarray (n_sensors, n_samples)
    window_size : int (samples, e.g.: 25 for 250ms at 100Hz)
    step_size : int (samples)
    fs : float (100Hz)

    Returns:
    --------
    ValidationReport with detailed results
    """
    
    n_channels, n_samples = data.shape
    detailed_results = {}
    recommendations = []
    test_scores = []
    
    print(f"🔬 STARTING EXHAUSTIVE VALIDATION - Window: {window_size}samp ({window_size*10}ms)")
    
    # ============================================================================
    # 1. BASIC METHODOLOGICAL TEST
    # ============================================================================
    
    print("1. Basic methodological tests...")
    
    # 1.1 White-noise test
    noise_data = np.random.randn(*data.shape)
    d_eff_real, times = compute_d_eff_sliding(data, window_size, step_size, fs)
    d_eff_noise, _ = compute_d_eff_sliding(noise_data, window_size, step_size, fs)
    
    if len(d_eff_real) > 0 and len(d_eff_noise) > 0:
        spectrum_real = compute_spectrum(d_eff_real, fs/step_size)
        spectrum_noise = compute_spectrum(d_eff_noise, fs/step_size)
        noise_ratio = np.sum(spectrum_noise[1]) / (np.sum(spectrum_real[1]) + 1e-10)
    else:
        noise_ratio = 1.0  # Unfavorable case
    
    noise_test_passed = noise_ratio < 0.3
    test_scores.append(1.0 if noise_test_passed else 0.0)
    
    detailed_results["white_noise_test"] = {
        "noise_to_signal_oscillation_ratio": f"{noise_ratio:.3f}",
        "threshold": "< 0.3",
        "status": "✅ PASSED" if noise_test_passed else "❌ FAILED",
        "interpretation": "Low oscillation generation on random noise" if noise_test_passed 
                         else "Significant oscillations on white noise"
    }
    
    # 1.2 Constant-signal test
    const_data = np.ones_like(data) * np.mean(data, axis=1, keepdims=True)
    d_eff_const, _ = compute_d_eff_sliding(const_data, window_size, step_size, fs)
    
    if len(d_eff_const) > 0:
        const_variability = np.std(d_eff_const) / (np.mean(d_eff_const) + 1e-10)
    else:
        const_variability = 1.0
    
    const_test_passed = const_variability < 0.05
    test_scores.append(1.0 if const_test_passed else 0.0)
    
    detailed_results["constant_signal_test"] = {
        "coefficient_of_variation": f"{const_variability:.3f}",
        "threshold": "< 0.05", 
        "status": "✅ PASSED" if const_test_passed else "❌ FAILED",
        "interpretation": "Good stability on a constant signal" if const_test_passed
                         else "Artificial variations on a constant signal"
    }
    
    # ============================================================================
    # 2. PARAMETRIC ROBUSTNESS TESTS
    # ============================================================================
    
    print("2. Parametric robustness tests...")
    
    # 2.1 Sensitivity to window size
    window_sizes = [int(window_size * 0.7), window_size, int(window_size * 1.3)]
    dominant_freqs = []
    amplitude_variations = []
    
    for ws in window_sizes:
        if ws >= 10 and ws <= n_samples:  # Valid size
            d_eff_test, _ = compute_d_eff_sliding(data, ws, step_size, fs)
            if len(d_eff_test) > 0:
                freqs, psd = compute_spectrum(d_eff_test, fs/step_size)
                if len(psd) > 0:
                    peak_idx = np.argmax(psd)
                    dominant_freqs.append(freqs[peak_idx])
                    amplitude_variations.append(np.std(d_eff_test))
    
    if len(dominant_freqs) >= 2:
        freq_variability = np.std(dominant_freqs) / (np.mean(dominant_freqs) + 1e-10)
        amp_variability = np.std(amplitude_variations) / (np.mean(amplitude_variations) + 1e-10)
    else:
        freq_variability = 1.0
        amp_variability = 1.0
    
    robustness_passed = freq_variability < 0.3 and amp_variability < 0.4
    robustness_score = 1.0 if robustness_passed else max(0, 1 - (freq_variability + amp_variability))
    test_scores.append(robustness_score)
    
    detailed_results["window_robustness_test"] = {
        "frequency_variability": f"{freq_variability:.3f}",
        "amplitude_variability": f"{amp_variability:.3f}",
        "thresholds": "< 0.3 (freq), < 0.4 (amp)",
        "status": "✅ PASSED" if robustness_passed else "⚠️ BORDERLINE",
        "dominant_frequencies": [f"{f:.2f}Hz" for f in dominant_freqs],
        "interpretation": "Oscillations stable across parameters" if robustness_passed
                         else "Sensitivity to window parameters"
    }
    
    # ============================================================================
    # 3. PHYSIOLOGICAL VALIDATION TESTS
    # ============================================================================
    
    print("3. Physiological validation tests...")
    
    # 3.1 Spectral coherence with source data
    coherence_scores = []
    for i in range(min(3, n_channels)):
        if len(d_eff_real) * step_size <= len(data[i]):
            coh_freqs, coh_vals = compute_coherence(
                data[i, :len(d_eff_real)*step_size:step_size], 
                d_eff_real, fs/step_size
            )
            coherence_scores.append(np.max(coh_vals))
    
    mean_coherence = np.mean(coherence_scores) if coherence_scores else 0.0
    coherence_passed = mean_coherence > 0.4
    coherence_score = min(1.0, mean_coherence / 0.6)  # Normalized
    test_scores.append(coherence_score)
    
    detailed_results["spectral_coherence_test"] = {
        "mean_coherence": f"{mean_coherence:.3f}",
        "threshold": "> 0.4",
        "status": "✅ PASSED" if coherence_passed else "❌ FAILED",
        "interpretation": "Strong correlation with source data" if coherence_passed
                         else "Weak link with articulatory dynamics"
    }
    
    # 3.2 Frequency plausibility
    if len(d_eff_real) > 0:
        freqs, psd = compute_spectrum(d_eff_real, fs/step_size)
        if len(psd) > 0:
            dominant_freq = freqs[np.argmax(psd)]
            # Physiological range widened for speech
            plausible_range = (0.2, 10.0)  # 0.2-10Hz to cover phrasal rhythm to micro-prosody
            freq_plausible = plausible_range[0] <= dominant_freq <= plausible_range[1]
            
            # Precise classification
            if dominant_freq <= 0.5:
                freq_type = "phrasal_rhythm"
            elif dominant_freq <= 2.0:
                freq_type = "syllabic_rhythm" 
            else:
                freq_type = "micro_prosody"
        else:
            dominant_freq = np.nan
            freq_plausible = False
            freq_type = "indeterminate"
    else:
        dominant_freq = np.nan
        freq_plausible = False
        freq_type = "indeterminate"
    
    freq_score = 1.0 if freq_plausible else 0.0
    test_scores.append(freq_score)
    
    detailed_results["frequency_plausibility_test"] = {
        "dominant_frequency": f"{dominant_freq:.2f} Hz" if not np.isnan(dominant_freq) else "N/A",
        "physiological_range": f"{plausible_range[0]}-{plausible_range[1]} Hz",
        "rhythm_type": freq_type,
        "status": "✅ PASSED" if freq_plausible else "❌ FAILED",
        "interpretation": f"Frequency compatible with {freq_type}" if freq_plausible
                         else "Frequency outside the physiological ranges"
    }
    
    # ============================================================================
    # 4. TESTS AGAINST KNOWN ARTIFACTS
    # ============================================================================
    
    print("4. Tests against known artifacts...")
    
    # 4.1 Phase randomization
    data_shuffled = phase_randomize(data, axis=1)
    d_eff_shuffled, _ = compute_d_eff_sliding(data_shuffled, window_size, step_size, fs)
    
    if len(d_eff_shuffled) > 0:
        spectrum_shuffled = compute_spectrum(d_eff_shuffled, fs/step_size)
        shuffle_ratio = np.sum(spectrum_shuffled[1]) / (np.sum(spectrum_real[1]) + 1e-10)
    else:
        shuffle_ratio = 1.0
    
    shuffle_passed = shuffle_ratio < 0.5
    shuffle_score = max(0, 1 - shuffle_ratio)  # Invert the ratio
    test_scores.append(shuffle_score)
    
    detailed_results["phase_randomization_test"] = {
        "persistence_ratio": f"{shuffle_ratio:.3f}",
        "threshold": "< 0.5",
        "status": "✅ PASSED" if shuffle_passed else "❌ FAILED", 
        "interpretation": "Oscillations depend on the temporal structure" if shuffle_passed
                         else "Oscillations persist after destroying the temporal structure"
    }
    
    # 4.2 Horseshoe effect
    horseshoe_score = compute_horseshoe_effect(data, window_size, step_size)
    horseshoe_passed = horseshoe_score < 0.3
    horseshoe_score_norm = max(0, 1 - horseshoe_score / 0.5)  # Normalized [0,1]
    test_scores.append(horseshoe_score_norm)
    
    detailed_results["horseshoe_effect_test"] = {
        "horseshoe_score": f"{horseshoe_score:.3f}",
        "threshold": "< 0.3",
        "status": "✅ PASSED" if horseshoe_passed else "❌ FAILED",
        "interpretation": "Low artificial curvature of the data" if horseshoe_passed
                         else "Presence of a horseshoe effect (PCA curvature)"
    }
    
    # 4.3 Test IAAFT (Algorithm Theiler)
    iaaft_ratio = perform_iaaft_test(data, window_size, step_size, fs)
    iaaft_passed = iaaft_ratio < 0.6
    iaaft_score = max(0, 1 - iaaft_ratio)
    test_scores.append(iaaft_score)
    
    detailed_results["iaaft_surrogates_test"] = {
        "iaaft_ratio": f"{iaaft_ratio:.3f}",
        "threshold": "< 0.6", 
        "status": "✅ PASSED" if iaaft_passed else "⚠️ BORDERLINE",
        "interpretation": "Oscillations different from IAAFT surrogates" if iaaft_passed
                         else "Similarity with signals preserving spectrum+distribution"
    }
    
    # ============================================================================
    # 5. STATISTICAL TESTS
    # ============================================================================
    
    print("5. Statistical tests...")
    
    # 5.1 Stationarity test (simplified ADF)
    if len(d_eff_real) > 10:
        # Differencing for stationarity
        d_eff_diff = np.diff(d_eff_real)
        stationarity_score = 1 - (np.std(d_eff_diff) / (np.std(d_eff_real) + 1e-10))
    else:
        stationarity_score = 0.5
    
    stationarity_passed = stationarity_score > 0.3
    test_scores.append(stationarity_score)
    
    detailed_results["stationarity_test"] = {
        "stationarity_score": f"{stationarity_score:.3f}",
        "threshold": "> 0.3",
        "status": "✅ PASSED" if stationarity_passed else "⚠️ BORDERLINE",
        "interpretation": "Stationary behavior" if stationarity_passed
                         else "Potential trend or breakpoint"
    }
    
    # 5.2 Spectral significance test
    if len(d_eff_real) > 0:
        spectral_snr = compute_spectral_snr(d_eff_real, fs/step_size)
    else:
        spectral_snr = 0.0
    
    spectral_passed = spectral_snr > 2.0  # SNR > 2
    spectral_score = min(1.0, spectral_snr / 5.0)  # Normalized
    test_scores.append(spectral_score)
    
    detailed_results["spectral_significance_test"] = {
        "spectral_snr_ratio": f"{spectral_snr:.2f}",
        "threshold": "> 2.0",
        "status": "✅ PASSED" if spectral_passed else "❌ FAILED",
        "interpretation": "Significant spectral peak" if spectral_passed
                         else "Non-significant spectral peak vs noise"
    }
    
    # ============================================================================
    # FINAL SUMMARY - COUNTING FIX
    # ============================================================================
    
    # Global confidence score (weighted mean)
    confidence_score = np.mean(test_scores)
    
    # FIXED counting of passed tests
    test_statuses = [
        noise_test_passed,           # white_noise_test
        const_test_passed,           # constant_signal_test  
        robustness_passed,           # window_robustness_test
        coherence_passed,            # spectral_coherence_test
        freq_plausible,              # frequency_plausibility_test
        shuffle_passed,              # phase_randomization_test
        horseshoe_passed,            # horseshoe_effect_test
        iaaft_passed,                # iaaft_surrogates_test (⚠️ BORDERLINE counts as 0.5)
        stationarity_passed,         # stationarity_test
        spectral_passed              # spectral_significance_test
    ]
    
    # Count the passed tests (PASSED = 1, BORDERLINE = 0.5, FAILED = 0)
    tests_passed = 0
    for i, status in enumerate(test_statuses):
        if i == 7:  # iaaft_surrogates_test (the only one with a BORDERLINE status)
            if iaaft_ratio < 0.7:  # If in the borderline range
                tests_passed += 0.5
            else:
                tests_passed += 0
        else:
            tests_passed += 1 if status else 0
    
    tests_passed = f"{tests_passed:.1f}/{len(test_statuses)}"
    
    # Verdict determination
    if confidence_score >= 0.8:
        overall_verdict = "🎯 HIGH CONFIDENCE - Oscillations validated"
        recommendations.append("The oscillations show exceptional robustness")
    elif confidence_score >= 0.6:
        overall_verdict = "✅ GOOD CONFIDENCE - Oscillations likely"
        recommendations.append("The oscillations show good characteristics")
    elif confidence_score >= 0.4:
        overall_verdict = "⚠️  MODERATE CONFIDENCE - Mixed oscillations"
        recommendations.append("Some artifacts detected - interpret with caution")
    else:
        overall_verdict = "❌ LOW CONFIDENCE - Dominant artifacts"
        recommendations.append("Reconsider the method or the parameters")
    
    # Test-based specific recommendations
    if not noise_test_passed:
        recommendations.append("Increase the window size to reduce artifacts")
    
    if not coherence_passed:
        recommendations.append("Check the temporal alignment with the source data")
    
    if shuffle_ratio > 0.5:
        recommendations.append("The oscillations could be structure artifacts")
    
    # Add detailed scores WITH FIXED COUNTING
    detailed_results["detailed_scores"] = {
        "global_score": f"{confidence_score:.3f}",
        "tests_passed": tests_passed,  # Use the fixed variable
        "critical_tests": ["white_noise", "phase_randomization", "spectral_coherence"],
        "breakdown": f"{sum(1 for s in test_statuses if s)}✅ PASSED, {sum(0.5 for i in [7] if iaaft_ratio < 0.7)}⚠️ BORDERLINE, {sum(1 for s in test_statuses if not s)}❌ FAILED"
    }
    
    return ValidationReport(
        window_size=window_size,
        step_size=step_size,
        overall_verdict=overall_verdict,
        confidence_score=confidence_score,
        detailed_results=detailed_results,
        recommendations=recommendations
    )

def comprehensive_oscillation_validation_old(
    data: np.ndarray,
    window_size: int,  # in samples (100Hz)
    step_size: int,    # in samples  
    fs: float = 100.0  # 100Hz
) -> ValidationReport:
    """
    Exhaustive validation of oscillations in short windows

    Parameters:
    -----------
    data : ndarray (n_sensors, n_samples)
    window_size : int (samples, e.g.: 25 for 250ms at 100Hz)
    step_size : int (samples)
    fs : float (100Hz)

    Returns:
    --------
    ValidationReport with detailed results
    """
    
    n_channels, n_samples = data.shape
    detailed_results = {}
    recommendations = []
    test_scores = []
    
    print(f"🔬 STARTING EXHAUSTIVE VALIDATION - Window: {window_size}samp ({window_size*10}ms)")
    
    # ============================================================================
    # 1. BASIC METHODOLOGICAL TEST
    # ============================================================================
    
    print("1. Basic methodological tests...")
    
    # 1.1 White-noise test
    noise_data = np.random.randn(*data.shape)
    d_eff_real, times = compute_d_eff_sliding(data, window_size, step_size, fs)
    d_eff_noise, _ = compute_d_eff_sliding(noise_data, window_size, step_size, fs)
    
    if len(d_eff_real) > 0 and len(d_eff_noise) > 0:
        spectrum_real = compute_spectrum(d_eff_real, fs/step_size)
        spectrum_noise = compute_spectrum(d_eff_noise, fs/step_size)
        noise_ratio = np.sum(spectrum_noise[1]) / (np.sum(spectrum_real[1]) + 1e-10)
    else:
        noise_ratio = 1.0  # Unfavorable case
    
    noise_test_passed = noise_ratio < 0.3
    test_scores.append(1.0 if noise_test_passed else 0.0)
    
    detailed_results["white_noise_test"] = {
        "noise_to_signal_oscillation_ratio": f"{noise_ratio:.3f}",
        "threshold": "< 0.3",
        "status": "✅ PASSED" if noise_test_passed else "❌ FAILED",
        "interpretation": "Low oscillation generation on random noise" if noise_test_passed 
                         else "Significant oscillations on white noise"
    }
    
    # 1.2 Constant-signal test
    const_data = np.ones_like(data) * np.mean(data, axis=1, keepdims=True)
    d_eff_const, _ = compute_d_eff_sliding(const_data, window_size, step_size, fs)
    
    if len(d_eff_const) > 0:
        const_variability = np.std(d_eff_const) / (np.mean(d_eff_const) + 1e-10)
    else:
        const_variability = 1.0
    
    const_test_passed = const_variability < 0.05
    test_scores.append(1.0 if const_test_passed else 0.0)
    
    detailed_results["constant_signal_test"] = {
        "coefficient_of_variation": f"{const_variability:.3f}",
        "threshold": "< 0.05", 
        "status": "✅ PASSED" if const_test_passed else "❌ FAILED",
        "interpretation": "Good stability on a constant signal" if const_test_passed
                         else "Artificial variations on a constant signal"
    }
    
    # ============================================================================
    # 2. PARAMETRIC ROBUSTNESS TESTS
    # ============================================================================
    
    print("2. Parametric robustness tests...")
    
    # 2.1 Sensitivity to window size
    window_sizes = [int(window_size * 0.7), window_size, int(window_size * 1.3)]
    dominant_freqs = []
    amplitude_variations = []
    
    for ws in window_sizes:
        if ws >= 10 and ws <= n_samples:  # Valid size
            d_eff_test, _ = compute_d_eff_sliding(data, ws, step_size, fs)
            if len(d_eff_test) > 0:
                freqs, psd = compute_spectrum(d_eff_test, fs/step_size)
                if len(psd) > 0:
                    peak_idx = np.argmax(psd)
                    dominant_freqs.append(freqs[peak_idx])
                    amplitude_variations.append(np.std(d_eff_test))
    
    if len(dominant_freqs) >= 2:
        freq_variability = np.std(dominant_freqs) / (np.mean(dominant_freqs) + 1e-10)
        amp_variability = np.std(amplitude_variations) / (np.mean(amplitude_variations) + 1e-10)
    else:
        freq_variability = 1.0
        amp_variability = 1.0
    
    robustness_passed = freq_variability < 0.3 and amp_variability < 0.4
    robustness_score = 1.0 if robustness_passed else max(0, 1 - (freq_variability + amp_variability))
    test_scores.append(robustness_score)
    
    detailed_results["window_robustness_test"] = {
        "frequency_variability": f"{freq_variability:.3f}",
        "amplitude_variability": f"{amp_variability:.3f}",
        "thresholds": "< 0.3 (freq), < 0.4 (amp)",
        "status": "✅ PASSED" if robustness_passed else "⚠️ BORDERLINE",
        "dominant_frequencies": [f"{f:.2f}Hz" for f in dominant_freqs],
        "interpretation": "Oscillations stable across parameters" if robustness_passed
                         else "Sensitivity to window parameters"
    }
    
    # ============================================================================
    # 3. PHYSIOLOGICAL VALIDATION TESTS
    # ============================================================================
    
    print("3. Physiological validation tests...")
    
    # 3.1 Spectral coherence with source data
    coherence_scores = []
    for i in range(min(3, n_channels)):
        if len(d_eff_real) * step_size <= len(data[i]):
            coh_freqs, coh_vals = compute_coherence(
                data[i, :len(d_eff_real)*step_size:step_size], 
                d_eff_real, fs/step_size
            )
            coherence_scores.append(np.max(coh_vals))
    
    mean_coherence = np.mean(coherence_scores) if coherence_scores else 0.0
    coherence_passed = mean_coherence > 0.4
    coherence_score = min(1.0, mean_coherence / 0.6)  # Normalized
    test_scores.append(coherence_score)
    
    detailed_results["spectral_coherence_test"] = {
        "mean_coherence": f"{mean_coherence:.3f}",
        "threshold": "> 0.4",
        "status": "✅ PASSED" if coherence_passed else "❌ FAILED",
        "interpretation": "Strong correlation with source data" if coherence_passed
                         else "Weak link with articulatory dynamics"
    }
    
    # 3.2 Frequency plausibility
    if len(d_eff_real) > 0:
        freqs, psd = compute_spectrum(d_eff_real, fs/step_size)
        if len(psd) > 0:
            dominant_freq = freqs[np.argmax(psd)]
            # Physiological range widened for speech
            plausible_range = (0.2, 10.0)  # 0.2-10Hz to cover phrasal rhythm to micro-prosody
            freq_plausible = plausible_range[0] <= dominant_freq <= plausible_range[1]
            
            # Precise classification
            if dominant_freq <= 0.5:
                freq_type = "phrasal_rhythm"
            elif dominant_freq <= 2.0:
                freq_type = "syllabic_rhythm" 
            else:
                freq_type = "micro_prosody"
        else:
            dominant_freq = np.nan
            freq_plausible = False
            freq_type = "indeterminate"
    else:
        dominant_freq = np.nan
        freq_plausible = False
        freq_type = "indeterminate"
    
    freq_score = 1.0 if freq_plausible else 0.0
    test_scores.append(freq_score)
    
    detailed_results["frequency_plausibility_test"] = {
        "dominant_frequency": f"{dominant_freq:.2f} Hz" if not np.isnan(dominant_freq) else "N/A",
        "physiological_range": f"{plausible_range[0]}-{plausible_range[1]} Hz",
        "rhythm_type": freq_type,
        "status": "✅ PASSED" if freq_plausible else "❌ FAILED",
        "interpretation": f"Frequency compatible with {freq_type}" if freq_plausible
                         else "Frequency outside the physiological ranges"
    }
    
    # ============================================================================
    # 4. TESTS AGAINST KNOWN ARTIFACTS
    # ============================================================================
    
    print("4. Tests against known artifacts...")
    
    # 4.1 Phase randomization
    data_shuffled = phase_randomize(data, axis=1)
    d_eff_shuffled, _ = compute_d_eff_sliding(data_shuffled, window_size, step_size, fs)
    
    if len(d_eff_shuffled) > 0:
        spectrum_shuffled = compute_spectrum(d_eff_shuffled, fs/step_size)
        shuffle_ratio = np.sum(spectrum_shuffled[1]) / (np.sum(spectrum_real[1]) + 1e-10)
    else:
        shuffle_ratio = 1.0
    
    shuffle_passed = shuffle_ratio < 0.5
    shuffle_score = max(0, 1 - shuffle_ratio)  # Invert the ratio
    test_scores.append(shuffle_score)
    
    detailed_results["phase_randomization_test"] = {
        "persistence_ratio": f"{shuffle_ratio:.3f}",
        "threshold": "< 0.5",
        "status": "✅ PASSED" if shuffle_passed else "❌ FAILED", 
        "interpretation": "Oscillations depend on the temporal structure" if shuffle_passed
                         else "Oscillations persist after destroying the temporal structure"
    }
    
    # 4.2 Horseshoe effect
    horseshoe_score = compute_horseshoe_effect(data, window_size, step_size)
    horseshoe_passed = horseshoe_score < 0.3
    horseshoe_score_norm = max(0, 1 - horseshoe_score / 0.5)  # Normalized [0,1]
    test_scores.append(horseshoe_score_norm)
    
    detailed_results["horseshoe_effect_test"] = {
        "horseshoe_score": f"{horseshoe_score:.3f}",
        "threshold": "< 0.3",
        "status": "✅ PASSED" if horseshoe_passed else "❌ FAILED",
        "interpretation": "Low artificial curvature of the data" if horseshoe_passed
                         else "Presence of a horseshoe effect (PCA curvature)"
    }
    
    # 4.3 Test IAAFT (Algorithm Theiler)
    iaaft_ratio = perform_iaaft_test(data, window_size, step_size, fs)
    iaaft_passed = iaaft_ratio < 0.6
    iaaft_score = max(0, 1 - iaaft_ratio)
    test_scores.append(iaaft_score)
    
    detailed_results["iaaft_surrogates_test"] = {
        "iaaft_ratio": f"{iaaft_ratio:.3f}",
        "threshold": "< 0.6", 
        "status": "✅ PASSED" if iaaft_passed else "⚠️ BORDERLINE",
        "interpretation": "Oscillations different from IAAFT surrogates" if iaaft_passed
                         else "Similarity with signals preserving spectrum+distribution"
    }
    
    # ============================================================================
    # 5. STATISTICAL TESTS
    # ============================================================================
    
    print("5. Statistical tests...")
    
    # 5.1 Stationarity test (simplified ADF)
    if len(d_eff_real) > 10:
        # Differencing for stationarity
        d_eff_diff = np.diff(d_eff_real)
        stationarity_score = 1 - (np.std(d_eff_diff) / (np.std(d_eff_real) + 1e-10))
    else:
        stationarity_score = 0.5
    
    stationarity_passed = stationarity_score > 0.3
    test_scores.append(stationarity_score)
    
    detailed_results["stationarity_test"] = {
        "stationarity_score": f"{stationarity_score:.3f}",
        "threshold": "> 0.3",
        "status": "✅ PASSED" if stationarity_passed else "⚠️ BORDERLINE",
        "interpretation": "Stationary behavior" if stationarity_passed
                         else "Potential trend or breakpoint"
    }
    
    # 5.2 Spectral significance test
    if len(d_eff_real) > 0:
        spectral_snr = compute_spectral_snr(d_eff_real, fs/step_size)
    else:
        spectral_snr = 0.0
    
    spectral_passed = spectral_snr > 2.0  # SNR > 2
    spectral_score = min(1.0, spectral_snr / 5.0)  # Normalized
    test_scores.append(spectral_score)
    
    detailed_results["spectral_significance_test"] = {
        "spectral_snr_ratio": f"{spectral_snr:.2f}",
        "threshold": "> 2.0",
        "status": "✅ PASSED" if spectral_passed else "❌ FAILED",
        "interpretation": "Significant spectral peak" if spectral_passed
                         else "Non-significant spectral peak vs noise"
    }
    
    # ============================================================================
    # FINAL SUMMARY
    # ============================================================================
    
    # Global confidence score (weighted mean)
    confidence_score = np.mean(test_scores)
    
    # Verdict determination
    if confidence_score >= 0.8:
        overall_verdict = "🎯 HIGH CONFIDENCE - Oscillations validated"
        recommendations.append("The oscillations show exceptional robustness")
    elif confidence_score >= 0.6:
        overall_verdict = "✅ GOOD CONFIDENCE - Oscillations likely"
        recommendations.append("The oscillations show good characteristics")
    elif confidence_score >= 0.4:
        overall_verdict = "⚠️  MODERATE CONFIDENCE - Mixed oscillations"
        recommendations.append("Some artifacts detected - interpret with caution")
    else:
        overall_verdict = "❌ LOW CONFIDENCE - Dominant artifacts"
        recommendations.append("Reconsider the method or the parameters")
    
    # Test-based specific recommendations
    if not noise_test_passed:
        recommendations.append("Increase the window size to reduce artifacts")
    
    if not coherence_passed:
        recommendations.append("Check the temporal alignment with the source data")
    
    if shuffle_ratio > 0.5:
        recommendations.append("The oscillations could be structure artifacts")
    
    # Add detailed scores
    detailed_results["detailed_scores"] = {
        "global_score": f"{confidence_score:.3f}",
        "tests_passed": f"{sum(1 for score in test_scores if score > 0.7)}/{len(test_scores)}",
        "critical_tests": ["white_noise", "phase_randomization", "spectral_coherence"]
    }
    
    return ValidationReport(
        window_size=window_size,
        step_size=step_size,
        overall_verdict=overall_verdict,
        confidence_score=confidence_score,
        detailed_results=detailed_results,
        recommendations=recommendations
    )

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def compute_d_eff_sliding(data, window_size, step_size, fs):
    """Compute d_eff(t) with sliding windows and PCA"""
    n_channels, n_samples = data.shape
    
    # Safety adjustments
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
            # Center the data
            window_centered = window - np.mean(window, axis=1, keepdims=True)
            
            # PCA
            pca = PCA()
            pca.fit(window_centered.T)
            eigvals = pca.explained_variance_ratio_
            
            # Filter significant eigenvalues
            eigvals = eigvals[eigvals > 1e-10]
            
            if len(eigvals) == 0:
                d_effs.append(np.nan)
            else:
                # Shannon entropy
                p = eigvals / eigvals.sum()
                H = -np.sum(p * np.log(p + 1e-10))
                d_eff = np.exp(H)
                d_effs.append(d_eff)
                
            times.append((start + end) / 2)
            
        except Exception:
            d_effs.append(np.nan)
            times.append((start + end) / 2)
    
    # NaN cleanup
    valid_mask = ~np.isnan(d_effs)
    if np.any(valid_mask):
        d_effs = np.array(d_effs)[valid_mask]
        times = np.array(times)[valid_mask]
    else:
        d_effs = np.array([])
        times = np.array([])
        
    return d_effs, times

def compute_spectrum(signal_data, fs):
    """Compute the power spectrum"""
    if len(signal_data) == 0:
        return np.array([]), np.array([])
    
    try:
        signal_detrended = signal.detrend(signal_data)
        freqs, psd = signal.welch(signal_detrended, fs=fs, 
                                nperseg=min(64, len(signal_data)//2),
                                noverlap=None)
        return freqs, psd
    except:
        # Simple FFT fallback
        n = len(signal_data)
        freqs = np.fft.rfftfreq(n, 1/fs)
        psd = np.abs(np.fft.rfft(signal_detrended))**2 / n
        return freqs, psd

def compute_coherence(sig1, sig2, fs):
    """Compute the coherence between two signals"""
    min_len = min(len(sig1), len(sig2))
    if min_len < 8:
        return np.array([0]), np.array([0])
    
    sig1 = sig1[:min_len]
    sig2 = sig2[:min_len]
    
    try:
        freqs, coh = signal.coherence(sig1, sig2, fs=fs, 
                                    nperseg=min(32, len(sig1)//4))
        return freqs, coh
    except:
        return np.array([0]), np.array([0])

def phase_randomize(data, axis=1):
    """Randomize the phases while preserving the amplitude spectrum"""
    try:
        data_fft = fft(data, axis=axis)
        random_phases = np.exp(1j * 2 * np.pi * np.random.rand(*data_fft.shape))
        data_fft_randomized = np.abs(data_fft) * random_phases
        data_randomized = np.real(np.fft.ifft(data_fft_randomized, axis=axis))
        return data_randomized
    except:
        return data.copy()

def compute_horseshoe_effect(data, window_size, step_size):
    """Compute a horseshoe-effect score based on the component curvature"""
    n_channels, n_samples = data.shape
    horseshoe_scores = []
    
    n_windows = max(1, (n_samples - window_size) // step_size + 1)
    
    for i in range(min(10, n_windows)):  # Sample a few windows
        start = i * step_size
        end = start + window_size
        
        if end > n_samples:
            break
            
        window = data[:, start:end]
        window_centered = window - np.mean(window, axis=1, keepdims=True)
        
        try:
            pca = PCA()
            pca.fit(window_centered.T)
            components = pca.components_
            
            # Assess the curvature on the first two components
            if components.shape[0] >= 2:
                pc1, pc2 = components[0], components[1]
                # Simplified curvature score
                curvature = np.abs(np.corrcoef(pc1, pc2)[0, 1])
                horseshoe_scores.append(curvature)
                
        except:
            continue
    
    return np.mean(horseshoe_scores) if horseshoe_scores else 0.5

def perform_iaaft_test(data, window_size, step_size, fs, n_surrogates=5):
    """Test with IAAFT surrogates (simplified Theiler algorithm)"""
    d_eff_real, _ = compute_d_eff_sliding(data, window_size, step_size, fs)
    
    if len(d_eff_real) == 0:
        return 1.0
    
    surrogate_ratios = []
    
    for _ in range(n_surrogates):
        # Simple surrogate (channel-by-channel phase randomization)
        data_surrogate = phase_randomize(data, axis=1)
        d_eff_surrogate, _ = compute_d_eff_sliding(data_surrogate, window_size, step_size, fs)
        
        if len(d_eff_surrogate) > 0:
            spectrum_surrogate = compute_spectrum(d_eff_surrogate, fs/step_size)
            spectrum_real = compute_spectrum(d_eff_real, fs/step_size)
            ratio = np.sum(spectrum_surrogate[1]) / (np.sum(spectrum_real[1]) + 1e-10)
            surrogate_ratios.append(ratio)
    
    return np.mean(surrogate_ratios) if surrogate_ratios else 1.0

def compute_spectral_snr(signal_data, fs):
    """Compute the spectral signal-to-noise ratio"""
    if len(signal_data) == 0:
        return 0.0
    
    freqs, psd = compute_spectrum(signal_data, fs)
    
    if len(psd) == 0:
        return 0.0
    
    # Main peak vs background noise
    peak_height = np.max(psd)
    background_noise = np.median(psd)
    
    return peak_height / (background_noise + 1e-10)

# ============================================================================
# USAGE EXAMPLE
# ============================================================================

if __name__ == "__main__":
    import sys
    import argparse
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from common.usc import usc_dir

    _p = argparse.ArgumentParser(description="Detection of spurious oscillations (hoarse shoes) in EMA trajectories.")
    _p.add_argument("--usc-timit-root", default=None)
    _p.add_argument("--speaker", default="F1")
    _p.add_argument("--mat", default=None,
                    help="Path to a USC-TIMIT .mat (default: usctimit_ema_<spk>_011_015.mat in the database)")
    _a, _ = _p.parse_known_args()

    # Menu mode (v0.2): no CLI argument -> pick the .mat through a file
    # dialog; any argument keeps the behaviour above unchanged.
    if len(sys.argv) == 1:
        from usc_tools import gui
        _a.mat = str(gui.pick_file_or_exit(
            "USC-TIMIT .mat to analyse", kind="mat"))

    # 100Hz configuration
    fs = 100.0
    WSIZE = 15

   # Configuration to avoid warnings
    warnings.filterwarnings('ignore', category=RuntimeWarning)
    warnings.filterwarnings('ignore', category=UserWarning)

    print("="*70)
    print("TEST 1: EMA DATA")
    print("="*70)

    # FILE_PATH = outputs_dir / "video/F1ctw/ESTIM/usctimit_ema_f1_011_015.npy"
    FILE_PATH = (Path(_a.mat) if _a.mat
                 else usc_dir("mat", speaker=_a.speaker, cli_root=_a.usc_timit_root)
                 / f"usctimit_ema_{_a.speaker.lower()}_011_015.mat")
    
    try:
        print("📁 Reading data...")
        data = read_ema_npy_or_mat(FILE_PATH)
        print(f"📊 Data shape = {data.shape}")
        
        print("🔍 Analyzing oscillations...")
        # Parameters adjusted automatically if necessary    
		# For your data at 100Hz, 250ms window, 20ms step
        report = comprehensive_oscillation_validation(
			data.T,  # shape: (n_sensors, n_samples)
			window_size=WSIZE,    # 250ms at 100Hz 
			step_size=1,       # 20ms at 100Hz
			fs=100.0)
        print(report)
         
    except Exception as e:
        print(f"💥 Error during execution: {e}")
        import traceback
        traceback.print_exc()
     
    # Generation of test data (12 sensors, 20 seconds at 100Hz)
    np.random.seed(42)
    n_channels = 12
    duration = 20  # seconds
    n_samples = int(duration * fs)
    
    # Case 1: Data with a true syllabic oscillation (1.5Hz)
    t = np.linspace(0, duration, n_samples)
    true_oscillation = 0.4 * np.sin(2 * np.pi * 1.5 * t)  # 1.5Hz syllabic
    
    data_real = np.random.randn(n_channels, n_samples) * 0.3
    for i in range(n_channels):
        data_real[i, :] += true_oscillation + 0.2 * np.sin(2*np.pi*0.3*t + i*0.5)
    
    print("TEST WITH SIMULATED REAL DATA")
    print("="*50)
    
    # Validation with a 250ms window (25 samples at 100Hz)
    report = comprehensive_oscillation_validation(
        data=data_real,
        window_size=WSIZE,  # 250ms at 100Hz
        step_size=1,     # 20ms
        fs=fs
    )
    
    print(report)
    
    # Additional test with pure noise
    print("\n" + "="*50)
    print("TEST WITH PURE WHITE NOISE")
    print("="*50)
    
    data_noise = np.random.randn(n_channels, n_samples)
    report_noise = comprehensive_oscillation_validation(
        data=data_noise,
        window_size=WSIZE,
        step_size=1, 
        fs=fs
    )
    
    print(report_noise)