import numpy as np
import matplotlib.pyplot as plt
from scipy import signal, stats
from sklearn.decomposition import PCA
from dataclasses import dataclass
from typing import Dict, List
import warnings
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
class DimensionalityReport:
    """Full report of dimensionality measures"""
    method: str
    d_eff: np.ndarray
    times: np.ndarray
    stability_metrics: Dict[str, float]
    quality_score: float
    recommendations: List[str]

def compute_dimensionality_measures(
    data: np.ndarray,
    window_size: int,
    step_size: int,
    fs: float = 100.0,
    method: str = 'all'
) -> Dict[str, DimensionalityReport]:
    """
    Compute several dimensionality measures for comparison

    Implemented methods:
    - 'entropy': Shannon entropy (original)
    - 'participation': Participation Ratio
    - 'mle': Maximum Likelihood Estimation
    - 'correlation': Correlation dimension
    - 'svd': SVD ratio
    """
    
    n_channels, n_samples = data.shape
    reports = {}
    
    # Compute for each method
    if method in ['all', 'entropy']:
        d_eff, times = _compute_sliding_measure(
            data, window_size, step_size, fs, _entropy_dimensionality
        )
        reports['entropy'] = DimensionalityReport(
            method='Shannon entropy',
            d_eff=d_eff,
            times=times,
            stability_metrics=_compute_stability_metrics(d_eff),
            quality_score=_assess_measure_quality(d_eff, data, window_size, step_size, fs),
            recommendations=[]
        )
    
    if method in ['all', 'participation']:
        d_eff, times = _compute_sliding_measure(
            data, window_size, step_size, fs, _participation_ratio
        )
        reports['participation'] = DimensionalityReport(
            method='Participation Ratio',
            d_eff=d_eff,
            times=times,
            stability_metrics=_compute_stability_metrics(d_eff),
            quality_score=_assess_measure_quality(d_eff, data, window_size, step_size, fs),
            recommendations=[]
        )
    
    if method in ['all', 'mle']:
        d_eff, times = _compute_sliding_measure(
            data, window_size, step_size, fs, _mle_dimensionality
        )
        reports['mle'] = DimensionalityReport(
            method='Maximum Likelihood Estimation',
            d_eff=d_eff,
            times=times,
            stability_metrics=_compute_stability_metrics(d_eff),
            quality_score=_assess_measure_quality(d_eff, data, window_size, step_size, fs),
            recommendations=[]
        )
    
    if method in ['all', 'correlation']:
        d_eff, times = _compute_sliding_measure(
            data, window_size, step_size, fs, _correlation_dimension
        )
        reports['correlation'] = DimensionalityReport(
            method='Correlation dimension',
            d_eff=d_eff,
            times=times,
            stability_metrics=_compute_stability_metrics(d_eff),
            quality_score=_assess_measure_quality(d_eff, data, window_size, step_size, fs),
            recommendations=[]
        )
    
    if method in ['all', 'svd']:
        d_eff, times = _compute_sliding_measure(
            data, window_size, step_size, fs, _svd_ratio
        )
        reports['svd'] = DimensionalityReport(
            method='Ratio SVD',
            d_eff=d_eff,
            times=times,
            stability_metrics=_compute_stability_metrics(d_eff),
            quality_score=_assess_measure_quality(d_eff, data, window_size, step_size, fs),
            recommendations=[]
        )
    
    return reports

def _compute_sliding_measure(data, window_size, step_size, fs, measure_function):
    """Compute a dimensionality measure with sliding windows"""
    n_channels, n_samples = data.shape
    
    # Safety adjustments
    if window_size > n_samples:
        window_size = max(10, n_samples // 2)
    if step_size <= 0:
        step_size = 1
    
    n_windows = max(1, (n_samples - window_size) // step_size + 1)
    
    measures = []
    times = []
    
    for i in range(n_windows):
        start = i * step_size
        end = start + window_size
        
        if end > n_samples:
            break
            
        window = data[:, start:end]
        
        try:
            measure = measure_function(window)
            measures.append(measure)
            times.append((start + end) / 2)
        except Exception:
            measures.append(np.nan)
            times.append((start + end) / 2)
    
    # NaN cleanup
    valid_mask = ~np.isnan(measures)
    if np.any(valid_mask):
        measures = np.array(measures)[valid_mask]
        times = np.array(times)[valid_mask]
    else:
        measures = np.array([])
        times = np.array([])
        
    return measures, times

# ============================================================================
# IMPLEMENTATION OF THE DIFFERENT MEASURES
# ============================================================================

def _entropy_dimensionality(window):
    """Shannon entropy of the eigenvalues (original method)"""
    # Centering
    window_centered = window - np.mean(window, axis=1, keepdims=True)
    
    # PCA
    pca = PCA()
    pca.fit(window_centered.T)
    eigvals = pca.explained_variance_ratio_
    
    # Filter significant eigenvalues
    eigvals = eigvals[eigvals > 1e-10]
    
    if len(eigvals) == 0:
        return np.nan
    
    # Shannon entropy
    p = eigvals / eigvals.sum()
    H = -np.sum(p * np.log(p + 1e-10))
    d_eff = np.exp(H)
    
    return d_eff

def _participation_ratio(window):
    """
    Participation Ratio: (Σ λ_i)^2 / Σ λ_i^2
    Robust measure, less sensitive to small eigenvalues
    """
    window_centered = window - np.mean(window, axis=1, keepdims=True)
    
    # PCA
    pca = PCA()
    pca.fit(window_centered.T)
    eigvals = pca.explained_variance_
    
    # Participation Ratio
    sum_eigvals = np.sum(eigvals)
    sum_sq_eigvals = np.sum(eigvals**2)
    
    if sum_sq_eigvals == 0:
        return np.nan
    
    PR = (sum_eigvals**2) / sum_sq_eigvals
    return PR

def _mle_dimensionality(window, k=5):
    """
    Maximum Likelihood Estimation of the intrinsic dimension
    Based on the nearest-neighbors method
    """
    window_centered = window - np.mean(window, axis=1, keepdims=True)
    
    # Transpose so that observations are rows
    X = window_centered.T
    
    n_samples, n_features = X.shape
    
    if n_samples < k + 1:
        return np.nan
    
    try:
        # Compute distances to the k nearest neighbors
        from sklearn.neighbors import NearestNeighbors
        nbrs = NearestNeighbors(n_neighbors=k+1).fit(X)
        distances, indices = nbrs.kneighbors(X)
        
        # Distance to the k-th neighbor (excluding the point itself)
        r_k = distances[:, k]
        
        # MLE dimension estimation
        # Formule : d = 1/(1/n ∑ log(r_k(i)/r_1(i)))
        r_1 = distances[:, 1]  # First neighbor (index 0 is the point itself)
        
        log_ratios = np.log(r_k / r_1)
        d_mle = 1.0 / (np.mean(log_ratios) + 1e-10)
        
        return max(1, min(n_features, d_mle))
    
    except Exception:
        return np.nan

def _correlation_dimension(window, epsilon=0.1):
    """
    Correlation dimension based on pair counting
    Simplified for small windows
    """
    window_centered = window - np.mean(window, axis=1, keepdims=True)
    X = window_centered.T
    
    n_samples = X.shape[0]
    
    if n_samples < 2:
        return np.nan
    
    # Subsampling for efficiency
    max_pairs = min(100, n_samples)
    indices = np.random.choice(n_samples, size=max_pairs, replace=False)
    X_sampled = X[indices]
    
    # Compute distances
    from sklearn.metrics.pairwise import pairwise_distances
    distances = pairwise_distances(X_sampled)
    
    # Count pairs at distance < epsilon
    np.fill_diagonal(distances, np.inf)  # Exclude the diagonal
    close_pairs = np.sum(distances < epsilon)
    
    # Normalization
    total_pairs = max_pairs * (max_pairs - 1)
    correlation_sum = close_pairs / total_pairs if total_pairs > 0 else 0
    
    # Correlation dimension (approximation)
    if correlation_sum > 0:
        d_corr = np.log(correlation_sum) / np.log(epsilon)
    else:
        d_corr = 0
    
    return abs(d_corr)

def _svd_ratio(window):
    """
    Ratio of singular values: σ1 / (Σ σ_i)
    Measures the dominance of the first component
    """
    window_centered = window - np.mean(window, axis=1, keepdims=True)
    
    # SVD
    U, S, Vt = np.linalg.svd(window_centered, full_matrices=False)
    
    if len(S) == 0 or np.sum(S) == 0:
        return np.nan
    
    # Ratio of the first singular value
    svd_ratio = S[0] / np.sum(S)
    
    return svd_ratio

# ============================================================================
# QUALITY METRICS
# ============================================================================

def _compute_stability_metrics(d_eff):
    """Compute the stability metrics of the measure"""
    if len(d_eff) == 0:
        return {
            'mean': np.nan,
            'std': np.nan,
            'cv': np.nan,
            'trend': np.nan
        }
    
    metrics = {
        'mean': np.mean(d_eff),
        'std': np.std(d_eff),
        'cv': np.std(d_eff) / (np.mean(d_eff) + 1e-10),
        'trend': _compute_trend(d_eff)
    }
    
    return metrics

def _compute_trend(signal_data):
    """Compute the slope of the linear trend"""
    if len(signal_data) < 2:
        return 0.0
    
    x = np.arange(len(signal_data))
    slope, _, _, _, _ = stats.linregress(x, signal_data)
    
    return slope

def _assess_measure_quality(d_eff, data, window_size, step_size, fs):
    """
    Assess the quality of the measure on a 0-1 scale
    """
    if len(d_eff) == 0:
        return 0.0
    
    quality_indicators = []
    
    # 1. Stability (low variability)
    cv = np.std(d_eff) / (np.mean(d_eff) + 1e-10)
    stability_score = max(0, 1 - cv)
    quality_indicators.append(stability_score)
    
    # 2. Test on white noise
    noise_data = np.random.randn(*data.shape)
    noise_d_eff, _ = _compute_sliding_measure(
        noise_data, window_size, step_size, fs, 
        _entropy_dimensionality  # Test with the base method for comparison
    )
    
    if len(noise_d_eff) > 0 and len(d_eff) > 0:
        noise_ratio = np.std(noise_d_eff) / (np.std(d_eff) + 1e-10)
        noise_score = max(0, 1 - noise_ratio)
    else:
        noise_score = 0.5
    
    quality_indicators.append(noise_score)
    
    # 3. Plausibility of the values
    mean_val = np.mean(d_eff)
    if 0.1 <= mean_val <= data.shape[0] * 2:  # Reasonable range
        plausibility_score = 1.0
    else:
        plausibility_score = 0.0
    quality_indicators.append(plausibility_score)
    
    return np.mean(quality_indicators)

# ============================================================================
# METHOD COMPARISON
# ============================================================================

def compare_dimensionality_methods(
    data: np.ndarray,
    window_size: int,
    step_size: int,
    fs: float = 100.0,
    plot: bool = True
) -> Dict[str, any]:
    """
    Systematically compare all dimensionality methods
    """
    print("🔬 COMPARING DIMENSIONALITY METHODS")
    print(f"Window: {window_size} samples ({window_size*10}ms)")
    
    # Compute for all methods
    reports = compute_dimensionality_measures(data, window_size, step_size, fs, 'all')
    
    # White-noise test for reference
    noise_data = np.random.randn(*data.shape)
    noise_reports = compute_dimensionality_measures(noise_data, window_size, step_size, fs, 'all')
    
    # Comparative analysis
    comparison_results = {}
    
    for method_name, report in reports.items():
        noise_report = noise_reports.get(method_name)
        
        # Robustness score
        if noise_report and len(report.d_eff) > 0 and len(noise_report.d_eff) > 0:
            noise_ratio = np.std(noise_report.d_eff) / (np.std(report.d_eff) + 1e-10)
            robustness = max(0, 1 - noise_ratio)
        else:
            robustness = 0.5
        
        comparison_results[method_name] = {
            'method': report.method,
            'quality_score': report.quality_score,
            'robustness': robustness,
            'stability_cv': report.stability_metrics['cv'],
            'mean_value': report.stability_metrics['mean'],
            'recommendation': _generate_recommendation(method_name, report, robustness)
        }
    
    # Sort by quality score
    ranked_methods = sorted(
        comparison_results.items(),
        key=lambda x: x[1]['quality_score'] * 0.6 + x[1]['robustness'] * 0.4,
        reverse=True
    )
    
    # Display the results
    print("\n📊 METHOD RANKING:")
    print("="*80)
    for i, (method_name, results) in enumerate(ranked_methods, 1):
        print(f"{i}. {results['method']:25} | Quality: {results['quality_score']:.3f} | "
              f"Robustness: {results['robustness']:.3f} | CV: {results['stability_cv']:.3f}")
        print(f"   → {results['recommendation']}")
    
    # Visualisation
    if plot and any(len(report.d_eff) > 0 for report in reports.values()):
        _plot_methods_comparison(reports, noise_reports, window_size)
    
    return {
        'ranked_methods': ranked_methods,
        'detailed_reports': reports,
        'noise_reports': noise_reports
    }

def _generate_recommendation(method_name, report, robustness):
    """Generate a recommendation based on performance"""
    if report.quality_score > 0.8 and robustness > 0.7:
        return "🎯 EXCELLENT - Recommended method"
    elif report.quality_score > 0.6 and robustness > 0.5:
        return "✅ GOOD - Usable method"
    elif report.quality_score > 0.4:
        return "⚠️  AVERAGE - Use with caution"
    else:
        return "❌ WEAK - Method not recommended"

def _plot_methods_comparison(reports, noise_reports, window_size):
    """Generate a method comparison plot"""
    fig, axes = plt.subplots(2, 1, figsize=(12, 8))
    
    # Plot of the real data
    ax1 = axes[0]
    for method_name, report in reports.items():
        if len(report.d_eff) > 0:
            ax1.plot(report.times, report.d_eff, 
                    label=f"{report.method} (Q:{report.quality_score:.2f})",
                    linewidth=2, alpha=0.8)
    
    ax1.set_title(f'Dimensionality Measures Comparison - Window: {window_size} samples')
    ax1.set_ylabel('Effective dimension')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # White-noise plot (reference)
    ax2 = axes[1]
    for method_name, report in noise_reports.items():
        if len(report.d_eff) > 0:
            ax2.plot(report.times, report.d_eff, 
                    label=f"{report.method}",
                    linewidth=1, alpha=0.6, linestyle='--')
    
    ax2.set_title('Reference: White Noise')
    ax2.set_xlabel('Samples')
    ax2.set_ylabel('Effective dimension')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()


def zero_phase_lowpass_filter(data, cutoff_freq=8.0, sample_rate=100.0, order=4):
    b, a = signal.butter(order, cutoff_freq / (sample_rate / 2), btype='low')
    return signal.filtfilt(b, a, data, axis=-1)

# ============================================================================
# USAGE EXAMPLE
# ============================================================================

if __name__ == "__main__":
    import sys
    import argparse
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from common.usc import usc_dir

    _p = argparse.ArgumentParser(description="Effective dimensionality of EMA trajectories.")
    _p.add_argument("--usc-timit-root", default=None)
    _p.add_argument("--speaker", default="F1")
    _p.add_argument("--mat", default=None,
                    help="Path to a USC-TIMIT .mat (default: usctimit_ema_<spk>_111_115.mat in the database)")
    _a, _ = _p.parse_known_args()

    # Menu mode (v0.2): no CLI argument -> pick the .mat through a file
    # dialog; any argument keeps the behaviour above unchanged.
    if len(sys.argv) == 1:
        from usc_tools import gui
        _a.mat = str(gui.pick_file_or_exit(
            "USC-TIMIT .mat to analyse", kind="mat"))

    # Configuration
    WSIZE=25
    fs = 100.0

   # Configuration to avoid warnings
    warnings.filterwarnings('ignore', category=RuntimeWarning)
    warnings.filterwarnings('ignore', category=UserWarning)

    print("="*50)
    print("TEST 1: EMA DATA")
    print("="*50)

    # FILE_PATH = outputs_dir / "video/F1ctw/ESTIM/usctimit_ema_f1_011_015.npy"
    FILE_PATH = (Path(_a.mat) if _a.mat
                 else usc_dir("mat", speaker=_a.speaker, cli_root=_a.usc_timit_root)
                 / f"usctimit_ema_{_a.speaker.lower()}_111_115.mat")
    
    try:
        print("📁 Reading data...")
        data = read_ema_npy_or_mat(FILE_PATH)
        print(f"📊 Data shape = {data.shape}")

        # data_brut = read_ema_npy_or_mat(FILE_PATH)
        # print(f"📊 Data shape = {data_brut.shape}")
        # data = zero_phase_lowpass_filter(data_brut)

        
        print("🔍 Analyzing oscillations...")
        # Parameters adjusted automatically if necessary    
		# For your data at 100Hz, 250ms window, 20ms step
        results = compare_dimensionality_methods(
			data.T,  # shape: (n_sensors, n_samples)
			window_size=WSIZE,    # 250ms at 100Hz 
			step_size=1,       # 20ms at 100Hz
			fs=100.0)
         
    except Exception as e:
        print(f"💥 Error during execution: {e}")
        import traceback
        traceback.print_exc()

    np.random.seed(42)   
    # Generation of test data with a structural oscillation
    n_channels = 12
    duration = 20
    n_samples = int(duration * fs)
    
    t = np.linspace(0, duration, n_samples)
    
    # Data with simulated structural oscillation
    data_structured = np.random.randn(n_channels, n_samples) * 0.3
    for i in range(n_channels):
        # Add an oscillation coherent across sensors
        phase_shift = i * 0.5
        structural_oscillation = 0.4 * np.sin(2 * np.pi * 1.5 * t + phase_shift)
        data_structured[i, :] += structural_oscillation
 
    print("="*50) 
    print("TEST WITH STRUCTURED DATA")
    print("="*50)
    
    # Comparison with a 250ms window
    results = compare_dimensionality_methods(
        data=data_structured,
        window_size=WSIZE,  # 250ms at 100Hz
        step_size=1,     # 20ms
        fs=fs,
        plot=True
    )
    
    # Additional test with pure noise
    print("\n" + "="*50)
    print("TEST WITH PURE WHITE NOISE")
    print("="*50)
    
    data_noise = np.random.randn(n_channels, n_samples)
    noise_results = compare_dimensionality_methods(
        data=data_noise,
        window_size=WSIZE,
        step_size=1,
        fs=fs,
        plot=True
    )