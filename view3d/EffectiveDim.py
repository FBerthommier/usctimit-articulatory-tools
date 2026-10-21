import numpy as np
import matplotlib.pyplot as plt
from scipy import signal, stats
from scipy.fft import fft, fftfreq
from sklearn.decomposition import PCA
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional
import warnings
import warnings
import scipy.io
from pathlib import Path

# ==============================================================================
# Lecture EMA (inchangée)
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
            print(f"→ {file_path.name}: {len(arr_list)} capteurs, shape={data.shape}")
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
        raise ValueError(f"Format non supporté : {file_path.suffix}")

@dataclass
class DimensionalityReport:
    """Rapport complet des mesures de dimensionnalité"""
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
    Calcule plusieurs mesures de dimensionnalité pour comparaison
    
    Méthodes implémentées :
    - 'entropy' : Entropie de Shannon (originale)
    - 'participation' : Participation Ratio
    - 'mle' : Maximum Likelihood Estimation
    - 'correlation' : Dimension de corrélation
    - 'svd' : Ratio SVD
    """
    
    n_channels, n_samples = data.shape
    reports = {}
    
    # Calcul pour chaque méthode
    if method in ['all', 'entropy']:
        d_eff, times = _compute_sliding_measure(
            data, window_size, step_size, fs, _entropy_dimensionality
        )
        reports['entropy'] = DimensionalityReport(
            method='Entropie de Shannon',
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
            method='Dimension de Corrélation',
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
    """Calcule une mesure de dimensionnalité par fenêtres glissantes"""
    n_channels, n_samples = data.shape
    
    # Ajustements de sécurité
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
        except Exception as e:
            measures.append(np.nan)
            times.append((start + end) / 2)
    
    # Nettoyage des NaN
    valid_mask = ~np.isnan(measures)
    if np.any(valid_mask):
        measures = np.array(measures)[valid_mask]
        times = np.array(times)[valid_mask]
    else:
        measures = np.array([])
        times = np.array([])
        
    return measures, times

# ============================================================================
# IMPLÉMENTATION DES DIFFÉRENTES MESURES
# ============================================================================

def _entropy_dimensionality(window):
    """Entropie de Shannon des valeurs propres (méthode originale)"""
    # Centrage
    window_centered = window - np.mean(window, axis=1, keepdims=True)
    
    # PCA
    pca = PCA()
    pca.fit(window_centered.T)
    eigvals = pca.explained_variance_ratio_
    
    # Filtrer valeurs propres significatives
    eigvals = eigvals[eigvals > 1e-10]
    
    if len(eigvals) == 0:
        return np.nan
    
    # Entropie de Shannon
    p = eigvals / eigvals.sum()
    H = -np.sum(p * np.log(p + 1e-10))
    d_eff = np.exp(H)
    
    return d_eff

def _participation_ratio(window):
    """
    Participation Ratio : (Σ λ_i)^2 / Σ λ_i^2
    Mesure robuste moins sensible aux petites valeurs propres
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
    Maximum Likelihood Estimation de la dimension intrinsèque
    Basé sur la méthode des plus proches voisins
    """
    window_centered = window - np.mean(window, axis=1, keepdims=True)
    
    # Transposer pour avoir les observations en lignes
    X = window_centered.T
    
    n_samples, n_features = X.shape
    
    if n_samples < k + 1:
        return np.nan
    
    try:
        # Calcul des distances aux k plus proches voisins
        from sklearn.neighbors import NearestNeighbors
        nbrs = NearestNeighbors(n_neighbors=k+1).fit(X)
        distances, indices = nbrs.kneighbors(X)
        
        # Distance au k-ième voisin (en excluant le point lui-même)
        r_k = distances[:, k]
        
        # MLE dimension estimation
        # Formule : d = 1/(1/n ∑ log(r_k(i)/r_1(i)))
        r_1 = distances[:, 1]  # Premier voisin (index 0 est le point lui-même)
        
        log_ratios = np.log(r_k / r_1)
        d_mle = 1.0 / (np.mean(log_ratios) + 1e-10)
        
        return max(1, min(n_features, d_mle))
    
    except Exception:
        return np.nan

def _correlation_dimension(window, epsilon=0.1):
    """
    Dimension de corrélation basée sur le comptage de paires
    Simplifiée pour les petites fenêtres
    """
    window_centered = window - np.mean(window, axis=1, keepdims=True)
    X = window_centered.T
    
    n_samples = X.shape[0]
    
    if n_samples < 2:
        return np.nan
    
    # Sous-échantillonnage pour l'efficacité
    max_pairs = min(100, n_samples)
    indices = np.random.choice(n_samples, size=max_pairs, replace=False)
    X_sampled = X[indices]
    
    # Calcul des distances
    from sklearn.metrics.pairwise import pairwise_distances
    distances = pairwise_distances(X_sampled)
    
    # Compter les paires à distance < epsilon
    np.fill_diagonal(distances, np.inf)  # Exclure la diagonale
    close_pairs = np.sum(distances < epsilon)
    
    # Normalisation
    total_pairs = max_pairs * (max_pairs - 1)
    correlation_sum = close_pairs / total_pairs if total_pairs > 0 else 0
    
    # Dimension de corrélation (approximation)
    if correlation_sum > 0:
        d_corr = np.log(correlation_sum) / np.log(epsilon)
    else:
        d_corr = 0
    
    return abs(d_corr)

def _svd_ratio(window):
    """
    Ratio des valeurs singulières : σ1 / (Σ σ_i)
    Mesure de la dominance de la première composante
    """
    window_centered = window - np.mean(window, axis=1, keepdims=True)
    
    # SVD
    U, S, Vt = np.linalg.svd(window_centered, full_matrices=False)
    
    if len(S) == 0 or np.sum(S) == 0:
        return np.nan
    
    # Ratio de la première valeur singulière
    svd_ratio = S[0] / np.sum(S)
    
    return svd_ratio

# ============================================================================
# MÉTRIQUES DE QUALITÉ
# ============================================================================

def _compute_stability_metrics(d_eff):
    """Calcule les métriques de stabilité de la mesure"""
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
    """Calcule la pente de la tendance linéaire"""
    if len(signal_data) < 2:
        return 0.0
    
    x = np.arange(len(signal_data))
    slope, _, _, _, _ = stats.linregress(x, signal_data)
    
    return slope

def _assess_measure_quality(d_eff, data, window_size, step_size, fs):
    """
    Évalue la qualité de la mesure sur une échelle 0-1
    """
    if len(d_eff) == 0:
        return 0.0
    
    quality_indicators = []
    
    # 1. Stabilité (faible variabilité)
    cv = np.std(d_eff) / (np.mean(d_eff) + 1e-10)
    stability_score = max(0, 1 - cv)
    quality_indicators.append(stability_score)
    
    # 2. Test sur bruit blanc
    noise_data = np.random.randn(*data.shape)
    noise_d_eff, _ = _compute_sliding_measure(
        noise_data, window_size, step_size, fs, 
        _entropy_dimensionality  # Tester avec la méthode de base pour comparaison
    )
    
    if len(noise_d_eff) > 0 and len(d_eff) > 0:
        noise_ratio = np.std(noise_d_eff) / (np.std(d_eff) + 1e-10)
        noise_score = max(0, 1 - noise_ratio)
    else:
        noise_score = 0.5
    
    quality_indicators.append(noise_score)
    
    # 3. Plausibilité des valeurs
    mean_val = np.mean(d_eff)
    if 0.1 <= mean_val <= data.shape[0] * 2:  # Plage raisonnable
        plausibility_score = 1.0
    else:
        plausibility_score = 0.0
    quality_indicators.append(plausibility_score)
    
    return np.mean(quality_indicators)

# ============================================================================
# COMPARAISON DES MÉTHODES
# ============================================================================

def compare_dimensionality_methods(
    data: np.ndarray,
    window_size: int,
    step_size: int,
    fs: float = 100.0,
    plot: bool = True
) -> Dict[str, any]:
    """
    Compare systématiquement toutes les méthodes de dimensionnalité
    """
    print("🔬 COMPARAISON DES MÉTHODES DE DIMENSIONNALITÉ")
    print(f"Fenêtre: {window_size} éch. ({window_size*10}ms)")
    
    # Calcul pour toutes les méthodes
    reports = compute_dimensionality_measures(data, window_size, step_size, fs, 'all')
    
    # Test sur bruit blanc pour référence
    noise_data = np.random.randn(*data.shape)
    noise_reports = compute_dimensionality_measures(noise_data, window_size, step_size, fs, 'all')
    
    # Analyse comparative
    comparison_results = {}
    
    for method_name, report in reports.items():
        noise_report = noise_reports.get(method_name)
        
        # Score de robustesse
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
    
    # Tri par score de qualité
    ranked_methods = sorted(
        comparison_results.items(),
        key=lambda x: x[1]['quality_score'] * 0.6 + x[1]['robustness'] * 0.4,
        reverse=True
    )
    
    # Affichage des résultats
    print("\n📊 CLASSEMENT DES MÉTHODES :")
    print("="*80)
    for i, (method_name, results) in enumerate(ranked_methods, 1):
        print(f"{i}. {results['method']:25} | Qualité: {results['quality_score']:.3f} | "
              f"Robustesse: {results['robustness']:.3f} | CV: {results['stability_cv']:.3f}")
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
    """Génère une recommandation basée sur les performances"""
    if report.quality_score > 0.8 and robustness > 0.7:
        return "🎯 EXCELLENT - Méthode recommandée"
    elif report.quality_score > 0.6 and robustness > 0.5:
        return "✅ BONNE - Méthode utilisable"
    elif report.quality_score > 0.4:
        return "⚠️  MOYENNE - À utiliser avec prudence"
    else:
        return "❌ FAIBLE - Méthode non recommandée"

def _plot_methods_comparison(reports, noise_reports, window_size):
    """Génère un graphique de comparaison des méthodes"""
    fig, axes = plt.subplots(2, 1, figsize=(12, 8))
    
    # Graphique des données réelles
    ax1 = axes[0]
    for method_name, report in reports.items():
        if len(report.d_eff) > 0:
            ax1.plot(report.times, report.d_eff, 
                    label=f"{report.method} (Q:{report.quality_score:.2f})",
                    linewidth=2, alpha=0.8)
    
    ax1.set_title(f'Comparaison des Mesures de Dimensionnalité - Fenêtre: {window_size} éch.')
    ax1.set_ylabel('Dimension effective')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Graphique du bruit blanc (référence)
    ax2 = axes[1]
    for method_name, report in noise_reports.items():
        if len(report.d_eff) > 0:
            ax2.plot(report.times, report.d_eff, 
                    label=f"{report.method}",
                    linewidth=1, alpha=0.6, linestyle='--')
    
    ax2.set_title('Référence: Bruit Blanc')
    ax2.set_xlabel('Échantillons')
    ax2.set_ylabel('Dimension effective')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()


def zero_phase_lowpass_filter(data, cutoff_freq=8.0, sample_rate=100.0, order=4):
    b, a = signal.butter(order, cutoff_freq / (sample_rate / 2), btype='low')
    return signal.filtfilt(b, a, data, axis=-1)

# ============================================================================
# EXEMPLE D'UTILISATION
# ============================================================================

if __name__ == "__main__":
    import sys
    import argparse
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from common.usc import usc_dir

    _p = argparse.ArgumentParser(description="Dimensionnalité effective des trajectoires EMA.")
    _p.add_argument("--usc-timit-root", default=None)
    _p.add_argument("--speaker", default="F1")
    _p.add_argument("--mat", default=None,
                    help="Chemin d'un .mat USC-TIMIT (défaut : usctimit_ema_<spk>_111_115.mat dans la base)")
    _a, _ = _p.parse_known_args()

    # Configuration
    WSIZE=25
    fs = 100.0

   # Configuration pour éviter les warnings
    warnings.filterwarnings('ignore', category=RuntimeWarning)
    warnings.filterwarnings('ignore', category=UserWarning)

    print("="*50)
    print("TEST 1 : DONNÉES EMA")
    print("="*50)

    # FILE_PATH = outputs_dir / "video/F1ctw/ESTIM/usctimit_ema_f1_011_015.npy"
    FILE_PATH = (Path(_a.mat) if _a.mat
                 else usc_dir("mat", speaker=_a.speaker, cli_root=_a.usc_timit_root)
                 / f"usctimit_ema_{_a.speaker.lower()}_111_115.mat")
    
    try:
        print("📁 Lecture des données...")
        data = read_ema_npy_or_mat(FILE_PATH)
        print(f"📊 Shape données = {data.shape}")

        # data_brut = read_ema_npy_or_mat(FILE_PATH)
        # print(f"📊 Shape données = {data_brut.shape}")
        # data = zero_phase_lowpass_filter(data_brut)

        
        print("🔍 Analyse des oscillations...")
        # Paramètres ajustés automatiquement si nécessaire    
		# Pour vos données à 100Hz, fenêtre de 250ms, pas de 20ms
        results = compare_dimensionality_methods(
			data.T,  # shape: (n_capteurs, n_échantillons)
			window_size=WSIZE,    # 250ms à 100Hz 
			step_size=1,       # 20ms à 100Hz
			fs=100.0)
         
    except Exception as e:
        print(f"💥 Erreur lors de l'exécution: {e}")
        import traceback
        traceback.print_exc()

    np.random.seed(42)   
    # Génération de données de test avec oscillation structurelle
    n_channels = 12
    duration = 20
    n_samples = int(duration * fs)
    
    t = np.linspace(0, duration, n_samples)
    
    # Données avec oscillation structurelle simulée
    data_structured = np.random.randn(n_channels, n_samples) * 0.3
    for i in range(n_channels):
        # Ajout d'une oscillation cohérente entre capteurs
        phase_shift = i * 0.5
        structural_oscillation = 0.4 * np.sin(2 * np.pi * 1.5 * t + phase_shift)
        data_structured[i, :] += structural_oscillation
 
    print("="*50) 
    print("TEST AVEC DONNÉES STRUCTURÉES")
    print("="*50)
    
    # Comparaison avec fenêtre de 250ms
    results = compare_dimensionality_methods(
        data=data_structured,
        window_size=WSIZE,  # 250ms à 100Hz
        step_size=1,     # 20ms
        fs=fs,
        plot=True
    )
    
    # Test complémentaire avec bruit pur
    print("\n" + "="*50)
    print("TEST AVEC BRUIT BLANC PUR")
    print("="*50)
    
    data_noise = np.random.randn(n_channels, n_samples)
    noise_results = compare_dimensionality_methods(
        data=data_noise,
        window_size=WSIZE,
        step_size=1,
        fs=fs,
        plot=True
    )