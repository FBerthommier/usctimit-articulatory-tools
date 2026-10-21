import numpy as np
import matplotlib.pyplot as plt
from scipy import signal, stats
from scipy.fft import fft, fftfreq
from dataclasses import dataclass
from typing import Dict, List, Tuple, Any
import warnings
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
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
class ValidationReport:
    """Rapport complet de validation des oscillations"""
    window_size: int  # en échantillons (100Hz -> window_size=25 pour 250ms)
    step_size: int    # en échantillons
    overall_verdict: str
    confidence_score: float
    detailed_results: Dict[str, Any]
    recommendations: List[str]
    
    def __str__(self):
        report = f"\n{'='*80}\n"
        report += f"RAPPORT EXHAUSTIF DE VALIDATION DES OSCILLATIONS\n"
        report += f"Fenêtre: {self.window_size} éch. ({self.window_size*10}ms), Step: {self.step_size} éch.\n"
        report += f"{'='*80}\n\n"
        
        report += f"VERDICT GLOBAL: {self.overall_verdict}\n"
        report += f"SCORE DE CONFIANCE: {self.confidence_score:.1%}\n\n"
        
        report += "RÉSULTATS DÉTAILLÉS:\n"
        for test_name, result in self.detailed_results.items():
            report += f"\n{test_name.upper()}:\n"
            if isinstance(result, dict):
                for key, value in result.items():
                    report += f"  • {key}: {value}\n"
            else:
                report += f"  {result}\n"
        
        if self.recommendations:
            report += f"\nRECOMMANDATIONS:\n"
            for rec in self.recommendations:
                report += f"  → {rec}\n"
        
        report += f"\n{'='*80}\n"
        return report

def comprehensive_oscillation_validation(
    data: np.ndarray,
    window_size: int,  # en échantillons (100Hz)
    step_size: int,    # en échantillons  
    fs: float = 100.0  # 100Hz
) -> ValidationReport:
    """
    Validation exhaustive des oscillations dans des fenêtres courtes
    avec mécanismes de sécurité stricts contre les artefacts
    """
    
    n_channels, n_samples = data.shape
    detailed_results = {}
    recommendations = []
    test_scores = []
    
    print(f"🔬 DÉMARRAGE VALIDATION EXHAUSTIVE - Fenêtre: {window_size}éch ({window_size*10}ms)")
    
    # ============================================================================
    # 1. TEST MÉTHODOLOGIQUE DE BASE
    # ============================================================================
    
    print("1. Tests méthodologiques de base...")
    
    # 1.1 Test Bruit Blanc
    noise_data = np.random.randn(*data.shape)
    d_eff_real, times = compute_d_eff_sliding(data, window_size, step_size, fs)
    d_eff_noise, _ = compute_d_eff_sliding(noise_data, window_size, step_size, fs)
    
    if len(d_eff_real) > 0 and len(d_eff_noise) > 0:
        spectrum_real = compute_spectrum(d_eff_real, fs/step_size)
        spectrum_noise = compute_spectrum(d_eff_noise, fs/step_size)
        noise_ratio = np.sum(spectrum_noise[1]) / (np.sum(spectrum_real[1]) + 1e-10)
    else:
        noise_ratio = 1.0  # Cas défavorable
    
    # SEUIL BEAUCOUP PLUS STRICT
    noise_test_passed = noise_ratio < 0.15  # Réduit de 0.3 à 0.15
    test_scores.append(1.0 if noise_test_passed else 0.0)
    
    detailed_results["test_bruit_blanc"] = {
        "ratio_oscillations_bruit_signal": f"{noise_ratio:.3f}",
        "seuil": "< 0.15",  # Seuil mis à jour
        "statut": "✅ PASSÉ" if noise_test_passed else "❌ ÉCHEC",
        "interprétation": "Faible génération d'oscillations sur bruit aléatoire" if noise_test_passed 
                         else "Oscillations significatives sur bruit blanc"
    }
    
    # 1.2 Test Signal Constant
    const_data = np.ones_like(data) * np.mean(data, axis=1, keepdims=True)
    d_eff_const, _ = compute_d_eff_sliding(const_data, window_size, step_size, fs)
    
    if len(d_eff_const) > 0:
        const_variability = np.std(d_eff_const) / (np.mean(d_eff_const) + 1e-10)
    else:
        const_variability = 1.0
    
    const_test_passed = const_variability < 0.05
    test_scores.append(1.0 if const_test_passed else 0.0)
    
    detailed_results["test_signal_constant"] = {
        "coefficient_variation": f"{const_variability:.3f}",
        "seuil": "< 0.05", 
        "statut": "✅ PASSÉ" if const_test_passed else "❌ ÉCHEC",
        "interprétation": "Bonne stabilité sur signal constant" if const_test_passed
                         else "Variations artificielles sur signal constant"
    }
    
    # ============================================================================
    # 2. TESTS DE ROBUSTESSE PARAMÉTRIQUE
    # ============================================================================
    
    print("2. Tests de robustesse paramétrique...")
    
    # 2.1 Sensibilité à la taille de fenêtre
    window_sizes = [int(window_size * 0.7), window_size, int(window_size * 1.3)]
    dominant_freqs = []
    amplitude_variations = []
    
    for ws in window_sizes:
        if ws >= 10 and ws <= n_samples:  # Taille valide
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
    
    detailed_results["test_robustesse_fenetre"] = {
        "variabilité_fréquence": f"{freq_variability:.3f}",
        "variabilité_amplitude": f"{amp_variability:.3f}",
        "seuils": "< 0.3 (freq), < 0.4 (amp)",
        "statut": "✅ PASSÉ" if robustness_passed else "⚠️ LIMITE",
        "fréquences_dominantes": [f"{f:.2f}Hz" for f in dominant_freqs],
        "interprétation": "Oscillations stables aux paramètres" if robustness_passed
                         else "Sensibilité aux paramètres de fenêtre"
    }
    
    # ============================================================================
    # 3. TESTS DE VALIDATION PHYSIOLOGIQUE
    # ============================================================================
    
    print("3. Tests de validation physiologique...")
    
    # 3.1 Cohérence spectrale avec données sources
    coherence_scores = []
    for i in range(min(3, n_channels)):
        if len(d_eff_real) * step_size <= len(data[i]):
            coh_freqs, coh_vals = compute_coherence(
                data[i, :len(d_eff_real)*step_size:step_size], 
                d_eff_real, fs/step_size
            )
            coherence_scores.append(np.max(coh_vals))
    
    mean_coherence = np.mean(coherence_scores) if coherence_scores else 0.0
    
    # SEUIL PLUS STRICT
    coherence_passed = mean_coherence > 0.5  # Augmenté de 0.4 à 0.5
    coherence_score = min(1.0, mean_coherence / 0.6)  # Normalisé
    test_scores.append(coherence_score)
    
    detailed_results["test_coherence_spectrale"] = {
        "cohérence_moyenne": f"{mean_coherence:.3f}",
        "seuil": "> 0.5",  # Seuil mis à jour
        "statut": "✅ PASSÉ" if coherence_passed else "❌ ÉCHEC",
        "interprétation": "Forte corrélation avec données sources" if coherence_passed
                         else "Faible lien avec dynamiques articulatoires"
    }
    
    # 3.2 Plausibilité fréquentielle
    if len(d_eff_real) > 0:
        freqs, psd = compute_spectrum(d_eff_real, fs/step_size)
        if len(psd) > 0:
            dominant_freq = freqs[np.argmax(psd)]
            # Plage physiologique élargie pour la parole
            plausible_range = (0.2, 10.0)  # 0.2-10Hz pour couvrir rythme phrastique à micro-prosodie
            freq_plausible = plausible_range[0] <= dominant_freq <= plausible_range[1]
            
            # Classification précise
            if dominant_freq <= 0.5:
                freq_type = "rythme_phrastique"
            elif dominant_freq <= 2.0:
                freq_type = "rythme_syllabique" 
            else:
                freq_type = "micro_prosodie"
        else:
            dominant_freq = np.nan
            freq_plausible = False
            freq_type = "indéterminé"
    else:
        dominant_freq = np.nan
        freq_plausible = False
        freq_type = "indéterminé"
    
    freq_score = 1.0 if freq_plausible else 0.0
    test_scores.append(freq_score)
    
    detailed_results["test_plausibilite_frequence"] = {
        "fréquence_dominante": f"{dominant_freq:.2f} Hz" if not np.isnan(dominant_freq) else "N/A",
        "plage_physiologique": f"{plausible_range[0]}-{plausible_range[1]} Hz",
        "type_rythme": freq_type,
        "statut": "✅ PASSÉ" if freq_plausible else "❌ ÉCHEC",
        "interprétation": f"Fréquence compatible avec {freq_type}" if freq_plausible
                         else "Fréquence en dehors des plages physiologiques"
    }
    
    # ============================================================================
    # 4. TESTS CONTRE ARTEFACTS CONNUS
    # ============================================================================
    
    print("4. Tests contre artefacts connus...")
    
    # 4.1 Randomisation de phase
    data_shuffled = phase_randomize(data, axis=1)
    d_eff_shuffled, _ = compute_d_eff_sliding(data_shuffled, window_size, step_size, fs)
    
    if len(d_eff_shuffled) > 0:
        spectrum_shuffled = compute_spectrum(d_eff_shuffled, fs/step_size)
        shuffle_ratio = np.sum(spectrum_shuffled[1]) / (np.sum(spectrum_real[1]) + 1e-10)
    else:
        shuffle_ratio = 1.0
    
    # SEUIL BEAUCOUP PLUS STRICT
    shuffle_passed = shuffle_ratio < 0.4  # Réduit de 0.5 à 0.4
    shuffle_score = max(0, 1 - shuffle_ratio)  # Inverser le ratio
    test_scores.append(shuffle_score)
    
    detailed_results["test_randomisation_phase"] = {
        "ratio_persistance": f"{shuffle_ratio:.3f}",
        "seuil": "< 0.4",  # Seuil mis à jour
        "statut": "✅ PASSÉ" if shuffle_passed else "❌ ÉCHEC", 
        "interprétation": "Oscillations dépendent de la structure temporelle" if shuffle_passed
                         else "Oscillations persistent après destruction structure temporelle"
    }
    
    # 4.2 Effet Horseshoe
    horseshoe_score = compute_horseshoe_effect(data, window_size, step_size)
    horseshoe_passed = horseshoe_score < 0.3
    horseshoe_score_norm = max(0, 1 - horseshoe_score / 0.5)  # Normalisé [0,1]
    test_scores.append(horseshoe_score_norm)
    
    detailed_results["test_effet_horseshoe"] = {
        "score_horseshoe": f"{horseshoe_score:.3f}",
        "seuil": "< 0.3",
        "statut": "✅ PASSÉ" if horseshoe_passed else "❌ ÉCHEC",
        "interprétation": "Faible courbure artificielle des données" if horseshoe_passed
                         else "Présence d'effet horseshoe (courbure PCA)"
    }
    
    # 4.3 Test IAAFT (Algorithm Theiler)
    iaaft_ratio = perform_iaaft_test(data, window_size, step_size, fs)
    
    # SEUIL PLUS STRICT
    iaaft_passed = iaaft_ratio < 0.5  # Réduit de 0.6 à 0.5
    iaaft_score = max(0, 1 - iaaft_ratio)
    test_scores.append(iaaft_score)
    
    detailed_results["test_surrogates_iaaft"] = {
        "ratio_iaaft": f"{iaaft_ratio:.3f}",
        "seuil": "< 0.5",  # Seuil mis à jour
        "statut": "✅ PASSÉ" if iaaft_passed else "❌ ÉCHEC",
        "interprétation": "Oscillations différentes des surrogates IAAFT" if iaaft_passed
                         else "Similarité avec signaux conservant spectre+distribution"
    }
    
    # ============================================================================
    # 5. TESTS STATISTIQUES
    # ============================================================================
    
    print("5. Tests statistiques...")
    
    # 5.1 Test de stationnarité (ADF simplifié)
    if len(d_eff_real) > 10:
        # Différenciation pour stationnarité
        d_eff_diff = np.diff(d_eff_real)
        stationarity_score = 1 - (np.std(d_eff_diff) / (np.std(d_eff_real) + 1e-10))
    else:
        stationarity_score = 0.5
    
    stationarity_passed = stationarity_score > 0.3
    test_scores.append(stationarity_score)
    
    detailed_results["test_stationnarite"] = {
        "score_stationnarité": f"{stationarity_score:.3f}",
        "seuil": "> 0.3",
        "statut": "✅ PASSÉ" if stationarity_passed else "⚠️ LIMITE",
        "interprétation": "Comportement stationnaire" if stationarity_passed
                         else "Tendance ou rupture potentielle"
    }
    
    # 5.2 Test de significativité spectrale
    if len(d_eff_real) > 0:
        spectral_snr = compute_spectral_snr(d_eff_real, fs/step_size)
    else:
        spectral_snr = 0.0
    
    # SEUIL PLUS STRICT ET PLAGE RAISONNABLE
    # Un SNR très élevé sur bruit blanc est suspect
    spectral_passed = spectral_snr > 5.0 and spectral_snr < 100.0  # Plage raisonnable
    spectral_score = min(1.0, spectral_snr / 20.0)  # Normalisé différemment
    test_scores.append(spectral_score)
    
    detailed_results["test_significativite_spectrale"] = {
        "rapport_signal_bruit_spectral": f"{spectral_snr:.2f}",
        "seuil": "5.0 < SNR < 100.0",  # Seuil mis à jour
        "statut": "✅ PASSÉ" if spectral_passed else "❌ ÉCHEC",
        "interprétation": "Pic spectral significatif et raisonnable" if spectral_passed
                         else "Pic spectral suspect (trop faible ou trop élevé)"
    }
    
    # ============================================================================
    # MÉCANISMES DE SÉCURITÉ STRICTS
    # ============================================================================
    
    # Score de confiance global initial
    confidence_score = np.mean(test_scores)
    
    # VETO 1: Si la méthode génère des oscillations sur bruit blanc
    veto_active = False
    if noise_ratio > 0.8:  # Seuil critique
        confidence_score = 0.1  # Forcer un score très bas
        veto_active = True
        recommendations.insert(0, "🚨 CRITIQUE: La méthode génère des oscillations sur bruit blanc - Revoir l'analyse")
    
    # VETO 2: Si les oscillations persistent fortement après randomisation
    elif shuffle_ratio > 0.8:
        confidence_score = max(0.2, confidence_score * 0.5)  # Réduction drastique
        veto_active = True
        recommendations.insert(0, "🚨 CRITIQUE: Oscillations indépendantes de la structure temporelle")
    
    # TESTS CRITIQUES OBLIGATOIRES
    tests_critiques = [
        ("bruit_blanc", noise_test_passed, noise_ratio),
        ("randomisation_phase", shuffle_passed, shuffle_ratio),
        ("coherence_spectrale", coherence_passed, mean_coherence)
    ]
    
    # Compter les tests critiques réussis
    tests_critiques_reussis = sum(1 for name, passed, value in tests_critiques if passed)
    
    # VETO 3: Si moins de 2 tests critiques sur 3
    if tests_critiques_reussis < 2 and not veto_active:
        confidence_score = max(0.1, confidence_score * 0.3)
        veto_active = True
        recommendations.insert(0, f"🚨 CRITIQUE: Seulement {tests_critiques_reussis}/3 tests critiques validés")
    
    # ============================================================================
    # COMPTAGE AVEC PONDÉRATION CRITIQUE
    # ============================================================================
    
    test_statuses = [
        noise_test_passed,           # test_bruit_blanc
        const_test_passed,           # test_signal_constant  
        robustness_passed,           # test_robustesse_fenetre
        coherence_passed,            # test_coherence_spectrale
        freq_plausible,              # test_plausibilite_frequence
        shuffle_passed,              # test_randomisation_phase
        horseshoe_passed,            # test_effet_horseshoe
        iaaft_passed,                # test_surrogates_iaaft
        stationarity_passed,         # test_stationnarite
        spectral_passed              # test_significativite_spectrale
    ]
    
    # Pondération : tests critiques comptent double
    poids_tests = [2, 1, 1, 2, 1, 2, 1, 1, 1, 1]  # Tests critiques ×2
    
    score_pondere = 0
    points_max = 0
    
    for i, (passe, poids) in enumerate(zip(test_statuses, poids_tests)):
        score_pondere += (1 if passe else 0) * poids
        points_max += poids
    
    tests_reussis_ponderes = f"{score_pondere:.1f}/{points_max}"
    
    # Score final avec pondération
    confidence_score_final = min(confidence_score, score_pondere / points_max)
    
    # ============================================================================
    # VERDICT FINAL BEAUCOUP PLUS STRICT
    # ============================================================================
    
    if veto_active:
        overall_verdict = "❌ DONNÉES INVALIDES - Artefacts dominants"
    elif confidence_score_final >= 0.8 and tests_critiques_reussis >= 2:
        overall_verdict = "🎯 HAUTE CONFIANCE - Oscillations validées"
    elif confidence_score_final >= 0.6 and tests_critiques_reussis >= 2:
        overall_verdict = "✅ BONNE CONFIANCE - Oscillations probables"  
    elif confidence_score_final >= 0.4:
        overall_verdict = "⚠️  CONFIANCE TRÈS LIMITÉE - Signaux mixtes"
    else:
        overall_verdict = "❌ DONNÉES INVALIDES - Artefacts dominants"
    
    # Recommandations spécifiques basées sur les tests
    if not noise_test_passed and not veto_active:
        recommendations.append("Augmenter la taille de fenêtre pour réduire les artefacts")
    
    if not coherence_passed and not veto_active:
        recommendations.append("Vérifier l'alignement temporel avec les données sources")
    
    if shuffle_ratio > 0.5 and not veto_active:
        recommendations.append("Les oscillations pourraient être des artefacts de structure")
    
    # Ajout des scores détaillés avec informations de sécurité
    detailed_results["scores_detailles"] = {
        "score_global": f"{confidence_score_final:.3f}",
        "tests_reussis_ponderes": tests_reussis_ponderes,
        "tests_critiques_reussis": f"{tests_critiques_reussis}/3",
        "veto_active": "OUI" if veto_active else "NON",
        "tests_avec_veto": ["bruit_blanc > 0.8", "randomisation_phase > 0.8", "tests_critiques < 2/3"]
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
    window_size: int,  # en échantillons (100Hz)
    step_size: int,    # en échantillons  
    fs: float = 100.0  # 100Hz
) -> ValidationReport:
    """
    Validation exhaustive des oscillations dans des fenêtres courtes
    
    Parameters:
    -----------
    data : ndarray (n_capteurs, n_échantillons)
    window_size : int (échantillons, ex: 25 pour 250ms à 100Hz)
    step_size : int (échantillons)
    fs : float (100Hz)
    
    Returns:
    --------
    ValidationReport avec résultats détaillés
    """
    
    n_channels, n_samples = data.shape
    detailed_results = {}
    recommendations = []
    test_scores = []
    
    print(f"🔬 DÉMARRAGE VALIDATION EXHAUSTIVE - Fenêtre: {window_size}éch ({window_size*10}ms)")
    
    # ============================================================================
    # 1. TEST MÉTHODOLOGIQUE DE BASE
    # ============================================================================
    
    print("1. Tests méthodologiques de base...")
    
    # 1.1 Test Bruit Blanc
    noise_data = np.random.randn(*data.shape)
    d_eff_real, times = compute_d_eff_sliding(data, window_size, step_size, fs)
    d_eff_noise, _ = compute_d_eff_sliding(noise_data, window_size, step_size, fs)
    
    if len(d_eff_real) > 0 and len(d_eff_noise) > 0:
        spectrum_real = compute_spectrum(d_eff_real, fs/step_size)
        spectrum_noise = compute_spectrum(d_eff_noise, fs/step_size)
        noise_ratio = np.sum(spectrum_noise[1]) / (np.sum(spectrum_real[1]) + 1e-10)
    else:
        noise_ratio = 1.0  # Cas défavorable
    
    noise_test_passed = noise_ratio < 0.3
    test_scores.append(1.0 if noise_test_passed else 0.0)
    
    detailed_results["test_bruit_blanc"] = {
        "ratio_oscillations_bruit_signal": f"{noise_ratio:.3f}",
        "seuil": "< 0.3",
        "statut": "✅ PASSÉ" if noise_test_passed else "❌ ÉCHEC",
        "interprétation": "Faible génération d'oscillations sur bruit aléatoire" if noise_test_passed 
                         else "Oscillations significatives sur bruit blanc"
    }
    
    # 1.2 Test Signal Constant
    const_data = np.ones_like(data) * np.mean(data, axis=1, keepdims=True)
    d_eff_const, _ = compute_d_eff_sliding(const_data, window_size, step_size, fs)
    
    if len(d_eff_const) > 0:
        const_variability = np.std(d_eff_const) / (np.mean(d_eff_const) + 1e-10)
    else:
        const_variability = 1.0
    
    const_test_passed = const_variability < 0.05
    test_scores.append(1.0 if const_test_passed else 0.0)
    
    detailed_results["test_signal_constant"] = {
        "coefficient_variation": f"{const_variability:.3f}",
        "seuil": "< 0.05", 
        "statut": "✅ PASSÉ" if const_test_passed else "❌ ÉCHEC",
        "interprétation": "Bonne stabilité sur signal constant" if const_test_passed
                         else "Variations artificielles sur signal constant"
    }
    
    # ============================================================================
    # 2. TESTS DE ROBUSTESSE PARAMÉTRIQUE
    # ============================================================================
    
    print("2. Tests de robustesse paramétrique...")
    
    # 2.1 Sensibilité à la taille de fenêtre
    window_sizes = [int(window_size * 0.7), window_size, int(window_size * 1.3)]
    dominant_freqs = []
    amplitude_variations = []
    
    for ws in window_sizes:
        if ws >= 10 and ws <= n_samples:  # Taille valide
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
    
    detailed_results["test_robustesse_fenetre"] = {
        "variabilité_fréquence": f"{freq_variability:.3f}",
        "variabilité_amplitude": f"{amp_variability:.3f}",
        "seuils": "< 0.3 (freq), < 0.4 (amp)",
        "statut": "✅ PASSÉ" if robustness_passed else "⚠️ LIMITE",
        "fréquences_dominantes": [f"{f:.2f}Hz" for f in dominant_freqs],
        "interprétation": "Oscillations stables aux paramètres" if robustness_passed
                         else "Sensibilité aux paramètres de fenêtre"
    }
    
    # ============================================================================
    # 3. TESTS DE VALIDATION PHYSIOLOGIQUE
    # ============================================================================
    
    print("3. Tests de validation physiologique...")
    
    # 3.1 Cohérence spectrale avec données sources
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
    coherence_score = min(1.0, mean_coherence / 0.6)  # Normalisé
    test_scores.append(coherence_score)
    
    detailed_results["test_coherence_spectrale"] = {
        "cohérence_moyenne": f"{mean_coherence:.3f}",
        "seuil": "> 0.4",
        "statut": "✅ PASSÉ" if coherence_passed else "❌ ÉCHEC",
        "interprétation": "Forte corrélation avec données sources" if coherence_passed
                         else "Faible lien avec dynamiques articulatoires"
    }
    
    # 3.2 Plausibilité fréquentielle
    if len(d_eff_real) > 0:
        freqs, psd = compute_spectrum(d_eff_real, fs/step_size)
        if len(psd) > 0:
            dominant_freq = freqs[np.argmax(psd)]
            # Plage physiologique élargie pour la parole
            plausible_range = (0.2, 10.0)  # 0.2-10Hz pour couvrir rythme phrastique à micro-prosodie
            freq_plausible = plausible_range[0] <= dominant_freq <= plausible_range[1]
            
            # Classification précise
            if dominant_freq <= 0.5:
                freq_type = "rythme_phrastique"
            elif dominant_freq <= 2.0:
                freq_type = "rythme_syllabique" 
            else:
                freq_type = "micro_prosodie"
        else:
            dominant_freq = np.nan
            freq_plausible = False
            freq_type = "indéterminé"
    else:
        dominant_freq = np.nan
        freq_plausible = False
        freq_type = "indéterminé"
    
    freq_score = 1.0 if freq_plausible else 0.0
    test_scores.append(freq_score)
    
    detailed_results["test_plausibilite_frequence"] = {
        "fréquence_dominante": f"{dominant_freq:.2f} Hz" if not np.isnan(dominant_freq) else "N/A",
        "plage_physiologique": f"{plausible_range[0]}-{plausible_range[1]} Hz",
        "type_rythme": freq_type,
        "statut": "✅ PASSÉ" if freq_plausible else "❌ ÉCHEC",
        "interprétation": f"Fréquence compatible avec {freq_type}" if freq_plausible
                         else "Fréquence en dehors des plages physiologiques"
    }
    
    # ============================================================================
    # 4. TESTS CONTRE ARTEFACTS CONNUS
    # ============================================================================
    
    print("4. Tests contre artefacts connus...")
    
    # 4.1 Randomisation de phase
    data_shuffled = phase_randomize(data, axis=1)
    d_eff_shuffled, _ = compute_d_eff_sliding(data_shuffled, window_size, step_size, fs)
    
    if len(d_eff_shuffled) > 0:
        spectrum_shuffled = compute_spectrum(d_eff_shuffled, fs/step_size)
        shuffle_ratio = np.sum(spectrum_shuffled[1]) / (np.sum(spectrum_real[1]) + 1e-10)
    else:
        shuffle_ratio = 1.0
    
    shuffle_passed = shuffle_ratio < 0.5
    shuffle_score = max(0, 1 - shuffle_ratio)  # Inverser le ratio
    test_scores.append(shuffle_score)
    
    detailed_results["test_randomisation_phase"] = {
        "ratio_persistance": f"{shuffle_ratio:.3f}",
        "seuil": "< 0.5",
        "statut": "✅ PASSÉ" if shuffle_passed else "❌ ÉCHEC", 
        "interprétation": "Oscillations dépendent de la structure temporelle" if shuffle_passed
                         else "Oscillations persistent après destruction structure temporelle"
    }
    
    # 4.2 Effet Horseshoe
    horseshoe_score = compute_horseshoe_effect(data, window_size, step_size)
    horseshoe_passed = horseshoe_score < 0.3
    horseshoe_score_norm = max(0, 1 - horseshoe_score / 0.5)  # Normalisé [0,1]
    test_scores.append(horseshoe_score_norm)
    
    detailed_results["test_effet_horseshoe"] = {
        "score_horseshoe": f"{horseshoe_score:.3f}",
        "seuil": "< 0.3",
        "statut": "✅ PASSÉ" if horseshoe_passed else "❌ ÉCHEC",
        "interprétation": "Faible courbure artificielle des données" if horseshoe_passed
                         else "Présence d'effet horseshoe (courbure PCA)"
    }
    
    # 4.3 Test IAAFT (Algorithm Theiler)
    iaaft_ratio = perform_iaaft_test(data, window_size, step_size, fs)
    iaaft_passed = iaaft_ratio < 0.6
    iaaft_score = max(0, 1 - iaaft_ratio)
    test_scores.append(iaaft_score)
    
    detailed_results["test_surrogates_iaaft"] = {
        "ratio_iaaft": f"{iaaft_ratio:.3f}",
        "seuil": "< 0.6", 
        "statut": "✅ PASSÉ" if iaaft_passed else "⚠️ LIMITE",
        "interprétation": "Oscillations différentes des surrogates IAAFT" if iaaft_passed
                         else "Similarité avec signaux conservant spectre+distribution"
    }
    
    # ============================================================================
    # 5. TESTS STATISTIQUES
    # ============================================================================
    
    print("5. Tests statistiques...")
    
    # 5.1 Test de stationnarité (ADF simplifié)
    if len(d_eff_real) > 10:
        # Différenciation pour stationnarité
        d_eff_diff = np.diff(d_eff_real)
        stationarity_score = 1 - (np.std(d_eff_diff) / (np.std(d_eff_real) + 1e-10))
    else:
        stationarity_score = 0.5
    
    stationarity_passed = stationarity_score > 0.3
    test_scores.append(stationarity_score)
    
    detailed_results["test_stationnarite"] = {
        "score_stationnarité": f"{stationarity_score:.3f}",
        "seuil": "> 0.3",
        "statut": "✅ PASSÉ" if stationarity_passed else "⚠️ LIMITE",
        "interprétation": "Comportement stationnaire" if stationarity_passed
                         else "Tendance ou rupture potentielle"
    }
    
    # 5.2 Test de significativité spectrale
    if len(d_eff_real) > 0:
        spectral_snr = compute_spectral_snr(d_eff_real, fs/step_size)
    else:
        spectral_snr = 0.0
    
    spectral_passed = spectral_snr > 2.0  # SNR > 2
    spectral_score = min(1.0, spectral_snr / 5.0)  # Normalisé
    test_scores.append(spectral_score)
    
    detailed_results["test_significativite_spectrale"] = {
        "rapport_signal_bruit_spectral": f"{spectral_snr:.2f}",
        "seuil": "> 2.0",
        "statut": "✅ PASSÉ" if spectral_passed else "❌ ÉCHEC",
        "interprétation": "Pic spectral significatif" if spectral_passed
                         else "Pic spectral non significatif vs bruit"
    }
    
    # ============================================================================
    # SYNTHÈSE FINALE - CORRECTION DU COMPTAGE
    # ============================================================================
    
    # Score de confiance global (moyenne pondérée)
    confidence_score = np.mean(test_scores)
    
    # COMPTAGE CORRIGÉ des tests réussis
    test_statuses = [
        noise_test_passed,           # test_bruit_blanc
        const_test_passed,           # test_signal_constant  
        robustness_passed,           # test_robustesse_fenetre
        coherence_passed,            # test_coherence_spectrale
        freq_plausible,              # test_plausibilite_frequence
        shuffle_passed,              # test_randomisation_phase
        horseshoe_passed,            # test_effet_horseshoe
        iaaft_passed,                # test_surrogates_iaaft (⚠️ LIMITE compte comme 0.5)
        stationarity_passed,         # test_stationnarite
        spectral_passed              # test_significativite_spectrale
    ]
    
    # Compter les tests réussis (PASSÉ = 1, LIMITE = 0.5, ÉCHEC = 0)
    tests_reussis = 0
    for i, status in enumerate(test_statuses):
        if i == 7:  # test_surrogates_iaaft (le seul avec statut LIMITE)
            if iaaft_ratio < 0.7:  # Si dans la plage limite
                tests_reussis += 0.5
            else:
                tests_reussis += 0
        else:
            tests_reussis += 1 if status else 0
    
    nombre_tests_reussis = f"{tests_reussis:.1f}/{len(test_statuses)}"
    
    # Détermination du verdict
    if confidence_score >= 0.8:
        overall_verdict = "🎯 HAUTE CONFIANCE - Oscillations validées"
        recommendations.append("Les oscillations démontrent une robustesse exceptionnelle")
    elif confidence_score >= 0.6:
        overall_verdict = "✅ BONNE CONFIANCE - Oscillations probables"
        recommendations.append("Les oscillations présentent de bonnes caractéristiques")
    elif confidence_score >= 0.4:
        overall_verdict = "⚠️  CONFIANCE MODÉRÉE - Oscillations mixtes"
        recommendations.append("Certains artefacts détectés - interprétation prudente")
    else:
        overall_verdict = "❌ FAIBLE CONFIANCE - Artefacts dominants"
        recommendations.append("Reconsidérer la méthode ou les paramètres")
    
    # Recommandations spécifiques basées sur les tests
    if not noise_test_passed:
        recommendations.append("Augmenter la taille de fenêtre pour réduire les artefacts")
    
    if not coherence_passed:
        recommendations.append("Vérifier l'alignement temporel avec les données sources")
    
    if shuffle_ratio > 0.5:
        recommendations.append("Les oscillations pourraient être des artefacts de structure")
    
    # Ajout des scores détaillés AVEC COMPTAGE CORRIGÉ
    detailed_results["scores_detailles"] = {
        "score_global": f"{confidence_score:.3f}",
        "nombre_tests_reussis": nombre_tests_reussis,  # Utiliser la variable corrigée
        "tests_critiques": ["bruit_blanc", "randomisation_phase", "coherence_spectrale"],
        "detail_repartition": f"{sum(1 for s in test_statuses if s)}✅ PASSÉ, {sum(0.5 for i in [7] if iaaft_ratio < 0.7)}⚠️ LIMITE, {sum(1 for s in test_statuses if not s)}❌ ÉCHEC"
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
    window_size: int,  # en échantillons (100Hz)
    step_size: int,    # en échantillons  
    fs: float = 100.0  # 100Hz
) -> ValidationReport:
    """
    Validation exhaustive des oscillations dans des fenêtres courtes
    
    Parameters:
    -----------
    data : ndarray (n_capteurs, n_échantillons)
    window_size : int (échantillons, ex: 25 pour 250ms à 100Hz)
    step_size : int (échantillons)
    fs : float (100Hz)
    
    Returns:
    --------
    ValidationReport avec résultats détaillés
    """
    
    n_channels, n_samples = data.shape
    detailed_results = {}
    recommendations = []
    test_scores = []
    
    print(f"🔬 DÉMARRAGE VALIDATION EXHAUSTIVE - Fenêtre: {window_size}éch ({window_size*10}ms)")
    
    # ============================================================================
    # 1. TEST MÉTHODOLOGIQUE DE BASE
    # ============================================================================
    
    print("1. Tests méthodologiques de base...")
    
    # 1.1 Test Bruit Blanc
    noise_data = np.random.randn(*data.shape)
    d_eff_real, times = compute_d_eff_sliding(data, window_size, step_size, fs)
    d_eff_noise, _ = compute_d_eff_sliding(noise_data, window_size, step_size, fs)
    
    if len(d_eff_real) > 0 and len(d_eff_noise) > 0:
        spectrum_real = compute_spectrum(d_eff_real, fs/step_size)
        spectrum_noise = compute_spectrum(d_eff_noise, fs/step_size)
        noise_ratio = np.sum(spectrum_noise[1]) / (np.sum(spectrum_real[1]) + 1e-10)
    else:
        noise_ratio = 1.0  # Cas défavorable
    
    noise_test_passed = noise_ratio < 0.3
    test_scores.append(1.0 if noise_test_passed else 0.0)
    
    detailed_results["test_bruit_blanc"] = {
        "ratio_oscillations_bruit_signal": f"{noise_ratio:.3f}",
        "seuil": "< 0.3",
        "statut": "✅ PASSÉ" if noise_test_passed else "❌ ÉCHEC",
        "interprétation": "Faible génération d'oscillations sur bruit aléatoire" if noise_test_passed 
                         else "Oscillations significatives sur bruit blanc"
    }
    
    # 1.2 Test Signal Constant
    const_data = np.ones_like(data) * np.mean(data, axis=1, keepdims=True)
    d_eff_const, _ = compute_d_eff_sliding(const_data, window_size, step_size, fs)
    
    if len(d_eff_const) > 0:
        const_variability = np.std(d_eff_const) / (np.mean(d_eff_const) + 1e-10)
    else:
        const_variability = 1.0
    
    const_test_passed = const_variability < 0.05
    test_scores.append(1.0 if const_test_passed else 0.0)
    
    detailed_results["test_signal_constant"] = {
        "coefficient_variation": f"{const_variability:.3f}",
        "seuil": "< 0.05", 
        "statut": "✅ PASSÉ" if const_test_passed else "❌ ÉCHEC",
        "interprétation": "Bonne stabilité sur signal constant" if const_test_passed
                         else "Variations artificielles sur signal constant"
    }
    
    # ============================================================================
    # 2. TESTS DE ROBUSTESSE PARAMÉTRIQUE
    # ============================================================================
    
    print("2. Tests de robustesse paramétrique...")
    
    # 2.1 Sensibilité à la taille de fenêtre
    window_sizes = [int(window_size * 0.7), window_size, int(window_size * 1.3)]
    dominant_freqs = []
    amplitude_variations = []
    
    for ws in window_sizes:
        if ws >= 10 and ws <= n_samples:  # Taille valide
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
    
    detailed_results["test_robustesse_fenetre"] = {
        "variabilité_fréquence": f"{freq_variability:.3f}",
        "variabilité_amplitude": f"{amp_variability:.3f}",
        "seuils": "< 0.3 (freq), < 0.4 (amp)",
        "statut": "✅ PASSÉ" if robustness_passed else "⚠️ LIMITE",
        "fréquences_dominantes": [f"{f:.2f}Hz" for f in dominant_freqs],
        "interprétation": "Oscillations stables aux paramètres" if robustness_passed
                         else "Sensibilité aux paramètres de fenêtre"
    }
    
    # ============================================================================
    # 3. TESTS DE VALIDATION PHYSIOLOGIQUE
    # ============================================================================
    
    print("3. Tests de validation physiologique...")
    
    # 3.1 Cohérence spectrale avec données sources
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
    coherence_score = min(1.0, mean_coherence / 0.6)  # Normalisé
    test_scores.append(coherence_score)
    
    detailed_results["test_coherence_spectrale"] = {
        "cohérence_moyenne": f"{mean_coherence:.3f}",
        "seuil": "> 0.4",
        "statut": "✅ PASSÉ" if coherence_passed else "❌ ÉCHEC",
        "interprétation": "Forte corrélation avec données sources" if coherence_passed
                         else "Faible lien avec dynamiques articulatoires"
    }
    
    # 3.2 Plausibilité fréquentielle
    if len(d_eff_real) > 0:
        freqs, psd = compute_spectrum(d_eff_real, fs/step_size)
        if len(psd) > 0:
            dominant_freq = freqs[np.argmax(psd)]
            # Plage physiologique élargie pour la parole
            plausible_range = (0.2, 10.0)  # 0.2-10Hz pour couvrir rythme phrastique à micro-prosodie
            freq_plausible = plausible_range[0] <= dominant_freq <= plausible_range[1]
            
            # Classification précise
            if dominant_freq <= 0.5:
                freq_type = "rythme_phrastique"
            elif dominant_freq <= 2.0:
                freq_type = "rythme_syllabique" 
            else:
                freq_type = "micro_prosodie"
        else:
            dominant_freq = np.nan
            freq_plausible = False
            freq_type = "indéterminé"
    else:
        dominant_freq = np.nan
        freq_plausible = False
        freq_type = "indéterminé"
    
    freq_score = 1.0 if freq_plausible else 0.0
    test_scores.append(freq_score)
    
    detailed_results["test_plausibilite_frequence"] = {
        "fréquence_dominante": f"{dominant_freq:.2f} Hz" if not np.isnan(dominant_freq) else "N/A",
        "plage_physiologique": f"{plausible_range[0]}-{plausible_range[1]} Hz",
        "type_rythme": freq_type,
        "statut": "✅ PASSÉ" if freq_plausible else "❌ ÉCHEC",
        "interprétation": f"Fréquence compatible avec {freq_type}" if freq_plausible
                         else "Fréquence en dehors des plages physiologiques"
    }
    
    # ============================================================================
    # 4. TESTS CONTRE ARTEFACTS CONNUS
    # ============================================================================
    
    print("4. Tests contre artefacts connus...")
    
    # 4.1 Randomisation de phase
    data_shuffled = phase_randomize(data, axis=1)
    d_eff_shuffled, _ = compute_d_eff_sliding(data_shuffled, window_size, step_size, fs)
    
    if len(d_eff_shuffled) > 0:
        spectrum_shuffled = compute_spectrum(d_eff_shuffled, fs/step_size)
        shuffle_ratio = np.sum(spectrum_shuffled[1]) / (np.sum(spectrum_real[1]) + 1e-10)
    else:
        shuffle_ratio = 1.0
    
    shuffle_passed = shuffle_ratio < 0.5
    shuffle_score = max(0, 1 - shuffle_ratio)  # Inverser le ratio
    test_scores.append(shuffle_score)
    
    detailed_results["test_randomisation_phase"] = {
        "ratio_persistance": f"{shuffle_ratio:.3f}",
        "seuil": "< 0.5",
        "statut": "✅ PASSÉ" if shuffle_passed else "❌ ÉCHEC", 
        "interprétation": "Oscillations dépendent de la structure temporelle" if shuffle_passed
                         else "Oscillations persistent après destruction structure temporelle"
    }
    
    # 4.2 Effet Horseshoe
    horseshoe_score = compute_horseshoe_effect(data, window_size, step_size)
    horseshoe_passed = horseshoe_score < 0.3
    horseshoe_score_norm = max(0, 1 - horseshoe_score / 0.5)  # Normalisé [0,1]
    test_scores.append(horseshoe_score_norm)
    
    detailed_results["test_effet_horseshoe"] = {
        "score_horseshoe": f"{horseshoe_score:.3f}",
        "seuil": "< 0.3",
        "statut": "✅ PASSÉ" if horseshoe_passed else "❌ ÉCHEC",
        "interprétation": "Faible courbure artificielle des données" if horseshoe_passed
                         else "Présence d'effet horseshoe (courbure PCA)"
    }
    
    # 4.3 Test IAAFT (Algorithm Theiler)
    iaaft_ratio = perform_iaaft_test(data, window_size, step_size, fs)
    iaaft_passed = iaaft_ratio < 0.6
    iaaft_score = max(0, 1 - iaaft_ratio)
    test_scores.append(iaaft_score)
    
    detailed_results["test_surrogates_iaaft"] = {
        "ratio_iaaft": f"{iaaft_ratio:.3f}",
        "seuil": "< 0.6", 
        "statut": "✅ PASSÉ" if iaaft_passed else "⚠️ LIMITE",
        "interprétation": "Oscillations différentes des surrogates IAAFT" if iaaft_passed
                         else "Similarité avec signaux conservant spectre+distribution"
    }
    
    # ============================================================================
    # 5. TESTS STATISTIQUES
    # ============================================================================
    
    print("5. Tests statistiques...")
    
    # 5.1 Test de stationnarité (ADF simplifié)
    if len(d_eff_real) > 10:
        # Différenciation pour stationnarité
        d_eff_diff = np.diff(d_eff_real)
        stationarity_score = 1 - (np.std(d_eff_diff) / (np.std(d_eff_real) + 1e-10))
    else:
        stationarity_score = 0.5
    
    stationarity_passed = stationarity_score > 0.3
    test_scores.append(stationarity_score)
    
    detailed_results["test_stationnarite"] = {
        "score_stationnarité": f"{stationarity_score:.3f}",
        "seuil": "> 0.3",
        "statut": "✅ PASSÉ" if stationarity_passed else "⚠️ LIMITE",
        "interprétation": "Comportement stationnaire" if stationarity_passed
                         else "Tendance ou rupture potentielle"
    }
    
    # 5.2 Test de significativité spectrale
    if len(d_eff_real) > 0:
        spectral_snr = compute_spectral_snr(d_eff_real, fs/step_size)
    else:
        spectral_snr = 0.0
    
    spectral_passed = spectral_snr > 2.0  # SNR > 2
    spectral_score = min(1.0, spectral_snr / 5.0)  # Normalisé
    test_scores.append(spectral_score)
    
    detailed_results["test_significativite_spectrale"] = {
        "rapport_signal_bruit_spectral": f"{spectral_snr:.2f}",
        "seuil": "> 2.0",
        "statut": "✅ PASSÉ" if spectral_passed else "❌ ÉCHEC",
        "interprétation": "Pic spectral significatif" if spectral_passed
                         else "Pic spectral non significatif vs bruit"
    }
    
    # ============================================================================
    # SYNTHÈSE FINALE
    # ============================================================================
    
    # Score de confiance global (moyenne pondérée)
    confidence_score = np.mean(test_scores)
    
    # Détermination du verdict
    if confidence_score >= 0.8:
        overall_verdict = "🎯 HAUTE CONFIANCE - Oscillations validées"
        recommendations.append("Les oscillations démontrent une robustesse exceptionnelle")
    elif confidence_score >= 0.6:
        overall_verdict = "✅ BONNE CONFIANCE - Oscillations probables"
        recommendations.append("Les oscillations présentent de bonnes caractéristiques")
    elif confidence_score >= 0.4:
        overall_verdict = "⚠️  CONFIANCE MODÉRÉE - Oscillations mixtes"
        recommendations.append("Certains artefacts détectés - interprétation prudente")
    else:
        overall_verdict = "❌ FAIBLE CONFIANCE - Artefacts dominants"
        recommendations.append("Reconsidérer la méthode ou les paramètres")
    
    # Recommandations spécifiques basées sur les tests
    if not noise_test_passed:
        recommendations.append("Augmenter la taille de fenêtre pour réduire les artefacts")
    
    if not coherence_passed:
        recommendations.append("Vérifier l'alignement temporel avec les données sources")
    
    if shuffle_ratio > 0.5:
        recommendations.append("Les oscillations pourraient être des artefacts de structure")
    
    # Ajout des scores détaillés
    detailed_results["scores_detailles"] = {
        "score_global": f"{confidence_score:.3f}",
        "nombre_tests_reussis": f"{sum(1 for score in test_scores if score > 0.7)}/{len(test_scores)}",
        "tests_critiques": ["bruit_blanc", "randomisation_phase", "coherence_spectrale"]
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
# FONCTIONS AUXILIAIRES
# ============================================================================

def compute_d_eff_sliding(data, window_size, step_size, fs):
    """Calcule d_eff(t) par fenêtres glissantes avec PCA"""
    n_channels, n_samples = data.shape
    
    # Ajustements sécurité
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
            # Centrage des données
            window_centered = window - np.mean(window, axis=1, keepdims=True)
            
            # PCA
            pca = PCA()
            pca.fit(window_centered.T)
            eigvals = pca.explained_variance_ratio_
            
            # Filtrer valeurs propres significatives
            eigvals = eigvals[eigvals > 1e-10]
            
            if len(eigvals) == 0:
                d_effs.append(np.nan)
            else:
                # Entropie de Shannon
                p = eigvals / eigvals.sum()
                H = -np.sum(p * np.log(p + 1e-10))
                d_eff = np.exp(H)
                d_effs.append(d_eff)
                
            times.append((start + end) / 2)
            
        except Exception as e:
            d_effs.append(np.nan)
            times.append((start + end) / 2)
    
    # Nettoyage des NaN
    valid_mask = ~np.isnan(d_effs)
    if np.any(valid_mask):
        d_effs = np.array(d_effs)[valid_mask]
        times = np.array(times)[valid_mask]
    else:
        d_effs = np.array([])
        times = np.array([])
        
    return d_effs, times

def compute_spectrum(signal_data, fs):
    """Calcule le spectre de puissance"""
    if len(signal_data) == 0:
        return np.array([]), np.array([])
    
    try:
        signal_detrended = signal.detrend(signal_data)
        freqs, psd = signal.welch(signal_detrended, fs=fs, 
                                nperseg=min(64, len(signal_data)//2),
                                noverlap=None)
        return freqs, psd
    except:
        # Fallback FFT simple
        n = len(signal_data)
        freqs = np.fft.rfftfreq(n, 1/fs)
        psd = np.abs(np.fft.rfft(signal_detrended))**2 / n
        return freqs, psd

def compute_coherence(sig1, sig2, fs):
    """Calcule la cohérence entre deux signaux"""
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
    """Randomise les phases en préservant le spectre d'amplitude"""
    try:
        data_fft = fft(data, axis=axis)
        random_phases = np.exp(1j * 2 * np.pi * np.random.rand(*data_fft.shape))
        data_fft_randomized = np.abs(data_fft) * random_phases
        data_randomized = np.real(np.fft.ifft(data_fft_randomized, axis=axis))
        return data_randomized
    except:
        return data.copy()

def compute_horseshoe_effect(data, window_size, step_size):
    """Calcule un score d'effet horseshoe basé sur la courbure des composantes"""
    n_channels, n_samples = data.shape
    horseshoe_scores = []
    
    n_windows = max(1, (n_samples - window_size) // step_size + 1)
    
    for i in range(min(10, n_windows)):  # Échantillonner quelques fenêtres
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
            
            # Évaluer la courbure sur les deux premières composantes
            if components.shape[0] >= 2:
                pc1, pc2 = components[0], components[1]
                # Score simplifié de courbure
                curvature = np.abs(np.corrcoef(pc1, pc2)[0, 1])
                horseshoe_scores.append(curvature)
                
        except:
            continue
    
    return np.mean(horseshoe_scores) if horseshoe_scores else 0.5

def perform_iaaft_test(data, window_size, step_size, fs, n_surrogates=5):
    """Test avec surrogates IAAFT (algorithm Theiler simplifié)"""
    d_eff_real, _ = compute_d_eff_sliding(data, window_size, step_size, fs)
    
    if len(d_eff_real) == 0:
        return 1.0
    
    surrogate_ratios = []
    
    for _ in range(n_surrogates):
        # Surrogate simple (randomisation phase canal par canal)
        data_surrogate = phase_randomize(data, axis=1)
        d_eff_surrogate, _ = compute_d_eff_sliding(data_surrogate, window_size, step_size, fs)
        
        if len(d_eff_surrogate) > 0:
            spectrum_surrogate = compute_spectrum(d_eff_surrogate, fs/step_size)
            spectrum_real = compute_spectrum(d_eff_real, fs/step_size)
            ratio = np.sum(spectrum_surrogate[1]) / (np.sum(spectrum_real[1]) + 1e-10)
            surrogate_ratios.append(ratio)
    
    return np.mean(surrogate_ratios) if surrogate_ratios else 1.0

def compute_spectral_snr(signal_data, fs):
    """Calcule le rapport signal/bruit spectral"""
    if len(signal_data) == 0:
        return 0.0
    
    freqs, psd = compute_spectrum(signal_data, fs)
    
    if len(psd) == 0:
        return 0.0
    
    # Pic principal vs bruit de fond
    peak_height = np.max(psd)
    background_noise = np.median(psd)
    
    return peak_height / (background_noise + 1e-10)

# ============================================================================
# EXEMPLE D'UTILISATION
# ============================================================================

if __name__ == "__main__":
    import sys
    import argparse
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from common.usc import usc_dir

    _p = argparse.ArgumentParser(description="Détection des oscillations parasites (hoarse shoes) dans les trajectoires EMA.")
    _p.add_argument("--usc-timit-root", default=None)
    _p.add_argument("--speaker", default="F1")
    _p.add_argument("--mat", default=None,
                    help="Chemin d'un .mat USC-TIMIT (défaut : usctimit_ema_<spk>_011_015.mat dans la base)")
    _a, _ = _p.parse_known_args()

    # Configuration 100Hz
    fs = 100.0
    WSIZE = 15

   # Configuration pour éviter les warnings
    warnings.filterwarnings('ignore', category=RuntimeWarning)
    warnings.filterwarnings('ignore', category=UserWarning)

    print("="*70)
    print("TEST 1 : DONNÉES EMA")
    print("="*70)

    # FILE_PATH = outputs_dir / "video/F1ctw/ESTIM/usctimit_ema_f1_011_015.npy"
    FILE_PATH = (Path(_a.mat) if _a.mat
                 else usc_dir("mat", speaker=_a.speaker, cli_root=_a.usc_timit_root)
                 / f"usctimit_ema_{_a.speaker.lower()}_011_015.mat")
    
    try:
        print("📁 Lecture des données...")
        data = read_ema_npy_or_mat(FILE_PATH)
        print(f"📊 Shape données = {data.shape}")
        
        print("🔍 Analyse des oscillations...")
        # Paramètres ajustés automatiquement si nécessaire    
		# Pour vos données à 100Hz, fenêtre de 250ms, pas de 20ms
        report = comprehensive_oscillation_validation(
			data.T,  # shape: (n_capteurs, n_échantillons)
			window_size=WSIZE,    # 250ms à 100Hz 
			step_size=1,       # 20ms à 100Hz
			fs=100.0)
        print(report)
         
    except Exception as e:
        print(f"💥 Erreur lors de l'exécution: {e}")
        import traceback
        traceback.print_exc()
     
    # Génération de données de test (12 capteurs, 20 secondes à 100Hz)
    np.random.seed(42)
    n_channels = 12
    duration = 20  # secondes
    n_samples = int(duration * fs)
    
    # Cas 1: Données avec vraie oscillation syllabique (1.5Hz)
    t = np.linspace(0, duration, n_samples)
    true_oscillation = 0.4 * np.sin(2 * np.pi * 1.5 * t)  # 1.5Hz syllabique
    
    data_real = np.random.randn(n_channels, n_samples) * 0.3
    for i in range(n_channels):
        data_real[i, :] += true_oscillation + 0.2 * np.sin(2*np.pi*0.3*t + i*0.5)
    
    print("TEST AVEC DONNÉES RÉELLES SIMULÉES")
    print("="*50)
    
    # Validation avec fenêtre de 250ms (25 échantillons à 100Hz)
    report = comprehensive_oscillation_validation(
        data=data_real,
        window_size=WSIZE,  # 250ms à 100Hz
        step_size=1,     # 20ms
        fs=fs
    )
    
    print(report)
    
    # Test complémentaire avec bruit pur
    print("\n" + "="*50)
    print("TEST AVEC BRUIT BLANC PUR")
    print("="*50)
    
    data_noise = np.random.randn(n_channels, n_samples)
    report_noise = comprehensive_oscillation_validation(
        data=data_noise,
        window_size=WSIZE,
        step_size=1, 
        fs=fs
    )
    
    print(report_noise)