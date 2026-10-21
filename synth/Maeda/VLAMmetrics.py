"""
Comparaison de structure formantique entre signal original et resynthétisé
Auteur: Assistant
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
    """Résultats de comparaison formantique"""
    rmse_f1: float  # RMSE sur F1 (Hz)
    rmse_f2: float  # RMSE sur F2 (Hz)
    rmse_f3: float  # RMSE sur F3 (Hz)
    rmse_global: float  # RMSE global sur tous formants (Hz)
    correlation_f1: float  # Corrélation trajectoire F1 (Pearson)
    correlation_f2: float  # Corrélation trajectoire F2 (Pearson)
    correlation_f3: float  # Corrélation trajectoire F3 (Pearson)
    mae_f1: float  # Mean Absolute Error F1 (Hz)
    mae_f2: float  # Mean Absolute Error F2 (Hz)
    mae_f3: float  # Mean Absolute Error F3 (Hz)
    spectral_distortion: float  # Distorsion spectrale moyenne (dB)
    valid_frames: int  # Nombre de trames voisées valides
    # Nouvelles métriques de corrélation de forme
    correlation_shape_f1: float  # Corrélation de forme F1 (invariante au décalage)
    correlation_shape_f2: float  # Corrélation de forme F2
    correlation_shape_f3: float  # Corrélation de forme F3
    f1_mean_shift: float  # Décalage moyen F1 (Hz)
    f2_mean_shift: float  # Décalage moyen F2 (Hz)
    f3_mean_shift: float  # Décalage moyen F3 (Hz)
    f1_scale_factor: float  # Facteur d'échelle F1
    f2_scale_factor: float  # Facteur d'échelle F2
    f3_scale_factor: float  # Facteur d'échelle F3
    spectrogram_correlation: float  # Corrélation globale des spectrogrammes à large bande
    time_correlations: List[float] = field(default_factory=list)  # Trace temporelle des corrélations
    time_axis: List[float] = field(default_factory=list)  # Axe temporel en secondes

    def __str__(self):
        return f"""
=== Métriques de comparaison formantique ===
Trames voisées analysées : {self.valid_frames}

RMSE (Hz) - Distances absolues:
F1: {self.rmse_f1:.2f} Hz
F2: {self.rmse_f2:.2f} Hz
F3: {self.rmse_f3:.2f} Hz
Global: {self.rmse_global:.2f} Hz

MAE (Hz) - Erreurs absolues:
F1: {self.mae_f1:.2f} Hz
F2: {self.mae_f2:.2f} Hz
F3: {self.mae_f3:.2f} Hz

Corrélation Pearson - Trajectoires brutes:
F1: {self.correlation_f1:.3f}
F2: {self.correlation_f2:.3f}
F3: {self.correlation_f3:.3f}

Corrélation de forme - Trajectoires normalisées (invariante décalage):
F1: {self.correlation_shape_f1:.3f}
F2: {self.correlation_shape_f2:.3f}
F3: {self.correlation_shape_f3:.3f}

Décalages systématiques (biais modèle Maeda):
F1: {self.f1_mean_shift:+.2f} Hz (facteur échelle: {self.f1_scale_factor:.3f})
F2: {self.f2_mean_shift:+.2f} Hz (facteur échelle: {self.f2_scale_factor:.3f})
F3: {self.f3_mean_shift:+.2f} Hz (facteur échelle: {self.f3_scale_factor:.3f})

Distorsion spectrale: {self.spectral_distortion:.2f} dB
Corrélation spectrogramme large bande: {self.spectrogram_correlation:.3f}

Interprétation corrélation de forme:
> 0.90 : Excellente reproduction des trajectoires
> 0.80 : Bonne reproduction malgré décalages fréquentiels
> 0.70 : Reproduction acceptable
> < 0.70 : Problèmes de contrôle articulatoire
"""

    def plot_time_correlations(self, save_path: Optional[str] = None):
        """
        Trace la corrélation temporelle entre spectrogrammes
        
        Args:
            save_path: Chemin pour sauvegarder le graphique (None = affichage seulement)
        """
        if not self.time_correlations or not self.time_axis:
            print("Pas de données temporelles à tracer")
            return
        
        # Import matplotlib uniquement si nécessaire
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            print("Matplotlib n'est pas installé. Impossible de tracer le graphique.")
            print("Installez-le avec: pip install matplotlib")
            return
        
        fig, ax = plt.subplots(figsize=(12, 6))
        
        # Tracer la corrélation temporelle
        ax.plot(self.time_axis, self.time_correlations, 
                linewidth=2, color='darkblue', label='Corrélation spectrale instantanée')
        
        # Ligne horizontale à la valeur moyenne
        mean_corr = np.mean(self.time_correlations)
        ax.axhline(y=mean_corr, color='red', linestyle='--', 
                  label=f'Moyenne: {mean_corr:.3f}', alpha=0.7)
        
        # Remplissage sous la courbe
        ax.fill_between(self.time_axis, 0, self.time_correlations, 
                       alpha=0.3, color='lightblue')
        
        ax.set_xlabel('Temps (s)', fontsize=12)
        ax.set_ylabel('Corrélation spectrale', fontsize=12)
        ax.set_title('Évolution temporelle de la corrélation spectrale', fontsize=14)
        ax.set_ylim(0, 1)
        ax.grid(True, alpha=0.3)
        ax.legend(loc='best')
        
        # Ajouter des statistiques dans le coin
        stats_text = f"Moyenne: {mean_corr:.3f}\nMax: {np.max(self.time_correlations):.3f}\nMin: {np.min(self.time_correlations):.3f}"
        ax.text(0.02, 0.02, stats_text, transform=ax.transAxes, fontsize=10,
                verticalalignment='bottom', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150)
            print(f"Graphique sauvegardé: {save_path}")
        else:
            plt.show()
        
        plt.close()


def extract_formants_lpc(signal: np.ndarray, sr: int, frame_length: int = 512,
                         hop_length: int = 128, lpc_order: int = 12,
                         n_formants: int = 3) -> Tuple[np.ndarray, np.ndarray]:
    """
    Extraction de formants par analyse LPC

    Args:
        signal: Signal audio
        sr: Fréquence d'échantillonnage
        frame_length: Longueur de trame (échantillons)
        hop_length: Pas entre trames
        lpc_order: Ordre de l'analyse LPC
        n_formants: Nombre de formants à extraire

    Returns:
        formants: Array (n_frames, n_formants) en Hz
        voicing: Array (n_frames,) booléen indiquant trames voisées
    """
    # Pré-accentuation
    signal_preemph = np.append(signal[0], signal[1:] - 0.97 * signal[:-1])

    # Fenêtrage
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

        # Détection de voisement (énergie + ZCR)
        energy = np.sum(frame**2)
        zcr = np.sum(np.abs(np.diff(np.sign(frame)))) / (2 * frame_length)

        # Seuils adaptatifs
        is_voiced = energy > 0.01 * np.max(signal_preemph**2) and zcr < 0.3
        voicing[i] = is_voiced

        if not is_voiced:
            formants[i, :] = np.nan
            continue

        # Analyse LPC
        try:
            # Calcul coefficients LPC
            lpc_coeffs = librosa.lpc(frame, order=lpc_order)

            # Calcul des racines
            roots = np.roots(lpc_coeffs)

            # Sélection des racines sur le cercle unité (formants)
            roots = roots[np.abs(roots) > 0.9]  # Proche du cercle unité
            roots = roots[np.imag(roots) >= 0]  # Moitié supérieure

            # Conversion en fréquences
            angles = np.angle(roots)
            freqs = angles * (sr / (2 * np.pi))
            freqs = np.sort(freqs)

            # Filtrage : garder uniquement formants dans plage raisonnable
            freqs = freqs[(freqs > 200) & (freqs < sr/2 - 200)]

            # Remplir les n premiers formants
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
    Lissage des trajectoires formantiques par médiane

    Args:
        formants: Array (n_frames, n_formants)
        voicing: Array (n_frames,) masque de voisement
        window_length: Taille de la fenêtre de lissage (impair)

    Returns:
        formants_smooth: Formants lissés
    """
    formants_smooth = formants.copy()

    if window_length % 2 == 0:
        window_length += 1

    for i in range(formants.shape[1]):
        # Extraire la trajectoire du formant
        traj = formants[:, i].copy()

        # Interpoler les NaN dans les régions voisées
        valid = ~np.isnan(traj) & voicing
        if np.sum(valid) > 2:
            indices = np.where(valid)[0]
            values = traj[valid]

            # Interpolation linéaire
            f_interp = interp1d(indices, values, kind='linear',
                                bounds_error=False, fill_value='extrapolate')

            # Appliquer aux régions voisées
            voiced_indices = np.where(voicing)[0]
            traj[voiced_indices] = f_interp(voiced_indices)

        # Filtrage médian
        traj_smooth = sig.medfilt(traj, kernel_size=window_length)

        # Restaurer les NaN originaux dans régions non-voisées
        traj_smooth[~voicing] = np.nan

        formants_smooth[:, i] = traj_smooth

    return formants_smooth


def compute_shape_correlation(traj_orig: np.ndarray, traj_synth: np.ndarray) -> Tuple[float, float, float]:
    """
    Calcule la corrélation de forme entre deux trajectoires formantiques
    (invariante aux décalages de fréquence et d'échelle)

    Cette métrique évalue si le modèle de Maeda reproduit les VARIATIONS
    relatives des formants, même si les valeurs absolues sont décalées
    (ce qui est attendu avec un conduit vocal de géométrie différente).

    Args:
        traj_orig: Trajectoire formantique originale (n_frames,)
        traj_synth: Trajectoire formantique synthétisée (n_frames,)

    Returns:
        correlation_shape: Corrélation de la forme normalisée (0-1)
        mean_shift: Décalage moyen en Hz (synth - orig)
        scale_factor: Facteur d'échelle (std_synth / std_orig)

    Méthode:
        1. Normalisation Z-score (centrage + réduction)
        2. Corrélation de Pearson sur trajectoires normalisées
        3. Calcul des paramètres de transformation affine
    """
    if len(traj_orig) < 2 or len(traj_synth) < 2:
        return np.nan, np.nan, np.nan

    # Calcul des statistiques
    mean_orig = np.mean(traj_orig)
    mean_synth = np.mean(traj_synth)
    std_orig = np.std(traj_orig)
    std_synth = np.std(traj_synth)

    # Décalage moyen (biais)
    mean_shift = mean_synth - mean_orig

    # Facteur d'échelle (rapport des variabilités)
    scale_factor = std_synth / std_orig if std_orig > 0 else np.nan

    # Normalisation Z-score pour invariance au décalage et à l'échelle
    if std_orig > 1e-6 and std_synth > 1e-6:
        traj_orig_norm = (traj_orig - mean_orig) / std_orig
        traj_synth_norm = (traj_synth - mean_synth) / std_synth

        # Corrélation de Pearson sur trajectoires normalisées
        correlation_shape = np.corrcoef(traj_orig_norm, traj_synth_norm)[0, 1]
    else:
        correlation_shape = np.nan

    return correlation_shape, mean_shift, scale_factor


def analyze_correlation_peaks(time_correlations: List[float], time_axis: List[float], 
                              threshold: float = 0.85) -> List[Tuple[float, float]]:
    """
    Analyse des pointes de corrélation élevée
    
    Args:
        time_correlations: Liste des corrélations par trame
        time_axis: Axe temporel en secondes
        threshold: Seuil pour considérer une pointe de corrélation (0.85 par défaut)
    
    Returns:
        Liste des (temps, corrélation) où la corrélation dépasse le seuil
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
    Calcule une corrélation robuste avec alignement temporel dynamique (DTW)
    Utile si les trajectoires ont de légers désalignements temporels

    Args:
        traj_orig: Trajectoire originale
        traj_synth: Trajectoire synthétisée
        window_size: Taille maximale de déformation temporelle (None = pas de limite)

    Returns:
        dtw_correlation: Corrélation après alignement optimal
    """
    from scipy.spatial.distance import euclidean

    if len(traj_orig) < 2 or len(traj_synth) < 2:
        return np.nan

    # Normalisation
    traj_orig_norm = (traj_orig - np.mean(traj_orig)) / (np.std(traj_orig) + 1e-8)
    traj_synth_norm = (traj_synth - np.mean(traj_synth)) / (np.std(traj_synth) + 1e-8)

    n, m = len(traj_orig_norm), len(traj_synth_norm)

    # Matrice de coût DTW
    dtw_matrix = np.full((n + 1, m + 1), np.inf)
    dtw_matrix[0, 0] = 0

    # Contrainte de fenêtre (si spécifiée)
    if window_size is None:
        window_size = max(n, m)

    for i in range(1, n + 1):
        for j in range(max(1, i - window_size), min(m + 1, i + window_size)):
            cost = abs(traj_orig_norm[i-1] - traj_synth_norm[j-1])
            dtw_matrix[i, j] = cost + min(dtw_matrix[i-1, j],    # insertion
                                          dtw_matrix[i, j-1],      # deletion
                                          dtw_matrix[i-1, j-1])    # match

    # Distance DTW normalisée
    dtw_distance = dtw_matrix[n, m] / (n + m)

    # Conversion en corrélation (1 = parfait, 0 = très différent)
    dtw_correlation = np.exp(-dtw_distance)

    return dtw_correlation


def analyze_formant_shift(traj_orig: np.ndarray, traj_synth: np.ndarray) -> Dict:
    """
    Analyse détaillée du décalage fréquentiel entre trajectoires

    Returns:
        dict avec: mean_shift, median_shift, std_shift, percentile_95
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
    Calcul de la distorsion spectrale moyenne entre deux signaux

    Args:
        signal1, signal2: Signaux audio
        sr: Fréquence d'échantillonnage
        frame_length, hop_length: Paramètres de fenêtrage
        n_mfcc: Nombre de coefficients MFCC

    Returns:
        distortion: Distorsion spectrale en dB
    """
    # Extraction MFCC
    mfcc1 = librosa.feature.mfcc(y=signal1, sr=sr, n_mfcc=n_mfcc,
                                 n_fft=frame_length, hop_length=hop_length)
    mfcc2 = librosa.feature.mfcc(y=signal2, sr=sr, n_mfcc=n_mfcc,
                                 n_fft=frame_length, hop_length=hop_length)

    # Aligner les longueurs
    min_len = min(mfcc1.shape[1], mfcc2.shape[1])
    mfcc1 = mfcc1[:, :min_len]
    mfcc2 = mfcc2[:, :min_len]

    # Distorsion euclidienne moyenne
    distortion = np.sqrt(np.mean((mfcc1 - mfcc2)**2))

    return distortion


def compute_spectrogram_correlation(signal1: np.ndarray, signal2: np.ndarray,
                                    sr: int, bandwidth_hz: float = 300.0,
                                    hop_length: int = 256) -> Tuple[float, List[float], List[float]]:
    """
    Calcule la corrélation entre deux images spectrographiques à large bande
    et retourne également la trace temporelle des corrélations

    Args:
        signal1, signal2: Signaux audio
        sr: Fréquence d'échantillonnage
        bandwidth_hz: Bande passante désirée en Hz (défaut 300 Hz)
        hop_length: Pas entre trames pour le spectrogramme

    Returns:
        correlation_globale: Corrélation de Pearson entre les deux spectrogrammes
        time_correlations: Liste des corrélations par trame temporelle
        time_axis: Axe temporel en secondes
    """
    # Calculer la taille de la FFT pour obtenir la bande passante désirée
    n_fft = int(sr / bandwidth_hz)
    n_fft = int(2 ** np.ceil(np.log2(n_fft)))  # Puissance de 2
    
    # Calcul des spectrogrammes (magnitude en dB)
    spectrogram1 = np.abs(librosa.stft(signal1, n_fft=n_fft, hop_length=hop_length))
    spectrogram2 = np.abs(librosa.stft(signal2, n_fft=n_fft, hop_length=hop_length))
    
    # Convertir en dB pour une meilleure correspondance perceptuelle
    spectrogram1_db = librosa.amplitude_to_db(spectrogram1, ref=np.max)
    spectrogram2_db = librosa.amplitude_to_db(spectrogram2, ref=np.max)
    
    # Aligner les dimensions
    min_freq = min(spectrogram1_db.shape[0], spectrogram2_db.shape[0])
    min_time = min(spectrogram1_db.shape[1], spectrogram2_db.shape[1])
    
    spectrogram1_db = spectrogram1_db[:min_freq, :min_time]
    spectrogram2_db = spectrogram2_db[:min_freq, :min_time]
    
    # 1. Corrélation globale (toutes les trames)
    flat1 = spectrogram1_db.flatten()
    flat2 = spectrogram2_db.flatten()
    
    if len(flat1) > 1 and np.std(flat1) > 0 and np.std(flat2) > 0:
        global_correlation = np.corrcoef(flat1, flat2)[0, 1]
    else:
        global_correlation = np.nan
    
    # 2. Corrélation temporelle (par trame)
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
    
    # 3. Axe temporel
    time_axis = librosa.frames_to_time(range(n_frames), sr=sr, hop_length=hop_length)
    
    # Interpolation pour remplacer les NaN
    valid_indices = ~np.isnan(time_correlations)
    if np.sum(valid_indices) > 1:
        valid_times = np.array(time_axis)[valid_indices]
        valid_corrs = np.array(time_correlations)[valid_indices]
        
        if len(valid_times) > 1:
            interp_func = interp1d(valid_times, valid_corrs, kind='linear', 
                                  bounds_error=False, fill_value=np.nan)
            time_correlations = interp_func(time_axis).tolist()
    
    # Remplacer les NaN restants par 0
    time_correlations = [0 if np.isnan(c) else c for c in time_correlations]
    
    return global_correlation, time_correlations, time_axis.tolist()


def compute_average_spectra_segments(signal: np.ndarray, sr: int, 
                                     segments: List[List[Tuple[float, float]]],
                                     bandwidth_hz: float = 300.0,
                                     hop_length: int = 128) -> Tuple[np.ndarray, np.ndarray]:
    """
    Calcule le spectre moyen des segments d'un signal
    
    Args:
        signal: Signal audio
        sr: Fréquence d'échantillonnage
        segments: Liste de segments (chacun est une liste de (temps, corrélation))
        bandwidth_hz: Bande passante pour le calcul du spectre
        hop_length: Pas entre trames
    
    Returns:
        freq_axis: Axe des fréquences
        average_spectrum: Spectre moyen en dB
    """
    if not segments:
        # Si aucun segment, retourner des tableaux vides
        return np.array([]), np.array([])
    
    # Calculer la taille de la FFT
    n_fft = int(sr / bandwidth_hz)
    n_fft = int(2 ** np.ceil(np.log2(n_fft)))  # Puissance de 2
    
    all_spectra = []
    
    for segment in segments:
        # Extraire le temps de début et de fin
        start_time = segment[0][0]
        end_time = segment[-1][0]
        
        # S'assurer que la durée est positive
        if end_time <= start_time:
            continue
            
        # Convertir en indices
        start_sample = int(start_time * sr)
        end_sample = int(end_time * sr)
        
        # Vérifier les limites
        start_sample = max(0, min(start_sample, len(signal)-1))
        end_sample = max(1, min(end_sample, len(signal)))
        
        # S'assurer que end_sample > start_sample
        if end_sample <= start_sample:
            end_sample = min(start_sample + n_fft, len(signal))
            if end_sample <= start_sample:
                continue
        
        # Extraire le segment
        segment_signal = signal[start_sample:end_sample]
        
        # S'assurer que le segment est assez long
        if len(segment_signal) < n_fft:
            # Padding si nécessaire
            segment_signal = np.pad(segment_signal, (0, max(0, n_fft - len(segment_signal))), mode='constant')
        
        # Calculer le spectrogramme
        try:
            stft = librosa.stft(segment_signal, n_fft=n_fft, hop_length=hop_length)
            spectrogram = np.abs(stft)
            
            # Calculer le spectre moyen du segment (moyenne sur le temps)
            segment_spectrum = np.mean(spectrogram, axis=1)
            
            # Convertir en dB
            segment_spectrum_db = librosa.amplitude_to_db(segment_spectrum, ref=np.max)
            all_spectra.append(segment_spectrum_db)
        except Exception as e:
            print(f"  Attention: erreur dans le segment {start_time:.2f}s-{end_time:.2f}s: {e}")
            continue
    
    if not all_spectra:
        return np.array([]), np.array([])
    
    # Moyenne de tous les spectres
    average_spectrum = np.mean(all_spectra, axis=0)
    
    # Axe des fréquences
    freq_axis = np.linspace(0, sr/2, len(average_spectrum))
    
    return freq_axis, average_spectrum


def plot_comparative_spectra(y_orig: np.ndarray, y_synth: np.ndarray, sr: int,
                             segments: List[List[Tuple[float, float]]],
                             bandwidth_hz: float = 300.0,
                             hop_length: int = 128,
                             save_path: Optional[str] = None,
                             threshold: float = 0.85):
    """
    Trace une comparaison des spectres moyens des segments à haute corrélation
    
    Args:
        y_orig, y_synth: Signaux audio
        sr: Fréquence d'échantillonnage
        segments: Liste des segments de haute corrélation
        bandwidth_hz: Bande passante pour le calcul
        hop_length: Pas entre trames
        save_path: Chemin pour sauvegarder la figure
        threshold: Seuil de corrélation utilisé
    """
    if not segments:
        print("Aucun segment à afficher, utilisation du signal complet comme fallback...")
        # Créer un segment unique qui couvre tout le signal
        total_duration = len(y_orig) / sr
        segments = [[(0.0, 1.0), (total_duration, 1.0)]]
        print(f"Analyse du signal complet ({total_duration:.2f}s)")
    
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("Matplotlib n'est pas installé. Impossible de tracer.")
        return
    
    # Calculer les spectres moyens
    freq_orig, spec_orig = compute_average_spectra_segments(
        y_orig, sr, segments, bandwidth_hz, hop_length)
    
    freq_synth, spec_synth = compute_average_spectra_segments(
        y_synth, sr, segments, bandwidth_hz, hop_length)
    
    if len(freq_orig) == 0 or len(freq_synth) == 0:
        print("Impossible de calculer les spectres moyens")
        return
    
    # Créer la figure
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(14, 10), height_ratios=[1, 1, 0.5])
    
    # 1. Spectre original
    ax1.plot(freq_orig, spec_orig, label='Original', color='blue', linewidth=2, alpha=0.8)
    ax1.set_xlabel('Fréquence (Hz)')
    ax1.set_ylabel('Amplitude (dB)')
    ax1.set_title(f'Spectre moyen original (segments > {threshold})')
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    ax1.set_xlim(0, min(8000, sr/2))
    
    # 2. Spectre synthèse
    ax2.plot(freq_synth, spec_synth, label='Synthèse', color='red', linewidth=2, alpha=0.8)
    ax2.set_xlabel('Fréquence (Hz)')
    ax2.set_ylabel('Amplitude (dB)')
    ax2.set_title(f'Spectre moyen synthèse (segments > {threshold})')
    ax2.grid(True, alpha=0.3)
    ax2.legend()
    ax2.set_xlim(0, min(8000, sr/2))
    
    # 3. Différence
    diff = spec_synth - spec_orig
    ax3.plot(freq_orig, diff, label='Différence (synthèse - original)', 
             color='purple', linewidth=2, alpha=0.8)
    ax3.axhline(y=0, color='black', linestyle='--', alpha=0.5)
    ax3.fill_between(freq_orig, 0, diff, where=(diff >= 0), 
                     color='green', alpha=0.3, label='Synthèse > Original')
    ax3.fill_between(freq_orig, 0, diff, where=(diff < 0), 
                     color='red', alpha=0.3, label='Synthèse < Original')
    ax3.set_xlabel('Fréquence (Hz)')
    ax3.set_ylabel('Différence (dB)')
    ax3.set_title('Différence entre spectres moyens')
    ax3.grid(True, alpha=0.3)
    ax3.legend()
    ax3.set_xlim(0, min(8000, sr/2))
    
    # Statistiques de la différence
    mean_diff = np.mean(diff)
    max_diff = np.max(diff)
    min_diff = np.min(diff)
    std_diff = np.std(diff)
    
    # Afficher les statistiques
    stats_text = (f"Différence moyenne: {mean_diff:.2f} dB\n"
                  f"Max: {max_diff:.2f} dB, Min: {min_diff:.2f} dB\n"
                  f"Écart-type: {std_diff:.2f} dB\n"
                  f"Nombre de segments: {len(segments)}")
    
    fig.text(0.02, 0.02, stats_text, transform=fig.transFigure, fontsize=10,
             verticalalignment='bottom', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Figure comparative sauvegardée: {save_path}")
    else:
        plt.show()
    
    plt.close()
    
    # Afficher les informations principales
    print(f"\n=== COMPARAISON SPECTRALE (segments > {threshold}) ===")
    print(f"Nombre de segments analysés: {len(segments)}")
    
    # Calculer l'erreur spectrale RMS
    spectral_error_rms = np.sqrt(np.mean(diff**2))
    spectral_error_mae = np.mean(np.abs(diff))
    
    print(f"Erreur spectrale RMS: {spectral_error_rms:.2f} dB")
    print(f"Erreur spectrale MAE: {spectral_error_mae:.2f} dB")
    
    # Analyser les différences par bandes fréquentielles
    bands = [
        (0, 500, 'Graves (0-500 Hz)'),
        (500, 2000, 'Medium (500-2000 Hz)'),
        (2000, 5000, 'Aigus (2-5 kHz)'),
        (5000, sr/2, 'Très aigus (>5 kHz)')
    ]
    
    print("\nAnalyse par bandes fréquentielles:")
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
    Rééchantillonne un signal pour matcher exactement la fréquence et la durée cible

    Args:
        signal_to_resample: Signal à rééchantillonner
        sr_source: Fréquence d'échantillonnage source
        target_length: Nombre d'échantillons cible (durée exacte)
        sr_target: Fréquence d'échantillonnage cible
        method: Méthode de rééchantillonnage
                - 'kaiser_best': haute qualité (défaut)
                - 'kaiser_fast': rapide
                - 'scipy': utilise scipy.signal.resample
                - 'linear': interpolation linéaire simple

    Returns:
        signal_resampled: Signal rééchantillonné avec longueur exacte
    """
    # Cas 1: Même fréquence d'échantillonnage
    if sr_source == sr_target:
        # Ajuster uniquement la longueur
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

    # Cas 2: Fréquences différentes - rééchantillonnage nécessaire

    if method == 'scipy':
        # Méthode 1: scipy.signal.resample (basé sur FFT, très précis)
        # Rééchantillonne directement à la longueur cible
        signal_resampled = sig.resample(signal_to_resample, target_length)

    elif method == 'linear':
        # Méthode 2: Interpolation linéaire simple (rapide mais qualité moindre)
        old_indices = np.linspace(0, len(signal_to_resample) - 1,
                                 len(signal_to_resample))
        new_indices = np.linspace(0, len(signal_to_resample) - 1,
                                 target_length)
        signal_resampled = np.interp(new_indices, old_indices, signal_to_resample)

    else:
        # Méthode 3: librosa.resample (kaiser window, haute qualité)
        # Étape 1: Rééchantillonnage à la fréquence cible
        signal_resampled = librosa.resample(signal_to_resample,
                                           orig_sr=sr_source,
                                           target_sr=sr_target,
                                           res_type=method)

        # Étape 2: Ajustement fin de la longueur
        current_length = len(signal_resampled)

        if current_length == target_length:
            pass  # Parfait!
        elif current_length < target_length:
            # Légèrement trop court: padding
            signal_resampled = np.pad(signal_resampled,
                                     (0, target_length - current_length),
                                     mode='edge')  # répéter dernière valeur
        else:
            # Légèrement trop long: ajustement par interpolation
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
    Compare la structure formantique de deux signaux audio
    
    Args:
        wav_original: Chemin vers fichier WAV original
        wav_synthesis: Chemin vers fichier WAV synthétisé
        sr: Fréquence d'échantillonnage (None = auto, utilise celle du fichier original)
        frame_length: Longueur de trame pour analyse (échantillons)
        hop_length: Pas entre trames (échantillons)
        lpc_order: Ordre de l'analyse LPC (typiquement sr/1000 + 2)
        smooth_window: Taille fenêtre de lissage des formants
        distance_metric: 'rmse', 'mae', 'correlation' (détermine métrique principale)
        n_formants: Nombre de formants à comparer (1-4)
        auto_resample: Si True, rééchantillonne automatiquement le signal de synthèse
                       pour matcher le signal original (fréquence ET durée exactes)
        resample_method: Méthode de rééchantillonnage ('kaiser_best', 'kaiser_fast',
                        'scipy', 'linear')
        spectrogram_bandwidth: Bande passante pour le calcul de corrélation spectrogramme (Hz)
        plot_spectrogram_correlation: Si True, génère un graphique de la corrélation temporelle
        analyze_peaks_threshold: Seuil pour analyser les pointes de haute corrélation (0.85 par défaut)
        show_comparative_spectra: Si True, génère une comparaison des spectres moyens des segments à haute corrélation
    
    Returns:
        FormantMetrics: Objet contenant toutes les métriques
    """
    # Chargement des signaux (sans rééchantillonnage automatique de librosa)
    y_orig, sr_orig = librosa.load(wav_original, sr=None)
    y_synth, sr_synth = librosa.load(wav_synthesis, sr=None)

    print(f"Signal original : {len(y_orig)} échantillons @ {sr_orig} Hz")
    print(f"Signal synthèse : {len(y_synth)} échantillons @ {sr_synth} Hz")

    # Rééchantillonnage automatique si demandé
    if auto_resample and (sr_synth != sr_orig or len(y_synth) != len(y_orig)):
        print(f"Rééchantillonnage du signal de synthèse ({resample_method})...")
        y_synth = resample_to_match(y_synth, sr_synth, len(y_orig), sr_orig,
                                   method=resample_method)
        sr_synth = sr_orig
        print(f"Après rééchantillonnage : {len(y_synth)} échantillons @ {sr_synth} Hz")

    # Vérification cohérence
    if sr_orig != sr_synth:
        raise ValueError(f"Taux d'échantillonnage différents: {sr_orig} vs {sr_synth}. "
                        f"Utilisez auto_resample=True pour corriger automatiquement.")

    sr = sr_orig

    # Application du sr forcé si spécifié (pour analyse à une fréquence différente)
    if sr is not None and sr != sr_orig:
        print(f"Rééchantillonnage des deux signaux à {sr} Hz pour analyse...")
        y_orig = librosa.resample(y_orig, orig_sr=sr_orig, target_sr=sr)
        y_synth = librosa.resample(y_synth, orig_sr=sr_synth, target_sr=sr)

    # Alignement temporel (au cas où)
    min_len = min(len(y_orig), len(y_synth))
    y_orig = y_orig[:min_len]
    y_synth = y_synth[:min_len]

    # Ajustement automatique de lpc_order si nécessaire
    if lpc_order < 8:
        lpc_order = int(sr / 1000) + 2

    print(f"Analyse avec sr={sr} Hz, LPC order={lpc_order}")

    # Extraction des formants
    print("Extraction formants signal original...")
    formants_orig, voicing_orig = extract_formants_lpc(
        y_orig, sr, frame_length, hop_length, lpc_order, n_formants
    )

    print("Extraction formants signal synthétisé...")
    formants_synth, voicing_synth = extract_formants_lpc(
        y_synth, sr, frame_length, hop_length, lpc_order, n_formants
    )

    # Lissage des trajectoires
    print("Lissage des trajectoires formantiques...")
    formants_orig = smooth_formants(formants_orig, voicing_orig, smooth_window)
    formants_synth = smooth_formants(formants_synth, voicing_synth, smooth_window)

    # Masque pour trames valides (voisées dans les deux signaux)
    valid_mask = voicing_orig & voicing_synth

    # Masque par formant (éliminer NaN)
    valid_f1 = valid_mask & ~np.isnan(formants_orig[:, 0]) & ~np.isnan(formants_synth[:, 0])
    valid_f2 = valid_mask & ~np.isnan(formants_orig[:, 1]) & ~np.isnan(formants_synth[:, 1])
    valid_f3 = valid_mask & ~np.isnan(formants_orig[:, 2]) & ~np.isnan(formants_synth[:, 2])

    # Calcul des métriques par formant
    def compute_metrics(orig, synth, mask):
        if np.sum(mask) < 2:
            return np.nan, np.nan, np.nan, np.nan, np.nan, np.nan

        o = orig[mask]
        s = synth[mask]

        rmse = np.sqrt(np.mean((o - s)**2))
        mae = np.mean(np.abs(o - s))

        # Corrélation de Pearson (trajectoires brutes)
        if np.std(o) > 0 and np.std(s) > 0:
            corr = np.corrcoef(o, s)[0, 1]
        else:
            corr = np.nan

        # Corrélation de forme (invariante au décalage et à l'échelle)
        corr_shape, mean_shift, scale_factor = compute_shape_correlation(o, s)

        return rmse, mae, corr, corr_shape, mean_shift, scale_factor

    print("Calcul des métriques...")
    rmse_f1, mae_f1, corr_f1, corr_shape_f1, shift_f1, scale_f1 = compute_metrics(
        formants_orig[:, 0], formants_synth[:, 0], valid_f1
    )
    rmse_f2, mae_f2, corr_f2, corr_shape_f2, shift_f2, scale_f2 = compute_metrics(
        formants_orig[:, 1], formants_synth[:, 1], valid_f2
    )
    rmse_f3, mae_f3, corr_f3, corr_shape_f3, shift_f3, scale_f3 = compute_metrics(
        formants_orig[:, 2], formants_synth[:, 2], valid_f3
    )

    # RMSE global (sur toutes les trames valides pour au moins un formant)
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

    # Distorsion spectrale
    print("Calcul distorsion spectrale...")
    spectral_dist = compute_spectral_distortion(y_orig, y_synth, sr, frame_length, hop_length)

    # Corrélation des spectrogrammes à large bande (avec trace temporelle)
    print("Calcul corrélation spectrogrammes large bande...")
    spectrogram_corr, time_correlations, time_axis = compute_spectrogram_correlation(
        y_orig, y_synth, sr, bandwidth_hz=spectrogram_bandwidth, hop_length=hop_length
    )

    # Analyse des pointes de haute corrélation
    high_corr_segments = []
    current_segment = []
    if time_correlations:
        peaks = analyze_correlation_peaks(time_correlations, time_axis, 
                                         threshold=analyze_peaks_threshold)
        
        if peaks:
            print(f"\n{'='*60}")
            print("ANALYSE DES POINTES DE HAUTE CORRÉLATION SPECTRALE")
            print(f"{'='*60}")
            
            print(f"Seuil: {analyze_peaks_threshold}")
            print(f"Nombre de pointes détectées: {len(peaks)}")
            print(f"Pourcentage du temps > seuil: {100*len(peaks)/len(time_correlations):.1f}%")
            
            # Statistiques des pointes
            peak_correlations = [corr for _, corr in peaks]
            peak_times = [time for time, _ in peaks]
            
            print(f"Moyenne des pointes: {np.mean(peak_correlations):.3f}")
            print(f"Maximum: {np.max(peak_correlations):.3f}")
            print(f"Médiane: {np.median(peak_correlations):.3f}")
            
            # Regrouper les pointes contiguës en segments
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
            
            # DEBUG: Afficher ce qu'on a trouvé
            print(f"\nDEBUG: Nombre de segments détectés: {len(high_corr_segments)}")
            if high_corr_segments:
                for i, seg in enumerate(high_corr_segments[:3]):
                    print(f"  Segment {i}: {len(seg)} points, durée: {seg[-1][0]-seg[0][0]:.3f}s")
            
            # Afficher les segments détectés
            if high_corr_segments:
                print(f"\nSegments de haute corrélation (≥ {analyze_peaks_threshold}):")
                segments_sorted = sorted(high_corr_segments, key=lambda x: np.mean([c for _, c in x]), reverse=True)
                
                for i, seg in enumerate(segments_sorted[:5]):
                    start_time = seg[0][0]
                    end_time = seg[-1][0]
                    duration = end_time - start_time
                    avg_corr = np.mean([corr for _, corr in seg])
                    
                    print(f"  Segment {i+1}: {start_time:.2f}s → {end_time:.2f}s "
                          f"(durée: {duration:.2f}s, corr moy: {avg_corr:.3f})")
                
                # Identifier les segments les plus longs
                longest_segments = sorted(high_corr_segments, key=len, reverse=True)[:3]
                print(f"\nSegments les plus longs:")
                for i, seg in enumerate(longest_segments):
                    start_time = seg[0][0]
                    end_time = seg[-1][0]
                    duration = end_time - start_time
                    avg_corr = np.mean([corr for _, corr in seg])
                    print(f"  {i+1}. {duration:.2f}s à {start_time:.2f}-{end_time:.2f}s "
                          f"(corr moy: {avg_corr:.3f})")
            else:
                print(f"\nAucun segment continu trouvé (besoin d'au moins 2 points consécutifs).")
                print(f"Points isolés détectés: {len(peaks)}")
            
            # Comparaison avec les autres métriques
            print(f"\nInterprétation:")
            if len(peaks) > 0.3 * len(time_correlations):
                print("  ✓ Excellente reproduction micro-temporelle")
                print("  ✓ Les détails acoustiques sont bien capturés")
            elif len(peaks) > 0.1 * len(time_correlations):
                print("  ✓ Bonne reproduction sur certains segments")
                print("  ✓ Les transitoires importants sont préservés")
            else:
                print("  ⚠ Faible proportion de similarité micro-temporelle")
                print("  ⚠ Les détails fins sont peu reproduits")
        else:
            print(f"\nAucune pointe de corrélation > {analyze_peaks_threshold} détectée.")
            print(f"Corrélation maximale: {np.max(time_correlations):.3f}")
            print(f"Corrélation moyenne: {np.mean(time_correlations):.3f}")

    # Génération des visualisations
    if show_comparative_spectra:
        print(f"\n{'='*60}")
        print("GÉNÉRATION DES VISUALISATIONS SPECTRALES")
        print(f"{'='*60}")
        
        if high_corr_segments:
            print(f"Génération de la comparaison spectrale des segments à haute corrélation...")
            print(f"Nombre de segments à analyser: {len(high_corr_segments)}")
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
            print("Aucun segment de haute corrélation trouvé pour la comparaison spectrale.")
            print("Essayez de réduire le seuil avec le paramètre 'threshold'.")
    
    # Création de l'objet résultat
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

    # Afficher le graphique de corrélation temporelle si demandé
    if plot_spectrogram_correlation:
        print("\nGénération du graphique de corrélation temporelle...")
        base_name = wav_synthesis.replace('.wav', '').replace('.WAV', '')
        save_path = f"{base_name}_spectrogram_correlation.png"
        metrics.plot_time_correlations(save_path=save_path)

    return metrics


def export_metrics_to_dict(metrics: FormantMetrics) -> Dict:
    """Exporte les métriques sous forme de dictionnaire"""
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
        
        # Paramètres optionnels avec valeurs par défaut
        plot_graph = False
        peak_threshold = 0.85
        plot_spectra = False
        
        # Paramètre 3: affichage graphique de corrélation
        if len(sys.argv) >= 4:
            plot_arg = sys.argv[3].lower()
            plot_graph = plot_arg in ['true', '1', 'yes', 'y', 'plot', 'show']
        
        # Paramètre 4: seuil pour l'analyse des pointes
        if len(sys.argv) >= 5:
            try:
                peak_threshold = float(sys.argv[4])
            except ValueError:
                print(f"Attention: seuil invalide '{sys.argv[4]}', utilisation de 0.85 par défaut")
        
        # Paramètre 5: affichage comparaison spectrale
        if len(sys.argv) >= 6:
            spectra_arg = sys.argv[5].lower()
            plot_spectra = spectra_arg in ['true', '1', 'yes', 'y', 'spectra', 'spectral']

        print(f"\n{'='*60}")
        print(f"Comparaison formantique avec analyse des pointes (> {peak_threshold})")
        print(f"Original  : {wav_orig}")
        print(f"Synthèse  : {wav_synth}")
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
        
        # Sauvegarder automatiquement le graphique de corrélation
        if not plot_graph and metrics.time_correlations:
            print("\nSauvegarde automatique du graphique de corrélation temporelle...")
            base_name = wav_synth.replace('.wav', '').replace('.WAV', '')
            save_path = f"{base_name}_spectrogram_correlation.png"
            metrics.plot_time_correlations(save_path=save_path)

    else:
        print("Usage: python VLAMmetrics5.py original.wav synthesis.wav [plot_corr] [threshold] [plot_spectra]")
        print("\nArguments:")
        print("  original.wav  : Chemin vers le fichier audio original")
        print("  synthesis.wav : Chemin vers le fichier audio synthétisé")
        print("  plot_corr     : (optionnel) 'true' pour afficher le graphique de corrélation (défaut: false)")
        print("  threshold     : (optionnel) Seuil pour l'analyse des pointes (défaut: 0.85)")
        print("  plot_spectra  : (optionnel) 'true' pour afficher la comparaison spectrale (défaut: false)")
        print("\nExemples:")
        print("  python VLAMmetrics5.py essai.wav essai_env.wav")
        print("  python VLAMmetrics5.py essai.wav essai_env.wav true 0.7")
        print("  python VLAMmetrics5.py essai.wav essai_env.wav true 0.7 true")
        print("\nOu importer dans votre code:")
        print("  from VLAMmetrics5 import compare_formant_structure")
        print("  metrics = compare_formant_structure('orig.wav', 'synth.wav',")
        print("              plot_spectrogram_correlation=True,")
        print("              analyze_peaks_threshold=0.7,")
        print("              show_comparative_spectra=True)")