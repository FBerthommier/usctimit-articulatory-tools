import os
import sys
import argparse
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.usc import outputs_dir, usc_dir

_parser = argparse.ArgumentParser(
    description="Corrélations dynamiques entre EMA de référence et EMA SPARC (DTW/CTW).")
_parser.add_argument("--usc-timit-root", default=None,
                     help="Racine USC-TIMIT (défaut : $USCTIMIT_ROOT ou <dépôt>/USC-TIMIT/OneDrive_1_16-06-2025)")
_parser.add_argument("--speaker", default="F1", help="Locuteur USC-TIMIT")
_parser.add_argument("--outputs-dir", default=None, help="Répertoire de sortie (défaut : $OUTPUTS_DIR ou <dépôt>/outputs)")
_args, _ = _parser.parse_known_args()

import scipy.io
from scipy.linalg import svd
from scipy import signal

# ================================================================
# CONFIGURATION
# ================================================================
SRATE = 100.0  # fréquence d'échantillonnage (Hz)

# Chemins de sortie
_VID = outputs_dir(_args.outputs_dir) / "video" / f"{_args.speaker}ctw"
EMA_COR_DIR = _VID / "EMAcor2"
SPARC_COR_DIR1 = _VID / "SPARCemacor2"  # SPARC ema
SPARC_COR_DIR2 = _VID / "SPARCdtwcor2"  # SPARC mri > ema

# Création des dossiers de sortie si nécessaire
EMA_COR_DIR.mkdir(parents=True, exist_ok=True)
SPARC_COR_DIR1.mkdir(parents=True, exist_ok=True)
SPARC_COR_DIR2.mkdir(parents=True, exist_ok=True)

# ================================================================
# FONCTIONS UTILITAIRES
# ================================================================

def reduce_to_6vars(data12):
    """Réduction des 12 variables EMA aux 6 variables standard."""
    if data12.shape[1] != 12:
        print(f"⚠️ Attention: {data12.shape[1]} colonnes au lieu de 12")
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
    """Version pour les données .mat."""
    TTx, TTy, TDx, TDy, TBx, TBy, JAWx, JAWy, ULx, ULy, LLx, LLy = data12

    Tip = (TTx + TTy) / 2
    Drsm = - (TBy + TDy) / 2
    Body = (TTx + TBx + TDx) / 3
    JAW = - np.sqrt(JAWx**2 + JAWy**2)
    LP = (ULx + LLx) / 2
    LA = np.sqrt((ULx - LLx)**2 + (ULy - LLy)**2)

    return np.vstack([Tip, Drsm, Body, JAW, LP, LA]).T

def upsample_ema(data, fs_in, fs_out):
    """Upsample un signal EMA par interpolation linéaire."""
    fs_in = float(fs_in)
    fs_out = float(fs_out)

    if fs_out == fs_in:
        return data.copy()

    ratio = fs_out / fs_in
    if not ratio.is_integer():
        raise ValueError(f"upsample_ema : fs_out ({fs_out}) doit être un multiple entier de fs_in ({fs_in})")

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
    """Interpolation des valeurs NaN."""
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
    """Filtre passe-bas sans déphasage."""
    b, a = signal.butter(order, cutoff_freq / (sample_rate / 2), btype='low')
    return signal.filtfilt(b, a, data, axis=-1)

def read_ema_npy_or_mat(file_path, reduce_param=True):
    """Lit un fichier .npy ou .mat contenant des données EMA."""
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

        raise ValueError(f"{file_path.name}: format .npy non reconnu")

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
            raise ValueError(f"{file_path.name}: aucun canal EMA trouvé")

        data_brut = np.hstack(arr_list)
        data = interpolate_nans(data_brut)
        if reduce_param == True:
            return reduce_to_6vars_mat(data.T), data.shape[0]
        else:
            return data, data.shape[0]

    else:
        raise ValueError(f"Format non supporté : {file_path.suffix}")

def compute_correlations_and_dimensionality(data, window_size, step=1):
    """
    Calcule les corrélations moyennes et la dimensionnalité effective
    par fenêtres glissantes.
    
    Retourne:
        mean_corrs: vecteur des corrélations moyennes par fenêtre
        ranks: vecteur des rangs effectifs par fenêtre
    """
    n_frames, n_channels = data.shape
    mean_corrs = []
    ranks = []
    
    for start in range(0, n_frames - window_size + 1, step):
        # Corrélations
        window = data[start:start + window_size]
        if np.all(np.std(window, axis=0) > 0):
            C = np.corrcoef(window, rowvar=False)
            iu = np.triu_indices_from(C, k=1)
            mean_corrs.append(np.mean(np.abs(C[iu])))
        else:
            mean_corrs.append(0.0)
        
        # Dimensionnalité
        segment = window.T  # Transposer pour corr_matrix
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
    Réaligne les vecteurs de corrélation et de dimensionnalité
    avec les données originales en ajoutant NB/2 éléments au début et à la fin.
    
    Args:
        corr_vector: vecteur des corrélations (longueur L)
        rank_vector: vecteur des rangs (longueur L)
        window_size: taille de la fenêtre (NB)
        step: pas de décalage
        n_frames: nombre total de trames (si None, estimé à partir des vecteurs)
    
    Returns:
        corr_aligned: vecteur réaligné (longueur = n_frames)
        rank_aligned: vecteur réaligné (longueur = n_frames)
    """
    if n_frames is None:
        # Estimation du nombre de trames original
        n_frames = len(corr_vector) * step + window_size - step
    
    # Nombre de fenêtres
    n_windows = len(corr_vector)
    
    # Créer des vecteurs vides de la longueur originale
    corr_aligned = np.full(n_frames, np.nan)
    rank_aligned = np.full(n_frames, np.nan)
    
    # Remplir les positions correspondant aux centres des fenêtres
    for i in range(n_windows):
        center_idx = min(i * step + window_size // 2, n_frames - 1)
        corr_aligned[center_idx] = corr_vector[i]
        rank_aligned[center_idx] = rank_vector[i]
    
    # Interpolation des valeurs manquantes
    # Pour le début : remplir avec la première valeur valide
    first_valid_idx = np.where(~np.isnan(corr_aligned))[0]
    if len(first_valid_idx) > 0:
        first_idx = first_valid_idx[0]
        corr_aligned[:first_idx] = corr_aligned[first_idx]
        rank_aligned[:first_idx] = rank_aligned[first_idx]
    
    # Pour la fin : remplir avec la dernière valeur valide
    last_valid_idx = np.where(~np.isnan(corr_aligned))[0]
    if len(last_valid_idx) > 0:
        last_idx = last_valid_idx[-1]
        corr_aligned[last_idx:] = corr_aligned[last_idx]
        rank_aligned[last_idx:] = rank_aligned[last_idx]
    
    # Interpolation linéaire pour les valeurs intermédiaires manquantes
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
    Traite un fichier EMA et sauvegarde les corrélations et dimensionnalité.
    
    Args:
        fpath: chemin du fichier à traiter
        window_size: taille de la fenêtre glissante (NB)
        use_npy: booléen indiquant le format de sortie (True: .npy, False: .mat)
    """
    print(f"\nTraitement du fichier : {fpath.name}")
    
    try:
        # Lecture des données
        ema_data_brut, n_frames = read_ema_npy_or_mat(fpath,reduce_param)
        data = zero_phase_lowpass_filter(ema_data_brut.T).T
        
        # Calcul des corrélations et dimensionnalité
        mean_corrs, ranks = compute_correlations_and_dimensionality(data, window_size)
        
        # Réalignement avec les données originales
        corr_aligned, rank_aligned = align_with_original_data(
            mean_corrs, ranks, window_size, n_frames=n_frames
        )
        
        # Préparation du nom de fichier de sortie
        base_name = fpath.stem
        suffix = f"_{window_size}"
        output_name = f"{base_name}{suffix}"
        
        # Préparation des données à sauvegarder
        # Deux longs vecteurs: corr_aligned et rank_aligned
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
            print(f"✓ Données sauvegardées dans : {output_path}")
 
        if use_npy == 2:
            output_path = SPARC_COR_DIR1 / f"{output_name}.npy"
            np.save(output_path, output_data)
            print(f"✓ Données sauvegardées dans : {output_path}")

        if use_npy == 3:
            output_path = SPARC_COR_DIR2 / f"{output_name}.npy"
            np.save(output_path, output_data)
            print(f"✓ Données sauvegardées dans : {output_path}")

        return True
        
    except Exception as e:
        print(f"✗ Erreur lors du traitement de {fpath.name}: {e}")
        return False

# ================================================================
# FONCTION PRINCIPALE
# ================================================================

def main():
    # --- Configuration ---
    window_size = 25  # NB - peut être modifié
    reduce_param = False
    
    # --- Sélection des fichiers source ---
    use_npy = 1
    # Source: fichiers EMA .mat
    source_dir = usc_dir("mat", speaker=_args.speaker, cli_root=_args.usc_timit_root)
    files = sorted(source_dir.glob("*.mat"))
    print(f"Mode MAT: traitement de {len(files)} fichiers depuis {source_dir}")
    
    if not files:
        print("✗ Aucun fichier trouvé dans le dossier source.")
        return
    
    # --- Traitement batch ---
    success_count = 0
    for fpath in files:
        if process_file(fpath, window_size, use_npy, reduce_param):
            success_count += 1
    
    # --- Résumé ---
    print(f"\n{'='*50}")
    print(f"Traitement terminé:")
    print(f"  - Fichiers traités avec succès: {success_count}/{len(files)}")
    print(f"  - Taille de fenêtre utilisée: {window_size}")
    print(f"  - Dossier de sortie EMA : {EMA_COR_DIR}")
    print(f"{'='*50}")

    
    # --- Sélection des fichiers source ---
    use_npy = 2
    # Source: fichiers SPARC (MRI) .npy
    source_dir = _VID / "SPARCema"

    files = sorted(source_dir.glob("*.npy"))
    print(f"Mode NPY: traitement de {len(files)} fichiers depuis {source_dir}")
    
    if not files:
        print("✗ Aucun fichier trouvé dans le dossier source.")
        return
    
    # --- Traitement batch ---
    success_count = 0
    for fpath in files:
        if process_file(fpath, window_size, use_npy, reduce_param):
            success_count += 1
    
    # --- Résumé ---
    print(f"\n{'='*50}")
    print(f"Traitement terminé:")
    print(f"  - Fichiers traités avec succès: {success_count}/{len(files)}")
    print(f"  - Taille de fenêtre utilisée: {window_size}")
    print(f"  - Dossier de sortie NPY: {SPARC_COR_DIR1}")
    print(f"{'='*50}")

    
    # --- Sélection des fichiers source 
    use_npy = 3
    # Source: fichiers SPARC > EMA 
    source_dir = _VID / "SPARCdtw2"

    files = sorted(source_dir.glob("*.npy"))
    print(f"Mode NPY: traitement de {len(files)} fichiers depuis {source_dir}")
    
    if not files:
        print("✗ Aucun fichier trouvé dans le dossier source.")
        return
    
    # --- Traitement batch ---
    success_count = 0
    for fpath in files:
        if process_file(fpath, window_size, use_npy, reduce_param):
            success_count += 1
    
    # --- Résumé ---
    print(f"\n{'='*50}")
    print(f"Traitement terminé:")
    print(f"  - Fichiers traités avec succès: {success_count}/{len(files)}")
    print(f"  - Taille de fenêtre utilisée: {window_size}")
    print(f"  - Dossier de sortie NPY: {SPARC_COR_DIR2}")
    print(f"{'='*50}")

# def main():
    # # --- Configuration ---
    # use_npy = True  # True pour .npy, False pour .mat
    # window_size = 25  # NB - peut être modifié
    
    # # --- Sélection des fichiers source ---
    # if use_npy:
        # # Source: fichiers SPARC .npy
        # # source_dir = Path(r"P:\Pythoncode\SPARC\outputs\video\F1ctw\SPARCema")
        # # source_dir = Path(r"P:\Pythoncode\SPARC\outputs\video\F1ctw\SPARC")
        # source_dir = Path(r"P:\Pythoncode\SPARC\outputs\video\F1ctw\SPARCdtw")

        # # source_dir = Path(r"P:\Pythoncode\SPARC\outputs\video\F1ctw\EMA") # Source EMA ctw vers mri

        # files = sorted(source_dir.glob("*.npy"))
        # print(f"Mode NPY: traitement de {len(files)} fichiers depuis {source_dir}")
    # else:
        # # Source: fichiers EMA .mat
        # source_dir = Path(r"P:\Pythoncode\Ema2polar\USC-TIMIT\OneDrive_1_16-06-2025\EMA\Data\F1\mat")
        # files = sorted(source_dir.glob("*.mat"))
        # print(f"Mode MAT: traitement de {len(files)} fichiers depuis {source_dir}")
    
    # if not files:
        # print("✗ Aucun fichier trouvé dans le dossier source.")
        # return
    
    # # --- Traitement batch ---
    # success_count = 0
    # for fpath in files:
        # if process_file(fpath, window_size, use_npy):
            # success_count += 1
    
    # # --- Résumé ---
    # print(f"\n{'='*50}")
    # print(f"Traitement terminé:")
    # print(f"  - Fichiers traités avec succès: {success_count}/{len(files)}")
    # print(f"  - Taille de fenêtre utilisée: {window_size}")
    # print(f"  - Format de sortie: {'NPY' if use_npy else 'MAT'}")
    # print(f"  - Dossier de sortie NPY: {SPARC_COR_DIR}")
    # print(f"  - Dossier de sortie MAT: {EMA_COR_DIR}")
    # print(f"{'='*50}")

if __name__ == "__main__":
    main()