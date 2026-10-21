# -*- coding: utf-8 -*-
"""Démo (b) — Réalignement DTW/CTW : EMA estimés (SPARC) vs EMA de référence (.mat).

Distillation mono-fichier de realign/batch_dtw2ema.py (DTW) et
realign/batch_ctw2ema.py (CTW), limitée à la phrase tests/usctimit_*_f1_001_005
(les deux sessions EMA et MRI de la même phrase sont fournies dans tests/).

Étapes :
  1. inversion SPARC des wav EMA (réf) et MRI (cible) — ou réutilisation de
     outputs/demo_a si présente ;
  2. chemin DTW (dtw-python) et CTW (tslearn) entre les deux trajectoires ;
  3. application du chemin au .mat EMA de référence (200 Hz) rééchantillonné
     sur la durée de la cible ;
  4. corrélation par capteur entre EMA de référence et EMA SPARC (qualité).

Sorties dans outputs/demo_b/ : EMA réalignés (.npy), chemin DTW (.npy),
figure de comparaison + corrélations.
"""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "sparc"))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import scipy.io

from common.usc import USC_EMA_SENSORS, linear_model_path

WAV_EMA = REPO / "tests" / "usctimit_ema_f1_001_005.wav"   # session EMA (référence)
WAV_MRI = REPO / "tests" / "usctimit_mri_f1_001_005.wav"   # session IRM (cible)
MAT_REF = REPO / "tests" / "usctimit_ema_f1_001_005.mat"   # EMA mesurés (référence, ~100 Hz)
OUT_DIR = REPO / "outputs" / "demo_b"


# ---------- lecteurs / alignement (adaptés de realign/batch_dtw2ema.py) ----------

def read_ema_file_usctimit(filepath):
    """Lit un .mat USC-TIMIT -> {capteur: (N,2)}."""
    mat = scipy.io.loadmat(filepath)
    ema_key = [k for k in mat.keys() if not k.startswith("__")][0]
    ema_struct = mat[ema_key]
    channel_dict = {}
    for i in range(ema_struct.shape[1]):
        name = ema_struct[0, i]['NAME'][0]
        if name != 'AUDIO':
            channel_dict[name] = {
                'srate': float(ema_struct[0, i]['SRATE'][0][0]),
                'signal': np.array(ema_struct[0, i]['SIGNAL']),
            }
    return {k: channel_dict[k]['signal'][:, :2] for k in USC_EMA_SENSORS}, channel_dict


def resample_dtw_path(dtw_path, n_samples):
    """Rééechantillonne le chemin DTW par longueur d'arc (nouveaux index cibles)."""
    pts = np.asarray(dtw_path, dtype=float)
    diffs = np.sqrt(np.diff(pts[:, 0]) ** 2 + np.diff(pts[:, 1]) ** 2)
    cum = np.concatenate(([0.0], np.cumsum(diffs)))
    total = cum[-1]
    if total == 0 or len(cum) == 1:
        return np.full(n_samples, pts[0, 0]), np.full(n_samples, pts[0, 1])
    t = cum / total
    new_t = np.linspace(0.0, 1.0, n_samples)
    ref = np.interp(new_t, t, pts[:, 0])
    tar = np.interp(new_t, t, pts[:, 1])
    return ref, tar


def sparc_inversion(wav):
    """Inversion SPARC d'un wav -> EMA (L, 12) @ 50 Hz."""
    import torch
    from sparc.src_extractor import SourceExtractor
    from sparc.inversion import Inversion
    fx = SourceExtractor(device="cpu")
    inv = Inversion(linear_model_path=str(linear_model_path()), device="cpu")
    feats = fx([wav])
    ema = inv._extract_ema(wavs=feats.get("wav"), outputs=feats).get("ema")
    return ema[0] if ema.ndim == 3 else ema


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    cache_a = REPO / "outputs" / "demo_a" / "usctimit_ema_f1_001_005_inversion.npy"
    if cache_a.exists():
        print(f"[demo_b] réutilisation de {cache_a.name}")
        ref_ema = np.load(cache_a)
    else:
        if not linear_model_path().exists():
            sys.exit("Modèle linéaire manquant — voir models/README.md")
        print("[demo_b] inversion SPARC du wav EMA (réf) ...")
        ref_ema = sparc_inversion(WAV_EMA)
    print("[demo_b] inversion SPARC du wav MRI (cible) ...")
    tar_ema = sparc_inversion(WAV_MRI)
    print(f"[demo_b] réf {ref_ema.shape} / cible {tar_ema.shape} @ 50 Hz")

    # --- DTW (dtw-python) : meilleur chemin par dimension, corrélation moyenne
    from dtw import dtw as dtw_align
    best_corr, best_path = -np.inf, None
    for d in range(ref_ema.shape[1]):
        r, t = ref_ema[:, d], tar_ema[:, d]
        alignment = dtw_align(r.reshape(-1, 1), t.reshape(-1, 1),
                              dist_method="euclidean")
        idx_r, idx_t = np.asarray(alignment.index1), np.asarray(alignment.index2)
        aligned = np.zeros_like(ref_ema)
        for dd in range(ref_ema.shape[1]):
            aligned[:, dd] = np.interp(np.arange(len(ref_ema)), idx_r, tar_ema[idx_t, dd])
        corr = np.nanmean([np.corrcoef(ref_ema[:, dd], aligned[:, dd])[0, 1]
                           for dd in range(ref_ema.shape[1])])
        if corr > best_corr:
            best_corr, best_path = corr, np.stack([idx_r, idx_t], axis=1)
    print(f"[demo_b] DTW : meilleure corrélation moyenne = {best_corr:.3f}")

    # --- CTW (tslearn) pour comparaison
    try:
        from tslearn.metrics import ctw_path
        result = ctw_path(ref_ema, tar_ema)          # (path, ctc[, score]) selon version
        ctw_paths = result[0]
        ctw_path_arr = np.asarray(ctw_paths)
        print(f"[demo_b] CTW : {len(ctw_path_arr)} points de chemin")
    except Exception as e:  # tslearn optionnel pour cette démo
        ctw_path_arr = None
        print(f"[demo_b] CTW indisponible ({e})")

    # --- application au .mat de référence (~100 Hz), comme batch_dtw2ema
    ref_blocks, channel_dict = read_ema_file_usctimit(str(MAT_REF))
    n_ref = best_path[:, 0].max() - best_path[:, 0].min()
    n_tar = best_path[:, 1].max() - best_path[:, 1].min()
    n_samples_mat = len(ref_blocks['TT'])
    n_out = int(n_samples_mat * (n_tar / max(n_ref, 1)))  # durée cible -> nb trames
    _, new_tar = resample_dtw_path(best_path, n_out)
    tar_scaled = (new_tar - new_tar.min()) / max(np.ptp(new_tar), 1e-9) * (n_samples_mat - 1)
    ema_indices = np.clip(np.rint(tar_scaled).astype(int), 0, n_samples_mat - 1)

    aligned_blocks = {k: sig[ema_indices, :] for k, sig in ref_blocks.items()}
    np.save(OUT_DIR / "ema_ref_realigned.npy",
            {"ema_blocks": aligned_blocks, "ema_indices": ema_indices,
             "dtw_path": best_path, "ctw_path": ctw_path_arr},
            allow_pickle=True)
    np.save(OUT_DIR / "dtw_path.npy", best_path)
    print(f"[demo_b] EMA de référence réalignés : {n_samples_mat} -> {n_out} trames @ ~100 Hz")

    # --- qualité : corrélation par capteur (réf .mat rééchantillonnée à 50 Hz vs SPARC)
    # colonnes SPARC (ordre TDX,TDY,TBX,TBY,TTX,TTY,LIX,LIY,ULX,ULY,LLX,LLY)
    sparc_col = {'TD': 0, 'TB': 2, 'TT': 4, 'JAW': 6, 'UL': 8, 'LL': 10}  # JAW ≈ LI
    fig, axes = plt.subplots(6, 2, figsize=(12, 10), sharex=True)
    print("[demo_b] corrélations par capteur (réf vs SPARC, x/y) :")
    for i, sensor in enumerate(USC_EMA_SENSORS):
        sig = ref_blocks[sensor]
        step = max(channel_dict[sensor]['srate'] / 50.0, 1)  # ~100 -> 50 Hz
        sig50 = sig[::int(round(step))][:len(ref_ema)]
        for j, xy in enumerate(("x", "y")):
            ax = axes[i, j]
            n = min(len(sig50), len(ref_ema))
            col = sparc_col[sensor] + j
            c = np.corrcoef(sig50[:n, j], ref_ema[:n, col])[0, 1]
            ax.plot(sig50[:n, j], lw=0.8, label=f"réf .mat ({xy})")
            ax.plot(ref_ema[:n, col], lw=0.8, alpha=0.8, label="SPARC")
            ax.set_title(f"{sensor}-{xy}  r={c:.2f}", fontsize=9)
            ax.grid(alpha=0.3)
            if i == 0 and j == 0:
                ax.legend(fontsize=8)
            print(f"    {sensor}-{xy}: r = {c:+.2f}")
    fig.suptitle("Démo DTW/CTW — EMA de référence (200 Hz) vs SPARC (50 Hz), phrase f1_001_005")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "figure_dtw_ctw.png", dpi=120)
    print(f"[demo_b] sorties : {OUT_DIR}")


if __name__ == "__main__":
    main()
