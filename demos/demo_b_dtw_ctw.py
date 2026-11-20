# -*- coding: utf-8 -*-
"""Demo (b) — DTW/CTW realignment: estimated EMA (SPARC) vs reference EMA (.mat).

Single-file distillation of usc_tools/align/batch_dtw2ema.py (DTW) and
usc_tools/align/batch_ctw2ema.py (CTW), limited to the sentence
tests/usctimit_*_f1_001_005
(both the EMA and MRI sessions of the same sentence are provided in tests/).

Steps:
  1. SPARC inversion of the EMA (ref) and MRI (target) wavs — or reuse of
     outputs/demo_a if present ;
  2. DTW (dtw-python) and CTW (tslearn) paths between the two trajectories ;
  3. application of the path to the reference EMA .mat (200 Hz) resampled
     over the duration of the target ;
  4. per-sensor correlation between reference EMA and SPARC EMA (quality).

Outputs in outputs/demo_b/: realigned EMA (.npy), DTW path (.npy),
comparison figure + correlations.
"""
import sys
import argparse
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

WAV_EMA = REPO / "tests" / "usctimit_ema_f1_001_005.wav"   # EMA session (reference)
WAV_MRI = REPO / "tests" / "usctimit_mri_f1_001_005.wav"   # MRI session (target)
MAT_REF = REPO / "tests" / "usctimit_ema_f1_001_005.mat"   # measured EMA (reference, ~100 Hz)
OUT_DIR = REPO / "outputs" / "demo_b"

_parser = argparse.ArgumentParser(
    description=__doc__.splitlines()[0])
_parser.add_argument("--tests", action="store_true",
                     help="Run on the committed tests/ sentence (previous "
                          "default behaviour; no file pickers)")
_parser.add_argument("--ref-wav", default=None, help="EMA-session wav (reference)")
_parser.add_argument("--tar-wav", default=None, help="MRI-session wav (target)")
_parser.add_argument("--mat", default=None, help="Measured EMA .mat (reference)")
_parser.add_argument("--out-dir", default=None, help="Output directory")
_args, _ = _parser.parse_known_args()


# ---------- readers / alignment (adapted from realign/batch_dtw2ema.py) ----------

def read_ema_file_usctimit(filepath):
    """Read a USC-TIMIT .mat -> {sensor: (N,2)}."""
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
    """Resample the DTW path by arc length (new target indices)."""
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
    """SPARC inversion of a wav -> EMA (L, 12) @ 50 Hz."""
    import torch
    from sparc.src_extractor import SourceExtractor
    from sparc.inversion import Inversion
    fx = SourceExtractor(device="cpu")
    inv = Inversion(linear_model_path=str(linear_model_path()), device="cpu")
    feats = fx([wav])
    ema = inv._extract_ema(wavs=feats.get("wav"), outputs=feats).get("ema")
    return ema[0] if ema.ndim == 3 else ema


def main(ref_wav=None, tar_wav=None, mat_ref=None, out_dir=None):
    """Run the demo on one sentence; parameters default to tests/ 001_005."""
    ref_wav = Path(ref_wav) if ref_wav else WAV_EMA
    tar_wav = Path(tar_wav) if tar_wav else WAV_MRI
    mat_ref = Path(mat_ref) if mat_ref else MAT_REF
    out_dir = Path(out_dir) if out_dir else OUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    cache_a = out_dir.parent / "demo_a" / f"{ref_wav.stem}_inversion.npy"
    if cache_a.exists():
        print(f"[demo_b] reusing {cache_a.name}")
        ref_ema = np.load(cache_a)
    else:
        if not linear_model_path().exists():
            sys.exit("Missing linear model — see models/README.md")
        print("[demo_b] SPARC inversion of the EMA wav (ref) ...")
        ref_ema = sparc_inversion(ref_wav)
    print("[demo_b] SPARC inversion of the MRI wav (target) ...")
    tar_ema = sparc_inversion(tar_wav)
    print(f"[demo_b] ref {ref_ema.shape} / target {tar_ema.shape} @ 50 Hz")

    # --- DTW (dtw-python): best path per dimension, mean correlation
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
    print(f"[demo_b] DTW: best mean correlation = {best_corr:.3f}")

    # --- CTW (tslearn) for comparison
    try:
        from tslearn.metrics import ctw_path
        result = ctw_path(ref_ema, tar_ema)          # (path, ctc[, score]) depending on version
        ctw_paths = result[0]
        ctw_path_arr = np.asarray(ctw_paths)
        print(f"[demo_b] CTW: {len(ctw_path_arr)} path points")
    except Exception as e:  # tslearn optional for this demo
        ctw_path_arr = None
        print(f"[demo_b] CTW unavailable ({e})")

    # --- application to the reference .mat (~100 Hz), as in batch_dtw2ema
    ref_blocks, channel_dict = read_ema_file_usctimit(str(mat_ref))
    n_ref = best_path[:, 0].max() - best_path[:, 0].min()
    n_tar = best_path[:, 1].max() - best_path[:, 1].min()
    n_samples_mat = len(ref_blocks['TT'])
    n_out = int(n_samples_mat * (n_tar / max(n_ref, 1)))  # target duration -> nb frames
    _, new_tar = resample_dtw_path(best_path, n_out)
    tar_scaled = (new_tar - new_tar.min()) / max(np.ptp(new_tar), 1e-9) * (n_samples_mat - 1)
    ema_indices = np.clip(np.rint(tar_scaled).astype(int), 0, n_samples_mat - 1)

    aligned_blocks = {k: sig[ema_indices, :] for k, sig in ref_blocks.items()}
    np.save(out_dir / "ema_ref_realigned.npy",
            {"ema_blocks": aligned_blocks, "ema_indices": ema_indices,
             "dtw_path": best_path, "ctw_path": ctw_path_arr},
            allow_pickle=True)
    np.save(out_dir / "dtw_path.npy", best_path)
    print(f"[demo_b] reference EMA realigned: {n_samples_mat} -> {n_out} frames @ ~100 Hz")

    # --- quality: per-sensor correlation (ref .mat resampled to 50 Hz vs SPARC)
    # SPARC columns (order TDX,TDY,TBX,TBY,TTX,TTY,LIX,LIY,ULX,ULY,LLX,LLY)
    sparc_col = {'TD': 0, 'TB': 2, 'TT': 4, 'JAW': 6, 'UL': 8, 'LL': 10}  # JAW ≈ LI
    fig, axes = plt.subplots(6, 2, figsize=(12, 10), sharex=True)
    print("[demo_b] per-sensor correlations (ref vs SPARC, x/y):")
    for i, sensor in enumerate(USC_EMA_SENSORS):
        sig = ref_blocks[sensor]
        step = max(channel_dict[sensor]['srate'] / 50.0, 1)  # ~100 -> 50 Hz
        sig50 = sig[::int(round(step))][:len(ref_ema)]
        for j, xy in enumerate(("x", "y")):
            ax = axes[i, j]
            n = min(len(sig50), len(ref_ema))
            col = sparc_col[sensor] + j
            c = np.corrcoef(sig50[:n, j], ref_ema[:n, col])[0, 1]
            ax.plot(sig50[:n, j], lw=0.8, label=f"ref .mat ({xy})")
            ax.plot(ref_ema[:n, col], lw=0.8, alpha=0.8, label="SPARC")
            ax.set_title(f"{sensor}-{xy}  r={c:.2f}", fontsize=9)
            ax.grid(alpha=0.3)
            if i == 0 and j == 0:
                ax.legend(fontsize=8)
            print(f"    {sensor}-{xy}: r = {c:+.2f}")
    fig.suptitle(f"DTW/CTW demo — reference EMA (200 Hz) vs SPARC (50 Hz), "
                 f"sentence {mat_ref.stem}")
    fig.tight_layout()
    fig.savefig(out_dir / "figure_dtw_ctw.png", dpi=120)
    print(f"[demo_b] outputs: {out_dir}")


def _menu_or_args():
    """Menu mode (no CLI argument): pick the three inputs + output folder."""
    if _args.tests or _args.ref_wav or _args.tar_wav or _args.mat:
        main(ref_wav=_args.ref_wav, tar_wav=_args.tar_wav,
             mat_ref=_args.mat, out_dir=_args.out_dir)
        return
    if _args.out_dir:  # output dir alone does not define a sentence
        sys.exit("demo_b: --out-dir requires --ref-wav/--tar-wav/--mat "
                 "(or run with --tests)")
    from usc_tools import gui
    ref_wav = gui.pick_file_or_exit("EMA-session wav (reference)", kind="wav")
    tar_wav = gui.pick_file_or_exit("MRI-session wav (target)", kind="wav")
    mat_ref = gui.pick_file_or_exit("Measured EMA .mat (reference)", kind="mat")
    out_dir = gui.pick_directory("Output folder (Cancel = outputs/demo_b)")
    main(ref_wav, tar_wav, mat_ref, out_dir)


if __name__ == "__main__":
    _menu_or_args()
