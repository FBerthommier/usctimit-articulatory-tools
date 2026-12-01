# -*- coding: utf-8 -*-
"""Console pipeline: per-sentence inversion + DTW/CTW realignment.

Entry points extracted from the validated batch pipelines
(``batch_dtw2ema`` / ``batch_ctw2ema``): ``Console.invert`` reproduces
``usc_tools/inversion/api.py::sparc_inversion`` with models loaded once
per session, and ``Console.align`` reproduces the batch per-pair warping
of the measured .mat (same numerics, same output paths, same pickled
format — see docs/CONSOLE_DESIGN.md §6). torch is imported lazily: with
warm inversion caches the whole chain runs torch-free.
"""
from __future__ import annotations

import datetime
import sys
from pathlib import Path

import numpy as np
import scipy.io

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.usc import (linear_model_path, outputs_dir,  # noqa: E402
                        usc_dir, usc_timit_root)

SESSIONS = ("ema", "mri")


def parse_stem(token: str) -> tuple[str, str | None]:
    """'001_005' -> ('001_005', None); '001_005:3' -> ('001_005', '3').

    The optional :k index (1..5, sentence inside the file) is a display
    label only — processing is always per file.
    """
    token = token.strip()
    if ":" in token:
        stem, label = token.split(":", 1)
        return stem, (label or None)
    return token, None


def read_ema_file_usctimit(filepath):
    """USC-TIMIT .mat -> ({sensor: (N, 2)}, channel_dict) [batch port]."""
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
    return ({k: channel_dict[k]['signal'][:, :2] for k in
             ('TT', 'TD', 'TB', 'JAW', 'UL', 'LL') if k in channel_dict},
            channel_dict)


def save_ema_npy(filepath, ema_blocks, metadata=None):
    """Aligned-EMA pickle at the exact batch format [batch port]."""
    save_data = {
        'ema_blocks': ema_blocks,
        'metadata': metadata if metadata is not None else {},
        'sensor_order': ['TT', 'TD', 'TB', 'JAW', 'UL', 'LL'],
        'format_version': '1.0',
        'timestamp': np.datetime64('now'),
    }
    np.save(filepath, save_data, allow_pickle=True)


def resample_dtw_path(dtw_path, n_samples):
    """Arc-length resampling of a warping path [batch port]."""
    pts = np.asarray(dtw_path, dtype=float)
    if len(pts) < 2:
        return (np.full(n_samples, pts[0, 0]),
                np.full(n_samples, pts[0, 1]))
    diffs = np.sqrt(np.diff(pts[:, 0]) ** 2 + np.diff(pts[:, 1]) ** 2)
    cum = np.concatenate(([0.0], np.cumsum(diffs)))
    total = cum[-1]
    if total == 0:
        return (np.full(n_samples, pts[0, 0]),
                np.full(n_samples, pts[0, 1]))
    t = cum / total
    t_new = np.linspace(0.0, 1.0, n_samples)
    from scipy.interpolate import interp1d
    f_ref = interp1d(t, pts[:, 0], kind='linear', bounds_error=False,
                     fill_value=(pts[0, 0], pts[-1, 0]))
    f_tar = interp1d(t, pts[:, 1], kind='linear', bounds_error=False,
                     fill_value=(pts[0, 1], pts[-1, 1]))
    return f_ref(t_new), f_tar(t_new)


def ctw_path_pair(ref_ema, tar_ema):
    """CTW path reversed (tar, ref) — batch_ctw2ema.best_dtw_iterative."""
    from tslearn.metrics import ctw_path
    result = ctw_path(ref_ema, tar_ema)
    path = result[0] if isinstance(result, tuple) else result
    path = path.path_ if hasattr(path, "path_") else path
    idx_ref, idx_tar = zip(*list(path))
    return np.array([idx_tar, idx_ref]).T


def dtw_best_path(ref_ema, tar_ema):
    """Best univariate-DTW path (per-channel scan) — batch_dtw2ema."""
    from dtw import dtw as dtw_align
    best_corr, best_path = -np.inf, None
    for d in range(ref_ema.shape[1]):
        alignment = dtw_align(ref_ema[:, d].reshape(-1, 1),
                              tar_ema[:, d].reshape(-1, 1),
                              dist_method="euclidean")
        idx_ref = np.asarray(alignment.index1)
        idx_tar = np.asarray(alignment.index2)
        aligned = np.zeros_like(ref_ema)
        for dd in range(ref_ema.shape[1]):
            aligned[:, dd] = np.interp(np.arange(len(ref_ema)),
                                        idx_ref, tar_ema[idx_tar, dd])
        corr = np.nanmean([np.corrcoef(ref_ema[:, dd], aligned[:, dd])[0, 1]
                           for dd in range(ref_ema.shape[1])])
        if corr > best_corr:
            best_corr, best_path = corr, np.stack([idx_ref, idx_tar], axis=1)
    # reversed (tar, ref) like the batch (return_path=True branch)
    return np.stack([best_path[:, 1], best_path[:, 0]], axis=1)


def apply_path_to_mat(path, mat_file):
    """Warp the measured .mat along the path — batch loop body [port].

    path columns: (idx_tar, idx_ref) as returned by the path builders.
    Returns (aligned_blocks, ema_indices, n_mat, n_out).
    """
    blocks, _ = read_ema_file_usctimit(str(mat_file))
    ref, tar = path[:, 0], path[:, 1]
    duration_ref = ref.max() - ref.min()
    duration_tar = tar.max() - tar.min()
    ratio = duration_ref / duration_tar
    n_samples_mat = len(next(iter(blocks.values())))
    n_out = int(n_samples_mat * ratio)
    _, new_tar = resample_dtw_path(path, n_out)
    span = np.ptp(new_tar)
    tar_scaled = (np.zeros_like(new_tar) if span == 0 else
                  (new_tar - new_tar.min()) / span * (n_samples_mat - 1))
    ema_indices = np.clip(np.rint(tar_scaled).astype(int), 0,
                          n_samples_mat - 1)
    aligned = {k: sig[ema_indices, :] for k, sig in blocks.items()}
    return aligned, ema_indices, n_samples_mat, n_out


class Console:
    """One speaker, one corpus root, SPARC models loaded at most once."""

    def __init__(self, speaker="F1", usc_root=None, outputs_root=None,
                 device="cpu"):
        self.speaker = speaker.upper()
        self.root = usc_timit_root(usc_root)
        self.outputs = outputs_dir(outputs_root)
        self.device = device
        self.cache_dir = self.outputs / "console" / "cache"
        self.log_path = self.outputs / "console" / "log.md"
        self._fx = None
        self._inv = None
        self.history = []  # (time, event) for report()

    # ------------------------------------------------------------ corpus
    def dirs(self):
        spk = self.speaker
        return {
            "ema_wav": usc_dir("ema_wav", spk, root=self.root),
            "mri_wav": usc_dir("mri_wav", spk, root=self.root),
            "mat": usc_dir("mat", spk, root=self.root),
        }

    def corpus_mounted(self) -> bool:
        return all(d.parent.exists() for d in self.dirs().values())

    def stems(self):
        """Sentence-file stems available in the corpus (sorted)."""
        ema_wav = self.dirs()["ema_wav"]
        if not ema_wav.is_dir():
            return []
        # usctimit_ema_f1_001_005 -> 001_005 (last two components)
        return sorted("_".join(p.stem.split("_")[-2:])
                      for p in ema_wav.glob("usctimit_ema_*.wav"))

    def files(self, stem):
        spk = self.speaker.lower()
        out = {
            "ema_wav": self.dirs()["ema_wav"] / f"usctimit_ema_{spk}_{stem}.wav",
            "mri_wav": self.dirs()["mri_wav"] / f"usctimit_mri_{spk}_{stem}.wav",
            "mat": self.dirs()["mat"] / f"usctimit_ema_{spk}_{stem}.mat",
        }
        missing = [str(p) for p in out.values() if not p.exists()]
        if missing:
            raise FileNotFoundError(
                f"no files for stem {stem!r}: missing {missing}")
        return out

    # ------------------------------------------------------------- models
    def load_models(self):
        """Load SPARC once per session (WavLM + linear inversion)."""
        if self._fx is not None:
            return
        if not (linear_model_path().exists()):
            raise FileNotFoundError(
                "SPARC checkpoints not found — see models/README.md")
        from common.usc import add_repo_to_path
        add_repo_to_path()
        from sparc.src_extractor import SourceExtractor
        from sparc.inversion import Inversion
        print("[console] loading SPARC models (once per session) ...")
        self._fx = SourceExtractor(device=self.device)
        self._inv = Inversion(linear_model_path=str(linear_model_path()),
                              device=self.device)
        self.history.append((datetime.datetime.now(), "models loaded"))

    def _invert_one(self, wav: Path, cache: Path) -> np.ndarray:
        """api.sparc_inversion numerics with the session-shared models."""
        if cache.exists():
            try:
                return np.load(cache)
            except Exception:
                # unreadable cache (truncated/corrupt): drop it, re-invert
                print(f"[console] cache unreadable, re-inverting: {cache.name}")
                cache.unlink(missing_ok=True)
        self.load_models()
        feats = self._fx([str(wav)])
        ema = self._inv._extract_ema(wavs=feats.get("wav"),
                                     outputs=feats).get("ema")
        ema = ema[0] if ema.ndim == 3 else ema
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache, ema)
        return ema

    # ----------------------------------------------------------- actions
    def invert(self, stem, sessions=SESSIONS):
        """SPARC inversion of one stem's sessions -> {session: (L, 12)}."""
        files = self.files(stem)
        out = {}
        for session in sessions:
            out[session] = self._invert_one(
                files[f"{session}_wav"],
                self.cache_dir / f"{self.speaker.lower()}_{session}_{stem}.npy")
        self.log(f"invert {self.speaker} {stem} -> "
                 f"{', '.join(f'{s} {out[s].shape}' for s in out)}")
        return out

    def align(self, stem, method="ctw", apply_to=("ema",)):
        """Warping path between the two estimations, applied to the .mat."""
        if "video" in apply_to:
            raise NotImplementedError(
                "--apply video is not implemented in the MVP — see "
                "docs/CONSOLE_DESIGN.md §7 (roadmap)")
        if method not in ("ctw", "dtw"):
            raise ValueError(f"unknown method {method!r} (ctw | dtw)")
        estim = self.invert(stem)
        ref_ema, tar_ema = estim["ema"], estim["mri"]
        path = (ctw_path_pair(ref_ema, tar_ema) if method == "ctw"
                else dtw_best_path(ref_ema, tar_ema))
        aligned, ema_indices, n_mat, n_out = apply_path_to_mat(
            path, self.files(stem)["mat"])
        # same output paths as the batches (outputs/video/<spk>[ctw]/EMA/)
        sub = f"{self.speaker}ctw" if method == "ctw" else self.speaker
        out_file = (self.outputs / "video" / sub / "EMA" /
                    f"usctimit_ema_{self.speaker.lower()}_{stem}.npy")
        out_file.parent.mkdir(parents=True, exist_ok=True)
        save_ema_npy(str(out_file), aligned, metadata={
            'original_file': str(self.files(stem)["mat"]),
            'ema_indices_shape': ema_indices.shape,
            'processing_date': np.datetime64('now'),
            'method': method,
            'console': True,
        })
        print(f"[console] aligned EMA ({method}): {n_mat} -> {n_out} frames "
              f"-> {out_file}")
        self.log(f"align {self.speaker} {stem} method={method} "
                 f"({n_mat} -> {n_out} frames) -> {out_file.name}")
        self.history.append((datetime.datetime.now(),
                             f"align {stem} [{method}] {n_mat}->{n_out}"))
        return {"path": path, "ema_indices": ema_indices, "out": out_file,
                "n_in": n_mat, "n_out": n_out, "blocks": aligned}

    def diag(self, stem):
        """Inter-session offset + correlations (usc_tools.align.ctw)."""
        from usc_tools.align.ctw import ctw_ref_to_tar, test_alignment
        estim = self.invert(stem)
        ref2tar = ctw_ref_to_tar(estim["ema"], estim["mri"])
        mean_abs_r = test_alignment(estim["ema"], estim["mri"], ref2tar)
        self.log(f"diag {self.speaker} {stem} mean|r|={mean_abs_r:.3f}")
        return mean_abs_r

    # -------------------------------------------------------------- misc
    def log(self, event: str):
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        stamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self.log_path.open("a", encoding="utf-8") as fh:
            fh.write(f"- {stamp} — {event}\n")

    def cache_list(self):
        if not self.cache_dir.is_dir():
            return []
        return sorted(self.cache_dir.glob("*.npy"))

    def cache_clear(self):
        removed = 0
        for cache in self.cache_list():
            cache.unlink()
            removed += 1
        self.log(f"cache clear ({removed} file(s))")
        return removed

    def report(self) -> str:
        lines = ["# Console session report",
                 f"- speaker: {self.speaker}",
                 f"- corpus root: {self.root}",
                 f"- cache files: {len(self.cache_list())}",
                 f"- events: {len(self.history)}"]
        lines += [f"  - {stamp:%H:%M:%S} {event}"
                  for stamp, event in self.history]
        return "\n".join(lines)


# ------------------------------------------------- module-level shortcuts
def invert_sentence(speaker, stem, session=SESSIONS, **kwargs):
    """Per-sentence inversion shortcut (see docs/CONSOLE_DESIGN.md)."""
    return Console(speaker, **kwargs).invert(stem, sessions=session)


def align_sentence(speaker, stem, method="ctw", apply_to=("ema",), **kwargs):
    """Per-sentence realignment shortcut (numerics = batch pipelines)."""
    return Console(speaker, **kwargs).align(stem, method=method,
                                            apply_to=apply_to)
