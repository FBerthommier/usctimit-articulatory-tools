# -*- coding: utf-8 -*-
"""End-to-end test of the align core: DTW (dtw-python) and CTW (tslearn)
between the committed SPARC fixtures (EMA session vs MRI session, F1 001_005).

Reference values measured on the validated pipeline (2026-11-19):
DTW post-warp mean |r| = 0.805 ; CTW path 1105 points (monotone)."""
import numpy as np

from conftest import FIX_REF, FIX_TAR


def _norm(x):
    return (x - x.mean(0)) / (x.std(0) + 1e-12)


def _load():
    ref = np.load(FIX_REF)
    tar = np.load(FIX_TAR)
    assert ref.shape[1] == tar.shape[1] == 12
    return ref, tar


def test_dtw_path_monotone_and_correlation():
    """DTW path is monotone on both axes; warping the MRI session onto the
    EMA timeline yields mean |r| > 0.5 across the 12 channels (ref 0.805)."""
    from dtw import dtw

    ref, tar = _load()
    alignment = dtw(_norm(ref), _norm(tar))
    i1 = np.asarray(alignment.index1)
    i2 = np.asarray(alignment.index2)
    assert np.all(np.diff(i1) >= 0) and np.all(np.diff(i2) >= 0), "non-monotone path"
    assert len(i1) >= max(len(ref), len(tar))

    # reconstruct tar warped frame-by-frame onto the ref timeline
    L = len(ref)
    warped = np.full((L, ref.shape[1]), np.nan)
    for i in np.unique(i1):
        warped[i] = tar[i2[i1 == i]].mean(0)
    for c in range(ref.shape[1]):
        m = ~np.isnan(warped[:, c])
        warped[:, c] = np.interp(np.arange(L), np.flatnonzero(m), warped[m, c])

    r = [abs(np.corrcoef(ref[:, c], warped[:, c])[0, 1]) for c in range(12)]
    mean_r = float(np.mean(r))
    assert mean_r > 0.5, f"post-alignment mean |r| = {mean_r:.3f} (threshold 0.5)"


def test_ctw_path_length_and_monotonicity():
    """CTW path is monotone and longer than both inputs (ref: 1105 pts)."""
    from tslearn.metrics import ctw_path

    ref, tar = _load()
    path = np.asarray(ctw_path(_norm(ref), _norm(tar))[0])
    assert np.all(np.diff(path[:, 0]) >= 0) and np.all(np.diff(path[:, 1]) >= 0), \
        "non-monotone CTW path"
    assert len(path) > max(len(ref), len(tar)), \
        f"CTW path {len(path)} pts not longer than max({len(ref)}, {len(tar)})"
