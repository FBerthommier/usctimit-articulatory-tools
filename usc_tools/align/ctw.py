# -*- coding: utf-8 -*-
"""CTW helpers: inter-session alignment path and quality diagnostics.

Extracted from usc_tools/render/video_ema_irm.py (operation 2 restructure);
ctw_ref_to_tar is the validated variant of
batch_ctw2video.apply_ctw_alignment('source_to_target').
"""
from __future__ import annotations

import numpy as np


def ctw_ref_to_tar(ref_ema, tar_ema):
    """CTW path -> for each ref frame (EMA timeline), (float) index in tar (MRI timeline).

    Mean of the target indices per source frame, then monotone interpolation
    over all the source frames. Output clipped to [0, len(tar) - 1].
    """
    from tslearn.metrics import ctw_path
    result = ctw_path(ref_ema, tar_ema)
    path = result[0] if isinstance(result, tuple) else result
    path = path.path_ if hasattr(path, "path_") else path
    idx_ref, idx_tar = np.asarray(path)[:, 0], np.asarray(path)[:, 1]

    # mean of the j for each i present in the path
    uniq_ref = np.unique(idx_ref)
    mean_tar = np.array([idx_tar[idx_ref == i].mean() for i in uniq_ref])
    # linear interpolation over all the ref frames (extended bounds)
    all_ref = np.arange(ref_ema.shape[0])
    mapped = np.interp(all_ref, uniq_ref, mean_tar)
    return np.clip(mapped, 0, tar_ema.shape[0] - 1)


def test_alignment(ref_ema, tar_ema, ref2tar):
    """Inter-session EMA/MRI offset diagnostics (cf. batch_estimEMA).

    Measures the temporal offset absorbed by the CTW (deviation from the
    identity mapping, shifts at sentence start/end) and the per-channel
    correlations between the EMA reference and the warped MRI target - with
    sign inversion count if r < 0 (SPARC/USC-TIMIT axes opposed), as in the
    original programs. Returns the mean |r| over the 12 channels.
    """
    # MRI trajectory warped onto the EMA timeline
    idx = np.clip(np.rint(ref2tar).astype(int), 0, tar_ema.shape[0] - 1)
    tar_warped = tar_ema[idx]
    L = min(len(ref_ema), len(tar_warped))
    r, t = ref_ema[:L], tar_warped[:L]

    corrs = []
    for c in range(r.shape[1]):
        rc = np.corrcoef(r[:, c], t[:, c])[0, 1]
        corrs.append(rc)
    corrs = np.nan_to_num(np.asarray(corrs), nan=0.0)
    # possible inversion of the negatively correlated channels (axis test)
    n_flipped = int((corrs < 0).sum())
    corrs_abs = np.abs(corrs)

    # absorbed offset: identity = mapping without realignment
    ident = np.arange(len(ref2tar))
    lag_start = ref2tar[0]                      # shift at sentence start
    lag_end = ref2tar[-1] - (len(ref2tar) - 1)  # shift at sentence end
    print(f"[test] inter-session shift absorbed by the CTW: "
          f"start {lag_start:+.0f} fr. ({lag_start/50:+.2f} s), "
          f"end {lag_end:+.0f} fr. ({lag_end/50:+.2f} s), "
          f"mean deviation from no-realignment {np.mean(np.abs(ref2tar - ident)):.1f} fr.")
    print(f"[test] correlations ref EMA vs warped MRI (12 channels, |r|): "
          f"mean {corrs_abs.mean():.3f}, max {corrs_abs.max():.3f}, "
          f"min {corrs_abs.min():.3f} ; inverted channels: {n_flipped}/12")
    return corrs_abs.mean()
