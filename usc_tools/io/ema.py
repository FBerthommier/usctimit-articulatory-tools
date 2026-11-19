# -*- coding: utf-8 -*-
"""Importable USC-TIMIT .mat/.trans readers.

Extracted from usc_tools/render/video_ema_irm.py (operation 2 restructure):
per-channel loading with NaN interpolation + Butterworth low-pass, and
frame-wise phoneme labels from the .trans CSV timeline.
"""
from __future__ import annotations

import csv

import numpy as np
import scipy.io
from scipy.signal import butter, filtfilt


def load_usctimit_channels(mat_path, cutoff=8.0):
    """Read a USC-TIMIT .mat -> ({sensor: (N, 2) mm}, srate).

    Sentence-edge NaNs are interpolated per column, then each track is
    low-pass filtered (Butterworth order 2, zero-phase).
    """
    mat = scipy.io.loadmat(mat_path, squeeze_me=True, struct_as_record=False)
    ema_key = [k for k in mat.keys() if not k.startswith("__")][0]
    st = mat[ema_key]
    channel_dict, srate = {}, None
    for i in range(len(st)):
        name = str(st[i].NAME)
        if name != 'AUDIO':
            srate = float(st[i].SRATE)
            sig = np.array(st[i].SIGNAL)[:, :2].astype(float)
            # Sentence-edge NaNs: per-column interpolation (cf.
            # interpolate_nans from the original pipeline) then filtering
            for c in range(sig.shape[1]):
                col = sig[:, c]
                nan = np.isnan(col)
                if nan.any() and (~nan).sum() > 1:
                    col[nan] = np.interp(np.flatnonzero(nan),
                                         np.flatnonzero(~nan), col[~nan])
                elif nan.all():
                    col[:] = 0.0
                sig[:, c] = col
            b, a = butter(2, cutoff / (srate / 2), btype='low')
            sig = filtfilt(b, a, sig, axis=0)
            channel_dict[name] = sig
    return channel_dict, srate


def extract_phoneme_labels_per_frame(trans_path, n_frames, srate):
    """Phoneme label per frame from a .trans CSV (start, end, phone)."""
    labels = [''] * n_frames
    with open(trans_path, 'r') as f:
        for row in csv.reader(f):
            if len(row) < 3:
                continue
            try:
                s, e = int(float(row[0]) * srate), min(int(float(row[1]) * srate), n_frames)
                for i in range(s, e):
                    labels[i] = row[2].strip()
            except ValueError:
                continue
    return labels
