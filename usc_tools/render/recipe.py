# -*- coding: utf-8 -*-
"""EMA-on-MRI dot placement recipe + head registration (render building blocks).

Extracted from usc_tools/render/video_ema_irm.py (operation 2 restructure).

Original recipe for mapping the EMA pellets onto the MRI (found in the
historical plot2irm4/5.py, calibrated for the 1400x600 composites: 800x600
figure + 600x600 MRI horizontally mirrored in x in [800, 1400]):
``x_px = x_e*sx + ox ; y_px = y_e*sy + oy`` (absolute offsets of the
1400x600 composite; here we draw in the MRI panel only -> ox - 800).
"""
from __future__ import annotations

import json

import cv2
import numpy as np
from sklearn.decomposition import PCA

RECIPE_TONGUE = {"sx": 3.5, "sy": -2.70, "ox": 1220, "oy": 103}   # TT, TD, TB
RECIPE_JAWLIP = {"sx": 2.5, "sy": -2.5, "ox": 1200, "oy": 100}    # JAW, UL, LL
LEFT_PANEL_W = 800   # width of the matplotlib figure (left panel)

SENSOR_NAMES = ['TT', 'TD', 'TB', 'JAW', 'UL', 'LL']
COLORS_BGR = [(0, 0, 255), (0, 255, 0), (255, 0, 0),
              (0, 255, 255), (255, 0, 255), (255, 255, 0)]  # SENSOR_NAMES order


def load_pca_objects(filename):
    """PCA objects (mean/components/explained_variance) from a JSON file."""
    with open(filename, 'r') as f:
        pca_dict = json.load(f)
    pca_objects = {}
    for param, data in pca_dict.items():
        pca = PCA(n_components=2)
        pca.mean_ = np.array(data['mean'])
        pca.components_ = np.array(data['components'])
        pca.explained_variance_ = np.array(data['explained_variance'])
        pca_objects[param] = pca
    return pca_objects


def transform_with_pca(pca_obj, point, k=2):
    """Project a point onto its PCA ellipse (angle phase, radius k*sigma)."""
    point = np.asarray(point)
    centered = point - pca_obj.mean_
    proj = pca_obj.components_ @ centered
    phase = np.arctan2(proj[1], proj[0])
    u = np.array([np.cos(phase), np.sin(phase)])
    scaled_u = u * np.sqrt(pca_obj.explained_variance_) * k
    return pca_obj.components_.T @ scaled_u + pca_obj.mean_


def estimate_head_shift(frames, ref_frames):
    """Head translation in the frame (sequence vs reference), in panel px.

    Phase correlation between mean frames (mirrored, as displayed).
    The head does not occupy exactly the same place in the frame across
    sequences (speaker repositioning): the estimated translation corrects
    the recipe offsets. Returns (dx, dy, confidence).
    """
    def mean_gray(fs):
        acc = None
        for f in fs:
            g = cv2.flip(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), 1)
            acc = g.astype(np.float32) if acc is None else acc + g
        return ((acc / len(fs)) - np.mean(acc / len(fs))).astype(np.float32)

    a, b = mean_gray(ref_frames), mean_gray(frames)
    h, w = a.shape
    win = cv2.createHanningWindow((w, h), cv2.CV_32F)
    (dx, dy), resp = cv2.phaseCorrelate(a, b, win)
    scale = 600.0 / h    # native -> 600 panel
    return dx * scale, dy * scale, float(resp)


def build_ema_to_frame_maps(shift=(0.0, 0.0),
                            dx_tongue=0.0, dy_tongue=0.0,
                            dx_jawlip=0.0, dy_jawlip=0.0):
    """EMA(mm) -> MRI panel pixel maps: plot2irm recipe + head translation.

    shift: (dx, dy) in panel px (automatic registration); the per-group
    manual fine-tunings (dx_tongue etc.) are added afterwards.
    Returns {sensor_name: (x_mm, y_mm) -> (px, py)}.
    """
    dx, dy = shift
    recs = {
        'tongue': dict(RECIPE_TONGUE, dx=dx + dx_tongue, dy=dy + dy_tongue),
        'jawlip': dict(RECIPE_JAWLIP, dx=dx + dx_jawlip, dy=dy + dy_jawlip),
    }

    def make(rec):
        ox = rec["ox"] - LEFT_PANEL_W + rec["dx"]
        oy = rec["oy"] + rec["dy"]
        return lambda x, y: (int(round(x * rec["sx"] + ox)),
                             int(round(y * rec["sy"] + oy)))

    f_tongue = make(recs['tongue'])
    f_jawlip = make(recs['jawlip'])
    return {n: (f_tongue if n in ('TT', 'TD', 'TB') else f_jawlip)
            for n in SENSOR_NAMES}


def draw_ema_on_frame(frame, channel_dict, maps, idx, phoneme,
                      sil_brightness=0.25, normal_brightness=1.0):
    """Draw the 6 sensors (index idx) + phoneme on the MRI frame (already resized).

    During silences (sil/sp labels from the .trans), the color of the pellets
    and their labels is strongly attenuated - pellets never erased
    (cf. plot2irm: sil_brightness/normal_brightness).
    """
    h, w = frame.shape[:2]
    label = (phoneme or "").strip().lower()
    is_silence = any(s in label for s in ('sil', 'sp'))
    brightness = sil_brightness if is_silence else normal_brightness
    for i, n in enumerate(SENSOR_NAMES):
        x_e, y_e = channel_dict[n][idx]
        px, py = maps[n](x_e, y_e)
        px = min(max(px, 2), w - 3)   # safety: pellet always inside the panel
        py = min(max(py, 2), h - 3)
        color = tuple(int(c * brightness) for c in COLORS_BGR[i])
        cv2.circle(frame, (px, py), 6, color, -1)
        # label to the right of the point, bounded within the image (shifted left if near the edge)
        lx = min(max(px + 8, 1), w - 30)
        ly = min(max(py - 6, 12), h - 4)
        cv2.putText(frame, n, (lx, ly), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, color, 1, cv2.LINE_AA)
    if phoneme:
        cv2.putText(frame, f"/{phoneme}/", (10, 26), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (255, 255, 255), 2, cv2.LINE_AA)
    return frame
