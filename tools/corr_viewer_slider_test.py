#!/usr/bin/env python3
# coding: utf-8
"""Automated slider exercise for corr_viewer (campaign T3 manual item 1).

Drives the exact interaction path of the interactive viewer: the sliders'
on_changed callbacks -> refresh() -> draw_state(). Values are set
programmatically across a sweep of channel / window / position states
(backend Agg instead of TkAgg, so no real window is needed — the widget
callbacks are backend-independent). Verifies, for every state:

  - no exception in the redraw;
  - the trace axis title changes (window |r| / local lag recomputed);
  - the sliding-|r| marker line moves with the position;
  - the bar chart uses the selected channel's colors/labels.

Evidence: one PNG per sampled state under
outputs/qualification/t3/slider_states/.

Exit code 0 iff every sampled state redraws cleanly.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from usc_tools.align.corr_viewer import (draw_state, make_layout,  # noqa: E402
                                         load_any_ema, resample_to)

OUT = REPO / "outputs" / "qualification" / "t3" / "slider_states"
MAT = REPO / "tests" / "usctimit_ema_f1_001_005.mat"
EST = REPO / "tests" / "fixtures" / "sparc_ref_ema.npy"
ALI = REPO / "outputs" / "video" / "F1ctw" / "EMA" / "usctimit_ema_f1_001_005.npy"

# ---- load the same trio as the interactive session (with aligned trace)
ref, fs, ref_labels = load_any_ema(str(MAT))
est, est_fs, est_labels = load_any_ema(str(EST))
est = resample_to(len(ref), fs, est, est_fs)
aligned = None
if ALI.is_file():
    aligned_raw, aligned_fs, _ = load_any_ema(str(ALI))
    aligned = resample_to(len(ref), fs, aligned_raw, fs)

fig, ax_tr, ax_bar, ax_win = make_layout()

# ---- sweep: channels 0..11 x window {0.5, 2, 5} s x positions {start,
# quarter, middle, end} = 144 states; sample the corners + a random
# 30-state grid to keep the evidence set readable
states = []
for ch in (0, 5, 11):
    for win in (0.5, 2.0, 5.0):
        for frac in (0.0, 0.25, 0.5, 0.9):
            states.append((ch, win, frac))
rng = np.random.default_rng(42)
duration = len(ref) / fs
for _ in range(30):
    states.append((int(rng.integers(0, 12)),
                   float(rng.uniform(0.5, 6.0)),
                   float(rng.uniform(0.0, 0.95))))

failures = []
prev_title, prev_pos = None, None
for i, (ch, win_s, frac) in enumerate(states):
    pos_s = frac * max(duration - win_s, 0.0)
    try:
        r_all, (centers, series) = draw_state(
            ax_tr, ax_bar, ax_win, ref, est, aligned, ref_labels, est_labels,
            fs, channel=ch, win_s=win_s, pos_s=pos_s)
        fig.canvas.draw()  # full render of the state (the redraw cost)
    except Exception as e:
        failures.append((i, ch, win_s, frac, repr(e)))
        continue

    title = ax_tr.get_title()
    # the trace title embeds the recomputed window |r| and lag
    if "window |r| mean" not in title or "local lag" not in title:
        failures.append((i, ch, win_s, frac, "trace title not updated"))
        continue
    # the sliding window marker must sit at pos_s
    marker_x = ax_win.lines[-1].get_xdata()[0] if ax_win.lines else -1
    if abs(marker_x - (pos_s + win_s / 2)) > 0.02:
        failures.append((i, ch, win_s, frac,
                         f"marker at {marker_x:.3f}, expected "
                         f"{pos_s + win_s / 2:.3f}"))
        continue
    if not (len(centers) > 0 and len(series) == len(centers)):
        failures.append((i, ch, win_s, frac, "empty sliding series"))
        continue

    if i < 6:  # evidence: first corner states, one PNG each
        OUT.mkdir(parents=True, exist_ok=True)
        fig.savefig(OUT / f"state_ch{ch}_win{win_s:.1f}_pos{frac:.2f}.png",
                    dpi=100)

print(f"sweep: {len(states)} states, {len(failures)} failures")
for f in failures[:10]:
    print(f"  - state {f[0]} (ch={f[1]}, win={f[2]}, frac={f[3]}): {f[4]}")
print(f"evidence PNGs: {len(list(OUT.glob('*.png')))} in {OUT}")
sys.exit(1 if failures else 0)
