# -*- coding: utf-8 -*-
"""EMA receptive fields -> articulatory contours (study/prototype).

Method studied to "catch up" the tongue back, the lips and the jaw from the
coil pellets, without discontinuities (see Kim et al. 2014,
JASA EL115 - co-recorded EMA/rtMRI; their Discussion calls for
reconstructing the lingual contour from the sensors, cf. Qin et al.):

  1. each structure (tongue, lips, jaw) is a parametric contour
     (control points) whose rest shape is an anatomical template;
  2. each pellet q has a gaussian RECEPTIVE FIELD on the contour:
     the displacement of a contour point is the weighted sum of the
     pellet displacements (relative to their rest positions);
     the tongue back (beyond TD) is therefore driven by the TD/TB fields,
     the lips by UL/LL, the jaw by JAW - smooth interpolation and
     extrapolation, no spatial discontinuity;
  3. EDGES: the contour endpoints (anatomical tip ~ TT + 5 mm forward - the
     pellet sits ~5 mm behind, cf. paper - and posterior anchors) are fixed
     or low-prior;
  4. KALMAN FILTERING (constant velocity, per coordinate) on the
     pellet trajectories before reconstruction: removes high-frequency
     noise and guarantees temporal continuity.

This script produces a demonstration figure (mean MRI frame + reconstructed
contours + pellets) and regularity metrics (inter-frame jumps, jerk)
before/after filtering.

Usage:
    python realign/ema_fields.py [--mat tests/usctimit_ema_f1_001_005.mat]
                                  [--avi tests/usctimit_mri_f1_001_005.avi]
"""
import sys
import argparse
from pathlib import Path

import numpy as np
import scipy.io
import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.usc import find_ffmpeg  # noqa: F401  (ffmpeg resolution if needed)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT_DIR = Path(__file__).resolve().parents[1] / "outputs" / "ema_fields"

# Default values (reusable constants for other scripts)
KALMAN_Q = 30.0        # process noise (mm/s^2)
SENSOR_NOISE = 0.3     # pellet measurement noise (mm)


# --------------------------------------------------------------- loading
def load_coils(mat_path):
    mat = scipy.io.loadmat(mat_path, squeeze_me=True, struct_as_record=False)
    st = mat[[k for k in mat if not k.startswith("__")][0]]
    coils, srate = {}, None
    for i in range(len(st)):
        name = str(st[i].NAME)
        if name != "AUDIO":
            srate = float(st[i].SRATE)
            coils[name] = np.array(st[i].SIGNAL)[:, :2].astype(float)
    # Edge NaNs: interpolation
    for k, sig in coils.items():
        for c in range(2):
            col = sig[:, c]
            nan = np.isnan(col)
            if nan.any() and (~nan).sum() > 1:
                col[nan] = np.interp(np.flatnonzero(nan), np.flatnonzero(~nan), col[~nan])
            sig[:, c] = col
    return coils, srate


def mean_mri_frame(avi_path, mirror=True):
    cap = cv2.VideoCapture(str(avi_path))
    acc, n = None, 0
    while True:
        ret, f = cap.read()
        if not ret:
            break
        if mirror:
            f = cv2.flip(f, 1)
        acc = f.astype(np.float32) if acc is None else acc + f
        n += 1
    cap.release()
    return (acc / n).astype(np.uint8)


# --------------------------------------------------------------- Kalman 1D
def kalman_1d(x, dt, q_acc, r_meas):
    """Constant-velocity Kalman filter on a 1D signal (positions)."""
    F = np.array([[1.0, dt], [0.0, 1.0]])
    H = np.array([[1.0, 0.0]])
    Q = q_acc * np.array([[dt ** 3 / 3, dt ** 2 / 2], [dt ** 2 / 2, dt]])
    R = np.array([[r_meas ** 2]])
    P = np.eye(2) * 10.0
    s = np.array([x[0], 0.0])
    out = np.empty_like(x)
    for i, z in enumerate(x):
        # prediction
        s = F @ s
        P = F @ P @ F.T + Q
        # gain
        S = H @ P @ H.T + R
        K = (P @ H.T) @ np.linalg.inv(S)
        # correction
        innov = z - (H @ s)[0]
        s = s + (K * innov).ravel()
        P = (np.eye(2) - K @ H) @ P
        out[i] = s[0]
    return out


def kalman_coils(coils, srate, q_acc, r_meas):
    dt = 1.0 / srate
    return {k: np.column_stack([kalman_1d(v[:, 0], dt, q_acc, r_meas),
                                kalman_1d(v[:, 1], dt, q_acc, r_meas)])
            for k, v in coils.items()}


# ------------------------------------------------- receptive-field contours
def receptive_field_contour(coils, rest):
    """Reconstructs the contours (mm, EMA frame) via receptive fields.

    coils: {name: (N,2)} trajectories; rest: {name: (2,)} rest positions.
    Returns {structure: (N, K, 2)} - K points per contour, for each frame.
    """
    N = len(next(iter(coils.values())))

    def displacement(qname):
        return coils[qname] - rest[qname]           # (N,2)

    def build(template, weights):
        """template: (K,2) rest; weights: (K, Q) receptive fields (normalized)."""
        K = len(template)
        disp = np.zeros((N, K, 2))
        for qi, qname in enumerate(weights["coils"]):
            d = displacement(qname)                  # (N,2)
            w = weights["w"][:, qi]                  # (K,)
            disp += np.einsum("k,nf->nkf", w, d)
        return template[None, :, :] + disp

    # --- TONGUE: back template (anatomical tip -> root), mm, x+=front, y+=up
    TT, TB, TD = rest["TT"], rest["TB"], rest["TD"]
    tongue_t = np.array([
        TT + np.array([5.0, -1.0]),        # anatomical tip (pellet ~5 mm behind, cf. Kim 2014)
        TT,
        (TT + TB) / 2,
        TB,
        (TB + TD) / 2,
        TD,
        TD + np.array([-16.0, 6.0]),       # back/root pulled toward the pharyngeal wall (weak anchor)
    ])
    idx = {"TT": 0, "TB": 2, "TD": 4}      # center of each pellet field on the template
    tongue_w = np.zeros((len(tongue_t), 3))
    for qi, q in enumerate(("TT", "TB", "TD")):
        for k in range(len(tongue_t)):
            tongue_w[k, qi] = np.exp(-((k - idx[q]) ** 2) / (2 * 1.1 ** 2))
    tongue_w /= tongue_w.sum(axis=1, keepdims=True)
    # weak anchor on the root: damp the field by 50% on the last point
    tongue_w[-1] *= 0.5
    tongue_w[-1] /= tongue_w[-1].sum()

    # --- LIPS: upper outer edge -> UL -> LL -> lower edge
    UL, LL = rest["UL"], rest["LL"]
    lips_t = np.array([
        UL + np.array([-2.0, 2.0]), UL, (UL + LL) / 2, LL, LL + np.array([-2.0, -2.0]),
    ])
    lips_w = np.zeros((len(lips_t), 2))
    for qi, q in enumerate(("UL", "LL")):
        for k in range(len(lips_t)):
            lips_w[k, qi] = np.exp(-((k - (1 if q == "UL" else 3)) ** 2) / (2 * 0.9 ** 2))
    lips_w /= lips_w.sum(axis=1, keepdims=True)

    # --- JAW: chin tip (JAW) toward the posterior anchor (fixed)
    JAW = rest["JAW"]
    jaw_t = np.array([
        JAW,
        JAW + np.array([-25.0, 0.0]),     # posterior anchor (fixed anchor: weight 0)
    ])
    jaw_w = np.zeros((len(jaw_t), 1))
    jaw_w[0, 0] = 1.0
    jaw_w[1, 0] = 0.0                     # anchor: the posterior bound does not move

    return {
        "tongue": build(tongue_t, {"coils": ("TT", "TB", "TD"), "w": tongue_w}),
        "lips": build(lips_t, {"coils": ("UL", "LL"), "w": lips_w}),
        "jaw": build(jaw_t, {"coils": ("JAW",), "w": jaw_w}),
    }


# --------------------------------------------------------------- rigid mm -> panel map
def rigid_map(coils_rest, panel_ref_points):
    """Rigid similarity (physical scale + translation, no rotation: the
    EMA and mirrored-image frames are already orientation-aligned) mm -> panel.

    Scale: USC-TIMIT MRI resolution 2.9 mm/px native, 600 px panel for 68 native
    px -> k = (600/68)/2.9 px/mm (cf. Kim et al. 2014: the scale is known).
    Translation: least squares on the pellets toward their reference positions
    (plot2irm recipe) to anchor the demo on the current visuals;
    in production it would be estimated from the palatal trace (paper).
    """
    k = (600.0 / 68.0) / 2.9     # ~3.04 px/mm - to compare with the hand-tuned 2.5-3.5
    names = ("TT", "TD", "TB", "JAW", "UL", "LL")
    src = np.array([coils_rest[n] for n in names])            # (Q, 2)
    dst = np.array([panel_ref_points[n] for n in names])      # (Q, 2)
    # px = b + k*x ; py = c - k*y  (horizontal mirror: front -> right)
    b = float(np.mean(dst[:, 0] - k * src[:, 0]))
    c = float(np.mean(dst[:, 1] + k * src[:, 1]))
    return lambda x, y: (b + k * x, c - k * y), k


# --------------------------------------------------------------- metrics
def smoothness_metrics(traj):
    """traj: (N, K, 2). Returns (max inter-frame jump, RMS jerk) in mm."""
    step = np.linalg.norm(np.diff(traj, axis=0), axis=2)      # (N-1, K)
    jerk = np.diff(traj, n=3, axis=0)
    return step.max(), np.sqrt((jerk ** 2).mean())


# --------------------------------------------------------------- demonstration
def main():
    import argparse
    _p = argparse.ArgumentParser(description="EMA receptive fields -> contours (prototype).")
    _p.add_argument("--mat", default=str(Path(__file__).resolve().parents[1] / "tests" / "usctimit_ema_f1_001_005.mat"))
    _p.add_argument("--avi", default=str(Path(__file__).resolve().parents[1] / "tests" / "usctimit_mri_f1_001_005.avi"))
    _p.add_argument("--kalman-q", type=float, default=KALMAN_Q)
    _p.add_argument("--sensor-noise", type=float, default=SENSOR_NOISE)
    args, _ = _p.parse_known_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    coils, srate = load_coils(args.mat)
    print(f"[in ] {len(coils)} sensors @ {srate:.2f} Hz, {len(coils['TT'])} frames")

    # rest = sentence average (can be replaced by a rest pose)
    rest = {k: v.mean(axis=0) for k, v in coils.items()}

    # raw vs kalman contours
    contours_raw = receptive_field_contour(coils, rest)
    coils_k = kalman_coils(coils, srate, args.kalman_q, args.sensor_noise)
    contours_k = receptive_field_contour(coils_k, rest)

    for name in ("tongue", "lips", "jaw"):
        s0, j0 = smoothness_metrics(contours_raw[name])
        s1, j1 = smoothness_metrics(contours_k[name])
        print(f"[met] {name:6s} max jump {s0:5.2f} -> {s1:5.2f} mm/frame; "
              f"RMS jerk {j0:8.3f} -> {j1:8.3f} mm/frame^3")

    # mean MRI frame + rigid map anchored on the current recipe
    frame = mean_mri_frame(args.avi)
    from video_ema_irm import RECIPE_JAWLIP, RECIPE_TONGUE, LEFT_PANEL_W  # recipe (same folder)
    panel_ref = {}
    for n, rec in (("TT", RECIPE_TONGUE), ("TD", RECIPE_TONGUE), ("TB", RECIPE_TONGUE),
                   ("JAW", RECIPE_JAWLIP), ("UL", RECIPE_JAWLIP), ("LL", RECIPE_JAWLIP)):
        panel_ref[n] = np.array([rec["ox"] - LEFT_PANEL_W + rec["sx"] * rest[n][0],
                                 rec["oy"] + rec["sy"] * rest[n][1]])
    mmap, k = rigid_map(rest, panel_ref)
    print(f"[map] rigid physical scale: {k:.2f} px/mm "
          f"(manual plot2irm recipes: {RECIPE_TONGUE['sx']} / {RECIPE_JAWLIP['sx']})")

    # figure: rest, 3 instants (open / closed vowel / middle) with kalman contours
    N = len(coils["TT"])
    frames_sel = [int(N * f) for f in (0.25, 0.5, 0.75)]
    fig, axes = plt.subplots(1, len(frames_sel) + 1, figsize=(5 * (len(frames_sel) + 1), 5))
    axes[0].imshow(frame, cmap="gray")
    axes[0].set_title("Mean MRI + contours (rest)")
    styles = {"tongue": ("r", "-"), "lips": ("m", "-"), "jaw": ("c", "-")}

    def draw(ax, t_idx, title):
        ax.imshow(frame, cmap="gray")
        for struct, (col, ls) in styles.items():
            pts = contours_k[struct][t_idx]
            px = [mmap(x, y) for x, y in pts]
            ax.plot([p[0] for p in px], [p[1] for p in px], ls, color=col, lw=2,
                    label=struct if t_idx == frames_sel[0] else "")
            # rest template in dashed lines (first subplot only)
        for n in coils:
            x, y = mmap(*coils_k[n][t_idx])
            ax.plot(x, y, "o", color="yellow", mec="k", ms=5)
        ax.set_title(title)
        ax.set_xlim(0, 600)
        ax.set_ylim(600, 0)

    # rest panel
    axes[0].imshow(frame, cmap="gray")
    for struct, (col, _) in styles.items():
        pts = receptive_field_contour({k2: np.array([v]) for k2, v in rest.items()}, rest)[struct][0]
        px = [mmap(x, y) for x, y in pts]
        axes[0].plot([p[0] for p in px], [p[1] for p in px], "--", color=col, lw=1.5)
    for i, t in enumerate(frames_sel):
        draw(axes[i + 1], t, f"t = {t / srate:.2f} s (Kalman)")
    axes[1].legend(fontsize=8)
    fig.suptitle("EMA receptive fields -> contours (tongue/lips/jaw) - prototype")
    fig.tight_layout()
    out_png = OUT_DIR / "ema_fields_demo.png"
    fig.savefig(out_png, dpi=110)
    plt.close(fig)
    print(f"[out] {out_png}")

    # save the kalman contours (N, K, 2) for reuse
    np.savez(OUT_DIR / "contours_kalman.npz", **{f"{k}_raw": v for k, v in contours_raw.items()},
             **{k: v for k, v in contours_k.items()}, srate=srate)
    print(f"[out] {OUT_DIR / 'contours_kalman.npz'}")


if __name__ == "__main__":
    main()
