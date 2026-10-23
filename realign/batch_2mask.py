import os
import sys
import cv2
import json
import argparse
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.usc import outputs_dir

_parser = argparse.ArgumentParser(
    description="Applying a mask (and Maeda parameters) to the realigned AVI videos.")
_parser.add_argument("--speaker", default="F1", help="USC-TIMIT speaker")
_parser.add_argument("--outputs-dir", default=None, help="Output directory (default: $OUTPUTS_DIR or <repo>/outputs)")
_parser.add_argument("--limit", type=int, default=1,
                     help="Number of videos to process (None = all)")
_args, _ = _parser.parse_known_args()

# --- CONFIG ---
_here = Path(__file__).resolve().parent
_video_root = outputs_dir(_args.outputs_dir) / "video" / f"{_args.speaker}ctw"
AVI_DIR = _video_root / "AVI"
ARTI_DIR = _video_root / "ARTIP3"
MASK_IMG_PATH = _here / "mask_680x680.png"
PARAM6_JSON = _here / "param6.json"
OUT_DIR = _video_root / "MASK"

FPS_OUT = 25
SIZE = (680, 680)
N = _args.limit  # None = all videos, 1 = only the first
NAMES = ['TT', 'TD', 'TB', 'JAW', 'UL', 'LL']
ALPHA_MASK = 0.5  # mask transparency
# -----------------
os.makedirs(OUT_DIR, exist_ok=True)


def load_mask_image(mask_path):
    """Load and convert the mask into a normalized color image."""
    base = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    if base is None:
        raise FileNotFoundError(mask_path)
    base_color = cv2.cvtColor(base, cv2.COLOR_GRAY2BGR)
    base_color = cv2.normalize(base_color, None, 0, 255, cv2.NORM_MINMAX)
    return base_color


def load_ellipses_from_param6(json_path):
    """Load the elliptical definitions from param6.json."""
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    ellipses = []
    for n in NAMES:
        e = data[n]
        cx, cy = e["center_px_680"]
        ax, ay = e["axes_px_680"]
        ang = e["angle_deg"]
        ellipses.append((cx, cy, ax, ay, ang))
    return ellipses

def draw_overlay(base_frame, centroids, phases, ellipses, colors, amplify=(2.0, 2.0)):
    """Draw the centroids and phase projections on the video,
       with homothetic amplification of the motion around the ellipse."""
    frame = base_frame.copy()

    for i, (cx, cy, ax, ay, ang) in enumerate(ellipses):
        color = colors[i % len(colors)]

        # --- Original centroid ---
        x_c, y_c = centroids[i]

        # --- Homothetic amplification around the ellipse center ---
        if not np.isnan(x_c) and not np.isnan(y_c):
            dx = x_c - cx
            dy = y_c - cy
            x_c_amp = cx + amplify[0] * dx
            y_c_amp = cy + amplify[1] * dy
            # cv2.circle(frame, (int(x_c_amp), int(y_c_amp)), 6, color, -1)

        # --- Phase point on the ellipse edge ---
        phi = phases[i]
        if not np.isnan(phi):
            theta = np.deg2rad(ang)
            u = ax * np.cos(phi)
            v = ay * np.sin(phi)
            x_b = cx + np.cos(theta) * u - np.sin(theta) * v
            y_b = cy + np.sin(theta) * u + np.cos(theta) * v
            cv2.circle(frame, (int(x_b), int(y_b)), 5, color, 2)

    return frame

def draw_overlay_old(base_frame, centroids, phases, ellipses, colors):
    """Draw the centroids and phase projections on the video."""
    frame = base_frame.copy()

    for i, (cx, cy, ax, ay, ang) in enumerate(ellipses):
        color = colors[i % len(colors)]

        # --- Centroid ---
        x_c, y_c = centroids[i]
        if not np.isnan(x_c) and not np.isnan(y_c):
            cv2.circle(frame, (int(x_c), int(y_c)), 6, color, -1)

        # --- Phase point on the ellipse edge ---
        phi = phases[i]
        if not np.isnan(phi):
            theta = np.deg2rad(ang)
            u = ax * np.cos(phi)
            v = ay * np.sin(phi)
            x_b = cx + np.cos(theta) * u - np.sin(theta) * v
            y_b = cy + np.sin(theta) * u + np.cos(theta) * v
            cv2.circle(frame, (int(x_b), int(y_b)), 5, color, 2)
    return frame


def generate_videos_with_overlay(N=None):
    mask_img = load_mask_image(MASK_IMG_PATH)
    ellipses = load_ellipses_from_param6(PARAM6_JSON)
    colors = [
        (255, 0, 0), (0, 255, 0), (0, 0, 255),
        (255, 255, 0), (255, 0, 255), (0, 255, 255)
    ]

    npy_files = sorted([f for f in os.listdir(ARTI_DIR) if f.endswith(".npy")])
    if len(npy_files) == 0:
        print(f"No .npy file found in {ARTI_DIR}")
        return
    if isinstance(N, int):
        npy_files = npy_files[:N]

    print(f"{len(npy_files)} files to process in {ARTI_DIR}")

    for idx, fname in enumerate(npy_files, start=1):
        base_name = os.path.splitext(fname)[0]
        data_path = os.path.join(ARTI_DIR, fname)
        avi_path = os.path.join(AVI_DIR, base_name + ".avi")
        if not os.path.exists(avi_path):
            print(f"⚠️ Video file not found: {avi_path}")
            continue

        print(f"▶ Generating: {base_name} ...")

        # --- Load the data (centroids, phases) ---
        data = np.load(data_path, allow_pickle=True).item()
        centroids = data["params_centroid_100"]  # (T, 6, 2)
        phases = data["params_phase_100"]        # (T, 6)
        n_frames = centroids.shape[0]

        # --- Prepare input video ---
        cap = cv2.VideoCapture(avi_path)
        if not cap.isOpened():
            print(f"Error opening {avi_path}")
            continue
        fps_in = cap.get(cv2.CAP_PROP_FPS)
        if fps_in <= 0 or np.isnan(fps_in):
            fps_in = 23.18

        # --- Sampling to 25 fps ---
        step = int(100 / FPS_OUT)
        idxs = np.arange(0, n_frames, step)

        # --- Output video ---
        out_path = os.path.join(OUT_DIR, base_name + "_mask_overlay.mp4")
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out = cv2.VideoWriter(out_path, fourcc, FPS_OUT, SIZE)
        if not out.isOpened():
            raise RuntimeError(f"Cannot open {out_path}")

        # --- Frame-by-frame generation ---
        for fi in idxs:
            ret, frame = cap.read()
            if not ret:
                break

            # Adjust the size (and optionally the contrast)
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            frame = cv2.resize(frame, SIZE, interpolation=cv2.INTER_LINEAR)
            frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)

            # Overlay the semi-transparent mask
            blended = cv2.addWeighted(frame, 1 - ALPHA_MASK, mask_img, ALPHA_MASK, 0)

            # Add the centroids + phases
            overlay = draw_overlay(blended, centroids[fi], phases[fi], ellipses, colors)

            out.write(overlay)

        cap.release()
        out.release()
        print(f"✅ {out_path} generated ({len(idxs)} frames)")

    print("🎬 Done: all overlay videos have been created.")


if __name__ == "__main__":
    generate_videos_with_overlay(N=N)
