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
    description="Application d'un masque (et paramètres Maeda) sur les vidéos AVI réalignées.")
_parser.add_argument("--speaker", default="F1", help="Locuteur USC-TIMIT")
_parser.add_argument("--outputs-dir", default=None, help="Répertoire de sortie (défaut : $OUTPUTS_DIR ou <dépôt>/outputs)")
_parser.add_argument("--limit", type=int, default=1,
                     help="Nombre de vidéos traitées (None = toutes)")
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
N = _args.limit  # None = toutes les vidéos, 1 = seulement la première
NAMES = ['TT', 'TD', 'TB', 'JAW', 'UL', 'LL']
ALPHA_MASK = 0.5  # transparence du masque
# -----------------
os.makedirs(OUT_DIR, exist_ok=True)


def load_mask_image(mask_path):
    """Charge et convertit le masque en image couleur normalisée."""
    base = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    if base is None:
        raise FileNotFoundError(mask_path)
    base_color = cv2.cvtColor(base, cv2.COLOR_GRAY2BGR)
    base_color = cv2.normalize(base_color, None, 0, 255, cv2.NORM_MINMAX)
    return base_color


def load_ellipses_from_param6(json_path):
    """Charge les définitions elliptiques depuis param6.json."""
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
    """Dessine les centroïdes et les projections de phase sur la vidéo,
       avec amplification homothétique du mouvement autour de l’ellipse."""
    frame = base_frame.copy()

    for i, (cx, cy, ax, ay, ang) in enumerate(ellipses):
        color = colors[i % len(colors)]

        # --- Centroïde d'origine ---
        x_c, y_c = centroids[i]

        # --- Amplification homothétique autour du centre de l'ellipse ---
        if not np.isnan(x_c) and not np.isnan(y_c):
            dx = x_c - cx
            dy = y_c - cy
            x_c_amp = cx + amplify[0] * dx
            y_c_amp = cy + amplify[1] * dy
            # cv2.circle(frame, (int(x_c_amp), int(y_c_amp)), 6, color, -1)

        # --- Point de phase sur le bord de l’ellipse ---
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
    """Dessine les centroïdes et les projections de phase sur la vidéo."""
    frame = base_frame.copy()

    for i, (cx, cy, ax, ay, ang) in enumerate(ellipses):
        color = colors[i % len(colors)]

        # --- Centroïde ---
        x_c, y_c = centroids[i]
        if not np.isnan(x_c) and not np.isnan(y_c):
            cv2.circle(frame, (int(x_c), int(y_c)), 6, color, -1)

        # --- Point de phase sur le bord de l'ellipse ---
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
        print(f"Aucun fichier .npy trouvé dans {ARTI_DIR}")
        return
    if isinstance(N, int):
        npy_files = npy_files[:N]

    print(f"{len(npy_files)} fichiers à traiter dans {ARTI_DIR}")

    for idx, fname in enumerate(npy_files, start=1):
        base_name = os.path.splitext(fname)[0]
        data_path = os.path.join(ARTI_DIR, fname)
        avi_path = os.path.join(AVI_DIR, base_name + ".avi")
        if not os.path.exists(avi_path):
            print(f"⚠️ Fichier vidéo non trouvé : {avi_path}")
            continue

        print(f"▶ Génération : {base_name} ...")

        # --- Charger les données (centroïdes, phases) ---
        data = np.load(data_path, allow_pickle=True).item()
        centroids = data["params_centroid_100"]  # (T, 6, 2)
        phases = data["params_phase_100"]        # (T, 6)
        n_frames = centroids.shape[0]

        # --- Préparer vidéo d’entrée ---
        cap = cv2.VideoCapture(avi_path)
        if not cap.isOpened():
            print(f"Erreur ouverture {avi_path}")
            continue
        fps_in = cap.get(cv2.CAP_PROP_FPS)
        if fps_in <= 0 or np.isnan(fps_in):
            fps_in = 23.18

        # --- Échantillonnage pour 25 fps ---
        step = int(100 / FPS_OUT)
        idxs = np.arange(0, n_frames, step)

        # --- Vidéo de sortie ---
        out_path = os.path.join(OUT_DIR, base_name + "_mask_overlay.mp4")
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out = cv2.VideoWriter(out_path, fourcc, FPS_OUT, SIZE)
        if not out.isOpened():
            raise RuntimeError(f"Impossible d’ouvrir {out_path}")

        # --- Génération frame par frame ---
        for fi in idxs:
            ret, frame = cap.read()
            if not ret:
                break

            # Ajuster la taille (et éventuellement le contraste)
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            frame = cv2.resize(frame, SIZE, interpolation=cv2.INTER_LINEAR)
            frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)

            # Superposer le masque semi-transparent
            blended = cv2.addWeighted(frame, 1 - ALPHA_MASK, mask_img, ALPHA_MASK, 0)

            # Ajouter les centroïdes + phases
            overlay = draw_overlay(blended, centroids[fi], phases[fi], ellipses, colors)

            out.write(overlay)

        cap.release()
        out.release()
        print(f"✅ {out_path} généré ({len(idxs)} frames)")

    print("🎬 Terminé : toutes les vidéos avec overlay ont été créées.")


if __name__ == "__main__":
    generate_videos_with_overlay(N=N)
