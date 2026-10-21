import os
import numpy as np
import scipy.io
import matplotlib.pyplot as plt
import csv
import json

# Fonction pour tracer l'ellipse
def draw_ellipse_from_three_points_direct(p1, p2, p3, theta):
    cx1 = np.array([p1, p2, p3]).T
    dc1 = ((cx1[0, 0] + cx1[0, 2]) - 2 * cx1[0, 1]) / 3
    dc2 = ((cx1[1, 0] + cx1[1, 2]) - 2 * cx1[1, 1]) / 3
    ds1 = 2 * np.sin(np.pi / 3) * (cx1[0, 0] - cx1[0, 2]) / 3
    ds2 = 2 * np.sin(np.pi / 3) * (cx1[1, 0] - cx1[1, 2]) / 3
    SD4 = np.zeros((len(theta), 2))
    for k1, th in enumerate(theta):
        d1 = np.mean(cx1[0, :]) + dc1 * np.cos(th) + ds1 * np.sin(th)
        d2 = np.mean(cx1[1, :]) + dc2 * np.cos(th) + ds2 * np.sin(th)
        SD4[k1, :] = [d1, d2]
    return SD4

# --- Configuration (CLI / variables d'environnement ; voir common/usc.py) ---
import sys
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.usc import usc_dir

_p = argparse.ArgumentParser(description="Sélection compacte de triplets de clics (ellipses) sur nuages EMA.")
_p.add_argument("--usc-timit-root", default=None)
_p.add_argument("--speaker", default="F1")
_p.add_argument("--n-max", type=int, default=460, help="Dernière phrase traitée (par pas de 5)")
_a, _ = _p.parse_known_args()

base_path = usc_dir("mat", speaker=_a.speaker, cli_root=_a.usc_timit_root).parent
n_max = _a.n_max

TT_all, TB_all, TD_all, JAW_all, LIP_all, TNG_all = [], [], [], [], [], []
mask_i_all, mask_a_all, mask_u_all = [], [], []

voyelles_cibles = {
    'i': ['iy'],
    'a': ['ae'],
    'u': ['ow']
}

for start in range(1, n_max, 5):
    end = start + 4
    name = f"usctimit_ema_{_a.speaker.lower()}_{start:03d}_{end:03d}"
    mat_path = os.path.join(base_path, f"mat/{name}.mat")
    trans_path = os.path.join(base_path, f"trans/{name}.trans")

    if not os.path.exists(mat_path) or not os.path.exists(trans_path):
        print(f"❌ Fichier(s) manquant(s) pour {name}")
        continue

    mat = scipy.io.loadmat(mat_path)
    ema_key = [k for k in mat.keys() if not k.startswith("__")][0]
    ema_struct = mat[ema_key]

    channel_dict = {}
    for i in range(ema_struct.shape[1]):
        name_chan = ema_struct[0, i]['NAME'][0]
        if name_chan != 'AUDIO':
            srate = float(ema_struct[0, i]['SRATE'][0][0])
            signal = np.array(ema_struct[0, i]['SIGNAL'])
            channel_dict[name_chan] = {'srate': srate, 'signal': signal}

    try:
        TT = channel_dict['TT']['signal'][:, :2]
        TB = channel_dict['TB']['signal'][:, :2]
        TD = channel_dict['TD']['signal'][:, :2]
        JAW = channel_dict['JAW']['signal'][:, :2]
        UL = channel_dict['UL']['signal'][:, :2]
        LL = channel_dict['LL']['signal'][:, :2]
        LIP = np.zeros_like(LL)  # Ne pas utiliser LIP=LL
        LIP[:, 1] = np.sqrt((UL[:, 1] - LL[:, 1])**2 + (UL[:, 0] - LL[:, 0])**2)
        LIP[:, 0] = (UL[:, 0] + LL[:, 0])/2
        TNG = np.zeros_like(TB)
        TNG[:, 0] = np.sqrt(TT[:, 0]**2 + TT[:, 1]**2)
        TNG[:, 1] = np.sqrt(TB[:, 0]**2 + TB[:, 1]**2)
        
        # if np.isnan(TT).any() or np.isnan(TB).any() or np.isnan(TD).any() or np.isnan(JH).any or np.isnan(UL).any or np.isnan(LL).any():
        #    print(f"⚠️ NaNs détectés dans {name} – ignoré")
        #    continue

        n_frames = TT.shape[0]
        srate = channel_dict['TT']['srate']

        mask_i = np.zeros(n_frames, dtype=bool)
        mask_a = np.zeros(n_frames, dtype=bool)
        mask_u = np.zeros(n_frames, dtype=bool)

        with open(trans_path, 'r') as f:
            reader = csv.reader(f)
            for row in reader:
                if len(row) < 3:
                    continue
                start_t, end_t, phn = float(row[0]), float(row[1]), row[2].strip().lower()
                mid_idx = int(((start_t + end_t) / 2) * srate)
                if mid_idx >= n_frames:
                    print(f"⚠️ Trame hors limite {mid_idx} dans {name}")
                    continue

                if phn in voyelles_cibles['i']:
                    mask_i[mid_idx] = True
                elif phn in voyelles_cibles['a']:
                    mask_a[mid_idx] = True
                elif phn in voyelles_cibles['u']:
                    mask_u[mid_idx] = True

        TT_all.append(TT)
        TB_all.append(TB)
        TD_all.append(TD)
        JAW_all.append(JAW)
        LIP_all.append(LIP)
        TNG_all.append(TNG)
        
        mask_i_all.append(mask_i)
        mask_a_all.append(mask_a)
        mask_u_all.append(mask_u)

    except KeyError as e:
        print(f"⚠️ Canaux manquants dans {name}: {e}")
        continue

# Concaténation finale
TT = np.concatenate(TT_all)
TB = np.concatenate(TB_all)
TD = np.concatenate(TD_all)
JAW = np.concatenate(JAW_all)
LIP = np.concatenate(LIP_all)
TNG = np.concatenate(TNG_all)

mask_i = np.concatenate(mask_i_all)
mask_a = np.concatenate(mask_a_all)
mask_u = np.concatenate(mask_u_all)

print("Concaténation terminée")
# Maintenant global_data contient tous les signaux concaténés
# global_labels contient tous les indices globaux correspondants aux voyelles
print(np.size(mask_u))

def afficher_voyelles_6param(TT, TD, TB, JAW, LIP, TNG, labels, couleurs, nom_fichier=""):
    """
    Affiche les six paramètres articulatoires avec les points colorés des voyelles.

    Args:
        TT, TD, TB, JAW, LIP, TNG: ndarray(n_frames, 2)
        labels: dict {'i': [indices], 'a': [...], 'u': [...]}
        couleurs: dict {'i': 'blue', 'a': 'green', 'u': 'orange'}
        nom_fichier (str): Titre de la figure

    Returns:
        fig, axes: objets matplotlib
    """
    noms = ['TT', 'TD', 'TB', 'JAW', 'LIP', 'TNG']
    datas = [TT, TD, TB, JAW, LIP, TNG]

    fig, axs = plt.subplots(2, 3, figsize=(15, 10))
    axes = axs.flatten()
    axes_dict = {
        'TT': axs[0, 0],
        'TD': axs[0, 1],
        'TB': axs[0, 2],
        'JAW': axs[1, 0],
        'LIP': axs[1, 1],
        'TNG': axs[1, 2]
    }


    for i, (label, data) in enumerate(zip(noms, datas)):
        ax = axes[i]
        x = data[:, 0]
        y = data[:, 1]
        ax.plot(x, y, lw=0.5, color='gray')

        for voy, indices in labels.items():
            if len(indices) == 0:
                continue
            ax.plot(x[indices], y[indices], 'o', markersize=3, label=voy, color=couleurs[voy])

        ax.set_title(label)
        ax.axis('equal')
        ax.set_xlabel("X (mm)")
        ax.set_ylabel("Y (mm)")

    for i in range(len(datas), len(axes)):
        axes[i].axis('off')

    fig.suptitle(f"Fichier : {nom_fichier}", fontsize=14)
    fig.tight_layout()
    fig.subplots_adjust(top=0.90)

    return fig, axes_dict

# Masques binaires (ou indices)
labels = {
    'i': np.where(mask_i)[0],
    'a': np.where(mask_a)[0],
    'u': np.where(mask_u)[0]
}

couleurs = {'i': 'blue', 'a': 'green', 'u': 'orange'}

global axes_dict  

fig, axes_dict = afficher_voyelles_6param(TT, TD, TB, JAW, LIP, TNG, labels, couleurs, nom_fichier="Données concaténées")

# Choix de la variable pour la sélection ellipse
VARIABLE_SELECTION = 'JAW'  # options: 'TT', 'TD', 'TB', 'JAW', 'LIP', 'TNG'
clicked_points = []
triplet_classes = ['i', 'a', 'u']
clic_done = False
clicked_triplets = {}

def onclick(event):
    global clicked_points, clic_done, clicked_triplets, axes_dict  

    # S'assurer que le clic a lieu sur le bon subplot (VARIABLE_SELECTION)
    if event.inaxes != axes_dict[VARIABLE_SELECTION]:
        print(f"❌ Clic ignoré : hors du subplot '{VARIABLE_SELECTION}'")
        return

    # if clic_done or event.inaxes != axes[0]:
    #    return

    x, y = event.xdata, event.ydata
    if x is None or y is None:
        return

    ax = axes_dict[VARIABLE_SELECTION]
    ax.plot(x, y, 'ro', markersize=6)
    ax.text(x, y, f'({x:.1f}, {y:.1f})', fontsize=8, color='black', ha='left')
    ax.figure.canvas.draw_idle()

    clicked_points.append((x, y))
    print(f"🖱️ Point {len(clicked_points)} enregistré : ({x:.2f}, {y:.2f})")

    if len(clicked_points) == 3:
        print("🔍 Recherche des indices les plus proches par voyelle...")
        clicked_triplets.clear()

        matched_indices = {}

        # Dictionnaire associant le nom de la variable à son tableau numpy (n, 2)
        coords_dict = {
            'TT': TT,
            'TD': TD,
            'TB': TB,
            'JAW': JAW,
            'LIP': LIP,
            'TNG': TNG
        }

        # Récupération du tableau selon la variable choisie
        coords = coords_dict[VARIABLE_SELECTION]  # tableau numpy (n, 2)

        for pt_click, voyelle in zip(clicked_points, triplet_classes):
            if voyelle not in labels or len(labels[voyelle]) == 0:
                print(f"⚠️ Aucune trame pour {voyelle}")
                continue

            mask = labels[voyelle]
            subspace = coords[mask]

        # TT_coords = TT  # tableau numpy (n, 2)

        # for pt_click, voyelle in zip(clicked_points, triplet_classes):
            # if voyelle not in labels or len(labels[voyelle]) == 0:
                # print(f"⚠️ Aucune trame pour {voyelle}")
                # continue

            # mask = labels[voyelle]
            # subspace = TT_coords[mask]

            # Filtrage strict NaN et infinis
            valid_mask = np.isfinite(subspace).all(axis=1)
            if not np.any(valid_mask):
                print(f"❌ Tous les points TT pour /{voyelle}/ contiennent des NaN ou Inf !")
                continue

            subspace_valid = subspace[valid_mask]
            mask_valid = np.array(mask)[valid_mask]

            pt_click_np = np.array(pt_click)
            if not np.isfinite(pt_click_np).all():
                print(f"❌ Point cliqué contient NaN/Inf : {pt_click_np}")
                continue

            print(f"--- DEBUG /{voyelle}/ ---")
            print(f"mask length: {len(mask)}")
            print(f"subspace shape: {subspace.shape}")
            print(f"valid_mask sum: {np.sum(valid_mask)}")
            print(f"mask_valid length: {len(mask_valid)}")
            print(f"pt_click_np: {pt_click_np}, isfinite: {np.isfinite(pt_click_np).all()}")
            print(f"Some subspace_valid rows:\n{subspace_valid[:5]}")
            print(f"Any NaN in subspace_valid? {np.isnan(subspace_valid).any()}")
            print(f"Any Inf in subspace_valid? {np.isinf(subspace_valid).any()}")

            distances = np.linalg.norm(subspace_valid - pt_click_np, axis=1)
            best_local = np.argmin(distances)
            best_global = mask_valid[best_local]

            matched_indices[voyelle] = best_global

            print(f"✔️ /{voyelle}/ : point cliqué {pt_click_np}, meilleur index global {best_global}, distance {distances[best_local]:.3f}")

            # Stockage coordonnées pour chaque capteur
            for label, ch_data in [('TT', TT), ('TD', TD), ('TB', TB), ('JAW', JAW), ('LIP', LIP), ('TNG', TNG)]:
                try:
                    xy = ch_data[best_global, :2]
                    if not np.isfinite(xy).all():
                        print(f"⚠️ Coordonnées NaN/Inf pour {label} à l'indice {best_global}")
                        continue
                    clicked_triplets.setdefault(label, []).append(xy.tolist())
                except IndexError:
                    print(f"⚠️ Index {best_global} hors bornes pour {label}")

        theta = np.linspace(0, 2 * np.pi, 360)

        for label, pts in clicked_triplets.items():
            if label not in axes_dict:
                print(f"❌ Aucun subplot trouvé pour {label}")
                continue

            ax = axes_dict[label]

            if len(pts) != 3:
                print(f"⚠️ Capteur {label} incomplet pour ellipse")
                continue

            p1, p2, p3 = pts
            ellipse = draw_ellipse_from_three_points_direct(p1, p2, p3, theta)

            ax.plot(ellipse[:, 0], ellipse[:, 1], 'r-', linewidth=1.5)
            ax.plot(*zip(p1, p2, p3, p1), 'k--', alpha=0.5)
            ax.text(p1[0], p1[1], 'i', fontsize=10, color='blue')
            ax.text(p2[0], p2[1], 'a', fontsize=10, color='green')
            ax.text(p3[0], p3[1], 'u', fontsize=10, color='orange')

            ax.set_title(label)
            ax.axis('equal')
            ax.figure.canvas.draw_idle()

        with open("ellipse_clicks_tng3.json", "w") as f:
            json.dump(clicked_triplets, f, indent=4)
        print("✅ Fichier ellipse_clicks_tng.json sauvegardé avec :", list(clicked_triplets.keys()))

        clicked_points.clear()
        clic_done = True
        fig.canvas.mpl_disconnect(cid)


cid = fig.canvas.mpl_connect('button_press_event', onclick)
plt.show()
