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

_p = argparse.ArgumentParser(description="Analyses EMA USC-TIMIT : nuages i/a/u par capteur.")
_p.add_argument("--usc-timit-root", default=None)
_p.add_argument("--speaker", default="F1")
_p.add_argument("--n-max", type=int, default=160, help="Dernière phrase traitée (par pas de 5)")
_a, _ = _p.parse_known_args()

base_path = usc_dir("mat", speaker=_a.speaker, cli_root=_a.usc_timit_root).parent
n_max = _a.n_max

TT_all, TB_all, TD_all, JAW_all, UL_all, LL_all = [], [], [], [], [], []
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
        UL_all.append(UL)
        LL_all.append(LL)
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
UL = np.concatenate(UL_all)
LL = np.concatenate(LL_all)
mask_i = np.concatenate(mask_i_all)
mask_a = np.concatenate(mask_a_all)
mask_u = np.concatenate(mask_u_all)

print("Concaténation terminée")
# Maintenant global_data contient tous les signaux concaténés
# global_labels contient tous les indices globaux correspondants aux voyelles
print(np.size(mask_u))

def afficher_voyelles_6param(TT, TD, TB, JAW, UL, LL, labels, couleurs, nom_fichier=""):
    """
    Affiche les six paramètres articulatoires avec les points colorés des voyelles.

    Args:
        TT, TD, TB, JAW, UL, LL: ndarray(n_frames, 2)
        labels: dict {'i': [indices], 'a': [...], 'u': [...]}
        couleurs: dict {'i': 'blue', 'a': 'green', 'u': 'orange'}
        nom_fichier (str): Titre de la figure

    Returns:
        fig, axes: objets matplotlib
    """
    noms = ['TT', 'TD', 'TB', 'JAW', 'UL', 'LL']
    datas = [TT, TD, TB, JAW, UL, LL]

    fig, axs = plt.subplots(2, 3, figsize=(15, 10))
    axes = axs.flatten()
    axes_dict = {
        'TT': axs[0, 0],
        'TD': axs[0, 1],
        'TB': axs[0, 2],
        'JAW': axs[1, 0],
        'UL': axs[1, 1],
        'LL': axs[1, 2]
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

fig, axes_dict = afficher_voyelles_6param(TT, TD, TB, JAW, UL, LL, labels, couleurs, nom_fichier="Données concaténées")

# Choix de la variable pour la sélection ellipse
from sklearn.decomposition import PCA
# from scipy.spatial.distance import pdist, squareform
# from itertools import combinations
from scipy.spatial import ConvexHull
from sklearn.cluster import KMeans
import itertools

def find_triplet_extrema_balanced(all_data, mask_i, mask_a, mask_u, random_state=42):
    """
    all_data : dict des capteurs, chacun de taille (N_i, dim)
    mask_i, mask_a, mask_u : masques binaires (bool arrays) de même longueur que concaténation globale
    
    Retourne :
      best_triplet : tuple des indices globaux (dans concaténation de tous les capteurs)
      points_per_capteur : dict {capteur: np.array des 3 points (localisés dans chaque capteur)}
    """

    # 1) Concaténer les données de tous les capteurs
    data_list = [all_data[c] for c in all_data]
    X = np.concatenate(data_list, axis=0)

    # 2) Concaténer les masques (attention ici on suppose masques globaux)
    # Si tes masques sont par capteur, il faut adapter !
    mask = np.logical_or.reduce([mask_i, mask_a, mask_u])

    # Appliquer le masque
    X_masked = X[mask]
    if len(X_masked) < 3:
        print("⚠️ Trop peu de points après masquage")
        return None, None

    # 3) PCA 2D
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_masked)

    # 4) KMeans 3 clusters
    kmeans = KMeans(n_clusters=3, random_state=random_state)
    labels = kmeans.fit_predict(X_pca)
    centers = kmeans.cluster_centers_

    # 5) Trouver pour chaque cluster le point le plus éloigné du centre
    extrema_indices_masked = []
    for i in range(3):
        cluster_pts = X_pca[labels == i]
        cluster_idx = np.where(labels == i)[0]
        if len(cluster_pts) == 0:
            continue
        dists = np.linalg.norm(cluster_pts - centers[i], axis=1)
        farthest_idx = cluster_idx[np.argmax(dists)]
        extrema_indices_masked.append(farthest_idx)

    if len(extrema_indices_masked) != 3:
        print("⚠️ Impossible de trouver 3 points extrêmes")
        return None, None

    # 6) Récupérer les indices globaux dans X via le masque
    global_indices = np.where(mask)[0][extrema_indices_masked]

    best_triplet = tuple(global_indices)

    # 7) Fonction pour mapper indices globaux vers indices locaux dans chaque capteur
    capteur_names = list(all_data.keys())
    lengths = [len(all_data[name]) for name in capteur_names]
    starts = np.cumsum([0] + lengths[:-1])

    def find_local_index(global_idx):
        for i, start in enumerate(starts):
            if global_idx < start + lengths[i]:
                return i, global_idx - start
        return None, None

    # 8) Extraire points locaux pour chaque capteur
    points_per_capteur = {name: [] for name in capteur_names}
    for gi in best_triplet:
        ci, li = find_local_index(gi)
        if ci is None:
            continue
        capteur = capteur_names[ci]
        points_per_capteur[capteur].append(all_data[capteur][li])
    for name in points_per_capteur:
        points_per_capteur[name] = np.array(points_per_capteur[name])

    return best_triplet, points_per_capteur


def find_triplet_extrema_balanced(all_data, mask, n_candidates=5, random_state=42):
    # Concatène les données de tous les capteurs
    X = np.hstack([all_data[key] for key in ['TT', 'TD', 'TB', 'JAW', 'UL', 'LL']])
    
    # Appliquer le masque booléen (ex: mask_i)
    X_masked = X[mask]
    X_masked = X_masked[np.isfinite(X_masked).all(axis=1)]
    
    if len(X_masked) < 3:
        return None
   
    # PCA 2D
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_masked)
    
    # KMeans à 3 clusters
    kmeans = KMeans(n_clusters=3, random_state=random_state)
    labels = kmeans.fit_predict(X_pca)
    centers = kmeans.cluster_centers_
    
    # Pour chaque cluster, garde les n_candidates points les plus éloignés du centre
    candidates_per_cluster = []
    for i in range(3):
        cluster_pts = X_pca[labels == i]
        cluster_idx = np.where(labels == i)[0]
        if len(cluster_pts) == 0:
            return None
        
        dists = np.linalg.norm(cluster_pts - centers[i], axis=1)
        sorted_idx = np.argsort(dists)[::-1]
        top_candidates_idx = sorted_idx[:n_candidates]
        candidates_per_cluster.append(cluster_idx[top_candidates_idx])
    
    # Recherche du triplet avec la plus grande somme des distances inter-points
    
    best_triplet = None
    best_score = -np.inf
    
    for triplet in itertools.product(*candidates_per_cluster):
        pts = X_pca[list(triplet)]
        d01 = np.linalg.norm(pts[0] - pts[1])
        d12 = np.linalg.norm(pts[1] - pts[2])
        d20 = np.linalg.norm(pts[2] - pts[0])
        score = d01 + d12 + d20
        
        min_dist_threshold = 1.0
        if min(d01, d12, d20) < min_dist_threshold:
            continue
        
        if score > best_score:
            best_score = score
            best_triplet = triplet

    return best_triplet
    


def find_global_triplet_extrema(all_data, masks, random_state=42):
    """
    Trouve un triplet global d'indices (un par voyelle) en faisant une PCA + KMeans sur tous les capteurs concaténés.

    Args:
        all_data (dict): {'TT': array(N,2), 'TD': array(N,2), ...}
        masks (dict): {'i': bool array(N,), 'a': bool array(N,), 'u': bool array(N,)}
        random_state (int): pour la reproductibilité KMeans.

    Returns:
        dict ou None: {'TT': [pt_i, pt_a, pt_u], 'TD': [...], ...} ou None si échec.
    """

    # Concaténer horizontalement toutes les données (N, 2*nombre_de_capteurs)
    X_all = np.hstack([all_data[capteur] for capteur in all_data])

    # Masque de validité sur toutes les colonnes (pas de NaN ni inf)
    valid_mask = np.isfinite(X_all).all(axis=1)

    # Appliquer le masque sur les données et masques voyelles
    X_valid = X_all[valid_mask]
    mask_i_valid = masks['i'][valid_mask]
    mask_a_valid = masks['a'][valid_mask]
    mask_u_valid = masks['u'][valid_mask]

    # Vérification : au moins 3 points par voyelle dans les données valides
    if (mask_i_valid.sum() < 1) or (mask_a_valid.sum() < 1) or (mask_u_valid.sum() < 1):
        print("⚠️ Pas assez de points valides pour toutes les voyelles")
        return None

    # PCA 2D
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_valid)

    # KMeans 3 clusters
    kmeans = KMeans(n_clusters=3, random_state=random_state)
    labels = kmeans.fit_predict(X_pca)
    centers = kmeans.cluster_centers_

    # Pour retrouver les indices globaux dans les données originales
    valid_idx = np.where(valid_mask)[0]

    # Trouver le point le plus éloigné du centroïde dans chaque cluster
    extrema_indices = []
    for i in range(3):
        cluster_pts = X_pca[labels == i]
        cluster_idx = np.where(labels == i)[0]
        if len(cluster_pts) == 0:
            continue
        dists = np.linalg.norm(cluster_pts - centers[i], axis=1)
        farthest_idx = cluster_idx[np.argmax(dists)]
        extrema_indices.append(valid_idx[farthest_idx])

    if len(extrema_indices) != 3:
        print("⚠️ Échec pour trouver 3 points extrêmes")
        return None

    # Construire le résultat : un triplet par capteur, points convertis en listes
    clicked_triplets = {}
    for capteur, data in all_data.items():
        clicked_triplets[capteur] = [data[idx].tolist() for idx in extrema_indices]

    return clicked_triplets

def find_triplet_extrema_fast(X, mask, random_state=42):
    X_masked = X[mask]
    X_masked = X_masked[np.isfinite(X_masked).all(axis=1)]

    if len(X_masked) < 3:
        return None

    # PCA 2D
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_masked)

    # KMeans à 3 centres
    kmeans = KMeans(n_clusters=3, random_state=random_state)
    labels = kmeans.fit_predict(X_pca)
    centers = kmeans.cluster_centers_

    # Pour chaque centre, trouver le point le plus éloigné
    extrema_indices = []
    for i in range(3):
        cluster_pts = X_pca[labels == i]
        cluster_idx = np.where(labels == i)[0]

        if len(cluster_pts) == 0:
            continue

        dists = np.linalg.norm(cluster_pts - centers[i], axis=1)
        farthest_idx = cluster_idx[np.argmax(dists)]

        # Récupérer l’indice global dans X
        extrema_indices.append(np.where(mask)[0][farthest_idx])

    if len(extrema_indices) != 3:
        return None
    return extrema_indices

# def find_extreme_triplet_convex(X, mask):
    # X_masked = X[mask]
    # X_masked = X_masked[np.isfinite(X_masked).all(axis=1)]
    # if len(X_masked) < 3:
        # return None

    # pca = PCA(n_components=2)
    # X_pca = pca.fit_transform(X_masked)

    # try:
        # hull = ConvexHull(X_pca)
        # hull_points = X_pca[hull.vertices]
        # hull_indices = hull.vertices
    # except Exception as e:
        # print(f"⚠️ Hull error: {e}")
        # return None

    # max_area = -1
    # best_triplet = None
    # for i, j, k in combinations(range(len(hull_points)), 3):
        # p1, p2, p3 = hull_points[i], hull_points[j], hull_points[k]
        # area = 0.5 * abs(np.cross(p2 - p1, p3 - p1))
        # if area > max_area:
            # max_area = area
            # best_triplet = (hull_indices[i], hull_indices[j], hull_indices[k])

    # if best_triplet:
        # return np.where(mask)[0][list(best_triplet)]
    # return None


# VARIABLE_SELECTIONS = ['TT', 'TD', 'TB', 'JAW', 'UL', 'LL']
# VARIABLE_SELECTIONS = ['TT', 'TD', 'TB']


# --- Exemple d'appel ---

all_data = {'TT': TT, 'TB': TB, 'TD': TD, 'JAW': JAW, 'UL': UL, 'LL': LL}
# mask_i, mask_a, mask_u : tableaux booléens de même taille que la concaténation totale (ou à adapter selon ton code)

best_triplet, points_per_capteur = find_triplet_extrema_balanced(all_data, mask_i, mask_a, mask_u)

print("Triplet global (indices dans concaténation):", best_triplet)
for capteur, pts in points_per_capteur.items():
    print(f"{capteur} : points locaux associés au triplet global =\n{pts}")
# rom tqdm import tqdm

# f
# clicked_triplets = {}

# # clicked_triplets.clear()

# all_data = {
    # 'TT': TT,
    # 'TD': TD,
    # 'TB': TB,
    # 'JAW': JAW,
    # 'UL': UL,
    # 'LL': LL
# }

# # labels_all = {'TT': TT, 'TD': TD, 'TB': TB, 'JAW': JAW, 'UL': UL, 'LL': LL}
# # masks = {'i': mask_i, 'a': mask_a, 'u': mask_u}
# masks = mask_i | mask_a | mask_u


# print("🔍 Sélection globale des points extrêmes (un triplet global pour tous les capteurs)...")

# clicked_triplets = find_triplet_extrema_balanced(all_data, masks)

# if clicked_triplets is not None:
    # for capteur, triplet in clicked_triplets.items():
        # print(f"✔️ Triplet global trouvé pour {capteur}: {triplet}")
# else:
    # print("⚠️ Aucun triplet global trouvé")
 
theta = np.linspace(0, 2 * np.pi, 360)

for label, pts in tqdm(clicked_triplets.items(), desc="📐 Tracé des ellipses"):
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
    ax.text(*p1, 'i', fontsize=10, color='blue')
    ax.text(*p2, 'a', fontsize=10, color='green')
    ax.text(*p3, 'u', fontsize=10, color='orange')

    ax.set_title(label)
    ax.axis('equal')
    ax.figure.canvas.draw_idle()

# Sauvegarde finale
# with open("ellipse_clicks_auto.json", "w") as f:
    # json.dump(clicked_triplets, f, indent=4)
# print("✅ ellipse_clicks_auto.json sauvegardé :", list(clicked_triplets.keys()))

plt.show()
