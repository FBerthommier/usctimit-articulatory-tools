import os
import struct
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

channel_names = [
    'time', 'valid',
    'ui_x', 'li_x', 'ul_x', 'll_x', 'tt_x',
    'ui_y', 'li_y', 'ul_y', 'll_y', 'tt_y',
    'tb_x', 'td_x', 'v_x', '****', 'bn_x',
    'tb_y', 'td_y', 'v_y', '****', 'bn_y'
]

def read_ema_file(filepath, num_channels=22):
    with open(filepath, 'rb') as f:
        byte_data = f.read()
    header_end = byte_data.find(b'EST_Header_End\n')
    if header_end == -1:
        raise ValueError("En-tête EST non trouvé")
    byte_data = byte_data[header_end + len(b'EST_Header_End\n'):]
    total_values = len(byte_data) // 4
    if total_values % num_channels != 0:
        raise ValueError("Dimensions incompatibles avec le nombre de canaux")
    data = struct.unpack('<' + 'f' * total_values, byte_data)
    return np.array(data, dtype=np.float32).reshape((-1, num_channels))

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

# Accumulateurs
accum = {
    'HPRO_vs_VLA': ([], []),
    'TTCL_vs_JAW': ([], []),
    'TBCLx_vs_TBCLy': ([], []),
    'TDCLx_vs_TDCLy': ([], [])
}

# Lecture des fichiers
# NB : corpus MOCHA (fsew0, format EST 22 canaux) — NON inclus dans le dépôt
# (hors périmètre USC-TIMIT). Indiquer le dossier via --mocha-dir.
import argparse

_p = argparse.ArgumentParser(description="Nuages EMA MOCHA + sélection de triplets de clics (ellipses).")
_p.add_argument("--mocha-dir", default="MOCHA", help="Dossier contenant fsew0_*.ema")
_p.add_argument("--n-max", type=int, default=101)
_a, _ = _p.parse_known_args()

for i in range(1, _a.n_max):
    filename = f"{_a.mocha_dir}/fsew0_{i:03d}.ema"
    if not os.path.exists(filename):
        continue
    try:
        data = read_ema_file(filename)

        ULx = data[:, channel_names.index('ul_x')]
        ULy = data[:, channel_names.index('ul_y')]
        LLx = data[:, channel_names.index('ll_x')]
        LLy = data[:, channel_names.index('ll_y')]
        LIy = data[:, channel_names.index('li_y')]

        TTx = data[:, channel_names.index('tt_x')]
        TTy = data[:, channel_names.index('tt_y')]
        TDx = data[:, channel_names.index('td_x')]
        TDy = data[:, channel_names.index('td_y')]
        TBx = data[:, channel_names.index('tb_x')]
        TBy = data[:, channel_names.index('tb_y')]

        # Empiler les 6 dimensions dans une matrice (N, 6)
        # X = np.column_stack((TTx, TTy, TBx, TBy, TDx, TDy))

        # # Centrer et réduire les données (important pour la PCA)
        # scaler = StandardScaler()
        # X_scaled = scaler.fit_transform(X)

        # # Appliquer la PCA
        # pca = PCA(n_components=3)
        # X_pca = pca.fit_transform(X_scaled)

        # # X_pca[:, 0], X_pca[:, 1], X_pca[:, 2] = PC1, PC2, PC3
        # PC1 = X_pca[:, 0]
        # PC2 = X_pca[:, 1]
        # PC3 = X_pca[:, 2]

        # Affichage ou analyse
        # print("Variance expliquée par les 3 premières composantes :", pca.explained_variance_ratio_)

        # Etape de transformation des données
        # VLA = ULy - LLy
        VLA = np.sqrt(ULx**2 - LLx**2 + ULy**2 + LLy**2)
        HPRO = (ULx + LLx) / 2
        TTCL = TTy - LIy
        # TBCL_cos = TBx / np.sqrt(TBx**2 + TBy**2 + 1e-8)
        # TDCL_cos = TDx / np.sqrt(TDx**2 + TDy**2 + 1e-8)
 
        JAW = LIy

        accum['HPRO_vs_VLA'][0].extend(HPRO)
        accum['HPRO_vs_VLA'][1].extend(VLA)
        accum['TTCL_vs_JAW'][0].extend(TTCL)
        accum['TTCL_vs_JAW'][1].extend(JAW)
        accum['TBCLx_vs_TBCLy'][0].extend(TBx)
        accum['TBCLx_vs_TBCLy'][1].extend(TBy)
        accum['TDCLx_vs_TDCLy'][0].extend(TDx)
        accum['TDCLx_vs_TDCLy'][1].extend(TDy)

    except Exception as e:
        print(f"Erreur avec {filename} : {e}")

# --- Affichage avec clics et ellipses ---
fig, axes = plt.subplots(2, 2, figsize=(8, 12))
titles = {
    'HPRO_vs_VLA': 'HPRO vs VLA',
    'TTCL_vs_JAW': 'TTCL vs JAW',
    'TBCLx_vs_TBCLy': 'TBCLx vs TBCLy',
    'TDCLx_vs_TDCLy': 'TDCLx vs TDCLy'
}

axes = axes.flatten()

for ax, (key, (x, y)) in zip(axes, accum.items()):
    ax.scatter(x, y, s=2, alpha=0.5)
    ax.set_title(titles[key])
    ax.set_xlabel(key.split('_vs_')[0])
    # ax.set_ylabel('VLA')
    ax.axis('equal')

plt.tight_layout()

# Interactivité : clics pour dessiner des ellipses
clicked_points = []
current_axis_index = 0

def onclick(event):
    global clicked_points, current_axis_index

    if current_axis_index >= len(axes):
        return  # terminé

    ax = axes[current_axis_index]
    if event.inaxes != ax:
        return

    x, y = event.xdata, event.ydata
    if x is None or y is None:
        return

    clicked_points.append((x, y))
    ax.plot(x, y, 'ro', markersize=6)
    ax.text(x, y, f'({x:.2f}, {y:.2f})', fontsize=8, color='black', ha='left', va='bottom')
    ax.figure.canvas.draw()

    if len(clicked_points) == 3:
        p1, p2, p3 = clicked_points
        theta = np.linspace(0, 2 * np.pi, 360)
        ellipse = draw_ellipse_from_three_points_direct(p1, p2, p3, theta)
        ax.plot(ellipse[:, 0], ellipse[:, 1], 'r-', linewidth=1.5)
        ax.plot(*zip(p1, p2, p3, p1), 'k--', alpha=0.5)
        ax.figure.canvas.draw()

        clicked_points.clear()
        current_axis_index += 1

        if current_axis_index >= len(axes):
            print("✅ Toutes les ellipses ont été dessinées.")
            fig.canvas.mpl_disconnect(cid)

cid = fig.canvas.mpl_connect('button_press_event', onclick)

plt.show()
