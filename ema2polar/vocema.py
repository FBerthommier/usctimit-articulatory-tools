import os
import struct
import numpy as np
import matplotlib.pyplot as plt

# Canaux connus du fichier .ema
channel_names = [
    'time', 'valid',
    'ui_x', 'li_x', 'ul_x', 'll_x', 'tt_x',
    'ui_y', 'li_y', 'ul_y', 'll_y', 'tt_y',
    'tb_x', 'td_x', 'v_x', '****', 'bn_x',
    'tb_y', 'td_y', 'v_y', '****', 'bn_y'
]

# Couples (x, y) sélectionnés
selected_pairs = [
    ('ul_x', 'ul_y'),
    ('li_x', 'li_y'),
    ('ll_x', 'll_y'),
    ('tt_x', 'tt_y'),
    ('tb_x', 'tb_y'),
    ('td_x', 'td_y')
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

def read_lab_file(filepath, vowel_set={'i', 'a', 'u', 'e', 'o'}):
    intervals = []
    with open(filepath, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) != 3:
                continue
            start, end, label = float(parts[0]), float(parts[1]), parts[2].lower()
            if label in vowel_set:
                intervals.append((start, end, label))
    return intervals
    
def extract_vowel_segments(ema_data, time_array, vowel_intervals):
    mask = np.zeros_like(time_array, dtype=bool)
    for start, end, _ in vowel_intervals:
        mask |= (time_array >= start) & (time_array <= end)
    return ema_data[mask]

# Accumulateurs
accumulated_data = {x_name.replace('_x', ''): ([], []) for x_name, y_name in selected_pairs}

# Lecture des fichiers
# for i in range(1, 101):
    # filename = f"MOCHA/fsew0_{i:03d}.ema"
    # if not os.path.exists(filename):
        # continue
    # try:
        # print(filename)
        # data = read_ema_file(filename)
        # for label in accumulated_data:
            # pass  # pour cohérence
        # for x_name, y_name in selected_pairs:
            # x_idx = channel_names.index(x_name)
            # y_idx = channel_names.index(y_name)
            # label = x_name.replace('_x', '')  # eg. 'ul'
            # accumulated_data[label][0].extend(data[:, x_idx])
            # accumulated_data[label][1].extend(data[:, y_idx])
    # except Exception as e:
        # print(f"Erreur avec {filename} : {e}")
        
# NB : corpus MOCHA (fsew0, .ema + .lab) — NON inclus dans le dépôt (hors périmètre
# USC-TIMIT). Indiquer le dossier via --mocha-dir.
import argparse

_p = argparse.ArgumentParser(description="Vocoding EMA (MOCHA) : accumulation voyelles et reconstruction.")
_p.add_argument("--mocha-dir", default="MOCHA", help="Dossier contenant fsew0_*.ema/.lab")
_p.add_argument("--n-max", type=int, default=51)
_a, _ = _p.parse_known_args()

for i in range(1, _a.n_max):
    fname = f"{_a.mocha_dir}/fsew0_{i:03d}.ema"
    labname = f"{_a.mocha_dir}/fsew0_{i:03d}.lab"

    try:
        ema = read_ema_file(fname)  # shape: [N, 22]
        vowel_intervals = read_lab_file(labname)

        time = ema[:, 0]
        filtered_ema = extract_vowel_segments(ema, time, vowel_intervals)

        for x_name, y_name in selected_pairs:
            x_idx = channel_names.index(x_name)
            y_idx = channel_names.index(y_name)
            x_vals = filtered_ema[:, x_idx]
            y_vals = filtered_ema[:, y_idx]
            accumulated_data[(x_name, y_name)][0].extend(x_vals)
            accumulated_data[(x_name, y_name)][1].extend(y_vals)

    except Exception as e:
        print(f"Erreur avec {fname} : {e}")

# Affichage
fig, axes = plt.subplots(3, 2, figsize=(10, 12))
axes = axes.flatten()

for i, (label, (x_vals, y_vals)) in enumerate(accumulated_data.items()):
    if i >= len(axes):
        break
    axes[i].scatter(x_vals, y_vals, s=2, alpha=0.5)
    axes[i].set_title(f'{label.upper()} (X vs Y)')
    axes[i].axis('equal')

plt.tight_layout()
plt.show()

from sklearn.decomposition import PCA
from matplotlib.patches import Ellipse

def plot_pca_ellipse(ax, x_vals, y_vals, n_std=2.0, facecolor='none', edgecolor='red'):
    """Trace une ellipse correspondant à l'ajustement PCA d'un nuage de points"""
    data = np.vstack((x_vals, y_vals)).T
    pca = PCA(n_components=2)
    pca.fit(data)

    center = pca.mean_
    width, height = 2 * n_std * np.sqrt(pca.explained_variance_)
    angle = np.degrees(np.arctan2(pca.components_[0, 1], pca.components_[0, 0]))

    ellipse = Ellipse(center, width, height, angle=angle, 
                      facecolor=facecolor, edgecolor=edgecolor, lw=2)
    ax.add_patch(ellipse)

# Boucle d'affichage avec ellipses
fig, axs = plt.subplots(2, 3, figsize=(15, 10))
axs = axs.flatten()

for i, (label, (x_vals, y_vals)) in enumerate(accumulated_data.items()):
    ax = axs[i]
    ax.scatter(x_vals, y_vals, s=2, alpha=0.5)
    plot_pca_ellipse(ax, x_vals, y_vals, n_std=2.0)
    ax.set_title(f"{label.upper()}")
    ax.set_aspect('equal')
    ax.grid(True)

plt.tight_layout()
plt.show()
