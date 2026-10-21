import numpy as np
import matplotlib.pyplot as plt
import json
from scipy.io import loadmat
from scipy.linalg import svd, pinv
import scipy.io
import csv
import sys
import argparse
from pathlib import Path

# --- Configuration (CLI ; voir common/usc.py) ---
_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parent

_p = argparse.ArgumentParser(
    description="Conversion EMA -> ellipses/coord. polaires + animation GIF (capteurs TT/TD/TB/JAW/LIP/TNG).")
_p.add_argument("--mat", default=str(_REPO / "tests" / "usctimit_ema_f1_001_005.mat"),
                help="Fichier .mat USC-TIMIT (défaut : tests/usctimit_ema_f1_001_005.mat)")
_p.add_argument("--trans", default=str(_REPO / "tests" / "usctimit_ema_f1_001_005.trans"),
                help="Fichier .trans correspondant")
_p.add_argument("--clicks", default=str(_HERE / "ellipse_clicks_tng2.json"),
                help="JSON des triplets de clics (ellipses)")
_p.add_argument("--out-gif", default="animation_2points-phon2.gif")
_p.add_argument("--stride", type=int, default=1,
                help="Sous-échantillonnage des trames (ex. 10 : GIF 10x plus léger, vitesse réelle conservée avec --fps srate/stride)")
_p.add_argument("--fps", type=int, default=100,
                help="Images par seconde du GIF (défaut 100 = vitesse réelle à srate ~100 Hz)")
_args, _ = _p.parse_known_args()


def read_all_ema_from_usctimit(filepath):
    mat = scipy.io.loadmat(filepath)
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

        LIP = LL.copy()
        # LIP[:, 0] = UL[:, 1] - LL[:, 1]
        # LIP[:, 0] = np.sqrt(UL[:, 1]**2 + LL[:, 1]**2 + np.abs(UL[:, 0]**2 - LL[:, 0]**2))
        LIP[:, 0] = np.sqrt((UL[:, 1] - LL[:, 1])**2 + (UL[:, 0] - LL[:, 0])**2)
        LIP[:, 1] = (UL[:, 0] + LL[:, 0]) / 2
        TNG = np.zeros_like(TD)
        TNG[:, 0] = TT[:, 0]/ np.sqrt(TT[:, 0]**2 + TT[:, 1]**2)
        TNG[:, 1] = TD[:, 0]/ np.sqrt(TD[:, 0]**2 + TD[:, 1]**2)

        ema_blocks = {
            'TT': TT,     # np.array shape (N, dim)
            'TD': TD,
            'TB': TB,
            'JAW': JAW,
            'LIP': LIP,
            'TNG': TNG
        }
    except KeyError as e:
        print(f"⚠️ Clé manquante dans channel_dict: {e}")
        ema_blocks = {}

    return ema_blocks

def extract_phoneme_labels_per_frame(trans_path, n_frames, srate):
    """
    Associe à chaque trame un phonème issu du fichier .trans

    Args:
        trans_path (str): chemin vers le fichier .trans
        n_frames (int): nombre total de trames EMA
        srate (float): fréquence d’échantillonnage EMA

    Returns:
        phoneme_labels (list of str): liste de longueur n_frames avec le phonème actif
    """
    phoneme_labels = [''] * n_frames  # Initialisé vide

    with open(trans_path, 'r') as f:
        reader = csv.reader(f)
        for row in reader:
            if len(row) < 3:
                continue
            try:
                start_t = float(row[0])
                end_t = float(row[1])
                label = row[2].strip().lower()
                start_idx = int(start_t * srate)
                end_idx = int(end_t * srate)
                end_idx = min(end_idx, n_frames)  # Sécurité bornes
                for i in range(start_idx, end_idx):
                    phoneme_labels[i] = label
            except ValueError:
                continue  # Ignore lignes invalides

    return phoneme_labels

# --- 🔄 TRANSFORMATION POLAIRE ---
def triangle_orientation(p1, p2, p3):
    mat = np.array([[p1[0], p1[1], 1],
                    [p2[0], p2[1], 1],
                    [p3[0], p3[1], 1]])
    return np.linalg.det(mat)

# FONCTION REMPLACEE
# def r2_to_complex_transform_direct(p1, p2, p3):
    # x1, y1 = p3 # i/a/u en entrée
    # x2, y2 = p2
    # x3, y3 = p1
    # h = (x1 + x2 + x3) / 3
    # k = (y1 + y2 + y3) / 3
    # cx1r = np.zeros((2, 3))
    # cx1r[:, 0] = x1 - h, y1 - k
    # cx1r[:, 1] = x2 - h, y2 - k
    # cx1r[:, 2] = x3 - h, y3 - k
    # if triangle_orientation(cx1r[:, 0], cx1r[:, 1], cx1r[:, 2]) < 0:
        # cx1r = cx1r[:, [0, 2, 1]]
    # M = np.sqrt(2 / 3) * cx1r
    # Ur, S, _ = svd(M)
    # iM = pinv(np.diag(S)) @ Ur.T
    # icx1r = iM @ cx1r
    # phi1 = np.angle(icx1r[0, 0] + 1j * icx1r[1, 0])
    # arot = (np.pi / 3) - phi1
    # R = np.array([[np.cos(arot), -np.sin(arot)],
                  # [np.sin(arot), np.cos(arot)]])
    # def transform(x, y):
        # X = x - h
        # Y = y - k
        # real, imag = R @ iM @ np.array([X, Y])
        # return complex(real, imag)
    # return transform

# PAS UTILISEE
# def complex_to_r2_transform_direct(p1, p2, p3):
    # x1, y1 = p3  # même ordre que dans r2_to_complex_transform_direct
    # x2, y2 = p2
    # x3, y3 = p1
    # h = (x1 + x2 + x3) / 3
    # k = (y1 + y2 + y3) / 3
    # cx1r = np.zeros((2, 3))
    # cx1r[:, 0] = x1 - h, y1 - k
    # cx1r[:, 1] = x2 - h, y2 - k
    # cx1r[:, 2] = x3 - h, y3 - k
    # if triangle_orientation(cx1r[:, 0], cx1r[:, 1], cx1r[:, 2]) < 0:
        # cx1r = cx1r[:, [0, 2, 1]]
    # M = np.sqrt(2 / 3) * cx1r
    # Ur, S, _ = svd(M)
    # iM = pinv(np.diag(S)) @ Ur.T
    # icx1r = iM @ cx1r
    # phi1 = np.angle(icx1r[0, 0] + 1j * icx1r[1, 0])
    # arot = (np.pi / 3) - phi1
    # R = np.array([[np.cos(arot), -np.sin(arot)],
                  # [np.sin(arot), np.cos(arot)]])
    # T = R @ iM  # T : transformation directe (2×2)

    # # Inverse globale de la transformation
    # inv_T = np.linalg.inv(T)

    # def inverse_transform(C: complex):
        # real, imag = C.real, C.imag
        # X, Y = inv_T @ np.array([real, imag])
        # return X + h, Y + k  # recentrage inverse

    # return inverse_transform

def build_transform_trunc(p1, p2, p3):
    x1, y1 = p3
    x2, y2 = p2
    x3, y3 = p1

    # Barycentre
    h = (x1 + x2 + x3) / 3
    k = (y1 + y2 + y3) / 3

    # Centrage
    cx1r = np.zeros((2, 3))
    cx1r[:, 0] = x1 - h, y1 - k
    cx1r[:, 1] = x2 - h, y2 - k
    cx1r[:, 2] = x3 - h, y3 - k

    # Orientation cohérente
    if triangle_orientation(cx1r[:, 0], cx1r[:, 1], cx1r[:, 2]) < 0:
        cx1r = cx1r[:, [0, 2, 1]]

    # SVD
    M = np.sqrt(2 / 3) * cx1r
    Ur, S, _ = svd(M)
    iM = pinv(np.diag(S)) @ Ur.T
    icx1r = iM @ cx1r

    # Rotation pour aligner sur l’axe canonique
    phi1 = np.angle(icx1r[0, 0] + 1j * icx1r[1, 0])
    arot = (np.pi / 3) - phi1
    R = np.array([[np.cos(arot), -np.sin(arot)],
                  [np.sin(arot),  np.cos(arot)]])
    T = R @ iM  # Transformation complète vers ℂ

    def transform_trunc(x, y):
        X = x - h
        Y = y - k
        z = T @ np.array([X, Y])  # Complexe (real, imag)
        phase = np.arctan2(z[1], z[0])
        u = np.array([np.cos(phase), np.sin(phase)])
        X_trunc, Y_trunc = np.linalg.inv(T) @ u
        return X_trunc + h, Y_trunc + k

    return transform_trunc

# Fonction A GARDER et qui est utilisée dans ema2polar3e.py
# def ellipse_point_from_phase(p1, p2, p3, phase):
    # x1, y1 = p3  # Ordre cohérent avec i/a/u
    # x2, y2 = p2
    # x3, y3 = p1
    # h = (x1 + x2 + x3) / 3
    # k = (y1 + y2 + y3) / 3
    # cx1r = np.zeros((2, 3))
    # cx1r[:, 0] = x1 - h, y1 - k
    # cx1r[:, 1] = x2 - h, y2 - k
    # cx1r[:, 2] = x3 - h, y3 - k

    # # Orientation normale
    # if triangle_orientation(cx1r[:, 0], cx1r[:, 1], cx1r[:, 2]) < 0:
        # cx1r = cx1r[:, [0, 2, 1]]

    # # Matrice de forme
    # M = np.sqrt(2 / 3) * cx1r
    # Ur, S, _ = svd(M)
    # iM = pinv(np.diag(S)) @ Ur.T
    # icx1r = iM @ cx1r
    # phi1 = np.angle(icx1r[0, 0] + 1j * icx1r[1, 0])
    # arot = (np.pi / 3) - phi1
    # R = np.array([[np.cos(arot), -np.sin(arot)],
                  # [np.sin(arot),  np.cos(arot)]])
    # T = R @ iM

    # # Point de phase unitaire dans ℂ → R²
    # u = np.array([np.cos(phase), np.sin(phase)])
    # x, y = np.linalg.inv(T) @ u
    # return x + h, y + k

# --- 📁 CHARGEMENT DES CLICS ---
with open(_args.clicks, "r") as f:
    raw = json.load(f)
clicked_triplets = {k.upper(): [np.array(p) for p in v] for k, v in raw.items()}
print("✅ Clics chargés pour :", list(clicked_triplets.keys()))

# --- ⚙️ CHARGEMENT DES DONNÉES ---
def load_usctimit_channels(mat_path):
    mat = scipy.io.loadmat(mat_path)
    ema_key = [k for k in mat.keys() if not k.startswith("__")][0]
    ema_struct = mat[ema_key]

    channel_dict = {}
    for i in range(ema_struct.shape[1]):
        name = ema_struct[0, i]['NAME'][0]
        if name != 'AUDIO':
            srate = float(ema_struct[0, i]['SRATE'][0][0])
            signal = np.array(ema_struct[0, i]['SIGNAL'])[:, :2]
            channel_dict[name] = signal
    return channel_dict, srate

# --- 📐 CALCUL LIP ---
def compute_lip(UL, LL):
    UL = UL[:, :2]
    LL = LL[:, :2]
    LIP = np.zeros_like(LL)
    LIP[:, 1] = np.sqrt((UL[:, 1] - LL[:, 1])**2 + (UL[:, 0] - LL[:, 0])**2)  # Distance verticale
    LIP[:, 0] = (UL[:, 0] + LL[:, 0]) / 2  # Moyenne horizontale
    return LIP

def compute_tng(TT, TD):
    TT = TT[:, :2]
    TD = TD[:, :2]
    TNG = np.zeros_like(TD)
    TNG[:, 0] = TT[:, 0]/ np.sqrt(TT[:, 0]**2 + TT[:, 1]**2)
    # TNG[:, 1] = TB[:, 0]/ np.sqrt(TB[:, 0]**2 + TB[:, 1]**2)
    TNG[:, 1] = TD[:, 0]/ np.sqrt(TD[:, 0]**2 + TD[:, 1]**2)
    return TNG

# --- 📊 CALCUL DES PHASES ---
def make_transformed_signals(channel_dict, clicked_triplets, transform_fn):
    noms_in = ['TT', 'TD', 'TB', 'JAW', 'UL', 'LL']
    noms_out = ['TT', 'TD', 'TB', 'JAW', 'LIP', 'TNG']
    datas_dict = {}

    for name in noms_in:
        signal = np.asarray(channel_dict[name])

        if signal.dtype == 'object':
            signal = np.vstack(signal)

        datas_dict[name] = signal[:, :2]

    # Calculer LIP à partir de UL et LL
    datas_dict['LIP'] = compute_lip(datas_dict['UL'], datas_dict['LL'])

    # Calculer TNG à partir de TT et TB
    datas_dict['TNG'] = compute_tng(datas_dict['TT'], datas_dict['TD'])

    # Liste des données à tracer selon noms_out
    datas = [datas_dict[n] for n in noms_out]
    
    labels_to_plot = list(clicked_triplets.keys())
    n = len(labels_to_plot)
    
    signals = []

    for i, label in enumerate(noms_out):
        data = datas[i]
        time = np.arange(len(data))

        if label not in clicked_triplets:
            print(f"⚠️ Triplet manquant pour {label}")
            continue

        p1, p2, p3 = clicked_triplets[label]
        transform = transform_fn(p1, p2, p3)

        pt_ellipse = np.array([transform(x, y) for x, y in data])
        signals.append(pt_ellipse)
             
    return np.array(signals), np.array(datas)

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

def plot_raw_signals_with_ellipses(channel_dict, clicked_triplets):     
    noms_in = ['TT', 'TD', 'TB', 'JAW', 'UL', 'LL']
    noms_out = ['TT', 'TD', 'TB', 'JAW', 'LIP', 'TNG']
    datas_dict = {}

    for name in noms_in:
        signal = np.asarray(channel_dict[name])
        if signal.dtype == 'object':
            signal = np.vstack(signal)
        datas_dict[name] = signal[:, :2]

    fig, axs = plt.subplots(2, 3, figsize=(15, 10))
    axes = axs.flatten()

    for i, label in enumerate(noms_out):
        if label == 'LIP':
            data = compute_lip(datas_dict['UL'], datas_dict['LL'])
        elif label == 'TNG':
            data = compute_tng(datas_dict['TT'], datas_dict['TD'])
        else:
            data = datas_dict[label]

        ax = axes[i]

        ax.plot(data[:, 0], data[:, 1], lw=0.5, color='gray', label='Signal')

        if label in clicked_triplets:
            p1, p2, p3 = clicked_triplets[label]
            theta = np.linspace(0, 2 * np.pi, 200)
            ellipse = draw_ellipse_from_three_points_direct(p1, p2, p3, theta)
            ax.plot(ellipse[:, 0], ellipse[:, 1], 'r--', lw=1.5, label='Ellipse')

        ax.set_title(label)
        ax.axis('equal')
        ax.legend()

    plt.tight_layout()
    # plt.show()
    return fig, axes

# --- 🧪 UTILISATION ---
# Remplace ceci par ton propre chemin + fonction de transformation
mat_path = _args.mat
trans_path = _args.trans
channel_dict, srate = load_usctimit_channels(mat_path)
fig, axes = plot_raw_signals_with_ellipses(channel_dict, clicked_triplets)

# clicked_triplets = {'TT': (..,..,..), ...}
# transform_fn = r2_to_complex_transform_direct
pts, datas = make_transformed_signals(channel_dict, clicked_triplets, build_transform_trunc)

phoneme_labels = extract_phoneme_labels_per_frame(
    trans_path=trans_path,
    n_frames = pts.shape[1],
    srate=srate
)

# Sous-échantillonnage optionnel (allège le GIF ; vitesse réelle si fps = srate/stride)
if _args.stride > 1:
    phoneme_labels = phoneme_labels[::_args.stride]
    pts = pts[:, ::_args.stride]
    datas = datas[:, ::_args.stride]

# Solution d'animation gif
import matplotlib.animation as animation
from matplotlib.animation import PillowWriter

N = pts.shape[1]  # Nombre de frames (ex: 228)
lines = []    # Points mobiles sur ellipse (rouges)
lines2 = []   # Points mobiles sur données (bleus)

# Initialisation des points dans les 6 subplots
for ax in axes:
    line, = ax.plot([], [], 'ro', markersize=5)  # point rouge = ellipse
    line2, = ax.plot([], [], 'bo', markersize=5) # point bleu = données
    lines.append(line)
    lines2.append(line2)

# 1. Avant animation
# text_annotation = fig.text(0.5, 0.50, '', ha='center', va='center', fontsize=20)
# plt.tight_layout(rect=(0, 0, 1, 0.88))  # Réserve l'espace pour le texte
coin = 0
if coin:
    text_annotations = []
    for ax in axes:
        # Position relative dans le coin supérieur gauche de chaque subplot
        txt = ax.text(0.05, 0.95, '', transform=ax.transAxes,
                      fontsize=20, verticalalignment='top')
        text_annotations.append(txt)
else:   
    text_annotations = []
    for ax in axes:
        # Position provisoire, on la mettra à jour dynamiquement
        txt = ax.text(0, 0, '', fontsize=20, color='black', ha='center', va='bottom')
        text_annotations.append(txt)

def update(frame):
    for i, (label, (p1, p2, p3)) in enumerate(clicked_triplets.items()):
        # Point sur l’ellipse
        # Phase → point sur ellipse
        x_ellipse, y_ellipse = pts[i][frame % N]
        # Donnée brute → point bleu
        x_data, y_data = datas[i][frame % N]
        # # Mise à jour des positions
        lines[i].set_data([x_ellipse], [y_ellipse])
        lines2[i].set_data([x_data], [y_data])

        if coin:
            # Texte du phonème
            phon = phoneme_labels[frame % N]
            ext_annotations[i].set_text(f"{phon}")
        else:   
            # Mise à jour du texte juste au-dessus du point rouge
            phon = phoneme_labels[frame % N]
            # text_annotations[i].set_position((x_ellipse, y_ellipse + 0.5))  # Ajuste le +0.5 si nécessaire
            # text_annotations[i].set_text(phon)
            # Obtenir la hauteur de l’axe pour un offset relatif
            ax = axes[i]
            ymin, ymax = ax.get_ylim()
            offset = 0.05 * (ymax - ymin)  # 5% de la hauteur du subplot
            text_annotations[i].set_position((x_ellipse, y_ellipse + offset))
            text_annotations[i].set_text(phon)

    return lines + lines2 + text_annotations

# # Fonction de mise à jour pour chaque frame
# def update(frame):
    # for i, (label, (p1, p2, p3)) in enumerate(clicked_triplets.items()):
        # # Phase → point sur ellipse
        # x_ellipse, y_ellipse = pts[i][frame % N]
        # # Donnée brute → point bleu
        # x_data, y_data = datas[i][frame % N]

        # # Mise à jour des positions
        # lines[i].set_data([x_ellipse], [y_ellipse])
        # lines2[i].set_data([x_data], [y_data])

    # return lines + lines2

# Animation
ani = animation.FuncAnimation(
    fig,
    update,
    frames=N,
    blit=True,
    interval=50
)

# Affichage ou sauvegarde
ani.save(_args.out_gif, writer=PillowWriter(fps=_args.fps))
# plt.show()

# N = phases.shape[1]  
# lines = []


# # Initialisation des points mobiles
# for ax in axes:
    # line, = ax.plot([], [], 'ro', markersize=5)
    # lines.append(line)

# # Fonction appelée à chaque frame pour animer les 6 points
# def update(frame):
    # for i, (label, (p1, p2, p3)) in enumerate(clicked_triplets.items()):
        # phase = phases[i][frame % N]
        # pt = ellipse_point_from_phase(p1, p2, p3, phase)
        # lines[i].set_data([pt[0]], [pt[1]])
    # return lines

# # Animation
# ani = animation.FuncAnimation(fig, update, frames=N, blit=True, interval=50)

# # Sauvegarde en .gif (remplace le chemin par un local si besoin)
# ani.save("animation_ellipses2.gif", writer=PillowWriter(fps=20))
# # plt.show()



# Supposons que vous ayez déjà :
# - fig : votre figure avec les 6 subplots
# - update : votre fonction de mise à jour pour chaque frame
# - frames : nombre d'images (typiquement len(phases))
# - artists_init : les éléments graphiques à animer

# ani = animation.FuncAnimation(
    # fig,
    # update,
    # frames=len(phases),  # ou une autre longueur selon vos données
    # blit=True,
    # interval=50
# )

# Sauvegarde en .gif avec PillowWriter
# ani.save("animation_ellipses.gif", writer=PillowWriter(fps=20))
