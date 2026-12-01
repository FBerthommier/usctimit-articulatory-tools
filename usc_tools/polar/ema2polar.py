import numpy as np
import matplotlib.pyplot as plt
import json
from scipy.linalg import svd, pinv
import scipy.io
import csv
import argparse
from pathlib import Path

# --- Configuration (CLI; see common/usc.py) ---
_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parent

_p = argparse.ArgumentParser(
    description="EMA -> ellipses/polar coords conversion + GIF animation (TT/TD/TB/JAW/LIP/TNG sensors).")
_p.add_argument("--mat", default=str(_REPO / "tests" / "usctimit_ema_f1_001_005.mat"),
                help="USC-TIMIT .mat file (default: tests/usctimit_ema_f1_001_005.mat)")
_p.add_argument("--trans", default=str(_REPO / "tests" / "usctimit_ema_f1_001_005.trans"),
                help="Matching .trans file")
_p.add_argument("--clicks", default=str(_HERE / "ellipse_clicks_tng2.json"),
                help="JSON of click triplets (ellipses)")
_p.add_argument("--out-gif", default="animation_2points-phon2.gif")
_p.add_argument("--stride", type=int, default=1,
                help="Frame subsampling (e.g. 10: GIF 10x lighter, real speed preserved with --fps srate/stride)")
_p.add_argument("--fps", type=int, default=100,
                help="Frames per second of the GIF (default 100 = real speed at srate ~100 Hz)")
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
        print(f"⚠️ Missing key in channel_dict: {e}")
        ema_blocks = {}

    return ema_blocks

def extract_phoneme_labels_per_frame(trans_path, n_frames, srate):
    """
    Assign to each frame a phoneme from the .trans file

    Args:
        trans_path (str): path to the .trans file
        n_frames (int): total number of EMA frames
        srate (float): EMA sampling rate

    Returns:
        phoneme_labels (list of str): list of length n_frames with the active phoneme
    """
    phoneme_labels = [''] * n_frames  # Initialized empty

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
                end_idx = min(end_idx, n_frames)  # Bounds safety
                for i in range(start_idx, end_idx):
                    phoneme_labels[i] = label
            except ValueError:
                continue  # Ignore invalid lines

    return phoneme_labels

# --- 🔄 POLAR TRANSFORMATION ---
def triangle_orientation(p1, p2, p3):
    mat = np.array([[p1[0], p1[1], 1],
                    [p2[0], p2[1], 1],
                    [p3[0], p3[1], 1]])
    return np.linalg.det(mat)

# REPLACED FUNCTION
# def r2_to_complex_transform_direct(p1, p2, p3):
    # x1, y1 = p3 # i/a/u as input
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

# NOT USED
# def complex_to_r2_transform_direct(p1, p2, p3):
    # x1, y1 = p3  # same order as in r2_to_complex_transform_direct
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
    # T = R @ iM  # T: forward transformation (2×2)

    # # Global inverse of the transformation
    # inv_T = np.linalg.inv(T)

    # def inverse_transform(C: complex):
        # real, imag = C.real, C.imag
        # X, Y = inv_T @ np.array([real, imag])
        # return X + h, Y + k  # inverse recentering

    # return inverse_transform

def build_transform_trunc(p1, p2, p3):
    x1, y1 = p3
    x2, y2 = p2
    x3, y3 = p1

    # Barycenter
    h = (x1 + x2 + x3) / 3
    k = (y1 + y2 + y3) / 3

    # Centering
    cx1r = np.zeros((2, 3))
    cx1r[:, 0] = x1 - h, y1 - k
    cx1r[:, 1] = x2 - h, y2 - k
    cx1r[:, 2] = x3 - h, y3 - k

    # Consistent orientation
    if triangle_orientation(cx1r[:, 0], cx1r[:, 1], cx1r[:, 2]) < 0:
        cx1r = cx1r[:, [0, 2, 1]]

    # SVD
    M = np.sqrt(2 / 3) * cx1r
    Ur, S, _ = svd(M)
    iM = pinv(np.diag(S)) @ Ur.T
    icx1r = iM @ cx1r

    # Rotation to align with the canonical axis
    phi1 = np.angle(icx1r[0, 0] + 1j * icx1r[1, 0])
    arot = (np.pi / 3) - phi1
    R = np.array([[np.cos(arot), -np.sin(arot)],
                  [np.sin(arot),  np.cos(arot)]])
    T = R @ iM  # Complete transformation to ℂ

    def transform_trunc(x, y):
        X = x - h
        Y = y - k
        z = T @ np.array([X, Y])  # Complex (real, imag)
        phase = np.arctan2(z[1], z[0])
        u = np.array([np.cos(phase), np.sin(phase)])
        X_trunc, Y_trunc = np.linalg.inv(T) @ u
        return X_trunc + h, Y_trunc + k

    return transform_trunc

# Function TO KEEP, used in ema2polar3e.py
# def ellipse_point_from_phase(p1, p2, p3, phase):
    # x1, y1 = p3  # Order consistent with i/a/u
    # x2, y2 = p2
    # x3, y3 = p1
    # h = (x1 + x2 + x3) / 3
    # k = (y1 + y2 + y3) / 3
    # cx1r = np.zeros((2, 3))
    # cx1r[:, 0] = x1 - h, y1 - k
    # cx1r[:, 1] = x2 - h, y2 - k
    # cx1r[:, 2] = x3 - h, y3 - k

    # # Normal orientation
    # if triangle_orientation(cx1r[:, 0], cx1r[:, 1], cx1r[:, 2]) < 0:
        # cx1r = cx1r[:, [0, 2, 1]]

    # # Shape matrix
    # M = np.sqrt(2 / 3) * cx1r
    # Ur, S, _ = svd(M)
    # iM = pinv(np.diag(S)) @ Ur.T
    # icx1r = iM @ cx1r
    # phi1 = np.angle(icx1r[0, 0] + 1j * icx1r[1, 0])
    # arot = (np.pi / 3) - phi1
    # R = np.array([[np.cos(arot), -np.sin(arot)],
                  # [np.sin(arot),  np.cos(arot)]])
    # T = R @ iM

    # # Unit-phase point in ℂ → R²
    # u = np.array([np.cos(phase), np.sin(phase)])
    # x, y = np.linalg.inv(T) @ u
    # return x + h, y + k

# --- 📁 LOADING THE CLICKS ---
with open(_args.clicks, "r") as f:
    raw = json.load(f)
clicked_triplets = {k.upper(): [np.array(p) for p in v] for k, v in raw.items()}
print("✅ Clicks loaded for:", list(clicked_triplets.keys()))

# --- ⚙️ LOADING THE DATA ---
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

# --- 📐 LIP COMPUTATION ---
def compute_lip(UL, LL):
    UL = UL[:, :2]
    LL = LL[:, :2]
    LIP = np.zeros_like(LL)
    LIP[:, 1] = np.sqrt((UL[:, 1] - LL[:, 1])**2 + (UL[:, 0] - LL[:, 0])**2)  # Vertical distance
    LIP[:, 0] = (UL[:, 0] + LL[:, 0]) / 2  # Horizontal mean
    return LIP

def compute_tng(TT, TD):
    TT = TT[:, :2]
    TD = TD[:, :2]
    TNG = np.zeros_like(TD)
    TNG[:, 0] = TT[:, 0]/ np.sqrt(TT[:, 0]**2 + TT[:, 1]**2)
    # TNG[:, 1] = TB[:, 0]/ np.sqrt(TB[:, 0]**2 + TB[:, 1]**2)
    TNG[:, 1] = TD[:, 0]/ np.sqrt(TD[:, 0]**2 + TD[:, 1]**2)
    return TNG

# --- 📊 PHASE COMPUTATION ---
def make_transformed_signals(channel_dict, clicked_triplets, transform_fn):
    names_in = ['TT', 'TD', 'TB', 'JAW', 'UL', 'LL']
    names_out = ['TT', 'TD', 'TB', 'JAW', 'LIP', 'TNG']
    datas_dict = {}

    for name in names_in:
        signal = np.asarray(channel_dict[name])

        if signal.dtype == 'object':
            signal = np.vstack(signal)

        datas_dict[name] = signal[:, :2]

    # Compute LIP from UL and LL
    datas_dict['LIP'] = compute_lip(datas_dict['UL'], datas_dict['LL'])

    # Compute TNG from TT and TB
    datas_dict['TNG'] = compute_tng(datas_dict['TT'], datas_dict['TD'])

    # List of data to plot according to names_out
    datas = [datas_dict[n] for n in names_out]

    signals = []
    matched_labels = []

    for i, label in enumerate(names_out):
        data = datas[i]

        if label not in clicked_triplets:
            print(f"⚠️ Missing triplet for {label}")
            continue

        p1, p2, p3 = clicked_triplets[label]
        transform = transform_fn(p1, p2, p3)

        pt_ellipse = np.array([transform(x, y) for x, y in data])
        signals.append(pt_ellipse)
        matched_labels.append(label)

    # keep pts/datas row-aligned on the matched labels only: the GIF
    # update loop indexes both with the same i (legacy clicks files use
    # the UL/LL naming and only match a subset of the LIP/TNG outputs)
    kept = [names_out.index(l) for l in matched_labels]
    return np.array(signals), np.array([datas[i] for i in kept]), matched_labels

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
    names_in = ['TT', 'TD', 'TB', 'JAW', 'UL', 'LL']
    names_out = ['TT', 'TD', 'TB', 'JAW', 'LIP', 'TNG']
    datas_dict = {}

    for name in names_in:
        signal = np.asarray(channel_dict[name])
        if signal.dtype == 'object':
            signal = np.vstack(signal)
        datas_dict[name] = signal[:, :2]

    fig, axs = plt.subplots(2, 3, figsize=(15, 10))
    axes = axs.flatten()

    for i, label in enumerate(names_out):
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

# --- 🧪 USAGE ---
# Replace this with your own path + transformation function
mat_path = _args.mat
trans_path = _args.trans
channel_dict, srate = load_usctimit_channels(mat_path)
fig, axes = plot_raw_signals_with_ellipses(channel_dict, clicked_triplets)

# clicked_triplets = {'TT': (..,..,..), ...}
# transform_fn = r2_to_complex_transform_direct
pts, datas, matched_labels = make_transformed_signals(channel_dict, clicked_triplets, build_transform_trunc)

phoneme_labels = extract_phoneme_labels_per_frame(
    trans_path=trans_path,
    n_frames = pts.shape[1],
    srate=srate
)

# Optional subsampling (lightens the GIF; real speed if fps = srate/stride)
if _args.stride > 1:
    phoneme_labels = phoneme_labels[::_args.stride]
    pts = pts[:, ::_args.stride]
    datas = datas[:, ::_args.stride]

# GIF animation solution
import matplotlib.animation as animation
from matplotlib.animation import PillowWriter

N = pts.shape[1]  # Number of frames (e.g. 228)
lines = []    # Moving points on the ellipse (red)
lines2 = []   # Moving points on the data (blue)

# Initialize the points in the 6 subplots
for ax in axes:
    line, = ax.plot([], [], 'ro', markersize=5)  # red point = ellipse
    line2, = ax.plot([], [], 'bo', markersize=5) # blue point = data
    lines.append(line)
    lines2.append(line2)

# 1. Before animation
# text_annotation = fig.text(0.5, 0.50, '', ha='center', va='center', fontsize=20)
# plt.tight_layout(rect=(0, 0, 1, 0.88))  # Reserve space for the text
coin = 0
if coin:
    text_annotations = []
    for ax in axes:
        # Relative position in the top-left corner of each subplot
        txt = ax.text(0.05, 0.95, '', transform=ax.transAxes,
                      fontsize=20, verticalalignment='top')
        text_annotations.append(txt)
else:
    text_annotations = []
    for ax in axes:
        # Provisional position, will be updated dynamically
        txt = ax.text(0, 0, '', fontsize=20, color='black', ha='center', va='bottom')
        text_annotations.append(txt)

def update(frame):
    for i, label in enumerate(matched_labels):
        # Point on the ellipse
        # Phase → point on the ellipse
        x_ellipse, y_ellipse = pts[i][frame % N]
        # Raw data → blue point
        x_data, y_data = datas[i][frame % N]
        # # Update the positions
        lines[i].set_data([x_ellipse], [y_ellipse])
        lines2[i].set_data([x_data], [y_data])

        if coin:
            # Phoneme text
            phon = phoneme_labels[frame % N]
            text_annotations[i].set_text(f"{phon}")
        else:
            # Update the text just above the red point
            phon = phoneme_labels[frame % N]
            # text_annotations[i].set_position((x_ellipse, y_ellipse + 0.5))  # Adjust the +0.5 if needed
            # text_annotations[i].set_text(phon)
            # Get the axis height for a relative offset
            ax = axes[i]
            ymin, ymax = ax.get_ylim()
            offset = 0.05 * (ymax - ymin)  # 5% of the subplot height
            text_annotations[i].set_position((x_ellipse, y_ellipse + offset))
            text_annotations[i].set_text(phon)

    return lines + lines2 + text_annotations

# # Update function for each frame
# def update(frame):
    # for i, (label, (p1, p2, p3)) in enumerate(clicked_triplets.items()):
        # # Phase → point on the ellipse
        # x_ellipse, y_ellipse = pts[i][frame % N]
        # # Raw data → blue point
        # x_data, y_data = datas[i][frame % N]

        # # Update the positions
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

# Display or save
ani.save(_args.out_gif, writer=PillowWriter(fps=_args.fps))
# plt.show()

# N = phases.shape[1]
# lines = []


# # Initialize the moving points
# for ax in axes:
    # line, = ax.plot([], [], 'ro', markersize=5)
    # lines.append(line)

# # Function called at each frame to animate the 6 points
# def update(frame):
    # for i, (label, (p1, p2, p3)) in enumerate(clicked_triplets.items()):
        # phase = phases[i][frame % N]
        # pt = ellipse_point_from_phase(p1, p2, p3, phase)
        # lines[i].set_data([pt[0]], [pt[1]])
    # return lines

# # Animation
# ani = animation.FuncAnimation(fig, update, frames=N, blit=True, interval=50)

# # Save as .gif (replace the path with a local one if needed)
# ani.save("animation_ellipses2.gif", writer=PillowWriter(fps=20))
# # plt.show()



# Assume you already have:
# - fig: your figure with the 6 subplots
# - update: your update function for each frame
# - frames: number of images (typically len(phases))
# - artists_init: the graphic elements to animate

# ani = animation.FuncAnimation(
    # fig,
    # update,
    # frames=len(phases),  # or another length depending on your data
    # blit=True,
    # interval=50
# )

# Save as .gif with PillowWriter
# ani.save("animation_ellipses.gif", writer=PillowWriter(fps=20))
