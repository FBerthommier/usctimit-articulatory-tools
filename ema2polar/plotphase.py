import os
import numpy as np
import scipy.io
import matplotlib.pyplot as plt
import csv
import json
from scipy.linalg import svd, pinv
from sklearn.decomposition import PCA
import matplotlib.patches as patches


# =================================================================
# 1. DATA LOADING AND PREPROCESSING 
# =================================================================

# --- Configuration (CLI / environment variables; see common/usc.py) ---
import sys
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.usc import usc_dir

_p = argparse.ArgumentParser(description="EMA polar phases: i/a/u distributions and separation.")
_p.add_argument("--usc-timit-root", default=None)
_p.add_argument("--speaker", default="F1")
_p.add_argument("--n-max", type=int, default=460, help="Last sentence processed (step of 5)")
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

# Replace the vowels with consonants
# voyelles_cibles = {
    # 'i': ['f'],
    # 'a': ['s'],
    # 'u': ['sh']
# }

# voyelles_cibles = {
    # 'i': ['p','b', 'm'],
    # 'a': ['t','d','n'],
    # 'u': ['k','g']
# }

for start in range(1, n_max, 5):
    end = start + 4
    name = f"usctimit_ema_{_a.speaker.lower()}_{start:03d}_{end:03d}"
    mat_path = os.path.join(base_path, f"mat/{name}.mat")
    trans_path = os.path.join(base_path, f"trans/{name}.trans")

    if not os.path.exists(mat_path) or not os.path.exists(trans_path):
        print(f"❌ Missing file(s) for {name}")
        continue

    try:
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

        # NaN check and processing
        has_nan = False
        articulators = ['TT', 'TB', 'TD', 'JAW', 'UL', 'LL']
        
        for art in articulators:
            if art in channel_dict:
                signal = channel_dict[art]['signal']
                if signal.size > 0:
                    # Check NaNs only on the first 2 columns (x,y)
                    if np.isnan(signal[:, :2]).any():
                        has_nan = True
                        print(f"⚠️ NaNs detected in {name} for {art} - replaced with the mean")
                        
                        # Compute the mean of the non-NaN values
                        mean_x = np.nanmean(signal[:, 0])
                        mean_y = np.nanmean(signal[:, 1])
                        
                        # Replace the NaNs
                        nan_mask_x = np.isnan(signal[:, 0])
                        nan_mask_y = np.isnan(signal[:, 1])
                        
                        signal[nan_mask_x, 0] = mean_x
                        signal[nan_mask_y, 1] = mean_y
                        
                        # Update in the dictionary
                        channel_dict[art]['signal'] = signal
        
        # Extract the signals after NaN processing
        TT = channel_dict['TT']['signal'][:, :2]
        TB = channel_dict['TB']['signal'][:, :2]
        TD = channel_dict['TD']['signal'][:, :2]
        JAW = channel_dict['JAW']['signal'][:, :2]
        UL = channel_dict['UL']['signal'][:, :2]
        LL = channel_dict['LL']['signal'][:, :2]
        LIP = np.zeros_like(LL)
        LIP[:, 0] = np.sqrt((UL[:, 1] - LL[:, 1])**2 + (UL[:, 0] - LL[:, 0])**2)
        LIP[:, 1] = (UL[:, 0] + LL[:, 0]) / 2
        TNG = np.zeros_like(TB)
        TNG[:, 0] = np.sqrt(TT[:, 0]**2 + TT[:, 1]**2)
        TNG[:, 1] = np.sqrt(TB[:, 0]**2 + TB[:, 1]**2)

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
                    print(f"⚠️ Frame out of bounds {mid_idx} in {name}")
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
        print(f"⚠️ Missing channels in {name}: {e}")
        continue
    except Exception as e:
        print(f"🚨 Critical error in {name}: {e}")
        continue

# for start in range(1, n_max, 5):
    # end = start + 4
    # name = f"usctimit_ema_f1_{start:03d}_{end:03d}"
    # mat_path = os.path.join(base_path, f"mat/{name}.mat")
    # trans_path = os.path.join(base_path, f"trans/{name}.trans")

    # if not os.path.exists(mat_path) or not os.path.exists(trans_path):
        # print(f"❌ Missing file(s) for {name}")
        # continue

    # mat = scipy.io.loadmat(mat_path)
    # ema_key = [k for k in mat.keys() if not k.startswith("__")][0]
    # ema_struct = mat[ema_key]

    # channel_dict = {}
    # for i in range(ema_struct.shape[1]):
        # name_chan = ema_struct[0, i]['NAME'][0]
        # if name_chan != 'AUDIO':
            # srate = float(ema_struct[0, i]['SRATE'][0][0])
            # signal = np.array(ema_struct[0, i]['SIGNAL'])
            # channel_dict[name_chan] = {'srate': srate, 'signal': signal}

    # try:
        # TT = channel_dict['TT']['signal'][:, :2]
        # TB = channel_dict['TB']['signal'][:, :2]
        # TD = channel_dict['TD']['signal'][:, :2]
        # JAW = channel_dict['JAW']['signal'][:, :2]
        # UL = channel_dict['UL']['signal'][:, :2]
        # LL = channel_dict['LL']['signal'][:, :2]

        # if np.isnan(TT).any() or np.isnan(TB).any() or np.isnan(TD).any() or np.isnan(JAW).any or np.isnan(UL).any or np.isnan(LL).any():
            # print(f"⚠️ NaNs detected in {name} – skipped")
            # continue

        # n_frames = TT.shape[0]
        # srate = channel_dict['TT']['srate']

        # mask_i = np.zeros(n_frames, dtype=bool)
        # mask_a = np.zeros(n_frames, dtype=bool)
        # mask_u = np.zeros(n_frames, dtype=bool)

        # with open(trans_path, 'r') as f:
            # reader = csv.reader(f)
            # for row in reader:
                # if len(row) < 3:
                    # continue
                # start_t, end_t, phn = float(row[0]), float(row[1]), row[2].strip().lower()
                # mid_idx = int(((start_t + end_t) / 2) * srate)
                # if mid_idx >= n_frames:
                    # print(f"⚠️ Frame out of bounds {mid_idx} in {name}")
                    # continue

                # if phn in voyelles_cibles['i']:
                    # mask_i[mid_idx] = True
                # elif phn in voyelles_cibles['a']:
                    # mask_a[mid_idx] = True
                # elif phn in voyelles_cibles['u']:
                    # mask_u[mid_idx] = True

        # TT_all.append(TT)
        # TB_all.append(TB)
        # TD_all.append(TD)
        # JAW_all.append(JAW)
        # UL_all.append(UL)
        # LL_all.append(LL)
        # mask_i_all.append(mask_i)
        # mask_a_all.append(mask_a)
        # mask_u_all.append(mask_u)

    # except KeyError as e:
        # print(f"⚠️ Missing channels in {name}: {e}")
        # continue

# Final concatenation
TT = np.concatenate(TT_all)
TB = np.concatenate(TB_all)
TD = np.concatenate(TD_all)
JAW = np.concatenate(JAW_all)
LIP = np.concatenate(LIP_all)
TNG = np.concatenate(TNG_all)

# =================================================================
# 2. DATA STRUCTURE CREATION
# =================================================================

# Complete structure with all the data
all_data_dict = {
    'TT': TT,
    'TD': TD,
    'TB': TB,
    'JAW': JAW,
    'LIP': LIP,
    'TNG': TNG
}

mask_i = np.concatenate(mask_i_all)
mask_a = np.concatenate(mask_a_all)
mask_u = np.concatenate(mask_u_all)

# Filtered structure for the vowels
channel_dict_voyelles = {
    'i': {
        'TT': TT[mask_i],
        'TD': TD[mask_i],
        'TB': TB[mask_i],
        'JAW': JAW[mask_i],
        'LIP': LIP[mask_i],
        'TNG': TNG[mask_i]
    },
    'a': {
        'TT': TT[mask_a],
        'TD': TD[mask_a],
        'TB': TB[mask_a],
        'JAW': JAW[mask_a],
        'LIP': LIP[mask_a],
        'TNG': TNG[mask_a]
    },
    'u': {
        'TT': TT[mask_u],
        'TD': TD[mask_u],
        'TB': TB[mask_u],
        'JAW': JAW[mask_u],
        'LIP': LIP[mask_u],
        'TNG': TNG[mask_u]
    }
}

print("Concatenation done")
# Now global_data contains all the concatenated signals
# global_labels contains all the global indices corresponding to the vowels
# print(np.size(mask_u))

# --- Corrected version of build_transform_pca ---
def build_pca_object(data):
    """
    Compute and return a complete PCA object with an integrated transformation function
    
    Args:
        data: ndarray (N, 2) - articulatory data
        
    Returns:
        pca_obj: object with PCA attributes + transform_point method
    """
    pca = PCA(n_components=2)
    pca.fit(data)
    
    # Add the transformation function to the PCA object
    def transform_point(x, y):
        point = np.array([x, y])
        centered = point - pca.mean_
        proj = pca.components_ @ centered
        phase = np.arctan2(proj[1], proj[0])
        return phase % (2 * np.pi)
    
    pca.transform_point = transform_point
    return pca


# To also display the non-vowels in gray
def afficher_toutes_donnees_avec_ellipses(all_data_dict, channel_dict_voyelles, 
                                         clicked_triplets=None, pca_objects=None, 
                                         couleurs={'i': 'blue', 'a': 'green', 'u': 'orange'},
                                         title="Articulatory data with reference ellipses"):
    """Extended version showing all the data in a gray background"""
    noms = ['TT', 'TD', 'TB', 'JAW', 'LIP', 'TNG']
    voyelles = list(channel_dict_voyelles.keys())
    
    fig, axs = plt.subplots(2, 3, figsize=(15, 10))
    axes_dict = {
        'TT': axs[0, 0],
        'TD': axs[0, 1],
        'TB': axs[0, 2],
        'JAW': axs[1, 0],
        'LIP': axs[1, 1],
        'TNG': axs[1, 2]
    }
    
    # Ellipse configuration
    ellipse_styles = {
        '3points': {'edgecolor': 'red', 'linestyle': '--', 'fill': False, 'label': 'Ellipse 3 points'},
        'pca': {'edgecolor': 'purple', 'linestyle': '-', 'fill': False, 'label': 'Ellipse PCA'}
    }
    
    # Loop over all the articulators
    for param in noms:
        ax = axes_dict[param]
        
        # 1. Plot ALL the data in a gray background
        all_data = all_data_dict[param]
        ax.plot(all_data[:, 0], all_data[:, 1], '.', 
                markersize=1, color='lightgray', alpha=0.3, label='All data')
        
        # 2. Plot the vowels on top
        for voy in voyelles:
            data = channel_dict_voyelles[voy][param]
            ax.plot(data[:, 0], data[:, 1], 'o', markersize=3, 
                    label=f'/{voy}/', color=couleurs[voy])
        
        # 3. Draw the 3-point ellipse if available
        if clicked_triplets and param in clicked_triplets:
            p1, p2, p3 = clicked_triplets[param]
            
            # Plot the reference points
            ax.plot([p1[0], p2[0], p3[0]], [p1[1], p2[1], p3[1]], 
                    'rs', markersize=8, label='Reference points')
            
            # Draw the ellipse
            theta = np.linspace(0, 2*np.pi, 100)
            ellipse_points = draw_ellipse_from_three_points_direct(p1, p2, p3, theta)
            ax.plot(ellipse_points[:, 0], ellipse_points[:, 1], 
                    color=ellipse_styles['3points']['edgecolor'],
                    linestyle=ellipse_styles['3points']['linestyle'],
                    label=ellipse_styles['3points']['label'])
        
        # 4. Draw the PCA ellipse if available
        if pca_objects and param in pca_objects:
            pca = pca_objects[param]
            
            # Create a 2-standard-deviation ellipse (95% confidence)
            angle = np.arctan2(pca.components_[0, 1], pca.components_[0, 0])
            angle = 180 * angle / np.pi  # Conversion to degrees
            width = 4 * np.sqrt(pca.explained_variance_[0])
            height = 4 * np.sqrt(pca.explained_variance_[1])
            
            ellipse = patches.Ellipse(
                pca.mean_, width, height, angle=angle,
                **ellipse_styles['pca']
            )
            ax.add_patch(ellipse)
            
            # Plot the principal axes
            for length, vector in zip(pca.explained_variance_, pca.components_):
                v = vector * 3 * np.sqrt(length)
                ax.arrow(pca.mean_[0], pca.mean_[1], v[0], v[1], 
                         head_width=0.5, head_length=0.5, fc='purple', ec='purple')
        
        # Plot configuration
        ax.set_title(param)
        ax.axis('equal')
        ax.set_xlabel("X (mm)")
        ax.set_ylabel("Y (mm)")
        ax.grid(True, alpha=0.3)
        
        # Add the legend only for the first plot
        if param == 'TT':
            handles, labels = ax.get_legend_handles_labels()
            # Filter out duplicate legend entries
            unique_labels = []
            unique_handles = []
            for handle, label in zip(handles, labels):
                if label not in unique_labels:
                    unique_labels.append(label)
                    unique_handles.append(handle)
            fig.legend(unique_handles, unique_labels, loc='upper right', bbox_to_anchor=(0.95, 0.92))

    fig.suptitle(title, fontsize=16)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    plt.show()
    return fig, axes_dict

# --- Corrected version of afficher_voyelles_avec_ellipses ---
def afficher_voyelles_avec_ellipses(channel_dict_voyelles, clicked_triplets=None, pca_objects=None, 
                                   couleurs={'i': 'blue', 'a': 'green', 'u': 'orange'}, 
                                   title="Articulatory data with reference ellipses"):
    """
    Display the six articulatory parameters with the colored vowel points
    and the reference ellipses (3 points or PCA)
    
    Args:
        channel_dict_voyelles: dict of data per vowel {'i': {'TT': data, ...}, ...}
        clicked_triplets: dict of point triplets for the 3-point method
        pca_objects: dict of PCA objects per articulator
        couleurs: dict of colors for each vowel
        title: global title of the figure
    """
    noms = ['TT', 'TD', 'TB', 'JAW', 'LIP', 'TNG']
    voyelles = list(channel_dict_voyelles.keys())
    
    fig, axs = plt.subplots(2, 3, figsize=(15, 10))
    axes_dict = {
        'TT': axs[0, 0],
        'TD': axs[0, 1],
        'TB': axs[0, 2],
        'JAW': axs[1, 0],
        'LIP': axs[1, 1],
        'TNG': axs[1, 2]
    }
    
    # Ellipse configuration
    ellipse_styles = {
        '3points': {'edgecolor': 'red', 'linestyle': '--', 'fill': False, 'label': 'Ellipse 3 points'},
        'pca': {'edgecolor': 'purple', 'linestyle': '-', 'fill': False, 'label': 'Ellipse PCA'}
    }
    
    # Loop over all the articulators
    for param in noms:
        ax = axes_dict[param]
        
        # 1. Plot all the data for this articulator
        all_points = []
        for voy in voyelles:
            data = channel_dict_voyelles[voy][param]
            # Plot the points for this vowel
            ax.plot(data[:, 0], data[:, 1], 'o', markersize=3, 
                    label=f'/{voy}/', color=couleurs[voy])
            all_points.append(data)
        
        # Concatenate all the points for the global computations
        all_points = np.vstack(all_points)
        
        # 2. Draw the 3-point ellipse if available
        if clicked_triplets and param in clicked_triplets:
            p1, p2, p3 = clicked_triplets[param]
            
            # Plot the reference points
            ax.plot([p1[0], p2[0], p3[0]], [p1[1], p2[1], p3[1]], 
                    'rs', markersize=8, label='Reference points')
            
            # Draw the ellipse
            theta = np.linspace(0, 2*np.pi, 100)
            ellipse_points = draw_ellipse_from_three_points_direct(p1, p2, p3, theta)
            ax.plot(ellipse_points[:, 0], ellipse_points[:, 1], 
                    color=ellipse_styles['3points']['edgecolor'],
                    linestyle=ellipse_styles['3points']['linestyle'],
                    label=ellipse_styles['3points']['label'])
        
        # 3. Draw the PCA ellipse if available
        if pca_objects and param in pca_objects:
            pca = pca_objects[param]
            
            # Create a 2-standard-deviation ellipse (95% confidence)
            angle = np.arctan2(pca.components_[0, 1], pca.components_[0, 0])
            angle = 180 * angle / np.pi  # Conversion to degrees
            width = 4 * np.sqrt(pca.explained_variance_[0])
            height = 4 * np.sqrt(pca.explained_variance_[1])
            
            ellipse = patches.Ellipse(
                pca.mean_, width, height, angle=angle,
                **ellipse_styles['pca']
            )
            ax.add_patch(ellipse)
            
            # Plot the principal axes
            for length, vector in zip(pca.explained_variance_, pca.components_):
                v = vector * 3 * np.sqrt(length)
                ax.arrow(pca.mean_[0], pca.mean_[1], v[0], v[1], 
                         head_width=0.5, head_length=0.5, fc='purple', ec='purple')
        
        # Plot configuration
        ax.set_title(param)
        ax.axis('equal')
        ax.set_xlabel("X (mm)")
        ax.set_ylabel("Y (mm)")
        ax.grid(True, alpha=0.3)
        
        # Add the legend only for the first plot
        if param == 'TT':
            handles, labels = ax.get_legend_handles_labels()
            # Filter out duplicate legend entries
            unique_labels = []
            unique_handles = []
            for handle, label in zip(handles, labels):
                if label not in unique_labels:
                    unique_labels.append(label)
                    unique_handles.append(handle)
            fig.legend(unique_handles, unique_labels, loc='upper right', bbox_to_anchor=(0.95, 0.92))

    fig.suptitle(title, fontsize=16)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    plt.show()
    return fig, axes_dict

# --- Function to create the PCA objects ---
# --- Function to create the PCA objects with all the data ---
# def create_pca_objects_full(all_data_dict):
    # """Create the PCA objects for all the articulators using ALL the data"""
    # pca_objects = {}
    # for param in ['TT', 'TD', 'TB', 'JAW', 'LIP', 'TNG']:
        # # Take all the data for this parameter
        # data = all_data_dict[param]
        
        # # Check the shape of the data
        # if len(data.shape) == 1 or data.shape[1] != 2:
            # print(f"⚠️ Unexpected format for {param}: {data.shape} - converting to (N,2)")
            # data = data.reshape(-1, 2)
        
        # pca_objects[param] = build_pca_object(data)
    # return pca_objects

def create_pca_objects_full(all_data_dict):
    """Create the PCA objects for all the articulators with NaN checking"""
    pca_objects = {}
    for param in ['TT', 'TD', 'TB', 'JAW', 'LIP', 'TNG']:
        data = all_data_dict[param]
        
        # Final NaN check
        if np.isnan(data).any():
            print(f"⚠️ WARNING: residual NaNs detected in {param} before PCA")
            print(f"    {np.isnan(data).sum()} NaNs found - replacing with the global mean")
            
            # Replace the NaNs with the global mean
            mean_x = np.nanmean(data[:, 0])
            mean_y = np.nanmean(data[:, 1])
            
            nan_mask_x = np.isnan(data[:, 0])
            nan_mask_y = np.isnan(data[:, 1])
            
            data[nan_mask_x, 0] = mean_x
            data[nan_mask_y, 1] = mean_y
            
            # Update in the dictionary
            all_data_dict[param] = data
        
        pca_objects[param] = build_pca_object(data)
    return pca_objects

def create_pca_objects(channel_dict_voyelles):
    """Create the PCA objects for all the articulators"""
    pca_objects = {}
    for param in ['TT', 'TD', 'TB', 'JAW', 'LIP', 'TNG']:
        # Concatenate the data of all the vowels
        all_data = []
        for v in ['i', 'a', 'u']:
            all_data.append(channel_dict_voyelles[v][param])
        data = np.vstack(all_data)
        
        pca_objects[param] = build_pca_object(data)
    return pca_objects

# Utility function for the 3-point ellipse (already existing in your code)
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

# --- 📊 PHASE COMPUTATION ---
def triangle_orientation(p1, p2, p3):
    mat = np.array([[p1[0], p1[1], 1],
                    [p2[0], p2[1], 1],
                    [p3[0], p3[1], 1]])
    return np.linalg.det(mat)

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
        phase_wrapped = phase % (2 * np.pi)
        return phase_wrapped

    return transform_trunc

# === NEW PCA-COMPATIBLE VERSION ===
def make_transformed_signals(channel_dict, transform_dict, method='pca'):
    """
    Transform the signals into phases according to the specified method
    
    Args:
        channel_dict: dict of articulatory data
        transform_dict: dict of precomputed transformations
        method: 'pca' ou '3points'
    """
    noms_in = ['TT', 'TD', 'TB', 'JAW', 'LIP', 'TNG']
    datas_dict = {}

    for name in noms_in:
        signal = np.asarray(channel_dict[name])
        if signal.dtype == 'object':
            signal = np.vstack(signal)
        datas_dict[name] = signal[:, :2]

    signals = []
    
    for label in noms_in:
        data = datas_dict[label]
        
        if method == 'pca':
            # PCA method: transform_dict directly contains the functions
            transform = transform_dict[label]
            pt_ellipse = np.array([transform(x, y) for x, y in data])
            
        elif method == '3points':
            # 3-point method: transform_dict contains the triplets
            p1, p2, p3 = transform_dict[label]
            transform = build_transform_trunc(p1, p2, p3)
            pt_ellipse = np.array([transform(x, y) for x, y in data])
        
        signals.append(pt_ellipse)
             
    return np.array(signals)

# =================================================================
# APPLICATION FOR BOTH METHODS
# =================================================================

if 0:
    # # --- 📁 LOADING THE CLICKS ---
    with open("ellipse_clicks.json", "r") as f:
        raw = json.load(f)
    clicked_triplets = {k.upper(): [np.array(p) for p in v] for k, v in raw.items()}
    print("✅ Clicks loaded for:", list(clicked_triplets.keys()))

    # --- 3-point method ---
    results_3p = {}
    for voyelle in ['i', 'a', 'u']:
        phase = make_transformed_signals(
            channel_dict_voyelles[voyelle], 
            clicked_triplets,  # Contains the triplets (p1,p2,p3)
            method='3points'
        )
        results_3p[voyelle] = phase

if 0:
    # --- PCA method ---
    # 1. Define the PCA transformation
    def build_transform_pca(data):
        """Compute the PCA transformation for an articulator"""
        pca = PCA(n_components=2)
        pca.fit(data)
        mean = pca.mean_
        components = pca.components_
        
        def transform_pca(x, y):
            point = np.array([x, y])
            centered = point - mean
            proj = components @ centered
            phase = np.arctan2(proj[1], proj[0])
            return phase % (2 * np.pi)
        
        return transform_pca

    # 2. Precompute the PCA transformations
    pca_transforms = {}
    for param in ['TT', 'TD', 'TB', 'JAW', 'LIP', 'TNG']:
        # Concatenate the data of all the vowels
        all_data = []
        for v in ['i', 'a', 'u']:
            all_data.append(channel_dict_voyelles[v][param])
        data = np.vstack(all_data)
        
        pca_transforms[param] = build_transform_pca(data)

    # 3. Apply to the data
    results_pca = {}
    for voyelle in ['i', 'a', 'u']:
        phase = make_transformed_signals(
            channel_dict_voyelles[voyelle], 
            pca_transforms,  # Contains the transformation functions
            method='pca'
        )
        results_pca[voyelle] = phase


# =================================================================
# 3. PCA OBJECT CREATION (with all the data)
# =================================================================

pca_objects_full = create_pca_objects_full(all_data_dict)

# 1. Transformation function using an existing PCA object
def transform_with_pca(pca_obj, point):
    """
    Transform a point (x,y) into an angular phase using a pre-trained PCA object
    
    Args:
        pca_obj: sklearn PCA object with mean_, components_
        point: tuple (x, y) or array [x, y]
    
    Returns:
        phase: angle in radians [0, 2π]
    """
    # Convert to a numpy array
    point = np.asarray(point)
    
    # Center the point
    centered = point - pca_obj.mean_
    
    # Projection onto the principal components
    proj = pca_obj.components_ @ centered
    
    # Phase computation
    phase = np.arctan2(proj[1], proj[0])
    
    # Normalisation [0, 2π]
    return phase % (2 * np.pi)

# New global computation
results_pca_global = {}
for voyelle in ['i', 'a', 'u']:
    noms_in = ['TT', 'TD', 'TB', 'JAW', 'LIP', 'TNG']
    signals = []
    
    for param in noms_in:
        # Get the data for this vowel and this parameter
        data = channel_dict_voyelles[voyelle][param]
        
        # Check the shape of the data
        if len(data.shape) == 1:
            data = data.reshape(-1, 2)
        
        # Apply the global PCA transformation
        phase_points = []
        for point in data:
            # Handle the NaNs
            if np.isnan(point).any():
                phase_points.append(np.nan)
            else:
                phase_points.append(transform_with_pca(pca_objects_full[param], point))
        
        signals.append(np.array(phase_points))
    
    results_pca_global[voyelle] = np.array(signals)


# =================================================================
# UNIFIED VISUALIZATION
# =================================================================

def plot_phase_histograms(results_dict, method_name, normalize=True):
    """Plot the phase histograms for a given method"""
    # Configuration
    param_names = ['TT', 'TD', 'TB', 'JAW', 'LIP', 'TNG']
    voyelles = ['i', 'a', 'u']
    colors = {'i': 'tab:blue', 'a': 'tab:orange', 'u': 'tab:green'}
    n_bins = 36
    
    # Compute the sample totals
    sample_counts = {}
    for v in voyelles:
        # results_dict[v] shape: (6, N_samples)
        sample_counts[v] = results_dict[v].shape[1]
    total_samples = sum(sample_counts.values())
    
    # Create the figure
    fig, axs = plt.subplots(2, 3, figsize=(12, 8), 
                            subplot_kw={'projection': 'polar'})
    axs = axs.flatten()
    
    # Plot per parameter
    for param_idx, param in enumerate(param_names):
        ax = axs[param_idx]
        
        for voy in voyelles:
            phases = results_dict[voy][param_idx]
            
            # Histogram
            hist, bin_edges = np.histogram(phases, bins=n_bins, range=(0, 2*np.pi))
            bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
            
            # Renormalization
            if normalize:
                weight = (total_samples / len(voyelles)) / sample_counts[voy]
                hist = hist * weight
                
            # Plot
            ax.bar(bin_centers, hist, width=2*np.pi/n_bins, 
                   alpha=0.6, label=f'/{voy}/', color=colors[voy])
        
        # Polar configuration
        ax.set_title(param, fontsize=12)
        ax.set_theta_direction(-1)
        ax.set_theta_zero_location("N")
        ax.grid(True, alpha=0.3)
        ax.legend(loc='upper right', fontsize=8)
    
    plt.suptitle(f"Phase Histograms - {method_name}\n"
                 f"(Normalisation: {'enabled' if normalize else 'disabled'})", 
                 fontsize=16)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.show()

# 3. Function to plot the histograms
def plot_phase_histograms_pca_global(results_dict, pca_objects, normalize=True):
    """Plot the phase histograms using the global PCA"""
    param_names = ['TT', 'TD', 'TB', 'JAW', 'LIP', 'TNG']
    voyelles = list(results_dict.keys())
    colors = {'i': 'tab:blue', 'a': 'tab:orange', 'u': 'tab:green'}
    n_bins = 36
    
    # Create the figure
    fig, axs = plt.subplots(2, 3, figsize=(12, 8), subplot_kw={'projection': 'polar'})
    axs = axs.flatten()
    
    # Compute the sample totals
    sample_counts = {}
    for voy in voyelles:
        # Count the valid (non-NaN) points
        count = 0
        for param in param_names:
            phases = results_dict[voy][param_names.index(param)]
            count += np.sum(~np.isnan(phases))
        sample_counts[voy] = count
    
    total_samples = sum(sample_counts.values())
    
    # Plot per parameter
    for param_idx, param in enumerate(param_names):
        ax = axs[param_idx]
        
        # Title with explained variance
        var_exp = pca_objects[param].explained_variance_ratio_.sum() * 100
        ax.set_title(f"{param} ({var_exp:.1f}% var.)")
        
        for voy in voyelles:
            phases = results_dict[voy][param_idx]
            
            # Filter the NaNs
            valid_phases = phases[~np.isnan(phases)]
            
            # Check that points remain
            if len(valid_phases) == 0:
                continue
                
            # Histogram
            hist, bin_edges = np.histogram(valid_phases, bins=n_bins, range=(0, 2*np.pi))
            bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
            
            # Renormalization
            if normalize:
                weight = (total_samples / len(voyelles)) / sample_counts[voy]
                hist = hist * weight
                
            # Plot
            ax.bar(bin_centers, hist, width=2*np.pi/n_bins, 
                   alpha=0.6, label=f'/{voy}/', color=colors[voy])
        
        # Polar configuration
        ax.set_theta_direction(-1)
        ax.set_theta_zero_location("N")
        ax.grid(True, alpha=0.3)
        ax.legend(loc='upper right', fontsize=8)
    
    plt.suptitle("Phase histograms - Global PCA", fontsize=16)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.show()

# Visualize both methods
# plot_phase_histograms(results_3p, "3-Point Method", normalize=True)
# Loss of the global method
# plot_phase_histograms(results_pca, "PCA Method", normalize=True)
plot_phase_histograms_pca_global(results_pca_global, pca_objects_full, normalize=True)

if 0: # taking the filtered data into account for the PCA
    # 1. Create the PCA objects
    pca_objects = create_pca_objects(channel_dict_voyelles)

    # 3. For the PCA method
    fig_pca, axes_pca = afficher_voyelles_avec_ellipses(
        channel_dict_voyelles,
        pca_objects=pca_objects,
        title="PCA Method"
    )

    # 4. To compare both methods
    fig_combo, axes_combo = afficher_voyelles_avec_ellipses(
        channel_dict_voyelles,
        clicked_triplets=clicked_triplets,
        pca_objects=pca_objects,
        title="Comparison of the 3-point and PCA methods"
    )

# =================================================================
# 4. VISUALIZATION WITH THE 2 FUNCTIONS
# =================================================================

# 2. For the 3-point method
if 0:
    fig_3p, axes_3p = afficher_voyelles_avec_ellipses(
        channel_dict_voyelles,
        clicked_triplets=clicked_triplets,
        title="3-point method"
    )
    # Joint display of both systems
    # Display the vowels with the PCA ellipses computed on all the data
    fig_combo, axes_combo = afficher_voyelles_avec_ellipses(
        channel_dict_voyelles,
        clicked_triplets=clicked_triplets,
        pca_objects=pca_objects_full,
        title="Vowel data with PCA ellipses (all data)"
    )

    # Display of all the data
    # Using the extended version
    fig_full, axes_full = afficher_toutes_donnees_avec_ellipses(
        all_data_dict,
        channel_dict_voyelles,
        clicked_triplets=clicked_triplets,
        pca_objects=pca_objects_full,
        title="All the data with PCA ellipses"
    )

# 3. For the PCA method FULL PCA ELLIPSES + Data
# fig_pca, axes_pca = afficher_voyelles_avec_ellipses(
    # channel_dict_voyelles,
    # pca_objects=pca_objects_full,
    # title="PCA Method"
# )

from sklearn.preprocessing import StandardScaler
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay
from sklearn.pipeline import make_pipeline
from sklearn.decomposition import PCA

# =================================================================
# 1. DATA PREPARATION
# =================================================================

# Basic function to create the dataset
def prepare_datasets_old(channel_dict_voyelles, pca_objects=None, use_phase=False):
    """Prepare the datasets for discriminant analysis"""
    voyelles = ['i', 'a', 'u']
    articulators = ['TT', 'TD', 'TB', 'JAW', 'LIP', 'TNG']
    
    # Initialisation
    X_raw = []      # Raw articulatory data (x,y for each articulator)
    X_phase = []    # Computed phases
    y = []          # Labels
    
    # For each vowel
    for voy in voyelles:
        data_voy = channel_dict_voyelles[voy]
        
        # Number of samples for this vowel
        n_samples = len(data_voy['TT'])
        
        # For each time sample
        for i in range(n_samples):
            # Raw vector (12 dimensions: x,y for 6 articulators)
            raw_vector = []
            for art in articulators:
                raw_vector.extend(data_voy[art][i])
            
            # Phase vector (6 dimensions)
            phase_vector = []
            if use_phase and pca_objects:
                for art in articulators:
                    point = data_voy[art][i]
                    if not np.isnan(point).any():
                        phase = transform_with_pca(pca_objects[art], point)
                    else:
                        phase = np.nan
                    phase_vector.append(phase)
            
            # Add to the datasets
            X_raw.append(raw_vector)
            if use_phase:
                X_phase.append(phase_vector)
            y.append(voy)
    
    # Conversion to numpy arrays
    X_raw = np.array(X_raw)
    X_phase = np.array(X_phase) if use_phase else None
    y = np.array(y)
    
    # Filter out the samples with missing values
    if use_phase:
        valid_mask = ~np.isnan(X_phase).any(axis=1)
        X_raw = X_raw[valid_mask]
        X_phase = X_phase[valid_mask]
        y = y[valid_mask]
    
    return X_raw, X_phase, y

# Compatible with unweighted circular SVMs
def prepare_datasets_old2(channel_dict_voyelles, pca_objects=None, use_phase=False):
    """Prepare the datasets with circular normalization of the phases"""
    """Prepare the datasets for discriminant analysis"""
    voyelles = ['i', 'a', 'u']
    articulators = ['TT', 'TD', 'TB', 'JAW', 'LIP', 'TNG']
    
    # Initialisation
    X_raw = []      # Raw articulatory data (x,y for each articulator)
    X_phase = []    # Computed phases
    y = []          # Labels
    
    # For each vowel
    for voy in voyelles:
        data_voy = channel_dict_voyelles[voy]
        
        # Number of samples for this vowel
        n_samples = len(data_voy['TT'])
        
        # For each time sample
        for i in range(n_samples):
            # Raw vector (12 dimensions: x,y for 6 articulators)
            raw_vector = []
            for art in articulators:
                raw_vector.extend(data_voy[art][i])
            
            # Phase vector (6 dimensions)
            phase_vector = []
            if use_phase and pca_objects:
                for art in articulators:
                    point = data_voy[art][i]
                    if not np.isnan(point).any():
                        phase = transform_with_pca(pca_objects[art], point)
                    else:
                        phase = np.nan
                    phase_vector.append(phase)
            
            # Add to the datasets
            X_raw.append(raw_vector)
            if use_phase:
                X_phase.append(phase_vector)
            y.append(voy)
    
    # Conversion to numpy arrays
    X_raw = np.array(X_raw)
    X_phase = np.array(X_phase) if use_phase else None
    y = np.array(y)
    
    # Circular normalization of the phases [NEW]
    if use_phase:
        # 1. Filter the NaNs
        valid_mask = ~np.isnan(X_phase).any(axis=1)
        X_raw = X_raw[valid_mask]
        X_phase = X_phase[valid_mask]
        y = y[valid_mask]
        
        # 2. Normalization of the phases in [0, 2π]
        phase_min = X_phase.min(axis=0)
        phase_max = X_phase.max(axis=0)
        X_phase = 2 * np.pi * (X_phase - phase_min) / (phase_max - phase_min)
    
    return X_raw, X_phase, y
    
def prepare_datasets(channel_dict_voyelles, pca_objects=None, use_phase=False, use_weighted_circular=False):
    """Prepare the datasets with weighted circular regularization"""
    voyelles = ['i', 'a', 'u']
    articulators = ['TT', 'TD', 'TB', 'JAW', 'LIP', 'TNG']
    
    # Initialisation
    X_raw = []      # Raw articulatory data
    X_phase = []    # Computed phases
    X_weighted = [] # Weighted circular representation
    y = []          # Labels
    
    # For each vowel
    for voy in voyelles:
        data_voy = channel_dict_voyelles[voy]
        n_samples = len(data_voy['TT'])
        
        # For each time sample
        for i in range(n_samples):
            # Raw vector (12 dimensions)
            raw_vector = []
            for art in articulators:
                raw_vector.extend(data_voy[art][i])
            X_raw.append(raw_vector)
            
            # Weighted circular vector (12 dimensions)
            if use_weighted_circular and pca_objects:
                weighted_vector = []
                for art in articulators:
                    point = data_voy[art][i]
                    if not np.isnan(point).any():
                        # Retrieval of the PCA components
                        pca = pca_objects[art]
                        centered = point - pca.mean_
                        proj = pca.components_ @ centered
                        
                        # Compute the weights (k1, k2) = square roots of the eigenvalues
                        weights = np.sqrt(pca.explained_variance_[:2])
                        
                        # Weighted transformation
                        weighted_vector.append(weights[0] * np.cos(proj[0]))
                        weighted_vector.append(weights[1] * np.sin(proj[1]))
                    else:
                        weighted_vector.extend([np.nan, np.nan])
                X_weighted.append(weighted_vector)
            
            # Vecteur de phase standard (6 dimensions)
            if use_phase and pca_objects:
                phase_vector = []
                for art in articulators:
                    point = data_voy[art][i]
                    if not np.isnan(point).any():
                        phase = transform_with_pca(pca_objects[art], point)
                    else:
                        phase = np.nan
                    phase_vector.append(phase)
                X_phase.append(phase_vector)
            
            y.append(voy)
    
    # Conversion to numpy arrays
    X_raw = np.array(X_raw)
    X_phase = np.array(X_phase) if use_phase else None
    X_weighted = np.array(X_weighted) if use_weighted_circular else None
    y = np.array(y)
    
    # Filter out the samples with missing values
    valid_mask = np.ones(len(y), dtype=bool)
    
    if use_phase:
        phase_mask = ~np.isnan(X_phase).any(axis=1)
        valid_mask = valid_mask & phase_mask
    
    if use_weighted_circular:
        weighted_mask = ~np.isnan(X_weighted).any(axis=1)
        valid_mask = valid_mask & weighted_mask
    
    X_raw = X_raw[valid_mask]
    if use_phase:
        X_phase = X_phase[valid_mask]
    if use_weighted_circular:
        X_weighted = X_weighted[valid_mask]
    y = y[valid_mask]
    
    return X_raw, X_phase, X_weighted, y
    
def transform_to_cos_sin(X):
    """Transform the phases into cos/sin for each articulator"""
    X_transformed = []
    for i in range(X.shape[1]):
        X_transformed.append(np.cos(X[:, i]))
        X_transformed.append(np.sin(X[:, i]))
    return np.column_stack(X_transformed)

# Solution too simple 
def transform_to_cos_sin_pca_opt(X, pca_objects):
    """Vectorized version of the PCA-weighted cos/sin transformation"""
    articulators = ['TT', 'TD', 'TB', 'JAW', 'LIP', 'TNG']
    n_samples, n_features = X.shape
    
    if n_features != len(articulators):
        raise ValueError(f"Inconsistent dimensions: expected {len(articulators)} features, got {n_features}")
    
    # Prepare the output array
    X_transformed = np.empty((n_samples, len(articulators) * 2))
    
    for j, art in enumerate(articulators):
        # Retrieve the PCA object
        pca = pca_objects[art]
        
        # Compute the weights
        weights = np.sqrt(pca.explained_variance_[:2])
        
        # Column indices for this articulator
        cos_idx = j * 2
        sin_idx = j * 2 + 1
        
        # Compute the weighted projections
        X_transformed[:, cos_idx] = weights[0] * np.cos(X[:, j])
        X_transformed[:, sin_idx] = weights[1] * np.sin(X[:, j])
    
    return X_transformed
    
def transform_to_cos_sin_pca(X, pca_objects):
    """Transform the phases into cos/sin weighted by the PCA eigenvalues"""
    articulators = ['TT', 'TD', 'TB', 'JAW', 'LIP', 'TNG']
    
    # Check the dimension consistency
    if X.shape[1] != len(articulators):
        raise ValueError(f"X must have {len(articulators)} columns, but has {X.shape[1]} columns")
    
    X_transformed = []
    
    for i in range(X.shape[0]):  # Loop over each sample
        sample_transformed = []
        
        for j, art in enumerate(articulators):  # Loop over each articulator
            # Get the corresponding PCA object
            pca = pca_objects[art]
            
            # Get the phase for this articulator
            phase = X[i, j]
            
            # Compute the projection in the PCA space
            # The phase corresponds to the angle in the principal component space
            proj1 = np.cos(phase)  # First component (principal axis)
            proj2 = np.sin(phase)  # Second component
            
            # Compute the weights (square roots of the eigenvalues)
            weights = np.sqrt(pca.explained_variance_[:2])
            
            # Apply the weights
            weighted_cos = weights[0] * proj1
            weighted_sin = weights[1] * proj2
            
            sample_transformed.extend([weighted_cos, weighted_sin])
        
        X_transformed.append(sample_transformed)
    
    return np.array(X_transformed)   
    
# Dataset preparation
X_raw, X_phase, y = prepare_datasets_old2(channel_dict_voyelles, 
                                     pca_objects=pca_objects_full, 
                                     use_phase=True)

# Applying the cos_sin regularization to your data
X_phase_cos_sin = transform_to_cos_sin(X_phase)
# Create the PCA objects
# pca_objects_full = create_pca_objects(channel_dict_voyelles)
# X_phase_cos_sin_pca = transform_to_cos_sin_pca(X_phase, pca_objects=pca_objects_full)

print(np.shape(X_raw))
print(np.shape(X_phase_cos_sin))
# Substitutions in the X_phase_cos_sin variable 2:6 for TD and TB
# X_phase_cos_sin[:,2:6] = X_raw[:,2:6]  # produces intermediate results between raw data and cos_sin

# =================================================================
# 2. LINEAR DISCRIMINANT ANALYSIS (LDA)
# =================================================================
def evaluate_lda(X, y, feature_name):
    """Evaluate an LDA on the X data with labels y"""
    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    
    # Create and train the model
    lda = make_pipeline(StandardScaler(), LinearDiscriminantAnalysis())
    lda.fit(X_train, y_train)
    
    # Predictions and scores
    y_pred = lda.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    
    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred, labels=['i', 'a', 'u'])
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['i', 'a', 'u'])
    
    # Visualization
    fig, ax = plt.subplots(figsize=(6, 5))
    disp.plot(cmap='Blues', ax=ax, values_format='d')
    ax.set_title(f"LDA - {feature_name}\nAccuracy: {accuracy:.3f}")
    plt.tight_layout()
    
    # Discriminant values - FIX HERE
    # Correct access to the LDA estimator
    lda_model = lda.named_steps['lineardiscriminantanalysis']
    lda_coef = lda_model.coef_
    lda_intercept = lda_model.intercept_
    
    print(f"\n=== LDA - {feature_name} ===")
    print(f"Accuracy: {accuracy:.3f}")
    print("Discriminant coefficients:")
    print(lda_coef)
    
    return accuracy, lda_coef

# LDA evaluation on the raw data
acc_raw, coef_raw = evaluate_lda(X_raw, y, "Raw articulatory variables")

# LDA evaluation on the phases
acc_phase, coef_phase = evaluate_lda(X_phase, y, "Phase variables")

# =================================================================
# 3. CLASSIFICATION WITH SVM
# =================================================================

from scipy.special import i0

class VonMisesKernel:
    """Von Mises kernel for multidimensional circular data"""
    def __init__(self, kappa=2.0):
        self.kappa = kappa
    
    def __call__(self, X, Y):
        """
        Compute the kernel matrix between X and Y
        
        Args:
            X : array (n_samples_X, n_features)
            Y : array (n_samples_Y, n_features)
            
        Returns:
            K : array (n_samples_X, n_samples_Y)
        """
        # Compute the angular differences
        diff = X[:, np.newaxis] - Y[np.newaxis, :]
        # Normalization to [-π, π]
        diff = np.mod(diff + np.pi, 2 * np.pi) - np.pi
        
        # Compute the multidimensional von Mises kernel
        K = np.prod(
            np.exp(self.kappa * np.cos(diff)) / (2 * np.pi * i0(self.kappa)),
            axis=2
        )
        return K


# Same fix for the SVM function
def evaluate_svm_old(X, y, feature_name, kernel='linear'):
    """Evaluate an SVM on the X data with labels y"""
    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    
    # Create and train the model
    svm = make_pipeline(StandardScaler(), SVC(kernel=kernel, random_state=42))
    svm.fit(X_train, y_train)
    
    # Predictions and scores
    y_pred = svm.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    
    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred, labels=['i', 'a', 'u'])
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['i', 'a', 'u'])
    
    # Visualization
    fig, ax = plt.subplots(figsize=(6, 5))
    disp.plot(cmap='Blues', ax=ax, values_format='d')
    ax.set_title(f"SVM ({kernel}) - {feature_name}\nAccuracy: {accuracy:.3f}")
    plt.tight_layout()
    
    print(f"\n=== SVM ({kernel}) - {feature_name} ===")
    print(f"Accuracy: {accuracy:.3f}")
    
    # Feature importance (for the linear kernel) - FIX HERE
    if kernel == 'linear':
        svm_model = svm.named_steps['svc']  # Correct name for SVC
        coef = svm_model.coef_
        print("Coefficients SVM:")
        print(coef)
        return accuracy, coef
    else:
        return accuracy, None

def evaluate_svm_old2(X, y, feature_name, kernel='linear', use_scaler=True, kernel_params=None):
    """Evaluate an SVM on the X data with labels y"""
    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    
    # Create the custom kernel if specified
    custom_kernel = None
    kernel_name = str(kernel)
    
    if kernel == 'von_mises':
        kappa = kernel_params.get('kappa', 2.0) if kernel_params else 2.0
        custom_kernel = VonMisesKernel(kappa=kappa)
        kernel_name = f"von Mises (κ={kappa})"
    
    # Create and train the model
    if custom_kernel:
        svm = SVC(kernel=custom_kernel, random_state=42)
    else:
        if use_scaler:
            svm = make_pipeline(StandardScaler(), SVC(kernel=kernel, random_state=42))
        else:
            svm = SVC(kernel=kernel, random_state=42)
    
    svm.fit(X_train, y_train)
    
    # Predictions and scores
    y_pred = svm.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    
    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred, labels=['i', 'a', 'u'])
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['i', 'a', 'u'])
    
    # Visualization
    fig, ax = plt.subplots(figsize=(6, 5))
    disp.plot(cmap='Blues', ax=ax, values_format='d')
    ax.set_title(f"SVM ({kernel_name}) - {feature_name}\nAccuracy: {accuracy:.3f}")
    plt.tight_layout()
    
    print(f"\n=== SVM ({kernel_name}) - {feature_name} ===")
    print(f"Accuracy: {accuracy:.3f}")
    
    return accuracy, None

def evaluate_svm(X, y, feature_name, kernel='linear', use_scaler=True):
    """Evaluate an SVM with different options"""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    
    # Create the pipeline
    if use_scaler:
        svm = make_pipeline(StandardScaler(), SVC(kernel=kernel, random_state=42))
    else:
        svm = SVC(kernel=kernel, random_state=42)
    
    svm.fit(X_train, y_train)
    
    # Predictions and scores
    y_pred = svm.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    
    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred, labels=['i', 'a', 'u'])
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['i', 'a', 'u'])
    
    # Visualization
    fig, ax = plt.subplots(figsize=(6, 5))
    disp.plot(cmap='Blues', ax=ax, values_format='d')
    ax.set_title(f"SVM ({kernel}) - {feature_name}\nAccuracy: {accuracy:.3f}")
    plt.tight_layout()
    
    print(f"\n=== SVM ({kernel}) - {feature_name} ===")
    print(f"Accuracy: {accuracy:.3f}")
    
    return accuracy

from scipy.special import iv  # Modified Bessel function of the first kind
    
def phase_kernel_vectorized(X, Y=None, gamma=1.0, kappa=2.0):
    """Faster vectorized version"""
    if Y is None:
        Y = X
    
    circular_idx = np.arange(6)  # Indices of the phases
    
    # Angular differences
    theta_diff = X[:, None, circular_idx] - Y[None, :, circular_idx]
    theta_diff = np.mod(theta_diff + np.pi, 2 * np.pi) - np.pi
    
    # Von Mises component
    circ_kernel = np.prod(np.exp(kappa * np.cos(theta_diff)) / (2 * np.pi * iv(0, kappa)), axis=2)
    
    # RBF component for the other features
    if X.shape[1] > len(circular_idx):
        other_idx = [k for k in range(X.shape[1]) if k not in circular_idx]
        diff = X[:, None, other_idx] - Y[None, :, other_idx]
        rbf_kernel = np.exp(-gamma * np.sum(diff**2, axis=2))
    else:
        rbf_kernel = 1.0
    
    return circ_kernel * rbf_kernel
    
old = 1 
if old: # Unweighted circular SVM
    # Evaluations standard
    acc_svm_raw_linear, _ = evaluate_svm_old2(X_raw, y, "Raw articulatory variables", 'linear')
    acc_svm_raw_rbf, _ = evaluate_svm_old2(X_raw, y, "Raw articulatory variables", 'rbf')
    acc_svm_phase_linear, _ = evaluate_svm_old2(X_phase, y, "Phase variables", 'linear')
    acc_svm_phase_rbf, _ = evaluate_svm_old2(X_phase, y, "Phase variables", 'rbf')

    # NEW: SVM with a Von Mises kernel for the phase data
    acc_svm_phase_vonmises, _ = evaluate_svm_old2(
        X_phase, 
        y, 
        "Phase variables", 
        kernel='von_mises',
        use_scaler=False,
        kernel_params={'kappa': 4.0}
    )

    # Evaluation with the standard RBF SVM
    acc_svm_phase_cos_sin, _ = evaluate_svm_old2(
        X_phase_cos_sin, 
        y, 
        "Variables de phase (cos/sin)", 
        kernel='rbf'
    )  

    # # Evaluation with the standard RBF SVM
    # acc_svm_phase_cos_sin_pca, _ = evaluate_svm_old2(
        # X_phase_cos_sin_pca, 
        # y, 
        # "Variables de phase (cos/sin-pca)", 
        # kernel='rbf'
    # )  

    # Create the custom kernel with default parameters
    # def my_kernel(X, Y):
        # return phase_kernel_vectorized(X, Y, gamma=0.1, kappa=2.0)

    # Initialize the SVM
    # svm_circular = SVC(kernel=my_kernel, random_state=42)
    # Training
    # svm_circular.fit(X_phase, y)
    # Evaluation
    # accuracy = svm_circular.score(X_phase, y)

    # Comparative display
    print("\n=== Final comparison ===")
    print(f"Linear SVM (raw): {acc_svm_raw_linear:.4f}")
    print(f"RBF SVM (raw): {acc_svm_raw_rbf:.4f}")
    print(f"Linear SVM (phase): {acc_svm_phase_linear:.4f}")
    print(f"RBF SVM (phase): {acc_svm_phase_rbf:.4f}")
    print(f"SVM von Mises (phase): {acc_svm_phase_vonmises:.4f}")
    print(f"SVM RBF (cos/sin): {acc_svm_phase_cos_sin:.4f}")
    # print(f"SVM RBF (cos/sin-PCA): {acc_svm_phase_cos_sin_pca:.4f}")
    # print(f"SVM with circular kernel (phase): {accuracy:.4f}")
    plt.show()

else: # PCA-weighted circular SVM

    # Dataset preparation with weighted representation
    X_raw, X_phase, X_weighted, y = prepare_datasets(
        channel_dict_voyelles,
        pca_objects=pca_objects_full,
        use_phase=True,
        use_weighted_circular=True
    )

    # Evaluation of the different representations
    results = {}

    # 1. Raw data
    results['raw_linear'] = evaluate_svm(X_raw, y, "Raw variables", 'linear')
    results['raw_rbf'] = evaluate_svm(X_raw, y, "Raw variables", 'rbf')

    # 2. Standard phases
    results['phase_linear'] = evaluate_svm(X_phase, y, "Standard phases", 'linear')
    results['phase_rbf'] = evaluate_svm(X_phase, y, "Standard phases", 'rbf')

    # 3. Weighted circular representation
    results['weighted_linear'] = evaluate_svm(X_weighted, y, "Weighted circular", 'linear')
    results['weighted_rbf'] = evaluate_svm(X_weighted, y, "Weighted circular", 'rbf')

    # Comparative display
    print("\n=== Final comparison ===")
    for rep, acc in results.items():
        print(f"{rep}: {acc:.4f}")

    # Visualization
    plt.figure(figsize=(10, 6))
    plt.bar(results.keys(), results.values())
    plt.xticks(rotation=45, ha='right')
    plt.ylabel('Accuracy')
    plt.title('Comparison of the representations')
    plt.ylim(0.5, 1.0)
    plt.tight_layout()
    plt.show()
    
# =================================================================
# 4. RESULTS VISUALIZATION
# =================================================================

if 0:
    # Performance comparison table
    methods = ['LDA', 'SVM (linear)', 'SVM (RBF)']
    features = ['Raw', 'Phases']

    acc_matrix = np.array([
        [acc_raw, acc_phase],
        [acc_svm_raw_linear, acc_svm_phase_linear],
        [acc_svm_raw_rbf, acc_svm_phase_rbf]
    ])

    # Display
    fig, ax = plt.subplots(figsize=(10, 6))
    im = ax.imshow(acc_matrix, cmap='viridis')

    # Add the values
    for i in range(len(methods)):
        for j in range(len(features)):
            text = ax.text(j, i, f"{acc_matrix[i, j]:.3f}",
                           ha="center", va="center", color="w", fontsize=14)

    # Configuration
    ax.set_xticks(np.arange(len(features)))
    ax.set_yticks(np.arange(len(methods)))
    ax.set_xticklabels(features)
    ax.set_yticklabels(methods)
    ax.set_xlabel("Feature type")
    ax.set_ylabel("Classification method")
    ax.set_title("Classification performance comparison")
    plt.colorbar(im, label='Accuracy')
    plt.tight_layout()

    # Discriminant variable analysis
    def plot_feature_importance(coef, feature_names, title):
        """Visualize the feature importance"""
        mean_coef = np.mean(np.abs(coef), axis=0)
        sorted_idx = np.argsort(mean_coef)[::-1]
        
        plt.figure(figsize=(12, 6))
        plt.bar(range(len(mean_coef)), mean_coef[sorted_idx], align='center')
        plt.xticks(range(len(mean_coef)), [feature_names[i] for i in sorted_idx], rotation=45)
        plt.title(f"Relative feature importance - {title}")
        plt.ylabel("|Coefficient moyen|")
        plt.tight_layout()

    # For the raw data
    articulator_coords = []
    for art in ['TT', 'TD', 'TB', 'JAW', 'LIP', 'TNG']:
        articulator_coords.extend([f"{art}_x", f"{art}_y"])
    plot_feature_importance(coef_raw, articulator_coords, "LDA - Raw data")

    # For the phases
    plot_feature_importance(coef_phase, ['TT_phase', 'TD_phase', 'TB_phase', 'JAW_phase', 'UL_phase', 'LL_phase'], 
                            "LDA - Phases")

    # Visualization LDA
    def plot_lda_space(lda, X, y, title):
        """Projection in the LDA space"""
        # Transformation
        X_lda = lda.transform(X)
        
        plt.figure(figsize=(10, 8))
        for voy, color in zip(['i', 'a', 'u'], ['blue', 'green', 'red']):
            mask = (y == voy)
            plt.scatter(X_lda[mask, 0], X_lda[mask, 1], alpha=0.6, 
                        label=f'/{voy}/', color=color)
        
        plt.xlabel("Discriminant component 1")
        plt.ylabel("Discriminant component 2")
        plt.title(f"Discriminant space - {title}")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()

    # Train an LDA for visualization
    lda_raw = make_pipeline(StandardScaler(), LinearDiscriminantAnalysis())
    lda_raw.fit(X_raw, y)
    plot_lda_space(lda_raw, X_raw, y, "Raw data")

    lda_phase = make_pipeline(StandardScaler(), LinearDiscriminantAnalysis())
    lda_phase.fit(X_phase, y)
    plot_lda_space(lda_phase, X_phase, y, "Phases")

    plt.show()
    

from matplotlib.colors import ListedColormap
from sklearn.svm import SVC

def plot_svm_decision_boundaries(X, y, feature_names, model, title="SVM Decision Boundaries"):
    """
    Visualize the SVM decision boundaries for 3 classes with PCA reduction
    
    Args:
        X : ndarray (n_samples, n_features)
        y : labels (n_samples,)
        feature_names : names of the features
        model : trained SVM model
        title : plot title
    """
    # PCA reduction to 2D
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X)
    
    # Train a 2D version of the SVM for visualization
    svm_2d = SVC(kernel='rbf', C=model.C, gamma=model.gamma, random_state=42)
    svm_2d.fit(X_pca, y)
    
    # Create a grid of points
    h = 0.02  # Step size
    x_min, x_max = X_pca[:, 0].min() - 1, X_pca[:, 0].max() + 1
    y_min, y_max = X_pca[:, 1].min() - 1, X_pca[:, 1].max() + 1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                         np.arange(y_min, y_max, h))
    
    # Predictions on the grid
    Z = svm_2d.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = np.array([{'i': 0, 'a': 1, 'u': 2}[val] for val in Z])
    Z = Z.reshape(xx.shape)
    
    # Couleurs
    cmap_light = ListedColormap(['#FFAAAA', '#AAFFAA', '#AAAAFF'])
    cmap_bold = ListedColormap(['#FF0000', '#00FF00', '#0000FF'])
    
    # Plot
    plt.figure(figsize=(12, 8))
    plt.contourf(xx, yy, Z, cmap=cmap_light, alpha=0.8)
    
    # Plot the points
    y_numeric = np.array([{'i': 0, 'a': 1, 'u': 2}[val] for val in y])
    scatter = plt.scatter(X_pca[:, 0], X_pca[:, 1], c=y_numeric, 
                         cmap=cmap_bold, edgecolor='k', s=50)
    
    plt.xlim(xx.min(), xx.max())
    plt.ylim(yy.min(), yy.max())
    plt.title(f"{title}\nPCA1 vs PCA2", fontsize=14)
    plt.xlabel("First Principal Component", fontsize=12)
    plt.ylabel("Second Principal Component", fontsize=12)
    
    # Legend
    legend_labels = {0: 'Vowel /i/', 1: 'Vowel /a/', 2: 'Vowel /u/'}
    handles, _ = scatter.legend_elements()
    plt.legend(handles, legend_labels.values(), title="Classes")
    
    # Add the explained variance percentages
    explained_var = pca.explained_variance_ratio_
    plt.figtext(0.15, 0.01, 
                f"Explained variance: PCA1={explained_var[0]:.1%}, PCA2={explained_var[1]:.1%}",
                fontsize=10, ha='center')
    
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

# Function to visualize the decision boundaries for pairs of features
def plot_feature_pair_decision_boundaries(X, y, feature_names, model, 
                                         pairs=[(0,1), (2,3), (4,5), (6,7), (8,9), (10,11)]):
    """Visualize the decision boundaries for specific pairs of features"""
    n_pairs = len(pairs)
    fig, axes = plt.subplots(nrows=2, ncols=3, figsize=(18, 12))
    axes = axes.flatten()
    
    # Couleurs
    cmap_light = ListedColormap(['#FFAAAA', '#AAFFAA', '#AAAAFF'])
    cmap_bold = ListedColormap(['#FF0000', '#00FF00', '#0000FF'])
    
    for i, (idx1, idx2) in enumerate(pairs):
        if i >= len(axes):
            break
            
        # Feature selection
        X_pair = X[:, [idx1, idx2]]
        
        # Train an SVM on this pair
        svm_pair = SVC(kernel='rbf', C=model.C, gamma=model.gamma, random_state=42)
        svm_pair.fit(X_pair, y)
        
        # Create a grid
        h = 0.02  # Step size
        x_min, x_max = X_pair[:, 0].min() - 1, X_pair[:, 0].max() + 1
        y_min, y_max = X_pair[:, 1].min() - 1, X_pair[:, 1].max() + 1
        xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                             np.arange(y_min, y_max, h))
        
        # Predictions on the grid
        Z = svm_pair.predict(np.c_[xx.ravel(), yy.ravel()])
        Z_numeric = np.array([{'i': 0, 'a': 1, 'u': 2}[val] for val in Z])
        Z_numeric = Z_numeric.reshape(xx.shape)
        
        # Plot
        ax = axes[i]
        ax.contourf(xx, yy, Z_numeric, cmap=cmap_light, alpha=0.8)
        
        # Points
        y_numeric = np.array([{'i': 0, 'a': 1, 'u': 2}[val] for val in y])
        ax.scatter(X_pair[:, 0], X_pair[:, 1], c=y_numeric, 
                   cmap=cmap_bold, edgecolor='k', s=40)
        
        ax.set_xlim(xx.min(), xx.max())
        ax.set_ylim(yy.min(), yy.max())
        ax.set_title(f"{feature_names[idx1]} vs {feature_names[idx2]}", fontsize=12)
        ax.set_xlabel(feature_names[idx1], fontsize=10)
        ax.set_ylabel(feature_names[idx2], fontsize=10)
        ax.grid(True, alpha=0.2)
    
    plt.suptitle("SVM decision boundaries for pairs of features", fontsize=16)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.show()

##############################################################################
#         SEPARATRICES VISUALIZATION
##############################################################################

import pandas as pd

# X_train = X_raw
X_train = X_phase_cos_sin

if 1:
    # Define the feature names
    feature_names = [
        'TT_x', 'TT_y', 'TD_x', 'TD_y', 'TB_x', 'TB_y',
        'JAW_x', 'JAW_y', 'UL_x', 'UL_y', 'LL_x', 'LL_y'
    ]

    # Train your best SVM model
    best_svm = SVC(kernel='rbf', C=10, gamma=0.1, random_state=42)
    # best_svm.fit(X_train, y_train)  # Replace with your data
    best_svm.fit(X_train, y)  # Replace with your phase_cos_sin data

    # 1. Visualization with PCA
    plot_svm_decision_boundaries(
        X_train, y, # phase_cos_sin
        feature_names, 
        best_svm,
        title="SVM decision boundaries - PCA view"
    )

    # 2. Visualization by pairs of features
    plot_feature_pair_decision_boundaries(
        X_train, y, # phase_cos_sin
        feature_names,
        best_svm,
        pairs=[
            (0, 1),   # TT_x vs TT_y
            (2, 3),   # TD_x vs TD_y
            (6, 7),   # JAW_x vs JAW_y
            (8, 9),   # UL_x vs UL_y
            (10, 11), # LL_x vs LL_y
            (4, 5)    # TB_x vs TB_y (example combination)
        ]
    )

    from mpl_toolkits.mplot3d import Axes3D

    def robust_3d_svm_plot(X, y, model):
        """3D visualization without a Plotly dependency"""
        # PCA reduction
        pca = PCA(n_components=3)
        X_pca = pca.fit_transform(X)
        
        # Create the figure
        fig = plt.figure(figsize=(12, 10))
        ax = fig.add_subplot(111, projection='3d')
        
        # Colors per class
        colors = {'i': 'red', 'a': 'green', 'u': 'blue'}
        
        # Plot the points
        for vowel, color in colors.items():
            idx = (y == vowel)
            ax.scatter(X_pca[idx, 0], X_pca[idx, 1], X_pca[idx, 2], 
                       c=color, label=vowel, alpha=1.0, s=50, edgecolor='k')
        
        # Configuration
        ax.set_title("3D Separation of the Vowels (PCA)", fontsize=14)
        ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.1%})")
        ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.1%})")
        ax.set_zlabel(f"PC3 ({pca.explained_variance_ratio_[2]:.1%})")
        ax.legend()
        plt.tight_layout()
        plt.show()

    # Utilisation
    # robust_3d_svm_plot(X_phase_cos_sin, y, best_svm)


    def full_visualization(X, y, model, feature_names):
        """Complete visualization package"""
        # 1. Robust 3D version
        robust_3d_svm_plot(X, y, model)
        
        # 2. 2D projections with decision boundaries
        def plot_2d_decision(X, y, model):
            pca = PCA(n_components=2)
            X_pca = pca.fit_transform(X)
            
            # Create the grid
            h = 0.02
            x_min, x_max = X_pca[:, 0].min()-1, X_pca[:, 0].max()+1
            y_min, y_max = X_pca[:, 1].min()-1, X_pca[:, 1].max()+1
            xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                                 np.arange(y_min, y_max, h))
            
            # Predictions
            Z = model.predict(pca.inverse_transform(np.c_[xx.ravel(), yy.ravel()]))
            Z = np.array([{'i':0, 'a':1, 'u':2}[v] for v in Z]).reshape(xx.shape)
            
            # Plot
            plt.figure(figsize=(10,8))
            plt.contourf(xx, yy, Z, alpha=0.3, cmap=ListedColormap(['#FFAAAA', '#AAFFAA', '#AAAAFF']))
            
            # Real points
            for vowel, color in zip(['i', 'a', 'u'], ['red', 'green', 'blue']):
                idx = (y == vowel)
                plt.scatter(X_pca[idx, 0], X_pca[idx, 1], c=color, label=vowel, 
                           edgecolor='k', alpha=0.8)
            
            plt.title("SVM Decision Boundaries (2D Projection)")
            plt.xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.1%})")
            plt.ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.1%})")
            plt.legend()
            plt.grid(alpha=0.2)
            plt.show()
        
        plot_2d_decision(X, y, model)
        
        # 3. Feature matrix (if fewer than 15 features)
        if X.shape[1] <= 15:
            plt.figure(figsize=(12,10))
            pd.plotting.scatter_matrix(
                pd.DataFrame(X, columns=feature_names),
                c=pd.Series(y).map({'i':'red', 'a':'green', 'u':'blue'}),
                alpha=0.7,
                diagonal='hist',
                figsize=(12,10)
            )
            plt.suptitle("Feature Matrix per Class", y=1.02)
            plt.tight_layout()
            plt.show()

    # Example of use
    feature_names = [f"Art_{i}" for i in range(X_train.shape[1])]  # Adapt with your phase_cos_sin names
    full_visualization(X_train, y, best_svm, feature_names) # phase_cos_sin


from sklearn.manifold import TSNE

# t-SNE projection (better for visualizations)
tsne = TSNE(n_components=2, perplexity=30, random_state=42)
X_tsne = tsne.fit_transform(X_train) # phase_cos_sin
plt.scatter(X_tsne[:,0], X_tsne[:,1], c=pd.Series(y).map({'i':'red', 'a':'green', 'u':'blue'}))
plt.title("t-SNE projection of the data")
plt.show()