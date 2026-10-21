import os
import sys
import argparse
import numpy as np
import scipy.io
import csv
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.usc import usc_dir

_p = argparse.ArgumentParser(
    description="Extraction de la matrice langue (TT/TB/TD, trames milieu de voyelles) -> langue_matrix.npy.")
_p.add_argument("--usc-timit-root", default=None)
_p.add_argument("--speaker", default="F5")
_p.add_argument("--n-max", type=int, default=460)
_a, _ = _p.parse_known_args()

# Initialisation
base_path = usc_dir("mat", speaker=_a.speaker, cli_root=_a.usc_timit_root).parent
n_max = _a.n_max  # ajuster selon le corpus
voyelles_cibles = {
    'i': ['iy'], # 'ih'],
    'a': ['aa'], # 'ae'],
    'u': ['uw']  # , 'uh']
}
classe_map = {'i': 1, 'a': 2, 'u': 3}

# Accumulateurs
langue_data = []  # liste de [TTx, TTy, TBx, TBy, TDx, TDy]
classes = []      # liste de classe : 1, 2, 3

# Boucle sur les fichiers
for start in range(1, n_max, 5):
    end = start + 4
    name = f"usctimit_ema_{_a.speaker.lower()}_{start:03d}_{end:03d}"
    mat_path = os.path.join(base_path, f"mat/{name}.mat")
    trans_path = os.path.join(base_path, f"trans/{name}.trans")

    if not os.path.exists(mat_path) or not os.path.exists(trans_path):
        print(f"❌ Fichier(s) manquant(s) pour {name}")
        continue

    # Chargement du .mat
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

    ema_srate = list(channel_dict.values())[0]['srate']
    n_frames = list(channel_dict.values())[0]['signal'].shape[0]

    # Chargement .trans
    phonemes = []
    with open(trans_path, 'r') as f:
        reader = csv.reader(f)
        for row in reader:
            if len(row) >= 3:
                start_time = float(row[0])
                end_time = float(row[1])
                phoneme = row[2].strip().lower()
                phonemes.append((start_time, end_time, phoneme))

    # Sélection des trames milieu
    labels = {'i': [], 'a': [], 'u': []}
    for start_time, end_time, phn in phonemes:
        for target, arpabet_list in voyelles_cibles.items():
            if phn in arpabet_list:
                start_idx = int(start_time * ema_srate)
                end_idx = int(end_time * ema_srate)
                mid_idx = (start_idx + end_idx) // 2
                if 0 <= mid_idx < n_frames:
                    labels[target].append(mid_idx)

    # Extraction et accumulation
    for voyelle, indices in labels.items():
        class_id = classe_map[voyelle]
        for idx in indices:
            try:
                TTx = channel_dict['TT']['signal'][idx, 0]
                TTy = channel_dict['TT']['signal'][idx, 1]
                TBx = channel_dict['TB']['signal'][idx, 0]
                TBy = channel_dict['TB']['signal'][idx, 1]
                TDx = channel_dict['TD']['signal'][idx, 0]
                TDy = channel_dict['TD']['signal'][idx, 1]
                langue_data.append([TTx, TTy, TBx, TBy, TDx, TDy])
                classes.append(class_id)
            except KeyError as e:
                print(f"❌ Capteur manquant ({e}) dans {name}, trame {idx}")
            except IndexError:
                print(f"❌ Trame hors limites ({idx}) dans {name}")

# Construction finale de la matrice
if langue_data:
    langue_array = np.array(langue_data).T          # (6, N)
    class_array = np.array(classes).reshape(1, -1)  # (1, N)
    langue_matrix = np.vstack([langue_array, class_array])  # (7, N)

    np.save("langue_matrix.npy", langue_matrix)
    print(f"✅ Matrice langue enregistrée avec shape {langue_matrix.shape}")
else:
    print("⚠️ Aucune donnée langue extraite.")
