import numpy as np
from sklearn.decomposition import PCA, FastICA
import matplotlib.pyplot as plt
import argparse

_p = argparse.ArgumentParser(description="ICA of the tongue matrix (output of cumlangue.py).")
_p.add_argument("--matrix", default="langue_matrix.npy", help="langue_matrix.npy file")
_a, _ = _p.parse_known_args()

# Load
X = np.load(_a.matrix).T  # shape: (n_samples, 7)
print(f"Loaded shape: {X.shape}")

# Split data / classes
X_data = X[:, :6]         # articulatory data
labels = X[:, 6].astype(int)  # 1=i, 2=a, 3=u

# PCA to reduce (optionally to 3D; here we keep 6D but PCA-center)
pca = PCA(n_components=6)
X_pca = pca.fit_transform(X_data)

# ICA on the PCA-reduced (centered) data
ica = FastICA(n_components=3, random_state=0)
X_ica = ica.fit_transform(X_pca)

# Colors & legends
couleurs = {1: 'blue', 2: 'red', 3: 'green'}
noms = {1: '/i/', 2: '/a/', 3: '/u/'}

# Display
plt.figure(figsize=(10, 4))

plt.subplot(1, 2, 1)
for k in [1, 2, 3]:
    mask = labels == k
    plt.scatter(X_ica[mask, 0], X_ica[mask, 1], s=5, alpha=0.6,
                color=couleurs[k], label=noms[k])
plt.title("ICA after PCA: comp. 1 vs 2")
plt.legend()

plt.subplot(1, 2, 2)
for k in [1, 2, 3]:
    mask = labels == k
    plt.scatter(X_ica[mask, 1], X_ica[mask, 2], s=5, alpha=0.6,
                color=couleurs[k], label=noms[k])
plt.title("ICA after PCA: comp. 2 vs 3")
plt.legend()

plt.tight_layout()
plt.show()
