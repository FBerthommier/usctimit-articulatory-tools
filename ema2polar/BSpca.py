import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt

# Simulated data: Replace this with your actual EMA data loading step
# Assume data is shape (n_frames, 6) for TTx, TTy, LIx, LIy, TBx, TBy, TDx, TDy and JH (Jaw Height)
n_frames = 5353
np.random.seed(0)
TT = np.random.rand(n_frames, 2)  # TTx, TTy
LI = np.random.rand(n_frames, 2)  # LIx, LIy
TB = np.random.rand(n_frames, 2)  # TBx, TBy
TD = np.random.rand(n_frames, 2)  # TDx, TDy
JH = np.random.rand(n_frames, 1)  # Jaw Height parameter

# Stack EMA data
ema_coords = np.hstack([TT, LI, TB, TD])  # shape: (n_frames, 8)

# Step 1: Linear regression to estimate JH contribution
reg = LinearRegression()
reg.fit(JH, ema_coords)
JH_contribution = reg.predict(JH)

# Subtract JH contribution to get residue
residue = ema_coords - JH_contribution

# Step 2: Extract TB and TD from the 4 variables of mid and back tongue (TBx, TBy, TDx, TDy)
TB_TD_residue = residue[:, 4:]  # columns 4 to 7: TBx, TBy, TDx, TDy
pca_tb_td = PCA(n_components=2)
TB_TD_components = pca_tb_td.fit_transform(TB_TD_residue)

# Step 3: Extract TT from the residue of tongue tip sensor (TTx, TTy)
TT_residue = residue[:, 0:2]  # columns 0 to 1: TTx, TTy
pca_tt = PCA(n_components=1)
TT_component = pca_tt.fit_transform(TT_residue)

# Final matrix of articulatory parameters: JH, TT, TB, TD
articulatory_params = np.hstack([JH, TT_component, TB_TD_components])

# Labels: ['JH', 'TT', 'TB', 'TD']
print("Articulatory parameter shape:", articulatory_params.shape)

# Optional: Visualize explained variance
plt.figure(figsize=(8, 4))
plt.bar(['TT', 'TB', 'TD'], 
        [pca_tt.explained_variance_ratio_[0], 
         pca_tb_td.explained_variance_ratio_[0], 
         pca_tb_td.explained_variance_ratio_[1]])
plt.ylabel("Explained Variance Ratio")
plt.title("Articulatory Parameter Contribution")
plt.tight_layout()
plt.show()
