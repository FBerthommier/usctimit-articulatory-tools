"""
Sélecteur optimal de voie de référence pour projection 3D
Critère : minimiser la distorsion du plongement
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import rankdata

def evaluate_reference_candidates(corr_matrix, sensor_names=None):
    """
    Évalue TOUTES les voies comme références potentielles
    et recommande la meilleure selon plusieurs critères

    Parameters:
    -----------
    corr_matrix : ndarray, shape (n, n)
        Matrice de corrélation
    sensor_names : list of str
        Noms des capteurs
        
    Returns:
    --------
    dict avec scores et recommandation
    """
    n = corr_matrix.shape[0]

    if sensor_names is None:
        sensor_names = [f'S{i+1}' for i in range(n)]

    # Décomposition spectrale
    eigenvalues, eigenvectors = np.linalg.eigh(corr_matrix)
    idx = eigenvalues.argsort()[::-1]
    eigenvalues = eigenvalues[idx]
    eigenvectors = eigenvectors[:, idx]
    eigenvalues = np.maximum(eigenvalues, 0)

    # Positions dans l'espace complet
    positions_full = eigenvectors * np.sqrt(eigenvalues)

    # Initialiser résultats
    results = {
        'sensor_names': sensor_names,
        'mean_correlation': np.zeros(n),
        'variance_contribution': np.zeros(n),
        'centrality': np.zeros(n),
        'distortion_if_reference': np.zeros(n),
        'combined_score': np.zeros(n)
    }

    # ========== CRITÈRE 1 : Corrélation moyenne ==========
    for i in range(n):
        others = [j for j in range(n) if j != i]
        results['mean_correlation'][i] = np.mean(np.abs(corr_matrix[i, others]))

    # ========== CRITÈRE 2 : Contribution à la variance ==========
    # Longueur dans l'espace complet (plus petit = mieux)
    lengths_full = np.linalg.norm(positions_full, axis=1)
    results['variance_contribution'] = lengths_full

    # ========== CRITÈRE 3 : Centralité (degré pondéré) ==========
    # Somme des corrélations absolues
    for i in range(n):
        results['centrality'][i] = np.sum(np.abs(corr_matrix[i, :])) - 1  # Exclure diag

    # ========== CRITÈRE 4 : Distorsion induite ==========
    # Simuler projection avec chaque voie comme référence
    print("Calcul de la distorsion pour chaque référence possible...")

    for ref_idx in range(n):
        # Calculer positions 3D avec cette référence
        positions_3d, _ = compute_3d_positions_from_correlation(
            corr_matrix, ref_idx
        )
        
        # Calculer stress (distorsion)
        stress = compute_stress(positions_full, positions_3d)
        results['distortion_if_reference'][ref_idx] = stress
        
        if ref_idx % 3 == 0:
            print(f"  {ref_idx+1}/{n}...", end='\r')

    print(f"  {n}/{n} ✓")

    # ========== SCORE COMBINÉ ==========
    # Normaliser chaque critère [0, 1] et convertir en "meilleur = plus grand"

    # Rang (1 = meilleur)
    rank_corr = rankdata(-results['mean_correlation'])  # Plus grand = mieux
    rank_var = rankdata(results['variance_contribution'])  # Plus petit = mieux
    rank_cent = rankdata(-results['centrality'])  # Plus grand = mieux
    rank_dist = rankdata(results['distortion_if_reference'])  # Plus petit = mieux

    # Score combiné (somme des rangs, plus petit = mieux)
    combined_rank = rank_corr + rank_var + rank_cent + rank_dist

    # Convertir en score (plus grand = mieux)
    results['combined_score'] = (n + 1) - combined_rank / 4

    # Meilleure référence
    best_idx = np.argmax(results['combined_score'])

    results['best_reference'] = best_idx
    results['best_name'] = sensor_names[best_idx]

    return results

def compute_3d_positions_from_correlation(corr_matrix, reference_idx):
    """Version simplifiée pour évaluation rapide"""
    eigenvalues, eigenvectors = np.linalg.eigh(corr_matrix)
    idx = eigenvalues.argsort()[::-1]
    eigenvalues = eigenvalues[idx]
    eigenvectors = eigenvectors[:, idx]
    eigenvalues = np.maximum(eigenvalues, 0)

    positions = eigenvectors[:, :3] * np.sqrt(eigenvalues[:3])

    # Rotation simple pour aligner référence sur X
    ref_vector = positions[reference_idx]
    ref_length = np.linalg.norm(ref_vector)

    if ref_length > 1e-10:
        # Rotation dans plan XY
        angle = np.arctan2(ref_vector[1], ref_vector[0])
        cos_a = np.cos(-angle)
        sin_a = np.sin(-angle)
        
        rotation_z = np.array([
            [cos_a, -sin_a, 0],
            [sin_a,  cos_a, 0],
            [0,      0,     1]
        ])
        
        positions = positions @ rotation_z.T
        
        # Rescaler
        current_x = positions[reference_idx, 0]
        if abs(current_x) > 1e-10:
            positions = positions * (ref_length / current_x)

    return positions, eigenvalues

def compute_stress(positions_full, positions_3d):
    """Calcule le stress de Kruskal"""
    n = positions_full.shape[0]

    # Distances
    d_full = 0
    d_3d = 0
    stress_sum = 0

    for i in range(n):
        for j in range(i+1, n):
            dist_full = np.linalg.norm(positions_full[i] - positions_full[j])
            dist_3d = np.linalg.norm(positions_3d[i] - positions_3d[j])
            
            stress_sum += (dist_3d - dist_full)**2
            d_full += dist_full**2

    return np.sqrt(stress_sum / (d_full + 1e-10))

def plot_reference_comparison(results):
    """
    Visualise la comparaison des références potentielles
    """
    n = len(results['sensor_names'])
    sensor_names = results['sensor_names']
    best_idx = results['best_reference']

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))

    # Couleurs : meilleur en vert, pire en rouge
    def get_colors(values, reverse=False):
        if reverse:
            values = -values
        normalized = (values - np.min(values)) / (np.max(values) - np.min(values) + 1e-10)
        colors = plt.cm.RdYlGn(normalized)
        return colors

    # ========== SUBPLOT 1 : Corrélation moyenne ==========
    ax = axes[0, 0]
    colors = get_colors(results['mean_correlation'])
    bars = ax.barh(range(n), results['mean_correlation'], color=colors, 
                   edgecolor='black', linewidth=1)
    bars[best_idx].set_linewidth(3)
    bars[best_idx].set_edgecolor('blue')

    ax.set_yticks(range(n))
    ax.set_yticklabels(sensor_names, fontsize=9)
    ax.set_xlabel('Corrélation moyenne', fontsize=10, fontweight='bold')
    ax.set_title('Critère 1 : Corrélation moyenne\n(plus élevée = mieux)', 
                fontsize=11, fontweight='bold')
    ax.grid(axis='x', alpha=0.3)
    ax.axvline(results['mean_correlation'][best_idx], color='blue', 
              linestyle='--', linewidth=2, alpha=0.5)

    # ========== SUBPLOT 2 : Contribution variance ==========
    ax = axes[0, 1]
    colors = get_colors(results['variance_contribution'], reverse=True)
    bars = ax.barh(range(n), results['variance_contribution'], color=colors,
                   edgecolor='black', linewidth=1)
    bars[best_idx].set_linewidth(3)
    bars[best_idx].set_edgecolor('blue')

    ax.set_yticks(range(n))
    ax.set_yticklabels(sensor_names, fontsize=9)
    ax.set_xlabel('Longueur vecteur', fontsize=10, fontweight='bold')
    ax.set_title('Critère 2 : Contribution variance\n(plus faible = mieux)',
                fontsize=11, fontweight='bold')
    ax.grid(axis='x', alpha=0.3)
    ax.axvline(results['variance_contribution'][best_idx], color='blue',
              linestyle='--', linewidth=2, alpha=0.5)

    # ========== SUBPLOT 3 : Centralité ==========
    ax = axes[0, 2]
    colors = get_colors(results['centrality'])
    bars = ax.barh(range(n), results['centrality'], color=colors,
                   edgecolor='black', linewidth=1)
    bars[best_idx].set_linewidth(3)
    bars[best_idx].set_edgecolor('blue')

    ax.set_yticks(range(n))
    ax.set_yticklabels(sensor_names, fontsize=9)
    ax.set_xlabel('Centralité', fontsize=10, fontweight='bold')
    ax.set_title('Critère 3 : Centralité réseau\n(plus élevée = mieux)',
                fontsize=11, fontweight='bold')
    ax.grid(axis='x', alpha=0.3)
    ax.axvline(results['centrality'][best_idx], color='blue',
              linestyle='--', linewidth=2, alpha=0.5)

    # ========== SUBPLOT 4 : Distorsion ==========
    ax = axes[1, 0]
    colors = get_colors(results['distortion_if_reference'], reverse=True)
    bars = ax.barh(range(n), results['distortion_if_reference'], color=colors,
                   edgecolor='black', linewidth=1)
    bars[best_idx].set_linewidth(3)
    bars[best_idx].set_edgecolor('blue')

    ax.set_yticks(range(n))
    ax.set_yticklabels(sensor_names, fontsize=9)
    ax.set_xlabel('Stress (distorsion)', fontsize=10, fontweight='bold')
    ax.set_title('Critère 4 : Distorsion induite\n(plus faible = mieux)',
                fontsize=11, fontweight='bold')
    ax.grid(axis='x', alpha=0.3)
    ax.axvline(results['distortion_if_reference'][best_idx], color='blue',
              linestyle='--', linewidth=2, alpha=0.5)

    # ========== SUBPLOT 5 : Score combiné ==========
    ax = axes[1, 1]
    colors = get_colors(results['combined_score'])
    bars = ax.barh(range(n), results['combined_score'], color=colors,
                   edgecolor='black', linewidth=1)
    bars[best_idx].set_linewidth(3)
    bars[best_idx].set_edgecolor('blue')

    ax.set_yticks(range(n))
    ax.set_yticklabels(sensor_names, fontsize=9)
    ax.set_xlabel('Score combiné', fontsize=10, fontweight='bold')
    ax.set_title('SCORE FINAL COMBINÉ\n(plus élevé = mieux)',
                fontsize=11, fontweight='bold')
    ax.grid(axis='x', alpha=0.3)

    # Annotation meilleure
    best_score = results['combined_score'][best_idx]
    ax.text(best_score * 1.05, best_idx, '★ MEILLEUR', 
           fontsize=10, fontweight='bold', color='blue', va='center')

    # ========== SUBPLOT 6 : Résumé ==========
    ax = axes[1, 2]
    ax.axis('off')

    summary_text = "RECOMMANDATION FINALE\n"
    summary_text += "=" * 40 + "\n\n"
    summary_text += f"Meilleure référence:\n"
    summary_text += f"  {results['best_name']} (#{best_idx + 1})\n\n"

    summary_text += f"Raisons:\n"
    summary_text += f"  • Corrélation moy: {results['mean_correlation'][best_idx]:.3f}\n"
    summary_text += f"    (rang: {rankdata(-results['mean_correlation'])[best_idx]:.0f}/{n})\n\n"
    summary_text += f"  • Contribution var: {results['variance_contribution'][best_idx]:.3f}\n"
    summary_text += f"    (rang: {rankdata(results['variance_contribution'])[best_idx]:.0f}/{n})\n\n"
    summary_text += f"  • Centralité: {results['centrality'][best_idx]:.3f}\n"
    summary_text += f"    (rang: {rankdata(-results['centrality'])[best_idx]:.0f}/{n})\n\n"
    summary_text += f"  • Distorsion: {results['distortion_if_reference'][best_idx]:.4f}\n"
    summary_text += f"    (rang: {rankdata(results['distortion_if_reference'])[best_idx]:.0f}/{n})\n\n"

    summary_text += f"Score final: {results['combined_score'][best_idx]:.2f}\n"

    ax.text(0.05, 0.95, summary_text, transform=ax.transAxes,
           fontsize=11, verticalalignment='top', family='monospace',
           bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8,
                    edgecolor='blue', linewidth=2))

    plt.suptitle('Comparaison des voies de référence candidates\n' +
                f'★ Meilleure: {results["best_name"]}',
                fontsize=14, fontweight='bold', y=0.98)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    return fig

# ==============================================================================
# EXEMPLE D'UTILISATION
# ==============================================================================

if __name__ == "__main__":
    print("="*70)
    print("SÉLECTEUR OPTIMAL DE VOIE DE RÉFÉRENCE")
    print("="*70)

    # Données de test
    np.random.seed(42)
    n_sensors = 12
    n_timepoints = 1000

    # Simuler données avec structure de corrélation
    t = np.linspace(0, 10, n_timepoints)
    ema_data = np.zeros((n_sensors, n_timepoints))

    # Signal de base
    base_signal = np.sin(2 * np.pi * 0.5 * t)

    # Capteur central fortement corrélé (bon candidat)
    ema_data[5, :] = 0.9 * base_signal + 0.1 * np.random.randn(n_timepoints)

    # Autres capteurs variablement corrélés
    for i in range(n_sensors):
        if i != 5:
            correlation = 0.7 + 0.2 * np.cos(i * np.pi / 6)
            independent = np.sin(2 * np.pi * (0.3 + i * 0.05) * t)
            ema_data[i, :] = (correlation * base_signal + 
                             (1 - correlation) * independent +
                             0.15 * np.random.randn(n_timepoints))

    # Matrice de corrélation
    corr_matrix = np.corrcoef(ema_data[:, :250])

    sensor_names = ['UL', 'LL', 'JAW', 'TT', 'TB', 'TD', 
                   'VEL', 'LAR', 'LIP1', 'LIP2', 'TONG1', 'TONG2']

    print(f"\nAnalyse de {n_sensors} capteurs...")
    print(f"Évaluation de toutes les références possibles...\n")

    # Évaluation
    results = evaluate_reference_candidates(corr_matrix, sensor_names)

    # Affichage
    print("\n" + "="*70)
    print("RÉSULTATS")
    print("="*70)
    print(f"\n★ MEILLEURE RÉFÉRENCE : {results['best_name']} (#{results['best_reference'] + 1})")
    print(f"\nScore: {results['combined_score'][results['best_reference']]:.2f}")
    print(f"Distorsion: {results['distortion_if_reference'][results['best_reference']]:.4f}")

    # Top 3
    print("\n" + "-"*70)
    print("TOP 3 MEILLEURES RÉFÉRENCES:")
    print("-"*70)

    top3_idx = np.argsort(results['combined_score'])[::-1][:3]
    for rank, idx in enumerate(top3_idx, 1):
        print(f"\n{rank}. {sensor_names[idx]}")
        print(f"   Score: {results['combined_score'][idx]:.2f}")
        print(f"   Distorsion: {results['distortion_if_reference'][idx]:.4f}")
        print(f"   Corrélation moy: {results['mean_correlation'][idx]:.3f}")

    # Visualisation
    fig = plot_reference_comparison(results)
    plt.savefig('reference_comparison.png', dpi=300, bbox_inches='tight')
    print("\n✓ Figure sauvegardée : reference_comparison.png")

    plt.show()

    print("\n" + "="*70)
    print("COMMENT UTILISER AVEC VOS DONNÉES")
    print("="*70)
    print("""
# Charger vos données
ema_data = np.loadtxt('votre_fichier.txt')
corr_matrix = np.corrcoef(ema_data[:, :250])  # Première fenêtre

# Trouver meilleure référence
results = evaluate_reference_candidates(corr_matrix, sensor_names)

# Utiliser la meilleure
best_ref = results['best_reference']
print(f"Utiliser {sensor_names[best_ref]} comme référence")

# Visualiser
fig = plot_reference_comparison(results)
plt.show()
""")