"""
Optimal reference-channel selector for 3D projection
Criterion: minimize the embedding distortion
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import rankdata

def evaluate_reference_candidates(corr_matrix, sensor_names=None):
    """
    Evaluate ALL channels as potential references
    and recommend the best one according to several criteria

    Parameters:
    -----------
    corr_matrix : ndarray, shape (n, n)
        Correlation matrix
    sensor_names : list of str
        Sensor names

    Returns:
    --------
    dict with scores and recommendation
    """
    n = corr_matrix.shape[0]

    if sensor_names is None:
        sensor_names = [f'S{i+1}' for i in range(n)]

    # Spectral decomposition
    eigenvalues, eigenvectors = np.linalg.eigh(corr_matrix)
    idx = eigenvalues.argsort()[::-1]
    eigenvalues = eigenvalues[idx]
    eigenvectors = eigenvectors[:, idx]
    eigenvalues = np.maximum(eigenvalues, 0)

    # Positions in the full space
    positions_full = eigenvectors * np.sqrt(eigenvalues)

    # Initialize results
    results = {
        'sensor_names': sensor_names,
        'mean_correlation': np.zeros(n),
        'variance_contribution': np.zeros(n),
        'centrality': np.zeros(n),
        'distortion_if_reference': np.zeros(n),
        'combined_score': np.zeros(n)
    }

    # ========== CRITERION 1: Mean correlation ==========
    for i in range(n):
        others = [j for j in range(n) if j != i]
        results['mean_correlation'][i] = np.mean(np.abs(corr_matrix[i, others]))

    # ========== CRITERION 2: Contribution to variance ==========
    # Length in the full space (smaller = better)
    lengths_full = np.linalg.norm(positions_full, axis=1)
    results['variance_contribution'] = lengths_full

    # ========== CRITERION 3: Centrality (weighted degree) ==========
    # Sum of absolute correlations
    for i in range(n):
        results['centrality'][i] = np.sum(np.abs(corr_matrix[i, :])) - 1  # Exclude diag

    # ========== CRITERION 4: Induced distortion ==========
    # Simulate projection with each channel as the reference
    print("Computing the distortion for each possible reference...")

    for ref_idx in range(n):
        # Compute the 3D positions with this reference
        positions_3d, _ = compute_3d_positions_from_correlation(
            corr_matrix, ref_idx
        )
        
        # Compute the stress (distortion)
        stress = compute_stress(positions_full, positions_3d)
        results['distortion_if_reference'][ref_idx] = stress
        
        if ref_idx % 3 == 0:
            print(f"  {ref_idx+1}/{n}...", end='\r')

    print(f"  {n}/{n} ✓")

    # ========== COMBINED SCORE ==========
    # Normalize each criterion [0, 1] and convert to "best = largest"

    # Rank (1 = best)
    rank_corr = rankdata(-results['mean_correlation'])  # Larger = better
    rank_var = rankdata(results['variance_contribution'])  # Smaller = better
    rank_cent = rankdata(-results['centrality'])  # Larger = better
    rank_dist = rankdata(results['distortion_if_reference'])  # Smaller = better

    # Combined score (sum of ranks, smaller = better)
    combined_rank = rank_corr + rank_var + rank_cent + rank_dist

    # Convert to a score (larger = better)
    results['combined_score'] = (n + 1) - combined_rank / 4

    # Best reference
    best_idx = np.argmax(results['combined_score'])

    results['best_reference'] = best_idx
    results['best_name'] = sensor_names[best_idx]

    return results

def compute_3d_positions_from_correlation(corr_matrix, reference_idx):
    """Simplified version for quick evaluation"""
    eigenvalues, eigenvectors = np.linalg.eigh(corr_matrix)
    idx = eigenvalues.argsort()[::-1]
    eigenvalues = eigenvalues[idx]
    eigenvectors = eigenvectors[:, idx]
    eigenvalues = np.maximum(eigenvalues, 0)

    positions = eigenvectors[:, :3] * np.sqrt(eigenvalues[:3])

    # Simple rotation to align the reference on X
    ref_vector = positions[reference_idx]
    ref_length = np.linalg.norm(ref_vector)

    if ref_length > 1e-10:
        # Rotation in the XY plane
        angle = np.arctan2(ref_vector[1], ref_vector[0])
        cos_a = np.cos(-angle)
        sin_a = np.sin(-angle)
        
        rotation_z = np.array([
            [cos_a, -sin_a, 0],
            [sin_a,  cos_a, 0],
            [0,      0,     1]
        ])
        
        positions = positions @ rotation_z.T
        
        # Rescale
        current_x = positions[reference_idx, 0]
        if abs(current_x) > 1e-10:
            positions = positions * (ref_length / current_x)

    return positions, eigenvalues

def compute_stress(positions_full, positions_3d):
    """Compute the Kruskal stress"""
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
    Visualize the comparison of potential references
    """
    n = len(results['sensor_names'])
    sensor_names = results['sensor_names']
    best_idx = results['best_reference']

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))

    # Colors: best in green, worst in red
    def get_colors(values, reverse=False):
        if reverse:
            values = -values
        normalized = (values - np.min(values)) / (np.max(values) - np.min(values) + 1e-10)
        colors = plt.cm.RdYlGn(normalized)
        return colors

    # ========== SUBPLOT 1: Mean correlation ==========
    ax = axes[0, 0]
    colors = get_colors(results['mean_correlation'])
    bars = ax.barh(range(n), results['mean_correlation'], color=colors, 
                   edgecolor='black', linewidth=1)
    bars[best_idx].set_linewidth(3)
    bars[best_idx].set_edgecolor('blue')

    ax.set_yticks(range(n))
    ax.set_yticklabels(sensor_names, fontsize=9)
    ax.set_xlabel('Mean correlation', fontsize=10, fontweight='bold')
    ax.set_title('Criterion 1: Mean correlation\n(higher = better)', 
                fontsize=11, fontweight='bold')
    ax.grid(axis='x', alpha=0.3)
    ax.axvline(results['mean_correlation'][best_idx], color='blue', 
              linestyle='--', linewidth=2, alpha=0.5)

    # ========== SUBPLOT 2: Variance contribution ==========
    ax = axes[0, 1]
    colors = get_colors(results['variance_contribution'], reverse=True)
    bars = ax.barh(range(n), results['variance_contribution'], color=colors,
                   edgecolor='black', linewidth=1)
    bars[best_idx].set_linewidth(3)
    bars[best_idx].set_edgecolor('blue')

    ax.set_yticks(range(n))
    ax.set_yticklabels(sensor_names, fontsize=9)
    ax.set_xlabel('Vector length', fontsize=10, fontweight='bold')
    ax.set_title('Criterion 2: Variance contribution\n(lower = better)',
                fontsize=11, fontweight='bold')
    ax.grid(axis='x', alpha=0.3)
    ax.axvline(results['variance_contribution'][best_idx], color='blue',
              linestyle='--', linewidth=2, alpha=0.5)

    # ========== SUBPLOT 3: Centrality ==========
    ax = axes[0, 2]
    colors = get_colors(results['centrality'])
    bars = ax.barh(range(n), results['centrality'], color=colors,
                   edgecolor='black', linewidth=1)
    bars[best_idx].set_linewidth(3)
    bars[best_idx].set_edgecolor('blue')

    ax.set_yticks(range(n))
    ax.set_yticklabels(sensor_names, fontsize=9)
    ax.set_xlabel('Centrality', fontsize=10, fontweight='bold')
    ax.set_title('Criterion 3: Network centrality\n(higher = better)',
                fontsize=11, fontweight='bold')
    ax.grid(axis='x', alpha=0.3)
    ax.axvline(results['centrality'][best_idx], color='blue',
              linestyle='--', linewidth=2, alpha=0.5)

    # ========== SUBPLOT 4: Distortion ==========
    ax = axes[1, 0]
    colors = get_colors(results['distortion_if_reference'], reverse=True)
    bars = ax.barh(range(n), results['distortion_if_reference'], color=colors,
                   edgecolor='black', linewidth=1)
    bars[best_idx].set_linewidth(3)
    bars[best_idx].set_edgecolor('blue')

    ax.set_yticks(range(n))
    ax.set_yticklabels(sensor_names, fontsize=9)
    ax.set_xlabel('Stress (distortion)', fontsize=10, fontweight='bold')
    ax.set_title('Criterion 4: Induced distortion\n(lower = better)',
                fontsize=11, fontweight='bold')
    ax.grid(axis='x', alpha=0.3)
    ax.axvline(results['distortion_if_reference'][best_idx], color='blue',
              linestyle='--', linewidth=2, alpha=0.5)

    # ========== SUBPLOT 5: Combined score ==========
    ax = axes[1, 1]
    colors = get_colors(results['combined_score'])
    bars = ax.barh(range(n), results['combined_score'], color=colors,
                   edgecolor='black', linewidth=1)
    bars[best_idx].set_linewidth(3)
    bars[best_idx].set_edgecolor('blue')

    ax.set_yticks(range(n))
    ax.set_yticklabels(sensor_names, fontsize=9)
    ax.set_xlabel('Combined score', fontsize=10, fontweight='bold')
    ax.set_title('FINAL COMBINED SCORE\n(higher = better)',
                fontsize=11, fontweight='bold')
    ax.grid(axis='x', alpha=0.3)

    # Best annotation
    best_score = results['combined_score'][best_idx]
    ax.text(best_score * 1.05, best_idx, '★ BEST', 
           fontsize=10, fontweight='bold', color='blue', va='center')

    # ========== SUBPLOT 6: Summary ==========
    ax = axes[1, 2]
    ax.axis('off')

    summary_text = "FINAL RECOMMENDATION\n"
    summary_text += "=" * 40 + "\n\n"
    summary_text += f"Best reference:\n"
    summary_text += f"  {results['best_name']} (#{best_idx + 1})\n\n"

    summary_text += f"Reasons:\n"
    summary_text += f"  • Mean correlation: {results['mean_correlation'][best_idx]:.3f}\n"
    summary_text += f"    (rank: {rankdata(-results['mean_correlation'])[best_idx]:.0f}/{n})\n\n"
    summary_text += f"  • Variance contribution: {results['variance_contribution'][best_idx]:.3f}\n"
    summary_text += f"    (rank: {rankdata(results['variance_contribution'])[best_idx]:.0f}/{n})\n\n"
    summary_text += f"  • Centrality: {results['centrality'][best_idx]:.3f}\n"
    summary_text += f"    (rank: {rankdata(-results['centrality'])[best_idx]:.0f}/{n})\n\n"
    summary_text += f"  • Distortion: {results['distortion_if_reference'][best_idx]:.4f}\n"
    summary_text += f"    (rank: {rankdata(results['distortion_if_reference'])[best_idx]:.0f}/{n})\n\n"

    summary_text += f"Final score: {results['combined_score'][best_idx]:.2f}\n"

    ax.text(0.05, 0.95, summary_text, transform=ax.transAxes,
           fontsize=11, verticalalignment='top', family='monospace',
           bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8,
                    edgecolor='blue', linewidth=2))

    plt.suptitle('Comparison of candidate reference channels\n' +
                f'★ Best: {results["best_name"]}',
                fontsize=14, fontweight='bold', y=0.98)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    return fig

# ==============================================================================
# USAGE EXAMPLE
# ==============================================================================

if __name__ == "__main__":
    print("="*70)
    print("OPTIMAL REFERENCE-CHANNEL SELECTOR")
    print("="*70)

    # Test data
    np.random.seed(42)
    n_sensors = 12
    n_timepoints = 1000

    # Simulate data with a correlation structure
    t = np.linspace(0, 10, n_timepoints)
    ema_data = np.zeros((n_sensors, n_timepoints))

    # Base signal
    base_signal = np.sin(2 * np.pi * 0.5 * t)

    # Central sensor strongly correlated (good candidate)
    ema_data[5, :] = 0.9 * base_signal + 0.1 * np.random.randn(n_timepoints)

    # Other sensors with varying correlation
    for i in range(n_sensors):
        if i != 5:
            correlation = 0.7 + 0.2 * np.cos(i * np.pi / 6)
            independent = np.sin(2 * np.pi * (0.3 + i * 0.05) * t)
            ema_data[i, :] = (correlation * base_signal + 
                             (1 - correlation) * independent +
                             0.15 * np.random.randn(n_timepoints))

    # Correlation matrix
    corr_matrix = np.corrcoef(ema_data[:, :250])

    sensor_names = ['UL', 'LL', 'JAW', 'TT', 'TB', 'TD', 
                   'VEL', 'LAR', 'LIP1', 'LIP2', 'TONG1', 'TONG2']

    print(f"\nAnalyzing {n_sensors} sensors...")
    print(f"Evaluating all possible references...\n")

    # Evaluation
    results = evaluate_reference_candidates(corr_matrix, sensor_names)

    # Display
    print("\n" + "="*70)
    print("RESULTS")
    print("="*70)
    print(f"\n★ BEST REFERENCE: {results['best_name']} (#{results['best_reference'] + 1})")
    print(f"\nScore: {results['combined_score'][results['best_reference']]:.2f}")
    print(f"Distortion: {results['distortion_if_reference'][results['best_reference']]:.4f}")

    # Top 3
    print("\n" + "-"*70)
    print("TOP 3 BEST REFERENCES:")
    print("-"*70)

    top3_idx = np.argsort(results['combined_score'])[::-1][:3]
    for rank, idx in enumerate(top3_idx, 1):
        print(f"\n{rank}. {sensor_names[idx]}")
        print(f"   Score: {results['combined_score'][idx]:.2f}")
        print(f"   Distortion: {results['distortion_if_reference'][idx]:.4f}")
        print(f"   Mean correlation: {results['mean_correlation'][idx]:.3f}")

    # Visualization
    fig = plot_reference_comparison(results)
    plt.savefig('reference_comparison.png', dpi=300, bbox_inches='tight')
    print("\n✓ Figure saved: reference_comparison.png")

    plt.show()

    print("\n" + "="*70)
    print("HOW TO USE WITH YOUR DATA")
    print("="*70)
    print("""
# Load your data
ema_data = np.loadtxt('your_file.txt')
corr_matrix = np.corrcoef(ema_data[:, :250])  # First window

# Find the best reference
results = evaluate_reference_candidates(corr_matrix, sensor_names)

# Use the best one
best_ref = results['best_reference']
print(f"Use {sensor_names[best_ref]} as the reference")

# Visualize
fig = plot_reference_comparison(results)
plt.show()
""")