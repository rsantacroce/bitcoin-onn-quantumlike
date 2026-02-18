"""
Generate 3D performance landscape chart for the factoring paper.
Visualizes iteration count as a function of composite size (N) and method.
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

from shor_onn import ShorONNConfig, ShorONNPeriodFinder, brute_force_factor
from factoring_onn import (
    FactoringONNConfig,
    PollardRhoFactoring,
    PollardRhoFactoringBaseline,
    FermatFactoring,
    TrialDivision,
)

# Test composites (subset for clarity in 3D)
COMPOSITES = [
    (15, 3, 5),
    (35, 5, 7),
    (77, 7, 11),
    (143, 11, 13),
    (323, 17, 19),
    (667, 23, 29),
    (1073, 29, 37),
    (2021, 43, 47),
    (4087, 61, 67),
    (10403, 101, 103),
]

METHODS = [
    "ONN Period-Find",
    "ONN Pollard ρ",
    "Std Pollard ρ",
    "Fermat",
    "Trial Division",
]

print("=" * 70)
print("Generating 3D Performance Landscape")
print("=" * 70)

# Collect data: rows = composites, cols = methods, values = iterations
n_composites = len(COMPOSITES)
n_methods = len(METHODS)
iter_matrix = np.zeros((n_composites, n_methods))

num_trials = 10

for i, (N, p, q) in enumerate(COMPOSITES):
    print(f"\n  N = {N} ({p} x {q})")

    # Method 0: ONN Period-Finding
    cfg_pf = ShorONNConfig(num_oscillators=64)
    total_evals = 0
    successes = 0
    for t in range(num_trials):
        a = np.random.randint(2, N)
        if np.gcd(a, N) > 1:
            total_evals += 1
            successes += 1
            continue
        pf = ShorONNPeriodFinder(N, a, cfg_pf)
        factors = pf.factor()
        total_evals += pf.modexp_evaluations
        if factors and len(factors) == 2:
            successes += 1
    avg_evals_pf = total_evals / max(num_trials, 1)
    # If period-finding fails, report max budget as penalty
    if successes == 0:
        avg_evals_pf = max(avg_evals_pf, 10000)
    iter_matrix[i, 0] = avg_evals_pf
    print(f"    Period-Finding: {avg_evals_pf:.0f} evals ({successes}/{num_trials} success)")

    # Method 1: ONN Pollard's rho
    cfg_rho = FactoringONNConfig()
    total_iters = 0
    for t in range(num_trials):
        solver = PollardRhoFactoring(N, cfg_rho)
        result = solver.solve()
        total_iters += solver.iterations
    iter_matrix[i, 1] = total_iters / num_trials
    print(f"    ONN Pollard:    {iter_matrix[i, 1]:.1f} iters")

    # Method 2: Standard Pollard's rho
    total_iters = 0
    for t in range(num_trials):
        solver = PollardRhoFactoringBaseline(N, cfg_rho)
        result = solver.solve()
        total_iters += solver.iterations
    iter_matrix[i, 2] = total_iters / num_trials
    print(f"    Std Pollard:    {iter_matrix[i, 2]:.1f} iters")

    # Method 3: Fermat
    solver = FermatFactoring(N)
    result = solver.solve()
    iter_matrix[i, 3] = max(solver.iterations, 1)
    print(f"    Fermat:         {iter_matrix[i, 3]:.0f} iters")

    # Method 4: Trial Division
    solver = TrialDivision(N)
    result = solver.solve()
    iter_matrix[i, 4] = max(solver.iterations, 1)
    print(f"    Trial Division: {iter_matrix[i, 4]:.0f} iters")


# ============================================================================
# 3D Surface Plot
# ============================================================================
print("\n  Generating 3D surface plot...")

fig = plt.figure(figsize=(14, 9))
ax = fig.add_subplot(111, projection='3d')

# Create mesh grid
X = np.arange(n_composites)   # composite index
Y = np.arange(n_methods)      # method index
X_mesh, Y_mesh = np.meshgrid(X, Y)

# Z values (log scale for better visualization)
Z = np.log10(iter_matrix.T + 1)  # transpose so methods are Y axis

# Color map
colors = ['#e74c3c', '#3498db', '#2ecc71', '#f39c12', '#9b59b6']

# Plot each method as a colored surface strip
for j in range(n_methods):
    xs = np.arange(n_composites)
    ys = np.full_like(xs, j, dtype=float)
    zs = Z[j, :]

    # Bar-like 3D plot
    dx = 0.6
    dy = 0.6
    dz = zs
    ax.bar3d(xs - dx/2, ys - dy/2, np.zeros_like(zs),
             dx, dy, dz,
             color=colors[j], alpha=0.8, edgecolor='black', linewidth=0.3,
             label=METHODS[j])

# Labels
N_labels = [str(N) for N, _, _ in COMPOSITES]
ax.set_xticks(range(n_composites))
ax.set_xticklabels(N_labels, rotation=30, fontsize=8, ha='right')
ax.set_xlabel('\nComposite N', fontsize=11, labelpad=10)

ax.set_yticks(range(n_methods))
ax.set_yticklabels(METHODS, fontsize=8)
ax.set_ylabel('\nMethod', fontsize=11, labelpad=10)

ax.set_zlabel('log₁₀(Iterations)', fontsize=11, labelpad=8)
ax.set_title('3D Performance Landscape:\nIteration Count by Composite Size and Method',
             fontsize=13, fontweight='bold', pad=20)

# Legend
from matplotlib.patches import Patch
legend_elements = [Patch(facecolor=c, edgecolor='black', label=m)
                   for c, m in zip(colors, METHODS)]
ax.legend(handles=legend_elements, loc='upper left', fontsize=8,
          framealpha=0.9, bbox_to_anchor=(0.0, 0.95))

# View angle
ax.view_init(elev=25, azim=-50)

plt.tight_layout()
plt.savefig("factoring_3d_landscape.png", dpi=200, bbox_inches="tight")
print("  Saved: factoring_3d_landscape.png")


# ============================================================================
# 3D Wireframe/Surface (alternative: smoother view)
# ============================================================================
print("  Generating 3D wireframe surface plot...")

fig2 = plt.figure(figsize=(14, 9))
ax2 = fig2.add_subplot(111, projection='3d')

# Interpolated surface using the iteration matrix
from matplotlib import cm

# Create proper mesh for surface
X_surf = np.arange(n_composites)
Y_surf = np.arange(n_methods)
X_mesh2, Y_mesh2 = np.meshgrid(X_surf, Y_surf)
Z_surf = np.log10(iter_matrix.T + 1)

# Surface plot
surf = ax2.plot_surface(X_mesh2, Y_mesh2, Z_surf,
                        cmap=cm.viridis, alpha=0.7,
                        edgecolor='black', linewidth=0.3)

# Also scatter points for exact values
for j in range(n_methods):
    ax2.scatter(X_surf, np.full(n_composites, j), Z_surf[j],
                color=colors[j], s=50, edgecolors='black', zorder=5,
                label=METHODS[j])

ax2.set_xticks(range(n_composites))
ax2.set_xticklabels(N_labels, rotation=30, fontsize=8, ha='right')
ax2.set_xlabel('\nComposite N', fontsize=11, labelpad=10)

ax2.set_yticks(range(n_methods))
ax2.set_yticklabels(METHODS, fontsize=8)
ax2.set_ylabel('\nMethod', fontsize=11, labelpad=10)

ax2.set_zlabel('log₁₀(Iterations)', fontsize=11, labelpad=8)
ax2.set_title('Performance Surface:\nFactoring Method Efficiency Landscape',
              fontsize=13, fontweight='bold', pad=20)

fig2.colorbar(surf, shrink=0.5, aspect=10, label='log₁₀(Iterations)')
ax2.legend(loc='upper left', fontsize=8, framealpha=0.9)
ax2.view_init(elev=30, azim=-45)

plt.tight_layout()
plt.savefig("factoring_3d_surface.png", dpi=200, bbox_inches="tight")
print("  Saved: factoring_3d_surface.png")

print("\n" + "=" * 70)
print("3D charts generated successfully!")
print("=" * 70)
