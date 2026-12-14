import matplotlib as mpl
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp

# =================================================================
# 0. ACTA BIOTHEORETICA (SPRINGER) PUBLICATION STYLING
# =================================================================
mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.titlesize": 9,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "pdf.fonttype": 42,  # Editable TrueType fonts for Springer typesetting
    "ps.fonttype": 42,
})

# =================================================================
# 1. HYPERPARAMETERS & SIMULATION SETUP
# =================================================================
np.random.seed(42)  # Ensures reproducible trajectories for publication

pop_size = 300
total_generations = 150
dev_steps = 40
dt = 0.1
K_max = 5.0
env_noise_std = 0.05

W_matrix = np.array([[1.2, -0.4], [0.3, 1.5]])

genotype_fidelity = np.random.uniform(0.1, 0.9, pop_size)
genotype_synchrony = np.random.uniform(0.1, 0.9, pop_size)

target_generations = [0, 20, 60, 149]
all_history_data = []

def grn_system(t, y_flat, W):
    y = y_flat.reshape(2, -1)
    grn_decay = 1.0
    dydt = np.tanh(W @ y) - grn_decay * y
    return dydt.flatten()


print("Running simulation engine...")
for gen in range(total_generations):
    Genotypes = np.vstack([genotype_fidelity, genotype_synchrony])
    sol = solve_ivp(
        grn_system, [0, 5.0], Genotypes.flatten(), args=(W_matrix,), method="RK45"
    )
    Phenotypes = sol.y[:, -1].reshape(2, -1)

    k_growth = np.clip(0.4 * Phenotypes[0, :], 0.01, 1.0)
    m_diff = np.clip(0.5 * Phenotypes[1, :], 0.01, 1.0)

    Size = np.ones(pop_size) * 0.1
    Shape = np.zeros(pop_size)
    for _ in range(dev_steps):
        Size += k_growth * Size * (1.0 - Size / K_max) * dt
        Shape += m_diff * (Size**0.5) * dt

    noise = np.random.normal(0, env_noise_std, size=pop_size)
    emergent_complexity = np.clip(Shape * 10.0 + noise, 0, 100)

    counts, bin_edges = np.histogram(
    emergent_complexity, bins=np.linspace(0, 100, 11)
    )
    bin_indices = np.clip(np.digitize(emergent_complexity, bin_edges) - 1, 0, 9)
    niche_pressure = counts[bin_indices] / pop_size

    base_fitness = np.exp(-((emergent_complexity - 70.0) ** 2) / (2 * (30.0**2)))
    final_fitness = np.maximum(base_fitness * (1.0 - 0.7 * niche_pressure), 1e-5)

    if gen in target_generations:
        gen_df = pd.DataFrame({
            "Generation": gen,
            "Fidelity": np.copy(genotype_fidelity),
            "Synchrony": np.copy(genotype_synchrony),
            "Complexity": np.copy(emergent_complexity),
        })
        all_history_data.append(gen_df)

    if gen == total_generations - 1:
        break

    selection_probs = final_fitness / np.sum(final_fitness)
    selected_indices = np.random.choice(
        pop_size, size=pop_size, p=selection_probs
    )
    genotype_fidelity = np.clip(
        genotype_fidelity[selected_indices]
        + np.random.normal(0, 0.03, pop_size),
        0.01,
        1.0,
    )
    genotype_synchrony = np.clip(
        genotype_synchrony[selected_indices]
        + np.random.normal(0, 0.03, pop_size),
        0.01,
        1.0,
    )

df_evolution = pd.concat(all_history_data, ignore_index=True)

# =================================================================
# 2. SETUP THE CONTINUOUS BACKGROUND LANDSCAPE MESH
# =================================================================
resolution = 40
x_grid = np.linspace(0.0, 1.0, resolution)
y_grid = np.linspace(0.0, 1.0, resolution)
X, Y = np.meshgrid(x_grid, y_grid)

sol_bg = solve_ivp(
    grn_system,
    [0, 5.0],
    np.vstack([X.flatten(), Y.flatten()]).flatten(),
    args=(W_matrix,),
    method="RK45",
)
Phenotypes_bg = sol_bg.y[:, -1].reshape(2, -1)

k_growth_bg = np.clip(0.4 * Phenotypes_bg[0, :], 0.01, 1.0)
m_diff_bg = np.clip(0.5 * Phenotypes_bg[1, :], 0.01, 1.0)

Size_bg = np.ones(resolution**2) * 0.1
Shape_bg = np.zeros(resolution**2)

for _ in range(dev_steps):
    Size_bg += k_growth_bg * Size_bg * (1.0 - Size_bg / K_max) * dt
    Shape_bg += m_diff_bg * (Size_bg**0.5) * dt

Z_complexity = Shape_bg.reshape(resolution, resolution) * 10.0

# Shared scale limits across surface and scatter points
v_min = min(df_evolution["Complexity"].min(), Z_complexity.min())
v_max = max(df_evolution["Complexity"].max(), Z_complexity.max())

# =================================================================
# 3. GENERATE UNIFIED 4-PANEL FIGURE (174 MM WIDTH)
# =================================================================
print("Compiling 4-panel publication figure...")
fig = plt.figure(figsize=(6.85, 5.8), dpi=300)
panel_labels = ["a", "b", "c", "d"]

for idx, target_gen in enumerate(target_generations):
    ax = fig.add_subplot(2, 2, idx + 1, projection="3d")

    # Continuous Alberch morphospace surface
    ax.plot_surface(
        X,
        Y,
        Z_complexity,
        cmap="viridis",
        vmin=v_min,
        vmax=v_max,
        edgecolor="none",
        alpha=0.45,
        antialiased=True,
        rasterized=True,
        zorder=1,
    )

    # Evolving population scatter points
    df_current = df_evolution[df_evolution["Generation"] == target_gen]
    ax.scatter(
        df_current["Fidelity"].values,
        df_current["Synchrony"].values,
        df_current["Complexity"].values,
        c=df_current["Complexity"].values,
        cmap="viridis",
        vmin=v_min,
        vmax=v_max,
        s=14,
        edgecolors="black",
        linewidths=0.35,
        alpha=1.0,
        zorder=10,
    )

    # Standardized limits and ticks across all panels
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_zlim(v_min, v_max)
    ax.set_xticks(np.arange(0.0, 1.1, 0.2))
    ax.set_yticks(np.arange(0.0, 1.1, 0.2))

    # Springer panel title format: lowercase bold letter
    ax.set_title(
        f"({panel_labels[idx]}) Generation {target_gen}",
        loc="left",
        fontweight="bold",
        pad=4,
    )

    # Clean axis labels
    ax.set_xlabel("Replication Fidelity", labelpad=4)
    ax.set_ylabel("Signaling Synchrony", labelpad=4)
    ax.set_zlabel("Phenotypic Complexity", labelpad=4)

    # Clean pane backgrounds for print legibility
    ax.xaxis.pane.fill = False
    ax.yaxis.pane.fill = False
    ax.zaxis.pane.fill = False
    ax.grid(True, linestyle=":", linewidth=0.5, alpha=0.6)

    # Consistent viewing angle
    ax.view_init(elev=32, azim=-135)

# Explicit margin adjustments to prevent 3D label clipping
fig.subplots_adjust(
    left=0.04, right=0.86, bottom=0.06, top=0.93, wspace=0.18, hspace=0.22
)

# Shared colorbar on the right
cbar_ax = fig.add_axes([0.89, 0.18, 0.02, 0.64])
sm = plt.cm.ScalarMappable(
    cmap="viridis", norm=plt.Normalize(vmin=v_min, vmax=v_max)
)
sm.set_array([])
cbar = fig.colorbar(sm, cax=cbar_ax)
cbar.set_label("Emergent Phenotypic Complexity Score", fontsize=8, labelpad=8)
cbar.ax.tick_params(labelsize=7)

output_file = "figure_4panel_morphospace.pdf"
plt.savefig(output_file, dpi=300)
plt.close(fig)

print(f"Success! Saved publication-ready figure to '{output_file}'.")




