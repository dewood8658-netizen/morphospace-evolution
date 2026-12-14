import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
import seaborn as sns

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
    "pdf.fonttype": 42,  # Ensures editable TrueType fonts in PDF
    "ps.fonttype": 42,
})

# =================================================================
# 1. HYPERPARAMETERS & GLOBAL SETUP
# =================================================================
np.random.seed(42)  # Guarantees reproducible results for peer review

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


# =================================================================
# 2. EVOLUTIONARY LOOP
# =================================================================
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

    # Niche Overcrowding
    counts, bin_edges = np.histogram(
        emergent_complexity, bins=np.linspace(0, 100, 11)
    )
    bin_indices = np.clip(np.digitize(emergent_complexity, bin_edges) - 1, 0, 9)
    niche_pressure = counts[bin_indices] / pop_size

    base_fitness = np.exp(-((emergent_complexity - 70.0) ** 2) / (2 * (30.0**2)))
    final_fitness = np.maximum(base_fitness * (1.0 - 0.7 * niche_pressure), 1e-5)

    # Cache generation slice (using .copy() to prevent in-place mutation overwrite)
    if gen in target_generations:
        gen_df = pd.DataFrame({
            "Generation": gen,
            "Fidelity": genotype_fidelity.copy(),
            "Synchrony": genotype_synchrony.copy(),
            "Complexity": emergent_complexity.copy(),
        })
        all_history_data.append(gen_df)

    if gen == total_generations - 1:
        break

    # Breed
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
# 3. PUBLICATION-READY 2x2 FIGURE (174 MM WIDTH)
# =================================================================
fig, axes = plt.subplots(2, 2, figsize=(6.85, 6.2), sharex=True, sharey=True)
axes = axes.flatten()
panel_labels = ["a", "b", "c", "d"]

v_min = df_evolution["Complexity"].min()
v_max = df_evolution["Complexity"].max()

for idx, gen in enumerate(target_generations):
    ax = axes[idx]
    data_slice = df_evolution[df_evolution["Generation"] == gen]

    # 1. Kernel Density Contours (10% baseline threshold)
    if gen > 0:
        sns.kdeplot(
            data=data_slice,
            x="Fidelity",
            y="Synchrony",
            ax=ax,
            levels=5,
            thresh=0.1,
            color="#d62728",  # Clean publication crimson/red
            alpha=0.45,
            linewidths=1.0,
            zorder=2,
        )

    # 2. Population Scatter Points
    sns.scatterplot(
        data=data_slice,
        x="Fidelity",
        y="Synchrony",
        hue="Complexity",
        palette="viridis",
        hue_norm=(v_min, v_max),
        s=18,  # Scaled cleanly for 174 mm print width
        edgecolor="black",
        linewidth=0.25,
        alpha=0.9,
        ax=ax,
        legend=False,
        zorder=3,
    )

    # Springer Panel Header: bold lowercase letter on left
    ax.set_title(
        f"({panel_labels[idx]}) Generation {gen}",
        loc="left",
        fontweight="bold",
        pad=5,
    )

    ax.grid(True, linestyle=":", linewidth=0.5, alpha=0.5)
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.05, 1.05)
    ax.set_xticks(np.arange(0.0, 1.1, 0.2))
    ax.set_yticks(np.arange(0.0, 1.1, 0.2))

    # Clean top/right spines for journal aesthetic
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    if idx >= 2:
        ax.set_xlabel("Replication Fidelity", labelpad=5)
    if idx % 2 == 0:
        ax.set_ylabel("Signaling Synchrony", labelpad=5)

# Shared Horizontal Colorbar
norm = plt.Normalize(v_min, v_max)
sm = plt.cm.ScalarMappable(cmap="viridis", norm=norm)
sm.set_array([])
cbar_ax = fig.add_axes([0.20, 0.06, 0.60, 0.022])
cbar = fig.colorbar(sm, cax=cbar_ax, orientation="horizontal")
cbar.set_label("Emergent Phenotypic Complexity Score", fontsize=8, labelpad=4)
cbar.ax.tick_params(labelsize=7)

fig.subplots_adjust(
    left=0.09, right=0.97, top=0.94, bottom=0.16, wspace=0.12, hspace=0.18
)

# Save directly as vector PDF matching your LaTeX filename
output_filename = "figure_4panel_evolution2.pdf"
plt.savefig(output_filename, dpi=300)
plt.close(fig)

print(f"Saved publication-ready figure: {output_filename}")




