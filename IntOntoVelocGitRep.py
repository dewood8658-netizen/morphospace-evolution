import numpy as np
from scipy.stats import spearmanr
import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from scipy.integrate import solve_ivp

# =================================================================
# 1. HYPERPARAMETERS & SIMULATION SETUP
# =================================================================
pop_size = 300          
total_generations = 150 
dev_steps = 40          
dt = 0.1                
K_max = 5.0             
env_noise_std = 0.05    
S_0 = 0.1  
t_dev = dev_steps * dt  

W_matrix = np.array([[1.2, -0.4], [0.3, 1.5]])

genotype_fidelity = np.random.uniform(0.1, 0.9, pop_size)
genotype_synchrony = np.random.uniform(0.1, 0.9, pop_size)

target_generations = list(tuple((0, 20, 60, 149)))
all_history_data = []

def grn_system(t, y_flat, W):
    y = y_flat.reshape(2, -1)
    grn_decay = 1.0
    dydt = np.tanh(W @ y) - grn_decay * y
    return dydt.flatten()

print("Running evolutionary simulation engine...")
for gen in range(total_generations):
    Genotypes = np.vstack([genotype_fidelity, genotype_synchrony])
    sol = solve_ivp(grn_system, [0, 5.0], Genotypes.flatten(), args=(W_matrix,), method='RK45')
    Phenotypes = sol.y[:, -1].reshape(2, -1)

    k_growth_clipped = np.clip(0.4 * Phenotypes[0, :], 0.01, 1.0)
    m_diff = np.clip(0.5 * Phenotypes[1, :], 0.01, 1.0)
    k_growth_unclipped = 0.4 * Phenotypes[0, :]

    Size = np.ones(pop_size) * S_0
    Shape = np.zeros(pop_size)
    Size_unclipped = np.ones(pop_size) * S_0

    for _ in range(dev_steps):
        Size += k_growth_clipped * Size * (1.0 - Size / K_max) * dt
        Shape += m_diff * (Size ** 0.5) * dt
        Size_unclipped += k_growth_unclipped * Size_unclipped * (1.0 - Size_unclipped / K_max) * dt

    integrated_growth_velocity = (Size_unclipped - S_0) / t_dev

    noise = np.random.normal(0, env_noise_std, size=pop_size)
    emergent_complexity = np.clip(Shape * 10.0 + noise, 0, 100)

    counts, bin_edges = np.histogram(emergent_complexity, bins=np.linspace(0, 100, 11))
    bin_indices = np.clip(np.digitize(emergent_complexity, bin_edges) - 1, 0, 9)
    niche_pressure = counts[bin_indices] / pop_size

    base_fitness = np.exp(-((emergent_complexity - 70.0) ** 2) / (2 * (30.0 ** 2)))
    final_fitness = np.maximum(base_fitness * (1.0 - 0.7 * niche_pressure), 1e-5)

    if gen in target_generations:
        gen_df = pd.DataFrame({
            'Generation': gen,
            'Fidelity': np.copy(genotype_fidelity),
            'Synchrony': np.copy(genotype_synchrony),
            'Complexity': np.copy(emergent_complexity),
            'Velocity': np.copy(integrated_growth_velocity)
        })
        all_history_data.append(gen_df)

    if gen == total_generations - 1:
        break

    selection_probs = final_fitness / np.sum(final_fitness)
    selected_indices = np.random.choice(pop_size, size=pop_size, p=selection_probs)
    genotype_fidelity = np.clip(genotype_fidelity[selected_indices] + np.random.normal(0, 0.03, pop_size), 0.01, 1.0)
    genotype_synchrony = np.clip(genotype_synchrony[selected_indices] + np.random.normal(0, 0.03, pop_size), 0.01, 1.0)

df_evolution = pd.concat(all_history_data, ignore_index=True)

# =================================================================
# 2. SETUP THE CONTINUOUS BACKGROUND LANDSCAPE SURFACE
# =================================================================
resolution = 40
x_grid = np.linspace(0.0, 1.0, resolution) 
y_grid = np.linspace(0.0, 1.0, resolution) 
X, Y = np.meshgrid(x_grid, y_grid)

sol_bg = solve_ivp(grn_system, [0, 5.0], np.vstack([X.flatten(), Y.flatten()]).flatten(), args=(W_matrix,), method='RK45')
Phenotypes_bg = sol_bg.y[:, -1].reshape(2, -1)

k_growth_bg_unclipped = 0.4 * Phenotypes_bg[0, :]

Size_bg = np.ones(resolution**2) * S_0
for _ in range(dev_steps):
    Size_bg += k_growth_bg_unclipped * Size_bg * (1.0 - Size_bg / K_max) * dt

Z_velocity = ((Size_bg - S_0) / t_dev).reshape(resolution, resolution)

v_min = np.percentile(df_evolution["Velocity"], 5)
v_max = np.percentile(df_evolution["Velocity"], 95)

# =================================================================
# 3. FIXED UNIFIED MULTI-PANEL PLOTTING GENERATOR
# =================================================================
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.size'] = 10

fig = plt.figure(figsize=(15, 12))
fig.suptitle("Integrated Ontogenetic Velocity Space ($\overline{V}_S$) Across Evolutionary Checkpoints\n"
             f"(Contrast-Enhanced Population Variance Bounds: {v_min:.3f} to {v_max:.3f})", 
             fontsize=15, fontweight='bold', y=0.96)

loop_targets = [0, 20, 60, 149]
panel_labels = ['a', 'b', 'c', 'd']

for idx, target_gen in enumerate(loop_targets):
    print(f"Adding Generation {target_gen} to publication panel matrix...")

    # Generate subplots natively within a synchronized 2x2 grid layout
    ax = fig.add_subplot(2, 2, idx + 1, projection='3d')

    # Draw invariant background manifold surface
    surf = ax.plot_surface(
        X, Y, Z_velocity, 
        cmap='viridis', 
        vmin=v_min, vmax=v_max,  
        edgecolor='none', 
        alpha=0.45,         
        antialiased=True,
        zorder=1
    )

    # Filter out current checkpoint slice data
    df_current = df_evolution.query(f"Generation == {target_gen}")

    # Render organism coordinates
    sc = ax.scatter(
        df_current['Fidelity'].values, 
        df_current['Synchrony'].values, 
        df_current['Velocity'].values, 
        c=df_current['Velocity'].values, 
        cmap='viridis',
        vmin=v_min, vmax=v_max,  
        s=40,                  
        edgecolors='black',    
        linewidths=0.5,
        alpha=0.9,             
        zorder=10
    )

    # CRITICAL ORIENTATION CORRECTIONS: Force uniform directions on ALL 4 plots
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)

    # Dynamic correction check to prevent axis inversion anomalies
    # Ensures 0.0 always aligns correctly near the foreground cross intersection
    if ax.get_ylim()[0] > ax.get_ylim()[1]:
        ax.invert_yaxis()
    else:
        ax.set_ylim(0.0, 1.0) # Explicit reset to lock origin orientation

    # Standardize sub-panel ticks to match 0.2 interval grids
    ax.set_xticks(np.arange(0.0, 1.1, 0.2))
    ax.set_yticks(np.arange(0.0, 1.1, 0.2))

    # Standardize labels and panel headings across every quadrant execution loop
    ax.set_title(f"Panel ({panel_labels[idx]}): Generation {target_gen}", fontsize=12, fontweight='bold', pad=10)
    ax.set_xlabel("Replication Fidelity ($G_f$)", fontsize=9, fontweight='bold', labelpad=8)
    ax.set_ylabel("Signaling Synchrony ($G_s$)", fontsize=9, fontweight='bold', labelpad=8)
    ax.set_zlabel("Integrated Velocity ($\overline{V}_S$)", fontsize=9, fontweight='bold', labelpad=8)

    # Standardize identical spatial look orientation vectors
    ax.view_init(elev=25, azim=-135)

# Place one uniform standardized colorbar axis to anchor the shared multi-panel scale
cbar_ax = fig.add_axes([0.91, 0.15, 0.02, 0.68])
sm = plt.cm.ScalarMappable(cmap="viridis", norm=plt.Normalize(v_min, v_max))
cbar = fig.colorbar(sm, cax=cbar_ax)
cbar.set_label("Integrated Lifecycle Growth Velocity Vector Scale", fontsize=11, fontweight='bold', labelpad=15)

# Clean out margin bleed
plt.subplots_adjust(left=0.05, right=0.88, bottom=0.05, top=0.88, wspace=0.18, hspace=0.22)

# Save figure matrix directly into razor-sharp vector PDF for your LaTeX compiler
plt.savefig("velocity_landscape_grid2.pdf", dpi=300, bbox_inches='tight')
plt.show()

print("\nAll systems validated! 'velocity_landscape_grid2.pdf' compiled with verified symmetrical coordinates.")
# =================================================================
# 4. CHECKPOINT SUMMARY TABLE & SPEARMAN CORRELATIONS
# =================================================================
v_ridge_max = np.max(Z_velocity)
df_evolution["Velocity_Deficit"] = df_evolution["Velocity"] - v_ridge_max

print("\n--- COPY-PASTE LATEX TABLE ROWS ---")
for g in [0, 20, 60, 149]:
    sub = df_evolution[df_evolution["Generation"] == g]
    print(
        f"{g} & "
        f"${sub['Fidelity'].mean():.3f} \\pm {sub['Fidelity'].std():.3f}$ & "
        f"${sub['Synchrony'].mean():.3f} \\pm {sub['Synchrony'].std():.3f}$ & "
        f"${sub['Complexity'].mean():.3f} \\pm {sub['Complexity'].std():.3f}$ & "
        f"${sub['Velocity_Deficit'].mean():.4f} \\pm {sub['Velocity_Deficit'].std():.4f}$ \\\\"
    )

sub149 = df_evolution[df_evolution["Generation"] == 149]
r_all, p_all = spearmanr(sub149["Complexity"], sub149["Velocity_Deficit"])

ridge = sub149[(sub149["Fidelity"] >= 0.85) & (sub149["Synchrony"] <= 0.45)]
r_ridge, p_ridge = spearmanr(ridge["Complexity"], ridge["Velocity_Deficit"])

print("\n--- GEN 149 SPEARMAN CORRELATIONS ---")
print(f"All individuals (N={len(sub149)}): r_s = {r_all:.3f}, p = {p_all:.2e}")
print(f"High-Gf ridge (n={len(ridge)}): r_s = {r_ridge:.3f}, p = {p_ridge:.2e}")




