# Mapping Alberch's Morphospaces: Simulation & Visualization Code

Simulation and plotting scripts accompanying the manuscript *"Mapping Alberch's Morphospaces: Ontogenetic Complexity-Velocity Landscapes in the Evolutionary Emergence of Multicellularity"* (submitted to *Acta Biotheoretica*), implementing coupled Gene Regulatory Network (GRN) and Pere Alberch ontogenetic ordinary differential equations (ODEs) to model structural transitions and evolutionary dynamics in early multicellularity.

## Repository Contents

* **`4panelmorphGitRep.py`** — Integrates the coupled GRN–Alberch ODE system and generates the 4-panel 3D morphospace and complexity figure across generations 0, 20, 60, and 149 (**Figure 1**).
* **`EvoDevoGRNGitRep.py`** — Runs the evolutionary trajectory simulation and generates the 4-panel evolutionary dynamics figure (**Figure 2**).
* **`IntOntoVelocGitRep.py`** — Evaluates growth velocity landscapes across parameter space, computes checkpoint summary statistics and Spearman rank correlations, and generates the velocity landscape grid (**Figure 3**).
* **`environment.yml`** — Conda/Miniforge environment specification listing all required scientific Python dependencies.
* **`LICENSE`** — MIT License governing code reuse and distribution.

## Installation & Setup (Miniforge / Conda)

These scripts were developed and tested in Python using a Miniforge environment. All core packages (`numpy`, `scipy`, `pandas`, `matplotlib`, `seaborn`) are standard scientific Python libraries.

1. **Clone this repository:**
   ```bash
   git clone https://github.com/dewood8658-netizen/morphospace-evolution.git
   cd morphospace-evolution
   ```
2. **Create and activate the Conda environment:**
   ```bash
   conda env create -f environment.yml
   conda activate grn-alberch-env
   ```

## Usage

Run each script from the repository root directory to reproduce the manuscript figures:

* **Generate Figure 1** (4-panel 3D morphospace and complexity across generations 0, 20, 60, and 149):
  ```bash
  python 4panelmorphGitRep.py
  ```

* **Generate Figure 2** (4-panel evolutionary dynamics trajectory):
  ```bash
  python EvoDevoGRNGitRep.py
  ```

* **Generate Figure 3** (Growth velocity landscape grid and Spearman rank correlations):
  ```bash
  python IntOntoVelocGitRep.py
  ```
