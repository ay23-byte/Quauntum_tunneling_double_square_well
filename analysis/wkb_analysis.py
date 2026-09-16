import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd


# ============================================================
# PROJECT PATH
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(
    0,
    str(ROOT)
)


# ============================================================
# IMPORT PROJECT MODULES
# ============================================================

from src.grid import create_grid
from src.potential import double_well_potential
from src.operators import second_derivative_matrix
from src.hamiltonian import construct_hamiltonian
from src.solver import solve_schrodinger
from src.wkb import wkb_transmission


# ============================================================
# PARAMETERS
# ============================================================

L = 1.0

N = 500

hbar = 1.0

mass = 1.0

barrier_width = 0.10

V0_values = np.array([
    20,
    50,
    100,
    150,
    200
])


# ============================================================
# CREATE OUTPUT DIRECTORIES
# ============================================================

results_dir = ROOT / "results"

figures_dir = (
    results_dir / "figures"
)

results_dir.mkdir(
    exist_ok=True
)

figures_dir.mkdir(
    exist_ok=True
)


# ============================================================
# CREATE GRID
# ============================================================

x, x_interior, dx = create_grid(
    L=L,
    N=N
)


# ============================================================
# CREATE DERIVATIVE MATRIX
# ============================================================

D2 = second_derivative_matrix(
    len(x_interior),
    dx
)


# ============================================================
# STORAGE
# ============================================================

E1_values = []

E2_values = []

delta_E_values = []

transfer_time_values = []

wkb_values = []


# ============================================================
# BARRIER SWEEP
# ============================================================

for V0 in V0_values:

    # --------------------------------------------------------
    # Barrier geometry
    # --------------------------------------------------------

    barrier_left = (
        0.5
        - barrier_width / 2
    )

    barrier_right = (
        0.5
        + barrier_width / 2
    )

    # --------------------------------------------------------
    # Potential
    # --------------------------------------------------------

    V = double_well_potential(
        x,
        V0=V0,
        barrier_left=barrier_left,
        barrier_right=barrier_right
    )

    V_interior = V[1:-1]

    # --------------------------------------------------------
    # Hamiltonian
    # --------------------------------------------------------

    H = construct_hamiltonian(
        D2,
        V_interior,
        hbar=hbar,
        mass=mass
    )

    # --------------------------------------------------------
    # Solve Schrödinger equation
    # --------------------------------------------------------

    E, psi = solve_schrodinger(
        H,
        x_interior
    )

    E1 = E[0]

    E2 = E[1]

    delta_E = E2 - E1

    # --------------------------------------------------------
    # Tunneling transfer time
    # --------------------------------------------------------

    transfer_time = (
        np.pi * hbar / delta_E
    )

    # --------------------------------------------------------
    # WKB estimate
    # --------------------------------------------------------

    T_wkb = wkb_transmission(
        V0=V0,
        E=E1,
        barrier_width=barrier_width,
        mass=mass,
        hbar=hbar
    )

    # --------------------------------------------------------
    # Store
    # --------------------------------------------------------

    E1_values.append(E1)

    E2_values.append(E2)

    delta_E_values.append(delta_E)

    transfer_time_values.append(
        transfer_time
    )

    wkb_values.append(
        T_wkb
    )

    print(
        f"V0={V0:<4} "
        f"E1={E1:.6f} "
        f"E2={E2:.6f} "
        f"ΔE={delta_E:.6f} "
        f"transfer={transfer_time:.6f} "
        f"WKB={T_wkb:.6e}"
    )


# ============================================================
# CREATE DATAFRAME
# ============================================================

df = pd.DataFrame({

    "V0": V0_values,

    "E1": E1_values,

    "E2": E2_values,

    "delta_E": delta_E_values,

    "transfer_time": transfer_time_values,

    "wkb_transmission": wkb_values

})


# ============================================================
# SAVE CSV
# ============================================================

csv_path = (
    results_dir
    / "wkb_results.csv"
)

df.to_csv(
    csv_path,
    index=False
)


# ============================================================
# FIGURE 1
# ENERGY SPLITTING
# ============================================================

plt.figure(
    figsize=(8, 5)
)

plt.semilogy(
    V0_values,
    delta_E_values,
    marker="o"
)

plt.xlabel(
    "Barrier height V₀"
)

plt.ylabel(
    "Energy splitting ΔE"
)

plt.title(
    "Energy Splitting vs Barrier Height"
)

plt.grid(
    True,
    which="both",
    alpha=0.3
)

plt.tight_layout()

plt.savefig(
    figures_dir
    / "energy_splitting_vs_barrier_wkb.png",
    dpi=200
)

plt.close()


# ============================================================
# FIGURE 2
# TRANSFER TIME
# ============================================================

plt.figure(
    figsize=(8, 5)
)

plt.semilogy(
    V0_values,
    transfer_time_values,
    marker="o"
)

plt.xlabel(
    "Barrier height V₀"
)

plt.ylabel(
    "Transfer time"
)

plt.title(
    "Tunneling Transfer Time vs Barrier Height"
)

plt.grid(
    True,
    which="both",
    alpha=0.3
)

plt.tight_layout()

plt.savefig(
    figures_dir
    / "transfer_time_vs_barrier_wkb.png",
    dpi=200
)

plt.close()


# ============================================================
# FIGURE 3
# WKB TRANSMISSION
# ============================================================

plt.figure(
    figsize=(8, 5)
)

plt.semilogy(
    V0_values,
    wkb_values,
    marker="o"
)

plt.xlabel(
    "Barrier height V₀"
)

plt.ylabel(
    "WKB tunneling estimate"
)

plt.title(
    "WKB Tunneling Estimate vs Barrier Height"
)

plt.grid(
    True,
    which="both",
    alpha=0.3
)

plt.tight_layout()

plt.savefig(
    figures_dir
    / "wkb_transmission_vs_barrier.png",
    dpi=200
)

plt.close()


# ============================================================
# FIGURE 4
# ENERGY LEVELS
# ============================================================

plt.figure(
    figsize=(8, 5)
)

plt.plot(
    V0_values,
    E1_values,
    marker="o",
    label="E₁"
)

plt.plot(
    V0_values,
    E2_values,
    marker="o",
    label="E₂"
)

plt.xlabel(
    "Barrier height V₀"
)

plt.ylabel(
    "Energy"
)

plt.title(
    "Lowest Two Energy Levels vs Barrier Height"
)

plt.grid(
    True,
    alpha=0.3
)

plt.legend()

plt.tight_layout()

plt.savefig(
    figures_dir
    / "energy_levels_vs_barrier.png",
    dpi=200
)

plt.close()


# ============================================================
# FINAL MESSAGE
# ============================================================

print()

print(
    f"Results saved to: {csv_path}"
)

print(
    "Figures saved to:",
    figures_dir
)