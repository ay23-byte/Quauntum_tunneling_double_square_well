import sys
from pathlib import Path
import csv

import numpy as np
import matplotlib.pyplot as plt


# ============================================================
# PROJECT PATH
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(PROJECT_ROOT))


# ============================================================
# IMPORT PHYSICS MODULES
# ============================================================

from src.grid import create_grid
from src.potential import double_well_potential
from src.operators import second_derivative_matrix
from src.hamiltonian import construct_hamiltonian
from src.solver import solve_schrodinger
from src.wkb import wkb_transmission


# ============================================================
# CREATE OUTPUT DIRECTORIES
# ============================================================

RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"

RESULTS_DIR.mkdir(exist_ok=True)
FIGURES_DIR.mkdir(exist_ok=True)


# ============================================================
# SIMULATION PARAMETERS
# ============================================================

L = 1.0
N = 500

barrier_left = 0.45
barrier_right = 0.55

barrier_width = barrier_right - barrier_left

barrier_heights = [20, 50, 100, 150, 200]


# ============================================================
# CREATE GRID
# ============================================================

x, x_interior, dx = create_grid(
    L=L,
    N=N
)

M = len(x_interior)


# ============================================================
# SECOND DERIVATIVE MATRIX
# ============================================================

D2 = second_derivative_matrix(
    M=M,
    dx=dx
)


# ============================================================
# STORAGE FOR RESULTS
# ============================================================

results = []


# ============================================================
# WKB COMPARISON
# ============================================================

print("=" * 80)
print("QUANTUM TUNNELING - NUMERICAL vs WKB COMPARISON")
print("=" * 80)

print()

print(
    f"{'V0':>8}"
    f"{'E1':>15}"
    f"{'Delta E':>15}"
    f"{'WKB T':>20}"
)

print("-" * 80)


for V0 in barrier_heights:

    # --------------------------------------------------------
    # Create double-well potential
    # --------------------------------------------------------

    V = double_well_potential(
        x,
        V0=V0,
        barrier_left=barrier_left,
        barrier_right=barrier_right
    )

    V_interior = V[1:-1]


    # --------------------------------------------------------
    # Construct Hamiltonian
    # --------------------------------------------------------

    H = construct_hamiltonian(
        D2,
        V_interior
    )


    # --------------------------------------------------------
    # Solve Schrödinger equation
    # --------------------------------------------------------

    E, psi = solve_schrodinger(H)


    # --------------------------------------------------------
    # Ground-state energy
    # --------------------------------------------------------

    E1 = E[0]


    # --------------------------------------------------------
    # Energy splitting
    # --------------------------------------------------------

    E2 = E[1]

    delta_E = E2 - E1


    # --------------------------------------------------------
    # WKB transmission probability
    # --------------------------------------------------------

    T_wkb = wkb_transmission(
        V0=V0,
        E=E1,
        barrier_width=barrier_width,
        mass=1.0,
        hbar=1.0
    )


    # --------------------------------------------------------
    # Store results
    # --------------------------------------------------------

    results.append(
        [
            V0,
            E1,
            E2,
            delta_E,
            T_wkb
        ]
    )


    # --------------------------------------------------------
    # Print results
    # --------------------------------------------------------

    print(
        f"{V0:8.0f}"
        f"{E1:15.6f}"
        f"{delta_E:15.6f}"
        f"{T_wkb:20.8e}"
    )


print("-" * 80)


# ============================================================
# CONVERT RESULTS TO NUMPY ARRAY
# ============================================================

results_array = np.array(results)

V0_values = results_array[:, 0]
E1_values = results_array[:, 1]
E2_values = results_array[:, 2]
delta_E_values = results_array[:, 3]
wkb_values = results_array[:, 4]


# ============================================================
# SAVE RESULTS TO CSV
# ============================================================

csv_file = RESULTS_DIR / "wkb_results.csv"


with open(
    csv_file,
    "w",
    newline=""
) as file:

    writer = csv.writer(file)

    # Header
    writer.writerow(
        [
            "V0",
            "E1",
            "E2",
            "delta_E",
            "WKB_transmission"
        ]
    )

    # Data
    for row in results:
        writer.writerow(row)


print()
print("CSV results saved to:")
print(csv_file)


# ============================================================
# PLOT: WKB TRANSMISSION
# ============================================================

plt.figure(figsize=(8, 5))

plt.semilogy(
    V0_values,
    wkb_values,
    "o-"
)

plt.xlabel("Barrier height V₀")
plt.ylabel("WKB transmission probability")

plt.title(
    "WKB Tunneling Probability vs Barrier Height"
)

plt.grid()

wkb_plot = FIGURES_DIR / "wkb_transmission_vs_barrier.png"

plt.savefig(
    wkb_plot,
    dpi=300,
    bbox_inches="tight"
)

print()
print("WKB figure saved to:")
print(wkb_plot)

plt.show()


# ============================================================
# PLOT: ENERGY SPLITTING vs WKB TRANSMISSION
# ============================================================

plt.figure(figsize=(8, 5))

plt.semilogy(
    V0_values,
    delta_E_values,
    "o-",
    label="Numerical ΔE"
)

plt.semilogy(
    V0_values,
    wkb_values,
    "s--",
    label="WKB transmission"
)

plt.xlabel("Barrier height V₀")
plt.ylabel("Value (log scale)")

plt.title(
    "Numerical Energy Splitting vs WKB Transmission"
)

plt.legend()

plt.grid()

comparison_plot = FIGURES_DIR / "numerical_vs_wkb.png"

plt.savefig(
    comparison_plot,
    dpi=300,
    bbox_inches="tight"
)

print()
print("Comparison figure saved to:")
print(comparison_plot)

plt.show()


# ============================================================
# FINAL MESSAGE
# ============================================================

print()
print("=" * 80)
print("WKB ANALYSIS COMPLETE")
print("=" * 80)

print()
print("Generated files:")

print(
    f"1. {csv_file}"
)

print(
    f"2. {wkb_plot}"
)

print(
    f"3. {comparison_plot}"
)

print()
print("All WKB comparison results have been saved successfully.")