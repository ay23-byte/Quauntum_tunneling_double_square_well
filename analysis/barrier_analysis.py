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
# BARRIER HEIGHT ANALYSIS
# ============================================================

print("=" * 70)
print("QUANTUM TUNNELING - BARRIER HEIGHT ANALYSIS")
print("=" * 70)

print()

print(
    f"{'V0':>8}"
    f"{'E1':>15}"
    f"{'E2':>15}"
    f"{'Delta E':>15}"
    f"{'Transfer Time':>18}"
)

print("-" * 70)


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

    # Only interior points are used by the Hamiltonian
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
    # First two energy levels
    # --------------------------------------------------------

    E1 = E[0]
    E2 = E[1]


    # --------------------------------------------------------
    # Energy splitting
    # --------------------------------------------------------

    delta_E = E2 - E1


    # --------------------------------------------------------
    # Tunneling transfer time
    #
    # t_transfer = pi / Delta E
    #
    # because hbar = 1
    # --------------------------------------------------------

    transfer_time = np.pi / delta_E


    # --------------------------------------------------------
    # Store results
    # --------------------------------------------------------

    results.append(
        [
            V0,
            E1,
            E2,
            delta_E,
            transfer_time
        ]
    )


    # --------------------------------------------------------
    # Print results
    # --------------------------------------------------------

    print(
        f"{V0:8.0f}"
        f"{E1:15.6f}"
        f"{E2:15.6f}"
        f"{delta_E:15.6f}"
        f"{transfer_time:18.6f}"
    )


print("-" * 70)


# ============================================================
# CONVERT RESULTS TO NUMPY ARRAY
# ============================================================

results_array = np.array(results)


V0_values = results_array[:, 0]
E1_values = results_array[:, 1]
E2_values = results_array[:, 2]
delta_E_values = results_array[:, 3]
transfer_times = results_array[:, 4]


# ============================================================
# SAVE RESULTS TO CSV
# ============================================================

csv_file = RESULTS_DIR / "barrier_results.csv"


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
            "transfer_time"
        ]
    )

    # Data
    for row in results:
        writer.writerow(row)


print()
print(f"CSV results saved to:")
print(csv_file)


# ============================================================
# PLOT 1: ENERGY SPLITTING
# ============================================================

plt.figure(figsize=(8, 5))

plt.plot(
    V0_values,
    delta_E_values,
    "o-"
)

plt.xlabel("Barrier height V₀")
plt.ylabel("Energy splitting ΔE")

plt.title(
    "Energy Splitting vs Barrier Height"
)

plt.grid()

energy_plot = FIGURES_DIR / "energy_splitting_vs_barrier.png"

plt.savefig(
    energy_plot,
    dpi=300,
    bbox_inches="tight"
)

print()
print("Energy splitting figure saved to:")
print(energy_plot)

plt.show()


# ============================================================
# PLOT 2: TRANSFER TIME
# ============================================================

plt.figure(figsize=(8, 5))

plt.plot(
    V0_values,
    transfer_times,
    "o-"
)

plt.xlabel("Barrier height V₀")
plt.ylabel("Transfer time")

plt.title(
    "Tunneling Transfer Time vs Barrier Height"
)

plt.grid()

transfer_plot = FIGURES_DIR / "transfer_time_vs_barrier.png"

plt.savefig(
    transfer_plot,
    dpi=300,
    bbox_inches="tight"
)

print()
print("Transfer time figure saved to:")
print(transfer_plot)

plt.show()


# ============================================================
# FINAL MESSAGE
# ============================================================

print()
print("=" * 70)
print("ANALYSIS COMPLETE")
print("=" * 70)

print()
print("Generated files:")

print(
    f"1. {csv_file}"
)

print(
    f"2. {energy_plot}"
)

print(
    f"3. {transfer_plot}"
)

print()
print("All barrier-height results have been saved successfully.")