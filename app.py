import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import streamlit as st

# Allow imports from src/
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.grid import create_grid
from src.potential import double_well_potential
from src.operators import second_derivative_matrix
from src.hamiltonian import construct_hamiltonian
from src.solver import solve_schrodinger
from src.localization import create_localized_state
from src.time_evolution import time_evolve, well_probabilities
from src.wkb import wkb_transmission


# --------------------------------------------------
# Page configuration
# --------------------------------------------------

st.set_page_config(
    page_title="Quantum Tunneling Simulator",
    page_icon="⚛️",
    layout="wide"
)

st.title("⚛️ Quantum Tunneling & Double-Well Simulator")

st.markdown(
    """
    Interactive numerical simulation of a quantum particle in a
    one-dimensional double-well potential.

    The simulation uses the finite-difference method to solve the
    time-independent Schrödinger equation and demonstrates quantum
    tunneling between the two wells.
    """
)

# --------------------------------------------------
# Sidebar controls
# --------------------------------------------------

st.sidebar.header("Simulation Parameters")

V0 = st.sidebar.slider(
    "Barrier height V₀",
    min_value=10.0,
    max_value=200.0,
    value=50.0,
    step=5.0
)

barrier_width = st.sidebar.slider(
    "Barrier width",
    min_value=0.04,
    max_value=0.20,
    value=0.10,
    step=0.01
)

N = st.sidebar.slider(
    "Grid points",
    min_value=200,
    max_value=800,
    value=500,
    step=50
)

run_simulation = st.sidebar.button(
    "Run Simulation",
    type="primary"
)


# --------------------------------------------------
# Simulation function
# --------------------------------------------------

@st.cache_data
def run_quantum_simulation(V0, barrier_width, N):

    L = 1.0
    hbar = 1.0
    mass = 1.0

    # Grid
    x, x_interior, dx = create_grid(L=L, N=N)

    # Barrier location
    center = 0.5
    barrier_left = center - barrier_width / 2
    barrier_right = center + barrier_width / 2

    # Potential
    V = double_well_potential(
        x,
        V0=V0,
        barrier_left=barrier_left,
        barrier_right=barrier_right
    )

    V_interior = V[1:-1]

    # Differential operator
    D2 = second_derivative_matrix(
        len(x_interior),
        dx
    )

    # Hamiltonian
    H = construct_hamiltonian(
        D2,
        V_interior,
        hbar=hbar,
        mass=mass
    )

    # Eigenvalue problem
    E, psi = solve_schrodinger(H)

    # First two eigenstates
    psi1 = psi[:, 0]
    psi2 = psi[:, 1]

    E1 = E[0]
    E2 = E[1]

    delta_E = E2 - E1

    # Localized state
    localized_state, sign, norm = create_localized_state(
        psi1,
        psi2,
        x_interior
    )

    # Transfer time
    transfer_time = np.pi * hbar / delta_E

    # Full oscillation period
    full_period = 2 * np.pi * hbar / delta_E

    # WKB transmission
    T_wkb = wkb_transmission(
        V0=V0,
        E=E1,
        barrier_width=barrier_width,
        mass=mass,
        hbar=hbar
    )

    return {
        "x": x,
        "x_interior": x_interior,
        "V": V,
        "E": E,
        "psi1": psi1,
        "psi2": psi2,
        "localized_state": localized_state,
        "sign": sign,
        "norm": norm,
        "E1": E1,
        "E2": E2,
        "delta_E": delta_E,
        "transfer_time": transfer_time,
        "full_period": full_period,
        "T_wkb": T_wkb,
        "hbar": hbar
    }


# --------------------------------------------------
# Run automatically initially
# --------------------------------------------------

if run_simulation or "results" not in st.session_state:

    with st.spinner("Solving Schrödinger equation..."):

        results = run_quantum_simulation(
            V0,
            barrier_width,
            N
        )

        st.session_state.results = results

else:

    results = st.session_state.results


# --------------------------------------------------
# Extract results
# --------------------------------------------------

x = results["x"]
x_interior = results["x_interior"]
V = results["V"]

E = results["E"]

psi1 = results["psi1"]
psi2 = results["psi2"]

localized_state = results["localized_state"]

E1 = results["E1"]
E2 = results["E2"]

delta_E = results["delta_E"]

transfer_time = results["transfer_time"]
full_period = results["full_period"]

T_wkb = results["T_wkb"]


# --------------------------------------------------
# Main metrics
# --------------------------------------------------

st.subheader("Energy Spectrum")

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Ground State E₁",
    f"{E1:.5f}"
)

col2.metric(
    "Second State E₂",
    f"{E2:.5f}"
)

col3.metric(
    "Energy Splitting ΔE",
    f"{delta_E:.5f}"
)

col4.metric(
    "WKB Transmission",
    f"{T_wkb:.3e}"
)


# --------------------------------------------------
# Potential plot
# --------------------------------------------------

st.subheader("Double-Well Potential")

fig, ax = plt.subplots(figsize=(10, 4))

ax.plot(
    x,
    V,
    linewidth=2
)

ax.set_xlabel("Position x")
ax.set_ylabel("Potential V(x)")
ax.set_title("Double-Well Potential")

ax.grid(alpha=0.3)

st.pyplot(fig)

plt.close(fig)


# --------------------------------------------------
# Energy levels
# --------------------------------------------------

st.subheader("Quantum Energy Levels")

fig, ax = plt.subplots(figsize=(10, 5))

ax.plot(
    x,
    V,
    linewidth=2,
    label="Potential"
)

for i in range(min(6, len(E))):

    ax.axhline(
        E[i],
        linestyle="--",
        alpha=0.7,
        label=f"E{i+1} = {E[i]:.3f}"
    )

ax.set_xlabel("Position x")
ax.set_ylabel("Energy")

ax.set_title("Energy Eigenvalues")

ax.set_ylim(
    0,
    min(E[5] * 1.1, np.max(V) * 1.1)
)

ax.grid(alpha=0.3)

ax.legend()

st.pyplot(fig)

plt.close(fig)


# --------------------------------------------------
# First two eigenstates
# --------------------------------------------------

st.subheader("First Two Quantum Eigenstates")

fig, ax = plt.subplots(figsize=(10, 5))

ax.plot(
    x_interior,
    psi1,
    label="ψ₁"
)

ax.plot(
    x_interior,
    psi2,
    label="ψ₂"
)

ax.set_xlabel("Position x")
ax.set_ylabel("Wavefunction")

ax.set_title("Lowest Two Eigenstates")

ax.axvline(
    0.5,
    linestyle="--",
    alpha=0.5
)

ax.legend()
ax.grid(alpha=0.3)

st.pyplot(fig)

plt.close(fig)


# --------------------------------------------------
# Localized state
# --------------------------------------------------

st.subheader("Localized Initial State")

fig, ax = plt.subplots(figsize=(10, 5))

ax.plot(
    x_interior,
    np.abs(localized_state) ** 2,
    linewidth=2
)

ax.axvline(
    0.5,
    linestyle="--",
    alpha=0.5
)

ax.set_xlabel("Position x")
ax.set_ylabel("|ψ(x)|²")

ax.set_title("Particle Initially Localized in One Well")

ax.grid(alpha=0.3)

st.pyplot(fig)

plt.close(fig)


# --------------------------------------------------
# Tunneling dynamics
# --------------------------------------------------

st.subheader("Tunneling Dynamics")

num_times = 300

times = np.linspace(
    0,
    full_period,
    num_times
)

P_left = []
P_right = []

for t in times:

    psi_t = time_evolve(
        psi1,
        psi2,
        E1,
        E2,
        results["sign"],
        results["norm"],
        t
    )

    left, right = well_probabilities(
        psi_t,
        x_interior
    )

    P_left.append(left)
    P_right.append(right)

P_left = np.array(P_left)
P_right = np.array(P_right)


fig, ax = plt.subplots(figsize=(10, 5))

ax.plot(
    times,
    P_left,
    label="P(left)"
)

ax.plot(
    times,
    P_right,
    label="P(right)"
)

ax.axvline(
    transfer_time,
    linestyle="--",
    alpha=0.6,
    label="Transfer time"
)

ax.set_xlabel("Time")
ax.set_ylabel("Probability")

ax.set_ylim(0, 1.05)

ax.set_title("Quantum Tunneling Between Wells")

ax.legend()

ax.grid(alpha=0.3)

st.pyplot(fig)

plt.close(fig)


# --------------------------------------------------
# Physics explanation
# --------------------------------------------------

st.subheader("Physics")

st.markdown(
    f"""
### Energy splitting

The two lowest energy levels are separated by

**ΔE = {delta_E:.6f}**

This energy splitting controls the tunneling oscillation.

### Transfer time

For a two-state approximation,

**t_transfer = π / ΔE**

giving

**t_transfer = {transfer_time:.6f}**

### WKB approximation

For a rectangular barrier,

**T ≈ exp(-2κa)**

where

**κ = √(2m(V₀ − E)) / ℏ**

The calculated WKB transmission probability is

**T_WKB = {T_wkb:.3e}**
"""
)

st.divider()

st.caption(
    "Quantum Tunneling & Double-Well Simulator | "
    "Finite-Difference Schrödinger Solver"
)