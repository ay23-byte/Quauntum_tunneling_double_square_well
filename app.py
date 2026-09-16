import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import streamlit as st


# ============================================================
# PROJECT PATH
# ============================================================

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))


# ============================================================
# IMPORT PROJECT MODULES
# ============================================================

from src.grid import create_grid
from src.potential import double_well_potential
from src.operators import second_derivative_matrix
from src.hamiltonian import construct_hamiltonian
from src.solver import solve_schrodinger
from src.localization import create_localized_states
from src.time_evolution import time_evolve, probability_regions
from src.wkb import wkb_transmission


# ============================================================
# STREAMLIT CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Quantum Tunneling Simulator",
    page_icon="⚛️",
    layout="wide"
)


# ============================================================
# TITLE
# ============================================================

st.title("⚛️ Quantum Tunneling & Double-Well Simulator")

st.markdown(
    """
    Interactive numerical simulation of quantum tunneling
    in a one-dimensional symmetric double-well potential.

    The time-independent Schrödinger equation is solved
    numerically using the finite-difference method.
    """
)


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.header("⚙️ Simulation Parameters")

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

max_time = st.sidebar.slider(
    "Observation time",
    min_value=0.5,
    max_value=10.0,
    value=5.0,
    step=0.5
)

initial_state_choice = st.sidebar.radio(
    "Initial localized state",
    ["Left well", "Right well"]
)

st.sidebar.markdown("---")

st.sidebar.markdown("### Units")

st.sidebar.latex(r"\hbar = 1")
st.sidebar.latex(r"m = 1")
st.sidebar.latex(r"L = 1")


# ============================================================
# SIMULATION FUNCTION
# ============================================================

@st.cache_data
def run_simulation(V0, barrier_width, N):

    # --------------------------------------------------------
    # Physical constants
    # --------------------------------------------------------

    L = 1.0
    hbar = 1.0
    mass = 1.0
    center = 0.5

    # --------------------------------------------------------
    # Barrier boundaries
    # --------------------------------------------------------

    barrier_left = center - barrier_width / 2
    barrier_right = center + barrier_width / 2

    # --------------------------------------------------------
    # Grid
    # --------------------------------------------------------

    x, x_interior, dx = create_grid(
        L=L,
        N=N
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
    # Second derivative matrix
    # --------------------------------------------------------

    D2 = second_derivative_matrix(
        len(x_interior),
        dx
    )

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

    # --------------------------------------------------------
    # First two eigenstates
    # --------------------------------------------------------

    E1 = E[0]
    E2 = E[1]

    psi1 = psi[:, 0]
    psi2 = psi[:, 1]

    # --------------------------------------------------------
    # Energy splitting
    # --------------------------------------------------------

    delta_E = E2 - E1

    # --------------------------------------------------------
    # Localized states
    # --------------------------------------------------------

    localized = create_localized_states(
        psi1,
        psi2,
        x_interior
    )

    # --------------------------------------------------------
    # Tunneling times
    # --------------------------------------------------------

    transfer_time = np.pi * hbar / delta_E
    full_period = 2 * np.pi * hbar / delta_E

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
    # Return results
    # --------------------------------------------------------

    return {
        "x": x,
        "x_interior": x_interior,
        "V": V,
        "E": E,
        "psi1": psi1,
        "psi2": psi2,
        "localized": localized,
        "E1": E1,
        "E2": E2,
        "delta_E": delta_E,
        "transfer_time": transfer_time,
        "full_period": full_period,
        "T_wkb": T_wkb,
        "dx": dx,
        "barrier_left": barrier_left,
        "barrier_right": barrier_right,
        "hbar": hbar,
        "mass": mass
    }


# ============================================================
# RUN SIMULATION
# ============================================================

results = run_simulation(
    V0,
    barrier_width,
    N
)


# ============================================================
# EXTRACT RESULTS
# ============================================================

x = results["x"]
x_interior = results["x_interior"]
V = results["V"]
E = results["E"]
psi1 = results["psi1"]
psi2 = results["psi2"]
localized = results["localized"]

E1 = results["E1"]
E2 = results["E2"]
delta_E = results["delta_E"]

transfer_time = results["transfer_time"]
full_period = results["full_period"]

T_wkb = results["T_wkb"]

dx = results["dx"]

barrier_left = results["barrier_left"]
barrier_right = results["barrier_right"]


# ============================================================
# SELECT INITIAL STATE
# ============================================================

if initial_state_choice == "Left well":
    initial_state = localized["left_state"]
    initial_sign = localized["left_sign"]
else:
    initial_state = localized["right_state"]
    initial_sign = localized["right_sign"]


# ============================================================
# CURRENT SIMULATION
# ============================================================

st.subheader("Current Simulation")

c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "Barrier height V₀",
    f"{V0:.1f}"
)

c2.metric(
    "Barrier width",
    f"{barrier_width:.2f}"
)

c3.metric(
    "Grid points",
    f"{N}"
)

c4.metric(
    "dx",
    f"{dx:.5f}"
)


# ============================================================
# ENERGY SPECTRUM
# ============================================================

st.subheader("Energy Spectrum")

c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "E₁",
    f"{E1:.6f}"
)

c2.metric(
    "E₂",
    f"{E2:.6f}"
)

c3.metric(
    "ΔE",
    f"{delta_E:.6f}"
)

c4.metric(
    "WKB estimate",
    f"{T_wkb:.3e}"
)


# ============================================================
# SECTION 1
# ============================================================

st.subheader("1. Double-Well Potential")

fig, ax = plt.subplots(figsize=(10, 4))

ax.plot(
    x,
    V,
    linewidth=2
)

ax.axvline(
    barrier_left,
    linestyle="--",
    alpha=0.6
)

ax.axvline(
    barrier_right,
    linestyle="--",
    alpha=0.6
)

ax.set_xlabel("Position x")
ax.set_ylabel("Potential V(x)")

ax.set_title(
    f"Double-Well Potential "
    f"(V₀={V0:.1f}, width={barrier_width:.2f})"
)

ax.grid(alpha=0.3)

st.pyplot(fig)

plt.close(fig)


# ============================================================
# SECTION 2
# ============================================================

st.subheader("2. Lowest Energy Levels")

fig, ax = plt.subplots(figsize=(10, 5))

ax.plot(
    x,
    V,
    linewidth=2,
    label="V(x)"
)

number_of_levels = min(6, len(E))

for i in range(number_of_levels):

    ax.axhline(
        E[i],
        linestyle="--",
        alpha=0.6,
        label=f"E{i + 1} = {E[i]:.3f}"
    )

ax.set_xlabel("Position x")
ax.set_ylabel("Energy")

ax.set_title("Quantum Energy Spectrum")

upper_limit = E[number_of_levels - 1] * 1.15

ax.set_ylim(
    0,
    upper_limit
)

ax.grid(alpha=0.3)

ax.legend()

st.pyplot(fig)

plt.close(fig)


# ============================================================
# SECTION 3
# ============================================================

st.subheader("3. First Two Eigenstates")

fig, ax = plt.subplots(figsize=(10, 5))

ax.plot(
    x_interior,
    psi1,
    linewidth=2,
    label="ψ₁"
)

ax.plot(
    x_interior,
    psi2,
    linewidth=2,
    label="ψ₂"
)

ax.axvline(
    barrier_left,
    linestyle="--",
    alpha=0.5
)

ax.axvline(
    barrier_right,
    linestyle="--",
    alpha=0.5
)

ax.set_xlabel("Position x")
ax.set_ylabel("Wavefunction")

ax.set_title("Lowest Two Stationary States")

ax.grid(alpha=0.3)

ax.legend()

st.pyplot(fig)

plt.close(fig)


# ============================================================
# SECTION 4
# ============================================================

st.subheader("4. Initial Localized State")

fig, ax = plt.subplots(figsize=(10, 5))

ax.plot(
    x_interior,
    np.abs(initial_state) ** 2,
    linewidth=2,
    label="|ψ(x,0)|²"
)

ax.axvline(
    barrier_left,
    linestyle="--",
    alpha=0.6,
    label="Barrier"
)

ax.axvline(
    barrier_right,
    linestyle="--",
    alpha=0.6
)

ax.set_xlabel("Position x")
ax.set_ylabel("|ψ(x)|²")

ax.set_title(
    f"Particle Initially Localized in the "
    f"{initial_state_choice.lower()}"
)

ax.grid(alpha=0.3)

ax.legend()

st.pyplot(fig)

plt.close(fig)


# ============================================================
# INITIAL PROBABILITIES
# ============================================================

P_left_0, P_barrier_0, P_right_0 = probability_regions(
    initial_state,
    x_interior,
    barrier_left,
    barrier_right
)

st.markdown("### Initial probability distribution")

c1, c2, c3 = st.columns(3)

c1.metric(
    "Left well",
    f"{P_left_0:.5f}"
)

c2.metric(
    "Barrier",
    f"{P_barrier_0:.5f}"
)

c3.metric(
    "Right well",
    f"{P_right_0:.5f}"
)


# ============================================================
# SECTION 5
# ============================================================

st.subheader("5. Tunneling Dynamics")

st.markdown(
    """
    The time axis represents the actual simulation time.

    Increasing the barrier height or barrier width changes the
    physical tunneling timescale rather than simply rescaling
    the graph.
    """
)


# ============================================================
# TIME ARRAY
# ============================================================

num_times = 600

times = np.linspace(
    0,
    max_time,
    num_times
)


# ============================================================
# NUMERICAL PROBABILITIES
# ============================================================

P_left = []
P_barrier = []
P_right = []

for t in times:

    psi_t = time_evolve(
        psi1,
        psi2,
        E1,
        E2,
        initial_sign,
        t
    )

    PL, PB, PR = probability_regions(
        psi_t,
        x_interior,
        barrier_left,
        barrier_right
    )

    P_left.append(PL)
    P_barrier.append(PB)
    P_right.append(PR)


P_left = np.array(P_left)
P_barrier = np.array(P_barrier)
P_right = np.array(P_right)


# ============================================================
# NUMERICAL TUNNELING GRAPH
# ============================================================

fig, ax = plt.subplots(figsize=(11, 5))

ax.plot(
    times,
    P_left,
    linewidth=2,
    label="P(left)"
)

ax.plot(
    times,
    P_right,
    linewidth=2,
    label="P(right)"
)

ax.plot(
    times,
    P_barrier,
    linewidth=1.5,
    linestyle=":",
    label="P(barrier)"
)

if transfer_time <= max_time:

    ax.axvline(
        transfer_time,
        linestyle="--",
        linewidth=2,
        alpha=0.7,
        label=f"Transfer time = {transfer_time:.3f}"
    )

ax.set_xlabel("Time")
ax.set_ylabel("Probability")

ax.set_ylim(
    0,
    1.05
)

ax.set_xlim(
    0,
    max_time
)

ax.set_title("Quantum Tunneling Between Wells")

ax.grid(alpha=0.3)

ax.legend()

st.pyplot(fig)

plt.close(fig)


# ============================================================
# SECTION 6
# ============================================================

st.subheader("6. Tunneling Times")

c1, c2 = st.columns(2)

c1.metric(
    "Transfer time",
    f"{transfer_time:.6f}"
)

c2.metric(
    "Full oscillation period",
    f"{full_period:.6f}"
)


# ============================================================
# SECTION 7
# ============================================================

st.subheader("7. Two-State Analytical Prediction")

st.write(
    "For a left-localized initial state:"
)

st.latex(
    r"""
    P_L(t)
    =
    \cos^2
    \left(
    \frac{\Delta E\,t}{2\hbar}
    \right)
    """
)

st.latex(
    r"""
    P_R(t)
    =
    \sin^2
    \left(
    \frac{\Delta E\,t}{2\hbar}
    \right)
    """
)

st.write(
    "For a right-localized initial state, the two probabilities "
    "are exchanged."
)


# ============================================================
# ANALYTICAL PROBABILITIES
# ============================================================

P_left_analytical = (
    np.cos(
        delta_E * times / 2
    ) ** 2
)

P_right_analytical = (
    np.sin(
        delta_E * times / 2
    ) ** 2
)

if initial_state_choice == "Right well":

    P_left_analytical, P_right_analytical = (
        P_right_analytical,
        P_left_analytical
    )


# ============================================================
# NUMERICAL VS ANALYTICAL
# ============================================================

fig, ax = plt.subplots(figsize=(11, 5))

ax.plot(
    times,
    P_left_analytical,
    linestyle="--",
    linewidth=2,
    label="Analytical P(left)"
)

ax.plot(
    times,
    P_right_analytical,
    linestyle="--",
    linewidth=2,
    label="Analytical P(right)"
)

ax.plot(
    times,
    P_left,
    alpha=0.5,
    label="Numerical P(left)"
)

ax.plot(
    times,
    P_right,
    alpha=0.5,
    label="Numerical P(right)"
)

ax.set_xlabel("Time")
ax.set_ylabel("Probability")

ax.set_ylim(
    0,
    1.05
)

ax.set_xlim(
    0,
    max_time
)

ax.set_title(
    "Numerical vs Two-State Analytical Dynamics"
)

ax.grid(alpha=0.3)

ax.legend()

st.pyplot(fig)

plt.close(fig)


# ============================================================
# SECTION 8
# ============================================================

st.subheader("8. Probability Conservation")

total_probability = (
    P_left
    + P_barrier
    + P_right
)

fig, ax = plt.subplots(figsize=(11, 4))

ax.plot(
    times,
    total_probability,
    linewidth=2,
    label="Total probability"
)

ax.axhline(
    1.0,
    linestyle="--",
    alpha=0.7,
    label="Expected = 1"
)

ax.set_xlabel("Time")
ax.set_ylabel("Total probability")

ax.set_ylim(
    0.95,
    1.05
)

ax.set_title("Probability Conservation")

ax.grid(alpha=0.3)

ax.legend()

st.pyplot(fig)

plt.close(fig)


# ============================================================
# PROBABILITY ERROR
# ============================================================

max_probability_error = np.max(
    np.abs(
        total_probability - 1.0
    )
)

st.metric(
    "Maximum probability error",
    f"{max_probability_error:.3e}"
)


# ============================================================
# SECTION 9
# ============================================================

st.subheader("9. WKB Tunneling Estimate")

st.write(
    "For a rectangular barrier, the leading exponential "
    "WKB estimate is:"
)

st.latex(
    r"""
    T_{\mathrm{WKB}}
    \sim
    e^{-2\kappa a}
    """
)

st.write("where:")

st.latex(
    r"""
    \kappa
    =
    \frac{\sqrt{2m(V_0-E)}}{\hbar}
    """
)

st.write(
    "This is an approximation for the exponential suppression "
    "of tunneling. It is not the same physical quantity as "
    "the energy splitting ΔE."
)

c1, c2, c3 = st.columns(3)

c1.metric(
    "Barrier V₀",
    f"{V0:.2f}"
)

c2.metric(
    "Ground energy E₁",
    f"{E1:.6f}"
)

c3.metric(
    "WKB estimate",
    f"{T_wkb:.4e}"
)


# ============================================================
# SECTION 10
# PHYSICS INTERPRETATION
# ============================================================

st.subheader("10. Physics Interpretation")

st.markdown(
    """
    This section explains what is physically happening in the
    current simulation.

    Whenever you change a slider, the Schrödinger equation is solved
    again. Therefore, the numerical values and explanations below
    automatically update for the new potential.
    """
)


# ============================================================
# 10.1 CURRENT SIMULATION
# ============================================================

st.markdown("### 10.1 Current Simulation")

col1, col2, col3 = st.columns(3)

with col1:

    st.metric(
        "Barrier Height V₀",
        f"{V0:.2f}"
    )

with col2:

    st.metric(
        "Barrier Width",
        f"{barrier_width:.3f}"
    )

with col3:

    st.metric(
        "Grid Points N",
        f"{N}"
    )


st.markdown(
    f"""
    The particle is moving in a **symmetric double-well potential**.

    - Left well: approximately $0 \\leq x < {barrier_left:.3f}$
    - Barrier: approximately ${barrier_left:.3f} \\leq x \\leq {barrier_right:.3f}$
    - Right well: approximately ${barrier_right:.3f} < x \\leq 1$
    - Barrier height: $V_0 = {V0:.2f}$
    - Barrier width: $a = {barrier_width:.3f}$

    The two wells are identical, so the system itself does **not**
    prefer the left or right side.

    The selected initial state determines where the particle starts.
    """
)


# ============================================================
# 10.2 INITIAL STATE
# ============================================================

st.markdown("### 10.2 What Is the Initial State?")

if initial_state_choice == "Left well":

    st.info(
        """
        You selected the **Left well**.

        The initial state is constructed from the first two energy
        eigenstates. Their superposition produces a wavefunction whose
        probability density is concentrated mainly in the left well.
        """
    )

else:

    st.info(
        """
        You selected the **Right well**.

        The initial state is constructed from the first two energy
        eigenstates. Their superposition produces a wavefunction whose
        probability density is concentrated mainly in the right well.
        """
    )


st.latex(
    r"""
    \psi_L \approx
    \frac{\psi_1 \pm \psi_2}{\sqrt{2}},
    \qquad
    \psi_R \approx
    \frac{\psi_1 \mp \psi_2}{\sqrt{2}}
    """
)

st.markdown(
    """
    Here:

    - $\\psi_1$ is the ground-state eigenfunction.
    - $\\psi_2$ is the first excited-state eigenfunction.
    - Their combination creates a localized state.
    - The sign is chosen according to which combination has greater
      probability in the desired well.

    **Important:** the left/right localization is a choice of initial
    condition. The symmetric double-well potential itself does not
    prefer the left side.
    """
)


# ============================================================
# 10.3 INITIAL PROBABILITY
# ============================================================

st.markdown("### 10.3 Where Is the Particle Initially?")

initial_PL, initial_PB, initial_PR = probability_regions(
    initial_state,
    x_interior,
    barrier_left,
    barrier_right
)

col1, col2, col3 = st.columns(3)

with col1:

    st.metric(
        "Initial Left Probability",
        f"{initial_PL:.4f}"
    )

with col2:

    st.metric(
        "Initial Barrier Probability",
        f"{initial_PB:.4f}"
    )

with col3:

    st.metric(
        "Initial Right Probability",
        f"{initial_PR:.4f}"
    )


st.markdown(
    f"""
    Initially, approximately:

    - **{100 * initial_PL:.2f}%** of the probability is in the left well.
    - **{100 * initial_PB:.2f}%** is in the barrier.
    - **{100 * initial_PR:.2f}%** is in the right well.

    The small probability inside the barrier is important.

    In quantum mechanics, the wavefunction does not suddenly become
    zero at a finite potential barrier.
    """
)


# ============================================================
# 10.4 ENERGY EIGENVALUES
# ============================================================

st.markdown("### 10.4 Why Do We Get E₁ and E₂?")

st.markdown(
    """
    The Hamiltonian contains both kinetic and potential energy.
    """
)

st.latex(
    r"""
    \hat H =
    -\frac{\hbar^2}{2m}
    \frac{d^2}{dx^2}
    +V(x)
    """
)

st.markdown(
    """
    We solve the time-independent Schrödinger equation:
    """
)

st.latex(
    r"""
    \hat H\psi_n = E_n\psi_n
    """
)

st.markdown(
    f"""
    For the current potential, the two lowest energy levels are:

    - $E_1 = {E1:.6f}$
    - $E_2 = {E2:.6f}$

    These are quantum-mechanical energy eigenvalues of the entire
    double-well system.

    They are not classical particle energies obtained from a
    classical trajectory.
    """
)


# ============================================================
# 10.5 ENERGY SPLITTING
# ============================================================

st.markdown("### 10.5 Why Is ΔE Important?")

st.latex(
    r"""
    \Delta E = E_2-E_1
    """
)

st.markdown(
    f"""
    For the current simulation:

    $\\Delta E = {delta_E:.6f}$

    The first two energy states become closer in energy when the
    barrier strongly separates the two wells.

    The localized state is a superposition of these two eigenstates.

    Because the two states have different energies, they acquire
    different quantum phases as time passes.

    This changing **relative phase** produces the tunneling oscillation.
    """
)


# ============================================================
# 10.6 PHASE EVOLUTION
# ============================================================

st.markdown("### 10.6 What Changes With Time?")

st.latex(
    r"""
    \psi_n(t)
    =
    \psi_n(0)e^{-iE_nt/\hbar}
    """
)

st.markdown(
    """
    An individual stationary eigenstate does not move from one well
    to the other.

    Instead, the localized state contains both $\\psi_1$ and $\\psi_2$.

    Their relative phase changes with time.
    """
)

st.latex(
    r"""
    \Delta\phi(t)
    =
    \frac{(E_2-E_1)t}{\hbar}
    =
    \frac{\Delta E\,t}{\hbar}
    """
)

st.markdown(
    """
    Therefore, tunneling is not a classical particle simply travelling
    through the barrier.

    It is an **interference effect between quantum states**.
    """
)


# ============================================================
# 10.7 EFFECT OF BARRIER HEIGHT
# ============================================================

st.markdown("### 10.7 What Happens If I Increase V₀?")

st.markdown(
    """
    $V_0$ is the height of the barrier.

    Increasing $V_0$ makes the barrier harder for the wavefunction
    to penetrate.
    """
)

st.latex(
    r"""
    \kappa =
    \frac{\sqrt{2m(V_0-E)}}{\hbar}
    """
)

st.markdown(
    """
    When $V_0$ increases:

    1. $V_0-E$ becomes larger.
    2. $\\kappa$ becomes larger.
    3. The wavefunction decays more strongly inside the barrier.
    4. Coupling between the two wells becomes weaker.
    5. $E_1$ and $E_2$ generally become closer.
    6. Therefore $\\Delta E$ generally decreases.
    7. The tunneling oscillation becomes slower.

    So the overall trend is:

    **Higher barrier → weaker coupling → smaller ΔE → longer tunneling time**
    """
)


if V0 < 40:

    st.info(
        """
        The barrier is relatively low.

        The two wells are strongly coupled, so tunneling can occur
        relatively quickly.
        """
    )

elif V0 < 100:

    st.info(
        """
        The barrier is intermediate.

        The wells are partially isolated, and the tunneling timescale
        is increasing.
        """
    )

elif V0 < 160:

    st.info(
        """
        The barrier is high.

        Coupling between the wells is weaker, so the energy splitting
        is becoming smaller.
        """
    )

else:

    st.info(
        """
        The barrier is very high in this simulation range.

        The wells are strongly isolated and tunneling becomes slow.
        """
    )


# ============================================================
# 10.8 EFFECT OF BARRIER WIDTH
# ============================================================

st.markdown(
    "### 10.8 What Happens If I Increase the Barrier Width?"
)

st.markdown(
    """
    The barrier width controls how far the wavefunction has to
    penetrate through the classically forbidden region.
    """
)

st.latex(
    r"""
    T_{\mathrm{WKB}}
    \sim
    e^{-2\kappa a}
    """
)

st.markdown(
    """
    where $a$ is the barrier width.

    Because the dependence is exponential, increasing the barrier
    width can strongly suppress tunneling.

    In general:

    **Wider barrier → weaker coupling → smaller ΔE → longer tunneling time**
    """
)


if barrier_width < 0.07:

    st.info(
        """
        The barrier is narrow, so the two wells communicate relatively
        strongly.
        """
    )

elif barrier_width < 0.14:

    st.info(
        """
        The barrier has intermediate width, producing moderate
        separation between the two wells.
        """
    )

else:

    st.info(
        """
        The barrier is wide.

        The wavefunction must penetrate a larger forbidden region,
        so tunneling is strongly suppressed.
        """
    )


# ============================================================
# 10.9 WKB INTERPRETATION
# ============================================================

st.markdown("### 10.9 What Does the WKB Number Mean?")

st.latex(
    r"""
    T_{\mathrm{WKB}}
    \sim
    \exp\left[
    -2a
    \frac{\sqrt{2m(V_0-E)}}{\hbar}
    \right]
    """
)

st.markdown(
    f"""
    For the current parameters, the leading exponential WKB estimate is:

    $T_{{\\mathrm{{WKB}}}} \\approx {T_wkb:.6e}$

    This tells us that penetration through the barrier is
    exponentially suppressed.

    **Important scientific point:**

    $T_{{\\mathrm{{WKB}}}}$ and $\\Delta E$ are **different physical
    quantities**.

    - $T_{{\\mathrm{{WKB}}}}$ is a tunneling/transmission estimate.
    - $\\Delta E$ is the energy splitting between quantum eigenstates.

    They are related through the physics of coupling between the wells,
    but they should not be treated as numerically identical.
    """
)


# ============================================================
# 10.10 TRANSFER TIME
# ============================================================

st.markdown(
    "### 10.10 How Long Does It Take to Move to the Other Well?"
)

st.latex(
    r"""
    t_{\mathrm{transfer}}
    =
    \frac{\pi\hbar}{\Delta E}
    """
)

st.metric(
    "Current Transfer Time",
    f"{transfer_time:.6f}"
)

st.markdown(
    f"""
    For the current simulation:

    $t_{{\\mathrm{{transfer}}}} = {transfer_time:.6f}$

    This is the characteristic time at which a state initially
    localized in one well reaches maximum probability in the
    opposite well in the two-state approximation.

    Therefore:

    **larger ΔE → faster tunneling**

    **smaller ΔE → slower tunneling**
    """
)


# ============================================================
# 10.11 FULL OSCILLATION PERIOD
# ============================================================

st.markdown("### 10.11 Why Does the Particle Come Back?")

st.latex(
    r"""
    T_{\mathrm{full}}
    =
    \frac{2\pi\hbar}{\Delta E}
    """
)

st.metric(
    "Full Oscillation Period",
    f"{full_period:.6f}"
)

st.markdown(
    f"""
    The complete probability oscillation takes approximately

    $T_{{\\mathrm{{full}}}} = {full_period:.6f}$

    The qualitative sequence is:

    **Left → Right → Left → Right → ...**

    if the particle initially starts in the left well.

    If you select the right well as the initial state, the sequence
    becomes:

    **Right → Left → Right → Left → ...**
    """
)


# ============================================================
# 10.12 TIME EVOLUTION
# ============================================================

st.markdown("### 10.12 What Is Your Time-Evolution Plot Showing?")

st.markdown(
    """
    The numerical simulation calculates the wavefunction at every
    requested time:
    """
)

st.latex(
    r"""
    \psi(x,t)
    =
    \frac{
    \psi_1(x)e^{-iE_1t/\hbar}
    +
    s\,\psi_2(x)e^{-iE_2t/\hbar}
    }{\sqrt{2}}
    """
)

st.markdown(
    """
    where $s=+1$ or $-1$ depends on the localized state.

    The code then calculates:

    - $P_L(t)$: probability in the left well
    - $P_B(t)$: probability inside the barrier
    - $P_R(t)$: probability in the right well

    Therefore, the graph shows how the probability distribution
    changes between the two wells with time.
    """
)


# ============================================================
# 10.13 ANALYTICAL PROBABILITY
# ============================================================

st.markdown("### 10.13 Why Do the Analytical Curves Oscillate?")

st.latex(
    r"""
    P_L(t)
    \approx
    \cos^2
    \left(
    \frac{\Delta E\,t}{2\hbar}
    \right)
    """
)

st.latex(
    r"""
    P_R(t)
    \approx
    \sin^2
    \left(
    \frac{\Delta E\,t}{2\hbar}
    \right)
    """
)

st.markdown(
    """
    These equations come from the interference between the two lowest
    energy states.

    When the sine term becomes large, probability appears in the
    opposite well.

    When the cosine term becomes large again, probability returns
    to the original well.

    Therefore, the numerical simulation and the analytical
    two-state model should show the same basic oscillation frequency.
    """
)


# ============================================================
# 10.14 PROBABILITY CONSERVATION
# ============================================================

st.markdown("### 10.14 Is Probability Conserved?")

st.latex(
    r"""
    P_L(t)+P_B(t)+P_R(t)\approx1
    """
)

probability_error = np.max(
    np.abs(
        np.array(P_left)
        + np.array(P_barrier)
        + np.array(P_right)
        - 1.0
    )
)

st.metric(
    "Maximum Probability Error",
    f"{probability_error:.3e}"
)

if probability_error < 1e-3:

    st.success(
        """
        Probability is well conserved.

        The numerical time evolution is behaving consistently.
        """
    )

else:

    st.warning(
        """
        The probability error is noticeable.

        This may indicate numerical resolution or integration effects.
        """
    )


# ============================================================
# 10.15 GRID RESOLUTION
# ============================================================

st.markdown("### 10.15 What Happens If I Change N?")

st.markdown(
    """
    $N$ is the number of spatial grid points.

    It does **not** represent a physical parameter of the quantum system.

    It controls the numerical resolution.

    Increasing $N$:

    - makes $dx$ smaller,
    - gives a finer representation of the wavefunction,
    - represents the potential more accurately,
    - generally improves numerical accuracy,
    - but increases computation time and memory usage.

    Decreasing $N$ makes the calculation faster but less resolved.

    Therefore:

    **N changes numerical accuracy, not the underlying physical potential.**
    """
)


# ============================================================
# 10.16 OBSERVATION TIME
# ============================================================

st.markdown(
    "### 10.16 What Happens If I Change Maximum Observation Time?"
)

st.markdown(
    f"""
    `max_time` determines how long you observe the system.

    Your current simulation observes:

    $0 \\leq t \\leq {max_time:.3f}$

    while the current transfer time is:

    $t_{{\\mathrm{{transfer}}}} = {transfer_time:.6f}$
    """
)

if max_time < transfer_time:

    st.warning(
        """
        Your observation window is shorter than the transfer time.

        The simulation may stop before the particle reaches maximum
        probability in the opposite well.
        """
    )

elif max_time < full_period:

    st.info(
        """
        You observe at least one transfer but not a complete oscillation.
        """
    )

else:

    st.success(
        """
        The observation window is long enough to show at least one
        complete left-right-left oscillation.
        """
    )


# ============================================================
# 10.17 LEFT VS RIGHT INITIAL STATE
# ============================================================

st.markdown(
    "### 10.17 What Changes When I Switch Left Well ↔ Right Well?"
)

st.markdown(
    """
    Switching the initial state changes **where the particle starts**.

    It does not change the symmetric potential itself.

    Therefore, these quantities remain unchanged:

    - barrier height $V_0$
    - barrier width
    - $E_1$
    - $E_2$
    - $\\Delta E$
    - WKB estimate
    - transfer time
    - full oscillation period

    What changes is the direction of the probability oscillation.
    """
)

if initial_state_choice == "Left well":

    st.success(
        """
        Current initial condition: Left well.

        Probability initially starts mainly on the left.
        """
    )

else:

    st.success(
        """
        Current initial condition: Right well.

        Probability initially starts mainly on the right.
        """
    )


# ============================================================
# 10.18 PARAMETER EFFECT SUMMARY
# ============================================================

st.markdown("### 10.18 Parameter Effect Summary")

st.markdown(
    """
    | Parameter | Increase it | Physical consequence |
    |---|---|---|
    | $V_0$ | Higher barrier | Tunneling becomes weaker |
    | Barrier width $a$ | Wider barrier | Tunneling becomes exponentially weaker |
    | $N$ | More grid points | Numerical resolution increases |
    | `max_time` | Longer observation | More tunneling cycles become visible |
    | Initial state | Left ↔ Right | Changes starting location only |

    The most important physical relationship is:

    **Higher/wider barrier → weaker coupling → smaller ΔE → longer tunneling time.**
    """
)


# ============================================================
# 10.19 BIG PHYSICAL PICTURE
# ============================================================

st.markdown("### 10.19 The Big Physical Picture")

st.markdown(
    """
    The complete process is:

    **1. Construct the double-well potential**

    Two low-potential regions are separated by a finite barrier.

    **2. Solve the Schrödinger equation**

    The Hamiltonian gives the allowed quantum states and energies.

    **3. Obtain $E_1$ and $E_2$**

    The lowest two states are approximately symmetric and
    antisymmetric combinations across the two wells.

    **4. Combine the two states**

    Their superposition creates a state localized mostly in one well.

    **5. Let the system evolve**

    The two eigenstates acquire different phases because they have
    different energies.

    **6. Interference changes the probability distribution**

    Probability gradually becomes concentrated in the opposite well.

    **7. Continue the evolution**

    The probability returns to the original well.

    This produces quantum tunneling oscillations.
    """
)

st.latex(
    r"""
    \boxed{
    \text{Barrier}
    \rightarrow
    \text{Coupling}
    \rightarrow
    \Delta E
    \rightarrow
    \text{Phase evolution}
    \rightarrow
    \text{Tunneling oscillation}
    }
    """
)


# ============================================================
# 10.20 CURRENT SIMULATION SUMMARY
# ============================================================

st.markdown("### 10.20 Current Simulation Summary")

summary_col1, summary_col2 = st.columns(2)

with summary_col1:

    st.write(
        f"**Barrier height:** {V0:.4f}"
    )

    st.write(
        f"**Barrier width:** {barrier_width:.4f}"
    )

    st.write(
        f"**Ground-state energy E₁:** {E1:.6f}"
    )

    st.write(
        f"**First excited energy E₂:** {E2:.6f}"
    )

    st.write(
        f"**Energy splitting ΔE:** {delta_E:.6f}"
    )


with summary_col2:

    st.write(
        f"**Transfer time:** {transfer_time:.6f}"
    )

    st.write(
        f"**Full period:** {full_period:.6f}"
    )

    st.write(
        f"**WKB estimate:** {T_wkb:.6e}"
    )

    st.write(
        f"**Initial left probability:** {initial_PL:.4f}"
    )

    st.write(
        f"**Initial right probability:** {initial_PR:.4f}"
    )


st.markdown(
    """
    ### Key idea

    The particle is **not travelling along a classical trajectory**
    from the left well to the right well.

    Instead, the quantum wavefunction extends into the barrier and
    the superposition of the lowest energy states evolves in time.

    The changing relative phase between those states produces the
    observed transfer of probability between the wells.
    """
)


st.success(
    """
    Changing the sliders above changes the potential or numerical
    resolution, and this entire physics explanation updates automatically.
    """
)


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "Quantum Tunneling & Double-Well Simulator"
)

st.caption(
    "Finite-difference Schrödinger solver | "
    "Dimensionless units: ℏ = 1, m = 1, L = 1"
)