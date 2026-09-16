import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.animation import FuncAnimation
import imageio_ffmpeg

from src.grid import create_grid
from src.potential import double_well_potential
from src.operators import second_derivative_matrix
from src.hamiltonian import construct_hamiltonian
from src.solver import solve_schrodinger
from src.localization import create_localized_state
from src.time_evolution import time_evolve, well_probabilities


# ============================================================
# 1. Simulation parameters
# ============================================================

L = 1.0
N = 500

V0 = 200.0

barrier_left = 0.45
barrier_right = 0.55


# ============================================================
# 2. Create spatial grid
# ============================================================

x, x_interior, dx = create_grid(
    L=L,
    N=N
)

print("Grid points:", N)
print("dx =", dx)


# ============================================================
# 3. Create double-well potential
# ============================================================

V = double_well_potential(
    x,
    V0=V0,
    barrier_left=barrier_left,
    barrier_right=barrier_right
)


# ============================================================
# 4. Construct second derivative matrix
# ============================================================

M = len(x_interior)

D2 = second_derivative_matrix(
    M,
    dx
)


# ============================================================
# 5. Construct Hamiltonian
# ============================================================

V_interior = V[1:-1]

H = construct_hamiltonian(
    D2,
    V_interior
)

print("Hamiltonian shape:", H.shape)


# ============================================================
# 6. Solve Schrödinger equation
# ============================================================

E, psi = solve_schrodinger(H)

E1 = E[0]
E2 = E[1]


print("\nLowest energy levels:")

for n in range(6):
    print(
        f"E{n + 1} = {E[n]:.8f}"
    )


# ============================================================
# 7. Energy splitting
# ============================================================

delta_E = E2 - E1

print("\nEnergy splitting:")
print(f"ΔE = {delta_E:.8f}")


# ============================================================
# 8. Tunneling time
# ============================================================

transfer_time = np.pi / delta_E
full_period = 2 * np.pi / delta_E

print("\nTunneling dynamics:")
print(
    f"Transfer time = {transfer_time:.8f}"
)

print(
    f"Full oscillation period = {full_period:.8f}"
)


# ============================================================
# 9. Construct localized state
# ============================================================

psi1 = psi[:, 0]
psi2 = psi[:, 1]

psi_left, sign, norm_left = create_localized_state(
    psi1,
    psi2,
    x_interior
)

print("\nLocalized state:")
print(f"Sign = {sign}")

normalization = np.trapezoid(
    np.abs(psi_left) ** 2,
    x_interior
)

print(
    f"Normalization = {normalization:.12f}"
)


# ============================================================
# 10. Time settings
# ============================================================

t_max = full_period

num_frames = 200

times = np.linspace(
    0,
    t_max,
    num_frames
)


# ============================================================
# 11. Create figure
# ============================================================

fig, ax = plt.subplots(
    figsize=(10, 6)
)


# ============================================================
# 12. Plot potential
# ============================================================

# Only for visualization.
# The actual potential used in the Hamiltonian is unchanged.

potential_scale = 0.05

potential_line = ax.plot(
    x,
    V * potential_scale,
    label="Potential"
)[0]


# ============================================================
# 13. Initial wavefunction
# ============================================================

wavefunction_line = ax.plot(
    x_interior,
    np.real(psi_left),
    linewidth=2,
    label="Wavefunction"
)[0]


# ============================================================
# 14. Initial probability density
# ============================================================

probability_density = np.abs(psi_left) ** 2

probability_line = ax.plot(
    x_interior,
    probability_density,
    linestyle="--",
    label="Probability density"
)[0]


# ============================================================
# 15. Axis settings
# ============================================================

ax.set_xlim(
    0,
    L
)

ax.set_ylim(
    -2.0,
    2.0
)

ax.set_xlabel(
    "Position x"
)

ax.set_ylabel(
    "Wavefunction / Potential"
)

ax.set_title(
    "Quantum Tunneling in a Double-Well Potential"
)

ax.grid()

ax.legend()


# ============================================================
# 16. Time information
# ============================================================

time_text = ax.text(
    0.02,
    0.95,
    "",
    transform=ax.transAxes,
    fontsize=12,
    verticalalignment="top"
)


# ============================================================
# 17. Probability information
# ============================================================

probability_text = ax.text(
    0.02,
    0.88,
    "",
    transform=ax.transAxes,
    fontsize=12,
    verticalalignment="top"
)


# ============================================================
# 18. Animation update function
# ============================================================

def update(frame):

    # Current time
    t = times[frame]

    # Time-dependent wavefunction
    psi_t = time_evolve(
        psi1,
        psi2,
        E1,
        E2,
        sign,
        norm_left,
        t
    )

    # Probability density
    probability_density = (
        np.abs(psi_t) ** 2
    )

    # Probability in each well
    P_left, P_right = well_probabilities(
        psi_t,
        x_interior
    )

    # Update wavefunction
    wavefunction_line.set_ydata(
        np.real(psi_t)
    )

    # Update probability density
    probability_line.set_ydata(
        probability_density
    )

    # Update time
    time_text.set_text(
        f"Time = {t:.3f}"
    )

    # Update probabilities
    probability_text.set_text(
        f"P(left) = {P_left:.3f}    "
        f"P(right) = {P_right:.3f}"
    )

    return (
        wavefunction_line,
        probability_line,
        time_text,
        probability_text
    )


# ============================================================
# 19. Create animation
# ============================================================

animation = FuncAnimation(
    fig,
    update,
    frames=num_frames,
    interval=30,
    blit=False
)


# ============================================================
# 20. Configure FFmpeg
# ============================================================

ffmpeg_path = imageio_ffmpeg.get_ffmpeg_exe()

mpl.rcParams[
    "animation.ffmpeg_path"
] = ffmpeg_path

print("\nFFmpeg:")
print(ffmpeg_path)


# ============================================================
# 21. Save animation
# ============================================================

output_file = (
    "animations/quantum_tunneling.mp4"
)

print("\nSaving animation...")

animation.save(
    output_file,
    writer="ffmpeg",
    fps=30
)

print(
    "\nAnimation successfully saved:"
)

print(
    output_file
)


# ============================================================
# 22. Display animation
# ============================================================

plt.show()