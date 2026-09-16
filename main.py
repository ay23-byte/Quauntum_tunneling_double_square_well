import numpy as np
import matplotlib.pyplot as plt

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

print("\nLowest energy levels:")

for n in range(6):
    print(
        f"E{n + 1} = {E[n]:.8f}"
    )


# ============================================================
# 7. Energy splitting
# ============================================================

E1 = E[0]
E2 = E[1]

delta_E = E2 - E1

print("\nEnergy splitting:")
print("ΔE =", delta_E)


# ============================================================
# 8. Tunneling transfer time
# ============================================================

transfer_time = np.pi / delta_E

full_period = 2 * np.pi / delta_E

print("\nTunneling dynamics:")
print("Transfer time =", transfer_time)
print("Full oscillation period =", full_period)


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
print("Sign =", sign)

print(
    "Normalization =",
    np.trapezoid(
        np.abs(psi_left)**2,
        x_interior
    )
)


# ============================================================
# 10. Plot potential
# ============================================================

plt.figure(figsize=(8, 5))

plt.plot(
    x,
    V,
    label="Double-well potential"
)

plt.xlabel("x")
plt.ylabel("V(x)")
plt.title("Double-Well Potential")

plt.legend()
plt.grid()

plt.tight_layout()
plt.show()


# ============================================================
# 11. Plot first two eigenstates
# ============================================================

plt.figure(figsize=(8, 5))

plt.plot(
    x_interior,
    psi1,
    label="Ground state"
)

plt.plot(
    x_interior,
    psi2,
    label="First excited state"
)

plt.xlabel("x")
plt.ylabel("ψ(x)")
plt.title("Lowest Two Energy Eigenstates")

plt.legend()
plt.grid()

plt.tight_layout()
plt.show()


# ============================================================
# 12. Plot localized state
# ============================================================

plt.figure(figsize=(8, 5))

plt.plot(
    x_interior,
    psi_left,
    label="Localized state"
)

plt.xlabel("x")
plt.ylabel("ψ(x)")
plt.title("Initial Localized State")

plt.legend()
plt.grid()

plt.tight_layout()
plt.show()


# ============================================================
# 13. Check tunneling at different times
# ============================================================

times = np.linspace(
    0,
    full_period,
    6
)

print("\nTunneling probabilities:")

for t in times:

    psi_t = time_evolve(
        psi1,
        psi2,
        E1,
        E2,
        sign,
        norm_left,
        t
    )

    P_left, P_right = well_probabilities(
        psi_t,
        x_interior
    )

    print(
        f"t = {t:.4f} | "
        f"P(left) = {P_left:.4f} | "
        f"P(right) = {P_right:.4f}"
    )