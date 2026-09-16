# Quantum Tunneling and Double-Well Simulator

A numerical quantum-mechanics project that studies quantum tunneling in a one-dimensional symmetric double-well potential.

The project solves the time-independent Schrödinger equation using the finite-difference method, constructs localized states from the two lowest energy eigenstates, simulates tunneling dynamics, investigates barrier-height dependence, and compares numerical results with the WKB approximation.

---

## 1. Project Overview

Quantum tunneling is a fundamental quantum phenomenon in which a particle has a non-zero probability of passing through a classically forbidden potential barrier.

In a symmetric double-well potential, the two lowest energy eigenstates form nearly degenerate pairs. A localized state can be constructed from these states, and its probability oscillates between the two wells.

This project numerically investigates:

- The energy spectrum of a double-well potential
- Ground and first excited states
- Localized quantum states
- Quantum tunneling dynamics
- Energy-level splitting
- Tunneling transfer time
- Dependence of tunneling on barrier height
- WKB tunneling probability
- Numerical versus WKB behavior

---

# 2. Physical Model

We consider a one-dimensional system described by the time-independent Schrödinger equation

\[
\hat{H}\psi(x)=E\psi(x)
\]

with Hamiltonian

\[
\hat{H}
=
-\frac{\hbar^2}{2m}
\frac{d^2}{dx^2}
+
V(x).
\]

For this project, dimensionless units are used:

\[
\hbar=1,
\qquad
m=1.
\]

Therefore,

\[
\hat{H}
=
-\frac{1}{2}
\frac{d^2}{dx^2}
+
V(x).
\]

---

# 3. Double-Well Potential

The potential consists of two wells separated by a finite rectangular barrier.

\[
V(x)=
\begin{cases}
V_0, & 0.45\leq x\leq0.55\\
0, & \text{otherwise}.
\end{cases}
\]

The barrier width is therefore

\[
a=0.55-0.45=0.10.
\]

The potential is represented numerically on a one-dimensional grid.

---

# 4. Numerical Method

## Spatial Grid

The domain is

\[
0\leq x\leq1.
\]

The default simulation uses

```text
N = 500
L = 1.0