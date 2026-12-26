# Quantum Tunneling and Double-Well Simulator

A numerical quantum mechanics project studying tunneling between two wells separated by a finite rectangular barrier. It combines finite-difference eigenvalue calculations, localized-state preparation, time evolution and a barrier-height sweep.

## Physical model

In dimensionless units ($\hbar=m=1$), the Hamiltonian is

$$H=-\frac{1}{2}\frac{d^2}{dx^2}+V(x).$$

A symmetric barrier of height $V_0$ occupies $0.45\le x\le0.55$ inside the interval $0\le x\le1$ with zero wavefunction at the outer boundaries. The default [main simulation](main.py) uses 500 grid points and $V_0=200$.

The central finite-difference approximation converts the Schrödinger equation into a Hermitian matrix eigenproblem. The two lowest eigenstates form a localized superposition. For energy splitting $\Delta E=E_2-E_1$, the ideal two-state transfer time is $\pi\hbar/\Delta E$ and the full oscillation period is $2\pi\hbar/\Delta E$.

## Experiments

- Compute energy levels, eigenstates and localized superpositions.
- Track probabilities in the left and right wells during time evolution.
- Sweep barrier heights 20, 50, 100, 150 and 200.
- Compare level splitting and transfer times against the leading exponential WKB tunneling factor.
- Generate visualizations and explore parameters interactively.

## Quick start

Use a Python environment with NumPy 2 or later. From the repository root:

```bash
python -m pip install -r requirements.txt
python -m pytest -q
python main.py
python analysis/barrier_analysis.py
python analysis/wkb_analysis.py
python -m streamlit run app.py
```

The analysis scripts create local results and figure directories when run. Saved numerical outputs are not included in the current repository.

## Source and notebooks

- [src/](src/) — grid, potential, finite-difference operators, Hamiltonian, solver, localization, time evolution and WKB approximation.
- [analysis/](analysis/) — barrier-height and WKB sweeps.
- [notebooks/](notebooks/) — five sequential quantum tunneling experiments.
- [tests/](tests/) — checks for the grid, Hamiltonian and solver.
- [app.py](app.py) — interactive Streamlit app.
- [animate.py](animate.py) — visualization animation.

## Limitations

This is a finite, one-dimensional model. The WKB function evaluates the leading exponential factor in a classically forbidden region, not the exact rectangular-barrier transmission coefficient; its above-barrier return value is a convention rather than a physical transmission prediction. Two-state transfer estimates apply to the prepared superposition and should not be equated with a general scattering transmission probability. Numerical convergence and normalization should be checked before making quantitative conclusions.
