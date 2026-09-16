import numpy as np

from src.grid import create_grid
from src.potential import double_well_potential
from src.operators import second_derivative_matrix
from src.hamiltonian import construct_hamiltonian
from src.solver import solve_schrodinger


def create_test_hamiltonian():

    x, x_interior, dx = create_grid(
        L=1.0,
        N=100
    )

    M = len(x_interior)

    D2 = second_derivative_matrix(
        M,
        dx
    )

    V = double_well_potential(
        x,
        V0=50.0
    )

    H = construct_hamiltonian(
        D2,
        V[1:-1]
    )

    return H


def test_solver_shapes():

    H = create_test_hamiltonian()

    E, psi = solve_schrodinger(H)

    M = H.shape[0]

    assert E.shape == (M,)
    assert psi.shape == (M, M)


def test_energy_levels_are_sorted():

    H = create_test_hamiltonian()

    E, psi = solve_schrodinger(H)

    assert np.all(np.diff(E) >= 0)


def test_eigenvectors_are_orthogonal():

    H = create_test_hamiltonian()

    E, psi = solve_schrodinger(H)

    identity = psi.T @ psi

    assert np.allclose(
        identity,
        np.eye(len(E)),
        atol=1e-10
    )