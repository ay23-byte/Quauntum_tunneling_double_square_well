import numpy as np

from src.grid import create_grid
from src.potential import double_well_potential
from src.operators import second_derivative_matrix
from src.hamiltonian import construct_hamiltonian


def test_hamiltonian_shape():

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

    assert H.shape == (M, M)


def test_hamiltonian_is_symmetric():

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

    assert np.allclose(H, H.T)