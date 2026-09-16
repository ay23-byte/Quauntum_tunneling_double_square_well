import numpy as np


def second_derivative_matrix(M, dx):
    """
    Construct the finite-difference second derivative matrix.

    d²ψ/dx² ≈
        (ψ[i+1] - 2ψ[i] + ψ[i-1]) / dx²
    """

    D2 = (
        np.diag(-2 * np.ones(M))
        + np.diag(np.ones(M - 1), 1)
        + np.diag(np.ones(M - 1), -1)
    ) / dx**2

    return D2