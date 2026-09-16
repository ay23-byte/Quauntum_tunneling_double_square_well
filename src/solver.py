import numpy as np


def solve_schrodinger(H):
    """
    Solve the time-independent Schrödinger equation:

        Hψ = Eψ

    Returns
    -------
    E : ndarray
        Energy eigenvalues.
    psi : ndarray
        Eigenvectors. Each column is an eigenstate.
    """

    E, psi = np.linalg.eigh(H)

    return E, psi