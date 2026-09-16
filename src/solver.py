import numpy as np


def normalize_wavefunction(psi, x):
    """
    Normalize a wavefunction using continuous-space normalization:

        integral |psi(x)|^2 dx = 1
    """

    norm = np.sqrt(
        np.trapezoid(np.abs(psi) ** 2, x)
    )

    if norm == 0:
        raise ValueError("Cannot normalize a zero wavefunction.")

    return psi / norm


def solve_schrodinger(H, x=None):
    """
    Solve the time-independent Schrödinger equation.

    H psi = E psi

    Parameters
    ----------
    H : ndarray
        Hamiltonian matrix.

    x : ndarray, optional
        Spatial grid. If supplied, eigenvectors are normalized
        using continuous normalization.

    Returns
    -------
    E : ndarray
        Eigenvalues.

    psi : ndarray
        Eigenvectors stored column-wise.
    """

    # Solve Hermitian eigenvalue problem
    E, psi = np.linalg.eigh(H)

    # Continuous normalization
    if x is not None:

        for n in range(psi.shape[1]):

            psi[:, n] = normalize_wavefunction(
                psi[:, n],
                x
            )

    return E, psi