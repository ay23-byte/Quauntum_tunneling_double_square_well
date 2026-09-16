import numpy as np


def construct_hamiltonian(D2, V_interior, hbar=1.0, mass=1.0):
    """
    Construct the Hamiltonian:

        H = -(hbar² / 2m) D² + V
    """

    kinetic = -(hbar**2 / (2 * mass)) * D2

    V_matrix = np.diag(V_interior)

    H = kinetic + V_matrix

    return H