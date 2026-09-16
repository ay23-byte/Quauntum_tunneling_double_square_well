import numpy as np


def create_grid(L=1.0, N=500):
    """
    Create a 1D spatial grid.

    Parameters
    ----------
    L : float
        Length of the system.
    N : int
        Number of grid points.

    Returns
    -------
    x : ndarray
        Full spatial grid.
    x_interior : ndarray
        Grid excluding boundary points.
    dx : float
        Grid spacing.
    """

    x = np.linspace(0, L, N)
    dx = x[1] - x[0]

    x_interior = x[1:-1]

    return x, x_interior, dx