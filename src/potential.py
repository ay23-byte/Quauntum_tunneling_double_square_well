import numpy as np


def double_well_potential(x, V0=50.0,
                          barrier_left=0.45,
                          barrier_right=0.55):
    """
    Create a symmetric double-well potential.

    V(x) = 0 outside the barrier
    V(x) = V0 inside the barrier
    """

    V = np.zeros_like(x)

    barrier = (
        (x >= barrier_left)
        & (x <= barrier_right)
    )

    V[barrier] = V0

    return V