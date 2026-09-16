import numpy as np


def wkb_transmission(
    V0,
    E,
    barrier_width=0.1,
    mass=1.0,
    hbar=1.0
):
    """
    WKB tunneling probability for a rectangular barrier.

        T ≈ exp(-2κa)

    where

        κ = sqrt(2m(V0-E)) / hbar
    """

    if E >= V0:
        return 1.0

    kappa = np.sqrt(
        2 * mass * (V0 - E)
    ) / hbar

    T = np.exp(
        -2 * kappa * barrier_width
    )

    return T