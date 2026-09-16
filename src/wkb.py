import numpy as np


def wkb_transmission(
    V0,
    E,
    barrier_width=0.1,
    mass=1.0,
    hbar=1.0
):
    """
    Leading exponential WKB tunneling estimate.

        T ~ exp(-2 kappa a)

    where

        kappa = sqrt(2m(V0-E)) / hbar

    This is the exponential WKB factor, not the exact
    rectangular-barrier transmission coefficient.
    """

    # If particle energy is above the barrier,
    # the classically forbidden WKB expression does not apply.
    if E >= V0:
        return 1.0

    kappa = np.sqrt(
        2 * mass * (V0 - E)
    ) / hbar

    exponent = (
        -2
        * kappa
        * barrier_width
    )

    T = np.exp(exponent)

    return T