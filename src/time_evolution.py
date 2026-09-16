import numpy as np


def time_evolve(
    psi1,
    psi2,
    E1,
    E2,
    sign,
    t,
    hbar=1.0
):
    """
    Time evolution of a localized state constructed from
    the two lowest energy eigenstates.

        psi(t) =
        [psi1 exp(-i E1 t / hbar)
         + sign psi2 exp(-i E2 t / hbar)] / sqrt(2)

    Parameters
    ----------
    psi1, psi2 : ndarray
        First two normalized eigenstates.

    E1, E2 : float
        Corresponding energies.

    sign : int
        +1 or -1 depending on the localized state.

    t : float
        Time.

    hbar : float
        Reduced Planck constant.
    """

    phase1 = np.exp(
        -1j * E1 * t / hbar
    )

    phase2 = np.exp(
        -1j * E2 * t / hbar
    )

    psi_t = (
        psi1 * phase1
        + sign * psi2 * phase2
    ) / np.sqrt(2)

    return psi_t


def probability_regions(
    psi,
    x,
    barrier_left,
    barrier_right
):
    """
    Calculate probability in three physically meaningful regions:

        P_left
        P_barrier
        P_right

    such that approximately:

        P_left + P_barrier + P_right = 1
    """

    left_mask = x < barrier_left

    barrier_mask = (
        (x >= barrier_left)
        &
        (x <= barrier_right)
    )

    right_mask = x > barrier_right

    P_left = np.trapezoid(
        np.abs(psi[left_mask]) ** 2,
        x[left_mask]
    )

    P_barrier = np.trapezoid(
        np.abs(psi[barrier_mask]) ** 2,
        x[barrier_mask]
    )

    P_right = np.trapezoid(
        np.abs(psi[right_mask]) ** 2,
        x[right_mask]
    )

    return P_left, P_barrier, P_right


def well_probabilities(
    psi,
    x,
    barrier_left=0.45,
    barrier_right=0.55
):
    """
    Backward-compatible function.

    Returns only the left and right well probabilities.
    """

    P_left, P_barrier, P_right = probability_regions(
        psi,
        x,
        barrier_left,
        barrier_right
    )

    return P_left, P_right