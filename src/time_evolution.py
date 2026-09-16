import numpy as np


def time_evolve(
    psi1,
    psi2,
    E1,
    E2,
    sign,
    norm,
    t,
    hbar=1.0
):
    """
    Time evolution using the two lowest energy eigenstates.

        ψ(t) =
        [ψ1 exp(-iE1t/hbar)
        + sign ψ2 exp(-iE2t/hbar)]
        / (√2 × normalization)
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

    psi_t = psi_t / norm

    return psi_t


def well_probabilities(psi, x):
    """
    Calculate probability on the left and right sides.
    """

    left_mask = x < 0.5
    right_mask = x >= 0.5

    P_left = np.trapezoid(
        np.abs(psi[left_mask])**2,
        x[left_mask]
    )

    P_right = np.trapezoid(
        np.abs(psi[right_mask])**2,
        x[right_mask]
    )

    return P_left, P_right