import numpy as np


def normalize(state, x):
    """
    Normalize a wavefunction using continuous normalization:

        ∫ |ψ|² dx = 1
    """

    norm = np.sqrt(
        np.trapezoid(np.abs(state)**2, x)
    )

    return state / norm, norm


def create_localized_state(psi1, psi2, x):
    """
    Construct a localized state from the two lowest eigenstates.

    ψ_local ∝ (ψ1 ± ψ2) / √2

    The sign is chosen automatically so that the state
    is localized more strongly on the left side.
    """

    psi_plus_raw = (psi1 + psi2) / np.sqrt(2)
    psi_minus_raw = (psi1 - psi2) / np.sqrt(2)

    psi_plus, norm_plus = normalize(
        psi_plus_raw, x
    )

    psi_minus, norm_minus = normalize(
        psi_minus_raw, x
    )

    left_mask = x < 0.5

    P_plus_left = np.trapezoid(
        np.abs(psi_plus[left_mask])**2,
        x[left_mask]
    )

    P_minus_left = np.trapezoid(
        np.abs(psi_minus[left_mask])**2,
        x[left_mask]
    )

    if P_plus_left > P_minus_left:

        return psi_plus, +1, norm_plus

    else:

        return psi_minus, -1, norm_minus