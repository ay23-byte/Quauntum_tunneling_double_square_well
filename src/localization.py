import numpy as np


def normalize(state, x):
    """
    Normalize a continuous wavefunction:

        integral |psi(x)|^2 dx = 1
    """

    norm = np.sqrt(
        np.trapezoid(np.abs(state) ** 2, x)
    )

    if norm == 0:
        raise ValueError("Cannot normalize a zero state.")

    return state / norm, norm


def create_localized_states(psi1, psi2, x):
    """
    Construct left- and right-localized states from
    the two lowest energy eigenstates.

    For a symmetric double well:

        psi_L ~ (psi1 + psi2) / sqrt(2)
        psi_R ~ (psi1 - psi2) / sqrt(2)

    Numerical eigenvectors can have arbitrary overall signs,
    so the probability distribution is used to determine
    which combination is left- and right-localized.
    """

    # Two possible combinations
    state_plus_raw = (
        psi1 + psi2
    ) / np.sqrt(2)

    state_minus_raw = (
        psi1 - psi2
    ) / np.sqrt(2)

    # Normalize both states
    state_plus, norm_plus = normalize(
        state_plus_raw,
        x
    )

    state_minus, norm_minus = normalize(
        state_minus_raw,
        x
    )

    # Divide the well at the center
    left_mask = x < 0.5
    right_mask = x >= 0.5

    # Probability of + combination
    P_plus_left = np.trapezoid(
        np.abs(state_plus[left_mask]) ** 2,
        x[left_mask]
    )

    P_plus_right = np.trapezoid(
        np.abs(state_plus[right_mask]) ** 2,
        x[right_mask]
    )

    # Probability of - combination
    P_minus_left = np.trapezoid(
        np.abs(state_minus[left_mask]) ** 2,
        x[left_mask]
    )

    P_minus_right = np.trapezoid(
        np.abs(state_minus[right_mask]) ** 2,
        x[right_mask]
    )

    # Determine which combination is left-localized
    if P_plus_left > P_plus_right:

        left_state = state_plus
        right_state = state_minus

        left_sign = +1
        right_sign = -1

    else:

        left_state = state_minus
        right_state = state_plus

        left_sign = -1
        right_sign = +1

    return {
        "left_state": left_state,
        "right_state": right_state,
        "left_sign": left_sign,
        "right_sign": right_sign,
        "P_plus_left": P_plus_left,
        "P_plus_right": P_plus_right,
        "P_minus_left": P_minus_left,
        "P_minus_right": P_minus_right,
        "norm_plus": norm_plus,
        "norm_minus": norm_minus,
    }


def create_localized_state(psi1, psi2, x):
    """
    Backward-compatible function.

    Returns the left-localized state.
    """

    states = create_localized_states(
        psi1,
        psi2,
        x
    )

    return (
        states["left_state"],
        states["left_sign"],
        1.0
    )