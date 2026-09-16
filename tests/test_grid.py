import numpy as np

from src.grid import create_grid


def test_grid_size():

    x, x_interior, dx = create_grid(
        L=1.0,
        N=500
    )

    assert len(x) == 500
    assert len(x_interior) == 498


def test_grid_spacing():

    x, x_interior, dx = create_grid(
        L=1.0,
        N=500
    )

    expected_dx = 1.0 / 499

    assert np.isclose(dx, expected_dx)


def test_grid_boundaries():

    x, x_interior, dx = create_grid(
        L=1.0,
        N=500
    )

    assert np.isclose(x[0], 0.0)
    assert np.isclose(x[-1], 1.0)