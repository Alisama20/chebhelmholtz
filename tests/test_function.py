import numpy as np
import pytest

from chebhelmholtz import Function

DOMAIN = [(0, 2), (-1, 0.5), (3, 4)]


def cubic(x, y, z):
    return 1 + x**3 * y - 2 * y**2 * z**3 + 1j * x * z


@pytest.fixture
def function():
    return Function.from_values(cubic(*Function.grid_of(DOMAIN, [5, 4, 6])), DOMAIN)


def test_evaluation_at_scattered_points_and_on_grids(function):
    rng = np.random.default_rng(1)
    x, y, z = (rng.uniform(a, b, (4, 5)) for a, b in DOMAIN)
    np.testing.assert_allclose(function(x, y, z), cubic(x, y, z), rtol=1e-12)
    # The axes in any order, a repeated one, and numbers.
    a, b, c = x[0], y[1], z[2]
    for points in (
        (a[:, None, None], b[:, None], c),
        (a, b[:, None], c[:, None, None]),
        (a, b[:, None], 3.5),
        (a[:, None], 0.0, 3.5),
        (a, b, c),
        (1.0, 0.0, 3.5),
    ):
        result = function(*points)
        assert result.shape == np.broadcast_shapes(*map(np.shape, points))
        np.testing.assert_allclose(result, cubic(*points), rtol=1e-12)


def test_values_and_grid(function):
    np.testing.assert_allclose(function.values, cubic(*function.grid), rtol=1e-13)
    assert [(x.min(), x.max()) for x in function.grid] == [tuple(map(float, d)) for d in DOMAIN]


def test_derivatives(function):
    x, y, z = 0.3, -0.2, 3.9
    expected = {
        (0, 1): 3 * x**2 * y + 1j * z,
        (0, 2): 6 * x * y,
        (1, 1): x**3 - 4 * y * z**3,
        (2, 3): -12 * y**2,
    }
    for (axis, order), value in expected.items():
        assert complex(function.derivative(axis, order)(x, y, z)) == pytest.approx(value, rel=1e-10)


def test_integral(function):
    nodes, weights = np.polynomial.legendre.leggauss(4)
    axes = [((a + b) / 2 + (b - a) / 2 * nodes, (b - a) / 2 * weights) for a, b in DOMAIN]
    values = cubic(*np.meshgrid(*(x for x, _ in axes), indexing="ij"))
    expected = np.einsum("ijk,i,j,k", values, *(w for _, w in axes))
    assert function.integral() == pytest.approx(expected, rel=1e-13)


def test_the_tail_estimates_the_error():
    points = np.linspace(-1, 1, 201)
    for degree in (6, 10, 14):
        x = Function.grid_of([(-1, 1)], [degree])[0]
        function = Function.from_values(np.exp(3 * x), [(-1, 1)])
        error = np.abs(function(points) - np.exp(3 * points)).max() / np.exp(3)
        assert error < function.tail < 500 * error
    assert Function(np.zeros((3, 3)), [(0, 1)] * 2).tail == 0


def test_bad_input_is_rejected(function):
    with pytest.raises(ValueError, match="3 coordinates"):
        function(1.0)
    with pytest.raises(ValueError, match="between 0 and 2 along axis 0"):
        function(2.1, 0.0, 3.5)
    with pytest.raises(ValueError, match="1 axes of coefficients and 2 in the domain"):
        Function([1.0, 2.0], [(0, 1), (0, 1)])


@pytest.mark.parametrize("factor", [1.0, 1 + 2j])
def test_periodic_axis(factor):
    def f(x, y):
        return factor * (y + np.cos(np.pi * x) - 2 * y**2 * np.sin(3 * np.pi * x))

    domain, periodic = [(1, 3), (0, 1)], [True, False]
    x, y = Function.grid_of(domain, [6, 4], periodic)
    np.testing.assert_allclose(x.ravel(), 1 + 2 * np.arange(7) / 7)
    u = Function.from_values(f(x, y), domain, periodic)
    np.testing.assert_allclose(u.values, f(x, y), atol=1e-14)
    np.testing.assert_allclose(u.grid[0], x)
    points = np.random.default_rng(3).uniform([-5, 0], [5, 1], (30, 2)).T
    np.testing.assert_allclose(u(*points), f(*points), atol=1e-13)

    slope = u.derivative(0)
    p, q = points
    exact = -np.pi * np.sin(np.pi * p) - 6 * np.pi * q**2 * np.cos(3 * np.pi * p)
    np.testing.assert_allclose(slope(p, q), factor * exact, atol=1e-12)
    np.testing.assert_allclose(u.derivative(0, 2)(p, q), slope.derivative(0)(p, q), atol=1e-12)
    np.testing.assert_allclose(
        u.derivative(1).derivative(1)(p, q).imag,
        -4 * factor.imag * np.sin(3 * np.pi * p),
        atol=1e-12,
    )
    assert u.integral() == pytest.approx(factor, abs=1e-13)


def test_wrong_periodic_axes():
    with pytest.raises(ValueError, match="odd number of points"):
        Function.from_values(np.ones(4), [(0, 1)], [True])
    with pytest.raises(ValueError, match="odd number of coefficients"):
        Function(np.ones(4), [(0, 1)], [True])
    with pytest.raises(ValueError, match="one value per axis"):
        Function(np.ones(5), [(0, 1)], [True, False])
    with pytest.raises(ValueError, match="must be finite"):
        Function(np.ones(5), [(0, 1)], [True])(np.nan)
