import numpy as np
import pytest
from scipy.special import i0, ive, jn_zeros, jnp_zeros, jv

from chebhelmholtz import Cylinder, Disc, DiscFunction, Robin


def points(count, radius, axis=(0, 1)):
    random = np.random.default_rng(2)
    r, angle = radius * np.sqrt(random.uniform(size=count)), random.uniform(0, 7, count)
    return r * np.cos(angle), r * np.sin(angle), random.uniform(*axis, count)


@pytest.mark.parametrize("degree", [9, 32])
def test_function_in_a_disc(degree):
    def f(x, y):
        return x**5 - 3 * x * y**3 + 2j * y**2 + 1

    x, y = DiscFunction.grid_of(2.0, degree)
    u = DiscFunction.from_values(f(x, y), 2.0)
    np.testing.assert_allclose(u.grid, (x, y))
    np.testing.assert_allclose(u.values, f(x, y), atol=1e-12)
    p, q, _ = points(40, 2.0)
    np.testing.assert_allclose(u(p, q), f(p, q), atol=1e-11)
    np.testing.assert_allclose(u.derivative(0)(p, q), 5 * p**4 - 3 * q**3, atol=1e-10)
    np.testing.assert_allclose(u.derivative(1)(p, q), -9 * p * q**2 + 4j * q, atol=1e-10)
    # The mean of y**2 is a quarter of the square of the radius.
    assert u.integral() == pytest.approx(4 * np.pi * (1 + 2j), abs=1e-12)
    assert u.tail < 1e-13


@pytest.mark.parametrize("periodic", [False, True])
def test_function_in_a_cylinder(periodic):
    def wave(z):
        return np.sin(2 * np.pi * z) if periodic else z**3

    axis = (0.0, 1.0)
    x, y, z = DiscFunction.grid_of(0.5, 6, axis, 8, periodic)
    u = DiscFunction.from_values((x**2 - y) * wave(z) + 1, 0.5, axis, periodic)
    for a, b in zip(u.grid, (x, y, z), strict=True):
        np.testing.assert_allclose(a, b)
    np.testing.assert_allclose(u.values, (x**2 - y) * wave(z) + 1, atol=1e-14)
    p, q, s = points(30, 0.5)
    slope = 2 * np.pi * np.cos(2 * np.pi * s) if periodic else 3 * s**2
    np.testing.assert_allclose(u(p, q, s), (p**2 - q) * wave(s) + 1, atol=1e-13)
    np.testing.assert_allclose(u.derivative(0)(p, q, s), 2 * p * wave(s), atol=1e-13)
    np.testing.assert_allclose(u.derivative(2)(p, q, s), (p**2 - q) * slope, atol=1e-12)
    mean = 0 if periodic else 1 / 4
    assert u.integral() == pytest.approx(np.pi / 4 * (1 + mean / 16), abs=1e-14)


@pytest.mark.parametrize("degree", [40, 41, 160])
def test_modes_of_a_disc_are_zeros_of_bessel_functions(degree):
    drum = Disc(2.0, degree).modes(30)[0]
    exact = np.concatenate([np.repeat(jn_zeros(m, 8), 2 if m else 1) for m in range(20)])
    np.testing.assert_allclose(drum, np.sort(exact / 2)[:30] ** 2, rtol=1e-12)
    free = Disc(2.0, degree, "neumann").modes(30)[0]
    exact = np.concatenate([np.repeat(jnp_zeros(m, 8), 2 if m else 1) for m in range(20)])
    exact = np.append(0, np.sort(exact))[:30]
    np.testing.assert_allclose(free, (exact / 2) ** 2, rtol=1e-12, atol=1e-13)


def test_modes_have_the_shape_of_bessel_functions():
    _, modes = Disc(1.0, 40).modes(6)
    x, y, _ = points(20, 1.0)
    zero = jn_zeros(0, 2)[1]
    norm = np.sqrt(np.pi) * np.abs(jv(1, zero))
    np.testing.assert_allclose(
        np.abs(modes[5](x, y)), np.abs(jv(0, zero * np.hypot(x, y))) / norm, atol=1e-12
    )
    for k, mode in enumerate(modes):
        for other in modes[: k + 1]:
            product = DiscFunction.from_values(mode.values * other.values, 1.0)
            assert product.integral() == pytest.approx(float(mode is other), abs=1e-12)


@pytest.mark.parametrize("coefficient", [-2.0, 0.7])
def test_robin_modes_of_a_disc(coefficient):
    levels, modes = Disc(1.5, 30, Robin(coefficient)).modes(4)
    x, y = 1.5 * np.cos([0.3, 2.0]), 1.5 * np.sin([0.3, 2.0])
    for level, mode in zip(levels, modes, strict=True):
        outwards = (x * mode.derivative(0)(x, y) + y * mode.derivative(1)(x, y)) / 1.5
        np.testing.assert_allclose(outwards, -coefficient * mode(x, y), atol=1e-10)
        curvature = mode.derivative(0).derivative(0)(0.3, 0.2) + mode.derivative(1).derivative(1)(
            0.3, 0.2
        )
        assert -curvature == pytest.approx(level * mode(0.3, 0.2), abs=1e-9)


@pytest.mark.parametrize("boundary", ["dirichlet", "neumann", Robin(1.3)])
@pytest.mark.parametrize("shift", [0.5, -20.0, 3 + 4j])
def test_every_side_of_a_disc(boundary, shift):
    def exact(x, y):
        return np.exp(x) * np.cos(2 * y)

    def data(x, y):
        slope = (x * exact(x, y) - 2 * y * np.exp(x) * np.sin(2 * y)) / 1.2
        if isinstance(boundary, Robin):
            return slope + 1.3 * exact(x, y)
        return slope if boundary == "neumann" else exact(x, y)

    solution = Disc(1.2, 30, boundary).solve(lambda x, y: (3 + shift) * exact(x, y), shift, data)
    x, y, _ = points(40, 1.2)
    np.testing.assert_allclose(solution(x, y), exact(x, y), atol=1e-11)


@pytest.mark.parametrize("periodic", [False, True])
@pytest.mark.parametrize("round_side", ["dirichlet", "neumann"])
def test_every_side_of_a_cylinder(round_side, periodic):
    def exact(x, y, z):
        return np.exp(x) * np.cos(2 * y) * np.exp(np.sin(2 * np.pi * z) if periodic else z)

    def source(x, y, z):
        phase = 2 * np.pi * z
        curvature = 4 * np.pi**2 * (np.cos(phase) ** 2 - np.sin(phase)) if periodic else 1
        return (3 - curvature + 2) * exact(x, y, z)

    def side(x, y, z):
        if round_side == "dirichlet":
            return exact(x, y, z)
        return x * exact(x, y, z) - 2 * y * np.tan(2 * y) * exact(x, y, z)

    ends = "periodic" if periodic else ("dirichlet", Robin(2.0))
    can = Cylinder(1.0, (0, 1), (26, 40 if periodic else 14), [round_side, ends])
    data = [side, 0.0 if periodic else (exact, lambda x, y, z: 3 * exact(x, y, z))]
    solution = can.solve(source, 2.0, data)
    p = points(40, 1.0)
    np.testing.assert_allclose(solution(*p), exact(*p), atol=1e-11)


def test_modes_of_a_cylinder():
    levels, modes = Cylinder(0.5, (0, 2), (30, 16), ["dirichlet", "neumann"]).modes(6)
    exact = [(z / 0.5) ** 2 + (np.pi * n / 2) ** 2 for z in jn_zeros(0, 3) for n in range(8)]
    exact += 2 * [(z / 0.5) ** 2 + (np.pi * n / 2) ** 2 for z in jn_zeros(1, 3) for n in range(8)]
    np.testing.assert_allclose(levels, np.sort(exact)[:6], rtol=1e-12)
    square = DiscFunction.from_values(modes[1].values ** 2, 0.5, (0, 2))
    assert square.integral() == pytest.approx(1, abs=1e-12)


def test_field_of_a_hot_ring():
    # The series of Bessel functions for a cylinder with a value of the side that changes.
    k = 3 * np.pi
    can = Cylinder(1.0, (0, 1), (40, 40))
    solution = can.solve(boundary=[lambda x, y, z: np.sin(k * z), 0.0])
    x, y, z = points(30, 1.0)
    np.testing.assert_allclose(
        solution(x, y, z), i0(k * np.hypot(x, y)) / i0(k) * np.sin(k * z), atol=1e-12
    )


def test_a_thin_layer_next_to_the_side():
    r = np.linspace(0, 1, 60)
    solution = Disc(1.0, 100).solve(shift=1e4, boundary=1.0)
    np.testing.assert_allclose(
        solution(r, 0), ive(0, 100 * r) / ive(0, 100) * np.exp(100 * (r - 1)), atol=1e-11
    )


def test_a_free_disc_needs_a_balanced_source():
    disc = Disc(1.0, 12, "neumann")
    solution = disc.solve(-4.0, boundary=2.0)
    np.testing.assert_allclose(solution(0.6, 0.8) - solution(0.0, 0.0), 1, atol=1e-13)
    assert solution.integral() == pytest.approx(0, abs=1e-14)
    with pytest.raises(ValueError, match="there is no solution"):
        disc.solve(1.0)


def test_wrong_input():
    with pytest.raises(ValueError, match="radius must be positive"):
        Disc(0.0, 8)
    with pytest.raises(ValueError, match="degree must be 2"):
        Disc(1.0, 1)
    with pytest.raises(ValueError, match="the side is"):
        Disc(1.0, 8, "periodic")
    with pytest.raises(ValueError, match="there are"):
        Disc(1.0, 4).modes(100)
    with pytest.raises(ValueError, match="one condition"):
        Cylinder(1.0, (0, 1), 8, [("dirichlet", "neumann"), "dirichlet"])
    with pytest.raises(ValueError, match="no data at its ends"):
        Cylinder(1.0, (0, 1), 8, ["dirichlet", "periodic"]).solve(boundary=[0.0, 1.0])
    u = Disc(1.0, 8).solve(1.0)
    with pytest.raises(ValueError, match="inside the radius"):
        u(1.0, 1.0)
    with pytest.raises(ValueError, match="2 coordinates"):
        u(0.0)
    with pytest.raises(ValueError, match="no axis 2"):
        u.derivative(2)
    with pytest.raises(ValueError, match="the coefficients have shape"):
        DiscFunction(np.ones((4, 2, 4)), 1.0)
    with pytest.raises(ValueError, match="the values have shape"):
        DiscFunction.from_values(np.ones((4, 4)), 1.0)


def test_the_series_of_a_can_with_a_hot_bottom():
    # The value jumps at the edge of the bottom, so the error falls with a power.
    zeros = jn_zeros(0, 40)
    exact = np.sum(2 / (zeros * jv(1, zeros)) * np.sinh(zeros / 2) / np.sinh(zeros))
    errors, tails = [], []
    for degree in (20, 40, 80):
        solution = Cylinder(1.0, (0, 1), degree).solve(boundary=[0.0, (1.0, 0.0)])
        errors.append(abs(float(solution(0, 0, 0.5)) - exact))
        tails.append(solution.tail)
    assert errors[0] < 1e-3
    assert errors[2] < errors[1] / 3 < errors[0] / 9
    assert errors[2] < tails[2] < tails[0]
