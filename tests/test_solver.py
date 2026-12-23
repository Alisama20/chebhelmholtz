from itertools import product

import numpy as np
import pytest
from scipy.linalg import solve
from scipy.optimize import brentq

from chebhelmholtz import Function, Helmholtz, Robin

ENDS = ["dirichlet", "neumann", Robin(1.5)]


def exponential(solver, k, shift):
    """Error for u = exp(k x), with its source and its data at the sides."""
    k = np.asarray(k)

    def u(*x):
        return np.exp(sum(a * b for a, b in zip(k, x, strict=True)))

    def side(axis, end):
        condition = solver.boundaries[axis][end]
        factor = {"dirichlet": 1.0}.get(condition)
        if factor is None:
            factor = (k[axis] if end else -k[axis]) + getattr(condition, "coefficient", 0)
        return lambda *x: factor * u(*x)

    solution = solver.solve(
        lambda *x: (shift - np.sum(k**2)) * u(*x),
        shift,
        [(side(axis, 0), side(axis, 1)) for axis in range(len(k))],
    )
    exact = u(*solver.grid)
    return np.abs(solution.values - exact).max() / np.abs(exact).max()


@pytest.mark.parametrize("ends", list(product(ENDS, ENDS)))
def test_every_pair_of_conditions_in_one_dimension(ends):
    solver = Helmholtz((1, 3), 30, [ends])
    assert exponential(solver, [3j], 2.0) < 1e-13
    assert exponential(solver, [1.2], 0.7) < 1e-13


@pytest.mark.parametrize(
    ("domain", "boundaries", "k", "shift"),
    [
        ([(0, 1), (-1, 2)], [("dirichlet", "neumann"), (Robin(2), "dirichlet")], [2j, 1], 5),
        ([(0, 1), (-1, 2)], "dirichlet", [2j, 1], -30),
        ([(0, 1), (-1, 2)], "neumann", [2j, 1], 3 + 2j),
        ([(0, 1), (0, 2), (1, 2)], [ENDS[:2], ENDS[1:], ENDS[::2]], [1, 2j, -1], 1),
        ([(0, 1), (0, 2), (1, 2)], "dirichlet", [1, 2j, -1], 0),
        ([(0, 1)] * 4, ["dirichlet", "neumann", Robin(1), "dirichlet"], [1, 1j, -1, 0.5], 1),
    ],
)
def test_boxes_in_more_dimensions(domain, boundaries, k, shift):
    solver = Helmholtz(domain, 12 if len(domain) == 4 else 24, boundaries)
    assert exponential(solver, k, shift) < 1e-12


def test_a_pair_of_conditions_is_enough_in_one_dimension():
    solution = Helmholtz((0, 2), 4, ("dirichlet", "neumann")).solve(boundary=(1, 3))
    np.testing.assert_allclose(solution([0, 1, 2]), [1, 4, 7], atol=1e-13)


def test_a_high_degree_does_not_lose_digits():
    # Thirty waves across the interval. The shift is as large as the eigenvalue, so
    # that the problem does not amplify the rounding of the source.
    k = 60 * np.pi
    for degree in (150, 400):
        for ends in ("dirichlet", "neumann"):
            assert exponential(Helmholtz((0, 1), degree, ends), [1j * k], k**2) < 5e-12


def manufactured(x, y):
    return (1 - x**2) * (1 - y**2) * np.exp(-x - y)


def source(x, y, k):
    first = (1 - y**2) * (x**2 - 4 * x + 1) + (1 - x**2) * (y**2 - 4 * y + 1)
    return np.exp(-x - y) * (first + k**2 * (1 - x**2) * (1 - y**2))


def test_the_error_falls_faster_than_any_power():
    errors = []
    for degree in (4, 8, 16):
        solver = Helmholtz([(-1, 1)] * 2, degree)
        solution = solver.solve(lambda x, y: source(x, y, 5), shift=25)
        x = np.linspace(-1, 1, 41)[:, None]
        errors.append(np.abs(solution(x, x.T) - manufactured(x, x.T)).max())
    orders = np.log2(np.divide(errors[:-1], errors[1:]))
    assert orders[1] > 2 * orders[0] > 10
    assert errors[-1] < 1e-13


def test_the_solution_is_that_of_the_weak_form():
    # The method of the report: all the unknowns in one matrix, with the integrals
    # from a quadrature. The source is a polynomial, so there is no other error.
    count, k = 9, 5.0
    nodes, weights = np.polynomial.legendre.leggauss(30)
    basis = [
        np.polynomial.Chebyshev.basis(n + 2) - np.polynomial.Chebyshev.basis(n)
        for n in range(count)
    ]
    values = np.array([phi(nodes) for phi in basis])
    slopes = np.array([phi.deriv()(nodes) for phi in basis])
    mass, stiffness = (values * weights) @ values.T, (slopes * weights) @ slopes.T
    matrix = np.kron(stiffness, mass) + np.kron(mass, stiffness) + k**2 * np.kron(mass, mass)

    def polynomial(x, y):
        return 1 + x**5 * y**2 - 3 * x * y**8

    right = (values * weights) @ polynomial(nodes[:, None], nodes[None]) @ (values * weights).T
    coefficients = solve(matrix, right.ravel()).reshape(count, count)
    x = np.linspace(-1, 1, 17)
    table = np.array([phi(x) for phi in basis])
    solution = Helmholtz([(-1, 1)] * 2, count + 1).solve(polynomial, shift=k**2)
    np.testing.assert_allclose(solution(x[:, None], x), table.T @ coefficients @ table, atol=1e-14)


def test_modes_of_a_box():
    lengths = np.array([1.0, 2.0, 0.7])
    solver = Helmholtz([(0, length) for length in lengths], 24, ["dirichlet", "neumann", ENDS[:2]])
    numbers = np.array(list(product(range(1, 6), range(9), np.arange(4) + 0.5)))
    exact = np.sort(np.sum((numbers * np.pi / lengths) ** 2, axis=1))[:20]
    eigenvalues, modes = solver.modes(20)
    np.testing.assert_allclose(eigenvalues, exact, rtol=1e-12)
    # They are orthogonal, and their squares integrate to one.
    first, second = modes[0], modes[4]
    fine = Function.grid_of(solver.domain, [48] * 3)
    for a, b, expected in ((first, first, 1), (second, second, 1), (first, second, 0)):
        product_ = Function.from_values(a(*fine) * b(*fine), solver.domain)
        assert product_.integral() == pytest.approx(expected, abs=1e-12)


@pytest.mark.parametrize("h", [-0.4, 2.0, 1e4])
def test_modes_with_robin_conditions(h):
    # In (-1, 1): h cos w = w sin w for the even modes, h sin w = -w cos w for the odd ones.
    def equation(w):
        return (h * np.cos(w) - w * np.sin(w)) * (h * np.sin(w) + w * np.cos(w))

    w = np.linspace(1e-3, 12, 5001)
    signs = np.sign([equation(a) for a in w])
    roots = [brentq(equation, w[i], w[i + 1], xtol=1e-14) for i in np.nonzero(np.diff(signs))[0]]
    exact = np.square(roots)[:6]
    if h < 0:
        # The even mode is a hyperbolic cosine here.
        decay = brentq(lambda a: a * np.tanh(a) + h, 1e-3, 5, xtol=1e-14)
        exact = np.concatenate([[-(decay**2)], exact[:5]])
    np.testing.assert_allclose(Helmholtz((-1, 1), 40, Robin(h)).modes(6)[0], exact, rtol=1e-10)


def test_a_robin_end_can_give_a_negative_eigenvalue_of_any_size():
    # For large |h| the two modes at the ends are exp(-|h| x), with eigenvalue -h^2.
    np.testing.assert_allclose(
        Helmholtz((0, 2), 60, Robin(-30)).modes(2)[0], [-900, -900], rtol=1e-9
    )


def test_neumann_problem_of_poisson():
    solver = Helmholtz([(0, 1), (0, 2)], 20, "neumann")
    solution = solver.solve(lambda x, y: np.cos(np.pi * x))
    x, _ = solver.grid
    np.testing.assert_allclose(
        solution.values, np.broadcast_to(np.cos(np.pi * x) / np.pi**2, solver.shape), atol=1e-14
    )
    # What enters through the sides has to balance the source: -div grad u = -4.
    solution = solver.solve(-4.0, boundary=[(0, 2), (0, 4)])
    x, y = solver.grid
    expected = x**2 + y**2
    expected -= solution.from_values(expected, solver.domain).integral() / 2
    np.testing.assert_allclose(solution.values, expected, atol=1e-13)
    with pytest.raises(ValueError, match="there is no solution"):
        solver.solve(1.0)


def test_resonance():
    solver = Helmholtz((0, 1), 20)
    with pytest.raises(ValueError, match="there is no solution"):
        solver.solve(lambda x: np.sin(2 * np.pi * x), shift=-((2 * np.pi) ** 2))
    # The third mode does not see the second one.
    solution = solver.solve(lambda x: np.sin(3 * np.pi * x), shift=-((2 * np.pi) ** 2))
    x = np.linspace(0, 1, 9)
    np.testing.assert_allclose(solution(x), np.sin(3 * np.pi * x) / (5 * np.pi**2), atol=1e-11)


def test_a_source_that_does_not_vanish_at_the_corners():
    # The solution has a weak singularity there, so the error falls with a power.
    n = np.arange(1, 40, 2)
    center = 1 / 8 - 4 / np.pi**3 * np.sum((-1) ** (n // 2) / n**3 / np.cosh(n * np.pi / 2))
    errors = []
    for degree in (8, 16, 32):
        solution = Helmholtz([(0, 1)] * 2, degree).solve(1.0)
        errors.append(abs(solution(0.5, 0.5) - center))
    assert errors[0] < 1e-5
    assert errors[1] < 1e-7
    assert errors[2] < 1e-9


def test_sides_that_do_not_agree_at_the_corners():
    # A square plate with one hot side. The exact solution is a series.
    def exact(x, y):
        n = np.arange(1, 60, 2)[:, None] * np.pi
        return np.sum(4 / n * np.sin(n * y) * np.sinh(n * (1 - x)) / np.sinh(n), axis=0)

    x, y = np.array([0.2, 0.5, 0.6]), np.array([0.3, 0.5, 0.9])
    errors = []
    for degree in (16, 32, 64):
        solution = Helmholtz([(0, 1)] * 2, degree).solve(boundary=[(1, 0), 0])
        errors.append(np.abs(solution(x, y) - exact(x, y)).max())
        assert solution(0.0, 0.5) == pytest.approx(1, abs=1e-12)
    assert errors[0] / errors[1] > 3
    assert errors[1] / errors[2] > 3
    assert errors[2] < 1e-4


def test_data_as_numbers_functions_and_arrays():
    solver = Helmholtz([(0, 1), (0, 1)], 16, ["dirichlet", "neumann"])
    x, y = solver.grid
    expected = solver.solve(
        lambda x, y: x * y, 2.0, [(lambda x, y: y**2, 1.0), lambda x, y: x - x**3]
    )
    sides = [(y.ravel() ** 2, np.ones(17)), (x - x**3).ravel()]
    result = solver.solve(x * y, 2.0, sides)
    np.testing.assert_allclose(result.values, expected.values, atol=1e-15)


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (([(0, 1, 2)], 8), "pair of numbers per axis"),
        (([(1, 0)], 8), "increasing order"),
        (((0, 1), 1), "degree must be 2 or more"),
        (((0, 1), 8, "open"), "a boundary is"),
        (([(0, 1)] * 2, 8, ["dirichlet"]), "one entry per axis, got 1"),
        (((0, 1), 8, ["dirichlet"] * 3), "one entry per axis, got 3"),
        (([(0, 1)] * 2, 8, [("dirichlet",) * 3, "neumann"]), "an axis has two ends"),
    ],
)
def test_bad_input_is_rejected(arguments, message):
    with pytest.raises(ValueError, match=message):
        Helmholtz(*arguments)


def test_bad_data_are_rejected():
    solver = Helmholtz((0, 1), 8)
    with pytest.raises(ValueError, match="must be finite"):
        solver.solve(np.nan)
    with pytest.raises(ValueError, match=r"shape \(5,\), the grid has \(9,\)"):
        solver.solve(np.ones(5))
    with pytest.raises(ValueError, match="there are 7 modes"):
        solver.modes(8)


@pytest.mark.parametrize("degree", [8, 24])
def test_a_periodic_axis_has_sines_and_cosines(degree):
    solver = Helmholtz((1, 3), degree, "periodic")
    eigenvalues, modes = solver.modes(5)
    np.testing.assert_allclose(eigenvalues, np.pi**2 * np.array([0, 1, 1, 4, 4]), atol=1e-14)
    for mode in modes:
        squares = Function.from_values(mode.values**2, [(1, 3)], [True])
        assert squares.integral() == pytest.approx(1, abs=1e-14)


@pytest.mark.parametrize("shift", [2.0, -30.0, 5 + 3j])
def test_a_channel(shift):
    # Periodic along x, with two different walls.
    def exact(x, y):
        return np.exp(np.sin(np.pi * x)) * np.cos(2 * y)

    def source(x, y):
        p = np.pi * x
        curvature = np.pi**2 * (np.cos(p) ** 2 - np.sin(p))
        return (shift + 4 - curvature) * exact(x, y)

    solver = Helmholtz([(0, 2), (0, 1)], (40, 20), ["periodic", ("dirichlet", "neumann")])
    walls = (exact, lambda x, y: -2 * np.exp(np.sin(np.pi * x)) * np.sin(2 * y))
    solution = solver.solve(source, shift, [0.0, walls])
    x, y = np.linspace(-1, 5, 41)[:, None], np.linspace(0, 1, 23)
    np.testing.assert_allclose(solution(x, y), exact(x, y), atol=1e-12)


def test_a_box_with_every_axis_periodic():
    solver = Helmholtz([(0, 1)] * 3, 12, "periodic")
    x, y, z = solver.grid
    phase = 2 * np.pi * (x + 2 * y - z)
    solution = solver.solve(24 * np.pi**2 * np.cos(phase))
    np.testing.assert_allclose(solution.values, np.cos(phase), atol=1e-13)
    with pytest.raises(ValueError, match="there is no solution"):
        solver.solve(1.0)


def test_one_value_for_all_the_sides_skips_the_periodic_axis():
    solver = Helmholtz([(0, 1), (0, 1)], 8, ["periodic", "dirichlet"])
    np.testing.assert_allclose(solver.solve(boundary=3.0).values, 3, atol=1e-13)


def test_wrong_periodic_axes():
    with pytest.raises(ValueError, match="no other condition"):
        Helmholtz((0, 1), 8, ("periodic", "neumann"))
    with pytest.raises(ValueError, match="must be even"):
        Helmholtz((0, 1), 9, "periodic")
    solver = Helmholtz([(0, 1), (0, 1)], 8, ["periodic", "dirichlet"])
    with pytest.raises(ValueError, match="axis 0 is periodic"):
        solver.solve(boundary=[1.0, 0.0])
