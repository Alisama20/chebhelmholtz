import numpy as np
import pytest

from chebhelmholtz import Elliptic, Helmholtz, Robin


@pytest.mark.parametrize("boundaries", ["dirichlet", "neumann", ("dirichlet", Robin(2.0))])
def test_one_dimension(boundaries):
    # u = sin(3x) with a = exp(x) and c = 1 + x**2.
    def source(x):
        return np.exp(x) * (9 * np.sin(3 * x) - 3 * np.cos(3 * x)) + (1 + x**2) * np.sin(3 * x)

    solver = Elliptic((0, 1), 24, boundaries, diffusivity=np.exp, reaction=lambda x: 1 + x**2)
    flux = 3 * np.exp(1) * np.cos(3)
    data = {
        "dirichlet": (0.0, np.sin(3)),
        "neumann": (-3.0, flux),
    }.get(boundaries if isinstance(boundaries, str) else "", (0.0, flux + 2 * np.sin(3)))
    solution = solver.solve(source, data)
    x = np.linspace(0, 1, 50)
    np.testing.assert_allclose(solution(x), np.sin(3 * x), atol=1e-12)


@pytest.mark.parametrize("contrast", [1.0, 30.0])
def test_every_kind_of_side_in_two_dimensions(contrast):
    # a = contrast**(sin(pi x) y), c = 2 + y, u = cos(pi x) exp(y), periodic along x.
    rate = np.log(contrast)

    def a(x, y):
        return np.exp(rate * np.sin(np.pi * x) * y)

    def exact(x, y):
        return np.cos(np.pi * x) * np.exp(y)

    def source(x, y):
        slope = -np.pi * np.sin(np.pi * x) * np.exp(y), exact(x, y)
        change = rate * np.pi * np.cos(np.pi * x) * y, rate * np.sin(np.pi * x)
        curvature = (1 - np.pi**2) * exact(x, y)
        inner = change[0] * slope[0] + change[1] * slope[1] + curvature
        return -a(x, y) * inner + (2 + y) * exact(x, y)

    def side(x, y):
        return a(x, y) * exact(x, y) + 0.5 * exact(x, y)

    solver = Elliptic(
        [(0, 2), (0, 1)],
        (40, 24),
        ["periodic", ("dirichlet", Robin(0.5))],
        diffusivity=a,
        reaction=lambda x, y: 2 + y,
    )
    solution = solver.solve(source, [0.0, (exact, side)])
    x, y = np.linspace(0, 2, 31)[:, None], np.linspace(0, 1, 20)
    np.testing.assert_allclose(solution(x, y), exact(x, y), atol=1e-10)


def test_three_dimensions_with_arrays():
    grid = Elliptic([(0, 1)] * 3, 14).grid
    x, y, z = grid
    exact = np.sin(x + 2 * y) * np.cos(z)
    a = 1 + x + y * z
    slopes = np.cos(x + 2 * y) * np.cos(z), 2 * np.cos(x + 2 * y) * np.cos(z)
    source = 6 * a * exact - (slopes[0] + z * slopes[1] - y * np.sin(x + 2 * y) * np.sin(z))
    solver = Elliptic([(0, 1)] * 3, 14, diffusivity=a)
    solution = solver.solve(source, lambda x, y, z: np.sin(x + 2 * y) * np.cos(z))
    np.testing.assert_allclose(solution.values, exact, atol=1e-10)


def test_constant_coefficients_give_the_direct_solver():
    boundaries = [("dirichlet", Robin(3.0)), ("neumann", Robin(0.5))]
    data = [(1.0, 2.0), (lambda x, y: np.cos(x), 0.0)]
    solver = Elliptic([(0, 1), (0, 2)], 20, boundaries, diffusivity=2.0, reaction=6.0)
    solution = solver.solve(lambda x, y: x * y * (1 + 2j), data)
    same = Helmholtz([(0, 1), (0, 2)], 20, [("dirichlet", Robin(1.5)), ("neumann", Robin(0.25))])
    half = [(1.0, 1.0), (lambda x, y: np.cos(x) / 2, 0.0)]
    expected = same.solve(lambda x, y: x * y * (0.5 + 1j), 3.0, half)
    np.testing.assert_allclose(solution.values, expected.values, atol=1e-12)


def test_the_degree_barely_changes_the_iterations(monkeypatch):
    def iterations(degree):
        count = 0
        original = Elliptic._operator

        def counted(self, x):
            nonlocal count
            count += 1
            return original(self, x)

        with monkeypatch.context() as patch:
            patch.setattr(Elliptic, "_operator", counted)
            solver = Elliptic(
                [(0, 1), (0, 1)],
                degree,
                diffusivity=lambda x, y: 10 ** (np.sin(2 * np.pi * x) * np.cos(np.pi * y) / 2),
            )
            solver.solve(1.0)
        return count

    assert iterations(16) <= 25
    assert iterations(64) <= 30


def test_a_free_box_needs_a_balanced_source():
    solver = Elliptic((0, 1), 20, "neumann", diffusivity=lambda x: 1 + x)
    # u = cos(pi x)
    solution = solver.solve(
        lambda x: np.pi * np.sin(np.pi * x) + (1 + x) * np.pi**2 * np.cos(np.pi * x)
    )
    np.testing.assert_allclose(solution.values, np.cos(np.pi * solver.grid[0]), atol=1e-12)
    with pytest.raises(ValueError, match="do not add to zero"):
        solver.solve(1.0)


@pytest.mark.parametrize(("ndim", "degree", "count"), [(1, 60, 8), (2, 48, 15), (3, 32, 4)])
def test_harmonic_oscillator(ndim, degree, count):
    solver = Elliptic(
        [(-7, 7)] * ndim,
        degree,
        diffusivity=0.5,
        reaction=lambda *r: sum(x**2 for x in r) / 2,
    )
    levels, _ = solver.modes(count)
    exact = np.sort(sum(np.meshgrid(*[np.arange(20) + 0.5] * ndim)).ravel())[:count]
    np.testing.assert_allclose(levels, exact, atol=1e-6)


def test_oscillator_with_its_axes_turned():
    # Frequencies 1 and 2 along the diagonals: the potential is not a sum of two.
    solver = Elliptic(
        [(-8, 8), (-8, 8)],
        60,
        diffusivity=0.5,
        reaction=lambda x, y: ((x + y) ** 2 + 4 * (x - y) ** 2) / 4,
    )
    levels, states = solver.modes(12)
    n = np.arange(20)
    exact = np.sort((n[:, None] + 0.5 + 2 * (n + 0.5)).ravel())[:12]
    np.testing.assert_allclose(levels, exact, atol=1e-9)
    x = np.linspace(-3, 3, 7)
    ground = (2 / np.pi**2) ** 0.25 * np.exp(-(((x + 1) ** 2) + 2 * (x - 1) ** 2) / 4)
    np.testing.assert_allclose(np.abs(states[0](x, 1.0)), ground, atol=1e-8)


def test_variable_diffusivity_with_legendre_polynomials():
    # -((1 - x**2) u')' = n (n + 1) u
    levels, modes = Elliptic((-1, 1), 30, "neumann", diffusivity=lambda x: 1 - x**2).modes(6)
    n = np.arange(6)
    np.testing.assert_allclose(levels, n * (n + 1), atol=1e-10)
    x = np.linspace(-1, 1, 9)
    np.testing.assert_allclose(
        np.abs(modes[2](x)), np.sqrt(2.5) * np.abs(1.5 * x**2 - 0.5), atol=1e-11
    )


def test_modes_of_the_iterations_agree_with_the_matrix(monkeypatch):
    def solver():
        return Elliptic(
            [(0, 1), (0, 1)],
            28,
            ["neumann", "dirichlet"],
            diffusivity=lambda x, y: 1 + x * y,
            reaction=lambda x, y: 50 * np.sin(3 * x + y),
        )

    levels, _ = solver().modes(6)
    dense = solver()
    matrix = dense._columns(np.eye(dense._levels.size))
    np.testing.assert_allclose(levels, np.linalg.eigvalsh(matrix)[:6], rtol=1e-11)
    monkeypatch.setattr(
        "chebhelmholtz.elliptic.lobpcg", lambda a, x, **_: (np.zeros(x.shape[1]), x)
    )
    with pytest.raises(RuntimeError, match="modes did not converge"):
        solver().modes(6)


def test_wrong_coefficients():
    with pytest.raises(ValueError, match="must be positive"):
        Elliptic((0, 1), 8, diffusivity=lambda x: x - 0.5)
    with pytest.raises(ValueError, match="reaction must be real"):
        Elliptic((0, 1), 8, reaction=1j)
    with pytest.raises(ValueError, match="the grid has"):
        Elliptic((0, 1), 8, reaction=np.ones(4))
    with pytest.raises(ValueError, match="not positive"):
        Elliptic((0, 1), 8, reaction=lambda x: -100 * (1 + x)).solve(1.0)
    with pytest.raises(ValueError, match="there are 7 modes"):
        Elliptic((0, 1), 8).modes(8)


def test_too_much_contrast():
    solver = Elliptic((0, 1), 40, diffusivity=lambda x: 10.0 ** (30 * np.sin(20 * x)))
    with pytest.raises((RuntimeError, ValueError)):
        solver.solve(1.0)
