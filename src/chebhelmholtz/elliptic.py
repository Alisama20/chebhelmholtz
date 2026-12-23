"""Solver for coefficients that depend on the position."""

from __future__ import annotations

import warnings
from collections.abc import Callable, Sequence
from functools import reduce
from typing import Any, NamedTuple

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import eigh
from scipy.sparse.linalg import LinearOperator, lobpcg

from chebhelmholtz.box import Boundary, Box, Data, Robin, _apply, _Axis
from chebhelmholtz.function import Array, Function, _along, _chebyshev, _fourier

__all__ = ["Elliptic"]


class _Tables(NamedTuple):
    """Functions of one axis at the points of the integrals, with one column each."""

    values: Array
    slopes: Array
    ends: tuple[Array, Array]


class Elliptic(Box):
    r"""Solver of :math:`-\nabla\cdot(a\,\nabla u) + c\,u = f` in a box.

    The diffusivity :math:`a` and the reaction :math:`c` can depend on the position.
    The solver uses the conjugate gradient method. The number of iterations grows
    little with the degree. It depends on how much the coefficients change.

    With :math:`a = 1/2` and :math:`c = V`, :meth:`modes` gives the energy levels of a
    particle in the potential :math:`V`.

    Parameters
    ----------
    domain, degree, boundaries
        As in :class:`Helmholtz`. The condition ``"neumann"`` fixes the outward flux
        :math:`a\,\partial u/\partial n`, and :class:`Robin` fixes
        :math:`a\,\partial u/\partial n + h\,u`.
    diffusivity
        Positive function :math:`a`: a number, an array with the values on the grid,
        or a function of the coordinates.
    reaction
        Real function :math:`c`, given in the same way.

    Attributes
    ----------
    domain, degree, boundaries, shape, grid
        As in :class:`Helmholtz`.

    Examples
    --------
    The levels of a harmonic oscillator in two dimensions:

    >>> levels, _ = Elliptic(
    ...     [(-8, 8), (-8, 8)], 48, diffusivity=0.5, reaction=lambda x, y: (x**2 + y**2) / 2
    ... ).modes(4)
    >>> print(levels.round(6))
    [1. 2. 2. 3.]
    """

    def __init__(
        self,
        domain: Sequence[tuple[float, float]] | tuple[float, float],
        degree: int | Sequence[int],
        boundaries: Boundary | Sequence[Boundary | Sequence[Boundary]] = "dirichlet",
        *,
        diffusivity: Data = 1.0,
        reaction: Data = 0.0,
    ) -> None:
        super().__init__(domain, degree, boundaries)
        ndim = len(self.domain)
        nodes, weights, self._raw = [], [], []
        for (a, b), n, wraps in zip(self.domain, self.degree, self._periodic, strict=True):
            points, weight, tables = _nodes(b - a, n, wraps)
            nodes.append(a + points)
            weights.append(weight)
            self._raw.append(tables)
        self._nodes = tuple(np.meshgrid(*nodes, indexing="ij", sparse=True))
        self._diffusivity = self._at_nodes(diffusivity, "diffusivity")
        self._reaction = self._at_nodes(reaction, "reaction")
        if self._diffusivity.min() <= 0:
            raise ValueError("the diffusivity must be positive")

        # The solver is direct for a constant diffusivity and a sum of one potential per
        # axis. The functions of each axis are the modes of that problem.
        fractions = [weight / weight.sum() for weight in weights]
        self._mean = float(np.exp(_average(np.log(self._diffusivity), fractions)))
        potentials = _separate(self._reaction * self._mean / self._diffusivity, fractions)
        for k, (axis, raw) in enumerate(zip(self._axes, self._raw, strict=True)):
            modes = np.diag(axis.modes) if axis.modes.ndim == 1 else axis.modes
            values = raw.values @ modes
            matrix = self._mean * np.diag(axis.eigenvalues)
            matrix += (values.T * (weights[k] * potentials[k])) @ values
            for end, h in self._robin(k):
                matrix += (1 - self._mean) * h * np.outer(axis.ends[end], axis.ends[end])
            levels, turn = eigh(matrix)
            mass, stiffness = (
                np.diag(m) if m.ndim == 1 else m for m in (axis.mass, axis.stiffness)
            )
            ends = axis.ends[0] @ turn, axis.ends[1] @ turn
            self._axes[k] = _Axis(levels, modes @ turn, turn.T @ mass, turn.T @ stiffness, ends)
        self._tables = [
            _Tables(raw.values @ axis.modes, raw.slopes @ axis.modes, axis.ends)
            for axis, raw in zip(self._axes, self._raw, strict=True)
        ]
        self._tests = [table.values.T * w for table, w in zip(self._tables, weights, strict=True)]
        self._slopes = [table.slopes.T * w for table, w in zip(self._tables, weights, strict=True)]
        self._levels = np.asarray(
            sum(_along(axis.eigenvalues, k, ndim) for k, axis in enumerate(self._axes))
        )
        self._uniform = float(np.ptp(self._diffusivity)) == 0
        total = sum(_along(v, k, ndim) for k, v in enumerate(potentials))
        self._rest = np.asarray(self._reaction - total)
        free = all(b in ("neumann", "periodic") for pair in self.boundaries for b in pair)
        self._floating = free and not np.any(self._reaction)

    def solve(
        self,
        source: Data = 0.0,
        boundary: Data | Sequence[Data | Sequence[Data]] = 0.0,
        tolerance: float = 1e-12,
    ) -> Function:
        """Solve the equation.

        Parameters
        ----------
        source
            Function :math:`f`, given as in :meth:`Helmholtz.solve`.
        boundary
            Right-hand side of the conditions at the sides, given as in
            :meth:`Helmholtz.solve`.
        tolerance
            Size of the error of the iterations, relative to the solution.

        Returns
        -------
        Function
            The solution. If nothing fixes its mean, the one of zero mean.

        Raises
        ------
        ValueError
            If the lowest eigenvalue is negative, or if there is no solution.
        """
        coefficients = self._coefficients(
            self._sample(source, self.grid, self.shape), self._periodic
        )
        sides = self._sample_sides(boundary)
        lift = self._lift(sides)
        parts = self._load(coefficients, sides)
        if lift is not None:
            parts.append(-self._form(lift, self._raw))
        load = np.sum(parts, axis=0)
        if self._floating:
            size = max(float(np.abs(part).max()) for part in parts)
            if abs(load.flat[0]) > 1e-8 * size:
                raise ValueError(
                    "there is no solution: the source and the fluxes do not add to zero"
                )
        real = [load.real, load.imag] if np.iscomplexobj(load) else [load]
        solutions = [
            _conjugate_gradient(self._operator, self._precondition, part, tolerance)
            for part in real
        ]
        result = solutions[0] if len(solutions) == 1 else solutions[0] + 1j * solutions[1]
        result = _apply([axis.modes for axis in self._axes], result)
        result = result if lift is None else result + lift
        return Function(result, self.domain, self._periodic)

    def modes(self, count: int) -> tuple[Array, list[Function]]:
        r"""Return the first modes, :math:`-\nabla\cdot(a\,\nabla u) + c\,u = \lambda u`.

        The modes satisfy the conditions at the sides with zero data, and the
        integral of their square is one.

        Parameters
        ----------
        count
            Number of modes.

        Returns
        -------
        eigenvalues : ndarray
            Values of :math:`\lambda`, in increasing order.
        modes : list of Function
            The mode of each one.
        """
        size = self._levels.size
        if not 0 < count <= size:
            raise ValueError(f"there are {size} modes, got {count}")
        extra = count + max(4, count // 3)
        if size <= max(600, 5 * extra):
            matrix = self._columns(np.eye(size))
            values, vectors = eigh((matrix + matrix.T) / 2, subset_by_index=[0, count - 1])
        else:
            values, vectors = self._lowest(count, extra)
        # The largest coefficient sets the sign.
        vectors = vectors * np.sign(vectors[np.abs(vectors).argmax(axis=0), range(count)])
        matrices = [axis.modes for axis in self._axes]
        functions = [
            Function(
                _apply(matrices, vector.reshape(self._levels.shape)), self.domain, self._periodic
            )
            for vector in vectors.T
        ]
        return np.asarray(values), functions

    def _lowest(self, count: int, extra: int) -> tuple[Array, Array]:
        """Lowest eigenvalues, with an iterative method that starts from a small problem."""
        size = self._levels.size
        levels = self._levels.ravel()
        first = np.argsort(levels, kind="stable")[: max(300, extra)]
        # The operator between the first modes of the separable part.
        blocks = []
        for block in np.array_split(first, len(first) // 50):
            columns = np.zeros((size, len(block)))
            columns[block, range(len(block))] = 1
            blocks.append(self._columns(columns)[first])
        small = np.hstack(blocks)
        guess, vectors = eigh((small + small.T) / 2, subset_by_index=[0, extra - 1])
        spread = float(guess[-1] - guess[0])
        start = 1e-6 / np.sqrt(size) * np.random.default_rng(0).standard_normal((size, extra))
        start[first] += vectors
        divisor = np.maximum(levels - guess[0], spread / 2)[:, None]
        operator = LinearOperator((size, size), matvec=self._columns, matmat=self._columns)
        inverse = LinearOperator(
            (size, size),
            matvec=lambda x: x.reshape(size, -1) / divisor,
            matmat=lambda x: x / divisor,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # it warns when it is close to the tolerance
            values, vectors = lobpcg(
                operator, start, M=inverse, largest=False, tol=1e-8 * spread, maxiter=300
            )
        order = np.argsort(values)[:count]
        values, vectors = values[order], vectors[:, order]
        residual = np.linalg.norm(self._columns(vectors) - vectors * values, axis=0).max()
        if not residual < 1e-6 * spread:
            raise RuntimeError(f"the modes did not converge: the residual is {residual:.0e}")
        return values, vectors

    def _at_nodes(self, data: Data, name: str) -> Array:
        """Values of a coefficient at the points of the integrals."""
        shape = np.broadcast_shapes(*(x.shape for x in self._nodes))
        if callable(data) or np.ndim(data) == 0:
            values = self._sample(data, self._nodes, shape)
        else:
            values = self._sample(data, self.grid, self.shape)
            values = Function.from_values(values, self.domain, self._periodic)(*self._nodes)
        if np.iscomplexobj(values):
            raise ValueError(f"the {name} must be real")
        return np.asarray(values, dtype=np.float64)

    def _robin(self, axis: int) -> list[tuple[int, float]]:
        ends = enumerate(self.boundaries[axis])
        return [(k, b.coefficient) for k, b in ends if isinstance(b, Robin)]

    def _form(self, coefficients: NDArray[Any], tables: Sequence[_Tables]) -> NDArray[Any]:
        """Weak form of a function with each mode. The tables are those of its coefficients.

        The coefficients can have one more axis, for several functions.
        """
        values = [table.values for table in tables]
        tests = self._tests
        result = _apply(tests, _times(self._reaction, _apply(values, coefficients)))
        for k, table in enumerate(tables):
            slope = _apply([*values[:k], table.slopes, *values[k + 1 :]], coefficients)
            result = result + _apply(
                [*tests[:k], self._slopes[k], *tests[k + 1 :]], _times(self._diffusivity, slope)
            )
            for end, h in self._robin(k):
                trace = np.tensordot(table.ends[end], coefficients, axes=(0, k))
                trace = _apply([*values[:k], *values[k + 1 :]], trace)
                trace = _apply([*tests[:k], *tests[k + 1 :]], trace)
                side = np.multiply.outer(h * self._axes[k].ends[end], trace)
                result = result + np.moveaxis(side, 0, k)
        return result

    def _operator(self, x: Array) -> Array:
        if not self._uniform:
            return self._form(x, self._tables)
        values = _apply([table.values for table in self._tables], x)
        return np.asarray(_times(self._levels, x) + _apply(self._tests, _times(self._rest, values)))

    def _columns(self, columns: Array) -> Array:
        """Apply the operator to each column, all at the same time."""
        size = self._levels.size
        return self._operator(columns.reshape(*self._levels.shape, -1)).reshape(size, -1)

    def _precondition(self, x: Array) -> Array:
        r"""Inverse of the separable part between two products by :math:`a^{-1/2}`."""
        levels = self._levels
        if levels.min() <= 0:
            lowest = sum((np.pi / (b - a)) ** 2 for a, b in self.domain)
            levels = np.maximum(levels, 0.1 * self._mean * lowest)
        if self._uniform:
            result = x / levels
        else:
            scale = np.sqrt(self._mean / self._diffusivity)
            values = [table.values for table in self._tables]
            result = _apply(self._tests, scale * _apply(values, x)) / levels
            result = _apply(self._tests, scale * _apply(values, result))
        if self._floating:
            result.flat[0] = 0
        return np.asarray(result)


def _nodes(length: float, degree: int, periodic: bool) -> tuple[Array, Array, _Tables]:
    """Points and weights of the integrals along an axis, and its functions there."""
    size = degree + 1
    if periodic:
        points = length * np.arange(size) / size
        values = _fourier(2 * np.pi * points / length, size)
        harmonics = 2 * np.pi / length * np.arange(1, size // 2 + 1)
        slopes = np.zeros_like(values)
        slopes[:, 1::2] = -harmonics * values[:, 2::2]
        slopes[:, 2::2] = harmonics * values[:, 1::2]
        nothing = np.zeros(size)
        return points, np.full(size, length / size), _Tables(values, slopes, (nothing, nothing))
    reference, weights = np.polynomial.legendre.leggauss(size)
    values = _chebyshev(reference, size)
    derivative = np.polynomial.chebyshev.chebder(np.eye(size), scl=2 / length)
    slopes = values[:, :-1] @ derivative
    ends = np.asarray((-1.0) ** np.arange(size), dtype=np.float64), np.ones(size)
    points = length / 2 * (reference + 1)
    return points, length / 2 * weights, _Tables(values, slopes, ends)


def _times(factor: Array, x: NDArray[Any]) -> NDArray[Any]:
    """Multiply a function, or several along the last axis."""
    return np.asarray(factor * x if x.ndim == factor.ndim else factor[..., None] * x)


def _average(values: Array, fractions: Sequence[Array]) -> Array:
    return reduce(lambda rest, w: np.tensordot(w, rest, axes=(0, 0)), fractions, values)


def _separate(values: Array, fractions: Sequence[Array]) -> list[Array]:
    """Sum of one function per axis that is closest to some values."""
    ndim = values.ndim
    mean = float(_average(values, fractions))
    parts = []
    for k in range(ndim):
        others = [*fractions[:k], *fractions[k + 1 :]]
        parts.append(_average(np.moveaxis(values, k, -1), others) - mean * (ndim - 1) / ndim)
    return parts


def _conjugate_gradient(
    operator: Callable[[Array], Array],
    precondition: Callable[[Array], Array],
    load: Array,
    tolerance: float,
) -> Array:
    x = np.zeros_like(load)
    residual = load
    direction = precondition(residual)
    size = start = float(np.vdot(residual, direction))
    for _ in range(5000):
        if size <= tolerance**2 * start:
            return x
        image = operator(direction)
        curvature = float(np.vdot(direction, image))
        if curvature <= 0:
            raise ValueError("the lowest eigenvalue is not positive, so the method does not work")
        step = size / curvature
        x = x + step * direction
        residual = residual - step * image
        correction = precondition(residual)
        size, previous = float(np.vdot(residual, correction)), size
        direction = correction + size / previous * direction
    raise RuntimeError("the iterations did not converge: the coefficients change too much")
