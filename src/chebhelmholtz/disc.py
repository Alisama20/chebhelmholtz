"""Direct solvers in a disc and in a cylinder, with Zernike polynomials."""

from __future__ import annotations

import operator
from collections.abc import Sequence
from functools import cached_property, lru_cache
from typing import Any, NamedTuple

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.linalg import eigh

from chebhelmholtz.box import (
    Boundary,
    Box,
    Data,
    Robin,
    _Axis,
    _divide,
    _sample,
    _sides,
)
from chebhelmholtz.function import (
    Array,
    Function,
    _coefficients,
    _derivative,
    _from_fourier,
    _reference,
    _table,
    _to_fourier,
    _values,
)

__all__ = ["Cylinder", "Disc", "DiscFunction"]

# Coefficients have four axes: the number of waves m around the centre, the cosine and the
# sine, the radial function k, and the function along the axis (only one in a disc).


class _Radial(NamedTuple):
    """Radial functions of each m at the Gauss points, for a radius of one."""

    points: Array
    weights: Array  # for integrals with r dr
    values: Array  # axes: m, k, point
    slopes: Array
    ratios: Array  # m times the values, over r
    squares: Array  # integral of the square of each function


class DiscFunction:
    r"""Function in a disc or in a cylinder, as a sum of Zernike polynomials.

    In a disc of radius 1 it is a sum of :math:`r^m P_k(r^2)\cos m\theta` and the same
    with the sine. They are the polynomials of :math:`x` and :math:`y` up to a degree. In a
    cylinder, each one is multiplied by the functions of :class:`Function` along the axis.
    Calling it gives its values: ``u(x, y)`` or ``u(x, y, z)``.

    Parameters
    ----------
    coefficients
        Coefficients, with one axis for :math:`m`, one for the cosine and the sine, one
        for :math:`k` and, in a cylinder, one for the functions along the axis.
    radius
        Radius. The centre is at the origin.
    axis
        Ends of the cylinder along :math:`z`. None is a disc.
    periodic
        Whether the axis is periodic.
    """

    def __init__(
        self,
        coefficients: ArrayLike,
        radius: float,
        axis: tuple[float, float] | None = None,
        periodic: bool = False,
    ) -> None:
        self.coefficients: NDArray[Any] = np.asarray(coefficients)
        self.radius = float(radius)
        self.axis = None if axis is None else (float(axis[0]), float(axis[1]))
        self.periodic = bool(periodic)
        shape = self.coefficients.shape
        if len(shape) != (3 if axis is None else 4) or shape[1:3] != (2, (shape[0] + 1) // 2):
            raise ValueError(f"the coefficients have shape {shape}")
        self.degree = shape[0] - 1

    @classmethod
    def from_values(
        cls,
        values: ArrayLike,
        radius: float,
        axis: tuple[float, float] | None = None,
        periodic: bool = False,
    ) -> DiscFunction:
        """Fit values on the grid of :meth:`grid_of`."""
        values = np.asarray(values)
        degree = (values.shape[1] - 1) // 2
        if values.shape[:2] != (degree // 2 + 1, 2 * degree + 1):
            raise ValueError(f"the values have shape {values.shape}")
        coefficients = _to_radial(values, degree)
        if axis is not None:
            coefficients = _coefficients(coefficients, 3, periodic)
        return cls(coefficients, radius, axis, periodic)

    @staticmethod
    def grid_of(
        radius: float,
        degree: int,
        axis: tuple[float, float] | None = None,
        axis_degree: int = 0,
        periodic: bool = False,
    ) -> tuple[Array, ...]:
        """Points of a disc or a cylinder, with one array per coordinate.

        The first axis of the arrays is the radius, the second one is the angle, and the
        third one is :math:`z`. They broadcast together. No point is at the centre or at
        the side.
        """
        r = radius * _radial(degree).points[:, None]
        angle = 2 * np.pi * np.arange(2 * degree + 1) / (2 * degree + 1)
        x, y = r * np.cos(angle), r * np.sin(angle)
        if axis is None:
            return x, y
        (z,) = Function.grid_of([axis], [axis_degree], [periodic])
        return x[..., None], y[..., None], z[None, None]

    @property
    def grid(self) -> tuple[Array, ...]:
        """Points of :meth:`grid_of` for the function."""
        size = self.coefficients.shape[3] - 1 if self.axis else 0
        return self.grid_of(self.radius, self.degree, self.axis, size, self.periodic)

    @cached_property
    def values(self) -> NDArray[Any]:
        """Values on the grid."""
        values = _from_waves(self._sum(_radial(self.degree).values))
        return values if self.axis is None else _values(values, 2, self.periodic)

    @property
    def tail(self) -> float:
        """Size of the coefficients of the two highest degrees, over that of the largest one.

        It estimates the relative error, as :attr:`Function.tail`.
        """
        sizes = np.abs(self.coefficients)
        m, k = np.indices((sizes.shape[0], sizes.shape[2]))
        last = float(np.moveaxis(sizes, 1, -1)[m + 2 * k >= self.degree - 1].max())
        if self.axis is not None:
            last = max(last, float(sizes[..., -2:].max()))
        largest = float(sizes.max())
        return last / largest if largest else 0.0

    def __call__(self, *coordinates: ArrayLike) -> NDArray[Any]:
        """Evaluate the function.

        Parameters
        ----------
        *coordinates
            Arrays of ``x``, ``y`` and, in a cylinder, ``z``. They are broadcast together.
        """
        count = 2 if self.axis is None else 3
        if len(coordinates) != count:
            raise ValueError(f"the function has {count} coordinates")
        arrays = np.broadcast_arrays(*(np.asarray(x, dtype=np.float64) for x in coordinates))
        shape = arrays[0].shape
        x, y = (part.ravel() / self.radius for part in arrays[:2])
        r = np.hypot(x, y)
        if not np.all(r <= 1 + 1e-12):
            raise ValueError(f"the points must be inside the radius {self.radius:g}")
        angle = np.arctan2(y, x)
        along = np.ones((r.size, 1))
        if self.axis is not None:
            reference = _reference(arrays[2].ravel(), self.axis, self.periodic, "z")
            along = _table(reference, self.coefficients.shape[3], self.periodic)
        c = self.coefficients.reshape(*self.coefficients.shape[:3], -1)
        result = np.zeros(r.size, dtype=c.dtype)
        for start in range(0, r.size, 20000):
            part = slice(start, start + 20000)
            for m in range(self.degree + 1):
                size = (self.degree - m) // 2 + 1
                table = _jacobi(m, size, np.minimum(r[part], 1))[0]
                waves = np.cos(m * angle[part]), np.sin(m * angle[part])
                for wave, block in zip(waves, c[m, :, :size], strict=True):
                    result[part] += wave * np.sum((table.T @ block) * along[part], axis=1)
        return result.reshape(shape)

    def derivative(self, axis: int = 0) -> DiscFunction:
        """Differentiate along ``x``, ``y`` or ``z``, which are the axes 0, 1 and 2."""
        if axis not in range(2 if self.axis is None else 3):
            raise ValueError(f"the function has no axis {axis}")
        if axis == 2:
            result = _derivative(self.coefficients, 3, self.periodic, self._length)
            return DiscFunction(result, self.radius, self.axis, self.periodic)
        radial = _radial(self.degree)
        outwards = _from_waves(self._sum(radial.slopes))
        around = self._sum(radial.ratios)
        around = _from_waves(np.stack([around[:, 1], -around[:, 0]], axis=1))
        angle = 2 * np.pi * np.arange(2 * self.degree + 1) / (2 * self.degree + 1)
        if self.axis is not None:
            angle = angle[:, None]
        cos, sin = np.cos(angle), np.sin(angle)
        values = outwards * cos - around * sin if axis == 0 else outwards * sin + around * cos
        coefficients = _to_radial(values / self.radius, self.degree)
        return DiscFunction(coefficients, self.radius, self.axis, self.periodic)

    def integral(self) -> Any:
        """Integrate over the disc or the cylinder."""
        area = np.pi * self.radius**2
        if self.axis is None:
            return (area * self.coefficients[0, 0, 0]).item()
        return area * Function(self.coefficients[0, 0, 0], [self.axis], [self.periodic]).integral()

    def _sum(self, table: Array) -> NDArray[Any]:
        """Sum the radial functions. The axes of the result are m, cosine and sine, point."""
        return np.asarray(np.einsum("mkr,mpk...->mpr...", table, self.coefficients, optimize=True))

    @property
    def _length(self) -> float:
        return self.axis[1] - self.axis[0] if self.axis else 0.0


class _Round:
    """What :class:`Disc` and :class:`Cylinder` share."""

    def __init__(self, radius: float, degree: int, side: Boundary, axis: _Axis) -> None:
        self.radius = float(radius)
        if not 0 < self.radius < np.inf:
            raise ValueError(f"the radius must be positive, got {radius}")
        if degree < 2:
            raise ValueError(f"degree must be 2 or more, got {degree}")
        if not isinstance(side, Robin) and side not in ("dirichlet", "neumann"):
            raise ValueError(f'the side is "dirichlet", "neumann" or a Robin, got {side!r}')
        self._side = side
        self._n = degree
        self._axis = axis
        self._disc = _disc_modes(self.radius, degree, side)
        waves = self._disc.eigenvalues[:, None, :, None]
        self._eigenvalues = np.broadcast_to(
            waves + axis.eigenvalues, (degree + 1, 2, waves.shape[2], axis.eigenvalues.size)
        ).copy()
        self._eigenvalues[0, 1] = np.inf  # there is no sine without waves

    def _project(self, disc: Array, along: Array, coefficients: NDArray[Any]) -> NDArray[Any]:
        """Multiply the radial functions of each m by a matrix, and the axis by another."""
        return _apply_last(along, disc[:, None] @ coefficients)

    def _solve(
        self,
        coefficients: NDArray[Any],
        shift: complex,
        lift: NDArray[Any] | None,
        side: NDArray[Any] | None,
        ends: Sequence[NDArray[Any] | None],
    ) -> NDArray[Any]:
        disc, axis = self._disc, self._axis
        if lift is not None:
            coefficients = coefficients - shift * lift
        parts = [self._project(disc.mass, axis.mass, coefficients)]
        if lift is not None:
            parts.append(-self._project(disc.stiffness, axis.mass, lift))
            parts.append(-self._project(disc.mass, axis.stiffness, lift))
        if side is not None:
            # The integral around the side of the data times each mode.
            around = np.pi * self.radius * np.where(np.arange(self._n + 1) == 0, 2, 1)
            flux = np.einsum("mk,mp...->mpk...", disc.ends[0] * around[:, None], side)
            parts.append(_apply_last(axis.mass, flux))
        for end, flux in enumerate(ends):
            if flux is not None:
                parts.append((disc.mass[:, None] @ flux[..., None]) * axis.ends[end])
        eigenvalues = np.where(np.isfinite(self._eigenvalues), self._eigenvalues, 1)
        result = _divide(parts, eigenvalues, shift, max(abs(shift), 1 / self.radius**2))
        result = self._project(disc.modes, axis.modes, result)
        return result if lift is None else result + lift

    def _mode(self, index: int) -> NDArray[Any]:
        single = np.zeros(self._eigenvalues.shape)
        single.flat[index] = 1
        return self._project(self._disc.modes, self._axis.modes, single)

    def _order(self, count: int) -> NDArray[np.intp]:
        size = int(np.isfinite(self._eigenvalues).sum())
        if not 0 < count <= size:
            raise ValueError(f"there are {size} modes, got {count}")
        return np.argsort(self._eigenvalues, axis=None, kind="stable")[:count]


class Disc(_Round):
    r"""Solver of :math:`-\nabla^2 u + s\,u = f` in a disc.

    The solution is a polynomial of :math:`x` and :math:`y`, and the solver is direct, as
    :class:`Helmholtz`.

    Parameters
    ----------
    radius
        Radius. The centre is at the origin.
    degree
        Degree of the polynomials.
    boundary
        Condition at the side: ``"dirichlet"``, ``"neumann"`` or :class:`Robin`.

    Attributes
    ----------
    radius, degree, boundary
        The parameters.
    grid
        Arrays of ``x`` and ``y`` where the solver takes the source.

    Examples
    --------
    The flow of a fluid in a pipe, which is largest at the centre:

    >>> flow = Disc(2.0, degree=8).solve(1.0)
    >>> print(round(float(flow(0, 0)), 12))
    1.0
    """

    def __init__(self, radius: float, degree: int, boundary: Boundary = "dirichlet") -> None:
        self.degree = operator.index(degree)
        self.boundary = boundary
        one, zero = np.ones((1, 1)), np.zeros(1)
        super().__init__(
            radius, self.degree, boundary, _Axis(zero, one, one, 0 * one, (zero, zero))
        )
        self.grid = DiscFunction.grid_of(self.radius, self.degree)

    def solve(self, source: Data = 0.0, shift: complex = 0.0, boundary: Data = 0.0) -> DiscFunction:
        """Solve the equation.

        Parameters
        ----------
        source
            Function :math:`f`: a number, an array with the values on the grid, or a
            function of ``x`` and ``y``.
        shift
            Number :math:`s`, as in :meth:`Helmholtz.solve`.
        boundary
            Right-hand side of the condition at the side: a number, a function of ``x``
            and ``y``, or an array with the values at ``2 * degree + 1`` uniform angles.

        Returns
        -------
        DiscFunction
            The solution. If there are several, the one without the modes that can be
            added to it.

        Raises
        ------
        ValueError
            If there is no solution, because the shift is minus an eigenvalue and the data
            excite its mode.
        """
        values = _sample(source, self.grid, self.grid[0].shape)
        angle = 2 * np.pi * np.arange(2 * self.degree + 1) / (2 * self.degree + 1)
        circle = self.radius * np.cos(angle), self.radius * np.sin(angle)
        data = _sample(boundary, circle, angle.shape)
        lift = side = None
        if np.any(data):
            waves = _to_waves(data[None])[:, :, 0, None]
            if self.boundary == "dirichlet":
                lift = _extend(waves, self.degree)
            else:
                side = waves
        coefficients = _to_radial(values, self.degree)[..., None]
        result = self._solve(coefficients, shift, lift, side, ())
        return DiscFunction(result[..., 0], self.radius)

    def modes(self, count: int) -> tuple[Array, list[DiscFunction]]:
        """Return the first modes of the disc, as :meth:`Helmholtz.modes`.

        The ones with waves around the centre come in pairs, with a cosine and a sine.
        """
        order = self._order(count)
        functions = [DiscFunction(self._mode(index)[..., 0], self.radius) for index in order]
        return self._eigenvalues.ravel()[order], functions


class Cylinder(_Round):
    r"""Solver of :math:`-\nabla^2 u + s\,u = f` in a cylinder.

    Parameters
    ----------
    radius
        Radius. The axis is the line :math:`x = y = 0`.
    axis
        Ends of the cylinder along :math:`z`.
    degree
        Degree of the polynomials: one number, or one for ``x`` and ``y`` and one for
        ``z``. If the axis is periodic, the second one must be even.
    boundaries
        One condition for all the sides, or a list with the one of the round side and the
        one of the ends. The last one can be a pair, or ``"periodic"``.

    Attributes
    ----------
    radius, axis, degree, boundaries
        The parameters.
    grid
        Arrays of ``x``, ``y`` and ``z`` where the solver takes the source. They broadcast
        together.

    Examples
    --------
    A hot bottom, and the other sides at zero:

    >>> can = Cylinder(1.0, (0, 1), 40)
    >>> u = can.solve(boundary=[0.0, (1.0, 0.0)])
    >>> print(round(float(u(0, 0, 0.5)), 3))
    0.384
    """

    def __init__(
        self,
        radius: float,
        axis: tuple[float, float],
        degree: int | Sequence[int],
        boundaries: Boundary | Sequence[Boundary | Sequence[Boundary]] = "dirichlet",
    ) -> None:
        self.degree = tuple(operator.index(n) for n in np.broadcast_to(degree, 2))
        side, ends = _sides(boundaries, 2, "boundaries")
        if side[0] != side[1]:
            raise ValueError("the round side has one condition")
        # The line along z gives the matrices, the grid and the checks of its ends.
        self._line = Box(axis, self.degree[1], tuple(ends))
        self.axis = self._line.domain[0]
        self.boundaries = side[0], self._line.boundaries[0]
        super().__init__(radius, self.degree[0], side[0], self._line._axes[0])
        self._periodic = self._line._periodic[0]
        self.grid = DiscFunction.grid_of(
            self.radius, self._n, self.axis, self.degree[1], self._periodic
        )

    def solve(
        self,
        source: Data = 0.0,
        shift: complex = 0.0,
        boundary: Data | Sequence[Data | Sequence[Data]] = 0.0,
    ) -> DiscFunction:
        """Solve the equation.

        Parameters
        ----------
        source
            Function :math:`f`: a number, an array with the values on the grid, or a
            function of ``x``, ``y`` and ``z``.
        shift
            Number :math:`s`, as in :meth:`Helmholtz.solve`.
        boundary
            Right-hand side of the conditions, given as ``boundaries``: one for all, or a
            list with the one of the round side and the one of the ends. Each one is a
            number, a function of ``x``, ``y`` and ``z``, or an array. The array of the
            side has axes for the angle and ``z``, and the one of an end has axes for the
            radius and the angle.

            Where the side and an end have different values, the solver takes the one of
            the end. The solution is not smooth there, and the error falls slowly.

        Returns
        -------
        DiscFunction
            The solution, as in :meth:`Disc.solve`.

        Raises
        ------
        ValueError
            As :meth:`Disc.solve`.
        """
        x, y, z = self.grid
        shape = np.broadcast_shapes(x.shape, z.shape)
        coefficients = _to_radial(_sample(source, self.grid, shape), self._n)
        around, ends = _sides(boundary, 2, "boundary")
        angle = 2 * np.pi * np.arange(2 * self._n + 1)[:, None] / (2 * self._n + 1)
        circle = self.radius * np.cos(angle), self.radius * np.sin(angle), z[0, 0][None]
        side = _to_waves(_sample(around[0], circle, shape[1:])[None])[:, :, 0]
        if self._periodic:
            if isinstance(boundary, list | tuple) and any(callable(x) or np.any(x) for x in ends):
                raise ValueError("the axis is periodic, so it has no data at its ends")
            ends = (0.0, 0.0)
        caps = [
            _to_radial(
                _sample(data, (x[..., 0], y[..., 0], np.asarray(self.axis[end])), shape[:2]),
                self._n,
            )
            for end, data in enumerate(ends)
        ]

        # A function with the values of the ends, and then the rest of the side.
        fixed = [end for end in (0, 1) if self.boundaries[1][end] == "dirichlet"]
        a, b = self.axis
        t = (z.ravel() - a) / (b - a)
        lift = np.zeros((*caps[0].shape, t.size))
        for end in fixed:
            along = np.ones_like(t) if len(fixed) == 1 else t if end else 1 - t
            lift = lift + caps[end][..., None] * along
        if self.boundaries[0] == "dirichlet":
            rest = side - lift.sum(axis=2)
            for end in fixed:
                rest[..., -end] = 0
            lift = lift + _extend(rest, self._n)
        fluxes = [cap if end not in fixed and np.any(cap) else None for end, cap in enumerate(caps)]
        flux = self.boundaries[0] != "dirichlet" and np.any(side)
        result = self._solve(
            _coefficients(coefficients, 3, self._periodic),
            shift,
            _coefficients(lift, 3, self._periodic) if np.any(lift) else None,
            _coefficients(side, 2, self._periodic) if flux else None,
            fluxes,
        )
        return DiscFunction(result, self.radius, self.axis, self._periodic)

    def modes(self, count: int) -> tuple[Array, list[DiscFunction]]:
        """Return the first modes of the cylinder, as :meth:`Helmholtz.modes`."""
        order = self._order(count)
        functions = [
            DiscFunction(self._mode(index), self.radius, self.axis, self._periodic)
            for index in order
        ]
        return self._eigenvalues.ravel()[order], functions


def _jacobi(m: int, size: int, r: Array) -> tuple[Array, Array]:
    """Values and slopes of r^m P_k(2 r^2 - 1), where P_k has the Jacobi weights 0 and m."""
    t = 2 * r**2 - 1
    values, slopes = np.ones((2, size, r.size))
    slopes[0] = 0
    if size > 1:
        values[1] = ((m + 2) * t - m) / 2
        slopes[1] = (m + 2) / 2
    for k in range(2, size):
        n = 2 * k + m
        scale = 2 * k * (k + m) * (n - 2)
        factor = (n - 1) * (n * (n - 2) * t - m**2) / scale
        last = 2 * (k - 1) * (k + m - 1) * n / scale
        values[k] = factor * values[k - 1] - last * values[k - 2]
        slopes[k] = factor * slopes[k - 1] - last * slopes[k - 2]
        slopes[k] += (n - 1) * n * (n - 2) / scale * values[k - 1]
    power = r**m
    slopes = 4 * r * power * slopes
    if m:
        slopes += m * r ** (m - 1) * values
    return power * values, slopes


@lru_cache(maxsize=4)
def _radial(degree: int) -> _Radial:
    """Tables of the radial functions up to a degree. The absent ones are zero."""
    size = degree // 2 + 1
    nodes, weights = np.polynomial.legendre.leggauss(size)
    points = np.sqrt((nodes + 1) / 2)
    values, slopes = np.zeros((2, degree + 1, size, size))
    for m in range(degree + 1):
        count = (degree - m) // 2 + 1
        values[m, :count], slopes[m, :count] = _jacobi(m, count, points)
    waves, order = np.ogrid[: degree + 1, :size]
    ratios = waves[..., None] * values / points
    squares = 1 / (2 * (waves + 2 * order + 1))
    return _Radial(points, weights / 4, values, slopes, ratios, squares)


def _disc_modes(radius: float, degree: int, side: Boundary) -> _Axis:
    """Solve the eigenvalue problem of each m. The matrices have a first axis for m."""
    radial = _radial(degree)
    size = degree // 2 + 1
    levels = np.full((degree + 1, size), np.inf)
    modes, mass, stiffness = np.zeros((3, degree + 1, size, size))
    ends = np.zeros((degree + 1, size))
    free = side != "dirichlet"
    h = radius * side.coefficient if isinstance(side, Robin) else 0.0
    shift = 1 + 4 * min(h, 0) ** 2 - 4 * min(h, 0) if free else 0.0
    for m in range(degree + 1):
        count = (degree - m) // 2 + 1
        slopes, ratios = radial.slopes[m, :count], radial.ratios[m, :count]
        form = (slopes * radial.weights) @ slopes.T + (ratios * radial.weights) @ ratios.T + h
        # The functions are one at the side, so their differences are zero there.
        basis = np.eye(count) if free else np.diff(np.eye(count), axis=0).T
        if basis.shape[1] == 0:
            continue
        square = radial.squares[m, :count]
        small_mass = (basis.T * square) @ basis
        small = basis.T @ form @ basis + shift * small_mass
        scale = 1 / np.sqrt(np.diag(small))
        inverse, vectors = eigh(scale[:, None] * small_mass * scale, scale[:, None] * small * scale)
        inverse, vectors = inverse[::-1], vectors[:, ::-1]
        columns = basis @ (scale[:, None] * vectors) / np.sqrt(inverse)
        columns *= np.where(columns[np.abs(columns).argmax(0), range(columns.shape[1])] < 0, -1, 1)
        # The integral over the angle, and the size of the disc.
        norm = radius * np.sqrt(np.pi * (1 if m else 2))
        found = columns.shape[1]
        levels[m, :found] = (1 / inverse - shift) / radius**2
        modes[m, :count, :found] = columns / norm
        mass[m, :found, :count] = norm * columns.T * square
        stiffness[m, :found, :count] = norm / radius**2 * columns.T @ form
        ends[m, :found] = columns.sum(axis=0) / norm
    return _Axis(levels, modes, mass, stiffness, (ends, ends))


def _to_waves(values: NDArray[Any]) -> NDArray[Any]:
    """Cosines and sines of the angle, which is the second axis. The result starts with m."""
    waves = np.moveaxis(_to_fourier(values, 1), 1, 0)
    result = np.zeros((len(waves) // 2 + 1, 2, *waves.shape[1:]), dtype=waves.dtype)
    result[0, 0] = waves[0]
    result[1:, 0], result[1:, 1] = waves[1::2], waves[2::2]
    return result


def _from_waves(waves: NDArray[Any]) -> NDArray[Any]:
    """Values at uniform angles, on the second axis. It is the inverse of :func:`_to_waves`."""
    flat = np.concatenate([waves[:1, 0], waves[1:].reshape(-1, *waves.shape[2:])])
    return _from_fourier(np.moveaxis(flat, 0, 1), 1)


def _to_radial(values: NDArray[Any], degree: int) -> NDArray[Any]:
    """Coefficients of the Zernike polynomials."""
    radial = _radial(degree)
    table = radial.values * radial.weights / radial.squares[..., None]
    return np.asarray(np.einsum("mkr,mpr...->mpk...", table, _to_waves(values), optimize=True))


def _extend(waves: NDArray[Any], degree: int) -> NDArray[Any]:
    """Extend the values of the side as r^m. Its Laplacian over x and y is zero."""
    result = np.zeros((degree + 1, 2, degree // 2 + 1, waves.shape[-1]), dtype=waves.dtype)
    result[:, :, 0] = waves
    return result


def _apply_last(matrix: Array, tensor: NDArray[Any]) -> NDArray[Any]:
    """Multiply the last axis by a matrix, or by a vector if it is diagonal."""
    return np.asarray(tensor * matrix if matrix.ndim == 1 else tensor @ matrix.T)
