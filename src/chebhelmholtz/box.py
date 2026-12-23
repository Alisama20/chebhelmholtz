"""A box with conditions at its sides, which the solvers share."""

from __future__ import annotations

import operator
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal, NamedTuple, get_args

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.linalg import eigh

from chebhelmholtz.function import Array, Function, _along, _integrals

__all__ = ["Robin"]


@dataclass(frozen=True)
class Robin:
    r"""Condition :math:`\partial u/\partial n + h\,u = g`, with the derivative outwards.

    Parameters
    ----------
    coefficient
        The number :math:`h`. With zero it is a Neumann condition.
    """

    coefficient: float


_Name = Literal["dirichlet", "neumann", "periodic"]
Boundary = _Name | Robin
Data = ArrayLike | Callable[..., ArrayLike]


class _Axis(NamedTuple):
    """Matrices of one axis. The columns of ``modes`` are coefficients of a ``Function``.

    A vector is a diagonal matrix.
    """

    eigenvalues: Array
    modes: Array
    mass: Array  # integrals of the modes times the polynomials
    stiffness: Array  # the same with the bilinear form of the second derivative
    ends: tuple[Array, Array]  # values of the modes at both ends


class Box:
    """Grid, functions of each axis and data of a problem in a box."""

    def __init__(
        self,
        domain: Sequence[tuple[float, float]] | tuple[float, float],
        degree: int | Sequence[int],
        boundaries: Boundary | Sequence[Boundary | Sequence[Boundary]] = "dirichlet",
    ) -> None:
        pairs = np.asarray(domain, dtype=np.float64)
        if pairs.shape == (2,):
            pairs = pairs[None]
        if pairs.ndim != 2 or pairs.shape[1] != 2 or not np.all(np.isfinite(pairs)):
            raise ValueError(f"domain must have a pair of numbers per axis, got {domain}")
        if not np.all(pairs[:, 0] < pairs[:, 1]):
            raise ValueError("the ends of each axis must be in increasing order")
        self.domain = tuple((float(a), float(b)) for a, b in pairs)
        ndim = len(self.domain)
        self.degree = tuple(operator.index(n) for n in np.broadcast_to(degree, ndim))
        if min(self.degree) < 2:
            raise ValueError(f"degree must be 2 or more, got {degree}")
        self.boundaries = tuple(_sides(boundaries, ndim, "boundaries"))
        for boundary in (end for pair in self.boundaries for end in pair):
            if not isinstance(boundary, Robin) and boundary not in get_args(_Name):
                raise ValueError(
                    f'a boundary is "dirichlet", "neumann", "periodic" or a Robin, got {boundary!r}'
                )
        self._periodic = tuple("periodic" in ends for ends in self.boundaries)
        for wraps, ends, n in zip(self._periodic, self.boundaries, self.degree, strict=True):
            if wraps and ends[0] != ends[1]:
                raise ValueError("a periodic axis has no other condition")
            if wraps and n % 2:
                raise ValueError(f"the degree must be even along a periodic axis, got {n}")
        self.shape = tuple(n + 1 for n in self.degree)
        self.grid = Function.grid_of(self.domain, self.degree, self._periodic)
        self._axes = [
            _periodic_axis(b - a, n) if "periodic" in ends else _axis(b - a, n, ends)
            for (a, b), n, ends in zip(self.domain, self.degree, self.boundaries, strict=True)
        ]

    @staticmethod
    def _coefficients(values: NDArray[Any], periodic: Sequence[bool]) -> NDArray[Any]:
        return Function.from_values(values, [(-1, 1)] * values.ndim, periodic).coefficients

    def _sample_sides(self, boundary: Any) -> list[list[NDArray[Any]]]:
        """Values of the data of each side on its grid."""
        sides = []
        for axis, pair in enumerate(_sides(boundary, len(self.shape), "boundary")):
            if self._periodic[axis]:
                if isinstance(boundary, list | tuple) and any(
                    callable(x) or np.any(x) for x in pair
                ):
                    raise ValueError(f"axis {axis} is periodic, so it has no data at its ends")
                pair = (0.0, 0.0)
            sides.append([_sample(x, *self._side(axis, end)) for end, x in enumerate(pair)])
        return sides

    def _side(self, axis: int, end: int) -> tuple[list[Array], tuple[int, ...]]:
        """Coordinates of the points of a side, and its shape."""
        coordinates = [
            x.squeeze(axis) if len(self.shape) > 1 else x[0] for x in self._full(axis, end)
        ]
        return coordinates, self.shape[:axis] + self.shape[axis + 1 :]

    def _full(self, axis: int, end: int) -> list[Array]:
        return [np.take(x, [-end], axis) if k == axis else x for k, x in enumerate(self.grid)]

    def _lift(self, sides: list[list[NDArray[Any]]]) -> NDArray[Any] | None:
        """Coefficients of a function with the values of the Dirichlet sides, or None if zero."""
        fixed = [
            [end for end in (0, 1) if self.boundaries[axis][end] == "dirichlet"]
            for axis in range(len(self.shape))
        ]
        if not any(np.any(sides[axis][end]) for axis, ends in enumerate(fixed) for end in ends):
            return None
        kind = np.result_type(*(data for pair in sides for data in pair), np.float64)
        total, count = np.zeros(self.shape, dtype=kind), np.zeros(self.shape)
        for axis, ends in enumerate(fixed):
            for end in ends:
                region = (slice(None),) * axis + (-end,)
                total[region] += sides[axis][end]
                count[region] += 1
        total /= np.maximum(count, 1)
        # Along each axis, add what is missing at its ends.
        lift = np.zeros_like(total)
        for axis, ends in enumerate(fixed):
            a, b = self.domain[axis]
            x = (self.grid[axis] - a) / (b - a)
            missing = total - lift
            for end in ends:
                shape = np.ones_like(x) if len(ends) == 1 else x if end else 1 - x
                lift += shape * np.take(missing, [-end], axis)
        return self._coefficients(lift, self._periodic)

    def _load(self, coefficients: NDArray[Any], sides: list[list[NDArray[Any]]]) -> list[Any]:
        """Integrals of a source times each mode, and the ones of the data with a derivative."""
        mass = [axis.mass for axis in self._axes]
        parts = [_apply(mass, coefficients)]
        for k, axis in enumerate(self._axes):
            for end, data in enumerate(sides[k]):
                if self.boundaries[k][end] != "dirichlet" and np.any(data):
                    others = self._periodic[:k] + self._periodic[k + 1 :]
                    flux = self._coefficients(data, others)
                    flux = _apply([*mass[:k], *mass[k + 1 :]], flux)
                    parts.append(np.moveaxis(np.multiply.outer(axis.ends[end], flux), 0, k))
        return parts


def _sample(data: Data, coordinates: Sequence[Array], shape: tuple[int, ...]) -> NDArray[Any]:
    """Values of a source or of the data of a side at some points."""
    values = np.asarray(data(*coordinates) if callable(data) else data)
    if not np.all(np.isfinite(values)):
        raise ValueError("the data must be finite")
    try:
        return np.broadcast_to(values, shape)
    except ValueError:
        raise ValueError(f"the data have shape {values.shape}, the grid has {shape}") from None


def _divide(
    parts: Sequence[NDArray[Any]], eigenvalues: Array, shift: complex, scale: float
) -> NDArray[Any]:
    """Add the parts of the right-hand side, and divide each mode by its eigenvalue."""
    projection = np.sum(parts, axis=0)
    divisor = eigenvalues + shift
    singular = np.abs(divisor) < 1e-11 * scale
    if np.any(singular):
        size = max(float(np.abs(part).max()) for part in parts)
        if np.abs(projection[singular]).max() > 1e-8 * size:
            raise ValueError(
                "there is no solution: the shift is minus an eigenvalue, and the data "
                "excite its mode"
            )
        projection = np.where(singular, 0, projection)
        divisor = np.where(singular, 1, divisor)
    return np.asarray(projection / divisor)


def _axis(length: float, degree: int, ends: Sequence[Boundary]) -> _Axis:
    """Solve the eigenvalue problem of one axis."""
    n = np.arange(degree + 1)
    integrals = length / 2 * _integrals(2 * degree + 1)
    # T_i T_j = (T_{i+j} + T_{|i-j|}) / 2
    mass = (integrals[n[:, None] + n] + integrals[np.abs(n[:, None] - n)]) / 2
    # T_j' = 2 j (T_{j-1} + T_{j-3} + ...), with half of T_0
    derivative = np.where((n > n[:, None]) & ((n + n[:, None]) % 2 == 1), 2.0 * n, 0.0)
    derivative[0] /= 2
    derivative *= 2 / length
    stiffness = derivative.T @ mass @ derivative
    values = (-1.0) ** n, np.ones(degree + 1)
    for boundary, value in zip(ends, values, strict=True):
        if isinstance(boundary, Robin):
            stiffness += boundary.coefficient * np.outer(value, value)

    # T_{n+2} - T_n is zero at both ends. The free ends need one more function each.
    identity = np.eye(degree + 1)
    basis = identity[:, 2:] - identity[:, :-2]
    free = [boundary != "dirichlet" for boundary in ends]
    if all(free):
        basis = np.hstack([identity[:, :2], basis])
    elif any(free):
        basis = np.hstack([identity[:, :1] + (1 if free[1] else -1) * identity[:, 1:2], basis])

    # The inverses of the eigenvalues come from (mass) v = mu (stiffness + shift mass) v.
    # This keeps the small eigenvalues accurate for any degree.
    small_mass, small = basis.T @ mass @ basis, basis.T @ stiffness @ basis
    lowest = min([0.0, *(b.coefficient for b in ends if isinstance(b, Robin))])
    shift = 4 * lowest**2 + (1 - 4 * lowest * length) / length**2 if any(free) else 0.0
    small = small + shift * small_mass
    scale = 1 / np.sqrt(np.diag(small))
    inverse, vectors = eigh(scale[:, None] * small_mass * scale, scale[:, None] * small * scale)
    inverse, vectors = inverse[::-1], vectors[:, ::-1]
    modes = basis @ (scale[:, None] * vectors) / np.sqrt(inverse)
    # The first point inside sets the sign.
    modes *= np.where(np.cos(n * np.arccos(-np.cos(np.pi / degree))) @ modes < 0, -1.0, 1.0)
    return _Axis(
        eigenvalues=1 / inverse - shift,
        modes=modes,
        mass=modes.T @ mass,
        stiffness=modes.T @ stiffness,
        ends=(values[0] @ modes, values[1] @ modes),
    )


def _periodic_axis(length: float, degree: int) -> _Axis:
    """Sines and cosines, which are the modes of a periodic axis."""
    harmonics = (np.arange(degree + 1) + 1) // 2
    eigenvalues = (2 * np.pi * harmonics / length) ** 2
    squares = np.where(harmonics > 0, length / 2, length)
    ends = np.zeros(degree + 1)
    return _Axis(
        eigenvalues=eigenvalues,
        modes=1 / np.sqrt(squares),
        mass=np.sqrt(squares),
        stiffness=np.sqrt(squares) * eigenvalues,
        ends=(ends, ends),
    )


def _apply(matrices: Sequence[Array], tensor: NDArray[Any]) -> NDArray[Any]:
    """Multiply each axis of a tensor by a matrix, or by a vector if it is diagonal."""
    for axis, matrix in enumerate(matrices):
        if matrix.ndim == 1:
            tensor = tensor * _along(matrix, axis, tensor.ndim)
            continue
        tensor = np.moveaxis(np.tensordot(matrix, tensor, axes=(1, axis)), 0, axis)
    return tensor


def _sides(value: Any, ndim: int, name: str) -> list[tuple[Any, Any]]:
    """Pair of values of each axis, from one for all, one per axis, or pairs."""
    if not isinstance(value, list | tuple):
        return [(value, value)] * ndim
    if ndim == 1 and len(value) == 2:
        value = [tuple(value)]
    if len(value) != ndim:
        raise ValueError(f"{name} must have one entry per axis, got {len(value)}")
    pairs = []
    for entry in value:
        pair = tuple(entry) if isinstance(entry, list | tuple) else (entry, entry)
        if len(pair) != 2:
            raise ValueError(f"an axis has two ends, got {len(pair)} values in {name}")
        pairs.append(pair)
    return pairs
