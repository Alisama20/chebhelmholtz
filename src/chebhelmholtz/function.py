"""Functions in a box as sums of Chebyshev polynomials."""

from __future__ import annotations

from collections.abc import Sequence
from functools import cached_property
from typing import Any

import numpy as np
from numpy.polynomial import chebyshev
from numpy.typing import ArrayLike, NDArray
from scipy.fft import dct

__all__ = ["Function"]

Array = NDArray[np.float64]
Domain = tuple[tuple[float, float], ...]


class Function:
    r"""Function in a box, as a sum of products of Chebyshev polynomials.

    In one dimension it is :math:`u(x) = \sum_n c_n T_n(\xi)`, where
    :math:`\xi` goes from -1 to 1 in the domain. Calling it gives its values
    at any points: ``u(x, y)``.

    Parameters
    ----------
    coefficients
        Coefficients :math:`c`, with one axis per dimension.
    domain
        Pair of ends of each axis.

    Examples
    --------
    >>> import numpy as np
    >>> x = Function.grid_of([(0, 2)], [8])[0]
    >>> u = Function.from_values(x**3, [(0, 2)])
    >>> print(round(float(u(1.5)), 12), round(float(u.derivative()(1.5)), 12))
    3.375 6.75
    >>> print(round(u.integral(), 12))
    4.0
    """

    def __init__(self, coefficients: ArrayLike, domain: Sequence[tuple[float, float]]) -> None:
        self.coefficients: NDArray[Any] = np.asarray(coefficients)
        self.domain: Domain = tuple((float(a), float(b)) for a, b in domain)
        if self.coefficients.ndim != len(self.domain):
            raise ValueError(
                f"there are {self.coefficients.ndim} axes of coefficients "
                f"and {len(self.domain)} in the domain"
            )

    @classmethod
    def from_values(cls, values: ArrayLike, domain: Sequence[tuple[float, float]]) -> Function:
        """Interpolate values on the grid of :meth:`grid_of`."""
        coefficients = np.asarray(values)
        for axis, n in enumerate(coefficients.shape):
            coefficients = dct(coefficients, type=1, axis=axis) / (n - 1)
            weights = (-1.0) ** np.arange(n)
            weights[[0, -1]] /= 2
            coefficients = coefficients * _along(weights, axis, coefficients.ndim)
        return cls(coefficients, domain)

    @staticmethod
    def grid_of(
        domain: Sequence[tuple[float, float]], degree: Sequence[int]
    ) -> tuple[NDArray[np.float64], ...]:
        """Chebyshev points of a box, with one array per axis. They broadcast together."""
        axes = [
            (a + b) / 2 - (b - a) / 2 * np.cos(np.pi * np.arange(n + 1) / n)
            for (a, b), n in zip(domain, degree, strict=True)
        ]
        for points, (a, b) in zip(axes, domain, strict=True):
            points[[0, -1]] = a, b
        return tuple(np.meshgrid(*axes, indexing="ij", sparse=True))

    @property
    def grid(self) -> tuple[NDArray[np.float64], ...]:
        """Chebyshev points of the function, with one array per axis."""
        return self.grid_of(self.domain, [n - 1 for n in self.coefficients.shape])

    @cached_property
    def values(self) -> NDArray[Any]:
        """Values on the grid."""
        values = self.coefficients
        for axis, n in enumerate(values.shape):
            weights = (-1.0) ** np.arange(n) / 2
            weights[[0, -1]] *= 2
            values = dct(values * _along(weights, axis, values.ndim), type=1, axis=axis)
        return values

    @property
    def tail(self) -> float:
        """Size of the last two coefficients of each axis, over that of the largest one.

        It estimates the relative error of the function. If it is larger than
        the error you need, use a higher degree.
        """
        sizes = np.abs(self.coefficients)
        last = max(float(np.take(sizes, [-2, -1], axis).max()) for axis in range(sizes.ndim))
        largest = float(sizes.max())
        return last / largest if largest else 0.0

    def __call__(self, *coordinates: ArrayLike) -> NDArray[Any]:
        """Evaluate the function.

        Parameters
        ----------
        *coordinates
            One array per axis. They are broadcast together.
        """
        if len(coordinates) != len(self.domain):
            raise ValueError(f"the function has {len(self.domain)} coordinates")
        points = [self._reference(x, axis) for axis, x in enumerate(coordinates)]
        shape = np.broadcast_shapes(*(x.shape for x in points))
        points = [x.reshape((1,) * (len(shape) - x.ndim) + x.shape) for x in points]
        varying = [[k for k, n in enumerate(x.shape) if n > 1] for x in points]
        order = [k for axes in varying for k in axes]
        if len(order) == len(set(order)):
            # A grid: each axis of the result comes from one coordinate.
            result = self.coefficients
            for x in reversed(points):
                table = chebyshev.chebvander(x.ravel(), result.shape[-1] - 1)
                result = np.tensordot(table, result, axes=(1, -1))
            result = result.reshape([shape[k] for k in order])
            ones = [k for k in range(len(shape)) if k not in order]
            result = result.reshape(result.shape + (1,) * len(ones))
            return np.asarray(np.moveaxis(result, range(len(shape)), order + ones))
        flat = [np.broadcast_to(x, shape).ravel() for x in points]
        values = np.empty(flat[0].size, dtype=self.coefficients.dtype)
        block = max(1, 2**22 // max(1, self.coefficients.size // self.coefficients.shape[0]))
        for start in range(0, values.size, block):
            part = slice(start, start + block)
            table = chebyshev.chebvander(flat[0][part], self.coefficients.shape[0] - 1)
            partial = np.tensordot(table, self.coefficients, axes=(1, 0))
            for x in flat[1:]:
                table = chebyshev.chebvander(x[part], partial.shape[1] - 1)
                partial = np.einsum("pn,pn...->p...", table, partial)
            values[part] = partial
        return values.reshape(shape)

    def derivative(self, axis: int = 0, order: int = 1) -> Function:
        """Differentiate along an axis.

        Parameters
        ----------
        axis
            Axis of the derivative.
        order
            Order of the derivative.
        """
        a, b = self.domain[axis]
        size = self.coefficients.shape[axis]
        result = chebyshev.chebder(self.coefficients, order, scl=2 / (b - a), axis=axis)
        padding = [(0, 0)] * result.ndim
        padding[axis] = (0, size - result.shape[axis])
        return Function(np.pad(result, padding), self.domain)

    def integral(self) -> Any:
        """Integrate over the box."""
        result = self.coefficients
        for a, b in self.domain:
            result = np.tensordot((b - a) / 2 * _integrals(result.shape[0]), result, axes=(0, 0))
        return result.item()

    def _reference(self, x: ArrayLike, axis: int) -> Array:
        a, b = self.domain[axis]
        reference = (2 * np.asarray(x, dtype=np.float64) - a - b) / (b - a)
        if not np.all(np.abs(reference) <= 1 + 1e-12):
            raise ValueError(f"the points must be between {a:g} and {b:g} along axis {axis}")
        return np.clip(reference, -1, 1)


def _integrals(count: int) -> Array:
    """Integrals of the first Chebyshev polynomials from -1 to 1."""
    result = np.zeros(count)
    result[::2] = 2 / (1 - np.arange(0, count, 2) ** 2.0)
    return result


def _along(vector: Array, axis: int, ndim: int) -> Array:
    """Reshape a vector so that it broadcasts along an axis."""
    return vector.reshape([-1 if k == axis else 1 for k in range(ndim)])
