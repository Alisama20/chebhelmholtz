"""Functions in a box as sums of Chebyshev polynomials, or sines and cosines."""

from __future__ import annotations

from collections.abc import Sequence
from functools import cached_property
from typing import Any

import numpy as np
from numpy.polynomial import chebyshev
from numpy.typing import ArrayLike, NDArray
from scipy.fft import dct, fft, ifft

__all__ = ["Function"]

Array = NDArray[np.float64]
Domain = tuple[tuple[float, float], ...]


class Function:
    r"""Function in a box, as a sum of products of Chebyshev polynomials.

    In one dimension it is :math:`u(x) = \sum_n c_n T_n(\xi)`, where
    :math:`\xi` goes from -1 to 1 in the domain. Calling it gives its values
    at any points: ``u(x, y)``.

    Along a periodic axis of length :math:`L`, the functions are 1,
    :math:`\cos\theta`, :math:`\sin\theta`, :math:`\cos 2\theta`,
    :math:`\sin 2\theta`..., where :math:`\theta = 2\pi(x - a)/L`.

    Parameters
    ----------
    coefficients
        Coefficients :math:`c`, with one axis per dimension.
    domain
        Pair of ends of each axis.
    periodic
        Whether each axis is periodic. By default none is.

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

    def __init__(
        self,
        coefficients: ArrayLike,
        domain: Sequence[tuple[float, float]],
        periodic: Sequence[bool] | None = None,
    ) -> None:
        self.coefficients: NDArray[Any] = np.asarray(coefficients)
        self.domain: Domain = tuple((float(a), float(b)) for a, b in domain)
        if self.coefficients.ndim != len(self.domain):
            raise ValueError(
                f"there are {self.coefficients.ndim} axes of coefficients "
                f"and {len(self.domain)} in the domain"
            )
        self.periodic = _flags(periodic, len(self.domain))
        for n, wraps in zip(self.coefficients.shape, self.periodic, strict=True):
            if wraps and n % 2 == 0:
                raise ValueError(f"a periodic axis has an odd number of coefficients, got {n}")

    @classmethod
    def from_values(
        cls,
        values: ArrayLike,
        domain: Sequence[tuple[float, float]],
        periodic: Sequence[bool] | None = None,
    ) -> Function:
        """Interpolate values on the grid of :meth:`grid_of`."""
        coefficients = np.asarray(values)
        flags = _flags(periodic, coefficients.ndim)
        for axis, wraps in enumerate(flags):
            coefficients = _coefficients(coefficients, axis, wraps)
        return cls(coefficients, domain, periodic)

    @staticmethod
    def grid_of(
        domain: Sequence[tuple[float, float]],
        degree: Sequence[int],
        periodic: Sequence[bool] | None = None,
    ) -> tuple[NDArray[np.float64], ...]:
        """Points of a box, with one array per axis. They broadcast together.

        They are the Chebyshev points, or uniform points along a periodic axis. The
        uniform ones include the first end and not the second, which is the same.
        """
        axes = []
        flags = _flags(periodic, len(domain))
        for (a, b), n, wraps in zip(domain, degree, flags, strict=True):
            if wraps:
                axes.append(a + (b - a) * np.arange(n + 1) / (n + 1))
                continue
            points = (a + b) / 2 - (b - a) / 2 * np.cos(np.pi * np.arange(n + 1) / n)
            points[[0, -1]] = a, b
            axes.append(points)
        return tuple(np.meshgrid(*axes, indexing="ij", sparse=True))

    @property
    def grid(self) -> tuple[NDArray[np.float64], ...]:
        """Points of :meth:`grid_of` for the function, with one array per axis."""
        degree = [n - 1 for n in self.coefficients.shape]
        return self.grid_of(self.domain, degree, self.periodic)

    @cached_property
    def values(self) -> NDArray[Any]:
        """Values on the grid."""
        values = self.coefficients
        for axis, wraps in enumerate(self.periodic):
            values = _values(values, axis, wraps)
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
            for axis in reversed(range(len(points))):
                table = self._table(points[axis].ravel(), axis)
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
            table = self._table(flat[0][part], 0)
            partial = np.tensordot(table, self.coefficients, axes=(1, 0))
            for axis, x in enumerate(flat[1:], start=1):
                table = self._table(x[part], axis)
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
        result = _derivative(self.coefficients, axis, self.periodic[axis], b - a, order)
        return Function(result, self.domain, self.periodic)

    def integral(self) -> Any:
        """Integrate over the box."""
        result = self.coefficients
        for (a, b), wraps in zip(self.domain, self.periodic, strict=True):
            if wraps:
                result = (b - a) * result[0]
            else:
                weights = (b - a) / 2 * _integrals(result.shape[0])
                result = np.tensordot(weights, result, axes=(0, 0))
        return result.item()

    def _table(self, reference: Array, axis: int) -> Array:
        return _table(reference, self.coefficients.shape[axis], self.periodic[axis])

    def _reference(self, x: ArrayLike, axis: int) -> Array:
        return _reference(x, self.domain[axis], self.periodic[axis], f"axis {axis}")


def _reference(x: ArrayLike, ends: tuple[float, float], periodic: bool, name: str) -> Array:
    """Coordinate from -1 to 1 along an axis, or the angle if it is periodic."""
    a, b = ends
    if periodic:
        turns = (np.asarray(x, dtype=np.float64) - a) / (b - a)
        if not np.all(np.isfinite(turns)):
            raise ValueError(f"the points must be finite along {name}")
        return np.asarray(2 * np.pi * (turns - np.floor(turns)))
    reference = (2 * np.asarray(x, dtype=np.float64) - a - b) / (b - a)
    if not np.all(np.abs(reference) <= 1 + 1e-12):
        raise ValueError(f"the points must be between {a:g} and {b:g} along {name}")
    return np.clip(reference, -1, 1)


def _table(reference: Array, size: int, periodic: bool) -> Array:
    """Values of the functions of an axis, with one row per point."""
    return _fourier(reference, size) if periodic else _chebyshev(reference, size)


def _coefficients(values: NDArray[Any], axis: int, periodic: bool) -> NDArray[Any]:
    """Coefficients along an axis, from the values on its grid."""
    if periodic:
        return _to_fourier(values, axis)
    n = values.shape[axis]
    weights = np.asarray((-1.0) ** np.arange(n), dtype=np.float64)
    weights[[0, -1]] /= 2
    result = dct(values, type=1, axis=axis) / (n - 1)
    return np.asarray(result * _along(weights, axis % values.ndim, values.ndim))


def _values(coefficients: NDArray[Any], axis: int, periodic: bool) -> NDArray[Any]:
    """Values on the grid of an axis. It is the inverse of :func:`_coefficients`."""
    if periodic:
        return _from_fourier(coefficients, axis)
    n, ndim = coefficients.shape[axis], coefficients.ndim
    weights = np.asarray((-1.0) ** np.arange(n) / 2, dtype=np.float64)
    weights[[0, -1]] *= 2
    return np.asarray(dct(coefficients * _along(weights, axis % ndim, ndim), type=1, axis=axis))


def _derivative(
    coefficients: NDArray[Any], axis: int, periodic: bool, length: float, order: int = 1
) -> NDArray[Any]:
    """Coefficients of the derivative along an axis."""
    size = coefficients.shape[axis]
    result = np.moveaxis(coefficients, axis, 0)
    if periodic:
        harmonics = (2 * np.pi / length * np.arange(1, size // 2 + 1)).reshape(
            [-1] + [1] * (result.ndim - 1)
        )
        for _ in range(order):
            previous, result = result, np.zeros_like(result, dtype=np.result_type(result, 1.0))
            result[1::2] = harmonics * previous[2::2]
            result[2::2] = -harmonics * previous[1::2]
        return np.moveaxis(result, 0, axis)
    result = chebyshev.chebder(result, order, scl=2 / length)
    padding = [(0, size - len(result))] + [(0, 0)] * (result.ndim - 1)
    return np.moveaxis(np.pad(result, padding), 0, axis)


def _integrals(count: int) -> Array:
    """Integrals of the first Chebyshev polynomials from -1 to 1."""
    result = np.zeros(count)
    result[::2] = 2 / (1 - np.arange(0, count, 2) ** 2.0)
    return result


def _along(vector: Array, axis: int, ndim: int) -> Array:
    """Reshape a vector so that it broadcasts along an axis."""
    return vector.reshape([-1 if k == axis else 1 for k in range(ndim)])


def _flags(periodic: Sequence[bool] | None, ndim: int) -> tuple[bool, ...]:
    flags = (False,) * ndim if periodic is None else tuple(bool(wraps) for wraps in periodic)
    if len(flags) != ndim:
        raise ValueError(f"periodic must have one value per axis, got {len(flags)}")
    return flags


def _chebyshev(reference: Array, size: int) -> Array:
    """Chebyshev polynomials at some points, with one column each."""
    return np.asarray(chebyshev.chebvander(reference, size - 1))


def _fourier(angle: Array, size: int) -> Array:
    """1, cos, sin, cos 2, sin 2... at some angles, with one column each."""
    table = np.ones((angle.size, size))
    phase = angle[:, None] * np.arange(1, size // 2 + 1)
    table[:, 1::2] = np.cos(phase)
    table[:, 2::2] = np.sin(phase)
    return table


def _to_fourier(values: NDArray[Any], axis: int) -> NDArray[Any]:
    """Coefficients of the functions of :func:`_fourier`, from values at uniform angles."""
    n = values.shape[axis]
    if n % 2 == 0:
        raise ValueError(f"a periodic axis has an odd number of points, got {n}")
    waves = np.moveaxis(fft(values, axis=axis), axis, -1) / n
    result = np.empty_like(waves)
    plus, minus = waves[..., 1 : n // 2 + 1], waves[..., : n // 2 : -1]
    result[..., 0] = waves[..., 0]
    result[..., 1::2] = plus + minus
    result[..., 2::2] = 1j * (plus - minus)
    result = np.moveaxis(result, -1, axis)
    return np.asarray(result if np.iscomplexobj(values) else result.real)


def _from_fourier(coefficients: NDArray[Any], axis: int) -> NDArray[Any]:
    """Values at uniform angles. It is the inverse of :func:`_to_fourier`."""
    c = np.moveaxis(coefficients, axis, -1)
    n = c.shape[-1]
    waves = np.empty(c.shape, dtype=np.complex128)
    waves[..., 0] = c[..., 0]
    waves[..., 1 : n // 2 + 1] = (c[..., 1::2] - 1j * c[..., 2::2]) / 2
    waves[..., : n // 2 : -1] = (c[..., 1::2] + 1j * c[..., 2::2]) / 2
    values = np.moveaxis(ifft(waves, axis=-1) * n, -1, axis)
    return np.asarray(values if np.iscomplexobj(coefficients) else values.real)
