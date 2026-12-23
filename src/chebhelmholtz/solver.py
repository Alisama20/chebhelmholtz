"""Direct solver of the Poisson and Helmholtz equations in a box."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from chebhelmholtz.box import Boundary, Box, Data, _apply
from chebhelmholtz.function import Array, Function, _along

__all__ = ["Helmholtz"]


class Helmholtz(Box):
    r"""Solver of :math:`-\nabla^2 u + s\,u = f` in a box, in any number of dimensions.

    The result is a polynomial. If the solution is smooth, the error falls faster
    than any power of the degree. At a corner it is smooth only if the data of the
    sides and the source agree there. The solver keeps its matrices, so each
    :meth:`solve` is fast, also with a different :math:`s`.

    Parameters
    ----------
    domain
        Pair of ends of each axis, or one pair in one dimension.
    degree
        Degree of the polynomials: one number, or one per axis. Along a periodic
        axis it is the number of sines and cosines, which must be even.
    boundaries
        Condition at the sides of the box: ``"dirichlet"`` for the value,
        ``"neumann"`` for the outward derivative, or :class:`Robin`. One for all
        the sides, or one per axis. The one of an axis can be a pair, for its two
        ends. An axis can also be ``"periodic"``.

    Attributes
    ----------
    domain, degree, boundaries
        The parameters, with one entry per axis.
    shape
        Number of points of the grid along each axis.
    grid
        Points where the solver takes the data, with one array per axis. They
        broadcast together, so ``f(*solver.grid)`` has the shape of the grid.

    Examples
    --------
    >>> import numpy as np
    >>> solver = Helmholtz([(0, 1), (0, 1)], degree=20)
    >>> x, y = solver.grid
    >>> u = solver.solve(2 * np.pi**2 * np.sin(np.pi * x) * np.sin(np.pi * y))
    >>> print(round(float(u(0.5, 0.5)), 12))
    1.0
    """

    def __init__(
        self,
        domain: Sequence[tuple[float, float]] | tuple[float, float],
        degree: int | Sequence[int],
        boundaries: Boundary | Sequence[Boundary | Sequence[Boundary]] = "dirichlet",
    ) -> None:
        super().__init__(domain, degree, boundaries)
        ndim = len(self.domain)
        self._eigenvalues = np.asarray(
            sum(_along(axis.eigenvalues, k, ndim) for k, axis in enumerate(self._axes))
        )

    def solve(
        self,
        source: Data = 0.0,
        shift: complex = 0.0,
        boundary: Data | Sequence[Data | Sequence[Data]] = 0.0,
    ) -> Function:
        r"""Solve the equation.

        Parameters
        ----------
        source
            Function :math:`f`: a number, an array with the values on the grid, or
            a function of the coordinates.
        shift
            Number :math:`s`. Zero is the equation of Poisson. For
            :math:`\nabla^2 u + k^2 u = -f` it is :math:`-k^2`. It can be complex.
        boundary
            Right-hand side of the conditions at the sides, given as
            ``boundaries``: one for all the sides, a list with one per axis, or
            pairs for the two ends. Each one is a number, a function of the
            coordinates, or an array with the values on the grid of the side. A
            periodic axis has none: use zero in a list.

            Where two sides with different values meet, the solver takes the
            mean. The solution is not smooth there, and the error falls slowly.

        Returns
        -------
        Function
            The solution. If there are several, the one without the modes that can
            be added to it. For a Neumann problem with zero shift, that is the one
            of zero mean.

        Raises
        ------
        ValueError
            If there is no solution, because the shift is minus an eigenvalue and
            the data excite its mode.
        """
        values = self._sample(source, self.grid, self.shape)
        coefficients = self._coefficients(values, self._periodic)
        sides = self._sample_sides(boundary)
        lift = self._lift(sides)
        parts = self._load(coefficients if lift is None else coefficients - shift * lift, sides)
        if lift is not None:
            mass = [axis.mass for axis in self._axes]
            for k, axis in enumerate(self._axes):
                parts.append(-_apply([*mass[:k], axis.stiffness, *mass[k + 1 :]], lift))
        projection = np.sum(parts, axis=0)
        divisor = self._eigenvalues + shift
        scale = max(abs(shift), sum((np.pi / (b - a)) ** 2 for a, b in self.domain))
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
        result = _apply([axis.modes for axis in self._axes], projection / divisor)
        result = result if lift is None else result + lift
        return Function(result, self.domain, self._periodic)

    def modes(self, count: int) -> tuple[Array, list[Function]]:
        r"""Return the first modes of the box, :math:`-\nabla^2 u = \lambda u`.

        The modes satisfy the conditions at the sides with zero data, and the
        integral of their square is one. Along each axis, about half of the modes of
        the solver are accurate. Compare two degrees if you need many.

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
        if not 0 < count <= self._eigenvalues.size:
            raise ValueError(f"there are {self._eigenvalues.size} modes, got {count}")
        order = np.argsort(self._eigenvalues, axis=None, kind="stable")[:count]
        functions = []
        for index in order:
            single = np.zeros(self._eigenvalues.shape)
            single.flat[index] = 1
            coefficients = _apply([axis.modes for axis in self._axes], single)
            functions.append(Function(coefficients, self.domain, self._periodic))
        return self._eigenvalues.ravel()[order], functions
