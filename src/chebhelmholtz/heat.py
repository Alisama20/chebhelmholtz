"""Heat in round bodies with layers, such as batteries, pipes and cans."""

from __future__ import annotations

import operator
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.linalg import eigh
from scipy.optimize import minimize_scalar

from chebhelmholtz.function import Array

__all__ = ["Film", "FoundFilm", "Layer", "RoundBody"]

Input = ArrayLike | Callable[[Array], ArrayLike]
_SIDES = ("side", "bottom", "top", "bore")


@dataclass(frozen=True)
class Layer:
    """One layer of a :class:`RoundBody`, in SI units or in any others.

    Parameters
    ----------
    thickness
        Thickness along the radius.
    conductivity
        Thermal conductivity: one number, or one along the radius and one along the axis.
    capacity
        Heat that a unit of volume needs for one degree: the density times the specific
        heat.
    heated
        Heat that a unit of volume makes, relative to the one of the other layers. With
        zero the layer makes no heat.
    contact
        Thermal resistance of a unit of area between this layer and the one inside it.
    """

    thickness: float
    conductivity: float | tuple[float, float]
    capacity: float
    heated: float = 1.0
    contact: float = 0.0

    def __post_init__(self) -> None:
        if np.shape(self.conductivity) not in ((), (2,)):
            raise ValueError(
                "the conductivity is one number, or two: along the radius and the axis"
            )
        if not min(self.thickness, self.capacity, *np.ravel(self.conductivity)) > 0:
            raise ValueError("the thickness, the conductivity and the capacity must be positive")
        if not min(self.heated, self.contact) >= 0:
            raise ValueError("heated and contact cannot be negative")


class _Part(NamedTuple):
    """A layer along the radius."""

    inner: float
    outer: float
    functions: NDArray[np.intp]  # its functions. The first and the last one are its two sides.


class RoundBody:
    r"""Body with the shape of a cylinder, with layers and maybe a hole, that conducts heat.

    The temperature :math:`T(r, z, t)` is the solution of

    .. math:: C\,\partial_t T = \nabla\cdot(k\,\nabla T) + q

    and each side loses :math:`h\,(T - T_\text{air})` per unit of area. It is a polynomial
    of :math:`r` in each layer and of :math:`z`. The modes of the body are calculated
    once. Each one then follows its own exact formula in time, so the steps can be long.

    Parameters
    ----------
    layers
        Layers from the inside to the outside.
    height
        Length along the axis, which goes from 0 to this number.
    cooling
        Coefficient :math:`h` of each side: ``"side"`` is the round one, ``"bottom"`` and
        ``"top"`` are the ends, and ``"bore"`` is the surface of the hole. The sides that
        are not given are insulated. A large number fixes the temperature of a side.
    bore
        Radius of the hole.
    degree
        Degree of the polynomials along the radius in each layer, and along the axis.

    Attributes
    ----------
    capacity
        Heat that the whole body needs for one degree.
    time_constant
        Time that the slowest mode takes to fall to 1/e. After some four or five times this
        one, the body is in equilibrium.

    Examples
    --------
    A wire that makes 10 W. In equilibrium they leave through its side:

    >>> wire = RoundBody([Layer(0.001, 400, 3.4e6)], 1.0, {"side": 20})
    >>> film = wire.steady(power=10)
    >>> print(round(float(film.leaving("side")), 9))
    10.0
    """

    def __init__(
        self,
        layers: Sequence[Layer],
        height: float,
        cooling: Mapping[str, float],
        bore: float = 0.0,
        degree: tuple[int, int] = (16, 12),
    ) -> None:
        self.layers = tuple(layers)
        self.height, self.bore = float(height), float(bore)
        self.degree = operator.index(degree[0]), operator.index(degree[1])
        if not self.layers or not self.height > 0 or not self.bore >= 0:
            raise ValueError(
                "a body needs a layer, a positive height and a bore that is zero or more"
            )
        if unknown := set(cooling) - set(_SIDES):
            raise ValueError(f"the sides are {', '.join(_SIDES)}, got {', '.join(sorted(unknown))}")
        self.cooling = {side: float(cooling.get(side, 0.0)) for side in _SIDES}
        if not min(self.cooling.values()) >= 0:
            raise ValueError("the cooling cannot be negative")
        if self.degree[0] < 1 or self.degree[1] < 0:
            raise ValueError(f"the degrees are too small: {self.degree}")
        parts: list[_Part] = []
        start, radius = 0, self.bore
        for layer in self.layers:
            if parts and not layer.contact:
                start -= 1  # both layers share the function of the side between them
            index = np.arange(start, start + self.degree[0] + 1)
            parts.append(_Part(radius, radius + layer.thickness, index))
            start, radius = start + index.size, radius + layer.thickness
        self._parts, self.radius = tuple(parts), radius
        self._size = start
        self._calculate_modes()

    def _calculate_modes(self) -> None:
        size = self._size
        t, weights = np.polynomial.legendre.leggauss(self.degree[1] + 1)
        weights = weights * self.height / 2
        along, slopes = _legendre(t, self.degree[1])
        slopes = slopes * 2 / self.height
        mass_along, bend_along = (along * weights) @ along.T, (slopes * weights) @ slopes.T
        line = along @ weights
        ends = _legendre(np.array([-1.0, 1.0]), self.degree[1])[0].T

        across, ring = np.zeros((2, size, size))
        heated, plain = np.zeros((2, size))
        mass, stiffness = np.zeros((2, size * line.size, size * line.size))
        for layer, part in zip(self.layers, self._parts, strict=True):
            radial, axial = np.broadcast_to(layer.conductivity, 2)
            _, weights, values, slopes = _sample(part, self.degree[0] + 1)
            where = np.ix_(part.functions, part.functions)
            square = np.zeros((size, size))
            square[where] = (values * weights) @ values.T
            across[where] += radial * (slopes * weights) @ slopes.T
            ring += square
            plain[part.functions] += values @ weights
            heated[part.functions] += layer.heated * (values @ weights)
            mass += np.kron(layer.capacity * square, mass_along)
            stiffness += np.kron(axial * square, bend_along)
            if layer.contact and part is not self._parts[0]:
                jump = np.zeros(size)
                jump[part.functions[0] - 1], jump[part.functions[0]] = -1, 1
                across += 2 * np.pi * part.inner / layer.contact * np.outer(jump, jump)

        # The air of each side gives heat to the functions that are not zero there.
        load = {}
        for side, radius, place in (("side", self.radius, size - 1), ("bore", self.bore, 0)):
            edge = np.zeros(size)
            edge[place] = 2 * np.pi * radius * self.cooling[side]
            across[place, place] += edge[place]
            load[side] = np.kron(edge, line)
        for side, end in zip(("bottom", "top"), ends, strict=True):
            stiffness += self.cooling[side] * np.kron(ring, np.outer(end, end))
            load[side] = self.cooling[side] * np.kron(plain, end)
        stiffness += np.kron(across, mass_along)

        # The inverses of the rates come from (mass) v = mu (stiffness + shift mass) v, which
        # keeps the slowest ones accurate. Without cooling the slowest rate is zero.
        cooled = any(self.cooling.values())
        fastest = max(np.max(x.conductivity) / x.capacity for x in self.layers)
        shift = 0.0 if cooled else fastest / max(self.radius, self.height) ** 2
        stiffness += shift * mass
        scale = 1 / np.sqrt(np.diag(stiffness))
        inverse, modes = eigh(scale[:, None] * mass * scale, scale[:, None] * stiffness * scale)
        inverse, modes = inverse[::-1], modes[:, ::-1]
        self._decay = np.maximum(1 / inverse - shift, 0.0)
        self._modes = scale[:, None] * modes / np.sqrt(inverse)
        one = np.zeros(size)
        for part in self._parts:
            one[part.functions[[0, -1]]] = 1
        volume = float(heated @ one) * self.height
        power = np.kron(heated, line) / (volume or 1.0)
        # Axes: mode, and the input: the power and the air of each side.
        self._inputs = self._modes.T @ np.stack([power, *(load[side] for side in _SIDES)], axis=1)
        self._makes_heat = volume > 0
        # Amplitudes of the modes for one degree everywhere.
        unit = np.kron(one, np.eye(line.size)[0])
        self._degree = self._modes.T @ (mass @ unit)
        self.capacity = float(unit @ mass @ unit)
        self.time_constant = float(1 / self._decay[0]) if cooled else np.inf

    def heat(
        self,
        times: ArrayLike,
        power: Input = 0.0,
        ambient: Input | Mapping[str, Input] = 0.0,
        start: float | Callable[..., ArrayLike] | Film = 0.0,
    ) -> Film:
        """Calculate the temperature against the time.

        Parameters
        ----------
        times
            Times of the film, in increasing order. The first one is the start.
        power
            Heat that the whole body makes in a unit of time: a number, one value for each
            time, or a function of the time. It is a straight line between two times.
        ambient
            Temperature around the body, given as the power. It can also be a dictionary
            with the one of each side, for example the one of a cold plate.
        start
            Temperature at the first time: a number, a function of ``r`` and ``z``, or
            another film, which goes on from its last time.

        Returns
        -------
        Film
            The temperature at any point and at all the times.
        """
        times = _check_times(times)
        inputs = self._input(times, power, ambient)
        amplitudes = np.empty((times.size, self._decay.size))
        amplitudes[0] = self._project(start)
        sources = inputs @ self._inputs.T
        for i, (keep, first, second) in enumerate(self._steps(times)):
            amplitudes[i + 1] = keep * amplitudes[i] + first * sources[i] + second * sources[i + 1]
        return Film(self, times, amplitudes, inputs)

    def steady(self, power: float = 0.0, ambient: float | Mapping[str, float] = 0.0) -> Film:
        """Calculate the temperature in equilibrium. The film has only one time, infinity."""
        if not any(self.cooling.values()):
            raise ValueError("a body with all its sides insulated has no equilibrium")
        inputs = self._input(np.zeros(1), power, ambient)[0]
        return Film(self, np.array(np.inf), self._inputs @ inputs / self._decay, inputs)

    def find_power(
        self,
        times: ArrayLike,
        measured: ArrayLike,
        at: tuple[float, float] | Sequence[tuple[float, float]],
        ambient: Input | Mapping[str, Input] | None = None,
        start: float | Callable[..., ArrayLike] | Film | None = None,
        knots: int = 200,
    ) -> FoundFilm:
        r"""Find the heat that the body makes, and its temperature inside, from a thermometer.

        The power is a random walk, which is the smoothest one that explains the
        measurements. How fast it can change and the noise of the thermometer are the ones
        with the largest likelihood.

        Parameters
        ----------
        times
            Times of the measurements, in increasing order.
        measured
            Temperatures, with one row for each time and one column for each thermometer.
        at
            Place ``(r, z)`` of the thermometer, or a list with the ones of several.
        ambient
            As in :meth:`heat`. By default it is the temperature at the start, because the
            body rests there before an experiment.
        start
            As in :meth:`heat`. By default it is the first temperature that the
            thermometers measure, in the whole body.
        knots
            Largest number of points for the power, which is a straight line between them.

        Returns
        -------
        FoundFilm
            The film, with the power and the errors.
        """
        if not self._makes_heat:
            raise ValueError("no layer makes heat")
        times = _check_times(times)
        places = np.atleast_2d(np.asarray(at, dtype=np.float64))
        data = np.asarray(measured, dtype=np.float64)
        data = data[:, None] if data.ndim == 1 else data
        if places.shape[1:] != (2,) or data.shape != (times.size, len(places)):
            raise ValueError(
                f"{times.size} times and {len(places)} places need measurements with shape "
                f"{(times.size, len(places))}, got {np.shape(measured)}"
            )
        if not np.all(np.isfinite(data)):
            raise ValueError("the measurements must be finite")
        if start is None:
            start = float(data[0].mean())
        if ambient is None:
            if callable(start):
                raise ValueError("the start is not one number, so the ambient is needed")
            ambient = start
        base = self.heat(times, 0.0, ambient, start)
        picked = np.linspace(0, times.size - 1, min(knots, times.size)).round().astype(int)
        nodes = times[picked]
        hats = np.array([np.interp(times, nodes, row) for row in np.eye(nodes.size)]).T
        model = self._respond(times, hats, self._table(*places.T)).reshape(-1, nodes.size)
        rest = (data - base(*places.T)).ravel()

        # A random walk: a level that can be anything, and then independent steps.
        gaps = np.diff(nodes)
        walk = np.tril(np.ones((nodes.size,) * 2)) * np.sqrt(np.append(1e4 * gaps.sum(), gaps))
        left, sizes, right = np.linalg.svd(model @ walk, full_matrices=False)
        seen = left.T @ rest
        unseen = max(float(rest @ rest - seen @ seen), 0.0)

        def variance(log_ratio: float) -> float:
            spread = 1 + np.exp(log_ratio) * sizes**2
            return (float(np.sum(seen**2 / spread)) + unseen) / rest.size

        def cost(log_ratio: float) -> float:
            spread = 1 + np.exp(log_ratio) * sizes**2
            return rest.size * np.log(variance(log_ratio)) + float(np.log(spread).sum())

        middle = -2 * np.log(sizes[0])
        scan = middle + np.linspace(-10, 35, 46)
        best = scan[int(np.argmin([cost(x) for x in scan]))]
        best = float(minimize_scalar(cost, bounds=(best - 1, best + 1), method="bounded").x)
        noise, ratio = np.sqrt(variance(best)), np.exp(best)
        gain = ratio * sizes / (1 + ratio * sizes**2)
        found = walk @ right.T @ (gain * seen)
        # The columns are independent errors of the power at the knots.
        shrink = np.sqrt(ratio / (1 + ratio * sizes**2))
        errors = noise * (walk @ right.T) * shrink
        film = self.heat(times, hats @ found, ambient, start)
        return FoundFilm(film, float(noise), hats @ errors)

    def _respond(self, times: Array, powers: Array, table: Array) -> Array:
        """Temperature at some points for several powers. Axes: time, point, power."""
        result = np.zeros((times.size, len(table), powers.shape[1]))
        push = self._inputs[:, 0, None] * powers[:, None]
        state = np.zeros(push.shape[1:])
        for i, factors in enumerate(self._steps(times)):
            keep, first, second = (factor[:, None] for factor in factors)
            state = keep * state + first * push[i] + second * push[i + 1]
            result[i + 1] = table @ state
        return result

    def _steps(self, times: Array) -> Iterator[tuple[Array, Array, Array]]:
        """Factors of each step: what stays, and the sources at its start and its end."""
        last = 0.0
        for step in np.diff(times):
            if abs(step - last) > 1e-12 * step:
                x = self._decay * step
                small = x < 1e-3
                safe = np.where(small, 1.0, x)
                one = np.where(small, 1 - x / 2 + x**2 / 6, -np.expm1(-safe) / safe)
                two = np.where(small, 0.5 - x / 6 + x**2 / 24, (safe + np.expm1(-safe)) / safe**2)
                factors = np.exp(-x), step * (one - two), step * two
                last = step
            yield factors

    def _input(self, times: Array, power: Input, ambient: Input | Mapping[str, Input]) -> Array:
        """Power and temperatures around the body at each time."""
        air = ambient if isinstance(ambient, Mapping) else dict.fromkeys(_SIDES, ambient)
        if unknown := set(air) - set(_SIDES):
            raise ValueError(f"the sides are {', '.join(_SIDES)}, got {', '.join(sorted(unknown))}")
        if missing := [side for side in _SIDES if self.cooling[side] and side not in air]:
            raise ValueError(f"there is no ambient for {', '.join(missing)}")
        columns = [_series(power, times, "power")]
        columns += [_series(air.get(side, 0.0), times, "ambient") for side in _SIDES]
        if not self._makes_heat and np.any(columns[0]):
            raise ValueError("no layer makes heat")
        return np.stack(columns, axis=1)

    def _project(self, start: float | Callable[..., ArrayLike] | Film) -> Array:
        """Amplitudes of the modes for a temperature at the start."""
        if isinstance(start, Film) and start.times.ndim:
            last = np.asarray(start.times[-1])
            start = Film(start.body, last, start._amplitudes[-1], start._inputs[-1])
        if not callable(start):
            return np.asarray(float(start) * self._degree)
        t, weights = np.polynomial.legendre.leggauss(self.degree[1] + 8)
        z, weights = self.height * (t + 1) / 2, weights * self.height / 2
        along = _legendre(t, self.degree[1])[0] * weights
        total = np.zeros((self._size, along.shape[0]))
        for layer, part in zip(self.layers, self._parts, strict=True):
            r, ring, values, _ = _sample(part, self.degree[0] + 8)
            field = np.broadcast_to(np.asarray(start(r[:, None], z)), (r.size, z.size))
            total[part.functions] += layer.capacity * (values * ring) @ field @ along.T
        return np.asarray(self._modes.T @ total.ravel())

    def _table(self, r: ArrayLike, z: ArrayLike) -> Array:
        """Values of the modes at some points, with one row for each point."""
        r, z = np.broadcast_arrays(np.asarray(r, np.float64), np.asarray(z, np.float64))
        r, z = r.ravel(), z.ravel()
        slack = 1e-9 * self.radius
        if not np.all((r >= self.bore - slack) & (r <= self.radius + slack)):
            raise ValueError(f"r must be between {self.bore:g} and {self.radius:g}")
        slack = 1e-9 * self.height
        if not np.all((z >= -slack) & (z <= self.height + slack)):
            raise ValueError(f"z must be between 0 and {self.height:g}")
        across = np.zeros((r.size, self._size))
        outer = np.array([part.outer for part in self._parts[:-1]])
        place = np.searchsorted(outer * (1 + 1e-12), r)
        for number, part in enumerate(self._parts):
            here = np.flatnonzero(place == number)
            t = (2 * r[here] - part.inner - part.outer) / (part.outer - part.inner)
            across[np.ix_(here, part.functions)] = _sides_and_bubbles(t, self.degree[0])[0].T
        along = _legendre(2 * z / self.height - 1, self.degree[1])[0].T
        return np.asarray((across[:, :, None] * along[:, None]).reshape(r.size, -1) @ self._modes)


class Film:
    """Temperature of a :class:`RoundBody` against the time.

    Calling it with ``r`` and ``z`` gives the temperature there. The first axis of the
    result is the time.

    Attributes
    ----------
    body
        The body.
    times
        The times.
    power
        Heat that the body makes at each time.
    """

    def __init__(self, body: RoundBody, times: Array, amplitudes: Array, inputs: Array) -> None:
        self.body, self.times = body, times
        self._amplitudes, self._inputs = amplitudes, inputs

    @property
    def power(self) -> Array:
        """Heat that the body makes at each time."""
        return np.asarray(self._inputs[..., 0])

    def __call__(self, r: ArrayLike, z: ArrayLike) -> Array:
        """Give the temperature at some points. ``r`` and ``z`` are broadcast together."""
        shape = np.broadcast_shapes(np.shape(r), np.shape(z))
        values = self._amplitudes @ self.body._table(r, z).T
        return np.asarray(values.reshape(self._amplitudes.shape[:-1] + shape))

    def mean(self) -> Array:
        """Give the mean temperature. The heat inside the body is this times its capacity."""
        return np.asarray(self._amplitudes @ self.body._degree / self.body.capacity)

    def leaving(self, side: str) -> Array:
        """Give the heat that leaves through a side in a unit of time."""
        number = _SIDES.index(side)
        gets = self.body._inputs[:, number + 1]
        air = self._inputs[..., number + 1] * (self.body._degree @ gets)
        return np.asarray(self._amplitudes @ gets - air)


class FoundFilm(Film):
    """Film of :meth:`RoundBody.find_power`, which also has errors.

    Attributes
    ----------
    noise
        Standard deviation of the noise of the thermometers.
    power_error
        Standard error of the power at each time.
    """

    def __init__(self, film: Film, noise: float, spread: Array) -> None:
        super().__init__(film.body, film.times, film._amplitudes, film._inputs)
        self.noise = noise
        self.power_error = np.linalg.norm(spread, axis=1)
        self._spread = spread

    def error(self, r: ArrayLike, z: ArrayLike) -> Array:
        """Give the standard error of the temperature at some points.

        It comes from the noise of the thermometers. It does not know if the properties of
        the body are wrong.
        """
        shape = np.broadcast_shapes(np.shape(r), np.shape(z))
        spread = self.body._respond(self.times, self._spread, self.body._table(r, z))
        return np.asarray(np.linalg.norm(spread, axis=2).reshape(self.times.shape + shape))


def _legendre(t: Array, degree: int) -> tuple[Array, Array]:
    """Values and slopes of the Legendre polynomials, from -1 to 1."""
    values = np.polynomial.legendre.legvander(t, degree).T
    slopes = np.zeros_like(values)
    for n in range(1, degree + 1):
        slopes[n] = (2 * n - 1) * values[n - 1] + (slopes[n - 2] if n > 1 else 0)
    return values, slopes


def _sides_and_bubbles(t: Array, degree: int) -> tuple[Array, Array]:
    """Functions of a layer. Only the first one is not zero at -1, and the last one at 1."""
    values, slopes = _legendre(t, degree)
    size = np.sqrt(4 * np.arange(1, degree) + 2)[:, None]
    result = []
    for table, line in ((values, t), (slopes, np.ones_like(t))):
        constant = 1.0 if table is values else 0.0
        bubbles = (table[2:] - table[:-2]) / size
        result.append(np.vstack([(constant - line) / 2, bubbles, (constant + line) / 2]))
    return result[0], result[1]


def _sample(part: _Part, points: int) -> tuple[Array, Array, Array, Array]:
    """Gauss points of a layer, their areas, and the values and slopes of its functions."""
    t, weights = np.polynomial.legendre.leggauss(points)
    half = (part.outer - part.inner) / 2
    r = part.inner + half * (t + 1)
    values, slopes = _sides_and_bubbles(t, len(part.functions) - 1)
    return r, 2 * np.pi * r * weights * half, values, slopes / half


def _check_times(times: ArrayLike) -> Array:
    times = np.asarray(times, dtype=np.float64)
    if times.ndim != 1 or times.size < 2 or not np.all(np.diff(times) > 0):
        raise ValueError("the times must be two or more, in increasing order")
    return times


def _series(data: Input, times: Array, name: str) -> Array:
    """Values of an input at each time."""
    values = np.asarray(data(times) if callable(data) else data, dtype=np.float64)
    if values.shape not in ((), times.shape) or not np.all(np.isfinite(values)):
        raise ValueError(
            f"the {name} is a finite number, or one for each of the {times.size} times"
        )
    return np.broadcast_to(values, times.shape)
