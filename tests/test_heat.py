from itertools import pairwise

import numpy as np
import pytest
from scipy.optimize import brentq
from scipy.special import j0, j1, jn_zeros

from chebhelmholtz import Layer, RoundBody


def slab(position, length, diffusivity, times):
    """Exact temperature of a slab that starts at 1, with both sides at 0."""
    waves = (2 * np.arange(60)[:, None] + 1) * np.pi / length
    terms = np.sin(waves * position) * np.exp(-(waves**2) * diffusivity * times)
    return (4 / (waves * length) * terms).sum(0)


def rod(r, radius, diffusivity, times):
    """Exact temperature of a long cylinder that starts at 1, with its side at 0."""
    zeros = jn_zeros(0, 60)[:, None]
    terms = j0(zeros * r / radius) * np.exp(-((zeros / radius) ** 2) * diffusivity * times)
    return (2 / (zeros * j1(zeros)) * terms).sum(0)


def battery(**cooling):
    roll = Layer(0.015, conductivity=(0.35, 19.3), capacity=2.5e6)
    return RoundBody([roll], 0.1, cooling or {"side": 40, "bottom": 150, "top": 10}, bore=0.001)


def test_a_can_agrees_with_the_exact_series():
    radius, height, capacity = 0.04, 0.1, 4e6
    sides = dict.fromkeys(("side", "bottom", "top"), 1e9)
    can = RoundBody([Layer(radius, (0.6, 3.0), capacity)], height, sides, degree=(24, 24))
    times = np.linspace(0, 3000, 31)
    film = can.heat(times, start=1.0)
    for r, z in ((0.0, 0.05), (0.02, 0.05), (0.03, 0.02)):
        exact = rod(r, radius, 0.6 / capacity, times) * slab(z, height, 3.0 / capacity, times)
        np.testing.assert_allclose(film(r, z)[2:], exact[2:], atol=1e-5)


def test_cooling_by_air_agrees_with_the_exact_series():
    radius, k, capacity, h = 0.02, 0.5, 2e6, 60.0
    biot = h * radius / k
    limits = np.concatenate([[1e-9], jn_zeros(1, 30)])
    roots = [brentq(lambda x: x * j1(x) - biot * j0(x), a, b) for a, b in pairwise(limits)]
    roots = np.array(roots)[:, None]
    times = np.linspace(0, 2000, 21)
    decay = np.exp(-(roots**2) * k / capacity / radius**2 * times)
    weight = 2 * j1(roots) / (roots * (j0(roots) ** 2 + j1(roots) ** 2))
    body = RoundBody([Layer(radius, k, capacity)], 1.0, {"side": h})
    film = body.heat(times, ambient=20.0, start=80.0)
    for r in (0.0, 0.01, 0.02):
        exact = 20 + 60 * (weight * j0(roots * r / radius) * decay).sum(0)
        np.testing.assert_allclose(film(r, 0.3)[1:], exact[1:], atol=1e-4)


def test_heat_inside_gives_a_parabola():
    radius, height, power = 0.01, 0.2, 7.0
    wire = RoundBody([Layer(radius, 0.5, 1e6)], height, {"side": 30})
    film = wire.steady(power, ambient=20)
    density = power / (np.pi * radius**2 * height)
    r = np.linspace(0, radius, 9)
    exact = 20 + density * radius / (2 * 30) + density * (radius**2 - r**2) / (4 * 0.5)
    np.testing.assert_allclose(film(r, 0.1), exact, rtol=1e-9)
    assert film.leaving("side") == pytest.approx(power)
    assert film.leaving("top") == 0


def test_resistances_of_an_insulated_pipe_add_up():
    steel = Layer(0.005, 16.0, 4e6)
    wool = Layer(0.03, 0.04, 1e5, contact=1e-3)
    pipe = RoundBody([steel, wool], 2.0, {"bore": 1000, "side": 10}, bore=0.02)
    film = pipe.steady(ambient={"bore": 150, "side": 20})
    area = 2 * np.pi * 2.0
    parts = [
        1 / (1000 * area * 0.02),
        np.log(0.025 / 0.02) / (area * 16),
        1e-3 / (area * 0.025),
        np.log(0.055 / 0.025) / (area * 0.04),
        1 / (10 * area * 0.055),
    ]
    flow = 130 / sum(parts)
    assert film.leaving("side") == pytest.approx(flow, rel=1e-6)
    assert film.leaving("bore") == pytest.approx(-flow, rel=1e-6)
    drop = film(0.025, 1.0) - film(0.025 + 1e-9, 1.0)
    assert drop == pytest.approx(flow * parts[2], rel=1e-3)


def test_a_layer_split_in_two_changes_nothing():
    whole = RoundBody([Layer(0.02, (0.3, 5), 2e6)], 0.05, {"side": 50, "top": 80})
    halves = [Layer(0.01, (0.3, 5), 2e6)] * 2
    split = RoundBody(halves, 0.05, {"side": 50, "top": 80})
    times = np.linspace(0, 1000, 11)
    one, two = (body.heat(times, 3.0, 20.0, 20.0) for body in (whole, split))
    np.testing.assert_allclose(one(0.01, 0.02), two(0.01, 0.02), atol=1e-6)


def test_steps_can_have_any_length():
    cell = battery()
    fine = np.linspace(0, 2000, 401)
    uneven = np.array([0, 3, 500, 510, 2000.0])
    few = cell.heat(uneven, power=lambda t: 1 + t / 400, ambient=15, start=25)
    many = cell.heat(fine, power=lambda t: 1 + t / 400, ambient=15, start=25)
    np.testing.assert_allclose(few(0.001, 0.05)[2], many(0.001, 0.05)[100], rtol=1e-10)
    np.testing.assert_allclose(few(0.001, 0.05)[-1], many(0.001, 0.05)[-1], rtol=1e-10)


def test_energy_is_conserved():
    cell = battery()
    times = np.linspace(0, 1500, 3001)
    air = {"side": 10.0, "bottom": lambda t: 5 + t / 300, "top": np.full(times.size, 30.0)}
    film = cell.heat(times, 4.0, air, start=12.0)
    lost = sum(film.leaving(side) for side in ("side", "bottom", "top", "bore"))
    gained = np.sum((4.0 - (lost[1:] + lost[:-1]) / 2) * np.diff(times))
    assert cell.capacity * (film.mean()[-1] - 12.0) == pytest.approx(gained, rel=1e-3)
    assert cell.capacity == pytest.approx(2.5e6 * np.pi * (0.016**2 - 0.001**2) * 0.1)


def test_a_film_can_go_on_with_another_cooling():
    still, windy = battery(side=5.0), battery(side=100.0)
    times = np.linspace(0, 600, 7)
    first = still.heat(times, 5.0, 20.0, 20.0)
    second = windy.heat(times, 5.0, 20.0, first)
    points = np.linspace(0.001, 0.016, 5), 0.03
    np.testing.assert_allclose(second(*points)[0], first(*points)[-1], rtol=1e-9)
    assert second(0.016, 0.03)[-1] < first(0.016, 0.03)[-1] - 5
    rest = windy.steady(5.0, 20.0)
    again = windy.heat(times, 5.0, 20.0, rest)
    np.testing.assert_allclose(again(*points), np.tile(rest(*points), (7, 1)), rtol=1e-9)


def test_start_with_a_function_and_the_time_constant():
    cell = battery(side=30.0)
    film = cell.heat([0, 1e-6], start=lambda r, z: 20 + 1e4 * r**2 + 50 * z)
    r, z = np.array([0.002, 0.01])[:, None], np.array([0.0, 0.07])
    np.testing.assert_allclose(film(r, z)[0], 20 + 1e4 * r**2 + 50 * z, rtol=1e-9)
    late = cell.time_constant * np.array([0, 6, 7])
    fall = cell.heat(late, start=1.0)(0.001, 0.05)
    assert fall[2] / fall[1] == pytest.approx(np.exp(-1), rel=1e-6)


def test_an_insulated_body_only_gets_hotter():
    body = RoundBody([Layer(0.01, 1.0, 1e6)], 0.1, {})
    film = body.heat([0, 50, 100], 2.0, start=10.0)
    np.testing.assert_allclose(film(0.004, 0.02), 10 + 2 * film.times / body.capacity)
    assert body.time_constant == np.inf
    with pytest.raises(ValueError, match="no equilibrium"):
        body.steady(1.0)


def test_only_the_heated_layer_makes_heat():
    layers = [Layer(0.01, 1.0, 1e6), Layer(0.002, 1.0, 1e6, heated=0)]
    body = RoundBody(layers, 0.1, {"side": 50})
    flow = -2 * np.pi * 0.1 * np.diff(body.steady(3.0)([0.011, 0.012], 0.05)) / np.log(12 / 11)
    assert flow == pytest.approx(3.0, rel=1e-6)
    cold = RoundBody([Layer(0.01, 1.0, 1e6, heated=0)], 0.1, {"side": 50})
    with pytest.raises(ValueError, match="no layer makes heat"):
        cold.steady(1.0)
    with pytest.raises(ValueError, match="no layer makes heat"):
        cold.find_power([0, 1], [0, 1], (0.01, 0.05))


@pytest.fixture(scope="module")
def measured():
    """A battery with a known power, and a thermometer with noise on its surface."""
    cell = battery()
    times = np.arange(0, 2400, 6.0)
    power = np.where((times > 600) & (times < 1500), 6.0, 2.0)
    film = cell.heat(times, power, 15.0, 15.0)
    noise = 0.05 * np.random.default_rng(SEED).standard_normal((times.size, 2))
    places = [(0.016, 0.05), (0.016, 0.0)]
    return cell, film, places, film(*np.transpose(places)) + noise


SEED = 7


def test_the_core_from_a_thermometer_on_the_surface(measured):
    cell, film, places, data = measured
    found = cell.find_power(film.times, data[:, 0], places[0], ambient=15.0, start=15.0)
    assert found.noise == pytest.approx(0.05, rel=0.16)
    core = 0.001, 0.05
    miss = found(*core) - film(*core)
    assert np.abs(miss).mean() < 0.03
    # The error bars are right.
    assert 0.55 < np.sqrt(np.mean((miss[5:] / found.error(*core)[5:]) ** 2)) < 1.45
    assert np.abs(found.power - film.power).mean() < 0.2
    assert found.power_error.shape == film.times.shape


def test_two_thermometers_are_better_than_one(measured):
    cell, film, places, data = measured
    one = cell.find_power(film.times, data[:, 0], places[0], 15.0, 15.0)
    two = cell.find_power(film.times, data, places, 15.0, 15.0, knots=100)
    core = 0.001, 0.05
    assert two.error(*core).mean() < 0.85 * one.error(*core).mean()
    assert np.abs(two(*core) - film(*core)).mean() < 0.025


def test_the_start_is_the_first_measurement(measured):
    cell, film, places, _ = measured
    exact = film(*places[0])
    found = cell.find_power(film.times, exact, places[0])
    np.testing.assert_allclose(found(0.001, 0.05), film(0.001, 0.05), atol=0.1)


def test_wrong_inputs():
    good = Layer(0.01, 1.0, 1e6)
    with pytest.raises(ValueError, match="positive"):
        Layer(0.01, -1.0, 1e6)
    with pytest.raises(ValueError, match="two"):
        Layer(0.01, (1.0, 2.0, 3.0), 1e6)
    with pytest.raises(ValueError, match="negative"):
        Layer(0.01, 1.0, 1e6, contact=-1)
    with pytest.raises(ValueError, match="needs a layer"):
        RoundBody([], 1.0, {})
    with pytest.raises(ValueError, match="the sides are"):
        RoundBody([good], 1.0, {"left": 3})
    with pytest.raises(ValueError, match="negative"):
        RoundBody([good], 1.0, {"side": -3})
    with pytest.raises(ValueError, match="degrees"):
        RoundBody([good], 1.0, {}, degree=(0, 3))
    body = RoundBody([good], 1.0, {"side": 3, "top": 2})
    with pytest.raises(ValueError, match="increasing"):
        body.heat([0, 0])
    with pytest.raises(ValueError, match="the power"):
        body.heat([0, 1], power=[1, 2, 3])
    with pytest.raises(ValueError, match="no ambient for top"):
        body.heat([0, 1], ambient={"side": 3})
    with pytest.raises(ValueError, match="the sides are"):
        body.heat([0, 1], ambient={"side": 3, "top": 3, "left": 3})
    film = body.heat([0, 1])
    with pytest.raises(ValueError, match="r must"):
        film(0.02, 0.5)
    with pytest.raises(ValueError, match="z must"):
        film(0.005, 1.5)
    with pytest.raises(ValueError, match="measurements with shape"):
        body.find_power([0, 1, 2], [1, 2], (0.01, 0.5))
    with pytest.raises(ValueError, match="finite"):
        body.find_power([0, 1], [1, np.nan], (0.01, 0.5))
    with pytest.raises(ValueError, match="ambient is needed"):
        body.find_power([0, 1], [1, 2], (0.01, 0.5), start=film)
