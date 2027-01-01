"""Temperature in the core of a battery from a thermometer on its surface, against measurements.

Richardson, Zhao and Howey (2016) made a hole in a cell of 32 mm x 113 mm and put a thermometer in
its core. They measured it in four tests, with the heat going out through one end or through the
side, and with the changing current of a hybrid car.

Here the core comes only from the thermometer in the middle of the surface. The properties of the
cell and its cooling are the ones that they give. They found the cooling with the first test of each
pair.

Their own filter needs the current and the voltage too. But it works in real time and starts from a
wrong temperature, and here the whole test is used at once. So the errors are not from the same
problem.

The cell rests in its chamber before each test, so the first temperature is also the one of the air.
They set the chamber to 8 degrees, and the thermometers show 8.4 to 8.8. With 8 degrees the errors
are 0.2 to 0.7 degrees.

The data come from the curves of their figure 5, as means of 10 seconds.
"""

import csv
from pathlib import Path

import numpy as np

from chebhelmholtz import Layer, RoundBody

HERE = Path(__file__).parent
RADIUS, HEIGHT, BORE = 0.016, 0.1, 0.001
ROLL = Layer(RADIUS - BORE, conductivity=(0.35, 19.3), capacity=2680 * 958)
COOLING = {
    "end": {"bottom": 155, "top": 23.3, "side": 16.9},
    "side": {"bottom": 98.2, "top": 7.2, "side": 56.2},
}
PUBLISHED = {"end 1": 0.3, "end 2": 0.4, "side 1": 0.4, "side 2": 0.4}  # their figure 8


def measurements():
    """Columns of each test: seconds, core, middle of the surface and its bottom."""
    with (HERE / "data" / "cells_2016.csv").open() as file:
        rows = list(csv.reader(file))[1:]
    return {name: np.array([r[1:] for r in rows if r[0] == name], float).T for name in PUBLISHED}


def main():
    print("heat leaves by  hottest core  error of the core  largest error  their filter")
    results = {}
    for name, (time, core, middle, _) in measurements().items():
        cell = RoundBody([ROLL], HEIGHT, COOLING[name.split()[0]], BORE)
        film = cell.find_power(time, middle, at=(RADIUS, HEIGHT / 2))
        found = film(BORE, HEIGHT / 2)
        error = np.sqrt(np.mean((found - core) ** 2))
        results[name] = time, core, middle, found
        largest = np.abs(found - core).max()
        numbers = f"{core.max():12.1f}  {error:17.2f}  {largest:13.2f}  {PUBLISHED[name]:12.1f}"
        print(f"{name:14}  {numbers}")
        assert error < 0.35
    draw(results)


def draw(results):
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(2, 2, figsize=(10, 6.2), layout="constrained", sharey=True)
    titles = {
        "end 1": "Heat leaves through one end, test 1",
        "end 2": "Heat leaves through one end, test 2",
        "side 1": "Heat leaves through the side, test 1",
        "side 2": "Heat leaves through the side, test 2",
    }
    for ax, (name, (time, core, middle, found)) in zip(axes.flat, results.items(), strict=True):
        ax.plot(time / 60, core, color="#2a78d6", lw=5, alpha=0.45, label="core, measured")
        ax.plot(time / 60, found, color="#eb6834", lw=1.8, label="core, from the surface")
        ax.plot(time / 60, middle, color="0.35", lw=1.5, label="surface, measured")
        ax.set_title(titles[name], fontsize=11)
        ax.grid(alpha=0.3)
    axes[0, 0].legend(loc="lower right")
    for ax in axes[1]:
        ax.set_xlabel("time (min)")
    for ax in axes[:, 0]:
        ax.set_ylabel("temperature (°C)")
    figure.savefig(HERE.parent / "docs" / "images" / "battery_core.png", dpi=110)


if __name__ == "__main__":
    main()
