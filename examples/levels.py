"""Energy levels of an electron in a ring of six wells, like the ones of benzene.

The six lowest states are combinations of the ground state of each well. The
model of Hueckel gives about the same energies, a - 2 b cos(pi k / 3): one level,
two pairs of equal levels, and another single one. Writes ``levels.png``.

The units are atomic: lengths in Bohr radii and energies in Hartrees.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from chebhelmholtz import Elliptic

IMAGES = Path(__file__).parents[1] / "docs" / "images"
RADIUS, WIDTH, DEPTH = 2.6, 0.8, 3.0
HALF = 9.0


def potential(x, y):
    angles = np.pi / 3 * np.arange(6)
    return -DEPTH * sum(
        np.exp(-((x - RADIUS * np.cos(t)) ** 2 + (y - RADIUS * np.sin(t)) ** 2) / (2 * WIDTH**2))
        for t in angles
    )


def main():
    box = [(-HALF, HALF), (-HALF, HALF)]
    solver = Elliptic(box, 84, diffusivity=0.5, reaction=potential)
    levels, states = solver.modes(6)
    print("Levels:", *levels.round(8))
    finer = Elliptic(box, 108, diffusivity=0.5, reaction=potential).modes(6)[0]
    print(f"Change with a higher degree: {np.abs(levels - finer).max():.0e}")

    figure = plt.figure(figsize=(12, 5.2), layout="constrained")
    left, right = figure.subfigures(1, 2, width_ratios=(1, 2.3))
    ax = left.subplots()
    for energy, start in zip(levels, (0.3, 0.05, 0.55, 0.05, 0.55, 0.3), strict=True):
        ax.plot([start, start + 0.4], [energy] * 2, color="#1f5a99", linewidth=3)
    mean, coupling = levels.mean(), (levels[-1] - levels[0]) / 4
    for k in range(4):
        label = "Model of Hückel" if k == 0 else None
        energy = mean - 2 * coupling * np.cos(np.pi * k / 3)
        ax.axhline(energy, color="#d95f02", linestyle=":", label=label)
    ax.set(xticks=[], ylabel="Energy (Hartree)", title="Six lowest levels")
    ax.legend(loc="lower right")

    points = np.linspace(-4.5, 4.5, 181)
    for k, (ax, state) in enumerate(zip(right.subplots(2, 3).flat, states, strict=True)):
        values = state(points[:, None], points)
        top = np.abs(values).max()
        extent = (-4.5, 4.5, -4.5, 4.5)
        ax.imshow(values.T, cmap="RdBu_r", vmin=-top, vmax=top, origin="lower", extent=extent)
        wells = potential(points[:, None], points)
        ax.contour(points, points, wells.T, [-DEPTH / 2], colors="0.4", linewidths=0.8)
        ax.set(xticks=[], yticks=[], title=f"E = {levels[k]:.4f}")
    figure.savefig(IMAGES / "levels.png", dpi=110)


if __name__ == "__main__":
    main()
