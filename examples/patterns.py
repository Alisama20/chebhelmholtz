"""Patterns of two substances that react and diffuse (the model of Gray and Scott).

Each step solves two Helmholtz equations for the diffusion. The shift is the
inverse of the time step, so one solver is enough. Nothing crosses the walls.
Writes ``patterns.gif`` and ``patterns.png``.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter

from chebhelmholtz import Function, Helmholtz

IMAGES = Path(__file__).parents[1] / "docs" / "images"
DIFFUSION = 2e-5, 1e-5
FEED, KILL = 0.037, 0.06
STEP, SIZE, DEGREE = 2.0, 1.2, 150


def simulate(frames, steps):
    """Concentration of the second substance on a uniform grid, for each frame."""
    solver = Helmholtz([(0, SIZE), (0, SIZE)], DEGREE, "neumann")
    x, y = solver.grid
    drops = sum(
        np.exp(-((x - a * SIZE) ** 2 + (y - b * SIZE) ** 2) / 0.03**2)
        for a, b in ((0.35, 0.4), (0.62, 0.7), (0.7, 0.3))
    )
    u, v = 1 - 0.5 * drops, 0.3 * drops
    points = np.linspace(0, SIZE, 240)
    images = []
    for _ in range(frames):
        images.append(Function.from_values(v, solver.domain)(points[:, None], points))
        for _ in range(steps):
            reaction = u * v**2
            u, v = (
                solver.solve((old / STEP + change) / d, 1 / (STEP * d)).values
                for old, change, d in (
                    (u, FEED * (1 - u) - reaction, DIFFUSION[0]),
                    (v, reaction - (FEED + KILL) * v, DIFFUSION[1]),
                )
            )
    return images


def main():
    images = simulate(frames=48, steps=90)
    style = {"cmap": "magma", "vmin": 0, "vmax": 0.4, "origin": "lower"}

    figure, axes = plt.subplots(1, 4, figsize=(12, 3.1), layout="constrained")
    for ax, k in zip(axes, (0, 9, 20, 47), strict=True):
        ax.imshow(images[k].T, **style)
        ax.set(xticks=[], yticks=[], title=f"t = {k * 90 * STEP:.0f}")
    figure.savefig(IMAGES / "patterns.png", dpi=110)

    figure = plt.figure(figsize=(2.6, 2.6))
    ax = figure.add_axes((0, 0, 1, 1), frameon=False, xticks=[], yticks=[])
    picture = ax.imshow(images[0].T, **style)
    animation = FuncAnimation(figure, lambda k: picture.set_data(images[k].T), len(images))
    animation.save(IMAGES / "patterns.gif", PillowWriter(fps=12), dpi=100)


if __name__ == "__main__":
    main()
