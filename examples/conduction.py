"""Heat through a material whose conductivity changes at random.

The left side is hot, the right side is cold, and the other two are insulated.
The heat looks for the paths of high conductivity. Writes ``conduction.png``.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm

from chebhelmholtz import Elliptic

IMAGES = Path(__file__).parents[1] / "docs" / "images"
WAVES = 90


def conductivity(x, y):
    """Exponential of a random sum of waves."""
    random = np.random.default_rng(8)
    waves = random.normal(0, 14, (WAVES, 2))
    phases = random.uniform(0, 2 * np.pi, WAVES)
    total = sum(np.cos(p * x + q * y + phase) for (p, q), phase in zip(waves, phases, strict=True))
    return np.exp(1.5 * np.sqrt(2 / WAVES) * total)


def main():
    solver = Elliptic(
        [(0, 2), (0, 1)], (144, 80), ["dirichlet", "neumann"], diffusivity=conductivity
    )
    temperature = solver.solve(boundary=[(1.0, 0.0), 0.0])

    x, y = np.linspace(0, 2, 400), np.linspace(0, 1, 200)
    k = conductivity(x[:, None], y)
    slopes = [-temperature.derivative(axis)(x[:, None], y) for axis in (0, 1)]
    flow = k * slopes[0], k * slopes[1]
    print(f"Conductivity between {k.min():.2g} and {k.max():.2g}")
    heat = [float(np.trapezoid(flow[0][i], y)) for i in (0, 200, -1)]
    print("Heat through the left side, the middle and the right side:", *np.round(heat, 5))

    figure, axes = plt.subplots(1, 2, figsize=(12, 3.4), layout="constrained")
    style = {"origin": "lower", "extent": (0, 2, 0, 1)}
    picture = axes[0].imshow(k.T, norm=LogNorm(), cmap="cividis", **style)
    figure.colorbar(picture, ax=axes[0], label="Conductivity")
    picture = axes[1].imshow(temperature(x[:, None], y).T, cmap="inferno", vmin=0, vmax=1, **style)
    figure.colorbar(picture, ax=axes[1], label="Temperature")
    speed = np.hypot(*flow)
    width = 2.2 * np.sqrt(speed / speed.max())
    axes[1].streamplot(
        x, y, flow[0].T, flow[1].T, color="white", linewidth=width.T, arrowsize=0.7, density=1.1
    )
    for ax, title in zip(axes, ("Material", "Temperature and flow of heat"), strict=True):
        ax.set(xticks=[], yticks=[], title=title, xlim=(0, 2), ylim=(0, 1))
    figure.savefig(IMAGES / "conduction.png", dpi=110)


if __name__ == "__main__":
    main()
