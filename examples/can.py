"""Sterilisation of canned food: heat gets into a can by conduction only.

The can starts at 20 degrees and goes into steam at 121 degrees. The question is
how long the centre takes to be hot enough. The solution is also a product of two
series, one of Bessel functions and one of sines. Writes ``can.png``.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import j1, jn_zeros

from chebhelmholtz import Cylinder

IMAGES = Path(__file__).parents[1] / "docs" / "images"
RADIUS, HEIGHT = 0.037, 0.110  # metres
DIFFUSIVITY = 1.5e-7  # square metres per second, like water without currents
START, STEAM = 20.0, 121.0
STEP, STEPS = 30.0, 200


def simulate():
    """Temperature over the one of the steam, from -1 to 0, at each step."""
    can = Cylinder(RADIUS, (0, HEIGHT), (32, 32))
    shape = np.broadcast_shapes(*(x.shape for x in can.grid))
    values = -np.ones(shape)
    # Two implicit stages of second order, which are stable for the jump at the start.
    gamma = 1 - 1 / np.sqrt(2)
    shift = 1 / (gamma * STEP * DIFFUSIVITY)
    history = []
    for _ in range(STEPS):
        middle = can.solve(shift * values, shift).values
        stage = values + (1 - gamma) / gamma * (middle - values)
        solution = can.solve(shift * stage, shift)
        values = solution.values
        history.append(solution)
    return history


def centre(time):
    """Exact temperature at the centre, over the one of the steam."""
    zeros, n = jn_zeros(0, 60)[:, None], np.arange(60)[:, None]
    disc = np.exp(-((zeros / RADIUS) ** 2) * DIFFUSIVITY * time) * 2 / (zeros * j1(zeros))
    wave = (2 * n + 1) * np.pi
    slab = 4 / wave * (-1.0) ** n * np.exp(-((wave / HEIGHT) ** 2) * DIFFUSIVITY * time)
    return -disc.sum(0) * slab.sum(0)


def main():
    history = simulate()
    time = STEP * np.arange(1, STEPS + 1)
    middle = np.array([float(u(0, 0, HEIGHT / 2)) for u in history])
    exact = centre(time)
    span = STEAM - START
    print(f"Largest error at the centre: {span * np.abs(middle - exact).max():.3f} degrees")
    ready = time[np.argmax(STEAM + span * middle > 115)] / 60
    print(f"The centre reaches 115 degrees after {ready:.0f} minutes")

    figure, axes = plt.subplots(
        1, 5, figsize=(12, 3.8), layout="constrained", width_ratios=(1, 1, 1, 1, 3)
    )
    x, z = np.linspace(-RADIUS, RADIUS, 120), np.linspace(0, HEIGHT, 240)
    for ax, minutes in zip(axes, (5, 15, 30, 60), strict=False):
        cut = history[int(minutes * 60 / STEP) - 1](x[:, None], 0, z)
        picture = ax.imshow(
            STEAM + span * cut.T,
            cmap="inferno",
            vmin=START,
            vmax=STEAM,
            origin="lower",
            extent=(-RADIUS, RADIUS, 0, HEIGHT),
        )
        ax.set(xticks=[], yticks=[], title=f"{minutes} min")
    figure.colorbar(picture, ax=axes[:4], label="Temperature (°C)", location="left")
    axes[4].plot(time / 60, STEAM + span * middle, label="chebhelmholtz", linewidth=3)
    axes[4].plot(time / 60, STEAM + span * exact, "k:", label="exact series")
    axes[4].set(xlabel="Time (min)", ylabel="Temperature at the centre (°C)")
    axes[4].legend()
    axes[4].grid(alpha=0.3)
    figure.savefig(IMAGES / "can.png", dpi=110)


if __name__ == "__main__":
    main()
