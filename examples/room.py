"""Sound of a loudspeaker in a room with hard walls, at low frequencies.

The walls make standing waves, so the level changes with the frequency and with
the position. One solver gives all the frequencies. Writes ``room.png``.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from chebhelmholtz import Helmholtz

IMAGES = Path(__file__).parents[1] / "docs" / "images"
ROOM = np.array([5.2, 3.9, 2.6])  # meters
SPEED = 343.0  # of sound, in m/s
LOSS = 0.02  # the width of a resonance over its frequency
SPEAKER, WIDTH = np.array([1.0, 1.1, 1.0]), 0.18
LISTENER = np.array([3.9, 2.4, 1.2])


def speaker(x, y, z):
    """Gaussian source of unit strength."""
    r2 = sum((a - b) ** 2 for a, b in zip((x, y, z), SPEAKER, strict=True))
    return np.exp(-r2 / (2 * WIDTH**2)) / (2 * np.pi * WIDTH**2) ** 1.5


def shift(frequency):
    """Return minus the square of the wavenumber, with the losses."""
    return -((2 * np.pi * frequency / SPEED) ** 2) * (1 - 1j * LOSS)


def series(frequencies):
    """Exact pressure at the listener, as a sum over the products of cosines."""
    numbers = [np.arange(int(40 * length / np.pi)) for length in ROOM]
    eigenvalues, product = 0.0, 1.0
    for axis, n in enumerate(numbers):
        k = n * np.pi / ROOM[axis]
        norm = np.where(n == 0, 1, 2) / ROOM[axis]
        # The images of the source behind the walls are negligible.
        mean = np.cos(k * SPEAKER[axis]) * np.exp(-((k * WIDTH) ** 2) / 2)
        term = norm * mean * np.cos(k * LISTENER[axis])
        shape = [-1 if j == axis else 1 for j in range(3)]
        eigenvalues, product = eigenvalues + (k**2).reshape(shape), product * term.reshape(shape)
    return np.array([np.sum(product / (eigenvalues + shift(f))) for f in frequencies])


def decibels(pressure):
    return 20 * np.log10(np.abs(pressure))


def main():
    solver = Helmholtz([(0, length) for length in ROOM], (44, 36, 28), "neumann")
    frequencies = np.linspace(20, 140, 241)
    solutions = {f: solver.solve(speaker, shift(f)) for f in frequencies}
    response = np.array([solutions[f](*LISTENER) for f in frequencies])
    exact = series(frequencies)
    print(f"largest relative error: {np.max(np.abs(response / exact - 1)):.1e}")

    figure, axes = plt.subplots(
        1, 3, figsize=(12, 3.4), layout="constrained", width_ratios=[1.5, 1, 1]
    )
    level = decibels(response)
    top = level.max()
    axes[0].plot(frequencies, decibels(exact) - top, color="black", linewidth=1.2, label="series")
    axes[0].plot(
        frequencies[::4],
        level[::4] - top,
        "o",
        color="#D55E00",
        markersize=3,
        label="chebhelmholtz",
    )
    axes[0].set(xlabel="frequency (Hz)", ylabel="level at the listener (dB)")
    axes[0].legend(frameon=False, loc="upper right")
    x, y = np.linspace(0, ROOM[0], 209), np.linspace(0, ROOM[1], 157)
    for ax, target in zip(axes[1:], (55.0, 108.0), strict=True):
        frequency = frequencies[np.abs(frequencies - target).argmin()]
        plane = decibels(solutions[frequency](x[:, None], y, LISTENER[2]))
        image = ax.pcolormesh(x, y, plane.T - plane.max(), cmap="viridis", vmin=-35, vmax=0)
        ax.plot(*SPEAKER[:2], "s", color="white", markersize=5)
        ax.plot(*LISTENER[:2], "o", color="#D55E00", markersize=5)
        ax.set(aspect="equal", xlabel="x (m)", title=f"{frequency:g} Hz")
    axes[1].set_ylabel("y (m)")
    figure.colorbar(image, ax=axes[2], label="level (dB)", shrink=0.8)
    figure.savefig(IMAGES / "room.png", dpi=130)


if __name__ == "__main__":
    main()
