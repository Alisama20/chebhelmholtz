"""Modes of a drum.

The membrane is fixed at the rim. Its frequencies are the zeros of the Bessel
functions, which are not multiples of the first one: a drum has no clear note.
Writes ``drum.png``.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import jn_zeros

from chebhelmholtz import Disc

IMAGES = Path(__file__).parents[1] / "docs" / "images"


def main():
    eigenvalues, modes = Disc(1.0, 40).modes(17)
    frequencies = np.sqrt(eigenvalues)
    exact = np.sort(np.concatenate([np.repeat(jn_zeros(m, 5), 2 if m else 1) for m in range(9)]))
    print(f"Largest relative error: {np.abs(frequencies / exact[:17] - 1).max():.0e}")

    # One mode of each pair: the other one is the same, turned.
    chosen = [k for k in range(17) if k == 0 or frequencies[k] / frequencies[k - 1] > 1 + 1e-9]
    r = np.linspace(0, 1, 120)[:, None]
    angle = np.linspace(0, 2 * np.pi, 241)
    x, y = r * np.cos(angle), r * np.sin(angle)
    figure, axes = plt.subplots(2, 5, figsize=(12, 5.2), layout="constrained")
    for ax, k in zip(axes.flat, chosen, strict=False):
        height = modes[k](x, y)
        top = np.abs(height).max()
        ax.pcolormesh(x, y, height, cmap="RdBu_r", vmin=-top, vmax=top, shading="gouraud")
        ax.contour(x, y, height, [0], colors="0.3", linewidths=0.8)
        ax.plot(np.cos(angle), np.sin(angle), color="0.3")
        ax.set(aspect="equal", title=f"{frequencies[k] / frequencies[0]:.3f}")
        ax.axis("off")
    figure.suptitle("Frequency over the one of the first mode")
    figure.savefig(IMAGES / "drum.png", dpi=110)


if __name__ == "__main__":
    main()
