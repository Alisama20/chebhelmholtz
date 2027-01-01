"""Which side of a battery to cool: the round one or the ends.

The cell is an 18650, with the properties that Drake et al. measured (J. Power Sources 252, 298,
2014). Heat moves 150 times better along its axis than along its radius, but the ends are small. So
the best side depends on how strong the cooling is. Writes ``battery.png``.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from chebhelmholtz import Layer, RoundBody

IMAGES = Path(__file__).parents[1] / "docs" / "images"
RADIUS, HEIGHT = 0.009, 0.065  # metres
ROLL = Layer(RADIUS, conductivity=(0.20, 30.4), capacity=2362 * 1720)
POWER, WATER = 5.0, 25.0  # watts and degrees
WAYS = {"side": ["side"], "one end": ["bottom"], "both ends": ["bottom", "top"]}
COLORS = {"side": "#2a78d6", "one end": "#eb6834", "both ends": "#1baf7a"}


def hottest(way, strength):
    """Temperature of the hottest point, in equilibrium."""
    film = RoundBody([ROLL], HEIGHT, dict.fromkeys(WAYS[way], strength)).steady(POWER, WATER)
    return film(np.linspace(0, RADIUS, 30)[:, None], np.linspace(0, HEIGHT, 60)).max()


def main():
    strengths = np.geomspace(30, 30000, 40)
    curves = {way: [hottest(way, h) for h in strengths] for way in WAYS}
    figure, axes = plt.subplots(
        1, 4, figsize=(11, 4.2), layout="constrained", width_ratios=(1, 1, 1, 4)
    )
    r, z = np.linspace(-RADIUS, RADIUS, 81), np.linspace(0, HEIGHT, 200)
    for ax, way in zip(axes, WAYS, strict=False):
        cell = RoundBody([ROLL], HEIGHT, dict.fromkeys(WAYS[way], 3000))
        cut = cell.steady(POWER, WATER)(np.abs(r), z[:, None])
        picture = ax.imshow(
            cut,
            cmap="inferno",
            vmin=WATER,
            vmax=60,
            origin="lower",
            extent=(-9, 9, 0, 65),
        )
        ax.set(xticks=[], yticks=[], title=way, xlabel=f"{cut.max():.0f} °C")
    figure.colorbar(picture, ax=axes[:3], label="temperature (°C)", location="left")
    for way, curve in curves.items():
        axes[3].semilogx(strengths, curve, color=COLORS[way], lw=2.5, label=f"cooled by: {way}")
        print(f"{way:10} {np.interp(3000, strengths, curve):5.1f} degrees at 3000 W/(m² K)")
    axes[3].axvline(3000, color="0.6", lw=1, ls="--")
    axes[3].set(
        ylim=(WATER, 120),
        xlabel="strength of the cooling (W/(m² K))",
        ylabel="hottest point (°C)",
    )
    axes[3].grid(alpha=0.3)
    axes[3].legend()
    figure.savefig(IMAGES / "battery.png", dpi=110)


if __name__ == "__main__":
    main()
