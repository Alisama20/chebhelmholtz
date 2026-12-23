"""A fluid between two plates, heated from below (Rayleigh-Benard convection).

The layer is periodic along x, and the plates do not brake the fluid. Each step
solves three Helmholtz equations with the same solver: the diffusion of the
temperature, the diffusion of the vorticity, and the stream function. The start
of the motion agrees with the linear theory. Writes ``convection.gif`` and
``convection.png``.

The unit of length is the height of the layer, and the unit of time is the one of
the diffusion of heat.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter

from chebhelmholtz import Function, Helmholtz

IMAGES = Path(__file__).parents[1] / "docs" / "images"
STEP = 4e-6


class Layer:
    """Fluid layer that starts at rest, with a small disturbance of the temperature."""

    def __init__(self, length, degree, rayleigh, prandtl, step, disturbance):
        self.solver = Helmholtz([(0, length), (0, 1)], degree, ["periodic", "dirichlet"])
        self.rayleigh, self.prandtl, self.step = rayleigh, prandtl, step
        # The temperature is 1 - y plus ``heat``, which is zero at the plates.
        self.heat = disturbance(*self.solver.grid)
        self.vorticity = np.zeros(self.solver.shape)
        self.previous = None

    def function(self, values):
        """Fourier and Chebyshev coefficients of some values on the grid."""
        return Function.from_values(values, self.solver.domain, [True, False])

    def forces(self):
        """Transport of heat and vorticity, and the torque of the warm fluid."""
        stream = self.solver.solve(self.vorticity)
        u, v = stream.derivative(1).values, -stream.derivative(0).values
        heat, vorticity = self.function(self.heat), self.function(self.vorticity)
        warm = heat.derivative(0).values
        return (
            v - u * warm - v * heat.derivative(1).values,
            self.prandtl * self.rayleigh * warm
            - u * vorticity.derivative(0).values
            - v * vorticity.derivative(1).values,
        )

    def advance(self):
        """One step of second order, implicit for the diffusion only."""
        fields, forces = (self.heat, self.vorticity), self.forces()
        if self.previous is None:
            weight, history = 1.0, fields
        else:
            weight = 1.5
            history = [2 * new - old / 2 for new, old in zip(fields, self.previous[0], strict=True)]
            forces_now = forces
            forces = [2 * new - old for new, old in zip(forces, self.previous[1], strict=True)]
        self.previous = fields, forces if self.previous is None else forces_now
        self.heat, self.vorticity = (
            self.solver.solve((old / self.step + force) / d, weight / (self.step * d)).values
            for old, force, d in zip(history, forces, (1.0, self.prandtl), strict=True)
        )


def growth(rayleigh, prandtl=1.0):
    """Growth rate of the first rolls: in the simulation, and in the linear theory."""
    wave = np.pi / np.sqrt(2)
    layer = Layer(
        2 * np.pi / wave,
        (8, 16),
        rayleigh,
        prandtl,
        1e-3,
        lambda x, y: 1e-6 * np.cos(wave * x) * np.sin(np.pi * y),
    )
    sizes = []
    for _ in range(1000):
        layer.advance()
        sizes.append(np.abs(layer.heat).max())
    square = wave**2 + np.pi**2
    mean = (1 + prandtl) * square / 2
    drive = prandtl * (rayleigh * wave**2 / square - square**2)
    exact = -mean + np.sqrt(mean**2 + drive)
    return np.log(sizes[-1] / sizes[-201]) / 0.2, exact


def simulate(frames, steps):
    """Temperature on a uniform grid for each frame, at a Rayleigh number of a million."""
    noise = np.random.default_rng(5).uniform(-1, 1, (2, 12))
    layer = Layer(
        4.0,
        (192, 64),
        1e6,
        1.0,
        STEP,
        lambda x, y: (
            0.02
            * np.sin(np.pi * y)
            * sum(
                a * np.cos(k * np.pi * x / 2) + b * np.sin(k * np.pi * x / 2)
                for k, (a, b) in enumerate(noise.T, start=1)
            )
        ),
    )
    x, y = np.linspace(0, 4, 400, endpoint=False), np.linspace(0, 1, 100)
    images = []
    for _ in range(frames):
        images.append(1 - y + layer.function(layer.heat)(x[:, None], y))
        for _ in range(steps):
            layer.advance()
    return images


def main():
    for rayleigh in (600, 800):
        rate, exact = growth(rayleigh)
        print(f"Rayleigh number {rayleigh}: growth rate {rate:.4f}, linear theory {exact:.4f}")

    steps = 75
    images = simulate(frames=45, steps=steps)
    style = {"cmap": "RdYlBu_r", "vmin": 0, "vmax": 1, "origin": "lower", "extent": (0, 4, 0, 1)}
    figure, axes = plt.subplots(2, 2, figsize=(12, 3.5), layout="constrained")
    for ax, k in zip(axes.flat, (12, 18, 28, 44), strict=True):
        picture = ax.imshow(images[k].T, **style)
        ax.set(xticks=[], yticks=[], title=f"t = {k * steps * STEP:.4f}")
    figure.colorbar(picture, ax=axes, label="Temperature", pad=0.01)
    figure.savefig(IMAGES / "convection.png", dpi=110)

    figure = plt.figure(figsize=(6.4, 1.6))
    ax = figure.add_axes((0, 0, 1, 1), frameon=False, xticks=[], yticks=[])
    picture = ax.imshow(images[0].T, **style)
    animation = FuncAnimation(figure, lambda k: picture.set_data(images[k].T), len(images))
    animation.save(IMAGES / "convection.gif", PillowWriter(fps=12), dpi=80)


if __name__ == "__main__":
    main()
