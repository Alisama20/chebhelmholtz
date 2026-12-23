"""Error and time of the spectral method against finite differences.

The error of finite differences falls with the square of the spacing. That of
the spectral method falls exponentially. Writes ``convergence.png``.
"""

from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
from scipy.sparse import diags_array, eye_array, kron
from scipy.sparse.linalg import splu

from chebhelmholtz import Helmholtz

IMAGES = Path(__file__).parents[1] / "docs" / "images"
SHIFT = 25.0
WAVES = 6 * np.pi


def exact(x, y):
    """Solution with a layer at a corner and waves, zero at the sides of (0, 1)^2."""
    return np.sin(WAVES * x) * np.sin(np.pi * y) * np.exp(x + y)


def source(x, y):
    """Right-hand side of the equation for it."""
    sx, cx, sy, cy = np.sin(WAVES * x), np.cos(WAVES * x), np.sin(np.pi * y), np.cos(np.pi * y)
    second_x = (1 - WAVES**2) * sx + 2 * WAVES * cx
    second_y = (1 - np.pi**2) * sy + 2 * np.pi * cy
    return np.exp(x + y) * (SHIFT * sx * sy - second_x * sy - sx * second_y)


def finite_differences(n):
    """Error with n intervals, and the times to factor the matrix and to solve."""
    x = np.arange(1, n) / n
    start = perf_counter()
    line = diags_array([-1.0, 2.0, -1.0], offsets=[-1, 0, 1], shape=(n - 1, n - 1)) * n**2
    identity = eye_array(n - 1)
    matrix = kron(line, identity) + kron(identity, line) + SHIFT * eye_array((n - 1) ** 2)
    factors = splu(matrix.tocsc())
    middle = perf_counter()
    result = factors.solve(source(x[:, None], x).ravel()).reshape(n - 1, n - 1)
    end = perf_counter()
    return np.abs(result - exact(x[:, None], x)).max(), middle - start, end - middle


def spectral(degree):
    """Error with a degree, and the times to create the solver and to solve."""
    start = perf_counter()
    solver = Helmholtz([(0, 1), (0, 1)], degree)
    middle = perf_counter()
    result = solver.solve(source, SHIFT)
    end = perf_counter()
    x = np.linspace(0, 1, 301)
    difference = np.abs(result(x[:, None], x) - exact(x[:, None], x)).max()
    return difference, middle - start, end - middle


def main():
    spectral(8)  # the first call is slower
    degrees, sizes = [8, 12, 16, 20, 24, 28, 32, 40, 64, 128], [8, 16, 32, 64, 128, 256]
    series = {
        "finite differences, order 2": (sizes, np.array([finite_differences(n) for n in sizes])),
        "chebhelmholtz": (degrees, np.array([spectral(n) for n in degrees])),
    }
    figure, (left, right) = plt.subplots(1, 2, figsize=(10, 3.9), layout="constrained")
    for (name, (count, data)), color in zip(series.items(), ("#0072B2", "#D55E00"), strict=True):
        left.loglog(count, data[:, 0], "o-", color=color, markersize=4, label=name)
        right.loglog(1e3 * data[:, 1:].sum(axis=1), data[:, 0], "o-", color=color, markersize=4)
        print(
            name,
            *(
                f"{n}: {e:.0e} {1e3 * (a + b):.1f} ms"
                for n, (e, a, b) in zip(*series[name], strict=True)
            ),
            sep="\n  ",
        )
    left.set(xlabel="points along each axis", ylabel="largest error")
    left.set_title("Six half-waves in a square", fontsize=11)
    left.legend(frameon=False)
    right.set(xlabel="time (ms)")
    right.set_title("The same runs against the time", fontsize=11)
    figure.savefig(IMAGES / "convergence.png", dpi=130)


if __name__ == "__main__":
    main()
