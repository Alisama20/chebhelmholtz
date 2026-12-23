# chebhelmholtz

[![CI](https://github.com/Alisama20/chebhelmholtz/actions/workflows/ci.yml/badge.svg)](https://github.com/Alisama20/chebhelmholtz/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/chebhelmholtz)](https://pypi.org/project/chebhelmholtz/)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

<img align="right" width="260" alt="Three drops of a reacting substance grow into a labyrinth inside a square" src="docs/images/patterns.gif">

A small Python library that solves the Poisson and Helmholtz equations in a box, in one, two and three dimensions:

```math
-\nabla^2 u + s\,u = f
```

It is the equation of heat in equilibrium, electrostatics, sound at one frequency, and each implicit step of a diffusion problem.

- **Spectral accuracy.** For smooth solutions, 30 points per axis can give 14 digits.
- **Fast.** There is no large matrix. A solve in two dimensions takes about a millisecond, and a new $`s`$ costs nothing more.
- **Any condition at each side:** the value, the derivative, or a mix of both. An axis can also be periodic.
- **A solution you can use:** evaluate it at any point, differentiate it and integrate it.

It only needs NumPy and SciPy. The tests compare the solver with solutions known in closed form.

<br clear="right">

## Installation

```bash
pip install chebhelmholtz
```

## Quick start

A source in a rectangle, with $`u = 0`$ at the sides:

```python
import numpy as np
from chebhelmholtz import Helmholtz


def source(x, y):
    return np.exp(-20 * ((x - 0.5) ** 2 + (y - 0.4) ** 2))


solver = Helmholtz([(0, 2), (0, 1)], degree=40)
u = solver.solve(source)

u(0.5, 0.5)  # 0.0287, at any point or array of points
u.derivative(axis=0)(0.0, 0.5)  # 0.0635, the flux through the left side
u.integral()  # 0.0127
u.tail  # 3e-10, an estimate of the relative error
```

A plate at 100 degrees on the left. It loses heat to the air on the right, and the other sides are insulated:

```python
from chebhelmholtz import Robin

plate = Helmholtz([(0, 2), (0, 1)], 16, boundaries=[("dirichlet", Robin(3.0)), "neumann"])
u = plate.solve(boundary=[(100.0, 0.0), 0.0])
u(2.0, 0.5)  # 14.2857, which is 100 / (1 + 3 * 2)
```

Implicit steps of the heat equation. The inverse of the time step is the shift:

```python
box = Helmholtz([(0, 1), (0, 1), (0, 1)], 24, "neumann")
x, y, z = box.grid
u, dt = np.cos(np.pi * x) * np.cos(np.pi * z), 1e-3
for _ in range(100):
    u = box.solve(u / dt, shift=1 / dt).values

np.abs(u).max()  # 0.1416, and exp(-2 * np.pi**2 * 0.1) is 0.1389
```

An axis can be periodic, for example the one along a channel:

```python
channel = Helmholtz([(0, 4), (0, 1)], (64, 24), ["periodic", "dirichlet"])
```

`box.modes(5)` gives the first eigenvalues and modes. For $`\nabla^2 u + k^2 u = -f`$, the shift is $`-k^2`$.

## Examples

Each script in [`examples/`](examples) writes the figure shown here. They also need Matplotlib and Pillow.

**Patterns** ([`patterns.py`](examples/patterns.py)). Two substances react and diffuse in a closed box (the model of Gray and Scott). Three drops grow into a labyrinth. It takes 8,600 solves with 151 × 151 points, about ten seconds.

![Concentration at four times, from three drops to a labyrinth](docs/images/patterns.png)

**Convection** ([`convection.py`](examples/convection.py)). A fluid between two plates, heated from below and periodic along the layer, at a Rayleigh number of a million. Each step solves three equations with the same solver. The first rolls grow at the rate of the linear theory: 1.5255 at a Rayleigh number of 800, the same in all the digits.

![Temperature of the fluid at four times, from the first plumes to large rolls](docs/images/convection.png)

**Sound in a room** ([`room.py`](examples/room.py)). A loudspeaker in a room with hard walls, in three dimensions. The level at the listener changes by 50 dB between frequencies because of the standing waves. One solver gives the 241 frequencies in a few seconds, and they agree with the exact series to 1e-6.

![Level at the listener against the frequency, and level in the room at 55 and 108 Hz](docs/images/room.png)

**Error and time** ([`convergence.py`](examples/convergence.py)). With 32 points per axis the error is 2e-14, in 1 ms. Finite differences of second order need 256 points and 180 ms for 2e-3.

![Error against the number of points and against the time, for the spectral method and for finite differences](docs/images/convergence.png)

## Validation

| Check | Reference | Agreement |
|---|---|---|
| Every pair of conditions in 1D, with real and complex solutions | closed form | 1e-13 |
| Boxes in 2D, 3D and 4D, with mixed conditions and complex shifts | closed form | 1e-12 |
| 30 waves across the box, degrees 150 and 400 | closed form | 5e-12 |
| Convergence for a smooth solution | closed form | faster than any power |
| Method of the report, with one matrix for all the unknowns | the same solution | 1e-14 |
| Channel with a periodic axis, with real and complex shifts | closed form | 1e-12 |
| Modes of a 3D box | closed form | 1e-12 |
| Modes with `Robin` sides | roots of the exact equation | 1e-10 |
| Constant source in a square | series | 1e-9, degree 32 |
| Square with one hot side | series | 1e-4, degree 64 |

These are the tolerances of the test suite, which runs on Linux, macOS and Windows.

## Report

A short report has the theory of the method, in two languages:

| | PDF | LaTeX source |
|---|---|---|
| English | [Chebyshev Spectral–Galerkin Method for the Helmholtz Equation](report-en.pdf) | [`latex/main_EN.tex`](latex/main_EN.tex) |
| Español | [Método espectral de Galerkin con polinomios de Chebyshev para la ecuación de Helmholtz](report-es.pdf) | [`latex/main_ES.tex`](latex/main_ES.tex) |

It derives the weak form, the functions that vanish at the sides and the matrices, and studies the convergence and the condition number. Its figures come from the first version of the code, which solved one matrix for all the unknowns. The library uses the same functions and finds the same solution.

## How it works

The solution is a sum of products of Chebyshev polynomials, combined so that they satisfy the conditions of the sides. The Galerkin method then gives a matrix with a simple structure. In two dimensions,

```math
A = K\otimes M + M\otimes K + s\,M\otimes M,
```

where $`K`$ and $`M`$ are the matrices of one axis. The vectors with $`Kv = \lambda Mv`$ make $`A`$ diagonal, with entries $`\lambda_i + \lambda_j + s`$. So the library solves one small eigenvalue problem per axis, and each solution is then a division between a few products of matrices.

[`docs/method.md`](docs/method.md) has the derivation, how the library keeps 14 digits at high degrees, and how to choose the degree.

## Limitations

- Only boxes. For other shapes, use finite elements, such as [scikit-fem](https://github.com/kinnala/scikit-fem).
- The coefficients are constant ([#3](https://github.com/Alisama20/chebhelmholtz/issues/3)). [Dedalus](https://github.com/DedalusProject/dedalus) and [shenfun](https://github.com/spectralDNS/shenfun) are general frameworks for spectral methods.
- At a corner, the solution is smooth only if the source and the data agree there. If they do not, the error falls with a power of the degree. If the value jumps from one side to the next, the error stays large next to that corner.
- The time of a solve grows with $`n^{d+1}`$, for $`n`$ points per axis in $`d`$ dimensions. With 256 × 256 points it takes 3 ms, and with 96 × 96 × 96, 60 ms.

## Contributing

Bug reports and pull requests are welcome. [CONTRIBUTING.md](CONTRIBUTING.md) explains how to set up the project and run the checks.

## Citation

See [CITATION.cff](CITATION.cff), or use "Cite this repository" on GitHub.

## Author

**A. S. Amari Rabah**

Project began as part of the coursework for *Numerical Analysis of PDEs and Approximation* — Master's Degree in Physics and Mathematics (Fisymat), University of Granada, Spain.

## License

[MIT](LICENSE)
