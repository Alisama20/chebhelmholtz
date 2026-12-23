# chebhelmholtz

[![CI](https://github.com/Alisama20/chebhelmholtz/actions/workflows/ci.yml/badge.svg)](https://github.com/Alisama20/chebhelmholtz/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/chebhelmholtz)](https://pypi.org/project/chebhelmholtz/)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

<img align="right" width="260" alt="Three drops of a reacting substance grow into a labyrinth inside a square" src="docs/images/patterns.gif">

A small Python library that solves the Poisson and Helmholtz equations in boxes, discs and cylinders:

```math
-\nabla^2 u + s\,u = f \qquad\text{and}\qquad -\nabla\cdot(a\,\nabla u) + c\,u = f
```

It is the equation of heat in equilibrium, electrostatics, sound at one frequency, and each implicit step of a diffusion problem. With $`a`$ and $`c`$ that depend on the position, it is also heat in a material that is not uniform, and the energy levels of a quantum particle.

- **Spectral accuracy.** For smooth solutions, 30 points per axis can give 14 digits.
- **Fast.** There is no large matrix. A solve in two dimensions takes about a millisecond, and a new $`s`$ costs nothing more.
- **Boxes** in one, two and three dimensions, **discs and cylinders**.
- **Coefficients that depend on the position**, in a box, with an iterative solver that starts from the direct one.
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

### Coefficients that depend on the position

`Elliptic` has the same domain, degree and boundaries, with a diffusivity $`a`$ and a reaction $`c`$:

```python
from chebhelmholtz import Elliptic


def conductivity(x, y):
    return 1 + 4 * np.exp(-10 * (x - y) ** 2)


wall = Elliptic([(0, 1), (0, 1)], 40, ["dirichlet", "neumann"], diffusivity=conductivity)
u = wall.solve(boundary=[(1.0, 0.0), 0.0])
u(0.25, 0.75)  # 0.6557
```

With $`a = 1/2`$ and $`c = V`$, `modes` gives the energy levels and the wave functions of a particle in a potential, in atomic units:

```python
def potential(x, y):
    return (x**2 + y**2) / 2 + 0.1 * x**2 * y**2


atom = Elliptic([(-8, 8), (-8, 8)], 48, diffusivity=0.5, reaction=potential)
levels, states = atom.modes(4)
levels  # 1.0234, 2.0675, 2.0675, 3.0689
```

### Discs and cylinders

`Disc` and `Cylinder` work like `Helmholtz`, with functions of `x`, `y` and `z`:

```python
from chebhelmholtz import Cylinder, Disc

frequencies = np.sqrt(Disc(1.0, 40).modes(4)[0])
frequencies  # 2.4048, 3.8317, 3.8317, 5.1356: a drum

can = Cylinder(1.0, (0, 3), (30, 24), boundaries=["dirichlet", "neumann"])
u = can.solve(lambda x, y, z: np.cos(np.pi * z / 3))
u(0.0, 0.0, 0.0)  # 0.2069
```

## Examples

Each script in [`examples/`](examples) writes the figure shown here. They also need Matplotlib and Pillow.

**Patterns** ([`patterns.py`](examples/patterns.py)). Two substances react and diffuse in a closed box (the model of Gray and Scott). Three drops grow into a labyrinth. It takes 8,600 solves with 151 × 151 points, about ten seconds.

![Concentration at four times, from three drops to a labyrinth](docs/images/patterns.png)

**Energy levels** ([`levels.py`](examples/levels.py)). An electron in a ring of six wells, like the ones of benzene. The levels have the pattern of the model of Hückel: one, two pairs, and one. It takes less than a second.

![Six energy levels and their wave functions, which have no nodal line, one, two and three](docs/images/levels.png)

**A drum** ([`drum.py`](examples/drum.py)). Its frequencies are the zeros of the Bessel functions, and the error is 1e-15. They are not multiples of the first one, so a drum has no clear note.

![Ten modes of a drum, with their frequencies over the first one](docs/images/drum.png)

**Heat in a can** ([`can.py`](examples/can.py)). Food in a can goes from 20 to 121 °C in steam. Its centre takes 78 minutes to reach 115 °C. The simulation agrees with the exact series within 0.01 °C.

![Temperature inside the can at four times, and the one of the centre against the time](docs/images/can.png)

**Heat in an irregular material** ([`conduction.py`](examples/conduction.py)). The conductivity changes by a factor of 25,000, and the heat follows the best paths.

![Conductivity of the material, and its temperature with the lines of flow](docs/images/conduction.png)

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
| Variable coefficients in 1D, 2D and 3D, with every kind of side | closed form | 1e-10 |
| Two oscillators at 45 degrees to the axes, 12 levels | closed form | 1e-9 |
| Legendre equation | closed form | 1e-10 |
| Modes of a disc and of a cylinder | zeros of the Bessel functions | 1e-12 |
| Discs and cylinders, with every kind of side | closed form | 1e-11 |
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

- Only boxes, discs and cylinders. For other shapes, use finite elements, such as [scikit-fem](https://github.com/kinnala/scikit-fem).
- The coefficients can depend on the position only in a box, and they must be smooth: at a jump between two materials the error falls slowly. `Elliptic` needs a positive diffusivity and a positive lowest eigenvalue to solve an equation, but not for its modes.
- [Dedalus](https://github.com/DedalusProject/dedalus) and [shenfun](https://github.com/spectralDNS/shenfun) are general frameworks for spectral methods.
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
