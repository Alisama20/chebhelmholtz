# chebhelmholtz

[![CI](https://github.com/Alisama20/chebhelmholtz/actions/workflows/ci.yml/badge.svg)](https://github.com/Alisama20/chebhelmholtz/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/chebhelmholtz)](https://pypi.org/project/chebhelmholtz/)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

The heat inside batteries and pipes, electrostatics, sound and energy levels, with spectral methods:

- **Heat in round bodies with layers**, such as batteries, pipes and cans, exact in time. And the other way around: **the temperature inside a battery from a thermometer on its surface.**
- **The Poisson and Helmholtz equations** in boxes, discs and cylinders. For smooth solutions, 30 points per axis can give 14 digits.
- **Coefficients that depend on the position**, in a box: materials that are not uniform, and the energy levels of a quantum particle.
- **Any condition at each side:** the value, the derivative, or a mix of both. An axis can also be periodic.
- **A solution you can use:** evaluate it at any point, differentiate it and integrate it.

![Cuts of the same battery cooled by its side, by one end and by both, and its hottest point against the strength of the cooling](docs/images/battery.png)

*Which side of a battery to cool? This one makes 5 W. Heat moves 150 times better along its axis than along its radius, but the ends are small. With weak cooling the side wins, and with water on both ends the hottest point falls from 56 to 34 °C. The cuts are at the dashed line.* [`battery.py`](examples/battery.py)

It only needs NumPy and SciPy. The tests compare the solvers with solutions known in closed form.

## Installation

```bash
pip install chebhelmholtz
```

## The heat in a battery

A cell of the size 18650 on a cold plate, with the properties that Drake et al. measured [1]:

```python
import numpy as np
from chebhelmholtz import Layer, RoundBody

# The conductivity has two numbers: along the radius and along the axis.
roll = Layer(thickness=0.009, conductivity=(0.20, 30.4), capacity=2362 * 1720)
cell = RoundBody([roll], height=0.065, cooling={"bottom": 3000})

times = np.linspace(0, 1800, 181)
film = cell.heat(times, power=5.0, ambient=25.0, start=25.0)
film(0.0, 0.065)[-1]  # 52.5 degrees at the top of the core, after half an hour
film.leaving("bottom")[-1]  # 4.99 W into the plate
```

The power and the temperature around can change with the time, and each side has its own cooling. A film can go on with another cooling, for example when a fan starts. There is no error from the steps in time, and an hour in steps of one second takes 10 ms.

With a thermometer on the surface, `find_power` finds the heat that the cell makes, and then the temperature of its core. It does not need the current:

```python
surface = film(0.009, 0.0325)  # here, the measurements

found = cell.find_power(times, surface, at=(0.009, 0.0325))
found.power[-1]  # 5.00 W, and found.power_error is its error
found(0.0, 0.065)[-1]  # 52.5
```

Layers of several materials make a pipe with steam and insulation:

```python
steel = Layer(0.005, 16.0, 4e6)
wool = Layer(0.030, 0.04, 1e5)
pipe = RoundBody([steel, wool], 1.0, {"bore": 1000, "side": 10}, bore=0.02)
pipe.steady(ambient={"bore": 150, "side": 20}).leaving("side")  # 37.8 W for each metre
```

### Against measurements

![Temperature of the core of a battery in four tests, measured and found from the surface](docs/images/battery_core.png)

*A cell with the changing current of a hybrid car. Blue: a thermometer in its core, through a hole. Orange: the core that `find_power` finds from the thermometer on the surface, in grey.* [`battery_core.py`](benchmarks/battery_core.py)

Richardson, Zhao and Howey measured these four tests in 2016 [2]. The properties and the cooling of the cell are theirs:

| Heat leaves through | The core gets hotter by | Error of `find_power` | Largest error | Error of their filter |
|---|---|---|---|---|
| one end, test 1 | 15 °C | 0.13 °C | 0.40 °C | 0.3 °C |
| one end, test 2 | 10 °C | 0.12 °C | 0.25 °C | 0.4 °C |
| the side, test 1 | 12 °C | 0.27 °C | 0.47 °C | 0.4 °C |
| the side, test 2 | 10 °C | 0.26 °C | 0.45 °C | 0.4 °C |

Their filter also needs the current and the voltage, but it works in real time. Here the whole test is used at once.

The cooling has to be the one of your cell. An error of 10 % in it moves the core by 0.2 to 0.5 °C here. [`docs/method.md`](docs/method.md#limits) has a case where this goes wrong.

1. S. J. Drake et al., *Measurement of anisotropic thermophysical properties of cylindrical Li-ion cells*, [J. Power Sources 252, 298 (2014)](https://doi.org/10.1016/j.jpowsour.2013.11.107).
2. R. R. Richardson, S. Zhao and D. A. Howey, *On-board monitoring of 2-D spatially-resolved temperatures in cylindrical lithium-ion batteries: Part II. State estimation via impedance-based temperature sensing*, [J. Power Sources 327, 726 (2016)](https://doi.org/10.1016/j.jpowsour.2016.06.104).

## Poisson and Helmholtz equations

<img align="right" width="230" alt="Three drops of a reacting substance grow into a labyrinth inside a square" src="docs/images/patterns.gif">

`Helmholtz` and `Elliptic` solve

```math
-\nabla^2 u + s\,u = f \qquad\text{and}\qquad -\nabla\cdot(a\,\nabla u) + c\,u = f
```

There is no large matrix. A solve in two dimensions takes about a millisecond, and a new $`s`$ costs nothing more. A source in a rectangle, with $`u = 0`$ at the sides:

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
| Heat in a can and in a rod cooled by air, against the time | series | 1e-5 |
| Heat through the layers of a pipe | sum of resistances | 1e-6 |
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

- Only boxes, discs, cylinders and tubes. For other shapes, use finite elements, such as [scikit-fem](https://github.com/kinnala/scikit-fem).
- `RoundBody` has no changes around the axis, its properties do not depend on the temperature, and the heat that leaves grows in proportion to the temperature.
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
