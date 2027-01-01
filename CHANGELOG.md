# Changelog

This project follows [Semantic Versioning](https://semver.org).

## [0.3.0] - 2027-01-01

### Added

- `RoundBody` and `Layer`: heat against the time in round bodies with layers, such as batteries, pipes and cans (#12). Each layer can conduct in a different way along the radius and the axis, and each side has its own cooling. It is exact in time.
- `RoundBody.find_power`: the heat that a body makes, and its temperature inside, from thermometers on its surface (#12).
- `benchmarks/battery_core.py`: the temperature in the core of a battery against published measurements.
- Example: which side of a battery to cool.

## [0.2.0] - 2026-12-23

### Added

- Periodic axes, with `boundaries="periodic"` (#4). `Function` has a `periodic` parameter for them.
- `Elliptic`: coefficients that depend on the position (#3). `Elliptic.modes` gives the energy levels of a potential (#7).
- `Disc` and `Cylinder`: the same equations in round domains (#8). `DiscFunction` is their solution.
- Examples: convection of a fluid heated from below, energy levels of a ring of six wells, heat in an irregular material, modes of a drum, and heat in a can.

## [0.1.0] - 2026-12-23

### Added

- `Helmholtz`: a direct solver for $`-\nabla^2 u + s\,u = f`$ in a box of any size and number of dimensions, with any source (#1). Each side can fix the value, the derivative or a mix of both (`Robin`), with any data. The shift $`s`$ can be negative or complex.
- `Helmholtz.modes`: the first eigenvalues and modes of the box.
- `Function`: the solution, which can be evaluated at any point, differentiated and integrated. `tail` estimates its error.

### Changed

- The solver works with one axis at a time instead of one matrix for all the unknowns (#2). With 100 functions per axis it takes 9 ms instead of 5.7 s.
- The precision does not depend on the degree. It was limited by the condition number before.

### Removed

- The modules `chebyshev` and `scripts` of the coursework, and the notebook. They are in the tag [`coursework`](https://github.com/Alisama20/chebhelmholtz/tree/coursework).

[0.3.0]: https://github.com/Alisama20/chebhelmholtz/releases/tag/v0.3.0
[0.2.0]: https://github.com/Alisama20/chebhelmholtz/releases/tag/v0.2.0
[0.1.0]: https://github.com/Alisama20/chebhelmholtz/releases/tag/v0.1.0
