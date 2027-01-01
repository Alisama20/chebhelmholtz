"""Heat in round bodies, and the Poisson and Helmholtz equations, with spectral methods."""

from chebhelmholtz.box import Robin
from chebhelmholtz.disc import Cylinder, Disc, DiscFunction
from chebhelmholtz.elliptic import Elliptic
from chebhelmholtz.function import Function
from chebhelmholtz.heat import Film, FoundFilm, Layer, RoundBody
from chebhelmholtz.solver import Helmholtz

__all__ = [
    "Cylinder",
    "Disc",
    "DiscFunction",
    "Elliptic",
    "Film",
    "FoundFilm",
    "Function",
    "Helmholtz",
    "Layer",
    "Robin",
    "RoundBody",
]
__version__ = "0.3.0"
