import warnings

from .base import AcquisitionStrategy
from .sego import SEGO
from .vfpi import VFPI
from .mosego import MOSEGO
from .bisego import BiSEGO
from .qpgp import qPGP
from .qsego import qSEGO, qLogEI

__all__ = [
    "AcquisitionStrategy",
    "SEGO",
    "VFPI",
    "MOSEGO",
    "BiSEGO",
    "qPGP",
    "qSEGO",
    "qLogEI",
]


def __getattr__(name: str):
    if name == "MFSEGO":
        warnings.warn(
            "'MFSEGO' is deprecated and will be removed in a future release; "
            "use 'SEGO' instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        return SEGO
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
