"""Deprecated module: MFSEGO was renamed to SEGO and moved to ``sego``."""

import warnings

from smt_optim.acquisition_strategies import sego

_RENAMED = {"MFSEGO": "SEGO"}


def __getattr__(name: str):
    target = _RENAMED.get(name, name)
    if not name.startswith("_") and hasattr(sego, target):
        warnings.warn(
            f"'smt_optim.acquisition_strategies.mfsego.{name}' is deprecated; "
            f"use 'smt_optim.acquisition_strategies.sego.{target}' instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        return getattr(sego, target)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
