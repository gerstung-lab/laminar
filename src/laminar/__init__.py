# Copyright 2026 German Cancer Research Center (DKFZ)
# SPDX-License-Identifier: Apache-2.0
"""Laminar: tissue embedding fields for imaging-based spatial transcriptomics, with one embedding per transcript.

Public names are imported lazily, so ``import laminar`` is fast and PyTorch is loaded only when :class:`Laminar` is
first used.
"""
from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

__version__ = "1.0.1"
__all__ = ["Field", "Laminar", "datasets", "pl", "read_transcripts", "subset", "__version__"]

_WHERE = {"Field": ("field", "Field"), "Laminar": ("model", "Laminar"), "read_transcripts": ("io", "read_transcripts"),
          "subset": ("io", "subset"), "datasets": ("datasets", None), "pl": ("pl", None)}

if TYPE_CHECKING:
    from . import datasets, pl
    from .field import Field
    from .io import read_transcripts, subset
    from .model import Laminar


def __getattr__(name: str) -> Any:
    """Import a public name the first time it is used."""
    if name not in _WHERE:
        raise AttributeError(f"module 'laminar' has no attribute {name!r}")
    module, attr = _WHERE[name]
    value = importlib.import_module(f".{module}", __name__)
    value = value if attr is None else getattr(value, attr)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
