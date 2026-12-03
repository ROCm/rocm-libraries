# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Compatibility alias: the tiling language moved to :mod:`rocke.tiling`.

This package keeps two things for one release:

- The old import paths. Every ``rocke.helpers.tiling.<module>`` name resolves to the module
  object ``rocke.tiling.<module>``. The alias is the same object, not a copy, so classes and
  ``isinstance`` checks agree under both names.
- The ``kernels`` subpackage. The GEMM kernels stay here until they move to ``rocke.kernels``.
  They import the tiling names from this package.

New code imports :mod:`rocke.tiling`. Rule R8 of the multi-arch RFC forbids ``rocke.tiling`` from
importing this package.
"""

from __future__ import annotations

import importlib
import importlib.abc
import importlib.util
import sys

import rocke.tiling as _tiling

_OLD = __name__  # "rocke.helpers.tiling"
_NEW = _tiling.__name__  # "rocke.tiling"
_KEEP = (_OLD + ".kernels",)  # subpackages that still live in this directory
# Modules that moved inside rocke.tiling: old relative name -> new relative name.
_RENAMED: dict = {"coalescing_probe": "probes.coalescing_probe"}


class _AliasFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """Resolve ``rocke.helpers.tiling.<x>`` to the already-loaded ``rocke.tiling.<x>``."""

    def find_spec(self, fullname, path=None, target=None):
        if not fullname.startswith(_OLD + "."):
            return None
        if any(fullname == k or fullname.startswith(k + ".") for k in _KEEP):
            return None
        return importlib.util.spec_from_loader(fullname, self)

    def __init__(self):
        self._real_spec = {}

    def create_module(self, spec):
        rel = spec.name[len(_OLD) + 1 :]
        head, _, tail = rel.partition(".")
        head = _RENAMED.get(head, head)
        module = importlib.import_module(
            f"{_NEW}.{head}" + (f".{tail}" if tail else "")
        )
        # The import system overwrites `module.__spec__` with the alias spec. Keep the real one.
        self._real_spec[id(module)] = module.__spec__
        return module

    def exec_module(self, module):  # the module is already executed under its real name
        module.__spec__ = self._real_spec.pop(id(module))


if not any(isinstance(f, _AliasFinder) for f in sys.meta_path):
    sys.meta_path.insert(0, _AliasFinder())

# Re-export the package namespace, private names and submodule attributes included.
globals().update(
    {
        k: v
        for k, v in vars(_tiling).items()
        if not (k.startswith("__") and k.endswith("__"))
    }
)
__all__ = list(getattr(_tiling, "__all__", ()))
