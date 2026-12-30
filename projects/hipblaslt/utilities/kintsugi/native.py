# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Find the scorer's native module and keep one in-process copy of it per file.

``origami-score`` is built with its ``_origami_edit_delta`` module in one directory, so the
forecast loader (``space.origami.locate``) and the ranking loader
(``advisor.zeroshot.scoring.native_module``) both look beside the executable. Each then checks
the interface it needs.

The module registers its types when it is executed, so every caller shares the copy made by
the first one, in any thread. Nothing is added to ``sys.modules`` or ``sys.path``.
"""

import importlib.machinery
import importlib.util
import threading
from pathlib import Path

MODULE = "_origami_edit_delta"
# A kernel's reduction (_GlobalAccumulation) as the code the scorer reads. origami-score
# converts a logic file's reduction with the same table.
ACCUMULATION = {
    None: 0,
    "SingleBuffer": 1,
    "MultipleBuffer": 2,
    "MultipleBufferSingleKernel": 3,
    "PartialsBuffer": 4,
}

_EXTENSIONS = {}
# Held from the lookup of a file in _EXTENSIONS to the store of its module, because the MCP
# server asks for the module on worker threads.
_LOADING = threading.Lock()


def module_directory(executable):
    """The directory the scorer module is built into, which holds the ``origami-score`` file
    ``executable`` once symbolic links are resolved."""
    return Path(executable).resolve().parent


def extension_file(directory, suffixes=(".so",)):
    """The scorer's extension module in ``directory``, or None.

    Each of this interpreter's ``importlib.machinery.EXTENSION_SUFFIXES`` that ends with one
    of ``suffixes`` is tried in turn, so the build for this Python version comes before a
    stable ABI build and a generic one. A build for another Python version is taken only when
    none of these files exists, as the first file in name order of the first of ``suffixes``
    that has one, and loading it then reports why this interpreter cannot load it.
    """
    directory = Path(directory)
    for suffix in importlib.machinery.EXTENSION_SUFFIXES:
        found = directory / f"{MODULE}{suffix}"
        if suffix.endswith(tuple(suffixes)) and found.is_file():
            return found
    for suffix in suffixes:
        found = sorted(directory.glob(f"{MODULE}*{suffix}"))
        if found:
            return found[0]
    return None


def extension(path, name):
    """The extension module in the file ``path``, executed once per process."""
    key = str(Path(path).resolve())
    with _LOADING:
        if key not in _EXTENSIONS:
            loader = importlib.machinery.ExtensionFileLoader(name, key)
            spec = importlib.util.spec_from_file_location(name, key, loader=loader)
            module = importlib.util.module_from_spec(spec)
            loader.exec_module(module)
            _EXTENSIONS[key] = module
        return _EXTENSIONS[key]


def is_type_field(key):
    """Whether a problem-type key holds a data type, by the rule the scorer module applies.
    Every such field must hold ids of TensileLite's type table, read by a ranking or not."""
    return "DataType" in key or key == "F32XdlMathOp"
