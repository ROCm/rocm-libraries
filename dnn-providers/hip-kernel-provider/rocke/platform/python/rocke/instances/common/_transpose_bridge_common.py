# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""What the two transpose bridges (``batched_transpose_bridge.py``,
``transpose_bc_bridge.py``) share: the carrying of a spec the Python builder
accepted into the arguments of the C++ twin.

The transposes' Python specs are plain dataclasses and their validators only
test membership, comparison and arithmetic, so Python builds specs whose fields
are not plain ints or strs: ``64.0`` for a tile, ``True`` or ``8.5`` for
``lds_pad``, ``0`` or ``False`` for a name. A bridge keeps what Python does:

* a spec whose fields are all in the twin's strict domain (an int that is not a
  bool and fits a C int, a str, ``None`` for the name) goes to the engine as it
  is, and the twin's own validator and builder decide;
* any other spec first goes through Python's own checks, in Python's order, by
  running the Python builder: whatever it raises is raised, unchanged. A spec
  Python builds is then carried to the twin as the values the builder derived
  from it (the kernel name, the integer each numeric field stands for, whether
  ``max_workgroup_size`` is a float), so the twin emits Python's text;
* only a value the C struct truly cannot carry is a ``NotImplementedError``
  (an int outside a C int, a NUL or a lone surrogate in a string, a type whose
  numeric value this module does not know how to read).
"""

from __future__ import annotations

from decimal import Decimal
from numbers import Real
from typing import Tuple

INT32_MIN = -(2**31)
INT32_MAX = 2**31 - 1


def is_c_int(v: object) -> bool:
    """An ``int`` (subclass included) that is not a ``bool`` and fits a C int."""
    return (
        isinstance(v, int) and not isinstance(v, bool) and INT32_MIN <= v <= INT32_MAX
    )


def carriable(text: str) -> bool:
    """Whether a C string can carry ``text``: no NUL, and a UTF-8 form."""
    if "\0" in text:
        return False
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def to_c_int(key: str, value: object) -> int:
    """``int(value)`` of a numeric field of a spec Python built, as the C int
    the twin takes: ``bool`` and ``int`` are their value, any other real number
    (``float``, ``Fraction``, ``Decimal`` ...) is truncated toward zero, as
    ``int()`` does. ``NotImplementedError`` for a value of another type, and for
    one outside a C int (which Python's unbounded ints and floats build)."""
    if not isinstance(value, (bool, int, Real, Decimal)):
        raise NotImplementedError(
            f"{key}={value!r} ({type(value).__name__}) builds in Python, but the C++ "
            "engine reads only a real number there; use the python backend"
        )
    try:
        n = int(value)
    except (OverflowError, ValueError):
        n = INT32_MAX + 1  # inf, nan: outside a C int
    if not INT32_MIN <= n <= INT32_MAX:
        raise NotImplementedError(
            f"{key}={value!r} builds in Python, but is outside a C int; "
            "use the python backend"
        )
    return n


def derived(kernel, arch: object) -> Tuple[str, bool]:
    """``(kernel name, max_workgroup_size is a float)`` of a kernel Python built;
    ``NotImplementedError`` for a name or an arch a C string cannot carry."""
    if not isinstance(arch, str):
        raise NotImplementedError(
            f"arch={arch!r} ({type(arch).__name__}) builds in Python, but the C++ "
            "engine reads only a str there; use the python backend"
        )
    name = kernel.name
    if not carriable(name):
        raise NotImplementedError(
            "the kernel name holds a NUL or a character with no UTF-8 form, which "
            "the C++ engine's C string cannot carry; use the python backend"
        )
    return name, isinstance(kernel.attrs["max_workgroup_size"], float)
