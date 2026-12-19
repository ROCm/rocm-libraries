# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The (field, value) probes of the two transpose bridge tests
(test_batched_transpose_cpp_bridge.py, test_transpose_bc_cpp_bridge.py) and the
way each is run.

Every probe sets ONE field of a spec (or the arch) to a value of a type the
Python spec lets through: None, a bool, an int subclass, an integral and a
non-integral float, a numeric and a non-numeric str, a str subclass, bytes,
objects with ``__index__`` / ``__float__`` / ``__int__`` / ``__str__``, huge
ints, the empty string, Fraction and Decimal. A handful of combined probes
(several fields at once) follow. ``python_outcome`` is what Python does with
it (construct, ``is_valid_spec``, build, ``kernel_name``, serialize, lower);
the bridge tests assert the native outcome equals it, and name the few values
the C++ engine cannot carry.
"""

from __future__ import annotations

from decimal import Decimal
from fractions import Fraction

from unknown_arch_values import UNKNOWN_ARCH_SPELLINGS


class IntSub(int):
    pass


class StrSub(str):
    pass


class HasIndex:
    def __init__(self, v):
        self.v = v

    def __index__(self):
        return self.v


class HasFloat:
    def __init__(self, v):
        self.v = v

    def __float__(self):
        return float(self.v)


class HasInt:
    def __init__(self, v):
        self.v = v

    def __int__(self):
        return self.v


class HasStr:
    def __str__(self):
        return "f16"


class EqF16:
    """Equal to "f16", though not a str."""

    def __eq__(self, other):
        return other == "f16"

    def __hash__(self):
        return 1


class Falsy:
    def __bool__(self):
        return False


class Boom:
    def __bool__(self):
        raise RuntimeError("boom")


def int_values(base):
    return [
        None,
        True,
        False,
        IntSub(base),
        float(base),
        base + 0.5,
        -base - 0.5,
        -0.5,
        float("inf"),
        float("-inf"),
        float("nan"),
        1e30,
        -1e30,
        Fraction(base),
        Decimal(base),
        complex(base),
        str(base),
        "abc",
        StrSub(str(base)),
        str(base).encode(),
        HasIndex(base),
        HasFloat(base),
        HasInt(base),
        2**40,
        -(2**40),
        2**31,
        -(2**31),
        2**31 - 1,
        "",
        0,
        -1,
        -base,
        -base - 1,
        -(2**31) - 1,
    ]


STR_VALUES = [
    None,
    True,
    5,
    "f16",
    "bf16",
    "fp16",
    StrSub("f16"),
    StrSub("bf16"),
    b"f16",
    "",
    "x",
    HasStr(),
    EqF16(),
    1.5,
    ["f16"],
    ("f16",),
    "f16\0",
    "\ud800",
    "F16",
    "f'16",
    "f16\n",
]
NAME_VALUES = [
    None,
    True,
    False,
    0,
    5,
    "",
    "n",
    StrSub("n"),
    b"n",
    "a\0b",
    "\ud800",
    HasStr(),
    ["a"],
    [],
    1.5,
    0.0,
    "\u00e9/x",
    "n" * 3000,
]
BOOL_VALUES = [
    None,
    True,
    False,
    0,
    1,
    "",
    "x",
    [],
    [1],
    1.5,
    0.0,
    b"",
    HasStr(),
    Falsy(),
]
ARCH_VALUES = [
    None,
    5,
    "gfx950",
    StrSub("gfx950"),
    b"gfx950",
    "",
    "gfx000",
    "gfx950\0",
    "\ud800",
    HasStr(),
    ["gfx950"],
    1.5,
    "gfx942",
    "gfx1151",
    *UNKNOWN_ARCH_SPELLINGS,
]


def batched_cases():
    """``(label, spec kwargs, arch)`` of the batched_transpose probes."""
    fields = dict(
        tile_m=int_values(64),
        tile_n=int_values(64),
        vec=int_values(8),
        lds_pad=int_values(8),
        dtype=STR_VALUES,
        name=NAME_VALUES,
    )
    for field, values in fields.items():
        for i, value in enumerate(values):
            yield f"{field}[{i}]={value!r}"[:60], {field: value}, "gfx950"
    for i, kwargs in enumerate(
        [
            dict(tile_m=64.0, tile_n=64.0),
            dict(tile_m=32.0, tile_n=32.0, vec=4, lds_pad=4.0),
            dict(tile_m=64.0, lds_pad=True),
            dict(tile_m=64.0, name=False),
            dict(tile_m=64.0, name="a\0b"),
            dict(lds_pad=8.5, name=0),
            dict(lds_pad=-8.5),
            dict(lds_pad=-63.5),
            dict(lds_pad=-64.0),
            dict(lds_pad=1000.5, tile_m=16.0, tile_n=16, vec=2),
            dict(tile_m=Fraction(64), tile_n=64),
            dict(tile_m=Decimal(64)),
            dict(tile_m=64.0, dtype="bf16", lds_pad=True, name=""),
            # A zero, a negative and a past-32-bit-negative LDS staging size:
            # Python lowers a `[0 x i8]` / `[-N x i8]` pool, the lowerer the same.
            dict(lds_pad=-64),
            dict(lds_pad=-65),
            dict(lds_pad=-(2**31)),
            dict(tile_m=16, tile_n=16, vec=2, lds_pad=-16),
            dict(tile_m=32, tile_n=32, vec=4, lds_pad=-1000),
            dict(tile_m=64.0, lds_pad=-64.0),
        ]
    ):
        yield f"combo[{i}]", kwargs, "gfx950"
    for i, arch in enumerate(ARCH_VALUES):
        yield f"arch[{i}]={arch!r}"[:60], {}, arch


def transpose_bc_cases():
    """``(label, spec kwargs, arch)`` of the transpose_bc probes."""
    fields = dict(
        tile_m=int_values(64),
        tile_n=int_values(64),
        vec=int_values(8),
        dtype=STR_VALUES,
        use_buffer_io=BOOL_VALUES,
        name=NAME_VALUES,
    )
    for field, values in fields.items():
        for i, value in enumerate(values):
            yield f"{field}[{i}]={value!r}"[:60], {field: value}, "gfx950"
    for i, kwargs in enumerate(
        [
            dict(tile_m=64.0, tile_n=64.0),
            dict(tile_m=32.0, tile_n=32.0, vec=4),
            dict(tile_m=64.0, name=False),
            dict(tile_m=64.0, use_buffer_io=1),
            dict(tile_m=64.0, name="a\0b", use_buffer_io=True),
            dict(tile_m=Fraction(64), tile_n=64),
            dict(tile_m=Decimal(64)),
            dict(tile_m=64.0, dtype="bf16", use_buffer_io=[1]),
            dict(tile_m=64.0, use_buffer_io=Boom()),
            dict(vec=3, use_buffer_io=Boom()),
        ]
    ):
        yield f"combo[{i}]", kwargs, "gfx950"
    for i, arch in enumerate(ARCH_VALUES):
        yield f"arch[{i}]={arch!r}"[:60], {}, arch


def outcome(fn):
    """``("ok", text)`` or ``("err", type name, message)`` of ``fn()``."""
    try:
        return ("ok", fn())
    except BaseException as e:  # noqa: BLE001 - the outcome is the point
        return ("err", type(e).__name__, str(e))
