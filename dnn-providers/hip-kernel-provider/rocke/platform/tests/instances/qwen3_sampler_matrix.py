# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The probe matrix of the gfx1250 greedy sampler bridge: one list of
``(field, label, value)`` per field of ``Qwen3GreedySamplerSpec`` (and the build's
``arch``), covering None, bool, int subclasses, integral and non-integral floats,
NaN/inf, numeric and non-numeric str, str subclasses, bytes, objects that define
only ``__index__`` / ``__int__`` / ``__float__`` / ``__str__`` / ``__eq__``,
huge ints, the empty string, NUL and lone-surrogate strings.

Not a test module: ``test_qwen3_sampler_cpp_matrix.py`` runs each entry through the
Python engine and the native one and compares outcomes; ``qwen3_sampler_matrix_probe``
(see that file's docstring) prints the Python side.
"""

from __future__ import annotations

import fractions
import decimal
import math

try:  # numpy integers are probed when numpy is installed (it is a rocKE dependency)
    import numpy as _np
except ImportError:  # pragma: no cover
    _np = None


class Str(str):
    pass


class Int(int):
    pass


class Float(float):
    pass


class Idx:
    """Only ``__index__``."""

    def __index__(self):
        return 64


class Intish:
    """Only ``__int__``."""

    def __int__(self):
        return 64


class Floatish:
    """Only ``__float__``."""

    def __float__(self):
        return 64.0


class Strish:
    """Only ``__str__`` (and ``__eq__`` to nothing)."""

    def __str__(self):
        return "f32"


class EqF32:
    """Equal to the string "f32" (so ``in`` accepts it) but not a str."""

    def __eq__(self, other):
        return other == "f32"

    def __hash__(self):
        return 1

    def __str__(self):
        return "f32"


class Arith:
    """Supports ``-`` and ``&`` like a power of two, nothing else."""

    def __sub__(self, other):
        return 63

    def __and__(self, other):
        return 0

    def __format__(self, spec):
        return "arith"


class Falsy:
    """A non-str that is falsy."""

    def __bool__(self):
        return False


class Truthy:
    """A non-str that is truthy and has a __str__."""

    def __str__(self):
        return "named"


_NAN = float("nan")
_INF = float("inf")

DTYPE_VALUES = [
    ("None", None),
    ("True", True),
    ("False", False),
    ("0", 0),
    ("1", 1),
    ("1.5", 1.5),
    ("nan", _NAN),
    ("empty", ""),
    ("space", " "),
    ("f32", "f32"),
    ("fp32", "fp32"),
    ("bf16", "bf16"),
    ("fp16", "fp16"),
    ("f16", "f16"),
    ("F32", "F32"),
    ("f64", "f64"),
    ("i32", "i32"),
    ("f32 trailing space", "f32 "),
    ("f32 newline", "f32\n"),
    ("f32 NUL", "f32\0"),
    ("NUL f32", "\0f32"),
    ("lone surrogate", "\ud800"),
    ("non-ASCII", "f\u00e932"),
    ("bytes f32", b"f32"),
    ("bytearray f32", bytearray(b"f32")),
    ("Str f32", Str("f32")),
    ("Str f16", Str("f16")),
    ("Str bad", Str("zzz")),
    ("Strish", Strish()),
    ("EqF32", EqF32()),
    ("Idx", Idx()),
    ("tuple f32", ("f32",)),
    ("list f32", ["f32"]),
    ("dict", {}),
]

BLOCK_SIZE_VALUES = [
    ("None", None),
    ("True", True),
    ("False", False),
    ("0", 0),
    ("1", 1),
    ("2", 2),
    ("3", 3),
    ("6", 6),
    ("32", 32),
    ("64", 64),
    ("256", 256),
    ("1024", 1024),
    ("2048", 2048),
    ("4096", 4096),
    ("-1", -1),
    ("-2", -2),
    ("-8", -8),
    ("INT_MAX", 2**31 - 1),
    ("INT_MIN", -(2**31)),
    ("INT_MIN+1", -(2**31) + 1),
    ("2**30", 1 << 30),
    ("2**30+1", (1 << 30) + 1),
    ("2**31", 1 << 31),
    ("2**32", 1 << 32),
    ("2**40", 1 << 40),
    ("2**40+1", (1 << 40) + 1),
    ("2**63", 1 << 63),
    ("2**100", 1 << 100),
    ("-2**40", -(1 << 40)),
    ("Int(64)", Int(64)),
    ("Int(3)", Int(3)),
    ("Int(0)", Int(0)),
    ("64.0", 64.0),
    ("63.5", 63.5),
    ("-0.0", -0.0),
    ("nan", _NAN),
    ("inf", _INF),
    ("Float(64.0)", Float(64.0)),
    ("'64'", "64"),
    ("''", ""),
    ("'1e3'", "1e3"),
    ("'abc'", "abc"),
    ("b'64'", b"64"),
    ("Str('64')", Str("64")),
    ("Idx", Idx()),
    ("Intish", Intish()),
    ("Floatish", Floatish()),
    ("Arith", Arith()),
    ("Fraction(64)", fractions.Fraction(64)),
    ("Decimal(64)", decimal.Decimal(64)),
    ("complex(64)", complex(64)),
    ("(64,)", (64,)),
    ("[64]", [64]),
]
if _np is not None:
    BLOCK_SIZE_VALUES += [
        ("np.int64(64)", _np.int64(64)),
        ("np.int64(3)", _np.int64(3)),
        ("np.int32(64)", _np.int32(64)),
        ("np.bool_(True)", _np.bool_(True)),
        ("np.float64(64)", _np.float64(64.0)),
    ]

NAME_VALUES = [
    ("None", None),
    ("empty", ""),
    ("True", True),
    ("False", False),
    ("0", 0),
    ("1", 1),
    ("0.0", 0.0),
    ("1.5", 1.5),
    ("nan", _NAN),
    ("b''", b""),
    ("b'x'", b"x"),
    ("[]", []),
    ("['a']", ["a"]),
    ("()", ()),
    ("('a',)", ("a",)),
    ("{}", {}),
    ("a", "a"),
    ("a/b", "a/b"),
    ("slash only", "/"),
    ("a b", "a b"),
    ("newline", "a\nb"),
    ("tab/DEL/ESC", "t\tab\x7fdel\x1bX"),
    ("NUL inside", "a\0b"),
    ("only NUL", "\0"),
    ("lone surrogate", "\ud800"),
    ("non-ASCII", "\u00e9\u4e2d\U0001f600"),
    ("Str('abc')", Str("abc")),
    ("Str('')", Str("")),
    ("Strish", Strish()),
    ("Falsy", Falsy()),
    ("Truthy", Truthy()),
    ("Idx", Idx()),
    ("1000 chars", "k" * 1000),
    ("1001 chars", "k" * 1001),
    ("1500 chars", "k" * 1500),
    ("100000 chars", "k" * 100000),
    ("UTF-8 5000 bytes", "\u00e9\u4e2d\U0001f600" * 600),
]

ARCH_VALUES = [
    ("gfx1250", "gfx1250"),
    ("gfx950", "gfx950"),
    ("gfx942", "gfx942"),
    ("gfx90a", "gfx90a"),
    ("gfx908", "gfx908"),
    ("gfx1151", "gfx1151"),
    ("gfx1201", "gfx1201"),
    ("None", None),
    ("True", True),
    ("5", 5),
    ("1.5", 1.5),
    ("empty", ""),
    ("space", " "),
    ("GFX1250", "GFX1250"),
    ("gfx000", "gfx000"),
    ("gfx1250 trailing space", "gfx1250 "),
    ("gfx1250 newline", "gfx1250\n"),
    ("gfx1250 NUL tail", "gfx1250\0abc"),
    ("NUL", "\0"),
    ("quote'", "gfx'250"),
    ('quote"', 'gfx"250'),
    ("backslash", "gfx\\250"),
    ("non-ASCII", "gfx\u00e9"),
    ("lone surrogate", "\ud800"),
    ("300 chars", "x" * 300),
    ("bytes", b"gfx1250"),
    ("Str gfx1250", Str("gfx1250")),
    ("Str gfx000", Str("gfx000")),
    ("Strish", Strish()),
    ("Idx", Idx()),
    ("tuple", ("gfx1250",)),
]

MATRIX = (
    [("logits_dtype", label, v) for label, v in DTYPE_VALUES]
    + [("block_size", label, v) for label, v in BLOCK_SIZE_VALUES]
    + [("name", label, v) for label, v in NAME_VALUES]
    + [("arch", label, v) for label, v in ARCH_VALUES]
)


def case_id(case):
    field, label, _ = case
    return f"{field}={label}"


# The only places native may differ from Python. Each entry: (field, label) ->
# why (the converted value cannot be carried by the C spec struct or by a C
# string). The test asserts native raises NotImplementedError exactly here.
UNCARRIABLE = {
    (
        "block_size",
        "True",
    ): "Python builds it and names the kernel '..._bsTrue'; a C int is 1",
    (
        "block_size",
        "False",
    ): "Python builds it and names the kernel '..._bsFalse'; a C int is 0",
    ("block_size", "2**31"): "an int past INT_MAX: the C struct field is an int",
    ("block_size", "2**32"): "an int past INT_MAX: the C struct field is an int",
    ("block_size", "2**40"): "an int past INT_MAX: the C struct field is an int",
    ("block_size", "2**63"): "an int past INT_MAX: the C struct field is an int",
    ("block_size", "2**100"): "an int past INT_MAX: the C struct field is an int",
    ("name", "NUL inside"): "a C string cannot hold NUL; Python builds the name",
    ("name", "only NUL"): "a C string cannot hold NUL; Python builds the name",
    ("name", "lone surrogate"): "a lone surrogate has no UTF-8 form for the C string",
}
