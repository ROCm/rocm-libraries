# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The probe matrix of the batched contraction bridge: one list of
``(field, label, value)`` per input of the Python builder -- every field of
``BatchedContractionSpec``, of its ``TileSpec`` (9 ints) and its ``TraitSpec``
(3 strs, 15 flags, 8 ints, 3 optionals), the first batch dim, the whole batch
shape, the build's ``arch`` and the grid's ``m`` / ``n`` -- covering None, bool,
int subclasses, integral and non-integral floats, NaN / inf, numeric and
non-numeric str, str subclasses, bytes, objects that define only ``__index__`` /
``__int__`` / ``__float__`` / ``__str__`` / ``__bool__`` / ``__eq__``, huge ints,
the empty string, NUL and lone-surrogate strings, quotes and control characters,
numpy scalars, and strings far longer than any fixed buffer.

Not a test module: ``test_batched_contraction_cpp_matrix.py`` runs each entry
through the Python builder and the native one and compares outcomes.

What may be a ``NotImplementedError`` natively (a value Python accepts that the C
struct cannot carry without changing what Python emits) is decided by the oracle
in the matrix test, not by a list kept here: see its docstring for the classes.
"""

from __future__ import annotations

import decimal
import fractions

import numpy as _np

from unknown_arch_values import UNKNOWN_ARCH_SPELLINGS

from rocke.instances.common.gemm_universal import TileSpec, TraitSpec


class Str(str):
    pass


class ReprStr(str):
    """A str subclass with a custom repr (like NumPy 2.x np.str_)."""

    def __repr__(self):
        return f"ReprStr({str.__repr__(self)})"


class Int(int):
    pass


class Float(float):
    pass


class WeirdInt(int):
    """An int whose text is not its value."""

    def __format__(self, spec):
        return "weird"

    def __str__(self):
        return "weird"

    __repr__ = __str__


class Idx:
    """Only ``__index__``."""

    def __init__(self, v):
        self.v = v

    def __index__(self):
        return self.v


class Intish:
    """Only ``__int__``."""

    def __init__(self, v):
        self.v = v

    def __int__(self):
        return self.v


class Floatish:
    """Only ``__float__``."""

    def __init__(self, v):
        self.v = v

    def __float__(self):
        return float(self.v)


class Strish:
    """Only ``__str__``."""

    def __init__(self, text):
        self.text = text

    def __str__(self):
        return self.text


class EqStr:
    """Equal to one string (so ``==`` accepts it) but not a str."""

    def __init__(self, text):
        self.text = text

    def __eq__(self, other):
        return other == self.text

    def __hash__(self):
        return hash(self.text)

    def __str__(self):
        return self.text


class Falsy:
    def __bool__(self):
        return False


class Truthy:
    def __str__(self):
        return "named"


_NAN = float("nan")
_INF = float("inf")


def _numeric_probes(base):
    """Probes of an int field whose valid baseline is ``base``."""
    return [
        ("base", base),
        ("None", None),
        ("True", True),
        ("False", False),
        ("0", 0),
        ("1", 1),
        ("-1", -1),
        ("2", 2),
        ("Int", Int(base)),
        ("WeirdInt", WeirdInt(base)),
        ("float", float(base)),
        ("float+.5", base + 0.5),
        ("float-.5", base - 0.5),
        ("Float", Float(base)),
        ("nan", _NAN),
        ("inf", _INF),
        ("-inf", -_INF),
        ("str", str(base)),
        ("Str digits", Str(str(base))),
        ("str non-numeric", "x"),
        ("empty", ""),
        ("bytes", str(base).encode()),
        ("Idx", Idx(base)),
        ("Intish", Intish(base)),
        ("Floatish", Floatish(base)),
        ("Fraction", fractions.Fraction(base, 1)),
        ("Fraction 1/2", fractions.Fraction(1, 2)),
        ("Decimal", decimal.Decimal(base)),
        ("np.int64", _np.int64(base)),
        ("np.int32", _np.int32(base)),
        ("np.float64", _np.float64(base)),
        ("np.bool_", _np.bool_(True)),
        ("INT_MAX", 2**31 - 1),
        ("INT_MAX+1", 2**31),
        ("INT_MIN", -(2**31)),
        ("INT_MIN-1", -(2**31) - 1),
        ("2**40", 2**40),
        ("2**70", 2**70),
        ("-2**70", -(2**70)),
        ("float 1e30", 1e30),
        ("tuple", (base,)),
        ("list", [base]),
    ]


def _bool_probes():
    return [
        ("False", False),
        ("True", True),
        ("None", None),
        ("0", 0),
        ("1", 1),
        ("2", 2),
        ("-1", -1),
        ("Int(1)", Int(1)),
        ("0.0", 0.0),
        ("1.0", 1.0),
        ("0.5", 0.5),
        ("nan", _NAN),
        ("empty str", ""),
        ("str x", "x"),
        ("str False", "False"),
        ("Str x", Str("x")),
        ("bytes", b"x"),
        ("empty bytes", b""),
        ("empty list", []),
        ("list [0]", [0]),
        ("tuple", (1,)),
        ("Falsy", Falsy()),
        ("Truthy", Truthy()),
        ("Idx(1)", Idx(1)),
        ("np.bool_ True", _np.bool_(True)),
        ("np.bool_ False", _np.bool_(False)),
        ("np.int64 0", _np.int64(0)),
        ("2**40", 2**40),
    ]


def _str_probes(base, others):
    out = [("base", base), ("None", None), ("True", True), ("0", 0), ("1.5", 1.5)]
    out += [(f"member {o}", o) for o in others]
    out += [
        ("unknown", "zzz"),
        ("empty", ""),
        ("space", " "),
        ("trailing space", base + " "),
        ("newline", base + "\n"),
        ("upper", base.upper()),
        ("NUL", base + "\0"),
        ("NUL first", "\0" + base),
        ("lone surrogate", "\ud800"),
        ("non-ASCII", "\u00e9" + base),
        ("emoji", base + "\U0001f600"),
        ("single quote", "a'b"),
        ("double quote", 'a"b'),
        ("both quotes", "a'b\"c"),
        ("backslash", "a\\b"),
        ("control", "a\x01\x7fb"),
        ("Str base", Str(base)),
        ("Str member", Str(others[0])),
        ("Str unknown", Str("zzz")),
        ("bytes", base.encode()),
        ("bytearray", bytearray(base.encode())),
        ("Strish base", Strish(base)),
        ("Strish member", Strish(others[0])),
        ("Strish unknown", Strish("zzz")),
        ("EqStr member", EqStr(others[0])),
        ("tuple", (base,)),
        ("list", [base]),
        ("int 64", 64),
        ("np.str_", _np.str_(base)),
        ("long 5000", base + "x" * 5000),
    ]
    return out


NAME_PROBES = [
    ("base", "rocke_batched_contraction"),
    ("custom", "bc_custom"),
    ("None", None),
    ("True", True),
    ("False", False),
    ("0", 0),
    ("1.5", 1.5),
    ("empty", ""),
    ("space", " "),
    ("NUL", "a\0b"),
    ("lone surrogate", "a\ud800b"),
    ("non-ASCII", "n\u00e9m\u00e9"),
    ("emoji", "n\U0001f600"),
    ("quote", "a'b\"c"),
    ("newline", "a\nb"),
    ("control", "a\x01b"),
    ("Str", Str("bc_str")),
    ("Strish", Strish("bc_strish")),
    ("Truthy", Truthy()),
    ("Falsy", Falsy()),
    ("bytes", b"bc"),
    ("tuple", ("bc",)),
    ("list", ["bc"]),
    ("Int 7", Int(7)),
    ("np.str_", _np.str_("bc_np")),
    ("long 5000", "n" * 5000),
    ("long 100000", "n" * 100000),
]


def _gen():
    return (d for d in (2, 3))


class Fresh:
    """A probe that is built anew at each use (an iterator is single-use)."""

    def __init__(self, make):
        self.make = make

    def __call__(self):
        return self.make()


def resolve(value):
    return value() if isinstance(value, Fresh) else value


BATCH_SHAPE_PROBES = [
    ("(2, 3)", (2, 3)),
    ("[2, 3]", [2, 3]),
    ("()", ()),
    ("[]", []),
    ("(1,)", (1,)),
    ("(0, 3)", (0, 3)),
    ("(2, -3)", (2, -3)),
    ("(2, 3) rank 6", (1, 1, 1, 1, 1, 2)),
    ("(2**20, 2**20)", (2**20, 2**20)),
    ("(2**31-1,)", (2**31 - 1,)),
    ("(2**31,)", (2**31,)),
    ("(2**31-1,)*3", (2**31 - 1,) * 3),
    ("None", None),
    ("5", 5),
    ("2.5", 2.5),
    ("str '23'", "23"),
    ("empty str", ""),
    ("bytes", b"\x02\x03"),
    ("empty bytes", b""),
    ("bytearray", bytearray(b"\x02\x03")),
    ("range(1, 3)", range(1, 3)),
    ("range(0)", range(0)),
    ("generator", Fresh(_gen)),
    ("iterator", Fresh(lambda: iter((2, 3)))),
    ("set", {2, 3}),
    ("dict", {2: 1, 3: 1}),
    ("tuple of floats", (2.0, 3.0)),
    ("tuple of bools", (True, True)),
    ("tuple mixed", (2, 3.5)),
    ("tuple of strs", ("2", "3")),
    ("tuple of None", (None,)),
    ("np int array", _np.array([2, 3])),
    ("np empty array", _np.array([], dtype=int)),
    ("list of Int", [Int(2), Int(3)]),
    ("list of np.int64", [_np.int64(2), _np.int64(3)]),
    ("nested", ((2,), (3,))),
]

ARCH_PROBES = [
    ("gfx950", "gfx950"),
    ("gfx942", "gfx942"),
    ("gfx90a", "gfx90a"),
    ("gfx908", "gfx908"),
    ("gfx1250", "gfx1250"),
    ("gfx1100", "gfx1100"),
    ("gfx000", "gfx000"),
    ("empty", ""),
    ("None", None),
    ("5", 5),
    ("True", True),
    ("1.5", 1.5),
    ("upper", "GFX950"),
    ("trailing space", "gfx950 "),
    ("newline", "gfx950\n"),
    ("NUL", "gfx950\0"),
    ("lone surrogate", "gfx\ud800"),
    ("non-ASCII", "gfx9\u00e950"),
    ("single quote", "gfx'950"),
    ("double quote", 'gfx"950'),
    ("both quotes", "gf'x\"950"),
    ("backslash", "gfx\\950"),
    ("control", "gfx\x01950"),
    ("Str gfx950", Str("gfx950")),
    ("ReprStr gfx950", ReprStr("gfx950")),
    ("ReprStr unknown", ReprStr("zzz")),
    ("Str unknown", Str("zzz")),
    ("bytes", b"gfx950"),
    ("Strish", Strish("gfx950")),
    ("EqStr", EqStr("gfx950")),
    ("tuple", ("gfx950",)),
    ("np.str_", _np.str_("gfx950")),
    ("long 3000", "gfx" + "9" * 3000),
    ("long 100000", "g" * 100000),
    *[(f"spelling {i}", a) for i, a in enumerate(UNKNOWN_ARCH_SPELLINGS)],
]

TILE_BASE = dict(
    tile_m=64,
    tile_n=64,
    tile_k=32,
    warp_m=2,
    warp_n=2,
    warp_k=1,
    warp_tile_m=32,
    warp_tile_n=32,
    warp_tile_k=16,
)
TRAIT_STRS = {
    "pipeline": ("compv4", ["mem", "compv3", "wsp3", "wmma_v1"]),
    "scheduler": ("intrawave", ["interwave"]),
    "epilogue": ("cshuffle", ["default"]),
}
TRAIT_BOOLS = (
    "pad_m",
    "pad_n",
    "pad_k",
    "persistent",
    "chiplet_swizzle",
    "preshuffle_b",
    "direct_to_lds",
    "dtl_prefetch",
    "active_tile_skip",
    "tdm",
    "lds_swizzle",
    "cshuffle_no_alias",
    "split_barrier",
    "tdm_alternate_issuers",
    "tdm_early_refill",
)
TRAIT_INTS = {
    "chiplet_wgm": 8,
    "chiplet_num_xcds": 8,
    "chiplet_chunk_size": 64,
    "dtl_cache_a": 0,
    "dtl_cache_b": 2,
    "lds_k_pad": 0,
    "tdm_depth": 1,
    "split_k": 1,
}
TRAIT_OPT_INTS = {"waves_per_eu": 2, "ab_load_elem_bytes": 2}
TRAIT_OPT_BOOLS = ("emit_sched_hints",)


def _build_matrix():
    m = []

    def add(field, probes):
        m.extend((field, label, value) for label, value in probes)

    for k, base in TILE_BASE.items():
        add(f"tile.{k}", _numeric_probes(base))
    add("wave_size", _numeric_probes(64))
    add("block_size", _numeric_probes(256))
    add("name", NAME_PROBES)
    add("batch_shape", BATCH_SHAPE_PROBES)
    add("batch_shape[0]", _numeric_probes(2))
    add("arch", ARCH_PROBES)
    add("grid.m", _numeric_probes(100))
    add("grid.n", _numeric_probes(200))
    for k, (base, others) in TRAIT_STRS.items():
        add(f"trait.{k}", _str_probes(base, others))
    for k in TRAIT_BOOLS:
        add(f"trait.{k}", _bool_probes())
    for k, base in TRAIT_INTS.items():
        add(f"trait.{k}", _numeric_probes(base))
    for k, base in TRAIT_OPT_INTS.items():
        add(f"trait.{k}", _numeric_probes(base))
    for k in TRAIT_OPT_BOOLS:
        add(f"trait.{k}", _bool_probes())
    return m


MATRIX = _build_matrix()


# The case's field and label, as a pytest id.
def case_id(case):
    return f"{case[0]}::{case[1]}"


def make_spec(field: str, value):
    """``(spec, arch, m, n)`` with ``value`` in ``field`` and every other field at
    its valid baseline. Raises whatever Python's constructors raise."""
    from rocke.instances.common.batched_contraction import BatchedContractionSpec

    value = resolve(value)
    tile = dict(TILE_BASE)
    trait: dict = {}
    top: dict = {"batch_shape": (2, 3)}
    arch = "gfx950"
    m, n = 100, 200
    if field.startswith("tile."):
        tile[field[5:]] = value
    elif field.startswith("trait."):
        trait[field[6:]] = value
    elif field == "batch_shape[0]":
        top["batch_shape"] = (value, 3)
    elif field == "arch":
        arch = value
    elif field == "grid.m":
        m = value
    elif field == "grid.n":
        n = value
    else:
        top[field] = value
    spec = BatchedContractionSpec(
        tile=TileSpec(**tile), trait=TraitSpec(**trait), **top
    )
    return spec, arch, m, n
