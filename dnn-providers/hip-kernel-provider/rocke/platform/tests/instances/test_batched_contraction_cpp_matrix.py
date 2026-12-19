# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Data-driven Python-vs-native matrix for the batched contraction bridge.

For every ``(field, label, value)`` of ``batched_contraction_matrix.MATRIX`` (the
value in one field, every other field at its valid baseline) the Python builder
is run on seven operations -- ``is_valid_spec``, ``kernel_name``, the launch
grid, the lowered ``.ll``, the lowered ``.ll`` with its serialized IR (what the
routed ``want_ir`` returns), the serialized IR alone and the verifier's
diagnostics -- and the outcome is compared with the native one through the
routed ``cpp`` backend, the routed ``both`` backend and the direct engine
binding:

* success: the same text / tuple / list;
* failure: the same exception TYPE and the same MESSAGE;
* a value Python accepts that the C struct cannot carry without changing what
  Python emits is a ``NotImplementedError`` natively, and ONLY such a value may
  be one. "Cannot carry" is decided here, independently of the bridge, by an
  oracle (:func:`_carriable`): the value is carriable when some plain stand-in
  (its ``int()``, ``bool()`` or text, inside the range the twin is held to
  parity on, or the field's dataclass default, for a field the builder never
  reads) makes Python give the same outcome for that very operation. A
  ``NotImplementedError`` for a carriable value, and any other difference, fails.
  The classes of uncarriable value, with the reason each carries in its
  message, are:

  - ``range``    an integer outside the range the twin's 32-bit arithmetic is
                 held to parity on, that Python's output depends on;
  - ``type``     an object that has no integer / text form there (``None``, a
                 ``str`` for an int field, bytes, an object with only
                 ``__index__``) and that the builder reads;
  - ``format``   a value that is carriable as a number but whose Python
                 formatting is part of what Python emits (a float dimension in
                 the kernel name: ``"t64.0x64"``);
  - ``cstring``  text with a NUL or no UTF-8 form;
  - ``iterator`` a single-use iterator as the batch shape;
  - ``product``  a batch shape whose product is beyond 2**62;
  - ``z extent`` a launch grid whose z extent is outside a C int.

A value that makes Python's own constructors raise never reaches the router (the
spec cannot be built), so such a case only holds that Python raises.
"""

from __future__ import annotations

import sys
from collections.abc import Iterator
from decimal import Decimal
from numbers import Real
from pathlib import Path

import pytest
import rocke_engine  # noqa: F401 -- a missing engine is an error at collection, never a skip

from rocke.core.backend import BACKEND_PYTHON, import_engine
from rocke.core.ir_serialize import serialize
from rocke.core.lower_llvm import lower_kernel_to_llvm
from rocke.core.verify import verify
from rocke.instances.common import batched_contraction_bridge as bridge
from rocke.instances.common.batched_contraction import (
    BatchedContractionSpec,
    batched_contraction_grid,
    build_batched_contraction,
    is_valid_spec,
)
from rocke.instances.common.batched_contraction_bridge import (
    batched_contraction_grid_routed,
    batched_contraction_is_valid,
    batched_contraction_kernel_name,
    batched_contraction_native_args,
    lower_batched_contraction,
)
from rocke.instances.common.gemm_universal import TileSpec, TraitSpec

sys.path.insert(0, str(Path(__file__).resolve().parent))
from batched_contraction_matrix import (  # noqa: E402
    MATRIX,
    TRAIT_BOOLS,
    TRAIT_INTS,
    TRAIT_OPT_BOOLS,
    TRAIT_OPT_INTS,
    TRAIT_STRS,
    case_id,
    make_spec,
    resolve,
)

OPS = ("is_valid", "kernel_name", "grid", "ll", "llir", "ir", "verify")
ROUTED_OPS = ("is_valid", "kernel_name", "grid", "ll", "llir")
DIRECT_OPS = ("ll", "ir", "verify")


def _err(e):
    return ("err", type(e).__name__, str(e))


def _run(fn):
    try:
        return ("ok", fn())
    except Exception as e:  # noqa: BLE001 - the outcome is the exception
        return _err(e)


def _python(op, field, value):
    spec, arch, m, n = make_spec(field, value)
    if op == "is_valid":
        return is_valid_spec(spec, arch)
    if op == "kernel_name":
        return spec.kernel_name()
    if op == "grid":
        return batched_contraction_grid(spec, m, n)
    k = build_batched_contraction(spec, arch)
    if op == "ll":
        return lower_kernel_to_llvm(k, arch=arch, backend=BACKEND_PYTHON)
    if op == "llir":
        lower_kernel_to_llvm(k, arch=arch, backend=BACKEND_PYTHON)
        return serialize(k)
    if op == "ir":
        return serialize(k)
    return [str(d) for d in verify(k)]


def _python_both_pair(op, field, value):
    """``(lowered text, serialized IR)`` of the kernel: what ``both`` returns the
    first of for an ll request and the second of for an llir one, and compares
    with the engine's pair, so a stand-in must reproduce the two. ``both`` runs
    Python's lowerer AND serializer, so a kernel the serializer refuses fails
    there."""
    spec, arch, _, _ = make_spec(field, value)
    k = build_batched_contraction(spec, arch)
    return lower_kernel_to_llvm(k, arch=arch, backend=BACKEND_PYTHON), serialize(k)


def _routed(op, field, value, mode):
    spec, arch, m, n = make_spec(field, value)
    if op == "is_valid":
        return batched_contraction_is_valid(spec, arch, backend=mode)
    if op == "kernel_name":
        return batched_contraction_kernel_name(spec, backend=mode)
    if op == "grid":
        return batched_contraction_grid_routed(spec, m, n, backend=mode)
    if op == "ll":
        return lower_batched_contraction(spec, arch=arch, backend=mode).llvm_text
    return lower_batched_contraction(
        spec, arch=arch, backend=mode, want_ir=True
    ).ir_text


def _direct(op, field, value):
    spec, arch, _, _ = make_spec(field, value)
    eng = import_engine()
    entry = {"ll": "lower_llvm", "ir": "serialize_ir", "verify": "verify"}[op]
    args = batched_contraction_native_args(spec, arch, entry=entry)
    out = getattr(eng, f"batched_contraction_{entry}")(*args)
    return list(out) if op == "verify" else out


def _same(a, b):
    """Outcomes equal; a result is compared by value and by repr (a float 4.0 is
    not an int 4)."""
    return a == b and repr(a) == repr(b)


# ------------------------------------------------------------------ the oracle

_RANGES = {f"tile.{k}": bridge._DIM for k in bridge._TILE_INT_FIELDS}
_RANGES.update({"wave_size": bridge._DIM, "block_size": bridge._BLOCK})
_RANGES.update({f"trait.{k}": bridge._TRAIT_INT for k in TRAIT_INTS})
_RANGES.update({f"trait.{k}": bridge._trait_range(k) for k in TRAIT_OPT_INTS})
_RANGES.update(
    {"batch_shape[0]": bridge._C_INT, "grid.m": bridge._MN, "grid.n": bridge._MN}
)
_STR_FIELDS = {"name", "arch"} | {f"trait.{k}" for k in TRAIT_STRS}
_BOOL_FIELDS = {f"trait.{k}" for k in TRAIT_BOOLS} | {
    f"trait.{k}" for k in TRAIT_OPT_BOOLS
}


def _field_default(field):
    """The dataclass default of the field (a stand-in for a field the builder
    never reads), or a marker when it has none."""
    if field.startswith("tile."):
        return bridge._default(TileSpec, field[5:])
    if field.startswith("trait."):
        return bridge._default(TraitSpec, field[6:])
    if field in ("wave_size", "block_size", "name"):
        return bridge._default(BatchedContractionSpec, field)
    return bridge._NO_DEFAULT


def _stand_ins(field, value):
    """The plain values the Python object ``value`` could be carried as."""
    value = resolve(value)
    out = []
    default = _field_default(field)
    if default is not bridge._NO_DEFAULT:
        out.append(default)
    if field in _STR_FIELDS:
        try:
            text = value if isinstance(value, str) else format(value, "")
        except Exception:  # noqa: BLE001
            text = None
        if isinstance(text, str) and bridge.carriable(text):
            out.append(str.__str__(text))
    elif field in _BOOL_FIELDS:
        try:
            out.append(bool(value))
        except Exception:  # noqa: BLE001
            pass
    elif field == "batch_shape":
        if not isinstance(value, Iterator):
            try:
                dims = tuple(
                    int(d) for d in value if isinstance(d, (bool, int, Real, Decimal))
                )
                shape = tuple(value)
            except Exception:  # noqa: BLE001
                dims, shape = (), ()
            if len(dims) == len(shape):
                if all(bridge.INT32_MIN <= d <= bridge.INT32_MAX for d in dims):
                    out.append(dims)
    elif field in _RANGES:
        lo, hi = _RANGES[field]
        if isinstance(value, (bool, int, Real, Decimal)):
            try:
                n = int(value)
            except Exception:  # noqa: BLE001
                n = None
            if n is not None and lo <= n <= hi:
                out.append(n)
    return out


def _carriable(op_fn, op, field, value, py):
    """Whether a plain stand-in of ``value`` makes Python give ``py`` again for
    ``op``: then the C++ engine can carry the value and must not refuse it. (A
    launch grid whose z extent is outside a C int cannot be carried by the
    engine's int[3], whatever stands in.)"""
    if op == "grid" and py[0] == "ok":
        if not all(bridge.INT32_MIN <= z <= bridge.INT32_MAX for z in py[1]):
            return False
    for cand in _stand_ins(field, value):
        if _same(py, _run(lambda: op_fn(op, field, cand))):
            return True
    return False


def _reason_class(msg):
    for key, text in (
        ("iterator", "single-use iterator"),
        ("product", "beyond 2**62"),
        ("z extent", "z extent"),
        ("cstring", "not a C string"),
        ("range", "is outside ["),
        ("type", "reads only a real number"),
        ("type", "reads only a plain str"),
        ("type", "it has no integer value"),
        ("format", "differs once its fields are carried"),
        ("width", "needs 64-bit pool arithmetic"),
        ("width", "derived block_size is outside a C int"),
    ):
        if text in msg:
            return key
    return None


def _check(case, op, route, oracle_fn, oracle_py, truth, other, seen):
    field, _label, value = case
    if other[0] == "err" and other[1] == "NotImplementedError" and truth[0] == "ok":
        assert _reason_class(other[2]), ("an unclassified NotImplementedError", other)
        assert not _carriable(oracle_fn, op, field, value, oracle_py), (
            "the engine refused a value a plain stand-in carries",
            case_id(case),
            op,
            route,
            other,
        )
        seen.add(case_id(case))
        return
    assert _same(truth, other), (case_id(case), op, route, truth, other)


@pytest.mark.parametrize("case", MATRIX, ids=case_id)
def test_native_outcome_equals_python(case):
    field, _label, value = case
    try:
        make_spec(field, value)
    except Exception:  # noqa: BLE001 - Python's constructor refuses: no router
        return
    seen: set = set()
    for op in OPS:
        py = _run(lambda: _python(op, field, value))
        if op in ROUTED_OPS:
            for mode in ("cpp", "both"):
                # "both" runs Python's lowerer AND serializer (it compares the
                # two texts), so a kernel the serializer refuses fails there.
                # the oracle and the expected outcome of this route
                oracle_fn, oracle_py, truth = _python, py, py
                if mode == "both" and op in ("ll", "llir"):
                    oracle_fn = _python_both_pair
                    oracle_py = _run(lambda: _python_both_pair(op, field, value))
                    truth = oracle_py
                    if oracle_py[0] == "ok":
                        truth = ("ok", oracle_py[1][0 if op == "ll" else 1])
                r = _run(lambda: _routed(op, field, value, mode))
                _check(case, op, f"routed {mode}", oracle_fn, oracle_py, truth, r, seen)
        if op in DIRECT_OPS:
            d = _run(lambda: _direct(op, field, value))
            _check(case, op, "direct", _python, py, py, d, seen)


def test_z_extent_is_the_only_grid_refusal_of_a_valid_spec():
    """The launch grid's z extent is the flattened batch count; one past a C int
    is a NotImplementedError (the engine's int[3] cannot carry it), never a wrap."""
    big = BatchedContractionSpec(
        tile=TileSpec(
            tile_m=64,
            tile_n=64,
            tile_k=32,
            warp_m=2,
            warp_n=2,
            warp_tile_m=32,
            warp_tile_n=32,
            warp_tile_k=16,
        ),
        batch_shape=(1 << 20, 1 << 20),
    )
    assert batched_contraction_grid(big, 100, 200) == (4, 2, 1 << 40)
    for mode in ("cpp", "both"):
        with pytest.raises(NotImplementedError, match="z extent"):
            batched_contraction_grid_routed(big, 100, 200, backend=mode)


def test_matrix_covers_every_field():
    fields = {c[0] for c in MATRIX}
    assert "tile.tile_m" in fields and "trait.pipeline" in fields
    assert {"name", "batch_shape", "batch_shape[0]", "arch", "wave_size"} <= fields
    assert len(MATRIX) > 1000
