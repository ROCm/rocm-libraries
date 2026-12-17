# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Data-driven Python-vs-native matrix for the gfx1250 greedy sampler.

``qwen3_sampler_matrix.MATRIX`` lists, per field (``logits_dtype``,
``block_size``, ``name`` and the build's ``arch``), values of every kind the
Python constructor and builder could be handed: None, bool, int subclasses,
integral and non-integral floats, NaN/inf, numeric and non-numeric str, str
subclasses, bytes, objects with only ``__index__`` / ``__int__`` / ``__float__`` /
``__str__`` / ``__eq__``, huge ints, empty and NUL strings, ... Each entry is run
with the other fields at their defaults through the Python engine
(construct, build, serialize, lower) and through the native engine (direct
binding; routed ``cpp`` and ``both`` when Python can construct the spec). The
outcomes must be equal: identical IR and LLVM text, or the identical exception
type and message.

The one allowed difference is a value Python builds that the C struct cannot
carry (``UNCARRIABLE``: a bool or an int past INT_MAX as ``block_size``, a NUL or
lone surrogate in ``name``); native then raises ``NotImplementedError`` and
nothing else. The test pins both directions: every ``UNCARRIABLE`` entry raises
it, and no other entry may.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import rocke_engine as native

import rocke.core.backend as backend_mod
from rocke.core.ir_serialize import serialize
from rocke.core.lower_llvm import lower_kernel_to_llvm
from rocke.core.verify import verify
from rocke.instances.gfx1250.qwen3_sampler import (
    Qwen3GreedySamplerSpec,
    build_qwen3_greedy_sampler,
    lower_qwen3_greedy_sampler,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from qwen3_sampler_matrix import MATRIX, UNCARRIABLE, case_id  # noqa: E402

_DEFAULT_ARCH = "gfx1250"


@pytest.fixture(autouse=True, params=("llvm23", "llvm24"))
def _flavor(request, monkeypatch):
    monkeypatch.setenv("ROCKE_LLVM_FLAVOR", request.param)


@pytest.fixture
def engine_calls(monkeypatch):
    calls = []
    real = backend_mod.import_engine

    def spy(module="rocke_engine"):
        calls.append(module)
        return real(module)

    monkeypatch.setattr(backend_mod, "import_engine", spy)
    return calls


def _split(case):
    field, _, value = case
    if field == "arch":
        return {}, value
    return {field: value}, _DEFAULT_ARCH


def _err(e):
    return ("err", type(e), str(e))


def _python(kwargs, arch):
    """("ok", ir, ll, diagnostics) or ("err", type, message)."""
    try:
        spec = Qwen3GreedySamplerSpec(**kwargs)
        kernel = build_qwen3_greedy_sampler(spec, arch=arch)
        return (
            "ok",
            serialize(kernel),
            lower_kernel_to_llvm(kernel, arch=arch, backend="python"),
            [str(d) for d in verify(kernel)],
        )
    except Exception as e:  # noqa: BLE001 -- the outcome is the comparison
        return _err(e)


def _direct(kwargs, arch):
    try:
        return (
            "ok",
            native.qwen3_greedy_sampler_serialize_ir(dict(kwargs), arch),
            native.qwen3_greedy_sampler_lower_llvm(dict(kwargs), arch),
            native.qwen3_greedy_sampler_verify(dict(kwargs), arch),
        )
    except Exception as e:  # noqa: BLE001
        return _err(e)


def _routed(kwargs, arch, mode):
    """The routed outcome: ("ok", ir, ll), or an error. When Python cannot even
    construct the spec there is nothing to route; that error is the outcome of
    every path."""
    try:
        spec = Qwen3GreedySamplerSpec(**kwargs)
    except Exception as e:  # noqa: BLE001
        return _err(e)
    try:
        res = lower_qwen3_greedy_sampler(spec, arch=arch, backend=mode, want_ir=True)
        return ("ok", res.ir_text, res.llvm_text)
    except Exception as e:  # noqa: BLE001
        return _err(e)


def _check_against_python(case, py, other):
    key = (case[0], case[1])
    if key in UNCARRIABLE:
        assert (
            py[0] == "ok"
        ), f"{key} is listed uncarriable but Python refuses it: {py!r}"
        assert other[0] == "err" and other[1] is NotImplementedError, (key, other)
        return
    assert other[:1] == py[:1], (key, py[:3], other[:3])
    if py[0] == "ok":
        assert other[1] == py[1], f"{key}: IR text differs"
        assert other[2] == py[2], f"{key}: LLVM text differs"
    else:
        assert other[1] is py[1], (key, py[1:], other[1:])
        assert other[2] == py[2], (key, py[2], other[2])


@pytest.mark.parametrize("case", MATRIX, ids=case_id)
def test_direct_binding_matches_python(case):
    kwargs, arch = _split(case)
    py = _python(kwargs, arch)
    _check_against_python(case, py, _direct(kwargs, arch))


@pytest.mark.parametrize("mode", ["cpp", "both"])
@pytest.mark.parametrize("case", MATRIX, ids=case_id)
def test_routed_backend_matches_python(case, mode, engine_calls):
    kwargs, arch = _split(case)
    py = _python(kwargs, arch)
    routed = _routed(kwargs, arch, mode)
    _check_against_python(case, py, routed)
    # A successful routed call went through the engine; a call Python could not
    # even construct never reaches the router.


def test_matrix_covers_every_field_and_kind():
    fields = {c[0] for c in MATRIX}
    assert fields == {"logits_dtype", "block_size", "name", "arch"}
    assert len(MATRIX) >= 150
    kinds = {type(c[2]).__name__ for c in MATRIX}
    for needed in ("NoneType", "bool", "int", "float", "str", "bytes", "Str", "Int"):
        assert needed in kinds, needed
    labels = {(c[0], c[1]) for c in MATRIX}
    assert set(UNCARRIABLE) <= labels, set(UNCARRIABLE) - labels


def test_uncarriable_entries_are_python_builds():
    """Each listed value really is accepted by Python (else it would not be a
    carve-out): the only values native may refuse."""
    for field, label, _ in MATRIX:
        if (field, label) in UNCARRIABLE:
            case = next(c for c in MATRIX if (c[0], c[1]) == (field, label))
            kwargs, arch = _split(case)
            assert _python(kwargs, arch)[0] == "ok", (field, label)
