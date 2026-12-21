# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Pybind bridge and ROCKE_BACKEND=cpp|both tests for the gfx1250 greedy sampler
(``rocke.instances.gfx1250.qwen3_sampler``).

Importing ``rocke_engine`` at module level makes a missing engine an error, not a
skip (as in the other four bridge tests; the generic sweep ignores this file and
``rocke_qwen3_sampler_bridge_pytest`` runs it where the build makes the engine).
A missing engine under ``backend="cpp"`` is asserted to raise, never to fall
back.

Argument domain, decided from this kernel's Python validator
(``Qwen3GreedySamplerSpec.__post_init__`` tests ``logits_dtype in (...)`` and
``block_size & (block_size - 1)``; ``kernel_name_join`` drops a falsy name and
joins the rest with ``"_".join``; ``build_qwen3_greedy_sampler`` checks the arch
first). It is NOT the strict exact-type domain of the KDA/GDN bridges: the
validator accepts subclasses, so the binding does too. Flavor llvm23/llvm24 is
set per test (the gfx1250 lowering needs it); the bridge lane does not set it.

====================  ========================================  ==================================
field / value         Python                                    rocke_engine binding
====================  ========================================  ==================================
logits_dtype: str     member -> builds; else ValueError         same (a str subclass included)
logits_dtype: NUL,    not a member -> ValueError                same text, ValueError
 None, int
block_size: int,      builds if ``bs & (bs-1) == 0``, else      same (an int subclass included)
 int subclass         ValueError "block_size must be a power    for a value in (INT_MIN, INT_MAX]
                      of two"
block_size: float,    TypeError of ``-`` / ``&``                same text, TypeError
 str, None
block_size: bool      builds; the name is "..._bsTrue"          NotImplementedError (a C int
                                                                 cannot carry the Python name)
block_size: int       builds if a power of two (huge,           NotImplementedError; a non-power
 outside C int        INT_MIN is a reject)                      is the identical ValueError
name: str, subclass,  builds                                    same (up to 100000 chars, ASCII
 any length                                                     or multi-byte UTF-8)
name: None, "", any   dropped by kernel_name_join: builds       same (the empty name)
 other falsy
name: truthy non-str  TypeError from ``"_".join``               same text, TypeError
name: NUL / lone      builds                                    NotImplementedError (C string)
 surrogate
arch: known str       builds                                    same
arch: unknown str     NotImplementedError, 289+ chars           same text, untruncated (the
                                                                 builder's 256-byte record is
                                                                 never used)
arch: non-str, NUL,   NotImplementedError from                  same text (the binding asks
 non-printable        ArchTarget.from_gfx                       ArchTarget.from_gfx)
dict key not a field  (no dict in Python)                       TypeError
====================  ========================================  ==================================

The checks run in the order Python meets them: logits_dtype, block_size, arch,
name.

The table is a summary. ``test_qwen3_sampler_cpp_matrix.py`` checks every value
of ``qwen3_sampler_matrix.MATRIX`` (160 values over the four fields) against
Python for the direct binding and for routed ``cpp`` and ``both``; the values the
C struct cannot carry are listed there with their reasons.
"""

from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path

import pytest

import rocke_engine as native

import rocke.core.backend as backend_mod
from rocke.core.backend import BackendError, resolve_backend
from rocke.core.ir_serialize import serialize
from rocke.core.lower_llvm import lower_kernel_to_llvm
from rocke.core.verify import verify
from rocke.instances.gfx1250.qwen3_sampler import (
    Qwen3GreedySamplerSpec,
    build_qwen3_greedy_sampler,
    lower_qwen3_greedy_sampler,
    qwen3_greedy_sampler_spec_to_dict,
)

sys.path.insert(0, str(Path(__file__).resolve().parent / "parity"))
from qwen3_sampler_emit import _spec as _driver_spec  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from unknown_arch_values import UNKNOWN_ARCH_SPELLINGS  # noqa: E402

_REQUIRED_SYMBOLS = (
    "qwen3_greedy_sampler_lower_llvm",
    "qwen3_greedy_sampler_serialize_ir",
    "qwen3_greedy_sampler_verify",
)

_VALID_INDICES = [*range(0, 14), 16, 19, 20, 21, 22, 23]
_INVALID_INDICES = [14, 15, 17, 18]
_FLAVORS = ("llvm23", "llvm24")


@pytest.fixture(autouse=True, params=_FLAVORS)
def _flavor(request, monkeypatch):
    monkeypatch.setenv("ROCKE_LLVM_FLAVOR", request.param)
    return request.param


@pytest.fixture
def engine_calls(monkeypatch):
    """Counting spy on ``rocke.core.backend.import_engine``."""
    calls = []
    real = backend_mod.import_engine

    def spy(module="rocke_engine"):
        calls.append(module)
        return real(module)

    monkeypatch.setattr(backend_mod, "import_engine", spy)
    return calls


class Str(str):
    pass


class Int(int):
    pass


def _spec_and_arch(idx):
    selected = _driver_spec(idx)
    if isinstance(selected, tuple):
        return selected
    return selected, "gfx1250"


def _python(kwargs, arch):
    """The Python engine's outcome for ``Qwen3GreedySamplerSpec(**kwargs)`` built
    for ``arch``: ("ok", ir, ll, diagnostics) or ("err", type, message)."""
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
        return ("err", type(e), str(e))


def _binding(kwargs, arch):
    """The same outcome through the rocke_engine binding."""
    try:
        return (
            "ok",
            native.qwen3_greedy_sampler_serialize_ir(dict(kwargs), arch),
            native.qwen3_greedy_sampler_lower_llvm(dict(kwargs), arch),
            native.qwen3_greedy_sampler_verify(dict(kwargs), arch),
        )
    except Exception as e:  # noqa: BLE001
        return ("err", type(e), str(e))


def _kwargs_of(spec):
    return qwen3_greedy_sampler_spec_to_dict(spec)


def test_required_binding_symbols_present():
    """Fail loudly (never skip) if a sampler binding symbol is absent."""
    missing = [s for s in _REQUIRED_SYMBOLS if not hasattr(native, s)]
    assert not missing, f"rocke_engine missing symbols: {missing}"


def test_engine_is_the_instrumented_build():
    assert native.__file__, "rocke_engine has no file"


@pytest.mark.parametrize("index", _VALID_INDICES)
def test_valid_configs_binding_and_backend_routing(index, engine_calls):
    spec, arch = _spec_and_arch(index)
    kwargs = _kwargs_of(spec)

    py_kernel = build_qwen3_greedy_sampler(spec, arch=arch)
    py_ir = serialize(py_kernel)
    py_ll = lower_kernel_to_llvm(py_kernel, arch=arch, backend="python")
    py_diags = [str(d) for d in verify(py_kernel)]

    # Direct rocke_engine calls: no fallback is possible.
    assert native.qwen3_greedy_sampler_serialize_ir(kwargs, arch) == py_ir
    assert native.qwen3_greedy_sampler_lower_llvm(kwargs, arch) == py_ll
    assert native.qwen3_greedy_sampler_verify(kwargs, arch) == py_diags

    # The routing function reaches the engine under cpp and both, never python.
    for mode in ("cpp", "both"):
        engine_calls.clear()
        res = lower_qwen3_greedy_sampler(spec, arch=arch, backend=mode, want_ir=True)
        assert res.backend == mode
        assert res.ir_text == py_ir
        assert res.llvm_text == py_ll
        assert engine_calls, f"backend={mode!r} never called import_engine"
    engine_calls.clear()
    res = lower_qwen3_greedy_sampler(spec, arch=arch, backend="python", want_ir=True)
    assert res.backend == "python"
    assert res.ir_text == py_ir
    assert res.llvm_text == py_ll
    assert not engine_calls, "backend='python' called import_engine"


@pytest.mark.parametrize("mode", ["cpp", "both"])
def test_active_env_backend_selects_the_twin(monkeypatch, engine_calls, mode):
    monkeypatch.setenv("ROCKE_BACKEND", mode)
    assert resolve_backend(None) == mode
    res = lower_qwen3_greedy_sampler(Qwen3GreedySamplerSpec(), want_ir=True)
    assert res.backend == mode
    assert engine_calls, f"ROCKE_BACKEND={mode} never called import_engine"


def test_env_python_does_not_touch_the_engine(monkeypatch, engine_calls):
    monkeypatch.setenv("ROCKE_BACKEND", "python")
    res = lower_qwen3_greedy_sampler(Qwen3GreedySamplerSpec(), want_ir=True)
    assert res.backend == "python"
    assert not engine_calls


def test_explicit_backend_beats_env(monkeypatch, engine_calls):
    monkeypatch.setenv("ROCKE_BACKEND", "cpp")
    res = lower_qwen3_greedy_sampler(Qwen3GreedySamplerSpec(), backend="python")
    assert res.backend == "python"
    assert not engine_calls
    monkeypatch.setenv("ROCKE_BACKEND", "python")
    res = lower_qwen3_greedy_sampler(Qwen3GreedySamplerSpec(), backend="cpp")
    assert res.backend == "cpp"
    assert engine_calls


def test_explicit_python_backend_overrides_env_without_the_cpp_lowerer(monkeypatch):
    monkeypatch.setenv("ROCKE_BACKEND", "cpp")

    def _forbid(*_a, **_k):
        raise AssertionError("C++ engine must not run when backend='python'")

    monkeypatch.setattr(backend_mod, "_lower_via_cpp_engine", _forbid)
    monkeypatch.setattr(backend_mod, "import_engine", _forbid)
    res = lower_qwen3_greedy_sampler(Qwen3GreedySamplerSpec(), backend="python")
    assert res.backend == "python" and res.llvm_text
    assert os.environ["ROCKE_BACKEND"] == "cpp"


@pytest.mark.parametrize("mode", ["cpp", "both"])
def test_missing_engine_fails_not_falls_back(monkeypatch, mode):
    monkeypatch.setitem(sys.modules, "rocke_engine", None)
    with pytest.raises(BackendError, match="rocke_engine"):
        lower_qwen3_greedy_sampler(Qwen3GreedySamplerSpec(), backend=mode)


def test_both_raises_on_a_difference(monkeypatch):
    real = native.qwen3_greedy_sampler_lower_llvm

    class _Engine:
        qwen3_greedy_sampler_serialize_ir = staticmethod(
            native.qwen3_greedy_sampler_serialize_ir
        )

        @staticmethod
        def qwen3_greedy_sampler_lower_llvm(spec, arch):
            return real(spec, arch) + "; drift\n"

    monkeypatch.setattr(backend_mod, "import_engine", lambda module="x": _Engine)
    with pytest.raises(backend_mod.BackendMismatch):
        lower_qwen3_greedy_sampler(Qwen3GreedySamplerSpec(), backend="both")


def test_valid_configs_produce_distinct_artifacts():
    ir_hashes, ll_hashes = {}, {}
    seen = set()
    for index in _VALID_INDICES:
        spec, arch = _spec_and_arch(index)
        if spec in seen:  # the kernel is arch-neutral: idx 12 repeats idx 0's IR
            continue
        seen.add(spec)
        res = lower_qwen3_greedy_sampler(spec, arch=arch, backend="cpp", want_ir=True)
        ir_h = hashlib.sha256(res.ir_text.encode()).hexdigest()
        ll_h = hashlib.sha256(res.llvm_text.encode()).hexdigest()
        assert ir_h not in ir_hashes, f"config {index} repeats IR of {ir_hashes[ir_h]}"
        assert ll_h not in ll_hashes, f"config {index} repeats .ll of {ll_hashes[ll_h]}"
        ir_hashes[ir_h] = index
        ll_hashes[ll_h] = index


# ---------------------------------------------------------------- refusals

_DTYPE_REFUSAL = "logits_dtype must be f32/bf16/fp16"
_BS_REFUSAL = "block_size must be a power of two"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"logits_dtype": "f64"},
        {"logits_dtype": "fp16\n"},  # control character
        {"logits_dtype": "f\x1b32"},
        {"logits_dtype": "f32\0"},  # embedded NUL
        {"logits_dtype": "\ud800"},  # lone surrogate: no UTF-8 form
        {"logits_dtype": ""},
        {"logits_dtype": None},
        {"logits_dtype": 5},
        {"logits_dtype": b"f32"},
        {"block_size": 3},
        {"block_size": -8},
        {"block_size": -(2**31)},  # INT_MIN: C `bs - 1` would overflow
        {"block_size": 2**31 - 1},
        {"block_size": 2**40 + 1},  # outside the C int, not a power of two
        {"block_size": -(2**40)},
        {"block_size": Int(3)},
        {"logits_dtype": "f64", "block_size": 3},  # the dtype is judged first
        {"logits_dtype": "f64", "block_size": "x"},
        {"block_size": 64.0},  # TypeError of `&`
        {"block_size": "64"},  # TypeError of `-`
        {"block_size": None},
        {"block_size": 3.5},
        {"block_size": [1]},
    ],
    ids=repr,
)
def test_spec_refusals_are_identical(kwargs):
    py = _python(kwargs, "gfx1250")
    cpp = _binding(kwargs, "gfx1250")
    assert py[0] == "err", f"Python accepted {kwargs!r}"
    assert cpp == py


def test_spec_refusal_text_and_types_pinned():
    assert _python({"logits_dtype": "f64"}, "gfx1250") == (
        "err",
        ValueError,
        _DTYPE_REFUSAL,
    )
    assert _python({"block_size": 3}, "gfx1250") == ("err", ValueError, _BS_REFUSAL)
    assert _python({"block_size": 64.0}, "gfx1250")[1] is TypeError
    assert _python({"block_size": "64"}, "gfx1250")[1] is TypeError


@pytest.mark.parametrize("index", _INVALID_INDICES)
def test_driver_invalid_configs_rejected_identically(index):
    with pytest.raises(ValueError) as py_exc:
        _driver_spec(index)
    spec_kwargs = {
        14: {"logits_dtype": "f64"},
        15: {"block_size": 3},
        17: {"block_size": -8},
        18: {"logits_dtype": "fp16\n"},
    }[index]
    with pytest.raises(ValueError) as cpp_exc:
        native.qwen3_greedy_sampler_serialize_ir(spec_kwargs, "gfx1250")
    assert str(cpp_exc.value) == str(py_exc.value)


# --------------------------------------------------- argument-type domain

_ARCH = "gfx1250"


@pytest.mark.parametrize(
    "kwargs",
    [
        # logits_dtype: a str subclass is a member by `in`
        {"logits_dtype": Str("f16")},
        {"logits_dtype": Str("bf16"), "block_size": 64},
        # block_size: an int subclass passes both operators and formats as an int
        {"block_size": Int(64)},
        {"block_size": Int(1)},
        {"block_size": 0},
        {"block_size": 2**30},  # 4 GiB per LDS buffer: the pool is past 32 bits
        {"block_size": 4096},
        # name: str subclass, falsy values dropped by kernel_name_join
        {"name": Str("abc")},
        {"name": None},
        {"name": ""},
        {"name": 0},
        {"name": False},
        {"name": []},
        {"name": "a/b"},  # '/' becomes '_'
        {"name": "t\tab\x7fdel\x1bX"},  # control characters
        {"name": "\u00e9\u4e2d"},  # non-ASCII
        {"name": "x" * 400},
        {"name": "k" * 1001},
        {"name": "k" * 1024},
        {"name": "k" * 5000},
        {"name": "k" * 100000},
        {"name": "\u00e9\u4e2d\U0001f600" * 700},  # ~5000 bytes of 2-4 byte UTF-8
        {"name": "\u00e9\u4e2d\U0001f600" * 30000},  # ~170000 bytes
        {"name": "a/b" * 3000},  # '/' replaced across a long name
        {},
    ],
    ids=lambda kwargs: repr(kwargs)[:70],
)
def test_python_accepted_values_give_identical_output(kwargs):
    py = _python(kwargs, _ARCH)
    assert py[0] == "ok", f"Python refused {kwargs!r}: {py!r}"
    assert _binding(kwargs, _ARCH) == py


@pytest.mark.parametrize("length", [1001, 1024, 5000, 100000])
@pytest.mark.parametrize("fill", ["k", "\u00e9\u4e2d"])
@pytest.mark.parametrize("mode", ["cpp", "both"])
def test_long_names_build_through_the_routed_twin(mode, fill, length, engine_calls):
    name = (fill * length)[:length]
    spec = Qwen3GreedySamplerSpec(name=name)
    py_kernel = build_qwen3_greedy_sampler(spec, arch=_ARCH)
    res = lower_qwen3_greedy_sampler(spec, arch=_ARCH, backend=mode, want_ir=True)
    assert res.backend == mode
    assert res.ir_text == serialize(py_kernel)
    assert res.llvm_text == lower_kernel_to_llvm(
        py_kernel, arch=_ARCH, backend="python"
    )
    assert engine_calls


@pytest.mark.parametrize(
    "kwargs",
    [
        {"name": 5},  # truthy non-str: the TypeError of "_".join
        {"name": 1.5},
        {"name": b"x"},
        {"name": ("a",)},
    ],
    ids=repr,
)
def test_python_rejected_name_types_are_identical(kwargs):
    py = _python(kwargs, _ARCH)
    assert py[0] == "err" and py[1] is TypeError
    assert _binding(kwargs, _ARCH) == py


@pytest.mark.parametrize(
    "kwargs, fragment",
    [
        ({"block_size": True}, "block_size True"),  # Python builds "..._bsTrue"
        ({"block_size": False}, "block_size False"),
        ({"block_size": 2**40}, "block_size 1099511627776"),
        ({"block_size": 2**31}, "block_size 2147483648"),
        ({"name": "a\0b"}, "name holds a NUL"),
        ({"name": "\ud800"}, "name holds a NUL or a lone surrogate"),
    ],
    ids=repr,
)
def test_python_accepted_but_unrepresentable_is_refused_never_narrowed(
    kwargs, fragment
):
    assert _python(kwargs, _ARCH)[0] == "ok"
    out = _binding(kwargs, _ARCH)
    assert out[0] == "err" and out[1] is NotImplementedError
    assert fragment in out[2]


def test_binding_rejects_unexpected_fields():
    with pytest.raises(TypeError, match="unexpected field"):
        native.qwen3_greedy_sampler_serialize_ir({"logits_dtype": "f32", "x": 1}, _ARCH)


# ------------------------------------------------------------------- arch

_KNOWN_ARCHES = (
    "gfx1250",
    "gfx950",
    "gfx942",
    "gfx90a",
    "gfx908",
    "gfx1151",
    "gfx1201",
)


@pytest.mark.parametrize("arch", _KNOWN_ARCHES)
def test_known_arches_give_identical_output(arch):
    kwargs = {"logits_dtype": "bf16", "block_size": 128}
    py = _python(kwargs, arch)
    assert py[0] == "ok", py
    assert _binding(kwargs, arch) == py


@pytest.mark.parametrize(
    "arch",
    [
        "gfx000",
        "",
        "GFX1250",
        " gfx1250",
        "gfx1250 ",
        "gfx1250\0abc",  # NUL: a C string would read "gfx1250"
        "gfx1250\n",
        "gfx'250",
        'gfx"250',
        "gfx\\250",
        "gfx\u00e9",
        "x" * 300,
        5,
        None,
        b"gfx1250",
        Str("gfx000"),
        *UNKNOWN_ARCH_SPELLINGS,
    ],
    ids=lambda a: repr(a)[:40],
)
def test_unknown_arch_refusals_are_identical_and_untruncated(arch, engine_calls):
    kwargs = {}
    py = _python(kwargs, arch)
    assert py[0] == "err" and py[1] is NotImplementedError
    assert _binding(kwargs, arch) == py


def test_unknown_arch_reason_is_whole_through_every_path(engine_calls):
    expected = _python({}, "gfx000")
    assert expected[0] == "err" and len(expected[2]) > 255
    spec = Qwen3GreedySamplerSpec()
    assert _binding({}, "gfx000") == expected
    with pytest.raises(NotImplementedError) as routed:
        lower_qwen3_greedy_sampler(spec, arch="gfx000", backend="cpp")
    assert str(routed.value) == expected[2]
    with pytest.raises(NotImplementedError) as py_routed:
        lower_qwen3_greedy_sampler(spec, arch="gfx000", backend="both")
    assert str(py_routed.value) == expected[2]
    assert engine_calls  # cpp reached the engine before refusing


def test_arch_is_checked_before_the_name():
    kwargs = {"name": 5}
    py = _python(kwargs, "gfx000")
    assert py[1] is NotImplementedError
    assert _binding(kwargs, "gfx000") == py


def test_routed_default_arch_is_gfx1250(engine_calls):
    res = lower_qwen3_greedy_sampler(
        Qwen3GreedySamplerSpec(), backend="cpp", want_ir=True
    )
    spec = Qwen3GreedySamplerSpec()
    kernel = build_qwen3_greedy_sampler(spec, arch="gfx1250")
    assert res.ir_text == serialize(kernel)
