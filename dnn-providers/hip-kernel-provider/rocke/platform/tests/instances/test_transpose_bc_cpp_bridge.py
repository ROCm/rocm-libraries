# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Non-skipping pybind bridge and ROCKE_BACKEND=cpp|both tests for the no-LDS
in-register transpose twin (``rocke_engine.transpose_bc_*``).

Importing ``rocke_engine`` at module level makes a missing engine an error, not
a skip. ``test_missing_engine_fails_under_cpp_and_both`` also pins that the cpp
route raises ``BackendError`` (never falls back to Python) when the engine
cannot be imported.

Argument-type domain, per field. ``TransposeBcSpec`` is a plain frozen
dataclass: nothing validates it at construction. ``is_valid_spec`` tests
``dtype`` and ``vec`` for membership in tuples (``==``, so a ``str`` or ``int``
SUBCLASS of the right value is valid), takes ``tile_m % vec`` and
``tile_m // vec`` (``lanes_per_col`` / ``lanes_per_row``) and compares their
product with the arch caps; the builder formats every field into the kernel
name and reads ``use_buffer_io`` only for its truth value. The Python domain is
therefore wider than a C struct, and the bridge keeps what Python does
(``transpose_bc_native_args`` in ``transpose_bc_bridge.py``):

* a spec whose fields are all plain (an int that is not a bool and fits a C int,
  a str, a name that is None or a carriable str) goes to the engine as it is;
  ``use_buffer_io`` is any object, read by the binding for its truth value after
  the validity gate, as Python reads it;
* any other spec first goes through the Python builder, which raises its exact
  error for a spec it refuses (the same type and text, in Python's order);
* a spec Python builds is carried to the twin as what the builder derived: the
  integer each tile field stands for (``int()``), the kernel name Python gave it
  (a float tile reads ``64.0x64``, a falsy non-str name is dropped) and whether
  ``max_workgroup_size`` is a float; the C++ output is then identical;
* ``NotImplementedError`` ONLY for what the C++ engine truly cannot carry,
  listed below.

``test_every_field_value_native_outcome_equals_python`` runs the (field, value)
probes of ``transpose_value_matrix.py`` (None, bool, int subclass, integral and
fractional float, numeric and non-numeric str, str subclass, bytes, objects with
``__index__`` / ``__float__`` / ``__int__`` / ``__str__`` / ``__bool__``, huge
ints, "", Fraction, Decimal, inf, nan) through Python (construct, validate,
build, ``kernel_name``, lower, serialize) and through routed ``cpp``, routed
``both`` and the direct binding fed the router's arguments: a build is identical
IR and LLVM text, a refusal the identical exception type and message. The only
values that differ are a name (or kernel name) with a NUL or a lone surrogate (a
C string cannot carry it) and a numeric field Python builds with that is
outside a C int; both are a ``NotImplementedError`` from the engine side.

Per field:

tile_m, tile_n: an int (subclass) in a C int: native validator, identical. A
  float (64.0) or a Fraction: built by Python as ``64.0x64`` with a float
  ``max_workgroup_size``: identical via the derived name and float flag
  (the C++ lowerer reads a float work-group size as Python's ``int()`` does). A
  Decimal is built by Python's lowerer, while its serializer raises: the router
  raises that same error for the IR entry. bool / str / None / beyond 32 bits:
  Python refuses (or raises its own TypeError): its exact error.
vec: an int (subclass) in {2, 4, 8}; any other value (0 included, checked before
  any division) is ``vec must be in {2, 4, 8} (got N)`` with Python's own
  ``{vec}`` formatting (``got True`` / ``got None`` / ``got 8`` for '8').
dtype: a str (subclass) equal to f16 or bf16 (``fp16`` is NOT accepted by this
  validator); any other value is Python's ``unsupported dtype <repr>`` (the
  binding rebuilds the text with Python's repr from the object).
use_buffer_io: any object, by its truth value; a ``__bool__`` that raises
  raises the same error, after the validity gate.
name: a str (subclass) or None; ``""`` and any falsy non-str (0, False, [], 0.0)
  are dropped from the name as Python's join drops them; a truthy non-str is
  Python's join ``TypeError``.
arch: a str; unknown ones are Python's ``unknown gfx target <repr>`` text,
  whole (289 characters, through a caller buffer) with Python's repr.

The direct binding itself (``rocke_engine.transpose_bc_*(dict, arch)``) keeps
its own typed contract for a raw dict: an int field that is a bool, a float or
beyond 32 bits is a ``TypeError``; the Python-faithful entry is the router and
``transpose_bc_native_args``.
"""

from __future__ import annotations

import dataclasses
import importlib
import os
import sys

import pytest
import rocke_engine as native

from rocke.core import backend as backend_mod
from rocke.core.backend import BackendError, BackendMismatch, resolve_backend
from rocke.core.ir_serialize import serialize
from rocke.core.lower_llvm import lower_kernel_to_llvm
from rocke.core.verify import verify
from rocke.instances.common.transpose_bc import (
    TransposeBcSpec,
    build_transpose_bc,
)
from rocke.instances.common.transpose_bc_bridge import (
    lower_transpose_bc,
    transpose_bc_native_args,
    transpose_bc_spec_to_dict,
)

# pytest.ini uses --import-mode=importlib, which does not put the parity
# directory on sys.path (the emitter imports its sibling _emit_common).
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "parity"))
from transpose_bc_emit import _spec as _parity_spec  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from transpose_value_matrix import outcome, transpose_bc_cases  # noqa: E402

_REQUIRED_SYMBOLS = (
    "transpose_bc_lower_llvm",
    "transpose_bc_serialize_ir",
    "transpose_bc_verify",
)
_ARCH = "gfx950"

# Parity configs that build (0..9) and the ones both engines refuse (10..17).
_VALID_INDICES = list(range(0, 10))
_REFUSED_INDICES = list(range(10, 18))


class _Int(int):
    pass


class _Str(str):
    pass


class _Falsy:
    def __bool__(self):
        return False


class _Boom:
    def __bool__(self):
        raise RuntimeError("boom")


def _case(index):
    selected = _parity_spec(index)
    return selected if isinstance(selected, tuple) else (selected, _ARCH)


def _python_serialized(spec, arch=_ARCH):
    return serialize(build_transpose_bc(spec, arch))


def _python_error(fn):
    with pytest.raises(BaseException) as exc:
        fn()
    return exc.value


def _same_error(a, b):
    assert type(a) is type(b), (a, b)
    assert str(a) == str(b)


def _native_ir(spec, arch=_ARCH):
    return native.transpose_bc_serialize_ir(transpose_bc_spec_to_dict(spec), arch)


def test_required_binding_symbols_present():
    """Fail loudly (never skip) if a binding symbol is absent."""
    missing = [s for s in _REQUIRED_SYMBOLS if not hasattr(native, s)]
    assert not missing, f"rocke_engine missing symbols: {missing}"


@pytest.mark.parametrize("index", _VALID_INDICES)
def test_valid_configs_binding_and_backend_routing(index):
    spec, arch = _case(index)
    fields = transpose_bc_spec_to_dict(spec)

    py_kernel = build_transpose_bc(spec, arch)
    py_ir = serialize(py_kernel)
    py_ll = lower_kernel_to_llvm(py_kernel, arch=arch, backend="python")
    py_diags = [str(d) for d in verify(py_kernel)]

    # Direct engine calls: no fallback is possible.
    assert native.transpose_bc_serialize_ir(fields, arch) == py_ir
    assert native.transpose_bc_lower_llvm(fields, arch) == py_ll
    assert native.transpose_bc_verify(fields, arch) == py_diags

    # The routed entry honours the active ROCKE_BACKEND (cpp or both here).
    active = resolve_backend(None)
    res = lower_transpose_bc(spec, arch=arch, want_ir=True)
    assert res.backend == active
    assert res.ir_text == py_ir
    assert res.llvm_text == py_ll

    for mode in ("cpp", "both"):
        r = lower_transpose_bc(spec, arch=arch, backend=mode, want_ir=True)
        assert r.backend == mode
        assert r.ir_text == py_ir
        assert r.llvm_text == py_ll
    r = lower_transpose_bc(spec, arch=arch, backend="python", want_ir=True)
    assert (r.backend, r.ir_text, r.llvm_text) == ("python", py_ir, py_ll)


def test_binding_does_not_conflate_configs():
    """The parity corpus has as many distinct kernels natively as in Python (a
    binding that dropped a field would collapse configs the Python keeps
    apart)."""
    native_irs, python_irs = set(), set()
    for index in _VALID_INDICES:
        spec, arch = _case(index)
        native_irs.add(_native_ir(spec, arch))
        python_irs.add(_python_serialized(spec, arch))
    assert native_irs == python_irs
    # Config 9 is the default (config 2) on another arch, which the IR does not
    # carry.
    assert len(native_irs) == len(_VALID_INDICES) - 1


def test_each_field_reaches_the_kernel():
    """Changing one field changes the native IR exactly when it changes
    Python's."""
    base = TransposeBcSpec()
    base_ir = _native_ir(base)
    for kwargs in (
        dict(tile_m=32, tile_n=32, vec=4),
        dict(tile_m=128, tile_n=128, vec=8),
        dict(dtype="bf16"),
        dict(use_buffer_io=True),
        dict(name="other"),
    ):
        spec = TransposeBcSpec(**kwargs)
        assert _native_ir(spec) == _python_serialized(spec)
        assert _native_ir(spec) != base_ir, kwargs


@pytest.mark.parametrize("index", _REFUSED_INDICES)
def test_parity_refusals_identical(index):
    spec, arch = _case(index)
    expected = _python_error(lambda: build_transpose_bc(spec, arch))
    assert isinstance(expected, ValueError)
    assert str(expected).startswith("invalid transpose_bc spec: ")
    fields = transpose_bc_spec_to_dict(spec)
    for entry in (
        native.transpose_bc_serialize_ir,
        native.transpose_bc_lower_llvm,
        native.transpose_bc_verify,
    ):
        _same_error(_python_error(lambda: entry(fields, arch)), expected)
    for mode in ("cpp", "both"):
        _same_error(
            _python_error(lambda: lower_transpose_bc(spec, arch=arch, backend=mode)),
            expected,
        )


def test_unknown_arch_reason_is_carried_whole():
    """The reason is longer than the builder's 255-char error record."""
    spec = TransposeBcSpec()
    expected = _python_error(lambda: build_transpose_bc(spec, "gfx000"))
    assert len(str(expected)) > 289
    got = _python_error(lambda: _native_ir(spec, "gfx000"))
    _same_error(got, expected)
    assert str(got).endswith('Add a row to arch_specs.json."')
    for mode in ("cpp", "both"):
        _same_error(
            _python_error(
                lambda: lower_transpose_bc(spec, arch="gfx000", backend=mode)
            ),
            expected,
        )


@pytest.mark.parametrize(
    "arch",
    [
        "",
        "gfx0",
        "GFX950",
        "gfx950 ",
        "gfx950\n",
        " gfx950",
        "gfx9'50",
        'gfx9"50',
        "gfx9'50\"",
        "gfx950\\",
        "gfx950\x7f\x01",
        "gfx\u00e9\u2603",
        "gfx950\u200b",
        "gfx950\0junk",
        "\0",
        "gfx950\ud800",
        "g" * 3000,
        _Str("gfx000"),
    ],
)
def test_unknown_arch_spellings_refused_identically(arch):
    """The reason quotes the arch with Python's repr, twice (the KeyError's own
    repr), so quotes, backslashes, control characters, non-ASCII, a NUL and a
    lone surrogate must all read as Python prints them."""
    spec = TransposeBcSpec()
    expected = _python_error(lambda: build_transpose_bc(spec, arch))
    assert isinstance(expected, ValueError)
    for fn in (
        lambda: _native_ir(spec, arch),
        lambda: native.transpose_bc_lower_llvm(transpose_bc_spec_to_dict(spec), arch),
        lambda: lower_transpose_bc(spec, arch=arch, backend="cpp"),
    ):
        _same_error(_python_error(fn), expected)


@pytest.mark.parametrize("arch", ["gfx942", "gfx950", "gfx1151", _Str("gfx950")])
def test_known_arches_build_identically(arch):
    spec = TransposeBcSpec()
    expected = _python_serialized(spec, arch)
    assert _native_ir(spec, arch) == expected
    for mode in ("cpp", "both"):
        r = lower_transpose_bc(spec, arch=arch, backend=mode, want_ir=True)
        assert r.ir_text == expected


def test_non_str_arch_is_a_type_error_natively_and_replayed_by_the_router():
    spec = TransposeBcSpec()
    for arch in (None, 950, b"gfx950"):
        with pytest.raises(TypeError, match="arch"):
            _native_ir(spec, arch)
        expected = _python_error(lambda: build_transpose_bc(spec, arch))
        for mode in ("cpp", "both"):
            _same_error(
                _python_error(
                    lambda: lower_transpose_bc(spec, arch=arch, backend=mode)
                ),
                expected,
            )


# --------------------------------------------------------- the engine is used


@pytest.fixture
def engine_calls(monkeypatch):
    """Count the imports of the engine and the calls of its three entries."""
    imports = []
    entries = []
    real_import = backend_mod.import_engine

    def spy_import(*args, **kwargs):
        imports.append(args)
        return real_import(*args, **kwargs)

    monkeypatch.setattr(backend_mod, "import_engine", spy_import)
    for name in _REQUIRED_SYMBOLS:
        real = getattr(native, name)

        def spy(spec, arch, _real=real, _name=name):
            entries.append((_name, dict(spec), arch))
            return _real(spec, arch)

        monkeypatch.setattr(native, name, spy)
    return imports, entries


@pytest.mark.parametrize("mode", ["cpp", "both"])
def test_twin_is_selected_under_cpp_and_both(monkeypatch, engine_calls, mode):
    imports, entries = engine_calls
    spec = TransposeBcSpec(tile_m=32, tile_n=32, vec=4)
    monkeypatch.setenv("ROCKE_BACKEND", mode)

    res = lower_transpose_bc(spec, want_ir=True)

    assert res.backend == mode
    assert imports, "the engine was never imported"
    names = [n for n, _, _ in entries]
    assert "transpose_bc_lower_llvm" in names
    assert "transpose_bc_serialize_ir" in names
    assert all(s == transpose_bc_spec_to_dict(spec) for _, s, _ in entries)
    assert all(a == _ARCH for _, _, a in entries)


def test_cpp_without_ir_calls_only_the_lowering(monkeypatch, engine_calls):
    _, entries = engine_calls
    res = lower_transpose_bc(TransposeBcSpec(), backend="cpp", want_ir=False)
    assert res.ir_text == ""
    assert [n for n, _, _ in entries] == ["transpose_bc_lower_llvm"]


@pytest.mark.parametrize("env", ["cpp", "both", "python"])
def test_explicit_python_backend_never_reaches_the_engine(
    monkeypatch, engine_calls, env
):
    imports, entries = engine_calls
    monkeypatch.setenv("ROCKE_BACKEND", env)
    res = lower_transpose_bc(TransposeBcSpec(), backend="python", want_ir=True)
    assert res.backend == "python"
    assert not imports and not entries
    assert os.environ["ROCKE_BACKEND"] == env


def test_python_env_never_reaches_the_engine(monkeypatch, engine_calls):
    imports, entries = engine_calls
    monkeypatch.setenv("ROCKE_BACKEND", "python")
    res = lower_transpose_bc(TransposeBcSpec())
    assert res.backend == "python"
    assert not imports and not entries


def test_both_raises_on_a_difference(monkeypatch):
    real = native.transpose_bc_lower_llvm

    def wrong(spec, arch):
        return real(spec, arch) + "; extra\n"

    monkeypatch.setattr(native, "transpose_bc_lower_llvm", wrong)
    with pytest.raises(BackendMismatch):
        lower_transpose_bc(TransposeBcSpec(), backend="both")
    # cpp returns the engine's text as it is, which is what `both` guards.
    res = lower_transpose_bc(TransposeBcSpec(), backend="cpp")
    assert res.llvm_text.endswith("; extra\n")


def test_both_raises_on_an_ir_difference(monkeypatch):
    real = native.transpose_bc_serialize_ir

    def wrong(spec, arch):
        return real(spec, arch) + "\n; extra\n"

    monkeypatch.setattr(native, "transpose_bc_serialize_ir", wrong)
    with pytest.raises(BackendMismatch):
        lower_transpose_bc(TransposeBcSpec(), backend="both")


@pytest.mark.parametrize("mode", ["cpp", "both"])
def test_missing_engine_fails_under_cpp_and_both(monkeypatch, mode):
    """No fallback: an engine that cannot be imported is an error, not a skip
    and not the Python result."""
    real_import_module = importlib.import_module

    def import_module(name, *args, **kwargs):
        if name == "rocke_engine":
            raise ImportError("simulated: no engine")
        return real_import_module(name, *args, **kwargs)

    monkeypatch.setattr(importlib, "import_module", import_module)
    monkeypatch.setenv("ROCKE_BACKEND", mode)
    with pytest.raises(BackendError, match="rocke_engine"):
        lower_transpose_bc(TransposeBcSpec())
    # The explicit python backend still works without it.
    assert lower_transpose_bc(TransposeBcSpec(), backend="python").backend == "python"


@pytest.mark.parametrize("mode", ["cpp", "both"])
def test_active_env_backend_is_the_result_backend(monkeypatch, mode):
    monkeypatch.setenv("ROCKE_BACKEND", mode)
    res = lower_transpose_bc(TransposeBcSpec(), want_ir=True)
    assert res.backend == mode


# ----------------------------------------------------- argument-type domain


def _both_directions(spec, arch=_ARCH):
    """Python's IR and the routed cpp/both result of one spec that builds."""
    expected = _python_serialized(spec, arch)
    for mode in ("cpp", "both"):
        res = lower_transpose_bc(spec, arch=arch, backend=mode, want_ir=True)
        assert res.ir_text == expected
        assert res.llvm_text == lower_kernel_to_llvm(
            build_transpose_bc(spec, arch), arch=arch, backend="python"
        )
    assert (
        native.transpose_bc_serialize_ir(
            *transpose_bc_native_args(spec, arch, want_ir=True)
        )
        == expected
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(tile_m=_Int(32), tile_n=_Int(32), vec=_Int(4)),
        dict(tile_m=_Int(16), tile_n=16, vec=2),
        dict(dtype=_Str("bf16")),
        dict(dtype=_Str("f16"), name=_Str("sub_named")),
        dict(tile_m=64, tile_n=64, vec=4),
        dict(tile_m=64, tile_n=64, vec=2),
        dict(tile_m=96, tile_n=96, vec=4),
        dict(use_buffer_io=True),
        dict(use_buffer_io=False),
        dict(use_buffer_io=1),
        dict(use_buffer_io=0),
        dict(use_buffer_io="x"),
        dict(use_buffer_io=""),
        dict(use_buffer_io=[]),
        dict(use_buffer_io=[1]),
        dict(use_buffer_io=None),
        dict(use_buffer_io=_Falsy()),
        dict(use_buffer_io=_Int(1)),
        dict(use_buffer_io=_Falsy(), dtype="bf16"),
        dict(use_buffer_io=1, dtype="bf16"),
        dict(name=None),
        dict(name=""),
        dict(name="a/b/c"),
        dict(name="\u00e9\u2603x"),
        dict(name="tab\there"),
        dict(name="nl\nname"),
        dict(name="x" * 400),
        dict(name="n" * 5000),
    ],
)
def test_accepted_values_give_identical_output(kwargs):
    _both_directions(TransposeBcSpec(**kwargs))


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(tile_m=64.0),
        dict(tile_n=64.0),
        dict(tile_m=32.0, tile_n=32.0, vec=4),
        dict(tile_m=64.0, use_buffer_io=1),
        dict(name=0),
        dict(name=False),
        dict(name=[]),
        dict(tile_m=64.0, name="", dtype="bf16"),
    ],
)
def test_python_builds_a_float_or_falsy_spec_and_the_twin_builds_the_same(kwargs):
    """Fields the C struct holds as ints or strings but Python takes as a float
    or a falsy non-str: identical IR and LLVM text, the kernel name
    (``64.0x64``, no prefix) included."""
    _both_directions(TransposeBcSpec(**kwargs))


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(name="a\0b"),
        dict(name="\ud800"),
        dict(tile_m=64.0, name="a\0b", use_buffer_io=True),
    ],
)
def test_python_builds_but_the_engine_cannot_carry_it_is_not_implemented(kwargs):
    spec = TransposeBcSpec(**kwargs)
    build_transpose_bc(spec)  # Python builds it ...
    for mode in ("cpp", "both"):  # ... and the engine says it cannot carry it.
        with pytest.raises(NotImplementedError):
            lower_transpose_bc(spec, backend=mode)
    with pytest.raises(NotImplementedError):
        transpose_bc_native_args(spec, _ARCH)
    with pytest.raises(NotImplementedError):
        native.transpose_bc_serialize_ir(
            *transpose_bc_native_args(spec, _ARCH, want_ir=True)
        )


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(tile_m=True),
        dict(tile_n=True),
        dict(vec=True),
        dict(vec=8.0),
        dict(vec=4.0, tile_m=32, tile_n=32),
        dict(tile_m="64"),
        dict(tile_m=None),
        dict(vec="8"),
        dict(vec=None),
        dict(tile_m=2**40),
        dict(tile_n=2**40, tile_m=2**40, vec=2),
        dict(vec=2**31),
        dict(dtype=None),
        dict(dtype=5),
        dict(dtype=b"f16"),
        dict(name=5),
        dict(name=("a",)),
        dict(name=b"x"),
    ],
)
def test_python_refuses_router_gives_its_exact_error(kwargs):
    spec = TransposeBcSpec(**kwargs)
    expected = _python_error(lambda: build_transpose_bc(spec))
    for mode in ("cpp", "both"):
        _same_error(
            _python_error(lambda: lower_transpose_bc(spec, backend=mode)),
            expected,
        )


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(dtype="f32"),
        dict(dtype="fp16"),
        dict(dtype="F16"),
        dict(dtype="f16\n"),
        dict(dtype="f16 "),
        dict(dtype=" f16"),
        dict(dtype="f16\0"),
        dict(dtype="bf16\x7f"),
        dict(dtype="f16\\"),
        dict(dtype="f'16"),
        dict(dtype='f"16'),
        dict(dtype="f'1\"6"),
        dict(dtype="\u00e9"),
        dict(dtype="\u2603\u200b"),
        dict(dtype="f16\ud800"),
        dict(dtype="\x00\x01\x1f"),
        dict(dtype=""),
        dict(dtype="x" * 3000),
        dict(dtype=_Str("fp8")),
        dict(dtype=_Str("x\n")),
        dict(vec=0),
        dict(vec=1),
        dict(vec=3),
        dict(vec=16),
        dict(vec=-4),
        dict(vec=-(2**31)),
        dict(vec=2**31 - 1),
        dict(tile_m=0, tile_n=0),
        dict(tile_m=65),
        dict(tile_n=65),
        dict(tile_m=64, tile_n=32),
        dict(tile_m=-8, tile_n=-8, vec=2),
        dict(tile_m=8, tile_n=8, vec=2),
        dict(tile_m=24, tile_n=24, vec=2),
        dict(tile_m=128, tile_n=128, vec=2),
        dict(tile_m=512, tile_n=512, vec=8),
        dict(tile_m=2**31 - 2, tile_n=2**31 - 2, vec=2),
        dict(tile_m=-(2**31), tile_n=-(2**31), vec=2),
        dict(tile_m=2**31 - 1, tile_n=2**31 - 1, vec=2),
        dict(tile_m=2**31 - 1, tile_n=2, vec=2),
        dict(dtype="f32", vec=3, tile_m=1, tile_n=7),
        dict(dtype="f32", use_buffer_io=_Boom()),
        dict(vec=3, use_buffer_io=_Boom()),
    ],
)
def test_validator_refusals_have_the_same_text_natively(kwargs):
    """Every value in the C domain that ``is_valid_spec`` refuses is refused
    natively with its text (type and whole message), in its order: dtype, vec,
    multiples, square sub-tile, caps."""
    spec = TransposeBcSpec(**kwargs)
    expected = _python_error(lambda: build_transpose_bc(spec))
    assert isinstance(expected, ValueError)
    _same_error(_python_error(lambda: _native_ir(spec)), expected)
    for mode in ("cpp", "both"):
        _same_error(
            _python_error(lambda: lower_transpose_bc(spec, backend=mode)),
            expected,
        )


def test_a_raising_truth_value_raises_the_same_error():
    """``use_buffer_io``'s ``__bool__`` is read by ``kernel_name`` after the
    gate; a spec the gate accepts raises its error, here and in Python."""
    spec = TransposeBcSpec(use_buffer_io=_Boom())
    expected = _python_error(lambda: build_transpose_bc(spec))
    assert type(expected) is RuntimeError
    _same_error(_python_error(lambda: _native_ir(spec)), expected)
    for mode in ("cpp", "both"):
        _same_error(
            _python_error(lambda: lower_transpose_bc(spec, backend=mode)), expected
        )


@pytest.mark.parametrize(
    "fields, field",
    [
        (dict(tile_m="64"), "tile_m"),
        (dict(tile_m=None), "tile_m"),
        (dict(tile_m=True), "tile_m"),
        (dict(tile_m=64.0), "tile_m"),
        (dict(tile_n="64"), "tile_n"),
        (dict(tile_n=2**31), "tile_n"),
        (dict(vec="8"), "vec"),
        (dict(vec=None), "vec"),
        (dict(vec=False), "vec"),
        (dict(vec=8.0), "vec"),
        (dict(vec=-(2**31) - 1), "vec"),
        (dict(dtype=b"f16"), "dtype"),
        (dict(dtype=16), "dtype"),
        (dict(dtype=None), "dtype"),
        (dict(name=5), "name"),
        (dict(name=b"x"), "name"),
        (dict(vec=None), "vec"),
    ],
)
def test_binding_rejects_a_wrong_type_with_a_type_error(fields, field):
    spec_fields = dataclasses.asdict(TransposeBcSpec()) | fields
    with pytest.raises(TypeError, match=field):
        native.transpose_bc_serialize_ir(spec_fields, _ARCH)


def test_binding_takes_absent_fields_from_the_python_defaults():
    expected = _python_serialized(TransposeBcSpec())
    assert native.transpose_bc_serialize_ir({}, _ARCH) == expected
    spec = TransposeBcSpec(tile_m=32, tile_n=32, vec=4)
    assert native.transpose_bc_serialize_ir(
        {"tile_m": 32, "tile_n": 32, "vec": 4}, _ARCH
    ) == _python_serialized(spec)


def test_binding_rejects_unexpected_fields():
    with pytest.raises(TypeError, match="unexpected field"):
        native.transpose_bc_serialize_ir({"tile_m": 64, "extra": 1}, _ARCH)


def test_dict_with_non_dict_spec_is_a_type_error():
    with pytest.raises(TypeError):
        native.transpose_bc_serialize_ir([("tile_m", 64)], _ARCH)


@pytest.mark.parametrize("length", [200, 255, 256, 1015, 5000])
@pytest.mark.parametrize("buffer_io", [False, True])
def test_long_names_are_not_limited(length, buffer_io):
    """Python builds any name; so does the twin (no fixed-size name buffer)."""
    _both_directions(TransposeBcSpec(name="n" * length, use_buffer_io=buffer_io))


def test_verify_entry_matches_python_diagnostics():
    for index in _VALID_INDICES:
        spec, arch = _case(index)
        expected = [str(d) for d in verify(build_transpose_bc(spec, arch))]
        got = native.transpose_bc_verify(transpose_bc_spec_to_dict(spec), arch)
        assert got == expected


def _python_text(spec, arch):
    """Python's lowering and serialization, in the order the router runs them."""
    kernel = build_transpose_bc(spec, arch)
    ll = lower_kernel_to_llvm(kernel, arch=arch, backend="python")
    return serialize(kernel) + "\n" + ll


def _not_carried(spec, arch):
    """Why the engine cannot carry a spec Python builds, from Python's own
    arithmetic (never from the native outcome); None when it can."""
    name = build_transpose_bc(spec, arch).name
    try:
        name.encode("utf-8")
    except UnicodeEncodeError:
        return "string"
    if "\0" in name:
        return "string"
    for value in (spec.tile_m, spec.tile_n, spec.vec):
        if not -(2**31) <= int(value) <= 2**31 - 1:
            return "int"
    return None


_MATRIX = list(transpose_bc_cases())


def test_the_value_matrix_covers_every_field():
    labels = {label.split("[")[0] for label, _, _ in _MATRIX}
    assert labels >= {
        "tile_m",
        "tile_n",
        "vec",
        "dtype",
        "use_buffer_io",
        "name",
        "arch",
    }
    assert len(_MATRIX) >= 150


@pytest.mark.parametrize(
    "label, kwargs, arch", _MATRIX, ids=[label for label, _, _ in _MATRIX]
)
def test_every_field_value_native_outcome_equals_python(label, kwargs, arch):
    """Python's outcome (a build: its IR and LLVM text; a refusal: its exception
    type and message) is the outcome of routed ``cpp``, routed ``both`` and the
    direct binding fed the router's arguments."""

    def python():
        return _python_text(TransposeBcSpec(**kwargs), arch)

    def routed(mode):
        def run():
            spec = TransposeBcSpec(**kwargs)
            res = lower_transpose_bc(spec, arch=arch, backend=mode, want_ir=True)
            return res.ir_text + "\n" + res.llvm_text

        return run

    def direct():
        spec = TransposeBcSpec(**kwargs)
        ll = native.transpose_bc_lower_llvm(*transpose_bc_native_args(spec, arch))
        ir = native.transpose_bc_serialize_ir(
            *transpose_bc_native_args(spec, arch, want_ir=True)
        )
        return ir + "\n" + ll

    expected = outcome(python)
    reason = (
        _not_carried(TransposeBcSpec(**kwargs), arch) if expected[0] == "ok" else None
    )
    for name, run in (
        ("cpp", routed("cpp")),
        ("both", routed("both")),
        ("direct", direct),
    ):
        got = outcome(run)
        if reason is not None:
            assert got[:2] == ("err", "NotImplementedError"), (name, reason, got[:3])
        else:
            assert got == expected, (name, label)


def test_the_values_the_engine_cannot_carry_are_few_and_named():
    """The matrix holds a bounded, listed set of NotImplementedError cases."""
    reasons = {}
    for label, kwargs, arch in _MATRIX:
        spec = TransposeBcSpec(**kwargs)
        if outcome(lambda: _python_text(spec, arch))[0] != "ok":
            continue
        reason = _not_carried(spec, arch)
        if reason:
            reasons.setdefault(reason, []).append(label)
    assert set(reasons) == {"string"}, reasons
