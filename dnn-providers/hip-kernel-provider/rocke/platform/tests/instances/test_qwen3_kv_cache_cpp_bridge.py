# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Non-skipping pybind bridge and ROCKE_BACKEND=cpp|both tests for the gfx1250
Qwen3 KV-cache twin: the dequant smoke kernel
(``rocke_engine.qwen3_kv_dequant_*``) and the append + RoPE kernel
(``rocke_engine.qwen3_kv_append_rope_*``).

Importing ``rocke_engine`` at module level makes a missing engine an error, not
a skip. ``test_missing_engine_fails_under_cpp_and_both`` also pins that the cpp
route raises ``BackendError`` (never falls back to Python) when the engine
cannot be imported.

Argument domain. The binding and the routers do not narrow a value to a C type
up front: they perform, with the same CPython operations and in the same order,
what the constructor and the builder do with each value, so every value Python
accepts or refuses is accepted or refused with the same exception type and text
(``test_matrix_native_outcome_equals_python_outcome``: every probe value of
every field of both specs, through the direct binding on a dict, and through the
routed cpp and both paths on a constructed spec; success compares IR, LLVM and
verifier text, failure compares type and message). The Python operations, per
field (Qwen3KvDequantSpec / Qwen3KvAppendRopeSpec):

kv_storage_dtype  membership by ``==`` in a tuple of names (``in``); then
                  ``_dtype_ir`` (``==`` against the four names), the kernel
                  name (``format()`` for the append spec, ``str.join`` of the
                  object itself for the dequant spec: a truthy non-str is
                  Python's TypeError), and the build's branch (``== "fp8e4m3"``
                  of the dequant, ``== "bf16"`` and the quantizer's ``_canon``
                  dictionary lookup of the append). A ``str`` subclass or an
                  object equal to a name passes the constructor; an object that
                  is not a str is then Python's ``TypeError`` from ``str.join``
                  (dequant), or its ``format()`` and ``_canon`` outcome
                  (append: an unhashable object is ``TypeError``, a hashable one
                  that is not a key is the quantizer's ``ValueError``).
output_dtype /    the same, with the (fp16, bf16) tuple; the dtype is joined
input_dtype       into the kernel name as the object itself.
head_dim          ``!= 64`` (constructor), ``format()`` in the kernel name (a
                  float reads ``d64.0``, an ``int`` subclass its own
                  ``format()``), and for the append ``int()``, ``// 2`` and
                  the strides ``block_size * num_kv_heads * head_dim`` and
                  ``num_kv_heads * head_dim`` (Python arithmetic, then ``int()``).
                  ``64.0``, ``Fraction(64)``, ``Decimal(64)``, an ``int`` subclass
                  pass the constructor; ``True``, ``NaN``, ``"64"`` do not.
block_size        ``!= 16`` (constructor), ``format()``, ``int()`` and the stride
                  product (the append spec only).
num_kv_heads      no check: ``format()`` in the kernel name, ``int()`` and the
                  stride products. ``bool``, ``float`` (``4.5`` gives the
                  strides of ``4.5`` and the constant of ``4``), ``str``
                  (``"4"`` builds, and its stride is a 1024-character repeat
                  that is a ``NotImplementedError`` after Python's build),
                  ``Fraction``, objects with ``__int__`` / ``__format__`` are
                  built as Python builds them; ``None``, ``[4]`` and ``"abc"``
                  are Python's TypeError / ValueError.
use_rope          no check: the truth value (``bool()``), twice (the kernel name
                  and the branch). An object whose ``__bool__`` raises raises
                  that error.
name              ``str.join`` with the other parts (an empty / falsy prefix is
                  dropped; a truthy non-str is Python's TypeError), then ``"/"``
                  becomes ``"_"``.
arch              ``ArchTarget.from_gfx`` (an unknown name, ``""``, ``None``, a
                  number, bytes is NotImplementedError with the KeyError text; an
                  unhashable arch is Python's TypeError), then ``arch !=
                  "gfx1250"``. A str with a NUL, and any non-str, are looked up
                  by ``from_gfx`` itself.

The only builds Python completes that the twin refuses are the ones a C struct
cannot carry, each a ``NotImplementedError`` after every Python step ran
(``test_the_documented_carry_limits`` lists them from the matrix): an integer
the build derives (``block_size``, ``num_kv_heads``, ``head_dim``,
``head_dim // 2`` or either stride, after ``int()``) outside a C ``int``, and a
kernel name that holds a NUL or is not UTF-8 encodable (a lone surrogate).
Nothing else differs: even a dtype object whose equality tests disagree (equal
to "fp16" for one test and to nothing for the next) is built as Python builds
it, because the binding hands the twin the outcome of each test, not the name.
"""

from __future__ import annotations

import dataclasses
import importlib
import math
import os
import sys
from decimal import Decimal
from fractions import Fraction

import pytest
import rocke_engine as native

from rocke.core import backend as backend_mod
from rocke.core.backend import BackendError, BackendMismatch, resolve_backend
from rocke.core.ir_serialize import serialize
from rocke.core.lower_llvm import lower_kernel_to_llvm
from rocke.core.verify import verify
from rocke.instances.gfx1250.qwen3_kv_cache import (
    Qwen3KvAppendRopeSpec,
    Qwen3KvDequantSpec,
    build_qwen3_kv_append_rope,
    build_qwen3_kv_dequant_smoke,
)
from rocke.instances.gfx1250.qwen3_kv_cache_bridge import (
    lower_qwen3_kv_append_rope,
    lower_qwen3_kv_dequant_smoke,
    qwen3_kv_append_rope_spec_to_dict,
    qwen3_kv_dequant_spec_to_dict,
)

# pytest.ini uses --import-mode=importlib, which does not put the parity
# directory on sys.path (the emitter imports its sibling _emit_common).
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "parity"))
from qwen3_kv_cache_emit import _spec as _parity_spec  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from unknown_arch_values import UNKNOWN_ARCH_SPELLINGS  # noqa: E402

# One entry per builder: everything that differs between the two.
_KINDS = {
    "dequant": dict(
        spec_cls=Qwen3KvDequantSpec,
        build=build_qwen3_kv_dequant_smoke,
        lower=lower_qwen3_kv_dequant_smoke,
        to_dict=qwen3_kv_dequant_spec_to_dict,
        prefix="qwen3_kv_dequant",
        base=dict(kv_storage_dtype="fp8e4m3"),
    ),
    "append": dict(
        spec_cls=Qwen3KvAppendRopeSpec,
        build=build_qwen3_kv_append_rope,
        lower=lower_qwen3_kv_append_rope,
        to_dict=qwen3_kv_append_rope_spec_to_dict,
        prefix="qwen3_kv_append_rope",
        base=dict(),
    ),
}
_ENTRIES = ("lower_llvm", "serialize_ir", "verify")
_REQUIRED_SYMBOLS = tuple(
    f"{k['prefix']}_{e}" for k in _KINDS.values() for e in _ENTRIES
)

# Parity configs that build (0..17).
_VALID_INDICES = list(range(0, 18))
# Parity refusals: 18..20 are refused by the builder (a foreign arch), 21..28 by
# the spec constructor.
_ARCH_REFUSALS = {18, 19, 20}
_SPEC_REFUSALS = set(range(21, 29))


class _Int(int):
    pass


class _Str(str):
    pass


class _Float(float):
    pass


def _kind_of(spec):
    return "dequant" if isinstance(spec, Qwen3KvDequantSpec) else "append"


def _case(index):
    selected = _parity_spec(index)
    spec, arch = selected if isinstance(selected, tuple) else (selected, "gfx1250")
    return _kind_of(spec), spec, arch


def _python_serialized(spec, arch):
    return serialize(_KINDS[_kind_of(spec)]["build"](spec, arch=arch))


def _python_error(fn):
    with pytest.raises(BaseException) as exc:
        fn()
    return exc.value


def _same_error(a, b):
    assert type(a) is type(b), (a, b)
    assert str(a) == str(b)


def _entry(kind, name):
    return getattr(native, f"{_KINDS[kind]['prefix']}_{name}")


def _fields(kind, **kwargs):
    spec = _KINDS[kind]["spec_cls"](**{**_KINDS[kind]["base"]})
    return dataclasses.asdict(spec) | kwargs


def _spec(kind, **kwargs):
    return _KINDS[kind]["spec_cls"](**{**_KINDS[kind]["base"], **kwargs})


_BOTH_KINDS = pytest.mark.parametrize("kind", sorted(_KINDS))


def test_required_binding_symbols_present():
    """Fail loudly (never skip) if a binding symbol is absent."""
    missing = [s for s in _REQUIRED_SYMBOLS if not hasattr(native, s)]
    assert not missing, f"rocke_engine missing symbols: {missing}"


@pytest.mark.parametrize("index", _VALID_INDICES)
def test_valid_configs_binding_and_backend_routing(index):
    kind, spec, arch = _case(index)
    k = _KINDS[kind]
    fields = k["to_dict"](spec)

    py_kernel = k["build"](spec, arch=arch)
    py_ir = serialize(py_kernel)
    py_ll = lower_kernel_to_llvm(py_kernel, arch=arch, backend="python")
    py_diags = [str(d) for d in verify(py_kernel)]

    # Direct engine calls: no fallback is possible.
    assert _entry(kind, "serialize_ir")(fields, arch) == py_ir
    assert _entry(kind, "lower_llvm")(fields, arch) == py_ll
    assert _entry(kind, "verify")(fields, arch) == py_diags

    # The routed entry honours the active ROCKE_BACKEND (cpp or both here).
    active = resolve_backend(None)
    res = k["lower"](spec, arch=arch, want_ir=True)
    assert res.backend == active
    assert res.ir_text == py_ir
    assert res.llvm_text == py_ll

    for mode in ("cpp", "both"):
        r = k["lower"](spec, arch=arch, backend=mode, want_ir=True)
        assert r.backend == mode
        assert r.ir_text == py_ir
        assert r.llvm_text == py_ll
    r = k["lower"](spec, arch=arch, backend="python", want_ir=True)
    assert (r.backend, r.ir_text, r.llvm_text) == ("python", py_ir, py_ll)


def test_binding_does_not_conflate_configs():
    """The parity corpus has as many distinct kernels natively as in Python (a
    binding that dropped a field would collapse configs the Python keeps apart;
    config 16 and 17 differ from the defaults only by the kernel name)."""
    native_irs, python_irs = set(), set()
    for index in _VALID_INDICES:
        kind, spec, arch = _case(index)
        native_irs.add(
            _entry(kind, "serialize_ir")(_KINDS[kind]["to_dict"](spec), arch)
        )
        python_irs.add(_python_serialized(spec, arch))
    assert native_irs == python_irs
    # Configs 14 and 15 spell out use_rope=True, the default: they repeat 5 and 9.
    assert len(native_irs) == len(_VALID_INDICES) - 2


@pytest.mark.parametrize("index", sorted(_ARCH_REFUSALS | _SPEC_REFUSALS))
def test_parity_refusals_identical(index):
    if index in _ARCH_REFUSALS:
        kind, spec, arch = _case(index)
        k = _KINDS[kind]
        expected = _python_error(lambda: k["build"](spec, arch=arch))
        assert isinstance(expected, NotImplementedError)
        fields = k["to_dict"](spec)
        for name in _ENTRIES:
            _same_error(
                _python_error(lambda: _entry(kind, name)(fields, arch)), expected
            )
        for mode in ("cpp", "both"):
            _same_error(
                _python_error(lambda: k["lower"](spec, arch=arch, backend=mode)),
                expected,
            )
        return
    # The spec constructor of that config raises; the binding refuses the same
    # fields with the same text, from a dict.
    expected = _python_error(lambda: _parity_spec(index))
    assert isinstance(expected, ValueError)
    kind, fields = _refused_fields(index)
    for name in _ENTRIES:
        _same_error(
            _python_error(lambda: _entry(kind, name)(fields, "gfx1250")), expected
        )


def _refused_fields(index):
    """The field dict of the refusal configs 21..28 (their specs never exist)."""
    dequant = _fields("dequant")
    append = _fields("append")
    return {
        21: ("dequant", dequant | dict(kv_storage_dtype="fp16\n")),
        22: ("dequant", dequant | dict(kv_storage_dtype="fp16")),
        23: ("dequant", dequant | dict(output_dtype="f32")),
        24: ("dequant", dequant | dict(head_dim=32)),
        25: ("append", append | dict(input_dtype="fp16\n")),
        26: ("append", append | dict(input_dtype="fp32")),
        27: ("append", append | dict(head_dim=128)),
        28: ("append", append | dict(block_size=32)),
    }[index]


@_BOTH_KINDS
def test_unknown_arch_reason_is_carried_whole(kind):
    """The reason is longer than the builder's 255-char error record."""
    k = _KINDS[kind]
    spec = _spec(kind)
    expected = _python_error(lambda: k["build"](spec, arch="gfx000"))
    assert len(str(expected)) > 255
    got = _python_error(
        lambda: _entry(kind, "serialize_ir")(k["to_dict"](spec), "gfx000")
    )
    _same_error(got, expected)
    assert str(got).endswith('Add a row to arch_specs.json."')
    # ... and through the routed entry under both backends.
    for mode in ("cpp", "both"):
        _same_error(
            _python_error(lambda: k["lower"](spec, arch="gfx000", backend=mode)),
            expected,
        )


@_BOTH_KINDS
@pytest.mark.parametrize("length", [300, 5000, 100000])
def test_a_long_unknown_arch_is_carried_whole(kind, length):
    """The reason embeds the arch (repr-escaped, twice): any length arrives."""
    k = _KINDS[kind]
    spec = _spec(kind)
    arch = "g" * length
    expected = _python_error(lambda: k["build"](spec, arch=arch))
    assert type(expected) is NotImplementedError and len(str(expected)) > length
    for fn in (
        lambda: _entry(kind, "lower_llvm")(k["to_dict"](spec), arch),
        lambda: k["lower"](spec, arch=arch, backend="cpp"),
        lambda: k["lower"](spec, arch=arch, backend="both"),
    ):
        _same_error(_python_error(fn), expected)


@_BOTH_KINDS
@pytest.mark.parametrize(
    "arch",
    [
        "",
        "gfx0",
        "GFX1250",
        "gfx1250 ",
        " gfx1250",
        "gfx1250\n",
        "gfx'x",
        'gfx"x',
        "gfx\\x",
        "gfx\x01x",
        "gfx\x7fx",
        "gfx\u00e9\u2603x",
        "gfx950",
        "gfx1151",
        "gfx942",
    ],
)
def test_arch_spellings_refused_identically(kind, arch):
    k = _KINDS[kind]
    spec = _spec(kind)
    expected = _python_error(lambda: k["build"](spec, arch=arch))
    assert isinstance(expected, NotImplementedError)
    for fn in (
        lambda: _entry(kind, "serialize_ir")(k["to_dict"](spec), arch),
        lambda: k["lower"](spec, arch=arch, backend="cpp"),
    ):
        _same_error(_python_error(fn), expected)


@_BOTH_KINDS
def test_arch_with_nul_is_pythons_unknown_arch_error(kind):
    k = _KINDS[kind]
    spec = _spec(kind)
    expected = _python_error(lambda: k["build"](spec, arch="gfx1250\0junk"))
    assert type(expected) is NotImplementedError
    _same_error(
        _python_error(
            lambda: _entry(kind, "serialize_ir")(k["to_dict"](spec), "gfx1250\0junk")
        ),
        expected,
    )


# --------------------------------------------------------- the engine is used


@pytest.fixture
def engine_calls(monkeypatch):
    """Count the imports of the engine and the calls of its entries."""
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


@_BOTH_KINDS
@pytest.mark.parametrize("mode", ["cpp", "both"])
def test_twin_is_selected_under_cpp_and_both(monkeypatch, engine_calls, kind, mode):
    imports, entries = engine_calls
    k = _KINDS[kind]
    spec = _spec(kind, **(dict(output_dtype="fp16") if kind == "dequant" else {}))
    monkeypatch.setenv("ROCKE_BACKEND", mode)

    res = k["lower"](spec, want_ir=True)

    assert res.backend == mode
    assert imports, "the engine was never imported"
    names = [n for n, _, _ in entries]
    assert f"{k['prefix']}_lower_llvm" in names
    assert f"{k['prefix']}_serialize_ir" in names or mode == "cpp"
    # Only this builder's entries ran.
    assert all(n.startswith(k["prefix"] + "_") for n in names)
    assert all(s == k["to_dict"](spec) for _, s, _ in entries)
    assert all(a == "gfx1250" for _, _, a in entries)


@_BOTH_KINDS
def test_cpp_without_ir_calls_only_the_lowering(monkeypatch, engine_calls, kind):
    _, entries = engine_calls
    k = _KINDS[kind]
    res = k["lower"](_spec(kind), backend="cpp", want_ir=False)
    assert res.ir_text == ""
    assert [n for n, _, _ in entries] == [f"{k['prefix']}_lower_llvm"]


@_BOTH_KINDS
@pytest.mark.parametrize("env", ["cpp", "both", "python"])
def test_explicit_python_backend_never_reaches_the_engine(
    monkeypatch, engine_calls, kind, env
):
    imports, entries = engine_calls
    monkeypatch.setenv("ROCKE_BACKEND", env)
    res = _KINDS[kind]["lower"](_spec(kind), backend="python", want_ir=True)
    assert res.backend == "python"
    assert not imports and not entries
    assert os.environ["ROCKE_BACKEND"] == env


@_BOTH_KINDS
def test_python_env_never_reaches_the_engine(monkeypatch, engine_calls, kind):
    imports, entries = engine_calls
    monkeypatch.setenv("ROCKE_BACKEND", "python")
    res = _KINDS[kind]["lower"](_spec(kind))
    assert res.backend == "python"
    assert not imports and not entries


@_BOTH_KINDS
def test_both_raises_on_a_difference(monkeypatch, kind):
    k = _KINDS[kind]
    name = f"{k['prefix']}_lower_llvm"
    real = getattr(native, name)

    def wrong(spec, arch):
        return real(spec, arch) + "; extra\n"

    monkeypatch.setattr(native, name, wrong)
    with pytest.raises(BackendMismatch):
        k["lower"](_spec(kind), backend="both")
    # cpp returns the engine's text as it is, which is what `both` guards.
    res = k["lower"](_spec(kind), backend="cpp")
    assert res.llvm_text.endswith("; extra\n")


@_BOTH_KINDS
@pytest.mark.parametrize("mode", ["cpp", "both"])
def test_missing_engine_fails_under_cpp_and_both(monkeypatch, kind, mode):
    """No fallback: an engine that cannot be imported is an error, not a skip
    and not the Python result."""
    real_import_module = importlib.import_module

    def import_module(name, *args, **kwargs):
        if name == "rocke_engine":
            raise ImportError("simulated: no engine")
        return real_import_module(name, *args, **kwargs)

    monkeypatch.setattr(importlib, "import_module", import_module)
    monkeypatch.setenv("ROCKE_BACKEND", mode)
    k = _KINDS[kind]
    with pytest.raises(BackendError, match="rocke_engine"):
        k["lower"](_spec(kind))
    # The explicit python backend still works without it.
    assert k["lower"](_spec(kind), backend="python").backend == "python"


@_BOTH_KINDS
@pytest.mark.parametrize("mode", ["cpp", "both"])
def test_active_env_backend_is_the_result_backend(monkeypatch, kind, mode):
    monkeypatch.setenv("ROCKE_BACKEND", mode)
    res = _KINDS[kind]["lower"](_spec(kind), want_ir=True)
    assert res.backend == mode


def test_the_two_builders_have_their_own_entries(engine_calls):
    """The dequant router never reaches the append entries and the reverse."""
    _, entries = engine_calls
    lower_qwen3_kv_dequant_smoke(_spec("dequant"), backend="cpp", want_ir=True)
    assert {
        n.split("_lower_llvm")[0].split("_serialize_ir")[0] for n, _, _ in entries
    } == {"qwen3_kv_dequant"}
    entries.clear()
    lower_qwen3_kv_append_rope(_spec("append"), backend="cpp", want_ir=True)
    assert {
        n.split("_lower_llvm")[0].split("_serialize_ir")[0] for n, _, _ in entries
    } == {"qwen3_kv_append_rope"}


# ----------------------------------------------------- argument-type domain


def _both_directions(kind, spec, arch="gfx1250"):
    """Python's IR and the routed cpp/both result of one spec that builds."""
    k = _KINDS[kind]
    expected = _python_serialized(spec, arch)
    for mode in ("cpp", "both"):
        res = k["lower"](spec, arch=arch, backend=mode, want_ir=True)
        assert res.ir_text == expected
        assert res.llvm_text == lower_kernel_to_llvm(
            k["build"](spec, arch=arch), arch=arch, backend="python"
        )
    assert _entry(kind, "serialize_ir")(k["to_dict"](spec), arch) == expected


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(kv_storage_dtype=_Str("fp8e4m3")),
        dict(kv_storage_dtype=_Str("bf8e5m2"), output_dtype=_Str("fp16")),
        dict(head_dim=_Int(64)),
        dict(name=_Str("sub_named")),
        dict(name=None),
        dict(name=""),
        dict(name="\u00e9\u2603x"),
        dict(name="tab\there"),
        dict(name="x" * 400),
        dict(name="n" * 4000),
    ],
)
def test_dequant_accepted_values_give_identical_output(kwargs):
    _both_directions("dequant", _spec("dequant", **kwargs))


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(input_dtype=_Str("fp16")),
        dict(kv_storage_dtype=_Str("fp8e4m3")),
        dict(kv_storage_dtype=_Str("bf8e5m2"), use_rope=False),
        dict(head_dim=_Int(64), block_size=_Int(16), num_kv_heads=_Int(8)),
        dict(head_dim=64.0),
        dict(block_size=16.0),
        dict(head_dim=64.0, block_size=16.0, num_kv_heads=4.0),
        dict(num_kv_heads=4.5),
        dict(num_kv_heads=True),
        dict(num_kv_heads=False),
        dict(num_kv_heads=0),
        dict(num_kv_heads=-3),
        dict(num_kv_heads=2**20),
        dict(num_kv_heads=Fraction(8, 1)),
        dict(num_kv_heads=Decimal(8)),
        dict(use_rope=0),
        dict(use_rope=1),
        dict(use_rope=2),
        dict(use_rope=""),
        dict(use_rope="no"),
        dict(use_rope=[]),
        dict(use_rope=None),
        dict(name=None),
        dict(name=""),
        dict(name=0),
        dict(name=False),
        dict(name="a/b"),
        dict(name="\u00e9\u2603x"),
        dict(name="tab\there"),
        dict(name="x" * 400),
        dict(name="n" * 4000),
    ],
)
def test_append_accepted_values_give_identical_output(kwargs):
    _both_directions("append", _spec("append", **kwargs))


# ------------------------------------------------- the data-driven matrix
#
# For every (spec class, field, value) the Python outcome of the constructor,
# the build and the lowering is recorded and the native outcome must equal it:
# the same IR / LLVM / verifier text on success, the same exception type and
# message on failure, through the direct binding (a dict of the raw values) and
# through the routed cpp and both paths (a constructed spec). The one allowed
# difference is a build Python completes that the C struct cannot carry; it must
# be a NotImplementedError and is listed by test_the_documented_carry_limits.


class _Num:
    """A number only by duck typing: every operation the constructors and the
    builders apply to a count or a size."""

    def __init__(self, v):
        self.v = v

    def __ne__(self, o):
        return self.v != o

    def __eq__(self, o):
        return self.v == o

    __hash__ = None

    def __mul__(self, o):
        return self.v * o

    __rmul__ = __mul__

    def __floordiv__(self, o):
        return self.v // o

    def __int__(self):
        return int(self.v)

    def __index__(self):
        return int(self.v)

    def __float__(self):
        return float(self.v)

    def __format__(self, spec):
        return format(self.v, spec)

    def __str__(self):
        return f"<num {self.v}>"

    __repr__ = __str__


class _OnlyInt:
    def __init__(self, v):
        self.v = v

    def __int__(self):
        return self.v


class _OnlyIndex:
    def __init__(self, v):
        self.v = v

    def __index__(self):
        return self.v


class _OnlyFloat:
    def __init__(self, v):
        self.v = v

    def __float__(self):
        return self.v


class _StrObj:
    def __init__(self, v):
        self.v = v

    def __str__(self):
        return self.v


class _EqObj:
    """Equal to a name, not a str; unhashable (an __eq__ without a __hash__)."""

    def __init__(self, v):
        self.v = v

    def __eq__(self, other):
        return other == self.v

    __hash__ = None

    def __repr__(self):
        return f"_EqObj({self.v!r})"


class _HashEqObj:
    """Equal to a name and hashing as it: a dictionary finds it."""

    def __init__(self, v):
        self.v = v

    def __eq__(self, other):
        return other == self.v

    def __hash__(self):
        return hash(self.v)

    def __repr__(self):
        return f"_HashEqObj({self.v!r})"


class _AlwaysEq:
    """Equal to everything (hashable): the equality tests of one build all say yes."""

    def __eq__(self, other):
        return True

    def __ne__(self, other):
        return False

    def __hash__(self):
        return 7

    def __repr__(self):
        return "_AlwaysEq()"


class _FalsyAlwaysEq(_AlwaysEq):
    """The same, and falsy: a kernel name's join drops it."""

    def __bool__(self):
        return False

    def __repr__(self):
        return "_FalsyAlwaysEq()"


class _NeverNe(str):
    """A str whose != says False for everything (and == is the str's)."""

    def __ne__(self, other):
        return False


class _FmtInt(int):
    """An int whose str() / format() differ from its value."""

    def __str__(self):
        return "N"

    def __format__(self, spec):
        return "N"


class _BoolRaises:
    def __bool__(self):
        raise RuntimeError("no truth for this object")


class _FormatRaises:
    def __format__(self, spec):
        raise RuntimeError("no format for this object")

    def __eq__(self, other):
        return other == 64

    def __ne__(self, other):
        return other != 64

    __hash__ = None


class _Lying:
    """Compares equal to `claims`, and is `value` to every conversion and
    operation the builder applies (so the validator accepts it and the build
    uses another number)."""

    def __init__(self, claims, value):
        self.claims = claims
        self.value = value

    def __eq__(self, other):
        return other == self.claims

    def __ne__(self, other):
        return other != self.claims

    __hash__ = None

    def __int__(self):
        return self.value

    def __index__(self):
        return self.value

    def __mul__(self, other):
        return self.value * other

    __rmul__ = __mul__

    def __floordiv__(self, other):
        return self.value // other

    def __format__(self, spec):
        return format(self.value, spec)

    def __repr__(self):
        return f"_Lying({self.claims}, {self.value})"


def _eq_numbers(target):
    """Numbers equal to `target`, in every shape the validators can see."""
    return [
        _Int(target),
        _FmtInt(target),
        float(target),
        Fraction(target),
        Decimal(target),
        _Num(target),
        _Lying(target, 2**40),
        _Lying(target, 2**32),
        _Lying(target, 2**31 - 1),
        _Lying(target, 7),
        _Lying(target, -5),
    ]


def _numbers():
    return [
        None,
        True,
        False,
        0,
        1,
        -1,
        2,
        4,
        8,
        16,
        32,
        64,
        128,
        2**31 - 1,
        2**31,
        -(2**31),
        2**40,
        10**400,
        _Int(8),
        _FmtInt(8),
        4.0,
        8.0,
        4.5,
        0.5,
        -2.0,
        1e300,
        math.nan,
        math.inf,
        -math.inf,
        "4",
        "8",
        "abc",
        "",
        _Str("8"),
        b"8",
        [8],
        (8,),
        Fraction(8),
        Decimal(8),
        _Num(8),
        _OnlyInt(8),
        _OnlyIndex(8),
        _OnlyFloat(8.0),
        _StrObj("8"),
        _FormatRaises(),
        object(),
    ]


def _head_dims():
    return _numbers() + _eq_numbers(64)


def _block_sizes():
    return _numbers() + _eq_numbers(16)


def _kv_heads():
    # Large counts beyond the strides' C int range, and strings that repeat.
    return _numbers() + [2**24, 2**25, 2**28, "4444", "0", _Float(2.0), Fraction(9, 2)]


def _truth_values():
    return [
        None,
        True,
        False,
        0,
        1,
        2,
        -1,
        0.0,
        1.5,
        math.nan,
        "",
        "x",
        "False",
        [],
        [0],
        (),
        {},
        _BoolRaises(),
        object(),
    ]


def _dtype_strings():
    return [
        None,
        1,
        True,
        b"bf16",
        ["bf16"],
        "",
        "bf16",
        "fp16",
        "f16",
        "f32",
        "fp8",
        "fp8e4m3",
        "bf8e5m2",
        "int8",
        "i8",
        "e4m3",
        "BF16",
        "bf16\n",
        "bf16\0",
        "fp8e4m3\n",
        _Str("fp16"),
        _Str("bf16"),
        _Str("fp8e4m3"),
        _Str("bf8e5m2"),
        _EqObj("bf16"),
        _EqObj("fp16"),
        _EqObj("fp8e4m3"),
        _EqObj("bf8e5m2"),
        _HashEqObj("bf16"),
        _HashEqObj("fp16"),
        _HashEqObj("fp8e4m3"),
        _HashEqObj("bf8e5m2"),
        _HashEqObj("fp8"),
        _HashEqObj("int8"),
        _AlwaysEq(),
        _FalsyAlwaysEq(),
        _NeverNe("bf16"),
        _StrObj("bf16"),
    ]


def _names():
    return [
        None,
        "",
        0,
        False,
        5,
        1.5,
        b"ab",
        ("a",),
        "x",
        _Str("sub"),
        "a/b",
        "/",
        "tab\tq",
        "q\nk",
        "\u00e9\u2603",
        "a\0b",
        "\ud800",
        "n" * 5000,
        _StrObj("zz"),
        _BoolRaises(),
    ]


def _arches():
    return [
        "gfx1250",
        "gfx950",
        "gfx942",
        "gfx1151",
        "gfx000",
        "",
        "GFX1250",
        "gfx1250\0",
        "gfx1250 ",
        "gfx'x",
        _Str("gfx1250"),
        None,
        5,
        b"gfx1250",
        ["gfx1250"],
        ("gfx1250",),
        object(),
        *UNKNOWN_ARCH_SPELLINGS,
    ]


def _matrix():
    cases = []
    per_kind = {
        "dequant": (
            ("kv_storage_dtype", _dtype_strings()),
            ("output_dtype", _dtype_strings()),
            ("head_dim", _head_dims()),
            ("name", _names()),
        ),
        "append": (
            ("input_dtype", _dtype_strings()),
            ("kv_storage_dtype", _dtype_strings()),
            ("head_dim", _head_dims()),
            ("block_size", _block_sizes()),
            ("num_kv_heads", _kv_heads()),
            ("use_rope", _truth_values()),
            ("name", _names()),
        ),
    }
    for kind, fields in per_kind.items():
        for key, values in fields:
            for v in values:
                cases.append((kind, key, v))
        for v in _arches():
            cases.append((kind, "arch", v))
    return cases


_MATRIX = _matrix()


def _case_id(case):
    kind, key, v = case
    return f"{kind}.{key}={type(v).__name__}:{str(v)[:24]!r}"


def _outcome(fn):
    try:
        return ("ok", fn())
    except BaseException as e:  # noqa: BLE001 - every exception is an outcome
        return ("err", type(e), str(e))


def _kwargs_for(kind, key, value):
    kwargs = dict(_KINDS[kind]["base"])
    arch = "gfx1250"
    if key == "arch":
        arch = value
    else:
        kwargs[key] = value
    return kwargs, arch


def _carry_limit(kind, spec):
    """Why a C struct cannot carry a spec Python builds, or None."""
    if kind == "append":
        values = {
            "block_size": int(spec.block_size),
            "num_kv_heads": int(spec.num_kv_heads),
            "head_dim": int(spec.head_dim),
            "stride_0": int(spec.block_size * spec.num_kv_heads * spec.head_dim),
            "stride_1": int(spec.num_kv_heads * spec.head_dim),
        }
        if spec.use_rope:
            values["half"] = int(spec.head_dim // 2)
        for key, v in values.items():
            if not -(2**31) <= v < 2**31:
                return "int " + key
    name = spec.kernel_name()
    if "\0" in name:
        return "kernel name NUL"
    try:
        name.encode("utf-8")
    except UnicodeEncodeError:
        return "kernel name not UTF-8"
    return None


def _python_entry(kind, entry, kwargs, arch):
    k = _KINDS[kind]

    def run():
        spec = k["spec_cls"](**kwargs)
        kern = k["build"](spec, arch=arch)
        if entry == "serialize_ir":
            return serialize(kern)
        if entry == "lower_llvm":
            return lower_kernel_to_llvm(kern, arch=arch, backend="python")
        return [str(d) for d in verify(kern)]

    return _outcome(run)


def _python_builds(kind, kwargs, arch):
    k = _KINDS[kind]

    def run():
        spec = k["spec_cls"](**kwargs)
        k["build"](spec, arch=arch)
        return _carry_limit(kind, spec)

    return _outcome(run)


def _compare(python, got, limit):
    """Native outcome `got` against Python's; `limit` is the carry limit of a
    build Python completes (else None)."""
    if limit is not None:
        assert got[0] == "err" and got[1] is NotImplementedError, (python, got)
        return "carry"
    if python[0] == "ok":
        assert got == python, (python, got)
        return "same"
    assert got[0] == "err", (python, got)
    assert got[1] is python[1], (python, got)
    assert got[2] == python[2], (python, got)
    return "same"


def _check_outcomes_equal(kind, kwargs, arch):
    """Native outcome against Python's for one spec: the three direct-binding
    entries on a dict, and the routed cpp and both paths."""
    k = _KINDS[kind]
    built = _python_builds(kind, kwargs, arch)
    limit = built[1] if built[0] == "ok" else None
    outcomes = []

    # The direct binding, one entry at a time, from a dict of the raw values.
    for entry in _ENTRIES:
        python = _python_entry(kind, entry, kwargs, arch)
        got = _outcome(lambda: _entry(kind, entry)({**kwargs}, arch))
        outcomes.append(_compare(python, got, limit))

    # The routed paths, from a constructed spec: what the Python route does is
    # the build, the lowering and the serialization.
    ctor = _outcome(lambda: k["spec_cls"](**kwargs))
    if ctor[0] == "ok":
        spec = ctor[1]

        def routed(mode):
            res = k["lower"](spec, arch=arch, backend=mode, want_ir=True)
            return (res.llvm_text, res.ir_text)

        python = _outcome(lambda: routed("python"))
        got_cpp = _outcome(lambda: routed("cpp"))
        outcomes.append(_compare(python, got_cpp, limit))
        got_both = _outcome(lambda: routed("both"))
        # `both` runs Python first: a Python error is what it raises, whatever
        # the twin would have said.
        outcomes.append(
            _compare(python, got_both, limit if python[0] == "ok" else None)
        )
    else:
        # The constructor raised in Python before any route: the direct binding
        # (above) had to raise the same error.
        assert all(o == "same" for o in outcomes)
    return outcomes


@pytest.mark.parametrize("case", _MATRIX, ids=[_case_id(c) for c in _MATRIX])
def test_matrix_native_outcome_equals_python_outcome(case):
    kind, key, value = case
    kwargs, arch = _kwargs_for(kind, key, value)
    _check_outcomes_equal(kind, kwargs, arch)


def test_the_documented_carry_limits():
    """Every case where the twin refuses a build Python completes, with the
    limit: an integer outside a C int or a kernel name a C string cannot hold."""
    carried = set()
    for kind, key, value in _MATRIX:
        kwargs, arch = _kwargs_for(kind, key, value)
        built = _python_builds(kind, kwargs, arch)
        if built[0] == "ok" and built[1] is not None:
            carried.add((kind, key, built[1]))
    assert carried == {
        ("append", "block_size", "int block_size"),
        ("append", "head_dim", "int head_dim"),
        ("append", "block_size", "int stride_0"),
        ("append", "head_dim", "int stride_0"),
        ("append", "num_kv_heads", "int num_kv_heads"),
        ("append", "num_kv_heads", "int stride_0"),
        ("append", "name", "kernel name NUL"),
        ("append", "name", "kernel name not UTF-8"),
        ("dequant", "name", "kernel name NUL"),
        ("dequant", "name", "kernel name not UTF-8"),
    }


def test_the_matrix_is_large():
    # Each case runs 3 direct-binding entries and, when the spec constructs, the
    # routed cpp and both paths.
    fields = {(kind, key) for kind, key, _ in _MATRIX}
    assert len(fields) == 4 + 1 + 7 + 1
    assert len(_MATRIX) >= 450


@_BOTH_KINDS
def test_a_missing_required_field_is_a_type_error(kind):
    k = _KINDS[kind]
    if kind == "dequant":
        with pytest.raises(TypeError, match="kv_storage_dtype"):
            _entry(kind, "verify")({"output_dtype": "bf16"}, "gfx1250")
    with pytest.raises(TypeError):
        _entry(kind, "verify")({**k["to_dict"](_spec(kind)), "bogus": 1}, "gfx1250")


@_BOTH_KINDS
def test_an_absent_field_keeps_the_python_default(kind):
    k = _KINDS[kind]
    spec = _spec(kind)
    expected = _python_serialized(spec, "gfx1250")
    assert _entry(kind, "serialize_ir")({**k["base"]}, "gfx1250") == expected


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(num_kv_heads=None),
        dict(num_kv_heads="abc"),
        dict(num_kv_heads=[4]),
        dict(num_kv_heads=float("nan")),
        dict(num_kv_heads=float("inf")),
        dict(num_kv_heads="4" * 3000),
        dict(block_size=16.0, head_dim=64.0, num_kv_heads="4"),
        dict(use_rope=_BoolRaises()),
        dict(name=5),
        dict(name=b"ab"),
        dict(name=("a",)),
        dict(kv_storage_dtype=_EqObj("fp8e4m3")),
        dict(input_dtype=_EqObj("fp16")),
        dict(head_dim=Fraction(64), block_size=Decimal(16)),
        dict(num_kv_heads="4", head_dim=64.0),
    ],
)
def test_python_refuses_in_the_build_router_gives_its_exact_error(kwargs):
    spec = _spec("append", **kwargs)
    # What the Python route raises: the build, then the lowering.
    expected = _python_error(lambda: lower_qwen3_kv_append_rope(spec, backend="python"))
    for mode in ("cpp", "both"):
        _same_error(
            _python_error(lambda: lower_qwen3_kv_append_rope(spec, backend=mode)),
            expected,
        )


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(kv_storage_dtype=_EqObj("fp8e4m3")),
        dict(kv_storage_dtype=_HashEqObj("bf8e5m2")),
        dict(output_dtype=_EqObj("fp16")),
        dict(name=5),
        dict(name=b"ab"),
    ],
)
def test_dequant_python_refuses_in_the_build_router_gives_its_exact_error(kwargs):
    spec = _spec("dequant", **kwargs)
    expected = _python_error(
        lambda: lower_qwen3_kv_dequant_smoke(spec, backend="python")
    )
    for mode in ("cpp", "both"):
        _same_error(
            _python_error(lambda: lower_qwen3_kv_dequant_smoke(spec, backend=mode)),
            expected,
        )


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(input_dtype="f32"),
        dict(input_dtype="FP16"),
        dict(input_dtype="fp16\n"),
        dict(input_dtype="fp16 "),
        dict(input_dtype=" fp16"),
        dict(input_dtype="fp16\0"),
        dict(input_dtype="bf16\x7f"),
        dict(input_dtype=""),
        dict(input_dtype=_Str("f32")),
        dict(input_dtype=None),
        dict(kv_storage_dtype="fp16"),
        dict(kv_storage_dtype="fp8"),
        dict(kv_storage_dtype="fp8e4m3\n"),
        dict(kv_storage_dtype="bf8e5m2\0"),
        dict(kv_storage_dtype=""),
        dict(kv_storage_dtype=None),
        dict(head_dim=0),
        dict(head_dim=128),
        dict(head_dim=True),
        dict(block_size=0),
        dict(block_size=32),
        dict(block_size=True),
        dict(input_dtype="x", kv_storage_dtype="y", head_dim=1, block_size=2),
        dict(kv_storage_dtype="y", head_dim=1, block_size=2),
        dict(head_dim=1, block_size=2),
    ],
)
def test_append_post_init_refusals_have_the_same_text_natively(kwargs):
    """A value the spec validator refuses is refused with its text by the
    binding when called from the dict, in the validator's order."""
    expected = _python_error(lambda: _spec("append", **kwargs))
    assert isinstance(expected, ValueError)
    fields = _fields("append", **kwargs)
    for entry in _ENTRIES:
        _same_error(
            _python_error(lambda: _entry("append", entry)(fields, "gfx1250")), expected
        )


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(kv_storage_dtype="f32"),
        dict(kv_storage_dtype="bf16"),
        dict(kv_storage_dtype="fp16"),
        dict(kv_storage_dtype="fp8e4m3\n"),
        dict(kv_storage_dtype="bf8e5m2\0"),
        dict(kv_storage_dtype=""),
        dict(kv_storage_dtype=None),
        dict(kv_storage_dtype=_Str("f32")),
        dict(output_dtype="f32"),
        dict(output_dtype="fp8e4m3"),
        dict(output_dtype="bf16\n"),
        dict(output_dtype=""),
        dict(output_dtype=None),
        dict(head_dim=0),
        dict(head_dim=32),
        dict(head_dim=True),
        dict(head_dim=math.nan),
        dict(head_dim="64"),
        dict(kv_storage_dtype="x", output_dtype="y", head_dim=1),
        dict(output_dtype="y", head_dim=1),
    ],
)
def test_dequant_post_init_refusals_have_the_same_text_natively(kwargs):
    expected = _python_error(lambda: _spec("dequant", **kwargs))
    assert isinstance(expected, ValueError)
    fields = _fields("dequant", **kwargs)
    for entry in _ENTRIES:
        _same_error(
            _python_error(lambda: _entry("dequant", entry)(fields, "gfx1250")), expected
        )


def test_documented_unsupported_values_name_their_limit():
    """The NotImplementedError of a carry limit names what it could not carry."""
    cases = [
        ("append", dict(num_kv_heads=2**40), "num_kv_heads"),
        ("append", dict(num_kv_heads=2**28), "stride"),
        ("append", dict(name="a\0b"), "NUL"),
        ("append", dict(name="\ud800"), "UTF-8"),
        ("dequant", dict(name="a\0b"), "NUL"),
        ("dequant", dict(name="\ud800"), "UTF-8"),
    ]
    for kind, kwargs, word in cases:
        got = _python_error(
            lambda: _entry(kind, "verify")(_fields(kind, **kwargs), "gfx1250")
        )
        assert type(got) is NotImplementedError, (kind, kwargs, got)
        assert word in str(got)
