# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Non-skipping pybind bridge and ROCKE_BACKEND=cpp|both tests for the gfx1250
QK-norm + RoPE twin (``rocke_engine.qwen3_qk_norm_rope_*``).

Importing ``rocke_engine`` at module level makes a missing engine an error, not
a skip. ``test_missing_engine_fails_under_cpp_and_both`` also pins that the cpp
route raises ``BackendError`` (never falls back to Python) when the engine
cannot be imported.

Argument domain. The binding and the router do not narrow a value to a C type
up front: they perform, with the same CPython operations and in the same order,
what the constructor and the builder do with each value, so every value Python
accepts or refuses is accepted or refused with the same exception type and text
(``test_matrix_native_outcome_equals_python_outcome``: every probe value of
every field, through the direct binding on a dict, and through the routed cpp
and both paths on a constructed spec; success compares IR, LLVM and verifier
text, failure compares type and message). The Python operations, per field:

num_heads   ``<= 0`` (constructor), ``format()`` in the kernel name, ``int()``
            (``const_i32``). ``bool``, integral ``float``, ``str`` subclass of
            a number, ``int`` subclasses with their own ``str()``, objects with
            ``__int__`` / ``__format__``: built as Python builds them (the name
            reads ``hTrue`` / ``h4.0`` / ``hN``); ``None``, ``"4"``, ``[8]``:
            Python's TypeError from ``<=``.
head_dim    ``<= 0`` and ``% 2`` (constructor), ``// 2``, ``format()``, ``int()``,
            ``1.0 / head_dim``, ``range()`` (``__index__``). ``8.0`` passes the
            constructor and fails in ``range()``: Python's TypeError;
            ``True`` is odd: the constructor's ValueError; ``NaN`` the same.
block_size  ``int()`` only (``const_i32``) and stored unchanged as a kernel
            attribute: ``True``, ``64.0``, ``"64"``, ``2**31`` build in Python;
            ``None`` and ``[8]`` are Python's TypeError from ``int()``.
eps         ``float()`` (``const_f32``): ``"1e-6"``, ``"inf"``, ``True``, an
            ``int``, ``NaN`` build; ``None`` and ``"abc"`` are Python's TypeError
            / ValueError from ``float()``; ``int`` beyond a double is its
            OverflowError at the build; a float that rounds to infinity in
            binary32 (``1e300``) builds, serializes and verifies, and raises
            OverflowError from the lowering.
dtype       membership by ``==`` in (fp16, f16, bf16): ``None``, ``1``, bytes,
            lists are the constructor's ValueError; a ``str`` subclass or an
            object equal to a name passes, the latter then fails in
            ``str.join`` (Python's TypeError).
rope_layout the same, with (half, interleaved).
name        ``str.join`` with the other parts (an empty / falsy prefix is
            dropped; a truthy non-str is Python's TypeError; ``0`` and
            ``False`` are dropped), then ``"/"`` becomes ``"_"``.
arch        ``ArchTarget.from_gfx`` (an unknown name, ``""``, ``None``, a
            number, bytes is NotImplementedError with the KeyError text; an
            unhashable arch is Python's TypeError). A str with a NUL, and any
            non-str, are looked up by ``from_gfx`` itself.

The only builds Python completes that the twin refuses are the ones a C struct
cannot carry, each a ``NotImplementedError`` after every Python step ran
(``test_the_documented_carry_limits`` lists them from the matrix): ``num_heads``
or ``block_size`` outside a C ``int`` after ``int()``, and a kernel name that
holds a NUL or is not UTF-8 encodable (a lone surrogate). Nothing else differs.
"""

from __future__ import annotations

import dataclasses
import importlib
import math
import os
import sys

import pytest
import rocke_engine as native

from rocke.core import backend as backend_mod
from rocke.core.backend import BackendError, BackendMismatch, resolve_backend
from rocke.core.ir_serialize import serialize
from rocke.core.lower_llvm import lower_kernel_to_llvm
from rocke.core.verify import verify
from rocke.instances.gfx1250.qwen3_qk_norm_rope import (
    Qwen3QkNormRopeSpec,
    build_qwen3_qk_norm_rope,
)
from rocke.instances.gfx1250.qwen3_qk_norm_rope_bridge import (
    lower_qwen3_qk_norm_rope,
    qwen3_qk_norm_rope_spec_to_dict,
)

# pytest.ini uses --import-mode=importlib, which does not put the parity
# directory on sys.path (the emitter imports its sibling _emit_common).
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "parity"))
from qwen3_qk_norm_rope_emit import _spec as _parity_spec  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from unknown_arch_values import UNKNOWN_ARCH_SPELLINGS  # noqa: E402

_REQUIRED_SYMBOLS = (
    "qwen3_qk_norm_rope_lower_llvm",
    "qwen3_qk_norm_rope_serialize_ir",
    "qwen3_qk_norm_rope_verify",
)

# Parity configs that build (0..23).
_VALID_INDICES = list(range(0, 24))
# config -> (spec kwargs, arch) of the refusals the driver pins; 24..34 are
# refused by __post_init__ (no spec exists), 35 and 36 by the builder.
_REFUSED = {
    24: (dict(dtype="f32"), "gfx1250"),
    25: (dict(dtype="fp16\n"), "gfx1250"),
    26: (dict(head_dim=0), "gfx1250"),
    27: (dict(head_dim=-64), "gfx1250"),
    28: (dict(head_dim=63), "gfx1250"),
    29: (dict(num_heads=0), "gfx1250"),
    30: (dict(num_heads=-4), "gfx1250"),
    31: (dict(rope_layout="neox"), "gfx1250"),
    32: (dict(rope_layout="half\n"), "gfx1250"),
    33: (dict(dtype=""), "gfx1250"),
    34: (dict(dtype="BF16"), "gfx1250"),
    35: ({}, "gfx000"),
    36: (dict(num_heads=4, dtype="fp16"), ""),
}


class _Int(int):
    pass


class _Str(str):
    pass


class _Float(float):
    pass


def _spec(**kwargs):
    kwargs.setdefault("num_heads", 4)
    kwargs.setdefault("head_dim", 8)
    return Qwen3QkNormRopeSpec(**kwargs)


def _case(index):
    selected = _parity_spec(index)
    return selected if isinstance(selected, tuple) else (selected, "gfx1250")


def _python_serialized(spec, arch):
    return serialize(build_qwen3_qk_norm_rope(spec, arch=arch))


def _python_error(fn):
    with pytest.raises(BaseException) as exc:
        fn()
    return exc.value


def _same_error(a, b):
    assert type(a) is type(b), (a, b)
    assert str(a) == str(b)


def _fields(**kwargs):
    base = dict(num_heads=4, head_dim=8)
    return dataclasses.asdict(Qwen3QkNormRopeSpec(**base)) | dict(num_heads=4) | kwargs


def test_required_binding_symbols_present():
    """Fail loudly (never skip) if a binding symbol is absent."""
    missing = [s for s in _REQUIRED_SYMBOLS if not hasattr(native, s)]
    assert not missing, f"rocke_engine missing symbols: {missing}"


@pytest.mark.parametrize("index", _VALID_INDICES)
def test_valid_configs_binding_and_backend_routing(index):
    spec, arch = _case(index)
    fields = qwen3_qk_norm_rope_spec_to_dict(spec)

    py_kernel = build_qwen3_qk_norm_rope(spec, arch=arch)
    py_ir = serialize(py_kernel)
    py_ll = lower_kernel_to_llvm(py_kernel, arch=arch, backend="python")
    py_diags = [str(d) for d in verify(py_kernel)]

    # Direct engine calls: no fallback is possible.
    assert native.qwen3_qk_norm_rope_serialize_ir(fields, arch) == py_ir
    assert native.qwen3_qk_norm_rope_lower_llvm(fields, arch) == py_ll
    assert native.qwen3_qk_norm_rope_verify(fields, arch) == py_diags

    # The routed entry honours the active ROCKE_BACKEND (cpp or both here).
    active = resolve_backend(None)
    res = lower_qwen3_qk_norm_rope(spec, arch=arch, want_ir=True)
    assert res.backend == active
    assert res.ir_text == py_ir
    assert res.llvm_text == py_ll

    for mode in ("cpp", "both"):
        r = lower_qwen3_qk_norm_rope(spec, arch=arch, backend=mode, want_ir=True)
        assert r.backend == mode
        assert r.ir_text == py_ir
        assert r.llvm_text == py_ll
    r = lower_qwen3_qk_norm_rope(spec, arch=arch, backend="python", want_ir=True)
    assert (r.backend, r.ir_text, r.llvm_text) == ("python", py_ir, py_ll)


def test_binding_does_not_conflate_configs():
    """The parity corpus has as many distinct kernels natively as in Python (a
    binding that dropped a field would collapse configs the Python keeps apart;
    some configs repeat the default or only change the arch, which the IR does
    not carry)."""
    native_irs, python_irs = set(), set()
    for index in _VALID_INDICES:
        spec, arch = _case(index)
        native_irs.add(
            native.qwen3_qk_norm_rope_serialize_ir(
                qwen3_qk_norm_rope_spec_to_dict(spec), arch
            )
        )
        python_irs.add(_python_serialized(spec, arch))
    assert native_irs == python_irs
    assert len(native_irs) >= 20


@pytest.mark.parametrize("index", sorted(_REFUSED))
def test_refusals_identical(index):
    kwargs, arch = _REFUSED[index]
    kwargs = {"num_heads": 32, **kwargs}

    # The table matches the parity driver: the spec constructor (or the build)
    # of that config raises what the table's fields raise.
    def python():
        spec = Qwen3QkNormRopeSpec(**kwargs)
        build_qwen3_qk_norm_rope(spec, arch=arch)

    expected = _python_error(python)
    assert isinstance(expected, (ValueError, NotImplementedError))
    if index in (35, 36):
        spec, parity_arch = _case(index)
        assert parity_arch == arch
        _same_error(
            _python_error(lambda: build_qwen3_qk_norm_rope(spec, arch=arch)), expected
        )
    else:
        _same_error(_python_error(lambda: _parity_spec(index)), expected)

    # Native, from the field dict.
    fields = dataclasses.asdict(Qwen3QkNormRopeSpec(num_heads=32)) | kwargs
    _same_error(
        _python_error(lambda: native.qwen3_qk_norm_rope_serialize_ir(fields, arch)),
        expected,
    )
    _same_error(
        _python_error(lambda: native.qwen3_qk_norm_rope_lower_llvm(fields, arch)),
        expected,
    )
    _same_error(
        _python_error(lambda: native.qwen3_qk_norm_rope_verify(fields, arch)),
        expected,
    )

    # Routed, for the refusals a built spec can reach (35 and 36).
    if index in (35, 36):
        spec, _ = _case(index)
        for mode in ("cpp", "both"):
            _same_error(
                _python_error(
                    lambda: lower_qwen3_qk_norm_rope(spec, arch=arch, backend=mode)
                ),
                expected,
            )


def test_unknown_arch_reason_is_carried_whole():
    """The reason is longer than the builder's 255-char error record."""
    expected = _python_error(lambda: build_qwen3_qk_norm_rope(_spec(), arch="gfx000"))
    assert len(str(expected)) > 255
    got = _python_error(
        lambda: native.qwen3_qk_norm_rope_serialize_ir(
            qwen3_qk_norm_rope_spec_to_dict(_spec()), "gfx000"
        )
    )
    _same_error(got, expected)
    assert str(got).endswith('Add a row to arch_specs.json."')
    # ... and through the routed entry under both backends.
    for mode in ("cpp", "both"):
        _same_error(
            _python_error(
                lambda: lower_qwen3_qk_norm_rope(_spec(), arch="gfx000", backend=mode)
            ),
            expected,
        )


@pytest.mark.parametrize("arch", ["", "gfx0", "GFX1250", "gfx1250 "])
def test_unknown_arch_spellings_refused_identically(arch):
    spec = _spec()
    expected = _python_error(lambda: build_qwen3_qk_norm_rope(spec, arch=arch))
    assert isinstance(expected, NotImplementedError)
    for fn in (
        lambda: native.qwen3_qk_norm_rope_serialize_ir(
            qwen3_qk_norm_rope_spec_to_dict(spec), arch
        ),
        lambda: lower_qwen3_qk_norm_rope(spec, arch=arch, backend="cpp"),
    ):
        _same_error(_python_error(fn), expected)


def test_arch_with_nul_is_pythons_unknown_arch_error():
    expected = _python_error(
        lambda: build_qwen3_qk_norm_rope(_spec(), arch="gfx1250\0junk")
    )
    assert type(expected) is NotImplementedError
    _same_error(
        _python_error(
            lambda: native.qwen3_qk_norm_rope_serialize_ir(
                qwen3_qk_norm_rope_spec_to_dict(_spec()), "gfx1250\0junk"
            )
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
    spec = _spec(num_heads=32, head_dim=128, dtype="fp16")
    monkeypatch.setenv("ROCKE_BACKEND", mode)

    res = lower_qwen3_qk_norm_rope(spec, want_ir=True)

    assert res.backend == mode
    assert imports, "the engine was never imported"
    names = [n for n, _, _ in entries]
    assert "qwen3_qk_norm_rope_lower_llvm" in names
    assert "qwen3_qk_norm_rope_serialize_ir" in names  # want_ir=True: both modes
    assert all(s == qwen3_qk_norm_rope_spec_to_dict(spec) for _, s, _ in entries)
    assert all(a == "gfx1250" for _, _, a in entries)


def test_cpp_without_ir_calls_only_the_lowering(monkeypatch, engine_calls):
    _, entries = engine_calls
    res = lower_qwen3_qk_norm_rope(_spec(), backend="cpp", want_ir=False)
    assert res.ir_text == ""
    assert [n for n, _, _ in entries] == ["qwen3_qk_norm_rope_lower_llvm"]


@pytest.mark.parametrize("env", ["cpp", "both", "python"])
def test_explicit_python_backend_never_reaches_the_engine(
    monkeypatch, engine_calls, env
):
    imports, entries = engine_calls
    monkeypatch.setenv("ROCKE_BACKEND", env)
    res = lower_qwen3_qk_norm_rope(_spec(), backend="python", want_ir=True)
    assert res.backend == "python"
    assert not imports and not entries
    assert os.environ["ROCKE_BACKEND"] == env


def test_python_env_never_reaches_the_engine(monkeypatch, engine_calls):
    imports, entries = engine_calls
    monkeypatch.setenv("ROCKE_BACKEND", "python")
    res = lower_qwen3_qk_norm_rope(_spec())
    assert res.backend == "python"
    assert not imports and not entries


def test_both_raises_on_a_difference(monkeypatch):
    real = native.qwen3_qk_norm_rope_lower_llvm

    def wrong(spec, arch):
        return real(spec, arch) + "; extra\n"

    monkeypatch.setattr(native, "qwen3_qk_norm_rope_lower_llvm", wrong)
    with pytest.raises(BackendMismatch):
        lower_qwen3_qk_norm_rope(_spec(), backend="both")
    # cpp returns the engine's text as it is, which is what `both` guards.
    res = lower_qwen3_qk_norm_rope(_spec(), backend="cpp")
    assert res.llvm_text.endswith("; extra\n")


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
        lower_qwen3_qk_norm_rope(_spec())
    # The explicit python backend still works without it.
    assert lower_qwen3_qk_norm_rope(_spec(), backend="python").backend == "python"


@pytest.mark.parametrize("mode", ["cpp", "both"])
def test_active_env_backend_is_the_result_backend(monkeypatch, mode):
    monkeypatch.setenv("ROCKE_BACKEND", mode)
    res = lower_qwen3_qk_norm_rope(_spec(), want_ir=True)
    assert res.backend == mode


# ----------------------------------------------------- argument-type domain


def _both_directions(spec, arch="gfx1250"):
    """Python's IR and the routed cpp/both result of one spec that builds."""
    expected = _python_serialized(spec, arch)
    for mode in ("cpp", "both"):
        res = lower_qwen3_qk_norm_rope(spec, arch=arch, backend=mode, want_ir=True)
        assert res.ir_text == expected
        assert res.llvm_text == lower_kernel_to_llvm(
            build_qwen3_qk_norm_rope(spec, arch=arch), arch=arch, backend="python"
        )
    assert (
        native.qwen3_qk_norm_rope_serialize_ir(
            qwen3_qk_norm_rope_spec_to_dict(spec), arch
        )
        == expected
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(num_heads=_Int(4), head_dim=_Int(8), block_size=_Int(128)),
        dict(dtype=_Str("fp16")),
        dict(dtype=_Str("f16"), rope_layout=_Str("interleaved")),
        dict(dtype=_Str("bf16"), name=_Str("sub_named")),
        dict(name=None),
        dict(name=""),
        dict(name="\u00e9\u2603x"),
        dict(name="tab\there"),
        dict(name="x" * 400),
        dict(name="n" * 1500),
        dict(name="n" * 4000),
        dict(block_size=0),
        dict(block_size=-3),
        dict(block_size=2**31 - 1),
        dict(block_size=-(2**31)),
        dict(num_heads=2**20),
        dict(num_heads=2**31 - 1),
        dict(head_dim=2),
        dict(eps=_Float(1e-5)),
        dict(eps=0.0),
        dict(eps=-1.0),
        dict(eps=1),
        dict(eps=True),
        dict(eps=_Int(3)),
        dict(eps=1e-45),
        dict(eps=1e-300),
        dict(eps=3.4028234663852886e38),
        dict(eps=math.nan),
        dict(eps=math.inf),
        dict(eps=-math.inf),
    ],
)
def test_accepted_values_give_identical_output(kwargs):
    _both_directions(_spec(**kwargs))


# ------------------------------------------------- the data-driven matrix
#
# For every (field, value) the Python outcome of the constructor, the build and
# the lowering is recorded and the native outcome must equal it: the same IR /
# LLVM / verifier text on success, the same exception type and message on
# failure, through the direct binding (a dict of the raw values) and through the
# routed cpp and both paths (a constructed spec). The one allowed difference is
# a build Python completes that the C struct cannot carry; it must be a
# NotImplementedError naming the limit and is listed by
# test_the_documented_carry_limits.


class _Num:
    """A number only by duck typing: every operation the constructor and the
    builder apply to a count or a size."""

    def __init__(self, v):
        self.v = v

    def __le__(self, o):
        return self.v <= o

    def __mod__(self, o):
        return self.v % o

    def __floordiv__(self, o):
        return self.v // o

    def __rtruediv__(self, o):
        return o / self.v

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
    """Equal to a name, not a str."""

    def __init__(self, v):
        self.v = v

    def __eq__(self, other):
        return other == self.v

    __hash__ = None

    def __repr__(self):
        return f"_EqObj({self.v!r})"


class _FmtInt(int):
    """An int whose str() / format() differ from its value."""

    def __str__(self):
        return "N"

    def __format__(self, spec):
        return "N"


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
        64,
        2**31 - 1,
        2**31,
        -(2**31),
        2**40,
        10**400,
        _Int(8),
        _FmtInt(8),
        4.0,
        8.0,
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
        _Num(8),
        _OnlyInt(8),
        _OnlyIndex(8),
        _OnlyFloat(8.0),
        _StrObj("8"),
        object(),
    ]


def _head_dims():
    # No large value: a valid head_dim is unrolled at build time.
    return [
        v
        for v in _numbers()
        if not (isinstance(v, int) and not isinstance(v, bool) and abs(v) > 4096)
    ]


def _epsilons():
    return _numbers() + [
        "1e-6",
        " 1e-6 ",
        "nan",
        "inf",
        "1_0",
        1e-45,
        1e-300,
        3.4028234663852886e38,
        3.4028235677973366e38,
        _Float(1e-5),
        _Int(3),
    ]


def _strings():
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
        "BF16",
        "bf16\n",
        "bf16\0",
        "half",
        "interleaved",
        "interleaved\0",
        "Half",
        _Str("fp16"),
        _Str("interleaved"),
        _EqObj("bf16"),
        _EqObj("fp16"),
        _EqObj("half"),
        _EqObj("interleaved"),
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
    ]


def _arches():
    return [
        "gfx1250",
        "gfx950",
        "gfx942",
        "gfx000",
        "",
        "GFX1250",
        "gfx1250\0",
        "gfx1250 ",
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
    for key, values in (
        ("num_heads", _numbers()),
        ("head_dim", _head_dims()),
        ("block_size", _numbers()),
        ("eps", _epsilons()),
        ("dtype", _strings()),
        ("rope_layout", _strings()),
        ("name", _names()),
    ):
        for v in values:
            cases.append((key, v))
    for v in _arches():
        cases.append(("arch", v))
    return cases


_MATRIX = _matrix()


def _case_id(case):
    key, v = case
    return f"{key}={type(v).__name__}:{str(v)[:24]!r}"


def _outcome(fn):
    try:
        return ("ok", fn())
    except BaseException as e:  # noqa: BLE001 - every exception is an outcome
        return ("err", type(e), str(e))


def _kwargs_for(key, value):
    kwargs = dict(num_heads=4, head_dim=8)
    arch = "gfx1250"
    if key == "arch":
        arch = value
    else:
        kwargs[key] = value
    return kwargs, arch


def _attr_limit(spec):
    """Why a typed attribute cannot carry how Python serializes block_size, or
    None (an exact int, a bool, a float or str whose encoding is the plain
    one, and an object Python cannot serialize at all, which is its error)."""
    v = spec.block_size
    if type(v) is int or isinstance(v, bool):
        return None
    if isinstance(v, int):
        return None if format(v, "") == str(int(v)) else "block_size attr"
    if isinstance(v, float):
        return None if repr(v) == repr(float(v)) else "block_size attr"
    if isinstance(v, str):
        try:
            v.encode("utf-8")
        except UnicodeEncodeError:
            return "block_size attr"
    return None


def _carry_limit(spec):
    """Why a C struct cannot carry a spec Python builds, as (for every entry,
    for the serializing ones), each None when it can."""
    for key in ("num_heads", "block_size"):
        v = int(getattr(spec, key))
        if not -(2**31) <= v < 2**31:
            return key, key
    name = spec.kernel_name()
    if "\0" in name:
        return "kernel name NUL", "kernel name NUL"
    try:
        name.encode("utf-8")
    except UnicodeEncodeError:
        return "kernel name not UTF-8", "kernel name not UTF-8"
    return None, _attr_limit(spec)


def _python_entry(entry, kwargs, arch):
    def run():
        spec = Qwen3QkNormRopeSpec(**kwargs)
        k = build_qwen3_qk_norm_rope(spec, arch=arch)
        if entry == "serialize_ir":
            return serialize(k)
        if entry == "lower_llvm":
            return lower_kernel_to_llvm(k, arch=arch, backend="python")
        return [str(d) for d in verify(k)]

    return _outcome(run)


def _python_builds(kwargs, arch):
    def run():
        spec = Qwen3QkNormRopeSpec(**kwargs)
        build_qwen3_qk_norm_rope(spec, arch=arch)
        return _carry_limit(spec)

    return _outcome(run)


def _compare(python, got, limit):
    """Native outcome `got` against Python's; `limit` is the carry limit of a
    build Python completes (else None)."""
    if python[0] == "ok" or limit is not None:
        if limit is not None:
            assert got[0] == "err" and got[1] is NotImplementedError, (python, got)
            return "carry"
        assert got == python, (python, got)
        return "same"
    assert got[0] == "err", (python, got)
    assert got[1] is python[1], (python, got)
    assert got[2] == python[2], (python, got)
    return "same"


def _check_outcomes_equal(kwargs, arch):
    """Native outcome against Python's for one spec: the three direct-binding
    entries on a dict, and the routed cpp and both paths."""
    built = _python_builds(kwargs, arch)
    limits = built[1] if built[0] == "ok" else (None, None)
    outcomes = []

    # The direct binding, one entry at a time, from a dict of the raw values.
    for entry in ("serialize_ir", "lower_llvm", "verify"):
        python = _python_entry(entry, kwargs, arch)
        got = _outcome(
            lambda: getattr(native, f"qwen3_qk_norm_rope_{entry}")({**kwargs}, arch)
        )
        limit = limits[1] if entry == "serialize_ir" else limits[0]
        outcomes.append(_compare(python, got, limit))

    # The routed paths, from a constructed spec: what the Python route does is
    # the build, the lowering and the serialization.
    ctor = _outcome(lambda: Qwen3QkNormRopeSpec(**kwargs))
    if ctor[0] == "ok":
        spec = ctor[1]

        def routed(mode):
            res = lower_qwen3_qk_norm_rope(spec, arch=arch, backend=mode, want_ir=True)
            return (res.llvm_text, res.ir_text)

        python = _outcome(lambda: routed("python"))
        for mode in ("cpp", "both"):
            got = _outcome(lambda: routed(mode))
            outcomes.append(_compare(python, got, limits[1]))
    else:
        # The constructor raised in Python before any route: the direct binding
        # (above) had to raise the same error.
        assert all(o == "same" for o in outcomes)
    return outcomes


@pytest.mark.parametrize("case", _MATRIX, ids=[_case_id(c) for c in _MATRIX])
def test_matrix_native_outcome_equals_python_outcome(case):
    kwargs, arch = _kwargs_for(*case)
    _check_outcomes_equal(kwargs, arch)


# Text the IR serializer is sensitive to, as a kernel name, against every type
# block_size can have: the attribute must be set on the kernel, not found in
# the printed text.
_SIGNIFICANT_NAMES = [
    "max_workgroup_size = i:1",
    "max_workgroup_size = i:64",
    "max_workgroup_size = b:true",
    "max_workgroup_size = f:4.0",
    "max_workgroup_size",
    "attrs",
    "attrs { max_workgroup_size = i:1 }",
    "q\nattrs {\n  max_workgroup_size = i:1 }",
    "kernel @x {",
    's:"64"',
    "b:true",
    "i:1\nmax_workgroup_size = i:1",
    'a"b',
    "back\\slash",
    "\t",
    "}\n",
]
_BLOCK_TYPES = [True, False, 1, 64, 4.0, 0.5, "64", " 64 ", _Int(64), _Str("64")]


@pytest.mark.parametrize(
    "block_size", _BLOCK_TYPES, ids=[repr(b) for b in _BLOCK_TYPES]
)
@pytest.mark.parametrize(
    "name", _SIGNIFICANT_NAMES, ids=[repr(n)[:30] for n in _SIGNIFICANT_NAMES]
)
def test_serializer_significant_names_with_typed_block_sizes(name, block_size):
    _check_outcomes_equal(
        dict(num_heads=4, head_dim=8, name=name, block_size=block_size), "gfx1250"
    )


def test_the_documented_carry_limits():
    """Every case where the twin refuses a build Python completes, with the
    limit: a count outside a C int, or a kernel name a C string cannot hold."""
    carried = []
    for key, value in _MATRIX:
        kwargs, arch = _kwargs_for(key, value)
        built = _python_builds(kwargs, arch)
        if built[0] == "ok":
            carried.extend((key, lim) for lim in built[1] if lim is not None)
    assert sorted(set(carried)) == [
        ("block_size", "block_size"),
        ("block_size", "block_size attr"),
        ("name", "kernel name NUL"),
        ("name", "kernel name not UTF-8"),
        ("num_heads", "num_heads"),
    ]


def test_the_matrix_is_large():
    # Each case runs 3 direct-binding entries and, when the spec constructs, the
    # routed cpp and both paths.
    fields = {key for key, _ in _MATRIX}
    assert len(fields) == 8
    assert len(_MATRIX) >= 240


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(head_dim=8.0),
        dict(block_size=None),
        dict(eps=None),
        dict(eps=1e300),
        dict(eps=-1e300),
        dict(eps=2**200),
        dict(eps=10**400),
        dict(name=5),
        dict(name=b"ab"),
        dict(name=("a",)),
    ],
)
def test_python_refuses_in_the_build_router_gives_its_exact_error(kwargs):
    spec = _spec(**kwargs)
    # What the Python route raises: the build, then the lowering.
    expected = _python_error(lambda: lower_qwen3_qk_norm_rope(spec, backend="python"))
    for mode in ("cpp", "both"):
        _same_error(
            _python_error(lambda: lower_qwen3_qk_norm_rope(spec, backend=mode)),
            expected,
        )


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(dtype="f32"),
        dict(dtype="FP16"),
        dict(dtype="fp16\n"),
        dict(dtype="fp16 "),
        dict(dtype=" fp16"),
        dict(dtype="fp16\0"),
        dict(dtype="bf16\x7f"),
        dict(dtype=""),
        dict(dtype=_Str("f32")),
        dict(dtype=None),
        dict(head_dim=0),
        dict(head_dim=-2),
        dict(head_dim=3),
        dict(head_dim=True),
        dict(num_heads=0),
        dict(num_heads=-8),
        dict(rope_layout="neox"),
        dict(rope_layout="half\n"),
        dict(rope_layout="half\0"),
        dict(rope_layout="Interleaved"),
        dict(rope_layout=""),
        dict(rope_layout=None),
        dict(dtype="f32", head_dim=63, num_heads=0, rope_layout="x"),
        dict(head_dim=63, num_heads=0, rope_layout="x"),
        dict(num_heads=0, rope_layout="x"),
    ],
)
def test_post_init_refusals_have_the_same_text_natively(kwargs):
    """A value the spec validator refuses is refused with its text by the
    binding when called from the dict, in the validator's order."""
    expected = _python_error(lambda: _spec(**kwargs))
    assert isinstance(expected, ValueError)
    fields = _fields(**kwargs)
    _same_error(
        _python_error(
            lambda: native.qwen3_qk_norm_rope_serialize_ir(fields, "gfx1250")
        ),
        expected,
    )


@pytest.mark.parametrize("eps", [1e300, -1e300, 2**200])
def test_eps_beyond_binary32_builds_and_serializes_but_fails_to_lower(eps):
    """Python's const_f32 packs eps as a binary32 only when the kernel is
    lowered: the build, the IR and the verifier are fine, the lowering raises
    OverflowError. The binding does the same."""
    spec = _spec(eps=eps)
    fields = qwen3_qk_norm_rope_spec_to_dict(spec)
    assert native.qwen3_qk_norm_rope_serialize_ir(
        fields, "gfx1250"
    ) == _python_serialized(spec, "gfx1250")
    assert native.qwen3_qk_norm_rope_verify(fields, "gfx1250") == [
        str(d) for d in verify(build_qwen3_qk_norm_rope(spec))
    ]
    expected = _python_error(
        lambda: lower_kernel_to_llvm(
            build_qwen3_qk_norm_rope(spec), arch="gfx1250", backend="python"
        )
    )
    assert type(expected) is OverflowError
    _same_error(
        _python_error(lambda: native.qwen3_qk_norm_rope_lower_llvm(fields, "gfx1250")),
        expected,
    )


@pytest.mark.parametrize("entry", ["lower_llvm", "serialize_ir", "verify"])
def test_eps_beyond_a_double_is_the_int_conversion_error(entry):
    spec = _spec(eps=10**400)
    expected = _python_error(lambda: build_qwen3_qk_norm_rope(spec))
    assert type(expected) is OverflowError
    _same_error(
        _python_error(
            lambda: getattr(native, f"qwen3_qk_norm_rope_{entry}")(
                qwen3_qk_norm_rope_spec_to_dict(spec), "gfx1250"
            )
        ),
        expected,
    )


def test_binding_takes_absent_fields_from_the_python_defaults():
    expected = _python_serialized(Qwen3QkNormRopeSpec(num_heads=4), "gfx1250")
    assert (
        native.qwen3_qk_norm_rope_serialize_ir({"num_heads": 4}, "gfx1250") == expected
    )
    spec = Qwen3QkNormRopeSpec(num_heads=4, head_dim=32)
    assert native.qwen3_qk_norm_rope_serialize_ir(
        {"num_heads": 4, "head_dim": 32}, "gfx1250"
    ) == _python_serialized(spec, "gfx1250")


def test_binding_requires_num_heads_like_the_dataclass():
    # Python: Qwen3QkNormRopeSpec() is a TypeError (missing num_heads).
    _python_error(lambda: Qwen3QkNormRopeSpec())
    with pytest.raises(TypeError, match="num_heads"):
        native.qwen3_qk_norm_rope_serialize_ir({}, "gfx1250")
    with pytest.raises(TypeError, match="num_heads"):
        native.qwen3_qk_norm_rope_serialize_ir({"head_dim": 8}, "gfx1250")


def test_binding_rejects_unexpected_fields():
    with pytest.raises(TypeError, match="unexpected field"):
        native.qwen3_qk_norm_rope_serialize_ir({"num_heads": 4, "extra": 1}, "gfx1250")


def test_name_with_nul_is_a_carry_limit_natively():
    spec = _spec(name="a\0b")
    build_qwen3_qk_norm_rope(spec)  # Python builds it
    for fn in (
        lambda: native.qwen3_qk_norm_rope_serialize_ir(
            qwen3_qk_norm_rope_spec_to_dict(spec), "gfx1250"
        ),
        lambda: lower_qwen3_qk_norm_rope(spec, backend="cpp"),
    ):
        assert type(_python_error(fn)) is NotImplementedError


@pytest.mark.parametrize("length", [1015, 3000, 100000])
def test_long_names_are_built_whole(length):
    """Python builds any name; the twin sizes its kernel-name buffer from the
    name, so a long one is built, not refused and not cut."""
    spec = _spec(name="n" * length)
    _both_directions(spec)
    ir = native.qwen3_qk_norm_rope_serialize_ir(
        qwen3_qk_norm_rope_spec_to_dict(spec), "gfx1250"
    )
    assert ("n" * length + "_h4_d8_bf16_half") in ir


def test_dict_with_non_dict_spec_is_a_type_error():
    with pytest.raises(TypeError):
        native.qwen3_qk_norm_rope_serialize_ir([("num_heads", 4)], "gfx1250")
