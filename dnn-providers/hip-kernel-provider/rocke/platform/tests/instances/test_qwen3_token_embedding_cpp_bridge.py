# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Non-skipping pybind bridge and ROCKE_BACKEND=cpp|both tests for the gfx1250
token-embedding twin (``rocke_engine.qwen3_token_embedding_*``).

Importing ``rocke_engine`` at module level makes a missing engine an error, not
a skip. ``test_missing_engine_fails_under_cpp`` also pins that the cpp route
raises ``BackendError`` (never falls back to Python) when the engine cannot be
imported.

Argument types, per field. The Python builder reads its fields by duck typing, so
the bridge does not decide from the type: ``native_inputs`` (in
``qwen3_token_embedding_bridge.py``, called first by the binding) runs the same
Python steps in the builder's order on the raw values. The outcome is Python's:
the same IR / LLVM text when Python builds, the same exception type and message
when it refuses (the direct binding and the router under cpp and both alike).
The data-driven matrix at the end of this file holds every (field, value) to
that. What each field goes through in Python:

hidden   ``__post_init__``: ``hidden <= 0 or hidden % vec != 0`` (ValueError
         "hidden must be a positive multiple of vec"; the operator's own
         TypeError for str / None / bytes / list ...). ``kernel_name``:
         ``f"h{hidden}"`` (``h2048.0`` for a float). The build: ``hidden // vec``
         and ``int(hidden)`` for the i32 constants. Integral float, Decimal and
         Fraction values build; bool passes only with vec=1, which the build
         refuses.
vec      ``__post_init__``: ``vec in (1, 2, 4, 8)`` by ==. The build: ``vec * 2``
         is the alignment, ``int(vec)`` a constant, and the vector load checks
         the width (``True`` -> "unsupported vector width ...: True") and the
         alignment (a float / Decimal / Fraction vec -> TypeError align=float
         ...). Only an int vec of 2, 4 or 8 builds.
block_size  never validated: ``int(block_size)`` is an i32 constant (ValueError /
         TypeError / OverflowError from ``int()``), and the value itself is
         recorded as the ``max_workgroup_size`` attribute, as given (bool, int,
         float, str; bytes / Decimal / objects with ``__int__`` build and
         serialize refuses them). The lowering reads ``int(attribute)``.
dtype    ``__post_init__``: ``dtype in ("fp16", "f16", "bf16")`` by == (a non-str
         is ValueError "dtype must be fp16/bf16"); ``kernel_name`` joins it, so
         a non-str equal to a name fails there with the join's TypeError.
name     ``kernel_name_join``: the prefix is dropped when falsy (None, "", 0,
         False build); a truthy non-str is the join's TypeError; any str builds,
         any length, control characters and non-ASCII included.
arch     ``ArchTarget.from_gfx``: a dict lookup (unknown or unhashable -> its
         KeyError text, as NotImplementedError, or TypeError, whole: 289+ chars,
         carried in a caller buffer, not the builder's 256-byte record).

The documented gap of the twin (``NotImplementedError "qwen3_token_embedding
C++ twin cannot carry ..."``) is only: an ``int`` converted from ``hidden`` or
``block_size`` outside a C ``int``, and a NUL or a lone surrogate in a name or
in the ``block_size`` attribute string (a C string cannot hold them).
"""

from __future__ import annotations

import dataclasses
import decimal
import fractions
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
from rocke.instances.gfx1250.qwen3_token_embedding import (
    Qwen3TokenEmbeddingSpec,
    build_qwen3_token_embedding,
)
from rocke.instances.gfx1250.qwen3_token_embedding_bridge import (
    lower_qwen3_token_embedding,
    qwen3_token_embedding_spec_to_dict,
)

# pytest.ini uses --import-mode=importlib, which does not put the parity
# directory on sys.path (the emitter imports its sibling _emit_common).
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "parity"))
from qwen3_token_embedding_emit import _spec as _parity_spec  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from unknown_arch_values import UNKNOWN_ARCH_SPELLINGS  # noqa: E402

_REQUIRED_SYMBOLS = (
    "qwen3_token_embedding_lower_llvm",
    "qwen3_token_embedding_serialize_ir",
    "qwen3_token_embedding_verify",
)

# Parity configs that build (0..22, 30..32) and the refusals the driver pins.
_VALID_INDICES = [*range(0, 23), 30, 31, 32]
# config -> (spec kwargs, arch) of the refusals the driver pins; 24 and 26..29
# are refused by __post_init__ (no spec exists), 23 and 25 by the builder.
_REFUSED = {
    23: ({}, "gfx000"),
    24: (dict(dtype="fp8"), "gfx1250"),
    25: (dict(vec=1), "gfx1250"),
    26: (dict(hidden=100), "gfx1250"),
    27: (dict(hidden=102, vec=3), "gfx1250"),
    28: (dict(vec=3), "gfx1250"),
    29: (dict(dtype="fp16\n"), "gfx1250"),
}


class _Int(int):
    pass


class _Str(str):
    pass


def _case(index):
    selected = _parity_spec(index)
    return selected if isinstance(selected, tuple) else (selected, "gfx1250")


def _python_serialized(spec, arch):
    return serialize(build_qwen3_token_embedding(spec, arch=arch))


def _python_error(fn):
    with pytest.raises(BaseException) as exc:
        fn()
    return exc.value


def _same_error(a, b):
    assert type(a) is type(b), (a, b)
    assert str(a) == str(b)


def test_required_binding_symbols_present():
    """Fail loudly (never skip) if a binding symbol is absent."""
    missing = [s for s in _REQUIRED_SYMBOLS if not hasattr(native, s)]
    assert not missing, f"rocke_engine missing symbols: {missing}"


@pytest.mark.parametrize("index", _VALID_INDICES)
def test_valid_configs_binding_and_backend_routing(index):
    spec, arch = _case(index)
    fields = qwen3_token_embedding_spec_to_dict(spec)

    py_kernel = build_qwen3_token_embedding(spec, arch=arch)
    py_ir = serialize(py_kernel)
    py_ll = lower_kernel_to_llvm(py_kernel, arch=arch, backend="python")
    py_diags = [str(d) for d in verify(py_kernel)]

    # Direct engine calls: no fallback is possible.
    assert native.qwen3_token_embedding_serialize_ir(fields, arch) == py_ir
    assert native.qwen3_token_embedding_lower_llvm(fields, arch) == py_ll
    assert native.qwen3_token_embedding_verify(fields, arch) == py_diags

    # The routed entry honours the active ROCKE_BACKEND (cpp or both here).
    active = resolve_backend(None)
    res = lower_qwen3_token_embedding(spec, arch=arch, want_ir=True)
    assert res.backend == active
    assert res.ir_text == py_ir
    assert res.llvm_text == py_ll

    for mode in ("cpp", "both"):
        r = lower_qwen3_token_embedding(spec, arch=arch, backend=mode, want_ir=True)
        assert r.backend == mode
        assert r.ir_text == py_ir
        assert r.llvm_text == py_ll
    r = lower_qwen3_token_embedding(spec, arch=arch, backend="python", want_ir=True)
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
            native.qwen3_token_embedding_serialize_ir(
                qwen3_token_embedding_spec_to_dict(spec), arch
            )
        )
        python_irs.add(_python_serialized(spec, arch))
    assert native_irs == python_irs
    assert len(native_irs) >= 15


@pytest.mark.parametrize("index", sorted(_REFUSED))
def test_refusals_identical(index):
    kwargs, arch = _REFUSED[index]

    # The table matches the parity driver: the spec constructor (or the build)
    # of that config raises what the table's fields raise.
    def python():
        spec = Qwen3TokenEmbeddingSpec(**kwargs)
        build_qwen3_token_embedding(spec, arch=arch)

    expected = _python_error(python)
    assert isinstance(expected, (ValueError, NotImplementedError))
    if index in (23, 25):
        spec, parity_arch = _case(index)
        assert parity_arch == arch
        _same_error(
            _python_error(lambda: build_qwen3_token_embedding(spec, arch=arch)),
            expected,
        )
    else:
        _same_error(_python_error(lambda: _parity_spec(index)), expected)

    # Native, from the field dict.
    fields = dict(Qwen3TokenEmbeddingSpec().__dict__) | kwargs
    _same_error(
        _python_error(lambda: native.qwen3_token_embedding_serialize_ir(fields, arch)),
        expected,
    )
    _same_error(
        _python_error(lambda: native.qwen3_token_embedding_lower_llvm(fields, arch)),
        expected,
    )
    _same_error(
        _python_error(lambda: native.qwen3_token_embedding_verify(fields, arch)),
        expected,
    )

    # Routed, for the refusals a built spec can reach (23 and 25).
    if index in (23, 25):
        spec, _ = _case(index)
        for mode in ("cpp", "both"):
            _same_error(
                _python_error(
                    lambda: lower_qwen3_token_embedding(spec, arch=arch, backend=mode)
                ),
                expected,
            )


def test_unknown_arch_reason_is_carried_whole():
    """The reason is longer than the builder's 255-char error record."""
    expected = _python_error(
        lambda: build_qwen3_token_embedding(Qwen3TokenEmbeddingSpec(), arch="gfx000")
    )
    assert len(str(expected)) > 255
    got = _python_error(
        lambda: native.qwen3_token_embedding_serialize_ir(
            qwen3_token_embedding_spec_to_dict(Qwen3TokenEmbeddingSpec()), "gfx000"
        )
    )
    _same_error(got, expected)
    assert str(got).endswith('Add a row to arch_specs.json."')


@pytest.mark.parametrize(
    "arch",
    [
        "",
        "gfx0",
        "GFX1250",
        "gfx1250 ",
        "gfx" + "9" * 2000,
        "gfx" + "9" * 100000,
        "gfx\u00e9\u2603" * 500,
        # repr escaping, two layers deep (repr(arch) inside the KeyError text)
        "gfx'x",
        'gfx"x',
        "gfx'\"x",
        "'",
        '"',
        "gfx\\x",
        "gfx\nx",
        "gfx\tx",
        "gfx\rx",
        "gfx\x01x",
        "gfx\x1fx",
        "gfx\x7fx",
        "gfx\x85x",
        "gfx\x9fx",
        "gfx\u00e9\u2603\U0001f600x",
        "gfx\u00e9\u2603'\"\x01" * 500,
        "\n" * 3000,
        *UNKNOWN_ARCH_SPELLINGS,
    ],
    ids=lambda a: repr(a)[:40],
)
def test_unknown_arch_spellings_refused_identically(arch):
    spec = Qwen3TokenEmbeddingSpec()
    expected = _python_error(lambda: build_qwen3_token_embedding(spec, arch=arch))
    assert isinstance(expected, NotImplementedError)
    for fn in (
        lambda: native.qwen3_token_embedding_serialize_ir(
            qwen3_token_embedding_spec_to_dict(spec), arch
        ),
        lambda: lower_qwen3_token_embedding(spec, arch=arch, backend="cpp"),
    ):
        _same_error(_python_error(fn), expected)


def test_arch_with_nul_is_unknown_with_pythons_text():
    """A NUL cannot be in a known arch name: Python's unknown-arch error, whole,
    (not a refusal of the twin)."""
    arch = "gfx1250\0junk"
    spec = Qwen3TokenEmbeddingSpec()
    expected = _python_error(lambda: build_qwen3_token_embedding(spec, arch=arch))
    assert isinstance(expected, NotImplementedError)
    _same_error(
        _python_error(
            lambda: native.qwen3_token_embedding_serialize_ir(
                qwen3_token_embedding_spec_to_dict(spec), arch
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
    spec = Qwen3TokenEmbeddingSpec(hidden=4096, vec=4)
    monkeypatch.setenv("ROCKE_BACKEND", mode)

    res = lower_qwen3_token_embedding(spec, want_ir=True)

    assert res.backend == mode
    assert imports, "the engine was never imported"
    names = [n for n, _, _ in entries]
    assert "qwen3_token_embedding_lower_llvm" in names
    assert "qwen3_token_embedding_serialize_ir" in names  # want_ir=True: both modes
    assert all(s == qwen3_token_embedding_spec_to_dict(spec) for _, s, _ in entries)
    assert all(a == "gfx1250" for _, _, a in entries)


def test_cpp_without_ir_calls_only_the_lowering(monkeypatch, engine_calls):
    _, entries = engine_calls
    res = lower_qwen3_token_embedding(
        Qwen3TokenEmbeddingSpec(), backend="cpp", want_ir=False
    )
    assert res.ir_text == ""
    assert [n for n, _, _ in entries] == ["qwen3_token_embedding_lower_llvm"]


@pytest.mark.parametrize("env", ["cpp", "both", "python"])
def test_explicit_python_backend_never_reaches_the_engine(
    monkeypatch, engine_calls, env
):
    imports, entries = engine_calls
    monkeypatch.setenv("ROCKE_BACKEND", env)
    res = lower_qwen3_token_embedding(
        Qwen3TokenEmbeddingSpec(), backend="python", want_ir=True
    )
    assert res.backend == "python"
    assert not imports and not entries
    assert os.environ["ROCKE_BACKEND"] == env


def test_python_env_never_reaches_the_engine(monkeypatch, engine_calls):
    imports, entries = engine_calls
    monkeypatch.setenv("ROCKE_BACKEND", "python")
    res = lower_qwen3_token_embedding(Qwen3TokenEmbeddingSpec())
    assert res.backend == "python"
    assert not imports and not entries


def test_both_raises_on_a_difference(monkeypatch):
    real = native.qwen3_token_embedding_lower_llvm

    def wrong(spec, arch):
        return real(spec, arch) + "; extra\n"

    monkeypatch.setattr(native, "qwen3_token_embedding_lower_llvm", wrong)
    with pytest.raises(BackendMismatch):
        lower_qwen3_token_embedding(Qwen3TokenEmbeddingSpec(), backend="both")
    # cpp returns the engine's text as it is, which is what `both` guards.
    res = lower_qwen3_token_embedding(Qwen3TokenEmbeddingSpec(), backend="cpp")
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
        lower_qwen3_token_embedding(Qwen3TokenEmbeddingSpec())
    # The explicit python backend still works without it.
    assert (
        lower_qwen3_token_embedding(Qwen3TokenEmbeddingSpec(), backend="python").backend
        == "python"
    )


@pytest.mark.parametrize("mode", ["cpp", "both"])
def test_active_env_backend_is_the_result_backend(monkeypatch, mode):
    monkeypatch.setenv("ROCKE_BACKEND", mode)
    res = lower_qwen3_token_embedding(Qwen3TokenEmbeddingSpec(), want_ir=True)
    assert res.backend == mode


# ----------------------------------------------------- argument-type domain


def _both_directions(spec, arch="gfx1250"):
    """Python's IR and the routed cpp/both result of one spec that builds."""
    expected = _python_serialized(spec, arch)
    for mode in ("cpp", "both"):
        res = lower_qwen3_token_embedding(spec, arch=arch, backend=mode, want_ir=True)
        assert res.ir_text == expected
        assert res.llvm_text == lower_kernel_to_llvm(
            build_qwen3_token_embedding(spec, arch=arch), arch=arch, backend="python"
        )
    assert (
        native.qwen3_token_embedding_serialize_ir(
            qwen3_token_embedding_spec_to_dict(spec), arch
        )
        == expected
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(hidden=_Int(4096), vec=_Int(4), block_size=_Int(128)),
        dict(dtype=_Str("fp16")),
        dict(dtype=_Str("f16"), vec=_Int(2)),
        dict(dtype=_Str("bf16"), name=_Str("sub_named")),
        dict(name=None),
        dict(name=""),
        dict(name="\u00e9\u2603x"),
        dict(name="tab\there"),
        dict(name="x" * 400),
        dict(name="n" * 900),
        dict(block_size=0),
        dict(block_size=-3),
        dict(block_size=2**31 - 1),
        dict(block_size=-(2**31)),
        dict(hidden=8 * 2**27),
        dict(hidden=2**31 - 8),
        dict(hidden=8, vec=8),
    ],
)
def test_accepted_values_give_identical_output(kwargs):
    _both_directions(Qwen3TokenEmbeddingSpec(**kwargs))


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(hidden=2048.0),
        dict(block_size=True),
        dict(block_size=2.5),
        dict(name=0),
        dict(name=False),
    ],
)
def test_values_python_converts_build_identically(kwargs):
    """Python converts these (an integral float hidden, a bool or float
    block_size, a falsy non-str name); the router and the binding convert them
    the same way and build the same kernel."""
    spec = Qwen3TokenEmbeddingSpec(**kwargs)
    _both_directions(spec)


@pytest.mark.parametrize(
    "kwargs, field",
    [
        (dict(hidden=2**31), "hidden"),
        (dict(hidden=8 * 2**28, vec=8), "hidden"),
        (dict(block_size=2**40), "block_size"),
        (dict(block_size=-(2**31) - 1), "block_size"),
    ],
)
def test_python_builds_but_the_int_is_outside_a_c_int_is_not_carried(kwargs, field):
    spec = Qwen3TokenEmbeddingSpec(**kwargs)
    build_qwen3_token_embedding(spec)  # Python builds it ...
    fields = qwen3_token_embedding_spec_to_dict(spec)
    message = f"cannot carry {field}=.*outside a C int"
    with pytest.raises(NotImplementedError, match=message):
        native.qwen3_token_embedding_serialize_ir(fields, "gfx1250")
    for mode in ("cpp", "both"):  # ... and the twin says it cannot, loudly.
        with pytest.raises(NotImplementedError, match=message):
            lower_qwen3_token_embedding(spec, backend=mode)


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(vec=1),
        dict(hidden=True, vec=1),
        dict(vec=True),
        dict(vec=4.0),
        dict(vec=8.0, hidden=16),
        dict(block_size="x"),
        dict(block_size=None),
        dict(name=5),
        dict(name=("a",)),
    ],
)
def test_python_refuses_in_the_build_router_gives_its_exact_error(kwargs):
    spec = Qwen3TokenEmbeddingSpec(**kwargs)
    expected = _python_error(lambda: build_qwen3_token_embedding(spec))
    for mode in ("cpp", "both"):
        _same_error(
            _python_error(lambda: lower_qwen3_token_embedding(spec, backend=mode)),
            expected,
        )


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(dtype="fp8"),
        dict(dtype="FP16"),
        dict(dtype="fp16\n"),
        dict(dtype="fp16 "),
        dict(dtype=" fp16"),
        dict(dtype="fp16\0"),
        dict(dtype="bf16\x7f"),
        dict(dtype=""),
        dict(dtype=_Str("fp8")),
        dict(dtype=None),
        dict(vec=0),
        dict(vec=3),
        dict(vec=16),
        dict(vec=-4),
        dict(hidden=0),
        dict(hidden=-8),
        dict(hidden=100),
        dict(hidden=102, vec=3),
        dict(hidden=2, vec=4),
        dict(dtype="fp8", vec=3, hidden=1),
        dict(vec=3, hidden=100),
    ],
)
def test_post_init_refusals_have_the_same_text_natively(kwargs):
    """A value the spec validator refuses is refused with its text by the
    binding when called from the dict, in the validator's order."""
    expected = _python_error(lambda: Qwen3TokenEmbeddingSpec(**kwargs))
    assert isinstance(expected, ValueError)
    fields = dataclasses.asdict(Qwen3TokenEmbeddingSpec()) | kwargs
    # dtype=None and other non-str values: the same ValueError as Python's.
    _same_error(
        _python_error(
            lambda: native.qwen3_token_embedding_serialize_ir(fields, "gfx1250")
        ),
        expected,
    )


@pytest.mark.parametrize(
    "fields",
    [
        dict(hidden="2048"),
        dict(hidden=None),
        dict(hidden=True),
        dict(hidden=2048.0),
        dict(vec="8"),
        dict(vec=None),
        dict(vec=True),
        dict(vec=8.0),
        dict(block_size="256"),
        dict(block_size=None),
        dict(block_size=False),
        dict(dtype=b"fp16"),
        dict(dtype=16),
        dict(name=5),
        dict(name=b"x"),
    ],
)
def test_binding_gives_the_python_outcome_for_a_wrong_type(fields):
    """The binding runs the same Python conversions as the builder: a value of
    another type is refused with Python's own exception (type and text) or, when
    Python converts it, builds identically."""
    spec_fields = dataclasses.asdict(Qwen3TokenEmbeddingSpec()) | fields
    assert _native_outcome(spec_fields, "gfx1250", "ll") == _python_outcome(
        fields, "gfx1250", "ll"
    )


def test_binding_takes_absent_fields_from_the_python_defaults():
    expected = _python_serialized(Qwen3TokenEmbeddingSpec(), "gfx1250")
    assert native.qwen3_token_embedding_serialize_ir({}, "gfx1250") == expected
    spec = Qwen3TokenEmbeddingSpec(hidden=1024)
    assert native.qwen3_token_embedding_serialize_ir(
        {"hidden": 1024}, "gfx1250"
    ) == _python_serialized(spec, "gfx1250")


def test_binding_rejects_unexpected_fields():
    with pytest.raises(TypeError, match="unexpected field"):
        native.qwen3_token_embedding_serialize_ir(
            {"hidden": 2048, "extra": 1}, "gfx1250"
        )


def test_name_with_nul_is_not_carried():
    """Python builds a name holding a NUL; a C string cannot hold it, so the
    twin says so (NotImplementedError), through the binding and the router."""
    spec = Qwen3TokenEmbeddingSpec(name="a\0b")
    build_qwen3_token_embedding(spec)  # Python builds it
    with pytest.raises(NotImplementedError, match="cannot carry name: it holds a NUL"):
        native.qwen3_token_embedding_serialize_ir(
            qwen3_token_embedding_spec_to_dict(spec), "gfx1250"
        )
    with pytest.raises(NotImplementedError, match="cannot carry name: it holds a NUL"):
        lower_qwen3_token_embedding(spec, backend="cpp")


@pytest.mark.parametrize(
    "name",
    [
        "n" * 1001,
        "n" * 1015,
        "n" * 1024,
        "n" * 5000,
        "n" * 100000,
        "\u00e9\u2603\U0001f600" * 400,
        "\u00e9\u2603\U0001f600" * 20000,
    ],
    ids=["a1001", "a1015", "a1024", "a5000", "a100000", "utf8_1200", "utf8_60000"],
)
def test_long_names_build_identically(name):
    """A name of any length builds in Python, so it builds through the twin,
    the binding and the router with identical IR and LLVM text."""
    _both_directions(Qwen3TokenEmbeddingSpec(name=name))


def test_dict_with_non_dict_spec_is_a_type_error():
    with pytest.raises(TypeError):
        native.qwen3_token_embedding_serialize_ir([("hidden", 8)], "gfx1250")


# ------------------------------------------- the Python-conversion matrix
#
# For every (field, value) below, the C++ path must give the Python outcome:
# the same LLVM and IR text (and verifier diagnostics) when Python builds the
# kernel, the same exception type and message when it refuses. Three paths are
# held to it: the direct binding (a dict of the raw values), and the router
# under cpp and under both. The only permitted difference is the documented
# gap of the twin: a value Python builds that a C struct or C string cannot
# carry (an int converted from hidden / block_size outside a C int; a NUL or a
# lone surrogate in a name, the block_size attribute string or the arch) is
# a NotImplementedError "qwen3_token_embedding C++ twin cannot carry ...".
# _carry_gap() states those cases independently of the router.


class _Float(float):
    pass


class _HasIndex:
    def __index__(self):
        return 8

    def __repr__(self):
        return "HasIndex(8)"


class _HasInt:
    def __int__(self):
        return 8

    def __repr__(self):
        return "HasInt(8)"


class _HasFloat:
    def __float__(self):
        return 8.0

    def __repr__(self):
        return "HasFloat(8.0)"


class _HasStr:
    def __str__(self):
        return "bf16"

    def __repr__(self):
        return "HasStr('bf16')"


class _EqStr:
    """Equal to every dtype name, and not a str."""

    def __eq__(self, other):
        return other in ("fp16", "f16", "bf16")

    def __hash__(self):
        return 1

    def __repr__(self):
        return "EqStr()"


_NAN = float("nan")
_COMMON = [
    None, True, False, 0, 1, -1, 8, 2048, _Int(8), 2.0, 8.0, 2.5, -8.0, _NAN,
    float("inf"), "8", "2048", "x", "", " 8 ", _Str("8"), b"8", b"", bytearray(b"8"),
    _HasIndex(), _HasInt(), _HasFloat(), _HasStr(), 2**31, 2**31 - 1, -(2**31) - 1,
    2**64, 10**30, decimal.Decimal(8), fractions.Fraction(8), [8], (8,), {},
    complex(8, 0),
]  # fmt: skip
_DTYPES = [
    None, "bf16", "fp16", "f16", "fp8", "", "BF16", _Str("fp16"), _Str("bf16"),
    b"bf16", 16, True, _EqStr(), _HasStr(), "bf16\n", "fp16\0", ("bf16",), ["bf16"],
]  # fmt: skip
_NAMES = [
    None, "", "x", _Str("x"), 0, False, 5, True, b"x", ("a",), ["a"], 1.5, _HasStr(),
    "x\0y", "x/y", "\u00e9", "a\nb", _EqStr(), "\ud800", "x\ud800y", "a\\b", "\u2028",
    "x" * 2000, "\U0001f600", "'", '"',
]  # fmt: skip
_BLOCK_EXTRA = [
    0.1, -0.0, 1e-7, 5e-324, 123456789.123, 1e9, _Float(2.5), "\uff18", "8_0", "+8",
    "0x8", "8\n", "\u0661", "8\0", '8"', _Str("8"), 1e300, 2**31 - 1.0, -(2.0**31),
    "\ud800",
]  # fmt: skip
_PAIRS = [
    dict(hidden=8.0, vec=_Int(8)), dict(hidden=16.0, vec=2),
    dict(hidden=_Int(16), vec=_Int(4)), dict(hidden=decimal.Decimal(16), vec=8),
    dict(hidden=fractions.Fraction(32), vec=4), dict(hidden=8.0, block_size=2.5),
    dict(hidden=8.0, name=0), dict(hidden=8.0, name=None),
    dict(vec=_Int(8), name=_Str("n")), dict(block_size=True, name=""),
    dict(block_size="64", hidden=64.0),
    dict(dtype=_Str("fp16"), vec=_Int(2), block_size=_Int(64)),
    dict(dtype="bf16", name=("a",)), dict(hidden=8.0, vec=1), dict(hidden=True, vec=1),
    dict(vec=1, block_size="x"), dict(hidden="x", vec="y", dtype=None),
]  # fmt: skip
_ARCHES = [
    "gfx1250", "gfx950", "gfx1151", "gfx000", "", None, 5, b"gfx1250", _Str("gfx1250"),
    _Str("gfx0"), "gfx1250\0", "GFX1250", " gfx1250", ["gfx1250"], 1.5, True, "gfx1250\n",
]  # fmt: skip

_MATRIX = [
    *[(dict(hidden=v), "gfx1250") for v in _COMMON],
    *[(dict(vec=v), "gfx1250") for v in _COMMON],
    *[(dict(block_size=v), "gfx1250") for v in [*_COMMON, *_BLOCK_EXTRA]],
    *[(dict(dtype=v), "gfx1250") for v in _DTYPES],
    *[(dict(name=v), "gfx1250") for v in _NAMES],
    *[(kw, "gfx1250") for kw in _PAIRS],
    *[({}, a) for a in _ARCHES],
    *[
        (dict(hidden=h, vec=v, block_size=b), "gfx1250")
        for h in (8.0, _Int(16), decimal.Decimal(16), 16.0, 16)
        for v in (2, _Int(2), _Int(4), 4.0, True, 8)
        for b in (True, 2.5, "64", _Int(64))
    ],
]


def _outcome(fn):
    """('ok', *texts) or ('err', exception type, message)."""
    try:
        return ("ok", *fn())
    except BaseException as e:  # noqa: BLE001 - the exception is the outcome
        return ("err", type(e).__name__, str(e))


def _python_outcome(kwargs, arch, channel="pair"):
    """What Python does: construct the spec, build, then lower / serialize /
    verify (channel ll | ir | verify | pair = lowering then serialization, as
    the router's python path does)."""

    def run():
        spec = Qwen3TokenEmbeddingSpec(**kwargs)
        kernel = build_qwen3_token_embedding(spec, arch=arch)
        ll = lambda: lower_kernel_to_llvm(
            kernel, arch=arch, backend="python"
        )  # noqa: E731
        if channel == "ll":
            return (ll(),)
        if channel == "ir":
            return (serialize(kernel),)
        if channel == "verify":
            return (tuple(str(d) for d in verify(kernel)),)
        return (ll(), serialize(kernel))

    return _outcome(run)


def _native_outcome(fields, arch, channel="ll"):
    entry = {
        "ll": native.qwen3_token_embedding_lower_llvm,
        "ir": native.qwen3_token_embedding_serialize_ir,
        "verify": native.qwen3_token_embedding_verify,
    }[channel]
    return _outcome(
        lambda: (
            tuple(entry(fields, arch)) if channel == "verify" else entry(fields, arch),
        )
    )


def _routed_outcome(kwargs, arch, mode):
    def run():
        spec = Qwen3TokenEmbeddingSpec(**kwargs)
        r = lower_qwen3_token_embedding(spec, arch=arch, backend=mode, want_ir=True)
        return (r.llvm_text, r.ir_text)

    return _outcome(run)


def _outside_c_int(value):
    try:
        n = int(value)
    except Exception:  # noqa: BLE001
        return False
    return not -(2**31) <= n <= 2**31 - 1


def _unencodable(value):
    return isinstance(value, str) and ("\0" in value or _surrogate(value))


def _surrogate(value):
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        return True
    return False


def _carry_gap(kwargs, arch, python):
    """Does the documented gap of the twin apply: Python builds the kernel but
    a value cannot be carried by a C int or C string? Stated here from the
    values, independently of the router."""
    if python[0] != "ok":
        return False
    if arch is not None and isinstance(arch, str) and _unencodable(arch):
        return False  # a NUL arch is unknown to Python: it never builds
    if "hidden" in kwargs and _outside_c_int(kwargs["hidden"]):
        return True
    if "block_size" in kwargs and _outside_c_int(kwargs["block_size"]):
        return True
    if "block_size" in kwargs and _unencodable(kwargs["block_size"]):
        return True
    if "name" in kwargs and _unencodable(kwargs["name"]):
        return True
    return False


def _is_carry_refusal(outcome):
    return (
        outcome[0] == "err"
        and outcome[1] == "NotImplementedError"
        and outcome[2].startswith("qwen3_token_embedding C++ twin cannot carry ")
    )


def _matrix_id(case):
    kwargs, arch = case
    return ",".join(f"{k}={v!r:.40}" for k, v in kwargs.items()) + f"@{arch!r:.20}"


def test_matrix_is_large():
    assert len(_MATRIX) >= 300


@pytest.mark.parametrize("case", _MATRIX, ids=_matrix_id)
def test_matrix_direct_binding_equals_python(case):
    kwargs, arch = case
    fields = dataclasses.asdict(Qwen3TokenEmbeddingSpec()) | kwargs
    # The binding takes the raw values; asdict kept the defaults only.
    for channel in ("ll", "ir", "verify"):
        python = _python_outcome(kwargs, arch, channel)
        got = _native_outcome(fields, arch, channel)
        if _carry_gap(kwargs, arch, python):
            assert _is_carry_refusal(got), (python, got)
        else:
            assert got == python


@pytest.mark.parametrize("mode", ["cpp", "both"])
@pytest.mark.parametrize("case", _MATRIX, ids=_matrix_id)
def test_matrix_router_equals_python(case, mode):
    kwargs, arch = case
    python = _python_outcome(kwargs, arch, "pair")
    got = _routed_outcome(kwargs, arch, mode)
    if _carry_gap(kwargs, arch, python):
        assert _is_carry_refusal(got), (python, got)
    else:
        assert got == python


def test_matrix_gap_cases_are_few_and_listed():
    """Every case that differs from Python is one of the documented gap's."""
    gap = [
        case
        for case in _MATRIX
        if _carry_gap(case[0], case[1], _python_outcome(case[0], case[1]))
    ]
    assert 6 <= len(gap) <= 40, len(gap)
