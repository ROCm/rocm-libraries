# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The optional library binding must expose the same gfx942 dense kernel Python builds."""

import dataclasses
import importlib
from dataclasses import asdict

import pytest
from parity.attention_dense_gfx942_emit import (
    _CONFIGS,
    build_attention_dense,
    spec_for_index,
)
from rocke.core.ir_serialize import serialize
from rocke.core.lower_llvm import lower_kernel_to_llvm
from rocke.core.verify import verify
from rocke.helpers.spec import annotated_bool_fields
from rocke.tests.bool_flags import bool_flag_refusal
from rocke.tests.lanes import BUILD_VARIANT, cpp_engine_required, import_or_skip_until
from test_attention_dense_spec_vectors import (
    _gfx942_generated_cases,
    _gfx942_manual_cases,
    _gfx942_spec,
    _gfx942_verdicts,
    gfx942_python_view,
    split_gfx942_case,
)

# A run that requires the C++ engine fails, rather than skips, without the module.
if cpp_engine_required():
    native = importlib.import_module("rocke_library_engine")
else:
    native = import_or_skip_until("rocke_library_engine", BUILD_VARIANT)


@pytest.mark.parametrize("index", range(len(_CONFIGS)))
def test_binding_matches_python(index, monkeypatch):
    arch = "gfx942"
    monkeypatch.setenv("ROCKE_BACKEND", "python")
    spec = spec_for_index(index)
    fields = asdict(spec)
    kernel = build_attention_dense(spec, arch=arch)
    assert native.gfx942_attention_dense_serialize_ir(fields, arch) == serialize(kernel)
    assert native.gfx942_attention_dense_lower_llvm(
        fields, arch
    ) == lower_kernel_to_llvm(kernel, arch=arch)
    assert native.gfx942_attention_dense_verify(fields, arch) == [
        str(d) for d in verify(kernel)
    ]


@pytest.mark.parametrize(
    ("key", "value", "reason"),
    [
        ("batch", True, "batch must be an int"),
        ("lds_row_pad", False, "lds_row_pad must be an int"),
        ("pv_loop_order", False, "pv_loop_order must be a str"),
        ("unknown_knob", 1, "unexpected field"),
    ],
    ids=("bool-as-int", "bool-as-pad", "bool-as-str", "unknown-field"),
)
def test_binding_refuses_invalid_fields(key, value, reason):
    fields = asdict(spec_for_index(0))
    fields[key] = value
    with pytest.raises(TypeError, match=reason):
        native.gfx942_attention_dense_serialize_ir(fields, "gfx942")


_SPEC = spec_for_index(0)
_FLAGS, _OPTIONAL_FLAGS = annotated_bool_fields(type(_SPEC))


@pytest.mark.parametrize(
    ("flag", "bad"),
    [(flag, bad) for flag in _FLAGS for bad in ("false", 1, None)]
    + [(flag, bad) for flag in _OPTIONAL_FLAGS for bad in ("false", 1)],
)
def test_binding_refuses_a_non_bool_flag_like_python(flag, bad):
    """Every flag, ``ragged`` and the ``bool | None`` ones included: the binding
    refuses a non-bool with the ValueError and text the Python spec raises."""
    optional = flag in _OPTIONAL_FLAGS
    with pytest.raises(ValueError) as python_refusal:
        dataclasses.replace(_SPEC, **{flag: bad})
    assert str(python_refusal.value) == bool_flag_refusal(
        flag, bad, what=type(_SPEC).__name__, allow_none=optional
    )
    fields = asdict(_SPEC)
    fields[flag] = bad
    with pytest.raises(ValueError) as native_refusal:
        native.gfx942_attention_dense_serialize_ir(fields, "gfx942")
    assert str(native_refusal.value) == str(python_refusal.value)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("batch", 2**31),
        ("batch", -(2**31) - 1),
        ("seqlen_q", 10**100),
        ("block_size", 2**63),
    ],
    ids=("above-int32", "below-int32", "huge", "unused-field"),
)
def test_binding_refuses_an_int_outside_int32(key, value):
    fields = {**asdict(_SPEC), key: value}
    with pytest.raises(ValueError) as refusal:
        native.gfx942_attention_dense_serialize_ir(fields, "gfx942")
    assert str(refusal.value) == f"{key} must fit in int32, got {value}"


@pytest.mark.parametrize("entry", ["serialize_ir", "lower_llvm", "verify"])
def test_binding_refusal_keeps_the_full_reason(entry):
    """The native refusal is complete (the builder's own error is capped) for
    both __post_init__ and supports_attention_dense refusals."""
    from kernels.gfx942.attention_dense import supports_attention_dense

    overrides = {"ragged": True, "sliding_window": 128}
    with pytest.raises(ValueError) as python_refusal:
        dataclasses.replace(_SPEC, **overrides)
    fields = {**asdict(_SPEC), **overrides}
    with pytest.raises(ValueError) as native_refusal:
        getattr(native, f"gfx942_attention_dense_{entry}")(fields, "gfx942")
    assert str(native_refusal.value).endswith(str(python_refusal.value))

    sup_overrides = {"block_m": 128, "block_n": 96, "seqlen_q": 384, "seqlen_kv": 384}
    ok, py_reason = supports_attention_dense(
        dataclasses.replace(_SPEC, **sup_overrides), arch="gfx942"
    )
    assert not ok and len(py_reason) > 200
    with pytest.raises(ValueError) as native_sup_refusal:
        getattr(native, f"gfx942_attention_dense_{entry}")(
            {**asdict(_SPEC), **sup_overrides}, "gfx942"
        )
    assert str(native_sup_refusal.value) == py_reason


# The one place a native reason may differ from Python's, by design: the native
# reason buffer holds ROCKE_ATTENTION_DENSE_REASON_CAP - 1 = 511 bytes, so a
# longer Python reason arrives as its first 508 bytes followed by "...".
_NATIVE_REASON_BYTES = 511


def _native_reason_bytes(why):
    """The bytes the native side holds for Python's reason ``why``."""
    raw = why.encode("utf-8")
    if len(raw) > _NATIVE_REASON_BYTES:
        return raw[: _NATIVE_REASON_BYTES - 3] + b"..."
    return raw


def _assert_same_reason(native_text, python_text):
    assert native_text.encode("utf-8", "surrogateescape") == _native_reason_bytes(
        python_text
    )


def _live_cases():
    """(overrides, arch, drawn): every manual input, then every seeded draw."""
    out = []
    for i, raw in enumerate(_gfx942_manual_cases()):
        out.append(pytest.param(*split_gfx942_case(raw), False, id=f"manual{i}"))
    for i, raw in enumerate(_gfx942_generated_cases()):
        out.append(pytest.param(*split_gfx942_case(raw), True, id=f"seeded{i}"))
    return out


_LIVE = _live_cases()


@pytest.mark.parametrize(("overrides", "arch", "drawn"), _LIVE)
def test_binding_describe_matches_python(overrides, arch, drawn):
    """The native host view equals Python's, live in this run: verdicts and
    reasons, resolved knobs, geometry/LDS, the runtime field lists and the actual
    runtime kernarg values (shape, fast-division, strides). Every seeded draw is
    admitted by both engines."""
    spec = _gfx942_spec(overrides)
    want = gfx942_python_view(spec, arch)
    got = native.gfx942_attention_dense_describe(asdict(spec), arch)
    assert got.keys() == want.keys()
    for key in ("reason", "supports_reason", "runtime_args_reason"):
        if key in want:
            _assert_same_reason(got.pop(key), want.pop(key))
    if "runtime_args" in got:
        got["runtime_args"] = [list(pair) for pair in got["runtime_args"]]
    assert got == want
    if drawn:
        assert want["valid"] and want["supports"] and want["runtime_args_ok"]


def test_binding_describe_refuses_malformed_fields_like_the_build_entries():
    fields = {**asdict(_SPEC), "batch": True}
    with pytest.raises(TypeError, match="batch must be an int"):
        native.gfx942_attention_dense_describe(fields, "gfx942")
    with pytest.raises(TypeError, match="unexpected field"):
        native.gfx942_attention_dense_describe(
            {**asdict(_SPEC), "unknown_knob": 1}, "gfx942"
        )


def _unsupported_cases():
    out = []
    for param in _LIVE:
        overrides, arch, _ = param.values
        spec = _gfx942_spec(overrides)
        _, _, ok, why = _gfx942_verdicts(spec, arch)
        if not ok:
            out.append(pytest.param(spec, arch, why, id=param.id))
    return out


_UNSUPPORTED = _unsupported_cases()


@pytest.mark.parametrize(("spec", "arch", "why"), _UNSUPPORTED)
def test_binding_refusal_matches_python(spec, arch, why):
    """Every manual or seeded gfx942 case Python refuses, constructor refusals
    and support policy alike, is refused by the native build entry with the same
    text (see _native_reason_bytes for the one difference)."""
    with pytest.raises(ValueError) as refusal:
        native.gfx942_attention_dense_serialize_ir(asdict(spec), arch)
    assert str(refusal.value).encode(
        "utf-8", "surrogateescape"
    ) == _native_reason_bytes(why)


@pytest.mark.parametrize(
    "strides,available",
    [
        ((0, 0, 0), 64),
        ((0, 0, 0), 63),
        ((1 << 30, (1 << 30) - 128, 64), 1 << 31),
        ((1 << 30, (1 << 30) - 128, 65), (1 << 31) + 1),
        ((17, 9, 3), 93),
        ((17, 9, 3), 92),
    ],
)
def test_native_bias_reach_matches_python(strides, available):
    from kernels.common._attention_additive_bias import check_additive_bias_reach
    from rocke.tests.host_arrays import HostArray

    fields = {
        **asdict(spec_for_index(0)),
        "batch": 2,
        "num_query_heads": 2,
        "num_kv_heads": 1,
        "seqlen_q": 2,
        "seqlen_kv": 64,
    }
    last = sum(strides) + 63  # two elements in each of the three strided axes
    bias = HostArray((1,), "fp32", backed_elements=available)
    try:
        check_additive_bias_reach(bias, last)
        expected = True
    except (ValueError, NotImplementedError):
        expected = False
    ok, reason = native.gfx942_attention_dense_check_additive_bias_reach(
        fields, strides, available
    )
    assert ok == expected
    if not ok:
        assert ("i32" if last >= (1 << 31) else "backing storage") in reason
