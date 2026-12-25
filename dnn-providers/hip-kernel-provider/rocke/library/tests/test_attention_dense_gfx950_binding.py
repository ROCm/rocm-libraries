# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The optional library binding must expose the same kernel the Python spec builds."""

import dataclasses
import importlib
from dataclasses import asdict

import pytest
from parity.attention_dense_gfx950_emit import (
    _CONFIGS,
    build_attention_dense,
    spec_for_index,
)
from rocke.core.ir_serialize import serialize
from rocke.core.lower_llvm import lower_kernel_to_llvm
from rocke.core.verify import verify
from rocke.helpers.spec import annotated_bool_fields
from rocke.tests.bool_flags import bool_flag_refusal
from rocke.tests.lanes import BUILD_VARIANT, import_or_skip_until

native = import_or_skip_until("rocke_library_engine", BUILD_VARIANT)


@pytest.mark.parametrize("index", range(len(_CONFIGS)))
def test_binding_matches_python(index, monkeypatch):
    arch = "gfx950"
    monkeypatch.setenv("ROCKE_BACKEND", "python")
    spec = spec_for_index(index)
    fields = asdict(spec)  # Pass raw optional fields, not their resolved values.
    kernel = build_attention_dense(spec, arch=arch)
    assert native.gfx950_attention_dense_serialize_ir(fields, arch) == serialize(kernel)
    assert native.gfx950_attention_dense_lower_llvm(
        fields, arch
    ) == lower_kernel_to_llvm(kernel, arch=arch)
    assert native.gfx950_attention_dense_verify(fields, arch) == [
        str(d) for d in verify(kernel)
    ]


@pytest.mark.parametrize(
    ("key", "value", "reason"),
    [
        ("batch", True, "batch must be an int"),
        ("lazy_rescale_threshold", 8, "lazy_rescale_threshold must be a float"),
        ("pv_loop_order", False, "pv_loop_order must be a str"),
        ("unknown_knob", 1, "unexpected field"),
    ],
    ids=("bool-as-int", "int-as-float", "bool-as-str", "unknown-field"),
)
def test_binding_refuses_invalid_fields(key, value, reason):
    fields = asdict(spec_for_index(0))
    fields[key] = value
    with pytest.raises(TypeError, match=reason):
        native.gfx950_attention_dense_serialize_ir(fields, "gfx950")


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
    with pytest.raises(ValueError) as native_refusal:
        native.gfx950_attention_dense_serialize_ir(
            {**asdict(_SPEC), flag: bad}, "gfx950"
        )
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
        native.gfx950_attention_dense_serialize_ir(fields, "gfx950")
    assert str(refusal.value) == f"{key} must fit in int32, got {value}"


@pytest.mark.parametrize("entry", ["serialize_ir", "lower_llvm", "verify"])
def test_binding_refusal_keeps_the_full_reason(entry):
    """The native refusal is complete (the builder's own error is capped) for
    both __post_init__ and supports_attention_dense refusals."""
    from kernels.gfx950.attention_dense import supports_attention_dense

    overrides = {"ragged": True, "sliding_window": 128}
    with pytest.raises(ValueError) as python_refusal:
        dataclasses.replace(_SPEC, **overrides)
    fields = {**asdict(_SPEC), **overrides}
    with pytest.raises(ValueError) as native_refusal:
        getattr(native, f"gfx950_attention_dense_{entry}")(fields, "gfx950")
    assert str(native_refusal.value).endswith(str(python_refusal.value))

    sup_overrides = {"block_m": 128, "block_n": 96, "seqlen_q": 384, "seqlen_kv": 384}
    ok, py_reason = supports_attention_dense(
        dataclasses.replace(_SPEC, **sup_overrides), arch="gfx950"
    )
    assert not ok and len(py_reason) > 200
    with pytest.raises(ValueError) as native_sup_refusal:
        getattr(native, f"gfx950_attention_dense_{entry}")(
            {**asdict(_SPEC), **sup_overrides}, "gfx950"
        )
    assert str(native_sup_refusal.value) == py_reason


@pytest.mark.parametrize("arch", ["gfx942", "gfx950"])
def test_paged_launch_native_matches_python(arch):
    from kernels.common._attention_dense_paged import validate_paged_launch
    from ._dense_paged_stand_ins import dense_arch_spec_class, int32_table, paged_cache

    module = importlib.import_module(f"kernels.{arch}.attention_dense")
    spec = dense_arch_spec_class(module)(
        batch=1,
        seqlen_q=256,
        seqlen_kv=256,
        num_query_heads=4,
        num_kv_heads=2,
        head_size=128,
        causal=True,
        dtype="fp16",
        block_n=64,
        paged=True,
        block_size=64,
        num_kv_blocks=8,
    )
    check = getattr(native, f"{arch}_attention_dense_validate_paged_launch")
    fields = asdict(spec)
    k = paged_cache((8, 64, 2, 128))
    v = paged_cache((8, 64, 2, 128))
    table = int32_table([[0, 1, 2, 7, 99]])  # unused, poisoned padding
    lengths = int32_table([256])
    from rocke.tests.host_arrays import HostArray

    for bad_k, bad_v, pages, lens in (
        (k, paged_cache((8, 64, 1, 128)), table, lengths),
        (k, v, int32_table([[0, 1, 2, -1]]), lengths),
        (k, v, table, int32_table([257])),
        (k, v, table, int32_table([255])),
        (k, v, table, int32_table([256], inner_stride=2)),
        (k, v, int32_table([[0, 1, 2, 7]], dtype="i64", inner_stride=2), lengths),
        (k, v, table, int32_table([256], device=1)),
        (k, v, table, int32_table([256], device=None)),
        (k, paged_cache((8, 64, 2, 128), device=None), table, lengths),
        (k, v, int32_table([[0, 1, 2, 7]], device=1, inner_stride=2), lengths),
        # Oversized (> int32) extents must raise Python's ValueError, not a pybind cast RuntimeError.
        (HostArray((1 << 31, 64, 2, 128), "fp16"), v, table, lengths),
        (k, v, HostArray((1, 1 << 31), "i32"), lengths),
        (k, v, HostArray((2, 1 << 31), "i32"), lengths),
        (k, v, table, HostArray((1 << 31,), "i32")),
        # Wrong-rank arrays follow Python's exact check order and shape error text.
        (HostArray((8, 64, 2), "fp16"), v, table, lengths),
        (k, HostArray((8, 64, 2, 128, 1), "fp16"), table, lengths),
        (k, v, HostArray((1,), "i32"), lengths),
        (k, v, table, HostArray((1, 1), "i32")),
        # Earlier block_tables fault still beats a wrong-rank K cache (Python order).
        (
            HostArray((8, 64, 2), "fp16"),
            v,
            int32_table([[0, 1, 2, 7]], dtype="i64"),
            lengths,
        ),
    ):
        with pytest.raises(ValueError) as python_error:
            validate_paged_launch(spec, bad_k, bad_v, pages, lens, True)
        with pytest.raises(ValueError) as native_error:
            check(fields, arch, bad_k, bad_v, pages, lens, True)
        assert str(native_error.value) == str(python_error.value)
    # Embedded NUL in arch matches _describe and _serialize_ir.
    with pytest.raises(ValueError, match="arch contains an embedded NUL"):
        check(fields, f"{arch}\x00x", k, v, table, lengths, True)
    # Contents validation ignores unused page ids, and is opt-out for trusted lengths.
    check(fields, arch, k, v, table, lengths, True)
    check(fields, arch, k, v, table, int32_table([255]), False)


def _refusal_bytes(call):
    """The exact ValueError a native entry raises, and its message as raw bytes."""
    with pytest.raises(ValueError) as refusal:
        call()
    assert type(refusal.value) is ValueError  # not a UnicodeDecodeError subclass
    return refusal.value.args[0].encode("utf-8", "surrogateescape")


@pytest.mark.parametrize("arch", ["gfx942", "gfx950"])
@pytest.mark.parametrize("start", [505, 506, 507])
@pytest.mark.parametrize(
    "entry", ["serialize_ir", "lower_llvm", "verify", "validate_paged_launch"]
)
def test_binding_refusal_cut_mid_codepoint_keeps_the_bytes(arch, start, entry):
    """The native buffer ends with '...' after 508 message bytes. Cutting a
    four-byte character starting at 505, 506 or 507 must still raise ValueError
    and preserve the undecodable bytes with surrogateescape."""
    from ._dense_paged_stand_ins import dense_arch_spec_class

    module = importlib.import_module(f"kernels.{arch}.attention_dense")
    fields = asdict(
        dense_arch_spec_class(module)(
            batch=1,
            seqlen_q=256,
            seqlen_kv=256,
            num_query_heads=4,
            num_kv_heads=2,
            head_size=128,
            causal=True,
            dtype="fp16",
            block_n=64,
        )
    )
    native_entry = getattr(native, f"{arch}_attention_dense_{entry}")

    def call(value):
        spec = {**fields, "pv_loop_order": value}
        if entry == "validate_paged_launch":
            return lambda: native_entry(spec, arch, None, None, None, None, True)
        return lambda: native_entry(spec, arch)

    # Both families quote the bad value with its repr after a fixed prefix.
    short = _refusal_bytes(call(""))
    assert short.endswith(b"got ''")
    prefix = short[: -len(b"''")]
    value = "a" * (start - len(prefix) - 1) + "\U00010348" + "tail" * 40
    full = prefix + repr(value).encode()
    assert full[start : start + 4] == "\U00010348".encode()

    raw = _refusal_bytes(call(value))
    assert raw == full[:508] + b"..."
    with pytest.raises(UnicodeDecodeError):
        raw.decode()
