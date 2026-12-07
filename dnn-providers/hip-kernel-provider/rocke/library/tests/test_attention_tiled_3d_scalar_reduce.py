# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Scalarized split-KV reduce (``use_scalar_reduce``) of the gfx950 3D reduce kernel."""

from __future__ import annotations

import dataclasses
import re
import tempfile
from pathlib import Path

import numpy as np
import pytest
from rocke.core.lower_llvm import lower_kernel_to_llvm
from rocke.tests.bool_flags import bool_flag_refusal
from rocke.tests.comgr import compile_kernel_or_skip
from rocke.tests.lanes import BUILD_VARIANT, import_or_skip_until, skip_until

from kernels.common.attention_split_kv_reduce import split_kv_reduce_lds_bytes
from kernels.gfx950.attention_tiled_3d import (
    UnifiedAttention3DTiledSpec,
    UnifiedAttentionReduceTiledSpec,
    build_unified_attention_3d_tiled,
    build_unified_attention_reduce_tiled,
)


def _reduce_spec(
    *,
    head_size: int = 128,
    num_query_heads: int = 32,
    num_kv_heads: int = 8,
    dtype: str = "bf16",
    num_segments: int = 16,
    waves_per_eu: int | None = None,
    emit_lse: bool = False,
    use_scalar_reduce: bool = False,
) -> UnifiedAttentionReduceTiledSpec:
    return UnifiedAttentionReduceTiledSpec(
        head_size=head_size,
        num_query_heads=num_query_heads,
        num_kv_heads=num_kv_heads,
        dtype=dtype,
        num_segments=num_segments,
        waves_per_eu=waves_per_eu,
        emit_lse=emit_lse,
        use_scalar_reduce=use_scalar_reduce,
    )


def _analyze_compiled(kernel, arch: str = "gfx950"):
    art = compile_kernel_or_skip(kernel, arch=arch)
    from rocke.analysis.isa import analyze_hsaco

    with tempfile.NamedTemporaryFile(suffix=".hsaco") as fh:
        fh.write(bytes(art.hsaco))
        fh.flush()
        try:
            analysis = analyze_hsaco(Path(fh.name), keep_text=True)
        except FileNotFoundError as exc:  # pragma: no cover - no llvm-objdump
            skip_until(
                BUILD_VARIANT, reason=f"HSACO introspection tool unavailable: {exc}"
            )
        except RuntimeError as exc:  # pragma: no cover
            pytest.skip(f"HSACO introspection tool unavailable: {exc}")
    if analysis.resources.lds_bytes is None:  # pragma: no cover - metadata drift
        pytest.skip("could not parse group_segment_fixed_size from HSACO")
    return analysis


def test_use_scalar_reduce_is_keyword_only_and_default_off():
    fields = {f.name: f for f in dataclasses.fields(UnifiedAttentionReduceTiledSpec)}
    flag = fields["use_scalar_reduce"]
    assert flag.kw_only is True
    assert flag.default is False

    default_spec = UnifiedAttentionReduceTiledSpec(
        head_size=128,
        num_query_heads=32,
        num_kv_heads=8,
        dtype="bf16",
        num_segments=16,
    )
    explicit_off = _reduce_spec(use_scalar_reduce=False)
    assert default_spec == explicit_off
    assert "sred" not in default_spec.kernel_name()

    default_ir = lower_kernel_to_llvm(
        build_unified_attention_reduce_tiled(default_spec, arch="gfx950"),
        arch="gfx950",
    )
    explicit_off_ir = lower_kernel_to_llvm(
        build_unified_attention_reduce_tiled(explicit_off, arch="gfx950"),
        arch="gfx950",
    )
    assert default_ir == explicit_off_ir
    assert "@smem_pool." in default_ir
    assert "s.barrier" in default_ir


@pytest.mark.parametrize("bad", ["false", 0, 1, None, np.bool_(True)])
def test_use_scalar_reduce_rejects_non_bool(bad):
    with pytest.raises(ValueError) as refusal:
        _reduce_spec(use_scalar_reduce=bad)  # type: ignore[arg-type]
    assert str(refusal.value) == bool_flag_refusal(
        "use_scalar_reduce", bad, what="UnifiedAttentionReduceTiledSpec"
    )


@pytest.mark.parametrize("emit_lse", [False, True])
def test_kernel_name_suffix_only_when_on(emit_lse):
    off = _reduce_spec(emit_lse=emit_lse, use_scalar_reduce=False)
    on = _reduce_spec(emit_lse=emit_lse, use_scalar_reduce=True)
    assert on.kernel_name() == off.kernel_name() + "_sred"


@pytest.mark.parametrize(
    "head_size, num_segments, dtype, emit_lse, expect_chunked",
    [
        (64, 64, "bf16", False, False),
        (128, 1, "bf16", False, False),
        (128, 16, "bf16", False, False),
        (128, 16, "bf16", True, False),
        (128, 64, "fp16", False, False),
        (192, 64, "bf16", False, True),
        (256, 16, "bf16", False, False),
        (256, 64, "bf16", False, True),
    ],
)
def test_scalar_reduce_ir_readlane_path_drops_lds_and_barrier(
    head_size, num_segments, dtype, emit_lse, expect_chunked
):
    off_spec = _reduce_spec(
        head_size=head_size,
        num_segments=num_segments,
        dtype=dtype,
        emit_lse=emit_lse,
        use_scalar_reduce=False,
    )
    on_spec = _reduce_spec(
        head_size=head_size,
        num_segments=num_segments,
        dtype=dtype,
        emit_lse=emit_lse,
        use_scalar_reduce=True,
    )
    off_ir = lower_kernel_to_llvm(
        build_unified_attention_reduce_tiled(off_spec, arch="gfx950"),
        arch="gfx950",
    )
    on_ir = lower_kernel_to_llvm(
        build_unified_attention_reduce_tiled(on_spec, arch="gfx950"),
        arch="gfx950",
    )
    assert "@smem_pool." in off_ir
    assert "@smem_pool." not in on_ir
    assert "s.barrier" not in on_ir
    assert "llvm.amdgcn.readlane" in on_ir
    assert "raw.ptr.buffer.load" in on_ir
    if emit_lse:
        assert "lse_ptr" in on_ir
    if expect_chunked:
        assert "%s_acc0" in on_ir and "%s_acc1" in on_ir
    else:
        assert "%s_acc" in on_ir and "%s_acc1" not in on_ir


@pytest.mark.parametrize("head_size", [128, 256])
def test_scalar_reduce_ir_over_64_segments_keeps_lds_fallback(head_size):
    spec = _reduce_spec(head_size=head_size, num_segments=128, use_scalar_reduce=True)
    ir = lower_kernel_to_llvm(
        build_unified_attention_reduce_tiled(spec, arch="gfx950"),
        arch="gfx950",
    )
    assert "@smem_pool." in ir
    assert "s.barrier" in ir
    assert "llvm.amdgcn.readfirstlane" in ir
    assert "raw.ptr.buffer.load" in ir
    if head_size == 256:
        assert "%s_acc0" in ir and "%s_acc1" in ir


@pytest.mark.parametrize(
    "head_size, num_segments",
    [(64, 64), (128, 16), (192, 64), (256, 64), (128, 128)],
)
def test_scalar_reduce_ir_buffer_rsrc_span_matches_slice_bytes(head_size, num_segments):
    """Pin the hardware buffer_rsrc num_records span to NUM_SEG * HD * 4 bytes."""
    spec = _reduce_spec(
        head_size=head_size, num_segments=num_segments, use_scalar_reduce=True
    )
    ir = lower_kernel_to_llvm(
        build_unified_attention_reduce_tiled(spec, arch="gfx950"),
        arch="gfx950",
    )
    expected_bytes = num_segments * head_size * 4
    assert f"i32 {expected_bytes}" in ir


@pytest.mark.parametrize(
    "head_size, num_segments",
    [
        (64, 64),
        (128, 16),
        (128, 64),
        (192, 32),
        (192, 64),
        (256, 16),
        (256, 32),
        (256, 64),
    ],
)
def test_scalar_reduce_compiled_hsaco_uses_zero_lds_and_stays_unrolled(
    head_size, num_segments
):
    """Verify compiled gfx950 HSACO allocates 0 B LDS, 0 scratch, and 0 conditional
    branches (fully unrolled Pass 3) across the num_segments <= 64 matrix.

    Blind spot: exercises the locally loaded comgr compiler flavor only, and skips
    when comgr or llvm-objdump is unavailable on PATH (recorded in pending_lanes.py).
    """
    off = _analyze_compiled(
        build_unified_attention_reduce_tiled(
            _reduce_spec(
                head_size=head_size,
                num_segments=num_segments,
                use_scalar_reduce=False,
            ),
            arch="gfx950",
        )
    )
    on = _analyze_compiled(
        build_unified_attention_reduce_tiled(
            _reduce_spec(
                head_size=head_size,
                num_segments=num_segments,
                use_scalar_reduce=True,
            ),
            arch="gfx950",
        )
    )
    assert off.resources.lds_bytes == split_kv_reduce_lds_bytes(num_segments)
    assert on.resources.lds_bytes == 0
    assert on.resources.scratch_bytes == 0
    assert on.isa.ds_read == 0
    assert on.isa.ds_write == 0
    assert on.objdump_text, "expected non-empty disassembly from analyze_hsaco"
    assert len(re.findall(r"\bs_cbranch_", on.objdump_text)) == 0


@pytest.mark.parametrize("head_size", [128, 256])
def test_scalar_reduce_compiled_hsaco_over_64_segments_uses_lds(head_size):
    on = _analyze_compiled(
        build_unified_attention_reduce_tiled(
            _reduce_spec(head_size=head_size, num_segments=128, use_scalar_reduce=True),
            arch="gfx950",
        )
    )
    assert on.resources.lds_bytes == split_kv_reduce_lds_bytes(128)
    assert on.resources.scratch_bytes == 0


@pytest.mark.parametrize(
    "head_size, num_segments, dtype, emit_lse",
    [
        (128, 16, "bf16", False),
        (128, 16, "bf16", True),
        (192, 64, "bf16", False),
        (256, 64, "bf16", False),
        (128, 128, "fp16", False),
    ],
)
def test_native_builder_matches_python(head_size, num_segments, dtype, emit_lse):
    engine = import_or_skip_until("rocke_engine", BUILD_VARIANT)
    seg_spec = UnifiedAttention3DTiledSpec(
        head_size=head_size,
        block_size=16,
        num_query_heads=32,
        num_kv_heads=8,
        dtype=dtype,
        use_sinks=False,
        sliding_window=0,
        has_softcap=False,
        num_segments=num_segments,
    )
    red_spec = _reduce_spec(
        head_size=head_size,
        num_query_heads=32,
        num_kv_heads=8,
        dtype=dtype,
        num_segments=num_segments,
        emit_lse=emit_lse,
        use_scalar_reduce=True,
    )
    expected = lower_kernel_to_llvm(
        build_unified_attention_3d_tiled(seg_spec, arch="gfx950"), arch="gfx950"
    ) + lower_kernel_to_llvm(
        build_unified_attention_reduce_tiled(red_spec, arch="gfx950"), arch="gfx950"
    )
    fields = {
        **dataclasses.asdict(seg_spec),
        "reduce_emit_lse": emit_lse,
        "reduce_use_scalar_reduce": True,
    }
    actual = engine.gfx950_attention_tiled_3d_lower_llvm(fields, "gfx950")
    assert actual == expected


def _decode_request(arch: str = "gfx950", **overrides):
    from dispatch.attention import AttentionRequest

    fields = dict(
        batch=4,
        nhead_q=32,
        nhead_k=8,
        seqlen_q=1,
        seqlen_k=4096,
        hdim_q=128,
        hdim_v=128,
        arch=arch,
        mask_type=2,
        dtype="bf16",
    )
    fields.update(overrides)
    return AttentionRequest(**fields)


def test_dispatch_axes_enumerate_use_scalar_reduce_on_gfx950_only():
    from dispatch.attention.axes import axis_knob_names, tuning_axes

    assert "use_scalar_reduce" in axis_knob_names(tuning_axes("gfx950", "3d"))
    assert "use_scalar_reduce" not in axis_knob_names(tuning_axes("gfx942", "3d"))
    assert "use_scalar_reduce" not in axis_knob_names(tuning_axes("gfx950", "2d"))


@pytest.mark.parametrize("level", ["production", "full"])
def test_unified_space_sweeps_scalar_reduce_and_keeps_default_off(level):
    from dispatch.attention import (
        attention_candidates,
        attention_sweep_space,
        attention_tuning_spec,
    )

    spec_id = "gfx950_u3d_splitkv_seg16_t1xb"
    req = _decode_request("gfx950")
    default = attention_tuning_spec(req, spec_id)
    assert default.reduce_spec.use_scalar_reduce is False

    candidate = next(c for c in attention_candidates() if c.spec_id == spec_id)
    pinned_req = dataclasses.replace(
        req, algorithm=candidate.algorithm, spec_id=spec_id
    )
    swept = tuple(attention_sweep_space(pinned_req, sweep_level=level, tuning_sample=0))
    values = {s.reduce_spec.use_scalar_reduce for s in swept}
    assert values == {False, True}
    assert any(
        s.reduce_spec.use_scalar_reduce
        and dict(s.knobs).get("use_scalar_reduce") is True
        for s in swept
    )


def test_tuning_spec_with_knobs_routes_and_replays_use_scalar_reduce():
    from dispatch.attention import (
        attention_tuning_spec,
        dispatch_attention,
        tuning_spec_with_knobs,
    )

    spec_id = "gfx950_u3d_splitkv_seg16_t1xb"
    req = _decode_request("gfx950")
    default = attention_tuning_spec(req, spec_id)
    default_knobs = dict(default.knobs)

    # Default-off knob canonicalizes back to the default spec without recording it.
    explicit_off = tuning_spec_with_knobs(
        req, spec_id, {**default_knobs, "use_scalar_reduce": False}
    )
    assert explicit_off == default
    assert "use_scalar_reduce" not in dict(explicit_off.knobs)

    # Knob-on routes into reduce_spec without altering kernel_spec.
    on = tuning_spec_with_knobs(
        req, spec_id, {**default_knobs, "use_scalar_reduce": True}
    )
    assert on.kernel_spec == default.kernel_spec
    assert on.reduce_spec.use_scalar_reduce is True
    assert on.reduce_spec.kernel_name() == default.reduce_spec.kernel_name() + "_sred"
    assert dict(on.knobs).get("use_scalar_reduce") is True
    assert on.tuning_id != default.tuning_id
    assert on.config_key != default.config_key
    assert on.cache_key() != default.cache_key()
    # Validated replay: with knobs, by production bare id, and through dispatch_attention.
    assert attention_tuning_spec(req, spec_id, on.tuning_id, knobs=dict(on.knobs)) == on
    assert attention_tuning_spec(req, spec_id, on.tuning_id) == on
    dispatched = dispatch_attention(
        dataclasses.replace(
            req,
            algorithm="unified_tuning",
            spec_id=spec_id,
            tuning_id=on.tuning_id,
            tuning_knobs=on.knobs,
        )
    )
    assert dispatched.spec == on

    # Mismatched knobs against the recorded id must be refused.
    with pytest.raises(ValueError, match="canonicalize to"):
        attention_tuning_spec(
            req, spec_id, on.tuning_id, knobs={"use_scalar_reduce": False}
        )

    # Building the replayed spec emits the zero-LDS scalarized reduce IR.
    _seg_k, red_k = on.build()
    red_ir = lower_kernel_to_llvm(red_k, arch="gfx950")
    assert red_k.name.endswith("_sred")
    assert "@smem_pool." not in red_ir
    assert "llvm.amdgcn.readlane" in red_ir


def test_gfx942_3d_refuses_use_scalar_reduce_knob():
    from dispatch.attention import tuning_spec_with_knobs
    from dispatch.attention.common import attention_problem
    from dispatch.attention.tuning_specs import (
        ExplicitAttention3DConfig,
        make_explicit_attention_3d_specs,
    )

    req = _decode_request("gfx942")
    with pytest.raises(ValueError, match="not tunable"):
        tuning_spec_with_knobs(
            req, "gfx942_u3d_splitkv_seg16_t1xb", {"use_scalar_reduce": True}
        )
    with pytest.raises(ValueError, match="gfx950-only"):
        make_explicit_attention_3d_specs(
            attention_problem(req),
            ExplicitAttention3DConfig(
                num_segments=16, knobs=(("use_scalar_reduce", True),)
            ),
            arch="gfx942",
        )
