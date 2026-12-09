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
from rocke.tests.gpu import current_device_arch_in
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
    [(128, 16), (256, 64), (128, 128)],
)
def test_scalar_reduce_ir_widens_slice_index_to_i64_before_mul_add(
    head_size, num_segments
):
    """Widen q_token, num_query_heads, and q_head to i64 before mul/add so
    segm_output/output slice offsets cannot overflow i32 at large total_q * num_qh."""
    spec = _reduce_spec(
        head_size=head_size, num_segments=num_segments, use_scalar_reduce=True
    )
    ir = lower_kernel_to_llvm(
        build_unified_attention_reduce_tiled(spec, arch="gfx950"),
        arch="gfx950",
    )
    bid_x = re.search(r"(%\w+)\s*=\s*call i32 @llvm\.amdgcn\.workgroup\.id\.x\(\)", ir)
    bid_y = re.search(r"(%\w+)\s*=\s*call i32 @llvm\.amdgcn\.workgroup\.id\.y\(\)", ir)
    assert bid_x and bid_y
    q_token, q_head = bid_x.group(1), bid_y.group(1)

    qt64 = re.search(rf"(%\w+)\s*=\s*zext i32 {re.escape(q_token)} to i64\b", ir)
    qh_n64 = re.search(r"(%\w+)\s*=\s*zext i32 %num_query_heads to i64\b", ir)
    qhead64 = re.search(rf"(%\w+)\s*=\s*zext i32 {re.escape(q_head)} to i64\b", ir)
    assert qt64 and qh_n64 and qhead64

    row64 = re.search(
        rf"(%\w+)\s*=\s*mul(?:\s+\w+)*\s+i64\s+{re.escape(qt64.group(1))},\s*{re.escape(qh_n64.group(1))}\b",
        ir,
    )
    assert row64
    slice64 = re.search(
        rf"(%\w+)\s*=\s*add(?:\s+\w+)*\s+i64\s+{re.escape(row64.group(1))},\s*{re.escape(qhead64.group(1))}\b",
        ir,
    )
    assert slice64
    seg_bytes = num_segments * head_size * 4
    out_bytes = head_size * 2
    assert re.search(
        rf"mul(?:\s+\w+)*\s+i64\s+{re.escape(slice64.group(1))},\s*{seg_bytes}\b", ir
    )
    assert re.search(
        rf"mul(?:\s+\w+)*\s+i64\s+{re.escape(slice64.group(1))},\s*{out_bytes}\b", ir
    )
    assert not re.search(
        rf"mul(?:\s+\w+)*\s+i32\s+{re.escape(q_token)},\s*%num_query_heads\b", ir
    )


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


@pytest.mark.parametrize(
    "level, expect_scalar_reduce",
    [("production", False), ("full", True)],
)
def test_unified_space_sweeps_scalar_reduce_and_keeps_default_off(
    level, expect_scalar_reduce
):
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
    if expect_scalar_reduce:
        assert values == {False, True}
        assert any(
            s.reduce_spec.use_scalar_reduce
            and dict(s.knobs).get("use_scalar_reduce") is True
            for s in swept
        )
    else:
        assert values == {False}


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
    # Validated replay: with knobs and through dispatch_attention; bare id without
    # knobs is refused because use_scalar_reduce is a full-space knob (not in
    # production stacks).
    assert attention_tuning_spec(req, spec_id, on.tuning_id, knobs=dict(on.knobs)) == on
    with pytest.raises(ValueError, match="full-space id"):
        attention_tuning_spec(req, spec_id, on.tuning_id)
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


def test_unified_space_gates_use_scalar_reduce_to_num_segments_le_64():
    from dispatch.attention import (
        attention_candidates,
        attention_sweep_space,
        attention_tuning_spec,
        tuning_spec_with_knobs,
    )
    from dispatch.attention.common import attention_problem
    from kernels.common.attention_unified import _num_segments

    req = _decode_request("gfx950")

    # Boundary seg64 stays admitted in full sweep and explicit knob pinning.
    seg64_id = "gfx950_u3d_splitkv_seg64_t1xb"
    cand64 = next(c for c in attention_candidates() if c.spec_id == seg64_id)
    swept64 = tuple(
        attention_sweep_space(
            dataclasses.replace(req, algorithm=cand64.algorithm, spec_id=seg64_id),
            sweep_level="full",
            tuning_sample=0,
        )
    )
    assert {s.reduce_spec.use_scalar_reduce for s in swept64} == {False, True}
    pinned64 = tuning_spec_with_knobs(req, seg64_id, {"use_scalar_reduce": True})
    assert pinned64.reduce_spec.use_scalar_reduce is True

    # Fixed seg128 excludes use_scalar_reduce from full sweep and refuses True,
    # while explicit False canonicalizes cleanly to default.
    seg128_id = "gfx950_u3d_splitkv_seg128_t1xb"
    cand128 = next(c for c in attention_candidates() if c.spec_id == seg128_id)
    swept128 = tuple(
        attention_sweep_space(
            dataclasses.replace(req, algorithm=cand128.algorithm, spec_id=seg128_id),
            sweep_level="full",
            tuning_sample=0,
        )
    )
    assert swept128
    assert {s.reduce_spec.use_scalar_reduce for s in swept128} == {False}
    with pytest.raises(ValueError, match="num_segments <= 64"):
        tuning_spec_with_knobs(req, seg128_id, {"use_scalar_reduce": True})
    default128 = attention_tuning_spec(req, seg128_id)
    assert (
        tuning_spec_with_knobs(
            req, seg128_id, {**dict(default128.knobs), "use_scalar_reduce": False}
        )
        == default128
    )

    # Auto-segment variant resolving to 128 segments is gated identically.
    auto_id = "gfx950_u3d_splitkv_segauto_t1xb"
    cand_auto = next(c for c in attention_candidates() if c.spec_id == auto_id)
    req_auto128 = _decode_request(
        "gfx950",
        batch=1,
        nhead_q=32,
        nhead_k=4,
        seqlen_q=1,
        seqlen_k=65536,
        num_cus=256,
    )
    assert _num_segments(attention_problem(req_auto128), "gfx950") == 128
    swept_auto128 = tuple(
        attention_sweep_space(
            dataclasses.replace(
                req_auto128, algorithm=cand_auto.algorithm, spec_id=auto_id
            ),
            sweep_level="full",
            tuning_sample=0,
        )
    )
    assert swept_auto128
    assert {s.reduce_spec.use_scalar_reduce for s in swept_auto128} == {False}
    with pytest.raises(ValueError, match="num_segments <= 64"):
        tuning_spec_with_knobs(req_auto128, auto_id, {"use_scalar_reduce": True})


@pytest.mark.parametrize(
    "head_size, num_segments",
    [
        (128, 1),
        (128, 16),
        (128, 64),
        (192, 64),
        (256, 64),
        (128, 128),
    ],
)
def test_scalar_reduce_ir_byte_offsets_match_default(head_size, num_segments):
    """Evaluate emitted Pass 3 IR address expressions for ``use_scalar_reduce``
    vs default and prove every ``segm_output`` load and ``output`` store lands
    at the identical byte offset, with power-of-two ``page_segs`` and in-range
    12-bit ``voff`` across D=128/192/256 and seg=1..128."""
    off_k = build_unified_attention_reduce_tiled(
        _reduce_spec(
            head_size=head_size, num_segments=num_segments, use_scalar_reduce=False
        ),
        arch="gfx950",
    )
    on_k = build_unified_attention_reduce_tiled(
        _reduce_spec(
            head_size=head_size, num_segments=num_segments, use_scalar_reduce=True
        ),
        arch="gfx950",
    )

    def _walk(region):
        for op in region.ops:
            yield op
            for inner in op.regions:
                yield from _walk(inner)

    def _eval_int(val, env):
        if id(val) in env:
            return env[id(val)]
        if val.name in env:
            return env[val.name]
        op = val.op
        if op is None:
            raise AssertionError(f"unbound IR parameter {val.name}")
        name = op.name
        if name == "arith.constant":
            res = int(op.attrs["value"])
        elif name == "gpu.thread_id":
            res = env["tid"]
        elif name == "gpu.block_id":
            res = env[f"bid_{op.attrs['axis']}"]
        elif name == "arith.zext":
            res = _eval_int(op.operands[0], env)
        elif name == "arith.add":
            res = _eval_int(op.operands[0], env) + _eval_int(op.operands[1], env)
        elif name == "arith.mul":
            res = _eval_int(op.operands[0], env) * _eval_int(op.operands[1], env)
        elif name == "arith.div":
            res = _eval_int(op.operands[0], env) // _eval_int(op.operands[1], env)
        elif name == "arith.mod":
            res = _eval_int(op.operands[0], env) % _eval_int(op.operands[1], env)
        else:
            raise AssertionError(f"unexpected IR op in reduce address chain: {name}")
        env[id(val)] = res
        return res

    # Verify power-of-two page_segs divisor in the emitted scalar-reduce IR.
    div_consts = {
        int(op.operands[1].op.attrs["value"])
        for op in _walk(on_k.body)
        if op.name == "arith.div"
        and op.operands[1].op is not None
        and op.operands[1].op.name == "arith.constant"
    }
    assert div_consts, "expected page_segs div in scalar-reduce IR"
    for page_segs in div_consts:
        assert page_segs >= 1 and (page_segs & (page_segs - 1)) == 0
    (page_segs,) = div_consts

    off_seg_loads = [
        op
        for op in _walk(off_k.body)
        if op.name == "memref.global_load_typed"
        and op.operands[0].name == "%segm_output_ptr"
    ]
    on_seg_loads = [op for op in _walk(on_k.body) if op.name == "tile.buffer_load"]
    assert len(on_seg_loads) == len(off_seg_loads) == head_size // 64

    off_out_stores = [
        op
        for op in _walk(off_k.body)
        if op.name == "memref.global_store_typed"
        and op.operands[0].name == "%output_ptr"
    ]
    on_out_stores = [
        op
        for op in _walk(on_k.body)
        if op.name == "memref.global_store_typed"
        and op.operands[0].op is not None
        and op.operands[0].op.name == "tile.global_ptr_add"
        and op.operands[0].op.operands[0].name == "%output_ptr"
    ]
    assert len(on_out_stores) == len(off_out_stores) == head_size // 64

    seg_samples = sorted(
        {
            s
            for s in (0, 1, page_segs - 1, page_segs, page_segs + 1, num_segments - 1)
            if 0 <= s < num_segments
        }
    )
    for q_token, q_head, num_qh in ((0, 0, 32), (3, 17, 32), (7, 23, 24)):
        for tid in (0, 1, 31, 63):
            for sv in seg_samples:
                off_env = {
                    "%num_query_heads": num_qh,
                    "tid": tid,
                    "bid_x": q_token,
                    "bid_y": q_head,
                }
                on_env = dict(off_env)
                for op in _walk(off_k.body):
                    if op.name == "scf.for":
                        off_env[op.attrs["iv"]] = sv
                for op in _walk(on_k.body):
                    if op.name == "scf.for":
                        on_env[op.attrs["iv"]] = sv

                off_load_bytes = [
                    _eval_int(ld.operands[1], off_env) * 4 for ld in off_seg_loads
                ]
                on_load_bytes = []
                for ld in on_seg_loads:
                    rsrc_op = ld.operands[0].op
                    assert rsrc_op is not None and rsrc_op.name == "tile.buffer_rsrc"
                    ptr_op = rsrc_op.operands[0].op
                    assert ptr_op is not None and ptr_op.name == "tile.global_ptr_add"
                    assert ptr_op.operands[0].name == "%segm_output_ptr"
                    base_b = _eval_int(ptr_op.operands[1], on_env)
                    voff_b = _eval_int(ld.operands[1], on_env)
                    soff_b = _eval_int(ld.operands[2], on_env)
                    assert 0 <= voff_b < 4096
                    on_load_bytes.append(base_b + soff_b + voff_b)
                assert on_load_bytes == off_load_bytes

            off_store_bytes = [
                _eval_int(st.operands[1], off_env) * 2 for st in off_out_stores
            ]
            on_store_bytes = [
                _eval_int(st.operands[0].op.operands[1], on_env)
                + _eval_int(st.operands[1], on_env) * 2
                for st in on_out_stores
            ]
            assert on_store_bytes == off_store_bytes


# --------------------------------------------------------------------------- GPU


def _reduce_reference_fp32(
    segm_output: np.ndarray,
    segm_max: np.ndarray,
    segm_expsum: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """FP32 reference for ``build_unified_attention_reduce_tiled`` (computed in FP64)."""
    active = segm_expsum > 0.0
    ms = np.where(active, segm_max, -np.inf).astype(np.float64)
    overall_max = np.max(ms, axis=-1, keepdims=True)
    with np.errstate(invalid="ignore"):
        factor = np.where(ms > -np.inf, np.exp2(ms - overall_max), 0.0)
    overall_expsum = np.sum(segm_expsum.astype(np.float64) * factor, axis=-1)
    acc = np.sum(segm_output.astype(np.float64) * factor[..., None], axis=-2)
    has_mass = overall_expsum > 0.0
    safe_den = np.where(has_mass, overall_expsum, 1.0)
    out = np.where(has_mass[..., None], acc / safe_den[..., None], 0.0).astype(
        np.float32
    )
    lse = np.where(
        has_mass,
        (overall_max[..., 0] + np.log2(safe_den)) * np.log(2.0),
        -np.inf,
    ).astype(np.float32)
    return out, lse, has_mass


def _make_reduce_workspace(
    total_q: int,
    num_query_heads: int,
    num_segments: int,
    head_size: int,
    *,
    seed: int,
    all_masked: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Synthetic ``(segm_output, segm_max, segm_expsum)`` workspace covering both
    active rows, partially masked segments (``-inf`` and ``max=0/sum=0``), and
    fully masked rows."""
    rng = np.random.default_rng(seed)
    shape_ml = (total_q, num_query_heads, num_segments)
    shape_out = (total_q, num_query_heads, num_segments, head_size)
    if all_masked:
        segm_max = np.full(shape_ml, -np.inf, dtype=np.float32)
        segm_expsum = np.zeros(shape_ml, dtype=np.float32)
        segm_output = np.zeros(shape_out, dtype=np.float32)
        if num_segments > 1:
            # Also exercise the segment kernel's (max=0, expsum=0) masked-tile sentinel.
            segm_max[:, :, 1::2] = 0.0
            segm_output[:, :, 1::2, :] = 123.0
        return segm_output, segm_max, segm_expsum

    segm_max = rng.uniform(-8.0, 4.0, size=shape_ml).astype(np.float32)
    segm_expsum = rng.uniform(0.25, 4.0, size=shape_ml).astype(np.float32)
    segm_output = (
        rng.uniform(-2.0, 2.0, size=shape_out).astype(np.float32)
        * segm_expsum[..., None]
    )
    if num_segments > 1:
        # Partially masked row with (-inf, 0) segment.
        segm_max[0, 1, 0] = -np.inf
        segm_expsum[0, 1, 0] = 0.0
        segm_output[0, 1, 0, :] = 0.0
        # Partially masked row where real segments have negative max and a masked
        # segment holds (max=0, expsum=0): must not hijack overall_max.
        segm_max[0, 2, :-1] = rng.uniform(-6.0, -2.0, size=num_segments - 1).astype(
            np.float32
        )
        segm_max[0, 2, -1] = 0.0
        segm_expsum[0, 2, -1] = 0.0
        segm_output[0, 2, -1, :] = 50.0
        # One completely masked (token, head) row mixing both masked sentinels.
        segm_max[-1, -1, :] = -np.inf
        segm_expsum[-1, -1, :] = 0.0
        segm_output[-1, -1, :, :] = 0.0
        segm_max[-1, -1, -1] = 0.0
        segm_output[-1, -1, -1, :] = 7.0
    else:
        segm_max[-1, -1, 0] = -np.inf
        segm_expsum[-1, -1, 0] = 0.0
        segm_output[-1, -1, 0, :] = 0.0
        segm_max[-1, -2, 0] = 0.0
        segm_expsum[-1, -2, 0] = 0.0
        segm_output[-1, -2, 0, :] = 7.0
    return segm_output, segm_max, segm_expsum


def _launch_reduce(
    spec: UnifiedAttentionReduceTiledSpec,
    *,
    segm_output_dev,
    segm_max_dev,
    segm_expsum_dev,
    seq_lens_dev,
    total_q: int,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Compile and launch one gfx950 split-KV reduce kernel on poisoned outputs."""
    from kernels.common.attention_unified import _reduce_signature
    from rocke.helpers.compile import compile_kernel
    from rocke.numeric.storage import host_dtype
    from rocke.runtime.device_array import DeviceArray
    from rocke.runtime.launcher import KernelLauncher, LaunchConfig

    kernel = build_unified_attention_reduce_tiled(spec, arch="gfx950")
    sig = _reduce_signature(
        spec.dtype,
        emit_lse=spec.emit_lse,
        runtime_fields=spec.RUNTIME_KERNARG_FIELDS,
    )
    assert [p.name for p in kernel.params] == [s["name"] for s in sig]
    art = compile_kernel(kernel, arch="gfx950", capture_ir_text=False)
    launcher = KernelLauncher(
        hsaco=art.hsaco, kernel_name=art.kernel_name, signature=sig
    )

    out_host = np.empty(
        (total_q, spec.num_query_heads, spec.head_size), host_dtype(spec.dtype)
    )
    out_host.view(np.uint8)[...] = 0xFF
    out_dev = DeviceArray(out_host, spec.dtype)

    args: dict[str, object] = {
        "output_ptr": out_dev,
        "segm_output_ptr": segm_output_dev,
        "segm_max_ptr": segm_max_dev,
        "segm_expsum_ptr": segm_expsum_dev,
        "seq_lens_ptr": seq_lens_dev,
        "num_query_heads": spec.num_query_heads,
    }
    lse_dev = None
    if spec.emit_lse:
        lse_host = np.empty((total_q, spec.num_query_heads), np.float32)
        lse_host.view(np.uint8)[...] = 0xFF
        lse_dev = DeviceArray(lse_host)
        args["lse_ptr"] = lse_dev

    launcher(
        args,
        config=LaunchConfig(grid=(total_q, spec.num_query_heads, 1), block=(64, 1, 1)),
    )
    return out_dev.read(), (None if lse_dev is None else lse_dev.read())


def _device_array_with_nan_tail(arr: np.ndarray, *, tail_elements: int):
    """Contiguous FP32 ``DeviceArray`` whose backing allocation holds
    ``tail_elements`` NaNs immediately past the last logical element."""
    from rocke.runtime.device_array import DeviceArray

    flat = np.ascontiguousarray(arr, dtype=np.float32).ravel()
    padded = np.full(flat.size + tail_elements, np.nan, dtype=np.float32)
    padded[: flat.size] = flat
    return DeviceArray(padded).view(arr.shape, offset=0)


def _assert_scalar_reduce_matches_default_and_ref(
    *,
    head_size: int,
    num_segments: int,
    dtype: str,
    emit_lse: bool,
    all_masked: bool = False,
    allow_fp16_rolled_epilogue_1ulp: bool = False,
    seed: int = 0,
) -> None:
    from rocke.numeric import storage
    from rocke.runtime.device_array import DeviceArray

    total_q, num_query_heads, num_kv_heads = 3, 8, 2
    segm_output, segm_max, segm_expsum = _make_reduce_workspace(
        total_q,
        num_query_heads,
        num_segments,
        head_size,
        seed=seed,
        all_masked=all_masked,
    )
    segm_output_dev = DeviceArray(segm_output)
    segm_max_dev = DeviceArray(segm_max)
    segm_expsum_dev = DeviceArray(segm_expsum)
    seq_lens_dev = DeviceArray(np.ones((total_q,), dtype=np.int32))

    common = dict(
        head_size=head_size,
        num_query_heads=num_query_heads,
        num_kv_heads=num_kv_heads,
        dtype=dtype,
        num_segments=num_segments,
        emit_lse=emit_lse,
    )
    out_off, lse_off = _launch_reduce(
        _reduce_spec(**common, use_scalar_reduce=False),
        segm_output_dev=segm_output_dev,
        segm_max_dev=segm_max_dev,
        segm_expsum_dev=segm_expsum_dev,
        seq_lens_dev=seq_lens_dev,
        total_q=total_q,
    )
    out_on, lse_on = _launch_reduce(
        _reduce_spec(**common, use_scalar_reduce=True),
        segm_output_dev=segm_output_dev,
        segm_max_dev=segm_max_dev,
        segm_expsum_dev=segm_expsum_dev,
        seq_lens_dev=seq_lens_dev,
        total_q=total_q,
    )

    # Independent FP32 reference check (active rows within dtype tol, masked rows exact).
    ref_out, ref_lse, has_mass = _reduce_reference_fp32(
        segm_output, segm_max, segm_expsum
    )

    # Bitwise equality between default-off and _sred on the exact same workspace.
    # At num_segments > 64 in fp16, default-off keeps each dim loop rolled separately
    # so LLVM fuses scalar fmul+fptrunc into single-rounded v_fma_mixlo_f16, whereas
    # _sred SLP-vectorizes its paired accumulators into v_pk_mul_f32 + v_cvt_pk_f16_f32
    # (matching seg <= 64 and standard FP32->FP16 rounding); on rare FP16 midpoint
    # boundaries those differ by at most 1 ULP while masked rows and LSE stay bit-equal.
    bits_on = out_on.view(np.uint16)
    bits_off = out_off.view(np.uint16)
    if allow_fp16_rolled_epilogue_1ulp:
        assert dtype == "fp16" and num_segments > 64
        if (~has_mass).any():
            np.testing.assert_array_equal(bits_on[~has_mass], bits_off[~has_mass])
        if has_mass.any():
            ulp_diff = np.abs(
                bits_on[has_mass].astype(np.int32) - bits_off[has_mass].astype(np.int32)
            )
            assert int(ulp_diff.max()) <= 1
    else:
        np.testing.assert_array_equal(bits_on, bits_off)
    if emit_lse:
        assert lse_on is not None and lse_off is not None
        np.testing.assert_array_equal(lse_on.view(np.uint32), lse_off.view(np.uint32))
    got_out = storage.decode(out_on, dtype)
    atol, rtol = (1e-2, 2e-2) if dtype == "bf16" else (2e-3, 5e-3)
    if has_mass.any():
        assert np.isfinite(got_out[has_mass]).all()
        np.testing.assert_allclose(
            got_out[has_mass], ref_out[has_mass], atol=atol, rtol=rtol
        )
    if (~has_mass).any():
        np.testing.assert_array_equal(got_out[~has_mass], 0.0)
    if emit_lse:
        assert lse_on is not None
        if has_mass.any():
            assert np.isfinite(lse_on[has_mass]).all()
            np.testing.assert_allclose(
                lse_on[has_mass], ref_lse[has_mass], atol=1e-4, rtol=1e-4
            )
        if (~has_mass).any():
            np.testing.assert_array_equal(lse_on[~has_mass], -np.inf)


@pytest.mark.gpu
class TestScalarReduceGpu:
    @pytest.mark.parametrize(
        "head_size, num_segments, dtype, emit_lse",
        [
            (128, 1, "bf16", False),
            (128, 1, "fp16", True),
            (128, 16, "bf16", True),
            (128, 16, "fp16", True),
            (192, 64, "bf16", False),
            (192, 64, "bf16", True),
            (256, 64, "bf16", False),
            (256, 64, "fp16", True),
            (128, 128, "bf16", False),
            (128, 128, "bf16", True),
            (256, 128, "bf16", False),
        ],
    )
    def test_bitwise_equal_and_matches_fp32_reference(
        self, head_size, num_segments, dtype, emit_lse
    ):
        current_device_arch_in(("gfx950",), "the gfx950 scalarized split-KV reduce")
        _assert_scalar_reduce_matches_default_and_ref(
            head_size=head_size,
            num_segments=num_segments,
            dtype=dtype,
            emit_lse=emit_lse,
            seed=17 + head_size + num_segments + int(emit_lse),
        )

    def test_seg128_fp16_lse_within_1ulp_and_lse_bitwise_equal(self):
        current_device_arch_in(("gfx950",), "the gfx950 scalarized split-KV reduce")
        _assert_scalar_reduce_matches_default_and_ref(
            head_size=128,
            num_segments=128,
            dtype="fp16",
            emit_lse=True,
            allow_fp16_rolled_epilogue_1ulp=True,
            seed=17 + 128 + 128 + 1,
        )

    @pytest.mark.parametrize(
        "head_size, num_segments, dtype",
        [
            (128, 1, "bf16"),
            (128, 16, "bf16"),
            (192, 64, "bf16"),
            (128, 128, "fp16"),
        ],
    )
    def test_fully_masked_segments_bitwise_equal(self, head_size, num_segments, dtype):
        current_device_arch_in(("gfx950",), "the gfx950 scalarized split-KV reduce")
        _assert_scalar_reduce_matches_default_and_ref(
            head_size=head_size,
            num_segments=num_segments,
            dtype=dtype,
            emit_lse=True,
            all_masked=True,
            seed=99 + head_size + num_segments,
        )

    @pytest.mark.parametrize(
        "head_size, num_segments, dtype",
        [
            (128, 16, "bf16"),
            (192, 64, "bf16"),
            (256, 32, "fp16"),
        ],
    )
    def test_last_slice_nan_guarded_tail_bitwise_equal_and_finite(
        self, head_size, num_segments, dtype
    ):
        """Guard ``segm_output``, ``segm_max``, and ``segm_expsum`` with extra
        NaN-filled memory immediately after the final ``(token, head)`` slice.

        Verifies that the final active slice neither over-reads past its
        rebased ``seg_rsrc`` buffer span in Pass 3 nor lets lanes
        ``tid >= num_segments`` read past ``segm_max``/``segm_expsum`` in Pass 1.
        """
        from rocke.numeric import storage
        from rocke.runtime.device_array import DeviceArray

        current_device_arch_in(("gfx950",), "the gfx950 scalarized split-KV reduce")
        total_q, num_query_heads, num_kv_heads = 3, 8, 2
        seed = 313 + head_size + num_segments
        segm_output, segm_max, segm_expsum = _make_reduce_workspace(
            total_q,
            num_query_heads,
            num_segments,
            head_size,
            seed=seed,
        )
        # Keep the final (token, head) slice active so its accumulation,
        # normalization, and LSE sit directly against the NaN guard tail.
        rng = np.random.default_rng(seed + 1)
        segm_max[-1, -1, :] = rng.uniform(-6.0, 3.0, size=(num_segments,)).astype(
            np.float32
        )
        segm_expsum[-1, -1, :] = rng.uniform(0.5, 3.5, size=(num_segments,)).astype(
            np.float32
        )
        segm_output[-1, -1, :, :] = (
            rng.uniform(-2.0, 2.0, size=(num_segments, head_size)).astype(np.float32)
            * segm_expsum[-1, -1, :, None]
        )

        segm_output_dev = _device_array_with_nan_tail(
            segm_output, tail_elements=max(64, num_segments) * head_size
        )
        segm_max_dev = _device_array_with_nan_tail(
            segm_max, tail_elements=max(128, num_segments)
        )
        segm_expsum_dev = _device_array_with_nan_tail(
            segm_expsum, tail_elements=max(128, num_segments)
        )
        seq_lens_dev = DeviceArray(np.ones((total_q,), dtype=np.int32))

        common = dict(
            head_size=head_size,
            num_query_heads=num_query_heads,
            num_kv_heads=num_kv_heads,
            dtype=dtype,
            num_segments=num_segments,
            emit_lse=True,
        )
        out_off, lse_off = _launch_reduce(
            _reduce_spec(**common, use_scalar_reduce=False),
            segm_output_dev=segm_output_dev,
            segm_max_dev=segm_max_dev,
            segm_expsum_dev=segm_expsum_dev,
            seq_lens_dev=seq_lens_dev,
            total_q=total_q,
        )
        out_on, lse_on = _launch_reduce(
            _reduce_spec(**common, use_scalar_reduce=True),
            segm_output_dev=segm_output_dev,
            segm_max_dev=segm_max_dev,
            segm_expsum_dev=segm_expsum_dev,
            seq_lens_dev=seq_lens_dev,
            total_q=total_q,
        )

        np.testing.assert_array_equal(out_on.view(np.uint16), out_off.view(np.uint16))
        assert lse_on is not None and lse_off is not None
        np.testing.assert_array_equal(lse_on.view(np.uint32), lse_off.view(np.uint32))

        ref_out, ref_lse, has_mass = _reduce_reference_fp32(
            segm_output, segm_max, segm_expsum
        )
        assert bool(has_mass[-1, -1]) is True
        got_out = storage.decode(out_on, dtype)
        atol, rtol = (1e-2, 2e-2) if dtype == "bf16" else (2e-3, 5e-3)
        assert np.isfinite(got_out[has_mass]).all()
        np.testing.assert_allclose(
            got_out[has_mass], ref_out[has_mass], atol=atol, rtol=rtol
        )
        assert np.isfinite(lse_on[has_mass]).all()
        np.testing.assert_allclose(
            lse_on[has_mass], ref_lse[has_mass], atol=1e-4, rtol=1e-4
        )


def test_direct_builder_refuses_use_scalar_reduce_on_gfx942():
    spec = UnifiedAttentionReduceTiledSpec(
        head_size=128,
        num_query_heads=32,
        num_kv_heads=8,
        dtype="bf16",
        num_segments=16,
        use_scalar_reduce=True,
    )
    with pytest.raises(ValueError, match="gfx950"):
        build_unified_attention_reduce_tiled(spec, arch="gfx942")


def test_tiled_reduce_preflight_refuses_use_scalar_reduce_on_gfx942():
    from kernels.common.attention_split_kv_reduce import tiled_reduce_unsupported_reason
    from kernels.gfx942.attention_tiled_3d import (
        UnifiedAttentionReduceTiledSpec as Gfx942ReduceSpec,
        supports_tiled_reduce_spec as supports_gfx942_reduce_spec,
    )
    from kernels.gfx950.attention_tiled_3d import (
        supports_tiled_reduce_spec as supports_gfx950_reduce_spec,
    )

    ordinary_gfx942 = Gfx942ReduceSpec(
        head_size=128,
        num_query_heads=32,
        num_kv_heads=8,
        dtype="bf16",
        num_segments=16,
    )
    assert tiled_reduce_unsupported_reason(ordinary_gfx942, arch="gfx942") is None
    assert supports_gfx942_reduce_spec(ordinary_gfx942, arch="gfx942") == (
        True,
        "supported",
    )

    off_spec = _reduce_spec(use_scalar_reduce=False)
    assert tiled_reduce_unsupported_reason(off_spec, arch="gfx942") is None
    assert supports_gfx950_reduce_spec(off_spec, arch="gfx942") == (True, "supported")

    on_spec = _reduce_spec(use_scalar_reduce=True)
    assert tiled_reduce_unsupported_reason(on_spec, arch="gfx950") is None
    assert supports_gfx950_reduce_spec(on_spec, arch="gfx950") == (True, "supported")

    reason = tiled_reduce_unsupported_reason(on_spec, arch="gfx942")
    assert reason == "use_scalar_reduce is only supported on gfx950 (got arch='gfx942')"
    ok, msg = supports_gfx950_reduce_spec(on_spec, arch="gfx942")
    assert ok is False
    assert msg == reason
