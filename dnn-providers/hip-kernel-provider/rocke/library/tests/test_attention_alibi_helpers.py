# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Host checks of the ALiBi helpers (``kernels/common/_attention_alibi.py``), of
the ALiBi flag of the unified tiled specs and runner, and of the unified graph
replay's treatment of ALiBi problems (a fake torch module stands in for capture).

The SSA helpers' integer and layout arithmetic is evaluated with a numpy stand-in
for ``IRBuilder`` that implements only the methods it calls, in fp32/i32 like the
GPU. The slope-source branch and the slope load are checked in the IR
(``test_attention_dense_alibi.py``) and on the GPU (the ALiBi numeric tests).
"""

from __future__ import annotations

import sys
from contextlib import nullcontext
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from kernels.common import attention_unified as au
from kernels.common import _attention_alibi as alibi
from kernels.common.attention_unified import (
    UnifiedAttentionProblem,
    run_unified_attention_torch,
)
from kernels.gfx942.attention_tiled_2d import (
    UnifiedAttention2DTiledSpec as Gfx942Spec2D,
)
from kernels.gfx942.attention_tiled_3d import (
    UnifiedAttention3DTiledSpec as Gfx942Spec3D,
)
from kernels.gfx950.attention_tiled_2d import (
    UnifiedAttention2DTiledSpec as Gfx950Spec2D,
)
from kernels.gfx950.attention_tiled_2d_fastkv_regp import (
    supports_fastkv_register_p_2d_spec,
)
from kernels.gfx950.attention_tiled_3d import (
    UnifiedAttention3DTiledSpec as Gfx950Spec3D,
)
from rocke.numeric.sdpa_reference import alibi_slopes
from rocke.tests.host_arrays import HostArray

# hipDNN's TestCpuFpReferenceSdpa alibi slope vector for 6 heads.
_HIPDNN_H6 = [0.25, 0.0625, 0.015625, 0.00390625, 0.5, 0.125]


class _NumpyBuilder:
    """Evaluates the builder calls the ALiBi helpers make."""

    def const_i32(self, v):
        return np.int32(v)

    def const_f32(self, v):
        return np.float32(v)

    def add(self, a, c):
        return np.int32(a + c)

    def sub(self, a, c):
        return np.int32(a - c)

    def shl(self, a, c):
        return np.int32(np.int64(a) << int(c))

    def lshr(self, a, c):
        return np.int32(np.uint32(a) >> np.uint32(c))

    def cmp_lt(self, a, c):
        return bool(a < c)

    def select(self, cond, x, y):
        return x if cond else y

    def sitofp_f32(self, v):
        return np.float32(v)

    def bitcast(self, v, ty):
        target = np.int32 if ty.name == "i32" else np.float32
        return np.array([v]).view(target)[0]

    def fmul(self, a, c):
        return np.float32(a * c)

    def fneg(self, a):
        return np.float32(-a)

    def fma(self, a, c, d):
        return np.float32(np.float64(a) * np.float64(c) + np.float64(d))


def test_reference_slopes_match_hipdnn_values():
    assert list(alibi_slopes(6)) == _HIPDNN_H6


@pytest.mark.parametrize("num_heads", [1, 3, 6, 8, 12, 40, 56, 112, 128])
@pytest.mark.parametrize("runtime_heads", [False, True])
def test_builtin_slope_exponent_matches_reference(num_heads, runtime_heads):
    b = _NumpyBuilder()
    want = np.log2(alibi_slopes(num_heads))
    nh = np.int32(num_heads) if runtime_heads else num_heads
    for h in range(num_heads):
        got = alibi._alibi_builtin_slope_exponent(b, np.int32(h), nh)
        assert got == pytest.approx(want[h], rel=2**-22)


def test_tile_bias_layout():
    b = _NumpyBuilder()
    slope = np.float32(0.25)
    tile_key0, anchor = np.int32(128), np.int32(150)
    for lane in (0, 31, 32, 63):
        lane_off = np.int32((lane // 32) * 4)
        bias = alibi.alibi_tile_bias(b, slope, tile_key0, lane_off, anchor, n_sub=2)
        for nsub in range(2):
            for i in range(16):
                key = 128 + nsub * 32 + (i // 4) * 8 + (lane // 32) * 4 + i % 4
                assert bias[nsub][i] == pytest.approx(0.25 * (key - 150))


def test_tile_key_offsets_cover_the_32_key_block_once():
    keys = sorted(
        alibi.alibi_tile_key_offset(i) + lane_key
        for lane_key in (0, 4)
        for i in range(16)
    )
    assert keys == list(range(32))


def test_invariant_seed_plus_offset_is_the_tile_bias():
    # Rows of one wave have their own anchors; the seed carries each row's
    # distance to the wave's first anchor, so seed + offset must equal the
    # per-row term, also for a sub-block past the anchor (positive offset).
    b = _NumpyBuilder()
    slope = np.float32(0.25)
    tile_key0, anchor0 = np.int32(128), np.int32(150)
    offs = alibi.alibi_invariant_tile_offsets(b, slope, tile_key0, anchor0, n_sub=2)
    for lane in (0, 5, 31, 32, 63):
        anchor = anchor0 + np.int32(lane % 32)
        lane_off = np.int32((lane // 32) * 4)
        seed = alibi.alibi_invariant_lane_terms(b, slope, lane_off - (anchor - anchor0))
        for nsub in range(2):
            for i in range(16):
                key = 128 + nsub * 32 + (i // 4) * 8 + (lane // 32) * 4 + i % 4
                assert seed[i] + offs[nsub] == pytest.approx(0.25 * (key - anchor))
    assert offs[1] > 0


def test_dense_anchor_is_the_shifted_query_or_the_last_key():
    b = _NumpyBuilder()
    q = np.int32(7)

    def anchor(causal, off, kv=64):
        return alibi.alibi_dense_anchor(
            b, q, causal=causal, anchor_off=off, seqlen_kv=kv
        )

    assert [anchor(True, off) for off in (None, 0, 5, np.int32(3))] == [7, 7, 12, 10]
    assert anchor(False, 5) == 63
    assert anchor(False, None, kv=np.int32(40)) == 39


def test_lse_shift():
    b = _NumpyBuilder()
    assert alibi.alibi_lse_shift(b, np.float32(0.5), np.int32(9), np.int32(4)) == 2.5


_SPEC_BASE = dict(
    head_size=64,
    block_size=32,
    num_query_heads=8,
    num_kv_heads=8,
    dtype="bf16",
    use_sinks=False,
    sliding_window=0,
    has_softcap=False,
)
_TILED_SPECS = [
    (Gfx942Spec2D, {}),
    (Gfx950Spec2D, {}),
    (Gfx942Spec3D, {"num_segments": 4}),
    (Gfx950Spec3D, {"num_segments": 4}),
]


@pytest.mark.parametrize("spec_cls,extra", _TILED_SPECS)
def test_tiled_spec_alibi_name_token(spec_cls, extra):
    def tokens(**kw):
        return spec_cls(**_SPEC_BASE, **extra, **kw).kernel_name().split("_")

    assert "alibi" in tokens(use_alibi=True)
    assert "alibi" not in tokens()


@pytest.mark.parametrize("spec_cls", [Gfx942Spec2D, Gfx950Spec2D])
@pytest.mark.parametrize(
    "kw,match",
    [
        # Any unknown string takes the same branch.
        (
            dict(use_alibi=True, alibi_mode="seed_tile"),
            "alibi_mode must be 'auto' or one of",
        ),
        (dict(use_alibi=False, alibi_mode="pre_qk"), "alibi_mode requires use_alibi"),
    ],
)
def test_tiled_2d_spec_refuses_a_bad_alibi_mode(spec_cls, kw, match):
    with pytest.raises(ValueError, match=match):
        spec_cls(**_SPEC_BASE, **kw)


# The transposed mask-limit softmax of each arch (a parity-emitter family).
_MASK_LIMIT = {
    Gfx942Spec2D: dict(
        head_size=128,
        block_size=64,
        num_query_heads=32,
        num_kv_heads=8,
        num_warps=2,
        tile_size=64,
        block_m_per_warp=32,
        use_mfma_32x32x8=True,
        use_transposed_qk_32x32=True,
        use_transposed_scalar_state=True,
        use_transposed_mask_once=True,
        use_transposed_mask_limit=True,
    ),
    Gfx950Spec2D: dict(
        head_size=64,
        block_size=32,
        num_query_heads=32,
        num_kv_heads=32,
        tile_size=64,
        block_m_per_warp=32,
        use_mfma_32x32=True,
        use_transposed_qk_32x32=True,
        use_transposed_scalar_state=True,
        use_transposed_mask_once=True,
        use_transposed_mask_limit=True,
    ),
}


@pytest.mark.parametrize("spec_cls", [Gfx942Spec2D, Gfx950Spec2D])
def test_mask_limit_softmax_refuses_post_score(spec_cls):
    kw = dict(
        dtype="bf16",
        use_sinks=False,
        sliding_window=0,
        has_softcap=False,
        use_alibi=True,
        **_MASK_LIMIT[spec_cls],
    )
    assert spec_cls(**kw).resolved_alibi_mode != "post_score"
    with pytest.raises(ValueError, match="post_score is not supported on the"):
        spec_cls(**kw, alibi_mode="post_score")


# The bodies whose ``auto`` ALiBi mode is a fused one (``resolved_alibi_mode``).
_FUSED_AUTO_BODIES = {
    "gfx950_grouped_kv2": (
        Gfx950Spec2D,
        dict(
            num_query_heads=32,
            num_kv_heads=32,
            tile_size=64,
            block_m_per_warp=32,
            use_mfma_32x32=True,
            use_transposed_qk_32x32=True,
            use_transposed_scalar_state=True,
            use_transposed_mask_once=True,
            use_grouped_kv2_softmax=True,
        ),
    ),
    "gfx950_register_p": (
        Gfx950Spec2D,
        dict(num_query_heads=32, num_kv_heads=32, use_register_pv=True),
    ),
    "gfx942_register_p": (Gfx942Spec2D, dict(use_register_pv=True)),
    "gfx950_mask_limit": (Gfx950Spec2D, _MASK_LIMIT[Gfx950Spec2D]),
    "gfx942_mask_limit": (Gfx942Spec2D, _MASK_LIMIT[Gfx942Spec2D]),
}
_SOFTCAP_AND_SCORE_BIASES = {
    "softcap": (dict(has_softcap=True), "softcap"),
    "qq_bias": (dict(use_qq_bias=True), "QQ bias"),
    "additive_bias": (dict(use_additive_bias=True), "bias"),
}


@pytest.mark.parametrize(
    "body,feature",
    [
        (body, feature)
        for body in _FUSED_AUTO_BODIES
        for feature in _SOFTCAP_AND_SCORE_BIASES
        # The gfx942 tiled 2D spec has no additive bias.
        if not (body.startswith("gfx942") and feature == "additive_bias")
    ],
)
def test_fused_auto_alibi_bodies_refuse_softcap_and_score_biases(body, feature):
    """``auto`` picks a fused mode on these bodies without looking at softcap or a
    score bias, which would sit between the scale and the fused term: that holds
    only because each body refuses both in its own spec rules."""
    spec_cls, body_kw = _FUSED_AUTO_BODIES[body]
    extra, match = _SOFTCAP_AND_SCORE_BIASES[feature]
    kw = {**_SPEC_BASE, **body_kw, "use_alibi": True}
    assert spec_cls(**kw).resolved_alibi_mode != "post_score"
    with pytest.raises(ValueError, match=match):
        spec_cls(**{**kw, **extra})


def test_fastkv_register_p_experiment_refuses_alibi():
    spec = Gfx950Spec2D(
        head_size=64,
        block_size=32,
        num_query_heads=64,
        num_kv_heads=8,
        dtype="bf16",
        use_sinks=False,
        sliding_window=0,
        has_softcap=False,
        num_warps=4,
        waves_per_eu=2,
        tile_size=64,
        block_m_per_warp=32,
        use_mfma_32x32=True,
        use_transposed_qk_32x32=True,
        use_transposed_scalar_state=True,
        use_fast_paged_kv_desc=True,
        use_alibi=True,
    )
    assert supports_fastkv_register_p_2d_spec(spec) == (
        False,
        "fastKV register-P experiment does not support ALiBi",
    )


@pytest.mark.parametrize("spec_cls,extra", _TILED_SPECS)
def test_tiled_spec_use_alibi_must_be_a_bool(spec_cls, extra):
    with pytest.raises(ValueError, match="use_alibi=1, expected a bool"):
        spec_cls(**_SPEC_BASE, **extra, use_alibi=1)


def test_unified_problem_use_alibi_must_be_a_bool():
    with pytest.raises(ValueError, match="use_alibi=1, expected a bool"):
        _problem(use_alibi=1)


# A gfx942 tiled 2D spec on the 16x16 path without ALiBi-specific flags.
_GFX942_16X16 = dict(
    head_size=128,
    block_size=64,
    num_query_heads=32,
    num_kv_heads=8,
    dtype="fp16",
    use_sinks=False,
    sliding_window=0,
    has_softcap=False,
    use_alibi=True,
    num_warps=2,
    waves_per_eu=2,
)


def _lowered_gfx942_2d(spec):
    from kernels.gfx942.attention_tiled_2d import build_unified_attention_2d_tiled
    from rocke.helpers.compile import _lower_llvm_via_backend

    kernel = build_unified_attention_2d_tiled(spec, arch="gfx942")
    llvm = _lower_llvm_via_backend(kernel, arch="gfx942", backend="python", spec=None)
    return llvm.replace(kernel.name, "KERNEL")


@pytest.mark.parametrize(
    "over",
    [
        dict(),
        dict(dtype="bf16"),
        dict(num_warps=1),
        dict(block_size=16, tile_size=64),
        dict(head_size=64),
        dict(sliding_window=128),
    ],
    ids=["plain", "bf16", "w1", "b16", "d64", "window"],
)
def test_gfx942_16x16_default_mode_is_post_qk(over):
    spec = Gfx942Spec2D(**{**_GFX942_16X16, **over})
    explicit = Gfx942Spec2D(**{**_GFX942_16X16, **over}, alibi_mode="post_qk")
    assert spec.resolved_alibi_mode == "post_qk"
    # "auto" and the mode it picks must be one kernel, not two cache entries.
    assert spec.kernel_name() == explicit.kernel_name()
    assert _lowered_gfx942_2d(spec) == _lowered_gfx942_2d(explicit)


# Softcap and QQ bias admit only the per-score add; KV block 32 keeps it by choice.
@pytest.mark.parametrize(
    "over",
    [dict(has_softcap=True), dict(use_qq_bias=True), dict(block_size=32, tile_size=64)],
    ids=["softcap", "qq_bias", "b32"],
)
def test_gfx942_16x16_variants_that_keep_the_per_score_add(over):
    spec = Gfx942Spec2D(**{**_GFX942_16X16, **over})
    assert spec.resolved_alibi_mode == "post_score"
    assert "amposts" in spec.kernel_name().split("_")


def _problem(**kw):
    return UnifiedAttentionProblem(
        total_q=4,
        num_seqs=1,
        num_query_heads=8,
        num_kv_heads=8,
        head_size=64,
        block_size=32,
        max_seqlen_q=4,
        max_seqlen_k=64,
        dtype="bf16",
        **kw,
    )


@pytest.mark.parametrize(
    "problem_kw,slopes,match",
    [
        ({}, HostArray((8,), "fp32"), "use_alibi is off"),
        ({"use_alibi": True}, HostArray((4,), "fp32"), "shape"),
        ({"use_alibi": True}, HostArray((8,), "fp16"), "float32"),
        ({"use_alibi": True}, HostArray((8,), "fp32", strides=(2,)), "contiguous"),
        ({"use_alibi": True}, HostArray((8,), "fp32", device=None), "a GPU array"),
        ({"use_alibi": True}, HostArray((8,), "fp32", device=1), "same device as q"),
    ],
)
def test_unified_runner_checks_slopes_against_problem(problem_kw, slopes, match):
    # Checked before any other operand is read.
    with pytest.raises(ValueError, match=match):
        run_unified_attention_torch(
            problem=_problem(**problem_kw),
            q=HostArray((4, 8, 64), "bf16"),
            k=None,
            v=None,
            out=None,
            cu_seqlens_q=None,
            seqused_k=None,
            softmax_scale=1.0,
            block_table=None,
            softcap=0.0,
            alibi_slopes=slopes,
        )


def test_unified_runner_refuses_alibi_on_gfx1250(monkeypatch):
    # Refused before any tensor is touched, so None inputs suffice.
    from kernels.common import attention_unified as au

    monkeypatch.setattr(au, "_resolve_attention_arch", lambda *a, **k: "gfx1250")
    with pytest.raises(NotImplementedError, match="gfx1250 .* does not support ALiBi"):
        run_unified_attention_torch(
            problem=_problem(use_alibi=True),
            q=None,
            k=None,
            v=None,
            out=None,
            cu_seqlens_q=None,
            seqused_k=None,
            softmax_scale=1.0,
            block_table=None,
            softcap=0.0,
        )


# ---------------------------------------------------------------------------
# Unified graph replay with ALiBi: eligibility, routing and the graph keys.
# ---------------------------------------------------------------------------


class _Tensor:
    """A torch-typed operand with the attributes ``torch_array_info`` reads; the
    graph keys use its identity, data pointer and layout."""

    __module__ = "torch"
    device = SimpleNamespace(type="cuda", index=0)
    dtype = "torch.float32"

    def __init__(self, ptr=0x1000, shape=(4,)):
        self._ptr = ptr
        self.shape = shape

    def data_ptr(self):
        return self._ptr

    def element_size(self):
        return 4

    def storage_offset(self):
        return 0

    def untyped_storage(self):
        return SimpleNamespace(nbytes=lambda: 16)

    def stride(self, dim=None):
        return (1,) if dim is None else 1


def _decode(**kw):
    return UnifiedAttentionProblem(
        total_q=4,
        num_seqs=4,
        num_query_heads=12,
        num_kv_heads=4,
        head_size=128,
        block_size=16,
        max_seqlen_q=1,
        max_seqlen_k=4096,
        dtype="bf16",
        **kw,
    )


@pytest.fixture
def fake_torch(monkeypatch):
    """A fake torch in ``sys.modules`` that counts captures and replays. The
    operands are fake pointers: real torch would enter a device and an external
    stream from them, after which a later test's HIP copy segfaults."""
    state = SimpleNamespace(captures=0, replays=0)

    class CUDAGraph:
        def __init__(self):
            state.captures += 1

        def replay(self):
            state.replays += 1

    fake = SimpleNamespace(
        cuda=SimpleNamespace(
            CUDAGraph=CUDAGraph,
            graph=lambda graph: nullcontext(),
            device=lambda device: nullcontext(),
            current_stream=lambda: SimpleNamespace(cuda_stream=7),
            ExternalStream=lambda stream, device=None: SimpleNamespace(
                cuda_stream=stream
            ),
            stream=lambda stream: nullcontext(),
        )
    )
    monkeypatch.setitem(sys.modules, "torch", fake)
    return state


@pytest.fixture
def graphs(fake_torch, monkeypatch):
    """Graph replay on a fake torch, with the launches stubbed."""
    state = fake_torch
    monkeypatch.setattr(au, "_2D_GRAPHS", {})
    monkeypatch.setattr(au, "_2D_GRAPH_REFS", {})
    monkeypatch.setattr(au, "_3D_GRAPHS", type(au._3D_GRAPHS)())
    # The launches are not under test: only what the keys and the caches do
    # with the operands.
    monkeypatch.setattr(au, "_run_3d_tiled_on_stream", lambda **kw: None)
    for name in ("wait_stream_and_release", "retain_for_stream"):
        monkeypatch.setattr(au, name, lambda *a, **k: None)
    monkeypatch.setattr(au, "_resolved_fence", lambda *a, **k: True)
    monkeypatch.setattr(
        au, "supports_native_unified_attention_tiled", lambda p, a: (True, "")
    )
    monkeypatch.setattr(au, "_resolve_attention_arch", lambda: "gfx942")
    monkeypatch.setattr(au, "_tiled_cache_key", lambda p, a: ("key",))
    monkeypatch.setattr(au, "_get_2d_launcher", lambda *a, **k: lambda *x, **y: None)
    monkeypatch.setattr(
        au,
        "_get_2d_launch_meta",
        lambda *a, **k: SimpleNamespace(
            grid=(1, 1, 1), block=(64, 1, 1), kv_addr_limit=None
        ),
    )
    monkeypatch.setattr(au, "_attn_values", lambda **kw: {})
    return state


def _operands(slopes=None):
    names = ("q", "k", "v", "out", "cu_seqlens_q", "seqused_k", "block_table")
    ops = {n: _Tensor(0x1000 * (i + 1)) for i, n in enumerate(names)}
    ops["alibi_slopes"] = slopes
    return ops


_COMMON = dict(
    softmax_scale=0.125,
    softcap=0.0,
    sinks=None,
    bt_stride=5,
    qq_bias=None,
    qq_bias_stride_0=0,
    additive_bias=None,
    additive_bias_batch_stride=0,
    additive_bias_head_stride=0,
    additive_bias_sq_stride=0,
    k_scale=1.0,
    v_scale=1.0,
    stream=0,
)


def _call_2d(problem, ops):
    return au._run_2d_graphed(problem, out_scale=None, **_COMMON, **ops)


def _call_3d(problem, ops):
    return au._run_3d_graph(
        problem=problem,
        warmup=0,
        attempts=1,
        tuning_spec=None,
        kv_cache_layout=None,
        execution=None,
        cache_key=("key",),
        **_COMMON,
        **ops,
    )


_CALLS = {"2d": (_call_2d, _problem), "3d": (_call_3d, _decode)}
_ROUTES = [
    ("gfx942", "HIPDNN_GFX942_2D_GRAPH", _problem, "_run_2d_graphed"),
    ("gfx942", "HIPDNN_GFX942_3D_GRAPH", _decode, "_run_3d_graph"),
    ("gfx950", "HIPDNN_GFX950_3D_GRAPH", _decode, "_run_3d_graph"),
]
_ROUTE_IDS = ["gfx942-2d", "gfx942-3d", "gfx950-3d"]


@pytest.mark.parametrize("external", [False, True], ids=["builtin", "external"])
@pytest.mark.parametrize("arch,env,make,entry", _ROUTES, ids=_ROUTE_IDS)
def test_alibi_runner_reaches_the_graph_entry(
    fake_torch, monkeypatch, arch, env, make, entry, external
):
    monkeypatch.setenv(env, "1")
    monkeypatch.setattr(au, "_resolve_attention_arch", lambda: arch)
    monkeypatch.setattr(au, "_torch_stream_capturing", lambda: False)
    seen = []
    monkeypatch.setattr(au, entry, lambda *a, **kw: seen.append(kw) or "graphed")
    problem = make(use_alibi=True)
    slopes = _Tensor(shape=(problem.num_query_heads,)) if external else None
    ops = _operands(slopes)
    ops["q"].shape = (problem.total_q, problem.num_query_heads, problem.head_size)
    run_unified_attention_torch(
        problem=problem,
        backend="tiled" if entry == "_run_2d_graphed" else "3d",
        softmax_scale=0.125,
        softcap=0.0,
        **ops,
    )
    assert len(seen) == 1
    assert seen[0]["alibi_slopes"] is slopes


@pytest.mark.parametrize("backend", ["2d", "3d"])
def test_graph_replay_serves_the_same_operands_without_a_new_capture(graphs, backend):
    # Q and the caller's slopes rewritten in place keep their identity, so the
    # one captured graph replays them (that the replay reads the new values
    # needs a device).
    call, make = _CALLS[backend]
    problem, ops = make(use_alibi=True), _operands(_Tensor())
    for _ in range(3):
        call(problem, ops)
    assert (graphs.captures, graphs.replays) == (1, 3)


@pytest.mark.parametrize("backend", ["2d", "3d"])
def test_graph_keys_keep_alibi_on_and_off_apart(graphs, backend):
    call, make = _CALLS[backend]
    on = make(use_alibi=True)
    off = replace(on, use_alibi=False)
    ops = _operands()
    for problem in (on, off, on, off):
        call(problem, ops)
    assert (graphs.captures, graphs.replays) == (2, 4)


@pytest.mark.parametrize("backend", ["2d", "3d"])
def test_graph_keys_keep_builtin_and_caller_slopes_apart(graphs, backend):
    call, make = _CALLS[backend]
    problem, caller, ops = make(use_alibi=True), _Tensor(), _operands()
    for slopes in (None, caller, None, caller):
        call(problem, dict(ops, alibi_slopes=slopes))
    assert (graphs.captures, graphs.replays) == (2, 4)


@pytest.mark.parametrize("backend", ["2d", "3d"])
def test_graph_keys_follow_the_slopes_tensor(graphs, backend):
    # Another tensor of the same layout is not served by the first one's graph.
    call, make = _CALLS[backend]
    problem = make(use_alibi=True)
    ops = _operands()
    call(problem, dict(ops, alibi_slopes=_Tensor()))
    call(problem, dict(ops, alibi_slopes=_Tensor()))
    assert graphs.captures == 2


def test_2d_graph_key_follows_the_slopes_storage(graphs):
    # The caller can swap the slopes' storage in place, keeping the tensor.
    problem, slopes = _problem(use_alibi=True), _Tensor()
    ops = _operands(slopes)
    _call_2d(problem, ops)
    slopes._ptr = 0x9000
    _call_2d(problem, ops)
    assert graphs.captures == 2
