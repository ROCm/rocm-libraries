# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Host checks of the ALiBi helpers (``kernels/common/_attention_alibi.py``) and
of the ALiBi flag of the unified tiled specs and runner.

The SSA helpers' integer and layout arithmetic is evaluated with a numpy stand-in
for ``IRBuilder`` that implements only the methods it calls, in fp32/i32 like the
GPU. The slope-source branch and the slope load are checked in the IR
(``test_attention_dense_alibi.py``) and on the GPU (the ALiBi numeric tests).
"""

from __future__ import annotations

import numpy as np
import pytest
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
    with pytest.raises(ValueError, match="use_alibi must be a bool"):
        spec_cls(**_SPEC_BASE, **extra, use_alibi=1)


def test_unified_problem_use_alibi_must_be_a_bool():
    with pytest.raises(ValueError, match="use_alibi must be a bool"):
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


class _FakeSlopes:
    """The tensor attributes ``validate_alibi_slopes`` reads."""

    def __init__(
        self, shape, dtype="torch.float32", contiguous=True, is_cuda=True, device=None
    ):
        self.shape, self.dtype, self._contiguous = shape, dtype, contiguous
        self.is_cuda, self.device = is_cuda, device

    def stride(self, dim):
        return 1 if self._contiguous else 2


class _OnDevice:
    def __init__(self, device):
        self.device = device


class _TorchFreeSlopes:
    """A torch-free device buffer: no ``dtype``, ``is_cuda`` or ``is_contiguous``."""

    def __init__(self, shape, stride=1):
        self.shape, self._stride = shape, stride

    def stride(self, dim):
        return self._stride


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
        ({}, object(), "use_alibi is off"),
        ({"use_alibi": True}, _FakeSlopes((4,)), "shape"),
        ({"use_alibi": True}, _FakeSlopes((8,), dtype="torch.float16"), "float32"),
        ({"use_alibi": True}, _FakeSlopes((8,), contiguous=False), "contiguous"),
        ({"use_alibi": True}, _TorchFreeSlopes((8,), stride=2), "contiguous"),
        ({"use_alibi": True}, _FakeSlopes((8,), is_cuda=False), "CUDA tensor"),
        ({"use_alibi": True}, _FakeSlopes((8,), device="cuda:1"), "same device as q"),
    ],
)
def test_unified_runner_checks_slopes_against_problem(problem_kw, slopes, match):
    # Checked before any tensor is touched, so a q with only a device suffices.
    with pytest.raises(ValueError, match=match):
        run_unified_attention_torch(
            problem=_problem(**problem_kw),
            q=_OnDevice("cuda:0"),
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


def test_slopes_check_accepts_torch_free_buffer():
    alibi.validate_alibi_slopes(
        _problem(use_alibi=True), _TorchFreeSlopes((8,)), device=None
    )
