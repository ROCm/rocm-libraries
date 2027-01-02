# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The C++ tiled-attention entries refuse what the Python builders refuse, with
the same reason, instead of crashing.

* A zero or non-dividing head pair: the 2D ``_new`` entries used to fail at
  naming before initialising the builder, and the caller then freed that
  uninitialised builder (signal 11).
* fastKV register-P on gfx942: the body is gfx950-only, so the C++ builder must
  refuse it as Python does rather than emit gfx950 MFMA for gfx942.
* A sliding window at or past I32_FAR (2**30) on the gfx942 and gfx950 2D and 3D
  entries, the gfx950 fastKV register-P entry and the scalar unified entry:
  past every key, and its i32 window terms would overflow. Every FMHA-family
  entry (the FMHA variants, sage and sparse) refuses it in every mask mode as
  well; its masks only compare a distance with the window, so there the cap
  keeps the window rule of the other families.
* A right_bound below -1 (not a bound) or at or past I32_FAR on the gfx950 2D
  and 3D entries: past every key, and q + right_bound would overflow i32.
* The tiled-2D spec rules the C++ entries mirror -- the gfx950 32x32 atom
  geometry, the transposed-softmax VALU opts, grouped-KV2 softmax, the
  early-V schedule, and the rest of the gfx950 spec's rules (warp geometry,
  K single-buffer, V double-buffer, the ring, the fp8 knobs, tile_size):
  every C++ tiled-2D entry (gfx942, gfx950, gfx950 fastKV register-P; lower,
  serialize and verify) on every arch its builder admits refuses them with
  the Python text rather than build the spec, for every rule whose fields
  the entry's binding passes. The gfx942 entry refuses grouped-KV2
  and the fp8 K/V cache outright, as the gfx942 spec does.
* A spec flag the Python spec refuses unless it is a bool: every entry that
  reads one (the tiled 2D/3D entries, the scalar unified entry and the C++
  selector's problem, the FMHA common flags, the VSA sparse entry, the gfx1151
  FMHA entries, ``bool | None`` flags included) refuses a non-bool with the
  same ValueError and text, rather than read ``1`` as true.
* gfx942 2D i64 K/V addressing: i64 has no whole-cache loader, so both
  engines refuse rather than emit 32-bit offsets into a larger cache. The
  pre-loop refuses copies where a wave's part crosses a page; the cfvst V
  loader, inside the KV loop, refuses a load call that spans pages.
"""

from __future__ import annotations

import dataclasses
import re
from collections.abc import Callable
from typing import Any, NamedTuple, get_args

import numpy as np
import pytest
from rocke.helpers.attention_band import I32_FAR
from rocke.helpers.qk_scale import QkScaleSpec
from rocke.helpers.spec import annotated_bool_fields
from rocke.tests.band_bound_refusals import (
    left_or_right_bound_below_minus_one_reason,
    left_or_right_bound_past_i32_far_reason,
    sliding_window_past_i32_far_reason,
)
from rocke.tests.bool_flags import bool_flag_refusal
from rocke.tests.lanes import BUILD_VARIANT, import_or_skip_until

from kernels.common import (
    fmha_appendkv,
    fmha_bwd,
    fmha_fwd_fp8,
    fmha_head_grouping,
    fmha_mfma,
    fmha_paged_prefill,
    fmha_splitkv_decode,
    fmha_varlen,
    sage_attention,
    sparse_attention,
)
from kernels.common._fmha_common import FmhaCommonSpec, FmhaMaskMode, FmhaShape
from kernels.common.attention_unified import UnifiedAttentionProblem
from kernels.common.sparse_attention import VsaSparseSpec
from kernels.gfx942.attention_tiled_2d import (
    UnifiedAttention2DTiledSpec as Gfx942Spec2D,
    build_unified_attention_2d_tiled as build_gfx942_2d,
)
from kernels.gfx942.attention_tiled_3d import (
    UnifiedAttention3DTiledSpec as Gfx942Spec3D,
)
from kernels.gfx942.attention_tiled_3d import (
    UnifiedAttentionReduceTiledSpec as Gfx942ReduceSpec,
)
from kernels.gfx950.attention_tiled_2d import (
    UnifiedAttention2DTiledSpec as Gfx950Spec2D,
)
from kernels.gfx950.attention_tiled_2d_fastkv_regp import (
    build_unified_attention_2d_fastkv_register_p,
    make_fastkv_register_p_spec,
)
from kernels.gfx950.attention_tiled_3d import (
    UnifiedAttention3DTiledSpec as Gfx950Spec3D,
)
from kernels.gfx950.attention_tiled_3d import (
    UnifiedAttentionReduceTiledSpec as Gfx950ReduceSpec,
    build_unified_attention_reduce_tiled as build_gfx950_reduce_3d,
)
from kernels.gfx1151.wmma_fmha_decode import WmmaFmhaDecodeSpec
from kernels.gfx1151.wmma_fmha_fwd_v2 import WmmaFmhaFwdV2Spec


@pytest.fixture(scope="module")
def rocke_engine():
    """The C++ entries' binding. Only the tests that call it take it, so the
    Python-only spec checks run where the binding is not built."""
    return import_or_skip_until("rocke_engine", BUILD_VARIANT)


_PROBLEM = {
    "head_size": 128,
    "block_size": 16,
    "dtype": "bf16",
    "use_sinks": False,
    "sliding_window": 0,
    "has_softcap": False,
}

# Windows at or past I32_FAR (2**30): past every key, and the kernels' i32
# window terms would overflow.
_FAR_WINDOWS = (I32_FAR, 2**31 - 1)


@pytest.mark.parametrize(
    "arch, spec_cls",
    [("gfx942", Gfx942Spec2D), ("gfx950", Gfx950Spec2D)],
)
@pytest.mark.parametrize(
    "heads, reason",
    [((32, 0), "must be > 0"), ((32, 6), "must be divisible by num_kv_heads")],
)
def test_2d_entry_refuses_bad_head_counts_like_python(
    rocke_engine, arch, spec_cls, heads, reason
):
    hq, hkv = heads
    spec = spec_cls(num_query_heads=hq, num_kv_heads=hkv, **_PROBLEM)
    with pytest.raises(ValueError, match=reason) as py_err:
        spec.kernel_name()
    lower = getattr(rocke_engine, f"{arch}_attention_tiled_2d_lower_llvm")
    with pytest.raises(Exception) as cpp_err:
        lower(dataclasses.asdict(spec), arch)
    assert str(py_err.value) in str(cpp_err.value)


def test_fastkv_register_p_entry_refuses_gfx942_like_python(rocke_engine):
    spec = make_fastkv_register_p_spec(
        Gfx950Spec2D(
            num_query_heads=64,
            num_kv_heads=8,
            **{**_PROBLEM, "head_size": 64, "block_size": 32},
        )
    )
    with pytest.raises(ValueError, match="gfx950 kernel") as py_err:
        build_unified_attention_2d_fastkv_register_p(spec, arch="gfx942")
    with pytest.raises(Exception) as cpp_err:
        rocke_engine.gfx950_attention_tiled_2d_fastkv_regp_lower_llvm(
            dataclasses.asdict(spec), "gfx942"
        )
    assert str(py_err.value) in str(cpp_err.value)


def test_tiled_entries_refuse_a_window_past_i32_far_like_python(rocke_engine):
    """A window at or past I32_FAR (2**30) is refused by the Python spec and by
    the C++ entry, with the same text (the binding reports a refused build as a
    RuntimeError that carries it), on every tiled entry whose spec takes a
    window: the gfx942 and gfx950 2D and 3D segment specs and the gfx950 fastKV
    register-P spec."""
    entries = {
        ("gfx942_attention_tiled_2d", "gfx942"): Gfx942Spec2D(
            num_query_heads=32, num_kv_heads=8, **_PROBLEM
        ),
        ("gfx942_attention_tiled_3d", "gfx942"): Gfx942Spec3D(
            num_query_heads=32, num_kv_heads=8, num_segments=16, **_PROBLEM
        ),
        ("gfx950_attention_tiled_2d", "gfx950"): Gfx950Spec2D(
            num_query_heads=32, num_kv_heads=8, **_PROBLEM
        ),
        ("gfx950_attention_tiled_3d", "gfx950"): Gfx950Spec3D(
            num_query_heads=32, num_kv_heads=8, num_segments=16, **_PROBLEM
        ),
        (
            "gfx950_attention_tiled_2d_fastkv_regp",
            "gfx950",
        ): make_fastkv_register_p_spec(
            Gfx950Spec2D(
                num_query_heads=64,
                num_kv_heads=8,
                **{**_PROBLEM, "head_size": 64, "block_size": 32},
            )
        ),
    }
    for (binding, arch), spec in entries.items():
        for window in _FAR_WINDOWS:
            with pytest.raises(ValueError) as py_err:
                dataclasses.replace(spec, sliding_window=window)
            assert str(py_err.value) == sliding_window_past_i32_far_reason(window)
            fields = {**dataclasses.asdict(spec), "sliding_window": window}
            with pytest.raises(RuntimeError) as cpp_err:
                getattr(rocke_engine, f"{binding}_lower_llvm")(fields, arch)
            assert str(py_err.value) in str(cpp_err.value), binding


def test_gfx950_tiled_entries_refuse_an_out_of_range_right_bound_like_python(
    rocke_engine,
):
    """A right_bound below -1 (not a bound) or at or past I32_FAR (2**30, past
    every key, and q + right_bound would overflow i32) is refused by the gfx950
    tiled 2D and 3D specs and by their C++ entries, with the same text. Both
    engines accept 2**30 - 1. The gfx942 specs take no band."""
    entries = {
        "gfx950_attention_tiled_2d": Gfx950Spec2D(
            num_query_heads=32, num_kv_heads=8, **_PROBLEM
        ),
        "gfx950_attention_tiled_3d": Gfx950Spec3D(
            num_query_heads=32, num_kv_heads=8, num_segments=16, **_PROBLEM
        ),
    }
    refused = [(-2, left_or_right_bound_below_minus_one_reason("right_bound", -2))]
    refused += [
        (
            right_bound,
            left_or_right_bound_past_i32_far_reason("right_bound", right_bound),
        )
        for right_bound in (1 << 30, 2**31 - 1)
    ]
    for binding, spec in entries.items():
        for right_bound, reason in refused:
            with pytest.raises(ValueError) as py_err:
                dataclasses.replace(spec, right_bound=right_bound)
            assert str(py_err.value) == reason
            fields = {**dataclasses.asdict(spec), "right_bound": right_bound}
            with pytest.raises(RuntimeError) as cpp_err:
                getattr(rocke_engine, f"{binding}_lower_llvm")(fields, "gfx950")
            assert str(py_err.value) in str(cpp_err.value), binding
        inside = (1 << 30) - 1
        dataclasses.replace(spec, right_bound=inside)
        fields = {**dataclasses.asdict(spec), "right_bound": inside}
        assert getattr(rocke_engine, f"{binding}_lower_llvm")(fields, "gfx950"), binding


class _Refusal(NamedTuple):
    rule: str
    change: dict
    py_reason: str
    # None when the C++ text is the Python one.
    cpp_reason: str | None = None
    # The fastKV binding passes only part of the spec to C++.
    fastkv_binding_carries: bool = True


_PROBLEM_64_8 = {"num_query_heads": 64, "num_kv_heads": 8, **_PROBLEM}
_UNIFIED_PROBLEM = UnifiedAttentionProblem(
    total_q=16,
    num_seqs=1,
    num_query_heads=8,
    num_kv_heads=8,
    head_size=128,
    block_size=16,
    max_seqlen_q=16,
    max_seqlen_k=16,
    dtype="bf16",
)
_GKV2_R4 = {
    "tile_size": 32,
    "block_m_per_warp": 32,
    "use_mfma_32x32": True,
    "use_transposed_qk_32x32": True,
    "use_grouped_kv2_softmax": True,
}
_S1MASK = {
    "tile_size": 32,
    "block_m_per_warp": 32,
    "use_transposed_qk_32x32": True,
    "use_transposed_scalar_state": True,
    "use_transposed_mask_once": True,
    "use_transposed_mask_limit": True,
}
# Specs each spec class accepts; every case changes one of them.
_GFX950_GKV2 = {**_PROBLEM_64_8, **_GKV2_R4}
_GFX950_VALU = {**_PROBLEM_64_8, **_S1MASK, "use_mfma_32x32": True}
# The non-transposed 32x32 score path, which has no additive-bias site.
_GFX950_WIDE32 = {
    **_PROBLEM_64_8,
    "tile_size": 32,
    "block_m_per_warp": 32,
    "use_mfma_32x32": True,
}
_GFX942_VALU = {**_PROBLEM_64_8, **_S1MASK, "use_mfma_32x32x8": True}
_FASTKV_GKV2 = {
    **_GFX950_GKV2,
    "head_size": 64,
    "block_size": 32,
    "tile_size": 64,
    "num_warps": 4,
    "use_fast_paged_kv_desc": True,
}

_FP8_KV = {"kv_storage_dtype": "fp8e4m3"}

# K single-buffer on the 32x32 path, with Q (block_m 32) fitting the one K slot.
_GFX950_SINGLE_K = {
    **_PROBLEM_64_8,
    "tile_size": 32,
    "block_m_per_warp": 32,
    "num_warps": 1,
    "use_mfma_32x32": True,
    "use_transposed_qk_32x32": True,
    "use_k_single_buffer": True,
}
# The gfx950 K single-buffer rules, in the Python order, and the tile_size rule.
_GFX950_SINGLE_K_RULES = [
    _Refusal(
        rule="single-K with V double-buffer",
        change={"use_v_double_buffer": True},
        py_reason=(
            "use_k_single_buffer requires V single-buffer (it shares the post-PV K "
            "re-issue point; V double-buffer uses a different K/V prefetch schedule)"
        ),
    ),
    _Refusal(
        rule="single-K with the depth-3 ring",
        change={"kv_ring_depth": 3},
        py_reason=(
            "use_k_single_buffer is incompatible with kv_ring_depth!=2 "
            "(the ring owns >2 K slots)"
        ),
    ),
    _Refusal(
        rule="single-K with grouped-KV2",
        change={"use_grouped_kv2_softmax": True},
        py_reason=(
            "use_k_single_buffer does not support grouped_kv2 (needs 2 K tiles "
            "resident for the dual-tile QK)"
        ),
    ),
    _Refusal(
        rule="single-K with fp8 K/V",
        change=_FP8_KV,
        py_reason="use_k_single_buffer v1 does not support FP8 KV",
    ),
    _Refusal(
        rule="single-K with early-V",
        change={"use_early_v_schedule": True},
        py_reason="use_k_single_buffer does not support early_v_schedule",
    ),
    _Refusal(
        rule="single-K with Q larger than the K slot",
        change={"num_warps": 2},
        py_reason=(
            "use_k_single_buffer requires block_m <= tile_size (Q must fit in the "
            "single K slot; got block_m=64, tile_size=32). Set use_q_direct_reg to "
            "lift this (Q is then gathered to VGPRs, never to the K slot)."
        ),
    ),
    _Refusal(
        rule="tile_size not a multiple of block_size",
        change={"use_k_single_buffer": False, "block_size": 64, "tile_size": 96},
        py_reason=(
            "tile_size must be a positive multiple of block_size "
            "(got tile_size=96, block_size=64)"
        ),
    ),
]

# More gfx950 spec rules, each on a spec no earlier rule refuses.
_NUM_WARPS_REASON = (
    "num_warps must be 1, 2, 4, or 8 (got 3). Other counts would need new MFMA "
    "distribution logic. num_warps=8 (BLOCK_M=128, THREADS=512) matches the BLOCK_M "
    "the production Triton 2D kernel uses for high-q prefill shapes; both are well "
    "within gfx950's 1024-thread CTA cap."
)
_GFX950_SPEC_RULES = [
    _Refusal(
        rule="KQ LDS pad width",
        change={"kq_lds_pad_halves": -8},
        py_reason=(
            "KQ LDS pad width failed - kq_lds_pad_halves=-8, expected >= 0 "
            "(0 lays out no pad)"
        ),
    ),
    _Refusal(
        rule="warp count",
        change={"num_warps": 3},
        py_reason=_NUM_WARPS_REASON,
        # The text is longer than the builder's error buffer, which keeps its
        # start and marks the cut.
        cpp_reason="num_warps must be 1, 2, 4, or 8 (got 3). Other counts",
    ),
    _Refusal(
        rule="rows per warp",
        change={"block_m_per_warp": 24},
        py_reason="block_m_per_warp must be 16 or 32 (got 24).",
    ),
    _Refusal(
        rule="32 rows per warp on 8 warps",
        change={"block_m_per_warp": 32, "num_warps": 8},
        py_reason=(
            "block_m_per_warp=32 requires num_warps in {1,2,4} (got 8); the 8-warp "
            "variant would exceed the 1024-thread CTA cap with 32 rows per warp."
        ),
    ),
    _Refusal(
        rule="fast paged-KV descriptor shape",
        change={"use_fast_paged_kv_desc": True},
        py_reason=(
            "use_fast_paged_kv_desc is restricted to bf16 h64kv8 HD=64 BS=32 T=64 "
            "num_warps=4"
        ),
    ),
    _Refusal(
        rule="AGPR alloc-zero path",
        change={"use_agpr_alloc_zero": True},
        py_reason="use_agpr_alloc_zero currently targets the R4_s1mask_hlpv path",
    ),
    _Refusal(
        rule="fp8 K/V storage type",
        change={"kv_storage_dtype": "fp8e5m2"},
        py_reason="kv_storage_dtype must be None or 'fp8e4m3' (got 'fp8e5m2')",
    ),
    _Refusal(
        rule="fp8 PV without fp8 K/V",
        change={"use_fp8_mfma_pv": True},
        py_reason="use_fp8_mfma_pv requires kv_storage_dtype='fp8e4m3'",
    ),
]
# The fastKV register-P spec's K single-buffer, V double-buffer, staggered-wait
# and ring rules (its accepted spec runs grouped-KV2 at block_m 128, tile 64).
_FASTKV_SPEC_RULES = [
    _Refusal(
        rule="single-K with grouped-KV2",
        change={"use_k_single_buffer": True},
        py_reason=(
            "use_k_single_buffer does not support grouped_kv2 (needs 2 K tiles "
            "resident for the dual-tile QK)"
        ),
    ),
    _Refusal(
        rule="single-K with Q larger than the K slot",
        change={"use_k_single_buffer": True, "use_grouped_kv2_softmax": False},
        py_reason=(
            "use_k_single_buffer requires block_m <= tile_size (Q must fit in the "
            "single K slot; got block_m=128, tile_size=64). Set use_q_direct_reg to "
            "lift this (Q is then gathered to VGPRs, never to the K slot)."
        ),
    ),
    _Refusal(
        rule="V double-buffer with grouped-KV2",
        change={"use_v_double_buffer": True},
        py_reason="use_v_double_buffer does not support grouped_kv2",
    ),
    _Refusal(
        rule="staggered wait without V double-buffer",
        change={"use_grouped_kv2_softmax": False, "use_staggered_iter_wait": True},
        py_reason="use_staggered_iter_wait requires use_v_double_buffer",
    ),
    _Refusal(
        rule="depth-3 ring with grouped-KV2",
        change={"kv_ring_depth": 3},
        py_reason="kv_ring_depth=3 does not support grouped_kv2",
    ),
]

# The gfx950 32x32x16 atom geometry and the transposed QK it needs.
_GFX950_32X32_RULES = [
    _Refusal(
        rule="32x32 atom per warp",
        change={"block_m_per_warp": 16},
        py_reason=(
            "use_mfma_32x32 requires one 32-row MFMA atom per warp - "
            "block_m_per_warp=16, expected 32"
        ),
    ),
    _Refusal(
        rule="32x32 whole tiles",
        change={"tile_size": 48},
        py_reason=(
            "use_mfma_32x32 requires whole 32-row tiles - tile_size=48 "
            "(block_size when unset), expected a multiple of 32"
        ),
    ),
    _Refusal(
        rule="32x32 head steps",
        change={"head_size": 72},
        py_reason=(
            "use_mfma_32x32 requires whole 16-element head steps - head_size=72, "
            "expected a multiple of 16"
        ),
    ),
    # Python runs these rules before the register-P ones; so must C++.
    _Refusal(
        rule="32x32 rules before register-P",
        change={"use_register_pv": True, "block_m_per_warp": 16},
        py_reason=(
            "use_mfma_32x32 requires one 32-row MFMA atom per warp - "
            "block_m_per_warp=16, expected 32"
        ),
    ),
    _Refusal(
        rule="transposed QK needs the 32x32 atom",
        change={"use_mfma_32x32": False},
        py_reason=(
            "use_transposed_qk_32x32 requires the 32x32 MFMA atom - "
            "use_mfma_32x32=False, expected True"
        ),
    ),
]

_GKV2_RULES = [
    _Refusal(
        rule="grouped-KV2 bf16 only",
        change={"dtype": "fp16"},
        py_reason=(
            "use_grouped_kv2_softmax v1 is restricted to bf16 - dtype='fp16', "
            "expected 'bf16'"
        ),
    ),
    _Refusal(
        rule="grouped-KV2 transposed 32x32",
        change={"use_transposed_qk_32x32": False},
        py_reason=(
            "use_grouped_kv2_softmax requires the transposed 32x32 R4 path - "
            "use_mfma_32x32=True, use_transposed_qk_32x32=False, expected both True"
        ),
    ),
    _Refusal(
        rule="grouped-KV2 sliding window",
        change={"sliding_window": 64},
        py_reason=(
            "use_grouped_kv2_softmax v1 does not support a sliding window - "
            "sliding_window=64, expected 0"
        ),
    ),
    _Refusal(
        rule="grouped-KV2 softcap",
        change={"has_softcap": True},
        py_reason=(
            "use_grouped_kv2_softmax v1 does not support softcap - "
            "has_softcap=True, expected False"
        ),
    ),
    _Refusal(
        rule="grouped-KV2 ALiBi",
        change={"use_alibi": True},
        py_reason=(
            "use_grouped_kv2_softmax v1 does not support ALiBi - use_alibi=True, "
            "expected False"
        ),
        fastkv_binding_carries=False,
    ),
    _Refusal(
        rule="grouped-KV2 QQ bias",
        change={"use_qq_bias": True},
        py_reason=(
            "use_grouped_kv2_softmax v1 does not support QQ bias - "
            "use_qq_bias=True, expected False"
        ),
        fastkv_binding_carries=False,
    ),
    _Refusal(
        rule="grouped-KV2 fp8 K/V",
        change=_FP8_KV,
        py_reason=(
            "use_grouped_kv2_softmax v1 does not support FP8 KV - "
            "kv_storage_dtype='fp8e4m3', expected None"
        ),
        fastkv_binding_carries=False,
    ),
    _Refusal(
        rule="early-V with grouped-KV2",
        change={"use_early_v_schedule": True},
        py_reason=(
            "use_early_v_schedule does not support grouped-KV2 softmax - "
            "use_grouped_kv2_softmax=True, expected False"
        ),
        fastkv_binding_carries=False,
    ),
    _Refusal(
        rule="early-V with fp8 K/V",
        change={
            "use_grouped_kv2_softmax": False,
            "use_early_v_schedule": True,
            **_FP8_KV,
        },
        py_reason=(
            "use_early_v_schedule v1 does not support FP8 KV - "
            "kv_storage_dtype='fp8e4m3', expected None"
        ),
        fastkv_binding_carries=False,
    ),
]


_VALU_R4_S1MASK = _Refusal(
    rule="VALU opts R4_s1mask path",
    change={"use_transposed_mask_once": False},
    py_reason=(
        "transposed softmax VALU opts require the R4_s1mask path - "
        "use_transposed_qk_32x32=True, use_transposed_scalar_state=True, "
        "use_transposed_mask_once=False, expected all True"
    ),
)
_VALU_RULES = [
    _VALU_R4_S1MASK,
    _Refusal(
        rule="VALU opts sliding window",
        change={"sliding_window": 64},
        py_reason=(
            "transposed softmax VALU opts do not support a sliding window - "
            "sliding_window=64, expected 0"
        ),
    ),
    _Refusal(
        rule="VALU opts softcap",
        change={"has_softcap": True},
        py_reason=(
            "transposed softmax VALU opts do not support softcap - "
            "has_softcap=True, expected False"
        ),
    ),
    _Refusal(
        rule="VALU opts ALiBi",
        change={"use_alibi": True},
        py_reason=(
            "transposed softmax VALU opts do not support ALiBi - "
            "use_alibi=True, expected False"
        ),
    ),
    _Refusal(
        rule="VALU opts QQ bias",
        change={"use_qq_bias": True},
        py_reason=(
            "transposed softmax VALU opts do not support QQ bias - "
            "use_qq_bias=True, expected False"
        ),
    ),
]


_VALU_GKV2 = _Refusal(
    rule="VALU opts grouped-KV2",
    change={"use_grouped_kv2_softmax": True},
    py_reason=(
        "transposed softmax VALU opts do not support grouped-KV2 softmax - "
        "use_grouped_kv2_softmax=True, expected False"
    ),
)


def _sub_knob_rule(field: str, fastkv_binding_carries: bool = True) -> _Refusal:
    """A transposed sub-knob turned on without the transposed QK."""
    return _Refusal(
        rule=f"{field} without the transposed QK",
        change={"use_transposed_qk_32x32": False, field: True},
        py_reason=(
            f"{field} requires use_transposed_qk_32x32 - "
            "use_transposed_qk_32x32=False, expected True"
        ),
        fastkv_binding_carries=fastkv_binding_carries,
    )


# gfx950 rules after the 32x32 ones, in the Python order. The fastKV binding
# does not pass use_transposed_invariant_hoist.
_GFX950_SUB_KNOB_RULES = [
    _sub_knob_rule("use_transposed_scalar_state"),
    _sub_knob_rule("use_transposed_invariant_hoist", fastkv_binding_carries=False),
    _sub_knob_rule("use_transposed_mask_once"),
    _sub_knob_rule("use_transposed_half_local_pv"),
    _Refusal(
        rule="skip-legacy-qreg without the 32x32 atom",
        change={
            "use_mfma_32x32": False,
            "use_transposed_qk_32x32": False,
            "use_mfma32_skip_legacy_qreg": True,
        },
        py_reason=(
            "use_mfma32_skip_legacy_qreg requires use_mfma_32x32 - "
            "use_mfma_32x32=False, expected True"
        ),
    ),
]
# The gfx942 spec refuses use_transposed_half_local_pv and the skip-legacy knob
# outright, so only these sub-knob rules reach the shared rule there.
_GFX942_SUB_KNOB_RULES = [
    _sub_knob_rule("use_transposed_scalar_state"),
    _sub_knob_rule("use_transposed_invariant_hoist"),
    _sub_knob_rule("use_transposed_mask_once"),
]
# Python runs the VALU opts rule before the fast descriptor's K/V read rule.
_GFX942_VALU_BEFORE_FAST_DESCRIPTOR = _Refusal(
    rule="VALU opts before the fast descriptor's K read",
    change={
        "use_fast_paged_kv_desc": True,
        "use_k_hbm_direct": True,
        "use_transposed_mask_once": False,
    },
    py_reason=_VALU_R4_S1MASK.py_reason,
)


class _Entry(NamedTuple):
    name: str
    spec_cls: type
    accepted: dict
    binding: str
    archs: tuple[str, ...]
    rules: list[_Refusal]


# The gfx942 builder admits gfx942 and gfx950; the gfx950 builders admit gfx950.
# The fastKV binding does not pass the VALU opts knob, so fastKV has no VALU rows.
_ENTRIES = [
    _Entry(
        "gfx950 tiled 2D",
        Gfx950Spec2D,
        _GFX950_GKV2,
        "gfx950_attention_tiled_2d",
        ("gfx950",),
        _GFX950_32X32_RULES + _GFX950_SUB_KNOB_RULES + _GKV2_RULES,
    ),
    _Entry(
        "gfx950 tiled 2D, VALU opts",
        Gfx950Spec2D,
        _GFX950_VALU,
        "gfx950_attention_tiled_2d",
        ("gfx950",),
        [*_VALU_RULES, _VALU_GKV2],
    ),
    _Entry(
        "gfx950 tiled 2D, spec rules",
        Gfx950Spec2D,
        _PROBLEM_64_8,
        "gfx950_attention_tiled_2d",
        ("gfx950",),
        _GFX950_SPEC_RULES,
    ),
    _Entry(
        "gfx950 tiled 2D, non-transposed 32x32",
        Gfx950Spec2D,
        _GFX950_WIDE32,
        "gfx950_attention_tiled_2d",
        ("gfx950",),
        [
            _Refusal(
                rule="additive bias without a bias site",
                change={"use_additive_bias": True},
                py_reason=(
                    "gfx950 tiled 2D additive bias failed - "
                    "use_transposed_qk_32x32=False with use_mfma_32x32=True, "
                    "expected True (the bias is added on the 16x16 and plain "
                    "transposed 32x32 score paths only)"
                ),
            )
        ],
    ),
    _Entry(
        "gfx950 tiled 2D, single-K",
        Gfx950Spec2D,
        _GFX950_SINGLE_K,
        "gfx950_attention_tiled_2d",
        ("gfx950",),
        _GFX950_SINGLE_K_RULES,
    ),
    _Entry(
        "gfx950 fastKV register-P",
        Gfx950Spec2D,
        _FASTKV_GKV2,
        "gfx950_attention_tiled_2d_fastkv_regp",
        ("gfx950",),
        [
            refusal
            for refusal in _GFX950_32X32_RULES + _GFX950_SUB_KNOB_RULES + _GKV2_RULES
            if refusal.fastkv_binding_carries
        ]
        + _FASTKV_SPEC_RULES,
    ),
    # The gfx942 spec refuses grouped-KV2 before its VALU rules, so no gfx942
    # grouped-KV2 VALU row.
    _Entry(
        "gfx942 tiled 2D, VALU opts",
        Gfx942Spec2D,
        _GFX942_VALU,
        "gfx942_attention_tiled_2d",
        ("gfx942", "gfx950"),
        [*_VALU_RULES, _GFX942_VALU_BEFORE_FAST_DESCRIPTOR],
    ),
    _Entry(
        "gfx942 tiled 2D",
        Gfx942Spec2D,
        _PROBLEM_64_8,
        "gfx942_attention_tiled_2d",
        ("gfx942", "gfx950"),
        _GFX942_SUB_KNOB_RULES,
    ),
]
# Each binding entry point builds through the same C++ entry.
_ENTRY_POINTS = ("lower_llvm", "serialize_ir", "verify")


@pytest.mark.parametrize(
    "spec_cls, accepted, binding, arch",
    [
        pytest.param(e.spec_cls, e.accepted, e.binding, arch, id=f"{e.name} on {arch}")
        for e in _ENTRIES
        for arch in e.archs
    ],
)
def test_2d_entries_build_the_accepted_specs(
    rocke_engine, spec_cls, accepted, binding, arch
):
    """The C++ entries build each accepted spec, so a refusal below is the rule's."""
    fields = dataclasses.asdict(spec_cls(**accepted))
    assert getattr(rocke_engine, f"{binding}_serialize_ir")(fields, arch)


def _assert_both_engines_refuse(
    rocke_engine, spec_cls, accepted, entry_point, arch, refusal
):
    # The C++ message is matched as a substring: the binding prefixes it with
    # the entry's "build failed:" context.
    accepted_spec = spec_cls(**accepted)
    with pytest.raises(ValueError) as py_err:
        dataclasses.replace(accepted_spec, **refusal.change)
    assert str(py_err.value) == refusal.py_reason
    refused_fields = {**dataclasses.asdict(accepted_spec), **refusal.change}
    cpp_reason = refusal.cpp_reason or refusal.py_reason
    with pytest.raises(RuntimeError, match=re.escape(cpp_reason)):
        getattr(rocke_engine, entry_point)(refused_fields, arch)


@pytest.mark.parametrize(
    "spec_cls, accepted, entry_point, arch, refusal",
    [
        pytest.param(
            e.spec_cls,
            e.accepted,
            f"{e.binding}_{entry_point}",
            arch,
            refusal,
            id=f"{e.name} {entry_point} on {arch}: {refusal.rule}",
        )
        for e in _ENTRIES
        for arch in e.archs
        for entry_point in _ENTRY_POINTS
        for refusal in e.rules
    ],
)
def test_2d_entries_refuse_the_spec_rules_like_python(
    rocke_engine, spec_cls, accepted, entry_point, arch, refusal
):
    """Python and the C++ entry refuse the changed spec with the same text."""
    _assert_both_engines_refuse(
        rocke_engine, spec_cls, accepted, entry_point, arch, refusal
    )


# The gfx942 spec refuses grouped-KV2 and the fp8 K/V cache in its first checks,
# whatever the target, with the same text in both engines.
_GFX942_GATE = (
    "gfx942 tiled-2D attention supports only the narrow 16x16x16 default path and "
    "the K=8 32x32x8 wide path; these are not available on gfx942: {knobs}"
)
_GFX942_FP8_KV = (
    "gfx942 tiled-2D attention does not support the fp8 K/V cache "
    "(its PV path uses ds_read_tr_b8, a gfx950-only transpose read)"
)


def _gfx942_refusal(rule, change, reason):
    return _Refusal(rule=rule, change=change, py_reason=reason, cpp_reason=reason)


_GFX942_REFUSALS = [
    _gfx942_refusal(
        "grouped-KV2",
        {"use_grouped_kv2_softmax": True},
        _GFX942_GATE.format(knobs="use_grouped_kv2_softmax"),
    ),
    _gfx942_refusal(
        "grouped-KV2 on the transposed 32x32 path",
        _GKV2_R4,
        _GFX942_GATE.format(knobs="use_mfma_32x32, use_grouped_kv2_softmax"),
    ),
    _gfx942_refusal(
        "early-V with grouped-KV2",
        {"use_grouped_kv2_softmax": True, "use_early_v_schedule": True},
        _GFX942_GATE.format(knobs="use_grouped_kv2_softmax"),
    ),
    _gfx942_refusal(
        "early-V with fp8 K/V",
        {"use_early_v_schedule": True, **_FP8_KV},
        _GFX942_FP8_KV,
    ),
]


@pytest.mark.parametrize(
    "entry_point, arch, refusal",
    [
        pytest.param(
            f"gfx942_attention_tiled_2d_{entry_point}",
            arch,
            refusal,
            id=f"{entry_point} on {arch}: {refusal.rule}",
        )
        for arch in ("gfx942", "gfx950")
        for entry_point in _ENTRY_POINTS
        for refusal in _GFX942_REFUSALS
    ],
)
def test_gfx942_2d_entry_refuses_grouped_kv2_and_fp8_kv_on_every_arch(
    rocke_engine, entry_point, arch, refusal
):
    """The gfx942 entry runs the gfx942 spec checks for every target, so the
    grouped-KV2 and early-V specs the gfx942 spec refuses are refused on both
    arches its builder admits."""
    _assert_both_engines_refuse(
        rocke_engine, Gfx942Spec2D, _PROBLEM_64_8, entry_point, arch, refusal
    )


@pytest.mark.parametrize(
    "accepted, change, reason",
    [
        pytest.param(
            _GFX950_GKV2,
            {"use_additive_bias": True},
            "gfx950 tiled 2D additive bias failed - use_grouped_kv2_softmax=True, "
            "expected False (the grouped-KV2 softmax does not add the bias)",
            id="grouped-KV2 additive bias",
        ),
        pytest.param(
            _GFX950_GKV2,
            {"use_additive_bias": True, "has_softcap": True},
            "use_grouped_kv2_softmax v1 does not support softcap - has_softcap=True, "
            "expected False",
            id="grouped-KV2 additive bias after the shared rules",
        ),
        pytest.param(
            _GFX950_VALU,
            {"use_additive_bias": True},
            "gfx950 tiled 2D additive bias failed - use_transposed_mask_limit=True, "
            "expected False (the bias is added on the 16x16 and plain transposed "
            "32x32 score paths only)",
            id="VALU opts additive bias",
        ),
        pytest.param(
            _GFX950_VALU,
            {"use_additive_bias": True, "use_alibi": True},
            "transposed softmax VALU opts do not support ALiBi - use_alibi=True, "
            "expected False",
            id="VALU opts additive bias after the shared rules",
        ),
    ],
)
def test_gfx950_2d_spec_refuses_additive_bias_with_shared_rule_knobs(
    accepted, change, reason
):
    """Additive bias is refused here after the shared rules. The C++ engine
    refuses the same configs with the same texts (the gfx950 tiled-2D parity
    emitter pins them for run_diff)."""
    with pytest.raises(ValueError) as py_err:
        dataclasses.replace(Gfx950Spec2D(**accepted), **change)
    assert str(py_err.value) == reason


# Truthy and falsy stand-ins that a read of the flag as a C bool would accept.
_NOT_BOOLS = ("false", 1, None, np.bool_(True))
# The same for a ``bool | None`` flag, where None is a value (the builder's choice).
_NOT_OPTIONAL_BOOLS = ("false", 1, np.bool_(True))

# The flags each C++ spec reader takes from the dict (rocke_engine_attention.cpp
# and rocke_engine.cpp), every one through dict_spec_flag or
# dict_spec_optional_flag. A flag of the Python spec that the C struct has no
# member for, or that the entry refuses as not ported yet, is not read, so the
# C++ entry cannot refuse it like Python.
_TILED_2D_NATIVE_FLAGS = frozenset(
    (
        "use_kq_lds_pad",
        "use_kq_xor_swizzle",
        "use_sinks",
        "has_softcap",
        "use_qq_bias",
        "use_alibi",
        "use_fp8_mfma_pv",
        "use_fp8_mfma_qk",
        "use_i64_kv_addr",
        "use_register_pv",
        "use_mfma_32x32",
        "use_transposed_qk_32x32",
        "use_transposed_scalar_state",
        "use_transposed_invariant_hoist",
        "use_transposed_mask_once",
        "use_grouped_kv2_softmax",
        "use_early_v_schedule",
        "use_fast_paged_kv_desc",
        "use_qblock_reverse",
        "emit_lse",
        "use_mfma_32x32x8",
        "use_q_major_grid",
        "use_transposed_half_local_pv",
        "use_transposed_mask_limit",
        "use_mfma32_skip_legacy_qreg",
        "use_agpr_alloc_zero",
        "use_k_single_buffer",
        "use_conflict_free_v",
        "use_conflict_free_v_ck_vlds",
        "use_conflict_free_v_store",
        "use_conflict_free_v_store_split",
        "use_global_load_lds_k",
        "use_iglp_opt",
        "use_k_sliced_ldsseq",
        "use_k_sliced_ring",
        "use_q_direct_global",
        "use_v_hbm_direct",
        "use_k_hbm_direct",
        "use_qk_pv_sched_group_barrier",
        "use_q_direct_reg",
        "use_q_reread",
        "use_sched_barrier",
        "use_softmax_mfma_interleave",
        "use_staggered_iter_wait",
        "use_v_double_buffer",
        "use_additive_bias",
        "use_mask_phase_split",
        "use_causal_mask_phase_split",
        "causal_top_left",
    )
)
_TILED_3D_NATIVE_FLAGS = frozenset(
    (
        "use_sinks",
        "has_softcap",
        "use_alibi",
        "use_qq_bias",
        "use_invariant_hoist",
        "use_wide_kv_load",
        "use_i64_kv_addr",
        "use_decode_grid",
        "use_kv_lds_swizzle",
        "use_wave_page_id_load",
        "emit_lse",
        "use_additive_bias",
        "causal_top_left",
    )
)
_UNIFIED_SCALAR_NATIVE_FLAGS = frozenset(
    ("use_sinks", "use_alibi", "use_qq_bias", "causal_top_left", "use_additive_bias")
)
_SELECTOR_PROBLEM_NATIVE_FLAGS = frozenset(
    (
        "emit_lse",
        "use_additive_bias",
        "causal_top_left",
        "use_sinks",
        "use_alibi",
        "use_qq_bias",
        "use_fp8",
    )
)
_WMMA_FMHA_FWD_V2_NATIVE_FLAGS = frozenset(
    (
        "lazy_rescale",
        "use_softcap",
        "use_sinks",
        "use_alibi",
        "use_qq_bias",
        "dense_q",
        "seqused_q",
        "wave_pair",
    )
)
_WMMA_FMHA_DECODE_NATIVE_FLAGS = frozenset(
    (
        "softcap",
        "sinks",
        "alibi",
        "qq_bias",
        "v_store_early",
        "prefetch",
        "lockstep",
        "fp8_cvt",
        "tanh_fast",
    )
)


def _assert_both_engines_refuse_the_flag(
    native_entry, spec, flag, arch, *, native_fields=None
):
    """``spec`` with ``flag`` set to each non-bool: the Python spec and the C++
    entry refuse it with the same ValueError text. ``native_fields`` is the dict
    the entry takes, when it is not the spec's own fields."""
    flags, optional_flags = annotated_bool_fields(type(spec))
    optional = flag in optional_flags
    assert optional or flag in flags, f"{flag} is not a flag of {type(spec).__name__}"
    for bad in _NOT_OPTIONAL_BOOLS if optional else _NOT_BOOLS:
        with pytest.raises(ValueError) as py_err:
            dataclasses.replace(spec, **{flag: bad})
        assert str(py_err.value) == bool_flag_refusal(
            flag, bad, what=type(spec).__name__, allow_none=optional
        )
        fields = dataclasses.asdict(spec) if native_fields is None else native_fields
        with pytest.raises(ValueError) as cpp_err:
            native_entry({**fields, flag: bad}, arch)
        assert str(cpp_err.value) == str(py_err.value)


def _flags_read_natively(spec, native_flags):
    """The flags of ``spec`` that its C++ entry reads, in field order."""
    flags, optional_flags = annotated_bool_fields(type(spec))
    return [flag for flag in flags + optional_flags if flag in native_flags]


# Each C++ entry, the Python spec its dict carries, the arches it builds for, the
# flags its reader takes, and the spec's flags it does not read (the C struct has
# no member for them, or the entry refuses them as not ported). Every flag of the spec
# is in one of the two sets (test_every_spec_flag_is_read_or_named_unread), so a
# new flag cannot go untested without a decision.
_FLAG_ENTRY_TABLE = (
    (
        Gfx942Spec2D(**_PROBLEM_64_8),
        "gfx942_attention_tiled_2d",
        ("gfx942", "gfx950"),
        _TILED_2D_NATIVE_FLAGS,
        frozenset(),
    ),
    (
        Gfx950Spec2D(**_GFX950_GKV2),
        "gfx950_attention_tiled_2d",
        ("gfx950",),
        _TILED_2D_NATIVE_FLAGS,
        frozenset(),
    ),
    (
        Gfx950Spec2D(**_FASTKV_GKV2),
        "gfx950_attention_tiled_2d_fastkv_regp",
        ("gfx950",),
        # The fastKV register-P entry reads the tiled 2D spec with the same reader.
        _TILED_2D_NATIVE_FLAGS,
        frozenset(),
    ),
    (
        Gfx942Spec3D(num_query_heads=8, num_kv_heads=2, num_segments=16, **_PROBLEM),
        "gfx942_attention_tiled_3d",
        ("gfx942",),
        _TILED_3D_NATIVE_FLAGS,
        frozenset(),
    ),
    (
        Gfx950Spec3D(num_query_heads=8, num_kv_heads=2, num_segments=16, **_PROBLEM),
        "gfx950_attention_tiled_3d",
        ("gfx950",),
        _TILED_3D_NATIVE_FLAGS,
        frozenset(),
    ),
    (
        _UNIFIED_PROBLEM,
        "attention_unified",
        ("gfx942", "gfx950"),
        _UNIFIED_SCALAR_NATIVE_FLAGS,
        frozenset(("emit_lse", "fp8_fnuz", "use_fp8")),
    ),
    (
        WmmaFmhaFwdV2Spec(layout="paged", page_block_size=16),
        "gfx1151_wmma_fmha_fwd_v2",
        ("gfx1151",),
        _WMMA_FMHA_FWD_V2_NATIVE_FLAGS,
        frozenset(),
    ),
    (
        WmmaFmhaDecodeSpec(head_size=128),
        "gfx1151_wmma_fmha_decode",
        ("gfx1151",),
        _WMMA_FMHA_DECODE_NATIVE_FLAGS,
        frozenset(),
    ),
    (
        _UNIFIED_PROBLEM,
        "gfx950_attn_tiled_spec_from_problem",
        ("gfx950",),
        _SELECTOR_PROBLEM_NATIVE_FLAGS,
        frozenset(("fp8_fnuz",)),
    ),
)


@pytest.mark.parametrize(
    "spec, binding, native_flags, unread",
    [
        pytest.param(spec, binding, native, unread, id=binding)
        for spec, binding, _, native, unread in _FLAG_ENTRY_TABLE
    ],
)
def test_every_spec_flag_is_read_or_named_unread(spec, binding, native_flags, unread):
    flags, optional_flags = annotated_bool_fields(type(spec))
    every = set(flags + optional_flags)
    assert unread <= every, f"{binding}: not flags of the spec: {unread - every}"
    assert not unread & native_flags, f"{binding}: both read and unread"
    assert every - native_flags == unread, (
        f"{binding}: decide whether the C++ reader takes "
        f"{sorted(every - native_flags - unread)} (a new flag)"
    )


_SPEC_FLAG_ENTRIES = [
    pytest.param(spec, binding, arch, flag, id=f"{binding} on {arch}: {flag}")
    for spec, binding, archs, native_flags, _ in _FLAG_ENTRY_TABLE
    if binding != "gfx950_attn_tiled_spec_from_problem"
    for arch in archs
    for flag in _flags_read_natively(spec, native_flags)
]


@pytest.mark.parametrize("entry", _ENTRY_POINTS)
@pytest.mark.parametrize("spec, binding, arch, flag", _SPEC_FLAG_ENTRIES)
def test_entries_refuse_a_non_bool_spec_flag_like_python(
    rocke_engine, spec, binding, arch, flag, entry
):
    _assert_both_engines_refuse_the_flag(
        getattr(rocke_engine, f"{binding}_{entry}"), spec, flag, arch
    )


@pytest.mark.parametrize(
    "flag", _flags_read_natively(_UNIFIED_PROBLEM, _SELECTOR_PROBLEM_NATIVE_FLAGS)
)
def test_cpp_selector_refuses_a_non_bool_problem_flag_like_python(rocke_engine, flag):
    _assert_both_engines_refuse_the_flag(
        rocke_engine.gfx950_attn_tiled_spec_from_problem,
        _UNIFIED_PROBLEM,
        flag,
        "gfx950",
    )


@pytest.mark.parametrize("bad", _NOT_BOOLS)
@pytest.mark.parametrize(
    "binding, spec_cls, reduce_cls",
    [
        ("gfx942_attention_tiled_3d", Gfx942Spec3D, Gfx942ReduceSpec),
        ("gfx950_attention_tiled_3d", Gfx950Spec3D, Gfx950ReduceSpec),
    ],
    ids=["gfx942", "gfx950"],
)
def test_3d_entries_refuse_a_non_bool_reduce_emit_lse_like_python(
    rocke_engine, binding, spec_cls, reduce_cls, bad
):
    """The dict carries the split-KV reduce spec's ``emit_lse`` as
    ``reduce_emit_lse``; a non-bool is refused as that spec refuses its own."""
    arch = binding.split("_", 1)[0]
    segment = spec_cls(num_query_heads=8, num_kv_heads=2, num_segments=16, **_PROBLEM)
    with pytest.raises(ValueError) as py_err:
        reduce_cls(
            head_size=segment.head_size,
            num_query_heads=segment.num_query_heads,
            num_kv_heads=segment.num_kv_heads,
            dtype=segment.dtype,
            num_segments=segment.num_segments,
            emit_lse=bad,
        )
    assert str(py_err.value) == bool_flag_refusal(
        "emit_lse", bad, what=reduce_cls.__name__
    )
    fields = {**dataclasses.asdict(segment), "reduce_emit_lse": bad}
    with pytest.raises(ValueError) as cpp_err:
        getattr(rocke_engine, f"{binding}_lower_llvm")(fields, arch)
    assert str(cpp_err.value) == str(py_err.value)


@pytest.mark.parametrize("bad", _NOT_BOOLS)
def test_gfx950_3d_entry_refuses_a_non_bool_reduce_use_scalar_reduce_like_python(
    rocke_engine, bad
):
    """The dict carries the gfx950 split-KV reduce spec's ``use_scalar_reduce``
    as ``reduce_use_scalar_reduce``; a non-bool is refused like Python."""
    segment = Gfx950Spec3D(
        num_query_heads=8, num_kv_heads=2, num_segments=16, **_PROBLEM
    )
    with pytest.raises(ValueError) as py_err:
        Gfx950ReduceSpec(
            head_size=segment.head_size,
            num_query_heads=segment.num_query_heads,
            num_kv_heads=segment.num_kv_heads,
            dtype=segment.dtype,
            num_segments=segment.num_segments,
            use_scalar_reduce=bad,
        )
    assert str(py_err.value) == bool_flag_refusal(
        "use_scalar_reduce", bad, what=Gfx950ReduceSpec.__name__
    )
    fields = {**dataclasses.asdict(segment), "reduce_use_scalar_reduce": bad}
    with pytest.raises(ValueError) as cpp_err:
        rocke_engine.gfx950_attention_tiled_3d_lower_llvm(fields, "gfx950")
    assert str(cpp_err.value) == str(py_err.value)


def test_gfx942_3d_entry_refuses_reduce_use_scalar_reduce(rocke_engine):
    """gfx942 shares rocke_unified_attention_reduce_tiled_spec_t but does not
    implement use_scalar_reduce; setting it must fail loudly with the Python
    reason rather than kernel_name encode failure or being ignored."""
    segment = Gfx942Spec3D(
        num_query_heads=8, num_kv_heads=2, num_segments=16, **_PROBLEM
    )
    reduce_spec = Gfx950ReduceSpec(
        head_size=segment.head_size,
        num_query_heads=segment.num_query_heads,
        num_kv_heads=segment.num_kv_heads,
        dtype=segment.dtype,
        num_segments=segment.num_segments,
        use_scalar_reduce=True,
    )
    with pytest.raises(ValueError) as py_err:
        build_gfx950_reduce_3d(reduce_spec, arch="gfx942")
    fields = {**dataclasses.asdict(segment), "reduce_use_scalar_reduce": True}
    with pytest.raises(RuntimeError) as cpp_err:
        rocke_engine.gfx942_attention_tiled_3d_lower_llvm(fields, "gfx942")
    assert str(py_err.value) in str(cpp_err.value)
    bad_fields = {**dataclasses.asdict(segment), "reduce_use_scalar_reduce": 1}
    with pytest.raises(ValueError, match="use_scalar_reduce"):
        rocke_engine.gfx942_attention_tiled_3d_lower_llvm(bad_fields, "gfx942")


def test_gfx950_3d_entry_refuses_reduce_use_scalar_reduce_on_gfx942_like_python(
    rocke_engine,
):
    """The gfx950 reduce builder accepts arch='gfx942' for default reduce, but
    must refuse use_scalar_reduce=True on gfx942 with the exact Python error."""
    segment = Gfx950Spec3D(
        num_query_heads=8, num_kv_heads=2, num_segments=16, **_PROBLEM
    )
    reduce_spec = Gfx950ReduceSpec(
        head_size=segment.head_size,
        num_query_heads=segment.num_query_heads,
        num_kv_heads=segment.num_kv_heads,
        dtype=segment.dtype,
        num_segments=segment.num_segments,
        use_scalar_reduce=True,
    )
    with pytest.raises(ValueError) as py_err:
        build_gfx950_reduce_3d(reduce_spec, arch="gfx942")
    off_fields = {**dataclasses.asdict(segment), "reduce_use_scalar_reduce": False}
    assert rocke_engine.gfx950_attention_tiled_3d_reduce_lower_llvm(
        off_fields, "gfx942"
    )
    fields = {**dataclasses.asdict(segment), "reduce_use_scalar_reduce": True}
    with pytest.raises(RuntimeError) as cpp_err:
        rocke_engine.gfx950_attention_tiled_3d_reduce_lower_llvm(fields, "gfx942")
    assert str(py_err.value) in str(cpp_err.value)


# The FMHA entries take the common spec's fields flattened beside the shape.
_FMHA_FIELDS = {
    "head_size": 64,
    "num_query_heads": 8,
    "num_kv_heads": 8,
    "seqlen_q": 128,
    "seqlen_k": 128,
    "dtype": "f16",
}
_FMHA_COMMON = FmhaCommonSpec(
    shape=FmhaShape(head_size=64, num_query_heads=8, num_kv_heads=8), dtype="f16"
)


@pytest.mark.parametrize("entry", _ENTRY_POINTS)
@pytest.mark.parametrize(
    "binding", ("fmha_fwd_fp8", "fmha_bwd", "fmha_head_grouping", "sage_attention")
)
@pytest.mark.parametrize("flag", annotated_bool_fields(FmhaCommonSpec)[0])
def test_fmha_entries_refuse_a_non_bool_common_flag_like_python(
    rocke_engine, flag, binding, entry
):
    _assert_both_engines_refuse_the_flag(
        getattr(rocke_engine, f"{binding}_{entry}"),
        _FMHA_COMMON,
        flag,
        "gfx942",
        native_fields=_FMHA_FIELDS,
    )


@pytest.mark.parametrize("entry", _ENTRY_POINTS)
def test_vsa_sparse_entry_refuses_a_non_bool_flag_like_python(rocke_engine, entry):
    _assert_both_engines_refuse_the_flag(
        getattr(rocke_engine, f"sparse_attention_{entry}"),
        VsaSparseSpec(common=_FMHA_COMMON, seqlen_q=128, seqlen_k=128),
        "use_wave_ballot_scatter",
        "gfx942",
        native_fields={**_FMHA_FIELDS, "kind": "vsa"},
    )


def test_gfx942_2d_i64_refuses_a_wave_part_that_crosses_pages_like_python():
    # D96 rows in 2-token pages: a wave moves 128 halves per copy, which does
    # not divide a 192-half page.
    spec = Gfx942Spec2D(
        num_query_heads=32,
        num_kv_heads=8,
        num_warps=1,
        tile_size=16,
        use_i64_kv_addr=True,
        **{**_PROBLEM, "head_size": 96, "block_size": 2},
    )
    with pytest.raises(
        ValueError, match="need a wave's part of a copy in one page"
    ) as py_err:
        build_gfx942_2d(spec, arch="gfx942")
    rocke_engine = import_or_skip_until("rocke_engine", BUILD_VARIANT)
    # The binding raises a refused lowering as a RuntimeError carrying the text.
    with pytest.raises(RuntimeError) as cpp_err:
        rocke_engine.gfx942_attention_tiled_2d_lower_llvm(
            dataclasses.asdict(spec), "gfx942"
        )
    assert str(py_err.value) in str(cpp_err.value)


def test_gfx942_2d_i64_cfvst_refuses_calls_that_span_pages_like_python():
    # 8-token pages with whole pages per copy, so the pre-loop accepts the
    # spec and the cfvst loader refuses its 16-token load calls.
    spec = Gfx942Spec2D(
        num_query_heads=32,
        num_kv_heads=8,
        num_warps=4,
        block_m_per_warp=32,
        tile_size=64,
        use_mfma_32x32x8=True,
        use_transposed_qk_32x32=True,
        use_conflict_free_v_store=True,
        use_i64_kv_addr=True,
        **{**_PROBLEM, "head_size": 64, "block_size": 8},
    )
    with pytest.raises(ValueError, match="within one page") as py_err:
        build_gfx942_2d(spec, arch="gfx942")
    rocke_engine = import_or_skip_until("rocke_engine", BUILD_VARIANT)
    # The binding raises a refused lowering as a RuntimeError carrying the text.
    with pytest.raises(RuntimeError) as cpp_err:
        rocke_engine.gfx942_attention_tiled_2d_lower_llvm(
            dataclasses.asdict(spec), "gfx942"
        )
    assert str(py_err.value) in str(cpp_err.value)


def test_scalar_unified_entry_refuses_a_window_past_i32_far_like_python(rocke_engine):
    """The problem refuses a window at or past I32_FAR when it is constructed,
    and every C++ scalar unified entry refuses it with the same text before
    building; the largest window below it builds."""
    fields = dataclasses.asdict(_UNIFIED_PROBLEM)
    kept = {**fields, "sliding_window": I32_FAR - 1}
    assert rocke_engine.attention_unified_serialize_ir(kept, "gfx950")
    for window in _FAR_WINDOWS:
        with pytest.raises(ValueError) as py_err:
            dataclasses.replace(_UNIFIED_PROBLEM, sliding_window=window)
        assert str(py_err.value) == sliding_window_past_i32_far_reason(window)
        for entry in _ENTRY_POINTS:
            with pytest.raises(RuntimeError) as cpp_err:
                getattr(rocke_engine, f"attention_unified_{entry}")(
                    {**fields, "sliding_window": window}, "gfx950"
                )
            assert str(py_err.value) in str(cpp_err.value), entry


class _FmhaWindowEntry(NamedTuple):
    binding: str
    # The fields the binding reads beside the common ones.
    fields: dict[str, Any]
    # A valid spec of the family around the given common spec.
    make: Callable[[FmhaCommonSpec], Any]
    # The family's (spec, arch) -> (ok, reason) validator.
    is_valid: Callable[[Any, str], tuple[bool, str]]
    # Whether the binding's lower entry reports the builder's refusal text
    # (the others report only that the build failed).
    lower_reports_reason: bool


# GQA heads: the head-grouping spec needs more query than KV heads.
_FMHA_GQA_FIELDS = {**_FMHA_FIELDS, "num_kv_heads": 2}
_FMHA_GQA_COMMON = FmhaCommonSpec(
    shape=FmhaShape(head_size=64, num_query_heads=8, num_kv_heads=2), dtype="f16"
)
_QK_SCALE = QkScaleSpec(
    layout="per_block", scale_block=16, stride_batch=128, stride_head=8, stride_block=1
)
_SEQ = {"seqlen_q": 128, "seqlen_k": 128}
_FMHA_WINDOW_ENTRIES = (
    _FmhaWindowEntry(
        "fmha_appendkv",
        {"batch": 1},
        lambda c: fmha_appendkv.FmhaAppendKvSpec(common=c, batch=1),
        fmha_appendkv.is_valid_spec,
        True,
    ),
    _FmhaWindowEntry(
        "fmha_bwd",
        {},
        lambda c: fmha_bwd.FmhaBwdSpec(common=c, **_SEQ),
        fmha_bwd.is_valid_spec,
        False,
    ),
    _FmhaWindowEntry(
        "fmha_fwd_fp8",
        {},
        lambda c: fmha_fwd_fp8.FmhaFwdFp8Spec(common=c, **_SEQ),
        fmha_fwd_fp8.is_valid_spec,
        True,
    ),
    _FmhaWindowEntry(
        "fmha_head_grouping",
        {},
        lambda c: fmha_head_grouping.FmhaFwdHeadGroupingSpec(common=c, **_SEQ),
        fmha_head_grouping.is_valid_spec,
        False,
    ),
    _FmhaWindowEntry(
        "fmha_mfma",
        {},
        lambda c: fmha_mfma.FmhaMfmaSpec(common=c, **_SEQ),
        fmha_mfma.is_valid_spec,
        False,
    ),
    _FmhaWindowEntry(
        "fmha_paged_prefill",
        {"page_block_size": 16, "max_blocks_per_seq": 8, "batch": 1},
        lambda c: fmha_paged_prefill.FmhaFwdPagedPrefillSpec(
            common=c, page_block_size=16, max_blocks_per_seq=8, batch=1
        ),
        fmha_paged_prefill.is_valid_spec,
        False,
    ),
    _FmhaWindowEntry(
        "fmha_splitkv_decode",
        {"batch": 1, "num_segments": 4},
        lambda c: fmha_splitkv_decode.FmhaFwdSplitKvDecodeSpec(
            common=c, batch=1, num_segments=4
        ),
        fmha_splitkv_decode.is_valid_spec,
        True,
    ),
    _FmhaWindowEntry(
        "fmha_varlen",
        {"max_seqlen_q": 128, "max_seqlen_k": 128, "batch": 1},
        lambda c: fmha_varlen.FmhaFwdVarlenSpec(
            common=c, max_seqlen_q=128, max_seqlen_k=128, batch=1
        ),
        fmha_varlen.is_valid_spec,
        True,
    ),
    _FmhaWindowEntry(
        "sage_attention",
        {},
        lambda c: sage_attention.SageAttentionSpec(
            common=c,
            quant_mode="i8_fp8_bf16",
            q_scale=_QK_SCALE,
            k_scale=_QK_SCALE,
            **_SEQ,
        ),
        sage_attention.is_valid_spec,
        True,
    ),
    _FmhaWindowEntry(
        "sparse_attention",
        {"kind": "jenga"},
        lambda c: sparse_attention.JengaSparseSpec(common=c, **_SEQ),
        sparse_attention.is_valid_jenga_spec,
        False,
    ),
    _FmhaWindowEntry(
        "sparse_attention",
        {"kind": "vsa"},
        lambda c: sparse_attention.VsaSparseSpec(common=c, **_SEQ),
        sparse_attention.is_valid_vsa_spec,
        False,
    ),
)


def _fmha_entry_id(entry: _FmhaWindowEntry) -> str:
    kind = entry.fields.get("kind")
    return f"{entry.binding}_{kind}" if kind else entry.binding


# Every FMHA mask mode, read from the type that lists them: the window cap
# holds in each, not only in "sliding_window", the mode whose mask reads the
# window.
_FMHA_MASK_MODES = get_args(FmhaMaskMode)


@pytest.mark.parametrize("entry", _FMHA_WINDOW_ENTRIES, ids=_fmha_entry_id)
@pytest.mark.parametrize("mask_mode", _FMHA_MASK_MODES)
def test_fmha_specs_refuse_a_window_past_i32_far(entry, mask_mode):
    """Every FMHA-family validator runs validate_common_spec, which refuses a
    window at or past I32_FAR with the shared reason in every mask mode; a
    window of 1 and the largest window below I32_FAR are accepted."""
    common = dataclasses.replace(_FMHA_GQA_COMMON, mask_mode=mask_mode)

    def verdict(window: int) -> tuple[bool, str]:
        spec = entry.make(dataclasses.replace(common, sliding_window=window))
        return entry.is_valid(spec, "gfx950")

    assert verdict(1) == (True, "ok")
    assert verdict(I32_FAR - 1) == (True, "ok")
    for window in _FAR_WINDOWS:
        assert verdict(window) == (False, sliding_window_past_i32_far_reason(window))


@pytest.mark.parametrize("entry", _FMHA_WINDOW_ENTRIES, ids=_fmha_entry_id)
@pytest.mark.parametrize("mask_mode", _FMHA_MASK_MODES)
def test_fmha_entries_refuse_a_window_past_i32_far_like_python(
    rocke_engine, entry, mask_mode
):
    """Every C++ FMHA-family entry runs rocke_fmha_validate_common_spec, so in
    every mask mode it refuses a window at or past I32_FAR and lowers a window
    of 1 and the largest window below I32_FAR, through the same entry; an entry
    whose binding reports the refusal carries the Python text."""
    fields = {**_FMHA_GQA_FIELDS, **entry.fields, "mask_mode": mask_mode}
    lower = getattr(rocke_engine, f"{entry.binding}_lower_llvm")
    for kept_window in (1, I32_FAR - 1):
        assert lower({**fields, "sliding_window": kept_window}, "gfx950")
    for window in _FAR_WINDOWS:
        with pytest.raises(RuntimeError) as cpp_err:
            lower({**fields, "sliding_window": window}, "gfx950")
        expected = (
            sliding_window_past_i32_far_reason(window)
            if entry.lower_reports_reason
            else f"rocke_engine.{entry.binding}_lower_llvm build failed"
        )
        assert expected in str(cpp_err.value)
