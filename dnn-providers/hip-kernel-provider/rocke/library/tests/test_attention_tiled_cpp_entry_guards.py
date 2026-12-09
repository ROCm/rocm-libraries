# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The C++ tiled-attention entries refuse what the Python builders refuse, with
the same reason, instead of crashing.

* A zero or non-dividing head pair: the 2D ``_new`` entries used to fail at
  naming before initialising the builder, and the caller then freed that
  uninitialised builder (signal 11).
* fastKV register-P on gfx942: the body is gfx950-only, so the C++ builder must
  refuse it as Python does rather than emit gfx950 MFMA for gfx942.
* gfx942 2D i64 K/V addressing: i64 has no whole-cache loader, so both
  engines refuse rather than emit 32-bit offsets into a larger cache. The
  pre-loop refuses copies where a wave's part crosses a page; the cfvst V
  loader, inside the KV loop, refuses a load call that spans pages.
* ALiBi with sinks or LSE output off the top-left diagonal: the specs refuse
  the pairs the unified dispatch gate refuses, so a direct caller cannot build
  them either.
* A fused ALiBi mode (the term folded into the scale op or the QK
  accumulator) where softcap or a score bias sits between the scale and the
  term, or on a 32x32 QK no fused variant implements: only post_score runs.

Each case's Python half runs without the ``rocke_engine`` binding (an
installed build); only the comparison with the C engine needs it. The C twin's
own refusals are checked by ``platform/tests/instances/tiled_attention_entry_guards.cpp``.
"""

from __future__ import annotations

import dataclasses

import pytest
from kernels.gfx942.attention_tiled_2d import (
    UnifiedAttention2DTiledSpec as Gfx942Spec2D,
    build_unified_attention_2d_tiled as build_gfx942_2d,
)
from kernels.gfx942.attention_tiled_3d import (
    UnifiedAttention3DTiledSpec as Gfx942Spec3D,
    reduce_spec_for as gfx942_reduce_spec_for,
)
from kernels.gfx950.attention_tiled_2d import (
    UnifiedAttention2DTiledSpec as Gfx950Spec2D,
)
from kernels.gfx950.attention_tiled_3d import (
    UnifiedAttention3DTiledSpec as Gfx950Spec3D,
    reduce_spec_for as gfx950_reduce_spec_for,
)
from kernels.gfx950.attention_tiled_2d_fastkv_regp import (
    build_unified_attention_2d_fastkv_register_p,
    make_fastkv_register_p_spec,
)

_PROBLEM = {
    "head_size": 128,
    "block_size": 16,
    "dtype": "bf16",
    "use_sinks": False,
    "sliding_window": 0,
    "has_softcap": False,
}


@pytest.mark.parametrize(
    "arch, spec_cls",
    [("gfx942", Gfx942Spec2D), ("gfx950", Gfx950Spec2D)],
)
@pytest.mark.parametrize(
    "heads, reason",
    [((32, 0), "must be > 0"), ((32, 6), "must be divisible by num_kv_heads")],
)
def test_2d_entry_refuses_bad_head_counts_like_python(arch, spec_cls, heads, reason):
    hq, hkv = heads
    spec = spec_cls(num_query_heads=hq, num_kv_heads=hkv, **_PROBLEM)
    with pytest.raises(ValueError, match=reason) as py_err:
        spec.kernel_name()
    rocke_engine = pytest.importorskip("rocke_engine")
    lower = getattr(rocke_engine, f"{arch}_attention_tiled_2d_lower_llvm")
    with pytest.raises(Exception) as cpp_err:
        lower(dataclasses.asdict(spec), arch)
    assert str(py_err.value) in str(cpp_err.value)


def test_fastkv_register_p_entry_refuses_gfx942_like_python():
    spec = make_fastkv_register_p_spec(
        Gfx950Spec2D(
            num_query_heads=64,
            num_kv_heads=8,
            **{**_PROBLEM, "head_size": 64, "block_size": 32},
        )
    )
    with pytest.raises(ValueError, match="gfx950 kernel") as py_err:
        build_unified_attention_2d_fastkv_register_p(spec, arch="gfx942")
    rocke_engine = pytest.importorskip("rocke_engine")
    with pytest.raises(Exception) as cpp_err:
        rocke_engine.gfx950_attention_tiled_2d_fastkv_regp_lower_llvm(
            dataclasses.asdict(spec), "gfx942"
        )
    assert str(py_err.value) in str(cpp_err.value)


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
    rocke_engine = pytest.importorskip("rocke_engine")
    with pytest.raises(Exception) as cpp_err:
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
    rocke_engine = pytest.importorskip("rocke_engine")
    with pytest.raises(Exception) as cpp_err:
        rocke_engine.gfx942_attention_tiled_2d_lower_llvm(
            dataclasses.asdict(spec), "gfx942"
        )
    assert str(py_err.value) in str(cpp_err.value)


# gfx942 has no top-left diagonal. Its split-KV LSE is the reduce kernel's,
# refused with ALiBi by reduce_spec_for, not by the segment spec: see
# test_split_kv_lse_reduce_refuses_alibi_off_the_top_left_diagonal_like_python.
_ALIBI_OFF_TOP_LEFT = [
    ("gfx942", "2d", Gfx942Spec2D, {}, "use_sinks"),
    ("gfx942", "2d", Gfx942Spec2D, {}, "emit_lse"),
    ("gfx942", "3d", Gfx942Spec3D, {"num_segments": 4}, "use_sinks"),
    ("gfx950", "2d", Gfx950Spec2D, {}, "use_sinks"),
    ("gfx950", "2d", Gfx950Spec2D, {}, "emit_lse"),
    ("gfx950", "3d", Gfx950Spec3D, {"num_segments": 4}, "use_sinks"),
    ("gfx950", "3d", Gfx950Spec3D, {"num_segments": 4}, "emit_lse"),
]


@pytest.mark.parametrize("arch, dim, spec_cls, extra, flag", _ALIBI_OFF_TOP_LEFT)
def test_tiled_spec_refuses_alibi_pairs_off_the_top_left_diagonal_like_python(
    arch, dim, spec_cls, extra, flag
):
    kw = dict(_PROBLEM, num_query_heads=8, num_kv_heads=8, use_alibi=True, **extra)
    fields = {**dataclasses.asdict(spec_cls(**kw)), flag: True}
    with pytest.raises(ValueError, match="only defined on the top-left") as py_err:
        spec_cls(**{**kw, flag: True})
    if "causal_top_left" in fields:
        spec_cls(**{**kw, flag: True}, causal_top_left=True)
    rocke_engine = pytest.importorskip("rocke_engine")
    lower = getattr(rocke_engine, f"{arch}_attention_tiled_{dim}_lower_llvm")
    with pytest.raises(Exception) as cpp_err:
        lower(fields, arch)
    assert str(py_err.value) in str(cpp_err.value)


@pytest.mark.parametrize(
    "arch, spec_cls, reduce_spec_for",
    [
        ("gfx942", Gfx942Spec3D, gfx942_reduce_spec_for),
        ("gfx950", Gfx950Spec3D, gfx950_reduce_spec_for),
    ],
)
def test_split_kv_lse_reduce_refuses_alibi_off_the_top_left_diagonal_like_python(
    arch, spec_cls, reduce_spec_for
):
    kw = dict(_PROBLEM, num_query_heads=8, num_kv_heads=8, num_segments=4)
    spec = spec_cls(**kw, use_alibi=True)
    with pytest.raises(ValueError, match="ALiBi with LSE output") as py_err:
        reduce_spec_for(spec, emit_lse=True)
    reduce_spec_for(spec_cls(**kw), emit_lse=True)
    rocke_engine = pytest.importorskip("rocke_engine")
    lower = getattr(rocke_engine, f"{arch}_attention_tiled_3d_lower_llvm")
    with pytest.raises(Exception) as cpp_err:
        lower({**dataclasses.asdict(spec), "reduce_emit_lse": True}, arch)
    assert str(py_err.value) in str(cpp_err.value)


_NON_TRANSPOSED_32X32 = {
    "gfx942": dict(
        head_size=128,
        block_size=64,
        num_query_heads=32,
        num_kv_heads=8,
        num_warps=2,
        tile_size=64,
        block_m_per_warp=32,
        use_mfma_32x32x8=True,
    ),
    "gfx950": dict(
        head_size=64,
        block_size=32,
        num_query_heads=32,
        num_kv_heads=32,
        tile_size=64,
        block_m_per_warp=32,
        use_mfma_32x32=True,
    ),
}


@pytest.mark.parametrize(
    "arch, spec_cls", [("gfx942", Gfx942Spec2D), ("gfx950", Gfx950Spec2D)]
)
@pytest.mark.parametrize("mode", ["pre_qk", "post_qk", "pre_qk_invariant"])
@pytest.mark.parametrize(
    "case, reason",
    [
        ("softcap", "is not supported on softcap"),
        ("qq_bias", "is not supported with QQ"),
        ("non_transposed_32x32", "is not supported on the non-transposed 32x32"),
    ],
)
def test_fused_alibi_mode_refusals_like_python(arch, spec_cls, mode, case, reason):
    if case == "non_transposed_32x32":
        kw = {**_PROBLEM, **_NON_TRANSPOSED_32X32[arch]}
    else:
        kw = dict(_PROBLEM, num_query_heads=8, num_kv_heads=8)
        kw["has_softcap" if case == "softcap" else "use_qq_bias"] = True
    post_score = spec_cls(**kw, use_alibi=True, alibi_mode="post_score")
    with pytest.raises(ValueError, match=f"alibi_mode={mode} {reason}") as py_err:
        spec_cls(**kw, use_alibi=True, alibi_mode=mode)
    rocke_engine = pytest.importorskip("rocke_engine")
    lower = getattr(rocke_engine, f"{arch}_attention_tiled_2d_lower_llvm")
    with pytest.raises(Exception) as cpp_err:
        lower({**dataclasses.asdict(post_score), "alibi_mode": mode}, arch)
    assert str(py_err.value) in str(cpp_err.value)
