# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Where a biased gfx942 / gfx950 problem routes, pinned without a GPU.

The numeric lane (``test_attention_additive_bias_numeric.py``) is GPU only, so a
selector change that moved one of its cases onto another score path or compile
backend would go unnoticed in CI. The route is a pure function of the problem, so
this file pins it for every 2D case of that lane on both arches, and the knobs
the bias must set on the two gfx950 transposed 32x32 cohorts. It also pins that
the builders with no bias score site (fastKV register-P, the scalar 2D and 3D
kernels) refuse a biased spec, since nothing routes a biased problem to them.
"""

import re
from dataclasses import replace

import pytest
from kernels import UnifiedAttentionProblem
from kernels.common.attention_unified import (
    UnifiedAttention2DSpec,
    UnifiedAttention3DSpec,
    _select_2d_compile_backend,
    _tiled_spec_from_problem,
    build_unified_attention_2d,
    build_unified_attention_3d,
    supports_native_unified_attention,
)
from rocke.tests.lanes import BUILD_VARIANT, import_or_skip_until

from .test_attention_additive_bias_numeric import (
    _BLOCK_SIZE,
    _CASES,
    _COMBO_HEADS,
    _COMBO_SEQ_LENS,
    _EXTRA_CASES,
    _HEAD_SIZE,
    _HEADS,
)

# arch -> case -> {dtype: (score path, compile backend)}.
_GFX950_ROUTES = {
    "tiled": {"fp16": ("16x16", "llvm"), "bf16": ("16x16", "llvm")},
    "tiled_long": {"fp16": ("transposed32", "llvm"), "bf16": ("transposed32", "llvm")},
    "tiled_long_1seq": {
        "fp16": ("transposed32", "llvm"),
        "bf16": ("transposed32", "llvm"),
    },
    "tiled_long_hipcc": {
        "fp16": ("transposed32", "hipcc"),
        "bf16": ("transposed32", "hipcc"),
    },
    "tiled_softcap": {"fp16": ("16x16", "llvm"), "bf16": ("16x16", "llvm")},
    "tiled_window": {"fp16": ("16x16", "llvm"), "bf16": ("16x16", "llvm")},
    "tiled_window_1seq": {
        "fp16": ("transposed32", "llvm"),
        "bf16": ("transposed32", "llvm"),
    },
}
_ROUTES = {
    "gfx950": _GFX950_ROUTES,
    # gfx942 serves every bias problem on its narrow 16x16 path, LLVM-direct.
    "gfx942": {
        case: {dtype: ("16x16", "llvm") for dtype in ("fp16", "bf16")}
        for case in _GFX950_ROUTES
    },
}

# With bias, the transposed 32x32 combo cohorts keep mask-once and mask-limit off.
_BIAS_KNOBS = {"use_transposed_mask_once": False, "use_transposed_mask_limit": False}


def _problem(seq_lens, hq, hkv, dtype, *, head_size, block_size, **fields):
    """The problem the numeric lane builds for these sequences."""
    max_q = max(q for q, _ in seq_lens)
    max_k = max(k for _, k in seq_lens)
    return UnifiedAttentionProblem(
        total_q=sum(q for q, _ in seq_lens),
        num_seqs=len(seq_lens),
        num_query_heads=hq,
        num_kv_heads=hkv,
        head_size=head_size,
        block_size=block_size,
        max_seqlen_q=max_q,
        max_seqlen_k=max_k,
        dtype=dtype,
        use_additive_bias=True,
        num_kv_blocks=len(seq_lens) * -(-max_k // block_size),
        **fields,
    )


def _route(problem, arch="gfx950"):
    spec = _tiled_spec_from_problem(problem, arch)
    assert spec.use_additive_bias
    if spec.use_mfma_32x32 and spec.use_transposed_qk_32x32:
        assert spec.block_m_per_warp == 32
        path = "transposed32"
    elif spec.use_mfma_32x32:
        path = "32x32"
    else:
        path = "16x16"
    return (path, _select_2d_compile_backend(problem, arch)), spec


def _seq_lens_and_features(case):
    if case in _CASES:
        return _CASES[case][1], {}
    return _EXTRA_CASES[case][1], _EXTRA_CASES[case][2]


@pytest.mark.parametrize("arch", sorted(_ROUTES))
def test_every_2d_numeric_case_has_a_pinned_route(arch):
    cases = {**_CASES, **_EXTRA_CASES}
    tiled = {c for c, spec in cases.items() if spec[0] == "tiled"}
    assert tiled == set(_ROUTES[arch])


@pytest.mark.parametrize("heads", sorted(_HEADS))
@pytest.mark.parametrize("dtype", ["fp16", "bf16"])
@pytest.mark.parametrize("case", sorted(_GFX950_ROUTES))
@pytest.mark.parametrize("arch", sorted(_ROUTES))
def test_numeric_case_route(arch, case, dtype, heads):
    seq_lens, features = _seq_lens_and_features(case)
    hq, hkv = _HEADS[heads]
    problem = _problem(
        seq_lens,
        hq,
        hkv,
        dtype,
        head_size=_HEAD_SIZE,
        block_size=_BLOCK_SIZE,
        softcap=float(features.get("softcap", 0.0)),
        sliding_window=int(features.get("sliding_window", 0)),
    )
    route, _ = _route(problem, arch)
    assert route == _ROUTES[arch][case][dtype]


@pytest.mark.parametrize("heads", sorted(_COMBO_HEADS))
def test_combo_cohort_route_and_knobs(heads):
    # d64 / block 32 / GQA-8 bf16 prefill: the transposed 32x32 combo stack.
    hq, hkv = _COMBO_HEADS[heads]
    problem = _problem(_COMBO_SEQ_LENS, hq, hkv, "bf16", head_size=64, block_size=32)
    route, spec = _route(problem)
    assert route == ("transposed32", "llvm")
    assert spec.use_transposed_scalar_state
    assert spec.use_mfma32_skip_legacy_qreg
    for knob, want in _BIAS_KNOBS.items():
        assert getattr(spec, knob) == want, knob


@pytest.mark.parametrize("head_size", [64, 128])
def test_fp8_single_batch_cohort_route_and_knobs(head_size):
    # fp8 K/V single batch (block 64, 64/8 heads): the transposed 32x32 combo,
    # with the bias turning its mask-once / mask-limit opts off.
    problem = _problem(
        [(384, 640)], 64, 8, "bf16", head_size=head_size, block_size=64, use_fp8=True
    )
    route, spec = _route(problem)
    assert route[0] == "transposed32"
    assert spec.kv_storage_dtype == "fp8e4m3"
    for knob, want in _BIAS_KNOBS.items():
        assert getattr(spec, knob) == want, knob


@pytest.mark.parametrize(
    ("use_mfma_32x32", "use_transposed_qk_32x32", "adds_bias"),
    [(False, False, True), (True, True, True), (True, False, False)],
    ids=["16x16", "transposed_32x32", "non_transposed_32x32"],
)
def test_the_spec_takes_a_bias_exactly_where_the_score_path_adds_it(
    use_mfma_32x32, use_transposed_qk_32x32, adds_bias
):
    """``score_path_adds_bias`` is the rule dispatch declares ``attn_bias``
    from; the spec must agree with it on every score path, so a geometry
    without a bias site is refused wherever its spec is built."""
    from kernels import UnifiedAttention2DTiledSpec
    from kernels.gfx950.attention_tiled_2d import score_path_adds_bias

    spec = UnifiedAttention2DTiledSpec(
        head_size=64,
        block_size=32,
        num_query_heads=64,
        num_kv_heads=8,
        dtype="bf16",
        use_sinks=False,
        sliding_window=0,
        has_softcap=False,
        num_warps=4,
        tile_size=64,
        block_m_per_warp=32,
        use_mfma_32x32=use_mfma_32x32,
        use_transposed_qk_32x32=use_transposed_qk_32x32,
    )
    assert (
        score_path_adds_bias(
            use_mfma_32x32=use_mfma_32x32,
            use_transposed_qk_32x32=use_transposed_qk_32x32,
        )
        is adds_bias
    )
    if adds_bias:
        assert replace(spec, use_additive_bias=True).use_additive_bias
        return
    with pytest.raises(
        ValueError,
        match=re.escape(
            "gfx950 tiled 2D additive bias failed - use_transposed_qk_32x32=False "
            "with use_mfma_32x32=True, expected True (the bias is added on the "
            "16x16 and plain transposed 32x32 score paths only)"
        ),
    ):
        replace(spec, use_additive_bias=True)


def test_fastkv_register_p_rejects_additive_bias():
    """The fastKV register-P wrapper has no bias score site, so the wrapper
    itself refuses a biased spec; the same spec without bias builds."""
    from kernels import UnifiedAttention2DTiledSpec
    from kernels.gfx950.attention_tiled_2d_fastkv_regp import (
        build_unified_attention_2d_fastkv_register_p,
    )

    # The fastKV parity family's base, with mask-once off: the spec refuses
    # bias with mask-once before the wrapper is reached.
    spec = UnifiedAttention2DTiledSpec(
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
        use_additive_bias=True,
    )
    with pytest.raises(
        ValueError, match="fastKV register-P experiment does not support additive bias"
    ):
        build_unified_attention_2d_fastkv_register_p(spec, arch="gfx950")
    build_unified_attention_2d_fastkv_register_p(
        replace(spec, use_additive_bias=False), arch="gfx950"
    )


@pytest.mark.parametrize(
    ("entry", "config", "reason"),
    [
        (
            "gfx950_attention_tiled_2d_fastkv_regp_lower_llvm",
            {"use_transposed_mask_once": False},
            "fastKV register-P experiment does not support additive bias",
        ),
        (
            "attention_unified_lower_llvm",
            {
                "head_size": 128,
                "block_size": 16,
                "num_query_heads": 8,
                "num_kv_heads": 2,
                "total_q": 64,
                "max_seqlen_q": 64,
                "max_seqlen_k": 64,
                "num_seqs": 1,
                "dtype": "bf16",
            },
            (
                "scalar 2D kernel: additive bias runs on the gfx942/gfx950 tiled "
                "kernels only"
            ),
        ),
    ],
)
def test_native_builders_refuse_additive_bias(entry, config, reason):
    # The C++ fastKV and scalar builders take no bias. Through the rocke_engine
    # binding (built with ROCKE_BUILD_PYBIND=ON; CI does not build it) a biased
    # config must hit their reject, not build a kernel that drops the bias.
    engine = import_or_skip_until("rocke_engine", BUILD_VARIANT)
    lower = getattr(engine, entry)
    assert lower(config, "gfx950")
    with pytest.raises(RuntimeError, match=reason):
        lower({**config, "use_additive_bias": True}, "gfx950")


@pytest.mark.parametrize("kind", ["2D", "3D"])
def test_scalar_builders_refuse_additive_bias(kind):
    # The scalar kernels have no bias score site. Their public builders must
    # refuse a biased problem, as the C++ ones do, not emit a kernel that
    # silently drops the bias.
    def problem(bias):
        return UnifiedAttentionProblem(
            total_q=64,
            num_seqs=1,
            num_query_heads=8,
            num_kv_heads=2,
            head_size=128,
            block_size=16,
            max_seqlen_q=64,
            max_seqlen_k=64,
            dtype="bf16",
            use_additive_bias=bias,
        )

    def build(bias):
        if kind == "2D":
            return build_unified_attention_2d(
                UnifiedAttention2DSpec(problem=problem(bias))
            )
        return build_unified_attention_3d(
            UnifiedAttention3DSpec(problem=problem(bias), num_segments=8)
        )

    assert build(False).name
    reason = (
        f"scalar {kind} kernel: additive bias runs on the gfx942/gfx950 tiled "
        "kernels only"
    )
    with pytest.raises(ValueError, match=reason):
        build(True)
    if kind == "2D":
        assert supports_native_unified_attention(problem(True), "gfx950") == (
            False,
            reason,
        )
