# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""ALiBi in the unified paged attention kernels (tiled 2D and split-KV 3D) on
gfx942 / gfx950, vs an FP32 paged reference.

The term is ``slope * (key - query)`` with the query at its diagonal position,
hipDNN's definition on the top-left diagonal; there the LSE is checked too. Slopes
are built in (hipDNN's per-head formula) or read from a caller tensor. Launches
from numpy arrays copied to ``DeviceArray``s (no torch).
"""

from __future__ import annotations

import itertools
import math
from dataclasses import replace

import kernels.common.attention_unified as au
import numpy as np
import pytest
from dispatch.attention.common import AttentionTuningSpec
from dispatch.attention.gfx942_unified import GFX942_TUNING_VARIANTS
from dispatch.attention.gfx950_unified import GFX950_TUNING_VARIANTS
from dispatch.attention.unified_rules import canonicalize_tuning_spec
from kernels.common._attention_alibi import ALIBI_MODES
from kernels.common.attention_unified import (
    UnifiedAttentionProblem,
    run_unified_attention_torch,
)
from rocke.numeric.sdpa_reference import alibi_slopes
from rocke.runtime.device_array import DeviceArray
from rocke.tests.gpu import current_device_arch_in

from ._attention_paged_reference import (
    decode_half,
    encode_half,
    paged_attention_reference_with_lse,
)
from ._attention_unified_support import random_half

# Each distinct kernel compiles once per process, so the tests that pass the same
# kernel-selecting parameters share a CI shard (rocke.tests.ctest_shard).
pytestmark = [
    pytest.mark.gpu,
    pytest.mark.rocke_shard_group(
        "backend", "name", "mode", "case", "q_lens", "kv_lens"
    ),
]


@pytest.fixture
def arch():
    return current_device_arch_in(
        ("gfx942", "gfx950"), "the unified ALiBi numeric lane"
    )


def _tolerance(dtype):
    return 2e-2 if dtype == "fp16" else 4e-2


def _inputs(q_lens, kv_lens, hq, hkv, d, bs, dtype, external, seed):
    """Random paged Q/K/V with a shuffled block table, the slopes the reference
    uses and the bottom-right ALiBi problem (built-in slopes unless
    ``external``). Everything is float32 values rounded to ``dtype``."""
    rng = np.random.default_rng(seed)
    total_q, num_seqs = sum(q_lens), len(q_lens)
    max_blocks = max(1, max((kl + bs - 1) // bs for kl in kv_lens))
    num_blocks = num_seqs * max_blocks + 3
    q = random_half(rng, (total_q, hq, d), dtype)
    kc = random_half(rng, (num_blocks, bs, hkv, d), dtype)
    vc = random_half(rng, (num_blocks, bs, hkv, d), dtype)
    bt = (
        rng.permutation(num_blocks)[: num_seqs * max_blocks]
        .reshape(num_seqs, max_blocks)
        .astype(np.int32)
    )
    slopes = np.asarray(alibi_slopes(hq), dtype=np.float32)
    if external:
        # Not the built-in vector, so a kernel ignoring the tensor fails.
        slopes = np.ascontiguousarray(slopes[::-1])
    problem = UnifiedAttentionProblem(
        total_q=total_q,
        num_seqs=num_seqs,
        num_query_heads=hq,
        num_kv_heads=hkv,
        head_size=d,
        block_size=bs,
        max_seqlen_q=max(q_lens),
        max_seqlen_k=max(kv_lens),
        dtype=dtype,
        num_kv_blocks=num_blocks,
        use_alibi=True,
        right_bound=0,
        # COMGR, which every test environment has: the cases check the kernels,
        # not the route the automatic choice takes for long prefills.
        compile_backend="llvm",
    )
    return rng, q, kc, vc, bt, slopes, problem


def _reference(q, kc, vc, bt, q_lens, kv_lens, scale, *, slopes, sinks, top_left, **kw):
    """Per-sequence FP32 O ``[total_q, hq, d]`` and LSE ``[total_q, hq]``."""
    outs, lses = [], []
    start = 0
    for i, (ql, kl) in enumerate(zip(q_lens, kv_lens)):
        o, lse = paged_attention_reference_with_lse(
            q[start : start + ql],
            kc,
            vc,
            kl,
            bt[i],
            scale,
            score_bias=_alibi_bias(slopes, ql, kl, top_left),
            sinks=sinks,
            top_left=top_left,
            **kw,
        )
        outs.append(o)
        lses.append(lse)
        start += ql
    return np.concatenate(outs), np.concatenate(lses)


def _alibi_bias(slopes, q_len, kv_len, top_left):
    """hipDNN's term ``slope * (k - diag)``, ``diag`` the query's own diagonal
    position. The shared ``alibi_score_bias`` is row-independent (AITER's form):
    the same O, but an LSE (and a sink's weight) off by ``slope * row``."""
    diag = np.arange(q_len, dtype=np.float64)[:, None]
    if not top_left:
        diag = diag + (kv_len - q_len)
    offsets = np.arange(kv_len, dtype=np.float64)[None, :] - diag
    return np.asarray(slopes, dtype=np.float64)[:, None, None] * offsets[None]


def _transposed32_tuning_spec(problem, arch, knobs, alibi_mode):
    backend = au._select_2d_compile_backend(problem, arch)
    tuning_spec, why = None, "no gfx950 transposed32 variant"
    for variant in GFX950_TUNING_VARIANTS:
        if variant.codepath != "transposed32" or variant.compile_backend != backend:
            continue
        tuning_spec, why = canonicalize_tuning_spec(problem, variant, knobs)
        if tuning_spec is not None:
            break
    assert tuning_spec is not None, why
    spec = tuning_spec.kernel_spec
    assert spec.use_alibi and all(getattr(spec, k) == v for k, v in knobs.items())
    if alibi_mode == "auto":
        return tuning_spec
    return replace(tuning_spec, kernel_spec=replace(spec, alibi_mode=alibi_mode))


def _run_case(
    arch,
    q_lens,
    kv_lens,
    *,
    backend,
    hq=12,
    hkv=4,
    d=128,
    bs=16,
    dtype="bf16",
    top_left=False,
    lse=False,
    external=False,
    sinks=False,
    alibi_mode="auto",
    family=None,
    window=0,
    off_kernel=False,
    softcap=0.0,
    skip_default_mode=False,
    tuned_4warp=False,
    knobs=None,
    seed=0,
):
    """``family``: a 2D spec flag the dispatched kernel must set (or
    ``_PER_SCORE_ADD``, or the mode it defaults to), so the case runs the path
    it names; ``alibi_mode`` forces that arm on it. ``off_kernel``: run ALiBi on
    the kernel the problem without ALiBi dispatches to (a path dispatch keeps
    ALiBi off).
    ``skip_default_mode``: skip when ``alibi_mode`` is the family's default,
    which the default-mode test already runs. ``tuned_4warp``: run the spec a
    tuned or pinned selection of the gfx942 4-warp GQA variant builds.
    ``knobs``: run the spec a tuned or pinned selection of the gfx950 transposed
    32x32 variant with these knobs builds, on ``alibi_mode``."""
    rng, q, kc, vc, bt, slopes, problem = _inputs(
        q_lens, kv_lens, hq, hkv, d, bs, dtype, external, seed
    )
    problem = replace(
        problem,
        use_sinks=sinks,
        causal_top_left=top_left,
        emit_lse=lse,
        sliding_window=window,
        softcap=softcap,
    )
    sink_values = random_half(rng, (hq,), dtype) if sinks else None
    tuning_spec = None
    if tuned_4warp:
        (variant,) = [
            v for v in GFX942_TUNING_VARIANTS if v.builder_kind == "gfx942_4warp_gqa"
        ]
        tuning_spec, why = canonicalize_tuning_spec(problem, variant, {})
        assert tuning_spec is not None, why
        assert tuning_spec.builder_kind == "gfx942_4warp_gqa"
        assert tuning_spec.kernel_spec.use_alibi
    elif knobs is not None:
        tuning_spec = _transposed32_tuning_spec(problem, arch, knobs, alibi_mode)
    elif family is not None or alibi_mode != "auto" or off_kernel:
        assert au.select_auto_path(problem, arch) == "2d"
        if off_kernel:
            spec = replace(
                au._tiled_spec_from_problem(replace(problem, use_alibi=False), arch),
                use_alibi=True,
            )
        else:
            spec = au._tiled_spec_from_problem(problem, arch)
        if family in ALIBI_MODES:
            assert spec.resolved_alibi_mode == family, spec.kernel_name()
        elif family == _4WARP:
            assert au._gfx942_4warp_fast(problem, arch), spec.kernel_name()
        elif family is not None:
            assert getattr(spec, family), f"{spec.kernel_name()} is not on {family}"
        if skip_default_mode and alibi_mode == spec.resolved_alibi_mode:
            pytest.skip(f"{alibi_mode} is the family default")
        if alibi_mode != "auto" or off_kernel:
            tuning_spec = AttentionTuningSpec(
                path="2d",
                arch=arch,
                builder_kind="tiled",
                compile_backend=au._select_2d_compile_backend(problem, arch),
                candidate_name="alibi_mode",
                tuning_id=alibi_mode,
                kernel_spec=replace(spec, alibi_mode=alibi_mode),
                num_kv_blocks=problem.num_kv_blocks,
            )
    out = DeviceArray(encode_half(np.full(q.shape, np.nan), dtype), dtype)
    lse_buf = (
        DeviceArray(np.full((problem.total_q, hq, 1), np.nan, np.float32))
        if lse
        else None
    )
    scale = 1.0 / math.sqrt(d)
    run_unified_attention_torch(
        problem=problem,
        q=DeviceArray(encode_half(q, dtype), dtype),
        k=DeviceArray(encode_half(kc, dtype), dtype),
        v=DeviceArray(encode_half(vc, dtype), dtype),
        out=out,
        cu_seqlens_q=DeviceArray(
            np.array([0, *itertools.accumulate(q_lens)], np.int32)
        ),
        seqused_k=DeviceArray(np.array(kv_lens, np.int32)),
        softmax_scale=scale,
        block_table=DeviceArray(bt),
        softcap=softcap,
        sinks=DeviceArray(encode_half(sink_values, dtype), dtype) if sinks else None,
        backend=backend,
        alibi_slopes=DeviceArray(slopes) if external else None,
        lse=lse_buf,
        tuning_spec=tuning_spec,
    )
    o_ref, lse_ref = _reference(
        q,
        kc,
        vc,
        bt,
        q_lens,
        kv_lens,
        scale,
        slopes=slopes,
        sinks=sink_values,
        sliding_window=window,
        softcap=softcap,
        top_left=top_left,
    )
    tol = _tolerance(dtype)
    assert np.abs(decode_half(out.values(), dtype) - o_ref).max() < tol
    if lse:
        finite = np.isfinite(lse_ref)
        got = lse_buf.values().reshape(lse_ref.shape)
        assert np.abs(got[finite] - lse_ref[finite]).max() < tol


_SHAPES = [
    ([1, 1, 1, 1], [4096, 777, 1500, 2049]),  # decode, ragged KV
    ([4, 2], [3000, 1029]),  # spec-decode
    ([128], [128]),  # prefill, s_q == s_kv
    ([96, 64], [300, 64]),  # chunked prefill
]


@pytest.mark.parametrize("external", [False, True], ids=["builtin", "external"])
@pytest.mark.parametrize("backend", ["tiled", "3d"])
@pytest.mark.parametrize("q_lens,kv_lens", _SHAPES)
def test_bottom_right(arch, backend, q_lens, kv_lens, external):
    _run_case(arch, q_lens, kv_lens, backend=backend, external=external)


@pytest.mark.parametrize("backend", ["tiled", "3d"])
@pytest.mark.parametrize(
    "q_lens,kv_lens",
    [([128], [128]), ([96, 64], [300, 64]), ([160, 64], [96, 64])],  # last: q > kv
)
def test_top_left_with_lse(arch, backend, q_lens, kv_lens):
    current_device_arch_in(("gfx950",), "top-left ALiBi in the unified kernels")
    _run_case(arch, q_lens, kv_lens, backend=backend, top_left=True, lse=True)


# The paths that kept the per-score add from before the mode arms.
_PER_SCORE_ADD = "post_score"
# The modes fused into the scale op or the QK accumulator; the mode tests run
# them on paths with another default (the mask-limit softmax refuses
# post_score, which the per-score-add families cover).
_FUSED_MODES = sorted(set(ALIBI_MODES) - {_PER_SCORE_ADD})
# The gfx942 4-warp GQA kernels (a dispatch route, not a spec flag).
_4WARP = "4-warp"

# gfx950 tiled 2D families ALiBi reaches through dispatch: (case kwargs, the spec
# flag of the family). Square prefill rows keep both diagonals equal.
_GFX950_FAMILIES = {
    "combo": (
        dict(q_lens=[512], kv_lens=[512], hq=64, hkv=8, d=64, bs=32),
        "use_transposed_mask_limit",
    ),
    "d128 single batch": (
        dict(q_lens=[1024], kv_lens=[1024], hq=32, hkv=8, bs=64),
        "use_transposed_mask_limit",
    ),
    "d128 multi batch": (
        dict(q_lens=[512, 384], kv_lens=[700, 384], hq=32, hkv=8, bs=64),
        "use_transposed_mask_limit",
    ),
    "d192 single batch": (
        dict(q_lens=[1024], kv_lens=[1024], hq=32, hkv=8, d=192, bs=64),
        "use_transposed_mask_limit",
    ),
    "d256 cohort": (
        dict(q_lens=[1024, 512], kv_lens=[1024, 600], hq=16, hkv=2, d=256),
        "use_mask_phase_split",
    ),
    "register-P": (
        dict(q_lens=[64, 48], kv_lens=[200, 48], hq=8, hkv=8, d=64, bs=32),
        "use_register_pv",
    ),
}


def _gfx950_only():
    current_device_arch_in(("gfx950",), "the ALiBi mode arms of the tiled 2D kernel")


@pytest.mark.parametrize("name", list(_GFX950_FAMILIES))
def test_gfx950_family_default_mode(arch, name):
    _gfx950_only()
    kw, family = _GFX950_FAMILIES[name]
    _run_case(arch, backend="tiled", family=family, **kw)


@pytest.mark.parametrize("mode", _FUSED_MODES)
@pytest.mark.parametrize("name", ["d128 multi batch", "d256 cohort", "register-P"])
def test_gfx950_modes(arch, name, mode):
    _gfx950_only()
    kw, family = _GFX950_FAMILIES[name]
    _run_case(
        arch,
        backend="tiled",
        family=family,
        alibi_mode=mode,
        skip_default_mode=True,
        **kw,
    )


def test_gfx950_register_p_post_score(arch):
    _gfx950_only()
    kw, family = _GFX950_FAMILIES["register-P"]
    _run_case(arch, backend="tiled", family=family, alibi_mode="post_score", **kw)


@pytest.mark.parametrize("mode", ALIBI_MODES)
def test_gfx950_grouped_kv2(arch, mode):
    # Dispatch keeps ALiBi off grouped_kv2; a tuned or pinned selection reaches it.
    _gfx950_only()
    _run_case(
        arch,
        [512, 200],
        [512, 300],
        backend="tiled",
        hq=32,
        hkv=8,
        d=64,
        bs=32,
        knobs={"use_grouped_kv2_softmax": True},
        alibi_mode=mode,
    )


def test_softcap_then_alibi(arch):
    # Softcap sits between the scale and the ALiBi term, so a softcap problem
    # takes the per-score add (the mode arms refuse softcap). Square prefill on
    # gfx942 so both diagonals agree; a small cap makes the order visible.
    if arch == "gfx950":
        kw = dict(q_lens=[96, 64], kv_lens=[300, 64], top_left=True)
    else:
        kw = dict(q_lens=[512], kv_lens=[512], hq=32, hkv=8, bs=32, dtype="fp16")
    _run_case(arch, backend="tiled", family=_PER_SCORE_ADD, softcap=2.0, **kw)


@pytest.mark.parametrize(
    "case,mode",
    [
        ("combo", "auto"),
        ("combo", "pre_qk_invariant"),
        ("per-score add", "auto"),
    ],
)
def test_sinks_on_the_top_left_diagonal(arch, case, mode):
    _gfx950_only()
    if case == "combo":
        kw, family = dict(_GFX950_FAMILIES["combo"][0]), "use_transposed_mask_limit"
        kw.update(q_lens=[320], kv_lens=[512])
    else:
        kw, family = dict(q_lens=[96, 64], kv_lens=[300, 64]), _PER_SCORE_ADD
    _run_case(
        arch,
        backend="tiled",
        top_left=True,
        sinks=True,
        family=family,
        alibi_mode=mode,
        **kw,
    )


# gfx942 tiled 2D families ALiBi reaches through dispatch. Bottom-right causal, the
# only band the gfx942 kernels have; the reference anchors on the same diagonal.
_GFX942_FAMILIES = {
    "x8 single buffer": (
        dict(q_lens=[1024, 512], kv_lens=[1024, 700], hq=32, hkv=8, bs=64),
        "use_transposed_mask_limit",
    ),
    "x8 ring": (
        dict(q_lens=[1024], kv_lens=[1024], hq=32, hkv=8, bs=64, dtype="fp16"),
        "use_transposed_mask_limit",
    ),
    "x8 q direct": (
        dict(q_lens=[2048], kv_lens=[2048], hq=64, hkv=8, d=64, bs=32),
        "use_transposed_mask_limit",
    ),
    # Block size 64 keeps D192 off the 4-warp cohort.
    "x8 d192": (
        dict(q_lens=[1024], kv_lens=[1024], hq=32, hkv=8, d=192, bs=64),
        "use_mfma_32x32x8",
    ),
    "4-warp d256": (
        dict(q_lens=[1024, 512], kv_lens=[1024, 600], hq=16, hkv=2, d=256),
        _4WARP,
    ),
    "4-warp d192": (
        dict(q_lens=[700], kv_lens=[900], hq=32, hkv=8, d=192, bs=32),
        _4WARP,
    ),
    "4-warp window head fold": (
        dict(q_lens=[600, 300], kv_lens=[1500, 300], hq=32, hkv=8, window=512),
        _4WARP,
    ),
    "4-warp window": (
        dict(q_lens=[900], kv_lens=[1300], hq=32, hkv=4, window=256),
        _4WARP,
    ),
    "4-warp window bs64": (
        dict(q_lens=[900], kv_lens=[1300], hq=32, hkv=8, bs=64, window=256),
        _4WARP,
    ),
    "16x16 short": (
        dict(q_lens=[512], kv_lens=[512], hq=32, hkv=8, bs=64, dtype="fp16"),
        "post_qk",
    ),
    "16x16 short bf16": (
        dict(q_lens=[512], kv_lens=[512], hq=32, hkv=8, bs=64),
        "post_qk",
    ),
    "16x16 short block 32": (
        dict(q_lens=[512], kv_lens=[512], hq=32, hkv=8, bs=32, dtype="fp16"),
        _PER_SCORE_ADD,
    ),
}


def _gfx942_only():
    current_device_arch_in(("gfx942",), "the gfx942 tiled 2D families")


@pytest.mark.parametrize("name", list(_GFX942_FAMILIES))
def test_gfx942_family_default_mode(arch, name):
    _gfx942_only()
    kw, family = _GFX942_FAMILIES[name]
    _run_case(arch, backend="tiled", family=family, **kw)


@pytest.mark.parametrize("mode", _FUSED_MODES)
@pytest.mark.parametrize("name", ["x8 single buffer", "x8 d192", "16x16 short"])
def test_gfx942_modes(arch, name, mode):
    _gfx942_only()
    kw, family = _GFX942_FAMILIES[name]
    _run_case(
        arch,
        backend="tiled",
        family=family,
        alibi_mode=mode,
        skip_default_mode=True,
        **kw,
    )


@pytest.mark.parametrize("mode", ["auto", *ALIBI_MODES])
def test_gfx942_register_p(arch, mode):
    # Dispatch keeps ALiBi off register-P on gfx942; the kernel applies it all
    # the same.
    _gfx942_only()
    _run_case(
        arch,
        [512, 200],
        [512, 300],
        backend="tiled",
        hq=32,
        hkv=8,
        bs=64,
        off_kernel=True,
        family="use_register_pv",
        alibi_mode=mode,
        skip_default_mode=True,
    )


@pytest.mark.parametrize("external", [False, True], ids=["builtin", "external"])
def test_gfx942_4warp_tuning_variant(arch, external):
    # The family cases reach the 4-warp body through auto dispatch; a tuned or
    # pinned selection reaches it through this variant, whose capability admits
    # ALiBi.
    _gfx942_only()
    kw, _ = _GFX942_FAMILIES["4-warp d256"]
    _run_case(arch, backend="tiled", tuned_4warp=True, external=external, **kw)


def test_sinks_on_the_top_left_diagonal_split_kv(arch):
    _gfx950_only()
    _run_case(arch, [4, 2], [3000, 1029], backend="3d", top_left=True, sinks=True)
