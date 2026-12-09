# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""ALiBi in the unified paged attention kernels (tiled 2D and split-KV 3D) on
gfx942 / gfx950, vs an FP32 paged reference.

The term is ``slope * (key - query)`` with the query at its diagonal position,
hipDNN's definition on the top-left diagonal; there the LSE is checked too. Slopes
are built in (hipDNN's per-head formula) or read from a caller tensor.
"""

import math
from dataclasses import replace

import kernels.common.attention_unified as au
import pytest
from dispatch.attention.common import AttentionTuningSpec
from dispatch.attention.gfx942_unified import GFX942_TUNING_VARIANTS
from dispatch.attention.unified_rules import canonicalize_tuning_spec
from kernels.common._attention_alibi import ALIBI_MODES
from kernels.common.attention_unified import (
    UnifiedAttentionProblem,
    run_unified_attention_torch,
)
from rocke.numeric.sdpa_reference import alibi_slopes

from _gpu_gate import gpu_arch, requires_gpu

# No module-level skip: a file that collects nothing makes pytest exit 5, a CTest
# failure; without torch ``requires_gpu`` skips each case instead.
try:
    import torch
except ImportError:
    torch = None
if torch is not None:
    from _unified_paged_reference import paged_inputs, paged_reference


_ARCH = gpu_arch()
pytestmark = [pytest.mark.gpu, requires_gpu("gfx942", "gfx950")]


def _tolerance(dtype):
    return 2e-2 if dtype == "fp16" else 4e-2


def _inputs(q_lens, kv_lens, hq, hkv, d, bs, dtype, external, seed):
    """Random paged Q/K/V with a shuffled block table, the slopes the reference
    uses and the bottom-right ALiBi problem (built-in slopes unless
    ``external``)."""
    g, tdt, q, kc, vc, bt, cu, seqused, num_blocks = paged_inputs(
        q_lens, kv_lens, hq, hkv, d, bs, dtype, seed
    )
    total_q, num_seqs = sum(q_lens), len(q_lens)
    slopes = torch.tensor(alibi_slopes(hq), dtype=torch.float32, device="cuda")
    if external:
        # Not the built-in vector, so a kernel ignoring the tensor fails.
        slopes = slopes.flip(0).contiguous()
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
    )
    return g, tdt, q, kc, vc, bt, cu, seqused, slopes, problem


def _run_case(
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
    seed=0,
):
    """``family``: a 2D spec flag the dispatched kernel must set (or
    ``_PER_SCORE_ADD``, or the mode it defaults to), so the case runs the path
    it names; ``alibi_mode`` forces that arm on it. ``off_kernel``: run ALiBi on the kernel the problem
    without ALiBi dispatches to (a path dispatch keeps ALiBi off).
    ``skip_default_mode``: skip when ``alibi_mode`` is the family's default,
    which the default-mode test already runs. ``tuned_4warp``: run the spec a
    tuned or pinned selection of the gfx942 4-warp GQA variant builds."""
    g, tdt, q, kc, vc, bt, cu, seqused, slopes, problem = _inputs(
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
    sink_t = torch.randn(hq, device="cuda", dtype=tdt, generator=g) if sinks else None
    tuning_spec = None
    if tuned_4warp:
        (variant,) = [
            v for v in GFX942_TUNING_VARIANTS if v.builder_kind == "gfx942_4warp_gqa"
        ]
        tuning_spec, why = canonicalize_tuning_spec(problem, variant, {})
        assert tuning_spec is not None, why
        assert tuning_spec.builder_kind == "gfx942_4warp_gqa"
        assert tuning_spec.kernel_spec.use_alibi
    elif family is not None or alibi_mode != "auto" or off_kernel:
        assert au.select_auto_path(problem, _ARCH) == "2d"
        if off_kernel:
            spec = replace(
                au._tiled_spec_from_problem(replace(problem, use_alibi=False), _ARCH),
                use_alibi=True,
            )
        else:
            spec = au._tiled_spec_from_problem(problem, _ARCH)
        if family in ALIBI_MODES:
            assert spec.resolved_alibi_mode == family, spec.kernel_name()
        elif family == _4WARP:
            assert au._gfx942_4warp_fast(problem, _ARCH), spec.kernel_name()
        elif family is not None:
            assert getattr(spec, family), f"{spec.kernel_name()} is not on {family}"
        if skip_default_mode and alibi_mode == spec.resolved_alibi_mode:
            pytest.skip(f"{alibi_mode} is the family default")
        if alibi_mode != "auto" or off_kernel:
            tuning_spec = AttentionTuningSpec(
                path="2d",
                arch=_ARCH,
                builder_kind="tiled",
                compile_backend=au._select_2d_compile_backend(problem, _ARCH),
                candidate_name="alibi_mode",
                tuning_id=alibi_mode,
                kernel_spec=replace(spec, alibi_mode=alibi_mode),
                num_kv_blocks=problem.num_kv_blocks,
            )
    out = torch.empty_like(q)
    lse_t = (
        torch.full((problem.total_q, hq, 1), float("nan"), device="cuda")
        if lse
        else None
    )
    scale = 1.0 / math.sqrt(d)
    run_unified_attention_torch(
        problem=problem,
        q=q,
        k=kc,
        v=vc,
        out=out,
        cu_seqlens_q=cu,
        seqused_k=seqused,
        softmax_scale=scale,
        block_table=bt,
        softcap=softcap,
        sinks=sink_t,
        backend=backend,
        alibi_slopes=slopes if external else None,
        lse=lse_t,
        tuning_spec=tuning_spec,
    )
    torch.cuda.synchronize()
    o_ref, lse_ref = paged_reference(
        q,
        kc,
        vc,
        q_lens,
        kv_lens,
        bt,
        scale,
        sliding_window=window,
        softcap=softcap,
        slopes=slopes,
        top_left=top_left,
        sinks=sink_t,
    )
    tol = _tolerance(dtype)
    assert (out.float() - o_ref).abs().max().item() < tol
    if lse:
        finite = torch.isfinite(lse_ref)
        assert (lse_t[finite] - lse_ref[finite]).abs().max().item() < tol


_SHAPES = [
    ([1, 1, 1, 1], [4096, 777, 1500, 2049]),  # decode, ragged KV
    ([4, 2], [3000, 1029]),  # spec-decode
    ([128], [128]),  # prefill, s_q == s_kv
    ([96, 64], [300, 64]),  # chunked prefill
]


@pytest.mark.parametrize("external", [False, True], ids=["builtin", "external"])
@pytest.mark.parametrize("backend", ["tiled", "3d"])
@pytest.mark.parametrize("q_lens,kv_lens", _SHAPES)
def test_bottom_right(backend, q_lens, kv_lens, external):
    _run_case(q_lens, kv_lens, backend=backend, external=external)


@pytest.mark.parametrize("backend", ["tiled", "3d"])
@pytest.mark.parametrize(
    "q_lens,kv_lens",
    [([128], [128]), ([96, 64], [300, 64]), ([160, 64], [96, 64])],  # last: q > kv
)
def test_top_left_with_lse(backend, q_lens, kv_lens):
    if _ARCH != "gfx950":
        pytest.skip("top-left alignment is gfx950-only in the unified kernels")
    _run_case(q_lens, kv_lens, backend=backend, top_left=True, lse=True)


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
    if _ARCH != "gfx950":
        pytest.skip("the ALiBi mode arms are on the gfx950 tiled 2D kernel")


@pytest.mark.parametrize("name", list(_GFX950_FAMILIES))
def test_gfx950_family_default_mode(name):
    _gfx950_only()
    kw, family = _GFX950_FAMILIES[name]
    _run_case(backend="tiled", family=family, **kw)


@pytest.mark.parametrize("mode", _FUSED_MODES)
@pytest.mark.parametrize("name", ["d128 multi batch", "d256 cohort", "register-P"])
def test_gfx950_modes(name, mode):
    _gfx950_only()
    kw, family = _GFX950_FAMILIES[name]
    _run_case(
        backend="tiled", family=family, alibi_mode=mode, skip_default_mode=True, **kw
    )


def test_softcap_then_alibi():
    # Softcap sits between the scale and the ALiBi term, so a softcap problem
    # takes the per-score add (the mode arms refuse softcap). Square prefill on
    # gfx942 so both diagonals agree; a small cap makes the order visible.
    if _ARCH == "gfx950":
        kw = dict(q_lens=[96, 64], kv_lens=[300, 64], top_left=True)
    else:
        kw = dict(q_lens=[512], kv_lens=[512], hq=32, hkv=8, bs=32, dtype="fp16")
    _run_case(backend="tiled", family=_PER_SCORE_ADD, softcap=2.0, **kw)


@pytest.mark.parametrize(
    "case,mode",
    [
        ("combo", "auto"),
        ("combo", "pre_qk_invariant"),
        ("per-score add", "auto"),
    ],
)
def test_sinks_on_the_top_left_diagonal(case, mode):
    _gfx950_only()
    if case == "combo":
        kw, family = dict(_GFX950_FAMILIES["combo"][0]), "use_transposed_mask_limit"
        kw.update(q_lens=[320], kv_lens=[512])
    else:
        kw, family = dict(q_lens=[96, 64], kv_lens=[300, 64]), _PER_SCORE_ADD
    _run_case(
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
    if _ARCH != "gfx942":
        pytest.skip("gfx942 tiled 2D families")


@pytest.mark.parametrize("name", list(_GFX942_FAMILIES))
def test_gfx942_family_default_mode(name):
    _gfx942_only()
    kw, family = _GFX942_FAMILIES[name]
    _run_case(backend="tiled", family=family, **kw)


@pytest.mark.parametrize("mode", _FUSED_MODES)
@pytest.mark.parametrize("name", ["x8 single buffer", "x8 d192", "16x16 short"])
def test_gfx942_modes(name, mode):
    _gfx942_only()
    kw, family = _GFX942_FAMILIES[name]
    _run_case(
        backend="tiled", family=family, alibi_mode=mode, skip_default_mode=True, **kw
    )


@pytest.mark.parametrize("mode", ["auto", "pre_qk_invariant"])
def test_gfx942_register_p(mode):
    # Dispatch keeps ALiBi off register-P on gfx942 (the 16x16 kernel without
    # it is faster with ALiBi); the kernel applies it all the same.
    _gfx942_only()
    _run_case(
        [512, 200],
        [512, 300],
        backend="tiled",
        hq=32,
        hkv=8,
        bs=64,
        off_kernel=True,
        family="use_register_pv",
        alibi_mode=mode,
    )


@pytest.mark.parametrize("external", [False, True], ids=["builtin", "external"])
def test_gfx942_4warp_tuning_variant(external):
    # The family cases reach the 4-warp body through auto dispatch; a tuned or
    # pinned selection reaches it through this variant, whose capability admits
    # ALiBi.
    _gfx942_only()
    kw, _ = _GFX942_FAMILIES["4-warp d256"]
    _run_case(backend="tiled", tuned_4warp=True, external=external, **kw)


def test_sinks_on_the_top_left_diagonal_split_kv():
    _gfx950_only()
    _run_case([4, 2], [3000, 1029], backend="3d", top_left=True, sinks=True)


# Shapes inside the launcher's internal graph replay: short prefill (2D) and
# decode (3D).
_GRAPH_CASES = {
    "2d short prefill": (
        "tiled",
        [512, 200],
        [512, 300],
        dict(hq=32, hkv=8, bs=64, dtype="fp16"),
    ),
    "3d decode": ("3d", [1, 1, 1, 1], [4096, 777, 1500, 2049], dict(hq=12, hkv=4)),
}


@pytest.fixture
def graph_replay(monkeypatch):
    """Enables the launcher's graph replay on this arch and counts the graphs
    it captures (new keys in its graph caches) and the calls it serves."""
    if _ARCH == "gfx942":
        monkeypatch.delenv("HIPDNN_GFX942_2D_GRAPH", raising=False)
        monkeypatch.delenv("HIPDNN_GFX942_3D_GRAPH", raising=False)
    else:
        monkeypatch.setenv("HIPDNN_GFX950_3D_GRAPH", "1")
    # Fresh caches: the process-wide ones are bounded and shared with other
    # tests, so an eviction there would look like a recapture.
    monkeypatch.setattr(au, "_2D_GRAPHS", {})
    monkeypatch.setattr(au, "_2D_GRAPH_REFS", {})
    monkeypatch.setattr(au, "_3D_GRAPHS", type(au._3D_GRAPHS)())
    calls = {"tiled": 0, "3d": 0}
    for name, backend in (("_run_2d_graphed", "tiled"), ("_run_3d_graph", "3d")):
        real = getattr(au, name)

        def spy(*args, real=real, backend=backend, **kwargs):
            calls[backend] += 1
            return real(*args, **kwargs)

        monkeypatch.setattr(au, name, spy)
    caches = {"tiled": au._2D_GRAPHS, "3d": au._3D_GRAPHS}
    state = {"calls": calls, "keys": {b: set(c) for b, c in caches.items()}}

    def captured(backend):
        """Graphs captured since the last call."""
        keys = set(caches[backend])
        new = keys - state["keys"][backend]
        state["keys"][backend] = keys
        return len(new)

    state["captured"] = captured
    yield state
    torch.cuda.synchronize()
    au.clear_attention_3d_graph_cache()  # drains and releases the fresh cache


def _graph_case(name):
    backend, q_lens, kv_lens, kw = _GRAPH_CASES[name]
    if backend == "tiled" and _ARCH != "gfx942":
        pytest.skip("the 2D graph replay is gfx942-only")
    return backend, q_lens, kv_lens, kw


def _graph_run(problem, backend, q, kc, vc, bt, cu, seqused, slopes, external, out):
    # The graph key holds every tensor's identity: one `out` across the calls.
    out.fill_(float("nan"))
    run_unified_attention_torch(
        problem=problem,
        q=q,
        k=kc,
        v=vc,
        out=out,
        cu_seqlens_q=cu,
        seqused_k=seqused,
        softmax_scale=1.0 / math.sqrt(problem.head_size),
        block_table=bt,
        softcap=0.0,
        backend=backend,
        alibi_slopes=slopes if external else None,
    )
    torch.cuda.synchronize()
    return out


@pytest.mark.parametrize("external", [False, True], ids=["builtin", "external"])
@pytest.mark.parametrize("name", list(_GRAPH_CASES))
def test_graph_replay_follows_rewritten_inputs(graph_replay, name, external):
    # A replay reads the captured buffers: Q (and caller slopes) rewritten in
    # place must reach the kernel without a new capture.
    backend, q_lens, kv_lens, kw = _graph_case(name)
    hq, hkv, d, bs = kw["hq"], kw["hkv"], kw.get("d", 128), kw.get("bs", 16)
    dtype = kw.get("dtype", "bf16")
    g, _, q, kc, vc, bt, cu, seqused, slopes, problem = _inputs(
        q_lens, kv_lens, hq, hkv, d, bs, dtype, external, seed=1
    )
    tol, scale = _tolerance(dtype), 1.0 / math.sqrt(d)
    out = torch.empty_like(q)
    for step in range(3):
        if step:
            q.copy_(torch.randn(q.shape, device="cuda", dtype=q.dtype, generator=g))
            if external:
                slopes.mul_(0.5)
        out = _graph_run(
            problem, backend, q, kc, vc, bt, cu, seqused, slopes, external, out
        )
        o_ref, _ = paged_reference(q, kc, vc, q_lens, kv_lens, bt, scale, slopes=slopes)
        assert (out.float() - o_ref).abs().max().item() < tol, f"call {step}"
        assert graph_replay["captured"](backend) == (0 if step else 1), f"call {step}"
    assert graph_replay["calls"][backend] == 3


@pytest.mark.parametrize("name", list(_GRAPH_CASES))
def test_graph_replay_keeps_alibi_on_and_off_apart(graph_replay, name):
    # ALiBi on and off on the same buffers are two graphs; neither replay
    # serves the other.
    backend, q_lens, kv_lens, kw = _graph_case(name)
    hq, hkv, d, bs = kw["hq"], kw["hkv"], kw.get("d", 128), kw.get("bs", 16)
    dtype = kw.get("dtype", "bf16")
    _, _, q, kc, vc, bt, cu, seqused, slopes, on = _inputs(
        q_lens, kv_lens, hq, hkv, d, bs, dtype, False, seed=2
    )
    off = replace(on, use_alibi=False)
    scale, tol = 1.0 / math.sqrt(d), _tolerance(dtype)
    refs = {
        True: paged_reference(q, kc, vc, q_lens, kv_lens, bt, scale, slopes=slopes)[0],
        False: paged_reference(
            q, kc, vc, q_lens, kv_lens, bt, scale, slopes=torch.zeros_like(slopes)
        )[0],
    }
    out = torch.empty_like(q)
    for step, alibi in enumerate((True, False, True, False)):
        problem = on if alibi else off
        out = _graph_run(
            problem, backend, q, kc, vc, bt, cu, seqused, slopes, False, out
        )
        err = (out.float() - refs[alibi]).abs().max().item()
        assert err < tol, f"call {step} (alibi={alibi})"
        assert graph_replay["captured"](backend) == (1 if step < 2 else 0)
    assert graph_replay["calls"][backend] == 4
