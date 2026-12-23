# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Cache-key contract for the tiled 2D / 3D attention launchers.

``_tiled_cache_key`` and ``_tiled_3d_cache_key`` are computed on every launch
without building the spec, so they must carry the resolved output of every
selector the spec builder consults. Two failure directions:

  * Under-keying: two problems share a key but build different kernels, and
    the cache serves whichever compiled first.
  * Over-keying: a raw shape field splits problems that build the same kernel,
    so every batch count or seqlen compiles its own copy.

Layers:
  * Invariant sweep: across every selector threshold, two problems share a key
    exactly when they build the same spec, builder route and compile backend.
  * Targeted pairs: shapes that resolve to different selector outputs get
    different keys; shapes that resolve to the same outputs share a key and
    lower to byte-identical IR.
  * Launch geometry: the grid caches still separate batch counts.
  * ``_binary_search_iters`` mirrors every spec class that bakes the search;
    gfx942 and gfx950 search at runtime, so their batch sizes share a binary.

No GPU required.
"""

from __future__ import annotations

import dataclasses
import itertools

import pytest

from kernels.common import attention_unified as au
from kernels.gfx1250.attention_tiled_2d import (
    UnifiedAttention2DTiledSpec as Gfx1250Spec2D,
)
from kernels.gfx1250.attention_tiled_3d import (
    UnifiedAttention3DTiledSpec as Gfx1250Spec3D,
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
from kernels.gfx950.attention_tiled_3d import (
    UnifiedAttention3DTiledSpec as Gfx950Spec3D,
)
from rocke.core.lower_llvm import LLVM_FLAVORS, _lower_kernel_to_llvm_python

P = au.UnifiedAttentionProblem

ARCHES = ("gfx942", "gfx950", "gfx1250")

# Env knobs that steer selectors. Cleared so the sweep sees production routing.
_ROUTING_ENV = (
    "HIPDNN_GFX942_K_SLICE_HD",
    "HIPDNN_GFX942_K_SLICED_RING",
    "HIPDNN_GFX942_K_LDSSEQ",
    "HIPDNN_GFX942_FLASH_WIDE",
    "HIPDNN_GFX942_FLASH_MLIM",
    "HIPDNN_GFX942_BF16_CFVST",
    "HIPDNN_GFX942_D128_SMALLTILE_DK",
    "HIPDNN_GFX942_3D_HOIST",
    "HIPDNN_GFX942_3D_WKV",
    "HIPDNN_GFX950_D128_SMALL_TILE",
    "HIPDNN_GFX950_D128_SOFTMAX_INTERLEAVE",
)


@pytest.fixture
def routing_env(monkeypatch):
    """Clear the routing env knobs so selectors see production routing. The arch
    is passed explicitly to every selector, never read from the device."""
    for var in _ROUTING_ENV:
        monkeypatch.delenv(var, raising=False)


def _norm_spec(spec):
    """Spec identity as the emitter sees it: ``num_seqs`` only reaches IR
    through ``binary_search_iters``, which the 3D decode grid does not emit and
    a runtime-search body (``RUNTIME_SEARCH_ITERS``) does not bake."""
    # The spec fields are scalars and strings, so a shallow read is
    # ``dataclasses.asdict`` without its recursive copy.
    fields = {f.name: getattr(spec, f.name) for f in dataclasses.fields(spec)}
    fields.pop("num_seqs")
    bakes_search = not getattr(type(spec), "RUNTIME_SEARCH_ITERS", False)
    if bakes_search and not getattr(spec, "use_decode_grid", False):
        fields["binary_search_iters"] = spec.binary_search_iters
    # A kernarg field reaches IR only through the structure it selects.
    runtime = getattr(type(spec), "RUNTIME_KERNARG_FIELDS", ())
    if "sliding_window" in runtime:
        fields["sliding_window"] = spec.sliding_window > 0
    if "num_query_heads" in runtime:
        fields.pop("num_query_heads")
        fields.pop("num_kv_heads")
        fields["num_queries_per_kv"] = spec.num_queries_per_kv
    return fields


def _built_2d(problem, arch):
    route = au._gfx942_4warp_route(problem, arch)
    return dict(
        spec=_norm_spec(au._tiled_spec_from_problem(problem, arch)),
        builder=route.cohort if route is not None else "default",
        backend=au._select_2d_compile_backend(problem, arch),
    )


def _built_3d(problem, arch):
    reduce_cls = au._tiled_3d_impl(arch)[1]
    heads = (
        (problem.num_queries_per_kv,)
        if "num_query_heads" in getattr(reduce_cls, "RUNTIME_KERNARG_FIELDS", ())
        else (problem.num_query_heads, problem.num_kv_heads)
    )
    return dict(
        spec=_norm_spec(au._tiled_3d_spec_from_problem(problem, arch)),
        reduce=(
            problem.head_size,
            *heads,
            problem.dtype,
            au._num_segments(problem, arch),
            au._select_3d_waves_per_eu(problem, arch),
            problem.emit_lse,
        ),
    )


# ---------------------------------------------------------------------------
# Invariant sweep
# ---------------------------------------------------------------------------

# Dynamic axes straddle every num_seqs / max_seqlen_q / max_seqlen_k threshold
# the selectors read: ns 1 vs >=2 and the log2 search buckets; q at 1, 64, 128,
# 256, 512, 768, 1024, 1536, 2048; k across 16 * T for T in {32, 64}.
_NUM_SEQS = (1, 2, 3, 4)
# A 2D body that searches cu_q at runtime reads num_seqs only as the
# single-batch cohort (1 vs >= 2), so its sweep stops at 2. The 3D split-KV
# selectors size segments from the batch, and gfx1250 bakes the search, so
# both keep every value.
_NUM_SEQS_RUNTIME_SEARCH_2D = (1, 2)
_SEQLEN_Q = (1, 2, 64, 65, 256, 257, 512, 513, 768, 769, 1024, 1025, 1536, 2048)
_SEQLEN_K = ("q", 512, 513, 1024, 1025)

# (sliding_window, use_sinks, feature) combinations; one feature at a time.
_FEATURES = (
    (0, False, None),
    (128, False, None),
    (512, False, None),
    (0, True, None),
    (0, False, "softcap"),
    (0, False, "alibi"),
    (0, False, "lse"),
)


def _static_grid(arch):
    for dtype, fp8, hd, bs, heads, (sw, sinks, bias) in itertools.product(
        ("bf16", "fp16"),
        (False, True),
        (64, 128, 256),
        (16, 32, 64),
        # Two pairs share each of ratios 1 and 8, so a body that reads the
        # head counts as kernargs is checked against an under-key at one ratio.
        ((8, 8), (16, 16), (32, 8), (32, 4), (64, 8)),
        _FEATURES,
    ):
        yield dict(
            dtype=dtype,
            use_fp8=fp8,
            fp8_fnuz=fp8 and arch == "gfx942",
            head_size=hd,
            block_size=bs,
            num_query_heads=heads[0],
            num_kv_heads=heads[1],
            sliding_window=sw,
            use_sinks=sinks,
            softcap=30.0 if bias == "softcap" else 0.0,
            use_alibi=bias == "alibi",
            emit_lse=bias == "lse",
        )


def _sweep(arch, path):
    num_seqs = (
        _NUM_SEQS_RUNTIME_SEARCH_2D
        if path == "2d" and au._searches_at_runtime(arch, "2d")
        else _NUM_SEQS
    )
    for static in _static_grid(arch):
        for ns, q, k in itertools.product(num_seqs, _SEQLEN_Q, _SEQLEN_K):
            k = q if k == "q" else k
            if k < q:
                continue
            yield P(
                total_q=ns * q, num_seqs=ns, max_seqlen_q=q, max_seqlen_k=k, **static
            )


# Env states to pool per arch on the 2D path. Routing knobs are read on every
# launch and can flip mid-process; pooling them catches a selector whose output
# only changes when a knob flips. These knobs steer 2D routing only: on the 3D
# path every flipped state reproduces the default sweep's keys and kernels, so
# 3D sweeps once.
_ENV_STATES = {
    "gfx942": (
        {},
        {"HIPDNN_GFX942_FLASH_WIDE": "0"},
        {"HIPDNN_GFX942_FLASH_WIDE": "2"},
    ),
    "gfx950": (
        {},
        {
            "HIPDNN_GFX950_D128_SMALL_TILE": "0",
            "HIPDNN_GFX950_D128_SOFTMAX_INTERLEAVE": "off",
        },
    ),
}


# Rough single-core seconds of the sweep's heavy cases, so the CI shards share
# them (rocke.tests.ctest_shard); the gfx1250 cases are light.
_SWEEP_SHARD_COSTS = {
    ("2d", "gfx950"): 12,
    ("2d", "gfx942"): 10,
    ("3d", "gfx950"): 7,
    ("3d", "gfx942"): 7,
}


@pytest.mark.parametrize(
    ("path", "arch"),
    [
        pytest.param(
            path,
            arch,
            id=f"{path}-{arch}",
            marks=(
                [pytest.mark.rocke_shard_cost(_SWEEP_SHARD_COSTS[path, arch])]
                if (path, arch) in _SWEEP_SHARD_COSTS
                else []
            ),
        )
        for path in ("2d", "3d")
        for arch in ARCHES
    ],
)
def test_key_matches_build_identity(routing_env, monkeypatch, arch, path):
    """Key equality and build equality must coincide across the sweep.

    Equal key, different build: under-keying. This is the guard for the next
    selector; one added to the spec builder but not to the key fails here as
    soon as the sweep straddles its threshold.

    Equal build, different key: over-keying. A raw shape field, or a selector
    the arch's builder never reads, compiles duplicate binaries.

    Pooling the env states also catches a selector whose output only changes
    when a knob flips.
    """
    if path == "2d":
        supported = au.supports_native_unified_attention_tiled
        key_fn, built_fn = au._tiled_cache_key, _built_2d
    else:
        supported = au.supports_native_unified_attention_3d_tiled
        key_fn, built_fn = au._tiled_3d_cache_key, _built_3d

    first = {}
    key_of_build = {}
    checked = 0
    env_states = _ENV_STATES.get(arch, ({},)) if path == "2d" else ({},)
    for env in env_states:
        for var, val in env.items():
            monkeypatch.setenv(var, val)
        for problem in _sweep(arch, path):
            if not supported(problem, arch)[0]:
                continue
            try:
                # gfx1250's 3D key builds the spec itself, so it raises too.
                key = key_fn(problem, arch)
                built = built_fn(problem, arch)
            except (ValueError, NotImplementedError):
                # Admitted by the gate but rejected by the spec; never launches.
                continue
            checked += 1
            launch = (problem, env)
            seen = first.setdefault(key, (launch, built))
            if seen[1] != built:
                other_launch, other_built = seen
                diff = {
                    name: (other_built["spec"].get(name), built["spec"].get(name))
                    for name in built["spec"]
                    if other_built["spec"].get(name) != built["spec"].get(name)
                }
                for name in built:
                    if name != "spec" and other_built[name] != built[name]:
                        diff[name] = (other_built[name], built[name])
                pytest.fail(
                    f"{arch} {path}: one key, two kernels\n"
                    f"  {other_launch}\n  {launch}\n"
                    f"  differing: {diff}"
                )
            build_id = repr(
                sorted((name, repr(value)) for name, value in built.items())
            )
            other_key, other_launch = key_of_build.setdefault(build_id, (key, launch))
            if other_key != key:
                diff = [
                    (i, a, b) for i, (a, b) in enumerate(zip(other_key, key)) if a != b
                ]
                pytest.fail(
                    f"{arch} {path}: one kernel, two keys\n"
                    f"  {other_launch}\n  {launch}\n"
                    f"  differing key entries (index, a, b): {diff}"
                )
        for var in env:
            monkeypatch.delenv(var, raising=False)
    assert checked > 0


# ---------------------------------------------------------------------------
# Different selector outputs -> different keys
# ---------------------------------------------------------------------------


def _assert_split(key_fn, built_fn, a, b, field, arch):
    assert built_fn(a, arch)["spec"][field] != built_fn(b, arch)["spec"][field]
    assert key_fn(a, arch) != key_fn(b, arch)


# gfx942 and gfx950 search at runtime, so their buckets share a binary
# (_SHARED_PAIRS).
@pytest.mark.parametrize("arch", ("gfx1250",))
def test_search_bucket_edge_splits_2d_key(routing_env, arch):
    # num_seqs 3 and 4 fall in different log2 search buckets (2 vs 3 iterations).
    # d64 GQA-8 (+ fp8 K/V on gfx1250): a geometry every arch's tiled 2D supports.
    base = dict(
        num_query_heads=64,
        num_kv_heads=8,
        head_size=64,
        block_size=32,
        max_seqlen_q=1024,
        max_seqlen_k=1024,
        dtype="bf16",
        use_fp8=arch == "gfx1250",
    )
    a = P(total_q=3 * 1024, num_seqs=3, **base)
    b = P(total_q=4 * 1024, num_seqs=4, **base)
    _assert_split(au._tiled_cache_key, _built_2d, a, b, "binary_search_iters", arch)
    # The trip count is a literal in the IR, so the binaries really differ.
    assert _lower_2d(a, arch, "llvm22") != _lower_2d(b, arch, "llvm22")


def test_fp8_mfma_qk_kv_threshold_splits_key(routing_env):
    # T = 2 * block_size = 32 -> the K-in-LDS fp8 path turns off above
    # max_seqlen_k = 16 * T = 512. Nothing else in the key reads max_seqlen_k.
    arch = "gfx950"
    base = dict(
        total_q=1,
        num_seqs=1,
        num_query_heads=8,
        num_kv_heads=8,
        head_size=64,
        block_size=16,
        max_seqlen_q=1,
        dtype="bf16",
        use_fp8=True,
    )
    a = P(max_seqlen_k=512, **base)
    b = P(max_seqlen_k=513, **base)
    assert au._enable_fp8_mfma_qk(a, arch) and not au._enable_fp8_mfma_qk(b, arch)
    _assert_split(au._tiled_cache_key, _built_2d, a, b, "use_fp8_mfma_qk", arch)


def test_single_batch_interleave_splits_key(routing_env):
    # The d128 single-batch cohort turns on the softmax/MFMA interleave; the
    # same shape at num_seqs=2 does not. The search bucket also separates this
    # pair, so the tail entry itself is pinned by the env-flip test below.
    arch = "gfx950"
    base = dict(
        num_query_heads=8,
        num_kv_heads=8,
        head_size=128,
        block_size=16,
        max_seqlen_q=257,
        max_seqlen_k=257,
        dtype="bf16",
    )
    a = P(total_q=257, num_seqs=1, **base)
    b = P(total_q=514, num_seqs=2, **base)
    _assert_split(
        au._tiled_cache_key, _built_2d, a, b, "use_softmax_mfma_interleave", arch
    )


def test_env_knob_flip_splits_single_batch_key(routing_env, monkeypatch):
    # Routing env knobs are read on every launch and can change mid-process.
    # q=257 under default env and q=1025 with both d128 knobs off resolve the
    # same geometry; only the single-batch tail separates their keys.
    arch = "gfx950"
    base = dict(
        num_seqs=1,
        num_query_heads=8,
        num_kv_heads=8,
        head_size=128,
        block_size=16,
        dtype="bf16",
    )
    a = P(total_q=257, max_seqlen_q=257, max_seqlen_k=257, **base)
    key_a = au._tiled_cache_key(a, arch)
    spec_a = _built_2d(a, arch)["spec"]
    monkeypatch.setenv("HIPDNN_GFX950_D128_SMALL_TILE", "0")
    monkeypatch.setenv("HIPDNN_GFX950_D128_SOFTMAX_INTERLEAVE", "off")
    b = P(total_q=1025, max_seqlen_q=1025, max_seqlen_k=1025, **base)
    field = "use_softmax_mfma_interleave"
    assert spec_a[field] != _built_2d(b, arch)["spec"][field]
    assert key_a != au._tiled_cache_key(b, arch)


# ---------------------------------------------------------------------------
# Same selector outputs -> same key and byte-identical IR
# ---------------------------------------------------------------------------


def _lower_2d(problem, arch, flavor):
    _, build, _ = au._tiled_2d_impl(arch)
    spec = au._tiled_spec_from_problem(problem, arch)
    route = au._gfx942_4warp_route(problem, arch)
    kernel = route.builder(spec, arch=arch) if route else build(spec, arch=arch)
    return _lower_kernel_to_llvm_python(kernel, arch=arch, llvm_flavor=flavor)


def _lower_3d(problem, arch, flavor):
    _, reduce_spec_cls, build_seg, build_red, _ = au._tiled_3d_impl(arch)
    seg = build_seg(au._tiled_3d_spec_from_problem(problem, arch), arch=arch)
    red = build_red(
        reduce_spec_cls(
            head_size=problem.head_size,
            num_query_heads=problem.num_query_heads,
            num_kv_heads=problem.num_kv_heads,
            dtype=problem.dtype,
            num_segments=au._num_segments(problem, arch),
            waves_per_eu=au._select_3d_waves_per_eu(problem, arch),
        ),
        arch=arch,
    )
    return tuple(
        _lower_kernel_to_llvm_python(k, arch=arch, llvm_flavor=flavor)
        for k in (seg, red)
    )


_D64_GQA8 = dict(
    num_query_heads=64, num_kv_heads=8, head_size=64, block_size=32, dtype="bf16"
)
_D128_DECODE = dict(
    num_query_heads=32,
    num_kv_heads=8,
    head_size=128,
    block_size=16,
    max_seqlen_q=1,
    max_seqlen_k=8192,
    dtype="bf16",
)

_D256_4WARP = dict(
    num_query_heads=16,
    num_kv_heads=2,
    head_size=256,
    block_size=16,
    max_seqlen_q=4096,
    max_seqlen_k=4096,
    dtype="bf16",
)
_D128_FOLD = dict(
    num_query_heads=32,
    num_kv_heads=8,
    head_size=128,
    block_size=16,
    max_seqlen_q=8192,
    max_seqlen_k=8192,
    sliding_window=4096,
    dtype="bf16",
)
_D128_SB_FP16 = dict(
    num_query_heads=32,
    num_kv_heads=8,
    head_size=128,
    block_size=16,
    max_seqlen_q=4096,
    max_seqlen_k=4096,
    dtype="fp16",
)
# Two query tokens per sequence: the 3D searching grid, not the decode grid.
_D128_TWO_TOKENS = dict(
    num_query_heads=32,
    num_kv_heads=8,
    head_size=128,
    block_size=16,
    max_seqlen_q=2,
    max_seqlen_k=8192,
    dtype="bf16",
)

# (id, arch, path, problem_a, problem_b). Each pair resolves to the same
# selector outputs, so the pair must share one binary.
_SHARED_PAIRS = [
    *(
        (
            f"{arch}-2d-ns4-vs-ns7",
            arch,
            "2d",
            P(
                total_q=4 * 1024,
                num_seqs=4,
                max_seqlen_q=1024,
                max_seqlen_k=1024,
                use_fp8=arch == "gfx1250",
                **_D64_GQA8,
            ),
            P(
                total_q=7 * 1024,
                num_seqs=7,
                max_seqlen_q=1024,
                max_seqlen_k=1024,
                use_fp8=arch == "gfx1250",
                **_D64_GQA8,
            ),
        )
        for arch in ARCHES
    ),
    # Inside one max_seqlen_q band of the gfx950 combo cohort (512 < q <= 768).
    (
        "gfx950-2d-q600-vs-q700",
        "gfx950",
        "2d",
        P(total_q=1200, num_seqs=2, max_seqlen_q=600, max_seqlen_k=600, **_D64_GQA8),
        P(total_q=1400, num_seqs=2, max_seqlen_q=700, max_seqlen_k=700, **_D64_GQA8),
    ),
    # The decode grid emits no search, so batch sizes in different search
    # buckets share a binary. The decode split rule sizes segments by
    # num_seqs * num_kv_heads, so the pair also needs a shared segment count:
    # ns 31 and 64 both clamp to 2 segments, two buckets apart.
    *(
        (
            f"{arch}-3d-decode-ns31-vs-ns64",
            arch,
            "3d",
            P(total_q=31, num_seqs=31, **_D128_DECODE),
            P(total_q=64, num_seqs=64, **_D128_DECODE),
        )
        for arch in ("gfx942", "gfx950")
    ),
    # gfx950 reads the search trip count from num_seqs at runtime too.
    (
        "gfx950-2d-ns3-vs-ns9",
        "gfx950",
        "2d",
        P(
            total_q=3 * 1024,
            num_seqs=3,
            max_seqlen_q=1024,
            max_seqlen_k=1024,
            **_D64_GQA8,
        ),
        P(
            total_q=9 * 1024,
            num_seqs=9,
            max_seqlen_q=1024,
            max_seqlen_k=1024,
            **_D64_GQA8,
        ),
    ),
    (
        "gfx950-3d-prefill-ns3-vs-ns9",
        "gfx950",
        "3d",
        P(total_q=6, num_seqs=3, **_D128_TWO_TOKENS),
        P(total_q=18, num_seqs=9, **_D128_TWO_TOKENS),
    ),
    # gfx950 reads the window size as a kernarg, so window sizes share a binary.
    (
        "gfx950-2d-sw256-vs-sw1024",
        "gfx950",
        "2d",
        P(
            total_q=2048,
            num_seqs=2,
            max_seqlen_q=1024,
            max_seqlen_k=1024,
            sliding_window=256,
            **_D64_GQA8,
        ),
        P(
            total_q=2048,
            num_seqs=2,
            max_seqlen_q=1024,
            max_seqlen_k=1024,
            sliding_window=1024,
            **_D64_GQA8,
        ),
    ),
    # The single-batch fp16 d128 window cohort picks its own KV tile.
    (
        "gfx950-2d-single-batch-sw256-vs-sw1024",
        "gfx950",
        "2d",
        P(total_q=4096, num_seqs=1, sliding_window=256, **_D128_SB_FP16),
        P(total_q=4096, num_seqs=1, sliding_window=1024, **_D128_SB_FP16),
    ),
    (
        "gfx950-3d-decode-sw256-vs-sw4096",
        "gfx950",
        "3d",
        P(total_q=4, num_seqs=4, sliding_window=256, **_D128_DECODE),
        P(total_q=4, num_seqs=4, sliding_window=4096, **_D128_DECODE),
    ),
    # gfx950 reads the head counts as kernargs, so head pairs at one GQA ratio
    # share a binary. 32/4 and 16/2 stay off the 64/8 fast paged-KV descriptor.
    (
        "gfx950-2d-h32kv4-vs-h16kv2",
        "gfx950",
        "2d",
        P(
            total_q=2048,
            num_seqs=2,
            max_seqlen_q=1024,
            max_seqlen_k=1024,
            **dict(_D64_GQA8, num_query_heads=32, num_kv_heads=4),
        ),
        P(
            total_q=2048,
            num_seqs=2,
            max_seqlen_q=1024,
            max_seqlen_k=1024,
            **dict(_D64_GQA8, num_query_heads=16, num_kv_heads=2),
        ),
    ),
    (
        "gfx950-2d-single-batch-h32kv8-vs-h64kv16",
        "gfx950",
        "2d",
        P(total_q=4096, num_seqs=1, **_D128_SB_FP16),
        P(
            total_q=4096,
            num_seqs=1,
            **dict(_D128_SB_FP16, num_query_heads=64, num_kv_heads=16),
        ),
    ),
    (
        "gfx950-2d-d256-h16kv2-vs-h32kv4",
        "gfx950",
        "2d",
        P(total_q=2 * 4096, num_seqs=2, **_D256_4WARP),
        P(
            total_q=2 * 4096,
            num_seqs=2,
            **dict(_D256_4WARP, num_query_heads=32, num_kv_heads=4),
        ),
    ),
    (
        "gfx950-3d-prefill-h32kv8-vs-h64kv16",
        "gfx950",
        "3d",
        P(total_q=6, num_seqs=3, **_D128_TWO_TOKENS),
        P(
            total_q=6,
            num_seqs=3,
            **dict(_D128_TWO_TOKENS, num_query_heads=64, num_kv_heads=16),
        ),
    ),
    (
        "gfx950-3d-decode-h32kv8-vs-h64kv16",
        "gfx950",
        "3d",
        P(total_q=31, num_seqs=31, **_D128_DECODE),
        P(
            total_q=31,
            num_seqs=31,
            **dict(_D128_DECODE, num_query_heads=64, num_kv_heads=16),
        ),
    ),
    # gfx942 reads the search trip count from num_seqs at runtime, so batch
    # sizes several log2 buckets apart share a binary on every builder route.
    (
        "gfx942-2d-ns3-vs-ns9",
        "gfx942",
        "2d",
        P(
            total_q=3 * 1024,
            num_seqs=3,
            max_seqlen_q=1024,
            max_seqlen_k=1024,
            **_D64_GQA8,
        ),
        P(
            total_q=9 * 1024,
            num_seqs=9,
            max_seqlen_q=1024,
            max_seqlen_k=1024,
            **_D64_GQA8,
        ),
    ),
    (
        "gfx942-2d-4warp-ns2-vs-ns9",
        "gfx942",
        "2d",
        P(total_q=2 * 4096, num_seqs=2, **_D256_4WARP),
        P(total_q=9 * 4096, num_seqs=9, **_D256_4WARP),
    ),
    (
        "gfx942-2d-4warp-fold-ns2-vs-ns9",
        "gfx942",
        "2d",
        P(total_q=2 * 8192, num_seqs=2, **_D128_FOLD),
        P(total_q=9 * 8192, num_seqs=9, **_D128_FOLD),
    ),
    (
        "gfx942-3d-prefill-ns3-vs-ns9",
        "gfx942",
        "3d",
        P(total_q=6, num_seqs=3, **_D128_TWO_TOKENS),
        P(total_q=18, num_seqs=9, **_D128_TWO_TOKENS),
    ),
    # gfx942 reads the window size as a kernarg, so window sizes share a binary.
    (
        "gfx942-2d-sw256-vs-sw1024",
        "gfx942",
        "2d",
        P(
            total_q=2048,
            num_seqs=2,
            max_seqlen_q=1024,
            max_seqlen_k=1024,
            sliding_window=256,
            **_D64_GQA8,
        ),
        P(
            total_q=2048,
            num_seqs=2,
            max_seqlen_q=1024,
            max_seqlen_k=1024,
            sliding_window=1024,
            **_D64_GQA8,
        ),
    ),
    (
        "gfx942-2d-4warp-fold-sw1024-vs-sw4096",
        "gfx942",
        "2d",
        P(total_q=2 * 8192, num_seqs=2, **dict(_D128_FOLD, sliding_window=1024)),
        P(total_q=2 * 8192, num_seqs=2, **_D128_FOLD),
    ),
    (
        "gfx942-3d-decode-sw256-vs-sw4096",
        "gfx942",
        "3d",
        P(total_q=4, num_seqs=4, sliding_window=256, **_D128_DECODE),
        P(total_q=4, num_seqs=4, sliding_window=4096, **_D128_DECODE),
    ),
    # gfx942 reads the head counts as kernargs, so head pairs at one GQA ratio
    # share a binary.
    (
        "gfx942-2d-h64kv8-vs-h32kv4",
        "gfx942",
        "2d",
        P(total_q=2048, num_seqs=2, max_seqlen_q=1024, max_seqlen_k=1024, **_D64_GQA8),
        P(
            total_q=2048,
            num_seqs=2,
            max_seqlen_q=1024,
            max_seqlen_k=1024,
            **dict(_D64_GQA8, num_query_heads=32, num_kv_heads=4),
        ),
    ),
    (
        "gfx942-2d-4warp-h16kv2-vs-h32kv4",
        "gfx942",
        "2d",
        P(total_q=2 * 4096, num_seqs=2, **_D256_4WARP),
        P(
            total_q=2 * 4096,
            num_seqs=2,
            **dict(_D256_4WARP, num_query_heads=32, num_kv_heads=4),
        ),
    ),
    (
        "gfx942-2d-4warp-fold-h32kv8-vs-h16kv4",
        "gfx942",
        "2d",
        P(total_q=2 * 8192, num_seqs=2, **_D128_FOLD),
        P(
            total_q=2 * 8192,
            num_seqs=2,
            **dict(_D128_FOLD, num_query_heads=16, num_kv_heads=4),
        ),
    ),
    (
        "gfx942-3d-prefill-h32kv8-vs-h64kv16",
        "gfx942",
        "3d",
        P(total_q=6, num_seqs=3, **_D128_TWO_TOKENS),
        P(
            total_q=6,
            num_seqs=3,
            **dict(_D128_TWO_TOKENS, num_query_heads=64, num_kv_heads=16),
        ),
    ),
    # gfx1250 3D floors the search at 32 iterations, so ns 3 and 4 share a
    # binary even though they sit in different log2 buckets.
    (
        "gfx1250-3d-ns3-vs-ns4",
        "gfx1250",
        "3d",
        P(total_q=3, num_seqs=3, max_seqlen_q=1, max_seqlen_k=8192, **_D64_GQA8),
        P(total_q=4, num_seqs=4, max_seqlen_q=1, max_seqlen_k=8192, **_D64_GQA8),
    ),
]


@pytest.mark.parametrize("flavor", LLVM_FLAVORS)
@pytest.mark.parametrize(
    "arch,path,a,b", [p[1:] for p in _SHARED_PAIRS], ids=[p[0] for p in _SHARED_PAIRS]
)
def test_same_outputs_share_key_and_ir(routing_env, arch, path, a, b, flavor):
    key_fn, lower = (
        (au._tiled_cache_key, _lower_2d)
        if path == "2d"
        else (au._tiled_3d_cache_key, _lower_3d)
    )
    assert a != b
    assert key_fn(a, arch) == key_fn(b, arch)
    assert lower(a, arch, flavor) == lower(b, arch, flavor)


def test_fast_paged_kv_desc_splits_head_pairs_at_one_ratio(routing_env):
    # The gfx950 fast paged-KV descriptor bakes the 64/8 head geometry. The key
    # carries only the GQA ratio, so it must carry the fast-desc flag too: a
    # 32/4 problem at ratio 8 must not reuse the 64/8 fast binary.
    arch = "gfx950"
    base = dict(total_q=2048, num_seqs=2, max_seqlen_q=1024, max_seqlen_k=1024)
    a = P(**base, **_D64_GQA8)
    b = P(**base, **dict(_D64_GQA8, num_query_heads=32, num_kv_heads=4))
    assert au._tiled_spec_from_problem(a, arch).use_fast_paged_kv_desc
    assert not au._tiled_spec_from_problem(b, arch).use_fast_paged_kv_desc
    assert au._tiled_cache_key(a, arch) != au._tiled_cache_key(b, arch)


# ---------------------------------------------------------------------------
# Launch geometry still separates batch counts
# ---------------------------------------------------------------------------


def test_shape_key_carries_batch_and_token_counts():
    base = dict(max_seqlen_q=100, max_seqlen_k=100, **_D64_GQA8)
    a = P(total_q=400, num_seqs=4, **base)
    b = P(total_q=400, num_seqs=7, **base)
    c = P(total_q=700, num_seqs=7, **base)
    key = ("k",)
    assert au._shape_key(key, a) != au._shape_key(key, b)
    assert au._shape_key(key, b) != au._shape_key(key, c)


def test_launch_meta_separates_num_seqs_under_one_key(routing_env):
    # Same binary (one cache key) and same total_q, but the grid adds one
    # padding q-block per sequence, so the launch geometry must differ.
    arch = "gfx950"
    base = dict(total_q=400, max_seqlen_q=100, max_seqlen_k=100, **_D64_GQA8)
    a = P(num_seqs=4, **base)
    b = P(num_seqs=7, **base)
    key = au._tiled_cache_key(a, arch)
    assert key == au._tiled_cache_key(b, arch)
    au._2D_LAUNCH_META.clear()
    grid_a = au._get_2d_launch_meta(a, key, arch=arch).grid
    grid_b = au._get_2d_launch_meta(b, key, arch=arch).grid
    assert grid_b[1] - grid_a[1] == b.num_seqs - a.num_seqs


@pytest.mark.parametrize("arch,num_cus", [("gfx942", 304), ("gfx950", 256)])
def test_launch_geometry_separates_head_counts_under_one_key(
    routing_env, arch, num_cus
):
    # gfx942 and gfx950 read the head counts as kernargs, so one binary serves
    # 32/8 and 64/16. The 2D grid spans the kv heads and the 3D workspace the
    # query heads, so with equal token and sequence counts the launch caches
    # must still tell them apart.
    base = dict(
        total_q=1025,
        num_seqs=1,
        head_size=128,
        block_size=16,
        max_seqlen_q=1025,
        max_seqlen_k=1025,
        dtype="bf16",
        num_cus=num_cus,
    )
    a = P(num_query_heads=32, num_kv_heads=8, **base)
    b = P(num_query_heads=64, num_kv_heads=16, **base)
    key = au._tiled_cache_key(a, arch)
    assert key == au._tiled_cache_key(b, arch)
    assert au._shape_key(key, a) != au._shape_key(key, b)
    au._2D_LAUNCH_META.clear()
    grid_a = au._get_2d_launch_meta(a, key, arch=arch).grid
    grid_b = au._get_2d_launch_meta(b, key, arch=arch).grid
    assert (grid_a[0], grid_b[0]) == (a.num_kv_heads, b.num_kv_heads)


# ---------------------------------------------------------------------------
# _binary_search_iters mirrors the spec classes
# ---------------------------------------------------------------------------


# (spec class, floor) for every class that bakes the search. gfx1250 3D floors
# it at 32 iterations.
_SPEC_CLASSES = (
    (Gfx1250Spec2D, 1),
    (Gfx1250Spec3D, 32),
)


@pytest.mark.parametrize("num_seqs", (0, 1, 2, 3, 4, 7, 8, 15, 16, 450, 1 << 20))
@pytest.mark.parametrize(
    "spec_cls, floor", _SPEC_CLASSES, ids=[c.__module__ for c, _ in _SPEC_CLASSES]
)
def test_binary_search_iters_mirrors_spec(spec_cls, floor, num_seqs):
    # binary_search_iters is a pure function of num_seqs; bypass __init__
    # validation so the comparison needs no full geometry.
    spec = object.__new__(spec_cls)
    object.__setattr__(spec, "num_seqs", num_seqs)
    problem = P(
        total_q=1,
        num_seqs=num_seqs,
        num_query_heads=8,
        num_kv_heads=8,
        head_size=128,
        block_size=16,
        max_seqlen_q=1,
        max_seqlen_k=1,
        dtype="bf16",
    )
    assert au._binary_search_iters(problem, floor=floor) == spec.binary_search_iters


@pytest.mark.parametrize(
    "arch, path, spec_cls",
    (
        ("gfx942", "2d", Gfx942Spec2D),
        ("gfx942", "3d", Gfx942Spec3D),
        ("gfx950", "2d", Gfx950Spec2D),
        ("gfx950", "3d", Gfx950Spec3D),
    ),
)
def test_specs_search_at_runtime(arch, path, spec_cls):
    assert spec_cls.RUNTIME_SEARCH_ITERS
    assert not hasattr(spec_cls, "binary_search_iters")
    assert au._searches_at_runtime(arch, path)
    assert not au._searches_at_runtime("gfx1250", path)


def _trip_count(num_seqs: int) -> int:
    """``binary_search_seq_idx_trip_count`` on the host: the exponent of the
    round-to-nearest f32 conversion LLVM's ``sitofp`` performs."""
    np = pytest.importorskip("numpy")
    bits = int(
        np.array([num_seqs], dtype=np.int32).astype(np.float32).view(np.int32)[0]
    )
    return max((bits >> 23) - 126, 1)


_BATCHES = sorted(
    {n for n in range(1, 4097)}
    | {(1 << k) + d for k in range(12, 31) for d in (-1, 0, 1)}
    | {(1 << 24) + d for d in range(-8, 9)}
    | {(1 << 31) - 1}
)


def test_runtime_trip_count_covers_every_batch():
    # The search needs bit_length(num_seqs) iterations. Exact below 2**24; past
    # it the conversion may round up to the next power of two, adding one
    # iteration the done guard makes a no-op.
    for n in _BATCHES:
        trip = _trip_count(n)
        if n < 1 << 24:
            assert (
                trip
                == n.bit_length()
                == au._binary_search_iters(
                    P(
                        total_q=n,
                        num_seqs=n,
                        num_query_heads=8,
                        num_kv_heads=8,
                        head_size=128,
                        block_size=16,
                        max_seqlen_q=1,
                        max_seqlen_k=1,
                        dtype="bf16",
                    )
                )
            ), n
        else:
            assert n.bit_length() <= trip <= n.bit_length() + 1, n


@pytest.mark.parametrize("arch,num_cus", [("gfx942", 304), ("gfx950", 256)])
def test_i64_kv_addressing_is_in_the_2d_kernel_name(routing_env, arch, num_cus):
    # i64 K/V addressing changes the 2D loaders, so a binary is identified by
    # it: the name, not only the in-process key, must tell the two apart.
    base = dict(
        total_q=2048,
        num_seqs=2,
        num_query_heads=32,
        num_kv_heads=8,
        head_size=128,
        block_size=16,
        max_seqlen_q=1024,
        max_seqlen_k=1024,
        dtype="bf16",
        num_cus=num_cus,
    )
    block_bytes = 16 * 8 * 128 * 2
    small = P(num_kv_blocks=64, **base)
    large = P(num_kv_blocks=(1 << 31) // block_bytes + 1, **base)
    assert not au._enable_i64_kv_addr(small) and au._enable_i64_kv_addr(large)
    names = [au._tiled_spec_from_problem(p, arch).kernel_name() for p in (small, large)]
    assert "i64" not in names[0].split("_")
    assert "i64" in names[1].split("_")
    # No exp2_fast body used 64-bit KV addressing, so the knob's default follows the
    # 32-bit form only; the i64 token is the one difference besides it.
    if arch == "gfx942":
        # This problem resolves an adopted gfx942 body: the name carries the knob.
        assert names[0].endswith("_e2f")
    else:
        assert not names[0].endswith("_e2f")
    plain = names[0].removesuffix("_e2f")
    assert plain.replace("_bf16_", "_bf16_i64_", 1) == names[1]


@pytest.mark.parametrize(
    "spec_cls", [Gfx942Spec2D, Gfx950Spec2D], ids=["gfx942", "gfx950"]
)
def test_fast_paged_kv_desc_names_its_head_counts(spec_cls):
    # The fast paged-KV descriptor body shifts by a 64/8 K/V stride instead of
    # reading the head-count kernargs, so its name must not share the plain
    # g8 symbol that serves every head pair at that ratio.
    base = dict(
        head_size=64,
        block_size=32,
        tile_size=64,
        num_query_heads=64,
        num_kv_heads=8,
        dtype="bf16",
        num_warps=4,
        use_sinks=False,
        sliding_window=0,
        has_softcap=False,
    )
    plain = spec_cls(**base).kernel_name()
    fast = spec_cls(**base, use_fast_paged_kv_desc=True).kernel_name()
    assert "h64kv8" not in plain.split("_")
    assert fast == plain.replace("_g8_", "_g8_h64kv8_", 1) + "_fastkvdesc"
