# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""On-GPU guardrail: the tiled 2D and 3D unified-attention kernels (gfx942, gfx950) must not read
K/V outside a sequence. See ``_paged_kv_tail`` for how each case surrounds the sequences with
hostile cache data. A 2D case runs the default spec for its path, or that spec with the overrides
it names; a 3D case runs an explicit segment spec with the knobs it names. The launches run on
``rocke.runtime`` device arrays and each sequence is compared with the FP64 numpy paged reference.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from rocke.numeric.fp8 import (
    fp8e4m3_decode_table,
    fp8e4m3_round,
    fp8e4m3fnuz_decode_table,
    fp8e4m3fnuz_round,
)
from rocke.runtime.device_array import DeviceArray
from rocke.tests.gpu import current_device_arch_in

from ._attention_paged_reference import encode_half, paged_attention_reference
from ._attention_tiled_launch import launch_unified
from ._attention_unified_support import random_half
from ._paged_kv_tail import (
    POISON_MODES,
    TOL,
    own_blocks,
    poison,
    result,
    spawn_selected,
)

pytestmark = pytest.mark.gpu

# Claimed cache size that switches the default spec to 64-bit K/V addressing (the tensors stay
# small: the kernel only addresses the sequences' own blocks).
I64_NUM_KV_BLOCKS = 1 << 17


def _fp8_caches(k, v, arch):
    """``k`` and ``v`` quantized to the arch's fp8 e4m3 (fnuz on gfx942) with scale 1: the raw
    codes the kernel reads, the float32 values the reference reads, and the storage name.
    """
    fnuz = arch == "gfx942"
    round_codes = fp8e4m3fnuz_round if fnuz else fp8e4m3_round
    storage = "fp8e4m3fnuz" if fnuz else "fp8e4m3"
    table = (fp8e4m3fnuz_decode_table if fnuz else fp8e4m3_decode_table)()
    codes = [np.asarray(round_codes(cache), np.uint8) for cache in (k, v)]
    return codes, [np.asarray(table)[c].astype(np.float32) for c in codes], storage


def _run(case):
    """Run one case on the path it names; return max |O - reference| (NaN for a NaN output)."""
    from dispatch.attention.common import AttentionTuningSpec
    from dispatch.attention.tuning_specs import (
        ExplicitAttention3DConfig,
        make_explicit_attention_3d_specs,
    )
    from kernels.common import attention_unified as au
    from rocke.runtime.hip_module import get_device_num_cus

    arch = case["arch"]
    q_lens = [q for q, _ in case["seq_lens"]]
    kv_lens = [kv for _, kv in case["seq_lens"]]
    bs, hq, hk, d = case["bs"], case["hq"], case["hk"], case["d"]
    # each sequence its own blocks, plus the spare one
    num_blocks = sum(-(-kv // bs) for kv in kv_lens) + 1
    rng = np.random.default_rng(0)
    q = random_half(rng, (sum(q_lens), hq, d), "bf16")
    k = random_half(rng, (num_blocks, bs, hk, d), "bf16")
    v = random_half(rng, (num_blocks, bs, hk, d), "bf16")
    table = own_blocks(kv_lens, bs, num_blocks, rng)
    if case["fp8"]:
        # The reference reads the same quantized values (scales are 1).
        (k_store, v_store), (k_ref, v_ref), storage = _fp8_caches(k, v, arch)
        kv_dtype = "fp8e4m3"
    else:
        k_store, v_store = encode_half(k, "bf16"), encode_half(v, "bf16")
        k_ref, v_ref, storage, kv_dtype = k, v, "bf16", "bf16"
    scale = 1 / math.sqrt(d)
    starts = np.cumsum([0, *q_lens])
    ref = np.concatenate(
        [
            paged_attention_reference(
                q[starts[b] : starts[b + 1]], k_ref, v_ref, kv_len, table[b], scale
            )
            for b, kv_len in enumerate(kv_lens)
        ]
    )
    padded = poison(k_store, v_store, table, kv_lens, bs, case["poison"], storage)
    num_kv_blocks = I64_NUM_KV_BLOCKS if case["i64"] else num_blocks
    problem = au.UnifiedAttentionProblem(
        total_q=sum(q_lens),
        num_seqs=len(q_lens),
        num_query_heads=hq,
        num_kv_heads=hk,
        head_size=d,
        block_size=bs,
        max_seqlen_q=max(q_lens),
        max_seqlen_k=max(kv_lens),
        dtype="bf16",
        use_fp8=case["fp8"],
        fp8_fnuz=case["fp8"] and arch == "gfx942",
        num_cus=get_device_num_cus(),
        num_kv_blocks=num_kv_blocks,
    )
    reduce = None
    if case["path"] == "3d":
        config = ExplicitAttention3DConfig(
            num_segments=0,
            tile_policy=case["tile"],
            knobs=tuple(case["overrides"].items()),
        )
        spec, reduce = make_explicit_attention_3d_specs(problem, config, arch=arch)
    else:
        spec = au._tiled_spec_from_problem(problem, arch, overrides=case["overrides"])
    assert spec.use_i64_kv_addr == case["i64"]
    # A dropped knob would run the default loader instead of the one the case names.
    for knob, value in case["overrides"].items():
        assert getattr(spec, knob) == value, f"{knob}={value} did not take effect"
    tuning_spec = AttentionTuningSpec(
        path=case["path"],
        arch=arch,
        builder_kind="tiled_3d" if case["path"] == "3d" else "tiled",
        compile_backend="llvm",
        candidate_name="kv_tail",
        tuning_id=f"kv_tail_{case['id']}",
        kernel_spec=spec,
        reduce_spec=reduce,
        num_kv_blocks=num_kv_blocks,
    )
    # An out-of-bounds read surfaces as a HIP error in the launch's synchronizing copy back.
    out = launch_unified(
        problem,
        q,
        DeviceArray(k_store, kv_dtype),
        DeviceArray(v_store, kv_dtype),
        DeviceArray(padded),
        scale,
        q_lens=q_lens,
        kv_lens=kv_lens,
        tuning_spec=tuning_spec,
    )
    diff = np.abs(out - ref)
    return float("nan") if np.isnan(diff).any() else float(diff.max())


def _shape(
    name,
    seq_lens,
    bs,
    hq=32,
    hk=8,
    d=128,
    fp8=False,
    i64=False,
    overrides=None,
    path="2d",
    tile="1x",
    arches=("gfx942", "gfx950"),
    arch_overrides=None,
):
    """One shape, run on each of ``arches``; ``arch_overrides`` maps an arch to the
    overrides it adds to ``overrides``."""
    return {
        "name": name,
        "seq_lens": seq_lens,
        "bs": bs,
        "hq": hq,
        "hk": hk,
        "d": d,
        "fp8": fp8,
        "i64": i64,
        "overrides": overrides or {},
        "path": path,
        "tile": tile,
        "arches": arches,
        "arch_overrides": arch_overrides or {},
    }


# Lengths that are not a multiple of any block size or tile width; ragged batches put shorter
# sequences next to longer ones (their block-table rows end early).
_DECODE_LENS = [(1, 1001), (1, 777), (1, 130), (1, 1500)]
_SHAPES = [
    _shape("prefill_2d_bs16", [(1000, 1000)], 16),
    _shape("prefill_2d_bs64", [(1000, 1000)], 64),
    _shape("prefill_2d_ragged_bs16", [(300, 300), (1000, 1000)], 16),
    _shape("chunked_2d_small_q_bs16", [(200, 1000)], 16),
    _shape("decode_2d_bs16", _DECODE_LENS, 16),
    _shape("decode_2d_bs64", _DECODE_LENS, 64),
    _shape("decode_2d_d256_bs16", _DECODE_LENS, 16, hq=16, hk=2, d=256),
    _shape("prefill_2d_i64_bs16", [(1000, 1000)], 16, i64=True),
    # i64 page copies with K through global_load_lds take the wave-uniform V-tail bound.
    _shape(
        "decode_2d_i64_gldsk_bs16",
        _DECODE_LENS,
        16,
        i64=True,
        overrides={"use_global_load_lds_k": True},
        arches=("gfx942",),
    ),
    _shape("prefill_2d_d64_bs32", [(1000, 1000)], 32, hq=64, hk=8, d=64),
    _shape(
        "prefill_2d_fast_d64_bs32",
        [(1000, 1000)],
        32,
        hq=64,
        hk=8,
        d=64,
        overrides={
            "use_fast_paged_kv_desc": True,
            "tile_size": 64,
            "num_warps": 4,
        },
        # gfx942's sliced-K ring has no fast-descriptor path
        arch_overrides={"gfx942": {"use_k_sliced_ring": False}},
    ),
    _shape("prefill_2d_fp8_bs16", [(1000, 1000)], 16, fp8=True, arches=("gfx950",)),
    # gfx950 page copies whose copy spans pages (32 tokens of 16-token pages: each wave's
    # part has its own page) and whose copy ends mid-row (head size 192).
    *(
        _shape(
            f"{kind}_2d_{name}{'_i64' if i64 else ''}",
            lens,
            16,
            hq=hq,
            hk=hk,
            d=d,
            i64=i64,
            overrides={"num_warps": 4, "tile_size": 64},
            arches=("gfx950",),
        )
        for name, hq, hk, d in (
            ("d64_bs16_4w", 32, 8, 64),
            ("d192_bs16_4w", 16, 16, 192),
        )
        for kind, lens in (
            ("prefill", [(300, 300), (1000, 1000)]),
            ("decode", _DECODE_LENS),
        )
        for i64 in (False, True)
    ),
    # Tiled 3D (split-KV segments): each V loader variant.
    _shape("decode_3d_bs16", _DECODE_LENS, 16, path="3d"),
    _shape("decode_3d_b16_bs16", _DECODE_LENS * 4, 16, path="3d"),
    _shape(
        "decode_3d_bs16_page_ids",
        _DECODE_LENS,
        16,
        path="3d",
        overrides={"use_wave_page_id_load": True},
    ),
    _shape(
        "decode_3d_bs16_swizzle",
        _DECODE_LENS,
        16,
        path="3d",
        overrides={"use_kv_lds_swizzle": True},
    ),
    _shape(
        "decode_3d_d64_bs32_page_ids",
        _DECODE_LENS,
        32,
        hq=64,
        hk=8,
        d=64,
        path="3d",
        overrides={"use_wave_page_id_load": True},
    ),
    _shape("decode_3d_bs64", _DECODE_LENS, 64, path="3d"),
    _shape(
        "decode_3d_bs64_half_tile",
        _DECODE_LENS,
        64,
        path="3d",
        tile="half",
        arches=("gfx942",),
    ),
    _shape(
        "decode_3d_bs16_two_page_tile",
        _DECODE_LENS,
        16,
        path="3d",
        tile="2x",
        arches=("gfx950",),
    ),
    _shape("decode_3d_d64_bs32", _DECODE_LENS, 32, hq=64, hk=8, d=64, path="3d"),
    _shape("decode_3d_d256_bs16", _DECODE_LENS, 16, hq=16, hk=2, d=256, path="3d"),
    _shape(
        "decode_3d_d192_bs16",
        _DECODE_LENS,
        16,
        hq=16,
        hk=16,
        d=192,
        path="3d",
        arches=("gfx950",),
    ),
    _shape(
        "decode_3d_i64_bs16",
        _DECODE_LENS,
        16,
        i64=True,
        path="3d",
        arches=("gfx950",),
    ),
    _shape(
        "decode_3d_bs16_wide",
        _DECODE_LENS,
        16,
        path="3d",
        overrides={"use_wide_kv_load": True},
        arches=("gfx942",),
    ),
    _shape("decode_3d_fp8_bs16", _DECODE_LENS, 16, fp8=True, path="3d"),
]
# Every shape on every arch it names, so each case is collected on every runner and skips,
# naming its arch, where the GPU is another one.
CASES = [
    dict(
        shape,
        arch=arch,
        overrides={**shape["overrides"], **shape["arch_overrides"].get(arch, {})},
        id=f"{shape['name']}_{arch}",
    )
    for shape in _SHAPES
    for arch in shape["arches"]
]
# Each case runs under every poisoning ``_paged_kv_tail.POISON_MODES`` lists: the NaN-filled
# spare block, a block id far outside the cache, and the -1 and INT32_MAX tail entries callers
# leave in a table. No kernel may dereference a table entry past a sequence's own pages, a
# next-tile prefetch of the page id included.


def _poisoned(case, poison):
    """The job of ``case`` under ``poison``: every poisoning of a case launches one kernel,
    so they run in one process (``process``), which compiles it once."""
    return dict(case, poison=poison, id=f"{case['id']}_{poison}", process=case["id"])


@pytest.fixture(scope="module")
def results(request):
    """Start each selected case of this device's arch in a fresh process up front, on a
    gfx942 or gfx950 device; the tests collect the results."""
    arch = current_device_arch_in(("gfx942", "gfx950"), "the K/V tail guardrail")
    yield from spawn_selected(
        request,
        _run,
        keep=lambda job: job["arch"] == arch,
        case_of=lambda params: _poisoned(params["case"], params["poison"]),
        process_of=lambda job: job["process"],
    )


# Every poisoning of a case shares a CI shard, so its kernel compiles in one shard only.
@pytest.mark.rocke_shard_group("case")
@pytest.mark.parametrize("poison", POISON_MODES)
@pytest.mark.parametrize("case", CASES, ids=lambda c: c["id"])
def test_kv_tail_reads_in_bounds(case, poison, results):
    current_device_arch_in((case["arch"],), f"the K/V tail case {case['id']}")
    assert result(results, _poisoned(case, poison)["id"]) <= TOL


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
