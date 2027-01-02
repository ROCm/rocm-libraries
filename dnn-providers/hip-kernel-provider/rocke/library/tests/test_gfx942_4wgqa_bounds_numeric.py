# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""On-GPU guard: the gfx942 4-warp GQA bodies must not read outside a sequence's Q rows, K/V rows
or block-table entries.

The lean natural-QK body (head_size 192 and 256 bf16 causal prefill) walks 64-key
tiles and 128-row Q blocks; the D128 body (GQA sliding-window prefill with a window
over 512, and any D128 shape the 4-warp tuning spec is pinned to, decode included)
walks 32- or 64-key tiles and 128-row Q blocks (32 tokens when head-folded). GQA
D128 windows up to 512 run the K-sliced ring body instead, which walks 64-key tiles.
When a sequence length is not a tile multiple, the last tile covers keys and rows
past the sequence.

Q: the rows past the sequence are never stored, but their loads must stay inside Q. An over-read
only faults when it leaves Q's allocation and the pages behind it are unmapped. That is only
reliable if Q is the first allocation of a fresh process and ends exactly at its allocation's end,
so every case runs in its own spawned process (``_paged_kv_tail.spawn_results``), which also keeps
a fault from poisoning the other cases' HIP context. A one-token decode sequence reads 127 Q rows
past its token without the Q clamp.

K/V: each sequence is surrounded with hostile cache data (``_paged_kv_tail.poison``): its
block-table entries past its own blocks point to a block far outside the cache ("far", the
default: a read faults) or to a NaN block, with NaN in its last block's unused slots ("nan").
Output is checked against an FP64 numpy paged reference; the launches run on ``rocke.runtime``
device arrays. The structural CPU twins are ``TestLeanBodyBoundsReads`` and
``TestD128BodyBoundsReads`` in ``test_d256_gfx942_fast_routing.py``.
"""

from __future__ import annotations

import itertools
import math
from types import SimpleNamespace

import numpy as np
import pytest
from kernels.common import attention_unified as au
from rocke.runtime.device_array import DeviceArray
from rocke.runtime.hip_module import get_device_num_cus
from rocke.tests.gpu import current_device_arch_in

from ._attention_paged_reference import (
    decode_half,
    encode_half,
    paged_attention_reference,
    round_to_half,
)
from ._attention_tiled_launch import launch_unified
from ._paged_kv_tail import TOL, own_blocks, poison, result, spawn_selected

pytestmark = pytest.mark.gpu

_4WARP_SPEC = "gfx942_u2d_gfx942_4warp_nw1_mw32_t64_llvm"

# Q's allocation: its own, at least 12 MiB, rounded up to 2 MiB, so it ends on an allocation
# boundary with no other allocation of this process right behind it.
_TAIL_MIN_BYTES = 12 << 20
_TAIL_ALIGN_BYTES = 2 << 20


def _tail_device(host: np.ndarray, dtype: str | None = None) -> DeviceArray:
    """``host`` as a device array at the very end of its own allocation. Allocate it
    before anything else in the process."""
    span = (
        -(-max(_TAIL_MIN_BYTES, host.nbytes) // _TAIL_ALIGN_BYTES) * _TAIL_ALIGN_BYTES
    )
    buffer = np.zeros(span // host.itemsize, host.dtype)
    buffer[buffer.size - host.size :] = host.reshape(-1)
    device = DeviceArray(buffer) if dtype is None else DeviceArray(buffer, dtype)
    return device.view(host.shape, offset=buffer.size - host.size)


def _tail_array(values, dtype: str) -> DeviceArray:
    """``values`` (float32, exact in ``dtype``) as a device array at the very end of its own
    allocation. Allocate it before anything else in the process."""
    return _tail_device(encode_half(values, dtype), dtype)


def _paged_inputs(c):
    """Q at the end of its allocation (made first), random K/V (float32 values exact in the
    dtype), each sequence's own blocks in a poisoned block table, and the sequence lengths.
    With ``exact_table`` the block table is made first instead, at the end of its
    allocation, one entry per block of the longest sequence and no padding: a page-id read
    past the last sequence's blocks leaves the allocation.
    """
    seqs, hq, hkv, d, bs, dt = c["seqs"], c["hq"], c["hkv"], c["d"], c["bs"], c["dt"]
    rng = np.random.default_rng(c["seed"])
    total_q = sum(s for s, _ in seqs)
    kv_lens = [k for _, k in seqs]
    pages = [-(-k // bs) for k in kv_lens]
    nblocks = sum(pages) + 3
    bt = own_blocks(kv_lens, bs, nblocks, rng)
    bt_device = _tail_device(bt) if c.get("exact_table") else None
    q = round_to_half(rng.standard_normal((total_q, hq, d), dtype=np.float32), dt)
    q_device = DeviceArray(encode_half(q, dt), dt) if bt_device else _tail_array(q, dt)
    kc = round_to_half(rng.standard_normal((nblocks, bs, hkv, d), dtype=np.float32), dt)
    vc = round_to_half(rng.standard_normal((nblocks, bs, hkv, d), dtype=np.float32), dt)
    k_store, v_store = encode_half(kc, dt), encode_half(vc, dt)
    poisoned = poison(k_store, v_store, bt, kv_lens, bs, c["poison"], dt)
    if bt_device is None:
        bt_device = DeviceArray(poisoned)
    return SimpleNamespace(
        q=q,
        q_device=q_device,
        k=kc,
        v=vc,
        k_device=DeviceArray(k_store, dt),
        v_device=DeviceArray(v_store, dt),
        bt=bt,
        bt_device=bt_device,
        pages=pages,
        nblocks=nblocks,
        dtype=dt,
    )


def _problem(x, seqs, hq, hkv, d, bs, window):
    return au.UnifiedAttentionProblem(
        total_q=sum(s for s, _ in seqs),
        num_seqs=len(seqs),
        num_query_heads=hq,
        num_kv_heads=hkv,
        head_size=d,
        block_size=bs,
        max_seqlen_q=max(s for s, _ in seqs),
        max_seqlen_k=max(k for _, k in seqs),
        dtype=x.dtype,
        sliding_window=window,
        num_cus=get_device_num_cus(),
        num_kv_blocks=x.nblocks,
    )


def _launch_production(x, seqs, hq, hkv, d, bs, window):
    """Launch through the production route; return O and the name of the kernel that ran (the
    case runs in a fresh process, so the kernel caches hold only what it launched)."""
    problem = _problem(x, seqs, hq, hkv, d, bs, window)
    assert au._gfx942_4warp_route(
        problem, "gfx942"
    ) is not None or au._gfx942_window_ring_prefill(
        problem, "gfx942"
    ), "case must exercise a 4-warp or window-ring body"
    out = launch_unified(
        problem,
        x.q_device,
        x.k_device,
        x.v_device,
        x.bt_device,
        1.0 / math.sqrt(d),
        q_lens=[s for s, _ in seqs],
        kv_lens=[k for _, k in seqs],
        backend="auto",
    )
    names = {name for _, name in au._ATTN_TILED_CACHE.values()}
    assert (
        len(names) == 1 and not au._ATTN_3D_TILED_CACHE
    ), f"2D {names}, 3D {au._ATTN_3D_TILED_CACHE}"
    return out, names.pop()


def _launch_pinned(x, seqs, hq, hkv, d, bs, window):
    """Launch the 4-warp tuning spec through the dispatcher (the only way to reach
    a 4-warp body on decode); return O and the kernel name it builds."""
    from dispatch.attention import AttentionRequest, dispatch_attention

    assert len({s for s, _ in seqs}) == 1, "pinned cases use one query length"
    result = dispatch_attention(
        AttentionRequest(
            batch=len(seqs),
            nhead_q=hq,
            nhead_k=hkv,
            seqlen_q=seqs[0][0],
            seqlen_k=max(k for _, k in seqs),
            hdim_q=d,
            hdim_v=d,
            arch="gfx942",
            mask_type=2,
            sliding_window=window,
            dtype=x.dtype,
            kv_block_size=bs,
            algorithm="unified_tuning",
            spec_id=_4WARP_SPEC,
        )
    )
    out = DeviceArray(encode_half(np.full(x.q.shape, np.nan), x.dtype), x.dtype)
    tensors = {
        "q": x.q_device,
        "out": out,
        "k": x.k_device,
        "v": x.v_device,
        "cu_seqlens_q": DeviceArray(
            np.array([0, *itertools.accumulate(s for s, _ in seqs)], np.int32)
        ),
        "seqused_k": DeviceArray(np.array([k for _, k in seqs], np.int32)),
        "block_table": x.bt_device,
    }
    result.bind_torch(tensors).launch()
    return decode_half(out.values(), x.dtype), result.build().name


def _max_abs_vs_reference(out, x, seqs, d, window):
    """max |out - ref| over all sequences against the FP64 paged reference with
    the bottom-right causal (and sliding-window) mask, read from each sequence's
    own blocks; asserts the output is finite."""
    worst = 0.0
    starts = itertools.accumulate([0, *(s for s, _ in seqs)])
    for i, ((sq, skv), st) in enumerate(zip(seqs, starts)):
        ref = paged_attention_reference(
            x.q[st : st + sq],
            x.k,
            x.v,
            skv,
            x.bt[i, : x.pages[i]],
            1.0 / math.sqrt(d),
            sliding_window=window,
        )
        o = out[st : st + sq]
        assert np.isfinite(o).all(), f"seq {i}: non-finite output"
        worst = max(worst, float(np.abs(o - ref).max()))
    return worst


def _run(c):
    """Launch one case (in its own process); return (max_abs vs the FP64 reference, kernel
    name). An out-of-bounds read surfaces as a HIP error in the launch's copy back."""
    x = _paged_inputs(c)
    launch = _launch_pinned if c["pinned"] else _launch_production
    args = (c["seqs"], c["hq"], c["hkv"], c["d"])
    out, name = launch(x, *args, c["bs"], c["window"])
    return _max_abs_vs_reference(out, x, c["seqs"], c["d"], c["window"]), name


def _case(id, seqs, hq, hkv, d, bs, suffix, **kw):
    c = {"dt": "bf16", "window": 0, "pinned": False, "poison": "far", "seed": 0}
    c.update(kw, id=id, seqs=seqs, hq=hq, hkv=hkv, d=d, bs=bs, suffix=suffix)
    return c


def _seqs_id(seqs):
    return "_".join(f"{s}x{k}" for s, k in seqs)


# Q-tail cases are chunked prefill (Sq < Skv) with Skv a multiple of the kernel's KV tile widths,
# so only the q-block is partial. Poisoned K/V cases use 232 keys: not a multiple of the block size
# or of a tile width.
LEAN = [
    _case(f"d{d}_{_seqs_id(seqs)}_h{hq}_{hkv}_bs{bs}", seqs, hq, hkv, d, bs, "_4wgqa")
    for d in (192, 256)
    for seqs, hq, hkv, bs in [
        ([(129, 129)], 16, 2, 16),
        ([(129, 129)], 16, 2, 32),
        ([(2, 2)], 12, 2, 16),
        ([(339, 367)], 40, 8, 16),
        ([(513, 513), (77, 2001), (1023, 1023)], 16, 16, 16),
    ]
] + [
    _case("d256_q_tail", [(240, 512)], 8, 2, 256, 16, "_4wgqa"),
    _case("d256_kv_nan", [(232, 232)], 8, 2, 256, 16, "_4wgqa", poison="nan"),
    _case("d256_kv_far", [(232, 232)], 8, 2, 256, 16, "_4wgqa"),
]

# A window over 512 keeps GQA D128 prefill on the 4-warp body; it still clips the
# longer sequences.
_D128_4WARP_WINDOW = 600
_RING = "_ksring_rd2"

D128_SWA = [
    _case(
        f"{_seqs_id(seqs)}_{dt}_h{hq}_{hkv}_bs{bs}",
        seqs,
        hq,
        hkv,
        128,
        bs,
        suffix,
        dt=dt,
        window=_D128_4WARP_WINDOW,
    )
    for seqs in ([(129, 129)], [(339, 367)], [(513, 513), (77, 2001), (1023, 1023)])
    for dt, hq, hkv, bs, suffix in [
        ("bf16", 32, 8, 16, "_4wgqa_fold"),
        ("fp16", 32, 8, 16, "_4wgqa"),
        ("bf16", 64, 8, 32, "_4wgqa"),
        ("bf16", 32, 8, 64, "_4wgqa"),
    ]
] + [
    _case(id, seqs, 8, 2, 128, bs, suffix, window=_D128_4WARP_WINDOW, poison=mode)
    for id, seqs, bs, suffix, mode in [
        ("fold_q_tail", [(240, 512)], 16, "_4wgqa_fold", "far"),
        ("fold_ragged_q_tail", [(100, 128), (240, 512)], 16, "_4wgqa_fold", "far"),
        ("nonfold_bs64_q_tail", [(240, 512)], 64, "_4wgqa", "far"),
        ("fold_kv_nan", [(232, 232)], 16, "_4wgqa_fold", "nan"),
        ("fold_kv_far", [(232, 232)], 16, "_4wgqa_fold", "far"),
        ("fold_ragged_kv_nan", [(100, 100), (232, 232)], 16, "_4wgqa_fold", "nan"),
        ("nonfold_bs64_kv_nan", [(232, 232)], 64, "_4wgqa", "nan"),
    ]
]

D128_SWA_RING = [
    _case(
        f"ring_{_seqs_id(seqs)}_{dt}_h{hq}_{hkv}_bs{bs}",
        seqs,
        hq,
        hkv,
        128,
        bs,
        _RING,
        dt=dt,
        window=64,
    )
    for seqs in ([(129, 129)], [(339, 367)], [(513, 513), (77, 2001), (1023, 1023)])
    for dt, hq, hkv, bs in [
        ("bf16", 32, 8, 16),
        ("fp16", 32, 8, 16),
        ("bf16", 64, 8, 32),
        ("bf16", 32, 8, 64),
    ]
] + [
    _case(f"ring_{id}", seqs, 8, 2, 128, bs, _RING, window=64, poison=mode)
    for id, seqs, bs, mode in [
        ("q_tail", [(240, 512)], 16, "far"),
        ("ragged_q_tail", [(100, 128), (240, 512)], 16, "far"),
        ("bs64_q_tail", [(240, 512)], 64, "far"),
        ("kv_nan", [(232, 232)], 16, "nan"),
        ("kv_far", [(232, 232)], 16, "far"),
        ("ragged_kv_nan", [(100, 100), (232, 232)], 16, "nan"),
        ("bs64_kv_nan", [(232, 232)], 64, "nan"),
        ("bs32_kv_nan", [(232, 232)], 32, "nan"),
        ("bs32_kv_far", [(232, 232)], 32, "far"),
    ]
]
# The last 64-key tile spans 4 (bs16) or 2 (bs32) block-table entries, the last ones
# past the sequence's blocks and past the table's allocation.
D128_SWA_RING += [
    _case(
        f"ring_exact_table_bs{bs}",
        [(2001, 2001)],
        8,
        2,
        128,
        bs,
        _RING,
        window=64,
        exact_table=True,
    )
    for bs in (16, 32)
]

# KV lengths in (4064, 4096) that are not tile multiples: the gfx942 decode tuning shape that
# faulted (B=64, Hq=64, Hkv=4). Then decode shapes whose Q over-read faulted under the pinned spec.
_TUNING_SEQS = [(1, 4095 - (7 * i) % 31) for i in range(64)]
D128_DECODE_PINNED = [
    _case("h64_4", _TUNING_SEQS, 64, 4, 128, 16, "_4wgqa", pinned=True),
    _case(
        "h32_8_w128",
        _TUNING_SEQS,
        32,
        8,
        128,
        16,
        "_4wgqa_fold",
        window=128,
        pinned=True,
    ),
    _case("b1_q_tail", [(1, 512)], 16, 2, 128, 16, "_4wgqa", pinned=True),
    _case("b4_q_tail", [(1, 512)] * 4, 16, 2, 128, 16, "_4wgqa", pinned=True),
    _case(
        "b4_kv_nan", [(1, 232)] * 4, 16, 2, 128, 16, "_4wgqa", pinned=True, poison="nan"
    ),
    _case("b4_kv_far", [(1, 232)] * 4, 16, 2, 128, 16, "_4wgqa", pinned=True),
]

# Rough gfx942 CI seconds of the two 64-sequence decode cases; the others take
# about a second. The CI shards and their workers share these heavy keys
# (rocke.tests.ctest_shard).
_DECODE_PINNED_SHARD_COSTS = {"h64_4": 8, "h32_8_w128": 9}


def _decode_pinned_params() -> list:
    """``D128_DECODE_PINNED`` as parameters, each heavy case with its shard cost.
    A cost for a case id the list does not have (a renamed case) is refused, so
    a cost cannot silently drop."""
    case_ids = {case["id"] for case in D128_DECODE_PINNED}
    unknown = sorted(set(_DECODE_PINNED_SHARD_COSTS) - case_ids)
    if unknown:
        raise ValueError(
            f"_decode_pinned_params failed - _DECODE_PINNED_SHARD_COSTS ids={unknown}, "
            "expected ids of D128_DECODE_PINNED"
        )
    return [
        pytest.param(
            case,
            id=case["id"],
            marks=(
                [pytest.mark.rocke_shard_cost(_DECODE_PINNED_SHARD_COSTS[case["id"]])]
                if case["id"] in _DECODE_PINNED_SHARD_COSTS
                else []
            ),
        )
        for case in D128_DECODE_PINNED
    ]


@pytest.fixture(scope="module")
def results(request):
    """Start each selected case in its own fresh process up front, on a gfx942 device; the tests
    collect the results."""
    current_device_arch_in(("gfx942",), "the gfx942 4-warp bounds check")
    yield from spawn_selected(request, _run)


def _check(results, case):
    worst, name = result(results, case["id"])
    assert name.endswith(case["suffix"]), name
    assert worst <= TOL


@pytest.mark.parametrize("case", LEAN, ids=lambda c: c["id"])
def test_lean_body_reads_in_bounds(case, results):
    _check(results, case)


@pytest.mark.parametrize("case", D128_SWA, ids=lambda c: c["id"])
def test_d128_swa_reads_in_bounds(case, results):
    _check(results, case)


@pytest.mark.parametrize("case", D128_SWA_RING, ids=lambda c: c["id"])
def test_d128_swa_ring_reads_in_bounds(case, results):
    _check(results, case)


@pytest.mark.parametrize("case", _decode_pinned_params())
def test_d128_decode_pinned_reads_in_bounds(case, results):
    _check(results, case)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
