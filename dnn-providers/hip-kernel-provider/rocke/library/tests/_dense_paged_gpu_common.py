# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Arch-neutral cases of the dense paged GPU tests
(``test_attention_dense_paged_<arch>_gpu.py``): each case's request goes through
unpinned dispatch, and the spec it serves runs on a poisoned page cache
(``_dense_paged_varlen_inputs``) against the float64 reference of every sequence
on its own lengths.

Layout: packed ``q``/``out`` ``[total_q, Hq, D]``, page caches
``[num_kv_blocks, block_size, Hkv, D]``, ``block_tables [batch, max_pages]`` and
``kv_lens [batch]`` int32, ``cu_seqlens_q [batch + 1]`` int32.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

from ._dense_paged_varlen_inputs import (
    check_sequences,
    guarded_packed_output,
    paged_varlen_inputs,
)

HQ, HKV = 8, 2


@dataclass(frozen=True)
class PagedCase:
    """One packed paged launch: per-sequence KV and query lengths, the mask, the
    forced i64 page base, and request maxima above the lengths (0: the lengths'
    own maxima)."""

    kv_lens: tuple[int, ...]
    q_lens: tuple[int, ...]
    dtype: str
    d: int
    block_size: int
    bottom_right: bool = False
    i64: bool = False
    window: int = 0
    max_q: int = 0
    max_kv: int = 0


CASES = {
    # Sequence 0: more queries than keys, and its KV ends inside a KV tile and a
    # page; sequence 1 has no keys (its rows output zeros, SEM-010); sequence 2
    # makes both maxima 300, so the request itself has equal lengths.
    "varlen_top_left": PagedCase((200, 0, 300), (300, 64, 100), "fp16", 128, 16),
    # A mid-tile diagonal shift, shift 0 over several query blocks, a large shift
    # on a 17-row query.
    "varlen_bottom_right": PagedCase(
        (491, 300, 777), (100, 300, 17), "bf16", 128, 16, bottom_right=True
    ),
    # A small cache through the 64-bit page base: a sequence ending inside a Q and
    # a KV tile, a two-page one, an empty one and a tile-aligned one.
    "i64_page_base": PagedCase(
        (1000, 17, 0, 512), (1000, 17, 0, 512), "bf16", 64, 64, i64=True
    ),
    # One sequence whose seqused_k is below max_seqlen_k, query lengths on whole Q
    # tiles (so only the key count tells the varlen body from the single-sequence
    # one); the keys past it are NaN, so any read of them shows. No keys at all
    # (O = 0, SEM-010):
    "one_seq_no_keys": PagedCase((0,), (256,), "fp16", 128, 16, max_kv=512),
    # Keys ending inside a KV tile and a page:
    "one_seq_kv_inside_tile": PagedCase((200,), (512,), "bf16", 128, 16, max_kv=512),
    # More queries than keys, top-left:
    "one_seq_more_queries": PagedCase((100,), (512,), "fp16", 64, 16, max_kv=1024),
    # A window whose last query rows see no key:
    "one_seq_window_keyless_rows": PagedCase(
        (100,), (512,), "fp16", 128, 16, window=128, max_kv=1024
    ),
    # Bottom-right at equal maxima: the diagonal follows the sequence's own
    # lengths, not the maxima.
    "one_seq_bottom_right_equal_maxima": PagedCase(
        (491,), (100,), "bf16", 64, 16, bottom_right=True, max_q=1024, max_kv=1024
    ),
}


def paged_request(case: PagedCase, arch: str):
    """The unpinned paged request of ``case`` (lengths are the maxima)."""
    from dispatch.attention import AttentionRequest

    return AttentionRequest(
        batch=len(case.kv_lens),
        nhead_q=HQ,
        nhead_k=HKV,
        seqlen_q=max(case.max_q, *case.q_lens),
        seqlen_k=max(case.max_kv, *case.kv_lens),
        hdim_q=case.d,
        hdim_v=case.d,
        arch=arch,
        mask_type=2 if case.bottom_right else 1,
        sliding_window=case.window,
        dtype=case.dtype,
        layout="paged",
        kv_block_size=case.block_size,
    )


def dispatched_spec(case: PagedCase, arch: str, spec_id: str, num_kv_blocks: int):
    """The kernel spec unpinned dispatch serves ``case`` with, on a cache of
    ``num_kv_blocks``; asserts it is the paged varlen dense body ``spec_id``."""
    from dispatch.attention import dispatch_attention

    result = dispatch_attention(paged_request(case, arch))
    assert result.candidate.spec_id == spec_id, result.candidate.spec_id
    spec = result.spec.with_num_kv_blocks(num_kv_blocks).kernel_spec
    assert spec.paged and spec.varlen
    assert spec.causal_bottom_right == case.bottom_right
    assert not spec.use_i64_kv_addr
    return replace(spec, use_i64_kv_addr=True) if case.i64 else spec


def run_case(case_name: str, kernel_module, arch: str, spec_id: str) -> None:
    """Build, launch (``kernel_module.run_attention_dense_torch``, the arch's
    public entry) and check one :data:`CASES` entry: no store outside the packed
    output, every row finite, rows that see no key exactly zero, the rest within
    the attention bound of the reference."""
    case = CASES[case_name]
    inputs = paged_varlen_inputs(
        case.kv_lens,
        case.block_size,
        case.d,
        case.dtype,
        hq=HQ,
        hkv=HKV,
        q_lens=case.q_lens,
        table_width=-(-case.max_kv // case.block_size),
    )
    spec = dispatched_spec(case, arch, spec_id, inputs.k_cache.shape[0])
    scale = 1.0 / math.sqrt(case.d)
    out = guarded_packed_output(inputs, case.dtype)
    kernel_module.run_attention_dense_torch(
        spec=spec,
        q=inputs.q,
        k=inputs.k_cache,
        v=inputs.v_cache,
        out=out,
        scale=scale,
        **inputs.paged_args(),
    )
    ref, _ = inputs.reference(scale, window=case.window, bottom_right=case.bottom_right)
    check_sequences(inputs, out, ref, case.dtype, case_name)
