# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Arch-neutral pieces of the torch-free dense paged GPU tests
(``test_attention_dense_paged_<arch>_gpu.py``): the cases, a poisoned page cache
built from numpy, the launch from device buffers, the float64 reference over the
pages the block table names, and the checks. numpy only at import; ``rocke.runtime``
is imported when a launch runs, so the CPU lane can collect the arch files.

Layout: packed ``q``/``out`` ``[total_q, Hq, D]``, page caches
``[num_kv_blocks, block_size, Hkv, D]``, ``block_tables [batch, max_pages]`` and
``kv_lens [batch]`` int32, ``cu_seqlens_q [batch + 1]`` int32.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

# The one device-buffer import: the torch-free stand-in for a torch tensor.
from _attention_device_array import DeviceArray
from _dense_bias_common import from_bits, max_abs, round_to, to_bits, tolerance
from rocke.numeric.sdpa_reference import sdpa_reference

HQ, HKV = 8, 2
# Table columns past a sequence's own pages: the kernel must never read them.
_PAD_ID = 0x7FFF_FFFF
# Output rows past the packed output: a tail store its guard missed lands there.
_OUT_GUARD_ROWS = 256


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


@dataclass
class PagedInputs:
    """Host arrays of one case. ``q``, ``k_cache``, ``v_cache`` hold float32
    values of the case's dtype; unused pages and each last page's slots past its
    sequence's length are NaN."""

    q: np.ndarray
    k_cache: np.ndarray
    v_cache: np.ndarray
    table: np.ndarray
    kv_lens: np.ndarray
    cu_seqlens_q: np.ndarray


def paged_inputs(case: PagedCase, *, seed: int = 0) -> PagedInputs:
    """Seeded inputs of ``case`` in a cache built to catch any read the kernel
    must not use: twice the needed pages at permuted ids, NaN in every unused page
    (block 0 included, which out-of-range ids fall back to) and in each last page
    past the sequence's length, table padding with an invalid id."""
    rng = np.random.default_rng(seed)
    bs, d, dtype = case.block_size, case.d, case.dtype
    q = round_to(rng.standard_normal((sum(case.q_lens), HQ, d)), dtype)
    pages = [-(-n // bs) for n in case.kv_lens]
    num_blocks = 2 * sum(pages) + 1
    phys = 1 + rng.permutation(num_blocks - 1)[: sum(pages)]
    k_cache = np.full((num_blocks, bs, HKV, d), np.nan, np.float32)
    v_cache = np.full_like(k_cache, np.nan)
    width = max(1, *pages, -(-case.max_kv // bs))
    table = np.full((len(case.kv_lens), width), _PAD_ID, np.int32)
    first = 0
    for b, n in enumerate(case.kv_lens):
        ids = phys[first : first + pages[b]]
        first += pages[b]
        table[b, : pages[b]] = ids
        k = round_to(rng.standard_normal((n, HKV, d)), dtype)
        v = round_to(rng.standard_normal((n, HKV, d)), dtype)
        for p, page in enumerate(ids):
            rows = slice(p * bs, min(n, (p + 1) * bs))
            k_cache[page, : rows.stop - rows.start] = k[rows]
            v_cache[page, : rows.stop - rows.start] = v[rows]
    cu = np.concatenate([[0], np.cumsum(case.q_lens)]).astype(np.int32)
    kv_lens = np.asarray(case.kv_lens, np.int32)
    return PagedInputs(q, k_cache, v_cache, table, kv_lens, cu)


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


_LAUNCHERS: dict = {}


def launch(kernel_module, arch: str, spec, inputs: PagedInputs, scale: float):
    """Launch ``spec`` from ``kernel_module`` (``kernels.<arch>.attention_dense``)
    on ``inputs``; returns the float32 output with its guard rows
    (``_OUT_GUARD_ROWS`` past ``total_q``), NaN wherever the kernel stored nothing. The
    kernargs are packed as ``run_attention_dense_torch`` packs them, minus its
    host checks (the CPU tests of the paged launch cover those)."""
    from kernels.common._attention_dense_paged import paged_launch_args
    from kernels.common.attention_dense_spec import attention_dense_cache_key
    from rocke.helpers.compile import compile_kernel
    from rocke.runtime import KernelLauncher, LaunchConfig
    from rocke.runtime.hip_module import Runtime

    key = attention_dense_cache_key(spec, arch=arch)
    launcher = _LAUNCHERS.get(key)
    if launcher is None:
        art = compile_kernel(
            kernel_module.build_attention_dense(spec, arch=arch),
            arch=arch,
            backend="python",
            capture_ir_text=False,
        )
        launcher = KernelLauncher(
            hsaco=art.hsaco,
            kernel_name=art.kernel_name,
            signature=kernel_module.attention_dense_signature(spec),
        )
        _LAUNCHERS[key] = launcher
    rt = Runtime()
    total = inputs.q.shape[0]
    # Every byte 0xFF is NaN in fp16 and bf16.
    out = DeviceArray(
        rt, np.full((total + _OUT_GUARD_ROWS, HQ, spec.head_size), 0xFFFF, np.uint16)
    )
    table = DeviceArray(rt, inputs.table)
    vals = {
        "q_ptr": DeviceArray(rt, to_bits(inputs.q, spec.dtype)),
        "k_ptr": DeviceArray(rt, to_bits(inputs.k_cache, spec.dtype)),
        "v_ptr": DeviceArray(rt, to_bits(inputs.v_cache, spec.dtype)),
        "o_ptr": out,
        "scale": float(scale),
        "cu_seqlens_q": DeviceArray(rt, inputs.cu_seqlens_q),
    }
    vals.update(kernel_module.attention_dense_runtime_args(spec))
    vals.update(paged_launch_args(table, DeviceArray(rt, inputs.kv_lens)))
    # A synchronous launch: the kernel has finished when this returns.
    launcher(
        vals,
        config=LaunchConfig(
            grid=kernel_module.attention_dense_grid(spec),
            block=kernel_module.attention_dense_block(spec),
        ),
    )
    return from_bits(out.read(), spec.dtype)


def gathered_kv(inputs: PagedInputs):
    """Packed ``(k, v)`` ``[sum(kv_lens), Hkv, D]``: each sequence's first
    ``kv_len`` keys read from the pages its table row names."""
    bs = inputs.k_cache.shape[1]
    ks, vs = [], []
    for row, n in zip(inputs.table, inputs.kv_lens):
        ids = row[: -(-int(n) // bs)]
        ks.append(inputs.k_cache[ids].reshape(-1, HKV, inputs.k_cache.shape[3])[:n])
        vs.append(inputs.v_cache[ids].reshape(-1, HKV, inputs.v_cache.shape[3])[:n])
    return np.concatenate(ks), np.concatenate(vs)


def reference(
    case: PagedCase, inputs: PagedInputs, scale: float
) -> tuple[np.ndarray, np.ndarray]:
    """float64 ``(O [total_q, Hq, D], LSE [total_q, Hq])`` per sequence under the
    case's mask, each sequence with its own lengths; LSE is -inf on a row that
    sees no key."""
    k, v = gathered_kv(inputs)
    kv_offsets = np.concatenate([[0], np.cumsum(inputs.kv_lens)])
    if case.window:
        band = {"left_bound": case.window - 1, "right_bound": 0}
    elif case.bottom_right:
        band = {"causal_bottom_right": True}
    else:
        band = {"causal": True}
    return sdpa_reference(
        inputs.q,
        k,
        v,
        scale=scale,
        q_offsets=inputs.cu_seqlens_q,
        kv_offsets=kv_offsets,
        **band,
    )


def run_case(case_name: str, kernel_module, arch: str, spec_id: str) -> None:
    """Build, launch and check one :data:`CASES` entry: no store past the packed
    output, every row finite, rows that see no key exactly zero, the rest within
    the dtype's tolerance of the reference."""
    case = CASES[case_name]
    inputs = paged_inputs(case)
    spec = dispatched_spec(case, arch, spec_id, inputs.k_cache.shape[0])
    scale = 1.0 / math.sqrt(case.d)
    got = launch(kernel_module, arch, spec, inputs, scale)
    total = inputs.q.shape[0]
    assert np.isnan(got[total:]).all(), "store past the packed output"
    got = got[:total]
    ref, lse = reference(case, inputs, scale)
    keyless = np.isneginf(lse)
    cu = inputs.cu_seqlens_q
    for b, (n, m) in enumerate(zip(case.kv_lens, case.q_lens)):
        rows = slice(int(cu[b]), int(cu[b + 1]))
        name = f"{case_name} seq{b} q{m} kv{n}"
        assert np.isfinite(got[rows]).all(), f"{name}: NaN (unwritten row or bad read)"
        empty = keyless[rows]
        assert not got[rows][empty].any(), f"{name}: a row without keys is not zero"
        err = max_abs(got[rows][~empty], ref[rows][~empty]) if (~empty).any() else 0.0
        assert err < tolerance(case.dtype), f"{name}: max_abs={err:.3e}"
