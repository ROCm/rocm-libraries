# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""DSA top-k selection (stage two of DeepSeek Sparse Attention) -- gfx942 / gfx950.

The lightning indexer scores every allowed key for each query. This stage turns
one score row into the list of key positions the subset attention reads::

    topk_idx[t, :]  = the k key positions with the highest I(t, s), ascending
    topk_count[t]   = how many of those entries are real

Selection is per query row and causal: row ``t`` chooses only among key positions
at or before its own position, so a row early in the sequence has fewer than k
candidates and reports a shorter count. When ``seqlen_k <= k`` there is nothing to
select -- the top k of everything is everything -- and the request takes the dense
fallback instead, so the validator refuses that shape rather than emitting a
kernel that would be a slow identity.

Algorithm (see ``build_dsa_topk``): a counting-only radix select. Scores are
mapped to an order-preserving uint32 key, a fixed number of histogram passes
narrow to the exact k-th threshold, and a final pass walks the row in ascending
position order compacting through a prefix scan. Walking in position order is
what makes the output sorted without a sort step, and it also makes the
tie-break at the threshold deterministic (lowest position wins), which is what
lets the correctness gate be an exact index-set match rather than a tolerance.

The algorithm is counting-only because the DSL has ``atomic_add`` but no
``atomic_max``, ``atomic_min`` or ``atomic_cas``, so a candidate heap or a
lock-free threshold refinement has no primitive to stand on. It also keeps the
on-chip working set to the histogram and one scan buffer, a few KB, rather than
the ~16 KB per query a streaming best-of-k set would hold against the 64 KB cap.

Numerics: scores are finite by contract, and the kernel neither rejects nor
keeps NaN (it runs no ``fcmp uno`` test, see ``dsl_docs/numerics/datatype_f32.md``).
The order-preserving key ranks a positive NaN above every real score, where the
host oracle ranks any NaN last, so a NaN reaching this kernel fails the
exact-match gate rather than passing silently. That divergence is the intended
safety property, not an oversight: NaN is an upstream defect and this stage
makes it visible.

Scope: this is the standalone form. It reads the score matrix the indexer already
writes to memory. Fusing the selection onto the indexer's score loop, so the
score row never reaches memory, is a later phase and the reason the indexer keeps
its ``_emit_score`` seam.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Tuple

from rocke.core.ir import F32, I32, IRBuilder, KernelDef, PtrType
from rocke.helpers.spec import SignatureBuilder, kernel_name_join

from ._dsa_topk_body import (
    emit_compaction,
    emit_radix_select,
    emit_tail_fill,
)

# Fill value for ``topk_idx`` slots past ``topk_count``. Deliberately not a
# plausible token position: a gather that forgets to honour ``topk_count`` reads
# -1 and faults loudly, where an in-range-looking filler (0, or seqlen_k) would
# silently gather a real key and corrupt the attention output instead.
TOPK_SENTINEL = -1
# Declared coverage, exported so a dispatch candidate states what it serves by
# importing this rather than transcribing it. The score matrix the indexer emits
# is f32; the selection itself is dtype-neutral beyond reading those scores.
TOPK_SCORE_DTYPES: Tuple[str, ...] = ("f32",)
# Width of the key the radix passes consume. f32 maps to a 32-bit
# order-preserving unsigned key (see ``f32_to_sortable_u32`` in the host oracle).
TOPK_KEY_BITS = 32


@dataclass(frozen=True)
class TopkTileSpec:
    """Tiling knobs.

    ``block_size`` is threads per workgroup, and one workgroup owns one query row.

    ``bits_per_pass`` sets the radix digit width, so each pass histograms
    ``2 ** bits_per_pass`` bins and the selection takes
    ``TOPK_KEY_BITS / bits_per_pass`` passes. It trades passes over the score row
    against LDS and scan width: 8 bits is 256 bins in 4 passes, 16 bins in 8
    passes is cheaper on LDS and worse on traffic. The bin count may not exceed
    ``block_size``, because the block scan that walks the histogram is
    single-block (``rocke.helpers.scan.block_exclusive_scan_i32`` refuses a
    length greater than ``block_size``), and the digit width must divide
    ``TOPK_KEY_BITS`` so the passes cover the key exactly.
    """

    block_size: int = 256
    bits_per_pass: int = 8

    @property
    def num_bins(self) -> int:
        return 1 << self.bits_per_pass

    def name_parts(self) -> str:
        return f"b{self.block_size}r{self.bits_per_pass}"


@dataclass(frozen=True)
class TopkSpec:
    """One DSA top-k selection configuration.

    ``seqlen_q``, ``seqlen_k`` and ``k`` are runtime kernel arguments, not baked
    into the IR: the spec carries them to size the launch grid host-side and to
    describe the dispatch request. One compiled kernel per
    ``(block_size, bits_per_pass)`` therefore serves every sequence length and
    every k, so decode does not recompile as the cache grows and a model with a
    different k does not force a second binary. The radix pass count is fixed by
    ``bits_per_pass``, not by k, so nothing in the kernel structure depends on k
    being known at compile time.
    """

    seqlen_q: int
    seqlen_k: int
    k: int
    dtype: str = "f32"
    tile: TopkTileSpec = field(default_factory=TopkTileSpec)
    name: str = "rocke_dsa_topk"

    def kernel_name(self) -> str:
        # seqlen_q, seqlen_k and k are runtime kernel arguments, so they are NOT
        # in the name: one binary per (block_size, bits_per_pass) serves every
        # shape. The spec still carries them to size the grid host-side.
        return kernel_name_join(self.name, self.dtype, self.tile.name_parts())

    def lds_bytes(self) -> int:
        # Two i32 buffers: the radix histogram, which the bin scan also walks in
        # place, and the per-chunk scan buffer the compaction pass uses to turn
        # per-lane select predicates into output offsets. Both are i32 because
        # the histogram and scan helpers are i32-only.
        return 4 * (self.tile.num_bins + self.tile.block_size)


def is_valid_spec(spec: TopkSpec, arch: str = "gfx942") -> Tuple[bool, str]:
    """Return ``(ok, reason)`` for one top-k config on ``arch``.

    Supported on the CDNA wave64 targets gfx942 and gfx950. The kernel is
    arch-neutral: it uses no matrix cores and only the histogram, scan and
    atomic-add primitives both targets carry. Architecture facts (wave size, LDS
    capacity) come from :class:`rocke.core.arch.ArchTarget` so an unknown or
    unsupported arch (an RDNA wave32 part, say) is rejected with a structured
    reason instead of crashing comgr at lower time.
    """
    from rocke.core.arch import ArchTarget

    try:
        target = ArchTarget.from_gfx(arch)
    except KeyError as e:
        return False, str(e)
    if arch not in ("gfx942", "gfx950"):
        return False, f"dsa top-k supports gfx942/gfx950 (got {arch!r})"
    if spec.dtype not in TOPK_SCORE_DTYPES:
        return False, f"unsupported score dtype {spec.dtype!r} (only f32)"
    if spec.k <= 0:
        return False, f"k must be positive (got {spec.k})"
    if spec.seqlen_q <= 0 or spec.seqlen_k <= 0:
        return (
            False,
            f"seqlen_q/seqlen_k must be positive (got {spec.seqlen_q}, {spec.seqlen_k})",
        )
    # Sk <= k is the dense-fallback boundary, not a top-k shape: selecting the
    # top k of k or fewer candidates returns everything. Routing it here would
    # emit a kernel that is a slow identity and would let a benchmark or a test
    # silently measure the wrong path, so it is refused at the spec rather than
    # tolerated (DESIGN.md 4.1).
    if spec.seqlen_k <= spec.k:
        return (
            False,
            f"seqlen_k ({spec.seqlen_k}) <= k ({spec.k}) takes the dense fallback, "
            f"not top-k selection",
        )
    # Element offsets are i32. Reject shapes whose largest offset would overflow
    # 2**31 (a silent wrap into an OOB load/store): the score read index is
    # q*seqlen_k + s, and the output write index is q*k + slot.
    if spec.seqlen_q * spec.seqlen_k >= 2**31:
        return (
            False,
            f"seqlen_q*seqlen_k ({spec.seqlen_q * spec.seqlen_k}) overflows the i32 "
            f"score-matrix offset",
        )
    if spec.seqlen_q * spec.k >= 2**31:
        return False, "seqlen_q*k overflows the i32 topk_idx offset"
    bs = spec.tile.block_size
    wave = target.wave_size
    if bs <= 0 or bs > 1024:
        return False, f"block_size {bs} outside (0, 1024]"
    if bs % wave != 0:
        return False, f"block_size {bs} not a multiple of wave_size {wave} for {arch}"
    if spec.tile.bits_per_pass <= 0 or TOPK_KEY_BITS % spec.tile.bits_per_pass != 0:
        return (
            False,
            f"bits_per_pass {spec.tile.bits_per_pass} must divide {TOPK_KEY_BITS}",
        )
    # The bin scan is single-block: block_exclusive_scan_i32 refuses a length
    # greater than block_size, and no multi-pass scan exists to fall back on.
    if spec.tile.num_bins > bs:
        return (
            False,
            f"num_bins {spec.tile.num_bins} exceeds block_size {bs} (the bin scan "
            f"is single-block)",
        )
    if spec.lds_bytes() > target.lds_capacity_bytes:
        return (
            False,
            f"lds_bytes {spec.lds_bytes()} exceeds {target.lds_capacity_bytes} on {arch}",
        )
    return True, "ok"


def build_dsa_topk(spec: TopkSpec, arch: str = "gfx942") -> KernelDef:
    """Build the IR for one DSA top-k selection instance.

    Kernel signature::

        (scores:     ptr<f32, global>,   # [seqlen_q, seqlen_k] indexer scores
         topk_idx:   ptr<i32, global>,   # [seqlen_q, k] selected positions
         topk_count: ptr<i32, global>,   # [seqlen_q] valid entries per row
         q_pos_base: i32,                # causal base: pos(q) = q_pos_base + q
         seqlen_q:   i32,                # runtime query count (grid)
         seqlen_k:   i32,                # runtime key length (row stride)
         k:          i32)                # runtime selection size

    One workgroup owns one query row and runs three phases: a radix select to
    find the exact threshold, an ascending compaction to write the selected
    positions in order, and a tail fill for rows the causal bound leaves short.

    seqlen_q, seqlen_k and k are runtime arguments, so one binary per
    (block_size, bits_per_pass) serves every shape and every k.
    """
    ok, why = is_valid_spec(spec, arch=arch)
    if not ok:
        raise ValueError(f"invalid dsa_topk spec for {arch}: {why}")

    b = IRBuilder(spec.kernel_name())
    b.kernel.attrs["max_workgroup_size"] = spec.tile.block_size

    scores = b.param(
        "scores", PtrType(F32, "global"), noalias=True, readonly=True, align=16
    )
    topk_idx = b.param(
        "topk_idx", PtrType(I32, "global"), noalias=True, writeonly=True, align=16
    )
    topk_count = b.param(
        "topk_count", PtrType(I32, "global"), noalias=True, writeonly=True, align=16
    )
    q_pos_base = b.param("q_pos_base", I32)
    b.param("seqlen_q", I32)
    seqlen_k = b.param("seqlen_k", I32)
    k = b.param("k", I32)

    bs = spec.tile.block_size
    num_bins = spec.tile.num_bins
    c_zero = b.const_i32(0)
    c_one = b.const_i32(1)

    q = b.block_id_x()
    tid = b.thread_id_x()

    # Causal bound: row q sits at absolute position q_pos_base + q, so it may
    # select among the keys at or before it, capped by the row length. k_eff is
    # the count this row can actually fill -- a row early in the sequence has
    # fewer than k candidates and selects all of them.
    # The floor at zero is load-bearing, not defensive tidiness: q_pos_base is a
    # runtime argument that nothing in dispatch validates (it is a launch
    # offset, not a selection dimension), and a negative one would otherwise
    # make k_eff negative. topk_count is read downstream as a gather length, so
    # a negative value there is a memory-safety hazard rather than a wrong
    # answer. Clamped, the row selects nothing and reports a count of zero.
    n_valid = b.smax(c_zero, b.smin(seqlen_k, b.add(b.add(q_pos_base, q), c_one)))
    k_eff = b.smin(k, n_valid)

    row_base = b.mul(q, seqlen_k)
    out_base = b.mul(q, k)

    # The whole on-chip cost of the algorithm: one histogram, one scan buffer,
    # and a scalar broadcast slot. A streaming best-of-k set would hold k score
    # and index pairs here instead.
    lds_hist = b.smem_alloc(I32, [num_bins], "topk_hist")
    lds_scan = b.smem_alloc(I32, [bs], "topk_scan")
    lds_misc = b.smem_alloc(I32, [2], "topk_misc")

    threshold, tie_budget = emit_radix_select(
        b,
        scores=scores,
        row_base=row_base,
        n_valid=n_valid,
        k_eff=k_eff,
        tid=tid,
        lds_hist=lds_hist,
        lds_misc=lds_misc,
        block_size=bs,
        num_bins=num_bins,
        bits_per_pass=spec.tile.bits_per_pass,
        key_bits=TOPK_KEY_BITS,
    )
    emit_compaction(
        b,
        scores=scores,
        topk_idx=topk_idx,
        row_base=row_base,
        out_base=out_base,
        n_valid=n_valid,
        threshold=threshold,
        tie_budget=tie_budget,
        tid=tid,
        lds_scan=lds_scan,
        lds_misc=lds_misc,
        block_size=bs,
    )
    emit_tail_fill(
        b,
        topk_idx=topk_idx,
        out_base=out_base,
        k=k,
        k_eff=k_eff,
        tid=tid,
        block_size=bs,
        sentinel=TOPK_SENTINEL,
    )

    with b.scf_if(b.cmp_eq(tid, c_zero)):
        b.global_store(topk_count, q, k_eff)

    b.ret()
    return b.kernel


def dsa_topk_grid(spec: TopkSpec) -> Tuple[int, int, int]:
    """Launch grid: one workgroup per query row.

    Each row's selection is an independent global reduction over its own score
    row, so rows carry no shared state and the grid is flat in seqlen_q. In
    decode seqlen_q is the batch, which is small; in prefill it is the packed
    query count, which supplies the parallelism.
    """
    return (spec.seqlen_q, 1, 1)


def dsa_topk_signature(spec: TopkSpec):
    """Manifest-style signature for :class:`rocke.runtime.launcher.KernelLauncher`.

    ``q_pos_base`` carries the causal bound the same way the indexer does: the
    position of query row ``t`` is ``q_pos_base + t``, so the kernel derives which
    keys are selectable arithmetically. It deliberately does not infer validity
    from the indexer's masked-score sentinel, because the indexer's per-head
    weights are signed, so a real score can be negative, and a sentinel value is
    a fragile contract to share across two kernels.
    """
    return (
        SignatureBuilder()
        .ptr("scores", "f32")
        .ptr("topk_idx", "i32")
        .ptr("topk_count", "i32")
        .scalar("q_pos_base", "i32")
        .scalar("seqlen_q", "i32")
        .scalar("seqlen_k", "i32")
        .scalar("k", "i32")
        .build()
    )


__all__ = [
    "TOPK_KEY_BITS",
    "TOPK_SCORE_DTYPES",
    "TOPK_SENTINEL",
    "TopkSpec",
    "TopkTileSpec",
    "build_dsa_topk",
    "dsa_topk_grid",
    "dsa_topk_signature",
    "is_valid_spec",
]
