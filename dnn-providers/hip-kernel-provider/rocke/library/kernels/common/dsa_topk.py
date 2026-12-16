# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""DSA top-k selection (stage two of DeepSeek Sparse Attention) -- gfx942 / gfx950.

The lightning indexer scores every allowed key for each query. This stage turns
one score row into the list of key positions the subset attention reads::

    topk_idx[t, :]  = the k key positions with the highest I(t, s), ascending
    topk_count[t]   = how many of those entries are real

Selection is per query row and causal: row ``t`` chooses only among key positions
at or before its own position, so a row early in the sequence has fewer than k
candidates and reports a shorter count. ``seqlen_k <= k`` computes correctly here
(``k_eff = smin(k, n_valid)`` selects every candidate), so this validator admits
it. That such a request belongs on the dense path is a routing statement, and it
lives in dispatch as the candidate's ``DimRelation``. The manifest refuses it
separately, because timing the identity would measure the wrong path.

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
The contract is the caller's to keep. This stage detects only half of a breach
of it, and the half it misses is silent:

* A *positive* NaN has only its sign bit set by the key mapping, so it ranks
  above every real score, while the host oracle ranks any NaN last. The two
  disagree and the exact-match gate fails, which is the visible half.
* A *negative* NaN has every bit inverted instead, which ranks it below every
  real score. The oracle also ranks it last. The two now agree, the gate
  passes, and the row quietly drops a key it should have considered.

So a NaN is not reliably caught here, and nothing downstream of this kernel
should be written as though it were. Rejecting NaN would mean an ``fcmp uno``
per score in the innermost loop, which the f32 numerics doc says a kernel takes
only when it must keep or reject NaN by contract. This one does not.

Scope: this is the standalone form. It reads the score matrix the indexer already
writes to memory. Fusing the selection onto the indexer's score loop, so the
score row never reaches memory, is a later phase and the reason the indexer keeps
its ``_emit_score`` seam.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from numbers import Integral
from typing import Tuple

from rocke.core.ir import F32, I32, IRBuilder, KernelDef, PtrType
from rocke.helpers.spec import SignatureBuilder, kernel_name_join

from ._dsa_topk_body import (
    emit_compaction,
    emit_radix_select,
    emit_tail_fill,
)

# Fill value for ``topk_idx`` slots past ``topk_count``. Deliberately not a
# plausible token position, so a consumer that range-checks its indices has
# something to range-check against, where an in-range-looking filler (0, or
# seqlen_k) would be indistinguishable from a real selected key.
#
# It does NOT fault. On CDNA3 and CDNA4 a buffer gather at -1 is out of range
# and silently returns zero when the voffset is a plain ``index * stride``
# checked against ``NumRecords`` (ISA §9.1.5.1), and that stops holding once a
# per-head base is folded into the descriptor. A raw global gather at
# ``base - stride`` is unspecified rather than zero-filled: it reads whatever
# lives before the allocation, the previous head or batch, or another block of
# a pooled allocator, and an ``inbounds`` GEP makes a negative index poison
# before the hardware sees it at all.
# Both give a wrong answer with no signal.
#
# So the sentinel is a convention, not a guard, and the contract runs the other
# way: a consumer of ``topk_idx`` MUST bound its gather by ``topk_count``, or
# else mask on ``idx >= 0`` per element. This is the ABI contract for the
# v1-experimental selected-index layout, and it binds the gather that has yet
# to be written.
TOPK_SENTINEL = -1
# Declared coverage, exported so a dispatch candidate states what it serves by
# importing this rather than transcribing it. The score matrix the indexer emits
# is f32; the selection itself is dtype-neutral beyond reading those scores.
TOPK_SCORE_DTYPES: Tuple[str, ...] = ("f32",)
# Slots in the broadcast scratch buffer: the radix pass writes the settled
# prefix and the remaining tie budget there for every lane to read back.
# Named so lds_bytes() and the allocation cannot drift apart.
_LDS_MISC_SLOTS = 2
#: Alignment of the single ``addrspace(3)`` pool, imported rather than re-typed:
#: lds_bytes() must round to whatever the lowerer actually uses, and a local 16
#: would silently stop agreeing if that changed.
from rocke.core.lower_llvm import SMEM_POOL_ALIGN as _LDS_POOL_ALIGN

# Digit widths that are actually built, recorded in the golden and run on GPU.
# 32 % w == 0 admits 1, 2, 16 and 32 as well, and the kernel would lower them,
# but nothing compiles or runs those, so admitting them let dispatch hand back a
# tile no gate had ever seen. Exported so a candidate states this rather than
# transcribing it. Widen it by adding golden and numeric cases first.
TOPK_BITS_PER_PASS: Tuple[int, ...] = (4, 8)
# Block sizes that are actually built, recorded in the golden and run on GPU.
# "Multiple of wave_size and a power of two" admitted 128 and 512 as well, so
# dispatch could hand back (128, 4), (512, 4), (512, 8) or (1024, 4) with no
# golden and no numeric case behind them. The golden and numeric tile tables
# are derived from the cross product of this and TOPK_BITS_PER_PASS, so
# widening either here is what adds the coverage, not a separate edit.
TOPK_BLOCK_SIZES: Tuple[int, ...] = (64, 256, 1024)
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

    def identity(self) -> dict:
        """What actually distinguishes one compiled binary from another.

        ``seqlen_q``, ``seqlen_k`` and ``k`` are runtime kernel arguments, so
        they must stay out: without this method the dispatch layer hashes every
        dataclass field, which put the problem shape into ``compile_key``. That
        key is documented as problem-independent, and a decode step that grows
        the cache by one would have changed it every step, defeating the cache
        for the one workload the runtime-argument design exists to serve.
        """
        return {
            "name": self.name,
            "dtype": self.dtype,
            "block_size": self.tile.block_size,
            "bits_per_pass": self.tile.bits_per_pass,
        }

    def lds_bytes(self) -> int:
        """Bytes of LDS the launch actually reserves, pool padding included.

        Three i32 buffers: the radix histogram, which the bin scan also walks
        in place; the per-chunk scan buffer the compaction turns per-lane
        predicates into output offsets with; and the 2-slot broadcast scratch
        (``topk_misc``) carrying running totals between chunks. All i32,
        because the histogram and scan helpers are i32-only.

        The sum of the three is not what gets reserved. The lowerer emits one
        ``addrspace(3)`` pool aligned to :data:`_LDS_POOL_ALIGN`, so the real
        figure is that sum rounded up, 8 bytes more on every tile this instance
        admits (each sum lands at 8 mod 16). Charging only the buffers made
        every budget check optimistic by that much, and the test that was
        supposed to catch it re-derived this same expression instead of reading
        the emitted pool.
        """
        raw = 4 * (self.tile.num_bins + self.tile.block_size + _LDS_MISC_SLOTS)
        align = _LDS_POOL_ALIGN
        return -(-raw // align) * align


def validate_causal_base(
    q_pos_base: int, seqlen_q: int, *, allow_negative: bool = False
) -> Tuple[bool, str]:
    """Check the causal base a launch passes in, the one gate dispatch cannot.

    ``q_pos_base`` is a launch offset, not a selection dimension, so it is
    deliberately absent from ``TopkRequest`` and no candidate gate can reject
    it. That left it with no validated home at all: the manifest checked it and
    a production caller going through the dispatcher checked nothing. It lives
    here, beside the kernel whose arithmetic it bounds, so any launch path can
    call it.

    The bound is on ``q_pos_base + q + 1``, not on ``q_pos_base + q``. The
    candidate count is the position *plus one*, so the last row needs
    ``q_pos_base + seqlen_q`` to fit i32, one tighter than the position alone.

    The indexer's bound is not shared, and not because it is one looser, which
    is what this said before and is wrong. Its MFMA body forms
    ``q_pos_base + q_tile_base + 15`` on a ceiling grid, so it reaches
    ``round_up(seqlen_q, 16) - 1`` past the base, which for an unaligned
    seqlen_q is *tighter* than this one. Two kernels, two largest positions,
    two bounds.

    The device clamps its base before the add and so no longer *depends* on
    this check. It is still worth running: a clamped launch silently computes
    something other than what the caller asked for, and a caller would rather
    hear about it than read a plausible wrong answer.

    ``allow_negative`` drops the lower bound only, so a test can launch the
    device clamp it is asserting. The upper bound still applies either way: no
    clamp recovers a base that wrapped before the kernel saw it.
    """
    # Same gate as validate_runtime_dims. Without it "5", 1.9 and True all
    # passed as bases, and a seqlen_q of 8.9 or "8" survived max(int(...), 1).
    bad = int_field_errors(q_pos_base=q_pos_base, seqlen_q=seqlen_q)
    if bad:
        return False, bad
    lo = -(2**31) if allow_negative else 0
    hi = (2**31 - 1) - max(int(seqlen_q), 1)
    if not lo <= int(q_pos_base) <= hi:
        return False, (
            f"q_pos_base {q_pos_base} out of range [{lo}, {hi}] for seqlen_q "
            f"{seqlen_q}: the causal count q_pos_base + q + 1 must fit i32"
        )
    return True, ""


def int_field_errors(**fields) -> str:
    """Name the first field that is not a plain integer, or "" if all are.

    Integral rather than int so a numpy integer passes, and bool excluded
    because it is an Integral subclass but a flag, never a count or a
    dimension.

    Public, and the single home for this rule. Every validator here, the
    dispatch request check and both DSA manifests call it. It was held one
    place at a time, then copied into a "local twin" in ``launch_common`` on
    the stated grounds that importing across the layer boundary would be
    worse. That was simply wrong: ``builders`` imports ``kernels`` already,
    and ``topk_manifest`` imports this very module.
    """
    for name, value in fields.items():
        if isinstance(value, bool) or not isinstance(value, Integral):
            return f"{name} must be an int, got {value!r}"
    return ""


def validate_runtime_dims(seqlen_q: int, seqlen_k: int, k: int) -> Tuple[bool, str]:
    """Check the three dimensions that ride in as runtime kernel arguments.

    Separate from :func:`is_valid_spec` because these three are the only gates a
    *launch* can breach after the binary exists. One compiled kernel per
    ``(block_size, bits_per_pass)`` serves every shape, so the tile gates are
    settled at build time while these are not: a manifest with a ``--shape``,
    or any caller that reuses a binary at a new sequence length, can hand the
    device dimensions the spec never saw.

    ``is_valid_spec`` calls this, and so does the manifest's launch path, which
    is the point. Both used to carry their own transcription of the arithmetic,
    and a fix to one would have missed the other.
    """
    # Reject, never coerce. int() used to run here, so a spec built directly
    # (not through dispatch, which does check) with seqlen_k=1024.9 or k=True
    # passed every gate: the validator saw the truncated value while
    # dsa_topk_grid and the kernarg packer saw the raw one. Integral rather
    # than int so a numpy integer still passes, and bool excluded because it is
    # an Integral subclass but a flag, never a count. Same rule as
    # dispatch/dsa/topk.py, which can no longer be the only place that holds
    # it.
    bad = int_field_errors(seqlen_q=seqlen_q, seqlen_k=seqlen_k, k=k)
    if bad:
        return False, bad
    seqlen_q, seqlen_k, k = int(seqlen_q), int(seqlen_k), int(k)
    if k <= 0:
        return False, f"k must be positive (got {k})"
    if seqlen_q <= 0 or seqlen_k <= 0:
        return (
            False,
            f"seqlen_q/seqlen_k must be positive (got {seqlen_q}, {seqlen_k})",
        )
    # seqlen_k <= k is NOT refused here. The kernel computes it correctly via
    # k_eff = smin(k, n_valid), so it is a valid shape, and "this request
    # should have gone to the dense path" is a routing opinion rather than a
    # statement about whether the kernel works. It lives where routing lives,
    # as the DimRelation on the dispatch candidate, plus a manifest-level
    # guard so a benchmark cannot silently time the identity case. This
    # validator answers only "will the kernel run this correctly".
    # Element offsets are i32. Reject shapes whose largest offset would overflow
    # 2**31 (a silent wrap into an OOB load/store): the score read index is
    # q*seqlen_k + s, and the output write index is q*k + slot.
    if seqlen_q * seqlen_k >= 2**31:
        return (
            False,
            f"NOT_YET_IMPLEMENTED: seqlen_q*seqlen_k ({seqlen_q * seqlen_k}) "
            f"overflows the i32 score-matrix offset; 64-bit offsets are a later "
            f"change, not a hardware limit",
        )
    # Reachable, and only since the dense-fallback refusal moved out: while
    # seqlen_k > k was assumed here, seqlen_q*k was always below
    # seqlen_q*seqlen_k and the gate above fired first.
    if seqlen_q * k >= 2**31:
        return False, (
            "NOT_YET_IMPLEMENTED: seqlen_q*k overflows the i32 topk_idx offset; "
            "64-bit offsets are a later change, not a hardware limit"
        )
    return True, ""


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
    # The tile fields were never type-checked here, so block_size=256.0
    # returned (True, "ok") and build_dsa_topk then raised TypeError, and
    # bits_per_pass=8.0 died inside `1 << 8.0`. Dispatch refuses both, but a
    # caller that builds a spec directly bypasses dispatch entirely.
    bad = int_field_errors(
        block_size=spec.tile.block_size, bits_per_pass=spec.tile.bits_per_pass
    )
    if bad:
        return False, bad
    if spec.dtype not in TOPK_SCORE_DTYPES:
        return False, (
            f"NOT_YET_IMPLEMENTED: unsupported score dtype {spec.dtype!r}; only "
            f"f32 has a key mapping, and the order-preserving trick is "
            f"format-specific"
        )
    ok, why = validate_runtime_dims(spec.seqlen_q, spec.seqlen_k, spec.k)
    if not ok:
        return False, why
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
    if spec.tile.bits_per_pass not in TOPK_BITS_PER_PASS:
        return (
            False,
            f"NOT_YET_IMPLEMENTED: bits_per_pass {spec.tile.bits_per_pass} divides "
            f"{TOPK_KEY_BITS} but is not built or tested; supported widths are "
            f"{TOPK_BITS_PER_PASS}",
        )
    if bs not in TOPK_BLOCK_SIZES:
        return (
            False,
            f"NOT_YET_IMPLEMENTED: block_size {bs} clears the wave-multiple "
            f"check but is not built or tested; supported widths are "
            f"{TOPK_BLOCK_SIZES}",
        )
    # The bin scan is single-block: block_exclusive_scan_i32 refuses a length
    # greater than block_size, and no multi-pass scan exists to fall back on.
    # The chunk loops step by block_size with `add nsw i32`, so the induction
    # variable can overshoot past seqlen_k by up to one block even when both
    # offset products fit. Recording this in known_gaps left an admitted shape
    # with undefined behaviour, which is worse than a refusal.
    if spec.seqlen_k > (2**31 - 1) - bs:
        return (
            False,
            f"NOT_YET_IMPLEMENTED: seqlen_k {spec.seqlen_k} leaves less than "
            f"block_size {bs} of headroom below i32; the chunk loop's final "
            f"add nsw would overshoot. i64 loop counters would lift this",
        )
    if spec.tile.num_bins > bs:
        return (
            False,
            f"NOT_YET_IMPLEMENTED: num_bins {spec.tile.num_bins} exceeds "
            f"block_size {bs}; the bin scan is single-block "
            f"(block_exclusive_scan_i32 refuses a longer length) and no "
            f"multi-pass scan exists to fall back on yet",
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
    seqlen_q = b.param("seqlen_q", I32)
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
    # The clamp is load-bearing, not defensive tidiness: q_pos_base is a runtime
    # argument that nothing in dispatch validates (it is a launch offset, not a
    # selection dimension), and an out-of-range one would otherwise make k_eff
    # negative. topk_count is read downstream as a gather length, so a negative
    # value there is a memory-safety hazard rather than a wrong answer.
    #
    # The cap goes on q_pos_base BEFORE the add, not on the sum after it.
    # ``b.add`` emits ``add nsw``, so ``q_pos_base + q + 1`` is poison the
    # moment it overflows, and a floor applied to poison guarantees nothing.
    # Capping the base at ``seqlen_k - 1 - q`` makes the sum at most seqlen_k,
    # which is a valid i32 by construction, so the high side cannot overflow.
    # The low side cannot either: adding a non-negative q and 1 to a negative
    # base only moves it toward zero, where the floor catches it. That also
    # makes the old outer ``smin(seqlen_k, ...)`` redundant, so it is gone.
    base_capped = b.smin(q_pos_base, b.sub(b.sub(seqlen_k, c_one), q))
    n_valid = b.smax(c_zero, b.add(b.add(base_capped, q), c_one))

    # seqlen_q rides in the ABI and used to be declared and then discarded, so
    # a grid launched wider than the extent (a padded or fused launch) had every
    # surplus workgroup write a full row of topk_idx and a topk_count past the
    # end of both tensors. dsa_topk_grid returns exactly seqlen_q workgroups, so
    # no caller in tree can do that today, but the ABI does not say so and the
    # next caller is the one that pads.
    #
    # Zeroing the two loop bounds is what disarms the row, not a branch around
    # the body: the compaction walks to n_valid and the tail fill walks to k, so
    # both run zero iterations and neither store is reached. The barriers stay
    # on the all-lanes path, which a wrapped body would not have guaranteed. The
    # predicate is workgroup-uniform, so there is no divergence either way.
    in_grid = b.cmp_lt(q, seqlen_q)
    n_valid = b.select(in_grid, n_valid, c_zero)
    k = b.select(in_grid, k, c_zero)
    k_eff = b.smin(k, n_valid)

    row_base = b.mul(q, seqlen_k)
    out_base = b.mul(q, k)

    # The whole on-chip cost of the algorithm: one histogram, one scan buffer,
    # and a scalar broadcast slot. A streaming best-of-k set would hold k score
    # and index pairs here instead.
    lds_hist = b.smem_alloc(I32, [num_bins], "topk_hist")
    lds_scan = b.smem_alloc(I32, [bs], "topk_scan")
    lds_misc = b.smem_alloc(I32, [_LDS_MISC_SLOTS], "topk_misc")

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

    # The one store the zeroed bounds above do not cover: it is not inside a
    # bounded loop, so a surplus workgroup would still write topk_count[q].
    with b.scf_if(b.land(b.cmp_eq(tid, c_zero), in_grid)):
        b.global_store(topk_count, q, k_eff)

    b.ret()
    return b.kernel


def topk_tile_space() -> Tuple[Tuple[int, int], ...]:
    """Every ``(block_size, bits_per_pass)`` the validator admits, in order.

    The golden and the GPU numeric tables are built from this rather than
    hand-curated beside it. They used to be curated, and covered 4 of the 8
    tiles admission allowed, so a tile could become dispatchable without
    gaining a recorded lowering or a single run. Deriving them means widening
    ``TOPK_BLOCK_SIZES`` or ``TOPK_BITS_PER_PASS`` is what adds the coverage.

    Combinations the validator refuses for a structural reason are filtered
    out, not listed: (64, 8) needs 256 bins through a 64-wide single-block
    scan, which has no primitive.
    """
    out = []
    for block in TOPK_BLOCK_SIZES:
        for bits in TOPK_BITS_PER_PASS:
            spec = TopkSpec(
                seqlen_q=8,
                seqlen_k=1024,
                k=64,
                tile=TopkTileSpec(block_size=block, bits_per_pass=bits),
            )
            if is_valid_spec(spec, arch="gfx942")[0]:
                out.append((block, bits))
    return tuple(out)


def dsa_topk_grid(spec: TopkSpec) -> Tuple[int, int, int]:
    """Launch grid: one workgroup per query row.

    Each row's selection is an independent global reduction over its own score
    row, so rows carry no shared state and the grid is flat in seqlen_q.

    ``seqlen_q`` is the query rows of **one** sequence, not a batch and not a
    packed query count. The whole kernel reads a single score matrix against a
    single scalar ``q_pos_base``, with ``pos(q) = q_pos_base + q``, so packing
    several sequences into ``seqlen_q`` under one base would give every row
    after the first sequence the wrong causal bound and silently select the
    wrong keys. Batched decode is one launch per sequence with ``seqlen_q = 1``
    and ``q_pos_base = seqlen_k - 1``. Packed varlen prefill has no form here
    yet, which is a dispatch and ABI change rather than a kernel one. See the
    Delta table in ``dsl_docs/instances/dsa_topk.md``.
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
