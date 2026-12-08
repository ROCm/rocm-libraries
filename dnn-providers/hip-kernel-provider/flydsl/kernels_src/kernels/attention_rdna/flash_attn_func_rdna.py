# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 FlyDSL Project Contributors
#
# Vendored from: https://github.com/ROCm/aiter
#   commit:   8253efc4059516f492df597b80ce5311e9fda8bd
#   path:     aiter/ops/flydsl/kernels/flash_attn_func_gfx1201.py
#   compiler: flydsl 0.3.4 (pip wheel)   toolchain: ROCm 7.13.0
#
# Upstream is the RDNA4 (gfx1201) forward kernel. This copy targets RDNA3.5
# (gfx1151) and widens what one compiled object serves.
#
# Modifications:
#   1. Ported to the gfx11 WMMA ABI. RDNA4 passes 8 K-values per lane for A
#      and B (lanes 16-31 carry the upper K half) and lays accumulator element
#      r of lane l at row r + 8*(l/16). gfx11 passes all 16 K-values per lane
#      (lanes 16-31 duplicate lanes 0-15) and lays element r at row
#      2r + (l/16). So:
#        - Q, K and V^T operands are loaded 16 wide, at the K-step origin.
#        - P^T can no longer be fed straight from the S accumulator: a lane
#          holds only the even or only the odd kv rows of its tile, and its
#          xor-16 peer holds the rest. Each lane trades its 8 values with that
#          peer and interleaves them into the v16 operand.
#        - The causal mask indexes kv as 2r + (l/16).
#        - The O store trades with the peer once at the end so each lane
#          still writes 8 contiguous head-dim elements.
#      The online softmax is unchanged: each lane still owns one query row,
#      and its row reduction is still its own 8 values plus its xor-16 peer.
#   2. num_heads is a runtime kernel argument rather than a baked one. It was
#      used only for the token stride and the grid decomposition, and baking it
#      meant one object per model head count.
#   3. GQA/MQA: a runtime kv_group (query heads per kv head) maps a query head
#      to its K head, and a runtime v_group (appended last) to its V head, so K
#      and V may have different head counts. Upstream is MHA only.
#   4. Q, K, V and O each take runtime batch / sequence / head strides, in
#      elements. Upstream assumed packed BSHD. Only the head-dim stride must be
#      1, so BSHD, BHSD and packed-QKV views all run on one object.
#   5. Separate seq_len_q and seq_len_kv, and the reference's two-sided mask
#      as runtime arguments (CpuFpReferenceSdpa isMasked): kv is masked when
#      kv > q + align + right_bound (the causal variant) or
#      kv < q + align - left_bound (left_bound >= 0), where align is 0
#      top-left and seq_len_kv - seq_len_q bottom-right (align_br). So one
#      causal object serves both corners and any band to the right of the
#      diagonal, and both objects serve sliding windows; a window also lifts
#      the KV loop's start. align is computed in the kernel from the lengths,
#      so per-batch lengths can later move it without an argument-list change.
#      Each score is masked by one unsigned range compare. Upstream was
#      self-attention only (seq_len_q == seq_len_kv), causal top-left.
#   6. Any seq_len_kv is correct. K is now read through a bounds-checked
#      buffer descriptor like V, scoped to one (batch, kv head) slice, and
#      every score with kv >= seq_len_kv is masked. Upstream read K unguarded
#      and required callers to pad the sequence to the tile, which
#      mis-normalises a non-causal softmax (padded keys contribute exp(0) to
#      its denominator).
#   7. attn_scale is a runtime float rather than a baked 1/sqrt(head_dim).
#   8. Dropped the no-nans / unsafe-fp-math function attributes and the
#      fast/unsafe compile hints. Masking now produces -inf scores on every
#      tail tile, and a fully masked row is guarded against -inf - -inf; both
#      are the inputs those flags license the compiler to assume away. DAZ
#      (denormal-fp-math-f32) is kept.
#   9. Removed the torch launch wrapper (_launch / _compile / _wrap_qkvo) and
#      its tensor_shim import. This copy is imported by an AOT generator and a
#      validation script, which drive the jit launcher directly.
#  10. Softmax statistics: an optional LSE output (natural log of the scaled
#      scores, f32, [B, H, Sq, 1] with runtime strides), written when lse_on
#      (bit 0 of the flags argument, modification 26).
#      A row no key reaches gets O = 0 and LSE = -inf, as the reference
#      defines it, rather than 0 * inf.
#  11. Waves whose 16 query rows all lie past seq_len_q -- 7 of 8 in a decode
#      step -- skip the matrix work (they still join the cooperative loads and
#      barriers).
#  12. P is narrowed to bf16 by round-to-nearest rather than truncation
#      (truncate_p=False by default), which halves the bf16 output error.
#  13. head_dim above 128 (256): Q is re-read per K-step, one step ahead and
#      fenced by a scheduling barrier, instead of held for the whole KV loop
#      (q_resident), and the output columns are split across DV_SPLIT
#      workgroups that each recompute QK^T (dv_split). Together they bring the
#      register demand under 256 VGPRs; 128 and below are built as before.
#  14. Additive bias (has_bias): an f32 tensor (or see 19), broadcast through its (batch,
#      head, query, key) element strides -- 0 on a broadcast axis -- added to
#      the scaled scores before the mask, as the reference does. Its pointer
#      and strides are appended after the LSE strides, so the arguments before
#      them keep their offsets; objects without bias ignore them and compile to
#      the same code. At head_dim 128 a bias object re-reads Q per K-step.
#  15. A runtime head_dim (generic_head_dim): head_dim is then the largest
#      served, and the actual one -- any multiple of 8 up to it -- is a last,
#      appended argument. Q and K columns at or past it are zeroed as they are
#      loaded (both: 0 * NaN read from a neighbouring row is still NaN), the
#      K/V slice and every Q read stop at it, and O columns past it are not
#      stored. Objects built without it ignore the argument.
#  16. K/V tiles of any width: the cooperative load covers a tile in as many
#      passes of the block's threads as it takes, rounding up, and the last
#      pass stores only the rows inside the tile. Upstream rounds down, which
#      leaves rows unloaded when head_dim / 16 does not divide the block's
#      threads into whole rows (160, 192, 224); every width it does divide
#      builds as before.
#  17. Both WMMA ABIs, chosen by the arch FlyDSL compiles for: gfx11 as in
#      modification 1, and gfx12 (RDNA4) as upstream has it -- Q, K and V^T
#      loaded 8 wide at K offset 8*(l/16), P^T fed straight from the S
#      accumulator, kv indexed as r + 8*(l/16) in the mask and the bias, and O
#      stored with no trade. Every other modification applies to both.
#  18. Head-dim pairs (hd_pair): two adjacent waves share each 16 query rows.
#      Each computes QK^T over its half of head_dim, publishes its partial
#      scores to LDS behind the barrier that already publishes V (which moves
#      ahead of the softmax), adds its partner's, runs the same softmax, and
#      accumulates half of O's columns. QK^T is then computed once per row
#      rather than once per output-column workgroup (dv_split), at the same
#      thread count when block_m halves. The pair index is read from the first
#      lane so the column offsets it feeds stay scalar. Above 128 this replaces
#      most of dv_split's recomputation; objects without it build as before.
#  19. A bias in the query's dtype (bias_query_dtype): the bias pointer is
#      read as bf16/f16 rather than f32, its slice offsets halve, and each
#      value is widened to f32 before it is added, so the scores see the same
#      arithmetic as an f32 bias. Objects without it build as before.
#  20. A V head_dim of its own (head_dim_v, MLA): Q and K keep head_dim, while
#      V, O and the PV product are head_dim_v wide (at most head_dim). V tiles
#      are staged with K's load mapping; the PV product, the output-column
#      split and the O store cover only head_dim_v columns, and the V slice
#      ends at them, so columns past it are never consumed. Objects without
#      it build as before.
#  21. Attention sinks (has_sink): one logit per query head, in the query's
#      dtype, read through its head stride. It joins each row's softmax as an
#      extra key with no value: the row's sum gains exp(sink - max) and its
#      LSE the same term, and a row no key reaches gets O = 0 and LSE = sink.
#      The pointer and stride are appended last; objects without it ignore
#      them and build as before.
#  22. Rows with no reachable key under extreme masks: a row whose window starts
#      past its end (top-left, seq_len_q > seq_len_kv + left_bound) gets an
#      empty span rather than a wrapped one that kept every key, and a bias
#      object exponentiates (s - m) * log2(e), which stays finite when a bias
#      near -FLT_MAX masks the whole row (s * log2(e) - m * log2(e) overflowed
#      to inf - inf).
#  23. A sink of -inf on a row no key reaches: its max is floored at -FLT_MAX and
#      1/l at 0 when l is 0, so O = 0 and LSE = -inf rather than NaN (sink objects
#      only).
#  24. A row whose softmax sum is NaN (NaN in Q, or NaN/inf in a key it sees) gets
#      O = NaN and LSE = NaN, as PyTorch's logsumexp gives: the keyless test is
#      l != 0 (unordered, true for NaN) rather than l > 0, which sent NaN rows to
#      the keyless LSE of -inf. A row no key reaches still has l = 0 exactly. The
#      decode kernel beside this one (flash_attn_decode_rdna.py) does the same,
#      in its main kernel and in its split merge.
#  25. Decode kernel only (flash_attn_decode_rdna.py, not this file's code): its
#      bias objects issue the tile's bias loads before the QK product rather than
#      after it, where the scores waited on them with nothing left to overlap.
#      This was already so at head_dim 128 and up; it now holds at 64 and on the
#      generic tiers too (up to 20% faster with a bias on long caches), and only
#      the specialized head_dim 96 objects keep the late loads, which measured a
#      fraction of a percent faster there on short caches. Objects without a
#      bias, and every bias object that already loaded early, build as before.
#  26. Per-batch sequence lengths (padding), in this kernel and the decode kernel
#      (with its split merge). Two appended pointers, SEQLEN_Q and SEQLEN_KV, each
#      an int32 per batch; read once per workgroup after the batch index under a
#      uniform branch on bit 1 of the flags argument (formerly lse_on, still its
#      bit 0), so a dense launch loads nothing, they replace seq_len_q /
#      seq_len_kv for everything past the
#      grid: the K/V slice extent (so no neighbouring batch is read), the
#      diagonal's offset (bottom-right per batch, as modification 5 foresaw), the
#      key span and the KV loop's end, the query bounds and the stores. A query
#      tile wholly past its batch's length runs no KV iteration and writes
#      nothing; rows past it are not written. Also appended, for later changes so
#      the argument list moves once: ROW_OFF_Q / ROW_OFF_KV (packed sequences),
#      and the prefill kernel's dropout arguments (SEED, OFFSET1 pointers, offset2
#      i64, idropout_p i32, dropout_scale f32) -- read by no object yet.
#  27. Dropout (has_dropout), AOTriton's scheme bit for bit (philox.py, imported
#      from the aiw kernel's directory): each score of row i, key j of a (batch,
#      query head) plane keeps or drops on word j % 4 of the Philox4x32-10 draw at
#      counter offset1 + offset2 + ((b * Hq + h) * Sq + i) * cdiv(Skv, 4) + j / 4,
#      with Sq and Skv the launch's lengths, against the f32 threshold the host
#      passes (idropout_p). Applied to P after the row sum is formed, so l and the
#      LSE stay undropped; 1 / (1 - p) folds into 1 / l. On gfx11 a lane holds the
#      even or the odd keys of 16, so each lane draws the 8 consecutive keys of its
#      half (two calls) and trades the packed keep bits with its xor-16 peer: one
#      shuffle per 16 keys rather than four calls per lane. Objects without it
#      build as before.
#  28. Padded rows filled, and lengths clamped, in this kernel and the decode kernel
#      (with its split merge). With bit 2 of the flags argument, a row past its
#      batch's query length but inside the launch's is written as O = 0 and LSE =
#      -inf, hipDNN's reference contract (cuDNN >= 9.14), on sink objects too (a
#      padded row is not a keyless row): a store of constants beside the live rows'
#      store, so the live path is unchanged. Without the bit such rows keep what the
#      buffer held (AOTriton's behaviour). The per-batch lengths are clamped to
#      [0, the launch's length] where they are read, as hipDNN's GPU reference clamps
#      them, so a dense launch pays neither.
#  29. Packed (THD) sequences, in this kernel only (the decode kernel and its merge
#      decline them). With bit 3 of the flags argument, batch b's tokens are rows
#      ROW_OFF_Q[b] .. ROW_OFF_Q[b + 1] (and ROW_OFF_KV for K and V) of tensors
#      whose batch stride the native passes as their sequence stride: the operands'
#      batch bases, and the LSE's, are the first token's row times that stride. The
#      batch's query and key counts are the tables' differences, clamped to [0, the
#      launch's lengths]; with bit 1 as well, each sequence is its per-batch length's
#      tokens from its table entry (modification 37). Q's loads are bounded by the rows the batch
#      owns (its slot packed, the launch's length otherwise), so no load reaches the
#      next sequence or past the last; the K/V slices already stop at the batch's key
#      count. The lengths read moves into one branch on the flags word (load_sequence;
#      load_lengths stays the decode kernel's), which yields the batch index as the row
#      for a dense launch, so a dense launch still loads nothing.
#  30. (The decode kernel's generic tier up to 512: flash_attn_decode_rdna.py.)
#  31. An f32 sink, in this kernel and the decode kernel and its merge: cuDNN and
#      hipDNN's reference take the sink as FLOAT. Bit 32 of sink_stride (SINK_F32_BIT)
#      says the sink is f32, clear it is in the query's dtype as before; the low 32
#      bits stay the head stride in elements. load_sink_logit reads either without a
#      branch, as two 16-bit loads at the element (the same one twice for a 16-bit
#      sink), and widens it exactly, so a query-dtype sink gives the same logit as
#      before and an f32 one its full value. Sink objects only: the argument list is
#      unchanged, and objects without a sink build as before.
#  32. A V head_dim of its own at runtime (v_mask, on a generic_head_dim build): any
#      Q/K head dim and any V head dim, each a multiple of 8 up to head_dim, as
#      PyTorch's memory-efficient SDPA admits and AOTriton serves on one padded rung.
#      The runtime head_dim argument carries Q/K's width in its low 16 bits and V's in
#      its high 16. Q and K are zeroed and their slice bounded at Q/K's width, as in
#      modification 15; V's cooperative load zeroes, and its slice ends, at V's; O
#      stores stop at V's. The QK^T and PV products run at head_dim, the output-column
#      split and head-dim pairs as before (their column bases are absolute). The
#      argument list is unchanged, and objects without it build as before.
#  33. A 16-bit sink in the other 16-bit dtype than the query's, in this kernel and the
#      decode kernel and its merge: hipDNN takes a FLOAT, BFLOAT16 or HALF sink for any
#      query dtype (models keep it in the model dtype; FlashAttention 4 takes a bf16
#      sink with an fp16 query). Bit 33 of sink_stride (SINK_OTHER_16BIT_BIT) says the
#      16-bit sink is the dtype the query is not; load_sink_logit reinterprets the one
#      16-bit element it already loads as that dtype and widens it exactly, picked with
#      a select (no branch, no new load). Sink objects only: the argument list is
#      unchanged, and objects without a sink build as before.
#  34. Exact f32 (dtype "f32"): Q, K, V and O in f32, and both products as IEEE f32 FMAs on
#      the VALU rather than WMMA (RDNA has no f32 WMMA), as AOTriton computes f32 on gfx11
#      and gfx12 (Triton's ieee dot). Each lane computes the scores the WMMA accumulator
#      would hold for it -- its query row; kv 16a + 2r + l/16 on gfx11, 16a + r + 8*(l/16)
#      on gfx12 -- as head_dim-long FMA chains over its Q row (read from global memory 16
#      columns at a time, one group ahead, in a loop over the groups) and the K rows in
#      LDS, so the mask, the bias, the softmax and the dropout draws run unchanged. P stays
#      f32: for the second product each lane takes its xor-16 peer's half of the row's
#      probabilities by shuffle and accumulates O columns 8*(l/16) .. 8*(l/16) + 7 of each
#      16 from the V rows in LDS -- gfx12's accumulator layout on both ABIs, so the O store
#      trades nothing. K and V are staged in LDS as f32 in 16-byte (4-element) pieces;
#      where padded rows would pass 64 KiB (head_dim 256) the rows are unpadded. Not with
#      hd_pair, a V head_dim of its own, a sink, or a bias in the query's dtype (an f32
#      bias is that). Objects in 16 bits build as before.
#  35. Every object exponentiates (s - m) * scale * log2(e), the difference first, as the
#      bias objects already did (modification 22), in this kernel and the decode kernel.
#      The plain objects took fma(s, c, -fl(c * m)) with c = scale * log2(e), which keeps
#      the rounding error of c * m in every exponent, so the max key's is not 0. At raw
#      scores near 3e11 (AOTriton's test_large_bf16_nan_values: Q = K = V = 133,120 in
#      bf16, scale 0.125) that error is about 2,000: exp2 overflowed and O came out
#      inf * 0 = NaN. s - m is exactly 0 at the max. One more VALU instruction per score
#      (a subtract and a multiply for the fma); the bias objects are byte-identical.
#  36. V is read only at the keys some live row of the workgroup sees, in this kernel and
#      the decode kernel: a key the window or the causal side removes for every row of the
#      block (vLLM's nulled cache blocks) once reached O as P = 0 times V, which is NaN
#      when V holds NaN or infinity there, though hipDNN's references never read such a
#      key (SEM-027). Every row's keys are one interval sliding with the row, so the
#      block's union is [first row's window edge, last live row's diagonal), clipped to the
#      keys (the key tail without the causal variant; the decode kernel's lo and hi). V's
#      buffer descriptor now starts at the union's first key and spans only it, so a key
#      outside it reads zero; V's index subtracts that first key. Scalar work in the
#      prologue only, no new VALU in the KV loop. A key some row of the block sees still
#      meets every row of its tile in the product, so a non-finite V there reaches the
#      tile's other rows too (the MMA has no per-element select).
#  37. Packed sequences with per-batch lengths are cuDNN's per-batch origins and lengths
#      (hipDNN's ragged tensors, RFC 0014): with bits 1 and 3, batch b is seq_len[b] tokens
#      from ROW_OFF[b], whatever ROW_OFF[b + 1] holds -- the tables may run in any order,
#      leave gaps, and their last entry need not bound the last sequence. The lengths are
#      clamped to the launch's, no longer to the table's differences (modification 29's
#      slot), and the batch owns only its length's rows, so no padded-row fill or store
#      reaches a token outside its sequence. Bit 4 keeps the query side's count from its
#      table (PyTorch's seqused_k, which gives key lengths alone). A few scalar selects in
#      the prologue; the KV loop is unchanged.
#  38. An empty packed sequence reads its operands at token 0, as AOTriton's gfx1201
#      kernel does (decode_addressing): the 16-bit Q-resident prologue loads row 0 of
#      the sequence unguarded, and K's and V's buffer descriptors span one row from
#      the sequence's first token, so a trailing empty sequence (cu_seqlens
#      [0, 5, 9, 9], vLLM's padded batch) read one row past an exact-size tensor. With
#      bit 3, a sequence that owns no query row has its Q/O/LSE row moved to 0, and
#      one with no key its K/V row; the values read there are discarded as before.
#      Two scalar selects in the prologue; the KV loop is unchanged.
#
# Upstream-first: prefer landing these changes in AITER/FlyDSL; this copy exists
# so the provider is not blocked on that.

"""Flash Attention forward kernel for gfx11 (RDNA3 / RDNA3.5), wave32 WMMA.

Uses 16x16x16 WMMA (f32 FMAs on the VALU for an f32 build), online softmax and
pipelined V loads. Requires a baked
``head_dim >= 64`` with ``head_dim % 32 == 0`` (a generic object serves any multiple
of 8 up to it), and a ``head_dim_v`` (V and O, default ``head_dim``) at most
``head_dim``, a multiple of 16.

Baked per object: ``head_dim``, ``head_dim_v``, ``causal`` (whether a right bound is applied),
``dtype``, tile sizes, whether an additive bias or an attention sink is applied, the
output-column split (the grid is
``batch * ceil(seq_len_q / block_m) * num_heads * dv_split``), and whether
waves work in head-dim pairs (``block_m / 16 * (2 if hd_pair else 1)`` waves
of 32). Runtime: batch, both sequence lengths, head counts,
strides, scale, mask bounds and alignment, and the optional LSE output.
"""

import math as host_math

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl.compiler.kernel_function import CompilationContext
from flydsl.expr import const_expr, gpu, range_constexpr
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from flydsl.runtime.device import get_rocm_arch
from kernels.attention_rdna4.philox import Philox
from kernels.common.kernels_common import LOG2E as _LOG2E

KERNEL_NAME = "flash_attn_func_rdna_kernel"

# Stands for "no lower edge": a window start far enough below any row that
# q + _NO_WINDOW never reaches a real kv column, yet small enough that
# kv - (q + _NO_WINDOW) cannot overflow int32.
_NO_WINDOW = -(1 << 30)


def load_lengths(flags, pointers, index, defaults):
    """``ptr[index]`` as an i32 for each of ``pointers`` when bit 1 of ``flags`` says the
    launch passes per-batch lengths, else ``defaults`` (modification 26).

    A real branch, on a flag the kernel reads with its first arguments (bit 1 of the
    ``flags`` word whose bit 0 is ``lse_on``), so a dense launch loads nothing and waits on
    nothing. Two forms measured slower on short launches: a branch on the pointers
    themselves made the kernel wait for them before issuing its other argument loads, and a
    branchless form (an address that falls back to a pointer the launch always passes) read
    a cold cache line on every dense launch. Built as an explicit ``scf.if`` because the
    ``if`` rewrite is lexical per kernel function and the decode kernel shares this helper.
    """
    from flydsl._mlir.dialects import scf as _scf  # noqa: PLC0415

    on = (fx.Int32(flags) & fx.Int32(2)) != fx.Int32(0)
    if_op = _scf.IfOp(
        fx.as_ir_value(on), results_=[T.i32] * len(pointers), has_else=True
    )
    with ir.InsertionPoint(if_op.then_block):
        values = []
        for ptr, default in zip(pointers, defaults):
            i32_ptr = fx.recast_iter(
                fx.PointerType.get(
                    elem_ty=fx.Int32.ir_type,
                    address_space=fx.AddressSpace.Global,
                    alignment=4,
                ),
                ptr,
            )
            # Clamped to [0, the launch's length] (modification 28), as hipDNN's GPU
            # reference clamps them: a length past it would read past the batch's slice.
            length = fx.Int32(fx.ptr_load(i32_ptr + fx.Int64(index), fx.Int32))
            length = (length < fx.Int32(0)).select(fx.Int32(0), length)
            length = (length > fx.Int32(default)).select(fx.Int32(default), length)
            values.append(fx.as_ir_value(length))
        _scf.YieldOp(values)
    with ir.InsertionPoint(if_op.else_block):
        _scf.YieldOp([fx.as_ir_value(fx.Int32(d)) for d in defaults])
    return [fx.Int32(r) for r in if_op.results]


def _i32_at(ptr, index):
    """``ptr[index]`` as an i32 (an int32 table in global memory)."""
    i32_ptr = fx.recast_iter(
        fx.PointerType.get(
            elem_ty=fx.Int32.ir_type,
            address_space=fx.AddressSpace.Global,
            alignment=4,
        ),
        ptr,
    )
    return fx.Int32(fx.ptr_load(i32_ptr + fx.Int64(index), fx.Int32))


def _clamp_i32(value, high):
    """``value`` clamped to [0, ``high``]."""
    value = (value < fx.Int32(0)).select(fx.Int32(0), value)
    return fx.Int32((value > fx.Int32(high)).select(fx.Int32(high), value))


def load_sequence(flags, batch, lengths, seq_len_pointers, row_off_pointers):
    """This batch's sequence (modification 29): ``(len_q, len_kv, slot_q, row_q, row_kv)``.

    ``len_*`` are the rows and keys the batch computes with, ``slot_q`` the query rows it
    owns in Q and O (rows in [len_q, slot_q) are padded rows), and ``row_*`` the first
    token's index: each operand's batch base is ``row * batch_stride``. A dense launch
    gets the launch's lengths, slot ``len_q`` and row ``batch``. Bit 1 of ``flags``: the
    lengths come from the per-batch arrays (padding, modification 26). Bit 3: the
    sequences are packed (THD): batch b's tokens are rows ``off[b] .. off[b + 1]`` of
    the ragged-offset tables, the native passes each batch stride as the operand's sequence
    stride, and the slot is the table's length. With both, batch b is the array's length
    of tokens from ``off[b]`` and owns only those rows, whatever ``off[b + 1]`` holds
    (cuDNN's per-batch origins, modification 37); bit 4 then keeps the query side's
    table count (seqused_k). Every length is clamped to [0, the launch's] (modification
    28). One branch on the flags word, so a dense launch loads nothing.
    """
    from flydsl._mlir.dialects import scf as _scf  # noqa: PLC0415

    seq_len_q, seq_len_kv = lengths
    batch_i64 = fx.Int64(batch)
    results = [T.i32, T.i32, T.i32, T.i64, T.i64]
    on = (fx.Int32(flags) & fx.Int32(10)) != fx.Int32(0)
    if_op = _scf.IfOp(fx.as_ir_value(on), results_=results, has_else=True)
    with ir.InsertionPoint(if_op.then_block):
        packed = (fx.Int32(flags) & fx.Int32(8)) != fx.Int32(0)
        slot_op = _scf.IfOp(fx.as_ir_value(packed), results_=results[1:], has_else=True)
        with ir.InsertionPoint(slot_op.then_block):
            slot = []
            rows = []
            for ptr, high in zip(row_off_pointers, lengths):
                first = _i32_at(ptr, batch_i64)
                last = _i32_at(ptr, batch_i64 + fx.Int64(1))
                slot.append(fx.as_ir_value(_clamp_i32(last - first, high)))
                rows.append(fx.as_ir_value(fx.Int64(first)))
            _scf.YieldOp(slot + rows)
        with ir.InsertionPoint(slot_op.else_block):
            _scf.YieldOp(
                [
                    fx.as_ir_value(fx.Int32(seq_len_q)),
                    fx.as_ir_value(fx.Int32(seq_len_kv)),
                ]
                + [fx.as_ir_value(batch_i64)] * 2
            )
        slot_q, slot_kv = (fx.Int32(r) for r in slot_op.results[:2])
        row_q, row_kv = (fx.Int64(r) for r in slot_op.results[2:])
        padded = (fx.Int32(flags) & fx.Int32(2)) != fx.Int32(0)
        len_op = _scf.IfOp(fx.as_ir_value(padded), results_=[T.i32] * 2, has_else=True)
        with ir.InsertionPoint(len_op.then_block):
            # Clamped to the launch's lengths, not to a packed slot (modification 37).
            _scf.YieldOp(
                [
                    fx.as_ir_value(_clamp_i32(_i32_at(ptr, batch_i64), high))
                    for ptr, high in zip(seq_len_pointers, lengths)
                ]
            )
        with ir.InsertionPoint(len_op.else_block):
            _scf.YieldOp([fx.as_ir_value(slot_q), fx.as_ir_value(slot_kv)])
        len_q, len_kv = (fx.Int32(r) for r in len_op.results)
        # Packed with per-batch lengths (modification 37): each sequence is its length's
        # tokens from its table entry, wherever the next entry lies (cuDNN's per-batch
        # origins), so it owns only those rows. Bit 4: the query side keeps its table's
        # count (seqused_k, where no query lengths are given).
        lengths_given = packed & padded
        from_table = lengths_given & ((fx.Int32(flags) & fx.Int32(16)) != fx.Int32(0))
        len_q = fx.Int32(from_table.select(slot_q, len_q))
        slot_q = fx.Int32(lengths_given.select(len_q, slot_q))
        # Modification 38: an empty packed sequence reads at token 0, not at its table
        # entry, which for a trailing one is the tensor's end (AOTriton's
        # decode_addressing); nothing it reads is used, and it stores nothing.
        empty_q = packed & (slot_q == fx.Int32(0))
        empty_kv = packed & (len_kv == fx.Int32(0))
        row_q = fx.Int64(empty_q.select(fx.Int64(0), row_q))
        row_kv = fx.Int64(empty_kv.select(fx.Int64(0), row_kv))
        _scf.YieldOp(
            [fx.as_ir_value(v) for v in (len_q, len_kv, slot_q, row_q, row_kv)]
        )
    with ir.InsertionPoint(if_op.else_block):
        _scf.YieldOp(
            [
                fx.as_ir_value(fx.Int32(seq_len_q)),
                fx.as_ir_value(fx.Int32(seq_len_kv)),
                fx.as_ir_value(fx.Int32(seq_len_q)),
                fx.as_ir_value(batch_i64),
                fx.as_ir_value(batch_i64),
            ]
        )
    r = if_op.results
    return (
        fx.Int32(r[0]),
        fx.Int32(r[1]),
        fx.Int32(r[2]),
        fx.Int64(r[3]),
        fx.Int64(r[4]),
    )


def load_u64_or_zero(ptr):
    """``*ptr`` as an i64, or 0 when ``ptr`` is null (modification 27): a branch, so a null
    pointer is never loaded. The dropout seed and AOTriton's offset1 pointer, read once per
    workgroup by a dropout object only."""
    from flydsl._mlir.dialects import scf as _scf  # noqa: PLC0415

    nonnull = fx.Int64(fx.ptrtoint(ptr)) != fx.Int64(0)
    if_op = _scf.IfOp(fx.as_ir_value(nonnull), results_=[T.i64], has_else=True)
    with ir.InsertionPoint(if_op.then_block):
        i64_ptr = fx.recast_iter(
            fx.PointerType.get(
                elem_ty=fx.Int64.ir_type,
                address_space=fx.AddressSpace.Global,
                alignment=8,
            ),
            ptr,
        )
        _scf.YieldOp([fx.as_ir_value(fx.ptr_load(i64_ptr, fx.Int64))])
    with ir.InsertionPoint(if_op.else_block):
        _scf.YieldOp([fx.as_ir_value(fx.Int64(0))])
    return fx.Int64(if_op.results[0])


# The sink_stride argument's bit that marks an f32 sink (modification 31): set, the sink is
# f32 (cuDNN's and hipDNN's reference's dtype); clear, it is 16-bit. The low 32 bits are the
# head stride in elements.
SINK_F32_BIT = 32
# The bit that marks a 16-bit sink in the other 16-bit dtype than the query's (modification
# 33): a bf16 sink with an f16 query, or an f16 sink with a bf16 one. Clear, a 16-bit sink is
# in the query's dtype.
SINK_OTHER_16BIT_BIT = 33


def other_16bit_dtype(elem_dtype):
    """The 16-bit float dtype that is not ``elem_dtype`` (modification 33)."""
    return fx.Float16 if elem_dtype is fx.BFloat16 else fx.BFloat16


def load_sink_logit(sink, sink_stride, head, elem_dtype):
    """Query head ``head``'s attention-sink logit, as f32 (modification 31).

    ``sink_stride`` packs the head stride in elements (bits 0-31) and the sink's dtype
    (``SINK_F32_BIT``: f32; else ``SINK_OTHER_16BIT_BIT``: the 16-bit dtype the query is
    not, modification 33; else the query's). The logit is read as two 16-bit halves at
    16-bit index ``head * stride`` scaled to the dtype's width: an f32 sink's low and high
    halves, a 16-bit sink's one element twice. Neither load reaches past the element, so a
    16-bit sink is never over-read as f32, and there is no branch. Both widen exactly.
    """
    packed = fx.Int64(sink_stride)
    wide = fx.Int32(packed >> fx.Int64(SINK_F32_BIT)) & fx.Int32(1)
    stride = packed & fx.Int64(0xFFFFFFFF)
    first = fx.Int32(fx.Int64(head) * stride) << wide
    half_ptr = fx.recast_iter(
        fx.PointerType.get(fx.Int16.ir_type, sink.address_space), sink
    )
    elem_ptr = fx.recast_iter(
        fx.PointerType.get(elem_dtype.ir_type, sink.address_space), sink
    )
    low = fx.ptr_load(elem_ptr + first)
    high = fx.Int32(fx.ptr_load(half_ptr + (first + wide), fx.Int16)) & fx.Int32(0xFFFF)
    low_bits = fx.Int32(low.bitcast(fx.Int16)) & fx.Int32(0xFFFF)
    as_f32 = ((high << fx.Int32(16)) | low_bits).bitcast(fx.Float32)
    # A 16-bit sink: the query's dtype, or the other one (modification 33), both exact.
    other = fx.Int32(packed >> fx.Int64(SINK_OTHER_16BIT_BIT)) & fx.Int32(1)
    as_query = fx.Float32(low.to(fx.Float32))
    as_other = fx.Float32(low.bitcast(other_16bit_dtype(elem_dtype)).to(fx.Float32))
    narrow = (other != fx.Int32(0)).select(as_other, as_query)
    return (wide != fx.Int32(0)).select(as_f32, narrow)


def build_flash_attn_func_module(
    head_dim,
    causal=True,
    dtype_str="bf16",
    waves_per_eu=2,
    flat_work_group_size=None,
    block_m=None,
    block_n=None,
    daz=True,
    truncate_p=False,
    q_resident=None,
    dv_split=None,
    has_bias=False,
    generic_head_dim=False,
    hd_pair=False,
    bias_query_dtype=False,
    head_dim_v=None,
    has_sink=False,
    has_dropout=False,
    v_mask=False,
):
    """Build the gfx11 Flash Attention launcher.

    Returns the ``@flyc.jit`` launcher, whose arguments are, in order:
    ``Q, K, V, O, LSE`` (pointers), ``batch_size, seq_len_q, seq_len_kv,
    num_heads, kv_group, right_bound, left_bound, align_br, flags`` (Int32; flags bit 0 is
    lse_on, bit 1 per-batch lengths, bit 2 padded rows filled, bit 3 packed sequences,
    bit 4 packed query lengths from the table under bits 1 and 3),
    ``scale`` (Float32), then the fifteen element strides ``(batch, seq, head)``
    of Q, K, V, O and LSE (Int64), the ``BIAS`` pointer and its four element
    strides ``(batch, head, query, key)`` (Int64), the runtime ``head_dim``
    (Int32; read only by a ``generic_head_dim`` build), ``v_group`` (Int32: query
    heads per V head), the ``SINK`` pointer and its head stride (Int64, with the sink's
    dtype in bits ``SINK_F32_BIT`` and ``SINK_OTHER_16BIT_BIT``; read only by a ``has_sink`` build), the per-batch length pointers ``SEQLEN_Q``/``SEQLEN_KV`` and
    the packed-sequence offset pointers ``ROW_OFF_Q``/``ROW_OFF_KV``, the dropout seed and
    offset1 pointers, offset2 (Int64), the keep threshold (Int32) and the scale (Float32)
    (read only by a ``has_dropout`` build), then the stream. The kernel itself takes the
    same list without ``batch_size``.
    """

    # Q is the B operand of every QK WMMA. Held in registers for the whole KV loop
    # it costs head_dim / 2 VGPRs per lane; above 128 that and the O accumulators
    # fill the register file, so wider heads re-read it per K-step instead.
    # An additive f32 bias, broadcast by strides, added to the scaled scores
    # before the mask. Baked: it is per-score work in the inner loop, and its
    # per-tile values (16 VGPRs) tip a register-resident Q past the file at 128.
    HAS_BIAS = bool(has_bias)
    # The bias in the query's dtype rather than f32 (bias_query_dtype): read as such and
    # widened to f32 as it is added.
    BIAS_Q = bool(bias_query_dtype)
    # An attention sink (has_sink): a per-head logit, f32 or 16-bit in either dtype
    # (modifications 31, 33), that joins every row's softmax as a key with no value.
    HAS_SINK = bool(has_sink)
    # Dropout (has_dropout, modification 27): a Philox draw per score, so baked.
    HAS_DROPOUT = bool(has_dropout)
    PHILOX = Philox(width=32)
    # head_dim is then the largest served; the actual one (a multiple of 8) is a
    # runtime argument. Columns at or past it are zeroed as Q and K are loaded --
    # both, since 0 * NaN read from a neighbouring row is still NaN -- and not
    # stored from O.
    GENERIC_D = bool(generic_head_dim)
    # V and O at a runtime width of their own (v_mask, modification 32): on a generic
    # build the runtime head_dim argument then carries Q/K's width in its low 16 bits and
    # V's in its high 16, each a multiple of 8 up to head_dim.
    V_MASK = bool(v_mask)
    assert not V_MASK or GENERIC_D, "a V width of its own is a generic build's"
    # Head-dim pairs (hd_pair): two waves share each 16 query rows. Each computes
    # QK^T over its half of head_dim, the halves are summed through LDS, and each
    # accumulates half of O's columns -- so QK^T is computed once rather than once
    # per output-column workgroup, and each wave holds half of Q.
    # A pair re-reads its half of Q per K-step: held, it and the exchange push the
    # half-width O accumulators into spills.
    HD_PAIR = bool(hd_pair)
    PAIR = 2 if HD_PAIR else 1
    QK_DIM = head_dim // PAIR
    if q_resident is None:
        # At 128 a bias's or a dropout mask's per-tile values tip a resident Q past the
        # register file (modifications 14 and 27).
        Q_RESIDENT = not HD_PAIR and (
            head_dim < 128 or (head_dim == 128 and not HAS_BIAS and not HAS_DROPOUT)
        )
    else:
        Q_RESIDENT = bool(q_resident)
    WARP_SIZE = 32
    WMMA_M = 16
    WMMA_N = 16
    WMMA_K = 16
    K_SUB_N = 32
    ROWS_PER_WAVE = WMMA_M

    BLOCK_M = block_m if block_m is not None else 128
    BLOCK_N = block_n if block_n is not None else 32

    assert (
        BLOCK_N % K_SUB_N == 0
    ), f"BLOCK_N ({BLOCK_N}) must be a multiple of K_SUB_N ({K_SUB_N})"
    assert (
        BLOCK_M % ROWS_PER_WAVE == 0
    ), f"BLOCK_M ({BLOCK_M}) must be a multiple of {ROWS_PER_WAVE}"

    N_SUB_TILES = BLOCK_N // K_SUB_N
    NUM_S_ACCS = N_SUB_TILES * 2
    NUM_S_VALS = NUM_S_ACCS * 8

    NUM_WAVES = BLOCK_M // ROWS_PER_WAVE * PAIR
    if flat_work_group_size is None:
        flat_work_group_size = NUM_WAVES * WARP_SIZE
    BLOCK_SIZE = flat_work_group_size

    BLOCK_N_OUT = BLOCK_N

    NUM_PREFETCH_K = 1
    NUM_PREFETCH_V = 1

    K_STEP_QK = WMMA_K
    K_STEPS_QK = head_dim // K_STEP_QK
    # The K-steps one wave computes: all of them, or its half with hd_pair.
    K_STEPS_QK_WAVE = K_STEPS_QK // PAIR

    # V and O are head_dim_v wide (MLA: narrower than Q and K); everything on the PV
    # side -- the output chunks, their split across workgroups and waves, the store --
    # is sized by it, the QK side by head_dim.
    HEAD_DIM_V = head_dim if head_dim_v is None else int(head_dim_v)
    MLA = HEAD_DIM_V != head_dim
    assert 16 <= HEAD_DIM_V <= head_dim and HEAD_DIM_V % 16 == 0
    assert not (MLA and generic_head_dim), "a V head_dim of its own is baked"
    D_CHUNK = WMMA_N
    D_CHUNKS = HEAD_DIM_V // D_CHUNK
    # The output columns may be split across workgroups: each computes the whole
    # of QK^T and the softmax but only DV_TILE columns of O, so it holds O_CHUNKS
    # accumulators instead of D_CHUNKS, and the grid grows by DV_SPLIT. Above 128
    # that, with Q re-read per K-step, is what fits the register file. hd_pair
    # halves each wave's columns again, inside the workgroup.
    if dv_split is None:
        DV_SPLIT = 2 if HEAD_DIM_V > 128 and not HD_PAIR else 1
    else:
        DV_SPLIT = int(dv_split)
    assert D_CHUNKS % (DV_SPLIT * PAIR) == 0
    assert K_STEPS_QK % PAIR == 0
    O_CHUNKS = D_CHUNKS // (DV_SPLIT * PAIR)
    DV_TILE = O_CHUNKS * D_CHUNK

    PV_K_STEP = WMMA_K
    PV_K_STEPS = K_SUB_N // PV_K_STEP

    assert BLOCK_M % NUM_WAVES == 0
    assert head_dim % 32 == 0
    assert head_dim >= 64
    assert dtype_str in ("f16", "bf16", "f32")
    # Exact f32 (modification 34): both products as f32 FMAs on the VALU.
    F32 = dtype_str == "f32"
    assert not F32 or not (
        HD_PAIR or MLA or HAS_SINK or BIAS_Q
    ), "an f32 build has no head-dim pairs, V head_dim of its own, sink or 16-bit bias"
    if F32:
        Q_RESIDENT = False

    HEAD_DIM = head_dim
    # The WMMA operand layout (modification 17): gfx12 passes 8 K-values per lane
    # for A and B, gfx11 all 16.
    WMMA_V8 = get_rocm_arch().lower().startswith("gfx12")
    WMMA_AB = 8 if WMMA_V8 else 16
    CAUSAL = causal
    # P (the softmax numerators, f32) is narrowed to bf16 for the second product.
    # Upstream truncates; rounding to nearest halves the bf16 output error, for a
    # cost inside measurement noise on gfx1151.
    BF16_TRUNCATE_P = bool(truncate_p)
    # KDEV experiment toggles (build-time): read once per build so A/B objects come from one source file.
    import os as _os  # noqa: PLC0415
    P_PACK_EXCHANGE = _os.environ.get("FA_P_PACK", "0") == "1"
    SKIP_RESCALE = _os.environ.get("FA_SKIP_RESCALE", "0") == "1"
    FULL_TILE_FAST = _os.environ.get("FA_FULL_TILE", "0") == "1"
    GRID_QFAST = _os.environ.get("FA_GRID_QFAST", "0") == "1"
    GRID_HGROUP = int(_os.environ.get("FA_GRID_HGROUP", "0"))
    ROWMAX_NUM = _os.environ.get("FA_ROWMAX_NUM", "0") == "1"
    P_PERM = _os.environ.get("FA_P_PERM", "0") == "1"
    LAZY_RESCALE_T = float(_os.environ.get("FA_LAZY_T", "0"))
    BF16_FAST_RNE = _os.environ.get("FA_BF16_FAST_RNE", "0") == "1"
    LDS_ONLY_BARRIER = _os.environ.get("FA_LDS_BARRIER", "0") == "1"
    # Causal keeps the default heads-fastest order: there the longest-tiles-first dispatch across all heads matters
    # more than K/V reuse (grouping cost 10% on short GQA causal shapes and gained nothing on long causal ones).
    GRID_AUTO = _os.environ.get("FA_GRID_AUTO", "0") == "1" and not CAUSAL
    GRID_AUTO_BSHD = int(_os.environ.get("FA_GRID_AUTO_BSHD", "4"))

    _NUMERIC_MAP = {
        "f16": fx.Float16,
        "bf16": fx.BFloat16,
        "f32": fx.Float32,
    }
    elem_numeric_cls = _NUMERIC_MAP[dtype_str]
    ELEM_BYTES = 4 if F32 else 2

    # Padding reduces LDS bank conflicts. An f32 build whose padded K and V tiles would pass
    # the workgroup's 64 KiB (head_dim 256) leaves its rows unpadded (modification 34).
    LDS_PAD = 4
    if F32 and 2 * BLOCK_N * (HEAD_DIM + LDS_PAD) * ELEM_BYTES > 65536:
        LDS_PAD = 0
    K_STRIDE = HEAD_DIM + LDS_PAD
    V_STRIDE = HEAD_DIM + LDS_PAD
    # KDEV candidate 14 (rocKE k_pad = 8, CK's 16-byte K rows): with 4 elements of padding a 16-bit K row is
    # 2*(D+4) bytes, not a multiple of 16, so each 16-element WMMA operand read splits into ds_load_2addr_b64 pairs
    # with computed addresses. 8 elements keeps rows 16-byte aligned (ds_load_b128 with immediate offsets) and
    # still spreads 16 rows over distinct banks (row stride (D+8)/2 dwords = 4 mod 64 banks apart).
    if _os.environ.get("FA_KPAD8", "0") == "1" and not F32:
        K_STRIDE = HEAD_DIM + 8

    VEC_WIDTH = 16
    THREADS_PER_ROW_LOAD = HEAD_DIM // VEC_WIDTH
    ROWS_PER_BATCH_LOAD = BLOCK_SIZE // THREADS_PER_ROW_LOAD

    if ROWS_PER_BATCH_LOAD >= BLOCK_N:
        NUM_BATCHES_KV = 1
        KV_NEEDS_GUARD = ROWS_PER_BATCH_LOAD > BLOCK_N
        KV_TAIL_GUARD = False
    else:
        # Enough passes to cover the tile. When the passes overrun it (a head_dim
        # whose rows do not tile the block's threads, e.g. 160), the last pass
        # stores only the rows inside it.
        NUM_BATCHES_KV = -(-BLOCK_N // ROWS_PER_BATCH_LOAD)
        KV_NEEDS_GUARD = False
        KV_TAIL_GUARD = NUM_BATCHES_KV * ROWS_PER_BATCH_LOAD > BLOCK_N

    # Buffer loads cap at dwordx4, so K and V rows are fetched in 16-byte pieces: 8
    # elements, or 4 in f32.
    KV_PIECE = 16 // ELEM_BYTES
    KV_SUBVECS = VEC_WIDTH // KV_PIECE
    NUM_V_VECS = NUM_BATCHES_KV * KV_SUBVECS

    LDS_K_TILE_SIZE = BLOCK_N * K_STRIDE
    LDS_V_TILE_SIZE = BLOCK_N * V_STRIDE
    # KDEV candidate 5: keep V transposed in LDS ([d][kv], row padded to BLOCK_N + 8 so 16 lanes reading 16 d rows
    # land in different banks), transposed once at store time; each PV A operand is then 16 contiguous kv values
    # (two 16-byte reads) instead of 16 scalar 2-byte reads by every wave.
    VT_LAYOUT = (
        _os.environ.get("FA_VT", "0") == "1"
        and not F32
        and not WMMA_V8
        # A generic (runtime head_dim) object's V loads already zero the columns past the runtime width, so
        # storing them transposed is the same layout; FA_VT_GENERIC opts the generic tier in (candidate 9).
        and (not GENERIC_D or _os.environ.get("FA_VT_GENERIC", "0") == "1")
        and not HD_PAIR
        and HEAD_DIM_V == HEAD_DIM
    )
    VT_STRIDE = BLOCK_N + 8
    if VT_LAYOUT:
        LDS_V_TILE_SIZE = HEAD_DIM_V * VT_STRIDE
    # KDEV candidate 11 (rocKE / CK): K and V double-buffered in LDS so one barrier per key tile suffices. Tile i
    # lives in buffer i % 2; the top of iteration i stores K(i) and V(i) from registers (both carried across
    # iterations) and barriers once. Writing buffer (i + 1) % 2 at the top of i + 1 is safe because every wave
    # passed iteration i's barrier only after finishing i - 1, the last reader of that buffer.
    ONE_BARRIER = (
        _os.environ.get("FA_ONE_BARRIER", "0") == "1"
        and _os.environ.get("FA_PREFETCH_K", "0") == "1"
        and not CAUSAL
        and not HAS_BIAS
        and not HD_PAIR
        and not F32
        and (not GENERIC_D or _os.environ.get("FA_PREFETCH_K_GENERIC", "0") == "1")
        # two of each tile must fit the 64 KB a workgroup may allocate
        and 2 * ELEM_BYTES * (LDS_K_TILE_SIZE + LDS_V_TILE_SIZE) <= 65536
    )
    if ONE_BARRIER:
        NUM_PREFETCH_K = 2
        NUM_PREFETCH_V = 2
    LDS_K_TOTAL_SIZE = NUM_PREFETCH_K * LDS_K_TILE_SIZE
    LDS_V_BASE = LDS_K_TOTAL_SIZE
    LDS_V_TOTAL_SIZE = NUM_PREFETCH_V * LDS_V_TILE_SIZE
    LDS_KV_TOTAL_SIZE = LDS_K_TOTAL_SIZE + LDS_V_TOTAL_SIZE

    # hd_pair: each lane's partial scores, NUM_S_VALS f32 per lane per wave, laid
    # out as 4-wide pieces lane-contiguous so a wave's stores and its partner's
    # loads are conflict-free.
    LDS_XS_SIZE = NUM_WAVES * WARP_SIZE * NUM_S_VALS

    if HD_PAIR:

        @fx.struct
        class SharedStorage:
            kv: fx.Array[elem_numeric_cls, LDS_KV_TOTAL_SIZE, 16]
            xs: fx.Array[fx.Float32, LDS_XS_SIZE, 16]

    else:

        @fx.struct
        class SharedStorage:
            kv: fx.Array[elem_numeric_cls, LDS_KV_TOTAL_SIZE, 16]

    @flyc.kernel(known_block_size=[BLOCK_SIZE, 1, 1])
    def flash_attn_func_rdna_kernel(
        Q: fx.Pointer,
        K: fx.Pointer,
        V: fx.Pointer,
        O: fx.Pointer,
        LSE: fx.Pointer,
        seq_len_q: fx.Int32,
        seq_len_kv: fx.Int32,
        num_heads: fx.Int32,
        kv_group: fx.Int32,
        right_bound: fx.Int32,
        left_bound: fx.Int32,
        align_br: fx.Int32,
        flags: fx.Int32,
        scale: fx.Float32,
        q_sb: fx.Int64,
        q_ss: fx.Int64,
        q_sh: fx.Int64,
        k_sb: fx.Int64,
        k_ss: fx.Int64,
        k_sh: fx.Int64,
        v_sb: fx.Int64,
        v_ss: fx.Int64,
        v_sh: fx.Int64,
        o_sb: fx.Int64,
        o_ss: fx.Int64,
        o_sh: fx.Int64,
        lse_sb: fx.Int64,
        lse_ss: fx.Int64,
        lse_sh: fx.Int64,
        BIAS: fx.Pointer,
        bias_sb: fx.Int64,
        bias_sh: fx.Int64,
        bias_sq: fx.Int64,
        bias_skv: fx.Int64,
        head_dim_rt: fx.Int32,
        v_group: fx.Int32,
        SINK: fx.Pointer,
        sink_stride: fx.Int64,
        SEQLEN_Q: fx.Pointer,
        SEQLEN_KV: fx.Pointer,
        ROW_OFF_Q: fx.Pointer,
        ROW_OFF_KV: fx.Pointer,
        DROPOUT_SEED: fx.Pointer,
        DROPOUT_OFFSET1: fx.Pointer,
        dropout_offset2: fx.Int64,
        idropout_p: fx.Int32,
        dropout_scale: fx.Float32,
    ):
        elem_dtype = elem_numeric_cls

        def _fadd(a, b):
            return a + b

        def _fsub(a, b):
            return a - b

        def _fmul(a, b):
            return a * b

        def _fmax(a, b):
            return fx.Float32(a).maximumf(fx.Float32(b))

        def _as_elem_ptr(ptr):
            return fx.recast_iter(
                fx.PointerType.get(elem_dtype.ir_type, ptr.address_space),
                ptr,
            )

        q_elem_ptr = _as_elem_ptr(Q)
        k_elem_ptr = _as_elem_ptr(K)
        v_elem_ptr = _as_elem_ptr(V)
        o_elem_ptr = _as_elem_ptr(O)

        def _bounds_checked_buf_ptr(ptr, num_records_bytes):
            # OOB_SELECT=3 zero-fills accesses beyond num_records.
            flags = (7 << 12) | (4 << 15) | (1 << 24) | (3 << 28)
            buf_ptr_ty = fx.PointerType.get(
                elem_ty=ptr.element_type.ir_type,
                address_space=fx.rocdl.TargetAddressSpace.BufferDesc,
                alignment=ptr.alignment,
            )
            return fx.make_ptr(
                buf_ptr_ty,
                [
                    ptr,
                    fx.Int16(0).ir_value(),
                    fx.Int64(num_records_bytes).ir_value(),
                    fx.Int32(flags).ir_value(),
                ],
            )

        if const_expr(not F32):
            wmma_atom = fx.make_mma_atom(
                fx.rocdl.WMMA(WMMA_M, WMMA_N, WMMA_K, elem_dtype, fx.Float32)
            )

        def _kbar():
            # KDEV candidate 13 (CK / rocKE): every barrier in this kernel orders LDS only (K/V tiles, the hd_pair
            # partials). A plain gpu.barrier is a workgroup-scope fence on every address space, which in WGP mode
            # lowers to s_waitcnt vmcnt(0) lgkmcnt(0) + s_barrier + buffer_gl0_inv: it drained the in-flight K/V
            # prefetch at each barrier. Fencing the workgroup (LDS) address space only gives lgkmcnt(0) + s_barrier.
            if const_expr(LDS_ONLY_BARRIER):
                gpu.barrier(address_spaces=ir.Attribute.parse("[#gpu.address_space<workgroup>]"))
            else:
                gpu.barrier()

        def wmma_acc(a_v16, b_v16, c_v8):
            # gfx11 ABI: 16 K-values per lane for A and B, 8 f32 accumulators;
            # gfx12: 8 K-values per lane.
            a_frag = fx.make_rmem_tensor(WMMA_AB, elem_dtype)
            b_frag = fx.make_rmem_tensor(WMMA_AB, elem_dtype)
            c_frag = fx.make_rmem_tensor(8, fx.Float32)
            a_frag.store(Vec(a_v16))
            b_frag.store(Vec(b_v16))
            c_frag.store(Vec(c_v8))
            fx.gemm(wmma_atom, c_frag, a_frag, b_frag, c_frag)
            return Vec(c_frag.load())

        seq_q_v = fx.Int64(seq_len_q)
        seq_kv_v = fx.Int64(seq_len_kv)
        num_heads_v = fx.Int64(num_heads)
        kv_group_v = fx.Int64(kv_group)

        lds = fx.SharedAllocator().allocate(SharedStorage).peek()
        lds_kv = lds.kv.ptr

        def lds_view(offset, width):
            return fx.make_view(
                lds_kv + fx.Int32(offset),
                fx.make_layout(width, 1),
            )

        def lds_load(offset, width=1):
            return lds_view(offset, width).load()

        def lds_store(offset, value):
            lds_view(offset, value.numel).store(value)

        block_id = fx.Int64(gpu.block_idx.x)
        tid = fx.Int64(gpu.thread_idx.x)

        wave_id = tid // WARP_SIZE
        lane = tid % WARP_SIZE
        lane16 = lane % 16
        klane = lane // 16

        if const_expr(HD_PAIR):
            # Partners are adjacent waves: pair_idx picks the head-dim half. Read
            # from the first lane, so it and every column offset it feeds are
            # known wave-uniform and stay scalar.
            pair_idx = fx.Int64(
                fx.Int32(
                    fx.rocdl.readfirstlane(
                        fx.Int32.ir_type, fx.Int32(wave_id % PAIR).ir_value()
                    )
                )
            )
            wave_q_offset = (wave_id // PAIR) * ROWS_PER_WAVE
            qk_col_base = pair_idx * QK_DIM
            lds_xs = lds.xs.ptr
        else:
            wave_q_offset = wave_id * ROWS_PER_WAVE

        # Output-column tile innermost: the workgroups sharing a Q tile run back to
        # back and share its K/V reads in L2.
        dv_idx = block_id % DV_SPLIT
        if const_expr(HD_PAIR):
            dv_col_base = (dv_idx * PAIR + pair_idx) * DV_TILE
        else:
            dv_col_base = dv_idx * DV_TILE
        block_rest = block_id // DV_SPLIT
        num_q_tiles = (seq_q_v + BLOCK_M - 1) // BLOCK_M
        if const_expr(GRID_HGROUP > 0 or GRID_AUTO):
            # Head groups of GRID_HGROUP: within a batch, [head group][q tile][head in group]. G = 1 is Q tiles
            # fastest, G >= heads is the default heads fastest; in between bounds the resident K/V footprint while
            # each (strided BSHD) K/V row is still read for G heads at once. The last group may be smaller.
            _per_b = num_q_tiles * num_heads_v
            _b = block_rest // _per_b
            _r = block_rest % _per_b
            if const_expr(GRID_AUTO):
                # Runtime rule from K's strides (scalar, no extra instances): head-major K (BHSD) puts each head's
                # K/V in its own pages, so Q tiles go fastest within a GQA group (G = kv_group, which keeps the
                # query heads sharing a kv head together). Token-major K (BSHD) interleaves heads in every row:
                # Q tiles fastest there touches a new page per token for one head, so keep a group of
                # max(GRID_AUTO_BSHD, kv_group) heads together.
                _kvg = fx.Int64(kv_group)
                _bshd_g = (_kvg < fx.Int64(GRID_AUTO_BSHD)).select(fx.Int64(GRID_AUTO_BSHD), _kvg)
                _G = (fx.Int64(k_sh) >= fx.Int64(k_ss)).select(_kvg, _bshd_g)
            else:
                _G = fx.Int64(GRID_HGROUP)
            _grp = _r // (num_q_tiles * _G)
            _within = _r % (num_q_tiles * _G)
            _left = num_heads_v - _grp * _G
            _gsz = (_left < _G).select(_left, _G)
            _q_tile_linear = _within // _gsz
            head_idx = _grp * _G + _within % _gsz
            batch_q_tile_id = _b * num_q_tiles + _q_tile_linear
        elif const_expr(GRID_QFAST):
            # Q tiles fastest within a (batch, head): the resident workgroups share one head's K/V, which stays
            # in L2 / Infinity Cache at long sequences instead of every head's K/V streaming at once.
            _q_tile_linear = block_rest % num_q_tiles
            _bh = block_rest // num_q_tiles
            head_idx = _bh % num_heads_v
            batch_q_tile_id = (_bh // num_heads_v) * num_q_tiles + _q_tile_linear
        else:
            head_idx = block_rest % num_heads_v
            batch_q_tile_id = block_rest // num_heads_v
            _q_tile_linear = batch_q_tile_id % num_q_tiles
        if const_expr(CAUSAL):
            # Dispatch longer causal tiles first.
            q_tile_idx = num_q_tiles - fx.Int64(1) - _q_tile_linear
        else:
            q_tile_idx = _q_tile_linear
        batch_idx = batch_q_tile_id // num_q_tiles
        # Modification 26: this batch's lengths, or the launch's when the pointers are
        # null. Everything past the grid reads these; the grid and a bias's extents keep
        # the launch's (the longest sequence). Modification 29: packed (THD), the batch's
        # rows start at its table entry (row_q / row_kv, the batch index when dense) and
        # it owns slot_q query rows (the launch's when not packed).
        seq_q_max = seq_q_v
        seq_kv_max = seq_kv_v
        seq_q_b_i32, seq_kv_b_i32, slot_q_i32, row_q, row_kv = load_sequence(
            flags,
            batch_idx,
            (seq_len_q, seq_len_kv),
            (SEQLEN_Q, SEQLEN_KV),
            (ROW_OFF_Q, ROW_OFF_KV),
        )
        seq_q_v = fx.Int64(seq_q_b_i32)
        seq_kv_v = fx.Int64(seq_kv_b_i32)
        kv_head_idx = head_idx // kv_group_v
        v_head_idx = head_idx // fx.Int64(v_group)
        q_start = q_tile_idx * BLOCK_M

        load_row_in_batch = tid // THREADS_PER_ROW_LOAD
        load_lane_in_row = tid % THREADS_PER_ROW_LOAD
        load_col_base = load_lane_in_row * VEC_WIDTH

        q_base = row_q * q_sb + head_idx * q_sh
        o_base = row_q * o_sb + head_idx * o_sh

        # The runtime widths a generic build reads: Q/K's, and V's and O's -- the same
        # argument, or its two halves on a v_mask build (modification 32).
        if const_expr(V_MASK):
            hd_qk_rt = fx.Int32(head_dim_rt) & fx.Int32(0xFFFF)
            hd_v_rt = fx.Int32(head_dim_rt).shrui(fx.Int32(16))
        else:
            hd_qk_rt = head_dim_rt
            hd_v_rt = head_dim_rt

        def q_idx(token_idx, col):
            return q_base + token_idx * q_ss + col

        def o_idx(token_idx, col):
            return o_base + token_idx * o_ss + col

        # K and V are each read through a buffer descriptor scoped to one
        # (batch, kv head) slice, so a row at or past seq_len_kv -- including a
        # tail prefetch -- reads zero instead of a neighbouring head or past the
        # allocation. The slice must fit the descriptor's 32-bit num_records.
        def _kv_buf_ptr(elem_ptr, sb, ss, sh, slice_head, row_elems, rt_width):
            slice_base = row_kv * sb + slice_head * sh
            # A batch with no key still gets one row's extent: its scores are all
            # masked, and the extent must not go negative.
            _last_row = fx.Int64(
                (seq_kv_v > fx.Int64(0)).select(seq_kv_v - fx.Int64(1), fx.Int64(0))
            )
            if const_expr(GENERIC_D):
                slice_elems = _last_row * ss + fx.Int64(rt_width)
            else:
                slice_elems = _last_row * ss + fx.Int64(row_elems)
            return _bounds_checked_buf_ptr(
                fx.add_offset(elem_ptr, fx.Int64(slice_base)),
                fx.Int64(slice_elems) * fx.Int64(ELEM_BYTES),
            )

        k_buf_ptr = _kv_buf_ptr(
            k_elem_ptr, k_sb, k_ss, k_sh, kv_head_idx, HEAD_DIM, hd_qk_rt
        )

        def k_idx(token_idx, col):
            return token_idx * k_ss + col

        # V's descriptor spans only the keys some live row of this block sees
        # (modification 36): it is set up with the mask below, v_first its first key.
        def v_idx(token_idx, col):
            return (token_idx - v_first) * v_ss + col

        def _load_global_half_vec(elem_ptr, base_idx, width):
            view = fx.make_view(
                fx.add_offset(elem_ptr, fx.Int64(base_idx)),
                fx.make_layout(width, 1),
            )
            return Vec(view.load())

        def _store_global_half(elem_ptr, base_idx, val):
            view = fx.make_view(
                fx.add_offset(elem_ptr, fx.Int64(base_idx)),
                fx.make_layout(val.numel, 1),
            )
            view.store(Vec(val))

        def _bitcast_i32(value):
            return fx.Float32(value).bitcast(fx.Int32)

        def _pack_bf16_pair(lo, hi, shift, mask):
            lo_i32 = _bitcast_i32(lo)
            hi_i32 = _bitcast_i32(hi)
            return (hi_i32 & mask) | lo_i32.shrui(shift)

        def bf16_trunc_pack(f32_vals):
            """Pack f32 values into bf16 via bitwise truncation (upper 16 bits)."""
            _c16 = fx.Int32(16)
            _cmask = fx.Int32(0xFFFF0000)
            pairs = []
            for j in range_constexpr(len(f32_vals) // 2):
                pairs.append(
                    _pack_bf16_pair(f32_vals[j * 2], f32_vals[j * 2 + 1], _c16, _cmask)
                )
            return Vec.from_elements(pairs, fx.Int32).bitcast(elem_dtype)

        def to_elem_vec(f32_vals):
            if const_expr(dtype_str == "bf16" and BF16_TRUNCATE_P):
                return bf16_trunc_pack(f32_vals)
            if const_expr(dtype_str == "bf16" and BF16_FAST_RNE and len(f32_vals) % 2 == 0):
                # KDEV candidate 12 (rocKE): round-to-nearest-even by integer add, u + 0x7fff + ((u >> 16) & 1),
                # then one v_perm per pair takes the two high halves. Bit-identical to fptrunc for every finite
                # value; a quiet NaN stays a NaN (its top mantissa bit survives the add). The callers pass P
                # (exp2 outputs, finite or NaN) and O, never inf; fptrunc's NaN fix-up is what this drops.
                _rb = []
                for j in range_constexpr(len(f32_vals)):
                    u = fx.Float32(f32_vals[j]).bitcast(fx.Int32)
                    _rb.append(u + fx.Int32(0x7FFF) + (u.shrui(fx.Int32(16)) & fx.Int32(1)))
                _sel = fx.Int32(0x07060302)
                _dw = [fx.Int32(fx.rocdl.perm_b32(_rb[2 * j + 1], _rb[2 * j], _sel))
                       for j in range(len(f32_vals) // 2)]
                return Vec.from_elements(_dw, fx.Int32).bitcast(elem_dtype)
            elem_list = []
            for j in range_constexpr(len(f32_vals)):
                elem_list.append(fx.Float32(f32_vals[j]).to(elem_dtype))
            return Vec.from_elements(elem_list, elem_dtype)

        def k_buf_base(buf_id):
            if const_expr(isinstance(buf_id, int)):
                return fx.Int64(buf_id * LDS_K_TILE_SIZE)
            return buf_id * fx.Int64(LDS_K_TILE_SIZE)

        def v_buf_base(buf_id):
            return fx.Int64(LDS_V_BASE + buf_id * LDS_V_TILE_SIZE)

        # Clamp surplus loader rows; their LDS stores are discarded.
        load_row_kv = load_row_in_batch
        if const_expr(KV_NEEDS_GUARD):
            row_cap = fx.Int64(BLOCK_N - 1)
            load_row_kv = fx.Int64(
                (load_row_in_batch < row_cap).select(load_row_in_batch, row_cap)
            )

        def coop_load_kv_global(buf_ptr, idx_fn, tile_start, rt_width):
            tile_start = fx.Int64(tile_start)
            vecs = []
            for batch in range_constexpr(NUM_BATCHES_KV):
                row_offset = batch * ROWS_PER_BATCH_LOAD
                row_idx = tile_start + load_row_kv + row_offset
                for sv in range_constexpr(KV_SUBVECS):
                    g_idx = idx_fn(row_idx, load_col_base + fx.Int64(sv * KV_PIECE))
                    raw = _load_global_half_vec(buf_ptr, g_idx, KV_PIECE)
                    if const_expr(GENERIC_D):
                        col_ok = (load_col_base + fx.Int64(sv * KV_PIECE)) < fx.Int64(
                            rt_width
                        )
                        raw = col_ok.select(raw, Vec.filled(KV_PIECE, 0.0, elem_dtype))
                    vecs.append(raw)
            return vecs

        def _store_row_major(base, stride, lds_row, col_extra, vec):
            lds_idx = base + lds_row * stride + load_col_base + col_extra
            fx.ptr_store(Vec(vec), lds_kv + fx.Int32(lds_idx))

        def _store_transposed(base, stride, lds_row, col_extra, vec):
            # V^T in LDS: element (kv, d) at base + d * VT_STRIDE + kv; one row piece scatters down KV_PIECE columns.
            v = Vec(vec)
            col0 = load_col_base + fx.Int64(col_extra)
            for j in range_constexpr(KV_PIECE):
                idx = base + (col0 + fx.Int64(j)) * VT_STRIDE + lds_row
                lds_store(idx, Vec.from_elements([v[j]], elem_dtype))

        def coop_store_kv_lds(vecs, base, stride, _store_row_major=_store_row_major):
            for batch in range_constexpr(NUM_BATCHES_KV):
                row_offset = batch * ROWS_PER_BATCH_LOAD
                if const_expr(KV_NEEDS_GUARD):
                    row_valid = load_row_in_batch < fx.Int64(BLOCK_N)
                    if row_valid:
                        lds_row = load_row_in_batch + row_offset
                        for sv in range_constexpr(KV_SUBVECS):
                            _store_row_major(
                                base,
                                stride,
                                lds_row,
                                sv * KV_PIECE,
                                vecs[batch * KV_SUBVECS + sv],
                            )
                elif const_expr(KV_TAIL_GUARD and batch == NUM_BATCHES_KV - 1):
                    lds_row = load_row_in_batch + row_offset
                    if lds_row < fx.Int64(BLOCK_N):
                        for sv in range_constexpr(KV_SUBVECS):
                            _store_row_major(
                                base,
                                stride,
                                lds_row,
                                sv * KV_PIECE,
                                vecs[batch * KV_SUBVECS + sv],
                            )
                else:
                    lds_row = load_row_in_batch + row_offset
                    for sv in range_constexpr(KV_SUBVECS):
                        _store_row_major(
                            base,
                            stride,
                            lds_row,
                            sv * KV_PIECE,
                            vecs[batch * KV_SUBVECS + sv],
                        )

        def coop_load_k(tile_start, buf_id=0):
            vecs = coop_load_kv_global(k_buf_ptr, k_idx, tile_start, hd_qk_rt)
            coop_store_kv_lds(vecs, k_buf_base(buf_id), K_STRIDE)

        # KDEV candidate 15 (rocKE/CK packed V^T stores): with V^T in LDS, a thread holding 8 head-dim values of one
        # key row writes 8-16 separate 2-byte elements. Load instead two adjacent key rows (2p, 2p+1) of the same 8
        # head-dim columns; each column's two keys then form one dword (one v_perm), stored 4-byte aligned at
        # d * VT_STRIDE + 2p. Same number of 16-byte global loads and prefetch registers; half the LDS stores.
        _VT_CHUNKS = HEAD_DIM // KV_PIECE
        VT_PAIR = (
            VT_LAYOUT
            and _os.environ.get("FA_VT_PAIR", "0") == "1"
            and BLOCK_SIZE % _VT_CHUNKS == 0
            and (2 * (BLOCK_SIZE // _VT_CHUNKS)) * (NUM_V_VECS // 2) == BLOCK_N
            and NUM_V_VECS % 2 == 0
        )
        if const_expr(VT_PAIR):
            _VT_PPB = BLOCK_SIZE // _VT_CHUNKS  # row pairs per batch
            _vt_q = tid % _VT_CHUNKS
            _vt_p = tid // _VT_CHUNKS
            _vt_col = _vt_q * KV_PIECE

        def coop_load_v_global(tile_start):
            if const_expr(VT_PAIR):
                tile_start = fx.Int64(tile_start)
                vecs = []
                for b in range_constexpr(NUM_V_VECS // 2):
                    r0 = tile_start + fx.Int64(2) * (_vt_p + fx.Int64(b * _VT_PPB))
                    for dr in range_constexpr(2):
                        raw = _load_global_half_vec(v_buf_ptr, v_idx(r0 + fx.Int64(dr), _vt_col), KV_PIECE)
                        if const_expr(GENERIC_D):
                            raw = (_vt_col < fx.Int64(hd_v_rt)).select(raw, Vec.filled(KV_PIECE, 0.0, elem_dtype))
                        vecs.append(raw)
                return vecs
            return coop_load_kv_global(v_buf_ptr, v_idx, tile_start, hd_v_rt)

        def _store_v_pairs(vecs, base):
            _lo = fx.Int32(0x05040100)
            _hi = fx.Int32(0x07060302)
            for b in range_constexpr(NUM_V_VECS // 2):
                row0 = fx.Int64(2) * (_vt_p + fx.Int64(b * _VT_PPB))
                d0 = Vec(vecs[2 * b]).bitcast(fx.Int32)
                d1 = Vec(vecs[2 * b + 1]).bitcast(fx.Int32)
                for k in range_constexpr(KV_PIECE // 2):
                    a = fx.Int32(d0[k])
                    c = fx.Int32(d1[k])
                    for h in range_constexpr(2):
                        word = fx.Int32(fx.rocdl.perm_b32(c, a, _lo if h == 0 else _hi))
                        idx = base + (_vt_col + fx.Int64(2 * k + h)) * VT_STRIDE + row0
                        lds_store(idx, Vec.from_elements([word], fx.Int32).bitcast(elem_dtype))

        def coop_store_v_lds(vecs, buf_id=0, base=None):
            _b = v_buf_base(buf_id) if base is None else base
            if const_expr(VT_PAIR):
                _store_v_pairs(vecs, _b)
            elif const_expr(VT_LAYOUT):
                coop_store_kv_lds(vecs, _b, VT_STRIDE, _store_row_major=_store_transposed)
            else:
                coop_store_kv_lds(vecs, _b, V_STRIDE)

        q_row = q_start + wave_q_offset + lane16
        q_row_i32 = fx.Int32(q_row)

        q_in_bounds = q_row < seq_q_v
        # Q's loads are bounded by the rows the batch owns, not its length: a row past the
        # batch's length is still inside Q and its values are never stored (modification
        # 26). Dense or padded that is the launch's length; packed, the batch's slot, so
        # no load reaches the next sequence or past the last (modification 29); an empty
        # packed sequence's row 0 is the tensor's token 0 (modification 38).
        q_load_ok = q_row < fx.Int64(slot_q_i32)
        q_row_safe = fx.Int64(q_load_ok.select(q_row, fx.Int64(0)))

        # The mask, in the reference's terms (CpuFpReferenceSdpa isMasked): kv is
        # masked when kv > q + align + right_bound (the causal variant only) or
        # kv < q + align - left_bound (left_bound >= 0). align is the diagonal's
        # offset: 0 top-left, seq_len_kv - seq_len_q bottom-right. Computed here
        # from the lengths rather than passed in, so per-batch lengths can later
        # move the diagonal without another change to the argument list.
        seq_kv_i32 = seq_kv_b_i32
        align_i32 = fx.Int32(
            (fx.Int32(align_br) != fx.Int32(0)).select(
                seq_kv_i32 - seq_q_b_i32, fx.Int32(0)
            )
        )
        causal_offset_i32 = align_i32 + fx.Int32(right_bound)
        window_lo_i32 = fx.Int32(
            (fx.Int32(left_bound) >= fx.Int32(0)).select(
                align_i32 - fx.Int32(left_bound), fx.Int32(_NO_WINDOW)
            )
        )
        # Last kv column a query row of this lane may attend to.
        q_kv_limit_i32 = q_row_i32 + causal_offset_i32
        # First kv column it may attend to: a sliding window's lower edge. Far
        # below zero when there is no window, so it never masks.
        q_kv_first_i32 = q_row_i32 + window_lo_i32
        # The row attends to kv in [first, end): end is the kv tail, and for the
        # causal variant also one past its diagonal limit. Held as one unsigned
        # span so each score is masked by a single compare: kv - first wraps to
        # a huge unsigned value below the window, and lands at or past the span
        # beyond its end.
        if const_expr(CAUSAL):
            _q_kv_end_i32 = q_kv_limit_i32 + fx.Int32(1)
            q_kv_end_i32 = fx.Int32(
                (_q_kv_end_i32 < seq_kv_i32).select(_q_kv_end_i32, seq_kv_i32)
            )
        else:
            q_kv_end_i32 = seq_kv_i32
        # A row whose window starts past its end (top-left, seq_len_q > seq_len_kv
        # + left_bound) sees no key: its span is 0, not a wrapped difference that
        # would keep every key (modification 22).
        _q_kv_span_i32 = q_kv_end_i32 - q_kv_first_i32
        q_kv_span_u32 = fx.Uint32(
            (_q_kv_span_i32 > fx.Int32(0)).select(_q_kv_span_i32, fx.Int32(0))
        )

        # V's slice holds only the keys some live row of this block sees
        # (modification 36): [v_first, v_end), from the first row's window edge to
        # the last live row's diagonal (the key tail without the causal variant).
        # Every row's window is one interval sliding with the row, so that is their
        # union, and a key outside it is one no row of the block sees: V reads zero
        # there, and its P of 0 meets a 0 rather than NaN or infinity. An empty union
        # is an empty slice. All scalar: the index below shifts by v_first.
        _v_first_raw = fx.Int64(q_start) + fx.Int64(window_lo_i32)
        v_first = fx.Int64(
            (_v_first_raw > fx.Int64(0)).select(_v_first_raw, fx.Int64(0))
        )
        if const_expr(CAUSAL):
            _live_q_end = fx.Int64(
                (q_start + fx.Int64(BLOCK_M) < seq_q_v).select(
                    q_start + fx.Int64(BLOCK_M), seq_q_v
                )
            )
            _v_end_raw = _live_q_end + fx.Int64(causal_offset_i32)
            v_end = fx.Int64((_v_end_raw < seq_kv_v).select(_v_end_raw, seq_kv_v))
        else:
            v_end = seq_kv_v
        if const_expr(GENERIC_D):
            _v_width = fx.Int64(hd_v_rt)
        else:
            _v_width = fx.Int64(HEAD_DIM_V)
        _v_elems = (v_end - v_first - fx.Int64(1)) * v_ss + _v_width
        v_buf_ptr = _bounds_checked_buf_ptr(
            fx.add_offset(
                v_elem_ptr,
                fx.Int64(row_kv * v_sb + v_head_idx * v_sh + v_first * v_ss),
            ),
            fx.Int64((v_end > v_first).select(_v_elems, fx.Int64(0)))
            * fx.Int64(ELEM_BYTES),
        )

        # First KV column fully masked for this wave.
        wave_kv_limit_i32 = (
            fx.Int32(q_start + wave_q_offset + fx.Int64(ROWS_PER_WAVE))
            + causal_offset_i32
        )
        # A wave whose 16 rows all lie past seq_len_q -- 7 of 8 waves in a decode
        # step -- still takes part in the cooperative loads and barriers, but skips
        # the matrix work.
        wave_has_rows = (q_start + wave_q_offset) < seq_q_v

        # B operand of S^T = K @ Q^T: lane l carries query row l%16 and, on gfx11,
        # all 16 head-dim values of the K-step (lanes 16-31 duplicate lanes 0-15);
        # on gfx12, the 8 at 8*(l/16).
        c_zero_v16 = Vec.filled(16, 0.0, elem_dtype)

        def qk_col(offset):
            # Head-dim column `offset` of this wave's QK^T share.
            if const_expr(HD_PAIR):
                return qk_col_base + fx.Int64(offset)
            return fx.Int64(offset)

        def load_q_pack(ks):
            if const_expr(WMMA_V8):
                # gfx12: this lane's 8 head-dim values of the K-step, at 8*(l/16).
                col = qk_col(ks * K_STEP_QK) + klane * 8
                if const_expr(GENERIC_D):
                    col_ok = q_load_ok & (col < fx.Int64(hd_qk_rt))
                    safe = col_ok.select(col, fx.Int64(0))
                    raw = Vec(
                        _load_global_half_vec(q_elem_ptr, q_idx(q_row_safe, safe), 8)
                    )
                    return col_ok.select(raw, Vec.filled(8, 0.0, elem_dtype))
                raw = _load_global_half_vec(q_elem_ptr, q_idx(q_row_safe, col), 8)
                return q_load_ok.select(raw, Vec.filled(8, 0.0, elem_dtype))
            if const_expr(GENERIC_D):
                # Two 8-column halves, each wholly in or out (head_dim % 8 == 0);
                # an out half reads column 0 instead, so nothing reads past a row.
                halves = []
                for half in range_constexpr(2):
                    col = qk_col(ks * K_STEP_QK + half * 8)
                    col_ok = q_load_ok & (col < fx.Int64(hd_qk_rt))
                    safe = col_ok.select(col, fx.Int64(0))
                    raw = Vec(
                        _load_global_half_vec(q_elem_ptr, q_idx(q_row_safe, safe), 8)
                    )
                    halves.append(col_ok.select(raw, Vec.filled(8, 0.0, elem_dtype)))
                return Vec.from_elements(
                    [Vec(halves[0])[i] for i in range(8)]
                    + [Vec(halves[1])[i] for i in range(8)],
                    elem_dtype,
                )
            q_col = qk_col(ks * K_STEP_QK)
            raw = _load_global_half_vec(q_elem_ptr, q_idx(q_row_safe, q_col), 16)
            return q_load_ok.select(raw, c_zero_v16)

        # An f32 build (modification 34) multiplies 4 columns at a time (one 16-byte K read)
        # and reads its Q row 16 columns at a time, one group ahead, through a
        # bounds-checked buffer descriptor scoped to the rows the batch owns. The groups
        # are a loop of their own, so a group's address is formed in it: its four 16-byte
        # loads are one register plus immediate offsets, issued a group's worth of products
        # before they are used. Unrolled, the KV loop hoisted every group's address and held
        # them all, and each load waited out its latency. An 8-column half at or past the
        # runtime head_dim (a multiple of 8) is zeroed, as is a row past the batch's; the
        # group read ahead of the last is never used (the descriptor zeroes it past the
        # slice).
        F32_QCH = 4
        F32_QGROUP = 16
        if const_expr(F32):
            _q_slot = fx.Int64(slot_q_i32)
            _q_last = fx.Int64(
                (_q_slot > fx.Int64(0)).select(_q_slot - fx.Int64(1), fx.Int64(0))
            )
            _q_row_elems = (
                fx.Int64(hd_qk_rt) if const_expr(GENERIC_D) else fx.Int64(HEAD_DIM)
            )
            q_buf_ptr = _bounds_checked_buf_ptr(
                fx.add_offset(q_elem_ptr, fx.Int64(q_base)),
                (_q_last * q_ss + _q_row_elems) * fx.Int64(ELEM_BYTES),
            )
            q_row_off = q_row_safe * q_ss

        def load_q_f32(group):
            # As loaded: zeroed where it is used (zero_q_f32), so the load is not waited on
            # until then.
            col0 = fx.Int64(group) * fx.Int64(F32_QGROUP)
            values = []
            for piece in range_constexpr(F32_QGROUP // F32_QCH):
                raw = Vec(
                    _load_global_half_vec(
                        q_buf_ptr, q_row_off + col0 + fx.Int64(piece * F32_QCH), F32_QCH
                    )
                )
                for j in range_constexpr(F32_QCH):
                    values.append(fx.Float32(raw[j]))
            return values

        def zero_q_f32(group, values):
            col0 = fx.Int64(group) * fx.Int64(F32_QGROUP)
            out = []
            for half in range_constexpr(F32_QGROUP // 8):
                q_ok = q_load_ok
                if const_expr(GENERIC_D):
                    q_ok = q_ok & (col0 + fx.Int64(half * 8) < fx.Int64(hd_qk_rt))
                for j in range_constexpr(8):
                    out.append(fx.Float32(q_ok.select(values[half * 8 + j], c_zero_f)))
            return out

        if const_expr(F32):
            # This lane's first key of each score group: element r of accumulator a is key
            # 16a + 2r + klane on gfx11, 16a + r + 8*klane on gfx12 -- and its xor-16 peer's
            # the same with the other klane.
            if const_expr(WMMA_V8):
                f32_kv_own = klane * fx.Int64(8)
                f32_kv_peer = (fx.Int64(1) - klane) * fx.Int64(8)
            else:
                f32_kv_own = klane
                f32_kv_peer = fx.Int64(1) - klane

        def f32_key(acc, r):
            # Key of element r of accumulator acc, past the lane's own offset.
            return acc * 16 + (r if const_expr(WMMA_V8) else 2 * r)

        def qk_f32(k_base):
            """The scores this lane's WMMA accumulators would hold (modification 34): per
            score, a head_dim-long f32 FMA chain over the Q row and a K row in LDS. Q is
            read one 16-column group ahead."""
            k_lane = k_base + f32_kv_own * fx.Int64(K_STRIDE)
            init = [c_zero_f] * NUM_S_VALS + load_q_f32(0)
            group_results = init
            for group, carried in range(
                fx.Int64(0),
                fx.Int64(HEAD_DIM // F32_QGROUP),
                fx.Int64(1),
                init=init,
            ):
                scores = [carried[i] for i in range_constexpr(NUM_S_VALS)]
                group_i64 = fx.Int64(group)
                q_cur = zero_q_f32(
                    group_i64,
                    [carried[NUM_S_VALS + i] for i in range_constexpr(F32_QGROUP)],
                )
                q_ahead = load_q_f32(group_i64 + fx.Int64(1))
                k_group = k_lane + group_i64 * fx.Int64(F32_QGROUP)
                for sub in range_constexpr(F32_QGROUP // F32_QCH):
                    for acc in range_constexpr(NUM_S_ACCS):
                        for r in range_constexpr(8):
                            k_vec = Vec(
                                lds_load(
                                    k_group
                                    + fx.Int64(
                                        f32_key(acc, r) * K_STRIDE + sub * F32_QCH
                                    ),
                                    F32_QCH,
                                )
                            )
                            s_val = scores[acc * 8 + r]
                            for j in range_constexpr(F32_QCH):
                                s_val = fx.math.fma(
                                    k_vec[j], q_cur[sub * F32_QCH + j], s_val
                                )
                            scores[acc * 8 + r] = s_val
                        # Fenced per 8 keys: left to itself the scheduler issues every K
                        # read of the group at once and holds them past the register file.
                        fx.rocdl.sched_barrier(0)
                group_results = yield scores + q_ahead
            return [
                Vec.from_elements(
                    [group_results[acc * 8 + r] for r in range(8)], fx.Float32
                )
                for acc in range(NUM_S_ACCS)
            ]

        def pv_f32(o_in, probs, v_base):
            """O += P V for this lane's row (modification 34): its own probabilities and
            its xor-16 peer's, each times its key's V row in LDS, as f32 FMAs into O columns
            8*klane .. 8*klane + 7 of each 16-column chunk."""
            v_lane = v_base + dv_col_base + klane * fx.Int64(8)
            outs = [[Vec(o_in[dc])[j] for j in range(8)] for dc in range(O_CHUNKS)]
            for acc in range_constexpr(NUM_S_ACCS):
                for r in range_constexpr(8):
                    own = fx.Float32(probs[acc * 8 + r])
                    for p_val, kv_lane in (
                        (own, f32_kv_own),
                        (reduction_peer(own), f32_kv_peer),
                    ):
                        v_row = v_lane + (
                            kv_lane + fx.Int64(f32_key(acc, r))
                        ) * fx.Int64(V_STRIDE)
                        for dc in range_constexpr(O_CHUNKS):
                            v_vec = Vec(lds_load(v_row + fx.Int64(dc * D_CHUNK), 8))
                            for j in range_constexpr(8):
                                outs[dc][j] = fx.math.fma(v_vec[j], p_val, outs[dc][j])
                        # Fenced per key, as the QK reads.
                        fx.rocdl.sched_barrier(0)
            return [Vec.from_elements(o, fx.Float32) for o in outs]

        q_b_packs = []
        if const_expr(Q_RESIDENT):
            for ks in range_constexpr(K_STEPS_QK_WAVE):
                q_b_packs.append(load_q_pack(ks))

        c_neg_inf = fx.Float32(float("-inf"))
        c_zero_f = fx.Float32(0.0)
        c_one_f = fx.Float32(1.0)
        if const_expr(HAS_BIAS):
            # Scores are scaled (and biased) before the softmax, so the
            # exponent and the running max are in the scaled domain already.
            c_scale_f = fx.Float32(scale)
            c_sm_scale_log2e = fx.Float32(_LOG2E)
            bias_f32_ptr = fx.recast_iter(
                fx.PointerType.get(
                    (elem_dtype if BIAS_Q else fx.Float32).ir_type, BIAS.address_space
                ),
                BIAS,
            )
            # One (batch, head) slice of the broadcast bias; a size-1 axis has
            # stride 0. Reads past it -- the kv tail -- come back as zero.
            _bias_slice_elems = (
                (seq_q_max - fx.Int64(1)) * bias_sq
                + (seq_kv_max - fx.Int64(1)) * bias_skv
                + fx.Int64(1)
            )
            bias_buf_ptr = _bounds_checked_buf_ptr(
                fx.add_offset(
                    bias_f32_ptr, fx.Int64(batch_idx * bias_sb + head_idx * bias_sh)
                ),
                fx.Int64(_bias_slice_elems) * fx.Int64(2 if BIAS_Q else 4),
            )
            bias_skv_i32 = fx.Int32(bias_skv)
            bias_row_i32 = fx.Int32(q_row_safe * bias_sq)
        else:
            c_sm_scale_log2e = fx.Float32(scale) * fx.Float32(_LOG2E)
        c_zero_v8f32 = Vec.filled(8, 0.0, fx.Float32)
        width_i32 = fx.Int32(WARP_SIZE)
        shuf_16_i32 = fx.Int32(16)
        klane_is_zero = klane == fx.Int64(0)

        def reduction_peer(v_f32):
            return fx.Float32(v_f32).shuffle_xor(shuf_16_i32, width_i32)

        if const_expr(CAUSAL):
            _q_end_lim = q_start + BLOCK_M + fx.Int64(causal_offset_i32)
            kv_upper = fx.Int64((_q_end_lim < seq_kv_v).select(_q_end_lim, seq_kv_v))
        else:
            kv_upper = seq_kv_v

        # Tiles wholly below the window's lower edge for every row of this block
        # hold nothing any row attends to; start the loop at the first tile that
        # can. Without a window window_lo_i32 is far negative and this is 0.
        _kv_lo_raw = fx.Int64(q_start) + fx.Int64(window_lo_i32)
        _kv_lo_pos = fx.Int64(
            (_kv_lo_raw > fx.Int64(0)).select(_kv_lo_raw, fx.Int64(0))
        )
        kv_lower = (_kv_lo_pos // BLOCK_N_OUT) * BLOCK_N_OUT

        if const_expr(HAS_DROPOUT):
            # This (batch, query head) plane's first counter and the counters per row
            # (modification 27): the launch's lengths, not the batch's, as AOTriton's
            # Max_seqlen_q/k, so dense, padded and packed storage share one mask.
            _ph_seed = load_u64_or_zero(DROPOUT_SEED)
            _ph_offset = fx.Int64(dropout_offset2) + load_u64_or_zero(DROPOUT_OFFSET1)
            _ph_base, _ph_stride = PHILOX.grid_plane(
                _ph_offset,
                batch_idx * num_heads_v + head_idx,
                seq_len_q,
                seq_len_kv,
            )
            _ph_threshold = fx.Int32(idropout_p)
        # A query tile wholly past this batch's length runs no KV iteration
        # (modification 26); its rows are out of bounds, so nothing is stored.
        kv_upper = fx.Int64((q_start < seq_q_v).select(kv_upper, kv_lower))

        # Non-causal carries prefetched V across iterations; causal avoids the
        # extra VGPR lifetime and loads V in the current iteration.
        PREFETCH_V_ACROSS_ITERS = not CAUSAL and (ONE_BARRIER or _os.environ.get("FA_NO_PREFETCH_V", "0") != "1")

        if const_expr(PREFETCH_V_ACROSS_ITERS):
            _v_vecs_init = coop_load_v_global(kv_lower)
        # KDEV candidate 4: carry K across iterations too (issued one tile ahead, right after this tile's K reaches
        # LDS), so its global-memory latency hides under QK^T, softmax and PV instead of stalling the loop top.
        # The next K tile held in registers across the iteration does not fit beside a head-dim pair's or a
        # generic (runtime head_dim) object's state: 4-38 VGPRs spill there, so those keep the in-loop load.
        PREFETCH_K_ACROSS_ITERS = (_os.environ.get("FA_PREFETCH_K", "0") == "1" and not HAS_BIAS
                                   and not HD_PAIR
                                   and (not GENERIC_D or _os.environ.get("FA_PREFETCH_K_GENERIC", "0") == "1"))
        if const_expr(PREFETCH_K_ACROSS_ITERS):
            _k_vecs_init = coop_load_kv_global(k_buf_ptr, k_idx, kv_lower, hd_qk_rt)

        init_args = [c_neg_inf, c_zero_f]
        for _ in range_constexpr(O_CHUNKS):
            init_args.append(c_zero_v8f32)
        if const_expr(PREFETCH_V_ACROSS_ITERS):
            for vi in range_constexpr(NUM_V_VECS):
                init_args.append(_v_vecs_init[vi])
        _K_ARG0 = 2 + O_CHUNKS + (NUM_V_VECS if PREFETCH_V_ACROSS_ITERS else 0)
        if const_expr(PREFETCH_K_ACROSS_ITERS):
            for ki in range_constexpr(NUM_V_VECS):
                init_args.append(_k_vecs_init[ki])

        loop_results = init_args
        for kv_block_start, inner_iter_args in range(
            kv_lower, kv_upper, fx.Int64(BLOCK_N_OUT), init=init_args
        ):
            m_running = inner_iter_args[0]
            l_running = inner_iter_args[1]
            o_accs = [inner_iter_args[2 + i] for i in range_constexpr(O_CHUNKS)]
            if const_expr(PREFETCH_V_ACROSS_ITERS):
                _v_vecs_tile = [
                    inner_iter_args[2 + O_CHUNKS + b]
                    for b in range_constexpr(NUM_V_VECS)
                ]

            if const_expr(ONE_BARRIER):
                assert PREFETCH_K_ACROSS_ITERS and PREFETCH_V_ACROSS_ITERS
                _sh = BLOCK_N_OUT.bit_length() - 1
                assert (1 << _sh) == BLOCK_N_OUT
                _par = ((fx.Int64(kv_block_start) - fx.Int64(kv_lower)) >> fx.Int64(_sh)) & fx.Int64(1)
                _k_vecs_tile = [inner_iter_args[_K_ARG0 + b] for b in range_constexpr(NUM_V_VECS)]
                _v_base_cur = fx.Int64(LDS_V_BASE) + _par * fx.Int64(LDS_V_TILE_SIZE)
                coop_store_kv_lds(_k_vecs_tile, k_buf_base(_par), K_STRIDE)
                coop_store_v_lds(_v_vecs_tile, base=_v_base_cur)
                _kbar()
                _next_start = fx.Int64(kv_block_start) + fx.Int64(BLOCK_N_OUT)
                _k_vecs_next = coop_load_kv_global(k_buf_ptr, k_idx, _next_start, hd_qk_rt)
                _v_vecs_next = coop_load_v_global(_next_start)
                k_base = k_buf_base(_par)
            elif const_expr(PREFETCH_K_ACROSS_ITERS):
                _k_vecs_tile = [inner_iter_args[_K_ARG0 + b] for b in range_constexpr(NUM_V_VECS)]
                coop_store_kv_lds(_k_vecs_tile, k_buf_base(0), K_STRIDE)
                _kbar()
                _k_vecs_next = coop_load_kv_global(
                    k_buf_ptr, k_idx, fx.Int64(kv_block_start) + fx.Int64(BLOCK_N_OUT), hd_qk_rt
                )
                k_base = k_buf_base(0)
            else:
                coop_load_k(kv_block_start, 0)
                _kbar()
                k_base = k_buf_base(0)

            if const_expr(not PREFETCH_V_ACROSS_ITERS):
                # Overlap the current V load with GEMM1 and softmax.
                _v_vecs_tile = coop_load_v_global(kv_block_start)

            if const_expr(CAUSAL):
                wave_needs_kv_tile = wave_has_rows & (
                    fx.Int32(kv_block_start) < wave_kv_limit_i32
                )
            else:
                wave_needs_kv_tile = wave_has_rows

            # S^T = K @ Q^T. A operand: lane l carries kv row l%16 of the
            # sub-tile, all 16 head-dim values of the K-step.
            s_accs = [c_zero_v8f32 for _ in range(NUM_S_ACCS)]

            if const_expr(HAS_BIAS):
                # Issued before the QK product so its latency hides behind it.
                # Element (st, r) is kv = kv_start + 16 st + 2 r + klane.
                _bias_tile_i32 = (
                    bias_row_i32
                    + (fx.Int32(kv_block_start) + fx.Int32(klane)) * bias_skv_i32
                )
                if const_expr(WMMA_V8):
                    # gfx12: element (st, r) is kv = kv_start + 16 st + r + 8 klane.
                    _bias_tile_i32 = (
                        bias_row_i32
                        + (fx.Int32(kv_block_start) + fx.Int32(klane) * fx.Int32(8))
                        * bias_skv_i32
                    )
                bias_vals = []
                for st in range_constexpr(NUM_S_ACCS):
                    for r in range_constexpr(8):
                        _kv = st * 16 + (r if const_expr(WMMA_V8) else 2 * r)
                        _off = _bias_tile_i32 + fx.Int32(_kv) * bias_skv_i32
                        _bv = fx.ptr_load(bias_buf_ptr + _off)
                        bias_vals.append(
                            _bv.to(fx.Float32) if const_expr(BIAS_Q) else _bv
                        )

            if wave_needs_kv_tile:
                if const_expr(F32):
                    s_accs = qk_f32(k_base)
                else:
                    if const_expr(not Q_RESIDENT):
                        q_next = load_q_pack(0)
                    for ks in range_constexpr(K_STEPS_QK_WAVE):
                        k_col = qk_col(ks * K_STEP_QK)
                        if const_expr(Q_RESIDENT):
                            q_pack = q_b_packs[ks]
                        else:
                            # One step ahead, and fenced: left to itself the
                            # scheduler issues all of Q's loads at once and holds
                            # them, which is the register cost this path avoids.
                            q_pack = q_next
                            if const_expr(ks + 1 < K_STEPS_QK_WAVE):
                                q_next = load_q_pack(ks + 1)

                        for st_idx in range_constexpr(N_SUB_TILES):
                            st_base_row = st_idx * K_SUB_N

                            k_row_a = lane16 + fx.Int64(st_base_row)
                            k_row_b = lane16 + fx.Int64(st_base_row + 16)
                            if const_expr(WMMA_V8):
                                k_col_l = k_col + klane * 8
                                k_pack_a = Vec(
                                    lds_load(k_base + k_row_a * K_STRIDE + k_col_l, 8)
                                )
                                k_pack_b = Vec(
                                    lds_load(k_base + k_row_b * K_STRIDE + k_col_l, 8)
                                )
                            else:
                                k_lds_a = k_base + k_row_a * K_STRIDE + k_col
                                k_pack_a = Vec(lds_load(k_lds_a, 16))

                                k_lds_b = k_base + k_row_b * K_STRIDE + k_col
                                k_pack_b = Vec(lds_load(k_lds_b, 16))

                            acc_idx_a = st_idx * 2
                            acc_idx_b = st_idx * 2 + 1
                            s_accs[acc_idx_a] = wmma_acc(
                                k_pack_a, q_pack, s_accs[acc_idx_a]
                            )
                            s_accs[acc_idx_b] = wmma_acc(
                                k_pack_b, q_pack, s_accs[acc_idx_b]
                            )
                        if const_expr(not Q_RESIDENT):
                            fx.rocdl.sched_barrier(0)

            if const_expr(HD_PAIR):
                # Publish this wave's partial scores, then stage V: the barrier
                # that publishes V also publishes them, and the partner's are
                # added in after it. Unconditional: a wave without the tile
                # publishes zeros, and its partner shares its rows, so skips it too.
                def _xs_index(wave, piece):
                    return (
                        wave * fx.Int64(NUM_S_ACCS * 2) + fx.Int64(piece)
                    ) * fx.Int64(WARP_SIZE * 4) + lane * fx.Int64(4)

                for st in range_constexpr(NUM_S_ACCS):
                    for h in range_constexpr(2):
                        piece = Vec.from_elements(
                            [Vec(s_accs[st])[h * 4 + j] for j in range(4)], fx.Float32
                        )
                        fx.make_view(
                            lds_xs + fx.Int32(_xs_index(wave_id, st * 2 + h)),
                            fx.make_layout(4, 1),
                        ).store(piece)
                coop_store_v_lds(_v_vecs_tile, 0)
                _kbar()
                partner = wave_id + fx.Int64(1) - pair_idx * fx.Int64(2)
                for st in range_constexpr(NUM_S_ACCS):
                    halves = []
                    for h in range_constexpr(2):
                        halves.append(
                            Vec(
                                fx.make_view(
                                    lds_xs + fx.Int32(_xs_index(partner, st * 2 + h)),
                                    fx.make_layout(4, 1),
                                ).load()
                            )
                        )
                    peer_s = Vec.from_elements(
                        [halves[j // 4][j % 4] for j in range(8)], fx.Float32
                    )
                    s_accs[st] = Vec(s_accs[st]) + peer_s

            # Element r of accumulator a holds kv = kv_start + 16a + 2r + klane
            # (gfx12: + r + 8*klane) for this lane's query row. Mask the kv tail and, when causal, the
            # columns past this row's limit. Unconditional: a select per score
            # is cheap beside the WMMA work, and it keeps the scores out of a
            # data-dependent region.
            # Offset of this lane's first score from the row's first attendable
            # column; each score adds only a constant to it.
            if const_expr(WMMA_V8):
                # gfx12: element r holds kv = kv_start + 16a + r + 8*klane.
                kv_rel_base_i32 = (
                    fx.Int32(kv_block_start)
                    + fx.Int32(klane) * fx.Int32(8)
                    - q_kv_first_i32
                )
            else:
                kv_rel_base_i32 = (
                    fx.Int32(kv_block_start) + fx.Int32(klane) - q_kv_first_i32
                )
            def _scores(masked):
                out = []
                for st in range_constexpr(NUM_S_ACCS):
                    for r in range_constexpr(8):
                        s_val = Vec(s_accs[st])[r]
                        if const_expr(HAS_BIAS):
                            s_val = fx.math.fma(s_val, c_scale_f, bias_vals[st * 8 + r])
                        if const_expr(masked):
                            _kv = st * 16 + (r if const_expr(WMMA_V8) else 2 * r)
                            kv_rel_u32 = fx.Uint32(kv_rel_base_i32 + fx.Int32(_kv))
                            s_val = (kv_rel_u32 < q_kv_span_u32).select(s_val, c_neg_inf)
                        out.append(fx.Float32(s_val))
                return out

            if const_expr(FULL_TILE_FAST and not HAS_DROPOUT):
                # KDEV candidate 3: a tile in which every lane's whole score range lies inside its row's attendable
                # span needs no per-score mask; branch on it wave-uniformly (ballot), masked path otherwise.
                from flydsl._mlir.dialects import scf as _scf  # noqa: PLC0415

                _kv_last = (NUM_S_ACCS - 1) * 16 + (7 if const_expr(WMMA_V8) else 14)
                _lane_full = (fx.Uint32(kv_rel_base_i32) < q_kv_span_u32) & (
                    fx.Uint32(kv_rel_base_i32 + fx.Int32(_kv_last)) < q_kv_span_u32
                )
                _not_full = fx.rocdl.ballot(T.i32, ~_lane_full)
                _need_mask = fx.Int32(_not_full) != fx.Int32(0)
                _sif = _scf.IfOp(fx.as_ir_value(_need_mask), results_=[T.f32] * NUM_S_VALS, has_else=True)
                with ir.InsertionPoint(_sif.then_block):
                    _scf.YieldOp([fx.as_ir_value(v) for v in _scores(True)])
                with ir.InsertionPoint(_sif.else_block):
                    _scf.YieldOp([fx.as_ir_value(v) for v in _scores(False)])
                s_raw = [fx.Float32(v) for v in _sif.results]
            else:
                s_raw = _scores(True)

            if const_expr(ROWMAX_NUM):
                # KDEV candidate 7: arith.maximumf (NaN-propagating) lowers to v_max + v_cmp_o + v_cndmask per
                # element in a serial chain. maxnumf is one v_max (v_max3 after combining), and a pairwise tree
                # removes the 16-deep dependency chain. NaN still reaches O: a NaN score gives exp2(NaN) = NaN in P,
                # in the row sum, and in P*V.
                from flydsl._mlir.dialects import arith as _arith  # noqa: PLC0415

                def _mx(a, b):
                    return fx.Float32(_arith.maxnumf(fx.as_ir_value(fx.Float32(a)), fx.as_ir_value(fx.Float32(b))))

                # Recursive halving (trace-time only; a Python while/if here would be traced as scf control flow).
                def _tree(v):
                    return v[0] if len(v) == 1 else _mx(_tree(v[: len(v) // 2]), _tree(v[len(v) // 2 :]))

                local_max = _tree(list(s_raw))
                peer_max = reduction_peer(local_max)
                row_max = _mx(local_max, peer_max)
                m_new_raw = _mx(m_running, row_max)
            else:
                local_max = s_raw[0]
                for r in range_constexpr(NUM_S_VALS - 1):
                    local_max = _fmax(local_max, s_raw[r + 1])
                peer_max = reduction_peer(local_max)
                row_max = _fmax(local_max, peer_max)
                m_new_raw = _fmax(m_running, row_max)

            # A row with every column so far masked has m = -inf; keep its
            # exponents finite so it contributes zeros rather than NaNs.
            if const_expr(LAZY_RESCALE_T > 0.0):
                # KDEV candidate 10 (rocKE/FA3 lazy rescale): keep the stale reference max unless some lane's max
                # grew by more than LAZY_RESCALE_T in the exponent's log2 domain; then every lane takes its true
                # max (exact rescale). P stays <= 2^T (256 at T = 8), safe for the 16-bit cast; O / l is exact
                # either way. A lane at -inf with a finite new max gives inf > T, so it always updates.
                _grow = _fmul(_fsub(m_new_raw, m_running), c_sm_scale_log2e)
                _need = fx.rocdl.ballot(T.i32, fx.Float32(_grow) > fx.Float32(LAZY_RESCALE_T))
                _upd = fx.Int32(_need) != fx.Int32(0)
                m_new_raw = _upd.select(fx.Float32(m_new_raw), fx.Float32(m_running))
            m_safe = (m_new_raw == c_neg_inf).select(c_zero_f, m_new_raw)

            diff_m_raw = _fsub(m_running, m_safe)
            diff_m_scaled = _fmul(diff_m_raw, c_sm_scale_log2e)
            corr = fx.Float32(
                fx.rocdl.exp2(fx.Float32.ir_type, fx.Float32(diff_m_scaled).ir_value())
            )

            p_vals = []
            local_sum = c_zero_f
            for r in range_constexpr(NUM_S_VALS):
                # The difference first, (s - m) * scale * log2(e). A bias object took it
                # so (modification 22): a row the bias masks near -FLT_MAX has a max whose
                # product with log2(e) overflows. Every object does now (modification
                # 35): the fused fma(s, c, -fl(c * m)) leaves the rounding error of c * m
                # in every exponent, about 2,000 at raw scores near 3e11 (bf16 inputs of
                # 133,120), where exp2 overflowed and O came out NaN; s - m is 0 at the
                # max.
                diff = _fmul(_fsub(s_raw[r], m_safe), c_sm_scale_log2e)
                p = fx.Float32(
                    fx.rocdl.exp2(fx.Float32.ir_type, fx.Float32(diff).ir_value())
                )
                p_vals.append(p)
                local_sum = _fadd(local_sum, p)

            peer_sum = reduction_peer(local_sum)
            tile_sum = _fadd(local_sum, peer_sum)
            l_corr = _fmul(corr, l_running)
            l_new = _fadd(l_corr, tile_sum)

            if const_expr(HAS_DROPOUT):
                # After the row sum, before P is packed: the sum and the LSE stay undropped
                # (modification 27). Element (st, r) is key kv_start + 16 st + 2 r + klane on
                # gfx11, kv_start + 16 st + r + 8 klane on gfx12.
                for st in range_constexpr(NUM_S_ACCS):
                    _kb = fx.Int64(kv_block_start) + fx.Int64(st * 16)
                    # The 8 consecutive keys of this lane's half of the 16: klane 0 the first,
                    # klane 1 the second (on gfx12 these are the lane's own 8).
                    _first = PHILOX.grid_offset(
                        _ph_base, _ph_stride, q_row, _kb + klane * fx.Int64(8)
                    )
                    _words = PHILOX.u32(_ph_seed, _first) + PHILOX.u32(
                        _ph_seed, _first + fx.Int64(1)
                    )
                    _keep_half = [fx.Int32(w) > _ph_threshold for w in _words]
                    if const_expr(WMMA_V8):
                        _keeps = _keep_half
                    else:
                        _own = fx.Int32(0)
                        for k in range_constexpr(8):
                            _own = _own | fx.Int32(
                                _keep_half[k].select(fx.Int32(1 << k), fx.Int32(0))
                            )
                        _peer = fx.Int32(_own).shuffle_xor(shuf_16_i32, width_i32)
                        # klane 0 holds keys 0, 2, .., 14 of the 16: bits 0, 2, 4, 6 of its
                        # own half, then of its peer's; klane 1 the odd keys, peer first.
                        _lo = fx.Int32(klane_is_zero.select(_own, _peer))
                        _hi = fx.Int32(klane_is_zero.select(_peer, _own))
                        _bit0 = fx.Int32(klane)
                        _keeps = []
                        for r in range_constexpr(8):
                            _src = _lo if const_expr(r < 4) else _hi
                            _pos = fx.Int32(2 * (r % 4)) + _bit0
                            _keeps.append(((_src >> _pos) & fx.Int32(1)) != fx.Int32(0))
                    for r in range_constexpr(8):
                        _i = st * 8 + r
                        p_vals[_i] = fx.Float32(
                            _keeps[r].select(fx.Float32(p_vals[_i]), c_zero_f)
                        )

            corr_vec = Vec.from_elements([corr], fx.Float32).broadcast_to(8)
            if const_expr(SKIP_RESCALE):
                # KDEV candidate 2: when no lane's row max moved (corr == exp2(0) == 1 exactly for every
                # lane), skip the O_CHUNKS x 8 rescale multiplies with a wave-uniform branch. Bit-identical.
                from flydsl._mlir.dialects import scf as _scf  # noqa: PLC0415

                _changed = fx.Float32(corr) != c_one_f
                _mask = fx.rocdl.ballot(T.i32, _changed)
                _any = fx.Int32(_mask) != fx.Int32(0)
                _if = _scf.IfOp(fx.as_ir_value(_any), results_=[acc.type for acc in o_accs], has_else=True)
                with ir.InsertionPoint(_if.then_block):
                    _scf.YieldOp([fx.as_ir_value(_fmul(o_accs[dc], corr_vec)) for dc in range(O_CHUNKS)])
                with ir.InsertionPoint(_if.else_block):
                    _scf.YieldOp([fx.as_ir_value(o_accs[dc]) for dc in range(O_CHUNKS)])
                o_accs = [Vec(r) for r in _if.results]
            else:
                for dc in range_constexpr(O_CHUNKS):
                    o_accs[dc] = _fmul(o_accs[dc], corr_vec)

            if const_expr(not HD_PAIR and not ONE_BARRIER):
                coop_store_v_lds(_v_vecs_tile, 0)
                _kbar()

            if const_expr(not F32):
                # B operand of O^T += V^T @ P^T: lane l needs query row l%16 and, on
                # gfx11, all 16 kv values of the step. It holds the even (klane 0) or
                # odd (klane 1) half; its xor-16 peer holds the other. On gfx12 it needs
                # the 8 it holds.
                p_packs_all = []
                for st_idx in range_constexpr(N_SUB_TILES):
                    p_packs_st = []
                    for pks in range_constexpr(PV_K_STEPS):
                        acc_idx = st_idx * 2 + pks
                        p_base = acc_idx * 8
                        own = [p_vals[p_base + j] for j in range(8)]
                        if const_expr(WMMA_V8):
                            # gfx12: the lane's 8 kv values are its operand as they are.
                            p_packs_st.append(to_elem_vec(own))
                        elif const_expr(P_PACK_EXCHANGE):
                            # KDEV candidate 1: round only this lane's 8 values, exchange the 4
                            # packed dwords with the xor-16 peer (half the permlanes, half the
                            # conversions), then interleave. Bit-identical to the path below.
                            own_d = to_elem_vec(own).bitcast(fx.Int32)
                            _m16 = fx.Int32(0xFFFF)
                            _mhi = fx.Int32(0xFFFF0000)
                            _s16 = fx.Int32(16)
                            dwords = []
                            if const_expr(P_PERM):
                                # KDEV candidate 8: one v_perm_b32 per output dword with a per-lane selector
                                # (klane picks which half comes first) replaces 2 selects + and_or + shift.
                                # perm(hi=peer, lo=own): bytes 0-3 own, 4-7 peer.
                                _sel_lo = klane_is_zero.select(fx.Int32(0x05040100), fx.Int32(0x01000504))
                                _sel_hi = klane_is_zero.select(fx.Int32(0x07060302), fx.Int32(0x03020706))
                            for j in range_constexpr(4):
                                o_d = fx.Int32(own_d[j])
                                p_d = fx.Float32(o_d.bitcast(fx.Float32)).shuffle_xor(
                                    shuf_16_i32, width_i32
                                ).bitcast(fx.Int32)
                                if const_expr(P_PERM):
                                    dwords.append(fx.Int32(fx.rocdl.perm_b32(p_d, o_d, _sel_lo)))
                                    dwords.append(fx.Int32(fx.rocdl.perm_b32(p_d, o_d, _sel_hi)))
                                else:
                                    a_d = klane_is_zero.select(o_d, p_d)
                                    b_d = klane_is_zero.select(p_d, o_d)
                                    dwords.append((a_d & _m16) | (b_d << _s16))
                                    dwords.append(a_d.shrui(_s16) | (b_d & _mhi))
                            p_packs_st.append(
                                Vec.from_elements(dwords, fx.Int32).bitcast(elem_dtype)
                            )
                        else:
                            peer = [reduction_peer(own[j]) for j in range(8)]
                            full = []
                            for j in range_constexpr(8):
                                full.append(klane_is_zero.select(own[j], peer[j]))
                                full.append(klane_is_zero.select(peer[j], own[j]))
                            p_packs_st.append(to_elem_vec(full))
                    p_packs_all.append(p_packs_st)

            v_base = _v_base_cur if const_expr(ONE_BARRIER) else v_buf_base(0)

            # A operand: lane l carries head-dim row dc*16 + l%16 and all 16 kv
            # values of the step, read transposed out of the row-major V tile.
            def _load_v_rowmajor(st_kv_base_val, pks_val, dc_val, v_base=v_base):
                d_pos = dv_col_base + fx.Int64(dc_val * D_CHUNK) + lane16
                v_elems = []
                if const_expr(WMMA_V8):
                    # gfx12: this lane's 8 kv values of the step, at 8*(l/16).
                    for k_sub in range_constexpr(8):
                        kv_row = (
                            fx.Int64(st_kv_base_val + pks_val * PV_K_STEP + k_sub)
                            + klane * 8
                        )
                        v_lds_idx = v_base + kv_row * V_STRIDE + d_pos
                        v_elems.append(fx.ptr_load(lds_kv + fx.Int32(v_lds_idx)))
                    return Vec.from_elements(v_elems, elem_dtype)
                if const_expr(VT_LAYOUT):
                    kv0 = fx.Int64(st_kv_base_val + pks_val * PV_K_STEP)
                    return Vec(lds_load(v_base + d_pos * VT_STRIDE + kv0, 16))
                for k_sub in range_constexpr(16):
                    kv_row = fx.Int64(st_kv_base_val + pks_val * PV_K_STEP + k_sub)
                    v_lds_idx = v_base + kv_row * V_STRIDE + d_pos
                    v_elems.append(fx.ptr_load(lds_kv + fx.Int32(v_lds_idx)))
                return Vec.from_elements(v_elems, elem_dtype)

            if wave_needs_kv_tile:
                if const_expr(F32):
                    o_accs = pv_f32(o_accs, p_vals, v_base)
                else:
                    o_tmp = list(o_accs)

                    cur_v_packs = []
                    for st_idx in range_constexpr(N_SUB_TILES):
                        cur_v_packs.append(_load_v_rowmajor(st_idx * K_SUB_N, 0, 0))

                    for pks in range_constexpr(PV_K_STEPS):
                        for dc in range_constexpr(O_CHUNKS):
                            next_dc = dc + 1
                            next_pks = pks
                            if const_expr(next_dc >= O_CHUNKS):
                                next_dc = 0
                                next_pks = pks + 1
                            has_next = const_expr(next_pks < PV_K_STEPS)

                            next_v_packs = []
                            if const_expr(has_next):
                                for st_idx in range_constexpr(N_SUB_TILES):
                                    next_v_packs.append(
                                        _load_v_rowmajor(
                                            st_idx * K_SUB_N, next_pks, next_dc
                                        )
                                    )

                            for st_idx in range_constexpr(N_SUB_TILES):
                                o_tmp[dc] = wmma_acc(
                                    cur_v_packs[st_idx],
                                    p_packs_all[st_idx][pks],
                                    o_tmp[dc],
                                )

                            if const_expr(has_next):
                                cur_v_packs = next_v_packs

                    o_accs = o_tmp

            m_running = m_new_raw
            l_running = l_new

            if const_expr(ONE_BARRIER):
                _v_vecs_tile = _v_vecs_next
            elif const_expr(PREFETCH_V_ACROSS_ITERS):
                next_kv_start = fx.Int64(kv_block_start) + fx.Int64(BLOCK_N_OUT)
                _v_vecs_tile = coop_load_v_global(next_kv_start)

            _yield_args = [m_running, l_running] + o_accs
            if const_expr(PREFETCH_V_ACROSS_ITERS):
                for vi in range_constexpr(NUM_V_VECS):
                    _yield_args.append(_v_vecs_tile[vi])
            if const_expr(PREFETCH_K_ACROSS_ITERS):
                for ki in range_constexpr(NUM_V_VECS):
                    _yield_args.append(_k_vecs_next[ki])
            loop_results = yield _yield_args

        m_final = loop_results[0]
        l_final = loop_results[1]
        o_finals = [loop_results[2 + dc] for dc in range_constexpr(O_CHUNKS)]

        # A row no key reaches -- possible with a window, or bottom-right causal
        # with more queries than keys -- has l = 0. Its output is zero and its LSE
        # -inf, as the reference defines them, rather than 0 * inf. Unordered, so a
        # NaN sum is not keyless: O and the LSE stay NaN, as PyTorch's logsumexp
        # (modification 24).
        row_has_keys = l_final != c_zero_f
        if const_expr(HAS_SINK):
            # The max in natural-log units: unscaled without a bias, scaled with one.
            m_natural = (
                fx.Float32(m_final)
                if const_expr(HAS_BIAS)
                else fx.Float32(scale) * fx.Float32(m_final)
            )
            # The sink joins the sum as one more key with no value, against the
            # larger of it and the row's max; a row with no keys keeps only it.
            # In f32 or a 16-bit dtype (modifications 31, 33).
            sink_val = load_sink_logit(SINK, sink_stride, head_idx, elem_dtype)
            # A sink of -inf on a row with no keys: m_top floored at -FLT_MAX so the
            # sink's term is exp(-inf) = 0 rather than exp(-inf - -inf) = NaN; then
            # l_total is 0, O is 0 and the LSE -inf (modification 23).
            m_top = row_has_keys.select(
                _fmax(m_natural, sink_val),
                _fmax(sink_val, fx.Float32(-3.4028234663852886e38)),
            )
            keep = row_has_keys.select(fx.math.exp(m_natural - m_top), c_zero_f)
            l_total = l_final * keep + fx.math.exp(sink_val - m_top)
            inv_l = (l_total != c_zero_f).select(keep / l_total, c_zero_f)
            lse_val = m_top + fx.math.log(l_total)
        else:
            inv_l = row_has_keys.select(c_one_f / l_final, c_zero_f)
        if const_expr(HAS_DROPOUT):
            # 1 / (1 - p) folds into 1 / l; l itself stays the undropped sum.
            inv_l = fx.Float32(inv_l) * fx.Float32(dropout_scale)
        inv_l_vec = Vec.from_elements([inv_l], fx.Float32).broadcast_to(8)

        # Element r of an O accumulator is head-dim row 2r + klane on gfx11. Trade
        # with the xor-16 peer so lane klane writes rows [8*klane, 8*klane + 8),
        # which is where gfx12 has them already.
        o_rows = []
        for dc in range_constexpr(O_CHUNKS):
            o_norm = Vec(_fmul(o_finals[dc], inv_l_vec))
            own = [o_norm[r] for r in range(8)]
            if const_expr(WMMA_V8 or F32):
                # gfx12, and an f32 build on either (modification 34): element r is
                # head-dim row r + 8*klane already.
                o_rows.append(own)
            else:
                peer = [reduction_peer(own[r]) for r in range(8)]
                rows = []
                for j in range_constexpr(8):
                    if const_expr(j % 2 == 0):
                        lo_src, hi_src = own, peer
                    else:
                        lo_src, hi_src = peer, own
                    # klane 0 -> row j = 2*(j//2) + j%2; klane 1 -> row 8 + j.
                    rows.append(
                        klane_is_zero.select(lo_src[j // 2], hi_src[4 + j // 2])
                    )
                o_rows.append(rows)

        # Natural-log log-sum-exp of the scaled scores, [B, H, Sq, 1] f32: the
        # running max is unscaled, and l is a sum of exp((s - m) * scale). A sink
        # object computed it above, with inv_l.
        if const_expr(not HAS_SINK):
            lse_val = row_has_keys.select(
                (
                    fx.Float32(m_final)
                    if const_expr(HAS_BIAS)
                    else fx.Float32(scale) * fx.Float32(m_final)
                )
                + fx.math.log(l_final),
                c_neg_inf,
            )
        write_lse = q_in_bounds & ((fx.Int32(flags) & fx.Int32(1)) != fx.Int32(0))
        # Modification 28: a padded row (past the batch's query length, inside the
        # launch's) is written as O = 0 and LSE = -inf when bit 2 of flags says so.
        pad_row = (
            (q_row >= seq_q_v)
            & q_load_ok
            & ((fx.Int32(flags) & fx.Int32(4)) != fx.Int32(0))
        )

        if q_in_bounds:
            for dc in range_constexpr(O_CHUNKS):
                o_trunc = Vec.from_elements(o_rows[dc], fx.Float32)
                if const_expr(not F32):
                    o_trunc = o_trunc.to(elem_dtype)
                d_col = dv_col_base + fx.Int64(dc * D_CHUNK) + klane * 8
                if const_expr(GENERIC_D):
                    if d_col < fx.Int64(hd_v_rt):
                        _store_global_half(o_elem_ptr, o_idx(q_row, d_col), o_trunc)
                else:
                    _store_global_half(o_elem_ptr, o_idx(q_row, d_col), o_trunc)

        if pad_row:
            o_zero = Vec.filled(8, 0.0, elem_dtype)
            for dc in range_constexpr(O_CHUNKS):
                d_col = dv_col_base + fx.Int64(dc * D_CHUNK) + klane * 8
                if const_expr(GENERIC_D):
                    if d_col < fx.Int64(hd_v_rt):
                        _store_global_half(o_elem_ptr, o_idx(q_row, d_col), o_zero)
                else:
                    _store_global_half(o_elem_ptr, o_idx(q_row, d_col), o_zero)
            if (fx.Int32(flags) & fx.Int32(1)) != fx.Int32(0):
                pad_lse_ptr = fx.recast_iter(
                    fx.PointerType.get(fx.Float32.ir_type, LSE.address_space), LSE
                )
                _store_global_half(
                    pad_lse_ptr,
                    row_q * lse_sb + head_idx * lse_sh + q_row * lse_ss,
                    Vec.from_elements([c_neg_inf], fx.Float32),
                )

        # Both lanes holding a row write the same value to the same address.
        if write_lse:
            lse_ptr = fx.recast_iter(
                fx.PointerType.get(fx.Float32.ir_type, LSE.address_space), LSE
            )
            lse_index = row_q * lse_sb + head_idx * lse_sh + q_row * lse_ss
            _store_global_half(
                lse_ptr, lse_index, Vec.from_elements([lse_val], fx.Float32)
            )

    @flyc.jit
    def launch_flash_attn_func(
        Q: fx.Pointer,
        K: fx.Pointer,
        V: fx.Pointer,
        O: fx.Pointer,
        LSE: fx.Pointer,
        batch_size: fx.Int32,
        seq_len_q: fx.Int32,
        seq_len_kv: fx.Int32,
        num_heads: fx.Int32,
        kv_group: fx.Int32,
        right_bound: fx.Int32,
        left_bound: fx.Int32,
        align_br: fx.Int32,
        flags: fx.Int32,
        scale: fx.Float32,
        q_sb: fx.Int64,
        q_ss: fx.Int64,
        q_sh: fx.Int64,
        k_sb: fx.Int64,
        k_ss: fx.Int64,
        k_sh: fx.Int64,
        v_sb: fx.Int64,
        v_ss: fx.Int64,
        v_sh: fx.Int64,
        o_sb: fx.Int64,
        o_ss: fx.Int64,
        o_sh: fx.Int64,
        lse_sb: fx.Int64,
        lse_ss: fx.Int64,
        lse_sh: fx.Int64,
        BIAS: fx.Pointer,
        bias_sb: fx.Int64,
        bias_sh: fx.Int64,
        bias_sq: fx.Int64,
        bias_skv: fx.Int64,
        head_dim_rt: fx.Int32,
        v_group: fx.Int32,
        SINK: fx.Pointer,
        sink_stride: fx.Int64,
        SEQLEN_Q: fx.Pointer,
        SEQLEN_KV: fx.Pointer,
        ROW_OFF_Q: fx.Pointer,
        ROW_OFF_KV: fx.Pointer,
        DROPOUT_SEED: fx.Pointer,
        DROPOUT_OFFSET1: fx.Pointer,
        dropout_offset2: fx.Int64,
        idropout_p: fx.Int32,
        dropout_scale: fx.Float32,
        stream: fx.Stream = fx.Stream(  # noqa: B008  framework idiom: default is evaluated once at import on purpose
            None
        ),
    ):
        ctx = CompilationContext.get_current()

        bs_idx = fx.Uint64(batch_size)
        sl_idx = fx.Uint64(seq_len_q)
        nh_idx = fx.Uint64(num_heads)
        num_q_tiles = (sl_idx + BLOCK_M - 1) // BLOCK_M
        grid_x = bs_idx * num_q_tiles * nh_idx * DV_SPLIT

        launcher = flash_attn_func_rdna_kernel(
            Q,
            K,
            V,
            O,
            LSE,
            seq_len_q,
            seq_len_kv,
            num_heads,
            kv_group,
            right_bound,
            left_bound,
            align_br,
            flags,
            scale,
            q_sb,
            q_ss,
            q_sh,
            k_sb,
            k_ss,
            k_sh,
            v_sb,
            v_ss,
            v_sh,
            o_sb,
            o_ss,
            o_sh,
            lse_sb,
            lse_ss,
            lse_sh,
            BIAS,
            bias_sb,
            bias_sh,
            bias_sq,
            bias_skv,
            head_dim_rt,
            v_group,
            SINK,
            sink_stride,
            SEQLEN_Q,
            SEQLEN_KV,
            ROW_OFF_Q,
            ROW_OFF_KV,
            DROPOUT_SEED,
            DROPOUT_OFFSET1,
            dropout_offset2,
            idropout_p,
            dropout_scale,
        )

        if const_expr(waves_per_eu is not None):
            _wpe = int(waves_per_eu)
            if const_expr(_wpe >= 1):
                for op in ctx.gpu_module_body.operations:
                    if const_expr(getattr(op, "OPERATION_NAME", None) == "gpu.func"):
                        op.attributes["rocdl.waves_per_eu"] = ir.IntegerAttr.get(
                            T.i32, _wpe
                        )
        if const_expr(flat_work_group_size is not None):
            _fwgs = int(flat_work_group_size)
            if const_expr(_fwgs >= 1):
                flat_wg_attr = ir.StringAttr.get(f"{_fwgs},{_fwgs}")
                for op in ctx.gpu_module_body.operations:
                    if const_expr(getattr(op, "OPERATION_NAME", None) == "gpu.func"):
                        op.attributes["rocdl.flat_work_group_size"] = flat_wg_attr

        passthrough_entries = []
        if const_expr(daz):
            passthrough_entries.append(
                ir.ArrayAttr.get(
                    [
                        ir.StringAttr.get("denormal-fp-math-f32"),
                        ir.StringAttr.get("preserve-sign,preserve-sign"),
                    ]
                )
            )
        for op in ctx.gpu_module_body.operations:
            if const_expr(getattr(op, "OPERATION_NAME", None) == "gpu.func"):
                op.attributes["passthrough"] = ir.ArrayAttr.get(passthrough_entries)

        launcher.launch(grid=(grid_x, 1, 1), block=(BLOCK_SIZE, 1, 1), stream=stream)

    launch_flash_attn_func.compile_hints = {
        "llvm_options": {"enable-post-misched": False, "lsr-drop-solution": True},
    }

    # Tile geometry the dispatcher must reproduce; see the generator.
    launch_flash_attn_func.block_m = BLOCK_M
    launch_flash_attn_func.block_size = BLOCK_SIZE
    launch_flash_attn_func.dv_split = DV_SPLIT
    launch_flash_attn_func.head_dim_v = HEAD_DIM_V
    launch_flash_attn_func.hd_pair = int(HD_PAIR)
    launch_flash_attn_func.has_sink = int(HAS_SINK)
    launch_flash_attn_func.has_dropout = int(HAS_DROPOUT)
    launch_flash_attn_func.v_mask = int(V_MASK)
    return launch_flash_attn_func
