#!/usr/bin/env python
# Copyright © 2023-2025 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""
Fused Attention
===============

This is a Triton implementation of the Flash Attention v2 algorithm
See https://tridao.me/publications/flash2/flash2.pdf

Credits:
AMD Triton kernels team
OpenAI kernel team
"""

import triton
import triton.language as tl
from fwd_kernel_inner import (
    _attn_fwd_inner,
    IS_JIT_COMPILING,
    constexpr_or_f32,
    constexpr_or_i32,
)
from varlen_bits import (
    decode_addressing,
    lse_token_pitch,
    lse_row_addressing,
)
from dropout import PHILOX_RN_PER_OFFSET
from masked_load_store import (
    mstore2d,
    closed_interval_isect,
    is_closed_interval_empty,
    closed_interval_size,
    parse_window,
    calculate_intervals,
)
from composed_tensors import (
    composed_offs_1d,
    composed_zeros_2d,
    composed_ptrs,
    composed_load,
    composed_advance,
    composed_to,
    composed_store,
    composed_mul_lhs,
    composed_casual_mask,
)

@triton.jit
def cdiv_fn(x, y):
    return (x + y - 1) // y

@triton.jit
def remap_xcd(pid, GRID_MN, NUM_XCDS: tl.constexpr = 8):
    if NUM_XCDS == 1:
        return pid
    ## pid remapping on xcds
    # Number of pids per XCD in the new arrangement
    pids_per_xcd = (GRID_MN + NUM_XCDS - 1) // NUM_XCDS
    # When GRID_MN cannot divide NUM_XCDS, some xcds will have
    # pids_per_xcd pids, the other will have pids_per_xcd - 1 pids.
    # We calculate the number of xcds that have pids_per_xcd pids as
    # tall_xcds
    tall_xcds = GRID_MN % NUM_XCDS
    tall_xcds = NUM_XCDS if tall_xcds == 0 else tall_xcds
    # Compute current XCD and local pid within the XCD
    xcd = pid % NUM_XCDS
    local_pid = pid // NUM_XCDS
    # Calculate new pid based on the new grouping
    # Note that we need to consider the following two cases:
    # 1. the current pid is on a tall xcd
    # 2. the current pid is on a short xcd
    if xcd < tall_xcds:
        pid = xcd * pids_per_xcd + local_pid
    else:
        pid = (
            tall_xcds * pids_per_xcd
            + (xcd - tall_xcds) * (pids_per_xcd - 1)
            + local_pid
        )

    return pid

@triton.jit
def attn_fwd(
        # Basic SDPA
        Q, K, V, B, A, Sm_scale : constexpr_or_f32, L, Out,
        Q_descale, K_descale, P_scale, P_descale, V_descale,
        stride_qz, stride_qh, stride_qm, stride_qk,
        stride_kz, stride_kh, stride_kn, stride_kk,
        stride_vz, stride_vh, stride_vk, stride_vn,
        stride_oz, stride_oh, stride_om, stride_on,
        stride_bz, stride_bh, stride_bm, stride_bn,
        stride_az, stride_ah,
        # MQA/GQA
        Num_head_q : constexpr_or_i32,
        Num_head_k : constexpr_or_i32,
        # Varlen. See varlen_bits.py for the encoding of Varlen_bits and the
        # roles of the four seqinfo arrays.
        Varlen_bits : constexpr_or_i32,
        seqinfo_q0,
        seqinfo_k0,
        Max_seqlen_q : constexpr_or_i32,
        Max_seqlen_k : constexpr_or_i32,
        seqinfo_q1,
        seqinfo_k1,
        # Head Dimensions
        BLOCK_DMODEL: tl.constexpr,
        Hdim_qk : constexpr_or_i32,
        Hdim_vo : constexpr_or_i32,
        PADDED_HEAD: tl.constexpr,
        # dropout and PRNG
        ENABLE_DROPOUT: tl.constexpr,
        dropout_p : tl.float32,
        philox_seed_ptr : '*u64',
        philox_offset1 : '*u64',
        philox_offset2 : tl.uint64,  # TODO: move to tl.int64
        philox_seed_output : '*u64',
        philox_offset_output : '*u64',
        RETURN_ENCODED_SOFTMAX: tl.constexpr,
        encoded_softmax,
        # causal, (Planned Feature) windowed attention
        CAUSAL_TYPE: tl.constexpr,
        Window_left: constexpr_or_i32,
        Window_right: constexpr_or_i32,
        # bias
        BIAS_TYPE: tl.constexpr,
        # alibi
        USE_ALIBI: tl.constexpr,
        # INT8
        INT8: tl.constexpr,
        INT8_KV: tl.constexpr,
        USE_P_SCALE: tl.constexpr,
        # Persistent related arguments
        PERSISTENT_TYPE: tl.constexpr,  # 0: disable, 1: fixed, 2: dynamic
        persistent_atomic_counter,
        Num_CU : constexpr_or_i32,
        GRID_CU_MULTIP: tl.constexpr,
        Batch : constexpr_or_i32,
        # Performance
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        PRE_LOAD_V: tl.constexpr,
        NUM_XCDS: tl.constexpr,
        # hipDNN dense specialization, including explicit LSE element strides.
        HIPDNN_DENSE: tl.constexpr = False,
        stride_lz = 0,
        stride_lh = 0,
        stride_lm = 0,
        ):
    # Stride assumptions for compiler optimization
    tl.assume(stride_qz >= 0)
    tl.assume(stride_qh >= 0)
    tl.assume(stride_qm >= 0)
    tl.assume(stride_qk == 1)
    tl.assume(stride_kz >= 0)
    tl.assume(stride_kh >= 0)
    tl.assume(stride_kn >= 0)
    tl.assume(stride_kk == 1)
    tl.assume(stride_vz >= 0)
    tl.assume(stride_vh >= 0)
    tl.assume(stride_vk >= 0)
    tl.assume(stride_vn == 1)
    tl.assume(stride_oz >= 0)
    tl.assume(stride_oh >= 0)
    tl.assume(stride_om >= 0)
    tl.assume(stride_on == 1)
    tl.assume(stride_bz >= 0)
    tl.assume(stride_bh >= 0)
    tl.assume(stride_bm >= 0)
    tl.assume(stride_bn >= 0)
    tl.assume(stride_az >= 0)
    tl.assume(stride_ah >= 0)

    # TODO: Put this decomposition into a @triton.jit function when tuple support is more complete
    tl.static_assert(BLOCK_DMODEL > 0, 'BLOCK_DMODEL must be greater than 0')
    BLOCK_DMODEL_R0 : tl.constexpr = BLOCK_DMODEL
    BLOCK_DMODEL0 : tl.constexpr = 2 ** (BLOCK_DMODEL_R0.bit_length() - 1)
    BLOCK_DMODEL_R1 : tl.constexpr = BLOCK_DMODEL_R0 - BLOCK_DMODEL0
    BLOCK_DMODEL1 : tl.constexpr = 2 ** (BLOCK_DMODEL_R1.bit_length() - 1) if BLOCK_DMODEL_R1 > 0 else 0
    BLOCK_DMODEL_R2 : tl.constexpr = BLOCK_DMODEL_R1 - BLOCK_DMODEL1
    BLOCK_DMODEL2 : tl.constexpr = 2 ** (BLOCK_DMODEL_R2.bit_length() - 1) if BLOCK_DMODEL_R2 > 0 else 0
    BLOCK_DMODEL_R3 : tl.constexpr = BLOCK_DMODEL_R2 - BLOCK_DMODEL2

    # tl.static_print('BLOCK_DMODEL0', BLOCK_DMODEL0)
    # tl.static_print('BLOCK_DMODEL1', BLOCK_DMODEL1)
    # tl.static_print('BLOCK_DMODEL2', BLOCK_DMODEL2)

    tl.static_assert(BLOCK_DMODEL_R3 == 0, f'BLOCK_DMODEL = {BLOCK_DMODEL} = 0b{BLOCK_DMODEL:b} cannot be factored into <= 3 power of two values')
    tl.static_assert(BLOCK_DMODEL1 > 0 or BLOCK_DMODEL2 == 0, 'Only trailing BLOCK_DMODELx can be 0')
    # Adaptor code for AOTriton, to minimize main body code change
    ## tl.constexpr to variable
    IS_CAUSAL : tl.constexpr = CAUSAL_TYPE != 0
    IS_CAUSAL_BOTTOM_RIGHT : tl.constexpr = CAUSAL_TYPE == 2
    USE_BIAS : tl.constexpr = BIAS_TYPE == 1
    PERSISTENT : tl.constexpr = (PERSISTENT_TYPE > 0)
    PERSISTENT_DYNAMIC : tl.constexpr = (PERSISTENT_TYPE == 2)
    tl.static_assert(BIAS_TYPE == 0 or BIAS_TYPE == 1, f'Unsupported BIAS_TYPE {BIAS_TYPE}')
    L_not_null = L.cast(dtype=tl.uint64, bitcast=True) != 0  # Allows null L for training=False
    INT8_GEMM: tl.constexpr = INT8 and (not INT8_KV)

    ## philox
    idropout_p = ((dropout_p - 0.5) * 0xFFFFFFFF).to(tl.int32) if ENABLE_DROPOUT else 0
    philox_seed = 0
    philox_offset_base = philox_offset2
    philox_offset_stride = tl.cdiv(Max_seqlen_k, PHILOX_RN_PER_OFFSET)
    if ENABLE_DROPOUT:
        philox_seed = tl.load(philox_seed_ptr)
        philox_offset_base += tl.load(philox_offset1)
        if (tl.program_id(0) == 0 and tl.program_id(1) == 0) and tl.program_id(2) == 0:
            if philox_seed_output.cast(dtype=tl.uint64, bitcast=True) != 0:
                tl.store(philox_seed_output, philox_seed)
            if philox_offset_output.cast(dtype=tl.uint64, bitcast=True) != 0:
                tl.store(philox_offset_output,
                         philox_offset_base.to(dtype=philox_seed_output.type.element_ty))

    # Default values for standard kernel
    tile_id = 0
    num_tiles_total = 1
    num_tiles_per_head = 1
    num_tiles_per_sample = 1
    Num_WG = Num_CU * GRID_CU_MULTIP  # number of workgroups launched
    # Mask to the addressing bytes: LSE_LAYOUT (bits 17:16) has nothing to do
    # with persistence, and a dense call asking for _TH must not be pushed onto
    # the varlen fallback.  attn_fwd.cc computes this predicate independently
    # and must spell it identically -- a disagreement is a grid/indexing
    # mismatch, not a slowdown.
    unsupported_by_persistent = (Varlen_bits & 0xFFFF) != 0
    if PERSISTENT and not unsupported_by_persistent:  # Only enable for non-varlen
        # if persistent, kernel loops over multiple tiles
        num_tiles_per_head = tl.cdiv(Max_seqlen_q, BLOCK_M)  # the number of work units (tiles) of a single head
        num_tiles_per_sample = num_tiles_per_head * Num_head_q  # times the number of heads
        num_tiles_total = num_tiles_per_sample * Batch  # times the number of samples
        if PERSISTENT_DYNAMIC:
            tile_id = persistent_atomic_counter.atomic_add(1)  # returns the value BEFORE the atomic operation
        else:
            tile_id = tl.program_id(0)

    continue_condition : tl.int1 = True  # as we can't have return statements inside while loop in Triton

    while tile_id < num_tiles_total:  # loops more than once only if PERSISTENT
        # Reset per tile, not once per program. Both early exits below clear
        # this flag (start_M past seqlen_q, and the fully-masked causal tile),
        # and under PERSISTENT_DYNAMIC the same workgroup goes on to claim
        # further tiles from persistent_atomic_counter. Initialising it only
        # above the loop let the first cleared tile poison every later tile the
        # workgroup pulled: neither Out nor L was written for them, so those
        # rows kept stale buffer contents. Fires whenever the tile count
        # exceeds the workgroup count (Num_CU * GRID_CU_MULTIP), which is the
        # common case for bottom-right causal with seqlen_q > seqlen_k.
        # See ROCm/aotriton#235.
        continue_condition = True
        if PERSISTENT_DYNAMIC and not unsupported_by_persistent:
            # tile id basically tells us the Q block we are handling
            off_z = tile_id // num_tiles_per_sample  # at which batch sample are we
            off_h_q = tile_id % num_tiles_per_sample // num_tiles_per_head  # at which head are we inside the sample
            start_m = tile_id % num_tiles_per_sample % num_tiles_per_head  # at which tile are we inside the head
        else:
            if NUM_XCDS > 1:
                off_h_q = remap_xcd(tl.program_id(0), Num_head_q, NUM_XCDS=NUM_XCDS)
                start_m = tl.program_id(1)
            else:
                start_m = tl.program_id(0)
                off_h_q = tl.program_id(1)
            off_z = tl.program_id(2)

        start_M = start_m * BLOCK_M
        offs_m = start_M + tl.arange(0, BLOCK_M)
        offs_n = tl.arange(0, BLOCK_N)

        if HIPDNN_DENSE:
            # Varlen decoder branches cannot typecheck against specialized-out
            # sequence info pointers; directly use its dense addressing.
            seqlen_q, q_row_off, batch_index = Max_seqlen_q, 0, off_z
            seqlen_k, k_row_off, k_batch_index = Max_seqlen_k, 0, off_z
        else:
            # The two sides decode independently: batch_index covers Q, O and
            # LSE, while k_batch_index covers K and V.
            seqlen_q, q_row_off, batch_index = decode_addressing(
                    Varlen_bits, 0, Max_seqlen_q, seqinfo_q0, seqinfo_q1, off_z)
            seqlen_k, k_row_off, k_batch_index = decode_addressing(
                    Varlen_bits, 8, Max_seqlen_k, seqinfo_k0, seqinfo_k1, off_z)
            lse_tokens = lse_token_pitch(Varlen_bits, Max_seqlen_q,
                                        seqinfo_q0, seqinfo_q1, Batch)
        # We have a one-size-fits-all grid in id(0). Some seqlens might be too
        # small for all start_m so for those we return early.
        if start_M >= seqlen_q:
            continue_condition = False

        if continue_condition:
            # Now we compute whether we need to exit early due to causal masking.
            # This is because for seqlen_q > seqlen_k, M rows of the attn scores
            # are completely masked, resulting in 0s written to the output and
            # a fully-masked LSE sentinel. We don't need to do any GEMMs in this case.
            # This block of code determines what N is, and if this WG is operating
            # on those M rows.
            o_base = Out + batch_index * stride_oz + off_h_q * stride_oh + q_row_off * stride_om
            window_left, window_right = parse_window(IS_CAUSAL,
                                                     CAUSAL_TYPE,
                                                     Window_left,
                                                     Window_right,
                                                     seqlen_q,
                                                     seqlen_k,
                                                     Varlen_bits)
            mask_on_seq_q = (start_M + BLOCK_M > seqlen_q)
            lb_lo, lb_hi, fb_lo, fb_hi, rb_lo, rb_hi = \
                    calculate_intervals(IS_CAUSAL,
                                        CAUSAL_TYPE,
                                        window_left,
                                        window_right,
                                        start_M,
                                        seqlen_q,
                                        seqlen_k,
                                        mask_on_seq_q,
                                        BLOCK_M,
                                        BLOCK_N)

            lb_empty = is_closed_interval_empty(lb_lo, lb_hi)
            rb_empty = is_closed_interval_empty(rb_lo, rb_hi)
            fb_empty = is_closed_interval_empty(fb_lo, fb_hi)

            if IS_CAUSAL:
                '''
                Calculate masked blocks, and perform early exit
                '''

                # If we have no blocks after adjusting for seqlen deltas, this WG is part of
                # the blocks that are all 0. We exit early.
                if (lb_empty and fb_empty) and rb_empty:
                    acc0, acc1, acc2 = composed_zeros_2d(BLOCK_M, BLOCK_DMODEL0, BLOCK_DMODEL1, BLOCK_DMODEL2, dtype=Out.type.element_ty)
                    # We still need to write 0s to the result.
                    # Note: only store up to Hdim_vo, not BLOCK_DMODEL.
                    composed_store(acc0, acc1, acc2,
                                   BLOCK_M,
                                   BLOCK_DMODEL0,
                                   BLOCK_DMODEL1,
                                   BLOCK_DMODEL2,
                                   o_base=o_base,
                                   o_start_row=start_M,
                                   o_start_col=0,
                                   o_rows=seqlen_q,
                                   o_cols=Hdim_vo,
                                   stride_row=stride_om,
                                   stride_col=stride_on)
                    # The tensor allocated for L is based on Max_seqlen_q as that is
                    # statically known.
                    if L_not_null:
                        if HIPDNN_DENSE:
                            l_ptrs = L + batch_index * stride_lz + off_h_q * stride_lh + offs_m * stride_lm
                        else:
                            lse_base, lse_pitch = lse_row_addressing(Varlen_bits,
                                                                     batch_index, off_h_q,
                                                                     Num_head_q,
                                                                     lse_tokens, q_row_off)
                            l_ptrs = L + lse_base + offs_m * lse_pitch
                        # Upstream's +inf is a backward-pass sentinel; dense
                        # hipDNN forward expects natural logsumexp([]) = -inf.
                        sentinel: tl.constexpr = float("-inf") if HIPDNN_DENSE else float("inf")
                        l = tl.full([BLOCK_M], value=sentinel, dtype=tl.float32)
                        # Must be seqlen_q, not Max_seqlen_q: under a stacked
                        # layout the rows past this sequence belong to the next
                        # one, and +inf written there is another sequence's LSE.
                        l_ptrs_mask = offs_m < seqlen_q
                        tl.store(l_ptrs, l, mask=l_ptrs_mask)
                    # TODO: Should dropout and return encoded softmax be handled here too?
                    continue_condition = False

            if continue_condition:
                # MQA / GQA has different K and V head offsets.
                # Note: using If-then-else may trigger a compiler bug...
                off_h_k = off_h_q // (Num_head_q // Num_head_k)

                # n_extra_tokens = 0
                # if seqlen_k < BLOCK_N:
                #     n_extra_tokens = BLOCK_N - seqlen_k
                # elif seqlen_k % BLOCK_N:
                #     n_extra_tokens = seqlen_k % BLOCK_N

                # Compute pointers for all the tensors used in this kernel.
                q_ptrs0, q_ptrs1, q_ptrs2 = composed_ptrs(Q,
                                                          stride_qz, stride_qh, stride_qm, stride_qk,
                                                          batch_index, off_h_q, q_row_off + offs_m,
                                                          BLOCK_DMODEL0, BLOCK_DMODEL1, BLOCK_DMODEL2)
                k_ptrs0, k_ptrs1, k_ptrs2 = composed_ptrs(K,
                                                          stride_kz, stride_kh, stride_kn, stride_kk,
                                                          k_batch_index, off_h_k, k_row_off + offs_n,
                                                          BLOCK_DMODEL0, BLOCK_DMODEL1, BLOCK_DMODEL2,
                                                          TRANSPOSED=True)
                v_ptrs0, v_ptrs1, v_ptrs2 = composed_ptrs(V,
                                                          stride_vz, stride_vh, stride_vk, stride_vn,
                                                          k_batch_index, off_h_k, k_row_off + offs_n,
                                                          BLOCK_DMODEL0, BLOCK_DMODEL1, BLOCK_DMODEL2)
                # Compute pointers for all the scale tensors used in this kernel.

                if INT8:
                    k_descale_ptrs = K_descale + off_h_k
                    v_descale_ptrs = V_descale + off_h_k
                    if not INT8_KV:
                        q_descale_ptrs = Q_descale + off_h_q
                    if USE_P_SCALE:
                        p_scale_ptrs = P_scale + off_h_q
                        p_descale_ptrs = P_descale + off_h_q

                if USE_BIAS:
                    # Note: this might get large enough to overflow on some configs
                    B_ptrs = B + batch_index * stride_bz + off_h_q * stride_bh + offs_m[:, None] * stride_bm
                else:
                    B_ptrs = None

                if USE_ALIBI:
                    a_offset = off_z * stride_az + off_h_q * stride_ah
                    alibi_slope = tl.load(alibi_slopes + a_offset)
                else:
                    alibi_slope = None

                off_zh = off_z * Num_head_q + off_h_q
                if ENABLE_DROPOUT:
                    batch_philox_offset = philox_offset_base + off_zh * Max_seqlen_q * philox_offset_stride
                else:
                    batch_philox_offset = 0
                # We can ask to return the dropout mask without actually doing any dropout. In
                # this case, we return an invalid pointer so indicate the mask is not valid.
                if RETURN_ENCODED_SOFTMAX:
                    encoded_sm_base = encoded_softmax + off_zh * Max_seqlen_q * Max_seqlen_k
                else:
                    encoded_sm_base = None
                # initialize pointer to m and l
                m_i = tl.full([BLOCK_M], -3.40282e+38, dtype=tl.float32)  # FILEPR
                l_i = tl.full([BLOCK_M], 1.0, dtype=tl.float32)
                acc0, acc1, acc2 = composed_zeros_2d(BLOCK_M, BLOCK_DMODEL0, BLOCK_DMODEL1, BLOCK_DMODEL2)
                # scale sm_scale by log_2(e) and use 2^x in the loop as we do not
                # have native e^x support in HW.
                Qk_scale : constexpr_or_f32 = Sm_scale * 1.44269504089
                # Q is loaded once at the beginning and shared by all N blocks.
                if mask_on_seq_q:
                    q0, q1, q2 = composed_load(q_ptrs0, q_ptrs1, q_ptrs2,
                                               offs_m,
                                               BLOCK_DMODEL0, BLOCK_DMODEL1, BLOCK_DMODEL2,
                                               seqlen_q, Hdim_qk,
                                               other=0.0,
                                               PADDED_ROW=True,
                                               PADDED_COL=PADDED_HEAD,
                                               TRANSPOSED=False)
                else:
                    q0, q1, q2 = composed_load(q_ptrs0, q_ptrs1, q_ptrs2,
                                               offs_m,
                                               BLOCK_DMODEL0, BLOCK_DMODEL1, BLOCK_DMODEL2,
                                               seqlen_q, Hdim_qk,
                                               other=0.0,
                                               PADDED_ROW=False,
                                               PADDED_COL=PADDED_HEAD,
                                               TRANSPOSED=False)

                if INT8:
                    k_descale = tl.load(k_descale_ptrs)
                    v_descale = tl.load(v_descale_ptrs)
                    if not INT8_KV:
                        q_descale = tl.load(q_descale_ptrs)
                    else:
                        q_descale = None
                    if USE_P_SCALE:
                        p_scale = tl.load(p_scale_ptrs)
                        p_descale = tl.load(p_descale_ptrs)
                    else:
                        p_scale = None
                        p_descale = None
                else:
                    q_descale = None
                    k_descale = None
                    v_descale = None
                    p_scale = None
                    p_descale = None
                # Compute for full blocks. Here we set causal to false regardless of its actual
                # value because there is no masking. Similarly we do not need padding.
                if not fb_empty:
                    nblocks_1 = closed_interval_size(fb_lo, fb_hi)
                    acc0, acc1, acc2, l_i, m_i = _attn_fwd_inner(
                            # Inputs
                            acc0, acc1, acc2,
                            l_i, m_i, Qk_scale,
                            q0, q1, q2,
                            k_ptrs0, k_ptrs1, k_ptrs2,
                            v_ptrs0, v_ptrs1, v_ptrs2,
                            stride_kn, stride_vk,
                            B_ptrs, stride_bn,
                            # Task positions
                            start_M, nblocks_1, 0, fb_lo, None,
                            seqlen_k, seqlen_q, Hdim_qk, Hdim_vo,
                            # Dropout
                            idropout_p, philox_seed, batch_philox_offset, philox_offset_stride,
                            encoded_sm_base, Max_seqlen_k,
                            # Causal/Sliding Window Attention: window_left, window_right
                            0, 0,
                            # Alibi
                            alibi_slope,
                            # INT8
                            q_descale, k_descale, v_descale, p_scale,
                            # constexpr
                            IS_CAUSAL=False,
                            BLOCK_M=BLOCK_M,
                            BLOCK_DMODEL0=BLOCK_DMODEL0,
                            BLOCK_DMODEL1=BLOCK_DMODEL1,
                            BLOCK_DMODEL2=BLOCK_DMODEL2,
                            BLOCK_N=BLOCK_N,
                            OFFS_M=offs_m,
                            OFFS_N=offs_n,
                            PRE_LOAD_V=PRE_LOAD_V,
                            MASK_STEPS=False,
                            ENABLE_DROPOUT=ENABLE_DROPOUT,
                            RETURN_ENCODED_SOFTMAX=RETURN_ENCODED_SOFTMAX,
                            PADDED_HEAD=PADDED_HEAD,
                            INT8_GEMM=INT8_GEMM,
                            INT8_KV=INT8_KV,
                            USE_P_SCALE=USE_P_SCALE,
                            )

                tl.debug_barrier()
                # masked blocks
                if not (lb_empty and rb_empty):
                    # if IS_CAUSAL:
                    #     offs_n_causal = offs_n + (seqlen_q - seqlen_k) if IS_CAUSAL_BOTTOM_RIGHT else offs_n
                    # else:
                    #     offs_n_causal = 0

                    # k_ptrs0, k_ptrs1, k_ptrs2 = composed_advance(k_ptrs0, k_ptrs1, k_ptrs2,
                    #                                              n_full_blocks * BLOCK_N * stride_kn,
                    #                                              BLOCK_DMODEL0, BLOCK_DMODEL1, BLOCK_DMODEL2
                    #                                             )
                    # v_ptrs0, v_ptrs1, v_ptrs2 = composed_advance(v_ptrs0, v_ptrs1, v_ptrs2,
                    #                                              n_full_blocks * BLOCK_N * stride_vk,
                    #                                              BLOCK_DMODEL0, BLOCK_DMODEL1, BLOCK_DMODEL2
                    #                                             )
                    # if USE_BIAS:
                    #     bias_ptrs += n_full_blocks * BLOCK_N * stride_bn
                    nblocks_1 = closed_interval_size(lb_lo, lb_hi)
                    nblocks_2 = closed_interval_size(rb_lo, rb_hi)
                    visible_k = seqlen_k
                    if HIPDNN_DENSE and IS_CAUSAL:
                        # With no left bound, the last valid query in this tile
                        # sees the entire visible prefix. Mask the remaining K/V
                        # loads, not just their scores: zero times NaN is NaN.
                        visible_k = tl.minimum(seqlen_k,
                                               tl.minimum(start_M + BLOCK_M, seqlen_q) + window_right)
                    acc0, acc1, acc2, l_i, m_i = _attn_fwd_inner(
                            # Inputs
                            acc0, acc1, acc2,
                            l_i, m_i, Qk_scale,
                            q0, q1, q2,
                            k_ptrs0, k_ptrs1, k_ptrs2,
                            v_ptrs0, v_ptrs1, v_ptrs2,
                            stride_kn, stride_vk,
                            B_ptrs, stride_bn,
                            # Task positions
                            start_M, nblocks_1, nblocks_2, lb_lo, rb_lo,
                            visible_k, seqlen_q, Hdim_qk, Hdim_vo,
                            # Dropout
                            idropout_p, philox_seed, batch_philox_offset, philox_offset_stride,
                            encoded_sm_base, Max_seqlen_k,
                            # Causal/Sliding Window Attention
                            window_left, window_right,
                            # Alibi
                            alibi_slope,
                            # INT8
                            q_descale, k_descale, v_descale, p_scale,
                            # constexpr
                            IS_CAUSAL=IS_CAUSAL,
                            BLOCK_M=BLOCK_M,
                            BLOCK_DMODEL0=BLOCK_DMODEL0,
                            BLOCK_DMODEL1=BLOCK_DMODEL1,
                            BLOCK_DMODEL2=BLOCK_DMODEL2,
                            BLOCK_N=BLOCK_N,
                            OFFS_M=offs_m,
                            OFFS_N=offs_n,
                            PRE_LOAD_V=PRE_LOAD_V,
                            MASK_STEPS=True,
                            ENABLE_DROPOUT=ENABLE_DROPOUT,
                            RETURN_ENCODED_SOFTMAX=RETURN_ENCODED_SOFTMAX,
                            PADDED_HEAD=PADDED_HEAD,
                            INT8_GEMM=INT8_GEMM,
                            INT8_KV=INT8_KV,
                            USE_P_SCALE=USE_P_SCALE,
                            )

                if INT8 and not INT8_KV:
                    if USE_P_SCALE:
                        acc *= p_descale
                    acc *= v_descale

                # epilogue
                # This helps the compiler do Newton Raphson on l_i vs on acc which is much larger.
                l_recip = 1 / l_i[:, None]
                if ENABLE_DROPOUT:  # Should make dropout faster?
                    l_recip *= 1.0 / (1 - dropout_p)
                # tl.device_print('l_i', l_i)
                # tl.device_print('acc0 no recip', acc0)
                acc0, acc1, acc2 = composed_mul_lhs(acc0, acc1, acc2,
                                                    l_recip,
                                                    BLOCK_DMODEL0, BLOCK_DMODEL1, BLOCK_DMODEL2)
                # tl.device_print('acc0 after recip', acc0)
                # If seqlen_q > seqlen_k but the delta is not a multiple of BLOCK_M,
                # then we have one block with a row of all NaNs which come from computing
                # softmax over a row of all -infs (-inf - inf = NaN). We check for that here
                # and store 0s where there are NaNs as these rows should've been zeroed out.
                #
                # Only CAUSAL_TYPE == 2 reaches the fix-up below; it ignores the
                # windows, so principal_diagonal_choice has nothing to add here.
                # Under WINDOWED (3) a row with no key in a live tile never
                # produces NaN: m_i starts at -FLT_MAX (not -inf) and l_i at 1,
                # so p = exp2(-inf) = 0, alpha = 1 and acc stays 0 / 1 = 0, for
                # any resolved window, shifted or not.
                end_M = start_M + BLOCK_M
                causal_start_idx = seqlen_q - seqlen_k if IS_CAUSAL_BOTTOM_RIGHT else 0
                acc0, acc1, acc2 = composed_to(acc0, acc1, acc2, Out.type.element_ty)
                if IS_CAUSAL:
                    if causal_start_idx > start_M and causal_start_idx < end_M:
                        mask_m_offsets = start_M + tl.arange(0, BLOCK_M)
                        z = 0.0
                        acc0, acc1, acc2 = composed_casual_mask(acc0, acc1, acc2,
                                                                mask_m_offsets, causal_start_idx,
                                                                z.to(acc0.type.element_ty),
                                                                BLOCK_DMODEL0,
                                                                BLOCK_DMODEL1,
                                                                BLOCK_DMODEL2)

                overflow_size = end_M - seqlen_q
                if L_not_null:
                    # write back LSE
                    # Non-Varlen layout: (B * H, S). or Compact (B, H, S)
                    # Old Varlen layout: (B * H, Max_seqlen_q), i.e., padding all to Max_seqlen_q
                    #   l_ptrs = L + off_z * Num_head_q * Max_seqlen_q + off_h_q * Max_seqlen_q + offs_m
                    # New Varlen layout: (H, Total_Seqlen)
                    if HIPDNN_DENSE:
                        l_ptrs = L + batch_index * stride_lz + off_h_q * stride_lh + offs_m * stride_lm
                    else:
                        lse_base, lse_pitch = lse_row_addressing(Varlen_bits,
                                                                 batch_index, off_h_q,
                                                                 Num_head_q,
                                                                 lse_tokens, q_row_off)
                        l_ptrs = L + lse_base + offs_m * lse_pitch
                    LN2: tl.constexpr = 0.6931471824645996
                    logsumexp = m_i + tl.math.log2(l_i)
                    logsumexp *= 0.6931471824645996
                    # In a partially masked bottom-right tile, empty rows retain
                    # the running maximum's initializer. hipDNN expects -inf.
                    if HIPDNN_DENSE and IS_CAUSAL_BOTTOM_RIGHT:
                        logsumexp = tl.where(offs_m < causal_start_idx, float("-inf"), logsumexp)
                    # If seqlen_q not multiple of BLOCK_M, we need to mask out the last few rows.
                    # This is only true for the last M block. For others, overflow_size will be -ve
                    if overflow_size > 0:
                        boundary = tl.full((BLOCK_M, ), BLOCK_M - overflow_size, dtype=tl.int32)
                        l_ptrs_mask = tl.arange(0, BLOCK_M) < boundary
                        tl.store(l_ptrs, logsumexp, mask=l_ptrs_mask)
                    else:
                        tl.store(l_ptrs, logsumexp)
                # tl.device_print('final acc0', acc0)
                # tl.device_print('acc1', acc1)
                # tl.device_print('acc2', acc2)
                # write back O
                composed_store(acc0, acc1, acc2,
                               BLOCK_M,
                               BLOCK_DMODEL0,
                               BLOCK_DMODEL1,
                               BLOCK_DMODEL2,
                               o_base=o_base,
                               o_start_row=start_m * BLOCK_M,
                               o_start_col=0,
                               o_rows=seqlen_q,
                               o_cols=Hdim_vo,
                               stride_row=stride_om,
                               stride_col=stride_on)

        if not PERSISTENT or unsupported_by_persistent:
            tile_id = num_tiles_total  # break after single tile
        else:
            if PERSISTENT_DYNAMIC:
                tile_id = persistent_atomic_counter.atomic_add(1)
            else:
                tile_id += Num_WG
