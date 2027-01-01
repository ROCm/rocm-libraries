// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include "../asm/SdpaFwdKernelArgs.hpp"
#include "SdpaFwdLaunchParams.hpp"
#include "SdpaFwdParams.hpp"

#include <cstdint>
#include <hipdnn_plugin_sdk/PluginApiDataTypes.h>
#include <hipdnn_plugin_sdk/PluginDeviceBuffers.hpp>

namespace asm_sdpa_engine
{

/**
 * @brief Build the packed forward kernel-argument struct from plan params and the
 *        execute-time device buffers.
 *
 * Pure (performs no device calls), so it can be unit-tested without loading a
 * kernel module. Q/K/V strides use params.inBytesPerElement (1 for fp8, 2 for
 * bf16); the output stays 2-byte BF16. FP8 descale pointers are populated when
 * the corresponding descale UIDs are set; per-tensor descales carry zero strides.
 */
inline fmha_fwd_v3_args buildFwdKernelArgs(const SdpaFwdParams& params,
                                           const hipdnnPluginDeviceBuffer_t* deviceBuffers,
                                           uint32_t numDeviceBuffers)
{
    fmha_fwd_v3_args args{};

    // Throws HipdnnPluginException(INVALID_VALUE), naming the uid, for an operand the caller
    // supplied no buffer for.
    const auto bufferPtr = [&](int64_t uid) {
        return hipdnn_plugin_sdk::findDeviceBuffer(uid, deviceBuffers, numDeviceBuffers).ptr;
    };

    // Output/input pointers
    args.ptr_o = bufferPtr(params.oUid);
    args.ptr_q = bufferPtr(params.qUid);
    args.ptr_k = bufferPtr(params.kUid);
    args.ptr_v = bufferPtr(params.vUid);
    args.ptr_lse = params.lseUid ? bufferPtr(params.lseUid.value()) : nullptr;

    // Attention scale (args.scalar) is a runtime pass-by-value operand resolved by
    // the caller at execute via resolveScalarOperand(), so it is not set here — this
    // keeps buildFwdKernelArgs pure (no device_buffers dependency, unit-testable).

    // Input bytes-per-element: 1 for fp8, 2 for bf16. Output is always 2-byte BF16.
    const unsigned int inBpe = params.inBytesPerElement;
    constexpr unsigned int K_BF16_SIZE = 2;

    // Q dimensions and strides (element strides converted to byte strides).
    // Group mode passes hipDNN's S_q (the maximum per-batch Q length), not AITER's packed
    // total_q. Most group kernels (gfx942 MI300/MI308 hd128 and hd192x128 no-mask, gfx942
    // MI300/MI308 hd128 causal, gfx950 hd128 and hd192x128) overwrite s_seq_len with the
    // per-batch length from the seqstart table before using it. Both gfx950 bf16 hd256
    // group kernels read s_seq_len and s_kv_seq_len to size provisional buffer descriptors,
    // then replace those sizes with per-batch sizes from the offset tables before accessing
    // tensor data; their Q tile starts at blockIdx.z * 128, and neither length controls
    // tiling, loop bounds or masks. The gfx942 hd192x128 causal group kernel uses s_seq_len
    // before overwriting it: it derives its tile index as
    // ceil(s_seq_len / 128) - 1 - blockIdx.z, so s_seq_len MUST come from the same value as
    // the grid's Q-tile count (computeFwdLaunchParams uses seqLenQ for both). Pinned by
    // TestSdpaFwdPlanGridMath.QTileGridDimMatchesCeilOfKernelArgSeqLenForEveryRegistryRow.
    // Precondition, not checked: S_q >= every per-batch Q length (see
    // computeFwdLaunchParams).
    args.s_seq_len = params.seqLenQ;
    args.s_Seqs = params.qStrideSeq * inBpe;
    args.s_Ts = params.tileSizeQo * params.qStrideRow * inBpe;
    args.s_Hs = params.qStrideHead * inBpe;
    args.s_Bs = params.qStrideBatch * inBpe;

    // GQA ratio
    args.s_gqa = params.numHeadsQ / params.numHeadsKv;

    // K strides (in bytes)
    args.s_k_Seqs = params.kStrideSeq * inBpe;
    args.s_k_Hs = params.kStrideHead * inBpe;
    args.s_k_Bs = params.kStrideBatch * inBpe;

    // Options and grid dimensions
    const auto launchParams = computeFwdLaunchParams(params);
    args.s_opt = launchParams.tuneOpt;
    args.s_lse = params.lseUid ? 1 : 0;

    // KV dimensions. Group mode passes hipDNN's S_kv (the maximum per-batch KV length),
    // not a packed total. By disassembly, all eight non-hd256 group kernels (gfx942
    // MI300/MI308 hd128 and hd192x128, no-mask and causal; gfx950 hd128 and hd192x128,
    // no-mask and causal) overwrite s_kv_seq_len with the per-batch KV length from the
    // seqstart table before using it. Both gfx950 bf16 hd256 group kernels read it only for
    // provisional buffer-descriptor sizes that the offset tables replace before tensor data
    // is accessed. Either way it does not control tiling or bounds, so unlike s_seq_len it
    // is not coupled to the grid. Precondition, not checked: S_kv >= every per-batch KV
    // length, i.e. max_b(kvOffset[b+1] - kvOffset[b]), or
    // max_b(cuSeqLenKv[b+1] - cuSeqLenKv[b]) when the graph has cu_seq_len_kv.
    args.s_kv_seq_len = params.seqLenKv;
    args.s_qk_head_dim = params.headDimQk;
    args.s_v_head_dim = params.headDimV;
    args.s_q_head_num = params.numHeadsQ;

    // V strides (in bytes)
    args.s_v_Seqs = params.vStrideSeq * inBpe;
    args.s_v_Hs = params.vStrideHead * inBpe;
    args.s_v_Bs = params.vStrideBatch * inBpe;

    // O strides (in bytes) — output stays BF16
    args.s_o_Seqs = params.oStrideSeq * K_BF16_SIZE;
    args.s_o_Hs = params.oStrideHead * K_BF16_SIZE;
    args.s_o_Bs = params.oStrideBatch * K_BF16_SIZE;

    // Variable-length sequence pointers (nullptr for batch mode)
    args.ptr_qseq = nullptr;
    args.ptr_kseq = nullptr;

    // LSE stride (head dimension, in bytes). In group mode the kernel forms each LSE row's
    // address as h * s_lse_Hs + 4 * seqstart_q[b] in 32 bits, and the host cannot bound
    // seqstart_q. Precondition, not checked: seqstart_q[b] + len_b <= head stride; under it,
    // 4 * H * s_h <= UINT32_MAX (checked in isApplicable) bounds the LSE base.
    constexpr unsigned int K_FP32_SIZE = 4;
    args.s_lse_Hs = params.lseUid ? params.lseStrideHead * K_FP32_SIZE : 0;

    // Padding pointers (nullptr for batch mode)
    args.ptr_qseq_padding = nullptr;
    args.ptr_kseq_padding = nullptr;

    // FP8 descale pointers (nullptr for BF16). Mirrors AITER's init_fmha_fwd_v3_args
    // fp8 branch: the kernel dequantizes Q/K/V through these per-tensor scalars. The
    // descale UIDs are all-or-none (one optional struct), so a single has_value() gate
    // covers all three.
    if(params.descaleUids)
    {
        args.ptr_q_descale = bufferPtr(params.descaleUids->q);
        args.ptr_k_descale = bufferPtr(params.descaleUids->k);
        args.ptr_v_descale = bufferPtr(params.descaleUids->v);
    }

    // FP8 descale strides. Only per-tensor (scalar) descales are supported — isApplicable
    // rejects any non-scalar descale — so there is no batch/head variation and all strides
    // are zero. Per-(batch, KV-head) descales are a future extension (with the gfx950 path);
    // wiring them means populating these strides from the descale tensor AND updating the
    // integration fixture, which selects descale tensors by name (not by scalar element
    // count) precisely so that future non-scalar descale shape does not slip through.
    args.s_descale_q_Bs = 0;
    args.s_descale_q_Hs = 0;
    args.s_descale_k_Bs = 0;
    args.s_descale_k_Hs = 0;
    args.s_descale_v_Bs = 0;
    args.s_descale_v_Hs = 0;

    if(const auto& group = params.group)
    {
        // Group mode locates each batch via the ragged (seqstart) offsets, not a
        // batch stride; a non-zero s_*_Bs would double-advance the base pointer.
        // Mirrors AITER's varlen path (batch_stride_{q,k,v,o} = 0).
        args.s_Bs = 0;
        args.s_k_Bs = 0;
        args.s_v_Bs = 0;
        args.s_o_Bs = 0;

        // Mirrors AITER's init_fmha_fwd_v3_args group branch: the padding pointers take the
        // physical starts, and the sequence pointers take the logical cumulative lengths when
        // the graph has them, else the physical starts again. Without cu_seq_len the kernel
        // takes each batch's length as the raw offset difference, while hipDNN defines it as
        // min(offset[b+1] - offset[b], S_max). Precondition, not checked: every offset
        // difference is at most its side's S_max, so the two agree.
        args.ptr_qseq_padding = bufferPtr(group->qoRaggedOffsetUid);
        args.ptr_kseq_padding = bufferPtr(group->kvRaggedOffsetUid);
        args.ptr_qseq
            = group->cuSeqLenUids ? bufferPtr(group->cuSeqLenUids->q) : args.ptr_qseq_padding;
        args.ptr_kseq
            = group->cuSeqLenUids ? bufferPtr(group->cuSeqLenUids->kv) : args.ptr_kseq_padding;
    }

    return args;
}

} // namespace asm_sdpa_engine
