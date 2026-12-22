// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include "SdpaFwdParams.hpp"

#include <cstdint>
#include <string>

namespace asm_sdpa_engine
{

struct SdpaFwdLaunchParams
{
    unsigned int gridDimX;
    unsigned int gridDimY;
    unsigned int gridDimZ;
    unsigned int blockDimX;
    uint32_t tuneOpt;
};

// Threads per block the forward kernel is launched with: hd192x128 kernels use
// 4 wavefronts (256 threads) on all architectures, as does the group-mode bf16
// hd256/gfx950 kernel; the others use 8 wavefronts (512 threads).
// SdpaFwdPlanBuilder checks this value against the resolved kernel's
// max_flat_workgroup_size, so it is the only place the block is chosen.
inline unsigned int fwdBlockDimX(const std::string& arch,
                                 unsigned int headDimQk,
                                 unsigned int headDimV,
                                 bool isBf16,
                                 bool isGroupMode)
{
    const bool isHd192x128 = headDimQk == 192U && headDimV == 128U;
    const bool isHd256Bf16Gfx950Group
        = arch == "gfx950" && headDimQk == 256U && isBf16 && isGroupMode;
    return (isHd192x128 || isHd256Bf16Gfx950Group) ? 256U : 512U;
}

// Ports AITER's forward grid math (get_grid_dim, mha_fwd.cu). Batch mode sets
// gridDimX = ceil(Q-tiles / tgDiv) (causal masks set tgDiv=2, halving the grid),
// gridDimY = nhead, gridDimZ = batch. Two flat overrides follow AITER's order:
// hd192x128/gfx942 lays out gridDimX = nhead / gridDimY = full Q-tiles (no tgDiv)
// with tuneOpt=0; group (ragged) mode then remaps to
// gridDimX = nhead / gridDimY = batch / gridDimZ = ceil(Q-tiles / tgDiv). hipDNN's
// group tensors are logical [B, H, S, D] with batch carried by gridDimY, so Q-tiles
// come from the per-batch seqLen S (not a packed total_q); per-batch ragged offsets
// locate each batch's tokens. The hd192x128 kernel uses 256-wide blocks on all
// architectures. The gfx950 bf16 hd256 kernel never merges causal Q-tiles (tgDiv=1)
// and uses 256-wide blocks in group mode.
inline SdpaFwdLaunchParams computeFwdLaunchParams(const SdpaFwdParams& params)
{
    SdpaFwdLaunchParams lp{};

    if(params.tileSizeQo == 0U)
    {
        return lp; // zero guard — matches bwd KernelTiles::gridDim() pattern
    }

    const bool isGfx942 = params.archString == "gfx942";
    const bool isGroupMode = params.group.has_value();
    const bool isHd192x128 = params.headDimQk == 192 && params.headDimV == 128;
    const bool isHd192x128Gfx942 = isHd192x128 && isGfx942;
    // inBytesPerElement is 2 only for bf16 inputs (1 for fp8).
    const bool isBf16 = params.inBytesPerElement == 2U;
    const bool isHd256Bf16Gfx950
        = params.archString == "gfx950" && params.headDimQk == 256 && isBf16;
    const bool masked = params.maskType != plan_utils::MaskType::NO_MASK;

    // tune_opt: default 5; downgrade to 3 when masked and either nhead is
    // not 8-aligned or seqLen exceeds 16K; override 0 for hd192x128/gfx942.
    // In group mode seqLen is hipDNN's S_q (the per-batch bound), while AITER tests
    // the packed total_q. The two can select different values when the lengths
    // straddle 16384 in either direction: the common multi-batch case S_q <= 16384 <
    // total_q (e.g. B=4, S_q=8192 gives 5 here, 3 in AITER) or S_q > 16384 >= total_q
    // (e.g. S_q=16385 with a short batch gives 3 here, 5 in AITER). By disassembly of
    // every shipped causal group kernel (gfx942 MI300/MI308 hd128 and hd192x128;
    // gfx950 hd128, hd192x128 and hd256), tune_opt 3 and 5 take identical code paths:
    // the kernels that load s_opt mask it to bit 0 (s_and_b32 reg, reg, 1, where
    // 3 & 1 == 5 & 1 == 1) before reading the swizzle bits s_opt >> 1, or zero it
    // (gfx942 MI308 hd128 and gfx942 hd192x128); gfx950 hd256 never loads s_opt.
    uint32_t tuneOpt = 5;
    if(masked && ((params.numHeadsQ % 8 != 0) || (params.seqLenQ > 16384U)))
    {
        tuneOpt = 3;
    }
    if(isHd192x128Gfx942)
    {
        tuneOpt = 0;
    }
    lp.tuneOpt = tuneOpt;

    // tgDiv=2 merges the causal head/tail Q-tiles onto shared workgroups; the
    // group hd192x128/gfx942 and the bf16 hd256/gfx950 kernels keep them separate
    // (tgDiv=1).
    unsigned int tgDiv = masked ? 2U : 1U;
    if((isGfx942 && isGroupMode && isHd192x128) || isHd256Bf16Gfx950)
    {
        tgDiv = 1U;
    }

    // Group mode: hipDNN's S_q is the maximum per-batch Q length, so every batch gets
    // ceil(S_q / tileSizeQo) tiles and the kernel reads each batch's real length from the
    // table behind ptr_qseq: cu_seq_len_q when the graph has it, else the Q/O ragged
    // offsets. S_q is also the source of kernarg s_seq_len (SdpaFwdArgsBuilder.hpp), by
    // design: the gfx942 hd192x128 causal group kernel computes its tile index from
    // ceil(s_seq_len / 128), so the two must not diverge. Pinned by
    // TestSdpaFwdPlanGridMath.QTileGridDimMatchesCeilOfKernelArgSeqLenForEveryRegistryRow.
    // The gfx950 bf16 hd256 group kernels read s_seq_len and s_kv_seq_len only to size
    // provisional buffer descriptors, then replace those sizes with per-batch sizes from
    // the offset tables before touching tensor data; their Q tile starts at
    // blockIdx.z * 128, and neither length controls tiling, loop bounds or masks
    // (disassembly). Precondition, not checked: S_q >= max_b(table[b+1] - table[b]).
    // Understating S_q can launch too few tiles and silently leave tail rows of the longer
    // batches unwritten (599 vs 600 still needs the same number of 128-row tiles, so not
    // every understatement loses one). Checking it would need a device-to-host copy of
    // that table and a stream sync before every launch, so it stays a caller contract.
    const unsigned int qTiles = (params.seqLenQ + params.tileSizeQo - 1U) / params.tileSizeQo;

    unsigned int gdx = (qTiles + tgDiv - 1U) / tgDiv;
    unsigned int gdy = params.numHeadsQ;
    unsigned int gdz = params.batchSize;

    if(isHd192x128Gfx942)
    {
        gdx = params.numHeadsQ;
        gdy = qTiles; // full tile count, no tgDiv
        gdz = params.batchSize;
    }
    if(isGroupMode)
    {
        gdx = params.numHeadsQ;
        gdy = params.batchSize;
        gdz = (qTiles + tgDiv - 1U) / tgDiv;
    }

    lp.gridDimX = gdx;
    lp.gridDimY = gdy;
    lp.gridDimZ = gdz;

    lp.blockDimX
        = fwdBlockDimX(params.archString, params.headDimQk, params.headDimV, isBf16, isGroupMode);

    return lp;
}

} // namespace asm_sdpa_engine
