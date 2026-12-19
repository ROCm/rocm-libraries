// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "asm_fmha_v3_fwd_configs.hpp"
#include "engines/asm_sdpa_engine/plans/SdpaFwdArgsBuilder.hpp"
#include "engines/asm_sdpa_engine/plans/SdpaFwdLaunchParams.hpp"
#include "hip_kernel_provider_common/SdpaConfigEnumerations.hpp"

using asm_sdpa_engine::buildFwdKernelArgs;
using asm_sdpa_engine::computeFwdLaunchParams;
using asm_sdpa_engine::SdpaFwdGroupModeParams;
using asm_sdpa_engine::SdpaFwdParams;
using asm_sdpa_engine::plan_utils::MaskType;

namespace
{

// Standard hd128 configuration (the most common SDPA shape).
SdpaFwdParams makeHd128Params()
{
    SdpaFwdParams p{};
    p.batchSize = 2U;
    p.numHeadsQ = 16U;
    p.numHeadsKv = 16U;
    p.seqLenQ = 2048U;
    p.seqLenKv = 2048U;
    p.headDimQk = 128U;
    p.headDimV = 128U;
    p.tileSizeQo = 256U;
    p.archString = "gfx942";
    p.maskType = MaskType::NO_MASK;
    return p;
}

// hd192x128 / gfx942 variant — triggers the swap + blockDim=256 path.
SdpaFwdParams makeHd192x128Params()
{
    SdpaFwdParams p{};
    p.batchSize = 2U;
    p.numHeadsQ = 16U;
    p.numHeadsKv = 16U;
    p.seqLenQ = 2048U;
    p.seqLenKv = 2048U;
    p.headDimQk = 192U;
    p.headDimV = 128U;
    p.tileSizeQo = 128U;
    p.archString = "gfx942";
    p.maskType = MaskType::NO_MASK;
    return p;
}

// hd192x128 / gfx950 variant — blockDim=256 but no grid swap.
SdpaFwdParams makeHd192x128Gfx950Params()
{
    SdpaFwdParams p{};
    p.batchSize = 2U;
    p.numHeadsQ = 16U;
    p.numHeadsKv = 16U;
    p.seqLenQ = 2048U;
    p.seqLenKv = 2048U;
    p.headDimQk = 192U;
    p.headDimV = 128U;
    p.tileSizeQo = 128U;
    p.archString = "gfx950";
    p.maskType = MaskType::NO_MASK;
    return p;
}

// hd256 / gfx950 bf16 variant — the head-dim-256 rows of the gfx950 registry.
SdpaFwdParams makeHd256Bf16Gfx950Params()
{
    SdpaFwdParams p{};
    p.batchSize = 2U;
    p.numHeadsQ = 16U;
    p.numHeadsKv = 16U;
    p.seqLenQ = 1024U;
    p.seqLenKv = 1024U;
    p.headDimQk = 256U;
    p.headDimV = 256U;
    p.tileSizeQo = 128U;
    p.inBytesPerElement = 2U;
    p.archString = "gfx950";
    p.maskType = MaskType::NO_MASK;
    return p;
}

} // namespace

// =============================================================================
// Grid dimension tests
// =============================================================================

TEST(TestSdpaFwdPlanGridMath, NoMaskGridDimXMatchesCeilDiv)
{
    auto p = makeHd128Params();
    // 2048 / 256 = 8, no halving
    const auto lp = computeFwdLaunchParams(p);
    EXPECT_EQ(lp.gridDimX, 8U);
    EXPECT_EQ(lp.gridDimY, 16U);
    EXPECT_EQ(lp.gridDimZ, 2U);
}

TEST(TestSdpaFwdPlanGridMath, NoMaskGridDimXRoundsUpPartialTile)
{
    auto p = makeHd128Params();
    p.seqLenQ = 257U;
    // ceil(257 / 256) = 2
    const auto lp = computeFwdLaunchParams(p);
    EXPECT_EQ(lp.gridDimX, 2U);
}

TEST(TestSdpaFwdPlanGridMath, NoMaskZeroTileSizeReturnsZero)
{
    auto p = makeHd128Params();
    p.tileSizeQo = 0U;
    const auto lp = computeFwdLaunchParams(p);
    EXPECT_EQ(lp.gridDimX, 0U);
    EXPECT_EQ(lp.gridDimY, 0U);
    EXPECT_EQ(lp.gridDimZ, 0U);
}

TEST(TestSdpaFwdPlanGridMath, CausalMaskHalvesGridDimX)
{
    auto p = makeHd128Params();
    p.maskType = MaskType::TOP_LEFT_CAUSAL;
    // 2048/256 = 8, halved to 4
    const auto lp = computeFwdLaunchParams(p);
    EXPECT_EQ(lp.gridDimX, 4U);
    EXPECT_EQ(lp.gridDimY, 16U);
}

TEST(TestSdpaFwdPlanGridMath, BottomRightCausalAlsoHalvesGridDimX)
{
    auto p = makeHd128Params();
    p.maskType = MaskType::BOTTOM_RIGHT_CAUSAL;
    const auto lp = computeFwdLaunchParams(p);
    EXPECT_EQ(lp.gridDimX, 4U);
}

TEST(TestSdpaFwdPlanGridMath, CausalOddTileCountRoundsUp)
{
    auto p = makeHd128Params();
    p.maskType = MaskType::TOP_LEFT_CAUSAL;
    p.seqLenQ = 768U;
    // ceil(768/256) = 3 tiles; ceiling-halved: (3 + 1) / 2 = 2
    const auto lp = computeFwdLaunchParams(p);
    EXPECT_EQ(lp.gridDimX, 2U);
}

TEST(TestSdpaFwdPlanGridMath, WindowGenericMaskAlsoHalvesGridDimX)
{
    auto p = makeHd128Params();
    p.maskType = MaskType::SLIDING_WINDOW;
    // ordinal 3 is also != 0, so tg_div applies
    const auto lp = computeFwdLaunchParams(p);
    EXPECT_EQ(lp.gridDimX, 4U);
}

TEST(TestSdpaFwdPlanGridMath, Hd192x128SwapsGridDimXY)
{
    auto p = makeHd192x128Params();
    // 2048/128 = 16 tiles, no mask → no halving, then swap
    // After swap: X=numHeadsQ=16, Y=16 (tiles)
    const auto lp = computeFwdLaunchParams(p);
    EXPECT_EQ(lp.gridDimX, 16U); // was gridDimY (numHeadsQ) before swap
    EXPECT_EQ(lp.gridDimY, 16U); // was gridDimX (tiles) before swap
    EXPECT_EQ(lp.blockDimX, 256U);
}

TEST(TestSdpaFwdPlanGridMath, Hd192x128CausalKeepsFullTileCount)
{
    auto p = makeHd192x128Params();
    p.maskType = MaskType::TOP_LEFT_CAUSAL;
    // hd192x128/gfx942 launches one workgroup per Q-tile (no tg_div halving);
    // tiles = 2048/128 = 16, then swap X/Y.
    const auto lp = computeFwdLaunchParams(p);
    EXPECT_EQ(lp.gridDimX, 16U); // numHeadsQ
    EXPECT_EQ(lp.gridDimY, 16U); // full tile count
}

// Regression: a single causal Q-tile must ceiling-halve to 1, not truncate to 0.
TEST(TestSdpaFwdPlanGridMath, CausalSingleTileDoesNotZeroGridDimX)
{
    auto p = makeHd128Params();
    p.maskType = MaskType::BOTTOM_RIGHT_CAUSAL;
    p.numHeadsQ = 4U;
    p.batchSize = 2U;
    p.seqLenQ = 256U;
    p.tileSizeQo = 256U;
    // ceil(256/256) = 1 tile; ceiling-halved: (1 + 1) / 2 = 1
    const auto lp = computeFwdLaunchParams(p);
    EXPECT_EQ(lp.gridDimX, 1U);
    EXPECT_EQ(lp.gridDimY, 4U);
    EXPECT_EQ(lp.gridDimZ, 2U);
}

// Regression: hd192x128/gfx942 causal must cover every Q-tile (no halving).
TEST(TestSdpaFwdPlanGridMath, Hd192x128CausalSmallSeqCoversAllTiles)
{
    auto p = makeHd192x128Params();
    p.maskType = MaskType::BOTTOM_RIGHT_CAUSAL;
    p.numHeadsQ = 4U;
    p.batchSize = 2U;
    p.seqLenQ = 256U;
    p.tileSizeQo = 128U;
    // ceil(256/128) = 2 tiles, no halving, then swap X/Y.
    const auto lp = computeFwdLaunchParams(p);
    EXPECT_EQ(lp.gridDimX, 4U); // numHeadsQ
    EXPECT_EQ(lp.gridDimY, 2U); // full tile count
    EXPECT_EQ(lp.gridDimZ, 2U);
    EXPECT_EQ(lp.blockDimX, 256U);
}

// =============================================================================
// Group (ragged) mode grid tests — gridDimX=nhead, gridDimY=batch,
// gridDimZ=ceil(per-batch-S-tiles / tgDiv). hipDNN group tensors are logical
// [B, H, S, D] with token-major strides and batch carried by gridDimY, so Q-tiles
// use per-batch seqLen (not a packed total_q). Grid math only reads
// params.group.has_value().
// =============================================================================

TEST(TestSdpaFwdPlanGridMath, GroupCausalRemapsGridToNheadBatchTiles)
{
    auto p = makeHd128Params();
    p.group = SdpaFwdGroupModeParams{100, 101};
    p.maskType = MaskType::TOP_LEFT_CAUSAL;
    // qTiles = ceil(2048/256) = 8; tgDiv = 2; gdz = ceil(8/2) = 4.
    const auto lp = computeFwdLaunchParams(p);
    EXPECT_EQ(lp.gridDimX, 16U); // nhead
    EXPECT_EQ(lp.gridDimY, 2U); // batch
    EXPECT_EQ(lp.gridDimZ, 4U);
    EXPECT_EQ(lp.blockDimX, 512U);
}

TEST(TestSdpaFwdPlanGridMath, GroupUnmaskedKeepsFullTileCountInZ)
{
    auto p = makeHd128Params();
    p.group = SdpaFwdGroupModeParams{100, 101};
    p.batchSize = 4U;
    p.seqLenQ = 512U;
    p.tileSizeQo = 128U;
    // qTiles = ceil(512/128) = 4; tgDiv = 1; gdz = 4.
    const auto lp = computeFwdLaunchParams(p);
    EXPECT_EQ(lp.gridDimX, 16U); // nhead
    EXPECT_EQ(lp.gridDimY, 4U); // batch
    EXPECT_EQ(lp.gridDimZ, 4U);
    EXPECT_EQ(lp.blockDimX, 512U);
}

// Regression: group hd192x128/gfx942 must NOT merge causal head/tail (tgDiv=1),
// so gridDimZ stays at the full per-batch tile count rather than halving.
TEST(TestSdpaFwdPlanGridMath, GroupHd192x128CausalUsesTgDivOne)
{
    auto p = makeHd192x128Params();
    p.group = SdpaFwdGroupModeParams{100, 101};
    p.maskType = MaskType::TOP_LEFT_CAUSAL;
    p.seqLenQ = 1024U;
    p.tileSizeQo = 128U;
    // qTiles = ceil(1024/128) = 8; tgDiv = 1 (group+hd192x128); gdz = 8.
    const auto lp = computeFwdLaunchParams(p);
    EXPECT_EQ(lp.gridDimX, 16U); // nhead
    EXPECT_EQ(lp.gridDimY, 2U); // batch
    EXPECT_EQ(lp.gridDimZ, 8U);
    EXPECT_EQ(lp.blockDimX, 256U);
    EXPECT_EQ(lp.tuneOpt, 0U);
}

// AITER applies tg_div=1 only to group hd192x128 on gfx942; gfx950 keeps tgDiv=2.
TEST(TestSdpaFwdPlanGridMath, GroupHd192x128Gfx950CausalUsesTgDivTwo)
{
    auto p = makeHd192x128Gfx950Params();
    p.group = SdpaFwdGroupModeParams{100, 101};
    p.maskType = MaskType::TOP_LEFT_CAUSAL;
    p.seqLenQ = 1024U;
    p.tileSizeQo = 128U;
    // qTiles = ceil(1024/128) = 8; tgDiv = 2 (not the gfx942 exception); gdz = 4.
    const auto lp = computeFwdLaunchParams(p);
    EXPECT_EQ(lp.gridDimX, 16U); // nhead
    EXPECT_EQ(lp.gridDimY, 2U); // batch
    EXPECT_EQ(lp.gridDimZ, 4U);
    EXPECT_EQ(lp.blockDimX, 256U);
    EXPECT_EQ(lp.tuneOpt, 5U);
}

TEST(TestSdpaFwdPlanGridMath, GroupHd128Gfx950CausalUsesTgDivTwo)
{
    auto p = makeHd128Params();
    p.archString = "gfx950";
    p.group = SdpaFwdGroupModeParams{100, 101};
    p.maskType = MaskType::TOP_LEFT_CAUSAL;
    // qTiles = ceil(2048/256) = 8; tgDiv = 2; gdz = 4.
    const auto lp = computeFwdLaunchParams(p);
    EXPECT_EQ(lp.gridDimX, 16U); // nhead
    EXPECT_EQ(lp.gridDimY, 2U); // batch
    EXPECT_EQ(lp.gridDimZ, 4U);
    EXPECT_EQ(lp.blockDimX, 512U);
}

// AITER's gfx950 bf16 hd256 kernel does not merge causal Q-tiles (tg_div=1 in
// get_grid_dim) and launches 256 threads in group mode (bdx in fmha_fwd_v3).
TEST(TestSdpaFwdPlanGridMath, GroupHd256Bf16Gfx950CausalUsesTgDivOneAnd256BlockDim)
{
    auto p = makeHd256Bf16Gfx950Params();
    p.group = SdpaFwdGroupModeParams{100, 101};
    p.maskType = MaskType::TOP_LEFT_CAUSAL;
    // qTiles = ceil(1024/128) = 8; tgDiv = 1; gdz = 8.
    const auto lp = computeFwdLaunchParams(p);
    EXPECT_EQ(lp.gridDimX, 16U); // nhead
    EXPECT_EQ(lp.gridDimY, 2U); // batch
    EXPECT_EQ(lp.gridDimZ, 8U);
    EXPECT_EQ(lp.blockDimX, 256U);
}

// The 256-thread launch is group-mode only; batch mode keeps 512 threads and tgDiv=1.
TEST(TestSdpaFwdPlanGridMath, BatchHd256Bf16Gfx950CausalUsesTgDivOneAnd512BlockDim)
{
    auto p = makeHd256Bf16Gfx950Params();
    p.maskType = MaskType::TOP_LEFT_CAUSAL;
    // qTiles = ceil(1024/128) = 8; tgDiv = 1; gdx = 8.
    const auto lp = computeFwdLaunchParams(p);
    EXPECT_EQ(lp.gridDimX, 8U);
    EXPECT_EQ(lp.gridDimY, 16U); // nhead
    EXPECT_EQ(lp.gridDimZ, 2U); // batch
    EXPECT_EQ(lp.blockDimX, 512U);
}

// AITER keys both rules on bf16; fp8 hd256 on gfx950 keeps tile merging and 512 threads.
TEST(TestSdpaFwdPlanGridMath, GroupHd256Fp8Gfx950CausalKeepsTgDivTwoAnd512BlockDim)
{
    auto p = makeHd256Bf16Gfx950Params();
    p.inBytesPerElement = 1U;
    p.group = SdpaFwdGroupModeParams{100, 101};
    p.maskType = MaskType::TOP_LEFT_CAUSAL;
    // qTiles = 8; tgDiv = 2; gdz = 4.
    const auto lp = computeFwdLaunchParams(p);
    EXPECT_EQ(lp.gridDimZ, 4U);
    EXPECT_EQ(lp.blockDimX, 512U);
}

// =============================================================================
// s_seq_len / Q-tile grid invariant across every registry row (batch and group)
// =============================================================================
//
// The gfx942 hd192x128 causal group kernel computes its Q-tile index as
// ceil(s_seq_len / 128) - 1 - blockIdx.z, so a kernarg s_seq_len that disagrees with the
// grid's source leaves tiles unwritten or writes the wrong rows. The other group kernels
// either overwrite s_seq_len from the seqstart table or (gfx950 bf16 hd256 pair, see
// SdpaFwdArgsBuilder.hpp) use it only for provisional buffer sizes. Batch-mode rows share
// the same seqLenQ coupling between s_seq_len and their Q-tile grid dimension (gridDimX,
// or gridDimY for gfx942 hd192x128). Pinning the invariant for every registry row ensures
// a future row or a max_total_seq_len_q wiring cannot split the two values.

namespace
{

// Q-tile divisor the launch rule applies to a registry row, written out from the
// kernels' side: causal rows merge head/tail tiles (2) except hd192x128/gfx942 (no
// tgDiv halving in batch or group mode) and bf16 hd256/gfx950 (tgDiv=1).
unsigned int expectedQTileDiv(const fmha_v3_fwdConfig& row)
{
    const bool causal = row.mask != static_cast<int>(MaskType::NO_MASK);
    const bool isHd192x128Gfx942 = row.arch == "gfx942" && row.hdim_q == 192 && row.hdim_v == 128;
    const bool isHd256Bf16Gfx950 = row.arch == "gfx950" && row.hdim_q == 256 && row.dtype == "bf16";
    return (causal && !isHd192x128Gfx942 && !isHd256Bf16Gfx950) ? 2U : 1U;
}

unsigned int ceilDiv(unsigned int numerator, unsigned int denominator)
{
    return (numerator + denominator - 1U) / denominator;
}

bool isGroupRowOf(const fmha_v3_fwdConfig& row,
                  const std::string& arch,
                  int hdimQ,
                  int hdimV,
                  const std::string& dtype,
                  MaskType mask)
{
    return row.mode == hip_kernel_provider_common::BatchMode::GROUP && row.arch == arch
           && row.hdim_q == hdimQ && row.hdim_v == hdimV && row.dtype == dtype
           && row.mask == static_cast<int>(mask);
}

} // namespace

TEST(TestSdpaFwdPlanGridMath, QTileGridDimMatchesCeilOfKernelArgSeqLenForEveryRegistryRow)
{
    constexpr int64_t K_OUT_UID = 1;
    constexpr int64_t K_Q_UID = 2;
    constexpr int64_t K_K_UID = 3;
    constexpr int64_t K_V_UID = 4;
    constexpr int64_t K_Q_OFFSET_UID = 100;
    constexpr int64_t K_KV_OFFSET_UID = 101;
    const std::vector<hipdnnPluginDeviceBuffer_t> buffers = [&] {
        std::vector<hipdnnPluginDeviceBuffer_t> result;
        for(const int64_t uid :
            {K_OUT_UID, K_Q_UID, K_K_UID, K_V_UID, K_Q_OFFSET_UID, K_KV_OFFSET_UID})
        {
            hipdnnPluginDeviceBuffer_t buffer{};
            buffer.uid = uid;
            result.push_back(buffer);
        }
        return result;
    }();

    // Includes lengths that are not multiples of any tile size (ts_qo is 128 or 256).
    constexpr std::array<unsigned int, 9> K_SEQ_LENS{
        1U, 127U, 128U, 129U, 255U, 256U, 257U, 385U, 600U};

    size_t batchRows = 0;
    size_t groupRows = 0;
    size_t tgDivOneCausalGroupRows = 0;
    bool sawGfx942Hd192x128CausalGroup = false;
    bool sawGfx950Hd256Bf16Group = false;
    bool sawGfx950Hd256Bf16CausalGroup = false;

    for(const auto& [key, row] : cfg_fmha_fwd)
    {
        const bool isGroup = row.mode == hip_kernel_provider_common::BatchMode::GROUP;
        const bool isHd192x128Gfx942
            = row.arch == "gfx942" && row.hdim_q == 192 && row.hdim_v == 128;
        const unsigned int qTileDiv = expectedQTileDiv(row);
        const auto tileSize = static_cast<unsigned int>(row.ts_qo);
        const bool causal = row.mask != static_cast<int>(MaskType::NO_MASK);

        if(isGroup)
        {
            ++groupRows;
            tgDivOneCausalGroupRows += (causal && qTileDiv == 1U) ? 1U : 0U;
            sawGfx942Hd192x128CausalGroup
                |= isGroupRowOf(row, "gfx942", 192, 128, "bf16", MaskType::BOTTOM_RIGHT_CAUSAL);
            sawGfx950Hd256Bf16Group
                |= isGroupRowOf(row, "gfx950", 256, 256, "bf16", MaskType::NO_MASK);
            sawGfx950Hd256Bf16CausalGroup
                |= isGroupRowOf(row, "gfx950", 256, 256, "bf16", MaskType::BOTTOM_RIGHT_CAUSAL);
        }
        else
        {
            ++batchRows;
        }

        for(const unsigned int seqLen : K_SEQ_LENS)
        {
            SCOPED_TRACE(row.knl_name + " seqLenQ=" + std::to_string(seqLen));

            SdpaFwdParams p{};
            p.oUid = K_OUT_UID;
            p.qUid = K_Q_UID;
            p.kUid = K_K_UID;
            p.vUid = K_V_UID;
            if(isGroup)
            {
                p.group = SdpaFwdGroupModeParams{K_Q_OFFSET_UID, K_KV_OFFSET_UID};
            }
            p.inBytesPerElement = row.dtype == "bf16" ? 2U : 1U;
            p.batchSize = 3U;
            p.numHeadsQ = 8U;
            p.numHeadsKv = 8U;
            p.seqLenQ = seqLen;
            p.seqLenKv = 700U;
            p.headDimQk = static_cast<unsigned int>(row.hdim_q);
            p.headDimV = static_cast<unsigned int>(row.hdim_v);
            p.tileSizeQo = tileSize;
            p.archString = row.arch;
            p.maskType = static_cast<MaskType>(row.mask);

            const auto args
                = buildFwdKernelArgs(p, buffers.data(), static_cast<uint32_t>(buffers.size()));
            const auto lp = computeFwdLaunchParams(p);
            const unsigned int expectedQTileGrid
                = ceilDiv(ceilDiv(args.s_seq_len, tileSize), qTileDiv);

            if(isGroup)
            {
                EXPECT_EQ(lp.gridDimX, p.numHeadsQ);
                EXPECT_EQ(lp.gridDimY, p.batchSize);
                EXPECT_EQ(lp.gridDimZ, expectedQTileGrid);
            }
            else if(isHd192x128Gfx942)
            {
                EXPECT_EQ(lp.gridDimX, p.numHeadsQ);
                EXPECT_EQ(lp.gridDimY, expectedQTileGrid);
                EXPECT_EQ(lp.gridDimZ, p.batchSize);
            }
            else
            {
                EXPECT_EQ(lp.gridDimX, expectedQTileGrid);
                EXPECT_EQ(lp.gridDimY, p.numHeadsQ);
                EXPECT_EQ(lp.gridDimZ, p.batchSize);
            }
        }
    }

    // The rows that depend on the invariant (gfx942 hd192x128 causal group) or were added
    // with tgDiv=1 (gfx950 bf16 hd256 group pair) must be in the registry, or this test
    // would pass vacuously after a registry change.
    EXPECT_GT(batchRows, 0U);
    EXPECT_GT(groupRows, 0U);
    EXPECT_TRUE(sawGfx942Hd192x128CausalGroup);
    EXPECT_TRUE(sawGfx950Hd256Bf16Group);
    EXPECT_TRUE(sawGfx950Hd256Bf16CausalGroup);
    // Causal group rows that keep tgDiv=1: gfx942 hd192x128 causal group, gfx950 bf16 hd256
    // causal group.
    EXPECT_GE(tgDivOneCausalGroupRows, 2U);
}

// =============================================================================
// tune_opt tests
// =============================================================================

TEST(TestSdpaFwdPlanTuneOpt, NoMaskAlwaysReturns5)
{
    auto p = makeHd128Params();
    const auto lp = computeFwdLaunchParams(p);
    EXPECT_EQ(lp.tuneOpt, 5U);
}

TEST(TestSdpaFwdPlanTuneOpt, NoMaskReturns5EvenWithNonAlignedHeads)
{
    auto p = makeHd128Params();
    p.numHeadsQ = 7U; // not 8-aligned, but no mask → no downgrade
    const auto lp = computeFwdLaunchParams(p);
    EXPECT_EQ(lp.tuneOpt, 5U);
}

TEST(TestSdpaFwdPlanTuneOpt, CausalWith8AlignedHeadsAndShortSeqReturns5)
{
    auto p = makeHd128Params();
    p.maskType = MaskType::TOP_LEFT_CAUSAL;
    p.numHeadsQ = 8U;
    p.seqLenQ = 4096U; // <= 16384
    const auto lp = computeFwdLaunchParams(p);
    EXPECT_EQ(lp.tuneOpt, 5U);
}

TEST(TestSdpaFwdPlanTuneOpt, CausalWithNonAlignedHeadsDowngradesTo3)
{
    auto p = makeHd128Params();
    p.maskType = MaskType::TOP_LEFT_CAUSAL;
    p.numHeadsQ = 7U; // not 8-aligned → downgrade
    const auto lp = computeFwdLaunchParams(p);
    EXPECT_EQ(lp.tuneOpt, 3U);
}

TEST(TestSdpaFwdPlanTuneOpt, CausalWithSeqLenOver16KDowngradesTo3)
{
    auto p = makeHd128Params();
    p.maskType = MaskType::TOP_LEFT_CAUSAL;
    p.numHeadsQ = 16U; // 8-aligned
    p.seqLenQ = 16385U; // > 16384 → downgrade
    const auto lp = computeFwdLaunchParams(p);
    EXPECT_EQ(lp.tuneOpt, 3U);
}

TEST(TestSdpaFwdPlanTuneOpt, CausalWithSeqLenExactly16KReturns5)
{
    auto p = makeHd128Params();
    p.maskType = MaskType::TOP_LEFT_CAUSAL;
    p.numHeadsQ = 16U;
    p.seqLenQ = 16384U; // boundary: 16384 is not > 16384
    const auto lp = computeFwdLaunchParams(p);
    EXPECT_EQ(lp.tuneOpt, 5U);
}

TEST(TestSdpaFwdPlanTuneOpt, Hd192x128Gfx942AlwaysReturns0)
{
    auto p = makeHd192x128Params();
    const auto lp = computeFwdLaunchParams(p);
    EXPECT_EQ(lp.tuneOpt, 0U);
}

TEST(TestSdpaFwdPlanTuneOpt, Hd192x128Gfx950KeepsDefault5)
{
    auto p = makeHd192x128Gfx950Params();
    const auto lp = computeFwdLaunchParams(p);
    EXPECT_EQ(lp.tuneOpt, 5U);
}

// =============================================================================
// gfx950 hd192x128 tests — blockDimX=256 but no grid swap
// =============================================================================

TEST(TestSdpaFwdPlanGridMath, Hd192x128Gfx950Uses256BlockDim)
{
    auto p = makeHd192x128Gfx950Params();
    const auto lp = computeFwdLaunchParams(p);
    EXPECT_EQ(lp.blockDimX, 256U);
}

TEST(TestSdpaFwdPlanGridMath, Hd192x128Gfx950DoesNotSwapGridDimXY)
{
    auto p = makeHd192x128Gfx950Params();
    // 2048/128 = 16 tiles, no swap → X=tiles, Y=numHeadsQ
    const auto lp = computeFwdLaunchParams(p);
    EXPECT_EQ(lp.gridDimX, 16U); // tiles (not swapped)
    EXPECT_EQ(lp.gridDimY, 16U); // numHeadsQ
    EXPECT_EQ(lp.gridDimZ, 2U);
}
