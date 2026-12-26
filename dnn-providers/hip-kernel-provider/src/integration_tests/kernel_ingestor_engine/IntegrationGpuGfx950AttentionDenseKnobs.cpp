// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENABLE_SDPA)

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <ostream>
#include <set>
#include <string>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

#include <gtest/gtest.h>

#include <hipdnn_backend.h>
#include <hipdnn_data_sdk/utilities/PlatformUtils.hpp>
#include <hipdnn_frontend/Graph.hpp>
#include <hipdnn_frontend/knob/Knob.hpp>
#include <hipdnn_frontend/knob/KnobSetting.hpp>
#include <hipdnn_plugin_sdk/ingestor/Descriptors.hpp>
#include <hipdnn_test_sdk/utilities/LogRecorder.hpp>
#include <hipdnn_test_sdk/utilities/TestUtilities.hpp>

#include "../IntegrationGraphVerificationHarness.hpp"
#include "IngestorIntegrationSupport.hpp"
#include "ScopedPluginLogCapture.hpp"

using namespace hipdnn_frontend;
using namespace hipdnn_frontend::graph;
using namespace hip_kernel_provider::test_utilities;

/**
 * @file IntegrationGpuGfx950AttentionDenseKnobs.cpp
 * @brief The block_m/block_n knobs of hipkernel:Gfx950AttentionDense, end to end through
 *        the frontend on a gfx950 device: a forced tile selects exactly its kernel, that
 *        kernel launches with its own geometry and computes what the CPU reference
 *        computes, and a knob pair no kernel has is refused before any plan exists.
 *
 * Each expected kernel id is resolved at run time from the production descriptors by
 * expectedKernelId().
 *
 * A cold case expects whatever ranks the catalog in the shipped configuration. Since the
 * trained gfx950 rankers were promoted that is a trained model, not preferredTile, and the
 * two disagree on a few shapes (see Cold_MmaBfloat16). Promoting or retraining a model can
 * therefore move a cold expectation; a forced one it cannot touch.
 *
 * A forced case is guarded by the candidate count, not by which tile wins. Every forced
 * case asserts the selection logged "at rank 0 from 1 candidate(s)": the knob filter is
 * what leaves one candidate, so a knob that never reached the plugin leaves the shape's
 * several matching tiles and fails that line whatever it then ranks first. The tile id is
 * checked too, but it is not what catches a lost knob.
 *
 * What this would MISS is a shape only one catalog tile divides, where the count is 1 with
 * or without the knob. No case here is one: the narrowest, D128_Bm256Bn32 at Skv 480,
 * still has two tiles because both block_m values divide its query length.
 *
 * Three cases were given a longer query length so their forced tile also differs from the
 * tile the shape wins cold, which makes the id check independently meaningful. That
 * changes no (head size, dtype, causal, tile) class, because selection does not read
 * sequence length into the class.
 */
namespace hip_kernel_provider::kernel_ingestor_engine::integration
{

namespace
{

constexpr ServedEngine ENGINE{"hipkernel:Gfx950AttentionDense", "gfx950"};

constexpr const char* BLOCK_M_KNOB = "block_m";
constexpr const char* BLOCK_N_KNOB = "block_n";

// The knob case that the save and load cases build. Its graph sets the scale 1/sqrt(64), so a
// loaded plan that applies the default scale 1.0 fails the comparison.
constexpr const char* SAVE_LOAD_CASE = "D64_Bm128Bn64";
// The ALiBi knob case the save and load cases build: GQA with a non-power-of-two Hq and
// Sq != Skv. Its plan saves under the alibi contract; one saved under v2 would be refused
// on load, because its code object takes the slopes pointer v2 does not pass.
constexpr const char* ALIBI_SAVE_LOAD_CASE = "Alibi_D128_Bf16Hq40Kv8_Sq256Skv384";

// The bias knob cases the save and load cases build, both with B = 2: a full
// [B, Hq, Sq, Skv] bias, and a [B, 1, Sq, Skv] bias whose head axis broadcasts through
// stride 0 between two nonzero strides. A key-row bias saves only zero strides, so its
// round trip could not show a stride read from another axis.
constexpr const char* BIAS_SAVE_LOAD_CASE = "Bias_D64_Bf16Causal_Full";
constexpr const char* BROADCAST_BIAS_SAVE_LOAD_CASE = "Bias_D128_Fp16Causal_PerBatch";

using Mask = SdpaMask;
using GraphShape = IngestorSdpaGraphSpec;
using BiasLayout = IngestorSdpaBias;

struct Tile
{
    int64_t blockM;
    int64_t blockN;
};

/// One graph and the tile the engine must serve it with. A forced case sets block_m and
/// block_n to the tile; a cold case sets no knob, and the tile is the one the engine's own
/// ranking picks.
struct KnobCase
{
    const char* name;
    GraphShape shape;
    bool forced;
    Tile tile;
};

/// One graph and a knob pair whose values the engine advertises for it one by one while
/// no kernel it admits carries both.
struct UnsatisfiableCase
{
    const char* name;
    GraphShape shape;
    Tile forcedTile;
};

// NOLINTNEXTLINE(readability-identifier-naming) -- gtest customization point
void PrintTo(const KnobCase& knobCase, std::ostream* os)
{
    *os << knobCase.name;
}

// NOLINTNEXTLINE(readability-identifier-naming) -- gtest customization point
void PrintTo(const UnsatisfiableCase& unsatisfiableCase, std::ostream* os)
{
    *os << unsatisfiableCase.name;
}

constexpr GraphShape makeShape(DataType dataType,
                               int64_t headSize,
                               int64_t queryHeads,
                               int64_t kvHeads,
                               Mask mask,
                               DataType mmaCoreMode,
                               int64_t batch,
                               int64_t seqQ,
                               int64_t seqKv)
{
    return {dataType, headSize, queryHeads, kvHeads, mask, batch, seqQ, seqKv, 0, mmaCoreMode};
}

GraphShape withoutScale(GraphShape shape)
{
    shape.omitScale = true;
    return shape;
}

GraphShape withScale(GraphShape shape, float scale)
{
    shape.scaleOverride = scale;
    return shape;
}

GraphShape withAlibi(GraphShape shape)
{
    shape.alibi = true;
    return shape;
}

GraphShape withBias(GraphShape shape, BiasLayout bias)
{
    shape.bias = bias;
    return shape;
}

/// Forced (tile, head size) pairs and cold cases first; then one case for each remaining
/// catalog head configuration, in ascending (head size, Hq, Hkv) order at B=1, Sq=Skv=256;
/// then further cases until every (head size, dtype, causal, tile) class the catalog compiles
/// runs at least once; then cold cases of an fp16 graph with an explicit mma_core_mode; then
/// two forced cases with no attn_scale_value and one with a non-default attn_scale_value;
/// then one case per additive-bias class, each bias layout twice (the ALiBi rows are
/// alibiKnobCases()). Within them: bounds on both corners and both deprecated flags, fp16 and bf16,
/// MHA, GQA and MQA, and forced cases with B > 1 and Sq != Skv.
std::vector<KnobCase> knobCases()
{
    constexpr auto FP16 = DataType::HALF;
    constexpr auto BF16 = DataType::BFLOAT16;
    constexpr auto MMA_UNSET = DataType::NOT_SET;
    constexpr bool FORCED = true;
    constexpr bool COLD = false;
    return {
        // D64: all seven legal tiles.
        {"D64_Bm128Bn32",
         makeShape(BF16, 64, 8, 8, Mask::NO_MASK, MMA_UNSET, 1, 256, 256),
         FORCED,
         Tile{128, 32}},
        {"D64_Bm128Bn64",
         makeShape(FP16, 64, 16, 2, Mask::BOUNDS_TOP_LEFT, MMA_UNSET, 2, 128, 256),
         FORCED,
         Tile{128, 64}},
        // Sq 1024 rather than 384: D64 non-causal takes block_m 256 from 1024, so the
        // cold winner is 256/128 and forcing 128/128 is a knob this case can miss.
        {"D64_Bm128Bn128",
         makeShape(BF16, 64, 8, 1, Mask::NO_MASK, MMA_UNSET, 2, 1024, 128),
         FORCED,
         Tile{128, 128}},
        {"D64_Bm256Bn32",
         makeShape(FP16, 64, 8, 8, Mask::CAUSAL_MASK_FLAG, MMA_UNSET, 1, 256, 256),
         FORCED,
         Tile{256, 32}},
        {"D64_Bm256Bn128",
         makeShape(BF16, 64, 16, 16, Mask::BOUNDS_BOTTOM_RIGHT, MMA_UNSET, 1, 256, 256),
         FORCED,
         Tile{256, 128}},
        {"D64_Bm256Bn256",
         makeShape(FP16, 64, 12, 12, Mask::NO_MASK, MMA_UNSET, 1, 512, 256),
         FORCED,
         Tile{256, 256}},
        // 256/64, which every shape won cold under the shape-blind scorer. preferredTile()
        // sends this shape elsewhere now, so the forced tile differs from the cold winner
        // and the case does catch a knob that never reached the plugin.
        {"D64_Bm256Bn64",
         makeShape(BF16, 64, 10, 10, Mask::BOUNDS_BOTTOM_RIGHT, MMA_UNSET, 1, 256, 256),
         FORCED,
         Tile{256, 64}},
        // D128: all six legal tiles.
        {"D128_Bm128Bn32",
         makeShape(FP16, 128, 8, 2, Mask::BOUNDS_BOTTOM_RIGHT, MMA_UNSET, 1, 256, 256),
         FORCED,
         Tile{128, 32}},
        {"D128_Bm128Bn64",
         makeShape(BF16, 128, 8, 1, Mask::CAUSAL_MASK_BOTTOM_RIGHT_FLAG, MMA_UNSET, 1, 128, 128),
         FORCED,
         Tile{128, 64}},
        // Sq 256 rather than 128, keeping Sq < Skv: block_m 256 then divides the query
        // length, so the cold winner is 256/128 and differs from the forced tile.
        {"D128_Bm128Bn128",
         makeShape(FP16, 128, 4, 4, Mask::NO_MASK, MMA_UNSET, 3, 256, 384),
         FORCED,
         Tile{128, 128}},
        {"D128_Bm256Bn32",
         makeShape(BF16, 128, 16, 2, Mask::NO_MASK, MMA_UNSET, 2, 256, 480),
         FORCED,
         Tile{256, 32}},
        {"D128_Bm256Bn128",
         makeShape(BF16, 128, 9, 9, Mask::BOUNDS_BOTTOM_RIGHT, MMA_UNSET, 1, 256, 256),
         FORCED,
         Tile{256, 128}},
        // 256/64, which every shape won cold under the shape-blind scorer. preferredTile()
        // sends this shape elsewhere now, so the forced tile differs from the cold winner
        // and the case does catch a knob that never reached the plugin.
        {"D128_Bm256Bn64",
         makeShape(FP16, 128, 8, 8, Mask::NO_MASK, MMA_UNSET, 1, 256, 256),
         FORCED,
         Tile{256, 64}},
        {"Cold_MmaHalf",
         makeShape(BF16, 64, 16, 2, Mask::BOUNDS_TOP_LEFT, FP16, 2, 256, 512),
         COLD,
         Tile{128, 128}},
        // The trained gfx950 ranker takes this one and Cold_D128Hq8Kv8_Bf16NoMask below
        // somewhere the native rule does not (it wants 128/128 here). Both shapes are
        // D128 non-causal, the cohort §6 of the case study calls the weak one, and
        // neither was in the case study's sweep. The ranker's own corpus does measure that
        // cohort at short sequence lengths, and 128/64 is the faster of 128/64 and 128/128
        // there, so these two pins follow the retrained model. What is checked is that
        // the pick is correct: the CPU reference compare runs either way.
        {"Cold_MmaBfloat16",
         makeShape(BF16, 128, 8, 1, Mask::NO_MASK, BF16, 3, 384, 256),
         COLD,
         Tile{128, 64}},
        {"Cold_CausalBottomRightFlag",
         makeShape(FP16, 64, 8, 8, Mask::CAUSAL_MASK_BOTTOM_RIGHT_FLAG, MMA_UNSET, 2, 512, 512),
         COLD,
         Tile{128, 128}},
        {"Cold_D128Heads9",
         makeShape(BF16, 128, 9, 9, Mask::BOUNDS_BOTTOM_RIGHT, MMA_UNSET, 2, 256, 256),
         COLD,
         Tile{128, 64}},
        // One case for each catalog head configuration the cases above leave out, at
        // Sq=Skv=256. These were authored when the cold winner there was 256/64 for every
        // shape, so no forced tile coincided with it; selection now reads the shape and
        // some of them do (see the file comment). Dtype, mask and tile are chosen, not
        // rotated: together with the rows around them they run every (head size, dtype,
        // causal, tile) class the catalog compiles, which is why the shapes stay put.
        {"D64_Hq20Kv20_Bm128Bn64",
         makeShape(BF16, 64, 20, 20, Mask::NO_MASK, MMA_UNSET, 1, 256, 256),
         FORCED,
         Tile{128, 64}},
        {"D64_Hq32Kv4_Bm256Bn32",
         makeShape(BF16, 64, 32, 4, Mask::NO_MASK, MMA_UNSET, 1, 256, 256),
         FORCED,
         Tile{256, 32}},
        {"D64_Hq32Kv8_Bm256Bn128",
         makeShape(BF16, 64, 32, 8, Mask::NO_MASK, MMA_UNSET, 1, 256, 256),
         FORCED,
         Tile{256, 128}},
        {"D64_Hq32Kv32_Bm256Bn256",
         makeShape(BF16, 64, 32, 32, Mask::NO_MASK, MMA_UNSET, 1, 256, 256),
         FORCED,
         Tile{256, 256}},
        {"D64_Hq64Kv8_Bm128Bn32",
         makeShape(BF16, 64, 64, 8, Mask::BOUNDS_TOP_LEFT, MMA_UNSET, 1, 256, 256),
         FORCED,
         Tile{128, 32}},
        {"D64_Hq128Kv128_Bm128Bn64",
         makeShape(BF16, 64, 128, 128, Mask::BOUNDS_BOTTOM_RIGHT, MMA_UNSET, 1, 256, 256),
         FORCED,
         Tile{128, 64}},
        {"D128_Hq16Kv16_Bm128Bn64",
         makeShape(BF16, 128, 16, 16, Mask::NO_MASK, MMA_UNSET, 1, 256, 256),
         FORCED,
         Tile{128, 64}},
        {"D128_Hq24Kv24_Bm128Bn128",
         makeShape(BF16, 128, 24, 24, Mask::NO_MASK, MMA_UNSET, 1, 256, 256),
         FORCED,
         Tile{128, 128}},
        {"D128_Hq28Kv4_Bm256Bn128",
         makeShape(BF16, 128, 28, 4, Mask::NO_MASK, MMA_UNSET, 1, 256, 256),
         FORCED,
         Tile{256, 128}},
        {"D128_Hq32Kv4_Bm128Bn32",
         makeShape(BF16, 128, 32, 4, Mask::CAUSAL_MASK_FLAG, MMA_UNSET, 1, 256, 256),
         FORCED,
         Tile{128, 32}},
        {"D128_Hq32Kv8_Bm128Bn128",
         makeShape(BF16, 128, 32, 8, Mask::CAUSAL_MASK_BOTTOM_RIGHT_FLAG, MMA_UNSET, 1, 256, 256),
         FORCED,
         Tile{128, 128}},
        {"D128_Hq32Kv32_Bm256Bn32",
         makeShape(BF16, 128, 32, 32, Mask::BOUNDS_TOP_LEFT, MMA_UNSET, 1, 256, 256),
         FORCED,
         Tile{256, 32}},
        {"D128_Hq40Kv8_Bm128Bn32",
         makeShape(FP16, 128, 40, 8, Mask::NO_MASK, MMA_UNSET, 1, 256, 256),
         FORCED,
         Tile{128, 32}},
        {"D128_Hq40Kv10_Bm128Bn64",
         makeShape(FP16, 128, 40, 10, Mask::NO_MASK, MMA_UNSET, 1, 256, 256),
         FORCED,
         Tile{128, 64}},
        {"D128_Hq40Kv40_Bm256Bn32",
         makeShape(FP16, 128, 40, 40, Mask::NO_MASK, MMA_UNSET, 1, 256, 256),
         FORCED,
         Tile{256, 32}},
        {"D128_Hq48Kv8_Bm256Bn128",
         makeShape(FP16, 128, 48, 8, Mask::NO_MASK, MMA_UNSET, 1, 256, 256),
         FORCED,
         Tile{256, 128}},
        {"D128_Hq64Kv4_Bm128Bn64",
         makeShape(FP16, 128, 64, 4, Mask::BOUNDS_BOTTOM_RIGHT, MMA_UNSET, 1, 256, 256),
         FORCED,
         Tile{128, 64}},
        {"D128_Hq64Kv8_Bm128Bn128",
         makeShape(FP16, 128, 64, 8, Mask::CAUSAL_MASK_FLAG, MMA_UNSET, 1, 256, 256),
         FORCED,
         Tile{128, 128}},
        {"D128_Hq64Kv64_Bm256Bn32",
         makeShape(FP16, 128, 64, 64, Mask::CAUSAL_MASK_BOTTOM_RIGHT_FLAG, MMA_UNSET, 1, 256, 256),
         FORCED,
         Tile{256, 32}},
        {"D128_Hq96Kv8_Bm256Bn128",
         makeShape(FP16, 128, 96, 8, Mask::BOUNDS_TOP_LEFT, MMA_UNSET, 1, 256, 256),
         FORCED,
         Tile{256, 128}},
        {"D128_Hq128Kv8_Bm128Bn32",
         makeShape(FP16, 128, 128, 8, Mask::BOUNDS_BOTTOM_RIGHT, MMA_UNSET, 1, 256, 256),
         FORCED,
         Tile{128, 32}},
        // The remaining D64 classes: there are more D64 classes than D64 head configurations.
        {"D64_Hq8Kv1_Bm128Bn128",
         makeShape(BF16, 64, 8, 1, Mask::CAUSAL_MASK_FLAG, MMA_UNSET, 1, 256, 256),
         FORCED,
         Tile{128, 128}},
        {"D64_Hq8Kv8_Bm256Bn32",
         makeShape(BF16, 64, 8, 8, Mask::CAUSAL_MASK_BOTTOM_RIGHT_FLAG, MMA_UNSET, 1, 256, 256),
         FORCED,
         Tile{256, 32}},
        {"D64_Hq10Kv10_Bm256Bn256",
         makeShape(BF16, 64, 10, 10, Mask::BOUNDS_TOP_LEFT, MMA_UNSET, 1, 256, 256),
         FORCED,
         Tile{256, 256}},
        {"D64_Hq12Kv12_Bm128Bn64",
         makeShape(FP16, 64, 12, 12, Mask::NO_MASK, MMA_UNSET, 1, 256, 256),
         FORCED,
         Tile{128, 64}},
        // Sq 1024 rather than 256, for the same reason as D64_Bm128Bn128 above.
        {"D64_Hq16Kv2_Bm128Bn128",
         makeShape(FP16, 64, 16, 2, Mask::NO_MASK, MMA_UNSET, 1, 1024, 256),
         FORCED,
         Tile{128, 128}},
        {"D64_Hq16Kv16_Bm256Bn32",
         makeShape(FP16, 64, 16, 16, Mask::NO_MASK, MMA_UNSET, 1, 256, 256),
         FORCED,
         Tile{256, 32}},
        {"D64_Hq20Kv20_Bm256Bn128",
         makeShape(FP16, 64, 20, 20, Mask::NO_MASK, MMA_UNSET, 1, 256, 256),
         FORCED,
         Tile{256, 128}},
        {"D64_Hq8Kv1_Bm128Bn32",
         makeShape(FP16, 64, 8, 1, Mask::BOUNDS_BOTTOM_RIGHT, MMA_UNSET, 1, 256, 256),
         FORCED,
         Tile{128, 32}},
        {"D64_Hq8Kv8_Bm128Bn128",
         makeShape(FP16, 64, 8, 8, Mask::CAUSAL_MASK_FLAG, MMA_UNSET, 1, 256, 256),
         FORCED,
         Tile{128, 128}},
        {"D64_Hq10Kv10_Bm256Bn128",
         makeShape(FP16, 64, 10, 10, Mask::CAUSAL_MASK_BOTTOM_RIGHT_FLAG, MMA_UNSET, 1, 256, 256),
         FORCED,
         Tile{256, 128}},
        {"D64_Hq12Kv12_Bm256Bn256",
         makeShape(FP16, 64, 12, 12, Mask::BOUNDS_TOP_LEFT, MMA_UNSET, 1, 256, 256),
         FORCED,
         Tile{256, 256}},
        // The 256/64 and 128/32 classes a cold case used to reach for free. 256/64 was the
        // cold winner at Sq=Skv=256 under the shape-blind scorer, so the cold cases below
        // covered these classes as a side effect of selection. preferredTile() reads the
        // shape now, the winners moved, and the classes were left uncovered until
        // CoversEveryCatalogKernelClass said so. They are forced here instead: a coverage
        // table that depends on what the scorer picks stops covering the moment it changes.
        {"D64_Hq16Kv16_Bf16NoMask_Bm256Bn64",
         makeShape(BF16, 64, 16, 16, Mask::NO_MASK, MMA_UNSET, 1, 256, 256),
         FORCED,
         Tile{256, 64}},
        {"D64_Hq8Kv8_Fp16NoMask_Bm128Bn32",
         makeShape(FP16, 64, 8, 8, Mask::NO_MASK, MMA_UNSET, 1, 256, 256),
         FORCED,
         Tile{128, 32}},
        {"D64_Hq12Kv4_Fp16NoMask_Bm256Bn64",
         makeShape(FP16, 64, 12, 4, Mask::NO_MASK, MMA_UNSET, 1, 256, 256),
         FORCED,
         Tile{256, 64}},
        {"D64_Hq16Kv8_Fp16Causal_Bm256Bn64",
         makeShape(FP16, 64, 16, 8, Mask::BOUNDS_TOP_LEFT, MMA_UNSET, 1, 256, 256),
         FORCED,
         Tile{256, 64}},
        {"D128_Hq8Kv8_Bf16NoMask_Bm128Bn32",
         makeShape(BF16, 128, 8, 8, Mask::NO_MASK, MMA_UNSET, 1, 256, 256),
         FORCED,
         Tile{128, 32}},
        {"D128_Hq16Kv4_Bf16NoMask_Bm256Bn64",
         makeShape(BF16, 128, 16, 4, Mask::NO_MASK, MMA_UNSET, 1, 256, 256),
         FORCED,
         Tile{256, 64}},
        {"D128_Hq24Kv8_Bf16Causal_Bm256Bn64",
         makeShape(BF16, 128, 24, 8, Mask::BOUNDS_TOP_LEFT, MMA_UNSET, 1, 256, 256),
         FORCED,
         Tile{256, 64}},
        {"D128_Hq32Kv8_Fp16Causal_Bm256Bn64",
         makeShape(FP16, 128, 32, 8, Mask::BOUNDS_BOTTOM_RIGHT, MMA_UNSET, 1, 256, 256),
         FORCED,
         Tile{256, 64}},
        // The same three graphs as cold cases, which now assert where the shipped ranker
        // sends a non-causal shape at Sq=Skv=256 rather than standing in for the classes
        // above. On gfx950 that ranker is a trained model, so the third case below differs
        // from what preferredTile alone would pick.
        {"Cold_D64Hq8Kv8_Bf16NoMask",
         makeShape(BF16, 64, 8, 8, Mask::NO_MASK, MMA_UNSET, 1, 256, 256),
         COLD,
         Tile{128, 128}},
        {"Cold_D64Hq16Kv16_Fp16NoMask",
         makeShape(FP16, 64, 16, 16, Mask::NO_MASK, MMA_UNSET, 1, 256, 256),
         COLD,
         Tile{128, 128}},
        // Trained ranker again, where the native rule wants 256/128. See Cold_MmaBfloat16.
        {"Cold_D128Hq8Kv8_Bf16NoMask",
         makeShape(BF16, 128, 8, 8, Mask::NO_MASK, MMA_UNSET, 1, 256, 256),
         COLD,
         Tile{128, 64}},
        // An fp16 graph with each explicit mma_core_mode.
        {"Cold_Fp16MmaHalf",
         makeShape(FP16, 128, 16, 16, Mask::BOUNDS_TOP_LEFT, FP16, 2, 256, 512),
         COLD,
         Tile{128, 64}},
        {"Cold_Fp16MmaBfloat16",
         makeShape(FP16, 64, 32, 8, Mask::NO_MASK, BF16, 1, 384, 256),
         COLD,
         Tile{128, 128}},
        // No attn_scale_value: the CPU reference applies 1.0 (no scaling), so a kernel
        // launched with any other scale fails the comparison.
        {"D64_Bm256Bn64_NoScale",
         withoutScale(
             makeShape(BF16, 64, 10, 10, Mask::BOUNDS_BOTTOM_RIGHT, MMA_UNSET, 1, 256, 256)),
         FORCED,
         Tile{256, 64}},
        {"D128_Bm256Bn64_NoScale",
         withoutScale(makeShape(FP16, 128, 8, 8, Mask::NO_MASK, MMA_UNSET, 1, 256, 256)),
         FORCED,
         Tile{256, 64}},
        // A baked scale other than 1/sqrt(D) and 1.0: the engine must launch with the
        // graph's value, not a default.
        {"D128_Bm256Bn64_Scale2",
         withScale(makeShape(FP16, 128, 8, 8, Mask::NO_MASK, MMA_UNSET, 1, 256, 256), 2.0F),
         FORCED,
         Tile{256, 64}},
        // Additive bias: the catalog compiles it at 128/64 for every head size, dtype and
        // mask, so one case per class, each bias layout twice, forced and cold, with B > 1
        // and Sq != Skv among them, plus an Sq (384) that no 256 tile divides.
        {"Bias_D64_Bf16Causal_Full",
         withBias(makeShape(BF16, 64, 8, 8, Mask::BOUNDS_TOP_LEFT, MMA_UNSET, 2, 256, 256),
                  BiasLayout::FULL),
         FORCED,
         Tile{128, 64}},
        {"Bias_D64_Bf16NoMask_PerBatch",
         withBias(makeShape(BF16, 64, 16, 2, Mask::NO_MASK, MMA_UNSET, 2, 256, 512),
                  BiasLayout::PER_BATCH),
         COLD,
         Tile{128, 64}},
        {"Bias_D64_Fp16Causal_PerHead",
         withBias(makeShape(FP16, 64, 8, 1, Mask::CAUSAL_MASK_FLAG, MMA_UNSET, 1, 256, 256),
                  BiasLayout::PER_HEAD),
         COLD,
         Tile{128, 64}},
        {"Bias_D64_Fp16NoMask_KeyRow",
         withBias(makeShape(FP16, 64, 32, 8, Mask::NO_MASK, MMA_UNSET, 1, 512, 256),
                  BiasLayout::KEY_ROW),
         FORCED,
         Tile{128, 64}},
        {"Bias_D128_Bf16Causal_KeyRow",
         withBias(makeShape(BF16, 128, 16, 2, Mask::BOUNDS_BOTTOM_RIGHT, MMA_UNSET, 1, 256, 256),
                  BiasLayout::KEY_ROW),
         COLD,
         Tile{128, 64}},
        {"Bias_D128_Bf16NoMask_Full",
         withBias(makeShape(BF16, 128, 8, 8, Mask::NO_MASK, MMA_UNSET, 1, 256, 256),
                  BiasLayout::FULL),
         FORCED,
         Tile{128, 64}},
        {"Bias_D128_Fp16Causal_PerBatch",
         withBias(makeShape(FP16, 128, 32, 4, Mask::BOUNDS_TOP_LEFT, MMA_UNSET, 2, 256, 512),
                  BiasLayout::PER_BATCH),
         FORCED,
         Tile{128, 64}},
        {"Bias_D128_Fp16NoMask_PerHead",
         withBias(makeShape(FP16, 128, 4, 4, Mask::NO_MASK, MMA_UNSET, 1, 256, 768),
                  BiasLayout::PER_HEAD),
         COLD,
         Tile{128, 64}},
        {"Bias_D128_Bf16Causal_Sq384_Full",
         withBias(makeShape(BF16, 128, 8, 2, Mask::BOUNDS_TOP_LEFT, MMA_UNSET, 1, 384, 640),
                  BiasLayout::FULL),
         COLD,
         Tile{128, 64}},
    };
}

/// The ALiBi rows, apart so they instantiate as StandardAlibi: the test categories YAML tiers
/// a case by its instantiation prefix, and these device cases belong in standard, not quick.
std::vector<KnobCase> alibiKnobCases()
{
    constexpr auto FP16 = DataType::HALF;
    constexpr auto BF16 = DataType::BFLOAT16;
    constexpr auto MMA_UNSET = DataType::NOT_SET;
    constexpr bool FORCED = true;
    constexpr bool COLD = false;
    return {
        // ALiBi: one forced case per (head size, dtype, tile) class of the ALiBi satellite, plus
        // two cold cases. Non-power-of-two Hq takes hipDNN's second slope series for the heads
        // past the largest power of two. Both top-left causal spellings (bounds and the flag)
        // appear.
        {"Alibi_D64_Bf16Hq12_Bm128Bn64",
         withAlibi(makeShape(BF16, 64, 12, 12, Mask::BOUNDS_TOP_LEFT, MMA_UNSET, 2, 256, 256)),
         FORCED,
         Tile{128, 64}},
        {"Alibi_D64_Bf16Hq32Kv4_Bm128Bn32",
         withAlibi(makeShape(BF16, 64, 32, 4, Mask::BOUNDS_TOP_LEFT, MMA_UNSET, 2, 256, 256)),
         FORCED,
         Tile{128, 32}},
        {"Alibi_D64_Bf16Hq8Kv1_Bm128Bn128_Skv512",
         withAlibi(makeShape(BF16, 64, 8, 1, Mask::CAUSAL_MASK_FLAG, MMA_UNSET, 1, 256, 512)),
         FORCED,
         Tile{128, 128}},
        {"Alibi_D64_Bf16Hq16_Bm256Bn32",
         withAlibi(makeShape(BF16, 64, 16, 16, Mask::BOUNDS_TOP_LEFT, MMA_UNSET, 1, 256, 256)),
         FORCED,
         Tile{256, 32}},
        {"Alibi_D64_Bf16Hq20_Bm256Bn64",
         withAlibi(makeShape(BF16, 64, 20, 20, Mask::CAUSAL_MASK_FLAG, MMA_UNSET, 2, 256, 256)),
         FORCED,
         Tile{256, 64}},
        {"Alibi_D64_Bf16Hq32Kv8_Bm256Bn128",
         withAlibi(makeShape(BF16, 64, 32, 8, Mask::BOUNDS_TOP_LEFT, MMA_UNSET, 1, 256, 256)),
         FORCED,
         Tile{256, 128}},
        {"Alibi_D64_Bf16Hq10_Bm256Bn256",
         withAlibi(makeShape(BF16, 64, 10, 10, Mask::CAUSAL_MASK_FLAG, MMA_UNSET, 1, 256, 256)),
         FORCED,
         Tile{256, 256}},
        {"Alibi_D64_Fp16Hq16_Bm128Bn64",
         withAlibi(makeShape(FP16, 64, 16, 16, Mask::BOUNDS_TOP_LEFT, MMA_UNSET, 2, 256, 256)),
         FORCED,
         Tile{128, 64}},
        {"Alibi_D64_Fp16Hq20_Bm128Bn32",
         withAlibi(makeShape(FP16, 64, 20, 20, Mask::CAUSAL_MASK_FLAG, MMA_UNSET, 1, 256, 256)),
         FORCED,
         Tile{128, 32}},
        {"Alibi_D64_Fp16Hq32Kv8_Bm128Bn128",
         withAlibi(makeShape(FP16, 64, 32, 8, Mask::BOUNDS_TOP_LEFT, MMA_UNSET, 1, 256, 256)),
         FORCED,
         Tile{128, 128}},
        {"Alibi_D64_Fp16Hq10_Bm256Bn32_Skv512",
         withAlibi(makeShape(FP16, 64, 10, 10, Mask::CAUSAL_MASK_FLAG, MMA_UNSET, 2, 256, 512)),
         FORCED,
         Tile{256, 32}},
        {"Alibi_D64_Fp16Hq12_Bm256Bn64",
         withAlibi(makeShape(FP16, 64, 12, 12, Mask::BOUNDS_TOP_LEFT, MMA_UNSET, 1, 256, 256)),
         FORCED,
         Tile{256, 64}},
        {"Alibi_D64_Fp16Hq32Kv4_Bm256Bn128",
         withAlibi(makeShape(FP16, 64, 32, 4, Mask::CAUSAL_MASK_FLAG, MMA_UNSET, 1, 256, 256)),
         FORCED,
         Tile{256, 128}},
        {"Alibi_D64_Fp16Hq8Kv1_Bm256Bn256",
         withAlibi(makeShape(FP16, 64, 8, 1, Mask::BOUNDS_TOP_LEFT, MMA_UNSET, 2, 256, 256)),
         FORCED,
         Tile{256, 256}},
        {"Alibi_D128_Bf16Hq40Kv8_Sq256Skv384",
         withAlibi(makeShape(BF16, 128, 40, 8, Mask::BOUNDS_TOP_LEFT, MMA_UNSET, 2, 256, 384)),
         FORCED,
         Tile{128, 64}},
        {"Alibi_D128_Bf16Hq9_Bm128Bn32_Skv512",
         withAlibi(makeShape(BF16, 128, 9, 9, Mask::CAUSAL_MASK_FLAG, MMA_UNSET, 1, 256, 512)),
         FORCED,
         Tile{128, 32}},
        {"Alibi_D128_Bf16Hq24Kv8_Bm128Bn128",
         withAlibi(makeShape(BF16, 128, 24, 8, Mask::BOUNDS_TOP_LEFT, MMA_UNSET, 1, 256, 256)),
         FORCED,
         Tile{128, 128}},
        {"Alibi_D128_Bf16Hq16Kv2_Bm256Bn32",
         withAlibi(makeShape(BF16, 128, 16, 2, Mask::CAUSAL_MASK_FLAG, MMA_UNSET, 2, 256, 256)),
         FORCED,
         Tile{256, 32}},
        {"Alibi_D128_Bf16Hq8_Bm256Bn64",
         withAlibi(makeShape(BF16, 128, 8, 8, Mask::BOUNDS_TOP_LEFT, MMA_UNSET, 1, 256, 256)),
         FORCED,
         Tile{256, 64}},
        {"Alibi_D128_Bf16Hq28Kv4_Bm256Bn128_Skv512",
         withAlibi(makeShape(BF16, 128, 28, 4, Mask::CAUSAL_MASK_FLAG, MMA_UNSET, 1, 256, 512)),
         FORCED,
         Tile{256, 128}},
        {"Alibi_D128_Fp16Hq16Kv2_Bm128Bn64",
         withAlibi(makeShape(FP16, 128, 16, 2, Mask::BOUNDS_TOP_LEFT, MMA_UNSET, 2, 256, 256)),
         FORCED,
         Tile{128, 64}},
        {"Alibi_D128_Fp16Hq8_Bm128Bn32",
         withAlibi(makeShape(FP16, 128, 8, 8, Mask::CAUSAL_MASK_FLAG, MMA_UNSET, 1, 256, 256)),
         FORCED,
         Tile{128, 32}},
        {"Alibi_D128_Fp16Hq28Kv4_Bm128Bn128",
         withAlibi(makeShape(FP16, 128, 28, 4, Mask::BOUNDS_TOP_LEFT, MMA_UNSET, 1, 256, 256)),
         FORCED,
         Tile{128, 128}},
        {"Alibi_D128_Fp16Hq40Kv8_Bm256Bn32_Skv512",
         withAlibi(makeShape(FP16, 128, 40, 8, Mask::CAUSAL_MASK_FLAG, MMA_UNSET, 2, 256, 512)),
         FORCED,
         Tile{256, 32}},
        {"Alibi_D128_Fp16Hq9_Bm256Bn64",
         withAlibi(makeShape(FP16, 128, 9, 9, Mask::BOUNDS_TOP_LEFT, MMA_UNSET, 1, 256, 256)),
         FORCED,
         Tile{256, 64}},
        {"Alibi_D128_Fp16Hq24Kv8_Bm256Bn128",
         withAlibi(makeShape(FP16, 128, 24, 8, Mask::CAUSAL_MASK_FLAG, MMA_UNSET, 1, 256, 256)),
         FORCED,
         Tile{256, 128}},
        // Cold: the ALiBi satellite ranks with the home catalog's trained model, not with
        // preferredTile, so the tiles below are that model's picks.
        // What is checked is that the cold path lands on an ALiBi kernel and that its result
        // is correct. See Cold_MmaBfloat16.
        {"Alibi_D64_Fp16Hq32Kv4_Sq256Skv384",
         withAlibi(makeShape(FP16, 64, 32, 4, Mask::CAUSAL_MASK_FLAG, MMA_UNSET, 1, 256, 384)),
         COLD,
         Tile{128, 128}},
        {"Alibi_D128_Fp16Hq9_Sq128",
         withAlibi(makeShape(FP16, 128, 9, 9, Mask::BOUNDS_TOP_LEFT, MMA_UNSET, 1, 128, 128)),
         COLD,
         Tile{128, 64}},
    };
}

/// Both tables: the coverage checks and the save and load cases read the union.
std::vector<KnobCase> allKnobCases()
{
    auto cases = knobCases();
    auto alibi = alibiKnobCases();
    cases.insert(cases.end(), alibi.begin(), alibi.end());
    return cases;
}

/// The ALiBi rows the save and load cases build.
std::vector<KnobCase> alibiSaveLoadCases()
{
    std::vector<KnobCase> cases;
    for(const auto& knobCase : alibiKnobCases())
    {
        if(std::string(knobCase.name) == ALIBI_SAVE_LOAD_CASE)
        {
            cases.push_back(knobCase);
        }
    }
    return cases;
}

/// The D64 tiles this graph admits are 128/32, 128/64, 128/128, 256/32, 256/64, 256/128
/// and 256/256, so block_m=128 and block_n=256 are each advertised while no D64 kernel
/// is 128/256.
std::vector<UnsatisfiableCase> unsatisfiableCases()
{
    return {
        {"D64_Bm128Bn256",
         makeShape(DataType::HALF, 64, 8, 8, Mask::NO_MASK, DataType::NOT_SET, 1, 256, 256),
         Tile{128, 256}},
    };
}

std::vector<KnobSetting> knobSettingsFor(const Tile& tile)
{
    std::vector<KnobSetting> settings;
    settings.emplace_back(BLOCK_M_KNOB, tile.blockM);
    settings.emplace_back(BLOCK_N_KNOB, tile.blockN);
    return settings;
}

/// The id of the one kernel this engine's gfx950 packs carry for @p shape's semantic fields
/// and @p tile, as the selection line spells it, or nullopt (with a recorded failure) when
/// that is not exactly one.
std::optional<std::string> expectedKernelId(const GraphShape& shape, const Tile& tile)
{
    // No head counts: the catalog carries one kernel per (dtype, head size, mask, tile),
    // and the graph's head configuration reaches it as kernargs.
    const detail::MetadataKey key{
        {"dtype", detail::catalogDtypeName(shape.dataType)},
        {"head_size", shape.headSize},
        {"causal", detail::catalogCausal(shape.mask)},
        {"ragged", int64_t{0}},
        {"sliding_window", int64_t{0}},
        {"block_m", tile.blockM},
        {"block_n", tile.blockN},
        {"use_additive_bias", int64_t{shape.bias == BiasLayout::NONE ? 0 : 1}},
        {"use_alibi", int64_t{shape.alibi ? 1 : 0}},
    };
    return detail::onlyServedKernelCarrying(ENGINE, key);
}

} // namespace

template <typename TestCaseType>
class IntegrationGpuGfx950AttentionDenseBase : public ServedEngineHarness<TestCaseType>
{
protected:
    IntegrationGpuGfx950AttentionDenseBase()
        : ServedEngineHarness<TestCaseType>(ENGINE, "gfx950-dense-knobs-case")
    {
    }
};

using IntegrationGpuGfx950AttentionDenseKnobs = IntegrationGpuGfx950AttentionDenseBase<KnobCase>;
using IntegrationGpuGfx950AttentionDenseKnobFilter
    = IntegrationGpuGfx950AttentionDenseBase<UnsatisfiableCase>;

using IntegrationGpuGfx950AttentionDenseKnobCoverage
    = IntegrationGpuGfx950AttentionDenseBase<KnobCase>;

/// The knob tables are static because their cases register before main() names the
/// descriptor root. What this check keeps honest is the (head size, dtype, mask, tile)
/// classes the table covers, which must be exactly those the shipped catalog carries.
/// Head configurations are not among them, which is the point below.
/// The catalog no longer enumerates head configurations: the kernel reads
/// num_query_heads / num_kv_heads as kernargs, so one entry per (dtype, head size, mask,
/// tile) serves every one of them. Both halves below matter. A served kernel carrying a
/// head field would mean the catalog had gone back to one entry per configuration, and a
/// knob table that only ran one configuration per head size would
/// never exercise the claim on the device, leaving the per-row numeric checks blind to a
/// kernel that mis-reads the head kernargs.
TEST_F(IntegrationGpuGfx950AttentionDenseKnobCoverage, ServesEveryHeadConfigurationFromOneKernel)
{
    ASSERT_FALSE(hipdnn_data_sdk::utilities::getEnv("HIPDNN_DESCRIPTOR_RUNTIME_DIR").empty())
        << "HIPDNN_DESCRIPTOR_RUNTIME_DIR is not set, so there are no production descriptors to "
           "read the catalog's metadata from";

    detail::forEachServedKernel(
        ENGINE, [](const hipdnn_plugin_sdk::ingestor::KernelDescriptor& kernel) {
            for(const auto* field : {"num_query_heads", "num_kv_heads"})
            {
                EXPECT_EQ(kernel.metadata.count(field), 0U)
                    << "kernel " << hipdnn_plugin_sdk::ingestor::toString(kernel.id) << " carries '"
                    << field << "'; the head counts are kernargs, not catalog metadata";
            }
        });

    // Head configurations per head size, as the knob table runs them.
    std::map<int64_t, std::set<std::pair<int64_t, int64_t>>> tableConfigs;
    for(const auto& knobCase : allKnobCases())
    {
        tableConfigs[knobCase.shape.headSize].emplace(knobCase.shape.queryHeads,
                                                      knobCase.shape.kvHeads);
    }

    ASSERT_FALSE(tableConfigs.empty()) << "the knob tables ran no shape";
    for(const auto& [headSize, configs] : tableConfigs)
    {
        // Several configurations, and both GQA (Hq != Hkv) and MHA (Hq == Hkv): a kernel
        // that baked either head count, or the GQA ratio derived from them, fails here.
        EXPECT_GE(configs.size(), 4U)
            << "D" << headSize << " runs only " << configs.size()
            << " head configuration(s); one kernel serving every head count is then untested";
        const bool hasGqa = std::any_of(configs.begin(), configs.end(), [](const auto& config) {
            return config.first != config.second;
        });
        const bool hasMha = std::any_of(configs.begin(), configs.end(), [](const auto& config) {
            return config.first == config.second;
        });
        EXPECT_TRUE(hasGqa) << "D" << headSize << " runs no GQA head configuration";
        EXPECT_TRUE(hasMha) << "D" << headSize << " runs no MHA head configuration";
    }
}

/// Every row runs one compiled kernel, and what the compiler specializes on is the head size,
/// dtype, causal flag, tile, additive bias and ALiBi. The table must run every such class the
/// catalog carries, so a row edited or removed cannot silently leave a code path unexecuted.
TEST_F(IntegrationGpuGfx950AttentionDenseKnobCoverage, CoversEveryCatalogKernelClass)
{
    ASSERT_FALSE(hipdnn_data_sdk::utilities::getEnv("HIPDNN_DESCRIPTOR_RUNTIME_DIR").empty())
        << "HIPDNN_DESCRIPTOR_RUNTIME_DIR is not set, so there are no production descriptors to "
           "read the catalog's kernel classes from";

    using KernelClass
        = std::tuple<int64_t, std::string, int64_t, int64_t, int64_t, int64_t, int64_t>;

    std::set<KernelClass> tableClasses;
    for(const auto& knobCase : allKnobCases())
    {
        tableClasses.emplace(knobCase.shape.headSize,
                             detail::catalogDtypeName(knobCase.shape.dataType),
                             detail::catalogCausal(knobCase.shape.mask),
                             knobCase.tile.blockM,
                             knobCase.tile.blockN,
                             knobCase.shape.bias == BiasLayout::NONE ? 0 : 1,
                             knobCase.shape.alibi ? 1 : 0);
    }

    std::set<KernelClass> catalogClasses;
    detail::forEachServedKernel(
        ENGINE, [&catalogClasses](const hipdnn_plugin_sdk::ingestor::KernelDescriptor& kernel) {
            const auto intField = [&kernel](const char* field) -> const int64_t* {
                const auto value = kernel.metadata.find(field);
                return value == kernel.metadata.end() ? nullptr
                                                      : std::get_if<int64_t>(&value->second);
            };
            const auto dtype = kernel.metadata.find("dtype");
            const auto* dtypeName = dtype == kernel.metadata.end()
                                        ? nullptr
                                        : std::get_if<std::string>(&dtype->second);
            const auto* headSize = intField("head_size");
            const auto* causal = intField("causal");
            const auto* blockM = intField("block_m");
            const auto* blockN = intField("block_n");
            // A record without use_additive_bias (the ALiBi satellite's) or use_alibi (the
            // home's) carries 0, the KMD default.
            const auto* biasField = intField("use_additive_bias");
            const int64_t bias = biasField == nullptr ? 0 : *biasField;
            const auto* alibiField = intField("use_alibi");
            const int64_t alibi = alibiField == nullptr ? 0 : *alibiField;
            if(dtypeName == nullptr || headSize == nullptr || causal == nullptr || blockM == nullptr
               || blockN == nullptr)
            {
                ADD_FAILURE() << "kernel " << hipdnn_plugin_sdk::ingestor::toString(kernel.id)
                              << " carries no string dtype and integer head_size, causal, "
                                 "block_m and block_n";
                return;
            }
            catalogClasses.emplace(*headSize, *dtypeName, *causal, *blockM, *blockN, bias, alibi);
        });

    const auto onlyIn = [](const std::set<KernelClass>& from, const std::set<KernelClass>& other) {
        std::string text;
        for(const auto& kernelClass : from)
        {
            if(other.count(kernelClass) == 0)
            {
                const auto& [headSize, dtype, causal, blockM, blockN, bias, alibi] = kernelClass;
                text += " (D" + std::to_string(headSize) + ", " + dtype + ", causal "
                        + std::to_string(causal) + ", " + std::to_string(blockM) + "/"
                        + std::to_string(blockN) + ", bias " + std::to_string(bias) + ", alibi "
                        + std::to_string(alibi) + ")";
            }
        }
        return text.empty() ? std::string(" none") : text;
    };
    EXPECT_EQ(tableClasses, catalogClasses)
        << "in the catalog but not the knob tables:" << onlyIn(catalogClasses, tableClasses)
        << "\nin the knob tables but not the catalog:" << onlyIn(tableClasses, catalogClasses)
        << "\nunder HIPDNN_DESCRIPTOR_RUNTIME_DIR='"
        << hipdnn_data_sdk::utilities::getEnv("HIPDNN_DESCRIPTOR_RUNTIME_DIR") << "'";
}

/// The selected kernel is read from the plugin's own selection line, so a knob dropped
/// anywhere between the frontend and the plugin's filter reads as the cold winner; the
/// output is then checked against the CPU reference, which catches a kernel launched
/// with any geometry but its own.
TEST_P(IntegrationGpuGfx950AttentionDenseKnobs, SelectsTheExpectedKernelAndMatchesTheCpuReference)
{
    const auto& testCase = GetParam();

    const ScopedPluginLogCapture capture(this);
    const detail::SelectedKernelReport report(ENGINE, testCase.name, capture);
    const auto& recorder = capture.recorder();

    const auto sdpa = detail::buildSdpaGraph(testCase.name, testCase.shape);
    ASSERT_NO_FATAL_FAILURE(buildOperationGraphTheEngineOffersToServe(*sdpa.graph));

    const auto settings
        = testCase.forced ? knobSettingsFor(testCase.tile) : std::vector<KnobSetting>{};
    auto result = sdpa.graph->create_execution_plan_ext(engineId(), settings);
    ASSERT_EQ(result.code, ErrorCode::OK) << result.err_msg;

    result = sdpa.graph->check_support();
    ASSERT_EQ(result.code, ErrorCode::OK) << result.err_msg;

    result = sdpa.graph->build_plans();
    ASSERT_EQ(result.code, ErrorCode::OK) << result.err_msg << "\nCaptured logs:\n"
                                          << recorder.getRecordedLogsAsString();

    const auto selected = detail::selectedKernelId(ENGINE, recorder);
    ASSERT_TRUE(selected.has_value())
        << "no selection line from " << ENGINE.name << ". Captured logs:\n"
        << recorder.getRecordedLogsAsString();

    // Resolved after the plan is built, so a lookup failure still leaves the selected
    // kernel in the KNOB_SELECTED line.
    const auto expectedId = expectedKernelId(testCase.shape, testCase.tile);
    ASSERT_TRUE(expectedId.has_value());
    EXPECT_EQ(*selected, *expectedId) << "Captured logs:\n" << recorder.getRecordedLogsAsString();

    // Rank 0: a cold case serves the heuristic's front rather than a fallback past a
    // kernel that failed to load, and a forced case filters to its one kernel.
    auto selectionLine = std::string(detail::SELECTED_KERNEL_LOG) + *expectedId + " at rank 0";
    if(testCase.forced)
    {
        selectionLine += " from 1 candidate(s)";
    }
    EXPECT_TRUE(recorder.hasLogContaining(selectionLine))
        << "expected '" << selectionLine << "'. Captured logs:\n"
        << recorder.getRecordedLogsAsString();

    GraphVerificationContext context(*sdpa.graph);
    const float tolerance = detail::sdpaForwardTolerance(testCase.shape.dataType);
    registerValidator(context, sdpa.output, tolerance, tolerance);
    verifyBuiltGraph(context, /*seed=*/0);
}

/// The frontend validates each knob value on its own against the values the engine
/// advertises for this graph, never the pair. A pair of advertised values that no kernel
/// carries therefore reaches the plugin's knob filter, whose refusal is the only thing
/// that stands between it and a plan built from nothing.
TEST_P(IntegrationGpuGfx950AttentionDenseKnobFilter, RefusesAKnobPairNoKernelCarriesAndBuildsNoPlan)
{
    const auto& testCase = GetParam();

    const ScopedPluginLogCapture capture(this);
    const auto& recorder = capture.recorder();

    const auto sdpa = detail::buildSdpaGraph(testCase.name, testCase.shape);
    ASSERT_NO_FATAL_FAILURE(buildOperationGraphTheEngineOffersToServe(*sdpa.graph));

    std::vector<Knob> knobs;
    auto result = sdpa.graph->get_knobs_for_engine(engineId(), knobs);
    ASSERT_EQ(result.code, ErrorCode::OK) << result.err_msg;
    ASSERT_TRUE(detail::advertises(knobs, BLOCK_M_KNOB, testCase.forcedTile.blockM))
        << BLOCK_M_KNOB << "=" << testCase.forcedTile.blockM
        << " is not advertised for this graph, so the frontend refuses it before the plugin";
    ASSERT_TRUE(detail::advertises(knobs, BLOCK_N_KNOB, testCase.forcedTile.blockN))
        << BLOCK_N_KNOB << "=" << testCase.forcedTile.blockN
        << " is not advertised for this graph, so the frontend refuses it before the plugin";

    result
        = sdpa.graph->create_execution_plan_ext(engineId(), knobSettingsFor(testCase.forcedTile));
    EXPECT_EQ(result.code, ErrorCode::HIPDNN_BACKEND_ERROR) << result.err_msg;

    const std::string refusal
        = std::string("engine '") + ENGINE.name + "' has no kernel satisfying";
    EXPECT_NE(result.err_msg.find(refusal), std::string::npos)
        << "expected '" << refusal << "' in: " << result.err_msg;

    // No plan: nothing was compiled for build_plans() to finalize, no engine backs a plan,
    // and the plugin never selected a kernel.
    result = sdpa.graph->build_plans();
    EXPECT_EQ(result.code, ErrorCode::INVALID_VALUE) << result.err_msg;

    int64_t planEngineId = 0;
    EXPECT_NE(sdpa.graph->get_execution_plan_engine_id(planEngineId).code, ErrorCode::OK)
        << "a plan backed by engine " << planEngineId << " exists";

    EXPECT_FALSE(detail::selectedKernelId(ENGINE, recorder).has_value())
        << "Captured logs:\n"
        << recorder.getRecordedLogsAsString();
}

class IntegrationGpuGfx950AttentionDenseSaveLoad
    : public IntegrationGpuGfx950AttentionDenseBase<KnobCase>
{
protected:
    void roundTripInAFreshHandle(const char* caseName, SaveForm form)
    {
        const auto cases = allKnobCases();
        const auto found
            = std::find_if(cases.begin(), cases.end(), [caseName](const KnobCase& candidate) {
                  return std::string(candidate.name) == caseName;
              });
        ASSERT_NE(found, cases.end()) << "no knob case is named " << caseName;
        roundTripInAFreshHandle(*found, form);
    }

    // Builds the forced-tile graph of knobCase, validates one run and saves the plan in form.
    // Then it destroys the graph, loads the plan with a new handle and validates two runs of
    // the loaded plan. Every run uses the CPU reference of the original graph.
    void roundTripInAFreshHandle(const KnobCase& knobCase, SaveForm form)
    {
        ASSERT_TRUE(knobCase.forced);

        auto sdpa = detail::buildSdpaGraph(knobCase.name, knobCase.shape);
        {
            const ScopedPluginLogCapture capture(this);
            ASSERT_NO_FATAL_FAILURE(this->buildOperationGraphTheEngineOffersToServe(*sdpa.graph));

            auto result
                = sdpa.graph->create_execution_plan_ext(engineId(), knobSettingsFor(knobCase.tile));
            ASSERT_EQ(result.code, ErrorCode::OK) << result.err_msg;
            result = sdpa.graph->check_support();
            ASSERT_EQ(result.code, ErrorCode::OK) << result.err_msg;
            result = sdpa.graph->build_plans();
            ASSERT_EQ(result.code, ErrorCode::OK) << result.err_msg;

            // The load below must log no selection. This check proves that the capture
            // records selection lines.
            ASSERT_TRUE(capture.recorder().hasLogContaining(detail::SELECTED_KERNEL_LOG))
                << "Captured logs:\n"
                << capture.recorder().getRecordedLogsAsString();
        }

        int64_t servingEngineId = 0;
        auto result = sdpa.graph->get_execution_plan_engine_id(servingEngineId);
        ASSERT_EQ(result.code, ErrorCode::OK) << result.err_msg;
        ASSERT_EQ(servingEngineId, engineId());

        std::vector<BehaviorNote> notes;
        result = sdpa.graph->get_behavior_notes_for_engine(engineId(), notes);
        ASSERT_EQ(result.code, ErrorCode::OK) << result.err_msg;
        ASSERT_NE(std::find(notes.begin(),
                            notes.end(),
                            BehaviorNote::SUPPORTS_EXECUTION_PLAN_SERIALIZATION),
                  notes.end());

        VerificationRun run;
        {
            GraphVerificationContext context(*sdpa.graph);
            const float tolerance = detail::sdpaForwardTolerance(knobCase.shape.dataType);
            ASSERT_NO_FATAL_FAILURE(
                this->registerValidator(context, sdpa.output, tolerance, tolerance));
            ASSERT_NO_FATAL_FAILURE(this->prepareVerification(context, /*seed=*/0, run));
        }
        ASSERT_NO_FATAL_FAILURE(this->executeAndValidate(run, *sdpa.graph, this->_handle));

        std::vector<uint8_t> saved;
        {
            const ScopedPluginLogCapture capture(this);
            auto save = detail::saveInForm(*sdpa.graph, form);
            ASSERT_EQ(save.second.code, ErrorCode::OK) << save.second.err_msg;
            saved = std::move(save.first);
            EXPECT_FALSE(capture.recorder().hasLogContaining(
                "does not support execution plan serialization"))
                << "Captured logs:\n"
                << capture.recorder().getRecordedLogsAsString();
        }
        if(form == SaveForm::GRAPH_AND_PLAN)
        {
            int contents = 0;
            ASSERT_EQ(
                hipdnnBackendGetSerializedBinaryContents_ext(saved.data(), saved.size(), &contents),
                HIPDNN_STATUS_SUCCESS);
            ASSERT_NE(contents & HIPDNN_SERIALIZED_CONTENT_EXECUTION_PLAN, 0)
                << "the saved graph holds no execution plan";
        }

        int64_t originalWorkspaceSize = 0;
        result = sdpa.graph->get_workspace_size(originalWorkspaceSize);
        ASSERT_EQ(result.code, ErrorCode::OK) << result.err_msg;

        const std::weak_ptr<Graph> original = sdpa.graph;
        sdpa = SdpaGraph{};
        ASSERT_TRUE(original.expired()) << "another owner keeps the original graph alive";

        const ScopedPluginLogCapture capture(this);
        ASSERT_NO_FATAL_FAILURE(detail::replaceHandleWithAFreshOne(this->_handle, this->_stream));

        const auto loaded = std::make_shared<Graph>();
        result = detail::loadInForm(*loaded, this->_handle, saved, form);
        ASSERT_EQ(result.code, ErrorCode::OK) << result.err_msg;

        EXPECT_TRUE(capture.recorder().hasLogContaining(detail::CREATING_CONTAINER_LOG))
            << "the new handle did not get a new provider container. Captured logs:\n"
            << capture.recorder().getRecordedLogsAsString();
        detail::expectNoKernelSelectionLogged(capture.recorder());

        int64_t loadedEngineId = 0;
        result = loaded->get_execution_plan_engine_id(loadedEngineId);
        ASSERT_EQ(result.code, ErrorCode::OK) << result.err_msg;
        EXPECT_EQ(loadedEngineId, engineId());

        int64_t loadedWorkspaceSize = 0;
        result = loaded->get_workspace_size(loadedWorkspaceSize);
        ASSERT_EQ(result.code, ErrorCode::OK) << result.err_msg;
        EXPECT_EQ(loadedWorkspaceSize, originalWorkspaceSize);

        ASSERT_NO_FATAL_FAILURE(this->executeAndValidate(run, *loaded, this->_handle));
        ASSERT_NO_FATAL_FAILURE(this->executeAndValidate(run, *loaded, this->_handle));
    }
};

TEST_F(IntegrationGpuGfx950AttentionDenseSaveLoad, RestoresGraphAndPlanInAFreshHandle)
{
    roundTripInAFreshHandle(SAVE_LOAD_CASE, SaveForm::GRAPH_AND_PLAN);
}

TEST_F(IntegrationGpuGfx950AttentionDenseSaveLoad, RestoresPlanOnlyInAFreshHandle)
{
    roundTripInAFreshHandle(SAVE_LOAD_CASE, SaveForm::PLAN_ONLY);
}

/// A suite of its own because gtest does not mix TEST_F and TEST_P in one suite; the
/// parameter gives each ALiBi graph its own StandardAlibi test.
class IntegrationGpuGfx950AttentionDenseAlibiSaveLoad
    : public IntegrationGpuGfx950AttentionDenseSaveLoad
{
};

/// An ALiBi plan carries no ALiBi launch value; only its contract name restores the flag.
/// A loaded plan that launched without ALiBi, or with v2's ten arguments, fails the
/// comparison or the load.
TEST_P(IntegrationGpuGfx950AttentionDenseAlibiSaveLoad, RestoresAnAlibiPlanInAFreshHandle)
{
    roundTripInAFreshHandle(GetParam(), SaveForm::GRAPH_AND_PLAN);
    roundTripInAFreshHandle(GetParam(), SaveForm::PLAN_ONLY);
}

/// A bias plan saves under dispatch v3, which adds the bias uid and its strides. A loaded
/// plan that dropped the bias, or read a stride of another axis, fails the comparison.
TEST_F(IntegrationGpuGfx950AttentionDenseSaveLoad, RestoresABiasGraphAndPlanInAFreshHandle)
{
    roundTripInAFreshHandle(BIAS_SAVE_LOAD_CASE, SaveForm::GRAPH_AND_PLAN);
}

TEST_F(IntegrationGpuGfx950AttentionDenseSaveLoad, RestoresABiasPlanOnlyInAFreshHandle)
{
    roundTripInAFreshHandle(BIAS_SAVE_LOAD_CASE, SaveForm::PLAN_ONLY);
}

/// A broadcast bias saves a stride of 0 on each extent-1 axis.
TEST_F(IntegrationGpuGfx950AttentionDenseSaveLoad, RestoresABroadcastBiasGraphAndPlanInAFreshHandle)
{
    roundTripInAFreshHandle(BROADCAST_BIAS_SAVE_LOAD_CASE, SaveForm::GRAPH_AND_PLAN);
}

TEST_F(IntegrationGpuGfx950AttentionDenseSaveLoad, RestoresABroadcastBiasPlanOnlyInAFreshHandle)
{
    roundTripInAFreshHandle(BROADCAST_BIAS_SAVE_LOAD_CASE, SaveForm::PLAN_ONLY);
}

INSTANTIATE_TEST_SUITE_P(Quick,
                         IntegrationGpuGfx950AttentionDenseKnobs,
                         ::testing::ValuesIn(knobCases()),
                         [](const ::testing::TestParamInfo<KnobCase>& info) {
                             return std::string(info.param.name);
                         });

INSTANTIATE_TEST_SUITE_P(StandardAlibi,
                         IntegrationGpuGfx950AttentionDenseKnobs,
                         ::testing::ValuesIn(alibiKnobCases()),
                         [](const ::testing::TestParamInfo<KnobCase>& info) {
                             return std::string(info.param.name);
                         });

INSTANTIATE_TEST_SUITE_P(StandardAlibi,
                         IntegrationGpuGfx950AttentionDenseAlibiSaveLoad,
                         ::testing::ValuesIn(alibiSaveLoadCases()),
                         [](const ::testing::TestParamInfo<KnobCase>& info) {
                             return std::string(info.param.name);
                         });

INSTANTIATE_TEST_SUITE_P(Quick,
                         IntegrationGpuGfx950AttentionDenseKnobFilter,
                         ::testing::ValuesIn(unsatisfiableCases()),
                         [](const ::testing::TestParamInfo<UnsatisfiableCase>& info) {
                             return std::string(info.param.name);
                         });

} // namespace hip_kernel_provider::kernel_ingestor_engine::integration

#endif // defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENABLE_SDPA)
