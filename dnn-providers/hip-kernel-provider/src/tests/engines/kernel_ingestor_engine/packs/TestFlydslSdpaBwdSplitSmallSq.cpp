// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

// Redundant with the CMake gate on purpose; see TestFlydslRmsNormEngine.cpp.
#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_FLYDSL)

#include <gtest/gtest.h>

#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include <hipdnn_plugin_sdk/ingestor/KernelDefinition.hpp>
#include <hipdnn_plugin_sdk/ingestor/MatchContext.hpp>

#include "engines/kernel_ingestor_engine/IngestorPacks.hpp"
#include "engines/kernel_ingestor_engine/packs/FlydslSdpaBwdSmallSq.hpp"
#include "engines/kernel_ingestor_engine/packs/FlydslSdpaBwdTestGraphs.hpp"
#include "engines/kernel_ingestor_engine/packs/FlydslSdpaBwdVerdictTable.hpp"
#include "engines/kernel_ingestor_engine/packs/IngestorPackTestSupport.hpp"

/**
 * @file TestFlydslSdpaBwdSplitSmallSq.cpp
 * @brief The small-Sq gate of the split engine's gfx11 head-dim-16 rows, over synthetic slot
 *        rows: no staged shard, no device.
 *
 * A gfx11 dQ row at head-dim tile 16 with `block_m` 16, and a dK/dV row with `block_q` 16, serve
 * a graph only up to the query length of their constants (SMALL_SQ_MAX_DQ, SMALL_SQ_MAX_DKDV in
 * FlydslSdpaBwdSplitNative.cpp); above it the policy-tile rows of the same tile are the only
 * ones that match. Other head-dim tiles and the gfx942 and gfx90a shards are not gated.
 */
namespace hip_kernel_provider::kernel_ingestor_engine
{
namespace
{

using namespace hipdnn_plugin_sdk::ingestor;
using namespace hip_kernel_provider::kernel_ingestor_engine::testing;

namespace data_objects = hipdnn_flatbuffers_sdk::data_objects;

using data_objects::DataType;
using Slot = FlydslSdpaBwdSplitSlot;

/// The policy tile of the same head-dim tile on gfx11 (dQ: 16 waves of 16 rows; dK/dV: 32).
constexpr int64_t GFX11_POLICY_BLOCK_M = 256;
constexpr int64_t GFX11_POLICY_BLOCK_Q = 32;
/// The policy tile of gfx942 and gfx90a (4 waves).
constexpr int64_t CDNA9_POLICY_BLOCK = 64;
constexpr int64_t SEQ_KV = 64;

const char* const GRID_DKDV = "kheads_by_kvblocks_by_seqs";
const char* const GRID_DQ = "qheads_by_qblocks_by_seqs";

/// A 16-bit backward graph of head dims @p headDim (Q/K) and @p headDimV (V/O) at query length
/// @p seqQ and key length @p seqKv.
SdpaBwdSpec specOf(DataType dtype, int64_t seqQ, int64_t headDim, int64_t headDimV, int64_t seqKv)
{
    SdpaBwdSpec spec;
    spec.dtype = dtype;
    spec.seqQ = seqQ;
    spec.seqKv = seqKv;
    spec.headDimQk = headDim;
    spec.headDimV = headDimV;
    return spec;
}

/// A 16-bit backward graph of head dim @p headDim at query length @p seqQ.
SdpaBwdSpec specOf(DataType dtype, int64_t seqQ, int64_t headDim)
{
    return specOf(dtype, seqQ, headDim, headDim, SEQ_KV);
}

/// The record of a plain, baked-dropout-form, padded `g1` row of @p slot at head-dim tile
/// @p tile whose query tile is @p block.
KernelDefinition rowOf(Slot slot, const std::string& dtype, int64_t tile, int64_t block)
{
    KernelDefinition kernel;
    kernel.name = "sdpa_bwd_split_small_sq_row";
    kernel.metadata = {{"dtype", dtype},
                       {"head_dim", tile},
                       {"head_dim_v", tile},
                       {"padded", int64_t{1}},
                       {"floor", std::string("g1")},
                       {"hints", int64_t{1}},
                       {"causal", int64_t{0}},
                       {"has_bias", int64_t{0}},
                       {"has_dropout", int64_t{0}},
                       {"dform", std::string("bk")},
                       {"block_threads", int64_t{128}},
                       {"bias_f32", int64_t{0}},
                       {"u2_role", std::string("none")}};
    if(slot == Slot::DKDV)
    {
        kernel.metadata["grid"] = std::string(GRID_DKDV);
        kernel.metadata["gqa_pack"] = int64_t{0};
        kernel.metadata["block_q"] = block;
        kernel.metadata["block_kv"] = int64_t{64};
        return kernel;
    }
    kernel.metadata["grid"] = std::string(GRID_DQ);
    kernel.metadata["store_db"] = int64_t{-1};
    kernel.metadata["bias_stage_resolved"] = std::string("na");
    kernel.metadata["block_m"] = block;
    kernel.metadata["reduce_symbol"] = std::string();
    return kernel;
}

/// Whether @p row of @p slot serves the graph of @p spec on a device named @p arch.
bool serves(Slot slot,
            const std::string& arch,
            const SdpaBwdSpec& spec,
            const KernelDefinition& row)
{
    const GraphFixture fixture(buildSdpaBwdGraph(spec), gfx950Properties(arch));
    const auto bound = matchesGraph(splitSymbols(slot), fixture.context());
    if(!bound.has_value())
    {
        throw std::logic_error("test graph is declined by graph_match");
    }
    return matchesKernel(splitSymbols(slot), fixture.context(), row, *bound);
}

struct Case
{
    Slot slot;
    DataType graphDtype;
    const char* dtype;
};

const std::vector<Case>& cases()
{
    static const std::vector<Case> s_all{{Slot::DQ, DataType::HALF, "f16"},
                                         {Slot::DQ, DataType::BFLOAT16, "bf16"},
                                         {Slot::DKDV, DataType::HALF, "f16"},
                                         {Slot::DKDV, DataType::BFLOAT16, "bf16"}};
    return s_all;
}

int64_t gfx11PolicyBlock(Slot slot)
{
    return slot == Slot::DQ ? GFX11_POLICY_BLOCK_M : GFX11_POLICY_BLOCK_Q;
}

TEST(TestFlydslSdpaBwdSplitSmallSq, SmallRowServesAtAndBelowTheThreshold)
{
    for(const auto& c : cases())
    {
        const auto small = rowOf(c.slot, c.dtype, SMALL_TILE, SMALL_BLOCK);
        for(const int64_t seqQ : {int64_t{1}, SMALL_SQ_MAX})
        {
            EXPECT_TRUE(serves(c.slot, "gfx1100", specOf(c.graphDtype, seqQ, 16), small))
                << c.dtype << " slot " << static_cast<int>(c.slot) << " Sq " << seqQ;
        }
    }
}

TEST(TestFlydslSdpaBwdSplitSmallSq, SmallRowDeclinesAboveTheThreshold)
{
    for(const auto& c : cases())
    {
        const auto small = rowOf(c.slot, c.dtype, SMALL_TILE, SMALL_BLOCK);
        for(const int64_t seqQ : {SMALL_SQ_MAX + 1, int64_t{256}})
        {
            EXPECT_FALSE(serves(c.slot, "gfx1100", specOf(c.graphDtype, seqQ, 16), small))
                << c.dtype << " slot " << static_cast<int>(c.slot) << " Sq " << seqQ;
        }
    }
}

TEST(TestFlydslSdpaBwdSplitSmallSq, PolicyRowServesAtEverySq)
{
    for(const auto& c : cases())
    {
        const auto policy = rowOf(c.slot, c.dtype, SMALL_TILE, gfx11PolicyBlock(c.slot));
        for(const int64_t seqQ : {int64_t{1}, SMALL_SQ_MAX, SMALL_SQ_MAX + 1, int64_t{256}})
        {
            EXPECT_TRUE(serves(c.slot, "gfx1100", specOf(c.graphDtype, seqQ, 16), policy))
                << c.dtype << " slot " << static_cast<int>(c.slot) << " Sq " << seqQ;
        }
    }
}

TEST(TestFlydslSdpaBwdSplitSmallSq, EveryGfx11ArchSpellingIsGated)
{
    for(const std::string arch : {"gfx1100", "gfx1101", "gfx1150", "gfx1151", "gfx1100:xnack-"})
    {
        for(const auto& c : cases())
        {
            const auto small = rowOf(c.slot, c.dtype, SMALL_TILE, SMALL_BLOCK);
            EXPECT_TRUE(serves(c.slot, arch, specOf(c.graphDtype, SMALL_SQ_MAX, 16), small))
                << arch;
            EXPECT_FALSE(serves(c.slot, arch, specOf(c.graphDtype, SMALL_SQ_MAX + 1, 16), small))
                << arch;
        }
    }
}

TEST(TestFlydslSdpaBwdSplitSmallSq, LargerHeadDimTilesAreNotGated)
{
    for(const int64_t tile : {int64_t{32}, int64_t{64}, int64_t{128}, int64_t{256}})
    {
        for(const auto& c : cases())
        {
            // A row of another tile with a 16-row query tile is never a small-Sq row.
            const auto row = rowOf(c.slot, c.dtype, tile, SMALL_BLOCK);
            for(const int64_t seqQ : {int64_t{1}, SMALL_SQ_MAX + 1, int64_t{256}})
            {
                EXPECT_TRUE(serves(c.slot, "gfx1100", specOf(c.graphDtype, seqQ, tile), row))
                    << c.dtype << " tile " << tile << " Sq " << seqQ;
            }
        }
    }
}

TEST(TestFlydslSdpaBwdSplitSmallSq, CdnaNineShardsAreNotGated)
{
    for(const std::string arch : {"gfx942", "gfx90a", "gfx942:sramecc+:xnack-"})
    {
        for(const auto& c : cases())
        {
            const auto policy = rowOf(c.slot, c.dtype, SMALL_TILE, CDNA9_POLICY_BLOCK);
            const auto small = rowOf(c.slot, c.dtype, SMALL_TILE, SMALL_BLOCK);
            for(const int64_t seqQ : {int64_t{1}, SMALL_SQ_MAX, SMALL_SQ_MAX + 1, int64_t{256}})
            {
                const auto spec = specOf(c.graphDtype, seqQ, 16);
                EXPECT_TRUE(serves(c.slot, arch, spec, policy))
                    << arch << " " << c.dtype << " Sq " << seqQ;
                EXPECT_TRUE(serves(c.slot, arch, spec, small))
                    << arch << " " << c.dtype << " Sq " << seqQ;
            }
        }
    }
}

TEST(TestFlydslSdpaBwdSplitSmallSq, GateKeysOnTheQueryLengthNotTheKvLength)
{
    for(const auto& c : cases())
    {
        const auto small = rowOf(c.slot, c.dtype, SMALL_TILE, SMALL_BLOCK);
        EXPECT_TRUE(
            serves(c.slot, "gfx1100", specOf(c.graphDtype, SMALL_SQ_MAX, 16, 16, 256), small))
            << c.dtype << " slot " << static_cast<int>(c.slot) << " Sq 128 Skv 256";
        EXPECT_FALSE(
            serves(c.slot, "gfx1100", specOf(c.graphDtype, SMALL_SQ_MAX + 1, 16, 16, 64), small))
            << c.dtype << " slot " << static_cast<int>(c.slot) << " Sq 129 Skv 64";
        EXPECT_FALSE(
            serves(c.slot, "gfx1100", specOf(c.graphDtype, SMALL_SQ_MAX + 1, 16, 16, 256), small))
            << c.dtype << " slot " << static_cast<int>(c.slot) << " Sq 129 Skv 256";
    }
}

TEST(TestFlydslSdpaBwdSplitSmallSq, GateAppliesAtEveryPaddedHeadDimWithinTheTile)
{
    struct Dims
    {
        int64_t qk;
        int64_t v;
    };
    for(const auto& c : cases())
    {
        const auto small = rowOf(c.slot, c.dtype, SMALL_TILE, SMALL_BLOCK);
        for(const auto dims : {Dims{8, 8}, Dims{12, 12}, Dims{16, 8}, Dims{8, 16}, Dims{12, 16}})
        {
            EXPECT_TRUE(serves(c.slot,
                               "gfx1100",
                               specOf(c.graphDtype, SMALL_SQ_MAX, dims.qk, dims.v, SEQ_KV),
                               small))
                << c.dtype << " slot " << static_cast<int>(c.slot) << " Dqk " << dims.qk << " Dv "
                << dims.v << " Sq 128";
            EXPECT_FALSE(serves(c.slot,
                                "gfx1100",
                                specOf(c.graphDtype, SMALL_SQ_MAX + 1, dims.qk, dims.v, SEQ_KV),
                                small))
                << c.dtype << " slot " << static_cast<int>(c.slot) << " Dqk " << dims.qk << " Dv "
                << dims.v << " Sq 129";
        }
    }
}

TEST(TestFlydslSdpaBwdSplitSmallSq, PrepRowIsNeverGated)
{
    KernelDefinition prep;
    prep.name = "sdpa_bwd_split_small_sq_prep";
    prep.metadata = {{"dtype", std::string("f16")},
                     {"head_dim", SMALL_TILE},
                     {"head_dim_v", SMALL_TILE},
                     {"padded", int64_t{1}},
                     {"floor", std::string("g1")},
                     {"hints", int64_t{1}},
                     {"grid", std::string("qblocks_by_heads_by_seqs")},
                     {"sink", int64_t{0}}};
    for(const int64_t seqQ : {int64_t{1}, int64_t{256}})
    {
        EXPECT_TRUE(serves(Slot::PREP, "gfx1100", specOf(DataType::HALF, seqQ, 16), prep))
            << "Sq " << seqQ;
    }
}

TEST(TestFlydslSdpaBwdSplitSmallSq, Cdna9D256FourWaveRowIsGatedToSq64)
{
    for(const std::string arch : {"gfx942", "gfx90a", "gfx942:sramecc+:xnack-"})
    {
        auto small = rowOf(Slot::DQ, "bf16", 256, 64);
        small.metadata["block_n"] = int64_t{32};
        auto policy = rowOf(Slot::DQ, "bf16", 256, 128);
        policy.metadata["block_n"] = int64_t{32};
        auto bn16 = rowOf(Slot::DQ, "f16", 256, 64);
        bn16.metadata["block_n"] = int64_t{16};
        for(const int64_t seqQ : {int64_t{1}, int64_t{32}, int64_t{64}})
        {
            EXPECT_TRUE(serves(Slot::DQ, arch, specOf(DataType::BFLOAT16, seqQ, 256), small))
                << arch << " Sq " << seqQ;
            EXPECT_TRUE(serves(Slot::DQ, arch, specOf(DataType::BFLOAT16, seqQ, 256), policy))
                << arch << " Sq " << seqQ;
        }
        for(const int64_t seqQ : {int64_t{65}, int64_t{256}})
        {
            EXPECT_FALSE(serves(Slot::DQ, arch, specOf(DataType::BFLOAT16, seqQ, 256), small))
                << arch << " Sq " << seqQ;
            EXPECT_TRUE(serves(Slot::DQ, arch, specOf(DataType::BFLOAT16, seqQ, 256), policy))
                << arch << " Sq " << seqQ;
            EXPECT_TRUE(serves(Slot::DQ, arch, specOf(DataType::HALF, seqQ, 256), bn16))
                << arch << " Sq " << seqQ;
        }
    }
}

TEST(TestFlydslSdpaBwdSplitSmallSq, Gfx11SplitQRowDefersToSmallSqAtAndBelowThreshold)
{
    struct SplitQDtype
    {
        DataType graphDtype;
        const char* dtype;
    };
    for(const SplitQDtype entry :
        {SplitQDtype{DataType::HALF, "f16"}, SplitQDtype{DataType::BFLOAT16, "bf16"}})
    {
        auto splitQ = rowOf(Slot::DKDV, entry.dtype, SMALL_TILE, GFX11_POLICY_BLOCK_Q);
        splitQ.metadata["split_q"] = int64_t{1};
        splitQ.metadata["reduce_symbol"] = std::string("sdpa_bwd_split_reduce_f16");

        const auto makeStarvedSpec = [graphDtype = entry.graphDtype](int64_t seqQ) {
            auto spec = specOf(graphDtype, seqQ, 16, 16, 256);
            spec.batch = 8;
            spec.heads = 4;
            spec.kvHeads = 1;
            return spec;
        };

        for(const int64_t seqQ : {int64_t{32}, int64_t{64}, SMALL_SQ_MAX})
        {
            EXPECT_FALSE(serves(Slot::DKDV, "gfx1100", makeStarvedSpec(seqQ), splitQ))
                << entry.dtype << " Sq " << seqQ;
        }
        for(const int64_t seqQ : {SMALL_SQ_MAX + 1, int64_t{256}})
        {
            EXPECT_TRUE(serves(Slot::DKDV, "gfx1100", makeStarvedSpec(seqQ), splitQ))
                << entry.dtype << " Sq " << seqQ;
        }
        // Non-gfx11 arches are not held back by the gfx11 small-Sq gate.
        EXPECT_TRUE(serves(Slot::DKDV, "gfx942", makeStarvedSpec(64), splitQ))
            << entry.dtype << " gfx942 Sq 64";
    }
}

TEST(TestFlydslSdpaBwdSplitSmallSq, Gfx12SplitQ512RowDefersToIntermediateWideRungs)
{
    auto splitQ512 = rowOf(Slot::DKDV, "bf16", 512, 64);
    splitQ512.metadata["split_q"] = int64_t{1};
    splitQ512.metadata["reduce_symbol"] = std::string("sdpa_bwd_split_reduce_bf16");

    const auto makeWideSpec = [](int64_t headDim) {
        auto spec = specOf(DataType::BFLOAT16, 1024, headDim, headDim, 256);
        spec.batch = 1;
        spec.heads = 4;
        spec.kvHeads = 1;
        return spec;
    };

    for(const int64_t headDim : {int64_t{300}, int64_t{320}, int64_t{384}, int64_t{448}})
    {
        EXPECT_FALSE(serves(Slot::DKDV, "gfx1201", makeWideSpec(headDim), splitQ512))
            << "gfx1201 D " << headDim;
    }
    EXPECT_TRUE(serves(Slot::DKDV, "gfx1201", makeWideSpec(456), splitQ512));
    EXPECT_TRUE(serves(Slot::DKDV, "gfx1201", makeWideSpec(512), splitQ512));
    EXPECT_TRUE(serves(Slot::DKDV, "gfx942", makeWideSpec(320), splitQ512));
}

} // namespace
} // namespace hip_kernel_provider::kernel_ingestor_engine

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_FLYDSL
