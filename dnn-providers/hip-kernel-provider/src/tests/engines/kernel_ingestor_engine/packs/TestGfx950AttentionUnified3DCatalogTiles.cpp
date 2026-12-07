// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <variant>

#include <gtest/gtest.h>

#include <hipdnn_plugin_sdk/ingestor/Descriptors.hpp>

#include "engines/kernel_ingestor_engine/IngestorPacks.hpp"
#include "engines/kernel_ingestor_engine/packs/Gfx950AttentionUnified3DGeometry.hpp"
#include "tests/engines/kernel_ingestor_engine/packs/IngestorPackTestSupport.hpp"

/**
 * @file TestGfx950AttentionUnified3DCatalogTiles.cpp
 * @brief Census of what the shipped hipkernel:Gfx950AttentionUnified3D catalog declares,
 *        judged by the checks the engine itself applies.
 *
 * The engine launches a loaded kernel only when its candidateFor() accepts the record: a
 * buildable decode geometry launched as exactly `segment` and `reduce`. A kernel it declines
 * ships but never runs. This suite reads the kernels through the descriptor loader -- the
 * packed tree, where `kind: rocke` has become `kind: kpack` -- and requires every one to
 * pass, and every one to carry its two launches, each signed with the argument list its own
 * builder declares.
 *
 * Hand-written, not generated: it belongs to the census binary beside the generated
 * TestGfx950AttentionUnified3DPacks, and is registered with its own
 * hkp_register_census_tests() call in src/tests/CMakeLists.txt.
 */
namespace
{

using namespace hip_kernel_provider::kernel_ingestor_engine;
using namespace hip_kernel_provider::kernel_ingestor_engine::testing;
namespace ingestor = hipdnn_plugin_sdk::ingestor;

constexpr std::size_t SEGMENT_ARGUMENTS = 22;
constexpr std::size_t REDUCE_ARGUMENTS = 6;
/// The name suffix of an LSE-on twin (the selection's `*_lse` group).
constexpr std::string_view LSE_SUFFIX = "_lse.gfx950";

TEST(TestGfx950AttentionUnified3DCatalogTiles, EveryShippedKernelsGeometryIsOneTheEngineLaunches)
{
    const auto& set = loadedSet(GFX950_ATTENTION_UNIFIED_3D_ENGINE_NAME);

    std::size_t checked = 0;
    for(const auto& pack : set.packs)
    {
        for(const auto& kernel : pack.kernels)
        {
            ++checked;
            const auto headSize = integerField(kernel, "head_size");
            const auto blockSize = integerField(kernel, "block_size");
            const auto numQueryHeads = integerField(kernel, "num_query_heads");
            const auto numKvHeads = integerField(kernel, "num_kv_heads");
            const auto numSegments = integerField(kernel, "num_segments");
            const auto useDecodeGrid = integerField(kernel, "use_decode_grid");
            const auto maskType = integerField(kernel, "mask_type");
            ASSERT_TRUE(headSize && blockSize && numQueryHeads && numKvHeads && numSegments
                        && useDecodeGrid && maskType)
                << "kernel '" << kernel.name << "' does not carry the integer geometry metadata";
            EXPECT_TRUE(isSupportedGfx950Unified3DGeometry(
                *headSize, *blockSize, *numQueryHeads, *numKvHeads, *numSegments))
                << "kernel '" << kernel.name << "' declares a geometry the engine declines";
            EXPECT_EQ(*useDecodeGrid, 1) << "kernel '" << kernel.name << "' is not a decode kernel";
            EXPECT_TRUE(*maskType == 1 || *maskType == 2)
                << "kernel '" << kernel.name << "' is keyed mask_type " << *maskType
                << "; decode carries the two causal kinds only";
        }
    }
    EXPECT_GT(checked, 0U) << "the loaded set holds no kernels to check";
}

/// Each catalog entry is two launches of one module: `segment`, the segment kernel, and
/// `reduce`, the reduce kernel, both resolved out of the same packed code object (one library
/// and toc key) and each signed with its own builder's argument list. These are exactly the
/// launch names the engine's handler declares (launchNames(), pinned by
/// TestGfx950AttentionUnified3DDispatch), so the state manager keeps every entry. An entry
/// that lost its reduce launch would be dropped and never run; one whose reduce launch named
/// the segment kernel again would pass a count check and fail only on a device.
TEST(TestGfx950AttentionUnified3DCatalogTiles, EveryEntryLaunchesItsSegmentAndReduceKernels)
{
    const auto& set = loadedSet(GFX950_ATTENTION_UNIFIED_3D_ENGINE_NAME);

    std::size_t checked = 0;
    std::size_t lseOn = 0;
    std::size_t biasOn = 0;
    std::size_t biasLseOn = 0;
    for(const auto& pack : set.packs)
    {
        for(const auto& kernel : pack.kernels)
        {
            ++checked;
            SCOPED_TRACE("kernel '" + kernel.name + "'");
            ASSERT_EQ(kernel.sources.size(), 2U);
            ASSERT_EQ(kernel.sources.count("segment"), 1U);
            ASSERT_EQ(kernel.sources.count("reduce"), 1U);
            const auto& segment = kernel.sources.at("segment");
            const auto& reduce = kernel.sources.at("reduce");
            EXPECT_EQ(segment.kind, ingestor::KernelSourceKind::KPACK);
            EXPECT_EQ(reduce.kind, ingestor::KernelSourceKind::KPACK);
            EXPECT_EQ(reduce.library, segment.library);
            EXPECT_EQ(reduce.tocKey, segment.tocKey);
            EXPECT_NE(reduce.symbol, segment.symbol);
            EXPECT_EQ(segment.sha256.size(), 64U);
            EXPECT_EQ(reduce.sha256.size(), 64U);
            // An LSE-on twin's reduce also writes the stats output: one more trailing pointer.
            const bool emitsLse = kernel.name.size() > LSE_SUFFIX.size()
                                  && kernel.name.compare(kernel.name.size() - LSE_SUFFIX.size(),
                                                         LSE_SUFFIX.size(),
                                                         LSE_SUFFIX)
                                         == 0;
            lseOn += emitsLse ? 1U : 0U;
            EXPECT_EQ(integerField(kernel, "emit_lse").value_or(0), emitsLse ? 1 : 0);
            // A bias kernel's segment ends with the attn_mask pointer and its three strides.
            const bool addsBias = integerField(kernel, "use_additive_bias").value_or(0) == 1;
            biasOn += addsBias ? 1U : 0U;
            biasLseOn += addsBias && emitsLse ? 1U : 0U;
            ASSERT_EQ(segment.signature.size(), SEGMENT_ARGUMENTS + (addsBias ? 4U : 0U));
            if(addsBias)
            {
                const auto& args = segment.signature;
                EXPECT_EQ(args.at(SEGMENT_ARGUMENTS).name, "additive_bias_ptr");
                EXPECT_EQ(args.at(SEGMENT_ARGUMENTS + 1).name, "additive_bias_batch_stride");
                EXPECT_EQ(args.at(SEGMENT_ARGUMENTS + 2).name, "additive_bias_head_stride");
                EXPECT_EQ(args.at(SEGMENT_ARGUMENTS + 3).name, "additive_bias_sq_stride");
            }
            ASSERT_EQ(reduce.signature.size(), REDUCE_ARGUMENTS + (emitsLse ? 1U : 0U));
            EXPECT_EQ(segment.signature.front().name, "segm_output_ptr");
            EXPECT_EQ(reduce.signature.front().name, "output_ptr");
            EXPECT_EQ(reduce.signature.back().name, emitsLse ? "lse_ptr" : "num_query_heads");
        }
    }
    EXPECT_GT(checked, 0U) << "the loaded set holds no kernels to check";
    // An LSE-on twin, a bias twin and a bias+LSE twin per cell: the catalog's 116 cells.
    EXPECT_EQ(lseOn, 232U);
    EXPECT_EQ(biasOn, 232U);
    EXPECT_EQ(biasLseOn, 116U);
}

/// A graph with an attn_mask is served only by a bias kernel (use_additive_bias 1), and one that
/// also asks for stats only by a bias kernel whose reduce writes the LSE, so every cell (dtype,
/// head size, head counts, block size, mask and window) must ship one of each emit_lse; and
/// exactly one, so the ranker has no bias choice to make that it was never trained on.
TEST(TestGfx950AttentionUnified3DCatalogTiles, EveryCellShipsExactlyOneBiasKernel)
{
    std::map<std::string, std::size_t> biasKernels;
    for(const auto& pack : loadedSet(GFX950_ATTENTION_UNIFIED_3D_ENGINE_NAME).packs)
    {
        for(const auto& kernel : pack.kernels)
        {
            const auto dtype = stringField(kernel, "dtype");
            ASSERT_TRUE(dtype.has_value()) << "kernel '" << kernel.name << "' carries no dtype";
            std::string cell = *dtype;
            for(const char* field : {"head_size",
                                     "num_query_heads",
                                     "num_kv_heads",
                                     "block_size",
                                     "mask_type",
                                     "sliding_window",
                                     "emit_lse"})
            {
                const auto value = integerField(kernel, field);
                ASSERT_TRUE(value.has_value())
                    << "kernel '" << kernel.name << "' carries no " << field;
                cell += std::string(" ") + field + "=" + std::to_string(*value);
            }
            const auto bias = integerField(kernel, "use_additive_bias").value_or(0);
            ASSERT_TRUE(bias == 0 || bias == 1) << "kernel '" << kernel.name << "'";
            biasKernels[cell] += static_cast<std::size_t>(bias);
        }
    }
    ASSERT_FALSE(biasKernels.empty()) << "the loaded set holds no kernels";
    for(const auto& [cell, count] : biasKernels)
    {
        EXPECT_EQ(count, 1U) << "cell " << cell << " ships " << count << " bias kernels";
    }
}

} // namespace

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
