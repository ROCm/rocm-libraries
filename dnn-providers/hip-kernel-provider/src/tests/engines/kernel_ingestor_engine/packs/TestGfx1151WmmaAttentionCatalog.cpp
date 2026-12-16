// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <map>
#include <set>
#include <string>
#include <string_view>
#include <variant>

#include <gtest/gtest.h>

#include <hipdnn_plugin_sdk/ingestor/Descriptors.hpp>

#include "engines/kernel_ingestor_engine/IngestorPacks.hpp"
#include "engines/kernel_ingestor_engine/packs/Gfx1151WmmaAttentionCatalog.hpp"
#include "tests/engines/kernel_ingestor_engine/packs/IngestorPackTestSupport.hpp"

/**
 * @file TestGfx1151WmmaAttentionCatalog.cpp
 * @brief Census of the hipkernel:Gfx1151WmmaAttention catalog against the lists the
 *        engine and its GPU suites state in Gfx1151WmmaAttentionCatalog.hpp: the page
 *        sizes the graph matcher admits and the architectures the GPU suites run on, and
 *        the bias kinds each object family ships.
 *
 * A page size added to the catalog alone would ship objects the matcher declines, and one
 * dropped from it would leave the matcher admitting graphs no object serves; an
 * architecture outside the list would ship objects the GPU suites skip on, and one listed
 * but dropped from the catalog would leave the GPU suites running where nothing serves.
 *
 * Each run reads one arch's shard. The census is registered at every wired arch the list
 * names (src/tests/CMakeLists.txt reads it from the header), not only where the engine
 * ships, so a dropped arch loads no set for the engine and both cases fail there.
 *
 * Hand-written, not generated: it belongs to the census binary beside the generated
 * TestGfx1151WmmaAttentionPacks, and is registered with its own hkp_register_census_tests()
 * call in src/tests/CMakeLists.txt.
 */
namespace
{

using namespace hip_kernel_provider::kernel_ingestor_engine;
using namespace hip_kernel_provider::kernel_ingestor_engine::testing;

TEST(TestGfx1151WmmaAttentionCatalog, ShipsPagedObjectsForExactlyTheMatchersPageSizes)
{
    const auto& set = loadedSet(GFX1151_WMMA_ATTENTION_ENGINE_NAME);

    std::set<int64_t> shipped;
    std::size_t kernels = 0;
    for(const auto& pack : set.packs)
    {
        for(const auto& kernel : pack.kernels)
        {
            ++kernels;
            const auto it = kernel.metadata.find("page_block_size");
            if(it == kernel.metadata.end())
            {
                continue;
            }
            const auto* page = std::get_if<int64_t>(&it->second);
            ASSERT_NE(page, nullptr)
                << "kernel '" << kernel.name << "' carries a non-integer page_block_size";
            if(*page > 0)
            {
                shipped.insert(*page);
            }
        }
    }
    ASSERT_GT(kernels, 0U) << "the loaded set holds no kernels to check";
    const std::set<int64_t> stated(GFX1151_WMMA_ATTENTION_PAGE_SIZES.begin(),
                                   GFX1151_WMMA_ATTENTION_PAGE_SIZES.end());
    EXPECT_EQ(shipped, stated)
        << "the paged objects' page_block_size values and GFX1151_WMMA_ATTENTION_PAGE_SIZES "
           "differ";
}

TEST(TestGfx1151WmmaAttentionCatalog, ShipsForNoArchitectureOutsideTheStatedList)
{
    const auto& set = loadedSet(GFX1151_WMMA_ATTENTION_ENGINE_NAME);

    std::size_t kernels = 0;
    for(const auto& pack : set.packs)
    {
        for(const auto& kernel : pack.kernels)
        {
            ++kernels;
            EXPECT_FALSE(kernel.arch.empty())
                << "kernel '" << kernel.name << "' names no architecture";
            for(const auto& arch : kernel.arch)
            {
                EXPECT_NE(std::find(GFX1151_WMMA_ATTENTION_ARCHS.begin(),
                                    GFX1151_WMMA_ATTENTION_ARCHS.end(),
                                    arch),
                          GFX1151_WMMA_ATTENTION_ARCHS.end())
                    << "kernel '" << kernel.name << "' ships for " << arch
                    << ", which GFX1151_WMMA_ATTENTION_ARCHS does not list";
            }
        }
    }
    EXPECT_GT(kernels, 0U) << "the loaded set holds no kernels to check";
}

/// A string metadata field of @p kernel, or @p fallback when it is absent (the KMD
/// defaults the dense objects leave implicit).
std::string stringField(const hipdnn_plugin_sdk::ingestor::KernelDescriptor& kernel,
                        const std::string& field,
                        const std::string& fallback)
{
    const auto it = kernel.metadata.find(field);
    if(it == kernel.metadata.end())
    {
        return fallback;
    }
    const auto* value = std::get_if<std::string>(&it->second);
    return value == nullptr ? std::string("<not a string>") : *value;
}

/// An integer metadata field of @p kernel, or @p fallback when it is absent.
int64_t intField(const hipdnn_plugin_sdk::ingestor::KernelDescriptor& kernel,
                 const std::string& field,
                 int64_t fallback)
{
    const auto it = kernel.metadata.find(field);
    if(it == kernel.metadata.end())
    {
        return fallback;
    }
    const auto* value = std::get_if<int64_t>(&it->second);
    return value == nullptr ? -1 : *value;
}

/// The bias kinds each object geometry ships, keyed by everything but the bias.
std::map<std::string, std::set<std::string>> biasKindsByGeometry(std::string_view engine)
{
    std::map<std::string, std::set<std::string>> kinds;
    for(const auto& pack : loadedSet(engine).packs)
    {
        for(const auto& kernel : pack.kernels)
        {
            std::string key = stringField(kernel, "dtype", "?") + " "
                              + stringField(kernel, "kind", "?") + " "
                              + stringField(kernel, "mask_mode", "?") + " "
                              + stringField(kernel, "layout", "dense");
            for(const char* field : {"head_size",
                                     "head_size_v",
                                     "block_m",
                                     "block_size",
                                     "dv_split",
                                     "page_block_size",
                                     "dense_q",
                                     "seqused_q",
                                     "sinks"})
            {
                key += std::string(" ") + field + "=" + std::to_string(intField(kernel, field, 0));
            }
            kinds[key].insert(stringField(kernel, "bias", "?"));
        }
    }
    return kinds;
}

// The additive bias reaches every object family hipDNN can serve with one: each dense
// prefill and decode object and each paged object without sinks ships beside FP32 and
// Q-dtype bias siblings of the same geometry (so a bias graph is served wherever the
// unbiased one is), and no sinks object takes a bias (the matcher declines that graph).
TEST(TestGfx1151WmmaAttentionCatalog, EveryObjectWithoutSinksShipsEachBiasKind)
{
    const std::set<std::string> everyKind{"none", "f32", "q"};
    for(const auto engine : {GFX1151_WMMA_ATTENTION_ENGINE_NAME,
                             std::string_view("hipkernel:Gfx1151WmmaAttentionDecode")})
    {
        const auto kinds = biasKindsByGeometry(engine);
        ASSERT_FALSE(kinds.empty()) << engine << ": the loaded set holds no kernels to check";
        for(const auto& [geometry, shipped] : kinds)
        {
            if(geometry.find("sinks=1") != std::string::npos)
            {
                EXPECT_EQ(shipped, std::set<std::string>{"none"})
                    << engine << " " << geometry << ": a sinks object takes no bias";
            }
            else
            {
                EXPECT_EQ(shipped, everyKind)
                    << engine << " " << geometry << ": not every bias kind ships";
            }
        }
    }
}

} // namespace

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
