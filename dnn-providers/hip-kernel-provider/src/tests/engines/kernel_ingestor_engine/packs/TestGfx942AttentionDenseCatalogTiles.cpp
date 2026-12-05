// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <cstddef>
#include <cstdint>
#include <optional>

#include <gtest/gtest.h>

#include "engines/kernel_ingestor_engine/IngestorPacks.hpp"
#include "engines/kernel_ingestor_engine/packs/Gfx942AttentionDenseGeometry.hpp"
#include "engines/kernel_ingestor_engine/packs/Gfx942AttentionDenseLaunchValues.hpp"
#include "tests/engines/kernel_ingestor_engine/packs/AttentionDenseCatalogTileTestSupport.hpp"

/**
 * @file TestGfx942AttentionDenseCatalogTiles.cpp
 * @brief Census of the tiles the shipped hipkernel:Gfx942AttentionDense catalog declares,
 *        judged by the check the engine itself applies.
 *
 * The engine launches a loaded kernel only when its candidateTile() accepts the kernel's
 * head_size, block_m and block_n through isSupportedGfx942AttentionDenseTile(); a kernel
 * it declines ships but is never selected. This suite reads the kernels through the
 * descriptor loader and requires every one to pass that same check, so a catalog entry
 * the C++ engine cannot launch (a non-dividing tile, a missing field)
 * fails here instead of silently never running.
 *
 * Hand-written, not generated: it belongs to the census binary beside the generated
 * TestGfx942AttentionDensePacks, and is registered with its own hkp_register_census_tests()
 * call in src/tests/CMakeLists.txt.
 */
namespace
{

using namespace hip_kernel_provider::kernel_ingestor_engine;
using namespace hip_kernel_provider::kernel_ingestor_engine::testing;

TEST(TestGfx942AttentionDenseCatalogTiles, EveryShippedKernelsTileIsOneTheEngineLaunches)
{
    expectEveryShippedAttentionDenseTileIsLaunchable(GFX942_ATTENTION_DENSE_ENGINE_NAME,
                                                     &isSupportedGfx942AttentionDenseTile);
}

/// Every shipped kernel takes exactly the arguments the engine's current contract launches.
TEST(TestGfx942AttentionDenseCatalogTiles, EveryShippedKernelTakesTheArgumentsTheEngineLaunches)
{
    expectEveryShippedAttentionDenseKernelTakesTheLaunchedArguments(
        GFX942_ATTENTION_DENSE_ENGINE_NAME, gfx942AttentionDenseArch());
}

/// Every shipped kernel is judged by the engine as rocKE judges it: it reads its strides, or the
/// engine would hand it a strided graph it cannot address. Also one flip of each body class.
TEST(TestGfx942AttentionDenseCatalogTiles, EveryShippedKernelReadsItsStridesAsRockeSaysItDoes)
{
    expectEveryShippedAttentionDenseKernelReadsItsStridesAsRockeSaysItDoes(
        GFX942_ATTENTION_DENSE_ENGINE_NAME, "gfx942", gfx942AttentionDenseArch());
}

/// Every shipped kernel's band (causal, sliding_window, right_bound, causal_bottom_right; an
/// absent band field is the KMD default 0) is one attention_dense::maskFor binds, so no kernel
/// ships that no graph reaches: bottom-right is plain causal, a right bound is causal, and a
/// window is a whole number of key tiles. Each band kind past causal ships at least once.
TEST(TestGfx942AttentionDenseCatalogTiles, EveryShippedKernelsBandIsOneTheGraphMatchBinds)
{
    const auto& set = loadedSet(GFX942_ATTENTION_DENSE_ENGINE_NAME);
    std::size_t lookahead = 0;
    std::size_t leftOnly = 0;
    std::size_t twoSided = 0;
    std::size_t bottomRight = 0;
    for(const auto& pack : set.packs)
    {
        for(const auto& kernel : pack.kernels)
        {
            const auto field = [&kernel](const char* name, bool defaulted) {
                if(defaulted && kernel.metadata.count(name) == 0)
                {
                    return std::optional<int64_t>{0};
                }
                return attentionDenseIntegerField(kernel, name);
            };
            const auto causal = field("causal", false);
            const auto window = field("sliding_window", false);
            const auto blockN = field("block_n", false);
            const auto rightBound = field("right_bound", true);
            const auto br = field("causal_bottom_right", true);
            ASSERT_TRUE(causal.has_value() && window.has_value() && blockN.has_value()
                        && rightBound.has_value() && br.has_value())
                << "kernel '" << kernel.name << "' does not carry an integer band";
            SCOPED_TRACE("kernel '" + kernel.name + "'");
            EXPECT_TRUE(*causal == 0 || *causal == 1);
            EXPECT_TRUE(*br == 0 || *br == 1);
            EXPECT_GE(*window, 0);
            EXPECT_GE(*rightBound, 0);
            EXPECT_EQ(*window % *blockN, 0);
            if(*br == 1)
            {
                EXPECT_EQ(*causal, 1);
                EXPECT_EQ(*window, 0);
                EXPECT_EQ(*rightBound, 0);
            }
            if(*causal == 0)
            {
                EXPECT_EQ(*rightBound, 0);
            }
            lookahead += *causal == 1 && *window == 0 && *rightBound > 0 ? 1 : 0;
            leftOnly += *causal == 0 && *window > 0 ? 1 : 0;
            twoSided += *causal == 1 && *window > 0 && *rightBound > 0 ? 1 : 0;
            bottomRight += *br == 1 ? 1 : 0;
        }
    }
    EXPECT_GT(lookahead, 0U);
    EXPECT_GT(leftOnly, 0U);
    EXPECT_GT(twoSided, 0U);
    EXPECT_GT(bottomRight, 0U);
}

} // namespace

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
