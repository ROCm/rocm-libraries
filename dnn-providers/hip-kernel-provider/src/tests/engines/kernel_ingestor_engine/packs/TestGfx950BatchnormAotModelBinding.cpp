// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <string>
#include <string_view>

#include <gtest/gtest.h>

#include <hipdnn_plugin_sdk/ingestor/Descriptors.hpp>
#include <hipdnn_plugin_sdk/ingestor/NativeRegistry.hpp>

#include "engines/kernel_ingestor_engine/IngestorPacks.hpp"
#include "tests/engines/kernel_ingestor_engine/packs/IngestorPackTestSupport.hpp"
#include "tests/engines/kernel_ingestor_engine/packs/ModelBindingTestSupport.hpp"

/**
 * @file TestGfx950BatchnormAotModelBinding.cpp
 * @brief What the three gfx950 batchnorm AOT engines bind for ranking: the native selector
 *        alone, whose score symbol must be registered, and no trained ranker under any metric
 *        or architecture key. The forward-training engine's trained order lives in the native
 *        selector itself (the static default order model), not in a bound L2 ranker.
 *
 * A trained model that reaches the loaded set would re-rank the static order silently, so the
 * census fails the build instead.
 *
 * Hand-written, not generated: it belongs to the census binary beside the generated
 * TestGfx950Batchnorm<Op>AotPacks and is registered with its own hkp_register_census_tests()
 * call in src/tests/CMakeLists.txt.
 */
namespace
{

using namespace hip_kernel_provider::kernel_ingestor_engine;
using namespace hip_kernel_provider::kernel_ingestor_engine::testing;
namespace ingestor = hipdnn_plugin_sdk::ingestor;

constexpr const char* ARCH_KEY = "default";

void expectNativeSelectorOnly(std::string_view engineName, std::string_view scoreSymbol)
{
    const auto& set = loadedSet(engineName);

    // The UED binds the engine's own selector UHD for the default key and nothing else.
    const auto bound = boundIds(set.engine.sortKernelCatalog, ARCH_KEY);
    EXPECT_EQ(bound.size(), 1U);
    EXPECT_EQ(set.engine.sortKernelCatalog.size(), 1U) << "a ranker is bound for a second key";

    // No trained model reached the loaded set: every ranker held under any metric or
    // architecture key is the native selector.
    for(const auto& [metric, byArch] : set.heuristicsByMetric)
    {
        for(const auto& [archKey, ranker] : byArch)
        {
            EXPECT_EQ(ranker.adapter, ingestor::UhdAdapter::NATIVE)
                << "a trained model is bound to " << engineName << " (metric '" << metric
                << "', arch '" << archKey << "')";
        }
    }

    // The selector is native and its symbol is registered: an unregistered one drops the
    // descriptor and the engine silently ranks on priority.
    ASSERT_TRUE(set.heuristic.has_value());
    EXPECT_EQ(set.heuristic->adapter, ingestor::UhdAdapter::NATIVE);
    EXPECT_EQ(set.heuristic->nativeSymbol, std::string(scoreSymbol));
    registerNativeIngestorSymbols();
    EXPECT_TRUE(ingestor::ScoreRegistry::isRegistered(std::string(scoreSymbol)));
}

TEST(TestGfx950BatchnormInferAotModelBinding, BindsTheNativeSelectorAndNoTrainedModel)
{
    expectNativeSelectorOnly("hipkernel:Gfx950BatchnormInferAot",
                             "hipkernel.gfx950_batchnorm_infer_aot.score");
}

TEST(TestGfx950BatchnormFwdTrainAotModelBinding, BindsTheNativeSelectorAndNoTrainedModel)
{
    expectNativeSelectorOnly("hipkernel:Gfx950BatchnormFwdTrainAot",
                             "hipkernel.gfx950_batchnorm_fwd_train_aot.score");
}

TEST(TestGfx950BatchnormBwdAotModelBinding, BindsTheNativeSelectorAndNoTrainedModel)
{
    expectNativeSelectorOnly("hipkernel:Gfx950BatchnormBwdAot",
                             "hipkernel.gfx950_batchnorm_bwd_aot.score");
}

} // namespace

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
