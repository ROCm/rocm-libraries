// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <cmath>
#include <exception>
#include <map>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include <hipdnn_plugin_sdk/ingestor/Catalog.hpp>
#include <hipdnn_plugin_sdk/ingestor/Descriptors.hpp>
#include <hipdnn_plugin_sdk/ingestor/KernelDefinition.hpp>
#include <hipdnn_plugin_sdk/ingestor/NativeRegistry.hpp>
#include <hipdnn_plugin_sdk/ingestor/UhdKernelHeuristic.hpp>

#include "engines/kernel_ingestor_engine/IngestorPacks.hpp"
#include "tests/engines/kernel_ingestor_engine/packs/BatchnormAotTestGraphs.hpp"
#include "tests/engines/kernel_ingestor_engine/packs/IngestorPackTestSupport.hpp"
#include "tests/engines/kernel_ingestor_engine/packs/ModelBindingTestSupport.hpp"

/**
 * @file TestGfx950BatchnormAotModelBinding.cpp
 * @brief What the three gfx950 batchnorm AOT engines bind for ranking. Inference and backward:
 *        the native selector alone, whose score symbol must be registered, and no trained
 *        ranker under any metric or architecture key. Forward training: the native selector
 *        first, then the trained L2 kernel ranker (tflops, the default ranking metric) under
 *        the default key, which must survive the loader's pre-flight and score every kernel the packed catalog
 *        ships.
 *
 * A ranker the loader refuses, or one that cannot encode a kernel's metadata, is silent at
 * run time (the catalog falls back to its declared order), so the census fails the build
 * instead, as TestGfx1250ConvDgradAotModelBinding.cpp does for its engine.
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

constexpr const char* FWD_TRAIN = "hipkernel:Gfx950BatchnormFwdTrainAot";
constexpr const char* FWD_TRAIN_SCORE = "hipkernel.gfx950_batchnorm_fwd_train_aot.score";

/// Every kernel the packed catalog ships, as the engine's catalog holds it (a field the
/// descriptor omits takes the KMD default), by dtype.
std::map<std::string, std::vector<ingestor::KernelDefinition>>
    shippedKernelsByDtype(const ingestor::DescriptorSet& set)
{
    std::map<std::string, std::vector<ingestor::KernelDefinition>> byDtype;
    for(const auto& pack : set.packs)
    {
        for(const auto& kernel : pack.kernels)
        {
            ingestor::KernelDefinition definition;
            definition.kernelId = kernel.id;
            definition.packId = pack.id;
            definition.dispatchId = pack.dispatchId;
            definition.metadata = kernel.metadata;
            for(const auto& field : set.schema.fields)
            {
                if(field.defaultValue.has_value())
                {
                    definition.metadata.emplace(field.name, *field.defaultValue);
                }
            }
            definition.priority = kernel.priority;
            definition.name = kernel.name;
            byDtype[definition.getStringMetadata("dtype")].push_back(std::move(definition));
        }
    }
    return byDtype;
}

TEST(TestGfx950BatchnormFwdTrainAotModelBinding, BindsTheNativeSelectorFirst)
{
    const auto& set = loadedSet(FWD_TRAIN);
    const auto bound = boundIds(set.engine.sortKernelCatalog, ARCH_KEY);
    ASSERT_EQ(bound.size(), 2U) << "native selector + the tflops ranker";
    EXPECT_EQ(set.engine.sortKernelCatalog.size(), 1U) << "a ranker is bound for a second key";
    ASSERT_TRUE(set.heuristic.has_value());
    EXPECT_EQ(set.heuristic->adapter, ingestor::UhdAdapter::NATIVE);
    EXPECT_EQ(set.heuristic->nativeSymbol, std::string(FWD_TRAIN_SCORE));
    registerNativeIngestorSymbols();
    EXPECT_TRUE(ingestor::ScoreRegistry::isRegistered(FWD_TRAIN_SCORE));
}

TEST(TestGfx950BatchnormFwdTrainAotModelBinding, TheBoundL2KernelRankerLoads)
{
    expectBoundRankerLoads(loadedSet(FWD_TRAIN), "tflops", ARCH_KEY);
}

TEST(TestGfx950BatchnormFwdTrainAotModelBinding, TheBoundL2KernelRankerScoresEveryShippedKernel)
{
    namespace bn = hip_kernel_provider::kernel_ingestor_engine::batchnorm_aot;
    namespace graphs = hip_kernel_provider::kernel_ingestor_engine::batchnorm_aot_test::graphs;
    const auto& set = loadedSet(FWD_TRAIN);
    if(!packedTreeObligesLoad(boundIds(set.engine.sortKernelCatalog, ARCH_KEY),
                              "L2 sort_kernel_catalog"))
    {
        return;
    }
    registerNativeIngestorSymbols();
    const auto graphMatch
        = ingestor::GraphMatchRegistry::resolve(set.engine.graphMatchNativeSymbol);
    const auto byDtype = shippedKernelsByDtype(set);
    ASSERT_EQ(byDtype.size(), 3U) << "the catalog ships fp16, bf16 and fp32 kernels";
    const std::map<std::string, bn::Dtype> dtypes{
        {"fp16", bn::Dtype::FP16}, {"bf16", bn::Dtype::BF16}, {"fp32", bn::Dtype::FP32}};
    {
        const char* metric = "tflops";
        const auto* model = findModel(set.heuristicsByMetric, metric, ARCH_KEY);
        ASSERT_NE(model, nullptr) << "no " << metric
                                  << " ranker loaded (see TheBoundL2KernelRankerLoads)";
        // The checks makeEngine()'s ranker makes when it first resolves the model.
        const auto ranker = ingestor::UhdKernelHeuristic::tryCreate(
            *model, "gfx950 batchnorm fwd_train ranker", set.engine.knobs, set.schema.fieldNames());
        ASSERT_NE(ranker, nullptr)
            << "the bound " << metric << " ranker cannot be brought up; kernels rank by priority";
        for(const auto& [dtype, kernels] : byDtype)
        {
            ASSERT_TRUE(dtypes.count(dtype) == 1) << "unexpected catalog dtype " << dtype;
            for(const auto layout : {bn::Layout::NCHW, bn::Layout::NHWC})
            {
                const auto fixture = graphs::fixtureOf(
                    graphs::graphOf(graphs::problem(bn::Op::FWD_TRAIN, layout, dtypes.at(dtype))));
                auto context = fixture.context();
                context.rankingMetric = metric;
                const auto bound = graphMatch(context);
                ASSERT_TRUE(bound.has_value())
                    << "the engine does not serve the " << dtype << " training graph";

                // One kernel at a time, so a failure names the kernels the model cannot encode.
                std::vector<std::string> unscored;
                for(const auto& kernel : kernels)
                {
                    try
                    {
                        // score() reports an unusable prediction (NaN, infinite or not
                        // positive) as 0, which ranks the kernel last.
                        const auto score = ranker->score(context, *bound, kernel);
                        if(!std::isfinite(score) || score <= 0.0)
                        {
                            unscored.push_back(kernel.name + " (score " + std::to_string(score)
                                               + ")");
                        }
                    }
                    catch(const std::exception& error)
                    {
                        unscored.push_back(kernel.name + " (" + error.what() + ")");
                    }
                }
                EXPECT_TRUE(unscored.empty())
                    << "the bound " << metric << " ranker cannot score " << unscored.size()
                    << " of " << kernels.size() << " shipped " << dtype
                    << " kernels; first: " << (unscored.empty() ? "" : unscored.front());

                // The whole catalog as one ranking: a failed ranking falls back to declared
                // order, whose every score is 0.
                ingestor::Catalog catalog;
                catalog.bound = *bound;
                for(const auto& kernel : kernels)
                {
                    catalog.entries.push_back(&kernel);
                }
                const auto ranking = ranker->rankScored(catalog, context);
                ASSERT_EQ(ranking.size(), kernels.size());
                EXPECT_TRUE(std::isfinite(ranking.front().score) && ranking.front().score > 0.0)
                    << "the " << dtype << " catalog's ranking fell back to declared order";
            }
        }
    }
}

TEST(TestGfx950BatchnormBwdAotModelBinding, BindsTheNativeSelectorAndNoTrainedModel)
{
    expectNativeSelectorOnly("hipkernel:Gfx950BatchnormBwdAot",
                             "hipkernel.gfx950_batchnorm_bwd_aot.score");
}

} // namespace

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
