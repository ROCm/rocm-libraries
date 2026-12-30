// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <cmath>
#include <exception>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_plugin_sdk/ingestor/Catalog.hpp>
#include <hipdnn_plugin_sdk/ingestor/Descriptors.hpp>
#include <hipdnn_plugin_sdk/ingestor/KernelDefinition.hpp>
#include <hipdnn_plugin_sdk/ingestor/NativeRegistry.hpp>
#include <hipdnn_plugin_sdk/ingestor/UhdKernelHeuristic.hpp>

#include "engines/kernel_ingestor_engine/IngestorPacks.hpp"
#include "engines/kernel_ingestor_engine/packs/ConvNchwTranspose.hpp"
#include "tests/engines/kernel_ingestor_engine/packs/IngestorPackTestSupport.hpp"
#include "tests/engines/kernel_ingestor_engine/packs/ModelBindingTestSupport.hpp"

/**
 * @file ConvAotModelBindingTestSupport.hpp
 * @brief The ModelBinding census of a conv AOT engine's trained kernel ranker, shared by
 *        the per-engine suites (the dgrad ones through ConvDgradModelBindingTestSupport.hpp,
 *        TestGfx942ConvFwdAotModelBinding.cpp, and TestGfx1250ConvFwdAotModelBinding.cpp
 *        for its catalog): the ranker its UED binds must survive the
 *        loader's pre-flight, and it must score every kernel the packed catalog ships.
 *
 * Both failures are silent at run time. The loader prunes a model it refuses (a
 * trained_against id that does not match the UED, KMD or UMD) with a log line, and the
 * ranker that cannot encode a kernel's metadata (a categorical value its
 * categorical_encoding lacks, as a family added after training gives) throws inside the
 * ranking, which UhdKernelHeuristic catches and logs before ranking every candidate by
 * priority. tflops is the default ranking metric, so either way the model is not used and
 * no other test notices. The census scores every shipped kernel with the bound model on
 * the graphs its suite names for each dtype (a dense and a depthwise convolution of the
 * engine's operation) and fails the build instead.
 *
 * A bound model the packed tree lacks (its `model.bin` never pulled) is judged as
 * ModelBindingTestSupport.hpp describes. Each suite keeps its own TEST names, which
 * src/tests/CMakeLists.txt registers per suite.
 */
namespace hip_kernel_provider::kernel_ingestor_engine::conv_aot_model_binding_test
{

/// The metric the trained ranker declares, and the arch key the UED binds it under unless
/// the engine names another (CensusEngine::rankerKey).
constexpr const char* METRIC = "tflops";
constexpr const char* ARCH_KEY = "default";
constexpr const char* ROLE = "L2 sort_kernel_catalog";

/// One conv AOT engine as its census runs it: its name, the device its graphs are matched
/// for, and the UED sort_kernel_catalog key its ranker is bound under ("default", or the
/// arch for a UED that binds per arch).
struct CensusEngine
{
    const char* name;
    const char* arch;
    int warpSize;
    const char* rankerKey = ARCH_KEY;
};

/// One graph a dtype's kernels are scored on, and how a failure names it.
struct ScoredGraph
{
    std::string description;
    flatbuffers::FlatBufferBuilder graph;
};

inline hipdnn_plugin_sdk::ingestor::DeviceProperties deviceOf(const CensusEngine& engine)
{
    hipdnn_plugin_sdk::ingestor::DeviceProperties properties;
    properties.gcnArchName = engine.arch;
    properties.warpSize = engine.warpSize;
    return properties;
}

/// Whether @p kernel is a helper the engine loads beside its instances and never matches,
/// so no catalog the ranker sees holds one and the ranker was trained without it:
///   - an NCHW transpose (direct_variant "nchw_transpose", conv_nchw::TRANSPOSE_VARIANT),
///     which copies an operand to or from NHWC outside the conv kernel. Every conv AOT
///     bundle ships them; the dgrad bundles mark them kernel_family 2 as well, the forward
///     ones leave kernel_family at its KMD default (the forward KMDs define no helper
///     family), so the variant is what identifies one;
///   - a dgrad helper (kernel_family 2): an MFMA pipeline's weight transform or the
///     engine's table-upload kernel (direct_variant "table_upload", which an implicit-GEMM
///     dispatch launches to write its record tables into the workspace).
inline bool isHelperKernel(const hipdnn_plugin_sdk::ingestor::KernelDefinition& kernel)
{
    if(kernel.metadata.count("direct_variant") != 0
       && kernel.getStringMetadata("direct_variant") == conv_nchw::TRANSPOSE_VARIANT)
    {
        return true;
    }
    return kernel.metadata.count("kernel_family") != 0
           && kernel.getIntMetadata("kernel_family") == 2;
}

/// Every selectable kernel the packed catalog ships, as the engine's catalog holds it (a
/// field the descriptor omits takes the KMD default), by dtype; helpers (isHelperKernel)
/// are left out.
inline std::map<std::string, std::vector<hipdnn_plugin_sdk::ingestor::KernelDefinition>>
    shippedKernelsByDtype(const hipdnn_plugin_sdk::ingestor::DescriptorSet& set)
{
    std::map<std::string, std::vector<hipdnn_plugin_sdk::ingestor::KernelDefinition>> byDtype;
    for(const auto& pack : set.packs)
    {
        for(const auto& kernel : pack.kernels)
        {
            hipdnn_plugin_sdk::ingestor::KernelDefinition definition;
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
            if(isHelperKernel(definition))
            {
                continue;
            }
            byDtype[definition.getStringMetadata("dtype")].push_back(std::move(definition));
        }
    }
    return byDtype;
}

/// TheBoundL2KernelRankerLoads: @p engine's UED binds a ranker that survived the loader's
/// pre-flight (expectBoundRankerLoads).
inline void expectBoundRankerLoads(const CensusEngine& engine)
{
    testing::expectBoundRankerLoads(testing::loadedSet(engine.name), METRIC, engine.rankerKey);
}

/// TheBoundL2KernelRankerScoresEveryShippedKernel: the ranker @p engine's UED binds scores
/// every kernel it ships, one at a time and as one catalog, on each graph @p scoredGraphs
/// returns for the kernels' dtype. @p operation names the ranker in its log lines ("conv
/// dgrad"); @p scoredGraphs takes a DataType and returns a std::vector<ScoredGraph>.
template <typename ScoredGraphs>
void expectBoundRankerScoresEveryShippedKernel(const CensusEngine& engine,
                                               const char* operation,
                                               ScoredGraphs&& scoredGraphs)
{
    namespace ingestor = hipdnn_plugin_sdk::ingestor;
    namespace data_objects = hipdnn_flatbuffers_sdk::data_objects;

    const auto& set = testing::loadedSet(engine.name);
    if(!testing::packedTreeObligesLoad(
           testing::boundIds(set.engine.sortKernelCatalog, engine.rankerKey), ROLE))
    {
        return;
    }
    const auto* model = testing::findModel(set.heuristicsByMetric, METRIC, engine.rankerKey);
    ASSERT_NE(model, nullptr) << "no " << METRIC
                              << " ranker loaded (see TheBoundL2KernelRankerLoads)";

    // The checks makeEngine()'s ranker makes when it first resolves the model.
    const auto ranker = ingestor::UhdKernelHeuristic::tryCreate(*model,
                                                                std::string(engine.arch) + " "
                                                                    + operation + " ranker",
                                                                set.engine.knobs,
                                                                set.schema.fieldNames());
    ASSERT_NE(ranker, nullptr) << "the bound " << METRIC
                               << " ranker cannot be brought up; kernels rank by priority";

    registerNativeIngestorSymbols();
    const auto graphMatch
        = ingestor::GraphMatchRegistry::resolve(set.engine.graphMatchNativeSymbol);
    const auto byDtype = shippedKernelsByDtype(set);
    ASSERT_EQ(byDtype.size(), 2U) << "the catalog ships fp16 and bf16 kernels";
    for(const auto& [dtype, kernels] : byDtype)
    {
        const auto graphDtype
            = dtype == "bf16" ? data_objects::DataType::BFLOAT16 : data_objects::DataType::HALF;
        std::vector<ScoredGraph> graphs = scoredGraphs(graphDtype);
        ASSERT_FALSE(graphs.empty()) << "no graph to score the " << dtype << " kernels on";
        for(auto& scored : graphs)
        {
            const testing::GraphFixture graph(std::move(scored.graph), deviceOf(engine));
            auto context = graph.context();
            context.rankingMetric = METRIC;
            const auto bound = graphMatch(context);
            ASSERT_TRUE(bound.has_value())
                << "the engine does not serve the " << dtype << " graph " << scored.description;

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
                        unscored.push_back(kernel.name + " (score " + std::to_string(score) + ")");
                    }
                }
                catch(const std::exception& error)
                {
                    unscored.push_back(kernel.name + " (" + error.what() + ")");
                }
            }
            EXPECT_TRUE(unscored.empty())
                << "the bound " << METRIC << " ranker cannot score " << unscored.size() << " of "
                << kernels.size() << " shipped " << dtype << " kernels on the graph "
                << scored.description << ", so a graph any of them serves ranks its whole "
                << "catalog by priority; first: " << unscored.front();

            // The whole catalog as one ranking: a ranking that fails falls back to declared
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
                << "the " << dtype << " catalog's ranking fell back to declared order on the "
                << "graph " << scored.description;
        }
    }
}

} // namespace hip_kernel_provider::kernel_ingestor_engine::conv_aot_model_binding_test

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
