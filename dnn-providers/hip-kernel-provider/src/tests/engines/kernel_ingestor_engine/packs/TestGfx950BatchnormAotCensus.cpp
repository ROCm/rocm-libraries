// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <cstddef>
#include <cstdint>
#include <set>
#include <string>
#include <string_view>
#include <variant>

#include <gtest/gtest.h>

#include <hipdnn_plugin_sdk/ingestor/Descriptors.hpp>
#include <hipdnn_plugin_sdk/ingestor/NativeHooks.hpp>

#include "engines/kernel_ingestor_engine/KernelIngestorEngine.hpp"
#include "tests/engines/kernel_ingestor_engine/packs/IngestorPackTestSupport.hpp"

/**
 * @file TestGfx950BatchnormAotCensus.cpp
 * @brief What the three gfx950 batchnorm AOT engines (hipkernel:Gfx950BatchnormInferAot,
 *        hipkernel:Gfx950BatchnormFwdTrainAot, hipkernel:Gfx950BatchnormBwdAot) load, beyond
 *        the generated pack inventory: the instance count of each shipped bundle, how many of
 *        them are helper kernels that a plan launches but the engine never offers as a
 *        candidate, and that every native symbol a descriptor names resolves.
 *
 * Hand-written, beside the generated TestGfx950Batchnorm<Op>AotPacks, in the census binary:
 * each case reads the shipped descriptor shard through the loader. Which instances a graph
 * is served by is the unit binary's TestGfx950BatchnormAotMatchers.
 */
namespace
{

using namespace hip_kernel_provider::kernel_ingestor_engine;
using namespace hip_kernel_provider::kernel_ingestor_engine::testing;
namespace ingestor = hipdnn_plugin_sdk::ingestor;

/// One engine's shipped catalog: its native symbols and how many instances of each role the
/// bundle carries (a helper is a launch of another instance's plan, not a candidate).
struct Shipped
{
    PackSymbols symbols;
    std::size_t instances;
    std::size_t helpers;
};

// clang-format off
constexpr Shipped INFER{{"hipkernel:Gfx950BatchnormInferAot",
                         "hipkernel.gfx950_batchnorm_infer_aot.graph_match", "",
                         "hipkernel.gfx950_batchnorm_infer_aot.kernel_match",
                         "hipkernel.gfx950_batchnorm_infer_aot.score",
                         "hipkernel.gfx950_batchnorm_infer_aot.dispatch", "", "", ""},
                        131, 0};
constexpr Shipped FWD_TRAIN{{"hipkernel:Gfx950BatchnormFwdTrainAot",
                             "hipkernel.gfx950_batchnorm_fwd_train_aot.graph_match", "",
                             "hipkernel.gfx950_batchnorm_fwd_train_aot.kernel_match",
                             "hipkernel.gfx950_batchnorm_fwd_train_aot.score",
                             "hipkernel.gfx950_batchnorm_fwd_train_aot.dispatch", "", "", ""},
                            518, 32};
constexpr Shipped BWD{{"hipkernel:Gfx950BatchnormBwdAot",
                       "hipkernel.gfx950_batchnorm_bwd_aot.graph_match", "",
                       "hipkernel.gfx950_batchnorm_bwd_aot.kernel_match",
                       "hipkernel.gfx950_batchnorm_bwd_aot.score",
                       "hipkernel.gfx950_batchnorm_bwd_aot.dispatch", "", "", ""},
                      619, 152};
// clang-format on

void expectInstanceCount(const Shipped& shipped)
{
    const auto& set = loadedSet(shipped.symbols.engineName);
    std::size_t instances = 0;
    std::set<std::string> names;
    std::set<ingestor::DescriptorId> ids;
    for(const auto& pack : set.packs)
    {
        for(const auto& kernel : pack.kernels)
        {
            ++instances;
            names.insert(kernel.name);
            ids.insert(kernel.id);
        }
    }
    EXPECT_EQ(instances, shipped.instances);
    EXPECT_EQ(names.size(), shipped.instances) << "a kernel name repeats";
    EXPECT_EQ(ids.size(), shipped.instances) << "a kernel id repeats";
}

void expectHelperSplit(const Shipped& shipped)
{
    const auto& set = loadedSet(shipped.symbols.engineName);
    std::size_t helpers = 0;
    std::size_t primaries = 0;
    for(const auto& pack : set.packs)
    {
        for(const auto& kernel : pack.kernels)
        {
            const auto field = kernel.metadata.find("helper");
            ASSERT_NE(field, kernel.metadata.end()) << kernel.name << " carries no helper field";
            const auto flag = std::get<int64_t>(field->second);
            ASSERT_TRUE(flag == 0 || flag == 1) << kernel.name;
            (flag == 1 ? helpers : primaries) += 1;
            EXPECT_TRUE(std::holds_alternative<std::string>(kernel.metadata.at("dtype")));
            EXPECT_TRUE(std::holds_alternative<std::string>(kernel.metadata.at("out_dtype")));
        }
    }
    EXPECT_EQ(helpers, shipped.helpers);
    EXPECT_EQ(primaries, shipped.instances - shipped.helpers);
    EXPECT_GT(primaries, 0U);
}

void expectSymbolsResolve(const Shipped& shipped)
{
    // resolve() throws for a name nothing registered.
    EXPECT_NO_THROW(static_cast<void>(graphMatcher(shipped.symbols)));
    EXPECT_NO_THROW(static_cast<void>(kernelMatcher(shipped.symbols)));
    EXPECT_NO_THROW(static_cast<void>(scorer(shipped.symbols)));
    EXPECT_NO_THROW(static_cast<void>(dispatchHandler(shipped.symbols)));

    const auto& set = loadedSet(shipped.symbols.engineName);
    EXPECT_EQ(set.engine.graphMatchNativeSymbol, std::string(shipped.symbols.graphMatcher));
    ASSERT_TRUE(set.heuristic.has_value());
    EXPECT_EQ(set.heuristic->nativeSymbol, std::string(shipped.symbols.score));
    ASSERT_FALSE(set.dispatches.empty());
    for(const auto& dispatch : set.dispatches)
    {
        EXPECT_EQ(dispatch.dispatchSymbol, std::string(shipped.symbols.dispatch));
    }
    for(const auto& matcher : set.matchers)
    {
        EXPECT_EQ(matcher.scope, ingestor::MatchScope::KERNEL);
        EXPECT_EQ(matcher.matchSymbol, std::string(shipped.symbols.kernelMatcher));
    }
}

#define HKP_BN_CENSUS(SUITE, SHIPPED)                        \
    TEST(SUITE, ShipsTheExpectedInstanceCount)               \
    {                                                        \
        expectInstanceCount(SHIPPED);                        \
    }                                                        \
    TEST(SUITE, SplitsPrimariesFromHelpers)                  \
    {                                                        \
        expectHelperSplit(SHIPPED);                          \
    }                                                        \
    TEST(SUITE, ResolvesEveryNativeSymbolItsDescriptorsName) \
    {                                                        \
        expectSymbolsResolve(SHIPPED);                       \
    }

HKP_BN_CENSUS(TestGfx950BatchnormInferAotCensus, INFER)
HKP_BN_CENSUS(TestGfx950BatchnormFwdTrainAotCensus, FWD_TRAIN)
HKP_BN_CENSUS(TestGfx950BatchnormBwdAotCensus, BWD)

} // namespace

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
