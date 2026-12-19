// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_JITKC)

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>

#include <hipdnn_plugin_sdk/PluginException.hpp>
#include <hipdnn_plugin_sdk/ingestor/IKernelDispatchHandler.hpp>
#include <hipdnn_plugin_sdk/ingestor/KernelDefinition.hpp>
#include <hipdnn_plugin_sdk/ingestor/MatchContext.hpp>
#include <hipdnn_plugin_sdk/ingestor/SymbolScope.hpp>

#include "core/Handle.hpp"
#include "engines/kernel_ingestor_engine/IngestorPacks.hpp"
#include "engines/kernel_ingestor_engine/JitkcEnginePacks.hpp"
#include "engines/kernel_ingestor_engine/JitkcFamilyPack.hpp"
#include "engines/kernel_ingestor_engine/JitkcKernelCode.hpp"

/**
 * @file JitkcTestRownormPack.cpp
 * @brief The pack of the test-only engine test:rownorm (hkp_engine.cmake beside this file).
 *
 * Built into the plugin only with HIPKERNELPROVIDER_JITKC_TESTS, and no shipped descriptor
 * names it: it proves the generic registration (pack, label, dispatch symbols, order rule)
 * without a product engine. It is a family of one, built with jitkcFamilyPack() the way a
 * product family pack is. It registers the four symbols rownorm's descriptor names
 * (jitkc/tests/kernels/rownorm/rownorm.jitkcd.json, `hipdnn.symbols`) and serves no graph.
 */
namespace hip_kernel_provider::kernel_ingestor_engine
{

using namespace hipdnn_plugin_sdk::ingestor;

namespace
{

constexpr std::string_view GRAPH_MATCHER_SYMBOL = "test.rownorm.graph_match";
constexpr std::string_view KERNEL_MATCHER_SYMBOL = "test.rownorm.kernel_match";
constexpr std::string_view SCORE_SYMBOL = "test.rownorm.score";
constexpr std::string_view DISPATCH_SYMBOL = "test.rownorm.dispatch";

/// No graph: the engine is never applicable.
std::optional<BoundTokens> graphMatches(const MatchContext& /*context*/)
{
    return std::nullopt;
}

bool kernelMatches(const MatchContext& /*context*/,
                   const BoundTokens& /*bound*/,
                   const KernelDefinition& /*kernel*/)
{
    return false;
}

double score(const MatchContext& /*context*/,
             const BoundTokens& /*bound*/,
             const KernelDefinition& /*kernel*/)
{
    return 0.0;
}

class DispatchHandler : public IKernelDispatchHandler<Handle>
{
public:
    size_t workspaceBytes(const MatchContext& /*context*/,
                          const BoundTokens& /*bound*/,
                          const KernelDefinition& /*kernel*/) const override
    {
        return 0;
    }

    std::unique_ptr<PreparedDispatch> prepare(const MatchContext& /*context*/,
                                              const BoundTokens& /*bound*/,
                                              const KernelDefinition& /*kernel*/) const override
    {
        throw hipdnn_plugin_sdk::HipdnnPluginException(HIPDNN_PLUGIN_STATUS_NOT_APPLICABLE,
                                                       "test:rownorm serves no graph");
    }

    void launch(const Handle& /*handle*/,
                const PreparedDispatch& /*prepared*/,
                const hipdnnPluginDeviceBuffer_t* /*deviceBuffers*/,
                uint32_t /*numDeviceBuffers*/,
                void* /*workspace*/) const override
    {
        throw hipdnn_plugin_sdk::HipdnnPluginException(HIPDNN_PLUGIN_STATUS_NOT_APPLICABLE,
                                                       "test:rownorm serves no graph");
    }
};

void registerSymbols(SymbolScope<Handle>& scope)
{
    static const DispatchHandler s_dispatchHandler;
    scope.add(std::string(GRAPH_MATCHER_SYMBOL), &graphMatches);
    scope.add(std::string(KERNEL_MATCHER_SYMBOL), &kernelMatches);
    scope.add(std::string(SCORE_SYMBOL), &score);
    scope.add(std::string(DISPATCH_SYMBOL), &s_dispatchHandler);
}

// The engine's description. Its order rule is stated the way a product engine's is: the jitkc
// engine ranks after the shipped engine it overlaps.
JitkcEngineDescription rownormEngine()
{
    return JitkcEngineDescription{"test:rownorm",
                                  &registerSymbols,
                                  &resetJitkcPrebuiltCaches,
                                  {DISPATCH_SYMBOL},
                                  {EngineOrderRule{RMS_NORM_FWD_ENGINE_NAME, "test:rownorm"}}};
}

} // namespace

JitkcEnginePack jitkcEnginePackTestRownorm()
{
    return jitkcFamilyPack<&rownormEngine>(HKP_JITKC_PACK_LABEL);
}

} // namespace hip_kernel_provider::kernel_ingestor_engine

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_JITKC
