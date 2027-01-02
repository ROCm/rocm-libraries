// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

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

/**
 * @file AttentionDropoutDumpNative.cpp
 * @brief `hipkernel:AttentionDropoutDump`: the engine the rocKE dropout dump kernel ships
 *        under (one kernel, built per arch shard), which serves no graph.
 *
 * The dump kernel is the second launch of the dropping rocKE attention engines, made by their
 * natives after the attention launch when a graph names an rng_dump (AttentionDropoutDump.hpp).
 * It ships as an op of its own so the attention catalogs stay unchanged; an op is an engine to
 * the descriptors, so this engine exists and declines every graph. Its kernel matcher
 * declines every kernel too, so nothing reaches the dispatch handler, which refuses rather than
 * launching anything.
 */
namespace hip_kernel_provider::kernel_ingestor_engine
{
namespace
{

using namespace hipdnn_plugin_sdk::ingestor;

// The contract with the installed descriptor files, which restate these same strings.
constexpr std::string_view GRAPH_MATCHER_SYMBOL = "hipkernel.attention_dropout_dump.graph_match";
constexpr std::string_view KERNEL_MATCHER_SYMBOL = "hipkernel.attention_dropout_dump.kernel_match";
constexpr std::string_view SCORE_SYMBOL = "hipkernel.attention_dropout_dump.score";
constexpr std::string_view DISPATCH_SYMBOL = "hipkernel.attention_dropout_dump.dispatch";

constexpr std::string_view SERVES_NO_GRAPH
    = "the rocKE attention dropout dump serves no graph: its kernel is the dropping attention "
      "engines' second launch";

std::optional<BoundTokens> attentionDropoutDumpGraphMatches(const MatchContext& /*context*/)
{
    return std::nullopt;
}

bool attentionDropoutDumpKernelMatches(const MatchContext& /*context*/,
                                       const BoundTokens& /*bound*/,
                                       const KernelDefinition& /*kernel*/)
{
    return false;
}

double attentionDropoutDumpScore(const MatchContext& /*context*/,
                                 const BoundTokens& /*bound*/,
                                 const KernelDefinition& /*kernel*/)
{
    return 0.0;
}

class AttentionDropoutDumpDispatchHandler : public IKernelDispatchHandler<Handle>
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
        throw hipdnn_plugin_sdk::HipdnnPluginException(HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
                                                       std::string(SERVES_NO_GRAPH));
    }

    void launch(const Handle& /*handle*/,
                const PreparedDispatch& /*prepared*/,
                const hipdnnPluginDeviceBuffer_t* /*deviceBuffers*/,
                uint32_t /*numDeviceBuffers*/,
                void* /*workspace*/) const override
    {
        throw hipdnn_plugin_sdk::HipdnnPluginException(HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
                                                       std::string(SERVES_NO_GRAPH));
    }
};

/// Process-lifetime: the registry holds a non-owning pointer to it.
const AttentionDropoutDumpDispatchHandler& attentionDropoutDumpDispatchHandler()
{
    static const AttentionDropoutDumpDispatchHandler s_dispatchHandler;
    return s_dispatchHandler;
}

} // namespace

void resetAttentionDropoutDumpModuleCache()
{
    // Nothing of its own: the dump kernel's modules are loaded, and cached, by the dropping
    // engines' natives, whose own resets drop them.
}

void registerAttentionDropoutDumpSymbols(SymbolScope<Handle>& scope)
{
    scope.add(std::string(GRAPH_MATCHER_SYMBOL), &attentionDropoutDumpGraphMatches);
    scope.add(std::string(KERNEL_MATCHER_SYMBOL), &attentionDropoutDumpKernelMatches);
    scope.add(std::string(SCORE_SYMBOL), &attentionDropoutDumpScore);
    scope.add(std::string(DISPATCH_SYMBOL), &attentionDropoutDumpDispatchHandler());
}

} // namespace hip_kernel_provider::kernel_ingestor_engine

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
