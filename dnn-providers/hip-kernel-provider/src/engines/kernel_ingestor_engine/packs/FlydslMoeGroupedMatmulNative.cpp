// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <string>
#include <string_view>

#include <hipdnn_plugin_sdk/ingestor/SymbolScope.hpp>

#include "core/Handle.hpp"
#include "engines/kernel_ingestor_engine/IngestorPacks.hpp"

/**
 * @file FlydslMoeGroupedMatmulNative.cpp
 * @brief The flyDSL MoE grouped-matmul pack's native half: matching, scoring, dispatch.
 *
 * Work in progress: the graph matcher accepts one MoeGroupedMatmul node (mode NONE); the
 * kernel tuning and the dispatch argument layout are still being finalized against the
 * flyDSL generator (flydsl/generators/gen_moe_grouped_matmul.py, to follow).
 */
namespace hip_kernel_provider::kernel_ingestor_engine
{

using namespace hipdnn_plugin_sdk::ingestor;

namespace
{

constexpr std::string_view GRAPH_MATCHER_SYMBOL = "hipkernel.flydsl_moe_grouped_matmul.graph_match";
constexpr std::string_view KERNEL_MATCHER_SYMBOL = "hipkernel.flydsl_moe_grouped_matmul.kernel_match";
constexpr std::string_view SCORE_SYMBOL = "hipkernel.flydsl_moe_grouped_matmul.score";
constexpr std::string_view DISPATCH_SYMBOL = "hipkernel.flydsl_moe_grouped_matmul.dispatch";

bool flydslMoeGroupedMatmulGraphMatches(const MatchContext& context)
{
    // One node, a MoeGroupedMatmul with mode NONE (no gating epilogue yet).
    return context.nodeCount() == 1
           && context.node(0).attributes_type()
                  == hipdnn_flatbuffers_sdk::data_objects::NodeAttributes::MoeGroupedMatmulAttributes;
}

bool flydslMoeGroupedMatmulKernelMatches(const MatchContext& /*context*/,
                                         const BoundTokens& /*bound*/,
                                         const KernelDefinition& /*kernel*/)
{
    return true;
}

double flydslMoeGroupedMatmulScore(const MatchContext& /*context*/,
                                   const BoundTokens& /*bound*/,
                                   const KernelDefinition& kernel)
{
    return static_cast<double>(kernel.priority);
}

} // namespace

void registerFlydslMoeGroupedMatmulSymbols(SymbolScope<Handle>& scope)
{
    scope.add(std::string(GRAPH_MATCHER_SYMBOL), &flydslMoeGroupedMatmulGraphMatches);
    scope.add(std::string(KERNEL_MATCHER_SYMBOL), &flydslMoeGroupedMatmulKernelMatches);
    scope.add(std::string(SCORE_SYMBOL), &flydslMoeGroupedMatmulScore);
    scope.add(std::string(DISPATCH_SYMBOL), &flydslDefaultDispatchHandler());
}

} // namespace hip_kernel_provider::kernel_ingestor_engine
