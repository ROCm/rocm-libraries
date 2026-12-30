// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include <optional>

#include <hipdnn_plugin_sdk/ingestor/KernelDefinition.hpp>
#include <hipdnn_plugin_sdk/ingestor/MatchContext.hpp>
#include <hipdnn_plugin_sdk/ingestor/SymbolScope.hpp>

#include "core/Handle.hpp"
#include "engines/kernel_ingestor_engine/packs/ConvAot3d.hpp"

/// @file ConvIg3d.hpp
/// The native-NCDHW implicit-GEMM 3x1x1, 1x1x1 and 1x3x3 pack of the gfx950 and gfx942 conv AOT engines
/// (ConvIg3dNative.cpp).
namespace hip_kernel_provider::kernel_ingestor_engine::conv_ig3d
{

/// Registers the pack's dispatch handler, one per engine. Its kernels list the engine's own
/// kernel matcher, which asks admission() first: a matcher of the pack's own would be one the
/// engine's trained rankers were not trained with, and the loader then disables them.
void registerFwdSymbols(hipdnn_plugin_sdk::ingestor::SymbolScope<Handle>& scope);
void registerDgradSymbols(hipdnn_plugin_sdk::ingestor::SymbolScope<Handle>& scope);
void registerGfx942FwdSymbols(hipdnn_plugin_sdk::ingestor::SymbolScope<Handle>& scope);
void registerGfx942DgradSymbols(hipdnn_plugin_sdk::ingestor::SymbolScope<Handle>& scope);

/// Whether the pack covers @p match. Such a graph is also the 2-D problem foldTo2d makes of it:
/// the engine's graph matcher binds the 2-D problem as ever and, for this pack, the 3-D one
/// beside it.
bool serves(const conv_aot::Match3d& match);

/// Whether @p kernel is one of the pack's instances. The engine's own decoder skips it.
bool owns(const hipdnn_plugin_sdk::ingestor::KernelDefinition& kernel);

/// Whether one of the pack's kernels serves the graph; nullopt for a kernel of another pack.
std::optional<bool> admission(const hipdnn_plugin_sdk::ingestor::BoundTokens& bound,
                              const hipdnn_plugin_sdk::ingestor::KernelDefinition& kernel);

/// The fallback score of one of the pack's kernels (-1 when it does not serve the graph);
/// nullopt for a kernel of another pack.
std::optional<double> fallbackScore(const hipdnn_plugin_sdk::ingestor::BoundTokens& bound,
                                    const hipdnn_plugin_sdk::ingestor::KernelDefinition& kernel);

} // namespace hip_kernel_provider::kernel_ingestor_engine::conv_ig3d
