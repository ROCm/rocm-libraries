// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include <optional>

#include <hipdnn_plugin_sdk/ingestor/KernelDefinition.hpp>
#include <hipdnn_plugin_sdk/ingestor/MatchContext.hpp>
#include <hipdnn_plugin_sdk/ingestor/SymbolScope.hpp>

#include "core/Handle.hpp"
#include "engines/kernel_ingestor_engine/packs/ConvAot3d.hpp"

/// @file ConvIgw3d.hpp
/// The native-NCDHW implicit-GEMM pack of hipkernel:Gfx950ConvWgradAot and
/// hipkernel:Gfx942ConvWgradAot (ConvIgw3dNative.cpp).
namespace hip_kernel_provider::kernel_ingestor_engine::conv_igw3d
{

/// Registers the dispatch handlers of the gfx950 engine's two KDPs. Their kernels list the
/// engine's own kernel matcher, which asks admission() first: a matcher of the pack's own would
/// be one the engine's trained ranker was not trained with, and the loader then disables it.
void registerSymbols(hipdnn_plugin_sdk::ingestor::SymbolScope<Handle>& scope);

/// The gfx942 engine's two, on the same terms.
void registerGfx942Symbols(hipdnn_plugin_sdk::ingestor::SymbolScope<Handle>& scope);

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

} // namespace hip_kernel_provider::kernel_ingestor_engine::conv_igw3d
