// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include <optional>

#include <hipdnn_plugin_sdk/ingestor/KernelDefinition.hpp>
#include <hipdnn_plugin_sdk/ingestor/MatchContext.hpp>
#include <hipdnn_plugin_sdk/ingestor/SymbolScope.hpp>

#include "core/Handle.hpp"
#include "engines/kernel_ingestor_engine/packs/ConvAot3d.hpp"

/// @file Conv3dGroupedNative.hpp
/// The 3-D grouped packs of hipkernel:Gfx950Conv{Fwd,Dgrad,Wgrad}Aot and, their NCDHW
/// instances alone, of the Gfx942 engines (Conv3dGroupedNative.cpp).
namespace hip_kernel_provider::kernel_ingestor_engine::conv3d_grouped
{

/// Registers the dispatch of @p direction's pack
/// ("hipkernel.gfx950_conv3d_grouped_{fwd,dgrad,wgrad}.dispatch").
void registerSymbols(hipdnn_plugin_sdk::ingestor::SymbolScope<Handle>& scope,
                     conv_aot::Direction direction);

/// The same for the gfx942 engine of @p direction
/// ("hipkernel.gfx942_conv3d_grouped_{fwd,dgrad,wgrad}.dispatch").
void registerGfx942Symbols(hipdnn_plugin_sdk::ingestor::SymbolScope<Handle>& scope,
                           conv_aot::Direction direction);

/// Whether @p kernel, one of these packs', serves the graph @p bound holds; nullopt for any
/// other kernel. The packs' descriptors name their engine's own kernel matcher, which asks
/// here first: a matcher descriptor of their own would be missing from the provenance of the
/// engine's trained rankers, and the loader would drop those for every graph.
std::optional<bool> kernelMatches(const hipdnn_plugin_sdk::ingestor::BoundTokens& bound,
                                  const hipdnn_plugin_sdk::ingestor::KernelDefinition& kernel);

/// The deterministic fallback score of @p kernel on a graph the packs serve: in (0, 3), -1
/// for a kernel that does not serve it; nullopt for any other graph.
std::optional<double> fallbackScore(const hipdnn_plugin_sdk::ingestor::BoundTokens& bound,
                                    const hipdnn_plugin_sdk::ingestor::KernelDefinition& kernel);

} // namespace hip_kernel_provider::kernel_ingestor_engine::conv3d_grouped
