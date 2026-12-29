// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include <optional>

#include <hipdnn_plugin_sdk/ingestor/KernelDefinition.hpp>
#include <hipdnn_plugin_sdk/ingestor/MatchContext.hpp>
#include <hipdnn_plugin_sdk/ingestor/SymbolScope.hpp>

#include "core/Handle.hpp"

/// @file Conv3dDenseNative.hpp
/// The 3-D dense pack of hipkernel:Gfx950ConvFwdAot and hipkernel:Gfx950ConvDgradAot
/// (Conv3dDenseNative.cpp).
namespace hip_kernel_provider::kernel_ingestor_engine::conv3d_dense
{

/// Registers the pack's dispatches in one engine: "hipkernel.gfx950_conv3d_dense_<fwd|dgrad>.
/// {dispatch,fold_dispatch}" and, for dgrad, "stack_dispatch". Its kernels are matched by the
/// engine's shared kernel matcher, through admission(): the engine's trained ranker records
/// the matchers it was trained against, and the loader refuses it when a pack names another.
void registerFwdSymbols(hipdnn_plugin_sdk::ingestor::SymbolScope<Handle>& scope);
void registerDgradSymbols(hipdnn_plugin_sdk::ingestor::SymbolScope<Handle>& scope);

/// Whether @p kernel serves the graph, when either is this pack's: a 3-D kernel serves only
/// the 3-D graphs it plans, and those graphs take no other kernel. nullopt when neither is.
std::optional<bool> admission(const hipdnn_plugin_sdk::ingestor::BoundTokens& bound,
                              const hipdnn_plugin_sdk::ingestor::KernelDefinition& kernel);

/// The deterministic fallback score of @p kernel on a graph the pack serves: in (0, 1), the
/// cheaper plan higher, -1 for a kernel that does not serve it; nullopt for any other graph.
std::optional<double> fallbackScore(const hipdnn_plugin_sdk::ingestor::BoundTokens& bound,
                                    const hipdnn_plugin_sdk::ingestor::KernelDefinition& kernel);

} // namespace hip_kernel_provider::kernel_ingestor_engine::conv3d_dense
