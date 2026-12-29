// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include <optional>

#include <hipdnn_plugin_sdk/ingestor/KernelDefinition.hpp>
#include <hipdnn_plugin_sdk/ingestor/MatchContext.hpp>
#include <hipdnn_plugin_sdk/ingestor/SymbolScope.hpp>

#include "core/Handle.hpp"

/// @file Conv3dWgradNative.hpp
/// The 3-D dense wgrad pack of hipkernel:Gfx950ConvWgradAot (Conv3dWgradNative.cpp).
namespace hip_kernel_provider::kernel_ingestor_engine::conv3d_wgrad
{

/// Registers the pack's two dispatches ("hipkernel.gfx950_conv3d_wgrad.{single_dispatch,
/// fold_dispatch}"). Its kernels are matched by the engine's shared kernel matcher, through
/// admission(): the engine's trained ranker records the matchers it was trained against, and
/// the loader refuses it when a pack names another one.
void registerSymbols(hipdnn_plugin_sdk::ingestor::SymbolScope<Handle>& scope);

/// Whether @p kernel serves the graph, when either is this pack's: a 3-D kernel serves only
/// the 3-D graphs it plans, and those graphs take no other kernel. nullopt when neither is.
std::optional<bool> admission(const hipdnn_plugin_sdk::ingestor::BoundTokens& bound,
                              const hipdnn_plugin_sdk::ingestor::KernelDefinition& kernel);

/// The deterministic fallback score of @p kernel on a graph the pack serves: in (0, 1), the
/// cheaper plan higher, -1 for a kernel that does not serve it; nullopt for any other graph.
std::optional<double> fallbackScore(const hipdnn_plugin_sdk::ingestor::BoundTokens& bound,
                                    const hipdnn_plugin_sdk::ingestor::KernelDefinition& kernel);

} // namespace hip_kernel_provider::kernel_ingestor_engine::conv3d_wgrad
