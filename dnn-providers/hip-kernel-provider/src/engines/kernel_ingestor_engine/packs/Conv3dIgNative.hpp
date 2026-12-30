// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include <optional>

#include <hipdnn_plugin_sdk/ingestor/KernelDefinition.hpp>
#include <hipdnn_plugin_sdk/ingestor/MatchContext.hpp>
#include <hipdnn_plugin_sdk/ingestor/SymbolScope.hpp>

#include "core/Handle.hpp"

/// @file Conv3dIgNative.hpp
/// The 3-D implicit-GEMM pack of hipkernel:Gfx950ConvFwdAot (Conv3dIgNative.cpp).
namespace hip_kernel_provider::kernel_ingestor_engine::conv3d_ig
{

/// Registers the pack's dispatch ("hipkernel.gfx950_conv3d_ig_fwd.dispatch"). Its kernels are
/// matched by the engine's shared kernel matcher, through admission() (see
/// conv3d_wgrad::registerSymbols for why the pack has no matcher of its own).
void registerFwdSymbols(hipdnn_plugin_sdk::ingestor::SymbolScope<Handle>& scope);

/// Whether @p kernel serves the graph, when it is this pack's; nullopt for any other kernel.
std::optional<bool> admission(const hipdnn_plugin_sdk::ingestor::BoundTokens& bound,
                              const hipdnn_plugin_sdk::ingestor::KernelDefinition& kernel);

/// The deterministic fallback score of the pack's @p kernel: in (0, 1), the cheaper plan
/// higher, -1 on a graph it does not serve; nullopt for any other kernel.
std::optional<double> fallbackScore(const hipdnn_plugin_sdk::ingestor::BoundTokens& bound,
                                    const hipdnn_plugin_sdk::ingestor::KernelDefinition& kernel);

} // namespace hip_kernel_provider::kernel_ingestor_engine::conv3d_ig
