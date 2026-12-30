// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include <optional>

#include <hipdnn_plugin_sdk/ingestor/KernelDefinition.hpp>
#include <hipdnn_plugin_sdk/ingestor/MatchContext.hpp>
#include <hipdnn_plugin_sdk/ingestor/SymbolScope.hpp>

#include "core/Handle.hpp"

/// @file Conv3dFewChannelsNative.hpp
/// The three-channel NDHWC bf16 3x3x3 pack of the gfx942 convolution engines
/// (Conv3dFewChannelsNative.cpp).
namespace hip_kernel_provider::kernel_ingestor_engine::conv3d_few_channels
{

/// Registers the pack's dispatch on the engine of one direction:
/// "hipkernel.gfx942_conv3d_few_channels_<fwd|dgrad|wgrad>.dispatch". Its kernels are matched
/// by the engine's shared kernel matcher, through admission().
void registerFwdSymbols(hipdnn_plugin_sdk::ingestor::SymbolScope<Handle>& scope);
void registerDgradSymbols(hipdnn_plugin_sdk::ingestor::SymbolScope<Handle>& scope);
void registerWgradSymbols(hipdnn_plugin_sdk::ingestor::SymbolScope<Handle>& scope);

/// Whether @p kernel serves the graph, when it is this pack's; nullopt for any other kernel.
std::optional<bool> admission(const hipdnn_plugin_sdk::ingestor::BoundTokens& bound,
                              const hipdnn_plugin_sdk::ingestor::KernelDefinition& kernel);

/// The deterministic fallback score of the pack's @p kernel: just below 1, the cheaper plan
/// higher, so that it ranks above the general 3-D kernels, which leave most of a tile idle on
/// three channels; -1 on a graph it does not serve; nullopt for any other kernel.
std::optional<double> fallbackScore(const hipdnn_plugin_sdk::ingestor::BoundTokens& bound,
                                    const hipdnn_plugin_sdk::ingestor::KernelDefinition& kernel);

} // namespace hip_kernel_provider::kernel_ingestor_engine::conv3d_few_channels
