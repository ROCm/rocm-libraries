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

/// Registers the pack's kernel matcher and its two dispatches ("hipkernel.
/// gfx950_conv3d_wgrad.{kernel_match,single_dispatch,fold_dispatch}").
void registerSymbols(hipdnn_plugin_sdk::ingestor::SymbolScope<Handle>& scope);

/// The deterministic fallback score of @p kernel on a graph the pack serves: in (0, 1), the
/// cheaper plan higher, -1 for a kernel that does not serve it; nullopt for any other graph.
std::optional<double> fallbackScore(const hipdnn_plugin_sdk::ingestor::BoundTokens& bound,
                                    const hipdnn_plugin_sdk::ingestor::KernelDefinition& kernel);

} // namespace hip_kernel_provider::kernel_ingestor_engine::conv3d_wgrad
