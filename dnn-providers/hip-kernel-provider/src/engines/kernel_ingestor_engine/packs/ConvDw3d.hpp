// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include <optional>

#include <hipdnn_plugin_sdk/ingestor/KernelDefinition.hpp>
#include <hipdnn_plugin_sdk/ingestor/MatchContext.hpp>
#include <hipdnn_plugin_sdk/ingestor/SymbolScope.hpp>

#include "core/Handle.hpp"

/// @file ConvDw3d.hpp
/// The native-NCDHW depthwise 3-D pack of the gfx950 conv AOT engines (ConvDw3dNative.cpp).
namespace hip_kernel_provider::kernel_ingestor_engine::conv_dw3d
{

/// Registers the pack's kernel matcher and dispatch handler, one pair per engine.
void registerFwdSymbols(hipdnn_plugin_sdk::ingestor::SymbolScope<Handle>& scope);
void registerDgradSymbols(hipdnn_plugin_sdk::ingestor::SymbolScope<Handle>& scope);
void registerWgradSymbols(hipdnn_plugin_sdk::ingestor::SymbolScope<Handle>& scope);

/// The fallback score of one of the pack's kernels (-1 when it does not serve the graph);
/// nullopt for a kernel of another pack.
std::optional<double> fallbackScore(const hipdnn_plugin_sdk::ingestor::BoundTokens& bound,
                                    const hipdnn_plugin_sdk::ingestor::KernelDefinition& kernel);

} // namespace hip_kernel_provider::kernel_ingestor_engine::conv_dw3d
