// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <cstdint>
#include <optional>
#include <string_view>

#include <hipdnn_plugin_sdk/ingestor/Descriptors.hpp>
#include <hipdnn_plugin_sdk/ingestor/SavedDispatch.hpp>

#include "engines/kernel_ingestor_engine/packs/Gfx1151ConvCommon.hpp"
#include "engines/kernel_ingestor_engine/packs/Gfx1151ConvFusedEpilogue.hpp"

/**
 * @file Gfx1151ConvFwdBiasActFmaIgemmLaunchValues.hpp
 * @brief The launch state of `hipkernel:Gfx1151ConvFwdBiasActFmaIgemm` and its saved
 *        form: a versioned dispatch name and the named values the launch is computed from.
 *
 * Use a new version for a change to the values, to the kernel arguments, or to how the grid
 * is derived; keep the handler of the old version registered while plans saved under it must
 * load.
 */
namespace hip_kernel_provider::kernel_ingestor_engine
{

/// The tensor uids a matched conv + (bias +) activation graph binds: the convolution input and
/// weights, the bias when the graph has one, and the output of the activation (the convolution
/// and ADD outputs are virtual and never stored).
struct Gfx1151ConvFwdBiasActFmaIgemmBinding
{
    int64_t x = 0;
    int64_t w = 0;
    std::optional<int64_t> b;
    int64_t y = 0;
};

/// Everything a gfx1151_conv_fwd_bias_act_fma_igemm launch is computed from.
struct Gfx1151ConvFwdBiasActFmaIgemmLaunchInputs
{
    Gfx1151ConvFwdBiasActFmaIgemmBinding binding;
    gfx1151_conv::ConvProblem problem;
    /// The channel tile of the kernel, which the grid is sized for.
    int64_t tileN = 0;
    gfx1151_conv::Activation activation;
};

inline constexpr std::string_view GFX1151_CONV_FWD_BIAS_ACT_FMA_IGEMM_DISPATCH_SYMBOL_V1
    = "hipkernel.gfx1151_conv_fwd_bias_act_fma_igemm.dispatch.v1";

/// The values of the `hipkernel.gfx1151_conv_fwd_bias_act_fma_igemm.dispatch.v1` contract:
/// `x.uid`, `w.uid`, `b.uid` (only when the graph has a bias), `y.uid`, the problem values of
/// gfx1151_conv::fma_igemm::addProblemLaunchValues, `activation` (the hipDNN pointwise mode name,
/// e.g. `RELU_FWD`) and `activation.p0` to `activation.p2` (gfx1151_conv::Activation).
hipdnn_plugin_sdk::ingestor::MetadataValues
    gfx1151ConvFwdBiasActFmaIgemmLaunchValues(const Gfx1151ConvFwdBiasActFmaIgemmBinding& binding,
                                              const gfx1151_conv::ConvProblem& problem,
                                              int64_t tileN,
                                              const gfx1151_conv::Activation& activation);

/// Reads the values of the `hipkernel.gfx1151_conv_fwd_bias_act_fma_igemm.dispatch.v1`
/// contract, with the checks of gfx1151_conv::fma_igemm::readProblemLaunchValues.
///
/// @throws HipdnnPluginException with a load refusal when the dispatch name is not that
///         contract, or when a value is missing, extra, of another type or out of range,
///         including an activation the engine does not serve and a parameter that is not a
///         finite float.
Gfx1151ConvFwdBiasActFmaIgemmLaunchInputs readGfx1151ConvFwdBiasActFmaIgemmLaunchInputs(
    const hipdnn_plugin_sdk::ingestor::SavedLaunchInputs& inputs);

} // namespace hip_kernel_provider::kernel_ingestor_engine

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
