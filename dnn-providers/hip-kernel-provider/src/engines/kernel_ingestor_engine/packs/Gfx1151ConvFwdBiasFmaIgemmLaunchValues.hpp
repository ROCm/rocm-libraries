// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <cstdint>
#include <string_view>

#include <hipdnn_plugin_sdk/ingestor/Descriptors.hpp>
#include <hipdnn_plugin_sdk/ingestor/SavedDispatch.hpp>

#include "engines/kernel_ingestor_engine/packs/Gfx1151ConvCommon.hpp"

/**
 * @file Gfx1151ConvFwdBiasFmaIgemmLaunchValues.hpp
 * @brief The launch state of `hipkernel:Gfx1151ConvFwdBiasFmaIgemm` and its saved form:
 *        a versioned dispatch name and the named values the launch is computed from.
 *
 * Use a new version for a change to the values, to the kernel arguments, or to how the grid
 * is derived; keep the handler of the old version registered while plans saved under it must
 * load.
 */
namespace hip_kernel_provider::kernel_ingestor_engine
{

/// The tensor uids a matched conv + bias graph binds: the convolution input and weights, the
/// bias, and the output of the ADD (the convolution output is virtual and never stored).
struct Gfx1151ConvFwdBiasFmaIgemmBinding
{
    int64_t x = 0;
    int64_t w = 0;
    int64_t b = 0;
    int64_t y = 0;
};

/// Everything a gfx1151_conv_fwd_bias_fma_igemm launch is computed from.
struct Gfx1151ConvFwdBiasFmaIgemmLaunchInputs
{
    Gfx1151ConvFwdBiasFmaIgemmBinding binding;
    gfx1151_conv::ConvProblem problem;
    /// The channel tile of the kernel, which the grid is sized for.
    int64_t tileN = 0;
};

inline constexpr std::string_view GFX1151_CONV_FWD_BIAS_FMA_IGEMM_DISPATCH_SYMBOL_V1
    = "hipkernel.gfx1151_conv_fwd_bias_fma_igemm.dispatch.v1";

/// The values of the `hipkernel.gfx1151_conv_fwd_bias_fma_igemm.dispatch.v1` contract:
/// `x.uid`, `w.uid`, `b.uid`, `y.uid`, then the problem values of
/// gfx1151_conv::fma_igemm::addProblemLaunchValues.
hipdnn_plugin_sdk::ingestor::MetadataValues
    gfx1151ConvFwdBiasFmaIgemmLaunchValues(const Gfx1151ConvFwdBiasFmaIgemmBinding& binding,
                                           const gfx1151_conv::ConvProblem& problem,
                                           int64_t tileN);

/// Reads the values of the `hipkernel.gfx1151_conv_fwd_bias_fma_igemm.dispatch.v1` contract,
/// with the checks of gfx1151_conv::fma_igemm::readProblemLaunchValues.
///
/// @throws HipdnnPluginException with a load refusal when the dispatch name is not that
///         contract, or when a value is missing, extra, of another type or out of range.
Gfx1151ConvFwdBiasFmaIgemmLaunchInputs readGfx1151ConvFwdBiasFmaIgemmLaunchInputs(
    const hipdnn_plugin_sdk::ingestor::SavedLaunchInputs& inputs);

} // namespace hip_kernel_provider::kernel_ingestor_engine

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
