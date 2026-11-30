// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <cstdint>
#include <string_view>

#include <hipdnn_plugin_sdk/ingestor/Descriptors.hpp>
#include <hipdnn_plugin_sdk/ingestor/SavedDispatch.hpp>

#include "engines/kernel_ingestor_engine/packs/ConvRdnaCommon.hpp"
#include "engines/kernel_ingestor_engine/packs/ConvRdnaDgradFma1d.hpp"

/**
 * @file HipConvDgradBiasFma1dRdnaLaunchValues.hpp
 * @brief The variant geometry and launch state of `hipkernel:hip_conv_dgrad_bias_fma_1d_rdna` and its saved form: a
 *        versioned dispatch name and the named values the launch is computed from.
 *
 * Use a new version for a change to the values, to the kernel arguments, or to how the grid
 * is derived; keep the handler of the old version registered while plans saved under it must
 * load.
 */
namespace hip_kernel_provider::kernel_ingestor_engine
{

/// The tensor uids a matched conv_dgrad + bias graph binds: dy, the weights, the bias, and the
/// output of the ADD (the conv_dgrad output is virtual and never stored).
struct HipConvDgradBiasFma1dRdnaBinding
{
    int64_t dy = 0;
    int64_t w = 0;
    int64_t b = 0;
    int64_t dx = 0;
};

/// Everything a hip_conv_dgrad_bias_fma_1d_rdna launch is computed from. The problem is in the
/// forward view: `in` is the ADD output (dx with the bias), `out` is dy; only the width axis
/// (slot 2) is used.
struct HipConvDgradBiasFma1dRdnaLaunchInputs
{
    HipConvDgradBiasFma1dRdnaBinding binding;
    conv_rdna::ConvProblem problem;
    conv_rdna::dgrad_fma_1d::Geometry geometry;
};

inline constexpr std::string_view HIP_CONV_DGRAD_BIAS_FMA_1D_RDNA_DISPATCH_SYMBOL_V1
    = "hipkernel.hip_conv_dgrad_bias_fma_1d_rdna.dispatch.v1";

/// The values of the `hipkernel.hip_conv_dgrad_bias_fma_1d_rdna.dispatch.v1` contract:
/// `dy.uid`, `w.uid`, `b.uid`, `dx.uid`, then the problem and geometry values of
/// conv_rdna::dgrad_fma_1d::addProblemLaunchValues.
hipdnn_plugin_sdk::ingestor::MetadataValues
    hipConvDgradBiasFma1dRdnaLaunchValues(const HipConvDgradBiasFma1dRdnaBinding& binding,
                                          const conv_rdna::ConvProblem& problem,
                                          const conv_rdna::dgrad_fma_1d::Geometry& geometry);

/// Reads the values of the `hipkernel.hip_conv_dgrad_bias_fma_1d_rdna.dispatch.v1` contract,
/// with the checks of conv_rdna::dgrad_fma_1d::readProblemLaunchValues.
///
/// @throws HipdnnPluginException with a load refusal when the dispatch name is not that
///         contract, when a value is missing, extra, of another type or out of range, or when
///         the values do not form a launchable problem.
HipConvDgradBiasFma1dRdnaLaunchInputs readHipConvDgradBiasFma1dRdnaLaunchInputs(
    const hipdnn_plugin_sdk::ingestor::SavedLaunchInputs& inputs);

} // namespace hip_kernel_provider::kernel_ingestor_engine

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
