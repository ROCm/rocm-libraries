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
 * @file Gfx1151ConvFwdFmaIgemmLaunchValues.hpp
 * @brief The launch state of `hipkernel:Gfx1151ConvFwdFmaIgemm` and its saved form: a versioned
 *        dispatch name and the named values the launch is computed from.
 *
 * Use a new version for a change to the values, to the kernel arguments, or to how the grid
 * is derived; keep the handler of the old version registered while plans saved under it must
 * load.
 */
namespace hip_kernel_provider::kernel_ingestor_engine
{

/// The tensor uids a matched conv graph binds, in kernel argument order.
struct Gfx1151ConvFwdFmaIgemmBinding
{
    int64_t x = 0;
    int64_t w = 0;
    int64_t y = 0;
};

/// Everything a gfx1151_conv_fwd_fma_igemm launch is computed from.
struct Gfx1151ConvFwdFmaIgemmLaunchInputs
{
    Gfx1151ConvFwdFmaIgemmBinding binding;
    gfx1151_conv::ConvProblem problem;
    /// The channel tile of the kernel, which the grid is sized for.
    int64_t tileN = 0;
};

inline constexpr std::string_view GFX1151_CONV_FWD_FMA_IGEMM_DISPATCH_SYMBOL_V1
    = "hipkernel.gfx1151_conv_fwd_fma_igemm.dispatch.v1";

/// The values of the `hipkernel.gfx1151_conv_fwd_fma_igemm.dispatch.v1` contract: `x.uid`, `w.uid`,
/// `y.uid`, `n`, `c`, `k`, `groups`, per spatial axis (`_d`, `_h`, `_w`; a 2-D plan saves
/// depth 1) `in_`, `filter_`, `out_`, `pad_`, `stride_`, `dilation_`, and `tile_n`.
hipdnn_plugin_sdk::ingestor::MetadataValues
    gfx1151ConvFwdFmaIgemmLaunchValues(const Gfx1151ConvFwdFmaIgemmBinding& binding,
                                       const gfx1151_conv::ConvProblem& problem,
                                       int64_t tileN);

/// Reads the values of the `hipkernel.gfx1151_conv_fwd_fma_igemm.dispatch.v1` contract. Every extent,
/// stride and dilation must be in [1, INT_MAX], every padding in [0, INT_MAX], C and K must
/// split into the groups, `tile_n` must be a channel tile the kernel is built with, the grid
/// of that tile must fit the launch limits, and the kernel's tap and K-iteration counts and its
/// filter walk must fit in int. Dtype and layout are not saved: they are compiled into the
/// saved kernel.
///
/// @throws HipdnnPluginException with a load refusal when the dispatch name is not that
///         contract, or when a value is missing, extra, of another type or out of range.
Gfx1151ConvFwdFmaIgemmLaunchInputs readGfx1151ConvFwdFmaIgemmLaunchInputs(
    const hipdnn_plugin_sdk::ingestor::SavedLaunchInputs& inputs);

} // namespace hip_kernel_provider::kernel_ingestor_engine

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
