// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <cstdint>
#include <string_view>

#include <hipdnn_plugin_sdk/ingestor/Descriptors.hpp>
#include <hipdnn_plugin_sdk/ingestor/SavedDispatch.hpp>

#include "engines/kernel_ingestor_engine/packs/ConvRdnaCommon.hpp"

/**
 * @file HipConvFwdGroupedRdnaLaunchValues.hpp
 * @brief The launch state of `hipkernel:hip_conv_fwd_grouped_rdna` and its saved form: a
 *        versioned dispatch name and the named values the launch is computed from.
 *
 * Use a new version for a change to the values, to the kernel arguments, or to how the grid
 * is derived; keep the handler of the old version registered while plans saved under it must
 * load.
 */
namespace hip_kernel_provider::kernel_ingestor_engine
{

/// The tensor uids a matched conv-forward graph binds, in kernel argument order.
struct HipConvFwdGroupedRdnaBinding
{
    int64_t x = 0;
    int64_t w = 0;
    int64_t y = 0;
};

/// Everything a hip_conv_fwd_grouped_rdna launch is computed from: the problem and the groups
/// each workgroup covers (`gt`, the kernel's last argument).
struct HipConvFwdGroupedRdnaLaunchInputs
{
    HipConvFwdGroupedRdnaBinding binding;
    conv_rdna::ConvProblem problem;
    int groupsPerBlock = 1;
};

inline constexpr std::string_view HIP_CONV_FWD_GROUPED_RDNA_DISPATCH_SYMBOL_V1
    = "hipkernel.hip_conv_fwd_grouped_rdna.dispatch.v1";

/// The groups (group x output chunk pairs) one workgroup covers for @p problem: 32 / (C /
/// groups) for channels-last, 1 for channels-first (the count the variant's fast paths are built
/// for), lowered until their weights fit in LDS.
int hipConvFwdGroupedRdnaGroupsPerBlock(const conv_rdna::ConvProblem& problem);

/// The values of the `hipkernel.hip_conv_fwd_grouped_rdna.dispatch.v1` contract: `x.uid`,
/// `w.uid`, `y.uid`, `n`, `c`, `k`, `groups`, per spatial axis (`_d`, `_h`, `_w`) `in_`,
/// `filter_`, `out_`, `pad_`, `stride_`, `dilation_`, and `groups_per_block`.
hipdnn_plugin_sdk::ingestor::MetadataValues
    hipConvFwdGroupedRdnaLaunchValues(const HipConvFwdGroupedRdnaBinding& binding,
                                      const conv_rdna::ConvProblem& problem,
                                      int groupsPerBlock);

/// Reads the values of the `hipkernel.hip_conv_fwd_grouped_rdna.dispatch.v1` contract. Every
/// extent, stride, dilation and the group count must be in [1, INT_MAX], every padding in
/// [0, INT_MAX]; the problem must be one the engine serves and `groups_per_block` one whose
/// weights fit in LDS.
///
/// @throws HipdnnPluginException with a load refusal when the dispatch name is not that
///         contract, when a value is missing, extra, of another type or out of range, or when
///         the values do not form a problem the engine serves.
HipConvFwdGroupedRdnaLaunchInputs readHipConvFwdGroupedRdnaLaunchInputs(
    const hipdnn_plugin_sdk::ingestor::SavedLaunchInputs& inputs);

} // namespace hip_kernel_provider::kernel_ingestor_engine

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
