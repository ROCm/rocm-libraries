// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_JITKC)

#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <hipdnn_plugin_sdk/ingestor/Descriptors.hpp>
#include <hipdnn_plugin_sdk/ingestor/KernelDefinition.hpp>
#include <hipdnn_plugin_sdk/ingestor/MatchContext.hpp>

#include "engines/jitkc/conv/common/JitkcConvProblem.hpp"

/**
 * @file JitkcConvGroupValuWrw.hpp
 * @brief The planner of jitkc:conv_group_valu_wrw (JitkcConvGroupValuWrw.cpp), declared for its
 *        host test.
 */
namespace hip_kernel_provider::kernel_ingestor_engine::jitkc_conv
{

/// How one UKD runs one problem: the knobs overlaid on the UKD's vector (vbx, vby, ragged,
/// colmask, d3, split), the main kernel's integer params (rows a split, the ring walk), the
/// splits and dw's element count.
struct WrwPlan
{
    hipdnn_plugin_sdk::ingestor::MetadataValues knobs;
    std::vector<std::pair<std::string, int64_t>> ints;
    int64_t splits = 1;
    int64_t elements = 0; ///< dw's elements: K x C/G x T x R x S
};

/// The plan of the UKD @p kernel for @p problem on @p context's device, or nullopt with the
/// reason in @p why. Mirrors the hip kernel provider's ConvGroupValuWrwProblem.cpp planFor, plus
/// the arch split and the ring pass's reach counted in items.
std::optional<WrwPlan> planWrw(const ConvProblem& problem,
                               const hipdnn_plugin_sdk::ingestor::MatchContext& context,
                               const hipdnn_plugin_sdk::ingestor::KernelDefinition& kernel,
                               std::string& why);

} // namespace hip_kernel_provider::kernel_ingestor_engine::jitkc_conv

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_JITKC
