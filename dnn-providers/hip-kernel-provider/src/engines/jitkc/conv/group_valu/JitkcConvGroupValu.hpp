// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_JITKC)

#include <cstdint>
#include <optional>
#include <string>

#include <hipdnn_plugin_sdk/ingestor/Descriptors.hpp>
#include <hipdnn_plugin_sdk/ingestor/KernelDefinition.hpp>
#include <hipdnn_plugin_sdk/ingestor/MatchContext.hpp>

#include "engines/jitkc/conv/common/JitkcConvProblem.hpp"

/**
 * @file JitkcConvGroupValu.hpp
 * @brief The planner of jitkc:conv_group_valu_{fwd,bwd} (JitkcConvGroupValu.cpp), declared for
 *        its host test.
 */
namespace hip_kernel_provider::kernel_ingestor_engine::jitkc_conv
{

/// How one UKD runs one problem: the knob vectors of the main and prepare launches (the main one
/// is the UKD's metadata plus the planner-derived vbx, vby, ragged and colmask), rows a workgroup
/// walks and the prepared filter's bytes.
struct GroupValuPlan
{
    hipdnn_plugin_sdk::ingestor::MetadataValues mainKnobs;
    hipdnn_plugin_sdk::ingestor::MetadataValues prepareKnobs;
    int64_t rowsPerBlock = 0;
    int64_t preparedBytes = 0;
};

/// The plan of the UKD @p kernel for @p problem on @p context's device, or nullopt with the
/// reason in @p why: the shipped arch split (valu tiles on gfx906 / gfx908, mma tiles elsewhere),
/// i32 runtime values, the filter class, the packed lane axis, tile divisibility, a row within a
/// wave, a pass within 2^31 bytes, element-aligned pointers and the grid limits. Mirrors the hip
/// kernel provider's ConvGroupValuProblem.cpp planFor.
std::optional<GroupValuPlan>
    planGroupValu(const ConvProblem& problem,
                  const hipdnn_plugin_sdk::ingestor::MatchContext& context,
                  const hipdnn_plugin_sdk::ingestor::KernelDefinition& kernel,
                  std::string& why);

} // namespace hip_kernel_provider::kernel_ingestor_engine::jitkc_conv

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_JITKC
