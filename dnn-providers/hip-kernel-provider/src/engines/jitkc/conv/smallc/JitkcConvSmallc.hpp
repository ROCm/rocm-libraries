// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_JITKC)

#include <cstdint>
#include <optional>
#include <string_view>

#include <hipdnn_plugin_sdk/ingestor/KernelDefinition.hpp>

#include "engines/jitkc/conv/common/JitkcConvProblem.hpp"

/**
 * @file JitkcConvSmallc.hpp
 * @brief The plan arithmetic of jitkc:conv_smallc_{fwd,bwd}: the formatted weight rows a UKD reads
 *        (the descriptor's lets kp and bn, mirrored here; the host test checks the mirror).
 */
namespace hip_kernel_provider::kernel_ingestor_engine::jitkc_conv::smallc
{

/// The smallest power of two >= @p value.
int64_t pow2Ceil(int64_t value);

/// The reduction step (k per MMA) of @p atom on @p dtype on @p arch (gcnArchName, features
/// allowed); 1 for the FMA kernel.
int64_t reductionStep(std::string_view atom, std::string_view dtype, std::string_view arch);

/// The formatted weights of one UKD on one problem.
struct FormatPlan
{
    int64_t sp = 0; ///< taps per filter row in the layout
    int64_t kpl = 0; ///< row length: cmax kd r sp rounded up to whole steps (the descriptor's kp)
    int64_t blockColumns = 0; ///< output channels per block (the descriptor's bn)
    int64_t kpad = 0; ///< rows: output channels rounded up to blockColumns
    int64_t elementBytes = 0;
    bool fma = false;
};

/// The plan of @p kernel's knob vector (its metadata) on @p problem; nullopt for malformed metadata.
std::optional<FormatPlan> formatPlanOf(const ConvProblem& problem,
                                       const hipdnn_plugin_sdk::ingestor::KernelDefinition& kernel,
                                       std::string_view arch);

} // namespace hip_kernel_provider::kernel_ingestor_engine::jitkc_conv::smallc

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_JITKC
