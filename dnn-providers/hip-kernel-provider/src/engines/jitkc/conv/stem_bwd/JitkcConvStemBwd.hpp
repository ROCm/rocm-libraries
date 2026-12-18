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
 * @file JitkcConvStemBwd.hpp
 * @brief The plan arithmetic of jitkc:conv_stem_bwd: the filter transform's runtime values (the main
 *        descriptor's lets kp, kpr, woh, wow, sdh, sdw, mirrored here; the host test checks the mirror).
 */
namespace hip_kernel_provider::kernel_ingestor_engine::jitkc_conv::stem_bwd
{

/// A `geom` knob value: H/W stride, window extent, depth taps (0: 2-D), space-to-depth edge (0: off).
struct Geometry
{
    int64_t stride = 0;
    int64_t window = 0;
    int64_t taps = 0;
    int64_t spaceToDepth = 0;
};

std::optional<Geometry> geometryNamed(std::string_view name);

/// The transform of one UKD on one problem.
struct TransformPlan
{
    int64_t nb = 0, u = 0, kc = 0, ft = 0, sd = 0, sdv = 0, phases = 0;
    int64_t kp = 0, kpr = 0, oh = 0, ow = 0, dh = 0, dw = 0;
    int64_t elementBytes = 0;
    int64_t bytes = 0; ///< the transformed filter: nb u u kp elements
};

std::optional<TransformPlan>
    transformPlanOf(const ConvProblem& problem,
                    const hipdnn_plugin_sdk::ingestor::KernelDefinition& kernel);

} // namespace hip_kernel_provider::kernel_ingestor_engine::jitkc_conv::stem_bwd

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_JITKC
