// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_JITKC)

#include <cstdint>

#include <hipdnn_plugin_sdk/ingestor/DeviceProperties.hpp>

#include "engines/jitkc/conv/common/JitkcConvProblem.hpp"

/**
 * @file JitkcConvNaive.hpp
 * @brief The jitkc naive convolution engines (jitkc:conv_naive_{fwd,bwd,wrw}): what they add to the shared
 *        jitkc convolution engine, the workload budget.
 *
 * The kernels (src/engines/jitkc/conv/conv_naive_*) are the coverage floor: one thread per output
 * element, every shape, layout, group count, padding, stride, dilation and conv mode a runtime
 * value, f32 accumulation. Every well-formed graph is served as long as the naive kernel finishes
 * it within the budget below, the same gate as the HIP naive engines it ports.
 */
namespace hip_kernel_provider::kernel_ingestor_engine::jitkc_conv
{

/// Multiply-accumulates one SIMD lane may spend on a launch: about 1 ms at a conservative 1 GHz
/// and 0.005 multiply-accumulates per lane-cycle. A starting value, to be calibrated per arch.
inline constexpr int64_t NAIVE_MACS_PER_LANE_BUDGET = 5000;

/// SIMD lanes per compute unit, CDNA (4 x SIMD16) and RDNA (2 x SIMD32) alike.
inline constexpr int64_t LANES_PER_COMPUTE_UNIT = 64;

/// Compute units assumed when the device reports none: guessed low, not declined, since the naive
/// engine is the floor every graph keeps.
inline constexpr int64_t FALLBACK_COMPUTE_UNITS = 16;

/// Lanes that share one dw element's reduction in the backward-weights kernel.
inline constexpr int64_t NAIVE_WRW_LANES_PER_ELEMENT = 256;

/// True when the naive kernel finishes @p problem within budget on @p device: the
/// multiply-accumulates over the lanes the problem can occupy (the smaller of the device's lanes
/// and the written elements' lanes, 256 per dw element for backward weights), rounded up.
bool withinNaiveWorkloadBudget(const ConvProblem& problem,
                               const hipdnn_plugin_sdk::ingestor::DeviceProperties& device);

} // namespace hip_kernel_provider::kernel_ingestor_engine::jitkc_conv

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_JITKC
