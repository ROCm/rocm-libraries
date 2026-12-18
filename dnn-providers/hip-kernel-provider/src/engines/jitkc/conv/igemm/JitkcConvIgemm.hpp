// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_JITKC)

#include <array>
#include <cstdint>
#include <string>

#include <hipdnn_plugin_sdk/ingestor/KernelDefinition.hpp>

#include "engines/jitkc/conv/common/JitkcConvProblem.hpp"

/**
 * @file JitkcConvIgemm.hpp
 * @brief The jitkc implicit-GEMM convolution engines (jitkc:conv_igemm_{fwd,bwd}): what they add
 *        to the shared jitkc convolution engine. The kernel's own limits (vectors, tiles, 32-bit
 *        buffer spans, the halo and tap-packing fits) are its descriptor's applicability; these
 *        are the graph facts a descriptor cannot see.
 */
namespace hip_kernel_provider::kernel_ingestor_engine::jitkc_conv
{

/// True when a tensor of @p dims (n, c, d, h, w order) is packed channels-last under @p strides;
/// an axis of extent 1 may have any stride.
bool packedChannelsLast(const Strides& strides, const std::array<int64_t, TENSOR_DIMS>& dims);

/// Empty when the implicit-GEMM engines serve @p problem, else why not: every size within 32
/// bits (any layout and convolution mode: the plan stages the rest).
std::string igemmAdmits(const ConvProblem& problem);

/// The out-of-the-box rank of a UKD: matrix-core tiles before FMA, larger tiles first.
double igemmScore(const hipdnn_plugin_sdk::ingestor::KernelDefinition& kernel);

} // namespace hip_kernel_provider::kernel_ingestor_engine::jitkc_conv

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_JITKC
