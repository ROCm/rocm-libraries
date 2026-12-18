// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_JITKC)

#include <cstdint>
#include <string>
#include <string_view>

#include <hipdnn_plugin_sdk/ingestor/KernelDefinition.hpp>

#include "engines/jitkc/conv/common/JitkcConvPlan.hpp"
#include "engines/jitkc/conv/common/JitkcConvProblem.hpp"

/**
 * @file JitkcConvIgemmNchw.hpp
 * @brief jitkc:conv_igemm_nchw_bwd: channels-first backward data as an implicit GEMM along the
 *        width with the col2im fused by stride phase (src/engines/jitkc/conv/igemm_nchw/kernels/conv_igemm_nchw_bwd),
 *        the port of the hip kernel provider's CONV_IGEMM_NCHW_BWD; and its three-bf16 TF32 sibling
 *        jitkc:conv_igemm_nchw_bwd_tf32 (CONV_IGEMM_NCHW_BWD_TF32), which reports the tensor_core
 *        numerical note.
 *
 * The kernel reads dy, the K C T R S filter and writes dx in place, so the engine serves
 * backward data whose three operands are packed channels-first, with one group, cross-correlation
 * and a dilation only along unit-stride axes. Everything a config decides (the width stride and
 * the taps per phase, flat problems, the window's reach, the vector, the tile) is the jitkc
 * descriptor's applicability, evaluated per UKD.
 */
namespace hip_kernel_provider::kernel_ingestor_engine::jitkc_conv
{

/// Grid y and z limit of a launch.
inline constexpr int64_t IGEMM_NCHW_MAX_GRID_YZ = 65535;

/// Empty when the engine serves @p problem (a parsed backward-data problem), else why not: one
/// group; cross-correlation; dx, dy and the filter packed channels-first (extent-1 axes may carry
/// any stride); a dilation only where that axis's stride is 1; every extent, padding, stride and
/// dilation within 32 bits; one dy image and the whole filter within 2^31 bytes; images times dx
/// rows within the grid's third axis.
std::string igemmNchwAdmits(const ConvProblem& problem);

/// The tile a UKD's `tile` knob encodes: `bmq * 10^7 + bn * 10^4 + a * 1000 + b * 100 + c * 10
/// + d` (the descriptor's knob doc).
struct IgemmNchwTile
{
    int64_t bmq = 0;
    int64_t bn = 0;
};

/// The tile of @p code.
IgemmNchwTile igemmNchwTileOf(int64_t code);

/// The candidate order before autotune and UHD: matrix-core configs, then flat ones, then the tile
/// that wastes least of the channels and of the dx row (or flat plane); higher first.
/// @throws std::out_of_range / std::invalid_argument when the UKD lacks a knob field.
double igemmNchwScore(const ConvProblem& problem,
                      const hipdnn_plugin_sdk::ingestor::KernelDefinition& kernel);

/// Empty when the three-bf16 (TF32) sibling serves @p problem on the device @p gcnArchName, else
/// why not: an fp32 graph that igemmNchwAdmits accepts, where the original measured three-bf16
/// paying (its threeBf16Pays): a target with wave32 bf16 WMMA (gfx11, gfx12, gfx1250) and a 3-D
/// problem strided by at least 2 along every axis with at least 27 filter taps. On the MFMA
/// targets the original measured it slower than the exact engine everywhere, so it declines there.
std::string igemmNchwTf32Admits(const ConvProblem& problem, std::string_view gcnArchName);

/**
 * @brief The three-bf16 plan of @p problem (igemmNchwTf32Admits accepted it): conv_tf32_split
 *        writes dy as N x 3K x (Z P Q) bf16, k blocks [hi | hi' | lo], and the filter as
 *        3K x (C T R S), k blocks [hi | lo | hi'], into the workspace ("ysplit", "wsplit"); then the
 *        UKD's kernel runs the bf16 problem with 3K reduction channels on them and writes dx in
 *        f32, in place. The k loop thus sums hi x hi, hi' x lo and lo x hi' (the original's order).
 *        Empty (no launch) when a workspace size does not fit 64 bits.
 */
ConvPlan igemmNchwTf32Plan(const ConvProblem& problem);

} // namespace hip_kernel_provider::kernel_ingestor_engine::jitkc_conv

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_JITKC
