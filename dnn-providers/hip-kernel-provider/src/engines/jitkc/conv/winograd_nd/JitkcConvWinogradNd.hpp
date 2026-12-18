// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_JITKC)

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

#include <hipdnn_plugin_sdk/ingestor/KernelDefinition.hpp>

#include "engines/jitkc/conv/common/JitkcConvPlan.hpp"
#include "engines/jitkc/conv/common/JitkcConvProblem.hpp"

/**
 * @file JitkcConvWinogradNd.hpp
 * @brief jitkc:conv_winograd_nd_fwd, the dilated Winograd F(2,3) engine for gfx1250, ported from
 *        the hip kernel provider's CONV_WINOGRAD_ND_FWD
 *        (src/engines/jitkc/conv/winograd_nd/kernels/conv_winograd_nd, DESIGN.md beside this file).
 *
 * FLOAT 2-D 3x3 forward convolution with stride 1 and a dilation above 1 on at least one axis.
 * Each output axis splits into its dilation residue classes and F(2,3) runs inside each class's
 * subgrid. The plan is the filter stage (w -> U), then, per chunk of at most `chunk` tiles, the
 * input stage (x -> V), the batched GEMM on gfx1250's exact-fp32 WMMA (M = U V) and the output
 * stage (M -> y), all from the UKD's own descriptor through the `stage` knob overlay. U and one
 * chunk's V and M share a workspace of at most WINOGRAD_ND_WORKSPACE_LIMIT bytes.
 */
namespace hip_kernel_provider::kernel_ingestor_engine::jitkc_conv
{

/// The workspace the plan may take: U plus one chunk's V and M (the original's 256 MiB).
inline constexpr int64_t WINOGRAD_ND_WORKSPACE_LIMIT = int64_t{256} << 20;

/// The most chunks a plan runs: three launches each, all prepared at plan build. A problem that
/// needs more is declined by the config (a larger chunk serves it).
inline constexpr int64_t WINOGRAD_ND_MAX_CHUNKS = 1024;

/// Empty when the engine serves @p problem on the device @p gcnArchName, else why not: gfx1250,
/// 2-D, FLOAT, a 3x3 filter, stride 1, dilation above 1 on at least one axis, at most 4095 groups
/// (the GEMM's grid z is 16 per group), channel counts below 2^31 - 128.
std::string winogradNdAdmits(const ConvProblem& problem, std::string_view gcnArchName);

/// The residue-class tiling of an output (the descriptor's lets rh, rw, ath, atw, per).
struct WinogradNdTiling
{
    /// Residue classes along H and W: min(dilation, output extent).
    int64_t rh = 0;
    int64_t rw = 0;
    /// F(2,3) tiles along H and W over every class: classes x ceil(ceil(extent / dilation) / 2).
    int64_t ath = 0;
    int64_t atw = 0;
    /// Tiles an image (ath atw) and in the whole problem (N ath atw).
    int64_t perImage = 0;
    int64_t total = 0;
};

/// The tiling of @p problem (2-D); nullopt when a product passes 64 bits.
std::optional<WinogradNdTiling> winogradNdTiling(const ConvProblem& problem);

/// The UKD's config, read from its metadata.
struct WinogradNdConfig
{
    std::string dtype = "f32";
    /// GEMM rows a workgroup (64 or 128; columns 64, depth 16).
    int64_t gemmBm = 64;
    /// The most tiles a chunk launch covers (the original's chunk_tiles).
    int64_t chunk = 4096;
};

/// The config of @p kernel; nullopt when its metadata is not a conv_winograd_nd one.
std::optional<WinogradNdConfig>
    winogradNdConfigOf(const hipdnn_plugin_sdk::ingestor::KernelDefinition& kernel);

/// The plan of @p config on @p problem, with U, V and M within @p limitBytes: the filter launch,
/// then per chunk (tiles min(total, chunk, what fits)) the input, main and output launches with
/// the chunk's first tile (n0, r0) and its tile count. Empty launches (the reason in @p why) when
/// it does not serve: the config's dtype or tile, U past the limit, a chunk of no tile, more than
/// WINOGRAD_ND_MAX_CHUNKS chunks, or a count past the kernel's 32-bit params.
ConvPlan winogradNdPlan(const ConvProblem& problem,
                        const WinogradNdConfig& config,
                        int64_t limitBytes = WINOGRAD_ND_WORKSPACE_LIMIT,
                        std::string* why = nullptr);

} // namespace hip_kernel_provider::kernel_ingestor_engine::jitkc_conv

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_JITKC
