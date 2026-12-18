// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_JITKC)

#include <cstdint>
#include <optional>
#include <string>

#include <hipdnn_plugin_sdk/ingestor/DeviceProperties.hpp>
#include <hipdnn_plugin_sdk/ingestor/KernelDefinition.hpp>
#include <hipdnn_plugin_sdk/ingestor/MatchContext.hpp>

#include "engines/jitkc/conv/common/JitkcConvPlan.hpp"
#include "engines/jitkc/conv/common/JitkcConvProblem.hpp"

/**
 * @file JitkcConvIgemmPlan.hpp
 * @brief The launch plan of the implicit-GEMM engines (jitkc:conv_igemm_*): the main kernel fitted
 *        to the problem with what the original's pack runs around it.
 *
 * In order: the staging copies of an input activation that is not packed channels-last and of a
 * filter the config does not read in place (forward K T R S C/g, reflected for convolution mode;
 * backward data the [g][tap][c][k] copy of the wdirect 0 configs), the convolution, then either
 * the fixed-order split-K reduce (split configs, straight into the output's own strides) or the
 * staging copy of an output that is not packed channels-last. Workspace regions: in_cl, w_st,
 * out_cl, partials, as the plan needs them.
 */
namespace hip_kernel_provider::kernel_ingestor_engine::jitkc_conv
{

/// The knob vector of a conv_igemm UKD (its metadata); a knob it lacks takes its default.
struct IgemmConfig
{
    std::string dtype;
    std::string atom;
    int64_t bm = 0;
    int64_t bn = 0;
    int64_t bk = 0;
    int64_t wm = 0;
    int64_t wn = 0;
    int64_t vec = 0;
    int64_t xcd = 0;
    int64_t halo = 0;
    int64_t swz = 0;
    int64_t dma = 0;
    int64_t pack = 0;
    int64_t split = 0;
    /// The flex tile (1), its form by atom: mfma16x32 LDS DMA (gfx950), mfma16 register-staged (gfx942).
    int64_t flex = 0;
    /// 1: the patch view (patch convolutions); 3: col2im backward data.
    int64_t patch = 0;
    /// F >= 2: group fusion (F groups as one block-diagonal group, the filter expanded).
    int64_t fuse = 0;
    /// 1: the output written packed channels-first in place.
    int64_t cf = 0;
    /// 1: the gathered input (forward x, backward data dy) read in place from packed
    /// channels-first activations (the halo loop; with cf).
    int64_t cfx = 0;
    /// Backward data: 1 (the descriptor's default) reads the K T R S C/g filter in place, 0 the
    /// staged [g][tap][c][k] copy. The forward descriptor has no such knob.
    int64_t wdirect = 1;

    /// Threads of a block: 256 for FMA, waves x the wave size otherwise.
    int64_t threads(int64_t waveSize) const;
};

/// The UKD's knob vector; nullopt when it is not a conv_igemm one.
std::optional<IgemmConfig>
    igemmConfigOf(const hipdnn_plugin_sdk::ingestor::KernelDefinition& kernel);

/// The split count the original's analytic split-K plan (splitPlanFor, policy 0) gives the
/// config on the device: more than 1 only for a grid that under-fills it (gfx9: under 2 blocks a
/// CU, at least 2 k-steps a split; WGP-reporting RDNA: under 1 block a WGP, 64 k-steps a split),
/// at most 16, partials within 1 GiB and grid z within 65535.
int64_t igemmSplitsFor(const ConvProblem& problem,
                       const IgemmConfig& config,
                       const hipdnn_plugin_sdk::ingestor::DeviceProperties& device);

/// A split-K plan: the split count, and (the flex tile's tail split) the first row tile of the split
/// launch; the row tiles before it run unsplit in a launch of their own.
struct IgemmSplitPlan
{
    int64_t splits = 1;
    int64_t splitRowTile = 0;
};

/// igemmSplitsFor's plan; @p tailAlone lets a flex config take the original's tail split (the row
/// tiles that fill whole rounds of the units unsplit, the rest split) where it costs fewer k-steps.
IgemmSplitPlan igemmSplitPlanFor(const ConvProblem& problem,
                                 const IgemmConfig& config,
                                 const hipdnn_plugin_sdk::ingestor::DeviceProperties& device,
                                 bool tailAlone);

/// The engines' launch plan for the UKD @p kernel, or an empty plan (no launches: the UKD is
/// declined) when the config cannot run the problem: a backward-data wdirect 1 config on a filter
/// that is not packed K T R S C/g cross-correlation, or a split config where the plan does not split.
/// @p why (optional) receives the reason.
ConvPlan igemmPlan(const ConvProblem& problem,
                   const hipdnn_plugin_sdk::ingestor::MatchContext& context,
                   const hipdnn_plugin_sdk::ingestor::KernelDefinition& kernel,
                   std::string* why = nullptr);

} // namespace hip_kernel_provider::kernel_ingestor_engine::jitkc_conv

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_JITKC
