// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <cstdint>
#include <string_view>
#include <vector>

#include <hip/hip_runtime_api.h>
#include <hipdnn_plugin_sdk/ingestor/Descriptors.hpp>
#include <hipdnn_plugin_sdk/ingestor/KernelDefinition.hpp>
#include <hipdnn_plugin_sdk/ingestor/SavedDispatch.hpp>

#include "compilation/IRunnableKernel.hpp"
#include "engines/kernel_ingestor_engine/packs/Gfx1151ConvCommon.hpp"
#include "engines/kernel_ingestor_engine/packs/Gfx1151ConvFusedEpilogue.hpp"

/**
 * @file Gfx1151ConvFmaIgemm.hpp
 * @brief The FMA implicit-GEMM kernel (rocKE builder `build_conv_fwd_fma_igemm`,
 *        kernels/common/conv_fwd_fma_igemm.py) as the gfx1151 forward convolution
 *        engines use it: which problems it serves, which variant a problem takes, how it is
 *        launched, and the problem half of a saved launch. `gfx1151_conv_fwd_fma_igemm` runs
 *        it as is, `gfx1151_conv_fwd_bias_fma_igemm` with its bias epilogue (`has_bias`),
 *        `gfx1151_conv_fwd_bias_act_fma_igemm` with the bias and activation epilogues
 *        (`has_bias`, `has_act`) and `gfx1151_conv_fwd_residual_fma_igemm` with those and the
 *        residual epilogue (`has_residual`).
 */
namespace hip_kernel_provider::kernel_ingestor_engine::gfx1151_conv::fma_igemm
{

/// Threads per workgroup; must match BLOCK_SIZE of kernels/common/conv_fwd_fma_igemm.py.
inline constexpr unsigned int BLOCK_SIZE = 256;

/// The output channels per workgroup the variant for @p problem has: the narrowest tile that
/// holds one group's channels, or a narrower one that splits them over several workgroups
/// while the launch stays small enough for the added workgroups to cost no time. A saved launch
/// carries it, so a plan saved under another rule is refused instead of launched on a grid
/// sized for another tile.
int64_t tileN(const ConvProblem& problem);

int64_t gridXBlocks(const ConvProblem& problem);
int64_t gridY(const ConvProblem& problem);

/// Whether the kernel serves @p problem: with more than one group, groups wide enough to fill
/// a channel tile (depthwise and narrower groups belong to a depthwise kernel), a grid within
/// the launch limits, and a K loop and filter walk the kernel can count in int.
bool serves(const ConvProblem& problem);

/// Whether @p kernel is the variant of @p problem: dtype, layout and channel tile. Any
/// other would return wrong numbers: the grid is sized for that tile, so a kernel built for
/// another one leaves output channels unwritten or writes into the next group's.
bool isVariantOf(const hipdnn_plugin_sdk::ingestor::KernelDefinition& kernel,
                 const ConvProblem& problem);

/// The argument list of the kernel, named as the builder names its parameters: A, B, D,
/// [bias, [residual,]] then 22 ints [, then p_act, its three float parameters and p_has_bias
/// [, then p_residual_after_act]].
const std::vector<hipdnn_plugin_sdk::ingestor::KernelArgument>&
    kernelSignature(bool hasBias, bool hasActivation = false, bool hasResidual = false);

/// The residual epilogue of a launch: the tensor of the output's shape added to every output, and
/// whether it is added after the activation (else before it).
struct Residual
{
    const void* data = nullptr;
    bool afterActivation = false;
};

/// Launches the kernel over the grid of @p problem (set by the caller). @p bias is ignored
/// unless the kernel was built with `has_bias`; @p activation is given exactly when it was
/// built with `has_act`, which the builder only accepts together with the bias. With an
/// activation, @p hasBias false launches without a bias (@p bias may then be null).
/// @p residual is given exactly when the kernel was built with `has_residual`, which the
/// builder only accepts together with the bias and the activation.
void launch(const compilation::IRunnableKernel& kernel,
            hipStream_t stream,
            const void* x,
            const void* w,
            void* y,
            const void* bias,
            bool hasBias,
            const ConvProblem& problem,
            const Activation* activation = nullptr,
            const Residual* residual = nullptr);

/// The problem values of a saved launch: `n`, `c`, `k`, `groups`, and per spatial axis (`_d`,
/// `_h`, `_w`; a 2-D plan saves depth 1) `in_`, `filter_`, `out_`, `pad_`, `stride_`,
/// `dilation_`, and `tile_n`, the channel tile of the kernel the plan saves.
void addProblemLaunchValues(hipdnn_plugin_sdk::ingestor::MetadataValues& values,
                            const ConvProblem& problem);

/// The names addProblemLaunchValues writes.
std::vector<std::string_view> problemLaunchValueNames();

/// Reads the problem values of a saved launch. Every extent, stride and dilation must be in
/// [1, INT_MAX], every padding in [0, INT_MAX], C and K must split into the groups, the grid
/// must fit the launch limits, the kernel's K loop and filter walk must fit in int, and
/// `tile_n` must be the tile tileN gives the problem. Dtype and layout are not saved: they are
/// compiled into the saved kernel.
///
/// @throws HipdnnPluginException with a load refusal when a value is missing, of another type
///         or out of range, or when the values do not form a launchable problem.
ConvProblem readProblemLaunchValues(const hipdnn_plugin_sdk::ingestor::SavedLaunchInputs& inputs);

} // namespace hip_kernel_provider::kernel_ingestor_engine::gfx1151_conv::fma_igemm

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
