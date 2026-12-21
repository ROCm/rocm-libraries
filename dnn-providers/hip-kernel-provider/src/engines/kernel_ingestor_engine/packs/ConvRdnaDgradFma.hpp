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
#include "compilation/KernelCompileOptions.hpp"
#include "engines/kernel_ingestor_engine/packs/ConvRdnaCommon.hpp"

/**
 * @file ConvRdnaDgradFma.hpp
 * @brief The backward-data FMA implicit-GEMM kernel
 *        (descriptors/hip/conv_dgrad_fma_2d_rdna/kernels/ConvDgradFmaIgemm.cpp) as the RDNA
 *        backward-data engines use it: which problems it serves, which variant a problem takes,
 *        how it is compiled and launched, and the problem half of a saved launch. A 2-D problem
 *        runs the 3-D kernel with depth 1. The 2-D and 3-D backward-data engines
 *        (`hip_conv_dgrad_fma_2d_rdna`, `hip_conv_dgrad_fma_3d_rdna`) run it as is and their
 *        bias engines with its bias epilogue (CONV_HAS_BIAS).
 *
 * Problems are in the forward view: x is dx, y is dy, so `c` counts dx channels and `k` dy
 * channels.
 */
namespace hip_kernel_provider::kernel_ingestor_engine::conv_rdna::dgrad_fma
{

/// The KMD `kernel_family` value of every variant.
inline constexpr std::string_view FAMILY = "dgrad_fma_igemm";

/// Threads per workgroup; must match kernels/ConvDgradFmaIgemm.cpp.
inline constexpr unsigned int BLOCK_SIZE = 256;

/// The dx channels per workgroup the variant for @p problem has: the narrowest tile that holds
/// one group's channels.
int64_t tileN(const ConvProblem& problem);

/// One run of blocks per stride phase, each as long as phase (0, 0, 0) needs. Saturates past
/// the launch limit, so extents and strides near INT_MAX cannot wrap the product into it.
int64_t gridXBlocks(const ConvProblem& problem);
int64_t gridY(const ConvProblem& problem);

/// The shape `hip_conv_dgrad_fma_1d_rdna` takes: a 2-D problem with unit H and no padding
/// along it.
bool isOneD(const ConvProblem& problem);

/// Whether the kernel serves @p problem: a 2-D problem other than the 1-D shape, or a 3-D one;
/// groups == 1 or at least two dx channels per group (one is the depthwise shape, which belongs
/// to a depthwise kernel); the grid within the launch limits and the K loop within int.
bool serves(const ConvProblem& problem);

/// Whether @p kernel is the variant of @p problem: family, dtype, layout and channel tile. Any
/// other would return wrong numbers: the grid is sized for that tile, so a kernel built for
/// another one leaves dx channels unwritten or writes into the next group's.
bool isVariantOf(const hipdnn_plugin_sdk::ingestor::KernelDefinition& kernel,
                 const ConvProblem& problem);

/// The argument list of the kernel: dy, wei, dx, [bias,] then 22 ints.
const std::vector<hipdnn_plugin_sdk::ingestor::KernelArgument>& kernelSignature(bool hasBias);

/// The defines a variant is built with, for a kernel compiled at run time.
void addCompileOptions(compilation::KernelCompileOptions& options,
                       const ConvProblem& problem,
                       bool hasBias);

/// Launches the kernel over the grid of @p problem (set by the caller). @p hasBias is set
/// exactly when the kernel was built with CONV_HAS_BIAS; @p bias is then passed after `dx`.
void launch(const compilation::IRunnableKernel& kernel,
            hipStream_t stream,
            const void* dy,
            const void* w,
            void* dx,
            const void* bias,
            bool hasBias,
            const ConvProblem& problem);

/// The problem values of a saved launch: `n`, `c`, `k`, `groups`, and per spatial axis of the
/// problem's rank (`_h`, `_w` for 2-D; `_d`, `_h`, `_w` for 3-D) `in_`, `filter_`, `out_`,
/// `pad_`, `stride_`, `dilation_`.
void addProblemLaunchValues(hipdnn_plugin_sdk::ingestor::MetadataValues& values,
                            const ConvProblem& problem);

/// The names addProblemLaunchValues writes for a problem of @p spatialRank (2 or 3).
std::vector<std::string_view> problemLaunchValueNames(int spatialRank);

/// Reads the problem values of a saved launch of @p spatialRank (2 or 3). Every extent, stride,
/// dilation and the group count must be in [1, INT_MAX], every padding in [0, INT_MAX], C and K
/// must split into the groups, the grid must fit the launch limits, and the kernel's tap and
/// K-iteration counts must fit in int. Dtype, layout and the channel tile are not saved: they
/// are compiled into the saved kernel.
///
/// @throws HipdnnPluginException with a load refusal when a value is missing, of another type
///         or out of range, or when the values do not form a launchable problem.
ConvProblem readProblemLaunchValues(const hipdnn_plugin_sdk::ingestor::SavedLaunchInputs& inputs,
                                    int spatialRank);

} // namespace hip_kernel_provider::kernel_ingestor_engine::conv_rdna::dgrad_fma

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
