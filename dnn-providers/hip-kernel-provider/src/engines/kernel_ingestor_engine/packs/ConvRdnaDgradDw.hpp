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
 * @file ConvRdnaDgradDw.hpp
 * @brief The depthwise backward-data kernels
 *        (descriptors/hip/conv_dgrad_dw_rdna/kernels/ConvDgradDepthwise.cpp) as the RDNA
 *        backward-data engines use them: which problems they serve, which variant a problem
 *        takes, how it is compiled and launched, and the problem half of a saved launch.
 *        `hip_conv_dgrad_dw_rdna` runs them as is and `hip_conv_dgrad_bias_dw_rdna` with their
 *        bias epilogue (DW_HAS_BIAS).
 *
 * Problems are in the forward view: x is dx, y is dy, so `c` counts dx channels and `k` dy
 * channels.
 */
namespace hip_kernel_provider::kernel_ingestor_engine::conv_rdna::dgrad_dw
{

/// The KMD `kernel_family` value of every variant.
inline constexpr std::string_view FAMILY = "dgrad_dw_direct";

/// Threads per workgroup; must match kernels/ConvDgradDepthwise.cpp.
inline constexpr unsigned int BLOCK_SIZE = 256;

/// How a variant walks dx; the grid depends on it. Dtype, layout, the specialized filter width
/// and stride are compiled into the variant and only matter for picking it.
struct Geometry
{
    /// The runtime-parameter kernel (filter, padding, stride and dilation as launch arguments).
    bool generic = false;
    /// Output phases per lane of the specialized kernel (DW_TW); 1 for the generic kernel.
    int tileQ = 1;
};

/// The variant @p problem takes: the specialized one when it is a 1-D NCL problem with K == C,
/// dilation 1 and a filter width and stride among the built specializations, the generic one
/// otherwise.
Geometry geometryOf(const ConvProblem& problem);

/// The grid of @p problem run with @p geometry: x along dx, y the channels and z the batch (the
/// generic kernel covers all of dx along x).
int64_t gridXBlocks(const ConvProblem& problem, const Geometry& geometry);
int64_t gridYBlocks(const ConvProblem& problem, const Geometry& geometry);
int64_t gridZBlocks(const ConvProblem& problem, const Geometry& geometry);

/// Whether the kernels serve @p problem: a depthwise problem, one dx channel per group
/// (groups == C >= 2) and K a multiple of C.
bool serves(const ConvProblem& problem);

/// Whether @p kernel is the variant of @p problem: family, dtype and layout, and the variant
/// geometryOf picks (the specialization of the problem's filter width and stride, or the generic
/// kernel).
bool isVariantOf(const hipdnn_plugin_sdk::ingestor::KernelDefinition& kernel,
                 const ConvProblem& problem);

/// The argument list of the kernel of @p geometry: dy, w, dx, [bias,] then 4 ints (specialized)
/// or 21 (generic).
const std::vector<hipdnn_plugin_sdk::ingestor::KernelArgument>&
    kernelSignature(const Geometry& geometry, bool hasBias);

/// The defines a variant is built with, for a kernel compiled at run time.
void addCompileOptions(compilation::KernelCompileOptions& options,
                       const ConvProblem& problem,
                       const Geometry& geometry,
                       bool hasBias);

/// Launches the kernel over the grid of @p problem (set by the caller). @p hasBias is set
/// exactly when the kernel was built with DW_HAS_BIAS; @p bias is then passed after `dx`.
void launch(const compilation::IRunnableKernel& kernel,
            hipStream_t stream,
            const void* dy,
            const void* w,
            void* dx,
            const void* bias,
            bool hasBias,
            const ConvProblem& problem,
            const Geometry& geometry);

/// The problem values of a saved launch: `n`, `c`, `k`, per spatial axis (`_d`, `_h`, `_w`)
/// `in_`, `filter_`, `out_`, `pad_`, `stride_`, `dilation_` (`in_` is dx, `out_` is dy), and the
/// geometry `generic`, `tile_q`.
void addProblemLaunchValues(hipdnn_plugin_sdk::ingestor::MetadataValues& values,
                            const ConvProblem& problem,
                            const Geometry& geometry);

/// The names addProblemLaunchValues writes.
std::vector<std::string_view> problemLaunchValueNames();

/// The problem and geometry of a saved launch.
struct SavedProblem
{
    ConvProblem problem;
    Geometry geometry;
};

/// Reads the problem values of a saved launch. Every extent, stride and dilation must be in
/// [1, INT_MAX], every padding in [0, INT_MAX], K a multiple of C, and the geometry one the
/// bundles build within the launch limits.
///
/// @throws HipdnnPluginException with a load refusal when a value is missing, of another type
///         or out of range, or when the values do not form a launchable problem.
SavedProblem readProblemLaunchValues(const hipdnn_plugin_sdk::ingestor::SavedLaunchInputs& inputs);

} // namespace hip_kernel_provider::kernel_ingestor_engine::conv_rdna::dgrad_dw

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
