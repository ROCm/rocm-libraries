// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_JITKC)

#include <array>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <string_view>

#include <hipdnn_flatbuffers_sdk/data_objects/data_types_generated.h>
#include <hipdnn_plugin_sdk/ingestor/MatchContext.hpp>
#include <jitkc/jitkc.h>

#include "engines/jitkc/conv/common/JitkcConvEpilogue.hpp"

/**
 * @file JitkcConvProblem.hpp
 * @brief The graph-to-kernel half every jitkc convolution engine shares: which single-node
 *        convolution graphs are well formed, the problem they describe in one 3-D, any-stride
 *        form, and the runtime names a jitkc convolution kernel takes them under.
 *
 * Every direction is described in forward roles: x is dx for backward data, w is dw for backward
 * weights, y is dy for both backward directions. 1-D and 2-D problems lead with spatial extent 1,
 * pad 0, stride 1, dilation 1 and tensor stride 0, which changes no index computation.
 *
 * The parse gates every field of the graph, the node and the three operands, and says why it
 * declines. It applies no engine's own limits (layouts, data types, workload): an engine adds
 * those (JitkcConvEngine.hpp). The kernels' parameter names (bindConvArgs) are the convention
 * jitkc convolution descriptors follow; a kernel takes the subset it declares.
 */
namespace hip_kernel_provider::kernel_ingestor_engine::jitkc_conv
{

enum class ConvDirection
{
    FORWARD,
    BACKWARD_DATA,
    BACKWARD_WEIGHTS,
};

/// Spatial axes in kernel order (d, h, w) and tensor axes (n, c, d, h, w); w's are (k, c, t, r, s).
inline constexpr size_t SPATIAL_DIMS = 3;
inline constexpr size_t TENSOR_DIMS = 5;
using Spatial = std::array<int64_t, SPATIAL_DIMS>;
using Strides = std::array<int64_t, TENSOR_DIMS>;

/// Tensor uids in forward roles.
struct ConvOperands
{
    int64_t x = 0;
    int64_t w = 0;
    int64_t y = 0;
};

/// A convolution as a jitkc kernel takes it: every extent and stride, padded to 3-D.
struct ConvProblem
{
    ConvDirection direction = ConvDirection::FORWARD;
    hipdnn_flatbuffers_sdk::data_objects::DataType dataType
        = hipdnn_flatbuffers_sdk::data_objects::DataType::UNSET;
    ConvOperands operands;
    int64_t spatialRank = 0;
    int64_t n = 0;
    int64_t c = 0;
    int64_t k = 0;
    int64_t groups = 1;
    Spatial in{};
    Spatial out{};
    Spatial filter{};
    Spatial prePadding{};
    Spatial postPadding{};
    Spatial stride{};
    Spatial dilation{};
    Strides xStrides{};
    Strides wStrides{};
    Strides yStrides{};
    /// True convolution: the kernel reflects the filter.
    bool flipFilter = false;
    /// Elements of the tensor the direction writes: y, dx or dw.
    int64_t writtenElements = 0;
    /// Multiply-accumulates over the whole problem, the same for every direction.
    int64_t multiplyAccumulates = 0;
    /// Forward only, when the parse was asked to take one: the pointwise chain after the
    /// convolution (JitkcConvEpilogue.hpp). Empty for a single-node graph. y is then the chain's
    /// output.
    ConvEpilogue epilogue;
};

/// The direction's name in the engines' vocabulary (FWD, BWD, WRW).
std::string_view directionName(ConvDirection direction);

/// jitkc's name for a convolution element type (f32, f16, bf16); empty for any other.
std::string_view jitkcDataTypeName(hipdnn_flatbuffers_sdk::data_objects::DataType dataType);

/**
 * @brief The problem a single-node convolution graph of @p direction describes, or nullopt
 *        with the reason in @p why when the graph is not well formed for a jitkc convolution.
 *
 * Gated: one node of the direction (or, forward with @p acceptEpilogue, one ConvolutionFwd node
 * and a pointwise chain parseConvEpilogue reads, whose output is then y), no override shapes; conv mode CROSS_CORRELATION or
 * CONVOLUTION; three distinct operands; each one device memory (not virtual, pass-by-value or
 * ragged), fp32/fp16/bf16, aligned to an element, rank 3 to 5, positive extents and
 * non-negative strides; one element type for all three; compute type UNSET or FLOAT (HALF also
 * for HALF elements); distinct addresses for the written operand; padding, stride and dilation
 * of the spatial rank (padding >= 0, stride and dilation >= 1); groups implied by the filter's
 * channels, dividing K; y's batch and channels; y exactly the convolution's output extents; no
 * product overflowing 64 bits.
 */
std::optional<ConvProblem>
    parseConvProblem(const hipdnn_plugin_sdk::ingestor::MatchContext& context,
                     ConvDirection direction,
                     std::string* why = nullptr,
                     bool acceptEpilogue = false);

/// True when every size of @p problem fits in i32: N, C, K, G, the input, output and filter
/// extents, padding, stride and dilation. Kernels take these as i32 params (SGPR budget), so an
/// engine declines a problem where one does not fit (spec I32_SIZES, JitkcConvEngine.hpp).
bool sizesFitInt32(const ConvProblem& problem);

/// True when every element offset of x, w and y fits in i32: for each, the largest offset its
/// dims and strides reach. An engine that indexes with 32-bit offsets (rather than 64-bit window
/// bases) declines a problem where this does not hold.
bool offsetsFitInt32(const ConvProblem& problem);

/// Sets every runtime value of @p problem under the names jitkc convolution descriptors use:
/// N C K G; D H W (input) Z P Q (output) T R S (filter); pad_* (pre-padding), stride_*, dil_*
/// for d, h, w; x_sn x_sc x_sd x_sh x_sw, w_sk w_sc w_sd w_sh w_sw, y_sn y_sk y_sz y_sp y_sq;
/// flip. Pointers are left to the launch.
void bindConvArgs(const ConvProblem& problem, jitkcArgs_t& args);

/// Calls @p visit with each name and value bindConvArgs() sets, in its order.
void forEachConvArg(const ConvProblem& problem,
                    const std::function<void(const char*, int64_t)>& visit);

/// The value bindConvArgs() sets under @p name, or nullopt when it sets none.
std::optional<int64_t> convArgValue(const ConvProblem& problem, std::string_view name);

} // namespace hip_kernel_provider::kernel_ingestor_engine::jitkc_conv

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_JITKC
