// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_JITKC)

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <hipdnn_flatbuffers_sdk/data_objects/data_types_generated.h>
#include <hipdnn_plugin_sdk/PluginApiDataTypes.h>
#include <hipdnn_plugin_sdk/RuntimePassByValue.hpp>
#include <hipdnn_plugin_sdk/ingestor/MatchContext.hpp>
#include <jitkc/jitkc.h>

/**
 * @file JitkcConvEpilogue.hpp
 * @brief The fused pointwise epilogue of a forward convolution graph, read once for every jitkc
 *        convolution engine, and the jitkc fusion request (schema jitkc.fusion/v0) that applies
 *        it at a kernel's epilogue hook.
 *
 * A fused graph is the ConvolutionFwd node followed by a chain of pointwise nodes over virtual
 * intermediates, each consuming the previous result, the last writing the graph's output. The
 * chain runs in f32 on the accumulator and is rounded once at the store. Its pattern (the ops,
 * the operand forms and types) is the code object's; every value (clip bounds, slopes, scalar
 * operands, operand strides) is a by-value kernel param, so one code object serves every graph
 * of a pattern.
 *
 * Operand forms, as hipDNN graphs express them:
 *   - per channel: dims [1, K, 1, ...] (bias, scale), indexed by the channel;
 *   - per element: the output's dims, any strides (a z / residual add), indexed by (n, k, d, h, w);
 *   - one element: dims all 1 in device memory, read at index 0;
 *   - a host scalar (pass-by-value tensor: constant, or supplied at execute) as a value.
 *
 * The kernel-side interface (EpilogueHook): an epilogue hook whose coordinates are the output's
 * (n, k, d, h, w) under the hook's own names, in a 64-bit or 32-bit integer type.
 */
namespace hip_kernel_provider::kernel_ingestor_engine::jitkc_conv
{

/// Pointwise nodes a fused graph may chain after its convolution, and the tensor and value
/// operands one chain may read.
inline constexpr size_t MAX_EPILOGUE_NODES = 8;
inline constexpr size_t MAX_EPILOGUE_OPERANDS = 4;
inline constexpr size_t MAX_EPILOGUE_SCALARS = 12;

/// A tensor the chain reads.
struct EpilogueOperand
{
    enum class Form
    {
        PER_CHANNEL,
        PER_ELEMENT,
        ELEMENT0,
    };
    Form form = Form::PER_CHANNEL;
    int64_t uid = 0;
    hipdnn_flatbuffers_sdk::data_objects::DataType dataType
        = hipdnn_flatbuffers_sdk::data_objects::DataType::UNSET;
    /// PER_CHANNEL: the stride of its channel axis.
    int64_t channelStride = 1;
    /// PER_ELEMENT: strides in (n, k, d, h, w), padded to 3-D like the problem's (stride 0 on a
    /// missing spatial axis).
    std::array<int64_t, 5> strides{};
    /// The largest element offset it is read at: a kernel whose hook indexes in 32 bits declines
    /// an operand past 2^31 elements.
    int64_t largestOffset = 0;
};

/// A by-value f32 the chain reads: a node attribute or a constant scalar tensor (fixed at plan
/// build), or a runtime scalar the caller supplies at execute.
struct EpilogueScalar
{
    float value = 0.0F;
    std::optional<hipdnn_plugin_sdk::ScalarOperand> runtime;
};

/// One op of the chain in fusion-request terms (kb/language/fusion.md).
struct EpilogueStep
{
    std::string op;
    int operand = -1; ///< tensor rhs: an index into ConvEpilogue::operands
    int scalar = -1; ///< value rhs: an index into ConvEpilogue::scalars
    bool reverse = false; ///< rhs op v
    std::vector<std::pair<std::string, int>> attrs; ///< attribute -> scalar slot
};

/// The epilogue of a forward convolution graph; empty for a single-node graph.
struct ConvEpilogue
{
    std::vector<EpilogueStep> steps;
    std::vector<EpilogueOperand> operands;
    std::vector<EpilogueScalar> scalars;
    /// The convolution node's own y (virtual when fused) and the graph's written output.
    int64_t convOutputUid = 0;
    int64_t outputUid = 0;

    bool empty() const
    {
        return steps.empty();
    }

    /// The ops in order, for logs: "add>relu".
    std::string text() const;
};

/**
 * @brief The pointwise chain after the convolution node whose y is @p convOutputUid, or nullopt
 *        (the reason in @p why) when the nodes after it are not one the epilogue expresses.
 *
 * @p outputDims are the convolution's y dims (n, k, spatial...); @p spatialRank its spatial
 * rank. @p convNodeIndex is the convolution node. Gates every field: node kinds and the chain
 * shape (each node consumes the previous result, which feeds nothing else), each pointwise mode
 * and its attributes (relu clips and slope, swish beta, elu alpha, softplus beta; no in_2 or
 * axis; no NaN), each node's compute type (UNSET or FLOAT, or the 16-bit type of its operand or
 * output), each intermediate (virtual, float, the output's dims), and each operand (device
 * memory or a host scalar, float, aligned, non-negative strides, one of the forms above, no
 * offset past int64). The written output's dims, layout and type are the caller's to check, as
 * the convolution's own y.
 */
std::optional<ConvEpilogue>
    parseConvEpilogue(const hipdnn_plugin_sdk::ingestor::MatchContext& context,
                      uint32_t convNodeIndex,
                      int64_t convOutputUid,
                      const std::vector<int64_t>& outputDims,
                      std::string* why = nullptr);

/// A kernel's epilogue hook: its name and the names of its coordinates n, k, d, h, w, and the
/// integer type the per-element operand strides take (the coordinates' type).
struct EpilogueHook
{
    std::string name = "y";
    std::array<std::string, 5> coords = {"n", "k", "z", "p", "q"};
    std::string strideType = "i64";
};

/// The jitkc fusion request applying @p epilogue at @p hook, or empty when the epilogue is.
/// Params: t<i> (operand pointers), t<i>_s<coord> (a per-element operand's strides), s<i> (f32
/// values). No shape or value is baked in.
std::string fusionRequest(const ConvEpilogue& epilogue, const EpilogueHook& hook = {});

/// Binds the params fusionRequest() adds whose values are fixed at plan build: per-element
/// strides and each constant value. The operand pointers (epiloguePointerParams) and runtime
/// values (epilogueRuntimeScalars) are a launch's.
void bindEpilogueFixedArgs(const ConvEpilogue& epilogue,
                           const EpilogueHook& hook,
                           jitkcArgs_t& args);

/// The operand pointer params fusionRequest() adds (t<i>), in operand order.
std::vector<std::string> epiloguePointerParams(const ConvEpilogue& epilogue);

/// The indices into ConvEpilogue::scalars of the values supplied at execute.
std::vector<size_t> epilogueRuntimeScalars(const ConvEpilogue& epilogue);

/// The f32 param of value @p index (s<index>).
std::string epilogueScalarParam(size_t index);

/// The byte offset at which a launch whose hook's n = 0 is batch index @p firstImage reads
/// @p operand: firstImage images on for a per-element operand, 0 for a per-channel or element-0
/// one (it does not depend on n).
int64_t epilogueOperandOffsetBytes(const EpilogueOperand& operand, int64_t firstImage);

/// The value of @p scalar for one execute: a runtime scalar read from @p deviceBuffers.
float epilogueScalarValue(const EpilogueScalar& scalar,
                          const hipdnnPluginDeviceBuffer_t* deviceBuffers,
                          uint32_t numDeviceBuffers);

} // namespace hip_kernel_provider::kernel_ingestor_engine::jitkc_conv

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_JITKC
