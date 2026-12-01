// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <hipdnn_flatbuffers_sdk/data_objects/convolution_fwd_attributes_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/pointwise_attributes_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/tensor_attributes_generated.h>
#include <hipdnn_plugin_sdk/ingestor/IKernelDispatchHandler.hpp>
#include <hipdnn_plugin_sdk/ingestor/KernelDefinition.hpp>
#include <hipdnn_plugin_sdk/ingestor/MatchContext.hpp>
#include <hipdnn_plugin_sdk/ingestor/SymbolScope.hpp>

#include "compilation/KpackKernelLoader.hpp"
#include "compilation/KpackModuleCache.hpp"
#include "core/Handle.hpp"
#include "engines/kernel_ingestor_engine/IngestorKernelCode.hpp"
#include "engines/kernel_ingestor_engine/IngestorPacks.hpp"
#include "engines/kernel_ingestor_engine/packs/ConvAotGraphPredicates.hpp"
#include "engines/kernel_ingestor_engine/packs/Gfx950ConvFwdAotCommon.hpp"

/**
 * @file Gfx950ConvFwdBiasNative.cpp
 * @brief The native half of `hipkernel:Gfx950ConvFwdBiasAot`
 *        (descriptors/rocKE/gfx950_conv_fwd_bias_aot/): its graph match, symbols, module
 *        cache and registration.
 *
 * The engine serves, on gfx950, a forward convolution whose virtual output feeds a
 * pointwise ADD with a per-output-channel bias (the form a biased convolution takes in
 * hipDNN), a RELU_FWD activation, or the ADD then the activation: two or three nodes. It
 * runs hipkernel:Gfx950ConvFwdAot's shape-generic AOT instances built with rocKE's bias
 * epilogue (`bias` = 1 in their metadata): the kernel adds bias[k] to the fp32
 * accumulator, clamps the sum to [Act_lo, Act_hi] (a NaN sum stays NaN) and rounds once,
 * so no intermediate is stored. Without an ADD the bias pointer is null and Bias_bytes 0
 * (the kernel reads 0); without an activation the clamp is (-inf, +inf). The activation
 * is a ReLU with a finite lower clip, an optional upper clip and no lower slope: ReLU,
 * ReLU6 and clipped ReLU. The convolution is served under the same rules as the unfused
 * engine (Gfx950ConvFwdAotCommon.hpp), with the last node's output as the stored output.
 */
namespace hip_kernel_provider::kernel_ingestor_engine
{

using namespace hipdnn_plugin_sdk::ingestor;
namespace data_objects = hipdnn_flatbuffers_sdk::data_objects;

namespace
{

namespace aot = gfx950_conv_fwd_aot;

constexpr std::string_view GRAPH_MATCHER_SYMBOL = "hipkernel.gfx950_conv_fwd_bias_aot.graph_match";
constexpr std::string_view KERNEL_MATCHER_SYMBOL
    = "hipkernel.gfx950_conv_fwd_bias_aot.kernel_match";
constexpr std::string_view SCORE_SYMBOL = "hipkernel.gfx950_conv_fwd_bias_aot.score";
constexpr std::string_view DISPATCH_SYMBOL = "hipkernel.gfx950_conv_fwd_bias_aot.dispatch";
/// The packs of split-C kernels (make_conv_aot_config.SPLIT_C_DISPATCH): two launches.
constexpr std::string_view SPLIT_C_DISPATCH_SYMBOL
    = "hipkernel.gfx950_conv_fwd_bias_aot.split_c_dispatch";

/// Whether @p bias holds one value per output channel of a @p k-channel convolution
/// output, as the kernel reads it: a device tensor of the io dtype @p dtype, contiguous
/// along the channels, dims (1, K, 1, 1) or (K, 1, 1). hipDNN broadcasts from the
/// right, so (K, 1, 1) also lands K on the channel axis; a rank-1 (K) would land on W
/// and is declined, as is every other rank.
bool isChannelBias(const data_objects::TensorAttributes* bias,
                   int64_t k,
                   data_objects::DataType dtype)
{
    if(!conv_aot::isDeviceTensor(bias) || bias->data_type() != dtype)
    {
        return false;
    }
    const auto* dims = bias->dims();
    const auto* strides = bias->strides();
    if(dims == nullptr || strides == nullptr || dims->size() != strides->size()
       || (dims->size() != 4 && dims->size() != 3))
    {
        return false;
    }
    // The channel axis: 1 of (1, K, 1, 1), 0 of (K, 1, 1).
    const flatbuffers::uoffset_t channel = dims->size() == 4 ? 1 : 0;
    for(flatbuffers::uoffset_t axis = 0; axis < dims->size(); ++axis)
    {
        if(dims->Get(axis) != (axis == channel ? k : 1))
        {
            return false;
        }
    }
    return k == 1 || strides->Get(channel) == 1;
}

/// Whether two dims vectors are equal; a virtual tensor whose dims the frontend did not
/// infer (none, or empty) agrees with any.
bool dimsAgree(const data_objects::TensorAttributes& inner, const data_objects::TensorAttributes& y)
{
    const auto* innerDims = inner.dims();
    if(innerDims == nullptr || innerDims->empty())
    {
        return true;
    }
    const auto* yDims = y.dims();
    if(yDims == nullptr || innerDims->size() != yDims->size())
    {
        return false;
    }
    for(flatbuffers::uoffset_t axis = 0; axis < innerDims->size(); ++axis)
    {
        if(innerDims->Get(axis) != yDims->Get(axis))
        {
            return false;
        }
    }
    return true;
}

/// Whether the fused intermediate @p inner (an output only the next node reads) can stay
/// in the kernel's registers: virtual, the shape of the stored output @p y, fp32 or the
/// io dtype @p dtype (the kernel keeps it in fp32 either way).
bool isFusedIntermediate(const data_objects::TensorAttributes* inner,
                         const data_objects::TensorAttributes& y,
                         data_objects::DataType dtype)
{
    return inner != nullptr && inner->virtual_() && dimsAgree(*inner, y)
           && (inner->data_type() == data_objects::DataType::FLOAT || inner->data_type() == dtype);
}

/// The clamp the kernel applies for @p relu, a RELU_FWD whose input is @p inUid: a finite
/// lower clip (0 when unset), an upper clip at or above it (the largest float when
/// unset, as hipDNN's reference does), and no lower slope (a leaky ReLU is not a clamp).
/// nullopt for every other activation.
std::optional<std::pair<float, float>> reluClamp(const data_objects::PointwiseAttributes& relu,
                                                 int64_t inUid)
{
    if(relu.operation() != data_objects::PointwiseMode::RELU_FWD || relu.in_0_tensor_uid() != inUid
       || relu.in_1_tensor_uid().has_value() || relu.in_2_tensor_uid().has_value()
       || relu.axis_tensor_uid().has_value() || relu.relu_lower_clip_slope().value_or(0.0f) != 0.0f)
    {
        return std::nullopt;
    }
    const float lo = relu.relu_lower_clip().value_or(0.0f);
    const float hi = relu.relu_upper_clip().value_or(std::numeric_limits<float>::max());
    // NaN fails both comparisons; above the upper clip the reference returns it, below
    // the lower the lower, so the clamp is theirs only while lo <= hi.
    if(!std::isfinite(lo) || !(hi >= lo))
    {
        return std::nullopt;
    }
    return std::pair<float, float>{lo, hi};
}

/// conv(x, w) -> yc (virtual), then ADD(yc, b) -> y, RELU_FWD(yc) -> y, or ADD(yc, b) -> ya
/// (virtual) ; RELU_FWD(ya) -> y, in any node order and either ADD operand order.
std::optional<aot::MatchedProblem> matchProblem(const MatchContext& context)
{
    const auto nodeCount = context.graph.nodeCount();
    if((nodeCount != 2 && nodeCount != 3) || !aot::servesDeviceAndGraph(context, nodeCount))
    {
        return std::nullopt;
    }
    const data_objects::ConvolutionFwdAttributes* conv = nullptr;
    const data_objects::PointwiseAttributes* add = nullptr;
    const data_objects::PointwiseAttributes* relu = nullptr;
    auto addCompute = data_objects::DataType::FLOAT;
    for(uint32_t i = 0; i < nodeCount; ++i)
    {
        const auto& node = context.graph.getNodeWrapper(i);
        if(node.attributes() == nullptr)
        {
            return std::nullopt;
        }
        // The convolution and the activation compute in fp32, as the kernel does; the ADD
        // in fp32 or the io dtype (checked below), as a graph that declares an
        // intermediate in the io dtype: the kernel adds in fp32 and rounds once, at
        // least as precisely as the graph's reference.
        const bool isAdd
            = node.attributesType() == data_objects::NodeAttributes::PointwiseAttributes
              && node.attributesAs<data_objects::PointwiseAttributes>().operation()
                     == data_objects::PointwiseMode::ADD;
        if(isAdd)
        {
            addCompute = node.computeDataType();
        }
        else if(node.computeDataType() != data_objects::DataType::FLOAT)
        {
            return std::nullopt;
        }
        if(node.attributesType() == data_objects::NodeAttributes::ConvolutionFwdAttributes
           && conv == nullptr)
        {
            conv = &node.attributesAs<data_objects::ConvolutionFwdAttributes>();
            continue;
        }
        if(node.attributesType() != data_objects::NodeAttributes::PointwiseAttributes)
        {
            return std::nullopt;
        }
        const auto& pointwise = node.attributesAs<data_objects::PointwiseAttributes>();
        if(pointwise.operation() == data_objects::PointwiseMode::ADD && add == nullptr)
        {
            add = &pointwise;
        }
        else if(pointwise.operation() == data_objects::PointwiseMode::RELU_FWD && relu == nullptr)
        {
            relu = &pointwise;
        }
        else
        {
            return std::nullopt;
        }
    }
    if(conv == nullptr || (add == nullptr && relu == nullptr))
    {
        return std::nullopt;
    }

    // Follow the chain from the convolution's output: through the ADD (one operand the
    // chain, the other the bias), then through the activation.
    const int64_t convOutUid = conv->y_tensor_uid();
    std::vector<int64_t> intermediates{convOutUid};
    std::optional<int64_t> biasUid;
    int64_t chainUid = convOutUid;
    if(add != nullptr)
    {
        if(!add->in_1_tensor_uid().has_value() || add->in_2_tensor_uid().has_value()
           || add->axis_tensor_uid().has_value())
        {
            return std::nullopt;
        }
        const int64_t in0 = add->in_0_tensor_uid();
        const int64_t in1 = *add->in_1_tensor_uid();
        if((in0 == chainUid) == (in1 == chainUid))
        {
            return std::nullopt;
        }
        biasUid = in0 == chainUid ? in1 : in0;
        chainUid = add->out_0_tensor_uid();
    }
    std::pair<float, float> clamp{-std::numeric_limits<float>::infinity(),
                                  std::numeric_limits<float>::infinity()};
    if(relu != nullptr)
    {
        const auto reluBounds = reluClamp(*relu, chainUid);
        if(!reluBounds)
        {
            return std::nullopt;
        }
        clamp = *reluBounds;
        if(add != nullptr)
        {
            intermediates.push_back(chainUid);
        }
        chainUid = relu->out_0_tensor_uid();
    }
    const int64_t yUid = chainUid;
    for(const int64_t inner : intermediates)
    {
        if(inner == yUid || inner == conv->x_tensor_uid() || inner == conv->w_tensor_uid()
           || (biasUid && inner == *biasUid))
        {
            return std::nullopt;
        }
    }
    if(biasUid
       && (*biasUid == conv->x_tensor_uid() || *biasUid == conv->w_tensor_uid()
           || *biasUid == yUid))
    {
        return std::nullopt;
    }
    if(intermediates.size() == 2 && intermediates[0] == intermediates[1])
    {
        return std::nullopt;
    }

    // The convolution with the last node's output as its stored output: x, w and y as
    // the unfused engine requires them.
    auto matched = aot::matchConvolution(context, *conv, yUid, biasUid);
    if(!matched)
    {
        return std::nullopt;
    }
    // The intermediates only feed the next node and are never stored.
    const auto* y = aot::findTensor(context, yUid);
    for(const int64_t inner : intermediates)
    {
        if(!isFusedIntermediate(aot::findTensor(context, inner), *y, matched->dtype))
        {
            return std::nullopt;
        }
    }
    if(biasUid
       && (!isChannelBias(aot::findTensor(context, *biasUid), matched->problem.k, matched->dtype)
           || (addCompute != data_objects::DataType::FLOAT && addCompute != matched->dtype)))
    {
        return std::nullopt;
    }
    matched->binding.biasTail = true;
    matched->binding.actLo = clamp.first;
    matched->binding.actHi = clamp.second;
    return matched;
}

const aot::ConvFwdAotEngine& engine()
{
    static const aot::ConvFwdAotEngine s_engine{"gfx950_conv_fwd_bias",
                                                "gfx950_conv_fwd_bias.x.uid",
                                                "gfx950_conv_fwd_bias.w.uid",
                                                "gfx950_conv_fwd_bias.y.uid",
                                                "gfx950_conv_fwd_bias.b.uid",
                                                "_gfx950_conv_fwd_bias.problem",
                                                &matchProblem};
    return s_engine;
}

std::optional<BoundTokens> graphMatches(const MatchContext& context)
{
    return aot::graphMatches(engine(), context);
}

/// Every kernel of this engine carries the bias epilogue (`bias` = 1): the shared
/// admission refuses any other, as the unfused engine refuses these.
bool kernelMatches(const MatchContext& context,
                   const BoundTokens& bound,
                   const KernelDefinition& kernel)
{
    return aot::aotKernelMatches(engine(), context, bound, kernel);
}

/// The unfused engine's deterministic fallback order: the bias add and the clamp do not
/// change which instance runs the convolution best.
double score(const MatchContext& context, const BoundTokens& bound, const KernelDefinition& kernel)
{
    return aot::aotScore(engine(), context, bound, kernel);
}

std::vector<bool> candidateFilter(const MatchContext& context,
                                  const BoundTokens& bound,
                                  const std::vector<const KernelDefinition*>& candidates)
{
    return aot::aotCandidateFilter(engine(), context, bound, candidates);
}

const compilation::KpackKernelLoader& kpackLoader()
{
    static const compilation::KpackKernelLoader s_loader(gfx950ConvFwdBiasAotKpackModuleCache());
    return s_loader;
}

const IKernelDispatchHandler<Handle>& dispatchHandler()
{
    static const auto s_handler = aot::makeDispatchHandler(engine(), kpackLoader());
    return *s_handler;
}

/// The handler of the split-C packs: the same admission, two launches per kernel, the
/// fold adding the bias.
const IKernelDispatchHandler<Handle>& splitCDispatchHandler()
{
    static const auto s_handler = aot::makeDispatchHandler(
        engine(), kpackLoader(), {aot::SPLIT_C_CONV_LAUNCH, aot::SPLIT_C_REDUCE_LAUNCH});
    return *s_handler;
}

} // namespace

compilation::KpackModuleCache& gfx950ConvFwdBiasAotKpackModuleCache()
{
    static compilation::KpackModuleCache s_moduleCache;
    return s_moduleCache;
}

void registerGfx950ConvFwdBiasAotSymbols(SymbolScope<Handle>& scope)
{
    scope.add(std::string(GRAPH_MATCHER_SYMBOL), &graphMatches);
    scope.add(std::string(KERNEL_MATCHER_SYMBOL), &kernelMatches);
    scope.add(std::string(KERNEL_MATCHER_SYMBOL), &candidateFilter);
    scope.add(std::string(KERNEL_MATCHER_SYMBOL), &aot::aotPrepare);
    scope.add(std::string(SCORE_SYMBOL), &score);
    scope.add(std::string(DISPATCH_SYMBOL), &dispatchHandler());
    scope.add(std::string(SPLIT_C_DISPATCH_SYMBOL), &splitCDispatchHandler());
}

void resetGfx950ConvFwdBiasAotModuleCache()
{
    gfx950ConvFwdBiasAotKpackModuleCache().clear();
}

} // namespace hip_kernel_provider::kernel_ingestor_engine

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
