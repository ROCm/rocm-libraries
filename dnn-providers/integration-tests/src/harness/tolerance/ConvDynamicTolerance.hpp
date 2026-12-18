// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include <hipdnn_data_sdk/types.hpp>
#include <hipdnn_data_sdk/utilities/Tensor.hpp>
#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/GraphWrapper.hpp>
#include <hipdnn_flatbuffers_sdk/utilities/FlatbufferUtils.hpp>
#include <hipdnn_frontend/Types.hpp>
#include <hipdnn_test_sdk/utilities/DynamicTolerancesConv.hpp>

#include "harness/input-init/FillRecipe.hpp"

// The dynamic tolerance for convolution outputs (forward, backward data and backward weights)
// stored as half, bfloat16 or float.
//
// The fixed per-op defaults (TestTolerances.hpp conv::getToleranceFwd/Bwd/Wrw, one value for both
// atol and rtol) do not scale with the problem: for half and bfloat16 they are far looser than the
// output's own rounding at small reductions and unrelated to the error at large ones, and for
// float far tighter than the order of a float summation needs from a reduction length of a few
// hundred on. This computes the tolerance from the graph and the input statistics instead. The
// model and its calibration are in docs/tolerances.md.
//
// It applies to a graph whose convolution accumulates in float and whose pointwise nodes and
// intermediates (the tensors one node writes and another reads, virtual or not) are half,
// bfloat16, float or double: the roundings to half or bfloat16 between the convolution and the
// output are rounding points that widen atol (ALMIOPEN-3239). A graph with a type the model does
// not know keeps the per-op default. A convolution output is graded with the allowance of the
// SDK for its direction and type, or with the coefficients the engine's TOML sets for them
// ([conv_fwd_tolerance], [conv_dgrad_tolerance], [conv_wrw_tolerance]).

namespace hipdnn_integration_tests::tolerance
{

/// The statistics of an input the tolerance needs.
struct InputMoments
{
    double meanSquare = 0.0;
    double maxAbs = 0.0;
    /// Every element holds one value: a FIXED fill recipe, or a value baked into the graph.
    bool constant = false;
};

/// Moments of one graph input by UID; nullopt when the UID is not an input held here or its
/// element type is not modeled. Asked only for non-virtual graph inputs that carry no baked
/// value: a baked value is read from the graph, not from here.
using InputMomentsLookup = std::function<std::optional<InputMoments>(int64_t uid)>;

/// Moments of a tensor filled from a recipe, without reading it: E[x^2] of a uniform draw on
/// [lo, hi] is (lo^2 + lo*hi + hi^2) / 3, and of a value list the mean square of the list (the
/// list repeats over the elements). The fill rounds each draw to the element type, which
/// changes the mean square by far less than the tolerance's margin.
inline InputMoments recipeMoments(const FillRecipe& recipe)
{
    const auto maxAbs = static_cast<double>(recipe.maxMagnitude());
    if(recipe.kind == FillRecipe::Kind::FIXED)
    {
        const auto v = static_cast<double>(recipe.value);
        return {v * v, maxAbs, true};
    }
    if(recipe.kind == FillRecipe::Kind::VALUES && recipe.list != nullptr)
    {
        const auto meanSquare = std::visit(
            [](const auto& numbers) {
                double sum = 0.0;
                for(const auto number : numbers)
                {
                    const auto v = static_cast<double>(number);
                    sum += v * v;
                }
                return sum / static_cast<double>(numbers.size());
            },
            *recipe.list);
        return {meanSquare, maxAbs};
    }
    const auto lo = static_cast<double>(recipe.lo);
    const auto hi = static_cast<double>(recipe.hi);
    return {(lo * lo + lo * hi + hi * hi) / 3.0, maxAbs};
}

/// Moments of a tensor whose value is baked into the graph (a constant scalar, the way the
/// bundle generator emits a constant scale): the engine and the reference both read that value,
/// whatever the fill recipe says. nullopt when the tensor bakes no value, or one that is not a
/// finite number of the tensor's own type.
inline std::optional<InputMoments>
    bakedMoments(const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& attrs)
{
    if(attrs.value_type() == hipdnn_flatbuffers_sdk::data_objects::TensorValue::NONE)
    {
        return std::nullopt;
    }
    double v = 0.0;
    try
    {
        v = hipdnn_flatbuffers_sdk::utilities::extractDoubleFromTensorValue(&attrs, "baked value");
    }
    catch(const std::exception&)
    {
        return std::nullopt;
    }
    if(!std::isfinite(v))
    {
        return std::nullopt;
    }
    return InputMoments{v * v, std::abs(v), true};
}

namespace detail
{

struct ElementSums
{
    double sumOfSquares = 0.0;
    double maxAbs = 0.0;
    uint64_t count = 0;
};

template <typename T>
void accumulateElements(hipdnn_data_sdk::utilities::ITensor& tensor, ElementSums& sums)
{
    const auto add = [&](double v) {
        sums.sumOfSquares += v * v;
        sums.maxAbs = std::max(sums.maxAbs, std::abs(v));
        ++sums.count;
    };
    if(tensor.isPacked() && !tensor.raggedIterationInfo().has_value())
    {
        // Every element exactly once, in some order: a linear walk of the buffer suffices
        // and is far cheaper than the index-tracking iterator.
        const auto* data = static_cast<const T*>(tensor.rawHostData());
        const auto n = tensor.elementCount();
        for(size_t i = 0; i < n; ++i)
        {
            add(static_cast<double>(data[i]));
        }
        return;
    }
    for(auto it = tensor.begin(); it != tensor.end(); ++it)
    {
        add(static_cast<double>(*static_cast<const T*>(*it)));
    }
}

} // namespace detail

/// Moments of a tensor read on the host: for inputs that came from data (golden blobs) rather
/// than from a fill recipe. nullopt for element types the model does not cover, an empty tensor,
/// and data holding a NaN or an infinity (no finite statistic describes it).
inline std::optional<InputMoments>
    hostMoments(hipdnn_data_sdk::utilities::ITensor& tensor,
                hipdnn_flatbuffers_sdk::data_objects::DataType dataType)
{
    using hipdnn_flatbuffers_sdk::data_objects::DataType;
    detail::ElementSums sums;
    switch(dataType)
    {
    case DataType::FLOAT:
        detail::accumulateElements<float>(tensor, sums);
        break;
    case DataType::HALF:
        detail::accumulateElements<hipdnn_data_sdk::types::half>(tensor, sums);
        break;
    case DataType::BFLOAT16:
        detail::accumulateElements<hipdnn_data_sdk::types::bfloat16>(tensor, sums);
        break;
    case DataType::DOUBLE:
        detail::accumulateElements<double>(tensor, sums);
        break;
    default:
        return std::nullopt;
    }
    if(sums.count == 0 || !std::isfinite(sums.sumOfSquares) || !std::isfinite(sums.maxAbs))
    {
        return std::nullopt;
    }
    const auto n = static_cast<double>(sums.count);
    return InputMoments{sums.sumOfSquares / n, sums.maxAbs};
}

namespace detail
{

/// Machine epsilon of an element type the model can round to; nullopt for any other, an unset
/// type included.
inline std::optional<double> epsilonOf(hipdnn_flatbuffers_sdk::data_objects::DataType type)
{
    using hipdnn_flatbuffers_sdk::data_objects::DataType;
    switch(type)
    {
    case DataType::FLOAT:
        return static_cast<double>(std::numeric_limits<float>::epsilon());
    case DataType::DOUBLE:
        return std::numeric_limits<double>::epsilon();
    case DataType::HALF:
        return static_cast<double>(std::numeric_limits<hipdnn_data_sdk::types::half>::epsilon());
    case DataType::BFLOAT16:
        return static_cast<double>(
            std::numeric_limits<hipdnn_data_sdk::types::bfloat16>::epsilon());
    default:
        return std::nullopt;
    }
}

/// An element type with fewer bits than float: a value stored or computed in it is rounded.
inline bool isNarrowerThanFloat(hipdnn_flatbuffers_sdk::data_objects::DataType type)
{
    using hipdnn_flatbuffers_sdk::data_objects::DataType;
    return type == DataType::HALF || type == DataType::BFLOAT16;
}

/// The tensors a pointwise node reads, in_0 first; unset operands stay empty.
inline std::array<std::optional<int64_t>, 3>
    operandsOf(const hipdnn_flatbuffers_sdk::data_objects::PointwiseAttributes& pointwise)
{
    std::array<std::optional<int64_t>, 3> operands;
    operands[0] = pointwise.in_0_tensor_uid();
    operands[1] = pointwise.in_1_tensor_uid();
    operands[2] = pointwise.in_2_tensor_uid();
    return operands;
}

/// Whether the model takes the pointwise node to change an error in an operand by at most its
/// slope, about 1: ADD, SUBTRACT, BINARY_SELECT (which passes one operand on), IDENTITY, the
/// activations the conv test-plan bundles use (RELU_FWD, SIGMOID_FWD, TANH_FWD, SOFTPLUS_FWD,
/// ELU_FWD, SWISH_FWD, GELU_FWD, GELU_APPROX_TANH_FWD), RELU_BWD, SIGMOID_BWD and TANH_BWD behind a
/// dgrad (which multiply the gradient by the activation's derivative at the forward input: at most
/// 1) and MUL, whose scale the walk reads. The other backward activations (SOFTPLUS_BWD, ELU_BWD,
/// SWISH_BWD, GELU_BWD, GELU_APPROX_TANH_BWD) are not modeled: no output of them was calibrated
/// (the GPU reference lacks them; the CPU reference has them), so a graph with one keeps the
/// per-op default, whatever the convolution's direction. Every other mode (DIV, RECIPROCAL,
/// SQRT, ...) has no slope this model knows, and so has a parameter that steepens one of the
/// above: a leaky relu with a slope above 1 and a forward elu with an alpha above 1.
inline bool
    hasModeledSlope(const hipdnn_flatbuffers_sdk::data_objects::PointwiseAttributes& pointwise)
{
    using hipdnn_flatbuffers_sdk::data_objects::PointwiseMode;
    switch(pointwise.operation())
    {
    case PointwiseMode::ADD:
    case PointwiseMode::SUB:
    case PointwiseMode::MUL:
    case PointwiseMode::BINARY_SELECT:
    case PointwiseMode::IDENTITY:
    case PointwiseMode::SIGMOID_FWD:
    case PointwiseMode::TANH_FWD:
    case PointwiseMode::SOFTPLUS_FWD:
    case PointwiseMode::SWISH_FWD:
    case PointwiseMode::GELU_FWD:
    case PointwiseMode::GELU_APPROX_TANH_FWD:
    case PointwiseMode::SIGMOID_BWD:
    case PointwiseMode::TANH_BWD:
        return true;
    case PointwiseMode::RELU_FWD:
    case PointwiseMode::RELU_BWD:
        return !pointwise.relu_lower_clip_slope().has_value()
               || std::abs(*pointwise.relu_lower_clip_slope()) <= 1.0f;
    case PointwiseMode::ELU_FWD:
        return !pointwise.elu_alpha().has_value() || std::abs(*pointwise.elu_alpha()) <= 1.0f;
    default:
        return false;
    }
}

/// Whether the mode is the backward form of an activation the model prices: it multiplies a
/// gradient (in_0) by the activation's derivative at the forward input (in_1). The model prices
/// it only behind a ConvolutionBwd, whose result is that gradient. Only RELU_BWD, SIGMOID_BWD and
/// TANH_BWD are priced; see hasModeledSlope().
inline bool isBackwardActivation(hipdnn_flatbuffers_sdk::data_objects::PointwiseMode mode)
{
    using hipdnn_flatbuffers_sdk::data_objects::PointwiseMode;
    switch(mode)
    {
    case PointwiseMode::RELU_BWD:
    case PointwiseMode::SIGMOID_BWD:
    case PointwiseMode::TANH_BWD:
        return true;
    default:
        return false;
    }
}

/// The convolution node of a graph, whichever its direction. `first` and `second` are the two
/// tensors whose products it sums: x and w forward, dy and w for dgrad, x and dy for wrw.
struct ConvNode
{
    hipdnn_flatbuffers_sdk::data_objects::NodeAttributes type
        = hipdnn_flatbuffers_sdk::data_objects::NodeAttributes::NONE;
    int64_t first = 0;
    int64_t second = 0;
    int64_t result = 0;
    const flatbuffers::Vector<int64_t>* stride = nullptr;
    const flatbuffers::Vector<int64_t>* dilation = nullptr;
};

inline std::optional<ConvNode> convNodeOf(const hipdnn_flatbuffers_sdk::data_objects::Node& node)
{
    namespace data = hipdnn_flatbuffers_sdk::data_objects;
    switch(node.attributes_type())
    {
    case data::NodeAttributes::ConvolutionFwdAttributes:
    {
        const auto* a = node.attributes_as_ConvolutionFwdAttributes();
        return ConvNode{node.attributes_type(),
                        a->x_tensor_uid(),
                        a->w_tensor_uid(),
                        a->y_tensor_uid(),
                        a->stride(),
                        a->dilation()};
    }
    case data::NodeAttributes::ConvolutionBwdAttributes:
    {
        const auto* a = node.attributes_as_ConvolutionBwdAttributes();
        return ConvNode{node.attributes_type(),
                        a->dy_tensor_uid(),
                        a->w_tensor_uid(),
                        a->dx_tensor_uid(),
                        a->stride(),
                        a->dilation()};
    }
    case data::NodeAttributes::ConvolutionWrwAttributes:
    {
        const auto* a = node.attributes_as_ConvolutionWrwAttributes();
        return ConvNode{node.attributes_type(),
                        a->x_tensor_uid(),
                        a->dy_tensor_uid(),
                        a->dw_tensor_uid(),
                        a->stride(),
                        a->dilation()};
    }
    default:
        return std::nullopt;
    }
}

/// The dims of a tensor of the graph with at least two of them, none negative; nullopt otherwise.
inline std::optional<std::vector<int64_t>>
    convDims(const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper& wrapper, int64_t uid)
{
    const auto& attrs = wrapper.getTensorMap();
    const auto it = attrs.find(uid);
    if(it == attrs.end() || it->second->dims() == nullptr || it->second->dims()->size() < 2)
    {
        return std::nullopt;
    }
    std::vector<int64_t> dims(it->second->dims()->begin(), it->second->dims()->end());
    if(std::any_of(dims.begin(), dims.end(), [](int64_t extent) { return extent < 0; }))
    {
        return std::nullopt;
    }
    return dims;
}

/// K of the convolution: the products summed per output element. nullopt when the tensors or
/// the parameters do not describe a convolution the count is defined for, or K is 0.
inline std::optional<uint64_t> convAccumulationLength(
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper& wrapper, const ConvNode& conv)
{
    namespace data = hipdnn_flatbuffers_sdk::data_objects;
    namespace sdk = hipdnn_test_sdk::utilities::conv;
    uint64_t k = 0;
    if(conv.type == data::NodeAttributes::ConvolutionFwdAttributes)
    {
        const auto wDims = convDims(wrapper, conv.second);
        if(!wDims)
        {
            return std::nullopt;
        }
        k = sdk::convFpropAccumulationLength(*wDims);
    }
    else if(conv.type == data::NodeAttributes::ConvolutionBwdAttributes)
    {
        const auto wDims = convDims(wrapper, conv.second);
        const auto dxDims = convDims(wrapper, conv.result);
        if(!wDims || !dxDims || conv.stride == nullptr || conv.dilation == nullptr)
        {
            return std::nullopt;
        }
        const std::vector<int64_t> stride(conv.stride->begin(), conv.stride->end());
        const std::vector<int64_t> dilation(conv.dilation->begin(), conv.dilation->end());
        const int64_t channelsPerGroup = (*wDims)[1];
        const auto atLeastOne = [](int64_t v) { return v >= 1; };
        if(channelsPerGroup < 1 || (*dxDims)[1] % channelsPerGroup != 0
           || stride.size() + 2 != wDims->size() || dilation.size() + 2 != wDims->size()
           || !std::all_of(stride.begin(), stride.end(), atLeastOne)
           || !std::all_of(dilation.begin(), dilation.end(), atLeastOne))
        {
            return std::nullopt;
        }
        const int64_t groups = (*dxDims)[1] / channelsPerGroup;
        if(groups < 1 || (*wDims)[0] % groups != 0)
        {
            return std::nullopt;
        }
        k = sdk::convDgradAccumulationLength(*wDims, groups, stride, dilation);
    }
    else
    {
        const auto dyDims = convDims(wrapper, conv.second);
        if(!dyDims)
        {
            return std::nullopt;
        }
        k = sdk::convWrwAccumulationLength(*dyDims);
    }
    if(k == 0)
    {
        return std::nullopt;
    }
    return k;
}

} // namespace detail

/// The error scale of the one convolution of a graph, by direction: forward, backward data
/// (dgrad) or backward weights (wrw).
using ConvErrorScale = std::variant<hipdnn_test_sdk::utilities::conv::ConvFpropErrorScale,
                                    hipdnn_test_sdk::utilities::conv::ConvDgradErrorScale,
                                    hipdnn_test_sdk::utilities::conv::ConvWrwErrorScale>;

/// The error scale of one output of a graph with exactly one convolution node (ConvolutionFwd,
/// ConvolutionBwd or ConvolutionWrw) that accumulates in float, whose two operands (x and w
/// forward, dy and w for dgrad, x and dy for wrw) are graph inputs (not virtual, not produced by
/// another node), and that has nothing else but pointwise nodes. For dgrad, dx's channels must be
/// a multiple of the weight's, the group count that gives must divide the weight's output
/// channels, and stride and dilation need one entry of at least 1 per filter dimension.
/// `outputUid` is the output that is graded: the convolution's result or the result of a
/// pointwise node. Another output of the graph has its own scale, and what lies on its path only
/// is not part of this one.
///
/// outputScale is the factor by which the output carries the convolution's result. A multiply
/// whose one operand carries it and the other is a graph input multiplies the factor by that
/// input's max |v|; an add, a subtract and every other mode with several operands add the factors
/// (two paths from the convolution carry the same error, so they add: ADD(MUL(y, 0.5), y) is
/// 1.5 y); a mode with one operand leaves the factor as it is. A multiply on the branch of
/// another output does not enter it. The modes that leave an error alone are the ones
/// detail::hasModeledSlope() lists, each assumed to change an error by at most its slope, about
/// 1: the activations of the conv test-plan bundles (relu with its clips, identity, sigmoid,
/// tanh, softplus, elu, swish, both gelus, at the bundles' parameters, and relu, sigmoid and tanh
/// backward behind a dgrad) have a slope of at most about 1.13. Any other mode, and a node that is neither
/// the convolution nor pointwise, leave the graph outside the model.
///
/// The roundings below float. The graph is walked from the convolution to its outputs, and every
/// place where a value is rounded to half or bfloat16 on the way to the graded output becomes a
/// RoundingPoint:
///  - a tensor one node writes and another reads, stored as half or bfloat16 (virtual or not),
///    other than the graded output itself, whose rounding to its own type is the model's rtol;
///  - an operand of a pointwise node whose compute type is half or bfloat16, when the operand
///    is stored as another type (the node converts it, and rounds);
///  - the result of such a node, when it is stored as another type than the node computes in,
///    whether or not a node reads it: a graph output that is one of these results is rounded
///    twice, and the first rounding is a point.
/// Any other result that no node reads is a graph output: its one rounding to its own type is the
/// model's rtol, not a point. A node that does not reach the graded output has no point here.
///
/// The last two kinds, a node's own conversions and result in its compute type, were first written
/// to cover a CPU reference that ignored the node's compute type (it added in double and rounded
/// once). The reference honours it since #15139, and re-measured against it the terms are still
/// needed: a one-step difference in the convolution's sum can flip the conversion of its result to
/// a half or bfloat16 compute type, and a later add can cancel the rest. The points at stored
/// tensors stay for the same reason.
///
/// The magnitude at a point is a root mean square of the zero-mean model (the means of the inputs
/// do not enter it). A value is modeled as a factor (the one above)
/// times the convolution's result plus a remainder that does not depend on it: a multiply
/// multiplies both by the scale's max |v|; an add, a subtract and every other mode with several
/// operands add the factors and the remainders' mean squares (independent inputs add in
/// quadrature); a mode with one operand leaves the value as it is. The slope from a point to the
/// graded output is the sum, over the paths between the two, of the product of the scales' max |v|
/// of the multiplies on the path (1 through every other mode). A tensor that two nodes read whose
/// results meet again, as ADD(MUL(y, s), y) does, so gets max|s| + 1 and not max|s|. The slope of
/// a multiply's scale operand is the magnitude of the convolution's result side.
///
/// A graph input's moments are those of its baked value when it bakes one, else the lookup's. A
/// moment that is not finite makes the inputs unavailable, whichever source it came from. The
/// moments of an input other than the convolution's operands and a multiply's scale are asked for
/// only when a rounding point needs the magnitude of a value that depends on it.
///
/// nullopt when the graph is outside the model: no or several convolutions, a convolution that
/// does not accumulate in float, a node that is neither the convolution nor pointwise, a pointwise
/// mode without a modeled slope, a backward activation in a graph whose convolution is not
/// backward data, a pointwise node computing in a type other than half, bfloat16,
/// float or double, an intermediate stored as another type than these (an unset type counts as
/// none of them), an operand of the convolution that is not a graph input, dims or parameters for
/// which K is not defined or is 0, a multiply that does not pair the convolution's result with one
/// graph input, an output that no node writes or that does not depend on the convolution, a
/// nonfinite magnitude, or inputs whose moments are not available. Also when both operands hold
/// one value (a FIXED fill recipe, or a value baked into the graph): every step of a sequential
/// sum then rounds the same way and the error grows as K, not as sqrt(K), which the model's form
/// does not describe; the per-op default grades that graph.
inline std::optional<ConvErrorScale>
    convErrorScale(const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper& wrapper,
                   const InputMomentsLookup& momentsFor,
                   int64_t outputUid)
{
    namespace data = hipdnn_flatbuffers_sdk::data_objects;
    namespace sdk = hipdnn_test_sdk::utilities::conv;
    using hipdnn_test_sdk::utilities::conv::RoundingPoint;

    std::optional<detail::ConvNode> conv;
    // The pointwise nodes, in the order the graph lists them.
    struct PointwiseNode
    {
        const data::PointwiseAttributes* attrs;
        data::DataType compute;
    };
    std::vector<PointwiseNode> pointwise;
    // Every tensor some node writes, as opposed to a graph input.
    std::set<int64_t> produced;
    // Every tensor some node reads.
    std::set<int64_t> consumed;
    bool backwardActivation = false;
    for(uint32_t i = 0; i < wrapper.nodeCount(); ++i)
    {
        const auto& node = wrapper.getNode(i);
        if(const auto found = detail::convNodeOf(node))
        {
            if(conv.has_value() || node.compute_data_type() != data::DataType::FLOAT)
            {
                return std::nullopt;
            }
            conv = found;
            produced.insert(conv->result);
            consumed.insert(conv->first);
            consumed.insert(conv->second);
        }
        else if(node.attributes_type() == data::NodeAttributes::PointwiseAttributes)
        {
            if(!detail::epsilonOf(node.compute_data_type()).has_value())
            {
                return std::nullopt;
            }
            const auto* attrs = node.attributes_as_PointwiseAttributes();
            if(!detail::hasModeledSlope(*attrs))
            {
                return std::nullopt;
            }
            backwardActivation
                = backwardActivation || detail::isBackwardActivation(attrs->operation());
            pointwise.push_back({attrs, node.compute_data_type()});
            produced.insert(attrs->out_0_tensor_uid());
            consumed.insert(attrs->in_0_tensor_uid());
            for(const auto operand : {attrs->in_1_tensor_uid(), attrs->in_2_tensor_uid()})
            {
                if(operand.has_value())
                {
                    consumed.insert(*operand);
                }
            }
        }
        else
        {
            return std::nullopt;
        }
    }
    if(!conv.has_value()
       || (backwardActivation && conv->type != data::NodeAttributes::ConvolutionBwdAttributes))
    {
        return std::nullopt;
    }

    const auto& attrs = wrapper.getTensorMap();
    const auto typeOf = [&](int64_t uid) -> std::optional<data::DataType> {
        const auto it = attrs.find(uid);
        if(it == attrs.end())
        {
            return std::nullopt;
        }
        return it->second->data_type();
    };
    // An intermediate, one node writes and another reads, is rounded to its own type, virtual or
    // not, and the model has to know that type. The graph's outputs, which no node reads, are
    // rounded once and are the model's.
    for(const auto uid : produced)
    {
        if(consumed.count(uid) == 0)
        {
            continue;
        }
        const auto type = typeOf(uid);
        if(!type.has_value() || !detail::epsilonOf(*type).has_value())
        {
            return std::nullopt;
        }
    }
    const auto accumulationLength = detail::convAccumulationLength(wrapper, *conv);
    if(!accumulationLength)
    {
        return std::nullopt;
    }
    // Worked in the fields of the forward scale; the variant of the direction is built from it at
    // the end.
    sdk::ConvFpropErrorScale scale;
    scale.accumulationLength = *accumulationLength;

    const auto graphInputMoments = [&](int64_t uid) -> std::optional<InputMoments> {
        const auto it = attrs.find(uid);
        if(it == attrs.end() || it->second->virtual_() || produced.count(uid) != 0)
        {
            return std::nullopt;
        }
        if(it->second->value_type() != data::TensorValue::NONE)
        {
            return bakedMoments(*it->second);
        }
        // A recipe's moments are taken as given, so one that is not finite (a fill of an
        // infinity) is stopped here, as hostMoments() and bakedMoments() stop theirs.
        const auto moments = momentsFor(uid);
        if(moments && !(std::isfinite(moments->meanSquare) && std::isfinite(moments->maxAbs)))
        {
            return std::nullopt;
        }
        return moments;
    };

    const auto xMoments = graphInputMoments(conv->first);
    const auto wMoments = graphInputMoments(conv->second);
    if(!xMoments || !wMoments)
    {
        return std::nullopt;
    }
    if(xMoments->constant && wMoments->constant)
    {
        return std::nullopt;
    }
    scale.inputMeanSquare = xMoments->meanSquare;
    scale.weightMeanSquare = wMoments->meanSquare;

    // The pointwise node that writes each tensor.
    std::map<int64_t, size_t> writer;
    for(size_t n = 0; n < pointwise.size(); ++n)
    {
        writer[pointwise[n].attrs->out_0_tensor_uid()] = n;
    }

    // What the walk learns of each pointwise node, by its index in `pointwise`.
    struct NodeInfo
    {
        // A multiply: the tensor that carries the convolution's result (possibly after other
        // pointwise nodes), the largest magnitude of the scale, and the operand slot of the scale.
        bool isScale = false;
        int64_t carried = 0;
        double scaleMax = 1.0;
        size_t scaleSlot = 0;
        // How much of an error in each operand reaches the node's result: the scale's largest
        // magnitude for the carried operand of a multiply, {1, 0, 0} for a backward activation
        // (only the gradient in_0 carries an error to the result), 1 otherwise. The scale operand
        // of a multiply is the exception: an error in the scale is multiplied by the size of
        // `carried`, which is worked out when a rounding point needs it.
        std::array<double, 3> gain = {1.0, 1.0, 1.0};
    };
    std::vector<NodeInfo> info(pointwise.size());
    // The pointwise nodes in dependency order.
    std::vector<size_t> walk;
    std::set<int64_t> written = {conv->result};
    std::vector<bool> walked(pointwise.size(), false);
    for(bool progressed = true; progressed;)
    {
        progressed = false;
        for(size_t n = 0; n < pointwise.size(); ++n)
        {
            if(walked[n])
            {
                continue;
            }
            const auto* pw = pointwise[n].attrs;
            const auto operands = detail::operandsOf(*pw);
            const bool ready = std::all_of(operands.begin(), operands.end(), [&](const auto& uid) {
                return !uid.has_value() || produced.count(*uid) == 0 || written.count(*uid) != 0;
            });
            if(!ready)
            {
                continue;
            }
            walked[n] = true;
            progressed = true;

            if(pw->operation() == data::PointwiseMode::MUL)
            {
                // One operand carries the convolution's result (possibly after other pointwise
                // nodes), the other is the scale; which of in_0 and in_1 is which does not matter.
                if(!pw->in_1_tensor_uid().has_value())
                {
                    return std::nullopt;
                }
                const int64_t first = pw->in_0_tensor_uid();
                const int64_t second = *pw->in_1_tensor_uid();
                const bool firstProduced = produced.count(first) != 0;
                if(firstProduced == (produced.count(second) != 0))
                {
                    return std::nullopt;
                }
                const int64_t scaleUid = firstProduced ? second : first;
                const auto moments = graphInputMoments(scaleUid);
                if(!moments)
                {
                    return std::nullopt;
                }
                auto& node = info[n];
                node.isScale = true;
                node.carried = firstProduced ? first : second;
                node.scaleMax = moments->maxAbs;
                node.scaleSlot = firstProduced ? 1 : 0;
                node.gain[firstProduced ? 0 : 1] = moments->maxAbs;
            }
            written.insert(pw->out_0_tensor_uid());
            walk.push_back(n);
        }
    }
    if(walk.size() != pointwise.size())
    {
        return std::nullopt;
    }

    // The factor by which each tensor carries the convolution's result, and which tensors depend
    // on it at all (a scale of 0 gives the factor 0 and still depends). No input is looked up.
    std::map<int64_t, double> factor = {{conv->result, 1.0}};
    std::set<int64_t> dependent = {conv->result};
    const auto factorOf = [&](int64_t uid) {
        const auto it = factor.find(uid);
        return it == factor.end() ? 0.0 : it->second;
    };
    for(const auto n : walk)
    {
        auto& node = info[n];
        double result = 0.0;
        bool depends = false;
        const auto* pw = pointwise[n].attrs;
        if(node.isScale)
        {
            result = factorOf(node.carried) * node.scaleMax;
            depends = dependent.count(node.carried) != 0;
        }
        else if(detail::isBackwardActivation(pw->operation()))
        {
            // The gradient (in_0) carries the convolution's result and the forward input (in_1)
            // does not; the other way round the result is not a slope of the convolution's.
            const auto forwardInput = pw->in_1_tensor_uid();
            if(dependent.count(pw->in_0_tensor_uid()) == 0
               || (forwardInput.has_value() && dependent.count(*forwardInput) != 0))
            {
                return std::nullopt;
            }
            node.gain = {1.0, 0.0, 0.0};
            result = factorOf(pw->in_0_tensor_uid());
            depends = true;
        }
        else
        {
            for(const auto& operand : detail::operandsOf(*pw))
            {
                if(operand.has_value())
                {
                    result += factorOf(*operand);
                    depends = depends || dependent.count(*operand) != 0;
                }
            }
        }
        const int64_t out = pointwise[n].attrs->out_0_tensor_uid();
        factor[out] = result;
        if(depends)
        {
            dependent.insert(out);
        }
    }
    if(dependent.count(outputUid) == 0)
    {
        return std::nullopt;
    }
    scale.outputScale = factorOf(outputUid);
    if(!std::isfinite(scale.outputScale))
    {
        return std::nullopt;
    }

    // The typical magnitude of the convolution's result for zero-mean inputs (the test SDK's
    // sigma0, before outputScale).
    const double sigma = std::sqrt(static_cast<double>(scale.accumulationLength)
                                   * scale.inputMeanSquare * scale.weightMeanSquare);
    // The typical magnitude of a tensor, from the statistics of the inputs it depends on; none
    // when one of them has none. A value is `factor` times the convolution's result plus a
    // remainder of mean square `independent`: a multiply multiplies the remainder by the square
    // of the scale's max |v|; a backward activation keeps its gradient's (it scales the gradient
    // by a derivative of at most about 1, and the forward input adds nothing); every other node
    // adds the remainders of its operands (independent inputs add in quadrature). Worked out when
    // a point asks for it, together with the remainders it depends on, so that no input is looked
    // up for nothing. The walk above is complete, so the graph has no cycle and this ends.
    std::map<int64_t, std::optional<double>> independent;
    const auto independentSquareOf = [&](int64_t target) -> std::optional<double> {
        std::vector<int64_t> pending = {target};
        while(!pending.empty())
        {
            const int64_t uid = pending.back();
            if(independent.count(uid) != 0)
            {
                pending.pop_back();
                continue;
            }
            if(uid == conv->result)
            {
                independent[uid] = 0.0;
                continue;
            }
            if(produced.count(uid) == 0)
            {
                const auto moments = graphInputMoments(uid);
                independent[uid]
                    = moments ? std::optional<double>(moments->meanSquare) : std::nullopt;
                continue;
            }
            const size_t n = writer.at(uid);
            const auto& node = info[n];
            std::vector<int64_t> reads;
            if(node.isScale)
            {
                reads.push_back(node.carried);
            }
            else if(detail::isBackwardActivation(pointwise[n].attrs->operation()))
            {
                reads.push_back(pointwise[n].attrs->in_0_tensor_uid());
            }
            else
            {
                for(const auto& operand : detail::operandsOf(*pointwise[n].attrs))
                {
                    if(operand.has_value())
                    {
                        reads.push_back(*operand);
                    }
                }
            }
            const size_t waiting = pending.size();
            for(const auto read : reads)
            {
                if(independent.count(read) == 0)
                {
                    pending.push_back(read);
                }
            }
            if(pending.size() != waiting)
            {
                continue;
            }
            std::optional<double> result = 0.0;
            for(const auto read : reads)
            {
                const auto& operand = independent.at(read);
                if(!operand.has_value())
                {
                    result.reset();
                    break;
                }
                *result += *operand;
            }
            if(result.has_value() && node.isScale)
            {
                *result *= node.scaleMax * node.scaleMax;
            }
            independent[uid] = result;
        }
        return independent.at(target);
    };
    const auto rootMeanSquare = [&](int64_t uid) -> std::optional<double> {
        const auto remainder = independentSquareOf(uid);
        if(!remainder.has_value())
        {
            return std::nullopt;
        }
        const double carried = factorOf(uid) == 0.0 ? 0.0 : factorOf(uid) * sigma;
        return std::sqrt(carried * carried + *remainder);
    };

    // How much of an error in operand k of a node reaches its result.
    const auto gainOf = [&](size_t n, size_t k) -> std::optional<double> {
        const auto& node = info[n];
        if(node.isScale && k == node.scaleSlot)
        {
            return rootMeanSquare(node.carried);
        }
        return node.gain[k];
    };

    // The slope from each tensor to the graded output: 1 at the output itself, and for any other
    // tensor the sum, over the nodes that read it (a node that reads it twice counts twice), of
    // the slope of the node's result times the node's gain. The slopes of paths that meet again
    // add. A tensor with no path to the output has none.
    std::map<int64_t, double> slope = {{outputUid, 1.0}};
    for(auto it = walk.rbegin(); it != walk.rend(); ++it)
    {
        const auto* pw = pointwise[*it].attrs;
        const auto result = slope.find(pw->out_0_tensor_uid());
        if(result == slope.end())
        {
            continue;
        }
        const double fromResult = result->second;
        const auto operands = detail::operandsOf(*pw);
        for(size_t k = 0; k < operands.size(); ++k)
        {
            if(operands[k].has_value() && produced.count(*operands[k]) != 0)
            {
                slope[*operands[k]] += fromResult * info[*it].gain[k];
            }
        }
    }
    const auto slopeOf = [&](int64_t uid) {
        const auto it = slope.find(uid);
        return it == slope.end() ? 0.0 : it->second;
    };

    const auto addPoint = [&](data::DataType type, int64_t uid, double s) -> bool {
        const auto eps = detail::epsilonOf(type);
        const auto magnitude = rootMeanSquare(uid);
        if(!eps.has_value() || !magnitude.has_value())
        {
            return false;
        }
        if(!std::isfinite(*magnitude) || !std::isfinite(s))
        {
            return false;
        }
        scale.roundingPoints.push_back(RoundingPoint{*eps, *magnitude, s});
        return true;
    };

    for(const auto n : walk)
    {
        const auto& node = pointwise[n];
        if(!detail::isNarrowerThanFloat(node.compute))
        {
            continue;
        }
        const auto* pw = node.attrs;
        const double out = slopeOf(pw->out_0_tensor_uid());
        if(out == 0.0)
        {
            // The node does not reach the graded output: its roundings are another output's.
            continue;
        }
        const auto operands = detail::operandsOf(*pw);
        for(size_t k = 0; k < operands.size(); ++k)
        {
            if(!operands[k].has_value())
            {
                continue;
            }
            const auto type = typeOf(*operands[k]);
            if(!type.has_value() || !detail::epsilonOf(*type).has_value())
            {
                return std::nullopt;
            }
            if(*type == node.compute)
            {
                continue;
            }
            // The node converts this operand to its compute type, and rounds it.
            double operandSlope = 0.0;
            if(produced.count(*operands[k]) != 0)
            {
                operandSlope = slopeOf(*operands[k]);
            }
            else
            {
                const auto gain = gainOf(n, k);
                if(!gain.has_value())
                {
                    return std::nullopt;
                }
                operandSlope = out * *gain;
            }
            if(operandSlope == 0.0)
            {
                continue;
            }
            if(!addPoint(node.compute, *operands[k], operandSlope))
            {
                return std::nullopt;
            }
        }
        // The result is rounded to the compute type; storing it as another type rounds it again,
        // which the storage rule below counts for an intermediate.
        const auto outType = typeOf(pw->out_0_tensor_uid());
        if(outType.has_value() && detail::epsilonOf(*outType).has_value()
           && *outType != node.compute && !addPoint(node.compute, pw->out_0_tensor_uid(), out))
        {
            return std::nullopt;
        }
    }
    for(const auto uid : produced)
    {
        if(consumed.count(uid) == 0 || uid == outputUid)
        {
            continue;
        }
        const double toOutput = slopeOf(uid);
        if(toOutput == 0.0)
        {
            continue;
        }
        const auto type = *typeOf(uid);
        if(detail::isNarrowerThanFloat(type) && !addPoint(type, uid, toOutput))
        {
            return std::nullopt;
        }
    }
    switch(conv->type)
    {
    case data::NodeAttributes::ConvolutionFwdAttributes:
        return scale;
    case data::NodeAttributes::ConvolutionBwdAttributes:
    {
        sdk::ConvDgradErrorScale dgrad;
        dgrad.accumulationLength = scale.accumulationLength;
        dgrad.dyMeanSquare = scale.inputMeanSquare;
        dgrad.weightMeanSquare = scale.weightMeanSquare;
        dgrad.outputScale = scale.outputScale;
        dgrad.roundingPoints = std::move(scale.roundingPoints);
        return dgrad;
    }
    default:
    {
        sdk::ConvWrwErrorScale wrw;
        wrw.accumulationLength = scale.accumulationLength;
        wrw.inputMeanSquare = scale.inputMeanSquare;
        wrw.dyMeanSquare = scale.weightMeanSquare;
        wrw.outputScale = scale.outputScale;
        wrw.roundingPoints = std::move(scale.roundingPoints);
        return wrw;
    }
    }
}

/// Whether convOutputTolerance() models an output stored as this type: half, bfloat16 and
/// float. A caller asks before it pays for the statistics of the graph's inputs.
inline bool hasDynamicToleranceFor(hipdnn_flatbuffers_sdk::data_objects::DataType outputType)
{
    using hipdnn_flatbuffers_sdk::data_objects::DataType;
    return outputType == DataType::HALF || outputType == DataType::BFLOAT16
           || outputType == DataType::FLOAT;
}

/// The relative error of each product of a TF32-class float convolution, against the float
/// product. A TF32 multiply (xf32) rounds each float operand to 10 explicit mantissa bits (unit
/// roundoff 2^-11), so its product is off by up to about 2 * 2^-11 = 2^-10 of its magnitude; the
/// three-bf16 split (THREE_BF16_PRODUCT_ERROR, 3 * 2^-16 at most) stays well inside that. One bound
/// grades both, as cuDNN's one TENSOR_CORE note covers both. With REDUCED_PRECISION_PRODUCT_MARGIN
/// (4) the term's atol is 4 * 2^-10 * sigma; the gfx942 xf32 forward engine's worst elements need at
/// most 0.43 of the whole tolerance (tolerances.md).
inline constexpr double TF32_PRODUCT_ERROR = 0x1p-10;

/// The relative error of each product the engine forms beyond the float product, from the
/// numerical notes it states (ConvToleranceCoefficients::productRelativeError), with cuDNN's meaning:
/// on a float output, TENSOR_CORE says the engine multiplies on matrix units in reduced precision
/// (TF32 class: xf32 or the three-bf16 split), and DOWN_CONVERT_INPUTS that it converts its inputs
/// to a narrower type. Either gives TF32_PRODUCT_ERROR (DOWN_CONVERT_INPUTS shares the constant
/// until an engine with a single-part 16-bit conversion needs its own). No note gives 0: the engine
/// is graded as a float multiplier. A half or bfloat16 output's own rounding is coarser than the
/// products' error relative to it, so its tolerance does not change.
inline double productRelativeErrorFor(const std::vector<hipdnn_frontend::NumericalNote>& notes,
                                      hipdnn_flatbuffers_sdk::data_objects::DataType outputType)
{
    if(outputType != hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT)
    {
        return 0.0;
    }
    const auto states = [&](hipdnn_frontend::NumericalNote note) {
        return std::find(notes.begin(), notes.end(), note) != notes.end();
    };
    return states(hipdnn_frontend::NumericalNote::TENSOR_CORE)
                   || states(hipdnn_frontend::NumericalNote::DOWN_CONVERT_INPUTS)
               ? TF32_PRODUCT_ERROR
               : 0.0;
}

/// The growth of a Winograd form's error: the root mean square output error, over u * sigma, of
/// one rounding (relative, uniform within u) of every transformed filter and input value, for
/// independent zero-mean operands. With U = G g G^T, V = B^T d B and y = A^T (sum over the C
/// channels of U V) A, those roundings give an output error of variance
/// (2/3) u^2 C E[g^2] E[d^2] S_i S_j, S_i = sum_a A_ai^2 (sum_p G_ap^2) (sum_p B_pa^2), against
/// sigma^2 = C r^2 E[g^2] E[d^2]: sqrt(2/3) * max_i S_i / r. The transform matrices are the hip
/// kernel provider's Winograd engines' (tolerances.md).
inline double winogradGrowth(double maxS, double filterTaps)
{
    return std::sqrt(2.0 / 3.0) * maxS / filterTaps;
}

/// F(2,3): S = 5, r = 3. F(3,2), the stride-2 form on the 2x2 phase sub-filters: S = 4, r = 2.
/// F(4,3): S = 94 1/3, r = 3.
inline const double WINOGRAD_F23_GROWTH = winogradGrowth(5.0, 3.0);
inline const double WINOGRAD_F32_GROWTH = winogradGrowth(4.0, 2.0);
inline const double WINOGRAD_F43_GROWTH = winogradGrowth(283.0 / 3.0, 3.0);

/// The rounding inside the transforms: every float operation of the filter, input and output
/// transforms (the HIP original's and the port's operation order, contracted: a product by a constant
/// that feeds an add fuses into an FMA; scalings by powers of two are exact) rounds its value with
/// a relative error uniform within u32, and the error goes through the rest of the linear program to
/// the output. To first order that is exact: per output position, the variance is
/// sum over operations of (u32^2 / 3) E[value^2] gain^2, against sigma^2 = C r^2 E[g^2] E[d^2]; C cancels
/// (each channel's transforms round on their own, and the output transform's values are sums over the
/// C channels). These are the root-mean-square errors in u32 * sigma at the worst output position of
/// the tile (tolerances.md has the computation): F(2,3) 2.18, F(3,2) 2.24, F(4,3) 43.32 (where both
/// operands of an add are such products, the larger of fusing either; 44.84 uncontracted). F(4,3)'s
/// output transform takes coefficients up to 8 and cancels them back, so its rounding dominates the
/// Winograd error when a group has few channels (depthwise: one).
inline constexpr double WINOGRAD_TILE4_INTERNAL = 2.24;
inline constexpr double WINOGRAD_F43_INTERNAL = 43.32;

/// The multiple of the internal-rounding rms the term grants. The rounding errors scale with each
/// operation's value, not with sigma, so their tail is heavier than a Gaussian's: an emulation of the
/// contracted F(4,3) transforms over 1.6 million outputs (C = 1 and 4, uniform fill, two seeds) gives a
/// largest error of 8.8 times the rms, and the HIP original on the device 10.6 times (its worst element
/// at C = 1 on gfx90a, 458 u32 * sigma). 14 leaves a headroom of 1.3 over the device.
inline constexpr double WINOGRAD_INTERNAL_MARGIN = 14.0;
/// The transform growth (winogradGrowth) of the Winograd form an engine states: WINOGRAD with
/// WINOGRAD_TILE_4x4 (an input tile of 4: F(2,3) or F(3,2), the larger growth, F(3,2)'s) or with
/// WINOGRAD_TILE_6x6 (F(4,3)); WINOGRAD alone takes F(4,3)'s, the largest modeled. nullopt
/// without WINOGRAD, or with WINOGRAD_TILE_13x13, a form not modeled.
inline std::optional<double>
    winogradGrowthFor(const std::vector<hipdnn_frontend::NumericalNote>& notes)
{
    using hipdnn_frontend::NumericalNote;
    const auto states = [&](NumericalNote note) {
        return std::find(notes.begin(), notes.end(), note) != notes.end();
    };
    if(!states(NumericalNote::WINOGRAD) || states(NumericalNote::WINOGRAD_TILE_13x13))
    {
        return std::nullopt;
    }
    if(states(NumericalNote::WINOGRAD_TILE_4x4) && !states(NumericalNote::WINOGRAD_TILE_6x6))
    {
        return std::max(WINOGRAD_F23_GROWTH, WINOGRAD_F32_GROWTH);
    }
    return WINOGRAD_F43_GROWTH;
}

/// The output error over sigma, root mean square, of the transforms of an engine that states
/// WINOGRAD (ConvToleranceCoefficients::winogradError; the backward-data term): growth * (u_io +
/// sqrt(channels) * u32) + (WINOGRAD_INTERNAL_MARGIN / WINOGRAD_MARGIN) * internal * u32. The
/// transformed operands are rounded once to the I/O type (u_io its unit roundoff, u32 for float), the
/// transform-domain products are summed in float over the channels of a group (times the stride
/// phases: a stride-2 form sums 4 phase sub-filters), and every operation inside the transforms rounds
/// in float (internal: WINOGRAD_TILE4_INTERNAL or WINOGRAD_F43_INTERNAL by the tile, independent of
/// the channels; scaled so that WINOGRAD_MARGIN * w grants it WINOGRAD_INTERNAL_MARGIN).
/// 0 for an engine that does not state WINOGRAD, a form not modeled, an output type other than
/// half, bfloat16 or float, or no channel count.
inline double winogradErrorFor(const std::vector<hipdnn_frontend::NumericalNote>& notes,
                               hipdnn_flatbuffers_sdk::data_objects::DataType outputType,
                               std::optional<int64_t> channels)
{
    using hipdnn_flatbuffers_sdk::data_objects::DataType;
    const auto growth = winogradGrowthFor(notes);
    const auto eps = detail::epsilonOf(outputType);
    if(!growth.has_value() || !eps.has_value() || outputType == DataType::DOUBLE
       || !channels.has_value() || *channels <= 0)
    {
        return 0.0;
    }
    const double floatUnitRoundoff = std::ldexp(1.0, -24);
    const double ioUnitRoundoff = *eps / 2.0;
    const auto states = [&](hipdnn_frontend::NumericalNote note) {
        return std::find(notes.begin(), notes.end(), note) != notes.end();
    };
    // The form winogradGrowthFor took: a 4x4 tile alone, else F(4,3).
    const double internal = states(hipdnn_frontend::NumericalNote::WINOGRAD_TILE_4x4)
                                    && !states(hipdnn_frontend::NumericalNote::WINOGRAD_TILE_6x6)
                                ? WINOGRAD_TILE4_INTERNAL
                                : WINOGRAD_F43_INTERNAL;
    return *growth
               * (ioUnitRoundoff + std::sqrt(static_cast<double>(*channels)) * floatUnitRoundoff)
           + WINOGRAD_INTERNAL_MARGIN / hipdnn_test_sdk::utilities::conv::WINOGRAD_MARGIN * internal
                 * floatUnitRoundoff;
}

/// The channels a Winograd engine sums over in the transform domain for @p outputUid, times the
/// stride phases: for the y of the graph's convolution-forward node, its filter's input channels
/// (C/G); for the dx of a backward-data node, its filter's output channels over the groups (K/G);
/// each times the product of the strides. nullopt for any other output or a malformed filter.
inline std::optional<int64_t>
    winogradChannels(const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper& wrapper,
                     int64_t outputUid)
{
    namespace data = hipdnn_flatbuffers_sdk::data_objects;
    const auto dimsOf = [&](int64_t uid) -> std::vector<int64_t> {
        const auto& tensors = wrapper.getTensorMap();
        const auto it = tensors.find(uid);
        if(it == tensors.end() || it->second->dims() == nullptr)
        {
            return {};
        }
        return {it->second->dims()->begin(), it->second->dims()->end()};
    };
    const auto phases = [](const flatbuffers::Vector<int64_t>* stride) -> int64_t {
        int64_t product = 1;
        if(stride != nullptr)
        {
            for(const auto s : *stride)
            {
                product *= std::max<int64_t>(s, 1);
            }
        }
        return product;
    };
    for(uint32_t i = 0; i < wrapper.nodeCount(); ++i)
    {
        const auto& node = wrapper.getNode(i);
        if(node.attributes_type() == data::NodeAttributes::ConvolutionFwdAttributes)
        {
            // A forward graph's output is its convolution's y or a pointwise chain after it.
            const auto* conv = node.attributes_as_ConvolutionFwdAttributes();
            const auto w = dimsOf(conv->w_tensor_uid());
            if(w.size() < 3 || w[1] <= 0)
            {
                return std::nullopt;
            }
            return w[1] * phases(conv->stride());
        }
        if(node.attributes_type() == data::NodeAttributes::ConvolutionBwdAttributes)
        {
            const auto* conv = node.attributes_as_ConvolutionBwdAttributes();
            const auto w = dimsOf(conv->w_tensor_uid());
            const auto dx = dimsOf(conv->dx_tensor_uid());
            if(conv->dx_tensor_uid() != outputUid || w.size() < 3 || dx.size() != w.size()
               || w[1] <= 0 || dx[1] % w[1] != 0 || dx[1] == 0)
            {
                return std::nullopt;
            }
            return w[0] / (dx[1] / w[1]) * phases(conv->stride());
        }
    }
    return std::nullopt;
}

/// A backward-weights Winograd form F(3,r): dW = G^T [sum over the tiles of (A dy A^T) (B^T x B),
/// elementwise] G, with F(r,3)'s matrices (the transposition duality), an r x r dy tile and an
/// (r + 2) x (r + 2) transform tile. The growth is winogradGrowth's with the filter and output
/// transforms' roles swapped: S_i = sum_a G_ai^2 (sum_p A_ap^2) (sum_p B_pa^2) over the dW taps i,
/// against sigma^2 = tiles r^2 E[dy^2] E[x^2], over r dy taps. internal is the rounding inside the
/// x, dy and dW transforms and of the float GEMM result, root mean square at the worst tap in
/// u32 * sigma (an f32 emulation, every operation rounded; tolerances.md).
struct WinogradWrwForm
{
    int64_t dyTile;
    double growth;
    double internal;
};

/// The hip kernel provider's backward-weights matrices: F(3,2) S = 4 (growth 1.63, F(3,2)'s forward
/// growth), F(3,4) S = 307/9 (6.96), F(3,6) S = 7493/48 (21.2).
inline const WinogradWrwForm WINOGRAD_WRW_F32{2, winogradGrowth(4.0, 2.0), 2.01};
inline const WinogradWrwForm WINOGRAD_WRW_F34{4, winogradGrowth(307.0 / 9.0, 4.0), 10.75};
inline const WinogradWrwForm WINOGRAD_WRW_F36{6, winogradGrowth(7493.0 / 48.0, 6.0), 36.32};

/// The smallest and the largest backward-weights form of an engine that states WINOGRAD, by its
/// tile notes: WINOGRAD_TILE_4x4 F(3,2), WINOGRAD_TILE_6x6 F(3,4); WINOGRAD alone F(3,6), the
/// largest modeled (its 8x8 tile has no note). nullopt without WINOGRAD, or with
/// WINOGRAD_TILE_13x13, a form not modeled.
inline std::optional<std::pair<WinogradWrwForm, WinogradWrwForm>>
    winogradWrwFormsFor(const std::vector<hipdnn_frontend::NumericalNote>& notes)
{
    using hipdnn_frontend::NumericalNote;
    const auto states = [&](NumericalNote note) {
        return std::find(notes.begin(), notes.end(), note) != notes.end();
    };
    if(!states(NumericalNote::WINOGRAD) || states(NumericalNote::WINOGRAD_TILE_13x13))
    {
        return std::nullopt;
    }
    const bool tile4 = states(NumericalNote::WINOGRAD_TILE_4x4);
    const bool tile6 = states(NumericalNote::WINOGRAD_TILE_6x6);
    if(!tile4 && !tile6)
    {
        return std::make_pair(WINOGRAD_WRW_F36, WINOGRAD_WRW_F36);
    }
    return std::make_pair(tile4 ? WINOGRAD_WRW_F32 : WINOGRAD_WRW_F34,
                          tile6 ? WINOGRAD_WRW_F34 : WINOGRAD_WRW_F32);
}

/// The dy dims of the backward-weights node whose dw is @p outputUid; nullopt for any other output.
inline std::optional<std::vector<int64_t>>
    winogradWrwDy(const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper& wrapper,
                  int64_t outputUid)
{
    namespace data = hipdnn_flatbuffers_sdk::data_objects;
    for(uint32_t i = 0; i < wrapper.nodeCount(); ++i)
    {
        const auto& node = wrapper.getNode(i);
        if(node.attributes_type() != data::NodeAttributes::ConvolutionWrwAttributes)
        {
            continue;
        }
        const auto* conv = node.attributes_as_ConvolutionWrwAttributes();
        const auto& tensors = wrapper.getTensorMap();
        const auto it = tensors.find(conv->dy_tensor_uid());
        if(conv->dw_tensor_uid() != outputUid || it == tensors.end()
           || it->second->dims() == nullptr || it->second->dims()->size() < 3)
        {
            return std::nullopt;
        }
        return std::vector<int64_t>(it->second->dims()->begin(), it->second->dims()->end());
    }
    return std::nullopt;
}

/// The output error over sigma, root mean square, of a Winograd engine's backward weights
/// (ConvToleranceCoefficients::winogradError on a dw output). The transform-domain products are
/// summed in float over the tiles (N times the dy tiles of the spatial extents), so a form's term
/// is growth * (u_op + sqrt(tiles) * u32) + (WINOGRAD_INTERNAL_MARGIN / WINOGRAD_MARGIN) * internal
/// * u32, u_op the unit roundoff of its transformed operands. The term is the larger of the
/// smallest stated form on operands rounded to the I/O type and the largest on float operands: a
/// larger tile's growth (7.0 and 21.2) puts 16-bit operands outside every 16-bit band, so a
/// 16-bit graph runs the larger tiles on float operands. 0 for an engine that does not state
/// WINOGRAD, a form not modeled, an output type other than half, bfloat16 or float, or no dy.
inline double winogradWrwErrorFor(const std::vector<hipdnn_frontend::NumericalNote>& notes,
                                  hipdnn_flatbuffers_sdk::data_objects::DataType outputType,
                                  const std::optional<std::vector<int64_t>>& dy)
{
    using hipdnn_flatbuffers_sdk::data_objects::DataType;
    const auto forms = winogradWrwFormsFor(notes);
    const auto eps = detail::epsilonOf(outputType);
    if(!forms.has_value() || !eps.has_value() || outputType == DataType::DOUBLE || !dy.has_value()
       || (*dy)[0] <= 0)
    {
        return 0.0;
    }
    const double floatUnitRoundoff = std::ldexp(1.0, -24);
    const auto term = [&](const WinogradWrwForm& form, double operandUnitRoundoff) {
        auto tiles = static_cast<double>((*dy)[0]);
        for(size_t d = 2; d < dy->size(); ++d)
        {
            // Tiles along this axis: a whole-number ceiling division, then scaled in double.
            const auto axisTiles = ((*dy)[d] + form.dyTile - 1) / form.dyTile;
            tiles *= static_cast<double>(axisTiles);
        }
        return form.growth * (operandUnitRoundoff + std::sqrt(tiles) * floatUnitRoundoff)
               + WINOGRAD_INTERNAL_MARGIN / hipdnn_test_sdk::utilities::conv::WINOGRAD_MARGIN
                     * form.internal * floatUnitRoundoff;
    };
    return std::max(term(forms->first, *eps / 2.0), term(forms->second, floatUnitRoundoff));
}

/// The FFT error model of the FFT convolution engines (the HIP original's, which their tree and
/// provider tests grade with): an output of an FFT convolution is off by up to
/// FFT_ERROR_COEFFICIENT * log2(N) * u32 * max|ref|, N the points of one transform, u32 the unit
/// roundoff of float (the transforms are in float). The error is absolute: it scales with the
/// transform's magnitude, so an output that cancels to about 0 carries it whole.
inline constexpr double FFT_ERROR_COEFFICIENT = 8.0;

/// The most points a transform of the FFT engines takes along one axis (larger planes are tiled).
inline constexpr int64_t FFT_MAX_AXIS_POINTS = 64;

/// The FFT term over max|ref| of an engine that states NumericalNote::FFT:
/// FFT_ERROR_COEFFICIENT * log2(N) * u32, N the product over the spatial axes of
/// FFT_MAX_AXIS_POINTS, or 1 along an axis whose padded extent is 1 (a 1-D transform), at least 2.
/// The axes are those of the tensor the transform reads: x for forward and backward weights, dy
/// for backward data. 0 for an engine that does not state FFT or a graph with no convolution.
inline double fftErrorFor(const std::vector<hipdnn_frontend::NumericalNote>& notes,
                          const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper& wrapper)
{
    namespace data = hipdnn_flatbuffers_sdk::data_objects;
    if(std::find(notes.begin(), notes.end(), hipdnn_frontend::NumericalNote::FFT) == notes.end())
    {
        return 0.0;
    }
    const auto dimsOf = [&](int64_t uid) -> std::vector<int64_t> {
        const auto& tensors = wrapper.getTensorMap();
        const auto it = tensors.find(uid);
        if(it == tensors.end() || it->second->dims() == nullptr)
        {
            return {};
        }
        return {it->second->dims()->begin(), it->second->dims()->end()};
    };
    const auto points = [&](int64_t uid,
                            const flatbuffers::Vector<int64_t>* pre,
                            const flatbuffers::Vector<int64_t>* post) -> std::optional<double> {
        const auto dims = dimsOf(uid);
        if(dims.size() < 3)
        {
            return std::nullopt;
        }
        double n = 1.0;
        for(size_t axis = 2; axis < dims.size(); ++axis)
        {
            const size_t i = axis - 2;
            int64_t extent = dims[axis];
            extent += pre != nullptr && i < pre->size() ? pre->Get(static_cast<uint32_t>(i)) : 0;
            extent += post != nullptr && i < post->size() ? post->Get(static_cast<uint32_t>(i)) : 0;
            n *= extent > 1 ? static_cast<double>(FFT_MAX_AXIS_POINTS) : 1.0;
        }
        return std::max(n, 2.0);
    };
    std::optional<double> n;
    for(uint32_t i = 0; i < wrapper.nodeCount() && !n.has_value(); ++i)
    {
        const auto& node = wrapper.getNode(i);
        switch(node.attributes_type())
        {
        case data::NodeAttributes::ConvolutionFwdAttributes:
        {
            const auto* conv = node.attributes_as_ConvolutionFwdAttributes();
            n = points(conv->x_tensor_uid(), conv->pre_padding(), conv->post_padding());
            break;
        }
        case data::NodeAttributes::ConvolutionBwdAttributes:
        {
            const auto* conv = node.attributes_as_ConvolutionBwdAttributes();
            n = points(conv->dy_tensor_uid(), nullptr, nullptr);
            break;
        }
        case data::NodeAttributes::ConvolutionWrwAttributes:
        {
            const auto* conv = node.attributes_as_ConvolutionWrwAttributes();
            n = points(conv->x_tensor_uid(), conv->pre_padding(), conv->post_padding());
            break;
        }
        default:
            break;
        }
    }
    if(!n.has_value())
    {
        return 0.0;
    }
    return FFT_ERROR_COEFFICIENT * std::log2(*n) * std::ldexp(1.0, -24);
}

/// The terms an engine's numerical notes add to the tolerance of one output: each note whose
/// algorithm errs beyond a direct float convolution is a class with its own term. Every term is 0
/// for an engine that states none of them, so its tolerance is unchanged bit for bit.
struct NoteTerms
{
    /// TENSOR_CORE or DOWN_CONVERT_INPUTS on a float output (productRelativeErrorFor): per
    /// product, on sigma.
    double productRelativeError = 0.0;
    /// WINOGRAD on a forward or backward-data output (winogradErrorFor) or a backward-weights
    /// output (winogradWrwErrorFor): on sigma.
    double winogradError = 0.0;
    /// FFT (fftErrorFor): on the largest reference magnitude of the output.
    double fftError = 0.0;

    /// The terms on sigma (the dynamic forward model's coefficients; the backward term).
    bool onSigma() const
    {
        return productRelativeError > 0.0 || winogradError > 0.0;
    }
};

/// Every note class's term for output @p outputUid (nullopt: not known) of @p outputType.
inline NoteTerms
    noteTermsFor(const std::vector<hipdnn_frontend::NumericalNote>& notes,
                 hipdnn_flatbuffers_sdk::data_objects::DataType outputType,
                 const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper& wrapper,
                 std::optional<int64_t> outputUid)
{
    NoteTerms terms;
    if(notes.empty())
    {
        return terms;
    }
    terms.productRelativeError = productRelativeErrorFor(notes, outputType);
    if(outputUid.has_value())
    {
        const auto channels = winogradChannels(wrapper, *outputUid);
        terms.winogradError
            = channels.has_value()
                  ? winogradErrorFor(notes, outputType, channels)
                  : winogradWrwErrorFor(notes, outputType, winogradWrwDy(wrapper, *outputUid));
    }
    terms.fftError = fftErrorFor(notes, wrapper);
    return terms;
}

/// The typical magnitude of the output of a graph that is a single backward-data or
/// backward-weights convolution, for the reduced-precision product term (productRelativeErrorFor)
/// on the per-op default of those outputs: sigma = sqrt(L * mean(a^2) * mean(b^2)) over the two
/// tensors its reduction multiplies (dy and w for dx; x and dy for dw), with L the reduction length:
/// K/G times the filter volume for dx (an upper bound: a strided dx element takes fewer taps), and
/// N times the output volume for dw. nullopt for any other graph, a node that does not accumulate in
/// float, an @p outputUid it does not write, or an operand whose moments are not available.
inline std::optional<double>
    convBwdProductSigma(const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper& wrapper,
                        const InputMomentsLookup& momentsFor,
                        int64_t outputUid)
{
    namespace data = hipdnn_flatbuffers_sdk::data_objects;
    if(wrapper.nodeCount() != 1)
    {
        return std::nullopt;
    }
    const auto& node = wrapper.getNode(0);
    if(node.compute_data_type() != data::DataType::FLOAT)
    {
        return std::nullopt;
    }
    const auto dimsOf = [&](int64_t uid) -> std::vector<int64_t> {
        const auto& tensors = wrapper.getTensorMap();
        const auto it = tensors.find(uid);
        if(it == tensors.end() || it->second->dims() == nullptr)
        {
            return {};
        }
        return {it->second->dims()->begin(), it->second->dims()->end()};
    };
    int64_t a = 0;
    int64_t b = 0;
    uint64_t length = 0;
    if(node.attributes_type() == data::NodeAttributes::ConvolutionBwdAttributes)
    {
        const auto* conv = node.attributes_as_ConvolutionBwdAttributes();
        if(conv->dx_tensor_uid() != outputUid)
        {
            return std::nullopt;
        }
        const auto w = dimsOf(conv->w_tensor_uid());
        const auto dx = dimsOf(conv->dx_tensor_uid());
        if(w.size() < 3 || dx.size() != w.size() || w[1] <= 0 || dx[1] % w[1] != 0)
        {
            return std::nullopt;
        }
        const int64_t groups = dx[1] / w[1];
        length = static_cast<uint64_t>(w[0] / groups);
        for(size_t axis = 2; axis < w.size(); ++axis)
        {
            length *= static_cast<uint64_t>(w[axis]);
        }
        a = conv->dy_tensor_uid();
        b = conv->w_tensor_uid();
    }
    else if(node.attributes_type() == data::NodeAttributes::ConvolutionWrwAttributes)
    {
        const auto* conv = node.attributes_as_ConvolutionWrwAttributes();
        if(conv->dw_tensor_uid() != outputUid)
        {
            return std::nullopt;
        }
        const auto dy = dimsOf(conv->dy_tensor_uid());
        if(dy.size() < 3)
        {
            return std::nullopt;
        }
        length = static_cast<uint64_t>(dy[0]);
        for(size_t axis = 2; axis < dy.size(); ++axis)
        {
            length *= static_cast<uint64_t>(dy[axis]);
        }
        a = conv->x_tensor_uid();
        b = conv->dy_tensor_uid();
    }
    else
    {
        return std::nullopt;
    }
    const auto ma = momentsFor(a);
    const auto mb = momentsFor(b);
    if(length == 0 || !ma.has_value() || !mb.has_value())
    {
        return std::nullopt;
    }
    const double sigma = std::sqrt(static_cast<double>(length) * ma->meanSquare * mb->meanSquare);
    return std::isfinite(sigma) ? std::optional<double>(sigma) : std::nullopt;
}

namespace detail
{

template <typename OutputType>
hipdnn_test_sdk::utilities::conv::AbsRelTolerance convOutputToleranceAs(
    const ConvErrorScale& scale,
    const hipdnn_test_sdk::utilities::conv::ConvToleranceCoefficients& coefficients)
{
    namespace sdk = hipdnn_test_sdk::utilities::conv;
    return std::visit(
        [&](const auto& s) -> sdk::AbsRelTolerance {
            using Scale = std::decay_t<decltype(s)>;
            if constexpr(std::is_same_v<Scale, sdk::ConvFpropErrorScale>)
            {
                return sdk::calculateConvFpropOutputTolerance<OutputType>(s, coefficients);
            }
            else if constexpr(std::is_same_v<Scale, sdk::ConvDgradErrorScale>)
            {
                return sdk::calculateConvDgradOutputTolerance<OutputType>(s, coefficients);
            }
            else
            {
                return sdk::calculateConvWrwOutputTolerance<OutputType>(s, coefficients);
            }
        },
        scale);
}

} // namespace detail

/// The dynamic tolerance for one output tensor, or nullopt when its type is not modeled
/// (see hasDynamicToleranceFor()). `coefficients` are the ones an engine sets for the direction
/// of the scale's convolution and the output type; an unset one keeps the SDK's value for them.
inline std::optional<hipdnn_test_sdk::utilities::conv::AbsRelTolerance> convOutputTolerance(
    const ConvErrorScale& scale,
    hipdnn_flatbuffers_sdk::data_objects::DataType outputType,
    const hipdnn_test_sdk::utilities::conv::ConvToleranceCoefficients& coefficients = {})
{
    using hipdnn_flatbuffers_sdk::data_objects::DataType;
    switch(outputType)
    {
    case DataType::HALF:
        return detail::convOutputToleranceAs<hipdnn_data_sdk::types::half>(scale, coefficients);
    case DataType::BFLOAT16:
        return detail::convOutputToleranceAs<hipdnn_data_sdk::types::bfloat16>(scale, coefficients);
    case DataType::FLOAT:
        return detail::convOutputToleranceAs<float>(scale, coefficients);
    default:
        return std::nullopt;
    }
}

} // namespace hipdnn_integration_tests::tolerance
