// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include <hipdnn_data_sdk/types.hpp>
#include <hipdnn_data_sdk/utilities/Tensor.hpp>
#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/GraphWrapper.hpp>
#include <hipdnn_flatbuffers_sdk/utilities/FlatbufferUtils.hpp>
#include <hipdnn_test_sdk/utilities/DynamicTolerancesCommon.hpp>

#include "harness/input-init/FillRecipe.hpp"

namespace hipdnn_integration_tests::tolerance
{

/// The statistics of an input the tolerance needs.
struct InputMoments
{
    double meanSquare = 0.0;
    double maxAbs = 0.0;
    /// Every element holds one value: a FIXED fill recipe, or a value baked into the graph.
    bool constant = false;
    double mean = 0.0;
    double variance = 0.0;
    double minVal = 0.0;
    double maxVal = 0.0;
};

/// Moments of one graph input by UID; nullopt when the UID is not an input held here or its
/// element type is not modeled. Asked only for non-virtual graph inputs that carry no baked
/// value: a baked value is read from the graph, not from here.
using InputMomentsLookup = std::function<std::optional<InputMoments>(int64_t uid)>;

/// Moments of a tensor filled from a recipe, without reading it: E[x^2] of a uniform draw on
/// [lo, hi] is (lo^2 + lo*hi + hi^2) / 3, and of a value list the mean square of the list (the
/// list repeats over the elements). The fill rounds each draw to the element type, which
/// changes the moments by far less than the tolerance's margin.
inline InputMoments recipeMoments(const FillRecipe& recipe)
{
    if(recipe.kind == FillRecipe::Kind::FIXED)
    {
        const auto v = static_cast<double>(recipe.value);
        return {v * v, std::abs(v), true, v, 0.0, v, v};
    }
    if(recipe.kind == FillRecipe::Kind::VALUES && recipe.list != nullptr)
    {
        return std::visit(
            [](const auto& numbers) -> InputMoments {
                if(numbers.empty())
                {
                    return {};
                }
                double sum = 0.0;
                double sumSq = 0.0;
                double maxAbsVal = 0.0;
                auto minV = static_cast<double>(numbers.front());
                double maxV = minV;
                for(const auto number : numbers)
                {
                    const auto v = static_cast<double>(number);
                    sum += v;
                    sumSq += v * v;
                    maxAbsVal = std::max(maxAbsVal, std::abs(v));
                    minV = std::min(minV, v);
                    maxV = std::max(maxV, v);
                }
                const auto n = static_cast<double>(numbers.size());
                const double mean = sum / n;
                const double meanSquare = sumSq / n;
                double varianceSum = 0.0;
                for(const auto number : numbers)
                {
                    const double d = static_cast<double>(number) - mean;
                    varianceSum += d * d;
                }
                const double variance = varianceSum / n;
                return {meanSquare, maxAbsVal, false, mean, variance, minV, maxV};
            },
            *recipe.list);
    }
    const auto lo = static_cast<double>(recipe.lo);
    const auto hi = static_cast<double>(recipe.hi);
    const double minV = std::min(lo, hi);
    const double maxV = std::max(lo, hi);
    const double mean = 0.5 * (lo + hi);
    const double diff = hi - lo;
    const double variance = (diff * diff) / 12.0;
    const double meanSquare = (lo * lo + lo * hi + hi * hi) / 3.0;
    const double maxAbsVal = std::max(std::abs(lo), std::abs(hi));
    return {meanSquare, maxAbsVal, false, mean, variance, minV, maxV};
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
    return InputMoments{v * v, std::abs(v), true, v, 0.0, v, v};
}

namespace detail
{

struct ElementSums
{
    double mean = 0.0;
    double m2 = 0.0;
    double sumOfSquares = 0.0;
    double maxAbs = 0.0;
    double minVal = std::numeric_limits<double>::infinity();
    double maxVal = -std::numeric_limits<double>::infinity();
    uint64_t count = 0;
    bool nonFinite = false;
};

template <typename T>
void accumulateElements(hipdnn_data_sdk::utilities::ITensor& tensor, ElementSums& sums)
{
    const auto add = [&](double v) {
        if(!std::isfinite(v))
        {
            sums.nonFinite = true;
            return;
        }
        ++sums.count;
        const double delta = v - sums.mean;
        sums.mean += delta / static_cast<double>(sums.count);
        const double delta2 = v - sums.mean;
        sums.m2 += delta * delta2;
        sums.sumOfSquares += v * v;
        sums.maxAbs = std::max(sums.maxAbs, std::abs(v));
        sums.minVal = std::min(sums.minVal, v);
        sums.maxVal = std::max(sums.maxVal, v);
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
    if(sums.nonFinite || sums.count == 0 || !std::isfinite(sums.sumOfSquares)
       || !std::isfinite(sums.maxAbs) || !std::isfinite(sums.mean) || !std::isfinite(sums.m2))
    {
        return std::nullopt;
    }
    const auto n = static_cast<double>(sums.count);
    return InputMoments{sums.sumOfSquares / n,
                        sums.maxAbs,
                        false,
                        sums.mean,
                        sums.m2 / n,
                        sums.minVal,
                        sums.maxVal};
}

/// The TestSettings table type name ("half", "bfloat16", or "float") for a modeled output type,
/// or nullopt when the output type has no dynamic tolerance model.
inline std::optional<std::string_view>
    toleranceTypeName(hipdnn_flatbuffers_sdk::data_objects::DataType outputType)
{
    using hipdnn_flatbuffers_sdk::data_objects::DataType;
    switch(outputType)
    {
    case DataType::HALF:
        return "half";
    case DataType::BFLOAT16:
        return "bfloat16";
    case DataType::FLOAT:
        return "float";
    default:
        return std::nullopt;
    }
}

/// Whether dynamic tolerance models an output stored as this type: half, bfloat16 and float.
/// A caller asks before it pays for the statistics of the graph's inputs.
inline bool hasDynamicToleranceFor(hipdnn_flatbuffers_sdk::data_objects::DataType outputType)
{
    return toleranceTypeName(outputType).has_value();
}

/// Moments of a non-virtual graph input tensor (baked value if present, else queried from
/// `momentsFor`). Returns nullopt when the tensor is missing, virtual, produced by a node,
/// or yields non-finite statistics.
inline std::optional<InputMoments>
    graphInputMoments(const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper& wrapper,
                      const std::set<int64_t>& produced,
                      const InputMomentsLookup& momentsFor,
                      int64_t uid)
{
    namespace data = hipdnn_flatbuffers_sdk::data_objects;
    const auto& tensorMap = wrapper.getTensorMap();
    const auto it = tensorMap.find(uid);
    if(it == tensorMap.end() || it->second->virtual_() || produced.count(uid) != 0)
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
    if(moments
       && !(std::isfinite(moments->meanSquare) && std::isfinite(moments->maxAbs)
            && std::isfinite(moments->mean) && std::isfinite(moments->variance)
            && std::isfinite(moments->minVal) && std::isfinite(moments->maxVal)))
    {
        return std::nullopt;
    }
    return moments;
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
/// modeled forward activations, RELU_BWD, SIGMOID_BWD and TANH_BWD (which multiply the gradient
/// by the activation's derivative at the forward input: at most 1), and MUL (whose scale the
/// walk reads).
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
/// gradient (in_0) by the activation's derivative at the forward input (in_1). Only RELU_BWD,
/// SIGMOID_BWD and TANH_BWD are priced; see hasModeledSlope().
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

template <typename T>
struct TypeTag
{
    using type = T;
};

template <typename Fn>
std::optional<hipdnn_test_sdk::utilities::AbsRelTolerance>
    dispatchOutputTolerance(hipdnn_flatbuffers_sdk::data_objects::DataType outputType, Fn&& fn)
{
    using hipdnn_flatbuffers_sdk::data_objects::DataType;
    switch(outputType)
    {
    case DataType::HALF:
        return std::forward<Fn>(fn)(TypeTag<hipdnn_data_sdk::types::half>{});
    case DataType::BFLOAT16:
        return std::forward<Fn>(fn)(TypeTag<hipdnn_data_sdk::types::bfloat16>{});
    case DataType::FLOAT:
        return std::forward<Fn>(fn)(TypeTag<float>{});
    default:
        return std::nullopt;
    }
}

inline bool isSupportedNormCompute(hipdnn_flatbuffers_sdk::data_objects::DataType dt)
{
    using hipdnn_flatbuffers_sdk::data_objects::DataType;
    return dt == DataType::FLOAT || dt == DataType::DOUBLE;
}

inline std::optional<uint64_t>
    checkedDimProduct(const flatbuffers::Vector<int64_t>& dims, size_t start, size_t end)
{
    const auto count = static_cast<size_t>(dims.size());
    if(start > end || end > count)
    {
        return std::nullopt;
    }
    uint64_t product = 1;
    for(size_t i = start; i < end; ++i)
    {
        const int64_t extent = dims.Get(static_cast<flatbuffers::uoffset_t>(i));
        if(extent <= 0)
        {
            return std::nullopt;
        }
        const auto extentU64 = static_cast<uint64_t>(extent);
        if(product > std::numeric_limits<uint64_t>::max() / extentU64)
        {
            return std::nullopt;
        }
        product *= extentU64;
    }
    return product;
}

inline std::optional<uint64_t>
    tensorElementCount(const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& tensor)
{
    const auto* dims = tensor.dims();
    if(dims == nullptr || dims->empty())
    {
        return std::nullopt;
    }
    return checkedDimProduct(*dims, 0, static_cast<size_t>(dims->size()));
}

inline std::optional<double>
    extractPositiveScalar(const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper& wrapper,
                          const std::set<int64_t>& produced,
                          const InputMomentsLookup& momentsFor,
                          int64_t uid)
{
    const auto moments = graphInputMoments(wrapper, produced, momentsFor, uid);
    if(!moments.has_value() || !std::isfinite(moments->minVal) || moments->minVal <= 0.0)
    {
        return std::nullopt;
    }
    return moments->minVal;
}

inline std::optional<double> extractRms(const InputMoments& moments)
{
    if(!std::isfinite(moments.meanSquare) || moments.meanSquare < 0.0)
    {
        return std::nullopt;
    }
    const double rms = std::sqrt(moments.meanSquare);
    if(!std::isfinite(rms))
    {
        return std::nullopt;
    }
    return rms;
}

inline void appendPrologueRoundingPoints(
    std::vector<hipdnn_test_sdk::utilities::RoundingPoint>& roundingPoints,
    hipdnn_flatbuffers_sdk::data_objects::DataType dyVirtType,
    double dyVirtEps,
    hipdnn_flatbuffers_sdk::data_objects::DataType pwComputeType,
    double pwComputeEps,
    double rmsDy,
    double dyToOutSlope)
{
    using hipdnn_test_sdk::utilities::RoundingPoint;
    if(isNarrowerThanFloat(dyVirtType))
    {
        roundingPoints.push_back(RoundingPoint{dyVirtEps, rmsDy, dyToOutSlope});
    }
    if(isNarrowerThanFloat(pwComputeType) && pwComputeType != dyVirtType)
    {
        roundingPoints.push_back(RoundingPoint{pwComputeEps, rmsDy, dyToOutSlope});
    }
}

} // namespace detail

/// Output of FusedPointwiseEpilogueWalker::walk().
struct EpilogueWalkResult
{
    double outputScale = 1.0;
    std::vector<hipdnn_test_sdk::utilities::RoundingPoint> roundingPoints;
};

/// Parameters describing the primary node whose fused pointwise epilogue is walked.
struct EpilogueWalkConfig
{
    uint32_t primaryNodeIndex = 0;
    int64_t primaryOutputUid = 0;
    std::vector<int64_t> primaryInputUids;
    double primarySigma = 0.0;
    int64_t gradedOutputUid = 0;
    bool allowBackwardActivations = false;
};

/// Walks a graph consisting of one primary node plus a fused pointwise epilogue (or the primary
/// node alone) to determine `outputScale` and all sub-float `RoundingPoint`s along paths
/// reaching `gradedOutputUid`.
class FusedPointwiseEpilogueWalker
{
public:
    static std::optional<EpilogueWalkResult>
        walk(const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper& wrapper,
             const InputMomentsLookup& momentsFor,
             const EpilogueWalkConfig& config)
    {
        namespace data = hipdnn_flatbuffers_sdk::data_objects;
        using hipdnn_test_sdk::utilities::RoundingPoint;

        if(config.primaryNodeIndex >= wrapper.nodeCount())
        {
            return std::nullopt;
        }

        struct PointwiseNode
        {
            const data::PointwiseAttributes* attrs;
            data::DataType compute;
        };
        std::vector<PointwiseNode> pointwise;
        std::set<int64_t> produced = {config.primaryOutputUid};
        std::set<int64_t> consumed(config.primaryInputUids.begin(), config.primaryInputUids.end());

        for(uint32_t i = 0; i < wrapper.nodeCount(); ++i)
        {
            if(i == config.primaryNodeIndex)
            {
                continue;
            }
            const auto& node = wrapper.getNode(i);
            if(node.attributes_type() != data::NodeAttributes::PointwiseAttributes)
            {
                return std::nullopt;
            }
            if(!detail::epsilonOf(node.compute_data_type()).has_value())
            {
                return std::nullopt;
            }
            const auto* attrs = node.attributes_as_PointwiseAttributes();
            if(attrs == nullptr || !detail::hasModeledSlope(*attrs))
            {
                return std::nullopt;
            }
            if(detail::isBackwardActivation(attrs->operation()) && !config.allowBackwardActivations)
            {
                return std::nullopt;
            }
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

        const auto& tensorMap = wrapper.getTensorMap();
        const auto typeOf = [&](int64_t uid) -> std::optional<data::DataType> {
            const auto it = tensorMap.find(uid);
            if(it == tensorMap.end())
            {
                return std::nullopt;
            }
            return it->second->data_type();
        };

        // An intermediate, one node writes and another reads, is rounded to its own type, virtual
        // or not, and the model has to know that type. The graph's outputs, which no node reads,
        // are rounded once and are the model's.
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

        // The pointwise node that writes each tensor.
        std::map<int64_t, size_t> writer;
        for(size_t n = 0; n < pointwise.size(); ++n)
        {
            writer[pointwise[n].attrs->out_0_tensor_uid()] = n;
        }

        // What the walk learns of each pointwise node, by its index in `pointwise`.
        struct NodeInfo
        {
            bool isScale = false;
            int64_t carried = 0;
            double scaleMax = 1.0;
            size_t scaleSlot = 0;
            std::array<double, 3> gain = {1.0, 1.0, 1.0};
        };
        std::vector<NodeInfo> info(pointwise.size());
        // The pointwise nodes in dependency order.
        std::vector<size_t> order;
        std::set<int64_t> written = {config.primaryOutputUid};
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
                const bool ready
                    = std::all_of(operands.begin(), operands.end(), [&](const auto& uid) {
                          return !uid.has_value() || produced.count(*uid) == 0
                                 || written.count(*uid) != 0;
                      });
                if(!ready)
                {
                    continue;
                }
                walked[n] = true;
                progressed = true;

                if(pw->operation() == data::PointwiseMode::MUL)
                {
                    // One operand carries the primary node's result (possibly after other
                    // pointwise nodes), the other is the scale; which of in_0 and in_1 is which
                    // does not matter.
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
                    const auto moments = graphInputMoments(wrapper, produced, momentsFor, scaleUid);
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
                order.push_back(n);
            }
        }
        if(order.size() != pointwise.size())
        {
            return std::nullopt;
        }

        // The factor by which each tensor carries the primary node's result, and which tensors
        // depend on it at all (a scale of 0 gives the factor 0 and still depends).
        std::map<int64_t, double> factor = {{config.primaryOutputUid, 1.0}};
        std::set<int64_t> dependent = {config.primaryOutputUid};
        const auto factorOf = [&](int64_t uid) {
            const auto it = factor.find(uid);
            return it == factor.end() ? 0.0 : it->second;
        };
        for(const auto n : order)
        {
            auto& node = info[n];
            double resultFactor = 0.0;
            bool depends = false;
            const auto* pw = pointwise[n].attrs;
            if(node.isScale)
            {
                resultFactor = factorOf(node.carried) * node.scaleMax;
                depends = dependent.count(node.carried) != 0;
            }
            else if(detail::isBackwardActivation(pw->operation()))
            {
                // The gradient (in_0) carries the primary node's result and the forward input
                // (in_1) does not; the other way round the result is not a slope of the primary
                // node's.
                const auto forwardInput = pw->in_1_tensor_uid();
                if(dependent.count(pw->in_0_tensor_uid()) == 0
                   || (forwardInput.has_value() && dependent.count(*forwardInput) != 0))
                {
                    return std::nullopt;
                }
                node.gain = {1.0, 0.0, 0.0};
                resultFactor = factorOf(pw->in_0_tensor_uid());
                depends = true;
            }
            else
            {
                for(const auto& operand : detail::operandsOf(*pw))
                {
                    if(operand.has_value())
                    {
                        resultFactor += factorOf(*operand);
                        depends = depends || dependent.count(*operand) != 0;
                    }
                }
            }
            const int64_t out = pw->out_0_tensor_uid();
            factor[out] = resultFactor;
            if(depends)
            {
                dependent.insert(out);
            }
        }
        if(dependent.count(config.gradedOutputUid) == 0)
        {
            return std::nullopt;
        }

        EpilogueWalkResult walkResult;
        walkResult.outputScale = factorOf(config.gradedOutputUid);
        if(!std::isfinite(walkResult.outputScale))
        {
            return std::nullopt;
        }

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
                if(uid == config.primaryOutputUid)
                {
                    independent[uid] = 0.0;
                    continue;
                }
                if(produced.count(uid) == 0)
                {
                    const auto moments = graphInputMoments(wrapper, produced, momentsFor, uid);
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
                std::optional<double> sum = 0.0;
                for(const auto read : reads)
                {
                    const auto& operand = independent.at(read);
                    if(!operand.has_value())
                    {
                        sum.reset();
                        break;
                    }
                    *sum += *operand;
                }
                if(sum.has_value() && node.isScale)
                {
                    *sum *= node.scaleMax * node.scaleMax;
                }
                independent[uid] = sum;
            }
            return independent.at(target);
        };
        const auto rootMeanSquare = [&](int64_t uid) -> std::optional<double> {
            const auto remainder = independentSquareOf(uid);
            if(!remainder.has_value())
            {
                return std::nullopt;
            }
            const double carried = factorOf(uid) == 0.0 ? 0.0 : factorOf(uid) * config.primarySigma;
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

        // The slope from each tensor to the graded output: 1 at the output itself, and for any
        // other tensor the sum, over the nodes that read it, of the slope of the node's result
        // times the node's gain.
        std::map<int64_t, double> slope = {{config.gradedOutputUid, 1.0}};
        for(auto it = order.rbegin(); it != order.rend(); ++it)
        {
            const auto* pw = pointwise[*it].attrs;
            const auto foundSlope = slope.find(pw->out_0_tensor_uid());
            if(foundSlope == slope.end())
            {
                continue;
            }
            const double fromResult = foundSlope->second;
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
            walkResult.roundingPoints.push_back(RoundingPoint{*eps, *magnitude, s});
            return true;
        };

        for(const auto n : order)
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
            // The result is rounded to the compute type; storing it as another type rounds it
            // again, which the storage rule below counts for an intermediate.
            const auto outType = typeOf(pw->out_0_tensor_uid());
            if(outType.has_value() && detail::epsilonOf(*outType).has_value()
               && *outType != node.compute && !addPoint(node.compute, pw->out_0_tensor_uid(), out))
            {
                return std::nullopt;
            }
        }
        for(const auto uid : produced)
        {
            if(consumed.count(uid) == 0 || uid == config.gradedOutputUid)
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
        return walkResult;
    }
};

} // namespace hipdnn_integration_tests::tolerance
