// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include "engines/plans/MiopenActivationBackwardChecks.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <set>

#include <hipdnn_plugin_sdk/PluginException.hpp>
#include <hipdnn_plugin_sdk/PluginLogging.hpp>

#include "engines/plans/MiopenPointwiseTensorChecks.hpp"

namespace miopen_plugin::activation_backward_applicability
{
using hipdnn_flatbuffers_sdk::data_objects::DataType;
using hipdnn_flatbuffers_sdk::data_objects::NodeAttributes;
using hipdnn_flatbuffers_sdk::data_objects::PointwiseAttributes;
using hipdnn_flatbuffers_sdk::data_objects::PointwiseMode;
using hipdnn_flatbuffers_sdk::data_objects::TensorAttributes;
using hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph;

namespace
{
constexpr auto OP_NAME = "Activation backward";

[[noreturn]] void decline(const char* reason)
{
    throw hipdnn_plugin_sdk::HipdnnPluginException(HIPDNN_PLUGIN_STATUS_BAD_PARAM, reason);
}

// The plan builder dereferences these pointers later; a missing or null entry must decline here
// instead of crashing there.
const TensorAttributes&
    requireTensor(const std::unordered_map<int64_t, const TensorAttributes*>& tensors, int64_t uid)
{
    const auto found = tensors.find(uid);
    if(found == tensors.end() || found->second == nullptr)
    {
        decline("requires every bound tensor to be present");
    }
    return *found->second;
}

// The kernel reads each tensor as one flat array: rank 1 through 4, positive dimensions and at
// most INT32_MAX elements.
void checkElementCount(const TensorAttributes& tensor)
{
    const auto* dims = tensor.dims();
    if(dims == nullptr || dims->empty() || dims->size() > 4)
    {
        decline("requires tensor rank 1 through 4");
    }
    int64_t count = 1;
    for(const auto dim : *dims)
    {
        if(dim <= 0 || count > std::numeric_limits<int32_t>::max() / dim)
        {
            decline("requires positive dimensions and at most INT32_MAX elements");
        }
        count *= dim;
    }
}

void checkDenseLayout(const TensorAttributes& x,
                      const TensorAttributes& dy,
                      const TensorAttributes& dx)
{
    const auto& dims = *x.dims();
    const auto& strides = *x.strides();
    std::array<flatbuffers::uoffset_t, 4> axes{};
    auto axesEnd = axes.begin();
    for(flatbuffers::uoffset_t i = 0; i < dims.size(); ++i)
    {
        if(strides[i] <= 0 || (*dy.strides())[i] <= 0 || (*dx.strides())[i] <= 0)
        {
            decline("requires positive strides, including on singleton axes");
        }
        if(dims[i] > 1)
        {
            if(strides[i] != (*dy.strides())[i] || strides[i] != (*dx.strides())[i])
            {
                decline("requires identical physical order for dy, x and dx");
            }
            *axesEnd++ = i;
        }
    }

    // A span measured in elements can equal N even with overlaps and holes. Require
    // a dense permutation instead, so flattening preserves all three buffer offsets.
    std::sort(
        axes.begin(), axesEnd, [&](auto lhs, auto rhs) { return strides[lhs] < strides[rhs]; });
    int64_t expected = 1;
    for(auto axisIt = axes.begin(); axisIt != axesEnd; ++axisIt)
    {
        const auto axis = *axisIt;
        if(strides[axis] != expected)
        {
            decline("requires a dense, nonoverlapping layout");
        }
        expected *= dims[axis]; // The complete product was already bounded by INT32_MAX.
    }
}

void validate(const IGraph& graph)
{
    if(graph.nodeCount() != 1)
    {
        decline("requires a single-node graph");
    }
    if(!graph.hasOnlySupportedAttributes({NodeAttributes::PointwiseAttributes}))
    {
        decline("requires a pointwise node");
    }
    if(graph.getNode(0).compute_data_type() != DataType::FLOAT)
    {
        decline("requires a FLOAT compute attribute");
    }
    const auto& attrs = graph.getNodeWrapper(0).attributesAs<PointwiseAttributes>();
    switch(attrs.operation())
    {
    case PointwiseMode::RELU_BWD:
        pointwise_applicability::checkReluParamsSupported(attrs, OP_NAME);
        for(const auto param :
            {attrs.relu_lower_clip(), attrs.relu_upper_clip(), attrs.relu_lower_clip_slope()})
        {
            if(param && !std::isfinite(*param))
            {
                decline("requires finite ReLU parameters");
            }
        }
        break;
    case PointwiseMode::SIGMOID_BWD:
    case PointwiseMode::TANH_BWD:
        break;
    default:
        decline("unsupported activation backward mode");
    }

    const auto xUid = attrs.in_1_tensor_uid();
    if(!xUid || attrs.in_2_tensor_uid())
    {
        decline("requires exactly two input bindings");
    }
    const auto& tensors = graph.getTensorMap();
    const auto& dy = requireTensor(tensors, attrs.in_0_tensor_uid());
    const auto& x = requireTensor(tensors, *xUid);
    const auto& dx = requireTensor(tensors, attrs.out_0_tensor_uid());
    pointwise_applicability::validatePointwiseIoTensors({&dy, &x, &dx}, OP_NAME);
    checkElementCount(x);
    for(const auto* tensor : {&dy, &x, &dx})
    {
        if(tensor->ragged_offset_tensor_uid())
        {
            decline("does not support ragged tensors");
        }
        if(!std::equal(
               x.dims()->begin(), x.dims()->end(), tensor->dims()->begin(), tensor->dims()->end()))
        {
            decline("requires matching dimensions for dy, x and dx");
        }
    }
    checkDenseLayout(x, dy, dx);
}
} // namespace

bool isSupported(const IGraph& opGraph)
{
    try
    {
        validate(opGraph);
        return true;
    }
    catch(const std::exception& error)
    {
        HIPDNN_PLUGIN_LOG_INFO(OP_NAME << " plan builder: " << error.what());
        return false;
    }
}

} // namespace miopen_plugin::activation_backward_applicability
