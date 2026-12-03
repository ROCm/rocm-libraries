// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <exception>
#include <iterator>
#include <limits>
#include <optional>
#include <set>
#include <string>
#include <unordered_map>

#include <hipdnn_flatbuffers_sdk/utilities/FlatbufferUtils.hpp>
#include <hipdnn_plugin_sdk/PluginException.hpp>
#include <hipdnn_plugin_sdk/PluginLogging.hpp>

#include "Workarounds.hpp"
#include "engines/plans/MiopenRMSNormFwdChecks.hpp"

namespace miopen_plugin::rmsnorm_fwd_applicability
{

using hipdnn_flatbuffers_sdk::data_objects::DataType;
using hipdnn_flatbuffers_sdk::data_objects::NodeAttributes;
using hipdnn_flatbuffers_sdk::data_objects::RMSNormAttributes;
using hipdnn_flatbuffers_sdk::data_objects::TensorAttributes;
using hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph;

namespace
{

constexpr auto LOG_PREFIX = "RMSNorm forward plan builder: ";

[[noreturn]] void decline(const std::string& message)
{
    throw hipdnn_plugin_sdk::HipdnnPluginException(HIPDNN_PLUGIN_STATUS_BAD_PARAM, message);
}

const TensorAttributes&
    lookupTensor(const std::unordered_map<int64_t, const TensorAttributes*>& tensors, int64_t uid)
{
    const auto it = tensors.find(uid);
    if(it == tensors.end() || it->second == nullptr)
    {
        decline("tensor " + std::to_string(uid) + " is not in the graph");
    }
    return *it->second;
}

// Both factors are positive; the caller supplies the overflow message.
int64_t checkedMultiply(int64_t product, int64_t factor, const char* label, const char* detail)
{
    if(product > std::numeric_limits<int64_t>::max() / factor)
    {
        decline(std::string(label) + detail);
    }
    return product * factor;
}

void checkStructure(const TensorAttributes& tensor, const std::string& label)
{
    const auto* dims = tensor.dims();
    const auto* strides = tensor.strides();
    if(dims == nullptr || strides == nullptr)
    {
        decline(label + " tensor dims or strides are null");
    }
    if(dims->size() != strides->size())
    {
        decline(label + " tensor dims and strides size mismatch");
    }
    if(dims->empty())
    {
        decline(label + " tensor has rank 0");
    }
}

void checkSize(const TensorAttributes& tensor, const char* label, int64_t elementBytes)
{
    const auto& dims = *tensor.dims();
    for(const auto dim : dims)
    {
        if(dim <= 0)
        {
            decline(std::string(label) + " tensor has a non-positive dimension");
        }
    }

    int64_t count = 1;
    for(const auto dim : dims)
    {
        count = checkedMultiply(count, dim, label, " tensor element count overflows int64");
    }
    checkedMultiply(count, elementBytes, label, " tensor byte size overflows int64");
}

void checkRowMajor(const TensorAttributes& tensor, const char* label, int64_t uid)
{
    const auto& dims = *tensor.dims();
    const auto& strides = *tensor.strides();
    int64_t expected = 1;
    for(auto i = dims.size(); i > 0; --i)
    {
        const auto index = i - 1;
        const auto dim = dims[index];
        if(dim > 1 && strides[index] != expected)
        {
            decline(std::string(label) + " tensor (uid " + std::to_string(uid)
                    + ") must be packed row-major; channels-last, padded and overlapping layouts "
                      "are not supported");
        }
        expected = checkedMultiply(expected, dim, label, " tensor element count overflows int64");
    }
}

struct TensorInfo
{
    const TensorAttributes* tensor;
    int64_t uid;
    const char* label;
};

} // namespace

const RMSNormAttributes& getCheckedAttributes(const IGraph& opGraph)
{
    if(opGraph.nodeCount() != 1)
    {
        decline("RMSNorm forward is served only as a single-node graph");
    }
    if(!opGraph.hasOnlySupportedAttributes(
           std::set<NodeAttributes>{NodeAttributes::RMSNormAttributes})
       || opGraph.getNodeWrapper(0).attributesType() != NodeAttributes::RMSNormAttributes
       || opGraph.getNodeWrapper(0).attributes() == nullptr)
    {
        decline("graph contains unsupported node attributes");
    }
    if(opGraph.getGraph().is_override_shape_enabled())
    {
        decline("does not support override shapes");
    }
    if(opGraph.getNode(0).compute_data_type() != DataType::FLOAT)
    {
        decline("only supports nodes with an fp32 compute_data_type");
    }

    return opGraph.getNodeWrapper(0).attributesAs<RMSNormAttributes>();
}

RMSNormFwdConfig resolve(const RMSNormAttributes& attrs,
                         const std::unordered_map<int64_t, const TensorAttributes*>& tensors)
{
    if(attrs.bias_tensor_uid().has_value())
    {
        decline("RMSNorm bias is not supported: MIOpen's T5LayerNorm has no bias input");
    }

    const auto xUid = attrs.x_tensor_uid();
    const auto scaleUid = attrs.scale_tensor_uid();
    const auto yUid = attrs.y_tensor_uid();
    const auto epsilonUid = attrs.epsilon_tensor_uid();
    const auto invUid = attrs.inv_rms_tensor_uid();
    const auto& x = lookupTensor(tensors, xUid);
    const auto& scale = lookupTensor(tensors, scaleUid);
    const auto& y = lookupTensor(tensors, yUid);
    const auto& epsilonTensor = lookupTensor(tensors, epsilonUid);
    const TensorAttributes* invRms = invUid.has_value() ? &lookupTensor(tensors, *invUid) : nullptr;

    const std::array<int64_t, 4> requiredUids{xUid, scaleUid, yUid, epsilonUid};
    for(size_t i = 0; i < requiredUids.size(); ++i)
    {
        for(size_t j = i + 1; j < requiredUids.size(); ++j)
        {
            if(requiredUids[i] == requiredUids[j])
            {
                decline("x, scale, y, epsilon and inv_rms must be distinct tensors");
            }
        }
        if(invUid.has_value() && requiredUids[i] == *invUid)
        {
            decline("x, scale, y, epsilon and inv_rms must be distinct tensors");
        }
    }

    const std::array<TensorInfo, 4> required{TensorInfo{&x, xUid, "x"},
                                             TensorInfo{&scale, scaleUid, "scale"},
                                             TensorInfo{&y, yUid, "y"},
                                             TensorInfo{&epsilonTensor, epsilonUid, "epsilon"}};
    for(const auto& info : required)
    {
        if(info.tensor->virtual_())
        {
            decline(std::string(info.label) + " tensor must be non-virtual");
        }
    }

    const TensorAttributes* realInvRms
        = invRms != nullptr && !invRms->virtual_() ? invRms : nullptr;
    const std::array<TensorInfo, 4> devices{
        TensorInfo{&x, xUid, "x"},
        TensorInfo{&scale, scaleUid, "scale"},
        TensorInfo{&y, yUid, "y"},
        TensorInfo{realInvRms, invUid.has_value() ? *invUid : int64_t{0}, "inv_rms"}};
    for(const auto& info : devices)
    {
        if(info.tensor != nullptr
           && hipdnn_flatbuffers_sdk::utilities::isPassByValueTensor(info.tensor))
        {
            decline(std::string(info.label) + " tensor must not be pass-by-value");
        }
    }
    for(const auto& info : devices)
    {
        if(info.tensor != nullptr && info.tensor->ragged_offset_tensor_uid().has_value())
        {
            decline(std::string(info.label) + " tensor must not be ragged");
        }
    }

    const auto dataType = x.data_type();
    if(dataType != DataType::FLOAT && dataType != DataType::HALF && dataType != DataType::BFLOAT16)
    {
        decline("data type "
                + std::string(hipdnn_flatbuffers_sdk::data_objects::EnumNameDataType(dataType))
                + " is not supported (FLOAT, HALF, BFLOAT16)");
    }
    if(y.data_type() != dataType)
    {
        decline("y must have x's data type");
    }
    if(scale.data_type() != dataType)
    {
        decline("scale must have x's data type (a known MIOpen limitation)");
    }
    if(realInvRms != nullptr && realInvRms->data_type() != y.data_type())
    {
        decline("inv_rms must have y's data type (a known MIOpen limitation)");
    }

    if(!hipdnn_flatbuffers_sdk::utilities::isPassByValueTensor(&epsilonTensor))
    {
        decline("epsilon must be a pass-by-value scalar");
    }
    const auto* epsilonDims = epsilonTensor.dims();
    // Every extent must be one for a tensor to contain exactly one element. This also
    // accepts an empty shape (a scalar), without risking overflow on malformed dimensions.
    if(epsilonDims == nullptr
       || !std::all_of(
           epsilonDims->begin(), epsilonDims->end(), [](int64_t dim) { return dim == 1; }))
    {
        decline("epsilon must be a single-element tensor");
    }
    const auto epsilonType = epsilonTensor.data_type();
    if(epsilonType != DataType::FLOAT && epsilonType != DataType::DOUBLE
       && epsilonType != DataType::HALF && epsilonType != DataType::BFLOAT16)
    {
        decline("epsilon data type "
                + std::string(hipdnn_flatbuffers_sdk::data_objects::EnumNameDataType(epsilonType))
                + " is not supported");
    }
    hipdnn_plugin_sdk::ScalarOperand epsilon;
    try
    {
        epsilon = hipdnn_plugin_sdk::makeScalarOperand(tensors, epsilonUid, "Epsilon");
    }
    catch(const std::exception& e)
    {
        decline(std::string("epsilon is not a usable pass-by-value scalar: ") + e.what());
    }
    if(!epsilon.isRuntimeUserSupplied)
    {
        const double value = hipdnn_plugin_sdk::toDouble(epsilon.bakedDefault);
        if(std::isfinite(value)
           && std::fabs(value) > static_cast<double>(std::numeric_limits<float>::max()))
        {
            decline("epsilon is outside float range");
        }
    }

    for(const auto& info : devices)
    {
        if(info.tensor != nullptr)
        {
            checkStructure(*info.tensor, info.label);
        }
    }
    const int64_t elementBytes = dataType == DataType::FLOAT ? 4 : 2;
    for(const auto& info : devices)
    {
        if(info.tensor != nullptr)
        {
            checkSize(*info.tensor, info.label, elementBytes);
        }
    }

    const auto& xDims = *x.dims();
    const auto& scaleDims = *scale.dims();
    if(scaleDims.size() != xDims.size())
    {
        decline("scale must have x's rank");
    }
    if(scaleDims[0] != 1)
    {
        decline("scale dimension 0 must be 1");
    }
    const auto [scaleMismatch, inputMismatch]
        = std::mismatch(scaleDims.rbegin(), scaleDims.rend(), xDims.rbegin(), xDims.rend());
    static_cast<void>(inputMismatch);
    const auto matchCount = static_cast<size_t>(std::distance(scaleDims.rbegin(), scaleMismatch));
    const size_t rank = xDims.size();
    const size_t k = matchCount >= rank ? 1 : rank - matchCount;
    if(k == rank)
    {
        decline("scale has no trailing dims matching x");
    }
    for(size_t i = 1; i < k; ++i)
    {
        if(scaleDims[static_cast<flatbuffers::uoffset_t>(i)] != 1)
        {
            decline("scale dimension " + std::to_string(i) + " must be 1");
        }
    }

    const auto& yDims = *y.dims();
    if(yDims.size() != xDims.size()
       || !std::equal(xDims.begin(), xDims.end(), yDims.begin(), yDims.end()))
    {
        decline("y must have x's dimensions");
    }
    if(realInvRms != nullptr)
    {
        const auto& invDims = *realInvRms->dims();
        if(invDims.size() != xDims.size())
        {
            decline("inv_rms dimensions must be x's with the normalised dims set to 1");
        }
        for(flatbuffers::uoffset_t i = 0; i < xDims.size(); ++i)
        {
            const auto expected = static_cast<size_t>(i) < k ? xDims[i] : int64_t{1};
            if(invDims[i] != expected)
            {
                decline("inv_rms dimensions must be x's with the normalised dims set to 1");
            }
        }
    }

    // The first non-row-major tensor, checked in this order, names the decline reason.
    checkRowMajor(x, "x", xUid);
    checkRowMajor(y, "y", yUid);
    checkRowMajor(scale, "scale", scaleUid);
    if(realInvRms != nullptr)
    {
        checkRowMajor(*realInvRms, "inv_rms", *invUid);
    }

    int64_t outer = 1;
    int64_t inner = 1;
    for(flatbuffers::uoffset_t i = 0; i < xDims.size(); ++i)
    {
        auto& product = static_cast<size_t>(i) < k ? outer : inner;
        product = checkedMultiply(product, xDims[i], "x", " tensor element count overflows int64");
    }
    if(WORKAROUND_ALMIOPEN_3569_DECLINES_ROWS(outer))
    {
        decline("at most 16777215 rows are supported (a known MIOpen limitation)");
    }

    return RMSNormFwdConfig{dataType,
                            outer,
                            inner,
                            xUid,
                            scaleUid,
                            yUid,
                            realInvRms != nullptr ? invUid : std::nullopt,
                            epsilon};
}

RMSNormFwdConfig resolve(const IGraph& opGraph)
{
    const auto& attrs = getCheckedAttributes(opGraph);
    return resolve(attrs, opGraph.getTensorMap());
}

bool isSupported(const IGraph& opGraph)
{
    try
    {
        resolve(opGraph);
        return true;
    }
    catch(const std::exception& e)
    {
        HIPDNN_PLUGIN_LOG_INFO(LOG_PREFIX << e.what());
        return false;
    }
}

} // namespace miopen_plugin::rmsnorm_fwd_applicability
