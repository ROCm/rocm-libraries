// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <exception>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>

#include <hipdnn_flatbuffers_sdk/utilities/FlatbufferUtils.hpp>
#include <hipdnn_plugin_sdk/PluginException.hpp>
#include <hipdnn_plugin_sdk/PluginLogging.hpp>

#include "engines/plans/MiopenLayernormFwdChecks.hpp"

namespace miopen_plugin::layernorm_fwd_applicability
{

using hipdnn_flatbuffers_sdk::data_objects::DataType;
using hipdnn_flatbuffers_sdk::data_objects::EnumNameDataType;
using hipdnn_flatbuffers_sdk::data_objects::NodeAttributes;
using hipdnn_flatbuffers_sdk::data_objects::TensorAttributes;
using hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph;
using hipdnn_flatbuffers_sdk::utilities::isPassByValueTensor;

namespace
{

constexpr auto LOG_PREFIX = "LayerNorm forward plan builder: ";
using TensorMap = std::unordered_map<int64_t, const TensorAttributes*>;

// ALMIOPEN-3570: prevent 32-bit launch and indexing overflow. Remove when all
// supported MIOpen builds handle these shapes safely.
constexpr int64_t ROW_LIMIT = int64_t{1} << 22;
constexpr int64_t MAX_ELEMENTS = (int64_t{1} << 32) - 8192;

[[noreturn]] void decline(std::string_view message)
{
    throw hipdnn_plugin_sdk::HipdnnPluginException(HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                                                   std::string(message));
}

// Both operands are positive: x's dims are validated before the first call.
int64_t checkedMultiply(int64_t a, int64_t b, std::string_view reason)
{
    if(a > std::numeric_limits<int64_t>::max() / b)
    {
        decline(reason);
    }
    return a * b;
}

void checkRowMajor(const TensorAttributes& tensor, std::string_view label, int64_t uid)
{
    const auto& dims = *tensor.dims();
    const auto& strides = *tensor.strides();
    int64_t expectedStride = 1;
    for(auto i = dims.size(); i > 0; --i)
    {
        const auto idx = i - 1;
        if(dims[idx] > 1 && strides[idx] != expectedStride)
        {
            decline(std::string(label) + " tensor (uid " + std::to_string(uid)
                    + ") must be packed row-major; channels-last, padded and overlapping layouts "
                      "are not supported");
        }
        expectedStride *= dims[idx];
    }
}

const TensorAttributes& lookupTensor(const TensorMap& tensorMap, int64_t uid)
{
    const auto it = tensorMap.find(uid);
    if(it == tensorMap.end())
    {
        decline("tensor " + std::to_string(uid) + " is not in the graph");
    }
    return *it->second;
}

struct TensorRole
{
    const TensorAttributes* tensor;
    const char* label;
    int64_t uid;
    bool isOutput;
};

hipdnn_plugin_sdk::ScalarOperand
    resolveEpsilon(const TensorMap& tensorMap, const TensorAttributes& epsilon, int64_t uid)
{
    if(!isPassByValueTensor(&epsilon))
    {
        decline("epsilon must be a pass-by-value scalar");
    }

    const auto* dims = epsilon.dims();
    // A present empty shape is a scalar too.
    if(dims == nullptr
       || !std::all_of(dims->begin(), dims->end(), [](auto dim) { return dim == 1; }))
    {
        decline("epsilon must be a single-element tensor");
    }

    const auto dataType = epsilon.data_type();
    if(dataType != DataType::FLOAT && dataType != DataType::DOUBLE && dataType != DataType::HALF
       && dataType != DataType::BFLOAT16)
    {
        decline("epsilon data type " + std::string(EnumNameDataType(dataType))
                + " is not supported");
    }
    hipdnn_plugin_sdk::ScalarOperand operand;
    try
    {
        operand = hipdnn_plugin_sdk::makeScalarOperand(tensorMap, uid, "Epsilon");
    }
    catch(const std::exception& e)
    {
        decline(std::string("epsilon is not a usable pass-by-value scalar: ") + e.what());
    }
    if(!operand.isRuntimeUserSupplied)
    {
        const double v = hipdnn_plugin_sdk::toDouble(operand.bakedDefault);
        if(std::isfinite(v)
           && std::fabs(v) > static_cast<double>(std::numeric_limits<float>::max()))
        {
            decline("epsilon is outside float range");
        }
    }
    return operand;
}

bool sameDims(const flatbuffers::Vector<int64_t>& lhs, const flatbuffers::Vector<int64_t>& rhs)
{
    return std::equal(lhs.begin(), lhs.end(), rhs.begin(), rhs.end());
}

bool isScaleShape(const flatbuffers::Vector<int64_t>& dims,
                  const flatbuffers::Vector<int64_t>& xDims,
                  flatbuffers::uoffset_t k)
{
    if(dims.size() < k || dims.size() > xDims.size())
    {
        return false;
    }
    const auto leading = dims.size() - k;
    for(flatbuffers::uoffset_t i = 0; i < leading; ++i)
    {
        if(dims[i] != 1)
        {
            return false;
        }
    }
    for(flatbuffers::uoffset_t i = 0; i < k; ++i)
    {
        if(dims[leading + i] != xDims[xDims.size() - k + i])
        {
            return false;
        }
    }
    return true;
}

bool isStatisticsShape(const flatbuffers::Vector<int64_t>& dims,
                       const flatbuffers::Vector<int64_t>& xDims,
                       flatbuffers::uoffset_t leading)
{
    if(dims.size() != xDims.size() && (leading == 0 || dims.size() != leading))
    {
        return false;
    }
    for(flatbuffers::uoffset_t i = 0; i < dims.size(); ++i)
    {
        if(dims[i] != (i < leading ? xDims[i] : 1))
        {
            return false;
        }
    }
    return true;
}

} // namespace

LayernormFwdConfig resolve(const IGraph& opGraph)
{
    if(opGraph.nodeCount() != 1)
    {
        decline("LayerNorm forward is served only as a single-node graph");
    }
    const auto& node = opGraph.getNode(0);
    if(node.attributes_type() != NodeAttributes::LayernormAttributes)
    {
        decline("graph contains unsupported node attributes");
    }
    if(opGraph.getGraph().is_override_shape_enabled())
    {
        decline("does not support override shapes");
    }
    if(node.compute_data_type() != DataType::FLOAT)
    {
        decline("only supports nodes with an fp32 compute_data_type");
    }

    const auto* const attributes = node.attributes_as_LayernormAttributes();
    if(attributes == nullptr)
    {
        throw std::invalid_argument("Node attributes are null");
    }
    const auto& attrs = *attributes;
    const auto& tensorMap = opGraph.getTensorMap();
    LayernormFwdConfig cfg{};
    cfg.xUid = attrs.x_tensor_uid();
    cfg.scaleUid = attrs.scale_tensor_uid();
    cfg.biasUid = attrs.bias_tensor_uid();
    cfg.yUid = attrs.y_tensor_uid();
    const auto epsilonUid = attrs.epsilon_tensor_uid();
    const auto& x = lookupTensor(tensorMap, cfg.xUid);
    const auto& scale = lookupTensor(tensorMap, cfg.scaleUid);
    const auto& bias = lookupTensor(tensorMap, cfg.biasUid);
    const auto& epsilon = lookupTensor(tensorMap, epsilonUid);
    const auto& y = lookupTensor(tensorMap, cfg.yUid);
    const auto meanUid = attrs.mean_tensor_uid();
    const auto* mean = meanUid.has_value() ? &lookupTensor(tensorMap, *meanUid) : nullptr;
    const auto invVarianceUid = attrs.inv_variance_tensor_uid();
    const auto* invVariance
        = invVarianceUid.has_value() ? &lookupTensor(tensorMap, *invVarianceUid) : nullptr;

    // Virtual statistics have no device binding and are not subject to device tensor checks.
    if(mean != nullptr && !mean->virtual_())
    {
        cfg.meanUid.emplace(*meanUid);
    }
    if(invVariance != nullptr && !invVariance->virtual_())
    {
        cfg.invVarianceUid.emplace(*invVarianceUid);
    }
    const std::array<TensorRole, 6> deviceRoles = {{
        {&x, "x", cfg.xUid, false},
        {&scale, "scale", cfg.scaleUid, false},
        {&bias, "bias", cfg.biasUid, false},
        {&y, "y", cfg.yUid, true},
        {cfg.meanUid ? mean : nullptr, "mean", cfg.meanUid.value_or(0), true},
        {cfg.invVarianceUid ? invVariance : nullptr,
         "inv_variance",
         cfg.invVarianceUid.value_or(0),
         true},
    }};
    for(const auto& role : deviceRoles)
    {
        if(role.tensor != nullptr && role.tensor->virtual_())
        {
            decline(std::string(role.label) + " tensor must be non-virtual");
        }
    }

    for(const auto& role : deviceRoles)
    {
        if(isPassByValueTensor(role.tensor))
        {
            decline(std::string(role.label) + " tensor must not be pass-by-value");
        }
    }
    for(const auto& role : deviceRoles)
    {
        if(role.tensor != nullptr && role.tensor->ragged_offset_tensor_uid().has_value())
        {
            decline(std::string(role.label) + " tensor must not be ragged");
        }
    }

    cfg.dataType = x.data_type();
    if(cfg.dataType != DataType::FLOAT && cfg.dataType != DataType::HALF
       && cfg.dataType != DataType::BFLOAT16)
    {
        decline("data type " + std::string(EnumNameDataType(cfg.dataType))
                + " is not supported (FLOAT, HALF, BFLOAT16)");
    }
    for(const auto& role : deviceRoles)
    {
        if(role.tensor != nullptr && role.tensor->data_type() != cfg.dataType)
        {
            decline(std::string(role.label)
                    + " must have x's data type (a known MIOpen limitation)");
        }
    }

    // Sharing a UID is safe for read-only operands.
    for(const auto& output : deviceRoles)
    {
        if(!output.isOutput || output.tensor == nullptr)
        {
            continue;
        }
        if(std::any_of(std::begin(deviceRoles), std::end(deviceRoles), [&](const auto& other) {
               return &other != &output && other.tensor != nullptr && other.uid == output.uid;
           }))
        {
            decline("outputs must not alias another tensor; in-place execution is not supported");
        }
    }

    cfg.epsilon = resolveEpsilon(tensorMap, epsilon, epsilonUid);

    for(const auto& role : deviceRoles)
    {
        if(role.tensor == nullptr)
        {
            continue;
        }
        const auto* dims = role.tensor->dims();
        const auto* strides = role.tensor->strides();
        if(dims == nullptr || strides == nullptr)
        {
            decline(std::string(role.label) + " tensor dims or strides are null");
        }
        if(dims->size() != strides->size())
        {
            decline(std::string(role.label) + " tensor dims and strides size mismatch");
        }
    }

    const auto& xDims = *x.dims();
    const auto rank = xDims.size();
    const auto normalizedDimCount = attrs.normalized_dim_count();
    if(normalizedDimCount < 1 || normalizedDimCount > static_cast<int64_t>(rank))
    {
        decline("normalized_dim_count " + std::to_string(normalizedDimCount)
                + " must be between 1 and the rank of x (" + std::to_string(rank) + ")");
    }
    const auto k = static_cast<flatbuffers::uoffset_t>(normalizedDimCount);
    const auto leading = rank - k;
    if(std::any_of(xDims.begin(), xDims.end(), [](int64_t dim) { return dim <= 0; }))
    {
        decline("x tensor has a non-positive dimension");
    }
    constexpr std::string_view ELEMENT_OVERFLOW = "x tensor element count overflows int64";
    cfg.outer = 1;
    cfg.inner = 1;
    for(flatbuffers::uoffset_t i = 0; i < rank; ++i)
    {
        auto& count = i < leading ? cfg.outer : cfg.inner;
        count = checkedMultiply(count, xDims[i], ELEMENT_OVERFLOW);
    }
    const auto elements = checkedMultiply(cfg.outer, cfg.inner, ELEMENT_OVERFLOW);
    const int64_t elementBytes = cfg.dataType == DataType::FLOAT ? 4 : 2;
    cfg.xyBytes = static_cast<size_t>(
        checkedMultiply(elements, elementBytes, "x tensor byte size overflows int64"));
    cfg.affineBytes = static_cast<size_t>(cfg.inner * elementBytes);
    cfg.statBytes = static_cast<size_t>(cfg.outer * elementBytes);

    if(!sameDims(*y.dims(), xDims))
    {
        decline("y must have x's dimensions");
    }
    const auto& scaleDims = *scale.dims();
    if(!isScaleShape(scaleDims, xDims, k))
    {
        decline("scale must be ones followed by x's last " + std::to_string(k) + " dims");
    }
    if(!sameDims(*bias.dims(), scaleDims))
    {
        decline("bias must have scale's dimensions");
    }
    if(cfg.meanUid && !isStatisticsShape(*mean->dims(), xDims, leading))
    {
        decline("mean must have x's leading dims followed by ones");
    }
    if(cfg.invVarianceUid && !isStatisticsShape(*invVariance->dims(), xDims, leading))
    {
        decline("inv_variance must have x's leading dims followed by ones");
    }

    // The shape checks bound each suffix product by x's checked element count.
    for(const auto& role : deviceRoles)
    {
        if(role.tensor != nullptr)
        {
            checkRowMajor(*role.tensor, role.label, role.uid);
        }
    }

    if(cfg.outer >= ROW_LIMIT)
    {
        decline("at most 4194303 rows are supported (a known MIOpen limitation)");
    }
    if(elements > MAX_ELEMENTS)
    {
        decline("at most 4294959104 elements are supported (a known MIOpen limitation)");
    }
    return cfg;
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

} // namespace miopen_plugin::layernorm_fwd_applicability
