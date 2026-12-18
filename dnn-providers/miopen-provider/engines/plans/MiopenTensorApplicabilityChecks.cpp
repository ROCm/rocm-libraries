// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include "engines/plans/MiopenTensorApplicabilityChecks.hpp"

#include <algorithm>
#include <exception>
#include <string>
#include <utility>
#include <vector>

#include <hipdnn_flatbuffers_sdk/utilities/ApplicabilityUtils.hpp>
#include <hipdnn_flatbuffers_sdk/utilities/FlatbufferUtils.hpp>
#include <hipdnn_plugin_sdk/PluginException.hpp>
#include <hipdnn_plugin_sdk/PluginLogging.hpp>

namespace miopen_plugin::tensor_applicability
{

std::optional<int64_t> elementByteSize(hipdnn_flatbuffers_sdk::data_objects::DataType dataType)
{
    using DataType = hipdnn_flatbuffers_sdk::data_objects::DataType;

    switch(dataType)
    {
    case DataType::UINT8:
    case DataType::INT8:
    case DataType::FP8_E4M3:
    case DataType::FP8_E5M2:
    case DataType::BOOLEAN:
    case DataType::FP8_E4M3_FNUZ:
    case DataType::FP8_E5M2_FNUZ:
        return 1;
    case DataType::HALF:
    case DataType::BFLOAT16:
        return 2;
    case DataType::FLOAT:
    case DataType::INT32:
        return 4;
    case DataType::DOUBLE:
    case DataType::INT64:
        return 8;
    case DataType::UNSET:
    case DataType::FP8_E8M0:
    case DataType::FP4_E2M1:
    case DataType::FP6_E2M3:
    case DataType::FP6_E3M2:
    case DataType::INT4:
    default:
        return std::nullopt;
    }
}

void validateNoRaggedTensors(const TensorMap& tensorMap)
{
    std::optional<int64_t> smallestNullUid;
    for(const auto& [uid, tensor] : tensorMap)
    {
        if(tensor == nullptr && (!smallestNullUid.has_value() || uid < *smallestNullUid))
        {
            smallestNullUid = uid;
        }
    }
    if(smallestNullUid.has_value())
    {
        throw hipdnn_plugin_sdk::HipdnnPluginException(
            HIPDNN_PLUGIN_STATUS_BAD_PARAM,
            "Tensor uid " + std::to_string(*smallestNullUid) + " is null in tensor map");
    }

    if(hipdnn_flatbuffers_sdk::utilities::hasNoRaggedTensorIds(tensorMap))
    {
        return;
    }

    auto raggedIds = hipdnn_flatbuffers_sdk::utilities::listUnsupportedRaggedTensorIds(tensorMap);
    std::sort(raggedIds.begin(), raggedIds.end());

    std::string uidList;
    for(const auto uid : raggedIds)
    {
        if(!uidList.empty())
        {
            uidList += ", ";
        }
        uidList += std::to_string(uid);
    }
    throw hipdnn_plugin_sdk::HipdnnPluginException(
        HIPDNN_PLUGIN_STATUS_BAD_PARAM,
        "Ragged tensors are not supported (tensor uid(s): " + uidList + ")");
}

void validateTensorAlignments(const TensorMap& tensorMap, int64_t minAlignment)
{
    if(minAlignment < 1)
    {
        throw hipdnn_plugin_sdk::HipdnnPluginException(HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
                                                       "Minimum tensor alignment must be positive");
    }

    std::optional<std::pair<int64_t, std::string>> firstFailure;
    const auto recordFailure = [&firstFailure](int64_t uid, std::string message) {
        if(!firstFailure.has_value() || uid < firstFailure->first)
        {
            firstFailure = std::make_pair(uid, std::move(message));
        }
    };

    for(const auto& [uid, tensor] : tensorMap)
    {
        if(tensor == nullptr)
        {
            recordFailure(uid, "Tensor uid " + std::to_string(uid) + " is null in tensor map");
            continue;
        }

        if(tensor->virtual_() || hipdnn_flatbuffers_sdk::utilities::isPassByValueTensor(tensor))
        {
            continue;
        }

        const auto elemBytes = elementByteSize(tensor->data_type());
        if(!elemBytes.has_value())
        {
            recordFailure(uid,
                          "Tensor uid " + std::to_string(uid)
                              + " has unsupported data type for byte alignment check");
            continue;
        }

        const int64_t required = std::max(minAlignment, *elemBytes);
        const int64_t alignment = tensor->alignment();
        if(alignment < required || (alignment % required) != 0)
        {
            recordFailure(uid,
                          "Tensor uid " + std::to_string(uid) + " byte alignment "
                              + std::to_string(alignment)
                              + " is not a positive multiple of the required "
                              + std::to_string(required) + " bytes");
        }
    }

    if(firstFailure.has_value())
    {
        throw hipdnn_plugin_sdk::HipdnnPluginException(HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                                                       firstFailure->second);
    }
}

bool isGraphRaggedAndAlignmentSupported(
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph& opGraph,
    int64_t minAlignment,
    const char* logPrefix)
{
    try
    {
        validateNoRaggedTensors(opGraph.getTensorMap());
        validateTensorAlignments(opGraph.getTensorMap(), minAlignment);
        return true;
    }
    catch(const std::exception& e)
    {
        HIPDNN_PLUGIN_LOG_INFO(logPrefix << e.what());
        return false;
    }
}

} // namespace miopen_plugin::tensor_applicability
