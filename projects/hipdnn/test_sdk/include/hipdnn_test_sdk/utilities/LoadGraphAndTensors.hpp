// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <hipdnn_data_sdk/logging/Logger.hpp>
#include <hipdnn_data_sdk/utilities/Tensor.hpp>
#include <hipdnn_data_sdk/utilities/Visitor.hpp>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/GraphWrapper.hpp>
#include <optional>
#ifndef HIPDNN_FLATBUFFERS_SDK_SKIP_JSON_LIB
#include <hipdnn_flatbuffers_sdk/utilities/json/Graph.hpp>
#endif
#include <hipdnn_plugin_sdk/PluginApiDataTypes.h>
#include <hipdnn_test_sdk/utilities/CpuFpReferenceValidation.hpp>
#include <hipdnn_test_sdk/utilities/FlatbufferDatatypeMapping.hpp>
#include <hipdnn_test_sdk/utilities/RaggedLengthUids.hpp>
#include <hipdnn_test_sdk/utilities/detail/FlatbufferTensorAttributesUtils.hpp>
#include <hipdnn_test_sdk/utilities/detail/TensorFileUtils.hpp>
#include <type_traits>
#include <variant>

namespace hipdnn_test_sdk::utilities
{

inline std::shared_ptr<hipdnn_data_sdk::utilities::ITensor> tensorFromFileAndAttributes(
    const std::filesystem::path& filepath,
    const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& attributes)
{
    auto tensor = hipdnn_test_sdk::detail::createTensorFromAttribute(attributes);
    hipdnn_test_sdk::detail::fillTensorFromFile(*tensor, filepath);

    return tensor;
}

inline std::shared_ptr<hipdnn_data_sdk::utilities::ITensor> raggedTensorFromFileAndAttributes(
    const std::filesystem::path& filepath,
    const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& attributes,
    std::shared_ptr<hipdnn_data_sdk::utilities::ITensor> offset,
    const std::shared_ptr<hipdnn_data_sdk::utilities::ITensor>& lengths = nullptr)
{
    auto tensor = hipdnn_test_sdk::detail::createRaggedTensorFromAttributeAndOffset(
        attributes, std::move(offset), lengths);
    hipdnn_test_sdk::detail::fillTensorFromFile(*tensor, filepath);

    return tensor;
}

/// Backward-compatible lookup of the per-batch seq_len tensor of ragged tensor `uid`
/// (raggedLengthUids), or null when the tensor's node has no length tensor.
inline std::shared_ptr<hipdnn_data_sdk::utilities::ITensor> findRaggedLengths(
    const std::unordered_map<int64_t, int64_t>& lengthUids,
    const std::unordered_map<int64_t, std::shared_ptr<hipdnn_data_sdk::utilities::ITensor>>&
        tensorMap,
    int64_t uid)
{
    const auto lengthUidIt = lengthUids.find(uid);
    if(lengthUidIt == lengthUids.end())
    {
        return nullptr;
    }
    const auto lengthIt = tensorMap.find(lengthUidIt->second);
    if(lengthIt == tensorMap.end())
    {
        throw std::runtime_error("Error in findRaggedLengths(): ragged tensor "
                                 + std::to_string(uid) + " references missing seq_len tensor "
                                 + std::to_string(lengthUidIt->second));
    }
    return lengthIt->second;
}

/// The per-batch length tensor of ragged tensor `uid` (raggedLengthSpecs), or null when the
/// tensor's node has no length tensor. When `isCumulative` is set, materializes a [B, 1, 1, 1]
/// INT32 tensor with `clamp(cu[b + 1] - cu[b], 0, maxSeq)` (or `>= 0` when `maxSeq` is unset).
inline std::shared_ptr<hipdnn_data_sdk::utilities::ITensor> findRaggedLengths(
    const std::unordered_map<int64_t, RaggedLengthUid>& lengthUids,
    const std::unordered_map<int64_t, std::shared_ptr<hipdnn_data_sdk::utilities::ITensor>>&
        tensorMap,
    int64_t uid,
    std::optional<int64_t> maxSeq = std::nullopt)
{
    const auto lengthUidIt = lengthUids.find(uid);
    if(lengthUidIt == lengthUids.end())
    {
        return nullptr;
    }
    const auto lengthIt = tensorMap.find(lengthUidIt->second.uid);
    if(lengthIt == tensorMap.end())
    {
        throw std::runtime_error("Error in findRaggedLengths(): ragged tensor "
                                 + std::to_string(uid) + " references missing seq_len tensor "
                                 + std::to_string(lengthUidIt->second.uid));
    }
    if(!lengthUidIt->second.isCumulative)
    {
        return lengthIt->second;
    }
    auto* cuTensor
        = dynamic_cast<hipdnn_data_sdk::utilities::TensorBase<int32_t>*>(lengthIt->second.get());
    if(cuTensor == nullptr || cuTensor->dims().empty() || cuTensor->dims()[0] < 2)
    {
        throw std::runtime_error("Error in findRaggedLengths(): cu_seq_len tensor "
                                 + std::to_string(lengthUidIt->second.uid)
                                 + " must be INT32 with at least 2 entries");
    }
    const int64_t batch = cuTensor->dims()[0] - 1;
    auto lengths = std::make_shared<hipdnn_data_sdk::utilities::Tensor<int32_t>>(
        std::vector<int64_t>{batch, 1, 1, 1});
    std::vector<int64_t> idx(cuTensor->dims().size(), 0);
    for(int64_t b = 0; b < batch; ++b)
    {
        idx[0] = b;
        const auto cuCurr = static_cast<int64_t>(cuTensor->getHostValue(idx));
        idx[0] = b + 1;
        const auto cuNext = static_cast<int64_t>(cuTensor->getHostValue(idx));
        int64_t len = std::max<int64_t>(0, cuNext - cuCurr);
        if(maxSeq.has_value())
        {
            len = std::min(len, *maxSeq);
        }
        lengths->setHostValue(static_cast<int32_t>(len), {b, 0, 0, 0});
    }
    return lengths;
}

struct GraphAndTensorMap
{
    flatbuffers::DetachedBuffer graphBuffer;
    std::unordered_map<int64_t, std::shared_ptr<hipdnn_data_sdk::utilities::ITensor>> tensorMap;
    std::vector<int64_t> outputTensorUids;

    const hipdnn_flatbuffers_sdk::data_objects::Graph& graph() const
    {
        return *hipdnn_flatbuffers_sdk::data_objects::GetGraph(graphBuffer.data());
    }

    hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper createGraphWrapper() const
    {
        return hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper{graphBuffer.data(),
                                                                          graphBuffer.size()};
    }

    std::vector<hipdnnPluginDeviceBuffer_t> deviceBuffers()
    {
        std::vector<hipdnnPluginDeviceBuffer_t> deviceBuffers;

        for(auto& [uid, tensor] : tensorMap)
        {
            const hipdnnPluginDeviceBuffer_t deviceBuffer{uid, tensor->rawDeviceData()};
            deviceBuffers.push_back(deviceBuffer);
        }
        return deviceBuffers;
    }

    std::unordered_map<int64_t, std::shared_ptr<hipdnn_data_sdk::utilities::ITensor>>
        extractAndClearOutputTensorData()
    {
        std::unordered_map<int64_t, std::shared_ptr<hipdnn_data_sdk::utilities::ITensor>>
            outputTensorMap;

        auto tensorAttributeMap = createGraphWrapper().getTensorMap();
        const auto lengthUids = raggedLengthSpecs(graph());
        for(const int64_t uid : outputTensorUids)
        {
            const auto* attributes = tensorAttributeMap[uid];
            auto& outputTensorPtr = tensorMap[uid];

            if(const auto offsetUid = attributes->ragged_offset_tensor_uid(); offsetUid.has_value())
            {
                std::shared_ptr<hipdnn_data_sdk::utilities::ITensor> zeroedTensorPtr
                    = hipdnn_test_sdk::detail::createRaggedTensorFromAttributeAndOffset(
                        *attributes,
                        tensorMap.at(offsetUid.value()),
                        findRaggedLengths(lengthUids,
                                          tensorMap,
                                          uid,
                                          attributes->dims() != nullptr
                                                  && attributes->dims()->size() > 2
                                              ? std::optional<int64_t>(attributes->dims()->Get(2))
                                              : std::nullopt));
                zeroedTensorPtr->fillTensorWithValue(0.f);
                std::swap(zeroedTensorPtr, outputTensorPtr);
                outputTensorMap[uid] = std::move(zeroedTensorPtr);
                continue;
            }

            auto zeroedTensorPtr = std::visit(
                [&](auto dataType) {
                    using DataType = decltype(dataType);
                    auto tensorPtr = std::shared_ptr<hipdnn_data_sdk::utilities::ITensor>(
                        new hipdnn_data_sdk::utilities::Tensor<DataType>(
                            outputTensorPtr->dims(), outputTensorPtr->strides()));
                    tensorPtr->fillTensorWithValue(0.f);
                    return tensorPtr;
                },
                hipdnn_test_sdk::utilities::datatypeToNativeVariant(attributes->data_type()));

            std::swap(zeroedTensorPtr, outputTensorPtr);

            outputTensorMap[uid] = std::move(zeroedTensorPtr);
        }

        return outputTensorMap;
    }

    bool validateTensors(
        std::unordered_map<int64_t, std::shared_ptr<hipdnn_data_sdk::utilities::ITensor>>&
            referenceTensors,
        float absTolerance,
        float relTolerance)
    {
        auto tensorAttributeMap = createGraphWrapper().getTensorMap();

        for(auto& mapPair : referenceTensors)
        {
            auto uid = mapPair.first;
            auto& referenceTensorPtr = mapPair.second;

            const auto dataType = tensorAttributeMap[uid]->data_type();
            const auto validatorFunc = hipdnn_data_sdk::utilities::Visitor{
                [&](auto dataType) {
                    using DataType = decltype(dataType);
                    if constexpr(std::is_same_v<DataType, bool>)
                    {
                        return CpuIntReferenceValidation<bool>{}.allClose(*referenceTensorPtr,
                                                                          *tensorMap.at(uid));
                    }
                    else
                    {
                        return CpuFpReferenceValidation<DataType>{absTolerance, relTolerance}
                            .allClose(*referenceTensorPtr, *tensorMap.at(uid));
                    }
                },
                [&](int) {
                    throw std::runtime_error("validateTensors: Cannot validate integer tensors");
                    return false;
                }};
            const bool passedValidation = std::visit(
                validatorFunc, hipdnn_test_sdk::utilities::datatypeToNativeVariant(dataType));
            if(!passedValidation)
            {
                return false;
            }
        }

        return true;
    }

    std::unordered_map<int64_t, void*> hostBufferMap()
    {
        std::unordered_map<int64_t, void*> bufferMap;
        for(auto& [uid, tensor] : tensorMap)
        {
            bufferMap[uid] = tensor->rawHostData();
        }

        return bufferMap;
    }
};

#ifndef HIPDNN_FLATBUFFERS_SDK_SKIP_JSON_LIB

inline std::vector<int64_t> getOutputTensorUidsFromGraph(nlohmann::json graph)
{
    std::vector<int64_t> outputTensorUids;

    for(const auto& node : graph.at("nodes"))
    {
        for(auto& [name, value] : node.at("outputs").items())
        {
            if(name.find("_tensor_uid") == std::string::npos || value.is_null())
            {
                continue;
            }

            outputTensorUids.push_back(value.get<int64_t>());
        }
    }

    return outputTensorUids;
}

inline GraphAndTensorMap loadGraphAndTensors(const std::filesystem::path& path)
{
    auto basePath = path;
    basePath.replace_extension();

    const nlohmann::json graphJson = [](const auto& path) {
        std::ifstream graphFileStream(path);
        if(!graphFileStream)
        {
            throw std::runtime_error("Error in loadGraphAndTensors(): file could not be opened "
                                     + path.string());
        }
        return nlohmann::json::parse(graphFileStream);
    }(path);

    flatbuffers::FlatBufferBuilder graphBuilder;
    const auto graphOffset
        = hipdnn_flatbuffers_sdk::json::to<hipdnn_flatbuffers_sdk::data_objects::Graph>(
            graphBuilder, graphJson);
    graphBuilder.Finish(graphOffset);

    auto graph = hipdnn_flatbuffers_sdk::data_objects::GetGraph(graphBuilder.GetBufferPointer());

    const auto outputTensorUids = getOutputTensorUidsFromGraph(graphJson);

    std::unordered_map<int64_t, std::shared_ptr<hipdnn_data_sdk::utilities::ITensor>> tensorMap;

    if(graph->tensors() == nullptr || graph->tensors()->empty())
    {
        throw std::runtime_error("Graph needs to include at least one tensor");
    }

    std::vector<const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes*> raggedTensors;

    for(auto attributes : *graph->tensors())
    {
        if(attributes->ragged_offset_tensor_uid().has_value())
        {
            raggedTensors.push_back(attributes);
            continue;
        }

        const auto tensorPath
            = basePath.string() + ".tensor" + std::to_string(attributes->uid()) + ".bin";
        tensorMap[attributes->uid()] = tensorFromFileAndAttributes(tensorPath, *attributes);
    }

    const auto lengthUids = raggedLengthSpecs(*graph);

    for(auto attributes : raggedTensors)
    {
        const auto raggedOffsetId = attributes->ragged_offset_tensor_uid().value();
        const auto offsetIt = tensorMap.find(raggedOffsetId);
        if(offsetIt == tensorMap.end())
        {
            throw std::runtime_error(
                "Error in loadGraphAndTensors(): ragged tensor " + std::to_string(attributes->uid())
                + " references missing offset tensor " + std::to_string(raggedOffsetId));
        }
        const auto tensorPath
            = basePath.string() + ".tensor" + std::to_string(attributes->uid()) + ".bin";
        tensorMap[attributes->uid()] = raggedTensorFromFileAndAttributes(
            tensorPath,
            *attributes,
            offsetIt->second,
            findRaggedLengths(lengthUids,
                              tensorMap,
                              attributes->uid(),
                              attributes->dims() != nullptr && attributes->dims()->size() > 2
                                  ? std::optional<int64_t>(attributes->dims()->Get(2))
                                  : std::nullopt));
    }

    return {graphBuilder.Release(), std::move(tensorMap), outputTensorUids};
}

#endif // HIPDNN_FLATBUFFERS_SDK_SKIP_JSON_LIB

}
