// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include "BackendEnumStringUtils.hpp"
#include "FlatbufferUtilities.hpp"
#include "Helpers.hpp"
#include "HipdnnException.hpp"
#include "cache/CacheConfig.hpp"
#include "cache/CacheStorePluginManager.hpp"
#include "cache/UnifiedCache.hpp"
#include "descriptors/BackendDescriptor.hpp"
#include "descriptors/DescriptorFactory.hpp"
#include "descriptors/ExecutionPlanDescriptor.hpp"
#include "descriptors/GraphDescriptor.hpp"
#include "descriptors/VariantDescriptor.hpp"
#include "handle/Handle.hpp"
#include "handle/HandleFactory.hpp"
#include "heuristics/DeviceProperties.hpp"
#include "heuristics/config/AutotuneCacheEnv.hpp"
#include "heuristics/config/AutotuneCacheKey.hpp"
#include "heuristics/config/AutotuneRankingStore.hpp"
#include "hipdnn_backend.h"
#include "logging/Logging.hpp"
#include "plugin/EnginePluginResourceManager.hpp"
#include "plugin/HeuristicPluginResourceManager.hpp"

#include <hipdnn_backend/version.h>
#include <hipdnn_data_sdk/utilities/EngineNames.hpp>
#include <hipdnn_data_sdk/utilities/StringUtil.hpp>
#include <hipdnn_flatbuffers_sdk/data_objects/serialized_graph_and_plan_generated.h>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/SerializedGraphContainer.hpp>
#include <hipdnn_plugin_sdk/FunctionNameMacro.hpp>

#include <algorithm>
#include <cstring>
#include <string_view>
#include <utility>
#include <vector>

using namespace hipdnn_backend;

#define LOG_API_ENTRY(format, ...) \
    HIPDNN_BACKEND_LOG_INFO("API called: [{}] " format, __func__, __VA_ARGS__)

#define LOG_API_SUCCESS(func_name, format, ...) \
    HIPDNN_BACKEND_LOG_INFO("API success: [{}] " format, func_name, __VA_ARGS__)

namespace
{
void throwIfInvalidDescriptor(hipdnnBackendDescriptor_t descriptor)
{
    if(descriptor == nullptr)
    {
        throw hipdnn_backend::HipdnnException(HIPDNN_STATUS_BAD_PARAM_NULL_POINTER,
                                              "hipdnnBackendDescriptor_t is nullptr");
    }

    if(!descriptor->isValid())
    {
        throw hipdnn_backend::HipdnnException(
            HIPDNN_STATUS_BAD_PARAM_NULL_POINTER,
            "hipdnnBackendDescriptor_t private_descriptor is nullptr");
    }
}

template <typename T>
void throwIfNull(T* value)
{
    if(value == nullptr)
    {
        throw hipdnn_backend::HipdnnException(HIPDNN_STATUS_BAD_PARAM_NULL_POINTER,
                                              "Null pointer provided to "
                                                  + std::string(HIPDNN_FUNCTION_NAME));
    }
}
} // namespace

HIPDNN_BACKEND_EXPORT hipdnnStatus_t hipdnnCreate(hipdnnHandle_t* handle)
{
    LOG_API_ENTRY("handle_ptr={:p}", static_cast<void*>(handle));

    return hipdnn_backend::tryCatch([&, apiName = __func__]() {
        throwIfNull(handle);

        hipdnn_backend::HandleFactory::createHandle(handle);

        LOG_API_SUCCESS(apiName, "createHandle={}", logPtr(*handle));
    });
}

HIPDNN_BACKEND_EXPORT hipdnnStatus_t hipdnnDestroy(hipdnnHandle_t handle)
{
    LOG_API_ENTRY("handle={}", logPtr(handle));

    return hipdnn_backend::tryCatch([&, apiName = __func__]() {
        throwIfNull(handle);

        // A handle released during process exit, after the plugins may have been torn down,
        // is left to the operating system.
        if(hipdnn_backend::plugin::EnginePluginResourceManager::isShuttingDown())
        {
            return;
        }

        delete handle;

        LOG_API_SUCCESS(apiName, "handle destroyed", "");
    });
}

HIPDNN_BACKEND_EXPORT hipdnnStatus_t hipdnnSetStream(hipdnnHandle_t handle, hipStream_t streamId)
{
    LOG_API_ENTRY("handle={}, streamId={:p}", logPtr(handle), static_cast<void*>(streamId));

    return hipdnn_backend::tryCatch([&, apiName = __func__]() {
        throwIfNull(handle);

        handle->setStream(streamId);
        hipdnn_backend::logging::logHipDeviceInfo(streamId);

        LOG_API_SUCCESS(apiName, "stream={:p}", static_cast<void*>(streamId));
    });
}

HIPDNN_BACKEND_EXPORT hipdnnStatus_t hipdnnGetStream(hipdnnHandle_t handle, hipStream_t* streamId)
{
    LOG_API_ENTRY("handle={}, streamId_ptr={:p}", logPtr(handle), static_cast<void*>(streamId));

    return hipdnn_backend::tryCatch([&, apiName = __func__]() {
        throwIfNull(handle);
        throwIfNull(streamId);

        *streamId = handle->getStream();

        LOG_API_SUCCESS(apiName, "retrieved_stream={:p}", static_cast<void*>(*streamId));
    });
}

HIPDNN_BACKEND_EXPORT hipdnnStatus_t hipdnnBackendCreateDescriptor(
    hipdnnBackendDescriptorType_t descriptorType, hipdnnBackendDescriptor_t* descriptor)
{
    LOG_API_ENTRY(
        "descriptorType={}, descriptor_ptr={:p}", descriptorType, static_cast<void*>(descriptor));

    return hipdnn_backend::tryCatch([&, apiName = __func__]() {
        hipdnn_backend::DescriptorFactory::create(descriptorType, descriptor);

        LOG_API_SUCCESS(apiName, "created_descriptor={}", logPtr(*descriptor));
    });
}

HIPDNN_BACKEND_EXPORT hipdnnStatus_t
    hipdnnBackendDestroyDescriptor(hipdnnBackendDescriptor_t descriptor)
{
    LOG_API_ENTRY("descriptor={}", logPtr(descriptor));

    return hipdnn_backend::tryCatch([&, apiName = __func__]() {
        throwIfInvalidDescriptor(descriptor);

        // A descriptor released during process exit may hold plugin objects; it is left to
        // the operating system.
        if(hipdnn_backend::plugin::EnginePluginResourceManager::isShuttingDown())
        {
            return;
        }

        hipdnn_backend::DescriptorFactory::destroy(descriptor);

        LOG_API_SUCCESS(apiName, "descriptor destroyed", "");
    });
}

HIPDNN_BACKEND_EXPORT hipdnnStatus_t hipdnnBackendExecute(hipdnnHandle_t handle,
                                                          hipdnnBackendDescriptor_t executionPlan,
                                                          hipdnnBackendDescriptor_t variantPack)
{
    LOG_API_ENTRY("handle={}, executionPlan={}, variantPack={}",
                  logPtr(handle),
                  logPtr(executionPlan),
                  logPtr(variantPack));

    return hipdnn_backend::tryCatch([&, apiName = __func__]() {
        throwIfNull(handle);
        throwIfInvalidDescriptor(executionPlan);
        throwIfInvalidDescriptor(variantPack);

        const auto plan = executionPlan->asDescriptor<ExecutionPlanDescriptor>();
        plan->validateExecutionDevice(*handle);

        handle->getPluginResourceManager()->executeOpGraph(executionPlan, variantPack);
        const auto executionCount = plan->recordExecution();

        LOG_API_SUCCESS(
            apiName, "executionPlan={}, executionCount={}", logPtr(executionPlan), executionCount);
    });
}

HIPDNN_BACKEND_EXPORT hipdnnStatus_t hipdnnBackendFinalize(hipdnnBackendDescriptor_t descriptor)
{
    LOG_API_ENTRY("descriptor={}", logPtr(descriptor));

    return hipdnn_backend::tryCatch([&, apiName = __func__]() {
        throwIfInvalidDescriptor(descriptor);

        descriptor->finalize();

        LOG_API_SUCCESS(apiName, "descriptor={}", logPtr(descriptor));
    });
}

HIPDNN_BACKEND_EXPORT hipdnnStatus_t
    hipdnnBackendGetAttribute(hipdnnBackendDescriptor_t descriptor,
                              hipdnnBackendAttributeName_t attributeName,
                              hipdnnBackendAttributeType_t attributeType,
                              int64_t requestedElementCount,
                              int64_t* elementCount,
                              void* arrayOfElements)
{
    LOG_API_ENTRY("descriptor={}, attributeName={}, attributeType={}, "
                  "requestedElementCount={}, elementCount_ptr={:p}, arrayOfElements_ptr={:p}",
                  logPtr(descriptor),
                  attributeName,
                  attributeType,
                  requestedElementCount,
                  static_cast<void*>(elementCount),
                  arrayOfElements);

    return hipdnn_backend::tryCatch([&, apiName = __func__]() {
        throwIfInvalidDescriptor(descriptor);
        THROW_IF_LT(requestedElementCount,
                    0,
                    HIPDNN_STATUS_BAD_PARAM,
                    "hipdnnBackendGetAttribute: requestedElementCount must not be negative");

        descriptor->getAttribute(
            attributeName, attributeType, requestedElementCount, elementCount, arrayOfElements);

        if(elementCount == nullptr)
        {
            LOG_API_SUCCESS(apiName, "status={}, elementCount_ptr=nullptr", HIPDNN_STATUS_SUCCESS);
        }
        else
        {
            LOG_API_SUCCESS(apiName,
                            "status={}, retrieved_elementCount={}",
                            HIPDNN_STATUS_SUCCESS,
                            *elementCount);
        }
    });
}

HIPDNN_BACKEND_EXPORT hipdnnStatus_t
    hipdnnBackendSetAttribute(hipdnnBackendDescriptor_t descriptor,
                              hipdnnBackendAttributeName_t attributeName,
                              hipdnnBackendAttributeType_t attributeType,
                              int64_t elementCount,
                              const void* arrayOfElements)
{
    LOG_API_ENTRY("descriptor={}, attributeName={}, attributeType={}, "
                  "elementCount={}, arrayOfElements_ptr={:p}",
                  logPtr(descriptor),
                  attributeName,
                  attributeType,
                  elementCount,
                  arrayOfElements);

    return hipdnn_backend::tryCatch([&, apiName = __func__]() {
        throwIfInvalidDescriptor(descriptor);
        THROW_IF_LT(elementCount,
                    0,
                    HIPDNN_STATUS_BAD_PARAM,
                    "hipdnnBackendSetAttribute: elementCount must not be negative");

        descriptor->setAttribute(attributeName, attributeType, elementCount, arrayOfElements);

        LOG_API_SUCCESS(apiName, "status={}", HIPDNN_STATUS_SUCCESS);
    });
}

HIPDNN_BACKEND_EXPORT hipdnnStatus_t hipdnnBackendCreateAndDeserializeGraph_ext(
    hipdnnBackendDescriptor_t* descriptor, const uint8_t* serializedGraph, size_t graphByteSize)
{
    LOG_API_ENTRY("descriptor_ptr={:p}, serializedGraph_ptr={:p}, graphByteSize={}",
                  static_cast<void*>(descriptor),
                  static_cast<const void*>(serializedGraph),
                  graphByteSize);

    return hipdnn_backend::tryCatch([&, apiName = __func__]() {
        if(hipdnn_backend::flatbuffer_utilities::isGraphAndPlanContainer(serializedGraph,
                                                                         graphByteSize))
        {
            const auto* container
                = hipdnn_backend::flatbuffer_utilities::verifyAndGetGraphAndPlanContainer(
                    serializedGraph, graphByteSize);
            const auto* graphBlob = container->graph_blob();

            // Reject a container with no graph, matching createGraphExt's
            // zero-byte-size HIPDNN_STATUS_BAD_PARAM behavior.
            THROW_IF_TRUE(graphBlob == nullptr || graphBlob->empty(),
                          HIPDNN_STATUS_BAD_PARAM,
                          "Serialized graph-and-plan container carries no graph.");
            hipdnn_backend::DescriptorFactory::createGraphExt(
                descriptor, graphBlob->data(), graphBlob->size());
        }
        else
        {
            hipdnn_backend::DescriptorFactory::createGraphExt(
                descriptor, serializedGraph, graphByteSize);
        }

        LOG_API_SUCCESS(apiName, "created_descriptor={}", logPtr(*descriptor));
    });
}

HIPDNN_BACKEND_EXPORT hipdnnStatus_t
    hipdnnBackendGetSerializedBinaryGraph_ext(hipdnnBackendDescriptor_t descriptor,
                                              size_t requestedByteSize,
                                              size_t* graphByteSize,
                                              uint8_t* serializedGraph)
{
    LOG_API_ENTRY("descriptor={}, requestedByteSize={}, graphByteSize_ptr={:p}, "
                  "serializedGraph_ptr={:p}",
                  logPtr(descriptor),
                  requestedByteSize,
                  static_cast<void*>(graphByteSize),
                  static_cast<void*>(serializedGraph));

    return hipdnn_backend::tryCatch([&, apiName = __func__]() {
        throwIfInvalidDescriptor(descriptor);
        throwIfNull(graphByteSize);

        const auto graphDesc = descriptor->asDescriptor<hipdnn_backend::GraphDescriptor>();
        graphDesc->buildSerializedGraph();
        const auto data = graphDesc->getSerializedGraph();

        *graphByteSize = data.size;

        if(serializedGraph != nullptr)
        {
            THROW_IF_LT(requestedByteSize,
                        data.size,
                        HIPDNN_STATUS_BAD_PARAM_SIZE_INSUFFICIENT,
                        "Requested buffer size (" + std::to_string(requestedByteSize)
                            + ") is smaller than the serialized graph size ("
                            + std::to_string(data.size) + ")");
            std::memcpy(serializedGraph, data.ptr, data.size);
        }

        LOG_API_SUCCESS(apiName, "graphByteSize={}", *graphByteSize);
    });
}

// NOTE: The JSON serialization path is slower than the binary path. Each call
// reconstructs the JSON from the cached binary buffer (binary -> unpack -> JSON).
HIPDNN_BACKEND_EXPORT hipdnnStatus_t
    hipdnnBackendGetSerializedJsonGraph_ext(hipdnnBackendDescriptor_t descriptor,
                                            size_t requestedByteSize,
                                            size_t* graphByteSize,
                                            char* serializedJsonGraph)
{
    LOG_API_ENTRY("descriptor={}, requestedByteSize={}, graphByteSize_ptr={:p}, "
                  "serializedJsonGraph_ptr={:p}",
                  logPtr(descriptor),
                  requestedByteSize,
                  static_cast<void*>(graphByteSize),
                  static_cast<void*>(serializedJsonGraph));

    return hipdnn_backend::tryCatch([&, apiName = __func__]() {
        throwIfInvalidDescriptor(descriptor);
        throwIfNull(graphByteSize);

        const auto graphDesc = descriptor->asDescriptor<hipdnn_backend::GraphDescriptor>();
        // buildSerializedGraph() populates the cached binary buffer (no-op if already cached).
        // getSerializedJsonGraph() then converts binary -> JSON on each call (not cached).
        graphDesc->buildSerializedGraph();
        const auto jsonStr = graphDesc->getSerializedJsonGraph();

        *graphByteSize = jsonStr.size() + 1;

        if(serializedJsonGraph != nullptr)
        {
            THROW_IF_LT(requestedByteSize,
                        jsonStr.size() + 1,
                        HIPDNN_STATUS_BAD_PARAM_SIZE_INSUFFICIENT,
                        "Requested buffer size (" + std::to_string(requestedByteSize)
                            + ") is smaller than the JSON graph size ("
                            + std::to_string(jsonStr.size() + 1) + ")");
            std::memcpy(serializedJsonGraph, jsonStr.c_str(), jsonStr.size() + 1);
        }

        LOG_API_SUCCESS(apiName, "graphByteSize={}", *graphByteSize);
    });
}

HIPDNN_BACKEND_EXPORT hipdnnStatus_t
    hipdnnBackendGetSerializedExecutionPlan_ext(hipdnnBackendDescriptor_t descriptor,
                                                size_t requestedByteSize,
                                                size_t* planByteSize,
                                                uint8_t* serializedPlan)
{
    LOG_API_ENTRY("descriptor={}, requestedByteSize={}, planByteSize_ptr={:p}, "
                  "serializedPlan_ptr={:p}",
                  logPtr(descriptor),
                  requestedByteSize,
                  static_cast<void*>(planByteSize),
                  static_cast<void*>(serializedPlan));

    return hipdnn_backend::tryCatch([&, apiName = __func__]() {
        throwIfInvalidDescriptor(descriptor);

        const auto executionPlanDesc
            = descriptor->asDescriptor<hipdnn_backend::ExecutionPlanDescriptor>();
        executionPlanDesc->serializeBackendPlan(requestedByteSize, planByteSize, serializedPlan);

        LOG_API_SUCCESS(apiName, "planByteSize={}", *planByteSize);
    });
}

HIPDNN_BACKEND_EXPORT hipdnnStatus_t hipdnnBackendGetSerializedBinaryGraphAndPlan_ext(
    hipdnnBackendDescriptor_t graphDescriptor,
    hipdnnBackendDescriptor_t executionPlanDescriptor,
    size_t requestedByteSize,
    size_t* blobByteSize,
    uint8_t* serializedBlob)
{
    LOG_API_ENTRY("graphDescriptor={}, executionPlanDescriptor={}, requestedByteSize={}, "
                  "blobByteSize_ptr={:p}, serializedBlob_ptr={:p}",
                  logPtr(graphDescriptor),
                  logPtr(executionPlanDescriptor),
                  requestedByteSize,
                  static_cast<void*>(blobByteSize),
                  static_cast<void*>(serializedBlob));

    return hipdnn_backend::tryCatch([&, apiName = __func__]() {
        throwIfInvalidDescriptor(graphDescriptor);
        throwIfNull(blobByteSize);

        const auto graphDesc = graphDescriptor->asDescriptor<hipdnn_backend::GraphDescriptor>();
        graphDesc->buildSerializedGraph();
        const auto graphData = graphDesc->getSerializedGraph();

        std::vector<uint8_t> planBytes;
        if(executionPlanDescriptor != nullptr)
        {
            throwIfInvalidDescriptor(executionPlanDescriptor);
            const auto executionPlanDesc
                = executionPlanDescriptor->asDescriptor<hipdnn_backend::ExecutionPlanDescriptor>();

            size_t planSize = 0;
            executionPlanDesc->serializeBackendPlan(0, &planSize, nullptr);
            planBytes.resize(planSize);
            executionPlanDesc->serializeBackendPlan(planSize, &planSize, planBytes.data());
        }

        const auto container
            = hipdnn_flatbuffers_sdk::flatbuffer_utilities::buildGraphAndPlanContainer(
                graphData.ptr, graphData.size, planBytes.data(), planBytes.size());

        *blobByteSize = container.size();

        if(serializedBlob != nullptr)
        {
            THROW_IF_LT(requestedByteSize,
                        container.size(),
                        HIPDNN_STATUS_BAD_PARAM_SIZE_INSUFFICIENT,
                        "Requested buffer size (" + std::to_string(requestedByteSize)
                            + ") is smaller than the serialized graph-and-plan size ("
                            + std::to_string(container.size()) + ")");
            std::memcpy(serializedBlob, container.data(), container.size());
        }

        LOG_API_SUCCESS(apiName, "blobByteSize={}", *blobByteSize);
    });
}

HIPDNN_BACKEND_EXPORT hipdnnStatus_t hipdnnBackendGetSerializedBinaryContents_ext(
    const uint8_t* serializedBlob, size_t blobByteSize, int* contentFlags)
{
    LOG_API_ENTRY("serializedBlob_ptr={:p}, blobByteSize={}, contentFlags_ptr={:p}",
                  static_cast<const void*>(serializedBlob),
                  blobByteSize,
                  static_cast<void*>(contentFlags));

    return hipdnn_backend::tryCatch([&, apiName = __func__]() {
        throwIfNull(serializedBlob);
        throwIfNull(contentFlags);

        *contentFlags = 0;

        if(hipdnn_backend::flatbuffer_utilities::isGraphAndPlanContainer(serializedBlob,
                                                                         blobByteSize))
        {
            const auto* container
                = hipdnn_backend::flatbuffer_utilities::verifyAndGetGraphAndPlanContainer(
                    serializedBlob, blobByteSize);

            if(container->graph_blob() != nullptr && !container->graph_blob()->empty())
            {
                *contentFlags |= HIPDNN_SERIALIZED_CONTENT_GRAPH;
            }
            if(container->plan_blob() != nullptr && !container->plan_blob()->empty())
            {
                *contentFlags |= HIPDNN_SERIALIZED_CONTENT_EXECUTION_PLAN;
            }
        }
        else
        {
            // No container identifier (or too short to be one): legacy bare-graph blob.
            *contentFlags = HIPDNN_SERIALIZED_CONTENT_GRAPH;
        }

        LOG_API_SUCCESS(apiName, "contentFlags={}", *contentFlags);
    });
}

HIPDNN_BACKEND_EXPORT hipdnnStatus_t
    hipdnnBackendCreateAndDeserializeExecutionPlan_ext(hipdnnHandle_t handle,
                                                       hipdnnBackendDescriptor_t* descriptor,
                                                       const uint8_t* serializedPlan,
                                                       size_t planByteSize)
{
    LOG_API_ENTRY("handle={}, descriptor_ptr={:p}, serializedPlan_ptr={:p}, planByteSize={}",
                  logPtr(handle),
                  static_cast<void*>(descriptor),
                  static_cast<const void*>(serializedPlan),
                  planByteSize);

    return hipdnn_backend::tryCatch([&, apiName = __func__]() {
        throwIfNull(handle);
        throwIfNull(descriptor);

        const uint8_t* planData = serializedPlan;
        size_t planDataSize = planByteSize;

        if(hipdnn_backend::flatbuffer_utilities::isGraphAndPlanContainer(serializedPlan,
                                                                         planByteSize))
        {
            const auto* container
                = hipdnn_backend::flatbuffer_utilities::verifyAndGetGraphAndPlanContainer(
                    serializedPlan, planByteSize);
            const auto* planBlob = container->plan_blob();

            THROW_IF_TRUE(planBlob == nullptr || planBlob->empty(),
                          HIPDNN_STATUS_BAD_PARAM,
                          "Serialized graph-and-plan container carries no execution plan.");
            planData = planBlob->data();
            planDataSize = planBlob->size();
        }

        const auto executionPlanDesc = std::make_shared<hipdnn_backend::ExecutionPlanDescriptor>();
        executionPlanDesc->deserializeBackendPlan(
            handle->getPluginResourceManager(), planData, planDataSize);
        executionPlanDesc->recordDevice(*handle);
        *descriptor = HipdnnBackendDescriptor::packDescriptor(executionPlanDesc);

        LOG_API_SUCCESS(apiName, "created_descriptor={}", logPtr(*descriptor));
    });
}

HIPDNN_BACKEND_EXPORT hipdnnStatus_t hipdnnBackendCreateAndDeserializeJsonGraph_ext(
    hipdnnBackendDescriptor_t* descriptor, const char* jsonGraph, size_t jsonByteSize)
{
    LOG_API_ENTRY("descriptor_ptr={:p}, jsonGraph_ptr={:p}, jsonByteSize={}",
                  static_cast<void*>(descriptor),
                  static_cast<const void*>(jsonGraph),
                  jsonByteSize);

    return hipdnn_backend::tryCatch([&, apiName = __func__]() {
        hipdnn_backend::DescriptorFactory::createGraphFromJsonExt(
            descriptor, jsonGraph, jsonByteSize);

        LOG_API_SUCCESS(apiName, "created_descriptor={}", logPtr(*descriptor));
    });
}

HIPDNN_BACKEND_EXPORT const char* hipdnnGetErrorString(hipdnnStatus_t status)
{
    LOG_API_ENTRY("status={}", status);

    return hipdnn_backend::hipdnnGetStatusString(status);
}

HIPDNN_BACKEND_EXPORT void hipdnnGetLastErrorString(char* message, size_t maxSize)
{
    LOG_API_ENTRY("message_ptr={:p}, maxSize={}", static_cast<void*>(message), maxSize);
    // Ignore status since API doesn't return it.
    // We still want to catch and log if the user provides incorrect parameters.
    const auto _ = hipdnn_backend::tryCatch([&, apiName = __func__] {
        throwIfNull(message);

        if(maxSize == 0)
        {
            throw hipdnn_backend::HipdnnException(HIPDNN_STATUS_BAD_PARAM, "maxSize is 0");
        }

        hipdnn_data_sdk::utilities::copyMaxSizeWithNullTerminator(
            message, hipdnn_backend::LastErrorManager::getLastError(), maxSize);

        // Clear the error after retrieval
        hipdnn_backend::LastErrorManager::clearLastError();

        LOG_API_SUCCESS(apiName, "set_error_message={:p}", static_cast<void*>(message));
    });
}

HIPDNN_BACKEND_EXPORT void hipdnnPeekLastErrorString_ext(char* message, size_t maxSize)
{
    LOG_API_ENTRY("message_ptr={:p}, maxSize={}", static_cast<void*>(message), maxSize);
    // Ignore status since API doesn't return it.
    // We still want to catch and log if the user provides incorrect parameters.
    const auto _ = hipdnn_backend::tryCatch([&, apiName = __func__] {
        throwIfNull(message);

        if(maxSize == 0)
        {
            throw hipdnn_backend::HipdnnException(HIPDNN_STATUS_BAD_PARAM, "maxSize is 0");
        }

        // Get the error without clearing it (preserves pre-existing behavior)
        hipdnn_data_sdk::utilities::copyMaxSizeWithNullTerminator(
            message, hipdnn_backend::LastErrorManager::getLastError(), maxSize);

        LOG_API_SUCCESS(apiName, "set_error_message={:p}", static_cast<void*>(message));
    });
}

HIPDNN_BACKEND_EXPORT void hipdnnLoggingCallback_ext(hipdnnSeverity_t severity, const char* msg)
{
    hipdnn_backend::logging::backendLoggingCallback(severity, msg);
}

HIPDNN_BACKEND_EXPORT hipdnnStatus_t hipdnnSetEnginePluginPaths_ext(
    size_t numPaths, const char* const* pluginPaths, hipdnnPluginLoadingMode_ext_t loadingMode)
{
    LOG_API_ENTRY("numPaths={}, pluginPaths_ptr={:p}, loadingMode={}",
                  numPaths,
                  static_cast<const void*>(pluginPaths),
                  loadingMode);

    return hipdnn_backend::tryCatch([&, apiName = __func__] {
        if(numPaths > 0)
        {
            throwIfNull(pluginPaths);
        }

        std::vector<std::filesystem::path> pathsVec;
        pathsVec.reserve(numPaths);

        for(size_t i = 0; i < numPaths; ++i)
        {
            throwIfNull(pluginPaths[i]);
            pathsVec.emplace_back(pluginPaths[i]);
        }

        hipdnn_backend::plugin::EnginePluginResourceManager::setPluginPaths(pathsVec, loadingMode);
        LOG_API_SUCCESS(apiName, "set_plugin_paths={}", loadingMode);
        return HIPDNN_STATUS_SUCCESS;
    });
}

HIPDNN_BACKEND_EXPORT hipdnnStatus_t hipdnnSetHeuristicPluginPaths_ext(
    size_t numPaths, const char* const* pluginPaths, hipdnnPluginLoadingMode_ext_t loadingMode)
{
    LOG_API_ENTRY("numPaths={}, pluginPaths_ptr={:p}, loadingMode={}",
                  numPaths,
                  static_cast<const void*>(pluginPaths),
                  loadingMode);

    return hipdnn_backend::tryCatch([&, apiName = __func__] {
        if(numPaths > 0)
        {
            throwIfNull(pluginPaths);
        }

        std::vector<std::filesystem::path> pathsVec;
        pathsVec.reserve(numPaths);

        for(size_t i = 0; i < numPaths; ++i)
        {
            throwIfNull(pluginPaths[i]);
            pathsVec.emplace_back(pluginPaths[i]);
        }

        hipdnn_backend::plugin::HeuristicPluginResourceManager::setPluginPaths(pathsVec,
                                                                               loadingMode);
        LOG_API_SUCCESS(apiName, "set_heuristic_plugin_paths={}", loadingMode);
        return HIPDNN_STATUS_SUCCESS;
    });
}

HIPDNN_BACKEND_EXPORT hipdnnStatus_t hipdnnSetCachePluginPaths_ext(
    size_t numPaths, const char* const* pluginPaths, hipdnnPluginLoadingMode_ext_t loadingMode)
{
    LOG_API_ENTRY("numPaths={}, pluginPaths_ptr={:p}, loadingMode={}",
                  numPaths,
                  static_cast<const void*>(pluginPaths),
                  loadingMode);

    return hipdnn_backend::tryCatch([&, apiName = __func__] {
        if(numPaths > 0)
        {
            throwIfNull(pluginPaths);
        }

        std::vector<std::filesystem::path> pathsVec;
        pathsVec.reserve(numPaths);

        for(size_t i = 0; i < numPaths; ++i)
        {
            throwIfNull(pluginPaths[i]);
            pathsVec.emplace_back(pluginPaths[i]);
        }

        {
            const std::lock_guard<std::mutex> handleLock(hipdnnHandle::lifecycleMutex());
            hipdnn_backend::cache::CacheStorePluginManager::defaultInstance().setPluginPaths(
                pathsVec, loadingMode, hipdnnHandle::hasActiveHandles());
        }
        LOG_API_SUCCESS(apiName, "set_cache_plugin_paths={}", loadingMode);
        return HIPDNN_STATUS_SUCCESS;
    });
}

HIPDNN_BACKEND_EXPORT hipdnnStatus_t
    hipdnnSetPluginUnloadMode_ext(hipdnnPluginUnloadingMode_ext_t unloadingMode)
{
    LOG_API_ENTRY("unloadingMode={}", unloadingMode);

    return hipdnn_backend::tryCatch([&, apiName = __func__] {
        // Apply to both plugin resource managers so the public ABI behaves
        // uniformly regardless of plugin kind.
        hipdnn_backend::plugin::EnginePluginResourceManager::setPluginUnloadingMode(unloadingMode);
        hipdnn_backend::plugin::HeuristicPluginResourceManager::setPluginUnloadingMode(
            unloadingMode);
        LOG_API_SUCCESS(apiName, "set_plugin_unloading_mode={}", unloadingMode);
        return HIPDNN_STATUS_SUCCESS;
    });
}

HIPDNN_BACKEND_EXPORT hipdnnStatus_t hipdnnGetLoadedEnginePluginPaths_ext(hipdnnHandle_t handle,
                                                                          size_t* numPluginPaths,
                                                                          char** pluginPaths,
                                                                          size_t* maxStringLen)
{
    LOG_API_ENTRY(
        "handle={:p}, numPluginPaths_ptr={:p}, pluginPaths_ptr={:p}, maxStringLen_ptr={:p}",
        static_cast<void*>(handle),
        static_cast<void*>(numPluginPaths),
        static_cast<const void*>(pluginPaths),
        static_cast<void*>(maxStringLen));

    return hipdnn_backend::tryCatch([&, apiName = __func__] {
        throwIfNull(handle);
        throwIfNull(numPluginPaths);
        throwIfNull(maxStringLen);

        handle->getPluginResourceManager()->getLoadedPluginFiles(
            numPluginPaths, pluginPaths, maxStringLen);

        LOG_API_SUCCESS(apiName,
                        "retrieved_numPluginPaths={}, retrieved_maxStringLen={}",
                        *numPluginPaths,
                        *maxStringLen);
    });
}

HIPDNN_BACKEND_EXPORT hipdnnStatus_t hipdnnGetLoadedCachePluginPaths_ext(size_t* numPluginPaths,
                                                                         char** pluginPaths,
                                                                         size_t* maxStringLen)
{
    LOG_API_ENTRY("numPluginPaths_ptr={:p}, pluginPaths_ptr={:p}, maxStringLen_ptr={:p}",
                  static_cast<void*>(numPluginPaths),
                  static_cast<const void*>(pluginPaths),
                  static_cast<void*>(maxStringLen));

    return hipdnn_backend::tryCatch([&, apiName = __func__] {
        throwIfNull(numPluginPaths);
        throwIfNull(maxStringLen);

        hipdnn_backend::cache::CacheStorePluginManager::defaultInstance().getLoadedPluginFiles(
            numPluginPaths, pluginPaths, maxStringLen);

        LOG_API_SUCCESS(apiName,
                        "retrieved_numPluginPaths={}, retrieved_maxStringLen={}",
                        *numPluginPaths,
                        *maxStringLen);
    });
}

// NOLINTBEGIN(readability-identifier-naming) - C API function
HIPDNN_BACKEND_EXPORT hipdnnStatus_t
    hipdnnSetUserLogCallback_ext(hipdnnUserLogCallback_t callback,
                                 hipdnnSeverity_t minLevel,
                                 hipdnnLogCallbackMode_t mode,
                                 hipdnnUserLogCallbackHandle_t userHandle)
// NOLINTEND(readability-identifier-naming)
{
    return hipdnn_backend::logging::setUserLogCallback(callback, minLevel, mode, userHandle);
}

HIPDNN_BACKEND_EXPORT hipdnnStatus_t hipdnnBackendSetGlobalLogLevel_ext(hipdnnSeverity_t level)
{
    // Validate log level
    if(level != HIPDNN_SEV_INFO && level != HIPDNN_SEV_WARN && level != HIPDNN_SEV_ERROR
       && level != HIPDNN_SEV_FATAL && level != HIPDNN_SEV_OFF)
    {
        return hipdnn_backend::LastErrorManager::setLastError(
            HIPDNN_STATUS_BAD_PARAM,
            "hipdnnBackendSetGlobalLogLevel_ext: invalid log level "
                + std::to_string(static_cast<int>(level)));
    }

    return hipdnn_backend::logging::setGlobalLogLevel(level);
}

HIPDNN_BACKEND_EXPORT hipdnnStatus_t hipdnnBackendGetGlobalLogLevel_ext(hipdnnSeverity_t* level)
{
    if(level == nullptr)
    {
        return hipdnn_backend::LastErrorManager::setLastError(
            HIPDNN_STATUS_BAD_PARAM, "hipdnnBackendGetGlobalLogLevel_ext: level must not be null");
    }

    return hipdnn_backend::logging::getGlobalLogLevel(*level);
}

HIPDNN_BACKEND_EXPORT hipdnnStatus_t hipdnnGetEngineCount_ext(hipdnnHandle_t handle,
                                                              size_t* numEngines)
{
    LOG_API_ENTRY("handle={:p}, numEngines_ptr={:p}",
                  static_cast<void*>(handle),
                  static_cast<void*>(numEngines));

    return hipdnn_backend::tryCatch([&, apiName = __func__] {
        throwIfNull(handle);
        throwIfNull(numEngines);

        *numEngines = handle->getEngineCount();

        LOG_API_SUCCESS(apiName, "retrieved_numEngines={}", *numEngines);
    });
}

HIPDNN_BACKEND_EXPORT hipdnnStatus_t hipdnnGetEngineInfo_ext(hipdnnHandle_t handle,
                                                             size_t engineIndex,
                                                             int64_t* engineId,
                                                             char* engineName,
                                                             size_t* engineNameLen,
                                                             char* pluginName,
                                                             size_t* pluginNameLen,
                                                             char* version,
                                                             size_t* versionLen,
                                                             char* type,
                                                             size_t* typeLen)
{
    LOG_API_ENTRY("handle={:p}, engineIndex={}, engineId_ptr={:p}, engineName_ptr={:p}, "
                  "pluginName_ptr={:p}, version_ptr={:p}, type_ptr={:p}",
                  static_cast<void*>(handle),
                  engineIndex,
                  static_cast<void*>(engineId),
                  static_cast<void*>(engineName),
                  static_cast<void*>(pluginName),
                  static_cast<void*>(version),
                  static_cast<void*>(type));

    return hipdnn_backend::tryCatch([&, apiName = __func__] {
        throwIfNull(handle);
        throwIfNull(engineNameLen);
        throwIfNull(pluginNameLen);
        throwIfNull(versionLen);
        throwIfNull(typeLen);

        auto infos = handle->getEngineInfos();
        if(engineIndex >= infos.size())
        {
            throw HipdnnException(HIPDNN_STATUS_BAD_PARAM,
                                  "Engine index " + std::to_string(engineIndex) + " out of range ("
                                      + std::to_string(infos.size()) + " engines loaded).");
        }

        const auto& info = infos[engineIndex];

        if(engineId != nullptr)
        {
            *engineId = info.engineId;
        }

        const size_t requiredEngineNameLen = info.engineName.size() + 1;
        const size_t requiredPluginNameLen = info.pluginName.size() + 1;
        const size_t requiredVersionLen = info.version.size() + 1;
        const size_t requiredTypeLen = info.type.size() + 1;

        if(engineName == nullptr || pluginName == nullptr || version == nullptr || type == nullptr)
        {
            *engineNameLen = requiredEngineNameLen;
            *pluginNameLen = requiredPluginNameLen;
            *versionLen = requiredVersionLen;
            *typeLen = requiredTypeLen;
            return;
        }

        if(*engineNameLen < requiredEngineNameLen || *pluginNameLen < requiredPluginNameLen
           || *versionLen < requiredVersionLen || *typeLen < requiredTypeLen)
        {
            throw HipdnnException(HIPDNN_STATUS_BAD_PARAM, "Insufficient buffer space provided.");
        }

        hipdnn_data_sdk::utilities::copyMaxSizeWithNullTerminator(
            engineName, info.engineName.c_str(), *engineNameLen);
        hipdnn_data_sdk::utilities::copyMaxSizeWithNullTerminator(
            pluginName, info.pluginName.c_str(), *pluginNameLen);
        hipdnn_data_sdk::utilities::copyMaxSizeWithNullTerminator(
            version, info.version.c_str(), *versionLen);
        hipdnn_data_sdk::utilities::copyMaxSizeWithNullTerminator(
            type, info.type.c_str(), *typeLen);

        LOG_API_SUCCESS(apiName,
                        "engine[{}]: engineId={}, engineName={}, pluginName={}, version={}, "
                        "type={}",
                        engineIndex,
                        info.engineId,
                        info.engineName,
                        info.pluginName,
                        info.version,
                        info.type);
    });
}

HIPDNN_BACKEND_EXPORT hipdnnStatus_t hipdnnGetEngineIdByName_ext(hipdnnHandle_t handle,
                                                                 const char* engineName,
                                                                 int64_t* engineId)
{
    LOG_API_ENTRY("handle={:p}, engineName_ptr={:p}, engineId_ptr={:p}",
                  static_cast<void*>(handle),
                  static_cast<const void*>(engineName),
                  static_cast<void*>(engineId));

    return hipdnn_backend::tryCatch([&, apiName = __func__] {
        throwIfNull(handle);
        throwIfNull(engineName);
        throwIfNull(engineId);

        const auto resolved = handle->findEngineIdByName(engineName);
        if(!resolved.has_value())
        {
            throw HipdnnException(HIPDNN_STATUS_NOT_SUPPORTED,
                                  std::string("No loaded engine is named '") + engineName + "'.");
        }

        *engineId = *resolved;

        LOG_API_SUCCESS(apiName, "engineName={}, engineId={}", engineName, *engineId);
    });
}

HIPDNN_BACKEND_EXPORT hipdnnStatus_t hipdnnGetEngineNameById_ext(hipdnnHandle_t handle,
                                                                 int64_t engineId,
                                                                 char* engineName,
                                                                 size_t* engineNameLen)
{
    LOG_API_ENTRY("handle={:p}, engineId={}, engineName_ptr={:p}, engineNameLen_ptr={:p}",
                  static_cast<void*>(handle),
                  engineId,
                  static_cast<void*>(engineName),
                  static_cast<void*>(engineNameLen));

    return hipdnn_backend::tryCatch([&, apiName = __func__] {
        throwIfNull(handle);
        throwIfNull(engineNameLen);

        const auto resolved = handle->findEngineNameById(engineId);
        if(!resolved.has_value())
        {
            throw HipdnnException(HIPDNN_STATUS_NOT_SUPPORTED,
                                  "No loaded engine has ID "
                                      + hipdnn_data_sdk::utilities::formatEngineIdHex(engineId)
                                      + ".");
        }

        const size_t requiredEngineNameLen = resolved->size() + 1;

        if(engineName == nullptr)
        {
            *engineNameLen = requiredEngineNameLen;
            return;
        }

        if(*engineNameLen < requiredEngineNameLen)
        {
            throw HipdnnException(HIPDNN_STATUS_BAD_PARAM, "Insufficient buffer space provided.");
        }

        hipdnn_data_sdk::utilities::copyMaxSizeWithNullTerminator(
            engineName, resolved->c_str(), *engineNameLen);

        LOG_API_SUCCESS(apiName, "engineId={}, engineName={}", engineId, *resolved);
    });
}

HIPDNN_BACKEND_EXPORT hipdnnStatus_t hipdnnGetHeuristicPolicyCount_ext(hipdnnHandle_t handle,
                                                                       size_t* numPolicies)
{
    LOG_API_ENTRY("handle={:p}, numPolicies_ptr={:p}",
                  static_cast<void*>(handle),
                  static_cast<void*>(numPolicies));

    return hipdnn_backend::tryCatch([&, apiName = __func__] {
        throwIfNull(handle);
        throwIfNull(numPolicies);

        const auto policyInfos
            = handle->getHeuristicPluginResourceManager()->getHeuristicPolicyInfos();
        *numPolicies = policyInfos.size();

        LOG_API_SUCCESS(apiName, "retrieved_numPolicies={}", *numPolicies);
    });
}

HIPDNN_BACKEND_EXPORT hipdnnStatus_t hipdnnGetHeuristicPolicyInfo_ext(hipdnnHandle_t handle,
                                                                      size_t policyIndex,
                                                                      int64_t* policyId,
                                                                      char* policyName,
                                                                      size_t* policyNameLen,
                                                                      char* pluginName,
                                                                      size_t* pluginNameLen,
                                                                      char* pluginVersion,
                                                                      size_t* pluginVersionLen,
                                                                      char* apiVersion,
                                                                      size_t* apiVersionLen)
{
    LOG_API_ENTRY("handle={:p}, policyIndex={}, policyId_ptr={:p}, policyName_ptr={:p}, "
                  "pluginName_ptr={:p}, pluginVersion_ptr={:p}, apiVersion_ptr={:p}",
                  static_cast<void*>(handle),
                  policyIndex,
                  static_cast<void*>(policyId),
                  static_cast<void*>(policyName),
                  static_cast<void*>(pluginName),
                  static_cast<void*>(pluginVersion),
                  static_cast<void*>(apiVersion));

    return hipdnn_backend::tryCatch([&, apiName = __func__] {
        throwIfNull(handle);
        throwIfNull(policyNameLen);
        throwIfNull(pluginNameLen);
        throwIfNull(pluginVersionLen);
        throwIfNull(apiVersionLen);

        // Built from an unordered_map; ordering is unspecified and may change
        // between calls. If a stable enumeration is ever required, an explicit
        // ordering must be applied here rather than relied on from the source map.
        auto policyInfos = handle->getHeuristicPluginResourceManager()->getHeuristicPolicyInfos();
        if(policyIndex >= policyInfos.size())
        {
            throw HipdnnException(HIPDNN_STATUS_BAD_PARAM,
                                  "Policy index " + std::to_string(policyIndex) + " out of range ("
                                      + std::to_string(policyInfos.size()) + " policies loaded).");
        }

        const auto& info = policyInfos[policyIndex];

        if(policyId != nullptr)
        {
            *policyId = info.policyId;
        }

        const size_t requiredPolicyNameLen = info.policyName.size() + 1;
        const size_t requiredPluginNameLen = info.pluginName.size() + 1;
        const size_t requiredPluginVersionLen = info.pluginVersion.size() + 1;
        const size_t requiredApiVersionLen = info.apiVersion.size() + 1;

        // Query mode: return required sizes
        if(policyName == nullptr || pluginName == nullptr || pluginVersion == nullptr
           || apiVersion == nullptr)
        {
            *policyNameLen = requiredPolicyNameLen;
            *pluginNameLen = requiredPluginNameLen;
            *pluginVersionLen = requiredPluginVersionLen;
            *apiVersionLen = requiredApiVersionLen;
            return;
        }

        // Retrieve mode: check buffer sizes
        if(*policyNameLen < requiredPolicyNameLen || *pluginNameLen < requiredPluginNameLen
           || *pluginVersionLen < requiredPluginVersionLen
           || *apiVersionLen < requiredApiVersionLen)
        {
            throw HipdnnException(HIPDNN_STATUS_BAD_PARAM, "Insufficient buffer space provided.");
        }

        hipdnn_data_sdk::utilities::copyMaxSizeWithNullTerminator(
            policyName, info.policyName.c_str(), *policyNameLen);
        hipdnn_data_sdk::utilities::copyMaxSizeWithNullTerminator(
            pluginName, info.pluginName.c_str(), *pluginNameLen);
        hipdnn_data_sdk::utilities::copyMaxSizeWithNullTerminator(
            pluginVersion, info.pluginVersion.c_str(), *pluginVersionLen);
        hipdnn_data_sdk::utilities::copyMaxSizeWithNullTerminator(
            apiVersion, info.apiVersion.c_str(), *apiVersionLen);

        LOG_API_SUCCESS(apiName,
                        "policy[{}]: policyId={}, policyName={}, pluginName={}, "
                        "pluginVersion={}, apiVersion={}",
                        policyIndex,
                        info.policyId,
                        info.policyName,
                        info.pluginName,
                        info.pluginVersion,
                        info.apiVersion);
    });
}

HIPDNN_BACKEND_EXPORT hipdnnStatus_t
    hipdnnBackendWriteEngineRankingResults_ext(hipdnnHandle_t handle,
                                               hipdnnBackendDescriptor_t graphDescriptor,
                                               const int64_t* engineIdsInRankOrder,
                                               size_t engineIdCount,
                                               hipdnnAutotuneCacheWriteOutcome_ext_t* outcome)
{
    LOG_API_ENTRY("handle={}, graphDescriptor={}, engineIdsInRankOrder_ptr={:p}, engineIdCount={}",
                  logPtr(handle),
                  logPtr(graphDescriptor),
                  static_cast<const void*>(engineIdsInRankOrder),
                  engineIdCount);

    return hipdnn_backend::tryCatch([&, apiName = __func__]() {
        throwIfNull(handle);

        if(outcome != nullptr)
        {
            *outcome = HIPDNN_AUTOTUNE_CACHE_WRITE_WRITTEN;
        }

        // Runs before all other validation: a disabled cache must never read or write.
        if(hipdnn_backend::heuristics::config::exactCacheDisabled())
        {
            HIPDNN_BACKEND_LOG_INFO(
                "hipdnnBackendWriteEngineRankingResults_ext: exact-match autotune cache "
                "disabled via HIPDNN_DISABLE_EXACT_ENGINE_CACHE; declining write.");
            if(outcome != nullptr)
            {
                *outcome = HIPDNN_AUTOTUNE_CACHE_WRITE_DECLINED_DISABLED;
            }
            return;
        }

        throwIfInvalidDescriptor(graphDescriptor);

        // Declines rather than failing the caller's run on any cache problem below.
        if(!graphDescriptor->isFinalized())
        {
            HIPDNN_BACKEND_LOG_INFO(
                "hipdnnBackendWriteEngineRankingResults_ext: graph descriptor is not "
                "finalized; declining write.");
            if(outcome != nullptr)
            {
                *outcome = HIPDNN_AUTOTUNE_CACHE_WRITE_DECLINED_UNKEYABLE_OR_UNFINALIZED;
            }
            return;
        }

        if(engineIdsInRankOrder == nullptr || engineIdCount == 0)
        {
            HIPDNN_BACKEND_LOG_INFO(
                "hipdnnBackendWriteEngineRankingResults_ext: no engine ranking provided; "
                "declining write.");
            if(outcome != nullptr)
            {
                *outcome = HIPDNN_AUTOTUNE_CACHE_WRITE_DECLINED_NO_ENGINES;
            }
            return;
        }

        const auto graphDesc = graphDescriptor->asDescriptor<hipdnn_backend::GraphDescriptor>();

        try
        {
            const hipdnnPluginConstData_t serializedGraph = graphDesc->getSerializedGraph();

            const auto devProps = hipdnn_backend::heuristics::queryDeviceProperties(handle);
            const auto devicePropsSerialized
                = hipdnn_backend::heuristics::serializeDeviceProperties(devProps);
            const hipdnnPluginConstData_t devicePropsWrapper
                = hipdnn_backend::heuristics::wrapSerializedDeviceProperties(devicePropsSerialized);

            const auto cacheKey = hipdnn_backend::heuristics::config::deriveCacheKey(
                serializedGraph, devicePropsWrapper);
            if(!cacheKey.has_value())
            {
                HIPDNN_BACKEND_LOG_WARN(
                    "hipdnnBackendWriteEngineRankingResults_ext: graph is unkeyable; "
                    "declining write.");
                if(outcome != nullptr)
                {
                    *outcome = HIPDNN_AUTOTUNE_CACHE_WRITE_DECLINED_UNKEYABLE_OR_UNFINALIZED;
                }
                return;
            }

            const std::vector<int64_t> order(engineIdsInRankOrder,
                                             engineIdsInRankOrder + engineIdCount);

            // Report what the store actually did. The optimistic WRITTEN set at entry is a
            // default for the paths that never reach here; a record identical to one already on
            // disk writes nothing, and saying otherwise would make the outcome a lie precisely
            // where a caller is relying on it to tell writes apart from no-ops.
            const auto writeStatus = hipdnn_backend::heuristics::config::exactCacheStore().put(
                *cacheKey, {}, order, order);
            if(outcome != nullptr)
            {
                switch(writeStatus)
                {
                case hipdnn_backend::heuristics::config::RankingWriteStatus::WRITTEN:
                    *outcome = HIPDNN_AUTOTUNE_CACHE_WRITE_WRITTEN;
                    break;
                case hipdnn_backend::heuristics::config::RankingWriteStatus::UNCHANGED:
                    *outcome = HIPDNN_AUTOTUNE_CACHE_WRITE_UNCHANGED;
                    break;
                case hipdnn_backend::heuristics::config::RankingWriteStatus::UNAVAILABLE:
                    // The shard could not be opened, locked, or read. The cache is best-effort,
                    // so this stays a success with a decline rather than an error.
                    *outcome = HIPDNN_AUTOTUNE_CACHE_WRITE_DECLINED_UNKEYABLE_OR_UNFINALIZED;
                    break;
                default:
                    break;
                }
            }

            LOG_API_SUCCESS(apiName, "wrote engine ranking with {} engines", engineIdCount);
        }
        catch(const std::exception& e)
        {
            HIPDNN_BACKEND_LOG_WARN(
                "hipdnnBackendWriteEngineRankingResults_ext: failed to write engine ranking "
                "({}); declining write.",
                e.what());
            if(outcome != nullptr)
            {
                *outcome = HIPDNN_AUTOTUNE_CACHE_WRITE_DECLINED_UNKEYABLE_OR_UNFINALIZED;
            }
        }
    });
}

HIPDNN_BACKEND_EXPORT hipdnnStatus_t hipdnnGetVersion_ext(const char** version)
{
    return hipdnn_backend::tryCatch([&]() {
        throwIfNull(version);
        *version = HIPDNN_BACKEND_VERSION_STRING;
    });
}

HIPDNN_BACKEND_EXPORT const char* hipdnnVersionString_ext()
{
    return HIPDNN_BACKEND_VERSION_STRING;
}

HIPDNN_BACKEND_EXPORT hipdnnStatus_t hipdnnBackendGetCacheBackendCount_ext(size_t* count)
{
    LOG_API_ENTRY("count_ptr={:p}", static_cast<void*>(count));

    return hipdnn_backend::tryCatch([&, apiName = __func__] {
        throwIfNull(count);

        const auto infos
            = hipdnn_backend::cache::CacheStorePluginManager::defaultInstance().getBackendInfos();
        *count = infos.size();

        LOG_API_SUCCESS(apiName, "retrieved_count={}", *count);
    });
}

HIPDNN_BACKEND_EXPORT hipdnnStatus_t
    hipdnnBackendGetCacheBackendInfo_ext(size_t backendIndex, hipdnnCacheBackendInfo_ext_t* info)
{
    LOG_API_ENTRY("backendIndex={}, info_ptr={:p}", backendIndex, static_cast<void*>(info));

    return hipdnn_backend::tryCatch([&, apiName = __func__] {
        throwIfNull(info);

        const size_t callerSize = info->structSize;
        if(callerSize < HIPDNN_CACHE_BACKEND_INFO_EXT_V1_SIZE)
        {
            throw HipdnnException(
                HIPDNN_STATUS_BAD_PARAM,
                "hipdnnCacheBackendInfo_ext_t structSize is smaller than required.");
        }
        if(info->reserved != 0)
        {
            throw HipdnnException(HIPDNN_STATUS_BAD_PARAM,
                                  "hipdnnCacheBackendInfo_ext_t reserved field must be 0.");
        }
        if((info->schemes == nullptr && info->schemesBufLen != 0)
           || (info->pluginName == nullptr && info->pluginNameLen != 0)
           || (info->pluginVersion == nullptr && info->pluginVersionLen != 0)
           || (info->apiVersion == nullptr && info->apiVersionLen != 0))
        {
            throw HipdnnException(
                HIPDNN_STATUS_BAD_PARAM_NULL_POINTER,
                "hipdnnCacheBackendInfo_ext_t has non-zero buffer length with a null buffer.");
        }

        const auto infos
            = hipdnn_backend::cache::CacheStorePluginManager::defaultInstance().getBackendInfos();
        if(backendIndex >= infos.size())
        {
            throw HipdnnException(HIPDNN_STATUS_BAD_PARAM,
                                  "Cache backend index " + std::to_string(backendIndex)
                                      + " out of range (" + std::to_string(infos.size())
                                      + " backends available).");
        }

        const auto& desc = infos[backendIndex];

        std::string packedSchemes;
        size_t schemeCount = 0;
        const std::string_view rawSchemes(desc.schemes);
        size_t start = 0;
        while(start <= rawSchemes.size())
        {
            const auto end = std::min(rawSchemes.find(';', start), rawSchemes.size());
            if(end > start)
            {
                packedSchemes.append(rawSchemes.substr(start, end - start));
                packedSchemes.push_back('\0');
                ++schemeCount;
            }
            start = end + 1;
        }
        if(packedSchemes.empty())
        {
            packedSchemes.push_back('\0');
        }

        const size_t requiredSchemesBufLen = packedSchemes.size();
        const size_t requiredPluginNameLen = desc.pluginName.size() + 1;
        const size_t requiredPluginVersionLen = desc.pluginVersion.size() + 1;
        const size_t requiredApiVersionLen = desc.apiVersion.size() + 1;

        const size_t inputSchemesCap = info->schemesBufLen;
        const size_t inputPluginNameCap = info->pluginNameLen;
        const size_t inputPluginVersionCap = info->pluginVersionLen;
        const size_t inputApiVersionCap = info->apiVersionLen;

        info->structSize = std::min(callerSize, sizeof(hipdnnCacheBackendInfo_ext_t));
        info->isBuiltIn = desc.isBuiltIn ? 1 : 0;
        info->schemeCount = schemeCount;
        info->schemesBufLen = requiredSchemesBufLen;
        info->pluginNameLen = requiredPluginNameLen;
        info->pluginVersionLen = requiredPluginVersionLen;
        info->apiVersionLen = requiredApiVersionLen;

        if((info->schemes != nullptr && inputSchemesCap < requiredSchemesBufLen)
           || (info->pluginName != nullptr && inputPluginNameCap < requiredPluginNameLen)
           || (info->pluginVersion != nullptr && inputPluginVersionCap < requiredPluginVersionLen)
           || (info->apiVersion != nullptr && inputApiVersionCap < requiredApiVersionLen))
        {
            throw HipdnnException(HIPDNN_STATUS_BAD_PARAM_SIZE_INSUFFICIENT,
                                  "Insufficient buffer space provided.");
        }

        if(info->schemes != nullptr)
        {
            std::memcpy(info->schemes, packedSchemes.data(), requiredSchemesBufLen);
        }
        if(info->pluginName != nullptr)
        {
            std::memcpy(info->pluginName, desc.pluginName.c_str(), requiredPluginNameLen);
        }
        if(info->pluginVersion != nullptr)
        {
            std::memcpy(info->pluginVersion, desc.pluginVersion.c_str(), requiredPluginVersionLen);
        }
        if(info->apiVersion != nullptr)
        {
            std::memcpy(info->apiVersion, desc.apiVersion.c_str(), requiredApiVersionLen);
        }

        LOG_API_SUCCESS(apiName,
                        "backend[{}]: schemes={}, pluginName={}",
                        backendIndex,
                        desc.schemes,
                        desc.pluginName);
    });
}

HIPDNN_BACKEND_EXPORT hipdnnStatus_t
    hipdnnBackendSetCacheConfig_ext(const hipdnnCacheConfig_ext_t* config)
{
    LOG_API_ENTRY("config_ptr={:p}", static_cast<const void*>(config));

    return hipdnn_backend::tryCatch([&, apiName = __func__] {
        throwIfNull(config);
        if(config->structSize < HIPDNN_CACHE_CONFIG_EXT_V1_SIZE)
        {
            throw HipdnnException(HIPDNN_STATUS_BAD_PARAM,
                                  "hipdnnCacheConfig_ext_t structSize is smaller than required.");
        }
        if(config->reserved != 0)
        {
            throw HipdnnException(HIPDNN_STATUS_BAD_PARAM,
                                  "hipdnnCacheConfig_ext_t reserved field must be 0.");
        }
        if((config->flags & ~HIPDNN_CACHE_CONFIG_V1_KNOWN_FLAGS) != 0)
        {
            throw HipdnnException(HIPDNN_STATUS_NOT_SUPPORTED,
                                  "hipdnnCacheConfig_ext_t contains unsupported flag bits.");
        }

        const bool hasPersistenceDisabled
            = (config->flags & HIPDNN_CACHE_CONFIG_HAS_PERSISTENCE_DISABLED) != 0;
        const bool hasStoreUrl = (config->flags & HIPDNN_CACHE_CONFIG_HAS_STORE_URL) != 0;
        const bool hasMaxSizeBytes = (config->flags & HIPDNN_CACHE_CONFIG_HAS_MAX_SIZE_BYTES) != 0;
        const bool hasMaxEntries = (config->flags & HIPDNN_CACHE_CONFIG_HAS_MAX_ENTRIES) != 0;

        if((!hasPersistenceDisabled && config->persistenceDisabled != 0)
           || (!hasStoreUrl && config->storeUrl != nullptr)
           || (!hasMaxSizeBytes && config->maxSizeBytes != 0)
           || (!hasMaxEntries && config->maxEntries != 0))
        {
            throw HipdnnException(
                HIPDNN_STATUS_BAD_PARAM,
                "hipdnnCacheConfig_ext_t specifies a non-zero/non-null field without its HAS_* "
                "presence flag.");
        }
        if((hasMaxSizeBytes && config->maxSizeBytes == 0)
           || (hasMaxEntries && config->maxEntries == 0))
        {
            throw HipdnnException(
                HIPDNN_STATUS_BAD_PARAM,
                "hipdnnCacheConfig_ext_t maxSizeBytes and maxEntries must be non-zero when their "
                "HAS_* flag is set.");
        }

        hipdnn_backend::cache::ProgrammaticCacheConfig next;
        if(hasPersistenceDisabled)
        {
            next.persistenceDisabled = (config->persistenceDisabled != 0);
        }
        if(hasStoreUrl && config->storeUrl != nullptr && config->storeUrl[0] != '\0')
        {
            next.storeUrl = hipdnn_data_sdk::utilities::trim(config->storeUrl);
            if(!next.storeUrl.empty())
            {
                const auto sep = next.storeUrl.find("://");
                if(sep != std::string::npos)
                {
                    const auto scheme = hipdnn_backend::cache::parseStoreScheme(next.storeUrl);
                    if(scheme.empty())
                    {
                        throw HipdnnException(HIPDNN_STATUS_BAD_PARAM,
                                              "Invalid cache store URL scheme.");
                    }
                    if(scheme == "file")
                    {
                        bool badAuthority = false;
                        const auto parsed = hipdnn_backend::cache::parseFileStoreUrl(next.storeUrl,
                                                                                     &badAuthority);
                        if(!parsed || parsed->empty())
                        {
                            throw HipdnnException(
                                HIPDNN_STATUS_BAD_PARAM,
                                badAuthority
                                    ? "Unsupported non-local authority in file:// cache store URL."
                                    : "Empty or unexpandable path in file:// cache store URL.");
                        }
                    }
                    else if(!next.persistenceDisabled
                            && !hipdnn_backend::cache::CacheStorePluginManager::defaultInstance()
                                    .hasSchemeForUrl(next.storeUrl))
                    {
                        throw HipdnnException(HIPDNN_STATUS_NOT_SUPPORTED,
                                              "No loaded cache-store plugin serves scheme '"
                                                  + scheme + "'.");
                    }
                }
            }
        }
        if(hasMaxSizeBytes)
        {
            next.maxBytes = config->maxSizeBytes;
        }
        if(hasMaxEntries)
        {
            next.maxEntries = config->maxEntries;
        }

        {
            const std::lock_guard<std::mutex> handleLock(hipdnnHandle::lifecycleMutex());
            hipdnn_backend::cache::setProgrammaticCacheConfig(next,
                                                              hipdnnHandle::hasActiveHandles());
        }

        LOG_API_SUCCESS(apiName,
                        "disabled={}, storeUrl={}",
                        next.persistenceDisabled,
                        hipdnn_backend::cache::redactStoreUrl(next.storeUrl));
    });
}

HIPDNN_BACKEND_EXPORT hipdnnStatus_t
    hipdnnBackendGetCacheConfig_ext(hipdnnEffectiveCacheConfig_ext_t* config)
{
    LOG_API_ENTRY("config_ptr={:p}", static_cast<void*>(config));

    return hipdnn_backend::tryCatch([&, apiName = __func__] {
        throwIfNull(config);

        const size_t callerSize = config->structSize;
        if(callerSize < HIPDNN_EFFECTIVE_CACHE_CONFIG_EXT_V1_SIZE)
        {
            throw HipdnnException(
                HIPDNN_STATUS_BAD_PARAM,
                "hipdnnEffectiveCacheConfig_ext_t structSize is smaller than required.");
        }
        if((config->activeScheme == nullptr && config->activeSchemeLen != 0)
           || (config->effectiveStoreUrl == nullptr && config->effectiveStoreUrlLen != 0))
        {
            throw HipdnnException(HIPDNN_STATUS_BAD_PARAM_NULL_POINTER,
                                  "hipdnnEffectiveCacheConfig_ext_t has non-zero buffer length "
                                  "with a null buffer.");
        }

        const auto info = hipdnn_backend::cache::UnifiedCache::instance().info();

        std::string scheme;
        std::string resolvedUrl;
        if(!info.persistenceDisabled && info.storeOpened)
        {
            if(!info.storeUrl.empty())
            {
                scheme = hipdnn_backend::cache::parseStoreScheme(info.storeUrl);
                resolvedUrl = hipdnn_backend::cache::redactStoreUrl(info.storeUrl);
            }
            else if(info.l1Root.has_value())
            {
                scheme = "file";
                resolvedUrl = "file://" + info.l1Root->u8string();
            }
        }

        const size_t requiredSchemeLen = scheme.size() + 1;
        const size_t requiredUrlLen = resolvedUrl.size() + 1;
        const size_t inputSchemeCap = config->activeSchemeLen;
        const size_t inputUrlCap = config->effectiveStoreUrlLen;

        config->structSize = std::min(callerSize, sizeof(hipdnnEffectiveCacheConfig_ext_t));
        config->flags = HIPDNN_CACHE_CONFIG_HAS_PERSISTENCE_DISABLED
                        | HIPDNN_CACHE_CONFIG_HAS_MAX_SIZE_BYTES
                        | HIPDNN_CACHE_CONFIG_HAS_MAX_ENTRIES
                        | (resolvedUrl.empty() ? UINT64_C(0) : HIPDNN_CACHE_CONFIG_HAS_STORE_URL);
        config->persistenceDisabled = info.persistenceDisabled ? 1 : 0;
        config->overriddenByEnv = hipdnn_backend::cache::isCacheConfigOverriddenByEnv() ? 1 : 0;
        config->maxSizeBytes = info.maxBytes;
        config->maxEntries = info.maxEntries;
        config->activeSchemeLen = requiredSchemeLen;
        config->effectiveStoreUrlLen = requiredUrlLen;

        if((config->activeScheme != nullptr && inputSchemeCap < requiredSchemeLen)
           || (config->effectiveStoreUrl != nullptr && inputUrlCap < requiredUrlLen))
        {
            throw HipdnnException(HIPDNN_STATUS_BAD_PARAM_SIZE_INSUFFICIENT,
                                  "Insufficient buffer space provided.");
        }

        if(config->activeScheme != nullptr)
        {
            std::memcpy(config->activeScheme, scheme.c_str(), requiredSchemeLen);
        }
        if(config->effectiveStoreUrl != nullptr)
        {
            std::memcpy(config->effectiveStoreUrl, resolvedUrl.c_str(), requiredUrlLen);
        }

        LOG_API_SUCCESS(apiName, "activeScheme={}, storeUrl={}", scheme, resolvedUrl);
    });
}
