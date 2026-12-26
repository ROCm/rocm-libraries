// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include "ExecutionPlanDescriptor.hpp"
#include "BackendEnumStringUtils.hpp"
#include "DescriptorAttributeUtils.hpp"
#include "EngineConfigDescriptor.hpp"
#include "EngineDescriptor.hpp"
#include "GraphDescriptor.hpp"
#include "HipdnnBackendDescriptorType.h"
#include "HipdnnException.hpp"
#include "VariantDescriptor.hpp"
#include "handle/Handle.hpp"
#include <algorithm>
#include <cstring>
#include <flatbuffers/flatbuffer_builder.h>
#include <flatbuffers/verifier.h>
#include <hip/hip_runtime.h>
#include <hipdnn_flatbuffers_sdk/data_objects/execution_plan_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_flatbuffers_sdk/utilities/Uuid.hpp>
#include <mutex>
#include <spdlog/fmt/fmt.h>
#include <vector>

namespace hipdnn_backend
{
namespace
{
constexpr uint32_t PLAN_SERIALIZATION_VERSION = 2;

// The plan version that introduced the parallel tensor_alignments vector. Plans
// serialized by older binaries (version < this) predate the field and carry no
// alignments; they are still deserialized for backward compatibility.
constexpr uint32_t PLAN_VERSION_WITH_TENSOR_ALIGNMENTS = 2;

// Per-tensor identity extracted from the serialized graph. The two vectors are
// parallel: alignments[i] is the required device-pointer byte alignment of the
// tensor whose uid is uids[i].
struct TensorIdentities
{
    std::vector<int64_t> uids;
    std::vector<int64_t> alignments;
    std::vector<int64_t> requiredTensorUids;
};

TensorIdentities collectTensorIdentities(const GraphDescriptor& graph)
{
    const auto serializedGraph = graph.getSerializedGraph();
    if(serializedGraph.ptr == nullptr || serializedGraph.size == 0)
    {
        return {};
    }

    auto* graphData = static_cast<const uint8_t*>(serializedGraph.ptr);
    flatbuffers::Verifier verifier(graphData, serializedGraph.size);
    THROW_IF_FALSE(hipdnn_flatbuffers_sdk::data_objects::VerifyGraphBuffer(verifier),
                   HIPDNN_STATUS_BAD_PARAM,
                   "ExecutionPlanDescriptor::finalize() failed: serialized graph is invalid.");

    auto graphObject = hipdnn_flatbuffers_sdk::data_objects::GetGraph(graphData);
    auto tensors = graphObject->tensors();
    if(tensors == nullptr)
    {
        return {};
    }

    TensorIdentities identities;
    identities.uids.reserve(tensors->size());
    identities.alignments.reserve(tensors->size());
    identities.requiredTensorUids.reserve(tensors->size());
    for(const auto* tensor : *tensors)
    {
        identities.uids.push_back(tensor->uid());
        // Pass-by-value scalars arrive as host pointers, not device buffers; 0
        // opts them out of device-pointer alignment enforcement.
        identities.alignments.push_back(tensor->is_runtime_pass_by_value() ? INT64_C(0)
                                                                           : tensor->alignment());
        if(!tensor->virtual_() && !tensor->is_runtime_pass_by_value()
           && tensor->value_type() == hipdnn_flatbuffers_sdk::data_objects::TensorValue::NONE)
        {
            identities.requiredTensorUids.push_back(tensor->uid());
        }
    }
    return identities;
}
} // namespace

void ExecutionPlanDescriptor::finalize()
{
    THROW_IF_TRUE(isFinalized(),
                  HIPDNN_STATUS_BAD_PARAM,
                  "ExecutionPlanDescriptor::finalize() failed: Already finalized.");

    THROW_IF_NULL(_engineConfig,
                  HIPDNN_STATUS_BAD_PARAM,
                  "ExecutionPlanDescriptor::finalize() failed: Engine was not set.");

    const auto engine = _engineConfig->getEngine();
    const auto engineId = engine->getEngineId();
    const auto graph = engine->getGraph();
    auto handle = graph->getHandle();
    const auto pluginResourceManager = handle->getPluginResourceManager();
    const auto engineConfigPluginData = _engineConfig->getSerializedEngineConfig();
    _pluginResourceManager = pluginResourceManager;
    _engineId = engineId;
    auto tensorIdentities = collectTensorIdentities(*graph);
    _tensorUids = std::move(tensorIdentities.uids);
    _tensorAlignments = std::move(tensorIdentities.alignments);
    _isOverrideShapeEnabled = graph->isOverrideShapeEnabled();
    _graphId = graph->getGraphId();

    _executionContext = plugin::EnginePluginResourceManager::createExecutionContext(
        pluginResourceManager, engineId, &engineConfigPluginData, graph.get());

    _workspaceSize = static_cast<int64_t>(
        pluginResourceManager->getWorkspaceSize(engineId, _executionContext->get()));

    THROW_IF_LT(_workspaceSize,
                0,
                HIPDNN_STATUS_INTERNAL_ERROR,
                "ExecutionPlanDescriptor::finalize() failed: Invalid workspace size.");

    recordDevice(*handle);
    _requiredTensorUids = std::move(tensorIdentities.requiredTensorUids);

    HipdnnBackendDescriptorImpl<ExecutionPlanDescriptor>::finalize();
}

void ExecutionPlanDescriptor::getAttribute(hipdnnBackendAttributeName_t attributeName,
                                           hipdnnBackendAttributeType_t attributeType,
                                           int64_t requestedElementCount,
                                           int64_t* elementCount,
                                           void* arrayOfElements) const
{
    THROW_IF_FALSE(isFinalized(),
                   HIPDNN_STATUS_NOT_INITIALIZED,
                   "ExecutionPlanDescriptor::getAttribute() failed: Not finalized.");

    switch(attributeName)
    {
    case HIPDNN_ATTR_EXECUTION_PLAN_WORKSPACE_SIZE:
        getWorkspaceSize(attributeType, requestedElementCount, elementCount, arrayOfElements);
        break;
    case HIPDNN_ATTR_EXECUTION_PLAN_ENGINE_CONFIG:
        getEngineConfig(attributeType, requestedElementCount, elementCount, arrayOfElements);
        break;
    case HIPDNN_ATTR_EXECUTION_PLAN_TENSOR_UIDS_EXT:
        getTensorUids(attributeType, requestedElementCount, elementCount, arrayOfElements);
        break;
    case HIPDNN_ATTR_EXECUTION_PLAN_ENGINE_GLOBAL_INDEX_EXT:
        getScalar(getEngineId(),
                  HIPDNN_TYPE_INT64,
                  attributeType,
                  requestedElementCount,
                  elementCount,
                  arrayOfElements,
                  "ExecutionPlanDescriptor failed to get engine global index");
        break;
    case HIPDNN_ATTR_EXECUTION_PLAN_IS_OVERRIDE_SHAPE_ENABLED_EXT:
        getScalar(isOverrideShapeEnabled(),
                  HIPDNN_TYPE_BOOLEAN,
                  attributeType,
                  requestedElementCount,
                  elementCount,
                  arrayOfElements,
                  "ExecutionPlanDescriptor failed to get override shape enabled flag");
        break;
    case HIPDNN_ATTR_EXECUTION_PLAN_HANDLE:
    case HIPDNN_ATTR_EXECUTION_PLAN_COMPUTED_INTERMEDIATE_UIDS:
    case HIPDNN_ATTR_EXECUTION_PLAN_RUN_ONLY_INTERMEDIATE_UIDS:
    case HIPDNN_ATTR_EXECUTION_PLAN_JSON_REPRESENTATION:
    case HIPDNN_ATTR_EXECUTION_PLAN_KERNEL_CACHE:
    case HIPDNN_ATTR_EXECUTION_PLAN_DEVICEPROP:
    default:
        throw HipdnnException(
            HIPDNN_STATUS_NOT_SUPPORTED,
            std::string("ExecutionPlanDescriptor::getAttribute() is not supported for attribute ")
                + hipdnn_backend::hipdnnGetAttributeNameString(attributeName) + ".");
    }
}

void ExecutionPlanDescriptor::getWorkspaceSize(hipdnnBackendAttributeType_t attributeType,
                                               int64_t requestedElementCount,
                                               int64_t* elementCount,
                                               void* arrayOfElements) const
{
    THROW_IF_NE(attributeType,
                HIPDNN_TYPE_INT64,
                HIPDNN_STATUS_BAD_PARAM,
                "ExecutionPlanDescriptor failed to get workspace size: Invalid attribute type.");

    THROW_IF_NE(requestedElementCount,
                1,
                HIPDNN_STATUS_BAD_PARAM,
                "ExecutionPlanDescriptor failed to get workspace size: Invalid element count.");

    THROW_IF_NULL(arrayOfElements,
                  HIPDNN_STATUS_BAD_PARAM_NULL_POINTER,
                  "ExecutionPlanDescriptor failed to get workspace size: Null pointer.");

    if(elementCount != nullptr)
    {
        *elementCount = 1;
    }

    *static_cast<int64_t*>(arrayOfElements) = _workspaceSize;
}

void ExecutionPlanDescriptor::setAttribute(hipdnnBackendAttributeName_t attributeName,
                                           hipdnnBackendAttributeType_t attributeType,
                                           int64_t elementCount,
                                           const void* arrayOfElements)
{
    THROW_IF_TRUE(isFinalized(),
                  HIPDNN_STATUS_NOT_INITIALIZED,
                  "ExecutionPlanDescriptor::setAttribute() failed: Already finalized.");

    switch(attributeName)
    {
    case HIPDNN_ATTR_EXECUTION_PLAN_HANDLE:
        setHandle(attributeType, elementCount, arrayOfElements);
        break;
    case HIPDNN_ATTR_EXECUTION_PLAN_ENGINE_CONFIG:
        setEngineConfig(attributeType, elementCount, arrayOfElements);
        break;
    case HIPDNN_ATTR_EXECUTION_PLAN_WORKSPACE_SIZE:
    case HIPDNN_ATTR_EXECUTION_PLAN_COMPUTED_INTERMEDIATE_UIDS:
    case HIPDNN_ATTR_EXECUTION_PLAN_RUN_ONLY_INTERMEDIATE_UIDS:
    case HIPDNN_ATTR_EXECUTION_PLAN_JSON_REPRESENTATION:
    case HIPDNN_ATTR_EXECUTION_PLAN_KERNEL_CACHE:
    case HIPDNN_ATTR_EXECUTION_PLAN_DEVICEPROP:
    case HIPDNN_ATTR_EXECUTION_PLAN_TENSOR_UIDS_EXT:
    case HIPDNN_ATTR_EXECUTION_PLAN_ENGINE_GLOBAL_INDEX_EXT:
    default:
        throw HipdnnException(
            HIPDNN_STATUS_NOT_SUPPORTED,
            std::string("ExecutionPlanDescriptor::setAttribute() is not supported for attribute ")
                + hipdnn_backend::hipdnnGetAttributeNameString(attributeName) + ".");
    }
}

void ExecutionPlanDescriptor::setHandle(hipdnnBackendAttributeType_t attributeType,
                                        int64_t elementCount,
                                        const void* arrayOfElements)
{
    THROW_IF_NE(attributeType,
                HIPDNN_TYPE_HANDLE,
                HIPDNN_STATUS_BAD_PARAM,
                "ExecutionPlanDescriptor failed to set handle: Invalid attribute type.");
    THROW_IF_NE(elementCount,
                1,
                HIPDNN_STATUS_BAD_PARAM,
                "ExecutionPlanDescriptor failed to set handle: Invalid element count.");
    THROW_IF_NULL(arrayOfElements,
                  HIPDNN_STATUS_BAD_PARAM_NULL_POINTER,
                  "ExecutionPlanDescriptor failed to set handle: Null pointer.");

    hipdnnHandle_t handle = *static_cast<const hipdnnHandle_t*>(arrayOfElements);

    THROW_IF_NULL(handle,
                  HIPDNN_STATUS_BAD_PARAM_NULL_POINTER,
                  "ExecutionPlanDescriptor failed to set handle: Handle is null.");

    // Just ignore handle since it's deprecated for execution plan, but still do the checks and keep the API.
}

void ExecutionPlanDescriptor::setEngineConfig(hipdnnBackendAttributeType_t attributeType,
                                              int64_t elementCount,
                                              const void* arrayOfElements)
{
    THROW_IF_NE(attributeType,
                HIPDNN_TYPE_BACKEND_DESCRIPTOR,
                HIPDNN_STATUS_BAD_PARAM,
                "ExecutionPlanDescriptor failed to set engine config: Invalid attribute type.");

    THROW_IF_NE(elementCount,
                1,
                HIPDNN_STATUS_BAD_PARAM,
                "ExecutionPlanDescriptor failed to set engine config: Invalid element count.");

    const auto engineConfig
        = HipdnnBackendDescriptor::unpackDescriptor<const EngineConfigDescriptor>(
            arrayOfElements,
            HIPDNN_STATUS_BAD_PARAM_NULL_POINTER,
            "ExecutionPlanDescriptor failed to set engine config: Null pointer.");

    THROW_IF_FALSE(engineConfig->isFinalized(),
                   HIPDNN_STATUS_BAD_PARAM_NOT_FINALIZED,
                   "ExecutionPlanDescriptor failed to set engine config: Engine config "
                   "descriptor is not finalized.");

    _engineConfig = engineConfig;
}

void ExecutionPlanDescriptor::getEngineConfig(hipdnnBackendAttributeType_t attributeType,
                                              int64_t requestedElementCount,
                                              int64_t* elementCount,
                                              void* arrayOfElements) const
{
    THROW_IF_NE(attributeType,
                HIPDNN_TYPE_BACKEND_DESCRIPTOR,
                HIPDNN_STATUS_BAD_PARAM,
                "ExecutionPlanDescriptor failed to get engine config: Invalid attribute type.");

    THROW_IF_NE(requestedElementCount,
                1,
                HIPDNN_STATUS_BAD_PARAM,
                "ExecutionPlanDescriptor failed to get engine config: "
                "Invalid element count.");

    THROW_IF_NULL(arrayOfElements,
                  HIPDNN_STATUS_BAD_PARAM_NULL_POINTER,
                  "ExecutionPlanDescriptor failed to get engine config: Null pointer for "
                  "arrayOfElements.");

    if(elementCount != nullptr)
    {
        *elementCount = 1;
    }

    THROW_IF_NULL(_engineConfig,
                  HIPDNN_STATUS_BAD_PARAM_NULL_POINTER,
                  "ExecutionPlanDescriptor failed to get engine config: Engine config is null. "
                  "Engine config was not set.");

    HipdnnBackendDescriptor::packDescriptor(_engineConfig, arrayOfElements);
}

void ExecutionPlanDescriptor::getTensorUids(hipdnnBackendAttributeType_t attributeType,
                                            int64_t requestedElementCount,
                                            int64_t* elementCount,
                                            void* arrayOfElements) const
{
    THROW_IF_NE(attributeType,
                HIPDNN_TYPE_INT64,
                HIPDNN_STATUS_BAD_PARAM,
                "ExecutionPlanDescriptor failed to get tensor UIDs: Invalid attribute type.");

    const auto count = static_cast<int64_t>(_tensorUids.size());
    if(arrayOfElements == nullptr || requestedElementCount == 0)
    {
        THROW_IF_NULL(elementCount,
                      HIPDNN_STATUS_BAD_PARAM_NULL_POINTER,
                      "ExecutionPlanDescriptor failed to get tensor UIDs: elementCount is null.");
        *elementCount = count;
        return;
    }

    THROW_IF_LT(requestedElementCount,
                count,
                HIPDNN_STATUS_BAD_PARAM,
                "ExecutionPlanDescriptor failed to get tensor UIDs: requested element count is "
                "too small.");

    if(elementCount != nullptr)
    {
        *elementCount = count;
    }

    std::memcpy(arrayOfElements, _tensorUids.data(), _tensorUids.size() * sizeof(int64_t));
}

std::shared_ptr<const EngineConfigDescriptor> ExecutionPlanDescriptor::getEngineConfig() const
{
    THROW_IF_FALSE(isFinalized(),
                   HIPDNN_STATUS_INTERNAL_ERROR,
                   "ExecutionPlanDescriptor::getEngineConfig() failed: Not finalized.");

    return _engineConfig;
}

int64_t ExecutionPlanDescriptor::getEngineId() const
{
    THROW_IF_FALSE(isFinalized(),
                   HIPDNN_STATUS_INTERNAL_ERROR,
                   "ExecutionPlanDescriptor::getEngineId() failed: Not finalized.");
    THROW_IF_EQ(_engineId,
                INVALID_ENGINE_ID,
                HIPDNN_STATUS_INTERNAL_ERROR,
                "ExecutionPlanDescriptor::getEngineId() failed: Engine id is invalid.");

    return _engineId;
}

const std::vector<int64_t>& ExecutionPlanDescriptor::getTensorUids() const
{
    THROW_IF_FALSE(isFinalized(),
                   HIPDNN_STATUS_INTERNAL_ERROR,
                   "ExecutionPlanDescriptor::getTensorUids() failed: Not finalized.");

    return _tensorUids;
}

const std::vector<int64_t>& ExecutionPlanDescriptor::getTensorAlignments() const
{
    THROW_IF_FALSE(isFinalized(),
                   HIPDNN_STATUS_INTERNAL_ERROR,
                   "ExecutionPlanDescriptor::getTensorAlignments() failed: Not finalized.");

    return _tensorAlignments;
}

bool ExecutionPlanDescriptor::isOverrideShapeEnabled() const
{
    THROW_IF_FALSE(isFinalized(),
                   HIPDNN_STATUS_INTERNAL_ERROR,
                   "ExecutionPlanDescriptor::isOverrideShapeEnabled() failed: Not finalized.");

    return _isOverrideShapeEnabled;
}

hipdnnEnginePluginExecutionContext_t ExecutionPlanDescriptor::getExecutionContext() const
{
    THROW_IF_FALSE(isFinalized(),
                   HIPDNN_STATUS_INTERNAL_ERROR,
                   "ExecutionPlanDescriptor::getExecutionContext() failed: Not finalized.");

    return _executionContext->get();
}

void ExecutionPlanDescriptor::serializeBackendPlan(size_t requestedByteSize,
                                                   size_t* planByteSize,
                                                   uint8_t* serializedPlan) const
{
    THROW_IF_FALSE(isFinalized(),
                   HIPDNN_STATUS_NOT_INITIALIZED,
                   "ExecutionPlanDescriptor::serializeBackendPlan() failed: Not finalized.");
    THROW_IF_NULL(planByteSize,
                  HIPDNN_STATUS_BAD_PARAM_NULL_POINTER,
                  "ExecutionPlanDescriptor::serializeBackendPlan() failed: planByteSize is null.");
    THROW_IF_NULL(_pluginResourceManager,
                  HIPDNN_STATUS_INTERNAL_ERROR,
                  "ExecutionPlanDescriptor::serializeBackendPlan() failed: resource manager is "
                  "null.");

    const std::lock_guard<std::mutex> lock(_serializedPlanCacheMutex);

    // A loaded plan starts with the plan bytes it was loaded from; a built plan builds them on
    // its first save. Later size and fill calls reuse the cached bytes.
    if(_serializedPlanCache.empty())
    {
        std::vector<uint8_t> pluginPayload;
        _pluginResourceManager->serializeExecutionContext(
            _engineId, _executionContext->get(), pluginPayload);

        flatbuffers::FlatBufferBuilder builder;
        const auto serializedPluginPayload = builder.CreateVector(pluginPayload);
        const auto serializedTensorUids = builder.CreateVector(_tensorUids);
        const auto serializedTensorAlignments = builder.CreateVector(_tensorAlignments);
        const auto serializedRequiredTensorUids = builder.CreateVector(_requiredTensorUids);
        const auto executionPlan
            = hipdnn_flatbuffers_sdk::data_objects::CreateSerializedExecutionPlan(
                builder,
                PLAN_SERIALIZATION_VERSION,
                _engineId,
                _workspaceSize,
                serializedTensorUids,
                serializedPluginPayload,
                _isOverrideShapeEnabled,
                serializedTensorAlignments,
                serializedRequiredTensorUids);
        builder.Finish(executionPlan);

        _serializedPlanCache.assign(builder.GetBufferPointer(),
                                    builder.GetBufferPointer() + builder.GetSize());
    }

    *planByteSize = _serializedPlanCache.size();
    if(serializedPlan != nullptr)
    {
        THROW_IF_LT(requestedByteSize,
                    _serializedPlanCache.size(),
                    HIPDNN_STATUS_BAD_PARAM_SIZE_INSUFFICIENT,
                    "Requested buffer size is smaller than the serialized execution plan size.");
        std::memcpy(serializedPlan, _serializedPlanCache.data(), _serializedPlanCache.size());
    }
}

void ExecutionPlanDescriptor::deserializeBackendPlan(
    const std::shared_ptr<plugin::EnginePluginResourceManager>& pluginResourceManager,
    const uint8_t* serializedPlan,
    size_t planByteSize)
{
    THROW_IF_TRUE(isFinalized(),
                  HIPDNN_STATUS_BAD_PARAM,
                  "ExecutionPlanDescriptor::deserializeBackendPlan() failed: Already finalized.");
    THROW_IF_NULL(pluginResourceManager,
                  HIPDNN_STATUS_BAD_PARAM_NULL_POINTER,
                  "ExecutionPlanDescriptor::deserializeBackendPlan() failed: resource manager is "
                  "null.");
    THROW_IF_NULL(serializedPlan,
                  HIPDNN_STATUS_BAD_PARAM_NULL_POINTER,
                  "ExecutionPlanDescriptor::deserializeBackendPlan() failed: serialized plan is "
                  "null.");
    THROW_IF_TRUE(planByteSize == 0,
                  HIPDNN_STATUS_BAD_PARAM,
                  "ExecutionPlanDescriptor::deserializeBackendPlan() failed: plan size is zero.");

    flatbuffers::Verifier verifier(serializedPlan, planByteSize);
    THROW_IF_FALSE(
        hipdnn_flatbuffers_sdk::data_objects::VerifySerializedExecutionPlanBuffer(verifier),
        HIPDNN_STATUS_BAD_PARAM,
        "Serialized execution plan FlatBuffer is invalid.");

    auto executionPlan
        = hipdnn_flatbuffers_sdk::data_objects::GetSerializedExecutionPlan(serializedPlan);
    const auto planVersion = executionPlan->version();
    // Accept any known version up to the current one. Older plans deserialize for
    // backward compatibility; only a zero or newer-than-known version is rejected.
    THROW_IF_TRUE(planVersion == 0 || planVersion > PLAN_SERIALIZATION_VERSION,
                  HIPDNN_STATUS_NOT_SUPPORTED,
                  "Serialized execution plan version is not supported.");

    auto serializedPluginPayload = executionPlan->plugin_payload();
    auto serializedTensorUids = executionPlan->tensor_uids();
    auto serializedTensorAlignments = executionPlan->tensor_alignments();

    THROW_IF_TRUE(serializedPluginPayload == nullptr || serializedPluginPayload->empty(),
                  HIPDNN_STATUS_BAD_PARAM,
                  "Serialized execution plan contains an empty plugin payload.");
    THROW_IF_TRUE(serializedTensorUids == nullptr || serializedTensorUids->empty(),
                  HIPDNN_STATUS_BAD_PARAM,
                  "Serialized execution plan contains no tensor UIDs.");
    // tensor_alignments was added in v2 and runs parallel to tensor_uids. Require
    // it only for plans new enough to carry it; legacy plans (no alignments) are
    // accepted and enforce no per-tensor alignment downstream.
    if(planVersion >= PLAN_VERSION_WITH_TENSOR_ALIGNMENTS)
    {
        THROW_IF_TRUE(serializedTensorAlignments == nullptr,
                      HIPDNN_STATUS_BAD_PARAM,
                      "Serialized execution plan contains no tensor alignments.");
        THROW_IF_NE(serializedTensorAlignments->size(),
                    serializedTensorUids->size(),
                    HIPDNN_STATUS_BAD_PARAM,
                    "Serialized execution plan tensor alignment count does not match tensor UID "
                    "count.");
    }
    _engineId = executionPlan->engine_id();
    _workspaceSize = executionPlan->workspace_size();
    _isOverrideShapeEnabled = executionPlan->is_override_shape_enabled();
    THROW_IF_LT(_workspaceSize,
                0,
                HIPDNN_STATUS_BAD_PARAM,
                "Serialized execution plan contains an invalid workspace size.");

    _tensorUids.assign(serializedTensorUids->begin(), serializedTensorUids->end());
    if(serializedTensorAlignments != nullptr)
    {
        _tensorAlignments.assign(serializedTensorAlignments->begin(),
                                 serializedTensorAlignments->end());
    }
    else
    {
        _tensorAlignments.clear();
    }
    const auto* serializedRequiredTensorUids = executionPlan->required_tensor_uids();
    if(serializedRequiredTensorUids != nullptr)
    {
        _requiredTensorUids.assign(serializedRequiredTensorUids->begin(),
                                   serializedRequiredTensorUids->end());
    }
    else
    {
        _requiredTensorUids.clear();
    }
    const hipdnnPluginConstData_t pluginPayloadData{serializedPluginPayload->data(),
                                                    serializedPluginPayload->size()};

    _pluginResourceManager = pluginResourceManager;
    _executionContext = plugin::EnginePluginResourceManager::createExecutionContextFromSerialized(
        _pluginResourceManager, _engineId, &pluginPayloadData);

    _serializedPlanCache.assign(serializedPlan, serializedPlan + planByteSize);

    HipdnnBackendDescriptorImpl<ExecutionPlanDescriptor>::finalize();
}

uint64_t ExecutionPlanDescriptor::nextPlanId()
{
    static std::atomic<uint64_t> s_lastPlanId{0};
    return s_lastPlanId.fetch_add(1, std::memory_order_relaxed) + 1;
}

uint64_t ExecutionPlanDescriptor::recordExecution()
{
    return _executionCount.fetch_add(1, std::memory_order_relaxed) + 1;
}

void ExecutionPlanDescriptor::recordDevice(const hipdnnHandle& handle)
{
    int device = -1;
    if(handle.getDevice(&device) != hipSuccess || device < 0)
    {
        // An unbound plan is still usable, so the failed query must not surface later through
        // the caller's hipGetLastError().
        (void)hipGetLastError();
        _device.reset();
        return;
    }
    _device = device;
}

void ExecutionPlanDescriptor::validateExecutionDevice(const hipdnnHandle& handle) const
{
    if(!_device.has_value())
    {
        return;
    }

    int device = -1;
    const auto status = handle.getDevice(&device);
    THROW_IF_NE(status,
                hipSuccess,
                HIPDNN_STATUS_INTERNAL_ERROR,
                fmt::format("Cannot resolve the device of the handle's stream to check it against "
                            "the execution plan's device {}: {}",
                            *_device,
                            hipGetErrorName(status)));
    THROW_IF_NE(device,
                *_device,
                HIPDNN_STATUS_BAD_PARAM,
                fmt::format("The execution plan was created for device {}, but the handle's "
                            "stream is on device {}.",
                            *_device,
                            device));
}

void ExecutionPlanDescriptor::validateVariantPack(const VariantDescriptor& variantPack) const
{
    if(_requiredTensorUids.empty())
    {
        return;
    }

    THROW_IF_FALSE(variantPack.isFinalized(),
                   HIPDNN_STATUS_BAD_PARAM,
                   "hipdnnBackendExecute: Variant pack is not finalized.");

    const auto& tensorIds = variantPack.getTensorIds();
    for(const auto uid : _requiredTensorUids)
    {
        THROW_IF_TRUE(std::find(tensorIds.begin(), tensorIds.end(), uid) == tensorIds.end(),
                      HIPDNN_STATUS_BAD_PARAM,
                      fmt::format("hipdnnBackendExecute: Variant pack is missing required tensor "
                                  "UID {}.",
                                  uid));
    }
}

hipdnnBackendDescriptorType_t ExecutionPlanDescriptor::getStaticType()
{
    return HIPDNN_BACKEND_EXECUTION_PLAN_DESCRIPTOR;
}

std::string ExecutionPlanDescriptor::toString() const
{
    std::string str = "ExecutionPlanDescriptor: {planId=" + std::to_string(_planId);
    str += ", graphId="
           + (_graphId.has_value() ? hipdnn_flatbuffers_sdk::utilities::formatUuid(*_graphId)
                                   : std::string("(none)"));
    str += ", workspaceSize=" + std::to_string(_workspaceSize);
    str += ", engineId=" + std::to_string(_engineId);
    str += _engineConfig ? ", engineConfig="
                               + fmt::format("{:p}", static_cast<const void*>(_engineConfig.get()))
                         : ", engineConfig=null";
    str += '}';
    return str;
}

} // namespace hipdnn_backend
