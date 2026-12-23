// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include "GraphDescriptor.hpp"
#include "BackendEnumStringUtils.hpp"
#include "DataTypeConversion.hpp"
#include "DescriptorAttributeUtils.hpp"
#include "FlatbufferUtilities.hpp"
#include "GraphJsonText.hpp"
#include "HipdnnBackendDescriptorType.h"
#include "HipdnnException.hpp"
#include "NodeFactory.hpp"
#include "PlatformUtils.hpp"
#include "SdpaBwdOperationDescriptor.hpp"
#include "SdpaFwdOperationDescriptor.hpp"

#include <functional>
#include <hipdnn_flatbuffers_sdk/utilities/FlatbufferUtils.hpp>
#include <hipdnn_flatbuffers_sdk/utilities/Uuid.hpp>
#include <hipdnn_flatbuffers_sdk/utilities/json/Graph.hpp>
#include <hipdnn_plugin_sdk/PluginVersionConstants.hpp>
#include <logging/GraphLogger.hpp>
#include <logging/Logging.hpp>
#include <nlohmann/json.hpp>
#include <tuple>
#include <unordered_map>

namespace hipdnn_backend
{

void GraphDescriptor::invalidateCache()
{
    _graphSerializedBuffer = flatbuffers::DetachedBuffer();
}

void GraphDescriptor::finalize()
{
    THROW_IF_NULL(_handle, HIPDNN_STATUS_BAD_PARAM, "GraphDescriptor::finalize: handle is null");

    THROW_IF_TRUE(_operations.empty(),
                  HIPDNN_STATUS_BAD_PARAM,
                  "GraphDescriptor::finalize: no operations set");

    const bool needsId = !_graphId.has_value();
    if(needsId)
    {
        _graphId = platform_utilities::generateUuidV4();
    }

    try
    {
        invalidateCache();
        buildSerializedGraph();
    }
    catch(...)
    {
        // Uncovered by tests: reaching here needs buildSerializedGraph() to fail on operations
        // that already validated, which no input can force through the public API.
        if(needsId)
        {
            _graphId.reset();
        }
        throw;
    }

    HipdnnBackendDescriptorImpl<GraphDescriptor>::finalize();

    HIPDNN_BACKEND_LOG_INFO("Finalized graph \"{}\" with id {}",
                            _name,
                            hipdnn_flatbuffers_sdk::utilities::formatUuid(*_graphId));

    // The graph dump is a diagnostic: a failure to write it is logged and never changes the
    // result of finalize().
    try
    {
        if(logging::GraphLogger::isEnabled())
        {
            const auto serialized = getSerializedGraph();
            logging::GraphLogger::logGraph(static_cast<const uint8_t*>(serialized.ptr),
                                           serialized.size);
        }
    }
    catch(const std::exception& e)
    {
        HIPDNN_BACKEND_LOG_WARN("Failed to log graph \"{}\" with id {}: {}",
                                _name,
                                hipdnn_flatbuffers_sdk::utilities::formatUuid(*_graphId),
                                e.what());
    }
    catch(...)
    {
        // Uncovered by tests: every throw on the graph-dump path derives from std::exception.
        HIPDNN_BACKEND_LOG_WARN("Failed to log graph \"{}\" with id {}: unknown exception",
                                _name,
                                hipdnn_flatbuffers_sdk::utilities::formatUuid(*_graphId));
    }
}

namespace
{
void throwIfTensorIsVirtualOrHasRaggedOffset(const std::string& location,
                                             const TensorDescriptor& aux)
{
    THROW_IF_TRUE(aux.getData().virtual_,
                  HIPDNN_STATUS_BAD_PARAM,
                  "GraphDescriptor::" + location + ": ragged-offset aux UID "
                      + std::to_string(aux.getData().uid) + " must not be virtual");
    THROW_IF_TRUE(aux.getData().ragged_offset_tensor_uid.has_value(),
                  HIPDNN_STATUS_BAD_PARAM,
                  "GraphDescriptor::" + location + ": ragged-offset aux UID "
                      + std::to_string(aux.getData().uid)
                      + " must not itself carry a ragged offset");
}
}

std::unique_ptr<hipdnn_flatbuffers_sdk::data_objects::GraphT>
    GraphDescriptor::buildGraphFromOperations() const
{
    auto graph = std::make_unique<hipdnn_flatbuffers_sdk::data_objects::GraphT>();

    // Apply graph-level attributes
    graph->compute_data_type = _computeDataType;
    graph->intermediate_data_type = _intermediateDataType;
    graph->io_data_type = _ioDataType;
    graph->preferred_engine_id = _preferredEngineId;
    graph->is_override_shape_enabled = _isOverrideShapeEnabled;
    graph->name = _name;
    if(_graphId.has_value())
    {
        graph->id = std::make_unique<hipdnn_flatbuffers_sdk::data_objects::Uuid>(
            hipdnn_flatbuffers_sdk::utilities::toFlatbufferUuid(*_graphId));
    }

    // Collect unique tensors (deduplicated by UID). After emitting a tensor, follow
    // its ragged-offset aux edge through the same map so a non-operand aux still
    // lands in graph->tensors, and an aux that is also a graph input dedups on
    // object identity. The UID guard also terminates the recursion.
    std::unordered_map<int64_t, std::shared_ptr<TensorDescriptor>> seenTensors;
    std::function<void(const std::shared_ptr<TensorDescriptor>&)> collect
        = [&](const std::shared_ptr<TensorDescriptor>& tensorDesc) {
              const auto uid = tensorDesc->getData().uid;
              const auto it = seenTensors.find(uid);
              if(it != seenTensors.end())
              {
                  THROW_IF_FALSE(it->second.get() == tensorDesc.get(),
                                 HIPDNN_STATUS_BAD_PARAM,
                                 "GraphDescriptor::buildGraphFromOperations: Tensor UID "
                                     + std::to_string(uid)
                                     + " used with different descriptor objects");
                  return;
              }
              seenTensors[uid] = tensorDesc;
              graph->tensors.push_back(
                  std::make_unique<hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT>(
                      tensorDesc->getData()));
              if(const auto& aux = tensorDesc->getRaggedOffsetDesc())
              {
                  throwIfTensorIsVirtualOrHasRaggedOffset("buildGraphFromOperations", *aux);
                  collect(aux);
              }
          };

    for(const auto& desc : _operations)
    {
        auto* op = desc->asGraphOperation();

        for(const auto& tensorDesc : op->getTensorDescriptors())
        {
            collect(tensorDesc);
        }

        // Build node from operation
        graph->nodes.push_back(op->buildNode());
    }

    // Stamp the minimum engine plugin API version this graph requires, from the
    // single shared graph -> version mapping (see PluginVersionConstants.hpp).
    // A newer writer can therefore emit graphs an older reader must reject --
    // deserializeGraph() enforces the ceiling below.
    const bool anyRuntimePassByValue
        = hipdnn_flatbuffers_sdk::utilities::anyTensorIsRuntimePassByValue(
            graph->tensors, [](const auto& tensor) { return tensor.get(); });

    const auto& requiredVersion
        = requiredEngineApiVersion(_isOverrideShapeEnabled, anyRuntimePassByValue);
    graph->min_required_engine_api_version
        = std::make_unique<hipdnn_flatbuffers_sdk::data_objects::EngineApiVersion>(
            hipdnn_plugin_sdk::toEngineApiVersion(requiredVersion));

    return graph;
}

void GraphDescriptor::setDataType(hipdnnBackendAttributeName_t attributeName,
                                  hipdnnBackendAttributeType_t attributeType,
                                  int64_t elementCount,
                                  const void* arrayOfElements)
{
    const char* errorPrefix = "GraphDescriptor::setDataType";

    switch(attributeName)
    {
    case HIPDNN_ATTR_OPERATIONGRAPH_COMPUTE_DATA_TYPE_EXT:
        hipdnn_backend::setDataType(
            _computeDataType, attributeType, elementCount, arrayOfElements, errorPrefix);
        break;
    case HIPDNN_ATTR_OPERATIONGRAPH_INTERMEDIATE_DATA_TYPE_EXT:
        hipdnn_backend::setDataType(
            _intermediateDataType, attributeType, elementCount, arrayOfElements, errorPrefix);
        break;
    case HIPDNN_ATTR_OPERATIONGRAPH_IO_DATA_TYPE_EXT:
        hipdnn_backend::setDataType(
            _ioDataType, attributeType, elementCount, arrayOfElements, errorPrefix);
        break;
    default:
        throw HipdnnException(HIPDNN_STATUS_BAD_PARAM,
                              "GraphDescriptor::setDataType: Unsupported attribute name "
                                  + std::string(hipdnnGetAttributeNameString(attributeName)));
    }
}

void GraphDescriptor::setPreferredEngineId(hipdnnBackendAttributeType_t attributeType,
                                           int64_t elementCount,
                                           const void* arrayOfElements)
{
    flatbuffers::Optional<int64_t> flatbufferOptional = flatbuffers::nullopt;
    setOptionalScalar<HIPDNN_TYPE_INT64>(flatbufferOptional,
                                         attributeType,
                                         elementCount,
                                         arrayOfElements,
                                         "GraphDescriptor::setPreferredEngineId");
    _preferredEngineId = flatbufferOptional;
}

void GraphDescriptor::setHandle(hipdnnBackendAttributeType_t attributeType,
                                int64_t elementCount,
                                const void* arrayOfElements)
{
    THROW_IF_NE(attributeType,
                HIPDNN_TYPE_HANDLE,
                HIPDNN_STATUS_BAD_PARAM,
                "GraphDescriptor failed to set handle: Invalid attribute type.");
    THROW_IF_NE(elementCount,
                1,
                HIPDNN_STATUS_BAD_PARAM,
                "GraphDescriptor failed to set handle: Invalid element count.");
    THROW_IF_NULL(arrayOfElements,
                  HIPDNN_STATUS_BAD_PARAM_NULL_POINTER,
                  "GraphDescriptor failed to set handle: Null pointer.");

    hipdnnHandle_t handle = *static_cast<const hipdnnHandle_t*>(arrayOfElements);

    THROW_IF_NULL(handle,
                  HIPDNN_STATUS_BAD_PARAM_NULL_POINTER,
                  "GraphDescriptor failed to set handle: Handle is null.");

    _handle = handle;
}

void GraphDescriptor::getAttribute(hipdnnBackendAttributeName_t attributeName,
                                   hipdnnBackendAttributeType_t attributeType,
                                   int64_t requestedElementCount,
                                   int64_t* elementCount,
                                   void* arrayOfElements) const
{
    switch(attributeName)
    {
    case HIPDNN_ATTR_OPERATIONGRAPH_OPS:
        getOperations(attributeType, requestedElementCount, elementCount, arrayOfElements);
        break;
    case HIPDNN_ATTR_OPERATIONGRAPH_COMPUTE_DATA_TYPE_EXT:
        getDataType(_computeDataType,
                    attributeType,
                    requestedElementCount,
                    elementCount,
                    arrayOfElements,
                    "GraphDescriptor::getAttribute()");
        break;
    case HIPDNN_ATTR_OPERATIONGRAPH_INTERMEDIATE_DATA_TYPE_EXT:
        getDataType(_intermediateDataType,
                    attributeType,
                    requestedElementCount,
                    elementCount,
                    arrayOfElements,
                    "GraphDescriptor::getAttribute()");
        break;
    case HIPDNN_ATTR_OPERATIONGRAPH_IO_DATA_TYPE_EXT:
        getDataType(_ioDataType,
                    attributeType,
                    requestedElementCount,
                    elementCount,
                    arrayOfElements,
                    "GraphDescriptor::getAttribute()");
        break;
    case HIPDNN_ATTR_OPERATIONGRAPH_PREFERRED_ENGINE_ID_EXT:
        getPreferredEngineId(attributeType, requestedElementCount, elementCount, arrayOfElements);
        break;
    case HIPDNN_ATTR_OPERATIONGRAPH_IS_OVERRIDE_SHAPE_ENABLED_EXT:
        getScalar(_isOverrideShapeEnabled,
                  HIPDNN_TYPE_BOOLEAN,
                  attributeType,
                  requestedElementCount,
                  elementCount,
                  arrayOfElements,
                  "GraphDescriptor::getAttribute()");
        break;
    case HIPDNN_ATTR_OPERATIONGRAPH_NAME_EXT:
        getString(_name,
                  attributeType,
                  requestedElementCount,
                  elementCount,
                  arrayOfElements,
                  "GraphDescriptor::getAttribute()");
        break;
    default:
        throw HipdnnException(
            HIPDNN_STATUS_NOT_SUPPORTED,
            std::string("GraphDescriptor::getAttribute() is not supported for attribute ")
                + hipdnn_backend::hipdnnGetAttributeNameString(attributeName) + ".");
    }
}

void GraphDescriptor::getOperations(hipdnnBackendAttributeType_t attributeType,
                                    int64_t requestedElementCount,
                                    int64_t* elementCount,
                                    void* arrayOfElements) const
{
    checkGetArgs(HIPDNN_TYPE_BACKEND_DESCRIPTOR, attributeType, "GraphDescriptor::getAttribute()");

    const auto count = static_cast<int64_t>(_operations.size());

    if(arrayOfElements == nullptr || requestedElementCount == 0)
    {
        THROW_IF_NULL(elementCount,
                      HIPDNN_STATUS_BAD_PARAM_NULL_POINTER,
                      "GraphDescriptor::getAttribute(): elementCount is null");
        *elementCount = count;
        return;
    }

    THROW_IF_FALSE(requestedElementCount >= count,
                   HIPDNN_STATUS_BAD_PARAM,
                   "GraphDescriptor::getAttribute(): requestedElementCount < operation count");

    if(elementCount != nullptr)
    {
        *elementCount = count;
    }

    HipdnnBackendDescriptor::packDescriptorArray(
        _operations, static_cast<HipdnnBackendDescriptor**>(arrayOfElements));
}

void GraphDescriptor::getPreferredEngineId(hipdnnBackendAttributeType_t attributeType,
                                           int64_t requestedElementCount,
                                           int64_t* elementCount,
                                           void* arrayOfElements) const
{
    const auto flatbufferOptional = _preferredEngineId;
    getOptionalScalar<HIPDNN_TYPE_INT64>(flatbufferOptional,
                                         attributeType,
                                         requestedElementCount,
                                         elementCount,
                                         arrayOfElements,
                                         "GraphDescriptor::getAttribute()");
}

void GraphDescriptor::setOperations(hipdnnBackendAttributeType_t attributeType,
                                    int64_t elementCount,
                                    const void* arrayOfElements)
{
    THROW_IF_NE(attributeType,
                HIPDNN_TYPE_BACKEND_DESCRIPTOR,
                HIPDNN_STATUS_BAD_PARAM,
                "GraphDescriptor::setOperations: attributeType mismatch");
    THROW_IF_NULL(arrayOfElements,
                  HIPDNN_STATUS_BAD_PARAM_NULL_POINTER,
                  "GraphDescriptor::setOperations: arrayOfElements is null");
    THROW_IF_LT(elementCount,
                0,
                HIPDNN_STATUS_BAD_PARAM,
                "GraphDescriptor::setOperations: elementCount is negative");

    auto descriptors = static_cast<HipdnnBackendDescriptor* const*>(arrayOfElements);

    // Validate all descriptors into a temporary vector before modifying state,
    // so that a validation failure doesn't leave _operations in a partial state.
    std::vector<std::shared_ptr<IBackendDescriptor>> newOperations;
    newOperations.reserve(static_cast<size_t>(elementCount));

    for(int64_t i = 0; i < elementCount; ++i)
    {
        THROW_IF_NULL(descriptors[i],
                      HIPDNN_STATUS_BAD_PARAM_NULL_POINTER,
                      "GraphDescriptor::setOperations: descriptor is null");
        THROW_IF_FALSE(descriptors[i]->isFinalized(),
                       HIPDNN_STATUS_BAD_PARAM_NOT_FINALIZED,
                       "GraphDescriptor::setOperations: Operation descriptor not finalized");

        // Validate that the descriptor implements IGraphOperation before storing.
        THROW_IF_NULL(descriptors[i]->tryAsGraphOperation(),
                      HIPDNN_STATUS_NOT_SUPPORTED,
                      "GraphDescriptor::setOperations: Descriptor does not implement "
                      "IGraphOperation");
        newOperations.push_back(descriptors[i]->getImpl());
    }

    // Accumulate operations (multiple setAttribute calls append to existing operations)
    _operations.insert(_operations.end(),
                       std::make_move_iterator(newOperations.begin()),
                       std::make_move_iterator(newOperations.end()));
}

void GraphDescriptor::setAttribute(hipdnnBackendAttributeName_t attributeName,
                                   hipdnnBackendAttributeType_t attributeType,
                                   int64_t elementCount,
                                   const void* arrayOfElements)
{
    THROW_IF_TRUE(isFinalized(),
                  HIPDNN_STATUS_NOT_INITIALIZED,
                  "GraphDescriptor::setAttribute() failed: Already finalized.");

    bool invalidate = true;

    switch(attributeName)
    {
    case HIPDNN_ATTR_OPERATIONGRAPH_HANDLE:
        setHandle(attributeType, elementCount, arrayOfElements);
        invalidate = false;
        break;
    case HIPDNN_ATTR_OPERATIONGRAPH_OPS:
        setOperations(attributeType, elementCount, arrayOfElements);
        break;
    case HIPDNN_ATTR_OPERATIONGRAPH_COMPUTE_DATA_TYPE_EXT:
    case HIPDNN_ATTR_OPERATIONGRAPH_INTERMEDIATE_DATA_TYPE_EXT:
    case HIPDNN_ATTR_OPERATIONGRAPH_IO_DATA_TYPE_EXT:
        setDataType(attributeName, attributeType, elementCount, arrayOfElements);
        break;
    case HIPDNN_ATTR_OPERATIONGRAPH_PREFERRED_ENGINE_ID_EXT:
        setPreferredEngineId(attributeType, elementCount, arrayOfElements);
        break;
    case HIPDNN_ATTR_OPERATIONGRAPH_IS_OVERRIDE_SHAPE_ENABLED_EXT:
        setScalar(_isOverrideShapeEnabled,
                  HIPDNN_TYPE_BOOLEAN,
                  attributeType,
                  elementCount,
                  arrayOfElements,
                  "GraphDescriptor::setAttribute()");
        break;
    case HIPDNN_ATTR_OPERATIONGRAPH_NAME_EXT:
        setString(
            _name, attributeType, elementCount, arrayOfElements, "GraphDescriptor::setAttribute()");
        break;
    default:
        throw HipdnnException(
            HIPDNN_STATUS_NOT_SUPPORTED,
            std::string("GraphDescriptor::setAttribute() is not supported for attribute ")
                + hipdnn_backend::hipdnnGetAttributeNameString(attributeName) + ".");
    }

    // Attribute mutations invalidate the cached serialized graph.
    // Non-mutating attributes (e.g., HANDLE) set invalidate = false.
    if(invalidate)
    {
        if(_graphId.has_value())
        {
            HIPDNN_BACKEND_LOG_DEBUG(
                "Discarding id {} for graph \"{}\": its contents changed, so finalizing again "
                "generates a new id",
                hipdnn_flatbuffers_sdk::utilities::formatUuid(*_graphId),
                _name);
        }
        invalidateCache();
        _graphId.reset();
    }
}

namespace
{

// Restores each ragged tensor's aux descriptor pointer from the deserialized
// tensor map (fromFlatBuffer only restores the uid) and enforces the ragged-aux
// invariants that finalize() does not: the aux must exist, be non-virtual, and
// not itself be ragged.
void relinkRaggedOffsets(
    const std::unordered_map<int64_t, std::shared_ptr<TensorDescriptor>>& tensorMap)
{
    for(const auto& [uid, primary] : tensorMap)
    {
        const auto& raggedUid = primary->getData().ragged_offset_tensor_uid;
        if(!raggedUid.has_value())
        {
            continue;
        }

        const auto it = tensorMap.find(raggedUid.value());
        THROW_IF_TRUE(it == tensorMap.end(),
                      HIPDNN_STATUS_BAD_PARAM,
                      "GraphDescriptor::deserializeGraph: tensor UID " + std::to_string(uid)
                          + " names ragged-offset aux UID " + std::to_string(raggedUid.value())
                          + " that is absent from the graph");

        const auto& aux = it->second;
        throwIfTensorIsVirtualOrHasRaggedOffset("deserializeGraph", *aux);

        primary->setRaggedOffsetDesc(aux);
    }
}

} // namespace

void GraphDescriptor::deserializeGraph(const uint8_t* serializedGraph, size_t graphByteSize)
{
    THROW_IF_TRUE(isFinalized(),
                  HIPDNN_STATUS_NOT_INITIALIZED,
                  "GraphDescriptor::deserializeGraph() failed: Already finalized.");
    THROW_IF_NULL(serializedGraph,
                  HIPDNN_STATUS_BAD_PARAM_NULL_POINTER,
                  "GraphDescriptor::deserializeGraph: serializedGraph is null");
    THROW_IF_TRUE(graphByteSize == 0,
                  HIPDNN_STATUS_BAD_PARAM,
                  "GraphDescriptor::deserializeGraph: graphByteSize is 0");
    // Parse FlatBuffer and eagerly unpack into _operations
    std::unique_ptr<hipdnn_flatbuffers_sdk::data_objects::GraphT> graph;
    flatbuffer_utilities::convertSerializedGraphToGraph(serializedGraph, graphByteSize, graph);

    // Compare the wire components without narrowing them into the signed Version type.
    const auto* requiredVersion = graph->min_required_engine_api_version.get();
    if(requiredVersion != nullptr)
    {
        static const auto s_maxSupportedVersion = hipdnn_plugin_sdk::toEngineApiVersion(
            hipdnn_data_sdk::utilities::Version{hipdnn_plugin_sdk::K_MAX_SUPPORTED_API_VERSION});
        const auto required = std::tuple{
            requiredVersion->major(), requiredVersion->minor(), requiredVersion->patch()};
        const auto ceiling = std::tuple{s_maxSupportedVersion.major(),
                                        s_maxSupportedVersion.minor(),
                                        s_maxSupportedVersion.patch()};
        THROW_IF_TRUE(required > ceiling,
                      HIPDNN_STATUS_NOT_SUPPORTED,
                      "Serialized graph requires a newer engine plugin API version than this build "
                      "supports.");
    }

    std::optional<std::array<uint8_t, 16>> graphId;
    if(graph->id)
    {
        graphId = hipdnn_flatbuffers_sdk::utilities::toUuidBytes(*graph->id);
    }

    const auto tensorMap = NodeFactory::buildTensorMap(graph->tensors);
    relinkRaggedOffsets(tensorMap);
    std::vector<std::shared_ptr<IBackendDescriptor>> unpacked;
    unpacked.reserve(graph->nodes.size());
    for(const auto& nodeT : graph->nodes)
    {
        unpacked.push_back(NodeFactory::createOperationFromNode(*nodeT, tensorMap));
    }

    // Commit only after every validation and conversion succeeds.
    invalidateCache();
    _computeDataType = graph->compute_data_type;
    _intermediateDataType = graph->intermediate_data_type;
    _ioDataType = graph->io_data_type;
    _preferredEngineId = graph->preferred_engine_id;
    _isOverrideShapeEnabled = graph->is_override_shape_enabled;
    // Scanned directly: the stamped required-version collapses to a single floor
    // and cannot distinguish pass-by-value from a higher feature floor like ragged.
    _isRuntimePassByValueEnabled = hipdnn_flatbuffers_sdk::utilities::anyTensorIsRuntimePassByValue(
        graph->tensors, [](const auto& tensor) { return tensor.get(); });
    _name = graph->name;
    _graphId = graphId;
    if(_graphId.has_value())
    {
        HIPDNN_BACKEND_LOG_DEBUG("Deserialized graph \"{}\" with inherited id {}",
                                 _name,
                                 hipdnn_flatbuffers_sdk::utilities::formatUuid(*_graphId));
    }
    _operations = std::move(unpacked);
}

void GraphDescriptor::buildSerializedGraph()
{
    const std::lock_guard<std::mutex> lock(_graphSerializedBufferMutex);

    if(_graphSerializedBuffer.size() > 0)
    {
        return;
    }

    const auto graph = buildGraphFromOperations();
    THROW_IF_NULL(graph,
                  HIPDNN_STATUS_INTERNAL_ERROR,
                  "GraphDescriptor::buildSerializedGraph: graph is null");

    flatbuffers::FlatBufferBuilder builder;
    builder.Finish(hipdnn_flatbuffers_sdk::data_objects::Graph::Pack(builder, graph.get()));
    auto serializedBuffer = builder.Release();

    flatbuffers::Verifier verifier(serializedBuffer.data(), serializedBuffer.size());
    THROW_IF_FALSE(hipdnn_flatbuffers_sdk::data_objects::VerifyGraphBuffer(verifier),
                   HIPDNN_STATUS_INTERNAL_ERROR,
                   "GraphDescriptor::buildSerializedGraph: serialized graph failed verification");

    // Commit only after verification succeeds.
    // Scanned directly: the stamped required-version collapses to a single floor
    // and cannot distinguish pass-by-value from a higher feature floor like ragged.
    _isRuntimePassByValueEnabled = hipdnn_flatbuffers_sdk::utilities::anyTensorIsRuntimePassByValue(
        graph->tensors, [](const auto& tensor) { return tensor.get(); });
    _graphSerializedBuffer = std::move(serializedBuffer);
}

hipdnnPluginConstData_t GraphDescriptor::getSerializedGraph() const
{
    THROW_IF_TRUE(_graphSerializedBuffer.size() == 0,
                  HIPDNN_STATUS_BAD_PARAM,
                  "GraphDescriptor::getSerializedGraph: serialized buffer not populated. "
                  "Call finalize() or buildSerializedGraph() first.");

    return {_graphSerializedBuffer.data(), _graphSerializedBuffer.size()};
}

std::string GraphDescriptor::getSerializedJsonGraph() const
{
    // JSON is reconstructed from the cached binary buffer on each call
    // (binary -> FlatBuffer unpack -> JSON serialize). The JSON representation
    // is not cached because this path is not performance-critical.
    const auto data = getSerializedGraph();

    auto* graph = flatbuffers::GetRoot<hipdnn_flatbuffers_sdk::data_objects::Graph>(
        static_cast<const uint8_t*>(data.ptr));
    const nlohmann::json j = *graph;
    if(const auto path = graph_json_text::findNonFiniteNumberPath(j))
    {
        throw HipdnnException(HIPDNN_STATUS_NOT_SUPPORTED,
                              "Cannot serialize graph to JSON: non-finite number at " + *path);
    }
    return j.dump();
}

void GraphDescriptor::createFromJsonGraph(GraphDescriptor& desc,
                                          const char* jsonGraph,
                                          size_t jsonByteSize)
{
    THROW_IF_NULL(jsonGraph,
                  HIPDNN_STATUS_BAD_PARAM_NULL_POINTER,
                  "GraphDescriptor::createFromJsonGraph: jsonGraph is null");
    THROW_IF_TRUE(jsonByteSize == 0,
                  HIPDNN_STATUS_BAD_PARAM,
                  "GraphDescriptor::createFromJsonGraph: jsonByteSize is 0");

    try
    {
        const auto j = nlohmann::json::parse(jsonGraph, jsonGraph + jsonByteSize);

        flatbuffers::FlatBufferBuilder builder;
        builder.Finish(
            hipdnn_flatbuffers_sdk::json::to<hipdnn_flatbuffers_sdk::data_objects::Graph>(builder,
                                                                                          j));

        auto buf = builder.Release();
        desc.deserializeGraph(buf.data(), buf.size());
    }
    catch(const nlohmann::json::parse_error& e)
    {
        throw HipdnnException(HIPDNN_STATUS_BAD_PARAM,
                              std::string("GraphDescriptor::createFromJsonGraph: invalid JSON: ")
                                  + e.what());
    }
    catch(const HipdnnException&)
    {
        throw;
    }
    catch(const std::exception& e)
    {
        throw HipdnnException(
            HIPDNN_STATUS_BAD_PARAM,
            std::string("GraphDescriptor::createFromJsonGraph: invalid graph data: ") + e.what());
    }
}

hipdnnBackendDescriptorType_t GraphDescriptor::getStaticType()
{
    return HIPDNN_BACKEND_OPERATIONGRAPH_DESCRIPTOR;
}

hipdnnHandle_t GraphDescriptor::getHandle() const
{
    THROW_IF_NULL(_handle, HIPDNN_STATUS_BAD_PARAM, "GraphDescriptor::getHandle: handle is null");
    return _handle;
}

bool GraphDescriptor::isOverrideShapeEnabled() const
{
    return _isOverrideShapeEnabled;
}

bool GraphDescriptor::hasRaggedTensors() const
{
    for(const auto& desc : _operations)
    {
        const auto* op = desc->asGraphOperation();
        for(const auto& tensorDesc : op->getTensorDescriptors())
        {
            if(tensorDesc->getData().ragged_offset_tensor_uid.has_value())
            {
                return true;
            }
        }
    }
    return false;
}

bool GraphDescriptor::hasNonDefaultTensorAlignment() const
{
    // Source of truth: tensor_attributes.fbs -> `alignment: long = 16`.
    static constexpr int64_t K_DEFAULT_TENSOR_ALIGNMENT = 16;
    for(const auto& desc : _operations)
    {
        const auto* op = desc->asGraphOperation();
        for(const auto& tensorDesc : op->getTensorDescriptors())
        {
            if(tensorDesc->getData().alignment != K_DEFAULT_TENSOR_ALIGNMENT)
            {
                return true;
            }
        }
    }
    return false;
}

bool GraphDescriptor::hasRaggedOffsetMultiplier() const
{
    // Source of truth: tensor_attributes.fbs -> `ragged_offset_multiplier: long = 1`.
    static constexpr int64_t K_DEFAULT_RAGGED_OFFSET_MULTIPLIER = 1;
    for(const auto& desc : _operations)
    {
        const auto* op = desc->asGraphOperation();
        for(const auto& tensorDesc : op->getTensorDescriptors())
        {
            if(tensorDesc->getData().ragged_offset_multiplier != K_DEFAULT_RAGGED_OFFSET_MULTIPLIER)
            {
                return true;
            }
        }
    }
    return false;
}

const hipdnn_data_sdk::utilities::Version&
    GraphDescriptor::requiredEngineApiVersion(bool isOverrideShapeEnabled,
                                              bool isRuntimePassByValue) const
{
    return hipdnn_plugin_sdk::computeMinimumEnginePluginApiVersion(isOverrideShapeEnabled,
                                                                   isRuntimePassByValue,
                                                                   hasRaggedTensors(),
                                                                   hasNonDefaultTensorAlignment(),
                                                                   hasRaggedOffsetMultiplier(),
                                                                   hasCuSeqLen(),
                                                                   hasSdpaBwdExtensions());
}

bool GraphDescriptor::hasCuSeqLen() const
{
    for(const auto& desc : _operations)
    {
        // Backend builds with -fno-rtti, so dispatch on the descriptor type and static_cast.
        if(desc->getType() != HIPDNN_BACKEND_OPERATION_SDPA_FWD_DESCRIPTOR)
        {
            continue;
        }
        const auto& data = static_cast<const SdpaFwdOperationDescriptor&>(*desc).getData();
        if(data.cu_seq_len_q_tensor_uid.has_value() || data.cu_seq_len_kv_tensor_uid.has_value())
        {
            return true;
        }
    }
    return false;
}

bool GraphDescriptor::hasSdpaBwdExtensions() const
{
    for(const auto& desc : _operations)
    {
        if(desc->getType() != HIPDNN_BACKEND_OPERATION_SDPA_BWD_DESCRIPTOR_EXT)
        {
            continue;
        }
        const auto& data = static_cast<const SdpaBwdOperationDescriptor&>(*desc).getData();
        if(data.dsink_token_tensor_uid.has_value() || data.rng_dump_tensor_uid.has_value()
           || data.is_deterministic_algorithm)
        {
            return true;
        }
    }
    return false;
}

bool GraphDescriptor::isRuntimePassByValueEnabled() const
{
    return _isRuntimePassByValueEnabled;
}

std::optional<std::array<uint8_t, 16>> GraphDescriptor::getGraphId() const
{
    return _graphId;
}

std::string GraphDescriptor::toString() const
{
    std::string str = "GraphDescriptor: {handle=";
    str += _handle != nullptr ? fmt::format("{:p}", static_cast<const void*>(_handle)) : "null";
    str += ", name=" + (_name.empty() ? std::string("(empty)") : _name);
    str += ", id="
           + (_graphId.has_value() ? hipdnn_flatbuffers_sdk::utilities::formatUuid(*_graphId)
                                   : std::string("(none)"));
    {
        // API entry logging calls toString() while another thread may be serializing the graph.
        const std::lock_guard<std::mutex> lock(_graphSerializedBufferMutex);
        str += ", serializedGraphSize=" + std::to_string(_graphSerializedBuffer.size());
    }
    str += '}';
    return str;
}

} // namespace hipdnn_backend
