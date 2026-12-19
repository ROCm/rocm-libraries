// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <algorithm>
#include <cassert>
#include <limits>

#include "EnginePlugin.hpp"
#include "cache/PluginCacheBridge.hpp"
#include <hipdnn_data_sdk/utilities/EngineNames.hpp>

namespace hipdnn_backend
{
namespace plugin
{

EnginePlugin::EnginePlugin(SharedLibrary&& lib)
    : PluginBase(std::move(lib))
{
    resolveSymbols();
    _parsedApiVersion = parseApiVersion(apiVersion(), cachedName());
}

EnginePlugin::EnginePlugin()
{
    // This constructor is used for mocking purposes in tests.
#ifndef NDEBUG
    _initialized = true;
#endif
}

bool EnginePlugin::hasCacheCallbacks() const
{
    assert(_initialized);
    return _funcSetCacheCallbacks != nullptr;
}

hipdnnPluginStatus_t EnginePlugin::setCacheCallbacks(const cache::PluginCacheContext& context) const
{
    assert(_initialized);
    if(_funcSetCacheCallbacks == nullptr)
    {
        return HIPDNN_PLUGIN_STATUS_NOT_APPLICABLE;
    }
    return _funcSetCacheCallbacks(&context.callbacks());
}

const std::filesystem::path& EnginePlugin::libraryPath() const
{
    return _lib.libraryPath();
}

std::optional<hipdnn_data_sdk::utilities::Version> EnginePlugin::parsedApiVersion() const
{
    return _parsedApiVersion;
}

std::optional<hipdnn_data_sdk::utilities::Version>
    EnginePlugin::parseApiVersion(std::string_view rawVersion, const std::string& pluginName)
{
    try
    {
        return hipdnn_data_sdk::utilities::Version{rawVersion};
    }
    catch(const std::exception& e)
    {
        HIPDNN_BACKEND_LOG_WARN("Plugin '{}' has malformed API version string '{}': {}",
                                pluginName,
                                std::string(rawVersion),
                                e.what());
        return std::nullopt;
    }
}

void EnginePlugin::resolveSymbols()
{
    if(type() != HIPDNN_PLUGIN_TYPE_ENGINE)
    {
        throw HipdnnException(HIPDNN_STATUS_PLUGIN_ERROR, "Wrong plugin type");
    }

    const auto funcNameGetAllEngineIds = "hipdnnEnginePluginGetAllEngineIds";
    _funcGetAllEngineIds = _lib.getSymbol<decltype(_funcGetAllEngineIds)>(funcNameGetAllEngineIds);

    const auto funcNameCreateHandle = "hipdnnEnginePluginCreate";
    _funcCreateHandle = _lib.getSymbol<decltype(_funcCreateHandle)>(funcNameCreateHandle);

    const auto funcNameDestroyHandle = "hipdnnEnginePluginDestroy";
    _funcDestroyHandle = _lib.getSymbol<decltype(_funcDestroyHandle)>(funcNameDestroyHandle);

    const auto funcNameSetStream = "hipdnnEnginePluginSetStream";
    _funcSetStream = _lib.getSymbol<decltype(_funcSetStream)>(funcNameSetStream);

    const auto funcNameGetApplicableEngineIds = "hipdnnEnginePluginGetApplicableEngineIds";
    _funcGetApplicableEngineIds
        = _lib.getSymbol<decltype(_funcGetApplicableEngineIds)>(funcNameGetApplicableEngineIds);

    const auto funcNameGetEngineDetails = "hipdnnEnginePluginGetEngineDetails";
    _funcGetEngineDetails
        = _lib.getSymbol<decltype(_funcGetEngineDetails)>(funcNameGetEngineDetails);

    const auto funcNameDestroyEngineDetails = "hipdnnEnginePluginDestroyEngineDetails";
    _funcDestroyEngineDetails
        = _lib.getSymbol<decltype(_funcDestroyEngineDetails)>(funcNameDestroyEngineDetails);

    const auto funcNameGetWorkspaceSize = "hipdnnEnginePluginGetWorkspaceSize";
    _funcGetWorkspaceSize
        = _lib.getSymbol<decltype(_funcGetWorkspaceSize)>(funcNameGetWorkspaceSize);

    const auto funcNameCreateExecutionContext = "hipdnnEnginePluginCreateExecutionContext";
    _funcCreateExecutionContext
        = _lib.getSymbol<decltype(_funcCreateExecutionContext)>(funcNameCreateExecutionContext);

    const auto funcNameDestroyExecutionContext = "hipdnnEnginePluginDestroyExecutionContext";
    _funcDestroyExecutionContext
        = _lib.getSymbol<decltype(_funcDestroyExecutionContext)>(funcNameDestroyExecutionContext);

    const auto funcNameSerializeExecutionContext = "hipdnnEnginePluginSerializeExecutionContext";
    tryAssignSymbol(_funcSerializeExecutionContext, funcNameSerializeExecutionContext);

    const auto funcNameDestroySerializedExecutionContext
        = "hipdnnEnginePluginDestroySerializedExecutionContext";
    tryAssignSymbol(_funcDestroySerializedExecutionContext,
                    funcNameDestroySerializedExecutionContext);

    const auto funcNameCreateExecutionContextFromSerialized
        = "hipdnnEnginePluginCreateExecutionContextFromSerialized";
    tryAssignSymbol(_funcCreateExecutionContextFromSerialized,
                    funcNameCreateExecutionContextFromSerialized);

    const auto funcNameGetWorkspaceSizeFromExecutionContext
        = "hipdnnEnginePluginGetWorkspaceSizeFromExecutionContext";
    _funcGetWorkspaceSizeFromExecutionContext
        = _lib.getSymbol<decltype(_funcGetWorkspaceSizeFromExecutionContext)>(
            funcNameGetWorkspaceSizeFromExecutionContext);

    const auto funcNameExecuteOpGraph = "hipdnnEnginePluginExecuteOpGraph";
    _funcExecuteOpGraph = _lib.getSymbol<decltype(_funcExecuteOpGraph)>(funcNameExecuteOpGraph);

    // Optional symbol per RFC 0008 §4.5; absence simply means the plugin
    // opts out of override execute.
    if(!tryAssignSymbol(_funcExecuteOpGraphWithOverrides,
                        "hipdnnEnginePluginExecuteOpGraphWithOverrides"))
    {
        HIPDNN_BACKEND_LOG_INFO("Plugin does not support override-aware execute "
                                "(hipdnnEnginePluginExecuteOpGraphWithOverrides not exported)");
    }

    if(!tryAssignSymbol(_funcGetEngineName, "hipdnnEnginePluginGetEngineName"))
    {
        HIPDNN_BACKEND_LOG_INFO("Plugin does not supply engine names "
                                "(hipdnnEnginePluginGetEngineName not exported)");
    }

    if(!tryAssignSymbol(_funcGetEngineRevisions, "hipdnnEnginePluginGetEngineRevisions"))
    {
        HIPDNN_BACKEND_LOG_INFO("Plugin does not report engine revisions; cached results are "
                                "keyed on its library (hipdnnEnginePluginGetEngineRevisions not "
                                "exported)");
    }

    if(!tryAssignSymbol(_funcSetCacheCallbacks, "hipdnnPluginSetCacheCallbacks"))
    {
        HIPDNN_BACKEND_LOG_INFO("Plugin does not use the backend cache "
                                "(hipdnnPluginSetCacheCallbacks not exported)");
    }
    tryAssignSymbol(_funcEnumerateCandidates, "hipdnnEnginePluginEnumerateCandidates");
    tryAssignSymbol(_funcGetPrediction, "hipdnnEnginePluginGetPrediction");

#ifndef NDEBUG
    _initialized = true;
#endif
}

std::vector<int64_t> EnginePlugin::getAllEngineIds() const
{
    assert(_initialized);

    if(!_allEngineIds.empty())
    {
        return _allEngineIds;
    }

    uint32_t numEngines = 0;
    invokePluginFunction("get number of engines", _funcGetAllEngineIds, nullptr, 0u, &numEngines);

    THROW_IF_EQ(numEngines, 0, HIPDNN_STATUS_PLUGIN_ERROR, "No engines found in the plugin");

    const uint32_t maxEngines = numEngines;
    std::vector<int64_t> engineIds(maxEngines);

    invokePluginFunction(
        "get all engine IDs", _funcGetAllEngineIds, engineIds.data(), maxEngines, &numEngines);

    THROW_IF_NE(numEngines,
                maxEngines,
                HIPDNN_STATUS_PLUGIN_ERROR,
                "Number of engines returned does not match the number reported by the plugin");

    std::sort(engineIds.begin(), engineIds.end());
    if(std::adjacent_find(engineIds.begin(), engineIds.end()) != engineIds.end())
    {
        throw HipdnnException(HIPDNN_STATUS_PLUGIN_ERROR, "Duplicate engine IDs found");
    }
    _allEngineIds = engineIds;

    return engineIds;
}

bool EnginePlugin::hasEngineName() const
{
    assert(_initialized);
    return _funcGetEngineName != nullptr;
}

std::optional<std::string> EnginePlugin::getEngineName(int64_t engineId) const
{
    assert(_initialized);

    if(_funcGetEngineName == nullptr)
    {
        HIPDNN_BACKEND_LOG_WARN("Plugin '{}' was asked to name engine {} but does not export "
                                "hipdnnEnginePluginGetEngineName; the engine keeps its ID.",
                                cachedName(),
                                hipdnn_data_sdk::utilities::formatEngineIdHex(engineId));
        return std::nullopt;
    }

    const char* name = nullptr;
    const auto status = _funcGetEngineName(engineId, &name);

    // The SDK emits this entry point even when the container defines no
    // getEngineName, so NOT_APPLICABLE is how a plugin declines.
    if(status == HIPDNN_PLUGIN_STATUS_NOT_APPLICABLE)
    {
        return std::nullopt;
    }

    // Any other status is a defect, not a way to decline.
    if(status != HIPDNN_PLUGIN_STATUS_SUCCESS)
    {
        throw HipdnnException(HIPDNN_STATUS_PLUGIN_ERROR,
                              std::string("Failed to get engine name. Status: ") + toString(status)
                                  + "(" + std::to_string(status)
                                  + "), Error: " + std::string(getLastErrorString()));
    }

    // A name the host cannot use is the same as no name, and an empty one would
    // hash to a value the engine's ID cannot match anyway.
    if(name == nullptr || *name == '\0')
    {
        return std::nullopt;
    }

    return std::string(name);
}

bool EnginePlugin::hasEngineRevisions() const
{
    assert(_initialized);
    return _funcGetEngineRevisions != nullptr;
}

std::optional<EngineRevisions> EnginePlugin::getEngineRevisions(int64_t engineId) const
{
    assert(_initialized);

    if(_funcGetEngineRevisions == nullptr)
    {
        return std::nullopt;
    }

    const char* selector = nullptr;
    const char* codegen = nullptr;
    const auto status = _funcGetEngineRevisions(engineId, &selector, &codegen);

    // NOT_APPLICABLE is how a plugin declines, and the SDK's answer for a container without
    // getEngineRevisions. Anything else is a defect, but the fallback is always safe, so it
    // costs the engine nothing beyond one log line per plugin.
    if(status != HIPDNN_PLUGIN_STATUS_SUCCESS)
    {
        if(status != HIPDNN_PLUGIN_STATUS_NOT_APPLICABLE
           && !_engineRevisionsFailureLogged.exchange(true, std::memory_order_relaxed))
        {
            HIPDNN_BACKEND_LOG_WARN("Plugin '{}' failed to report revisions for engine {} "
                                    "(status {}): {}. Its cached results are keyed on the plugin "
                                    "library instead; later failures from this plugin are not "
                                    "logged.",
                                    cachedName(),
                                    hipdnn_data_sdk::utilities::formatEngineIdHex(engineId),
                                    toString(status),
                                    getLastErrorString());
        }
        return std::nullopt;
    }

    // Treated as NOT_APPLICABLE, as the API documents.
    if(selector == nullptr || *selector == '\0' || codegen == nullptr || *codegen == '\0')
    {
        return std::nullopt;
    }

    return EngineRevisions{selector, codegen, true};
}

hipdnnEnginePluginHandle_t EnginePlugin::createHandle() const
{
    assert(_initialized);
    hipdnnEnginePluginHandle_t handle;
    invokePluginFunction("create engine plugin handle", _funcCreateHandle, &handle);
    return handle;
}

void EnginePlugin::destroyHandle(hipdnnEnginePluginHandle_t handle) const
{
    assert(_initialized);
    invokePluginFunction("destroy engine plugin handle", _funcDestroyHandle, handle);
}

void EnginePlugin::setStream(hipdnnEnginePluginHandle_t handle, hipStream_t stream) const
{
    assert(_initialized);
    invokePluginFunction("set stream for engine plugin handle", _funcSetStream, handle, stream);
}

std::vector<int64_t>
    EnginePlugin::getApplicableEngineIds(hipdnnEnginePluginHandle_t handle,
                                         const hipdnnPluginConstData_t* opGraph) const
{
    assert(_initialized);

    if(_allEngineIds.empty())
    {
        getAllEngineIds();
    }

    const auto maxEngines = static_cast<uint32_t>(_allEngineIds.size());
    std::vector<int64_t> engineIds(maxEngines);
    uint32_t numEngines = 0;

    invokePluginFunction("get applicable engine IDs",
                         _funcGetApplicableEngineIds,
                         handle,
                         opGraph,
                         engineIds.data(),
                         maxEngines,
                         &numEngines);

    if(numEngines == 0)
    {
        return {}; // No applicable engines found
    }

    THROW_IF_LT(maxEngines,
                numEngines,
                HIPDNN_STATUS_PLUGIN_ERROR,
                "More applicable engines than expected");

    engineIds.resize(numEngines);

    validateApplicableEngineIds(engineIds, _allEngineIds);
    return engineIds;
}

void EnginePlugin::validateApplicableEngineIds(const std::vector<int64_t>& engineIds,
                                               const std::vector<int64_t>& allEngineIds)
{
    // The provider's order is a preference for engines that the fallback
    // policy does not rank explicitly. Validate without sorting it away.
    for(auto it = engineIds.begin(); it != engineIds.end(); ++it)
    {
        if(std::find(engineIds.begin(), it, *it) != it)
        {
            throw HipdnnException(HIPDNN_STATUS_PLUGIN_ERROR, "Duplicate engine IDs found");
        }
        if(std::find(allEngineIds.begin(), allEngineIds.end(), *it) == allEngineIds.end())
        {
            throw HipdnnException(HIPDNN_STATUS_PLUGIN_ERROR,
                                  "Engine ID not found in the plugin's known IDs");
        }
    }
}

void EnginePlugin::getEngineDetails(hipdnnEnginePluginHandle_t handle,
                                    int64_t engineId,
                                    const hipdnnPluginConstData_t* opGraph,
                                    hipdnnPluginConstData_t* engineDetails) const
{
    assert(_initialized);
    invokePluginFunction(
        "get engine details", _funcGetEngineDetails, handle, engineId, opGraph, engineDetails);
}

void EnginePlugin::enumerateCandidates(hipdnnEnginePluginHandle_t handle,
                                       const hipdnnPluginConstData_t* engineConfig,
                                       const hipdnnPluginConstData_t* opGraph,
                                       uint64_t offset,
                                       uint64_t limit,
                                       hipdnnPluginConstData_t* engineDetails) const
{
    if(_funcEnumerateCandidates == nullptr)
    {
        throw HipdnnException(HIPDNN_STATUS_NOT_SUPPORTED,
                              "Plugin does not export matched-catalog enumeration");
    }
    const auto status
        = _funcEnumerateCandidates(handle, engineConfig, opGraph, offset, limit, engineDetails);
    if(status == HIPDNN_PLUGIN_STATUS_NOT_APPLICABLE)
    {
        throw HipdnnException(HIPDNN_STATUS_NOT_SUPPORTED,
                              "Engine does not support matched-catalog enumeration");
    }
    if(status != HIPDNN_PLUGIN_STATUS_SUCCESS)
    {
        throw HipdnnException(HIPDNN_STATUS_PLUGIN_ERROR,
                              std::string("Candidate enumeration failed: ")
                                  + std::string(getLastErrorString()));
    }
}

bool EnginePlugin::getPrediction(hipdnnEnginePluginHandle_t handle,
                                 const hipdnnPluginConstData_t* engineConfig,
                                 const hipdnnPluginConstData_t* opGraph,
                                 hipdnnEnginePredictionKind_t kind,
                                 bool evaluate,
                                 hipdnnPluginConstData_t* prediction) const
{
    assert(_initialized);
    *prediction = {nullptr, 0};
    if(_funcGetPrediction == nullptr)
    {
        return false;
    }
    const auto status
        = _funcGetPrediction(handle, engineConfig, opGraph, kind, evaluate ? 1 : 0, prediction);
    if(status == HIPDNN_PLUGIN_STATUS_NOT_APPLICABLE)
    {
        return false;
    }
    if(status != HIPDNN_PLUGIN_STATUS_SUCCESS)
    {
        throw HipdnnException(HIPDNN_STATUS_PLUGIN_ERROR,
                              std::string("Engine prediction failed: ")
                                  + std::string(getLastErrorString()));
    }
    return true;
}

void EnginePlugin::destroyEngineDetails(hipdnnEnginePluginHandle_t handle,
                                        hipdnnPluginConstData_t* engineDetails) const

{
    assert(_initialized);
    invokePluginFunction(
        "destroy engine details", _funcDestroyEngineDetails, handle, engineDetails);
}

size_t EnginePlugin::getWorkspaceSize(hipdnnEnginePluginHandle_t handle,
                                      const hipdnnPluginConstData_t* engineConfig,
                                      const hipdnnPluginConstData_t* opGraph) const
{
    assert(_initialized);
    size_t workspaceSize = 0;
    invokePluginFunction(
        "get workspace size", _funcGetWorkspaceSize, handle, engineConfig, opGraph, &workspaceSize);
    return workspaceSize;
}

size_t EnginePlugin::getWorkspaceSize(hipdnnEnginePluginHandle_t handle,
                                      hipdnnEnginePluginExecutionContext_t executionContext) const
{
    assert(_initialized);
    size_t workspaceSize = 0;
    invokePluginFunction("get workspace size from execution context",
                         _funcGetWorkspaceSizeFromExecutionContext,
                         handle,
                         executionContext,
                         &workspaceSize);
    return workspaceSize;
}

hipdnnEnginePluginExecutionContext_t
    EnginePlugin::createExecutionContext(hipdnnEnginePluginHandle_t handle,
                                         const hipdnnPluginConstData_t* engineConfig,
                                         const hipdnnPluginConstData_t* opGraph) const
{
    assert(_initialized);
    hipdnnEnginePluginExecutionContext_t execContext;
    invokePluginFunction("create execution context",
                         _funcCreateExecutionContext,
                         handle,
                         engineConfig,
                         opGraph,
                         &execContext);
    return execContext;
}

bool EnginePlugin::supportsExecutionContextSerialization() const
{
    assert(_initialized);
    return _funcSerializeExecutionContext != nullptr
           && _funcDestroySerializedExecutionContext != nullptr
           && _funcCreateExecutionContextFromSerialized != nullptr;
}

void EnginePlugin::serializeExecutionContext(hipdnnEnginePluginHandle_t handle,
                                             hipdnnEnginePluginExecutionContext_t executionContext,
                                             hipdnnPluginConstData_t* serializedContext) const
{
    assert(_initialized);
    if(!supportsExecutionContextSerialization())
    {
        throw HipdnnException(HIPDNN_STATUS_NOT_SUPPORTED,
                              "Engine plugin does not support execution context serialization");
    }

    invokePluginFunction("serialize execution context",
                         _funcSerializeExecutionContext,
                         handle,
                         executionContext,
                         serializedContext);
}

void EnginePlugin::destroySerializedExecutionContext(
    hipdnnEnginePluginHandle_t handle, hipdnnPluginConstData_t* serializedContext) const
{
    assert(_initialized);
    if(!supportsExecutionContextSerialization())
    {
        throw HipdnnException(HIPDNN_STATUS_NOT_SUPPORTED,
                              "Engine plugin does not support execution context serialization");
    }

    invokePluginFunction("destroy serialized execution context",
                         _funcDestroySerializedExecutionContext,
                         handle,
                         serializedContext);
}

hipdnnEnginePluginExecutionContext_t EnginePlugin::createExecutionContextFromSerialized(
    hipdnnEnginePluginHandle_t handle, const hipdnnPluginConstData_t* serializedContext) const
{
    assert(_initialized);
    if(!supportsExecutionContextSerialization())
    {
        throw HipdnnException(HIPDNN_STATUS_NOT_SUPPORTED,
                              "Engine plugin does not support execution context serialization");
    }

    hipdnnEnginePluginExecutionContext_t execContext;
    invokePluginFunction("create execution context from serialized data",
                         _funcCreateExecutionContextFromSerialized,
                         handle,
                         serializedContext,
                         &execContext);
    return execContext;
}

void EnginePlugin::destroyExecutionContext(
    hipdnnEnginePluginHandle_t handle, hipdnnEnginePluginExecutionContext_t executionContext) const
{
    assert(_initialized);
    invokePluginFunction(
        "destroy execution context", _funcDestroyExecutionContext, handle, executionContext);
}

void EnginePlugin::executeOpGraph(hipdnnEnginePluginHandle_t handle,
                                  hipdnnEnginePluginExecutionContext_t executionContext,
                                  void* workspace,
                                  const hipdnnPluginDeviceBuffer_t* deviceBuffers,
                                  uint32_t numDeviceBuffers) const
{
    assert(_initialized);
    invokePluginFunction("execute op graph",
                         _funcExecuteOpGraph,
                         handle,
                         executionContext,
                         workspace,
                         deviceBuffers,
                         numDeviceBuffers);
}

bool EnginePlugin::hasOverrideExecute() const
{
    assert(_initialized);
    return _funcExecuteOpGraphWithOverrides != nullptr;
}

void EnginePlugin::executeOpGraphWithOverrides(
    hipdnnEnginePluginHandle_t handle,
    hipdnnEnginePluginExecutionContext_t executionContext,
    void* workspace,
    const hipdnnPluginDeviceBuffer_t* deviceBuffers,
    uint32_t numDeviceBuffers,
    uint32_t numOverrides,
    const int64_t* overrideUniqueIds,
    const uint32_t* overrideLengths,
    const int64_t* const* overrideShapes,
    const int64_t* const* overrideStrides) const
{
    assert(_initialized);
    THROW_IF_NULL(_funcExecuteOpGraphWithOverrides,
                  HIPDNN_STATUS_NOT_SUPPORTED,
                  "Plugin does not export hipdnnEnginePluginExecuteOpGraphWithOverrides; "
                  "callers must guard with EnginePlugin::hasOverrideExecute() (RFC 0008 §4.6).");
    invokePluginFunction("execute op graph with overrides",
                         _funcExecuteOpGraphWithOverrides,
                         handle,
                         executionContext,
                         workspace,
                         deviceBuffers,
                         numDeviceBuffers,
                         numOverrides,
                         overrideUniqueIds,
                         overrideLengths,
                         overrideShapes,
                         overrideStrides);
}

} // namespace plugin
} // hipdnn_backend
