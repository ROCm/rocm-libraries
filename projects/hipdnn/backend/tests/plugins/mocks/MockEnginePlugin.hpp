// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include "plugin/EnginePlugin.hpp"
#include "plugin/SharedLibrary.hpp"

#include <cstdint>
#include <gmock/gmock.h>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace hipdnn_backend::plugin
{

class MockEnginePlugin : public EnginePlugin
{
public:
    // Mock all public methods from EnginePlugin
    MOCK_METHOD(hipdnnEnginePluginHandle_t, createHandle, (), (const));
    MOCK_METHOD(std::vector<int64_t>, getAllEngineIds, (), (const));
    // Left unstubbed, gmock returns false: the "plugin exports no engine names"
    // case, which resolves to the hexadecimal fallback.
    MOCK_METHOD(bool, hasEngineName, (), (const));
    // Left unstubbed, gmock returns false and nullopt: the plugin reports no revisions, so its
    // engines take the library fallback.
    MOCK_METHOD(bool, hasEngineRevisions, (), (const, override));
    MOCK_METHOD(std::optional<EngineRevisions>,
                getEngineRevisions,
                (int64_t engineId),
                (const, override));
    MOCK_METHOD(std::optional<std::string>, getEngineName, (int64_t engineId), (const));
    MOCK_METHOD(void, destroyHandle, (hipdnnEnginePluginHandle_t handle), (const));
    MOCK_METHOD(void, setStream, (hipdnnEnginePluginHandle_t handle, hipStream_t stream), (const));
    MOCK_METHOD(std::vector<int64_t>,
                getApplicableEngineIds,
                (hipdnnEnginePluginHandle_t handle, const hipdnnPluginConstData_t* opGraph),
                (const));
    MOCK_METHOD(void,
                getEngineDetails,
                (hipdnnEnginePluginHandle_t handle,
                 int64_t engineId,
                 const hipdnnPluginConstData_t* opGraph,
                 hipdnnPluginConstData_t* engineDetails),
                (const));
    MOCK_METHOD(void,
                enumerateCandidates,
                (hipdnnEnginePluginHandle_t handle,
                 const hipdnnPluginConstData_t* engineConfig,
                 const hipdnnPluginConstData_t* opGraph,
                 uint64_t offset,
                 uint64_t limit,
                 hipdnnPluginConstData_t* engineDetails),
                (const, override));
    MOCK_METHOD(bool,
                getPrediction,
                (hipdnnEnginePluginHandle_t handle,
                 const hipdnnPluginConstData_t* engineConfig,
                 const hipdnnPluginConstData_t* opGraph,
                 hipdnnEnginePredictionKind_t kind,
                 bool evaluate,
                 hipdnnPluginConstData_t* prediction),
                (const, override));
    MOCK_METHOD(void,
                destroyEngineDetails,
                (hipdnnEnginePluginHandle_t handle, hipdnnPluginConstData_t* engineDetails),
                (const));
    MOCK_METHOD(size_t,
                getWorkspaceSize,
                (hipdnnEnginePluginHandle_t handle,
                 const hipdnnPluginConstData_t* engineConfig,
                 const hipdnnPluginConstData_t* opGraph),
                (const));
    MOCK_METHOD(hipdnnEnginePluginExecutionContext_t,
                createExecutionContext,
                (hipdnnEnginePluginHandle_t handle,
                 const hipdnnPluginConstData_t* engineConfig,
                 const hipdnnPluginConstData_t* opGraph),
                (const));
    MOCK_METHOD(bool, supportsExecutionContextSerialization, (), (const));
    MOCK_METHOD(void,
                serializeExecutionContext,
                (hipdnnEnginePluginHandle_t handle,
                 hipdnnEnginePluginExecutionContext_t executionContext,
                 hipdnnPluginConstData_t* serializedContext),
                (const));
    MOCK_METHOD(void,
                destroySerializedExecutionContext,
                (hipdnnEnginePluginHandle_t handle, hipdnnPluginConstData_t* serializedContext),
                (const));
    MOCK_METHOD(hipdnnEnginePluginExecutionContext_t,
                createExecutionContextFromSerialized,
                (hipdnnEnginePluginHandle_t handle,
                 const hipdnnPluginConstData_t* serializedContext),
                (const));
    MOCK_METHOD(void,
                destroyExecutionContext,
                (hipdnnEnginePluginHandle_t handle,
                 hipdnnEnginePluginExecutionContext_t executionContext),
                (const));
    MOCK_METHOD(size_t,
                getWorkspaceSize,
                (hipdnnEnginePluginHandle_t handle,
                 hipdnnEnginePluginExecutionContext_t executionContext),
                (const));
    MOCK_METHOD(void,
                executeOpGraph,
                (hipdnnEnginePluginHandle_t handle,
                 hipdnnEnginePluginExecutionContext_t executionContext,
                 void* workspace,
                 const hipdnnPluginDeviceBuffer_t* deviceBuffers,
                 uint32_t numDeviceBuffers),
                (const));
    MOCK_METHOD(bool, hasOverrideExecute, (), (const));
    MOCK_METHOD(void,
                executeOpGraphWithOverrides,
                (hipdnnEnginePluginHandle_t handle,
                 hipdnnEnginePluginExecutionContext_t executionContext,
                 void* workspace,
                 const hipdnnPluginDeviceBuffer_t* deviceBuffers,
                 uint32_t numDeviceBuffers,
                 uint32_t numOverrides,
                 const int64_t* overrideUniqueIds,
                 const uint32_t* overrideLengths,
                 const int64_t* const* overrideShapes,
                 const int64_t* const* overrideStrides),
                (const));

    // Mock inherited methods from PluginBase
    MOCK_METHOD(std::string_view, name, (), (const));
    MOCK_METHOD(std::string_view, version, (), (const));
    MOCK_METHOD(std::string_view, apiVersion, (), (const));
    MOCK_METHOD(hipdnnPluginType_t, type, (), (const));
    MOCK_METHOD(hipdnnPluginStatus_t, setLoggingCallback, (hipdnnCallback_t callback), (const));

    // Public so tests can exercise the production parse helper directly.
    using EnginePlugin::parseApiVersion;

    // Re-parses the mocked apiVersion() on every call, so expectations set on
    // apiVersion() after construction drive the parsed result.
    std::optional<hipdnn_data_sdk::utilities::Version> parsedApiVersion() const override
    {
        return parseApiVersion(apiVersion(), cachedName());
    }
};

} // namespace hipdnn_backend::plugin
