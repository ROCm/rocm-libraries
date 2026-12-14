// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <utility>

#include <hipdnn_backend.h>
#include <hipdnn_data_sdk/Visibility.hpp>
#include <hipdnn_data_sdk/utilities/VersionUtils.hpp>

namespace hipdnn_frontend::detail
{

class IHipdnnBackend
{
public:
    virtual ~IHipdnnBackend() = default;

    virtual hipdnnStatus_t create(hipdnnHandle_t* handle) = 0;
    virtual hipdnnStatus_t destroy(hipdnnHandle_t handle) = 0;
    virtual hipdnnStatus_t setStream(hipdnnHandle_t handle, hipStream_t streamId) = 0;
    virtual hipdnnStatus_t getStream(hipdnnHandle_t handle, hipStream_t* streamId) = 0;
    virtual hipdnnStatus_t backendCreateDescriptor(hipdnnBackendDescriptorType_t descriptorType,
                                                   hipdnnBackendDescriptor_t* descriptor)
        = 0;
    virtual hipdnnStatus_t backendDestroyDescriptor(hipdnnBackendDescriptor_t descriptor) = 0;
    virtual hipdnnStatus_t backendExecute(hipdnnHandle_t handle,
                                          hipdnnBackendDescriptor_t executionPlan,
                                          hipdnnBackendDescriptor_t variantPack)
        = 0;
    virtual hipdnnStatus_t backendFinalize(hipdnnBackendDescriptor_t descriptor) = 0;
    virtual hipdnnStatus_t backendGetAttribute(hipdnnBackendDescriptor_t descriptor,
                                               hipdnnBackendAttributeName_t attributeName,
                                               hipdnnBackendAttributeType_t attributeType,
                                               int64_t requestedElementCount,
                                               int64_t* elementCount,
                                               void* arrayOfElements)
        = 0;
    virtual hipdnnStatus_t backendSetAttribute(hipdnnBackendDescriptor_t descriptor,
                                               hipdnnBackendAttributeName_t attributeName,
                                               hipdnnBackendAttributeType_t attributeType,
                                               int64_t elementCount,
                                               const void* arrayOfElements)
        = 0;
    virtual const char* getErrorString(hipdnnStatus_t status) = 0;
    virtual void getLastErrorString(char* message, size_t maxSize) = 0;
    virtual hipdnn_data_sdk::utilities::Version version() = 0;
    virtual const char* versionString() = 0;
    virtual hipdnnStatus_t backendCreateAndDeserializeGraphExt(
        hipdnnBackendDescriptor_t* descriptor, const uint8_t* serializedGraph, size_t graphByteSize)
        = 0;
    virtual hipdnnStatus_t backendGetSerializedBinaryGraphExt(hipdnnBackendDescriptor_t descriptor,
                                                              size_t requestedByteSize,
                                                              size_t* graphByteSize,
                                                              uint8_t* serializedGraph)
        = 0;
    virtual hipdnnStatus_t backendGetSerializedJsonGraphExt(hipdnnBackendDescriptor_t descriptor,
                                                            size_t requestedByteSize,
                                                            size_t* graphByteSize,
                                                            char* serializedJsonGraph)
        = 0;
    virtual hipdnnStatus_t backendCreateAndDeserializeJsonGraphExt(
        hipdnnBackendDescriptor_t* descriptor, const char* jsonGraph, size_t jsonByteSize)
        = 0;
    virtual hipdnnStatus_t
        backendGetSerializedExecutionPlanExt(hipdnnBackendDescriptor_t descriptor,
                                             size_t requestedByteSize,
                                             size_t* planByteSize,
                                             uint8_t* serializedPlan)
        = 0;
    virtual hipdnnStatus_t
        backendCreateAndDeserializeExecutionPlanExt(hipdnnHandle_t handle,
                                                    hipdnnBackendDescriptor_t* descriptor,
                                                    const uint8_t* serializedPlan,
                                                    size_t planByteSize)
        = 0;
    virtual hipdnnStatus_t
        backendGetSerializedBinaryGraphAndPlanExt(hipdnnBackendDescriptor_t graphDescriptor,
                                                  hipdnnBackendDescriptor_t executionPlanDescriptor,
                                                  size_t requestedByteSize,
                                                  size_t* blobByteSize,
                                                  uint8_t* serializedBlob)
        = 0;
    virtual hipdnnStatus_t backendGetSerializedBinaryContentsExt(const uint8_t* serializedBlob,
                                                                 size_t blobByteSize,
                                                                 int* contentFlags)
        = 0;
    virtual void loggingCallbackExt(hipdnnSeverity_t severity, const char* msg) = 0;

    virtual hipdnnStatus_t setEnginePluginPathsExt(size_t numPaths,
                                                   const char* const* pluginPaths,
                                                   hipdnnPluginLoadingMode_ext_t mode)
        = 0;

    virtual hipdnnStatus_t setHeuristicPluginPathsExt(size_t numPaths,
                                                      const char* const* pluginPaths,
                                                      hipdnnPluginLoadingMode_ext_t mode)
        = 0;

    virtual hipdnnStatus_t getLoadedEnginePluginPathsExt(hipdnnHandle_t handle,
                                                         size_t* numPluginPaths,
                                                         char** pluginPaths,
                                                         size_t* maxStringLen)
        = 0;

    // RFC 0007 Section 16: Heuristic policy enumeration
    virtual hipdnnStatus_t getHeuristicPolicyCount(hipdnnHandle_t handle, size_t* numPolicies) = 0;

    virtual hipdnnStatus_t getHeuristicPolicyInfo(hipdnnHandle_t handle,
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
        = 0;

    virtual hipdnnStatus_t setUserLogCallbackExt(hipdnnUserLogCallback_t callback,
                                                 hipdnnSeverity_t minLevel,
                                                 hipdnnLogCallbackMode_t mode,
                                                 hipdnnUserLogCallbackHandle_t userHandle)
        = 0;
    virtual hipdnnStatus_t backendSetGlobalLogLevelExt(hipdnnSeverity_t level) = 0;
    virtual hipdnnStatus_t backendGetGlobalLogLevelExt(hipdnnSeverity_t* level) = 0;

    /// Resolves a loaded engine's ID to the name it carries, following the two-call
    /// pattern of hipdnnGetEngineNameById_ext.
    ///
    /// Declared last, and not pure, so an implementation written against an earlier
    /// header keeps compiling. What it inherits is HIPDNN_STATUS_NOT_SUPPORTED, which
    /// callers read as "this backend cannot name engines" and answer from the built-in
    /// registry instead.
    virtual hipdnnStatus_t getEngineNameByIdExt(hipdnnHandle_t /*handle*/,
                                                int64_t /*engineId*/,
                                                char* /*engineName*/,
                                                size_t* /*engineNameLen*/)
    {
        return HIPDNN_STATUS_NOT_SUPPORTED;
    }

    // Declared last and non-pure so an older backend still satisfies the interface.
    virtual hipdnnStatus_t
        writeEngineRankingResultsExt([[maybe_unused]] hipdnnHandle_t handle,
                                     [[maybe_unused]] hipdnnBackendDescriptor_t graphDescriptor,
                                     [[maybe_unused]] const int64_t* engineIdsInRankOrder,
                                     [[maybe_unused]] size_t engineIdCount,
                                     [[maybe_unused]] hipdnnAutotuneCacheWriteOutcome_ext_t* outcome
                                     = nullptr)
    {
        return HIPDNN_STATUS_NOT_SUPPORTED;
    }

    // Unified cache plugin paths, discovery, and configuration (non-pure for older backends).
    virtual hipdnnStatus_t
        setCachePluginPathsExt([[maybe_unused]] size_t numPaths,
                               [[maybe_unused]] const char* const* pluginPaths,
                               [[maybe_unused]] hipdnnPluginLoadingMode_ext_t mode)
    {
        return HIPDNN_STATUS_NOT_SUPPORTED;
    }

    virtual hipdnnStatus_t getLoadedCachePluginPathsExt([[maybe_unused]] size_t* numPluginPaths,
                                                        [[maybe_unused]] char** pluginPaths,
                                                        [[maybe_unused]] size_t* maxStringLen)
    {
        return HIPDNN_STATUS_NOT_SUPPORTED;
    }

    virtual hipdnnStatus_t getCacheBackendCountExt([[maybe_unused]] size_t* numBackends)
    {
        return HIPDNN_STATUS_NOT_SUPPORTED;
    }

    virtual hipdnnStatus_t getCacheBackendInfoExt([[maybe_unused]] size_t backendIndex,
                                                  [[maybe_unused]] char* schemes,
                                                  [[maybe_unused]] size_t* schemesLen,
                                                  [[maybe_unused]] char* pluginName,
                                                  [[maybe_unused]] size_t* pluginNameLen,
                                                  [[maybe_unused]] char* pluginVersion,
                                                  [[maybe_unused]] size_t* pluginVersionLen,
                                                  [[maybe_unused]] char* apiVersion,
                                                  [[maybe_unused]] size_t* apiVersionLen,
                                                  [[maybe_unused]] int* isBuiltIn)
    {
        return HIPDNN_STATUS_NOT_SUPPORTED;
    }

    virtual hipdnnStatus_t setCacheConfigExt([[maybe_unused]] const hipdnnCacheConfig_ext_t* config)
    {
        return HIPDNN_STATUS_NOT_SUPPORTED;
    }

    virtual hipdnnStatus_t getCacheConfigExt([[maybe_unused]] hipdnnCacheConfig_ext_t* config,
                                             [[maybe_unused]] char* activeScheme,
                                             [[maybe_unused]] size_t* activeSchemeLen,
                                             [[maybe_unused]] char* effectiveStoreUrl,
                                             [[maybe_unused]] size_t* effectiveStoreUrlLen,
                                             [[maybe_unused]] int* overriddenByEnv)
    {
        return HIPDNN_STATUS_NOT_SUPPORTED;
    }

    // HIPDNN_HIDDEN on accessor functions ensures each shared object has its own backendInstance
    HIPDNN_HIDDEN static std::shared_ptr<IHipdnnBackend> getInstance()
    {
        const std::lock_guard<std::mutex> lock(backendMutex());
        return backendInstance();
    }

    template <typename BackendFactory>
    HIPDNN_HIDDEN static std::shared_ptr<IHipdnnBackend>
        getOrCreateInstance(BackendFactory&& factory)
    {
        const std::lock_guard<std::mutex> lock(backendMutex());
        auto& instance = backendInstance();
        if(!instance)
        {
            instance = std::forward<BackendFactory>(factory)();
            registerShutdownHandler();
        }

        return instance;
    }

    HIPDNN_HIDDEN static void setInstance(std::shared_ptr<IHipdnnBackend> instance)
    {
        const std::lock_guard<std::mutex> lock(backendMutex());
        backendInstance() = std::move(instance);
    }

    HIPDNN_HIDDEN static void resetInstance()
    {
        const std::lock_guard<std::mutex> lock(backendMutex());
        backendInstance().reset();
    }

    /// True once process exit has begun (the exit handler registered when the backend
    /// instance was first created has run). Destroy paths check it before looking up the
    /// backend: an object released during static destruction may outlive the backend instance
    /// and the loaded plugins, so its backend resources are left to the operating system.
    HIPDNN_HIDDEN static bool isShutdown() noexcept
    {
        return shutdownFlag().load(std::memory_order_acquire);
    }

private:
    HIPDNN_HIDDEN static std::shared_ptr<IHipdnnBackend>& backendInstance()
    {
        static std::shared_ptr<IHipdnnBackend> s_instance;
        return s_instance;
    }

    HIPDNN_HIDDEN static std::mutex& backendMutex()
    {
        static std::mutex s_mtx;
        return s_mtx;
    }

    // Constant-initialized and trivially destructible, so it stays readable for the whole of
    // static destruction, unlike backendInstance() and backendMutex().
    HIPDNN_HIDDEN static std::atomic<bool>& shutdownFlag() noexcept
    {
        static std::atomic<bool> s_shutdown{false};
        return s_shutdown;
    }

    // Called with backendMutex() held. The instance is first created during main, after the
    // program's namespace-scope objects registered their destructors, so the handler runs
    // before those destructors.
    HIPDNN_HIDDEN static void registerShutdownHandler()
    {
        static bool s_registered = false;
        if(!s_registered)
        {
            std::atexit([] { shutdownFlag().store(true, std::memory_order_release); });
            s_registered = true;
        }
    }
};

} // namespace hipdnn_frontend::detail
