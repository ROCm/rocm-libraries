// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include <atomic>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include <hip/hip_runtime.h>
#include <hipdnn_data_sdk/utilities/VersionUtils.hpp>
#include <hipdnn_plugin_sdk/PluginCacheApi.h>

#include "EngineRevisions.hpp"
#include "PluginCore.hpp"

namespace hipdnn_backend::cache
{
class PluginCacheContext;
} // namespace hipdnn_backend::cache

namespace hipdnn_backend::plugin
{

class EnginePlugin : public PluginBase
{
protected:
    // The constructor is protected to prevent direct instantiation of the class.
    EnginePlugin(SharedLibrary&& lib);

    // We need this to allow mocking this class
    EnginePlugin();

public:
    /**
     * @brief Returns the plugin's API version parsed into a structured
     *        `Version` object, or `std::nullopt` if the version string is
     *        malformed.
     *
     * The version string is read and parsed once, at plugin load. Plugin
     * managers validate this at load time and reject malformed plugin API
     * versions before dispatch.
     */
    virtual std::optional<hipdnn_data_sdk::utilities::Version> parsedApiVersion() const;

    // Functions that don't require a handle (called first)
    virtual std::vector<int64_t> getAllEngineIds() const;

    /**
     * @brief Reports whether this plugin exports the optional engine-name
     *        symbol (`hipdnnEnginePluginGetEngineName`).
     *
     * Symbol presence is the sole predicate for consulting a plugin about names:
     * the version a plugin reports is self-declared, and most leave it at the
     * 1.0.0 baseline.
     */
    virtual bool hasEngineName() const;

    /**
     * @brief Reports whether this plugin exports the optional cache-callback symbol
     *        (`hipdnnPluginSetCacheCallbacks`, engine plugin API 1.8.0).
     */
    virtual bool hasCacheCallbacks() const;

    /**
     * @brief Hands @p context's callback table to the plugin.
     *
     * The table points into @p context, which must outlive the plugin's use of it;
     * PluginCacheContext::create() contexts are never freed. Returns the plugin's status, or
     * `HIPDNN_PLUGIN_STATUS_NOT_APPLICABLE` when the symbol is absent. Never throws.
     */
    virtual hipdnnPluginStatus_t setCacheCallbacks(const cache::PluginCacheContext& context) const;

    /// The path the plugin library was loaded from; empty for mock construction.
    const std::filesystem::path& libraryPath() const;

    /**
     * @brief Queries the plugin for the canonical name of an engine.
     *
     * Returns `std::nullopt` when the symbol is absent, when the plugin answers
     * `HIPDNN_PLUGIN_STATUS_NOT_APPLICABLE`, or when the returned string is null
     * or empty. Throws `HipdnnException` on any other status: declining is
     * spelled `NOT_APPLICABLE`, so a failure status is a defect.
     *
     * @param engineId Engine ID as reported by `getAllEngineIds()`.
     */
    [[nodiscard]] virtual std::optional<std::string> getEngineName(int64_t engineId) const;

    /**
     * @brief Reports whether this plugin exports the optional engine-revisions
     *        symbol (`hipdnnEnginePluginGetEngineRevisions`, engine plugin API 1.8.0).
     */
    virtual bool hasEngineRevisions() const;

    /**
     * @brief Queries the plugin for an engine's code revisions (RFC 0026 §7.1, §7.4).
     *
     * Returns `std::nullopt` when the symbol is absent, when the plugin answers anything but
     * `HIPDNN_PLUGIN_STATUS_SUCCESS`, or when either string is null or empty; the caller then
     * falls back to the library's identity. A status other than `NOT_APPLICABLE` is logged,
     * once per plugin. Never throws: revisions only decide what the cache may reuse.
     *
     * @param engineId Engine ID as reported by `getAllEngineIds()`.
     */
    [[nodiscard]] virtual std::optional<EngineRevisions> getEngineRevisions(int64_t engineId) const;

    // Handle lifecycle functions
    virtual hipdnnEnginePluginHandle_t createHandle() const;
    virtual void setStream(hipdnnEnginePluginHandle_t handle, hipStream_t stream) const;

    // Engine discovery and configuration functions
    virtual std::vector<int64_t>
        getApplicableEngineIds(hipdnnEnginePluginHandle_t handle,
                               const hipdnnPluginConstData_t* opGraph) const;
    static void validateApplicableEngineIds(const std::vector<int64_t>& engineIds,
                                            const std::vector<int64_t>& allEngineIds);
    virtual void getEngineDetails(hipdnnEnginePluginHandle_t handle,
                                  int64_t engineId,
                                  const hipdnnPluginConstData_t* opGraph,
                                  hipdnnPluginConstData_t* engineDetails) const;
    virtual void enumerateCandidates(hipdnnEnginePluginHandle_t handle,
                                     const hipdnnPluginConstData_t* engineConfig,
                                     const hipdnnPluginConstData_t* opGraph,
                                     uint64_t offset,
                                     uint64_t limit,
                                     hipdnnPluginConstData_t* engineDetails) const;
    /// Returns false when the optional prediction capability is unavailable. Output follows
    /// the engine-details allocation protocol. The requested metric is engineConfig's
    /// ranking_metric; EnginePluginResourceManager validates the response.
    virtual bool getPrediction(hipdnnEnginePluginHandle_t handle,
                               const hipdnnPluginConstData_t* engineConfig,
                               const hipdnnPluginConstData_t* opGraph,
                               hipdnnEnginePredictionKind_t kind,
                               bool evaluate,
                               hipdnnPluginConstData_t* prediction) const;
    virtual size_t getWorkspaceSize(hipdnnEnginePluginHandle_t handle,
                                    const hipdnnPluginConstData_t* engineConfig,
                                    const hipdnnPluginConstData_t* opGraph) const;
    virtual size_t getWorkspaceSize(hipdnnEnginePluginHandle_t handle,
                                    hipdnnEnginePluginExecutionContext_t executionContext) const;

    // Execution functions
    [[nodiscard]] virtual hipdnnEnginePluginExecutionContext_t
        createExecutionContext(hipdnnEnginePluginHandle_t handle,
                               const hipdnnPluginConstData_t* engineConfig,
                               const hipdnnPluginConstData_t* opGraph) const;
    virtual bool supportsExecutionContextSerialization() const;
    virtual void serializeExecutionContext(hipdnnEnginePluginHandle_t handle,
                                           hipdnnEnginePluginExecutionContext_t executionContext,
                                           hipdnnPluginConstData_t* serializedContext) const;
    virtual void
        destroySerializedExecutionContext(hipdnnEnginePluginHandle_t handle,
                                          hipdnnPluginConstData_t* serializedContext) const;
    [[nodiscard]] virtual hipdnnEnginePluginExecutionContext_t createExecutionContextFromSerialized(
        hipdnnEnginePluginHandle_t handle, const hipdnnPluginConstData_t* serializedContext) const;
    virtual void executeOpGraph(hipdnnEnginePluginHandle_t handle,
                                hipdnnEnginePluginExecutionContext_t executionContext,
                                void* workspace,
                                const hipdnnPluginDeviceBuffer_t* deviceBuffers,
                                uint32_t numDeviceBuffers) const;

    /**
     * @brief Reports whether this plugin exports the optional override-execute
     *        symbol (`hipdnnEnginePluginExecuteOpGraphWithOverrides`).
     *
     * Plugins that report an older API version are filtered out for graphs
     * that opt in to overridable tensor shapes. Per RFC 0008 §4.6, callers
     * must still check this predicate before override dispatch so a plugin
     * that reports a recent-enough API version but omits the optional symbol
     * yields a clean `HIPDNN_STATUS_NOT_SUPPORTED` rather than a
     * missing-symbol crash.
     */
    virtual bool hasOverrideExecute() const;

    /**
     * @brief Override-aware execute dispatch (RFC 0008 §4.5).
     *
     * Wraps the optional `hipdnnEnginePluginExecuteOpGraphWithOverrides`
     * symbol. Callers must guard with `hasOverrideExecute()`; invoking this
     * method on a plugin that did not export the symbol throws
     * `HIPDNN_STATUS_NOT_SUPPORTED`.
     *
     * Pointer-lifetime contract: all override pointers (and the inner
     * per-tensor shape/stride buffers reachable through them) must remain
     * valid for the duration of the call. The plugin is forbidden from
     * retaining any of them. See RFC 0008 §4.6.
     */
    virtual void executeOpGraphWithOverrides(hipdnnEnginePluginHandle_t handle,
                                             hipdnnEnginePluginExecutionContext_t executionContext,
                                             void* workspace,
                                             const hipdnnPluginDeviceBuffer_t* deviceBuffers,
                                             uint32_t numDeviceBuffers,
                                             uint32_t numOverrides,
                                             const int64_t* overrideUniqueIds,
                                             const uint32_t* overrideLengths,
                                             const int64_t* const* overrideShapes,
                                             const int64_t* const* overrideStrides) const;

    // Cleanup functions (called in reverse order)
    virtual void
        destroyExecutionContext(hipdnnEnginePluginHandle_t handle,
                                hipdnnEnginePluginExecutionContext_t executionContext) const;
    virtual void destroyEngineDetails(hipdnnEnginePluginHandle_t handle,
                                      hipdnnPluginConstData_t* engineDetails) const;
    virtual void destroyHandle(hipdnnEnginePluginHandle_t handle) const;

    static hipdnnPluginType_t getPluginType()
    {
        return HIPDNN_PLUGIN_TYPE_ENGINE;
    }

protected:
    // Parses a raw plugin API version string. Logs a warning naming the plugin
    // and returns std::nullopt when the string is malformed.
    static std::optional<hipdnn_data_sdk::utilities::Version>
        parseApiVersion(std::string_view rawVersion, const std::string& pluginName);

private:
    void resolveSymbols();

#ifndef NDEBUG
    bool _initialized = false;
#endif

    mutable std::vector<int64_t> _allEngineIds;

    // Set once by the SharedLibrary constructor; empty for mock construction.
    std::optional<hipdnn_data_sdk::utilities::Version> _parsedApiVersion;

    hipdnnPluginStatus_t (*_funcGetAllEngineIds)(int64_t*, uint32_t, uint32_t*);
    hipdnnPluginStatus_t (*_funcCreateHandle)(hipdnnEnginePluginHandle_t*);
    hipdnnPluginStatus_t (*_funcDestroyHandle)(hipdnnEnginePluginHandle_t);
    hipdnnPluginStatus_t (*_funcSetStream)(hipdnnEnginePluginHandle_t, hipStream_t);
    hipdnnPluginStatus_t (*_funcGetApplicableEngineIds)(
        hipdnnEnginePluginHandle_t, const hipdnnPluginConstData_t*, int64_t*, uint32_t, uint32_t*);
    hipdnnPluginStatus_t (*_funcGetEngineDetails)(hipdnnEnginePluginHandle_t,
                                                  int64_t,
                                                  const hipdnnPluginConstData_t*,
                                                  hipdnnPluginConstData_t*);
    hipdnnPluginStatus_t (*_funcEnumerateCandidates)(hipdnnEnginePluginHandle_t,
                                                     const hipdnnPluginConstData_t*,
                                                     const hipdnnPluginConstData_t*,
                                                     uint64_t,
                                                     uint64_t,
                                                     hipdnnPluginConstData_t*)
        = nullptr;
    hipdnnPluginStatus_t (*_funcGetPrediction)(hipdnnEnginePluginHandle_t,
                                               const hipdnnPluginConstData_t*,
                                               const hipdnnPluginConstData_t*,
                                               hipdnnEnginePredictionKind_t,
                                               int32_t,
                                               hipdnnPluginConstData_t*)
        = nullptr;
    hipdnnPluginStatus_t (*_funcDestroyEngineDetails)(hipdnnEnginePluginHandle_t,
                                                      hipdnnPluginConstData_t*);
    hipdnnPluginStatus_t (*_funcGetWorkspaceSize)(hipdnnEnginePluginHandle_t,
                                                  const hipdnnPluginConstData_t*,
                                                  const hipdnnPluginConstData_t*,
                                                  size_t*);
    hipdnnPluginStatus_t (*_funcCreateExecutionContext)(hipdnnEnginePluginHandle_t,
                                                        const hipdnnPluginConstData_t*,
                                                        const hipdnnPluginConstData_t*,
                                                        hipdnnEnginePluginExecutionContext_t*);
    hipdnnPluginStatus_t (*_funcDestroyExecutionContext)(hipdnnEnginePluginHandle_t,
                                                         hipdnnEnginePluginExecutionContext_t);
    hipdnnPluginStatus_t (*_funcSerializeExecutionContext)(hipdnnEnginePluginHandle_t,
                                                           hipdnnEnginePluginExecutionContext_t,
                                                           hipdnnPluginConstData_t*);
    hipdnnPluginStatus_t (*_funcDestroySerializedExecutionContext)(hipdnnEnginePluginHandle_t,
                                                                   hipdnnPluginConstData_t*);
    hipdnnPluginStatus_t (*_funcCreateExecutionContextFromSerialized)(
        hipdnnEnginePluginHandle_t,
        const hipdnnPluginConstData_t*,
        hipdnnEnginePluginExecutionContext_t*);
    hipdnnPluginStatus_t (*_funcGetWorkspaceSizeFromExecutionContext)(
        hipdnnEnginePluginHandle_t, hipdnnEnginePluginExecutionContext_t, size_t*);
    hipdnnPluginStatus_t (*_funcExecuteOpGraph)(hipdnnEnginePluginHandle_t,
                                                hipdnnEnginePluginExecutionContext_t,
                                                void*,
                                                const hipdnnPluginDeviceBuffer_t*,
                                                uint32_t);

    // Optional override-execute symbol (RFC 0008 §4.5). Resolved via
    // tryAssignSymbol; nullptr when the plugin does not export it.
    hipdnnPluginStatus_t (*_funcExecuteOpGraphWithOverrides)(hipdnnEnginePluginHandle_t,
                                                             hipdnnEnginePluginExecutionContext_t,
                                                             void*,
                                                             const hipdnnPluginDeviceBuffer_t*,
                                                             uint32_t,
                                                             uint32_t,
                                                             const int64_t*,
                                                             const uint32_t*,
                                                             const int64_t* const*,
                                                             const int64_t* const*)
        = nullptr; ///< Default nullptr is load-bearing: tryAssignSymbol leaves this untouched when the symbol is absent.

    // Optional engine-name symbol, engine plugin API 1.4.0 and newer.
    hipdnnPluginStatus_t (*_funcGetEngineName)(int64_t, const char**)
        = nullptr; ///< Default nullptr is load-bearing: tryAssignSymbol leaves this untouched when the symbol is absent.

    // Optional cache-callback symbol, engine plugin API 1.8.0 and newer.
    hipdnnPluginStatus_t (*_funcSetCacheCallbacks)(const hipdnnPluginCacheCallbacks_t*)
        = nullptr; ///< Default nullptr is load-bearing: tryAssignSymbol leaves this untouched when the symbol is absent.

    // Optional engine-revisions symbol, engine plugin API 1.8.0 and newer.
    hipdnnPluginStatus_t (*_funcGetEngineRevisions)(int64_t, const char**, const char**)
        = nullptr; ///< Default nullptr is load-bearing: tryAssignSymbol leaves this untouched when the symbol is absent.

    // Whether a failing getEngineRevisions answer has been logged. Atomic because
    // EnginePluginManager queries getEngineRevisions lazily on first cache lookup.
    mutable std::atomic<bool> _engineRevisionsFailureLogged{false};

    friend class PluginManagerBase<EnginePlugin>;
};

} // namespace hipdnn_backend::plugin
