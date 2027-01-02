// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <unordered_map>

#include <flatbuffers/flatbuffers.h>
#include <hip/hip_runtime.h>

#include <hipdnn_plugin_sdk/EngineManager.hpp>
#include <hipdnn_plugin_sdk/ExecutionContextBase.hpp>
#include <hipdnn_plugin_sdk/PluginApiDataTypes.h>
#include <hipdnn_plugin_sdk/PluginBaseTypes.hpp>
#include <hipdnn_plugin_sdk/interfaces/IEngine.hpp>
#include <hipdnn_plugin_sdk/interfaces/IPlan.hpp>

/// Smallest engine plugin that satisfies the three type contracts of
/// EnginePluginImpl.inl (container, handle, context).
///
/// CodegenFixtureContainer deliberately omits the optional static getEngineName
/// member, so the generated hipdnnEnginePluginGetEngineName entry point takes
/// its fallback branch and reports HIPDNN_PLUGIN_STATUS_NOT_APPLICABLE.
///
/// The engine here computes nothing: it reports itself inapplicable to every
/// graph, so the backend never asks it for a plan.
///
/// Optional capabilities: candidate enumeration declines (NOT_APPLICABLE), engine-level
/// prediction succeeds with UNAVAILABLE, configuration-level prediction declines.
///
/// Built twice. The default build also omits the optional static getEngineRevisions member,
/// so the generated hipdnnEnginePluginGetEngineRevisions reports NOT_APPLICABLE. Built with
/// CODEGEN_FIXTURE_REPORTS_REVISIONS, the container defines it: K_FIXTURE_SELECTOR_REVISION
/// and K_FIXTURE_CODEGEN_REVISION for its engine, one malformed answer for each of the
/// K_FIXTURE_*_REVISIONS_ID probes (IDs it does not declare), NOT_APPLICABLE otherwise.
namespace codegen_fixture
{

/// The single engine ID this fixture exposes. Absent from the static registry,
/// so it renders as "0x000000000000C0DE".
inline constexpr int64_t K_FIXTURE_ENGINE_ID = 0xC0DE;

/// The revisions the CODEGEN_FIXTURE_REPORTS_REVISIONS build reports for K_FIXTURE_ENGINE_ID.
inline constexpr const char* K_FIXTURE_SELECTOR_REVISION = "codegen-fixture-selector-1";
inline constexpr const char* K_FIXTURE_CODEGEN_REVISION = "codegen-fixture-codegen-1";

/// Probe IDs the revisions build answers malformed: SUCCESS with a NULL selector revision,
/// SUCCESS with an empty codegen revision, and HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR.
inline constexpr int64_t K_FIXTURE_NULL_REVISIONS_ID = 0xC0DE01;
inline constexpr int64_t K_FIXTURE_EMPTY_REVISIONS_ID = 0xC0DE02;
inline constexpr int64_t K_FIXTURE_FAILING_REVISIONS_ID = 0xC0DE03;

/// Execution settings.
///
/// Empty on purpose; the type exists only because EngineManager and
/// ExecutionContextBase are parameterized on it.
struct CodegenFixtureSettings
{
};

struct CodegenFixtureHandle;

/// Execution context. The dual inheritance is required by the SDK: the first
/// base supplies opaque-pointer compatibility, the second the plan and settings
/// storage.
struct CodegenFixtureContext
    : HipdnnEnginePluginExecutionContext,
      hipdnn_plugin_sdk::ExecutionContextBase<CodegenFixtureHandle, CodegenFixtureSettings>
{
};

class CodegenFixtureContainer;

using CodegenFixtureEngineManager = hipdnn_plugin_sdk::
    EngineManager<CodegenFixtureHandle, CodegenFixtureSettings, CodegenFixtureContext>;

/// Plugin handle: stream, container, and detached engine-details buffers.
struct CodegenFixtureHandle : HipdnnEnginePluginHandle
{
    void setStream(hipStream_t stream)
    {
        _stream = stream;
    }

    hipStream_t getStream() const
    {
        return _stream;
    }

    std::shared_ptr<CodegenFixtureContainer> container;

    /// Defined out of line so this header does not need the container's
    /// definition, which in turn needs this handle's.
    CodegenFixtureEngineManager& getEngineManager() const;

    /// Keeps a serialized engine-details FlatBuffer alive until the backend
    /// releases it. The map is shared by every thread querying engine details
    /// through this handle (get_knobs_for_engine takes no handle, so threads that
    /// each own a handle still reach the handle of the graph), so every access
    /// takes _engineDetailsBuffersMutex.
    void storeEngineDetailsDetachedBuffer(const void* ptr,
                                          std::unique_ptr<flatbuffers::DetachedBuffer> buffer)
    {
        const std::lock_guard<std::mutex> lock(_engineDetailsBuffersMutex);
        _engineDetailsBuffers[ptr] = std::move(buffer);
    }

    void removeEngineDetailsDetachedBuffer(const void* ptr)
    {
        const std::lock_guard<std::mutex> lock(_engineDetailsBuffersMutex);
        _engineDetailsBuffers.erase(ptr);
    }

private:
    hipStream_t _stream = nullptr;
    std::mutex _engineDetailsBuffersMutex;
    std::unordered_map<const void*, std::unique_ptr<flatbuffers::DetachedBuffer>>
        _engineDetailsBuffers;
};

/// Plan stub. The fixture ships no kernels, so executing it is a caller error.
class CodegenFixturePlan : public hipdnn_plugin_sdk::IPlan<CodegenFixtureHandle>
{
public:
    size_t getWorkspaceSize(const CodegenFixtureHandle& handle) const override;

    void execute(const CodegenFixtureHandle& handle,
                 const hipdnnPluginDeviceBuffer_t* deviceBuffers,
                 uint32_t numDeviceBuffers,
                 void* workspace) const override;
};

/// Engine stub. Applicable to no graph, and declines configuration predictions.
class CodegenFixtureEngine : public hipdnn_plugin_sdk::IEngine<CodegenFixtureHandle,
                                                               CodegenFixtureSettings,
                                                               CodegenFixtureContext>
{
public:
    int64_t id() const override;

    bool isApplicable(
        CodegenFixtureHandle& handle,
        const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph& opGraph) const override;

    void getDetails(CodegenFixtureHandle& handle,
                    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph& opGraph,
                    hipdnnPluginConstData_t& detailsOut) const override;

    size_t getMaxWorkspaceSize(const CodegenFixtureHandle& handle,
                               const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph& opGraph,
                               const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IEngineConfig&
                                   engineConfig) const override;

    void initializeExecutionContext(
        const CodegenFixtureHandle& handle,
        const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph& opGraph,
        const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IEngineConfig& engineConfig,
        CodegenFixtureContext& executionContext) const override;

    hipdnn_flatbuffers_sdk::data_objects::EnginePredictionT
        getPrediction(CodegenFixtureHandle& handle,
                      const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph& opGraph,
                      const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IEngineConfig& config,
                      hipdnnEnginePredictionKind_t kind,
                      bool evaluate) const override;
};

/// Container.
class CodegenFixtureContainer
{
public:
    CodegenFixtureContainer();

    static uint32_t copyEngineIds(int64_t* engineIds, uint32_t maxEngines, uint32_t& numEngines);

#ifdef CODEGEN_FIXTURE_REPORTS_REVISIONS
    /// See the namespace comment for what each engine ID answers.
    static hipdnnPluginStatus_t getEngineRevisions(int64_t engineId,
                                                   const char** selectorRevision,
                                                   const char** codegenRevision);
#endif

    CodegenFixtureEngineManager& getEngineManager();

private:
    CodegenFixtureEngineManager _engineManager;
};

} // namespace codegen_fixture
