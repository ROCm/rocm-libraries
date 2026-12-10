// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include "CodegenFixturePlugin.hpp"

#include <hipdnn_flatbuffers_sdk/data_objects/engine_details_generated.h>
#include <hipdnn_plugin_sdk/PluginException.hpp>

namespace codegen_fixture
{

CodegenFixtureEngineManager& CodegenFixtureHandle::getEngineManager() const
{
    return container->getEngineManager();
}

size_t CodegenFixturePlan::getWorkspaceSize(const CodegenFixtureHandle& /*handle*/) const
{
    return 0;
}

void CodegenFixturePlan::execute(const CodegenFixtureHandle& /*handle*/,
                                 const hipdnnPluginDeviceBuffer_t* /*deviceBuffers*/,
                                 uint32_t /*numDeviceBuffers*/,
                                 void* /*workspace*/) const
{
    throw hipdnn_plugin_sdk::HipdnnPluginException(
        HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
        "The codegen fixture plugin ships no kernels and cannot execute");
}

int64_t CodegenFixtureEngine::id() const
{
    return K_FIXTURE_ENGINE_ID;
}

bool CodegenFixtureEngine::isApplicable(
    CodegenFixtureHandle& /*handle*/,
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph& /*opGraph*/) const
{
    return false;
}

void CodegenFixtureEngine::getDetails(
    CodegenFixtureHandle& handle,
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph& /*opGraph*/,
    hipdnnPluginConstData_t& detailsOut) const
{
    // Engine ID only: no knobs, no behavior notes, and — matching the container's
    // missing getEngineName — no name.
    flatbuffers::FlatBufferBuilder builder;

    const auto engineDetails
        = hipdnn_flatbuffers_sdk::data_objects::CreateEngineDetails(builder, K_FIXTURE_ENGINE_ID);
    builder.Finish(engineDetails);

    auto detachedBuffer = std::make_unique<flatbuffers::DetachedBuffer>(builder.Release());
    detailsOut.ptr = detachedBuffer->data();
    detailsOut.size = detachedBuffer->size();

    handle.storeEngineDetailsDetachedBuffer(detailsOut.ptr, std::move(detachedBuffer));
}

size_t CodegenFixtureEngine::getMaxWorkspaceSize(
    const CodegenFixtureHandle& /*handle*/,
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph& /*opGraph*/,
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IEngineConfig& /*engineConfig*/) const
{
    return 0;
}

void CodegenFixtureEngine::initializeExecutionContext(
    const CodegenFixtureHandle& /*handle*/,
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph& /*opGraph*/,
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IEngineConfig& /*engineConfig*/,
    CodegenFixtureContext& executionContext) const
{
    executionContext.setPlan(std::make_unique<CodegenFixturePlan>());
}

hipdnn_flatbuffers_sdk::data_objects::EnginePredictionT CodegenFixtureEngine::getPrediction(
    CodegenFixtureHandle& handle,
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph& opGraph,
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IEngineConfig& config,
    hipdnnEnginePredictionKind_t kind,
    bool evaluate) const
{
    if(kind == HIPDNN_ENGINE_PREDICTION_CONFIGURATION)
    {
        throw hipdnn_plugin_sdk::HipdnnPluginException(
            HIPDNN_PLUGIN_STATUS_NOT_APPLICABLE, "The fixture has no configurations to predict");
    }
    return IEngine::getPrediction(handle, opGraph, config, kind, evaluate);
}

CodegenFixtureContainer::CodegenFixtureContainer()
{
    _engineManager.addEngine(std::make_unique<CodegenFixtureEngine>());
}

uint32_t CodegenFixtureContainer::copyEngineIds(int64_t* engineIds,
                                                uint32_t maxEngines,
                                                uint32_t& numEngines)
{
    constexpr uint32_t TOTAL_ENGINES = 1;

    // A zero capacity is the backend asking how many IDs exist before it
    // allocates room for them; the entry point guarantees engineIds is non-null
    // for every other capacity.
    if(maxEngines == 0)
    {
        numEngines = TOTAL_ENGINES;
        return TOTAL_ENGINES;
    }

    engineIds[0] = K_FIXTURE_ENGINE_ID;
    numEngines = TOTAL_ENGINES;

    return TOTAL_ENGINES;
}

#ifdef CODEGEN_FIXTURE_REPORTS_REVISIONS
hipdnnPluginStatus_t CodegenFixtureContainer::getEngineRevisions(int64_t engineId,
                                                                 const char** selectorRevision,
                                                                 const char** codegenRevision)
{
    switch(engineId)
    {
    case K_FIXTURE_ENGINE_ID:
        *selectorRevision = K_FIXTURE_SELECTOR_REVISION;
        *codegenRevision = K_FIXTURE_CODEGEN_REVISION;
        return HIPDNN_PLUGIN_STATUS_SUCCESS;
    case K_FIXTURE_NULL_REVISIONS_ID:
        *selectorRevision = nullptr;
        *codegenRevision = K_FIXTURE_CODEGEN_REVISION;
        return HIPDNN_PLUGIN_STATUS_SUCCESS;
    case K_FIXTURE_EMPTY_REVISIONS_ID:
        *selectorRevision = K_FIXTURE_SELECTOR_REVISION;
        *codegenRevision = "";
        return HIPDNN_PLUGIN_STATUS_SUCCESS;
    case K_FIXTURE_FAILING_REVISIONS_ID:
        return HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR;
    default:
        return HIPDNN_PLUGIN_STATUS_NOT_APPLICABLE;
    }
}
#endif

CodegenFixtureEngineManager& CodegenFixtureContainer::getEngineManager()
{
    return _engineManager;
}

} // namespace codegen_fixture
