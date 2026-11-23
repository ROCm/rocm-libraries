// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include "Container.hpp"
#include "device/CurrentDevicePropertyProvider.hpp"

#ifdef HIPDNN_ENGINE_HIP_MLOPS
#include "engines/hip_mlops_engine/HipMlopsEngine.hpp"
#include "engines/hip_mlops_engine/plans/RMSnorm/RMSnormBwdPlanBuilder.hpp"
#include "engines/hip_mlops_engine/plans/RMSnorm/RMSnormPlanBuilder.hpp"
#include "engines/hip_mlops_engine/plans/batchnorm/BatchnormFwdTrainingPlanBuilder.hpp"
#include "engines/hip_mlops_engine/plans/batchnorm/BatchnormPlanBuilder.hpp"
#include "engines/hip_mlops_engine/plans/layernorm/LayernormPlanBuilder.hpp"
#include "engines/hip_mlops_engine/plans/resample/ResampleBwdPlanBuilder.hpp"
#include "engines/hip_mlops_engine/plans/resample/ResamplePlanBuilder.hpp"
#endif

#ifdef HIPDNN_ENGINE_HIP_FLASH2
#include "engines/hip_flash2_engine/HipFlash2Engine.hpp"
#include "engines/hip_flash2_engine/HipFlash2FwdPlanBuilder_v2.hpp"
#endif

#ifdef HIPDNN_ENGINE_ASM_SDPA
#include "engines/asm_sdpa_engine/AsmSdpaEngine.hpp"
#include "engines/asm_sdpa_engine/plans/SdpaBwdPlanBuilder.hpp"
#include "engines/asm_sdpa_engine/plans/SdpaFwdPlanBuilder.hpp"
#endif

#ifdef HIPDNN_GFX1250_SDPA_ALGORITHMS
#include "engines/gfx1250_sdpa_engine/AlgorithmEngine.hpp"
#endif

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR
#include <filesystem>

#include <hipdnn_data_sdk/utilities/PlatformUtils.hpp>
#include <hipdnn_plugin_sdk/PluginApi.h>
#include <hipdnn_plugin_sdk/ingestor/MakeEngine.hpp>

#include "compilation/KpackModuleCache.hpp"
#include "engines/kernel_ingestor_engine/KernelIngestorEngine.hpp"
#endif

#include <hipdnn_data_sdk/logging/Logger.hpp>
#include <hipdnn_data_sdk/utilities/EngineNames.hpp>
#include <hipdnn_data_sdk/utilities/VersionUtils.hpp>
#include <hipdnn_plugin_sdk/PluginLogging.hpp>
#include <hipdnn_plugin_sdk/PluginVersionConstants.hpp>

namespace hip_kernel_provider::core
{

using namespace hipdnn_data_sdk::utilities;

namespace
{

/// The graph schema the built-in engines' matchers were reviewed against: 1.4.0, the version
/// whose fields each of them gates: ragged tensors (1.3.0), declared alignments (1.3.0) and
/// ragged offset multipliers (1.4.0).
[[maybe_unused]] Version builtInEnginesGraphSchema()
{
    return Version{hipdnn_plugin_sdk::K_RAGGED_OFFSET_MULTIPLIER_MIN_VERSION};
}

} // namespace

const std::vector<Container::EngineDefinition>& Container::getEngineDefinitions()
{
    static const std::vector<EngineDefinition> s_engineDefinitions = [] {
        std::vector<EngineDefinition> definitions = {
        // HIP_MLOPS_ENGINE
#ifdef HIPDNN_ENGINE_HIP_MLOPS
            {HIP_MLOPS_ENGINE_ID,
             HIP_MLOPS_ENGINE_NAME,
             [](const device::IDevicePropertyProvider& devicePropertyProvider)
                 -> std::unique_ptr<hipdnn_plugin_sdk::IEngine<Handle, Settings, Context>> {
                 auto engine = std::make_unique<HipMlopsEngine>(HIP_MLOPS_ENGINE_ID);
                 const compilation::IKernelCompiler& kernelCompiler = engine->getKernelCompiler();
                 engine->addPlanBuilder(std::make_unique<batchnorm::BatchnormPlanBuilder>(
                     kernelCompiler, devicePropertyProvider));
                 engine->addPlanBuilder(
                     std::make_unique<batchnorm::BatchnormFwdTrainingPlanBuilder>(
                         kernelCompiler, devicePropertyProvider));
                 engine->addPlanBuilder(std::make_unique<rmsnorm::RMSnormPlanBuilder>(
                     kernelCompiler, devicePropertyProvider));
                 engine->addPlanBuilder(std::make_unique<rmsnorm::RMSnormBwdPlanBuilder>(
                     kernelCompiler, devicePropertyProvider));
                 engine->addPlanBuilder(std::make_unique<layernorm::LayernormPlanBuilder>(
                     kernelCompiler, devicePropertyProvider));
                 engine->addPlanBuilder(std::make_unique<resample::ResamplePlanBuilder>(
                     kernelCompiler, devicePropertyProvider));
                 engine->addPlanBuilder(std::make_unique<resample::ResampleBwdPlanBuilder>(
                     kernelCompiler, devicePropertyProvider));
                 return engine;
             },
             // Reviewed against graph schema 1.4.0: isApplicable declines ragged tensors and
             // any alignment that is not a multiple of 16 bytes.
             builtInEnginesGraphSchema()},
#endif
#ifdef HIPDNN_ENGINE_HIP_FLASH2
            // HIP_FLASH2_ENGINE: FP16 Flash-Attention 2 V7 (rocWMMA MFMA + causal tile skip)
            // Complements ASM_SDPA_ENGINE: handles FP16 on gfx942/gfx950.
            // Performance: 78.98 TFLOPS MI325X, 71.27 TFLOPS MI300X (seq=4096 causal D=128).
            {HIP_FLASH2_ENGINE_ID,
             HIP_FLASH2_ENGINE_NAME,
             [](const device::IDevicePropertyProvider& /*devicePropertyProvider*/)
                 -> std::unique_ptr<hipdnn_plugin_sdk::IEngine<Handle, Settings, Context>> {
                 auto engine = std::make_unique<hip_flash2_engine::HipFlash2Engine>();
                 engine->addPlanBuilder(
                     std::make_unique<hip_flash2_engine::HipFlash2FwdPlanBuilder>());
                 return engine;
             },
             // Reviewed against graph schema 1.4.0: isApplicable declines ragged tensors and
             // any alignment that is not a multiple of 16 bytes.
             builtInEnginesGraphSchema()},
#endif // HIPDNN_ENGINE_HIP_FLASH2
#ifdef HIPDNN_ENGINE_ASM_SDPA
            // ASM_SDPA_ENGINE
            {ASM_SDPA_ENGINE_ID,
             ASM_SDPA_ENGINE_NAME,
             [](const device::IDevicePropertyProvider& /*devicePropertyProvider*/)
                 -> std::unique_ptr<hipdnn_plugin_sdk::IEngine<Handle, Settings, Context>> {
                 auto engine = std::make_unique<asm_sdpa_engine::AsmSdpaEngine>();
                 engine->addPlanBuilder(std::make_unique<asm_sdpa_engine::SdpaFwdPlanBuilder>());
                 engine->addPlanBuilder(std::make_unique<asm_sdpa_engine::SdpaBwdPlanBuilder>());
                 return engine;
             },
             // Reviewed against graph schema 1.4.0: the forward serves ragged Q/K/V/O whose
             // offset multiplier equals the sequence stride (AITER group mode), the backward
             // declines ragged tensors, and both decline alignments that are not a multiple of
             // 16 bytes.
             builtInEnginesGraphSchema()},
#endif
#ifdef HIPDNN_GFX1250_SDPA_ALGORITHMS
            {engineNameToId(gfx1250_sdpa_engine::SPLIT_KV_ENGINE_NAME),
             gfx1250_sdpa_engine::SPLIT_KV_ENGINE_NAME,
             [](const device::IDevicePropertyProvider& properties) {
                 return gfx1250_sdpa_engine::makeEngine(gfx1250_sdpa_engine::Direction::Forward,
                                                       properties);
             },
             builtInEnginesGraphSchema()},
            {engineNameToId(gfx1250_sdpa_engine::GROUPED_BACKWARD_ENGINE_NAME),
             gfx1250_sdpa_engine::GROUPED_BACKWARD_ENGINE_NAME,
             [](const device::IDevicePropertyProvider& properties) {
                 return gfx1250_sdpa_engine::makeEngine(gfx1250_sdpa_engine::Direction::Backward,
                                                       properties);
             },
             builtInEnginesGraphSchema()},
#endif
        };

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR
        // One ingestor engine per discovered descriptor set, and a set is now a file on
        // disk: adding an engine is an install, not an edit here.
        for(const auto& set : kernel_ingestor_engine::discoverDescriptorSets())
        {
            // engineNameToId, not a provider-side registration: the loader already interned
            // and registered this name, and a second registry over the same process-wide
            // string_view map risks a dangling view.
            const auto engineId = engineNameToId(set.engine.name);
            definitions.push_back(
                {engineId,
                 // The same string the id was hashed from, so the two agree by
                 // construction and hipDNN's load-time engineNameToId(name) == id check
                 // cannot be what drops the engine.
                 set.engine.name,
                 // set aliases discoverDescriptorSets()'s memoized, process-lifetime vector.
                 // Capture by reference: [set] would re-copy a DescriptorSet per engine.
                 [&set](const device::IDevicePropertyProvider& /*devicePropertyProvider*/)
                     -> std::unique_ptr<hipdnn_plugin_sdk::IEngine<Handle, Settings, Context>> {
                     try
                     {
                         // Device facts are resolved per call from the handle, not from
                         // the construction-time provider. Every engine for this set shares
                         // the immutable state discovery built, so a Container -- one per
                         // handle -- copies no kernel and rebuilds no index.
                         if(auto state
                            = kernel_ingestor_engine::discoveredSharedState(set.engine.id))
                         {
                             return hipdnn_plugin_sdk::ingestor::
                                 makeEngine<Handle, Settings, Context>(
                                     kernel_ingestor_engine::withComputedBehaviorNotes(set),
                                     std::move(state),
                                     kernel_ingestor_engine::deviceResolver());
                         }
                         // Unreachable while every discovered set keeps its slot; kept so a
                         // set without one still serves rather than vanishing.
                         return hipdnn_plugin_sdk::ingestor::makeEngine<Handle, Settings, Context>(
                             kernel_ingestor_engine::withComputedBehaviorNotes(set),
                             kernel_ingestor_engine::deviceResolver());
                     }
                     catch(const std::exception& error)
                     {
                         // The loader validates each set, but the engine wrapping its state
                         // can still throw, so that's convention, not a guarantee.
                         // Return null: throwing here would cost HIP_MLOPS and ASM_SDPA too.
                         HIPDNN_PLUGIN_LOG_ERROR("ingestor: engine '"
                                                 << set.engine.name
                                                 << "' failed to construct and is excluded: "
                                                 << error.what());
                         return nullptr;
                     }
                 },
                 // The schema its matchers claim; the plan builder enforces it too.
                 set.engine.sdkVersion});
        }
#endif

        return definitions;
    }();

    return s_engineDefinitions;
}

uint32_t Container::copyEngineIds(int64_t* engineIds, uint32_t maxEngines, uint32_t& numEngines)
{
    const auto& engineDefinitions = getEngineDefinitions();
    auto totalEngines = static_cast<uint32_t>(engineDefinitions.size());

    if(maxEngines == 0)
    {
        numEngines = totalEngines;
        return totalEngines;
    }

    auto enginesToCopy = std::min(maxEngines, totalEngines);
    for(uint32_t i = 0; i < enginesToCopy; ++i)
    {
        engineIds[i] = engineDefinitions[i].id;
    }

    numEngines = enginesToCopy;

    return totalEngines;
}

hipdnnPluginStatus_t Container::getEngineName(int64_t engineId, const char** name)
{
    if(name == nullptr)
    {
        // hipDNN never passes null, so reaching this is a defect on the calling side.
        return HIPDNN_PLUGIN_STATUS_BAD_PARAM;
    }

    for(const auto& engineDefinition : getEngineDefinitions())
    {
        if(engineDefinition.id == engineId)
        {
            *name = engineDefinition.name.c_str();
            return HIPDNN_PLUGIN_STATUS_SUCCESS;
        }
    }

    // The only penalty-free decline: any other failure status costs the engine.
    return HIPDNN_PLUGIN_STATUS_NOT_APPLICABLE;
}

Container::Container()
    : _devicePropertyProvider(std::make_unique<device::CurrentDevicePropertyProvider>())
{
    HIPDNN_PLUGIN_LOG_INFO("Creating Container");

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR
    _kpackArchiveLease = compilation::SharedKpackArchives::lease();

    // Must run before any descriptor-backed engine below can resolve its UMD/UHD/UDD
    // symbols. Safe on every Container construction: registers exactly once per process
    // (see SharedContainerManager).
    kernel_ingestor_engine::registerNativeIngestorSymbols();
#endif

    _engineManager = std::make_unique<ApplicabilityManager>(_applicabilityPool);

    for(const auto& engineDefinition : getEngineDefinitions())
    {
        // Null only when a descriptor-backed engine failed to construct (already logged).
        // Its id stays advertised but never claims a graph -- indistinguishable from an
        // engine that declines everything.
        if(auto engine = engineDefinition.createEngine(*_devicePropertyProvider))
        {
            _engineManager->addEngine(
                std::move(engine), engineDefinition.name, engineDefinition.maxGraphSchema);
        }
    }
}

Container::~Container()
{
    HIPDNN_PLUGIN_LOG_INFO("Destroying Container");
}

ApplicabilityManager& Container::getEngineManager()
{
    return *_engineManager;
}

} // namespace hip_kernel_provider::core
