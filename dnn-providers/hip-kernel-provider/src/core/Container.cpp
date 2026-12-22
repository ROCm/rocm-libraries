// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include "Container.hpp"
#include "device/CurrentDevicePropertyProvider.hpp"

#ifdef HIPDNN_ENGINE_HIP_FLASH2
#include "engines/hip_flash2_engine/HipFlash2Engine.hpp"
#include "engines/hip_flash2_engine/HipFlash2FwdPlanBuilder_v2.hpp"
#endif

#ifdef HIPDNN_ENGINE_ASM_SDPA
#include "engines/asm_sdpa_engine/AsmSdpaEngine.hpp"
#include "engines/asm_sdpa_engine/plans/SdpaBwdPlanBuilder.hpp"
#include "engines/asm_sdpa_engine/plans/SdpaFwdPlanBuilder.hpp"
#endif

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR
#include "compilation/KpackModuleCache.hpp"
#include "engines/kernel_ingestor_engine/KernelIngestorEngine.hpp"
#include "engines/kernel_ingestor_engine/LazyIngestorEngine.hpp"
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
#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR
                 // The L1 models are read from the roots the lazy runtime of this library
                 // load resolved, so the environment is read once for both.
                 auto engine = std::make_unique<asm_sdpa_engine::AsmSdpaEngine>(
                     [roots = kernel_ingestor_engine::lazyRuntime()->catalog().roots()] {
                         return roots;
                     });
#else
                 auto engine = std::make_unique<asm_sdpa_engine::AsmSdpaEngine>();
#endif
                 engine->addPlanBuilder(std::make_unique<asm_sdpa_engine::SdpaFwdPlanBuilder>());
                 engine->addPlanBuilder(std::make_unique<asm_sdpa_engine::SdpaBwdPlanBuilder>());
                 return engine;
             },
             // Reviewed against graph schema 1.6.0: the forward serves ragged Q/K/V/O whose
             // offset multiplier equals the sequence stride (AITER group mode), with
             // cu_seq_len_q/kv only in that mode, the backward declines ragged tensors and has
             // no cu_seq_len fields, and both decline alignments that are not a multiple of
             // 16 bytes.
             Version{hipdnn_plugin_sdk::K_CU_SEQ_LEN_MIN_API_VERSION}},
#endif
        };

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR
        // One descriptor-backed engine per UED the lazy runtime's UED stage advertised, in
        // its record order (ascending UUID, the order the eager loader yields its sets), and a
        // UED is a file on disk: adding an engine is an install, not an edit here. Only UEDs
        // are read to list them; an engine's other descriptors are read when it completes.
        const auto runtime = kernel_ingestor_engine::lazyRuntime();
        for(const auto& record : runtime->catalog().records())
        {
            definitions.push_back(
                {record.engineId,
                 // The string the id was hashed from (engineNameToId, and the loader already
                 // registered the name), so hipDNN's load-time engineNameToId(name) == id
                 // check cannot be what drops the engine.
                 record.name,
                 // None: the constructor registers the engine from its record, with its gate.
                 {},
                 // The schema its matchers claim; the plan builder enforces it too.
                 record.sdkVersion});
        }
#endif

        return definitions;
    }();

    return s_engineDefinitions;
}

uint32_t Container::copyEngineIds(int64_t* engineIds, uint32_t maxEngines, uint32_t& numEngines)
{
    const auto& engineDefinitions = getEngineDefinitions();
    const auto totalEngines = static_cast<uint32_t>(engineDefinitions.size());

    if(maxEngines == 0)
    {
        numEngines = totalEngines;
        return totalEngines;
    }

    const auto enginesToCopy = std::min(maxEngines, totalEngines);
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

    // In definition order, and never again after this: the manager's order and its choice
    // between the staged and the sequential path are fixed here. Hand-written engines come
    // first in the table, then one engine per UED record in record order; the records are
    // the table's (rediscoverSharedStatesForTesting() keeps them), so the order is the
    // table's.
    for(const auto& engineDefinition : getEngineDefinitions())
    {
        if(!engineDefinition.createEngine)
        {
            continue;
        }
        if(auto engine = engineDefinition.createEngine(*_devicePropertyProvider))
        {
            _engineManager->addEngine(
                std::move(engine), engineDefinition.name, engineDefinition.maxGraphSchema);
        }
    }
#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR
    // A descriptor-backed engine is a proxy that completes on first use, registered with its
    // operation gate, so an engine whose completion declines stays registered and advertised
    // and never claims a graph (RFC 0028 § 4.2, § 4.1). The gate is computed here, never on a
    // query. Every proxy completes in the one runtime taken here, the one whose catalog
    // lists its record.
    const auto runtime = kernel_ingestor_engine::lazyRuntime();
    for(const auto& record : runtime->catalog().records())
    {
        kernel_ingestor_engine::addLazyIngestorEngine(*_engineManager, record, runtime);
    }
#endif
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
