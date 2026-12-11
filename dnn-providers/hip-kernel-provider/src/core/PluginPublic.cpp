// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <cstdint>

#include "Container.hpp"
#include "Handle.hpp"
#include "version.h"

using namespace hip_kernel_provider::core;

#define HIPDNN_PLUGIN_NAME "hip_kernel_provider_plugin"
#define HIPDNN_PLUGIN_VERSION HIP_KERNEL_PROVIDER_VERSION_STRING
#define HIPDNN_PLUGIN_CONTAINER_TYPE Container
#define HIPDNN_PLUGIN_HANDLE_TYPE Handle
#define HIPDNN_PLUGIN_CONTEXT_TYPE Context

// hipDNN's newest engine plugin API (PluginVersionConstants.hpp K_MAX_SUPPORTED_API_VERSION,
// asserted below), so the backend routes the provider every graph the SDK can express. Which of
// them an engine sees is the provider's schema guard's to say (GraphSchema.hpp): an engine that
// has not opted in still declines any graph needing more than providerBaselineGraphSchema().
#define HIPDNN_PLUGIN_API_VERSION "1.7.0"
#include <hipdnn_plugin_sdk/EnginePluginImpl.inl>

#include <string_view>

#include <hipdnn_plugin_sdk/PluginVersionConstants.hpp>

static_assert(std::string_view(HIPDNN_PLUGIN_API_VERSION)
                  == hipdnn_plugin_sdk::K_MAX_SUPPORTED_API_VERSION,
              "the SDK defines another engine plugin API: review the provider's schema guard "
              "(GraphSchema.hpp) and the engines that opt in, then raise this with it");

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR
#include "engines/kernel_ingestor_engine/IngestorPacks.hpp"

/// Drops every ingestor pack's cached kpack modules and closes every kpack archive the
/// provider retains, so the next dispatch re-reads its archive from disk. FOR TESTS ONLY.
///
/// Deliberately absent from EnginePluginApi.h: this is not part of the plugin ABI, the
/// loader never calls it, and no product code path does either. It is reachable only by
/// a test that dlsym()s it by name, the same way
/// IntegrationGpuKernelIngestorDirectAbi.SelfRegistersAllEngineIds reaches
/// hipdnnEnginePluginGetAllEngineIds.
///
/// Why it has to exist. Module residency is a process-lifetime guarantee -- one
/// hipModule_t per (archive, toc_key, arch), held for the life of the process by
/// design. A test that deliberately corrupts a staged archive to prove the engine
/// reports the damage cannot observe anything if a resident module already serves the
/// plan: the corrupt bytes are read by nothing and the diagnostic never fires.
/// Resetting is the only way to make the next dispatch genuinely re-read the file,
/// short of forking a process per case.
///
/// Clearing releases each cache's own reference only. A module still held by a live
/// plan stays loaded until that plan drops it (KpackModule's destructor does the
/// hipModuleUnload), so this cannot pull a module out from under a running dispatch.
///
/// HIPDNN_PLUGIN_EXPORT is required, not decorative: hip_kernel_provider_impl is built
/// with CXX_VISIBILITY_PRESET hidden (src/CMakeLists.txt:28), so without it this symbol
/// is compiled but never lands in the dynamic table and the dlsym above fails.
extern "C" HIPDNN_PLUGIN_EXPORT void hipdnnEnginePluginResetKpackModuleCacheForTesting()
{
    hip_kernel_provider::kernel_ingestor_engine::resetIngestorModuleCachesForTesting();
}

/// Lowers the per-image byte limit the dgrad AOT engines' batch chunker
/// (every hipkernel:Gfx*ConvDgradAot engine shares it) slices at,
/// inside this loaded plugin, so a small batch exercises the chunked-launch device
/// path without needing a multi-GiB image. FOR TESTS ONLY, for the same reason as
/// hipdnnEnginePluginResetKpackModuleCacheForTesting above: the limit lives in a
/// function-local static (ConvDgradAotGeometry.hpp::batchChunkByteLimitForTesting()),
/// and a test in another TU holds its own copy of that static unless it reaches through
/// this exported symbol into the plugin's own.
extern "C" HIPDNN_PLUGIN_EXPORT void
    hipdnnEnginePluginSetConvDgradAotBatchChunkByteLimitForTesting(int64_t limit)
{
    hip_kernel_provider::kernel_ingestor_engine::setConvDgradAotBatchChunkByteLimitForTesting(
        limit);
}

/// The implicit-GEMM kernel launches every dgrad AOT engine (hipkernel:Gfx950ConvDgradAot,
/// hipkernel:Gfx942ConvDgradAot and hipkernel:Gfx1250ConvDgradAot) has made inside this
/// loaded plugin, one count for all of them and one launch per batch slice, so a test can
/// tell a sliced launch from a whole one. FOR TESTS ONLY, exported for the same reason as the hooks above.
extern "C" HIPDNN_PLUGIN_EXPORT int64_t
    hipdnnEnginePluginConvDgradAotImplicitLaunchCountForTesting()
{
    return hip_kernel_provider::kernel_ingestor_engine::convDgradAotImplicitLaunchCountForTesting();
}

/// Sets the co-resident CTA capacity the gfx950 batchnorm AOT engines (hipkernel:Gfx950Batchnorm
/// InferAot, FwdTrainAot and BwdAot) match and plan their read-once (persistent-grid) kernels
/// with, inside this loaded plugin, so a graph exercises a low-capacity plan (more rows per CTA,
/// or the split fallback) without a device that really holds so few. 0 restores the default. FOR
/// TESTS ONLY, exported for the same reason as the hooks above: the override lives in a
/// function-local static of the plugin, and a test in another TU would set its own copy.
extern "C" HIPDNN_PLUGIN_EXPORT void
    hipdnnEnginePluginSetBatchnormAotResidentCtasForTesting(int64_t ctas)
{
    hip_kernel_provider::kernel_ingestor_engine::setBatchnormAotResidentCtasForTesting(ctas);
}
#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
