// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include <functional>
#include <memory>
#include <string>
#include <vector>

#include <hipdnn_data_sdk/utilities/VersionUtils.hpp>
#include <hipdnn_plugin_sdk/PluginApiDataTypes.h>

#include "ApplicabilityManager.hpp"
#include "ApplicabilityPool.hpp"
#include "GraphSchema.hpp"
#include "Handle.hpp"
#include "compilation/IKernelCompiler.hpp"
#include "device/IDevicePropertyProvider.hpp"

namespace hip_kernel_provider::core
{

/*
 * Container class to manage the instantiation and ownership of all HIP kernel plan builders
 * and engines. The class designs use dependency injection to get the components they need
 * in order to function.
 *
 * The construction sequence should contain no logic other than the creation of various classes.
 * If logic is needed, it should be placed in a separate function that can be called after the
 * container has finished constructing all its components.
 */
class Container
{
public:
    Container();
    ~Container();

    // Copy engine IDs into a buffer.
    // If maxEngines == 0: Does not copy, only queries total count.
    // If maxEngines > 0: Copies up to maxEngines IDs into *engineIds, sets numEngines to number
    // copied. Returns: Total number of available engines (regardless of maxEngines value).
    static uint32_t copyEngineIds(int64_t* engineIds, uint32_t maxEngines, uint32_t& numEngines);

    // The plugin SDK detects this member by callability and exports
    // hipdnnEnginePluginGetEngineName on its behalf; a signature it cannot call reads as
    // opting out and every engine falls back to a hexadecimal rendering of its ID.
    // Returns: BAD_PARAM if name is null, NOT_APPLICABLE for an unrecognized engineId, and
    // SUCCESS with *name pointing at a NUL-terminated name valid for the library's lifetime.
    static hipdnnPluginStatus_t getEngineName(int64_t engineId, const char** name);

    // The plugin SDK detects this member as it does getEngineName and exports
    // hipdnnEnginePluginGetEngineRevisions on its behalf; hipDNN keys each engine's cached
    // results on the two strings (RFC 0026 §7.1, §7.4).
    // Returns: BAD_PARAM if either output is null; NOT_APPLICABLE for an unrecognized
    // engineId or an engine with no revisions of its own (hipDNN then uses the plugin's build
    // ID); SUCCESS with both pointing at non-empty strings valid for the library's lifetime.
    static hipdnnPluginStatus_t getEngineRevisions(int64_t engineId,
                                                   const char** selectorRevision,
                                                   const char** codegenRevision);

    ApplicabilityManager& getEngineManager();

private:
    struct Revisions
    {
        std::string selector;
        std::string codegen;
    };

    struct EngineDefinition
    {
        int64_t id;
        std::string name;
        std::function<std::unique_ptr<hipdnn_plugin_sdk::IEngine<Handle, Settings, Context>>(
            const device::IDevicePropertyProvider&)>
            createEngine;
        /// The newest graph schema the engine's applicability was reviewed against
        /// (GraphSchema.hpp): the provider baseline unless the engine opts in. An
        /// ingestor engine's is its UED's `sdk_version`.
        hipdnn_data_sdk::utilities::Version maxGraphSchema = providerBaselineGraphSchema();
        /// Computes what getEngineRevisions reports on first query for this engine, or null
        /// when the engine has no revisions of its own (hipDNN then falls back to the
        /// plugin's build ID). Memoized once per engine for the library's lifetime.
        std::function<Revisions()> computeRevisions;
    };

    static const std::vector<EngineDefinition>& getEngineDefinitions();

    // Declared first so it is released last, after every engine this Container built. A
    // SharedKpackArchives lease under HIPDNN_ENABLE_KERNEL_INGESTOR, null otherwise; typed
    // opaquely so this class's layout does not depend on the flag. The last Container
    // releasing its lease closes every kpack archive the ingestor's loads opened.
    std::shared_ptr<void> _kpackArchiveLease;
    std::unique_ptr<device::IDevicePropertyProvider> _devicePropertyProvider;
    std::unique_ptr<compilation::IKernelCompiler> _kernelCompiler;
    std::unique_ptr<ApplicabilityManager> _engineManager;
    // Declared after the engine manager, so its threads are joined before the engines go.
    ApplicabilityPool _applicabilityPool;
};

} // namespace hip_kernel_provider::core
