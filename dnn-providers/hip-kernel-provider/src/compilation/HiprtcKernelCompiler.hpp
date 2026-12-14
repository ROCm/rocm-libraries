// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include "CompiledProgram.hpp"
#include "HiprtcModuleCache.hpp"
#include "IKernelCompiler.hpp"
#include "ProgramFetchRecording.hpp"

#include <chrono>
#include <memory>

namespace hip_kernel_provider::compilation
{

class HiprtcKernelCompiler : public IKernelCompiler
{
public:
    std::unique_ptr<ICompiledProgram>
        compile(const std::string& kernelFileName,
                const std::vector<std::string>& options) const override
    {
        // A Program cached on a key of file name and compile options. A program that fails
        // to build is not cached; its own exception is rethrown, rather than the program
        // built a second time to produce it.
        HiprtcModuleCache::lastLoadFailure().reset();
        const auto started = std::chrono::steady_clock::now();
        const auto recorded = ProgramFetchRecording::recordedOnThisThread();
        auto program = moduleCache().getOrLoad(kernelFileName, options);
        if(program)
        {
            // A lookup that constructed the program recorded where it came from; one that
            // did not was served by a module this process already holds.
            if(ProgramFetchRecording::recordedOnThisThread() == recorded)
            {
                ProgramFetchRecording::record({kernelFileName,
                                               CodeSource::IN_PROCESS,
                                               std::chrono::duration<double, std::milli>(
                                                   std::chrono::steady_clock::now() - started)
                                                   .count()});
            }
            return std::make_unique<CompiledProgram>(program);
        }
        if(auto& failure = HiprtcModuleCache::lastLoadFailure(); failure.has_value())
        {
            const auto status = failure->getStatus();
            auto message = failure->getMessage();
            failure.reset();
            throw hipdnn_plugin_sdk::HipdnnPluginException(status, std::move(message));
        }
        return std::make_unique<CompiledProgram>(
            std::make_shared<Program>(kernelFileName, options));
    }

    static HiprtcModuleCache& moduleCache()
    {
        static HiprtcModuleCache s_cache;
        return s_cache;
    }
};

} // namespace hip_kernel_provider::compilation
