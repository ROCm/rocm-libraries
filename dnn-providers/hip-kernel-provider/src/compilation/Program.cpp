// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include "Program.hpp"
#include "CompileCounters.hpp"
#include "HiprtcDiskCache.hpp"
#include "ProgramFetchRecording.hpp"
#include "Utils.hpp"
#include "device/ScopedDevice.hpp"

#include <chrono>
#include <string_view>
#include <utility>

#include "kernel_includes.hpp"
#include "kernel_sources.hpp"
#include <hip/hiprtc.h>
#include <hipdnn_data_sdk/utilities/PlatformUtils.hpp>
#include <hipdnn_data_sdk/utilities/StringUtil.hpp>
#include <hipdnn_plugin_sdk/PluginApiDataTypes.h>
#include <hipdnn_plugin_sdk/PluginException.hpp>
#include <hipdnn_plugin_sdk/PluginLogging.hpp>

namespace hip_kernel_provider::compilation
{

namespace
{

/// Everything the code object depends on: the compiler, the source, every embedded include,
/// and every option -- the target architecture among them.
std::string cacheKey(const std::string& programName,
                     std::string_view source,
                     const std::vector<std::string_view>& includeTexts,
                     const std::vector<const char*>& includeNames,
                     const std::vector<std::string>& options)
{
    return hiprtc_cache::codeObjectKey(
        hiprtc_cache::compilerIdentity(), programName, source, includeTexts, includeNames, options);
}

/// A test hook (TEST_FAIL_COMPILE_ENV): whether @p program is to fail to compile.
bool compileFailureInjected(const std::string& program)
{
    const auto pattern = hipdnn_data_sdk::utilities::getEnv(TEST_FAIL_COMPILE_ENV);
    return !pattern.empty() && program.find(pattern) != std::string::npos;
}

/// DISABLE_HIPRTC_ENV is set to a true value.
bool hiprtcDisabled()
{
    const auto raw = hipdnn_data_sdk::utilities::toLower(
        hipdnn_data_sdk::utilities::trim(hipdnn_data_sdk::utilities::getEnv(DISABLE_HIPRTC_ENV)));
    return raw == "1" || raw == "true" || raw == "on" || raw == "yes";
}

double millisecondsSince(std::chrono::steady_clock::time_point start)
{
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
        .count();
}

} // namespace

std::string Program::codeObjectKey(const std::string& kernelFileName,
                                   const std::vector<std::string>& options)
{
    const auto kernelSrc = hip_plugin::getKernelSrc(kernelFileName.c_str());
    std::vector<std::string_view> includeTexts;
    std::vector<const char*> includeNames;
    hip_plugin::getKernelIncList(includeTexts, includeNames);
    return cacheKey(kernelFileName, kernelSrc, includeTexts, includeNames, options);
}

Program::Program(const std::string& kernelFileName, const std::vector<std::string>& options)
    : Program(
          kernelFileName, compileBinary(kernelFileName, options), device::currentDeviceOrdinal())
{
}

Program::Program(std::string programName, Binary binary, int deviceOrdinal)
    : _programName(std::move(programName))
    , _binary(std::move(binary))
    , _deviceOrdinal(deviceOrdinal)
{
    if(_binary == nullptr || _binary->empty())
    {
        throw hipdnn_plugin_sdk::HipdnnPluginException(HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
                                                       "no compiled code object to load for "
                                                           + _programName);
    }

    // Bound before the load, not after: the device current at hipModuleLoadData is the
    // one the module belongs to for the rest of its life. A refused bind fails the load,
    // because a module cached under one ordinal and resident on another is a wrong answer
    // every later dispatch reuses.
    const device::ScopedDevice binding(_deviceOrdinal);
    if(!binding.bound())
    {
        throw hipdnn_plugin_sdk::HipdnnPluginException(HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
                                                       "cannot make device "
                                                           + std::to_string(_deviceOrdinal)
                                                           + " current to load " + _programName);
    }

    const hipError_t status = hipModuleLoadData(&_module, _binary->data());
    if(status != hipSuccess)
    {
        // A device of the compiled architecture can still refuse the object when its
        // feature settings (xnack, sramecc) differ from the device it was compiled for.
        throw hipdnn_plugin_sdk::HipdnnPluginException(
            HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
            "hipModuleLoadData rejected " + _programName + " on device "
                + std::to_string(_deviceOrdinal) + ": " + hipGetErrorString(status));
    }
}

Program::Binary Program::compileBinary(const std::string& kernelFileName,
                                       const std::vector<std::string>& options)
{
    const auto started = std::chrono::steady_clock::now();

    // Load source/includes
    const auto kernelSrc = hip_plugin::getKernelSrc(kernelFileName.c_str());
    std::vector<std::string_view> includeTexts;
    std::vector<const char*> includeNames;
    hip_plugin::getKernelIncList(includeTexts, includeNames);

    // A failure injected for tests skips the cache, so a cached object cannot hide it, and
    // compiles a source HIPRTC rejects, so it fails the way a real compile error does.
    const bool failureInjected = compileFailureInjected(kernelFileName);
    const std::string injectedSource
        = std::string("#error \"compile failure injected by ") + TEST_FAIL_COMPILE_ENV + "\"\n";

    // A code object compiled earlier, by this process or another, from exactly these inputs.
    // Its key covers the compiler, the source, every include and every option, the target
    // architecture among them, so a valid entry is the object a compile here would produce.
    const auto cachePath = hiprtc_cache::codeObjectPath(
        cacheKey(kernelFileName, kernelSrc, includeTexts, includeNames, options));
    if(!cachePath.empty() && !failureInjected)
    {
        auto cached = hiprtc_cache::readCodeObject(cachePath);
        if(cached.outcome == hiprtc_cache::ReadOutcome::VALID)
        {
            ProgramFetchRecording::record(
                {kernelFileName, CodeSource::DISK_CACHE, millisecondsSince(started)});
            return std::make_shared<const std::vector<char>>(std::move(cached.codeObject));
        }
        // Absent or damaged: compile and replace it below.
        if(cached.outcome == hiprtc_cache::ReadOutcome::CORRUPT)
        {
            countCorruptEntry();
            HIPDNN_PLUGIN_LOG_WARN("hipRTC cache: " << cachePath.string() << " " << cached.problem
                                                    << "; recompiling " << kernelFileName
                                                    << " and replacing it");
        }
    }

    // Past here the program needs a compile.
    if(hiprtcDisabled())
    {
        throw hipdnn_plugin_sdk::HipdnnPluginException(
            HIPDNN_PLUGIN_STATUS_NOT_APPLICABLE,
            "HIPRTC compilation is disabled (" + std::string(DISABLE_HIPRTC_ENV) + ") and "
                + kernelFileName + " has no disk-cache entry for these options");
    }

    // Convert includes
    std::vector<const char*> headersData;
    headersData.reserve(includeTexts.size());
    for(const auto& h : includeTexts)
    {
        headersData.emplace_back(h.data());
    }

    // Create program
    hiprtcProgram prog;
    // Kernel sources are generated from R-string literals (null-terminated) — see
    // kernels/templates/kernel_sources.cpp.in.
    // NOLINTNEXTLINE(bugprone-suspicious-stringview-data-usage)
    HIPRTC_CHECK(hiprtcCreateProgram(&prog,
                                     failureInjected ? injectedSource.c_str() : kernelSrc.data(),
                                     kernelFileName.c_str(),
                                     static_cast<int>(headersData.size()),
                                     headersData.data(),
                                     includeNames.data()));

    // Compile
    std::vector<const char*> optPtrs;
    optPtrs.reserve(options.size());
    for(const auto& opt : options)
    {
        optPtrs.push_back(opt.c_str());
    }

    const auto result
        = hiprtcCompileProgram(prog, static_cast<int>(optPtrs.size()), optPtrs.data());
    if(result != HIPRTC_SUCCESS)
    {
        // Get compilation log (check return values gracefully — we are already
        // on the error path, so avoid throwing from log retrieval itself).
        std::string log;
        size_t logSize = 0;
        if(hiprtcGetProgramLogSize(prog, &logSize) == HIPRTC_SUCCESS && logSize > 1)
        {
            log.resize(logSize);
            if(hiprtcGetProgramLog(prog, log.data()) != HIPRTC_SUCCESS)
            {
                log = "(failed to retrieve compilation log)";
            }
        }
        hiprtcDestroyProgram(&prog);
        countCompileFailure();
        throw hipdnn_plugin_sdk::HipdnnPluginException(
            HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
            "hiprtcCompileProgram failed for " + kernelFileName + ": "
                + hiprtcGetErrorString(result) + "\nCompilation log:\n" + log);
    }

    // Extract binary
    size_t codeSize;
    HIPRTC_CHECK(hiprtcGetCodeSize(prog, &codeSize));
    auto binary = std::make_shared<std::vector<char>>(codeSize);
    HIPRTC_CHECK(hiprtcGetCode(prog, binary->data()));

    // Cleanup rtc program (no longer needed)
    hiprtcDestroyProgram(&prog);

    if(!cachePath.empty())
    {
        hiprtc_cache::writeCodeObject(cachePath, *binary);
    }
    ProgramFetchRecording::record(
        {kernelFileName, CodeSource::COMPILED, millisecondsSince(started)});
    return binary;
}

hipFunction_t Program::getKernel(const std::string& kernelName) const
{
    // Resolved on the module's own device, the one its launches will run on.
    const device::ScopedDevice binding(_deviceOrdinal);
    if(!binding.bound())
    {
        throw hipdnn_plugin_sdk::HipdnnPluginException(
            HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
            "cannot make device " + std::to_string(_deviceOrdinal) + " current to resolve '"
                + kernelName + "' from " + _programName);
    }

    hipFunction_t kernel = nullptr;
    HIP_CHECK(hipModuleGetFunction(&kernel, _module, kernelName.c_str()));
    return kernel;
}

Program::~Program()
{
    if(_module != nullptr)
    {
        // HIP binds the unload to the device current at the call, as it does the load.
        // ScopedDevice reports nothing when the bind is refused (it logs only a failed
        // restore). The unload is still attempted, on the current device, and a failed
        // unload is logged below: a destructor has nowhere to report a refusal.
        const device::ScopedDevice binding(_deviceOrdinal);
        const auto result = hipModuleUnload(_module);
        if(result != hipSuccess)
        {
            // Log the error for debugging purposes
            HIPDNN_PLUGIN_LOG_WARN("hipModuleUnload failed: " << hipGetErrorString(result));
        }
    }
}

} // namespace hip_kernel_provider::compilation
