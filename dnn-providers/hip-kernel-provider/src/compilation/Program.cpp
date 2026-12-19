// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include "Program.hpp"
#include "Utils.hpp"
#include "device/ScopedDevice.hpp"

#include "kernel_includes.hpp"
#include "kernel_sources.hpp"
#include <hip/hiprtc.h>
#include <hipdnn_plugin_sdk/PluginApiDataTypes.h>
#include <hipdnn_plugin_sdk/PluginException.hpp>
#include <hipdnn_plugin_sdk/PluginLogging.hpp>

#include <utility>

namespace hip_kernel_provider::compilation
{

ProgramSources loadProgramSources(const std::string& programName)
{
    ProgramSources sources;
    sources.source = hip_plugin::getKernelSrc(programName.c_str());

    std::vector<std::string_view> includeTexts;
    std::vector<const char*> includeNames;
    hip_plugin::getKernelIncList(includeTexts, includeNames);

    sources.headers.reserve(includeTexts.size());
    for(size_t i = 0; i < includeTexts.size(); ++i)
    {
        sources.headers.push_back({includeNames[i], includeTexts[i]});
    }
    return sources;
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

    // hipModuleLoadData takes no length, so reject sub-ELF-header buffers before touching HIP.
    constexpr size_t K_MIN_CODE_OBJECT_BYTES = 64U;
    if(_binary->size() < K_MIN_CODE_OBJECT_BYTES)
    {
        throw hipdnn_plugin_sdk::HipdnnPluginException(
            HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
            "Code object for " + _programName + " is too small (" + std::to_string(_binary->size())
                + " bytes)");
    }

    // Bound before the load, not after: the device current at hipModuleLoadData is the
    // one the module belongs to for the rest of its life. A refused bind fails the load,
    // because a module cached under one ordinal and resident on another is a wrong answer
    // every later dispatch reuses.
    const device::ScopedDevice binding(_deviceOrdinal);
    if(!binding.bound())
    {
        throw DeviceBindException(HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
                                  "cannot make device " + std::to_string(_deviceOrdinal)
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
    return std::make_shared<const std::vector<char>>(
        compile(kernelFileName, loadProgramSources(kernelFileName), options));
}

std::vector<char> Program::compile(const std::string& programName,
                                   const ProgramSources& sources,
                                   const std::vector<std::string>& options)
{
    std::vector<const char*> headersData;
    std::vector<const char*> headerNames;
    headersData.reserve(sources.headers.size());
    headerNames.reserve(sources.headers.size());
    for(const auto& header : sources.headers)
    {
        // Embedded headers are generated from R-string literals (null-terminated) — see
        // kernels/templates/kernel_includes.cpp.in.
        // NOLINTNEXTLINE(bugprone-suspicious-stringview-data-usage)
        headersData.push_back(header.text.data());
        headerNames.push_back(header.name);
    }

    // Create program
    hiprtcProgram prog = nullptr;
    // Kernel sources are generated from R-string literals (null-terminated) — see
    // kernels/templates/kernel_sources.cpp.in.
    // NOLINTNEXTLINE(bugprone-suspicious-stringview-data-usage)
    HIPRTC_CHECK(hiprtcCreateProgram(&prog,
                                     sources.source.data(),
                                     programName.c_str(),
                                     static_cast<int>(headersData.size()),
                                     headersData.data(),
                                     headerNames.data()));
    struct HiprtcProgramGuard
    {
        hiprtcProgram* handle = nullptr;
        ~HiprtcProgramGuard()
        {
            if(handle != nullptr && *handle != nullptr)
            {
                (void)hiprtcDestroyProgram(handle);
            }
        }
    } const progGuard{&prog};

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
        throw hipdnn_plugin_sdk::HipdnnPluginException(
            HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
            "hiprtcCompileProgram failed for " + programName + ": " + hiprtcGetErrorString(result)
                + "\nCompilation log:\n" + log);
    }

    // Extract binary
    size_t codeSize = 0;
    HIPRTC_CHECK(hiprtcGetCodeSize(prog, &codeSize));
    std::vector<char> binary(codeSize);
    HIPRTC_CHECK(hiprtcGetCode(prog, binary.data()));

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
