// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// The HIP runtime, loaded on first use (dlopen of libamdhip64 / LoadLibrary of amdhip64): libjitkc has no
// link-time dependency on any GPU runtime, so compiles, jitkc and CPU-only hosts never need HIP or a GPU. Only
// jitkcArtifactPrepare and jitkcLaunch load it.
#pragma once

#include <array>
#include <string>
#include <vector>

namespace jitkc::hip
{

// The HIP runtime majors jitkc knows, newest first: the one list every HIP library name comes from (the
// runtime loader here, the worker's probe for the host's loaded runtime in worker/process.cpp). A new HIP major
// is one entry here.
inline constexpr std::array<int, 3> RUNTIME_MAJORS = {8, 7, 6};

// The HIP runtime library's file names on this OS, newest major first, then the unversioned name:
// libamdhip64.so.<major> / libamdhip64.so, amdhip64_<major>.dll / amdhip64.dll.
inline std::vector<std::string> runtimeLibraryNames()
{
    std::vector<std::string> names;
    names.reserve(RUNTIME_MAJORS.size() + 1);
    for(const int major : RUNTIME_MAJORS)
    {
#if defined(_WIN32)
        names.push_back("amdhip64_" + std::to_string(major) + ".dll");
#else
        names.push_back("libamdhip64.so." + std::to_string(major));
#endif
    }
#if defined(_WIN32)
    names.emplace_back("amdhip64.dll");
#else
    names.emplace_back("libamdhip64.so");
#endif
    return names;
}

// The libraries the loader tries, in order: the one JITKC_HIP_RUNTIME names, outside secure execution only (the
// invoker's environment must not choose code to load into a set-user-ID process), else runtimeLibraryNames().
// `secure` is for tests; the loader passes isSecureExecution().
std::vector<std::string> runtimeLibraryCandidates(bool secure);

// The few HIP entry points the launch path calls, with their C ABI (hipError_t is an int enum, the handle
// types are pointers). Resolved once per process.
struct Api
{
    using GetDevice = int (*)(int*);
    using SetDevice = int (*)(int);
    using ModuleLoadData = int (*)(void** module, const void* image);
    using ModuleGetFunction = int (*)(void** function, void* module, const char* name);
    using ModuleLaunchKernel = int (*)(void* function,
                                       unsigned gx,
                                       unsigned gy,
                                       unsigned gz,
                                       unsigned bx,
                                       unsigned by,
                                       unsigned bz,
                                       unsigned sharedMemBytes,
                                       void* stream,
                                       void** kernelParams,
                                       void** extra);
    using GetErrorString = const char* (*)(int);
    using StreamIsCapturing = int (*)(void* stream, int* status); // optional

    GetDevice getDevice = nullptr;
    SetDevice setDevice = nullptr;
    ModuleLoadData moduleLoadData = nullptr;
    ModuleGetFunction moduleGetFunction = nullptr;
    ModuleLaunchKernel moduleLaunchKernel = nullptr;
    GetErrorString getErrorString = nullptr;
    StreamIsCapturing streamIsCapturing = nullptr;
    std::string library; // the file that was loaded (or found already loaded)
};

// The process's HIP runtime, loaded on the first call (thread-safe). nullptr when it cannot be loaded; err then
// says what was tried. JITKC_HIP_RUNTIME (a path or file name), when set, is the only library tried.
const Api* api(std::string& err);

// "hipErrorInvalidValue (1): ..." for a failed call.
std::string describe(const Api& a, int code);

// hipModuleLaunchKernel's `extra` markers (HIP_LAUNCH_PARAM_*).
inline void* const PARAM_BUFFER_POINTER = reinterpret_cast<void*>(0x01);
inline void* const PARAM_BUFFER_SIZE = reinterpret_cast<void*>(0x02);
inline void* const PARAM_END = reinterpret_cast<void*>(0x03);

} // namespace jitkc::hip
