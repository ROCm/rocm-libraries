// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// The HIP runtime, loaded on first use (dlopen of libamdhip64 / LoadLibrary of amdhip64): libjitkc has no
// link-time dependency on any GPU runtime, so compiles, jitkc and CPU-only hosts never need HIP or a GPU. Only
// jitkc_artifact_prepare and jitkc_launch load it.
#pragma once

#include <string>

namespace jitkc::hip
{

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
inline void* const kParamBufferPointer = reinterpret_cast<void*>(0x01);
inline void* const kParamBufferSize = reinterpret_cast<void*>(0x02);
inline void* const kParamEnd = reinterpret_cast<void*>(0x03);

} // namespace jitkc::hip
