// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <hip/hip_runtime_api.h>
#include <type_traits>

#include <hipdnn-gpu-ref/detail/GpuRefHipError.hpp>
#include <hipdnn_data_sdk/utilities/Workspace.hpp>

namespace hipdnn_gpu_ref::detail
{

// Block size used by the reference kernels that do not expose their own.
inline constexpr int64_t DEFAULT_BLOCK_SIZE = 256;

// Narrows a 64-bit launch dimension to the unsigned int expected by the HIP driver API,
// throwing a descriptive error when the value is out of range.
unsigned int checkedNarrowToUInt(int64_t value, const char* what = "value");

// Launches a kernel compiled by GpuRefKernelCompiler with an explicit 3D geometry.
//
// The kernel arguments are passed through the HIP_LAUNCH_PARAM_* buffer protocol, the grid
// dimensions are validated against the device limits and the device is synchronized before returning.
void launchKernel(hipFunction_t function,
                  std::array<int64_t, 3> gridSize,
                  std::array<int64_t, 3> blockSize,
                  void* argsPtr,
                  size_t argsSize);

// Launches a kernel with a 1D geometry of gridSize blocks of blockSize threads.
void launchKernel1d(
    hipFunction_t function, int64_t gridSize, int64_t blockSize, void* argsPtr, size_t argsSize);

// Launches a kernel with a 1D geometry covering totalElements, one thread per element.
void launchKernelForElements(hipFunction_t function,
                             int64_t totalElements,
                             void* argsPtr,
                             size_t argsSize,
                             int64_t blockSize = DEFAULT_BLOCK_SIZE);

template <class Args, class Result>
Result launchKernelWithZeroedResult(hipFunction_t function,
                                    int64_t totalElements,
                                    Args& args,
                                    Result* Args::*result,
                                    Result* buffer,
                                    int64_t blockSize)
{
    static_assert(std::is_trivially_copyable_v<Result>);
    args.*result = buffer;
    throwOnHipError(hipMemsetAsync(buffer, 0, sizeof(Result), nullptr),
                    "Initializing GPU reference result failed");
    launchKernelForElements(function, totalElements, &args, sizeof(Args), blockSize);

    Result hostResult{};
    throwOnHipError(hipMemcpyDtoH(&hostResult, static_cast<hipDeviceptr_t>(buffer), sizeof(Result)),
                    "Reading GPU reference result failed");
    return hostResult;
}

template <class Args, class Result>
Result launchKernelWithZeroedResult(hipFunction_t function,
                                    int64_t totalElements,
                                    Args args,
                                    Result* Args::*result,
                                    int64_t blockSize)
{
    const hipdnn_data_sdk::utilities::Workspace<> buffer(sizeof(Result));
    return launchKernelWithZeroedResult(
        function, totalElements, args, result, static_cast<Result*>(buffer.get()), blockSize);
}

} // namespace hipdnn_gpu_ref::detail
