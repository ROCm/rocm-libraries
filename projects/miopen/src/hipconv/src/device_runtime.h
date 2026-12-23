#pragma once

// Device queries and per-device handles.
//
// No other library file may call the HIP device functions test/device_query_check.cmake lists.
// See docs/device-contract.md.

#include "expected.h"
#include "hip_util.h"

#include <hip/hip_runtime.h>

#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>

#ifdef HIPCONV_ENABLE_EXPLICIT_GEMM
#include <hipblaslt/hipblaslt.h>
#endif

namespace hipconv
{

// The device `stream` runs on; the null, legacy and per-thread streams run on the current device.
//
// hipStreamGetDevice faults on hipStreamLegacy (ROCm 10.3).
inline int stream_device(hipStream_t stream)
{
    hipDevice_t device = 0;
    bool special       = stream == nullptr || stream == hipStreamPerThread;
#ifdef hipStreamLegacy
    special = special || stream == hipStreamLegacy;
#endif
    if(special)
        HIP_CHECK(hipGetDevice(&device));
    else
        HIP_CHECK(hipStreamGetDevice(stream, &device));
    return static_cast<int>(device);
}

// Runs `query` with `device` current, then restores the calling thread's current device.
//
// Throws HipError if hipGetDevice or hipSetDevice fails, after clearing the HIP error so that
// ConvKernel::launch does not read it as a launch error.
template <class Query>
decltype(auto) on_device(int device, Query&& query)
{
    const auto fail = [](hipError_t err) {
        (void)hipGetLastError();
        hip_check(err, __FILE__, __LINE__);
    };
    int previous = 0;
    if(hipError_t err = hipGetDevice(&previous); err != hipSuccess)
        fail(err);
    if(previous == device)
        return std::forward<Query>(query)();
    if(hipError_t err = hipSetDevice(device); err != hipSuccess)
        fail(err);
    struct Restore
    {
        int device;
        ~Restore()
        {
            if(hipSetDevice(device) != hipSuccess)
                (void)hipGetLastError();
        }
    } restore{previous};
    return std::forward<Query>(query)();
}

// Whether the HIP runtime has a code object for kernel `func` on `device`, or the error of a HIP
// call that failed before the query ran.
//
// hipGetFuncBySymbol queries the current device, so `device` is made current for the query
// and the previous device restored. False for an index that names no device. Clears the HIP error
// a failed call raises: ConvKernel::launch reads the last error after its launch.
//
// Do not use hipFuncGetAttributes: in ROCm 10.3 it crashes if the library was loaded after HIP's
// initialization and has no code object for the device.
inline Expected<bool, hipError_t> kernel_loads_on(const void* func, int device)
{
    int count = 0;
    if(hipError_t err = hipGetDeviceCount(&count); err != hipSuccess)
    {
        (void)hipGetLastError();
        return err;
    }
    if(device < 0 || device >= count)
        return false;
    try
    {
        return on_device(device, [func] {
            hipFunction_t function = nullptr;
            bool loads             = hipGetFuncBySymbol(&function, func) == hipSuccess;
            if(!loads)
                (void)hipGetLastError();
            return Expected<bool, hipError_t>(std::move(loads));
        });
    }
    catch(const HipError& e)
    {
        hipError_t err = e.code;
        return err;
    }
}

#ifdef HIPCONV_ENABLE_EXPLICIT_GEMM

// The hipBLASLt handle for `device`, created on first use with `device` current.
//
// Never destroyed: destroying a handle during static destruction can outlive the HIP
// runtime, and the driver reclaims it at exit.
inline hipblasLtHandle_t hipblaslt_handle(int device)
{
    static std::mutex mutex;
    static auto* handles = new std::unordered_map<int, hipblasLtHandle_t>;

    const std::lock_guard<std::mutex> lock(mutex);
    if(const auto found = handles->find(device); found != handles->end())
        return found->second;

    hipblasLtHandle_t created{};
    const hipblasStatus_t status = on_device(device, [&] { return hipblasLtCreate(&created); });
    if(status == HIPBLAS_STATUS_SUCCESS)
        handles->emplace(device, created);
    if(status != HIPBLAS_STATUS_SUCCESS)
        throw HipError(hipErrorUnknown,
                       "hipblasLtCreate failed: " + std::to_string(static_cast<int>(status)));
    return created;
}

#endif

} // namespace hipconv
