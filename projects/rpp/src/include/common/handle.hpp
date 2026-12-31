/*
MIT License

Copyright (c) 2019 - 2025 Advanced Micro Devices, Inc.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
*/

/**
 * @file handle.hpp
 * @brief Internal execution context for HOST and HIP operations.
 *
 * Exposes the backend, batch size and thread count. HIP builds also provide access to the
 * stream, device properties, allocator and scratch storage.
 */

#ifndef GUARD_RPP_CONTEXT_HPP_
#define GUARD_RPP_CONTEXT_HPP_

#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "allocator.hpp"
#include "common.hpp"
#include "object.hpp"
#include "rpp.h"
#include "rppdefs.h"

#if RPP_USE_ROCBLAS
#include <rocblas.h>

#include "manage_ptr.hpp"
#endif

// Per-sample capacity of the host scratch buffer: one 8K frame at three channels.
constexpr Rpp32u RPP_HOST_SCRATCH_ELEMENTS_PER_SAMPLE = 7680u * 4320u * 3u;

// Floats the HIP scratch buffer holds at least: one 3840 x 2160 plane.
constexpr size_t RPP_HIP_SCRATCH_FLOATS = 3840u * 2160u;

namespace rpp {

struct HandleImpl;
#if RPP_USE_RPPGEMM
struct GemmGeometry;
using GemmKey = std::pair<std::string, std::string>;
#endif

#if RPP_USE_ROCBLAS
using rocblas_handle_ptr = RPP_MANAGE_PTR(rocblas_handle, rocblas_destroy_handle);
#endif

#if !GPU_SUPPORT

struct Handle : rppHandle {
    Handle(size_t nBatchSize, Rpp32u numThreads = 0);
    ~Handle();

    InitHandle* GetInitHandle() const;
    size_t GetBatchSize() const;
    Rpp32u GetNumThreads() const;
    RppBackend GetBackend() const;
    void SetBatchSize(size_t bSize) const;
    void rpp_destroy_object_host();
    std::unique_ptr<HandleImpl> impl;
};

#else

// The handle's device, queried once when the handle is created. Kernels size launches from this
// instead of from fixed per-arch constants.
struct DeviceInfo {
    std::string arch;      // gcnArchName, e.g. "gfx942:sramecc+:xnack-"
    int warpSize = 0;      // 32 on RDNA, 64 on CDNA
    int computeUnits = 0;  // CUs (RDNA: twice the WGPs)
    int maxThreadsPerBlock = 0;
    size_t ldsPerBlock = 0;  // static plus dynamic LDS one block may use, in bytes
    size_t ldsPerCU = 0;
    size_t l2Bytes = 0;
};

struct Handle : rppHandle {
    // Host handle related
    Handle(size_t nBatchSize, Rpp32u numThreads = 0);
    ~Handle();
    InitHandle* GetInitHandle() const;
    size_t GetBatchSize() const;
    Rpp32u GetNumThreads() const;
    RppBackend GetBackend() const;
    void SetBatchSize(size_t bSize) const;
    void rpp_destroy_object_host();

    // Allocator related
    void SetAllocator(rppAllocatorFunction allocator, rppDeallocatorFunction deallocator,
                      void* allocatorContext) const;

    // Device handle related
    Handle(size_t nBatchSize, rppAcceleratorQueue_t stream);
    void rpp_destroy_object_gpu();
    rppAcceleratorQueue_t GetStream() const;
    void SetStream(rppAcceleratorQueue_t streamID) const;

    // Memory related
    std::size_t GetLocalMemorySize();
    std::size_t GetGlobalMemorySize();
    std::size_t GetMaxComputeUnits();
    std::size_t m_MaxMemoryAllocSizeCached = 0;
    std::size_t GetMaxMemoryAllocSize();
    RppStatus EnsureAudioScratchBuffer(size_t requiredFloats);
    // A device copy of a constant host table, uploaded on first use and kept until the handle is
    // destroyed; null if it cannot be made.
    const Rpp32f* DeviceConstant(const Rpp32f* host, size_t count);

    // Other
    std::string GetDeviceName();
    const DeviceInfo& GetDeviceInfo() const;
    std::unique_ptr<HandleImpl> impl;
};

#endif  // GPU_SUPPORT

}  // namespace rpp

RPP_DEFINE_OBJECT(rppHandle, rpp::Handle);

#endif  // GUARD_RPP_CONTEXT_HPP_
