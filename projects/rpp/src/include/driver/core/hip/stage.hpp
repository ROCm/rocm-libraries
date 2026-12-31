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
 * @file stage.hpp
 * @brief Parameter tensor staging for HIP executors.
 *
 * Identifies where parameters reside and uses the handle's scratch buffer and stream to make
 * host data available to device kernels.
 */

#ifndef RPP_DRIVER_CORE_HIP_STAGE_HPP
#define RPP_DRIVER_CORE_HIP_STAGE_HPP

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstddef>
#include <vector>

#include "handle.hpp"

namespace rpp {

// Where a pointer's memory lives, as far as a kernel is concerned.
enum class MemoryKind { Device, HostMapped, Pageable };

inline MemoryKind memory_kind(const void* p) {
    hipPointerAttribute_t a{};
    if (hipPointerGetAttributes(&a, p) != hipSuccess) {
        (void)hipGetLastError();  // older HIP reports pageable memory as an error
        return MemoryKind::Pageable;
    }
    if (a.type == hipMemoryTypeDevice) return MemoryKind::Device;
    return a.type == hipMemoryTypeUnregistered ? MemoryKind::Pageable : MemoryKind::HostMapped;
}

// Copies count elements of p, in any memory, into out on the host; waits for the handle's stream
// when p is device memory.
template <typename T>
RppStatus read_on_host(Handle& handle, const T* p, std::size_t count, std::vector<T>& out) {
    out.resize(count);
    if (memory_kind(p) != MemoryKind::Device) {
        std::copy(p, p + count, out.begin());
        return RPP_SUCCESS;
    }
    RPP_HIP_RETURN_IF_ERROR(hipMemcpyAsync(out.data(), p, count * sizeof(T), hipMemcpyDeviceToHost,
                                           handle.GetStream()));
    RPP_HIP_RETURN_IF_ERROR(hipStreamSynchronize(handle.GetStream()));
    return RPP_SUCCESS;
}

// Gives kernels device copies of small parameter tensors kept in host memory, so each read goes
// through the GPU caches rather than across the bus. Copies are queued on the handle's stream into
// its scratch buffer from offset 0, so a call that stages cannot also use the scratch buffer for
// anything else. Device memory is used where it is, and so is pinned memory that does not fit;
// pageable memory that does not fit is an error.
class ScratchStage {
   public:
    explicit ScratchStage(Handle& handle)
        : handle_(handle),
          base_(
              reinterpret_cast<char*>(handle.GetInitHandle()->mem.mgpu.scratchBufferHip.floatmem)) {
    }

    // count elements of p, readable by kernels on the stream.
    template <typename T>
    T* device(T* p, std::size_t count) {
        if (!p || status_ != RPP_SUCCESS) return p;
        const MemoryKind kind = memory_kind(p);
        if (kind == MemoryKind::Device) return p;
        const std::size_t bytes = count * sizeof(T), at = (used_ + 255) & ~std::size_t{255};
        if (at + bytes > kBytes) {
            if (kind == MemoryKind::Pageable) status_ = RPP_ERROR_NOT_ENOUGH_MEMORY;
            return p;
        }
        if (hipMemcpyAsync(base_ + at, p, bytes, hipMemcpyDefault, handle_.GetStream()) !=
            hipSuccess) {
            status_ = RPP_ERROR_HIP_RUNTIME;
            return p;
        }
        used_ = at + bytes;
        return reinterpret_cast<T*>(base_ + at);
    }

    // Scratch space for count elements after what is already staged; null when it does not fit.
    template <typename T>
    T* reserve(std::size_t count) {
        const std::size_t bytes = count * sizeof(T), at = (used_ + 255) & ~std::size_t{255};
        if (status_ != RPP_SUCCESS || at + bytes > kBytes) {
            if (status_ == RPP_SUCCESS) status_ = RPP_ERROR_NOT_ENOUGH_MEMORY;
            return nullptr;
        }
        used_ = at + bytes;
        return reinterpret_cast<T*>(base_ + at);
    }

    // RPP_SUCCESS, or the error of the first tensor that could not be made readable.
    RppStatus status() const {
        return status_;
    }

   private:
    static constexpr std::size_t kBytes = sizeof(Rpp32f) * RPP_HIP_SCRATCH_FLOATS;
    Handle& handle_;
    char* base_;
    std::size_t used_ = 0;
    RppStatus status_ = RPP_SUCCESS;
};

}  // namespace rpp

#endif  // RPP_DRIVER_CORE_HIP_STAGE_HPP
