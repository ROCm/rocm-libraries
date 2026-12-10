// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

// Owners for the HIP allocations a handle holds. Each one frees its memory on
// the device it was allocated on, and is empty after release() whether or not
// the free succeeded: a free HIP refuses, for example during a stream capture,
// leaks that allocation and logs it.

#include <hip/hip_runtime_api.h>

#include <cstddef>

namespace rocblaslt
{
    // Reports a failed free of `what`. Must not throw.
    using ReleaseLog = void (*)(const char* what, hipError_t err) noexcept;

    // Writes a failed free to the hipBLASLt error log.
    void logReleaseError(const char* what, hipError_t err) noexcept;

    // Makes `device` current until destroyed, then restores the device that was.
    // Best effort: a failed hipGetDevice or hipSetDevice is skipped and its
    // error cleared, so the free runs on whichever device is current.
    class DeviceGuard
    {
    public:
        explicit DeviceGuard(int device) noexcept
        {
            int prev = -1;
            if(hipGetDevice(&prev) != hipSuccess)
                static_cast<void>(hipGetLastError());
            else if(prev != device)
            {
                if(hipSetDevice(device) == hipSuccess)
                    m_restore = prev;
                else
                    static_cast<void>(hipGetLastError());
            }
        }

        ~DeviceGuard()
        {
            if(m_restore >= 0 && hipSetDevice(m_restore) != hipSuccess)
                static_cast<void>(hipGetLastError());
        }

        DeviceGuard(const DeviceGuard&)            = delete;
        DeviceGuard& operator=(const DeviceGuard&) = delete;

    private:
        int m_restore = -1;
    };

    // One allocation, freed with `Free`. Not copyable or movable: each lives in
    // the object that uses it.
    template <hipError_t (*Free)(void*)>
    class HipAllocation
    {
    public:
        explicit HipAllocation(const char* what, ReleaseLog log = logReleaseError) noexcept
            : m_what(what)
            , m_log(log)
        {
        }

        ~HipAllocation()
        {
            static_cast<void>(release());
        }

        HipAllocation(const HipAllocation&)            = delete;
        HipAllocation& operator=(const HipAllocation&) = delete;

        template <class T = void>
        T* get() const noexcept
        {
            return static_cast<T*>(m_ptr);
        }

        // Frees the allocation and leaves this owner empty. On failure, logs
        // it, clears HIP's last error and returns the error.
        [[nodiscard]] hipError_t release() noexcept
        {
            if(m_ptr == nullptr)
                return hipSuccess;
            hipError_t err;
            {
                DeviceGuard guard(m_device);
                err = Free(m_ptr);
            }
            m_ptr    = nullptr;
            m_mapped = nullptr;
            if(err != hipSuccess)
            {
                m_log(m_what, err);
                static_cast<void>(hipGetLastError());
            }
            return err;
        }

    protected:
        void*       m_ptr    = nullptr;
        void*       m_mapped = nullptr;
        int         m_device = -1;
        const char* m_what;
        ReleaseLog  m_log;
    };

    class DeviceBuffer : public HipAllocation<hipFree>
    {
    public:
        using HipAllocation::HipAllocation;

        // hipMalloc on the current device, `device`. The owner must be empty.
        [[nodiscard]] hipError_t allocate(size_t bytes, int device) noexcept
        {
            m_device             = device;
            const hipError_t err = hipMalloc(&m_ptr, bytes);
            if(err != hipSuccess)
                m_ptr = nullptr;
            return err;
        }
    };

    class PinnedHostBuffer : public HipAllocation<hipHostFree>
    {
    public:
        using HipAllocation::HipAllocation;

        // hipHostMalloc with `flags` while `device` is current. With
        // hipHostMallocMapped, also looks up the device address; if that
        // fails, the memory is freed again. The owner must be empty.
        [[nodiscard]] hipError_t allocate(size_t bytes, unsigned int flags, int device) noexcept
        {
            m_device       = device;
            hipError_t err = hipHostMalloc(&m_ptr, bytes, flags);
            if(err != hipSuccess)
                m_ptr = nullptr;
            else if(flags & hipHostMallocMapped)
            {
                err = hipHostGetDevicePointer(&m_mapped, m_ptr, 0);
                if(err != hipSuccess)
                    static_cast<void>(release());
            }
            return err;
        }

        // The device address of a mapped allocation, or null.
        template <class T = void>
        T* mapped() const noexcept
        {
            return static_cast<T*>(m_mapped);
        }
    };
} // namespace rocblaslt
