// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include "rocblaslt_refused_frees.hpp"

#include <hip/hip_runtime_api.h>

#include <utility>

// Move-only owners for the HIP resources a hipBLASLt handle holds: device
// buffers, pinned host buffers, events and modules. The handle doesn't use them
// yet (ROCM-35937).
//
// release() frees the resource and returns HIP's result:
// - hipSuccess: the owner is empty.
// - hipErrorStreamCaptureUnsupported: HIP refused the call because a stream
//   capture is in progress. The owner still holds the resource, so the caller can
//   keep it and call release() again after the capture ends.
// - Any other error: the owner is empty and the resource is treated as leaked.
//   With KeepOn::AnyFailure the owner keeps it instead. hipblasLtDestroy needs
//   that: a handle kept after a refusal still owns every buffer it couldn't free.
// On an empty owner, release() returns hipSuccess without calling HIP.
//
// The destructor calls release(). With nobody left to report a failure to, it
// gives a refused buffer to the library's retry table (hipblaslt_keep_refused_free)
// and logs every failure, best-effort. It never throws, even when the log does.
// Move assignment does the same with the resource it replaces. The retry table
// holds buffers only, and HIP refuses hipModuleUnload during a capture too, so a
// module refused there leaks, logged.
namespace rocblaslt::hip
{
    enum class KeepOn
    {
        Refusal, // keep the resource only when HIP refused the call for a capture
        AnyFailure, // keep it after any failure
    };

    // How the retry table frees a resource whose release HIP refused in a destructor.
    enum class Retry
    {
        None, // the table holds buffers only, so the resource leaks
        Device, // hipFree
        Host, // hipHostFree
    };

    // Where a destructor reports a failed release.
    struct LibrarySinks
    {
        // Takes over `buffer` for a later retry. False when every slot is in use.
        static bool keep(void* buffer, bool host) noexcept
        {
            return hipblaslt_keep_refused_free(buffer, host);
        }

        // Can throw: the log stream throws when HIPBLASLT_LOG_FILE can't be written.
        static void log(const char* call, hipError_t error, bool kept);
    };

    template <typename Traits, typename Sinks = LibrarySinks>
    class Owner
    {
    public:
        using pointer = typename Traits::pointer;

        Owner() noexcept = default;
        explicit Owner(pointer p) noexcept
            : m_p(p)
        {
        }
        Owner(Owner&& other) noexcept
            : m_p(std::exchange(other.m_p, nullptr))
        {
        }
        Owner& operator=(Owner&& other) noexcept
        {
            if(this != &other)
            {
                discard();
                m_p = std::exchange(other.m_p, nullptr);
            }
            return *this;
        }
        Owner(const Owner&)            = delete;
        Owner& operator=(const Owner&) = delete;

        ~Owner()
        {
            discard();
        }

        [[nodiscard]] hipError_t release(KeepOn keep = KeepOn::Refusal) noexcept
        {
            if(m_p == nullptr)
                return hipSuccess;
            const hipError_t e = Traits::free(m_p);
            if(e == hipSuccess
               || (e != hipErrorStreamCaptureUnsupported && keep == KeepOn::Refusal))
                m_p = nullptr;
            return e;
        }

        // Gives up the resource without freeing it, and returns it.
        [[nodiscard]] pointer abandon() noexcept
        {
            return std::exchange(m_p, nullptr);
        }

        pointer get() const noexcept
        {
            return m_p;
        }

        explicit operator bool() const noexcept
        {
            return m_p != nullptr;
        }

    private:
        // Releases the resource for a caller that can't take the result, and
        // always leaves the owner empty.
        void discard() noexcept
        {
            const hipError_t e = release();
            if(e == hipSuccess)
                return;
            bool kept = false;
            if(m_p != nullptr)
                kept = keepForRetry(std::exchange(m_p, nullptr));
            try
            {
                Sinks::log(Traits::call, e, kept);
            }
            catch(...)
            {
            }
        }

        static bool keepForRetry(pointer p) noexcept
        {
            if constexpr(Traits::retry == Retry::None)
                return false;
            else
                return Sinks::keep(p, Traits::retry == Retry::Host);
        }

        pointer m_p = nullptr;
    };

    struct DeviceFree
    {
        using pointer                      = void*;
        static constexpr const char* call  = "hipFree";
        static constexpr Retry       retry = Retry::Device;
        static hipError_t            free(pointer p) noexcept
        {
            return hipFree(p);
        }
    };

    struct PinnedHostFree
    {
        using pointer                      = void*;
        static constexpr const char* call  = "hipHostFree";
        static constexpr Retry       retry = Retry::Host;
        static hipError_t            free(pointer p) noexcept
        {
            return hipHostFree(p);
        }
    };

    struct EventDestroy
    {
        using pointer                      = hipEvent_t;
        static constexpr const char* call  = "hipEventDestroy";
        static constexpr Retry       retry = Retry::None;
        static hipError_t            free(pointer p) noexcept
        {
            return hipEventDestroy(p);
        }
    };

    struct ModuleUnload
    {
        using pointer                      = hipModule_t;
        static constexpr const char* call  = "hipModuleUnload";
        static constexpr Retry       retry = Retry::None;
        static hipError_t            free(pointer p) noexcept
        {
            return hipModuleUnload(p);
        }
    };

    // A pinned host buffer and, once map() succeeds, the device address it is
    // mapped at. The device address goes when the buffer does.
    template <typename Sinks = LibrarySinks>
    class BasicPinnedHostBuffer
    {
    public:
        BasicPinnedHostBuffer() noexcept = default;
        explicit BasicPinnedHostBuffer(void* host) noexcept
            : m_host(host)
        {
        }
        BasicPinnedHostBuffer(BasicPinnedHostBuffer&& other) noexcept
            : m_host(std::move(other.m_host))
            , m_device(std::exchange(other.m_device, nullptr))
        {
        }
        BasicPinnedHostBuffer& operator=(BasicPinnedHostBuffer&& other) noexcept
        {
            if(this != &other)
            {
                m_host   = std::move(other.m_host);
                m_device = std::exchange(other.m_device, nullptr);
            }
            return *this;
        }
        BasicPinnedHostBuffer(const BasicPinnedHostBuffer&)            = delete;
        BasicPinnedHostBuffer& operator=(const BasicPinnedHostBuffer&) = delete;

        // Looks up the buffer's device address. On failure device() keeps its
        // old value (null until a map succeeds), and the buffer is still owned.
        [[nodiscard]] hipError_t map() noexcept
        {
            if(!m_host)
                return hipErrorInvalidValue;
            void*            device = nullptr;
            const hipError_t e      = hipHostGetDevicePointer(&device, m_host.get(), 0);
            if(e == hipSuccess)
                m_device = device;
            return e;
        }

        [[nodiscard]] hipError_t release(KeepOn keep = KeepOn::Refusal) noexcept
        {
            const hipError_t e = m_host.release(keep);
            if(!m_host)
                m_device = nullptr;
            return e;
        }

        [[nodiscard]] void* abandon() noexcept
        {
            m_device = nullptr;
            return m_host.abandon();
        }

        void* get() const noexcept
        {
            return m_host.get();
        }

        void* device() const noexcept
        {
            return m_device;
        }

        explicit operator bool() const noexcept
        {
            return static_cast<bool>(m_host);
        }

    private:
        Owner<PinnedHostFree, Sinks> m_host;
        void*                        m_device = nullptr;
    };

    using DeviceBuffer     = Owner<DeviceFree>;
    using PinnedHostBuffer = BasicPinnedHostBuffer<>;
    using Event            = Owner<EventDestroy>;
    using ModuleHandle     = Owner<ModuleUnload>;
} // namespace rocblaslt::hip
