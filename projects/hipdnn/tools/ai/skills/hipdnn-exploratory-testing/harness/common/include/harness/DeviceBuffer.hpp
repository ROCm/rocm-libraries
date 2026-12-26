// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

// RAII device allocation plus host<->device copies. Throws std::runtime_error on any HIP failure
// so a failing allocation shows up as a test failure with the HIP error text, not a crash.

#include <hip/hip_runtime_api.h>

#include <cstddef>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace harness
{

inline void hipCheck(hipError_t err, const char* what)
{
    if(err != hipSuccess)
    {
        throw std::runtime_error(std::string(what) + ": " + hipGetErrorName(err) + " ("
                                 + hipGetErrorString(err) + ")");
    }
}

#define HARNESS_HIP_CHECK(expr) ::harness::hipCheck((expr), #expr)

class DeviceBuffer
{
public:
    DeviceBuffer() = default;

    explicit DeviceBuffer(size_t bytes)
        : _bytes(bytes)
    {
        if(bytes > 0)
        {
            HARNESS_HIP_CHECK(hipMalloc(&_ptr, bytes));
        }
    }

    template <class T>
    static DeviceBuffer fromHost(const std::vector<T>& host)
    {
        DeviceBuffer buf(host.size() * sizeof(T));
        buf.copyFromHost(host);
        return buf;
    }

    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    DeviceBuffer(DeviceBuffer&& other) noexcept
        : _ptr(std::exchange(other._ptr, nullptr))
        , _bytes(std::exchange(other._bytes, 0))
    {
    }

    DeviceBuffer& operator=(DeviceBuffer&& other) noexcept
    {
        if(this != &other)
        {
            release();
            _ptr = std::exchange(other._ptr, nullptr);
            _bytes = std::exchange(other._bytes, 0);
        }
        return *this;
    }

    ~DeviceBuffer()
    {
        release();
    }

    void* get() const
    {
        return _ptr;
    }
    size_t bytes() const
    {
        return _bytes;
    }

    template <class T>
    void copyFromHost(const std::vector<T>& host)
    {
        if(host.size() * sizeof(T) > _bytes)
        {
            throw std::runtime_error("DeviceBuffer::copyFromHost: source larger than buffer");
        }
        if(!host.empty())
        {
            HARNESS_HIP_CHECK(
                hipMemcpy(_ptr, host.data(), host.size() * sizeof(T), hipMemcpyHostToDevice));
        }
    }

    template <class T>
    std::vector<T> toHost() const
    {
        std::vector<T> host(_bytes / sizeof(T));
        if(!host.empty())
        {
            HARNESS_HIP_CHECK(
                hipMemcpy(host.data(), _ptr, host.size() * sizeof(T), hipMemcpyDeviceToHost));
        }
        return host;
    }

    void zero()
    {
        if(_bytes > 0)
        {
            HARNESS_HIP_CHECK(hipMemset(_ptr, 0, _bytes));
        }
    }

private:
    void release() noexcept
    {
        if(_ptr != nullptr)
        {
            (void)hipFree(_ptr);
            _ptr = nullptr;
        }
    }

    void* _ptr = nullptr;
    size_t _bytes = 0;
};

} // namespace harness
