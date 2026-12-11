/*******************************************************************************
 *
 * MIT License
 *
 * Copyright (C) 2022-2025 Advanced Micro Devices, Inc.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 *
 *******************************************************************************/

#pragma once

#include "d_vector.hpp"
#include "datatype_interface.hpp"
#include "hip_placement.hpp"
#include "hipblaslt_ostream.hpp"
#include <algorithm>
#include <complex>
#include <initializer_list>
#include <memory>
#include <roc/hostnumerics/tensor.hpp>
#include <span>
#include <sstream>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

class HipDeviceBuffer : public d_vector_type
{
public:
    HipDeviceBuffer(hipDataType dtype, std::size_t numElements, bool HMM = false)
        : d_vector_type(dtype, numElements, HMM)
        , numBytes(realDataTypeSize(dtype) * numElements)
        , buffer(this->device_vector_setup())
    {
    }

    // Places the buffer across a 4 GiB virtual-address boundary, offset_below bytes after its
    // start, with poison memory mapped 4 GiB below and above it (see hip_placement.hpp). buf()
    // is null when placement fails; *why and *unsupported then say why.
    HipDeviceBuffer(hipDataType  dtype,
                    std::size_t  numElements,
                    std::size_t  offset_below,
                    std::string* why,
                    bool*        unsupported)
        : d_vector_type(dtype, numElements, false)
        , numBytes(realDataTypeSize(dtype) * numElements)
        , placed(PlacedRegion::create(numBytes, offset_below, dtype, why, unsupported))
        , buffer(placed ? placed->ptr() : nullptr)
    {
    }

    ~HipDeviceBuffer()
    {
        // A placed buffer has no guard pads, and its memory belongs to `placed`.
        this->device_vector_teardown(placed ? nullptr : static_cast<char*>(buffer));
        buffer = nullptr;
    }

    HipDeviceBuffer(const HipDeviceBuffer&) = delete;
    HipDeviceBuffer& operator=(const HipDeviceBuffer&) = delete;

    // The moved-from buffer must forget its pointer, or its destructor would check guard pads
    // in memory it no longer owns, which for a placed buffer is not mapped.
    HipDeviceBuffer(HipDeviceBuffer&& other) noexcept
        : d_vector_type(std::move(other))
        , numBytes(std::exchange(other.numBytes, 0))
        , placed(std::move(other.placed))
        , buffer(std::exchange(other.buffer, nullptr))
    {
        other.reset_after_move();
    }

    HipDeviceBuffer& operator=(HipDeviceBuffer&& other) noexcept
    {
        if(this != &other)
        {
            this->device_vector_teardown(placed ? nullptr : static_cast<char*>(buffer));
            buffer = nullptr;

            d_vector_type::operator=(std::move(other));
            numBytes               = std::exchange(other.numBytes, 0);
            placed                 = std::move(other.placed);
            buffer                 = std::exchange(other.buffer, nullptr);
            other.reset_after_move();
        }
        return *this;
    }

    // The placement of this buffer, or null when it was allocated normally.
    const PlacedRegion* placement() const
    {
        return placed.get();
    }

    void* buf()
    {
        return buffer;
    }

    const void* buf() const
    {
        return buffer;
    }

    std::size_t getNumBytes() const
    {
        return numBytes;
    }

    template <typename T>
    T* as()
    {
        return reinterpret_cast<T*>(buf());
    }

    template <typename T>
    const T* as() const
    {
        return reinterpret_cast<const T*>(buf());
    }

    hipError_t memcheck() const
    {
        return !this->nmemb() || buf() ? hipSuccess : hipErrorOutOfMemory;
    }

private:
    std::size_t                   numBytes;
    std::unique_ptr<PlacedRegion> placed;
    void*                         buffer;
};

class HipHostBuffer
{
    struct PooledHostMemory
    {
        explicit PooledHostMemory(h_memory memory_)
            : memory(std::move(memory_))
        {
        }

        ~PooledHostMemory()
        {
            memory_pool<h_memory>::Restore(memory);
        }

        h_memory memory;
    };

public:
    HipHostBuffer(hipDataType dtype, std::size_t numElements)
        : requested(realDataTypeSize(dtype) * numElements ? realDataTypeSize(dtype) * numElements
                                                          : realDataTypeSize(dtype))
        , buffer(std::make_shared<PooledHostMemory>(memory_pool<h_memory>::Get(requested)))
        , failed(!buf())
    {
    }

    ~HipHostBuffer() = default;

    // Drops this buffer's reference to its memory, which returns to the pool once no tensor from
    // tensor() shares it. Afterwards buf() is null, so a stray read crashes instead of reading
    // stale data, and memcheck() reports a failure.
    void release()
    {
        buffer.reset();
    }

    HipHostBuffer(const HipHostBuffer&) = delete;
    HipHostBuffer(HipHostBuffer&&)      = default;
    HipHostBuffer& operator=(const HipHostBuffer&) = delete;
    HipHostBuffer& operator=(HipHostBuffer&&) = default;

    void* end()
    {
        return (void*)((char*)buf() + getNumBytes());
    }

    const void* end() const
    {
        return (void*)((const char*)buf() + getNumBytes());
    }

    void* buf()
    {
        return buffer ? buffer->memory.get() : nullptr;
    }

    const void* buf() const
    {
        return buffer ? buffer->memory.get() : nullptr;
    }

    std::size_t getNumBytes() const
    {
        return buffer ? buffer->memory.bytes() : 0;
    }

    template <typename T>
    T* as()
    {
        return reinterpret_cast<T*>(buf());
    }

    template <typename T>
    const T* as() const
    {
        return reinterpret_cast<const T*>(buf());
    }

    roc::hostnumerics::Tensor tensor(roc::hostnumerics::ScalarType type,
                                     roc::hostnumerics::Layout     layout) const
    {
        return roc::hostnumerics::Tensor::shareExternalMutableBackingStorage(
            type,
            std::move(layout),
            buffer,
            std::span<std::byte>(reinterpret_cast<std::byte*>(buffer->memory.get()),
                                 getNumBytes()));
    }

    // A failed pinned allocation leaves a null buffer rather than an error. So does a move out of
    // the buffer, which is not a failure; see allocation_failed().
    hipError_t memcheck() const
    {
        return buf() ? hipSuccess : hipErrorOutOfMemory;
    }

    // True when the pinned allocation failed. A buffer emptied after a successful allocation did
    // not fail.
    bool allocation_failed() const
    {
        return failed;
    }

    std::size_t getRequestedBytes() const
    {
        return requested;
    }

private:
    std::size_t                       requested;
    std::shared_ptr<PooledHostMemory> buffer;
    bool                              failed;
};

// Describes the failed allocation of `b`, or returns an empty string when it succeeded.
inline std::string host_allocation_failure(const HipHostBuffer& b)
{
    if(!b.allocation_failed())
        return {};
    std::ostringstream s;
    s.precision(3);
    s << "could not allocate " << double(b.getRequestedBytes()) / double(1 << 30)
      << " GiB of pinned host memory";
    return s.str();
}

// Describes the first host buffer in `groups` whose allocation failed, or returns an empty
// string when every allocation succeeded.
inline std::string
    host_allocation_failure(std::initializer_list<const std::vector<HipHostBuffer>*> groups)
{
    for(const auto* group : groups)
        for(const auto& b : *group)
            if(std::string why = host_allocation_failure(b); !why.empty())
                return why;
    return {};
}

inline hipError_t synchronize(HipDeviceBuffer&     dBuf,
                              const HipHostBuffer& hBuf,
                              std::size_t          block_count = 1,
                              hipStream_t          stream      = nullptr)
{
    if(block_count == 0)
        return hipErrorInvalidValue;

    const size_t blockBytes = dBuf.getNumBytes() / block_count;
    auto*        firstBlock = dBuf.as<char>();
    hipError_t   hip_err    = hipMemcpyAsync(firstBlock,
                                        hBuf.as<char>(),
                                        blockBytes,
                                        dBuf.use_HMM ? hipMemcpyHostToHost : hipMemcpyHostToDevice,
                                        stream);
    if(hip_err != hipSuccess)
        return hip_err;

    // Identical rotating blocks share one host upload. The stream orders device copies after it.
    for(size_t i_block = 1; i_block < block_count; i_block++)
    {
        hip_err = hipMemcpyAsync(firstBlock + i_block * dBuf.getNumBytes() / block_count,
                                 firstBlock,
                                 blockBytes,
                                 dBuf.use_HMM ? hipMemcpyHostToHost : hipMemcpyDeviceToDevice,
                                 stream);

        if(hip_err != hipSuccess)
        {
            return hip_err;
        }
    }

    return hipStreamSynchronize(stream);
}

inline hipError_t broadcast(HipDeviceBuffer& dBuf, std::size_t repeats)
{
    if(repeats == 0)
        return hipErrorInvalidValue;

    hipError_t hip_err = hipSuccess;
    for(size_t i = 1; i < repeats; ++i)
    {
        hip_err = hipMemcpy(dBuf.as<char>() + i * dBuf.getNumBytes() / repeats,
                            dBuf.as<char>(),
                            dBuf.getNumBytes() / repeats,
                            dBuf.use_HMM ? hipMemcpyHostToHost : hipMemcpyDeviceToDevice);

        if(hip_err != hipSuccess)
        {
            return hip_err;
        }
    }
    return hip_err;
}

inline hipError_t synchronize(HipHostBuffer&         hBuf,
                              const HipDeviceBuffer& dBuf,
                              size_t                 batch       = 0,
                              size_t                 row         = 0,
                              size_t                 col         = 0,
                              size_t                 lda         = 0,
                              size_t                 elementSize = 1,
                              bool                   needSwizzle = false,
                              hipStream_t            stream      = nullptr)
{
    // lda is only used by the swizzled row-by-row copy below; the plain copy path
    // ignores it, so only the swizzle path can have an out-of-range leading dimension.
    if(needSwizzle && row > lda)
        return hipErrorInvalidValue;
    hipError_t hip_err;

    // Synchronize to ensure prior work is complete
    hip_err = hipStreamSynchronize(stream);
    if(hip_err != hipSuccess)
        return hip_err;

    if(!needSwizzle)
    {
        hip_err = hipMemcpyAsync(
            hBuf.as<char>(), dBuf.as<char>(), hBuf.getNumBytes(), hipMemcpyDeviceToHost, stream);
        if(hip_err != hipSuccess)
            return hip_err;
        return hipStreamSynchronize(stream);
    }

    for(size_t j = 0; j < batch * col; j++)
    {
        hip_err = hipMemcpyAsync(hBuf.as<char>() + (j * lda * elementSize),
                                 dBuf.as<char>() + (j * row * elementSize),
                                 row * elementSize,
                                 hipMemcpyDeviceToHost,
                                 stream);

        if(hip_err != hipSuccess)
            return hip_err;
    }

    return hipStreamSynchronize(stream);
}
