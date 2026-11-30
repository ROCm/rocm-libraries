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

#include <initializer_list>
#include <memory>
#include <sstream>
#include <string>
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

    // A view of numElements at ptr, in memory the caller owns and frees after this buffer.
    HipDeviceBuffer(hipDataType dtype, std::size_t numElements, void* ptr)
        : d_vector_type(dtype, numElements, false)
        , numBytes(realDataTypeSize(dtype) * numElements)
        , buffer(ptr)
        , external(true)
    {
    }

    ~HipDeviceBuffer()
    {
        // A placed or external buffer has no guard pads, and its memory is not ours.
        this->device_vector_teardown(owned() ? static_cast<char*>(buffer) : nullptr);
        buffer = nullptr;
    }

    HipDeviceBuffer(const HipDeviceBuffer&)            = delete;
    HipDeviceBuffer& operator=(const HipDeviceBuffer&) = delete;

    // The moved-from buffer must forget its pointer, or its destructor would check guard pads
    // in memory it no longer owns, which for a placed buffer is not mapped.
    HipDeviceBuffer(HipDeviceBuffer&& other) noexcept
        : d_vector_type(std::move(other))
        , numBytes(other.numBytes)
        , placed(std::move(other.placed))
        , buffer(std::exchange(other.buffer, nullptr))
        , external(other.external)
    {
    }

    HipDeviceBuffer& operator=(HipDeviceBuffer&& other) noexcept
    {
        if(this != &other)
        {
            this->device_vector_teardown(owned() ? static_cast<char*>(buffer) : nullptr);
            d_vector_type::operator=(std::move(other));
            numBytes = other.numBytes;
            placed   = std::move(other.placed);
            buffer   = std::exchange(other.buffer, nullptr);
            external = other.external;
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
    bool owned() const
    {
        return !placed && !external;
    }

    std::size_t                   numBytes;
    std::unique_ptr<PlacedRegion> placed;
    void*                         buffer;
    bool                          external = false;
};

class HipHostBuffer
{
public:
    HipHostBuffer(hipDataType dtype, std::size_t numElements)
        : requested(realDataTypeSize(dtype) * numElements ? realDataTypeSize(dtype) * numElements
                                                          : realDataTypeSize(dtype))
        , buffer(memory_pool<h_memory>::Get(requested))
        , failed(!buffer.get())
    {
    }

    ~HipHostBuffer()
    {
        memory_pool<h_memory>::Restore(buffer);
    }

    // Returns the memory to the pool early. Afterwards buf() is null, so a stray read crashes
    // instead of reading stale data, and memcheck() reports a failure.
    void release()
    {
        memory_pool<h_memory>::Restore(buffer);
    }

    HipHostBuffer(const HipHostBuffer&)            = delete;
    HipHostBuffer(HipHostBuffer&&)                 = default;
    HipHostBuffer& operator=(const HipHostBuffer&) = delete;
    HipHostBuffer& operator=(HipHostBuffer&&)      = default;

    void* end()
    {
        return (void*)((char*)buffer.get() + getNumBytes());
    }

    const void* end() const
    {
        return (void*)((const char*)buffer.get() + getNumBytes());
    }

    void* buf()
    {
        return buffer.get();
    }

    const void* buf() const
    {
        return buffer.get();
    }

    std::size_t getNumBytes() const
    {
        return buffer.bytes();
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

    // A failed pinned allocation leaves a null buffer rather than an error. So does a move out of
    // the buffer, which is not a failure; see allocation_failed().
    hipError_t memcheck() const
    {
        return buffer.get() ? hipSuccess : hipErrorOutOfMemory;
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
    std::size_t requested;
    h_memory    buffer;
    bool        failed;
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

inline hipError_t synchronize(HipDeviceBuffer&    dBuf,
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

template <typename T1>
inline void copy_buf(HipHostBuffer& src, HipHostBuffer& dst)
{
    std::copy(
        static_cast<T1*>(src.buf()), static_cast<T1*>(src.end()), static_cast<T1*>(dst.buf()));
}

inline void copy_buf(HipHostBuffer& src, HipHostBuffer& dst, hipDataType type)
{
    switch(type)
    {
    case HIP_R_32F:
        copy_buf<float>(src, dst);
        break;
    case HIP_R_64F:
        copy_buf<double>(src, dst);
        break;
    case HIP_C_32F:
        copy_buf<std::complex<float>>(src, dst);
        break;
    case HIP_C_64F:
        copy_buf<std::complex<double>>(src, dst);
        break;
    case HIP_R_16F:
        copy_buf<hipblasLtHalf>(src, dst);
        break;
    case HIP_R_16BF:
        copy_buf<hip_bfloat16>(src, dst);
        break;
    case HIP_R_8F_E4M3_FNUZ:
        copy_buf<hipblaslt_f8_fnuz>(src, dst);
        break;
    case HIP_R_8F_E5M2_FNUZ:
        copy_buf<hipblaslt_bf8_fnuz>(src, dst);
        break;
    case HIP_R_8F_E4M3:
        copy_buf<hipblaslt_f8>(src, dst);
        break;
    case HIP_R_8F_E5M2:
        copy_buf<hipblaslt_bf8>(src, dst);
        break;
    case HIP_R_32I:
        copy_buf<int32_t>(src, dst);
        break;
    case HIP_R_8I:
        copy_buf<hipblasLtInt8>(src, dst);
        break;
    default:
        hipblaslt_cerr << "Error type in copy_buf "<< std::endl;
        break;
    }
}

template <typename T1, typename Tc>
inline void transform_buf(HipHostBuffer& src, HipHostBuffer& dst)
{
    constexpr bool requires_real_extraction = !is_std_complex_v<Tc> && is_std_complex_v<T1>;
    if constexpr(std::is_same<Tc, float>::value
                 || !(std::is_same<T1, hipblaslt_bf8_fnuz>::value
                      || std::is_same<T1, hipblaslt_f8_fnuz>::value))
    {
        if constexpr(std::is_same<Tc, float>::value
                     || !(std::is_same<T1, hipblaslt_bf8>::value
                          || std::is_same<T1, hipblaslt_f8>::value))
        {
            std::transform(static_cast<T1*>(src.buf()),
                           static_cast<T1*>(src.end()),
                           static_cast<Tc*>(dst.buf()),

                           [](T1 c) -> Tc {
                               if constexpr(requires_real_extraction)
                               {
                                   // If T1 is complex and Tc is real, cast the real part
                                   return static_cast<Tc>(c.real()); 
                               }
                               else
                               {
                                   // Standard cast (complex->complex, real->real, or custom)
                                   return static_cast<Tc>(c);
                               }
                           });
        }
    }
}

template <typename T1>
inline void _transform_buf(HipHostBuffer& src, HipHostBuffer& dst, hipDataType typeTc)
{
    switch(typeTc)
    {
    case HIP_R_32F:
        transform_buf<T1, float>(src, dst);
        break;
    case HIP_R_64F:
        transform_buf<T1, double>(src, dst);
        break;
    case HIP_C_32F:
        transform_buf<T1, std::complex<float>>(src, dst);
        break;
    case HIP_C_64F:
        transform_buf<T1, std::complex<double>>(src, dst);
        break;
    case HIP_R_16F:
        transform_buf<T1, hipblasLtHalf>(src, dst);
        break;
    case HIP_R_32I:
        transform_buf<T1, int32_t>(src, dst);
        break;
    default:
        hipblaslt_cerr << "Error type in transform_buf" << std::endl;
        break;
    }
}

inline void
    transform_buf(HipHostBuffer& src, HipHostBuffer& dst, hipDataType type, hipDataType typeTc)
{
    switch(type)
    {
    case HIP_R_32F:
        _transform_buf<float>(src, dst, typeTc);
        break;
    case HIP_R_64F:
        _transform_buf<double>(src, dst, typeTc);
        break;
    case HIP_C_32F:
        _transform_buf<std::complex<float>>(src, dst, typeTc);
        break;
    case HIP_C_64F:
        _transform_buf<std::complex<double>>(src, dst, typeTc);
        break;
    case HIP_R_16F:
        _transform_buf<hipblasLtHalf>(src, dst, typeTc);
        break;
    case HIP_R_16BF:
        _transform_buf<hip_bfloat16>(src, dst, typeTc);
        break;
    case HIP_R_8F_E4M3_FNUZ:
        _transform_buf<hipblaslt_f8_fnuz>(src, dst, typeTc);
        break;
    case HIP_R_8F_E5M2_FNUZ:
        _transform_buf<hipblaslt_bf8_fnuz>(src, dst, typeTc);
        break;
    case HIP_R_8F_E4M3:
        _transform_buf<hipblaslt_f8>(src, dst, typeTc);
        break;
    case HIP_R_8F_E5M2:
        _transform_buf<hipblaslt_bf8>(src, dst, typeTc);
        break;
    case HIP_R_32I:
        _transform_buf<int32_t>(src, dst, typeTc);
        break;
    case HIP_R_8I:
        _transform_buf<hipblasLtInt8>(src, dst, typeTc);
        break;
    default:
        hipblaslt_cerr << "Error type in transform_buf" << std::endl;
        break;
    }
}
