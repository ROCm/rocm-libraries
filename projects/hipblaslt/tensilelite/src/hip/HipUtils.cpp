// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <Tensile/hip/HipUtils.hpp>

#include <algorithm>
#include <cstring>
#include <limits>
#include <numeric>
#include <vector>

namespace TensileLite::hip::detail
{
    namespace
    {
        void copyHostBits(uint8_t* dst, uint8_t const* src, size_t first, size_t end)
        {
            auto copyBit = [&](size_t bit) {
                size_t const byte = bit / 8;
                auto const   mask = static_cast<uint8_t>(1u << (bit % 8));
                dst[byte]         = (dst[byte] & ~mask) | (src[byte] & mask);
            };
            while(first < end && first % 8 != 0)
                copyBit(first++);
            size_t const bytes = (end - first) / 8;
            if(bytes > 0)
            {
                std::memcpy(dst + first / 8, src + first / 8, bytes);
                first += bytes * 8;
            }
            while(first < end)
                copyBit(first++);
        }
    }

    void copyTensor(void*                   dst,
                    const void*             src,
                    TensorDescriptor const& desc,
                    size_t                  elementBits,
                    hipMemcpyKind           direction,
                    hipStream_t             stream)
    {
        if(desc.dimensions() == 0 || desc.totalLogicalElements() == 0)
            return;

        auto const& sizes       = desc.sizes();
        auto const& strides     = desc.strides();
        size_t      dim         = 0;
        size_t      runElements = 1;
        // Each successive slice overlaps or touches the span already covered.
        for(; dim < sizes.size(); ++dim)
        {
            if(sizes[dim] > 1 && strides[dim] > runElements)
                break;
            runElements += (sizes[dim] - 1) * strides[dim];
        }
        auto forEachRun = [&](auto copy) {
            std::vector<size_t> coord(sizes.size(), 0);
            size_t const        count = CoordCount(sizes.begin() + dim, sizes.end());
            for(size_t i = 0; i < count; ++i)
            {
                CoordNumbered(
                    i, coord.begin() + dim, coord.end(), sizes.begin() + dim, sizes.end());
                copy(desc.index(coord));
            }
        };

        auto*       out          = static_cast<uint8_t*>(dst);
        auto const* in           = static_cast<uint8_t const*>(src);
        auto const  divisor      = std::gcd(elementBits, size_t{8});
        auto const  alignment    = 8 / divisor;
        auto const  alignedBytes = elementBits / divisor;
        if(alignment == 1
           || (runElements % alignment == 0
               && std::all_of(strides.begin() + dim, strides.end(), [&](size_t stride) {
                      return stride % alignment == 0;
                  })))
        {
            size_t const bytes = runElements / alignment * alignedBytes;
            forEachRun([&](size_t start) {
                auto const offset = start / alignment * alignedBytes;
                HIP_CHECK_EXC(hipMemcpyAsync(out + offset, in + offset, bytes, direction, stream));
            });
            return;
        }

        // Packed rows can share a byte with a stride hole or another row. Merge those bits on
        // the host, staging each device buffer once so the number of transfers is independent of the number of rows.
        if(desc.totalAllocatedElements() > std::numeric_limits<size_t>::max() / elementBits)
            throw std::overflow_error("Packed tensor bit offset exceeds size_t");
        size_t const         totalBits = desc.totalAllocatedElements() * elementBits;
        size_t const         bytes     = totalBits / 8 + (totalBits % 8 != 0);
        std::vector<uint8_t> srcBuffer, dstBuffer;
        if(direction != hipMemcpyHostToHost && direction != hipMemcpyHostToDevice)
        {
            srcBuffer.resize(bytes);
            HIP_CHECK_EXC(
                hipMemcpyWithStream(srcBuffer.data(), src, bytes, hipMemcpyDefault, stream));
            in = srcBuffer.data();
        }
        if(direction != hipMemcpyHostToHost && direction != hipMemcpyDeviceToHost)
        {
            dstBuffer.resize(bytes);
            HIP_CHECK_EXC(
                hipMemcpyWithStream(dstBuffer.data(), dst, bytes, hipMemcpyDefault, stream));
            out = dstBuffer.data();
        }
        if(direction == hipMemcpyHostToHost)
            HIP_CHECK_EXC(hipStreamSynchronize(stream));
        forEachRun([&](size_t start) {
            copyHostBits(out, in, start * elementBits, (start + runElements) * elementBits);
        });
        if(!dstBuffer.empty())
            HIP_CHECK_EXC(hipMemcpyWithStream(dst, out, bytes, hipMemcpyDefault, stream));
    }
}
