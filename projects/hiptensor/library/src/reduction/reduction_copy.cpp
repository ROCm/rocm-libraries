/*******************************************************************************
 *
 * MIT License
 *
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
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
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
 * THE SOFTWARE.
 *
 *******************************************************************************/

#include <algorithm>
#include <cstdint>

#include <hip/hip_runtime.h>

#include "reduction_copy.hpp"
#include "util.hpp"

namespace hiptensor
{
    namespace
    {
        struct CopyLayout
        {
            int32_t rank;
            int64_t lengths[kCopyTensorMaxRank];
            int64_t strides[kCopyTensorMaxRank];
        };

        template <typename T>
        __global__ void copyStridedKernel(T* dst, T const* src, CopyLayout layout, int64_t count)
        {
            for(int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
                i += int64_t(gridDim.x) * blockDim.x)
            {
                // The first mode varies fastest.
                int64_t rest = i, offset = 0;
                for(int32_t d = 0; d < layout.rank; d++)
                {
                    offset += (rest % layout.lengths[d]) * layout.strides[d];
                    rest /= layout.lengths[d];
                }
                dst[offset] = src[offset];
            }
        }

        template <typename T>
        hipError_t launchCopyStrided(
            void* dst, void const* src, CopyLayout const& layout, int64_t count, hipStream_t stream)
        {
            constexpr int64_t blockSize = 256;
            constexpr int64_t maxBlocks = int64_t(1) << 16;
            auto const blocks = std::min<int64_t>((count + blockSize - 1) / blockSize, maxBlocks);

            // hipGetLastError() reports the last error of any earlier HIP call too: clear it, so
            // that the error read after the launch is the launch's.
            static_cast<void>(hipGetLastError());
            copyStridedKernel<T>
                <<<dim3(static_cast<uint32_t>(blocks)), dim3(blockSize), 0, stream>>>(
                    static_cast<T*>(dst), static_cast<T const*>(src), layout, count);
            return hipGetLastError();
        }
    } // namespace

    hipError_t copyTensor(void*                           dst,
                          void const*                     src,
                          std::vector<std::size_t> const& lengths,
                          std::vector<std::size_t> const& strides,
                          std::size_t                     elementSize,
                          hipStream_t                     stream)
    {
        auto const count = elementsFromLengths(lengths);
        if(count == 0)
        {
            return hipSuccess;
        }

        if(elementsAreContiguous(lengths, strides))
        {
            return hipMemcpyAsync(dst, src, count * elementSize, hipMemcpyDeviceToDevice, stream);
        }

        if(lengths.size() > kCopyTensorMaxRank || strides.size() != lengths.size())
        {
            return hipErrorNotSupported;
        }

        CopyLayout layout{};
        layout.rank = static_cast<int32_t>(lengths.size());
        for(std::size_t d = 0; d < lengths.size(); d++)
        {
            layout.lengths[d] = static_cast<int64_t>(lengths[d]);
            layout.strides[d] = static_cast<int64_t>(strides[d]);
        }

        switch(elementSize)
        {
        case 1:
            return launchCopyStrided<uint8_t>(dst, src, layout, count, stream);
        case 2:
            return launchCopyStrided<uint16_t>(dst, src, layout, count, stream);
        case 4:
            return launchCopyStrided<uint32_t>(dst, src, layout, count, stream);
        case 8:
            return launchCopyStrided<uint64_t>(dst, src, layout, count, stream);
        default:
            return hipErrorNotSupported;
        }
    }
} // namespace hiptensor
