/*******************************************************************************
 *
 * MIT License
 *
 * Copyright (C) 2023-2026 Advanced Micro Devices, Inc. All rights reserved.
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

#pragma once

#include <algorithm>
#include <cassert>
#include <new>
#include <numeric>
#include <vector>

#include "data_types.hpp"
#include "util.hpp"
#include <hiptensor/hiptensor.h>

namespace hiptensor
{
    /**
     * \brief Maps the linear index of an element to its offsets in two layouts of the same
     *        tensor: a source and a destination layout, given by their strides. The linear
     *        index enumerates the elements with the first of the map's modes fastest.
     *
     *        The complex contractions decompose each tensor into packed real and imaginary
     *        buffers: the map converts between the (possibly padded) user layout and the
     *        packed layout of those buffers. Modes of extent 1 move no element, so the map
     *        keeps only mRank modes, those of extent greater than 1, in increasing order of
     *        their destination strides: adjacent threads write adjacent destination elements.
     */
    template <int32_t Rank>
    struct StridedLayoutMap
    {
        int32_t mRank;
        int32_t mLengths[Rank];
        int64_t mSrcStrides[Rank];
        int64_t mDstStrides[Rank];

        // Both layouts are the same packed layout: the offsets equal the linear index.
        bool mIdentity;

        __device__ void offsets(int32_t idx, int64_t& srcOffset, int64_t& dstOffset) const
        {
            if(mIdentity)
            {
                srcOffset = dstOffset = idx;
                return;
            }

            srcOffset = dstOffset = 0;
            for(int32_t d = 0; d < mRank; d++)
            {
                auto i = idx % mLengths[d];
                idx /= mLengths[d];
                srcOffset += i * mSrcStrides[d];
                dstOffset += i * mDstStrides[d];
            }
        }
    };

    /**
     * \brief Returns true when the strides address every element of the tensor exactly once
     *        and nothing else, i.e. the tensor occupies [0, elements) in some mode order.
     */
    inline bool isPackedLayout(std::vector<int32_t> const& lengths,
                               std::vector<int32_t> const& strides)
    {
        // Unit-length modes never contribute to an offset, so their strides are free.
        std::vector<std::size_t> order;
        for(std::size_t d = 0; d < lengths.size(); d++)
        {
            if(lengths[d] != 1)
            {
                order.push_back(d);
            }
        }
        std::stable_sort(order.begin(), order.end(), [&strides](auto a, auto b) {
            return strides[a] < strides[b];
        });

        int64_t packedStride = 1;
        for(auto d : order)
        {
            if(strides[d] != packedStride)
            {
                return false;
            }
            packedStride *= lengths[d];
        }
        return true;
    }

    /**
     * \brief Returns packed strides for a tensor with the given lengths and strides. A packed
     *        layout is returned unchanged; otherwise the modes of extent greater than 1 are
     *        packed in increasing order of their strides, which keeps the fastest mode of the
     *        original layout.
     *
     *        A mode of extent 1 takes the packed stride of the mode before it, as the padding
     *        modes of the normalized tensors (see normalizeTensorModes) take the stride of the
     *        mode before them. The kernels find the contiguous mode of each mode group from the
     *        stride of its last mode, which may be such a padding mode, so the packed strides
     *        keep the vector access of the original strides.
     */
    inline std::vector<int32_t> packedStridesFor(std::vector<int32_t> const& lengths,
                                                 std::vector<int32_t> const& strides)
    {
        if(isPackedLayout(lengths, strides))
        {
            return strides;
        }

        std::vector<std::size_t> order;
        for(std::size_t d = 0; d < lengths.size(); d++)
        {
            if(lengths[d] != 1)
            {
                order.push_back(d);
            }
        }
        std::stable_sort(order.begin(), order.end(), [&strides](auto a, auto b) {
            return strides[a] < strides[b];
        });

        std::vector<int32_t> packed(lengths.size());
        int32_t              packedStride = 1;
        for(auto d : order)
        {
            packed[d] = packedStride;
            packedStride *= lengths[d];
        }
        for(std::size_t d = 0; d < lengths.size(); d++)
        {
            if(lengths[d] == 1)
            {
                packed[d] = d > 0 ? packed[d - 1] : 1;
            }
        }
        return packed;
    }

    template <int32_t Rank>
    StridedLayoutMap<Rank> makeStridedLayoutMap(std::vector<int32_t> const& lengths,
                                                std::vector<int32_t> const& srcStrides,
                                                std::vector<int32_t> const& dstStrides)
    {
        assert(lengths.size() == Rank && srcStrides.size() == Rank && dstStrides.size() == Rank);

        // The packed layout keeps the stride order of the user layout, so enumerating the modes
        // by destination stride also reads the source in its own order.
        std::vector<int32_t> order;
        for(int32_t d = 0; d < Rank; d++)
        {
            if(lengths[d] != 1)
            {
                order.push_back(d);
            }
        }
        std::stable_sort(order.begin(), order.end(), [&dstStrides](auto a, auto b) {
            return dstStrides[a] < dstStrides[b];
        });

        StridedLayoutMap<Rank> map{};
        for(auto d : order)
        {
            map.mLengths[map.mRank]    = lengths[d];
            map.mSrcStrides[map.mRank] = srcStrides[d];
            map.mDstStrides[map.mRank] = dstStrides[d];
            map.mRank++;
        }
        // One of the two layouts is always the packed layout of the decomposed buffers, so
        // equal strides mean both are that packed layout: the map is the identity.
        map.mIdentity = (srcStrides == dstStrides);
        return map;
    }

    /**
     * \brief This function performs multiply-accumulate of the form E = accum * alpha + D * beta.
     *        The accumulator and D are read at the source offsets of the map (the packed
     *        layout), and E is written at its destination offsets (the user layout).
     */
    template <typename DataType, int32_t Rank>
    __global__ void mfma(DataType*                     mE_real,
                         DataType*                     mE_imag,
                         DataType*                     mD_real,
                         DataType*                     mD_imag,
                         HIP_vector_type<DataType, 2>* mE_grid,
                         HIP_vector_type<double, 2>    alpha,
                         HIP_vector_type<double, 2>    beta,
                         StridedLayoutMap<Rank>        map,
                         int                           length)
    {
        int idx = threadIdx.x + blockIdx.x * blockDim.x;

        if(idx < length)
        {
            int64_t src, dst;
            map.offsets(idx, src, dst);

            if constexpr(std::is_same_v<DataType, float>)
            {
                mE_grid[dst] = hipCaddf(hipCmulf(make_hipFloatComplex(mE_real[src], mE_imag[src]),
                                                 hipComplexDoubleToFloat(alpha)),
                                        hipCmulf(make_hipFloatComplex(mD_real[src], mD_imag[src]),
                                                 hipComplexDoubleToFloat(beta)));
            }
            else if constexpr(std::is_same_v<DataType, double>)
            {
                mE_grid[dst]
                    = hipCadd(hipCmul(make_hipDoubleComplex(mE_real[src], mE_imag[src]), alpha),
                              hipCmul(make_hipDoubleComplex(mD_real[src], mD_imag[src]), beta));
            }
        }
    }

    /**
     * \brief This function performs multiply of the form C = accum * alpha.
     *        The accumulator is read at the source offsets of the map (the packed layout),
     *        and E is written at its destination offsets (the user layout).
     */
    template <typename DataType, int32_t Rank>
    __global__ void multiply(DataType*                     mE_real,
                             DataType*                     mE_imag,
                             HIP_vector_type<DataType, 2>* mE_grid,
                             HIP_vector_type<double, 2>    alpha,
                             StridedLayoutMap<Rank>        map,
                             int                           length)
    {
        int idx = threadIdx.x + blockIdx.x * blockDim.x;

        if(idx < length)
        {
            int64_t src, dst;
            map.offsets(idx, src, dst);

            if constexpr(std::is_same_v<DataType, float>)
            {
                mE_grid[dst] = hipCmulf(make_hipFloatComplex(mE_real[src], mE_imag[src]),
                                        hipComplexDoubleToFloat(alpha));
            }
            else if constexpr(std::is_same_v<DataType, double>)
            {
                mE_grid[dst] = hipCmul(make_hipDoubleComplex(mE_real[src], mE_imag[src]), alpha);
            }
        }
    }

    /**
     * \brief This function unpacks structured data (hipFloatComplex / hipDoubleComplex)
     *        into non-structured data (float / double). The input is read at the source
     *        offsets of the map (the user layout), and the outputs are written at its
     *        destination offsets (the packed layout).
     */
    template <typename InputType, typename OutputType, int32_t Rank>
    __global__ void unpack(const InputType*       in,
                           OutputType*            out_real,
                           OutputType*            out_img,
                           StridedLayoutMap<Rank> map,
                           int                    length)
    {
        int idx = threadIdx.x + blockIdx.x * blockDim.x;

        if(idx < length)
        {
            int64_t src, dst;
            map.offsets(idx, src, dst);

            if constexpr(std::is_same_v<InputType, hipFloatComplex>)
            {
                out_real[dst] = hipCrealf(in[src]);
                out_img[dst]  = hipCimagf(in[src]);
            }
            else if constexpr(std::is_same_v<InputType, hipDoubleComplex>)
            {
                out_real[dst] = hipCreal(in[src]);
                out_img[dst]  = hipCimag(in[src]);
            }
        }
    }

    struct DeviceDeleter
    {
        void operator()(void* ptr)
        {
            // A deleter cannot report errors; a failed free must not terminate the process.
            if(hipFree(ptr) != hipSuccess)
            {
                clearHipError();
            }
        }
    };

    // Throws std::bad_alloc if the allocation fails; ContractionSolution reports it as
    // HIPTENSOR_STATUS_ALLOC_FAILED.
    template <typename T>
    auto allocDevice(int64_t numElements)
    {
        T* data = nullptr;
        if(hipMalloc(&data, numElements * sizeof(T)) != hipSuccess)
        {
            clearHipError();
            throw std::bad_alloc();
        }
        return std::unique_ptr<T, DeviceDeleter>(data, DeviceDeleter());
    }

    /**
     * \brief Splits a complex tensor (array of structures) into real and imaginary buffers
     *        (structure of arrays) of `elementCount` elements: allocates them and launches the
     *        unpack kernel, which reads the tensor at the source strides of `map` and writes the
     *        buffers at its destination strides. Leaves the buffers empty when there is no
     *        tensor or no element.
     */
    template <typename ComplexT, typename RealT, int32_t Rank>
    void splitComplex(std::unique_ptr<RealT, DeviceDeleter>& real,
                      std::unique_ptr<RealT, DeviceDeleter>& imag,
                      ComplexT const*                        in,
                      uint32_t                               elementCount,
                      StridedLayoutMap<Rank> const&          map)
    {
        if(in == nullptr || elementCount == 0)
        {
            return;
        }

        real = allocDevice<RealT>(elementCount);
        imag = allocDevice<RealT>(elementCount);

        auto blockDim = dim3(1024);
        auto gridDim  = dim3(ceilDiv(elementCount, blockDim.x));
        unpack<<<gridDim, blockDim, 0>>>(in, real.get(), imag.get(), map, elementCount);
    }

} // namespace hiptensor
