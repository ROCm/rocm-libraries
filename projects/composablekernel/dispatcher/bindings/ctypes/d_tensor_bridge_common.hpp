// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

// Device copies of the D tensors of a bridge launch that fuses D tensors in the epilogue,
// shared by multi_d_gemm_ctypes_lib.cpp and batched_gemm_ctypes_lib.cpp.
//
// D_i is an M x N operand (per batch) in the kernel's D layout with leading stride
// stride_Ds[i] and batch stride batch_stride_Ds[i]. A leading stride of 0 repeats one
// N-vector over the rows of a row-major D (a bias), and a batch stride of 0 shares D_i
// across the batch. The host buffer of D_i holds exactly the elements the kernel reads:
// (batch_count - 1) * batch_stride + (outer - 1) * stride + inner.

#include <hip/hip_runtime.h>
#include <array>
#include <cstddef>
#include <cstdint>

#include "ck_tile/core/numeric/integer.hpp"

template <typename DDataType, std::size_t NumD>
struct DeviceDTensors
{
    std::array<DDataType*, NumD> ptr{};
    // The kernel arguments: device pointers, leading and batch strides.
    std::array<const void*, NumD> ds_ptr{};
    std::array<ck_tile::index_t, NumD> stride_Ds{};
    std::array<ck_tile::index_t, NumD> batch_stride_Ds{};

    DeviceDTensors()                                 = default;
    DeviceDTensors(const DeviceDTensors&)            = delete;
    DeviceDTensors& operator=(const DeviceDTensors&) = delete;
    ~DeviceDTensors()
    {
        for(DDataType* p : ptr)
        {
            if(p)
            {
                (void)hipFree(p);
            }
        }
    }

    // Allocates every D_i and copies it from host[i]. Returns false on a missing buffer, a
    // leading stride that is neither 0 nor >= the contiguous extent, a negative batch
    // stride, a stride outside the 32-bit index range, or a HIP error.
    bool upload(const void* const* host,
                const std::int64_t* stride,
                const std::int64_t* batch_stride,
                std::int64_t M,
                std::int64_t N,
                std::int64_t batch_count,
                bool row_major)
    {
        const std::int64_t outer = row_major ? M : N;
        const std::int64_t inner = row_major ? N : M;
        for(std::size_t i = 0; i < NumD; ++i)
        {
            const std::int64_t s  = stride[i];
            const std::int64_t bs = batch_stride[i];
            if(!host[i] || (s != 0 && s < inner) || bs < 0 || s > INT32_MAX || bs > INT32_MAX)
            {
                return false;
            }
            std::int64_t elems = 0;
            std::size_t bytes  = 0;
            if(__builtin_mul_overflow(batch_count - 1, bs, &elems) ||
               __builtin_add_overflow(elems, (outer - 1) * s + inner, &elems) ||
               __builtin_mul_overflow(static_cast<std::size_t>(elems), sizeof(DDataType), &bytes) ||
               hipMalloc(&ptr[i], bytes) != hipSuccess ||
               hipMemcpy(ptr[i], host[i], bytes, hipMemcpyHostToDevice) != hipSuccess)
            {
                return false;
            }
            ds_ptr[i]          = ptr[i];
            stride_Ds[i]       = static_cast<ck_tile::index_t>(s);
            batch_stride_Ds[i] = static_cast<ck_tile::index_t>(bs);
        }
        return true;
    }
};
