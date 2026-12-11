// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include "datatype_interface.hpp"
#include <hipblaslt/hipblaslt.h>
#include <roc/hostnumerics/tensor.hpp>

#include <cstdint>

namespace w4a16
{
    inline void storeAs(void* base, size_t idx, float v, hipDataType t)
    {
        if(t == HIP_R_16F)
            static_cast<hipblasLtHalf*>(base)[idx] = static_cast<hipblasLtHalf>(v);
        else
            static_cast<hip_bfloat16*>(base)[idx] = static_cast<hip_bfloat16>(v);
    }

    inline float loadAs(const void* base, size_t idx, hipDataType t)
    {
        return t == HIP_R_16F ? static_cast<float>(static_cast<const hipblasLtHalf*>(base)[idx])
                              : static_cast<float>(static_cast<const hip_bfloat16*>(base)[idx]);
    }

    /// Must match c_blockScaleAZeroPointAlignment in tensile_host.cpp.
    constexpr size_t zeroPointAlignment = 256;

    /// Zero-points follow scales at the next alignment boundary.
    inline size_t zeroPointOffset(int64_t m, int64_t kGroups)
    {
        const size_t scaleBytes = static_cast<size_t>(m) * static_cast<size_t>(kGroups) * 2;
        return (scaleBytes + zeroPointAlignment - 1) / zeroPointAlignment * zeroPointAlignment;
    }

    inline size_t zeroPointBytes(size_t m, size_t kGroups)
    {
        return (m / 8 + (m % 8 != 0)) * kGroups * sizeof(uint32_t);
    }

    /// Total bytes of the scaleA allocation, scales plus any zero-point region.
    inline size_t scaleBytes(int64_t m, int64_t kGroups, bool zeroPoint)
    {
        if(!zeroPoint)
            return static_cast<size_t>(m) * static_cast<size_t>(kGroups) * 2;
        return zeroPointOffset(m, kGroups) + zeroPointBytes(m, kGroups);
    }

    roc::hostnumerics::ScalarType weightType(int32_t encoding);

    // Weights use (K, M) axes. Scales use (K-group, M) axes with contiguous groups
    // and include the optional packed zero-point words in their backing storage.
    roc::hostnumerics::Tensor dequantize(const roc::hostnumerics::Tensor& weights,
                                         const roc::hostnumerics::Tensor& scales,
                                         size_t                           groupSize,
                                         bool                             hasZeroPoints);
}

void generateW4A16Input(void*       packedA,
                        void*       scalesAndZeros,
                        hipDataType scaleType,
                        int64_t     m,
                        int64_t     k,
                        int64_t     lda,
                        int         groupSize,
                        bool        zeroPoint,
                        uint32_t    seed = 24681u);
