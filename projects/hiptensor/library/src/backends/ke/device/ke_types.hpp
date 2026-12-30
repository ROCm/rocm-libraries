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

// Device data types of the KE kernels: loads that convert an element of any supported storage
// type to the compute type, and stores that round the compute type once, to nearest even, to the
// storage type. The storage type is a hiptensorDataType_t value, a run-time argument (uniform
// across the launch) or a compile-time constant of a specialized kernel.

#ifndef HIPTENSOR_BACKENDS_KE_DEVICE_KE_TYPES_HPP
#define HIPTENSOR_BACKENDS_KE_DEVICE_KE_TYPES_HPP

#include <hip/hip_runtime.h>

#include <hiptensor/hiptensor_types.h>

namespace hiptensor
{
    namespace ke
    {
        __device__ __forceinline__ float bf16BitsToFloat(uint16_t bits)
        {
            return __uint_as_float(static_cast<uint32_t>(bits) << 16);
        }

        // f32 to bf16, to nearest even; NaN stays NaN (quiet).
        __device__ __forceinline__ uint16_t floatToBf16Bits(float x)
        {
            uint32_t u = __float_as_uint(x);
            if((u & 0x7fffffffu) > 0x7f800000u)
            {
                return static_cast<uint16_t>((u >> 16) | 0x0040u);
            }
            u += 0x7fffu + ((u >> 16) & 1u);
            return static_cast<uint16_t>(u >> 16);
        }

        // f64 to bf16, rounded once: the f32 value nearest x with its last bit set when the
        // conversion to f32 was inexact (round to odd) rounds to the bf16 value nearest x.
        __device__ __forceinline__ uint16_t doubleToBf16Bits(double x)
        {
            float t = static_cast<float>(x);
            if(static_cast<double>(t) != x && x == x)
            {
                uint32_t u = __float_as_uint(t);
                if(fabs(static_cast<double>(t)) > fabs(x))
                {
                    u -= 1u; // toward zero
                }
                t = __uint_as_float(u | 1u);
            }
            return floatToBf16Bits(t);
        }

        // The element at `p[offset]` of storage type `type`, in the compute type C.
        template <typename C, typename Offset>
        __device__ __forceinline__ C loadAs(void const* p, Offset offset, int32_t type)
        {
            switch(type)
            {
            case HIPTENSOR_R_16F:
                return static_cast<C>(static_cast<float>(static_cast<_Float16 const*>(p)[offset]));
            case HIPTENSOR_R_16BF:
                return static_cast<C>(bf16BitsToFloat(static_cast<uint16_t const*>(p)[offset]));
            case HIPTENSOR_R_32F:
                return static_cast<C>(static_cast<float const*>(p)[offset]);
            default: // HIPTENSOR_R_64F
                return static_cast<C>(static_cast<double const*>(p)[offset]);
            }
        }

        // Stores `v` at `p[offset]`, rounded once to storage type `type`.
        template <typename C, typename Offset>
        __device__ __forceinline__ void storeFrom(void* p, Offset offset, int32_t type, C v)
        {
            switch(type)
            {
            case HIPTENSOR_R_16F:
                static_cast<_Float16*>(p)[offset] = static_cast<_Float16>(v);
                break;
            case HIPTENSOR_R_16BF:
                if constexpr(sizeof(C) == 8)
                {
                    static_cast<uint16_t*>(p)[offset] = doubleToBf16Bits(v);
                }
                else
                {
                    static_cast<uint16_t*>(p)[offset] = floatToBf16Bits(v);
                }
                break;
            case HIPTENSOR_R_32F:
                static_cast<float*>(p)[offset] = static_cast<float>(v);
                break;
            default: // HIPTENSOR_R_64F
                static_cast<double*>(p)[offset] = static_cast<double>(v);
                break;
            }
        }
    } // namespace ke
} // namespace hiptensor

#endif // HIPTENSOR_BACKENDS_KE_DEVICE_KE_TYPES_HPP
