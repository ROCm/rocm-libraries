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

// What the KE device code takes from outside: the HIP device API and the fixed-width integer types,
// which hipRTC provides itself (it pre-includes its runtime header, and the HIP headers would clash
// with it) and the AOT build takes from the HIP headers; and the few type utilities the kernels
// use, defined here because hipRTC has no C++ standard library.

#ifndef HIPTENSOR_BACKENDS_KE_DEVICE_KE_RTC_HPP
#define HIPTENSOR_BACKENDS_KE_DEVICE_KE_RTC_HPP

#if defined(__HIPCC_RTC__)
// hipRTC declares the fixed-width integer types in its own namespace
using __hip_internal::int16_t;
using __hip_internal::int32_t;
using __hip_internal::int64_t;
using __hip_internal::int8_t;
using __hip_internal::uint16_t;
using __hip_internal::uint32_t;
using __hip_internal::uint64_t;
using __hip_internal::uint8_t;
#else
#include <cstdint>

#include <hip/hip_runtime.h>
#endif

namespace hiptensor
{
    namespace ke
    {
        template <bool B, typename T, typename F>
        struct Conditional
        {
            using type = T;
        };

        template <typename T, typename F>
        struct Conditional<false, T, F>
        {
            using type = F;
        };

        template <bool B, typename T, typename F>
        using conditional_t = typename Conditional<B, T, F>::type;
    } // namespace ke
} // namespace hiptensor

#endif // HIPTENSOR_BACKENDS_KE_DEVICE_KE_RTC_HPP
