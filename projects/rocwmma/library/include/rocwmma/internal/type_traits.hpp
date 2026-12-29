/*******************************************************************************
 *
 * MIT License
 *
 * Copyright (C) 2021-2025 Advanced Micro Devices, Inc. All rights reserved.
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

#ifndef ROCWMMA_TYPE_TRAITS_HPP
#define ROCWMMA_TYPE_TRAITS_HPP

#if !defined(__HIPCC_RTC__)

#include <cfloat>

#else

#define FLT_EPSILON __FLT_EPSILON__
#define FLT_MAX __FLT_MAX__
#define FLT_MIN __FLT_MIN__
#define HUGE_VALF (__builtin_huge_valf())

#endif // !defined(__HIPCC_RTC__)

#include "types.hpp"

namespace rocwmma
{
    namespace detail
    {
        struct Fp16Bits
        {
            union
            {
                uint16_t  i16;
                float16_t f16;
#if !ROCWMMA_NO_HALF
                hfloat16_t h16;
#endif // !ROCWMMA_NO_HALF
                bfloat16_t b16;
            };
            constexpr Fp16Bits(uint16_t initVal)
                : i16(initVal)
            {
            }
            constexpr Fp16Bits(float16_t initVal)
                : f16(initVal)
            {
            }
#if !ROCWMMA_NO_HALF
            constexpr Fp16Bits(hfloat16_t initVal)
                : h16(initVal)
            {
            }
#endif
            constexpr Fp16Bits(bfloat16_t initVal)
                : b16(initVal)
            {
            }
        };

        struct Fp32Bits
        {
            union
            {
                uint32_t   i32;
                float32_t  f32;
                xfloat32_t xf32;
            };
            constexpr Fp32Bits(uint32_t initVal)
                : i32(initVal)
            {
            }
            constexpr Fp32Bits(float32_t initVal)
                : f32(initVal)
            {
            }
            constexpr Fp32Bits(xfloat32_t initVal)
                : xf32(initVal)
            {
            }
        };

    } // namespace detail
} // namespace rocwmma

#include "utility/numeric_limits.hpp"

#if defined(__HIPCC_RTC__)
#define NUMERIC_LIMITS_NAMESPACE rocwmma::detail
#else
#define NUMERIC_LIMITS_NAMESPACE std
#endif

namespace NUMERIC_LIMITS_NAMESPACE
{
#if defined(__HIPCC_RTC__)
    using uint16_t = rocwmma::uint16_t;
#endif

    ///////////////////////////////////////////////////////////
    ///////////  std::numeric_limits<float16_t>  //////////////
    ///////////////////////////////////////////////////////////

    // IEEE binary16
    template <>
    class numeric_limits<rocwmma::float16_t>
    {
    public:
        static constexpr bool is_specialized    = true;
        static constexpr bool is_signed         = true;
        static constexpr bool is_integer        = false;
        static constexpr bool is_exact          = false;
        static constexpr bool has_infinity      = true;
        static constexpr bool has_quiet_NaN     = true;
        static constexpr bool has_signaling_NaN = true;
        static constexpr bool has_denorm_loss   = false;
        static constexpr bool is_iec559         = true;
        static constexpr bool is_bounded        = true;
        static constexpr bool is_modulo         = false;
        static constexpr int  digits            = 11;
        static constexpr int  digits10          = 3;
        static constexpr int  max_digits10      = 5;
        static constexpr int  radix             = 2;
        static constexpr int  min_exponent      = -13;
        static constexpr int  min_exponent10    = -4;
        static constexpr int  max_exponent      = 16;
        static constexpr int  max_exponent10    = 4;
        static constexpr bool traps             = false;
        static constexpr bool tinyness_before   = false;
        ROCWMMA_DENORM_STYLE_PUSH
        static constexpr float_round_style  round_style = round_to_nearest;
        static constexpr float_denorm_style has_denorm  = denorm_present;
        ROCWMMA_DENORM_STYLE_POP

        ROCWMMA_HOST_DEVICE static constexpr rocwmma::float16_t min() noexcept
        {
            return rocwmma::detail::Fp16Bits(static_cast<uint16_t>(0x0400)).f16;
        }
        ROCWMMA_HOST_DEVICE static constexpr rocwmma::float16_t lowest() noexcept
        {
            return rocwmma::detail::Fp16Bits(static_cast<uint16_t>(0xFBFF)).f16;
        }
        ROCWMMA_HOST_DEVICE static constexpr rocwmma::float16_t max() noexcept
        {
            return rocwmma::detail::Fp16Bits(static_cast<uint16_t>(0x7BFF)).f16;
        }
        ROCWMMA_HOST_DEVICE static constexpr rocwmma::float16_t epsilon() noexcept
        {
            return rocwmma::detail::Fp16Bits(static_cast<uint16_t>(0x1400)).f16;
        }
        ROCWMMA_HOST_DEVICE static constexpr rocwmma::float16_t round_error() noexcept
        {
            return rocwmma::detail::Fp16Bits(static_cast<uint16_t>(0x3800)).f16;
        }
        ROCWMMA_HOST_DEVICE static constexpr rocwmma::float16_t infinity() noexcept
        {
            return rocwmma::detail::Fp16Bits(static_cast<uint16_t>(0x7C00)).f16;
        }
        ROCWMMA_HOST_DEVICE static constexpr rocwmma::float16_t quiet_NaN() noexcept
        {
            return rocwmma::detail::Fp16Bits(static_cast<uint16_t>(0x7FFF)).f16;
        }
        ROCWMMA_HOST_DEVICE static constexpr rocwmma::float16_t signaling_NaN() noexcept
        {
            return rocwmma::detail::Fp16Bits(static_cast<uint16_t>(0x7DFF)).f16;
        }
        ROCWMMA_HOST_DEVICE static constexpr rocwmma::float16_t denorm_min() noexcept
        {
            return rocwmma::detail::Fp16Bits(static_cast<uint16_t>(0x0001)).f16;
        }
    };

    ///////////////////////////////////////////////////////////
    ///////////  numeric_limits<hfloat16_t>  /////////////
    ///////////////////////////////////////////////////////////
#if !ROCWMMA_NO_HALF

    // IEEE binary16
    template <>
    class numeric_limits<rocwmma::hfloat16_t>
    {
    public:
        static constexpr bool is_specialized    = true;
        static constexpr bool is_signed         = true;
        static constexpr bool is_integer        = false;
        static constexpr bool is_exact          = false;
        static constexpr bool has_infinity      = true;
        static constexpr bool has_quiet_NaN     = true;
        static constexpr bool has_signaling_NaN = true;
        static constexpr bool has_denorm_loss   = false;
        static constexpr bool is_iec559         = true;
        static constexpr bool is_bounded        = true;
        static constexpr bool is_modulo         = false;
        static constexpr int  digits            = 11;
        static constexpr int  digits10          = 3;
        static constexpr int  max_digits10      = 5;
        static constexpr int  radix             = 2;
        static constexpr int  min_exponent      = -13;
        static constexpr int  min_exponent10    = -4;
        static constexpr int  max_exponent      = 16;
        static constexpr int  max_exponent10    = 4;
        static constexpr bool traps             = false;
        static constexpr bool tinyness_before   = false;
        ROCWMMA_DENORM_STYLE_PUSH
        static constexpr float_round_style  round_style = round_to_nearest;
        static constexpr float_denorm_style has_denorm  = denorm_present;
        ROCWMMA_DENORM_STYLE_POP

        ROCWMMA_HOST_DEVICE static constexpr rocwmma::hfloat16_t min() noexcept
        {
            return rocwmma::detail::Fp16Bits(static_cast<uint16_t>(0x0400)).h16;
        }
        ROCWMMA_HOST_DEVICE static constexpr rocwmma::hfloat16_t lowest() noexcept
        {
            return rocwmma::detail::Fp16Bits(static_cast<uint16_t>(0xFBFF)).h16;
        }
        ROCWMMA_HOST_DEVICE static constexpr rocwmma::hfloat16_t max() noexcept
        {
            return rocwmma::detail::Fp16Bits(static_cast<uint16_t>(0x7BFF)).h16;
        }
        ROCWMMA_HOST_DEVICE static constexpr rocwmma::hfloat16_t epsilon() noexcept
        {
            return rocwmma::detail::Fp16Bits(static_cast<uint16_t>(0x1400)).h16;
        }
        ROCWMMA_HOST_DEVICE static constexpr rocwmma::hfloat16_t round_error() noexcept
        {
            return rocwmma::detail::Fp16Bits(static_cast<uint16_t>(0x3800)).h16;
        }
        ROCWMMA_HOST_DEVICE static constexpr rocwmma::hfloat16_t infinity() noexcept
        {
            return rocwmma::detail::Fp16Bits(static_cast<uint16_t>(0x7C00)).h16;
        }
        ROCWMMA_HOST_DEVICE static constexpr rocwmma::hfloat16_t quiet_NaN() noexcept
        {
            return rocwmma::detail::Fp16Bits(static_cast<uint16_t>(0x7FFF)).h16;
        }
        ROCWMMA_HOST_DEVICE static constexpr rocwmma::hfloat16_t signaling_NaN() noexcept
        {
            return rocwmma::detail::Fp16Bits(static_cast<uint16_t>(0x7DFF)).h16;
        }
        ROCWMMA_HOST_DEVICE static constexpr rocwmma::hfloat16_t denorm_min() noexcept
        {
            return rocwmma::detail::Fp16Bits(static_cast<uint16_t>(0x0001)).h16;
        }
    };

#endif // !ROCWMMA_NO_HALF

    ///////////////////////////////////////////////////////////
    ///////////  numeric_limits<bfloat16_t>  /////////////
    ///////////////////////////////////////////////////////////

    // 8-bit exponent, 7-bit mantissa. Conversion from float rounds to nearest even.
    template <>
    class numeric_limits<rocwmma::bfloat16_t>
    {
    public:
        static constexpr bool is_specialized    = true;
        static constexpr bool is_signed         = true;
        static constexpr bool is_integer        = false;
        static constexpr bool is_exact          = false;
        static constexpr bool has_infinity      = true;
        static constexpr bool has_quiet_NaN     = true;
        static constexpr bool has_signaling_NaN = true;
        static constexpr bool has_denorm_loss   = false;
        static constexpr bool is_iec559         = false;
        static constexpr bool is_bounded        = true;
        static constexpr bool is_modulo         = false;
        static constexpr int  digits            = 8;
        static constexpr int  digits10          = 2;
        static constexpr int  max_digits10      = 4;
        static constexpr int  radix             = 2;
        static constexpr int  min_exponent      = -125;
        static constexpr int  min_exponent10    = -37;
        static constexpr int  max_exponent      = 128;
        static constexpr int  max_exponent10    = 38;
        static constexpr bool traps             = false;
        static constexpr bool tinyness_before   = false;
        ROCWMMA_DENORM_STYLE_PUSH
        static constexpr float_round_style  round_style = round_to_nearest;
        static constexpr float_denorm_style has_denorm  = denorm_present;
        ROCWMMA_DENORM_STYLE_POP

        ROCWMMA_HOST_DEVICE static constexpr rocwmma::bfloat16_t min() noexcept
        {
            return rocwmma::detail::Fp16Bits(static_cast<uint16_t>(0x0080)).b16;
        }
        ROCWMMA_HOST_DEVICE static constexpr rocwmma::bfloat16_t lowest() noexcept
        {
            return rocwmma::detail::Fp16Bits(static_cast<uint16_t>(0xFF7F)).b16;
        }
        ROCWMMA_HOST_DEVICE static constexpr rocwmma::bfloat16_t max() noexcept
        {
            return rocwmma::detail::Fp16Bits(static_cast<uint16_t>(0x7F7F)).b16;
        }
        ROCWMMA_HOST_DEVICE static constexpr rocwmma::bfloat16_t epsilon() noexcept
        {
            return rocwmma::detail::Fp16Bits(static_cast<uint16_t>(0x3C00)).b16;
        }
        ROCWMMA_HOST_DEVICE static constexpr rocwmma::bfloat16_t round_error() noexcept
        {
            return rocwmma::detail::Fp16Bits(static_cast<uint16_t>(0x3F00)).b16;
        }
        ROCWMMA_HOST_DEVICE static constexpr rocwmma::bfloat16_t infinity() noexcept
        {
            return rocwmma::detail::Fp16Bits(static_cast<uint16_t>(0x7F80)).b16;
        }
        ROCWMMA_HOST_DEVICE static constexpr rocwmma::bfloat16_t quiet_NaN() noexcept
        {
            return rocwmma::detail::Fp16Bits(static_cast<uint16_t>(0x7FC0)).b16;
        }
        ROCWMMA_HOST_DEVICE static constexpr rocwmma::bfloat16_t signaling_NaN() noexcept
        {
            return rocwmma::detail::Fp16Bits(static_cast<uint16_t>(0x7FA0)).b16;
        }
        ROCWMMA_HOST_DEVICE static constexpr rocwmma::bfloat16_t denorm_min() noexcept
        {
            return rocwmma::detail::Fp16Bits(static_cast<uint16_t>(0x0001)).b16;
        }
    };

} // namespace rocwmma

namespace rocwmma
{
#if !defined(__HIPCC_RTC__)
    template <typename T, enable_if_t<is_integral<T>::value, int> = 0>
    constexpr auto maxExactInteger() -> decltype(numeric_limits<T>::max())
    {
        return numeric_limits<T>::max();
    }

    // Floating point types, including the non-native ones, can represent every
    // integer up to 2^digits exactly.
    template <typename T,
              enable_if_t<numeric_limits<T>::is_specialized && !numeric_limits<T>::is_integer, int>
              = 0>
    constexpr auto maxExactInteger()
        -> conditional_t<is_same<T, float64_t>::value, int64_t, int32_t>
    {
        using RetT = conditional_t<is_same<T, float64_t>::value, int64_t, int32_t>;
        return ((RetT)1 << numeric_limits<T>::digits);
    }

#endif // !defined(__HIPCC_RTC__)

} // namespace rocwmma

#endif // ROCWMMA_TYPE_TRAITS_HPP
