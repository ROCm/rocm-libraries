/*******************************************************************************
 *
 * MIT License
 *
 * Copyright (C) 2021-2026 Advanced Micro Devices, Inc. All rights reserved.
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

#ifndef ROCWMMA_UTILITY_NUMERIC_LIMITS_IMPL_HPP
#define ROCWMMA_UTILITY_NUMERIC_LIMITS_IMPL_HPP

namespace rocwmma
{
    namespace detail
    {
        enum float_round_style
        {
            round_indeterminate       = -1,
            round_toward_zero         = 0,
            round_to_nearest          = 1,
            round_toward_infinity     = 2,
            round_toward_neg_infinity = 3
        };

        enum float_denorm_style
        {
            denorm_indeterminate = -1,
            denorm_absent        = 0,
            denorm_present       = 1
        };

        // Replacement for std::numeric_limits under hipRTC, which has no
        // <limits>. It is only specialized for the rocWMMA number types: the
        // f16, bf16, f8, bf8 and xf32 types, where they are defined. Built-in
        // types such as float, double and int are not specialized; use
        // std::numeric_limits for them where the hipRTC environment provides
        // <limits>. The functions of the primary template are deleted, so
        // using a type without a specialization is a compile error rather
        // than an undefined symbol at link time.
        template <typename T>
        class numeric_limits
        {
        public:
            static constexpr bool is_specialized    = false;
            static constexpr bool is_signed         = false;
            static constexpr bool is_integer        = false;
            static constexpr bool is_exact          = false;
            static constexpr bool has_infinity      = false;
            static constexpr bool has_quiet_NaN     = false;
            static constexpr bool has_signaling_NaN = false;
            static constexpr bool has_denorm_loss   = false;
            static constexpr bool is_iec559         = false;
            static constexpr bool is_bounded        = false;
            static constexpr bool is_modulo         = false;
            static constexpr int  digits            = 0;
            static constexpr int  digits10          = 0;
            static constexpr int  max_digits10      = 0;
            static constexpr int  radix             = 0;
            static constexpr int  min_exponent      = 0;
            static constexpr int  min_exponent10    = 0;
            static constexpr int  max_exponent      = 0;
            static constexpr int  max_exponent10    = 0;
            static constexpr bool traps             = false;
            static constexpr bool tinyness_before   = false;

            static constexpr float_round_style  round_style = round_toward_zero;
            static constexpr float_denorm_style has_denorm  = denorm_absent;

            ROCWMMA_HOST_DEVICE static constexpr T min() noexcept           = delete;
            ROCWMMA_HOST_DEVICE static constexpr T lowest() noexcept        = delete;
            ROCWMMA_HOST_DEVICE static constexpr T max() noexcept           = delete;
            ROCWMMA_HOST_DEVICE static constexpr T epsilon() noexcept       = delete;
            ROCWMMA_HOST_DEVICE static constexpr T round_error() noexcept   = delete;
            ROCWMMA_HOST_DEVICE static constexpr T infinity() noexcept      = delete;
            ROCWMMA_HOST_DEVICE static constexpr T quiet_NaN() noexcept     = delete;
            ROCWMMA_HOST_DEVICE static constexpr T signaling_NaN() noexcept = delete;
            ROCWMMA_HOST_DEVICE static constexpr T denorm_min() noexcept    = delete;
        };

    } // namespace detail

} // namespace rocwmma

#endif // ROCWMMA_UTILITY_NUMERIC_LIMITS_IMPL_HPP
