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
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 *
 *******************************************************************************/

// Compile-time checks of the trait mode that applications get by default.
// This file is built without ROCWMMA_LEGACY_STD_TRAIT_SPECIALIZATIONS; CMake
// supplies the default expected from probing this toolchain's standard library.

#include <type_traits>

#include <rocwmma/rocwmma.hpp>

#ifndef ROCWMMA_EXPECTED_LEGACY_STD_TRAIT_SPECIALIZATIONS
#error "ROCWMMA_EXPECTED_LEGACY_STD_TRAIT_SPECIALIZATIONS must be supplied by CMake"
#endif

static_assert(ROCWMMA_LEGACY_STD_TRAIT_SPECIALIZATIONS
                  == ROCWMMA_EXPECTED_LEGACY_STD_TRAIT_SPECIALIZATIONS,
              "rocWMMA selected the wrong default for this standard library");

namespace
{
    template <typename T>
    constexpr bool checkTraits()
    {
        static_assert(rocwmma::is_arithmetic<T>::value && rocwmma::is_floating_point<T>::value
                          && rocwmma::is_signed<T>::value,
                      "rocWMMA class traits");
        static_assert(rocwmma::is_arithmetic_v<T> && rocwmma::is_floating_point_v<T>
                          && rocwmma::is_signed_v<T>,
                      "rocWMMA _v traits");

        constexpr bool legacy = ROCWMMA_LEGACY_STD_TRAIT_SPECIALIZATIONS;
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
        static_assert(std::is_arithmetic<T>::value == legacy
                          && std::is_floating_point<T>::value == legacy
                          && std::is_signed<T>::value == legacy,
                      "std class traits follow the selected mode");
#pragma clang diagnostic pop
        return true;
    }

    static_assert(checkTraits<rocwmma::float8_t>());
    static_assert(checkTraits<rocwmma::bfloat8_t>());
    static_assert(checkTraits<rocwmma::float8_fnuz_t>());
    static_assert(checkTraits<rocwmma::bfloat8_fnuz_t>());
    static_assert(checkTraits<rocwmma::xfloat32_t>());

} // namespace
