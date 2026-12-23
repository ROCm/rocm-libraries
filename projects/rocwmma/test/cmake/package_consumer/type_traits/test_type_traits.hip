// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT

// Check before the public header defines its automatic default. Global flags
// or exported target definitions must not turn this into an explicit-mode test.
#if defined(ROCWMMA_TEST_DEFAULT_MODE) && defined(ROCWMMA_LEGACY_STD_TRAIT_SPECIALIZATIONS)
#error "The default-mode consumer requires ROCWMMA_LEGACY_STD_TRAIT_SPECIALIZATIONS to be unset"
#endif

#include <rocwmma/rocwmma.hpp>

static_assert(ROCWMMA_LEGACY_STD_TRAIT_SPECIALIZATIONS == ROCWMMA_TEST_EXPECTED_LEGACY,
              "Unexpected legacy trait mode");

template <typename T>
constexpr bool checkFloatTraits()
{
    static_assert(rocwmma::is_arithmetic<T>::value, "rocWMMA arithmetic class trait");
    static_assert(rocwmma::is_floating_point<T>::value, "rocWMMA floating-point class trait");
    static_assert(rocwmma::is_signed<T>::value, "rocWMMA signed class trait");
    static_assert(rocwmma::is_arithmetic_v<T>, "rocWMMA arithmetic variable trait");
    static_assert(rocwmma::is_floating_point_v<T>, "rocWMMA floating-point variable trait");
    static_assert(rocwmma::is_signed_v<T>, "rocWMMA signed variable trait");

    // Standard-library variable templates may bypass class specializations.
    // Only the class traits are part of rocWMMA's legacy compatibility promise.
    static_assert(std::is_arithmetic<T>::value == ROCWMMA_TEST_EXPECTED_LEGACY,
                  "Legacy arithmetic class trait");
    static_assert(std::is_floating_point<T>::value == ROCWMMA_TEST_EXPECTED_LEGACY,
                  "Legacy floating-point class trait");
    static_assert(std::is_signed<T>::value == ROCWMMA_TEST_EXPECTED_LEGACY,
                  "Legacy signed class trait");
    return true;
}

static_assert(checkFloatTraits<rocwmma::float8_t>());
static_assert(checkFloatTraits<rocwmma::bfloat8_t>());
static_assert(checkFloatTraits<rocwmma::float8_fnuz_t>());
static_assert(checkFloatTraits<rocwmma::bfloat8_fnuz_t>());
static_assert(checkFloatTraits<rocwmma::xfloat32_t>());
