// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <Tensile/DataTypes_BFloat16.hpp>
#include <Tensile/DataTypes_Half.hpp>

#include <complex>
#include <cstddef>
#include <ostream>
#include <type_traits>

namespace TensileLite
{
    // Internal interleaved tensor element: low halfword real, high halfword imaginary.
    template <typename Component>
    struct ComplexLowPrecision
    {
        using ComponentType = Component;

        Component real;
        Component imag;

        ComplexLowPrecision()
            : real(0)
            , imag(0)
        {
        }

        ComplexLowPrecision(float realValue, float imagValue)
            : real(realValue)
            , imag(imagValue)
        {
        }

        explicit ComplexLowPrecision(std::complex<float> value)
            : ComplexLowPrecision(value.real(), value.imag())
        {
        }

        ComplexLowPrecision& operator=(std::complex<float> value)
        {
            real = Component(value.real());
            imag = Component(value.imag());
            return *this;
        }

        explicit operator std::complex<float>() const
        {
            return {static_cast<float>(real), static_cast<float>(imag)};
        }
    };

    using ComplexHalf     = ComplexLowPrecision<Half>;
    using ComplexBFloat16 = ComplexLowPrecision<BFloat16>;

    static_assert(std::is_standard_layout_v<ComplexHalf>);
    static_assert(std::is_standard_layout_v<ComplexBFloat16>);
    static_assert(std::is_trivially_copyable_v<ComplexHalf>);
    static_assert(std::is_trivially_copyable_v<ComplexBFloat16>);
    static_assert(sizeof(ComplexHalf) == 4 && sizeof(ComplexBFloat16) == 4);
    static_assert(alignof(ComplexHalf) >= 2 && alignof(ComplexBFloat16) >= 2);
    static_assert(offsetof(ComplexHalf, real) == 0 && offsetof(ComplexHalf, imag) == 2);
    static_assert(offsetof(ComplexBFloat16, real) == 0 && offsetof(ComplexBFloat16, imag) == 2);

    template <typename Component>
    inline bool operator==(ComplexLowPrecision<Component> a, ComplexLowPrecision<Component> b)
    {
        return a.real == b.real && a.imag == b.imag;
    }

    template <typename Component>
    inline bool operator!=(ComplexLowPrecision<Component> a, ComplexLowPrecision<Component> b)
    {
        return !(a == b);
    }

    template <typename Component>
    inline std::ostream& operator<<(std::ostream& os, ComplexLowPrecision<Component> value)
    {
        return os << '(' << static_cast<float>(value.real) << ", "
                  << static_cast<float>(value.imag) << ')';
    }
} // namespace TensileLite
