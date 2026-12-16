/* ************************************************************************
 * Copyright (C) 2018-2026 Advanced Micro Devices, Inc. All rights Reserved.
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
 * ************************************************************************ */

#ifndef ROCALUTION_UTILS_MATH_FUNCTIONS_HPP_
#define ROCALUTION_UTILS_MATH_FUNCTIONS_HPP_

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>

namespace rocalution
{
    /** \brief Return double value */
    double rocalution_double(const int& val);
    /** \brief Return double value */
    double rocalution_double(const int64_t& val);
    /** \brief Return double value */
    double rocalution_double(const float& val);
    /** \brief Return double value */
    double rocalution_double(const double& val);
    /** \brief Return double value */
    double rocalution_double(const std::complex<float>& val);
    /** \brief Return double value */
    double rocalution_double(const std::complex<double>& val);

    /** \brief Return conjugate complex */
    inline float rocalution_conj(const float& val)
    {
        return val;
    }
    /** \brief Return conjugate complex */
    inline double rocalution_conj(const double& val)
    {
        return val;
    }
    /** \brief Return conjugate complex */
    inline std::complex<float> rocalution_conj(const std::complex<float>& val)
    {
        return std::conj(val);
    }
    /** \brief Return conjugate complex */
    inline std::complex<double> rocalution_conj(const std::complex<double>& val)
    {
        return std::conj(val);
    }

    /** \brief Return true if the value is neither infinite nor NaN */
    inline bool rocalution_is_finite(const int&)
    {
        return true;
    }
    /** \brief Return true if the value is neither infinite nor NaN */
    inline bool rocalution_is_finite(const int64_t&)
    {
        return true;
    }
    /** \brief Return true if the value is neither infinite nor NaN */
    inline bool rocalution_is_finite(const float& val)
    {
        return std::isfinite(val);
    }
    /** \brief Return true if the value is neither infinite nor NaN */
    inline bool rocalution_is_finite(const double& val)
    {
        return std::isfinite(val);
    }
    /** \brief Return true if the value is neither infinite nor NaN */
    inline bool rocalution_is_finite(const std::complex<float>& val)
    {
        return std::isfinite(val.real()) && std::isfinite(val.imag());
    }
    /** \brief Return true if the value is neither infinite nor NaN */
    inline bool rocalution_is_finite(const std::complex<double>& val)
    {
        return std::isfinite(val.real()) && std::isfinite(val.imag());
    }

    /** \brief Return whether the closed segment between two finite bounds contains zero. */
    template <typename ValueType>
    static inline bool rocalution_segment_contains_zero(ValueType lower, ValueType upper)
    {
        if(std::imag(lower) == 0 && std::imag(upper) == 0)
        {
            return (std::real(lower) <= 0 && std::real(upper) >= 0)
                   || (std::real(upper) <= 0 && std::real(lower) >= 0);
        }

        using RealType = decltype(std::real(lower));

        // Scaling by a power of 2 is exact and keeps the product from underflowing or
        // overflowing
        auto scaled = [](ValueType z) {
            int exponent;
            std::frexp(std::max(std::abs(std::real(z)), std::abs(std::imag(z))), &exponent);
            return std::complex<RealType>(std::ldexp(std::real(z), -exponent),
                                          std::ldexp(std::imag(z), -exponent));
        };

        const std::complex<RealType> a       = scaled(lower);
        const std::complex<RealType> b       = scaled(upper);
        const std::complex<RealType> product = std::conj(a) * b;

        // The sum catches bounds that are opposite up to a power of 2, whose product is not
        // exact with FMA
        return a + b == static_cast<RealType>(0)
               || (std::imag(product) == 0 && std::real(product) <= 0);
    }

    /** \brief Return smallest positive floating point number */
    template <typename ValueType>
    ValueType rocalution_eps(void);

    /** \brief Overloaded < operator for complex numbers */
    template <typename ValueType>
    bool operator<(const std::complex<ValueType>& lhs, const std::complex<ValueType>& rhs);
    /** \brief Overloaded > operator for complex numbers */
    template <typename ValueType>
    bool operator>(const std::complex<ValueType>& lhs, const std::complex<ValueType>& rhs);
    /** \brief Overloaded <= operator for complex numbers */
    template <typename ValueType>
    bool operator<=(const std::complex<ValueType>& lhs, const std::complex<ValueType>& rhs);
    /** \brief Overloaded >= operator for complex numbers */
    template <typename ValueType>
    bool operator>=(const std::complex<ValueType>& lhs, const std::complex<ValueType>& rhs);

} // namespace rocalution

#endif // ROCALUTION_UTILS_MATH_FUNCTIONS_HPP_
