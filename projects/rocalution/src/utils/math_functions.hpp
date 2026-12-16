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
        if(lower == ValueType(0) || upper == ValueType(0))
        {
            return true;
        }

        // Nonzero endpoints must lie on opposite rays, possibly along an axis.
        auto opposite = [](double a, double b) {
            return (a == 0 && b == 0) || (a < 0 && b > 0) || (a > 0 && b < 0);
        };
        if(!opposite(std::real(lower), std::real(upper))
           || !opposite(std::imag(lower), std::imag(upper)))
        {
            return false;
        }
        if(std::real(lower) == 0 || std::imag(lower) == 0)
        {
            return true;
        }

        // Compare the cross products exactly. Split each component separately so even
        // components with very different magnitudes survive. The significand products
        // have magnitude in [1/4, 1), so equality requires exponents at most one apart.
        int          ea, eb, ec, ed;
        const double a     = std::frexp(std::real(lower), &ea);
        const double b     = std::frexp(std::imag(lower), &eb);
        const double c     = std::frexp(std::real(upper), &ec);
        const double d     = std::frexp(std::imag(upper), &ed);
        const int    shift = (ea + ed) - (eb + ec);
        if(std::abs(shift) > 1)
        {
            return false;
        }

        // FMA recovers the rounding error of each product at the common exponent.
        const double scaled_a = std::ldexp(a, shift);
        const double p        = scaled_a * d;
        const double q        = b * c;
        return p == q && std::fma(scaled_a, d, -p) == std::fma(b, c, -q);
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
