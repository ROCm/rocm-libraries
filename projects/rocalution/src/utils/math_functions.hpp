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

    /** \brief Return 0 if the segment contains zero, -1 if it crosses the negative
      * real axis, and 1 otherwise. Multiplying both bounds by the nonzero sign keeps
      * the segment off the branch cut of the principal square root.
      */
    template <typename ValueType>
    static inline int rocalution_segment_root_sign(ValueType lower, ValueType upper)
    {
        const double x1   = std::real(lower);
        const double y1   = std::imag(lower);
        const double x2   = std::real(upper);
        const double y2   = std::imag(upper);
        auto         sign = [](double x) { return (x > 0) - (x < 0); };

        if(y1 == 0 && y2 == 0)
        {
            return sign(x1) == sign(x2) ? sign(x1) : 0;
        }
        if(y1 == 0 || y2 == 0)
        {
            return sign(y1 == 0 ? x1 : x2);
        }
        if(sign(y1) == sign(y2))
        {
            return 1;
        }

        // The real-axis intercept has the sign of x1 |y2| + x2 |y1|.
        if(x1 == 0 || x2 == 0 || sign(x1) == sign(x2))
        {
            return sign(x1 == 0 ? x2 : x1);
        }

        // Opposite signs: compare product magnitudes without overflow or underflow.
        // Significand products are in [1/4, 1), so only adjacent exponents can overlap.
        int          ea, eb, ec, ed;
        const double a     = std::frexp(std::abs(x1), &ea);
        const double b     = std::frexp(std::abs(y1), &eb);
        const double c     = std::frexp(std::abs(x2), &ec);
        const double d     = std::frexp(std::abs(y2), &ed);
        const int    shift = (ea + ed) - (eb + ec);
        if(std::abs(shift) > 1)
        {
            return sign(shift > 0 ? x1 : x2);
        }

        const double scaled_a = std::ldexp(a, shift);
        double       p        = scaled_a * d;
        double       q        = b * c;
        if(p == q)
        {
            // Break a rounding tie with the exact residuals at the common exponent.
            p = std::fma(scaled_a, d, -p);
            q = std::fma(b, c, -q);
        }
        return p == q ? 0 : sign(p > q ? x1 : x2);
    }

    /** \brief Return whether the closed segment between two finite bounds contains zero. */
    template <typename ValueType>
    static inline bool rocalution_segment_contains_zero(ValueType lower, ValueType upper)
    {
        return rocalution_segment_root_sign(lower, upper) == 0;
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
