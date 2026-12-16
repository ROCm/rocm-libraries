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

// Checks every std::numeric_limits member of the rocWMMA numeric types
// against values derived from a reference model of each encoding. The model
// enumerates every encoding of the format, so min(), max(), epsilon() etc.
// are found by search rather than copied from the implementation.

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>

#include <gtest/gtest.h>

#include <rocwmma/internal/types.hpp>

namespace
{
    using namespace rocwmma;

    enum class Kind
    {
        Ieee, // Inf at max exponent with zero mantissa, NaN otherwise
        OcpE4M3, // No Inf; only S.1111.111 is NaN
        Fnuz // No Inf, no -0; only 0x80 is NaN
    };

    // Encoding of a type: sign + ebits exponent + mbits mantissa. The
    // encoding sits in the top bits of the storage when the storage is wider
    // (xfloat32_t keeps 19 bits in a 32-bit float).
    struct Format
    {
        int  ebits;
        int  mbits;
        int  bias;
        Kind kind;
        int  storageBits;
        bool isIec559;
        int  roundStyle; // std::float_round_style
    };

    template <typename T>
    struct FormatOf;

    template <>
    struct FormatOf<float16_t>
    {
        static constexpr Format value{5, 10, 15, Kind::Ieee, 16, true, std::round_to_nearest};
    };
#if !ROCWMMA_NO_HALF
    template <>
    struct FormatOf<hfloat16_t>
    {
        static constexpr Format value{5, 10, 15, Kind::Ieee, 16, true, std::round_to_nearest};
    };
#endif // !ROCWMMA_NO_HALF
    template <>
    struct FormatOf<bfloat16_t>
    {
        static constexpr Format value{8, 7, 127, Kind::Ieee, 16, false, std::round_to_nearest};
    };
    // The default float -> xfloat32_t conversion (and so its arithmetic) truncates.
    template <>
    struct FormatOf<xfloat32_t>
    {
        static constexpr Format value{8, 10, 127, Kind::Ieee, 32, false, std::round_toward_zero};
    };
    template <>
    struct FormatOf<float8_t>
    {
        static constexpr Format value{4, 3, 7, Kind::OcpE4M3, 8, false, std::round_to_nearest};
    };
    template <>
    struct FormatOf<bfloat8_t>
    {
        static constexpr Format value{5, 2, 15, Kind::Ieee, 8, false, std::round_to_nearest};
    };
    template <>
    struct FormatOf<float8_fnuz_t>
    {
        static constexpr Format value{4, 3, 8, Kind::Fnuz, 8, false, std::round_to_nearest};
    };
    template <>
    struct FormatOf<bfloat8_fnuz_t>
    {
        static constexpr Format value{5, 2, 16, Kind::Fnuz, 8, false, std::round_to_nearest};
    };

    int codeBits(Format const& f)
    {
        return 1 + f.ebits + f.mbits;
    }

    uint32_t numCodes(Format const& f)
    {
        return 1u << codeBits(f);
    }

    // Reference decode of an encoding to double (exact for all of these formats)
    double decode(Format const& f, uint32_t code)
    {
        uint32_t const mMask = (1u << f.mbits) - 1u;
        uint32_t const eMax  = (1u << f.ebits) - 1u;
        uint32_t const mant  = code & mMask;
        uint32_t const exp   = (code >> f.mbits) & eMax;
        bool const     neg   = (code >> (f.ebits + f.mbits)) & 1u;

        if(f.kind == Kind::Fnuz && code == (1u << (f.ebits + f.mbits)))
        {
            return std::numeric_limits<double>::quiet_NaN();
        }
        if(f.kind == Kind::OcpE4M3 && exp == eMax && mant == mMask)
        {
            return std::numeric_limits<double>::quiet_NaN();
        }
        if(f.kind == Kind::Ieee && exp == eMax)
        {
            return mant ? std::numeric_limits<double>::quiet_NaN()
                        : (neg ? -std::numeric_limits<double>::infinity()
                               : std::numeric_limits<double>::infinity());
        }

        double mag = exp ? std::ldexp(1.0 + std::ldexp(double(mant), -f.mbits), int(exp) - f.bias)
                         : std::ldexp(double(mant), 1 - f.bias - f.mbits);
        return neg ? -mag : mag;
    }

    bool isQuietNaNCode(Format const& f, uint32_t code)
    {
        return std::isnan(decode(f, code))
               && (f.kind != Kind::Ieee || ((code >> (f.mbits - 1)) & 1u));
    }

    bool isSignalingNaNCode(Format const& f, uint32_t code)
    {
        return std::isnan(decode(f, code)) && f.kind == Kind::Ieee
               && !((code >> (f.mbits - 1)) & 1u);
    }

    template <typename T>
    uint32_t rawOf(T const& v)
    {
        static_assert(sizeof(T) <= sizeof(uint32_t), "Unexpected storage size");
        uint32_t raw = 0;
        std::memcpy(&raw, &v, sizeof(T));
        return raw;
    }

    template <typename T>
    uint32_t codeOf(T const& v)
    {
        constexpr auto f = FormatOf<T>::value;
        return rawOf(v) >> (f.storageBits - codeBits(f));
    }

    template <typename T>
    T fromCode(uint32_t code)
    {
        constexpr auto f   = FormatOf<T>::value;
        uint32_t       raw = code << (f.storageBits - codeBits(f));
        T              v;
        std::memcpy(&v, &raw, sizeof(T));
        return v;
    }

    template <typename T>
    float toFloat(T const& v)
    {
#if !ROCWMMA_NO_HALF
        if constexpr(std::is_same_v<T, hfloat16_t>)
        {
            return __half2float(v);
        }
        else
#endif // !ROCWMMA_NO_HALF
        {
            return static_cast<float>(v);
        }
    }

    // Decoded value of v, or NaN if v has storage bits set below the encoding
    // (i.e. it is not a value of the type at all).
    template <typename T>
    double value(T const& v)
    {
        constexpr auto f       = FormatOf<T>::value;
        uint32_t       lowMask = (1u << (f.storageBits - codeBits(f))) - 1u;
        if(rawOf(v) & lowMask)
        {
            return std::numeric_limits<double>::quiet_NaN();
        }
        return decode(f, codeOf(v));
    }

    // Detects the members that the original OCP E4M3 specialization did not declare
    template <typename NL, typename = void>
    struct HasInfinityFn : std::false_type
    {
    };
    template <typename NL>
    struct HasInfinityFn<NL, std::void_t<decltype(NL::infinity())>> : std::true_type
    {
    };

    template <typename T>
    class NumericLimitsTest : public ::testing::Test
    {
    };

    using NumericTypes = ::testing::Types<float16_t,
#if !ROCWMMA_NO_HALF
                                          hfloat16_t,
#endif // !ROCWMMA_NO_HALF
                                          bfloat16_t,
                                          xfloat32_t,
                                          float8_t,
                                          bfloat8_t,
                                          float8_fnuz_t,
                                          bfloat8_fnuz_t>;

    TYPED_TEST_SUITE(NumericLimitsTest, NumericTypes);

    // The reference model must agree with the type's own conversion to float
    TYPED_TEST(NumericLimitsTest, ReferenceModelMatchesConversion)
    {
        using T          = TypeParam;
        constexpr auto f = FormatOf<T>::value;
        for(uint32_t code = 0; code < numCodes(f); ++code)
        {
            double ref = decode(f, code);
            double got = toFloat(fromCode<T>(code));
            if(std::isnan(ref))
            {
                EXPECT_TRUE(std::isnan(got)) << "code 0x" << std::hex << code;
            }
            else
            {
                EXPECT_EQ(ref, got) << "code 0x" << std::hex << code;
            }
        }
    }

    TYPED_TEST(NumericLimitsTest, Members)
    {
        using T          = TypeParam;
        using NL         = std::numeric_limits<T>;
        constexpr auto f = FormatOf<T>::value;

        // Derive the expected values by searching every encoding.
        double minNorm = std::numeric_limits<double>::infinity();
        double maxFin  = 0.0;
        double minSub  = std::numeric_limits<double>::infinity();
        double above1  = std::numeric_limits<double>::infinity();
        bool   hasInf = false, hasQNaN = false, hasSNaN = false;
        for(uint32_t code = 0; code < numCodes(f); ++code)
        {
            double v = decode(f, code);
            hasInf |= std::isinf(v);
            hasQNaN |= isQuietNaNCode(f, code);
            hasSNaN |= isSignalingNaNCode(f, code);
            if(!std::isfinite(v) || v <= 0.0)
            {
                continue;
            }
            bool normal = ((code >> f.mbits) & ((1u << f.ebits) - 1u)) != 0u;
            minSub      = std::min(minSub, v);
            maxFin      = std::max(maxFin, v);
            if(normal)
            {
                minNorm = std::min(minNorm, v);
            }
            if(v > 1.0)
            {
                above1 = std::min(above1, v);
            }
        }

        int const digits = f.mbits + 1;

        EXPECT_TRUE(NL::is_specialized);
        EXPECT_TRUE(NL::is_signed);
        EXPECT_FALSE(NL::is_integer);
        EXPECT_FALSE(NL::is_exact);
        EXPECT_TRUE(NL::is_bounded);
        EXPECT_FALSE(NL::is_modulo);
        EXPECT_FALSE(NL::traps);
        EXPECT_EQ(NL::is_iec559, f.isIec559);
        EXPECT_EQ(NL::has_infinity, hasInf);
        EXPECT_EQ(NL::has_quiet_NaN, hasQNaN);
        EXPECT_EQ(NL::has_signaling_NaN, hasSNaN);
        EXPECT_FALSE(NL::tinyness_before);
        EXPECT_EQ(NL::has_denorm, std::denorm_present);
        EXPECT_EQ(static_cast<int>(NL::round_style), f.roundStyle);

        EXPECT_EQ(NL::radix, 2);
        EXPECT_EQ(NL::digits, digits);
        EXPECT_EQ(NL::digits10, int(std::floor((digits - 1) * std::log10(2.0))));
        EXPECT_EQ(NL::max_digits10, int(std::ceil(1 + digits * std::log10(2.0))));
        EXPECT_EQ(NL::min_exponent, std::ilogb(minNorm) + 1);
        EXPECT_EQ(NL::max_exponent, std::ilogb(maxFin) + 1);
        EXPECT_EQ(NL::min_exponent10, int(std::ceil(std::log10(minNorm))));
        EXPECT_EQ(NL::max_exponent10, int(std::floor(std::log10(maxFin))));

        EXPECT_EQ(value(NL::min()), minNorm);
        EXPECT_EQ(value(NL::max()), maxFin);
        EXPECT_EQ(value(NL::lowest()), -maxFin);
        EXPECT_EQ(value(NL::epsilon()), above1 - 1.0);
        EXPECT_EQ(value(NL::denorm_min()), minSub);
        EXPECT_EQ(value(NL::round_error()), f.roundStyle == std::round_to_nearest ? 0.5 : 1.0);

        // NaNs must not use storage bits below the encoding either
        EXPECT_EQ(codeOf(NL::quiet_NaN()) << (f.storageBits - codeBits(f)), rawOf(NL::quiet_NaN()));
        EXPECT_EQ(codeOf(NL::signaling_NaN()) << (f.storageBits - codeBits(f)),
                  rawOf(NL::signaling_NaN()));
        EXPECT_TRUE(isQuietNaNCode(f, codeOf(NL::quiet_NaN())))
            << "quiet_NaN() code 0x" << std::hex << codeOf(NL::quiet_NaN());

        // signaling_NaN() is only meaningful when has_signaling_NaN is true.
        // Otherwise it returns a NaN, which tests rely on as an output marker.
        auto sNaN = codeOf(NL::signaling_NaN());
        if(hasSNaN)
        {
            EXPECT_TRUE(isSignalingNaNCode(f, sNaN))
                << "signaling_NaN() code 0x" << std::hex << sNaN;
        }
        else
        {
            EXPECT_TRUE(std::isnan(decode(f, sNaN)))
                << "signaling_NaN() code 0x" << std::hex << sNaN;
        }

        // infinity() is only meaningful when has_infinity is true. Otherwise
        // it returns T(), as the primary template does.
        if constexpr(HasInfinityFn<NL>::value)
        {
            if(hasInf)
            {
                EXPECT_EQ(value(NL::infinity()), std::numeric_limits<double>::infinity());
            }
            else
            {
                EXPECT_EQ(codeOf(NL::infinity()), 0u);
            }
        }
        else
        {
            ADD_FAILURE() << "numeric_limits<T>::infinity() is not declared";
        }

        // rocwmma::numeric_limits is the same template on the host
        EXPECT_TRUE((std::is_same_v<rocwmma::numeric_limits<T>, NL>));
    }

    // Every member must be declared with the type the standard gives it, i.e.
    // the type std::numeric_limits<float> uses. In particular has_denorm is a
    // std::float_denorm_style (not bool), round_style a std::float_round_style,
    // and the standard spelling of the member is tinyness_before.
    TYPED_TEST(NumericLimitsTest, MemberTypes)
    {
        using T   = TypeParam;
        using NL  = std::numeric_limits<T>;
        using Ref = std::numeric_limits<float>;

#define CHECK_MEMBER_TYPE(m) \
    static_assert(std::is_same_v<decltype(NL::m), decltype(Ref::m)>, #m " has the wrong type")

        CHECK_MEMBER_TYPE(is_specialized);
        CHECK_MEMBER_TYPE(digits);
        CHECK_MEMBER_TYPE(digits10);
        CHECK_MEMBER_TYPE(max_digits10);
        CHECK_MEMBER_TYPE(is_signed);
        CHECK_MEMBER_TYPE(is_integer);
        CHECK_MEMBER_TYPE(is_exact);
        CHECK_MEMBER_TYPE(radix);
        CHECK_MEMBER_TYPE(min_exponent);
        CHECK_MEMBER_TYPE(min_exponent10);
        CHECK_MEMBER_TYPE(max_exponent);
        CHECK_MEMBER_TYPE(max_exponent10);
        CHECK_MEMBER_TYPE(has_infinity);
        CHECK_MEMBER_TYPE(has_quiet_NaN);
        CHECK_MEMBER_TYPE(has_signaling_NaN);
        CHECK_MEMBER_TYPE(has_denorm);
        CHECK_MEMBER_TYPE(has_denorm_loss);
        CHECK_MEMBER_TYPE(is_iec559);
        CHECK_MEMBER_TYPE(is_bounded);
        CHECK_MEMBER_TYPE(is_modulo);
        CHECK_MEMBER_TYPE(traps);
        CHECK_MEMBER_TYPE(tinyness_before);
        CHECK_MEMBER_TYPE(round_style);

#undef CHECK_MEMBER_TYPE

        static_assert(std::is_same_v<decltype(NL::has_denorm), const std::float_denorm_style>);
        static_assert(std::is_same_v<decltype(NL::round_style), const std::float_round_style>);
        static_assert(std::is_same_v<decltype(NL::tinyness_before), const bool>);

#define CHECK_FUNCTION(f)                                                            \
    static_assert(std::is_same_v<decltype(NL::f()), T>, #f "() has the wrong type"); \
    static_assert(noexcept(NL::f()), #f "() is not noexcept")

        CHECK_FUNCTION(min);
        CHECK_FUNCTION(max);
        CHECK_FUNCTION(lowest);
        CHECK_FUNCTION(epsilon);
        CHECK_FUNCTION(round_error);
        CHECK_FUNCTION(infinity);
        CHECK_FUNCTION(quiet_NaN);
        CHECK_FUNCTION(signaling_NaN);
        CHECK_FUNCTION(denorm_min);

#undef CHECK_FUNCTION

        // Code written against the standard interface must compile
        std::float_denorm_style denorm = NL::has_denorm;
        std::float_round_style  round  = NL::round_style;
        bool                    tiny   = NL::tinyness_before;
        EXPECT_EQ(denorm, std::denorm_present);
        EXPECT_EQ(round, NL::round_style);
        EXPECT_FALSE(tiny);
    }

    TYPED_TEST(NumericLimitsTest, MaxExactInteger)
    {
        using T               = TypeParam;
        constexpr auto f      = FormatOf<T>::value;
        auto const     maxInt = maxExactInteger<T>();
        EXPECT_EQ(static_cast<int64_t>(maxInt), int64_t(1) << (f.mbits + 1));

        // Every integer up to maxInt is exact; maxInt + 1 is not.
        for(int64_t i = 0; i <= static_cast<int64_t>(maxInt); ++i)
        {
            auto   code = codeOf(static_cast<T>(static_cast<float>(i)));
            double v    = decode(f, code);
            ASSERT_EQ(v, double(i)) << "integer " << i;
        }
        uint32_t nextCode = codeOf(static_cast<T>(static_cast<float>(maxInt + 1)));
        EXPECT_NE(decode(f, nextCode), double(maxInt + 1));
    }

    // Spot checks of the encodings named in the bug report
    TEST(NumericLimitsEncodings, Values)
    {
        EXPECT_EQ(rawOf(std::numeric_limits<xfloat32_t>::max()), 0x7F7FE000u);
        EXPECT_EQ(rawOf(std::numeric_limits<xfloat32_t>::lowest()), 0xFF7FE000u);
        EXPECT_EQ(rawOf(std::numeric_limits<xfloat32_t>::epsilon()), 0x3A800000u);
        EXPECT_EQ(maxExactInteger<xfloat32_t>(), 2048);

        EXPECT_EQ(codeOf(std::numeric_limits<bfloat16_t>::min()), 0x0080u);
        EXPECT_EQ(codeOf(std::numeric_limits<bfloat16_t>::signaling_NaN()), 0x7FA0u);

        EXPECT_EQ(codeOf(std::numeric_limits<float8_fnuz_t>::min()), 0x08u);
        EXPECT_EQ(codeOf(std::numeric_limits<bfloat8_fnuz_t>::min()), 0x04u);

        EXPECT_EQ(std::numeric_limits<float8_t>::max_exponent, 9);
        EXPECT_FALSE(std::numeric_limits<float8_t>::has_signaling_NaN);
        EXPECT_EQ(codeOf(std::numeric_limits<bfloat8_t>::signaling_NaN()), 0x7Du);
    }

} // namespace
