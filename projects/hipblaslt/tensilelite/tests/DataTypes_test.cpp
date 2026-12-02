/*******************************************************************************
 *
 * MIT License
 *
 * Copyright (C) 2019-2025 Advanced Micro Devices, Inc. All rights reserved.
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

#include <cmath>
#include <cstdint>
#include <tuple>
#include <cmath>
#include <cstring>
#include <limits>

#include <gtest/gtest.h>

#include <Tensile/DataTypes.hpp>

TEST(DataTypesTest, BFloat16ToFloat)
{
    // Decode the sign, exponent and significand independently of the bit-copy conversion.
    // All encodings are cheap to cover, including subnormals, signed zero and both NaN kinds.
    for(uint32_t bits = 0; bits <= 0xffff; ++bits)
    {
        TensileLite::BFloat16 value;
        value.data           = static_cast<uint16_t>(bits);
        const float actual   = static_cast<float>(value);
        const bool  negative = (bits & 0x8000) != 0;
        const int   exponent = (bits >> 7) & 0xff;
        const int   fraction = bits & 0x7f;

        EXPECT_EQ(std::signbit(actual), negative) << bits;
        if(exponent == 255)
        {
            EXPECT_EQ(std::isnan(actual), fraction != 0) << bits;
            EXPECT_EQ(std::isinf(actual), fraction == 0) << bits;
        }
        else
        {
            const float magnitude = exponent == 0
                                        ? std::ldexp(float(fraction), -133)
                                        : std::ldexp(float(128 + fraction), exponent - 134);
            EXPECT_EQ(actual, negative ? -magnitude : magnitude) << bits;
        }
    }
}

template <typename Tuple>
struct TypedDataTypesTest : public ::testing::Test
{
    using DataType = typename std::tuple_element<0, Tuple>::type;
};

// Due to a bug (could be in the compiler, in a hip runtime header, or in
// gtest), this fails to link when TensileLite::Half is used by itself.  If we wrap
// this in a std::tuple, then it works correctly.
using InputTypes = ::testing::Types<std::tuple<float>,
                                    std::tuple<double>,
                                    std::tuple<TensileLite::Half>,
                                    std::tuple<TensileLite::BFloat16>,
                                    std::tuple<TensileLite::ComplexHalf>,
                                    std::tuple<TensileLite::ComplexBFloat16>,
                                    std::tuple<TensileLite::Float8>,
                                    std::tuple<TensileLite::BFloat8>,
#ifdef _WIN32
                                    std::tuple<TensileLite::Float6>,
                                    std::tuple<TensileLite::BFloat6>,
                                    std::tuple<TensileLite::Float4>,
#else
                                    std::tuple<TensileLite::Float6x32>,
                                    std::tuple<TensileLite::BFloat6x32>,
                                    std::tuple<TensileLite::Float4x2>,
#endif
                                    std::tuple<TensileLite::E8>,
                                    std::tuple<std::complex<float>>,
                                    std::tuple<std::complex<double>>,
                                    std::tuple<int8_t>,
                                    std::tuple<TensileLite::Int8x4>,
                                    std::tuple<int32_t>>;

TYPED_TEST_SUITE(TypedDataTypesTest, InputTypes);

TYPED_TEST(TypedDataTypesTest, TypeInfo_Sizing)
{
    using TheType    = typename TestFixture::DataType;
    using MyTypeInfo = TensileLite::TypeInfo<TheType>;

    EXPECT_EQ(MyTypeInfo::ElementSize * MyTypeInfo::Packing, sizeof(TheType));
}

TYPED_TEST(TypedDataTypesTest, TypeInfo_Consistency)
{
    using TheType = typename TestFixture::DataType;

    using MyTypeInfo = TensileLite::TypeInfo<TheType>;

    TensileLite::DataTypeInfo const& fromEnum = TensileLite::DataTypeInfo::Get(MyTypeInfo::Enum);

    EXPECT_EQ(fromEnum.dataType, MyTypeInfo::Enum);
    EXPECT_EQ(fromEnum.elementSize * fromEnum.packing, sizeof(TheType));
    EXPECT_EQ(fromEnum.packing, MyTypeInfo::Packing);
    EXPECT_EQ(rocisa::GetElementSize(MyTypeInfo::Enum), MyTypeInfo::ElementSize);

    EXPECT_EQ(fromEnum.isComplex, MyTypeInfo::IsComplex);
    EXPECT_EQ(fromEnum.isIntegral, MyTypeInfo::IsIntegral);
}

static_assert(TensileLite::TypeInfo<float>::Enum == rocisa::DataType::Float, "Float");
static_assert(TensileLite::TypeInfo<double>::Enum == rocisa::DataType::Double, "Double");
static_assert(TensileLite::TypeInfo<std::complex<float>>::Enum == rocisa::DataType::ComplexFloat,
              "ComplexFloat");
static_assert(TensileLite::TypeInfo<std::complex<double>>::Enum == rocisa::DataType::ComplexDouble,
              "ComplexDouble");
static_assert(TensileLite::TypeInfo<TensileLite::Half>::Enum == rocisa::DataType::Half, "Half");
static_assert(TensileLite::TypeInfo<int8_t>::Enum == rocisa::DataType::Int8, "Int8");
static_assert(TensileLite::TypeInfo<TensileLite::Int8x4>::Enum == rocisa::DataType::Int8x4,
              "Int8x4");
static_assert(TensileLite::TypeInfo<int32_t>::Enum == rocisa::DataType::Int32, "Int32");
static_assert(TensileLite::TypeInfo<TensileLite::BFloat16>::Enum == rocisa::DataType::BFloat16,
              "BFloat16");
static_assert(TensileLite::TypeInfo<TensileLite::ComplexHalf>::Enum == rocisa::DataType::ComplexHalf);
static_assert(TensileLite::TypeInfo<TensileLite::ComplexBFloat16>::Enum
              == rocisa::DataType::ComplexBFloat16);
static_assert(TensileLite::TypeInfo<TensileLite::Float8>::Enum == rocisa::DataType::Float8,
              "Float8");
static_assert(TensileLite::TypeInfo<TensileLite::BFloat8>::Enum == rocisa::DataType::BFloat8,
              "BFloat8");

static_assert(TensileLite::TypeInfo<float>::Packing == 1, "Float");
static_assert(TensileLite::TypeInfo<double>::Packing == 1, "Double");
static_assert(TensileLite::TypeInfo<std::complex<float>>::Packing == 1, "ComplexFloat");
static_assert(TensileLite::TypeInfo<std::complex<double>>::Packing == 1, "ComplexDouble");
static_assert(TensileLite::TypeInfo<TensileLite::Half>::Packing == 1, "Half");
static_assert(TensileLite::TypeInfo<int8_t>::Packing == 1, "Int8");
static_assert(TensileLite::TypeInfo<TensileLite::Int8x4>::Packing == 4, "Int8x4");
static_assert(TensileLite::TypeInfo<int32_t>::Packing == 1, "Int32");
static_assert(TensileLite::TypeInfo<TensileLite::BFloat16>::Packing == 1, "BFloat16");
static_assert(TensileLite::TypeInfo<TensileLite::Float8>::Packing == 1, "Float8");
static_assert(TensileLite::TypeInfo<TensileLite::BFloat8>::Packing == 1, "BFloat8");

struct Enumerations : public ::testing::TestWithParam<rocisa::DataType>
{
};

TEST_P(Enumerations, Conversions)
{
    auto val = GetParam();

    auto const& typeInfo = TensileLite::DataTypeInfo::Get(val);

    EXPECT_EQ(typeInfo.name, TensileLite::ToString(val));
    EXPECT_EQ(typeInfo.abbrev, rocisa::TypeAbbrev(val));
    EXPECT_EQ(&typeInfo, &TensileLite::DataTypeInfo::Get(typeInfo.name));

    {
        std::istringstream input(typeInfo.name);
        rocisa::DataType   test;
        input >> test;
        EXPECT_EQ(test, val);
    }

    {
        std::ostringstream output;
        output << val;
        EXPECT_EQ(output.str(), typeInfo.name);
    }
}

INSTANTIATE_TEST_SUITE_P(DataTypesTest,
                         Enumerations,
                         ::testing::Values(rocisa::DataType::Float,
                                           rocisa::DataType::Double,
                                           rocisa::DataType::ComplexFloat,
                                           rocisa::DataType::ComplexDouble,
                                           rocisa::DataType::ComplexHalf,
                                           rocisa::DataType::ComplexBFloat16,
                                           rocisa::DataType::Half,
                                           rocisa::DataType::BFloat16,
                                           rocisa::DataType::Float8,
                                           rocisa::DataType::BFloat8,
                                           rocisa::DataType::Float6,
                                           rocisa::DataType::BFloat6,
                                           rocisa::DataType::Float4,
                                           rocisa::DataType::E8,
                                           rocisa::DataType::Int8,
                                           rocisa::DataType::Int8x4,
                                           rocisa::DataType::Int32));

template <typename T>
void checkComplexLowPrecisionRoundTrip(uint16_t realBits, uint16_t imagBits)
{
    using namespace TensileLite;
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    for(const auto value : {std::complex<float>(0.0f, -0.0f),
                            std::complex<float>(1.5f, -2.25f),
                            std::complex<float>(inf, -inf),
                            std::complex<float>(nan, nan)})
    {
        T packed(value);
        auto unpacked = static_cast<std::complex<float>>(packed);
        if(std::isnan(value.real()))
            EXPECT_TRUE(std::isnan(unpacked.real()));
        else
            EXPECT_EQ(value.real(), unpacked.real());
        if(std::isnan(value.imag()))
            EXPECT_TRUE(std::isnan(unpacked.imag()));
        else
            EXPECT_EQ(value.imag(), unpacked.imag());
        if(value.imag() == 0.0f)
            EXPECT_TRUE(std::signbit(unpacked.imag()));
    }

    T packed(std::complex<float>(1.0f, 2.0f));
    uint32_t bits = 0;
    std::memcpy(&bits, &packed, sizeof(bits));
    EXPECT_EQ(bits & 0xffffu, realBits);
    EXPECT_EQ(bits >> 16, imagBits);
}

TEST(DataTypesTest, ComplexLowPrecisionRoundTrip)
{
    EXPECT_EQ(rocisa::TypeAbbrev(rocisa::DataType::ComplexHalf), "CH");
    EXPECT_EQ(rocisa::TypeAbbrev(rocisa::DataType::ComplexBFloat16), "CBF");
    checkComplexLowPrecisionRoundTrip<TensileLite::ComplexHalf>(0x3c00u, 0x4000u);
    checkComplexLowPrecisionRoundTrip<TensileLite::ComplexBFloat16>(0x3f80u, 0x4000u);
}

// A CustomArgType that toString() emits but fromStringCustomArgType() cannot parse
// makes that type unusable in a custom kernel's custom.config, and only fails once
// someone writes a config using it. Walk the whole enum so new types stay covered.
TEST(DataTypesTest, CustomArgTypeRoundTrip)
{
    using TensileLite::CustomArgType;

    for(int i = 0; i < static_cast<int>(CustomArgType::CustomArgType_Count); i++)
    {
        auto const  value = static_cast<CustomArgType>(i);
        std::string name  = TensileLite::toString(value);

        EXPECT_FALSE(name.empty()) << "CustomArgType " << i << " has no string form";
        EXPECT_EQ(TensileLite::fromStringCustomArgType(name), value)
            << "round trip failed for \"" << name << "\"";
    }
}
