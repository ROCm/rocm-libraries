// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include <array>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <type_traits>

#include <roc/hostnumerics/tensor.hpp>

#include "_scalar_codec_test_support.hpp"
#include "test_support.hpp"

using roc::hostnumerics::test::require;
using roc::hostnumerics::test::tensorRaw;
using roc::hostnumerics::test::truncateAndWrap;

namespace {
using namespace roc::hostnumerics;

TEST(ScalarCodecs, TensorExplicitPolicies) {
    static_assert(!std::is_default_constructible_v<ScalarConversionOptions>);
    const ScalarConversionOptions nearestBFloat16{
        IntegerRounding::TowardZero,     IntegerOverflow::Identity,
        FloatingRounding::NearestEven,   FloatingSourcePrecision::Float32,
        FloatingOverflow::FormatDefault, E8M0Underflow::Nearest};
    const ScalarConversionOptions truncateBFloat16{
        IntegerRounding::TowardZero,     IntegerOverflow::Identity,
        FloatingRounding::TowardZero,    FloatingSourcePrecision::Float32,
        FloatingOverflow::FormatDefault, E8M0Underflow::Nearest};

    constexpr float bfloat16RoundingBoundary = 1.005859375f;
    Tensor nearestEven(ScalarType::BFloat16, Shape{1});
    nearestEven.storeFrom({0}, bfloat16RoundingBoundary, nearestBFloat16);
    require(tensorRaw(nearestEven) == 0x3f81,
            "Explicit BFloat16 conversion did not round to nearest even.");
    Tensor truncated(ScalarType::BFloat16, Shape{1});
    truncated.storeFrom({0}, bfloat16RoundingBoundary, truncateBFloat16);
    require(tensorRaw(truncated) == 0x3f80,
            "Explicit BFloat16 truncation did not discard the low bits.");

    const auto int4Storage = [](IntegerOverflow overflow) {
        return ScalarConversionOptions{
            IntegerRounding::NearestEven,    overflow,
            FloatingRounding::NearestEven,   FloatingSourcePrecision::Float32,
            FloatingOverflow::FormatDefault, E8M0Underflow::Nearest};
    };
    const Tensor saturatedInt4 =
        Tensor::scalar(ScalarType::Int4, 9, int4Storage(IntegerOverflow::Saturate));
    const Tensor wrappedInt4 =
        Tensor::scalar(ScalarType::Int4, 9, int4Storage(IntegerOverflow::ModuloWrap));
    require(saturatedInt4.item<int>(truncateAndWrap) == 7 &&
                wrappedInt4.item<int>(truncateAndWrap) == -7,
            "Explicit-policy rank-zero integer construction mismatch.");
    const Tensor explicitlyTruncatedBFloat16 =
        Tensor::scalar(ScalarType::BFloat16, bfloat16RoundingBoundary, truncateBFloat16);
    require(tensorRaw(explicitlyTruncatedBFloat16) == 0x3f80,
            "Explicit-policy rank-zero BFloat16 construction did not truncate.");
}

TEST(ScalarCodecs, IntegerCodecPolicies) {
    const ScalarConversionOptions identityNearestEven{
        IntegerRounding::NearestEven,    IntegerOverflow::Identity,
        FloatingRounding::NearestEven,   FloatingSourcePrecision::Float32,
        FloatingOverflow::FormatDefault, E8M0Underflow::Nearest,
    };
    const ScalarConversionOptions saturateNearestEven{
        IntegerRounding::NearestEven,    IntegerOverflow::Saturate,
        FloatingRounding::NearestEven,   FloatingSourcePrecision::Float32,
        FloatingOverflow::FormatDefault, E8M0Underflow::Nearest,
    };
    const ScalarConversionOptions wrapNearestEven{
        IntegerRounding::NearestEven,    IntegerOverflow::ModuloWrap,
        FloatingRounding::NearestEven,   FloatingSourcePrecision::Float32,
        FloatingOverflow::FormatDefault, E8M0Underflow::Nearest,
    };

    const std::array<double, 4> sourceValues{127.5, 128.5, -128.5, -129.5};
    const Tensor source =
        Tensor::copyNativeValues<double>(Shape{sourceValues.size()}, sourceValues);
    const Tensor saturated = source.copyConvertedTo(ScalarType::Int8, saturateNearestEven);
    const Tensor wrapped = source.copyConvertedTo(ScalarType::Int8, wrapNearestEven);
    const std::array<int8_t, 4> saturatedExpected{127, 127, -128, -128};
    const std::array<int8_t, 4> wrappedExpected{-128, -128, -128, 126};
    for (size_t index = 0; index < sourceValues.size(); ++index) {
        require(saturated.loadAs<int8_t>({index}, truncateAndWrap) == saturatedExpected[index],
                "Tensor saturating conversion mismatch.");
        require(wrapped.loadAs<int8_t>({index}, truncateAndWrap) == wrappedExpected[index],
                "Tensor modulo-wrap conversion mismatch.");
    }
    require(source.loadAs<int8_t>({0}, saturateNearestEven) == 127 &&
                source.loadAs<int8_t>({0}, wrapNearestEven) == -128,
            "Tensor load conversion options were not applied.");

    Tensor nativeInteger(ScalarType::Int8, Shape{1});
    nativeInteger.storeFrom({0}, 128, saturateNearestEven);
    require(nativeInteger.loadAs<int8_t>({0}, truncateAndWrap) == 127,
            "Native integer store did not saturate.");
    nativeInteger.storeFrom({0}, 128, wrapNearestEven);
    require(nativeInteger.loadAs<int8_t>({0}, truncateAndWrap) == -128,
            "Native integer store did not modulo-wrap.");

    const std::array<int16_t, 1> overflowingValue{128};
    const Tensor saturatedFactory = Tensor::copyValuesWithConversion<int16_t>(
        ScalarType::Int8, Shape{1}, overflowingValue, saturateNearestEven);
    require(saturatedFactory.loadAs<int8_t>({0}, truncateAndWrap) == 127,
            "Tensor value factory did not apply conversion options.");

    Tensor packedInteger(ScalarType::Int4, Shape{4});
    packedInteger.storeFrom({0}, 9, saturateNearestEven);
    packedInteger.storeFrom({1}, -9, saturateNearestEven);
    packedInteger.storeFrom({2}, 8, wrapNearestEven);
    packedInteger.storeFrom({3}, -9, wrapNearestEven);
    require(packedInteger.loadAs<int32_t>({0}, truncateAndWrap) == 7 &&
                packedInteger.loadAs<int32_t>({1}, truncateAndWrap) == -8 &&
                packedInteger.loadAs<int32_t>({2}, truncateAndWrap) == -8 &&
                packedInteger.loadAs<int32_t>({3}, truncateAndWrap) == 7,
            "Packed integer policy conversion mismatch.");

    const Tensor zeroImaginary(std::complex<double>{3.5, 0.0});
    require(zeroImaginary.item<int32_t>(identityNearestEven) == 4,
            "Rank-zero tensor zero-imaginary conversion mismatch.");

    Tensor realTensor(ScalarType::Float32, Shape{1});
    realTensor.storeFrom({0}, std::complex<double>{1.25, 0.0}, identityNearestEven);
    require(realTensor.loadAs<float>({0}, truncateAndWrap) == 1.25f,
            "Zero-imaginary complex store mismatch.");

    Tensor floatingCodec(ScalarType::Float8E4M3, Shape{1});
    floatingCodec.storeFrom({0}, 1.0625f, wrapNearestEven);
    require(tensorRaw(floatingCodec) == 0x38,
            "Integer conversion options changed floating codec tie behavior.");
}
}  // namespace
