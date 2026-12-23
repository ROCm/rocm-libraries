// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

#include <roc/hostnumerics/tensor.hpp>

#include "test_support.hpp"

using roc::hostnumerics::test::require;
using roc::hostnumerics::test::requireError;
using roc::hostnumerics::test::truncateAndWrap;

namespace {
template <typename... Args>
concept CanCopyConvertedTo = requires(const roc::hostnumerics::Tensor& tensor, Args... args) {
    tensor.copyConvertedTo(args...);
};
}  // namespace

TEST(TensorCore, TensorConversions) {
    using namespace roc::hostnumerics;
    static_assert(!CanCopyConvertedTo<ScalarType>);
    static_assert(!CanCopyConvertedTo<ScalarType, Layout>);

    const std::array<float, 2> conversionSource{1.1f, -2.25f};
    const Tensor convertedBFloat16 = Tensor::copyNativeValues<float>(Shape{2}, conversionSource)
                                         .copyConvertedTo(ScalarType::BFloat16, truncateAndWrap);
    const Tensor convertedBack =
        convertedBFloat16.copyConvertedTo(ScalarType::Float32, truncateAndWrap);
    ASSERT_NEAR(convertedBack.loadAs<float>({0}, truncateAndWrap), 1.1015625f, 0.0f)
        << "Tensor conversion did not apply BFloat16 rounding.";
    ASSERT_NEAR(convertedBack.loadAs<float>({1}, truncateAndWrap), -2.25f, 0.0f)
        << "Tensor conversion changed an exactly representable value.";

    const std::array<float, 6> matrixConversionSource{1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
    const Tensor matrixSource =
        Tensor::copyNativeValues<float>(Shape{2, 3}, matrixConversionSource);
    const Layout columnMajorLayout(Shape{2, 3}, {1, 2}, 0);
    const Tensor columnMajorFloat16 =
        matrixSource.copyConvertedTo(ScalarType::Float16, columnMajorLayout, truncateAndWrap);
    require(columnMajorFloat16.layout() == columnMajorLayout,
            "Tensor conversion did not preserve the requested destination layout.");
    for (size_t row = 0; row < 2; ++row)
        for (size_t column = 0; column < 3; ++column)
            ASSERT_NEAR(columnMajorFloat16.loadAs<float>({row, column}, truncateAndWrap),
                        matrixSource.loadAs<float>({row, column}, truncateAndWrap), 0.0f)
                << "Tensor conversion changed a logical value in a new layout.";
    const Tensor roundTripMatrix = columnMajorFloat16.copyConvertedTo(
        ScalarType::Float32, Layout::contiguousLastDimensionFastest(matrixSource.shape()),
        truncateAndWrap);
    for (size_t row = 0; row < 2; ++row)
        for (size_t column = 0; column < 3; ++column)
            ASSERT_NEAR(roundTripMatrix.loadAs<float>({row, column}, truncateAndWrap),
                        matrixSource.loadAs<float>({row, column}, truncateAndWrap), 0.0f)
                << "Tensor conversion changed a value in the reverse relayout direction.";
    requireError(
        [&] {
            (void)matrixSource.copyConvertedTo(ScalarType::Float16, Layout(Shape{2, 3}, {0, 1}, 0),
                                               truncateAndWrap);
        },
        "Tensor conversion accepted overlapping destination elements.");

    Tensor rawBFloat16(ScalarType::BFloat16, Shape{2, 2});
    const std::array<std::byte, 8> sourceEncodings{
        std::byte{0xa1}, std::byte{0x7f}, std::byte{0xa2}, std::byte{0xff},
        std::byte{0x00}, std::byte{0x80}, std::byte{0x80}, std::byte{0x3f},
    };
    std::copy(sourceEncodings.begin(), sourceEncodings.end(),
              rawBFloat16.rawEncodedBackingStorage().begin());
    const Tensor relaidBFloat16 = rawBFloat16.copyConvertedTo(
        ScalarType::BFloat16, Layout(Shape{2, 2}, {1, 2}, 0), truncateAndWrap);
    const std::array<std::byte, 8> expectedRelaidEncodings{
        std::byte{0xa1}, std::byte{0x7f}, std::byte{0x00}, std::byte{0x80},
        std::byte{0xa2}, std::byte{0xff}, std::byte{0x80}, std::byte{0x3f},
    };
    require(std::equal(expectedRelaidEncodings.begin(), expectedRelaidEncodings.end(),
                       relaidBFloat16.rawEncodedBackingStorage().begin()),
            "Same-type Tensor relayout did not preserve exact logical encodings.");

    const Shape stridedShape{2, 3, 4};
    Tensor stridedSource(ScalarType::BFloat16, Layout(stridedShape, {20, -5, 1}, 10));
    for (size_t first = 0; first < stridedShape[0]; ++first)
        for (size_t second = 0; second < stridedShape[1]; ++second)
            for (size_t third = 0; third < stridedShape[2]; ++third)
                stridedSource.storeFrom({first, second, third},
                                        static_cast<float>(first * 100 + second * 10 + third),
                                        truncateAndWrap);
    const Tensor stridedConverted = stridedSource.copyConvertedTo(
        ScalarType::Float32, Layout(stridedShape, {-15, 5, 1}, 15), truncateAndWrap);
    for (size_t first = 0; first < stridedShape[0]; ++first)
        for (size_t second = 0; second < stridedShape[1]; ++second)
            for (size_t third = 0; third < stridedShape[2]; ++third)
                ASSERT_NEAR(stridedConverted.loadAs<float>({first, second, third}, truncateAndWrap),
                            static_cast<float>(first * 100 + second * 10 + third), 0.0f)
                    << "Tensor conversion changed an arbitrary strided-layout value.";

    const Shape bulkShape{513, 513};
    std::vector<float> bulkValues(bulkShape.elementCount());
    for (size_t index = 0; index < bulkValues.size(); ++index)
        bulkValues[index] = static_cast<float>(static_cast<int>(index % 17) - 8);
    const Tensor bulkFloat16 = Tensor::copyValuesWithConversion(
        ScalarType::Float16, bulkShape, std::span<const float>(bulkValues), truncateAndWrap);
    const Tensor bulkConverted = bulkFloat16.copyConvertedTo(
        ScalarType::Float32, Layout::contiguousFirstDimensionFastest(bulkShape), truncateAndWrap);
    for (size_t row : {size_t{0}, size_t{256}, size_t{512}})
        for (size_t column : {size_t{0}, size_t{257}, size_t{512}})
            ASSERT_NEAR(bulkConverted.loadAs<float>({row, column}, truncateAndWrap),
                        bulkFloat16.loadAs<float>({row, column}, truncateAndWrap), 0.0f)
                << "Bulk tiled Tensor conversion changed a logical value.";

    const Shape emptyShape{2, 0};
    const Tensor emptyConverted =
        Tensor(ScalarType::Float16, emptyShape)
            .copyConvertedTo(ScalarType::Float32,
                             Layout::contiguousFirstDimensionFastest(emptyShape), truncateAndWrap);
    require(emptyConverted.shape() == emptyShape && emptyConverted.elementCount() == 0 &&
                emptyConverted.rawEncodedBackingStorage().empty(),
            "Tensor conversion did not preserve an empty shape as a no-op.");

    const ScalarConversionOptions saturate{IntegerRounding::TowardZero, IntegerOverflow::Saturate};
    Tensor int4(ScalarType::Int4, Shape{5});
    auto int4View = int4;
    int4View.storeFrom({0}, -9, saturate);
    int4View.storeFrom({1}, -3, truncateAndWrap);
    int4View.storeFrom({2}, 0, truncateAndWrap);
    int4View.storeFrom({3}, 7, truncateAndWrap);
    int4View.storeFrom({4}, 9, saturate);
    require(int4.rawEncodedBackingStorage().size() == 3, "Int4 packed storage size mismatch.");
    require(int4.loadAs<int32_t>({0}, truncateAndWrap) == -8 &&
                int4.loadAs<int32_t>({1}, truncateAndWrap) == -3 &&
                int4.loadAs<int32_t>({3}, truncateAndWrap) == 7 &&
                int4.loadAs<int32_t>({4}, truncateAndWrap) == 7,
            "Int4 packed codec mismatch.");

    // The second and third Float6 elements cross byte boundaries.
    Tensor float6(ScalarType::Float6E3M2, Shape{4});
    float6.storeFrom({0}, -6.0f, truncateAndWrap);
    float6.storeFrom({1}, -1.0f, truncateAndWrap);
    float6.storeFrom({2}, 1.0f, truncateAndWrap);
    float6.storeFrom({3}, 6.0f, truncateAndWrap);
    require(float6.rawEncodedBackingStorage().size() == 3, "Float6 packed storage size mismatch.");
    require(float6.loadAs<float>({0}, truncateAndWrap) == -6.0f &&
                float6.loadAs<float>({1}, truncateAndWrap) == -1.0f &&
                float6.loadAs<float>({2}, truncateAndWrap) == 1.0f &&
                float6.loadAs<float>({3}, truncateAndWrap) == 6.0f,
            "Float6 cross-byte codec mismatch.");

    const Tensor swapped = float6.deepCopy();
    swapped.shareStorageWithLayout(Layout(Shape{2}, {1}, 1))
        .copyLogicalElementsFrom(float6.shareStorageWithLayout(Layout(Shape{2}, {-1}, 2)));
    const std::array expectedSwap{-6.0f, 1.0f, -1.0f, 6.0f};
    for (size_t i = 0; i < expectedSwap.size(); ++i)
        EXPECT_EQ(swapped.loadAs<float>({i}, truncateAndWrap), expectedSwap[i]);

    Tensor fp4(ScalarType::Float4E2M1, Shape{4});
    fp4.storeFrom({0}, -6.0f, truncateAndWrap);
    fp4.storeFrom({1}, -0.5f, truncateAndWrap);
    fp4.storeFrom({2}, 1.5f, truncateAndWrap);
    fp4.storeFrom({3}, 6.0f, truncateAndWrap);
    const Tensor fp4Copy = fp4.copyConvertedTo(ScalarType::Float4E2M1, truncateAndWrap);
    require(fp4Copy.rawEncodedBackingStorage().size() == fp4.rawEncodedBackingStorage().size() &&
                std::equal(fp4Copy.rawEncodedBackingStorage().begin(),
                           fp4Copy.rawEncodedBackingStorage().end(),
                           fp4.rawEncodedBackingStorage().begin()),
            "Same-type tensor conversion changed raw storage.");
    const Tensor fp4Float = fp4.copyConvertedTo(ScalarType::Float32, truncateAndWrap);
    ASSERT_NEAR(fp4Float.loadAs<float>({0}, truncateAndWrap), -6.0f, 0.0f)
        << "Packed tensor conversion minimum mismatch.";
    ASSERT_NEAR(fp4Float.loadAs<float>({2}, truncateAndWrap), 1.5f, 0.0f)
        << "Packed tensor conversion normal mismatch.";
    ASSERT_NEAR(fp4.loadAs<float>({0}, truncateAndWrap), -6.0f, 0.0f) << "FP4 minimum mismatch.";
    ASSERT_NEAR(fp4.loadAs<float>({1}, truncateAndWrap), -0.5f, 0.0f) << "FP4 subnormal mismatch.";
    ASSERT_NEAR(fp4.loadAs<float>({2}, truncateAndWrap), 1.5f, 0.0f) << "FP4 normal mismatch.";
    ASSERT_NEAR(fp4.loadAs<float>({3}, truncateAndWrap), 6.0f, 0.0f) << "FP4 maximum mismatch.";

    Tensor fp6(ScalarType::Float6E2M3, Shape{4});
    fp6.storeFrom({0}, -7.5f, truncateAndWrap);
    fp6.storeFrom({1}, -0.125f, truncateAndWrap);
    fp6.storeFrom({2}, 0.875f, truncateAndWrap);
    fp6.storeFrom({3}, 7.5f, truncateAndWrap);
    ASSERT_NEAR(fp6.loadAs<float>({0}, truncateAndWrap), -7.5f, 0.0f) << "FP6 minimum mismatch.";
    ASSERT_NEAR(fp6.loadAs<float>({3}, truncateAndWrap), 7.5f, 0.0f) << "FP6 maximum mismatch.";

    Tensor float16(ScalarType::Float16, Shape{2});
    float16.storeFrom({0}, 1.5f, truncateAndWrap);
    float16.storeFrom({1}, -0.25f, truncateAndWrap);
    ASSERT_NEAR(float16.loadAs<float>({0}, truncateAndWrap), 1.5f, 0.0f)
        << "Float16 codec mismatch.";
    ASSERT_NEAR(float16.loadAs<float>({1}, truncateAndWrap), -0.25f, 0.0f)
        << "Float16 codec mismatch.";

    Tensor bfloat16(ScalarType::BFloat16, Shape{1});
    bfloat16.storeFrom({0}, 1.25f, truncateAndWrap);
    ASSERT_NEAR(bfloat16.loadAs<float>({0}, truncateAndWrap), 1.25f, 0.01f)
        << "BFloat16 codec mismatch.";

    Tensor complex(ScalarType::ComplexFloat32, Shape{1});
    complex.storeFrom({0}, std::complex<float>(2.0f, -3.0f), truncateAndWrap);
    require(complex.loadAs<std::complex<float>>({0}, truncateAndWrap) ==
                std::complex<float>(2.0f, -3.0f),
            "Complex codec mismatch.");

    Tensor float8(ScalarType::Float8E4M3, Shape{1});
    float8.storeFrom({0}, 1.25f, truncateAndWrap);
    ASSERT_NEAR(float8.loadAs<float>({0}, truncateAndWrap), 1.25f, 0.0f)
        << "Float8 codec mismatch.";
}

TEST(TensorCore, ConversionRejectsInvalidDestinationType) {
    using namespace roc::hostnumerics;
    const Tensor source(1.0f);
    EXPECT_THROW(source.copyConvertedTo(ScalarType::Count, truncateAndWrap), std::runtime_error);
}

TEST(TensorCore, ConversionChecksIntegerValueDomain) {
    using namespace roc::hostnumerics;
    const ScalarConversionOptions saturate{IntegerRounding::TowardZero, IntegerOverflow::Saturate};
    const ScalarConversionOptions identity{IntegerRounding::NearestEven, IntegerOverflow::Identity};
    const Tensor nan(std::numeric_limits<float>::quiet_NaN());
    EXPECT_THROW(nan.copyConvertedTo(ScalarType::Int32, saturate), std::runtime_error);
    EXPECT_THROW(nan.copyConvertedTo(ScalarType::Int4, saturate), std::runtime_error);

    const Tensor infinity(std::numeric_limits<double>::infinity());
    EXPECT_THROW(infinity.copyConvertedTo(ScalarType::Int32, truncateAndWrap), std::runtime_error);
    EXPECT_EQ(infinity.copyConvertedTo(ScalarType::Int32, saturate).item<int32_t>(saturate),
              std::numeric_limits<int32_t>::max());

    // NearestEven rounds 7.5 out of range and 7.25 into range for signed Int4.
    EXPECT_THROW(Tensor(7.5).copyConvertedTo(ScalarType::Int4, identity), std::runtime_error);
    EXPECT_EQ(Tensor(7.25).copyConvertedTo(ScalarType::Int4, identity).item<int>(identity), 7);
    EXPECT_THROW(Tensor(int32_t{-1}).copyConvertedTo(ScalarType::UInt8, identity),
                 std::runtime_error);
}

TEST(TensorCore, ConversionChecksComplexAndFloat32Values) {
    using namespace roc::hostnumerics;
    const Tensor complex(std::complex<double>{2.0, -3.0});
    EXPECT_THROW(complex.copyConvertedTo(ScalarType::Float32, truncateAndWrap), std::runtime_error);
    EXPECT_EQ(complex.copyConvertedTo(ScalarType::ComplexFloat32, truncateAndWrap)
                  .item<std::complex<float>>(truncateAndWrap),
              (std::complex<float>{2.0f, -3.0f}));
    EXPECT_EQ(Tensor(std::complex<double>{2.0, -0.0})
                  .copyConvertedTo(ScalarType::Float32, truncateAndWrap)
                  .item<float>(truncateAndWrap),
              2.0f);

    const double tooLarge = std::numeric_limits<double>::max();
    EXPECT_THROW(Tensor(tooLarge).copyConvertedTo(ScalarType::Float32, truncateAndWrap),
                 std::runtime_error);
    EXPECT_THROW(Tensor(tooLarge).copyConvertedTo(ScalarType::ComplexFloat32, truncateAndWrap),
                 std::runtime_error);
    EXPECT_THROW(Tensor(std::complex<double>{2.0, tooLarge})
                     .copyConvertedTo(ScalarType::ComplexFloat32, truncateAndWrap),
                 std::runtime_error);
}
TEST(TensorCore, TensorWritesCheckTheConversionValueDomain) {
    using namespace roc::hostnumerics;
    const ScalarConversionOptions saturate{IntegerRounding::TowardZero, IntegerOverflow::Saturate};
    const auto nan = std::numeric_limits<float>::quiet_NaN();
    const std::array<float, 2> samples{3.0f, nan};
    EXPECT_THROW(
        Tensor::copyValuesWithConversion<float>(ScalarType::Int32, Shape{2}, samples, saturate),
        std::runtime_error);
    EXPECT_THROW(Tensor::scalar(ScalarType::Int32, nan, saturate), std::runtime_error);

    const Tensor destination(ScalarType::Float32, Shape{1});
    destination.storeFrom({0}, 7.0f, saturate);
    EXPECT_THROW(destination.storeFrom({0}, std::complex<float>{2.0f, -3.0f}, saturate),
                 std::runtime_error);
    EXPECT_EQ(destination.loadAs<float>({0}, saturate), 7.0f);
}
