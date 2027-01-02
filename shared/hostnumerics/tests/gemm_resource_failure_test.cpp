// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include <cstdlib>
#include <limits>
#include <new>
#include <optional>
#include <vector>

#include "../src/detail/gemm_invocation.hpp"
#include "../src/detail/layout_analysis.hpp"
#include "test_support.hpp"

namespace {
// This executable owns the allocation override; other test executables retain
// their normal allocator. Arm only after the complete invocation exists.
thread_local std::optional<std::size_t> failAllocationAtLeast;

template <typename Function>
void withAllocationFailure(Function&& function, std::size_t minimumBytes = 0) {
    struct Reset {
        ~Reset() {
            failAllocationAtLeast.reset();
        }
    } reset;
    failAllocationAtLeast = minimumBytes;
    function();
}
}  // namespace

void* operator new(std::size_t size) {
    if (failAllocationAtLeast && size >= *failAllocationAtLeast) {
        failAllocationAtLeast.reset();
        throw std::bad_alloc();
    }
    if (void* memory = std::malloc(size == 0 ? 1 : size)) return memory;
    throw std::bad_alloc();
}

void operator delete(void* memory) noexcept {
    std::free(memory);
}

void operator delete(void* memory, std::size_t) noexcept {
    std::free(memory);
}

void* operator new(std::size_t size, const std::nothrow_t&) noexcept {
    try {
        return ::operator new(size);
    } catch (...) {
        return nullptr;
    }
}

void operator delete(void* memory, const std::nothrow_t&) noexcept {
    std::free(memory);
}

TEST(GemmResourceFailure, BoundDenseSupportQueriesDoNotAllocate) {
    using namespace roc::hostnumerics;
    const detail::GemmInvocation request(
        Tensor(ScalarType::Float32, Shape{2, 2}), Tensor(ScalarType::Float32, Shape{2, 2}),
        Tensor(ScalarType::Float32, Shape{2, 2}), MatmulOptions{ScalarType::Float32},
        IndexRange::all(4), Permutation::identity(2));
    withAllocationFailure([&] {
        EXPECT_TRUE(detail::queryGemmSupport(request, GemmBackend::Blocked));
#ifdef HOSTNUMERICS_TEST_BLAS
        EXPECT_TRUE(detail::queryBlasGemmSupport(request, GemmBackend::Blas));
#endif
    });
}

TEST(GemmResourceFailure, ValidationFailurePropagatesInsteadOfBecomingUnsupported) {
    using namespace roc::hostnumerics;
    // The K mismatch needs a diagnostic. A failure to construct it must reach the caller.
    const detail::GemmInvocation request(
        Tensor(ScalarType::Float32, Shape{2, 3}), Tensor(ScalarType::Float32, Shape{2, 2}),
        Tensor(ScalarType::Float32, Shape{2, 2}), MatmulOptions{ScalarType::Float32},
        IndexRange::all(4), Permutation::identity(2));
    EXPECT_FALSE(detail::queryGemmSupport(request, GemmBackend::Blocked));
    EXPECT_THROW(withAllocationFailure(
                     [&] { (void)detail::queryGemmSupport(request, GemmBackend::Blocked); }),
                 std::bad_alloc);
    EXPECT_THROW(
        withAllocationFailure([&] { (void)detail::executeGemm(request, GemmBackend::Blocked); }),
        std::bad_alloc);
#ifdef HOSTNUMERICS_TEST_BLAS
    EXPECT_THROW(withAllocationFailure(
                     [&] { (void)detail::queryBlasGemmSupport(request, GemmBackend::Blas); }),
                 std::bad_alloc);
    EXPECT_THROW(withAllocationFailure(
                     [&] { (void)detail::executeBlasGemm(request, GemmBackend::Automatic); }),
                 std::bad_alloc);
#endif
}

#ifdef HOSTNUMERICS_TEST_BLAS
TEST(GemmResourceFailure, ConvertingOneOperandNeedsNoOutputBuffer) {
    using namespace roc::hostnumerics;
    const Tensor a(ScalarType::Float16, Shape{256, 32});
    const Tensor b(ScalarType::Float32, Shape{32, 256});
    const Tensor d(ScalarType::Float32, Layout({256, 256}, {1, 260}, 2));
    a.storeFrom({0, 0}, 2.0f, test::truncateAndWrap);
    b.storeFrom({0, 0}, 3.0f, test::truncateAndWrap);
    d.storeFrom({0, 0}, -1.0f, test::truncateAndWrap);
    const detail::GemmInvocation request(a, b, d, MatmulOptions{ScalarType::Float32},
                                         IndexRange::all(d.elementCount()),
                                         Permutation::identity(2));
    auto run = [&] { return detail::executeBlasGemm(request, GemmBackend::Automatic); };
    EXPECT_THROW(withAllocationFailure(run, a.elementCount() * sizeof(float)), std::bad_alloc);
    EXPECT_EQ(d.loadAs<float>({0, 0}, test::truncateAndWrap), -1.0f);

    withAllocationFailure([&] { EXPECT_EQ(run().backendUsed, GemmBackend::Blas); },
                          d.elementCount() * sizeof(float));
    EXPECT_EQ(d.loadAs<float>({0, 0}, test::truncateAndWrap), 6.0f);
}
#endif

TEST(GemmResourceFailure, DistinctOffsetsIgnoreAnyNumberOfSingletonAxes) {
    using namespace roc::hostnumerics;
    constexpr size_t bits = std::numeric_limits<size_t>::digits;
    std::vector<size_t> extents(2 * bits, 1);
    std::vector<ptrdiff_t> strides(extents.size());
    for (size_t axis = 0; axis < bits - 1; ++axis) {
        extents[2 * axis] = 2;
        strides[2 * axis] = ptrdiff_t{1} << (bits - 2 - axis);
    }
    const Layout unique(Shape(extents), strides, 0);
    strides[0] = 1;
    const Layout duplicate(Shape(extents), strides, 0);
    withAllocationFailure([&] {
        EXPECT_TRUE(detail::hasProvablyDistinctElementOffsets(unique));
        EXPECT_FALSE(detail::hasProvablyDistinctElementOffsets(duplicate));
    });
}

TEST(GemmResourceFailure, CheckedGeometryDoesNotAllocateButOwningFactoriesCan) {
    using namespace roc::hostnumerics;
    const Shape shape{2, 3};
    const Layout layout(shape, {3, 1}, 0);
    const std::array<size_t, 2> order{0, 1};
    const std::array<size_t, 2> valid{1, 2}, invalid{2, 0};
    withAllocationFailure([&] {
        const auto offset = layout.elementOffset(valid);
        const auto failure = layout.elementOffset(invalid);
        const auto bytes = detail::getStorageBytesForLayout(ScalarType::Float32, layout);
        const bool noAllocation = failAllocationAtLeast.has_value();
        failAllocationAtLeast.reset();
        ASSERT_TRUE(offset);
        EXPECT_EQ(*offset, 5);
        ASSERT_FALSE(failure);
        EXPECT_EQ(failure.error().error, detail::LayoutError::CoordinateOutOfRange);
        ASSERT_TRUE(bytes);
        EXPECT_EQ(*bytes, 24);
        EXPECT_TRUE(noAllocation);
    });
    EXPECT_THROW(withAllocationFailure(
                     [&] { (void)Layout::getContiguousLayout(shape, Permutation(order)); }),
                 std::bad_alloc);
}
