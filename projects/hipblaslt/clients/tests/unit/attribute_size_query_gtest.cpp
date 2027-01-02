// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// A size query (sizeInBytes 0) to hipblasLtMatmulPreferenceGetAttribute,
// hipblasLtMatrixLayoutGetAttribute or hipblasLtEmulationDescGetAttribute succeeds on a freshly
// created object, reports every attribute's size in sizeWritten, and leaves buf alone. The
// preference and layout setters accept only that size. See README.md in this directory for the
// HostUnit/smoke_ naming and the X-macro tripwire.

#include <gtest/gtest.h>
#include <hipblaslt/hipblaslt.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

namespace
{
    // One list per getter, naming every attribute exactly once with its storage type. Each list
    // is expanded into the size table the tests iterate and into a tripwire switch below, so a
    // new attribute fails to compile until its size query is tested here.
#define HIPBLASLT_TEST_PREF_ATTRIBUTES(X)                               \
    X(HIPBLASLT_MATMUL_PREF_SEARCH_MODE, uint32_t)                      \
    X(HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, uint64_t)              \
    X(HIPBLASLT_MATMUL_PREF_SM_COUNT_TARGET, int32_t)                   \
    X(HIPBLASLT_MATMUL_PREF_GROUPED_DESC_D_AVERAGE_ROWS, int64_t)       \
    X(HIPBLASLT_MATMUL_PREF_GROUPED_DESC_D_AVERAGE_COLS, int64_t)       \
    X(HIPBLASLT_MATMUL_PREF_GROUPED_AVERAGE_REDUCTION_DIM, int64_t)     \
    X(HIPBLASLT_MATMUL_PREF_GROUPED_DESC_D_MAX_ROWS_EXT, int64_t)       \
    X(HIPBLASLT_MATMUL_PREF_GROUPED_DESC_D_MAX_COLS_EXT, int64_t)       \
    X(HIPBLASLT_MATMUL_PREF_GROUPED_DESC_D_MAX_TOTAL_ROWS_EXT, int64_t) \
    X(HIPBLASLT_MATMUL_PREF_GROUPED_DESC_D_MAX_TOTAL_COLS_EXT, int64_t)

#define HIPBLASLT_TEST_LAYOUT_ATTRIBUTES(X)                                   \
    X(HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT, int32_t)                           \
    X(HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, int64_t)                  \
    X(HIPBLASLT_MATRIX_LAYOUT_TYPE, uint32_t)                                 \
    X(HIPBLASLT_MATRIX_LAYOUT_ORDER, int32_t)                                 \
    X(HIPBLASLT_MATRIX_LAYOUT_ROWS, uint64_t)                                 \
    X(HIPBLASLT_MATRIX_LAYOUT_COLS, uint64_t)                                 \
    X(HIPBLASLT_MATRIX_LAYOUT_LD, int64_t)                                    \
    X(HIPBLASLT_MATRIX_LAYOUT_BATCH_MODE, int32_t)                            \
    X(HIPBLASLT_MATRIX_LAYOUT_OFFSET, int64_t)                                \
    X(HIPBLASLT_GROUPED_MATRIX_LAYOUT_ROWS_ARRAY, const void*)                \
    X(HIPBLASLT_GROUPED_MATRIX_LAYOUT_COLS_ARRAY, const void*)                \
    X(HIPBLASLT_GROUPED_MATRIX_LAYOUT_LD_ARRAY, const void*)                  \
    X(HIPBLASLT_GROUPED_MATRIX_LAYOUT_ROWS_COLS_ARRAY_INTEGER_WIDTH, int32_t) \
    X(HIPBLASLT_GROUPED_MATRIX_LAYOUT_LD_ARRAY_INTEGER_WIDTH, int32_t)

#define HIPBLASLT_TEST_EMULATION_ATTRIBUTES(X)                             \
    X(HIPBLASLT_EMULATION_DESC_STRATEGY, int32_t)                          \
    X(HIPBLASLT_EMULATION_DESC_SPECIAL_VALUES_SUPPORT, int32_t)            \
    X(HIPBLASLT_EMULATION_DESC_FIXEDPOINT_MANTISSA_CONTROL, int32_t)       \
    X(HIPBLASLT_EMULATION_DESC_FIXEDPOINT_MAX_MANTISSA_BIT_COUNT, int32_t) \
    X(HIPBLASLT_EMULATION_DESC_FIXEDPOINT_MANTISSA_BIT_OFFSET, int32_t)    \
    X(HIPBLASLT_EMULATION_DESC_FIXEDPOINT_MANTISSA_BIT_COUNT_POINTER, int32_t*)

    // Each switch has no `default:` arm, and -Wswitch is an error for the block, so an unlisted
    // enumerator is reported as "enumeration value 'foo' not handled in switch".
#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic error "-Wswitch"
#elif defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic error "-Wswitch"
#endif

    [[maybe_unused]] void assert_pref_attributes_listed(hipblasLtMatmulPreferenceAttributes_t value)
    {
        switch(value)
        {
#define X(attr, type) case attr:
            HIPBLASLT_TEST_PREF_ATTRIBUTES(X)
#undef X
        case HIPBLASLT_MATMUL_PREF_MAX:
            break;
        }
    }

    [[maybe_unused]] void assert_layout_attributes_listed(hipblasLtMatrixLayoutAttribute_t value)
    {
        switch(value)
        {
#define X(attr, type) case attr:
            HIPBLASLT_TEST_LAYOUT_ATTRIBUTES(X)
#undef X
            break;
        }
    }

    [[maybe_unused]] void
        assert_emulation_attributes_listed(hipblasLtEmulationDescAttributes_t value)
    {
        switch(value)
        {
#define X(attr, type) case attr:
            HIPBLASLT_TEST_EMULATION_ATTRIBUTES(X)
#undef X
            break;
        }
    }

#if defined(__clang__)
#pragma clang diagnostic pop
#elif defined(__GNUC__)
#pragma GCC diagnostic pop
#endif

    template <typename Attr>
    struct SizeCase
    {
        Attr        attr;
        const char* name;
        size_t      size;
    };

#define X(attr, type) {attr, #attr, sizeof(type)},
    const std::vector<SizeCase<hipblasLtMatmulPreferenceAttributes_t>> kPrefSizes
        = {HIPBLASLT_TEST_PREF_ATTRIBUTES(X)};
    const std::vector<SizeCase<hipblasLtMatrixLayoutAttribute_t>> kLayoutSizes
        = {HIPBLASLT_TEST_LAYOUT_ATTRIBUTES(X)};
    const std::vector<SizeCase<hipblasLtEmulationDescAttributes_t>> kEmulationSizes
        = {HIPBLASLT_TEST_EMULATION_ATTRIBUTES(X)};
#undef X

    template <typename Attr>
    using Getter = std::function<hipblasStatus_t(Attr, void*, size_t, size_t*)>;

    template <typename Attr>
    void expectSizeQueries(const std::vector<SizeCase<Attr>>& cases, const Getter<Attr>& get)
    {
        for(const auto& c : cases)
        {
            SCOPED_TRACE(c.name);

            // A non-NULL buf comes first, so a getter that writes to it fails here rather than
            // crashing on the NULL buf below.
            // Aligned because the getters store through typed pointers.
            alignas(std::max_align_t) std::array<uint8_t, 16> buf;
            buf.fill(0xA5);
            const auto untouched   = buf;
            size_t     sizeWritten = 0;
            EXPECT_EQ(get(c.attr, buf.data(), 0, &sizeWritten), HIPBLAS_STATUS_SUCCESS);
            EXPECT_EQ(sizeWritten, c.size);
            EXPECT_EQ(buf, untouched);
            if(buf != untouched)
                continue;

            sizeWritten = 0;
            ASSERT_EQ(get(c.attr, nullptr, 0, &sizeWritten), HIPBLAS_STATUS_SUCCESS);
            ASSERT_EQ(sizeWritten, c.size);

            EXPECT_EQ(get(c.attr, nullptr, 0, nullptr), HIPBLAS_STATUS_INVALID_VALUE);

            // A buffer of the reported size reads the value.
            const size_t queriedSize = sizeWritten;
            sizeWritten = 0;
            EXPECT_EQ(get(c.attr, buf.data(), queriedSize, &sizeWritten), HIPBLAS_STATUS_SUCCESS);
            EXPECT_EQ(sizeWritten, c.size);
        }
    }

    template <typename Attr>
    using Setter = std::function<hipblasStatus_t(Attr, const void*, size_t)>;

    // Each attribute is set to the value it already has. That value is valid, so only the size
    // can be the reason for a rejection.
    template <typename Attr>
    void expectOnlyExactSizes(const std::vector<SizeCase<Attr>>& cases,
                              const Getter<Attr>&                get,
                              const Setter<Attr>&                set)
    {
        for(const auto& c : cases)
        {
            SCOPED_TRACE(c.name);
            alignas(std::max_align_t) std::array<uint8_t, 16> buf{};
            ASSERT_LE(2 * c.size, buf.size());
            ASSERT_EQ(get(c.attr, buf.data(), c.size, nullptr), HIPBLAS_STATUS_SUCCESS);

            EXPECT_EQ(set(c.attr, buf.data(), c.size), HIPBLAS_STATUS_SUCCESS);
            for(size_t wrongSize : {c.size - 1, c.size + 1, 2 * c.size})
                EXPECT_EQ(set(c.attr, buf.data(), wrongSize), HIPBLAS_STATUS_INVALID_VALUE)
                    << "sizeInBytes " << wrongSize;
        }
    }

    template <typename T>
    void expectEmulationRoundTrip(hipblasLtEmulationDesc_t           desc,
                                  hipblasLtEmulationDescAttributes_t attr,
                                  T                                  expected)
    {
        ASSERT_EQ(hipblasLtEmulationDescSetAttribute(desc, attr, &expected, sizeof(T)),
                  HIPBLAS_STATUS_SUCCESS);
        size_t queriedSize = 0;
        ASSERT_EQ(hipblasLtEmulationDescGetAttribute(desc, attr, nullptr, 0, &queriedSize),
                  HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(queriedSize, sizeof(T));

        T      value{};
        size_t sizeWritten = 0;
        EXPECT_EQ(hipblasLtEmulationDescGetAttribute(desc, attr, &value, queriedSize, &sizeWritten),
                  HIPBLAS_STATUS_SUCCESS);
        EXPECT_EQ(sizeWritten, queriedSize);
        EXPECT_EQ(value, expected);
    }

    TEST(HostUnitAttributeSizeQuery, smoke_PreferenceReportsEverySize)
    {
        hipblasLtMatmulPreference_t pref = nullptr;
        ASSERT_EQ(hipblasLtMatmulPreferenceCreate(&pref), HIPBLAS_STATUS_SUCCESS);
        expectSizeQueries<hipblasLtMatmulPreferenceAttributes_t>(
            kPrefSizes, [&](auto attr, void* buf, size_t size, size_t* written) {
                return hipblasLtMatmulPreferenceGetAttribute(pref, attr, buf, size, written);
            });
        EXPECT_EQ(hipblasLtMatmulPreferenceDestroy(pref), HIPBLAS_STATUS_SUCCESS);
    }

    TEST(HostUnitAttributeSizeQuery, smoke_MatrixLayoutReportsEverySize)
    {
        hipblasLtMatrixLayout_t layout = nullptr;
        ASSERT_EQ(hipblasLtMatrixLayoutCreate(&layout, HIP_R_16F, 8, 8, 8), HIPBLAS_STATUS_SUCCESS);
        expectSizeQueries<hipblasLtMatrixLayoutAttribute_t>(
            kLayoutSizes, [&](auto attr, void* buf, size_t size, size_t* written) {
                return hipblasLtMatrixLayoutGetAttribute(layout, attr, buf, size, written);
            });
        EXPECT_EQ(hipblasLtMatrixLayoutDestroy(layout), HIPBLAS_STATUS_SUCCESS);
    }

    TEST(HostUnitAttributeSizeQuery, smoke_GroupedMatrixLayoutReportsEverySize)
    {
        hipblasLtMatrixLayout_t layout = nullptr;
        ASSERT_EQ(
            hipblasLtGroupedMatrixLayoutCreate(&layout, HIP_R_16F, 4, nullptr, nullptr, nullptr),
            HIPBLAS_STATUS_SUCCESS);
        expectSizeQueries<hipblasLtMatrixLayoutAttribute_t>(
            kLayoutSizes, [&](auto attr, void* buf, size_t size, size_t* written) {
                return hipblasLtMatrixLayoutGetAttribute(layout, attr, buf, size, written);
            });
        EXPECT_EQ(hipblasLtMatrixLayoutDestroy(layout), HIPBLAS_STATUS_SUCCESS);
    }

    TEST(HostUnitAttributeSizeQuery, smoke_EmulationDescReportsEverySize)
    {
        hipblasLtEmulationDesc_t desc = nullptr;
        ASSERT_EQ(hipblasLtEmulationDescCreate(&desc), HIPBLAS_STATUS_SUCCESS);
        expectSizeQueries<hipblasLtEmulationDescAttributes_t>(
            kEmulationSizes, [&](auto attr, void* buf, size_t size, size_t* written) {
                return hipblasLtEmulationDescGetAttribute(desc, attr, buf, size, written);
            });
        expectEmulationRoundTrip(desc, HIPBLASLT_EMULATION_DESC_STRATEGY, int32_t{1});
        // The descriptor stores this pointer as-is and does not dereference it.
        int32_t mantissaBits = 8;
        expectEmulationRoundTrip(
            desc, HIPBLASLT_EMULATION_DESC_FIXEDPOINT_MANTISSA_BIT_COUNT_POINTER, &mantissaBits);
        EXPECT_EQ(hipblasLtEmulationDescDestroy(desc), HIPBLAS_STATUS_SUCCESS);
    }

    TEST(HostUnitAttributeSetSize, smoke_PreferenceAcceptsOnlyExactSizes)
    {
        hipblasLtMatmulPreference_t pref = nullptr;
        ASSERT_EQ(hipblasLtMatmulPreferenceCreate(&pref), HIPBLAS_STATUS_SUCCESS);
        expectOnlyExactSizes<hipblasLtMatmulPreferenceAttributes_t>(
            kPrefSizes,
            [&](auto attr, void* buf, size_t size, size_t* written) {
                return hipblasLtMatmulPreferenceGetAttribute(pref, attr, buf, size, written);
            },
            [&](auto attr, const void* buf, size_t size) {
                return hipblasLtMatmulPreferenceSetAttribute(pref, attr, buf, size);
            });
        EXPECT_EQ(hipblasLtMatmulPreferenceDestroy(pref), HIPBLAS_STATUS_SUCCESS);
    }

    // A grouped layout, because the grouped attributes can be set on no other.
    TEST(HostUnitAttributeSetSize, smoke_MatrixLayoutAcceptsOnlyExactSizes)
    {
        hipblasLtMatrixLayout_t layout = nullptr;
        ASSERT_EQ(
            hipblasLtGroupedMatrixLayoutCreate(&layout, HIP_R_16F, 4, nullptr, nullptr, nullptr),
            HIPBLAS_STATUS_SUCCESS);
        expectOnlyExactSizes<hipblasLtMatrixLayoutAttribute_t>(
            kLayoutSizes,
            [&](auto attr, void* buf, size_t size, size_t* written) {
                return hipblasLtMatrixLayoutGetAttribute(layout, attr, buf, size, written);
            },
            [&](auto attr, const void* buf, size_t size) {
                return hipblasLtMatrixLayoutSetAttribute(layout, attr, buf, size);
            });
        EXPECT_EQ(hipblasLtMatrixLayoutDestroy(layout), HIPBLAS_STATUS_SUCCESS);
    }

    // The values one past each enum's last attribute stay inside the enum's range of values.
    TEST(HostUnitAttributeSizeQuery, smoke_UnknownAttributeFails)
    {
        constexpr size_t sentinel    = 123;
        size_t           sizeWritten = sentinel;

        hipblasLtMatmulPreference_t pref = nullptr;
        ASSERT_EQ(hipblasLtMatmulPreferenceCreate(&pref), HIPBLAS_STATUS_SUCCESS);
        EXPECT_EQ(hipblasLtMatmulPreferenceGetAttribute(
                      pref, HIPBLASLT_MATMUL_PREF_MAX, nullptr, 0, &sizeWritten),
                  HIPBLAS_STATUS_INVALID_VALUE);
        EXPECT_EQ(sizeWritten, sentinel);
        EXPECT_EQ(hipblasLtMatmulPreferenceDestroy(pref), HIPBLAS_STATUS_SUCCESS);

        hipblasLtMatrixLayout_t layout = nullptr;
        ASSERT_EQ(hipblasLtMatrixLayoutCreate(&layout, HIP_R_16F, 8, 8, 8), HIPBLAS_STATUS_SUCCESS);
        const auto unknownLayoutAttr = static_cast<hipblasLtMatrixLayoutAttribute_t>(
            HIPBLASLT_GROUPED_MATRIX_LAYOUT_LD_ARRAY_INTEGER_WIDTH + 1);
        sizeWritten = sentinel;
        EXPECT_EQ(
            hipblasLtMatrixLayoutGetAttribute(layout, unknownLayoutAttr, nullptr, 0, &sizeWritten),
            HIPBLAS_STATUS_INVALID_VALUE);
        EXPECT_EQ(sizeWritten, sentinel);
        EXPECT_EQ(hipblasLtMatrixLayoutDestroy(layout), HIPBLAS_STATUS_SUCCESS);

        hipblasLtEmulationDesc_t desc = nullptr;
        ASSERT_EQ(hipblasLtEmulationDescCreate(&desc), HIPBLAS_STATUS_SUCCESS);
        const auto unknownEmulationAttr = static_cast<hipblasLtEmulationDescAttributes_t>(
            HIPBLASLT_EMULATION_DESC_FIXEDPOINT_MANTISSA_BIT_COUNT_POINTER + 1);
        sizeWritten = sentinel;
        EXPECT_EQ(hipblasLtEmulationDescGetAttribute(
                      desc, unknownEmulationAttr, nullptr, 0, &sizeWritten),
                  HIPBLAS_STATUS_INVALID_VALUE);
        EXPECT_EQ(sizeWritten, sentinel);

        // Nonzero reads retain the existing size write even for an unknown attribute.
        int32_t value = -1;
        EXPECT_EQ(hipblasLtEmulationDescGetAttribute(
                      desc, unknownEmulationAttr, &value, sizeof(value), &sizeWritten),
                  HIPBLAS_STATUS_INVALID_VALUE);
        EXPECT_EQ(sizeWritten, sizeof(value));
        EXPECT_EQ(value, -1);
        EXPECT_EQ(hipblasLtEmulationDescDestroy(desc), HIPBLAS_STATUS_SUCCESS);
    }
} // namespace
