// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// Every attribute hipblasLtMatmulDescSetAttribute accepts reads back through
// hipblasLtMatmulDescGetAttribute with the value that was set, and is accepted only with
// the size of its storage.

#include <gtest/gtest.h>
#include <hipblaslt/hipblaslt.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <utility>
#include <vector>

namespace
{
    struct AttributeCase
    {
        hipblasLtMatmulDescAttributes_t attr;
        const char*                     name;
        // The bytes to set. Their count is the attribute's storage size.
        std::vector<uint8_t> value;
    };

    template <typename T>
    std::vector<uint8_t> bytesOf(T v)
    {
        std::vector<uint8_t> out(sizeof(T));
        std::memcpy(out.data(), &v, sizeof(T));
        return out;
    }

    // The descriptor only stores pointers, so distinct fake addresses catch a getter that
    // reads another attribute's field.
    std::vector<uint8_t> fakePointer(uintptr_t address)
    {
        return bytesOf(reinterpret_cast<const void*>(address));
    }

    AttributeCase
        makeCase(hipblasLtMatmulDescAttributes_t attr, const char* name, std::vector<uint8_t> value)
    {
        return AttributeCase{attr, name, std::move(value)};
    }

#define ATTRIBUTE_CASE(attr, value) makeCase(attr, #attr, value)

    // Values differ from the defaults where the setter allows it.
    std::vector<AttributeCase> settableAttributes()
    {
        return {
            ATTRIBUTE_CASE(HIPBLASLT_MATMUL_DESC_TRANSA, bytesOf<int32_t>(HIPBLAS_OP_T)),
            ATTRIBUTE_CASE(HIPBLASLT_MATMUL_DESC_TRANSB, bytesOf<int32_t>(HIPBLAS_OP_C)),
            ATTRIBUTE_CASE(HIPBLASLT_MATMUL_DESC_EPILOGUE,
                           bytesOf<int32_t>(HIPBLASLT_EPILOGUE_RELU_AUX)),
            ATTRIBUTE_CASE(HIPBLASLT_MATMUL_DESC_BIAS_POINTER, fakePointer(0x1000)),
            ATTRIBUTE_CASE(HIPBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, bytesOf<int32_t>(HIP_R_16BF)),
            ATTRIBUTE_CASE(HIPBLASLT_MATMUL_DESC_A_SCALE_POINTER, fakePointer(0x2000)),
            ATTRIBUTE_CASE(HIPBLASLT_MATMUL_DESC_B_SCALE_POINTER, fakePointer(0x3000)),
            ATTRIBUTE_CASE(HIPBLASLT_MATMUL_DESC_C_SCALE_POINTER, fakePointer(0x4000)),
            ATTRIBUTE_CASE(HIPBLASLT_MATMUL_DESC_D_SCALE_POINTER, fakePointer(0x5000)),
            // A non-NULL aux scale is refused with NOT_SUPPORTED, so only NULL can be set.
            ATTRIBUTE_CASE(HIPBLASLT_MATMUL_DESC_EPILOGUE_AUX_SCALE_POINTER, fakePointer(0)),
            ATTRIBUTE_CASE(HIPBLASLT_MATMUL_DESC_EPILOGUE_AUX_POINTER, fakePointer(0x6000)),
            ATTRIBUTE_CASE(HIPBLASLT_MATMUL_DESC_EPILOGUE_AUX_LD, bytesOf<int64_t>(64)),
            ATTRIBUTE_CASE(HIPBLASLT_MATMUL_DESC_EPILOGUE_AUX_BATCH_STRIDE,
                           bytesOf<int64_t>(int64_t{1} << 33)),
            ATTRIBUTE_CASE(HIPBLASLT_MATMUL_DESC_POINTER_MODE,
                           bytesOf<int32_t>(HIPBLASLT_POINTER_MODE_DEVICE)),
            ATTRIBUTE_CASE(HIPBLASLT_MATMUL_DESC_AMAX_D_POINTER, fakePointer(0x7000)),
            ATTRIBUTE_CASE(HIPBLASLT_MATMUL_DESC_EPILOGUE_AUX_DATA_TYPE,
                           bytesOf<int32_t>(HIP_R_16F)),
            ATTRIBUTE_CASE(HIPBLASLT_MATMUL_DESC_BIAS_BATCH_STRIDE, bytesOf<int32_t>(128)),
            ATTRIBUTE_CASE(HIPBLASLT_MATMUL_DESC_FAST_ACCUM, bytesOf<int8_t>(0)),
            ATTRIBUTE_CASE(HIPBLASLT_MATMUL_DESC_A_SCALE_MODE,
                           bytesOf<uint32_t>(HIPBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0)),
            ATTRIBUTE_CASE(HIPBLASLT_MATMUL_DESC_B_SCALE_MODE,
                           bytesOf<uint32_t>(HIPBLASLT_MATMUL_MATRIX_SCALE_OUTER_VEC_32F)),
            ATTRIBUTE_CASE(HIPBLASLT_MATMUL_DESC_SM_COUNT_TARGET, bytesOf<int32_t>(48)),
            ATTRIBUTE_CASE(HIPBLASLT_MATMUL_DESC_ALPHA_BATCH_STRIDE, bytesOf<int64_t>(1)),
            ATTRIBUTE_CASE(HIPBLASLT_MATMUL_DESC_BETA_BATCH_STRIDE, bytesOf<int64_t>(1)),
            ATTRIBUTE_CASE(HIPBLASLT_MATMUL_DESC_COMPUTE_INPUT_TYPE_A_EXT,
                           bytesOf<int32_t>(HIP_R_16F)),
            ATTRIBUTE_CASE(HIPBLASLT_MATMUL_DESC_COMPUTE_INPUT_TYPE_B_EXT,
                           bytesOf<int32_t>(HIP_R_16BF)),
            ATTRIBUTE_CASE(HIPBLASLT_MATMUL_DESC_EPILOGUE_ACT_ARG0_EXT, bytesOf<float>(0.25f)),
            ATTRIBUTE_CASE(HIPBLASLT_MATMUL_DESC_EPILOGUE_ACT_ARG1_EXT, bytesOf<float>(-3.5f)),
            ATTRIBUTE_CASE(HIPBLASLT_MATMUL_DESC_STREAMK_TILE_SCHEDULING_EXT,
                           bytesOf<int32_t>(HIPBLASLT_STREAMK_TILE_SCHEDULING_AUTO)),
            ATTRIBUTE_CASE(HIPBLASLT_MATMUL_DESC_UNIFORM_SUMMATION_ORDER_EXT, bytesOf<int32_t>(1)),
            ATTRIBUTE_CASE(HIPBLASLT_MATMUL_DESC_A_INT4_ENCODING_EXT,
                           bytesOf<int32_t>(HIPBLASLT_INT4_ENCODING_UNSIGNED_BIAS8_EXT)),
            ATTRIBUTE_CASE(HIPBLASLT_MATMUL_DESC_EMULATION_DESCRIPTOR, fakePointer(0xA000)),
        };
    }

#undef ATTRIBUTE_CASE

    class HostUnitMatmulDescAttribute : public ::testing::Test
    {
    protected:
        void SetUp() override
        {
            ASSERT_EQ(hipblasLtMatmulDescCreate(&desc, HIPBLAS_COMPUTE_32F, HIP_R_32F),
                      HIPBLAS_STATUS_SUCCESS);
        }

        void TearDown() override
        {
            if(desc != nullptr)
                EXPECT_EQ(hipblasLtMatmulDescDestroy(desc), HIPBLAS_STATUS_SUCCESS);
        }

        hipblasLtMatmulDesc_t desc = nullptr;
    };

    // The size query must not decode the stored value: A_SCALE_MODE and B_SCALE_MODE have
    // no readable value until they or their scale pointers are set.
    TEST_F(HostUnitMatmulDescAttribute, smoke_SizeQueryOnFreshDescriptorReportsEverySize)
    {
        for(const auto& c : settableAttributes())
        {
            SCOPED_TRACE(c.name);
            size_t sizeWritten = 0;
            EXPECT_EQ(hipblasLtMatmulDescGetAttribute(desc, c.attr, nullptr, 0, &sizeWritten),
                      HIPBLAS_STATUS_SUCCESS);
            EXPECT_EQ(sizeWritten, c.value.size());
        }
    }

    TEST_F(HostUnitMatmulDescAttribute, smoke_SetThenGetRoundTripsEveryAttribute)
    {
        const auto cases = settableAttributes();

        // Every attribute is set before any is read, so a getter that reads another
        // attribute's field returns that attribute's value instead of a matching default.
        for(const auto& c : cases)
        {
            SCOPED_TRACE(c.name);
            ASSERT_EQ(hipblasLtMatmulDescSetAttribute(desc, c.attr, c.value.data(), c.value.size()),
                      HIPBLAS_STATUS_SUCCESS);
        }

        for(const auto& c : cases)
        {
            SCOPED_TRACE(c.name);
            const size_t size = c.value.size();

            size_t sizeWritten = 0;
            EXPECT_EQ(hipblasLtMatmulDescGetAttribute(desc, c.attr, nullptr, 0, &sizeWritten),
                      HIPBLAS_STATUS_SUCCESS);
            EXPECT_EQ(sizeWritten, size);

            const std::vector<uint8_t> untouched(size, 0xA5);
            std::vector<uint8_t>       out = untouched;
            sizeWritten                    = 0;
            // One byte short of a 1-byte attribute is a size query, which succeeds.
            EXPECT_EQ(
                hipblasLtMatmulDescGetAttribute(desc, c.attr, out.data(), size - 1, &sizeWritten),
                size == 1 ? HIPBLAS_STATUS_SUCCESS : HIPBLAS_STATUS_INVALID_VALUE);
            EXPECT_EQ(sizeWritten, size);
            EXPECT_EQ(out, untouched);

            sizeWritten = 0;
            EXPECT_EQ(hipblasLtMatmulDescGetAttribute(desc, c.attr, out.data(), size, &sizeWritten),
                      HIPBLAS_STATUS_SUCCESS);
            EXPECT_EQ(sizeWritten, size);
            EXPECT_EQ(out, c.value);

            out = untouched;
            EXPECT_EQ(hipblasLtMatmulDescGetAttribute(desc, c.attr, out.data(), size, nullptr),
                      HIPBLAS_STATUS_SUCCESS);
            EXPECT_EQ(out, c.value);
        }
    }

    TEST_F(HostUnitMatmulDescAttribute, smoke_SizeQueryRejectsUnknownAttribute)
    {
        size_t sizeWritten = 0;
        EXPECT_EQ(hipblasLtMatmulDescGetAttribute(
                      desc, HIPBLASLT_MATMUL_DESC_MAX, nullptr, 0, &sizeWritten),
                  HIPBLAS_STATUS_INVALID_VALUE);
    }

    // Only the attribute's own size is accepted, and a rejected call leaves the descriptor as
    // it was. A_SCALE_MODE and B_SCALE_MODE have no readable value until they or their scale
    // pointers are set, so a rejected scale pointer that still sets a mode changes the snapshot.
    TEST_F(HostUnitMatmulDescAttribute, smoke_SetRejectsMismatchedSizes)
    {
        const auto cases    = settableAttributes();
        const auto snapshot = [&] {
            std::vector<std::pair<hipblasStatus_t, std::vector<uint8_t>>> values;
            for(const auto& c : cases)
            {
                std::vector<uint8_t> out(c.value.size(), 0xA5);
                const auto           status = hipblasLtMatmulDescGetAttribute(
                    desc, c.attr, out.data(), out.size(), nullptr);
                values.emplace_back(status, out);
            }
            return values;
        };

        const auto before = snapshot();
        for(const auto& c : cases)
        {
            const size_t size = c.value.size();
            // The value is valid, so only the size can be the reason for the rejection.
            std::vector<uint8_t> buf(2 * size, 0);
            std::copy(c.value.begin(), c.value.end(), buf.begin());
            for(size_t wrongSize : {size - 1, size + 1, 2 * size})
            {
                SCOPED_TRACE(testing::Message() << c.name << " sizeInBytes " << wrongSize);
                EXPECT_EQ(hipblasLtMatmulDescSetAttribute(desc, c.attr, buf.data(), wrongSize),
                          HIPBLAS_STATUS_INVALID_VALUE);
                EXPECT_EQ(snapshot(), before);
            }
        }
    }

    // A non-NULL aux scale is refused with NOT_SUPPORTED, but only once its size is right.
    TEST_F(HostUnitMatmulDescAttribute, smoke_AuxScaleSizeIsCheckedBeforeItsValue)
    {
        const std::array<const void*, 2> scale{reinterpret_cast<const void*>(0x1000), nullptr};
        const auto                       set = [&](size_t size) {
            return hipblasLtMatmulDescSetAttribute(
                desc, HIPBLASLT_MATMUL_DESC_EPILOGUE_AUX_SCALE_POINTER, scale.data(), size);
        };
        EXPECT_EQ(set(sizeof(void*) - 1), HIPBLAS_STATUS_INVALID_VALUE);
        EXPECT_EQ(set(sizeof(void*)), HIPBLAS_STATUS_NOT_SUPPORTED);
        EXPECT_EQ(set(2 * sizeof(void*)), HIPBLAS_STATUS_INVALID_VALUE);
    }

    // A new attribute whose setter accepts zero bytes fails here until it is added to
    // settableAttributes(), so its getter is tested by the round trip above. The setter accepts
    // only the attribute's own size, so every storage size in use is tried.
    TEST_F(HostUnitMatmulDescAttribute, smoke_EverySettableAttributeIsInTheRoundTripTable)
    {
        const auto cases = settableAttributes();
        for(const auto& c : cases)
            EXPECT_TRUE(c.value.size() == 4 || c.value.size() == 8)
                << c.name << " has a storage size this test does not try";

        for(int value = 0; value < HIPBLASLT_MATMUL_DESC_MAX; ++value)
        {
            const auto attr    = static_cast<hipblasLtMatmulDescAttributes_t>(value);
            const bool inTable = std::any_of(
                cases.begin(), cases.end(), [&](const AttributeCase& c) { return c.attr == attr; });
            if(inTable)
                continue;

            alignas(8) std::array<uint8_t, 8> zeros{};
            for(size_t size : {size_t{4}, size_t{8}})
                EXPECT_NE(hipblasLtMatmulDescSetAttribute(desc, attr, zeros.data(), size),
                          HIPBLAS_STATUS_SUCCESS)
                    << "attribute " << value << " is settable with " << size
                    << " bytes but missing from settableAttributes()";
        }
    }
} // namespace
