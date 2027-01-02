// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// Argument handling of the FP64/FP32 emulation API: a NULL handle, a NULL
// create, the special-values masks, and the exact attribute sizes. These use
// only the public hipBLASLt API (declared whatever the hipblas-common version)
// and never touch a device. See README.md in this directory for the
// HostUnit/smoke_ naming.

#include <gtest/gtest.h>
#include <hipblaslt/hipblaslt.h>

#include <cstdint>

namespace
{
    // A NULL handle has no device, so emulation does not apply and the query
    // returns 0 (it used to dereference the handle and crash).
    TEST(HostUnitEmulationApi, smoke_WorkspaceSizeNullHandleReturnsZero)
    {
        EXPECT_EQ(hipblasLtEmulationWorkspaceSize(nullptr, nullptr, HIP_R_64F, 512, 512, 512, 1),
                  0u);
        EXPECT_EQ(hipblasLtEmulationWorkspaceSize(nullptr, nullptr, HIP_R_32F, 512, 512, 512, 1),
                  0u);
    }

    TEST(HostUnitEmulationApi, smoke_CreateNullIsInvalidValue)
    {
        EXPECT_EQ(hipblasLtEmulationDescCreate(nullptr), HIPBLAS_STATUS_INVALID_VALUE);
    }

    TEST(HostUnitEmulationApi, smoke_SpecialValuesOnlyDocumentedMasks)
    {
        hipblasLtEmulationDesc_t ed = nullptr;
        ASSERT_EQ(hipblasLtEmulationDescCreate(&ed), HIPBLAS_STATUS_SUCCESS);

        auto get = [&]() {
            int32_t got = -1;
            EXPECT_EQ(hipblasLtEmulationDescGetAttribute(
                          ed, HIPBLASLT_EMULATION_DESC_SPECIAL_VALUES_SUPPORT, &got, sizeof(got), nullptr),
                      HIPBLAS_STATUS_SUCCESS);
            return got;
        };

        for(int32_t v : {0, 1, 2, 3, 0xFFFF})
        {
            EXPECT_EQ(hipblasLtEmulationDescSetAttribute(
                          ed, HIPBLASLT_EMULATION_DESC_SPECIAL_VALUES_SUPPORT, &v, sizeof(v)),
                      HIPBLAS_STATUS_SUCCESS)
                << "mask " << v;
            EXPECT_EQ(get(), v);
        }

        const int32_t before = 3;
        ASSERT_EQ(hipblasLtEmulationDescSetAttribute(
                      ed, HIPBLASLT_EMULATION_DESC_SPECIAL_VALUES_SUPPORT, &before, sizeof(before)),
                  HIPBLAS_STATUS_SUCCESS);
        for(int32_t v : {4, 5, 8, 0xFFFE, 0x10000, -1})
        {
            EXPECT_EQ(hipblasLtEmulationDescSetAttribute(
                          ed, HIPBLASLT_EMULATION_DESC_SPECIAL_VALUES_SUPPORT, &v, sizeof(v)),
                      HIPBLAS_STATUS_INVALID_VALUE)
                << "mask " << v;
            EXPECT_EQ(get(), before) << "rejected mask " << v << " must not be stored";
        }
        hipblasLtEmulationDescDestroy(ed);
    }

    TEST(HostUnitEmulationApi, smoke_SetRequiresExactSize)
    {
        hipblasLtEmulationDesc_t ed = nullptr;
        ASSERT_EQ(hipblasLtEmulationDescCreate(&ed), HIPBLAS_STATUS_SUCCESS);

        /* An 8-byte buffer for an int32_t attribute is rejected for every
         * int32_t attribute. */
        const int64_t wide = 1;
        for(auto attr : {HIPBLASLT_EMULATION_DESC_STRATEGY,
                         HIPBLASLT_EMULATION_DESC_SPECIAL_VALUES_SUPPORT,
                         HIPBLASLT_EMULATION_DESC_FIXEDPOINT_MANTISSA_CONTROL,
                         HIPBLASLT_EMULATION_DESC_FIXEDPOINT_MAX_MANTISSA_BIT_COUNT,
                         HIPBLASLT_EMULATION_DESC_FIXEDPOINT_MANTISSA_BIT_OFFSET})
        {
            EXPECT_EQ(hipblasLtEmulationDescSetAttribute(ed, attr, &wide, sizeof(wide)),
                      HIPBLAS_STATUS_INVALID_VALUE)
                << "attribute " << static_cast<int>(attr);
        }

        /* And a buffer larger than a pointer for the pointer attribute. */
        struct
        {
            int32_t* p;
            int32_t  pad;
        } big{};
        EXPECT_EQ(hipblasLtEmulationDescSetAttribute(
                      ed, HIPBLASLT_EMULATION_DESC_FIXEDPOINT_MANTISSA_BIT_COUNT_POINTER, &big, sizeof(big)),
                  HIPBLAS_STATUS_INVALID_VALUE);

        /* Strategy was never stored: still DEFAULT (0). */
        int32_t strategy = -1;
        EXPECT_EQ(hipblasLtEmulationDescGetAttribute(
                      ed, HIPBLASLT_EMULATION_DESC_STRATEGY, &strategy, sizeof(strategy), nullptr),
                  HIPBLAS_STATUS_SUCCESS);
        EXPECT_EQ(strategy, 0);

        hipblasLtEmulationDescDestroy(ed);
    }
} // namespace
