// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <gtest/gtest.h>
#include <miopen/miopen.h>

namespace {

class CPU_TensorCastTypeApi_NONE : public ::testing::TestWithParam<int>
{
protected:
    void SetUp() override
    {
        ASSERT_EQ(miopenCreateTensorDescriptor(&desc), miopenStatusSuccess);
        ASSERT_EQ(miopenSet4dTensorDescriptor(desc, miopenFloat, 1, 4, 8, 8), miopenStatusSuccess);
    }

    void TearDown() override
    {
        if(desc != nullptr)
            EXPECT_EQ(miopenDestroyTensorDescriptor(desc), miopenStatusSuccess);
    }

    miopenTensorDescriptor_t desc = nullptr;
};

} // namespace

TEST_P(CPU_TensorCastTypeApi_NONE, NewDescriptorHasNoCastType)
{
    bool is_set                    = true;
    miopenDataType_t cast_type     = miopenInt32;
    const miopenDataType_t initial = cast_type;
    ASSERT_EQ(miopenGetTensorCastType(desc, &is_set, &cast_type), miopenStatusSuccess);
    EXPECT_FALSE(is_set);
    EXPECT_EQ(cast_type, initial) << "the type is only written when a cast type is set";
}

TEST_P(CPU_TensorCastTypeApi_NONE, ReportsTheTypeThatWasSet)
{
    ASSERT_EQ(miopenSetTensorCastType(desc, miopenFloat8_fnuz), miopenStatusSuccess);

    bool is_set                = false;
    miopenDataType_t cast_type = miopenFloat;
    ASSERT_EQ(miopenGetTensorCastType(desc, &is_set, &cast_type), miopenStatusSuccess);
    EXPECT_TRUE(is_set);
    EXPECT_EQ(cast_type, miopenFloat8_fnuz);
}

// MIOpen's solvers test for the presence of a cast type, so "set to the data type" is not "none".
TEST_P(CPU_TensorCastTypeApi_NONE, CastTypeEqualToDataTypeIsStillSet)
{
    ASSERT_EQ(miopenSetTensorCastType(desc, miopenFloat), miopenStatusSuccess);

    bool is_set                = false;
    miopenDataType_t cast_type = miopenHalf;
    ASSERT_EQ(miopenGetTensorCastType(desc, &is_set, &cast_type), miopenStatusSuccess);
    EXPECT_TRUE(is_set);
    EXPECT_EQ(cast_type, miopenFloat);
}

TEST_P(CPU_TensorCastTypeApi_NONE, NullArgumentsAreRejected)
{
    bool is_set                = false;
    miopenDataType_t cast_type = miopenFloat;
    EXPECT_NE(miopenGetTensorCastType(nullptr, &is_set, &cast_type), miopenStatusSuccess);
    EXPECT_NE(miopenGetTensorCastType(desc, nullptr, &cast_type), miopenStatusSuccess);
    EXPECT_NE(miopenGetTensorCastType(desc, &is_set, nullptr), miopenStatusSuccess);
}

INSTANTIATE_TEST_SUITE_P(Quick, CPU_TensorCastTypeApi_NONE, ::testing::Values(0));
