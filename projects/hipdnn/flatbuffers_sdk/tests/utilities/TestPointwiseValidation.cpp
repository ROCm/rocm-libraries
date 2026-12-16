// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <gtest/gtest.h>

#include <hipdnn_flatbuffers_sdk/utilities/PointwiseValidation.hpp>

using namespace hipdnn_flatbuffers_sdk::utilities;
using namespace hipdnn_flatbuffers_sdk::data_objects;

TEST(TestPointwiseValidation, UnaryModesClassifiedCorrectly)
{
    // Test known unary operations
    EXPECT_TRUE(isUnaryPointwiseMode(PointwiseMode::RELU_FWD));
    EXPECT_TRUE(isUnaryPointwiseMode(PointwiseMode::SIGMOID_FWD));
    EXPECT_TRUE(isUnaryPointwiseMode(PointwiseMode::TANH_FWD));
    EXPECT_TRUE(isUnaryPointwiseMode(PointwiseMode::ABS));
    EXPECT_TRUE(isUnaryPointwiseMode(PointwiseMode::NEG));
    EXPECT_TRUE(isUnaryPointwiseMode(PointwiseMode::EXP));
    EXPECT_TRUE(isUnaryPointwiseMode(PointwiseMode::LOG));
    EXPECT_TRUE(isUnaryPointwiseMode(PointwiseMode::SQRT));
    EXPECT_TRUE(isUnaryPointwiseMode(PointwiseMode::RSQRT));
    EXPECT_TRUE(isUnaryPointwiseMode(PointwiseMode::RECIPROCAL));
    EXPECT_TRUE(isUnaryPointwiseMode(PointwiseMode::SIN));
    EXPECT_TRUE(isUnaryPointwiseMode(PointwiseMode::TAN));
    EXPECT_TRUE(isUnaryPointwiseMode(PointwiseMode::ERF));
    EXPECT_TRUE(isUnaryPointwiseMode(PointwiseMode::CEIL));
    EXPECT_TRUE(isUnaryPointwiseMode(PointwiseMode::FLOOR));
    EXPECT_TRUE(isUnaryPointwiseMode(PointwiseMode::ELU_FWD));
    EXPECT_TRUE(isUnaryPointwiseMode(PointwiseMode::SOFTPLUS_FWD));
    EXPECT_TRUE(isUnaryPointwiseMode(PointwiseMode::IDENTITY));
    EXPECT_TRUE(isUnaryPointwiseMode(PointwiseMode::LOGICAL_NOT));

    // Test that binary, ternary and gen index operations are NOT unary
    EXPECT_FALSE(isUnaryPointwiseMode(PointwiseMode::ADD));
    EXPECT_FALSE(isUnaryPointwiseMode(PointwiseMode::SUB));
    EXPECT_FALSE(isUnaryPointwiseMode(PointwiseMode::MUL));
    EXPECT_FALSE(isUnaryPointwiseMode(PointwiseMode::RELU_BWD));
    EXPECT_FALSE(isUnaryPointwiseMode(PointwiseMode::DIV));
    EXPECT_FALSE(isUnaryPointwiseMode(PointwiseMode::CMP_EQ));
    EXPECT_FALSE(isUnaryPointwiseMode(PointwiseMode::LOGICAL_AND));
    EXPECT_FALSE(isUnaryPointwiseMode(PointwiseMode::GELU_BWD));
    EXPECT_FALSE(isUnaryPointwiseMode(PointwiseMode::BINARY_SELECT));
    EXPECT_FALSE(isUnaryPointwiseMode(PointwiseMode::GEN_INDEX));
}

TEST(TestPointwiseValidation, BinaryModesClassifiedCorrectly)
{
    // Test known binary operations
    EXPECT_TRUE(isBinaryPointwiseMode(PointwiseMode::ADD));
    EXPECT_TRUE(isBinaryPointwiseMode(PointwiseMode::SUB));
    EXPECT_TRUE(isBinaryPointwiseMode(PointwiseMode::MUL));
    EXPECT_TRUE(isBinaryPointwiseMode(PointwiseMode::DIV));
    EXPECT_TRUE(isBinaryPointwiseMode(PointwiseMode::MAX_OP));
    EXPECT_TRUE(isBinaryPointwiseMode(PointwiseMode::MIN_OP));
    EXPECT_TRUE(isBinaryPointwiseMode(PointwiseMode::RELU_BWD));
    EXPECT_TRUE(isBinaryPointwiseMode(PointwiseMode::SIGMOID_BWD));
    EXPECT_TRUE(isBinaryPointwiseMode(PointwiseMode::TANH_BWD));
    EXPECT_TRUE(isBinaryPointwiseMode(PointwiseMode::ADD_SQUARE));
    EXPECT_TRUE(isBinaryPointwiseMode(PointwiseMode::CMP_EQ));
    EXPECT_TRUE(isBinaryPointwiseMode(PointwiseMode::CMP_NEQ));
    EXPECT_TRUE(isBinaryPointwiseMode(PointwiseMode::CMP_GT));
    EXPECT_TRUE(isBinaryPointwiseMode(PointwiseMode::CMP_GE));
    EXPECT_TRUE(isBinaryPointwiseMode(PointwiseMode::CMP_LT));
    EXPECT_TRUE(isBinaryPointwiseMode(PointwiseMode::CMP_LE));
    EXPECT_TRUE(isBinaryPointwiseMode(PointwiseMode::LOGICAL_AND));
    EXPECT_TRUE(isBinaryPointwiseMode(PointwiseMode::LOGICAL_OR));
    EXPECT_TRUE(isBinaryPointwiseMode(PointwiseMode::GELU_BWD));
    EXPECT_TRUE(isBinaryPointwiseMode(PointwiseMode::GELU_APPROX_TANH_BWD));
    EXPECT_TRUE(isBinaryPointwiseMode(PointwiseMode::SWISH_BWD));
    EXPECT_TRUE(isBinaryPointwiseMode(PointwiseMode::ELU_BWD));
    EXPECT_TRUE(isBinaryPointwiseMode(PointwiseMode::SOFTPLUS_BWD));

    // Test that unary, ternary and gen index operations are NOT binary
    EXPECT_FALSE(isBinaryPointwiseMode(PointwiseMode::RELU_FWD));
    EXPECT_FALSE(isBinaryPointwiseMode(PointwiseMode::SIGMOID_FWD));
    EXPECT_FALSE(isBinaryPointwiseMode(PointwiseMode::TANH_FWD));
    EXPECT_FALSE(isBinaryPointwiseMode(PointwiseMode::IDENTITY));
    EXPECT_FALSE(isBinaryPointwiseMode(PointwiseMode::LOGICAL_NOT));
    EXPECT_FALSE(isBinaryPointwiseMode(PointwiseMode::GEN_INDEX));
    EXPECT_FALSE(isBinaryPointwiseMode(PointwiseMode::BINARY_SELECT));
    EXPECT_FALSE(isBinaryPointwiseMode(PointwiseMode::GEN_INDEX));
}

TEST(TestPointwiseValidation, TernaryModesClassifiedCorrectly)
{
    // Test known ternary operations
    EXPECT_TRUE(isTernaryPointwiseMode(PointwiseMode::BINARY_SELECT));

    // Test that unary, binary and gen index operations are NOT ternary
    EXPECT_FALSE(isTernaryPointwiseMode(PointwiseMode::RELU_FWD));
    EXPECT_FALSE(isTernaryPointwiseMode(PointwiseMode::ADD));
    EXPECT_FALSE(isTernaryPointwiseMode(PointwiseMode::CMP_EQ));
    EXPECT_FALSE(isTernaryPointwiseMode(PointwiseMode::LOGICAL_NOT));
    EXPECT_FALSE(isTernaryPointwiseMode(PointwiseMode::GEN_INDEX));
}

TEST(TestPointwiseValidation, GenIndexModesClassifiedCorrectly)
{
    // Test known gen index operations
    EXPECT_TRUE(isGenIndexPointwiseMode(PointwiseMode::GEN_INDEX));

    // Test that unary, binary and ternary operations are NOT gen index
    EXPECT_FALSE(isGenIndexPointwiseMode(PointwiseMode::RELU_FWD));
    EXPECT_FALSE(isGenIndexPointwiseMode(PointwiseMode::ADD));
    EXPECT_FALSE(isGenIndexPointwiseMode(PointwiseMode::CMP_EQ));
    EXPECT_FALSE(isGenIndexPointwiseMode(PointwiseMode::LOGICAL_NOT));
    EXPECT_FALSE(isGenIndexPointwiseMode(PointwiseMode::BINARY_SELECT));
}

TEST(TestPointwiseValidation, MutualExclusivityOfCategories)
{
    // Iterate through all pointwise modes and verify mutual exclusivity
    for(int i = static_cast<int>(PointwiseMode::UNSET); i <= static_cast<int>(PointwiseMode::MAX);
        ++i)
    {
        const auto mode = static_cast<PointwiseMode>(i);

        const bool isUnary = isUnaryPointwiseMode(mode);
        const bool isBinary = isBinaryPointwiseMode(mode);
        const bool isTernary = isTernaryPointwiseMode(mode);
        const bool isGenIndex = isGenIndexPointwiseMode(mode);

        // Count how many categories this mode belongs to
        const int categoryCount
            = (isUnary ? 1 : 0) + (isBinary ? 1 : 0) + (isTernary ? 1 : 0) + (isGenIndex ? 1 : 0);

        // Each mode should belong to exactly one category
        EXPECT_LE(categoryCount, 1)
            << "Mode " << static_cast<int>(mode) << " belongs to multiple categories";
    }
}

TEST(TestPointwiseValidation, ImplementedUnaryModesAreSubset)
{
    // All implemented unary modes must be classified as unary
    for(int i = static_cast<int>(PointwiseMode::UNSET); i <= static_cast<int>(PointwiseMode::MAX);
        ++i)
    {
        const auto mode = static_cast<PointwiseMode>(i);

        if(isImplementedUnaryPointwiseMode(mode))
        {
            EXPECT_TRUE(isUnaryPointwiseMode(mode))
                << "Implemented unary mode " << static_cast<int>(mode)
                << " should be classified as unary";
        }
    }
}

TEST(TestPointwiseValidation, ImplementedBinaryModesAreSubset)
{
    // All implemented binary modes must be classified as binary
    for(int i = static_cast<int>(PointwiseMode::UNSET); i <= static_cast<int>(PointwiseMode::MAX);
        ++i)
    {
        const auto mode = static_cast<PointwiseMode>(i);

        if(isImplementedBinaryPointwiseMode(mode))
        {
            EXPECT_TRUE(isBinaryPointwiseMode(mode))
                << "Implemented binary mode " << static_cast<int>(mode)
                << " should be classified as binary";
        }
    }
}

TEST(TestPointwiseValidation, ImplementedTernaryModesAreSubset)
{
    // All implemented ternary modes must be classified as ternary
    for(int i = static_cast<int>(PointwiseMode::UNSET); i <= static_cast<int>(PointwiseMode::MAX);
        ++i)
    {
        const auto mode = static_cast<PointwiseMode>(i);

        if(isImplementedTernaryPointwiseMode(mode))
        {
            EXPECT_TRUE(isTernaryPointwiseMode(mode))
                << "Implemented ternary mode " << static_cast<int>(mode)
                << " should be classified as ternary";
        }
    }
}

TEST(TestPointwiseValidation, ImplementedGenIndexModesAreSubset)
{
    // All implemented gen index modes must be classified as gen index
    for(int i = static_cast<int>(PointwiseMode::UNSET); i <= static_cast<int>(PointwiseMode::MAX);
        ++i)
    {
        const auto mode = static_cast<PointwiseMode>(i);

        if(isImplementedGenIndexPointwiseMode(mode))
        {
            EXPECT_TRUE(isGenIndexPointwiseMode(mode))
                << "Implemented gen index mode " << static_cast<int>(mode)
                << " should be classified as gen index";
        }
    }
}

TEST(TestPointwiseValidation, KnownImplementedUnaryOperations)
{
    // Define which unary operations are currently implemented
    const std::set<PointwiseMode> expectedImplementedUnary
        = {PointwiseMode::IDENTITY,    PointwiseMode::RELU_FWD,
           PointwiseMode::SIGMOID_FWD, PointwiseMode::TANH_FWD,
           PointwiseMode::ABS,         PointwiseMode::NEG,
           PointwiseMode::GELU_FWD,    PointwiseMode::GELU_APPROX_TANH_FWD,
           PointwiseMode::SWISH_FWD,   PointwiseMode::IDENTITY,
           PointwiseMode::EXP,         PointwiseMode::LOG,
           PointwiseMode::SQRT,        PointwiseMode::RSQRT,
           PointwiseMode::RECIPROCAL,  PointwiseMode::SIN,
           PointwiseMode::TAN,         PointwiseMode::ERF,
           PointwiseMode::CEIL,        PointwiseMode::FLOOR,
           PointwiseMode::ELU_FWD,     PointwiseMode::SOFTPLUS_FWD,
           PointwiseMode::LOGICAL_NOT};

    // Check all unary modes
    for(size_t i = 0; i < POINTWISE_MODE_COUNT; ++i)
    {
        const auto mode = static_cast<PointwiseMode>(i);

        // Only check modes that are classified as unary
        if(!isUnaryPointwiseMode(mode))
        {
            continue;
        }

        const bool isExpectedImplemented = expectedImplementedUnary.count(mode) > 0;
        const bool isActuallyImplemented = isImplementedUnaryPointwiseMode(mode);

        EXPECT_EQ(isActuallyImplemented, isExpectedImplemented)
            << "Mode " << static_cast<int>(mode) << " implementation status mismatch";
    }
}

TEST(TestPointwiseValidation, KnownImplementedBinaryOperations)
{
    // Define which binary operations are currently implemented
    const std::set<PointwiseMode> expectedImplementedBinary = {
        PointwiseMode::ADD,        PointwiseMode::SUB,        PointwiseMode::MUL,
        PointwiseMode::CMP_GT,     PointwiseMode::CMP_EQ,     PointwiseMode::CMP_NEQ,
        PointwiseMode::CMP_GE,     PointwiseMode::CMP_LT,     PointwiseMode::CMP_LE,
        PointwiseMode::DIV,        PointwiseMode::ADD_SQUARE, PointwiseMode::LOGICAL_AND,
        PointwiseMode::LOGICAL_OR, PointwiseMode::RELU_BWD,   PointwiseMode::SIGMOID_BWD,
        PointwiseMode::TANH_BWD,   PointwiseMode::GELU_BWD,   PointwiseMode::GELU_APPROX_TANH_BWD,
        PointwiseMode::SWISH_BWD,  PointwiseMode::ELU_BWD,    PointwiseMode::SOFTPLUS_BWD,
        PointwiseMode::MAX_OP,     PointwiseMode::MIN_OP};

    // Check all binary modes
    for(size_t i = 0; i < POINTWISE_MODE_COUNT; ++i)
    {
        const auto mode = static_cast<PointwiseMode>(i);

        // Only check modes that are classified as binary
        if(!isBinaryPointwiseMode(mode))
        {
            continue;
        }

        const bool isExpectedImplemented = expectedImplementedBinary.count(mode) > 0;
        const bool isActuallyImplemented = isImplementedBinaryPointwiseMode(mode);

        EXPECT_EQ(isActuallyImplemented, isExpectedImplemented)
            << "Mode " << static_cast<int>(mode) << " implementation status mismatch";
    }
}

TEST(TestPointwiseValidation, KnownImplementedTernaryOperations)
{
    for(size_t i = 0; i < POINTWISE_MODE_COUNT; ++i)
    {
        const auto mode = static_cast<PointwiseMode>(i);
        const bool isExpectedImplemented = mode == PointwiseMode::BINARY_SELECT;
        EXPECT_EQ(isImplementedTernaryPointwiseMode(mode), isExpectedImplemented)
            << "Mode " << static_cast<int>(mode) << " implementation status mismatch";
    }
}

TEST(TestPointwiseValidation, KnownImplementedGenIndexOperations)
{
    for(size_t i = 0; i < POINTWISE_MODE_COUNT; ++i)
    {
        const auto mode = static_cast<PointwiseMode>(i);
        const bool isExpectedImplemented = mode == PointwiseMode::GEN_INDEX;
        EXPECT_EQ(isImplementedGenIndexPointwiseMode(mode), isExpectedImplemented)
            << "Mode " << static_cast<int>(mode) << " implementation status mismatch";
    }
}

TEST(TestPointwiseValidation, BitsetConsistencyUnary)
{
    // Verify bitset-based helpers match individual function results
    for(int i = static_cast<int>(PointwiseMode::UNSET); i <= static_cast<int>(PointwiseMode::MAX);
        ++i)
    {
        const auto mode = static_cast<PointwiseMode>(i);

        const bool isUnaryFromFunction = isUnaryPointwiseMode(mode);
        const bool isImplementedFromFunction = isImplementedUnaryPointwiseMode(mode);

        // If implemented, must be classified as unary
        if(isImplementedFromFunction)
        {
            EXPECT_TRUE(isUnaryFromFunction) << "Mode " << static_cast<int>(mode)
                                             << " is implemented but not classified as unary";
        }
    }
}

TEST(TestPointwiseValidation, BitsetConsistencyBinary)
{
    // Verify bitset-based helpers match individual function results
    for(int i = static_cast<int>(PointwiseMode::UNSET); i <= static_cast<int>(PointwiseMode::MAX);
        ++i)
    {
        const auto mode = static_cast<PointwiseMode>(i);

        const bool isBinaryFromFunction = isBinaryPointwiseMode(mode);
        const bool isImplementedFromFunction = isImplementedBinaryPointwiseMode(mode);

        // If implemented, must be classified as binary
        if(isImplementedFromFunction)
        {
            EXPECT_TRUE(isBinaryFromFunction) << "Mode " << static_cast<int>(mode)
                                              << " is implemented but not classified as binary";
        }
    }
}

TEST(TestPointwiseValidation, BitsetConsistencyTernary)
{
    // Verify bitset-based helpers match individual function results
    for(int i = static_cast<int>(PointwiseMode::UNSET); i <= static_cast<int>(PointwiseMode::MAX);
        ++i)
    {
        const auto mode = static_cast<PointwiseMode>(i);

        const bool isTernaryFromFunction = isTernaryPointwiseMode(mode);
        const bool isImplementedFromFunction = isImplementedTernaryPointwiseMode(mode);

        // If implemented, must be classified as binary
        if(isImplementedFromFunction)
        {
            EXPECT_TRUE(isTernaryFromFunction) << "Mode " << static_cast<int>(mode)
                                               << " is implemented but not classified as ternary";
        }
    }
}

TEST(TestPointwiseValidation, BitsetConsistencyGenIndex)
{
    // Verify bitset-based helpers match individual function results
    for(int i = static_cast<int>(PointwiseMode::UNSET); i <= static_cast<int>(PointwiseMode::MAX);
        ++i)
    {
        const auto mode = static_cast<PointwiseMode>(i);

        const bool isGenIndexFromFunction = isGenIndexPointwiseMode(mode);
        const bool isImplementedFromFunction = isImplementedGenIndexPointwiseMode(mode);

        // If implemented, must be classified as binary
        if(isImplementedFromFunction)
        {
            EXPECT_TRUE(isGenIndexFromFunction)
                << "Mode " << static_cast<int>(mode)
                << " is implemented but not classified as gen index";
        }
    }
}

TEST(TestPointwiseValidation, AllModesAccountedFor)
{
    // UNSET is a special case - it should NOT be classified
    EXPECT_FALSE(isUnaryPointwiseMode(PointwiseMode::UNSET));
    EXPECT_FALSE(isBinaryPointwiseMode(PointwiseMode::UNSET));
    EXPECT_FALSE(isTernaryPointwiseMode(PointwiseMode::UNSET));
    EXPECT_FALSE(isGenIndexPointwiseMode(PointwiseMode::UNSET));

    // All other modes MUST be classified as unary, binary, ternary, or gen index
    for(size_t i = 1; i < POINTWISE_MODE_COUNT; ++i) // Start from 1 to skip UNSET
    {
        const auto mode = static_cast<PointwiseMode>(i);

        const bool isClassified = isUnaryPointwiseMode(mode) || isBinaryPointwiseMode(mode)
                                  || isTernaryPointwiseMode(mode) || isGenIndexPointwiseMode(mode);

        EXPECT_TRUE(isClassified) << "Mode " << static_cast<int>(mode)
                                  << " must be classified as unary, binary, ternary, or gen index";
    }
}
