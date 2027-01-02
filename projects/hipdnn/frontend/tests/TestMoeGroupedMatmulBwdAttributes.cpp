// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT
#include <gtest/gtest.h>
#include <hipdnn_frontend/attributes/MoeGroupedMatmulBwdAttributes.hpp>
#include <hipdnn_frontend/attributes/TensorAttributes.hpp>

#include <memory>
#include <vector>

using namespace hipdnn_frontend;
using namespace hipdnn_frontend::graph;

TEST(TestMoeGroupedMatmulBwdAttributes, CreateMoeGroupedMatmulBwdAttributes)
{
    MoeGroupedMatmulBwdAttributes attrs;

    const auto doutputTensor = std::make_shared<TensorAttributes>();
    doutputTensor->set_uid(1910);
    attrs.set_doutput(doutputTensor);
    const auto tokenTensor = std::make_shared<TensorAttributes>();
    tokenTensor->set_uid(1911);
    attrs.set_token(tokenTensor);
    const auto firstTokenOffsetTensor = std::make_shared<TensorAttributes>();
    firstTokenOffsetTensor->set_uid(1912);
    attrs.set_first_token_offset(firstTokenOffsetTensor);
    const auto dweightTensor = std::make_shared<TensorAttributes>();
    dweightTensor->set_uid(1913);
    attrs.set_dweight(dweightTensor);

    EXPECT_NE(attrs.get_doutput(), nullptr);
    EXPECT_EQ(attrs.get_doutput()->get_uid(), 1910);
    EXPECT_NE(attrs.get_token(), nullptr);
    EXPECT_EQ(attrs.get_token()->get_uid(), 1911);
    EXPECT_NE(attrs.get_first_token_offset(), nullptr);
    EXPECT_EQ(attrs.get_first_token_offset()->get_uid(), 1912);
    EXPECT_NE(attrs.get_dweight(), nullptr);
    EXPECT_EQ(attrs.get_dweight()->get_uid(), 1913);
}

TEST(TestMoeGroupedMatmulBwdAttributes, DefaultValues)
{
    const MoeGroupedMatmulBwdAttributes attrs;

    EXPECT_EQ(attrs.get_doutput(), nullptr);
    EXPECT_EQ(attrs.get_token(), nullptr);
    EXPECT_EQ(attrs.get_first_token_offset(), nullptr);
    EXPECT_EQ(attrs.get_dweight(), nullptr);
}

TEST(TestMoeGroupedMatmulBwdAttributes, SetDoutputMove)
{
    MoeGroupedMatmulBwdAttributes attrs;

    auto doutputTensor = std::make_shared<TensorAttributes>();
    doutputTensor->set_uid(1910)
        .set_name("MovedDoutputTensor")
        .set_data_type(hipdnn_frontend::DataType::FLOAT);

    auto rawPtr = doutputTensor.get();

    attrs.set_doutput(std::move(doutputTensor));

    EXPECT_EQ(doutputTensor, nullptr);

    const auto retrievedTensor = attrs.get_doutput();
    EXPECT_EQ(retrievedTensor.get(), rawPtr);
}

TEST(TestMoeGroupedMatmulBwdAttributes, SetTokenMove)
{
    MoeGroupedMatmulBwdAttributes attrs;

    auto tokenTensor = std::make_shared<TensorAttributes>();
    tokenTensor->set_uid(1911)
        .set_name("MovedTokenTensor")
        .set_data_type(hipdnn_frontend::DataType::FLOAT);

    auto rawPtr = tokenTensor.get();

    attrs.set_token(std::move(tokenTensor));

    EXPECT_EQ(tokenTensor, nullptr);

    const auto retrievedTensor = attrs.get_token();
    EXPECT_EQ(retrievedTensor.get(), rawPtr);
}

TEST(TestMoeGroupedMatmulBwdAttributes, SetFirstTokenOffsetMove)
{
    MoeGroupedMatmulBwdAttributes attrs;

    auto firstTokenOffsetTensor = std::make_shared<TensorAttributes>();
    firstTokenOffsetTensor->set_uid(1912)
        .set_name("MovedFirstTokenOffsetTensor")
        .set_data_type(hipdnn_frontend::DataType::FLOAT);

    auto rawPtr = firstTokenOffsetTensor.get();

    attrs.set_first_token_offset(std::move(firstTokenOffsetTensor));

    EXPECT_EQ(firstTokenOffsetTensor, nullptr);

    const auto retrievedTensor = attrs.get_first_token_offset();
    EXPECT_EQ(retrievedTensor.get(), rawPtr);
}

TEST(TestMoeGroupedMatmulBwdAttributes, SetDweightMove)
{
    MoeGroupedMatmulBwdAttributes attrs;

    auto dweightTensor = std::make_shared<TensorAttributes>();
    dweightTensor->set_uid(1913)
        .set_name("MovedDweightTensor")
        .set_data_type(hipdnn_frontend::DataType::FLOAT);

    auto rawPtr = dweightTensor.get();

    attrs.set_dweight(std::move(dweightTensor));

    EXPECT_EQ(dweightTensor, nullptr);

    const auto retrievedTensor = attrs.get_dweight();
    EXPECT_EQ(retrievedTensor.get(), rawPtr);
}

TEST(TestMoeGroupedMatmulBwdAttributes, SetTensorsConstRef)
{
    MoeGroupedMatmulBwdAttributes attrs;

    const auto doutputTensor = std::make_shared<TensorAttributes>();
    doutputTensor->set_uid(1910).set_name("DoutputConstRef");
    const auto tokenTensor = std::make_shared<TensorAttributes>();
    tokenTensor->set_uid(1911).set_name("TokenConstRef");
    const auto firstTokenOffsetTensor = std::make_shared<TensorAttributes>();
    firstTokenOffsetTensor->set_uid(1912).set_name("FirstTokenOffsetConstRef");
    const auto dweightTensor = std::make_shared<TensorAttributes>();
    dweightTensor->set_uid(1913).set_name("DweightConstRef");

    attrs.set_doutput(doutputTensor);
    attrs.set_token(tokenTensor);
    attrs.set_first_token_offset(firstTokenOffsetTensor);
    attrs.set_dweight(dweightTensor);

    EXPECT_NE(doutputTensor, nullptr);
    EXPECT_NE(tokenTensor, nullptr);
    EXPECT_NE(firstTokenOffsetTensor, nullptr);
    EXPECT_NE(dweightTensor, nullptr);
}

TEST(TestMoeGroupedMatmulBwdAttributes, LogicalAndStrictEquality)
{
    MoeGroupedMatmulBwdAttributes attr1;
    attr1.set_compute_data_type(hipdnn_frontend::DataType::FLOAT);

    const auto doutput1 = std::make_shared<TensorAttributes>();
    doutput1->set_uid(1).set_name("Doutput").set_data_type(hipdnn_frontend::DataType::FLOAT);
    attr1.set_doutput(doutput1);

    const auto token1 = std::make_shared<TensorAttributes>();
    token1->set_uid(2).set_name("Token").set_data_type(hipdnn_frontend::DataType::FLOAT);
    attr1.set_token(token1);

    MoeGroupedMatmulBwdAttributes attr2;
    attr2.set_compute_data_type(hipdnn_frontend::DataType::FLOAT);

    const auto doutput2 = std::make_shared<TensorAttributes>();
    doutput2->set_uid(1).set_name("Doutput").set_data_type(hipdnn_frontend::DataType::FLOAT);
    attr2.set_doutput(doutput2);

    const auto token2 = std::make_shared<TensorAttributes>();
    token2->set_uid(2).set_name("Token").set_data_type(hipdnn_frontend::DataType::FLOAT);
    attr2.set_token(token2);

    EXPECT_TRUE(attr1 == attr2);
    EXPECT_FALSE(attr1 != attr2);
    EXPECT_TRUE(attr1.logicallyEquals(attr2));

    const auto structuralMismatchDoutput = std::make_shared<TensorAttributes>();
    structuralMismatchDoutput->set_uid(99).set_name("MismatchedDoutput");
    attr2.set_doutput(structuralMismatchDoutput);

    EXPECT_TRUE(attr1 != attr2);
    EXPECT_FALSE(attr1 == attr2);
    EXPECT_FALSE(attr1.logicallyEquals(attr2));
    attr2.set_doutput(doutput2);

    const auto logicalMatchDoutput = std::make_shared<TensorAttributes>();
    logicalMatchDoutput->set_uid(555)
        .set_name("DIVERGENT_NAME")
        .set_data_type(hipdnn_frontend::DataType::FLOAT);
    attr2.set_doutput(logicalMatchDoutput);

    EXPECT_FALSE(attr1 == attr2);
    EXPECT_TRUE(attr1.logicallyEquals(attr2));
}
