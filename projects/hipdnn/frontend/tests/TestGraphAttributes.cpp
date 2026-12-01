// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <gtest/gtest.h>
#include <hipdnn_frontend/attributes/GraphAttributes.hpp>

TEST(TestGraphAttributes, CreateGraphAttributes)
{
    hipdnn_frontend::graph::GraphAttributes graphAttributes;

    graphAttributes.set_name("TestGraph")
        .set_compute_data_type(hipdnn_frontend::DataType::FLOAT)
        .set_intermediate_data_type(hipdnn_frontend::DataType::HALF)
        .set_io_data_type(hipdnn_frontend::DataType::BFLOAT16);

    EXPECT_EQ(graphAttributes.get_name(), "TestGraph");
    EXPECT_EQ(graphAttributes.get_compute_data_type(), hipdnn_frontend::DataType::FLOAT);
    EXPECT_EQ(graphAttributes.get_intermediate_data_type(), hipdnn_frontend::DataType::HALF);
    EXPECT_EQ(graphAttributes.get_io_data_type(), hipdnn_frontend::DataType::BFLOAT16);
}

TEST(TestGraphAttributes, DefaultValues)
{
    const hipdnn_frontend::graph::GraphAttributes graphAttributes;

    EXPECT_EQ(graphAttributes.get_name(), "");
    EXPECT_EQ(graphAttributes.get_compute_data_type(), hipdnn_frontend::DataType::NOT_SET);
    EXPECT_EQ(graphAttributes.get_intermediate_data_type(), hipdnn_frontend::DataType::NOT_SET);
    EXPECT_EQ(graphAttributes.get_io_data_type(), hipdnn_frontend::DataType::NOT_SET);
}

TEST(TestGraphAttributes, SetName)
{
    hipdnn_frontend::graph::GraphAttributes graphAttributes;

    graphAttributes.set_name("MyCustomGraph");
    EXPECT_EQ(graphAttributes.get_name(), "MyCustomGraph");

    graphAttributes.set_name("");
    EXPECT_EQ(graphAttributes.get_name(), "");

    const std::string longName = "VeryLongGraphNameThatShouldStillWorkProperly";
    graphAttributes.set_name(longName);
    EXPECT_EQ(graphAttributes.get_name(), longName);
}

TEST(TestGraphAttributes, SetComputeDataType)
{
    hipdnn_frontend::graph::GraphAttributes graphAttributes;

    graphAttributes.set_compute_data_type(hipdnn_frontend::DataType::FLOAT);
    EXPECT_EQ(graphAttributes.get_compute_data_type(), hipdnn_frontend::DataType::FLOAT);
}

TEST(TestGraphAttributes, SetIntermediateDataType)
{
    hipdnn_frontend::graph::GraphAttributes graphAttributes;

    graphAttributes.set_intermediate_data_type(hipdnn_frontend::DataType::FLOAT);
    EXPECT_EQ(graphAttributes.get_intermediate_data_type(), hipdnn_frontend::DataType::FLOAT);
}

TEST(TestGraphAttributes, SetIoDataType)
{
    hipdnn_frontend::graph::GraphAttributes graphAttributes;

    graphAttributes.set_io_data_type(hipdnn_frontend::DataType::HALF);
    EXPECT_EQ(graphAttributes.get_io_data_type(), hipdnn_frontend::DataType::HALF);
}

TEST(TestGraphAttributes, MethodChaining)
{
    hipdnn_frontend::graph::GraphAttributes graphAttributes;

    auto& ref1 = graphAttributes.set_name("ChainedGraph");
    auto& ref2 = ref1.set_compute_data_type(hipdnn_frontend::DataType::FLOAT);
    auto& ref3 = ref2.set_intermediate_data_type(hipdnn_frontend::DataType::HALF);
    const auto& ref4 = ref3.set_io_data_type(hipdnn_frontend::DataType::BFLOAT16);

    EXPECT_EQ(&graphAttributes, &ref1);
    EXPECT_EQ(&graphAttributes, &ref2);
    EXPECT_EQ(&graphAttributes, &ref3);
    EXPECT_EQ(&graphAttributes, &ref4);

    EXPECT_EQ(graphAttributes.get_name(), "ChainedGraph");
    EXPECT_EQ(graphAttributes.get_compute_data_type(), hipdnn_frontend::DataType::FLOAT);
    EXPECT_EQ(graphAttributes.get_intermediate_data_type(), hipdnn_frontend::DataType::HALF);
    EXPECT_EQ(graphAttributes.get_io_data_type(), hipdnn_frontend::DataType::BFLOAT16);
}

TEST(TestGraphAttributes, FillMissingPropertiesAllMissing)
{
    hipdnn_frontend::graph::GraphAttributes target;
    hipdnn_frontend::graph::GraphAttributes source;

    source.set_name("SourceGraph")
        .set_compute_data_type(hipdnn_frontend::DataType::FLOAT)
        .set_intermediate_data_type(hipdnn_frontend::DataType::HALF)
        .set_io_data_type(hipdnn_frontend::DataType::BFLOAT16);

    target.fill_missing_properties(source);

    EXPECT_EQ(target.get_name(), "SourceGraph");
    EXPECT_EQ(target.get_compute_data_type(), hipdnn_frontend::DataType::FLOAT);
    EXPECT_EQ(target.get_intermediate_data_type(), hipdnn_frontend::DataType::HALF);
    EXPECT_EQ(target.get_io_data_type(), hipdnn_frontend::DataType::BFLOAT16);
}

TEST(TestGraphAttributes, FillMissingPropertiesPartialMissing)
{
    hipdnn_frontend::graph::GraphAttributes target;
    hipdnn_frontend::graph::GraphAttributes source;

    target.set_name("TargetGraph").set_compute_data_type(hipdnn_frontend::DataType::DOUBLE);

    source.set_name("SourceGraph")
        .set_compute_data_type(hipdnn_frontend::DataType::FLOAT)
        .set_intermediate_data_type(hipdnn_frontend::DataType::HALF)
        .set_io_data_type(hipdnn_frontend::DataType::BFLOAT16);

    target.fill_missing_properties(source);

    EXPECT_EQ(target.get_name(), "TargetGraph");
    EXPECT_EQ(target.get_compute_data_type(), hipdnn_frontend::DataType::DOUBLE);

    EXPECT_EQ(target.get_intermediate_data_type(), hipdnn_frontend::DataType::HALF);
    EXPECT_EQ(target.get_io_data_type(), hipdnn_frontend::DataType::BFLOAT16);
}

TEST(TestGraphAttributes, FillMissingPropertiesNoneMissing)
{
    hipdnn_frontend::graph::GraphAttributes target;
    hipdnn_frontend::graph::GraphAttributes source;

    target.set_name("TargetGraph")
        .set_compute_data_type(hipdnn_frontend::DataType::DOUBLE)
        .set_intermediate_data_type(hipdnn_frontend::DataType::FLOAT)
        .set_io_data_type(hipdnn_frontend::DataType::INT32);

    source.set_name("SourceGraph")
        .set_compute_data_type(hipdnn_frontend::DataType::FLOAT)
        .set_intermediate_data_type(hipdnn_frontend::DataType::HALF)
        .set_io_data_type(hipdnn_frontend::DataType::BFLOAT16);

    target.fill_missing_properties(source);

    EXPECT_EQ(target.get_name(), "TargetGraph");
    EXPECT_EQ(target.get_compute_data_type(), hipdnn_frontend::DataType::DOUBLE);
    EXPECT_EQ(target.get_intermediate_data_type(), hipdnn_frontend::DataType::FLOAT);
    EXPECT_EQ(target.get_io_data_type(), hipdnn_frontend::DataType::INT32);
}

TEST(TestGraphAttributes, FillMissingPropertiesEmptyName)
{
    hipdnn_frontend::graph::GraphAttributes target;
    hipdnn_frontend::graph::GraphAttributes source;

    target.set_name("").set_compute_data_type(hipdnn_frontend::DataType::FLOAT);

    source.set_name("SourceGraph").set_compute_data_type(hipdnn_frontend::DataType::DOUBLE);

    target.fill_missing_properties(source);

    EXPECT_EQ(target.get_name(), "SourceGraph");
    EXPECT_EQ(target.get_compute_data_type(), hipdnn_frontend::DataType::FLOAT);
}

TEST(TestGraphAttributes, FillMissingPropertiesChaining)
{
    hipdnn_frontend::graph::GraphAttributes target;
    hipdnn_frontend::graph::GraphAttributes source;

    source.set_name("SourceGraph")
        .set_compute_data_type(hipdnn_frontend::DataType::FLOAT)
        .set_intermediate_data_type(hipdnn_frontend::DataType::HALF)
        .set_io_data_type(hipdnn_frontend::DataType::BFLOAT16);

    auto& ref = target.fill_missing_properties(source);
    EXPECT_EQ(&target, &ref);

    ref.set_name("ModifiedAfterFill");

    EXPECT_EQ(target.get_name(), "ModifiedAfterFill");
    EXPECT_EQ(target.get_compute_data_type(), hipdnn_frontend::DataType::FLOAT);
}
