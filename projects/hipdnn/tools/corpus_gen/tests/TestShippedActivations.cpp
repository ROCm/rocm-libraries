// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

/**
 * @file TestShippedActivations.cpp
 * @brief The parameterised forward activations (RELU6, LEAKY_RELU) through the shipped
 * declarations that read a pointwise mode: built where a forward activation is, refused by name
 * where a binary or backward node is.
 *
 * Every case parses whole shipped declarations from disk, past what a quick-tier unit test may
 * load, so this source is in the standard binary (test_categories.yaml).
 */

#include <gtest/gtest.h>

#include <hipdnn_corpus_gen/GraphBuilderRegistry.hpp>
#include <hipdnn_corpus_gen/ProblemSpace.hpp>

#include "OperationsDir.hpp"
#include <map>
#include <string>

namespace hipdnn_corpus_gen
{
namespace
{

const hipdnn_flatbuffers_sdk::data_objects::Graph* asGraph(const GraphBytes& bytes)
{
    return hipdnn_flatbuffers_sdk::data_objects::GetGraph(bytes.data());
}

TEST(TestShippedActivations, AUnaryNodeBuildsEachParameterisedActivationWithItsOneScalar)
{
    // The unary reader is a forward one: RELU6 and LEAKY_RELU are RELU_FWD with one scalar set.
    using namespace hipdnn_flatbuffers_sdk::data_objects;
    const auto metadata = test::shippedOperation("pointwise_unary");
    const auto build = [&metadata](const std::string& mode) {
        const ProblemPoint point{{"D0", int64_t{2}},
                                 {"D1", int64_t{64}},
                                 {"D2", int64_t{8}},
                                 {"D3", int64_t{8}},
                                 {"mode", mode},
                                 {"dtype", std::string("fp16")}};
        const auto built = buildGraphFor(metadata, point);
        EXPECT_TRUE(built.ok()) << mode << ": " << built.error;
        return built.bytes;
    };
    const auto relu6 = build("RELU6");
    ASSERT_FALSE(relu6.empty());
    const auto* clipped = asGraph(relu6)->nodes()->Get(0)->attributes_as_PointwiseAttributes();
    ASSERT_NE(clipped, nullptr);
    EXPECT_EQ(clipped->operation(), PointwiseMode::RELU_FWD);
    EXPECT_EQ(clipped->relu_upper_clip(), flatbuffers::Optional<float>(6.0F));
    EXPECT_FALSE(clipped->relu_lower_clip_slope().has_value());

    const auto leaky = build("LEAKY_RELU");
    ASSERT_FALSE(leaky.empty());
    const auto* sloped = asGraph(leaky)->nodes()->Get(0)->attributes_as_PointwiseAttributes();
    ASSERT_NE(sloped, nullptr);
    EXPECT_EQ(sloped->operation(), PointwiseMode::RELU_FWD);
    EXPECT_EQ(sloped->relu_lower_clip_slope(), flatbuffers::Optional<float>(0.1F));
    EXPECT_FALSE(sloped->relu_upper_clip().has_value());
}

TEST(TestShippedActivations, AParameterisedActivationReachesEveryFusedForwardActivation)
{
    // RELU6 and LEAKY_RELU are RELU_FWD with one scalar set; plain RELU_FWD sets none. The
    // shipped declarations do not list the two names, so the mode is put in the point.
    using namespace hipdnn_flatbuffers_sdk::data_objects;
    const ProblemPoint normPoint{{"N", int64_t{2}},
                                 {"C", int64_t{16}},
                                 {"H", int64_t{8}},
                                 {"W", int64_t{8}},
                                 {"D", int64_t{1}},
                                 {"spatial", std::string("2d")},
                                 {"fusion", std::string("activation")}};
    const std::map<std::string, ProblemPoint> fused{
        {"matmul_epilogue",
         {{"M", int64_t{64}},
          {"N", int64_t{64}},
          {"K", int64_t{64}},
          {"epilogue", std::string("bias_activation")}}},
        {"batchnorm_inference", normPoint},
        {"batchnorm_fwd_training", normPoint},
    };
    for(const auto& entry : fused)
    {
        const auto& operation = entry.first;
        const auto& numeric = entry.second;
        const auto metadata = test::shippedOperation(operation);
        const auto build = [&](const std::string& mode) {
            auto point = numeric;
            point["mode"] = mode;
            const auto built
                = buildGraphFor(metadata, test::withDefaultCategoricals(metadata, point));
            EXPECT_TRUE(built.ok()) << operation << " " << mode << ": " << built.error;
            return built.bytes;
        };
        // The graph's one RELU_FWD node, or null.
        const auto reluIn = [](const GraphBytes& bytes) -> const PointwiseAttributes* {
            if(bytes.empty())
            {
                return nullptr;
            }
            for(const auto* node : *asGraph(bytes)->nodes())
            {
                const auto* pointwise = node->attributes_as_PointwiseAttributes();
                if(pointwise != nullptr && pointwise->operation() == PointwiseMode::RELU_FWD)
                {
                    return pointwise;
                }
            }
            return nullptr;
        };
        SCOPED_TRACE(operation);
        const auto relu6 = build("RELU6");
        const auto* clipped = reluIn(relu6);
        ASSERT_NE(clipped, nullptr);
        EXPECT_EQ(clipped->relu_upper_clip(), flatbuffers::Optional<float>(6.0F));
        EXPECT_FALSE(clipped->relu_lower_clip_slope().has_value());

        const auto leaky = build("LEAKY_RELU");
        const auto* sloped = reluIn(leaky);
        ASSERT_NE(sloped, nullptr);
        EXPECT_EQ(sloped->relu_lower_clip_slope(), flatbuffers::Optional<float>(0.1F));
        EXPECT_FALSE(sloped->relu_upper_clip().has_value());

        const auto relu = build("RELU_FWD");
        const auto* plain = reluIn(relu);
        ASSERT_NE(plain, nullptr);
        EXPECT_FALSE(plain->relu_lower_clip().has_value());
        EXPECT_FALSE(plain->relu_upper_clip().has_value());
        EXPECT_FALSE(plain->relu_lower_clip_slope().has_value());
        EXPECT_FALSE(plain->swish_beta().has_value());
    }
}

TEST(TestShippedActivations, ABinaryOrBackwardNodeRefusesAForwardActivationByName)
{
    // A binary or activation-backward node cannot carry RELU6's clip or LEAKY_RELU's slope;
    // building plain ReLU in their place would file it under the wrong name.
    const std::map<std::string, ProblemPoint> readers{
        {"pointwise",
         {{"D0", int64_t{2}}, {"D1", int64_t{64}}, {"D2", int64_t{8}}, {"D3", int64_t{8}}}},
        {"batchnorm_activation_bwd",
         {{"N", int64_t{2}},
          {"C", int64_t{16}},
          {"H", int64_t{8}},
          {"W", int64_t{8}},
          {"D", int64_t{1}},
          {"spatial", std::string("2d")}}},
    };
    for(const auto& [operation, numeric] : readers)
    {
        const auto metadata = test::shippedOperation(operation);
        EXPECT_TRUE(buildGraphFor(metadata, test::withDefaultCategoricals(metadata, numeric)).ok())
            << operation << " at its default mode";
        for(const std::string mode : {"RELU6", "LEAKY_RELU"})
        {
            auto point = numeric;
            point["mode"] = mode;
            const auto built
                = buildGraphFor(metadata, test::withDefaultCategoricals(metadata, point));
            EXPECT_FALSE(built.ok()) << operation << " built " << mode;
            EXPECT_NE(built.error.find("'" + mode + "'"), std::string::npos)
                << operation << ": " << built.error;
        }
    }
}

} // namespace
} // namespace hipdnn_corpus_gen
