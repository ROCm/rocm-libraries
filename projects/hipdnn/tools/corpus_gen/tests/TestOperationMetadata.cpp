// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

/**
 * @file TestOperationMetadata.cpp
 * @brief Covers the declared problem space and the argument mapping (RFC 0019.13 §4).
 *
 * A mapping written against a different parameterization still builds a graph from stale
 * defaults, mislabelled; §4.4 guards that. Uses §4.2's LayerNorm example verbatim.
 */

#include <gtest/gtest.h>

#include <hipdnn_corpus_gen/ArgumentResolver.hpp>
#include <hipdnn_corpus_gen/OperationMetadata.hpp>

#include <nlohmann/json.hpp>

#include <string>
#include <vector>

namespace hipdnn_corpus_gen
{
namespace
{

/// RFC 0019.13 §4.2's worked example, verbatim.
nlohmann::json layernormMetadata()
{
    return nlohmann::json::parse(R"({
      "schema_version": "1.0",
      "operation": "layernorm_fwd",
      "display_name": "LayerNorm Forward",
      "parameters": {
        "batch":         { "type": "int64" },
        "seq_len":       { "type": "int64" },
        "hidden_dim":    { "type": "int64" },
        "dtype":         { "type": "enum", "values": ["fp32", "fp16", "bf16"] },
        "forward_phase": { "type": "enum", "values": ["INFERENCE", "TRAINING"] }
      },
      "stratification_axis": "working_set",
      "regimes": {
        "hidden_dim": { "parameter": "hidden_dim", "buckets": [768, 1024, 4096] },
        "batch":      { "parameter": "batch", "buckets": [1, 4, 16] }
      },
      "graph_builder": {
        "function": "createValidLayernormFpropGraph",
        "source": "hipdnn_test_sdk/utilities/FlatbufferGraphTestUtils.hpp",
        "arguments": [
          { "name": "dims", "kind": "expr",
            "value": ["$q.batch", "$q.seq_len", "$q.hidden_dim"] },
          { "name": "strides", "kind": "strides_of", "of": "dims" },
          { "name": "inputDataType", "kind": "dtype_of", "source": "$q.dtype" },
          { "name": "computeDataType", "kind": "dtype_of", "source": "$q.dtype" }
        ]
      }
    })");
}

} // namespace

TEST(TestOperationMetadata, LoadsTheWorkedExampleFromTheSpecification)
{
    const auto load = parseOperationMetadata(layernormMetadata());

    ASSERT_TRUE(load.ok()) << (load.errors.empty() ? "" : load.errors.front());
    const auto& metadata = *load.metadata;

    EXPECT_EQ(metadata.operation, "layernorm_fwd");
    EXPECT_EQ(metadata.stratificationAxis, "working_set");
    EXPECT_EQ(metadata.parameters.size(), 5U);
    EXPECT_EQ(metadata.graphBuilder.function, "createValidLayernormFpropGraph");
    EXPECT_EQ(metadata.graphBuilder.arguments.size(), 4U);
}

TEST(TestOperationMetadata, EnumeratesTheCategoricalParametersAndNotTheNumericOnes)
{
    // dtype is part of the problem space, not a kernel property.
    const auto load = parseOperationMetadata(layernormMetadata());
    ASSERT_TRUE(load.ok());

    const auto* dtype = load.metadata->find("dtype");
    ASSERT_NE(dtype, nullptr);
    EXPECT_EQ(dtype->enumerable().size(), 3U);

    const auto* batch = load.metadata->find("batch");
    ASSERT_NE(batch, nullptr);
    EXPECT_TRUE(batch->enumerable().empty()) << "a numeric dimension is searched, not enumerated";
    EXPECT_FALSE(batch->range.has_value())
        << "§4.3.2: numeric dimensions are not bounded by authored ranges";
}

TEST(TestOperationMetadata, RejectsABuilderWrittenAgainstADifferentParameterization)
{
    // §4.4 check 2: otherwise this loads and builds from a default the mapping never overrides.
    auto broken = layernormMetadata();
    broken["graph_builder"]["arguments"][0]["value"] = {"$q.batch", "$q.sequence_length"};

    const auto load = parseOperationMetadata(broken);

    EXPECT_FALSE(load.ok());
    ASSERT_FALSE(load.errors.empty());
    EXPECT_NE(load.errors.front().find("sequence_length"), std::string::npos);
}

TEST(TestOperationMetadata, RejectsAForwardStridesReference)
{
    // Arguments resolve in declaration order; caught at load, not as a rank-zero tensor later.
    auto broken = layernormMetadata();
    broken["graph_builder"]["arguments"][1]["of"] = "not_yet_declared";

    const auto load = parseOperationMetadata(broken);

    EXPECT_FALSE(load.ok());
    EXPECT_NE(load.errors.front().find("not_yet_declared"), std::string::npos);
}

TEST(TestOperationMetadata, RejectsAnUnpermittedStratificationAxis)
{
    // §4.3.4 permits three axes; an unknown one would stratify nothing.
    auto broken = layernormMetadata();
    broken["stratification_axis"] = "flops";

    EXPECT_FALSE(parseOperationMetadata(broken).ok());
    EXPECT_TRUE(isPermittedStratificationAxis("arithmetic_intensity"));
    EXPECT_TRUE(isPermittedStratificationAxis("reduction_ratio"));
}

TEST(TestOperationMetadata, RejectsARegimeOverAnUndeclaredParameter)
{
    auto broken = layernormMetadata();
    broken["regimes"]["typo"] = {{"parameter", "hidden_size"}, {"buckets", {1, 2}}};

    const auto load = parseOperationMetadata(broken);
    EXPECT_FALSE(load.ok());
}

TEST(TestOperationMetadata, ResolvesTheWorkedExamplesArguments)
{
    const auto load = parseOperationMetadata(layernormMetadata());
    ASSERT_TRUE(load.ok());

    const ProblemPoint point{{"batch", int64_t{4}},
                             {"seq_len", int64_t{512}},
                             {"hidden_dim", int64_t{1024}},
                             {"dtype", std::string("fp16")},
                             {"forward_phase", std::string("TRAINING")}};

    const auto resolved = resolveArguments(load.metadata->graphBuilder, point);
    ASSERT_TRUE(resolved.ok()) << resolved.error;
    ASSERT_EQ(resolved.arguments.size(), 4U);

    EXPECT_EQ(std::get<std::vector<int64_t>>(resolved.arguments[0].value),
              (std::vector<int64_t>{4, 512, 1024}));

    // Row-major over the dims resolved immediately before, per §4.3.6.
    EXPECT_EQ(std::get<std::vector<int64_t>>(resolved.arguments[1].value),
              (std::vector<int64_t>{int64_t{512} * 1024, 1024, 1}));

    EXPECT_EQ(std::get<std::string>(resolved.arguments[2].value), "fp16");
    EXPECT_EQ(std::get<std::string>(resolved.arguments[3].value), "fp16");
}

TEST(TestOperationMetadata, RefusesToResolveAPointMissingAParameter)
{
    // Never defaulted: the graph would disagree with the row that labels it.
    const auto load = parseOperationMetadata(layernormMetadata());
    ASSERT_TRUE(load.ok());

    const ProblemPoint incomplete{{"batch", int64_t{4}}, {"seq_len", int64_t{512}}};
    const auto resolved = resolveArguments(load.metadata->graphBuilder, incomplete);

    EXPECT_FALSE(resolved.ok());
    EXPECT_NE(resolved.error.find("hidden_dim"), std::string::npos);
}

TEST(TestOperationMetadata, StridesOfIsRowMajorForAnyRank)
{
    // `strides_of` (§4.3.6) resolves through the data SDK's packed strides.
    using hipdnn_data_sdk::utilities::generateStrides;
    EXPECT_EQ(generateStrides({2, 3, 4}), (std::vector<int64_t>{12, 4, 1}));
    EXPECT_EQ(generateStrides({5}), (std::vector<int64_t>{1}));
    EXPECT_EQ(generateStrides({2, 1, 4, 1}), (std::vector<int64_t>{4, 4, 1, 1}));
}

TEST(TestOperationMetadata, DefaultsToZerosWhenNoContentsAreDeclared)
{
    // Correct whenever the work is fixed by shape.
    const auto load = parseOperationMetadata(layernormMetadata());
    ASSERT_TRUE(load.ok());
    EXPECT_TRUE(load.metadata->variantPack.empty());
}

TEST(TestOperationMetadata, ReadsDeclaredTensorContents)
{
    // MoE routing lives in first_token_offset's contents, not in any dimension.
    auto metadata = layernormMetadata();
    metadata["parameters"]["num_experts"] = {{"type", "int64"}};
    metadata["parameters"]["skew"] = {{"type", "enum"}, {"values", {"uniform", "imbalanced"}}};
    metadata["variant_pack"]
        = nlohmann::json::array({{{"tensor", "first_token_offset"},
                                  {"fill", "routing_offsets"},
                                  {"arguments", {"$q.num_experts", "$q.skew"}}},
                                 {{"tensor", "token_index"},
                                  {"fill", "expert_assignment"},
                                  {"arguments", {"$q.num_experts"}}}});

    const auto load = parseOperationMetadata(metadata);

    ASSERT_TRUE(load.ok()) << (load.errors.empty() ? "" : load.errors.front());
    ASSERT_EQ(load.metadata->variantPack.size(), 2U);
    EXPECT_EQ(load.metadata->variantPack[0].tensor, "first_token_offset");
    EXPECT_EQ(load.metadata->variantPack[0].kind, FillKind::ROUTING_OFFSETS);
    EXPECT_EQ(load.metadata->variantPack[0].arguments.size(), 2U);
}

TEST(TestOperationMetadata, RefusesAnUnknownFillRatherThanDefaultingToZeros)
{
    // Zeros would benchmark a routing the corpus never asked for.
    auto metadata = layernormMetadata();
    metadata["variant_pack"]
        = nlohmann::json::array({{{"tensor", "x"}, {"fill", "gaussian_with_outliers"}}});

    const auto load = parseOperationMetadata(metadata);

    EXPECT_FALSE(load.ok());
    EXPECT_NE(load.errors.front().find("gaussian_with_outliers"), std::string::npos);
}

TEST(TestOperationMetadata, RefusesAFillOverAnUndeclaredParameter)
{
    auto metadata = layernormMetadata();
    metadata["variant_pack"] = nlohmann::json::array(
        {{{"tensor", "x"}, {"fill", "routing_offsets"}, {"arguments", {"$q.experts"}}}});

    EXPECT_FALSE(parseOperationMetadata(metadata).ok());
}

TEST(TestOperationMetadata, ExpressesAConvolutionsOutputExtent)
{
    // Conv's output extent needs real arithmetic, evaluated by the shared §6.2 interpreter.
    const auto metadata = parseOperationMetadata(nlohmann::json::parse(R"({
      "schema_version": "1.0",
      "operation": "conv_fwd",
      "parameters": {
        "N": { "type": "int64" }, "C": { "type": "int64" }, "K": { "type": "int64" },
        "H": { "type": "int64" }, "W": { "type": "int64" },
        "R": { "type": "int64" }, "S": { "type": "int64" },
        "pad_h": { "type": "int64" }, "stride_h": { "type": "int64" },
        "dilation_h": { "type": "int64" },
        "dtype": { "type": "enum", "values": ["fp32", "fp16"] }
      },
      "stratification_axis": "arithmetic_intensity",
      "regimes": {},
      "graph_builder": {
        "function": "createValidConvFwdGraph",
        "source": "hipdnn_test_sdk/utilities/FlatbufferGraphTestUtils.hpp",
        "arguments": [
          { "name": "yDims", "kind": "expr", "value": [
              "$q.N",
              "$q.K",
              { "+": [ { "/": [ { "-": [ { "-": [ { "+": ["$q.H", { "*": [2, "$q.pad_h"] }] },
                                                  { "*": ["$q.dilation_h",
                                                          { "-": ["$q.R", 1] }] } ] },
                                        1 ] },
                                "$q.stride_h" ] },
                       1 ] }
          ] }
        ]
      }
    })"));

    ASSERT_TRUE(metadata.ok()) << (metadata.errors.empty() ? "" : metadata.errors.front());

    // (224 + 2*3 - 1*(7-1) - 1)/2 + 1 = 112. ResNet50 conv1.
    const ProblemPoint resnetConv1{{"N", int64_t{64}},
                                   {"C", int64_t{3}},
                                   {"K", int64_t{64}},
                                   {"H", int64_t{224}},
                                   {"W", int64_t{224}},
                                   {"R", int64_t{7}},
                                   {"S", int64_t{7}},
                                   {"pad_h", int64_t{3}},
                                   {"stride_h", int64_t{2}},
                                   {"dilation_h", int64_t{1}},
                                   {"dtype", std::string("fp16")}};

    const auto resolved = resolveArguments(metadata.metadata->graphBuilder, resnetConv1);
    ASSERT_TRUE(resolved.ok()) << resolved.error;
    EXPECT_EQ(std::get<std::vector<int64_t>>(resolved.arguments[0].value),
              (std::vector<int64_t>{64, 64, 112}));
}

TEST(TestOperationMetadata, ANestedExpressionsVariablesAreStillChecked)
{
    // §4.4 check 2 must see variables nested inside an expression.
    const auto broken = nlohmann::json::parse(R"({
      "schema_version": "1.0",
      "operation": "conv_fwd",
      "parameters": { "H": { "type": "int64" } },
      "stratification_axis": "working_set",
      "regimes": {},
      "graph_builder": { "function": "b", "source": "x.hpp", "arguments": [
        { "name": "dims", "kind": "expr",
          "value": [ { "+": [ { "*": [2, "$q.heigth"] }, 1 ] } ] } ] }
    })");

    const auto load = parseOperationMetadata(broken);
    EXPECT_FALSE(load.ok());
    EXPECT_NE(load.errors.front().find("heigth"), std::string::npos);
}

namespace
{

/// An operation with a kernel pool; `catalog` is spliced in as its `kernel_catalog` block.
nlohmann::json catalogMetadata(const nlohmann::json& catalog)
{
    auto declaration = nlohmann::json::parse(R"({
      "schema_version": "1.0",
      "operation": "sdpa_fwd",
      "parameters": {
        "batch":     { "type": "int64" },
        "is_causal": { "type": "bool" },
        "scale":     { "type": "float64" },
        "alignment": { "type": "enum", "values": ["top_left", "bottom_right"] },
        "dtype":     { "type": "enum", "values": ["bf16", "fp16"] }
      },
      "stratification_axis": "working_set",
      "regimes": {},
      "graph_builder": { "function": "b", "source": "x.hpp", "arguments": [] }
    })");
    declaration["kernel_catalog"] = catalog;
    return declaration;
}

} // namespace

TEST(TestOperationMetadata, AConstantAnswersForAParameterThePackVocabularyHasNoFieldFor)
{
    // rocKE's dense packs omit the causal anchor (always top-left); a constant supplies it.
    const auto load = parseOperationMetadata(catalogMetadata(nlohmann::json::parse(R"({
      "metadata": { "batch": "batch", "is_causal": "causal" },
      "constants": { "alignment": "top_left", "batch_size_hint": 0 }
    })")));

    // `batch_size_hint` is undeclared: a constant for an undeclared parameter is a typo.
    EXPECT_FALSE(load.ok());
    EXPECT_NE(load.errors.front().find("batch_size_hint"), std::string::npos)
        << load.errors.front();
}

TEST(TestOperationMetadata, AConstantIsTypedAgainstItsParameterAtLoad)
{
    // Typed at load: point construction has no error channel.
    const auto wrongType = [](const char* json) {
        const auto load = parseOperationMetadata(catalogMetadata(nlohmann::json::parse(json)));
        EXPECT_FALSE(load.ok()) << json;
        return load.ok() ? std::string{} : load.errors.front();
    };

    EXPECT_NE(wrongType(R"({"metadata": {"batch": "batch"}, "constants": {"is_causal": 1}})")
                  .find("not a boolean"),
              std::string::npos);
    EXPECT_NE(wrongType(R"({"metadata": {"batch": "batch"}, "constants": {"scale": "half"}})")
                  .find("not a number"),
              std::string::npos);
    EXPECT_NE(wrongType(R"({"metadata": {"batch": "batch"}, "constants": {"alignment": "middle"}})")
                  .find("not one of its declared values"),
              std::string::npos);

    const auto load = parseOperationMetadata(catalogMetadata(nlohmann::json::parse(R"({
      "metadata": { "batch": "batch" },
      "constants": { "is_causal": true, "scale": 0.125, "alignment": "bottom_right" }
    })")));
    ASSERT_TRUE(load.ok()) << (load.errors.empty() ? "" : load.errors.front());

    const auto& constants = load.metadata->kernelCatalog.constants;
    EXPECT_TRUE(std::get<bool>(constants.at("is_causal")));
    EXPECT_DOUBLE_EQ(std::get<double>(constants.at("scale")), 0.125);
    EXPECT_EQ(std::get<std::string>(constants.at("alignment")), "bottom_right");
}

TEST(TestOperationMetadata, AConstantMayNotOverrideWhatAPackActuallySaid)
{
    // A constant must not replace a geometry field the pack actually supplies.
    const auto load = parseOperationMetadata(catalogMetadata(nlohmann::json::parse(R"({
      "metadata": { "batch": "batch", "is_causal": "causal" },
      "constants": { "is_causal": true }
    })")));

    EXPECT_FALSE(load.ok());
    EXPECT_NE(load.errors.front().find("which it also reads from the pack"), std::string::npos)
        << load.errors.front();
}

TEST(TestOperationMetadata, AConditionalDimsElementIsOmittedWhenItsConditionIsFalse)
{
    // One declaration, two ranks: D is present for 3-D problems and absent for 2-D ones.
    auto declaration = layernormMetadata();
    declaration["parameters"]["spatial"] = {{"type", "enum"}, {"values", {"2d", "3d"}}};
    declaration["graph_builder"]["arguments"][0]["value"]
        = nlohmann::json::array({"$q.batch",
                                 {{"when", {{"==", {"$q.spatial", "3d"}}}}, {"value", 7}},
                                 "$q.seq_len",
                                 "$q.hidden_dim"});
    const auto load = parseOperationMetadata(declaration);
    ASSERT_TRUE(load.ok()) << (load.errors.empty() ? "" : load.errors.front());

    ProblemPoint point{{"batch", int64_t{4}},
                       {"seq_len", int64_t{512}},
                       {"hidden_dim", int64_t{1024}},
                       {"dtype", std::string("fp16")},
                       {"forward_phase", std::string("TRAINING")},
                       {"spatial", std::string("3d")}};
    auto resolved = resolveArguments(load.metadata->graphBuilder, point);
    ASSERT_TRUE(resolved.ok()) << resolved.error;
    EXPECT_EQ(std::get<std::vector<int64_t>>(resolved.arguments[0].value),
              (std::vector<int64_t>{4, 7, 512, 1024}));

    point["spatial"] = std::string("2d");
    resolved = resolveArguments(load.metadata->graphBuilder, point);
    ASSERT_TRUE(resolved.ok()) << resolved.error;
    EXPECT_EQ(std::get<std::vector<int64_t>>(resolved.arguments[0].value),
              (std::vector<int64_t>{4, 512, 1024}));
}

TEST(TestOperationMetadata, AWeightMustNameADeclaredValueAndBePositive)
{
    // A weight that names nothing, or that cannot be a frequency, would otherwise be ignored and
    // leave the corpus at equal shares while the declaration says otherwise.
    const auto errorFor = [](const std::string& parameter) {
        auto declaration = layernormMetadata();
        declaration["parameters"]["dtype"] = nlohmann::json::parse(parameter);
        const auto load = parseOperationMetadata(declaration);
        return load.errors.empty() ? std::string() : load.errors.front();
    };

    EXPECT_TRUE(errorFor(R"({"type": "enum", "values": ["fp32", "fp16"],
                             "weights": {"fp32": 2, "fp16": 1}})")
                    .empty());
    EXPECT_NE(errorFor(R"({"type": "enum", "values": ["fp32", "fp16"],
                           "weights": {"bf16": 2}})")
                  .find("undeclared value 'bf16'"),
              std::string::npos);
    EXPECT_NE(errorFor(R"({"type": "enum", "values": ["fp32", "fp16"],
                           "weights": {"fp32": 0}})")
                  .find("above 0"),
              std::string::npos);
    EXPECT_NE(errorFor(R"({"type": "enum", "values": ["fp32", "fp16"],
                           "weights": {"fp32": -1}})")
                  .find("above 0"),
              std::string::npos);
    EXPECT_NE(errorFor(R"({"type": "int64", "weights": {"1": 2}})").find("not an enum"),
              std::string::npos);
}

TEST(TestOperationMetadata, WeightErrorsNameTheParameterAndValue)
{
    const auto firstError = [](const std::string& weights) {
        auto declaration = layernormMetadata();
        declaration["parameters"]["dtype"] = nlohmann::json::parse(
            R"({"type": "enum", "values": ["fp32", "fp16"], "weights": )" + weights + "}");
        const auto load = parseOperationMetadata(declaration);
        return load.errors.empty() ? std::string() : load.errors.front();
    };

    EXPECT_EQ(firstError(R"({"bogus": 1})"), "parameter 'dtype' weights undeclared value 'bogus'");
    EXPECT_EQ(firstError(R"({"fp32": 0})"),
              "parameter 'dtype' weight for 'fp32' must be a number above 0");
}

TEST(TestOperationMetadata, AValueWithoutAWeightWeighsOneAndWeightsAreRelativeToTheirMean)
{
    auto declaration = layernormMetadata();
    declaration["parameters"]["dtype"] = nlohmann::json::parse(
        R"({"type": "enum", "values": ["fp32", "fp16", "bf16"], "weights": {"fp32": 4}})");
    const auto load = parseOperationMetadata(declaration);
    ASSERT_TRUE(load.ok()) << (load.errors.empty() ? "" : load.errors.front());

    const auto* dtype = load.metadata->find("dtype");
    ASSERT_NE(dtype, nullptr);
    // 4, 1, 1: the mean is 2, so fp32 is twice as common as average and the others half.
    EXPECT_DOUBLE_EQ(dtype->relativeWeight("fp32"), 2.0);
    EXPECT_DOUBLE_EQ(dtype->relativeWeight("fp16"), 0.5);
    EXPECT_DOUBLE_EQ(load.metadata->find("forward_phase")->relativeWeight("TRAINING"), 1.0);
}

TEST(TestOperationMetadata, AModelShapeDefaultMustBeADeclaredValueOfAnEnumParameter)
{
    const auto errorFor = [](const std::string& defaults) {
        auto declaration = layernormMetadata();
        declaration["model_shape_defaults"] = nlohmann::json::parse(defaults);
        const auto load = parseOperationMetadata(declaration);
        return load.errors.empty() ? std::string() : load.errors.front();
    };

    EXPECT_TRUE(errorFor(R"({"dtype": "fp32"})").empty());
    EXPECT_NE(errorFor(R"({"dtype": "fp8"})").find("a value it does not declare"),
              std::string::npos);
    EXPECT_NE(errorFor(R"({"nothing": "fp32"})").find("not a declared enum parameter"),
              std::string::npos);
    EXPECT_NE(errorFor(R"({"batch": "1"})").find("not a declared enum parameter"),
              std::string::npos);
}

TEST(TestOperationMetadata, ADtypeMapRespellsTheSourcesValuesForItsOwnArgumentOnly)
{
    // inputDataType is argument 2 and computeDataType 3 of the worked example.
    auto declaration = layernormMetadata();
    declaration["graph_builder"]["arguments"][2]["map"] = {{"fp16", "bf16"}, {"fp32", "fp16"}};
    const auto load = parseOperationMetadata(declaration);
    ASSERT_TRUE(load.ok()) << (load.errors.empty() ? "" : load.errors.front());
    const auto& arguments = load.metadata->graphBuilder.arguments;
    EXPECT_EQ(arguments[2].dtypeMap,
              (std::map<std::string, std::string>{{"fp16", "bf16"}, {"fp32", "fp16"}}));
    EXPECT_TRUE(arguments[3].dtypeMap.empty());

    const auto spelled = [&load](const char* dtype, size_t argument) {
        const auto resolved
            = resolveArguments(load.metadata->graphBuilder,
                               ProblemPoint{{"batch", int64_t{4}},
                                            {"seq_len", int64_t{512}},
                                            {"hidden_dim", int64_t{1024}},
                                            {"dtype", std::string(dtype)},
                                            {"forward_phase", std::string("TRAINING")}});
        EXPECT_TRUE(resolved.ok()) << resolved.error;
        return std::get<std::string>(resolved.arguments[argument].value);
    };
    EXPECT_EQ(spelled("fp16", 2), "bf16");
    EXPECT_EQ(spelled("fp32", 2), "fp16");
    EXPECT_EQ(spelled("bf16", 2), "bf16") << "a value the map does not list is its own spelling";
    EXPECT_EQ(spelled("fp16", 3), "fp16") << "the map belongs to one argument";
}

TEST(TestOperationMetadata, ADtypeMapThatCouldNotApplyIsRefusedAtLoad)
{
    const auto errorFor = [](size_t argument, const nlohmann::json& map) {
        auto declaration = layernormMetadata();
        declaration["graph_builder"]["arguments"][argument]["map"] = map;
        const auto load = parseOperationMetadata(declaration);
        return load.errors.empty() ? std::string() : load.errors.front();
    };

    // A value the source does not declare would never match, and read as a typo that changes
    // nothing.
    EXPECT_NE(errorFor(2, {{"fp64", "bf16"}}).find("does not declare"), std::string::npos);
    // A target that is not a name, and a map on an argument that is not dtype_of.
    EXPECT_NE(errorFor(2, {{"fp16", 3}}).find("not a dtype name"), std::string::npos);
    EXPECT_NE(errorFor(2, nlohmann::json::array()).find("'map'"), std::string::npos);
    EXPECT_NE(errorFor(0, {{"fp16", "bf16"}}).find("'map'"), std::string::npos);
}

TEST(TestOperationMetadata, ALetResolvesBeforeTheArgumentsAndReadsTheLetsBeforeIt)
{
    // A width several arguments share is declared once; a later let may build on an earlier one.
    auto declaration = layernormMetadata();
    declaration["graph_builder"]["let"] = nlohmann::json::parse(R"([
      { "name": "tokens", "value": { "*": ["$q.batch", "$q.seq_len"] } },
      { "name": "rows", "value": { "*": ["$let.tokens", 2] } }
    ])");
    declaration["graph_builder"]["arguments"][0]["value"]
        = nlohmann::json::array({"$let.tokens", "$q.hidden_dim"});
    declaration["graph_builder"]["arguments"].push_back(
        {{"name", "rowDims"},
         {"kind", "expr"},
         {"value", nlohmann::json::array({"$let.rows", "$let.tokens"})}});
    const auto load = parseOperationMetadata(declaration);
    ASSERT_TRUE(load.ok()) << (load.errors.empty() ? "" : load.errors.front());

    const ProblemPoint point{{"batch", int64_t{4}},
                             {"seq_len", int64_t{512}},
                             {"hidden_dim", int64_t{1024}},
                             {"dtype", std::string("fp16")},
                             {"forward_phase", std::string("TRAINING")}};
    const auto resolved = resolveArguments(load.metadata->graphBuilder, point);
    ASSERT_TRUE(resolved.ok()) << resolved.error;
    EXPECT_EQ(std::get<std::vector<int64_t>>(resolved.find("dims")->value),
              (std::vector<int64_t>{2048, 1024}));
    EXPECT_EQ(std::get<std::vector<int64_t>>(resolved.find("strides")->value),
              (std::vector<int64_t>{1024, 1}));
    EXPECT_EQ(std::get<std::vector<int64_t>>(resolved.find("rowDims")->value),
              (std::vector<int64_t>{4096, 2048}));
}

TEST(TestOperationMetadata, ALetReferenceThatCannotResolveIsRefusedAtLoad)
{
    // Lets resolve in declaration order, so a let may read only the lets before it: a later one
    // (or itself, the only way to write a cycle) would be unbound when it resolves.
    const auto errorFor = [](const char* lets, const char* dims) {
        auto declaration = layernormMetadata();
        declaration["graph_builder"]["let"] = nlohmann::json::parse(lets);
        declaration["graph_builder"]["arguments"][0]["value"] = nlohmann::json::parse(dims);
        const auto load = parseOperationMetadata(declaration);
        return load.errors.empty() ? std::string() : load.errors.front();
    };
    const auto* dims = R"(["$let.a", "$q.hidden_dim"])";

    EXPECT_EQ(errorFor(R"([{ "name": "a", "value": "$q.batch" }])", dims), "");
    // An argument reading a let nobody declares.
    EXPECT_NE(errorFor(R"([{ "name": "a", "value": "$q.batch" }])", R"(["$let.b"])").find("$let.b"),
              std::string::npos);
    // A forward reference, and a let reading itself.
    EXPECT_NE(errorFor(R"([{ "name": "a", "value": { "+": ["$let.b", 1] } },
                           { "name": "b", "value": "$q.batch" }])",
                       dims)
                  .find("not declared before"),
              std::string::npos);
    EXPECT_NE(errorFor(R"([{ "name": "a", "value": { "+": ["$let.a", 1] } }])", dims)
                  .find("not declared before"),
              std::string::npos);
    // A let over an undeclared parameter, and one declared twice.
    EXPECT_NE(errorFor(R"([{ "name": "a", "value": "$q.sequence_length" }])", dims)
                  .find("sequence_length"),
              std::string::npos);
    EXPECT_NE(
        errorFor(R"([{ "name": "a", "value": "$q.batch" }, { "name": "a", "value": 1 }])", dims)
            .find("twice"),
        std::string::npos);
}

TEST(TestOperationMetadata, ASameAsArgumentCopiesAnEarlierArgumentAndRefusesALaterOne)
{
    // A gradient laid out as its input: one declaration, so the two cannot drift apart.
    auto declaration = layernormMetadata();
    auto& arguments = declaration["graph_builder"]["arguments"];
    arguments.push_back({{"name", "gradDims"}, {"kind", "same_as"}, {"of", "dims"}});
    arguments.push_back({{"name", "gradStrides"}, {"kind", "same_as"}, {"of", "strides"}});
    const auto load = parseOperationMetadata(declaration);
    ASSERT_TRUE(load.ok()) << (load.errors.empty() ? "" : load.errors.front());

    const ProblemPoint point{{"batch", int64_t{4}},
                             {"seq_len", int64_t{512}},
                             {"hidden_dim", int64_t{1024}},
                             {"dtype", std::string("fp16")},
                             {"forward_phase", std::string("TRAINING")}};
    const auto resolved = resolveArguments(load.metadata->graphBuilder, point);
    ASSERT_TRUE(resolved.ok()) << resolved.error;
    EXPECT_EQ(std::get<std::vector<int64_t>>(resolved.find("gradDims")->value),
              (std::vector<int64_t>{4, 512, 1024}));
    EXPECT_EQ(std::get<std::vector<int64_t>>(resolved.find("gradStrides")->value),
              (std::vector<int64_t>{int64_t{512} * 1024, 1024, 1}));

    // Arguments resolve in declaration order: a copy of a later one is caught at load.
    auto forward = layernormMetadata();
    auto& forwardArguments = forward["graph_builder"]["arguments"];
    forwardArguments.insert(
        forwardArguments.begin(),
        nlohmann::json{{"name", "gradDims"}, {"kind", "same_as"}, {"of", "dims"}});
    const auto refused = parseOperationMetadata(forward);
    EXPECT_FALSE(refused.ok());
    ASSERT_FALSE(refused.errors.empty());
    EXPECT_NE(refused.errors.front().find("same_as 'dims'"), std::string::npos)
        << refused.errors.front();
}

} // namespace hipdnn_corpus_gen
