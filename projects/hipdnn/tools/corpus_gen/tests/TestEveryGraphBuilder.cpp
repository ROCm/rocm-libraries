// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

/**
 * @file TestEveryGraphBuilder.cpp
 * @brief Drives every registered builder through the registry, not just the shipped ones.
 *
 * Most builders have no shipped declaration, so each case is a synthetic one naming a single
 * builder. Checks: it builds, the buffer verifies, tensor and node counts match, the declared
 * dtype reaches the header, and tensor uids are distinct.
 */

#include <gtest/gtest.h>

#include <hipdnn_corpus_gen/GraphBuilderRegistry.hpp>
#include <hipdnn_corpus_gen/ProblemSpace.hpp>
#include <hipdnn_flatbuffers_sdk/data_objects/node_operands_generated.h>

#include <nlohmann/json.hpp>

#include "OperationsDir.hpp"
#include <algorithm>
#include <array>
#include <map>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace hipdnn_corpus_gen
{
namespace
{

namespace fb = hipdnn_flatbuffers_sdk::data_objects;

using Ints = std::vector<int64_t>;

/// A constant vector argument -- dims, strides, padding, a window.
nlohmann::json ints(const std::string& name, const Ints& values)
{
    return {{"name", name}, {"kind", "constant"}, {"constant", values}};
}

/// A constant scalar argument of any JSON type.
nlohmann::json scalar(const std::string& name, const nlohmann::json& value)
{
    return {{"name", name}, {"kind", "constant"}, {"constant", value}};
}

/// `<role>Dims` and `<role>Strides` for one tensor role, as the tensorRole helper expects.
void addRole(nlohmann::json& arguments, const std::string& role)
{
    arguments.push_back(ints(role + "Dims", Ints{2, 4}));
    arguments.push_back(ints(role + "Strides", Ints{4, 1}));
}

/// One builder, the arguments it needs, and how many tensors it should write.
struct BuilderCase
{
    std::string function;
    std::vector<std::string> roles; ///< tensor roles taking <role>Dims/<role>Strides
    std::vector<nlohmann::json> extra; ///< everything else the adapter reads
    size_t tensors = 0;

    /// Tensors this builder types independently of the operands, by name.
    ///
    /// Per builder, not global: exempting "scale" everywhere would skip layernorm's scale,
    /// which does take the declared type.
    std::set<std::string> foreignTypes;

    /// Nodes the graph holds: one for every builder but a fusion.
    size_t nodes = 1;
};

nlohmann::json declarationFor(const BuilderCase& builder)
{
    nlohmann::json arguments = nlohmann::json::array();
    for(const auto& role : builder.roles)
    {
        addRole(arguments, role);
    }
    for(const auto& argument : builder.extra)
    {
        arguments.push_back(argument);
    }
    // Non-default, so an adapter that ignores it fails.
    arguments.push_back(scalar("dataType", "half"));

    return nlohmann::json{{"schema_version", "1.0"},
                          {"operation", builder.function},
                          {"parameters", {{"placeholder", {{"type", "int64"}}}}},
                          {"stratification_axis", "working_set"},
                          {"regimes", nlohmann::json::object()},
                          {"graph_builder",
                           {{"function", builder.function},
                            {"source", "hipdnn_corpus_gen/GraphBuilders.hpp"},
                            {"arguments", arguments}}}};
}

/// Geometry shared by the three convolution directions and the two resample ones.
std::vector<nlohmann::json> convGeometry()
{
    return {ints("prePadding", {0, 0}),
            ints("postPadding", {0, 0}),
            ints("convStrides", {1, 1}),
            ints("convDilation", {1, 1})};
}

std::vector<nlohmann::json> resampleGeometry()
{
    return {ints("window", {2, 2}),
            ints("poolStrides", {2, 2}),
            ints("prePadding", {0, 0}),
            ints("postPadding", {0, 0})};
}

std::vector<nlohmann::json> withGeometry(std::vector<nlohmann::json> head,
                                         const std::vector<nlohmann::json>& geometry)
{
    head.insert(head.end(), geometry.begin(), geometry.end());
    return head;
}

/// Every builder the registry knows, with the arguments its adapter actually reads.
///
/// Tensor counts are the builder's own addTensor calls, so a dropped operand fails here.
std::vector<BuilderCase> everyBuilder()
{
    return {
        {"convolutionForward", {"x", "w", "y"}, convGeometry(), 3, {}},
        {"convolutionBackwardData", {"dy", "w", "dx"}, convGeometry(), 3, {}},
        {"convolutionBackwardWeights", {"x", "dy", "dw"}, convGeometry(), 3, {}},
        {"convolutionBiasActivation",
         {"x", "w", "bias", "y"},
         [] {
             auto extra = convGeometry();
             extra.push_back(scalar("mode", "RELU_FWD"));
             return extra;
         }(),
         6,
         {"conv_out", "bias_out"},
         3},
        {"matmul", {"a", "b", "c"}, {}, 3, {}},
        {"matmulEpilogue",
         {"a", "b", "c", "bias"},
         {scalar("epilogue", "bias_activation"), scalar("mode", "RELU_FWD")},
         6,
         {"matmul_out", "bias_out"},
         3},
        {"blockScaledMatmul",
         {"a", "aScale", "b", "bScale", "c"},
         {scalar("scaleDataType", "fp8_e8m0"),
          scalar("outputDataType", "fp16"),
          nlohmann::json{{"name", "blockSize"}, {"kind", "constant"}, {"constant", 32}}},
         7,
         {"aScale", "bScale", "c", "a_dequantized", "b_dequantized"},
         3},
        {"pointwiseBinary",
         {},
         {ints("dims", {2, 4}), ints("strides", {4, 1}), scalar("mode", "ADD")},
         3,
         {}},
        {"pointwiseUnary",
         {},
         {ints("dims", {2, 4}), ints("strides", {4, 1}), scalar("mode", "RELU_FWD")},
         2,
         {}},
        {"reduction",
         {"in", "out"},
         {scalar("mode", "ADD"), scalar("deterministic", false)},
         2,
         {}},
        {"layernormForward",
         {},
         {ints("dims", {2, 4}), ints("strides", {4, 1}), scalar("normalizedDimCount", 1)},
         5,
         {"epsilon"}},
        {"rmsNormForward", {}, {ints("dims", {2, 4}), ints("strides", {4, 1})}, 4, {"epsilon"}},
        {"layernormForward",
         {},
         {ints("dims", {2, 4}),
          ints("strides", {4, 1}),
          scalar("normalizedDimCount", 1),
          scalar("phase", "training")},
         7,
         {"epsilon", "mean", "invVariance"}},
        {"rmsNormForward",
         {},
         {ints("dims", {2, 4}), ints("strides", {4, 1}), scalar("phase", "training")},
         5,
         {"epsilon", "invRms"}},
        {"sdpaForward", {"q", "k", "v", "o"}, {scalar("causalMask", true)}, 4, {}},
        {"sdpaBackward",
         {"q", "k", "v", "o", "dO", "stats", "dq", "dk", "dv"},
         {scalar("causalMask", true)},
         9,
         {}},
        {"layernormBackward",
         {"dy", "x", "scale", "dx", "dscale", "dbias"},
         {scalar("normalizedDimCount", 1)},
         6,
         {}},
        {"rmsNormBackward", {"dy", "x", "scale", "invRms", "dx", "dscale"}, {}, 6, {}},
        {"layernormBackward",
         {"dy", "x", "scale", "dx", "dscale", "dbias", "mean", "invVariance"},
         {scalar("normalizedDimCount", 1)},
         8,
         {}},
        {"batchnormForwardTraining",
         {"x", "scale", "bias", "epsilon", "y", "mean", "invVariance"},
         {},
         7,
         {"epsilon"}},
        {"batchnormInference", {"x", "mean", "invVariance", "scale", "bias", "y"}, {}, 6, {}},
        {"batchnormInferenceActivationBackward",
         {"x", "mean", "invVariance", "scale", "bias", "dy", "dx", "dscale", "dbias"},
         {scalar("mode", "RELU_BWD")},
         11,
         {"bn_out", "dy_bn"},
         3},
        {"batchnormBackward", {"dy", "x", "scale", "dx", "dscale", "dbias"}, {}, 6, {}},
        {"batchnormBackward",
         {"dy", "x", "scale", "dx", "dscale", "dbias", "mean", "invVariance"},
         {},
         8,
         {}},
        {"resampleForward",
         {"x", "y"},
         withGeometry({scalar("resampleMode", "MAXPOOL"), scalar("paddingMode", "ZERO_PAD")},
                      resampleGeometry()),
         2,
         {}},
        {"resampleBackward",
         {"dy", "dx"},
         withGeometry({scalar("resampleMode", "MAXPOOL"), scalar("paddingMode", "ZERO_PAD")},
                      resampleGeometry()),
         2,
         {}},
        {"blockScaleQuantize",
         {"x", "y", "scale"},
         {scalar("blockSize", 32), scalar("transpose", false), scalar("scaleDataType", "float")},
         3,
         {"scale"}},
        {"moeGroupedMatmul",
         {"token", "weight", "firstTokenOffset", "output"},
         {scalar("moeMode", "NONE"), scalar("topK", 2), scalar("offsetDataType", "int32")},
         4,
         {"firstTokenOffset"}},
        {"moeGroupedMatmulBackward",
         {"dOutput", "token", "firstTokenOffset", "dWeight"},
         {scalar("offsetDataType", "int32")},
         4,
         {"firstTokenOffset"}},
    };
}

const fb::Graph* asGraph(const builders::GraphBytes& bytes)
{
    flatbuffers::Verifier verifier(bytes.data(), bytes.size());
    return fb::VerifyGraphBuffer(verifier) ? fb::GetGraph(bytes.data()) : nullptr;
}

} // namespace

TEST(TestEveryGraphBuilder, EveryBuilderBuildsAReadableGraph)
{
    for(const auto& builder : everyBuilder())
    {
        const auto parsed = parseOperationMetadata(declarationFor(builder));
        ASSERT_TRUE(parsed.ok()) << builder.function << ": "
                                 << (parsed.errors.empty() ? "" : parsed.errors.front());

        const auto built
            = buildGraphFor(*parsed.metadata, ProblemPoint{{"placeholder", int64_t{1}}});
        ASSERT_TRUE(built.ok()) << builder.function << ": " << built.error;

        // Verified, not merely non-empty.
        const auto* graph = asGraph(built.bytes);
        ASSERT_NE(graph, nullptr) << builder.function << " produced an unreadable buffer";
        ASSERT_NE(graph->tensors(), nullptr) << builder.function << " wrote no tensors";
        EXPECT_EQ(graph->tensors()->size(), builder.tensors)
            << builder.function << " wrote a different number of tensors than it declares";
        ASSERT_NE(graph->nodes(), nullptr);
        EXPECT_EQ(graph->nodes()->size(), builder.nodes)
            << builder.function << " built the wrong number of nodes";
    }
}

TEST(TestEveryGraphBuilder, EveryBuilderGivesItsTensorsDistinctUids)
{
    // Shared uids would alias two buffers.
    for(const auto& builder : everyBuilder())
    {
        const auto parsed = parseOperationMetadata(declarationFor(builder));
        ASSERT_TRUE(parsed.ok()) << builder.function;
        const auto built
            = buildGraphFor(*parsed.metadata, ProblemPoint{{"placeholder", int64_t{1}}});
        ASSERT_TRUE(built.ok()) << builder.function << ": " << built.error;

        const auto* graph = asGraph(built.bytes);
        ASSERT_NE(graph, nullptr);

        std::set<int64_t> uids;
        for(const auto* tensor : *graph->tensors())
        {
            EXPECT_TRUE(uids.insert(tensor->uid()).second)
                << builder.function << " reuses tensor uid " << tensor->uid();
        }
        EXPECT_EQ(uids.size(), builder.tensors) << builder.function;
    }
}

TEST(TestEveryGraphBuilder, EveryBuilderPropagatesTheDeclaredDataType)
{
    // A builder that hardcodes float would mislabel every row's dtype.
    for(const auto& builder : everyBuilder())
    {
        const auto parsed = parseOperationMetadata(declarationFor(builder));
        ASSERT_TRUE(parsed.ok()) << builder.function;
        const auto built
            = buildGraphFor(*parsed.metadata, ProblemPoint{{"placeholder", int64_t{1}}});
        ASSERT_TRUE(built.ok()) << builder.function << ": " << built.error;

        const auto* graph = asGraph(built.bytes);
        ASSERT_NE(graph, nullptr);
        EXPECT_EQ(graph->io_data_type(), fb::DataType::HALF)
            << builder.function << " did not carry the declared dtype into the graph header";

        for(const auto* tensor : *graph->tensors())
        {
            const auto name = tensor->name() == nullptr ? std::string() : tensor->name()->str();
            if(builder.foreignTypes.count(name) == 1)
            {
                continue;
            }
            EXPECT_EQ(tensor->data_type(), fb::DataType::HALF)
                << builder.function << " tensor '" << name << "' has the wrong element type";
        }
    }
}

TEST(TestEveryGraphBuilder, EveryRegisteredBuilderIsCoveredByThisFile)
{
    std::set<std::string> covered;
    for(const auto& builder : everyBuilder())
    {
        covered.insert(builder.function);
    }

    for(const auto& name : registeredBuilders())
    {
        EXPECT_EQ(covered.count(name), 1U) << name << " is registered but has no case here";
    }
}

TEST(TestEveryGraphBuilder, AnAdapterMissingAnArgumentSaysWhichOne)
{
    // This is how a mistyped declaration is diagnosed.
    for(const auto& builder : everyBuilder())
    {
        if(builder.roles.empty())
        {
            continue;
        }
        auto declaration = declarationFor(builder);
        auto& arguments = declaration["graph_builder"]["arguments"];

        const auto dropped = builder.roles.front() + "Dims";
        for(auto it = arguments.begin(); it != arguments.end(); ++it)
        {
            if((*it)["name"] == dropped)
            {
                arguments.erase(it);
                break;
            }
        }

        const auto parsed = parseOperationMetadata(declaration);
        ASSERT_TRUE(parsed.ok()) << builder.function;
        const auto built
            = buildGraphFor(*parsed.metadata, ProblemPoint{{"placeholder", int64_t{1}}});

        EXPECT_FALSE(built.ok()) << builder.function << " built a graph without " << dropped;
        EXPECT_FALSE(built.error.empty()) << builder.function << " refused without saying why";
    }
}

namespace
{

/// One shape every form is built at: GQA, causal, fp16.
constexpr int64_t BATCH = 2;
constexpr int64_t HEADS = 4;
constexpr int64_t HEADS_KV = 2;
constexpr int64_t SEQLEN_Q = 16;
constexpr int64_t SEQLEN_K = 32;
constexpr int64_t HEAD_DIM = 64;

ProblemPoint formPoint(const OperationMetadata& metadata,
                       const std::string& form,
                       bool stats = true,
                       const std::string& dtype = "fp16")
{
    return test::withDefaultCategoricals(metadata,
                                         ProblemPoint{{"batch", BATCH},
                                                      {"heads", HEADS},
                                                      {"heads_kv", HEADS_KV},
                                                      {"seqlen_q", SEQLEN_Q},
                                                      {"seqlen_k", SEQLEN_K},
                                                      {"head_dim", HEAD_DIM},
                                                      {"is_causal", true},
                                                      {"generate_stats", stats},
                                                      {"dtype", dtype},
                                                      {"form", form}});
}

/// What an SDPA node binds, as the generated `node_operands::visit` reports it for either
/// direction: its tensor operands by role with their uids, and the scalar attributes it sets. A
/// bool is listed only when true (the visitor reports an unset one at its default).
struct Operands
{
    std::map<std::string, int64_t> tensors;
    std::set<std::string> scalars;

    void tensor(std::string_view role, int64_t uid, bool /*workDataDependent*/)
    {
        tensors[std::string(role)] = uid;
    }

    void scalar(std::string_view name, int64_t /*value*/)
    {
        scalars.emplace(name);
    }

    void scalar(std::string_view name, double /*value*/)
    {
        scalars.emplace(name);
    }

    void scalar(std::string_view name, bool value)
    {
        if(value)
        {
            scalars.emplace(name);
        }
    }

    std::set<std::string> roles() const
    {
        std::set<std::string> roles;
        for(const auto& entry : tensors)
        {
            roles.insert(entry.first);
        }
        return roles;
    }
};

Operands operandsOf(const fb::Graph& graph)
{
    Operands bound;
    const auto* node = graph.nodes()->Get(0);
    if(const auto* forward = node->attributes_as_SdpaAttributes())
    {
        fb::node_operands::visit(*forward, bound);
    }
    else if(const auto* backward = node->attributes_as_SdpaBackwardAttributes())
    {
        fb::node_operands::visit(*backward, bound);
    }
    return bound;
}

/// What a form changes about the plain graph's node, and how many tensors its graph holds
/// (statistics included for the forward; the backward's nine roles always). A direction that
/// does not build the form has 0 tensors. The backward-only roles and scalars are added on top of
/// the shared ones for the backward (its ragged form carries the lengths the forward's does not).
struct FormExpectation
{
    std::string form;
    std::set<std::string> addedRoles;
    std::set<std::string> addedScalars;
    std::set<std::string> removedScalars;
    size_t forwardTensors;
    size_t backwardTensors;
    std::set<std::string> backwardAddedRoles;
    std::set<std::string> backwardAddedScalars;
};

std::vector<FormExpectation> formExpectations()
{
    return {
        {"plain", {}, {}, {}, 5, 9, {}, {}},
        {"scale_unset", {}, {}, {"attn_scale_value"}, 5, 9, {}, {}},
        {"scale_tensor", {"scale"}, {}, {"attn_scale_value"}, 6, 10, {}, {}},
        {"dropout", {"seed", "offset"}, {"dropout_probability"}, {}, 7, 11, {}, {}},
        {"padded", {"seq_len_q", "seq_len_kv"}, {"padding_mask"}, {}, 7, 11, {}, {}},
        // The offsets go on the tensors, not the node; the backward also binds the lengths.
        {"ragged", {}, {}, {}, 7, 13, {"seq_len_q", "seq_len_kv"}, {"padding_mask"}},
        {"bias", {"attn_mask"}, {}, {}, 6, 10, {}, {}},
        // A learned per-head bias and its gradient: the backward's own.
        {"dbias", {"attn_mask", "dbias"}, {}, {}, 0, 11, {}, {}},
        {"sink", {"sink_token"}, {}, {}, 6, 10, {}, {}},
        {"dsink", {"sink_token", "dsink_token"}, {}, {}, 0, 11, {}, {}},
        {"alibi", {}, {"alibi_mask"}, {}, 5, 9, {}, {}},
        // K and V paged through two tables, with the lengths a paged graph requires.
        {"paged",
         {"seq_len_q", "seq_len_kv", "page_table_k", "page_table_v"},
         {"padding_mask", "max_seq_len_kv"},
         {},
         9,
         0,
         {},
         {}},
    };
}

const fb::TensorAttributes* tensorWithUid(const fb::Graph& graph, std::optional<int64_t> uid)
{
    if(!uid.has_value())
    {
        return nullptr;
    }
    for(const auto* tensor : *graph.tensors())
    {
        if(tensor->uid() == *uid)
        {
            return tensor;
        }
    }
    return nullptr;
}

std::vector<int64_t> dimsOf(const fb::TensorAttributes* tensor)
{
    return tensor == nullptr ? std::vector<int64_t>{}
                             : std::vector<int64_t>(tensor->dims()->begin(), tensor->dims()->end());
}

BuildResult buildForm(const OperationMetadata& metadata,
                      const std::string& form,
                      bool stats = true,
                      const std::string& dtype = "fp16")
{
    return buildGraphFor(metadata, formPoint(metadata, form, stats, dtype));
}

} // namespace

namespace
{

/// Builds every form @p operation declares and checks that its node binds exactly the plain
/// node's operands and scalars, changed as the form says, over @p baseRoles.
void expectEveryFormBindsExactlyItsOptionalFields(const std::string& operation,
                                                  const std::set<std::string>& baseRoles)
{
    const bool backward = operation == "sdpa_bwd";
    const auto metadata = test::shippedOperation(operation);
    const auto* form = metadata.find("form");
    ASSERT_NE(form, nullptr) << operation;
    const auto tensorsOf = [backward](const FormExpectation& expected) {
        return backward ? expected.backwardTensors : expected.forwardTensors;
    };

    // The declared forms are the ones this direction builds: a new one needs an expectation here.
    std::set<std::string> buildable;
    for(const auto& expected : formExpectations())
    {
        if(tensorsOf(expected) != 0)
        {
            buildable.insert(expected.form);
        }
    }
    EXPECT_EQ(std::set<std::string>(form->values.begin(), form->values.end()), buildable)
        << operation;

    const auto plainBuilt = buildForm(metadata, "plain");
    ASSERT_TRUE(plainBuilt.ok()) << plainBuilt.error;
    const auto plain = operandsOf(*asGraph(plainBuilt.bytes));
    EXPECT_EQ(plain.roles(), baseRoles) << operation;
    ASSERT_EQ(plain.scalars.count("attn_scale_value"), 1U) << operation;

    for(const auto& expected : formExpectations())
    {
        if(tensorsOf(expected) == 0)
        {
            continue;
        }
        const auto built = buildForm(metadata, expected.form);
        ASSERT_TRUE(built.ok()) << operation << " " << expected.form << ": " << built.error;
        const auto* graph = asGraph(built.bytes);
        ASSERT_NE(graph, nullptr) << expected.form;
        const auto bound = operandsOf(*graph);

        auto roles = baseRoles;
        roles.insert(expected.addedRoles.begin(), expected.addedRoles.end());
        auto scalars = plain.scalars;
        for(const auto& name : expected.removedScalars)
        {
            scalars.erase(name);
        }
        scalars.insert(expected.addedScalars.begin(), expected.addedScalars.end());
        if(backward)
        {
            roles.insert(expected.backwardAddedRoles.begin(), expected.backwardAddedRoles.end());
            scalars.insert(expected.backwardAddedScalars.begin(),
                           expected.backwardAddedScalars.end());
        }

        EXPECT_EQ(bound.roles(), roles) << operation << " " << expected.form;
        EXPECT_EQ(bound.scalars, scalars) << operation << " " << expected.form;
        EXPECT_EQ(graph->tensors()->size(), tensorsOf(expected))
            << operation << " " << expected.form;
    }
}

} // namespace

TEST(TestSdpaForms, EveryForwardFormBindsExactlyItsOptionalFields)
{
    expectEveryFormBindsExactlyItsOptionalFields("sdpa_fwd", {"q", "k", "v", "o", "stats"});
}

TEST(TestSdpaForms, EveryBackwardFormBindsExactlyItsOptionalFields)
{
    // The backward has its own forms (dbias, sink, dsink) and none of the forward's paging.
    expectEveryFormBindsExactlyItsOptionalFields(
        "sdpa_bwd", {"q", "k", "v", "o", "do", "stats", "dq", "dk", "dv"});
}

TEST(TestSdpaForms, ThePlainFormIsTheGraphTheDeclarationAlwaysBuilt)
{
    // No optional tensor, the stated scale: byte for byte what the builder writes given only
    // the operands, as it did before forms existed, and for each of the types declared before
    // the fp8 ones (no descale, and O in the inputs' type).
    const auto metadata = test::shippedOperation("sdpa_fwd");
    const auto tensor
        = [](int64_t uid, const char* name, Ints dims, Ints strides, fb::DataType type) {
              builders::TensorSpec spec;
              spec.uid = uid;
              spec.name = name;
              spec.dims = std::move(dims);
              spec.strides = std::move(strides);
              spec.dataType = type;
              return spec;
          };
    for(const auto& [declared, type] :
        std::vector<std::pair<std::string, fb::DataType>>{{"fp16", fb::DataType::HALF},
                                                          {"bf16", fb::DataType::BFLOAT16},
                                                          {"fp32", fb::DataType::FLOAT}})
    {
        const auto q = tensor(1,
                              "q",
                              {BATCH, HEADS, SEQLEN_Q, HEAD_DIM},
                              {SEQLEN_Q * HEADS * HEAD_DIM, HEAD_DIM, HEADS * HEAD_DIM, 1},
                              type);
        const auto k = tensor(2,
                              "k",
                              {BATCH, HEADS_KV, SEQLEN_K, HEAD_DIM},
                              {SEQLEN_K * HEADS_KV * HEAD_DIM, HEAD_DIM, HEADS_KV * HEAD_DIM, 1},
                              type);
        auto v = k;
        v.uid = 3;
        v.name = "v";
        auto o = q;
        o.uid = 4;
        o.name = "o";
        const auto stats = tensor(5,
                                  "stats",
                                  {BATCH, HEADS, SEQLEN_Q, 1},
                                  {HEADS * SEQLEN_Q, SEQLEN_Q, 1, 1},
                                  fb::DataType::FLOAT);
        builders::SdpaOptions options;
        options.causalMask = true;
        options.generateStats = true;
        options.attnScale = 0.125F; // rsqrt(64)
        const builders::GraphTypes types{type, fb::DataType::FLOAT, fb::DataType::FLOAT};

        const auto built = buildForm(metadata, "plain", true, declared);
        ASSERT_TRUE(built.ok()) << declared << ": " << built.error;
        EXPECT_EQ(built.bytes, builders::sdpaForward(q, k, v, o, options, types, stats))
            << declared;
    }
}

TEST(TestSdpaForms, TheScaleTensorIsAScalarPassByValueWhoseDefaultIsTheStatedScale)
{
    const auto built = buildForm(test::shippedOperation("sdpa_fwd"), "scale_tensor");
    ASSERT_TRUE(built.ok()) << built.error;
    const auto* graph = asGraph(built.bytes);
    const auto* attributes = graph->nodes()->Get(0)->attributes_as_SdpaAttributes();
    const auto* scale = tensorWithUid(*graph, attributes->scale_tensor_uid());
    ASSERT_NE(scale, nullptr);

    EXPECT_EQ(dimsOf(scale), (Ints{1, 1, 1, 1}));
    EXPECT_EQ(scale->data_type(), fb::DataType::FLOAT);
    EXPECT_TRUE(scale->is_runtime_pass_by_value());
    ASSERT_EQ(scale->value_type(), fb::TensorValue::Float32Value);
    EXPECT_FLOAT_EQ(scale->value_as_Float32Value()->value(), 0.125F);
}

TEST(TestSdpaForms, DropoutCarriesItsRateAndInt64SeedAndOffsetTensors)
{
    const auto built = buildForm(test::shippedOperation("sdpa_fwd"), "dropout");
    ASSERT_TRUE(built.ok()) << built.error;
    const auto* graph = asGraph(built.bytes);
    const auto* attributes = graph->nodes()->Get(0)->attributes_as_SdpaAttributes();

    ASSERT_TRUE(attributes->dropout_probability().has_value());
    EXPECT_FLOAT_EQ(attributes->dropout_probability().value(), 0.1F);
    for(const auto uid : {attributes->seed_tensor_uid(), attributes->offset_tensor_uid()})
    {
        const auto* tensor = tensorWithUid(*graph, uid);
        ASSERT_NE(tensor, nullptr);
        EXPECT_EQ(dimsOf(tensor), (Ints{1, 1, 1, 1}));
        EXPECT_EQ(tensor->data_type(), fb::DataType::INT64);
    }
    EXPECT_NE(attributes->seed_tensor_uid().value(), attributes->offset_tensor_uid().value());
}

TEST(TestSdpaForms, PaddedNamesBothLengthsAsInt32OnePerBatch)
{
    for(const auto& operation : {"sdpa_fwd", "sdpa_bwd"})
    {
        const auto built = buildForm(test::shippedOperation(operation), "padded");
        ASSERT_TRUE(built.ok()) << operation << ": " << built.error;
        const auto* graph = asGraph(built.bytes);
        const auto bound = operandsOf(*graph);
        for(const auto* role : {"seq_len_q", "seq_len_kv"})
        {
            ASSERT_EQ(bound.tensors.count(role), 1U) << operation << " " << role;
            const auto* tensor = tensorWithUid(*graph, bound.tensors.at(role));
            ASSERT_NE(tensor, nullptr) << operation;
            EXPECT_EQ(dimsOf(tensor), (Ints{BATCH, 1, 1, 1})) << operation;
            EXPECT_EQ(tensor->data_type(), fb::DataType::INT32) << operation;
        }
    }
}

TEST(TestSdpaForms, TheBiasTakesQsTypeAndOneScorePerQueryAndKey)
{
    for(const auto& operation : {"sdpa_fwd", "sdpa_bwd"})
    {
        const auto built = buildForm(test::shippedOperation(operation), "bias");
        ASSERT_TRUE(built.ok()) << operation << ": " << built.error;
        const auto* graph = asGraph(built.bytes);
        const auto bound = operandsOf(*graph);
        ASSERT_EQ(bound.tensors.count("attn_mask"), 1U) << operation;
        const auto* bias = tensorWithUid(*graph, bound.tensors.at("attn_mask"));
        ASSERT_NE(bias, nullptr) << operation;
        EXPECT_EQ(dimsOf(bias), (Ints{1, 1, SEQLEN_Q, SEQLEN_K})) << operation;
        EXPECT_EQ(bias->data_type(), fb::DataType::HALF) << operation;
    }
}

namespace
{

/// The additive bias tensor of the graph @p built, or null when it binds none.
const fb::TensorAttributes* biasTensor(const BuildResult& built)
{
    const auto* graph = asGraph(built.bytes);
    const auto bound = operandsOf(*graph);
    const auto found = bound.tensors.find("attn_mask");
    return found == bound.tensors.end() ? nullptr : tensorWithUid(*graph, found->second);
}

Ints stridesOf(const fb::TensorAttributes* tensor)
{
    return tensor == nullptr ? Ints{} : Ints(tensor->strides()->begin(), tensor->strides()->end());
}

} // namespace

TEST(TestSdpaForms, TheDefaultBiasIsOneQsTypedPlaneWithPackedStrides)
{
    const auto metadata = test::shippedOperation("sdpa_fwd");
    const auto defaulted = buildForm(metadata, "bias");
    ASSERT_TRUE(defaulted.ok()) << defaulted.error;
    const auto* bias = biasTensor(defaulted);
    ASSERT_NE(bias, nullptr);
    EXPECT_EQ(dimsOf(bias), (Ints{1, 1, SEQLEN_Q, SEQLEN_K}));
    EXPECT_EQ(stridesOf(bias), (Ints{SEQLEN_Q * SEQLEN_K, SEQLEN_Q * SEQLEN_K, SEQLEN_K, 1}));
    EXPECT_EQ(bias->data_type(), fb::DataType::HALF);

    // The declared defaults are today's: the first value of each facet, and what a model-shapes
    // file without the column reads.
    for(const auto& [name, value] :
        std::map<std::string, std::string>{{"bias_dtype", "same"}, {"bias_shape", "plane"}})
    {
        const auto* parameter = metadata.find(name);
        ASSERT_NE(parameter, nullptr) << name;
        EXPECT_EQ(parameter->values.front(), value) << name;
        ASSERT_EQ(metadata.modelShapeDefaults.count(name), 1U) << name;
        EXPECT_EQ(metadata.modelShapeDefaults.at(name), ParameterValue{value}) << name;
    }

    // A declaration that never heard of the dtype choice builds the same bytes, so an existing
    // declaration (and its corpus ids) is untouched.
    auto without = test::shippedOperation("sdpa_fwd");
    auto& arguments = without.graphBuilder.arguments;
    arguments.erase(std::remove_if(arguments.begin(),
                                   arguments.end(),
                                   [](const BuilderArgument& argument) {
                                       return argument.name == "biasDtype";
                                   }),
                    arguments.end());
    const auto unaware = buildForm(without, "bias");
    ASSERT_TRUE(unaware.ok()) << unaware.error;
    EXPECT_EQ(unaware.bytes, defaulted.bytes);
    // Whatever dtype the point says: with no argument to read it, the bias keeps Q's type.
    auto fp32Point = formPoint(without, "bias");
    fp32Point["bias_dtype"] = std::string("fp32");
    const auto ignored = buildGraphFor(without, fp32Point);
    ASSERT_TRUE(ignored.ok()) << ignored.error;
    EXPECT_EQ(ignored.bytes, defaulted.bytes);
}

TEST(TestSdpaForms, EveryBiasShapeIsBuiltAtItsDeclaredExtentsRowMajor)
{
    const auto metadata = test::shippedOperation("sdpa_fwd");
    const auto* declared = metadata.find("bias_shape");
    ASSERT_NE(declared, nullptr);
    const std::map<std::string, Ints> shapes{{"plane", {1, 1, SEQLEN_Q, SEQLEN_K}},
                                             {"full", {BATCH, HEADS, SEQLEN_Q, SEQLEN_K}},
                                             {"per_batch", {BATCH, 1, SEQLEN_Q, SEQLEN_K}},
                                             {"per_head", {1, HEADS, SEQLEN_Q, SEQLEN_K}},
                                             {"key_row", {1, 1, 1, SEQLEN_K}}};
    ASSERT_EQ(declared->values.size(), shapes.size()) << "a bias shape untested";
    for(const auto& entry : shapes)
    {
        const auto& name = entry.first;
        const auto& dims = entry.second;
        auto point = formPoint(metadata, "bias");
        point["bias_shape"] = name;
        const auto built = buildGraphFor(metadata, point);
        ASSERT_TRUE(built.ok()) << name << ": " << built.error;
        const auto* bias = biasTensor(built);
        ASSERT_NE(bias, nullptr) << name;
        EXPECT_EQ(dimsOf(bias), dims) << name;
        EXPECT_EQ(stridesOf(bias),
                  (Ints{dims[1] * dims[2] * dims[3], dims[2] * dims[3], dims[3], 1}))
            << name;
        EXPECT_EQ(bias->data_type(), fb::DataType::HALF) << name;
    }
}

TEST(TestSdpaForms, AFloatBiasIsFloatWhateverQsTypeWhileTheDefaultFollowsQ)
{
    const auto metadata = test::shippedOperation("sdpa_fwd");
    const std::map<std::string, fb::DataType> followsQ{{"fp16", fb::DataType::HALF},
                                                       {"bf16", fb::DataType::BFLOAT16},
                                                       {"fp32", fb::DataType::FLOAT},
                                                       {"fp8_e4m3_fnuz", fb::DataType::BFLOAT16}};
    for(const auto& entry : followsQ)
    {
        const auto& dtype = entry.first;
        const auto same = buildForm(metadata, "bias", true, dtype);
        ASSERT_TRUE(same.ok()) << dtype << ": " << same.error;
        ASSERT_NE(biasTensor(same), nullptr) << dtype;
        EXPECT_EQ(biasTensor(same)->data_type(), entry.second) << dtype;

        auto point = formPoint(metadata, "bias", true, dtype);
        point["bias_dtype"] = std::string("fp32");
        const auto fp32 = buildGraphFor(metadata, point);
        ASSERT_TRUE(fp32.ok()) << dtype << ": " << fp32.error;
        ASSERT_NE(biasTensor(fp32), nullptr) << dtype;
        EXPECT_EQ(biasTensor(fp32)->data_type(), fb::DataType::FLOAT) << dtype;
        // Only the bias moved: the graph's type, and every other tensor's, are as they were.
        EXPECT_EQ(asGraph(fp32.bytes)->io_data_type(), asGraph(same.bytes)->io_data_type())
            << dtype;
        std::map<int64_t, fb::DataType> typeByUid;
        for(const auto* tensor : *asGraph(same.bytes)->tensors())
        {
            typeByUid[tensor->uid()] = tensor->data_type();
        }
        for(const auto* tensor : *asGraph(fp32.bytes)->tensors())
        {
            if(tensor->uid() == biasTensor(fp32)->uid())
            {
                continue;
            }
            ASSERT_EQ(typeByUid.count(tensor->uid()), 1U) << dtype << " " << tensor->name()->str();
            EXPECT_EQ(tensor->data_type(), typeByUid.at(tensor->uid()))
                << dtype << " " << tensor->name()->str();
        }
    }
}

TEST(TestSdpaForms, ABiasDtypeThatIsNeitherSameNorFloatIsRefusedRatherThanReadAsSame)
{
    // A spelling the adapter does not know would otherwise build a Q-typed bias under a label that
    // says something else.
    const auto metadata = test::shippedOperation("sdpa_fwd");
    auto point = formPoint(metadata, "bias");
    point["bias_dtype"] = std::string("nope");
    const auto built = buildGraphFor(metadata, point);
    EXPECT_FALSE(built.ok());
    EXPECT_NE(built.error.find("biasDtype"), std::string::npos) << built.error;
}

TEST(TestSdpaForms, TheBiasFacetsAndTheBatchSliceAreDeclaredOnlyWhereTheyAreDistinctGraphs)
{
    const auto metadata = test::shippedOperation("sdpa_fwd");
    const auto admits = [&metadata](ProblemPoint point,
                                    const std::string& form,
                                    const std::string& facet,
                                    const std::string& value) {
        point["form"] = form;
        point[facet] = value;
        return detail::satisfiesConstraints(metadata, point);
    };
    const auto base = formPoint(metadata, "bias");
    const auto with = [&base](const char* name, int64_t value) {
        auto point = base;
        point[name] = value;
        return point;
    };

    // Only the bias form reads the dtype and the shape; every other form holds the defaults.
    EXPECT_TRUE(admits(base, "bias", "bias_dtype", "fp32"));
    EXPECT_TRUE(admits(base, "bias", "bias_shape", "full"));
    for(const std::string form : {"plain", "scale_unset", "dropout", "padded", "sink"})
    {
        EXPECT_TRUE(admits(base, form, "bias_shape", "plane")) << form;
        EXPECT_FALSE(admits(base, form, "bias_dtype", "fp32")) << form;
        EXPECT_FALSE(admits(base, form, "bias_shape", "key_row")) << form;
    }

    // An axis of extent 1 makes a shape alias another, so it is declared under one name only.
    EXPECT_TRUE(admits(base, "bias", "bias_shape", "per_batch"));
    EXPECT_FALSE(admits(with("batch", 1), "bias", "bias_shape", "per_batch"));
    EXPECT_FALSE(admits(with("batch", 1), "bias", "bias_shape", "full"));
    EXPECT_TRUE(admits(with("batch", 1), "bias", "bias_shape", "per_head"));
    auto oneHead = with("heads", 1);
    oneHead["heads_kv"] = int64_t{1};
    EXPECT_FALSE(admits(oneHead, "bias", "bias_shape", "per_head"));
    EXPECT_FALSE(admits(oneHead, "bias", "bias_shape", "full"));
    EXPECT_TRUE(admits(oneHead, "bias", "bias_shape", "per_batch"));
    // Multi-query attention (4 query heads over 1 key/value head) has more than one query head, so
    // per_head is a distinct bias there: the rule reads heads, not heads_kv.
    EXPECT_TRUE(admits(with("heads_kv", 1), "bias", "bias_shape", "per_head"));
    EXPECT_TRUE(admits(base, "bias", "bias_shape", "key_row"));
    EXPECT_FALSE(admits(with("seqlen_q", 1), "bias", "bias_shape", "key_row"));
    EXPECT_TRUE(admits(with("seqlen_q", 1), "bias", "bias_shape", "plane"));

    // One batch has no gap to leave, so batch_slice is bshd there.
    EXPECT_TRUE(admits(base, "plain", "layout", "batch_slice"));
    EXPECT_FALSE(admits(with("batch", 1), "plain", "layout", "batch_slice"));
    EXPECT_FALSE(admits(base, "ragged", "layout", "batch_slice"));
}

namespace
{

/// A sink's declared type (sink_dtype) beside Q's: cuDNN's FLOAT sink, and the model-dtype sinks
/// the frontend accepts equal to Q's type.
struct SinkType
{
    const char* dtype;
    const char* sinkDtype;
    fb::DataType expected;
};

constexpr std::array<SinkType, 3> SINK_TYPES{{{"fp16", "fp32", fb::DataType::FLOAT},
                                              {"fp16", "fp16", fb::DataType::HALF},
                                              {"bf16", "bf16", fb::DataType::BFLOAT16}}};

/// @p form of @p metadata with Q in @p sinkType's dtype and the sink in its declared type.
BuildResult buildSinkForm(const OperationMetadata& metadata,
                          const std::string& form,
                          const SinkType& sinkType)
{
    auto point = formPoint(metadata, form, true, sinkType.dtype);
    point["sink_dtype"] = std::string(sinkType.sinkDtype);
    return buildGraphFor(metadata, point);
}

} // namespace

TEST(TestSdpaForms, TheSinkIsOneLogitPerQueryHeadInItsDeclaredType)
{
    const auto metadata = test::shippedOperation("sdpa_fwd");
    for(const auto& sinkType : SINK_TYPES)
    {
        const auto built = buildSinkForm(metadata, "sink", sinkType);
        ASSERT_TRUE(built.ok()) << sinkType.sinkDtype << ": " << built.error;
        const auto* graph = asGraph(built.bytes);
        const auto* sink = tensorWithUid(
            *graph,
            graph->nodes()->Get(0)->attributes_as_SdpaAttributes()->sink_token_tensor_uid());
        ASSERT_NE(sink, nullptr) << sinkType.sinkDtype;
        EXPECT_EQ(dimsOf(sink), (Ints{1, HEADS, 1, 1})) << sinkType.sinkDtype;
        EXPECT_EQ(sink->data_type(), sinkType.expected) << sinkType.sinkDtype;
    }
}

TEST(TestSdpaForms, TheBackwardSinkIsOneLogitPerQueryHeadInItsDeclaredTypeAndDsinkIsShapedLikeIt)
{
    const auto metadata = test::shippedOperation("sdpa_bwd");
    for(const auto& sinkType : SINK_TYPES)
    {
        for(const auto* form : {"sink", "dsink"})
        {
            const auto where = std::string(form) + " " + sinkType.sinkDtype;
            const auto built = buildSinkForm(metadata, form, sinkType);
            ASSERT_TRUE(built.ok()) << where << ": " << built.error;
            const auto* graph = asGraph(built.bytes);
            const auto* attributes = graph->nodes()->Get(0)->attributes_as_SdpaBackwardAttributes();
            ASSERT_NE(attributes, nullptr) << where;
            const auto* sink = tensorWithUid(*graph, attributes->sink_token_tensor_uid());
            ASSERT_NE(sink, nullptr) << where;
            EXPECT_EQ(dimsOf(sink), (Ints{1, HEADS, 1, 1})) << where;
            EXPECT_EQ(sink->data_type(), sinkType.expected) << where;

            // A frozen sink binds no gradient; a learned one writes dSink in the sink's dims and
            // type.
            const auto* dsink = tensorWithUid(*graph, attributes->dsink_token_tensor_uid());
            if(std::string(form) == "sink")
            {
                EXPECT_EQ(dsink, nullptr) << where;
                continue;
            }
            ASSERT_NE(dsink, nullptr) << where;
            EXPECT_NE(dsink->uid(), sink->uid()) << where;
            EXPECT_EQ(dimsOf(dsink), dimsOf(sink)) << where;
            EXPECT_EQ(dsink->data_type(), sink->data_type()) << where;
        }
    }
}

TEST(TestSdpaForms, EachOptionalOperandIsWrittenInSlotOrderAndBoundToItsOwnField)
{
    // The graph's content key numbers tensors by position, so the order the optional operands
    // are written in is part of every stored measurement's key; and each attribute field must
    // name its own operand's tensor, not a sibling's of the same shape and type.
    using detail::SdpaOperandUid;
    struct Case
    {
        const char* operation;
        const char* form;
        const char* dtype;
        std::vector<std::pair<std::string, SdpaOperandUid>> written;
    };
    const std::vector<Case> cases{
        {"sdpa_fwd",
         "sink",
         "fp8_e4m3",
         {{"sink_token", detail::SDPA_SINK_UID},
          {"descale_q", detail::SDPA_DESCALE_Q_UID},
          {"descale_k", detail::SDPA_DESCALE_K_UID},
          {"descale_v", detail::SDPA_DESCALE_V_UID}}},
        {"sdpa_fwd",
         "dropout",
         "fp16",
         {{"seed", detail::SDPA_SEED_UID}, {"offset", detail::SDPA_DROPOUT_OFFSET_UID}}},
        {"sdpa_fwd",
         "paged",
         "fp16",
         {{"seq_len_q", detail::SDPA_SEQ_LEN_Q_UID},
          {"seq_len_kv", detail::SDPA_SEQ_LEN_KV_UID},
          {"page_table_k", detail::SDPA_PAGE_TABLE_K_UID},
          {"page_table_v", detail::SDPA_PAGE_TABLE_V_UID}}},
        {"sdpa_bwd",
         "dsink",
         "fp16",
         {{"sink_token", detail::SDPA_SINK_UID}, {"dsink_token", detail::SDPA_DSINK_UID}}},
        {"sdpa_bwd",
         "dbias",
         "fp16",
         {{"attn_mask", detail::SDPA_BIAS_UID}, {"dbias", detail::SDPA_DBIAS_UID}}},
    };
    for(const auto& c : cases)
    {
        const auto where = std::string(c.operation) + " " + c.form;
        const auto built = buildForm(test::shippedOperation(c.operation), c.form, true, c.dtype);
        ASSERT_TRUE(built.ok()) << where << ": " << built.error;
        const auto* graph = asGraph(built.bytes);

        std::vector<int64_t> optional;
        for(const auto* tensor : *graph->tensors())
        {
            if(tensor->uid() >= detail::SDPA_SCALE_UID)
            {
                optional.push_back(tensor->uid());
            }
        }
        std::vector<int64_t> expected;
        const auto bound = operandsOf(*graph);
        for(const auto& [role, uid] : c.written)
        {
            expected.push_back(uid);
            ASSERT_EQ(bound.tensors.count(role), 1U) << where << " " << role;
            EXPECT_EQ(bound.tensors.at(role), uid) << where << ": " << role << " names another";
        }
        EXPECT_EQ(optional, expected) << where << ": the optional tensors' write order";
    }
}

TEST(TestSdpaForms, TheLearnedBiasIsPerHeadAndItsGradientTakesItsDimsStridesAndType)
{
    const auto built = buildForm(test::shippedOperation("sdpa_bwd"), "dbias");
    ASSERT_TRUE(built.ok()) << built.error;
    const auto* graph = asGraph(built.bytes);
    const auto* attributes = graph->nodes()->Get(0)->attributes_as_SdpaBackwardAttributes();
    ASSERT_NE(attributes, nullptr);
    const auto* bias = tensorWithUid(*graph, attributes->attn_mask_tensor_uid());
    const auto* dbias = tensorWithUid(*graph, attributes->dbias_tensor_uid());
    ASSERT_NE(bias, nullptr);
    ASSERT_NE(dbias, nullptr);
    EXPECT_NE(bias->uid(), dbias->uid());
    EXPECT_EQ(dimsOf(bias), (Ints{1, HEADS, SEQLEN_Q, SEQLEN_K}));
    EXPECT_EQ(dimsOf(dbias), dimsOf(bias));
    EXPECT_EQ(Ints(dbias->strides()->begin(), dbias->strides()->end()),
              Ints(bias->strides()->begin(), bias->strides()->end()));
    EXPECT_EQ(bias->data_type(), fb::DataType::HALF);
    EXPECT_EQ(dbias->data_type(), bias->data_type());
}

TEST(TestSdpaForms, PagedKvIsAContainerOfBlocksReadThroughOneTablePerSide)
{
    // vLLM's 16-token blocks: ceil(seqlen_k / 16) blocks per sequence, a whole number of them
    // even when the keys do not fill the last.
    constexpr int64_t BLOCK = 16;
    const auto metadata = test::shippedOperation("sdpa_fwd");
    for(const int64_t keys : {SEQLEN_K, SEQLEN_K + 1})
    {
        auto point = formPoint(metadata, "paged");
        point["seqlen_k"] = keys;
        const auto built = buildGraphFor(metadata, point);
        ASSERT_TRUE(built.ok()) << keys << ": " << built.error;
        const auto* graph = asGraph(built.bytes);
        const auto* attributes = graph->nodes()->Get(0)->attributes_as_SdpaAttributes();
        ASSERT_NE(attributes, nullptr);
        const int64_t blocks = (keys + BLOCK - 1) / BLOCK;

        EXPECT_TRUE(attributes->padding_mask()) << keys;
        ASSERT_TRUE(attributes->max_seq_len_kv().has_value()) << keys;
        EXPECT_EQ(attributes->max_seq_len_kv().value(), keys);
        const auto* tableK = tensorWithUid(*graph, attributes->page_table_k_tensor_uid());
        const auto* tableV = tensorWithUid(*graph, attributes->page_table_v_tensor_uid());
        ASSERT_NE(tableK, nullptr) << keys;
        ASSERT_NE(tableV, nullptr) << keys;
        EXPECT_NE(tableK->uid(), tableV->uid());
        for(const auto* table : {tableK, tableV})
        {
            EXPECT_EQ(dimsOf(table), (Ints{BATCH, 1, blocks, 1})) << keys;
            EXPECT_EQ(table->data_type(), fb::DataType::INT32) << keys;
        }
        // Token-major blocks: a block is BLOCK tokens of the dense cache's token stride.
        for(const auto uid : {attributes->k_tensor_uid(), attributes->v_tensor_uid()})
        {
            const auto* cache = tensorWithUid(*graph, uid);
            ASSERT_NE(cache, nullptr) << keys;
            EXPECT_EQ(dimsOf(cache), (Ints{BATCH * blocks, HEADS_KV, BLOCK, HEAD_DIM})) << keys;
            EXPECT_EQ(Ints(cache->strides()->begin(), cache->strides()->end()),
                      (Ints{BLOCK * HEADS_KV * HEAD_DIM, HEAD_DIM, HEADS_KV * HEAD_DIM, 1}))
                << keys;
        }
    }
}

TEST(TestSdpaForms, RaggedPacksQOAndStatsThroughOneOffsetAndKVThroughAnother)
{
    for(const bool stats : {true, false})
    {
        const auto built = buildForm(test::shippedOperation("sdpa_fwd"), "ragged", stats);
        ASSERT_TRUE(built.ok()) << built.error;
        const auto* graph = asGraph(built.bytes);
        const auto* attributes = graph->nodes()->Get(0)->attributes_as_SdpaAttributes();

        // Compact THD: no length tensors, no padding mask.
        EXPECT_FALSE(attributes->padding_mask());
        EXPECT_FALSE(attributes->seq_len_q_tensor_uid().has_value());
        EXPECT_FALSE(attributes->seq_len_kv_tensor_uid().has_value());

        std::map<std::string, const fb::TensorAttributes*> roles{
            {"q", tensorWithUid(*graph, attributes->q_tensor_uid())},
            {"k", tensorWithUid(*graph, attributes->k_tensor_uid())},
            {"v", tensorWithUid(*graph, attributes->v_tensor_uid())},
            {"o", tensorWithUid(*graph, attributes->o_tensor_uid())}};
        if(stats)
        {
            roles["stats"] = tensorWithUid(*graph, attributes->stats_tensor_uid());
        }
        for(const auto& [name, tensor] : roles)
        {
            ASSERT_NE(tensor, nullptr) << name;
            ASSERT_TRUE(tensor->ragged_offset_tensor_uid().has_value()) << name;
        }

        // One offset tensor for the query side, one for the key side.
        EXPECT_EQ(roles.at("q")->ragged_offset_tensor_uid(),
                  roles.at("o")->ragged_offset_tensor_uid());
        EXPECT_EQ(roles.at("k")->ragged_offset_tensor_uid(),
                  roles.at("v")->ragged_offset_tensor_uid());
        EXPECT_NE(roles.at("q")->ragged_offset_tensor_uid(),
                  roles.at("k")->ragged_offset_tensor_uid());
        for(const auto* name : {"q", "k"})
        {
            const auto* offsets = tensorWithUid(*graph, roles.at(name)->ragged_offset_tensor_uid());
            ASSERT_NE(offsets, nullptr) << name;
            EXPECT_EQ(dimsOf(offsets), (Ints{BATCH + 1, 1, 1, 1})) << name;
            EXPECT_EQ(offsets->data_type(), fb::DataType::INT32) << name;
        }

        // Elements per token: heads * head_dim for Q and O, heads_kv * head_dim for K and V,
        // heads for the statistics.
        EXPECT_EQ(roles.at("q")->ragged_offset_multiplier(), HEADS * HEAD_DIM);
        EXPECT_EQ(roles.at("o")->ragged_offset_multiplier(), HEADS * HEAD_DIM);
        EXPECT_EQ(roles.at("k")->ragged_offset_multiplier(), HEADS_KV * HEAD_DIM);
        EXPECT_EQ(roles.at("v")->ragged_offset_multiplier(), HEADS_KV * HEAD_DIM);
        if(stats)
        {
            EXPECT_EQ(roles.at("stats")->ragged_offset_multiplier(), HEADS);
        }
        EXPECT_EQ(graph->tensors()->size(), stats ? 7U : 6U);
    }
}

TEST(TestSdpaForms, BackwardRaggedPacksTheQuerySideThroughOneOffsetAndTheKeySideThroughAnother)
{
    // cuDNN's THD backward: Q, O, dO, dQ and the statistics through one offset tensor, K, V, dK
    // and dV through another, with the per-batch lengths and the padding mask beside them.
    const auto built = buildForm(test::shippedOperation("sdpa_bwd"), "ragged");
    ASSERT_TRUE(built.ok()) << built.error;
    const auto* graph = asGraph(built.bytes);
    const auto* attributes = graph->nodes()->Get(0)->attributes_as_SdpaBackwardAttributes();
    ASSERT_NE(attributes, nullptr);

    EXPECT_TRUE(attributes->padding_mask());
    for(const auto uid : {attributes->seq_len_q_tensor_uid(), attributes->seq_len_kv_tensor_uid()})
    {
        const auto* lengths = tensorWithUid(*graph, uid);
        ASSERT_NE(lengths, nullptr);
        EXPECT_EQ(dimsOf(lengths), (Ints{BATCH, 1, 1, 1}));
        EXPECT_EQ(lengths->data_type(), fb::DataType::INT32);
    }

    const std::map<std::string, const fb::TensorAttributes*> query{
        {"q", tensorWithUid(*graph, attributes->q_tensor_uid())},
        {"o", tensorWithUid(*graph, attributes->o_tensor_uid())},
        {"dO", tensorWithUid(*graph, attributes->do_tensor_uid())},
        {"dq", tensorWithUid(*graph, attributes->dq_tensor_uid())},
        {"stats", tensorWithUid(*graph, attributes->stats_tensor_uid())}};
    const std::map<std::string, const fb::TensorAttributes*> key{
        {"k", tensorWithUid(*graph, attributes->k_tensor_uid())},
        {"v", tensorWithUid(*graph, attributes->v_tensor_uid())},
        {"dk", tensorWithUid(*graph, attributes->dk_tensor_uid())},
        {"dv", tensorWithUid(*graph, attributes->dv_tensor_uid())}};
    const auto offsetOf = [](const fb::TensorAttributes* tensor) {
        return tensor == nullptr ? std::nullopt : tensor->ragged_offset_tensor_uid();
    };
    const auto queryOffsets = offsetOf(query.at("q"));
    const auto keyOffsets = offsetOf(key.at("k"));
    ASSERT_TRUE(queryOffsets.has_value());
    ASSERT_TRUE(keyOffsets.has_value());
    EXPECT_NE(*queryOffsets, *keyOffsets);
    for(const auto& [name, tensor] : query)
    {
        EXPECT_EQ(offsetOf(tensor), queryOffsets) << name;
    }
    for(const auto& [name, tensor] : key)
    {
        EXPECT_EQ(offsetOf(tensor), keyOffsets) << name;
    }
    for(const auto uid : {*queryOffsets, *keyOffsets})
    {
        const auto* offsets = tensorWithUid(*graph, uid);
        ASSERT_NE(offsets, nullptr);
        EXPECT_EQ(dimsOf(offsets), (Ints{BATCH + 1, 1, 1, 1}));
        EXPECT_EQ(offsets->data_type(), fb::DataType::INT32);
    }

    // Elements per token: each tensor's token stride, the statistics packed token-major.
    for(const auto* name : {"q", "o", "dO", "dq"})
    {
        EXPECT_EQ(query.at(name)->ragged_offset_multiplier(), HEADS * HEAD_DIM) << name;
    }
    EXPECT_EQ(query.at("stats")->ragged_offset_multiplier(), HEADS);
    for(const auto* name : {"k", "v", "dk", "dv"})
    {
        EXPECT_EQ(key.at(name)->ragged_offset_multiplier(), HEADS_KV * HEAD_DIM) << name;
    }
    EXPECT_EQ(graph->tensors()->size(), 13U);
}

TEST(TestSdpaForms, ARaggedOffsetMultiplierIsTheTensorsTokenStrideInEveryTokenMajorLayout)
{
    // The offsets count tokens, so each tensor's multiplier is its own token stride: under
    // qkv_packed, Q, K and V (and dQ, dK, dV) step over the fused projection row, while O (and
    // dO) stay token-major at heads * V's width; an MLA value head narrows V, O and their
    // gradients by 64. Built at a square GQA shape, which qkv_packed requires, and at MLA's
    // 192/128, the pair both directions declare.
    constexpr int64_t SEQLEN = 32;
    for(const std::string operation : {"sdpa_fwd", "sdpa_bwd"})
    {
        const auto metadata = test::shippedOperation(operation);
        for(const std::string layout : {"bshd", "qkv_packed"})
        {
            for(const std::string valueHead : {"same", "mla"})
            {
                const int64_t headDim = valueHead == "mla" ? 192 : HEAD_DIM;
                const int64_t valueDim = valueHead == "mla" ? headDim - 64 : headDim;
                const auto point
                    = test::withDefaultCategoricals(metadata,
                                                    ProblemPoint{{"batch", BATCH},
                                                                 {"heads", HEADS},
                                                                 {"heads_kv", HEADS_KV},
                                                                 {"seqlen_q", SEQLEN},
                                                                 {"seqlen_k", SEQLEN},
                                                                 {"head_dim", headDim},
                                                                 {"is_causal", true},
                                                                 {"generate_stats", true},
                                                                 {"dtype", std::string("fp16")},
                                                                 {"form", std::string("ragged")},
                                                                 {"layout", layout},
                                                                 {"value_head_dim", valueHead}});
                std::string where = operation;
                where += ' ';
                where += layout;
                where += ' ';
                where += valueHead;
                ASSERT_TRUE(detail::satisfiesConstraints(metadata, point))
                    << where << " is not a point the declaration admits";
                const auto built = buildGraphFor(metadata, point);
                ASSERT_TRUE(built.ok()) << where << ": " << built.error;
                const auto* graph = asGraph(built.bytes);

                const int64_t fusedRow = (HEADS + HEADS_KV) * headDim + HEADS_KV * valueDim;
                const bool packed = layout == "qkv_packed";
                std::map<std::string, std::pair<std::optional<int64_t>, int64_t>> expected;
                const auto expect
                    = [&](const std::string& role, std::optional<int64_t> uid, int64_t perToken) {
                          expected[role] = {uid, perToken};
                      };
                if(operation == "sdpa_fwd")
                {
                    const auto* attributes = graph->nodes()->Get(0)->attributes_as_SdpaAttributes();
                    ASSERT_NE(attributes, nullptr) << where;
                    expect("q", attributes->q_tensor_uid(), packed ? fusedRow : HEADS * headDim);
                    expect("k", attributes->k_tensor_uid(), packed ? fusedRow : HEADS_KV * headDim);
                    expect(
                        "v", attributes->v_tensor_uid(), packed ? fusedRow : HEADS_KV * valueDim);
                    expect("o", attributes->o_tensor_uid(), HEADS * valueDim);
                    expect("stats", attributes->stats_tensor_uid(), HEADS);
                }
                else
                {
                    const auto* attributes
                        = graph->nodes()->Get(0)->attributes_as_SdpaBackwardAttributes();
                    ASSERT_NE(attributes, nullptr) << where;
                    for(const auto& [role, uid] : std::vector<std::pair<std::string, int64_t>>{
                            {"q", attributes->q_tensor_uid()}, {"dq", attributes->dq_tensor_uid()}})
                    {
                        expect(role, uid, packed ? fusedRow : HEADS * headDim);
                    }
                    for(const auto& [role, uid] : std::vector<std::pair<std::string, int64_t>>{
                            {"k", attributes->k_tensor_uid()}, {"dk", attributes->dk_tensor_uid()}})
                    {
                        expect(role, uid, packed ? fusedRow : HEADS_KV * headDim);
                    }
                    for(const auto& [role, uid] : std::vector<std::pair<std::string, int64_t>>{
                            {"v", attributes->v_tensor_uid()}, {"dv", attributes->dv_tensor_uid()}})
                    {
                        expect(role, uid, packed ? fusedRow : HEADS_KV * valueDim);
                    }
                    expect("o", attributes->o_tensor_uid(), HEADS * valueDim);
                    expect("dO", attributes->do_tensor_uid(), HEADS * valueDim);
                    expect("stats", attributes->stats_tensor_uid(), HEADS);
                }
                for(const auto& [role, entry] : expected)
                {
                    const auto* tensor = tensorWithUid(*graph, entry.first);
                    ASSERT_NE(tensor, nullptr) << where << " " << role;
                    ASSERT_TRUE(tensor->ragged_offset_tensor_uid().has_value())
                        << where << " " << role;
                    EXPECT_EQ(tensor->ragged_offset_multiplier(), entry.second)
                        << where << " " << role;
                }
            }
        }
    }
}

TEST(TestSdpaForms, AFormTheDirectionDoesNotBuildIsRefusedByName)
{
    const auto unpaged = buildForm(test::shippedOperation("sdpa_bwd"), "paged");
    EXPECT_FALSE(unpaged.ok());
    EXPECT_NE(unpaged.error.find("paged"), std::string::npos) << unpaged.error;
    for(const auto* form : {"dbias", "dsink"})
    {
        const auto built = buildForm(test::shippedOperation("sdpa_fwd"), form);
        EXPECT_FALSE(built.ok()) << form;
        EXPECT_NE(built.error.find(form), std::string::npos) << built.error;
    }
}

namespace
{

/// @p metadata with graph-builder argument @p name removed, which it must have.
OperationMetadata withoutArgument(OperationMetadata metadata, const std::string& name)
{
    auto& arguments = metadata.graphBuilder.arguments;
    const auto found
        = std::find_if(arguments.begin(), arguments.end(), [&](const BuilderArgument& argument) {
              return argument.name == name;
          });
    EXPECT_NE(found, arguments.end()) << name;
    if(found != arguments.end())
    {
        arguments.erase(found);
    }
    return metadata;
}

/// @p metadata with graph-builder argument @p name fixed at @p value, which it must have.
OperationMetadata withConstantArgument(OperationMetadata metadata,
                                       const std::string& name,
                                       const nlohmann::json& value)
{
    auto& arguments = metadata.graphBuilder.arguments;
    const auto found
        = std::find_if(arguments.begin(), arguments.end(), [&](const BuilderArgument& argument) {
              return argument.name == name;
          });
    EXPECT_NE(found, arguments.end()) << name;
    if(found != arguments.end())
    {
        *found = BuilderArgument{};
        found->name = name;
        found->kind = BuilderArgument::Kind::CONSTANT;
        found->constant = value;
    }
    return metadata;
}

struct MissingOperandCase
{
    std::string operation;
    std::string form;
    std::string argument;
};

} // namespace

TEST(TestSdpaForms, AFormWhoseOperandIsNotDeclaredIsRefusedByFormAndArgument)
{
    // The dims, the strides and the element type are each required: an operand's type is part of
    // what it is, so none is defaulted from the graph's. (Dims a `strides_of` argument reads are
    // not removed: the resolver refuses that first.)
    const std::vector<MissingOperandCase> cases{
        {"sdpa_fwd", "scale_tensor", "scaleDims"},
        {"sdpa_fwd", "dropout", "seedDims"},
        {"sdpa_fwd", "padded", "seqLenStrides"},
        {"sdpa_fwd", "bias", "biasDataType"},
        {"sdpa_fwd", "sink", "sinkStrides"},
        {"sdpa_fwd", "ragged", "offsetsStrides"},
        {"sdpa_fwd", "paged", "pageTableDataType"},
        {"sdpa_bwd", "scale_tensor", "scaleDataType"},
        {"sdpa_bwd", "dropout", "seedStrides"},
        {"sdpa_bwd", "padded", "seqLenDataType"},
        {"sdpa_bwd", "bias", "biasStrides"},
        {"sdpa_bwd", "ragged", "offsetsStrides"},
        {"sdpa_bwd", "ragged", "seqLenDataType"},
        {"sdpa_bwd", "dbias", "biasDataType"},
        {"sdpa_bwd", "sink", "sinkStrides"},
        {"sdpa_bwd", "dsink", "sinkDataType"},
    };
    for(const auto& missing : cases)
    {
        const auto built = buildForm(
            withoutArgument(test::shippedOperation(missing.operation), missing.argument),
            missing.form);
        const auto where = missing.operation + " " + missing.form + " without " + missing.argument;
        EXPECT_FALSE(built.ok()) << where;
        EXPECT_NE(built.error.find("form '" + missing.form + "'"), std::string::npos)
            << where << ": " << built.error;
        EXPECT_NE(built.error.find(missing.argument), std::string::npos)
            << where << ": " << built.error;
    }
}

TEST(TestSdpaForms, APagedCacheTheBlocksCannotHoldIsRefusedWithTheReason)
{
    // Paging rebuilds K and V as containers of blocks, so a block size that is not a whole
    // positive count, a table with fewer slots than keys or of another batch, and a head-major
    // cache (a block is a run of tokens) each refuse the graph rather than build a wrong one.
    const auto metadata = test::shippedOperation("sdpa_fwd");
    const auto refused = [](const BuildResult& built, const std::string& reason) {
        EXPECT_FALSE(built.ok()) << reason;
        EXPECT_NE(built.error.find("form 'paged'"), std::string::npos) << built.error;
        EXPECT_NE(built.error.find(reason), std::string::npos) << built.error;
    };
    for(const double blockSize : {16.5, 0.0})
    {
        refused(buildForm(withConstantArgument(metadata, "kvBlockSize", blockSize), "paged"),
                "positive whole kvBlockSize");
    }
    // One 16-token block per sequence against 32 keys.
    refused(
        buildForm(withConstantArgument(metadata, "pageTableDims", Ints{BATCH, 1, 1, 1}), "paged"),
        "fewer than that many slots");
    refused(buildForm(withConstantArgument(metadata, "pageTableDims", Ints{BATCH + 1, 1, 2, 1}),
                      "paged"),
            "[B, 1, M, 1] page table");
    auto headMajor = formPoint(metadata, "paged");
    headMajor["layout"] = std::string("bhsd");
    refused(buildGraphFor(metadata, headMajor), "token-major");
}

TEST(TestSdpaForms, AScaleTensorWithNoStatedScaleToDefaultToIsRefused)
{
    // The tensor's value is the stated scale, so a zero scale has nothing to give it.
    for(const auto& operation : {"sdpa_fwd", "sdpa_bwd"})
    {
        const auto built
            = buildForm(withConstantArgument(test::shippedOperation(operation), "attnScale", 0.0),
                        "scale_tensor");
        EXPECT_FALSE(built.ok()) << operation;
        EXPECT_NE(built.error.find("scale_tensor"), std::string::npos) << built.error;
        EXPECT_NE(built.error.find("attnScale"), std::string::npos) << built.error;
    }
}

TEST(TestSdpaForms, ARaggedFormOverTokensWithNoPositiveStrideIsRefused)
{
    // The stride is the offsets' elements per token; zero would pack every token onto one.
    for(const std::string operation : {"sdpa_fwd", "sdpa_bwd"})
    {
        const auto built = buildForm(
            withConstantArgument(test::shippedOperation(operation), "qStrides", Ints{0, 0, 0, 1}),
            "ragged");
        EXPECT_FALSE(built.ok()) << operation;
        EXPECT_NE(built.error.find("ragged"), std::string::npos) << built.error;
        EXPECT_NE(built.error.find("qStrides"), std::string::npos) << built.error;
    }
}

namespace
{

const std::vector<std::string>& legacyDtypes()
{
    static const std::vector<std::string> s_dtypes{"fp16", "bf16", "fp32"};
    return s_dtypes;
}

const std::vector<std::string>& fp8Dtypes()
{
    static const std::vector<std::string> s_dtypes{
        "fp8_e4m3", "fp8_e5m2", "fp8_e4m3_fnuz", "fp8_e5m2_fnuz"};
    return s_dtypes;
}

bool isFp8Dtype(const std::string& dtype)
{
    return std::find(fp8Dtypes().begin(), fp8Dtypes().end(), dtype) != fp8Dtypes().end();
}

} // namespace

TEST(TestSdpaDtypes, TheForwardDeclaresEveryTypeItsGraphsCanCarryAndTheBackwardOnlyThree)
{
    // The forward takes the three element types and the four fp8 encodings, the latter with the
    // descales an fp8 plan requires. The backward takes the three only: its schema has no descale
    // operand to dequantize an fp8 input with (sdpa_backward_attributes.fbs), so an fp8 dtype
    // declared there would be a graph with nothing to read its inputs by. A dtype added to either
    // declaration needs its row in the "// types" note and an expectation here.
    const auto forward = test::shippedOperation("sdpa_fwd");
    const auto backward = test::shippedOperation("sdpa_bwd");
    const auto* forwardDtype = forward.find("dtype");
    const auto* backwardDtype = backward.find("dtype");
    ASSERT_NE(forwardDtype, nullptr);
    ASSERT_NE(backwardDtype, nullptr);

    std::set<std::string> everyType(legacyDtypes().begin(), legacyDtypes().end());
    everyType.insert(fp8Dtypes().begin(), fp8Dtypes().end());
    EXPECT_EQ(std::set<std::string>(forwardDtype->values.begin(), forwardDtype->values.end()),
              everyType);
    EXPECT_EQ(forwardDtype->values.size(), everyType.size()) << "a dtype is declared twice";
    EXPECT_EQ(backwardDtype->values, legacyDtypes());
    // The first value is what a test, and a shape file's missing column, takes as the default.
    EXPECT_EQ(forwardDtype->values.front(), "fp16");
}

TEST(TestSdpaDtypes, Fp8IsAMinorityOfTheForwardAndTheWiderTypesKeepTheirBalance)
{
    const auto metadata = test::shippedOperation("sdpa_fwd");
    const auto* dtype = metadata.find("dtype");
    ASSERT_NE(dtype, nullptr);
    // Unweighted, the four fp8 types would be four sevenths of the sweep.
    ASSERT_FALSE(dtype->weights.empty()) << "dtype is unweighted: fp8 would be 4/7 of the corpus";

    double total = 0.0;
    double fp8 = 0.0;
    for(const auto& value : dtype->values)
    {
        total += dtype->weightOf(value);
        fp8 += isFp8Dtype(value) ? dtype->weightOf(value) : 0.0;
    }
    EXPECT_LT(fp8 / total, 0.25);
    EXPECT_GT(fp8 / total, 0.1) << "too little fp8 for a model to learn from";
    // The types declared before fp8 stay in the proportion they had, one to one to one.
    EXPECT_EQ(dtype->weightOf("fp16"), dtype->weightOf("bf16"));
    EXPECT_EQ(dtype->weightOf("fp16"), dtype->weightOf("fp32"));
    // Each wider type outweighs every single fp8 encoding.
    for(const auto& value : fp8Dtypes())
    {
        EXPECT_LT(dtype->weightOf(value), dtype->weightOf("fp16")) << value;
    }
    // The backward weights nothing, as before.
    EXPECT_TRUE(test::shippedOperation("sdpa_bwd").find("dtype")->weights.empty());
}

TEST(TestSdpaDtypes, EveryForwardDtypeTypesItsTensorsAndBindsItsDescalesAsTheMatrixSays)
{
    // Every declared value, not a list here, so a dtype added to the declaration is held to the
    // rule without an edit: Q, K, V in the dtype; O (and the bias) in it for fp16, bf16 and fp32
    // and in bf16 for fp8; statistics FLOAT; for fp8 only, the three descales, each FLOAT, one
    // element, an ordinary device tensor; no mma_core_mode and none of the other fp8 scalings.
    const auto metadata = test::shippedOperation("sdpa_fwd");
    const auto* declared = metadata.find("dtype");
    ASSERT_NE(declared, nullptr);

    for(const auto& dtype : declared->values)
    {
        const bool fp8 = isFp8Dtype(dtype);
        const auto input = detail::dataTypeFor(dtype);
        ASSERT_TRUE(input.has_value()) << dtype;
        const auto output = fp8 ? fb::DataType::BFLOAT16 : *input;

        for(const auto& expected : formExpectations())
        {
            if(expected.forwardTensors == 0)
            {
                continue;
            }
            const auto where = dtype + " " + expected.form;
            const auto built = buildForm(metadata, expected.form, true, dtype);
            ASSERT_TRUE(built.ok()) << where << ": " << built.error;
            const auto* graph = asGraph(built.bytes);
            ASSERT_NE(graph, nullptr) << where;
            const auto* attributes = graph->nodes()->Get(0)->attributes_as_SdpaAttributes();
            ASSERT_NE(attributes, nullptr) << where;

            EXPECT_EQ(graph->io_data_type(), *input) << where;
            EXPECT_EQ(graph->compute_data_type(), fb::DataType::FLOAT) << where;
            EXPECT_EQ(graph->intermediate_data_type(), fb::DataType::FLOAT) << where;
            EXPECT_EQ(graph->nodes()->Get(0)->compute_data_type(), fb::DataType::FLOAT) << where;
            EXPECT_EQ(graph->tensors()->size(), expected.forwardTensors + (fp8 ? 3U : 0U)) << where;

            const auto typeOf = [&](std::optional<int64_t> uid) {
                const auto* tensor = tensorWithUid(*graph, uid);
                return tensor == nullptr ? fb::DataType::UNSET : tensor->data_type();
            };
            EXPECT_EQ(typeOf(attributes->q_tensor_uid()), *input) << where;
            EXPECT_EQ(typeOf(attributes->k_tensor_uid()), *input) << where;
            EXPECT_EQ(typeOf(attributes->v_tensor_uid()), *input) << where;
            EXPECT_EQ(typeOf(attributes->o_tensor_uid()), output) << where;
            EXPECT_EQ(typeOf(attributes->stats_tensor_uid()), fb::DataType::FLOAT) << where;
            if(expected.form == "bias")
            {
                EXPECT_EQ(typeOf(attributes->attn_mask_tensor_uid()), output) << where;
            }

            // Nothing the matrix leaves out: the softmax and output scaling, and the core mode.
            EXPECT_FALSE(attributes->descale_s_tensor_uid().has_value()) << where;
            EXPECT_FALSE(attributes->scale_s_tensor_uid().has_value()) << where;
            EXPECT_FALSE(attributes->scale_o_tensor_uid().has_value()) << where;
            EXPECT_FALSE(attributes->amax_s_tensor_uid().has_value()) << where;
            EXPECT_FALSE(attributes->amax_o_tensor_uid().has_value()) << where;
            EXPECT_EQ(attributes->mma_core_mode(), fb::DataType::UNSET) << where;

            const std::vector<std::optional<int64_t>> descales{attributes->descale_q_tensor_uid(),
                                                               attributes->descale_k_tensor_uid(),
                                                               attributes->descale_v_tensor_uid()};
            std::set<int64_t> descaleUids;
            for(const auto& uid : descales)
            {
                EXPECT_EQ(uid.has_value(), fp8) << where << ": descales belong to fp8 alone";
                if(!uid.has_value())
                {
                    continue;
                }
                descaleUids.insert(*uid);
                const auto* descale = tensorWithUid(*graph, uid);
                ASSERT_NE(descale, nullptr) << where;
                EXPECT_EQ(descale->data_type(), fb::DataType::FLOAT) << where;
                EXPECT_EQ(dimsOf(descale), (Ints{1, 1, 1, 1})) << where;
                // ASM reads a descale through a device pointer, so it is neither virtual nor
                // passed by value, whatever the references would take.
                EXPECT_FALSE(descale->virtual_()) << where;
                EXPECT_FALSE(descale->is_runtime_pass_by_value()) << where;
                EXPECT_EQ(descale->value_type(), fb::TensorValue::NONE) << where;
            }
            EXPECT_EQ(descaleUids.size(), fp8 ? 3U : 0U) << where << ": one tensor per descale";
        }
    }
}

TEST(TestSdpaDtypes, EveryBackwardDtypeTypesAllNineRolesAlike)
{
    // One element type across Q, K, V, O, dO and the three gradients, the statistics FLOAT, and
    // no descale or core mode: the backward schema has no field for either.
    const auto metadata = test::shippedOperation("sdpa_bwd");
    const auto* declared = metadata.find("dtype");
    ASSERT_NE(declared, nullptr);

    for(const auto& dtype : declared->values)
    {
        const auto input = detail::dataTypeFor(dtype);
        ASSERT_TRUE(input.has_value()) << dtype;
        for(const auto& form : {"plain", "bias"})
        {
            const auto where = dtype + " " + form;
            const auto built = buildForm(metadata, form, true, dtype);
            ASSERT_TRUE(built.ok()) << where << ": " << built.error;
            const auto* graph = asGraph(built.bytes);
            ASSERT_NE(graph, nullptr) << where;
            const auto* attributes = graph->nodes()->Get(0)->attributes_as_SdpaBackwardAttributes();
            ASSERT_NE(attributes, nullptr) << where;

            EXPECT_EQ(graph->io_data_type(), *input) << where;
            EXPECT_EQ(graph->compute_data_type(), fb::DataType::FLOAT) << where;
            for(const auto uid : {attributes->q_tensor_uid(),
                                  attributes->k_tensor_uid(),
                                  attributes->v_tensor_uid(),
                                  attributes->o_tensor_uid(),
                                  attributes->do_tensor_uid(),
                                  attributes->dq_tensor_uid(),
                                  attributes->dk_tensor_uid(),
                                  attributes->dv_tensor_uid()})
            {
                const auto* tensor = tensorWithUid(*graph, uid);
                ASSERT_NE(tensor, nullptr) << where;
                EXPECT_EQ(tensor->data_type(), *input) << where << " " << tensor->name()->str();
            }
            const auto* stats = tensorWithUid(*graph, attributes->stats_tensor_uid());
            ASSERT_NE(stats, nullptr) << where;
            EXPECT_EQ(stats->data_type(), fb::DataType::FLOAT) << where;
            EXPECT_EQ(std::string(form) == "bias" ? 10U : 9U, graph->tensors()->size()) << where;
        }
    }
}

TEST(TestSdpaDtypes, AnFp8ForwardWhoseDescaleIsNotDeclaredIsRefusedByArgumentAndOthersNeedNone)
{
    // The descales come with the dtype, so declaring fp8 without their dims, strides or type is
    // refused by name; an fp16 forward never reads them, which the declaration it already had
    // (no descale arguments) relies on.
    const auto metadata = test::shippedOperation("sdpa_fwd");
    const auto plain = buildForm(metadata, "plain", true, "fp16");
    ASSERT_TRUE(plain.ok()) << plain.error;
    for(const auto* argument : {"descaleDims", "descaleStrides", "descaleDataType"})
    {
        const auto without = withoutArgument(metadata, argument);
        const auto refused = buildForm(without, "plain", true, "fp8_e4m3_fnuz");
        EXPECT_FALSE(refused.ok()) << argument;
        EXPECT_NE(refused.error.find(argument), std::string::npos) << refused.error;
        EXPECT_NE(refused.error.find("fp8"), std::string::npos) << refused.error;

        const auto unaffected = buildForm(without, "plain", true, "fp16");
        ASSERT_TRUE(unaffected.ok()) << argument << ": " << unaffected.error;
        EXPECT_EQ(unaffected.bytes, plain.bytes) << argument;
    }

    // Byte for byte, for every form: the fp16, bf16 and fp32 graphs are what the declaration built
    // before it had the descale and output-type arguments, which an adapter that read them at any
    // dtype but fp8, or a map that touched a wider type, would change.
    auto before = metadata;
    for(const auto* argument : {"descaleDims", "descaleStrides", "descaleDataType", "oDataType"})
    {
        before = withoutArgument(before, argument);
    }
    for(const auto& dtype : legacyDtypes())
    {
        for(const auto& expected : formExpectations())
        {
            if(expected.forwardTensors == 0)
            {
                continue;
            }
            const auto now = buildForm(metadata, expected.form, true, dtype);
            const auto then = buildForm(before, expected.form, true, dtype);
            ASSERT_TRUE(now.ok()) << dtype << " " << expected.form << ": " << now.error;
            ASSERT_TRUE(then.ok()) << dtype << " " << expected.form << ": " << then.error;
            EXPECT_EQ(now.bytes, then.bytes) << dtype << " " << expected.form;
        }
    }
}

TEST(TestSdpaDtypes, TheOutputAndBiasSpellingsFollowTheDtypeAndAMisspeltOneIsRefused)
{
    const auto metadata = test::shippedOperation("sdpa_fwd");
    const auto spelled = [&metadata](const std::string& dtype, const char* argument) {
        const auto resolved
            = resolveArguments(metadata.graphBuilder, formPoint(metadata, "bias", true, dtype));
        EXPECT_TRUE(resolved.ok()) << resolved.error;
        const auto* found = resolved.find(argument);
        const auto* name = found == nullptr ? nullptr : std::get_if<std::string>(&found->value);
        return name == nullptr ? std::string("<unresolved>") : *name;
    };
    for(const auto& dtype : fp8Dtypes())
    {
        EXPECT_EQ(spelled(dtype, "dataType"), dtype);
        EXPECT_EQ(spelled(dtype, "oDataType"), "bf16") << dtype;
        EXPECT_EQ(spelled(dtype, "biasDataType"), "bf16") << dtype;
        EXPECT_EQ(spelled(dtype, "statsDataType"), "float") << dtype;
    }
    for(const auto& dtype : legacyDtypes())
    {
        EXPECT_EQ(spelled(dtype, "oDataType"), dtype);
        EXPECT_EQ(spelled(dtype, "biasDataType"), dtype);
    }

    const auto misspelt = buildForm(
        withConstantArgument(metadata, "oDataType", "bfloat17"), "plain", true, "fp8_e4m3_fnuz");
    EXPECT_FALSE(misspelt.ok());
    EXPECT_NE(misspelt.error.find("oDataType"), std::string::npos) << misspelt.error;
}

} // namespace hipdnn_corpus_gen
