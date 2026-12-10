// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

/**
 * @file TestGraphBuilderRegistry.cpp
 * @brief Covers metadata to a real graph (RFC 0019.13 §4.3.6).
 *
 * The failure mode is a valid graph built from a builder default instead of the point.
 */

#include <gtest/gtest.h>

#include <hipdnn_corpus_gen/GraphBuilderRegistry.hpp>
#include <hipdnn_corpus_gen/ProblemSpace.hpp>

#include <nlohmann/json.hpp>

#include "OperationsDir.hpp"
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <map>
#include <numeric>
#include <optional>
#include <random>
#include <set>
#include <string>
#include <tuple>
#include <variant>
#include <vector>

namespace hipdnn_corpus_gen
{
namespace
{

OperationMetadata load(const std::string& json)
{
    auto parsed = parseOperationMetadata(nlohmann::json::parse(json));
    EXPECT_TRUE(parsed.ok()) << (parsed.errors.empty() ? "" : parsed.errors.front());
    return parsed.metadata.value_or(OperationMetadata{});
}

/// Matmul declared end to end: the smallest complete example of §4.
OperationMetadata matmulMetadata()
{
    return load(R"({
      "schema_version": "1.0",
      "operation": "matmul",
      "parameters": {
        "M":     { "type": "int64" },
        "N":     { "type": "int64" },
        "K":     { "type": "int64" },
        "dtype": { "type": "enum", "values": ["fp32", "fp16", "bf16"] }
      },
      "stratification_axis": "arithmetic_intensity",
      "regimes": {},
      "graph_builder": {
        "function": "matmul",
        "source": "hipdnn_test_sdk/utilities/FlatbufferGraphTestUtils.hpp",
        "arguments": [
          { "name": "aDims", "kind": "expr", "value": ["$q.M", "$q.K"] },
          { "name": "aStrides", "kind": "strides_of", "of": "aDims" },
          { "name": "bDims", "kind": "expr", "value": ["$q.K", "$q.N"] },
          { "name": "bStrides", "kind": "strides_of", "of": "bDims" },
          { "name": "cDims", "kind": "expr", "value": ["$q.M", "$q.N"] },
          { "name": "cStrides", "kind": "strides_of", "of": "cDims" },
          { "name": "dataType", "kind": "dtype_of", "source": "$q.dtype" }
        ]
      }
    })");
}

/// Reads the graph back to check the declaration was obeyed.
const hipdnn_flatbuffers_sdk::data_objects::Graph* asGraph(const GraphBytes& bytes)
{
    return hipdnn_flatbuffers_sdk::data_objects::GetGraph(bytes.data());
}

/// Whether @p strides lay @p dims out densely in some axis order: each axis steps over exactly
/// the axes inside it, so the tensor has neither gaps nor overlap.
bool isPacked(const std::vector<int64_t>& dims, const std::vector<int64_t>& strides)
{
    if(dims.size() != strides.size())
    {
        return false;
    }
    std::vector<size_t> order(dims.size());
    std::iota(order.begin(), order.end(), size_t{0});
    // Innermost first. A unit axis shares its stride with the axis outside it, so on a tie it
    // goes first: only an axis wider than one advances the next stride.
    std::sort(order.begin(), order.end(), [&dims, &strides](size_t lhs, size_t rhs) {
        if(strides[lhs] != strides[rhs])
        {
            return strides[lhs] < strides[rhs];
        }
        return dims[lhs] == 1 && dims[rhs] != 1;
    });
    int64_t expected = 1;
    for(const auto axis : order)
    {
        if(strides[axis] != expected)
        {
            return false;
        }
        expected *= dims[axis];
    }
    return true;
}

/// Whether @p point sets any `stride_*` parameter above one.
bool isStrided(const ProblemPoint& point)
{
    for(const auto& [name, value] : point)
    {
        const auto* stride = std::get_if<int64_t>(&value);
        if(name.rfind("stride", 0) == 0 && stride != nullptr && *stride > 1)
        {
            return true;
        }
    }
    return false;
}

} // namespace

TEST(TestGraphBuilderRegistry, BuildsAGraphFromADeclarationAndAProblemPoint)
{
    const ProblemPoint point{{"M", int64_t{128}},
                             {"N", int64_t{256}},
                             {"K", int64_t{64}},
                             {"dtype", std::string("fp16")}};

    const auto built = buildGraphFor(matmulMetadata(), point);

    ASSERT_TRUE(built.ok()) << built.error;
    const auto* graph = asGraph(built.bytes);
    ASSERT_NE(graph, nullptr);
    ASSERT_NE(graph->tensors(), nullptr);
    EXPECT_GE(graph->tensors()->size(), 3U);
}

TEST(TestGraphBuilderRegistry, TheProblemPointReachesTheTensors)
{
    // A builder run on its defaults also yields a valid graph; the extents must match the point.
    const ProblemPoint point{{"M", int64_t{128}},
                             {"N", int64_t{256}},
                             {"K", int64_t{64}},
                             {"dtype", std::string("fp16")}};

    const auto built = buildGraphFor(matmulMetadata(), point);
    ASSERT_TRUE(built.ok()) << built.error;

    bool sawA = false;
    for(const auto* tensor : *asGraph(built.bytes)->tensors())
    {
        const auto* extents = tensor->dims();
        if(extents != nullptr && extents->size() == 2 && extents->Get(0) == 128
           && extents->Get(1) == 64)
        {
            sawA = true;
            // Not the builder's FLOAT default.
            EXPECT_EQ(tensor->data_type(), hipdnn_flatbuffers_sdk::data_objects::DataType::HALF);
        }
    }
    EXPECT_TRUE(sawA) << "no tensor carried the declared M x K extents";
}

TEST(TestGraphBuilderRegistry, DtypeIsTakenFromTheProblemNotTheDefault)
{
    for(const auto& [name, expected] :
        std::vector<std::pair<std::string, hipdnn_flatbuffers_sdk::data_objects::DataType>>{
            {"fp32", hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT},
            {"fp16", hipdnn_flatbuffers_sdk::data_objects::DataType::HALF},
            {"bf16", hipdnn_flatbuffers_sdk::data_objects::DataType::BFLOAT16}})
    {
        const ProblemPoint point{
            {"M", int64_t{8}}, {"N", int64_t{8}}, {"K", int64_t{8}}, {"dtype", name}};

        const auto built = buildGraphFor(matmulMetadata(), point);
        ASSERT_TRUE(built.ok()) << built.error;
        EXPECT_EQ(asGraph(built.bytes)->tensors()->Get(0)->data_type(), expected) << name;
    }
}

TEST(TestGraphBuilderRegistry, ArgumentsAreMatchedByNameNotByPosition)
{
    // §4.2's example declares dims before strides, but the builder takes (strides, dims, ...);
    // positional dispatch would swap them and still build.
    const auto reordered = nlohmann::json::parse(R"({
      "schema_version": "1.0",
      "operation": "matmul",
      "parameters": { "M": { "type": "int64" }, "N": { "type": "int64" },
                      "K": { "type": "int64" },
                      "dtype": { "type": "enum", "values": ["fp32"] } },
      "stratification_axis": "arithmetic_intensity",
      "regimes": {},
      "graph_builder": {
        "function": "matmul",
        "source": "x.hpp",
        "arguments": [
          { "name": "dataType", "kind": "dtype_of", "source": "$q.dtype" },
          { "name": "cDims", "kind": "expr", "value": ["$q.M", "$q.N"] },
          { "name": "cStrides", "kind": "strides_of", "of": "cDims" },
          { "name": "aDims", "kind": "expr", "value": ["$q.M", "$q.K"] },
          { "name": "aStrides", "kind": "strides_of", "of": "aDims" },
          { "name": "bDims", "kind": "expr", "value": ["$q.K", "$q.N"] },
          { "name": "bStrides", "kind": "strides_of", "of": "bDims" }
        ]
      }
    })");

    const ProblemPoint point{
        {"M", int64_t{32}}, {"N", int64_t{16}}, {"K", int64_t{8}}, {"dtype", std::string("fp32")}};

    const auto shuffled = buildGraphFor(parseOperationMetadata(reordered).metadata.value(), point);
    const auto ordered = buildGraphFor(matmulMetadata(),
                                       ProblemPoint{{"M", int64_t{32}},
                                                    {"N", int64_t{16}},
                                                    {"K", int64_t{8}},
                                                    {"dtype", std::string("fp32")}});

    ASSERT_TRUE(shuffled.ok()) << shuffled.error;
    ASSERT_TRUE(ordered.ok()) << ordered.error;
    EXPECT_EQ(shuffled.bytes, ordered.bytes) << "declaration order changed the graph";
}

TEST(TestGraphBuilderRegistry, NamesTheBuilderItCannotFind)
{
    // §4.4 check 5: the error must name the missing builder.
    const auto unknown = nlohmann::json::parse(R"({
      "schema_version": "1.0", "operation": "x",
      "parameters": { "M": { "type": "int64" } },
      "stratification_axis": "working_set", "regimes": {},
      "graph_builder": { "function": "noSuchBuilder", "source": "x.hpp",
                         "arguments": [] }
    })");

    const auto built = buildGraphFor(parseOperationMetadata(unknown).metadata.value(),
                                     ProblemPoint{{"M", int64_t{4}}});

    EXPECT_FALSE(built.ok());
    EXPECT_NE(built.error.find("noSuchBuilder"), std::string::npos);
}

TEST(TestGraphBuilderRegistry, AMoeModeThatNeedsIndexTensorsIsRefusedByName)
{
    // GATHER and SCATTER read token_index (and token_ks), which the builder cannot shape.
    for(const std::string mode : {"GATHER", "SCATTER"})
    {
        auto moe = nlohmann::json::parse(R"({
          "schema_version": "1.0", "operation": "moe",
          "parameters": { "T": { "type": "int64" } },
          "stratification_axis": "working_set", "regimes": {},
          "graph_builder": { "function": "moeGroupedMatmul", "source": "x.hpp",
            "arguments": [
              { "name": "dataType", "kind": "constant", "constant": "half" },
              { "name": "tokenDims", "kind": "expr", "value": [1, "$q.T", 32] },
              { "name": "tokenStrides", "kind": "expr", "value": [2048, 32, 1] },
              { "name": "weightDims", "kind": "expr", "value": [4, 32, 16] },
              { "name": "weightStrides", "kind": "expr", "value": [512, 16, 1] },
              { "name": "firstTokenOffsetDims", "kind": "expr", "value": [4, 1, 1] },
              { "name": "firstTokenOffsetStrides", "kind": "expr", "value": [1, 1, 1] },
              { "name": "outputDims", "kind": "expr", "value": [1, "$q.T", 16] },
              { "name": "outputStrides", "kind": "expr", "value": [1024, 16, 1] },
              { "name": "moeMode", "kind": "constant", "constant": "MODE" }
            ] }
        })");
        moe["graph_builder"]["arguments"].back()["constant"] = mode;

        const auto parsed = parseOperationMetadata(moe);
        ASSERT_TRUE(parsed.ok()) << (parsed.errors.empty() ? "" : parsed.errors.front());
        const auto built = buildGraphFor(*parsed.metadata, ProblemPoint{{"T", int64_t{64}}});

        EXPECT_FALSE(built.ok()) << mode;
        EXPECT_NE(built.error.find("not " + mode), std::string::npos) << built.error;
    }
}

TEST(TestGraphBuilderRegistry, DeclinesAnIncompleteDeclaration)
{
    // Adapters must not fill in what the declaration omits.
    const auto partial = nlohmann::json::parse(R"({
      "schema_version": "1.0", "operation": "matmul",
      "parameters": { "M": { "type": "int64" }, "K": { "type": "int64" } },
      "stratification_axis": "arithmetic_intensity", "regimes": {},
      "graph_builder": { "function": "matmul", "source": "x.hpp",
        "arguments": [ { "name": "aDims", "kind": "expr", "value": ["$q.M", "$q.K"] } ] }
    })");

    const auto built = buildGraphFor(parseOperationMetadata(partial).metadata.value(),
                                     ProblemPoint{{"M", int64_t{4}}, {"K", int64_t{4}}});

    EXPECT_FALSE(built.ok());
    EXPECT_NE(built.error.find("bDims"), std::string::npos);
}

TEST(TestGraphBuilderRegistry, RegistersTheBuildersAMetadataFileMayName)
{
    const auto names = registeredBuilders();
    EXPECT_NE(std::find(names.begin(), names.end(), "convolutionForward"), names.end());
    EXPECT_NE(std::find(names.begin(), names.end(), "pointwiseBinary"), names.end());
}

TEST(TestGraphBuilderRegistry, EveryDataTypeTheBackendAcceptsCanBeNamed)
{
    // Every type DataTypeConversion.cpp converts; an unnameable dtype is refused like a typo.
    const std::vector<std::string> supported{"float",
                                             "double",
                                             "half",
                                             "bfloat16",
                                             "int8",
                                             "uint8",
                                             "int32",
                                             "int64",
                                             "boolean",
                                             "fp8_e4m3",
                                             "fp8_e5m2",
                                             "fp8_e8m0",
                                             "fp8_e4m3_fnuz",
                                             "fp8_e5m2_fnuz",
                                             "fp4_e2m1",
                                             "fp6_e2m3",
                                             "fp6_e3m2",
                                             "int4"};

    for(const auto& name : supported)
    {
        EXPECT_TRUE(detail::dataTypeFor(name).has_value()) << name << " cannot be named";
    }

    // The runtime's spellings, used by declarations and recorded in the corpus.
    EXPECT_EQ(detail::dataTypeFor("fp32"), detail::dataTypeFor("float"));
    EXPECT_EQ(detail::dataTypeFor("fp16"), detail::dataTypeFor("half"));
    EXPECT_EQ(detail::dataTypeFor("bf16"), detail::dataTypeFor("bfloat16"));
    EXPECT_EQ(detail::dataTypeFor("fp64"), detail::dataTypeFor("double"));

    // numpy spellings are refused: `float32` in `q.dtype` would not match the runtime's `fp32`
    // at scoring time.
    EXPECT_FALSE(detail::dataTypeFor("float32").has_value());
    EXPECT_FALSE(detail::dataTypeFor("float16").has_value());
    EXPECT_FALSE(detail::dataTypeFor("float64").has_value());

    EXPECT_FALSE(detail::dataTypeFor("float17").has_value());
    EXPECT_FALSE(detail::dataTypeFor("unset").has_value());
}

TEST(TestGraphBuilderRegistry, EveryShippedDeclarationNamesABuilderThatExists)
{
    // Otherwise the operation silently contributes nothing to a corpus run.
    const auto names = registeredBuilders();

    int declarationsSeen = 0;
    for(const auto& file :
        std::filesystem::directory_iterator(hipdnn_corpus_gen::test::operationsDir()))
    {
        if(file.path().string().find(".opmeta.json") == std::string::npos)
        {
            continue;
        }
        std::ifstream stream(file.path());
        ASSERT_TRUE(stream.good()) << file.path();

        const auto parsed = parseOperationMetadata(nlohmann::json::parse(stream));
        ASSERT_TRUE(parsed.ok()) << file.path().filename() << ": "
                                 << (parsed.errors.empty() ? "" : parsed.errors.front());

        const auto& function = parsed.metadata->graphBuilder.function;
        EXPECT_NE(std::find(names.begin(), names.end(), function), names.end())
            << parsed.metadata->operation << " names an unregistered builder: " << function;
        ++declarationsSeen;
    }
    EXPECT_GT(declarationsSeen, 0) << "no declarations found; the check passed vacuously";
}

TEST(TestGraphBuilderRegistry, TheShippedConvolutionMetadataBuildsRealGraphs)
{
    // Uses the shipped file, through the same path as a corpus run.
    std::ifstream file(hipdnn_corpus_gen::test::operationsDir() + "/conv_fwd.opmeta.json");
    ASSERT_TRUE(file.good()) << "conv_fwd.opmeta.json is not where the build says it is";

    const auto parsed = parseOperationMetadata(nlohmann::json::parse(file));
    ASSERT_TRUE(parsed.ok()) << (parsed.errors.empty() ? "" : parsed.errors.front());

    // ResNet50 conv1: 224x224x3 -> 112x112x64, 7x7 filter, stride 2, pad 3.
    const ProblemPoint conv1{{"N", int64_t{64}},
                             {"C", int64_t{3}},
                             {"K", int64_t{64}},
                             {"groups", int64_t{1}},
                             {"H", int64_t{224}},
                             {"W", int64_t{224}},
                             {"R", int64_t{7}},
                             {"S", int64_t{7}},
                             {"pad_h", int64_t{3}},
                             {"pad_w", int64_t{3}},
                             {"stride_h", int64_t{2}},
                             {"stride_w", int64_t{2}},
                             {"dilation_h", int64_t{1}},
                             {"dilation_w", int64_t{1}},
                             {"spatial", std::string("2d")},
                             {"layout", std::string("channels_first")},
                             {"D", int64_t{1}},
                             {"T", int64_t{1}},
                             {"pad_d", int64_t{0}},
                             {"stride_d", int64_t{1}},
                             {"dilation_d", int64_t{1}},
                             {"dtype", std::string("fp16")}};

    const auto built = buildGraphFor(*parsed.metadata, conv1);
    ASSERT_TRUE(built.ok()) << built.error;

    // floor((224 + 6 - 6 - 1)/2) + 1 = 112, and the strides are those of the floored extents.
    bool sawOutput = false;
    for(const auto* tensor : *asGraph(built.bytes)->tensors())
    {
        const auto* extents = tensor->dims();
        if(extents != nullptr && extents->size() == 4 && extents->Get(0) == 64
           && extents->Get(1) == 64 && extents->Get(2) == 112 && extents->Get(3) == 112)
        {
            sawOutput = true;
            const std::vector<int64_t> strides(tensor->strides()->begin(),
                                               tensor->strides()->end());
            EXPECT_EQ(strides,
                      (std::vector<int64_t>{int64_t{64} * 112 * 112, int64_t{112} * 112, 112, 1}));
        }
    }
    EXPECT_TRUE(sawOutput) << "no tensor carried the derived 64x64x112x112 output extents";
}

TEST(TestGraphBuilderRegistry, AConvolutionNodeCarriesItsOwnStrideDilationAndPadding)
{
    std::ifstream file(hipdnn_corpus_gen::test::operationsDir() + "/conv_fwd.opmeta.json");
    ASSERT_TRUE(file.good()) << "conv_fwd.opmeta.json is not where the build says it is";
    const auto parsed = parseOperationMetadata(nlohmann::json::parse(file));
    ASSERT_TRUE(parsed.ok()) << (parsed.errors.empty() ? "" : parsed.errors.front());

    // Every per-axis value differs from its neighbours, so a swapped field or axis shows.
    const ProblemPoint layer{{"N", int64_t{2}},
                             {"C", int64_t{8}},
                             {"K", int64_t{16}},
                             {"groups", int64_t{1}},
                             {"H", int64_t{56}},
                             {"W", int64_t{56}},
                             {"R", int64_t{3}},
                             {"S", int64_t{3}},
                             {"pad_h", int64_t{3}},
                             {"pad_w", int64_t{1}},
                             {"stride_h", int64_t{2}},
                             {"stride_w", int64_t{1}},
                             {"dilation_h", int64_t{1}},
                             {"dilation_w", int64_t{2}},
                             {"spatial", std::string("2d")},
                             {"layout", std::string("channels_first")},
                             {"D", int64_t{1}},
                             {"T", int64_t{1}},
                             {"pad_d", int64_t{0}},
                             {"stride_d", int64_t{1}},
                             {"dilation_d", int64_t{1}},
                             {"dtype", std::string("fp32")}};

    const auto built = buildGraphFor(*parsed.metadata, layer);
    ASSERT_TRUE(built.ok()) << built.error;
    const auto* attributes
        = asGraph(built.bytes)->nodes()->Get(0)->attributes_as_ConvolutionFwdAttributes();
    ASSERT_NE(attributes, nullptr);
    const auto values = [](const flatbuffers::Vector<int64_t>* vector) {
        return std::vector<int64_t>(vector->begin(), vector->end());
    };
    EXPECT_EQ(values(attributes->stride()), (std::vector<int64_t>{2, 1}));
    EXPECT_EQ(values(attributes->dilation()), (std::vector<int64_t>{1, 2}));
    EXPECT_EQ(values(attributes->pre_padding()), (std::vector<int64_t>{3, 1}));
    EXPECT_EQ(values(attributes->post_padding()), (std::vector<int64_t>{3, 1}));
}

namespace
{

/// The elements per token of the fused QKV projection @p name is a view of, when @p point lays
/// Q, K and V (and their gradients) out that way: Q's heads, then K's, then V's, at V's width.
std::optional<int64_t> fusedQkvRow(const ProblemPoint& point, const std::string& name)
{
    const auto layout = point.find("layout");
    if(layout == point.end() || std::get<std::string>(layout->second) != "qkv_packed")
    {
        return std::nullopt;
    }
    static const std::set<std::string> s_views{"q", "k", "v", "dq", "dk", "dv"};
    if(s_views.count(name) == 0)
    {
        return std::nullopt;
    }
    const auto integer = [&point](const char* key) { return std::get<int64_t>(point.at(key)); };
    const auto headDim = integer("head_dim");
    const auto valueHead = point.find("value_head_dim");
    const bool mla = valueHead != point.end() && std::get<std::string>(valueHead->second) == "mla";
    const auto valueDim = mla ? headDim - 64 : headDim;
    return (integer("heads") + integer("heads_kv")) * headDim + integer("heads_kv") * valueDim;
}

/// Whether @p name is a tensor @p point lays out as every other batch of a larger buffer (the
/// forward's `batch_slice` layout): a view with a gap between batches by design.
bool isBatchSliced(const ProblemPoint& point, const std::string& name)
{
    const auto layout = point.find("layout");
    if(layout == point.end() || std::get<std::string>(layout->second) != "batch_slice")
    {
        return false;
    }
    static const std::set<std::string> s_views{"q", "k", "v", "o"};
    return s_views.count(name) != 0;
}

} // namespace

TEST(TestGraphBuilderRegistry, EveryShippedTensorIsPackedInItsLayout)
{
    // A stride derived from an unfloored extent (224 at stride 2 is 111.5 wide before the
    // floor) leaves gaps between rows the dims do not account for. The two views that leave
    // gaps by design are checked against their own formula instead: a fused QKV projection
    // (qkv_packed) and a slice of a larger batch (batch_slice).
    int64_t stridedOperations = 0;
    for(const auto& entry :
        std::filesystem::directory_iterator(hipdnn_corpus_gen::test::operationsDir()))
    {
        if(entry.path().string().find(".opmeta.") == std::string::npos)
        {
            continue;
        }
        std::ifstream file(entry.path());
        ASSERT_TRUE(file.good()) << entry.path();
        const auto parsed = parseOperationMetadata(nlohmann::json::parse(file));
        ASSERT_TRUE(parsed.ok()) << entry.path().filename().string() << ": "
                                 << (parsed.errors.empty() ? "" : parsed.errors.front());
        auto metadata = *parsed.metadata;

        // Element type and activation never reach a stride; one value of each keeps the sweep
        // to the combinations that change a shape (layout, rank, fusion, spatial dims).
        bool declaresStride = false;
        for(auto& parameter : metadata.parameters)
        {
            if((parameter.name == "dtype" || parameter.name == "mode") && !parameter.values.empty())
            {
                parameter.values.resize(1);
            }
            declaresStride = declaresStride || parameter.name.rfind("stride", 0) == 0;
        }

        // A few points per combination; the walk's extents and strides are rarely divisible.
        ExplorationRequest request;
        request.pointsPerCombination = 4;
        request.budgetPerCombination = 400;
        request.probeBudget = 400;
        request.restarts = 2;
        request.stepsPerStart = 40;
        request.maxSkeleton = 32;
        request.numericCeiling = 256;
        request.seed = 41;
        const auto problems = exploreProblemSpace(metadata, request, [](const ProblemPoint&) {
                                  return true;
                              }).problems();
        EXPECT_FALSE(problems.empty()) << metadata.operation << " explored no problems";
        if(metadata.operation == "sdpa_fwd")
        {
            // The gapped-view formula below needs something to check: a sweep that never reaches a
            // batch_slice problem would pass a batch stride of one batch.
            EXPECT_TRUE(
                std::any_of(problems.begin(),
                            problems.end(),
                            [](const ProblemPoint& point) { return isBatchSliced(point, "q"); }))
                << "sdpa_fwd's sweep explored no batch_slice problem";
        }

        int64_t stridedProblems = 0;
        for(const auto& point : problems)
        {
            const auto built = buildGraphFor(metadata, point);
            ASSERT_TRUE(built.ok())
                << metadata.operation << " " << detail::describe(point) << ": " << built.error;
            stridedProblems += isStrided(point) ? 1 : 0;
            for(const auto* tensor : *asGraph(built.bytes)->tensors())
            {
                ASSERT_NE(tensor->dims(), nullptr);
                ASSERT_NE(tensor->strides(), nullptr);
                const std::vector<int64_t> dims(tensor->dims()->begin(), tensor->dims()->end());
                const std::vector<int64_t> strides(tensor->strides()->begin(),
                                                   tensor->strides()->end());
                const auto name = tensor->name()->str();
                const auto row = fusedQkvRow(point, name);
                if(row.has_value())
                {
                    // A view of one fused QKV projection: its rows step over the others' heads.
                    ASSERT_EQ(dims.size(), 4U) << name;
                    EXPECT_EQ(strides, (std::vector<int64_t>{dims[2] * *row, dims[3], *row, 1}))
                        << metadata.operation << " " << name << " " << detail::describe(point);
                    continue;
                }
                if(isBatchSliced(point, name))
                {
                    // A gapped view by design: BSHD's head and token strides, and a batch stride
                    // of twice one batch. Every other layout keeps the packed check below.
                    ASSERT_EQ(dims.size(), 4U) << name;
                    EXPECT_EQ(strides,
                              (std::vector<int64_t>{
                                  2 * dims[2] * dims[1] * dims[3], dims[3], dims[1] * dims[3], 1}))
                        << metadata.operation << " " << name << " " << detail::describe(point);
                    continue;
                }
                ASSERT_TRUE(isPacked(dims, strides))
                    << metadata.operation << " tensor '" << name << "' is not packed, "
                    << detail::describe(point) << "\n  dims:    " << ::testing::PrintToString(dims)
                    << "\n  strides: " << ::testing::PrintToString(strides);
            }
        }
        if(declaresStride)
        {
            EXPECT_GT(stridedProblems, 0)
                << metadata.operation << " explored no stride above one; its sweep is vacuous";
            ++stridedOperations;
        }
    }
    EXPECT_GT(stridedOperations, 0) << "no shipped operation declares a stride";
}

TEST(TestGraphBuilderRegistry, EveryShippedReductionArchetypeReducesItsTrailingAxis)
{
    // hipDNN reduces each axis whose output extent is 1 and input extent is not. An archetype
    // the constraints refuse is never drawn, and one whose output equals its input is a copy.
    std::ifstream file(hipdnn_corpus_gen::test::operationsDir() + "/reduction.opmeta.json");
    ASSERT_TRUE(file.good());
    const auto parsed = parseOperationMetadata(nlohmann::json::parse(file));
    ASSERT_TRUE(parsed.ok()) << (parsed.errors.empty() ? "" : parsed.errors.front());
    const auto& metadata = *parsed.metadata;
    ASSERT_FALSE(metadata.archetypes.empty());

    for(const auto& archetype : metadata.archetypes)
    {
        for(const auto& rowsValue : archetype.values.at("rows"))
        {
            for(const auto& colsValue : archetype.values.at("cols"))
            {
                const auto rows = rowsValue.get<int64_t>();
                const auto cols = colsValue.get<int64_t>();
                const ProblemPoint point{{"rows", rows},
                                         {"cols", cols},
                                         {"mode", std::string("ADD")},
                                         {"dtype", std::string("fp32")}};
                EXPECT_TRUE(detail::satisfiesConstraints(metadata, point))
                    << archetype.name << " is refused: " << detail::describe(point);

                const auto built = buildGraphFor(metadata, point);
                ASSERT_TRUE(built.ok()) << archetype.name << ": " << built.error;
                std::map<std::string, std::vector<int64_t>> dims;
                for(const auto* tensor : *asGraph(built.bytes)->tensors())
                {
                    dims[tensor->name()->str()]
                        = std::vector<int64_t>(tensor->dims()->begin(), tensor->dims()->end());
                }
                EXPECT_EQ(dims["in"], (std::vector<int64_t>{rows, cols})) << archetype.name;
                EXPECT_EQ(dims["out"], (std::vector<int64_t>{rows, 1})) << archetype.name;
            }
        }
    }
}

TEST(TestGraphBuilderRegistry, TheShippedMetadataCoversEveryDeclaredDtype)
{
    std::ifstream file(hipdnn_corpus_gen::test::operationsDir() + "/conv_fwd.opmeta.json");
    ASSERT_TRUE(file.good());
    const auto parsed = parseOperationMetadata(nlohmann::json::parse(file));
    ASSERT_TRUE(parsed.ok());

    const auto* dtype = parsed.metadata->find("dtype");
    ASSERT_NE(dtype, nullptr);
    for(const auto& value : dtype->enumerable())
    {
        ProblemPoint point{{"N", int64_t{1}},
                           {"C", int64_t{2}},
                           {"K", int64_t{2}},
                           {"groups", int64_t{1}},
                           {"H", int64_t{8}},
                           {"W", int64_t{8}},
                           {"R", int64_t{3}},
                           {"S", int64_t{3}},
                           {"pad_h", int64_t{0}},
                           {"pad_w", int64_t{0}},
                           {"stride_h", int64_t{1}},
                           {"stride_w", int64_t{1}},
                           {"dilation_h", int64_t{1}},
                           {"dilation_w", int64_t{1}},
                           {"spatial", std::string("2d")},
                           {"layout", std::string("channels_first")},
                           {"D", int64_t{1}},
                           {"T", int64_t{1}},
                           {"pad_d", int64_t{0}},
                           {"stride_d", int64_t{1}},
                           {"dilation_d", int64_t{1}}};
        point["dtype"] = value;

        const auto built = buildGraphFor(*parsed.metadata, point);
        EXPECT_TRUE(built.ok()) << std::get<std::string>(value) << ": " << built.error;
    }
}

TEST(TestGraphBuilderRegistry, TheShippedConvolutionAdmitsARealLayer)
{
    // Overly strong constraints would silently empty the corpus.
    std::ifstream file(hipdnn_corpus_gen::test::operationsDir() + "/conv_fwd.opmeta.json");
    ASSERT_TRUE(file.good());
    const auto parsed = parseOperationMetadata(nlohmann::json::parse(file));
    ASSERT_TRUE(parsed.ok()) << (parsed.errors.empty() ? "" : parsed.errors.front());

    const ProblemPoint resnetLayer3{{"N", int64_t{64}},
                                    {"C", int64_t{512}},
                                    {"K", int64_t{512}},
                                    {"groups", int64_t{1}},
                                    {"H", int64_t{28}},
                                    {"W", int64_t{28}},
                                    {"R", int64_t{3}},
                                    {"S", int64_t{3}},
                                    {"pad_h", int64_t{0}},
                                    {"pad_w", int64_t{0}},
                                    {"stride_h", int64_t{1}},
                                    {"stride_w", int64_t{1}},
                                    {"dilation_h", int64_t{1}},
                                    {"dilation_w", int64_t{1}},
                                    {"spatial", std::string("2d")},
                                    {"layout", std::string("channels_first")},
                                    {"D", int64_t{1}},
                                    {"T", int64_t{1}},
                                    {"pad_d", int64_t{0}},
                                    {"stride_d", int64_t{1}},
                                    {"dilation_d", int64_t{1}},
                                    {"dtype", std::string("fp16")}};

    EXPECT_TRUE(detail::satisfiesConstraints(*parsed.metadata, resnetLayer3))
        << "the shipped declaration rejects a 3x3 filter on a 28x28 input";

    auto tooLarge = resnetLayer3;
    tooLarge["R"] = int64_t{64};
    EXPECT_FALSE(detail::satisfiesConstraints(*parsed.metadata, tooLarge));
}

TEST(TestGraphBuilderRegistry, EveryDeclaredParameterReachesTheGraph)
{
    // Test SDK fixtures may ignore parameters (createValidLayernormFpropGraph ignores its
    // dtypes), which is fatal for a corpus. Perturb each parameter and require the bytes change.
    for(const auto& entry :
        std::filesystem::directory_iterator(hipdnn_corpus_gen::test::operationsDir()))
    {
        if(entry.path().string().find(".opmeta.") == std::string::npos)
        {
            continue;
        }
        std::ifstream file(entry.path());
        ASSERT_TRUE(file.good()) << entry.path();
        const auto parsed = parseOperationMetadata(nlohmann::json::parse(file));
        ASSERT_TRUE(parsed.ok()) << entry.path().filename().string() << ": "
                                 << (parsed.errors.empty() ? "" : parsed.errors.front());
        const auto& metadata = *parsed.metadata;

        // Modest extents and the first categorical value; validity is not required.
        ProblemPoint baseline;
        for(const auto& parameter : metadata.parameters)
        {
            if(parameter.type == ParameterType::ENUM)
            {
                baseline[parameter.name] = parameter.values.front();
            }
            else if(parameter.type == ParameterType::BOOL)
            {
                baseline[parameter.name] = false;
            }
            else
            {
                baseline[parameter.name] = int64_t{8};
            }
        }

        const auto reference = buildGraphFor(metadata, baseline);
        if(!reference.ok())
        {
            // Every shipped operation builds its baseline; one that does not would otherwise be
            // exempt from both checks.
            ADD_FAILURE() << metadata.operation << ": " << reference.error;
            continue;
        }

        for(const auto& parameter : metadata.parameters)
        {
            auto perturbed = baseline;
            if(parameter.type == ParameterType::ENUM)
            {
                if(parameter.values.size() < 2)
                {
                    continue;
                }
                perturbed[parameter.name] = parameter.values.back();
            }
            else if(parameter.type == ParameterType::BOOL)
            {
                perturbed[parameter.name] = true;
            }
            else
            {
                perturbed[parameter.name] = int64_t{16};
            }

            const auto changed = buildGraphFor(metadata, perturbed);
            ASSERT_TRUE(changed.ok())
                << metadata.operation << "." << parameter.name << ": " << changed.error;
            bool reaches = changed.bytes != reference.bytes;

            // A facet that only one form reads (the bias form's dtype and shape) leaves the plain
            // baseline untouched. It must still reach the graph under some declared form. The
            // retry is only for a value the declaration itself refuses under the plain baseline
            // (excludedByCategoricals), so a parameter that is dead on the plain path but alive
            // in one form still fails. The form it reaches the graph under must itself admit the
            // perturbed point, so a declaration that forbids the value there cannot pass.
            const auto* form = metadata.find("form");
            if(!reaches && form != nullptr && parameter.name != "form"
               && detail::excludedByCategoricals(metadata, perturbed))
            {
                for(const auto& declared : form->values)
                {
                    auto formBaseline = baseline;
                    auto formPerturbed = perturbed;
                    formBaseline["form"] = declared;
                    formPerturbed["form"] = declared;
                    const auto before = buildGraphFor(metadata, formBaseline);
                    const auto after = buildGraphFor(metadata, formPerturbed);
                    if(before.ok() && after.ok() && before.bytes != after.bytes
                       && !detail::excludedByCategoricals(metadata, formPerturbed))
                    {
                        reaches = true;
                        break;
                    }
                }
            }
            EXPECT_TRUE(reaches) << metadata.operation << " declares '" << parameter.name
                                 << "' but changing it does not change the graph";
        }
    }
}

TEST(TestGraphBuilderRegistry, ADeclaredDtypeReachesTheGraphHeaderAndEveryTensor)
{
    // The byte check misses a dtype applied only partially (tensors but not the header), so
    // follow dtype_of to the graph header.
    for(const auto& entry :
        std::filesystem::directory_iterator(hipdnn_corpus_gen::test::operationsDir()))
    {
        if(entry.path().string().find(".opmeta.") == std::string::npos)
        {
            continue;
        }
        std::ifstream file(entry.path());
        const auto parsed = parseOperationMetadata(nlohmann::json::parse(file));
        ASSERT_TRUE(parsed.ok());
        const auto& metadata = *parsed.metadata;

        const auto* dtype = metadata.find("dtype");
        if(dtype == nullptr || dtype->values.empty())
        {
            continue;
        }

        for(const auto& declared : dtype->values)
        {
            ProblemPoint point;
            for(const auto& parameter : metadata.parameters)
            {
                if(parameter.name == "dtype")
                {
                    point[parameter.name] = declared;
                }
                else if(parameter.type == ParameterType::ENUM)
                {
                    point[parameter.name] = parameter.values.front();
                }
                else if(parameter.type == ParameterType::BOOL)
                {
                    point[parameter.name] = false;
                }
                else
                {
                    point[parameter.name] = int64_t{8};
                }
            }

            const auto built = buildGraphFor(metadata, point);
            if(!built.ok())
            {
                continue; // no owned builder; reported by the byte-difference test
            }

            const auto expected = detail::dataTypeFor(declared);
            ASSERT_TRUE(expected.has_value()) << declared;

            const auto* graph = asGraph(built.bytes);
            ASSERT_NE(graph, nullptr);
            EXPECT_EQ(graph->io_data_type(), *expected)
                << metadata.operation << " with dtype=" << declared
                << ": graph io_data_type does not follow the declaration";
            // Compute type is `computeDataType` when declared (e.g. fp16 storage with fp32
            // accumulate, which MIOpen convolution requires), else the operand type.
            auto expectedCompute = expected;
            for(const auto& argument : metadata.graphBuilder.arguments)
            {
                if(argument.name == "computeDataType" && argument.constant.is_string())
                {
                    expectedCompute = detail::dataTypeFor(argument.constant.get<std::string>());
                }
            }
            ASSERT_TRUE(expectedCompute.has_value());
            EXPECT_EQ(graph->compute_data_type(), *expectedCompute)
                << metadata.operation << " with dtype=" << declared
                << ": graph compute_data_type does not follow the declaration";
        }
    }
}

namespace
{

/// SDPA with a causal-anchor axis. Sq < Sk, the only regime where the anchors mask
/// different triangles.
OperationMetadata sdpaAlignmentMetadata()
{
    return load(R"({
      "schema_version": "1.0",
      "operation": "sdpa_fwd",
      "parameters": {
        "alignment": { "type": "enum", "values": ["top_left", "bottom_right"] }
      },
      "stratification_axis": "working_set",
      "regimes": {},
      "graph_builder": {
        "function": "sdpaForward",
        "source": "hipdnn_corpus_gen/GraphBuilders.hpp",
        "arguments": [
          { "name": "qDims", "kind": "constant", "constant": [1, 4, 128, 64] },
          { "name": "qStrides", "kind": "strides_of", "of": "qDims" },
          { "name": "kDims", "kind": "constant", "constant": [1, 4, 4096, 64] },
          { "name": "kStrides", "kind": "strides_of", "of": "kDims" },
          { "name": "vDims", "kind": "constant", "constant": [1, 4, 4096, 64] },
          { "name": "vStrides", "kind": "strides_of", "of": "vDims" },
          { "name": "oDims", "kind": "constant", "constant": [1, 4, 128, 64] },
          { "name": "oStrides", "kind": "strides_of", "of": "oDims" },
          { "name": "causalMask", "kind": "constant", "constant": true },
          { "name": "dataType", "kind": "constant", "constant": "bf16" },
          { "name": "diagonalAlignment", "kind": "direct", "source": "$q.alignment" }
        ]
      }
    })");
}

/// The anchor as the graph records it, read back from the SDPA node.
std::optional<hipdnn_flatbuffers_sdk::data_objects::DiagonalAlignment>
    recordedAlignment(const GraphBytes& bytes)
{
    const auto* graph = asGraph(bytes);
    if(graph == nullptr || graph->nodes() == nullptr)
    {
        return std::nullopt;
    }
    for(const auto* node : *graph->nodes())
    {
        const auto* attributes = node->attributes_as_SdpaAttributes();
        if(attributes != nullptr)
        {
            return attributes->diagonal_alignment();
        }
    }
    return std::nullopt;
}

} // namespace

TEST(TestGraphBuilderRegistry, TheCausalAnchorFollowsTheDeclarationNotTheSchemaDefault)
{
    using hipdnn_flatbuffers_sdk::data_objects::DiagonalAlignment;

    for(const auto& [declared, expected] : std::vector<std::pair<std::string, DiagonalAlignment>>{
            {"top_left", DiagonalAlignment::TOP_LEFT},
            {"bottom_right", DiagonalAlignment::BOTTOM_RIGHT}})
    {
        const auto built
            = buildGraphFor(sdpaAlignmentMetadata(), ProblemPoint{{"alignment", declared}});

        ASSERT_TRUE(built.ok()) << declared << ": " << built.error;
        const auto recorded = recordedAlignment(built.bytes);
        ASSERT_TRUE(recorded.has_value()) << declared << ": no SDPA node in the graph";
        EXPECT_EQ(*recorded, expected) << declared;
    }
}

TEST(TestGraphBuilderRegistry, AnUndeclaredAnchorIsRefusedRatherThanReadAsTopLeft)
{
    // At Sq < Sk the anchors are different work, so an unknown spelling must not default.
    const auto built = buildGraphFor(sdpaAlignmentMetadata(),
                                     ProblemPoint{{"alignment", std::string("middle")}});

    EXPECT_FALSE(built.ok());
    EXPECT_NE(built.error.find("diagonalAlignment"), std::string::npos) << built.error;
}

TEST(TestGraphBuilderRegistry, ADeclarationThatNeverHeardOfTheAnchorStillBuildsWhatItAlwaysBuilt)
{
    // TOP_LEFT is the schema default; an unset argument must not change existing corpus ids.
    auto metadata = sdpaAlignmentMetadata();
    auto& arguments = metadata.graphBuilder.arguments;
    arguments.erase(std::remove_if(arguments.begin(),
                                   arguments.end(),
                                   [](const BuilderArgument& argument) {
                                       return argument.name == "diagonalAlignment";
                                   }),
                    arguments.end());

    const auto without = buildGraphFor(metadata, ProblemPoint{});
    ASSERT_TRUE(without.ok()) << without.error;

    const auto with = buildGraphFor(sdpaAlignmentMetadata(),
                                    ProblemPoint{{"alignment", std::string("top_left")}});
    ASSERT_TRUE(with.ok()) << with.error;

    EXPECT_EQ(without.bytes, with.bytes);
}

TEST(TestGraphBuilderRegistry, TheShippedSdpaMetadataBuildsGraphsTheEnginesAccept)
{
    // Each of these is required by an engine and invisible to device-free checks:
    //  - fp32 compute: hip-kernel-provider's SdpaFwdPlanBuilder and the ingestor engines need it;
    //  - explicit BSHD strides, the layout every shipped bundle uses (strides_of would give
    //    BHSD, which only the engines that read their strides at launch serve);
    //  - an explicit attn_scale_value: rocKE requires one.
    using namespace hipdnn_flatbuffers_sdk::data_objects;

    std::ifstream file(hipdnn_corpus_gen::test::operationsDir() + "/sdpa_fwd.opmeta.json");
    ASSERT_TRUE(file.good()) << "sdpa_fwd.opmeta.json is not where the build says it is";
    const auto parsed = parseOperationMetadata(nlohmann::json::parse(file));
    ASSERT_TRUE(parsed.ok()) << (parsed.errors.empty() ? "" : parsed.errors.front());

    // GQA and Sq != Sk, so a wrong head count or sequence length in a stride shows.
    const auto point = test::withDefaultCategoricals(*parsed.metadata,
                                                     ProblemPoint{{"batch", int64_t{2}},
                                                                  {"heads", int64_t{8}},
                                                                  {"heads_kv", int64_t{2}},
                                                                  {"seqlen_q", int64_t{16}},
                                                                  {"seqlen_k", int64_t{32}},
                                                                  {"head_dim", int64_t{64}},
                                                                  {"is_causal", false},
                                                                  {"dtype", std::string("fp16")}});
    const auto built = buildGraphFor(*parsed.metadata, point);
    ASSERT_TRUE(built.ok()) << built.error;
    const auto* graph = asGraph(built.bytes);
    ASSERT_NE(graph, nullptr);

    EXPECT_EQ(graph->io_data_type(), DataType::HALF);
    EXPECT_EQ(graph->compute_data_type(), DataType::FLOAT);
    EXPECT_EQ(graph->intermediate_data_type(), DataType::FLOAT);

    ASSERT_NE(graph->nodes(), nullptr);
    ASSERT_EQ(graph->nodes()->size(), 1U);
    const auto* node = graph->nodes()->Get(0);
    EXPECT_EQ(node->compute_data_type(), DataType::FLOAT);
    const auto* attributes = node->attributes_as_SdpaAttributes();
    ASSERT_NE(attributes, nullptr);
    ASSERT_TRUE(attributes->attn_scale_value().has_value());
    EXPECT_FLOAT_EQ(attributes->attn_scale_value().value(), 0.125F); // 1/sqrt(64)

    // (B, H, S, D) dims, token-major: [S*H*D, D, H*D, 1].
    const std::map<std::string, std::vector<int64_t>> expected{
        {"q", {int64_t{16} * 8 * 64, 64, int64_t{8} * 64, 1}},
        {"k", {int64_t{32} * 2 * 64, 64, int64_t{2} * 64, 1}},
        {"v", {int64_t{32} * 2 * 64, 64, int64_t{2} * 64, 1}},
        {"o", {int64_t{16} * 8 * 64, 64, int64_t{8} * 64, 1}}};
    size_t seen = 0;
    for(const auto* tensor : *graph->tensors())
    {
        const auto found = expected.find(tensor->name()->str());
        if(found == expected.end())
        {
            continue;
        }
        ++seen;
        const std::vector<int64_t> strides(tensor->strides()->begin(), tensor->strides()->end());
        EXPECT_EQ(strides, found->second) << tensor->name()->str();
    }
    EXPECT_EQ(seen, expected.size());
}

TEST(TestGraphBuilderRegistry, ACausalSdpaGraphSaysCausalWithBoundsNotTheDeprecatedFlag)
{
    // Providers let causal_mask override diagonal_alignment and read it as top-left, so a
    // bottom-right problem must use bounds instead.
    using namespace hipdnn_flatbuffers_sdk::data_objects;

    std::ifstream file(hipdnn_corpus_gen::test::operationsDir() + "/sdpa_fwd.opmeta.json");
    ASSERT_TRUE(file.good());
    const auto parsed = parseOperationMetadata(nlohmann::json::parse(file));
    ASSERT_TRUE(parsed.ok()) << (parsed.errors.empty() ? "" : parsed.errors.front());

    for(const auto& [anchor, expected] : std::vector<std::pair<std::string, DiagonalAlignment>>{
            {"top_left", DiagonalAlignment::TOP_LEFT},
            {"bottom_right", DiagonalAlignment::BOTTOM_RIGHT}})
    {
        const auto point
            = test::withDefaultCategoricals(*parsed.metadata,
                                            ProblemPoint{{"batch", int64_t{1}},
                                                         {"heads", int64_t{8}},
                                                         {"heads_kv", int64_t{8}},
                                                         {"seqlen_q", int64_t{16}},
                                                         {"seqlen_k", int64_t{32}},
                                                         {"head_dim", int64_t{128}},
                                                         {"is_causal", true},
                                                         {"alignment", anchor},
                                                         {"dtype", std::string("bf16")}});
        const auto built = buildGraphFor(*parsed.metadata, point);
        ASSERT_TRUE(built.ok()) << anchor << ": " << built.error;
        const auto* attributes
            = asGraph(built.bytes)->nodes()->Get(0)->attributes_as_SdpaAttributes();
        ASSERT_NE(attributes, nullptr);
        EXPECT_FALSE(attributes->causal_mask()) << anchor;
        EXPECT_FALSE(attributes->causal_mask_bottom_right()) << anchor;
        EXPECT_FALSE(attributes->left_bound().has_value()) << anchor;
        ASSERT_TRUE(attributes->right_bound().has_value()) << anchor;
        EXPECT_EQ(attributes->right_bound().value(), 0) << anchor;
        EXPECT_EQ(attributes->diagonal_alignment(), expected) << anchor;
    }
}

TEST(TestGraphBuilderRegistry, AShippedUnaryActivationLeavesItsParametersUnset)
{
    // A present relu_upper_clip turns ReLU into a clamp.
    using namespace hipdnn_flatbuffers_sdk::data_objects;

    std::ifstream file(hipdnn_corpus_gen::test::operationsDir() + "/pointwise_unary.opmeta.json");
    ASSERT_TRUE(file.good());
    const auto parsed = parseOperationMetadata(nlohmann::json::parse(file));
    ASSERT_TRUE(parsed.ok()) << (parsed.errors.empty() ? "" : parsed.errors.front());

    const ProblemPoint relu{{"D0", int64_t{2}},
                            {"D1", int64_t{64}},
                            {"D2", int64_t{8}},
                            {"D3", int64_t{8}},
                            {"mode", std::string("RELU_FWD")},
                            {"dtype", std::string("fp16")}};
    const auto built = buildGraphFor(*parsed.metadata, relu);
    ASSERT_TRUE(built.ok()) << built.error;
    const auto* attributes
        = asGraph(built.bytes)->nodes()->Get(0)->attributes_as_PointwiseAttributes();
    ASSERT_NE(attributes, nullptr);
    EXPECT_EQ(attributes->operation(), PointwiseMode::RELU_FWD);
    EXPECT_FALSE(attributes->relu_lower_clip().has_value());
    EXPECT_FALSE(attributes->relu_upper_clip().has_value());
    EXPECT_FALSE(attributes->relu_lower_clip_slope().has_value());
    EXPECT_FALSE(attributes->in_1_tensor_uid().has_value()) << "a unary node has one input";
}

TEST(TestGraphBuilderRegistry, TheTrainingForwardWritesTheStatisticsItPromises)
{
    // generate_stats requires the stats tensor in the graph, named by the node.
    std::ifstream file(hipdnn_corpus_gen::test::operationsDir() + "/sdpa_fwd.opmeta.json");
    ASSERT_TRUE(file.good());
    const auto parsed = parseOperationMetadata(nlohmann::json::parse(file));
    ASSERT_TRUE(parsed.ok()) << (parsed.errors.empty() ? "" : parsed.errors.front());

    const auto point = test::withDefaultCategoricals(*parsed.metadata,
                                                     ProblemPoint{{"batch", int64_t{2}},
                                                                  {"heads", int64_t{8}},
                                                                  {"heads_kv", int64_t{8}},
                                                                  {"seqlen_q", int64_t{64}},
                                                                  {"seqlen_k", int64_t{64}},
                                                                  {"head_dim", int64_t{128}},
                                                                  {"is_causal", false},
                                                                  {"generate_stats", true},
                                                                  {"dtype", std::string("bf16")}});
    const auto built = buildGraphFor(*parsed.metadata, point);
    ASSERT_TRUE(built.ok()) << built.error;
    const auto* graph = asGraph(built.bytes);
    const auto* attributes = graph->nodes()->Get(0)->attributes_as_SdpaAttributes();
    ASSERT_NE(attributes, nullptr);
    ASSERT_TRUE(attributes->generate_stats().has_value());
    EXPECT_TRUE(attributes->generate_stats().value());
    ASSERT_TRUE(attributes->stats_tensor_uid().has_value());
    bool found = false;
    for(const auto* tensor : *graph->tensors())
    {
        if(tensor->uid() == attributes->stats_tensor_uid().value())
        {
            found = true;
            EXPECT_EQ(tensor->data_type(), hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT);
            EXPECT_EQ(std::vector<int64_t>(tensor->dims()->begin(), tensor->dims()->end()),
                      (std::vector<int64_t>{2, 8, 64, 1}));
        }
    }
    EXPECT_TRUE(found) << "the node names a stats tensor the graph does not carry";
}

namespace
{

/// The tensor with @p uid, or null.
const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes* tensorWith(const GraphBytes& bytes,
                                                                         int64_t uid)
{
    for(const auto* tensor : *asGraph(bytes)->tensors())
    {
        if(tensor->uid() == uid)
        {
            return tensor;
        }
    }
    return nullptr;
}

/// Expects the statistics tensor @p uid to exist, in fp32, with @p dims.
void expectStatistics(const GraphBytes& bytes,
                      flatbuffers::Optional<int64_t> uid,
                      const std::vector<int64_t>& dims,
                      const std::string& what)
{
    ASSERT_TRUE(uid.has_value()) << what << " is not named by the node";
    const auto* tensor = tensorWith(bytes, uid.value());
    ASSERT_NE(tensor, nullptr) << what << " names a tensor the graph does not carry";
    EXPECT_EQ(tensor->data_type(), hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT) << what;
    EXPECT_EQ(std::vector<int64_t>(tensor->dims()->begin(), tensor->dims()->end()), dims) << what;
}

ProblemPoint layerNormPoint(const std::string& rank)
{
    return ProblemPoint{{"batch", int64_t{2}},
                        {"seq_len", int64_t{16}},
                        {"hidden_dim", int64_t{64}},
                        {"dtype", std::string("bf16")},
                        {"rank", rank}};
}

const hipdnn_flatbuffers_sdk::data_objects::Node* firstNode(const GraphBytes& bytes)
{
    return asGraph(bytes)->nodes()->Get(0);
}

} // namespace

TEST(TestGraphBuilderRegistry, TheTrainingNormForwardsWriteTheStatisticsTheirBackwardsRead)
{
    namespace fb = hipdnn_flatbuffers_sdk::data_objects;

    const auto layer
        = buildGraphFor(test::shippedOperation("layernorm_fwd_training"), layerNormPoint("4"));
    ASSERT_TRUE(layer.ok()) << layer.error;
    const auto* layerNode = firstNode(layer.bytes)->attributes_as_LayernormAttributes();
    ASSERT_NE(layerNode, nullptr);
    EXPECT_EQ(layerNode->forward_phase(), fb::NormFwdPhase::TRAINING);
    expectStatistics(layer.bytes, layerNode->mean_tensor_uid(), {2, 16, 1, 1}, "layernorm mean");
    expectStatistics(
        layer.bytes, layerNode->inv_variance_tensor_uid(), {2, 16, 1, 1}, "layernorm inv_variance");

    const auto rms
        = buildGraphFor(test::shippedOperation("rmsnorm_fwd_training"), layerNormPoint("3"));
    ASSERT_TRUE(rms.ok()) << rms.error;
    const auto* rmsNode = firstNode(rms.bytes)->attributes_as_RMSNormAttributes();
    ASSERT_NE(rmsNode, nullptr);
    EXPECT_EQ(rmsNode->forward_phase(), fb::NormFwdPhase::TRAINING);
    expectStatistics(rms.bytes, rmsNode->inv_rms_tensor_uid(), {2, 16, 1}, "rmsnorm inv_rms");
}

TEST(TestGraphBuilderRegistry, TheInferenceNormForwardsStayInferenceWithoutStatistics)
{
    namespace fb = hipdnn_flatbuffers_sdk::data_objects;

    const auto layer = buildGraphFor(test::shippedOperation("layernorm_fwd"), layerNormPoint("3"));
    ASSERT_TRUE(layer.ok()) << layer.error;
    const auto* layerNode = firstNode(layer.bytes)->attributes_as_LayernormAttributes();
    ASSERT_NE(layerNode, nullptr);
    EXPECT_EQ(layerNode->forward_phase(), fb::NormFwdPhase::INFERENCE);
    EXPECT_FALSE(layerNode->mean_tensor_uid().has_value());
    EXPECT_FALSE(layerNode->inv_variance_tensor_uid().has_value());

    const auto rms = buildGraphFor(test::shippedOperation("rmsnorm_fwd"), layerNormPoint("3"));
    ASSERT_TRUE(rms.ok()) << rms.error;
    const auto* rmsNode = firstNode(rms.bytes)->attributes_as_RMSNormAttributes();
    ASSERT_NE(rmsNode, nullptr);
    EXPECT_EQ(rmsNode->forward_phase(), fb::NormFwdPhase::INFERENCE);
    EXPECT_FALSE(rmsNode->inv_rms_tensor_uid().has_value());
}

TEST(TestGraphBuilderRegistry, TheNormBackwardsReadTheStatisticsTheTrainingForwardWrote)
{
    const auto layer = buildGraphFor(test::shippedOperation("layernorm_bwd"), layerNormPoint("3"));
    ASSERT_TRUE(layer.ok()) << layer.error;
    const auto* layerNode = firstNode(layer.bytes)->attributes_as_LayernormBackwardAttributes();
    ASSERT_NE(layerNode, nullptr);
    expectStatistics(layer.bytes, layerNode->mean_tensor_uid(), {2, 16, 1}, "layernorm mean");
    expectStatistics(
        layer.bytes, layerNode->inv_variance_tensor_uid(), {2, 16, 1}, "layernorm inv_variance");

    const ProblemPoint batchnorm{{"N", int64_t{2}},
                                 {"C", int64_t{8}},
                                 {"H", int64_t{4}},
                                 {"W", int64_t{4}},
                                 {"spatial", std::string("2d")},
                                 {"D", int64_t{1}},
                                 {"layout", std::string("channels_first")},
                                 {"dtype", std::string("fp16")}};
    const auto batch = buildGraphFor(test::shippedOperation("batchnorm_bwd"), batchnorm);
    ASSERT_TRUE(batch.ok()) << batch.error;
    const auto* batchNode = firstNode(batch.bytes)->attributes_as_BatchnormBackwardAttributes();
    ASSERT_NE(batchNode, nullptr);
    expectStatistics(batch.bytes, batchNode->mean_tensor_uid(), {1, 8, 1, 1}, "batchnorm mean");
    expectStatistics(
        batch.bytes, batchNode->inv_variance_tensor_uid(), {1, 8, 1, 1}, "batchnorm inv_variance");
}

namespace
{

/// GQA with seqlen_q != seqlen_k, so a wrong head count or sequence length in any stride shows.
ProblemPoint attentionPoint(const OperationMetadata& metadata, const std::string& layout)
{
    return test::withDefaultCategoricals(metadata,
                                         ProblemPoint{{"batch", int64_t{2}},
                                                      {"heads", int64_t{8}},
                                                      {"heads_kv", int64_t{2}},
                                                      {"seqlen_q", int64_t{16}},
                                                      {"seqlen_k", int64_t{32}},
                                                      {"head_dim", int64_t{64}},
                                                      {"is_causal", false},
                                                      {"dtype", std::string("fp16")},
                                                      {"layout", layout}});
}

std::map<std::string, std::vector<int64_t>> stridesByName(const GraphBytes& bytes)
{
    std::map<std::string, std::vector<int64_t>> byName;
    for(const auto* tensor : *asGraph(bytes)->tensors())
    {
        byName[tensor->name()->str()]
            = std::vector<int64_t>(tensor->strides()->begin(), tensor->strides()->end());
    }
    return byName;
}

/// The scale and band the node carries, whichever direction it runs in.
struct SdpaScaleAndBand
{
    std::optional<float> scale;
    std::optional<int64_t> left;
    std::optional<int64_t> right;
};

SdpaScaleAndBand scaleAndBand(const GraphBytes& bytes)
{
    const auto* node = asGraph(bytes)->nodes()->Get(0);
    SdpaScaleAndBand out;
    const auto take = [&out](const auto* attributes) {
        ASSERT_NE(attributes, nullptr);
        out.scale = attributes->attn_scale_value();
        out.left = attributes->left_bound();
        out.right = attributes->right_bound();
    };
    if(node->attributes_as_SdpaAttributes() != nullptr)
    {
        take(node->attributes_as_SdpaAttributes());
    }
    else
    {
        take(node->attributes_as_SdpaBackwardAttributes());
    }
    return out;
}

} // namespace

TEST(TestGraphBuilderRegistry, EverySdpaLayoutStridesEachOperandAsItIsNamed)
{
    // BSHD = [S*H*D, D, H*D, 1]; BHSD = [H*S*D, S*D, D, 1]. kv_bhsd is the decode KV cache: the
    // query side token-major and the key/value side head-major, in both directions. SBHD =
    // [H*D, D, B*H*D, 1]. qkv_packed views Q, K and V (and dQ, dK, dV) in one fused projection
    // row of R = (8 + 2 + 2) * 64 per token, [S*R, D, R, 1]; O and dO stay token-major.
    // batch_slice (the forward only) is BSHD with a batch stride of twice one batch: every other
    // batch of a buffer holding 2 * BATCH, [2*S*H*D, D, H*D, 1], on Q, K, V and O alike.
    constexpr int64_t BATCH = 2;
    constexpr int64_t ROW = int64_t{8 + 2 + 2} * 64;
    const std::vector<int64_t> tokenQ{int64_t{16} * 8 * 64, 64, int64_t{8} * 64, 1};
    const std::vector<int64_t> headQ{int64_t{8} * 16 * 64, int64_t{16} * 64, 64, 1};
    const std::vector<int64_t> sequenceQ{int64_t{8} * 64, 64, BATCH * 8 * 64, 1};
    const std::vector<int64_t> packedQ{int64_t{16} * ROW, 64, ROW, 1};
    const std::vector<int64_t> tokenKv{int64_t{32} * 2 * 64, 64, int64_t{2} * 64, 1};
    const std::vector<int64_t> headKv{int64_t{2} * 32 * 64, int64_t{32} * 64, 64, 1};
    const std::vector<int64_t> sequenceKv{int64_t{2} * 64, 64, BATCH * 2 * 64, 1};
    const std::vector<int64_t> packedKv{int64_t{32} * ROW, 64, ROW, 1};
    const std::vector<int64_t> sliceQ{int64_t{2} * 16 * 8 * 64, 64, int64_t{8} * 64, 1};
    const std::vector<int64_t> sliceKv{int64_t{2} * 32 * 2 * 64, 64, int64_t{2} * 64, 1};

    struct Layout
    {
        std::string name;
        const std::vector<int64_t>& query;
        const std::vector<int64_t>& output;
        const std::vector<int64_t>& keyValue;
    };
    const std::vector<Layout> layouts{{"bshd", tokenQ, tokenQ, tokenKv},
                                      {"bhsd", headQ, headQ, headKv},
                                      {"kv_bhsd", tokenQ, tokenQ, headKv},
                                      {"sbhd", sequenceQ, sequenceQ, sequenceKv},
                                      {"qkv_packed", packedQ, tokenQ, packedKv},
                                      {"batch_slice", sliceQ, sliceQ, sliceKv}};

    for(const std::string operation : {"sdpa_fwd", "sdpa_bwd"})
    {
        // The backward declares one layout fewer: batch_slice is the forward's.
        const bool forward = operation == "sdpa_fwd";
        const auto metadata = test::shippedOperation(operation);
        const std::vector<std::string> queryTensors = operation == "sdpa_fwd"
                                                          ? std::vector<std::string>{"q"}
                                                          : std::vector<std::string>{"q", "dq"};
        const std::vector<std::string> outputTensors = operation == "sdpa_fwd"
                                                           ? std::vector<std::string>{"o"}
                                                           : std::vector<std::string>{"o", "dO"};
        const std::vector<std::string> keyValueTensors
            = operation == "sdpa_fwd" ? std::vector<std::string>{"k", "v"}
                                      : std::vector<std::string>{"k", "v", "dk", "dv"};
        const auto* declared = metadata.find("layout");
        ASSERT_NE(declared, nullptr) << operation;
        ASSERT_EQ(declared->values.size(), forward ? layouts.size() : layouts.size() - 1)
            << operation << ": a layout untested";

        for(const auto& layout : layouts)
        {
            if(!forward && layout.name == "batch_slice")
            {
                continue;
            }
            const auto built = buildGraphFor(metadata, attentionPoint(metadata, layout.name));
            ASSERT_TRUE(built.ok()) << operation << " " << layout.name << ": " << built.error;
            const auto strides = stridesByName(built.bytes);
            const auto expect
                = [&](const std::vector<std::string>& names, const std::vector<int64_t>& expected) {
                      for(const auto& name : names)
                      {
                          EXPECT_EQ(strides.at(name), expected)
                              << operation << " " << layout.name << " " << name;
                      }
                  };
            expect(queryTensors, layout.query);
            expect(outputTensors, layout.output);
            expect(keyValueTensors, layout.keyValue);
        }
    }
}

TEST(TestGraphBuilderRegistry, AnMlaValueHeadNarrowsVAndOAndTheirGradientsBy64)
{
    // DeepSeek's prefill shape: Q and K 192 wide, V (so O, dO and dV) 128. The strides follow
    // each tensor's own width.
    for(const std::string operation : {"sdpa_fwd", "sdpa_bwd"})
    {
        const auto metadata = test::shippedOperation(operation);
        auto point = attentionPoint(metadata, "bshd");
        point["head_dim"] = int64_t{192};
        point["value_head_dim"] = std::string("mla");
        const auto built = buildGraphFor(metadata, point);
        ASSERT_TRUE(built.ok()) << operation << ": " << built.error;

        std::map<std::string, std::vector<int64_t>> dims;
        for(const auto* tensor : *asGraph(built.bytes)->tensors())
        {
            dims[tensor->name()->str()]
                = std::vector<int64_t>(tensor->dims()->begin(), tensor->dims()->end());
        }
        const auto strides = stridesByName(built.bytes);
        const std::vector<std::pair<std::string, std::vector<int64_t>>> expected
            = operation == "sdpa_fwd"
                  ? std::vector<std::pair<std::string, std::vector<int64_t>>>{{"q",
                                                                               {2, 8, 16, 192}},
                                                                              {"k",
                                                                               {2, 2, 32, 192}},
                                                                              {"v",
                                                                               {2, 2, 32, 128}},
                                                                              {"o",
                                                                               {2, 8, 16, 128}}}
                  : std::vector<std::pair<std::string, std::vector<int64_t>>>{
                        {"q", {2, 8, 16, 192}},
                        {"k", {2, 2, 32, 192}},
                        {"v", {2, 2, 32, 128}},
                        {"o", {2, 8, 16, 128}},
                        {"dO", {2, 8, 16, 128}},
                        {"dq", {2, 8, 16, 192}},
                        {"dk", {2, 2, 32, 192}},
                        {"dv", {2, 2, 32, 128}}};
        for(const auto& [name, shape] : expected)
        {
            EXPECT_EQ(dims.at(name), shape) << operation << " " << name;
            const int64_t width = shape[3];
            const int64_t heads = shape[1];
            const int64_t sequence = shape[2];
            EXPECT_EQ(strides.at(name),
                      (std::vector<int64_t>{sequence * heads * width, width, heads * width, 1}))
                << operation << " " << name;
        }
    }
}

TEST(TestGraphBuilderRegistry, EverySdpaScaleWritesTheAttributeItNames)
{
    // head_dim 64: 1/sqrt(D) = 0.125. jitter scales it by 0.5 + 0.15 * r with
    // r = (seqlen_k + 3 * seqlen_q + batch + head_dim) % 13: here seqlen_k 32 gives r = 146 % 13 =
    // 3, a factor of 0.95, and seqlen_k 37 gives r = 8, a factor of 1.7.
    for(const std::string operation : {"sdpa_fwd", "sdpa_bwd"})
    {
        const auto metadata = test::shippedOperation(operation);
        const std::vector<std::tuple<std::string, int64_t, float>> cases{{"inv_sqrt_d", 32, 0.125F},
                                                                         {"inv_sqrt_d", 37, 0.125F},
                                                                         {"unit", 32, 1.0F},
                                                                         {"jitter", 32, 0.11875F},
                                                                         {"jitter", 37, 0.2125F}};
        for(const auto& [scale, seqlenK, expected] : cases)
        {
            auto point = attentionPoint(metadata, "bshd");
            point["scale"] = scale;
            point["seqlen_k"] = seqlenK;
            const auto built = buildGraphFor(metadata, point);
            ASSERT_TRUE(built.ok()) << operation << " " << scale << ": " << built.error;
            const auto node = scaleAndBand(built.bytes);
            ASSERT_TRUE(node.scale.has_value())
                << operation << " " << scale << " left the scale unset";
            EXPECT_FLOAT_EQ(*node.scale, expected)
                << operation << " " << scale << " seqlen_k " << seqlenK;
        }
    }
}

TEST(TestGraphBuilderRegistry, JitterIsNeverTheStandardScaleAndSpreadsOverTheShapesAModelUses)
{
    // The failure it guards: a factor that is 0.5 on every power-of-two extent (so the scale is
    // a function of head_dim again), or exactly 1 on some residue (so jitter is the inv_sqrt_d
    // graph under another name, which deduplicates away).
    for(const std::string operation : {"sdpa_fwd", "sdpa_bwd"})
    {
        const auto metadata = test::shippedOperation(operation);
        const auto scaleFor = [&](const ProblemPoint& base, const std::string& scale) {
            auto point = base;
            point["scale"] = scale;
            const auto built = buildGraphFor(metadata, point);
            EXPECT_TRUE(built.ok()) << built.error;
            return built.ok() ? scaleAndBand(built.bytes).scale.value_or(0.0F) : 0.0F;
        };

        // Every residue of seqlen_k: thirteen distinct factors, none the standard scale.
        std::set<float> residues;
        for(int64_t seqlenK = 32; seqlenK < 32 + 13; ++seqlenK)
        {
            auto point = attentionPoint(metadata, "bshd");
            point["seqlen_k"] = seqlenK;
            const auto jitter = scaleFor(point, "jitter");
            EXPECT_NE(jitter, scaleFor(point, "inv_sqrt_d"))
                << operation << " seqlen_k " << seqlenK;
            EXPECT_GE(jitter, 0.125F * 0.5F - 1e-6F) << operation;
            EXPECT_LE(jitter, 0.125F * 2.3F + 1e-6F) << operation;
            residues.insert(jitter);
        }
        EXPECT_EQ(residues.size(), 13U) << operation;

        // The recorded configurations: power-of-two sequence lengths and few batches. The
        // factor must still vary across them rather than sit on one value.
        std::mt19937_64 rng(3);
        // Factors to three decimals: the ratio of two float scales carries rounding noise.
        std::set<int64_t> onArchetypes;
        for(const auto& archetype : metadata.archetypes)
        {
            for(int i = 0; i < 40; ++i)
            {
                auto categorical = test::withDefaultCategoricals(
                    metadata,
                    ProblemPoint{{"dtype", std::string("fp16")}, {"scale", std::string("jitter")}});
                // The archetypes say whether their mask is causal.
                categorical.erase("is_causal");
                const auto drawn = detail::drawFromArchetype(metadata, archetype, categorical, rng);
                if(!drawn.has_value())
                {
                    continue;
                }
                const auto jitter = scaleFor(*drawn, "jitter");
                const auto standard = scaleFor(*drawn, "inv_sqrt_d");
                EXPECT_NE(jitter, standard) << operation << " " << archetype.name;
                onArchetypes.insert(std::llround(1000.0 * static_cast<double>(jitter)
                                                 / static_cast<double>(standard)));
            }
        }
        EXPECT_GE(onArchetypes.size(), 6U) << operation << " jitter barely varies on archetypes";
    }
}

TEST(TestGraphBuilderRegistry, ASlidingWindowWritesItsLeftBoundAndNoWindowWritesNone)
{
    const std::vector<std::pair<std::string, std::optional<int64_t>>> cases{
        {"none", std::nullopt}, {"local_128", 128}, {"local_1024", 1024}, {"local_4096", 4096}};
    for(const std::string operation : {"sdpa_fwd", "sdpa_bwd"})
    {
        const auto metadata = test::shippedOperation(operation);
        for(const auto& [window, expected] : cases)
        {
            auto point = attentionPoint(metadata, "bshd");
            point["is_causal"] = true;
            point["seqlen_k"] = int64_t{16};
            point["window"] = window;
            const auto built = buildGraphFor(metadata, point);
            ASSERT_TRUE(built.ok()) << operation << " " << window << ": " << built.error;
            const auto node = scaleAndBand(built.bytes);
            EXPECT_EQ(node.left, expected) << operation << " " << window;
            // The causal right bound is the mask's, not the window's.
            ASSERT_TRUE(node.right.has_value()) << operation << " " << window;
            EXPECT_EQ(*node.right, 0) << operation << " " << window;
        }
    }
}

TEST(TestGraphBuilderRegistry, TheForwardsLocal512AndLocal2048WindowsWriteTheirLeftBounds)
{
    // The forward declares two windows the backward does not, appended after local_4096 so the
    // earlier values keep their place; each is its own left bound. The forward's leftBound is
    // one flat `if` with an arm per declared window and no default, so a window it does not
    // list fails the build instead of becoming another window's bound.
    const auto metadata = test::shippedOperation("sdpa_fwd");
    const auto* windowParameter = metadata.find("window");
    ASSERT_NE(windowParameter, nullptr);
    EXPECT_EQ(windowParameter->values,
              (std::vector<std::string>{
                  "none", "local_128", "local_1024", "local_4096", "local_512", "local_2048"}));
    const std::vector<std::pair<std::string, int64_t>> cases{{"local_512", 512},
                                                             {"local_2048", 2048}};
    for(const auto& [window, expected] : cases)
    {
        auto point = attentionPoint(metadata, "bshd");
        point["is_causal"] = true;
        point["seqlen_k"] = int64_t{16};
        point["window"] = window;
        const auto built = buildGraphFor(metadata, point);
        ASSERT_TRUE(built.ok()) << window << ": " << built.error;
        const auto node = scaleAndBand(built.bytes);
        ASSERT_TRUE(node.left.has_value()) << window;
        EXPECT_EQ(*node.left, expected) << window;
        // The causal right bound is the mask's, not the window's.
        ASSERT_TRUE(node.right.has_value()) << window;
        EXPECT_EQ(*node.right, 0) << window;
    }
}

TEST(TestGraphBuilderRegistry, SingleFloatIsADeclaredSdpaDtypeAndBuildsFloatOperands)
{
    for(const std::string operation : {"sdpa_fwd", "sdpa_bwd"})
    {
        const auto metadata = test::shippedOperation(operation);
        const auto* dtype = metadata.find("dtype");
        ASSERT_NE(dtype, nullptr) << operation;
        EXPECT_NE(std::find(dtype->values.begin(), dtype->values.end(), "fp32"),
                  dtype->values.end())
            << operation << " does not declare fp32";

        auto point = attentionPoint(metadata, "bshd");
        point["dtype"] = std::string("fp32");
        const auto built = buildGraphFor(metadata, point);
        ASSERT_TRUE(built.ok()) << operation << ": " << built.error;
        const auto* graph = asGraph(built.bytes);
        EXPECT_EQ(graph->io_data_type(), hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT)
            << operation;
        for(const auto* tensor : *graph->tensors())
        {
            EXPECT_EQ(tensor->data_type(), hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT)
                << operation << " " << tensor->name()->str();
        }
    }
}

} // namespace hipdnn_corpus_gen
