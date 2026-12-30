// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

/**
 * @file TestShippedConvolutionForms.cpp
 * @brief The forms of the four shipped convolution declarations (padding, rank, compute,
 * storage, mode, fusion, activation) built into graphs and read back.
 *
 * Every case parses whole shipped declarations from disk, past what a quick-tier unit test may
 * load, so this source is in the standard binary (test_categories.yaml). Each declaration
 * carries its own copy of the lets and constraints the forms read, so each is checked.
 */

#include <gtest/gtest.h>

#include <hipdnn_corpus_gen/CorpusOutput.hpp>
#include <hipdnn_corpus_gen/GraphBuilderRegistry.hpp>
#include <hipdnn_corpus_gen/ModelShapeSource.hpp>
#include <hipdnn_corpus_gen/ProblemSpace.hpp>
#include <hipdnn_corpus_gen/RegimeFocus.hpp>
#include <hipdnn_corpus_gen/RegimeLabel.hpp>
#include <hipdnn_corpus_gen/WorkloadSampling.hpp>

#include "OperationsDir.hpp"
#include "TempTree.hpp"
#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <map>
#include <random>
#include <set>
#include <string>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

namespace hipdnn_corpus_gen
{
namespace
{

using hipdnn_flatbuffers_sdk::data_objects::ConvMode;
using hipdnn_flatbuffers_sdk::data_objects::DataType;
using hipdnn_flatbuffers_sdk::data_objects::PointwiseMode;

const hipdnn_flatbuffers_sdk::data_objects::Graph* asGraph(const GraphBytes& bytes)
{
    return hipdnn_flatbuffers_sdk::data_objects::GetGraph(bytes.data());
}

std::vector<int64_t> asVector(const flatbuffers::Vector<int64_t>* vector)
{
    return {vector->begin(), vector->end()};
}

using DimsAndStrides = std::pair<std::vector<int64_t>, std::vector<int64_t>>;

/// name -> (dims, strides) of every tensor @p bytes holds.
std::map<std::string, DimsAndStrides> tensorsByName(const GraphBytes& bytes)
{
    std::map<std::string, DimsAndStrides> tensors;
    for(const auto* tensor : *asGraph(bytes)->tensors())
    {
        tensors[tensor->name()->str()] = {asVector(tensor->dims()), asVector(tensor->strides())};
    }
    return tensors;
}

/// What the convolution node of a graph carries, whichever direction it runs.
struct ConvNode
{
    std::vector<int64_t> prePadding;
    std::vector<int64_t> postPadding;
    std::vector<int64_t> stride;
    std::vector<int64_t> dilation;
    ConvMode mode = ConvMode::UNSET;
    DataType compute = DataType::UNSET;
};

template <typename Attributes>
ConvNode convNodeFrom(const Attributes& attributes, DataType compute)
{
    return {asVector(attributes.pre_padding()),
            asVector(attributes.post_padding()),
            asVector(attributes.stride()),
            asVector(attributes.dilation()),
            attributes.conv_mode(),
            compute};
}

/// The first node of @p bytes, the convolution of every shipped convolution graph.
ConvNode convNode(const GraphBytes& bytes)
{
    const auto* node = asGraph(bytes)->nodes()->Get(0);
    const auto compute = node->compute_data_type();
    if(const auto* fwd = node->attributes_as_ConvolutionFwdAttributes())
    {
        return convNodeFrom(*fwd, compute);
    }
    if(const auto* bwd = node->attributes_as_ConvolutionBwdAttributes())
    {
        return convNodeFrom(*bwd, compute);
    }
    if(const auto* wrw = node->attributes_as_ConvolutionWrwAttributes())
    {
        return convNodeFrom(*wrw, compute);
    }
    ADD_FAILURE() << "the first node is not a convolution";
    return {};
}

/// The tensor names a declaration gives the convolution's operands: the activation the filter
/// slides over, the filter, and the activation the convolution produces, or their gradients.
struct ConvRoles
{
    std::string input;
    std::string filter;
    std::string output;
};

ConvRoles rolesOf(const std::string& operation)
{
    if(operation == "conv_bwd_data")
    {
        return {"dx", "w", "dy"};
    }
    if(operation == "conv_bwd_weights")
    {
        return {"x", "dw", "dy"};
    }
    return {"x", "w", "y"};
}

/// Each shipped convolution declaration: forward, both backwards and the fused forward.
class TestShippedConvolutionForms : public ::testing::TestWithParam<std::string>
{
};

using test::TempTree;

} // namespace

TEST_P(TestShippedConvolutionForms, AnAsymmetricConvolutionPadsOneMoreAfterWhereTheFilterReaches)
{
    // TensorFlow's SAME at stride 2 pads a 3x3 (0, 1). An axis already padded to "same" (pad 1
    // on a 3x3) has no room for one more and stays symmetric.
    const auto metadata = test::shippedOperation(GetParam());
    const auto roles = rolesOf(GetParam());
    const auto point = test::convolutionPoint(
        metadata,
        {{"pad_h", int64_t{0}}, {"stride_h", int64_t{2}}, {"padding", std::string("asymmetric")}});
    ASSERT_TRUE(detail::satisfiesConstraints(metadata, point)) << detail::describe(point);

    const auto built = buildGraphFor(metadata, point);
    ASSERT_TRUE(built.ok()) << built.error;
    const auto node = convNode(built.bytes);
    EXPECT_EQ(node.prePadding, (std::vector<int64_t>{0, 1}));
    EXPECT_EQ(node.postPadding, (std::vector<int64_t>{1, 1}));
    EXPECT_EQ(node.stride, (std::vector<int64_t>{2, 1}));
    EXPECT_EQ(node.dilation, (std::vector<int64_t>{1, 1}));
    // floor((56 + 0 + 1 - 3) / 2) + 1 = 28 rows; the width is padded to "same".
    const auto tensors = tensorsByName(built.bytes);
    // Extents as int64_t so the stride products are computed in the strides' own type.
    constexpr int64_t C = 8;
    constexpr int64_t K = 16;
    constexpr int64_t SIDE = 56;
    constexpr int64_t ROWS = 28;
    constexpr int64_t R = 3;
    EXPECT_EQ(tensors.at(roles.input),
              (DimsAndStrides{{2, C, SIDE, SIDE}, {C * SIDE * SIDE, SIDE * SIDE, SIDE, 1}}));
    EXPECT_EQ(tensors.at(roles.filter), (DimsAndStrides{{K, C, R, R}, {C * R * R, R * R, R, 1}}));
    EXPECT_EQ(tensors.at(roles.output),
              (DimsAndStrides{{2, K, ROWS, SIDE}, {K * ROWS * SIDE, ROWS * SIDE, SIDE, 1}}));

    // Each axis pads after on its own, and its output extent counts that pad: room on W alone
    // (ceil((56 + 0 + 1 - 2) / 2) = 28 columns, 27 without it), and on D alone in 3-D (16
    // deep, a 3-deep filter at depth stride 2: 8 planes, 7 without it).
    const auto paddingOf = [&metadata, &roles](const ProblemPoint& overrides) {
        auto asymmetric = overrides;
        asymmetric["padding"] = std::string("asymmetric");
        const auto onAxis = test::convolutionPoint(metadata, asymmetric);
        EXPECT_TRUE(detail::satisfiesConstraints(metadata, onAxis)) << detail::describe(onAxis);
        const auto graph = buildGraphFor(metadata, onAxis);
        EXPECT_TRUE(graph.ok()) << graph.error;
        if(!graph.ok())
        {
            return std::tuple<std::vector<int64_t>, std::vector<int64_t>, std::vector<int64_t>>{};
        }
        const auto conv = convNode(graph.bytes);
        return std::tuple{
            conv.prePadding, conv.postPadding, tensorsByName(graph.bytes).at(roles.output).first};
    };
    using PaddingAndOutput
        = std::tuple<std::vector<int64_t>, std::vector<int64_t>, std::vector<int64_t>>;
    EXPECT_EQ(paddingOf({{"pad_w", int64_t{0}}, {"stride_w", int64_t{2}}}),
              (PaddingAndOutput{{1, 0}, {1, 1}, {2, K, SIDE, 28}}));
    EXPECT_EQ(paddingOf({{"spatial", std::string("3d")},
                         {"D", int64_t{16}},
                         {"T", int64_t{3}},
                         {"pad_d", int64_t{0}},
                         {"stride_d", int64_t{2}}}),
              (PaddingAndOutput{{0, 1, 1}, {1, 1, 1}, {2, K, 8, SIDE, SIDE}}));

    // Asymmetric on no axis is the symmetric problem under another name: refused.
    auto nowhere = point;
    nowhere["pad_h"] = int64_t{1};
    EXPECT_FALSE(detail::satisfiesConstraints(metadata, nowhere)) << detail::describe(nowhere);
}

TEST_P(TestShippedConvolutionForms, EveryConvolutionDirectionCarriesItsDeclaredMode)
{
    const auto metadata = test::shippedOperation(GetParam());
    for(const auto& [declared, expected] :
        {std::pair{std::string("CROSS_CORRELATION"), ConvMode::CROSS_CORRELATION},
         std::pair{std::string("CONVOLUTION"), ConvMode::CONVOLUTION}})
    {
        const auto built
            = buildGraphFor(metadata, test::convolutionPoint(metadata, {{"conv_mode", declared}}));
        ASSERT_TRUE(built.ok()) << declared << ": " << built.error;
        EXPECT_EQ(convNode(built.bytes).mode, expected) << declared;
    }
}

TEST_P(TestShippedConvolutionForms, AConvModeTheSchemaDoesNotNameIsRefusedByName)
{
    // UNSET is a schema value but no convolution; a misspelling is no value at all.
    const auto metadata = test::shippedOperation(GetParam());
    for(const std::string declared : {"UNSET", "CROSS_CORRELATE"})
    {
        const auto built
            = buildGraphFor(metadata, test::convolutionPoint(metadata, {{"conv_mode", declared}}));
        EXPECT_FALSE(built.ok()) << declared;
        EXPECT_NE(built.error.find("convMode"), std::string::npos)
            << declared << ": " << built.error;
    }
}

TEST_P(TestShippedConvolutionForms, AOneDimensionalConvolutionIsARankThreeGraph)
{
    // A 1-D graph in hipDNN has [N, C, W] tensors and one entry per geometry vector, which
    // engines run on paths of their own; the H=1 2-D form is a different graph.
    const auto metadata = test::shippedOperation(GetParam());
    const auto roles = rolesOf(GetParam());
    const auto point = test::convolutionPoint(metadata,
                                              {{"spatial", std::string("1d")},
                                               {"H", int64_t{1}},
                                               {"R", int64_t{1}},
                                               {"pad_h", int64_t{0}},
                                               {"W", int64_t{100}},
                                               {"S", int64_t{5}},
                                               {"pad_w", int64_t{2}}});
    ASSERT_TRUE(detail::satisfiesConstraints(metadata, point)) << detail::describe(point);

    const auto built = buildGraphFor(metadata, point);
    ASSERT_TRUE(built.ok()) << built.error;
    const auto tensors = tensorsByName(built.bytes);
    EXPECT_EQ(tensors.at(roles.input), (DimsAndStrides{{2, 8, 100}, {800, 100, 1}}));
    EXPECT_EQ(tensors.at(roles.filter), (DimsAndStrides{{16, 8, 5}, {40, 5, 1}}));
    EXPECT_EQ(tensors.at(roles.output), (DimsAndStrides{{2, 16, 100}, {1600, 100, 1}}));
    const auto node = convNode(built.bytes);
    EXPECT_EQ(node.prePadding, (std::vector<int64_t>{2}));
    EXPECT_EQ(node.postPadding, (std::vector<int64_t>{2}));
    EXPECT_EQ(node.stride, (std::vector<int64_t>{1}));
    EXPECT_EQ(node.dilation, (std::vector<int64_t>{1}));

    auto last = point;
    last["layout"] = std::string("channels_last");
    const auto lastBuilt = buildGraphFor(metadata, last);
    ASSERT_TRUE(lastBuilt.ok()) << lastBuilt.error;
    const auto lastTensors = tensorsByName(lastBuilt.bytes);
    EXPECT_EQ(lastTensors.at(roles.input).second, (std::vector<int64_t>{800, 1, 8}));
    EXPECT_EQ(lastTensors.at(roles.filter).second, (std::vector<int64_t>{40, 1, 8}));
    EXPECT_EQ(lastTensors.at(roles.output).second, (std::vector<int64_t>{1600, 1, 16}));

    // A 1-D problem has no height to speak of.
    auto tall = point;
    tall["H"] = int64_t{2};
    EXPECT_FALSE(detail::satisfiesConstraints(metadata, tall)) << detail::describe(tall);
}

TEST_P(TestShippedConvolutionForms, HalfComputeReachesTheGraphAndTheConvolutionOnlyForHalfOperands)
{
    const auto metadata = test::shippedOperation(GetParam());
    const auto point = test::convolutionPoint(metadata, {{"compute", std::string("half")}});
    ASSERT_TRUE(detail::satisfiesConstraints(metadata, point)) << detail::describe(point);

    const auto built = buildGraphFor(metadata, point);
    ASSERT_TRUE(built.ok()) << built.error;
    EXPECT_EQ(asGraph(built.bytes)->compute_data_type(), DataType::HALF);
    // The fused forward's convolution too, not only the graph's default.
    EXPECT_EQ(convNode(built.bytes).compute, DataType::HALF);

    for(const std::string dtype : {"bf16", "fp32"})
    {
        auto wider = point;
        wider["dtype"] = dtype;
        EXPECT_FALSE(detail::satisfiesConstraints(metadata, wider)) << detail::describe(wider);
    }
}

TEST_P(TestShippedConvolutionForms, StorageSlicesTheActivationsOrReordersTheFilter)
{
    const auto metadata = test::shippedOperation(GetParam());
    const auto roles = rolesOf(GetParam());
    const auto strides = [&metadata](const std::string& storage, const std::string& layout) {
        const auto point
            = test::convolutionPoint(metadata, {{"storage", storage}, {"layout", layout}});
        EXPECT_TRUE(detail::satisfiesConstraints(metadata, point)) << detail::describe(point);
        const auto built = buildGraphFor(metadata, point);
        EXPECT_TRUE(built.ok()) << built.error;
        std::map<std::string, std::vector<int64_t>> byName;
        for(const auto& [name, tensor] : tensorsByName(built.bytes))
        {
            byName[name] = tensor.second;
        }
        return byName;
    };

    // convolutionPoint's extents: C=8 in, K=16 out, a 56x56 image and a 3x3 filter.
    constexpr int64_t C = 8;
    constexpr int64_t K = 16;
    constexpr int64_t SIDE = 56;
    constexpr int64_t PLANE = SIDE * SIDE;
    constexpr int64_t R = 3;

    // Channel slices of buffers twice as wide: 16 channels behind the input's 8, 32 behind the
    // output's 16; the filter stays packed.
    const auto first = strides("channel_slice", "channels_first");
    EXPECT_EQ(first.at(roles.input), (std::vector<int64_t>{2 * C * PLANE, PLANE, SIDE, 1}));
    EXPECT_EQ(first.at(roles.output), (std::vector<int64_t>{2 * K * PLANE, PLANE, SIDE, 1}));
    EXPECT_EQ(first.at(roles.filter), (std::vector<int64_t>{C * R * R, R * R, R, 1}));
    const auto last = strides("channel_slice", "channels_last");
    EXPECT_EQ(last.at(roles.input), (std::vector<int64_t>{PLANE * 2 * C, 1, SIDE * 2 * C, 2 * C}));
    EXPECT_EQ(last.at(roles.output), (std::vector<int64_t>{PLANE * 2 * K, 1, SIDE * 2 * K, 2 * K}));
    EXPECT_EQ(last.at(roles.filter), (std::vector<int64_t>{C * R * R, 1, R * C, C}));

    // The filter in the other layout from the activations: KRSC beside NCHW, KCRS beside NHWC.
    const auto reordered = strides("filter_other_layout", "channels_first");
    EXPECT_EQ(reordered.at(roles.input), (std::vector<int64_t>{C * PLANE, PLANE, SIDE, 1}));
    EXPECT_EQ(reordered.at(roles.output), (std::vector<int64_t>{K * PLANE, PLANE, SIDE, 1}));
    EXPECT_EQ(reordered.at(roles.filter), (std::vector<int64_t>{C * R * R, 1, R * C, C}));
    const auto reorderedLast = strides("filter_other_layout", "channels_last");
    EXPECT_EQ(reorderedLast.at(roles.input), (std::vector<int64_t>{C * PLANE, 1, SIDE * C, C}));
    EXPECT_EQ(reorderedLast.at(roles.filter), (std::vector<int64_t>{C * R * R, R * R, R, 1}));
}

TEST_P(TestShippedConvolutionForms, AOneRowAnchorStaysOneRowWhereverItsNeighbourhoodMovesIt)
{
    // An audio layer is one row high; regrown to two rows it is an image nobody runs. Its
    // length still spreads.
    const auto metadata = test::shippedOperation(GetParam());
    const auto anchor = test::convolutionPoint(metadata,
                                               {{"spatial", std::string("1d")},
                                                {"C", int64_t{80}},
                                                {"K", int64_t{80}},
                                                {"H", int64_t{1}},
                                                {"R", int64_t{1}},
                                                {"pad_h", int64_t{0}},
                                                {"W", int64_t{3000}},
                                                {"S", int64_t{3}},
                                                {"pad_w", int64_t{1}}});
    ASSERT_TRUE(detail::satisfiesConstraints(metadata, anchor)) << detail::describe(anchor);

    std::mt19937_64 rng(8);
    std::set<int64_t> lengths;
    for(int i = 0; i < 200; ++i)
    {
        const auto moved = detail::perturbWithinNeighbourhood(metadata, anchor, rng);
        EXPECT_EQ(std::get<int64_t>(moved.at("H")), 1) << detail::describe(moved);
        lengths.insert(std::get<int64_t>(moved.at("W")));
    }
    EXPECT_GT(lengths.size(), 1U) << "the one-row anchor's length never moved";
}

TEST_P(TestShippedConvolutionForms, AShapeFileThatPredatesTheFormsReadsThemAtTheirDefaultsAndSaysSo)
{
    // A shape file mined before the declaration had padding, conv_mode, compute and storage
    // still loads, as the plain convolution it recorded.
    const auto metadata = test::shippedOperation(GetParam());
    const std::set<std::string> predated{"padding", "conv_mode", "compute", "storage"};
    const auto recorded = test::convolutionPoint(metadata, {});
    std::string header = "name";
    std::string row = "recorded layer";
    for(const auto& parameter : metadata.parameters)
    {
        if(predated.count(parameter.name) == 0)
        {
            header += ",q." + parameter.name;
            row += "," + asText(recorded.at(parameter.name));
        }
    }
    const TempTree tree("conv_predates_" + GetParam());
    ModelShapeReport report;
    const auto entries
        = readModelShapes(metadata, tree.write("m.csv", header + "\n" + row + "\n"), report);

    ASSERT_EQ(entries.size(), 1U) << report.firstProblem;
    EXPECT_EQ(report.unusable, 0);
    const auto& point = entries.front().point;
    EXPECT_EQ(point.at("padding"), ParameterValue{std::string("symmetric")});
    EXPECT_EQ(point.at("conv_mode"), ParameterValue{std::string("CROSS_CORRELATION")});
    EXPECT_EQ(point.at("compute"), ParameterValue{std::string("float")});
    EXPECT_EQ(point.at("storage"), ParameterValue{std::string("packed")});
    const std::map<std::string, int64_t> defaulted{
        {"compute", 1}, {"conv_mode", 1}, {"padding", 1}, {"storage", 1}};
    EXPECT_EQ(report.defaulted, defaulted);
}

TEST_P(TestShippedConvolutionForms, APatchIsAStrideEqualToAnUndilatedFilterOnEveryAxis)
{
    // One row high (a 1-D sequence, or a 2-D image one row tall) a layer filters along W
    // alone, and a stride equal to that filter is a patch embedding, as the square patch is; a
    // stride that skips rows or depth planes the filter does not cover is not, nor is a dilated
    // filter, which reaches past its stride.
    const auto metadata = test::shippedOperation(GetParam());
    const auto filter = [&metadata](const std::string& spatial,
                                    int64_t t,
                                    int64_t r,
                                    int64_t s,
                                    int64_t strideD,
                                    int64_t strideH,
                                    int64_t strideW,
                                    const ProblemPoint& dilations = {}) {
        ProblemPoint overrides{{"H", int64_t{r == 1 ? 1 : 56}},
                               {"W", int64_t{3200}},
                               {"D", int64_t{spatial == "3d" ? 16 : 1}},
                               {"T", t},
                               {"R", r},
                               {"S", s},
                               {"pad_d", int64_t{0}},
                               {"pad_h", int64_t{0}},
                               {"pad_w", int64_t{0}},
                               {"stride_d", strideD},
                               {"stride_h", strideH},
                               {"stride_w", strideW},
                               {"spatial", spatial}};
        for(const auto& [name, value] : dilations)
        {
            overrides[name] = value;
        }
        const auto point = test::convolutionPoint(metadata, overrides);
        EXPECT_TRUE(detail::satisfiesConstraints(metadata, point)) << detail::describe(point);
        return regimeLabel(metadata, point);
    };
    EXPECT_EQ(filter("1d", 1, 1, 4, 1, 1, 4), "patch_dense_1d");
    EXPECT_EQ(filter("2d", 1, 1, 4, 1, 1, 4), "patch_dense_2d");
    EXPECT_EQ(filter("1d", 1, 1, 4, 1, 1, 2), "large_dense_1d");
    EXPECT_EQ(filter("1d", 1, 1, 3, 1, 1, 1), "small_dense_1d");
    // A 1xS filter whose H stride skips rows it does not cover.
    EXPECT_EQ(filter("2d", 1, 1, 3, 1, 2, 3), "small_dense_2d");
    // A filter and its transpose label alike: patches at their own strides, neither at (4, 4).
    EXPECT_EQ(filter("2d", 1, 1, 4, 1, 1, 4), filter("2d", 1, 4, 1, 1, 4, 1));
    EXPECT_EQ(filter("2d", 1, 1, 4, 1, 4, 4), "large_dense_2d");
    EXPECT_EQ(filter("2d", 1, 4, 1, 1, 4, 4), "large_dense_2d");
    // A one-row filter deep along T whose depth stride is not its depth; at its depth it is a
    // patch, as a filter deep along T alone is.
    EXPECT_EQ(filter("3d", 8, 1, 2, 3, 1, 2), "large_dense_3d");
    EXPECT_EQ(filter("3d", 8, 1, 2, 8, 1, 2), "patch_dense_3d");
    EXPECT_EQ(filter("3d", 4, 1, 1, 4, 1, 1), "patch_dense_3d");
    // Dilated at a stride equal to its taps the window overlaps the next one: not a patch.
    const ProblemPoint dilatedHw{{"dilation_h", int64_t{2}}, {"dilation_w", int64_t{2}}};
    EXPECT_EQ(filter("2d", 1, 2, 2, 1, 2, 2), "patch_dense_2d");
    EXPECT_EQ(filter("2d", 1, 2, 2, 1, 2, 2, dilatedHw), "small_dense_2d");
    EXPECT_EQ(filter("1d", 1, 1, 4, 1, 1, 4, {{"dilation_w", int64_t{2}}}), "large_dense_1d");
    EXPECT_EQ(filter("3d", 4, 1, 1, 4, 1, 1, {{"dilation_d", int64_t{2}}}), "large_dense_3d");
    // Dilation on an axis one tap wide is pinned with the rest, so the focus folds it as an
    // equality; such a layer is reported outside `patch`.
    EXPECT_EQ(filter("2d", 1, 1, 4, 1, 1, 4, {{"dilation_h", int64_t{2}}}), "large_dense_2d");
}

TEST_P(TestShippedConvolutionForms, APatchFocusTiesEachStrideToItsFilterAndPinsUnitDilation)
{
    // A focused search reaches a patch by copying each filter extent into its stride; a clause
    // whose ties sit under an `or`, or a label two clauses name, hides them and the search
    // falls back to a free walk that seldom lands on one.
    const auto metadata = test::shippedOperation(GetParam());
    const std::map<std::string, std::string> ties{
        {"stride_d", "T"}, {"stride_h", "R"}, {"stride_w", "S"}};
    for(const std::string spatial : {"1d", "2d", "3d"})
    {
        SCOPED_TRACE(spatial);
        std::string error;
        const auto focus = compileRegimeFocus(metadata, "patch_dense_" + spatial, error);
        ASSERT_TRUE(focus.has_value()) << error;
        EXPECT_EQ(focus->ties, ties);
        for(const auto* dilation : {"dilation_d", "dilation_h", "dilation_w"})
        {
            ASSERT_EQ(focus->pins.count(dilation), 1U) << dilation;
            EXPECT_EQ(focus->pins.at(dilation), 1) << dilation;
        }
        // 2-D is the rank's `otherwise`, which pins nothing.
        EXPECT_EQ(focus->categoricalPins.count("spatial"), spatial == "2d" ? 0U : 1U);
    }
}

INSTANTIATE_TEST_SUITE_P(
    ConvolutionDeclarations,
    TestShippedConvolutionForms,
    ::testing::Values("conv_fwd", "conv_bwd_data", "conv_bwd_weights", "conv_bias_activation"));

TEST(TestShippedConvolutionFusion, AFusedConvolutionBuildsTheStagesItsFusionNames)
{
    // The declaration pairs a fusion without an activation with mode NONE and one with an
    // activation with any other mode; each point is one it admits.
    const auto metadata = test::shippedOperation("conv_bias_activation");
    const std::map<std::string, std::pair<std::string, std::vector<PointwiseMode>>> stages{
        {"bias_activation", {"GELU_FWD", {PointwiseMode::ADD, PointwiseMode::GELU_FWD}}},
        {"activation", {"GELU_FWD", {PointwiseMode::GELU_FWD}}},
        {"bias", {"NONE", {PointwiseMode::ADD}}},
        {"scale_bias", {"NONE", {PointwiseMode::MUL, PointwiseMode::ADD}}},
        {"scale_bias_activation",
         {"GELU_FWD", {PointwiseMode::MUL, PointwiseMode::ADD, PointwiseMode::GELU_FWD}}},
    };
    for(const auto& [fusion, modeAndStages] : stages)
    {
        const auto& [mode, expected] = modeAndStages;
        const auto point = test::convolutionPoint(metadata, {{"fusion", fusion}, {"mode", mode}});
        ASSERT_TRUE(detail::satisfiesConstraints(metadata, point)) << detail::describe(point);
        const auto built = buildGraphFor(metadata, point);
        ASSERT_TRUE(built.ok()) << fusion << ": " << built.error;
        const auto* graph = asGraph(built.bytes);
        ASSERT_EQ(graph->nodes()->size(), expected.size() + 1) << fusion;
        int64_t previous
            = graph->nodes()->Get(0)->attributes_as_ConvolutionFwdAttributes()->y_tensor_uid();
        for(size_t i = 0; i < expected.size(); ++i)
        {
            const auto* pointwise = graph->nodes()
                                        ->Get(static_cast<flatbuffers::uoffset_t>(i + 1))
                                        ->attributes_as_PointwiseAttributes();
            ASSERT_NE(pointwise, nullptr) << fusion;
            EXPECT_EQ(pointwise->operation(), expected[i]) << fusion << " stage " << i;
            // Each stage reads the one before it; the last writes y.
            EXPECT_EQ(pointwise->in_0_tensor_uid(), previous) << fusion << " stage " << i;
            previous = pointwise->out_0_tensor_uid();
        }
        const auto tensors = tensorsByName(built.bytes);
        bool wroteY = false;
        for(const auto* tensor : *graph->tensors())
        {
            wroteY = wroteY || (tensor->name()->str() == "y" && tensor->uid() == previous);
        }
        EXPECT_TRUE(wroteY) << fusion << ": the last stage does not write y";
        if(fusion.rfind("scale", 0) == 0)
        {
            EXPECT_EQ(tensors.at("scale").first, (std::vector<int64_t>{1, 16, 1, 1})) << fusion;
        }
    }
}

TEST(TestShippedConvolutionFusion, AParameterisedActivationSetsItsScalars)
{
    const auto metadata = test::shippedOperation("conv_bias_activation");
    const auto activationBytes = [&metadata](const std::string& mode) {
        auto built = buildGraphFor(metadata, test::convolutionPoint(metadata, {{"mode", mode}}));
        EXPECT_TRUE(built.ok()) << mode << ": " << built.error;
        return std::move(built.bytes);
    };
    const auto lastActivation = [](const GraphBytes& bytes) {
        const auto* nodes = asGraph(bytes)->nodes();
        return nodes->Get(nodes->size() - 1)->attributes_as_PointwiseAttributes();
    };

    // RELU6 is a ReLU clipped at 6 above; its lower clip is left unset, as the cuDNN v8 layer
    // leaves a lower clip at the default 0, so the two encodings of one layer agree.
    const auto relu6Bytes = activationBytes("RELU6");
    ASSERT_FALSE(relu6Bytes.empty());
    const auto* clipped = lastActivation(relu6Bytes);
    ASSERT_NE(clipped, nullptr);
    EXPECT_EQ(clipped->operation(), PointwiseMode::RELU_FWD);
    EXPECT_EQ(clipped->relu_upper_clip(), flatbuffers::Optional<float>(6.0F));
    EXPECT_FALSE(clipped->relu_lower_clip().has_value());

    const auto leakyBytes = activationBytes("LEAKY_RELU");
    ASSERT_FALSE(leakyBytes.empty());
    const auto* sloped = lastActivation(leakyBytes);
    ASSERT_NE(sloped, nullptr);
    EXPECT_EQ(sloped->operation(), PointwiseMode::RELU_FWD);
    EXPECT_EQ(sloped->relu_lower_clip_slope(), flatbuffers::Optional<float>(0.1F));
    EXPECT_FALSE(sloped->relu_upper_clip().has_value());

    // A PointwiseMode name sets no scalar, as before the parameterised ones existed.
    const auto plainBytes = activationBytes("RELU_FWD");
    ASSERT_FALSE(plainBytes.empty());
    const auto* unclipped = lastActivation(plainBytes);
    ASSERT_NE(unclipped, nullptr);
    EXPECT_EQ(unclipped->operation(), PointwiseMode::RELU_FWD);
    EXPECT_FALSE(unclipped->relu_lower_clip().has_value());
    EXPECT_FALSE(unclipped->relu_upper_clip().has_value());
    EXPECT_FALSE(unclipped->relu_lower_clip_slope().has_value());
    EXPECT_FALSE(unclipped->swish_beta().has_value());
}

TEST(TestShippedConvolutionFusion, BiasAndScaleBiasEachHoldAFifthOfTheOperation)
{
    // NONE's weight, 20/3 against the activations' 10, is what gives the two activation-free
    // fusions a fifth each, as each fusion with an activation has.
    const auto metadata = test::shippedOperation("conv_bias_activation");
    size_t total = 0;
    const auto combinations = detail::categoricalCombinations(metadata.parameters, 0, 0, total);
    const auto sizes = detail::combinationSizes(metadata, combinations);
    std::map<std::string, double> fusion;
    double all = 0.0;
    for(size_t i = 0; i < combinations.size(); ++i)
    {
        fusion[std::get<std::string>(combinations[i].at("fusion"))] += sizes[i];
        all += sizes[i];
    }
    ASSERT_GT(all, 0.0);
    for(const auto& [name, size] : fusion)
    {
        EXPECT_NEAR(size / all, 0.2, 0.01) << name;
    }
    EXPECT_EQ(fusion.size(), 5U);
}

TEST(TestShippedConvolutionFusion, AFusionTheBuilderDoesNotKnowIsRefusedByName)
{
    const auto metadata = test::shippedOperation("conv_bias_activation");
    const auto built = buildGraphFor(
        metadata, test::convolutionPoint(metadata, {{"fusion", std::string("bias_gelu")}}));
    EXPECT_FALSE(built.ok());
    EXPECT_NE(built.error.find("fusion"), std::string::npos) << built.error;
    EXPECT_NE(built.error.find("scale_bias_activation"), std::string::npos) << built.error;
}

TEST(TestShippedConvolutionFusion, AScaleStageWithoutScaleDimsIsRefusedByName)
{
    auto metadata = test::shippedOperation("conv_bias_activation");
    auto& arguments = metadata.graphBuilder.arguments;
    arguments.erase(std::remove_if(arguments.begin(),
                                   arguments.end(),
                                   [](const BuilderArgument& argument) {
                                       return argument.name.rfind("scale", 0) == 0;
                                   }),
                    arguments.end());

    const auto scaled = buildGraphFor(
        metadata,
        test::convolutionPoint(
            metadata, {{"fusion", std::string("scale_bias")}, {"mode", std::string("NONE")}}));
    EXPECT_FALSE(scaled.ok());
    EXPECT_NE(scaled.error.find("scaleDims"), std::string::npos) << scaled.error;

    // Only the stages a fusion names read their arguments: without a scale it still builds.
    const auto biased = buildGraphFor(
        metadata,
        test::convolutionPoint(metadata,
                               {{"fusion", std::string("bias")}, {"mode", std::string("NONE")}}));
    EXPECT_TRUE(biased.ok()) << biased.error;
}

} // namespace hipdnn_corpus_gen
