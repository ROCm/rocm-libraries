// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <algorithm>
#include <array>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <iterator>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include <gtest/gtest.h>
#include <hip/hip_runtime_api.h>

#include <hipdnn_flatbuffers_sdk/data_objects/batchnorm_attributes_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/batchnorm_backward_attributes_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/batchnorm_inference_attributes_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/batchnorm_inference_attributes_variance_ext_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_plugin_sdk/PluginException.hpp>
#include <hipdnn_plugin_sdk/ingestor/DescriptorLoader.hpp>
#include <hipdnn_plugin_sdk/ingestor/MakeEngine.hpp>
#include <hipdnn_plugin_sdk/ingestor/NativeHooks.hpp>

#include "TestDescriptorRoot.hpp"

#include "engines/kernel_ingestor_engine/IngestorPacks.hpp"
#include "engines/kernel_ingestor_engine/packs/BatchnormAotGeometry.hpp"
#include "tests/engines/kernel_ingestor_engine/packs/BatchnormAotTestCatalog.hpp"
#include "tests/engines/kernel_ingestor_engine/packs/BatchnormAotTestGraphs.hpp"
#include "tests/engines/kernel_ingestor_engine/packs/Gfx950BatchnormBwdTestVectors.hpp"
#include "tests/engines/kernel_ingestor_engine/packs/Gfx950BatchnormFwdTrainTestVectors.hpp"
#include "tests/engines/kernel_ingestor_engine/packs/Gfx950BatchnormInferTestVectors.hpp"
#include "tests/engines/kernel_ingestor_engine/packs/IngestorPackTestSupport.hpp"

/**
 * @file TestGfx950BatchnormAotMatchers.cpp
 * @brief The native symbols of hipkernel:Gfx950BatchnormInferAot, hipkernel:Gfx950BatchnormFwdTrainAot
 *        and hipkernel:Gfx950BatchnormBwdAot, reached through the registry by the names their
 *        descriptors carry: the graph matchers' accept/refuse matrix (node types, layouts and
 *        ranks, dtypes, per-channel operands, optional operands, scalars, the contract's
 *        refusals), the kernel matchers against the rocKE adapter's served matrix over each
 *        catalog (golden graphs built as hipDNN graphs), the fallback score's catalog order, and
 *        the dispatch handlers' workspace and refusals up to code loading, and -- when this
 *        build packed the production tree -- the shipped bundles loaded through the real
 *        state manager: each golden graph's candidates are the adapter's, with distinct knob
 *        tuples, and a shipped kernel passes the pack's signature check. Host-only.
 */
namespace
{

using namespace hip_kernel_provider::kernel_ingestor_engine::testing;
using namespace hipdnn_plugin_sdk::ingestor;
namespace data_objects = hipdnn_flatbuffers_sdk::data_objects;
namespace kie = hip_kernel_provider::kernel_ingestor_engine;
namespace bn = kie::batchnorm_aot;
namespace support = kie::batchnorm_aot_test;

constexpr PackSymbols INFER{"hipkernel:Gfx950BatchnormInferAot",
                            "hipkernel.gfx950_batchnorm_infer_aot.graph_match",
                            "",
                            "hipkernel.gfx950_batchnorm_infer_aot.kernel_match",
                            "hipkernel.gfx950_batchnorm_infer_aot.score",
                            "hipkernel.gfx950_batchnorm_infer_aot.dispatch",
                            "gfx950_batchnorm_infer.x.uid",
                            "gfx950_batchnorm_infer.scale.uid",
                            "gfx950_batchnorm_infer.y.uid"};
constexpr PackSymbols FWD_TRAIN{"hipkernel:Gfx950BatchnormFwdTrainAot",
                                "hipkernel.gfx950_batchnorm_fwd_train_aot.graph_match",
                                "",
                                "hipkernel.gfx950_batchnorm_fwd_train_aot.kernel_match",
                                "hipkernel.gfx950_batchnorm_fwd_train_aot.score",
                                "hipkernel.gfx950_batchnorm_fwd_train_aot.dispatch",
                                "gfx950_batchnorm_fwd_train.x.uid",
                                "gfx950_batchnorm_fwd_train.scale.uid",
                                "gfx950_batchnorm_fwd_train.y.uid"};
constexpr PackSymbols BWD{"hipkernel:Gfx950BatchnormBwdAot",
                          "hipkernel.gfx950_batchnorm_bwd_aot.graph_match",
                          "",
                          "hipkernel.gfx950_batchnorm_bwd_aot.kernel_match",
                          "hipkernel.gfx950_batchnorm_bwd_aot.score",
                          "hipkernel.gfx950_batchnorm_bwd_aot.dispatch",
                          "gfx950_batchnorm_bwd.x.uid",
                          "gfx950_batchnorm_bwd.scale.uid",
                          "gfx950_batchnorm_bwd.dx.uid"};

const PackSymbols& packOf(bn::Op op)
{
    if(op == bn::Op::INFER)
    {
        return INFER;
    }
    return op == bn::Op::FWD_TRAIN ? FWD_TRAIN : BWD;
}

using namespace kie::batchnorm_aot_test::graphs;

/// The problem the graph matcher bound (the private problem token), or nullopt.
std::optional<std::vector<int64_t>> boundProblem(const PackSymbols& pack, const BnGraph& graph)
{
    const auto fixture = fixtureOf(graph);
    const auto bound = matchesGraph(pack, fixture.context());
    if(!bound)
    {
        return std::nullopt;
    }
    const auto token
        = "_" + std::string(pack.inputAToken.substr(0, pack.inputAToken.find('.'))) + ".problem";
    const auto it = bound->find(token);
    if(it == bound->end())
    {
        return std::vector<int64_t>{};
    }
    const auto& values = std::get<std::vector<int64_t>>(it->second);
    return std::vector<int64_t>(values.begin(), values.begin() + 11);
}

std::vector<int64_t> problemValues(const bn::Problem& p)
{
    return {static_cast<int64_t>(p.op),
            static_cast<int64_t>(p.layout),
            p.n,
            p.c,
            p.h,
            p.w,
            static_cast<int64_t>(p.dtype),
            static_cast<int64_t>(p.outDtype),
            static_cast<int64_t>(p.statForm),
            p.running ? 1 : 0,
            p.saved ? 1 : 0};
}

bool accepts(const BnGraph& graph)
{
    return boundProblem(packOf(graph.op), graph).has_value();
}

// -- graph matchers ----------------------------------------------------------

TEST(TestGfx950BatchnormAotGraphMatcher, BindsTheProblemOfEveryNodeTypeLayoutAndDtype)
{
    for(const auto op : {bn::Op::INFER, bn::Op::FWD_TRAIN, bn::Op::BWD})
    {
        for(const auto layout : {bn::Layout::NCHW, bn::Layout::NHWC})
        {
            for(const auto dtype : {bn::Dtype::FP16, bn::Dtype::BF16, bn::Dtype::FP32})
            {
                for(const auto out : {bn::OutDtype::SAME, bn::OutDtype::FP32})
                {
                    auto p = problem(op, layout, dtype, out);
                    const auto bound = boundProblem(packOf(op), graphOf(p));
                    if(dtype == bn::Dtype::FP32 && out == bn::OutDtype::FP32)
                    {
                        // f32 X: the f32 stream is "same".
                        p.outDtype = bn::OutDtype::SAME;
                    }
                    ASSERT_TRUE(bound) << support::describe(p);
                    EXPECT_EQ(*bound, problemValues(p)) << support::describe(p);
                }
            }
        }
        // Only the engine's own node type.
        for(const auto other : {bn::Op::INFER, bn::Op::FWD_TRAIN, bn::Op::BWD})
        {
            if(other != op)
            {
                EXPECT_FALSE(
                    matchesGraph(packOf(other), fixtureOf(graphOf(problem(op))).context()));
            }
        }
    }
    // Both inference node types.
    auto inv = problem(bn::Op::INFER);
    inv.statForm = bn::StatForm::INV_VAR;
    const auto bound = boundProblem(INFER, graphOf(inv));
    ASSERT_TRUE(bound);
    EXPECT_EQ(*bound, problemValues(inv));
}

TEST(TestGfx950BatchnormAotGraphMatcher, FoldsRankThreeAndFiveIntoHeightAndWidth)
{
    for(const auto layout : {bn::Layout::NCHW, bn::Layout::NHWC})
    {
        const auto p = problem(bn::Op::FWD_TRAIN, layout);
        auto ncl = p;
        ncl.h = 1;
        ncl.w = 37;
        auto bound = boundProblem(FWD_TRAIN, graphOf(ncl, {8, 64, 37}));
        ASSERT_TRUE(bound);
        EXPECT_EQ(*bound, problemValues(ncl));
        auto ncdhw = p;
        ncdhw.h = int64_t{3} * 5;
        ncdhw.w = 7;
        bound = boundProblem(FWD_TRAIN, graphOf(ncdhw, {8, 64, 3, 5, 7}));
        ASSERT_TRUE(bound);
        EXPECT_EQ(*bound, problemValues(ncdhw));
    }
    // Rank 2 and 6 are outside the contract.
    const auto p = problem(bn::Op::INFER);
    EXPECT_FALSE(accepts(graphOf(p, {8, 64})));
    EXPECT_FALSE(accepts(graphOf(p, {8, 64, 2, 2, 2, 2})));
}

TEST(TestGfx950BatchnormAotGraphMatcher, ReadsTheOptionalOperandsAsTheAdapterDoes)
{
    // Forward training: running statistics all or none, the saved pair both or neither, a
    // virtual saved pair not requested.
    auto noRunning = problem(bn::Op::FWD_TRAIN);
    noRunning.running = false;
    auto bound = boundProblem(FWD_TRAIN, graphOf(noRunning));
    ASSERT_TRUE(bound);
    EXPECT_EQ((*bound)[9], 0);
    auto partial = graphOf(problem(bn::Op::FWD_TRAIN));
    partial.tensors.erase(MOMENTUM);
    partial.fieldUids["momentum"] = 99;
    EXPECT_FALSE(accepts(partial));
    auto unsaved = problem(bn::Op::FWD_TRAIN);
    unsaved.saved = false;
    bound = boundProblem(FWD_TRAIN, graphOf(unsaved));
    ASSERT_TRUE(bound);
    EXPECT_EQ((*bound)[10], 0);
    auto virtualSaved = graphOf(problem(bn::Op::FWD_TRAIN));
    virtualSaved.tensors[MEAN].isVirtual = virtualSaved.tensors[STAT].isVirtual = true;
    bound = boundProblem(FWD_TRAIN, virtualSaved);
    ASSERT_TRUE(bound);
    EXPECT_EQ((*bound)[10], 0);
    auto halfVirtual = graphOf(problem(bn::Op::FWD_TRAIN));
    halfVirtual.tensors[MEAN].isVirtual = true;
    EXPECT_FALSE(accepts(halfVirtual));
    auto oneSaved = graphOf(problem(bn::Op::FWD_TRAIN));
    oneSaved.savedInv = false;
    oneSaved.tensors.erase(STAT);
    EXPECT_FALSE(accepts(oneSaved));

    // Backward: both saved statistics read; either absent recomputes both.
    for(const auto [mean, inv] :
        {std::pair{true, false}, std::pair{false, true}, std::pair{false, false}})
    {
        auto graph = graphOf(problem(bn::Op::BWD));
        graph.savedMean = mean;
        graph.savedInv = inv;
        bound = boundProblem(BWD, graph);
        ASSERT_TRUE(bound) << mean << inv;
        EXPECT_EQ((*bound)[10], 0);
    }
    bound = boundProblem(BWD, graphOf(problem(bn::Op::BWD)));
    ASSERT_TRUE(bound);
    EXPECT_EQ((*bound)[10], 1);
}

TEST(TestGfx950BatchnormAotGraphMatcher, RefusesEverythingOutsideTheGraphContract)
{
    const auto base = [] { return graphOf(problem(bn::Op::FWD_TRAIN)); };
    ASSERT_TRUE(accepts(base()));
    // The device.
    EXPECT_FALSE(matchesGraph(FWD_TRAIN, fixtureOf(base(), gfx950Properties("gfx942")).context()));
    auto wave32 = gfx950Properties();
    wave32.warpSize = 32;
    EXPECT_FALSE(matchesGraph(FWD_TRAIN, fixtureOf(base(), wave32).context()));
    const std::vector<std::pair<std::string, std::function<void(BnGraph&)>>> refusals{
        {"two nodes", [](BnGraph& g) { g.nodeCount = 2; }},
        {"half compute", [](BnGraph& g) { g.compute = data_objects::DataType::HALF; }},
        {"unpacked x",
         [](BnGraph& g) {
             g.tensors[X].strides = {int64_t{64} * 14 * 14 * 2, int64_t{14} * 14, 14, 1};
         }},
        {"y in another layout",
         [](BnGraph& g) {
             g.tensors[Y].strides = packedStrides(g.tensors[Y].dims, bn::Layout::NHWC);
         }},
        {"y of another shape", [](BnGraph& g) { g.tensors[Y].dims[3] = 15; }},
        {"f16 y beside bf16 x",
         [](BnGraph& g) { g.tensors[X].dtype = data_objects::DataType::BFLOAT16; }},
        {"f16 y beside f32 x",
         [](BnGraph& g) { g.tensors[X].dtype = data_objects::DataType::FLOAT; }},
        {"double x",
         [](BnGraph& g) {
             g.tensors[X].dtype = g.tensors[Y].dtype = data_objects::DataType::DOUBLE;
         }},
        {"f16 scale", [](BnGraph& g) { g.tensors[SCALE].dtype = data_objects::DataType::HALF; }},
        {"scale of another rank",
         [](BnGraph& g) {
             g.tensors[SCALE].dims = {64};
             g.tensors[SCALE].strides = {1};
         }},
        {"scale not per channel", [](BnGraph& g) { g.tensors[SCALE].dims[2] = 14; }},
        {"strided scale", [](BnGraph& g) { g.tensors[SCALE].strides[1] = 2; }},
        {"virtual x", [](BnGraph& g) { g.tensors[X].isVirtual = true; }},
        {"8-byte aligned x", [](BnGraph& g) { g.tensors[X].alignment = 8; }},
        {"24-byte aligned y", [](BnGraph& g) { g.tensors[Y].alignment = 24; }},
        {"4-byte aligned scale", [](BnGraph& g) { g.tensors[SCALE].alignment = 4; }},
        {"ragged x", [](BnGraph& g) { g.tensors[X].raggedOffsetUid = SCALE; }},
        {"override shapes", [](BnGraph& g) { g.overrideShape = true; }},
        {"zero extent", [](BnGraph& g) { g.tensors[X].dims[2] = g.tensors[Y].dims[2] = 0; }},
        {"negative extent", [](BnGraph& g) { g.tensors[X].dims[3] = g.tensors[Y].dims[3] = -14; }},
        {"virtual running statistic", [](BnGraph& g) { g.tensors[NEXT_VAR].isVirtual = true; }},
        {"device epsilon", [](BnGraph& g) { g.tensors[EPS].value.reset(); }},
        {"negative epsilon", [](BnGraph& g) { g.tensors[EPS].value = -1.0; }},
        {"two-element epsilon",
         [](BnGraph& g) {
             g.tensors[EPS].dims = {2};
             g.tensors[EPS].strides = {1};
         }},
        {"peer statistics", [](BnGraph& g) { g.peerStats = {MEAN}; }},
        {"y bound to x", [](BnGraph& g) { g.fieldUids["y"] = X; }},
        {"missing tensor", [](BnGraph& g) { g.tensors.erase(BIAS); }},
    };
    for(const auto& [what, edit] : refusals)
    {
        auto graph = base();
        edit(graph);
        EXPECT_FALSE(accepts(graph)) << what;
    }
    // The declared alignment (the UED claims graph schema 1.3.0): any multiple of 16 bytes is
    // served, as the 8-, 24- and 4-byte ones above are refused.
    for(const int64_t alignment : {32, 64, 256})
    {
        auto aligned = base();
        for(auto& [uid, tensor] : aligned.tensors)
        {
            tensor.alignment = alignment;
        }
        EXPECT_TRUE(accepts(aligned)) << "alignment " << alignment;
    }
    // An unset compute type reads as f32.
    auto unsetCompute = base();
    unsetCompute.compute = data_objects::DataType::UNSET;
    EXPECT_TRUE(accepts(unsetCompute));
    // A runtime epsilon is checked at launch, not here.
    auto runtimeEps = base();
    runtimeEps.tensors[EPS].runtimeScalar = true;
    EXPECT_TRUE(accepts(runtimeEps));
    // The adapter's contract refusals: 2**31 elements, one value per channel in training.
    auto huge = problem(bn::Op::INFER);
    huge.n = 8192;
    huge.c = 1024;
    huge.h = huge.w = 8;
    EXPECT_TRUE(accepts(graphOf(huge)));
    huge.h = huge.w = 32;
    EXPECT_FALSE(accepts(graphOf(huge)));
    auto single = problem(bn::Op::FWD_TRAIN);
    single.n = single.h = single.w = 1;
    EXPECT_FALSE(accepts(graphOf(single)));
    single.op = bn::Op::BWD;
    single.running = false;
    EXPECT_TRUE(accepts(graphOf(single)));
    single.op = bn::Op::INFER;
    single.saved = false;
    EXPECT_TRUE(accepts(graphOf(single)));
}

TEST(TestGfx950BatchnormAotGraphMatcher, RefusesInferenceAndBackwardGraphsOutsideTheirContracts)
{
    using Edit = std::pair<std::string, std::function<void(BnGraph&)>>;
    const auto expectRefused = [](const BnGraph& base, const std::vector<Edit>& refusals) {
        ASSERT_TRUE(accepts(base));
        for(const auto& [what, edit] : refusals)
        {
            auto graph = base;
            edit(graph);
            EXPECT_FALSE(accepts(graph)) << what;
        }
    };
    // Inference, both statistic forms.
    const std::vector<Edit> inferRefusals{
        {"f16 mean", [](BnGraph& g) { g.tensors[MEAN].dtype = data_objects::DataType::HALF; }},
        {"variance not per channel", [](BnGraph& g) { g.tensors[STAT].dims[2] = 14; }},
        {"strided bias", [](BnGraph& g) { g.tensors[BIAS].strides[1] = 2; }},
        {"virtual mean", [](BnGraph& g) { g.tensors[MEAN].isVirtual = true; }},
        {"bf16 y beside f16 x",
         [](BnGraph& g) { g.tensors[Y].dtype = data_objects::DataType::BFLOAT16; }},
        {"y bound to the mean", [](BnGraph& g) { g.fieldUids["y"] = MEAN; }},
    };
    auto varExt = problem(bn::Op::INFER);
    varExt.statForm = bn::StatForm::VAR_EPS;
    auto varExtRefusals = inferRefusals;
    varExtRefusals.emplace_back("negative epsilon",
                                [](BnGraph& g) { g.tensors[EPS].value = -1.0; });
    varExtRefusals.emplace_back("device epsilon", [](BnGraph& g) { g.tensors[EPS].value.reset(); });
    expectRefused(graphOf(varExt), varExtRefusals);
    auto invVar = varExt;
    invVar.statForm = bn::StatForm::INV_VAR;
    expectRefused(graphOf(invVar), inferRefusals);

    // Backward, with and without saved statistics.
    const std::vector<Edit> bwdRefusals{
        {"bf16 dx beside f16 x",
         [](BnGraph& g) { g.tensors[DX].dtype = data_objects::DataType::BFLOAT16; }},
        {"f32 dx beside f16 x",
         [](BnGraph& g) { g.tensors[DX].dtype = data_objects::DataType::FLOAT; }},
        {"dx of another shape", [](BnGraph& g) { g.tensors[DX].dims[3] = 15; }},
        {"dx in another layout",
         [](BnGraph& g) {
             g.tensors[DX].strides = packedStrides(g.tensors[DX].dims, bn::Layout::NHWC);
         }},
        {"f16 dscale", [](BnGraph& g) { g.tensors[DSCALE].dtype = data_objects::DataType::HALF; }},
        {"dbias not per channel", [](BnGraph& g) { g.tensors[DBIAS].dims[2] = 14; }},
        {"virtual dscale", [](BnGraph& g) { g.tensors[DSCALE].isVirtual = true; }},
        {"peer statistics", [](BnGraph& g) { g.peerStats = {SCALE}; }},
        {"dx bound to dy", [](BnGraph& g) { g.fieldUids["dx"] = Y; }},
    };
    auto bwd = problem(bn::Op::BWD);
    bwd.saved = false;
    expectRefused(graphOf(bwd), bwdRefusals);
    bwd.saved = true;
    auto savedRefusals = bwdRefusals;
    savedRefusals.emplace_back(
        "f16 saved mean", [](BnGraph& g) { g.tensors[MEAN].dtype = data_objects::DataType::HALF; });
    savedRefusals.emplace_back("saved inverse std not per channel",
                               [](BnGraph& g) { g.tensors[STAT].dims[3] = 14; });
    expectRefused(graphOf(bwd), savedRefusals);
    // dY may be f32 beside a 16-bit X; dX stays X's dtype.
    auto f32Dy = graphOf(bwd);
    f32Dy.tensors[Y].dtype = data_objects::DataType::FLOAT;
    EXPECT_TRUE(accepts(f32Dy));
}

// -- kernel matchers, score, dispatch -----------------------------------------

/// A catalog instance as the descriptor loader delivers its packed kernel: kpack, its KMD
/// metadata, the label as its symbol, in pack @p pack.
KernelDefinition kernelOf(const support::Entry& entry,
                          const std::vector<std::string_view>& stringFields,
                          uint8_t pack)
{
    KernelDefinition kernel;
    kernel.kernelId[0] = pack;
    const auto hash = std::hash<std::string>{}(entry.label);
    for(size_t i = 0; i < 8; ++i)
    {
        kernel.kernelId[8 + i] = static_cast<uint8_t>(hash >> (8 * i));
    }
    kernel.packId[0] = pack;
    kernel.source.kind = KernelSourceKind::KPACK;
    kernel.source.symbol = entry.label;
    kernel.name = entry.label;
    for(const auto& [name, value] : entry.fields.values)
    {
        if(std::find(stringFields.begin(), stringFields.end(), name) != stringFields.end())
        {
            kernel.metadata[name] = value;
        }
        else
        {
            kernel.metadata[name] = static_cast<int64_t>(std::stoll(value));
        }
    }
    return kernel;
}

/// @p dtype's catalog of an engine as one pack, prepared as the engine's shared state
/// prepares it, in catalog order.
template <typename Vectors>
std::vector<KernelDefinition>
    catalogPack(const PackSymbols& pack, std::string_view dtype, uint8_t id)
{
    const std::vector<std::string_view> stringFields(Vectors::STRING_FIELDS.begin(),
                                                     Vectors::STRING_FIELDS.end());
    std::vector<KernelDefinition> kernels;
    for(const auto& entry : support::catalog(Vectors::catalogInstances(), dtype))
    {
        kernels.push_back(kernelOf(entry, stringFields, id));
    }
    kie::registerNativeIngestorSymbols();
    const auto prepareFn = KernelPrepareRegistry::tryResolve(std::string(pack.kernelMatcher));
    EXPECT_NE(prepareFn, nullptr);
    for(auto& kernel : kernels)
    {
        kernel.prepared = prepareFn(kernel);
        kernel.preparedBy = prepareFn;
    }
    return kernels;
}

/// Sets the read-once capacity override for a scope (the vectors assume 2048).
struct ResidentCtas
{
    explicit ResidentCtas(int64_t ctas)
    {
        kie::setBatchnormAotResidentCtasForTesting(ctas);
    }
    ~ResidentCtas()
    {
        kie::setBatchnormAotResidentCtasForTesting(0);
    }
    ResidentCtas(const ResidentCtas&) = delete;
    ResidentCtas& operator=(const ResidentCtas&) = delete;
};

/// Every golden problem as a hipDNN graph: the graph matcher refuses exactly the problems the
/// contract refuses, and over the catalog of the problem's dtype the kernel matcher serves
/// exactly what the adapter serves; the best score goes to the instance the adapter's static
/// default order picks.
template <typename Vectors>
void expectKernelMatchersServeWhatTheAdapterServes(const PackSymbols& pack, uint8_t packBase)
{
    const ResidentCtas capacity(Vectors::RO_CAPACITY);
    std::map<bn::Dtype, std::vector<KernelDefinition>> packs;
    uint8_t id = packBase;
    for(const auto dtype : {bn::Dtype::FP16, bn::Dtype::BF16, bn::Dtype::FP32})
    {
        packs[dtype] = catalogPack<Vectors>(pack, bn::nameOf(bn::DTYPE_NAMES, dtype), id++);
    }
    size_t served = 0;
    size_t ambiguous = 0;
    for(const auto& row : Vectors::servedMatrix())
    {
        const auto p = support::toProblem(row.problem);
        if(p.n <= 0 || p.c <= 0 || p.h <= 0 || p.w <= 0)
        {
            continue;
        }
        const auto fixture = fixtureOf(graphOf(p));
        const auto bound = matchesGraph(pack, fixture.context());
        const bool fp32Upcast = p.dtype == bn::Dtype::FP32 && p.outDtype == bn::OutDtype::FP32;
        if(std::string_view(row.refusal).empty() != bound.has_value() && !fp32Upcast)
        {
            ADD_FAILURE() << support::describe(p) << " refusal [" << row.refusal << "]";
            continue;
        }
        if(!bound || fp32Upcast)
        {
            continue;
        }
        // C == 1 or a spatial size of 1 is the same memory in both layouts: the graph reads
        // channel-first, so the problem the vectors state channel-last is another one here.
        const auto& token = std::get<std::vector<int64_t>>(
            bound->at("_" + std::string(pack.inputAToken.substr(0, pack.inputAToken.find('.')))
                      + ".problem"));
        if(token[1] != static_cast<int64_t>(p.layout))
        {
            EXPECT_TRUE(p.layout == bn::Layout::NHWC && (p.c == 1 || p.h * p.w == 1))
                << support::describe(p);
            EXPECT_EQ(token[1], static_cast<int64_t>(bn::Layout::NCHW));
            ++ambiguous;
            continue;
        }
        const auto& kernels = packs[p.dtype];
        ASSERT_EQ(std::string_view(row.served).size(), kernels.size());
        double best = -1.0;
        std::optional<size_t> bestIndex;
        for(size_t i = 0; i < kernels.size(); ++i)
        {
            const bool matches = matchesKernel(pack, fixture.context(), kernels[i], *bound);
            EXPECT_EQ(matches, row.served[i] == '1')
                << kernels[i].name << " on " << support::describe(p);
            const auto score = scoreKernel(pack, fixture.context(), kernels[i], *bound);
            EXPECT_EQ(score >= 0.0, matches) << kernels[i].name;
            if(matches)
            {
                ++served;
                if(score > best)
                {
                    best = score;
                    bestIndex = i;
                }
            }
        }
        EXPECT_EQ(bestIndex ? static_cast<int64_t>(*bestIndex) : int64_t{-1}, row.best)
            << support::describe(p);
    }
    EXPECT_GT(served, 0U);
    EXPECT_LT(ambiguous, Vectors::servedMatrix().size() / 4);
}

struct InferVectors
{
    static constexpr int64_t RO_CAPACITY = kie::gfx950_batchnorm_infer_test_vectors::RO_CAPACITY;
    static constexpr auto STRING_FIELDS = kie::gfx950_batchnorm_infer_test_vectors::STRING_FIELDS;
    static const auto& catalogInstances()
    {
        return kie::gfx950_batchnorm_infer_test_vectors::catalogInstances();
    }
    static const auto& servedMatrix()
    {
        return kie::gfx950_batchnorm_infer_test_vectors::servedMatrix();
    }
    static const auto& fullPlans()
    {
        return kie::gfx950_batchnorm_infer_test_vectors::fullPlans();
    }
};

struct FwdTrainVectors
{
    static constexpr int64_t RO_CAPACITY
        = kie::gfx950_batchnorm_fwd_train_test_vectors::RO_CAPACITY;
    static constexpr auto STRING_FIELDS
        = kie::gfx950_batchnorm_fwd_train_test_vectors::STRING_FIELDS;
    static const auto& catalogInstances()
    {
        return kie::gfx950_batchnorm_fwd_train_test_vectors::catalogInstances();
    }
    static const auto& servedMatrix()
    {
        return kie::gfx950_batchnorm_fwd_train_test_vectors::servedMatrix();
    }
    static const auto& fullPlans()
    {
        return kie::gfx950_batchnorm_fwd_train_test_vectors::fullPlans();
    }
};

struct BwdVectors
{
    static constexpr int64_t RO_CAPACITY = kie::gfx950_batchnorm_bwd_test_vectors::RO_CAPACITY;
    static constexpr auto STRING_FIELDS = kie::gfx950_batchnorm_bwd_test_vectors::STRING_FIELDS;
    static const auto& catalogInstances()
    {
        return kie::gfx950_batchnorm_bwd_test_vectors::catalogInstances();
    }
    static const auto& servedMatrix()
    {
        return kie::gfx950_batchnorm_bwd_test_vectors::servedMatrix();
    }
    static const auto& fullPlans()
    {
        return kie::gfx950_batchnorm_bwd_test_vectors::fullPlans();
    }
};

TEST(TestGfx950BatchnormAotKernelMatcher, InferServesWhatTheAdapterServes)
{
    expectKernelMatchersServeWhatTheAdapterServes<InferVectors>(INFER, 0x10);
}

TEST(TestGfx950BatchnormAotKernelMatcher, FwdTrainServesWhatTheAdapterServes)
{
    expectKernelMatchersServeWhatTheAdapterServes<FwdTrainVectors>(FWD_TRAIN, 0x20);
}

TEST(TestGfx950BatchnormAotKernelMatcher, BwdServesWhatTheAdapterServes)
{
    expectKernelMatchersServeWhatTheAdapterServes<BwdVectors>(BWD, 0x30);
}

TEST(TestGfx950BatchnormAotKernelMatcher, ABackwardInstanceNeedsItsHelpersInItsOwnPack)
{
    const ResidentCtas capacity(2048);
    // The fp16 backward catalog without its helpers: no primary that launches one serves.
    // The fused-statistics kernels launch none, so they still serve.
    const auto kernels = catalogPack<BwdVectors>(BWD, "fp16", 0x40);
    std::vector<KernelDefinition> primaries;
    std::vector<KernelDefinition> fused;
    for(const auto& kernel : kernels)
    {
        if(std::get<int64_t>(kernel.metadata.at("helper")) == 0)
        {
            (std::get<int64_t>(kernel.metadata.at("recompute_stats")) != 0 ? fused : primaries)
                .push_back(kernel);
        }
    }
    ASSERT_FALSE(fused.empty());
    kie::registerNativeIngestorSymbols();
    const auto prepareFn = KernelPrepareRegistry::tryResolve(std::string(BWD.kernelMatcher));
    for(auto* group : {&primaries, &fused})
    {
        for(auto& kernel : *group)
        {
            kernel.packId[0] = 0x41;
            kernel.prepared = prepareFn(kernel);
            kernel.preparedBy = prepareFn;
        }
    }
    auto p = problem(bn::Op::BWD);
    p.saved = false;
    const auto fixture = fixtureOf(graphOf(p));
    const auto bound = matchesGraph(BWD, fixture.context());
    ASSERT_TRUE(bound);
    size_t inFull = 0;
    for(const auto& kernel : kernels)
    {
        inFull += matchesKernel(BWD, fixture.context(), kernel, *bound) ? 1U : 0U;
    }
    EXPECT_GT(inFull, 0U);
    for(const auto& kernel : primaries)
    {
        EXPECT_FALSE(matchesKernel(BWD, fixture.context(), kernel, *bound)) << kernel.name;
    }
    size_t fusedServing = 0;
    for(const auto& kernel : fused)
    {
        fusedServing += matchesKernel(BWD, fixture.context(), kernel, *bound) ? 1U : 0U;
    }
    EXPECT_GT(fusedServing, 0U);
}

/// workspaceBytes() follows the plan; a kernel without a plan needs none and prepare()
/// refuses it; one with a plan reaches code loading (the descriptor names no archive).
template <typename Vectors>
void expectDispatchFollowsThePlans(const PackSymbols& pack, uint8_t packBase)
{
    const ResidentCtas capacity(Vectors::RO_CAPACITY);
    std::map<bn::Dtype, std::vector<KernelDefinition>> packs;
    uint8_t id = packBase;
    for(const auto dtype : {bn::Dtype::FP16, bn::Dtype::BF16, bn::Dtype::FP32})
    {
        packs[dtype] = catalogPack<Vectors>(pack, bn::nameOf(bn::DTYPE_NAMES, dtype), id++);
    }
    const auto& handler = dispatchHandler(pack);
    for(const auto& full : Vectors::fullPlans())
    {
        const auto& row = Vectors::servedMatrix()[full.row];
        const auto p = support::toProblem(row.problem);
        const auto fixture = fixtureOf(graphOf(p));
        const auto bound = matchesGraph(pack, fixture.context());
        ASSERT_TRUE(bound) << support::describe(p);
        const auto& kernels = packs[p.dtype];
        EXPECT_EQ(handler.workspaceBytes(fixture.context(), *bound, kernels[full.instance]),
                  static_cast<size_t>(full.serialized[0]))
            << kernels[full.instance].name << " on " << support::describe(p);
        try
        {
            handler.prepare(fixture.context(), *bound, kernels[full.instance]);
            ADD_FAILURE() << "preparation loaded a kernel from an empty archive path";
        }
        catch(const std::exception& error)
        {
            const std::string message = error.what();
            EXPECT_EQ(message.find("batchnorm contract"), std::string::npos) << message;
        }
        // A refused kernel of the same dtype: no workspace, and prepare() refuses it too.
        for(size_t i = 0; i < kernels.size(); ++i)
        {
            if(row.served[i] == '1')
            {
                continue;
            }
            EXPECT_EQ(handler.workspaceBytes(fixture.context(), *bound, kernels[i]), 0U);
            try
            {
                handler.prepare(fixture.context(), *bound, kernels[i]);
                ADD_FAILURE() << "prepared a refused kernel " << kernels[i].name;
            }
            catch(const hipdnn_plugin_sdk::HipdnnPluginException& error)
            {
                EXPECT_NE(std::string(error.what()).find("batchnorm contract"), std::string::npos)
                    << error.what();
            }
            break;
        }
        // Bindings other than the graph matcher's are refused.
        auto other = *bound;
        other[std::string(pack.inputAToken)] = int64_t{77};
        EXPECT_THROW(handler.prepare(fixture.context(), other, kernels[full.instance]),
                     hipdnn_plugin_sdk::HipdnnPluginException);
    }
}

TEST(TestGfx950BatchnormAotDispatch, InferWorkspaceFollowsThePlanAndPrepareReachesCodeLoading)
{
    expectDispatchFollowsThePlans<InferVectors>(INFER, 0x50);
}

TEST(TestGfx950BatchnormAotDispatch, FwdTrainWorkspaceFollowsThePlanAndPrepareReachesCodeLoading)
{
    expectDispatchFollowsThePlans<FwdTrainVectors>(FWD_TRAIN, 0x60);
}

TEST(TestGfx950BatchnormAotDispatch, BwdWorkspaceFollowsThePlanAndPrepareReachesCodeLoading)
{
    expectDispatchFollowsThePlans<BwdVectors>(BWD, 0x70);
}

#ifdef HIPKERNELPROVIDER_PRODUCT_DESCRIPTOR_RELDIR
using StateManager = KernelIngestorStateManager<::Handle>;

struct Shipped
{
    std::unique_ptr<StateManager> manager; ///< null when the bundle is not staged
    std::vector<std::string> knobs;
    std::set<std::string> primaries; ///< the kernels the engine offers as candidates (helper 0)
    std::set<std::string> helpers; ///< the kernels only another instance's plan launches
};

/// @p engineName's shipped bundle in the gfx950 shard of the production tree this build
/// packed, loaded once through the real state manager (the whole shard: a kernel's archive
/// sits at the shard root); a null manager when the bundle is not staged.
const Shipped& shipped(std::string_view engineName, std::string_view bundle)
{
    static std::map<std::string, Shipped, std::less<>> s_loaded;
    const auto found = s_loaded.find(engineName);
    if(found != s_loaded.end())
    {
        return found->second;
    }
    Shipped loaded;
    const auto shard = hip_kernel_provider::testing::descriptorSetRoot(
                           HIPKERNELPROVIDER_PRODUCT_DESCRIPTOR_RELDIR)
                       / "gfx950";
    std::error_code missing;
    if(std::filesystem::is_directory(shard / "rocKE" / bundle, missing))
    {
        kie::registerNativeIngestorSymbols();
        auto sets = resolveDescriptorSets(loadDescriptorCatalog(shard));
        const auto set = std::find_if(sets.begin(), sets.end(), [&](const auto& candidate) {
            return candidate.engine.name == engineName;
        });
        if(set == sets.end())
        {
            throw std::runtime_error("the staged gfx950 shard holds no " + std::string(engineName));
        }
        loaded.knobs = set->engine.knobs;
        for(const auto& pack : set->packs)
        {
            for(const auto& kernel : pack.kernels)
            {
                (std::get<int64_t>(kernel.metadata.at("helper")) == 0 ? loaded.primaries
                                                                      : loaded.helpers)
                    .insert(kernel.name);
            }
        }
        const auto graphMatch = set->engine.graphMatchNativeSymbol;
        loaded.manager = makeStateManager<::Handle>(std::move(*set), graphMatch);
    }
    return s_loaded.emplace(std::string(engineName), std::move(loaded)).first->second;
}

/// Each golden graph through the shipped bundle's state manager: its candidates are the
/// instances the adapter serves (count), every one of the problem's dtype, with distinct knob
/// tuples; and one candidate per kernel family passes prepare()'s signature check against the
/// packed code object's recorded ABI (loading needs a gfx950 device, which a host run lacks).
template <typename Vectors>
void expectShippedBundleServesWhatTheAdapterServes(const PackSymbols& pack, std::string_view bundle)
{
    const auto& loaded = shipped(pack.engineName, bundle);
    if(loaded.manager == nullptr)
    {
        GTEST_SKIP() << "this configuration packed no gfx950 production tree, so the shipped "
                     << pack.engineName << " bundle is not staged beside this binary";
    }
    const ResidentCtas capacity(Vectors::RO_CAPACITY);
    const auto& handler = dispatchHandler(pack);
    std::set<std::string> preparedFamilies;
    size_t graphs = 0;
    size_t candidates = 0;
    for(const auto& row : Vectors::servedMatrix())
    {
        const auto p = support::toProblem(row.problem);
        const bool ambiguousLayout = p.layout == bn::Layout::NHWC && (p.c == 1 || p.h * p.w == 1);
        if(!std::string_view(row.refusal).empty() || ambiguousLayout)
        {
            continue;
        }
        const auto fixture = fixtureOf(graphOf(p));
        const auto catalog = loaded.manager->unsortedCatalog(fixture.context());
        const auto expected = static_cast<size_t>(
            std::count(row.served, row.served + std::string_view(row.served).size(), '1'));
        EXPECT_EQ(catalog.entries.size(), expected) << support::describe(p);
        std::set<std::vector<int64_t>> tuples;
        for(const auto& kernel : catalog.entries)
        {
            EXPECT_EQ(std::get<std::string>(kernel->metadata.at("dtype")),
                      std::string(bn::nameOf(bn::DTYPE_NAMES, p.dtype)));
            EXPECT_EQ(std::get<int64_t>(kernel->metadata.at("helper")), 0) << kernel->name;
            EXPECT_EQ(loaded.helpers.count(kernel->name), 0U)
                << kernel->name << " is a helper offered as a candidate";
            std::vector<int64_t> tuple;
            for(const auto& knob : loaded.knobs)
            {
                const auto ordinal = loaded.manager->knobOrdinal(knob, kernel->metadata.at(knob));
                ASSERT_TRUE(ordinal) << knob;
                tuple.push_back(*ordinal);
            }
            EXPECT_TRUE(tuples.insert(tuple).second)
                << kernel->name << " repeats another candidate's knob tuple";
            const auto family = std::get<std::string>(kernel->metadata.at("kernel_family"))
                                + (p.saved ? "" : "_recompute");
            if(preparedFamilies.insert(family).second)
            {
                const auto bound = matchesGraph(pack, fixture.context());
                ASSERT_TRUE(bound);
                try
                {
                    handler.prepare(fixture.context(), *bound, *kernel);
                }
                catch(const std::exception& error)
                {
                    // A host run cannot load the code object; anything before that must pass.
                    const std::string message = error.what();
                    EXPECT_EQ(message.find("is packaged with arguments"), std::string::npos)
                        << message;
                    EXPECT_EQ(message.find("batchnorm contract"), std::string::npos) << message;
                    EXPECT_EQ(message.find("not in the instance's pack"), std::string::npos)
                        << message;
                    static_cast<void>(hipGetLastError());
                }
            }
        }
        ++graphs;
        candidates += catalog.entries.size();
    }
    EXPECT_GT(graphs, 50U);
    EXPECT_GT(candidates, graphs);
}

TEST(TestGfx950BatchnormAotCatalog, ShippedInferBundleServesWhatTheAdapterServes)
{
    expectShippedBundleServesWhatTheAdapterServes<InferVectors>(INFER,
                                                                "gfx950_batchnorm_infer_aot");
}

TEST(TestGfx950BatchnormAotCatalog, ShippedFwdTrainBundleServesWhatTheAdapterServes)
{
    expectShippedBundleServesWhatTheAdapterServes<FwdTrainVectors>(
        FWD_TRAIN, "gfx950_batchnorm_fwd_train_aot");
}

TEST(TestGfx950BatchnormAotCatalog, ShippedBwdBundleServesWhatTheAdapterServes)
{
    expectShippedBundleServesWhatTheAdapterServes<BwdVectors>(BWD, "gfx950_batchnorm_bwd_aot");
}

/// Every primary instance of the shipped bundle serves some problem, found by walking a grid of
/// shapes through the real state manager (a golden corpus is a sample, and an instance that no
/// problem reaches is dead weight in the catalog), and no helper is ever offered as a candidate.
void expectEveryPrimaryServesSomeProblem(const PackSymbols& pack,
                                         std::string_view bundle,
                                         bn::Op op)
{
    const auto& loaded = shipped(pack.engineName, bundle);
    if(loaded.manager == nullptr)
    {
        GTEST_SKIP() << "this configuration packed no gfx950 production tree, so the shipped "
                     << pack.engineName << " bundle is not staged beside this binary";
    }
    const ResidentCtas capacity(2048);
    std::set<std::string> reached;
    for(const auto layout : {bn::Layout::NCHW, bn::Layout::NHWC})
    {
        for(const auto dtype : {bn::Dtype::FP16, bn::Dtype::BF16, bn::Dtype::FP32})
        {
            for(const auto out : {bn::OutDtype::SAME, bn::OutDtype::FP32})
            {
                if(out == bn::OutDtype::FP32 && dtype == bn::Dtype::FP32)
                {
                    continue;
                }
                for(const int64_t n : {1, 2, 4, 8, 16, 32, 128})
                {
                    for(const int64_t c : {3, 5, 16, 40, 64, 80, 128, 256, 512, 1024})
                    {
                        for(const auto [h, w] :
                            std::vector<std::pair<int64_t, int64_t>>{{1, 1},
                                                                     {4, 4},
                                                                     {7, 7},
                                                                     {8, 8},
                                                                     {1, 200},
                                                                     {16, 16},
                                                                     {20, 20},
                                                                     {28, 28},
                                                                     {50, 50},
                                                                     {100, 100}})
                        {
                            bn::Problem p;
                            p.op = op;
                            p.layout = layout;
                            p.dtype = dtype;
                            p.outDtype = out;
                            p.n = n;
                            p.c = c;
                            p.h = h;
                            p.w = w;
                            p.statForm = op == bn::Op::INFER ? bn::StatForm::INV_VAR
                                                             : bn::StatForm::VAR_EPS;
                            p.running = false;
                            p.saved = true;
                            if(!bn::problemRefusal(p).empty())
                            {
                                continue;
                            }
                            // The backward both with and without saved statistics.
                            for(const bool saved : {true, false})
                            {
                                if(!saved && op != bn::Op::BWD)
                                {
                                    continue;
                                }
                                p.saved = saved;
                                const auto fixture = fixtureOf(graphOf(p));
                                for(const auto& kernel :
                                    loaded.manager->unsortedCatalog(fixture.context()).entries)
                                {
                                    EXPECT_EQ(loaded.helpers.count(kernel->name), 0U)
                                        << kernel->name << " is a helper offered as a candidate";
                                    reached.insert(kernel->name);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    std::vector<std::string> unreached;
    std::set_difference(loaded.primaries.begin(),
                        loaded.primaries.end(),
                        reached.begin(),
                        reached.end(),
                        std::back_inserter(unreached));
    EXPECT_TRUE(unreached.empty()) << unreached.size() << " of " << loaded.primaries.size()
                                   << " primary instance(s) serve no problem of the grid: "
                                   << ::testing::PrintToString(unreached);
}

TEST(TestGfx950BatchnormAotCatalog, EveryShippedInferInstanceServesSomeProblem)
{
    expectEveryPrimaryServesSomeProblem(INFER, "gfx950_batchnorm_infer_aot", bn::Op::INFER);
}

TEST(TestGfx950BatchnormAotCatalog, EveryShippedFwdTrainInstanceServesSomeProblem)
{
    expectEveryPrimaryServesSomeProblem(
        FWD_TRAIN, "gfx950_batchnorm_fwd_train_aot", bn::Op::FWD_TRAIN);
}

TEST(TestGfx950BatchnormAotCatalog, EveryShippedBwdInstanceServesSomeProblem)
{
    expectEveryPrimaryServesSomeProblem(BWD, "gfx950_batchnorm_bwd_aot", bn::Op::BWD);
}
#endif

} // namespace

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
