// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include <array>
#include <cstdint>
#include <exception>
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include <gtest/gtest.h>
#include <hipdnn_flatbuffers_sdk/data_objects/convolution_wrw_attributes_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_plugin_sdk/ingestor/KernelDefinition.hpp>
#include <hipdnn_plugin_sdk/ingestor/NativeHooks.hpp>

#include "engines/kernel_ingestor_engine/KernelIngestorEngine.hpp"
#include "engines/kernel_ingestor_engine/packs/ConvWgradAotGeometry.hpp"
#include "tests/engines/kernel_ingestor_engine/packs/ConvWgradTestCatalog.hpp"
#include "tests/engines/kernel_ingestor_engine/packs/IngestorPackTestSupport.hpp"

/// @file ConvWgradMatcherTestSupport.hpp
/// What the wgrad AOT engines' matcher tests share: a backward-weight problem as hipDNN
/// graph tensors and a node, the graph matcher checks both engines run (the problem it
/// binds, the graphs it refuses), and a catalog instance as the kpack kernel the descriptor
/// loader delivers, prepared by the engine's KernelPrepareFn. The arch-specific device
/// properties and symbols stay in TestGfx950ConvWgradMatchers.cpp and
/// TestGfx1250ConvWgradMatchers.cpp.
namespace hip_kernel_provider::kernel_ingestor_engine::wgrad_matcher_test
{

namespace data_objects = hipdnn_flatbuffers_sdk::data_objects;
namespace wgrad = conv_wgrad_aot;
namespace catalog = wgrad_test_catalog;
using hipdnn_plugin_sdk::ingestor::DescriptorId;
using hipdnn_plugin_sdk::ingestor::DeviceProperties;
using hipdnn_plugin_sdk::ingestor::KernelDefinition;
using hipdnn_plugin_sdk::ingestor::KernelSourceKind;
using testing::GraphFixture;
using testing::PackSymbols;

struct TensorSpec
{
    std::vector<int64_t> dims;
    std::vector<int64_t> strides;
    data_objects::DataType dtype = data_objects::DataType::HALF;
    bool isVirtual = false;
};

/// dims [N, C, H, W] with packed NHWC strides.
inline TensorSpec nhwc(int64_t n, int64_t c, int64_t h, int64_t w)
{
    return TensorSpec{{n, c, h, w}, {h * w * c, 1, w * c, c}};
}

/// A wgrad graph: dY (uid 1) [2, 32, 14, 14], X (uid 2) [2, 32, 14, 14] and dW (uid 3)
/// [32, 32, 3, 3], all packed NHWC; 3x3, stride 1, padding 1.
struct GraphSpec
{
    std::array<TensorSpec, 3> tensors{nhwc(2, 32, 14, 14), nhwc(2, 32, 14, 14), nhwc(32, 32, 3, 3)};
    std::vector<int64_t> stride{1, 1};
    std::vector<int64_t> dilation{1, 1};
    std::vector<int64_t> prePadding{1, 1};
    std::vector<int64_t> postPadding{1, 1};
};

/// The packed NHWC graph of @p problem in @p dtype; std::nullopt when the problem has no
/// geometry.
inline std::optional<GraphSpec> graphSpec(const wgrad::Problem& problem,
                                          data_objects::DataType dtype)
{
    const auto geometry = wgrad::deriveGeometry(problem);
    if(!geometry)
    {
        return std::nullopt;
    }
    GraphSpec spec;
    spec.tensors = {nhwc(problem.n, problem.k, geometry->ho, geometry->wo),
                    nhwc(problem.n, problem.c, problem.hi, problem.wi),
                    nhwc(problem.k, geometry->cpg, problem.y, problem.x)};
    for(auto& tensor : spec.tensors)
    {
        tensor.dtype = dtype;
    }
    spec.stride = {problem.strideH, problem.strideW};
    spec.dilation = {problem.dilationH, problem.dilationW};
    spec.prePadding = spec.postPadding = {problem.padH, problem.padW};
    return spec;
}

/// The graph of @p spec, its node named @p nodeName.
inline flatbuffers::FlatBufferBuilder buildGraph(const GraphSpec& spec, std::string_view nodeName)
{
    flatbuffers::FlatBufferBuilder builder;
    std::vector<flatbuffers::Offset<data_objects::TensorAttributes>> tensors;
    for(size_t i = 0; i < spec.tensors.size(); ++i)
    {
        const auto& tensor = spec.tensors[i];
        const auto dims = builder.CreateVector(tensor.dims);
        const auto strides = builder.CreateVector(tensor.strides);
        data_objects::TensorAttributesBuilder tensorBuilder(builder);
        tensorBuilder.add_uid(static_cast<int64_t>(i + 1));
        tensorBuilder.add_data_type(tensor.dtype);
        tensorBuilder.add_dims(dims);
        tensorBuilder.add_strides(strides);
        tensorBuilder.add_virtual_(tensor.isVirtual);
        tensorBuilder.add_alignment(16);
        tensors.push_back(tensorBuilder.Finish());
    }
    const auto attributes = data_objects::CreateConvolutionWrwAttributesDirect(
                                builder,
                                /*x_tensor_uid=*/2,
                                /*dy_tensor_uid=*/1,
                                /*dw_tensor_uid=*/3,
                                &spec.prePadding,
                                &spec.postPadding,
                                &spec.stride,
                                &spec.dilation,
                                data_objects::ConvMode::CROSS_CORRELATION)
                                .Union();
    const std::vector<flatbuffers::Offset<data_objects::Node>> nodes{
        data_objects::CreateNodeDirect(builder,
                                       std::string(nodeName).c_str(),
                                       data_objects::DataType::FLOAT,
                                       data_objects::NodeAttributes::ConvolutionWrwAttributes,
                                       attributes)};
    const auto tensorVector = builder.CreateVector(tensors);
    const auto nodeVector = builder.CreateVector(nodes);
    data_objects::GraphBuilder graphBuilder(builder);
    graphBuilder.add_tensors(tensorVector);
    graphBuilder.add_nodes(nodeVector);
    builder.Finish(graphBuilder.Finish());
    return builder;
}

/// @p pack's graph matcher on the default graph in fp16 and bf16, on a device of
/// @p properties: it binds dY, X and dW, and states the problem under @p problemToken.
inline void expectBindsTheBackwardWeightTensorsAndTheProblem(const PackSymbols& pack,
                                                             std::string_view problemToken,
                                                             const DeviceProperties& properties,
                                                             std::string_view nodeName)
{
    for(const auto dtype : {data_objects::DataType::HALF, data_objects::DataType::BFLOAT16})
    {
        SCOPED_TRACE(static_cast<int>(dtype));
        GraphSpec spec;
        for(auto& tensor : spec.tensors)
        {
            tensor.dtype = dtype;
        }
        const GraphFixture fixture(buildGraph(spec, nodeName), properties);
        const auto bound = testing::matchesGraph(pack, fixture.context());
        ASSERT_TRUE(bound);
        EXPECT_EQ(hipdnn_plugin_sdk::ingestor::tryGetBoundInt(*bound, pack.inputAToken), 1);
        EXPECT_EQ(hipdnn_plugin_sdk::ingestor::tryGetBoundInt(*bound, pack.inputBToken), 2);
        EXPECT_EQ(hipdnn_plugin_sdk::ingestor::tryGetBoundInt(*bound, pack.outputToken), 3);
        const auto problem = bound->find(std::string(problemToken));
        ASSERT_NE(problem, bound->end());
        const auto* values = std::get_if<std::vector<int64_t>>(&problem->second);
        ASSERT_NE(values, nullptr);
        // dY, X, dW, then N, Hi, Wi, C, K, Y, X, sH, sW, pH, pW, dH, dW, groups, dtype.
        EXPECT_EQ(*values,
                  (std::vector<int64_t>{1,
                                        2,
                                        3,
                                        2,
                                        14,
                                        14,
                                        32,
                                        32,
                                        3,
                                        3,
                                        1,
                                        1,
                                        1,
                                        1,
                                        1,
                                        1,
                                        1,
                                        static_cast<int64_t>(dtype)}));
    }
}

/// @p pack's graph matcher accepts the default graph on a device of @p properties and
/// refuses every graph whose tensors disagree with the problem or leave the contract.
inline void expectRefusesTensorsThatDisagreeWithTheProblem(const PackSymbols& pack,
                                                           const DeviceProperties& properties,
                                                           std::string_view nodeName)
{
    struct RefusalCase
    {
        const char* name;
        std::function<void(GraphSpec&)> change;
    };
    const std::vector<RefusalCase> cases{
        // One storage dtype across dY, X and dW.
        {"bf16 dW", [](auto& s) { s.tensors[2].dtype = data_objects::DataType::BFLOAT16; }},
        {"bf16 X", [](auto& s) { s.tensors[1].dtype = data_objects::DataType::BFLOAT16; }},
        {"float tensors",
         [](auto& s) {
             for(auto& tensor : s.tensors)
             {
                 tensor.dtype = data_objects::DataType::FLOAT;
             }
         }},
        // Packed NHWC strides on every tensor.
        {"NCHW dY", [](auto& s) { s.tensors[0].strides = {6272, 196, 14, 1}; }},
        {"NCHW X", [](auto& s) { s.tensors[1].strides = {6272, 196, 14, 1}; }},
        {"NCHW dW", [](auto& s) { s.tensors[2].strides = {288, 9, 3, 1}; }},
        {"padded X row", [](auto& s) { s.tensors[1].strides = {7168, 1, 512, 32}; }},
        {"padded dY row", [](auto& s) { s.tensors[0].strides = {7168, 1, 512, 32}; }},
        // dY's dims against the problem X and dW state.
        {"dY batch mismatch", [](auto& s) { s.tensors[0] = nhwc(3, 32, 14, 14); }},
        {"dY channels mismatch", [](auto& s) { s.tensors[0] = nhwc(2, 16, 14, 14); }},
        {"dY height mismatch", [](auto& s) { s.tensors[0] = nhwc(2, 32, 13, 14); }},
        {"dY width mismatch", [](auto& s) { s.tensors[0] = nhwc(2, 32, 14, 15); }},
        {"dW channels do not divide X channels",
         [](auto& s) { s.tensors[2] = nhwc(32, 12, 3, 3); }},
        {"virtual dW", [](auto& s) { s.tensors[2].isVirtual = true; }},
        // Pre- and post-padding must agree per axis (the kernels take one padding each).
        {"post padding wider on H", [](auto& s) { s.postPadding = {2, 1}; }},
        {"post padding narrower on W", [](auto& s) { s.postPadding = {1, 0}; }},
        {"pre padding wider on W", [](auto& s) { s.prePadding = {1, 2}; }},
        // Two spatial axes only.
        {"3-D stride", [](auto& s) { s.stride = {1, 1, 1}; }},
        {"1-D dilation", [](auto& s) { s.dilation = {1}; }},
    };
    {
        const GraphFixture accepted(buildGraph(GraphSpec{}, nodeName), properties);
        ASSERT_TRUE(testing::matchesGraph(pack, accepted.context()));
    }
    for(const auto& [name, change] : cases)
    {
        SCOPED_TRACE(name);
        GraphSpec spec;
        change(spec);
        const GraphFixture fixture(buildGraph(spec, nodeName), properties);
        EXPECT_FALSE(testing::matchesGraph(pack, fixture.context()));
    }
}

inline DescriptorId idOf(uint32_t value, uint8_t tag)
{
    DescriptorId id{};
    id[0] = tag;
    id[12] = static_cast<uint8_t>(value >> 24U);
    id[13] = static_cast<uint8_t>(value >> 16U);
    id[14] = static_cast<uint8_t>(value >> 8U);
    id[15] = static_cast<uint8_t>(value);
    return id;
}

/// A kpack kernel carrying @p entry's complete metadata (KMD defaults applied), as the
/// descriptor loader delivers it, in pack @p pack and archive @p archive. The helper
/// registry is process-wide and keyed on (archive, pack), so each test uses its own packs.
inline KernelDefinition kernelOf(const catalog::Entry& entry,
                                 uint8_t pack,
                                 std::string_view namePrefix,
                                 const std::string& archive)
{
    KernelDefinition kernel;
    const auto& id = entry.text("instance_id");
    kernel.kernelId = idOf(static_cast<uint32_t>(std::hash<std::string>{}(id + entry.dtype)), pack);
    kernel.packId = idOf(0, pack);
    kernel.dispatchId = idOf(0, pack);
    kernel.source.kind = KernelSourceKind::KPACK;
    kernel.source.library = archive;
    kernel.name
        = std::string(namePrefix) + entry.dtype + "_" + entry.text("direct_variant") + "_" + id;
    for(const auto& [name, value] : entry.fields)
    {
        if(const auto* integer = std::get_if<int64_t>(&value))
        {
            kernel.metadata[name] = *integer;
        }
        else
        {
            kernel.metadata[name] = std::get<std::string>(value);
        }
    }
    return kernel;
}

/// Runs the KernelPrepareFn registered as @p pack's kernel matcher over @p kernels as the
/// engine's shared state does at load: each carries its prepared payload, and each helper
/// is filed for the main instances of its own pack to find.
inline void prepareKernels(std::vector<KernelDefinition>& kernels, const PackSymbols& pack)
{
    registerNativeIngestorSymbols();
    const auto prepareFn = hipdnn_plugin_sdk::ingestor::KernelPrepareRegistry::tryResolve(
        std::string(pack.kernelMatcher));
    ASSERT_NE(prepareFn, nullptr) << pack.kernelMatcher;
    for(auto& kernel : kernels)
    {
        kernel.prepared = prepareFn(kernel);
        kernel.preparedBy = prepareFn;
    }
}

inline data_objects::DataType dataTypeOf(const std::string& dtype)
{
    return dtype == "fp16" ? data_objects::DataType::HALF : data_objects::DataType::BFLOAT16;
}

/// @p pack's kernel matcher and fallback score over the whole @p Vectors catalog, every
/// kernel prepared by the engine's KernelPrepareFn in packs @p packBase (fp16) and
/// @p packBase + 1 (bf16), against the adapter's served matrix @p rows: on every row a
/// graph states, exactly the served instances match and score, helpers never match, and
/// no instance serves a graph of the other dtype. Every family the catalog ships serves
/// some row.
template <typename Vectors, typename Rows>
void expectServesWhatTheAdapterServes(const PackSymbols& pack,
                                      const Rows& rows,
                                      const DeviceProperties& properties,
                                      std::string_view nodeName,
                                      uint8_t packBase)
{
    const std::string prefix = std::string(Vectors::TARGET.arch) + "_conv_wgrad_aot_";
    const std::string archive = "test_" + prefix + "served.kpack";
    std::map<std::string, std::vector<KernelDefinition>> packs;
    uint8_t packId = packBase;
    for(const auto* dtype : {"fp16", "bf16"})
    {
        auto& kernels = packs[dtype];
        for(const auto& entry : catalog::catalogOf<Vectors>(dtype))
        {
            kernels.push_back(kernelOf(entry, packId, prefix, archive));
        }
        prepareKernels(kernels, pack);
        ++packId;
    }
    size_t graphs = 0;
    std::map<std::string, size_t> servedByFamily;
    for(const auto& row : rows)
    {
        const auto problem = catalog::toProblem(row.problem);
        const std::string dtype = row.dtype;
        const auto spec = graphSpec(problem, dataTypeOf(dtype));
        if(!spec)
        {
            continue;
        }
        ++graphs;
        const GraphFixture fixture(buildGraph(*spec, nodeName), properties);
        const auto bound = testing::matchesGraph(pack, fixture.context());
        ASSERT_TRUE(bound) << catalog::describe(problem);
        const auto& entries = catalog::catalogOf<Vectors>(dtype);
        const auto& own = packs.at(dtype);
        ASSERT_EQ(std::string_view(row.served).size(), own.size());
        for(size_t i = 0; i < own.size(); ++i)
        {
            const bool expected = row.served[i] == '1';
            const bool actual = testing::matchesKernel(pack, fixture.context(), own[i], *bound);
            EXPECT_EQ(actual, expected)
                << own[i].name << " on " << catalog::describe(problem) << " " << dtype;
            const auto score = testing::scoreKernel(pack, fixture.context(), own[i], *bound);
            EXPECT_EQ(score >= 0.0, expected) << own[i].name << " score " << score;
            if(actual)
            {
                const auto& entry = entries[i];
                ++servedByFamily[entry.instance->implicit ? std::string("implicit_gemm")
                                                          : entry.text("direct_variant")];
            }
        }
        for(const auto& kernel : packs.at(dtype == "fp16" ? "bf16" : "fp16"))
        {
            EXPECT_FALSE(testing::matchesKernel(pack, fixture.context(), kernel, *bound))
                << kernel.name;
        }
    }
    EXPECT_GT(graphs, 0U);
    for(const auto* dtype : {"fp16", "bf16"})
    {
        for(const auto& entry : catalog::catalogOf<Vectors>(dtype))
        {
            if(!entry.isHelper())
            {
                const auto family = entry.instance->implicit ? std::string("implicit_gemm")
                                                             : entry.text("direct_variant");
                EXPECT_GT(servedByFamily[family], 0U) << family;
            }
        }
    }
}

} // namespace hip_kernel_provider::kernel_ingestor_engine::wgrad_matcher_test
