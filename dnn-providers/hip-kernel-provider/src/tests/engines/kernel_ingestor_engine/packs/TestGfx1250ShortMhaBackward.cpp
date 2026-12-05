// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <array>
#include <gtest/gtest.h>
#include <optional>

#include "engines/gfx1250_sdpa_engine/AlgorithmPlans.hpp"
#include "engines/kernel_ingestor_engine/packs/FlydslSdpaBwdTestGraphs.hpp"

namespace hip_kernel_provider::kernel_ingestor_engine::testing
{
namespace
{
namespace native = gfx1250_sdpa_engine;
namespace fb = hipdnn_flatbuffers_sdk::data_objects;

SdpaBwdSpec shortSpec(int64_t heads = 8)
{
    SdpaBwdSpec spec;
    spec.batch = 1;
    spec.heads = spec.kvHeads = heads;
    spec.dtype = fb::DataType::BFLOAT16;
    return spec.withEdit([](SdpaBwdGraph& graph) {
        graph.attributes.attnScaleValue = 0.125F;
        for(auto& tensor : graph.tensors)
        {
            if(tensor.name != "stats")
            {
                const auto& dims = tensor.dims;
                tensor.strides = {dims[1] * dims[2] * dims[3], dims[3], dims[1] * dims[3], 1};
            }
        }
    });
}

std::optional<native::BackwardPreview>
    preview(const SdpaBwdSpec& spec, const char* arch = "gfx1250", int warp = 32, size_t cap = 0)
{
    const auto builder = buildSdpaBwdGraph(spec);
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
        builder.GetBufferPointer(), builder.GetSize());
    hipdnn_plugin_sdk::ingestor::DeviceProperties properties;
    properties.gcnArchName = arch;
    properties.warpSize = warp;
    return native::previewBackward({graph, 0, properties}, cap);
}

bool selectsShort(const SdpaBwdSpec& spec, const char* arch = "gfx1250", int warp = 32)
{
    const auto result = preview(spec, arch, warp);
    return result && result->preferredTier == native::BackwardTier::ShortMha;
}

TEST(TestGfx1250ShortMhaBackward, QualifiedHeadsSelectDirectTierAtZeroWorkspaceCap)
{
    for(const auto heads : {4, 8, 16, 32})
    {
        SCOPED_TRACE(heads);
        const auto result = preview(shortSpec(heads));
        ASSERT_TRUE(result);
        EXPECT_EQ(result->preferredTier, native::BackwardTier::ShortMha);
        EXPECT_EQ(result->maxWorkspaceBytes, 0);
    }
    EXPECT_FALSE(selectsShort(shortSpec(), "gfx1251"));
    EXPECT_FALSE(selectsShort(shortSpec(), "gfx1250", 64));
}

TEST(TestGfx1250ShortMhaBackward, KvOwnedRequiresExactWorkspaceFit)
{
    for(const auto [seq, heads, bytes] :
        std::array<std::array<int64_t, 3>, 8>{{{32, 16, 264192},
                                               {64, 16, 1052672},
                                               {128, 16, 4202496},
                                               {256, 8, 8396800},
                                               {64, 8, 526336},
                                               {128, 8, 2101248},
                                               {64, 32, 2105344},
                                               {128, 32, 8404992}}})
    {
        SCOPED_TRACE(seq);
        auto spec = shortSpec(heads);
        spec.seqQ = spec.seqKv = seq;
        const auto fit = preview(spec, "gfx1250", 32, static_cast<size_t>(bytes));
        ASSERT_TRUE(fit.has_value());
        EXPECT_EQ(fit->preferredTier, native::BackwardTier::ShortMha);
        EXPECT_EQ(fit->maxWorkspaceBytes, static_cast<size_t>(bytes));
        EXPECT_FALSE(preview(spec, "gfx1250", 32, static_cast<size_t>(bytes - 1)).has_value());
        EXPECT_FALSE(preview(withCausal(spec), "gfx1250", 32, static_cast<size_t>(bytes)));
    }
}

TEST(TestGfx1250ShortMhaBackward, DeclinesUnmeasuredGeometryAndNonPlainGraphs)
{
    EXPECT_FALSE(selectsShort(shortSpec(12)));
    auto batch = shortSpec();
    batch.batch = 2;
    EXPECT_FALSE(selectsShort(batch));
    auto longer = shortSpec();
    longer.seqQ = longer.seqKv = 32;
    EXPECT_FALSE(selectsShort(longer));
    auto unmeasured = shortSpec(16);
    unmeasured.seqQ = unmeasured.seqKv = 256;
    EXPECT_FALSE(selectsShort(unmeasured));
    auto rectangular = shortSpec();
    rectangular.seqKv = 32;
    EXPECT_FALSE(selectsShort(rectangular));
    auto gqa = shortSpec();
    gqa.kvHeads = 4;
    EXPECT_FALSE(selectsShort(gqa));
    auto wider = shortSpec();
    wider.headDimQk = wider.headDimV = 128;
    EXPECT_FALSE(selectsShort(wider));
    auto half = shortSpec();
    half.dtype = fb::DataType::HALF;
    EXPECT_FALSE(selectsShort(half));
    EXPECT_FALSE(selectsShort(withCausal(shortSpec())));
    EXPECT_FALSE(selectsShort(withBias(shortSpec(), false)));
    EXPECT_FALSE(selectsShort(
        shortSpec().withEdit([](SdpaBwdGraph& graph) { graph.attributes.rightBound = 0; })));
    EXPECT_FALSE(selectsShort(shortSpec().withEdit([](SdpaBwdGraph& graph) {
        graph.attributes.diagonalAlignment = fb::DiagonalAlignment::BOTTOM_RIGHT;
    })));
    EXPECT_FALSE(selectsShort(
        shortSpec().withEdit([](SdpaBwdGraph& graph) { graph.overrideShape = true; })));
}

TEST(TestGfx1250ShortMhaBackward, EveryDataRoleRequiresPackedBshdAndLseRequiresHeadMajor)
{
    for(const auto* name : {"q", "k", "v", "o", "do", "dq", "dk", "dv"})
    {
        SCOPED_TRACE(name);
        EXPECT_FALSE(selectsShort(shortSpec().withEdit([=](SdpaBwdGraph& graph) {
            auto& tensor = graph.tensor(name);
            tensor.strides = denseStrides(tensor.dims);
        })));
    }
    EXPECT_FALSE(selectsShort(shortSpec().withEdit(
        [](SdpaBwdGraph& graph) { graph.tensor("stats").strides = {128, 1, 8, 1}; })));
    EXPECT_FALSE(selectsShort(shortSpec().withEdit(
        [](SdpaBwdGraph& graph) { graph.tensor("stats").strides = {256, 32, 1, 1}; })));
}
} // namespace
} // namespace hip_kernel_provider::kernel_ingestor_engine::testing
