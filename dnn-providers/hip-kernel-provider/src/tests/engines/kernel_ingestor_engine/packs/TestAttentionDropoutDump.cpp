// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <array>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include <hipdnn_plugin_sdk/PluginException.hpp>
#include <hipdnn_test_sdk/utilities/ScratchDirectory.hpp>

#include "engines/kernel_ingestor_engine/packs/AttentionDropoutDump.hpp"
#include "tests/engines/kernel_ingestor_engine/EmptyDescriptorTree.hpp"
#include "tests/engines/kernel_ingestor_engine/packs/AttentionDenseTestGraphs.hpp"
#include "tests/engines/kernel_ingestor_engine/packs/AttentionDropoutDumpTestSupport.hpp"
#include "tests/engines/kernel_ingestor_engine/packs/RockeKernelSignatures.hpp"

/**
 * @file TestAttentionDropoutDump.cpp
 * @brief The dropout dump rocKE's dense and unified 2D attention packs write
 *        (AttentionDropoutDump.hpp): which rng_dump a graph may name, where an attention
 *        kernel finds the dump op's pack and which of its kernels a device takes, and the
 *        dump launch's argument list against rocKE's (RockeKernelSignatures.hpp).
 */
namespace hip_kernel_provider::kernel_ingestor_engine::testing
{
namespace
{

using attention_dense_graphs::DROPOUT_DUMP_UID;
using attention_dense_graphs::GraphSpec;
using attention_dense_graphs::TensorSpec;
using attention_dense_graphs::withDropoutDump;
using attention_dense_graphs::withPhiloxDropout;
using attention_dropout::admitDropout;
using attention_dropout::dropoutDumpKernel;
using attention_dropout::dropoutDumpPackPath;
using attention_dropout::dropoutDumpProblem;
using attention_dropout::hasDropoutDumpPack;
using hipdnn_plugin_sdk::ingestor::KernelDefinition;
namespace graphs = attention_dense_graphs;
namespace data_objects = hipdnn_flatbuffers_sdk::data_objects;

using Extents = std::array<int64_t, 4>;

Extents extentsOf(const GraphSpec& spec)
{
    return {spec.batch, spec.numQueryHeads, spec.seqLenQ, spec.seqLenKv};
}

sdpa_graph::SdpaShape problemOf(const GraphSpec& spec)
{
    sdpa_graph::SdpaShape problem;
    problem.batch = spec.batch;
    problem.numQueryHeads = spec.numQueryHeads;
    problem.numKvHeads = spec.numKvHeads;
    problem.seqLenQ = spec.seqLenQ;
    problem.seqLenKv = spec.seqLenKv;
    problem.headSize = spec.headSize;
    return problem;
}

/// The dropout admission of @p spec, which every matcher runs before the dump's rules.
attention_dropout::DropoutAdmission admitted(const GraphSpec& spec)
{
    const graphs::Graph graph(GFX950_ATTENTION_DENSE, spec);
    const auto context = graph.context();
    const auto* node = sdpa_graph::sdpaNode(context);
    EXPECT_NE(node, nullptr);
    return admitDropout(context, *node, problemOf(spec));
}

/// dropoutDumpProblem() over @p spec, after the dropout admission it follows in every
/// matcher, at @p extents (the graph's own by default).
std::string dumpProblem(const GraphSpec& spec, std::optional<Extents> extents = std::nullopt)
{
    const graphs::Graph graph(GFX950_ATTENTION_DENSE, spec);
    const auto context = graph.context();
    const auto* node = sdpa_graph::sdpaNode(context);
    EXPECT_NE(node, nullptr);
    const auto admission = admitDropout(context, *node, problemOf(spec));
    EXPECT_TRUE(admission.served()) << admission.declineReason;
    const auto [batch, heads, seqLenQ, seqLenKv] = extents.value_or(extentsOf(spec));
    return dropoutDumpProblem(context, *node, admission.dropout, batch, heads, seqLenQ, seqLenKv);
}

GraphSpec philoxWithDump(bool byValue = false, float probability = 0.2F)
{
    return withDropoutDump(withPhiloxDropout(GraphSpec{}, byValue, probability));
}

/// The rng_dump tensor of @p spec, which withDropoutDump added last.
TensorSpec& dumpTensor(GraphSpec& spec)
{
    return spec.unnamedTensors.back();
}

void expectDeclined(const GraphSpec& spec, const std::string& reasonPart)
{
    const auto problem = dumpProblem(spec);
    EXPECT_NE(problem.find(reasonPart), std::string::npos) << problem;
}

TEST(TestAttentionDropoutDump, WritesAPackedFloatDumpOfAPhiloxDropout)
{
    for(const bool byValue : {false, true})
    {
        EXPECT_EQ(dumpProblem(philoxWithDump(byValue)), "") << "byValue " << byValue;
    }
    EXPECT_EQ(dumpProblem(GraphSpec{}), "");
    EXPECT_EQ(dumpProblem(withPhiloxDropout(GraphSpec{})), "");
}

/// Probability 0 runs the undropped launch, which draws no mask. rocKE's Python binder and
/// FlyDSL's forward decline this dump too, and the C++ engines serve what Python serves.
TEST(TestAttentionDropoutDump, DeclinesTheDumpOfAZeroProbability)
{
    for(const bool byValue : {false, true})
    {
        const auto admission = admitted(philoxWithDump(byValue, 0.0F));
        EXPECT_FALSE(admission.served()) << "byValue " << byValue;
        EXPECT_NE(admission.declineReason.find("no rng_dump at dropout probability 0"),
                  std::string::npos)
            << admission.declineReason;
    }
}

TEST(TestAttentionDropoutDump, DeclinesADumpWithoutAProbability)
{
    expectDeclined(withDropoutDump(GraphSpec{}), "without a dropout probability");
}

TEST(TestAttentionDropoutDump, DeclinesADumpOfAnotherTypeOrLayout)
{
    auto half = philoxWithDump();
    dumpTensor(half).dataType = data_objects::DataType::HALF;
    expectDeclined(half, "must be FLOAT");

    auto rank3 = philoxWithDump();
    dumpTensor(rank3).dims = {graphs::BATCH, graphs::HEADS, graphs::SEQ * graphs::SEQ};
    expectDeclined(rank3, "rank-4");

    auto wider = philoxWithDump();
    dumpTensor(wider).dims.back() += 1;
    expectDeclined(wider, "packed [B, Hq, Sq, Skv]");

    // Padded rows: the kernel writes row after row.
    auto padded = philoxWithDump();
    const int64_t row = graphs::SEQ + 4;
    dumpTensor(padded).strides = {graphs::HEADS * graphs::SEQ * row, graphs::SEQ * row, row, 1};
    expectDeclined(padded, "packed [B, Hq, Sq, Skv]");
}

/// An axis of one element is never stepped, so it may state any stride.
TEST(TestAttentionDropoutDump, WritesADumpWithAnyStrideOnAnAxisOfOneElement)
{
    auto spec = withPhiloxDropout(GraphSpec{});
    spec.batch = 1;
    spec = withDropoutDump(spec);
    dumpTensor(spec).strides = {7, graphs::SEQ * graphs::SEQ, graphs::SEQ, 1};
    EXPECT_EQ(dumpProblem(spec), "");
}

TEST(TestAttentionDropoutDump, DeclinesADumpThatIsNotAPlainDeviceTensor)
{
    auto isVirtual = philoxWithDump();
    dumpTensor(isVirtual).isVirtual = true;
    auto byValue = philoxWithDump();
    dumpTensor(byValue).passByValue = true;
    auto unaligned = philoxWithDump();
    dumpTensor(unaligned).alignmentBytes = 2;
    for(const auto& spec : {isVirtual, byValue, unaligned})
    {
        expectDeclined(spec, "plain device tensor at a 4-byte-aligned base");
    }
}

/// The dump kernel runs after the attention kernel, so a tensor it shares a uid with would be
/// overwritten.
TEST(TestAttentionDropoutDump, DeclinesADumpThatIsAlsoAnotherTensorOfTheNode)
{
    auto spec = philoxWithDump();
    spec.attnMaskUid = DROPOUT_DUMP_UID;
    expectDeclined(spec, "also another tensor of the node");
}

/// One workgroup of 256 per row, and the dispatch packet counts work-items in 32 bits:
/// 2^24 rows fill it.
TEST(TestAttentionDropoutDump, DeclinesMoreRowsThanTheLaunchGridHolds)
{
    constexpr int64_t SEQ_Q = int64_t{1} << 23;
    auto spec = philoxWithDump();
    dumpTensor(spec).dims = {graphs::BATCH, graphs::HEADS, SEQ_Q, graphs::SEQ};
    const Extents extents{graphs::BATCH, graphs::HEADS, SEQ_Q, graphs::SEQ};
    ASSERT_GT(graphs::BATCH * graphs::HEADS * SEQ_Q, int64_t{1} << 24);
    const auto problem = dumpProblem(spec, extents);
    EXPECT_NE(problem.find("more rows"), std::string::npos) << problem;
}

/// The packed strides are products of the extents, which must fit in int64.
TEST(TestAttentionDropoutDump, DeclinesADumpWhoseElementCountOverflows)
{
    const auto spec = philoxWithDump();
    const Extents extents{1, 1, int64_t{1} << 32, int64_t{1} << 32};
    const auto problem = dumpProblem(spec, extents);
    EXPECT_NE(problem.find("element count overflows"), std::string::npos) << problem;
}

/// The dump op is launched by the attention engines only: no graph asks for a keep mask
/// alone, so its own engine serves none.
TEST(TestAttentionDropoutDump, TheDumpOpsEngineServesNoGraph)
{
    const graphs::Graph graph(GFX950_ATTENTION_DENSE, philoxWithDump());
    const auto context = graph.context();
    EXPECT_FALSE(hipdnn_plugin_sdk::ingestor::GraphMatchRegistry::resolve(
                     "hipkernel.attention_dropout_dump.graph_match")(context)
                     .has_value());
    EXPECT_FALSE(hipdnn_plugin_sdk::ingestor::KernelMatcherRegistry::resolve(
        "hipkernel.attention_dropout_dump.kernel_match")(context, {}, KernelDefinition{}));
}

// ---------------------------------------------------------------------------
// The dump op's pack
// ---------------------------------------------------------------------------

/// The packer mirrors the authored layout into each shard: a home bundle holds its KDP, a
/// satellite its `artifacts/` folder, and the dump op sits beside both.
TEST(TestAttentionDropoutDump, FindsThePackBesideTheAttentionBundle)
{
    const std::filesystem::path family = "/shard/rocKE";
    const auto expected = family / "attention_dropout_dump" / "attention_dropout_dump.kdp.json";
    for(const auto& origin : {family / "gfx950_attention_dense",
                              family / "gfx950_attention_dense" / "",
                              family / "gfx950_attention_dense_dropout" / "artifacts"})
    {
        KernelDefinition kernel;
        kernel.originDirectory = origin;
        EXPECT_EQ(dropoutDumpPackPath(kernel), expected) << origin;
    }
}

TEST(TestAttentionDropoutDump, HasThePackOnlyInAShardThatShipsIt)
{
    KernelDefinition kernel;
    EXPECT_FALSE(hasDropoutDumpPack(kernel));
    kernel.originDirectory = emptyDescriptorTree() / "attention";
    EXPECT_FALSE(hasDropoutDumpPack(kernel));
    EXPECT_TRUE(hasDropoutDumpPack(withDropoutDumpPack(kernel)));
}

/// An attention kernel in a fresh shard holding @p packText as the dump op's pack.
class DumpShard
{
public:
    explicit DumpShard(const std::string& packText)
        : _tree(hipdnn_test_sdk::utilities::claimScratchDirectory("dropoutdumpkernel"))
    {
        _attention.originDirectory = writeDropoutDumpShard(_tree.path(), packText);
        _attention.treeRoot = _tree.path();
    }

    const KernelDefinition& attention() const
    {
        return _attention;
    }

    /// The refusal dropoutDumpKernel() throws for @p arch, or an empty string.
    std::string failure(const std::string& arch) const
    {
        try
        {
            dropoutDumpKernel(_attention, arch, "test: ");
        }
        catch(const hipdnn_plugin_sdk::HipdnnPluginException& error)
        {
            return error.what();
        }
        return {};
    }

private:
    hipdnn_test_sdk::utilities::ScopedDirectory _tree;
    KernelDefinition _attention;
};

TEST(TestAttentionDropoutDump, TakesThePacksKernelForTheDeviceArch)
{
    const DumpShard shard(dropoutDumpPack({"gfx942", "gfx950"}, {dropoutDumpPackEntry()}).dump());
    for(const std::string arch : {"gfx942", "gfx950"})
    {
        const auto kernel = dropoutDumpKernel(shard.attention(), arch, "test: ");
        EXPECT_EQ(kernel.name, "rocke_attention_dropout_dump");
        EXPECT_EQ(kernel.source.kind, hipdnn_plugin_sdk::ingestor::KernelSourceKind::KPACK);
        EXPECT_EQ(kernel.source.signature, attention_dropout::dropoutDumpSignature());
        EXPECT_EQ(kernel.getIntMetadata("block_threads"), 256);
        EXPECT_EQ(kernel.originDirectory, dropoutDumpPackPath(shard.attention()).parent_path());
    }
    EXPECT_NE(shard.failure("gfx90a").find("names no kernel for gfx90a"), std::string::npos);
}

/// A kernel's own arch list stands before the pack's.
TEST(TestAttentionDropoutDump, TakesAKernelsOwnArchBeforeThePacks)
{
    const DumpShard shard(dropoutDumpPack({"gfx942", "gfx950"},
                                          {dropoutDumpPackEntry(128, {"gfx942"}),
                                           dropoutDumpPackEntry(512, {"gfx950"})})
                              .dump());
    EXPECT_EQ(
        dropoutDumpKernel(shard.attention(), "gfx942", "test: ").getIntMetadata("block_threads"),
        128);
    EXPECT_EQ(
        dropoutDumpKernel(shard.attention(), "gfx950", "test: ").getIntMetadata("block_threads"),
        512);
}

TEST(TestAttentionDropoutDump, RefusesAPackItCannotRead)
{
    KernelDefinition absent;
    absent.originDirectory = emptyDescriptorTree() / "attention";
    try
    {
        dropoutDumpKernel(absent, "gfx950", "test: ");
        ADD_FAILURE() << "an absent pack was read";
    }
    catch(const hipdnn_plugin_sdk::HipdnnPluginException& error)
    {
        EXPECT_NE(std::string(error.what()).find("cannot be read"), std::string::npos)
            << error.what();
    }

    EXPECT_NE(DumpShard("not json").failure("gfx950").find("is not a kernel descriptor pack"),
              std::string::npos);

    auto noThreads = dropoutDumpPackEntry();
    noThreads.erase("metadata");
    EXPECT_NE(DumpShard(dropoutDumpPack({"gfx950"}, {noThreads}).dump())
                  .failure("gfx950")
                  .find("is malformed"),
              std::string::npos);

    auto archString = dropoutDumpPack({"gfx950"}, {dropoutDumpPackEntry()});
    archString["arch"] = "gfx950";
    EXPECT_NE(DumpShard(archString.dump()).failure("gfx950").find("arch list is malformed"),
              std::string::npos);
}

// ---------------------------------------------------------------------------
// The launch's argument list
// ---------------------------------------------------------------------------

/// launch() passes its eight values in this order, so the list must be rocKE's, and each
/// offset the next naturally aligned one after the previous argument.
TEST(TestAttentionDropoutDump, LaunchesRockesArgumentList)
{
    const auto& cpp = attention_dropout::dropoutDumpSignature();
    const auto python = rockeKernelSignature("common.attention_dropout_dump");
    ASSERT_EQ(cpp.size(), python.size());
    uint32_t end = 0;
    for(std::size_t index = 0; index < cpp.size(); ++index)
    {
        SCOPED_TRACE(cpp.at(index).name);
        EXPECT_EQ(cpp.at(index).kind, python.at(index).kind);
        EXPECT_EQ(cpp.at(index).size, python.at(index).size);
        EXPECT_EQ(cpp.at(index).name, python.at(index).name);
        const uint32_t size = cpp.at(index).size;
        EXPECT_EQ(cpp.at(index).offset, (end + size - 1) / size * size);
        end = cpp.at(index).offset + size;
    }
}

} // namespace
} // namespace hip_kernel_provider::kernel_ingestor_engine::testing

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
