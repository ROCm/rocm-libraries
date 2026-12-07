// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "tests/engines/kernel_ingestor_engine/packs/Gfx950AttentionUnified2DTestGraphs.hpp"
#include "tests/engines/kernel_ingestor_engine/packs/UnifiedAttention2DSignatureCases.hpp"

/**
 * @file TestGfx950AttentionUnified2DSignature.cpp
 * @brief Pins the kernarg ABI hipkernel:Gfx950AttentionUnified2D marshals against the ABI the
 *        rocKE builder declares. The cases are UnifiedAttention2DSignatureCases.hpp's, shared
 *        with the other unified 2D pack and run here against this pack's own prepare().
 */
namespace hip_kernel_provider::kernel_ingestor_engine::testing
{
namespace
{

using hipdnn_plugin_sdk::ingestor::KernelArgument;

struct SignatureArch
{
    static std::vector<KernelArgument> pythonAbi()
    {
        return unified2d::pythonAbi();
    }

    /// Runs the pack's prepare() over the default graph and a descriptor recording
    /// @p recorded, and returns the message of whatever it throws. Empty means it returned a
    /// prepared dispatch, which no case expects.
    static std::string prepareFailureFor(const std::vector<KernelArgument>& recorded)
    {
        using namespace unified2d;
        const Graph graph;
        const auto bound = matchGraph(graph);
        EXPECT_TRUE(bound.has_value()) << "graph_match declined the fixture graph, so prepare() "
                                          "never ran and no case below means anything";
        if(!bound.has_value())
        {
            return {};
        }
        return prepareFailure(graph, *bound, makeKpackKernel(KernelSpec{}, recorded));
    }
};

/// SignatureArch over a graph with an attn_mask and a bias kernel.
struct BiasSignatureArch
{
    static std::vector<KernelArgument> pythonAbi()
    {
        return unified2d::pythonAbi();
    }

    static std::string prepareFailureFor(const std::vector<KernelArgument>& recorded)
    {
        using namespace unified2d;
        const Graph graph(withBias(GraphSpec{}));
        const auto bound = matchGraph(graph);
        EXPECT_TRUE(bound.has_value()) << "graph_match declined the bias fixture graph";
        if(!bound.has_value())
        {
            return {};
        }
        const KernelSpec spec = [] {
            KernelSpec spec;
            spec.useAdditiveBias = 1;
            return spec;
        }();
        return prepareFailure(graph, *bound, makeKpackKernel(spec, recorded));
    }
};

/// SignatureArch over a graph with an attn_mask and the stats output, and the bias kernel
/// that also writes the LSE.
struct BiasLseSignatureArch
{
    static std::vector<KernelArgument> pythonAbi()
    {
        return unified2d::pythonAbi();
    }

    static std::string prepareFailureFor(const std::vector<KernelArgument>& recorded)
    {
        using namespace unified2d;
        GraphSpec graphSpec = withBias(GraphSpec{});
        graphSpec.stats = true;
        const Graph graph(graphSpec);
        const auto bound = matchGraph(graph);
        EXPECT_TRUE(bound.has_value()) << "graph_match declined the bias+stats fixture graph";
        if(!bound.has_value())
        {
            return {};
        }
        KernelSpec spec;
        spec.useAdditiveBias = 1;
        spec.emitLse = 1;
        return prepareFailure(graph, *bound, makeKpackKernel(spec, recorded));
    }
};

} // namespace

namespace signature = unified2d_signature;

TEST(TestGfx950AttentionUnified2DSignature, AcceptsTheAbiThePythonDeclares)
{
    signature::acceptsTheAbiThePythonDeclares<SignatureArch>();
}

TEST(TestGfx950AttentionUnified2DSignature, RefusesADroppedTrailingArgument)
{
    signature::refusesADroppedTrailingArgument<SignatureArch>();
}

TEST(TestGfx950AttentionUnified2DSignature, RefusesAnExtraTrailingArgument)
{
    signature::refusesAnExtraTrailingArgument<SignatureArch>();
}

TEST(TestGfx950AttentionUnified2DSignature, RefusesTheFormWithoutTheTrailingStrides)
{
    signature::refusesTheFormWithoutTheTrailingStrides<SignatureArch>();
}

TEST(TestGfx950AttentionUnified2DSignature, RefusesAScalarInAPointerSlot)
{
    signature::refusesAScalarInAPointerSlot<SignatureArch>();
}

TEST(TestGfx950AttentionUnified2DSignature, RefusesAPointerInAScalarSlot)
{
    signature::refusesAPointerInAScalarSlot<SignatureArch>();
}

TEST(TestGfx950AttentionUnified2DSignature, RefusesBuffersAndScalarsTransposed)
{
    signature::refusesBuffersAndScalarsTransposed<SignatureArch>();
}

TEST(TestGfx950AttentionUnified2DSignature, RefusesANarrowedPointerSlot)
{
    signature::refusesANarrowedPointerSlot<SignatureArch>();
}

TEST(TestGfx950AttentionUnified2DSignature, RefusesAWidenedScalarSlot)
{
    signature::refusesAWidenedScalarSlot<SignatureArch>();
}

TEST(TestGfx950AttentionUnified2DSignature, RefusesEachSlotUnderAnotherName)
{
    signature::refusesEachSlotUnderAnotherName<SignatureArch>();
}

TEST(TestGfx950AttentionUnified2DSignature, RefusesEachExchangeOfTwoLikeSlots)
{
    signature::refusesEachExchangeOfTwoLikeSlots<SignatureArch>();
}

TEST(TestGfx950AttentionUnified2DSignature, AcceptsTheBiasAbiThePythonDeclares)
{
    signature::acceptsTheBiasAbiThePythonDeclares<BiasSignatureArch>();
}

TEST(TestGfx950AttentionUnified2DSignature, RefusesTheBiasArgumentsOnTheWrongKernel)
{
    signature::refusesTheBiasArgumentsOnTheWrongKernel<SignatureArch, BiasSignatureArch>();
}

TEST(TestGfx950AttentionUnified2DSignature, RefusesEachBiasSlotRenamedOrItsStridesExchanged)
{
    signature::refusesEachBiasSlotRenamedOrItsStridesExchanged<BiasSignatureArch>();
}

TEST(TestGfx950AttentionUnified2DSignature, AcceptsTheBiasLseAbiThePythonDeclares)
{
    signature::acceptsTheBiasLseAbiThePythonDeclares<BiasLseSignatureArch>();
}

TEST(TestGfx950AttentionUnified2DSignature, RefusesTheBiasLseTailOutOfOrderOrIncomplete)
{
    signature::refusesTheBiasLseTailOutOfOrderOrIncomplete<BiasLseSignatureArch>();
}

} // namespace hip_kernel_provider::kernel_ingestor_engine::testing

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
