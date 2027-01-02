// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <array>
#include <cstdint>
#include <cstring>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include <hipdnn_plugin_sdk/ingestor/MatchContext.hpp>

#include "engines/kernel_ingestor_engine/packs/AttentionDropout.hpp"
#include "tests/engines/kernel_ingestor_engine/packs/AttentionDropoutDumpTestSupport.hpp"
#include "tests/engines/kernel_ingestor_engine/packs/Gfx942AttentionUnified2DTestGraphs.hpp"
#include "tests/engines/kernel_ingestor_engine/packs/Gfx942AttentionUnified3dTestGraphs.hpp"
#include "tests/engines/kernel_ingestor_engine/packs/Gfx950AttentionUnified2DTestGraphs.hpp"
#include "tests/engines/kernel_ingestor_engine/packs/Gfx950AttentionUnified3DTestGraphs.hpp"

/**
 * @file TestUnifiedAttention2DDropout.cpp
 * @brief Dropout in the unified-attention 2D packs (hipkernel:Gfx950AttentionUnified2D and
 *        hipkernel:Gfx942AttentionUnified2D): admission, the bound tokens, the pairing with a
 *        candidate of the graph's form, the rng_dump the dump op writes, and the argument
 *        list each form launches; and that the unified 3D packs, which have no dropout
 *        kernels, still decline it.
 */
namespace hip_kernel_provider::kernel_ingestor_engine::testing
{
namespace
{

using attention_dropout::DropoutForm;
using hipdnn_plugin_sdk::ingestor::BoundTokens;
using hipdnn_plugin_sdk::ingestor::KernelArgument;
using hipdnn_plugin_sdk::ingestor::KernelDefinition;
using hipdnn_plugin_sdk::ingestor::tryGetBoundInt;

/// The fragment only the signature refusal carries (UnifiedAttention2DSignatureCases.hpp).
constexpr const char* MISMATCH_MARKER = "is packaged with arguments";
/// The absent archive's refusal, which only a prepare() past every check reaches.
constexpr const char* LOADER_MARKER = "does not exist";
constexpr const char* DISAGREE_MARKER = "disagree on dropout";

struct Gfx950
{
    using GraphSpec = unified2d::GraphSpec;
    using Graph = unified2d::Graph;
    using KernelSpec = unified2d::KernelSpec;
    static constexpr const char* NAME = "gfx950";
    static constexpr const char* SUITE_NAME = "TestUnifiedAttention2DDropoutGfx950";
    static constexpr std::string_view DISPATCH_SYMBOL = unified2d::DISPATCH_SYMBOL;
    static constexpr bool SERVES_STATS = true;
    static constexpr std::string_view FORM_TOKEN = unified2d::DROPOUT_FORM_TOKEN;
    static constexpr std::string_view PROBABILITY_BITS_TOKEN
        = unified2d::DROPOUT_PROBABILITY_BITS_TOKEN;
    static constexpr std::string_view SEED_TOKEN = unified2d::DROPOUT_SEED_TOKEN;
    static constexpr std::string_view OFFSET_TOKEN = unified2d::DROPOUT_OFFSET_TOKEN;
    static constexpr std::string_view MASK_TOKEN = unified2d::DROPOUT_MASK_TOKEN;
    static constexpr std::string_view SCALE_TOKEN = unified2d::DROPOUT_SCALE_TOKEN;
    static constexpr std::string_view DUMP_TOKEN = unified2d::DROPOUT_DUMP_TOKEN;

    static std::optional<BoundTokens> match(const Graph& graph)
    {
        return unified2d::matchGraph(graph);
    }
    static KernelSpec kernelSpec(bool emitLse)
    {
        KernelSpec spec;
        spec.emitLse = emitLse ? 1 : 0;
        return spec;
    }
    static KernelDefinition kernel(bool emitLse = false)
    {
        return unified2d::makeKernel(kernelSpec(emitLse));
    }
    static KernelDefinition kpackKernel(const std::vector<KernelArgument>& recorded,
                                        bool emitLse = false)
    {
        return unified2d::makeKpackKernel(kernelSpec(emitLse), recorded);
    }
    /// The non-transposed 32x32 body, on which the builder refuses dropout.
    static KernelDefinition nonTransposedWideKernel()
    {
        KernelSpec spec;
        spec.useMfma32x32 = 1;
        spec.useTransposedQk32x32 = 0;
        spec.blockMPerWarp = 32;
        return unified2d::makeKernel(spec);
    }
    static bool kernelMatches(const Graph& graph, const KernelDefinition& candidate)
    {
        return unified2d::matchesKernel(graph, candidate);
    }
    static std::string
        prepareFailure(const Graph& graph, const BoundTokens& bound, const KernelDefinition& k)
    {
        return unified2d::prepareFailure(graph, bound, k);
    }
};

struct Gfx942
{
    using GraphSpec = gfx942_unified2d::GraphSpec;
    using Graph = gfx942_unified2d::Graph;
    using KernelSpec = gfx942_unified2d::KernelSpec;
    static constexpr const char* NAME = "gfx942";
    static constexpr const char* SUITE_NAME = "TestUnifiedAttention2DDropoutGfx942";
    static constexpr std::string_view DISPATCH_SYMBOL = gfx942_unified2d::DISPATCH_SYMBOL;
    static constexpr bool SERVES_STATS = false;
    static constexpr std::string_view FORM_TOKEN = gfx942_unified2d::DROPOUT_FORM_TOKEN;
    static constexpr std::string_view PROBABILITY_BITS_TOKEN
        = gfx942_unified2d::DROPOUT_PROBABILITY_BITS_TOKEN;
    static constexpr std::string_view SEED_TOKEN = gfx942_unified2d::DROPOUT_SEED_TOKEN;
    static constexpr std::string_view OFFSET_TOKEN = gfx942_unified2d::DROPOUT_OFFSET_TOKEN;
    static constexpr std::string_view MASK_TOKEN = gfx942_unified2d::DROPOUT_MASK_TOKEN;
    static constexpr std::string_view SCALE_TOKEN = gfx942_unified2d::DROPOUT_SCALE_TOKEN;
    static constexpr std::string_view DUMP_TOKEN = gfx942_unified2d::DROPOUT_DUMP_TOKEN;

    static std::optional<BoundTokens> match(const Graph& graph)
    {
        return gfx942_unified2d::matchGraph(graph);
    }
    static KernelDefinition kernel(bool /*emitLse*/ = false)
    {
        return gfx942_unified2d::makeKernel(KernelSpec{});
    }
    static KernelDefinition kpackKernel(const std::vector<KernelArgument>& recorded,
                                        bool /*emitLse*/ = false)
    {
        return gfx942_unified2d::makeKpackKernel(KernelSpec{}, recorded);
    }
    /// The non-transposed 32x32x8 body, on which the builder refuses dropout.
    static KernelDefinition nonTransposedWideKernel()
    {
        KernelSpec spec;
        spec.useTransposedQk32x32 = 0;
        return gfx942_unified2d::makeKernel(spec);
    }
    static bool kernelMatches(const Graph& graph, const KernelDefinition& candidate)
    {
        return gfx942_unified2d::matchesKernel(graph, candidate);
    }
    static std::string
        prepareFailure(const Graph& graph, const BoundTokens& bound, const KernelDefinition& k)
    {
        return gfx942_unified2d::prepareFailure(graph, bound, k);
    }
};

/// The argument list rocKE declares for @p Arch's tiled 2D kernel of @p form.
template <typename Arch>
std::vector<KernelArgument> pythonAbi(DropoutForm form, bool lse = false)
{
    std::string key = std::string(Arch::NAME) + ".unified_2d";
    if(form == DropoutForm::PHILOX)
    {
        key += ".dropout";
    }
    else if(form == DropoutForm::MASK)
    {
        key += ".dropout_mask";
    }
    return rockeKernelSignature(key + (lse ? ".lse" : ""));
}

template <typename Arch>
typename Arch::GraphSpec dropoutSpec(DropoutForm form, bool byValue = false)
{
    typename Arch::GraphSpec spec;
    spec.dropout = form;
    spec.dropoutByValue = byValue;
    return spec;
}

int64_t tokenValue(const BoundTokens& bound, std::string_view token)
{
    return tryGetBoundInt(bound, token).value_or(-12345);
}

int64_t floatBits(float value)
{
    int32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(value));
    return bits;
}

constexpr std::array<DropoutForm, 3> ALL_FORMS{
    DropoutForm::NONE, DropoutForm::PHILOX, DropoutForm::MASK};

template <typename Arch>
class UnifiedAttention2DDropoutByArch : public ::testing::Test
{
};

/// Names each typed case by its arch. gtest lists a typed case as "Fixture/TypeName.Case", and
/// the hipDNN test name validation reads the type name as the suite, so it carries the Test
/// prefix and PascalCase.
struct ArchName
{
    template <typename Arch>
    // gtest calls the name generator by this name.
    static std::string GetName(int /*index*/) // NOLINT(readability-identifier-naming)
    {
        return Arch::SUITE_NAME;
    }
};

using Arches = ::testing::Types<Gfx950, Gfx942>;
TYPED_TEST_SUITE(UnifiedAttention2DDropoutByArch, Arches, ArchName);

TYPED_TEST(UnifiedAttention2DDropoutByArch, ServesPhiloxWithADeviceSeedAndOffset)
{
    const typename TypeParam::Graph graph(dropoutSpec<TypeParam>(DropoutForm::PHILOX));
    const auto bound = TypeParam::match(graph);
    ASSERT_TRUE(bound.has_value());
    EXPECT_EQ(tokenValue(*bound, TypeParam::FORM_TOKEN), 1);
    EXPECT_EQ(tokenValue(*bound, TypeParam::PROBABILITY_BITS_TOKEN), floatBits(0.2F));
    EXPECT_EQ(tokenValue(*bound, TypeParam::SEED_TOKEN), unified_attention::DROPOUT_SEED_UID);
    EXPECT_EQ(tokenValue(*bound, TypeParam::OFFSET_TOKEN), unified_attention::DROPOUT_OFFSET_UID);
    EXPECT_TRUE(TypeParam::kernelMatches(
        graph, unified_attention::withDropoutForm(TypeParam::kernel(), DropoutForm::PHILOX)));
}

TYPED_TEST(UnifiedAttention2DDropoutByArch, ServesPhiloxGivenByValue)
{
    const typename TypeParam::Graph graph(dropoutSpec<TypeParam>(DropoutForm::PHILOX, true));
    const auto bound = TypeParam::match(graph);
    ASSERT_TRUE(bound.has_value());
    EXPECT_EQ(tokenValue(*bound, TypeParam::FORM_TOKEN), 1);
}

TYPED_TEST(UnifiedAttention2DDropoutByArch, DeclinesAnOverrideShapeGraph)
{
    auto spec = dropoutSpec<TypeParam>(DropoutForm::PHILOX, true);
    ASSERT_TRUE(TypeParam::match(typename TypeParam::Graph(spec)).has_value());
    spec.overrideShape = true;
    EXPECT_FALSE(TypeParam::match(typename TypeParam::Graph(spec)).has_value());
}

TYPED_TEST(UnifiedAttention2DDropoutByArch, ServesAnExplicitMask)
{
    const typename TypeParam::Graph graph(dropoutSpec<TypeParam>(DropoutForm::MASK));
    const auto bound = TypeParam::match(graph);
    ASSERT_TRUE(bound.has_value());
    EXPECT_EQ(tokenValue(*bound, TypeParam::FORM_TOKEN), 2);
    EXPECT_EQ(tokenValue(*bound, TypeParam::MASK_TOKEN), unified_attention::DROPOUT_MASK_UID);
    EXPECT_EQ(tokenValue(*bound, TypeParam::SCALE_TOKEN), unified_attention::DROPOUT_SCALE_UID);
    EXPECT_TRUE(TypeParam::kernelMatches(
        graph, unified_attention::withDropoutForm(TypeParam::kernel(), DropoutForm::MASK)));
}

/// hipDNN leaves the seed and offset unread at probability 0, so the plain kernels serve it.
TYPED_TEST(UnifiedAttention2DDropoutByArch, AZeroProbabilityIsServedWithoutDropout)
{
    auto spec = dropoutSpec<TypeParam>(DropoutForm::PHILOX);
    spec.dropoutProbability = 0.0F;
    const typename TypeParam::Graph graph(spec);
    const auto bound = TypeParam::match(graph);
    ASSERT_TRUE(bound.has_value());
    EXPECT_EQ(tokenValue(*bound, TypeParam::FORM_TOKEN), 0);
    EXPECT_TRUE(TypeParam::kernelMatches(graph, TypeParam::kernel()));
}

TYPED_TEST(UnifiedAttention2DDropoutByArch, DeclinesADropoutTheKernelsCannotTake)
{
    auto withoutSeed = typename TypeParam::GraphSpec{};
    withoutSeed.extra = [](auto& b) { b.add_dropout_probability(0.1F); };
    EXPECT_FALSE(TypeParam::match(typename TypeParam::Graph(withoutSeed)).has_value());

    auto maskNamesNoTensor = typename TypeParam::GraphSpec{};
    maskNamesNoTensor.extra = [](auto& b) {
        b.add_dropout_mask_tensor_uid(unified_attention::EXTRA_UID);
        b.add_dropout_scale_tensor_uid(unified_attention::EXTRA_UID);
    };
    EXPECT_FALSE(TypeParam::match(typename TypeParam::Graph(maskNamesNoTensor)).has_value());
}

/// The split-KV engine, which takes decode without dropout, has no dropout kernels, so a
/// dropout decode stays here at every group the handoff depends on. The dropout-off decline
/// shows the handoff applies to that group.
TYPED_TEST(UnifiedAttention2DDropoutByArch, KeepsADropoutDecode)
{
    for(const auto& [hq, hkv] : std::vector<std::pair<int64_t, int64_t>>{{8, 8}, {8, 2}, {16, 1}})
    {
        for(const auto form : {DropoutForm::PHILOX, DropoutForm::MASK})
        {
            auto spec = dropoutSpec<TypeParam>(form);
            spec.seqLenQ = 1;
            spec.seqLenKv = 4096;
            spec.numQueryHeads = hq;
            spec.numKvHeads = hkv;
            const auto bound = TypeParam::match(typename TypeParam::Graph(spec));
            ASSERT_TRUE(bound.has_value())
                << "form " << static_cast<int>(form) << ", Hq " << hq << " Hkv " << hkv;
            EXPECT_EQ(tokenValue(*bound, TypeParam::FORM_TOKEN), static_cast<int64_t>(form));

            spec.dropout = DropoutForm::NONE;
            EXPECT_FALSE(TypeParam::match(typename TypeParam::Graph(spec)).has_value())
                << "Hq " << hq << " Hkv " << hkv;
        }
    }
}

/// The pairing rules are TestAttentionDropout.cpp's; this checks the matcher applies them.
TYPED_TEST(UnifiedAttention2DDropoutByArch, KernelMatchPairsTheDropoutForm)
{
    const typename TypeParam::Graph graph(dropoutSpec<TypeParam>(DropoutForm::PHILOX));
    EXPECT_FALSE(TypeParam::kernelMatches(
        graph, unified_attention::withDropoutForm(TypeParam::kernel(), DropoutForm::MASK)));
}

/// The builder refuses dropout on the non-transposed 32x32 body, so its record is declined
/// with dropout and matched without.
TYPED_TEST(UnifiedAttention2DDropoutByArch, DeclinesADropoutCandidateOnTheNonTransposedWideBody)
{
    const typename TypeParam::Graph plain;
    EXPECT_TRUE(TypeParam::kernelMatches(plain, TypeParam::nonTransposedWideKernel()));
    const typename TypeParam::Graph philox(dropoutSpec<TypeParam>(DropoutForm::PHILOX));
    EXPECT_FALSE(
        TypeParam::kernelMatches(philox,
                                 unified_attention::withDropoutForm(
                                     TypeParam::nonTransposedWideKernel(), DropoutForm::PHILOX)));
}

/// gfx950 serves the stats output with dropout (LSE before dropout); gfx942 ships no LSE-on
/// kernel and declines stats with or without it.
TYPED_TEST(UnifiedAttention2DDropoutByArch, StatsWithDropoutWhereTheArchServesStats)
{
    auto spec = dropoutSpec<TypeParam>(DropoutForm::PHILOX);
    spec.stats = true;
    const typename TypeParam::Graph graph(spec);
    const auto bound = TypeParam::match(graph);
    ASSERT_EQ(bound.has_value(), TypeParam::SERVES_STATS);
    if(TypeParam::SERVES_STATS)
    {
        EXPECT_TRUE(TypeParam::kernelMatches(
            graph,
            unified_attention::withDropoutForm(TypeParam::kernel(/*emitLse=*/true),
                                               DropoutForm::PHILOX)));
    }
}

/// The dump op writes the rng_dump after the attention launch (its rules are
/// TestAttentionDropoutDump.cpp's): the match binds it, and a candidate serves it only from a
/// shard that ships the dump op.
TYPED_TEST(UnifiedAttention2DDropoutByArch, BindsTheDropoutDumpAndNeedsTheDumpOpInTheShard)
{
    auto spec = dropoutSpec<TypeParam>(DropoutForm::PHILOX);
    const typename TypeParam::Graph philox(spec);
    spec.dropoutDump = true;
    const typename TypeParam::Graph dumping(spec);
    const auto bound = TypeParam::match(dumping);
    ASSERT_TRUE(bound.has_value());
    EXPECT_EQ(tokenValue(*bound, TypeParam::DUMP_TOKEN), unified_attention::DROPOUT_DUMP_UID);
    const auto plainBound = TypeParam::match(philox);
    ASSERT_TRUE(plainBound.has_value());
    EXPECT_EQ(tokenValue(*plainBound, TypeParam::DUMP_TOKEN), attention_dropout::NO_DROPOUT_DUMP);

    const auto kernel
        = unified_attention::withDropoutForm(TypeParam::kernel(), DropoutForm::PHILOX);
    EXPECT_FALSE(TypeParam::kernelMatches(dumping, kernel));
    EXPECT_TRUE(TypeParam::kernelMatches(dumping, withDropoutDumpPack(kernel)));
}

/// A dump needs a mask drawn from Philox: no dropout and an explicit mask draw none.
TYPED_TEST(UnifiedAttention2DDropoutByArch, DeclinesADropoutDumpWithoutPhilox)
{
    for(const auto form : {DropoutForm::NONE, DropoutForm::MASK})
    {
        auto spec = dropoutSpec<TypeParam>(form);
        spec.dropoutDump = true;
        EXPECT_FALSE(TypeParam::match(typename TypeParam::Graph(spec)).has_value())
            << static_cast<int>(form);
    }
}

/// Each dropout request the kernels cannot serve, beside its control: the same request
/// without the defect, which must be served, so a case cannot pass on an unrelated decline.
TYPED_TEST(UnifiedAttention2DDropoutByArch, DeclinesEachDropoutTheKernelsCannotServe)
{
    using Spec = typename TypeParam::GraphSpec;
    struct Case
    {
        const char* name;
        std::function<void(Spec&)> apply;
        std::function<void(Spec&)> control;
    };
    const std::vector<Case> cases{
        {"DumpAtProbabilityZero",
         [](Spec& s) {
             s.dropout = DropoutForm::PHILOX;
             s.dropoutProbability = 0.0F;
             s.dropoutDump = true;
         },
         [](Spec& s) {
             s.dropout = DropoutForm::PHILOX;
             s.dropoutDump = true;
         }},
        {"MaskWithAProbability",
         [](Spec& s) {
             s.dropout = DropoutForm::MASK;
             s.extra = [](auto& b) { b.add_dropout_probability(0.2F); };
         },
         [](Spec& s) { s.dropout = DropoutForm::MASK; }},
        {"ProbabilityOne",
         [](Spec& s) {
             s.dropout = DropoutForm::PHILOX;
             s.dropoutProbability = 1.0F;
         },
         [](Spec& s) { s.dropout = DropoutForm::PHILOX; }},
    };
    for(const auto& c : cases)
    {
        SCOPED_TRACE(c.name);
        Spec control;
        c.control(control);
        ASSERT_TRUE(TypeParam::match(typename TypeParam::Graph(control)).has_value());
        Spec spec;
        c.apply(spec);
        EXPECT_FALSE(TypeParam::match(typename TypeParam::Graph(spec)).has_value());
    }
}

/// prepare() over a graph of each form and a candidate of the same form accepts exactly the
/// argument list rocKE declares for that form (and reaches the absent archive), and refuses
/// the other forms' lists by signature.
TYPED_TEST(UnifiedAttention2DDropoutByArch, PrepareAcceptsOnlyTheFormsArgumentList)
{
    for(const bool lse : {false, true})
    {
        if(lse && !TypeParam::SERVES_STATS)
        {
            continue;
        }
        for(const auto form : ALL_FORMS)
        {
            auto spec = dropoutSpec<TypeParam>(form);
            spec.stats = lse;
            const typename TypeParam::Graph graph(spec);
            const auto bound = TypeParam::match(graph);
            ASSERT_TRUE(bound.has_value());
            for(const auto recordedForm : ALL_FORMS)
            {
                SCOPED_TRACE("form " + std::to_string(static_cast<int>(form)) + ", recorded "
                             + std::to_string(static_cast<int>(recordedForm)) + ", lse "
                             + std::to_string(lse));
                const auto candidate = unified_attention::withDropoutForm(
                    TypeParam::kpackKernel(pythonAbi<TypeParam>(recordedForm, lse), lse), form);
                const auto failure = TypeParam::prepareFailure(graph, *bound, candidate);
                if(recordedForm == form)
                {
                    EXPECT_NE(failure.find(LOADER_MARKER), std::string::npos) << failure;
                }
                else
                {
                    EXPECT_NE(failure.find(MISMATCH_MARKER), std::string::npos) << failure;
                }
            }
        }
    }
}

/// A candidate of another form than the graph's is refused before its arguments are read.
TYPED_TEST(UnifiedAttention2DDropoutByArch, PrepareRefusesACandidateOfAnotherForm)
{
    const typename TypeParam::Graph plain;
    const auto plainBound = TypeParam::match(plain);
    ASSERT_TRUE(plainBound.has_value());
    const auto philoxCandidate = unified_attention::withDropoutForm(
        TypeParam::kpackKernel(pythonAbi<TypeParam>(DropoutForm::PHILOX)), DropoutForm::PHILOX);
    EXPECT_NE(TypeParam::prepareFailure(plain, *plainBound, philoxCandidate).find(DISAGREE_MARKER),
              std::string::npos);

    const typename TypeParam::Graph philox(dropoutSpec<TypeParam>(DropoutForm::PHILOX));
    const auto philoxBound = TypeParam::match(philox);
    ASSERT_TRUE(philoxBound.has_value());
    const auto plainCandidate = TypeParam::kpackKernel(pythonAbi<TypeParam>(DropoutForm::NONE));
    EXPECT_NE(TypeParam::prepareFailure(philox, *philoxBound, plainCandidate).find(DISAGREE_MARKER),
              std::string::npos);
}

/// A dropout plan launches another argument list under the same dispatch symbol, which is
/// sound only while these handlers save no plans: one that starts saving must give dropout
/// plans contracts of their own (as the dense packs do).
TYPED_TEST(UnifiedAttention2DDropoutByArch, HandlersSaveNoPlans)
{
    registerNativeIngestorSymbols();
    const auto* handler = hipdnn_plugin_sdk::ingestor::DispatchRegistry<Handle>::resolve(
        std::string(TypeParam::DISPATCH_SYMBOL));
    ASSERT_NE(handler, nullptr);
    EXPECT_FALSE(handler->supportsSaving());
}

/// The unified 3D packs have no dropout kernels: any dropout declines, a probability of 0
/// alone is no dropout.
TEST(TestUnifiedAttention3DDropout, Gfx950DeclinesDropoutAndServesAZeroProbability)
{
    unified3d::GraphSpec philox;
    philox.dropout = DropoutForm::PHILOX;
    EXPECT_FALSE(unified3d::matchGraph(philox).has_value());

    unified3d::GraphSpec mask;
    mask.dropout = DropoutForm::MASK;
    EXPECT_FALSE(unified3d::matchGraph(mask).has_value());

    unified3d::GraphSpec zero = philox;
    zero.dropoutProbability = 0.0F;
    EXPECT_TRUE(unified3d::matchGraph(zero).has_value());
}

TEST(TestUnifiedAttention3DDropout, Gfx942DeclinesDropoutAndServesAZeroProbability)
{
    // With a seed and offset the Philox admission passes, so only the pack's own refusal of a
    // served dropout form declines it.
    gfx942_unified_3d::GraphSpec philox;
    philox.philoxTensors = true;
    philox.extra = [](auto& b) { b.add_dropout_probability(0.1F); };
    EXPECT_FALSE(gfx942_unified_3d::graphMatches(philox));

    gfx942_unified_3d::GraphSpec zero;
    zero.extra = [](auto& b) { b.add_dropout_probability(0.0F); };
    EXPECT_TRUE(gfx942_unified_3d::graphMatches(zero));
}

} // namespace
} // namespace hip_kernel_provider::kernel_ingestor_engine::testing

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
