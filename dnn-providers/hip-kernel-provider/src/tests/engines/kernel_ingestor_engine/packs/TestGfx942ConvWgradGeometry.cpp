// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <algorithm>
#include <array>
#include <cstdint>
#include <functional>
#include <limits>
#include <map>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <tuple>
#include <variant>
#include <vector>

#include <gtest/gtest.h>

#include "engines/kernel_ingestor_engine/packs/Gfx942ConvWgradGeometry.hpp"
#include "tests/engines/kernel_ingestor_engine/packs/Gfx942ConvWgradTestCatalog.hpp"

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR
#include <exception>
#include <utility>

#include <hipdnn_flatbuffers_sdk/data_objects/convolution_wrw_attributes_generated.h>
#include <hipdnn_flatbuffers_sdk/utilities/Uuid.hpp>
#include <hipdnn_plugin_sdk/PluginException.hpp>
#include <hipdnn_plugin_sdk/ingestor/NativeHooks.hpp>

#include "engines/kernel_ingestor_engine/IngestorPacks.hpp"
#include "engines/kernel_ingestor_engine/KernelIngestorEngine.hpp"
#include "engines/kernel_ingestor_engine/packs/ConvNchwTranspose.hpp"
#include "engines/kernel_ingestor_engine/packs/Gfx942ConvWgradNumericsRefusal.hpp"
#include "engines/kernel_ingestor_engine/packs/IngestorPackTestSupport.hpp"
#endif

/**
 * @file TestGfx942ConvWgradGeometry.cpp
 * @brief The hipkernel:Gfx942ConvWgradAot launch plan against the rocKE adapter's own
 *        (rocke/library/builders/common/convolution_backward_filter_gfx942.py): the serialized
 *        plans below and Gfx942ConvWgradTestVectors.hpp (generated from the shipped gfx942
 *        catalog by make_gfx942_conv_wgrad_aot_test_vectors.py, whose staleness test regenerates
 *        it) were produced by that adapter (gfx942_conv_wgrad_aot_plan,
 *        Plan.serialize/digest); nothing runs Python at test time. Then the rules the plan
 *        encodes one at a time, the metadata decoding, the execute-time buffer checks, and
 *        the native symbols' match / workspace / prepare lockstep. Host-only: no kernel is
 *        loaded or launched.
 */
namespace
{

namespace wgrad = hip_kernel_provider::kernel_ingestor_engine::gfx942_conv_wgrad;
namespace vectors = hip_kernel_provider::kernel_ingestor_engine::wgrad_test_vectors;
namespace catalog = hip_kernel_provider::kernel_ingestor_engine::gfx942_wgrad_test_catalog;
using wgrad::AotInstance;
using wgrad::DirectCapabilities;
using wgrad::DirectKnobs;
using wgrad::DirectVariant;
using wgrad::ElementType;
using wgrad::Epilogue;
using wgrad::ImplicitInstance;
using wgrad::Problem;

constexpr auto FP16 = ElementType::FP16;
constexpr auto BF16 = ElementType::BF16;

AotInstance implicitInstance(const ImplicitInstance& instance)
{
    return AotInstance{wgrad::KernelFamily::IMPLICIT_GEMM, FP16, instance, std::nullopt};
}

AotInstance directInstance(DirectVariant variant,
                           const DirectCapabilities& compiled,
                           const DirectKnobs& knobs)
{
    return AotInstance{wgrad::KernelFamily::DIRECT,
                       FP16,
                       std::nullopt,
                       wgrad::DirectInstance{variant, compiled, knobs}};
}

std::string describe(const Problem& p)
{
    return "{N" + std::to_string(p.n) + " C" + std::to_string(p.c) + " K" + std::to_string(p.k)
           + " " + std::to_string(p.hi) + "x" + std::to_string(p.wi) + " f" + std::to_string(p.y)
           + "x" + std::to_string(p.x) + " s" + std::to_string(p.strideH) + " p"
           + std::to_string(p.padH) + " d" + std::to_string(p.dilationH) + " g"
           + std::to_string(p.groups) + (p.dtype == BF16 ? " bf16}" : " fp16}");
}

/// One family's full plan on one problem, Plan.serialize() verbatim.
struct SerializedCase
{
    const char* family;
    Problem problem;
    AotInstance instance;
    std::vector<int64_t> serialized;
    uint64_t digest;
};

std::vector<SerializedCase> serializedCases()
{
    const Problem dense3x3{2, 64, 64, 28, 28, 3, 3, 1, 1, 1, 1, 1, 1, 1, FP16};
    const Problem groupedCpg4{2, 512, 512, 28, 28, 3, 3, 1, 1, 1, 1, 1, 1, 128, FP16};
    const Problem depthwise3x3{4, 64, 64, 56, 56, 3, 3, 1, 1, 1, 1, 1, 1, 64, FP16};
    const Problem stemC3{4, 3, 3, 64, 64, 11, 11, 1, 1, 5, 5, 1, 1, 3, FP16};
    const Problem gatherC24{4, 24, 128, 56, 56, 3, 3, 1, 1, 1, 1, 1, 1, 1, FP16};
    const DirectCapabilities f3{3, 3, 1, 1, 1, 1, 1, 1, 0, 0};
    const DirectCapabilities f3c1{3, 3, 1, 1, 1, 1, 1, 1, 1, 1};
    DirectKnobs wgradKnobs{};
    wgradKnobs.hoPerBlock = 30;
    wgradKnobs.mfmaK = 32;
    wgradKnobs.wavesC = wgradKnobs.wavesK = wgradKnobs.wavesQ = 1;
    DirectKnobs tiledKnobs{};
    tiledKnobs.wavesC = tiledKnobs.wavesK = 2;
    tiledKnobs.prefetch = 2;
    tiledKnobs.rowsPerSeg = 15;
    tiledKnobs.targetBlocks = 256;
    tiledKnobs.unfoldN = 1;
    tiledKnobs.waveC16 = 1;
    tiledKnobs.waveK16 = 2;
    DirectKnobs groupedKnobs{};
    groupedKnobs.wavesQ = 4;
    groupedKnobs.prefetch = 2;
    groupedKnobs.targetBlocks = 1024;
    groupedKnobs.rowsPerChunk = 28;
    groupedKnobs.waveQ4 = 2;
    DirectKnobs dwKnobs{};
    dwKnobs.lanesC = dwKnobs.lanesW = 8;
    dwKnobs.prefetch = 2;
    dwKnobs.rowsPerSeg = 32;
    dwKnobs.targetBlocks = 2048;
    DirectKnobs dwMfmaKnobs{};
    dwMfmaKnobs.prefetch = 2;
    dwMfmaKnobs.targetBlocks = 1024;
    dwMfmaKnobs.qTiles = 4;
    dwMfmaKnobs.rowsPerChunk = 14;
    dwMfmaKnobs.unfoldN = 1;
    DirectKnobs colsKnobs{};
    colsKnobs.targetBlocks = 4096;
    colsKnobs.channels = 3;
    colsKnobs.strip = 8;
    colsKnobs.threads = 256;
    DirectKnobs gatherKnobs{};
    gatherKnobs.wavesK = 1;
    gatherKnobs.prefetch = 2;
    gatherKnobs.rowsPerSeg = 16;
    gatherKnobs.targetBlocks = 1024;
    gatherKnobs.waveK16 = 2;
    // clang-format off
    std::vector<SerializedCase> cases{
        {"direct_wgrad", dense3x3, directInstance(DirectVariant::WGRAD, f3, wgradKnobs),
         {1, 0, 1, 0, 0, 1, 0, 1, 16, 1, 2, 64, 0, 1, 2, 14, 2, 28, 28, 28, 28, 1, 64, 64, 50176, 1792, 64, 50176, 1792, 64},
         0x3694f6228f5b3538ULL},
        {"direct_wgrad_tiled", dense3x3, directInstance(DirectVariant::TILED, f3, tiledKnobs),
         {1, 0, 1, 0, 0, 1, 0, 1, 8, 1, 1, 256, 0, 1, 2, 14, 2, 28, 28, 28, 28, 1, 64, 64, 50176, 1792, 64, 50176, 1792, 64},
         0x1259e70a434173dcULL},
        {"implicit_gemm", dense3x3,
         implicitInstance({128, 128, 32, 2, 2, 8, 8, 8, Epilogue::CSHUFFLE, 1, 1, false, true, false}),
         {1, 0, 4, 0, 0, 1, 0, 0, 5, 1, 4, 256, 0, 1, 2, 42, 2, 28, 28, 64, 64, 3, 3, 1, 1, 1, 1, 1, 1, 1, 28, 28, 64, 64, 64,
          576, 1568, 50176, 1792, 64, 50176, 1792, 64, 576, 192, 64, 613566757, 5, 613566757, 5, 1431655766, 2, 1, 6, 1, 5, 416, 4},
         0x04e78421cf5e4433ULL},
        {"direct_wgrad_grouped_mfma", groupedCpg4,
         directInstance(DirectVariant::GROUPED_MFMA, {3, 3, 1, 1, 1, 1, 1, 1, 4, 4}, groupedKnobs),
         {0, 0, 1, 147456, 1, 3, 0, 147456, 2, 0, 1, 8, 1, 2, 256, 0, 1, 3, 14, 2, 28, 28, 28, 28, 128, 512, 512, 401408, 14336,
          512, 401408, 14336, 512, 1, 2, 288, 1, 1, 1024, 3, -1, 2, 2, 2, 512},
         0xad4b687810b9f3c4ULL},
        {"direct_wgrad_dw", depthwise3x3, directInstance(DirectVariant::DW, f3c1, dwKnobs),
         {0, 0, 1, 129024, 1, 3, 0, 129024, 2, 0, 1, 1, 56, 1, 64, 0, 1, 3, 14, 4, 56, 56, 56, 56, 64, 64, 64, 200704, 3584, 64,
          200704, 3584, 64, 1, 2, 9, 1, 1, 1024, 3, -1, 2, 2, 56, 64},
         0x77ab07b0e6c07c0cULL},
        {"direct_wgrad_dw_mfma", depthwise3x3, directInstance(DirectVariant::DW_MFMA, f3c1, dwMfmaKnobs),
         {0, 0, 1, 147456, 1, 3, 0, 147456, 2, 0, 1, 1, 4, 16, 256, 0, 1, 3, 14, 4, 56, 56, 56, 56, 64, 64, 64, 200704, 3584, 64,
          200704, 3584, 64, 1, 2, 9, 1, 1, 1024, 3, -1, 2, 2, 64, 64},
         0xba912ebef5185fbaULL},
        {"direct_wgrad_dw_cols", stemC3,
         directInstance(DirectVariant::DW_COLS, {11, 11, 1, 1, 5, 5, 1, 1, 1, 1}, colsKnobs),
         {0, 0, 1, 11616, 1, 3, 0, 11616, 2, 0, 1, 11, 8, 1, 256, 0, 1, 3, 14, 4, 64, 64, 64, 64, 3, 3, 3, 12288, 192, 3, 12288,
          192, 3, 1, 2, 6, 1, 1, 1024, 3, -1, 2, 2, 8, 3},
         0x95489fe640d49792ULL},
        {"direct_wgrad_gather", gatherC24,
         directInstance(DirectVariant::GATHER, {3, 3, 1, 1, 1, 1, 1, 1, 24, 0}, gatherKnobs),
         {0, 0, 1, 2654208, 1, 3, 0, 2654208, 2, 0, 1, 4, 24, 1, 64, 0, 1, 3, 14, 4, 56, 56, 56, 56, 1, 24, 128, 401408, 7168,
          128, 75264, 1344, 24, 1, 2, 432, 1, 1, 1024, 3, -1, 2, 2, 24, 128},
         0x586b6f8dfc26c11cULL},
    };
    // clang-format on
    // The direct literals are the adapter's plans on an fp32 graph dW, which no cast step
    // follows.
    for(auto& c : cases)
    {
        c.problem.dwFloat = c.instance.direct.has_value();
    }
    return cases;
}

// OnePlanPerFamilySerializesAsTheAdapterDoes (hand-pasted serialize()/digest() literals,
// including an implicit_gemm one whose split-K degree the fix below changed) is superseded
// by FullPlansMatchTheAdapter, generated from the real shipped catalog.

// conv_aot::gridFits is rocKE's grid_reason (kernels/common/launch_limits.py) as a
// predicate, and the wgrad pack's gridFits holds x to I32_MAX alone: each limit refuses
// on its own (test_launch_limits.py pins the Python arms).
TEST(TestGfx942ConvWgradGeometry, GridFitsRefusesEachLaunchLimit)
{
    namespace conv_aot = hip_kernel_provider::kernel_ingestor_engine::conv_aot;
    constexpr int64_t YZ_MAX = conv_aot::HIP_GRID_YZ_MAX;
    EXPECT_TRUE(conv_aot::gridFits({1, 1, 1}, 256, 10));
    EXPECT_TRUE(conv_aot::gridFits({10, YZ_MAX, YZ_MAX}, 1024, 10, int64_t{10} * 1024));
    EXPECT_FALSE(conv_aot::gridFits({1, 1, 1}, 0, 10));
    EXPECT_FALSE(conv_aot::gridFits({1, 1, 1}, 1025, 10));
    EXPECT_FALSE(conv_aot::gridFits({0, 1, 1}, 64, 10));
    EXPECT_FALSE(conv_aot::gridFits({1, 0, 1}, 64, 10));
    EXPECT_FALSE(conv_aot::gridFits({1, 1, 0}, 64, 10));
    EXPECT_FALSE(conv_aot::gridFits({11, 1, 1}, 64, 10));
    EXPECT_FALSE(conv_aot::gridFits({10, 1, 1}, 64, 10, (int64_t{10} * 64) - 1));
    EXPECT_FALSE(conv_aot::gridFits({1, YZ_MAX + 1, 1}, 64, 10));
    EXPECT_FALSE(conv_aot::gridFits({1, 1, YZ_MAX + 1}, 64, 10));

    constexpr int64_t I32 = std::numeric_limits<int32_t>::max();
    EXPECT_TRUE(wgrad::gridFits({I32, 1, 1}, 1024));
    EXPECT_FALSE(wgrad::gridFits({I32 + 1, 1, 1}, 1));
    EXPECT_FALSE(wgrad::gridFits({1, YZ_MAX + 1, 1}, 64));
    EXPECT_FALSE(wgrad::gridFits({1, 1, 1}, 2048));
}

TEST(TestGfx942ConvWgradGeometry, FoldedPipelinesFoldThroughTheWorkspaceAndAtomicOnesZeroDw)
{
    for(const auto& c : serializedCases())
    {
        const auto plan = wgrad::instancePlan(c.problem, c.instance);
        ASSERT_TRUE(plan) << c.family;
        if(c.instance.implicit)
        {
            ASSERT_EQ(plan->steps.size(), 1U);
            EXPECT_EQ(plan->steps[0].abi, wgrad::Abi::IMPLICIT);
            EXPECT_EQ(plan->steps[0].values.size(), wgrad::IMPLICIT_KERNARG_NAMES.size());
            // A binary built split adds into dW through its packed-atomic epilogue at every
            // launched degree, 1 included: dW is cleared by the baked split_k, not the
            // resolved one. ks_count is the last kernarg.
            EXPECT_EQ(plan->zeroDw, c.instance.implicit->splitK > 1) << c.family;
            EXPECT_EQ(plan->steps[0].values.back(), plan->splitK);
            continue;
        }
        const bool folded = wgrad::isFoldedVariant(c.instance.direct->variant);
        EXPECT_EQ(plan->steps.size(), folded ? 2U : 1U) << c.family;
        EXPECT_EQ(plan->zeroDw, !folded) << c.family;
        EXPECT_EQ(plan->splitK, 1) << c.family;
        EXPECT_EQ(plan->steps[0].values.size(), wgrad::DIRECT_WGRAD_KERNARG_NAMES.size());
        if(folded)
        {
            const auto ws = plan->workspace(wgrad::Buffer::WS);
            ASSERT_TRUE(ws) << c.family;
            EXPECT_EQ(ws->offset, 0);
            EXPECT_EQ(plan->steps[0].buffers[2], wgrad::Buffer::WS);
            EXPECT_EQ(plan->steps[1].kernel, wgrad::PlanKernel::FOLD);
            EXPECT_EQ(plan->steps[1].buffers,
                      (std::array<wgrad::Buffer, 3>{
                          wgrad::Buffer::WS, wgrad::Buffer::NONE, wgrad::Buffer::DW}));
            EXPECT_EQ(plan->steps[1].block, 1024);
        }
        else
        {
            EXPECT_TRUE(plan->workspaces.empty());
            EXPECT_EQ(plan->steps[0].buffers[2], wgrad::Buffer::DW);
        }
    }
}

// ---------------------------------------------------------------------------------------
// The problem
// ---------------------------------------------------------------------------------------

TEST(TestGfx942ConvWgradGeometry, DeriveGeometryOnRepresentativeShapes)
{
    // Dense, padded 3x3: Ho = Wo = 28; dY = X = 2 * 28 * 28 * 64 * 2 bytes; a 16-bit dW of
    // 64 * 3 * 3 * 64 elements.
    const auto dense = wgrad::deriveGeometry({2, 64, 64, 28, 28, 3, 3, 1, 1, 1, 1, 1, 1, 1});
    ASSERT_TRUE(dense);
    EXPECT_EQ(dense->ho, 28);
    EXPECT_EQ(dense->wo, 28);
    EXPECT_EQ(dense->cpg, 64);
    EXPECT_EQ(dense->kpg, 64);
    EXPECT_EQ(dense->tensorBytes, (std::array<int64_t, 3>{200704, 200704, 73728}));
    EXPECT_EQ(dense->dwElements, 36864);

    // Strided and unpadded: (28 - 3) / 2 + 1 = 13; dY carries K, X carries C.
    const auto strided = wgrad::deriveGeometry({16, 128, 256, 28, 28, 3, 3, 2, 2, 0, 0, 1, 1, 1});
    ASSERT_TRUE(strided);
    EXPECT_EQ(strided->ho, 13);
    EXPECT_EQ(strided->wo, 13);
    EXPECT_EQ(strided->tensorBytes[0], 16 * 13 * 13 * 256 * 2);
    EXPECT_EQ(strided->tensorBytes[1], 16 * 28 * 28 * 128 * 2);

    // Dilated: the effective filter is 5 wide, so Ho = 30 + 4 - 5 + 1.
    const auto dilated = wgrad::deriveGeometry({2, 64, 64, 30, 30, 3, 3, 1, 1, 2, 2, 2, 2, 1});
    ASSERT_TRUE(dilated);
    EXPECT_EQ(dilated->ho, 30);

    // Grouped: dW holds C / groups channels per filter.
    const auto grouped = wgrad::deriveGeometry({8, 256, 512, 28, 28, 3, 3, 1, 1, 1, 1, 1, 1, 32});
    ASSERT_TRUE(grouped);
    EXPECT_EQ(grouped->cpg, 8);
    EXPECT_EQ(grouped->kpg, 16);
    EXPECT_EQ(grouped->dwElements, 512 * 3 * 3 * 8);

    // Rectangular filter and asymmetric extents.
    const auto rect = wgrad::deriveGeometry({1, 16, 16, 17, 40, 1, 7, 1, 2, 0, 3, 1, 1, 1});
    ASSERT_TRUE(rect);
    EXPECT_EQ(rect->ho, 17);
    EXPECT_EQ(rect->wo, 20);
}

TEST(TestGfx942ConvWgradGeometry, DeriveGeometryRefusesWhatTheGraphContractRefuses)
{
    // A filter wider than the padded input: Python's floor gives Ho <= 0.
    EXPECT_FALSE(wgrad::deriveGeometry({1, 16, 16, 1, 8, 2, 1, 2, 1, 0, 0, 1, 1, 1}));
    // groups not dividing C or K, and groups beyond grid z.
    EXPECT_FALSE(wgrad::deriveGeometry({1, 30, 32, 8, 8, 3, 3, 1, 1, 1, 1, 1, 1, 4}));
    EXPECT_FALSE(wgrad::deriveGeometry({1, 32, 30, 8, 8, 3, 3, 1, 1, 1, 1, 1, 1, 4}));
    EXPECT_FALSE(wgrad::deriveGeometry({1, 65536, 65536, 1, 1, 1, 1, 1, 1, 0, 0, 1, 1, 65536}));
    // Nonpositive extents, stride and dilation; negative padding.
    EXPECT_FALSE(wgrad::deriveGeometry({0, 16, 16, 8, 8, 3, 3, 1, 1, 1, 1, 1, 1, 1}));
    EXPECT_FALSE(wgrad::deriveGeometry({1, 16, 16, 8, 8, 3, 3, 0, 1, 1, 1, 1, 1, 1}));
    EXPECT_FALSE(wgrad::deriveGeometry({1, 16, 16, 8, 8, 3, 3, 1, 1, 1, 1, 0, 1, 1}));
    EXPECT_FALSE(wgrad::deriveGeometry({1, 16, 16, 8, 8, 3, 3, 1, 1, -1, 1, 1, 1, 1}));
    // X past 2^31 bytes as a whole (no per-image slicing for wgrad): 2^30 elements.
    EXPECT_TRUE(wgrad::deriveGeometry({1, 1024, 16, 1024, 512, 1, 1, 1, 1, 0, 0, 1, 1, 1}));
    EXPECT_FALSE(wgrad::deriveGeometry({2, 1024, 16, 1024, 512, 1, 1, 1, 1, 0, 0, 1, 1, 1}));
    // dW counted at fp32 width: 2^29 elements is past the ABI.
    EXPECT_FALSE(wgrad::deriveGeometry({1, 16384, 32768, 1, 1, 1, 1, 1, 1, 0, 0, 1, 1, 1}));
}

// ---------------------------------------------------------------------------------------
// The split-K degree
// ---------------------------------------------------------------------------------------

// SplitKMatchesResolveConvSplitK (hand-pasted ImplicitInstance rows that left splitK at its
// default of 1, so its hardcoded degrees are exactly the ones the resolveSplitK fix changed)
// is superseded by PlansMatchTheAdapterOverTheCatalog/FullPlansMatchTheAdapter, generated
// from the real shipped catalog, plus TheSplitKDegreeIsALaunchValueNotTheBakedPlaceholder
// below, which covers the splitK==1 short-circuit explicitly.

TEST(TestGfx942ConvWgradGeometry, CkFormulaSplitKFollowsSelectSplitKWgrad)
{
    // gfx942 has no fitted split-K cost model: conv_split_k.select_split_k_wgrad's CK
    // formula picks the degree. Expected values are Python's for the same arguments.
    // Ungrouped: floor(2 waves * 304 CUs / 5 tiles), clamped to wg_K.
    EXPECT_EQ(wgrad::ckFormulaSplitK(64, 576, 1568, 128, 128, 1, 256), 121);
    EXPECT_EQ(wgrad::ckFormulaSplitK(16, 16, int64_t{1} << 24, 16, 16, 1, 64), 608);
    // Grouped: 16 target waves per CU over the real no-split CTA count, then snapped to a
    // multiple of the XCD step (8 XCDs / gcd(tiles, 8)).
    EXPECT_EQ(wgrad::ckFormulaSplitK(1, 9, 100352, 16, 64, 256, 256), 8);
    EXPECT_EQ(wgrad::ckFormulaSplitK(8, 72, 6272, 64, 64, 32, 256), 16);
}

TEST(TestGfx942ConvWgradGeometry, TheSplitKDegreeIsALaunchValueNotTheBakedPlaceholder)
{
    // A one-stage binary built split (its packed-atomic epilogue) runs the resolved degree,
    // which lands on the plan, grid z and ks; its dW is cleared at any degree. The same
    // tile built unsplit (split_k == 1) has no atomic epilogue and stays at degree 1.
    const Problem dense3x3{2, 64, 64, 28, 28, 3, 3, 1, 1, 1, 1, 1, 1, 1, FP16};
    ImplicitInstance atomic{128, 128, 32, 2, 2, 8, 8, 8, Epilogue::CSHUFFLE};
    atomic.splitK = 2;
    const auto a = wgrad::instancePlan(dense3x3, implicitInstance(atomic));
    ASSERT_TRUE(a);
    // resolve_conv_split_k on gfx942: CK formula floor(608 / 5) = 121, under the 16-bit
    // atomic's cap of 128.
    EXPECT_EQ(a->splitK, 121);
    EXPECT_EQ(a->steps[0].grid[2], 121);
    EXPECT_TRUE(a->zeroDw);
    // ks = ceil(1568 / (32 * 121)) * 32.
    EXPECT_EQ(a->steps[0].values[wgrad::IMPLICIT_KERNARG_NAMES.size() - 2], 32);
    auto unsplit = atomic;
    unsplit.splitK = 1;
    const auto u = wgrad::instancePlan(dense3x3, implicitInstance(unsplit));
    ASSERT_TRUE(u);
    EXPECT_EQ(u->splitK, 1);
    EXPECT_FALSE(u->zeroDw);
    // The default epilogue emits no packed 16-bit atomic: an atomic-built binary with it
    // runs unsplit, but still clears dW (its epilogue accumulates at degree 1 too).
    auto defaultEpilogue = atomic;
    defaultEpilogue.epilogue = Epilogue::DEFAULT;
    const auto d = wgrad::instancePlan(dense3x3, implicitInstance(defaultEpilogue));
    if(d)
    {
        EXPECT_EQ(d->splitK, 1);
        EXPECT_TRUE(d->zeroDw);
    }
    // Resolved degree 1: a grid that already fills the device (8 x 72 = 576 tiles, CK
    // formula floor(608 / 576) = 1) launches the split-built binary unsplit, and its dW is
    // still cleared -- the packed-atomic epilogue adds at degree 1 too.
    const Problem wide{1, 1024, 1024, 14, 14, 3, 3, 1, 1, 1, 1, 1, 1, 1, FP16};
    const auto one = wgrad::instancePlan(wide, implicitInstance(atomic));
    ASSERT_TRUE(one);
    EXPECT_EQ(one->splitK, 1);
    EXPECT_EQ(one->steps[0].grid[2], 1);
    EXPECT_TRUE(one->zeroDw);
    const auto oneUnsplit = wgrad::instancePlan(wide, implicitInstance(unsplit));
    ASSERT_TRUE(oneUnsplit);
    EXPECT_FALSE(oneUnsplit->zeroDw);
    // A one-stage binary built split still needs an even store vector: vector_size_c 1
    // refuses, the unsplit-built twin serves.
    atomic.vectorC = 1;
    unsplit.vectorC = 1;
    EXPECT_FALSE(wgrad::instancePlan(dense3x3, implicitInstance(atomic)));
    EXPECT_TRUE(wgrad::instancePlan(dense3x3, implicitInstance(unsplit)));
}

// ---------------------------------------------------------------------------------------
// Refusals
// ---------------------------------------------------------------------------------------

TEST(TestGfx942ConvWgradGeometry, TwoStagePlansZeroTheScratchAndFoldItIntoDw)
{
    const Problem dense3x3{2, 64, 64, 28, 28, 3, 3, 1, 1, 1, 1, 1, 1, 1, FP16};
    ImplicitInstance twoStage{128, 128, 32, 2, 2, 8, 8, 1, Epilogue::DEFAULT, 1, 2, true};
    twoStage.wsReplicas = 8;
    // Odd dW rows (Y * X * cpg = 297) are the packed atomic's to refuse, not the
    // scratch's: the two-stage instance serves both.
    auto oddC = dense3x3;
    oddC.c = 33;
    twoStage.vectorB = 1;
    for(const auto& problem : {dense3x3, oddC})
    {
        const auto plan = wgrad::instancePlan(problem, implicitInstance(twoStage));
        ASSERT_TRUE(plan) << describe(problem);
        EXPECT_FALSE(wgrad::staticRefusal(implicitInstance(twoStage)));
        EXPECT_GE(plan->splitK, 2);
        EXPECT_FALSE(plan->zeroDw);
        EXPECT_TRUE(plan->zeroWs);
        const auto wgN = problem.y * problem.x * problem.c;
        // groups * ws_replicas * wg_M * wg_N f32.
        const auto ws = plan->workspace(wgrad::Buffer::WS);
        ASSERT_TRUE(ws);
        EXPECT_EQ(ws->offset, 0);
        EXPECT_EQ(ws->bytes, int64_t{8} * 64 * wgN * 4);
        ASSERT_EQ(plan->steps.size(), 2U);
        const auto& stage1 = plan->steps[0];
        EXPECT_EQ(stage1.abi, wgrad::Abi::IMPLICIT_TWO_STAGE);
        EXPECT_EQ(stage1.values.size(), wgrad::IMPLICIT_KERNARG_NAMES.size() + 1);
        EXPECT_EQ(stage1.values[wgrad::TWO_STAGE_WS_POSITION], ws->bytes);
        EXPECT_EQ(stage1.values.back(), plan->splitK);
        EXPECT_EQ(stage1.grid[2], plan->splitK);
        const auto& stage2 = plan->steps[1];
        EXPECT_EQ(stage2.kernel, wgrad::PlanKernel::WS_REDUCE);
        EXPECT_EQ(stage2.abi, wgrad::Abi::WS_REDUCE);
        EXPECT_EQ(stage2.buffers,
                  (std::array<wgrad::Buffer, 3>{
                      wgrad::Buffer::WS, wgrad::Buffer::NONE, wgrad::Buffer::DW}));
        EXPECT_EQ(stage2.block, 256);
        EXPECT_EQ(stage2.grid, (std::array<int64_t, 3>{(wgN + 63) / 64, 16, 1}));
        EXPECT_EQ(stage2.values,
                  (std::vector<int32_t>{64,
                                        static_cast<int32_t>(wgN),
                                        static_cast<int32_t>(ws->bytes),
                                        static_cast<int32_t>(64 * wgN * 2),
                                        1}));
    }
    // One K tile: gfx942's CK formula still splits it (the extra slices add zeros) where
    // gfx950's cost model refuses -- the plan is two-stage at the formula's degree.
    const Problem oneTile{1, 64, 64, 2, 2, 1, 1, 1, 1, 0, 0, 1, 1, 1, FP16};
    const auto oneTilePlan = wgrad::instancePlan(oneTile, implicitInstance(twoStage));
    ASSERT_TRUE(oneTilePlan);
    EXPECT_TRUE(oneTilePlan->zeroWs);
    auto oneStage = twoStage;
    oneStage.twoStage = false;
    oneStage.splitK = 1;
    EXPECT_TRUE(wgrad::instancePlan(oneTile, implicitInstance(oneStage)));
}

TEST(TestGfx942ConvWgradGeometry, HelpersNeverServeOnTheirOwn)
{
    const Problem dense3x3{2, 64, 64, 28, 28, 3, 3, 1, 1, 1, 1, 1, 1, 1, FP16};
    DirectKnobs fold{};
    fold.taps = 9;
    AotInstance helper{wgrad::KernelFamily::HELPER,
                       FP16,
                       std::nullopt,
                       wgrad::DirectInstance{DirectVariant::FOLD, {}, fold}};
    EXPECT_EQ(wgrad::staticRefusal(helper), wgrad::HELPER_REFUSAL);
    EXPECT_FALSE(wgrad::instancePlan(dense3x3, helper));
    AotInstance stage2{wgrad::KernelFamily::HELPER,
                       FP16,
                       std::nullopt,
                       wgrad::DirectInstance{DirectVariant::WS_REDUCE, {}, {}, 8}};
    EXPECT_EQ(wgrad::staticRefusal(stage2), wgrad::HELPER_REFUSAL);
    EXPECT_FALSE(wgrad::instancePlan(dense3x3, stage2));
}

TEST(TestGfx942ConvWgradGeometry, TheInstanceDtypeIsPinned)
{
    const Problem fp16{2, 64, 64, 28, 28, 3, 3, 1, 1, 1, 1, 1, 1, 1, FP16};
    auto bf16 = fp16;
    bf16.dtype = BF16;
    auto instance
        = implicitInstance({128, 128, 32, 2, 2, 8, 8, 8, Epilogue::CSHUFFLE, 1, 1, false, true});
    EXPECT_TRUE(wgrad::instancePlan(fp16, instance));
    EXPECT_FALSE(wgrad::instancePlan(bf16, instance));
    instance.dtype = BF16;
    EXPECT_TRUE(wgrad::instancePlan(bf16, instance));
}

TEST(TestGfx942ConvWgradGeometry, DirectInstancesServeTheirCompiledGeometryOnly)
{
    const auto c = serializedCases()[0];
    auto problem = c.problem;
    EXPECT_TRUE(wgrad::instancePlan(problem, c.instance));
    // Another filter, padding or stride; per-axis stride or padding; dilation.
    for(const auto& mutate : std::vector<std::function<void(Problem&)>>{
            [](Problem& p) { p.y = p.x = 5; },
            [](Problem& p) { p.padH = p.padW = 0; },
            [](Problem& p) { p.strideH = p.strideW = 2; },
            [](Problem& p) { p.strideW = 2; },
            [](Problem& p) { p.padW = 0; },
            [](Problem& p) { p.dilationH = p.dilationW = 2; }})
    {
        auto changed = problem;
        mutate(changed);
        EXPECT_FALSE(wgrad::instancePlan(changed, c.instance)) << describe(changed);
    }
    // direct_wgrad's runtime channel counts: any cpg / kpg >= 16 its C tiles cover.
    problem.c = problem.k = 32;
    EXPECT_TRUE(wgrad::instancePlan(problem, c.instance));
    problem.c = 8;
    EXPECT_FALSE(wgrad::instancePlan(problem, c.instance));
}

// ---------------------------------------------------------------------------------------
// Metadata
// ---------------------------------------------------------------------------------------

/// A kernel's metadata, as the descriptor loader delivers it.
struct Metadata
{
    std::map<std::string, std::variant<int64_t, std::string>> fields;

    std::optional<int64_t> intField(std::string_view field) const
    {
        const auto it = fields.find(std::string(field));
        const auto* value = it == fields.end() ? nullptr : std::get_if<int64_t>(&it->second);
        return value == nullptr ? std::nullopt : std::optional<int64_t>(*value);
    }

    const std::string* stringField(std::string_view field) const
    {
        const auto it = fields.find(std::string(field));
        return it == fields.end() ? nullptr : std::get_if<std::string>(&it->second);
    }
};

/// Every KMD field at the direct/helper placeholders and defaults.
Metadata baseMetadata()
{
    Metadata m;
    m.fields = {{"dtype", std::string("fp16")},
                {"layout", std::string("NHWC")},
                {"wave_size", int64_t{64}},
                {"instance_id", std::string(40, 'a')},
                {"pipeline", std::string("direct")},
                {"epilogue", std::string("direct")},
                {"lds_layout", std::string("default")},
                {"vector_size_a", int64_t{0}},
                {"vector_size_b", int64_t{0}},
                {"vector_size_c", int64_t{0}},
                {"group_merge", int64_t{1}},
                {"ws_replicas", int64_t{0}},
                {"lds_k_pad", int64_t{0}},
                {"split_k", int64_t{1}}};
    for(const auto field : wgrad::GEMM_TUNING_FIELDS)
    {
        m.fields[std::string(field)] = int64_t{0};
    }
    for(const auto field : wgrad::GEMM_FLAG_FIELDS)
    {
        m.fields[std::string(field)] = int64_t{0};
    }
    for(const auto field : wgrad::DIRECT_CAPABILITY_FIELDS)
    {
        m.fields[std::string(field)] = int64_t{0};
    }
    for(const auto& [field, member] : wgrad::DIRECT_KNOB_FIELDS)
    {
        m.fields[std::string(field)] = int64_t{0};
    }
    return m;
}

Metadata implicitMetadata()
{
    auto m = baseMetadata();
    m.fields["kernel_family"] = int64_t{0};
    m.fields["direct_variant"] = std::string("none");
    m.fields["pipeline"] = std::string("compv3");
    m.fields["epilogue"] = std::string("cshuffle");
    for(const auto& [field, value] : std::map<std::string, int64_t>{{"tile_m", 128},
                                                                    {"tile_n", 128},
                                                                    {"tile_k", 32},
                                                                    {"warp_m", 2},
                                                                    {"warp_n", 2},
                                                                    {"warp_tile_m", 16},
                                                                    {"warp_tile_n", 16},
                                                                    {"warp_tile_k", 32},
                                                                    {"vector_size_a", 8},
                                                                    {"vector_size_b", 8},
                                                                    {"vector_size_c", 8},
                                                                    {"lds_k_outer", 1},
                                                                    {"grouped", 1},
                                                                    {"prefetch_addr", 1},
                                                                    {"split_k", 1}})
    {
        m.fields[field] = value;
    }
    return m;
}

Metadata dwMetadata()
{
    auto m = baseMetadata();
    m.fields["kernel_family"] = int64_t{1};
    m.fields["direct_variant"] = std::string("direct_wgrad_dw");
    for(const auto& [field, value] : std::map<std::string, int64_t>{{"filter_h", 3},
                                                                    {"filter_w", 3},
                                                                    {"stride_h", 1},
                                                                    {"stride_w", 1},
                                                                    {"pad_h", 1},
                                                                    {"pad_w", 1},
                                                                    {"dilation_h", 1},
                                                                    {"dilation_w", 1},
                                                                    {"cpg", 1},
                                                                    {"kpg", 1},
                                                                    {"lanes_c", 8},
                                                                    {"lanes_w", 8},
                                                                    {"prefetch", 2},
                                                                    {"rows_per_seg", 32},
                                                                    {"target_blocks", 2048}})
    {
        m.fields[field] = value;
    }
    return m;
}

Metadata foldMetadata(int64_t taps)
{
    auto m = baseMetadata();
    m.fields["kernel_family"] = int64_t{2};
    m.fields["direct_variant"] = std::string("direct_wgrad_fold");
    m.fields["taps"] = taps;
    return m;
}

Metadata wsReduceMetadata(int64_t wsReplicas)
{
    auto m = baseMetadata();
    m.fields["kernel_family"] = int64_t{2};
    m.fields["direct_variant"] = std::string("direct_wgrad_ws_reduce");
    m.fields["ws_replicas"] = wsReplicas;
    return m;
}

Metadata twoStageMetadata()
{
    auto m = implicitMetadata();
    m.fields["two_stage"] = int64_t{1};
    m.fields["split_k"] = int64_t{2};
    m.fields["ws_replicas"] = int64_t{8};
    m.fields["epilogue"] = std::string("default");
    m.fields["vector_size_c"] = int64_t{1};
    return m;
}

TEST(TestGfx942ConvWgradGeometry, TiledQGroupsDoubleTheBlockAndHalveTheSegmentSplits)
{
    // DirectWgradTiledSpec(...).launch_geometry() and is_valid_wgrad_tiled_spec on a bf16
    // f3x3p1 problem: a second wave group per block doubles the threads, and the two
    // groups share one block's segments, so a segment-bound grid halves. pingpong only
    // staggers the groups and launches like q_groups 2.
    DirectKnobs knobs{};
    knobs.waveK16 = knobs.waveC16 = 2;
    knobs.wavesK = knobs.wavesC = 2;
    knobs.rowsPerSeg = 30;
    knobs.prefetch = 2;
    knobs.targetBlocks = 256;
    knobs.unfoldN = 1;
    const wgrad::DirectProblem small{2, 28, 28, 1, 64, 64, 3, 3, 1, 1, 28, 28};
    const wgrad::DirectProblem big{32, 56, 56, 1, 256, 256, 3, 3, 1, 1, 56, 56};
    const auto launch = [&](const wgrad::DirectProblem& p, int64_t qGroups, int64_t pingpong) {
        auto k = knobs;
        k.qGroups = qGroups;
        k.pingpong = pingpong;
        return wgrad::tiledLaunch(p, k);
    };
    for(const auto& [p, qGroups, pingpong, grid, block] :
        std::vector<std::tuple<wgrad::DirectProblem, int64_t, int64_t, int64_t, int64_t>>{
            {small, 0, 0, 2, 256}, {small, 1, 0, 2, 256}, {big, 1, 0, 256, 256}})
    {
        const auto l = launch(p, qGroups, pingpong);
        ASSERT_TRUE(l) << qGroups << " " << pingpong;
        EXPECT_EQ(l->grid, (std::array<int64_t, 3>{grid, 1, 1})) << qGroups << " " << pingpong;
        EXPECT_EQ(l->block, block) << qGroups << " " << pingpong;
    }
    // With these knobs a second group needs past 100 KiB of LDS (the validators' 160 KiB
    // admits it): more than gfx942's 64 KiB, so it is refused there.
    EXPECT_FALSE(launch(small, 2, 0));
    EXPECT_FALSE(launch(big, 2, 1));
    // One 16-row tile per wave and a single prefetch fit both groups in gfx942's LDS:
    // the block doubles, the segment-bound grid stays (the channel tiles bound it).
    knobs.waveK16 = knobs.waveC16 = 1;
    knobs.prefetch = 1;
    for(const auto& [qGroups, pingpong, block] :
        std::vector<std::tuple<int64_t, int64_t, int64_t>>{{1, 0, 256}, {2, 0, 512}, {2, 1, 512}})
    {
        const auto l = launch(big, qGroups, pingpong);
        ASSERT_TRUE(l) << qGroups << " " << pingpong;
        EXPECT_EQ(l->grid, (std::array<int64_t, 3>{256, 1, 1})) << qGroups << " " << pingpong;
        EXPECT_EQ(l->block, block) << qGroups << " " << pingpong;
    }
    // q_groups is 1 or 2, and pingpong needs the second group.
    EXPECT_FALSE(launch(small, 3, 0));
    EXPECT_FALSE(launch(small, 1, 1));
    EXPECT_FALSE(launch(small, 2, 2));
}

TEST(TestGfx942ConvWgradGeometry, TheKgroupKnobIsParsedAndDefaultsToZero)
{
    auto noKnob = implicitMetadata();
    noKnob.fields.erase("kgroup");
    const auto plain = wgrad::parseAotInstance(noKnob);
    ASSERT_TRUE(plain && plain->implicit);
    EXPECT_EQ(plain->implicit->kgroup, 0);
    for(const int64_t kgroup : {0, 2, 4})
    {
        auto m = implicitMetadata();
        m.fields["kgroup"] = kgroup;
        const auto parsed = wgrad::parseAotInstance(m);
        ASSERT_TRUE(parsed && parsed->implicit) << kgroup;
        EXPECT_EQ(parsed->implicit->kgroup, kgroup);
    }
}

TEST(TestGfx942ConvWgradGeometry, TheLongReductionRuleRefusesSingleStageAndF32TwoStage)
{
    wgrad::ImplicitInstance single{128, 128, 64, 2, 4};
    wgrad::ImplicitInstance twoStage = single;
    twoStage.twoStage = true;
    twoStage.splitK = 2;
    auto packed = twoStage;
    packed.kgroup = 2;
    auto packedSingle = single;
    packedSingle.kgroup = 2;

    const auto single_limit = wgrad::SINGLE_STAGE_NUMERICS_REDUCTION;
    const auto f64_limit = wgrad::ACC_F64_REDUCTION;
    // The measured failures: every single-stage one starts at 73728 terms, the f32
    // two-stage ones at 4718592 (and kernels within a few percent of the tolerance at
    // 4194304); the limits sit below them.
    EXPECT_LT(single_limit, 73728);
    EXPECT_LT(f64_limit, 4194304);
    for(const auto* instance : {&single, &packedSingle})
    {
        EXPECT_FALSE(wgrad::refusedOnLongReduction(*instance, single_limit - 1));
        EXPECT_TRUE(wgrad::refusedOnLongReduction(*instance, single_limit));
        EXPECT_TRUE(wgrad::refusedOnLongReduction(*instance, int64_t{4718592}));
    }
    // A two-stage instance with f32 slice sums, with or without the packed store, is the
    // numerics floor's up to the f64 limit.
    for(const auto* instance : {&twoStage, &packed})
    {
        EXPECT_FALSE(wgrad::refusedOnLongReduction(*instance, single_limit));
        EXPECT_FALSE(wgrad::refusedOnLongReduction(*instance, f64_limit - 1));
        EXPECT_TRUE(wgrad::refusedOnLongReduction(*instance, f64_limit));
        EXPECT_TRUE(wgrad::refusedOnLongReduction(*instance, int64_t{4718592}));
    }
}

TEST(TestGfx942ConvWgradGeometry, LongReductionsRunOnlyOnTheF64AccumulatorKernels)
{
    wgrad::ImplicitInstance f64{128, 128, 16, 4, 4};
    f64.twoStage = true;
    f64.splitK = 2;
    f64.accF64 = true;
    const auto limit = wgrad::ACC_F64_REDUCTION;
    EXPECT_TRUE(wgrad::refusedOnLongReduction(f64, 1));
    EXPECT_TRUE(wgrad::refusedOnLongReduction(f64, limit - 1));
    EXPECT_FALSE(wgrad::refusedOnLongReduction(f64, limit));
    EXPECT_FALSE(wgrad::refusedOnLongReduction(f64, int64_t{4718592}));
}

TEST(TestGfx942ConvWgradGeometry, TheAccF64KnobIsParsedAndDefaultsToOff)
{
    const auto plain = wgrad::parseAotInstance(implicitMetadata());
    ASSERT_TRUE(plain && plain->implicit);
    EXPECT_FALSE(plain->implicit->accF64);
    auto m = implicitMetadata();
    m.fields["acc_f64"] = int64_t{1};
    // Two-stage only: a single-stage instance with f64 sums is no instance.
    EXPECT_FALSE(wgrad::parseAotInstance(m));
    m.fields["split_k"] = int64_t{2};
    EXPECT_FALSE(wgrad::parseAotInstance(m));
    m.fields["two_stage"] = int64_t{1};
    const auto f64 = wgrad::parseAotInstance(m);
    ASSERT_TRUE(f64 && f64->implicit);
    EXPECT_TRUE(f64->implicit->accF64);
    m.fields["acc_f64"] = int64_t{0};
    const auto off = wgrad::parseAotInstance(m);
    ASSERT_TRUE(off && off->implicit);
    EXPECT_FALSE(off->implicit->accF64);
    m.fields["acc_f64"] = int64_t{2};
    EXPECT_FALSE(wgrad::parseAotInstance(m));
}

TEST(TestGfx942ConvWgradGeometry, TheLongReductionRuleRefusesNativeDenseKernelsOnLongChains)
{
    const auto twoStageLimit = wgrad::NATIVE_TWO_STAGE_NUMERICS_CHAIN;
    const auto singleLimit = wgrad::SINGLE_STAGE_NUMERICS_REDUCTION;
    // The measured failures of the two-stage kernels start at 16384 terms per split.
    EXPECT_LT(twoStageLimit, 16384);
    // A two-stage kernel: the chain is ceil(reduction / split).
    EXPECT_FALSE(wgrad::nativeRefusedOnLongReduction(true, 64, 64 * twoStageLimit));
    EXPECT_TRUE(wgrad::nativeRefusedOnLongReduction(true, 64, 64 * twoStageLimit + 1));
    EXPECT_FALSE(wgrad::nativeRefusedOnLongReduction(true, 1, twoStageLimit));
    EXPECT_TRUE(wgrad::nativeRefusedOnLongReduction(true, 1, twoStageLimit + 1));
    // An unsplit kernel that stores its sums once takes the single-stage limit; split 0
    // reads as unsplit.
    for(const int64_t split : {int64_t{0}, int64_t{1}})
    {
        EXPECT_FALSE(wgrad::nativeRefusedOnLongReduction(false, split, singleLimit - 1));
        EXPECT_TRUE(wgrad::nativeRefusedOnLongReduction(false, split, singleLimit));
    }
    // A single-stage kernel that adds its splits into the 16-bit dW is refused at any length.
    for(const int64_t reduction : {int64_t{1}, twoStageLimit, 64 * singleLimit})
    {
        EXPECT_TRUE(wgrad::nativeRefusedOnLongReduction(false, 2, reduction)) << reduction;
        EXPECT_TRUE(wgrad::nativeRefusedOnLongReduction(false, 64, reduction)) << reduction;
    }
}

TEST(TestGfx942ConvWgradGeometry, ParsesEachFamilyFromItsMetadata)
{
    const auto implicit = wgrad::parseAotInstance(implicitMetadata());
    ASSERT_TRUE(implicit && implicit->implicit);
    EXPECT_EQ(implicit->implicit->tileM, 128);
    EXPECT_EQ(implicit->implicit->vectorC, 8);
    EXPECT_EQ(implicit->implicit->splitK, 1);
    EXPECT_FALSE(implicit->implicit->twoStage);
    EXPECT_TRUE(implicit->implicit->grouped);
    EXPECT_EQ(implicit->implicit->epilogue, Epilogue::CSHUFFLE);

    const auto dw = wgrad::parseAotInstance(dwMetadata());
    ASSERT_TRUE(dw && dw->direct);
    EXPECT_EQ(dw->direct->variant, DirectVariant::DW);
    EXPECT_EQ(dw->direct->knobs.lanesW, 8);
    // The parsed instance plans exactly as the serialized case built by hand.
    const auto dwCase = serializedCases()[4];
    const auto plan = wgrad::instancePlan(dwCase.problem, *dw);
    ASSERT_TRUE(plan);
    EXPECT_EQ(wgrad::planDigest(*plan), dwCase.digest);

    const auto fold = wgrad::parseAotInstance(foldMetadata(9));
    ASSERT_TRUE(fold && fold->direct);
    EXPECT_EQ(fold->family, wgrad::KernelFamily::HELPER);
    EXPECT_EQ(fold->direct->knobs.taps, 9);

    const auto parsedTwoStage = wgrad::parseAotInstance(twoStageMetadata());
    ASSERT_TRUE(parsedTwoStage && parsedTwoStage->implicit);
    EXPECT_TRUE(parsedTwoStage->implicit->twoStage);
    EXPECT_EQ(parsedTwoStage->implicit->wsReplicas, 8);

    const auto stage2 = wgrad::parseAotInstance(wsReduceMetadata(8));
    ASSERT_TRUE(stage2 && stage2->direct);
    EXPECT_EQ(stage2->family, wgrad::KernelFamily::HELPER);
    EXPECT_EQ(stage2->direct->variant, DirectVariant::WS_REDUCE);
    EXPECT_EQ(stage2->direct->wsReplicas, 8);
}

TEST(TestGfx942ConvWgradGeometry, RefusesMalformedOrOutOfContractMetadata)
{
    const auto refuses = [](Metadata m, const std::string& field, const auto& value) {
        m.fields[field] = value;
        EXPECT_FALSE(wgrad::parseAotInstance(m)) << field;
    };
    auto missing = implicitMetadata();
    missing.fields.erase("tile_k");
    EXPECT_FALSE(wgrad::parseAotInstance(missing));
    refuses(implicitMetadata(), "dtype", std::string("fp32"));
    refuses(implicitMetadata(), "layout", std::string("NCHW"));
    refuses(implicitMetadata(), "wave_size", int64_t{32});
    refuses(implicitMetadata(), "kernel_family", int64_t{3});
    refuses(implicitMetadata(), "direct_variant", std::string("direct_wgrad"));
    refuses(implicitMetadata(), "tile_m", int64_t{0});
    refuses(implicitMetadata(), "vector_size_b", int64_t{3});
    refuses(implicitMetadata(), "grouped", int64_t{2});
    refuses(implicitMetadata(), "prefetch_global_regs", int64_t{2});
    refuses(implicitMetadata(), "prefetch_global_regs", int64_t{-1});
    auto missingPrefetch = implicitMetadata();
    missingPrefetch.fields.erase("prefetch_global_regs");
    EXPECT_FALSE(wgrad::parseAotInstance(missingPrefetch)) << "prefetch_global_regs missing";
    auto prefetched = implicitMetadata();
    prefetched.fields["prefetch_global_regs"] = int64_t{1};
    EXPECT_TRUE(wgrad::parseAotInstance(prefetched)) << "prefetch_global_regs 1";
    refuses(implicitMetadata(), "kgroup", int64_t{3});
    refuses(implicitMetadata(), "kgroup", int64_t{-2});
    refuses(implicitMetadata(), "split_k", int64_t{0});
    refuses(implicitMetadata(), "group_merge", int64_t{0});
    refuses(implicitMetadata(), "epilogue", std::string("direct"));
    refuses(implicitMetadata(), "filter_h", int64_t{3});
    refuses(implicitMetadata(), "waves_k", int64_t{1});
    refuses(implicitMetadata(), "warp_n", int64_t{16});
    auto twoStageUnsplit = implicitMetadata();
    twoStageUnsplit.fields["two_stage"] = int64_t{1};
    EXPECT_FALSE(wgrad::parseAotInstance(twoStageUnsplit)) << "two_stage with split_k 1";

    refuses(dwMetadata(), "kernel_family", int64_t{2});
    refuses(dwMetadata(), "tile_m", int64_t{64});
    refuses(dwMetadata(), "split_k", int64_t{-1});
    refuses(dwMetadata(), "filter_w", int64_t{5});
    refuses(dwMetadata(), "dilation_h", int64_t{2});
    refuses(dwMetadata(), "stride_w", int64_t{2});
    refuses(dwMetadata(), "kpg", int64_t{0});
    refuses(dwMetadata(), "taps", int64_t{9});
    refuses(dwMetadata(), "lanes_c", int64_t{-1});
    refuses(foldMetadata(9), "kernel_family", int64_t{1});
    refuses(foldMetadata(9), "filter_h", int64_t{3});
    refuses(foldMetadata(9), "prefetch", int64_t{2});
    refuses(foldMetadata(9), "ws_replicas", int64_t{8});
    refuses(wsReduceMetadata(8), "ws_replicas", int64_t{0});
    refuses(wsReduceMetadata(8), "taps", int64_t{9});
    refuses(wsReduceMetadata(8), "kernel_family", int64_t{1});
    refuses(dwMetadata(), "ws_replicas", int64_t{8});
    refuses(dwMetadata(), "prefetch_global_regs", int64_t{1});
    refuses(wsReduceMetadata(8), "prefetch_global_regs", int64_t{1});

    // direct_wgrad takes both channel counts at run time; gather bakes cpg only.
    auto runtime = dwMetadata();
    runtime.fields["direct_variant"] = std::string("direct_wgrad");
    runtime.fields["lanes_c"] = runtime.fields["lanes_w"] = runtime.fields["prefetch"]
        = runtime.fields["rows_per_seg"] = runtime.fields["target_blocks"] = int64_t{0};
    EXPECT_FALSE(wgrad::parseAotInstance(runtime));
    runtime.fields["cpg"] = runtime.fields["kpg"] = int64_t{0};
    EXPECT_TRUE(wgrad::parseAotInstance(runtime));
    auto gather = runtime;
    gather.fields["direct_variant"] = std::string("direct_wgrad_gather");
    EXPECT_FALSE(wgrad::parseAotInstance(gather));
    gather.fields["cpg"] = int64_t{24};
    EXPECT_TRUE(wgrad::parseAotInstance(gather));
}

// ---------------------------------------------------------------------------------------
// The real shipped catalog, end to end (Gfx942ConvWgradTestVectors.hpp, generated by
// projects/hipdnn/tools/IngestorGenerator/tools/make_gfx942_conv_wgrad_aot_test_vectors.py from
// configs/gfx942_conv_wgrad_aot_{fp16,bf16}.instances.json): every catalog instance,
// decoded through parseAotInstance exactly as the native pack reads a descriptor, planned
// on a seeded synthetic problem set and compared against the rocKE adapter's own plan
// digest. Supersedes PlansMatchTheAdapterOverTheGoldenTable / OnePlanPerFamilySerializes-
// AsTheAdapterDoes's hand-built instances with the catalog hipDNN actually ships.
// ---------------------------------------------------------------------------------------

TEST(TestGfx942ConvWgradGeometry, LaunchBuffersMustBeBackedAlignedAndDistinct)
{
    const std::array<int64_t, 3> bytes{4096, 4096, 1024};
    const std::array<uintptr_t, 3> good{0x10000, 0x20000, 0x30000};
    EXPECT_FALSE(wgrad::launchBuffersRefusal(good, bytes, 0x40000, true));
    // No workspace is needed when the plan has none, even a null one.
    EXPECT_FALSE(wgrad::launchBuffersRefusal(good, bytes, 0, false));
    for(size_t i = 0; i < good.size(); ++i)
    {
        auto null = good;
        null[i] = 0;
        EXPECT_TRUE(wgrad::launchBuffersRefusal(null, bytes, 0x40000, true)) << i;
        auto misaligned = good;
        misaligned[i] += 8;
        EXPECT_TRUE(wgrad::launchBuffersRefusal(misaligned, bytes, 0x40000, true)) << i;
    }
    // dW starting inside X's range, and X overlapping dY's tail.
    EXPECT_TRUE(wgrad::launchBuffersRefusal({0x10000, 0x20000, 0x20800}, bytes, 0x40000, true));
    EXPECT_TRUE(wgrad::launchBuffersRefusal({0x10000, 0x10ff0, 0x30000}, bytes, 0x40000, true));
    EXPECT_TRUE(wgrad::launchBuffersRefusal(good, bytes, 0, true));
    EXPECT_TRUE(wgrad::launchBuffersRefusal(good, bytes, 0x40008, true));
}

TEST(TestGfx942ConvWgradGeometry, EveryCatalogInstanceParses)
{
    for(const auto* dtype : {"fp16", "bf16"})
    {
        size_t helpers = 0;
        size_t implicitCount = 0;
        std::map<std::string, size_t> directByVariant;
        for(const auto& entry : catalog::catalog(dtype))
        {
            ASSERT_TRUE(entry.instance) << entry.text("instance_id");
            EXPECT_EQ(entry.instance->implicit.has_value(), entry.integer("kernel_family") == 0);
            if(entry.isHelper())
            {
                ++helpers;
            }
            else if(entry.integer("kernel_family") == 0)
            {
                ++implicitCount;
            }
            else
            {
                ++directByVariant[entry.text("direct_variant")];
            }
        }
        // The gfx942 catalog (gfx942_wgrad.json: the brad-corpus reduction, the depthwise
        // gap instances and their generated other-dtype twins, the transpose-pack (kgroup)
        // kernels that beat the reduced catalog by more than 5% on a wgrad corpus graph, the
        // f64-accumulator (acc_f64) kernels of the longest reductions, and the helpers its
        // pipelines launch): fp16 is 58 implicit GEMM and the two-stage Stage 2; bf16 is 50
        // implicit GEMM, 1 direct_wgrad_dw_cols and its fold and the two Stage 2 reductions.
        // These track the catalog: a re-pruned one updates them (and
        // test_make_gfx942_conv_wgrad_aot_config.py's).
        const bool fp16 = std::string_view(dtype) == "fp16";
        EXPECT_EQ(implicitCount, fp16 ? 58U : 50U) << dtype;
        EXPECT_EQ(helpers, fp16 ? 1U : 3U) << dtype;
        size_t directTotal = 0;
        for(const auto& [variant, count] : directByVariant)
        {
            directTotal += count;
        }
        EXPECT_EQ(directTotal, fp16 ? 0U : 1U) << dtype;
        EXPECT_EQ(directByVariant["direct_wgrad_dw_cols"], directTotal) << dtype;
        EXPECT_EQ(catalog::catalog(dtype).size(), fp16 ? 59U : 54U) << dtype;
    }
}

// A two-stage slice sums at most TWO_STAGE_NUMERICS_CHAIN reduction rows: the floor is the
// fewest such slices, capped at TWO_STAGE_NUMERICS_MAX_SPLIT_K, and the resolved degree is
// the CK formula's raised to that floor, then held to the z budget. Python's
// gfx942_two_stage_numerics_floor test pins the same boundaries.
TEST(TestGfx942ConvWgradGeometry, TheTwoStageNumericsFloorHoldsEachSliceToTheMeasuredChain)
{
    EXPECT_EQ(wgrad::TWO_STAGE_NUMERICS_CHAIN, 2048);
    EXPECT_EQ(wgrad::TWO_STAGE_NUMERICS_MAX_SPLIT_K, 1024);
    EXPECT_EQ(wgrad::twoStageNumericsFloor(0), 1);
    EXPECT_EQ(wgrad::twoStageNumericsFloor(1), 1);
    EXPECT_EQ(wgrad::twoStageNumericsFloor(2048), 1);
    EXPECT_EQ(wgrad::twoStageNumericsFloor(2049), 2);
    EXPECT_EQ(wgrad::twoStageNumericsFloor(4096), 2);
    EXPECT_EQ(wgrad::twoStageNumericsFloor(4097), 3);
    EXPECT_EQ(wgrad::twoStageNumericsFloor(int64_t{2048} * 1023 + 1), 1024);
    EXPECT_EQ(wgrad::twoStageNumericsFloor(int64_t{2048} * 1024), 1024);
    EXPECT_EQ(wgrad::twoStageNumericsFloor(int64_t{2048} * 1024 + 1), 1024);
    EXPECT_EQ(wgrad::twoStageNumericsFloor(int64_t{2048} * 4096), 1024);

    const auto parsed = wgrad::parseAotInstance(twoStageMetadata());
    ASSERT_TRUE(parsed && parsed->implicit && parsed->implicit->twoStage);
    const auto& instance = *parsed->implicit;
    const auto threads = instance.warpM * instance.warpN * wgrad::WAVE_SIZE;
    // The degree the CK formula requests for @p p, before the floor.
    const auto requested = [&](const Problem& p, const wgrad::Geometry& g) {
        const auto gridGroups = std::max<int64_t>(1, p.groups / instance.groupMerge);
        return wgrad::ckFormulaSplitK(g.kpg * instance.groupMerge,
                                      p.y * p.x * g.cpg * instance.groupMerge,
                                      p.n * g.ho * g.wo,
                                      instance.tileM,
                                      instance.tileN,
                                      gridGroups,
                                      threads);
    };
    // Dense 1x1 problems over n x hi x wi pixels: on each side of a chain boundary the
    // resolved degree is the larger of the CK request and the floor.
    size_t raised = 0;
    for(const auto& [n, hw] : std::vector<std::pair<int64_t, int64_t>>{
            {2, 32}, {2, 33}, {8, 64}, {8, 65}, {32, 128}, {16, 256}, {1, 1449}})
    {
        const Problem p{n, 128, 128, hw, hw, 1, 1, 1, 1, 0, 0, 1, 1, 1, FP16};
        const auto g = wgrad::deriveGeometry(p);
        ASSERT_TRUE(g) << describe(p);
        const auto floor = wgrad::twoStageNumericsFloor(n * hw * hw);
        const auto ck = requested(p, *g);
        const auto resolved = wgrad::resolveTwoStageSplitK(p, *g, instance);
        ASSERT_TRUE(resolved) << describe(p);
        EXPECT_EQ(*resolved, std::max(ck, floor)) << describe(p);
        raised += floor > ck ? 1 : 0;
    }
    EXPECT_GT(raised, 0U) << "no case where the floor raises the CK request";
    // An f64-accumulator instance takes the CK request as it is: its slices' length does
    // not bound its error.
    auto f64 = instance;
    f64.accF64 = true;
    for(const auto& [n, hw] :
        std::vector<std::pair<int64_t, int64_t>>{{8, 65}, {32, 128}, {16, 256}, {1, 1449}})
    {
        const Problem p{n, 128, 128, hw, hw, 1, 1, 1, 1, 0, 0, 1, 1, 1, FP16};
        const auto g = wgrad::deriveGeometry(p);
        ASSERT_TRUE(g) << describe(p);
        EXPECT_EQ(wgrad::resolveTwoStageSplitK(p, *g, f64),
                  std::optional<int64_t>(requested(p, *g)))
            << describe(p);
    }
    // 1449 x 1449 pixels pass 2048 * 1024 rows: the floor stops at its cap.
    EXPECT_EQ(wgrad::twoStageNumericsFloor(int64_t{1449} * 1449), 1024);

    // A z budget below the floor refuses the instance rather than clamp the floor, which
    // would leave slices longer than the chain: 128 groups leave 65535 / 128 = 511 slices.
    ASSERT_EQ(wgrad::MAX_GRID_DIM_Z / 128, 511);
    const Problem grouped{1, 128, 128, 1500, 1500, 1, 1, 1, 1, 0, 0, 1, 1, 128, FP16};
    const auto g = wgrad::deriveGeometry(grouped);
    ASSERT_TRUE(g);
    ASSERT_EQ(wgrad::twoStageNumericsFloor(int64_t{1500} * 1500), 1024);
    EXPECT_EQ(wgrad::resolveTwoStageSplitK(grouped, *g, instance), std::nullopt);
    // At the boundary: 2048 * 511 rows need 511 slices, within the budget; one row more
    // needs 512.
    const Problem atBudget{1, 128, 128, 511, 2048, 1, 1, 1, 1, 0, 0, 1, 1, 128, FP16};
    const auto gAt = wgrad::deriveGeometry(atBudget);
    ASSERT_TRUE(gAt);
    EXPECT_EQ(wgrad::resolveTwoStageSplitK(atBudget, *gAt, instance), std::optional<int64_t>(511));
    const Problem pastBudget{
        1, 128, 128, 1, int64_t{2048} * 511 + 1, 1, 1, 1, 1, 0, 0, 1, 1, 128, FP16};
    const auto gPast = wgrad::deriveGeometry(pastBudget);
    ASSERT_TRUE(gPast);
    EXPECT_EQ(wgrad::resolveTwoStageSplitK(pastBudget, *gPast, instance), std::nullopt);
}

// batchSliceImages sizes its slices from one image's Geometry::tensorBytes: every problem
// past the i32 ABI whose one image fits is sliced, and every slice size it returns derives.
// A slicer whose per-image size drifts from deriveGeometry's refuses some of them and fails
// here (the gfx950 geometry's EverySliceSizeDerives checks the same).
TEST(TestGfx942ConvWgradGeometry, EverySliceSizeDerives)
{
    size_t sliced = 0;
    for(const int64_t n : {2, 3, 7, 32, 257})
    {
        for(const int64_t hw : {64, 255, 768, 1024})
        {
            for(const int64_t c : {1, 3, 64, 100, 512})
            {
                for(const int64_t k : {1, 64, 1000})
                {
                    for(const int64_t stride : {1, 2})
                    {
                        const Problem p{n, c, k, hw, hw, 3, 3, stride, stride, 1, 1, 1, 1, 1, FP16};
                        auto one = p;
                        one.n = 1;
                        // Past the ABI as a whole while one image fits: sliced, always.
                        const bool sliceable
                            = !wgrad::deriveGeometry(p) && wgrad::deriveGeometry(one);
                        const auto images = wgrad::batchSliceImages(p);
                        EXPECT_EQ(images.has_value(), sliceable)
                            << n << " " << hw << " " << c << " " << k << " " << stride;
                        if(!images)
                        {
                            continue;
                        }
                        ++sliced;
                        ASSERT_GE(*images, 1);
                        ASSERT_LT(*images, n);
                        auto slice = p;
                        slice.n = *images;
                        EXPECT_TRUE(wgrad::deriveGeometry(slice))
                            << n << " " << hw << " " << c << " " << k << " " << stride;
                    }
                }
            }
        }
    }
    EXPECT_GT(sliced, 0U);
}

// A batch whose dY or X passes the i32 kernel ABI while one image fits runs as balanced
// batch slices: each slice's compute steps over its windows of dY and X, adding into one
// accumulator, and the helper steps once at the end.
TEST(TestGfx942ConvWgradGeometry, ABatchPastTheI32AbiRunsAsBatchSlices)
{
    // 768 x 768 x 256 channels: 288 MiB per image, 7 images within the ABI.
    Problem whole{8, 256, 256, 768, 768, 3, 3, 1, 1, 1, 1, 1, 1, 1, ElementType::BF16};
    EXPECT_FALSE(wgrad::deriveGeometry(whole));
    ASSERT_EQ(wgrad::batchSliceImages(whole), 4);
    // A batch that fits, or one image that does not, takes no slices.
    auto fits = whole;
    fits.n = 4;
    EXPECT_EQ(wgrad::batchSliceImages(fits), std::nullopt);
    auto huge = whole;
    huge.c = 2048;
    EXPECT_EQ(wgrad::batchSliceImages(huge), std::nullopt);
    const int64_t image = int64_t{768} * 768 * 256 * 2;
    size_t sliced = 0;
    for(const auto& entry : catalog::catalog("bf16"))
    {
        if(entry.isHelper())
        {
            continue;
        }
        const auto slicePlan = wgrad::instancePlan(fits, *entry.instance);
        const auto plan = wgrad::batchSplitPlan(whole, *entry.instance);
        if(!plan)
        {
            continue;
        }
        ASSERT_TRUE(slicePlan) << entry.text("instance_id");
        ++sliced;
        EXPECT_EQ(plan->launched.n, 8);
        EXPECT_TRUE(plan->zeroDw != plan->zeroWs) << entry.text("instance_id");
        EXPECT_EQ(plan->workspaces.size(), slicePlan->workspaces.size());
        // The slice's compute steps twice, then its helper steps once.
        size_t compute = 0;
        while(compute < slicePlan->steps.size()
              && slicePlan->steps[compute].kernel == wgrad::PlanKernel::SELF)
        {
            ++compute;
        }
        ASSERT_EQ(plan->steps.size(), slicePlan->steps.size() + compute);
        for(size_t s = 0; s < 2; ++s)
        {
            for(size_t i = 0; i < compute; ++i)
            {
                const auto& step = plan->steps[s * compute + i];
                ASSERT_TRUE(step.window);
                EXPECT_EQ(step.values, slicePlan->steps[i].values);
                EXPECT_EQ((*step.window)[0], static_cast<int64_t>(s) * 4 * image);
                EXPECT_EQ((*step.window)[1], 4 * image);
                EXPECT_EQ((*step.window)[2], static_cast<int64_t>(s) * 4 * image);
                EXPECT_EQ((*step.window)[3], 4 * image);
            }
        }
        for(size_t i = 2 * compute; i < plan->steps.size(); ++i)
        {
            EXPECT_FALSE(plan->steps[i].window);
            EXPECT_NE(plan->steps[i].kernel, wgrad::PlanKernel::SELF);
        }
    }
    EXPECT_GT(sliced, 0U);
    // A one-stage instance never runs sliced: unsplit it stores (not adds) its dW, split
    // it rounds dW once per split in its packed 16-bit atomics.
    size_t oneStage = 0;
    for(const auto& entry : catalog::catalog("bf16"))
    {
        if(entry.isHelper() || !entry.instance || !entry.instance->implicit
           || entry.instance->implicit->twoStage)
        {
            continue;
        }
        ++oneStage;
        EXPECT_FALSE(wgrad::batchSplitPlan(whole, *entry.instance)) << entry.text("instance_id");
    }
    EXPECT_GT(oneStage, 0U);
}

/// An fp32 dW: the direct pipelines that add atomically into a zeroed fp32 dW (direct_wgrad
/// and _tiled: one launch, no workspace) run the batch as slices into that dW, each slice's
/// launch over its window of dY and X, with no helper step. The shipped catalog holds no
/// such instance today, so the instances are the serialized cases'.
TEST(TestGfx942ConvWgradGeometry, ABatchPastTheI32AbiAddsAtomicallyIntoADwAccumulator)
{
    // 768 x 768 x 256 channels: 288 MiB per image, 7 images within the ABI.
    const Problem whole{8, 256, 256, 768, 768, 3, 3, 1, 1, 1, 1, 1, 1, 1, FP16, true};
    ASSERT_EQ(wgrad::batchSliceImages(whole), 4);
    auto fits = whole;
    fits.n = 4;
    const int64_t image = int64_t{768} * 768 * 256 * 2;
    size_t atomic = 0;
    for(const auto& c : serializedCases())
    {
        if(!c.instance.direct || wgrad::isFoldedVariant(c.instance.direct->variant))
        {
            continue;
        }
        ++atomic;
        const auto slicePlan = wgrad::instancePlan(fits, c.instance);
        const auto plan = wgrad::batchSplitPlan(whole, c.instance);
        ASSERT_TRUE(slicePlan) << c.family;
        ASSERT_TRUE(plan) << c.family;
        EXPECT_TRUE(plan->zeroDw) << c.family;
        EXPECT_FALSE(plan->zeroWs) << c.family;
        EXPECT_TRUE(plan->workspaces.empty()) << c.family;
        ASSERT_EQ(slicePlan->steps.size(), 1U) << c.family;
        ASSERT_EQ(plan->steps.size(), 2U) << c.family;
        for(size_t s = 0; s < 2; ++s)
        {
            const auto& step = plan->steps[s];
            EXPECT_EQ(step.kernel, wgrad::PlanKernel::SELF) << c.family;
            EXPECT_EQ(step.buffers[2], wgrad::Buffer::DW) << c.family;
            ASSERT_TRUE(step.window) << c.family;
            EXPECT_EQ(step.values, slicePlan->steps[0].values) << c.family;
            EXPECT_EQ((*step.window)[0], static_cast<int64_t>(s) * 4 * image) << c.family;
            EXPECT_EQ((*step.window)[1], 4 * image) << c.family;
            EXPECT_EQ((*step.window)[2], static_cast<int64_t>(s) * 4 * image) << c.family;
            EXPECT_EQ((*step.window)[3], 4 * image) << c.family;
        }
        // A 16-bit dW goes through the fp32 workspace and its cast instead.
        auto half = whole;
        half.dwFloat = false;
        const auto halfPlan = wgrad::batchSplitPlan(half, c.instance);
        ASSERT_TRUE(halfPlan) << c.family;
        EXPECT_TRUE(halfPlan->zeroWs && !halfPlan->zeroDw) << c.family;
        EXPECT_EQ(halfPlan->steps.size(), 3U) << c.family;
    }
    EXPECT_EQ(atomic, 2U);
}

TEST(TestGfx942ConvWgradGeometry, PlansMatchTheAdapterOverTheCatalog)
{
    // gfx942_conv_wgrad_aot_plan over every catalog instance of the problem's dtype: the
    // same instances serve, and their plans fold to the adapter's digest. On a digest
    // mismatch, make_gfx942_conv_wgrad_aot_test_vectors.py's render() names each serving plan's
    // digest. The fold helper never serves a problem on its own (it is loaded by its
    // folded pipeline's handler, not matched), so it is excluded here exactly as the
    // adapter excludes it (gfx942_conv_wgrad_aot_plan's HELPER_REFUSAL).
    std::map<std::string, size_t> servedByFamily;
    for(const auto& row : vectors::servedMatrix())
    {
        const auto problem = catalog::toProblem(row.problem, row.dtype);
        const auto& entries = catalog::catalog(row.dtype);
        ASSERT_EQ(std::string_view(row.served).size(), entries.size());
        uint64_t folded = 0xCBF29CE484222325ULL;
        for(size_t i = 0; i < entries.size(); ++i)
        {
            const auto& entry = entries[i];
            const bool expected = row.served[i] == '1';
            const auto plan
                = entry.isHelper() ? std::nullopt : wgrad::instancePlan(problem, *entry.instance);
            EXPECT_EQ(plan.has_value(), expected)
                << entry.text("direct_variant") << " " << entry.text("instance_id") << " on "
                << describe(problem) << " " << row.dtype;
            if(!plan)
            {
                continue;
            }
            const auto digest = wgrad::planDigest(*plan);
            for(int byte = 0; byte < 8; ++byte)
            {
                folded ^= (digest >> (8 * byte)) & 0xFFU;
                folded *= 0x100000001B3ULL;
            }
            ++servedByFamily[entry.integer("kernel_family") == 0 ? std::string("implicit")
                                                                 : entry.text("direct_variant")];
        }
        EXPECT_EQ(folded, row.digest) << describe(problem) << " " << row.dtype;
    }
    // Implicit GEMM and the one direct pipeline the catalog ships are among the served rows.
    for(const auto* family : {"implicit", "direct_wgrad_dw_cols"})
    {
        EXPECT_GT(servedByFamily[family], 0U) << family;
    }
}

TEST(TestGfx942ConvWgradGeometry, FullPlansMatchTheAdapter)
{
    // One full plan per instance kind the catalog ships (one-stage, two-stage, direct).
    ASSERT_GE(vectors::fullPlans().size(), 3U);
    for(const auto& full : vectors::fullPlans())
    {
        const auto& row = vectors::servedMatrix()[full.row];
        const auto problem = catalog::toProblem(row.problem, row.dtype);
        const auto& entry = catalog::catalog(row.dtype)[full.instance];
        SCOPED_TRACE(entry.text("direct_variant") + " " + entry.text("instance_id") + " on "
                     + describe(problem));
        const auto plan = wgrad::instancePlan(problem, *entry.instance);
        ASSERT_TRUE(plan);
        EXPECT_EQ(wgrad::serializePlan(*plan), full.serialized);
    }
}

// ---------------------------------------------------------------------------------------
// The native symbols (registry, matcher, workspaceBytes / prepare lockstep)
// ---------------------------------------------------------------------------------------

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

using namespace hip_kernel_provider::kernel_ingestor_engine::testing;
using namespace hipdnn_plugin_sdk::ingestor;
namespace data_objects = hipdnn_flatbuffers_sdk::data_objects;

constexpr PackSymbols GFX942_CONV_WGRAD_AOT{"hipkernel:Gfx942ConvWgradAot",
                                            "hipkernel.gfx942_conv_wgrad_aot.graph_match",
                                            "",
                                            "hipkernel.gfx942_conv_wgrad_aot.kernel_match",
                                            "hipkernel.gfx942_conv_wgrad_aot.score",
                                            "hipkernel.gfx942_conv_wgrad_aot.dispatch",
                                            "gfx942_conv_wgrad.x.uid",
                                            "gfx942_conv_wgrad.dy.uid",
                                            "gfx942_conv_wgrad.dw.uid"};

/// A ConvolutionWrwAttributes graph of @p p: X (uid 1), dY (uid 2), dW (uid 3), packed
/// NHWC, dW of the activation dtype or fp32; each tensor @p nchw marks (0 X, 1 dY, 2 dW)
/// stored packed NCHW instead.
flatbuffers::FlatBufferBuilder
    buildWgradGraph(const Problem& p, bool dwFloat, const std::array<bool, 3>& nchw)
{
    const auto g = wgrad::deriveGeometry(p);
    const auto dtype
        = p.dtype == BF16 ? data_objects::DataType::BFLOAT16 : data_objects::DataType::HALF;
    const auto nhwc = [](int64_t n, int64_t c, int64_t h, int64_t w) {
        return std::pair{std::vector<int64_t>{n, c, h, w},
                         std::vector<int64_t>{h * w * c, 1, w * c, c}};
    };
    const std::array<std::pair<std::vector<int64_t>, std::vector<int64_t>>, 3> shapes{
        nhwc(p.n, p.c, p.hi, p.wi), nhwc(p.n, p.k, g->ho, g->wo), nhwc(p.k, g->cpg, p.y, p.x)};
    flatbuffers::FlatBufferBuilder builder;
    std::vector<flatbuffers::Offset<data_objects::TensorAttributes>> tensors;
    for(size_t i = 0; i < shapes.size(); ++i)
    {
        const auto& d = shapes[i].first;
        const auto dims = builder.CreateVector(d);
        const auto strides = builder.CreateVector(
            nchw[i] ? std::vector<int64_t>{d[1] * d[2] * d[3], d[2] * d[3], d[3], 1}
                    : shapes[i].second);
        data_objects::TensorAttributesBuilder tensorBuilder(builder);
        tensorBuilder.add_uid(static_cast<int64_t>(i + 1));
        tensorBuilder.add_data_type(i == 2 && dwFloat ? data_objects::DataType::FLOAT : dtype);
        tensorBuilder.add_dims(dims);
        tensorBuilder.add_strides(strides);
        tensorBuilder.add_virtual_(false);
        tensorBuilder.add_alignment(16);
        tensors.push_back(tensorBuilder.Finish());
    }
    const std::vector<int64_t> stride{p.strideH, p.strideW};
    const std::vector<int64_t> dilation{p.dilationH, p.dilationW};
    const std::vector<int64_t> padding{p.padH, p.padW};
    const auto attributes = data_objects::CreateConvolutionWrwAttributesDirect(
                                builder,
                                1,
                                2,
                                3,
                                &padding,
                                &padding,
                                &stride,
                                &dilation,
                                data_objects::ConvMode::CROSS_CORRELATION)
                                .Union();
    const std::vector<flatbuffers::Offset<data_objects::Node>> nodes{
        data_objects::CreateNodeDirect(builder,
                                       "gfx942_conv_wgrad_test",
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

/// buildWgradGraph with tensor @p nchw (0 X, 1 dY, 2 dW), if any, stored packed NCHW.
flatbuffers::FlatBufferBuilder
    buildWgradGraph(const Problem& p, bool dwFloat, std::optional<size_t> nchw = std::nullopt)
{
    std::array<bool, 3> mask{};
    if(nchw)
    {
        mask.at(*nchw) = true;
    }
    return buildWgradGraph(p, dwFloat, mask);
}

GraphFixture wgradFixture(const Problem& p, bool dwFloat)
{
    DeviceProperties properties;
    properties.gcnArchName = "gfx942";
    properties.warpSize = 64;
    return GraphFixture(buildWgradGraph(p, dwFloat), properties);
}

DescriptorId idOf(uint32_t value, uint8_t tag)
{
    DescriptorId id{};
    id[0] = tag;
    id[15] = static_cast<uint8_t>(value);
    return id;
}

/// Kernel @p id of the engine (dispatch) @p engine, in a pack of its own: the shipped
/// catalog shards instances and helpers into separate packs of one dispatch.
KernelDefinition
    kernelOf(const Metadata& metadata, uint32_t id, uint8_t engine, const std::string& archive = "")
{
    KernelDefinition kernel;
    kernel.kernelId = idOf(id, engine);
    kernel.packId = idOf(id, static_cast<uint8_t>(engine + 1));
    kernel.dispatchId = idOf(0, engine);
    kernel.source.kind = KernelSourceKind::KPACK;
    kernel.source.library = archive;
    kernel.name = "gfx942_conv_wgrad_aot_test_" + std::to_string(id);
    for(const auto& [name, value] : metadata.fields)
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

/// Runs the pack's KernelPrepareFn over @p kernels as the engine's shared state does at
/// load, which also files each helper for its engine.
void prepareAll(std::vector<KernelDefinition>& kernels)
{
    hip_kernel_provider::kernel_ingestor_engine::registerNativeIngestorSymbols();
    const auto prepareFn
        = KernelPrepareRegistry::tryResolve(std::string(GFX942_CONV_WGRAD_AOT.kernelMatcher));
    ASSERT_NE(prepareFn, nullptr);
    for(auto& kernel : kernels)
    {
        kernel.prepared = prepareFn(kernel);
        kernel.preparedBy = prepareFn;
    }
}

/// What prepare() did with @p kernel: refused it against the contract (the message), or
/// got past the plan to code loading, which a descriptor naming no archive cannot do.
std::optional<std::string> prepareRefusal(const IKernelDispatchHandler<Handle>& handler,
                                          const GraphFixture& fixture,
                                          const BoundTokens& bound,
                                          const KernelDefinition& kernel)
{
    try
    {
        handler.prepare(fixture.context(), bound, kernel);
        ADD_FAILURE() << "preparation loaded a kernel from an empty archive path";
        return std::nullopt;
    }
    catch(const std::exception& error)
    {
        std::string message = error.what();
        if(message.find("convolution contract") != std::string::npos
           || message.find("helper") != std::string::npos)
        {
            return message;
        }
        return std::nullopt;
    }
}

TEST(TestGfx942ConvWgradNative, GraphMatcherBindsTheWrwTensorsAndRefusesOtherNodes)
{
    const Problem dense3x3{2, 64, 64, 28, 28, 3, 3, 1, 1, 1, 1, 1, 1, 1, FP16};
    const auto fixture = wgradFixture(dense3x3, false);
    const auto bound = matchesGraph(GFX942_CONV_WGRAD_AOT, fixture.context());
    ASSERT_TRUE(bound);
    EXPECT_EQ(tryGetBoundInt(*bound, GFX942_CONV_WGRAD_AOT.inputAToken), std::optional<int64_t>(1));
    EXPECT_EQ(tryGetBoundInt(*bound, GFX942_CONV_WGRAD_AOT.inputBToken), std::optional<int64_t>(2));
    EXPECT_EQ(tryGetBoundInt(*bound, GFX942_CONV_WGRAD_AOT.outputToken), std::optional<int64_t>(3));
    EXPECT_TRUE(matchesGraph(GFX942_CONV_WGRAD_AOT, wgradFixture(dense3x3, true).context()));
    // Another architecture.
    DeviceProperties gfx950;
    gfx950.gcnArchName = "gfx950";
    gfx950.warpSize = 64;
    EXPECT_FALSE(matchesGraph(GFX942_CONV_WGRAD_AOT,
                              GraphFixture(buildWgradGraph(dense3x3, false), gfx950).context()));
}

// A packed NCHW X or dY, or a packed KCYX 16-bit dW, is served through an NHWC copy: the
// problem token records each operand's layout (dY, X, dW). An fp32 dW is KYXC only.
TEST(TestGfx942ConvWgradNative, GraphMatcherAcceptsPackedNchwOperandsAndBindsTheirLayouts)
{
    const Problem dense3x3{2, 64, 64, 28, 28, 3, 3, 1, 1, 1, 1, 1, 1, 1, FP16};
    DeviceProperties properties;
    properties.gcnArchName = "gfx942";
    properties.warpSize = 64;
    // buildWgradGraph's tensor index (X, dY, dW) -> its slot in the token's layouts.
    constexpr std::array<size_t, 3> SLOT{1, 0, 2};
    for(size_t tensor = 0; tensor < 3; ++tensor)
    {
        for(const bool dwFloat : {false, true})
        {
            const GraphFixture fixture(buildWgradGraph(dense3x3, dwFloat, tensor), properties);
            const auto bound = matchesGraph(GFX942_CONV_WGRAD_AOT, fixture.context());
            if(dwFloat && tensor == 2)
            {
                EXPECT_FALSE(bound) << "fp32 KCYX dW";
                continue;
            }
            ASSERT_TRUE(bound) << "tensor " << tensor << (dwFloat ? " fp32 dW" : "");
            const auto values
                = std::get<std::vector<int64_t>>(bound->at("_gfx942_conv_wgrad.problem"));
            ASSERT_EQ(values.size(), 22U);
            for(size_t slot = 0; slot < 3; ++slot)
            {
                EXPECT_EQ(values[19 + slot], slot == SLOT[tensor] ? 1 : 0)
                    << "tensor " << tensor << " slot " << slot;
            }
        }
    }
}

TEST(TestGfx942ConvWgradNative, WorkspaceBytesAndPrepareRefuseInLockstep)
{
    const auto oneStage = implicitMetadata();
    std::vector<KernelDefinition> kernels{kernelOf(oneStage, 1, 70),
                                          kernelOf(twoStageMetadata(), 2, 70),
                                          kernelOf(dwMetadata(), 3, 70),
                                          kernelOf(foldMetadata(9), 4, 70),
                                          // The same depthwise instance in an engine
                                          // with its fold but not its cast.
                                          kernelOf(dwMetadata(), 5, 72),
                                          kernelOf(wsReduceMetadata(8), 6, 70),
                                          // The same two-stage instance in an engine
                                          // without its Stage 2.
                                          kernelOf(twoStageMetadata(), 7, 72),
                                          // The one-slab Stage 2: a direct pipeline's
                                          // cast into a 16-bit dW.
                                          kernelOf(wsReduceMetadata(1), 8, 70),
                                          // A fold beside the same depthwise instance in
                                          // an engine without its cast.
                                          kernelOf(foldMetadata(9), 9, 72),
                                          // The same depthwise instance in an engine
                                          // without its fold.
                                          kernelOf(dwMetadata(), 10, 74)};
    prepareAll(kernels);
    const auto& handler = dispatchHandler(GFX942_CONV_WGRAD_AOT);

    const Problem dense3x3{2, 64, 64, 28, 28, 3, 3, 1, 1, 1, 1, 1, 1, 1, FP16};
    const Problem depthwise{4, 64, 64, 56, 56, 3, 3, 1, 1, 1, 1, 1, 1, 64, FP16};
    struct Case
    {
        const char* what;
        Problem problem;
        bool dwFloat;
        size_t kernel;
        bool served;
        size_t workspace;
    };
    const std::vector<Case> cases{
        {"one-stage implicit", dense3x3, false, 0, true, 0},
        // groups * ws_replicas * kpg * Y * X * cpg f32.
        {"two-stage implicit", dense3x3, false, 1, true, size_t{8} * 64 * 576 * 4},
        {"two-stage without its Stage 2", dense3x3, false, 6, false, 0},
        {"the Stage 2 itself", dense3x3, false, 5, false, 0},
        {"two-stage on an fp32 dW", dense3x3, true, 1, false, 0},
        {"implicit on an fp32 dW", dense3x3, true, 0, false, 0},
        {"depthwise with its fold", depthwise, true, 2, true, 129024},
        // The slots, then the fp32 dW (C * 9 f32) at the next 256-byte boundary.
        {"depthwise cast into a 16-bit dW", depthwise, false, 2, true, 129024 + 64 * 9 * 4},
        {"depthwise without its cast", depthwise, false, 4, false, 0},
        {"depthwise with its fold but not its cast", depthwise, true, 4, true, 129024},
        {"the cast itself", depthwise, false, 7, false, 0},
        {"depthwise without its fold", depthwise, true, 9, false, 0},
        {"the fold itself", depthwise, true, 3, false, 0},
        {"depthwise on a dense graph", dense3x3, true, 2, false, 0},
    };
    for(const auto& c : cases)
    {
        const auto fixture = wgradFixture(c.problem, c.dwFloat);
        const auto bound = matchesGraph(GFX942_CONV_WGRAD_AOT, fixture.context());
        ASSERT_TRUE(bound) << c.what;
        const auto& kernel = kernels[c.kernel];
        // The matcher, workspaceBytes() and prepare() take one path (aotKernelPlan), so
        // each refusal is all three's and each admission all three's.
        EXPECT_EQ(matchesKernel(GFX942_CONV_WGRAD_AOT, fixture.context(), kernel, *bound), c.served)
            << c.what;
        EXPECT_EQ(handler.workspaceBytes(fixture.context(), *bound, kernel), c.workspace) << c.what;
        const auto refusal = prepareRefusal(handler, fixture, *bound, kernel);
        EXPECT_EQ(!refusal.has_value(), c.served) << c.what << ": " << refusal.value_or("");
        const auto score = scoreKernel(GFX942_CONV_WGRAD_AOT, fixture.context(), kernel, *bound);
        if(c.served)
        {
            EXPECT_GT(score, 0.0) << c.what;
        }
        else
        {
            EXPECT_EQ(score, -1.0) << c.what;
        }
    }
    // A helper's refusal names the adapter's reason.
    const auto denseFixture = wgradFixture(dense3x3, false);
    const auto denseBound = matchesGraph(GFX942_CONV_WGRAD_AOT, denseFixture.context());
    ASSERT_TRUE(denseBound);
    const auto helperRefusal = prepareRefusal(handler, denseFixture, *denseBound, kernels[5]);
    ASSERT_TRUE(helperRefusal);
    EXPECT_NE(helperRefusal->find(std::string(wgrad::HELPER_REFUSAL)), std::string::npos)
        << *helperRefusal;
    // Bindings other than the graph matcher's are refused.
    auto otherBound = *denseBound;
    otherBound[std::string(GFX942_CONV_WGRAD_AOT.outputToken)] = int64_t{7};
    EXPECT_THROW(handler.prepare(denseFixture.context(), otherBound, kernels[0]),
                 hipdnn_plugin_sdk::HipdnnPluginException);
}

TEST(TestGfx942ConvWgradNative, AHelperLoadedAgainUnderAnotherIdStillServes)
{
    // An engine whose shared state is built again (e.g. from a rebuilt catalog whose fold
    // has another kernel id) files its helpers afresh: the entries of the released state
    // stop counting instead of leaving the key ambiguous.
    const Problem depthwise{4, 64, 64, 56, 56, 3, 3, 1, 1, 1, 1, 1, 1, 64, FP16};
    const auto fixture = wgradFixture(depthwise, true);
    const auto bound = matchesGraph(GFX942_CONV_WGRAD_AOT, fixture.context());
    ASSERT_TRUE(bound);
    {
        std::vector<KernelDefinition> first{kernelOf(dwMetadata(), 1, 76),
                                            kernelOf(foldMetadata(9), 2, 76)};
        prepareAll(first);
        EXPECT_TRUE(matchesKernel(GFX942_CONV_WGRAD_AOT, fixture.context(), first[0], *bound));
    }
    std::vector<KernelDefinition> second{kernelOf(dwMetadata(), 1, 76),
                                         kernelOf(foldMetadata(9), 3, 76)};
    prepareAll(second);
    EXPECT_TRUE(matchesKernel(GFX942_CONV_WGRAD_AOT, fixture.context(), second[0], *bound));
    // Two live folds under one key are still ambiguous, and serve nothing.
    std::vector<KernelDefinition> another{kernelOf(foldMetadata(9), 4, 76)};
    prepareAll(another);
    EXPECT_FALSE(matchesKernel(GFX942_CONV_WGRAD_AOT, fixture.context(), second[0], *bound));
}

/// The shipped catalog as the engine loads it: one dispatch, every kernel in the pack
/// make_gfx942_conv_wgrad_aot_config.shard_name(spec, "family") puts it in -- implicit GEMM in
/// {dtype}_implicit, each direct pipeline and each helper variant in {dtype}_{variant} --
/// so every helper sits in a pack other than its instance's.
TEST(TestGfx942ConvWgradNative, TheShippedPacksServeEveryPlannedInstance)
{
    const auto idOf16 = [](size_t value, uint8_t tag) {
        DescriptorId id{};
        id[0] = tag;
        id[14] = static_cast<uint8_t>(value >> 8);
        id[15] = static_cast<uint8_t>(value);
        return id;
    };
    constexpr uint8_t ENGINE = 0x90;
    std::map<std::string, std::vector<KernelDefinition>> byDtype;
    std::map<std::string, size_t> packs;
    size_t next = 0;
    for(const auto* dtype : {"fp16", "bf16"})
    {
        for(const auto& entry : catalog::catalog(dtype))
        {
            const auto shard
                = std::string(dtype) + "_"
                  + (entry.integer("kernel_family") == 0 ? std::string("implicit")
                                                         : entry.text("direct_variant"));
            const auto pack = packs.emplace(shard, packs.size()).first->second;
            KernelDefinition kernel;
            kernel.kernelId = idOf16(next++, ENGINE + 1);
            kernel.packId = idOf16(pack, ENGINE + 2);
            kernel.dispatchId = idOf16(0, ENGINE);
            kernel.source.kind = KernelSourceKind::KPACK;
            kernel.name = "gfx942_conv_wgrad_aot_" + entry.text("instance_id");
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
            byDtype[dtype].push_back(std::move(kernel));
        }
        prepareAll(byDtype[dtype]);
    }
    // The shards the catalog ships: implicit and the Stage 2 per dtype, plus bf16's
    // direct_wgrad_dw_cols and its fold.
    EXPECT_EQ(packs.size(), 6U);

    std::map<std::string, size_t> servedBySteps;
    for(const auto& row : vectors::servedMatrix())
    {
        const auto problem = catalog::toProblem(row.problem, row.dtype);
        const auto fixture = wgradFixture(problem, problem.dwFloat);
        const auto bound = matchesGraph(GFX942_CONV_WGRAD_AOT, fixture.context());
        const auto& kernels = byDtype.at(row.dtype);
        if(!bound)
        {
            // A problem outside the graph contract (a nonpositive dY, say) serves nothing.
            EXPECT_EQ(std::string(row.served).find('1'), std::string::npos) << describe(problem);
            continue;
        }
        const auto& entries = catalog::catalog(row.dtype);
        for(size_t i = 0; i < kernels.size(); ++i)
        {
            const bool expected = row.served[i] == '1';
            EXPECT_EQ(matchesKernel(GFX942_CONV_WGRAD_AOT, fixture.context(), kernels[i], *bound),
                      expected)
                << entries[i].text("direct_variant") << " " << entries[i].text("instance_id")
                << " on " << describe(problem) << " " << row.dtype
                << (problem.dwFloat ? " fp32 dW" : "");
            if(expected)
            {
                const auto plan = wgrad::instancePlan(problem, *entries[i].instance);
                ++servedBySteps[std::to_string(plan->steps.size())];
            }
        }
    }
    // One-, two- and three-step plans (a folded pipeline cast into a 16-bit dW) all serve.
    for(const auto* steps : {"1", "2", "3"})
    {
        EXPECT_GT(servedBySteps[steps], 0U) << steps;
    }
}

/// The tile-shaped NCHW transposes of gfx942_conv_wgrad_aot_nchw_transpose.kdp.json at
/// each width, in @p archive: metadata no instance contract describes, which the engine's
/// KernelPrepareFn files as transposes.
std::vector<KernelDefinition> transposeKernels(uint8_t engine, const std::string& archive)
{
    std::vector<KernelDefinition> out;
    for(const int64_t width : {1, 2, 4, 8})
    {
        auto m = baseMetadata();
        m.fields["kernel_family"] = int64_t{2};
        m.fields["direct_variant"] = std::string("nchw_transpose");
        m.fields["pipeline"] = std::string("tile");
        m.fields["layout"] = std::string("NCHW");
        m.fields["vector_size_a"] = width;
        m.fields["instance_id"] = "nchw_transpose_v" + std::to_string(width);
        out.push_back(kernelOf(m, 0x100U + static_cast<uint32_t>(width), engine, archive));
    }
    return out;
}

/// The engine's candidate filter (registered under the kernel matcher's symbol) applies the
/// numerics refusal of the bound problem: on the table's first problem, bound once all NHWC
/// and once all NCHW (the key leaves out the layouts), a listed kernel is dropped and an
/// unlisted one kept; when every candidate is listed, none is kept.
TEST(TestGfx942ConvWgradNative, TheCandidateFilterDropsTheListedKernelsOfTheBoundProblem)
{
    namespace refusal
        = hip_kernel_provider::kernel_ingestor_engine::gfx942_conv_wgrad_numerics_refusal;
    std::string key;
    for(const auto& [k, ids] : refusal::refused())
    {
        if(key.empty() || k < key)
        {
            key = k;
        }
    }
    ASSERT_FALSE(key.empty());
    std::vector<int64_t> fields;
    std::string dtype;
    std::string dw;
    std::stringstream stream(key);
    for(std::string field; std::getline(stream, field, ',');)
    {
        if(fields.size() < 14)
        {
            fields.push_back(std::stoll(field));
        }
        else if(dtype.empty())
        {
            dtype = field;
        }
        else
        {
            dw = field;
        }
    }
    ASSERT_EQ(fields.size(), 14U) << key;
    const Problem p{fields[0],
                    fields[1],
                    fields[2],
                    fields[3],
                    fields[4],
                    fields[5],
                    fields[6],
                    fields[7],
                    fields[8],
                    fields[9],
                    fields[10],
                    fields[11],
                    fields[12],
                    fields[13],
                    dtype == "bf16" ? BF16 : FP16,
                    dw == "f32"};
    ASSERT_EQ(refusal::problemKey(p), key);
    std::vector<std::string> listed(refusal::refused().at(key).begin(),
                                    refusal::refused().at(key).end());
    std::sort(listed.begin(), listed.end());

    std::vector<KernelDefinition> kernels(2);
    kernels[0].kernelId = hipdnn_flatbuffers_sdk::utilities::parseUuid(listed.front());
    kernels[1].kernelId = idOf(1, 90);
    ASSERT_EQ(refusal::refused().at(key).count(
                  hipdnn_plugin_sdk::ingestor::toString(kernels[1].kernelId)),
              0U);
    const std::vector<const KernelDefinition*> candidates{kernels.data(), &kernels[1]};
    std::vector<KernelDefinition> allListed(listed.size());
    std::vector<const KernelDefinition*> allCandidates;
    for(size_t i = 0; i < listed.size(); ++i)
    {
        allListed[i].kernelId = hipdnn_flatbuffers_sdk::utilities::parseUuid(listed[i]);
        allCandidates.push_back(&allListed[i]);
    }

    hip_kernel_provider::kernel_ingestor_engine::registerNativeIngestorSymbols();
    const auto filter = hipdnn_plugin_sdk::ingestor::CandidateFilterRegistry::resolve(
        std::string(GFX942_CONV_WGRAD_AOT.kernelMatcher));
    DeviceProperties properties;
    properties.gcnArchName = "gfx942";
    properties.warpSize = 64;
    for(const bool nchw : {false, true})
    {
        SCOPED_TRACE(nchw ? "all NCHW" : "all NHWC");
        const GraphFixture fixture(buildWgradGraph(p, p.dwFloat, {nchw, nchw, nchw}), properties);
        const auto bound = matchesGraph(GFX942_CONV_WGRAD_AOT, fixture.context());
        ASSERT_TRUE(bound);
        EXPECT_EQ(filter(fixture.context(), *bound, candidates), (std::vector<bool>{false, true}));
        EXPECT_EQ(filter(fixture.context(), *bound, allCandidates),
                  std::vector<bool>(allCandidates.size(), false));
    }
    // A problem the table does not list keeps every candidate.
    const auto other
        = wgradFixture(Problem{2, 64, 64, 28, 28, 3, 3, 1, 1, 1, 1, 1, 1, 1, FP16}, false);
    const auto otherBound = matchesGraph(GFX942_CONV_WGRAD_AOT, other.context());
    ASSERT_TRUE(otherBound);
    EXPECT_EQ(filter(other.context(), *otherBound, allCandidates),
              std::vector<bool>(allCandidates.size(), true));
}

// The engine's candidate filter applies the long-reduction rule to the bound problem: a
// single-stage instance goes from SINGLE_STAGE_NUMERICS_REDUCTION terms on, a two-stage
// one with f32 slice sums (plain or transpose-pack) from ACC_F64_REDUCTION on.
TEST(TestGfx942ConvWgradNative, TheCandidateFilterAppliesTheLongReductionRule)
{
    auto packedTwoStage = twoStageMetadata();
    packedTwoStage.fields["kgroup"] = int64_t{2};
    std::vector<KernelDefinition> kernels{kernelOf(implicitMetadata(), 1, 95),
                                          kernelOf(twoStageMetadata(), 2, 95),
                                          kernelOf(packedTwoStage, 3, 95)};
    prepareAll(kernels);
    const std::vector<const KernelDefinition*> candidates{&kernels[0], &kernels[1], &kernels[2]};
    const auto filter = hipdnn_plugin_sdk::ingestor::CandidateFilterRegistry::resolve(
        std::string(GFX942_CONV_WGRAD_AOT.kernelMatcher));
    const auto keepOn = [&](const Problem& p) {
        const auto fixture = wgradFixture(p, false);
        const auto bound = matchesGraph(GFX942_CONV_WGRAD_AOT, fixture.context());
        EXPECT_TRUE(bound);
        return bound ? filter(fixture.context(), *bound, candidates) : std::vector<bool>{};
    };
    // N * Ho * Wo: 2 * 28 * 28, 64 * 32 * 32 (>= 49152) and 2048 * 32 * 32 (>= 2097152).
    EXPECT_EQ(keepOn(Problem{2, 64, 64, 28, 28, 3, 3, 1, 1, 1, 1, 1, 1, 1, FP16}),
              (std::vector<bool>{true, true, true}));
    EXPECT_EQ(keepOn(Problem{64, 64, 64, 32, 32, 3, 3, 1, 1, 1, 1, 1, 1, 1, FP16}),
              (std::vector<bool>{false, true, true}));
    EXPECT_EQ(keepOn(Problem{2048, 64, 64, 32, 32, 3, 3, 1, 1, 1, 1, 1, 1, 1, FP16}),
              (std::vector<bool>{false, false, false}));
}

// The filter keeps the f32 two-stage kernels below ACC_F64_REDUCTION and only the
// f64-accumulator ones from it on.
TEST(TestGfx942ConvWgradNative, TheCandidateFilterOffersTheF64KernelsOnLongReductions)
{
    auto plain = twoStageMetadata();
    plain.fields["dtype"] = std::string("bf16");
    auto f64 = plain;
    f64.fields["acc_f64"] = int64_t{1};
    std::vector<KernelDefinition> kernels{kernelOf(plain, 1, 96), kernelOf(f64, 2, 96)};
    prepareAll(kernels);
    const std::vector<const KernelDefinition*> candidates{&kernels[0], &kernels[1]};
    const auto filter = hipdnn_plugin_sdk::ingestor::CandidateFilterRegistry::resolve(
        std::string(GFX942_CONV_WGRAD_AOT.kernelMatcher));
    const auto keepOn = [&](const Problem& p) {
        const auto fixture = wgradFixture(p, false);
        const auto bound = matchesGraph(GFX942_CONV_WGRAD_AOT, fixture.context());
        EXPECT_TRUE(bound);
        return bound ? filter(fixture.context(), *bound, candidates) : std::vector<bool>{};
    };
    // N * Ho * Wo: 64 * 32 * 32 (below 2097152) and 2048 * 32 * 32 (at it).
    EXPECT_EQ(keepOn(Problem{64, 64, 64, 32, 32, 3, 3, 1, 1, 1, 1, 1, 1, 1, BF16}),
              (std::vector<bool>{true, false}));
    EXPECT_EQ(keepOn(Problem{2048, 64, 64, 32, 32, 3, 3, 1, 1, 1, 1, 1, 1, 1, BF16}),
              (std::vector<bool>{false, true}));
}

/// NCHW operands run through NHWC copies in the caller's workspace, after the plan's own
/// regions, each copy aligned to 256 bytes; a kernel serves such a graph only where its
/// archive ships the transposes. A single-stage split-K instance (packed 16-bit atomics,
/// one rounding per split) serves the NHWC graph but no graph with an NCHW operand, as on
/// gfx950: at the split-K cap its dW misses the 16-bit tolerance on long reductions.
TEST(TestGfx942ConvWgradNative, NchwOperandsRunThroughNhwcCopiesAfterThePlansWorkspace)
{
    const std::string archive = "test_gfx942_conv_wgrad_nchw.kpack";
    auto atomic = implicitMetadata();
    atomic.fields["split_k"] = int64_t{2};
    std::vector<KernelDefinition> kernels{kernelOf(implicitMetadata(), 1, 80, archive),
                                          kernelOf(twoStageMetadata(), 2, 80, archive),
                                          kernelOf(wsReduceMetadata(8), 3, 80, archive),
                                          kernelOf(atomic, 4, 80, archive)};
    prepareAll(kernels);
    const auto& handler = dispatchHandler(GFX942_CONV_WGRAD_AOT);
    DeviceProperties properties;
    properties.gcnArchName = "gfx942";
    properties.warpSize = 64;

    const Problem dense3x3{2, 64, 64, 28, 28, 3, 3, 1, 1, 1, 1, 1, 1, 1, FP16};
    // dY and X are 2 x 64 x 28 x 28 16-bit (200704 bytes), dW 64 x 64 x 3 x 3 (73728).
    constexpr size_t ACTIVATION = 200704;
    constexpr size_t FILTER = 73728;
    // groups * ws_replicas * kpg * Y * X * cpg f32.
    constexpr size_t WS = size_t{8} * 64 * 576 * 4;
    const GraphFixture all(buildWgradGraph(dense3x3, false, {true, true, true}), properties);
    const GraphFixture dwOnly(buildWgradGraph(dense3x3, false, size_t{2}), properties);
    const GraphFixture xOnly(buildWgradGraph(dense3x3, false, size_t{0}), properties);
    const GraphFixture nhwc(buildWgradGraph(dense3x3, false), properties);
    const auto allBound = matchesGraph(GFX942_CONV_WGRAD_AOT, all.context());
    const auto dwBound = matchesGraph(GFX942_CONV_WGRAD_AOT, dwOnly.context());
    const auto xBound = matchesGraph(GFX942_CONV_WGRAD_AOT, xOnly.context());
    const auto nhwcBound = matchesGraph(GFX942_CONV_WGRAD_AOT, nhwc.context());
    ASSERT_TRUE(allBound && dwBound && xBound && nhwcBound);

    // No transpose in the archive yet: no NCHW graph is served.
    EXPECT_FALSE(matchesKernel(GFX942_CONV_WGRAD_AOT, all.context(), kernels[0], *allBound));
    EXPECT_EQ(handler.workspaceBytes(all.context(), *allBound, kernels[0]), 0U);
    EXPECT_TRUE(matchesKernel(GFX942_CONV_WGRAD_AOT, nhwc.context(), kernels[0], *nhwcBound));

    auto transposes = transposeKernels(80, archive);
    prepareAll(transposes);
    struct Case
    {
        const char* what;
        const GraphFixture& fixture;
        const BoundTokens& bound;
        size_t kernel;
        bool served;
        size_t workspace;
    };
    const std::vector<Case> cases{
        // dY at 0, X at 200704, dW at 401408.
        {"one-stage, all NCHW", all, *allBound, 0, true, 2 * ACTIVATION + FILTER},
        {"one-stage, KCYX dW", dwOnly, *dwBound, 0, true, FILTER},
        {"one-stage, NCHW X", xOnly, *xBound, 0, true, ACTIVATION},
        {"one-stage, NHWC", nhwc, *nhwcBound, 0, true, 0},
        // The copies follow the two-stage scratch (a 256-byte multiple).
        {"two-stage, all NCHW", all, *allBound, 1, true, WS + 2 * ACTIVATION + FILTER},
        {"two-stage, KCYX dW", dwOnly, *dwBound, 1, true, WS + FILTER},
        {"two-stage, NHWC", nhwc, *nhwcBound, 1, true, WS},
        {"packed atomic, all NCHW", all, *allBound, 3, false, 0},
        {"packed atomic, KCYX dW", dwOnly, *dwBound, 3, false, 0},
        {"packed atomic, NCHW X", xOnly, *xBound, 3, false, 0},
        {"packed atomic, NHWC", nhwc, *nhwcBound, 3, true, 0},
    };
    static_assert(WS % 256 == 0 && ACTIVATION % 256 == 0, "copies start where they end");
    for(const auto& c : cases)
    {
        const auto& kernel = kernels[c.kernel];
        EXPECT_EQ(matchesKernel(GFX942_CONV_WGRAD_AOT, c.fixture.context(), kernel, c.bound),
                  c.served)
            << c.what;
        EXPECT_EQ(handler.workspaceBytes(c.fixture.context(), c.bound, kernel), c.workspace)
            << c.what;
        const auto refusal = prepareRefusal(handler, c.fixture, c.bound, kernel);
        EXPECT_EQ(!refusal.has_value(), c.served) << c.what << ": " << refusal.value_or("");
    }
}

/// The staging both wgrad engines share (conv_nchw::stageWgrad): dY [N, K, Ho*Wo] and
/// X [N, C, Hi*Wi] transposed to NHWC, dW [K, C/G, Y*X] back from KYXC to KCYX, each copy
/// after the plan's workspace at the next 256-byte boundary.
TEST(TestGfx942ConvWgradNative, TheStagingLaysOutEachNchwCopyAfterTheWorkspace)
{
    using hip_kernel_provider::kernel_ingestor_engine::conv_aot::Layout;
    namespace conv_nchw = hip_kernel_provider::kernel_ingestor_engine::conv_nchw;
    // A grouped problem: N 2, C 64, K 32, G 4 (cpg 16), 3x3 over 10x12 -> 8x10.
    const conv_nchw::WgradExtents e{2, 64, 32, 16, 80, 120, 9};
    // dy 2*32*80, x 2*64*120, dw 32*16*9 elements at 2 bytes each.
    const std::array<int64_t, 3> bytes{10240, 30720, 9216};
    const auto staging
        = conv_nchw::stageWgrad(1000, {Layout::NCHW, Layout::NCHW, Layout::NCHW}, e, bytes);
    ASSERT_EQ(staging.operands.size(), 3U);
    EXPECT_EQ(staging.operands[0].offset, 1024);
    EXPECT_EQ(staging.operands[0].transpose, (conv_nchw::Transpose{2, 32, 80}));
    EXPECT_EQ(staging.operands[1].offset, 1024 + 10240);
    EXPECT_EQ(staging.operands[1].transpose, (conv_nchw::Transpose{2, 64, 120}));
    EXPECT_EQ(staging.operands[2].offset, 1024 + 10240 + 30720);
    EXPECT_FALSE(staging.operands[2].input);
    EXPECT_EQ(staging.operands[2].transpose, (conv_nchw::Transpose{32, 9, 16}));
    EXPECT_EQ(staging.workspaceBytes, 1024 + 10240 + 30720 + 9216);
    // NHWC operands take no copy; the workspace stays the plan's own.
    const auto none
        = conv_nchw::stageWgrad(1000, {Layout::NHWC, Layout::NHWC, Layout::NHWC}, e, bytes);
    EXPECT_TRUE(none.operands.empty());
    EXPECT_EQ(none.workspaceBytes, 1000);
    const auto dw = conv_nchw::stageWgrad(0, {Layout::NHWC, Layout::NHWC, Layout::NCHW}, e, bytes);
    ASSERT_EQ(dw.operands.size(), 1U);
    EXPECT_EQ(dw.operands[0].operand, 2U);
    EXPECT_EQ(dw.operands[0].offset, 0);

    // The merged prep zeroes the workspace a plan adds into, else dW, else nothing.
    EXPECT_EQ(conv_nchw::wgradZeroBytes(false, 9216, true, int64_t{4096}), 4096);
    EXPECT_EQ(conv_nchw::wgradZeroBytes(true, 9216, false, int64_t{4096}), 9216);
    EXPECT_EQ(conv_nchw::wgradZeroBytes(true, 9216, true, std::nullopt), 9216);
    EXPECT_EQ(conv_nchw::wgradZeroBytes(false, 9216, false, std::nullopt), 0);
}

/// A plan ending in the workspace fold or cast on a staged KCYX dW folds, casts and
/// transposes dW in one ConvNchwTail launch, reading [groups][replicas][wgM][wgN] fp32
/// partials; a dW not staged as that [wgM * groups][wgN] output keeps its fold.
TEST(TestGfx942ConvWgradNative, TheFoldTailReadsTheWorkspaceReplicasOfAStagedDw)
{
    using hip_kernel_provider::kernel_ingestor_engine::conv_aot::Layout;
    namespace conv_nchw = hip_kernel_provider::kernel_ingestor_engine::conv_nchw;
    // G 4, kpg 8, cpg 16, 3x3: wgM 8, wgN 9 * 16, dW [32][9][16].
    const conv_nchw::WgradExtents e{2, 64, 32, 16, 80, 120, 9};
    const std::array<int64_t, 3> bytes{10240, 30720, 9216};
    const auto staged
        = conv_nchw::stageWgrad(0, {Layout::NHWC, Layout::NHWC, Layout::NCHW}, e, bytes);
    const auto source = conv_nchw::wgradFoldTailSource(staged, 8, 8, 144, 4, true);
    ASSERT_TRUE(source);
    EXPECT_EQ(source->slabs, 8);
    EXPECT_EQ(source->slabStride, 8 * 144);
    EXPECT_EQ(source->perGroup, 8);
    EXPECT_EQ(source->groupStride, 8 * 8 * 144);
    EXPECT_EQ(source->batchStride, 144);
    EXPECT_TRUE(source->bf16);
    EXPECT_TRUE(conv_nchw::planTail(staged, *source));
    // An unstaged dW, a mismatched matrix, or no replicas keep the fold.
    const auto nhwc
        = conv_nchw::stageWgrad(0, {Layout::NCHW, Layout::NCHW, Layout::NHWC}, e, bytes);
    EXPECT_FALSE(conv_nchw::wgradFoldTailSource(nhwc, 8, 8, 144, 4, true));
    EXPECT_FALSE(conv_nchw::wgradFoldTailSource(staged, 8, 8, 144, 2, true));
    EXPECT_FALSE(conv_nchw::wgradFoldTailSource(staged, 8, 8, 128, 4, true));
    EXPECT_FALSE(conv_nchw::wgradFoldTailSource(staged, 0, 8, 144, 4, true));
}

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR

} // namespace
