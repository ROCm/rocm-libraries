// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <algorithm>
#include <array>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "engines/kernel_ingestor_engine/packs/ConvWgradAotGeometry.hpp"
#include "tests/engines/kernel_ingestor_engine/packs/ConvWgradTestCatalog.hpp"
#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR
#include "engines/kernel_ingestor_engine/packs/ConvWgradAotTail.hpp"
#endif
#ifdef HIPKERNELPROVIDER_PRODUCT_DESCRIPTOR_RELDIR
#include "engines/kernel_ingestor_engine/packs/ConvWgradNumericsRefusal.hpp"
#include "tests/engines/kernel_ingestor_engine/packs/ConvAotShippedCatalog.hpp"
#endif

/**
 * @file TestGfx950ConvWgradLabelPlans.cpp
 * @brief The hipkernel:Gfx950ConvWgradAot paths the label-carried (c2b) and ws-store packs
 *        add, host-only: applyLabel and its label parsers, the tiled knobs' admission
 *        (nhw_cap / nhw_floor, ndy / ndyw, seg_tail), the slab plan and its fold,
 *        cellWalkSplits against rocKE's cell_walk_splits, the ws-store split cap and zero
 *        fill, the patch view and the batch slices of those instances.
 */
namespace
{

namespace wgrad = hip_kernel_provider::kernel_ingestor_engine::conv_wgrad_aot;
namespace catalog = hip_kernel_provider::kernel_ingestor_engine::wgrad_test_catalog;

/// A label of the base the tests below carry knobs on (labelBase(): applyLabel refuses a label
/// whose base knobs disagree with the entry's fields).
constexpr std::string_view TILED_LABEL
    = "wgrad-direct_wgrad_tiled-fp16-2d-f3x3-p1x1-s1x1-d1x1-c0k0-prefetch=2-row_unroll=0"
      "-rows_per_seg=0-target_blocks=512-unfold_n=1-wave_c16=1-wave_k16=2-waves_c=2-waves_k=2"
      "-wave64-gfx950-llvm24";

/// TILED_LABEL with @p knobs ("a=1-b=true") before its prefetch token.
std::string withKnobs(std::string_view knobs)
{
    std::string label(TILED_LABEL);
    const auto at = label.find("-prefetch=");
    label.insert(at, "-" + std::string(knobs));
    return label;
}

/// A shipped fp32-dW tiled instance (not dw16 / one_split) of TILED_LABEL's geometry (3x3,
/// stride 1, padding 1), which the problems below take: the base the labels apply to.
const wgrad::AotInstance& tiledBase()
{
    return *catalog::firstEntry("fp16", [](const catalog::Entry& entry) {
                if(!entry.instance || !entry.instance->direct)
                {
                    return false;
                }
                const auto& d = *entry.instance->direct;
                return d.variant == wgrad::DirectVariant::DIRECT_WGRAD_TILED && !d.dw16
                       && !d.oneSplit && !d.gpack && d.filterH == 3 && d.filterW == 3
                       && d.strideH == 1 && d.strideW == 1 && d.padH == 1 && d.padW == 1;
            }).instance;
}

/// tiledBase() with the fields TILED_LABEL states: the entry a TILED_LABEL label carries.
const wgrad::AotInstance& labelBase()
{
    static const auto s_base = [] {
        auto base = tiledBase();
        auto& d = *base.direct;
        d.prefetch = 2;
        d.rowUnroll = 0;
        d.rowsPerSeg = 0;
        d.targetBlocks = 512;
        d.unfoldN = 1;
        d.waveC16 = 1;
        d.waveK16 = 2;
        d.wavesC = 2;
        d.wavesK = 2;
        return base;
    }();
    return s_base;
}

std::optional<wgrad::AotInstance> labelled(std::string_view label,
                                           const wgrad::AotInstance& base = labelBase(),
                                           std::optional<int64_t> ordinal = 1)
{
    return wgrad::applyLabel(base, label, ordinal);
}

TEST(TestGfx950ConvWgradLabelPlans, LabelKnobParsers)
{
    const auto label = withKnobs("ndy=true-ndyw=12-slab=true");
    EXPECT_TRUE(wgrad::labelFlag(label, "ndy"));
    EXPECT_TRUE(wgrad::labelFlag(label, "slab"));
    EXPECT_FALSE(wgrad::labelFlag(label, "cw"));
    EXPECT_EQ(wgrad::labelInt(label, "ndyw"), 12);
    EXPECT_EQ(wgrad::labelInt(label, "nhw_cap"), 0); // absent
    EXPECT_EQ(wgrad::labelInt(withKnobs("nhw_cap=x1"), "nhw_cap"), -1); // malformed
    EXPECT_EQ(wgrad::labelInt(withKnobs("nhw_cap=99999999999999"), "nhw_cap"), -1);
    // The knob names are whole tokens: "ndy" is not read out of "ndyw".
    EXPECT_FALSE(wgrad::labelFlag(withKnobs("ndyw=8"), "ndy"));
}

TEST(TestGfx950ConvWgradLabelPlans, ApplyLabelSetsTheLaunchKnobs)
{
    const auto plain = labelled(TILED_LABEL);
    ASSERT_TRUE(plain);
    EXPECT_FALSE(plain->direct->slab);
    const auto slab = labelled(withKnobs("cw=true-slab=true"));
    ASSERT_TRUE(slab);
    EXPECT_TRUE(slab->direct->slab && slab->direct->cw);
    const auto capped = labelled(withKnobs("nhw_cap=4096-nhw_floor=256"));
    ASSERT_TRUE(capped);
    EXPECT_EQ(capped->direct->nhwCap, 4096);
    EXPECT_EQ(capped->direct->nhwFloor, 256);
    const auto ndy = labelled(withKnobs("ndy=true-ndyw=8"));
    ASSERT_TRUE(ndy);
    EXPECT_TRUE(ndy->direct->ndy);
    EXPECT_EQ(ndy->direct->ndyw, 8);
    // Code-only knobs launch as their base.
    EXPECT_TRUE(labelled(withKnobs("acc2=true-pp_sched=true-q2t=true-sflush=true")));
    EXPECT_TRUE(labelled(withKnobs("sf_per=2-sf_rot=4-slab=true")));
    // Not a label: returned as is.
    const auto hash = wgrad::applyLabel(tiledBase(), "0123456789abcdef", std::nullopt);
    ASSERT_TRUE(hash);
    EXPECT_FALSE(hash->direct->slab);
}

TEST(TestGfx950ConvWgradLabelPlans, ApplyLabelRefusesWhatItCannotLaunch)
{
    // No ordinal, a helper, or an implicit-GEMM instance behind a direct label.
    EXPECT_FALSE(labelled(TILED_LABEL, labelBase(), std::nullopt));
    EXPECT_FALSE(labelled(TILED_LABEL, labelBase(), 0));
    // pk16: the 16-bit atomic opt-out, its split cap and the NCHW round-once rule do not
    // cover it, so it is refused outright.
    EXPECT_FALSE(labelled(withKnobs("pk16=true")));
    // The launch-changing knobs this engine does not plan, and any knob it does not know
    // (an allowlist fails closed).
    for(const auto* knobs :
        {"l64=true", "sk=2", "sk_rev=true", "out_nchw=true", "nchw_dw=true", "future_knob=1"})
    {
        EXPECT_FALSE(labelled(withKnobs(knobs))) << knobs;
    }
    // is_valid_wgrad_tiled_spec's knob pairs.
    EXPECT_FALSE(labelled(withKnobs("cw=true"))); // cw needs slab
    EXPECT_FALSE(labelled(withKnobs("ndyw=8"))); // ndyw needs ndy
    EXPECT_FALSE(labelled(withKnobs("nhw_cap=100-nhw_floor=100"))); // floor below cap
    EXPECT_FALSE(labelled(withKnobs("nhw_cap=x")));
    // sf_rot adds into the block's own slab; sf_per is a period of the sf_rot flush.
    EXPECT_FALSE(labelled(withKnobs("sf_rot=4"))); // sf_rot needs slab
    EXPECT_FALSE(labelled(withKnobs("sf_per=2-slab=true"))); // sf_per needs sf_rot
    EXPECT_TRUE(labelled(withKnobs("sf_per=1-slab=true"))); // 0 / 1: every iteration
    // A value the knob's type does not take: a flag reads only true / false, an integer
    // knob only digits ("slab=1" would plan a non-slab launch of a slab binary).
    for(const auto* knobs : {"slab=1",
                             "cw=yes-slab=true",
                             "ndy=TRUE",
                             "nhw_cap=true",
                             "sf_rot=-4-slab=true",
                             "ndy=true-ndyw="})
    {
        EXPECT_FALSE(labelled(withKnobs(knobs))) << knobs;
    }
    auto badBase = std::string(TILED_LABEL);
    badBase.replace(badBase.find("prefetch=2"), 10, "prefetch=x");
    EXPECT_FALSE(labelled(badBase)) << "a base knob neither a flag nor an integer";
    // The label's base knobs must equal the entry's fields: the binary is built from the
    // label, the launch planned from the fields.
    for(const auto& [from, to] : {std::pair{"target_blocks=512", "target_blocks=256"},
                                  std::pair{"waves_k=2", "waves_k=4"},
                                  std::pair{"rows_per_seg=0", "rows_per_seg=8"},
                                  std::pair{"wave_c16=1", "wave_c16=2"}})
    {
        auto drifted = std::string(TILED_LABEL);
        drifted.replace(drifted.find(from), std::string_view(from).size(), to);
        EXPECT_FALSE(labelled(drifted)) << to;
    }
    auto pingpong = labelBase();
    pingpong.direct->pingpong = true;
    EXPECT_FALSE(labelled(withKnobs("pingpong=false"), pingpong));
    EXPECT_TRUE(labelled(withKnobs("pingpong=true"), pingpong));
    // seg_tail needs a fixed rows_per_seg and no row_tail.
    auto fixedRows = labelBase();
    fixedRows.direct->rowTail = false;
    EXPECT_FALSE(labelled(withKnobs("seg_tail=true"), fixedRows));
    fixedRows.direct->rowsPerSeg = 16;
    auto segTail = withKnobs("seg_tail=true");
    segTail.replace(segTail.find("rows_per_seg=0"), 14, "rows_per_seg=16");
    EXPECT_TRUE(labelled(segTail, fixedRows));
    fixedRows.direct->rowTail = true;
    EXPECT_FALSE(labelled(segTail, fixedRows));
    // A tiled-only knob on a gather instance is not one of gather's knobs.
    auto gather = *catalog::firstEntry("fp16", [](const catalog::Entry& entry) {
                       return entry.instance && entry.instance->direct
                              && entry.instance->direct->variant
                                     == wgrad::DirectVariant::DIRECT_WGRAD_GATHER;
                   }).instance;
    // The fields gatherLabel states.
    gather.direct->prefetch = 2;
    gather.direct->rowsPerSeg = 4;
    gather.direct->targetBlocks = 512;
    gather.direct->waveK16 = 1;
    gather.direct->wavesK = 2;
    const std::string gatherLabel
        = "wgrad-direct_wgrad_gather-fp16-2d-f3x3-p1x1-s1x1-d1x1-c0k0-prefetch=2"
          "-rows_per_seg=4-target_blocks=512-wave_k16=1-waves_k=2-wave64-gfx950-llvm24";
    EXPECT_TRUE(labelled(gatherLabel, gather));
    auto gatherSlab = gatherLabel;
    gatherSlab.insert(gatherSlab.find("-prefetch="), "-slab=true");
    EXPECT_FALSE(labelled(gatherSlab, gather));
}

TEST(TestGfx950ConvWgradLabelPlans, SlabFoldHelperIsFiledByItsSlices)
{
    auto fold = *catalog::firstEntry("fp16", [](const catalog::Entry& entry) {
                     return entry.instance && entry.instance->isHelper()
                            && entry.instance->direct->variant == wgrad::DirectVariant::HELPER_FOLD;
                 }).instance;
    const std::string label(wgrad::SLAB_FOLD_PREFIX);
    for(const int64_t slices : {2, 8})
    {
        fold.direct->taps = slices;
        const auto slab = wgrad::applyLabel(fold, label + "fp16", std::nullopt);
        ASSERT_TRUE(slab) << slices;
        EXPECT_EQ(slab->direct->variant, wgrad::DirectVariant::HELPER_SLAB_FOLD);
        EXPECT_EQ(slab->direct->slabSlices, slices);
        EXPECT_EQ(slab->direct->taps, 0);
    }
    fold.direct->taps = 4;
    EXPECT_FALSE(wgrad::applyLabel(fold, label + "fp16", std::nullopt));
    // Only a fold helper is a slab fold.
    EXPECT_FALSE(wgrad::applyLabel(tiledBase(), label + "fp16", std::nullopt));
}

// rocKE's cell_walk_splits (conv_direct_wgrad_tiled.py) on the same inputs:
// {tiles, segIters, dwElems, slots, splits}.
TEST(TestGfx950ConvWgradLabelPlans, CellWalkSplitsMatchesRocke)
{
    constexpr std::array<std::array<int64_t, 5>, 8> CASES{{
        {1, 1, 64, 256, 1},
        {4, 100, 4096, 256, 15},
        {64, 30, 1048576, 256, 4},
        {300, 7, 9216, 512, 7},
        {8, 64, 16777216, 256, 2},
        {16, 200, 8388608, 1024, 4},
        {1, 1000, 67108864, 256, 1},
        {3, 17, 100, 4, 9},
    }};
    for(const auto& c : CASES)
    {
        EXPECT_EQ(wgrad::cellWalkSplits(c[0], c[1], c[2], c[3]), c[4])
            << c[0] << " " << c[1] << " " << c[2] << " " << c[3];
    }
}

TEST(TestGfx950ConvWgradLabelPlans, SlabPlanStoresSlabsAndFoldsThem)
{
    EXPECT_EQ(wgrad::slabFoldSlices(2), 2);
    EXPECT_EQ(wgrad::slabFoldSlices(8), 2);
    EXPECT_EQ(wgrad::slabFoldSlices(9), 8);

    const wgrad::Problem p{4, 56, 56, 64, 64, 3, 3, 1, 1, 1, 1, 1, 1, 1};
    const auto g = wgrad::deriveGeometry(p);
    ASSERT_TRUE(g);
    const wgrad::DirectGeometry geometry{{4, 4, 6}, 256, 6, 0};
    const auto plan = wgrad::tiledSlabPlan(p, *g, geometry);
    ASSERT_TRUE(plan);
    ASSERT_EQ(plan->steps.size(), 2U);
    EXPECT_EQ(plan->steps[1].kernel, wgrad::PlanKernel::HELPER_SLAB_FOLD);
    const int64_t elems = int64_t{64} * 3 * 3 * 64;
    EXPECT_EQ(plan->steps[1].values, (std::vector<int32_t>{6, static_cast<int32_t>(elems)}));
    // Every slab is stored whole: no zero fill.
    EXPECT_FALSE(plan->zeroWs || plan->zeroDw);
    EXPECT_EQ(plan->workspaceBytes(), int64_t{4} * 6 * elems);
    // One split leaves nothing to fold; a dW the fold's quads do not tile is refused
    // (check_wgrad_slab_fold_launch).
    EXPECT_FALSE(wgrad::tiledSlabPlan(p, *g, wgrad::DirectGeometry{{4, 4, 1}, 256, 1, 0}));
    const wgrad::Problem odd{4, 56, 56, 3, 3, 3, 3, 1, 1, 1, 1, 1, 1, 1};
    const auto oddG = wgrad::deriveGeometry(odd);
    ASSERT_TRUE(oddG);
    EXPECT_FALSE(wgrad::tiledSlabPlan(odd, *oddG, geometry));

    // A slab label's direct plan launches the instance into the workspace, then the fold.
    const auto slab = labelled(withKnobs("slab=true"));
    ASSERT_TRUE(slab);
    const auto direct = wgrad::instancePlan(p, *slab);
    ASSERT_TRUE(direct);
    ASSERT_EQ(direct->steps.size(), 2U);
    EXPECT_EQ(direct->steps[0].buffers[2], wgrad::Buffer::WS);
    EXPECT_EQ(direct->steps[1].kernel, wgrad::PlanKernel::HELPER_SLAB_FOLD);
    EXPECT_FALSE(direct->zeroWs);
}

TEST(TestGfx950ConvWgradLabelPlans, TiledKnobsBoundTheProblemsServed)
{
    const wgrad::Problem p{4, 56, 56, 64, 64, 3, 3, 1, 1, 1, 1, 1, 1, 1};
    const auto g = wgrad::deriveGeometry(p);
    ASSERT_TRUE(g);
    const auto nhw = p.n * g->ho * g->wo;
    auto d = *tiledBase().direct;
    ASSERT_TRUE(wgrad::tiledGeometry(p, *g, d));
    d.nhwCap = nhw - 1;
    EXPECT_FALSE(wgrad::tiledGeometry(p, *g, d)) << "above the cap";
    d.nhwCap = nhw;
    EXPECT_TRUE(wgrad::tiledGeometry(p, *g, d)) << "at the cap";
    d.nhwFloor = nhw;
    EXPECT_FALSE(wgrad::tiledGeometry(p, *g, d)) << "at the floor";
    d.nhwCap = 0;
    d.nhwFloor = nhw - 1;
    EXPECT_TRUE(wgrad::tiledGeometry(p, *g, d)) << "above the floor";

    // ndy: whole 8-column dY chunks, unfold_n at most 4; ndyw: planes of at most ndyw rows.
    d = *tiledBase().direct;
    d.ndy = true;
    d.unfoldN = 1;
    EXPECT_TRUE(wgrad::tiledGeometry(p, *g, d));
    const wgrad::Problem ragged{4, 54, 54, 64, 64, 3, 3, 1, 1, 0, 0, 1, 1, 1}; // Wo 52
    const auto raggedG = wgrad::deriveGeometry(ragged);
    ASSERT_TRUE(raggedG);
    EXPECT_FALSE(wgrad::tiledGeometry(ragged, *raggedG, d));
    d.unfoldN = 8;
    EXPECT_FALSE(wgrad::tiledGeometry(p, *g, d));
    d.unfoldN = 1;
    d.ndyw = 8;
    d.rowsPerSeg = 0;
    EXPECT_FALSE(wgrad::tiledGeometry(p, *g, d)) << "56 rows past ndyw 8";
    const wgrad::Problem small{4, 8, 64, 64, 64, 3, 3, 1, 1, 1, 1, 1, 1, 1};
    const auto smallG = wgrad::deriveGeometry(small);
    ASSERT_TRUE(smallG);
    EXPECT_TRUE(wgrad::tiledGeometry(small, *smallG, d));
    d.rowsPerSeg = 4;
    EXPECT_FALSE(wgrad::tiledGeometry(small, *smallG, d)) << "ndyw is auto launch only";
}

/// A shipped two-stage implicit-GEMM instance of @p dtype that splits @p p past 4 slices.
std::optional<wgrad::AotInstance> deepTwoStage(const std::string& dtype, const wgrad::Problem& p)
{
    for(const auto& entry : catalog::catalog(dtype))
    {
        if(!entry.instance || !entry.instance->implicit || !entry.instance->implicit->twoStage)
        {
            continue;
        }
        const auto plan = wgrad::instancePlan(p, *entry.instance);
        if(plan && plan->splitK > 4)
        {
            return entry.instance;
        }
    }
    return std::nullopt;
}

// Long reductions into a small dW, strided: the rows the ws-store twins serve.
const wgrad::Problem LONG_K{32, 256, 256, 64, 64, 3, 3, 2, 2, 1, 1, 1, 1, 1};

TEST(TestGfx950ConvWgradLabelPlans, WsStoreLaunchesAtMostItsSlabs)
{
    EXPECT_EQ(wgrad::wsStoreSplitK(64, 4), 4);
    EXPECT_EQ(wgrad::wsStoreSplitK(3, 4), 3);
    EXPECT_EQ(wgrad::wsStoreSplitK(64, 32), wgrad::WS_STORE_MAX_SPLIT);
    EXPECT_EQ(wgrad::wsStoreSplitK(64, 0), wgrad::DEFAULT_WS_REPLICAS);

    const auto twoStage = deepTwoStage("fp16", LONG_K);
    ASSERT_TRUE(twoStage) << "no two-stage instance splits the long reduction past 4";
    const auto atomic = wgrad::instancePlan(LONG_K, *twoStage);
    ASSERT_TRUE(atomic);
    EXPECT_TRUE(atomic->zeroWs);
    EXPECT_EQ(atomic->wsStoreSlabs, 0);

    auto wsStore = *twoStage;
    wsStore.implicit->wsStore = true;
    wsStore.implicit->wsReplicas = 4;
    const auto full = wgrad::instancePlan(LONG_K, wsStore);
    ASSERT_TRUE(full);
    // Capped at its 4 slabs, each written whole: no zero fill.
    EXPECT_EQ(full->splitK, 4);
    EXPECT_EQ(full->wsStoreSlabs, 4);
    EXPECT_FALSE(full->zeroWs);
    EXPECT_EQ(full->steps[0].values.back(), 4) << "ks_count";

    // More slabs than the resolver's degree: the unwritten slabs must read zero.
    wsStore.implicit->wsReplicas = 64;
    const auto partial = wgrad::instancePlan(LONG_K, wsStore);
    ASSERT_TRUE(partial);
    EXPECT_EQ(partial->splitK, std::min<int64_t>(atomic->splitK, wgrad::WS_STORE_MAX_SPLIT));
    EXPECT_EQ(partial->wsStoreSlabs, partial->splitK);
    EXPECT_TRUE(partial->zeroWs);
}

TEST(TestGfx950ConvWgradLabelPlans, Bf16WsStoreServesStridedProblemsOnly)
{
    const auto twoStage = deepTwoStage("bf16", LONG_K);
    ASSERT_TRUE(twoStage);
    auto wsStore = *twoStage;
    wsStore.implicit->wsStore = true;
    wsStore.implicit->wsReplicas = 4;
    EXPECT_TRUE(wgrad::instancePlan(LONG_K, wsStore));
    auto unit = LONG_K;
    unit.strideH = 1;
    unit.strideW = 1;
    ASSERT_TRUE(wgrad::instancePlan(unit, *twoStage));
    EXPECT_FALSE(wgrad::instancePlan(unit, wsStore));
}

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR
/// The KCYX dW copy the engine stages for @p plan of @p p (dY and X NHWC), as stagingOf.
hip_kernel_provider::kernel_ingestor_engine::conv_nchw::Staging kcyxStaging(const wgrad::Problem& p,
                                                                            const wgrad::Plan& plan)
{
    namespace conv_nchw = hip_kernel_provider::kernel_ingestor_engine::conv_nchw;
    using hip_kernel_provider::kernel_ingestor_engine::conv_aot::Layout;
    const auto g = wgrad::deriveGeometry(p);
    EXPECT_TRUE(g);
    return conv_nchw::stageWgrad(plan.workspaceBytes(),
                                 {Layout::NHWC, Layout::NHWC, Layout::NCHW},
                                 {p.n, p.c, p.k, g->cpg, g->ho * g->wo, p.hi * p.wi, p.y * p.x},
                                 wgrad::tensorBytes(p, *g, 2));
}

/// A ws-store plan launched at fewer slabs than its workspace holds drops its zero fill
/// only when its reduce really runs as dW's NCHW tail (the tail folds just the launched
/// slabs). When the archive ships no ConvNchwTail, or the tail refuses dW (a K = C = 512
/// 3x3 dW is past TAIL_MAX_ELEMENTS), the plain reduce folds every slab and the zero fill
/// stays.
TEST(TestGfx950ConvWgradLabelPlans, WsStoreDropsItsZeroFillOnlyWhenTheTailRuns)
{
    namespace conv_nchw = hip_kernel_provider::kernel_ingestor_engine::conv_nchw;
    using hipdnn_plugin_sdk::ingestor::KernelDefinition;
    using hipdnn_plugin_sdk::ingestor::KernelSourceKind;
    const wgrad::Problem small{32, 64, 64, 64, 64, 3, 3, 2, 2, 1, 1, 1, 1, 1};
    const wgrad::Problem large{32, 56, 56, 512, 512, 3, 3, 2, 2, 1, 1, 1, 1, 1};
    const auto twoStage = deepTwoStage("fp16", large);
    ASSERT_TRUE(twoStage) << "no two-stage instance splits the large reduction past 4";
    auto wsStore = *twoStage;
    wsStore.implicit->wsStore = true;
    wsStore.implicit->wsReplicas = 64;

    // A ConvNchwTail kernel filed for a test engine in its own archive.
    constexpr std::string_view ENGINE = "test:Gfx950ConvWgradWsStoreTail";
    KernelDefinition tailKernel;
    tailKernel.source.kind = KernelSourceKind::KPACK;
    tailKernel.source.library = "test_gfx950_conv_wgrad_ws_store_tail.kpack";
    tailKernel.metadata["direct_variant"] = std::string("nchw_transpose");
    tailKernel.metadata["pipeline"] = std::string("tail");
    tailKernel.metadata["vector_size_a"] = int64_t{8};
    tailKernel.metadata["wave_size"] = int64_t{64};
    tailKernel.kernelId[0] = 0x72;
    const auto owner = std::make_shared<int>(0);
    ASSERT_TRUE(conv_nchw::fileTranspose(ENGINE, 64, tailKernel, owner));
    const auto archive = conv_nchw::archiveOf(tailKernel);

    for(const auto& [p, tailRuns] : {std::pair{small, true}, std::pair{large, false}})
    {
        const auto plan = wgrad::instancePlan(p, wsStore);
        ASSERT_TRUE(plan);
        const auto replicas = wgrad::helperExtras(p, wsStore).second;
        ASSERT_GT(plan->wsStoreSlabs, 0);
        ASSERT_LT(plan->wsStoreSlabs, replicas) << "the plan must leave slabs unwritten";
        EXPECT_TRUE(plan->zeroWs);
        const auto staging = kcyxStaging(p, *plan);
        // The reduce fuses with dW's transpose either way; only the tail decides.
        ASSERT_TRUE(wgrad::reduceTailSource(*plan, staging, replicas, "fp16"));
        // No ConvNchwTail in the archive: the plain reduce runs.
        EXPECT_FALSE(wgrad::wsStoreFoldTail(
            *plan, staging, replicas, "fp16", "test:NoTail", "no_tail.kpack"));
        EXPECT_EQ(wgrad::wsStoreFoldTail(*plan, staging, replicas, "fp16", ENGINE, archive),
                  tailRuns)
            << "K = C = " << p.k;
    }
}
#endif

TEST(TestGfx950ConvWgradLabelPlans, WsStoreAndCappedInstancesAreNotSliced)
{
    // 768 x 768 x 64 channels: past the i32 ABI whole, 16 images per slice.
    const wgrad::Problem whole{32, 768, 768, 64, 64, 3, 3, 1, 1, 1, 1, 1, 1, 1};
    ASSERT_TRUE(wgrad::batchSliceImages(whole));
    size_t twoStage = 0;
    for(const auto& entry : catalog::catalog("fp16"))
    {
        if(!entry.instance || !entry.instance->implicit || !entry.instance->implicit->twoStage)
        {
            continue;
        }
        const auto sliced = wgrad::batchSplitPlan(whole, *entry.instance);
        if(!sliced)
        {
            continue;
        }
        ++twoStage;
        EXPECT_EQ(sliced->wsStoreSlabs, 0);
        EXPECT_TRUE(sliced->zeroWs);
        EXPECT_GT(sliced->splitK, 1);
        // Stage 1 of a ws-store twin plain-stores into slab s: every slice would
        // overwrite the slabs of the slices before it.
        auto wsStore = *entry.instance;
        wsStore.implicit->wsStore = true;
        EXPECT_FALSE(wgrad::batchSplitPlan(whole, wsStore)) << entry.text("instance_id");
    }
    EXPECT_GT(twoStage, 0U);

    // nhw_cap bounds the whole reduction, not one slice's.
    size_t capped = 0;
    for(const auto& entry : catalog::catalog("fp16"))
    {
        if(!entry.instance || !entry.instance->direct || entry.instance->isHelper())
        {
            continue;
        }
        if(!wgrad::batchSplitPlan(whole, *entry.instance))
        {
            continue;
        }
        ++capped;
        auto cap = *entry.instance;
        cap.direct->nhwCap = int64_t{16} * 768 * 768; // one slice's reduction
        EXPECT_FALSE(wgrad::batchSplitPlan(whole, cap)) << entry.text("instance_id");
        cap.direct->nhwCap = int64_t{32} * 768 * 768;
        EXPECT_TRUE(wgrad::batchSplitPlan(whole, cap)) << entry.text("instance_id");
    }
    EXPECT_GT(capped, 0U);
}

// A slab instance stores (not adds) one fp32 slab per split, so its batch slices cannot
// share one accumulator: each slice stores the slabs of its own slice into its own window of
// the workspace, and one fold sums every slice's slabs into dW.
TEST(TestGfx950ConvWgradLabelPlans, ASlabInstanceRunsAsBatchSlicesIntoSlabsOfTheirOwn)
{
    // 768 x 768 x 64 channels: past the i32 ABI whole, two slices of 16 images.
    const wgrad::Problem whole{32, 768, 768, 64, 64, 3, 3, 1, 1, 1, 1, 1, 1, 1};
    ASSERT_EQ(wgrad::batchSliceImages(whole), 16);
    auto half = whole;
    half.n = 16;
    for(const auto* knobs : {"slab=true", "sf_rot=1-slab=true", "sflush=true-slab=true"})
    {
        const auto slab = labelled(withKnobs(knobs));
        ASSERT_TRUE(slab) << knobs;
        const auto slice = wgrad::instancePlan(half, *slab);
        ASSERT_TRUE(slice) << knobs;
        ASSERT_EQ(slice->steps.size(), 2U) << knobs;
        const auto sliceParts = slice->steps[1].values[0];
        const auto nElems = slice->steps[1].values[1];
        const auto plan = wgrad::batchSplitPlan(whole, *slab);
        ASSERT_TRUE(plan) << knobs;
        EXPECT_EQ(plan->launched.n, 32);
        EXPECT_FALSE(plan->zeroWs || plan->zeroDw) << knobs;
        // Two compute steps, one per slice, then the one fold.
        ASSERT_EQ(plan->steps.size(), 3U) << knobs;
        const int64_t image = int64_t{768} * 768 * 64 * 2;
        const int64_t sliceBytes = int64_t{4} * sliceParts * nElems;
        for(int64_t i = 0; i < 2; ++i)
        {
            const auto& step = plan->steps[static_cast<size_t>(i)];
            EXPECT_EQ(step.kernel, wgrad::PlanKernel::SELF);
            EXPECT_EQ(step.grid, slice->steps[0].grid);
            EXPECT_EQ(step.values, slice->steps[0].values);
            ASSERT_TRUE(step.window);
            EXPECT_EQ(
                *step.window,
                (std::array<int64_t, 4>{i * 16 * image, 16 * image, i * 16 * image, 16 * image}));
            ASSERT_TRUE(step.wsWindow);
            EXPECT_EQ(*step.wsWindow, (std::array<int64_t, 2>{i * sliceBytes, sliceBytes}));
        }
        const auto& fold = plan->steps[2];
        EXPECT_EQ(fold.kernel, wgrad::PlanKernel::HELPER_SLAB_FOLD);
        EXPECT_FALSE(fold.window || fold.wsWindow);
        EXPECT_EQ(fold.grid, slice->steps[1].grid);
        EXPECT_EQ(fold.values,
                  (std::vector<int32_t>{static_cast<int32_t>(2 * sliceParts),
                                        static_cast<int32_t>(nElems)}));
        ASSERT_EQ(plan->workspaces.size(), 1U);
        EXPECT_EQ(plan->workspaceBytes(), 2 * sliceBytes);
        // The fold helper is keyed on a slice, as the matcher keys it (helperExtras).
        EXPECT_EQ(wgrad::helperExtras(half, *slab).first, wgrad::slabFoldSlices(sliceParts));
    }
}

// A batch the slices do not divide evenly: the last slice holds fewer images and, where the
// segments bound the split count, fewer slabs. Its window starts after the first slice's
// slabs and spans only its own, and the fold sums and the workspace holds exactly both.
TEST(TestGfx950ConvWgradLabelPlans, AShortLastBatchSliceStoresFewerSlabs)
{
    const wgrad::Problem whole{31, 768, 768, 64, 64, 3, 3, 1, 1, 1, 1, 1, 1, 1};
    ASSERT_EQ(wgrad::batchSliceImages(whole), 16);
    auto slab = labelled(withKnobs("slab=true"));
    ASSERT_TRUE(slab);
    // Enough target blocks that the split count follows the images, not the block budget.
    slab->direct->targetBlocks = 1024;
    std::array<wgrad::Step, 2> folds{};
    for(size_t i = 0; i < folds.size(); ++i)
    {
        auto slice = whole;
        slice.n = i == 0 ? 16 : 15;
        const auto plan = wgrad::instancePlan(slice, *slab);
        ASSERT_TRUE(plan);
        ASSERT_EQ(plan->steps.size(), 2U);
        folds[i] = plan->steps[1];
    }
    const int64_t first = folds[0].values[0];
    const int64_t last = folds[1].values[0];
    const int64_t nElems = folds[0].values[1];
    ASSERT_GT(first, last) << "the short slice stores as many slabs: the test tells nothing";
    ASSERT_GT(last, 1);
    ASSERT_EQ(folds[1].values[1], nElems);

    const auto plan = wgrad::batchSplitPlan(whole, *slab);
    ASSERT_TRUE(plan);
    ASSERT_EQ(plan->steps.size(), 3U);
    const int64_t image = int64_t{768} * 768 * 64 * 2;
    ASSERT_TRUE(plan->steps[0].window && plan->steps[1].window);
    EXPECT_EQ(*plan->steps[0].window, (std::array<int64_t, 4>{0, 16 * image, 0, 16 * image}));
    EXPECT_EQ(*plan->steps[1].window,
              (std::array<int64_t, 4>{16 * image, 15 * image, 16 * image, 15 * image}));
    const int64_t slabBytes = 4 * nElems;
    ASSERT_TRUE(plan->steps[0].wsWindow && plan->steps[1].wsWindow);
    EXPECT_EQ(*plan->steps[0].wsWindow, (std::array<int64_t, 2>{0, first * slabBytes}));
    EXPECT_EQ(*plan->steps[1].wsWindow,
              (std::array<int64_t, 2>{first * slabBytes, last * slabBytes}));
    EXPECT_EQ(plan->steps[2].kernel, wgrad::PlanKernel::HELPER_SLAB_FOLD);
    EXPECT_EQ(
        plan->steps[2].values,
        (std::vector<int32_t>{static_cast<int32_t>(first + last), static_cast<int32_t>(nElems)}));
    ASSERT_EQ(plan->workspaces.size(), 1U);
    EXPECT_EQ(plan->workspaceBytes(), (first + last) * slabBytes);
}

TEST(TestGfx950ConvWgradLabelPlans, PatchViewReadsAPatchEmbeddingAsAStrideOneProblem)
{
    // A ViT-style 16 x 16 patch embedding of a 3-channel 224 x 224 image.
    const wgrad::Problem patch{8, 224, 224, 3, 768, 16, 16, 16, 16, 0, 0, 1, 1, 1};
    const auto view = wgrad::patchView(patch);
    ASSERT_TRUE(view);
    EXPECT_EQ(view->n, 8 * 14);
    EXPECT_EQ(view->hi, 16);
    EXPECT_EQ(view->wi, 14);
    EXPECT_EQ(view->c, 16 * 3);
    EXPECT_EQ(view->k, 768);
    EXPECT_EQ(view->y, 16);
    EXPECT_EQ(view->x, 1);
    EXPECT_EQ(view->strideH, 1);
    // dY, X and dW keep their bytes.
    const auto g = wgrad::deriveGeometry(patch);
    const auto vg = wgrad::deriveGeometry(*view);
    ASSERT_TRUE(g && vg);
    EXPECT_EQ(wgrad::tensorBytes(patch, *g), wgrad::tensorBytes(*view, *vg));
    // Overlapping, padded, grouped, ragged or 1-wide filters are not patches.
    auto overlap = patch;
    overlap.strideH = 8;
    EXPECT_FALSE(wgrad::patchView(overlap));
    auto padded = patch;
    padded.padH = 1;
    EXPECT_FALSE(wgrad::patchView(padded));
    auto grouped = patch;
    grouped.groups = 3;
    grouped.k = 768 - 768 % 3;
    EXPECT_FALSE(wgrad::patchView(grouped));
    auto ragged = patch;
    ragged.wi = 230;
    EXPECT_FALSE(wgrad::patchView(ragged));
}

#ifdef HIPKERNELPROVIDER_PRODUCT_DESCRIPTOR_RELDIR
namespace shipped = hip_kernel_provider::kernel_ingestor_engine::conv_aot_shipped_catalog;

/// A shipped kernel's metadata as parseAotInstance reads it.
struct ShippedMetadata
{
    const hipdnn_plugin_sdk::ingestor::MetadataValues& values;

    std::optional<int64_t> intField(std::string_view name) const
    {
        const auto it = values.find(std::string(name));
        const auto* value = it == values.end() ? nullptr : std::get_if<int64_t>(&it->second);
        return value == nullptr ? std::nullopt : std::optional<int64_t>(*value);
    }

    const std::string* stringField(std::string_view name) const
    {
        const auto it = values.find(std::string(name));
        return it == values.end() ? nullptr : std::get_if<std::string>(&it->second);
    }
};

// Every entry of every pack of the shipped bundle -- the catalog packs and the supplementary
// c2b / fx / ig / ws-store ones, which the generated test vectors do not cover -- parses as
// the engine's prepare hook parses it (a label the engine refuses would be dropped silently
// at load), and every helper a main instance can launch resolves as ConvWgradAotNative.cpp's
// findHelper resolves it: in the instance's own pack, or in exactly one pack of the archive.
TEST(TestGfx950ConvWgradLabelPlans, EveryShippedEntryParsesAndFindsItsHelpers)
{
    const auto& loaded = shipped::shippedCatalog(
        "gfx950", "hipkernel:Gfx950ConvWgradAot", "gfx950_conv_wgrad_aot");
    if(loaded.manager == nullptr)
    {
        GTEST_SKIP() << shipped::notStaged("gfx950", "hipkernel:Gfx950ConvWgradAot");
    }
    using HelperKey
        = std::tuple<std::string, wgrad::DirectVariant, int64_t>; // dtype, variant, extra
    std::map<std::string, std::set<HelperKey>> inPack;
    std::map<HelperKey, std::set<std::string>> inArchive; // key -> the kernels filed under it
    std::vector<std::pair<const shipped::ShippedKernel*, wgrad::AotInstance>> mains;
    std::map<std::string, size_t> parsedPerPack;
    for(const auto& kernel : loaded.kernels)
    {
        if(kernel.pack.find("_nchw_") != std::string::npos)
        {
            continue; // the NCHW prep, tail and transpose kernels are not instances
        }
        auto values = kernel.metadata;
        values.insert(loaded.defaults.begin(), loaded.defaults.end()); // KMD defaults
        const ShippedMetadata metadata{values};
        auto instance = wgrad::parseAotInstance(metadata);
        ASSERT_TRUE(instance) << "the engine cannot parse " << kernel.pack << " " << kernel.name;
        if(const auto* id = metadata.stringField("instance_id"))
        {
            instance = wgrad::applyLabel(
                std::move(*instance), *id, metadata.intField(wgrad::LABEL_ORDINAL_FIELD));
        }
        ASSERT_TRUE(instance) << "the engine refuses " << kernel.pack << " " << kernel.name;
        ++parsedPerPack[kernel.pack];
        if(instance->isHelper())
        {
            const auto& d = *instance->direct;
            auto extra = d.reduceWsReplicas;
            if(d.variant == wgrad::DirectVariant::HELPER_FOLD)
            {
                extra = d.taps;
            }
            else if(d.variant == wgrad::DirectVariant::HELPER_SLAB_FOLD)
            {
                extra = d.slabSlices;
            }
            const HelperKey key{instance->dtype, d.variant, extra};
            inPack[kernel.pack].insert(key);
            inArchive[key].insert(kernel.name);
            continue;
        }
        mains.emplace_back(&kernel, std::move(*instance));
    }
    for(const auto* tag : {"_c2b_", "_fx_", "_ig_", "_implicit_wsst"})
    {
        EXPECT_TRUE(std::any_of(parsedPerPack.begin(),
                                parsedPerPack.end(),
                                [&](const auto& pack) {
                                    return pack.first.find(tag) != std::string::npos
                                           && pack.second > 0;
                                }))
            << "no " << tag << " pack loaded";
    }
    const auto resolves = [&](const std::string& pack, const HelperKey& key) {
        const auto own = inPack.find(pack);
        if(own != inPack.end() && own->second.count(key) != 0)
        {
            return true;
        }
        const auto any = inArchive.find(key);
        return any != inArchive.end() && any->second.size() == 1;
    };
    size_t checked = 0;
    for(const auto& [kernel, instance] : mains)
    {
        std::vector<HelperKey> needs;
        if(instance.implicit && instance.implicit->twoStage)
        {
            needs.emplace_back(instance.dtype,
                               wgrad::DirectVariant::HELPER_REDUCE,
                               wgrad::effectiveWsReplicas(instance.implicit->wsReplicas));
        }
        if(instance.direct)
        {
            const auto& d = *instance.direct;
            if(d.slab)
            {
                for(const int64_t parts : {2, 9})
                {
                    needs.emplace_back(instance.dtype,
                                       wgrad::DirectVariant::HELPER_SLAB_FOLD,
                                       wgrad::slabFoldSlices(parts));
                }
            }
            else if(wgrad::castsFp32Dw(d))
            {
                needs.emplace_back(instance.dtype,
                                   wgrad::DirectVariant::HELPER_REDUCE,
                                   wgrad::TILED_CAST_WS_REPLICAS);
            }
            if(instance.isFolded() && d.filterH > 0 && d.filterW > 0
               && (!wgrad::isPerChannelFold(d.variant) || d.cpg > 0))
            {
                needs.emplace_back(instance.dtype,
                                   wgrad::DirectVariant::HELPER_FOLD,
                                   wgrad::foldTaps(wgrad::Geometry{0, 0, d.cpg, 0}, d));
            }
        }
        for(const auto& key : needs)
        {
            ++checked;
            EXPECT_TRUE(resolves(kernel->pack, key))
                << kernel->pack << " " << kernel->name << " finds no helper "
                << static_cast<int>(std::get<1>(key)) << "/" << std::get<2>(key);
        }
    }
    EXPECT_GT(checked, 0U);
}

// The problems IntegrationGpuGfx950ConvWgrad.WsStoreTwoStageMatchesCpuReferenceOverAPoisonedWorkspace
// runs pinned to the ws-store twins of one replica count (fp16 8, bf16 4): every such twin
// that serves the first launches all R slabs (no zero fill), every one that serves the
// second launches 2 of them over a zeroed workspace. The device test's poisoned workspace
// only proves both zero-fill paths if the degrees are these.
TEST(TestGfx950ConvWgradLabelPlans, ShippedWsStoreTwinsRunTheDeviceCasesAtTheirDegrees)
{
    const auto& loaded = shipped::shippedCatalog(
        "gfx950", "hipkernel:Gfx950ConvWgradAot", "gfx950_conv_wgrad_aot");
    if(loaded.manager == nullptr)
    {
        GTEST_SKIP() << shipped::notStaged("gfx950", "hipkernel:Gfx950ConvWgradAot");
    }
    // {n, hi, wi, c, k, y, x, stride, pad}: the device test's everySlab and twoSlabs.
    const wgrad::Problem everySlab{4, 28, 28, 64, 64, 3, 3, 2, 2, 1, 1, 1, 1, 1};
    const wgrad::Problem twoSlabs{2, 14, 14, 64, 64, 3, 3, 2, 2, 1, 1, 1, 1, 1};
    std::map<std::string, size_t> served;
    for(const auto& kernel : loaded.kernels)
    {
        if(kernel.pack.find("_implicit_wsst") == std::string::npos)
        {
            continue;
        }
        auto values = kernel.metadata;
        values.insert(loaded.defaults.begin(), loaded.defaults.end());
        const auto instance = wgrad::parseAotInstance(ShippedMetadata{values});
        ASSERT_TRUE(instance) << kernel.name;
        if(instance->isHelper())
        {
            continue;
        }
        ASSERT_TRUE(instance->implicit && instance->implicit->wsStore) << kernel.name;
        const int64_t replicas = instance->dtype == "bf16" ? 4 : 8;
        if(wgrad::effectiveWsReplicas(instance->implicit->wsReplicas) != replicas)
        {
            continue; // the device test pins ws_replicas
        }
        if(const auto plan = wgrad::instancePlan(everySlab, *instance))
        {
            ++served[instance->dtype + " every slab"];
            EXPECT_EQ(plan->splitK, replicas) << kernel.name;
            EXPECT_EQ(plan->wsStoreSlabs, replicas) << kernel.name;
            EXPECT_FALSE(plan->zeroWs) << kernel.name;
        }
        if(const auto plan = wgrad::instancePlan(twoSlabs, *instance))
        {
            ++served[instance->dtype + " two slabs"];
            EXPECT_EQ(plan->splitK, 2) << kernel.name;
            EXPECT_EQ(plan->wsStoreSlabs, 2) << kernel.name;
            EXPECT_TRUE(plan->zeroWs) << kernel.name;
        }
    }
    for(const auto* key :
        {"fp16 every slab", "fp16 two slabs", "bf16 every slab", "bf16 two slabs"})
    {
        EXPECT_GT(served[key], 0U) << "no shipped ws-store twin serves " << key;
    }
}

// Every kernel id the numerics refusal table (ConvWgradNumericsRefusalIds.inc) lists names a
// kernel of the shipped bundle, of the dtype its problem key ends in: an id the catalog no
// longer holds, or one of the other dtype, refuses nothing and hides that its measurement is
// stale or misfiled.
TEST(TestGfx950ConvWgradLabelPlans, EveryNumericsRefusalIdNamesAShippedKernel)
{
    const auto& loaded = shipped::shippedCatalog(
        "gfx950", "hipkernel:Gfx950ConvWgradAot", "gfx950_conv_wgrad_aot");
    if(loaded.manager == nullptr)
    {
        GTEST_SKIP() << shipped::notStaged("gfx950", "hipkernel:Gfx950ConvWgradAot");
    }
    std::map<std::string, std::string> dtypes;
    for(const auto& kernel : loaded.kernels)
    {
        auto values = kernel.metadata;
        values.insert(loaded.defaults.begin(), loaded.defaults.end());
        const auto* dtype = ShippedMetadata{values}.stringField("dtype");
        dtypes.emplace(kernel.id, dtype == nullptr ? std::string() : *dtype);
    }
    size_t listed = 0;
    for(const auto& [shape, refused] :
        hip_kernel_provider::kernel_ingestor_engine::conv_wgrad_numerics_refusal::refused())
    {
        for(const auto& id : refused)
        {
            ++listed;
            const auto kernel = dtypes.find(id);
            if(kernel == dtypes.end())
            {
                ADD_FAILURE() << shape << " refuses " << id << ", no shipped kernel";
                continue;
            }
            EXPECT_EQ(kernel->second, shape.substr(shape.rfind(',') + 1))
                << shape << " refuses " << id << ", a kernel of the other dtype";
        }
    }
    EXPECT_GT(listed, 0U);
}
#endif

} // namespace
