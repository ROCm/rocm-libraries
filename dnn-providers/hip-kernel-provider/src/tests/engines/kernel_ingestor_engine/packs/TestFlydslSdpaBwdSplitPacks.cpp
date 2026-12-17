// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

// Redundant with the CMake gate on purpose: a future edit that puts this file back on
// an ungated source list then yields an empty translation unit rather than a suite that
// reads a staged shard nothing produced.
#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_FLYDSL)

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include <fstream>
#include <iostream>
#include <sstream>

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include <hipdnn_data_sdk/utilities/PlatformUtils.hpp>
#include <hipdnn_plugin_sdk/PluginVersionConstants.hpp>
#include <hipdnn_plugin_sdk/ingestor/Descriptors.hpp>

#include "engines/kernel_ingestor_engine/packs/FlydslSdpaBwdSchemaGate.hpp"
#include "engines/kernel_ingestor_engine/packs/FlydslSdpaBwdSerialization.hpp"
#include "engines/kernel_ingestor_engine/packs/FlydslSdpaBwdVerdictTable.hpp"
#include "engines/kernel_ingestor_engine/packs/FlydslSdpaObjectTestSupport.hpp"
#include "engines/kernel_ingestor_engine/packs/IngestorPackTestSupport.hpp"

/**
 * @file TestFlydslSdpaBwdSplitPacks.cpp
 * @brief A census of what hipkernel:flydsl_sdpa_bwd_split actually loads, read from the shard
 *        the census entry names rather than from anything built in-process.
 *
 * The engine is slotted: its packs belong to the slots prep, dkdv and dq, one op each. What a
 * shard holds depends on the architecture it was packed for, which the census entry supplies
 * (HIPDNN_TEST_EXPECTED_ARCH) and which selects the inventory below; the descriptors never
 * choose their own expectation.
 *
 * - gfx950: 86 prep (34 bf16, 34 f16, 18 fp32), 1313 dkdv (547, 484, 282) and 954 dq (369,
 *   368, 217) rows over tiles 32..512 in the rt and bk dQ forms, prep with sink twins (a pack
 *   of their own: the twin and the dSink reduce kernel as two launches). The 297
 *   dq rows that serve a dB-storing bias name the dBias reduce kernel by symbol, a second
 *   entry point of the same code object: the fp32 one for an fp32 query or an f32 bias. Every
 *   dq row is a multi-launch pack: its `sources` hold the dQ kernel, the dBias reduce kernel
 *   on a dB-storing row (an entry naming the row's own object and the reduce symbol) and the
 *   tail-zero kernel, one of three tail-zero objects shared by dtype.
 * - gfx11-generic (every gfx11 member's shard): 33 prep, 234 dkdv (84, 84, 66) and 242 dq (88,
 *   88, 66) rows (11 rungs 16..256 times three dtypes, bk form only, no sink, plus the V-head
 *   and f32-bias rows). The 78 dq rows that serve a dB-storing bias carry `sources` of the dQ
 *   kernel, the dBias reduce kernel and the tail-zero kernel as code objects, the reduce one of
 *   three companions shared by dtype; the other dq rows (including the f32-bias rows built
 *   without the dBias store) carry the dQ and tail-zero kernels, the latter one of three
 *   companions shared by dtype.
 * - gfx12-generic (every gfx12 member's shard): 42 prep (15, 15, 12), 312 dkdv (120, 120, 72) and
 *   296 dq (112, 112, 72) rows: the gfx11 grammar on a wider ladder (16-bit 16..256 plus 320, 384,
 *   448 and 512; fp32 16..256 plus 512; the tile list is the union of the dkdv and dq tiles, the
 *   16-bit dq rows omitting 320 and 448). The 96 dq rows that serve a dB-storing bias carry the
 *   same reduce and tail-zero `sources` as gfx11, with three reduce and three tail-zero
 *   companions.
 *
 * - gfx90a (mixed: the 16-bit dtypes and fp32 have different ladders): 33 prep (12, 12, 9), 222
 *   dkdv (84, 84, 54) and 230 dq (88, 88, 54) kernels. The 16-bit ladder is 16..256 plus 512 and
 *   its prep floor is the numeric rung below the tile; the fp32 ladder is 32..256 plus 512 and
 *   its prep floor is the label `tail`. The dq rows that serve a dB-storing bias are
 *   multi-launch packs; the fp32-query bias rows name the fp32 dBias reduce kernel as a second
 *   symbol of their own code object, the 16-bit f32-bias rows the fp32 reduce companion built
 *   from the gfx11 kernel.
 * - gfx942: the gfx90a inventory, every dkdv row launched head-fastest.
 *
 * Two cases hold the gfx11, gfx12, gfx90a and gfx942 shards to their verdict tables
 * (flydsl/tests/data/sdpa_bwd_<arch>_verdicts.csv): every row's graph is run through graph_match
 * and every slot's kernel_match over the installed rows, and the served rows' slot catalogs are
 * checked for unique enrolled knob tuples. A gfx950 entry does not read a table.
 *
 * Every case opens by reading loadedSet(), none skips and none touches a device, so an empty
 * shard fails here instead of passing silently. The seam suite, over rows written in the test,
 * is TestFlydslSdpaBwdSplitEngine.cpp.
 *
 * Registered with hkp_register_census_tests() in src/tests/CMakeLists.txt, over the
 * architectures the slot ops ship for.
 */
namespace hip_kernel_provider::kernel_ingestor_engine
{
namespace
{

using namespace hipdnn_plugin_sdk::ingestor;
using namespace hip_kernel_provider::kernel_ingestor_engine::testing;
using hipdnn_flatbuffers_sdk::data_objects::DataType;

constexpr const char* ENGINE_NAME = "hipkernel:flydsl_sdpa_bwd_split";
constexpr const char* GRAPH_MATCHER = "hipkernel.flydsl_sdpa_bwd_split.graph_match";
constexpr const char* SHARED_WORKSPACE_TOKEN = "ws.bytes";
constexpr const char* DQ_DISPATCH = "hipkernel.flydsl_sdpa_bwd_split.dq.dispatch";
constexpr const char* DQ_REDUCE_DISPATCH = "hipkernel.flydsl_sdpa_bwd_split.dq_reduce.dispatch";
constexpr const char* DQ_U2_DISPATCH = "hipkernel.flydsl_sdpa_bwd_split.dq_u2.dispatch";
constexpr const char* DQ_SPLIT_KV_DISPATCH = "hipkernel.flydsl_sdpa_bwd_split.dq_split_kv.dispatch";
constexpr const char* DKDV_DISPATCH = "hipkernel.flydsl_sdpa_bwd_split.dkdv.dispatch";
constexpr const char* DKDV_U2_DISPATCH = "hipkernel.flydsl_sdpa_bwd_split.dkdv_u2.dispatch";
constexpr const char* DKDV_SPLIT_Q_DISPATCH
    = "hipkernel.flydsl_sdpa_bwd_split.dkdv_split_q.dispatch";
constexpr const char* DKDV_U2_SPLIT_Q_DISPATCH
    = "hipkernel.flydsl_sdpa_bwd_split.dkdv_u2_split_q.dispatch";
constexpr const char* DQ_LAUNCH = "dq";
constexpr const char* DKDV_LAUNCH = "dkdv";
constexpr const char* DVONLY_LAUNCH = "dvonly";
constexpr const char* REDUCE_LAUNCH = "dbias_reduce";
constexpr const char* SPLIT_REDUCE_LAUNCH = "split_reduce";
constexpr const char* TAILZERO_LAUNCH = "tailzero";
constexpr const char* PREP_DISPATCH = "hipkernel.flydsl_sdpa_bwd_split.prep.dispatch";
constexpr const char* PREP_SINK_DISPATCH = "hipkernel.flydsl_sdpa_bwd_split.prep_sink.dispatch";
constexpr const char* PREP_LAUNCH = "prep";
constexpr const char* DSINK_REDUCE_LAUNCH = "dsink_reduce";

/// The rows one slot ships, per dtype, as the generators emit them.
struct SlotCount
{
    const char* slot;
    size_t rows;
    size_t bf16;
    size_t f16;
    size_t fp32;
};

/// What one dtype class (the 16-bit dtypes, or fp32) of an architecture's shard is built as: an
/// architecture's ladders and dBias form may differ between the two.
struct DtypeShape
{
    /// The dQ-accumulation tiles (`head_dim`) the rows are built for, ascending.
    std::vector<int64_t> tiles;
    /// Whether prep's `floor` is the numeric rung below its tile (rather than a label).
    bool prepFloorIsRungBelow;
    /// Whether the reduce kernel of the dq rows that serve a dB-storing bias is a standalone
    /// companion object (and those rows stage no bias, as on gfx11), rather than a second kernel
    /// of the dQ code object. Every row launches it through `sources` either way.
    bool reduceStandalone;
};

/// What the shard of one architecture family holds.
struct SplitContent
{
    std::array<SlotCount, 3> slots;
    DtypeShape shape16Bit;
    DtypeShape shapeFp32;
    std::set<std::string> dforms;
    /// prep rows that are the sink twin, with its two extra arguments.
    size_t prepSinkRows;
    /// Values of prep's `sink` field and dkdv's `gqa_pack` field.
    std::set<int64_t> sinkValues;
    std::set<int64_t> gqaPackValues;
    /// dq rows that serve a dB-storing bias and so name the dBias reduce kernel.
    size_t reduceRows;
    /// The dBias reduce kernel's symbol, per dtype width.
    const char* reduceSymbol16Bit;
    const char* reduceSymbolFp32;
    /// The reduce symbol of a 16-bit row with an f32 bias (the fp32 reduce companion; gfx90a and
    /// gfx942 build it from the gfx11 kernel, their fp32-query rows carry the gfx950 one).
    const char* reduceSymbolF32Bias16Bit;
    /// Distinct standalone code objects the reduce launch of `sources` names (the dq op's
    /// companions).
    size_t companions;
    /// The dkdv slot's launch grids, as the KMD names them (a shard may use both spellings).
    std::set<std::string> dkdvGrids;
    /// The content directory name of the verdict table's arch family (the manifests the table's
    /// hashes name); nullptr where the table does not apply.
    const char* verdictContent;
    /// The verdict table's file name beside the staged manifests; nullptr where it does not apply.
    const char* verdictTable;
    /// Tail-zero companion entries the dq rows' `sources` name (one per dtype; entries of two
    /// dtypes may resolve to the same object, whose bytes do not depend on the dtype), and the
    /// kernel symbol each dtype class carries.
    size_t tailzeroEntries;
    const char* tailzeroSymbol16Bit;
    const char* tailzeroSymbolFp32;

    const DtypeShape& shapeOf(const std::string& dtype) const
    {
        return dtype == "fp32" ? shapeFp32 : shape16Bit;
    }
};

const SplitContent GFX950_CONTENT{
    {{{"prep", 108, 36, 36, 36}, {"dkdv", 1359, 569, 506, 284}, {"dq", 958, 371, 370, 217}}},
    {{32, 64, 96, 128, 160, 192, 224, 256, 384, 512}, false, false},
    {{32, 64, 96, 128, 160, 192, 224, 256, 384, 512}, false, false},
    {"rt", "bk"},
    54,
    {-1, 1},
    {-1, 1},
    297,
    "fmha_bwd_dbias_reduce_gfx950_kernel_1",
    "fmha_bwd_dbias_reduce_f32_gfx950_kernel_1",
    "fmha_bwd_dbias_reduce_f32_gfx950_kernel_1",
    0,
    {"kheads_by_kvblocks_by_seqs"},
    nullptr,
    nullptr,
    3,
    "fmha_bwd_tailzero_gfx950_kernel_0",
    "fmha_bwd_tailzero_gfx950_kernel_0"};

const SplitContent GFX11_CONTENT{
    {{{"prep", 66, 22, 22, 22}, {"dkdv", 272, 100, 100, 72}, {"dq", 244, 89, 89, 66}}},
    {{16, 32, 48, 64, 80, 96, 128, 160, 192, 224, 256}, true, true},
    {{16, 32, 48, 64, 80, 96, 128, 160, 192, 224, 256}, true, true},
    {"bk"},
    33,
    {0, 1},
    {0},
    78,
    "fmha_bwd_dbias_reduce_gfx11_kernel_0",
    "fmha_bwd_dbias_reduce_f32_gfx11_kernel_0",
    "fmha_bwd_dbias_reduce_f32_gfx11_kernel_0",
    3,
    {"kvblocks_by_kheads_by_seqs"},
    "gfx11-generic",
    "sdpa_bwd_gfx11_verdicts.csv",
    3,
    "fmha_bwd_tailzero_gfx11_kernel_0",
    "fmha_bwd_tailzero_gfx11_kernel_0"};

// Row counts of the installed gfx12 content: the instances of each op's `manifest.json` per dtype, with dkdv's
// dV-only rows (8 per 16-bit dtype, the `dvonly` launch of a dK-only row) not counted as for gfx11. The reduce and
// tail-zero companions are the RDNA kernels' (the gfx11-named symbols), as the gfx12 tables share the gfx11 builder.
const SplitContent GFX12_CONTENT{
    {{{"prep", 84, 30, 30, 24}, {"dkdv", 356, 138, 138, 80}, {"dq", 298, 113, 113, 72}}},
    {{16, 32, 48, 64, 80, 96, 128, 160, 192, 224, 256, 320, 384, 448, 512}, true, true},
    {{16, 32, 48, 64, 80, 96, 128, 160, 192, 224, 256, 512}, true, true},
    {"bk"},
    42,
    {0, 1},
    {0},
    96,
    "fmha_bwd_dbias_reduce_gfx11_kernel_0",
    "fmha_bwd_dbias_reduce_f32_gfx11_kernel_0",
    "fmha_bwd_dbias_reduce_f32_gfx11_kernel_0",
    3,
    {"kvblocks_by_kheads_by_seqs"},
    "gfx12-generic",
    "sdpa_bwd_gfx12_verdicts.csv",
    3,
    "fmha_bwd_tailzero_gfx11_kernel_0",
    "fmha_bwd_tailzero_gfx11_kernel_0"};

// Row counts of the installed gfx90a content: the instances of each op's `manifest.json` per dtype, with
// dkdv's dV-only rows (16, the `dvonly` launch of a dK-only row) not counted since they carry no descriptor row of
// their own. The tail-zero companions of the 16-bit rows are the gfx11 kernel's, those of the fp32 rows the gfx950 one.
const SplitContent GFX90A_CONTENT{
    {{{"prep", 66, 24, 24, 18}, {"dkdv", 278, 102, 102, 74}, {"dq", 241, 91, 90, 60}}},
    {{16, 32, 48, 64, 80, 96, 128, 160, 192, 224, 256, 512}, true, true},
    {{32, 64, 96, 128, 160, 192, 224, 256, 512}, false, false},
    {"bk"},
    33,
    {-1, 0, 1},
    {-1, 0},
    76,
    "fmha_bwd_dbias_reduce_gfx11_kernel_0",
    "fmha_bwd_dbias_reduce_f32_gfx950_kernel_1",
    "fmha_bwd_dbias_reduce_f32_gfx11_kernel_0",
    3,
    {"kheads_by_kvblocks_by_seqs", "kvblocks_by_kheads_by_seqs"},
    "gfx90a",
    "sdpa_bwd_gfx90a_verdicts.csv",
    3,
    "fmha_bwd_tailzero_gfx11_kernel_0",
    "fmha_bwd_tailzero_gfx950_kernel_0"};

// Row counts of the installed gfx942 content, counted as for gfx90a: the gfx90a inventory with every dkdv row
// launched head-fastest.
const SplitContent GFX942_CONTENT{
    {{{"prep", 66, 24, 24, 18}, {"dkdv", 278, 102, 102, 74}, {"dq", 236, 91, 91, 54}}},
    {{16, 32, 48, 64, 80, 96, 128, 160, 192, 224, 256, 512}, true, true},
    {{32, 64, 96, 128, 160, 192, 224, 256, 512}, false, false},
    {"bk"},
    33,
    {-1, 0, 1},
    {-1, 0},
    74,
    "fmha_bwd_dbias_reduce_gfx11_kernel_0",
    "fmha_bwd_dbias_reduce_f32_gfx950_kernel_1",
    "fmha_bwd_dbias_reduce_f32_gfx11_kernel_0",
    3,
    {"kheads_by_kvblocks_by_seqs"},
    "gfx942",
    "sdpa_bwd_gfx942_verdicts.csv",
    3,
    "fmha_bwd_tailzero_gfx11_kernel_0",
    "fmha_bwd_tailzero_gfx950_kernel_0"};

/// The inventory for the architecture the census entry names; the architecture is never read
/// from the descriptors being counted. nullptr for an architecture the engine has no
/// content for.
const SplitContent* contentOf(const std::string& arch)
{
    if(arch == "gfx950")
    {
        return &GFX950_CONTENT;
    }
    if(arch == "gfx90a")
    {
        return &GFX90A_CONTENT;
    }
    if(arch == "gfx942")
    {
        return &GFX942_CONTENT;
    }
    // Every gfx11 member is served by the one gfx11-generic content.
    if(arch.rfind("gfx11", 0) == 0)
    {
        return &GFX11_CONTENT;
    }
    // Every gfx12 member is served by the one gfx12-generic content.
    if(arch.rfind("gfx12", 0) == 0)
    {
        return &GFX12_CONTENT;
    }
    return nullptr;
}

class TestFlydslSdpaBwdSplitPacks : public ::testing::Test
{
protected:
    void SetUp() override
    {
        const auto arch = hipdnn_data_sdk::utilities::getEnv("HIPDNN_TEST_EXPECTED_ARCH");
        ASSERT_FALSE(arch.empty())
            << "HIPDNN_TEST_EXPECTED_ARCH is unset, so this census has no expectation to "
               "check against; the architecture is supplied by the census entry.";
        _arch = arch;
        _content = contentOf(arch);
        ASSERT_NE(_content, nullptr) << "no split SDPA backward inventory is recorded for " << arch;
    }

    const SplitContent& content() const
    {
        return *_content;
    }

    const std::string& arch() const
    {
        return _arch;
    }

private:
    std::string _arch;
    const SplitContent* _content = nullptr;
};

const SlotDescriptorSet& slotOf(const DescriptorSet& set, const char* name)
{
    for(const auto& slot : set.slots)
    {
        if(slot.name == name)
        {
            return slot;
        }
    }
    throw std::runtime_error(std::string("no slot named ") + name);
}

/// The dispatch symbol each dispatch descriptor id of @p set resolves to.
std::map<DescriptorId, std::string> dispatchSymbolsOf(const DescriptorSet& set)
{
    std::map<DescriptorId, std::string> symbols;
    for(const auto& dispatch : set.dispatches)
    {
        symbols[dispatch.id] = dispatch.dispatchSymbol;
    }
    return symbols;
}

/// Whether @p kernel is a row of V heads of its own (`u2_role` not `none`).
bool isU2Row(const KernelDescriptor& kernel)
{
    const auto it = kernel.metadata.find("u2_role");
    if(it == kernel.metadata.end())
    {
        return false;
    }
    const auto* role = std::get_if<std::string>(&it->second);
    return role != nullptr && *role != "none";
}

template <typename Kernel>
bool isSplitQRow(const Kernel& kernel)
{
    const auto* value = tryGetMetadataField<int64_t>(kernel.metadata, "split_q");
    return value != nullptr && *value == 1;
}

template <typename Kernel>
bool isSplitKvRow(const Kernel& kernel)
{
    const auto* value = tryGetMetadataField<int64_t>(kernel.metadata, "split_kv");
    return value != nullptr && *value == 1;
}

size_t kernelCount(const SlotDescriptorSet& slot)
{
    size_t kernels = 0;
    for(const auto& pack : slot.packs)
    {
        kernels += pack.kernels.size();
    }
    return kernels;
}

TEST_F(TestFlydslSdpaBwdSplitPacks, IsOneSlottedEngineWithANativeGraphMatchAndAKernelMatcherPerSlot)
{
    const auto& set = loadedSet(ENGINE_NAME);

    EXPECT_EQ(set.engine.graphMatchNativeSymbol, GRAPH_MATCHER);
    EXPECT_EQ(set.engine.sharedWorkspaceToken, SHARED_WORKSPACE_TOKEN);
    // A slotted engine's selection state is per slot.
    EXPECT_TRUE(set.packs.empty());

    ASSERT_EQ(set.slots.size(), content().slots.size());
    for(size_t index = 0; index < content().slots.size(); ++index)
    {
        EXPECT_EQ(set.slots[index].name, content().slots[index].slot);
        EXPECT_FALSE(set.slots[index].packs.empty()) << content().slots[index].slot;
    }

    std::set<std::string> kernelMatchers;
    for(const auto& matcher : set.matchers)
    {
        EXPECT_EQ(matcher.scope, MatchScope::KERNEL) << matcher.matchSymbol;
        kernelMatchers.insert(matcher.matchSymbol);
    }
    EXPECT_EQ(kernelMatchers,
              (std::set<std::string>{"hipkernel.flydsl_sdpa_bwd_split.prep.kernel_match",
                                     "hipkernel.flydsl_sdpa_bwd_split.dkdv.kernel_match",
                                     "hipkernel.flydsl_sdpa_bwd_split.dq.kernel_match"}));

    // Every shard ships the multi-launch dq dispatch of the rows that carry the reduce kernel as a
    // launch; the two V-head dispatches exactly where a row of V heads of its own is shipped.
    std::set<std::string> expectedDispatches{
        PREP_DISPATCH, DKDV_DISPATCH, DQ_DISPATCH, DQ_REDUCE_DISPATCH};
    // The sink twins ride their own two-launch dispatch, exactly where they are shipped.
    if(content().prepSinkRows > 0)
    {
        expectedDispatches.insert(PREP_SINK_DISPATCH);
    }
    for(const auto& pack : slotOf(set, "dkdv").packs)
    {
        const bool hasU2SplitQ = std::any_of(
            pack.kernels.begin(), pack.kernels.end(), [](const KernelDescriptor& kernel) {
                return isU2Row(kernel) && isSplitQRow<KernelDescriptor>(kernel);
            });
        const bool hasU2Only = std::any_of(
            pack.kernels.begin(), pack.kernels.end(), [](const KernelDescriptor& kernel) {
                return isU2Row(kernel) && !isSplitQRow<KernelDescriptor>(kernel);
            });
        const bool hasSplitQOnly = std::any_of(
            pack.kernels.begin(), pack.kernels.end(), [](const KernelDescriptor& kernel) {
                return !isU2Row(kernel) && isSplitQRow<KernelDescriptor>(kernel);
            });
        if(hasU2SplitQ)
        {
            expectedDispatches.insert(DKDV_U2_SPLIT_Q_DISPATCH);
        }
        if(hasU2Only)
        {
            expectedDispatches.insert(DKDV_U2_DISPATCH);
        }
        if(hasSplitQOnly)
        {
            expectedDispatches.insert(DKDV_SPLIT_Q_DISPATCH);
        }
    }
    for(const auto& pack : slotOf(set, "dq").packs)
    {
        if(std::any_of(pack.kernels.begin(), pack.kernels.end(), isU2Row))
        {
            expectedDispatches.insert(DQ_U2_DISPATCH);
        }
        if(std::any_of(pack.kernels.begin(), pack.kernels.end(), isSplitKvRow<KernelDescriptor>))
        {
            expectedDispatches.insert(DQ_SPLIT_KV_DISPATCH);
        }
    }
    std::set<std::string> dispatches;
    for(const auto& dispatch : set.dispatches)
    {
        dispatches.insert(dispatch.dispatchSymbol);
    }
    EXPECT_EQ(dispatches, expectedDispatches);
}

TEST_F(TestFlydslSdpaBwdSplitPacks, ShipsEverySplitRowOnceAndNoKernelInTwoSlots)
{
    const auto& set = loadedSet(ENGINE_NAME);
    const auto dispatchSymbols = dispatchSymbolsOf(set);

    const std::set<std::string> dtypes{"f16", "bf16", "fp32"};

    // The numeric floor of a prep row is the rung below its tile on the dtype's own ladder;
    // the lowest rung has none.
    const auto rungBelowOf = [](const DtypeShape& shape) {
        std::map<int64_t, std::string> rungBelow;
        for(size_t index = 0; index < shape.tiles.size(); ++index)
        {
            rungBelow[shape.tiles[index]]
                = index == 0 ? std::string("0") : std::to_string(shape.tiles[index - 1]);
        }
        return rungBelow;
    };
    const std::map<int64_t, std::string> rungBelow16Bit = rungBelowOf(content().shape16Bit);
    const std::map<int64_t, std::string> rungBelowFp32 = rungBelowOf(content().shapeFp32);

    std::set<std::string> names;
    std::set<DescriptorId> ids;
    size_t total = 0;
    size_t reduceRows = 0;
    size_t sourcesRows = 0;
    std::set<std::string> companions;
    std::map<std::string, std::set<std::string>> tailzeroByDtype;
    // The dsink_reduce companion objects the sink twins' `sources` name, per dtype.
    std::map<std::string, std::set<std::string>> dsinkReduceByDtype;
    std::map<std::string, std::set<std::string>> tailzeroHvByDtype;
    // The `lds` and the `direct` bias rows of the dq slot, per dtype: the chunk-contract rule
    // keeps an aligned 16-bit bias off a `direct` row that has a staged alternative, and a row
    // above the largest staged tile has none.
    struct DirectRow
    {
        std::string name;
        std::string dtype;
        int64_t tile;
        std::string stage;
    };
    std::vector<DirectRow> dqBiasRows;
    std::map<std::string, int64_t> largestLdsTile;
    for(const auto& expected : content().slots)
    {
        SCOPED_TRACE(expected.slot);
        const std::string slotName = expected.slot;
        const auto& slot = slotOf(set, expected.slot);
        std::map<std::string, size_t> perDtype;
        size_t kernels = 0;
        for(const auto& pack : slot.packs)
        {
            // A pack is wholly single-launch or wholly multi-launch: its dispatch handler
            // reads one or the other.
            const bool multiLaunch = !pack.kernels.empty() && !pack.kernels.front().sources.empty();
            // A row of V heads of its own is bound by the V-head dispatch of its slot and no
            // other row is: the pack's dispatch is the one the rows' roles name.
            const auto& packDispatch = dispatchSymbols.at(pack.dispatchId);
            for(const auto& kernel : pack.kernels)
            {
                ++kernels;
                names.insert(kernel.name);
                ids.insert(kernel.id);
                EXPECT_EQ(!kernel.sources.empty(), multiLaunch) << kernel.name;

                const auto integer = [&](const char* field) {
                    const auto* value = tryGetMetadataField<int64_t>(kernel.metadata, field);
                    EXPECT_NE(value, nullptr)
                        << kernel.name << " lacks the integer field " << field;
                    return value == nullptr ? int64_t{0} : *value;
                };
                const auto text = [&](const char* field) {
                    const auto* value = tryGetMetadataField<std::string>(kernel.metadata, field);
                    EXPECT_NE(value, nullptr) << kernel.name << " lacks the string field " << field;
                    return value == nullptr ? std::string() : *value;
                };
                const auto dtype = text("dtype");
                EXPECT_EQ(dtypes.count(dtype), 1U) << kernel.name;
                ++perDtype[dtype];
                const auto& shape = content().shapeOf(dtype);
                const auto headDim = integer("head_dim");
                EXPECT_EQ(std::count(shape.tiles.begin(), shape.tiles.end(), headDim), 1)
                    << kernel.name;
                EXPECT_GT(integer("head_dim_v"), 0) << kernel.name;
                EXPECT_EQ(content().dforms.count(text("dform")), 1U) << kernel.name;
                const auto floorLabel = text("floor");
                EXPECT_FALSE(floorLabel.empty()) << kernel.name;
                for(const char* flag : {"causal", "has_bias", "has_dropout", "padded", "hints"})
                {
                    const auto value = integer(flag);
                    EXPECT_TRUE(value == 0 || value == 1) << kernel.name << " " << flag;
                }
                const bool hasBias = integer("has_bias") == 1;
                EXPECT_FALSE(hasBias && integer("causal") == 1) << kernel.name;

                // C1: the f32-bias flag and the V-head role of dkdv and dq rows. An f32 bias
                // rides a 16-bit query; a row of V heads of its own has no bias and is not
                // fp32; the role is the slot's own.
                if(slotName != "prep")
                {
                    const auto biasF32 = integer("bias_f32");
                    EXPECT_TRUE(biasF32 == 0 || biasF32 == 1) << kernel.name;
                    EXPECT_FALSE(biasF32 == 1 && (!hasBias || dtype == "fp32")) << kernel.name;
                    const auto role = text("u2_role");
                    EXPECT_TRUE(role == "none" || role == (slotName == "dkdv" ? "dk" : "dq"))
                        << kernel.name << " u2_role " << role;
                    EXPECT_FALSE(role != "none" && (hasBias || dtype == "fp32")) << kernel.name;
                    if(slotName == "dkdv")
                    {
                        const bool splitQ = isSplitQRow(kernel);
                        const char* wantDispatch = DKDV_DISPATCH;
                        if(role == "dk" && splitQ)
                        {
                            wantDispatch = DKDV_U2_SPLIT_Q_DISPATCH;
                        }
                        else if(splitQ)
                        {
                            wantDispatch = DKDV_SPLIT_Q_DISPATCH;
                        }
                        else if(role == "dk")
                        {
                            wantDispatch = DKDV_U2_DISPATCH;
                        }
                        EXPECT_EQ(packDispatch, wantDispatch) << kernel.name;
                        EXPECT_EQ(!kernel.sources.empty(), role == "dk" || splitQ) << kernel.name;
                        if(role == "dk" && splitQ)
                        {
                            EXPECT_EQ(kernel.sources.size(), 3U) << kernel.name;
                            EXPECT_EQ(kernel.sources.count(DKDV_LAUNCH), 1U) << kernel.name;
                            EXPECT_EQ(kernel.sources.count(DVONLY_LAUNCH), 1U) << kernel.name;
                            EXPECT_EQ(kernel.sources.count(SPLIT_REDUCE_LAUNCH), 1U) << kernel.name;
                        }
                        else if(role == "dk")
                        {
                            EXPECT_EQ(kernel.sources.size(), 2U) << kernel.name;
                            EXPECT_EQ(kernel.sources.count(DKDV_LAUNCH), 1U) << kernel.name;
                            EXPECT_EQ(kernel.sources.count(DVONLY_LAUNCH), 1U) << kernel.name;
                        }
                        else if(splitQ)
                        {
                            EXPECT_EQ(kernel.sources.size(), 2U) << kernel.name;
                            EXPECT_EQ(kernel.sources.count(DKDV_LAUNCH), 1U) << kernel.name;
                            EXPECT_EQ(kernel.sources.count(SPLIT_REDUCE_LAUNCH), 1U) << kernel.name;
                        }
                    }
                    else
                    {
                        if(role == "dq")
                        {
                            EXPECT_EQ(packDispatch, DQ_U2_DISPATCH) << kernel.name;
                        }
                        else if(isSplitKvRow(kernel))
                        {
                            EXPECT_EQ(packDispatch, DQ_SPLIT_KV_DISPATCH) << kernel.name;
                        }
                        else
                        {
                            EXPECT_TRUE(packDispatch == DQ_DISPATCH
                                        || packDispatch == DQ_REDUCE_DISPATCH)
                                << kernel.name << " is dispatched by " << packDispatch;
                        }
                    }
                }

                if(slotName == "prep")
                {
                    EXPECT_EQ(content().sinkValues.count(integer("sink")), 1U) << kernel.name;
                    // The sink twin is the prep row of two launches, the twin then the dSink
                    // reduce kernel, bound by the prep_sink dispatch; every other prep row is
                    // one launch of the plain dispatch.
                    const bool twin = integer("sink") == 1;
                    EXPECT_EQ(packDispatch, twin ? PREP_SINK_DISPATCH : PREP_DISPATCH)
                        << kernel.name;
                    EXPECT_EQ(!kernel.sources.empty(), twin) << kernel.name;
                    if(twin)
                    {
                        EXPECT_EQ(kernel.sources.size(), 2U) << kernel.name;
                        EXPECT_EQ(kernel.sources.count(PREP_LAUNCH), 1U) << kernel.name;
                        ASSERT_EQ(kernel.sources.count(DSINK_REDUCE_LAUNCH), 1U) << kernel.name;
                        dsinkReduceByDtype[dtype].insert(
                            kernel.sources.at(DSINK_REDUCE_LAUNCH).sha256);
                    }
                    EXPECT_EQ(text("grid"), "qblocks_by_heads_by_seqs") << kernel.name;
                    const auto& rungBelow = dtype == "fp32" ? rungBelowFp32 : rungBelow16Bit;
                    if(shape.prepFloorIsRungBelow && rungBelow.count(headDim) == 1)
                    {
                        EXPECT_EQ(floorLabel, rungBelow.at(headDim)) << kernel.name;
                    }
                }
                else if(slotName == "dkdv")
                {
                    EXPECT_EQ(content().gqaPackValues.count(integer("gqa_pack")), 1U)
                        << kernel.name;
                    EXPECT_GT(integer("block_threads"), 0) << kernel.name;
                    EXPECT_GT(integer("block_kv"), 0) << kernel.name;
                    EXPECT_EQ(content().dkdvGrids.count(text("grid")), 1U) << kernel.name;
                }
                else
                {
                    const auto storeDb = integer("store_db");
                    EXPECT_GT(integer("block_threads"), 0) << kernel.name;
                    EXPECT_GT(integer("block_m"), 0) << kernel.name;
                    EXPECT_EQ(text("grid"), "qheads_by_qblocks_by_seqs") << kernel.name;
                    const auto stage = text("bias_stage");
                    const auto resolved = text("bias_stage_resolved");
                    EXPECT_TRUE(resolved == "lds" || resolved == "direct"
                                || resolved == "direct_only" || resolved == "na")
                        << kernel.name << " bias_stage_resolved " << resolved;
                    EXPECT_EQ(resolved == "na", !hasBias) << kernel.name;
                    if(hasBias)
                    {
                        // Only a 16-bit bias with no f32 flag is staged; every row that cannot
                        // be (gfx11, f32 bias, fp32 query) is direct_only.
                        const bool stageable = dtype != "fp32" && integer("bias_f32") == 0
                                               && arch().rfind("gfx11", 0) != 0
                                               && arch().rfind("gfx12", 0) != 0;
                        EXPECT_FALSE(resolved == "lds" && !stageable) << kernel.name;
                        EXPECT_FALSE(resolved == "direct" && !stageable) << kernel.name;
                        EXPECT_FALSE(!stageable && resolved != "direct_only") << kernel.name;
                        if(stageable)
                        {
                            dqBiasRows.push_back({kernel.name, dtype, headDim, resolved});
                            if(resolved == "lds")
                            {
                                largestLdsTile[dtype] = std::max(largestLdsTile[dtype], headDim);
                            }
                        }
                    }

                    // A dB-storing bias object carries the dBias reduce kernel of its scratch
                    // width: the fp32 one for an fp32 query or an f32 bias, the 16-bit one
                    // otherwise (a 16-bit f32-bias row of gfx90a/gfx942 names the fp32 reduce
                    // companion built from the gfx11 kernel). A bias row built without the dBias store carries none.
                    const bool storesDb = hasBias && storeDb != 0;
                    const auto reduce = text("reduce_symbol");
                    const auto storedSymbol = [&]() -> const char* {
                        if(dtype == "fp32")
                        {
                            return content().reduceSymbolFp32;
                        }
                        if(integer("bias_f32") == 1)
                        {
                            return content().reduceSymbolF32Bias16Bit;
                        }
                        return content().reduceSymbol16Bit;
                    }();
                    const std::string expectedSymbol
                        = !storesDb ? std::string() : std::string(storedSymbol);
                    EXPECT_EQ(reduce, expectedSymbol) << kernel.name;
                    reduceRows += reduce.empty() ? 0 : 1;

                    // Every dq row is a multi-launch pack: the dQ kernel, the tail-zero
                    // kernel and, on a pack that carries the reduce kernel as a launch, the
                    // dBias reduce kernel of a dB-storing bias row.
                    EXPECT_TRUE(multiLaunch) << kernel.name;
                    const bool reduceLaunch = storesDb;
                    if(shape.reduceStandalone)
                    {
                        // The reduce pack: bias rows storing dBias and staging none, except the
                        // f32-bias rows built without the dBias store (`store_db` 0), which
                        // launch no reduce kernel.
                        if(hasBias)
                        {
                            EXPECT_TRUE(storeDb == 1 || (storeDb == 0 && integer("bias_f32") == 1))
                                << kernel.name << " store_db " << storeDb;
                        }
                        else
                        {
                            EXPECT_EQ(storeDb, -1) << kernel.name;
                        }
                        EXPECT_EQ(stage, hasBias ? "none" : "auto") << kernel.name;
                    }
                    else
                    {
                        EXPECT_TRUE(stage == "auto" || stage == "direct") << kernel.name;
                        EXPECT_TRUE(storeDb == -1 || storeDb == 0) << kernel.name;
                    }
                    std::vector<const char*> launches{DQ_LAUNCH, TAILZERO_LAUNCH};
                    if(reduceLaunch)
                    {
                        launches.push_back(REDUCE_LAUNCH);
                    }
                    if(isSplitKvRow(kernel))
                    {
                        launches.push_back(SPLIT_REDUCE_LAUNCH);
                    }
                    ++sourcesRows;
                    EXPECT_EQ(kernel.sources.size(), launches.size()) << kernel.name;
                    EXPECT_EQ(kernel.source.kind, KernelSourceKind::EMBEDDED_SOURCE)
                        << kernel.name << ": `source` is left default beside `sources`";
                    for(const char* launch : launches)
                    {
                        const auto entry = kernel.sources.find(launch);
                        ASSERT_NE(entry, kernel.sources.end())
                            << kernel.name << " lacks the launch " << launch;
                        EXPECT_EQ(entry->second.kind, KernelSourceKind::KPACK)
                            << kernel.name << " " << launch;
                        EXPECT_FALSE(entry->second.sha256.empty()) << kernel.name << " " << launch;
                    }
                    if(reduceLaunch)
                    {
                        const auto& reduceEntry = kernel.sources.at(REDUCE_LAUNCH);
                        EXPECT_EQ(reduceEntry.symbol, reduce) << kernel.name;
                        if(shape.reduceStandalone)
                        {
                            companions.insert(reduceEntry.sha256);
                        }
                        else
                        {
                            // The reduce is a second kernel of the row's own object.
                            const auto& dqEntry = kernel.sources.at(DQ_LAUNCH);
                            EXPECT_EQ(reduceEntry.sha256, dqEntry.sha256) << kernel.name;
                            EXPECT_EQ(reduceEntry.tocKey, dqEntry.tocKey) << kernel.name;
                        }
                    }
                    const auto& zeroEntry = kernel.sources.at(TAILZERO_LAUNCH);
                    if(text("u2_role") == "dq")
                    {
                        // The V-head object, one per dtype entry like the other.
                        std::string hvSymbol = content().tailzeroSymbol16Bit;
                        hvSymbol.replace(hvSymbol.find("tailzero"), 8, "tailzero_hv");
                        EXPECT_EQ(zeroEntry.symbol, hvSymbol) << kernel.name;
                        tailzeroHvByDtype[dtype].insert(zeroEntry.sha256);
                    }
                    else
                    {
                        EXPECT_EQ(zeroEntry.symbol,
                                  dtype == "fp32" ? content().tailzeroSymbolFp32
                                                  : content().tailzeroSymbol16Bit)
                            << kernel.name;
                        tailzeroByDtype[dtype].insert(zeroEntry.sha256);
                    }
                }
                if(kernel.sources.empty())
                {
                    EXPECT_EQ(kernel.source.kind, KernelSourceKind::KPACK) << kernel.name;
                }
            }
        }
        EXPECT_EQ(kernels, expected.rows);
        EXPECT_EQ(kernelCount(slot), expected.rows);
        EXPECT_EQ(perDtype["bf16"], expected.bf16);
        EXPECT_EQ(perDtype["f16"], expected.f16);
        EXPECT_EQ(perDtype["fp32"], expected.fp32);
        total += kernels;
    }

    // The tile rule: a stageable bias row above the largest staged tile of its dtype has no
    // staged alternative and is direct_only; a row at or below it that is direct has one.
    for(const auto& row : dqBiasRows)
    {
        SCOPED_TRACE(row.name);
        if(row.tile > largestLdsTile[row.dtype])
        {
            EXPECT_EQ(row.stage, "direct_only");
        }
        else
        {
            EXPECT_NE(row.stage, "direct_only");
        }
    }
    EXPECT_EQ(names.size(), total) << "a name is shipped twice";
    EXPECT_EQ(ids.size(), total) << "a kernel id is shipped twice or in two slots";
    EXPECT_EQ(reduceRows, content().reduceRows);
    EXPECT_EQ(sourcesRows, content().slots[2].rows);
    EXPECT_EQ(companions.size(), content().companions);
    EXPECT_EQ(tailzeroByDtype.size(), content().tailzeroEntries);
    if(content().prepSinkRows > 0)
    {
        // One dSink reduce object per dtype (bf16, f16, fp32), named by every twin of that dtype.
        EXPECT_EQ(dsinkReduceByDtype.size(), 3U);
        for(const auto& [dtype, objects] : dsinkReduceByDtype)
        {
            EXPECT_EQ(objects.size(), 1U) << dtype << ": one dsink_reduce object per dtype";
            EXPECT_EQ(objects.count(std::string()), 0U) << dtype << ": the entry names no object";
        }
    }
    else
    {
        EXPECT_TRUE(dsinkReduceByDtype.empty());
    }
    for(const auto& [dtype, objects] : tailzeroByDtype)
    {
        EXPECT_EQ(objects.size(), 1U) << dtype << ": one tail-zero object per dtype entry";
        EXPECT_EQ(objects.count(std::string()), 0U) << dtype << ": the entry names no object";
    }
    for(const auto& [dtype, objects] : tailzeroHvByDtype)
    {
        EXPECT_NE(dtype, "fp32") << "a V-head dq row of fp32 is declined";
        EXPECT_EQ(objects.size(), 1U) << dtype << ": one V-head tail-zero object per dtype";
        EXPECT_EQ(objects.count(std::string()), 0U) << dtype << ": the entry names no object";
    }
}

TEST_F(TestFlydslSdpaBwdSplitPacks, EveryKernelDeclaresItsSlotsSignature)
{
    const auto& set = loadedSet(ENGINE_NAME);

    // A run of @p count consecutive arguments of one kind and size.
    struct Run
    {
        const char* kind;
        uint32_t size;
        size_t count;
    };
    using Signature = std::vector<std::pair<const char*, uint32_t>>;
    const auto expand = [](const std::vector<Run>& runs) {
        Signature slots;
        for(const auto& run : runs)
        {
            for(size_t index = 0; index < run.count; ++index)
            {
                slots.emplace_back(run.kind, run.size);
            }
        }
        return slots;
    };

    // The offset arguments follow the seqinfo pointers: an i64 multiplier for Q and K, then an
    // (offset pointer, i64 multiplier) pair for each other tensor the kernel addresses.
    const auto pairs = [](size_t count) {
        std::vector<Run> runs;
        for(size_t index = 0; index < count; ++index)
        {
            runs.push_back({"global_buffer", 8, 1});
            runs.push_back({"by_value", 8, 1});
        }
        return runs;
    };
    const auto join = [](std::vector<Run> head, const std::vector<Run>& tail) {
        head.insert(head.end(), tail.begin(), tail.end());
        return head;
    };
    // `_PARAMS["prep"]`: seven pointers (O DO LSE LSE_ws Delta seqinfo_q0 seqinfo_q1), the
    // offset pairs of O and dO, the stats' offset pointer, multiplier and three i64 strides,
    // five i32, six i64 strides: 27 arguments. The sink twin adds the `sink` and `sinkterm`
    // pointers.
    const auto prepRuns = join(
        join({{"global_buffer", 8, 7}}, pairs(2)),
        {{"global_buffer", 8, 1}, {"by_value", 8, 4}, {"by_value", 4, 5}, {"by_value", 8, 6}});
    const auto prep = expand(prepRuns);
    const auto prepSink = expand(join(prepRuns, {{"global_buffer", 8, 2}}));
    // `_PARAMS["dsink_reduce"]`: the term and dSink pointers, i32 batch, the two seqinfo
    // pointers, four i32 (varlen_bits, num_seqlens, max_seqlen_q, num_head_q).
    const auto dsinkReduce = expand(
        {{"global_buffer", 8, 2}, {"by_value", 4, 1}, {"global_buffer", 8, 2}, {"by_value", 4, 4}});
    // `_PARAMS["dkdv"]` and `_PARAMS["dq"]`: nine pointers and four seqinfo pointers, the Q and
    // K multipliers, the offset pairs, six i32 (varlen_bits .. window_right), the two philox
    // pointers, the i64 offset, i32 threshold, f32 scale, four i32 (heads, head dims), f32
    // sm_scale, twenty-one i64 strides and i32 rt_flags. dkdv adds the pairs of V, dO, dK and
    // dV (61 arguments), dq those of V, dO and dQ (59).
    const auto attentionTail = std::vector<Run>{{"by_value", 4, 6},
                                                {"global_buffer", 8, 2},
                                                {"by_value", 8, 1},
                                                {"by_value", 4, 1},
                                                {"by_value", 4, 1},
                                                {"by_value", 4, 4},
                                                {"by_value", 4, 1},
                                                {"by_value", 8, 21},
                                                {"by_value", 4, 1}};
    const auto dkdv = expand(
        join(join({{"global_buffer", 8, 13}, {"by_value", 8, 2}}, pairs(4)), attentionTail));
    const auto dq = expand(
        join(join({{"global_buffer", 8, 13}, {"by_value", 8, 2}}, pairs(3)), attentionTail));
    // `_PARAMS["dkdv_u2"]` and `_PARAMS["dq_u2"]`: the same lists with `num_head_v`, one more
    // i32, after `num_head_k`.
    const auto attentionTailU2 = std::vector<Run>{{"by_value", 4, 6},
                                                  {"global_buffer", 8, 2},
                                                  {"by_value", 8, 1},
                                                  {"by_value", 4, 1},
                                                  {"by_value", 4, 1},
                                                  {"by_value", 4, 5},
                                                  {"by_value", 4, 1},
                                                  {"by_value", 8, 21},
                                                  {"by_value", 4, 1}};
    const auto dkdvU2 = expand(
        join(join({{"global_buffer", 8, 13}, {"by_value", 8, 2}}, pairs(4)), attentionTailU2));
    const auto dqU2 = expand(
        join(join({{"global_buffer", 8, 13}, {"by_value", 8, 2}}, pairs(3)), attentionTailU2));
    // `_PARAMS["dkdv_split_q"]` appends (num_splits i32, stride_dk_split i64, stride_dv_split i64);
    // `_PARAMS["dq_split_kv"]` appends (num_splits i32, stride_dq_split i64);
    // `_PARAMS["dkdv_split_reduce"]`: 2 pointers, 5 i32 extents, 7 i64 strides.
    const auto dkdvSplitQ = expand(
        join(join(join({{"global_buffer", 8, 13}, {"by_value", 8, 2}}, pairs(4)), attentionTail),
             {{"by_value", 4, 1}, {"by_value", 8, 2}}));
    const auto dkdvU2SplitQ = expand(
        join(join(join({{"global_buffer", 8, 13}, {"by_value", 8, 2}}, pairs(4)), attentionTailU2),
             {{"by_value", 4, 1}, {"by_value", 8, 2}}));
    const auto dqSplitKv = expand(
        join(join(join({{"global_buffer", 8, 13}, {"by_value", 8, 2}}, pairs(3)), attentionTail),
             {{"by_value", 4, 1}, {"by_value", 8, 1}}));
    // `_PARAMS["dkdv_split_reduce"]`: 2 pointers, 5 i32 extents, 7 i64 strides, 2 varlen pointers,
    // 1 i32 varlen_bits, 1 output offset pointer, 1 i64 output offset multiplier (19 total).
    const auto splitReduce = expand({{"global_buffer", 8, 2},
                                     {"by_value", 4, 5},
                                     {"by_value", 8, 7},
                                     {"global_buffer", 8, 2},
                                     {"by_value", 4, 1},
                                     {"global_buffer", 8, 1},
                                     {"by_value", 8, 1}});
    // `_PARAMS["tailzero"]`: the dQ, dK and dV pointers, the two length pointers, seven i32
    // extents, nine i64 strides and the i32 mask. The V-head variant (`PARAMS_HV`) has eight
    // extents, `Hv` after `Hkv`.
    const auto tailzero = expand(
        {{"global_buffer", 8, 5}, {"by_value", 4, 7}, {"by_value", 8, 9}, {"by_value", 4, 1}});
    const auto tailzeroHv = expand(
        {{"global_buffer", 8, 5}, {"by_value", 4, 8}, {"by_value", 8, 9}, {"by_value", 4, 1}});

    const auto offsetsOf = [](const Signature& slots) {
        std::vector<uint32_t> offsets;
        uint32_t offset = 0;
        for(const auto& [kind, size] : slots)
        {
            offset = (offset + size - 1) / size * size;
            offsets.push_back(offset);
            offset += size;
        }
        return offsets;
    };

    const auto expectSignature =
        [&](const std::string& name, const KernelSource& source, const Signature& slots) {
            const auto offsets = offsetsOf(slots);
            const auto& signature = source.signature;
            ASSERT_EQ(signature.size(), slots.size()) << name;
            for(size_t index = 0; index < slots.size(); ++index)
            {
                EXPECT_EQ(signature[index].kind, slots[index].first) << name << " slot " << index;
                EXPECT_EQ(signature[index].size, slots[index].second) << name << " slot " << index;
                EXPECT_EQ(signature[index].offset, offsets[index]) << name << " slot " << index;
            }
        };

    // The dBias reduce kernel's own argument list: the dBias scratch and the dBias pointer,
    // then the extents and strides of the reduction (see `_PARAMS["dbias_reduce"]`).
    std::set<std::string> reduceShapes;

    for(const auto& expected : content().slots)
    {
        SCOPED_TRACE(expected.slot);
        const std::string slotName = expected.slot;
        size_t sinkTwins = 0;
        size_t kernels = 0;
        for(const auto& pack : slotOf(set, expected.slot).packs)
        {
            for(const auto& kernel : pack.kernels)
            {
                ++kernels;
                const auto* sink = tryGetMetadataField<int64_t>(kernel.metadata, "sink");
                const bool twin = slotName == "prep" && sink != nullptr && *sink == 1;
                sinkTwins += twin ? 1 : 0;
                const auto* role = tryGetMetadataField<std::string>(kernel.metadata, "u2_role");
                const bool u2 = role != nullptr && *role != "none";
                const bool splitQ = slotName == "dkdv" && isSplitQRow(kernel);
                const bool splitKv = slotName == "dq" && isSplitKvRow(kernel);
                const Signature* expectedSlots = slotName == "dkdv" ? &dkdv : &dq;
                if(u2 && splitQ)
                {
                    expectedSlots = &dkdvU2SplitQ;
                }
                else if(u2)
                {
                    expectedSlots = slotName == "dkdv" ? &dkdvU2 : &dqU2;
                }
                else if(splitQ)
                {
                    expectedSlots = &dkdvSplitQ;
                }
                else if(splitKv)
                {
                    expectedSlots = &dqSplitKv;
                }
                if(slotName == "prep")
                {
                    expectedSlots = twin ? &prepSink : &prep;
                }
                if(slotName == "prep" && !kernel.sources.empty())
                {
                    // The twin launch has the prep_sink list, then the dSink reduce kernel's.
                    expectSignature(kernel.name, kernel.sources.at(PREP_LAUNCH), *expectedSlots);
                    expectSignature(kernel.name + " dsink_reduce",
                                    kernel.sources.at(DSINK_REDUCE_LAUNCH),
                                    dsinkReduce);
                    continue;
                }
                if(kernel.sources.empty())
                {
                    expectSignature(kernel.name, kernel.source, *expectedSlots);
                    continue;
                }
                if(slotName == "dkdv")
                {
                    expectSignature(kernel.name, kernel.sources.at(DKDV_LAUNCH), *expectedSlots);
                    if(u2)
                    {
                        expectSignature(kernel.name + " dvonly",
                                        kernel.sources.at(DVONLY_LAUNCH),
                                        *expectedSlots);
                    }
                    if(splitQ)
                    {
                        expectSignature(kernel.name + " split_reduce",
                                        kernel.sources.at(SPLIT_REDUCE_LAUNCH),
                                        splitReduce);
                    }
                    continue;
                }
                // A multi-launch kernel: the dQ launch has the dq slot's argument list, the
                // tail-zero launch the tail-zero kernel's (the V-head one for a dq_u2 row), and
                // split_kv rows also launch the split_reduce companion.
                expectSignature(kernel.name, kernel.sources.at(DQ_LAUNCH), *expectedSlots);
                expectSignature(kernel.name + " tailzero",
                                kernel.sources.at(TAILZERO_LAUNCH),
                                u2 ? tailzeroHv : tailzero);
                if(splitKv)
                {
                    expectSignature(kernel.name + " split_reduce",
                                    kernel.sources.at(SPLIT_REDUCE_LAUNCH),
                                    splitReduce);
                }
                if(kernel.sources.count(REDUCE_LAUNCH) == 0)
                {
                    continue;
                }
                std::string shape;
                for(const auto& argument : kernel.sources.at(REDUCE_LAUNCH).signature)
                {
                    shape += argument.kind + std::string(":") + std::to_string(argument.size)
                             + std::string(",");
                }
                reduceShapes.insert(shape);
            }
        }
        EXPECT_EQ(kernels, expected.rows);
        EXPECT_EQ(sinkTwins, slotName == "prep" ? content().prepSinkRows : size_t{0});
    }
    // One argument list serves every reduce launch of the shard.
    EXPECT_EQ(reduceShapes.size(), 1U);
}

// ---------------------------------------------------------------------------
// The verdict table over the installed gfx11 shard
// ---------------------------------------------------------------------------

constexpr std::array<FlydslSdpaBwdSplitSlot, 3> SLOT_ORDER{
    FlydslSdpaBwdSplitSlot::PREP, FlydslSdpaBwdSplitSlot::DKDV, FlydslSdpaBwdSplitSlot::DQ};

/// The spec hashes of a content directory's manifests, which name the objects the table's
/// `prep`, `dkdv`, `dq` and `reduce` columns cite: instance name to hash per slot, and the
/// dBias reduce companions' code-object digests to hash.
struct ManifestHashes
{
    std::array<std::map<std::string, std::string>, 3> hashOfName;
    std::array<std::map<std::string, std::string>, 3> nameOfHash;
    std::map<std::string, std::string> companionHashOfDigest;
};

ManifestHashes loadManifestHashes(const std::string& content)
{
    ManifestHashes hashes;
    const std::array<const char*, 3> ops{"sdpa_bwd_prep", "sdpa_bwd_dkdv", "sdpa_bwd_dq"};
    for(size_t slot = 0; slot < ops.size(); ++slot)
    {
        const std::string path
            = (verdictDataRoot() / ops[slot] / content / "manifest.json").string();
        std::ifstream in(path);
        if(!in.good())
        {
            throw std::runtime_error("cannot open the manifest " + path);
        }
        const auto manifest = nlohmann::json::parse(in);
        for(const auto& instance : manifest.at("instances"))
        {
            const std::string name = instance.at("name");
            const std::string hash = instance.at("spec_hash");
            hashes.hashOfName[slot][name] = hash;
            hashes.nameOfHash[slot][hash] = name;
        }
        for(const auto& companion : manifest.value("companions", nlohmann::json::array()))
        {
            hashes.companionHashOfDigest[companion.at("sha256")] = companion.at("hash");
        }
    }
    return hashes;
}

/// What the engine says about one table row over the installed shard.
struct RowMatch
{
    /// Whether graph_match binds the graph.
    bool graphAccepted = false;
    /// The shared matcher's decline cause, when it declines.
    std::optional<std::string> sharedCause;
    /// Per slot, the installed kernels whose kernel_match serves the graph.
    std::array<std::vector<const KernelDefinition*>, 3> matched;
};

/// Every kernel the installed shard ships for each slot, across the slot's packs, as the
/// definitions the engine's matchers read.
std::array<std::vector<KernelDefinition>, 3> installedKernels(const DescriptorSet& set)
{
    std::array<std::vector<KernelDefinition>, 3> kernels;
    for(size_t slot = 0; slot < SLOT_ORDER.size(); ++slot)
    {
        for(const auto& pack : slotOf(set, slotName(SLOT_ORDER[slot])).packs)
        {
            for(const auto& kernel : pack.kernels)
            {
                // A kernel with no arch list of its own takes its pack's, so no installed
                // definition may end up without one.
                const auto& definition = kernels[slot].emplace_back(definitionOf(pack, kernel));
                EXPECT_FALSE(definition.arch.empty()) << kernel.name;
            }
        }
    }
    return kernels;
}

RowMatch matchRow(const VerdictRow& row,
                  const std::string& arch,
                  const std::array<std::vector<KernelDefinition>, 3>& installed)
{
    DeviceProperties properties;
    properties.gcnArchName = arch;
    properties.warpSize = arch.rfind("gfx9", 0) == 0 ? 64 : 32;
    const GraphFixture fixture(buildSdpaBwdGraph(specOfRow(row)), properties);
    const auto context = fixture.context();

    RowMatch result;
    const auto bound = matchesGraph(splitSymbols(SLOT_ORDER[0]), context);
    result.graphAccepted = bound.has_value();
    if(!bound.has_value())
    {
        const auto shared
            = flydsl_sdpa_bwd::matchSdpaBackward(context, flydsl_sdpa_bwd::SPLIT_MATCH_OPTIONS);
        if(const auto* decline = std::get_if<flydsl_sdpa_bwd::Decline>(&shared))
        {
            result.sharedCause = decline->cause;
        }
        return result;
    }
    for(size_t slot = 0; slot < SLOT_ORDER.size(); ++slot)
    {
        const auto symbols = splitSymbols(SLOT_ORDER[slot]);
        for(const auto& kernel : installed[slot])
        {
            if(matchesKernel(symbols, context, kernel, *bound))
            {
                result.matched[slot].push_back(&kernel);
            }
        }
    }
    return result;
}

/// The matches of every row of the verdict table over the installed shard, computed once for
/// the cases of one process.
struct TableMatches
{
    std::vector<VerdictRow> rows;
    std::vector<RowMatch> matches;
    ManifestHashes hashes;
    /// What `matches` points into.
    std::array<std::vector<KernelDefinition>, 3> installed;
};

const TableMatches& tableMatches(const std::string& arch, const SplitContent& content)
{
    static const TableMatches s_table = [&] {
        TableMatches built;
        built.rows = loadVerdictRows((verdictDataRoot() / content.verdictTable).string());
        built.hashes = loadManifestHashes(content.verdictContent);
        built.installed = installedKernels(loadedSet(ENGINE_NAME));
        built.matches.reserve(built.rows.size());
        for(const auto& row : built.rows)
        {
            built.matches.push_back(matchRow(row, arch, built.installed));
        }
        return built;
    }();
    return s_table;
}

std::string namesOf(const std::vector<const KernelDefinition*>& kernels, size_t limit = 4)
{
    std::string text;
    for(size_t index = 0; index < kernels.size() && index < limit; ++index)
    {
        text += (index == 0 ? "" : ", ") + kernels[index]->name;
    }
    return kernels.size() > limit ? text + ", ..." : text;
}

/// The kernel the engine selects among @p matched: the highest priority, then the lowest
/// descriptor id (the kernel ranking when a pack ships no heuristic), or nullptr for none.
const KernelDefinition* selectedOf(const std::vector<const KernelDefinition*>& matched)
{
    const auto best
        = std::min_element(matched.begin(), matched.end(), [](const auto* lhs, const auto* rhs) {
              return lhs->priority != rhs->priority ? lhs->priority > rhs->priority
                                                    : lhs->kernelId < rhs->kernelId;
          });
    return best == matched.end() ? nullptr : *best;
}

/// Why the engine's verdict on @p row disagrees with the table, or nullopt when it agrees.
std::optional<std::string> verdictDisagreement(const VerdictRow& row,
                                               const RowMatch& match,
                                               const ManifestHashes& hashes,
                                               const std::string& arch)
{
    if(row.served)
    {
        if(!match.graphAccepted)
        {
            return "table says served; graph_match declined ["
                   + match.sharedCause.value_or("no shared-matcher decline (SP-WS)") + "]";
        }
        const std::array<const std::string*, 3> expected{&row.prep, &row.dkdv, &row.dq};
        for(size_t slot = 0; slot < SLOT_ORDER.size(); ++slot)
        {
            const std::string slotLabel = slotName(SLOT_ORDER[slot]);
            const auto name = hashes.nameOfHash[slot].find(*expected[slot]);
            if(name == hashes.nameOfHash[slot].end())
            {
                return slotLabel + " hash " + *expected[slot] + " is not in the manifest";
            }
            // The expected S1 baseline row must be selected among non-split rows; a split_q or
            // split_kv row may outrank it on small-grid shapes, and must match the same head-dim
            // rung (verified by FlydslSdpaBwdSplitNative's splitQRungFloor gate).
            const auto* selected = selectedOf(match.matched[slot]);
            if(selected != nullptr && slotLabel == "dkdv" && isSplitQRow(*selected))
            {
                if(row.dropout != 0)
                {
                    return slotLabel + " selected split_q row " + selected->name
                           + " despite violated split_q preconditions (dropout="
                           + std::to_string(row.dropout) + ")";
                }
                const auto* tile = tryGetMetadataField<int64_t>(selected->metadata, "head_dim");
                const int64_t maxDim = std::max(row.dqk, row.dv);
                const bool isGfx950 = arch.rfind("gfx950", 0) == 0;
                const bool isGfx12 = arch.rfind("gfx12", 0) == 0;
                const int64_t rungFloor = [&]() -> int64_t {
                    if(tile == nullptr)
                    {
                        return -1;
                    }
                    if(*tile >= 512)
                    {
                        return isGfx12 ? 448 : 256;
                    }
                    if(*tile >= 256)
                    {
                        return 128;
                    }
                    if(*tile >= 128)
                    {
                        return 64;
                    }
                    if(*tile >= 64)
                    {
                        return isGfx950 ? 32 : 16;
                    }
                    return 0;
                }();
                if(tile == nullptr || maxDim > *tile || maxDim <= rungFloor)
                {
                    return slotLabel + " selected split_q row " + selected->name + " with head_dim="
                           + (tile == nullptr ? std::string("<missing>") : std::to_string(*tile))
                           + " outside splitQRungFloor (" + std::to_string(rungFloor) + ", "
                           + (tile == nullptr ? std::string("?") : std::to_string(*tile))
                           + "] for max(dqk, dv)=" + std::to_string(maxDim);
                }
                std::vector<const KernelDefinition*> nonSplit;
                for(const auto* candidate : match.matched[slot])
                {
                    if(!isSplitQRow(*candidate) && !isSplitKvRow(*candidate))
                    {
                        nonSplit.push_back(candidate);
                    }
                }
                selected = selectedOf(nonSplit);
            }
            else if(selected != nullptr && slotLabel == "dq" && isSplitKvRow(*selected))
            {
                const int64_t maxDim = std::max(row.dqk, row.dv);
                if(row.varlen != "none" || row.dropout != 0 || row.bias != "none"
                   || row.mask != "none" || maxDim > 16)
                {
                    return slotLabel + " selected split_kv row " + selected->name
                           + " despite violated split_kv preconditions (varlen=" + row.varlen
                           + ", dropout=" + std::to_string(row.dropout) + ", bias=" + row.bias
                           + ", mask=" + row.mask + ", max_dim=" + std::to_string(maxDim) + ")";
                }
                std::vector<const KernelDefinition*> nonSplit;
                for(const auto* candidate : match.matched[slot])
                {
                    if(!isSplitQRow(*candidate) && !isSplitKvRow(*candidate))
                    {
                        nonSplit.push_back(candidate);
                    }
                }
                selected = selectedOf(nonSplit);
            }
            if(selected == nullptr || selected->name != name->second)
            {
                return slotLabel + " " + *expected[slot] + " (" + name->second
                       + ") is not the selected row; "
                       + (selected == nullptr ? std::string("none") : selected->name)
                       + " is selected of " + std::to_string(match.matched[slot].size())
                       + " matched: " + namesOf(match.matched[slot]);
            }
            if(slotLabel == "dq" && !row.reduce.empty())
            {
                const auto companion = selected->sources.find(REDUCE_LAUNCH);
                if(companion == selected->sources.end())
                {
                    return "dq " + name->second + " has no " + REDUCE_LAUNCH
                           + " launch for the reduce companion " + row.reduce;
                }
                const auto hash = hashes.companionHashOfDigest.find(companion->second.sha256);
                if(hash == hashes.companionHashOfDigest.end() || hash->second != row.reduce)
                {
                    return "dq " + name->second + " names reduce companion "
                           + (hash == hashes.companionHashOfDigest.end() ? "<not in manifest>"
                                                                         : hash->second)
                           + ", table says " + row.reduce;
                }
            }
        }
        return std::nullopt;
    }

    if(row.rule == NO_ROW_RULE)
    {
        if(!match.graphAccepted)
        {
            return "table says no_row (graph_match accepts); graph_match declined ["
                   + match.sharedCause.value_or("no shared-matcher decline (SP-WS)") + "]";
        }
        const bool anyEmpty = std::any_of(match.matched.begin(),
                                          match.matched.end(),
                                          [](const auto& kernels) { return kernels.empty(); });
        if(!anyEmpty)
        {
            return "table says no_row; every slot has a matching row";
        }
        return std::nullopt;
    }

    const auto cause = ruleCauses().find(row.rule);
    if(cause == ruleCauses().end())
    {
        return "table rule " + row.rule + " has no cause mapping";
    }
    if(match.graphAccepted)
    {
        return "table says declined " + row.rule + " [" + cause->second + "]; graph_match accepted";
    }
    if(!match.sharedCause.has_value())
    {
        return "table says declined " + row.rule + " [" + cause->second
               + "]; graph_match declined without a shared-matcher decline (SP-WS)";
    }
    if(*match.sharedCause != cause->second)
    {
        return "table says " + row.rule + " [" + cause->second + "]; the engine declines ["
               + *match.sharedCause + "]";
    }
    return std::nullopt;
}

TEST_F(TestFlydslSdpaBwdSplitPacks, EveryVerdictRowIsServedOrDeclinedAsTheTableSays)
{
    if(content().verdictContent == nullptr)
    {
        // The tables are the gfx11-generic, gfx12-generic, gfx90a and gfx942 content's: this architecture's
        // shard is held to its own inventory by the cases above.
        SUCCEED();
        return;
    }
    const auto& table = tableMatches(arch(), content());
    ASSERT_FALSE(table.rows.empty());

    size_t served = 0;
    size_t declined = 0;
    size_t noRow = 0;
    std::vector<std::string> failures;
    for(size_t index = 0; index < table.rows.size(); ++index)
    {
        const auto& row = table.rows[index];
        served += row.served ? 1 : 0;
        noRow += (!row.served && row.rule == NO_ROW_RULE) ? 1 : 0;
        declined += (!row.served && row.rule != NO_ROW_RULE) ? 1 : 0;
        if(const auto why = verdictDisagreement(row, table.matches[index], table.hashes, arch()))
        {
            failures.push_back(row.id + ": " + *why);
        }
    }

    std::cout << "verdict rows " << table.rows.size() << " on " << arch() << ": served " << served
              << ", declined " << declined << ", no_row " << noRow << ", skipped 0, disagreeing "
              << failures.size() << '\n';
    std::ostringstream report;
    for(const auto& failure : failures)
    {
        report << "\n  " << failure;
    }
    EXPECT_TRUE(failures.empty()) << failures.size()
                                  << " rows disagree with the table:" << report.str();
}

TEST_F(TestFlydslSdpaBwdSplitPacks, EveryServedRowsSlotCatalogsHaveUniqueEnrolledKnobTuples)
{
    if(content().verdictContent == nullptr)
    {
        SUCCEED();
        return;
    }
    const auto& set = loadedSet(ENGINE_NAME);
    std::array<std::vector<std::string>, 3> knobs;
    for(size_t slot = 0; slot < SLOT_ORDER.size(); ++slot)
    {
        const std::string label = slotName(SLOT_ORDER[slot]);
        const auto declared
            = std::find_if(set.engine.slots.begin(),
                           set.engine.slots.end(),
                           [&](const auto& candidate) { return candidate.name == label; });
        ASSERT_NE(declared, set.engine.slots.end()) << label;
        knobs[slot] = declared->knobs;
        EXPECT_EQ(enrolledKnobs(label), declared->knobs)
            << label << ": the engine descriptor's enrolled knobs changed; update enrolledKnobs()";
    }

    const auto& table = tableMatches(arch(), content());
    size_t checked = 0;
    std::vector<std::string> failures;
    for(size_t index = 0; index < table.rows.size(); ++index)
    {
        if(!table.rows[index].served)
        {
            continue;
        }
        ++checked;
        for(size_t slot = 0; slot < SLOT_ORDER.size(); ++slot)
        {
            if(const auto pair
               = ambiguousEnrolledTuple(table.matches[index].matched[slot], knobs[slot]))
            {
                failures.push_back(table.rows[index].id + " " + slotName(SLOT_ORDER[slot]) + ": "
                                   + *pair);
            }
        }
    }
    std::cout << "enrolled-tuple check over " << checked << " served rows on " << arch() << ": "
              << failures.size() << " ambiguous" << '\n';
    std::ostringstream report;
    for(const auto& failure : failures)
    {
        report << "\n  " << failure;
    }
    EXPECT_TRUE(failures.empty()) << failures.size() << " ambiguous slot catalogs:" << report.str();
}

// ---------------------------------------------------------------------------
// The probe-graph table, the coverage constants and the chunk contract over the shard
// ---------------------------------------------------------------------------

/// One row of flydsl/tests/data/sdpa_bwd_probe_graphs.csv: the graph (ten space-separated
/// `key=value` tokens: hq hk hv dqk dv bias pitch mask dropout dbias) and the spec hashes of the rows the
/// Python model serves it with, best first; empty for a declined graph.
struct ProbeRow
{
    std::string arch;
    std::string kernel;
    std::string dtype;
    std::vector<std::string> graph;
    std::vector<std::string> served;
};

std::vector<std::string> splitOn(const std::string& text, char separator)
{
    std::vector<std::string> parts;
    std::string part;
    std::istringstream stream(text);
    while(std::getline(stream, part, separator))
    {
        parts.push_back(part);
    }
    return parts;
}

/// The ten values of a graph cell, in the key order of the table; throws on a token that is not
/// the next key's `key=value`.
std::vector<std::string> parseProbeGraph(const std::string& cell)
{
    constexpr std::array<const char*, 10> KEYS{
        "hq", "hk", "hv", "dqk", "dv", "bias", "pitch", "mask", "dropout", "dbias"};
    const auto tokens = splitOn(cell, ' ');
    if(tokens.size() != KEYS.size())
    {
        throw std::runtime_error("a probe graph has " + std::to_string(tokens.size())
                                 + " tokens: " + cell);
    }
    std::vector<std::string> values;
    for(size_t i = 0; i < KEYS.size(); ++i)
    {
        const std::string prefix = std::string(KEYS[i]) + "=";
        if(tokens[i].rfind(prefix, 0) != 0)
        {
            std::string message = "probe graph token ";
            message += tokens[i];
            message += " is not ";
            message += prefix;
            message += "<value>: ";
            message += cell;
            throw std::runtime_error(message);
        }
        values.push_back(tokens[i].substr(prefix.size()));
    }
    return values;
}

/// The rows of the table; throws when the file is missing or malformed, so a consumer fails
/// rather than checking nothing. A table with a header and no rows is valid.
std::vector<ProbeRow> loadProbeRows()
{
    const auto path = (verdictDataRoot() / "sdpa_bwd_probe_graphs.csv").string();
    std::ifstream in(path);
    if(!in.good())
    {
        throw std::runtime_error("cannot open the probe-graph table " + path);
    }
    std::string line;
    std::getline(in, line);
    if(line != "arch,kernel,dtype,graph,served_rows")
    {
        throw std::runtime_error("the probe-graph table has an unexpected header: " + line);
    }
    std::vector<ProbeRow> rows;
    while(std::getline(in, line))
    {
        if(line.empty())
        {
            continue;
        }
        const auto cells = splitCsvLine(line);
        if(cells.size() != 5)
        {
            throw std::runtime_error("a probe-graph row has " + std::to_string(cells.size())
                                     + " cells: " + line);
        }
        ProbeRow row;
        row.arch = cells[0];
        row.kernel = cells[1];
        row.dtype = cells[2];
        row.graph = parseProbeGraph(cells[3]);
        row.served = splitOn(cells[4], ';');
        rows.push_back(std::move(row));
    }
    return rows;
}

/// The graph of a probe row at the fixed shape (batch 1, 64 query and key rows): `aligned`
/// pitches are the whole vector of the bias's dtype, `unaligned` ones 65 elements.
SdpaBwdSpec specOfProbe(const ProbeRow& probe)
{
    const auto& t = probe.graph;
    SdpaBwdSpec spec;
    if(probe.dtype == "bf16")
    {
        spec.dtype = DataType::BFLOAT16;
    }
    else if(probe.dtype == "fp32")
    {
        spec.dtype = DataType::FLOAT;
    }
    else
    {
        spec.dtype = DataType::HALF;
    }
    spec.batch = 1;
    spec.seqQ = 64;
    spec.seqKv = 64;
    spec.heads = std::stoll(t[0]);
    spec.kvHeads = std::stoll(t[1]);
    const auto valueHeads = std::stoll(t[2]);
    spec.headDimQk = std::stoll(t[3]);
    spec.headDimV = std::stoll(t[4]);
    if(valueHeads != spec.kvHeads)
    {
        spec = spec.withEdit([=](SdpaBwdGraph& g) {
            g.tensor("v").dims[1] = valueHeads;
            g.tensor("dv").dims[1] = valueHeads;
        });
    }
    if(t[7] == "causal")
    {
        spec = spec.withEdit([](SdpaBwdGraph& g) { g.attributes.causalMask = true; });
    }
    if(t[8] == "1")
    {
        spec = spec.withEdit([](SdpaBwdGraph& g) { addDropout(g, 0.2F, DataType::INT64, false); });
    }
    if(t[5] != "none")
    {
        const bool withDbias = t[9] == "1";
        const int64_t pitch = t[6] == "unaligned" ? 65 : 0;
        std::optional<DataType> biasType;
        if(t[5] == "f32")
        {
            biasType = DataType::FLOAT;
        }
        spec = spec.withEdit([=](SdpaBwdGraph& g) {
            addBroadcastBias(g, false, false, withDbias, biasType, pitch);
        });
    }
    return spec;
}

/// The spec hashes of the manifests of @p content, or nothing where the build stages none
/// for this architecture.
std::optional<ManifestHashes> tryLoadManifestHashes(const char* content)
{
    try
    {
        return loadManifestHashes(content);
    }
    catch(const std::runtime_error&)
    {
        return std::nullopt;
    }
}

/// The probe graphs of the table, run through graph_match and the slot's kernel_match over the
/// installed shard: the rows served, ranked by priority (high first) then spec hash, must be
/// the rows the model names. Where the build stages the manifests that give a row its spec hash
/// (gfx11, gfx942, gfx90a), the ranked lists are compared; elsewhere only whether any row serves. The engine
/// orders equal priorities by descriptor id, so this order agrees with its selection only among
/// rows whose priorities differ.
TEST_F(TestFlydslSdpaBwdSplitPacks, EveryProbeGraphIsServedByTheRowsTheModelNames)
{
    const std::string tableArch = [&]() -> std::string {
        if(arch() == "gfx950")
        {
            return "gfx950";
        }
        if(arch().rfind("gfx11", 0) == 0)
        {
            return "gfx11-generic";
        }
        if(arch().rfind("gfx12", 0) == 0)
        {
            return "gfx12-generic";
        }
        return arch();
    }();
    const auto rows = loadProbeRows();
    const auto installed = installedKernels(loadedSet(ENGINE_NAME));
    const auto hashes = tryLoadManifestHashes(tableArch.c_str());
    const std::array<const char*, 3> kernels{"prep", "dkdv", "dq"};

    size_t checked = 0;
    std::vector<std::string> failures;
    for(const auto& row : rows)
    {
        if(row.arch != tableArch)
        {
            continue;
        }
        const auto slotIndex = static_cast<size_t>(
            std::find(kernels.begin(), kernels.end(), row.kernel) - kernels.begin());
        ASSERT_LT(slotIndex, kernels.size()) << row.kernel;
        ++checked;

        DeviceProperties properties;
        properties.gcnArchName = arch();
        properties.warpSize = arch().rfind("gfx9", 0) == 0 ? 64 : 32;
        const GraphFixture fixture(buildSdpaBwdGraph(specOfProbe(row)), properties);
        const auto context = fixture.context();
        std::vector<const KernelDefinition*> matched;
        if(const auto bound = matchesGraph(splitSymbols(SLOT_ORDER[0]), context))
        {
            for(const auto& kernel : installed[slotIndex])
            {
                if(matchesKernel(splitSymbols(SLOT_ORDER[slotIndex]), context, kernel, *bound))
                {
                    matched.push_back(&kernel);
                }
            }
        }
        const std::string label = row.arch + " " + row.kernel + " " + row.dtype + " ["
                                  + row.graph[0] + "/" + row.graph[1] + "/" + row.graph[2] + " d"
                                  + row.graph[3] + "/" + row.graph[4] + " " + row.graph[5] + " "
                                  + row.graph[6] + " " + row.graph[7] + " dr" + row.graph[8] + " db"
                                  + row.graph[9] + "]";
        if(!hashes.has_value())
        {
            if(matched.empty() != (row.served.empty()))
            {
                failures.push_back(label + ": the model serves " + std::to_string(row.served.size())
                                   + " rows, the shard " + std::to_string(matched.size()));
            }
            continue;
        }
        std::vector<std::pair<int64_t, std::string>> ranked;
        for(const auto* kernel : matched)
        {
            const auto hash = hashes->hashOfName[slotIndex].find(kernel->name);
            ranked.emplace_back(kernel->priority,
                                hash == hashes->hashOfName[slotIndex].end()
                                    ? "<" + kernel->name + ">"
                                    : hash->second);
        }
        std::sort(ranked.begin(), ranked.end(), [](const auto& lhs, const auto& rhs) {
            return lhs.first != rhs.first ? lhs.first > rhs.first : lhs.second < rhs.second;
        });
        std::vector<std::string> served;
        served.reserve(ranked.size());
        for(const auto& [priority, hash] : ranked)
        {
            served.push_back(hash);
        }
        if(served != row.served)
        {
            failures.push_back(label + ": the shard serves " + std::to_string(served.size())
                               + " rows, the model " + std::to_string(row.served.size()));
        }
    }
    std::cout << "probe rows checked on " << arch() << ": " << checked << ", disagreeing "
              << failures.size() << '\n';
    EXPECT_GT(checked, 0U) << "the probe-graph table has no row for " << tableArch;
    std::ostringstream report;
    for(const auto& failure : failures)
    {
        report << "\n  " << failure;
    }
    EXPECT_TRUE(failures.empty()) << failures.size()
                                  << " probe graphs disagree with the model:" << report.str();
}

/// The dq rows that serve a bias graph, by what the chunk contract says: an aligned 16-bit bias
/// is read by a staged row or by a row no staged one backs, an unaligned one by a direct row,
/// an f32 bias only by a row no staged one backs.
TEST_F(TestFlydslSdpaBwdSplitPacks,
       TheChunkContractKeepsAnAlignedBiasOffDirectRowsWithAStagedAlternative)
{
    const auto installed = installedKernels(loadedSet(ENGINE_NAME));
    const auto resolvedOf = [](const KernelDefinition& kernel) {
        const auto* stage
            = tryGetMetadataField<std::string>(kernel.metadata, "bias_stage_resolved");
        return stage == nullptr ? std::string() : *stage;
    };
    size_t served = 0;
    std::vector<std::string> failures;
    for(const auto dtype : {DataType::HALF, DataType::BFLOAT16})
    {
        for(const int64_t headDim : content().shape16Bit.tiles)
        {
            for(const std::string form : {"aligned", "unaligned", "f32"})
            {
                for(const bool withDbias : {false, true})
                {
                    ProbeRow probe;
                    probe.dtype = dtype == DataType::HALF ? "f16" : "bf16";
                    const std::string dim = std::to_string(headDim);
                    probe.graph = {"4",
                                   "4",
                                   "4",
                                   dim,
                                   dim,
                                   form == "f32" ? "f32" : "same",
                                   form == "unaligned" ? "unaligned" : "aligned",
                                   "none",
                                   "0",
                                   withDbias ? "1" : "0"};
                    DeviceProperties properties;
                    properties.gcnArchName = arch();
                    properties.warpSize = 32;
                    const GraphFixture fixture(buildSdpaBwdGraph(specOfProbe(probe)), properties);
                    const auto context = fixture.context();
                    const auto bound = matchesGraph(splitSymbols(SLOT_ORDER[2]), context);
                    if(!bound.has_value())
                    {
                        continue; // an unaligned dBias is declined (BI-9)
                    }
                    for(const auto& kernel : installed[2])
                    {
                        if(!matchesKernel(splitSymbols(SLOT_ORDER[2]), context, kernel, *bound))
                        {
                            continue;
                        }
                        ++served;
                        const auto stage = resolvedOf(kernel);
                        bool allowed = stage == "direct_only";
                        if(form == "aligned")
                        {
                            allowed = allowed || stage == "lds";
                        }
                        else if(form == "unaligned")
                        {
                            allowed = allowed || stage == "direct";
                        }
                        if(!allowed)
                        {
                            std::string violation = kernel.name;
                            violation += " (" + stage;
                            violation += ") serves a " + form;
                            violation += " bias at head dim " + dim;
                            failures.push_back(std::move(violation));
                        }
                    }
                }
            }
        }
    }
    std::cout << "chunk-contract check over " << served << " served rows on " << arch() << ": "
              << failures.size() << " violations" << '\n';
    std::ostringstream report;
    for(const auto& failure : failures)
    {
        report << "\n  " << failure;
    }
    EXPECT_TRUE(failures.empty()) << report.str();
}

/// The floor of a row as the engine reads it: `g1` is 0, `tail` the rung of the dtype's ladder
/// below the tile, anything else the number.
int64_t floorOfRow(const KernelDefinition& kernel, int64_t tile)
{
    if(const auto* number = tryGetMetadataField<int64_t>(kernel.metadata, "floor"))
    {
        return *number;
    }
    const auto* text = tryGetMetadataField<std::string>(kernel.metadata, "floor");
    if(text == nullptr || *text == "g1")
    {
        return 0;
    }
    if(*text == "tail")
    {
        // The 16-bit ladder (`_sdpa_bwd_spec.LADDER`); fp32 rows carry neither family.
        int64_t below = 0;
        for(const int64_t rung : {32, 64, 96, 128, 160, 192, 224, 256, 384, 512})
        {
            if(rung < tile)
            {
                below = rung;
            }
        }
        return below;
    }
    return std::stoll(*text);
}

/// The head dims (Qk == V == d, d up to 512) the shipped rows of a family serve in both the
/// dkdv and the dq slot, for each of f16 and bf16 and each class the family has.
std::set<int64_t> shippedCoverage(const std::array<std::vector<KernelDefinition>, 3>& installed,
                                  bool f32Bias)
{
    std::set<int64_t> covered;
    const std::vector<std::pair<int64_t, int64_t>> classes
        = f32Bias ? std::vector<std::pair<int64_t, int64_t>>{{0, 1}}
                  : std::vector<std::pair<int64_t, int64_t>>{{0, 0}, {1, 0}};
    for(int64_t d = 1; d <= 512; ++d)
    {
        bool every = true;
        for(const char* dtype : {"f16", "bf16"})
        {
            for(const auto& [causal, hasBias] : classes)
            {
                for(const size_t slot : {size_t{1}, size_t{2}})
                {
                    bool any = false;
                    for(const auto& kernel : installed[slot])
                    {
                        const auto* kernelDtype
                            = tryGetMetadataField<std::string>(kernel.metadata, "dtype");
                        const auto* role
                            = tryGetMetadataField<std::string>(kernel.metadata, "u2_role");
                        const auto* biasF32
                            = tryGetMetadataField<int64_t>(kernel.metadata, "bias_f32");
                        const auto* kernelCausal
                            = tryGetMetadataField<int64_t>(kernel.metadata, "causal");
                        const auto* kernelBias
                            = tryGetMetadataField<int64_t>(kernel.metadata, "has_bias");
                        const auto* tile
                            = tryGetMetadataField<int64_t>(kernel.metadata, "head_dim");
                        const auto* padded
                            = tryGetMetadataField<int64_t>(kernel.metadata, "padded");
                        if(kernelDtype == nullptr || *kernelDtype != dtype || role == nullptr
                           || biasF32 == nullptr || kernelCausal == nullptr || kernelBias == nullptr
                           || tile == nullptr || padded == nullptr)
                        {
                            continue;
                        }
                        const bool inFamily = f32Bias ? *biasF32 == 1 : *role != "none";
                        const bool serves = *padded == 0
                                                ? d == *tile
                                                : d > floorOfRow(kernel, *tile) && d <= *tile;
                        if(inFamily && *kernelCausal == causal && *kernelBias == hasBias && serves)
                        {
                            any = true;
                            break;
                        }
                    }
                    every = every && any;
                }
            }
        }
        if(every)
        {
            covered.insert(d);
        }
    }
    return covered;
}

/// prep's `vec_tail` is spelled only by the padded gfx942 and gfx90a rows; every other row of
/// the shared KMD reads the KMD default, -1.
TEST_F(TestFlydslSdpaBwdSplitPacks, PrepVecTailIsOneOnTheCdna9RowsAndTheKmdDefaultElsewhere)
{
    const auto& set = loadedSet(ENGINE_NAME);
    const auto installed = installedKernels(set);
    const int64_t expected = (arch() == "gfx942" || arch() == "gfx90a") ? 1 : -1;
    ASSERT_FALSE(installed[0].empty());
    const auto& fields = slotOf(set, slotName(SLOT_ORDER[0])).schema.fields;
    const auto field = std::find_if(fields.begin(), fields.end(), [](const auto& candidate) {
        return candidate.name == "vec_tail";
    });
    ASSERT_NE(field, fields.end());
    ASSERT_TRUE(field->defaultValue.has_value());
    ASSERT_EQ(std::get<int64_t>(*field->defaultValue), -1);
    for(const auto& kernel : installed[0])
    {
        const auto* vecTail = tryGetMetadataField<int64_t>(kernel.metadata, "vec_tail");
        EXPECT_EQ(vecTail == nullptr ? std::get<int64_t>(*field->defaultValue) : *vecTail, expected)
            << kernel.name;
    }
}

/// The constants graph_match's coverage line states (FlydslSdpaBwdCommon.hpp, the parity
/// bands) are the head dims the loaded shard's f32-bias and `Hk != Hv` rows serve.
TEST_F(TestFlydslSdpaBwdSplitPacks, TheCoverageConstantsAreTheHeadDimsTheShippedParityRowsServe)
{
    const auto installed = installedKernels(loadedSet(ENGINE_NAME));
    std::set<int64_t> constants;
    // gfx12, gfx90a and gfx942 ship gfx11-style padded rows for these graphs, so they take the gfx11 bands.
    const bool gfx11Bands = arch().rfind("gfx11", 0) == 0 || arch().rfind("gfx12", 0) == 0
                            || arch() == "gfx90a" || arch() == "gfx942";
    const auto addBands = [&](const auto& bands) {
        for(const auto& band : bands)
        {
            for(int64_t d = band.floor + 1; d <= band.tile; ++d)
            {
                constants.insert(d);
            }
        }
    };
    if(gfx11Bands)
    {
        addBands(flydsl_sdpa_bwd::GFX11_PARITY_BANDS);
    }
    else
    {
        addBands(flydsl_sdpa_bwd::GFX950_PARITY_BANDS);
    }
    for(const bool f32Bias : {true, false})
    {
        SCOPED_TRACE(f32Bias ? "f32 bias" : "V heads of their own");
        const auto shipped = shippedCoverage(installed, f32Bias);
        EXPECT_FALSE(shipped.empty()) << "the shard ships no row of the family";
        EXPECT_EQ(shipped, constants);
    }
}

// The ingestor declines a graph whose schema floor is above the engine's `sdk_version` before
// the matcher runs. The matcher serves ragged tensors, non-default alignment and ragged offset
// multipliers, so the engine must declare at least the schema that introduced multipliers.
TEST_F(TestFlydslSdpaBwdSplitPacks, DeclaresASchemaAtLeastTheRaggedOffsetMultiplierFloor)
{
    const auto& set = loadedSet(ENGINE_NAME);
    const auto& floor = hipdnn_plugin_sdk::computeMinimumEnginePluginApiVersion(
        false, false, false, false, true, false, false);
    EXPECT_FALSE(set.engine.sdkVersion < floor) << set.engine.sdkVersion.str();
}

// Graphs stamped as the backend stamps them reach the matcher through GenericPlanBuilder and
// through the provider's ApplicabilityManager, the engine registered at its UED's
// `sdk_version` as Container does, and the matcher's verdicts hold on both: ragged tensors with
// and without a multiplier and an aligned operand are served; a misaligned operand, ragged
// stats beside a dense Q, a ragged bias and a multiplier below 1 are declined by the matcher,
// not by a schema gate.
TEST_F(TestFlydslSdpaBwdSplitPacks, ServesStampedRaggedGraphsAndDeclinesTheFieldsTheMatcherRejects)
{
    const auto& set = loadedSet(ENGINE_NAME);
    const auto failures = schema_gate::failures(set, arch());
    std::string report;
    for(const auto& failure : failures)
    {
        report += "\n  " + failure;
    }
    EXPECT_TRUE(failures.empty()) << report;
    // The cases only matter if they can see each gate: an engine of the schema these engines
    // shipped with, as descriptor and as registration, declines the same graph.
    const auto invisible = schema_gate::gateIsInvisible(set, arch());
    EXPECT_FALSE(invisible.has_value()) << invisible.value_or("");
}

// The engine computes the plan serialization note: every handler of every slot's packs saves
// and restores every launch.
TEST_F(TestFlydslSdpaBwdSplitPacks, ReportsThePlanSerializationNote)
{
    expectEngineReportsPlanSerialization(loadedSet(ENGINE_NAME));
}

// The engine's UED authors `numerical_notes: []`, the claim that no note applies: the engine is
// run-to-run deterministic over all three slots. An absent key states nothing, so a lost key
// fails here.
TEST_F(TestFlydslSdpaBwdSplitPacks, DeclaresItsNumericalNotes)
{
    const auto& set = loadedSet(ENGINE_NAME);

    ASSERT_TRUE(set.engine.numericalNotes.has_value());
    EXPECT_TRUE(set.engine.numericalNotes->empty());
}

TEST_F(TestFlydslSdpaBwdSplitPacks, ServesFloatUnequalHeadDimsOnPaddedRows)
{
    if(arch() != "gfx942" && arch() != "gfx950")
    {
        return;
    }
    const auto installed = installedKernels(loadedSet(ENGINE_NAME));
    DeviceProperties properties;
    properties.gcnArchName = arch();
    properties.warpSize = 64;

    struct Case
    {
        int64_t qk;
        int64_t v;
        int64_t expectedTile;
    };
    for(const auto& c : {Case{64, 32, 64}, Case{64, 96, 96}, Case{32, 24, 32}})
    {
        SCOPED_TRACE(std::to_string(c.qk) + "/" + std::to_string(c.v));
        SdpaBwdSpec dense;
        dense.dtype = DataType::FLOAT;
        dense.batch = 2;
        dense.heads = 4;
        dense.kvHeads = 4;
        dense.seqQ = 64;
        dense.seqKv = 64;
        dense.headDimQk = c.qk;
        dense.headDimV = c.v;

        const SdpaBwdSpec ragged = raggedOf(dense);

        for(const auto& spec : {dense, ragged})
        {
            const GraphFixture fixture(buildSdpaBwdGraph(spec), properties);
            const auto context = fixture.context();
            for(const size_t slotIndex : {size_t{0}, size_t{1}, size_t{2}})
            {
                const auto bound = matchesGraph(splitSymbols(SLOT_ORDER[slotIndex]), context);
                ASSERT_TRUE(bound.has_value()) << slotName(SLOT_ORDER[slotIndex]);
                bool matchedPadded = false;
                bool matchedAny = false;
                for(const auto& kernel : installed[slotIndex])
                {
                    if(!matchesKernel(splitSymbols(SLOT_ORDER[slotIndex]), context, kernel, *bound))
                    {
                        continue;
                    }
                    matchedAny = true;
                    const auto* dtype = tryGetMetadataField<std::string>(kernel.metadata, "dtype");
                    const auto* tile = tryGetMetadataField<int64_t>(kernel.metadata, "head_dim");
                    const auto* padded = tryGetMetadataField<int64_t>(kernel.metadata, "padded");
                    if(dtype != nullptr && *dtype == "fp32" && tile != nullptr && padded != nullptr
                       && *padded == 1 && *tile == c.expectedTile)
                    {
                        matchedPadded = true;
                    }
                }
                EXPECT_TRUE(matchedAny) << slotName(SLOT_ORDER[slotIndex]);
                if(slotIndex > 0)
                {
                    EXPECT_TRUE(matchedPadded)
                        << slotName(SLOT_ORDER[slotIndex]) << " tile " << c.expectedTile;
                }
            }
        }
    }
}

} // namespace
} // namespace hip_kernel_provider::kernel_ingestor_engine

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_FLYDSL
