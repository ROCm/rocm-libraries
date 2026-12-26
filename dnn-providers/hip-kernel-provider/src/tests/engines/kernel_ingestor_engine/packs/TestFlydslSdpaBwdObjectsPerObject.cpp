// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

// Redundant with the CMake gate on purpose; see TestFlydslRmsNormEngine.cpp.
#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_FLYDSL)

#include <algorithm>
#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include <hipdnn_plugin_sdk/ingestor/Descriptors.hpp>
#include <hipdnn_plugin_sdk/ingestor/KernelDefinition.hpp>
#include <hipdnn_plugin_sdk/ingestor/MatchContext.hpp>
#include <hipdnn_test_sdk/utilities/TestUtilities.hpp>

#include "engines/kernel_ingestor_engine/packs/FlydslNormDeviceTestSupport.hpp"
#include "engines/kernel_ingestor_engine/packs/FlydslSdpaBwdDeviceHarness.hpp"
#include "engines/kernel_ingestor_engine/packs/FlydslSdpaBwdSmallSq.hpp"
#include "engines/kernel_ingestor_engine/packs/FlydslSdpaBwdVerdictTable.hpp"
#include "engines/kernel_ingestor_engine/packs/FlydslSdpaObjectTestSupport.hpp"
#include "engines/kernel_ingestor_engine/packs/IngestorPackTestSupport.hpp"

/**
 * @file TestFlydslSdpaBwdObjectsPerObject.cpp
 * @brief Every object of the split SDPA backward engine, launched on its own.
 *
 * The split engine runs three kernels per graph, one object from each of the slots prep, dkdv
 * and dq (and, for a graph whose dBias is broadcast, the dBias reduce kernel its dq object
 * names). Which object a slot runs is the engine's ranking, so the dispatch suites reach the
 * few objects the default picks name and the rest only through knobs; an object whose bytes
 * are wrong passes every check short of a launch.
 *
 * So each staged object gets a graph built from its own metadata -- its dtype, its head dim
 * (the tile of an exact object; the lowest dim above its floor, and under EVERY its tile, for a
 * padded one), the causal class as a bottom-right mask over fewer queries than keys, the
 * bias and, where the dq object stores it, dBias, the baked dropout, and a grouped query for a
 * packed dkdv object -- and is launched on its own: the object is pinned in its slot through the
 * knob settings the engine enumerates for the graph (the selection hipdnn_bench --sweep uses; the
 * slot's knob tuples are unique per graph), the other two slots keep the engine's default
 * for the graph, and the plan is checked to have built the pinned object before dQ, dK, dV and
 * dBias are compared with the harness's double-precision reference. Each object runs once per
 * shape; there is no cross product of slots.
 *
 * Three metadata fields change the graph beyond that: `bias_f32=1` makes the bias FLOAT beside
 * the 16-bit Q, `bias_stage_resolved=direct` gives it rows one element past the keys (a pitch
 * the staged twins refuse, so no gradient: BI-9), and a `u2_role` other than `none` gives V half
 * K's heads. A `u2` object's plan is also checked to launch its second kernel (the dV-only dkdv,
 * the V-head tail zero).
 *
 * prep's sink twin is an object of the prep slot like the others, launched on a graph with a
 * sink and a dSink: the engine's prep `sink` pack runs it and then the dsink_reduce kernel of
 * the twin's dtype (a companion, in descriptors/FlyDSL/sdpa_bwd_dsink_reduce, with no slot of its
 * own), so each twin's plan is checked to launch both and dSink is compared with the reference.
 *
 * The dBias reduce companions are the dq objects that name a reduce kernel, launched on a bias
 * whose gradient is summed over batch and heads. A multi-launch object (gfx11) is checked to
 * carry the companion it was enrolled with.
 *
 * Three tiers. `Standard/...Representative` runs one object per slot and (dtype, causal, has_bias,
 * has_dropout) -- per dtype for prep, which has no class -- the one with the lowest (padded, head
 * dim, name): a launch count bounded by the number of classes, not of forms. The host census
 * prints the objects it picks per architecture. `Comprehensive/...OnePerForm` runs one object per
 * (slot, form) -- a form being what changes the code an object runs beyond its head dim -- and
 * `Full/...Every` runs all of them, padded objects at two widths; it is the full-tier one.
 *
 * The merged engine's objects are launched on their own too (`TestGpuFlydslSdpaBwdMergedObject`,
 * one test per object): each runs the cells of the merged objects' device screen -- the bias
 * cell for a bias object, a top-left, a bottom-right and a 16-key window mask at two shapes for a
 * causal one, two shapes for a plain one -- 20 times on poisoned outputs (the poison byte
 * alternates per launch), every logical gradient element bit-for-bit the first and the first
 * within the engine tolerance of the reference, through the
 * object's dispatch handler alone: the engine's matchers are not asked. The tests
 * are listed from the descriptor files the build staged, which names every object without a
 * device.
 *
 * `TestFlydslSdpaBwdObjectGraphs` is the host half: for every object every loaded shard carries,
 * on every architecture it lists, the graph this suite would run is one the engine's graph
 * matcher binds and the object's kernel matcher admits. It needs no device, so the derivation
 * for gfx950 objects is checked on a gfx11 machine and the reverse.
 */
namespace hip_kernel_provider::kernel_ingestor_engine
{
namespace
{

using namespace hipdnn_plugin_sdk::ingestor;
using namespace hip_kernel_provider::kernel_ingestor_engine::testing;
using namespace hip_kernel_provider::kernel_ingestor_engine::testing::bwd_device;

constexpr const char* SPLIT_ENGINE_NAME = "hipkernel:flydsl_sdpa_bwd_split";
constexpr const char* REDUCE_LAUNCH_NAME = "dbias_reduce";

/// The groups of objects launched on their own. The dBias reduce companions are dq objects,
/// launched on a graph whose dBias needs them.
enum class ObjectSlot
{
    PREP,
    DKDV,
    DQ,
    DBIAS_REDUCE
};

struct SlotTraits
{
    ObjectSlot slot;
    /// The engine slot whose catalog the objects are in.
    FlydslSdpaBwdSplitSlot engineSlot;
    /// The op as CMake ships it (HIPKERNELPROVIDER_FLYDSL_ARCHS_<op>).
    const char* op;
    /// The test name's stem.
    const char* label;
};

constexpr std::array<SlotTraits, 4> SLOTS{{
    {ObjectSlot::PREP, FlydslSdpaBwdSplitSlot::PREP, "sdpa_bwd_prep", "prep"},
    {ObjectSlot::DKDV, FlydslSdpaBwdSplitSlot::DKDV, "sdpa_bwd_dkdv", "dkdv"},
    {ObjectSlot::DQ, FlydslSdpaBwdSplitSlot::DQ, "sdpa_bwd_dq", "dq"},
    {ObjectSlot::DBIAS_REDUCE, FlydslSdpaBwdSplitSlot::DQ, "sdpa_bwd_dq", "dbias_reduce"},
}};

const SlotTraits& traitsOfSlot(ObjectSlot slot)
{
    return *std::find_if(
        SLOTS.begin(), SLOTS.end(), [slot](const auto& entry) { return entry.slot == slot; });
}

/// Which of the staged objects a case launches.
enum class ObjectSelection
{
    REPRESENTATIVE,
    ONE_PER_FORM,
    EVERY
};

/// Whether @p kernel is one of @p slot's objects: every object of its engine slot, including
/// prep's sink twin, except that the reduce companions are the dq objects that name a reduce
/// kernel.
bool isObjectOf(ObjectSlot slot, const KernelDefinition& kernel)
{
    if(slot != ObjectSlot::DBIAS_REDUCE)
    {
        return true;
    }
    const auto policy = intField(kernel, "bwd_policy");
    return policy != 1121 && policy != 1122 && !stringField(kernel, "reduce_symbol").empty();
}

DataType dataTypeOf(const std::string& dtype)
{
    if(dtype == "f16")
    {
        return DataType::HALF;
    }
    return dtype == "bf16" ? DataType::BFLOAT16 : DataType::FLOAT;
}

bool isSmallSqObject(ObjectSlot slot, const KernelDefinition& kernel)
{
    const bool gfx11 = std::any_of(kernel.arch.begin(), kernel.arch.end(), [](const auto& arch) {
        return arch.rfind("gfx11", 0) == 0;
    });
    if(!gfx11 || intField(kernel, "head_dim") != 16)
    {
        return false;
    }
    if(slot == ObjectSlot::DKDV)
    {
        return intField(kernel, "block_q") == 16;
    }
    // A dB-storing dQ object also runs in the dBias-reduce slot.
    return (slot == ObjectSlot::DQ || slot == ObjectSlot::DBIAS_REDUCE)
           && intField(kernel, "block_m") == 16;
}

bool isCdna9D256SmallSqObject(ObjectSlot slot, const KernelDefinition& kernel)
{
    if(slot != ObjectSlot::DQ || intField(kernel, "head_dim") != 256)
    {
        return false;
    }
    const bool cdna9 = std::any_of(kernel.arch.begin(), kernel.arch.end(), [](const auto& arch) {
        return arch.rfind("gfx942", 0) == 0 || arch.rfind("gfx90a", 0) == 0;
    });
    return cdna9 && intField(kernel, "block_m") == 64 && intField(kernel, "block_n") == 32;
}

// The head-dim tiles the engine resolves a `tail` floor against, restated rather than shared
// with the engine (FlydslSdpaBwdSplitNative.cpp) so that a change on either side fails here:
// the 16-bit ladder, and the fp32 one, which has no 384.
constexpr std::array<int64_t, 10> LADDER{32, 64, 96, 128, 160, 192, 224, 256, 384, 512};
constexpr std::array<int64_t, 9> FP32_LADDER{32, 64, 96, 128, 160, 192, 224, 256, 512};

/// The floor of an object: `g1` is 0, `tail` the rung of its dtype's ladder below its tile,
/// anything else the number, as an integer or as text.
int64_t floorOf(const KernelDefinition& kernel)
{
    if(const auto* number = metadataValue<int64_t>(kernel, "floor"))
    {
        return *number;
    }
    const auto text = stringField(kernel, "floor");
    if(text == "g1")
    {
        return 0;
    }
    if(text == "tail")
    {
        const auto tile = intField(kernel, "head_dim");
        int64_t below = 0;
        const auto scan = [&](const auto& ladder) {
            for(const int64_t rung : ladder)
            {
                below = rung < tile ? rung : below;
            }
        };
        if(stringField(kernel, "dtype") == "fp32")
        {
            scan(FP32_LADDER);
        }
        else
        {
            scan(LADDER);
        }
        return below;
    }
    return std::stoll(text);
}

// Witnesses for length-masked schedules. Keep the qualified storage geometry,
// but vary the active extents so that the reference also checks padded writes.
void applyLengthFixture(BwdCase& c, ObjectSlot slot, int64_t policy)
{
    const bool causal = c.mask != BwdMask::NONE;
    const bool bf16 = c.dtype == DataType::BFLOAT16;
    struct Witness
    {
        int64_t policy, batch, heads, kvHeads, q, k;
        bool bf16, causal;
    };
    constexpr std::array<Witness, 18> WITNESSES = {{
        {5001, 4, 8, 1, 128, 217, false, true},
        {5002, 4, 9, 9, 113, 211, false, false},
        {5005, 1, 8, 1, 2048, 2048, true, true},
        {5007, 4, 8, 1, 512, 256, true, false},
        {5013, 1, 8, 1, 113, 203, false, false},
        {5026, 4, 8, 8, 2048, 2048, true, false},
        {5028, 1, 8, 1, 256, 512, true, true},
        {21, 1, 8, 8, 1024, 1023, true, false},
        {22, 1, 8, 8, 1024, 1023, true, false},
        {23, 1, 8, 1, 256, 512, true, true},
        {46, 1, 8, 1, 1023, 1024, true, false},
        {47, 1, 8, 1, 1023, 1024, false, true},
        {48, 1, 8, 1, 1023, 1024, false, true},
        {49, 1, 8, 1, 1023, 1024, false, true},
        {50, 1, 8, 1, 1023, 1024, false, true},
        {51, 4, 8, 1, 128, 217, true, false},
        {52, 4, 8, 1, 128, 217, true, false},
        {6005, 4, 8, 8, 1024, 1024, true, false},
    }};
    if(policy == 5028 && slot == ObjectSlot::DKDV)
    {
        c.batch = 4;
        c.heads = 8;
        c.kvHeads = 1;
        c.seqQ = 1023;
        c.seqKv = 1024;
    }
    else if(policy >= 40 && policy <= 45)
    {
        c.batch = 1;
        c.heads = 8;
        c.kvHeads = 1;
        c.seqQ = causal ? 1024 : 1023;
        c.seqKv = causal ? 1023 : 1024;
    }
    else
    {
        const auto witness
            = std::find_if(WITNESSES.begin(), WITNESSES.end(), [&](const Witness& row) {
                  return row.policy == policy && row.bf16 == bf16 && row.causal == causal;
              });
        if(witness == WITNESSES.end())
        {
            return;
        }
        c.batch = witness->batch;
        c.heads = witness->heads;
        c.kvHeads = witness->kvHeads;
        c.seqQ = witness->q;
        c.seqKv = witness->k;
    }
    c.layout = BwdLayout::SEQ_MAJOR;
    c.headMajorStats = true;
    c.mask = causal ? BwdMask::TOP_LEFT : BwdMask::NONE;
    c.tailRowsZero = true;
    for(int64_t b = 0; b < c.batch; ++b)
    {
        c.lengthsQ.push_back(static_cast<int32_t>(std::min(c.seqQ - 1, 97 + 5 * b)));
        c.lengthsKv.push_back(static_cast<int32_t>(std::min(c.seqKv - 1, 113 + 7 * b)));
    }
}

// Dense witnesses for guarded schedules with a bounded reference shape.
void applyDenseFixture(BwdCase& c, ObjectSlot slot, int64_t policy)
{
    if(c.padded())
    {
        return;
    }
    const bool causal = c.mask != BwdMask::NONE;
    struct Witness
    {
        int64_t policy, b, h, hk, q, k;
        bool causal;
        int64_t width = 0; // Zero matches either width if the policy uses the same shape.
    };
    constexpr std::array<Witness, 46> WITNESSES = {{
        {1, 1, 32, 32, 512, 512, true},         {2, 1, 28, 4, 2048, 2048, true},
        {3, 1, 28, 4, 2048, 2048, true},        {4, 1, 32, 8, 32768, 32768, true},
        {5, 2, 64, 64, 8192, 8192, false},      {5, 2, 64, 64, 8192, 8192, true},
        {6, 1, 32, 4, 2048, 2048, true},        {7, 1, 32, 4, 2048, 2048, true},
        {8, 1, 16, 2, 2048, 2048, true},        {9, 1, 28, 4, 2048, 2048, true},
        {15, 2, 64, 8, 8192, 8192, true},       {16, 1, 32, 2, 8192, 8192, true},
        {18, 1, 32, 8, 512, 512, true},         {19, 1, 32, 2, 8192, 8192, true},
        {20, 1, 28, 28, 512, 512, true},        {20, 4, 48, 48, 1024, 1024, false},
        {21, 2, 32, 4, 512, 512, true},         {22, 2, 32, 4, 512, 512, true},
        {25, 1, 64, 4, 512, 512, true},         {26, 1, 16, 2, 2048, 2048, true},
        {27, 1, 64, 64, 2048, 2048, true},      {28, 1, 16, 2, 512, 512, true},
        {29, 1, 28, 28, 2048, 2048, true},      {30, 5, 6, 6, 1024, 1023, true},
        {30, 4, 6, 6, 1023, 1024, false},       {31, 5, 6, 6, 1024, 1024, true},
        {31, 2, 10, 10, 1024, 77, false},       {32, 8, 16, 2, 2048, 2048, false},
        {32, 8, 16, 2, 8192, 8192, true},       {33, 8, 16, 2, 2048, 2048, false},
        {34, 4, 6, 6, 512, 256, true},          {34, 4, 6, 6, 512, 256, false},
        {35, 8, 32, 32, 8192, 8192, false, 64}, {35, 5, 6, 6, 1024, 1023, false, 128},
        {36, 1, 16, 2, 8192, 8192, true},       {37, 1, 64, 4, 512, 512, true},
        {38, 1, 64, 8, 512, 512, true},         {39, 1, 40, 8, 1024, 1024, true},
        {56, 1, 32, 32, 512, 512, true},        {57, 2, 64, 64, 16384, 16384, false},
        {57, 2, 64, 64, 32768, 32768, true},    {58, 1, 32, 8, 512, 512, true},
        {59, 1, 32, 8, 4096, 4096, true},       {64, 1, 16, 2, 512, 512, false},
        {64, 1, 16, 2, 512, 512, true},         {65, 1, 16, 2, 512, 512, false},
    }};
    const auto witness = std::find_if(WITNESSES.begin(), WITNESSES.end(), [&](const Witness& row) {
        return row.policy == policy && row.causal == causal
               && (row.width == 0 || row.width == c.headDim);
    });
    if(witness == WITNESSES.end() || slot == ObjectSlot::PREP)
    {
        return;
    }
    c.batch = witness->b;
    c.heads = witness->h;
    c.kvHeads = witness->hk;
    c.seqQ = witness->q;
    c.seqKv = witness->k;
    c.layout = BwdLayout::SEQ_MAJOR;
    c.headMajorStats = true;
    c.mask = causal ? BwdMask::TOP_LEFT : BwdMask::NONE;
    c.repeatReferenceHeads = !c.bias;
    if(policy == 5 || policy == 57)
    {
        c.headDimV = 128;
    }
    if(c.seqQ >= 4096 || c.seqKv >= 4096)
    {
        c.data = BwdData::PERIODIC_KEYS_SPARSE_DO;
    }
}

/// Launches per case of a padded dropout dq or dkdv object: 20 launches on poisoned outputs
/// (every launch poisoned, the poison byte alternating per launch). An object the compiler leaves
/// with a launch-dependent dropout-lane store shows as a bitwise difference between launches.
constexpr int PADDED_DROPOUT_REPEAT_LAUNCHES = 20;

/// The graphs an object runs, as cases: its tile, or for a padded object the lowest head dim
/// above its floor and under EVERY also its tile.
std::vector<BwdCase>
    objectCases(ObjectSlot slot, const KernelDefinition& kernel, ObjectSelection selection)
{
    const auto tile = intField(kernel, "head_dim");
    const auto policy = intField(kernel, "bwd_policy");
    const bool runtimeFp32 = policy >= 1110 && policy <= 1113;
    const bool fixedFp32 = (policy >= 1000 && policy <= 1002) || (policy >= 1010 && policy <= 1012)
                           || (policy >= 1100 && policy <= 1102);
    const bool d203 = policy == 1103;
    std::vector<int64_t> widths{d203 ? 203 : tile};
    // These guarded padded objects require their exact logical tile width.
    const bool fp32BiasWmma = policy == 1121 || policy == 1122;
    if(!d203 && !fp32BiasWmma && policy != 5 && policy != 57 && policy != 6005
       && intField(kernel, "padded") == 1)
    {
        // The runtime FP32 rows divide their buckets at half the tile width,
        // even though the encoded floor for the padded donor is g1.
        int64_t floor = runtimeFp32 && tile > 32 ? tile / 2 : floorOf(kernel);
        if(slot == ObjectSlot::DKDV && intField(kernel, "split_q") == 1)
        {
            const bool isGfx950
                = std::any_of(kernel.arch.begin(), kernel.arch.end(), [](const auto& a) {
                      return a.rfind("gfx950", 0) == 0;
                  });
            const bool isGfx12
                = std::any_of(kernel.arch.begin(), kernel.arch.end(), [](const auto& a) {
                      return a.rfind("gfx12", 0) == 0;
                  });
            const int64_t rungFloor = [&]() -> int64_t {
                if(tile >= 512)
                {
                    return isGfx12 ? 448 : 256;
                }
                if(tile >= 256)
                {
                    return 128;
                }
                if(tile >= 128)
                {
                    return 64;
                }
                if(tile >= 64)
                {
                    return isGfx950 ? 32 : 16;
                }
                return 0;
            }();
            floor = std::max(floor, rungFloor);
        }
        widths = {floor + 1};
        if(selection == ObjectSelection::EVERY && widths.front() != tile)
        {
            widths.push_back(tile);
        }
    }

    std::vector<BwdCase> cases;
    for(const auto width : widths)
    {
        BwdCase c;
        c.dtype = dataTypeOf(stringField(kernel, "dtype"));
        c.headDim = width;
        c.batch = 2;
        c.heads = 4;
        c.kvHeads = 4;
        // Fewer queries than keys, neither a whole tile; the keys a multiple of 8 so a bias
        // row is a whole vector. A small-Sq object serves only short query lengths.
        if(isSmallSqObject(slot, kernel))
        {
            c.seqQ = SMALL_SQ_MAX;
        }
        else if(isCdna9D256SmallSqObject(slot, kernel))
        {
            c.seqQ = 64;
        }
        else
        {
            c.seqQ = 150;
        }
        c.seqKv = 200;
        if(slot == ObjectSlot::DKDV)
        {
            // A packed object serves a grouped query; an unpacked one serves one too.
            c.heads = intField(kernel, "gqa_pack") == 1 ? 8 : 4;
            c.kvHeads = 2;
            if(intField(kernel, "split_q") == 1)
            {
                c.batch = 1;
                c.heads = 8;
                c.kvHeads = 1;
                c.seqQ = 1024;
                c.seqKv = 512;
            }
        }
        if(slot == ObjectSlot::DQ && intField(kernel, "split_kv") == 1)
        {
            c.batch = 1;
            c.heads = 8;
            c.kvHeads = 8;
            c.seqQ = 8;
            c.seqKv = 4096;
        }
        if(slot != ObjectSlot::PREP)
        {
            // prep has no class: it takes whatever graph the other two run.
            if(intField(kernel, "causal") == 1)
            {
                c.mask = runtimeFp32 ? BwdMask::TOP_LEFT : BwdMask::BOTTOM_RIGHT;
            }
            c.dropout = intField(kernel, "has_dropout") == 1 ? 0.2F : 0.0F;
            if(selection == ObjectSelection::EVERY && c.dropout > 0.0F
               && intField(kernel, "padded") == 1
               && (slot == ObjectSlot::DQ || slot == ObjectSlot::DKDV))
            {
                c.repeatLaunches = PADDED_DROPOUT_REPEAT_LAUNCHES;
            }
            if(intField(kernel, "has_bias") == 1)
            {
                c.bias = true;
                // A dq object built without the dB store, read-only-bias policies
                // (split-Q 64/65 and fp32 WMMA bias 1121/1122), and split_q dkdv objects
                // serve a bias without a gradient.
                const bool readOnlyBias = policy == 64 || policy == 65 || fp32BiasWmma;
                c.dbias = !readOnlyBias
                          && (slot != ObjectSlot::DQ || intField(kernel, "store_db") != 0)
                          && (slot != ObjectSlot::DKDV || intField(kernel, "split_q") != 1);
                if(intField(kernel, "bias_f32") == 1)
                {
                    // A FLOAT bias beside a 16-bit Q.
                    c.biasType = DataType::FLOAT;
                }
                if(stringField(kernel, "bias_stage_resolved") == "direct")
                {
                    // A `direct` dq object serves the bias its staged twins refuse: rows one
                    // element past the keys, a pitch no 16-byte chunk load fits. A dBias at that
                    // pitch is declined (BI-9), so the graph asks for no gradient.
                    c.biasPitch = c.seqKv + 1;
                    c.dbias = false;
                }
            }
            if(const auto u2Role = stringField(kernel, "u2_role");
               !u2Role.empty() && u2Role != "none")
            {
                // A `u2` object serves a V with fewer heads than K; a `none` object declines it.
                c.kvHeads = std::max<int64_t>(c.kvHeads, 2);
                c.valueHeads = c.kvHeads / 2;
            }
        }
        if(slot == ObjectSlot::PREP && intField(kernel, "sink") == 1)
        {
            // The sink twin serves a graph with a sink and a dSink, and nothing else.
            c.dsink = true;
            if(c.dtype != DataType::FLOAT && selection == ObjectSelection::EVERY)
            {
                BwdCase f32Sink = c;
                f32Sink.sinkType = DataType::FLOAT;
                cases.push_back(std::move(f32Sink));
            }
        }
        if(slot == ObjectSlot::DBIAS_REDUCE)
        {
            c.biasOverBatch = true;
            c.biasOverHead = true;
        }
        if(fixedFp32)
        {
            c.layout = BwdLayout::SEQ_MAJOR;
            c.headMajorStats = true;
            // The fixed S512 rows require B64 MHA. The alternate-length rows
            // use their measured S256 (D32/D64) or S64 (D128) geometry.
            c.batch = 64;
            c.heads = width == 128 ? 8 : 16;
            c.seqQ = c.seqKv = 512;
            if(policy >= 1010 && policy <= 1012)
            {
                c.seqQ = c.seqKv = width == 128 ? 64 : 256;
                c.batch = width == 32 ? 256 : 64;
                c.heads = width == 32 ? 16 : 8;
            }
            else if(policy == 1100 || policy == 1102)
            {
                c.batch = 2;
                c.heads = 4;
                c.seqQ = c.seqKv = 128;
            }
            c.kvHeads = c.heads;
            c.repeatReferenceHeads = true;
        }
        if(d203)
        {
#if !defined(HIPDNN_FLYDSL_GFX1250_BWD_PITCH)
            continue;
#else
            c.batch = 1;
            c.heads = 10;
            c.kvHeads = 2;
            c.seqQ = 143;
            c.seqKv = 579;
            c.tightPitch = true;
#endif
        }
        applyLengthFixture(c, slot, policy);
        applyDenseFixture(c, slot, policy);
        cases.push_back(std::move(c));
    }
    return cases;
}

/// Whether the split engine's graph matcher binds @p c's graph and @p kernel, an object of
/// @p slot, admits it on @p properties.
bool objectAdmits(ObjectSlot slot,
                  const BwdCase& c,
                  const KernelDefinition& kernel,
                  const DeviceProperties& properties)
{
    const GraphFixture fixture(buildSdpaBwdGraph(specOf(c)), properties);
    const auto symbols = splitSymbols(traitsOfSlot(slot).engineSlot);
    const auto bound = matchesGraph(symbols, fixture.context());
    return bound.has_value() && matchesKernel(symbols, fixture.context(), kernel, *bound);
}

/// The bias part of describe(): none, a bias, or a bias with its gradient.
const char* biasLabel(const BwdCase& c)
{
    if(!c.bias)
    {
        return "";
    }
    return c.dbias ? " bias+dbias" : " bias";
}

std::string describe(const BwdCase& c)
{
    const char* dsinkTag = "";
    if(c.dsink)
    {
        dsinkTag = c.sinkDtype() != c.dtype ? " f32 sink+dsink" : " sink+dsink";
    }
    return "B=" + std::to_string(c.batch) + " Hq=" + std::to_string(c.heads)
           + " Hk=" + std::to_string(c.kvHeads) + " Hv=" + std::to_string(c.valueHeadCount())
           + " Sq=" + std::to_string(c.seqQ) + " Skv=" + std::to_string(c.seqKv)
           + " D=" + std::to_string(c.headDim)
           + (c.mask == BwdMask::BOTTOM_RIGHT ? " bottom-right causal" : "") + biasLabel(c)
           + (c.biasDtype() != c.dtype ? " f32 bias" : "")
           + (c.biasPitch != 0 ? " pitch=" + std::to_string(c.biasPitch) : "")
           + (c.biasOverBatch && c.biasOverHead ? " broadcast" : "")
           + (c.dropout > 0.0F ? " dropout" : "") + dsinkTag;
}

/// The fields whose values change the code an object runs beyond its head dim.
const std::vector<const char*>& formFields()
{
    static const std::vector<const char*> s_fields{"dtype",
                                                   "causal",
                                                   "has_bias",
                                                   "has_dropout",
                                                   "padded",
                                                   "hints",
                                                   "dform",
                                                   "gqa_pack",
                                                   "store_db",
                                                   "bias_stage",
                                                   "bias_stage_resolved",
                                                   "bias_f32",
                                                   "u2_role",
                                                   "block_q",
                                                   "block_m",
                                                   "block_kv",
                                                   "block_threads",
                                                   "split_q",
                                                   "split_kv",
                                                   "sink"};
    return s_fields;
}

/// What an object's form is: its values of formFields(), and for a multi-launch object the
/// reduce companion it carries.
std::string formOf(const KernelDefinition& kernel)
{
    std::string form;
    for(const char* field : formFields())
    {
        const auto it = kernel.metadata.find(field);
        form += std::string(field) + "=";
        if(it != kernel.metadata.end())
        {
            if(const auto* number = std::get_if<int64_t>(&it->second))
            {
                form += std::to_string(*number);
            }
            else if(const auto* text = std::get_if<std::string>(&it->second))
            {
                form += *text;
            }
        }
        form += ';';
    }
    form += "reduce=" + stringField(kernel, "reduce_symbol");
    const auto companion = kernel.sources.find(REDUCE_LAUNCH_NAME);
    form += companion == kernel.sources.end() ? "" : ":" + companion->second.sha256;
    return form;
}

/// What a REPRESENTATIVE launch keys on: the dtype and, except for prep, which has no class, the
/// causal class, whether the object carries a bias and whether it bakes dropout.
std::tuple<std::string, int64_t, int64_t, int64_t>
    representativeKeyOf(ObjectSlot slot, const KernelDefinition& kernel)
{
    const auto dtype = stringField(kernel, "dtype");
    if(slot == ObjectSlot::PREP)
    {
        return {dtype, 0, 0, 0};
    }
    return {dtype,
            intField(kernel, "causal"),
            intField(kernel, "has_bias"),
            intField(kernel, "has_dropout")};
}

/// @p kernels in name order, or per @p selection: `EVERY` all of them; `ONE_PER_FORM` the first of
/// each form in name order; `REPRESENTATIVE` the first of each representativeKeyOf() in order of
/// (padded, head dim, name). Every choice is the same on every run.
std::vector<KernelDefinition>
    select(ObjectSlot slot, std::vector<KernelDefinition> kernels, ObjectSelection selection)
{
    std::sort(kernels.begin(), kernels.end(), [](const auto& lhs, const auto& rhs) {
        return lhs.name < rhs.name;
    });
    if(selection == ObjectSelection::EVERY)
    {
        return kernels;
    }
    if(selection == ObjectSelection::REPRESENTATIVE)
    {
        std::stable_sort(kernels.begin(), kernels.end(), [](const auto& lhs, const auto& rhs) {
            return std::make_tuple(intField(lhs, "padded"), intField(lhs, "head_dim"))
                   < std::make_tuple(intField(rhs, "padded"), intField(rhs, "head_dim"));
        });
    }
    std::vector<KernelDefinition> chosen;
    std::set<std::string> seenForms;
    std::set<std::tuple<std::string, int64_t, int64_t, int64_t>> seenKeys;
    for(auto& kernel : kernels)
    {
        const bool fresh = selection == ObjectSelection::REPRESENTATIVE
                               ? seenKeys.insert(representativeKeyOf(slot, kernel)).second
                               : seenForms.insert(formOf(kernel)).second;
        if(fresh)
        {
            chosen.push_back(std::move(kernel));
        }
    }
    return chosen;
}

/// The objects of @p slot among the engine slot's @p kernels.
std::vector<KernelDefinition> objectsOf(ObjectSlot slot,
                                        const std::vector<KernelDefinition>& kernels)
{
    std::vector<KernelDefinition> objects;
    std::copy_if(kernels.begin(),
                 kernels.end(),
                 std::back_inserter(objects),
                 [slot](const auto& kernel) { return isObjectOf(slot, kernel); });
    return objects;
}

/// The engine slot @p name of the loaded engine, or nullptr.
const SlotDescriptor* engineSlotOf(const DescriptorSet& set, const std::string& name)
{
    const auto found = std::find_if(set.engine.slots.begin(),
                                    set.engine.slots.end(),
                                    [&](const auto& slot) { return slot.name == name; });
    return found == set.engine.slots.end() ? nullptr : &*found;
}

/// What selects @p kernel in its slot: the slot's integer-valued enrolled knobs it carries.
ObjectPin pinOf(ObjectSlot slot, const DescriptorSet& set, const KernelDefinition& kernel)
{
    const std::string engineSlot = slotName(traitsOfSlot(slot).engineSlot);
    ObjectPin pin;
    pin.slot = engineSlot;
    pin.kernelName = kernel.name;
    pin.kernelId = toString(kernel.kernelId);
    // The launches a `u2` object adds to its slot's own: the dV-only dkdv, the V-head tail zero.
    if(const auto u2Role = stringField(kernel, "u2_role"); u2Role == "dk")
    {
        pin.sources = {"dvonly"};
    }
    else if(u2Role == "dq")
    {
        pin.sources = {"tailzero"};
    }
    if(slot == ObjectSlot::PREP && intField(kernel, "sink") == 1)
    {
        // The twin's pack launches it, then the dsink_reduce kernel of its dtype.
        pin.sources = {"prep", "dsink_reduce"};
    }
    if((slot == ObjectSlot::DKDV && intField(kernel, "split_q") == 1)
       || (slot == ObjectSlot::DQ && intField(kernel, "split_kv") == 1))
    {
        pin.sources.emplace_back("split_reduce");
    }
    if(const auto* declared = engineSlotOf(set, engineSlot))
    {
        for(const auto& knob : declared->knobs)
        {
            if(const auto* value = metadataValue<int64_t>(kernel, knob.c_str()))
            {
                std::string name = engineSlot;
                name.append(".").append(knob);
                pin.narrowing.emplace_back(std::move(name), *value);
            }
        }
    }
    if(slot == ObjectSlot::DBIAS_REDUCE)
    {
        const auto companion = kernel.sources.find(REDUCE_LAUNCH_NAME);
        pin.reduceDigest = companion == kernel.sources.end() ? "" : companion->second.sha256;
    }
    return pin;
}

/// Whether an object with these metadata values is a biased dkdv or merged object of the 16-row MFMA
/// family, which carries its own copy of the biased exponent clamp, without dropout: one whose spec
/// pins `mfma_rows = 16`, or a `gqa_pack` one (the packed dK/dV role is written for the 16-row family
/// only, and merged refuses a pack on any other). An object whose geometry the policy picks records
/// `mfma_rows = -1`, so a policy-picked 16-row object that is not packed cannot be told from a
/// 32-row one by its descriptor and is not selected here: the `*NanBiasD128*` cases select it by
/// graph. The `*NanBiasDropout*` cases cover the dropout objects.
constexpr bool
    isSixteenRowBias(int64_t hasBias, int64_t mfmaRows, int64_t gqaPack, int64_t hasDropout)
{
    return hasBias == 1 && (mfmaRows == 16 || gqaPack == 1) && hasDropout != 1;
}

bool isSixteenRowBiasObject(const KernelDefinition& kernel)
{
    return isSixteenRowBias(intField(kernel, "has_bias"),
                            intField(kernel, "mfma_rows"),
                            intField(kernel, "gqa_pack"),
                            intField(kernel, "has_dropout"));
}

/// Reports that the build selects no object of the biased 16-row family for a NaN-bias case, and
/// the caller returns. The shipped gfx950 set has such objects, so there it is a failure; any other
/// arch ships none and the case skips.
void reportNoSixteenRowObjects(const std::string& what)
{
    const auto arch = packedArchDeviceProperties().gcnArchName;
    if(arch.rfind("gfx950", 0) == 0)
    {
        ADD_FAILURE() << "this gfx950 build selects no " << what
                      << " objects of the 16-row family (mfma_rows = 16 or gqa_pack)";
        return;
    }
    GTEST_SKIP() << "this build selects no " << what
                 << " objects of the 16-row family (mfma_rows = 16 or gqa_pack) for " << arch;
}

/// The staged objects of @p slot for this device. When the build staged none, it reports through
/// reportUnstaged (a failure on a device that ships the slot's op, a skip otherwise) and returns
/// an empty list, and the caller returns.
std::vector<KernelDefinition> stagedObjectsOrReport(ObjectSlot slot)
{
    const auto& traits = traitsOfSlot(slot);
    auto staged
        = objectsOf(slot, stagedSlotKernels(SPLIT_ENGINE_NAME, slotName(traits.engineSlot)));
    if(staged.empty())
    {
        reportUnstaged(traits.op,
                       std::string("this build staged no ") + traits.label
                           + " objects for this device");
    }
    return staged;
}

/// Launches each selected staged object of @p slot on each of its shapes. With @p nanBias, only
/// the biased objects of the 16-row family that pin `mfma_rows = 16` or `gqa_pack` run, each with a
/// NaN in its bias: the objects the shared `nanBiasCase` cases do not select. A device whose build
/// stages no such object skips, unless it is a gfx950 (reportNoSixteenRowObjects).
void expectStagedObjectsMatch(ObjectSlot slot, ObjectSelection selection, bool nanBias = false)
{
    const auto& traits = traitsOfSlot(slot);
    auto staged = stagedObjectsOrReport(slot);
    if(staged.empty())
    {
        return;
    }
    if(nanBias)
    {
        staged.erase(
            std::remove_if(staged.begin(),
                           staged.end(),
                           [](const auto& kernel) { return !isSixteenRowBiasObject(kernel); }),
            staged.end());
        if(staged.empty())
        {
            reportNoSixteenRowObjects(std::string("biased ") + traits.label);
            return;
        }
    }

    const auto& set = loadedSet(SPLIT_ENGINE_NAME);
    const auto device = packedArchDeviceProperties();
    const auto kernels = select(slot, staged, selection);
    int launches = 0;
    for(const auto& kernel : kernels)
    {
        for(auto c : objectCases(slot, kernel, selection))
        {
            if(nanBias)
            {
                c.nanBiasAt = NAN_BIAS_AT;
            }
            SCOPED_TRACE(kernel.name + ": " + describe(c));
            if(!objectAdmits(slot, c, kernel, device))
            {
                ADD_FAILURE() << kernel.name << " admits no graph built from its metadata";
                continue;
            }
            const auto pin = pinOf(slot, set, kernel);
            expectCase(SPLIT_ENGINE, c, &pin);
            ++launches;
        }
    }
    std::cout << "[ objects  ] " << traits.label << " on " << device.gcnArchName << ": "
              << kernels.size() << " of " << staged.size() << " staged objects, " << launches
              << " launches\n";
    ::testing::Test::RecordProperty("objects", static_cast<int>(kernels.size()));
    ::testing::Test::RecordProperty("staged", static_cast<int>(staged.size()));
    ::testing::Test::RecordProperty("launches", launches);
}

/// Launches a staged padded-dropout object for @p slot through `PADDED_DROPOUT_REPEAT_LAUNCHES`
/// alternating-poison launches. Among the staged objects with `padded = 1` and `has_dropout = 1`,
/// sorted by name, it takes the first in this preference order: `causal = 1` with `dform == "rt"`,
/// then `causal = 1`, then `dform == "rt"`, then any. A device with no such object fails when it
/// ships the slot's op and skips otherwise (reportUnstaged).
void expectPaddedDropoutRepeatLaunch(ObjectSlot slot)
{
    const auto& traits = traitsOfSlot(slot);
    auto staged = stagedObjectsOrReport(slot);
    if(staged.empty())
    {
        return;
    }
    std::sort(
        staged.begin(), staged.end(), [](const auto& a, const auto& b) { return a.name < b.name; });
    const auto preference = [](const KernelDefinition& kernel) {
        const bool causal = intField(kernel, "causal") == 1;
        const bool rt = stringField(kernel, "dform") == "rt";
        return (causal ? 0 : 2) + (rt ? 0 : 1);
    };
    const KernelDefinition* selected = nullptr;
    for(const auto& kernel : staged)
    {
        if(intField(kernel, "padded") != 1 || intField(kernel, "has_dropout") != 1)
        {
            continue;
        }
        if(selected == nullptr || preference(kernel) < preference(*selected))
        {
            selected = &kernel;
        }
    }
    if(selected == nullptr)
    {
        reportUnstaged(traits.op,
                       std::string("no padded dropout ") + traits.label
                           + " object staged on this device");
        return;
    }

    const auto& set = loadedSet(SPLIT_ENGINE_NAME);
    const auto device = packedArchDeviceProperties();
    const auto cases = objectCases(slot, *selected, ObjectSelection::REPRESENTATIVE);
    ASSERT_FALSE(cases.empty());
    auto c = cases.front();
    c.repeatLaunches = PADDED_DROPOUT_REPEAT_LAUNCHES;
    SCOPED_TRACE(selected->name + ": " + describe(c));
    ASSERT_TRUE(objectAdmits(slot, c, *selected, device))
        << selected->name << " admits no graph built from its metadata";
    const auto pin = pinOf(slot, set, *selected);
    expectCase(SPLIT_ENGINE, c, &pin);
}

// ---------------------------------------------------------------------------
// host: every loaded object, on every architecture, admits the graph built for it
// ---------------------------------------------------------------------------

class TestFlydslSdpaBwdObjectGraphs : public ::testing::TestWithParam<ObjectSlot>
{
};

TEST_P(TestFlydslSdpaBwdObjectGraphs, EveryLoadedObjectAdmitsTheGraphsBuiltFromItsMetadata)
{
    const auto& traits = traitsOfSlot(GetParam());
    const std::string engineSlot = slotName(traits.engineSlot);
    const auto* loaded = findLoadedSet(SPLIT_ENGINE_NAME);
    if(loaded == nullptr)
    {
        if(flydslShipsAnywhere(traits.op))
        {
            ADD_FAILURE() << "this build ships " << traits.op << " but loaded no objects for it";
            return;
        }
        GTEST_SKIP() << "this build ships no " << traits.op << " objects";
    }
    const auto slot
        = std::find_if(loaded->slots.begin(), loaded->slots.end(), [&](const auto& candidate) {
              return candidate.name == engineSlot;
          });
    ASSERT_NE(slot, loaded->slots.end()) << "the loaded engine has no " << engineSlot << " slot";

    std::vector<KernelDefinition> kernels;
    for(const auto& pack : slot->packs)
    {
        for(const auto& kernel : pack.kernels)
        {
            kernels.push_back(definitionOf(pack, kernel));
        }
    }
    const auto objects = objectsOf(GetParam(), kernels);
    if(objects.empty())
    {
        ADD_FAILURE() << "this build ships " << traits.op << " but loaded no " << traits.label
                      << " objects";
        return;
    }

    std::map<std::string, std::vector<KernelDefinition>> objectsPerArch;
    for(const auto& definition : objects)
    {
        EXPECT_FALSE(definition.arch.empty()) << definition.name << " lists no architecture";
        for(const auto& arch : definition.arch)
        {
            objectsPerArch[arch].push_back(definition);
            for(const auto& c : objectCases(GetParam(), definition, ObjectSelection::EVERY))
            {
                EXPECT_TRUE(objectAdmits(GetParam(), c, definition, devicePropertiesFor(arch)))
                    << definition.name << " on " << arch
                    << " admits no graph built from its metadata (" << describe(c) << ")";
            }
        }
    }
    for(const auto& [arch, archObjects] : objectsPerArch)
    {
        const auto representatives
            = select(GetParam(), archObjects, ObjectSelection::REPRESENTATIVE);
        size_t standardLaunches = 0;
        std::string picked;
        for(const auto& object : representatives)
        {
            standardLaunches
                += objectCases(GetParam(), object, ObjectSelection::REPRESENTATIVE).size();
            picked += (picked.empty() ? "" : ", ") + object.name;
        }
        const auto forms = select(GetParam(), archObjects, ObjectSelection::ONE_PER_FORM);
        size_t perFormLaunches = 0;
        for(const auto& form : forms)
        {
            perFormLaunches += objectCases(GetParam(), form, ObjectSelection::ONE_PER_FORM).size();
        }
        size_t fullLaunches = 0;
        for(const auto& object : archObjects)
        {
            fullLaunches += objectCases(GetParam(), object, ObjectSelection::EVERY).size();
        }
        std::cout << "[ objects  ] " << traits.label << " " << arch << ": " << archObjects.size()
                  << " objects, " << representatives.size() << " representatives, "
                  << standardLaunches << " launches representative, " << forms.size() << " forms, "
                  << perFormLaunches << " launches one per form, " << fullLaunches
                  << " launches every object\n";
        std::cout << "[ objects  ] " << traits.label << " " << arch
                  << " representatives: " << picked << "\n";
    }
}

std::string slotParamName(const ::testing::TestParamInfo<ObjectSlot>& info)
{
    std::string name = traitsOfSlot(info.param).label;
    name.erase(std::remove(name.begin(), name.end(), '_'), name.end());
    return name;
}

INSTANTIATE_TEST_SUITE_P(
    ,
    TestFlydslSdpaBwdObjectGraphs,
    ::testing::Values(ObjectSlot::PREP, ObjectSlot::DKDV, ObjectSlot::DQ, ObjectSlot::DBIAS_REDUCE),
    slotParamName);

// ---------------------------------------------------------------------------
// device: each staged object, launched on its own
// ---------------------------------------------------------------------------

class TestGpuFlydslSdpaBwdObjects : public ::testing::TestWithParam<ObjectSelection>
{
};

TEST_P(TestGpuFlydslSdpaBwdObjects, PrepObjectsMatchTheReference)
{
    SKIP_IF_NO_DEVICES();
    expectStagedObjectsMatch(ObjectSlot::PREP, GetParam());
}

TEST_P(TestGpuFlydslSdpaBwdObjects, DkdvObjectsMatchTheReference)
{
    SKIP_IF_NO_DEVICES();
    expectStagedObjectsMatch(ObjectSlot::DKDV, GetParam());
}

TEST_P(TestGpuFlydslSdpaBwdObjects, DqObjectsMatchTheReference)
{
    SKIP_IF_NO_DEVICES();
    expectStagedObjectsMatch(ObjectSlot::DQ, GetParam());
}

TEST_P(TestGpuFlydslSdpaBwdObjects, DbiasReduceObjectsMatchTheReference)
{
    SKIP_IF_NO_DEVICES();
    expectStagedObjectsMatch(ObjectSlot::DBIAS_REDUCE, GetParam());
}

/// The biased dkdv objects of the 16-row family that pin `mfma_rows = 16` or `gqa_pack`, each with a
/// NaN in the bias: a NaN reaches dK and dV at its key, where the reference is NaN. The `*NanBias*`
/// cases select the 32-row dkdv object and the policy-picked 16-row one at head dim 128. This
/// `Standard` case launches the first such object per dtype (ObjectSelection::REPRESENTATIVE);
/// `TestGpuFlydslSdpaBwdObjectsComprehensiveTier` launches every one.
TEST(TestGpuFlydslSdpaBwdDkdvNanBias, SixteenRowObjectsPropagateToDkAndDv)
{
    SKIP_IF_NO_DEVICES();
    expectStagedObjectsMatch(ObjectSlot::DKDV, ObjectSelection::REPRESENTATIVE, true);
}

TEST(TestGpuFlydslSdpaBwdPaddedDropoutRepeatLaunch, DqMatchesTheReferenceAcrossPoisonedLaunches)
{
    SKIP_IF_NO_DEVICES();
    expectPaddedDropoutRepeatLaunch(ObjectSlot::DQ);
}

TEST(TestGpuFlydslSdpaBwdPaddedDropoutRepeatLaunch, DkdvMatchesTheReferenceAcrossPoisonedLaunches)
{
    SKIP_IF_NO_DEVICES();
    expectPaddedDropoutRepeatLaunch(ObjectSlot::DKDV);
}

class TestGpuFlydslSdpaBwdObjectsComprehensiveTier : public ::testing::TestWithParam<int>
{
};

TEST_P(TestGpuFlydslSdpaBwdObjectsComprehensiveTier, SixteenRowDkdvObjectsPropagateNanBiasToDkAndDv)
{
    SKIP_IF_NO_DEVICES();
    expectStagedObjectsMatch(ObjectSlot::DKDV, ObjectSelection::EVERY, true);
}

INSTANTIATE_TEST_SUITE_P(Comprehensive,
                         TestGpuFlydslSdpaBwdObjectsComprehensiveTier,
                         ::testing::Values(0),
                         [](const ::testing::TestParamInfo<int>&) { return std::string("Sweep"); });

std::string selectionName(const ::testing::TestParamInfo<ObjectSelection>& info)
{
    if(info.param == ObjectSelection::REPRESENTATIVE)
    {
        return "Representative";
    }
    return info.param == ObjectSelection::EVERY ? "Every" : "OnePerForm";
}

INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuFlydslSdpaBwdObjects,
                         ::testing::Values(ObjectSelection::REPRESENTATIVE),
                         selectionName);

INSTANTIATE_TEST_SUITE_P(Comprehensive,
                         TestGpuFlydslSdpaBwdObjects,
                         ::testing::Values(ObjectSelection::ONE_PER_FORM),
                         selectionName);

INSTANTIATE_TEST_SUITE_P(Full,
                         TestGpuFlydslSdpaBwdObjects,
                         ::testing::Values(ObjectSelection::EVERY),
                         selectionName);

// ---------------------------------------------------------------------------
// device: each merged object, launched on its own, repeatedly
// ---------------------------------------------------------------------------

/// Launches per cell of a merged object: the first and 19 on poisoned outputs.
constexpr int MERGED_REPEAT_LAUNCHES = 20;

/// What the test is named when the build's descriptors list no merged object.
constexpr const char* NO_MERGED_OBJECTS = "NoMergedObjectsListed";

/// Which of the build's merged objects a suite lists.
enum class MergedListing
{
    /// Every object.
    ALL,
    /// One object per (dtype, causal, has_bias, has_dropout) with `gqa_pack == 0`: the one with the
    /// smallest (head_dim, name).
    REPRESENTATIVE,
    /// The biased objects of the 16-row family, without dropout (`isSixteenRowBias`).
    SIXTEEN_ROW_BIAS,
    /// The first SIXTEEN_ROW_BIAS object, by (head_dim, name), per (dtype, causal, has_bias,
    /// has_dropout).
    SIXTEEN_ROW_BIAS_REPRESENTATIVE
};

/// What a merged object's listing selection reads from its descriptor's metadata.
struct ListedMergedObject
{
    std::string name;
    std::string dtype;
    int64_t causal;
    int64_t hasBias;
    int64_t hasDropout;
    int64_t gqaPack;
    int64_t headDim;
    int64_t mfmaRows = 0;
    std::set<std::string> arches;
};

/// All merged objects the build staged across every architecture, keyed by kernel name.
const std::map<std::string, ListedMergedObject>& listedMergedCatalog()
{
    static const auto s_catalog = [] {
        std::map<std::string, ListedMergedObject> objects;
        const auto root = hip_kernel_provider::testing::descriptorSetRoot(
            HIPKERNELPROVIDER_ADDITIVE_PRODUCT_DESCRIPTOR_RELDIR);
        std::error_code failed;
        for(std::filesystem::recursive_directory_iterator entry(root, failed), end;
            !failed && entry != end;
            entry.increment(failed))
        {
            const auto& path = entry->path();
            const bool inMergedDirectory
                = std::any_of(path.begin(), path.end(), [](const auto& part) {
                      return part == "sdpa_bwd_merged";
                  });
            if(!inMergedDirectory || !entry->is_regular_file(failed)
               || path.filename().string().rfind(".kdp.json")
                      != path.filename().string().size() - 9)
            {
                continue;
            }
            std::ifstream in(path);
            const auto pack = nlohmann::json::parse(in, nullptr, false);
            if(!pack.is_object() || !pack.contains("kernelDescriptors"))
            {
                continue;
            }
            std::vector<std::string> packArches;
            if(pack.contains("arch") && pack["arch"].is_array())
            {
                for(const auto& arch : pack["arch"])
                {
                    if(arch.is_string())
                    {
                        packArches.push_back(arch.get<std::string>());
                    }
                }
            }
            for(const auto& kernel : pack["kernelDescriptors"])
            {
                const auto name = kernel.value("name", std::string());
                if(name.empty())
                {
                    continue;
                }
                std::set<std::string> kernelArches;
                if(kernel.contains("arch") && kernel["arch"].is_array() && !kernel["arch"].empty())
                {
                    for(const auto& arch : kernel["arch"])
                    {
                        if(arch.is_string())
                        {
                            kernelArches.insert(arch.get<std::string>());
                        }
                    }
                }
                else
                {
                    kernelArches.insert(packArches.begin(), packArches.end());
                }
                const auto existing = objects.find(name);
                if(existing != objects.end())
                {
                    existing->second.arches.insert(kernelArches.begin(), kernelArches.end());
                    continue;
                }
                const auto metadata = kernel.value("metadata", nlohmann::json::object());
                objects.emplace(name,
                                ListedMergedObject{name,
                                                   metadata.value("dtype", std::string()),
                                                   metadata.value("causal", int64_t{0}),
                                                   metadata.value("has_bias", int64_t{0}),
                                                   metadata.value("has_dropout", int64_t{0}),
                                                   metadata.value("gqa_pack", int64_t{0}),
                                                   metadata.value("head_dim", int64_t{0}),
                                                   metadata.value("mfma_rows", int64_t{0}),
                                                   std::move(kernelArches)});
            }
        }
        return objects;
    }();
    return s_catalog;
}

/// The name of every merged object the build staged that @p listing selects, from the descriptor
/// files themselves: a parameterized suite is instantiated before main() points the descriptor
/// loader at this binary's trees, so the loaded sets are not there yet. NO_MERGED_OBJECTS when
/// none is listed.
std::vector<std::string> listedMergedObjects(MergedListing listing)
{
    const auto& objects = listedMergedCatalog();
    const bool sixteenRowOnly = listing == MergedListing::SIXTEEN_ROW_BIAS
                                || listing == MergedListing::SIXTEEN_ROW_BIAS_REPRESENTATIVE;
    const auto matchesListing = [&](const ListedMergedObject& object) {
        if(!sixteenRowOnly)
        {
            return true;
        }
        // Only 16-row bias objects without dropout are selected by SIXTEEN_ROW_BIAS*.
        return isSixteenRowBias(object.hasBias, object.mfmaRows, object.gqaPack, object.hasDropout);
    };

    std::vector<std::string> names;
    if(listing == MergedListing::ALL || listing == MergedListing::SIXTEEN_ROW_BIAS)
    {
        for(const auto& [name, object] : objects)
        {
            if(matchesListing(object))
            {
                names.push_back(name);
            }
        }
    }
    else
    {
        std::vector<ListedMergedObject> candidates;
        for(const auto& [name, object] : objects)
        {
            if(matchesListing(object)
               && (listing == MergedListing::SIXTEEN_ROW_BIAS_REPRESENTATIVE
                   || object.gqaPack != 1))
            {
                candidates.push_back(object);
            }
        }
        std::stable_sort(
            candidates.begin(), candidates.end(), [](const auto& lhs, const auto& rhs) {
                return std::tie(lhs.headDim, lhs.name) < std::tie(rhs.headDim, rhs.name);
            });
        std::set<std::tuple<std::string, std::string, int64_t, int64_t, int64_t>> seen;
        for(const auto& object : candidates)
        {
            bool needed = false;
            if(object.arches.empty())
            {
                needed = seen.emplace(std::string(),
                                      object.dtype,
                                      object.causal,
                                      object.hasBias,
                                      object.hasDropout)
                             .second;
            }
            else
            {
                for(const auto& arch : object.arches)
                {
                    if(seen.emplace(
                               arch, object.dtype, object.causal, object.hasBias, object.hasDropout)
                           .second)
                    {
                        needed = true;
                    }
                }
            }
            if(needed)
            {
                names.push_back(object.name);
            }
        }
    }
    return names.empty() ? std::vector<std::string>{NO_MERGED_OBJECTS} : names;
}

/// The staged merged object @p name, or nullptr.
const KernelDefinition* stagedMergedObject(const std::string& name)
{
    static const auto s_objects = [] {
        std::map<std::string, KernelDefinition> objects;
        for(auto& kernel : stagedKernels(MERGED_ENGINE))
        {
            objects.emplace(kernel.name, std::move(kernel));
        }
        return objects;
    }();
    const auto found = s_objects.find(name);
    return found == s_objects.end() ? nullptr : &found->second;
}

// The dispatch handler of a merged row: a row whose `sources` carry the dBias reduce is
// dispatched by the reduce handler, any other by the plain one.
const PackSymbols MERGED_DISPATCH{std::string_view(MERGED_ENGINE),
                                  "",
                                  "",
                                  "",
                                  "",
                                  "hipkernel.flydsl_sdpa_bwd_merged.dispatch",
                                  "",
                                  "",
                                  ""};
const PackSymbols MERGED_REDUCE_DISPATCH{std::string_view(MERGED_ENGINE),
                                         "",
                                         "",
                                         "",
                                         "",
                                         "hipkernel.flydsl_sdpa_bwd_merged_reduce.dispatch",
                                         "",
                                         "",
                                         ""};

struct ObjectCell
{
    std::string label;
    BwdCase graph;
};

/// The cells of a merged object: the shapes of the merged objects' device screen. A padded object
/// runs 16 below its tile (16 at tile 32, 48 at 64, 80 at 96, 112 at 128, ...); an unpadded one
/// runs at its tile. A bias object runs a B2 H4 (or H8/HK2 when packed) 256 x 256 graph with
/// dBias when store_db != 0, dropout 0.2 where it bakes it, and no mask, since the engine serves
/// no bias beside a mask; an object that stores the gradient and carries the dBias reduce runs
/// cell broadcast over batch and head, which launches the reduce. A causal object runs a
/// top-left, a bottom-right and a 16-key window mask, a plain one no mask, each at 64 x 64 and
/// 288 x 480 with B2 and 3 heads, or 8 query and 2 key heads for a packed object, and dropout
/// 0.1 where it bakes it.
std::vector<ObjectCell> mergedObjectCells(const KernelDefinition& kernel)
{
    const auto tile = intField(kernel, "head_dim");
    const bool padded = intField(kernel, "padded") == 1;
    BwdCase base;
    base.dtype = dataTypeOf(stringField(kernel, "dtype"));
    if(padded)
    {
        base.headDim = tile == 32 ? int64_t{16} : tile - 16;
    }
    else
    {
        base.headDim = tile;
    }
    base.batch = 2;
    base.repeatLaunches = MERGED_REPEAT_LAUNCHES;
    const bool dropout = intField(kernel, "has_dropout") == 1;

    const bool packed = intField(kernel, "gqa_pack") == 1;
    std::vector<ObjectCell> cells;
    if(intField(kernel, "has_bias") == 1)
    {
        auto bias = base;
        bias.heads = packed ? 8 : 4;
        bias.kvHeads = packed ? 2 : 4;
        bias.seqQ = 256;
        bias.seqKv = 256;
        bias.bias = true;
        bias.dbias = intField(kernel, "store_db") != 0;
        bias.dropout = dropout ? 0.2F : 0.0F;
        cells.push_back({"bias", bias});
        if(bias.dbias && kernel.sources.find(REDUCE_LAUNCH_NAME) != kernel.sources.end())
        {
            auto broadcast = bias;
            broadcast.biasOverBatch = true;
            broadcast.biasOverHead = true;
            cells.push_back({"bias broadcast over batch and head", broadcast});
        }
        return cells;
    }

    std::vector<std::pair<std::string, BwdCase>> masks;
    masks.emplace_back("", base);
    if(intField(kernel, "causal") == 1)
    {
        masks.clear();
        auto topLeft = base;
        topLeft.mask = BwdMask::TOP_LEFT;
        masks.emplace_back("top-left", topLeft);
        auto bottomRight = base;
        bottomRight.mask = BwdMask::BOTTOM_RIGHT;
        masks.emplace_back("bottom-right", bottomRight);
        auto window = bottomRight;
        window.windowLeft = 16;
        window.windowRight = 0;
        masks.emplace_back("window 16", window);
    }
    for(const auto& [maskLabel, graph] : masks)
    {
        for(const auto& [seqQ, seqKv] : {std::pair<int64_t, int64_t>{64, 64}, {288, 480}})
        {
            auto cell = graph;
            cell.heads = packed ? 8 : 3;
            cell.kvHeads = packed ? 2 : 3;
            cell.seqQ = seqQ;
            cell.seqKv = seqKv;
            cell.dropout = dropout ? 0.1F : 0.0F;
            cells.push_back({maskLabel + (maskLabel.empty() ? "" : " ") + "q" + std::to_string(seqQ)
                                 + "k" + std::to_string(seqKv),
                             cell});
        }
    }
    return cells;
}

class TestGpuFlydslSdpaBwdMergedObject : public FlydslSdpaBwdDevice,
                                         public ::testing::WithParamInterface<std::string>
{
protected:
    inline static int launchedMergedObjects = 0;

    TestGpuFlydslSdpaBwdMergedObject()
        : FlydslSdpaBwdDevice(MERGED_OPS)
    {
    }

    static void SetUpTestSuite()
    {
        launchedMergedObjects = 0;
    }

    static void TearDownTestSuite()
    {
        if(launchedMergedObjects != 0)
        {
            return;
        }
        const auto* suite = ::testing::UnitTest::GetInstance()->current_test_suite();
        if(suite != nullptr && suite->test_to_run_count() < suite->total_test_count())
        {
            return;
        }
        std::string arch;
        try
        {
            arch = packedArchDeviceProperties().gcnArchName;
        }
        catch(const std::exception&)
        {
            return;
        }
        if(!arch.empty() && flydslShipsForThisDevice("sdpa_bwd_merged"))
        {
            ADD_FAILURE() << "no merged object launched on " << arch
                          << ": every listed object skipped or was missing from staging";
        }
    }
};

/// Runs @p body on the staged merged object @p name and the dispatch handler of its row. An object
/// listed only for other architectures skips; an object listed for this device's architecture that
/// the build did not stage is a failure.
template <class Body>
void withStagedMergedObject(const std::string& name, Body&& body)
{
    if(name == NO_MERGED_OBJECTS)
    {
        reportUnstaged("sdpa_bwd_merged", "this build staged no merged objects");
        return;
    }
    const auto* kernel = stagedMergedObject(name);
    if(kernel == nullptr)
    {
        const auto arch = packedArchDeviceProperties().gcnArchName;
        const auto& catalog = listedMergedCatalog();
        const auto listed = catalog.find(name);
        const bool listedForThisArch = listed == catalog.end() || listed->second.arches.empty()
                                       || listed->second.arches.count(arch) > 0;
        if(listedForThisArch)
        {
            ADD_FAILURE() << name << " is listed by the build's descriptors for " << arch
                          << " but not staged for " << arch;
            return;
        }
        GTEST_SKIP() << name << " is listed for other architectures, not " << arch;
        return;
    }
    const auto& handler = dispatchHandler(
        kernel->sources.find(REDUCE_LAUNCH_NAME) == kernel->sources.end() ? MERGED_DISPATCH
                                                                          : MERGED_REDUCE_DISPATCH);
    body(*kernel, handler);
}

TEST_P(TestGpuFlydslSdpaBwdMergedObject, IsBitwiseStableAndMatchesTheReference)
{
    const auto& name = GetParam();
    if(name == NO_MERGED_OBJECTS)
    {
        ADD_FAILURE() << "this build ships sdpa_bwd_merged for this device but its descriptor "
                         "tree lists no merged object";
        return;
    }
    withStagedMergedObject(name, [&](const auto& kernel, const auto& handler) {
        ++launchedMergedObjects;
        for(const auto& cell : mergedObjectCells(kernel))
        {
            SCOPED_TRACE(name + ": " + cell.label + " (" + describe(cell.graph) + ")");
            expectObjectCase(kernel, handler, cell.graph);
        }
    });
}

/// A NaN in the bias, on the bias cell of each biased merged object of the 16-row family (`mfma_rows
/// = 16` or `gqa_pack`): it reaches dK and dV at its key, where the reference is NaN. The `*NanBias*`
/// cases select the merged d64 32-row object and the policy-picked 16-row one at head dim 128.
/// `Standard` runs the first such object per dtype (MergedListing::SIXTEEN_ROW_BIAS_REPRESENTATIVE),
/// `Comprehensive` every one.
class TestGpuFlydslSdpaBwdMergedNanBiasObject : public TestGpuFlydslSdpaBwdMergedObject
{
protected:
    static void SetUpTestSuite() {}
    static void TearDownTestSuite() {}
};

TEST_P(TestGpuFlydslSdpaBwdMergedNanBiasObject, PropagatesToDkAndDv)
{
    const auto& name = GetParam();
    if(name == NO_MERGED_OBJECTS)
    {
        reportNoSixteenRowObjects("biased merged");
        return;
    }
    withStagedMergedObject(name, [&](const auto& kernel, const auto& handler) {
        const auto cells = mergedObjectCells(kernel);
        ASSERT_FALSE(cells.empty());
        auto graph = cells.front().graph;
        graph.nanBiasAt = NAN_BIAS_AT;
        graph.repeatLaunches = 1;
        SCOPED_TRACE(name + ": " + describe(graph));
        expectObjectCase(kernel, handler, graph);
    });
}

INSTANTIATE_TEST_SUITE_P(
    Standard,
    TestGpuFlydslSdpaBwdMergedNanBiasObject,
    ::testing::ValuesIn(listedMergedObjects(MergedListing::SIXTEEN_ROW_BIAS_REPRESENTATIVE)),
    [](const ::testing::TestParamInfo<std::string>& info) { return info.param; });

INSTANTIATE_TEST_SUITE_P(Comprehensive,
                         TestGpuFlydslSdpaBwdMergedNanBiasObject,
                         ::testing::ValuesIn(listedMergedObjects(MergedListing::SIXTEEN_ROW_BIAS)),
                         [](const ::testing::TestParamInfo<std::string>& info) {
                             return info.param;
                         });

INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuFlydslSdpaBwdMergedObject,
                         ::testing::ValuesIn(listedMergedObjects(MergedListing::REPRESENTATIVE)),
                         [](const ::testing::TestParamInfo<std::string>& info) {
                             return info.param;
                         });

INSTANTIATE_TEST_SUITE_P(Comprehensive,
                         TestGpuFlydslSdpaBwdMergedObject,
                         ::testing::ValuesIn(listedMergedObjects(MergedListing::ALL)),
                         [](const ::testing::TestParamInfo<std::string>& info) {
                             return info.param;
                         });

} // namespace
} // namespace hip_kernel_provider::kernel_ingestor_engine

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_FLYDSL
