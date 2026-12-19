// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

// Redundant with the CMake gate on purpose; see TestFlydslRmsNormEngine.cpp.
#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_FLYDSL)

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <functional>
#include <initializer_list>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include <gtest/gtest.h>

#include <hipdnn_plugin_sdk/PluginApiDataTypes.h>
#include <hipdnn_plugin_sdk/PluginException.hpp>
#include <hipdnn_plugin_sdk/ingestor/Descriptors.hpp>
#include <hipdnn_plugin_sdk/ingestor/KernelDefinition.hpp>
#include <hipdnn_plugin_sdk/ingestor/MatchContext.hpp>
#include <hipdnn_test_sdk/utilities/LogRecorder.hpp>

#include "engines/kernel_ingestor_engine/IngestorPacks.hpp"
#include "engines/kernel_ingestor_engine/packs/FlydslSdpaBwdDeviceHarness.hpp"
#include "engines/kernel_ingestor_engine/packs/FlydslSdpaBwdNativeShared.hpp"
#include "engines/kernel_ingestor_engine/packs/FlydslSdpaBwdTestGraphs.hpp"
#include "engines/kernel_ingestor_engine/packs/IngestorPackTestSupport.hpp"
#include "tests/engines/kernel_ingestor_engine/EmptyDescriptorTree.hpp"

/**
 * @file TestFlydslSdpaBwdEngine.cpp
 * @brief The flyDSL merged SDPA backward pack across its native seams, over a synthetic
 *        descriptor set: no staged shard, no device. The last section is the device cases that
 *        launch graphs repeatedly on both engines and the broadcast-dBias graph on both.
 *
 * The census over what the pack ships is TestFlydslSdpaBwdPacks.cpp. Here a graph is built
 * from the shared matcher's test graphs, run through graph_match, and offered to rows
 * written in the test; a launch is read through describeFlydslSdpaBwdMergedLaunchForTesting,
 * which computes the arguments the dispatch handler's launch() passes without touching a
 * device. Every decline the engine adds over the shared matcher sits beside an accepting
 * control that differs in one field; the matcher's own declines are TestFlydslSdpaBwdMatcher.
 *
 * Kernarg dumps are decoded against the kernel's parameter list (`_PARAMS["merged"]` and
 * `_PARAMS["dbias_reduce"]` in `_sdpa_bwd_cdna_build.py`), and every case states the whole
 * list: a value that moves, or an argument that slides a position, fails it.
 */
namespace hip_kernel_provider::kernel_ingestor_engine
{
namespace
{

using namespace hipdnn_plugin_sdk::ingestor;
using namespace hip_kernel_provider::kernel_ingestor_engine::testing;

namespace data_objects = hipdnn_flatbuffers_sdk::data_objects;

using data_objects::DataType;
using flydsl_sdpa_bwd::SdpaBwdProblem;

const PackSymbols MERGED{"hipkernel:flydsl_sdpa_bwd_merged",
                         "hipkernel.flydsl_sdpa_bwd_merged.graph_match",
                         "",
                         "hipkernel.flydsl_sdpa_bwd_merged.kernel_match",
                         "hipkernel.flydsl_sdpa_bwd_merged.score",
                         "hipkernel.flydsl_sdpa_bwd_merged.dispatch",
                         "",
                         "",
                         ""};

/// The dispatch of the rows whose `sources` carry the dBias reduce as the launch `dbias_reduce`.
const PackSymbols MERGED_REDUCE{"hipkernel:flydsl_sdpa_bwd_merged",
                                "hipkernel.flydsl_sdpa_bwd_merged.graph_match",
                                "",
                                "hipkernel.flydsl_sdpa_bwd_merged.kernel_match",
                                "hipkernel.flydsl_sdpa_bwd_merged.score",
                                "hipkernel.flydsl_sdpa_bwd_merged_reduce.dispatch",
                                "",
                                "",
                                ""};

const char* const REDUCE_SYMBOL = "fmha_bwd_dbias_reduce_gfx950_kernel_1";

// ---------------------------------------------------------------------------
// Graphs
// ---------------------------------------------------------------------------

/// The dimensions of a graph; the default is the shared matcher's baseline.
struct Shape
{
    int64_t batch = 2;
    int64_t heads = 8;
    int64_t kvHeads = 8;
    int64_t seqQ = 16;
    int64_t seqKv = 16;
    int64_t headDimQk = 64;
    int64_t headDimV = 64;
};

SdpaBwdSpec specOf(const Shape& shape, DataType dtype = DataType::HALF)
{
    SdpaBwdSpec spec;
    spec.dtype = dtype;
    spec.batch = shape.batch;
    spec.heads = shape.heads;
    spec.kvHeads = shape.kvHeads;
    spec.seqQ = shape.seqQ;
    spec.seqKv = shape.seqKv;
    spec.headDimQk = shape.headDimQk;
    spec.headDimV = shape.headDimV;
    return spec;
}

SdpaBwdSpec withDropout(const SdpaBwdSpec& spec,
                        float probability = 0.2F,
                        DataType seedType = DataType::INT64,
                        bool passByValue = false)
{
    return spec.withEdit(
        [=](SdpaBwdGraph& g) { addDropout(g, probability, seedType, passByValue); });
}

// ---------------------------------------------------------------------------
// Rows
// ---------------------------------------------------------------------------

/// A merged object's record, as the descriptor generator writes it.
struct RowSpec
{
    /// The record's object name; empty is built from the dtype and tile.
    std::string name;
    std::string dtype = "f16";
    int64_t tile = 64;
    int64_t causal = 0;
    int64_t hasBias = 0;
    int64_t dropout = 0;
    int64_t padded = 0;
    int64_t storeDb = -1;
    int64_t gqaPack = -1;
    int64_t blockThreads = 256;
    int64_t blockKv = 64;
    int64_t blockM = 64;
    int64_t blockQ = 32;
    std::string reduceSymbol;
    int64_t priority = 100;
};

KernelDefinition makeRow(const RowSpec& row)
{
    KernelDefinition kernel;
    kernel.name = row.name.empty()
                      ? "sdpa_bwd_merged_" + row.dtype + "_d" + std::to_string(row.tile)
                      : row.name;
    kernel.priority = row.priority;
    kernel.metadata = {{"dtype", row.dtype},
                       {"head_dim", row.tile},
                       {"head_dim_v", row.tile},
                       {"causal", row.causal},
                       {"has_bias", row.hasBias},
                       {"has_dropout", row.dropout},
                       {"padded", row.padded},
                       {"hints", int64_t{1}},
                       {"floor", std::string("tail")},
                       {"dform", std::string("bk")},
                       {"role_order", std::string("concat")},
                       {"store_db", row.storeDb},
                       {"gqa_pack", row.gqaPack},
                       {"block_threads", row.blockThreads},
                       {"block_kv", row.blockKv},
                       {"block_m", row.blockM},
                       {"block_q", row.blockQ},
                       {"reduce_symbol", row.reduceSymbol}};
    return kernel;
}

RowSpec plainRow(int64_t tile = 64)
{
    RowSpec row;
    row.tile = tile;
    return row;
}

RowSpec causalRow(int64_t tile = 64)
{
    RowSpec row = plainRow(tile);
    row.causal = 1;
    return row;
}

RowSpec biasRow(int64_t tile = 64)
{
    RowSpec row = plainRow(tile);
    row.hasBias = 1;
    row.reduceSymbol = REDUCE_SYMBOL;
    return row;
}

RowSpec dropoutRow(int64_t tile = 64)
{
    RowSpec row = plainRow(tile);
    row.dropout = 1;
    return row;
}

/// The merged table's coverage: exact objects at tiles 32 to 256 and one padded object at 32.
std::vector<RowSpec> catalog()
{
    std::vector<RowSpec> rows;
    for(const int64_t tile : {32, 64, 96, 128, 160, 192, 224, 256})
    {
        rows.push_back(plainRow(tile));
    }
    RowSpec padded = plainRow(32);
    padded.padded = 1;
    rows.push_back(padded);
    return rows;
}

// ---------------------------------------------------------------------------
// Matching
// ---------------------------------------------------------------------------

std::optional<BoundTokens> graphMatch(const SdpaBwdSpec& spec)
{
    const GraphFixture fixture(buildSdpaBwdGraph(spec));
    return matchesGraph(MERGED, fixture.context());
}

/// Whether @p row serves the graph of @p spec; the graph itself must be served.
bool serves(const SdpaBwdSpec& spec, const RowSpec& row)
{
    const GraphFixture fixture(buildSdpaBwdGraph(spec));
    const auto bound = matchesGraph(MERGED, fixture.context());
    if(!bound.has_value())
    {
        throw std::logic_error("test graph is declined by graph_match");
    }
    return matchesKernel(MERGED, fixture.context(), makeRow(row), *bound);
}

bool anyServes(const SdpaBwdSpec& spec, const std::vector<RowSpec>& rows)
{
    if(!graphMatch(spec).has_value())
    {
        return false;
    }
    for(const auto& row : rows)
    {
        if(serves(spec, row))
        {
            return true;
        }
    }
    return false;
}

// ---------------------------------------------------------------------------
// Launches
// ---------------------------------------------------------------------------

/// Every uid the test graphs use, and the host address of a runtime scale when one is given.
std::vector<hipdnnPluginDeviceBuffer_t> buffersFor(float* hostScale = nullptr)
{
    std::vector<hipdnnPluginDeviceBuffer_t> buffers;
    for(int64_t uid = sdpa_bwd_uid::Q; uid <= sdpa_bwd_uid::RAGGED_OFFSET_STATS; ++uid)
    {
        buffers.push_back({uid, asPointer(ptrOf(uid))});
    }
    if(hostScale != nullptr)
    {
        buffers[static_cast<size_t>(sdpa_bwd_uid::SCALE - 1)].ptr = hostScale;
    }
    return buffers;
}

FlydslSdpaBwdMergedLaunchDump dumpOf(const SdpaBwdSpec& spec,
                                     const RowSpec& row,
                                     uint64_t workspace = 0,
                                     float* hostScale = nullptr)
{
    const GraphFixture fixture(buildSdpaBwdGraph(spec));
    return describeFlydslSdpaBwdMergedLaunchForTesting(
        fixture.context(), makeRow(row), buffersFor(hostScale), asPointer(workspace));
}

// ---------------------------------------------------------------------------
// Kernarg images
// ---------------------------------------------------------------------------

/// One kernel parameter: its name and kind -- p pointer, i int32, f float32, l int64.
struct Slot
{
    std::string name;
    char kind;
};

size_t slotBytes(char kind)
{
    return kind == 'p' || kind == 'l' ? 8 : 4;
}

/// `_PARAMS["merged"]`, in order.
const std::vector<Slot>& mergedSlots()
{
    static const std::vector<Slot> s_slots = [] {
        std::vector<Slot> slots;
        const auto add = [&slots](char kind, std::initializer_list<const char*> names) {
            for(const char* name : names)
            {
                slots.push_back({name, kind});
            }
        };
        add('p', {"Q", "K", "V", "B", "O", "DO", "DK", "DV", "DQ", "DB", "LSE"});
        add('i', {"batch_size"});
        add('p', {"seqinfo_q0", "seqinfo_q1", "seqinfo_k0", "seqinfo_k1"});
        add('l', {"mul_Q", "mul_K"});
        for(const char* tensor : {"V", "O", "DO", "DQ", "DK", "DV"})
        {
            slots.push_back({std::string("off_") + tensor, 'p'});
            slots.push_back({std::string("mul_") + tensor, 'l'});
        }
        add('p', {"off_Stats"});
        add('l', {"mul_Stats", "stride_stats_batch", "stride_stats_head", "stride_stats_token"});
        add('i',
            {"varlen_bits",
             "num_seqlens",
             "max_seqlen_q",
             "max_seqlen_k",
             "window_left",
             "window_right"});
        add('p', {"philox_seed_ptr", "philox_offset1"});
        add('l', {"philox_offset2"});
        add('i', {"idropout_p"});
        add('f', {"dropout_scale"});
        add('i', {"num_head_q", "num_head_k", "hdim_qk", "hdim_vo"});
        add('f', {"sm_scale"});
        for(const char* tensor : {"q", "k", "v", "o", "do", "dk", "dv", "dq", "b", "db"})
        {
            const std::string stem = std::string("stride_") + tensor;
            const bool rowAxis = std::string(tensor) == "b" || std::string(tensor) == "db";
            slots.push_back({stem + "_batch", 'l'});
            slots.push_back({stem + "_head", 'l'});
            slots.push_back({stem + (rowAxis ? "_seq_q" : "_seq"), 'l'});
        }
        add('i', {"rt_flags"});
        return slots;
    }();
    return s_slots;
}

/// `_PARAMS["dbias_reduce"]`, in order.
const std::vector<Slot>& reduceSlots()
{
    static const std::vector<Slot> s_slots = {{"DB", 'p'},
                                              {"DBias", 'p'},
                                              {"num_batch", 'i'},
                                              {"num_head", 'i'},
                                              {"seqlen_q", 'i'},
                                              {"seqlen_k", 'i'},
                                              {"reduce_batch", 'i'},
                                              {"reduce_head", 'i'},
                                              {"stride_ws_batch", 'l'},
                                              {"stride_ws_head", 'l'},
                                              {"stride_ws_seq", 'l'},
                                              {"stride_out_batch", 'l'},
                                              {"stride_out_head", 'l'},
                                              {"stride_out_seq", 'l'}};
    return s_slots;
}

/// `_PARAMS["tailzero"]`, in order.
const std::vector<Slot>& tailzeroSlots()
{
    static const std::vector<Slot> s_slots = [] {
        std::vector<Slot> slots;
        for(const char* name : {"DQ", "DK", "DV", "seq_len_q", "seq_len_kv"})
        {
            slots.push_back({name, 'p'});
        }
        for(const char* name : {"B", "Hq", "Hkv", "Sq", "Skv", "Dqk", "Dv"})
        {
            slots.push_back({name, 'i'});
        }
        for(const char* tensor : {"dq", "dk", "dv"})
        {
            for(const char* axis : {"batch", "head", "seq"})
            {
                slots.push_back({std::string("stride_") + tensor + "_" + axis, 'l'});
            }
        }
        slots.push_back({"mask", 'i'});
        return slots;
    }();
    return s_slots;
}

/// The raw bits of a value as its kernel parameter holds it.
uint64_t bits(float value)
{
    uint32_t raw = 0;
    std::memcpy(&raw, &value, sizeof(raw));
    return raw;
}

uint64_t bits(int32_t value)
{
    return static_cast<uint32_t>(value);
}

uint64_t bits(int64_t value)
{
    return static_cast<uint64_t>(value);
}

uint64_t bits(uint64_t value)
{
    return value;
}

/// The parameter values a kernarg image holds, by name, read at each parameter's natural offset.
std::map<std::string, uint64_t> decode(const std::vector<unsigned char>& image,
                                       const std::vector<Slot>& slots)
{
    std::map<std::string, uint64_t> values;
    size_t offset = 0;
    for(const auto& slot : slots)
    {
        const size_t size = slotBytes(slot.kind);
        offset = (offset + size - 1) / size * size;
        uint64_t raw = 0;
        if(offset + size <= image.size())
        {
            std::memcpy(&raw, image.data() + offset, size);
        }
        values[slot.name] = raw;
        offset += size;
    }
    return values;
}

size_t imageBytes(const std::vector<Slot>& slots)
{
    size_t offset = 0;
    for(const auto& slot : slots)
    {
        const size_t size = slotBytes(slot.kind);
        offset = (offset + size - 1) / size * size + size;
    }
    return offset;
}

/// Every parameter of one launch: starts from the baseline graph's dense launch and is edited
/// into the case under test.
class Golden
{
public:
    explicit Golden(const Shape& shape = {}, int64_t tile = 64)
    {
        const auto ceil8 = [](int64_t value) { return (value + 7) / 8 * 8; };
        // The matcher records 0 on a unit axis.
        const auto stride
            = [](int64_t extent, int64_t value) { return extent > 1 ? value : int64_t{0}; };
        const auto set3
            = [&](const std::string& tensor, int64_t heads, int64_t seq, int64_t headDim) {
                  this->set("stride_" + tensor + "_batch",
                            stride(shape.batch, heads * seq * ceil8(headDim)));
                  this->set("stride_" + tensor + "_head", stride(heads, seq * ceil8(headDim)));
                  // A unit sequence axis keeps its row pitch.
                  this->set("stride_" + tensor + "_seq", ceil8(headDim));
              };
        for(const auto& slot : mergedSlots())
        {
            _values[slot.name] = 0;
        }
        using namespace sdpa_bwd_uid;
        set("Q", ptrOf(Q));
        set("K", ptrOf(K));
        set("V", ptrOf(V));
        // A graph without bias passes O for B, DB, the lengths and the seed and offset
        // pointers; a dense tensor passes a null offset array and multiplier 0.
        set("B", ptrOf(O));
        set("O", ptrOf(O));
        set("DO", ptrOf(DO));
        set("DK", ptrOf(DK));
        set("DV", ptrOf(DV));
        set("DQ", ptrOf(DQ));
        set("DB", ptrOf(O));
        set("LSE", ptrOf(STATS));
        set("batch_size", static_cast<int32_t>(shape.batch));
        for(const char* name : {"seqinfo_q0", "seqinfo_k0"})
        {
            set(name, ptrOf(O));
        }
        set("max_seqlen_q", static_cast<int32_t>(shape.seqQ));
        set("max_seqlen_k", static_cast<int32_t>(shape.seqKv));
        set("philox_seed_ptr", ptrOf(O));
        set("philox_offset1", ptrOf(O));
        set("dropout_scale", 1.0F);
        set("num_head_q", static_cast<int32_t>(shape.heads));
        set("num_head_k", static_cast<int32_t>(shape.kvHeads));
        set("hdim_qk", static_cast<int32_t>(shape.headDimQk));
        set("hdim_vo", static_cast<int32_t>(shape.headDimV));
        set("sm_scale", 1.0F);
        set3("q", shape.heads, shape.seqQ, shape.headDimQk);
        set3("k", shape.kvHeads, shape.seqKv, shape.headDimQk);
        set3("v", shape.kvHeads, shape.seqKv, shape.headDimV);
        set3("o", shape.heads, shape.seqQ, shape.headDimV);
        set3("do", shape.heads, shape.seqQ, shape.headDimV);
        set3("dk", shape.kvHeads, shape.seqKv, shape.headDimQk);
        set3("dv", shape.kvHeads, shape.seqKv, shape.headDimV);
        set3("dq", shape.heads, shape.seqQ, shape.headDimQk);
        // The stats' strides: the matcher records 0 on a unit axis, and the launch gives a
        // unit sequence axis the contiguous pitch the kernels bound the LSE span by.
        set("stride_stats_batch", stride(shape.batch, shape.heads * shape.seqQ));
        set("stride_stats_head", stride(shape.heads, shape.seqQ));
        set("stride_stats_token", int64_t{1});
        const bool padded = shape.headDimQk != tile || shape.headDimV != tile;
        set("rt_flags", static_cast<int32_t>(padded ? 1 : 0));
    }

    template <typename T>
    Golden& set(const std::string& name, T value)
    {
        _values.at(name) = bits(value);
        return *this;
    }

    /// The (batch, head, row) strides of the bias, or of dB with @p tensor "db".
    Golden& strides(const std::string& tensor, int64_t batch, int64_t head, int64_t row)
    {
        set("stride_" + tensor + "_batch", batch);
        set("stride_" + tensor + "_head", head);
        set("stride_" + tensor + "_seq_q", row);
        return *this;
    }

    const std::map<std::string, uint64_t>& values() const
    {
        return _values;
    }

private:
    std::map<std::string, uint64_t> _values;
};

void expectKernarg(const std::vector<unsigned char>& image, const Golden& golden)
{
    ASSERT_EQ(image.size(), 604U);
    ASSERT_EQ(imageBytes(mergedSlots()), 604U);
    const auto actual = decode(image, mergedSlots());
    for(const auto& slot : mergedSlots())
    {
        EXPECT_EQ(actual.at(slot.name), golden.values().at(slot.name)) << slot.name;
    }
}

/// The reduce kernel's parameters, as a launch hands them over.
struct ReduceGolden
{
    uint64_t workspace;
    uint64_t dBias;
    int32_t numBatch;
    int32_t numHead;
    int32_t seqLenQ;
    int32_t seqLenK;
    int32_t reduceBatch;
    int32_t reduceHead;
    std::array<int64_t, 3> workspaceStrides;
    std::array<int64_t, 3> outStrides;
};

void expectReduceKernarg(const std::vector<unsigned char>& image, const ReduceGolden& golden)
{
    ASSERT_EQ(image.size(), 88U);
    ASSERT_EQ(imageBytes(reduceSlots()), 88U);
    const auto actual = decode(image, reduceSlots());
    EXPECT_EQ(actual.at("DB"), golden.workspace);
    EXPECT_EQ(actual.at("DBias"), golden.dBias);
    EXPECT_EQ(actual.at("num_batch"), bits(golden.numBatch));
    EXPECT_EQ(actual.at("num_head"), bits(golden.numHead));
    EXPECT_EQ(actual.at("seqlen_q"), bits(golden.seqLenQ));
    EXPECT_EQ(actual.at("seqlen_k"), bits(golden.seqLenK));
    EXPECT_EQ(actual.at("reduce_batch"), bits(golden.reduceBatch));
    EXPECT_EQ(actual.at("reduce_head"), bits(golden.reduceHead));
    EXPECT_EQ(actual.at("stride_ws_batch"), bits(golden.workspaceStrides[0]));
    EXPECT_EQ(actual.at("stride_ws_head"), bits(golden.workspaceStrides[1]));
    EXPECT_EQ(actual.at("stride_ws_seq"), bits(golden.workspaceStrides[2]));
    EXPECT_EQ(actual.at("stride_out_batch"), bits(golden.outStrides[0]));
    EXPECT_EQ(actual.at("stride_out_head"), bits(golden.outStrides[1]));
    EXPECT_EQ(actual.at("stride_out_seq"), bits(golden.outStrides[2]));
}

size_t workspaceBytesOf(const SdpaBwdSpec& spec, const RowSpec& row)
{
    const GraphFixture fixture(buildSdpaBwdGraph(spec));
    const auto bound = matchesGraph(MERGED, fixture.context());
    if(!bound.has_value())
    {
        throw std::logic_error("test graph is declined by graph_match");
    }
    return dispatchHandler(MERGED).workspaceBytes(fixture.context(), *bound, makeRow(row));
}

// ---------------------------------------------------------------------------
// graph_match
// ---------------------------------------------------------------------------

TEST(TestFlydslSdpaBwdMergedGraph, ServesThePlainGraphTheSharedMatcherAccepts)
{
    EXPECT_TRUE(std::holds_alternative<SdpaBwdProblem>(matchSdpaBwdSpec(baseSpec())));
    EXPECT_TRUE(graphMatch(baseSpec()).has_value());
}

TEST(TestFlydslSdpaBwdMergedGraph, DeclinesAGraphTheSharedMatcherDeclines)
{
    // Every tensor in fp32: DT-2, a [data_type] decline. The merged engine has no fp32 family and
    // keeps the matcher's default options (no acceptFloat), so FLOAT stays declined.
    const auto spec = specOf({}, DataType::FLOAT);
    EXPECT_TRUE(std::holds_alternative<flydsl_sdpa_bwd::Decline>(matchSdpaBwdSpec(spec)));
    EXPECT_FALSE(graphMatch(spec).has_value());
}

TEST(TestFlydslSdpaBwdMergedGraph, DeclinesAForwardGraphWithoutAnalysingIt)
{
    const auto spec
        = baseSpec().withEdit([](SdpaBwdGraph& g) { g.nodeKind = SdpaBwdNodeKind::FORWARD; });
    EXPECT_FALSE(graphMatch(spec).has_value());
}

TEST(TestFlydslSdpaBwdMergedGraph, SK0ServesASinkWithoutDsinkAndDeclinesADsink)
{
    // The merged kernels read the caller's sink-inclusive LSE: a sink alone changes nothing.
    EXPECT_TRUE(graphMatch(baseSpec().withEdit([](SdpaBwdGraph& g) {
                    addSink(g, DataType::HALF);
                })).has_value());
    EXPECT_FALSE(graphMatch(baseSpec().withEdit([](SdpaBwdGraph& g) {
                     addSink(g, DataType::HALF);
                     addDsink(g, DataType::HALF);
                 })).has_value());
}

TEST(TestFlydslSdpaBwdMergedGraph, RN1DeclinesAGraphWithAnRngDump)
{
    EXPECT_FALSE(graphMatch(baseSpec().withEdit([](SdpaBwdGraph& g) {
                     g.attributes.rngDumpUid = sdpa_bwd_uid::RNG_DUMP;
                 })).has_value());
}

TEST(TestFlydslSdpaBwdMergedGraph, DE1ServesADeterministicGraph)
{
    EXPECT_TRUE(graphMatch(baseSpec().withEdit([](SdpaBwdGraph& g) {
                    g.attributes.isDeterministicAlgorithm = true;
                })).has_value());
}

TEST(TestFlydslSdpaBwdMergedGraph, EN1DeclinesAHeadSizeNoMergedObjectCovers)
{
    const auto atDim = [](int64_t qk, int64_t v) {
        Shape shape;
        shape.headDimQk = qk;
        shape.headDimV = v;
        return specOf(shape);
    };
    // The shared matcher serves both; the merged engine declines >128 unless an exact 32-step
    // tile in (128, 256], while accepting <=128 (including D=72/80 and unequal dims).
    for(const int64_t headDim : {144, 288})
    {
        ASSERT_TRUE(
            std::holds_alternative<SdpaBwdProblem>(matchSdpaBwdSpec(atDim(headDim, headDim))));
        EXPECT_FALSE(graphMatch(atDim(headDim, headDim)).has_value()) << headDim;
    }
    EXPECT_FALSE(graphMatch(atDim(160, 128)).has_value());
    EXPECT_TRUE(graphMatch(atDim(80, 80)).has_value());
    EXPECT_TRUE(graphMatch(atDim(100, 100)).has_value());
    EXPECT_TRUE(graphMatch(atDim(96, 96)).has_value());
    EXPECT_TRUE(graphMatch(atDim(224, 224)).has_value());
    EXPECT_TRUE(graphMatch(atDim(256, 256)).has_value());
    EXPECT_TRUE(graphMatch(atDim(24, 24)).has_value());
}

TEST(TestFlydslSdpaBwdMergedGraph, EN1DeclinesF16AtHeadSize160WhereNoF16ObjectExists)
{
    // The merged table ships tile-160 objects for bf16 only. The repro graph is
    // b4, hq = hkv = 6, sq 1023, skv 1024, d160, non-causal.
    Shape shape;
    shape.batch = 4;
    shape.heads = 6;
    shape.kvHeads = 6;
    shape.seqQ = 1023;
    shape.seqKv = 1024;
    shape.headDimQk = 160;
    shape.headDimV = 160;
    ASSERT_TRUE(std::holds_alternative<SdpaBwdProblem>(matchSdpaBwdSpec(specOf(shape))));

    {
        const auto recorder
            = hipdnn_test_sdk::utilities::SharedLogRecorder::withOverrideLevel(HIPDNN_SEV_INFO);
        EXPECT_FALSE(graphMatch(specOf(shape, DataType::HALF)).has_value());
        EXPECT_TRUE(recorder.hasLogContaining(HIPDNN_SEV_INFO, "declined the graph [head_size]"));
    }
    {
        const auto recorder
            = hipdnn_test_sdk::utilities::SharedLogRecorder::withOverrideLevel(HIPDNN_SEV_INFO);
        EXPECT_TRUE(graphMatch(specOf(shape, DataType::BFLOAT16)).has_value());
        EXPECT_FALSE(recorder.hasLogContaining(HIPDNN_SEV_INFO, "declined the graph"));
    }
    // The other f16 tiles around it keep serving.
    shape.headDimQk = 128;
    shape.headDimV = 128;
    EXPECT_TRUE(graphMatch(specOf(shape, DataType::HALF)).has_value());
    shape.headDimQk = 192;
    shape.headDimV = 192;
    EXPECT_TRUE(graphMatch(specOf(shape, DataType::HALF)).has_value());
}

TEST(TestFlydslSdpaBwdMergedGraph, EN2ServesPaddedVarlenTheMatcherAccepts)
{
    const auto padded = baseSpec().withEdit([](SdpaBwdGraph& g) { addSeqLens(g); });
    ASSERT_TRUE(std::holds_alternative<SdpaBwdProblem>(matchSdpaBwdSpec(padded)));
    EXPECT_TRUE(graphMatch(padded).has_value());
}

TEST(TestFlydslSdpaBwdMergedGraph, EN2ServesPaddedVarlenWithAMask)
{
    const auto padded = withCausal(baseSpec()).withEdit([](SdpaBwdGraph& g) { addSeqLens(g); });
    ASSERT_TRUE(std::holds_alternative<SdpaBwdProblem>(matchSdpaBwdSpec(padded)));
    EXPECT_TRUE(graphMatch(padded).has_value());
}

TEST(TestFlydslSdpaBwdMergedGraph, BI8DeclinesABiasOutsideTheStagingContract)
{
    // A row-broadcast bias has no padding behind its single row: staged only at Sk % 8 == 0.
    const auto rowBroadcast = [](int64_t seqKv) {
        Shape shape;
        shape.seqKv = seqKv;
        return specOf(shape).withEdit([=](SdpaBwdGraph& g) {
            auto& bias = addBias(g, {2, 8, 1, seqKv});
            bias.strides = {int64_t{8} * 24, 24, 24, 1};
        });
    };
    ASSERT_TRUE(std::holds_alternative<SdpaBwdProblem>(matchSdpaBwdSpec(rowBroadcast(20))));
    EXPECT_FALSE(graphMatch(rowBroadcast(20)).has_value());
    EXPECT_TRUE(graphMatch(rowBroadcast(24)).has_value());
}

// ---------------------------------------------------------------------------
// kernel_match
// ---------------------------------------------------------------------------

TEST(TestFlydslSdpaBwdMergedKernel, ServesAPlainGraphWithAPlainObject)
{
    EXPECT_TRUE(serves(baseSpec(), plainRow()));
}

TEST(TestFlydslSdpaBwdMergedKernel, ServesTheMaskedGraphsWithTheCausalObjectOnly)
{
    const auto bottomRight
        = baseSpec().withEdit([](SdpaBwdGraph& g) { g.attributes.causalMaskBottomRight = true; });
    const auto window = baseSpec().withEdit([](SdpaBwdGraph& g) { g.attributes.leftBound = 4; });
    for(const auto& spec : {withCausal(baseSpec()), bottomRight, window})
    {
        EXPECT_TRUE(serves(spec, causalRow()));
        EXPECT_FALSE(serves(spec, plainRow()));
    }
    EXPECT_FALSE(serves(baseSpec(), causalRow()));
}

TEST(TestFlydslSdpaBwdMergedKernel, ServesABiasGraphWithABiasObjectOnly)
{
    const auto spec = withBias(baseSpec(), false);
    EXPECT_TRUE(serves(spec, biasRow()));
    EXPECT_FALSE(serves(spec, plainRow()));
    EXPECT_FALSE(serves(baseSpec(), biasRow()));
}

TEST(TestFlydslSdpaBwdMergedKernel, ServesADtypeOnlyWithItsObject)
{
    RowSpec bf16 = plainRow();
    bf16.dtype = "bf16";
    EXPECT_TRUE(serves(baseSpec(), plainRow()));
    EXPECT_FALSE(serves(baseSpec(), bf16));
    EXPECT_TRUE(serves(specOf({}, DataType::BFLOAT16), bf16));
    EXPECT_FALSE(serves(specOf({}, DataType::BFLOAT16), plainRow()));
}

TEST(TestFlydslSdpaBwdMergedKernel, ServesDropoutOnlyWithADropoutObject)
{
    const auto spec = withDropout(baseSpec());
    EXPECT_TRUE(serves(spec, dropoutRow()));
    EXPECT_FALSE(serves(spec, plainRow()));
    EXPECT_FALSE(serves(baseSpec(), dropoutRow()));
}

TEST(TestFlydslSdpaBwdMergedKernel, ProbabilityZeroWithSeedAndOffsetRunsThePlainObjects)
{
    const auto plain = graphMatch(baseSpec());
    ASSERT_TRUE(plain.has_value());
    for(const auto& spec : {withDropout(baseSpec(), 0.0F, DataType::INT64, false),
                            withDropout(baseSpec(), 0.0F, DataType::INT64, true),
                            withDropout(baseSpec(), 0.0F, DataType::INT32, true)})
    {
        EXPECT_EQ(graphMatch(spec), plain);
        EXPECT_TRUE(serves(spec, plainRow()));
        EXPECT_FALSE(serves(spec, dropoutRow()));
        EXPECT_EQ(workspaceBytesOf(spec, plainRow()), 0U);
    }
}

TEST(TestFlydslSdpaBwdMergedKernel, EN1ServesAnExactObjectOnlyAtItsTile)
{
    Shape wide;
    wide.headDimQk = 96;
    wide.headDimV = 96;
    EXPECT_FALSE(serves(specOf(wide), plainRow(64)));
    EXPECT_TRUE(serves(specOf(wide), plainRow(96)));
}

TEST(TestFlydslSdpaBwdMergedKernel, EN1DoesNotServeAValueDimThatDiffersFromTheKeyDim)
{
    Shape mla;
    mla.headDimQk = 64;
    mla.headDimV = 32;
    EXPECT_FALSE(anyServes(specOf(mla), catalog()));
    const Shape equal;
    EXPECT_TRUE(serves(specOf(equal), plainRow(64)));
}

TEST(TestFlydslSdpaBwdMergedKernel, EN1ServesAPaddedObjectAtOrBelowItsTile)
{
    RowSpec padded = plainRow(32);
    padded.padded = 1;
    const auto servesDims = [&](int64_t qk, int64_t v) {
        Shape shape;
        shape.headDimQk = qk;
        shape.headDimV = v;
        return serves(specOf(shape), padded);
    };
    EXPECT_TRUE(servesDims(24, 24));
    EXPECT_TRUE(servesDims(32, 32));
    EXPECT_TRUE(servesDims(32, 16));
    EXPECT_TRUE(servesDims(8, 8));
    for(const int64_t headDim : {64, 96, 128, 192})
    {
        // The padded tile-32 object serves no head dim above its tile.
        EXPECT_FALSE(servesDims(headDim, headDim)) << "D " << headDim;
    }
}

TEST(TestFlydslSdpaBwdMergedKernel, EN1ServesTheSmallestTilePaddedBelowIt)
{
    RowSpec padded = plainRow(32);
    padded.padded = 1;
    Shape smallShape;
    smallShape.headDimQk = 24;
    smallShape.headDimV = 24;
    EXPECT_TRUE(serves(specOf(smallShape), padded));
    EXPECT_FALSE(serves(specOf(smallShape), plainRow(32)));
}

TEST(TestFlydslSdpaBwdMergedKernel, EN1ServesNoHeadDimTheCatalogDoesNotCover)
{
    const auto rows = catalog();
    // The f16 table has no tile-160 object, so the graph match declines f16 at D = 160.
    for(const int64_t headDim : {24, 32, 64, 96, 128, 192, 224, 256})
    {
        Shape shape;
        shape.headDimQk = headDim;
        shape.headDimV = headDim;
        EXPECT_TRUE(anyServes(specOf(shape), rows)) << "D " << headDim;
    }
    // D = 100 sits between tiles and D = 288 above the merged table: no row serves either,
    // and the graph beside them (D = 96) is served.
    for(const int64_t headDim : {100, 288})
    {
        Shape shape;
        shape.headDimQk = headDim;
        shape.headDimV = headDim;
        EXPECT_FALSE(anyServes(specOf(shape), rows)) << "D " << headDim;
    }
    Shape unequal;
    unequal.headDimQk = 64;
    unequal.headDimV = 32;
    EXPECT_FALSE(anyServes(specOf(unequal), rows));
}

TEST(TestFlydslSdpaBwdMergedKernel, EN3ServesAGqaPackedObjectOnlyAGroupedQueryGraph)
{
    RowSpec packed = plainRow();
    packed.gqaPack = 1;
    Shape grouped;
    grouped.kvHeads = 2;
    EXPECT_TRUE(serves(specOf(grouped), packed));
    EXPECT_FALSE(serves(baseSpec(), packed));
    // A grouped graph is served unpacked too.
    EXPECT_TRUE(serves(specOf(grouped), plainRow()));
    // Padded varlen without dropout is packed; padded varlen with dropout is served unpacked.
    const auto paddedVarlen = specOf(grouped).withEdit([](SdpaBwdGraph& g) { addSeqLens(g); });
    EXPECT_TRUE(serves(paddedVarlen, packed));
    const auto paddedDropout = paddedVarlen.withEdit(
        [](SdpaBwdGraph& g) { addDropout(g, 0.2F, DataType::INT64, false); });
    RowSpec dropoutUnpacked = plainRow();
    dropoutUnpacked.dropout = 1;
    RowSpec dropoutPacked = packed;
    dropoutPacked.dropout = 1;
    EXPECT_FALSE(serves(paddedDropout, dropoutPacked));
    EXPECT_TRUE(serves(paddedDropout, dropoutUnpacked));
}

TEST(TestFlydslSdpaBwdMergedKernel, C2PackedRowServesOnlyATileWithinThePackBound)
{
    Shape grouped;
    grouped.kvHeads = 2;
    const auto servedWith = [&](int64_t blockQ) {
        RowSpec packed = plainRow();
        packed.gqaPack = 1;
        packed.blockQ = blockQ;
        return serves(specOf(grouped), packed);
    };
    // The tile is resolved at generation: a row that records none, a non-positive one or one
    // above the bound the span arithmetic assumes (PACK_MAX_BLOCK_Q) serves nothing.
    EXPECT_FALSE(servedWith(-1));
    EXPECT_FALSE(servedWith(0));
    EXPECT_FALSE(servedWith(65));
    EXPECT_TRUE(servedWith(64));
    EXPECT_TRUE(servedWith(32));
    // An unpacked row has no packed tile to bound.
    RowSpec unpacked = plainRow();
    unpacked.blockQ = -1;
    EXPECT_TRUE(serves(specOf(grouped), unpacked));
}

TEST(TestFlydslSdpaBwdMergedDispatch, LaunchesTheMergedKernelAndTheTailZeroKernel)
{
    EXPECT_EQ(dispatchHandler(MERGED).launchNames(), (std::set<std::string>{"merged", "tailzero"}));
    EXPECT_EQ(dispatchHandler(MERGED_REDUCE).launchNames(),
              (std::set<std::string>{"merged", "dbias_reduce", "tailzero"}));
}

TEST(TestFlydslSdpaBwdMergedKernel, EN3DeclinesAPackedObjectOnceTheGroupPassesThePackSplitBound)
{
    RowSpec packed = plainRow(128);
    packed.dtype = "bf16";
    packed.gqaPack = 1;
    RowSpec unpacked = plainRow(128);
    unpacked.dtype = "bf16";
    const auto multiQuery = [](int64_t seq) {
        Shape shape;
        shape.batch = 1;
        shape.heads = 32;
        shape.kvHeads = 1;
        shape.seqQ = seq;
        shape.seqKv = seq;
        shape.headDimQk = 128;
        shape.headDimV = 128;
        return specOf(shape, DataType::BFLOAT16);
    };
    // Each head's slab is 128 MiB, which fits, and the 32 heads of the group span 4 GiB. The
    // packed row count already passes the pack_split bound, so the object declines on that
    // before any span; the unpacked object, which rebases per head, serves the graph.
    ASSERT_TRUE(graphMatch(multiQuery(524288)).has_value());
    EXPECT_FALSE(serves(multiQuery(524288), packed));
    EXPECT_TRUE(serves(multiQuery(524288), unpacked));
    EXPECT_TRUE(serves(multiQuery(4096), packed));
}

/// Eight query heads over one key head at a small Sq, so the pack_split bound holds and only a
/// packed span can decline. Each case sets the head stride of one tensor and serves the same
/// graph with a smaller stride as the accepting control.
SdpaBwdSpec packedSpanSpec(const std::string& tensor, int64_t headStride, bool withBiasTensor)
{
    constexpr int64_t SEQ = 4096;
    constexpr int64_t HEADS = 8;
    Shape shape;
    shape.batch = 1;
    shape.heads = HEADS;
    shape.kvHeads = 1;
    shape.seqQ = SEQ;
    shape.seqKv = 64;
    auto spec = specOf(shape);
    if(withBiasTensor)
    {
        spec = withBias(spec, false);
    }
    return spec.withEdit([=](SdpaBwdGraph& g) {
        auto& edited = g.tensor(tensor);
        edited.strides[0] = HEADS * headStride;
        edited.strides[1] = headStride;
    });
}

TEST(TestFlydslSdpaBwdMergedKernel, EN3DeclinesAPackedObjectWhoseHeadStrideSpansMoreThan32Bits)
{
    RowSpec packed = plainRow();
    packed.gqaPack = 1;
    RowSpec packedBias = biasRow();
    packedBias.gqaPack = 1;
    // (G - 1) head strides of 2^28 elements span 3.5 GiB; at 2^26 they span 0.9 GiB. The
    // accepting control for each tensor differs in that stride only.
    constexpr int64_t WIDE = int64_t{1} << 28;
    constexpr int64_t NARROW = int64_t{1} << 26;
    for(const char* tensor : {"q", "do", "o"})
    {
        SCOPED_TRACE(tensor);
        const auto wide = packedSpanSpec(tensor, WIDE, false);
        ASSERT_TRUE(graphMatch(wide).has_value());
        EXPECT_FALSE(serves(wide, packed));
        EXPECT_TRUE(serves(wide, plainRow()));
        EXPECT_TRUE(serves(packedSpanSpec(tensor, NARROW, false), packed));
    }
    const auto wideBias = packedSpanSpec("bias", WIDE, true);
    ASSERT_TRUE(graphMatch(wideBias).has_value());
    EXPECT_FALSE(serves(wideBias, packedBias));
    EXPECT_TRUE(serves(wideBias, biasRow()));
    EXPECT_TRUE(serves(packedSpanSpec("bias", NARROW, true), packedBias));
}

TEST(TestFlydslSdpaBwdMergedKernel, EN3ServesAPackedObjectOnlyWhenTheStatsRowsFit32Bits)
{
    // Q, dO and O share one head (stride 0), so their spans fit; two rows per head keep the
    // pack_split bound far inside. A token-major layout puts the group's 2^23 interleaved
    // heads between rows: the matcher declines it, as the kernels address 256 padded rows
    // (256 x 2^23 x 4 bytes = 2^33) past the two real ones at that token stride. A head-major
    // layout has token stride 1 and is served, by the packed object as well. One block per
    // head: 2^23 + 1 blocks of 256 threads stay under 2^32 work-items.
    constexpr int64_t HEADS = int64_t{1} << 23;
    constexpr int64_t SEQ = 2;
    RowSpec packed = plainRow();
    packed.gqaPack = 1;
    const auto stats = [&](bool tokenMajor) {
        Shape shape;
        shape.batch = 1;
        shape.heads = HEADS;
        shape.kvHeads = 1;
        shape.seqQ = SEQ;
        shape.seqKv = 16;
        return specOf(shape).withEdit([=](SdpaBwdGraph& g) {
            for(const char* tensor : {"q", "do", "o"})
            {
                g.tensor(tensor).strides[1] = 0;
            }
            g.tensor("stats").strides = tokenMajor ? std::vector<int64_t>{HEADS * SEQ, 1, HEADS, 1}
                                                   : std::vector<int64_t>{HEADS * SEQ, SEQ, 1, 1};
        });
    };
    EXPECT_FALSE(graphMatch(stats(true)).has_value());
    ASSERT_TRUE(graphMatch(stats(false)).has_value());
    EXPECT_TRUE(serves(stats(false), packed));
    EXPECT_TRUE(serves(stats(false), plainRow()));
}

TEST(TestFlydslSdpaBwdMergedKernel,
     EN3DeclinesAPackedObjectWhenThePaddedStatsGroupSpansMoreThan32Bits)
{
    // The same graph as above with the stats heads padded to 128 floats apart: one head's rows
    // still fit a 32-bit descriptor, so the matcher serves the graph, but the group's heads
    // reach ((2^23 - 1) * 128 + 2) * 4 bytes (about 2^32), past it. Only the packed object,
    // whose descriptor covers the group, declines; the unpacked row rebases per head and is
    // served. The launch is 2^23 + 1 blocks of 256 threads, under 2^32 work-items.
    constexpr int64_t HEADS = int64_t{1} << 23;
    constexpr int64_t SEQ = 2;
    constexpr int64_t PAD = 128;
    RowSpec packed = plainRow();
    packed.gqaPack = 1;
    const auto stats = [&](int64_t headStride) {
        Shape shape;
        shape.batch = 1;
        shape.heads = HEADS;
        shape.kvHeads = 1;
        shape.seqQ = SEQ;
        shape.seqKv = 16;
        return specOf(shape).withEdit([=](SdpaBwdGraph& g) {
            for(const char* tensor : {"q", "do", "o"})
            {
                g.tensor(tensor).strides[1] = 0;
            }
            g.tensor("stats").strides = {HEADS * headStride, headStride, 1, 1};
        });
    };
    ASSERT_TRUE(graphMatch(stats(PAD)).has_value());
    EXPECT_FALSE(serves(stats(PAD), packed));
    EXPECT_TRUE(serves(stats(PAD), plainRow()));
    EXPECT_TRUE(serves(stats(SEQ), packed));
}

TEST(TestFlydslSdpaBwdMergedKernel, EN3ServesAPackedObjectOnlyWhenThePackSplitIsExact)
{
    RowSpec packed = plainRow();
    packed.gqaPack = 1;
    const auto multiQuery = [](int64_t seq) {
        Shape shape;
        shape.batch = 1;
        shape.heads = 8;
        shape.kvHeads = 1;
        shape.seqQ = seq;
        shape.seqKv = seq;
        return specOf(shape);
    };
    // The bound is (Sq * G + 2 * block_q) * Sq < 2^31 with block_q 64: 2,050,048,000 at 16000
    // rows serves; 2,148,531,840 at 16380 declines, and 2,146,435,200 without the pad term
    // would have served it. 50000 rows is far past it.
    for(const int64_t seq : {16000, 16380, 50000})
    {
        ASSERT_TRUE(graphMatch(multiQuery(seq)).has_value());
        EXPECT_TRUE(serves(multiQuery(seq), plainRow()));
    }
    EXPECT_TRUE(serves(multiQuery(4096), packed));
    EXPECT_TRUE(serves(multiQuery(16000), packed));
    EXPECT_FALSE(serves(multiQuery(16380), packed));
    EXPECT_FALSE(serves(multiQuery(50000), packed));
}

TEST(TestFlydslSdpaBwdMergedKernel, EN3ServesAMultiQueryGraphWithAPackedObject)
{
    RowSpec packed = plainRow();
    packed.gqaPack = 1;
    Shape multiQuery;
    multiQuery.kvHeads = 1;
    EXPECT_TRUE(serves(specOf(multiQuery), packed));
}

TEST(TestFlydslSdpaBwdMergedGraph, BI8DeclinesABiasWhoseRowStrideIsNotAMultipleOfEight)
{
    // Every merged bias object stages the bias, whatever else it is built for.
    Shape ragged;
    ragged.seqKv = 12;
    EXPECT_FALSE(graphMatch(withBias(specOf(ragged), false)).has_value());
    EXPECT_TRUE(graphMatch(withBias(baseSpec(), false)).has_value());
}

TEST(TestFlydslSdpaBwdMergedGraph, BI8DeclinesABiasWhoseHeadStrideIsNotAMultipleOfEight)
{
    const auto padded = baseSpec().withEdit([](SdpaBwdGraph& g) {
        auto& bias = addBias(g);
        // A row stride of 16 with head planes 4 elements past their rows.
        bias.strides = {g.heads * (g.seqQ * 16 + 4), g.seqQ * 16 + 4, 16, 1};
    });
    EXPECT_FALSE(graphMatch(padded).has_value());
}

TEST(TestFlydslSdpaBwdMergedGraph, BI8DeclinesABiasWhoseRowStrideIsBelowThePaddedKeyLength)
{
    // Row strides are multiples of 8, but the bias chunk contract needs a row to span
    // ceil8(Skv) elements.
    const auto withRowStride = [](int64_t rowStride) {
        return baseSpec().withEdit([rowStride](SdpaBwdGraph& g) {
            auto& bias = addBias(g);
            bias.strides = {g.heads * g.seqQ * rowStride, g.seqQ * rowStride, rowStride, 1};
        });
    };
    EXPECT_FALSE(graphMatch(withRowStride(8)).has_value());
    EXPECT_TRUE(graphMatch(withRowStride(16)).has_value());
}

TEST(TestFlydslSdpaBwdMergedKernel, BI8ServesABroadcastBiasWhoseBroadcastAxesHaveNoStride)
{
    const auto spec = withBias(baseSpec(), false, {1, 1, 16, 16});
    EXPECT_TRUE(serves(spec, biasRow()));
}

TEST(TestFlydslSdpaBwdMergedKernel, BI8ServesARowBroadcastBiasAndLaunchesItWithAZeroRowStride)
{
    const auto spec = withBias(baseSpec(), false, {2, 8, 1, 16});
    EXPECT_TRUE(serves(spec, biasRow()));
    // The matcher records a zero stride on the single-row axis; the kernel reads one row for
    // every query row.
    const auto dump = dumpOf(spec, biasRow());
    expectKernarg(dump.kernarg,
                  Golden().set("B", ptrOf(sdpa_bwd_uid::BIAS)).strides("b", 128, 16, 0));
}

TEST(TestFlydslSdpaBwdMergedKernel,
     RowBroadcastBiasWithAPartialQueryTileIsServedByMergedBiasDropoutObject)
{
    RowSpec row = biasRow();
    row.name = "sdpa_bwd_merged_bf16_d64_causal0_bias1_dropout1_pad0_fltail_dfbk";
    row.dtype = "bf16";
    row.dropout = 1;
    row.blockM = 128;
    row.blockQ = 64;

    const auto graph = [](int64_t seqQ, const std::vector<int64_t>& biasDims) {
        Shape shape;
        shape.batch = 2;
        shape.heads = 8;
        shape.kvHeads = 8;
        shape.seqQ = seqQ;
        shape.seqKv = 16;
        return withDropout(withBias(specOf(shape, DataType::BFLOAT16), false, biasDims));
    };
    const std::vector<int64_t> broadcast{2, 8, 1, 16};
    EXPECT_TRUE(serves(graph(100, broadcast), row));
    EXPECT_TRUE(serves(graph(1, broadcast), row));
    EXPECT_TRUE(serves(graph(96, broadcast), row));
    EXPECT_TRUE(serves(graph(64, broadcast), row));
    EXPECT_TRUE(serves(graph(128, broadcast), row));
    EXPECT_TRUE(serves(graph(100, {2, 8, 100, 16}), row));
}

TEST(TestFlydslSdpaBwdMergedGraph, BindsBiasRowBroadcastToken)
{
    constexpr std::string_view TOKEN = "flydsl_sdpa_bwd_merged.bias_row_broadcast";
    const auto plain = graphMatch(baseSpec());
    ASSERT_TRUE(plain.has_value());
    EXPECT_EQ(plain->at(std::string(TOKEN)), BoundTokens::mapped_type{int64_t{0}});

    Shape shape;
    shape.batch = 2;
    shape.heads = 8;
    shape.kvHeads = 8;
    shape.seqQ = 100;
    shape.seqKv = 16;
    const auto denseBias
        = graphMatch(withBias(specOf(shape, DataType::BFLOAT16), false, {2, 8, 100, 16}));
    ASSERT_TRUE(denseBias.has_value());
    EXPECT_EQ(denseBias->at(std::string(TOKEN)), BoundTokens::mapped_type{int64_t{0}});

    const auto rowBroadcast
        = graphMatch(withBias(specOf(shape, DataType::BFLOAT16), false, {2, 8, 1, 16}));
    ASSERT_TRUE(rowBroadcast.has_value());
    EXPECT_EQ(rowBroadcast->at(std::string(TOKEN)), BoundTokens::mapped_type{int64_t{1}});
}

TEST(TestFlydslSdpaBwdMergedGraph, BI8AppliesToABiasGraphNotAPlainOne)
{
    // The same 12-wide rows: only a bias graph needs the staging contract.
    Shape ragged;
    ragged.seqKv = 12;
    EXPECT_FALSE(graphMatch(withBias(specOf(ragged), false)).has_value());
    EXPECT_TRUE(serves(specOf(ragged), plainRow()));
}

TEST(TestFlydslSdpaBwdMergedKernel, ServesAGraphWithDbiasOnlyWithAnObjectThatStoresIt)
{
    auto noStore = biasRow();
    noStore.storeDb = 0;
    const auto withGradient = withBias(baseSpec(), true);
    const auto withoutGradient = withBias(baseSpec(), false);
    EXPECT_TRUE(serves(withGradient, biasRow()));
    EXPECT_FALSE(serves(withGradient, noStore));
    EXPECT_TRUE(serves(withoutGradient, noStore));
}

TEST(TestFlydslSdpaBwdMergedKernel, ServesABroadcastDbiasGraphWithABiasObject)
{
    for(const auto& dims : {std::vector<int64_t>{1, 8, 16, 16},
                            std::vector<int64_t>{2, 1, 16, 16},
                            std::vector<int64_t>{1, 1, 16, 16}})
    {
        EXPECT_TRUE(serves(withBias(baseSpec(), true, dims), biasRow()));
    }
}

TEST(TestFlydslSdpaBwdMergedKernel, DeclinesARecordMissingAField)
{
    const auto spec = baseSpec();
    const GraphFixture fixture(buildSdpaBwdGraph(spec));
    const auto bound = matchesGraph(MERGED, fixture.context());
    ASSERT_TRUE(bound.has_value());
    auto kernel = makeRow(plainRow());
    EXPECT_TRUE(matchesKernel(MERGED, fixture.context(), kernel, *bound));
    kernel.metadata.erase("block_m");
    EXPECT_FALSE(matchesKernel(MERGED, fixture.context(), kernel, *bound));
}

TEST(TestFlydslSdpaBwdMergedKernel, DeclinesALaunchGridPastInt32)
{
    // One block per tile of one row: B * (Hk * Sk + Hq * Sq) = B * 256 blocks at the default
    // shape. A one-thread block keeps the work-item bound out of reach: 2^23 batches make 2^31
    // blocks, past int32 workgroups and under 2^32 work-items.
    RowSpec tiny = plainRow();
    tiny.blockKv = 1;
    tiny.blockM = 1;
    tiny.blockThreads = 1;
    Shape fits;
    fits.batch = int64_t{1} << 20;
    Shape overflows;
    overflows.batch = int64_t{1} << 23;
    EXPECT_TRUE(serves(specOf(fits), tiny));
    EXPECT_FALSE(serves(specOf(overflows), tiny));
    expectBadParam([&] { static_cast<void>(dumpOf(specOf(overflows), tiny)); });
}

TEST(TestFlydslSdpaBwdMergedKernel, DeclinesALaunchPastThirtyTwoBitWorkItems)
{
    // One head and one-row sequences with one-row tiles: two blocks per batch. At 1024
    // threads x holds 2^22 - 1 blocks before it passes 2^32 work-items.
    RowSpec tiny = plainRow();
    tiny.blockKv = 1;
    tiny.blockM = 1;
    tiny.blockThreads = 1024;
    const auto batches = [](int64_t batch) {
        Shape shape;
        shape.batch = batch;
        shape.heads = 1;
        shape.kvHeads = 1;
        shape.seqQ = 1;
        shape.seqKv = 1;
        return specOf(shape);
    };
    EXPECT_TRUE(serves(batches((int64_t{1} << 21) - 1), tiny));
    EXPECT_FALSE(serves(batches(int64_t{1} << 21), tiny));
    expectBadParam([&] { static_cast<void>(dumpOf(batches(int64_t{1} << 21), tiny)); });
}

TEST(TestFlydslSdpaBwdMergedKernel, DeclinesADbiasReducePastTheGridRowLimit)
{
    // A head-broadcast dBias reduces one plane per batch: one grid row each, at most 65535.
    const auto planes = [](int64_t batch) {
        Shape shape;
        shape.batch = batch;
        shape.heads = 2;
        shape.kvHeads = 2;
        return withBias(specOf(shape), true, {batch, 1, 16, 16});
    };
    EXPECT_TRUE(serves(planes(65535), biasRow()));
    EXPECT_FALSE(serves(planes(65536), biasRow()));
    expectBadParam([&] { static_cast<void>(dumpOf(planes(65536), biasRow(), WORKSPACE)); });
}

TEST(TestFlydslSdpaBwdMergedKernel, ScoresAnObjectByItsPriority)
{
    const GraphFixture fixture(buildSdpaBwdGraph(baseSpec()));
    const auto bound = matchesGraph(MERGED, fixture.context());
    ASSERT_TRUE(bound.has_value());
    RowSpec first = plainRow();
    first.priority = 7;
    RowSpec second = plainRow();
    second.priority = 4000;
    EXPECT_EQ(scoreKernel(MERGED, fixture.context(), makeRow(first), *bound), 7.0);
    EXPECT_EQ(scoreKernel(MERGED, fixture.context(), makeRow(second), *bound), 4000.0);
}

TEST(TestFlydslSdpaBwdMergedKernel, PrefersMfma16WaveCountBySeqLen)
{
    auto mfma16Row = [](int64_t nw) {
        RowSpec r = plainRow();
        r.blockThreads = 64 * nw;
        r.blockKv = 16 * nw;
        r.blockM = 16 * nw;
        return makeRow(r);
    };
    const auto scoreAt = [&](int64_t sq, int64_t skv, int64_t nw, const char* arch = "gfx942") {
        Shape shape;
        shape.seqQ = sq;
        shape.seqKv = skv;
        auto props = testDeviceProperties();
        props.gcnArchName = arch;
        const GraphFixture fixture(buildSdpaBwdGraph(specOf(shape)), std::move(props));
        const auto bound = matchesGraph(MERGED, fixture.context());
        EXPECT_TRUE(bound.has_value());
        return scoreKernel(MERGED, fixture.context(), mfma16Row(nw), *bound);
    };
    EXPECT_GT(scoreAt(8, 8, 1), scoreAt(8, 8, 2));
    EXPECT_GT(scoreAt(8, 4096, 1), scoreAt(8, 4096, 4));
    EXPECT_GT(scoreAt(64, 64, 2), scoreAt(64, 64, 4));
    EXPECT_GT(scoreAt(77, 77, 2), scoreAt(77, 77, 4));
    EXPECT_GT(scoreAt(128, 128, 4), scoreAt(128, 128, 2));
    EXPECT_EQ(scoreAt(8, 8, 1, "gfx950"), scoreAt(8, 8, 2, "gfx950"));
}

TEST(TestFlydslSdpaBwdMergedKernel, SlidingWindowClampsEffectiveSeqKvForWaveCount)
{
    auto mfma16Row = [](int64_t nw) {
        RowSpec r = plainRow();
        r.blockThreads = 64 * nw;
        r.blockKv = 16 * nw;
        r.blockM = 16 * nw;
        return makeRow(r);
    };
    const auto scoreWindow = [&](int64_t sq,
                                 int64_t skv,
                                 int64_t nw,
                                 std::optional<int64_t> leftBound,
                                 std::optional<int64_t> rightBound) {
        auto spec = baseSpec();
        spec.seqQ = sq;
        spec.seqKv = skv;
        spec = spec.withEdit([&](SdpaBwdGraph& g) {
            g.attributes.leftBound = leftBound;
            g.attributes.rightBound = rightBound;
        });
        auto props = testDeviceProperties();
        props.gcnArchName = "gfx942";
        const GraphFixture fixture(buildSdpaBwdGraph(spec), std::move(props));
        const auto bound = matchesGraph(MERGED, fixture.context());
        EXPECT_TRUE(bound.has_value());
        return scoreKernel(MERGED, fixture.context(), mfma16Row(nw), *bound);
    };

    // Unwindowed seqQ=64, seqKv=4096 picks 256 threads (nw=4).
    EXPECT_GT(scoreWindow(64, 4096, 4, std::nullopt, std::nullopt),
              scoreWindow(64, 4096, 1, std::nullopt, std::nullopt));
    // A small window clamps effSeqKv to 8 (minSeq <= 16), preferring 64 threads (nw=1).
    EXPECT_GT(scoreWindow(64, 4096, 1, 8, 0), scoreWindow(64, 4096, 4, 8, 0));
    // A window of 64 clamps maxSeq to 64 (<= 77), preferring 128 threads (nw=2).
    EXPECT_GT(scoreWindow(64, 4096, 2, 64, 0), scoreWindow(64, 4096, 4, 64, 0));
}

TEST(TestFlydslSdpaBwdMergedKernel, PrefersGfx950SmallTileAndD80ForTinySeq)
{
    auto nw2Mr16 = [](int64_t tile, int64_t padded) {
        RowSpec r = plainRow(tile);
        r.padded = padded;
        r.blockThreads = 128;
        r.blockKv = 32;
        r.blockM = 64;
        auto k = makeRow(r);
        k.metadata["mfma_rows"] = int64_t{16};
        return k;
    };
    auto nw4Mr32 = [](int64_t tile, int64_t padded) {
        RowSpec r = plainRow(tile);
        r.padded = padded;
        r.blockThreads = 256;
        r.blockKv = 64;
        r.blockM = 128;
        auto k = makeRow(r);
        k.metadata["mfma_rows"] = int64_t{32};
        return k;
    };
    const auto scorePairForDims = [&](int64_t sq,
                                      int64_t skv,
                                      int64_t headDimQk,
                                      int64_t headDimV,
                                      int64_t tile,
                                      int64_t padded) {
        Shape shape;
        shape.seqQ = sq;
        shape.seqKv = skv;
        shape.headDimQk = headDimQk;
        shape.headDimV = headDimV;
        const GraphFixture fixture(buildSdpaBwdGraph(specOf(shape)));
        const auto bound = matchesGraph(MERGED, fixture.context());
        EXPECT_TRUE(bound.has_value());
        return std::pair{
            scoreKernel(MERGED, fixture.context(), nw2Mr16(tile, padded), *bound),
            scoreKernel(MERGED, fixture.context(), nw4Mr32(tile, padded), *bound),
        };
    };
    const auto scorePair = [&](int64_t sq, int64_t skv, int64_t tile, int64_t padded) {
        const int64_t dim = tile == 96 ? 80 : tile;
        return scorePairForDims(sq, skv, dim, dim, tile, padded);
    };
    EXPECT_GT(scorePair(64, 64, 64, 0).first, scorePair(64, 64, 64, 0).second);
    EXPECT_GT(scorePair(128, 128, 64, 0).first, scorePair(128, 128, 64, 0).second);
    EXPECT_GT(scorePair(8, 4096, 32, 0).first, scorePair(8, 4096, 32, 0).second);
    EXPECT_GT(scorePair(1024, 1024, 96, 1).first, scorePair(1024, 1024, 96, 1).second);
    EXPECT_LT(scorePair(1024, 1024, 64, 0).first, scorePair(1024, 1024, 64, 0).second);

    // Exact D=96 at long sequence: 4-wave mr=32 padded=0 (100.0) beats 2-wave mr=16 padded=1 (99.75),
    // while D=80 (padded=1) still prefers 2-wave mr=16 (100.5 > 100.0).
    const auto exact96Nw2 = scorePairForDims(1024, 1024, 96, 96, 96, 1).first;
    const auto exact96Nw4 = scorePairForDims(1024, 1024, 96, 96, 96, 0).second;
    EXPECT_DOUBLE_EQ(exact96Nw2, 99.75);
    EXPECT_DOUBLE_EQ(exact96Nw4, 100.0);
    EXPECT_LT(exact96Nw2, exact96Nw4);
    const auto d80Nw2 = scorePairForDims(1024, 1024, 80, 80, 96, 1).first;
    const auto d80Nw4 = scorePairForDims(1024, 1024, 80, 80, 96, 0).second;
    EXPECT_DOUBLE_EQ(d80Nw2, 100.5);
    EXPECT_DOUBLE_EQ(d80Nw4, 100.0);
    EXPECT_GT(d80Nw2, d80Nw4);
}

// ---------------------------------------------------------------------------
// Workspace
// ---------------------------------------------------------------------------

TEST(TestFlydslSdpaBwdMergedWorkspace, IsEmptyWithoutDropoutOrABroadcastDbias)
{
    EXPECT_EQ(workspaceBytesOf(baseSpec(), plainRow()), 0U);
    EXPECT_EQ(workspaceBytesOf(withCausal(baseSpec()), causalRow()), 0U);
    EXPECT_EQ(workspaceBytesOf(withBias(baseSpec(), false), biasRow()), 0U);
    // A dBias that is not broadcast is written in place.
    EXPECT_EQ(workspaceBytesOf(withBias(baseSpec(), true), biasRow()), 0U);
}

TEST(TestFlydslSdpaBwdMergedWorkspace, HoldsTheSeedAndOffsetUnlessTheyAre64BitDeviceTensors)
{
    EXPECT_EQ(workspaceBytesOf(withDropout(baseSpec(), 0.2F, DataType::INT64, false), dropoutRow()),
              0U);
    EXPECT_EQ(workspaceBytesOf(withDropout(baseSpec(), 0.2F, DataType::INT64, true), dropoutRow()),
              16U);
    EXPECT_EQ(workspaceBytesOf(withDropout(baseSpec(), 0.2F, DataType::INT32, true), dropoutRow()),
              16U);
}

TEST(TestFlydslSdpaBwdMergedWorkspace, HoldsAFullShapeDbiasWhereTheBiasIsBroadcast)
{
    // (B, Hq, Sq, Sk) elements of 2 bytes, whichever axes the bias broadcasts.
    constexpr size_t FULL_BYTES = size_t{2} * 8 * 16 * 16 * 2;
    for(const auto& dims : {std::vector<int64_t>{1, 8, 16, 16},
                            std::vector<int64_t>{2, 1, 16, 16},
                            std::vector<int64_t>{1, 1, 16, 16}})
    {
        EXPECT_EQ(workspaceBytesOf(withBias(baseSpec(), true, dims), biasRow()), FULL_BYTES);
    }
    // A broadcast bias without a gradient needs none.
    EXPECT_EQ(workspaceBytesOf(withBias(baseSpec(), false, {1, 8, 16, 16}), biasRow()), 0U);
}

TEST(TestFlydslSdpaBwdMergedWorkspace, PlacesTheDbiasBufferOnThe256ByteBoundaryAfterTheSeed)
{
    constexpr size_t FULL_BYTES = size_t{2} * 8 * 16 * 16 * 2;
    const auto spec
        = withDropout(withBias(baseSpec(), true, {1, 8, 16, 16}), 0.2F, DataType::INT32, true);
    auto row = biasRow();
    row.dropout = 1;
    EXPECT_EQ(workspaceBytesOf(spec, row), 256 + FULL_BYTES);
}

TEST(TestFlydslSdpaBwdMergedWorkspace, AgreesWithTheOffsetsALaunchUses)
{
    constexpr size_t FULL_BYTES = size_t{2} * 8 * 16 * 16 * 2;
    struct Case
    {
        SdpaBwdSpec spec;
        RowSpec row;
        bool seed;
        bool dbias;
    };
    auto dropoutBias = biasRow();
    dropoutBias.dropout = 1;
    const std::vector<Case> cases{
        {baseSpec(), plainRow(), false, false},
        {withDropout(baseSpec(), 0.2F, DataType::INT64, false), dropoutRow(), false, false},
        {withDropout(baseSpec(), 0.2F, DataType::INT32, true), dropoutRow(), true, false},
        {withDropout(baseSpec(), 0.2F, DataType::INT64, true), dropoutRow(), true, false},
        {withBias(baseSpec(), true, {1, 8, 16, 16}), biasRow(), false, true},
        {withDropout(withBias(baseSpec(), true, {2, 1, 16, 16}), 0.2F, DataType::INT32, true),
         dropoutBias,
         true,
         true}};
    for(const auto& test : cases)
    {
        const auto bytes = workspaceBytesOf(test.spec, test.row);
        const auto dump = dumpOf(test.spec, test.row, WORKSPACE);
        const auto values = decode(dump.kernarg, mergedSlots());
        EXPECT_EQ(dump.workspaceBytes, bytes);
        EXPECT_EQ(dump.seedUploaded, test.seed);
        if(test.seed)
        {
            EXPECT_EQ(values.at("philox_seed_ptr"), WORKSPACE);
            EXPECT_EQ(values.at("philox_offset1"), WORKSPACE + 8);
        }
        const size_t dbiasOffset = test.seed ? 256 : 0;
        if(test.dbias)
        {
            EXPECT_EQ(values.at("DB"), WORKSPACE + dbiasOffset);
            // The region ends exactly where the workspace does.
            EXPECT_EQ(dbiasOffset + FULL_BYTES, bytes);
        }
        else
        {
            EXPECT_EQ(bytes, test.seed ? 16U : 0U);
        }
    }
}

TEST(TestFlydslSdpaBwdMergedWorkspace, IsRequiredByALaunchThatNeedsOne)
{
    const auto spec = withDropout(baseSpec(), 0.2F, DataType::INT32, true);
    expectBadParam([&] { static_cast<void>(dumpOf(spec, dropoutRow(), 0)); });
    EXPECT_NO_THROW(static_cast<void>(dumpOf(spec, dropoutRow(), WORKSPACE)));
}

// ---------------------------------------------------------------------------
// Kernarg dumps: one whole parameter list per signature class
// ---------------------------------------------------------------------------

TEST(TestFlydslSdpaBwdMergedKernarg, Dense)
{
    const auto dump = dumpOf(baseSpec(), plainRow());
    expectKernarg(dump.kernarg, Golden());
    // One block per (batch, key tile, key head) and (batch, query tile, query head): 2 * (8 + 8).
    EXPECT_EQ(dump.grid, (std::array<unsigned int, 3>{32, 1, 1}));
    EXPECT_EQ(dump.block, 256U);
    EXPECT_FALSE(dump.reduces);
    EXPECT_FALSE(dump.seedUploaded);
}

TEST(TestFlydslSdpaBwdMergedKernarg, DenseOfAnotherShapeAndATileWithAPaddedHead)
{
    Shape shape;
    shape.batch = 3;
    shape.heads = 4;
    shape.kvHeads = 2;
    shape.seqQ = 100;
    shape.seqKv = 72;
    shape.headDimQk = 40;
    shape.headDimV = 24;
    RowSpec padded = plainRow(64);
    padded.padded = 1;
    padded.blockKv = 32;
    padded.blockM = 16;
    padded.blockThreads = 512;
    const auto dump = dumpOf(specOf(shape), padded);
    // The padded head sets rt_flags bit 0.
    expectKernarg(dump.kernarg, Golden(shape, 64));
    // 3 * (2 * ceil(72 / 32) + 4 * ceil(100 / 16)) = 3 * (6 + 28).
    EXPECT_EQ(dump.grid[0], 102U);
    EXPECT_EQ(dump.block, 512U);
}

TEST(TestFlydslSdpaBwdMergedKernarg, StatsInTheTokenMajorLayoutPassTheirStrides)
{
    const auto spec = baseSpec().withEdit(
        [](SdpaBwdGraph& g) { g.tensor("stats").strides = {g.seqQ * g.heads, 1, g.heads, 1}; });
    const auto dump = dumpOf(spec, plainRow());
    // No layout bit: the kernel addresses the stats by their strides.
    expectKernarg(dump.kernarg,
                  Golden()
                      .set("stride_stats_batch", int64_t{128})
                      .set("stride_stats_head", int64_t{1})
                      .set("stride_stats_token", int64_t{8}));
}

TEST(TestFlydslSdpaBwdMergedKernarg, PaddedStatsPassTheirActualStrides)
{
    // B = 2, H = 8, Sq = 16 with 8 padding floats behind every head's rows and 3 behind every
    // batch's: the kernel is handed the three element strides as the graph declares them.
    const auto spec = baseSpec().withEdit(
        [](SdpaBwdGraph& g) { g.tensor("stats").strides = {8 * 24 + 3, 24, 1, 1}; });
    const auto dump = dumpOf(spec, plainRow());
    expectKernarg(dump.kernarg,
                  Golden()
                      .set("stride_stats_batch", int64_t{195})
                      .set("stride_stats_head", int64_t{24})
                      .set("stride_stats_token", int64_t{1}));
}

TEST(TestFlydslSdpaBwdMergedKernarg, PaddedVarlenPassesTheLengthTensorsAsTheLengthArrays)
{
    const auto spec = baseSpec().withEdit([](SdpaBwdGraph& g) { addSeqLens(g); });
    const auto dump = dumpOf(spec, plainRow());
    // INDIVIDUAL lengths with the position implied, on both sides: 0x04 in bytes 0 and 1.
    // Nothing is packed: num_seqlens stays 0 and the batch size is the batch.
    expectKernarg(dump.kernarg,
                  Golden()
                      .set("seqinfo_q0", ptrOf(sdpa_bwd_uid::SEQ_LEN_Q))
                      .set("seqinfo_k0", ptrOf(sdpa_bwd_uid::SEQ_LEN_KV))
                      .set("varlen_bits", int32_t{0x0404}));
}

TEST(TestFlydslSdpaBwdMergedKernarg, EveryRaggedTensorPassesItsOffsetArrayAndMultiplier)
{
    const auto spec = raggedOf(baseSpec(), {"q", "k", "v", "o", "do", "dq", "dk", "dv"}, 8);
    const auto dump = dumpOf(spec, plainRow());
    const auto values = decode(dump.kernarg, mergedSlots());
    namespace uid = sdpa_bwd_uid;
    // Q and K reuse the position arrays as their offsets; both sides are array-positioned.
    EXPECT_EQ(values.at("seqinfo_q0"), ptrOf(uid::SEQ_LEN_Q));
    EXPECT_EQ(values.at("seqinfo_k0"), ptrOf(uid::SEQ_LEN_KV));
    EXPECT_EQ(values.at("seqinfo_q1"), ptrOf(uid::RAGGED_OFFSET_Q));
    EXPECT_EQ(values.at("seqinfo_k1"), ptrOf(uid::RAGGED_OFFSET_K));
    EXPECT_EQ(values.at("varlen_bits"), 0x1515U);
    EXPECT_EQ(values.at("mul_Q"), 8U);
    EXPECT_EQ(values.at("mul_K"), 8U);
    const std::array<std::pair<const char*, int64_t>, 6> offsets{{{"V", uid::RAGGED_OFFSET_V},
                                                                  {"O", uid::RAGGED_OFFSET_O},
                                                                  {"DO", uid::RAGGED_OFFSET_DO},
                                                                  {"DQ", uid::RAGGED_OFFSET_DQ},
                                                                  {"DK", uid::RAGGED_OFFSET_DK},
                                                                  {"DV", uid::RAGGED_OFFSET_DV}}};
    for(const auto& [tensor, id] : offsets)
    {
        SCOPED_TRACE(tensor);
        EXPECT_EQ(values.at(std::string("off_") + tensor), ptrOf(id));
        EXPECT_EQ(values.at(std::string("mul_") + tensor), 8U);
    }
    // The stats' offset is in the stats' own units; its batch stride is unread (0).
    EXPECT_EQ(values.at("off_Stats"), ptrOf(uid::RAGGED_OFFSET_STATS));
    EXPECT_EQ(values.at("mul_Stats"), 1U);
    EXPECT_EQ(values.at("stride_stats_batch"), 0U);
    EXPECT_EQ(values.at("stride_stats_head"), 32U);
    EXPECT_EQ(values.at("stride_stats_token"), 1U);
    for(const char* tensor : {"q", "k", "v", "o", "do", "dk", "dv", "dq"})
    {
        EXPECT_EQ(values.at(std::string("stride_") + tensor + "_batch"), 0U) << tensor;
    }
    // Every output is ragged: nothing past a length is ours to zero.
    EXPECT_FALSE(dump.tailzero);
}

TEST(TestFlydslSdpaBwdMergedKernarg, DenseTensorsBesideRaggedOnesPassNullOffsetsAndMultiplierZero)
{
    // Q, O, dO and dQ ragged; K, V, dK and dV dense, with the K side length-only.
    const auto spec = raggedOf(baseSpec(), {"q", "o", "do", "dq"});
    const auto values = decode(dumpOf(spec, plainRow()).kernarg, mergedSlots());
    namespace uid = sdpa_bwd_uid;
    EXPECT_EQ(values.at("varlen_bits"), 0x0415U);
    EXPECT_EQ(values.at("seqinfo_q1"), ptrOf(uid::RAGGED_OFFSET_Q));
    EXPECT_EQ(values.at("seqinfo_k1"), 0U);
    EXPECT_EQ(values.at("mul_Q"), 1U);
    EXPECT_EQ(values.at("mul_K"), 0U);
    EXPECT_EQ(values.at("off_V"), 0U);
    EXPECT_EQ(values.at("mul_V"), 0U);
    EXPECT_EQ(values.at("off_DK"), 0U);
    EXPECT_EQ(values.at("mul_DK"), 0U);
    EXPECT_EQ(values.at("off_DV"), 0U);
    EXPECT_EQ(values.at("off_DQ"), ptrOf(uid::RAGGED_OFFSET_DQ));
    // A dense tensor keeps its batch stride; a ragged one does not read it.
    EXPECT_EQ(values.at("stride_k_batch"), 8192U);
    EXPECT_EQ(values.at("stride_q_batch"), 0U);
}

TEST(TestFlydslSdpaBwdMergedKernarg, AKeyOnlyRaggedGraphKeepsTheQuerySideDense)
{
    const auto values = decode(
        dumpOf(raggedOf(baseSpec(), {"k", "v", "dk", "dv"}), plainRow()).kernarg, mergedSlots());
    EXPECT_EQ(values.at("varlen_bits"), 0x1504U);
    EXPECT_EQ(values.at("seqinfo_q1"), 0U);
    EXPECT_EQ(values.at("off_Stats"), 0U);
    EXPECT_EQ(values.at("mul_Stats"), 0U);
    EXPECT_EQ(values.at("stride_stats_batch"), 128U);
    EXPECT_EQ(values.at("stride_stats_head"), 16U);
    EXPECT_EQ(values.at("stride_stats_token"), 1U);
}

TEST(TestFlydslSdpaBwdMergedKernarg, TailZeroFollowsAPaddedGraphWithDenseGradients)
{
    const auto padded = baseSpec().withEdit([](SdpaBwdGraph& g) { addSeqLens(g); });
    const auto dump = dumpOf(padded, plainRow());
    ASSERT_TRUE(dump.tailzero);
    EXPECT_EQ(dump.tailzeroBlock, 256U);
    // One 8-element vector per thread: 16 rows of 8 vectors is 128 items, one block of 256;
    // the planes are 2 batches of 8 + 8 + 8 heads.
    EXPECT_EQ(dump.tailzeroGrid, (std::array<unsigned int, 3>{1, 48, 1}));
    ASSERT_EQ(dump.tailzeroKernarg.size(), 148U);
    namespace uid = sdpa_bwd_uid;
    const auto values = decode(dump.tailzeroKernarg, tailzeroSlots());
    EXPECT_EQ(values.at("DQ"), ptrOf(uid::DQ));
    EXPECT_EQ(values.at("DK"), ptrOf(uid::DK));
    EXPECT_EQ(values.at("DV"), ptrOf(uid::DV));
    EXPECT_EQ(values.at("seq_len_q"), ptrOf(uid::SEQ_LEN_Q));
    EXPECT_EQ(values.at("seq_len_kv"), ptrOf(uid::SEQ_LEN_KV));
    EXPECT_EQ(values.at("B"), 2U);
    EXPECT_EQ(values.at("Hq"), 8U);
    EXPECT_EQ(values.at("Hkv"), 8U);
    EXPECT_EQ(values.at("Sq"), 16U);
    EXPECT_EQ(values.at("Skv"), 16U);
    EXPECT_EQ(values.at("Dqk"), 64U);
    EXPECT_EQ(values.at("Dv"), 64U);
    EXPECT_EQ(values.at("stride_dq_batch"), 8192U);
    EXPECT_EQ(values.at("stride_dq_head"), 1024U);
    EXPECT_EQ(values.at("stride_dq_seq"), 64U);
    EXPECT_EQ(values.at("stride_dv_head"), 1024U);
    EXPECT_EQ(values.at("mask"), 7U);
    // No workspace is touched: the launch is the kernel's own, plus the zeroing.
    EXPECT_FALSE(dump.reduces);
}

TEST(TestFlydslSdpaBwdMergedKernarg, TailZeroMaskNamesTheDenseOutputsOnly)
{
    const auto maskOf = [](const std::vector<std::string>& ragged) {
        const auto dump = dumpOf(raggedOf(baseSpec(), ragged), plainRow());
        return dump.tailzero ? decode(dump.tailzeroKernarg, tailzeroSlots()).at("mask") : 0U;
    };
    // Dense dQ beside ragged dK and dV: bit 0 only.
    EXPECT_EQ(maskOf({"dk", "dv"}), 1U);
    EXPECT_EQ(maskOf({"dq", "dv"}), 2U);
    EXPECT_EQ(maskOf({"dq", "dk"}), 4U);
    EXPECT_EQ(maskOf({"q", "dq"}), 6U);
    // Every output ragged: no launch.
    EXPECT_EQ(maskOf({"dq", "dk", "dv"}), 0U);
    // Without padding_mask there is no padded row.
    EXPECT_FALSE(dumpOf(baseSpec(), plainRow()).tailzero);
}

TEST(TestFlydslSdpaBwdMergedKernarg, Dropout)
{
    const auto spec = withDropout(baseSpec(), 0.2F, DataType::INT64, false);
    const auto dump = dumpOf(spec, dropoutRow());
    expectKernarg(dump.kernarg,
                  Golden()
                      .set("philox_seed_ptr", ptrOf(sdpa_bwd_uid::SEED))
                      .set("philox_offset1", ptrOf(sdpa_bwd_uid::OFFSET))
                      .set("idropout_p", int32_t{-1288490240})
                      .set("dropout_scale", 1.25F)
                      .set("rt_flags", int32_t{2}));
    EXPECT_FALSE(dump.seedUploaded);
}

TEST(TestFlydslSdpaBwdMergedKernarg, DropoutWithAPaddedHeadSetsBothRuntimeFlags)
{
    Shape shape;
    shape.headDimQk = 40;
    shape.headDimV = 40;
    RowSpec row = dropoutRow(64);
    row.padded = 1;
    const auto dump = dumpOf(withDropout(specOf(shape), 0.2F), row);
    EXPECT_EQ(decode(dump.kernarg, mergedSlots()).at("rt_flags"), 3U);
}

// The flag is set when either head dim is below the tile, not only when both are.
TEST(TestFlydslSdpaBwdMergedKernarg, OneHeadDimBelowTheTileSetsThePaddedFlag)
{
    RowSpec padded = plainRow(64);
    padded.padded = 1;
    for(const auto& [qk, v] : {std::pair<int64_t, int64_t>{64, 40}, {40, 64}})
    {
        SCOPED_TRACE(std::to_string(qk) + "x" + std::to_string(v));
        Shape shape;
        shape.headDimQk = qk;
        shape.headDimV = v;
        const auto dump = dumpOf(specOf(shape), padded);
        EXPECT_EQ(decode(dump.kernarg, mergedSlots()).at("rt_flags"), 1U);
    }
}

TEST(TestFlydslSdpaBwdMergedKernarg, ScaleValue)
{
    const auto spec
        = baseSpec().withEdit([](SdpaBwdGraph& g) { g.attributes.attnScaleValue = 0.125F; });
    const auto dump = dumpOf(spec, plainRow());
    expectKernarg(dump.kernarg, Golden().set("sm_scale", 0.125F));
}

TEST(TestFlydslSdpaBwdMergedKernarg, ScaleTensorBakedAndSuppliedAtExecute)
{
    const auto baked = baseSpec().withEdit([](SdpaBwdGraph& g) { addScaleTensor(g, 0.5F); });
    expectKernarg(dumpOf(baked, plainRow()).kernarg, Golden().set("sm_scale", 0.5F));

    const auto runtime
        = baseSpec().withEdit([](SdpaBwdGraph& g) { addScaleTensor(g, std::nullopt); });
    float hostScale = -0.75F;
    expectKernarg(dumpOf(runtime, plainRow(), 0, &hostScale).kernarg,
                  Golden().set("sm_scale", -0.75F));
    // The value is read at each launch, so another one is another launch.
    hostScale = 3.0F;
    expectKernarg(dumpOf(runtime, plainRow(), 0, &hostScale).kernarg,
                  Golden().set("sm_scale", 3.0F));
}

TEST(TestFlydslSdpaBwdMergedKernarg, ARuntimeScaleIsCheckedAtLaunch)
{
    const auto runtime
        = baseSpec().withEdit([](SdpaBwdGraph& g) { addScaleTensor(g, std::nullopt); });
    for(const float good : {0.0F, -1.2F, 1048576.0F, -1048576.0F})
    {
        float scale = good;
        EXPECT_NO_THROW(static_cast<void>(dumpOf(runtime, plainRow(), 0, &scale))) << good;
    }
    for(const float bad : {1048577.0F,
                           -2097152.0F,
                           std::numeric_limits<float>::infinity(),
                           std::numeric_limits<float>::quiet_NaN()})
    {
        float scale = bad;
        expectBadParam([&] { static_cast<void>(dumpOf(runtime, plainRow(), 0, &scale)); });
    }
}

TEST(TestFlydslSdpaBwdMergedKernarg, MaskSentinelsForPlainCausalAtEitherAlignment)
{
    const auto topLeft = dumpOf(withCausal(baseSpec()), causalRow());
    expectKernarg(topLeft.kernarg,
                  Golden()
                      .set("window_left", int32_t{-2147483647})
                      .set("window_right", int32_t{-2147483647}));

    const auto bottomRight
        = baseSpec().withEdit([](SdpaBwdGraph& g) { g.attributes.causalMaskBottomRight = true; });
    expectKernarg(dumpOf(bottomRight, causalRow()).kernarg,
                  Golden()
                      .set("window_left", int32_t{-2147483646})
                      .set("window_right", int32_t{-2147483646}));

    // Rectangular, so the sentinel is not the literal offset the kernel would otherwise read.
    Shape rect;
    rect.seqQ = 12;
    const auto rectangular
        = specOf(rect).withEdit([](SdpaBwdGraph& g) { g.attributes.causalMaskBottomRight = true; });
    expectKernarg(dumpOf(rectangular, causalRow()).kernarg,
                  Golden(rect)
                      .set("window_left", int32_t{-2147483646})
                      .set("window_right", int32_t{-2147483646}));
}

/// A masked graph and the window literals the kernel is handed for it.
struct WindowCase
{
    const char* name;
    int64_t seqQ;
    int64_t seqKv;
    bool bottomRight;
    std::optional<int64_t> leftBound;
    std::optional<int64_t> rightBound;
    int32_t expectedLeft;
    int32_t expectedRight;
};

TEST(TestFlydslSdpaBwdMergedKernarg, WindowLiteralsInTheKernelsConvention)
{
    // cuDNN keeps key j for row i when i + offset - left < j <= i + offset + right; the
    // kernel keeps i - window_left <= j <= i + window_right, so window_left = left - 1 - offset
    // and window_right = right + offset, each clamped to the extent it can reach.
    const std::vector<WindowCase> cases{
        {"LeftBoundOnly", 16, 16, false, 4, std::nullopt, 3, 16},
        {"BottomRightWithABoundBelowAndTheDiagonalAbove", 12, 16, true, 3, 0, -2, 4},
        {"RightBoundPastTheKeysClampsToTheKeyLength", 16, 16, false, std::nullopt, 100, 16, 16},
        {"LeftBoundPastTheQueriesClampsToTheQueryLength", 16, 16, false, 1000, 2, 16, 2},
        {"BottomRightWithBothBounds", 16, 24, true, 5, 3, -4, 11},
        {"MoreQueriesThanKeys", 24, 16, true, 4, 2, 11, -6}};
    for(const auto& test : cases)
    {
        SCOPED_TRACE(test.name);
        Shape shape;
        shape.seqQ = test.seqQ;
        shape.seqKv = test.seqKv;
        const auto spec = specOf(shape).withEdit([&test](SdpaBwdGraph& g) {
            g.attributes.leftBound = test.leftBound;
            g.attributes.rightBound = test.rightBound;
            if(test.bottomRight)
            {
                g.attributes.diagonalAlignment = data_objects::DiagonalAlignment::BOTTOM_RIGHT;
            }
        });
        const auto dump = dumpOf(spec, causalRow());
        expectKernarg(dump.kernarg,
                      Golden(shape)
                          .set("window_left", test.expectedLeft)
                          .set("window_right", test.expectedRight));
    }
}

TEST(TestFlydslSdpaBwdMergedKernarg, ABiasWithoutDbiasIsReadAndNeverStored)
{
    const auto dump = dumpOf(withBias(baseSpec(), false), biasRow());
    // B is the bias with its strides; DB stays O over zero strides, which suppresses the stores.
    expectKernarg(dump.kernarg,
                  Golden().set("B", ptrOf(sdpa_bwd_uid::BIAS)).strides("b", 2048, 256, 16));
    EXPECT_FALSE(dump.reduces);
}

TEST(TestFlydslSdpaBwdMergedKernarg, ADbiasThatIsNotBroadcastIsWrittenInPlace)
{
    const auto dump = dumpOf(withBias(baseSpec(), true), biasRow());
    expectKernarg(dump.kernarg,
                  Golden()
                      .set("B", ptrOf(sdpa_bwd_uid::BIAS))
                      .set("DB", ptrOf(sdpa_bwd_uid::DBIAS))
                      .strides("b", 2048, 256, 16)
                      .strides("db", 2048, 256, 16));
    EXPECT_FALSE(dump.reduces);
    EXPECT_EQ(dump.workspaceBytes, 0U);
}

TEST(TestFlydslSdpaBwdMergedKernarg, ADbiasOverUnitAxesKeepsAStrideSoTheKernelStoresIt)
{
    // The kernel suppresses dB for an all-zero stride triple, and every axis here has one element.
    Shape unit;
    unit.batch = 1;
    unit.heads = 1;
    unit.kvHeads = 1;
    unit.seqQ = 1;
    unit.seqKv = 16;
    const auto dump = dumpOf(withBias(specOf(unit), true), biasRow());
    const auto values = decode(dump.kernarg, mergedSlots());
    EXPECT_EQ(values.at("DB"), ptrOf(sdpa_bwd_uid::DBIAS));
    EXPECT_EQ(values.at("stride_db_batch"), 0U);
    EXPECT_EQ(values.at("stride_db_head"), 0U);
    EXPECT_EQ(values.at("stride_db_seq_q"), 16U);
}

TEST(TestFlydslSdpaBwdMergedKernarg, ASingleRowQueryKeepsARowPitch)
{
    // Sq = 1: the matcher records 0 for the sequence stride of Q, O, dO and dQ; the kernels need
    // the row pitch to bound their padding rows.
    Shape shape;
    shape.seqQ = 1;
    expectKernarg(dumpOf(specOf(shape), plainRow()).kernarg, Golden(shape));
}

TEST(TestFlydslSdpaBwdMergedKernarg, ASingleRowQueryPassesANonZeroStatsSequenceStride)
{
    // A zero stride makes the kernels' LSE span rows * stride_seq empty: every LSE reads as 0.
    Shape shape;
    shape.seqQ = 1;
    const auto values = decode(dumpOf(specOf(shape), plainRow()).kernarg, mergedSlots());
    EXPECT_EQ(values.at("stride_stats_token"), 1U);
    EXPECT_EQ(values.at("stride_stats_head"), 1U);
}

TEST(TestFlydslSdpaBwdMergedKernarg, ASingleRowKeyKeepsARowPitch)
{
    Shape shape;
    shape.seqKv = 1;
    expectKernarg(dumpOf(specOf(shape), plainRow()).kernarg, Golden(shape));
}

TEST(TestFlydslSdpaBwdMergedKernarg, ARowPitchFollowsEachOperandsOwnHeadDim)
{
    Shape shape;
    shape.seqQ = 1;
    shape.seqKv = 1;
    shape.headDimQk = 24;
    shape.headDimV = 16;
    RowSpec row = plainRow(32);
    row.padded = 1;
    const auto values = decode(dumpOf(specOf(shape), row).kernarg, mergedSlots());
    for(const char* tensor : {"q", "k", "dk", "dq"})
    {
        EXPECT_EQ(values.at(std::string("stride_") + tensor + "_seq"), 24U) << tensor;
    }
    for(const char* tensor : {"v", "o", "do", "dv"})
    {
        EXPECT_EQ(values.at(std::string("stride_") + tensor + "_seq"), 16U) << tensor;
    }
}

TEST(TestFlydslSdpaBwdMergedKernarg, ADbiasOverASingleRowQueryKeepsARowPitchWithBatchAndHeads)
{
    // Sq = 1 with B = 2: the batch and head strides are non-zero, the row stride is not.
    Shape shape;
    shape.seqQ = 1;
    const auto dump = dumpOf(withBias(specOf(shape), true), biasRow());
    const auto values = decode(dump.kernarg, mergedSlots());
    EXPECT_EQ(values.at("DB"), ptrOf(sdpa_bwd_uid::DBIAS));
    EXPECT_EQ(values.at("stride_db_batch"), 128U);
    EXPECT_EQ(values.at("stride_db_head"), 16U);
    EXPECT_EQ(values.at("stride_db_seq_q"), 16U);
}

// ---------------------------------------------------------------------------
// The dBias reduce launch
// ---------------------------------------------------------------------------

TEST(TestFlydslSdpaBwdMergedReduce, SumsOverABatchBroadcastBias)
{
    const auto dump = dumpOf(withBias(baseSpec(), true, {1, 8, 16, 16}), biasRow(), WORKSPACE);
    expectKernarg(dump.kernarg,
                  Golden()
                      .set("B", ptrOf(sdpa_bwd_uid::BIAS))
                      .set("DB", WORKSPACE)
                      .strides("b", 0, 256, 16)
                      .strides("db", 2048, 256, 16));
    ASSERT_TRUE(dump.reduces);
    EXPECT_EQ(dump.reduceSymbol, REDUCE_SYMBOL);
    expectReduceKernarg(
        dump.reduceKernarg,
        {WORKSPACE, ptrOf(sdpa_bwd_uid::DBIAS), 2, 8, 16, 16, 1, 0, {2048, 256, 16}, {0, 256, 16}});
    // ceil(16 * ceil(16 / 8) / 256) blocks per plane, one plane per kept (batch, head).
    EXPECT_EQ(dump.reduceGrid, (std::array<unsigned int, 3>{1, 8, 1}));
    EXPECT_EQ(dump.reduceBlock, 256U);
    EXPECT_EQ(dump.workspaceBytes, 8192U);
}

TEST(TestFlydslSdpaBwdMergedReduce, SumsOverAHeadBroadcastBias)
{
    const auto dump = dumpOf(withBias(baseSpec(), true, {2, 1, 16, 16}), biasRow(), WORKSPACE);
    ASSERT_TRUE(dump.reduces);
    expectReduceKernarg(
        dump.reduceKernarg,
        {WORKSPACE, ptrOf(sdpa_bwd_uid::DBIAS), 2, 8, 16, 16, 0, 1, {2048, 256, 16}, {256, 0, 16}});
    EXPECT_EQ(dump.reduceGrid, (std::array<unsigned int, 3>{1, 2, 1}));
}

TEST(TestFlydslSdpaBwdMergedReduce, SumsOverABiasBroadcastOverBothAxes)
{
    const auto dump = dumpOf(withBias(baseSpec(), true, {1, 1, 16, 16}), biasRow(), WORKSPACE);
    ASSERT_TRUE(dump.reduces);
    expectReduceKernarg(
        dump.reduceKernarg,
        {WORKSPACE, ptrOf(sdpa_bwd_uid::DBIAS), 2, 8, 16, 16, 1, 1, {2048, 256, 16}, {0, 0, 16}});
    EXPECT_EQ(dump.reduceGrid, (std::array<unsigned int, 3>{1, 1, 1}));
}

TEST(TestFlydslSdpaBwdMergedReduce, CoversEveryVectorOfEveryRowOfALongerPlane)
{
    Shape tall;
    tall.seqQ = 64;
    tall.seqKv = 100;
    // Rows of 104 elements, so every bias object can stage the bias.
    const auto spec = specOf(tall).withEdit([](SdpaBwdGraph& g) {
        addBias(g, {1, 8, 64, 100}).strides = {int64_t{8} * 64 * 104, int64_t{64} * 104, 104, 1};
        addDbias(g);
    });
    ASSERT_TRUE(serves(spec, biasRow()));
    const auto dump = dumpOf(spec, biasRow(), WORKSPACE);
    ASSERT_TRUE(dump.reduces);
    // 64 rows of ceil(100 / 8) = 13 vectors, 256 to a block; the workspace rows are 100 wide.
    EXPECT_EQ(dump.reduceGrid, (std::array<unsigned int, 3>{4, 8, 1}));
    const auto values = decode(dump.reduceKernarg, reduceSlots());
    EXPECT_EQ(values.at("stride_ws_seq"), 100U);
    EXPECT_EQ(values.at("stride_ws_head"), 6400U);
    EXPECT_EQ(values.at("stride_ws_batch"), 51200U);
    EXPECT_EQ(dump.workspaceBytes, size_t{2} * 8 * 64 * 100 * 2);
}

TEST(TestFlydslSdpaBwdMergedReduce, ReadsTheReduceSymbolOnlyForABroadcastDbias)
{
    auto unnamed = biasRow();
    unnamed.reduceSymbol = "";
    // Not broadcast: the object may name no reduce kernel.
    EXPECT_NO_THROW(static_cast<void>(dumpOf(withBias(baseSpec(), true), unnamed)));
    EXPECT_NO_THROW(
        static_cast<void>(dumpOf(withBias(baseSpec(), false, {1, 8, 16, 16}), unnamed)));

    // Broadcast: the symbol is the record's.
    auto renamed = biasRow();
    renamed.reduceSymbol = "another_reduce_symbol";
    const auto spec = withBias(baseSpec(), true, {1, 8, 16, 16});
    EXPECT_EQ(dumpOf(spec, biasRow(), WORKSPACE).reduceSymbol, REDUCE_SYMBOL);
    EXPECT_EQ(dumpOf(spec, renamed, WORKSPACE).reduceSymbol, "another_reduce_symbol");
}

TEST(TestFlydslSdpaBwdMergedReduce, RefusesABroadcastDbiasOnAnObjectWithoutAReduceSymbol)
{
    auto unnamed = biasRow();
    unnamed.reduceSymbol = "";
    const auto absent = biasRow();
    const auto spec = withBias(baseSpec(), true, {1, 8, 16, 16});
    expectBadParam([&] { static_cast<void>(dumpOf(spec, unnamed, WORKSPACE)); });

    auto absentRecord = makeRow(absent);
    absentRecord.metadata.erase("reduce_symbol");
    const GraphFixture fixture(buildSdpaBwdGraph(spec));
    expectBadParam([&] {
        static_cast<void>(describeFlydslSdpaBwdMergedLaunchForTesting(
            fixture.context(), absentRecord, buffersFor(), asPointer(WORKSPACE)));
    });
    // prepare() resolves the symbol before it loads any code, so the refusal needs no archive.
    const auto bound = matchesGraph(MERGED, fixture.context());
    ASSERT_TRUE(bound.has_value());
    expectBadParam([&] {
        static_cast<void>(
            dispatchHandler(MERGED).prepare(fixture.context(), *bound, makeRow(unnamed)));
    });
}

// The dBias reduce is a launch of the row's `sources`, whose entry names the row's own object
// and the reduce symbol. The refusals below are raised by prepare() on the host before any code
// object loads, so they need no archive.

/// The argument list a kpack entry records for @p slots: kind and size per argument.
std::vector<KernelArgument> recordedSignature(const std::vector<Slot>& slots)
{
    std::vector<KernelArgument> signature;
    uint32_t offset = 0;
    for(const auto& slot : slots)
    {
        const auto size = static_cast<uint32_t>(slotBytes(slot.kind));
        offset = (offset + size - 1) / size * size;
        signature.push_back(
            {slot.kind == 'p' ? "global_buffer" : "by_value", size, offset, slot.name});
        offset += size;
    }
    return signature;
}

const char* const REDUCE_ENTRY_SYMBOL = "reduce_entry_symbol";

/// A merged row of @p row whose launches are the `sources` entries "merged" and, with
/// @p reduce, "dbias_reduce", in an archive that does not exist.
KernelDefinition sourcesRow(const RowSpec& row,
                            std::optional<std::vector<KernelArgument>> reduce
                            = recordedSignature(reduceSlots()))
{
    auto kernel = makeRow(row);
    kernel.originDirectory = emptyDescriptorTree();
    kernel.treeRoot = emptyDescriptorTree();
    KernelSource merged;
    merged.kind = KernelSourceKind::KPACK;
    merged.library = "there-is-no-archive-here.kpack";
    merged.tocKey = "toc#0";
    merged.symbol = "merged_entry_symbol";
    merged.signature = recordedSignature(mergedSlots());
    kernel.sources = {{"merged", merged}};
    if(reduce.has_value())
    {
        KernelSource reduceSource = merged;
        reduceSource.symbol = REDUCE_ENTRY_SYMBOL;
        reduceSource.signature = std::move(*reduce);
        kernel.sources["dbias_reduce"] = std::move(reduceSource);
    }
    return kernel;
}

/// What @p pack's prepare() throws for @p kernel on the graph of @p spec; empty when it throws
/// nothing, which no case expects (no archive exists).
std::string
    prepareFailure(const PackSymbols& pack, const SdpaBwdSpec& spec, const KernelDefinition& kernel)
{
    const GraphFixture fixture(buildSdpaBwdGraph(spec));
    const auto bound = matchesGraph(pack, fixture.context());
    EXPECT_TRUE(bound.has_value());
    if(!bound.has_value())
    {
        return {};
    }
    try
    {
        dispatchHandler(pack).prepare(fixture.context(), *bound, kernel);
    }
    catch(const std::exception& error)
    {
        return error.what();
    }
    return {};
}

bool contains(const std::string& text, const std::string& part)
{
    return text.find(part) != std::string::npos;
}

TEST(TestFlydslSdpaBwdMergedReduce, TheReduceLaunchIsTheDbiasReduceEntryOfTheRowsSources)
{
    const auto broadcast = withBias(baseSpec(), true, {1, 8, 16, 16});

    // A broadcast dBias needs the entry: a row without it is refused...
    const auto missing
        = prepareFailure(MERGED_REDUCE, broadcast, sourcesRow(biasRow(), std::nullopt));
    EXPECT_TRUE(contains(missing, "no launch 'dbias_reduce'")) << missing;

    // ...and the entry is the one consumed: its argument list is checked against the pack's
    // and its symbol, not the row's `reduce_symbol`, is the one named.
    auto dropped = recordedSignature(reduceSlots());
    dropped.pop_back();
    const auto refused = prepareFailure(MERGED_REDUCE, broadcast, sourcesRow(biasRow(), dropped));
    EXPECT_TRUE(contains(refused, "is packaged with arguments")) << refused;
    EXPECT_TRUE(contains(refused, REDUCE_ENTRY_SYMBOL)) << refused;
    EXPECT_FALSE(contains(refused, REDUCE_SYMBOL)) << refused;

    // Without a broadcast dBias the entry is neither required nor looked at.
    for(const auto& spec : {withBias(baseSpec(), true), baseSpec()})
    {
        for(const auto& kernel :
            {sourcesRow(biasRow(), std::nullopt), sourcesRow(biasRow(), dropped)})
        {
            const auto failure = prepareFailure(MERGED_REDUCE, spec, kernel);
            EXPECT_FALSE(contains(failure, "no launch")) << failure;
            EXPECT_FALSE(contains(failure, "is packaged with arguments")) << failure;
            EXPECT_FALSE(failure.empty());
        }
    }
}

TEST(TestFlydslSdpaBwdMergedReduce, ThePlainDispatchRefusesARowThatNamesAReduceKernel)
{
    const auto broadcast = withBias(baseSpec(), true, {1, 8, 16, 16});
    const auto failure = prepareFailure(MERGED, broadcast, sourcesRow(biasRow()));
    EXPECT_TRUE(contains(failure, "merged_reduce handler")) << failure;
}

// prepare() re-matches the graph under the merged engine's own options (the matcher's defaults,
// no fp32): a graph the split engine's options accept and the merged engine declined is refused
// as no longer matching, not planned.
TEST(TestFlydslSdpaBwdMergedPrepare, RefusesAGraphTheMergedMatchOptionsDecline)
{
    const GraphFixture accepted(buildSdpaBwdGraph(baseSpec()));
    const auto bound = matchesGraph(MERGED, accepted.context());
    ASSERT_TRUE(bound.has_value());

    const auto fp32 = specOf({}, DataType::FLOAT);
    ASSERT_FALSE(graphMatch(fp32).has_value());
    ASSERT_TRUE(std::holds_alternative<SdpaBwdProblem>(
        matchSdpaBwdSpec(fp32, flydsl_sdpa_bwd::SPLIT_MATCH_OPTIONS)));

    const GraphFixture declined(buildSdpaBwdGraph(fp32));
    std::string failure;
    try
    {
        static_cast<void>(
            dispatchHandler(MERGED).prepare(declined.context(), *bound, makeRow(plainRow())));
    }
    catch(const hipdnn_plugin_sdk::HipdnnPluginException& error)
    {
        EXPECT_EQ(error.getStatus(), HIPDNN_PLUGIN_STATUS_BAD_PARAM) << error.what();
        failure = error.what();
    }
    EXPECT_TRUE(contains(failure, "no longer matches")) << failure;
}

// ---------------------------------------------------------------------------
// Seed and offset
// ---------------------------------------------------------------------------

TEST(TestFlydslSdpaBwdMergedSeed, A64BitDeviceTensorIsReadInPlace)
{
    const auto spec = withDropout(baseSpec(), 0.2F, DataType::INT64, false);
    const auto dump = dumpOf(spec, dropoutRow());
    const auto values = decode(dump.kernarg, mergedSlots());
    EXPECT_EQ(values.at("philox_seed_ptr"), ptrOf(sdpa_bwd_uid::SEED));
    EXPECT_EQ(values.at("philox_offset1"), ptrOf(sdpa_bwd_uid::OFFSET));
    EXPECT_EQ(values.at("philox_offset2"), 0U);
    EXPECT_FALSE(dump.seedUploaded);
}

TEST(TestFlydslSdpaBwdMergedSeed, ARankOneSeedAndOffsetAreReadAsTheRankFourOnesAre)
{
    // The frontend's constant form has dims [1].
    const auto rankOne = [](const SdpaBwdSpec& spec) {
        return spec.withEdit([](SdpaBwdGraph& g) {
            for(const char* name : {"seed", "offset"})
            {
                g.tensor(name).dims = {1};
                g.tensor(name).strides = {1};
            }
        });
    };
    for(const auto& spec : {withDropout(baseSpec(), 0.2F, DataType::INT64, true),
                            withDropout(baseSpec(), 0.2F, DataType::INT32, true),
                            withDropout(baseSpec(), 0.2F, DataType::INT64, false)})
    {
        const auto expected = dumpOf(spec, dropoutRow(), WORKSPACE);
        const auto actual = dumpOf(rankOne(spec), dropoutRow(), WORKSPACE);
        EXPECT_EQ(actual.kernarg, expected.kernarg);
        EXPECT_EQ(actual.seedUploaded, expected.seedUploaded);
        EXPECT_EQ(actual.seedWords, expected.seedWords);
    }
    const auto uploaded = dumpOf(
        rankOne(withDropout(baseSpec(), 0.2F, DataType::INT64, true)), dropoutRow(), WORKSPACE);
    EXPECT_EQ(uploaded.seedWords, (std::vector<uint32_t>{7, 0, 7, 0}));
}

TEST(TestFlydslSdpaBwdMergedSeed, APassByValueSeedIsWrittenAsFourWords)
{
    const auto bakedWords = [](DataType type, SdpaBwdTensorValue seed, SdpaBwdTensorValue offset) {
        const auto spec = withDropout(baseSpec(), 0.2F, type, true).withEdit([=](SdpaBwdGraph& g) {
            g.tensor("seed").value = seed;
            g.tensor("offset").value = offset;
        });
        const auto dump = dumpOf(spec, dropoutRow(), WORKSPACE);
        const auto values = decode(dump.kernarg, mergedSlots());
        EXPECT_EQ(values.at("philox_seed_ptr"), WORKSPACE);
        EXPECT_EQ(values.at("philox_offset1"), WORKSPACE + 8);
        EXPECT_TRUE(dump.seedUploaded);
        return dump.seedWords;
    };
    using Words = std::vector<uint32_t>;
    EXPECT_EQ(bakedWords(DataType::INT32, int32_t{7}, int32_t{9}), (Words{7, 0, 9, 0}));
    // A negative int32 is sign-extended, as the forward engine does: its bit pattern, then an
    // all-ones high word.
    EXPECT_EQ(bakedWords(DataType::INT32, int32_t{-3}, int32_t{-1}),
              (Words{0xFFFFFFFDU, 0xFFFFFFFFU, 0xFFFFFFFFU, 0xFFFFFFFFU}));
    EXPECT_EQ(bakedWords(DataType::INT32, int32_t{-2147483647 - 1}, int32_t{7}),
              (Words{0x80000000U, 0xFFFFFFFFU, 7, 0}));
    EXPECT_EQ(bakedWords(DataType::INT64, int64_t{0x100000005LL}, int64_t{-2}),
              (Words{5, 1, 0xFFFFFFFEU, 0xFFFFFFFFU}));
}

// ---------------------------------------------------------------------------
// dropout threshold and scale: the f32 form AOTriton and the forward engine use
// ---------------------------------------------------------------------------

struct ThresholdCase
{
    float probability;
    int32_t threshold;
    double scale;
};

// AOTriton's `((p - 0.5) * 0xFFFFFFFF).to(tl.int32)` and `1.0 / (1 - p)` as its kernels
// evaluate them, in f32 with p rounded to f32 first (a graph carries p as a float):
//
//   python -c '
//   import struct
//   f32 = lambda x: struct.unpack("f", struct.pack("f", x))[0]
//   for p in (1e-7, 1e-3, 0.1, 0.2, 0.25, 0.3, 0.4999, 0.5, 0.7, 0.9, 0.999, 0.99999994):
//       q = f32(p); s = f32(f32(q - 0.5) * 4294967296.0)
//       print(p, int(s), repr(f32(1.0 / f32(1.0 - q))))'
//
// Every operation is a single f32 operation, so evaluating it in double and rounding after
// each step gives the same value. Python's philox.dropout_threshold computes the threshold in
// double and differs by up to 2^7 (0.1: -1717986911).
const std::vector<ThresholdCase> THRESHOLDS{{1e-7F, -2147483264, 1.0000001192092896},
                                            {1e-3F, -2143188736, 1.001001000404358},
                                            {0.1F, -1717986944, 1.1111111640930176},
                                            {0.2F, -1288490240, 1.25},
                                            {0.25F, -1073741824, 1.3333333730697632},
                                            {0.3F, -858993408, 1.4285714626312256},
                                            {0.4999F, -429440, 1.9996000528335571},
                                            {0.5F, 0, 2.0},
                                            {0.7F, 858993408, 3.3333332538604736},
                                            {0.9F, 1717986816, 9.999998092651367},
                                            {0.999F, 2143188736, 1000.0128784179688},
                                            {0.99999994F, 2147483392, 16777216.0}};

TEST(TestFlydslSdpaBwdMergedDropout, ThresholdAndScaleAreAOTritonsF32Form)
{
    for(const auto& test : THRESHOLDS)
    {
        const auto dump = dumpOf(withDropout(baseSpec(), test.probability), dropoutRow());
        const auto values = decode(dump.kernarg, mergedSlots());
        EXPECT_EQ(values.at("idropout_p"), bits(test.threshold)) << test.probability;
        EXPECT_EQ(values.at("dropout_scale"), bits(static_cast<float>(test.scale)))
            << test.probability;
    }
}

TEST(TestFlydslSdpaBwdMergedDropout, WithoutDropoutThresholdIsZeroAndScaleOne)
{
    const auto values = decode(dumpOf(baseSpec(), plainRow()).kernarg, mergedSlots());
    EXPECT_EQ(values.at("idropout_p"), 0U);
    EXPECT_EQ(values.at("dropout_scale"), bits(1.0F));
}

// ---------------------------------------------------------------------------
// device: repeat launches and the broadcast dBias
// ---------------------------------------------------------------------------

namespace bwd = testing::bwd_device;

/// Launches per graph of the repeat-launch cases: the first and 19 on poisoned outputs.
constexpr int REPEAT_LAUNCHES = 20;

struct RepeatCell
{
    std::string label;
    bwd::BwdCase graph;
};

/// The graphs both engines launch repeatedly at one dtype and head dim: the shapes the merged
/// objects' screen runs (plain, a top-left, a bottom-right and a 16-key window mask, each at a
/// square and a 288 x 480 shape; a grouped query, which the merged engine serves with its
/// packed objects; dropout) and a bias with its gradient. A bias with a mask is outside both
/// engines' contract, so the bias cell is unmasked. The merged engine declines head dim 192
/// with a mask, a bias or dropout, so no cell reaches those objects: the per-object suite does.
/// The standard tier runs the `plain q288k480`, `dropout` and `bias and dBias` cells.
std::vector<RepeatCell> repeatLaunchCells(DataType dtype, int64_t headDim)
{
    const auto cell = [&](int64_t heads, int64_t kvHeads, int64_t seqQ, int64_t seqKv) {
        bwd::BwdCase graph;
        graph.dtype = dtype;
        graph.headDim = headDim;
        graph.batch = 2;
        graph.heads = heads;
        graph.kvHeads = kvHeads;
        graph.seqQ = seqQ;
        graph.seqKv = seqKv;
        graph.repeatLaunches = REPEAT_LAUNCHES;
        return graph;
    };

    std::vector<RepeatCell> cells;
    for(const auto& [seqQ, seqKv] : {std::pair<int64_t, int64_t>{64, 64}, {288, 480}})
    {
        const auto shape = " q" + std::to_string(seqQ) + "k" + std::to_string(seqKv);
        cells.push_back({"plain" + shape, cell(3, 3, seqQ, seqKv)});

        auto topLeft = cell(3, 3, seqQ, seqKv);
        topLeft.mask = bwd::BwdMask::TOP_LEFT;
        cells.push_back({"top-left" + shape, topLeft});

        auto bottomRight = cell(3, 3, seqQ, seqKv);
        bottomRight.mask = bwd::BwdMask::BOTTOM_RIGHT;
        cells.push_back({"bottom-right" + shape, bottomRight});

        auto window = bottomRight;
        window.windowLeft = 16;
        window.windowRight = 0;
        cells.push_back({"window 16" + shape, window});
    }

    cells.push_back({"grouped query", cell(8, 2, 288, 480)});
    auto groupedCausal = cell(8, 2, 288, 480);
    groupedCausal.mask = bwd::BwdMask::TOP_LEFT;
    cells.push_back({"grouped query top-left", groupedCausal});

    auto dropout = cell(3, 3, 64, 64);
    dropout.dropout = 0.1F;
    cells.push_back({"dropout", dropout});

    auto bias = cell(4, 4, 256, 256);
    bias.bias = true;
    bias.dbias = true;
    cells.push_back({"bias and dBias", bias});
    return cells;
}

/// Launches the cells REPEAT_LAUNCHES times on @p engine on poisoned outputs (the poison byte
/// alternates per launch): each launch is bit-for-bit the first, and the first is within the
/// engine tolerance of the reference. All cells, or with @p smoke the dense multi-tile one, the
/// dropout one and the bias with dBias one: the dense, the Philox and the dBias-reduce paths.
void expectRepeatLaunches(std::string_view engine, DataType dtype, int64_t headDim, bool smoke)
{
    constexpr std::array<std::string_view, 3> SMOKE_CELLS{
        "plain q288k480", "dropout", "bias and dBias"};
    const bool merged = engine == bwd::MERGED_ENGINE;
    const bool hasBias = !merged || bwd::flydslMergedShipsBias();
    const bool hasDropout = !merged || bwd::flydslMergedShipsDropout();
    size_t launched = 0;
    size_t expectedSmoke = 0;
    for(const auto& cell : repeatLaunchCells(dtype, headDim))
    {
        const bool inSmoke
            = std::find(SMOKE_CELLS.begin(), SMOKE_CELLS.end(), cell.label) != SMOKE_CELLS.end();
        if((cell.graph.bias && !hasBias) || (cell.graph.dropout > 0.0F && !hasDropout))
        {
            continue;
        }
        if(inSmoke)
        {
            ++expectedSmoke;
        }
        if(smoke && !inSmoke)
        {
            continue;
        }
        ++launched;
        SCOPED_TRACE(std::string(engine) + " d" + std::to_string(headDim) + " " + cell.label);
        bwd::expectCase(engine, cell.graph);
    }
    // A renamed label would otherwise silently shrink the smoke subset.
    if(smoke)
    {
        ASSERT_GT(expectedSmoke, 0U);
        ASSERT_EQ(launched, expectedSmoke);
    }
}

class TestGpuFlydslSdpaBwdMergedRepeatLaunch : public bwd::FlydslSdpaBwdDevice
{
protected:
    TestGpuFlydslSdpaBwdMergedRepeatLaunch()
        : FlydslSdpaBwdDevice(bwd::MERGED_OPS)
    {
    }
};

class TestGpuFlydslSdpaBwdSplitRepeatLaunch : public bwd::FlydslSdpaBwdDevice
{
protected:
    TestGpuFlydslSdpaBwdSplitRepeatLaunch()
        : FlydslSdpaBwdDevice(bwd::SPLIT_OPS)
    {
    }
};

// Standard runs the smoke cells at bf16 head dim 64 per engine. Comprehensive runs every cell at
// both head dims and both dtypes: the suite name ends in the datatype token, so each dtype is its
// own sweep suite.
using TestGpuFlydslSdpaBwdMergedRepeatLaunchBfp16 = TestGpuFlydslSdpaBwdMergedRepeatLaunch;
using TestGpuFlydslSdpaBwdSplitRepeatLaunchBfp16 = TestGpuFlydslSdpaBwdSplitRepeatLaunch;

TEST_F(TestGpuFlydslSdpaBwdMergedRepeatLaunchBfp16, HeadDim64IsBitwiseStable)
{
    expectRepeatLaunches(bwd::MERGED_ENGINE, DataType::BFLOAT16, 64, true);
}

TEST_F(TestGpuFlydslSdpaBwdSplitRepeatLaunchBfp16, HeadDim64IsBitwiseStable)
{
    expectRepeatLaunches(bwd::SPLIT_ENGINE, DataType::BFLOAT16, 64, true);
}

#define FLYDSL_SDPA_BWD_REPEAT_LAUNCH_SWEEP(SUITE, BASE, ENGINE, DTYPE)                        \
    /* NOLINTNEXTLINE(bugprone-macro-parentheses) class and base names, not expressions */     \
    class SUITE : public BASE, public ::testing::WithParamInterface<int>                       \
    {                                                                                          \
    };                                                                                         \
    TEST_P(SUITE, HeadDim64AllCells)                                                           \
    {                                                                                          \
        expectRepeatLaunches(ENGINE, DTYPE, 64, false);                                        \
    }                                                                                          \
    TEST_P(SUITE, HeadDim128)                                                                  \
    {                                                                                          \
        expectRepeatLaunches(ENGINE, DTYPE, 128, false);                                       \
    }                                                                                          \
    INSTANTIATE_TEST_SUITE_P(                                                                  \
        Comprehensive, SUITE, ::testing::Values(0), [](const ::testing::TestParamInfo<int>&) { \
            return std::string("Sweep");                                                       \
        });

FLYDSL_SDPA_BWD_REPEAT_LAUNCH_SWEEP(TestGpuFlydslSdpaBwdMergedRepeatLaunchSweepBfp16,
                                    TestGpuFlydslSdpaBwdMergedRepeatLaunch,
                                    bwd::MERGED_ENGINE,
                                    DataType::BFLOAT16)
FLYDSL_SDPA_BWD_REPEAT_LAUNCH_SWEEP(TestGpuFlydslSdpaBwdMergedRepeatLaunchSweepFp16,
                                    TestGpuFlydslSdpaBwdMergedRepeatLaunch,
                                    bwd::MERGED_ENGINE,
                                    DataType::HALF)
FLYDSL_SDPA_BWD_REPEAT_LAUNCH_SWEEP(TestGpuFlydslSdpaBwdSplitRepeatLaunchSweepBfp16,
                                    TestGpuFlydslSdpaBwdSplitRepeatLaunch,
                                    bwd::SPLIT_ENGINE,
                                    DataType::BFLOAT16)
FLYDSL_SDPA_BWD_REPEAT_LAUNCH_SWEEP(TestGpuFlydslSdpaBwdSplitRepeatLaunchSweepFp16,
                                    TestGpuFlydslSdpaBwdSplitRepeatLaunch,
                                    bwd::SPLIT_ENGINE,
                                    DataType::HALF)

/// B2 H4 with a bias of one [1, 1] plane, broadcast over batch and heads, and its gradient: the
/// engine sums the gradient of every (batch, head) plane through the dBias reduce launch.
bwd::BwdCase broadcastDbiasCase(DataType dtype)
{
    bwd::BwdCase graph;
    graph.dtype = dtype;
    graph.batch = 2;
    graph.heads = 4;
    graph.kvHeads = 4;
    graph.bias = true;
    graph.dbias = true;
    graph.biasOverBatch = true;
    graph.biasOverHead = true;
    return graph;
}

/// The merged engine's reduce launch on @p dtype's broadcast-dBias graph reads the full-shape
/// gradient from the workspace -- B x H planes of Sq x Skv elements -- and writes one output
/// plane; the plan reports that workspace and dBias matches the reference.
void expectMergedBroadcastDbias(DataType dtype, const char* rowDtype)
{
    auto graph = broadcastDbiasCase(dtype);
    auto row = biasRow();
    row.dtype = rowDtype;
    const auto spec = bwd::specOf(graph);
    ASSERT_TRUE(serves(spec, row));
    const auto dump = dumpOf(spec, row, WORKSPACE);
    ASSERT_TRUE(dump.reduces);
    const auto workspaceBytes
        = static_cast<size_t>(graph.batch * graph.heads * graph.seqQ * graph.seqKv * 2);
    EXPECT_EQ(dump.workspaceBytes, workspaceBytes);
    // One grid row per output plane: the bias keeps neither axis.
    EXPECT_EQ(dump.reduceGrid[1], 1U);
    EXPECT_EQ(dump.reduceGrid[2], 1U);
    const auto arguments = decode(dump.reduceKernarg, reduceSlots());
    EXPECT_EQ(arguments.at("num_batch"), bits(2));
    EXPECT_EQ(arguments.at("num_head"), bits(4));
    EXPECT_EQ(arguments.at("reduce_batch"), bits(1));
    EXPECT_EQ(arguments.at("reduce_head"), bits(1));

    graph.expectedWorkspaceBytes = workspaceBytes;
    bwd::expectCase(bwd::MERGED_ENGINE, graph);
}

class TestGpuFlydslSdpaBwdMergedBroadcastDbias : public bwd::FlydslSdpaBwdDevice
{
protected:
    TestGpuFlydslSdpaBwdMergedBroadcastDbias()
        : FlydslSdpaBwdDevice(bwd::MERGED_OPS)
    {
    }

    void SetUp() override
    {
        FlydslSdpaBwdDevice::SetUp();
        if(!::testing::Test::IsSkipped() && !bwd::flydslMergedShipsBias())
        {
            GTEST_SKIP() << "this device's merged catalog ships no bias rows";
        }
    }
};

class TestGpuFlydslSdpaBwdSplitBroadcastDbias : public bwd::FlydslSdpaBwdDevice
{
protected:
    TestGpuFlydslSdpaBwdSplitBroadcastDbias()
        : FlydslSdpaBwdDevice(bwd::SPLIT_OPS)
    {
    }
};

using TestGpuFlydslSdpaBwdMergedBroadcastDbiasBfp16 = TestGpuFlydslSdpaBwdMergedBroadcastDbias;
using TestGpuFlydslSdpaBwdMergedBroadcastDbiasFp16 = TestGpuFlydslSdpaBwdMergedBroadcastDbias;
using TestGpuFlydslSdpaBwdSplitBroadcastDbiasBfp16 = TestGpuFlydslSdpaBwdSplitBroadcastDbias;
using TestGpuFlydslSdpaBwdSplitBroadcastDbiasFp16 = TestGpuFlydslSdpaBwdSplitBroadcastDbias;

TEST_F(TestGpuFlydslSdpaBwdMergedBroadcastDbiasBfp16, SumsOverBatchAndHeadsOnTheReduceLaunch)
{
    expectMergedBroadcastDbias(DataType::BFLOAT16, "bf16");
}

TEST_F(TestGpuFlydslSdpaBwdMergedBroadcastDbiasFp16, SumsOverBatchAndHeadsOnTheReduceLaunch)
{
    expectMergedBroadcastDbias(DataType::HALF, "f16");
}

TEST_F(TestGpuFlydslSdpaBwdSplitBroadcastDbiasBfp16, SumsOverBatchAndHeadsOnTheReduceLaunch)
{
    bwd::expectCase(bwd::SPLIT_ENGINE, broadcastDbiasCase(DataType::BFLOAT16));
}

TEST_F(TestGpuFlydslSdpaBwdSplitBroadcastDbiasFp16, SumsOverBatchAndHeadsOnTheReduceLaunch)
{
    bwd::expectCase(bwd::SPLIT_ENGINE, broadcastDbiasCase(DataType::HALF));
}

TEST(TestFlydslSdpaBwdNativeShared, VarlenBitsOfSetsBit18OnlyForPaddedBottomRightWindow)
{
    SdpaBwdProblem p;
    p.seqLenQ = 16;
    p.seqLenKv = 24;
    p.masked = true;
    p.alignBottomRight = true;
    p.paddingMask = true;
    p.windowLeft = 4;
    p.windowRight = 2;
    EXPECT_NE(flydsl_sdpa_bwd_native::varlenBitsOf(p)
                  & flydsl_sdpa_bwd_native::VARLEN_BOTRIGHT_WINDOW_SHIFT,
              0);

    // Flash (0, 0) window (windowLeft = 1, windowRight = 0) sets bit 18.
    p.windowLeft = 1;
    p.windowRight = 0;
    EXPECT_NE(flydsl_sdpa_bwd_native::varlenBitsOf(p)
                  & flydsl_sdpa_bwd_native::VARLEN_BOTRIGHT_WINDOW_SHIFT,
              0);

    // Plain bottom-right causal (NO_WINDOW, 0) uses sentinel, not bit 18.
    p.windowLeft = flydsl_sdpa_bwd::NO_WINDOW;
    p.windowRight = 0;
    EXPECT_EQ(flydsl_sdpa_bwd_native::varlenBitsOf(p)
                  & flydsl_sdpa_bwd_native::VARLEN_BOTRIGHT_WINDOW_SHIFT,
              0);

    // Top-left window does not set bit 18.
    p.windowLeft = 4;
    p.windowRight = 2;
    p.alignBottomRight = false;
    EXPECT_EQ(flydsl_sdpa_bwd_native::varlenBitsOf(p)
                  & flydsl_sdpa_bwd_native::VARLEN_BOTRIGHT_WINDOW_SHIFT,
              0);

    // Dense bottom-right window does not set bit 18.
    p.alignBottomRight = true;
    p.paddingMask = false;
    EXPECT_EQ(flydsl_sdpa_bwd_native::varlenBitsOf(p), 0);
}

TEST(TestFlydslSdpaBwdNativeShared, WindowForUsesAlignmentRelativeBoundsAndWidensUnboundedClamps)
{
    SdpaBwdProblem p;
    p.seqLenQ = 16;
    p.seqLenKv = 24;
    p.diagonalOffset = 8;
    p.masked = true;
    p.alignBottomRight = true;
    p.paddingMask = true;
    p.windowLeft = 5;
    p.windowRight = flydsl_sdpa_bwd::NO_WINDOW;

    const auto padded = flydsl_sdpa_bwd_native::windowFor(p);
    EXPECT_EQ(padded.left, 4);
    EXPECT_EQ(padded.right, 40);

    p.windowLeft = 1;
    p.windowRight = 0;
    const auto flashZeroZero = flydsl_sdpa_bwd_native::windowFor(p);
    EXPECT_EQ(flashZeroZero.left, 0);
    EXPECT_EQ(flashZeroZero.right, 0);

    p.windowLeft = flydsl_sdpa_bwd::NO_WINDOW;
    p.windowRight = 3;
    const auto paddedRight = flydsl_sdpa_bwd_native::windowFor(p);
    EXPECT_EQ(paddedRight.left, 40);
    EXPECT_EQ(paddedRight.right, 3);

    // Dense bottom-right window keeps launch diagonalOffset and tight clamps.
    p.paddingMask = false;
    const auto dense = flydsl_sdpa_bwd_native::windowFor(p);
    EXPECT_EQ(dense.left, 24);
    EXPECT_EQ(dense.right, 11);
}
} // namespace
} // namespace hip_kernel_provider::kernel_ingestor_engine

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_FLYDSL
