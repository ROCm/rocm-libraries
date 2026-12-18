// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

// Redundant with the CMake gate on purpose; see FlydslSdpaCdnaNative.cpp.
#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_FLYDSL)

#include <hip/hip_runtime_api.h>
#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/sdpa_backward_attributes_generated.h>
#include <hipdnn_plugin_sdk/PluginApiDataTypes.h>

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <hipdnn_plugin_sdk/PluginDeviceBuffers.hpp>
#include <hipdnn_plugin_sdk/PluginException.hpp>
#include <hipdnn_plugin_sdk/PluginLogging.hpp>
#include <hipdnn_plugin_sdk/RuntimePassByValue.hpp>
#include <hipdnn_plugin_sdk/ingestor/IKernelDispatchHandler.hpp>
#include <hipdnn_plugin_sdk/ingestor/KernelDefinition.hpp>
#include <hipdnn_plugin_sdk/ingestor/MatchContext.hpp>
#include <hipdnn_plugin_sdk/ingestor/NativeRegistry.hpp>
#include <hipdnn_plugin_sdk/ingestor/SavedDispatch.hpp>
#include <hipdnn_plugin_sdk/ingestor/SymbolScope.hpp>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include "compilation/HiprtcKernelCompiler.hpp"
#include "compilation/IKernelCompiler.hpp"
#include "compilation/KernelCompileOptions.hpp"
#include "compilation/KpackKernelLoader.hpp"
#include "compilation/KpackModuleCache.hpp"
#include "core/Handle.hpp"
#include "engines/kernel_ingestor_engine/IngestorKernelCode.hpp"
#include "engines/kernel_ingestor_engine/IngestorLaunchRestore.hpp"
#include "engines/kernel_ingestor_engine/IngestorPacks.hpp"
#include "engines/kernel_ingestor_engine/IngestorPreparedDispatch.hpp"
#include "engines/kernel_ingestor_engine/IngestorScalarBindings.hpp"
#include "engines/kernel_ingestor_engine/LaunchKernelDefinition.hpp"
#include "engines/kernel_ingestor_engine/packs/FlydslSdpaBwdCommon.hpp"
#include "engines/kernel_ingestor_engine/packs/FlydslSdpaBwdLaunchValues.hpp"
#include "engines/kernel_ingestor_engine/packs/FlydslSdpaBwdNativeShared.hpp"
#include "engines/kernel_ingestor_engine/packs/FlydslSdpaDropout.hpp"
#include "engines/kernel_ingestor_engine/packs/FlydslSdpaShared.hpp"

/**
 * @file FlydslSdpaBwdSplitNative.cpp
 * @brief The slotted flyDSL SDPA backward engine (RFC 0021): graph match, one kernel match and
 *        one dispatch handler per slot, and the one function that registers them.
 *
 * The backward pass is three launches, one per slot, in this order: `prep` (Delta = sum of
 * O * dO and LSE', the statistics with -inf turned into +inf, both into the shared
 * workspace region), `dkdv` (dK and dV) and `dq` (dQ and, on a bias graph, dBias; a broadcast
 * dBias lands in the dq slot's scratch and is summed by the dBias reduce kernel, the
 * `dbias_reduce` launch of the `sources` of a row served by the `dq_reduce` dispatch: a
 * standalone object on gfx11-generic and for the 16-bit rows of gfx942 and gfx90a, a second kernel of the
 * row's own object on gfx950 and for their fp32 combined rows). The seed
 * and offset of a dropout graph reach the dkdv and dq kernels as pointers: 64-bit device
 * tensors are read in place, every other form is written into the shared region by the prep
 * slot.
 *
 * The graph contract is the shared backward matcher's (FlydslSdpaBwdCommon.hpp) with FLOAT
 * accepted, padded varlen included: the graph's `seq_len_q` and `seq_len_kv` tensors are the
 * kernels' per-batch lengths. The engine adds what only it knows: a workspace whose regions
 * cannot be proven to fit is declined (SP-WS). Which slot rows serve a graph is the kernel
 * match of each slot, over the fields the slot's KMD carries: the launch grid follows the
 * row's `grid`, a dq row serves a bias graph by the chunk-contract rule of its
 * `bias_stage_resolved` (see flydslSdpaBwdSplitKernelMatches), and a row serves a graph by its
 * `bias_f32` and `u2_role`. The graph match publishes the shared workspace as bound tokens
 * (`ws.*`); the handlers read them at prepare() and check them against the layout they
 * recompute.
 *
 * The dq slot's launches are the dQ kernel, the dBias reduce when the graph's dBias is
 * broadcast, and, when the graph has padding_mask and at least one dense gradient output, the
 * tail-zero launch (`tailzero`): it zeroes the rows of those outputs past `seq_len`, so a
 * padded dense gradient is zero beyond its lengths. A graph whose V heads differ from K's
 * (`u2_role` `dq` on the dq row, `dk` on the dkdv row) takes the `num_head_v` variants: the
 * dkdv row's `dkdv_u2` dispatch launches the dK-only object over the K heads and then the
 * dV-only object (`dvonly`) over the V heads, and the dq row's tail-zero launch is the V-head
 * object.
 *
 * A graph with sink and dSink takes the prep sink twin (a prep row of `sink` 1, dispatched by
 * `prep_sink`): the shared workspace gains an fp32 `sinkterm` region, zeroed by a memset ahead
 * of the twin, and a `dsink_reduce` launch after it sums the term into dSink. A graph with a
 * sink and no dSink is served by the plain prep rows: its sink is already in the caller's LSE.
 *
 * Launch arguments are a pure function of the plan prepare() resolves and the execute-time
 * buffers (launchArguments()), so one description of each kernel's argument list feeds the
 * launch, the signature the descriptor is checked against, and the tests' dumps.
 */
namespace hip_kernel_provider::kernel_ingestor_engine
{

using namespace hipdnn_plugin_sdk::ingestor;

namespace
{

namespace bwd = flydsl_sdpa_bwd;
namespace data_objects = hipdnn_flatbuffers_sdk::data_objects;
namespace native = flydsl_sdpa_bwd_native;
using native::BLOCK_KV_FIELD;
using native::BLOCK_M_FIELD;
using native::BLOCK_Q_FIELD;
using native::BLOCK_THREADS_FIELD;
using native::CAUSAL_FIELD;
using native::CLASS_BIAS;
using native::CLASS_CAUSAL;
using native::CLASS_PLAIN;
using native::DROPOUT_FIELD;
using native::DTYPE_FIELD;
using native::GQA_PACK_FIELD;
using native::GRID_YZ_LIMIT;
using native::GRID_Z_LIMIT;
using native::HAS_BIAS_FIELD;
using native::HEAD_DIM_FIELD;
using native::INT32_LIMIT;
using native::LADDER;
using native::launchAxisFits;
using native::PADDED_FIELD;
using native::REDUCE_LAUNCH;
using native::REDUCE_SYMBOL_FIELD;
using native::reducePlanes;
using native::STORE_DB_FIELD;
using native::TAILZERO_LAUNCH;
using native::toInt32;
using Slot = FlydslSdpaBwdSplitSlot;

// The contract with the installed descriptor files, which restate these same strings.
constexpr std::string_view ENGINE_NAME = "hipkernel:flydsl_sdpa_bwd_split";
/// Prefixes the message of every BAD_PARAM this engine raises.
constexpr std::string_view ERROR_SCOPE = "flydsl_sdpa_bwd_split";
constexpr std::string_view GRAPH_MATCHER_SYMBOL = "hipkernel.flydsl_sdpa_bwd_split.graph_match";
constexpr std::string_view PREP_KERNEL_MATCHER_SYMBOL
    = "hipkernel.flydsl_sdpa_bwd_split.prep.kernel_match";
constexpr std::string_view DKDV_KERNEL_MATCHER_SYMBOL
    = "hipkernel.flydsl_sdpa_bwd_split.dkdv.kernel_match";
constexpr std::string_view DQ_KERNEL_MATCHER_SYMBOL
    = "hipkernel.flydsl_sdpa_bwd_split.dq.kernel_match";
constexpr std::string_view PREP_DISPATCH_SYMBOL = "hipkernel.flydsl_sdpa_bwd_split.prep.dispatch";
/// The prep slot's two-launch dispatch for a graph with dSink: every row is a sink twin and
/// carries the twin as `prep` and the dSink reduce kernel as `dsink_reduce`, in that launch
/// order. Only rows of `sink` 1 ride it, and no other prep dispatch serves such a row.
constexpr std::string_view PREP_SINK_DISPATCH_SYMBOL
    = "hipkernel.flydsl_sdpa_bwd_split.prep_sink.dispatch";
constexpr std::string_view DKDV_DISPATCH_SYMBOL = "hipkernel.flydsl_sdpa_bwd_split.dkdv.dispatch";
constexpr std::string_view DQ_DISPATCH_SYMBOL = "hipkernel.flydsl_sdpa_bwd_split.dq.dispatch";
/// The dq slot's multi-launch dispatches: every dq row carries its launches as `sources`, the
/// dQ kernel and the tail-zero kernel, and the rows of the `dq_reduce` dispatch (every row that
/// names a `reduce_symbol`) also the dBias reduce kernel as a launch of its own.
constexpr std::string_view DQ_REDUCE_DISPATCH_SYMBOL
    = "hipkernel.flydsl_sdpa_bwd_split.dq_reduce.dispatch";
/// The dkdv slot's two-launch dispatch for `Hk != Hv`: every row carries the dK-only object as
/// `dkdv` and the dV-only object as `dvonly`, in that launch order.
constexpr std::string_view DKDV_U2_DISPATCH_SYMBOL
    = "hipkernel.flydsl_sdpa_bwd_split.dkdv_u2.dispatch";
/// The dq slot's dispatch for `Hk != Hv`: every row carries the V-head dQ kernel as `dq` and the
/// V-head tail-zero kernel as `tailzero`.
constexpr std::string_view DQ_U2_DISPATCH_SYMBOL = "hipkernel.flydsl_sdpa_bwd_split.dq_u2.dispatch";
constexpr std::string_view DKDV_SPLIT_Q_DISPATCH_SYMBOL
    = "hipkernel.flydsl_sdpa_bwd_split.dkdv_split_q.dispatch";
constexpr std::string_view DKDV_U2_SPLIT_Q_DISPATCH_SYMBOL
    = "hipkernel.flydsl_sdpa_bwd_split.dkdv_u2_split_q.dispatch";
constexpr std::string_view DQ_SPLIT_KV_DISPATCH_SYMBOL
    = "hipkernel.flydsl_sdpa_bwd_split.dq_split_kv.dispatch";

/// The launch names of a dkdv row's `sources` (`dkdv_u2` dispatch).
constexpr std::string_view DKDV_LAUNCH = "dkdv";
constexpr std::string_view DVONLY_LAUNCH = "dvonly";
/// The launch names of a dq row's `sources`.
constexpr std::string_view DQ_LAUNCH = FLYDSL_SDPA_BWD_DQ_LAUNCH;
/// The launch names of a prep sink row's `sources`.
constexpr std::string_view PREP_LAUNCH = FLYDSL_SDPA_BWD_PREP_LAUNCH;
constexpr std::string_view DSINK_REDUCE_LAUNCH = FLYDSL_SDPA_BWD_DSINK_REDUCE_LAUNCH;

// Kernel metadata fields beyond the shared ones, declared by each slot's KMD: they belong to the
// slot that names them.
/// The compiled dropout flag's form: with `rt`, dropout is a runtime branch on rt_flags.
constexpr std::string_view DFORM_FIELD = "dform";
/// `g1` (floor 0), `tail` (the rung below the tile), or the floor itself.
constexpr std::string_view FLOOR_FIELD = "floor";
/// prep: 1 is the sink twin, which also writes the per-row dSink term; only a graph with dSink
/// is served by it, any other by a row of 0.
constexpr std::string_view SINK_FIELD = "sink";
/// How the object's launch grid maps the problem onto x, y and z; see gridOf.
constexpr std::string_view GRID_FIELD = "grid";
/// dq and dkdv: 1 when the row's bias is FLOAT beside a 16-bit Q (fp32-Q rows carry 0).
constexpr std::string_view BLOCK_N_FIELD = "block_n";
constexpr std::string_view BIAS_F32_FIELD = "bias_f32";
/// dq: how the object reads the bias: `lds` (staged, 16-bit only), `direct` (loads directly and
/// a staged row exists for the graphs it serves), `direct_only` (loads directly and no staged
/// row serves those graphs), `na` for a row without a bias.
constexpr std::string_view BIAS_STAGE_RESOLVED_FIELD = "bias_stage_resolved";
constexpr std::string_view STAGE_LDS = "lds";
constexpr std::string_view STAGE_DIRECT = "direct";
constexpr std::string_view STAGE_DIRECT_ONLY = "direct_only";
constexpr std::string_view STAGE_NA = "na";
/// dq and dkdv: `none` for a row that serves `Hk == Hv`, `dk` (dkdv) and `dq` (dq) for the rows
/// that serve `Hk != Hv`.
constexpr std::string_view U2_ROLE_FIELD = "u2_role";
constexpr std::string_view U2_NONE = "none";
constexpr std::string_view U2_DK = "dk";
constexpr std::string_view U2_DQ = "dq";

/// The `grid` values, one launch order per spelling: x, y, z, with the batch always on z.
constexpr std::string_view GRID_PREP = FLYDSL_SDPA_BWD_GRID_PREP;
constexpr std::string_view GRID_DKDV_HEADS_FIRST = FLYDSL_SDPA_BWD_GRID_DKDV_HEADS_FIRST;
constexpr std::string_view GRID_DKDV_BLOCKS_FIRST = FLYDSL_SDPA_BWD_GRID_DKDV_BLOCKS_FIRST;
constexpr std::string_view GRID_DQ = FLYDSL_SDPA_BWD_GRID_DQ;
// A `dkdv_u2` row's `grid` is its dK-only object's; the dV-only object's grid is the same
// spelling over the V heads (`vheads_by_kvblocks_by_seqs`, `kvblocks_by_vheads_by_seqs`).

// What graph_match binds for kernel_match.
constexpr std::string_view CLASS_TOKEN = "flydsl_sdpa_bwd_split.class";
constexpr std::string_view DTYPE_TOKEN = "flydsl_sdpa_bwd_split.dtype";
constexpr std::string_view HEAD_DIM_QK_TOKEN = "flydsl_sdpa_bwd_split.head_dim_qk";
constexpr std::string_view HEAD_DIM_V_TOKEN = "flydsl_sdpa_bwd_split.head_dim_v";
constexpr std::string_view DROPOUT_TOKEN = "flydsl_sdpa_bwd_split.dropout";
constexpr std::string_view DBIAS_TOKEN = "flydsl_sdpa_bwd_split.dbias";
/// 1 for a 16-bit bias graph outside the LDS staging contract (the kernel's bias chunk
/// contract): a dq row whose `bias_stage_resolved` is `lds` does not serve it, one that is
/// `direct` serves only it.
constexpr std::string_view BIAS_UNSTAGED_TOKEN = "flydsl_sdpa_bwd_split.bias_unstaged";
/// 1 when the bias is FLOAT beside a 16-bit Q: a row serves the graph iff its `bias_f32` is 1.
constexpr std::string_view BIAS_F32_TOKEN = "flydsl_sdpa_bwd_split.bias_f32";
/// 1 when V's heads differ from K's: a row serves the graph iff its `u2_role` is not `none`.
constexpr std::string_view V_HEADS_DIFFER_TOKEN = "flydsl_sdpa_bwd_split.v_heads_differ";
constexpr std::string_view GQA_PACK_TOKEN = "flydsl_sdpa_bwd_split.gqa_pack";
constexpr std::string_view BATCH_TOKEN = "flydsl_sdpa_bwd_split.batch";
constexpr std::string_view HEADS_TOKEN = "flydsl_sdpa_bwd_split.heads";
constexpr std::string_view KV_HEADS_TOKEN = "flydsl_sdpa_bwd_split.kv_heads";
constexpr std::string_view V_HEADS_TOKEN = "flydsl_sdpa_bwd_split.v_heads";
constexpr std::string_view SEQ_Q_TOKEN = "flydsl_sdpa_bwd_split.seq_q";
constexpr std::string_view SEQ_KV_TOKEN = "flydsl_sdpa_bwd_split.seq_kv";
constexpr std::string_view WINDOW_LEFT_TOKEN = "flydsl_sdpa_bwd_split.window_left";
constexpr std::string_view WINDOW_RIGHT_TOKEN = "flydsl_sdpa_bwd_split.window_right";
/// The reduce launch's grid y extent; 0 when the graph's dBias is not broadcast.
constexpr std::string_view REDUCE_PLANES_TOKEN = "flydsl_sdpa_bwd_split.reduce_planes";
/// 1 when the graph has a dSink: a prep row serves it iff its `sink` is 1.
constexpr std::string_view SINK_TOKEN = "flydsl_sdpa_bwd_split.sink";
constexpr std::string_view IS_DENSE_TOKEN = "flydsl_sdpa_bwd_split.is_dense";

// The shared workspace region's tokens (RFC 0021 section 6.1): `ws.bytes` names its size in
// the UED's `shared_workspace`; the runtime checks `ws.scratch_offset` against it.
constexpr std::string_view WS_BYTES_TOKEN = "ws.bytes";
constexpr std::string_view WS_SCRATCH_OFFSET_TOKEN = "ws.scratch_offset";
constexpr std::string_view WS_DELTA_OFFSET_TOKEN = "ws.delta.offset";
constexpr std::string_view WS_LSE_OFFSET_TOKEN = "ws.lse.offset";
/// Published only when the seed and offset are written into the workspace.
constexpr std::string_view WS_SEED_OFFSET_TOKEN = "ws.seed.offset";
/// Published only when the graph has a dSink: the twin's per-row term, summed by dsink_reduce.
constexpr std::string_view WS_SINKTERM_OFFSET_TOKEN = "ws.sinkterm.offset";

/// The fp32 ladder: no 384, so the t512 tail floor is 256.
constexpr std::array<int64_t, 9> FP32_LADDER{32, 64, 96, 128, 160, 192, 224, 256, 512};

/// The largest query length a gfx11 head-dim-16 row of the small query tile serves: the dQ row with
/// `block_m` 16 (one 16-row wave) and the dK/dV row with `block_q` 16. Measured on gfx1101 at 16 CUs
/// with both gates open, the small rows run a backward graph in 0.16x the time of the policy-tile
/// rows up to Sq 16, 0.31x at 32, 0.52x at 64, 0.80x at 128 and 1.09x at 256. Above 128 the
/// policy-tile rows of the same head dim are the only candidates.
constexpr int64_t SMALL_SQ_MAX_DQ = 128;
constexpr int64_t SMALL_SQ_MAX_DKDV = 128;
/// The head-dim tile and the query-tile knob value that name a small-Sq row.
constexpr int64_t SMALL_SQ_TILE = 16;
constexpr int64_t SMALL_SQ_BLOCK = 16;
/// CDNA9 (gfx942/gfx90a) head-dim-256 4-wave dQ twin (block_m=64, block_n=32): serves short
/// query lengths up to Sq <= 64 (avoids 50-75% idle waves on the 8-wave block_m=128 policy row).
constexpr int64_t CDNA9_D256_SMALL_SQ_TILE = 256;
constexpr int64_t CDNA9_D256_SMALL_SQ_BLOCK_M = 64;
constexpr int64_t CDNA9_D256_SMALL_SQ_BLOCK_N = 32;
constexpr int64_t CDNA9_D256_SMALL_SQ_MAX = 64;

/// The prep kernel's threads per block (`BLOCK_THREADS` in `fmha_bwd_prep_gfx950.py`).
constexpr int64_t PREP_BLOCK_THREADS = 256;
constexpr int64_t PREP_MAX_LANES_PER_ROW = 16;
constexpr int64_t VECTOR_BYTES = 16;
/// The dsink_reduce kernel's threads per block (`_FIXED_BLOCK` in `_sdpa_bwd_cdna_build.py`);
/// its grid is one block per query head.
constexpr unsigned int DSINK_REDUCE_THREADS = 256;
constexpr unsigned int LEGACY_DSINK_REDUCE_THREADS = 64;

constexpr std::string_view slotName(Slot slot)
{
    if(slot == Slot::PREP)
    {
        return "prep";
    }
    return slot == Slot::DKDV ? "dkdv" : "dq";
}

/// The kernel metadata spelling of a graph dtype, fp32 included.
std::optional<std::string> dtypeName(data_objects::DataType dataType)
{
    if(dataType == data_objects::DataType::FLOAT)
    {
        return std::string("fp32");
    }
    return flydsl_sdpa::kernelDataTypeName(dataType);
}

int64_t elementBytesOf(std::string_view dtype)
{
    return dtype == "fp32" ? 4 : 2;
}

/// The rung of @p dtype's ladder below @p tile, 0 below the first.
int64_t rungBelow(int64_t tile, std::string_view dtype)
{
    int64_t below = 0;
    const auto scan = [&](const auto& ladder) {
        for(const int64_t rung : ladder)
        {
            if(rung < tile)
            {
                below = rung;
            }
        }
    };
    if(dtype == "fp32")
    {
        scan(FP32_LADDER);
    }
    else
    {
        scan(LADDER);
    }
    return below;
}

// ---------------------------------------------------------------------------
// Workspace
// ---------------------------------------------------------------------------

native::WorkspaceRequest requestFor(const bwd::SdpaBwdProblem& problem)
{
    native::WorkspaceRequest request;
    request.rowStatistics = true;
    request.dbiasElementBytes = problem.biasElementBytes;
    request.sinkTerm = problem.dsinkUid != bwd::NO_UID;
    return request;
}

/// The reduce kernel's vector: the columns one thread owns, a 16-byte access of the dBias's
/// dtype.
int64_t reduceVectorOf(const bwd::SdpaBwdProblem& problem)
{
    return VECTOR_BYTES / static_cast<int64_t>(problem.biasElementBytes);
}

/// Why the regions of @p layout cannot be proven to fit, or empty when they can: every offset
/// and extent is an int64, each region starts at or after the end of the one before on a
/// 256-byte boundary, the shared regions end exactly at `sharedBytes` (`ws.bytes`), the
/// scratch offset is `sharedBytes` rounded up to 256, and the scratch region ends within the
/// total, all by checked arithmetic that does not trust the layout's own size_t sums.
std::string proveWorkspace(const native::WorkspaceLayout& layout)
{
    constexpr int64_t MAX = std::numeric_limits<int64_t>::max();
    constexpr auto ALIGNMENT = static_cast<int64_t>(native::WORKSPACE_ALIGNMENT);
    const auto asInt = [](size_t value) {
        return value <= static_cast<size_t>(MAX) ? std::optional<int64_t>(value) : std::nullopt;
    };
    const auto add = [](int64_t lhs, int64_t rhs) {
        return rhs > MAX - lhs ? std::optional<int64_t>{} : std::optional<int64_t>(lhs + rhs);
    };

    struct Named
    {
        const char* name;
        native::Region region;
    };
    std::vector<Named> shared;
    if(layout.uploadsSeed)
    {
        shared.push_back({"seed", layout.seed});
    }
    shared.push_back({"delta", layout.delta});
    shared.push_back({"lse", layout.lse});
    if(layout.hasSinkterm)
    {
        shared.push_back({"sinkterm", layout.sinkterm});
    }

    int64_t cursor = 0;
    for(const auto& [name, region] : shared)
    {
        const auto offset = asInt(region.offset);
        const auto bytes = asInt(region.bytes);
        const auto end = offset && bytes ? add(*offset, *bytes) : std::nullopt;
        if(!end)
        {
            return std::string("the ") + name + " region overflows int64";
        }
        if(*offset < cursor || *offset % ALIGNMENT != 0)
        {
            return std::string("the ") + name + " region at " + std::to_string(*offset)
                   + " overlaps its predecessor or is not 256-byte aligned";
        }
        cursor = *end;
    }
    const auto sharedBytes = asInt(layout.sharedBytes);
    if(!sharedBytes || *sharedBytes != cursor)
    {
        return "ws.bytes is not the end of the last shared region (" + std::to_string(cursor) + ")";
    }
    const auto rounded = add(cursor, ALIGNMENT - 1);
    if(!rounded || *rounded / ALIGNMENT * ALIGNMENT != static_cast<int64_t>(layout.scratchOffset))
    {
        return "ws.scratch_offset is not ws.bytes rounded up to 256";
    }
    if(layout.reduces)
    {
        const auto offset = asInt(layout.dbias.offset);
        const auto bytes = asInt(layout.dbias.bytes);
        const auto end = offset && bytes ? add(*offset, *bytes) : std::nullopt;
        if(!end || *offset != static_cast<int64_t>(layout.scratchOffset)
           || static_cast<size_t>(*end) != layout.totalBytes)
        {
            return "the dBias scratch region overflows int64 or leaves the workspace";
        }
    }
    else if(layout.totalBytes != layout.sharedBytes)
    {
        return "the workspace has bytes past its shared regions and no scratch region";
    }
    return {};
}

/// The workspace the graph needs, proven, or the reason it cannot be.
native::WorkspaceLayout provenLayout(const bwd::SdpaBwdProblem& problem, std::string& why)
{
    native::WorkspaceLayout layout;
    try
    {
        layout = native::workspaceLayout(problem, requestFor(problem));
    }
    catch(const hipdnn_plugin_sdk::HipdnnPluginException& exception)
    {
        why = exception.getMessage();
        return {};
    }
    why = proveWorkspace(layout);
    return layout;
}

// ---------------------------------------------------------------------------
// Graph match
// ---------------------------------------------------------------------------

/// The head-dim bands the shipped f32-bias and `Hk != Hv` rows cover on @p arch, empty on an
/// architecture the engine knows no such rows for.
std::vector<bwd::HeadDimBand> parityBandsOf(std::string_view arch)
{
    // gfx12, gfx90a and gfx942 ship gfx11-style padded rows for these graphs.
    if(arch.rfind("gfx11", 0) == 0 || arch.rfind("gfx12", 0) == 0 || arch.rfind("gfx90a", 0) == 0
       || arch.rfind("gfx942", 0) == 0)
    {
        return {bwd::GFX11_PARITY_BANDS.begin(), bwd::GFX11_PARITY_BANDS.end()};
    }
    if(arch.rfind("gfx950", 0) == 0)
    {
        return {bwd::GFX950_PARITY_BANDS.begin(), bwd::GFX950_PARITY_BANDS.end()};
    }
    return {};
}

/// Logs, at INFO, that an f32-bias or `Hk != Hv` graph is admitted and whether its head dims
/// lie in the bands the shipped rows cover. A graph outside them is admitted here and then
/// declined by the ingestor for want of a serving row, as a 16-bit bias outside the staging
/// contract is on a device without a `direct` row.
void logParityCoverage(const MatchContext& context,
                       const bwd::SdpaBwdProblem& problem,
                       bool biasF32,
                       bool valueHeadsDiffer)
{
    const std::string_view arch = context.deviceProperties.gcnArchName;
    const auto bands = parityBandsOf(arch);
    const int64_t low = std::min(problem.headDimQk, problem.headDimV);
    const int64_t high = std::max(problem.headDimQk, problem.headDimV);
    const bool covered = std::any_of(bands.begin(), bands.end(), [&](const bwd::HeadDimBand& band) {
        return low > band.floor && high <= band.tile;
    });
    std::string bandText;
    for(const auto& band : bands)
    {
        bandText += (bandText.empty() ? "" : ", ") + std::string("(") + std::to_string(band.floor)
                    + ", " + std::to_string(band.tile) + "]";
    }
    HIPDNN_PLUGIN_LOG_INFO(ENGINE_NAME
                           << " admits a graph with "
                           << (biasF32 ? "an f32 bias beside a 16-bit query" : "")
                           << (biasF32 && valueHeadsDiffer ? " and " : "")
                           << (valueHeadsDiffer ? "V heads that differ from K's" : "")
                           << " at head dims Qk " << problem.headDimQk << ", V " << problem.headDimV
                           << "; the shipped rows for " << arch << " cover head dims in "
                           << (bandText.empty() ? std::string("no band") : bandText)
                           << ", so the graph is " << (covered ? "inside" : "outside")
                           << " them and is declined by the ingestor unless a row serves it");
}

/**
 * @brief Graph-scoped applicability: the shared backward matcher's contract with every
 *        option the split engine takes (FLOAT, an f32 bias, V heads of their own), with the
 *        proven shared workspace (SP-WS) and what every kernel_match needs bound.
 *
 * Each decline of a graph with an SDPA-backward node logs its rule or cause at INFO; any
 * other graph declines silently.
 */
std::optional<BoundTokens> flydslSdpaBwdSplitGraphMatches(const MatchContext& context)
{
    if(!native::hasSdpaBackwardNode(context))
    {
        return std::nullopt;
    }
    const auto matched = bwd::matchSdpaBackward(context, bwd::SPLIT_MATCH_OPTIONS);
    if(const auto* decline = std::get_if<bwd::Decline>(&matched))
    {
        native::logDecline(ENGINE_NAME, decline->cause, decline->detail);
        return std::nullopt;
    }
    const auto& problem = std::get<bwd::SdpaBwdProblem>(matched);

    const auto dtype = dtypeName(problem.dtype);
    if(!dtype.has_value())
    {
        native::logDecline(
            ENGINE_NAME, "data_type", "the matcher served a dtype this engine has no spelling for");
        return std::nullopt;
    }
    // The bias chunk contract: a 16-bit bias outside the LDS staging contract is served by a dq
    // row that loads the bias directly (`bias_stage_resolved` `direct` or `direct_only`) and
    // by no `lds` row; a bias inside it is served by an `lds` row, or a `direct_only` one.
    // An f32 bias and an fp32 query have no staged row. kernel_match applies the rule.
    const bool biasUnstaged = problem.biasUid != bwd::NO_UID && problem.biasElementBytes == 2
                              && !native::stagesBias(problem);
    if(biasUnstaged)
    {
        HIPDNN_PLUGIN_LOG_INFO(
            ENGINE_NAME
            << " [bias stage]: the 16-bit bias layout is outside the LDS staging contract "
               "(16-byte base, strides multiples of 16 bytes, last row padded to a whole 16-byte "
               "chunk); only dq rows whose bias_stage_resolved is 'direct' or 'direct_only' "
               "serve it, and the graph is declined unless the device has such a row");
    }
    const bool biasF32
        = problem.biasUid != bwd::NO_UID && problem.biasElementBytes != problem.elementBytes;
    const bool valueHeadsDiffer = problem.numVHeads != problem.numKvHeads;
    if(biasF32 || valueHeadsDiffer)
    {
        logParityCoverage(context, problem, biasF32, valueHeadsDiffer);
    }

    // SP-WS: every region of the shared workspace and the dBias scratch is sized by checked
    // arithmetic and proven to lie within the workspace the runtime will allocate.
    std::string why;
    const auto layout = provenLayout(problem, why);
    if(!why.empty())
    {
        native::logDecline(ENGINE_NAME, "SP-WS", why);
        return std::nullopt;
    }
    if(native::tailzeroMaskOf(problem) != 0 && !native::tailzeroGridOf(problem))
    {
        native::logDecline(ENGINE_NAME, "SP-TZ", "the tail-zero launch grid exceeds its limits");
        return std::nullopt;
    }

    int64_t graphClass = CLASS_PLAIN;
    if(problem.biasUid != bwd::NO_UID)
    {
        graphClass = CLASS_BIAS;
    }
    else if(problem.masked)
    {
        graphClass = CLASS_CAUSAL;
    }

    BoundTokens bound;
    bound[std::string(CLASS_TOKEN)] = graphClass;
    bound[std::string(DTYPE_TOKEN)] = *dtype;
    bound[std::string(HEAD_DIM_QK_TOKEN)] = problem.headDimQk;
    bound[std::string(HEAD_DIM_V_TOKEN)] = problem.headDimV;
    bound[std::string(DROPOUT_TOKEN)] = int64_t{problem.dropoutP > 0.0F ? 1 : 0};
    bound[std::string(DBIAS_TOKEN)] = int64_t{problem.dbiasUid != bwd::NO_UID ? 1 : 0};
    bound[std::string(BIAS_UNSTAGED_TOKEN)] = int64_t{biasUnstaged ? 1 : 0};
    bound[std::string(BIAS_F32_TOKEN)] = int64_t{biasF32 ? 1 : 0};
    bound[std::string(V_HEADS_DIFFER_TOKEN)] = int64_t{valueHeadsDiffer ? 1 : 0};
    // The matcher guarantees Hq % Hk == 0, so more query heads than key heads is a group; a
    // pack object also needs every packed span inside the 32-bit buffer descriptor, else the
    // graph is served by the non-pack objects, which rebase per head.
    bound[std::string(GQA_PACK_TOKEN)]
        = int64_t{native::packedSpansFit(problem, native::PACK_MAX_BLOCK_Q) ? 1 : 0};
    bound[std::string(BATCH_TOKEN)] = problem.batch;
    bound[std::string(HEADS_TOKEN)] = problem.numHeads;
    bound[std::string(KV_HEADS_TOKEN)] = problem.numKvHeads;
    bound[std::string(V_HEADS_TOKEN)] = problem.numVHeads;
    bound[std::string(SEQ_Q_TOKEN)] = problem.seqLenQ;
    bound[std::string(SEQ_KV_TOKEN)] = problem.seqLenKv;
    bound[std::string(WINDOW_LEFT_TOKEN)] = problem.windowLeft;
    bound[std::string(WINDOW_RIGHT_TOKEN)] = problem.windowRight;
    bound[std::string(REDUCE_PLANES_TOKEN)] = reducePlanes(problem);
    bound[std::string(SINK_TOKEN)] = int64_t{problem.dsinkUid != bwd::NO_UID ? 1 : 0};
    bound[std::string(IS_DENSE_TOKEN)]
        = int64_t{(!problem.ragged.any() && !problem.paddingMask) ? 1 : 0};

    bound[std::string(WS_BYTES_TOKEN)] = static_cast<int64_t>(layout.sharedBytes);
    bound[std::string(WS_SCRATCH_OFFSET_TOKEN)] = static_cast<int64_t>(layout.scratchOffset);
    bound[std::string(WS_DELTA_OFFSET_TOKEN)] = static_cast<int64_t>(layout.delta.offset);
    bound[std::string(WS_LSE_OFFSET_TOKEN)] = static_cast<int64_t>(layout.lse.offset);
    if(layout.uploadsSeed)
    {
        bound[std::string(WS_SEED_OFFSET_TOKEN)] = static_cast<int64_t>(layout.seed.offset);
    }
    if(layout.hasSinkterm)
    {
        bound[std::string(WS_SINKTERM_OFFSET_TOKEN)] = static_cast<int64_t>(layout.sinkterm.offset);
    }
    return bound;
}

// ---------------------------------------------------------------------------
// Kernel records
// ---------------------------------------------------------------------------

/// What the engine reads of a slot object's KMD record; a field a slot does not carry keeps
/// its default.
struct Row
{
    std::string dtype;
    int64_t tile = 0;
    int64_t causal = 0;
    int64_t hasBias = 0;
    int64_t dropout = 0;
    bool runtimeDropout = false;
    int64_t padded = 0;
    int64_t floor = 0;
    int64_t sink = -1;
    int64_t gqaPack = -1;
    int64_t blockQ = -1;
    int64_t storeDb = -1;
    std::string reduceSymbol;
    int64_t blockThreads = 0;
    int64_t blockKv = 0;
    int64_t blockM = 0;
    int64_t blockN = -1;
    std::string grid;
    /// dq and dkdv: the bias is FLOAT beside a 16-bit Q.
    int64_t biasF32 = 0;
    /// dq: `lds`, `direct`, `direct_only` or `na`.
    std::string biasStageResolved;
    /// dq and dkdv: `none`, `dk` (dkdv) or `dq` (dq).
    std::string u2Role;
    int64_t splitQ = 0;
    int64_t splitKv = 0;
};

/// Whether @p role is a `u2_role` spelling @p slot's rows carry.
bool u2RoleOf(Slot slot, const std::string& role)
{
    return role == U2_NONE || role == (slot == Slot::DKDV ? U2_DK : U2_DQ);
}

/// The floor of an object: `g1` is 0, `tail` the rung below the tile, anything else the
/// number, whether the descriptor spells it as a string or an integer.
std::optional<int64_t> floorOf(const KernelDefinition& kernel, int64_t tile, std::string_view dtype)
{
    if(const auto number = flydsl_sdpa::integerMetadata(kernel, FLOOR_FIELD))
    {
        return number;
    }
    const auto text = flydsl_sdpa::stringMetadata(kernel, FLOOR_FIELD);
    if(!text)
    {
        return std::nullopt;
    }
    if(*text == "g1")
    {
        return 0;
    }
    if(*text == "tail")
    {
        return rungBelow(tile, dtype);
    }
    int64_t value = 0;
    const auto* end = text->data() + text->size();
    const auto parsed = std::from_chars(text->data(), end, value);
    if(parsed.ec != std::errc{} || parsed.ptr != end)
    {
        return std::nullopt;
    }
    return value;
}

/// The record of @p kernel for @p slot, or nullopt for one that lacks a field the slot reads
/// or holds it as another type: a malformed record declines rather than throwing out of a
/// match.
std::optional<Row> readRow(const KernelDefinition& kernel, Slot slot)
{
    using flydsl_sdpa::integerMetadata;
    using flydsl_sdpa::stringMetadata;
    Row row;
    const auto dtype = stringMetadata(kernel, DTYPE_FIELD);
    const auto tile = integerMetadata(kernel, HEAD_DIM_FIELD);
    const auto padded = integerMetadata(kernel, PADDED_FIELD);
    if(!dtype || !tile || !padded)
    {
        return std::nullopt;
    }
    const auto grid = stringMetadata(kernel, GRID_FIELD);
    if(!grid)
    {
        return std::nullopt;
    }
    row.dtype = *dtype;
    row.tile = *tile;
    row.padded = *padded;
    row.grid = *grid;
    const auto floor = floorOf(kernel, row.tile, row.dtype);
    if(!floor)
    {
        return std::nullopt;
    }
    row.floor = *floor;

    if(slot == Slot::PREP)
    {
        // prep is class- and dropout-free: one object per dtype, tile and padded.
        const auto sink = integerMetadata(kernel, SINK_FIELD);
        if(!sink)
        {
            return std::nullopt;
        }
        row.sink = *sink;
        return row;
    }

    const auto causal = integerMetadata(kernel, CAUSAL_FIELD);
    const auto hasBias = integerMetadata(kernel, HAS_BIAS_FIELD);
    const auto dropout = integerMetadata(kernel, DROPOUT_FIELD);
    const auto dform = stringMetadata(kernel, DFORM_FIELD);
    const auto blockThreads = integerMetadata(kernel, BLOCK_THREADS_FIELD);
    if(!causal || !hasBias || !dropout || !dform || !blockThreads)
    {
        return std::nullopt;
    }
    const auto biasF32 = integerMetadata(kernel, BIAS_F32_FIELD);
    const auto u2Role = stringMetadata(kernel, U2_ROLE_FIELD);
    if(!biasF32 || (*biasF32 != 0 && *biasF32 != 1) || !u2Role || !u2RoleOf(slot, *u2Role))
    {
        return std::nullopt;
    }
    row.causal = *causal;
    row.hasBias = *hasBias;
    row.dropout = *dropout;
    row.runtimeDropout = *dform == "rt";
    row.blockThreads = *blockThreads;
    row.biasF32 = *biasF32;
    row.u2Role = *u2Role;

    if(slot == Slot::DKDV)
    {
        const auto gqaPack = integerMetadata(kernel, GQA_PACK_FIELD);
        const auto blockKv = integerMetadata(kernel, BLOCK_KV_FIELD);
        if(!gqaPack || !blockKv)
        {
            return std::nullopt;
        }
        row.gqaPack = *gqaPack;
        row.blockKv = *blockKv;
        row.blockQ = integerMetadata(kernel, BLOCK_Q_FIELD).value_or(-1);
        row.splitQ = integerMetadata(kernel, native::SPLIT_Q_FIELD).value_or(0);
        return row;
    }

    const auto storeDb = integerMetadata(kernel, STORE_DB_FIELD);
    const auto blockM = integerMetadata(kernel, BLOCK_M_FIELD);
    const auto biasStage = stringMetadata(kernel, BIAS_STAGE_RESOLVED_FIELD);
    if(!storeDb || !blockM || !biasStage
       || (*biasStage != STAGE_LDS && *biasStage != STAGE_DIRECT && *biasStage != STAGE_DIRECT_ONLY
           && *biasStage != STAGE_NA))
    {
        return std::nullopt;
    }
    row.storeDb = *storeDb;
    row.biasStageResolved = *biasStage;
    row.blockM = *blockM;
    row.blockN = integerMetadata(kernel, BLOCK_N_FIELD).value_or(-1);
    // Read where the graph reduces; an object without a broadcast dBias never names one.
    row.reduceSymbol = stringMetadata(kernel, REDUCE_SYMBOL_FIELD).value_or(std::string());
    row.splitKv = integerMetadata(kernel, native::SPLIT_KV_FIELD).value_or(0);
    return row;
}

/// Whether @p row, a record of @p slot on @p arch, is a gfx11 small-Sq row (head-dim tile 16 with a
/// 16-row query tile) whose query-length bound @p seqLenQ exceeds.
bool declinedBySmallSqGate(const Row& row, Slot slot, std::string_view arch, int64_t seqLenQ)
{
    if(slot == Slot::DQ && row.tile == CDNA9_D256_SMALL_SQ_TILE
       && (arch.rfind("gfx942", 0) == 0 || arch.rfind("gfx90a", 0) == 0)
       && row.blockM == CDNA9_D256_SMALL_SQ_BLOCK_M && row.blockN == CDNA9_D256_SMALL_SQ_BLOCK_N)
    {
        return seqLenQ > CDNA9_D256_SMALL_SQ_MAX;
    }
    if(arch.rfind("gfx11", 0) != 0 || row.tile != SMALL_SQ_TILE)
    {
        return false;
    }
    if(slot == Slot::DKDV)
    {
        return row.blockQ == SMALL_SQ_BLOCK && seqLenQ > SMALL_SQ_MAX_DKDV;
    }
    return slot == Slot::DQ && row.blockM == SMALL_SQ_BLOCK && seqLenQ > SMALL_SQ_MAX_DQ;
}

/// Whether an object of @p row's tile serves a graph of head dims @p headDimQk and
/// @p headDimV: an exact object serves dims equal to its tile; a padded one serves dims above
/// its floor and at most the tile. prep reads only the V width (`hdim_vo`).
bool servesHeadDims(const Row& row, Slot slot, int64_t headDimQk, int64_t headDimV)
{
    const int64_t low = slot == Slot::PREP ? headDimV : std::min(headDimQk, headDimV);
    const int64_t high = slot == Slot::PREP ? headDimV : std::max(headDimQk, headDimV);
    if(row.padded == 0)
    {
        return low == row.tile && high == row.tile;
    }
    return low > row.floor && high <= row.tile;
}

// ---------------------------------------------------------------------------
// Graph facts and launch geometry
// ---------------------------------------------------------------------------

/// What kernel_match and prepare read of the bound tokens.
struct GraphFacts
{
    std::string dtype;
    int64_t graphClass = 0;
    int64_t headDimQk = 0;
    int64_t headDimV = 0;
    bool dropout = false;
    bool dbias = false;
    bool biasUnstaged = false;
    bool biasF32 = false;
    bool valueHeadsDiffer = false;
    bool gqaPack = false;
    int64_t batch = 0;
    int64_t numHeads = 0;
    int64_t numKvHeads = 0;
    int64_t numVHeads = 0;
    int64_t seqLenQ = 0;
    int64_t seqLenKv = 0;
    int64_t reducePlanes = 0;
    int64_t elementBytes = 0;
    bool sink = false;
    bool isDense = false;
    int64_t windowLeft = bwd::NO_WINDOW;
    int64_t windowRight = bwd::NO_WINDOW;
};

std::optional<GraphFacts> readFacts(const BoundTokens& bound)
{
    const auto dtype = bound.find(std::string(DTYPE_TOKEN));
    if(dtype == bound.end() || !std::holds_alternative<std::string>(dtype->second))
    {
        return std::nullopt;
    }
    const auto graphClass = tryGetBoundInt(bound, CLASS_TOKEN);
    const auto headDimQk = tryGetBoundInt(bound, HEAD_DIM_QK_TOKEN);
    const auto headDimV = tryGetBoundInt(bound, HEAD_DIM_V_TOKEN);
    const auto dropout = tryGetBoundInt(bound, DROPOUT_TOKEN);
    const auto dbias = tryGetBoundInt(bound, DBIAS_TOKEN);
    const auto biasUnstaged = tryGetBoundInt(bound, BIAS_UNSTAGED_TOKEN);
    const auto biasF32 = tryGetBoundInt(bound, BIAS_F32_TOKEN);
    const auto valueHeadsDiffer = tryGetBoundInt(bound, V_HEADS_DIFFER_TOKEN);
    const auto gqaPack = tryGetBoundInt(bound, GQA_PACK_TOKEN);
    const auto batch = tryGetBoundInt(bound, BATCH_TOKEN);
    const auto numHeads = tryGetBoundInt(bound, HEADS_TOKEN);
    const auto numKvHeads = tryGetBoundInt(bound, KV_HEADS_TOKEN);
    const auto numVHeads = tryGetBoundInt(bound, V_HEADS_TOKEN);
    const auto seqLenQ = tryGetBoundInt(bound, SEQ_Q_TOKEN);
    const auto seqLenKv = tryGetBoundInt(bound, SEQ_KV_TOKEN);
    const auto planes = tryGetBoundInt(bound, REDUCE_PLANES_TOKEN);
    const auto sink = tryGetBoundInt(bound, SINK_TOKEN);
    if(!graphClass || !headDimQk || !headDimV || !dropout || !dbias || !biasUnstaged || !biasF32
       || !valueHeadsDiffer || !gqaPack || !batch || !numHeads || !numKvHeads || !numVHeads
       || !seqLenQ || !seqLenKv || !planes || !sink)
    {
        return std::nullopt;
    }
    return GraphFacts{std::get<std::string>(dtype->second),
                      *graphClass,
                      *headDimQk,
                      *headDimV,
                      *dropout != 0,
                      *dbias != 0,
                      *biasUnstaged != 0,
                      *biasF32 != 0,
                      *valueHeadsDiffer != 0,
                      *gqaPack != 0,
                      *batch,
                      *numHeads,
                      *numKvHeads,
                      *numVHeads,
                      *seqLenQ,
                      *seqLenKv,
                      *planes,
                      elementBytesOf(std::get<std::string>(dtype->second)),
                      *sink != 0,
                      tryGetBoundInt(bound, IS_DENSE_TOKEN).value_or(0) != 0,
                      tryGetBoundInt(bound, WINDOW_LEFT_TOKEN).value_or(bwd::NO_WINDOW),
                      tryGetBoundInt(bound, WINDOW_RIGHT_TOKEN).value_or(bwd::NO_WINDOW)};
}

/// A launch grid.
struct Grid
{
    unsigned int x = 1;
    unsigned int y = 1;
    unsigned int z = 1;
};

/// The prep launch's rows per block: its 256 threads put `gcd(tile / VEC, 16)` lanes on a row,
/// VEC being the elements of a 16-byte access (`prep_threads_per_row`).
int64_t prepRowsPerBlock(int64_t tile, int64_t elementBytes)
{
    const int64_t vector = VECTOR_BYTES / elementBytes;
    const int64_t lanes = std::gcd(tile / vector, PREP_MAX_LANES_PER_ROW);
    return lanes > 0 ? PREP_BLOCK_THREADS / lanes : 0;
}

/// The threads per block of @p slot's launch, or 0 for a record without geometry.
int64_t blockThreadsOf(Slot slot, const Row& row)
{
    return slot == Slot::PREP ? PREP_BLOCK_THREADS : row.blockThreads;
}

/// The launch grid of @p slot, laid out as the row's `grid` field names (`_GRID_RULE` in
/// `_sdpa_bwd_cdna_build.py` and the gfx11 builders): x, y and z, the batch always last. prep
/// is (query row blocks, query heads, batch) and dq (query heads, query blocks, batch);
/// dkdv is (key heads, key blocks, batch) or (key blocks, key heads, batch). With
/// @p valueOnly, a dkdv row's dV-only launch (C6): the same spelling over the V heads, at the
/// block and key tile of the dK-only object. nullopt for a `grid` the slot does not know, past
/// the limits of an axis, or for a record without geometry.
std::optional<Grid> gridOf(Slot slot,
                           const GraphFacts& facts,
                           const Row& row,
                           bool valueOnly = false,
                           int32_t numSplits = 1)
{
    if(blockThreadsOf(slot, row) <= 0)
    {
        return std::nullopt;
    }
    const auto blocks = [](int64_t extent, int64_t tileRows) -> std::optional<int64_t> {
        if(tileRows <= 0)
        {
            return std::nullopt;
        }
        return (extent + tileRows - 1) / tileRows;
    };
    std::optional<int64_t> x;
    std::optional<int64_t> y;
    if(slot == Slot::PREP)
    {
        if(row.grid != GRID_PREP)
        {
            return std::nullopt;
        }
        x = blocks(facts.seqLenQ, prepRowsPerBlock(row.tile, facts.elementBytes));
        y = facts.numHeads;
    }
    else if(slot == Slot::DKDV)
    {
        const auto keyBlocks = blocks(facts.seqLenKv, row.blockKv);
        const auto heads = bwd::detail::checkedProduct(
            {valueOnly ? facts.numVHeads : facts.numKvHeads, static_cast<int64_t>(numSplits)});
        if(!heads)
        {
            return std::nullopt;
        }
        if(row.grid == GRID_DKDV_HEADS_FIRST)
        {
            x = heads;
            y = keyBlocks;
        }
        else if(row.grid == GRID_DKDV_BLOCKS_FIRST)
        {
            x = keyBlocks;
            y = heads;
        }
        else
        {
            return std::nullopt;
        }
    }
    else
    {
        if(row.grid != GRID_DQ)
        {
            return std::nullopt;
        }
        x = bwd::detail::checkedProduct({facts.numHeads, static_cast<int64_t>(numSplits)});
        y = blocks(facts.seqLenQ, row.blockM);
    }
    // x may be as wide as int32 workgroups and 32 bits of work-items; y is limited to 65535 and
    // z (batch) to 65536.
    if(!x || !y || *x > INT32_LIMIT || !launchAxisFits(*x, blockThreadsOf(slot, row))
       || *y > GRID_YZ_LIMIT || facts.batch > GRID_Z_LIMIT)
    {
        return std::nullopt;
    }
    return Grid{static_cast<unsigned int>(*x),
                static_cast<unsigned int>(*y),
                static_cast<unsigned int>(facts.batch)};
}

// ---------------------------------------------------------------------------
// Kernel match
// ---------------------------------------------------------------------------

/// Whether a dq row of @p stage serves a graph whose 16-bit bias is outside the LDS staging
/// contract when @p unstaged: the chunk-contract rule. An `lds` row serves a bias inside the
/// contract; a `direct` row serves a bias outside it (a staged row serves every other graph
/// the row's geometry covers); a `direct_only` row, which no staged row backs, serves any bias.
/// `na` is a row without a bias. An `lds` row never serves an f32 bias (@p biasF32): staging is
/// 16-bit only, so an f32 bias and an fp32 query are served by `direct_only` rows.
bool servesBiasStage(const std::string& stage, bool unstaged, bool biasF32)
{
    if(stage == STAGE_LDS)
    {
        // A staged row holds a 16-bit bias; an f32 bias never binds to one.
        return !unstaged && !biasF32;
    }
    if(stage == STAGE_DIRECT)
    {
        return unstaged;
    }
    return stage == STAGE_DIRECT_ONLY;
}

/**
 * @brief Kernel-scoped applicability of one slot's object: dtype, head-dim tile, and what the
 *        slot's kernel is built for (class, dropout, packing, dB store, bias width and
 *        staging, V heads, the reduce kernel), against the graph, with a launch grid inside
 *        its limits.
 */
template <Slot SLOT>
bool flydslSdpaBwdSplitKernelMatches(const MatchContext& context,
                                     const BoundTokens& bound,
                                     const KernelDefinition& kernel)
{
    const auto facts = readFacts(bound);
    const auto row = readRow(kernel, SLOT);
    if(!facts || !row || row->dtype != facts->dtype)
    {
        return false;
    }
    if(!servesHeadDims(*row, SLOT, facts->headDimQk, facts->headDimV))
    {
        return false;
    }
    if(declinedBySmallSqGate(*row, SLOT, context.deviceProperties.gcnArchName, facts->seqLenQ))
    {
        return false;
    }
    if constexpr(SLOT == Slot::PREP)
    {
        // The sink twin serves a graph with dSink and no other graph; a graph without one is
        // served by the plain rows, its sink already in the caller's LSE.
        if((row->sink == 1) != facts->sink)
        {
            return false;
        }
    }
    else
    {
        // A runtime-dropout object (dform rt) serves both states through rt_flags; a baked
        // one only its own.
        if(!row->runtimeDropout && (row->dropout != 0) != facts->dropout)
        {
            return false;
        }
        if(row->causal != (facts->graphClass == CLASS_CAUSAL ? 1 : 0)
           || row->hasBias != (facts->graphClass == CLASS_BIAS ? 1 : 0))
        {
            return false;
        }
        // A row reads the bias at the width it was built for, and a row built for V heads of
        // their own serves exactly the graphs that have them (`dk` on dkdv, `dq` on dq).
        if(row->biasF32 != (facts->biasF32 ? 1 : 0)
           || (row->u2Role != U2_NONE) != facts->valueHeadsDiffer)
        {
            return false;
        }
    }
    if constexpr(SLOT == Slot::DKDV)
    {
        // A packed object serves dense GQA whose packed spans fit, at a query tile the span
        // bound covers: a row that records no tile, or one above the bound, serves nothing.
        if(row->gqaPack == 1
           && (!facts->gqaPack || row->blockQ <= 0 || row->blockQ > native::PACK_MAX_BLOCK_Q))
        {
            return false;
        }
        if(row->splitQ == 1)
        {
            const bool isGfx11 = context.deviceProperties.gcnArchName.rfind("gfx11", 0) == 0;
            if(isGfx11 && row->tile == SMALL_SQ_TILE && facts->seqLenQ <= SMALL_SQ_MAX_DKDV)
            {
                return false;
            }
            const bool isGfx950 = context.deviceProperties.gcnArchName.rfind("gfx950", 0) == 0;
            const bool isGfx12 = context.deviceProperties.gcnArchName.rfind("gfx12", 0) == 0;
            const int64_t splitQRungFloor = [&]() -> int64_t {
                if(row->tile >= 512)
                {
                    return isGfx12 ? 448 : 256;
                }
                if(row->tile >= 256)
                {
                    return 128;
                }
                if(row->tile >= 128)
                {
                    return 64;
                }
                if(row->tile >= 64)
                {
                    return isGfx950 ? 32 : 16;
                }
                return 0;
            }();
            if(std::max(facts->headDimQk, facts->headDimV) <= splitQRungFloor)
            {
                return false;
            }
            const int32_t ns = native::computeSplitQ(facts->batch,
                                                     facts->numHeads,
                                                     facts->numKvHeads,
                                                     facts->numVHeads,
                                                     facts->seqLenQ,
                                                     facts->seqLenKv,
                                                     facts->headDimQk,
                                                     facts->headDimV,
                                                     row->blockQ,
                                                     row->blockKv,
                                                     facts->graphClass == CLASS_CAUSAL,
                                                     facts->dbias,
                                                     facts->dropout,
                                                     facts->isDense,
                                                     context.deviceProperties.gcnArchName,
                                                     context.deviceProperties.multiProcessorCount,
                                                     facts->windowLeft,
                                                     facts->windowRight);
            if(ns <= 1 || !gridOf(SLOT, *facts, *row, false, ns).has_value())
            {
                return false;
            }
            if(row->u2Role != U2_NONE && !gridOf(SLOT, *facts, *row, true, ns).has_value())
            {
                return false;
            }
        }
    }
    if constexpr(SLOT == Slot::DQ)
    {
        // The chunk contract: which rows serve a bias graph by how the row reads the bias.
        if(facts->graphClass == CLASS_BIAS
           && !servesBiasStage(row->biasStageResolved, facts->biasUnstaged, facts->biasF32))
        {
            return false;
        }
        // store_db 0 builds the dQ role without its dB store.
        if(facts->dbias && row->storeDb == 0)
        {
            return false;
        }
        // A broadcast dBias is summed by the reduce kernel the row names, one plane to each
        // grid row.
        if(facts->reducePlanes > 0
           && (row->reduceSymbol.empty() || facts->reducePlanes > GRID_YZ_LIMIT))
        {
            return false;
        }
        if(row->splitKv == 1)
        {
            const int32_t ns = native::computeSplitKv(facts->batch,
                                                      facts->numHeads,
                                                      facts->seqLenQ,
                                                      facts->seqLenKv,
                                                      facts->headDimQk,
                                                      facts->headDimV,
                                                      row->blockM,
                                                      facts->graphClass == CLASS_CAUSAL,
                                                      facts->graphClass == CLASS_BIAS,
                                                      facts->dropout,
                                                      facts->isDense,
                                                      context.deviceProperties.gcnArchName);
            if(ns <= 1 || !gridOf(SLOT, *facts, *row, false, ns).has_value())
            {
                return false;
            }
        }
    }
    if(!gridOf(SLOT, *facts, *row).has_value())
    {
        return false;
    }
    // The dV-only launch of a `dkdv_u2` row runs over the V heads.
    return SLOT != Slot::DKDV || row->u2Role == U2_NONE || row->splitQ == 1
           || gridOf(SLOT, *facts, *row, true).has_value();
}

// ---------------------------------------------------------------------------
// Launch values
// ---------------------------------------------------------------------------

/// Everything graph- and kernel-derived, resolved once at prepare(). Holds no reference to
/// the match context.
struct SplitPlan : native::BwdPlanCommon
{
    Slot slot = Slot::PREP;
    Grid grid;
    /// The row serves a graph whose V heads differ from K's (`u2_role` not `none`): the
    /// kernel takes `num_head_v`, and the dq slot's tail-zero launch is the V-head object.
    bool u2 = false;
    /// A `dkdv` row with `u2`: the dV-only launch's grid, over the V heads. The launch has the
    /// dK-only launch's block and arguments.
    Grid dvonlyGrid;
    /// The row fields a saved launch carries beside the problem.
    int64_t tile = 0;
    int64_t blockKv = 0;
    int64_t blockM = 0;
    std::string gridName;
    /// The prep row is the sink twin (`sink` 1): a dSink graph. Its dsink_reduce launch is
    /// one block per query head.
    bool sink = false;
    unsigned int dsinkBlockThreads = DSINK_REDUCE_THREADS;
    Grid dsinkGrid;
    bool splitQ = false;
    bool splitKv = false;
    bool useLegacySplitReduce = false;
    int32_t numSplits = 1;
    size_t dkWsBytes = 0;
    size_t dvWsBytes = 0;
    size_t dqWsBytes = 0;
    bwd::Strides splitDkStrides{};
    bwd::Strides splitDvStrides{};
    bwd::Strides splitDqStrides{};
    int64_t strideDkSplit = 0;
    int64_t strideDvSplit = 0;
    int64_t strideDqSplit = 0;
    native::SplitReduceGrid splitReduceGrid;
    native::SplitReduceGrid splitReduceDvGrid;
};

bwd::SdpaBwdProblem problemOf(const MatchContext& context)
{
    return native::matchedProblemOf(context, bwd::SPLIT_MATCH_OPTIONS, ERROR_SCOPE);
}

/// Checks the tokens graph_match bound against the layout recomputed from the graph: a
/// handler addresses the workspace by the layout, and the runtime sized and checked it by the
/// tokens, so a disagreement is a bug, not a graph.
void requireTokens(const BoundTokens& bound, const native::WorkspaceLayout& layout)
{
    const auto require = [&](std::string_view token, size_t expected) {
        const auto value = tryGetBoundInt(bound, token);
        if(!value || *value < 0 || static_cast<size_t>(*value) != expected)
        {
            native::failBadParam(ERROR_SCOPE,
                                 "workspace token '" + std::string(token) + "' is "
                                     + (value ? std::to_string(*value) : std::string("missing"))
                                     + ", the layout of the graph has " + std::to_string(expected));
        }
    };
    require(WS_BYTES_TOKEN, layout.sharedBytes);
    require(WS_SCRATCH_OFFSET_TOKEN, layout.scratchOffset);
    require(WS_DELTA_OFFSET_TOKEN, layout.delta.offset);
    require(WS_LSE_OFFSET_TOKEN, layout.lse.offset);
    if(layout.hasSinkterm)
    {
        require(WS_SINKTERM_OFFSET_TOKEN, layout.sinkterm.offset);
    }
    if(layout.uploadsSeed)
    {
        require(WS_SEED_OFFSET_TOKEN, layout.seed.offset);
    }
}

/// The plan of @p slot over a problem and the record of its kernel. The one place a plan is
/// derived, so a plan built at prepare() and one restored from saved values are the same
/// function of their inputs. @p reduceSymbol is the dq slot's reduce symbol, kept when the
/// problem's dBias is broadcast.
SplitPlan makePlan(Slot slot,
                   const bwd::SdpaBwdProblem& problem,
                   const native::Uids& uids,
                   native::ScalarOperands scalars,
                   const Row& row,
                   const GraphFacts& facts,
                   std::string_view reduceSymbol,
                   const std::string& kernelName,
                   int32_t numSplits = 1)
{
    const bool splitQ = (slot == Slot::DKDV && row.splitQ == 1);
    const bool splitKv = (slot == Slot::DQ && row.splitKv == 1);
    const auto grid = gridOf(slot, facts, row, false, numSplits);
    if(!grid)
    {
        native::failBadParam(ERROR_SCOPE,
                             "launch grid exceeds its limits for kernel '" + kernelName + "'");
    }
    SplitPlan plan;
    plan.slot = slot;
    plan.problem = problem;
    plan.uids = uids;
    plan.blockThreads = static_cast<unsigned int>(blockThreadsOf(slot, row));
    plan.grid = *grid;
    plan.u2 = row.u2Role != U2_NONE;
    plan.splitQ = splitQ;
    plan.splitKv = splitKv;
    plan.numSplits = numSplits;
    if(slot == Slot::DKDV && plan.u2)
    {
        const auto dvonlyGrid = gridOf(slot, facts, row, true, plan.numSplits);
        if(!dvonlyGrid)
        {
            native::failBadParam(ERROR_SCOPE,
                                 "dV-only launch grid exceeds its limits for kernel '" + kernelName
                                     + "'");
        }
        plan.dvonlyGrid = *dvonlyGrid;
    }
    plan.tile = row.tile;
    plan.blockKv = row.blockKv;
    plan.blockM = row.blockM;
    plan.gridName = row.grid;

    native::bindProblemOperands(plan, uids, scalars, row.tile);

    plan.workspace = native::workspaceLayout(problem, requestFor(problem));
    if(slot == Slot::PREP)
    {
        // A row of the other kind would read arguments the graph does not supply, or leave
        // the graph's dSink unwritten.
        plan.sink = row.sink == 1;
        if(plan.sink != facts.sink)
        {
            native::failBadParam(ERROR_SCOPE,
                                 "kernel '" + kernelName + "' has sink " + std::to_string(row.sink)
                                     + " but the graph " + (facts.sink ? "has" : "has no")
                                     + " dSink");
        }
        plan.dsinkGrid = {static_cast<unsigned int>(facts.numHeads), 1, 1};
    }
    if(slot == Slot::DQ && plan.workspace.reduces)
    {
        plan.reduceSymbol = std::string(reduceSymbol);
        plan.reduceGrid = native::reduceGridOf(problem, reduceVectorOf(problem));
    }
    if(slot == Slot::DQ)
    {
        plan.tailzeroMask = native::tailzeroMaskOf(problem);
        if(plan.tailzeroMask != 0)
        {
            const auto tailzeroGrid = native::tailzeroGridOf(problem);
            if(!tailzeroGrid)
            {
                native::failBadParam(ERROR_SCOPE, "the tail-zero launch grid exceeds its limits");
            }
            plan.tailzeroGrid = *tailzeroGrid;
        }
    }
    if(plan.splitQ)
    {
        const int64_t dvHeads = plan.u2 ? problem.numVHeads : problem.numKvHeads;
        const auto paddedQk = native::ceilToMultiple8(problem.headDimQk);
        const auto paddedV = native::ceilToMultiple8(problem.headDimV);
        const auto totalWs = native::splitQWorkspaceBytes(plan.numSplits,
                                                          problem.batch,
                                                          problem.numKvHeads,
                                                          dvHeads,
                                                          problem.seqLenKv,
                                                          problem.headDimQk,
                                                          problem.headDimV,
                                                          &plan.dkWsBytes,
                                                          &plan.dvWsBytes);
        if(!paddedQk || !paddedV || !totalWs)
        {
            native::failBadParam(ERROR_SCOPE, "split_q workspace size overflows");
        }
        constexpr auto INT64_MAX_SIZE = static_cast<size_t>(std::numeric_limits<int64_t>::max());
        if(plan.workspace.scratchOffset > INT64_MAX_SIZE
           || *totalWs > INT64_MAX_SIZE - plan.workspace.scratchOffset)
        {
            native::failBadParam(ERROR_SCOPE, "split_q workspace exceeds int64");
        }
        if(row.blockKv <= 0 || problem.seqLenKv <= 0)
        {
            native::failBadParam(ERROR_SCOPE, "split_q invalid key block or sequence extent");
        }
        const int64_t kvBlocks = (problem.seqLenKv - 1) / row.blockKv + 1;
        const auto addressedKvRows = bwd::detail::checkedProduct({kvBlocks, row.blockKv});
        const auto maxSpanBytes
            = addressedKvRows ? bwd::detail::checkedProduct(
                                    {*addressedKvRows, std::max(*paddedQk, *paddedV), int64_t{4}})
                              : std::optional<int64_t>{};
        if(!maxSpanBytes || *maxSpanBytes >= bwd::detail::UINT32_BYTES_LIMIT)
        {
            native::failBadParam(ERROR_SCOPE,
                                 "split_q per-head workspace exceeds 32-bit buffer span");
        }
        const auto dkHead = bwd::detail::checkedProduct({problem.seqLenKv, *paddedQk});
        const auto dkBatch = dkHead ? bwd::detail::checkedProduct({problem.numKvHeads, *dkHead})
                                    : std::optional<int64_t>{};
        const auto dkSplit = dkBatch ? bwd::detail::checkedProduct({problem.batch, *dkBatch})
                                     : std::optional<int64_t>{};
        const auto dvHead = bwd::detail::checkedProduct({problem.seqLenKv, *paddedV});
        const auto dvBatch
            = dvHead ? bwd::detail::checkedProduct({dvHeads, *dvHead}) : std::optional<int64_t>{};
        const auto dvSplit = dvBatch ? bwd::detail::checkedProduct({problem.batch, *dvBatch})
                                     : std::optional<int64_t>{};
        if(!dkSplit || !dvSplit)
        {
            native::failBadParam(ERROR_SCOPE, "split_q workspace strides overflow int64");
        }
        plan.splitDkStrides = {*dkBatch, *dkHead, *paddedQk};
        plan.splitDvStrides = {*dvBatch, *dvHead, *paddedV};
        plan.strideDkSplit = *dkSplit;
        plan.strideDvSplit = *dvSplit;

        const auto gDk = native::splitReduceGridOf(
            problem.batch, problem.numKvHeads, problem.seqLenKv, problem.headDimQk);
        const auto gDv
            = native::splitReduceGridOf(problem.batch, dvHeads, problem.seqLenKv, problem.headDimV);
        if(!gDk || !gDv)
        {
            native::failBadParam(ERROR_SCOPE, "split_reduce launch grid exceeds its limits");
        }
        plan.splitReduceGrid = *gDk;
        plan.splitReduceDvGrid = *gDv;
    }
    else if(plan.splitKv)
    {
        const auto paddedQk = native::ceilToMultiple8(problem.headDimQk);
        const auto dqWs = native::splitKvWorkspaceBytes(
            plan.numSplits, problem.batch, problem.numHeads, problem.seqLenQ, problem.headDimQk);
        if(!paddedQk || !dqWs)
        {
            native::failBadParam(ERROR_SCOPE, "split_kv workspace size overflows");
        }
        plan.dqWsBytes = *dqWs;
        constexpr auto INT64_MAX_SIZE = static_cast<size_t>(std::numeric_limits<int64_t>::max());
        if(plan.workspace.scratchOffset > INT64_MAX_SIZE
           || plan.dqWsBytes > INT64_MAX_SIZE - plan.workspace.scratchOffset)
        {
            native::failBadParam(ERROR_SCOPE, "split_kv workspace exceeds int64");
        }
        const auto dqHead = bwd::detail::checkedProduct({problem.seqLenQ, *paddedQk});
        const auto dqBatch = dqHead ? bwd::detail::checkedProduct({problem.numHeads, *dqHead})
                                    : std::optional<int64_t>{};
        const auto dqSplit = dqBatch ? bwd::detail::checkedProduct({problem.batch, *dqBatch})
                                     : std::optional<int64_t>{};
        if(!dqSplit)
        {
            native::failBadParam(ERROR_SCOPE, "split_kv workspace strides overflow int64");
        }
        plan.splitDqStrides = {*dqBatch, *dqHead, *paddedQk};
        plan.strideDqSplit = *dqSplit;

        const auto gDq = native::splitReduceGridOf(
            problem.batch, problem.numHeads, problem.seqLenQ, problem.headDimQk);
        if(!gDq)
        {
            native::failBadParam(ERROR_SCOPE, "split_reduce launch grid exceeds its limits");
        }
        plan.splitReduceGrid = *gDq;
    }
    return plan;
}

SplitPlan planFor(Slot slot,
                  const MatchContext& context,
                  const BoundTokens& bound,
                  const KernelDefinition& kernel)
{
    const auto problem = problemOf(context);

    const auto row = readRow(kernel, slot);
    if(!row)
    {
        native::failBadParam(ERROR_SCOPE,
                             "kernel '" + kernel.name + "' lacks a field of the "
                                 + std::string(slotName(slot)) + " record");
    }
    const auto facts = readFacts(bound);
    if(!facts)
    {
        native::failBadParam(ERROR_SCOPE, "the bound tokens of the graph are incomplete");
    }
    int32_t numSplits = 1;
    if(slot == Slot::DKDV && row->splitQ == 1)
    {
        numSplits = native::computeSplitQ(facts->batch,
                                          facts->numHeads,
                                          facts->numKvHeads,
                                          facts->numVHeads,
                                          facts->seqLenQ,
                                          facts->seqLenKv,
                                          facts->headDimQk,
                                          facts->headDimV,
                                          row->blockQ,
                                          row->blockKv,
                                          facts->graphClass == CLASS_CAUSAL,
                                          facts->dbias,
                                          facts->dropout,
                                          facts->isDense,
                                          context.deviceProperties.gcnArchName,
                                          context.deviceProperties.multiProcessorCount,
                                          facts->windowLeft,
                                          facts->windowRight);
        if(numSplits <= 1)
        {
            native::failBadParam(ERROR_SCOPE,
                                 "split_q kernel '" + kernel.name + "' declined by heuristic");
        }
    }
    else if(slot == Slot::DQ && row->splitKv == 1)
    {
        numSplits = native::computeSplitKv(facts->batch,
                                           facts->numHeads,
                                           facts->seqLenQ,
                                           facts->seqLenKv,
                                           facts->headDimQk,
                                           facts->headDimV,
                                           row->blockM,
                                           facts->graphClass == CLASS_CAUSAL,
                                           facts->graphClass == CLASS_BIAS,
                                           facts->dropout,
                                           facts->isDense,
                                           context.deviceProperties.gcnArchName);
        if(numSplits <= 1)
        {
            native::failBadParam(ERROR_SCOPE,
                                 "split_kv kernel '" + kernel.name + "' declined by heuristic");
        }
    }

    auto plan = makePlan(slot,
                         problem,
                         native::uidsOf(context),
                         native::scalarOperandsOf(context.graph.getTensorMap(), problem),
                         *row,
                         *facts,
                         row->reduceSymbol,
                         kernel.name,
                         numSplits);
    requireTokens(bound, plan.workspace);
    if(slot == Slot::DQ && plan.workspace.reduces && row->reduceSymbol.empty())
    {
        native::failBadParam(ERROR_SCOPE,
                             "kernel '" + kernel.name
                                 + "' serves a broadcast dBias but names no reduce kernel");
    }
    return plan;
}

/// The graph facts the launch grid reads and the dSink flag (the graph has a dSink exactly when
/// its problem names one), from a restored problem.
GraphFacts factsOf(const bwd::SdpaBwdProblem& problem)
{
    GraphFacts facts;
    facts.batch = problem.batch;
    facts.numHeads = problem.numHeads;
    facts.numKvHeads = problem.numKvHeads;
    facts.numVHeads = problem.numVHeads;
    facts.seqLenQ = problem.seqLenQ;
    facts.seqLenKv = problem.seqLenKv;
    facts.elementBytes = static_cast<int64_t>(problem.elementBytes);
    facts.sink = problem.dsinkUid != bwd::NO_UID;
    return facts;
}

/// The plan of a slot from its saved values, with no graph, bound tokens or kernel record.
/// The workspace layout, grids, window, thresholds and flags are recomputed from the restored
/// problem, and a problem that cannot be launched is refused. The `prep_sink`, dkdv and dq
/// contracts save the dSink uid (the plain `prep` contract serves only a graph without one), so
/// the restored problem places the shared `sinkterm` region, and every region after it, where
/// prepare() placed them.
template <Slot SLOT, bool SOURCES, bool DQ_U2, bool SPLIT_REDUCE = false>
SplitPlan restoredPlan(const SavedLaunchInputs& inputs)
{
    bwd::SdpaBwdProblem problem;
    native::Uids uids;
    native::ScalarOperands scalars;
    Row row;
    row.u2Role = std::string(U2_NONE);
    const int32_t numSplits = [&]() -> int32_t {
        if constexpr(SLOT == Slot::PREP)
        {
            const auto launch = [&] {
                if constexpr(SOURCES)
                {
                    if(inputs.dispatchSymbol == FLYDSL_SDPA_BWD_SPLIT_PREP_SINK_DISPATCH_SYMBOL_V3)
                    {
                        return readFlydslSdpaBwdPrepSinkV3LaunchInputs(inputs);
                    }
                    if(inputs.dispatchSymbol == FLYDSL_SDPA_BWD_SPLIT_PREP_SINK_DISPATCH_SYMBOL_V2)
                    {
                        return readFlydslSdpaBwdPrepSinkV2LaunchInputs(inputs);
                    }
                    return readFlydslSdpaBwdPrepSinkLaunchInputs(inputs);
                }
                return readFlydslSdpaBwdPrepLaunchInputs(inputs);
            }();
            problem = launch.problem;
            uids = launch.uids;
            scalars = launch.scalars;
            row.tile = launch.headDim;
            row.grid = launch.grid;
            row.sink = SOURCES ? 1 : 0;
            return 1;
        }
        else if constexpr(SLOT == Slot::DKDV)
        {
            const auto launch = [&] {
                if constexpr(SPLIT_REDUCE && SOURCES)
                {
                    return readFlydslSdpaBwdDkdvU2SplitQLaunchInputs(inputs);
                }
                else if constexpr(SPLIT_REDUCE)
                {
                    if(inputs.dispatchSymbol
                       == FLYDSL_SDPA_BWD_SPLIT_DKDV_SPLIT_Q_DISPATCH_SYMBOL_V2)
                    {
                        return readFlydslSdpaBwdDkdvSplitQV2LaunchInputs(inputs);
                    }
                    return readFlydslSdpaBwdDkdvSplitQLaunchInputs(inputs);
                }
                else if constexpr(SOURCES)
                {
                    return readFlydslSdpaBwdDkdvU2LaunchInputs(inputs);
                }
                else
                {
                    return readFlydslSdpaBwdDkdvLaunchInputs(inputs);
                }
            }();
            problem = launch.problem;
            uids = launch.uids;
            scalars = launch.scalars;
            row.tile = launch.headDim;
            row.blockThreads = launch.blockThreads;
            row.blockKv = launch.blockKv;
            row.grid = launch.grid;
            row.u2Role = std::string(SOURCES ? U2_DK : U2_NONE);
            row.splitQ = SPLIT_REDUCE ? 1 : 0;
            return SPLIT_REDUCE ? launch.numSplits : 1;
        }
        else
        {
            const auto launch = [&] {
                if constexpr(SPLIT_REDUCE)
                {
                    if(inputs.dispatchSymbol
                       == FLYDSL_SDPA_BWD_SPLIT_DQ_SPLIT_KV_DISPATCH_SYMBOL_V2)
                    {
                        return readFlydslSdpaBwdDqSplitKvV2LaunchInputs(inputs);
                    }
                    return readFlydslSdpaBwdDqSplitKvLaunchInputs(inputs);
                }
                else if constexpr(DQ_U2)
                {
                    return readFlydslSdpaBwdDqU2LaunchInputs(inputs);
                }
                else if constexpr(SOURCES)
                {
                    return readFlydslSdpaBwdDqReduceLaunchInputs(inputs);
                }
                else
                {
                    return readFlydslSdpaBwdDqLaunchInputs(inputs);
                }
            }();
            problem = launch.problem;
            uids = launch.uids;
            scalars = launch.scalars;
            row.tile = launch.headDim;
            row.blockThreads = launch.blockThreads;
            row.blockM = launch.blockM;
            row.grid = launch.grid;
            row.u2Role = std::string(DQ_U2 ? U2_DQ : U2_NONE);
            row.splitKv = SPLIT_REDUCE ? 1 : 0;
            return SPLIT_REDUCE ? launch.numSplits : 1;
        }
    }();

    // The prep launch reads the value width only; the others read both.
    const int64_t widest
        = SLOT == Slot::PREP ? problem.headDimV : std::max(problem.headDimQk, problem.headDimV);
    if(widest > row.tile)
    {
        detail::refuseBwdRestore(inputs,
                                 "the head dim " + std::to_string(widest)
                                     + " exceeds the tile head_dim " + std::to_string(row.tile)
                                     + " of the kernel");
    }

    SplitPlan plan;
    try
    {
        plan = makePlan(SLOT,
                        problem,
                        uids,
                        scalars,
                        row,
                        factsOf(problem),
                        std::string_view{},
                        "of the saved plan",
                        numSplits);
    }
    catch(const hipdnn_plugin_sdk::HipdnnPluginException& error)
    {
        if(error.getStatus() != HIPDNN_PLUGIN_STATUS_BAD_PARAM)
        {
            throw;
        }
        detail::refuseBwdRestore(inputs,
                                 "the saved problem cannot be launched: " + error.getMessage());
    }
    if constexpr(SLOT == Slot::PREP && SOURCES)
    {
        plan.dsinkBlockThreads
            = (inputs.dispatchSymbol == FLYDSL_SDPA_BWD_SPLIT_PREP_SINK_DISPATCH_SYMBOL_V1
               || inputs.dispatchSymbol == FLYDSL_SDPA_BWD_SPLIT_PREP_SINK_DISPATCH_SYMBOL_V2)
                  ? LEGACY_DSINK_REDUCE_THREADS
                  : DSINK_REDUCE_THREADS;
    }
    if constexpr(SPLIT_REDUCE)
    {
        plan.useLegacySplitReduce
            = inputs.dispatchSymbol == FLYDSL_SDPA_BWD_SPLIT_DKDV_SPLIT_Q_DISPATCH_SYMBOL_V1
              || inputs.dispatchSymbol == FLYDSL_SDPA_BWD_SPLIT_DQ_SPLIT_KV_DISPATCH_SYMBOL_V1;
    }
    const auto why = proveWorkspace(plan.workspace);
    if(!why.empty())
    {
        detail::refuseBwdRestore(inputs, "the saved problem has no provable workspace: " + why);
    }
    // The plain dq and dq_split_kv handlers launch no dBias reduce kernel: a problem that needs
    // one is a plan of the `dq_reduce` dispatch.
    if constexpr(SLOT == Slot::DQ && !SOURCES && !DQ_U2)
    {
        if(plan.workspace.reduces)
        {
            detail::refuseBwdRestore(inputs,
                                     "the saved problem has a broadcast dBias, which needs the "
                                     "reduce kernel this dispatch does not launch");
        }
    }
    return plan;
}

// ---------------------------------------------------------------------------
// Kernel argument lists
// ---------------------------------------------------------------------------

/**
 * @brief The prep kernel's arguments, in parameter order (`_PARAMS["prep"]` in
 *        `_sdpa_bwd_cdna_build.py`): 27 arguments, the offset and statistics arguments after
 *        `seqinfo_q1`.
 *
 * A pointer is 8 bytes, a count or flag 4 and a stride 8 (i64), each at its natural offset.
 * tie() is the one listing: launch passes it through, the signature reads its types, and the
 * tests' dumps serialize it.
 */
struct PrepKernargs
{
    void* o = nullptr;
    void* dO = nullptr;
    void* lse = nullptr;
    void* lseWs = nullptr;
    void* delta = nullptr;
    void* seqinfoQ0 = nullptr;
    void* seqinfoQ1 = nullptr;
    native::OffsetArgs offO;
    native::OffsetArgs offDO;
    native::StatsArgs stats;
    int32_t varlenBits = 0;
    int32_t numSeqlens = 0;
    int32_t maxSeqlenQ = 0;
    int32_t numHeadQ = 0;
    int32_t hdimVo = 0;
    bwd::Strides strideO;
    bwd::Strides strideDO;

    auto tie() const
    {
        return std::tie(o,
                        dO,
                        lse,
                        lseWs,
                        delta,
                        seqinfoQ0,
                        seqinfoQ1,
                        offO.offset,
                        offO.multiplier,
                        offDO.offset,
                        offDO.multiplier,
                        stats.offset.offset,
                        stats.offset.multiplier,
                        stats.strides.batch,
                        stats.strides.head,
                        stats.strides.seq,
                        varlenBits,
                        numSeqlens,
                        maxSeqlenQ,
                        numHeadQ,
                        hdimVo,
                        strideO.batch,
                        strideO.head,
                        strideO.seq,
                        strideDO.batch,
                        strideDO.head,
                        strideDO.seq);
    }
};

/**
 * @brief The prep sink twin's arguments (`_PARAMS["prep_sink"]`): prep's 27, then the sink
 *        and the per-row dSink term it accumulates into (fp32 `[B, Hq, Sq]`, zeroed first):
 *        29 arguments.
 */
struct PrepSinkKernargs
{
    PrepKernargs prep;
    void* sink = nullptr;
    void* sinkTerm = nullptr;

    auto tie() const
    {
        return std::tuple_cat(prep.tie(), std::tie(sink, sinkTerm));
    }
};

/// The dSink reduce kernel's arguments (`_PARAMS["dsink_reduce"]`): the per-row term, the
/// user's dSink and the extents that bound the rows it sums: 9 arguments.
struct DsinkReduceKernargs
{
    void* sinkTerm = nullptr;
    void* dSink = nullptr;
    int32_t batchSize = 0;
    void* seqinfoQ0 = nullptr;
    void* seqinfoQ1 = nullptr;
    int32_t varlenBits = 0;
    int32_t numSeqlens = 0;
    int32_t maxSeqlenQ = 0;
    int32_t numHeadQ = 0;

    auto tie() const
    {
        return std::tie(sinkTerm,
                        dSink,
                        batchSize,
                        seqinfoQ0,
                        seqinfoQ1,
                        varlenBits,
                        numSeqlens,
                        maxSeqlenQ,
                        numHeadQ);
    }
};

/// The dK/dV kernel's arguments (`_PARAMS["dkdv"]`): 61 arguments, the offset arguments after
/// `seqinfo_k1`. With @p U2, the V-head variants' (`_PARAMS["dkdv_u2"]`, the dK-only and dV-only
/// objects alike): 62, `num_head_v` right after `num_head_k`.
template <bool U2>
struct DkdvKernargsT
{
    void* q = nullptr;
    void* k = nullptr;
    void* v = nullptr;
    void* bias = nullptr;
    void* dO = nullptr;
    void* dK = nullptr;
    void* dV = nullptr;
    void* lse = nullptr;
    void* delta = nullptr;
    void* seqinfoQ0 = nullptr;
    void* seqinfoQ1 = nullptr;
    void* seqinfoK0 = nullptr;
    void* seqinfoK1 = nullptr;
    int64_t mulQ = 0;
    int64_t mulK = 0;
    native::OffsetArgs offV;
    native::OffsetArgs offDO;
    native::OffsetArgs offDK;
    native::OffsetArgs offDV;
    int32_t varlenBits = 0;
    int32_t numSeqlens = 0;
    int32_t maxSeqlenQ = 0;
    int32_t maxSeqlenK = 0;
    int32_t windowLeft = 0;
    int32_t windowRight = 0;
    void* philoxSeed = nullptr;
    void* philoxOffset1 = nullptr;
    int64_t philoxOffset2 = 0;
    int32_t idropoutP = 0;
    float dropoutScale = 1.0F;
    int32_t numHeadQ = 0;
    int32_t numHeadK = 0;
    /// Read only when @p U2.
    int32_t numHeadV = 0;
    int32_t hdimQk = 0;
    int32_t hdimVo = 0;
    float smScale = 0.0F;
    bwd::Strides strideQ;
    bwd::Strides strideK;
    bwd::Strides strideV;
    bwd::Strides strideDO;
    bwd::Strides strideDK;
    bwd::Strides strideDV;
    bwd::Strides strideB;
    int32_t rtFlags = 0;

    auto tie() const
    {
        const auto leading = std::tie(q,
                                      k,
                                      v,
                                      bias,
                                      dO,
                                      dK,
                                      dV,
                                      lse,
                                      delta,
                                      seqinfoQ0,
                                      seqinfoQ1,
                                      seqinfoK0,
                                      seqinfoK1,
                                      mulQ,
                                      mulK,
                                      offV.offset,
                                      offV.multiplier,
                                      offDO.offset,
                                      offDO.multiplier,
                                      offDK.offset,
                                      offDK.multiplier,
                                      offDV.offset,
                                      offDV.multiplier,
                                      varlenBits,
                                      numSeqlens,
                                      maxSeqlenQ,
                                      maxSeqlenK,
                                      windowLeft,
                                      windowRight,
                                      philoxSeed,
                                      philoxOffset1,
                                      philoxOffset2,
                                      idropoutP,
                                      dropoutScale,
                                      numHeadQ,
                                      numHeadK);
        const auto trailing = std::tie(hdimQk,
                                       hdimVo,
                                       smScale,
                                       strideQ.batch,
                                       strideQ.head,
                                       strideQ.seq,
                                       strideK.batch,
                                       strideK.head,
                                       strideK.seq,
                                       strideV.batch,
                                       strideV.head,
                                       strideV.seq,
                                       strideDO.batch,
                                       strideDO.head,
                                       strideDO.seq,
                                       strideDK.batch,
                                       strideDK.head,
                                       strideDK.seq,
                                       strideDV.batch,
                                       strideDV.head,
                                       strideDV.seq,
                                       strideB.batch,
                                       strideB.head,
                                       strideB.seq,
                                       rtFlags);
        if constexpr(U2)
        {
            return std::tuple_cat(leading, std::tie(numHeadV), trailing);
        }
        else
        {
            return std::tuple_cat(leading, trailing);
        }
    }
};

/// The dQ kernel's arguments (`_PARAMS["dq"]`): 59 arguments, the offset arguments after
/// `seqinfo_k1`. With @p U2, the V-head variant's (`_PARAMS["dq_u2"]`): 60, `num_head_v` right
/// after `num_head_k`.
template <bool U2>
struct DqKernargsT
{
    void* q = nullptr;
    void* k = nullptr;
    void* v = nullptr;
    void* bias = nullptr;
    void* dO = nullptr;
    void* dQ = nullptr;
    void* dBias = nullptr;
    void* lse = nullptr;
    void* delta = nullptr;
    void* seqinfoQ0 = nullptr;
    void* seqinfoQ1 = nullptr;
    void* seqinfoK0 = nullptr;
    void* seqinfoK1 = nullptr;
    int64_t mulQ = 0;
    int64_t mulK = 0;
    native::OffsetArgs offV;
    native::OffsetArgs offDO;
    native::OffsetArgs offDQ;
    int32_t varlenBits = 0;
    int32_t numSeqlens = 0;
    int32_t maxSeqlenQ = 0;
    int32_t maxSeqlenK = 0;
    int32_t windowLeft = 0;
    int32_t windowRight = 0;
    void* philoxSeed = nullptr;
    void* philoxOffset1 = nullptr;
    int64_t philoxOffset2 = 0;
    int32_t idropoutP = 0;
    float dropoutScale = 1.0F;
    int32_t numHeadQ = 0;
    int32_t numHeadK = 0;
    /// Read only when @p U2.
    int32_t numHeadV = 0;
    int32_t hdimQk = 0;
    int32_t hdimVo = 0;
    float smScale = 0.0F;
    bwd::Strides strideQ;
    bwd::Strides strideK;
    bwd::Strides strideV;
    bwd::Strides strideDO;
    bwd::Strides strideDQ;
    bwd::Strides strideB;
    bwd::Strides strideDB;
    int32_t rtFlags = 0;

    auto tie() const
    {
        const auto leading = std::tie(q,
                                      k,
                                      v,
                                      bias,
                                      dO,
                                      dQ,
                                      dBias,
                                      lse,
                                      delta,
                                      seqinfoQ0,
                                      seqinfoQ1,
                                      seqinfoK0,
                                      seqinfoK1,
                                      mulQ,
                                      mulK,
                                      offV.offset,
                                      offV.multiplier,
                                      offDO.offset,
                                      offDO.multiplier,
                                      offDQ.offset,
                                      offDQ.multiplier,
                                      varlenBits,
                                      numSeqlens,
                                      maxSeqlenQ,
                                      maxSeqlenK,
                                      windowLeft,
                                      windowRight,
                                      philoxSeed,
                                      philoxOffset1,
                                      philoxOffset2,
                                      idropoutP,
                                      dropoutScale,
                                      numHeadQ,
                                      numHeadK);
        const auto trailing = std::tie(hdimQk,
                                       hdimVo,
                                       smScale,
                                       strideQ.batch,
                                       strideQ.head,
                                       strideQ.seq,
                                       strideK.batch,
                                       strideK.head,
                                       strideK.seq,
                                       strideV.batch,
                                       strideV.head,
                                       strideV.seq,
                                       strideDO.batch,
                                       strideDO.head,
                                       strideDO.seq,
                                       strideDQ.batch,
                                       strideDQ.head,
                                       strideDQ.seq,
                                       strideB.batch,
                                       strideB.head,
                                       strideB.seq,
                                       strideDB.batch,
                                       strideDB.head,
                                       strideDB.seq,
                                       rtFlags);
        if constexpr(U2)
        {
            return std::tuple_cat(leading, std::tie(numHeadV), trailing);
        }
        else
        {
            return std::tuple_cat(leading, trailing);
        }
    }
};

using DkdvKernargs = DkdvKernargsT<false>;
using DkdvU2Kernargs = DkdvKernargsT<true>;
using DqKernargs = DqKernargsT<false>;
using DqU2Kernargs = DqKernargsT<true>;

/// The argument list of @p slot's kernel, the V-head variant's when @p u2, the sink twin's
/// (prep only) when @p sink.
struct DkdvSplitQKernargs
{
    DkdvKernargs base;
    int32_t numSplits = 1;
    int64_t strideDkSplit = 0;
    int64_t strideDvSplit = 0;

    auto tie() const
    {
        return std::tuple_cat(base.tie(), std::tie(numSplits, strideDkSplit, strideDvSplit));
    }
};

struct DkdvU2SplitQKernargs
{
    DkdvU2Kernargs base;
    int32_t numSplits = 1;
    int64_t strideDkSplit = 0;
    int64_t strideDvSplit = 0;

    auto tie() const
    {
        return std::tuple_cat(base.tie(), std::tie(numSplits, strideDkSplit, strideDvSplit));
    }
};

struct DqSplitKvKernargs
{
    DqKernargs base;
    int32_t numSplits = 1;
    int64_t strideDqSplit = 0;

    auto tie() const
    {
        return std::tuple_cat(base.tie(), std::tie(numSplits, strideDqSplit));
    }
};

const std::vector<KernelArgument>&
    signatureOfSlot(Slot slot, bool u2, bool sink = false, bool splitAxis = false)
{
    static const auto s_prep = native::signatureOf<PrepKernargs>();
    static const auto s_prepSink = native::signatureOf<PrepSinkKernargs>();
    static const auto s_dkdv = native::signatureOf<DkdvKernargs>();
    static const auto s_dkdvU2 = native::signatureOf<DkdvU2Kernargs>();
    static const auto s_dkdvSplitQ = native::signatureOf<DkdvSplitQKernargs>();
    static const auto s_dkdvU2SplitQ = native::signatureOf<DkdvU2SplitQKernargs>();
    static const auto s_dq = native::signatureOf<DqKernargs>();
    static const auto s_dqU2 = native::signatureOf<DqU2Kernargs>();
    static const auto s_dqSplitKv = native::signatureOf<DqSplitKvKernargs>();
    if(slot == Slot::PREP)
    {
        return sink ? s_prepSink : s_prep;
    }
    if(slot == Slot::DKDV)
    {
        if(splitAxis)
        {
            return u2 ? s_dkdvU2SplitQ : s_dkdvSplitQ;
        }
        return u2 ? s_dkdvU2 : s_dkdv;
    }
    if(splitAxis)
    {
        return s_dqSplitKv;
    }
    return u2 ? s_dqU2 : s_dq;
}

/// The dsink_reduce kernel's argument list.
const std::vector<KernelArgument>& dsinkReduceSignature()
{
    static const auto s_signature = native::signatureOf<DsinkReduceKernargs>();
    return s_signature;
}

// ---------------------------------------------------------------------------
// Launch arguments
// ---------------------------------------------------------------------------

struct LaunchArguments
{
    std::variant<PrepKernargs,
                 PrepSinkKernargs,
                 DkdvKernargs,
                 DkdvU2Kernargs,
                 DkdvSplitQKernargs,
                 DkdvU2SplitQKernargs,
                 DqKernargs,
                 DqU2Kernargs,
                 DqSplitKvKernargs>
        kernel;
    std::optional<native::ReduceKernargs> reduce;
    /// Set on the prep launch only: it writes the seed region the other slots read.
    std::optional<native::SeedUpload> seedUpload;
    /// Set on the dq launch when the graph needs the tail-zero launch after the kernel and
    /// the reduce.
    std::optional<native::TailzeroKernargs> tailzero;
    /// The same launch of a graph whose V heads differ from K's: the V-head object's arguments.
    std::optional<native::TailzeroHvKernargs> tailzeroHv;
    /// Set on the prep launch of a graph with dSink: the launch that sums the twin's per-row
    /// term into dSink, after the twin.
    std::optional<DsinkReduceKernargs> dsink;
    using SplitReduceArgs
        = std::variant<native::SplitReduceKernargs, native::LegacySplitReduceKernargs>;
    std::optional<SplitReduceArgs> splitReduce;
    std::optional<SplitReduceArgs> splitReduceDv;
};

LaunchArguments::SplitReduceArgs makeSplitReduceArgs(bool legacy,
                                                     void* ws,
                                                     void* out,
                                                     int32_t numSplits,
                                                     int32_t numBatch,
                                                     int32_t numHead,
                                                     int32_t seqlen,
                                                     int32_t hdim,
                                                     int64_t strideWsSplit,
                                                     const bwd::Strides& wsStrides,
                                                     const bwd::Strides& strideOut,
                                                     void* seqinfo0,
                                                     void* seqinfo1,
                                                     int32_t varlenBits,
                                                     native::OffsetArgs offOut)
{
    const auto fillCommon = [&](auto& r) {
        r.ws = ws;
        r.out = out;
        r.numSplits = numSplits;
        r.numBatch = numBatch;
        r.numHead = numHead;
        r.seqlen = seqlen;
        r.hdim = hdim;
        r.strideWsSplit = strideWsSplit;
        r.strideWsBatch = wsStrides.batch;
        r.strideWsHead = wsStrides.head;
        r.strideWsSeq = wsStrides.seq;
        r.strideOut = strideOut;
    };
    if(legacy)
    {
        native::LegacySplitReduceKernargs r;
        fillCommon(r);
        return r;
    }
    native::SplitReduceKernargs r;
    fillCommon(r);
    r.seqinfo0 = seqinfo0;
    r.seqinfo1 = seqinfo1;
    r.varlenBits = varlenBits;
    r.offOut = offOut;
    return r;
}

/// Every argument of the launch, from the plan and the execute-time buffers; touches no
/// device. @p workspace is the caller's unshifted base: every region is at the offset
/// plan.workspace says.
LaunchArguments launchArguments(const SplitPlan& plan,
                                const hipdnnPluginDeviceBuffer_t* deviceBuffers,
                                uint32_t numDeviceBuffers,
                                void* workspace)
{
    const auto& problem = plan.problem;
    const auto& layout = plan.workspace;
    native::requireWorkspace(layout, workspace);
    const auto buffer = [&](int64_t uid) {
        return hipdnn_plugin_sdk::findDeviceBuffer(uid, deviceBuffers, numDeviceBuffers).ptr;
    };
    const int64_t vector
        = bwd::detail::REQUIRED_ALIGNMENT_BYTES / static_cast<int64_t>(problem.elementBytes);
    const auto pitch = [&](const bwd::Strides& strides, int64_t rows, int64_t headDim) {
        return native::rowPitchStrides(strides, rows, headDim, vector);
    };

    // A tensor the graph does not use is passed as O, as the harness does.
    void* const unused = buffer(plan.uids.o);
    void* const delta = native::inWorkspace(workspace, layout.delta.offset);
    void* const lseWorkspace = native::inWorkspace(workspace, layout.lse.offset);

    LaunchArguments arguments;
    if(plan.slot == Slot::PREP)
    {
        PrepKernargs prep;
        prep.o = unused;
        prep.dO = buffer(plan.uids.dO);
        // The raw statistics of the forward: the kernel writes LSE' with -inf turned into +inf.
        prep.lse = buffer(plan.uids.stats);
        prep.lseWs = lseWorkspace;
        prep.delta = delta;
        // Unread slots stay O, as the harness passes them; a padded graph's lengths are its
        // `seq_len_q` / `seq_len_kv` tensors, and nothing is packed (num_seqlens stays 0). A
        // dense tensor passes a null offset array and multiplier 0.
        prep.seqinfoQ0 = problem.paddingMask ? buffer(problem.seqLenQUid) : unused;
        prep.seqinfoQ1 = native::offsetArgsOf(problem.ragged.q, buffer).offset;
        prep.offO = native::offsetArgsOf(problem.ragged.o, buffer);
        prep.offDO = native::offsetArgsOf(problem.ragged.dO, buffer);
        prep.stats = native::statsArgsOf(problem, buffer);
        prep.varlenBits = plan.varlenBits;
        prep.numSeqlens = 0;
        prep.maxSeqlenQ = toInt32(problem.seqLenQ, "seqlen_q");
        prep.numHeadQ = toInt32(problem.numHeads, "num_head_q");
        prep.hdimVo = toInt32(problem.headDimV, "hdim_vo");
        prep.strideO = pitch(problem.o, problem.seqLenQ, problem.headDimV);
        prep.strideDO = pitch(problem.dO, problem.seqLenQ, problem.headDimV);
        if(plan.sink)
        {
            if(problem.dsinkUid == bwd::NO_UID || !layout.hasSinkterm)
            {
                native::failBadParam(ERROR_SCOPE,
                                     "a sink twin row was chosen for a graph without dSink");
            }
            if(problem.sinkDtype == data_objects::DataType::FLOAT)
            {
                prep.varlenBits |= native::VARLEN_SINK_F32;
            }
            void* const sinkTerm = native::inWorkspace(workspace, layout.sinkterm.offset);
            arguments.kernel = PrepSinkKernargs{prep, buffer(problem.sinkUid), sinkTerm};
            DsinkReduceKernargs dsink;
            dsink.sinkTerm = sinkTerm;
            dsink.dSink = buffer(problem.dsinkUid);
            dsink.batchSize = toInt32(problem.batch, "batch");
            dsink.seqinfoQ0 = prep.seqinfoQ0;
            dsink.seqinfoQ1 = prep.seqinfoQ1;
            dsink.varlenBits = prep.varlenBits;
            dsink.numSeqlens = prep.numSeqlens;
            dsink.maxSeqlenQ = prep.maxSeqlenQ;
            dsink.numHeadQ = prep.numHeadQ;
            arguments.dsink = dsink;
        }
        else
        {
            arguments.kernel = prep;
        }
        const auto seed = native::bindSeed(
            problem, layout, plan.scalars, deviceBuffers, numDeviceBuffers, workspace, unused);
        arguments.seedUpload = seed.upload;
        return arguments;
    }

    const auto seed = native::bindSeed(
        problem, layout, plan.scalars, deviceBuffers, numDeviceBuffers, workspace, unused);
    void* const bias = problem.biasUid != bwd::NO_UID ? buffer(problem.biasUid) : unused;
    const bwd::Strides strideB
        = problem.biasUid != bwd::NO_UID ? problem.biasStrides : bwd::Strides{};
    const int32_t idropoutP = problem.seedForm != bwd::SeedForm::NONE ? plan.dropoutThreshold : 0;
    const float dropoutScale = problem.seedForm != bwd::SeedForm::NONE ? plan.dropoutScale : 1.0F;
    const float smScale
        = native::resolveScale(problem, plan.scalars, deviceBuffers, numDeviceBuffers);
    const auto strideQ = pitch(problem.q, problem.seqLenQ, problem.headDimQk);
    const auto strideK = pitch(problem.k, problem.seqLenKv, problem.headDimQk);
    const auto strideV = pitch(problem.v, problem.seqLenKv, problem.headDimV);
    const auto strideDO = pitch(problem.dO, problem.seqLenQ, problem.headDimV);

    if(plan.slot == Slot::DKDV)
    {
        const auto dkdvArguments = [&](auto d) {
            d.q = buffer(plan.uids.q);
            d.k = buffer(plan.uids.k);
            d.v = buffer(plan.uids.v);
            d.bias = bias;
            d.dO = buffer(plan.uids.dO);
            d.dK = buffer(plan.uids.dK);
            d.dV = buffer(plan.uids.dV);
            d.lse = lseWorkspace;
            d.delta = delta;
            d.seqinfoQ0 = problem.paddingMask ? buffer(problem.seqLenQUid) : unused;
            d.seqinfoK0 = problem.paddingMask ? buffer(problem.seqLenKvUid) : unused;
            d.seqinfoQ1 = native::offsetArgsOf(problem.ragged.q, buffer).offset;
            d.seqinfoK1 = native::offsetArgsOf(problem.ragged.k, buffer).offset;
            d.mulQ = problem.ragged.q.multiplier;
            d.mulK = problem.ragged.k.multiplier;
            d.offV = native::offsetArgsOf(problem.ragged.v, buffer);
            d.offDO = native::offsetArgsOf(problem.ragged.dO, buffer);
            d.offDK = native::offsetArgsOf(problem.ragged.dK, buffer);
            d.offDV = native::offsetArgsOf(problem.ragged.dV, buffer);
            d.varlenBits = plan.varlenBits;
            d.numSeqlens = 0;
            d.maxSeqlenQ = toInt32(problem.seqLenQ, "seqlen_q");
            d.maxSeqlenK = toInt32(problem.seqLenKv, "seqlen_k");
            d.windowLeft = plan.window.left;
            d.windowRight = plan.window.right;
            d.philoxSeed = seed.seed;
            d.philoxOffset1 = seed.offset;
            d.philoxOffset2 = 0;
            d.idropoutP = idropoutP;
            d.dropoutScale = dropoutScale;
            d.numHeadQ = toInt32(problem.numHeads, "num_head_q");
            d.numHeadK = toInt32(problem.numKvHeads, "num_head_k");
            d.hdimQk = toInt32(problem.headDimQk, "hdim_qk");
            d.hdimVo = toInt32(problem.headDimV, "hdim_vo");
            d.smScale = smScale;
            d.strideQ = strideQ;
            d.strideK = strideK;
            d.strideV = strideV;
            d.strideDO = strideDO;
            d.strideDK = pitch(problem.dK, problem.seqLenKv, problem.headDimQk);
            d.strideDV = pitch(problem.dV, problem.seqLenKv, problem.headDimV);
            d.strideB = strideB;
            d.rtFlags = plan.runtimeFlags;
            return d;
        };
        if(plan.splitQ)
        {
            if(workspace == nullptr)
            {
                native::failBadParam(ERROR_SCOPE, "split_q needs a workspace");
            }
            void* const dkWs = native::inWorkspace(workspace, layout.scratchOffset);
            void* const dvWs = native::inWorkspace(
                workspace, layout.scratchOffset + native::alignedUp(plan.dkWsBytes));
            const int64_t strideDkSplit = plan.strideDkSplit;
            const int64_t strideDvSplit = plan.strideDvSplit;
            const bwd::Strides wsDkStrides = plan.splitDkStrides;
            const bwd::Strides wsDvStrides = plan.splitDvStrides;
            if(plan.u2)
            {
                auto d = dkdvArguments(DkdvU2Kernargs{});
                d.numHeadV = toInt32(problem.numVHeads, "num_head_v");
                d.dK = dkWs;
                d.dV = dvWs;
                d.offDK = {};
                d.offDV = {};
                d.strideDK = wsDkStrides;
                d.strideDV = wsDvStrides;
                arguments.kernel
                    = DkdvU2SplitQKernargs{d, plan.numSplits, strideDkSplit, strideDvSplit};
            }
            else
            {
                auto d = dkdvArguments(DkdvKernargs{});
                d.dK = dkWs;
                d.dV = dvWs;
                d.offDK = {};
                d.offDV = {};
                d.strideDK = wsDkStrides;
                d.strideDV = wsDvStrides;
                arguments.kernel
                    = DkdvSplitQKernargs{d, plan.numSplits, strideDkSplit, strideDvSplit};
            }

            void* const seqinfoK0 = (!plan.useLegacySplitReduce && problem.paddingMask)
                                        ? buffer(problem.seqLenKvUid)
                                        : unused;
            void* const seqinfoK1 = plan.useLegacySplitReduce
                                        ? unused
                                        : native::offsetArgsOf(problem.ragged.k, buffer).offset;
            const int32_t kVarlenBits
                = plan.useLegacySplitReduce ? 0 : ((plan.varlenBits >> 8) & 0xFF);
            const int32_t numBatch = toInt32(problem.batch, "batch");
            const int32_t numHeadK = toInt32(problem.numKvHeads, "num_head_k");
            const int32_t numHeadV = plan.u2 ? toInt32(problem.numVHeads, "num_head_v") : numHeadK;
            const int32_t seqlenK = toInt32(problem.seqLenKv, "seqlen_k");
            const native::OffsetArgs offDK = plan.useLegacySplitReduce
                                                 ? native::OffsetArgs{}
                                                 : native::offsetArgsOf(problem.ragged.dK, buffer);
            const native::OffsetArgs offDV = plan.useLegacySplitReduce
                                                 ? native::OffsetArgs{}
                                                 : native::offsetArgsOf(problem.ragged.dV, buffer);

            arguments.splitReduce
                = makeSplitReduceArgs(plan.useLegacySplitReduce,
                                      dkWs,
                                      buffer(plan.uids.dK),
                                      plan.numSplits,
                                      numBatch,
                                      numHeadK,
                                      seqlenK,
                                      toInt32(problem.headDimQk, "hdim_qk"),
                                      strideDkSplit,
                                      wsDkStrides,
                                      pitch(problem.dK, problem.seqLenKv, problem.headDimQk),
                                      seqinfoK0,
                                      seqinfoK1,
                                      kVarlenBits,
                                      offDK);
            arguments.splitReduceDv
                = makeSplitReduceArgs(plan.useLegacySplitReduce,
                                      dvWs,
                                      buffer(plan.uids.dV),
                                      plan.numSplits,
                                      numBatch,
                                      numHeadV,
                                      seqlenK,
                                      toInt32(problem.headDimV, "hdim_vo"),
                                      strideDvSplit,
                                      wsDvStrides,
                                      pitch(problem.dV, problem.seqLenKv, problem.headDimV),
                                      seqinfoK0,
                                      seqinfoK1,
                                      kVarlenBits,
                                      offDV);
        }
        else if(plan.u2)
        {
            auto d = dkdvArguments(DkdvU2Kernargs{});
            d.numHeadV = toInt32(problem.numVHeads, "num_head_v");
            arguments.kernel = d;
        }
        else
        {
            arguments.kernel = dkdvArguments(DkdvKernargs{});
        }
        return arguments;
    }

    const auto dqArguments = [&](auto d) {
        d.q = buffer(plan.uids.q);
        d.k = buffer(plan.uids.k);
        d.v = buffer(plan.uids.v);
        d.bias = bias;
        d.dO = buffer(plan.uids.dO);
        d.dQ = buffer(plan.uids.dQ);
        d.lse = lseWorkspace;
        d.delta = delta;
        d.seqinfoQ0 = problem.paddingMask ? buffer(problem.seqLenQUid) : unused;
        d.seqinfoK0 = problem.paddingMask ? buffer(problem.seqLenKvUid) : unused;
        d.seqinfoQ1 = native::offsetArgsOf(problem.ragged.q, buffer).offset;
        d.seqinfoK1 = native::offsetArgsOf(problem.ragged.k, buffer).offset;
        d.mulQ = problem.ragged.q.multiplier;
        d.mulK = problem.ragged.k.multiplier;
        d.offV = native::offsetArgsOf(problem.ragged.v, buffer);
        d.offDO = native::offsetArgsOf(problem.ragged.dO, buffer);
        d.offDQ = native::offsetArgsOf(problem.ragged.dQ, buffer);
        d.varlenBits = plan.varlenBits;
        d.numSeqlens = 0;
        d.maxSeqlenQ = toInt32(problem.seqLenQ, "seqlen_q");
        d.maxSeqlenK = toInt32(problem.seqLenKv, "seqlen_k");
        d.windowLeft = plan.window.left;
        d.windowRight = plan.window.right;
        d.philoxSeed = seed.seed;
        d.philoxOffset1 = seed.offset;
        d.philoxOffset2 = 0;
        d.idropoutP = idropoutP;
        d.dropoutScale = dropoutScale;
        d.numHeadQ = toInt32(problem.numHeads, "num_head_q");
        d.numHeadK = toInt32(problem.numKvHeads, "num_head_k");
        d.hdimQk = toInt32(problem.headDimQk, "hdim_qk");
        d.hdimVo = toInt32(problem.headDimV, "hdim_vo");
        d.smScale = smScale;
        d.strideQ = strideQ;
        d.strideK = strideK;
        d.strideV = strideV;
        d.strideDO = strideDO;
        d.strideDQ = pitch(problem.dQ, problem.seqLenQ, problem.headDimQk);
        d.strideB = strideB;
        d.rtFlags = plan.runtimeFlags;

        // dBias: none requested leaves DB as O over zero strides, with which the kernel drops
        // every store; a broadcast one lands in the scratch region and is summed after; any other
        // is written in place.
        d.dBias = unused;
        if(problem.dbiasUid != bwd::NO_UID)
        {
            if(layout.reduces)
            {
                d.dBias = native::inWorkspace(workspace, layout.dbias.offset);
                d.strideDB = layout.dbiasStrides;
                arguments.reduce
                    = native::reduceKernargsOf(problem, layout, d.dBias, buffer(problem.dbiasUid));
            }
            else
            {
                d.dBias = buffer(problem.dbiasUid);
                d.strideDB = problem.dbiasStrides;
                // The kernel bounds dB by Sq * stride_seq_q, so a zero row stride (a unit Sq)
                // drops every store: the row pitch stands in.
                if(d.strideDB.seq == 0)
                {
                    d.strideDB.seq = problem.seqLenKv;
                }
            }
        }
        if(plan.tailzeroMask != 0)
        {
            const auto tailzeroOf = [&](auto hv) {
                return native::tailzeroKernargsOf<decltype(hv)::value>(problem,
                                                                       buffer(plan.uids.dQ),
                                                                       buffer(plan.uids.dK),
                                                                       buffer(plan.uids.dV),
                                                                       buffer(problem.seqLenQUid),
                                                                       buffer(problem.seqLenKvUid));
            };
            if(plan.u2)
            {
                arguments.tailzeroHv = tailzeroOf(std::true_type{});
            }
            else
            {
                arguments.tailzero = tailzeroOf(std::false_type{});
            }
        }
        return d;
    };
    if(plan.u2)
    {
        auto d = dqArguments(DqU2Kernargs{});
        d.numHeadV = toInt32(problem.numVHeads, "num_head_v");
        arguments.kernel = d;
    }
    else if(plan.splitKv)
    {
        if(workspace == nullptr)
        {
            native::failBadParam(ERROR_SCOPE, "split_kv needs a workspace");
        }
        auto d = dqArguments(DqKernargs{});
        void* const dqWs = native::inWorkspace(workspace, layout.scratchOffset);
        d.dQ = dqWs;
        d.offDQ = {};
        d.strideDQ = plan.splitDqStrides;
        const int64_t strideDqSplit = plan.strideDqSplit;
        arguments.kernel = DqSplitKvKernargs{d, plan.numSplits, strideDqSplit};

        void* const seqinfoQ0 = (!plan.useLegacySplitReduce && problem.paddingMask)
                                    ? buffer(problem.seqLenQUid)
                                    : unused;
        void* const seqinfoQ1 = plan.useLegacySplitReduce
                                    ? unused
                                    : native::offsetArgsOf(problem.ragged.q, buffer).offset;
        const int32_t qVarlenBits = plan.useLegacySplitReduce ? 0 : (plan.varlenBits & 0xFF);
        const native::OffsetArgs offDQ = plan.useLegacySplitReduce
                                             ? native::OffsetArgs{}
                                             : native::offsetArgsOf(problem.ragged.dQ, buffer);
        arguments.splitReduce
            = makeSplitReduceArgs(plan.useLegacySplitReduce,
                                  dqWs,
                                  buffer(plan.uids.dQ),
                                  plan.numSplits,
                                  toInt32(problem.batch, "batch"),
                                  toInt32(problem.numHeads, "num_head_q"),
                                  toInt32(problem.seqLenQ, "seqlen_q"),
                                  toInt32(problem.headDimQk, "hdim_qk"),
                                  strideDqSplit,
                                  d.strideDQ,
                                  pitch(problem.dQ, problem.seqLenQ, problem.headDimQk),
                                  seqinfoQ0,
                                  seqinfoQ1,
                                  qVarlenBits,
                                  offDQ);
    }
    else
    {
        arguments.kernel = dqArguments(DqKernargs{});
    }
    return arguments;
}

// ---------------------------------------------------------------------------
// Dispatch
// ---------------------------------------------------------------------------

using LaunchRecord = native::LaunchRecord;

/// The slot's kernel, the dV-only kernel of a `dkdv_u2` row, the reduce and tail-zero kernels
/// when the graph needs them, the dSink reduce kernel of a sink twin, and the plan.
class PreparedFlydslSdpaBwdSplit : public IngestorPreparedDispatch
{
public:
    /// @param primaryLaunch The launch name of the slot's kernel when the dispatch also launches
    ///        the dV-only, reduce, tail-zero or dSink reduce kernel. Without them the slot's
    ///        kernel is the only launch, and unnamed.
    PreparedFlydslSdpaBwdSplit(SplitPlan plan,
                               IngestorKernelCode code,
                               LaunchRecord record,
                               std::optional<IngestorKernelCode> dvonlyCode,
                               std::optional<LaunchRecord> dvonlyRecord,
                               std::optional<IngestorKernelCode> reduceCode,
                               std::optional<LaunchRecord> reduceRecord,
                               std::optional<IngestorKernelCode> tailzeroCode,
                               std::optional<LaunchRecord> tailzeroRecord,
                               std::optional<IngestorKernelCode> dsinkCode,
                               std::optional<LaunchRecord> dsinkRecord,
                               std::string primaryLaunch,
                               std::optional<IngestorKernelCode> splitReduceCode = std::nullopt,
                               std::optional<LaunchRecord> splitReduceRecord = std::nullopt,
                               std::optional<IngestorKernelCode> splitReduceDvCode = std::nullopt)
        : _plan(std::move(plan))
        , _code(std::move(code))
        , _record(std::move(record))
        , _dvonly(std::move(dvonlyCode))
        , _dvonlyRecord(std::move(dvonlyRecord))
        , _reduce(std::move(reduceCode))
        , _reduceRecord(std::move(reduceRecord))
        , _tailzero(std::move(tailzeroCode))
        , _tailzeroRecord(std::move(tailzeroRecord))
        , _dsink(std::move(dsinkCode))
        , _dsinkRecord(std::move(dsinkRecord))
        , _primaryLaunch(std::move(primaryLaunch))
        , _splitReduce(std::move(splitReduceCode))
        , _splitReduceRecord(std::move(splitReduceRecord))
        , _splitReduceDv(std::move(splitReduceDvCode))
    {
    }

    bool hasDvonly() const
    {
        return _dvonly.has_value();
    }

    compilation::IRunnableKernel& dvonlyForStream(hipStream_t stream) const
    {
        return _dvonly->kernelForStream(stream);
    }

    const SplitPlan& plan() const
    {
        return _plan;
    }

    compilation::IRunnableKernel& kernelForStream(hipStream_t stream) const
    {
        return _code.kernelForStream(stream);
    }

    compilation::IRunnableKernel& reduceForStream(hipStream_t stream) const
    {
        return _reduce->kernelForStream(stream);
    }

    compilation::IRunnableKernel& tailzeroForStream(hipStream_t stream) const
    {
        return _tailzero->kernelForStream(stream);
    }

    compilation::IRunnableKernel& dsinkForStream(hipStream_t stream) const
    {
        return _dsink->kernelForStream(stream);
    }
    compilation::IRunnableKernel& splitReduceForStream(hipStream_t stream) const
    {
        return _splitReduce->kernelForStream(stream);
    }

    compilation::IRunnableKernel& splitReduceDvForStream(hipStream_t stream) const
    {
        return _splitReduceDv->kernelForStream(stream);
    }

    const IngestorKernelCode& kernelCode() const override
    {
        return _code;
    }

    std::vector<IngestorLaunchedKernel> launchedKernels() const override
    {
        return native::launchedKernelsOf(
            _primaryLaunch,
            _code,
            _record,
            {{DVONLY_LAUNCH, &_dvonly, &_dvonlyRecord},
             {REDUCE_LAUNCH, &_reduce, &_reduceRecord},
             {TAILZERO_LAUNCH, &_tailzero, &_tailzeroRecord},
             {DSINK_REDUCE_LAUNCH, &_dsink, &_dsinkRecord},
             {native::SPLIT_REDUCE_LAUNCH, &_splitReduce, &_splitReduceRecord}});
    }

    /// The scalars the slot's launch resolves at execute: the seed and offset, and for every
    /// slot but prep the scale.
    std::vector<int64_t> userSuppliedPassByValueUids() const override
    {
        return native::userSuppliedUidsOf(_plan.scalars, _plan.slot != Slot::PREP);
    }

private:
    SplitPlan _plan;
    IngestorKernelCode _code;
    LaunchRecord _record;
    std::optional<IngestorKernelCode> _dvonly;
    std::optional<LaunchRecord> _dvonlyRecord;
    std::optional<IngestorKernelCode> _reduce;
    std::optional<LaunchRecord> _reduceRecord;
    std::optional<IngestorKernelCode> _tailzero;
    std::optional<LaunchRecord> _tailzeroRecord;
    std::optional<IngestorKernelCode> _dsink;
    std::optional<LaunchRecord> _dsinkRecord;
    std::string _primaryLaunch;
    std::optional<IngestorKernelCode> _splitReduce;
    std::optional<LaunchRecord> _splitReduceRecord;
    std::optional<IngestorKernelCode> _splitReduceDv;
};

/**
 * @brief The native dispatch behind one slot's UDD: reports the slot's scratch, and launches
 *        the slot's kernel; prep first uploads the seed, dkdv of a `dkdv_u2` row follows its
 *        dK-only kernel with the dV-only one, dq follows its kernel with the reduce kernel
 *        when the graph's dBias is broadcast and the tail-zero kernel when the graph pads and
 *        some gradient output is dense (native::tailzeroMaskOf).
 *
 * Launches per dispatch, each in the `sources` of its rows: `dq` carries `dq` and `tailzero`;
 * `dq_reduce` carries `dq`, `dbias_reduce` and `tailzero`, each built from its own entry;
 * `dkdv_u2` carries `dkdv` and `dvonly`; `dq_u2` carries `dq` and `tailzero`; `prep_sink` carries
 * `prep` and `dsink_reduce`; `prep` and `dkdv` carry one kernel. The plain `dq` dispatch serves
 * the rows that name no reduce kernel and refuses one that does.
 *
 * With @p SOURCES on prep the dispatch serves the sink twin rows of a graph with dSink: the
 * launches are `prep` (the twin) and `dsink_reduce`, after a memset of the workspace's dSink
 * term; the plain prep dispatch refuses a twin row and this one refuses any other. With
 * @p SOURCES on dq the dispatch is `dq_reduce`, on dkdv `dkdv_u2` (dK-only and dV-only
 * launches).
 *
 * With @p DQ_U2 (dq only) the dispatch serves the rows of `u2_role` `dq`, whose launches are
 * the V-head dQ kernel and the V-head tail-zero kernel; the standard dq dispatches refuse
 * such a row and `dq_u2` refuses any other.
 *
 * Every handler, `prep_sink`, `dkdv_u2` and `dq_u2` included, saves and restores all its
 * launches (supportsSavingAllLaunches()), under the `.v1` contract of its dispatch
 * (FlydslSdpaBwdLaunchValues.hpp). A stage that makes more than one launch saves each under its
 * name (`prep` and `dsink_reduce`; `dkdv` and `dvonly`; `dq` with `dbias_reduce` and `tailzero`
 * as the problem needs them); every other stage saves its one kernel under the empty launch
 * name. The `prep_sink` contract also saves the sink and dSink uids; the memset of the dSink
 * term, the workspace layout and the `dsink_reduce` grid are recomputed on restore.
 */
template <Slot SLOT, bool SOURCES = false, bool DQ_U2 = false, bool SPLIT_REDUCE = false>
class FlydslSdpaBwdSplitDispatchHandler : public IKernelDispatchHandler<Handle>
{
public:
    FlydslSdpaBwdSplitDispatchHandler(const compilation::IKernelCompiler& kernelCompiler,
                                      const compilation::KpackKernelLoader& kpackLoader)
        : _kernelCompiler(kernelCompiler)
        , _kpackLoader(kpackLoader)
    {
        static_assert(!DQ_U2 || (SLOT == Slot::DQ && !SOURCES), "dq_u2 is a dq dispatch");
    }

    std::set<std::string> launchNames() const override
    {
        if constexpr(SLOT == Slot::PREP && SOURCES)
        {
            return {std::string(PREP_LAUNCH), std::string(DSINK_REDUCE_LAUNCH)};
        }
        if constexpr(SLOT == Slot::DKDV && SOURCES && SPLIT_REDUCE)
        {
            return {std::string(DKDV_LAUNCH),
                    std::string(DVONLY_LAUNCH),
                    std::string(native::SPLIT_REDUCE_LAUNCH)};
        }
        if constexpr(SLOT == Slot::DKDV && SOURCES)
        {
            return {std::string(DKDV_LAUNCH), std::string(DVONLY_LAUNCH)};
        }
        if constexpr(SLOT == Slot::DKDV && SPLIT_REDUCE)
        {
            return {std::string(DKDV_LAUNCH), std::string(native::SPLIT_REDUCE_LAUNCH)};
        }
        if constexpr(SLOT == Slot::DQ)
        {
            std::set<std::string> names{std::string(DQ_LAUNCH), std::string(TAILZERO_LAUNCH)};
            if constexpr(SOURCES)
            {
                names.insert(std::string(REDUCE_LAUNCH));
            }
            if constexpr(SPLIT_REDUCE)
            {
                names.insert(std::string(native::SPLIT_REDUCE_LAUNCH));
            }
            return names;
        }
        return {};
    }

    /// The scratch of this slot only; the shared region is the graph match's `ws.bytes`.
    size_t workspaceBytes(const MatchContext& context,
                          const BoundTokens& /*bound*/,
                          const KernelDefinition& kernel) const override
    {
        if constexpr(SLOT == Slot::DKDV && SPLIT_REDUCE)
        {
            const auto problem = problemOf(context);
            const auto row = readRow(kernel, SLOT);
            if(!row)
            {
                return 0;
            }
            const int32_t ns = native::computeSplitQ(problem.batch,
                                                     problem.numHeads,
                                                     problem.numKvHeads,
                                                     problem.numVHeads,
                                                     problem.seqLenQ,
                                                     problem.seqLenKv,
                                                     problem.headDimQk,
                                                     problem.headDimV,
                                                     row->blockQ,
                                                     row->blockKv,
                                                     problem.masked,
                                                     problem.dbiasUid != bwd::NO_UID,
                                                     problem.dropoutP > 0.0F,
                                                     !problem.ragged.any() && !problem.paddingMask,
                                                     context.deviceProperties.gcnArchName,
                                                     context.deviceProperties.multiProcessorCount,
                                                     problem.windowLeft,
                                                     problem.windowRight);
            if(ns <= 1)
            {
                return 0;
            }
            return native::splitQWorkspaceBytes(ns,
                                                problem.batch,
                                                problem.numKvHeads,
                                                SOURCES ? problem.numVHeads : problem.numKvHeads,
                                                problem.seqLenKv,
                                                problem.headDimQk,
                                                problem.headDimV)
                .value_or(0);
        }
        if constexpr(SLOT == Slot::DQ)
        {
            const auto problem = problemOf(context);
            if constexpr(SPLIT_REDUCE)
            {
                const auto row = readRow(kernel, SLOT);
                if(!row)
                {
                    return 0;
                }
                const int32_t ns
                    = native::computeSplitKv(problem.batch,
                                             problem.numHeads,
                                             problem.seqLenQ,
                                             problem.seqLenKv,
                                             problem.headDimQk,
                                             problem.headDimV,
                                             row->blockM,
                                             problem.masked,
                                             problem.biasUid != bwd::NO_UID,
                                             problem.dropoutP > 0.0F,
                                             !problem.ragged.any() && !problem.paddingMask,
                                             context.deviceProperties.gcnArchName);
                if(ns <= 1)
                {
                    return 0;
                }
                return native::splitKvWorkspaceBytes(
                           ns, problem.batch, problem.numHeads, problem.seqLenQ, problem.headDimQk)
                    .value_or(0);
            }
            const auto layout = native::workspaceLayout(problem, requestFor(problem));
            return layout.reduces ? layout.dbias.bytes : 0;
        }
        return 0;
    }

    std::unique_ptr<PreparedDispatch> prepare(const MatchContext& context,
                                              const BoundTokens& bound,
                                              const KernelDefinition& kernel) const override
    {
        auto plan = planFor(SLOT, context, bound, kernel);

        // Every launch's definition is resolved, and the reduce and tail-zero launches'
        // argument lists checked, before any code object loads, so a row that lacks a launch
        // or disagrees on an ABI fails on the host whatever the state of the archive.
        [[maybe_unused]] const bool reduces = !plan.reduceSymbol.empty();
        [[maybe_unused]] const bool zeroesTails = plan.tailzeroMask != 0;
        const auto& slotSignature = signatureOfSlot(SLOT, plan.u2, plan.sink, SPLIT_REDUCE);
        std::optional<KernelDefinition> dqLaunch;
        std::optional<KernelDefinition> dkLaunch;
        std::optional<KernelDefinition> dvonlyKernel;
        std::optional<KernelDefinition> reduceKernel;
        std::optional<KernelDefinition> tailzeroKernel;
        std::optional<KernelDefinition> prepLaunch;
        std::optional<KernelDefinition> dsinkKernel;
        std::optional<KernelDefinition> splitReduceKernel;
        if constexpr(SLOT == Slot::PREP)
        {
            // A twin row is launched by the `prep_sink` dispatch and no other.
            if(plan.sink != SOURCES)
            {
                native::failBadParam(ERROR_SCOPE,
                                     "kernel '" + kernel.name + "' has sink "
                                         + (plan.sink ? "1" : "0") + " but is dispatched by the "
                                         + (SOURCES ? "prep_sink" : "prep") + " handler");
            }
            if constexpr(SOURCES)
            {
                prepLaunch = launchKernelDefinition(kernel, std::string(PREP_LAUNCH));
                dsinkKernel = launchKernelDefinition(kernel, std::string(DSINK_REDUCE_LAUNCH));
                requireSignatureMatch(dsinkKernel->source.signature,
                                      dsinkReduceSignature(),
                                      dsinkKernel->source.symbol,
                                      describeDescriptor("kernel", kernel.name, kernel.kernelId));
            }
        }
        if constexpr(SLOT == Slot::DKDV)
        {
            // A row serves V heads of its own exactly when its pack's dispatch launches both
            // objects.
            if(plan.u2 != SOURCES)
            {
                native::failBadParam(ERROR_SCOPE,
                                     "kernel '" + kernel.name + "' has u2_role "
                                         + (plan.u2 ? "dk" : "none") + " but is dispatched by the "
                                         + (SOURCES ? "dkdv_u2" : "dkdv") + " handler");
            }
            if constexpr(SOURCES)
            {
                dkLaunch = launchKernelDefinition(kernel, std::string(DKDV_LAUNCH));
                dvonlyKernel = launchKernelDefinition(kernel, std::string(DVONLY_LAUNCH));
                for(const auto* launch : {&*dkLaunch, &*dvonlyKernel})
                {
                    requireSignatureMatch(
                        launch->source.signature,
                        slotSignature,
                        launch->source.symbol,
                        describeDescriptor("kernel", kernel.name, kernel.kernelId));
                }
            }
            if(plan.splitQ != SPLIT_REDUCE)
            {
                native::failBadParam(ERROR_SCOPE,
                                     "kernel '" + kernel.name + "' has split_q "
                                         + (plan.splitQ ? "1" : "0") + " but is dispatched by the "
                                         + (SPLIT_REDUCE ? "dkdv_split_q" : "dkdv") + " handler");
            }
            if constexpr(SPLIT_REDUCE)
            {
                dkLaunch = launchKernelDefinition(kernel, std::string(DKDV_LAUNCH));
                splitReduceKernel
                    = launchKernelDefinition(kernel, std::string(native::SPLIT_REDUCE_LAUNCH));
                requireSignatureMatch(splitReduceKernel->source.signature,
                                      native::splitReduceSignature(),
                                      splitReduceKernel->source.symbol,
                                      describeDescriptor("kernel", kernel.name, kernel.kernelId));
            }
        }
        if constexpr(SLOT == Slot::DQ)
        {
            if(plan.u2 != DQ_U2)
            {
                native::failBadParam(ERROR_SCOPE,
                                     "kernel '" + kernel.name + "' has u2_role "
                                         + (plan.u2 ? "dq" : "none") + " but is dispatched by the "
                                         + (DQ_U2 ? "dq_u2" : "dq") + " handler");
            }
            if(plan.splitKv != SPLIT_REDUCE)
            {
                native::failBadParam(ERROR_SCOPE,
                                     "kernel '" + kernel.name + "' has split_kv "
                                         + (plan.splitKv ? "1" : "0") + " but is dispatched by the "
                                         + (SPLIT_REDUCE ? "dq_split_kv" : "dq") + " handler");
            }
            if constexpr(SPLIT_REDUCE)
            {
                splitReduceKernel
                    = launchKernelDefinition(kernel, std::string(native::SPLIT_REDUCE_LAUNCH));
                requireSignatureMatch(splitReduceKernel->source.signature,
                                      native::splitReduceSignature(),
                                      splitReduceKernel->source.symbol,
                                      describeDescriptor("kernel", kernel.name, kernel.kernelId));
            }
            dqLaunch = launchKernelDefinition(kernel, std::string(DQ_LAUNCH));
            if constexpr(SOURCES)
            {
                if(reduces)
                {
                    reduceKernel = launchKernelDefinition(kernel, std::string(REDUCE_LAUNCH));
                    requireSignatureMatch(
                        reduceKernel->source.signature,
                        native::reduceSignature(),
                        reduceKernel->source.symbol,
                        describeDescriptor("kernel", kernel.name, kernel.kernelId));
                }
            }
            else if(reduces)
            {
                native::failBadParam(ERROR_SCOPE,
                                     "kernel '" + kernel.name + "' names the reduce kernel '"
                                         + plan.reduceSymbol
                                         + "' but is dispatched by the dq handler, which "
                                         + "launches no reduce: the dq_reduce handler does");
            }
            if(zeroesTails)
            {
                tailzeroKernel = launchKernelDefinition(kernel, std::string(TAILZERO_LAUNCH));
                requireSignatureMatch(tailzeroKernel->source.signature,
                                      plan.u2 ? native::tailzeroHvSignature()
                                              : native::tailzeroSignature(),
                                      tailzeroKernel->source.symbol,
                                      describeDescriptor("kernel", kernel.name, kernel.kernelId));
            }
        }
        const KernelDefinition* slotSource = &kernel;
        if(dqLaunch.has_value())
        {
            slotSource = &*dqLaunch;
        }
        else if(dkLaunch.has_value())
        {
            slotSource = &*dkLaunch;
        }
        else if(prepLaunch.has_value())
        {
            slotSource = &*prepLaunch;
        }
        const KernelDefinition& slotKernel = *slotSource;

        // Built from the arch alone; see FlydslRmsNormNative.cpp's prepare().
        const compilation::KernelCompileOptions options(context.deviceProperties.gcnArchName);
        auto code = buildIngestorKernelCode(
            _kernelCompiler, _kpackLoader, context, slotKernel, options, slotSignature);
        code.setBlockSize(plan.blockThreads, 1, 1);
        code.setGridSize(plan.grid.x, plan.grid.y, plan.grid.z);
        LaunchRecord record{slotKernel.source.kind, slotKernel.source.signature};

        // The dV-only object runs at the dK-only object's block over the V heads.
        auto dvonly
            = native::buildOptionalLaunch(_kernelCompiler,
                                          _kpackLoader,
                                          context,
                                          dvonlyKernel.has_value() ? &*dvonlyKernel : nullptr,
                                          options,
                                          slotSignature,
                                          plan.blockThreads,
                                          plan.dvonlyGrid.x,
                                          plan.dvonlyGrid.y,
                                          plan.dvonlyGrid.z);
        auto reduce
            = native::buildOptionalLaunch(_kernelCompiler,
                                          _kpackLoader,
                                          context,
                                          reduceKernel.has_value() ? &*reduceKernel : nullptr,
                                          options,
                                          native::reduceSignature(),
                                          native::REDUCE_THREADS,
                                          plan.reduceGrid.x,
                                          plan.reduceGrid.y);
        auto tailzero = native::buildOptionalLaunch(
            _kernelCompiler,
            _kpackLoader,
            context,
            tailzeroKernel.has_value() ? &*tailzeroKernel : nullptr,
            options,
            plan.u2 ? native::tailzeroHvSignature() : native::tailzeroSignature(),
            native::TAILZERO_THREADS,
            plan.tailzeroGrid.x,
            plan.tailzeroGrid.y);
        auto dsink = native::buildOptionalLaunch(_kernelCompiler,
                                                 _kpackLoader,
                                                 context,
                                                 dsinkKernel.has_value() ? &*dsinkKernel : nullptr,
                                                 options,
                                                 dsinkReduceSignature(),
                                                 DSINK_REDUCE_THREADS,
                                                 plan.dsinkGrid.x,
                                                 plan.dsinkGrid.y,
                                                 plan.dsinkGrid.z);
        auto splitReduce = native::buildOptionalLaunch(
            _kernelCompiler,
            _kpackLoader,
            context,
            splitReduceKernel.has_value() ? &*splitReduceKernel : nullptr,
            options,
            native::splitReduceSignature(),
            native::SPLIT_REDUCE_THREADS,
            plan.splitReduceGrid.x,
            plan.splitReduceGrid.y);
        auto splitReduceDv = native::buildOptionalLaunch(
            _kernelCompiler,
            _kpackLoader,
            context,
            (plan.splitQ && splitReduceKernel.has_value()) ? &*splitReduceKernel : nullptr,
            options,
            native::splitReduceSignature(),
            native::SPLIT_REDUCE_THREADS,
            plan.splitReduceDvGrid.x,
            plan.splitReduceDvGrid.y);
        return std::make_unique<PreparedFlydslSdpaBwdSplit>(std::move(plan),
                                                            std::move(code),
                                                            std::move(record),
                                                            std::move(dvonly.code),
                                                            std::move(dvonly.record),
                                                            std::move(reduce.code),
                                                            std::move(reduce.record),
                                                            std::move(tailzero.code),
                                                            std::move(tailzero.record),
                                                            std::move(dsink.code),
                                                            std::move(dsink.record),
                                                            primaryLaunchName(),
                                                            std::move(splitReduce.code),
                                                            std::move(splitReduce.record),
                                                            std::move(splitReduceDv.code));
    }

    void launch(const Handle& handle,
                const PreparedDispatch& prepared,
                const hipdnnPluginDeviceBuffer_t* deviceBuffers,
                uint32_t numDeviceBuffers,
                void* workspace) const override
    {
        const auto& preparedSplit = dynamic_cast<const PreparedFlydslSdpaBwdSplit&>(prepared);
        const auto arguments
            = launchArguments(preparedSplit.plan(), deviceBuffers, numDeviceBuffers, workspace);
        const auto stream = handle.getStream();

        if(arguments.seedUpload.has_value())
        {
            native::uploadSeed(*arguments.seedUpload, workspace, stream);
        }
        // The twin accumulates into the dSink term, so it starts at zero.
        if(arguments.dsink.has_value())
        {
            native::zeroSinkterm(preparedSplit.plan().workspace, workspace, stream);
        }
        // Changing an argument list means changing its struct with it: the signature the
        // descriptor is checked against is read from the same tie().
        const auto launchKernel = [&](compilation::IRunnableKernel& kernel) {
            std::visit(
                [&](const auto& kernargs) {
                    std::apply([&](const auto&... argument) { kernel.launch(stream, argument...); },
                               kernargs.tie());
                },
                arguments.kernel);
        };
        launchKernel(preparedSplit.kernelForStream(stream));
        if(arguments.dsink.has_value())
        {
            std::apply(
                [&](const auto&... argument) {
                    preparedSplit.dsinkForStream(stream).launch(stream, argument...);
                },
                arguments.dsink->tie());
        }
        // A `dkdv_u2` row: the dV-only launch follows the dK-only one with the same arguments.
        if(preparedSplit.hasDvonly())
        {
            launchKernel(preparedSplit.dvonlyForStream(stream));
        }
        if(arguments.splitReduce.has_value())
        {
            std::visit(
                [&](const auto& kernargs) {
                    std::apply(
                        [&](const auto&... argument) {
                            preparedSplit.splitReduceForStream(stream).launch(stream, argument...);
                        },
                        kernargs.tie());
                },
                *arguments.splitReduce);
        }
        if(arguments.splitReduceDv.has_value())
        {
            std::visit(
                [&](const auto& kernargs) {
                    std::apply(
                        [&](const auto&... argument) {
                            preparedSplit.splitReduceDvForStream(stream).launch(stream,
                                                                                argument...);
                        },
                        kernargs.tie());
                },
                *arguments.splitReduceDv);
        }
        if(arguments.reduce.has_value())
        {
            std::apply(
                [&](const auto&... argument) {
                    preparedSplit.reduceForStream(stream).launch(stream, argument...);
                },
                arguments.reduce->tie());
        }
        if(arguments.tailzero.has_value())
        {
            std::apply(
                [&](const auto&... argument) {
                    preparedSplit.tailzeroForStream(stream).launch(stream, argument...);
                },
                arguments.tailzero->tie());
        }
        if(arguments.tailzeroHv.has_value())
        {
            std::apply(
                [&](const auto&... argument) {
                    preparedSplit.tailzeroForStream(stream).launch(stream, argument...);
                },
                arguments.tailzeroHv->tie());
        }
    }

    std::optional<SavedLaunchInputs>
        saveLaunchInputs(const PreparedDispatch& prepared) const override
    {
        const auto& plan = dynamic_cast<const PreparedFlydslSdpaBwdSplit&>(prepared).plan();
        if constexpr(SLOT == Slot::PREP)
        {
            const FlydslSdpaBwdPrepLaunchInputs launch{
                plan.problem, plan.uids, plan.scalars, plan.tile, plan.gridName};
            if constexpr(SOURCES)
            {
                if(plan.dsinkBlockThreads == LEGACY_DSINK_REDUCE_THREADS)
                {
                    return SavedLaunchInputs{
                        std::string(FLYDSL_SDPA_BWD_SPLIT_PREP_SINK_DISPATCH_SYMBOL_V2),
                        flydslSdpaBwdPrepSinkV2LaunchValues(launch)};
                }
                return SavedLaunchInputs{
                    std::string(FLYDSL_SDPA_BWD_SPLIT_PREP_SINK_DISPATCH_SYMBOL_V3),
                    flydslSdpaBwdPrepSinkV3LaunchValues(launch)};
            }
            else
            {
                return SavedLaunchInputs{std::string(FLYDSL_SDPA_BWD_SPLIT_PREP_DISPATCH_SYMBOL_V1),
                                         flydslSdpaBwdPrepLaunchValues(launch)};
            }
        }
        else if constexpr(SLOT == Slot::DKDV)
        {
            const FlydslSdpaBwdDkdvLaunchInputs launch{plan.problem,
                                                       plan.uids,
                                                       plan.scalars,
                                                       plan.tile,
                                                       plan.blockThreads,
                                                       plan.blockKv,
                                                       plan.gridName,
                                                       plan.numSplits};
            if constexpr(SPLIT_REDUCE && SOURCES)
            {
                return SavedLaunchInputs{
                    std::string(FLYDSL_SDPA_BWD_SPLIT_DKDV_U2_SPLIT_Q_DISPATCH_SYMBOL_V1),
                    flydslSdpaBwdDkdvU2SplitQLaunchValues(launch)};
            }
            if constexpr(SPLIT_REDUCE)
            {
                if(plan.useLegacySplitReduce)
                {
                    return SavedLaunchInputs{
                        std::string(FLYDSL_SDPA_BWD_SPLIT_DKDV_SPLIT_Q_DISPATCH_SYMBOL_V1),
                        flydslSdpaBwdDkdvSplitQLaunchValues(launch)};
                }
                return SavedLaunchInputs{
                    std::string(FLYDSL_SDPA_BWD_SPLIT_DKDV_SPLIT_Q_DISPATCH_SYMBOL_V2),
                    flydslSdpaBwdDkdvSplitQV2LaunchValues(launch)};
            }
            return SavedLaunchInputs{
                std::string(SOURCES ? FLYDSL_SDPA_BWD_SPLIT_DKDV_U2_DISPATCH_SYMBOL_V1
                                    : FLYDSL_SDPA_BWD_SPLIT_DKDV_DISPATCH_SYMBOL_V1),
                flydslSdpaBwdDkdvLaunchValues(launch)};
        }
        else
        {
            const FlydslSdpaBwdDqLaunchInputs launch{plan.problem,
                                                     plan.uids,
                                                     plan.scalars,
                                                     plan.tile,
                                                     plan.blockThreads,
                                                     plan.blockM,
                                                     plan.gridName,
                                                     plan.numSplits};
            if constexpr(SPLIT_REDUCE)
            {
                if(plan.useLegacySplitReduce)
                {
                    return SavedLaunchInputs{
                        std::string(FLYDSL_SDPA_BWD_SPLIT_DQ_SPLIT_KV_DISPATCH_SYMBOL_V1),
                        flydslSdpaBwdDqSplitKvLaunchValues(launch)};
                }
                return SavedLaunchInputs{
                    std::string(FLYDSL_SDPA_BWD_SPLIT_DQ_SPLIT_KV_DISPATCH_SYMBOL_V2),
                    flydslSdpaBwdDqSplitKvV2LaunchValues(launch)};
            }
            const std::string_view contract = [] {
                if constexpr(DQ_U2)
                {
                    return FLYDSL_SDPA_BWD_SPLIT_DQ_U2_DISPATCH_SYMBOL_V1;
                }
                else if constexpr(SOURCES)
                {
                    return FLYDSL_SDPA_BWD_SPLIT_DQ_REDUCE_DISPATCH_SYMBOL_V1;
                }
                else
                {
                    return FLYDSL_SDPA_BWD_SPLIT_DQ_DISPATCH_SYMBOL_V1;
                }
            }();
            return SavedLaunchInputs{std::string(contract), flydslSdpaBwdDqLaunchValues(launch)};
        }
    }

    std::unique_ptr<PreparedDispatch> restoreLaunch(const SavedLaunchInputs& inputs,
                                                    SavedKernelCode code,
                                                    int deviceOrdinal) const override
    {
        std::vector<SavedKernelCode> codes;
        codes.push_back(std::move(code));
        return restoreLaunches(inputs, std::move(codes), deviceOrdinal);
    }

    /// Refuses, in this order and each as INCOMPATIBLE: a kernel whose recorded signature is
    /// not the one this handler launches (the reduce kernel's is native::reduceSignature(), the
    /// tail-zero kernel's the V-head variant's for `dq_u2`, the `dsink_reduce` kernel's
    /// dsinkReduceSignature(), the `split_reduce` kernel's native::splitReduceSignature(), and
    /// the `prep` kernel's the sink twin's for `prep_sink`); a dispatch name of another contract;
    /// an extra, missing or mistyped launch value; a value out of range or a problem that cannot
    /// be launched, `prep_sink` with a problem that has no dSink included; a set of launch names
    /// that is not the set the recomputed problem implies; and code the driver refuses.
    std::unique_ptr<PreparedDispatch> restoreLaunches(const SavedLaunchInputs& inputs,
                                                      std::vector<SavedKernelCode> codes,
                                                      int deviceOrdinal) const override
    {
        const std::string primaryName = primaryLaunchName();
        const native::LaunchNames names{primaryName,
                                        DVONLY_LAUNCH,
                                        REDUCE_LAUNCH,
                                        TAILZERO_LAUNCH,
                                        DSINK_REDUCE_LAUNCH,
                                        native::SPLIT_REDUCE_LAUNCH};
        const bool isLegacySplitReduce
            = inputs.dispatchSymbol == FLYDSL_SDPA_BWD_SPLIT_DKDV_SPLIT_Q_DISPATCH_SYMBOL_V1
              || inputs.dispatchSymbol == FLYDSL_SDPA_BWD_SPLIT_DQ_SPLIT_KV_DISPATCH_SYMBOL_V1;
        const std::vector<KernelArgument>* splitReduceSig = nullptr;
        if constexpr(SPLIT_REDUCE)
        {
            splitReduceSig = isLegacySplitReduce ? &native::legacySplitReduceSignature()
                                                 : &native::splitReduceSignature();
        }
        native::requireSavedSignatures(inputs,
                                       codes,
                                       names,
                                       signatureOfSlot(SLOT, IS_U2, IS_SINK_TWIN, SPLIT_REDUCE),
                                       DQ_U2 ? native::tailzeroHvSignature()
                                             : native::tailzeroSignature(),
                                       IS_SINK_TWIN ? &dsinkReduceSignature() : nullptr,
                                       splitReduceSig);

        auto plan = restoredPlan<SLOT, SOURCES, DQ_U2, SPLIT_REDUCE>(inputs);

        // The launches the problem implies, by name.
        const bool dvonly = SLOT == Slot::DKDV && plan.u2;
        const bool reduces = SLOT == Slot::DQ && plan.workspace.reduces;
        const bool zeroesTails = plan.tailzeroMask != 0;
        const bool dsinkReduces = plan.sink;
        const bool splitReduces = plan.splitQ || plan.splitKv;
        const auto selected = native::selectSavedLaunches(
            inputs, codes, dvonly, reduces, zeroesTails, names, dsinkReduces, splitReduces);
        if(reduces)
        {
            plan.reduceSymbol = selected.reduce->symbol;
        }

        auto primary = native::loadSavedKernel(inputs, std::move(*selected.primary), deviceOrdinal);
        primary.code.setBlockSize(plan.blockThreads, 1, 1);
        primary.code.setGridSize(plan.grid.x, plan.grid.y, plan.grid.z);

        // The dV-only object runs at the dK-only object's block over the V heads.
        auto dvonlyLoaded = native::loadOptionalLaunch(inputs,
                                                       selected.dvonly,
                                                       deviceOrdinal,
                                                       plan.blockThreads,
                                                       plan.dvonlyGrid.x,
                                                       plan.dvonlyGrid.y,
                                                       plan.dvonlyGrid.z);
        auto reduce = native::loadOptionalLaunch(inputs,
                                                 selected.reduce,
                                                 deviceOrdinal,
                                                 native::REDUCE_THREADS,
                                                 plan.reduceGrid.x,
                                                 plan.reduceGrid.y);
        auto tailzero = native::loadOptionalLaunch(inputs,
                                                   selected.tailzero,
                                                   deviceOrdinal,
                                                   native::TAILZERO_THREADS,
                                                   plan.tailzeroGrid.x,
                                                   plan.tailzeroGrid.y);
        // One block per query head, as at prepare().
        auto dsink = native::loadOptionalLaunch(inputs,
                                                selected.dsinkReduce,
                                                deviceOrdinal,
                                                plan.dsinkBlockThreads,
                                                plan.dsinkGrid.x,
                                                plan.dsinkGrid.y,
                                                plan.dsinkGrid.z);
        std::optional<hipdnn_plugin_sdk::ingestor::SavedKernelCode> splitReduceDvSaved;
        if(plan.splitQ && selected.splitReduce != nullptr)
        {
            splitReduceDvSaved = *selected.splitReduce;
        }
        auto splitReduce = native::loadOptionalLaunch(inputs,
                                                      selected.splitReduce,
                                                      deviceOrdinal,
                                                      native::SPLIT_REDUCE_THREADS,
                                                      plan.splitReduceGrid.x,
                                                      plan.splitReduceGrid.y);
        auto splitReduceDv = native::loadOptionalLaunch(
            inputs,
            splitReduceDvSaved.has_value() ? &*splitReduceDvSaved : nullptr,
            deviceOrdinal,
            native::SPLIT_REDUCE_THREADS,
            plan.splitReduceDvGrid.x,
            plan.splitReduceDvGrid.y);
        return std::make_unique<PreparedFlydslSdpaBwdSplit>(std::move(plan),
                                                            std::move(primary.code),
                                                            std::move(primary.record),
                                                            std::move(dvonlyLoaded.code),
                                                            std::move(dvonlyLoaded.record),
                                                            std::move(reduce.code),
                                                            std::move(reduce.record),
                                                            std::move(tailzero.code),
                                                            std::move(tailzero.record),
                                                            std::move(dsink.code),
                                                            std::move(dsink.record),
                                                            primaryLaunchName(),
                                                            std::move(splitReduce.code),
                                                            std::move(splitReduce.record),
                                                            std::move(splitReduceDv.code));
    }

    bool supportsSaving() const override
    {
        return true;
    }

    bool supportsSavingAllLaunches() const override
    {
        return true;
    }

private:
    /// The name of the slot's kernel when the stage also launches another one: the dV-only, the
    /// reduce, the tail-zero or the dSink reduce kernel.
    static std::string primaryLaunchName()
    {
        if constexpr(SLOT == Slot::DQ)
        {
            return std::string(DQ_LAUNCH);
        }
        else if constexpr((SLOT == Slot::DKDV && (SOURCES || SPLIT_REDUCE))
                          || (SLOT == Slot::PREP && SOURCES))
        {
            return std::string(SLOT == Slot::PREP ? PREP_LAUNCH : DKDV_LAUNCH);
        }
        else
        {
            return {};
        }
    }

    /// The handlers whose rows serve V heads that differ from K's.
    static constexpr bool IS_U2 = (SLOT == Slot::DKDV && SOURCES) || DQ_U2;

    /// The handler whose rows are sink twins: the prep sink dispatch.
    static constexpr bool IS_SINK_TWIN = SLOT == Slot::PREP && SOURCES;

    const compilation::IKernelCompiler& _kernelCompiler;
    const compilation::KpackKernelLoader& _kpackLoader;
};

compilation::KpackModuleCache& flydslSdpaBwdSplitKpackModuleCache()
{
    // This pack's own; see flydslSdpaCdnaKpackModuleCache().
    static compilation::KpackModuleCache s_moduleCache;
    return s_moduleCache;
}

/// Process-lifetime: the registry holds non-owning pointers to the handlers, which share
/// one compiler, one loader and the pack's module cache.
template <Slot SLOT, bool SOURCES = false, bool DQ_U2 = false, bool SPLIT_REDUCE = false>
const FlydslSdpaBwdSplitDispatchHandler<SLOT, SOURCES, DQ_U2, SPLIT_REDUCE>&
    flydslSdpaBwdSplitDispatchHandler()
{
    static const compilation::HiprtcKernelCompiler s_kernelCompiler;
    static const compilation::KpackKernelLoader s_kpackLoader(flydslSdpaBwdSplitKpackModuleCache());
    static const FlydslSdpaBwdSplitDispatchHandler<SLOT, SOURCES, DQ_U2, SPLIT_REDUCE>
        s_dispatchHandler(s_kernelCompiler, s_kpackLoader);
    return s_dispatchHandler;
}

} // namespace

void resetFlydslSdpaBwdSplitModuleCache()
{
    flydslSdpaBwdSplitKpackModuleCache().clear();
}

void registerFlydslSdpaBwdSplitSymbols(SymbolScope<Handle>& scope)
{
    scope.add(std::string(GRAPH_MATCHER_SYMBOL), &flydslSdpaBwdSplitGraphMatches);
    scope.add(std::string(PREP_KERNEL_MATCHER_SYMBOL),
              &flydslSdpaBwdSplitKernelMatches<Slot::PREP>);
    scope.add(std::string(DKDV_KERNEL_MATCHER_SYMBOL),
              &flydslSdpaBwdSplitKernelMatches<Slot::DKDV>);
    scope.add(std::string(DQ_KERNEL_MATCHER_SYMBOL), &flydslSdpaBwdSplitKernelMatches<Slot::DQ>);
    scope.add(std::string(PREP_DISPATCH_SYMBOL), &flydslSdpaBwdSplitDispatchHandler<Slot::PREP>());
    scope.add(std::string(PREP_SINK_DISPATCH_SYMBOL),
              &flydslSdpaBwdSplitDispatchHandler<Slot::PREP, true>());
    scope.add(std::string(DKDV_DISPATCH_SYMBOL), &flydslSdpaBwdSplitDispatchHandler<Slot::DKDV>());
    scope.add(std::string(DQ_DISPATCH_SYMBOL), &flydslSdpaBwdSplitDispatchHandler<Slot::DQ>());
    scope.add(std::string(DQ_REDUCE_DISPATCH_SYMBOL),
              &flydslSdpaBwdSplitDispatchHandler<Slot::DQ, true>());
    scope.add(std::string(DKDV_U2_DISPATCH_SYMBOL),
              &flydslSdpaBwdSplitDispatchHandler<Slot::DKDV, true>());
    scope.add(std::string(DQ_U2_DISPATCH_SYMBOL),
              &flydslSdpaBwdSplitDispatchHandler<Slot::DQ, false, true>());
    scope.add(std::string(DKDV_SPLIT_Q_DISPATCH_SYMBOL),
              &flydslSdpaBwdSplitDispatchHandler<Slot::DKDV, false, false, true>());
    scope.add(std::string(DKDV_U2_SPLIT_Q_DISPATCH_SYMBOL),
              &flydslSdpaBwdSplitDispatchHandler<Slot::DKDV, true, false, true>());
    scope.add(std::string(DQ_SPLIT_KV_DISPATCH_SYMBOL),
              &flydslSdpaBwdSplitDispatchHandler<Slot::DQ, false, false, true>());
    scope.add(std::string(FLYDSL_SDPA_BWD_SPLIT_PREP_DISPATCH_SYMBOL_V1),
              &flydslSdpaBwdSplitDispatchHandler<Slot::PREP>());
    scope.add(std::string(FLYDSL_SDPA_BWD_SPLIT_PREP_SINK_DISPATCH_SYMBOL_V1),
              &flydslSdpaBwdSplitDispatchHandler<Slot::PREP, true>());
    scope.add(std::string(FLYDSL_SDPA_BWD_SPLIT_PREP_SINK_DISPATCH_SYMBOL_V2),
              &flydslSdpaBwdSplitDispatchHandler<Slot::PREP, true>());
    scope.add(std::string(FLYDSL_SDPA_BWD_SPLIT_PREP_SINK_DISPATCH_SYMBOL_V3),
              &flydslSdpaBwdSplitDispatchHandler<Slot::PREP, true>());
    scope.add(std::string(FLYDSL_SDPA_BWD_SPLIT_DKDV_DISPATCH_SYMBOL_V1),
              &flydslSdpaBwdSplitDispatchHandler<Slot::DKDV>());
    scope.add(std::string(FLYDSL_SDPA_BWD_SPLIT_DQ_DISPATCH_SYMBOL_V1),
              &flydslSdpaBwdSplitDispatchHandler<Slot::DQ>());
    scope.add(std::string(FLYDSL_SDPA_BWD_SPLIT_DQ_REDUCE_DISPATCH_SYMBOL_V1),
              &flydslSdpaBwdSplitDispatchHandler<Slot::DQ, true>());
    scope.add(std::string(FLYDSL_SDPA_BWD_SPLIT_DKDV_U2_DISPATCH_SYMBOL_V1),
              &flydslSdpaBwdSplitDispatchHandler<Slot::DKDV, true>());
    scope.add(std::string(FLYDSL_SDPA_BWD_SPLIT_DQ_U2_DISPATCH_SYMBOL_V1),
              &flydslSdpaBwdSplitDispatchHandler<Slot::DQ, false, true>());
    scope.add(std::string(FLYDSL_SDPA_BWD_SPLIT_DKDV_SPLIT_Q_DISPATCH_SYMBOL_V1),
              &flydslSdpaBwdSplitDispatchHandler<Slot::DKDV, false, false, true>());
    scope.add(std::string(FLYDSL_SDPA_BWD_SPLIT_DKDV_SPLIT_Q_DISPATCH_SYMBOL_V2),
              &flydslSdpaBwdSplitDispatchHandler<Slot::DKDV, false, false, true>());
    scope.add(std::string(FLYDSL_SDPA_BWD_SPLIT_DKDV_U2_SPLIT_Q_DISPATCH_SYMBOL_V1),
              &flydslSdpaBwdSplitDispatchHandler<Slot::DKDV, true, false, true>());
    scope.add(std::string(FLYDSL_SDPA_BWD_SPLIT_DQ_SPLIT_KV_DISPATCH_SYMBOL_V1),
              &flydslSdpaBwdSplitDispatchHandler<Slot::DQ, false, false, true>());
    scope.add(std::string(FLYDSL_SDPA_BWD_SPLIT_DQ_SPLIT_KV_DISPATCH_SYMBOL_V2),
              &flydslSdpaBwdSplitDispatchHandler<Slot::DQ, false, false, true>());
}

const std::vector<KernelArgument>& flydslSdpaBwdSplitSignature(FlydslSdpaBwdSplitSlot slot,
                                                               bool valueHeads,
                                                               bool sinkTwin,
                                                               bool splitAxis)
{
    return signatureOfSlot(slot, valueHeads, sinkTwin, splitAxis);
}

const std::vector<KernelArgument>& flydslSdpaBwdDsinkReduceSignature()
{
    return dsinkReduceSignature();
}

FlydslSdpaBwdSplitLaunchDump describeFlydslSdpaBwdSplitLaunchForTesting(
    Slot slot,
    const MatchContext& context,
    const BoundTokens& bound,
    const KernelDefinition& kernel,
    const std::vector<hipdnnPluginDeviceBuffer_t>& buffers,
    void* workspace)
{
    const auto plan = planFor(slot, context, bound, kernel);
    const auto arguments
        = launchArguments(plan, buffers.data(), static_cast<uint32_t>(buffers.size()), workspace);

    FlydslSdpaBwdSplitLaunchDump dump;
    std::visit([&](const auto& kernargs) { dump.kernarg = native::kernargImage(kernargs); },
               arguments.kernel);
    dump.block = plan.blockThreads;
    dump.grid = {plan.grid.x, plan.grid.y, plan.grid.z};
    if(slot == Slot::DQ && plan.workspace.reduces)
    {
        dump.scratchBytes = plan.workspace.dbias.bytes;
    }
    else if(plan.splitQ)
    {
        dump.scratchBytes = native::alignedUp(plan.dkWsBytes) + plan.dvWsBytes;
    }
    else if(plan.splitKv)
    {
        dump.scratchBytes = plan.dqWsBytes;
    }
    else
    {
        dump.scratchBytes = 0;
    }
    if(slot == Slot::DKDV && plan.u2)
    {
        dump.dvonly = true;
        dump.dvonlyBlock = plan.blockThreads;
        dump.dvonlyGrid = {plan.dvonlyGrid.x, plan.dvonlyGrid.y, plan.dvonlyGrid.z};
    }
    if(arguments.reduce.has_value())
    {
        dump.reduces = true;
        dump.reduceSymbol = plan.reduceSymbol;
        dump.reduceKernarg = native::kernargImage(*arguments.reduce);
        dump.reduceBlock = native::REDUCE_THREADS;
        dump.reduceGrid = {plan.reduceGrid.x, plan.reduceGrid.y, 1};
    }
    if(arguments.tailzero.has_value())
    {
        dump.tailzero = true;
        dump.tailzeroKernarg = native::kernargImage(*arguments.tailzero);
        dump.tailzeroBlock = native::TAILZERO_THREADS;
        dump.tailzeroGrid = {plan.tailzeroGrid.x, plan.tailzeroGrid.y, 1};
    }
    if(arguments.tailzeroHv.has_value())
    {
        dump.tailzero = true;
        dump.tailzeroKernarg = native::kernargImage(*arguments.tailzeroHv);
        dump.tailzeroBlock = native::TAILZERO_THREADS;
        dump.tailzeroGrid = {plan.tailzeroGrid.x, plan.tailzeroGrid.y, 1};
    }
    if(arguments.dsink.has_value())
    {
        dump.dsink = true;
        dump.dsinkKernarg = native::kernargImage(*arguments.dsink);
        dump.dsinkBlock = DSINK_REDUCE_THREADS;
        dump.dsinkGrid = {plan.dsinkGrid.x, plan.dsinkGrid.y, plan.dsinkGrid.z};
        dump.sinktermZeroed = true;
    }
    if(arguments.seedUpload.has_value())
    {
        dump.seedUploaded = true;
        dump.seedWords.assign(arguments.seedUpload->words.begin(),
                              arguments.seedUpload->words.end());
    }
    return dump;
}

namespace flydsl_sdpa_bwd_native
{

namespace
{

template <Slot SLOT, bool SOURCES, bool DQ_U2, bool SPLIT_REDUCE>
FlydslSdpaBwdSplitRestoreDump
    restoreDumpFor(const hipdnn_plugin_sdk::ingestor::SavedLaunchInputs& inputs,
                   const std::vector<hipdnn_plugin_sdk::ingestor::SavedKernelCode>& codes)
{
    constexpr bool IS_U2 = (SLOT == Slot::DKDV && SOURCES) || DQ_U2;
    constexpr bool IS_SINK_TWIN = (SLOT == Slot::PREP && SOURCES);
    const std::string primaryName = []() -> std::string {
        if constexpr(SLOT == Slot::PREP)
        {
            return "prep";
        }
        else if constexpr(SLOT == Slot::DKDV)
        {
            return "dkdv";
        }
        else
        {
            return "dq";
        }
    }();
    const native::LaunchNames names{primaryName,
                                    DVONLY_LAUNCH,
                                    REDUCE_LAUNCH,
                                    TAILZERO_LAUNCH,
                                    DSINK_REDUCE_LAUNCH,
                                    native::SPLIT_REDUCE_LAUNCH};
    const bool isLegacySplitReduce
        = inputs.dispatchSymbol == FLYDSL_SDPA_BWD_SPLIT_DKDV_SPLIT_Q_DISPATCH_SYMBOL_V1
          || inputs.dispatchSymbol == FLYDSL_SDPA_BWD_SPLIT_DQ_SPLIT_KV_DISPATCH_SYMBOL_V1;
    const std::vector<KernelArgument>* splitReduceSig = nullptr;
    if constexpr(SPLIT_REDUCE)
    {
        splitReduceSig = isLegacySplitReduce ? &native::legacySplitReduceSignature()
                                             : &native::splitReduceSignature();
    }
    native::requireSavedSignatures(inputs,
                                   codes,
                                   names,
                                   signatureOfSlot(SLOT, IS_U2, IS_SINK_TWIN, SPLIT_REDUCE),
                                   DQ_U2 ? native::tailzeroHvSignature()
                                         : native::tailzeroSignature(),
                                   IS_SINK_TWIN ? &dsinkReduceSignature() : nullptr,
                                   splitReduceSig);

    auto plan = restoredPlan<SLOT, SOURCES, DQ_U2, SPLIT_REDUCE>(inputs);
    const bool dvonly = SLOT == Slot::DKDV && plan.u2;
    const bool reduces = SLOT == Slot::DQ && plan.workspace.reduces;
    const bool zeroesTails = plan.tailzeroMask != 0;
    const bool dsinkReduces = plan.sink;
    const bool splitReduces = plan.splitQ || plan.splitKv;
    auto mutableCodes = codes;
    const auto selected = native::selectSavedLaunches(
        inputs, mutableCodes, dvonly, reduces, zeroesTails, names, dsinkReduces, splitReduces);
    if(reduces)
    {
        plan.reduceSymbol = selected.reduce->symbol;
    }

    // Build synthetic non-null buffers backed by valid storage so host-scalar reads
    // (seed/offset/scale) during launch-argument assembly stay in bounds.
    alignas(16) std::array<uint8_t, 64> dummyStorage{};
    void* const dummyPtr = dummyStorage.data();
    std::vector<hipdnnPluginDeviceBuffer_t> buffers;
    const auto addUid = [&](int64_t uid) {
        if(uid != bwd::NO_UID)
        {
            buffers.push_back({uid, dummyPtr});
        }
    };
    for(const int64_t uid : {plan.uids.q,
                             plan.uids.k,
                             plan.uids.v,
                             plan.uids.o,
                             plan.uids.dO,
                             plan.uids.dQ,
                             plan.uids.dK,
                             plan.uids.dV,
                             plan.uids.stats,
                             plan.problem.sinkUid,
                             plan.problem.dsinkUid,
                             plan.problem.scaleUid,
                             plan.problem.biasUid,
                             plan.problem.dbiasUid,
                             plan.problem.seqLenQUid,
                             plan.problem.seqLenKvUid,
                             plan.problem.seedUid,
                             plan.problem.offsetUid,
                             plan.problem.ragged.q.uid,
                             plan.problem.ragged.k.uid,
                             plan.problem.ragged.v.uid,
                             plan.problem.ragged.o.uid,
                             plan.problem.ragged.dO.uid,
                             plan.problem.ragged.dQ.uid,
                             plan.problem.ragged.dK.uid,
                             plan.problem.ragged.dV.uid,
                             plan.problem.ragged.stats.uid})
    {
        addUid(uid);
    }
    alignas(16) std::array<uint8_t, 16> dummyWorkspaceStorage{};
    void* const dummyWorkspace = dummyWorkspaceStorage.data();
    const auto arguments = launchArguments(
        plan, buffers.data(), static_cast<uint32_t>(buffers.size()), dummyWorkspace);

    FlydslSdpaBwdSplitRestoreDump dump;
    dump.dsinkBlockThreads = plan.dsinkBlockThreads;
    dump.useLegacySplitReduce = plan.useLegacySplitReduce;
    dump.u2 = plan.u2;
    dump.splitQ = plan.splitQ;
    dump.splitKv = plan.splitKv;
    dump.numSplits = plan.numSplits;
    dump.dvonlyGrid = {plan.dvonlyGrid.x, plan.dvonlyGrid.y, plan.dvonlyGrid.z};
    const auto copySplitReduce = [](const std::optional<LaunchArguments::SplitReduceArgs>& src,
                                    std::optional<SplitReduceKernargs>& modern,
                                    std::optional<LegacySplitReduceKernargs>& legacy) {
        if(!src.has_value())
        {
            return;
        }
        if(const auto* m = std::get_if<SplitReduceKernargs>(&*src))
        {
            modern = *m;
        }
        else if(const auto* l = std::get_if<LegacySplitReduceKernargs>(&*src))
        {
            legacy = *l;
        }
    };
    copySplitReduce(arguments.splitReduce, dump.splitReduce, dump.legacySplitReduce);
    copySplitReduce(arguments.splitReduceDv, dump.splitReduceDv, dump.legacySplitReduceDv);
    return dump;
}

} // namespace

FlydslSdpaBwdSplitReduceDump describeFlydslSdpaBwdSplitReduceForTesting(
    bool isDkdv,
    const hipdnn_plugin_sdk::ingestor::MatchContext& context,
    const hipdnn_plugin_sdk::ingestor::BoundTokens& bound,
    const hipdnn_plugin_sdk::ingestor::KernelDefinition& kernel,
    const std::vector<hipdnnPluginDeviceBuffer_t>& buffers,
    void* workspace)
{
    const auto plan = planFor(isDkdv ? Slot::DKDV : Slot::DQ, context, bound, kernel);
    const auto arguments
        = launchArguments(plan, buffers.data(), static_cast<uint32_t>(buffers.size()), workspace);

    FlydslSdpaBwdSplitReduceDump dump;
    dump.splitQ = plan.splitQ;
    dump.splitKv = plan.splitKv;
    dump.numSplits = plan.numSplits;
    dump.dvonlyGrid = {plan.dvonlyGrid.x, plan.dvonlyGrid.y, plan.dvonlyGrid.z};
    if(plan.splitQ)
    {
        dump.scratchBytes = native::alignedUp(plan.dkWsBytes) + plan.dvWsBytes;
    }
    else if(plan.splitKv)
    {
        dump.scratchBytes = plan.dqWsBytes;
    }
    const auto copySplitReduce = [](const std::optional<LaunchArguments::SplitReduceArgs>& src,
                                    std::optional<SplitReduceKernargs>& modern,
                                    std::optional<LegacySplitReduceKernargs>& legacy) {
        if(!src.has_value())
        {
            return;
        }
        if(const auto* m = std::get_if<SplitReduceKernargs>(&*src))
        {
            modern = *m;
        }
        else if(const auto* l = std::get_if<LegacySplitReduceKernargs>(&*src))
        {
            legacy = *l;
        }
    };
    copySplitReduce(arguments.splitReduce, dump.splitReduce, dump.legacySplitReduce);
    copySplitReduce(arguments.splitReduceDv, dump.splitReduceDv, dump.legacySplitReduceDv);
    return dump;
}

FlydslSdpaBwdSplitRestoreDump describeFlydslSdpaBwdSplitRestoreForTesting(
    const hipdnn_plugin_sdk::ingestor::SavedLaunchInputs& inputs,
    const std::vector<hipdnn_plugin_sdk::ingestor::SavedKernelCode>& codes)
{
    if(inputs.dispatchSymbol == FLYDSL_SDPA_BWD_SPLIT_PREP_SINK_DISPATCH_SYMBOL_V1
       || inputs.dispatchSymbol == FLYDSL_SDPA_BWD_SPLIT_PREP_SINK_DISPATCH_SYMBOL_V2
       || inputs.dispatchSymbol == FLYDSL_SDPA_BWD_SPLIT_PREP_SINK_DISPATCH_SYMBOL_V3)
    {
        return restoreDumpFor<Slot::PREP, true, false, false>(inputs, codes);
    }
    if(inputs.dispatchSymbol == FLYDSL_SDPA_BWD_SPLIT_DKDV_SPLIT_Q_DISPATCH_SYMBOL_V1
       || inputs.dispatchSymbol == FLYDSL_SDPA_BWD_SPLIT_DKDV_SPLIT_Q_DISPATCH_SYMBOL_V2)
    {
        return restoreDumpFor<Slot::DKDV, false, false, true>(inputs, codes);
    }
    if(inputs.dispatchSymbol == FLYDSL_SDPA_BWD_SPLIT_DKDV_U2_SPLIT_Q_DISPATCH_SYMBOL_V1)
    {
        return restoreDumpFor<Slot::DKDV, true, false, true>(inputs, codes);
    }
    if(inputs.dispatchSymbol == FLYDSL_SDPA_BWD_SPLIT_DQ_SPLIT_KV_DISPATCH_SYMBOL_V1
       || inputs.dispatchSymbol == FLYDSL_SDPA_BWD_SPLIT_DQ_SPLIT_KV_DISPATCH_SYMBOL_V2)
    {
        return restoreDumpFor<Slot::DQ, false, false, true>(inputs, codes);
    }
    throw std::runtime_error(
        "unsupported dispatchSymbol in describeFlydslSdpaBwdSplitRestoreForTesting: "
        + inputs.dispatchSymbol);
}

} // namespace flydsl_sdpa_bwd_native

} // namespace hip_kernel_provider::kernel_ingestor_engine

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_FLYDSL
