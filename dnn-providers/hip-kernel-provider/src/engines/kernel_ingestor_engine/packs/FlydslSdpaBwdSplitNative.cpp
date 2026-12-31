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
#if defined(HIPDNN_FLYDSL_GFX1250_BWD_PITCH)
#include "device/ScopedDevice.hpp"
#endif
#include "engines/kernel_ingestor_engine/IngestorKernelCode.hpp"
#include "engines/kernel_ingestor_engine/IngestorLaunchRestore.hpp"
#include "engines/kernel_ingestor_engine/IngestorPacks.hpp"
#include "engines/kernel_ingestor_engine/IngestorPreparedDispatch.hpp"
#include "engines/kernel_ingestor_engine/IngestorScalarBindings.hpp"
#include "engines/kernel_ingestor_engine/LaunchKernelDefinition.hpp"
#include "engines/kernel_ingestor_engine/SlottedDispatchSerialization.hpp"
#include "engines/kernel_ingestor_engine/packs/FlydslSdpaBwdCommon.hpp"
#include "engines/kernel_ingestor_engine/packs/FlydslSdpaBwdLaunchValues.hpp"
#include "engines/kernel_ingestor_engine/packs/FlydslSdpaBwdNativeShared.hpp"
#if defined(HIPDNN_FLYDSL_GFX1250_BWD_PITCH)
#include "engines/kernel_ingestor_engine/packs/FlydslSdpaBwdPitchCopy.hpp"
#endif
#include "engines/kernel_ingestor_engine/packs/FlydslSdpaDropout.hpp"
#include "engines/kernel_ingestor_engine/packs/FlydslSdpaGfx1250LocalSchedule.hpp"
#include "engines/kernel_ingestor_engine/packs/FlydslSdpaShared.hpp"
#include "engines/kernel_ingestor_engine/packs/SdpaGraphMatch.hpp"
#include "engines/kernel_ingestor_engine/serialization/IngestorPlanRefusal.hpp"
#include "engines/kernel_ingestor_engine/serialization/SerializableSourceKind.hpp"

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
constexpr std::string_view PITCH_COPY_LAUNCH = "pitch_copy";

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
constexpr std::string_view VARIABLE_WINDOW_TOKEN = "flydsl_sdpa_bwd_split.variable_window";
// Bit 2 is the donor's AOTriton Philox control.
constexpr int32_t RT_FLAG_VARIABLE_WINDOW = 8;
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

bool perSequenceWindow(const bwd::SdpaBwdProblem& problem)
{
    return problem.paddingMask && problem.alignBottomRight
           && (problem.windowLeft != bwd::NO_WINDOW || problem.windowRight > 0);
}

struct PitchRegion
{
    int32_t rows;
    size_t offset;
    int64_t native::Uids::*uid;
};

struct PitchRepack
{
    [[maybe_unused]] static constexpr size_t INPUTS = 5;
    int32_t widthWords;
    size_t sharedBytes;
    std::array<PitchRegion, 8> regions;
};

#if defined(HIPDNN_FLYDSL_GFX1250_BWD_PITCH)
// The fallback sees only fully packed BHSD/BSHD rows. Preserve each operand's
// physical order independently; length tensors and Stats use their original views.
std::optional<PitchRepack> oddPitchLayout(bwd::SdpaBwdProblem& problem)
{
    const auto b = problem.batch;
    const auto h = problem.numHeads;
    const auto k = problem.numKvHeads;
    const auto q = problem.seqLenQ;
    const auto s = problem.seqLenKv;
    const auto d = problem.headDimQk;
    const bool supportedWidth = (problem.elementBytes == 2 && (d == 59 || d == 111 || d == 203))
                                || (problem.elementBytes == 4 && d == 203);
    if(!supportedWidth || problem.headDimV != d || b < 1 || h < 1 || k < 1 || k != problem.numVHeads
       || q < 1 || s < 1 || problem.ragged.any() || problem.biasUid != bwd::NO_UID
       || problem.dbiasUid != bwd::NO_UID || problem.dropoutP != 0.0F
       || problem.scaleSource != bwd::ScaleSource::VALUE)
    {
        return std::nullopt;
    }
    std::string why;
    const auto layout = provenLayout(problem, why);
    if(!why.empty() || layout.reduces || layout.uploadsSeed)
    {
        return std::nullopt;
    }
    struct Role
    {
        bwd::Strides& strides;
        int64_t native::Uids::*uid;
        int64_t heads;
        int64_t sequences;
    };
    using Uids = native::Uids;
    const std::array<Role, 8> roles{{
        {problem.q, &Uids::q, h, q},
        {problem.k, &Uids::k, k, s},
        {problem.v, &Uids::v, k, s},
        {problem.o, &Uids::o, h, q},
        {problem.dO, &Uids::dO, h, q},
        {problem.dQ, &Uids::dQ, h, q},
        {problem.dK, &Uids::dK, k, s},
        {problem.dV, &Uids::dV, k, s},
    }};
    constexpr uint64_t MAX_SHARED_BYTES = uint64_t{256} * 1024 * 1024;
    if(layout.scratchOffset > MAX_SHARED_BYTES)
    {
        return std::nullopt;
    }
    const int64_t pitch = (d + 7) / 8 * 8;
    const auto uPitch = static_cast<uint64_t>(pitch);
    const auto uElementBytes = static_cast<uint64_t>(problem.elementBytes);
    auto sharedBytes = static_cast<uint64_t>(layout.scratchOffset);
    PitchRepack repack{
        static_cast<int32_t>(d * problem.elementBytes / 2), layout.scratchOffset, {}};
    std::array<bwd::Strides, roles.size()> packedStrides{};
    for(size_t i = 0; i < roles.size(); ++i)
    {
        const auto& [stride, uid, heads, seq] = roles[i];
        const auto ub = static_cast<uint64_t>(b);
        const auto uheads = static_cast<uint64_t>(heads);
        const auto useq = static_cast<uint64_t>(seq);
        uint64_t headSeq = 0;
        uint64_t rows = 0;
        if(__builtin_mul_overflow(uheads, useq, &headSeq)
           || __builtin_mul_overflow(ub, headSeq, &rows)
           || rows > static_cast<uint64_t>(std::numeric_limits<int32_t>::max()))
        {
            return std::nullopt;
        }
        const bool bshd = (seq == 1 || stride.seq == heads * d) && (heads == 1 || stride.head == d);
        const bool bhsd = (seq == 1 || stride.seq == d) && (heads == 1 || stride.head == seq * d);
        if((b != 1 && stride.batch != heads * seq * d) || (!bshd && !bhsd))
        {
            return std::nullopt;
        }
        uint64_t rowElements = 0;
        uint64_t regionBytes = 0;
        uint64_t unalignedEnd = 0;
        if(__builtin_mul_overflow(rows, uPitch, &rowElements)
           || __builtin_mul_overflow(rowElements, uElementBytes, &regionBytes)
           || __builtin_add_overflow(sharedBytes, regionBytes, &unalignedEnd)
           || unalignedEnd
                  > std::numeric_limits<uint64_t>::max() - (native::WORKSPACE_ALIGNMENT - 1))
        {
            return std::nullopt;
        }
        const uint64_t alignedEnd = (unalignedEnd + (native::WORKSPACE_ALIGNMENT - 1))
                                    / native::WORKSPACE_ALIGNMENT * native::WORKSPACE_ALIGNMENT;
        if(alignedEnd > MAX_SHARED_BYTES)
        {
            return std::nullopt;
        }
        repack.regions[i] = {static_cast<int32_t>(rows), static_cast<size_t>(sharedBytes), uid};
        sharedBytes = alignedEnd;
        int64_t headStride = 0;
        if(heads != 1)
        {
            headStride = bshd ? pitch : seq * pitch;
        }
        packedStrides[i]
            = {b == 1 ? 0 : heads * seq * pitch, headStride, bshd ? heads * pitch : pitch};
    }
    repack.sharedBytes = static_cast<size_t>(sharedBytes);
    for(size_t i = 0; i < roles.size(); ++i)
    {
        roles[i].strides = packedStrides[i];
    }
    return repack;
}

void launchPitchCopy(const PitchRepack& repack,
                     const native::Uids& uids,
                     const hipdnnPluginDeviceBuffer_t* buffers,
                     uint32_t count,
                     void* workspace,
                     size_t totalWorkspaceBytes,
                     hipStream_t stream,
                     bool pack,
                     const compilation::IRunnableKernel& pitchCopyKernel)
{
    const auto base = reinterpret_cast<uintptr_t>(workspace);
    BwdPitchCopyArgs args{};
    const auto first = pack ? size_t{0} : PitchRepack::INPUTS;
    int64_t maxRows = 0;
    for(size_t i = first; i < repack.regions.size(); ++i)
    {
        const auto& region = repack.regions[i];
        auto* external = static_cast<uint16_t*>(
            hipdnn_plugin_sdk::findDeviceBuffer(uids.*region.uid, buffers, count).ptr);
        const auto addr = reinterpret_cast<uintptr_t>(external);
        const auto bytes = static_cast<size_t>(region.rows) * static_cast<size_t>(repack.widthWords)
                           * sizeof(uint16_t);
        if(external == nullptr || addr % alignof(uint16_t) != 0
           || (addr < base ? base - addr < bytes : addr - base < totalWorkspaceBytes))
        {
            native::failBadParam(ERROR_SCOPE,
                                 "odd-pitch operand overlaps workspace or is unaligned");
        }
        // Pack verifies the gradient buffers too, before the first enqueue.
        if(!pack || i < PitchRepack::INPUTS)
        {
            auto* internal = static_cast<uint16_t*>(native::inWorkspace(workspace, region.offset));
            args.source[i - first] = pack ? external : internal;
            args.destination[i - first] = pack ? internal : external;
            args.rows[i - first] = region.rows;
            maxRows = std::max(maxRows, static_cast<int64_t>(region.rows));
        }
    }
    if(maxRows == 0)
    {
        return;
    }
    pitchCopyKernel.launch(stream, args);
}
#endif

constexpr std::string_view FP32_RUNTIME_TOKEN = "fp32_wmma.runtime";
constexpr std::string_view FP32_TIGHT_TOKEN = "fp32_wmma.tight";

bool matchesRuntimeFp32Wmma(const MatchContext& context, const bwd::SdpaBwdProblem& p)
{
    if(p.dtype != data_objects::DataType::FLOAT || p.headDimQk != p.headDimV || p.headDimQk > 256
       || p.numHeads > 128 || p.numVHeads != p.numKvHeads || p.seqLenQ < 128 || p.seqLenKv < 128
       || p.seqLenQ > 131072 || p.seqLenKv > 131072 || p.paddingMask || p.ragged.any()
       || p.dropoutP != 0.0F || p.biasUid != bwd::NO_UID || p.dbiasUid != bwd::NO_UID
       || p.scaleSource != bwd::ScaleSource::VALUE || context.deviceProperties.warpSize != 32
       || hipdnn_plugin_sdk::stripArchFeatures(context.deviceProperties.gcnArchName) != "gfx1250")
    {
        return false;
    }
    const auto& a
        = context.graph.getNodeWrapper(0).attributesAs<data_objects::SdpaBackwardAttributes>();
    return !a.alibi_mask() && !a.causal_mask_bottom_right()
           && a.diagonal_alignment() == data_objects::DiagonalAlignment::TOP_LEFT
           && a.left_bound().value_or(bwd::NO_WINDOW) == bwd::NO_WINDOW
           && (p.masked ? a.right_bound().value_or(0) == 0
                        : a.right_bound().value_or(bwd::NO_WINDOW) == bwd::NO_WINDOW);
}

std::variant<bwd::SdpaBwdProblem, bwd::Decline> matchSplitProblem(
    const MatchContext& context, std::optional<PitchRepack>& repack, bool* tightFp32 = nullptr)
{
    auto options = bwd::SPLIT_MATCH_OPTIONS;
    const bool isGfx1250
        = hipdnn_plugin_sdk::stripArchFeatures(context.deviceProperties.gcnArchName) == "gfx1250";
    auto matched = bwd::matchSdpaBackward(context, options);
    if(const auto* decline = std::get_if<bwd::Decline>(&matched);
       isGfx1250 && decline != nullptr && decline->cause == "layout")
    {
        options.acceptUnalignedDataStrides = true;
        auto tight = bwd::matchSdpaBackward(context, options);
        if(auto* problem = std::get_if<bwd::SdpaBwdProblem>(&tight))
        {
#if defined(HIPDNN_FLYDSL_GFX1250_BWD_PITCH)
            repack = oddPitchLayout(*problem);
            if(repack.has_value())
            {
                return tight;
            }
#else
            static_cast<void>(repack);
#endif
            if(matchesRuntimeFp32Wmma(context, *problem))
            {
                if(tightFp32 != nullptr)
                {
                    *tightFp32 = true;
                }
                return tight;
            }
        }
    }
    return matched;
}

constexpr std::string_view DIRECT_WIDTH_TOKEN = "direct_width";
constexpr std::string_view DIRECT_GRAPH_SYMBOL = "hipkernel.flydsl_sdpa_bwd_direct.graph_match";
constexpr std::string_view DIRECT_DKDV_SYMBOL = "hipkernel.flydsl_sdpa_bwd_direct.dkdv.dispatch";
constexpr std::string_view DIRECT_DQ_SYMBOL = "hipkernel.flydsl_sdpa_bwd_direct.dq.dispatch";

int64_t directWidthOf(const KernelDefinition& kernel)
{
    switch(flydsl_sdpa::integerMetadata(kernel, "bwd_policy").value_or(0))
    {
    case 53:
        return 59;
    case 54:
        return 111;
    case 55:
        return 203;
    default:
        return 0;
    }
}

std::variant<bwd::SdpaBwdProblem, bwd::Decline> matchDirectProblem(const MatchContext& context)
{
    if(context.graph.nodeCount() != 1 || context.deviceProperties.warpSize != 32
       || hipdnn_plugin_sdk::stripArchFeatures(context.deviceProperties.gcnArchName) != "gfx1250")
    {
        return bwd::Decline{};
    }
    const auto& node = context.graph.getNodeWrapper(0);
    if(node.attributesType() != data_objects::NodeAttributes::SdpaBackwardAttributes)
    {
        return bwd::Decline{};
    }
    const auto& a = node.attributesAs<data_objects::SdpaBackwardAttributes>();
    const auto* q = sdpa_graph::findTensor(context, a.q_tensor_uid());
    if(q == nullptr || q->dims() == nullptr || q->dims()->size() != 4
       || (q->dims()->Get(3) != 59 && q->dims()->Get(3) != 111 && q->dims()->Get(3) != 203))
    {
        return bwd::Decline{};
    }
    auto options = bwd::SPLIT_MATCH_OPTIONS;
    options.acceptUnalignedDataStrides = true;
    options.acceptDsink = false; // Direct dispatch has no prep slot.
    auto matched = bwd::matchSdpaBackward(context, options);
    const auto* p = std::get_if<bwd::SdpaBwdProblem>(&matched);
    if(p == nullptr)
    {
        return matched;
    }
    if(p->batch < 1 || p->seqLenQ < 1 || p->seqLenKv < 1 || p->numVHeads != p->numKvHeads
       || p->headDimV != p->headDimQk || p->paddingMask || p->ragged.any() || p->dropoutP != 0.0F
       || p->biasUid != bwd::NO_UID || p->dbiasUid != bwd::NO_UID
       || p->scaleSource != bwd::ScaleSource::VALUE)
    {
        return bwd::Decline{};
    }
    const bool causal = a.causal_mask() || a.right_bound().value_or(bwd::NO_WINDOW) == 0;
    const bool wide = p->headDimQk == 203 && p->dtype == data_objects::DataType::HALF && !causal;
    const bool square
        = (p->headDimQk == 59 && p->dtype == data_objects::DataType::HALF && !causal)
          || (p->headDimQk == 111 && p->dtype == data_objects::DataType::BFLOAT16 && causal);
    const auto right = causal ? 0 : bwd::NO_WINDOW;
    if((!wide && !square) || a.alibi_mask() || a.causal_mask_bottom_right()
       || a.diagonal_alignment() != data_objects::DiagonalAlignment::TOP_LEFT
       || a.left_bound().value_or(bwd::NO_WINDOW) != bwd::NO_WINDOW
       || a.right_bound().value_or(right) != right)
    {
        return bwd::Decline{};
    }

    const auto packed = [&](int64_t uid, int64_t heads, int64_t seq, bool stats = false) {
        const auto* t = sdpa_graph::findTensor(context, uid);
        const auto d = stats ? 1 : p->headDimQk;
        const bool headMajor = wide || stats;
        const std::array<int64_t, 4> dims{p->batch, heads, seq, d};
        const std::array<int64_t, 4> strides{
            heads * seq * d, headMajor ? seq * d : d, headMajor ? d : heads * d, 1};
        return t && t->dims() && t->strides()
               && t->data_type() == (stats ? data_objects::DataType::FLOAT : p->dtype)
               && std::equal(t->dims()->begin(), t->dims()->end(), dims.begin(), dims.end())
               && std::equal(
                   t->strides()->begin(), t->strides()->end(), strides.begin(), strides.end());
    };
    for(const auto uid : {a.q_tensor_uid(), a.o_tensor_uid(), a.do_tensor_uid(), a.dq_tensor_uid()})
    {
        if(!packed(uid, p->numHeads, p->seqLenQ))
        {
            return bwd::Decline{};
        }
    }
    for(const auto uid : {a.k_tensor_uid(), a.v_tensor_uid(), a.dk_tensor_uid(), a.dv_tensor_uid()})
    {
        if(!packed(uid, p->numKvHeads, p->seqLenKv))
        {
            return bwd::Decline{};
        }
    }
    if(!packed(a.stats_tensor_uid(), p->numHeads, p->seqLenQ, true))
    {
        return bwd::Decline{};
    }
    return matched;
}

bool supportsVariableWindow(const KernelDefinition& kernel, Slot slot)
{
    if(slot == Slot::PREP)
    {
        return true;
    }
    const auto primary
        = kernel.sources.find(std::string(slot == Slot::DKDV ? DKDV_LAUNCH : DQ_LAUNCH));
    const auto& source = primary == kernel.sources.end() ? kernel.source : primary->second;
    if(source.kind != KernelSourceKind::KPACK)
    {
        return false;
    }
    const auto& symbol = source.symbol;
    if(slot == Slot::DKDV)
    {
        return symbol == "fmha_bwd_dkdv_gfx1250_kernel_0"
               || symbol == "fmha_bwd_dkdv_f32_gfx1250_kernel_0";
    }
    return symbol == "fmha_bwd_dq_gfx1250_kernel_0" || symbol == "fmha_bwd_dq_f32_gfx1250_kernel_0";
}

/**
 * @brief Graph-scoped applicability: the shared backward matcher's contract with every
 *        option the split engine takes (FLOAT, an f32 bias, V heads of their own), with the
 *        proven shared workspace (SP-WS) and what every kernel_match needs bound.
 *
 * Each decline of a graph with an SDPA-backward node logs its rule or cause at INFO; any
 * other graph declines silently.
 */
std::optional<BoundTokens> matchSplitGraph(const MatchContext& context, bool direct)
{
    if(!native::hasSdpaBackwardNode(context))
    {
        return std::nullopt;
    }
    std::optional<PitchRepack> repack;
    bool tightFp32 = false;
    const auto matched
        = direct ? matchDirectProblem(context) : matchSplitProblem(context, repack, &tightFp32);
    if(const auto* decline = std::get_if<bwd::Decline>(&matched))
    {
        if(!direct)
        {
            native::logDecline(ENGINE_NAME, decline->cause, decline->detail);
        }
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
    const auto layout = direct ? native::WorkspaceLayout{} : provenLayout(problem, why);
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
    if(direct)
    {
        bound[std::string(DIRECT_WIDTH_TOKEN)] = problem.headDimQk;
    }
    if(matchesRuntimeFp32Wmma(context, problem))
    {
        bound[std::string(FP32_RUNTIME_TOKEN)] = int64_t{1};
        if(tightFp32)
        {
            bound[std::string(FP32_TIGHT_TOKEN)] = int64_t{1};
        }
    }
    bound[std::string(DROPOUT_TOKEN)] = int64_t{problem.dropoutP > 0.0F ? 1 : 0};
    const bool isGfx1250
        = hipdnn_plugin_sdk::stripArchFeatures(context.deviceProperties.gcnArchName) == "gfx1250";
    bound[std::string(VARIABLE_WINDOW_TOKEN)]
        = int64_t{isGfx1250 && perSequenceWindow(problem) ? 1 : 0};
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

    const auto sharedBytes = repack ? repack->sharedBytes : layout.sharedBytes;
    bound[std::string(WS_BYTES_TOKEN)] = static_cast<int64_t>(sharedBytes);
    bound[std::string(WS_SCRATCH_OFFSET_TOKEN)]
        = static_cast<int64_t>(repack ? sharedBytes : layout.scratchOffset);
    bound["bwd.repack_width_words"] = static_cast<int64_t>(repack ? repack->widthWords : 0);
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

std::optional<BoundTokens> flydslSdpaBwdSplitGraphMatches(const MatchContext& context)
{
    return matchSplitGraph(context, false);
}

std::optional<BoundTokens> flydslSdpaBwdDirectGraphMatches(const MatchContext& context)
{
    return matchSplitGraph(context, true);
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

bool matchesLocalSchedule(const MatchContext& context,
                          const MetadataValue& shape,
                          const GraphFacts& facts)
{
    namespace local = flydsl_sdpa_local_schedule;
    const bool causal = facts.graphClass == CLASS_CAUSAL;
    const bool legacy
        = local::matchesShape(shape, facts.seqLenQ, facts.seqLenKv, facts.headDimQk, causal);
    const bool fp16 = facts.seqLenQ == facts.seqLenKv
                      && (facts.headDimQk == 64 || facts.headDimQk == 128)
                      && local::matchesShape(shape,
                                             facts.seqLenQ,
                                             facts.seqLenKv,
                                             facts.headDimQk,
                                             causal,
                                             local::Profile::BWD_FP16_BSHD);
    const bool bf16Rect = facts.headDimQk == 64 && facts.graphClass == CLASS_PLAIN
                          && local::matchesShape(shape,
                                                 facts.seqLenQ,
                                                 facts.seqLenKv,
                                                 facts.headDimQk,
                                                 false,
                                                 local::Profile::BWD_BF16_RECT_BSHD);
    const bool fp32Short = facts.seqLenQ == facts.seqLenKv && facts.headDimQk >= 192
                           && facts.headDimQk <= 256 && (facts.headDimQk % 32) == 0
                           && local::matchesShape(shape,
                                                  facts.seqLenQ,
                                                  facts.seqLenKv,
                                                  facts.headDimQk,
                                                  causal,
                                                  local::Profile::BWD_FP32_SHORT_BSHD);
    if(hipdnn_plugin_sdk::stripArchFeatures(context.deviceProperties.gcnArchName) != "gfx1250"
       || facts.headDimQk != facts.headDimV || facts.dropout || facts.dbias
       || (facts.graphClass != CLASS_PLAIN && facts.graphClass != CLASS_CAUSAL)
       || (!legacy && !fp16 && !bf16Rect && !fp32Short) || context.graph.nodeCount() != 1)
    {
        return false;
    }
    const auto& node = context.graph.getNodeWrapper(0);
    if(node.attributesType() != data_objects::NodeAttributes::SdpaBackwardAttributes)
    {
        return false;
    }
    const auto& a = node.attributesAs<data_objects::SdpaBackwardAttributes>();
    if(a.padding_mask() || a.scale_tensor_uid().has_value() || a.causal_mask_bottom_right()
       || a.diagonal_alignment() != data_objects::DiagonalAlignment::TOP_LEFT
       || a.left_bound().value_or(bwd::NO_WINDOW) != bwd::NO_WINDOW
       || a.right_bound().value_or(bwd::NO_WINDOW) > 0)
    {
        return false;
    }
    auto dtype = data_objects::DataType::BFLOAT16;
    if(fp32Short)
    {
        dtype = data_objects::DataType::FLOAT;
    }
    else if(fp16)
    {
        dtype = data_objects::DataType::HALF;
    }
    const int64_t heads = fp32Short ? 4 : 16;
    const int64_t kvHeads = fp32Short ? 2 : 4;
    for(const auto uid : {a.q_tensor_uid(), a.o_tensor_uid(), a.do_tensor_uid(), a.dq_tensor_uid()})
    {
        if(!local::matchesOperand(context, uid, heads, facts.seqLenQ, facts.headDimQk, dtype))
        {
            return false;
        }
    }
    for(const auto uid : {a.k_tensor_uid(), a.v_tensor_uid(), a.dk_tensor_uid(), a.dv_tensor_uid()})
    {
        if(!local::matchesOperand(context, uid, kvHeads, facts.seqLenKv, facts.headDimQk, dtype))
        {
            return false;
        }
    }
    return local::matchesOperand(
        context, a.stats_tensor_uid(), heads, facts.seqLenQ, 1, data_objects::DataType::FLOAT);
}

constexpr size_t C2_WORKSPACE_CEILING = size_t{33} * 1024 * 1024;
constexpr size_t SPLIT_Q_WORKSPACE_CEILING = size_t{64} * 1024 * 1024;
constexpr int64_t SELECTIVE_PREFIX_POLICY = 9;
constexpr int32_t SELECTIVE_PREFIX_KEYS = 896;
constexpr int64_t SELECTIVE_UNMASKED_POLICY = 13;
constexpr int64_t FP16_TRANSPOSE_POLICY = 20;
constexpr int64_t D64_DQ_TDM_POLICY = 21;
constexpr int64_t D64_DKDV_TDM_SHORT_POLICY = 22;
constexpr int64_t D256_DQ_WIDE_POLICY = 26;
constexpr int64_t D256_DKDV_Q16_POLICY = 27;
constexpr int64_t FP16_D256_PAIRED_RELAY_POLICY = 30;
constexpr int64_t FP16_D64_RELAY_POLICY = 31;
constexpr int64_t BF16_D64_TDM_POLICY = 32;
constexpr int64_t D32_PAIRED_TDM_POLICY = 34;
constexpr int64_t BF16_PLAIN_TRANSPOSE_POLICY = 35;
constexpr int64_t D256_PINNED_PRODUCER_POLICY = 36;
constexpr int64_t D128_Q64_DKDV_POLICY = 39;
constexpr int64_t D64_MQA_PLAIN_C4_POLICY = 40;
constexpr int64_t D64_MQA_CAUSAL_C4_POLICY = 41;
constexpr int64_t D64_MQA_PLAIN_C8_POLICY = 42;
constexpr int64_t D64_MQA_CAUSAL_C8_POLICY = 43;
constexpr int64_t D64_MQA_PLAIN_C2_POLICY = 44;
constexpr int64_t D64_MQA_CAUSAL_C2_POLICY = 45;
constexpr int64_t D64_MQA_SHORT_DQ_POLICY = 46;
constexpr int64_t FP16_D256_MQA_C1_POLICY = 47;
constexpr int64_t FP16_D256_MQA_C4_POLICY = 48;
constexpr int64_t FP16_D256_MQA_C8_POLICY = 49;
constexpr int64_t FP16_D256_MQA_DQ_POLICY = 50;
constexpr int64_t BF16_D256_MQA_DKDV_POLICY = 51;
constexpr int64_t BF16_D256_MQA_DQ_POLICY = 52;
constexpr int64_t D128_TDM_RING_POLICY = 56;
constexpr int64_t D192_MIXED_DQ_POLICY = 57;
constexpr int64_t FP16_D128_RING_POLICY = 58;
constexpr int64_t FP16_D128_LOW_VGPR_RING_POLICY = 59;
constexpr int64_t LONG_PLAIN_D128_RING_POLICY = 62;
constexpr int64_t SPLIT_Q_POLICY = 64;
constexpr int64_t SPLIT_Q_F16_POLICY = 65;
constexpr unsigned int SPLIT_Q_SPLITS = 4;

bool isFp16D256MqaSplitPolicy(int64_t policy)
{
    return policy == FP16_D256_MQA_C4_POLICY || policy == FP16_D256_MQA_C8_POLICY;
}

bool isD64MqaSplitPolicy(int64_t policy)
{
    return policy >= D64_MQA_PLAIN_C4_POLICY && policy <= D64_MQA_CAUSAL_C2_POLICY;
}

bool isD64MqaCausalPolicy(int64_t policy)
{
    return policy == D64_MQA_CAUSAL_C4_POLICY || policy == D64_MQA_CAUSAL_C8_POLICY
           || policy == D64_MQA_CAUSAL_C2_POLICY;
}

bool matchesD64MqaSplitGeometry(int64_t policy, int64_t batch, int64_t q, int64_t k)
{
    if(batch == 4)
    {
        return policy != D64_MQA_PLAIN_C8_POLICY && policy != D64_MQA_CAUSAL_C8_POLICY && q == 1023
               && k == 1024;
    }
    return batch == 1
           && (isD64MqaCausalPolicy(policy) ? (q == 1024 && k == 1023) : (q == 1023 && k == 1024));
}

bool isPrefixPolicy(int64_t policy)
{
    return policy == SELECTIVE_PREFIX_POLICY;
}

bool matchesSelectiveShape(const GraphFacts& facts)
{
    return facts.seqLenQ == 2048 && facts.numHeads == 28;
}

unsigned int gradientSplits(int64_t policy)
{
    switch(policy)
    {
    case SELECTIVE_PREFIX_POLICY:
    case 10:
        return 2;
    case 11:
        return 3;
    case 12:
        return 4;
    case 2:
    case D64_MQA_PLAIN_C2_POLICY:
    case D64_MQA_CAUSAL_C2_POLICY:
        return 2;
    case 6:
        return 3;
    case 7:
    case D64_MQA_PLAIN_C4_POLICY:
    case D64_MQA_CAUSAL_C4_POLICY:
    case FP16_D256_MQA_C4_POLICY:
    case SPLIT_Q_POLICY:
    case SPLIT_Q_F16_POLICY:
        return 4;
    case D64_MQA_PLAIN_C8_POLICY:
    case D64_MQA_CAUSAL_C8_POLICY:
    case FP16_D256_MQA_C8_POLICY:
        return 8;
    default:
        return 0;
    }
}

size_t c2PartialBytes(int64_t length, unsigned int splits = 2)
{
    return static_cast<size_t>(length) * 4 * 128 * splits * 2 * sizeof(float);
}

size_t c2SharedBytes(int64_t length, int64_t heads)
{
    return 2 * native::alignedUp(static_cast<size_t>(length * heads) * sizeof(float));
}

bool matchesLongCausalBshd(const MatchContext& context, const GraphFacts& facts)
{
    namespace local = flydsl_sdpa_local_schedule;
    const auto sq = facts.seqLenQ;
    const auto heads = facts.numHeads;
    const auto kvHeads = facts.numKvHeads;
    if(hipdnn_plugin_sdk::stripArchFeatures(context.deviceProperties.gcnArchName) != "gfx1250"
       || facts.dtype != "bf16" || facts.graphClass != CLASS_CAUSAL || facts.batch != 1
       || facts.headDimQk != 128 || facts.headDimV != 128 || facts.numVHeads != kvHeads
       || sq != facts.seqLenKv || sq < 2048 || sq > 4096 || heads < 24 || heads > 40
       || heads % 4 != 0 || kvHeads != 4
       || c2SharedBytes(sq, heads) + c2PartialBytes(sq) > C2_WORKSPACE_CEILING || facts.dropout
       || facts.dbias || context.graph.nodeCount() != 1)
    {
        return false;
    }
    const auto& node = context.graph.getNodeWrapper(0);
    if(node.attributesType() != data_objects::NodeAttributes::SdpaBackwardAttributes)
    {
        return false;
    }
    const auto& a = node.attributesAs<data_objects::SdpaBackwardAttributes>();
    if(a.padding_mask() || a.scale_tensor_uid().has_value() || a.causal_mask_bottom_right()
       || a.diagonal_alignment() != data_objects::DiagonalAlignment::TOP_LEFT
       || a.left_bound().value_or(bwd::NO_WINDOW) != bwd::NO_WINDOW
       || a.right_bound().value_or(0) != 0)
    {
        return false;
    }
    for(const auto uid : {a.q_tensor_uid(), a.o_tensor_uid(), a.do_tensor_uid(), a.dq_tensor_uid()})
    {
        if(!local::matchesOperand(context, uid, heads, sq, 128))
        {
            return false;
        }
    }
    for(const auto uid : {a.k_tensor_uid(), a.v_tensor_uid(), a.dk_tensor_uid(), a.dv_tensor_uid()})
    {
        if(!local::matchesOperand(context, uid, kvHeads, sq, 128))
        {
            return false;
        }
    }
    const auto* stats = flydsl_sdpa::findTensor(context, a.stats_tensor_uid());
    if(stats == nullptr || stats->ragged_offset_tensor_uid().has_value()
       || stats->data_type() != data_objects::DataType::FLOAT || stats->dims() == nullptr
       || stats->strides() == nullptr || stats->dims()->size() != 4
       || stats->strides()->size() != 4)
    {
        return false;
    }
    const auto& dims = *stats->dims();
    const auto& strides = *stats->strides();
    return dims.Get(0) == 1 && dims.Get(1) == heads && dims.Get(2) == sq && dims.Get(3) == 1
           && strides.Get(1) == sq && strides.Get(2) == 1;
}

bool matchesRelayBshd(const MatchContext& context, const GraphFacts& facts, bool causal)
{
    const auto batch = facts.batch;
    const auto qHeads = facts.numHeads;
    const auto kvHeads = facts.numKvHeads;
    const auto seq = facts.seqLenQ;
    const bool validHeads = batch >= 1 && kvHeads > 0 && qHeads >= kvHeads && qHeads % kvHeads == 0;
    const bool eligible = validHeads && (causal ? seq >= 2048 : seq >= 6144);
    if(!eligible || context.graph.nodeCount() != 1 || facts.dtype != "bf16"
       || facts.graphClass != (causal ? CLASS_CAUSAL : CLASS_PLAIN) || facts.numVHeads != kvHeads
       || facts.seqLenKv != seq || facts.headDimQk != 128 || facts.headDimV != 128 || facts.dropout
       || facts.dbias
       || hipdnn_plugin_sdk::stripArchFeatures(context.deviceProperties.gcnArchName) != "gfx1250")
    {
        return false;
    }
    const auto& node = context.graph.getNodeWrapper(0);
    if(node.attributesType() != data_objects::NodeAttributes::SdpaBackwardAttributes)
    {
        return false;
    }
    const auto& a = node.attributesAs<data_objects::SdpaBackwardAttributes>();
    if(a.padding_mask() || a.alibi_mask() || a.attn_mask_tensor_uid().has_value()
       || a.scale_tensor_uid().has_value() || a.causal_mask() != causal
       || a.causal_mask_bottom_right()
       || (causal && a.diagonal_alignment() != data_objects::DiagonalAlignment::TOP_LEFT)
       || a.left_bound().value_or(bwd::NO_WINDOW) != bwd::NO_WINDOW
       || a.right_bound().value_or(causal ? 0 : bwd::NO_WINDOW) != (causal ? 0 : bwd::NO_WINDOW))
    {
        return false;
    }
    const auto packed = [&](int64_t uid, int64_t heads) {
        constexpr int64_t WIDTH = 128;
        const auto* tensor = flydsl_sdpa::findTensor(context, uid);
        if(tensor == nullptr || tensor->ragged_offset_tensor_uid().has_value()
           || tensor->data_type() != data_objects::DataType::BFLOAT16 || tensor->dims() == nullptr
           || tensor->strides() == nullptr || tensor->dims()->size() != 4
           || tensor->strides()->size() != 4)
        {
            return false;
        }
        const auto& dims = *tensor->dims();
        const auto& strides = *tensor->strides();
        return dims.Get(0) == batch && dims.Get(1) == heads && dims.Get(2) == seq
               && dims.Get(3) == WIDTH && (batch == 1 || strides.Get(0) == heads * seq * WIDTH)
               && strides.Get(1) == WIDTH && strides.Get(2) == heads * WIDTH && strides.Get(3) == 1;
    };
    for(const auto uid : {a.q_tensor_uid(), a.o_tensor_uid(), a.do_tensor_uid(), a.dq_tensor_uid()})
    {
        if(!packed(uid, qHeads))
        {
            return false;
        }
    }
    for(const auto uid : {a.k_tensor_uid(), a.v_tensor_uid(), a.dk_tensor_uid(), a.dv_tensor_uid()})
    {
        if(!packed(uid, kvHeads))
        {
            return false;
        }
    }
    const auto* stats = flydsl_sdpa::findTensor(context, a.stats_tensor_uid());
    return stats != nullptr && !stats->ragged_offset_tensor_uid().has_value()
           && stats->data_type() == data_objects::DataType::FLOAT && stats->dims() != nullptr
           && stats->strides() != nullptr && stats->dims()->size() == 4
           && stats->strides()->size() == 4 && stats->dims()->Get(0) == batch
           && stats->dims()->Get(1) == qHeads && stats->dims()->Get(2) == seq
           && stats->dims()->Get(3) == 1 && stats->strides()->Get(1) == seq
           && stats->strides()->Get(2) == 1
           && (batch == 1 || stats->strides()->Get(0) == qHeads * seq);
}

enum class D256Schedule
{
    WIDE_PRODUCER,
    DQ_WIDE,
    Q16_PRODUCER,
};

bool matchesQualifiedD256(const MatchContext& context,
                          const GraphFacts& facts,
                          D256Schedule schedule)
{
    const auto heads = facts.numHeads;
    const auto kvHeads = facts.numKvHeads;
    const auto sq = facts.seqLenQ;
    const auto sk = facts.seqLenKv;
    const bool validGqa = kvHeads >= 1 && heads >= kvHeads && (heads % kvHeads) == 0;
    const bool tileAligned = sq >= 1024 && sk >= 1024 && (sq % 64) == 0 && (sk % 64) == 0;
    const bool square = sq == sk;
    const bool longKeyRect = !square && sk > sq && kvHeads < heads;
    bool scheduleFits = false;
    switch(schedule)
    {
    case D256Schedule::WIDE_PRODUCER:
        scheduleFits = (square && sq >= 8192) || longKeyRect;
        break;
    case D256Schedule::DQ_WIDE:
    case D256Schedule::Q16_PRODUCER:
        scheduleFits = square && sq >= 2048 && sq <= 16384;
        break;
    default:
        return false;
    }
    if(!validGqa || !tileAligned || !scheduleFits
       || hipdnn_plugin_sdk::stripArchFeatures(context.deviceProperties.gcnArchName) != "gfx1250"
       || facts.dtype != "bf16" || facts.graphClass != CLASS_CAUSAL || facts.batch < 1
       || facts.numVHeads != facts.numKvHeads || facts.headDimQk != 256 || facts.headDimV != 256
       || facts.dropout || facts.dbias || context.graph.nodeCount() != 1)
    {
        return false;
    }
    const auto& a
        = context.graph.getNodeWrapper(0).attributesAs<data_objects::SdpaBackwardAttributes>();
    const auto alignment = longKeyRect ? data_objects::DiagonalAlignment::BOTTOM_RIGHT
                                       : data_objects::DiagonalAlignment::TOP_LEFT;
    if(a.padding_mask() || a.alibi_mask() || a.attn_mask_tensor_uid().has_value()
       || a.scale_tensor_uid().has_value() || !a.causal_mask() || a.causal_mask_bottom_right()
       || a.diagonal_alignment() != alignment
       || a.left_bound().value_or(bwd::NO_WINDOW) != bwd::NO_WINDOW
       || a.right_bound().value_or(0) != 0)
    {
        return false;
    }
    for(const auto uid : {a.q_tensor_uid(), a.o_tensor_uid(), a.do_tensor_uid(), a.dq_tensor_uid()})
    {
        if(!flydsl_sdpa_local_schedule::matchesOperand(context, uid, heads, sq, 256))
        {
            return false;
        }
    }
    for(const auto uid : {a.k_tensor_uid(), a.v_tensor_uid(), a.dk_tensor_uid(), a.dv_tensor_uid()})
    {
        if(!flydsl_sdpa_local_schedule::matchesOperand(context, uid, facts.numKvHeads, sk, 256))
        {
            return false;
        }
    }
    const auto* stats = flydsl_sdpa::findTensor(context, a.stats_tensor_uid());
    return stats != nullptr && !stats->ragged_offset_tensor_uid().has_value()
           && stats->data_type() == data_objects::DataType::FLOAT && stats->dims() != nullptr
           && stats->strides() != nullptr && stats->dims()->size() == 4
           && stats->strides()->size() == 4 && stats->dims()->Get(0) == 1
           && stats->dims()->Get(1) == heads && stats->dims()->Get(2) == sq
           && stats->dims()->Get(3) == 1 && stats->strides()->Get(1) == sq
           && stats->strides()->Get(2) == 1;
}

constexpr int64_t FP32_WMMA_D64_POLICY = 1100;
constexpr int64_t FP32_WMMA_D128_POLICY = 1101;
constexpr int64_t FP32_WMMA_D32_POLICY = 1102;
constexpr int64_t FP32_WMMA_D203_POLICY = 1103;
constexpr int64_t FP32_WMMA_RUNTIME_FIRST = 1110;
constexpr int64_t FP32_WMMA_RUNTIME_WIDE = 1113;
constexpr int64_t FP32_WMMA_BIAS_D64_POLICY = 1121;
constexpr int64_t FP32_WMMA_BIAS_D128_POLICY = 1122;
constexpr unsigned FP32_WMMA_CHANNEL_SLICES = 4;
constexpr unsigned FP32_WMMA_D203_CHANNELS = 4;
constexpr unsigned FP32_WMMA_D203_HEADS_PER_KV = 5;
constexpr unsigned FP32_WMMA_D203_MERGE_ROWS = 8;

bool isFp32BiasWmmaPolicy(int64_t policy)
{
    return policy == FP32_WMMA_BIAS_D64_POLICY || policy == FP32_WMMA_BIAS_D128_POLICY;
}
bool matchesFp32Wmma(const MatchContext& context,
                     const GraphFacts& facts,
                     int64_t width,
                     bool tileAligned = false)
{
    const auto batch = facts.batch;
    const auto seq = facts.seqLenQ;
    const auto heads = facts.numHeads;
    const bool qualified
        = tileAligned ? seq >= 128 && seq % 32 == 0
                      : ((batch == 64 && seq == 512 && heads == (width == 128 ? 8 : 16))
                         || (width == 32 && batch == 256 && heads == 16 && seq == 256)
                         || (width == 64 && seq == 256
                             && ((batch == 64 && heads == 8) || (batch == 16 && heads == 16)))
                         || (width == 128 && batch == 64 && heads == 8 && seq == 64));
    if(hipdnn_plugin_sdk::stripArchFeatures(context.deviceProperties.gcnArchName) != "gfx1250"
       || facts.dtype != "fp32" || facts.graphClass != CLASS_PLAIN || facts.dropout || facts.dbias
       || !qualified || facts.numKvHeads != heads || facts.seqLenKv != seq
       || facts.headDimQk != width || facts.headDimV != width || context.graph.nodeCount() != 1)
    {
        return false;
    }
    const auto& a
        = context.graph.getNodeWrapper(0).attributesAs<data_objects::SdpaBackwardAttributes>();
    if(a.padding_mask() || a.alibi_mask() || a.attn_mask_tensor_uid().has_value()
       || a.scale_tensor_uid().has_value() || a.causal_mask() || a.causal_mask_bottom_right()
       || a.left_bound().value_or(bwd::NO_WINDOW) != bwd::NO_WINDOW
       || a.right_bound().value_or(bwd::NO_WINDOW) != bwd::NO_WINDOW)
    {
        return false;
    }
    const auto packed = [&](auto uid, int64_t d, bool stats) {
        const auto* t = flydsl_sdpa::findTensor(context, uid);
        return t != nullptr && !t->ragged_offset_tensor_uid().has_value()
               && t->data_type() == data_objects::DataType::FLOAT && t->dims() != nullptr
               && t->strides() != nullptr && t->dims()->size() == 4 && t->strides()->size() == 4
               && t->dims()->Get(0) == batch && t->dims()->Get(1) == heads
               && t->dims()->Get(2) == seq && t->dims()->Get(3) == d
               && t->strides()->Get(0) == heads * seq * d
               && t->strides()->Get(1) == (stats ? seq : d)
               && t->strides()->Get(2) == (stats ? 1 : heads * d) && t->strides()->Get(3) == 1;
    };
    for(const auto uid : {a.q_tensor_uid(),
                          a.k_tensor_uid(),
                          a.v_tensor_uid(),
                          a.o_tensor_uid(),
                          a.do_tensor_uid(),
                          a.dq_tensor_uid(),
                          a.dk_tensor_uid(),
                          a.dv_tensor_uid()})
    {
        if(!packed(uid, width, false))
        {
            return false;
        }
    }
    return packed(a.stats_tensor_uid(), 1, true);
}

bool matchesPackedBackward(const MatchContext& context,
                           const GraphFacts& facts,
                           const data_objects::SdpaBackwardAttributes& a,
                           data_objects::DataType dtype,
                           bool headMajor)
{
    const auto packed = [&](int64_t uid, int64_t heads, int64_t seq, bool stats) {
        const auto* t = flydsl_sdpa::findTensor(context, uid);
        if(!t || t->ragged_offset_tensor_uid().has_value()
           || t->data_type() != (stats ? data_objects::DataType::FLOAT : dtype) || !t->dims()
           || t->dims()->size() != 4 || !t->strides() || t->strides()->size() != 4)
        {
            return false;
        }
        const auto d = stats ? 1 : facts.headDimQk;
        const std::array<int64_t, 4> dims{facts.batch, heads, seq, d};
        const bool dense = stats || headMajor;
        const std::array<int64_t, 4> strides{
            heads * seq * d, dense ? seq * d : d, dense ? d : heads * d, 1};
        for(uint32_t i = 0; i < dims.size(); ++i)
        {
            if(t->dims()->Get(i) != dims[i] || (dims[i] > 1 && t->strides()->Get(i) != strides[i]))
            {
                return false;
            }
        }
        return true;
    };
    for(const auto uid : {a.q_tensor_uid(), a.o_tensor_uid(), a.do_tensor_uid(), a.dq_tensor_uid()})
    {
        if(!packed(uid, facts.numHeads, facts.seqLenQ, false))
        {
            return false;
        }
    }
    for(const auto uid : {a.k_tensor_uid(), a.v_tensor_uid(), a.dk_tensor_uid(), a.dv_tensor_uid()})
    {
        if(!packed(uid, facts.numKvHeads, facts.seqLenKv, false))
        {
            return false;
        }
    }
    return packed(a.stats_tensor_uid(), facts.numHeads, facts.seqLenQ, true);
}

bool matchesFp32D203Wmma(const MatchContext& context, const GraphFacts& facts)
{
    if(context.graph.nodeCount() != 1 || context.deviceProperties.warpSize != 32
       || hipdnn_plugin_sdk::stripArchFeatures(context.deviceProperties.gcnArchName) != "gfx1250"
       || facts.graphClass != CLASS_PLAIN || facts.dtype != "fp32" || facts.dropout || facts.dbias
       || facts.batch != 1 || facts.numHeads != 10 || facts.numKvHeads != 2 || facts.numVHeads != 2
       || facts.seqLenQ < 1 || facts.seqLenKv != 579 || facts.headDimQk != 203
       || facts.headDimV != 203)
    {
        return false;
    }
    const auto& a
        = context.graph.getNodeWrapper(0).attributesAs<data_objects::SdpaBackwardAttributes>();
    return !a.padding_mask() && !a.alibi_mask() && !a.attn_mask_tensor_uid().has_value()
           && !a.scale_tensor_uid().has_value() && !a.causal_mask() && !a.causal_mask_bottom_right()
           && a.left_bound().value_or(bwd::NO_WINDOW) == bwd::NO_WINDOW
           && a.right_bound().value_or(bwd::NO_WINDOW) == bwd::NO_WINDOW
           && matchesPackedBackward(context, facts, a, data_objects::DataType::FLOAT, true);
}

size_t fp32D203C2Bytes(const bwd::SdpaBwdProblem& problem)
{
    const auto plane = static_cast<size_t>(problem.numHeads * problem.seqLenKv * problem.headDimQk)
                       * sizeof(float);
    return 2 * plane;
}

bool matchesPackedBshdBackward(const MatchContext& context,
                               const GraphFacts& facts,
                               const data_objects::SdpaBackwardAttributes& a,
                               data_objects::DataType dtype)
{
    return matchesPackedBackward(context, facts, a, dtype, false);
}

bool matchesBf16PlainTranspose(const MatchContext& context, const GraphFacts& facts)
{
    const auto width = facts.headDimQk;
    const auto q = facts.seqLenQ;
    const auto k = facts.seqLenKv;
    const auto h = facts.numHeads;
    const auto b = facts.batch;
    const bool measured = (width == 64 || width == 128) && b >= 1 && h >= 1 && q >= 512 && k >= 512;
    if(!measured || context.graph.nodeCount() != 1 || facts.dtype != "bf16"
       || facts.graphClass != CLASS_PLAIN || facts.headDimV != width || facts.dropout || facts.dbias
       || facts.numKvHeads != h || facts.numVHeads != h
       || hipdnn_plugin_sdk::stripArchFeatures(context.deviceProperties.gcnArchName) != "gfx1250")
    {
        return false;
    }
    const auto& a
        = context.graph.getNodeWrapper(0).attributesAs<data_objects::SdpaBackwardAttributes>();
    return !a.padding_mask() && !a.seq_len_q_tensor_uid().has_value()
           && !a.seq_len_kv_tensor_uid().has_value() && !a.alibi_mask()
           && !a.attn_mask_tensor_uid().has_value() && !a.scale_tensor_uid().has_value()
           && !a.causal_mask() && !a.causal_mask_bottom_right()
           && a.diagonal_alignment() == data_objects::DiagonalAlignment::TOP_LEFT
           && a.left_bound().value_or(bwd::NO_WINDOW) == bwd::NO_WINDOW
           && a.right_bound().value_or(bwd::NO_WINDOW) == bwd::NO_WINDOW
           && matchesPackedBshdBackward(context, facts, a, data_objects::DataType::BFLOAT16);
}

bool isD128ShortVisiblePrefix(const GraphFacts& facts)
{
    return facts.batch == 1 && facts.numHeads == 32 && facts.numKvHeads == 8 && facts.seqLenQ == 256
           && facts.seqLenKv == 4096;
}

bool matchesD128Q64Producer(const MatchContext& context, const GraphFacts& facts)
{
    const bool trimmed = isD128ShortVisiblePrefix(facts);
    const bool gqa = facts.batch >= 1 && facts.numKvHeads > 0 && facts.numHeads > facts.numKvHeads
                     && facts.numHeads % facts.numKvHeads == 0 && facts.seqLenQ >= 256
                     && facts.seqLenKv >= facts.seqLenQ;
    if(!(gqa || trimmed) || context.graph.nodeCount() != 1 || facts.dtype != "bf16"
       || facts.graphClass != CLASS_CAUSAL || facts.headDimQk != 128 || facts.headDimV != 128
       || facts.dropout || facts.dbias || facts.numKvHeads != facts.numVHeads
       || hipdnn_plugin_sdk::stripArchFeatures(context.deviceProperties.gcnArchName) != "gfx1250")
    {
        return false;
    }
    const auto& a
        = context.graph.getNodeWrapper(0).attributesAs<data_objects::SdpaBackwardAttributes>();
    return !a.padding_mask() && !a.seq_len_q_tensor_uid().has_value()
           && !a.seq_len_kv_tensor_uid().has_value() && !a.alibi_mask()
           && !a.attn_mask_tensor_uid().has_value() && !a.scale_tensor_uid().has_value()
           && (a.causal_mask() || (trimmed && a.right_bound().value_or(bwd::NO_WINDOW) == 0))
           && !a.causal_mask_bottom_right()
           && a.diagonal_alignment() == data_objects::DiagonalAlignment::TOP_LEFT
           && a.left_bound().value_or(bwd::NO_WINDOW) == bwd::NO_WINDOW
           && a.right_bound().value_or(0) == 0
           && matchesPackedBshdBackward(context, facts, a, data_objects::DataType::BFLOAT16);
}

bool matchesRecoveredD128Plain(const MatchContext& context, const GraphFacts& facts)
{
    const auto q = facts.seqLenQ;
    const auto k = facts.seqLenKv;
    const auto h = facts.numHeads;
    const auto hk = facts.numKvHeads;
    const auto batch = facts.batch;
    const bool eligible = batch >= 1 && hk > 0 && h >= hk && h % hk == 0 && q >= 512 && k >= 512;
    if(!eligible || context.graph.nodeCount() != 1 || facts.numVHeads != hk || facts.dtype != "bf16"
       || facts.graphClass != CLASS_PLAIN || facts.headDimQk != 128 || facts.headDimV != 128
       || facts.dropout || facts.dbias
       || hipdnn_plugin_sdk::stripArchFeatures(context.deviceProperties.gcnArchName) != "gfx1250")
    {
        return false;
    }
    const auto& a
        = context.graph.getNodeWrapper(0).attributesAs<data_objects::SdpaBackwardAttributes>();
    return !a.padding_mask() && !a.seq_len_q_tensor_uid().has_value()
           && !a.seq_len_kv_tensor_uid().has_value() && !a.alibi_mask()
           && !a.attn_mask_tensor_uid().has_value() && !a.scale_tensor_uid().has_value()
           && !a.causal_mask() && !a.causal_mask_bottom_right()
           && a.diagonal_alignment() == data_objects::DiagonalAlignment::TOP_LEFT
           && a.left_bound().value_or(bwd::NO_WINDOW) == bwd::NO_WINDOW
           && a.right_bound().value_or(bwd::NO_WINDOW) == bwd::NO_WINDOW
           && matchesPackedBshdBackward(context, facts, a, data_objects::DataType::BFLOAT16);
}

bool matchesD32PairedTdm(const MatchContext& context, const GraphFacts& facts)
{
    const bool bf16 = facts.dtype == "bf16";
    const bool causal = facts.graphClass == CLASS_CAUSAL;
    // The measured D32 rectangle uses MHA. Other masks, layouts and geometries
    // retain the generic producer.
    if(context.graph.nodeCount() != 1 || facts.headDimQk != 32 || facts.headDimV != 32
       || facts.batch < 1 || facts.numHeads < 1 || facts.numKvHeads != facts.numHeads
       || facts.numVHeads != facts.numHeads || facts.seqLenQ < 64 || facts.seqLenKv < 64
       || facts.dropout || facts.dbias
       || (bf16 ? facts.graphClass != CLASS_PLAIN : facts.dtype != "f16" || !causal)
       || hipdnn_plugin_sdk::stripArchFeatures(context.deviceProperties.gcnArchName) != "gfx1250")
    {
        return false;
    }

    const auto& a
        = context.graph.getNodeWrapper(0).attributesAs<data_objects::SdpaBackwardAttributes>();
    const auto right = causal ? 0 : bwd::NO_WINDOW;
    return !a.padding_mask() && !a.seq_len_q_tensor_uid().has_value()
           && !a.seq_len_kv_tensor_uid().has_value() && !a.alibi_mask()
           && !a.attn_mask_tensor_uid().has_value() && !a.scale_tensor_uid().has_value()
           && a.causal_mask() == causal && !a.causal_mask_bottom_right()
           && a.diagonal_alignment() == data_objects::DiagonalAlignment::TOP_LEFT
           && a.left_bound().value_or(bwd::NO_WINDOW) == bwd::NO_WINDOW
           && a.right_bound().value_or(right) == right
           && matchesPackedBshdBackward(context,
                                        facts,
                                        a,
                                        bf16 ? data_objects::DataType::BFLOAT16
                                             : data_objects::DataType::HALF);
}

bool matchesLengthMaskSchedule(Slot slot,
                               const MatchContext& context,
                               const GraphFacts& facts,
                               int64_t policy)
{
    if(slot == Slot::PREP || (policy == 6005 && slot != Slot::DKDV)
       || context.graph.nodeCount() != 1 || facts.dropout || facts.dbias
       || facts.numVHeads != facts.numKvHeads || facts.headDimQk != facts.headDimV
       || hipdnn_plugin_sdk::stripArchFeatures(context.deviceProperties.gcnArchName) != "gfx1250")
    {
        return false;
    }
    struct Region
    {
        int64_t batch, heads, kvHeads, sq, sk, width, producer;
        bool bf16, causal;
        bool dqOnly = false;
    };
    const bool d64Split = isD64MqaSplitPolicy(policy);
    if((d64Split && slot != Slot::DKDV) || (policy == D64_MQA_SHORT_DQ_POLICY && slot != Slot::DQ))
    {
        return false;
    }
    // Measured packed BSHD crossovers. Off-table shapes retain the generic split route.
    constexpr std::array<Region, 29> REGIONS{{
        {4, 8, 1, 128, 217, 128, 5001, false, true},
        {4, 9, 9, 2048, 2048, 128, 5001, false, true},
        {4, 8, 1, 1024, 1023, 128, 5001, false, true},
        {1, 8, 1, 1024, 1024, 128, 5002, false, false},
        {4, 8, 1, 1024, 1024, 128, 5002, false, false},
        {4, 9, 9, 113, 211, 128, 5002, false, false},
        {4, 8, 8, 512, 256, 128, 5002, false, false},
        {4, 8, 1, 512, 256, 128, 5002, false, false},
        {4, 8, 1, 1023, 1024, 128, 5005, true, true},
        {1, 8, 1, 2048, 2048, 128, 5005, true, true},
        {4, 9, 9, 1024, 1023, 128, 5005, true, true},
        {4, 8, 8, 2048, 2048, 128, 5005, true, true},
        {4, 8, 1, 512, 256, 64, 5007, true, false},
        {4, 8, 1, 1023, 1024, 64, 5007, true, false},
        {1, 8, 1, 1024, 1024, 64, 5007, true, false},
        {1, 8, 1, 113, 203, 128, 5013, false, false},
        {4, 8, 8, 2048, 2048, 128, 5026, true, false},
        {4, 8, 1, 1023, 1024, 64, 5028, true, true},
        {1, 8, 1, 1023, 1024, 64, D64_MQA_SHORT_DQ_POLICY, true, false},
        {1, 8, 1, 256, 512, 64, 5028, true, true, true},
        {1, 8, 8, 1024, 1023, 64, D64_DKDV_TDM_SHORT_POLICY, true, false},
        {1, 8, 8, 1024, 1023, 64, D64_DQ_TDM_POLICY, true, false},
        {1, 8, 1, 1023, 1024, 256, FP16_D256_MQA_C1_POLICY, false, true},
        {1, 8, 1, 1023, 1024, 256, FP16_D256_MQA_C4_POLICY, false, true},
        {1, 8, 1, 1023, 1024, 256, FP16_D256_MQA_C8_POLICY, false, true},
        {1, 8, 1, 1023, 1024, 256, FP16_D256_MQA_DQ_POLICY, false, true, true},
        {4, 8, 1, 128, 217, 256, BF16_D256_MQA_DKDV_POLICY, true, false},
        {4, 8, 1, 128, 217, 256, BF16_D256_MQA_DQ_POLICY, true, false, true},
        {4, 8, 8, 1024, 1024, 256, 6005, true, false},
    }};
    const bool causal = facts.graphClass == CLASS_CAUSAL;
    const bool bf16 = facts.dtype == "bf16";
    if((!causal && facts.graphClass != CLASS_PLAIN) || (!bf16 && facts.dtype != "f16"))
    {
        return false;
    }
    const auto shapeMatches = [&](const Region& r) {
        const auto expected = slot == Slot::DQ && r.producer == 5013 ? 5002 : r.producer;
        return expected == policy && (!r.dqOnly || slot == Slot::DQ) && r.bf16 == bf16
               && r.causal == causal && r.batch == facts.batch && r.heads == facts.numHeads
               && r.kvHeads == facts.numKvHeads && r.sq == facts.seqLenQ && r.sk == facts.seqLenKv
               && r.width == facts.headDimQk;
    };
    const bool qualified = d64Split ? bf16 && facts.headDimQk == 64 && facts.numHeads == 8
                                          && facts.numKvHeads == 1
                                          && causal == isD64MqaCausalPolicy(policy)
                                          && matchesD64MqaSplitGeometry(
                                              policy, facts.batch, facts.seqLenQ, facts.seqLenKv)
                                    : std::any_of(REGIONS.begin(), REGIONS.end(), shapeMatches);
    if(!qualified)
    {
        return false;
    }
    const auto& node = context.graph.getNodeWrapper(0);
    if(node.attributesType() != data_objects::NodeAttributes::SdpaBackwardAttributes)
    {
        return false;
    }
    const auto& a = node.attributesAs<data_objects::SdpaBackwardAttributes>();
    const auto right = causal ? 0 : bwd::NO_WINDOW;
    const bool hasCausalBound = a.causal_mask() || a.right_bound().value_or(bwd::NO_WINDOW) == 0;
    if(!a.padding_mask() || !a.seq_len_q_tensor_uid().has_value()
       || !a.seq_len_kv_tensor_uid().has_value() || a.alibi_mask()
       || a.attn_mask_tensor_uid().has_value() || a.scale_tensor_uid().has_value()
       || hasCausalBound != causal || a.causal_mask_bottom_right()
       || a.diagonal_alignment() != data_objects::DiagonalAlignment::TOP_LEFT
       || a.left_bound().value_or(bwd::NO_WINDOW) != bwd::NO_WINDOW
       || a.right_bound().value_or(right) != right)
    {
        return false;
    }
    return matchesPackedBshdBackward(
        context, facts, a, bf16 ? data_objects::DataType::BFLOAT16 : data_objects::DataType::HALF);
}

bool matchesGeneral16BitContract(const MatchContext& context,
                                 const GraphFacts& facts,
                                 std::string_view dtype,
                                 int64_t headDimQk,
                                 int64_t headDimV,
                                 bool causal)
{
    if(context.graph.nodeCount() != 1
       || hipdnn_plugin_sdk::stripArchFeatures(context.deviceProperties.gcnArchName) != "gfx1250"
       || facts.dtype != dtype || facts.graphClass != (causal ? CLASS_CAUSAL : CLASS_PLAIN)
       || facts.headDimQk != headDimQk || facts.headDimV != headDimV
       || facts.numVHeads != facts.numKvHeads || facts.dropout || facts.dbias)
    {
        return false;
    }
    const auto& node = context.graph.getNodeWrapper(0);
    if(node.attributesType() != data_objects::NodeAttributes::SdpaBackwardAttributes)
    {
        return false;
    }
    const auto& a = node.attributesAs<data_objects::SdpaBackwardAttributes>();
    if(a.padding_mask() || a.seq_len_q_tensor_uid().has_value()
       || a.seq_len_kv_tensor_uid().has_value() || a.alibi_mask()
       || a.attn_mask_tensor_uid().has_value() || a.scale_tensor_uid().has_value())
    {
        return false;
    }
    for(const auto uid : {a.q_tensor_uid(),
                          a.k_tensor_uid(),
                          a.v_tensor_uid(),
                          a.o_tensor_uid(),
                          a.do_tensor_uid(),
                          a.dq_tensor_uid(),
                          a.dk_tensor_uid(),
                          a.dv_tensor_uid(),
                          a.stats_tensor_uid()})
    {
        const auto* t = flydsl_sdpa::findTensor(context, uid);
        if(t == nullptr || t->ragged_offset_tensor_uid().has_value())
        {
            return false;
        }
    }
    return true;
}

bool matchesGeneralExact16Bit(const MatchContext& context,
                              const GraphFacts& facts,
                              std::string_view dtype,
                              int64_t tile,
                              bool causal)
{
    return matchesGeneral16BitContract(context, facts, dtype, tile, tile, causal);
}

bool isLowKvOccupancyD64(const GraphFacts& facts)
{
    const int64_t kvBlocks = (facts.seqLenKv + 63) / 64;
    const int64_t threshold = facts.numHeads >= 4 * facts.numKvHeads ? 256 : 128;
    if(facts.batch <= 0 || facts.numKvHeads <= 0 || kvBlocks <= 0)
    {
        return false;
    }
    return facts.batch < threshold && facts.numKvHeads < threshold && kvBlocks < threshold
           && facts.batch * facts.numKvHeads * kvBlocks < threshold;
}

std::optional<size_t> splitQPartialBytes(
    int64_t batch, int64_t kvHeads, int64_t seqLenKv, int64_t headDim, unsigned int splits)
{
    if(batch <= 0 || kvHeads <= 0 || seqLenKv <= 0 || headDim <= 0 || splits == 0)
    {
        return std::nullopt;
    }
    constexpr size_t MAX = std::numeric_limits<size_t>::max();
    const auto mul = [](size_t a, size_t b) -> std::optional<size_t> {
        if(a != 0 && b > MAX / a)
        {
            return std::nullopt;
        }
        return a * b;
    };
    auto bytes = mul(static_cast<size_t>(batch), static_cast<size_t>(kvHeads));
    if(bytes)
    {
        bytes = mul(*bytes, static_cast<size_t>(splits));
    }
    if(bytes)
    {
        bytes = mul(*bytes, static_cast<size_t>(seqLenKv));
    }
    if(bytes)
    {
        bytes = mul(*bytes, static_cast<size_t>(headDim));
    }
    if(bytes)
    {
        bytes = mul(*bytes, 2 * sizeof(float));
    }
    return bytes;
}

bool matchesSplitQSchedule(const MatchContext& context,
                           const GraphFacts& facts,
                           std::string_view dtype,
                           int64_t tile,
                           bool causal,
                           bool bias)
{
    if(tile != 64 && tile != 128)
    {
        return false;
    }
    if(bias)
    {
        if(causal
           || hipdnn_plugin_sdk::stripArchFeatures(context.deviceProperties.gcnArchName)
                  != "gfx1250"
           || facts.dtype != dtype || facts.headDimQk != tile || facts.headDimV != tile
           || facts.graphClass != CLASS_BIAS || facts.biasF32 || facts.dropout || facts.dbias
           || facts.numVHeads != facts.numKvHeads)
        {
            return false;
        }
    }
    else
    {
        if(dtype != "bf16" || !matchesGeneralExact16Bit(context, facts, "bf16", tile, causal))
        {
            return false;
        }
    }
    if(facts.batch <= 0 || facts.numHeads <= 0 || facts.numKvHeads <= 0 || facts.seqLenQ <= 0
       || facts.seqLenKv <= 0 || facts.numHeads % facts.numKvHeads != 0
       || facts.batch * static_cast<int64_t>(SPLIT_Q_SPLITS) > GRID_YZ_LIMIT)
    {
        return false;
    }
    // Evaluate occupancy against the non-split incumbent's 64-row KV tile and 32-row Q tile.
    constexpr int64_t INCUMBENT_BLOCK_KV = 64;
    constexpr int64_t SPLIT_Q_BLOCK_Q = 32;
    const int64_t kvBlocks = (facts.seqLenKv + INCUMBENT_BLOCK_KV - 1) / INCUMBENT_BLOCK_KV;
    if(facts.batch > 512 || facts.numKvHeads > 512 || kvBlocks > 512)
    {
        return false;
    }
    const int64_t kvCtas = facts.batch * facts.numKvHeads * kvBlocks;
    const bool lowKvOccupancy
        = kvCtas < 256 || (facts.numHeads >= 4 * facts.numKvHeads && kvCtas <= 512);
    if(!lowKvOccupancy)
    {
        return false;
    }
    const int64_t gqaGroup = facts.numHeads / facts.numKvHeads;
    const int64_t qBlocks = (facts.seqLenQ + SPLIT_Q_BLOCK_Q - 1) / SPLIT_Q_BLOCK_Q;
    const int64_t qWork = gqaGroup >= 32 || qBlocks >= 32 ? 32 : gqaGroup * qBlocks;
    if(qWork < 32)
    {
        return false;
    }
    const auto partialBytes
        = splitQPartialBytes(facts.batch, facts.numKvHeads, facts.seqLenKv, tile, SPLIT_Q_SPLITS);
    return partialBytes.has_value() && *partialBytes <= SPLIT_Q_WORKSPACE_CEILING;
}

bool matchesFp32BiasWmma(const MatchContext& context, const GraphFacts& facts, int64_t width)
{
    if(hipdnn_plugin_sdk::stripArchFeatures(context.deviceProperties.gcnArchName) != "gfx1250"
       || facts.dtype != "fp32" || facts.graphClass != CLASS_BIAS || facts.dropout || facts.dbias
       || facts.headDimQk != width || facts.headDimV != width || facts.numVHeads != facts.numKvHeads
       || facts.numHeads <= 0 || facts.numKvHeads <= 0 || facts.numHeads % facts.numKvHeads != 0
       || facts.batch <= 0 || facts.seqLenQ < 128 || facts.seqLenKv < 128 || facts.seqLenQ > 131072
       || facts.seqLenKv > 131072 || context.deviceProperties.warpSize != 32)
    {
        return false;
    }
    const int64_t groupSize = facts.numHeads / facts.numKvHeads;
    if(facts.batch * groupSize > GRID_YZ_LIMIT)
    {
        return false;
    }
    const auto bytes = splitQPartialBytes(
        facts.batch, facts.numKvHeads, facts.seqLenKv, width, static_cast<unsigned int>(groupSize));
    if(!bytes || *bytes > SPLIT_Q_WORKSPACE_CEILING)
    {
        return false;
    }
    const auto& a
        = context.graph.getNodeWrapper(0).attributesAs<data_objects::SdpaBackwardAttributes>();
    return !a.alibi_mask() && !a.causal_mask_bottom_right() && !a.causal_mask()
           && a.diagonal_alignment() == data_objects::DiagonalAlignment::TOP_LEFT
           && a.left_bound().value_or(bwd::NO_WINDOW) == bwd::NO_WINDOW
           && a.right_bound().value_or(bwd::NO_WINDOW) == bwd::NO_WINDOW;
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
    const auto directWidth = tryGetBoundInt(bound, DIRECT_WIDTH_TOKEN).value_or(0);
    if(directWidth != directWidthOf(kernel))
    {
        return false;
    }
#ifdef HIPDNN_FLYDSL_GFX1250_BWD_PITCH
    if constexpr(SLOT == Slot::PREP || SLOT == Slot::DQ)
    {
        const auto repackWidth = tryGetBoundInt(bound, "bwd.repack_width_words").value_or(0);
        if(repackWidth > 0
           && !bwdPitchCopyKernelDefinition(
                   static_cast<int>(repackWidth), SLOT == Slot::PREP, kernel)
                   .has_value())
        {
            return false;
        }
    }
#endif
    if(facts->dtype == "fp32" && tryGetBoundInt(bound, FP32_TIGHT_TOKEN) == 1)
    {
        const auto policy = flydsl_sdpa::integerMetadata(kernel, "bwd_policy");
        const bool runtimeRow
            = policy && *policy >= FP32_WMMA_RUNTIME_FIRST && *policy <= FP32_WMMA_RUNTIME_WIDE;
        if(SLOT == Slot::PREP ? row->padded != 1 : !runtimeRow)
        {
            return false;
        }
    }
    static const std::string s_longCausalField = "bwd_policy";
    if(const auto it = kernel.metadata.find(s_longCausalField); it != kernel.metadata.end())
    {
        const auto* policy = std::get_if<int64_t>(&it->second);
        if(policy == nullptr)
        {
            return false;
        }
        switch(*policy)
        {
        case 0:
            break;
        case 2:
        case 3:
            if(SLOT == Slot::PREP || (*policy == 2 && SLOT != Slot::DKDV)
               || !matchesLongCausalBshd(context, *facts))
            {
                return false;
            }
            break;
        case SELECTIVE_PREFIX_POLICY:
        case 10:
        case 11:
        case 12:
            if(SLOT != Slot::DKDV || !matchesSelectiveShape(*facts)
               || !matchesLongCausalBshd(context, *facts))
            {
                return false;
            }
            break;
        case SELECTIVE_UNMASKED_POLICY:
            if(SLOT == Slot::PREP || row->tile != 128 || row->padded != 0
               || !matchesRelayBshd(context, *facts, false))
            {
                return false;
            }
            break;
        case 17:
        {
            const bool longGqa = facts->batch == 2 && facts->numHeads == 64
                                 && facts->numKvHeads == 8 && facts->seqLenQ == 32768;
            const bool longMha = facts->batch == 1 && facts->numHeads == 40
                                 && facts->numKvHeads == 40
                                 && (facts->seqLenQ == 48360 || facts->seqLenQ == 75600);
            if(SLOT != Slot::DKDV || row->tile != 128 || row->padded != 0 || row->blockQ != 32
               || row->blockKv != 64 || blockThreadsOf(SLOT, *row) != 256
               || !(((longGqa || longMha) && matchesRelayBshd(context, *facts, false))
                    || matchesRecoveredD128Plain(context, *facts)))
            {
                return false;
            }
            break;
        }
        case D128_TDM_RING_POLICY:
        {
            const bool causal = row->causal != 0;
            const auto seq = facts->seqLenQ;
            const bool alignedGqa = !causal && facts->numHeads == 64 && facts->numKvHeads == 8
                                    && ((facts->batch == 2 && (seq == 16384 || seq == 32768))
                                        || (facts->batch == 16 && seq == 8192));
            // An unaligned Q tail disables the producer ring, not dQ's K/V interior.
            const bool plainTail = SLOT == Slot::DQ && !causal && facts->batch == 1
                                   && facts->numHeads == 40 && facts->numKvHeads == 40
                                   && (seq == 48360 || seq == 75600);
            const bool plainMha
                = !causal && facts->batch == 1 && facts->numHeads == facts->numKvHeads
                  && ((facts->numHeads == 32 && (seq == 6144 || seq == 13376 || seq == 37632))
                      || (facts->numHeads == 9 && seq == 62208));
            const bool generalCausal
                = causal && matchesGeneralExact16Bit(context, *facts, "bf16", 128, true)
                  && (SLOT != Slot::DKDV
                      || (!matchesLongCausalBshd(context, *facts)
                          && !isD128ShortVisiblePrefix(*facts)));
            const bool generalPlain
                = !causal && matchesGeneralExact16Bit(context, *facts, "bf16", 128, false)
                  && !matchesRelayBshd(context, *facts, false)
                  && !matchesBf16PlainTranspose(context, *facts);
            const bool relayPlain
                = (alignedGqa || plainTail || plainMha) && matchesRelayBshd(context, *facts, false);
            if(SLOT == Slot::PREP || row->tile != 128 || row->padded != 0
               || !(generalCausal || generalPlain || relayPlain)
               || (SLOT == Slot::DKDV
                       ? row->blockQ != 32 || row->blockKv != 64
                             || blockThreadsOf(SLOT, *row) != 256
                       : row->blockM != 64 || blockThreadsOf(SLOT, *row) != 128
                             || flydsl_sdpa::integerMetadata(kernel, "block_n") != 32))
            {
                return false;
            }
            break;
        }
        case 6:
        case 7:
        {
            const auto length = facts->seqLenQ;
            const auto heads = facts->numHeads;
            // S3329/H32 did not exhibit the larger-split crossover.
            const bool qualified = (length == 2048 && heads == 32)
                                   || (length == 2113 && heads == 28)
                                   || (length == 2593 && heads == 36);
            if(SLOT != Slot::DKDV || !qualified || !matchesLongCausalBshd(context, *facts)
               || c2SharedBytes(length, heads) + c2PartialBytes(length, gradientSplits(*policy))
                      > C2_WORKSPACE_CEILING)
            {
                return false;
            }
            break;
        }
        case 5:
            if(SLOT != Slot::DKDV || row->tile != 192 || row->padded != 1
               || flydsl_sdpa::integerMetadata(kernel, "head_dim_v").value_or(0) != 128
               || !matchesGeneral16BitContract(context, *facts, "bf16", 192, 128, row->causal != 0))
            {
                return false;
            }
            break;
        case D192_MIXED_DQ_POLICY:
            if(SLOT != Slot::DQ || row->tile != 192 || row->padded != 1 || row->blockM != 64
               || blockThreadsOf(SLOT, *row) != 128
               || flydsl_sdpa::integerMetadata(kernel, "block_n") != 32
               || flydsl_sdpa::integerMetadata(kernel, "head_dim_v") != 128
               || !matchesGeneral16BitContract(context, *facts, "bf16", 192, 128, row->causal != 0))
            {
                return false;
            }
            break;
        case 8:
            if(SLOT != Slot::DKDV || row->tile != 256 || row->padded != 0 || row->blockQ != 32
               || row->blockKv != 16 || blockThreadsOf(SLOT, *row) != 128
               || !matchesGeneralExact16Bit(context, *facts, "bf16", 256, row->causal != 0))
            {
                return false;
            }
            break;
        case D256_PINNED_PRODUCER_POLICY:
            if(SLOT != Slot::DKDV || row->tile != 256 || row->padded != 0 || row->blockQ != 32
               || row->blockKv != 16 || blockThreadsOf(SLOT, *row) != 128
               || !matchesGeneralExact16Bit(context, *facts, "bf16", 256, true)
               || facts->seqLenQ < 8192)
            {
                return false;
            }
            break;
        case 16:
            if(SLOT != Slot::DQ || row->tile != 256 || row->padded != 0 || row->blockM != 32
               || flydsl_sdpa::integerMetadata(kernel, "block_n") != 16
               || blockThreadsOf(SLOT, *row) != 128
               || !matchesGeneralExact16Bit(context, *facts, "bf16", 256, row->causal != 0))
            {
                return false;
            }
            break;
        case D256_DQ_WIDE_POLICY:
            if(SLOT != Slot::DQ || row->tile != 256 || row->padded != 0 || row->blockM != 64
               || flydsl_sdpa::integerMetadata(kernel, "block_n") != 16
               || blockThreadsOf(SLOT, *row) != 512
               || !matchesQualifiedD256(context, *facts, D256Schedule::DQ_WIDE))
            {
                return false;
            }
            break;
        case D256_DKDV_Q16_POLICY:
            if(SLOT != Slot::DKDV || row->tile != 256 || row->padded != 0 || row->blockQ != 16
               || row->blockKv != 64 || blockThreadsOf(SLOT, *row) != 512
               || !matchesQualifiedD256(context, *facts, D256Schedule::Q16_PRODUCER))
            {
                return false;
            }
            break;
        case FP16_D256_PAIRED_RELAY_POLICY:
            if(SLOT != Slot::DKDV || row->tile != 256 || row->padded != 0 || row->blockQ != 32
               || row->blockKv != 16 || blockThreadsOf(SLOT, *row) != 128
               || !matchesGeneralExact16Bit(context, *facts, "f16", 256, row->causal != 0))
            {
                return false;
            }
            break;
        case 1000:
        case 1001:
        case 1002:
        case 1010:
        case 1011:
        case 1012:
        {
            const int64_t variant = *policy % 10;
            int64_t width = 32;
            if(variant == 0)
            {
                width = 64;
            }
            else if(variant == 1)
            {
                width = 128;
            }
            const bool runtimeSeq = *policy >= 1010;
            if(runtimeSeq != (facts->seqLenQ != 512) || SLOT == Slot::PREP || row->tile != width
               || row->padded != 0 || blockThreadsOf(SLOT, *row) != 64
               || (SLOT == Slot::DKDV ? row->blockQ != 32 || row->blockKv != 32
                                      : row->blockM != 32
                                            || flydsl_sdpa::integerMetadata(kernel, "block_n")
                                                   != (width == 128 ? 16 : 32))
               || !matchesFp32Wmma(context, *facts, width))
            {
                return false;
            }
            break;
        }
        case FP32_WMMA_D32_POLICY:
        case FP32_WMMA_D64_POLICY:
        case FP32_WMMA_D128_POLICY:
        case FP32_WMMA_D203_POLICY:
        {
            const bool wide = *policy == FP32_WMMA_D203_POLICY;
            int64_t width = 128;
            if(wide)
            {
                width = 256;
            }
            else if(*policy == FP32_WMMA_D32_POLICY)
            {
                width = 32;
            }
            else if(*policy == FP32_WMMA_D64_POLICY)
            {
                width = 64;
            }
            const auto threads = SLOT == Slot::DQ && width == 64 ? 32 : 64;
            if(SLOT == Slot::PREP || row->tile != width || row->padded != static_cast<int>(wide)
               || blockThreadsOf(SLOT, *row) != threads
               || (SLOT == Slot::DKDV ? row->blockQ != 32 || row->blockKv != 32
                                      : row->blockM != threads / 2
                                            || flydsl_sdpa::integerMetadata(kernel, "block_n")
                                                   != (width == 32 ? 32 : 16)))
            {
                return false;
            }
            if(wide ? !matchesFp32D203Wmma(context, *facts)
                    : (width == 128 && (SLOT != Slot::DKDV || facts->seqLenQ != 512))
                          || !matchesFp32Wmma(context, *facts, width, width != 128))
            {
                return false;
            }
            break;
        }
        case FP32_WMMA_RUNTIME_FIRST:
        case FP32_WMMA_RUNTIME_FIRST + 1:
        case FP32_WMMA_RUNTIME_FIRST + 2:
        case FP32_WMMA_RUNTIME_WIDE:
        {
            const int64_t width = int64_t{32} << (*policy - FP32_WMMA_RUNTIME_FIRST);
            const int64_t floor = width == 32 ? 0 : width / 2;
            const auto threads = SLOT == Slot::DQ && width == 64 ? 32 : 64;
            if(SLOT == Slot::PREP || tryGetBoundInt(bound, FP32_RUNTIME_TOKEN) != 1
               || row->padded != 1 || row->tile != width || facts->headDimQk <= floor
               || (SLOT == Slot::DQ && width == 128 && matchesFp32Wmma(context, *facts, width))
               || blockThreadsOf(SLOT, *row) != threads
               || (SLOT == Slot::DKDV ? row->blockQ != 32 || row->blockKv != 32
                                      : row->blockM != threads / 2
                                            || flydsl_sdpa::integerMetadata(kernel, "block_n")
                                                   != (width == 32 ? 32 : 16)))
            {
                return false;
            }
            break;
        }
        case FP32_WMMA_BIAS_D64_POLICY:
        case FP32_WMMA_BIAS_D128_POLICY:
        {
            const int64_t width = *policy == FP32_WMMA_BIAS_D64_POLICY ? 64 : 128;
            const auto expectedThreads = SLOT == Slot::DQ && width == 64 ? 128 : 64;
            if(SLOT == Slot::PREP || row->padded != 1 || row->tile != width
               || blockThreadsOf(SLOT, *row) != expectedThreads
               || !matchesFp32BiasWmma(context, *facts, width)
               || (SLOT == Slot::DKDV ? row->blockQ != 32 || row->blockKv != 32
                                      : row->blockM != (width == 64 ? 64 : 32)
                                            || flydsl_sdpa::integerMetadata(kernel, "block_n")
                                                   != (width == 64 ? 32 : 16)))
            {
                return false;
            }
            break;
        }
        case FP16_TRANSPOSE_POLICY:
            if(SLOT == Slot::PREP || row->tile != 128 || row->padded != 0
               || blockThreadsOf(SLOT, *row) != 256
               || !matchesGeneralExact16Bit(context, *facts, "f16", 128, row->causal != 0)
               || (SLOT == Slot::DKDV
                       ? row->blockQ != 32 || row->blockKv != 64
                       : row->blockM != 64
                             || flydsl_sdpa::integerMetadata(kernel, "block_n").value_or(0) != 32))
            {
                return false;
            }
            break;
        case FP16_D128_RING_POLICY:
        case FP16_D128_LOW_VGPR_RING_POLICY:
        {
            if(SLOT != Slot::DKDV || row->tile != 128 || row->padded != 0 || row->causal != 1
               || row->blockQ != 32 || row->blockKv != 64 || blockThreadsOf(SLOT, *row) != 256
               || !matchesGeneralExact16Bit(context, *facts, "f16", 128, true))
            {
                return false;
            }
            const auto& a = context.graph.getNodeWrapper(0)
                                .attributesAs<data_objects::SdpaBackwardAttributes>();
            const bool lowVgprRegime
                = a.left_bound().value_or(bwd::NO_WINDOW) == bwd::NO_WINDOW
                  && (facts->seqLenQ >= 4096
                      || (facts->seqLenQ >= 2048 && facts->numHeads == facts->numKvHeads));
            if((*policy == FP16_D128_LOW_VGPR_RING_POLICY) != lowVgprRegime)
            {
                return false;
            }
            break;
        }
        case D64_DQ_TDM_POLICY:
            if(SLOT != Slot::DQ || row->tile != 64 || row->padded != 0
               || blockThreadsOf(SLOT, *row) != 128 || row->blockM != 64
               || flydsl_sdpa::integerMetadata(kernel, "block_n") != 32
               || !(matchesLengthMaskSchedule(SLOT, context, *facts, *policy)
                    || matchesGeneralExact16Bit(context, *facts, "bf16", 64, row->causal != 0)))
            {
                return false;
            }
            break;
        case D64_DKDV_TDM_SHORT_POLICY:
            if(SLOT != Slot::DKDV || row->tile != 64 || row->padded != 0
               || blockThreadsOf(SLOT, *row) != 64 || row->blockQ != 64 || row->blockKv != 32
               || !(matchesLengthMaskSchedule(SLOT, context, *facts, *policy)
                    || (matchesGeneralExact16Bit(context, *facts, "bf16", 64, row->causal != 0)
                        && isLowKvOccupancyD64(*facts))))
            {
                return false;
            }
            break;
        case FP16_D64_RELAY_POLICY:
            if(SLOT == Slot::PREP || row->tile != 64 || row->padded != 0
               || (SLOT == Slot::DKDV
                       ? row->blockQ != 32 || row->blockKv != 64
                             || blockThreadsOf(SLOT, *row) != 256
                       : row->blockM != 64 || blockThreadsOf(SLOT, *row) != 128
                             || flydsl_sdpa::integerMetadata(kernel, "block_n") != 32)
               || !matchesGeneralExact16Bit(context, *facts, "f16", 64, row->causal != 0))
            {
                return false;
            }
            break;
        case BF16_D64_TDM_POLICY:
            if(SLOT != Slot::DKDV || row->tile != 64 || row->padded != 0 || row->blockQ != 32
               || row->blockKv != 64 || blockThreadsOf(SLOT, *row) != 128
               || !matchesGeneralExact16Bit(context, *facts, "bf16", 64, row->causal != 0)
               || isLowKvOccupancyD64(*facts))
            {
                return false;
            }
            break;
        case D32_PAIRED_TDM_POLICY:
            if(SLOT != Slot::DKDV || row->tile != 32 || row->padded != 0 || row->blockQ != 32
               || row->blockKv != 64 || blockThreadsOf(SLOT, *row) != 128
               || !matchesD32PairedTdm(context, *facts))
            {
                return false;
            }
            break;
        case BF16_PLAIN_TRANSPOSE_POLICY:
            if((SLOT != Slot::DKDV && SLOT != Slot::DQ) || row->tile != facts->headDimQk
               || row->padded != 0
               || !(matchesBf16PlainTranspose(context, *facts)
                    || (SLOT == Slot::DKDV && row->tile == 128
                        && matchesGeneralExact16Bit(context, *facts, "bf16", 128, false))))
            {
                return false;
            }
            if(SLOT == Slot::DKDV ? (row->blockQ != 32 || row->blockKv != 64
                                     || blockThreadsOf(SLOT, *row) != (row->tile == 64 ? 128 : 256))
                                  : (row->blockM != (row->tile == 64 ? 128 : 64)
                                     || flydsl_sdpa::integerMetadata(kernel, "block_n") != 32
                                     || blockThreadsOf(SLOT, *row) != 256))
            {
                return false;
            }
            break;
        case LONG_PLAIN_D128_RING_POLICY:
            if(SLOT != Slot::DQ || row->tile != 128 || row->padded != 0 || row->blockM != 64
               || facts->dtype != "bf16" || blockThreadsOf(SLOT, *row) != 128
               || flydsl_sdpa::integerMetadata(kernel, "block_n") != 32
               || !matchesGeneralExact16Bit(context, *facts, "bf16", 128, false))
            {
                return false;
            }
            break;
        case 63:
            if(hipdnn_plugin_sdk::stripArchFeatures(context.deviceProperties.gcnArchName)
                   != "gfx1250"
               || (SLOT != Slot::DKDV && SLOT != Slot::DQ)
               || (facts->dtype != "bf16" && facts->dtype != "f16")
               || (facts->headDimQk != 64 && facts->headDimQk != 128)
               || facts->headDimQk != facts->headDimV || row->tile != facts->headDimQk
               || row->padded != 0 || facts->graphClass != CLASS_BIAS || facts->biasF32
               || facts->dropout || facts->numVHeads != facts->numKvHeads)
            {
                return false;
            }
            if(SLOT == Slot::DKDV
                   ? (row->blockQ != 32 || row->blockKv != (row->tile == 64 ? 32 : 64)
                      || blockThreadsOf(SLOT, *row) != (row->tile == 64 ? 128 : 256))
                   : (row->blockM != 64 || flydsl_sdpa::integerMetadata(kernel, "block_n") != 32
                      || blockThreadsOf(SLOT, *row) != (row->tile == 64 ? 128 : 256)))
            {
                return false;
            }
            break;
        case SPLIT_Q_POLICY:
        case SPLIT_Q_F16_POLICY:
        {
            const bool d64 = row->tile == 64;
            const bool d128 = row->tile == 128;
            const std::string_view splitDtype = *policy == SPLIT_Q_F16_POLICY ? "f16" : "bf16";
            const bool bias = row->hasBias != 0;
            if(SLOT != Slot::DKDV || (!d64 && !d128) || row->padded != 0 || row->blockQ != 32
               || row->blockKv != (d64 ? 32 : 64) || row->grid != GRID_DKDV_BLOCKS_FIRST
               || blockThreadsOf(SLOT, *row) != (d64 ? 128 : 256)
               || !matchesSplitQSchedule(
                   context, *facts, splitDtype, row->tile, row->causal != 0, bias))
            {
                return false;
            }
            break;
        }
        case D128_Q64_DKDV_POLICY:
            if(SLOT != Slot::DKDV || row->tile != 128 || row->padded != 0 || row->blockQ != 64
               || row->blockKv != 32 || blockThreadsOf(SLOT, *row) != 128
               || (isD128ShortVisiblePrefix(*facts) && row->grid != GRID_DKDV_BLOCKS_FIRST)
               || !matchesD128Q64Producer(context, *facts))
            {
                return false;
            }
            break;
        case D64_MQA_PLAIN_C4_POLICY:
        case D64_MQA_CAUSAL_C4_POLICY:
        case D64_MQA_PLAIN_C8_POLICY:
        case D64_MQA_CAUSAL_C8_POLICY:
        case D64_MQA_PLAIN_C2_POLICY:
        case D64_MQA_CAUSAL_C2_POLICY:
            if(SLOT != Slot::DKDV || row->tile != 64 || row->padded != 0 || row->blockQ != 32
               || row->blockKv != 32 || row->grid != GRID_DKDV_BLOCKS_FIRST
               || blockThreadsOf(SLOT, *row) != 128
               || !matchesLengthMaskSchedule(SLOT, context, *facts, *policy))
            {
                return false;
            }
            break;
        case D64_MQA_SHORT_DQ_POLICY:
            if(SLOT != Slot::DQ || row->tile != 64 || row->padded != 0 || row->blockM != 64
               || blockThreadsOf(SLOT, *row) != 128
               || !matchesLengthMaskSchedule(SLOT, context, *facts, *policy))
            {
                return false;
            }
            break;
        case FP16_D256_MQA_C1_POLICY:
        case FP16_D256_MQA_C4_POLICY:
        case FP16_D256_MQA_C8_POLICY:
            if(SLOT != Slot::DKDV || row->tile != 256 || row->padded != 0 || row->blockQ != 16
               || row->blockKv != 32 || row->grid != GRID_DKDV_BLOCKS_FIRST
               || blockThreadsOf(SLOT, *row) != 256
               || !matchesLengthMaskSchedule(SLOT, context, *facts, *policy))
            {
                return false;
            }
            break;
        case BF16_D256_MQA_DKDV_POLICY:
            if(SLOT != Slot::DKDV || row->tile != 256 || row->padded != 0 || row->blockQ != 16
               || row->blockKv != 16 || blockThreadsOf(SLOT, *row) != 128
               || !matchesLengthMaskSchedule(SLOT, context, *facts, *policy))
            {
                return false;
            }
            break;
        case FP16_D256_MQA_DQ_POLICY:
        case BF16_D256_MQA_DQ_POLICY:
            if(SLOT != Slot::DQ || row->tile != 256 || row->padded != 0 || row->blockM != 32
               || blockThreadsOf(SLOT, *row) != 128
               || flydsl_sdpa::integerMetadata(kernel, "block_n") != 16
               || !matchesLengthMaskSchedule(SLOT, context, *facts, *policy))
            {
                return false;
            }
            break;
        case 5001:
        case 5002:
        case 5005:
        case 5007:
        case 5013:
        case 5026:
        case 5028:
        case 6005:
            if(row->tile != facts->headDimQk || row->padded != (*policy == 6005 ? 1 : 0)
               || !matchesLengthMaskSchedule(SLOT, context, *facts, *policy))
            {
                return false;
            }
            break;
        case 53:
        case 54:
        case 55:
            if(SLOT == Slot::PREP || row->padded != 1)
            {
                return false;
            }
            break;
        default:
            return false;
        }
    }
    if(const auto* shape = flydsl_sdpa_local_schedule::shapeOf(kernel);
       shape != nullptr && (SLOT == Slot::PREP || !matchesLocalSchedule(context, *shape, *facts)))
    {
        return false;
    }
    if(hipdnn_plugin_sdk::stripArchFeatures(context.deviceProperties.gcnArchName) == "gfx1250"
       && tryGetBoundInt(bound, VARIABLE_WINDOW_TOKEN).value_or(0) != 0
       && !supportsVariableWindow(kernel, SLOT))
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
    if((hipdnn_plugin_sdk::stripArchFeatures(context.deviceProperties.gcnArchName) == "gfx1250"
        && facts->batch > GRID_YZ_LIMIT)
       || !gridOf(SLOT, *facts, *row).has_value())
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
    bool direct = false;
    Grid grid;
    size_t c2PartK = 0;
    size_t c2PartV = 0;
    size_t c2Bytes = 0;
    int32_t prefixKeys = 0;
    bool c2NeedsClear = false;
    bool fp32HeadSplit = false;
    bool c2RuntimeMerge = false;
    int32_t c2Splits = 0;
    int32_t dkdvKeyLimit = 0;
    size_t kvTailOffset = 0;
    size_t kvTailBytes = 0;
    /// The row serves a graph whose V heads differ from K's (`u2_role` not `none`): the
    /// kernel takes `num_head_v`, and the dq slot's tail-zero launch is the V-head object.
    bool u2 = false;
    /// A `dkdv` row with `u2`: the dV-only launch's grid, over the V heads. The launch has the
    /// dK-only launch's block and arguments.
    Grid dvonlyGrid;
    bool requiresGraphRestore = false;
    std::optional<PitchRepack> repack;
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

bwd::SdpaBwdProblem
    problemOf(const MatchContext& context, std::optional<PitchRepack>& repack, bool direct = false)
{
    auto matched = direct ? matchDirectProblem(context) : matchSplitProblem(context, repack);
    if(const auto* problem = std::get_if<bwd::SdpaBwdProblem>(&matched))
    {
        return *problem;
    }
    if(direct)
    {
        native::failBadParam(ERROR_SCOPE, "the graph no longer matches direct backward");
    }
    const auto& decline = std::get<bwd::Decline>(matched);
    native::failBadParam(ERROR_SCOPE,
                         "the graph no longer matches [" + decline.cause + "]: " + decline.detail);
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
                   int32_t numSplits = 1,
                   const KernelDefinition* kernel = nullptr,
                   std::optional<PitchRepack> repack = std::nullopt)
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
    const auto policy
        = kernel == nullptr ? 0 : flydsl_sdpa::integerMetadata(*kernel, "bwd_policy").value_or(0);
    plan.direct = kernel != nullptr && directWidthOf(*kernel) != 0;
    plan.repack = repack;
    const bool variableWindow = slot != Slot::PREP && perSequenceWindow(problem)
                                && kernel != nullptr && supportsVariableWindow(*kernel, slot);
    const bool policyMutatesPlan = (slot == Slot::DQ && policy == FP32_WMMA_D203_POLICY)
                                   || policy == FP32_WMMA_RUNTIME_WIDE
                                   || (slot == Slot::DKDV && isD128ShortVisiblePrefix(facts)
                                       && policy == D128_Q64_DKDV_POLICY);
    plan.requiresGraphRestore = plan.direct || plan.repack || variableWindow || policyMutatesPlan;
    if(slot == Slot::DQ && policy == FP32_WMMA_D203_POLICY)
    {
        plan.grid.y *= FP32_WMMA_D203_CHANNELS;
    }
    if(policy == FP32_WMMA_RUNTIME_WIDE)
    {
        auto& tiledAxis = slot == Slot::DKDV ? plan.grid.x : plan.grid.y;
        tiledAxis *= FP32_WMMA_CHANNEL_SLICES;
    }
    if(slot == Slot::DKDV && isD128ShortVisiblePrefix(facts) && policy == D128_Q64_DKDV_POLICY)
    {
        // Top-left causal: no query can see K >= Sq. The matched B1 BSHD dK/dV
        // tensors each have a contiguous suffix with no inter-row gaps.
        const auto rowBytes
            = static_cast<size_t>(facts.numKvHeads * facts.headDimQk) * sizeof(uint16_t);
        plan.dkdvKeyLimit = toInt32(facts.seqLenQ, "visible key length");
        plan.grid.x = static_cast<unsigned int>((facts.seqLenQ + row.blockKv - 1) / row.blockKv);
        plan.kvTailOffset = static_cast<size_t>(facts.seqLenQ) * rowBytes;
        plan.kvTailBytes = static_cast<size_t>(facts.seqLenKv - facts.seqLenQ) * rowBytes;
    }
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
    if(variableWindow)
    {
        if(kernel != nullptr && !supportsVariableWindow(*kernel, slot))
        {
            native::failBadParam(ERROR_SCOPE, "kernel cannot resolve a per-sequence window");
        }
        // A larger bound is already unbounded relative to any live diagonal.
        // Clamp before the device adds or subtracts the actual length difference.
        const auto limit = std::max(problem.seqLenQ, problem.seqLenKv);
        const auto side = [limit](int64_t bound, int64_t shift) {
            return bound == bwd::NO_WINDOW
                       ? native::WINDOW_TOPLEFT
                       : toInt32(std::min(limit, bound - shift), "per-sequence window");
        };
        plan.window = {side(problem.windowLeft, 1), side(problem.windowRight, 0)};
        plan.runtimeFlags |= RT_FLAG_VARIABLE_WINDOW;
    }

    if(!plan.direct)
    {
        plan.workspace = native::workspaceLayout(problem, requestFor(problem));
    }
    if(plan.repack)
    {
        plan.workspace.sharedBytes = plan.repack->sharedBytes;
        plan.workspace.scratchOffset = plan.repack->sharedBytes;
        plan.workspace.totalBytes = std::max(plan.workspace.totalBytes, plan.repack->sharedBytes);
    }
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
    std::optional<PitchRepack> repack;
    const auto problem = problemOf(context, repack, directWidthOf(kernel) != 0);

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
                         numSplits,
                         &kernel,
                         repack);
    requireTokens(bound, plan.workspace);
    if(plan.repack && matchesFp32D203Wmma(context, *facts))
    {
        plan.workspace.totalBytes
            = std::max(plan.workspace.totalBytes,
                       plan.workspace.scratchOffset + fp32D203C2Bytes(plan.problem));
    }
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
        if(plan.repack)
        {
            for(const auto& region : plan.repack->regions)
            {
                if(uid == plan.uids.*region.uid)
                {
                    return native::inWorkspace(workspace, region.offset);
                }
            }
        }
        return hipdnn_plugin_sdk::findDeviceBuffer(uid, deviceBuffers, numDeviceBuffers).ptr;
    };
    const int64_t vector
        = bwd::detail::REQUIRED_ALIGNMENT_BYTES / static_cast<int64_t>(problem.elementBytes);
    const auto pitch = [&](const bwd::Strides& strides, int64_t rows, int64_t headDim) {
        return native::rowPitchStrides(strides, rows, headDim, vector);
    };

    // A tensor the graph does not use is passed as O, as the harness does.
    void* const unused = buffer(plan.uids.o);
    void* const delta = plan.direct ? unused : native::inWorkspace(workspace, layout.delta.offset);
    void* const lseWorkspace
        = plan.direct ? buffer(plan.uids.stats) : native::inWorkspace(workspace, layout.lse.offset);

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
            d.maxSeqlenK = plan.dkdvKeyLimit != 0 ? plan.dkdvKeyLimit
                                                  : toInt32(problem.seqLenKv, "seqlen_k");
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
                               std::string_view primaryLaunch,
                               std::optional<IngestorKernelCode> splitReduceCode = std::nullopt,
                               std::optional<LaunchRecord> splitReduceRecord = std::nullopt,
                               std::optional<IngestorKernelCode> splitReduceDvCode = std::nullopt,
                               std::optional<IngestorKernelCode> pitchCopyCode = std::nullopt)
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
        , _primaryLaunch(primaryLaunch)
        , _splitReduce(std::move(splitReduceCode))
        , _splitReduceRecord(std::move(splitReduceRecord))
        , _splitReduceDv(std::move(splitReduceDvCode))
        , _pitchCopy(std::move(pitchCopyCode))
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

    compilation::IRunnableKernel& pitchCopyForStream(hipStream_t stream) const
    {
        return _pitchCopy->kernelForStream(stream);
    }

    const IngestorKernelCode& kernelCode() const override
    {
        return _code;
    }

    const std::optional<IngestorKernelCode>& dvonlyCode() const
    {
        return _dvonly;
    }

    const std::optional<IngestorKernelCode>& reduceCode() const
    {
        return _reduce;
    }

    const std::optional<IngestorKernelCode>& tailzeroCode() const
    {
        return _tailzero;
    }

    const std::optional<IngestorKernelCode>& dsinkCode() const
    {
        return _dsink;
    }

    const std::optional<IngestorKernelCode>& pitchCopyCode() const
    {
        return _pitchCopy;
    }

    const std::optional<IngestorKernelCode>& splitReduceCode() const
    {
        return _splitReduce;
    }

    std::vector<IngestorLaunchedKernel> launchedKernels() const override
    {
        const auto reduceName = _primaryLaunch == "producer" ? "merge" : REDUCE_LAUNCH;
        return native::launchedKernelsOf(
            _primaryLaunch,
            _code,
            _record,
            {{DVONLY_LAUNCH, &_dvonly, &_dvonlyRecord},
             {reduceName, &_reduce, &_reduceRecord},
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
    std::string_view _primaryLaunch;
    std::optional<IngestorKernelCode> _splitReduce;
    std::optional<LaunchRecord> _splitReduceRecord;
    std::optional<IngestorKernelCode> _splitReduceDv;
    std::optional<IngestorKernelCode> _pitchCopy;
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
 * The graph-aware `.saved.v1` contract also preserves the kernel policy metadata for
 * gfx1250, including the C2 and direct handlers.
 *
 * The generic handlers, `prep_sink`, `dkdv_u2` and `dq_u2` included, can save and restore
 * launches that need no graph or policy metadata under the `.v1` contract of their dispatch
 * (FlydslSdpaBwdLaunchValues.hpp). A stage that makes more than one launch saves each under its
 * name (`prep` and `dsink_reduce`; `dkdv` and `dvonly`; `dq` with `dbias_reduce` and `tailzero`
 * as the problem needs them); every other stage saves its one kernel under the empty launch
 * name. The `prep_sink` contract also saves the sink and dSink uids; the memset of the dSink
 * term, the workspace layout and the `dsink_reduce` grid are recomputed on restore.
 */
struct C2ProducerArgs : DkdvKernargs
{
    void* partK;
    void* partV;
    auto tie() const
    {
        return std::tuple_cat(DkdvKernargs::tie(), std::tie(partK, partV));
    }
};

struct C2MergeArgs
{
    void* partK;
    void* partV;
    void* dK;
    void* dV;
    bwd::Strides strideDK;
    bwd::Strides strideDV;
    float scale;
    int32_t length;
    auto tie() const
    {
        return std::tie(partK,
                        partV,
                        dK,
                        dV,
                        strideDK.batch,
                        strideDK.head,
                        strideDK.seq,
                        strideDV.batch,
                        strideDV.head,
                        strideDV.seq,
                        scale,
                        length);
    }
};

struct RuntimeC2MergeArgs
{
    void* partK;
    void* partV;
    void* dK;
    void* dV;
    bwd::Strides strideDK;
    bwd::Strides strideDV;
    float scale;
    int32_t length;
    int32_t width;
    int32_t splits;
    auto tie() const
    {
        return std::tie(partK,
                        partV,
                        dK,
                        dV,
                        strideDK.batch,
                        strideDK.head,
                        strideDK.seq,
                        strideDV.batch,
                        strideDV.head,
                        strideDV.seq,
                        scale,
                        length,
                        width,
                        splits);
    }
};

struct C2Layout
{
    size_t partK;
    size_t partV;
    size_t bytes;
};

C2Layout c2Layout(const bwd::SdpaBwdProblem& problem,
                  const native::WorkspaceLayout& shared,
                  int64_t policy)
{
    const auto length = problem.seqLenKv;
    if(policy == FP32_WMMA_D203_POLICY)
    {
        if(problem.batch != 1 || problem.numHeads != 10 || problem.numKvHeads != 2 || length != 579
           || problem.headDimQk != 203)
        {
            native::failBadParam(ERROR_SCOPE, "FP32 head-split workspace outside contract");
        }
        const auto bytes = fp32D203C2Bytes(problem);
        return {shared.scratchOffset, shared.scratchOffset + bytes / 2, bytes};
    }
    if(isFp32BiasWmmaPolicy(policy))
    {
        const auto groupSize
            = problem.numKvHeads > 0
                  ? static_cast<unsigned int>(problem.numHeads / problem.numKvHeads)
                  : 0U;
        const auto bytes = splitQPartialBytes(
            problem.batch, problem.numKvHeads, length, problem.headDimQk, groupSize);
        if((problem.headDimQk != 64 && problem.headDimQk != 128)
           || problem.headDimV != problem.headDimQk || problem.numVHeads != problem.numKvHeads
           || problem.numKvHeads <= 0 || problem.numHeads % problem.numKvHeads != 0
           || shared.reduces || !bytes || *bytes > SPLIT_Q_WORKSPACE_CEILING)
        {
            native::failBadParam(ERROR_SCOPE, "FP32 bias head-split workspace outside contract");
        }
        const auto plane = *bytes / 2;
        return {shared.scratchOffset, shared.scratchOffset + plane, *bytes};
    }
    const auto splits = gradientSplits(policy);
    const bool wideMqa = isFp16D256MqaSplitPolicy(policy);
    if(isD64MqaSplitPolicy(policy) || wideMqa)
    {
        const bool qualified
            = wideMqa ? problem.batch == 1 && problem.seqLenQ == 1023 && length == 1024
                      : matchesD64MqaSplitGeometry(policy, problem.batch, problem.seqLenQ, length);
        const auto width = wideMqa ? 256 : 64;
        if(!qualified || problem.numHeads != 8 || problem.numKvHeads != 1 || problem.numVHeads != 1
           || problem.headDimQk != width || problem.headDimV != width || shared.reduces)
        {
            native::failBadParam(ERROR_SCOPE, "MQA split shape outside contract");
        }
        const auto planeBytes
            = static_cast<size_t>(problem.batch * problem.numKvHeads * length * problem.headDimQk)
              * splits * sizeof(float);
        return {shared.scratchOffset, shared.scratchOffset + planeBytes, 2 * planeBytes};
    }
    if(policy == SPLIT_Q_POLICY || policy == SPLIT_Q_F16_POLICY)
    {
        const auto bytes = splitQPartialBytes(
            problem.batch, problem.numKvHeads, length, problem.headDimQk, splits);
        if((problem.headDimQk != 64 && problem.headDimQk != 128)
           || problem.headDimV != problem.headDimQk || problem.numVHeads != problem.numKvHeads
           || shared.reduces || splits == 0 || !bytes || *bytes > SPLIT_Q_WORKSPACE_CEILING)
        {
            native::failBadParam(ERROR_SCOPE, "split-Q workspace outside contract");
        }
        const auto planeBytes = *bytes / 2;
        return {shared.scratchOffset, shared.scratchOffset + planeBytes, *bytes};
    }
    const bool prefix = isPrefixPolicy(policy);
    const auto partialLength = prefix ? SELECTIVE_PREFIX_KEYS : length;
    if(length < 2048 || length > 4096 || problem.seqLenQ != length || problem.batch != 1
       || problem.numHeads < 24 || problem.numHeads > 40 || problem.numHeads % 4 != 0
       || problem.numKvHeads != 4 || problem.headDimQk != 128 || problem.headDimV != 128
       || shared.reduces || shared.scratchOffset != c2SharedBytes(length, problem.numHeads)
       || (prefix && (length != 2048 || problem.numHeads != 28)) || splits == 0
       || shared.scratchOffset + c2PartialBytes(partialLength, splits) > C2_WORKSPACE_CEILING)
    {
        native::failBadParam(ERROR_SCOPE, "C2 shape or workspace outside contract");
    }
    const auto bytes = c2PartialBytes(partialLength, splits);
    return {shared.scratchOffset, shared.scratchOffset + bytes / 2, bytes};
}

template <Slot SLOT,
          bool SOURCES = false,
          bool DQ_U2 = false,
          bool C2 = false,
          bool DIRECT = false,
          bool SPLIT_REDUCE = false>
class FlydslSdpaBwdSplitDispatchHandler : public IKernelDispatchHandler<Handle>,
                                          public ISlottedDispatchSerialization
{
public:
    FlydslSdpaBwdSplitDispatchHandler(const compilation::IKernelCompiler& kernelCompiler,
                                      const compilation::KpackKernelLoader& kpackLoader)
        : _kernelCompiler(kernelCompiler)
        , _kpackLoader(kpackLoader)
    {
        static_assert(!DQ_U2 || (SLOT == Slot::DQ && !SOURCES), "dq_u2 is a dq dispatch");
        static_assert(!DIRECT || (SLOT != Slot::PREP && !SOURCES && !DQ_U2 && !C2));
    }

    std::set<std::string> launchNames() const override
    {
        if constexpr(C2)
        {
            return {"producer", "merge"};
        }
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
        if constexpr(DIRECT)
        {
            return 0;
        }
        if constexpr(C2)
        {
            std::optional<PitchRepack> repack;
            const auto problem = problemOf(context, repack);
            const auto policy = flydsl_sdpa::integerMetadata(kernel, "bwd_policy");
            auto shared = native::workspaceLayout(problem, requestFor(problem));
            if(repack)
            {
                shared.scratchOffset = repack->sharedBytes;
            }
            return c2Layout(problem, shared, policy.value_or(0)).bytes;
        }
        if constexpr(SLOT == Slot::DKDV && SPLIT_REDUCE)
        {
            std::optional<PitchRepack> repack;
            const auto problem = problemOf(context, repack);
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
            std::optional<PitchRepack> repack;
            const auto problem = problemOf(context, repack);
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

    std::string_view savedSlotName() const override
    {
        return slotName(SLOT);
    }

    size_t alignedSharedBytes(const MatchContext& context) const override
    {
        if constexpr(DIRECT)
        {
            if(!flydslSdpaBwdDirectGraphMatches(context))
            {
                refuseSlot("the saved graph does not match direct backward");
            }
            return 0;
        }
        std::optional<PitchRepack> repack;
        const auto problem = problemOf(context, repack);
        const auto bytes = repack
                               ? repack->sharedBytes
                               : native::workspaceLayout(problem, requestFor(problem)).sharedBytes;
        return alignSharedWorkspace(bytes);
    }

    serialization::SlotStagePayload captureSlot(const KernelDefinition& kernel,
                                                const PreparedDispatch& prepared,
                                                size_t scratchBytes) const override
    {
        const auto& split = dynamic_cast<const PreparedFlydslSdpaBwdSplit&>(prepared);
        serialization::SlotStagePayload stage;
        stage.name = slotName(SLOT);
        stage.kernelId = kernel.kernelId;
        stage.scratchBytes = scratchBytes;
        stage.dispatch = {savedDispatchSymbol(), kernel.metadata};
        const auto save = [&](std::string_view sourceName,
                              std::string_view savedName,
                              const IngestorKernelCode& code) {
            const auto& source
                = sourceName.empty() ? kernel.source : kernel.sources.at(std::string(sourceName));
            if(!serialization::isSerializableSourceKind(source.kind))
            {
                serialization::refuseIngestorPlanSave(
                    serialization::IngestorPlanRefusal::INCOMPATIBLE,
                    "slot " + stage.name + " has an unsupported source");
            }
            auto object = code.readCodeObject();
            stage.launches.emplace_back(savedName,
                                        SavedKernelCode{kernel.kernelId,
                                                        source.kind,
                                                        std::move(object.symbol),
                                                        std::move(object.target),
                                                        std::move(object.sha256),
                                                        source.signature,
                                                        std::move(object.bytes),
                                                        std::string(savedName)});
        };
        if constexpr(C2)
        {
            save("producer", "producer", split.kernelCode());
            save("merge", "merge", *split.reduceCode());
        }
        else
        {
            const auto primarySavedName
                = (primaryLaunchName().empty() && split.pitchCopyCode().has_value())
                      ? std::string_view{slotName(SLOT)}
                      : primaryLaunchName();
            save(primaryLaunchName(), primarySavedName, split.kernelCode());
            if(split.dvonlyCode())
            {
                save(DVONLY_LAUNCH, DVONLY_LAUNCH, *split.dvonlyCode());
            }
            if(split.reduceCode())
            {
                save(REDUCE_LAUNCH, REDUCE_LAUNCH, *split.reduceCode());
            }
            if(split.tailzeroCode())
            {
                save(TAILZERO_LAUNCH, TAILZERO_LAUNCH, *split.tailzeroCode());
            }
            if(split.dsinkCode())
            {
                save(DSINK_REDUCE_LAUNCH, DSINK_REDUCE_LAUNCH, *split.dsinkCode());
            }
            if(split.splitReduceCode())
            {
                save(native::SPLIT_REDUCE_LAUNCH,
                     native::SPLIT_REDUCE_LAUNCH,
                     *split.splitReduceCode());
            }
        }
        if(split.pitchCopyCode())
        {
            auto object = split.pitchCopyCode()->readCodeObject();
            stage.launches.emplace_back(PITCH_COPY_LAUNCH,
                                        SavedKernelCode{kernel.kernelId,
                                                        KernelSourceKind::KPACK,
                                                        std::move(object.symbol),
                                                        std::move(object.target),
                                                        std::move(object.sha256),
                                                        {},
                                                        std::move(object.bytes),
                                                        std::string(PITCH_COPY_LAUNCH)});
        }
        return stage;
    }

    std::unique_ptr<PreparedDispatch>
        restoreSlot(const MatchContext& context,
                    serialization::SlotStagePayload stage) const override
    {
        if(stage.dispatch.dispatchSymbol != savedDispatchSymbol())
        {
            refuseSlot("the saved slot dispatch contract is not supported");
        }
        auto bound = matchSplitGraph(context, DIRECT);
        if(!bound)
        {
            refuseSlot("the saved graph does not match split backward");
        }
        KernelDefinition kernel;
        kernel.kernelId = stage.kernelId;
        kernel.name = "saved " + stage.name;
        kernel.metadata = std::move(stage.dispatch.values);
        const bool hasPitchCopy
            = std::any_of(stage.launches.begin(), stage.launches.end(), [](const auto& item) {
                  return item.first == PITCH_COPY_LAUNCH;
              });
        for(const auto& [name, object] : stage.launches)
        {
            if(name == PITCH_COPY_LAUNCH)
            {
                continue;
            }
            if(name.empty() && !primaryLaunchName().empty())
            {
                refuseSlot("unexpected unnamed slot launch");
            }
            KernelSource source;
            source.kind = object.sourceKind;
            source.symbol = object.symbol;
            source.signature = object.recordedSignature;
            if(name.empty()
               || (primaryLaunchName().empty() && hasPitchCopy && name == slotName(SLOT)))
            {
                kernel.source = std::move(source);
            }
            else
            {
                kernel.sources.emplace(name, std::move(source));
            }
        }
        if(!flydslSdpaBwdSplitKernelMatches<SLOT>(context, *bound, kernel)
           || workspaceBytes(context, *bound, kernel) != stage.scratchBytes)
        {
            refuseSlot("the saved slot metadata or scratch does not match the graph");
        }
        auto prepared = prepareImpl(context, *bound, kernel, &stage);
        if(std::any_of(stage.launches.begin(), stage.launches.end(), [](const auto& launch) {
               return !launch.second.codeObject.empty();
           }))
        {
            refuseSlot("the saved slot contains an unconsumed launch");
        }
        return prepared;
    }

    std::unique_ptr<PreparedDispatch> prepare(const MatchContext& context,
                                              const BoundTokens& bound,
                                              const KernelDefinition& kernel) const override
    {
        return prepareImpl(context, bound, kernel, nullptr);
    }

private:
    static std::string_view primaryLaunchName()
    {
        if constexpr(C2)
        {
            return "producer";
        }
        else if constexpr(SLOT == Slot::DQ)
        {
            return DQ_LAUNCH;
        }
        else if constexpr((SLOT == Slot::DKDV && (SOURCES || SPLIT_REDUCE))
                          || (SLOT == Slot::PREP && SOURCES))
        {
            return SLOT == Slot::PREP ? PREP_LAUNCH : DKDV_LAUNCH;
        }
        return {};
    }

public:
    static std::string savedDispatchSymbol()
    {
        if constexpr(DIRECT)
        {
            return std::string(SLOT == Slot::DKDV ? DIRECT_DKDV_SYMBOL : DIRECT_DQ_SYMBOL)
                   + ".saved.v1";
        }
        const std::string_view dispatch = []() -> std::string_view {
            if constexpr(C2)
            {
                return "hipkernel.flydsl_sdpa_bwd_split.dkdv_c2.dispatch";
            }
            else if constexpr(SLOT == Slot::PREP)
            {
                return SOURCES ? PREP_SINK_DISPATCH_SYMBOL : PREP_DISPATCH_SYMBOL;
            }
            else if constexpr(SLOT == Slot::DKDV)
            {
                if constexpr(SPLIT_REDUCE)
                {
                    return SOURCES ? DKDV_U2_SPLIT_Q_DISPATCH_SYMBOL : DKDV_SPLIT_Q_DISPATCH_SYMBOL;
                }
                return SOURCES ? DKDV_U2_DISPATCH_SYMBOL : DKDV_DISPATCH_SYMBOL;
            }
            else if constexpr(SPLIT_REDUCE)
            {
                return DQ_SPLIT_KV_DISPATCH_SYMBOL;
            }
            else if constexpr(SOURCES)
            {
                return DQ_REDUCE_DISPATCH_SYMBOL;
            }
            else if constexpr(DQ_U2)
            {
                return DQ_U2_DISPATCH_SYMBOL;
            }
            else
            {
                return DQ_DISPATCH_SYMBOL;
            }
        }();
        return std::string(dispatch) + ".saved.v1";
    }

private:
    [[noreturn]] static void refuseSlot(const char* reason)
    {
        serialization::refuseIngestorPlan(serialization::IngestorPlanRefusal::INCOMPATIBLE, reason);
    }

    std::unique_ptr<PreparedDispatch> prepareImpl(const MatchContext& context,
                                                  const BoundTokens& bound,
                                                  const KernelDefinition& kernel,
                                                  serialization::SlotStagePayload* saved) const
    {
        const auto codeFor = [&](std::string_view name,
                                 const KernelDefinition& source,
                                 const std::vector<KernelArgument>& signature) {
            if(saved == nullptr)
            {
                const compilation::KernelCompileOptions options(
                    context.deviceProperties.gcnArchName);
                return buildIngestorKernelCode(
                    _kernelCompiler, _kpackLoader, context, source, options, signature);
            }
            const auto found
                = std::find_if(saved->launches.begin(),
                               saved->launches.end(),
                               [name](const auto& item) { return item.first == name; });
            if(found == saved->launches.end() || found->second.codeObject.empty())
            {
                refuseSlot("the saved slot is missing a required launch");
            }
            auto object = std::move(found->second);
            found->second.codeObject.clear();
            requireSignatureMatch(object.recordedSignature, signature, object.symbol, kernel.name);
            return IngestorKernelCode::fromSavedKernelCode(
                std::move(object), kernel.name, context.deviceId);
        };
        if constexpr(DIRECT)
        {
            if(!flydslSdpaBwdSplitKernelMatches<SLOT>(context, bound, kernel))
            {
                native::failBadParam(ERROR_SCOPE, "direct backward invocation outside contract");
            }
        }
        auto plan = planFor(SLOT, context, bound, kernel);
        if constexpr(C2)
        {
            const auto row = readRow(kernel, SLOT);
            const auto policy = flydsl_sdpa::integerMetadata(kernel, "bwd_policy").value_or(0);
            const bool fp32Bias = isFp32BiasWmmaPolicy(policy);
            const bool fp32HeadSplit = policy == FP32_WMMA_D203_POLICY || fp32Bias;
            unsigned int splits = gradientSplits(policy);
            if(fp32Bias)
            {
                splits = static_cast<unsigned int>(plan.problem.numHeads / plan.problem.numKvHeads);
            }
            else if(policy == FP32_WMMA_D203_POLICY)
            {
                splits = FP32_WMMA_D203_HEADS_PER_KV;
            }
            const bool d64 = isD64MqaSplitPolicy(policy);
            const bool wide = isFp16D256MqaSplitPolicy(policy);
            const bool mqa = d64 || wide;
            const bool splitQ = policy == SPLIT_Q_POLICY || policy == SPLIT_Q_F16_POLICY;
            const bool splitQD64 = splitQ && row && row->tile == 64;
            const bool runtimeMerge = splitQ || fp32Bias;
            unsigned int expectedBlockThreads = 256;
            if(fp32HeadSplit)
            {
                expectedBlockThreads = 64;
            }
            else if(d64 || splitQD64)
            {
                expectedBlockThreads = 128;
            }
            if(!flydslSdpaBwdSplitKernelMatches<SLOT>(context, bound, kernel) || !row || splits == 0
               || row->blockQ != (wide ? 16 : 32)
               || row->blockKv != (mqa || fp32HeadSplit || splitQD64 ? 32 : 64)
               || plan.blockThreads != expectedBlockThreads
               || (!d64 && !splitQ && !fp32Bias && plan.grid.z != 1)
               || (!fp32HeadSplit && plan.repack) || plan.u2)
            {
                native::failBadParam(ERROR_SCOPE, "C2 invocation outside contract");
            }
            const auto layout = c2Layout(plan.problem, plan.workspace, policy);
            const auto prefixTiles = isPrefixPolicy(policy) ? SELECTIVE_PREFIX_KEYS / 64 : 0;
            plan.prefixKeys = prefixTiles * 64;
            plan.c2PartK = layout.partK;
            plan.c2PartV = layout.partV;
            plan.c2Bytes = layout.bytes;
            plan.workspace.totalBytes
                = std::max(plan.workspace.totalBytes, layout.partK + layout.bytes);
            plan.c2NeedsClear = !mqa && !fp32HeadSplit && !splitQ && prefixTiles == 0;
            plan.fp32HeadSplit = fp32HeadSplit;
            plan.c2RuntimeMerge = runtimeMerge;
            plan.c2Splits = static_cast<int32_t>(splits);
            const auto producerKernel = launchKernelDefinition(kernel, "producer");
            auto producer = codeFor("producer",
                                    producerKernel,
                                    fp32HeadSplit ? native::signatureOf<DkdvKernargs>()
                                                  : native::signatureOf<C2ProducerArgs>());
            producer.setBlockSize(plan.blockThreads, 1, 1);
            unsigned int fp32Channels = 1U;
            if(policy == FP32_WMMA_D203_POLICY)
            {
                fp32Channels = FP32_WMMA_D203_CHANNELS;
            }
            else if(policy == FP32_WMMA_BIAS_D128_POLICY)
            {
                fp32Channels = 2U;
            }
            const int64_t producerGridX
                = fp32HeadSplit
                      ? static_cast<int64_t>(plan.grid.x) * static_cast<int64_t>(fp32Channels)
                      : static_cast<int64_t>(plan.grid.x) + static_cast<int64_t>(prefixTiles);
            const int64_t producerGridZ = prefixTiles != 0 ? int64_t{1}
                                                           : static_cast<int64_t>(plan.grid.z)
                                                                 * static_cast<int64_t>(splits);
            const int64_t zLimit
                = hipdnn_plugin_sdk::stripArchFeatures(context.deviceProperties.gcnArchName)
                          == "gfx1250"
                      ? GRID_YZ_LIMIT
                      : GRID_Z_LIMIT;
            if(producerGridX <= 0 || producerGridX > INT32_LIMIT
               || !launchAxisFits(producerGridX, static_cast<int64_t>(plan.blockThreads))
               || producerGridZ <= 0 || producerGridZ > zLimit)
            {
                native::failBadParam(ERROR_SCOPE,
                                     "C2 launch grid exceeds its limits for kernel '" + kernel.name
                                         + "'");
            }
            producer.setGridSize(static_cast<unsigned int>(producerGridX),
                                 plan.grid.y,
                                 static_cast<unsigned int>(producerGridZ));
            const auto mergeKernel = launchKernelDefinition(kernel, "merge");
            auto merge = codeFor("merge",
                                 mergeKernel,
                                 runtimeMerge ? native::signatureOf<RuntimeC2MergeArgs>()
                                              : native::signatureOf<C2MergeArgs>());
            merge.setBlockSize(128, 1, 1);
            unsigned int mergeRows = plan.grid.x;
            if(policy == FP32_WMMA_D203_POLICY)
            {
                mergeRows
                    = static_cast<unsigned>((plan.problem.seqLenKv + FP32_WMMA_D203_MERGE_ROWS - 1)
                                            / FP32_WMMA_D203_MERGE_ROWS);
            }
            else if(mqa || splitQD64 || fp32Bias)
            {
                mergeRows = (plan.grid.x + 1) / 2;
            }
            merge.setGridSize(prefixTiles != 0 ? static_cast<unsigned>(prefixTiles) : mergeRows,
                              plan.grid.y,
                              plan.grid.z);
            return std::make_unique<PreparedFlydslSdpaBwdSplit>(
                std::move(plan),
                std::move(producer),
                LaunchRecord{producerKernel.source.kind, producerKernel.source.signature},
                std::nullopt,
                std::nullopt,
                std::move(merge),
                LaunchRecord{mergeKernel.source.kind, mergeKernel.source.signature},
                std::nullopt,
                std::nullopt,
                std::nullopt,
                std::nullopt,
                primaryLaunchName());
        }

        // Every launch's definition is resolved, and the reduce and tail-zero launches'
        // argument lists checked, before any code object loads, so a row that lacks a launch
        // or disagrees on an ABI fails on the host whatever the state of the archive.
        [[maybe_unused]] const bool reduces = !plan.reduceSymbol.empty();
        [[maybe_unused]] const bool zeroesTails = plan.tailzeroMask != 0;
        const auto& slotSignature = signatureOfSlot(SLOT, plan.u2, plan.sink, SPLIT_REDUCE);
        std::optional<KernelDefinition> dqLaunch;
        std::optional<KernelDefinition> dkLaunch;
        std::optional<KernelDefinition> prepLaunch;
        const std::optional<KernelDefinition> dsinkKernel
            = [&]() -> std::optional<KernelDefinition> {
            if constexpr(SLOT == Slot::PREP)
            {
                // A twin row is launched by the `prep_sink` dispatch and no other.
                if(plan.sink != SOURCES)
                {
                    native::failBadParam(ERROR_SCOPE,
                                         "kernel '" + kernel.name + "' has sink "
                                             + (plan.sink ? "1" : "0")
                                             + " but is dispatched by the "
                                             + (SOURCES ? "prep_sink" : "prep") + " handler");
                }
                if constexpr(SOURCES)
                {
                    prepLaunch = launchKernelDefinition(kernel, std::string(PREP_LAUNCH));
                    auto dsink = launchKernelDefinition(kernel, std::string(DSINK_REDUCE_LAUNCH));
                    requireSignatureMatch(
                        dsink.source.signature,
                        dsinkReduceSignature(),
                        dsink.source.symbol,
                        describeDescriptor("kernel", kernel.name, kernel.kernelId));
                    return dsink;
                }
            }
            return std::nullopt;
        }();
        std::optional<KernelDefinition> splitReduceKernel; // NOLINT(misc-const-correctness)
        const std::optional<KernelDefinition> dvonlyKernel
            = [&]() -> std::optional<KernelDefinition> {
            if constexpr(SLOT == Slot::DKDV)
            {
                // A row serves V heads of its own exactly when its pack's dispatch launches both
                // objects.
                if(plan.u2 != SOURCES)
                {
                    native::failBadParam(ERROR_SCOPE,
                                         "kernel '" + kernel.name + "' has u2_role "
                                             + (plan.u2 ? "dk" : "none")
                                             + " but is dispatched by the "
                                             + (SOURCES ? "dkdv_u2" : "dkdv") + " handler");
                }
                if(plan.splitQ != SPLIT_REDUCE)
                {
                    const char* handlerName = "dkdv";
                    if constexpr(SPLIT_REDUCE && SOURCES)
                    {
                        handlerName = "dkdv_u2_split_q";
                    }
                    else if constexpr(SPLIT_REDUCE)
                    {
                        handlerName = "dkdv_split_q";
                    }
                    else if constexpr(SOURCES)
                    {
                        handlerName = "dkdv_u2";
                    }
                    native::failBadParam(
                        ERROR_SCOPE,
                        "kernel '" + kernel.name + "' has split_q " + (plan.splitQ ? "1" : "0")
                            + " but is dispatched by the " + handlerName + " handler");
                }
                if constexpr(SPLIT_REDUCE)
                {
                    dkLaunch = launchKernelDefinition(kernel, std::string(DKDV_LAUNCH));
                    splitReduceKernel
                        = launchKernelDefinition(kernel, std::string(native::SPLIT_REDUCE_LAUNCH));
                    requireSignatureMatch(
                        splitReduceKernel->source.signature,
                        native::splitReduceSignature(),
                        splitReduceKernel->source.symbol,
                        describeDescriptor("kernel", kernel.name, kernel.kernelId));
                }
                if constexpr(SOURCES)
                {
                    if(!dkLaunch.has_value())
                    {
                        dkLaunch = launchKernelDefinition(kernel, std::string(DKDV_LAUNCH));
                    }
                    auto dvonly = launchKernelDefinition(kernel, std::string(DVONLY_LAUNCH));
                    for(const auto* launch : {&*dkLaunch, &dvonly})
                    {
                        requireSignatureMatch(
                            launch->source.signature,
                            slotSignature,
                            launch->source.symbol,
                            describeDescriptor("kernel", kernel.name, kernel.kernelId));
                    }
                    return dvonly;
                }
            }
            return std::nullopt;
        }();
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
            if constexpr(!SOURCES)
            {
                if(reduces)
                {
                    native::failBadParam(ERROR_SCOPE,
                                         "kernel '" + kernel.name + "' names the reduce kernel '"
                                             + plan.reduceSymbol
                                             + "' but is dispatched by the dq handler, which "
                                             + "launches no reduce: the dq_reduce handler does");
                }
            }
        }
        const std::optional<KernelDefinition> reduceKernel
            = [&]() -> std::optional<KernelDefinition> {
            if constexpr(SLOT == Slot::DQ && SOURCES)
            {
                if(reduces)
                {
                    auto reduce = launchKernelDefinition(kernel, std::string(REDUCE_LAUNCH));
                    requireSignatureMatch(
                        reduce.source.signature,
                        native::reduceSignature(),
                        reduce.source.symbol,
                        describeDescriptor("kernel", kernel.name, kernel.kernelId));
                    return reduce;
                }
            }
            return std::nullopt;
        }();
        const std::optional<KernelDefinition> tailzeroKernel
            = [&]() -> std::optional<KernelDefinition> {
            if constexpr(SLOT == Slot::DQ)
            {
                if(zeroesTails)
                {
                    auto tailzero = launchKernelDefinition(kernel, std::string(TAILZERO_LAUNCH));
                    requireSignatureMatch(
                        tailzero.source.signature,
                        plan.u2 ? native::tailzeroHvSignature() : native::tailzeroSignature(),
                        tailzero.source.symbol,
                        describeDescriptor("kernel", kernel.name, kernel.kernelId));
                    return tailzero;
                }
            }
            return std::nullopt;
        }();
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

        const auto primarySavedName
            = (primaryLaunchName().empty() && SLOT == Slot::PREP && plan.repack.has_value())
                  ? std::string_view{slotName(SLOT)}
                  : primaryLaunchName();
        auto code = codeFor(primarySavedName, slotKernel, slotSignature);
        code.setBlockSize(plan.blockThreads, 1, 1);
        code.setGridSize(plan.grid.x, plan.grid.y, plan.grid.z);
        LaunchRecord record{slotKernel.source.kind, slotKernel.source.signature};

        std::optional<SavedKernelCode> splitReduceDvSaved;
        if(saved != nullptr && plan.splitQ && splitReduceKernel)
        {
            const auto found = std::find_if(
                saved->launches.begin(), saved->launches.end(), [](const auto& item) {
                    return item.first == native::SPLIT_REDUCE_LAUNCH;
                });
            if(found != saved->launches.end() && !found->second.codeObject.empty())
            {
                splitReduceDvSaved = found->second;
            }
        }
        const auto optionalLaunch = [&](std::string_view name,
                                        const std::optional<KernelDefinition>& source,
                                        const std::vector<KernelArgument>& signature,
                                        unsigned int threads,
                                        Grid grid) {
            native::LoadedLaunch loaded;
            if(source)
            {
                loaded.code.emplace(codeFor(name, *source, signature));
                loaded.code->setBlockSize(threads, 1, 1);
                loaded.code->setGridSize(grid.x, grid.y, grid.z);
                loaded.record = LaunchRecord{source->source.kind, source->source.signature};
            }
            return loaded;
        };
        // The dV-only object uses the dK-only object's block, but runs over the V heads.
        auto dvonly = optionalLaunch(
            DVONLY_LAUNCH, dvonlyKernel, slotSignature, plan.blockThreads, plan.dvonlyGrid);
        auto reduce = optionalLaunch(REDUCE_LAUNCH,
                                     reduceKernel,
                                     native::reduceSignature(),
                                     native::REDUCE_THREADS,
                                     {plan.reduceGrid.x, plan.reduceGrid.y, 1});
        auto tailzero
            = optionalLaunch(TAILZERO_LAUNCH,
                             tailzeroKernel,
                             plan.u2 ? native::tailzeroHvSignature() : native::tailzeroSignature(),
                             native::TAILZERO_THREADS,
                             {plan.tailzeroGrid.x, plan.tailzeroGrid.y, 1});
        auto dsink = optionalLaunch(DSINK_REDUCE_LAUNCH,
                                    dsinkKernel,
                                    dsinkReduceSignature(),
                                    DSINK_REDUCE_THREADS,
                                    plan.dsinkGrid);
        auto splitReduce = optionalLaunch(native::SPLIT_REDUCE_LAUNCH,
                                          splitReduceKernel,
                                          native::splitReduceSignature(),
                                          native::SPLIT_REDUCE_THREADS,
                                          {plan.splitReduceGrid.x, plan.splitReduceGrid.y, 1});
        native::LoadedLaunch splitReduceDv;
        if(plan.splitQ && splitReduceKernel)
        {
            if(splitReduceDvSaved)
            {
                splitReduceDv.code.emplace(IngestorKernelCode::fromSavedKernelCode(
                    std::move(*splitReduceDvSaved), kernel.name, context.deviceId));
                splitReduceDv.code->setBlockSize(native::SPLIT_REDUCE_THREADS, 1, 1);
                splitReduceDv.code->setGridSize(
                    plan.splitReduceDvGrid.x, plan.splitReduceDvGrid.y, 1);
                splitReduceDv.record = splitReduce.record;
            }
            else
            {
                splitReduceDv
                    = optionalLaunch(native::SPLIT_REDUCE_LAUNCH,
                                     splitReduceKernel,
                                     native::splitReduceSignature(),
                                     native::SPLIT_REDUCE_THREADS,
                                     {plan.splitReduceDvGrid.x, plan.splitReduceDvGrid.y, 1});
            }
        }
        std::optional<IngestorKernelCode> pitchCopy;
#if defined(HIPDNN_FLYDSL_GFX1250_BWD_PITCH)
        if constexpr(SLOT == Slot::PREP || SLOT == Slot::DQ)
        {
            if(plan.repack)
            {
                constexpr bool PACK = SLOT == Slot::PREP;
                const char* expectedSymbol = bwdPitchCopySymbol(plan.repack->widthWords, PACK);
                const int padded = bwdPitchCopyPaddedWidth(plan.repack->widthWords);
                if(expectedSymbol == nullptr || padded == 0)
                {
                    throw hipdnn_plugin_sdk::HipdnnPluginException(
                        HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
                        "flydsl_sdpa_bwd_split: unsupported odd-pitch copy width");
                }
                if(saved != nullptr)
                {
                    const auto found = std::find_if(
                        saved->launches.begin(), saved->launches.end(), [](const auto& item) {
                            return item.first == PITCH_COPY_LAUNCH;
                        });
                    if(found == saved->launches.end() || found->second.codeObject.empty())
                    {
                        refuseSlot("the saved slot is missing the odd-pitch copy launch");
                    }
                    auto object = std::move(found->second);
                    found->second.codeObject.clear();
                    if(object.sourceKind != KernelSourceKind::KPACK
                       || object.symbol != expectedSymbol)
                    {
                        refuseSlot("the saved odd-pitch copy launch does not match");
                    }
                    pitchCopy.emplace(IngestorKernelCode::fromSavedKernelCode(
                        std::move(object), kernel.name, context.deviceId));
                }
                else
                {
                    const auto pitchDef
                        = bwdPitchCopyKernelDefinition(plan.repack->widthWords, PACK, kernel);
                    if(!pitchDef)
                    {
                        throw hipdnn_plugin_sdk::HipdnnPluginException(
                            HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
                            "flydsl_sdpa_bwd_split: failed to preload odd-pitch copy kernels");
                    }
                    pitchCopy.emplace(
                        buildIngestorKernelCode(_kpackLoader, context, *pitchDef, {}));
                }
                constexpr int64_t BLOCK = 256;
                const int roles = PACK ? 5 : 3;
                const int64_t pitch = PACK ? padded : plan.repack->widthWords;
                const auto first = PACK ? size_t{0} : PitchRepack::INPUTS;
                int64_t maxRows = 0;
                for(size_t i = first; i < plan.repack->regions.size(); ++i)
                {
                    if(!PACK || i < PitchRepack::INPUTS)
                    {
                        maxRows
                            = std::max(maxRows, static_cast<int64_t>(plan.repack->regions[i].rows));
                    }
                }
                const int64_t gridX = maxRows > 0 ? (maxRows * pitch + BLOCK - 1) / BLOCK : 1;
                if(gridX > static_cast<int64_t>(std::numeric_limits<unsigned int>::max()))
                {
                    native::failBadParam(ERROR_SCOPE, "odd-pitch copy grid exceeds launch limits");
                }
                pitchCopy->setBlockSize(static_cast<unsigned int>(BLOCK), 1, 1);
                pitchCopy->setGridSize(
                    static_cast<unsigned int>(gridX), static_cast<unsigned int>(roles), 1);
            }
        }
#endif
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
                                                            std::move(splitReduceDv.code),
                                                            std::move(pitchCopy));
    }

public:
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
#if defined(HIPDNN_FLYDSL_GFX1250_BWD_PITCH)
        if constexpr(SLOT == Slot::PREP)
        {
            const auto& plan = preparedSplit.plan();
            if(plan.repack)
            {
                launchPitchCopy(*plan.repack,
                                plan.uids,
                                deviceBuffers,
                                numDeviceBuffers,
                                workspace,
                                plan.workspace.totalBytes,
                                stream,
                                true,
                                preparedSplit.pitchCopyForStream(stream));
            }
        }
#endif
        if constexpr(C2)
        {
            const auto& plan = preparedSplit.plan();
            const auto& d = std::get<DkdvKernargs>(arguments.kernel);
            auto* partK = static_cast<char*>(workspace) + plan.c2PartK;
            auto* partV = static_cast<char*>(workspace) + plan.c2PartV;
            // Prefix and D64 MQA producers overwrite every partial consumed by their merge.
            if(plan.c2NeedsClear && hipMemsetAsync(partK, 0, plan.c2Bytes, stream) != hipSuccess)
            {
                native::failBadParam(ERROR_SCOPE, "C2 workspace initialization failed");
            }
            const auto launch = [&](const auto&... args) {
                preparedSplit.kernelForStream(stream).launch(stream, args...);
            };
            if(plan.fp32HeadSplit)
            {
                auto producer = d;
                producer.dK = partK;
                producer.dV = partV;
                const auto dim = plan.problem.headDimQk;
                const auto pitch = plan.problem.seqLenKv * dim;
                producer.strideDK = {plan.problem.numHeads * pitch, pitch, dim};
                producer.strideDV = producer.strideDK;
                std::apply(launch, producer.tie());
            }
            else
            {
                std::apply(launch, C2ProducerArgs{d, partK, partV}.tie());
            }
            if(plan.c2RuntimeMerge)
            {
                const RuntimeC2MergeArgs merge{partK,
                                               partV,
                                               d.dK,
                                               d.dV,
                                               d.strideDK,
                                               d.strideDV,
                                               plan.fp32HeadSplit ? 1.0F : d.smScale,
                                               d.maxSeqlenK,
                                               d.hdimQk,
                                               plan.c2Splits};
                std::apply(
                    [&](const auto&... args) {
                        preparedSplit.reduceForStream(stream).launch(stream, args...);
                    },
                    merge.tie());
                return;
            }
            const C2MergeArgs merge{partK,
                                    partV,
                                    d.dK,
                                    d.dV,
                                    d.strideDK,
                                    d.strideDV,
                                    plan.fp32HeadSplit ? 1.0F : d.smScale,
                                    plan.prefixKeys != 0 ? plan.prefixKeys : d.maxSeqlenK};
            std::apply(
                [&](const auto&... args) {
                    preparedSplit.reduceForStream(stream).launch(stream, args...);
                },
                merge.tie());
            return;
        }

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
        if constexpr(SLOT == Slot::DKDV && !SOURCES)
        {
            const auto& plan = preparedSplit.plan();
            if(plan.kvTailBytes != 0)
            {
                const auto& d = std::get<DkdvKernargs>(arguments.kernel);
                for(void* output : {d.dK, d.dV})
                {
                    if(hipMemsetAsync(static_cast<char*>(output) + plan.kvTailOffset,
                                      0,
                                      plan.kvTailBytes,
                                      stream)
                       != hipSuccess)
                    {
                        native::failBadParam(ERROR_SCOPE, "zeroing the invisible KV suffix failed");
                    }
                }
            }
        }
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
#if defined(HIPDNN_FLYDSL_GFX1250_BWD_PITCH)
        if constexpr(SLOT == Slot::DQ)
        {
            const auto& plan = preparedSplit.plan();
            if(plan.repack)
            {
                launchPitchCopy(*plan.repack,
                                plan.uids,
                                deviceBuffers,
                                numDeviceBuffers,
                                workspace,
                                plan.workspace.totalBytes,
                                stream,
                                false,
                                preparedSplit.pitchCopyForStream(stream));
            }
        }
#endif
    }

    std::optional<SavedLaunchInputs>
        saveLaunchInputs(const PreparedDispatch& prepared) const override
    {
        if constexpr(C2 || DIRECT)
        {
            return std::nullopt;
        }
        const auto& plan = dynamic_cast<const PreparedFlydslSdpaBwdSplit&>(prepared).plan();
        if(plan.requiresGraphRestore)
        {
            return std::nullopt;
        }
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
        if constexpr(C2 || DIRECT)
        {
            return nullptr;
        }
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
        if constexpr(C2 || DIRECT)
        {
            return nullptr;
        }
        const auto primaryName = primaryLaunchName();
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
        return !C2 && !DIRECT;
    }

    bool supportsSavingAllLaunches() const override
    {
        return !C2 && !DIRECT;
    }

private:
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
template <Slot SLOT,
          bool SOURCES = false,
          bool DQ_U2 = false,
          bool C2 = false,
          bool DIRECT = false,
          bool SPLIT_REDUCE = false>
const FlydslSdpaBwdSplitDispatchHandler<SLOT, SOURCES, DQ_U2, C2, DIRECT, SPLIT_REDUCE>&
    flydslSdpaBwdSplitDispatchHandler()
{
    static const compilation::HiprtcKernelCompiler s_kernelCompiler;
    static const compilation::KpackKernelLoader s_kpackLoader(flydslSdpaBwdSplitKpackModuleCache());
    static const FlydslSdpaBwdSplitDispatchHandler<SLOT, SOURCES, DQ_U2, C2, DIRECT, SPLIT_REDUCE>
        s_dispatchHandler(s_kernelCompiler, s_kpackLoader);
    return s_dispatchHandler;
}

} // namespace

void resetFlydslSdpaBwdSplitModuleCache()
{
    flydslSdpaBwdSplitKpackModuleCache().clear();
}

namespace
{
constexpr std::string_view Q1_SCOPE = "flydsl_sdpa_bwd_decode";

struct Q1Problem
{
    int64_t batch;
    int64_t heads;
    int64_t kvHeads;
    int64_t keys;
    int64_t width;
    float scale;
    data_objects::DataType dtype;
    bool causal;
    bool padded;
    std::array<int64_t, 11> uids;
    std::array<size_t, 11> bytes;
};

std::optional<Q1Problem> matchQ1(const MatchContext& context)
{
    if(hipdnn_plugin_sdk::stripArchFeatures(context.deviceProperties.gcnArchName) != "gfx1250"
       || context.deviceProperties.warpSize != 32 || context.graph.nodeCount() != 1)
    {
        return std::nullopt;
    }
    auto options = bwd::SPLIT_MATCH_OPTIONS;
    options.acceptUnalignedDataStrides = true;
    options.acceptDsink = false; // Q1 decode has no sink reduction.
    const auto matched = bwd::matchSdpaBackward(context, options);
    const auto* p = std::get_if<bwd::SdpaBwdProblem>(&matched);
    if(p == nullptr || p->seqLenQ != 1 || p->seqLenKv > 32768 || p->numHeads > 128
       || p->numKvHeads != p->numVHeads || p->headDimQk != p->headDimV || p->ragged.any()
       || p->dropoutP != 0.0F || p->biasUid != bwd::NO_UID || p->dbiasUid != bwd::NO_UID
       || p->scaleSource != bwd::ScaleSource::VALUE)
    {
        return std::nullopt;
    }
    const auto& a
        = context.graph.getNodeWrapper(0).attributesAs<data_objects::SdpaBackwardAttributes>();
    const auto h = p->numHeads;
    const auto k = p->numKvHeads;
    const auto s = p->seqLenKv;
    const auto d = p->headDimQk;
    const bool padded = p->paddingMask && d <= 128;
    const bool bf16 = p->dtype == data_objects::DataType::BFLOAT16;
    const bool causal = a.causal_mask() || a.right_bound().value_or(bwd::NO_WINDOW) == 0;
    if(padded)
    {
        if((!bf16 && p->dtype != data_objects::DataType::HALF) || p->batch != 4 || h != 9 || k != h
           || s != 147 || !p->paddingMask || a.alibi_mask() || a.causal_mask_bottom_right()
           || a.diagonal_alignment() != data_objects::DiagonalAlignment::TOP_LEFT
           || a.left_bound().value_or(bwd::NO_WINDOW) != bwd::NO_WINDOW
           || a.right_bound().value_or(causal ? 0 : bwd::NO_WINDOW)
                  != (causal ? 0 : bwd::NO_WINDOW))
        {
            return std::nullopt;
        }
        for(const auto uid : {p->seqLenQUid, p->seqLenKvUid})
        {
            const auto* length = sdpa_graph::findTensor(context, uid);
            if(length == nullptr || length->strides() == nullptr || length->strides()->size() != 4
               || length->strides()->Get(0) != 1)
            {
                return std::nullopt;
            }
        }
    }
    else if(!bf16 || p->batch != 1 || (d != 128 && d != 256) || p->masked || p->paddingMask)
    {
        return std::nullopt;
    }
    const std::array<int64_t, 4> query{h * d, d, h * d, 1};
    const std::array<int64_t, 4> key{k * s * d, d, k * d, 1};
    const std::array<int64_t, 4> stats{h, 1, 1, 1};
    const auto qBytes = static_cast<size_t>(p->batch * h * d * p->elementBytes);
    const auto kBytes = static_cast<size_t>(p->batch * k * s * d * p->elementBytes);
    const auto lengthBytes = static_cast<size_t>(p->batch) * sizeof(int32_t);
    Q1Problem problem{p->batch,
                      h,
                      k,
                      s,
                      d,
                      p->scaleValue,
                      p->dtype,
                      causal,
                      padded,
                      {a.q_tensor_uid(),
                       a.k_tensor_uid(),
                       a.v_tensor_uid(),
                       a.o_tensor_uid(),
                       a.do_tensor_uid(),
                       a.stats_tensor_uid(),
                       a.dk_tensor_uid(),
                       a.dv_tensor_uid(),
                       a.dq_tensor_uid(),
                       p->seqLenQUid,
                       p->seqLenKvUid},
                      {qBytes,
                       kBytes,
                       kBytes,
                       qBytes,
                       qBytes,
                       static_cast<size_t>(p->batch * h) * sizeof(float),
                       kBytes,
                       kBytes,
                       qBytes,
                       lengthBytes,
                       lengthBytes}};
    for(size_t i = 0; i < 9; ++i)
    {
        const auto* t = sdpa_graph::findTensor(context, problem.uids[i]);
        const auto* strides = t != nullptr ? t->strides() : nullptr;
        const auto* expected = &query;
        if(i == 5)
        {
            expected = &stats;
        }
        else if(i == 1 || i == 2 || i == 6 || i == 7)
        {
            expected = &key;
        }
        if(strides == nullptr
           || !std::equal(strides->begin(), strides->end(), expected->begin(), expected->end()))
        {
            return std::nullopt;
        }
    }
    return problem;
}

struct Q1Geometry
{
    unsigned tiles;
    unsigned producerThreads;
    size_t bytes;
    bool runtimeWidth = false;
};

std::optional<Q1Geometry> matchQ1Kernel(const Q1Problem& p, const KernelDefinition& kernel)
{
    const auto get = [&](std::string_view name) {
        return flydsl_sdpa::integerMetadata(kernel, name).value_or(-1);
    };
    const auto tiles = get("tiles");
    const auto threads = get("producer_threads");
    const auto width = get("width");
    if(get("heads_q") != p.heads || get("heads_kv") != p.kvHeads || get("keys") != p.keys)
    {
        return std::nullopt;
    }
    if(p.padded)
    {
        const auto dtype = p.dtype == data_objects::DataType::HALF ? "f16" : "bf16";
        const auto pitch = ((p.width + 31) / 32) * 32;
        const bool runtimeWidth = width == -pitch;
        if((!runtimeWidth && (width != p.width || (width != 59 && width != 111)))
           || flydsl_sdpa::stringMetadata(kernel, "dtype") != dtype
           || get("causal") != static_cast<int64_t>(p.causal) || threads != 128
           || tiles != (p.causal ? 10 : 37) || get("streamed_q") != 0)
        {
            return std::nullopt;
        }
        return Q1Geometry{static_cast<unsigned>(tiles),
                          128U,
                          static_cast<size_t>(p.batch * p.heads * tiles * pitch) * sizeof(float),
                          runtimeWidth};
    }
    if(width != p.width || tiles < 16 || tiles > 2048 || tiles % 16 != 0 || p.keys % tiles != 0
       || (threads != 64 && threads != 128 && threads != 256)
       || (p.keys / tiles) % (threads / 32) != 0)
    {
        return std::nullopt;
    }
    return Q1Geometry{static_cast<unsigned>(tiles),
                      static_cast<unsigned>(threads),
                      static_cast<size_t>(p.heads * tiles * p.width) * sizeof(float)};
}

std::optional<BoundTokens> q1GraphMatches(const MatchContext& context)
{
    return matchQ1(context) ? std::optional<BoundTokens>(BoundTokens{}) : std::nullopt;
}

bool q1KernelMatches(const MatchContext& context,
                     const BoundTokens& /*bound*/,
                     const KernelDefinition& kernel)
{
    const auto p = matchQ1(context);
    return p && matchQ1Kernel(*p, kernel).has_value();
}

double q1Score(const MatchContext& /*context*/,
               const BoundTokens& /*bound*/,
               const KernelDefinition& kernel)
{
    return static_cast<double>(kernel.priority);
}

struct Q1Prepared final : PreparedDispatch
{
    Q1Prepared(Q1Problem p,
               size_t bytes,
               bool useRuntimeWidth,
               DeviceId device,
               IngestorKernelCode producer,
               IngestorKernelCode merge)
        : problem(p)
        , workspaceBytes(bytes)
        , runtimeWidth(useRuntimeWidth)
        , deviceId(device)
        , producerCode(std::move(producer))
        , mergeCode(std::move(merge))
        , producerKernel(producerCode.kernelFor(device))
        , mergeKernel(mergeCode.kernelFor(device))
    {
    }
    Q1Problem problem;
    size_t workspaceBytes;
    bool runtimeWidth;
    DeviceId deviceId;
    IngestorKernelCode producerCode;
    IngestorKernelCode mergeCode;
    const compilation::IRunnableKernel& producerKernel;
    const compilation::IRunnableKernel& mergeKernel;
};

class Q1Dispatch final : public IKernelDispatchHandler<Handle>, public ISlottedDispatchSerialization
{
public:
    explicit Q1Dispatch(compilation::KpackModuleCache& cache)
        : _loader(cache)
    {
    }

    std::set<std::string> launchNames() const override
    {
        return {"producer", "merge"};
    }

    size_t workspaceBytes(const MatchContext& context,
                          const BoundTokens& /*bound*/,
                          const KernelDefinition& kernel) const override
    {
        const auto p = matchQ1(context);
        const auto g = p ? matchQ1Kernel(*p, kernel) : std::nullopt;
        if(!g)
        {
            native::failBadParam(Q1_SCOPE, "incompatible decode geometry");
        }
        return g->bytes;
    }

    std::string_view savedSlotName() const override
    {
        return SDPA_BWD_DECODE_SLOT;
    }

    size_t alignedSharedBytes(const MatchContext& /*context*/) const override
    {
        return 0;
    }

    static constexpr auto SAVED_DISPATCH = "hipkernel.flydsl_sdpa_bwd_decode.dispatch.saved.v1";

    serialization::SlotStagePayload captureSlot(const KernelDefinition& kernel,
                                                const PreparedDispatch& prepared,
                                                size_t scratchBytes) const override
    {
        const auto& plan = dynamic_cast<const Q1Prepared&>(prepared);
        serialization::SlotStagePayload stage;
        stage.name = savedSlotName();
        stage.kernelId = kernel.kernelId;
        stage.scratchBytes = scratchBytes;
        stage.dispatch = {SAVED_DISPATCH, kernel.metadata};
        const auto save = [&](const char* name, const IngestorKernelCode& code) {
            const auto& source = kernel.sources.at(name);
            if(!serialization::isSerializableSourceKind(source.kind))
            {
                serialization::refuseIngestorPlanSave(
                    serialization::IngestorPlanRefusal::INCOMPATIBLE,
                    "backward decode has an unsupported source");
            }
            auto object = code.readCodeObject();
            stage.launches.emplace_back(name,
                                        SavedKernelCode{kernel.kernelId,
                                                        source.kind,
                                                        std::move(object.symbol),
                                                        std::move(object.target),
                                                        std::move(object.sha256),
                                                        source.signature,
                                                        std::move(object.bytes),
                                                        name});
        };
        save("producer", plan.producerCode);
        save("merge", plan.mergeCode);
        return stage;
    }

    std::unique_ptr<PreparedDispatch>
        restoreSlot(const MatchContext& context,
                    serialization::SlotStagePayload stage) const override
    {
        const auto p = matchQ1(context);
        KernelDefinition kernel;
        kernel.kernelId = stage.kernelId;
        kernel.name = "saved backward decode";
        kernel.metadata = std::move(stage.dispatch.values);
        const auto g = p ? matchQ1Kernel(*p, kernel) : std::nullopt;
        if(stage.dispatch.dispatchSymbol != SAVED_DISPATCH || !g || g->bytes != stage.scratchBytes
           || stage.launches.size() != 2 || stage.launches[0].first != "producer"
           || stage.launches[1].first != "merge")
        {
            serialization::refuseIngestorPlan(serialization::IngestorPlanRefusal::INCOMPATIBLE,
                                              "saved backward decode contract does not match");
        }
        auto& producer = stage.launches[0].second;
        auto& merge = stage.launches[1].second;
        requireSignatureMatch(producer.recordedSignature,
                              producerSignature(p->padded, g->runtimeWidth),
                              producer.symbol,
                              kernel.name);
        requireSignatureMatch(
            merge.recordedSignature, mergeSignature(g->runtimeWidth), merge.symbol, kernel.name);
        return makePlan(context,
                        *p,
                        *g,
                        IngestorKernelCode::fromSavedKernelCode(
                            std::move(producer), kernel.name, context.deviceId),
                        IngestorKernelCode::fromSavedKernelCode(
                            std::move(merge), kernel.name, context.deviceId));
    }

    std::unique_ptr<PreparedDispatch> prepare(const MatchContext& context,
                                              const BoundTokens& /*bound*/,
                                              const KernelDefinition& kernel) const override
    {
        const auto p = matchQ1(context);
        const auto g = p ? matchQ1Kernel(*p, kernel) : std::nullopt;
        if(!g)
        {
            native::failBadParam(Q1_SCOPE, "incompatible decode geometry");
        }
        return makePlan(context,
                        *p,
                        *g,
                        buildIngestorKernelCode(_loader,
                                                context,
                                                launchKernelDefinition(kernel, "producer"),
                                                producerSignature(p->padded, g->runtimeWidth)),
                        buildIngestorKernelCode(_loader,
                                                context,
                                                launchKernelDefinition(kernel, "merge"),
                                                mergeSignature(g->runtimeWidth)));
    }

    void launch(const Handle& handle,
                const PreparedDispatch& dispatch,
                const hipdnnPluginDeviceBuffer_t* buffers,
                uint32_t count,
                void* workspace) const override
    {
        const auto& plan = dynamic_cast<const Q1Prepared&>(dispatch);
        const auto stream = handle.getStream();
        const auto start = reinterpret_cast<uintptr_t>(workspace);
        if(buffers == nullptr || workspace == nullptr || start % 16 != 0
           || device::launchDeviceOrdinal(stream) != plan.deviceId)
        {
            native::failBadParam(
                Q1_SCOPE, "buffers and aligned workspace on the prepare device are required");
        }
        std::array<void*, 11> ptr{};
        const size_t operands = plan.problem.padded ? 11 : 9;
        const auto isGradient = [](size_t i) { return i >= 6 && i <= 8; };
        for(size_t i = 0; i < operands; ++i)
        {
            ptr[i] = hipdnn_plugin_sdk::findDeviceBuffer(plan.problem.uids[i], buffers, count).ptr;
            const auto addr = reinterpret_cast<uintptr_t>(ptr[i]);
            const auto overlap = [](uintptr_t a, size_t n, uintptr_t b, size_t m) {
                return a <= b ? b - a < n : a - b < m;
            };
            size_t alignment = 16;
            if(i == 5 || i >= 9)
            {
                alignment = 4;
            }
            else if(plan.problem.padded)
            {
                alignment = 2;
            }
            if(ptr[i] == nullptr || addr % alignment != 0
               || overlap(start, plan.workspaceBytes, addr, plan.problem.bytes[i]))
            {
                native::failBadParam(Q1_SCOPE,
                                     "invalid operand alignment or overlapping workspace");
            }
            for(size_t j = 0; i >= 6 && j < i; ++j)
            {
                if((isGradient(i) || isGradient(j))
                   && overlap(addr,
                              plan.problem.bytes[i],
                              reinterpret_cast<uintptr_t>(ptr[j]),
                              plan.problem.bytes[j]))
                {
                    native::failBadParam(Q1_SCOPE,
                                         "gradient operands must not alias other buffers");
                }
            }
        }
        if(plan.problem.padded)
        {
            const auto launchPadded = [&](auto... dim) {
                plan.producerKernel.launch(stream,
                                           ptr[0],
                                           ptr[1],
                                           ptr[2],
                                           ptr[3],
                                           ptr[4],
                                           ptr[5],
                                           ptr[6],
                                           ptr[7],
                                           workspace,
                                           ptr[9],
                                           ptr[10],
                                           plan.problem.scale,
                                           dim...);
                plan.mergeKernel.launch(stream, workspace, ptr[8], dim...);
            };
            if(plan.runtimeWidth)
            {
                launchPadded(static_cast<int32_t>(plan.problem.width));
            }
            else
            {
                launchPadded();
            }
            return;
        }
        plan.producerKernel.launch(stream,
                                   ptr[0],
                                   ptr[1],
                                   ptr[2],
                                   ptr[3],
                                   ptr[4],
                                   ptr[5],
                                   ptr[6],
                                   ptr[7],
                                   workspace,
                                   plan.problem.scale);
        plan.mergeKernel.launch(stream, workspace, ptr[8]);
    }

private:
    static std::vector<KernelArgument> producerSignature(bool padded, bool runtimeWidth)
    {
        const KernelArgument pointer{"global_buffer", sizeof(void*), 0, ""};
        std::vector<KernelArgument> signature;
        signature.reserve((padded ? 12U : 10U) + (runtimeWidth ? 1U : 0U));
        signature.assign(padded ? 11 : 9, pointer);
        signature.push_back({"by_value", sizeof(float), 0, ""});
        if(runtimeWidth)
        {
            signature.push_back({"by_value", sizeof(int32_t), 0, ""});
        }
        return signature;
    }

    static std::vector<KernelArgument> mergeSignature(bool runtimeWidth)
    {
        const KernelArgument pointer{"global_buffer", sizeof(void*), 0, ""};
        if(runtimeWidth)
        {
            return {pointer, pointer, {"by_value", sizeof(int32_t), 0, ""}};
        }
        return {pointer, pointer};
    }

    static std::unique_ptr<PreparedDispatch> makePlan(const MatchContext& context,
                                                      const Q1Problem& p,
                                                      const Q1Geometry& g,
                                                      IngestorKernelCode producer,
                                                      IngestorKernelCode merge)
    {
        producer.setBlockSize(g.producerThreads, 1, 1);
        producer.setGridSize(
            g.tiles, static_cast<unsigned>(p.kvHeads), static_cast<unsigned>(p.batch));
        merge.setBlockSize(128, 1, 1);
        merge.setGridSize(static_cast<unsigned>(p.batch * p.heads),
                          p.padded ? 1U : static_cast<unsigned>(p.width / 32),
                          1);
        return std::make_unique<Q1Prepared>(
            p, g.bytes, g.runtimeWidth, context.deviceId, std::move(producer), std::move(merge));
    }

    compilation::KpackKernelLoader _loader;
};
} // namespace

void registerFlydslSdpaBwdSplitSymbols(SymbolScope<Handle>& scope)
{
    static const Q1Dispatch s_decodeHandler(flydslSdpaBwdSplitKpackModuleCache());
    scope.add("hipkernel.flydsl_sdpa_bwd_decode.graph_match", &q1GraphMatches);
    scope.add("hipkernel.flydsl_sdpa_bwd_decode.kernel_match", &q1KernelMatches);
    scope.add("hipkernel.flydsl_sdpa_bwd_decode.score", &q1Score);
    scope.add("hipkernel.flydsl_sdpa_bwd_decode.dispatch", &s_decodeHandler);
    scope.add(Q1Dispatch::SAVED_DISPATCH, &s_decodeHandler);
    scope.add(std::string(GRAPH_MATCHER_SYMBOL), &flydslSdpaBwdSplitGraphMatches);
    scope.add(std::string(PREP_KERNEL_MATCHER_SYMBOL),
              &flydslSdpaBwdSplitKernelMatches<Slot::PREP>);
    scope.add(std::string(DKDV_KERNEL_MATCHER_SYMBOL),
              &flydslSdpaBwdSplitKernelMatches<Slot::DKDV>);
    scope.add(std::string(DQ_KERNEL_MATCHER_SYMBOL), &flydslSdpaBwdSplitKernelMatches<Slot::DQ>);
    const auto addDispatch = [&scope](std::string_view symbol, const auto& handler) {
        scope.add(std::string(symbol), &handler);
        scope.add(handler.savedDispatchSymbol(), &handler);
    };
    addDispatch(PREP_DISPATCH_SYMBOL, flydslSdpaBwdSplitDispatchHandler<Slot::PREP>());
    addDispatch(PREP_SINK_DISPATCH_SYMBOL, flydslSdpaBwdSplitDispatchHandler<Slot::PREP, true>());
    addDispatch(DKDV_DISPATCH_SYMBOL, flydslSdpaBwdSplitDispatchHandler<Slot::DKDV>());
    static const compilation::HiprtcKernelCompiler s_c2Compiler;
    static const compilation::KpackKernelLoader s_c2Loader(flydslSdpaBwdSplitKpackModuleCache());
    static const FlydslSdpaBwdSplitDispatchHandler<Slot::DKDV, false, false, true> s_c2Handler(
        s_c2Compiler, s_c2Loader);
    addDispatch("hipkernel.flydsl_sdpa_bwd_split.dkdv_c2.dispatch", s_c2Handler);
    scope.add(std::string(DIRECT_GRAPH_SYMBOL), &flydslSdpaBwdDirectGraphMatches);
    static const FlydslSdpaBwdSplitDispatchHandler<Slot::DKDV, false, false, false, true>
        s_directDkdv(s_c2Compiler, s_c2Loader);
    static const FlydslSdpaBwdSplitDispatchHandler<Slot::DQ, false, false, false, true> s_directDq(
        s_c2Compiler, s_c2Loader);
    addDispatch(DIRECT_DKDV_SYMBOL, s_directDkdv);
    addDispatch(DIRECT_DQ_SYMBOL, s_directDq);
    addDispatch(DQ_DISPATCH_SYMBOL, flydslSdpaBwdSplitDispatchHandler<Slot::DQ>());
    addDispatch(DQ_REDUCE_DISPATCH_SYMBOL, flydslSdpaBwdSplitDispatchHandler<Slot::DQ, true>());
    addDispatch(DKDV_U2_DISPATCH_SYMBOL, flydslSdpaBwdSplitDispatchHandler<Slot::DKDV, true>());
    addDispatch(DQ_U2_DISPATCH_SYMBOL, flydslSdpaBwdSplitDispatchHandler<Slot::DQ, false, true>());
    addDispatch(DKDV_SPLIT_Q_DISPATCH_SYMBOL,
                flydslSdpaBwdSplitDispatchHandler<Slot::DKDV, false, false, false, false, true>());
    addDispatch(DKDV_U2_SPLIT_Q_DISPATCH_SYMBOL,
                flydslSdpaBwdSplitDispatchHandler<Slot::DKDV, true, false, false, false, true>());
    addDispatch(DQ_SPLIT_KV_DISPATCH_SYMBOL,
                flydslSdpaBwdSplitDispatchHandler<Slot::DQ, false, false, false, false, true>());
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
              &flydslSdpaBwdSplitDispatchHandler<Slot::DKDV, false, false, false, false, true>());
    scope.add(std::string(FLYDSL_SDPA_BWD_SPLIT_DKDV_SPLIT_Q_DISPATCH_SYMBOL_V2),
              &flydslSdpaBwdSplitDispatchHandler<Slot::DKDV, false, false, false, false, true>());
    scope.add(std::string(FLYDSL_SDPA_BWD_SPLIT_DKDV_U2_SPLIT_Q_DISPATCH_SYMBOL_V1),
              &flydslSdpaBwdSplitDispatchHandler<Slot::DKDV, true, false, false, false, true>());
    scope.add(std::string(FLYDSL_SDPA_BWD_SPLIT_DQ_SPLIT_KV_DISPATCH_SYMBOL_V1),
              &flydslSdpaBwdSplitDispatchHandler<Slot::DQ, false, false, false, false, true>());
    scope.add(std::string(FLYDSL_SDPA_BWD_SPLIT_DQ_SPLIT_KV_DISPATCH_SYMBOL_V2),
              &flydslSdpaBwdSplitDispatchHandler<Slot::DQ, false, false, false, false, true>());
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
