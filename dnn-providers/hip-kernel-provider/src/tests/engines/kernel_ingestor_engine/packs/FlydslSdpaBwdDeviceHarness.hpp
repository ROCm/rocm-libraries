// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_FLYDSL)

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <hip/hip_runtime_api.h>

#include <flatbuffers/flatbuffers.h>
#include <hipdnn_data_sdk/types/Bfloat16.hpp>
#include <hipdnn_data_sdk/types/Half.hpp>
#include <hipdnn_data_sdk/utilities/EngineNames.hpp>
#include <hipdnn_flatbuffers_sdk/data_objects/engine_config_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/engine_details_generated.h>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/EngineConfigWrapper.hpp>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/GraphWrapper.hpp>
#include <hipdnn_plugin_sdk/PluginApiDataTypes.h>
#include <hipdnn_plugin_sdk/PluginException.hpp>
#include <hipdnn_plugin_sdk/ingestor/GenericPlan.hpp>
#include <hipdnn_plugin_sdk/ingestor/SavedDispatch.hpp>
#include <hipdnn_test_sdk/utilities/MockEngineConfig.hpp>
#include <hipdnn_test_sdk/utilities/TestUtilities.hpp>

#include "core/Container.hpp"
#include "core/Context.hpp"
#include "core/Handle.hpp"
#include "engines/kernel_ingestor_engine/IngestorPreparedDispatch.hpp"
#include "engines/kernel_ingestor_engine/packs/FlydslNormDeviceTestSupport.hpp"
#include "engines/kernel_ingestor_engine/packs/FlydslSdpaBwdLaunchValues.hpp"
#include "engines/kernel_ingestor_engine/packs/FlydslSdpaBwdTestGraphs.hpp"
#include "engines/kernel_ingestor_engine/packs/FlydslSdpaDropout.hpp"
#include "engines/kernel_ingestor_engine/packs/FlydslSdpaObjectTestSupport.hpp"
#include "engines/kernel_ingestor_engine/packs/FlydslSdpaPhiloxOracle.hpp"

/**
 * @file FlydslSdpaBwdDeviceHarness.hpp
 * @brief The SDPA backward device harness: one graph described by a BwdCase, executed through
 *        the engine manager and compared with a double-precision backward pass.
 *
 * Each run builds the graph, asks the manager whether the engine under test claims it, builds
 * that engine's execution plan (the manager takes the engine by id, so no other engine can serve
 * the graph) and executes it on deterministic inputs. dQ, dK, dV and, on a bias graph that asks
 * for it, dBias are compared with a backward pass over the same inputs: the forward output and
 * the log-sum-exp the kernels consume are computed by the reference from those inputs, with the
 * same dropout mask, and rounded to the graph's dtype. A row no key reaches has O = 0 and
 * LSE = -inf (the forward engines' convention), and its dQ row, and its share of dK, dV and
 * dBias, is zero.
 *
 * A case describes the shape, the mask (a causal diagonal at either corner and a window), the
 * bias (and the values that mask whole rows), the head dims of Q/K and V, the scale (a value, a
 * pass-by-value tensor read at execute, or none) and the layout every tensor is read and
 * written through (head-major, sequence-major, packed QKV views). The reference works on dense
 * logical (B, H, S, D) tensors; every device tensor is scattered into, and gathered from, its
 * own strides.
 *
 * An ObjectPin selects one staged object of one slot of the split engine through the engine
 * configuration, the way hipdnn_bench --sweep does: the candidates the engine enumerates for
 * the graph carry each kernel's knob settings, and the settings of the pinned object's slot go
 * into the configuration the plan is built from. The run then checks that the plan built that
 * object.
 *
 * expectObjectCase() launches one object through its dispatch handler alone, with no graph or
 * kernel matcher in front of it, so an object the engine declines is launched all the same.
 *
 * A case can launch its graph several times (`repeatLaunches`): every launch (the first included)
 * starts from poisoned gradients, dBias and workspace (the poison byte alternates 0xFF, NaN, and
 * 0x7B, a finite value, per launch), and every logical gradient element (a padded row's pitch gap
 * is not compared) must equal the first launch's bit for bit.
 *
 * Tolerances are relative to the largest reference element of each gradient, or of each row of
 * it with `perRowTolerance`: a kernel that is wrong, rather than rounded, misses by a good
 * fraction of it.
 */
namespace hip_kernel_provider::kernel_ingestor_engine::testing::bwd_device
{

using hipdnn_flatbuffers_sdk::data_objects::DataType;

namespace uid = hip_kernel_provider::kernel_ingestor_engine::testing::sdpa_bwd_uid;

inline constexpr std::string_view MERGED_ENGINE = "hipkernel:flydsl_sdpa_bwd_merged";
inline constexpr std::string_view SPLIT_ENGINE = "hipkernel:flydsl_sdpa_bwd_split";

/// The ops whose objects an engine launches; the split engine launches one per slot.
inline const std::vector<std::string_view> MERGED_OPS{"sdpa_bwd_merged"};
inline const std::vector<std::string_view> SPLIT_OPS{
    "sdpa_bwd_prep", "sdpa_bwd_dkdv", "sdpa_bwd_dq"};

// ---------------------------------------------------------------------------
// Cases
// ---------------------------------------------------------------------------

/// The causal diagonal of a mask.
enum class BwdMask
{
    NONE,
    TOP_LEFT,
    BOTTOM_RIGHT
};

/// Where the softmax scale comes from.
enum class BwdScale
{
    /// attn_scale_value of 1 / sqrt(Dqk).
    VALUE,
    /// A pass-by-value tensor with no baked value, supplied at execute.
    RUNTIME_TENSOR,
    /// The graph states none: the scale is 1.
    NONE
};

/// How the tensors are laid out in memory.
enum class BwdLayout
{
    /// (B, H, S, D) with rows a whole vector apart.
    HEAD_MAJOR,
    /// (B, S, H, D): every data tensor sequence-major, the log-sum-exp (B, S, H).
    SEQ_MAJOR,
    /// Q, K, dQ, dK head-major; V, O, dO, dV sequence-major; the log-sum-exp (B, S, H).
    SEQ_MAJOR_VALUE,
    /// Q, K, V views into one (B, S, 3, H, D) buffer and dQ, dK, dV into another.
    PACKED_QKV
};

/// The values of a bias.
enum class BwdBiasFill
{
    VALUES,
    /// Every key of every third row at the lowest finite value of the bias's dtype.
    LOWEST_ROWS,
    /// Every key of every third row at -inf: a row no key reaches.
    NEG_INF_ROWS,
    /// The first `biasLeadingKeys` keys of every row at -inf.
    NEG_INF_LEADING_KEYS,
    /// Every element at `biasValue`.
    CONSTANT
};

/// The data of Q, K, V and dO.
enum class BwdData
{
    /// Deterministic k/32 noise.
    NOISE,
    /// Q = K = 0 and V = dO = 1: every score is the bias, P is the same across the keys, and dQ
    /// and dK are exactly zero.
    ZERO_SCORES,
    /// Dense Q, periodic K/V, and nonzero dO at widely separated query rows.
    PERIODIC_KEYS_SPARSE_DO
};

/// What the elements of O's rows beyond the head dim (the row pitch's padding) hold.
enum class BwdOPadFill
{
    ZERO,
    /// A quiet NaN: a kernel that reads O's padding and multiplies it by a masked zero gets NaN.
    NAN_VALUE,
    /// +inf: `0 * inf` is NaN too.
    POS_INF
};

/// Which of K and V hold a non-finite value at the keys no query row sees.
enum class BwdPoison
{
    NONE,
    K,
    V,
    K_AND_V
};

/// The (query row, key) of the NaN a NaN-bias launch puts in the bias (BwdCase::nanBiasAt).
inline constexpr std::pair<int64_t, int64_t> NAN_BIAS_AT{5, 7};

/// The tensors of a padded, sequence-major case that carry an offset tensor of their own,
/// [0, S, 2 * S, ...], and a multiplier that puts batch b at the address the sequence-major
/// layout gives it, so the memory is that layout's. The others stay dense.
enum class BwdRagged
{
    NONE,
    /// Q, O, dO, dQ and the stats; dK and dV are dense, so the tail-zero launch runs.
    QUERY_SIDE,
    /// K, V, dK and dV; dQ is dense, so the tail-zero launch runs.
    KEY_SIDE,
    /// dQ, dK and dV alone, beside dense inputs: no gradient is dense, so no tail-zero launch
    /// runs.
    GRADIENTS
};

/// What a graph computes: its shape and the features it turns on.
struct BwdCase
{
    DataType dtype = DataType::HALF;
    int64_t batch = 2;
    int64_t heads = 4;
    int64_t kvHeads = 4;
    int64_t seqQ = 96;
    int64_t seqKv = 96;
    int64_t headDim = 64;
    /// V's head dim; 0 is Q/K's.
    int64_t headDimV = 0;
    /// V's (and dV's) head count; 0 is K's.
    int64_t valueHeads = 0;
    BwdMask mask = BwdMask::NONE;
    /// cuDNN-convention bounds: key j is seen from query row r when
    /// r + off - left < j <= r + off + right, off being Skv - Sq at a bottom-right diagonal;
    /// left L keeps the L keys ending at the diagonal, the diagonal included.
    /// -1 is unbounded, except that a causal mask without a right bound has right 0.
    int64_t windowLeft = -1;
    int64_t windowRight = -1;
    bool bias = false;
    /// With a bias: whether the graph asks for its gradient, and which axes the bias (and so
    /// its gradient) broadcasts over.
    bool dbias = true;
    bool biasOverBatch = false;
    bool biasOverHead = false;
    /// The bias has one row for every query row (a row-broadcast bias; the graph asks for no
    /// gradient of it).
    bool biasOverRows = false;
    /// The bias's (and dBias's) dtype; unset is Q's.
    std::optional<DataType> biasType;
    /// Elements between the bias's rows; 0 is a whole 16-byte vector of the bias's dtype.
    int64_t biasPitch = 0;
    BwdBiasFill biasFill = BwdBiasFill::VALUES;
    /// The value of a CONSTANT bias.
    double biasValue = 0.0;
    /// With a bias: the (row, key) whose bias element is NaN in every batch and head the bias
    /// covers, on the device and in the backward reference, while the forward's output and
    /// log-sum-exp come from the clean bias (they are finite, as a forward over finite scores
    /// leaves them). P, dS and so dK and dV at that key, and dQ in that row, are NaN in the
    /// reference. The comparison holds dK and dV to that pattern: NaN where the reference is
    /// NaN, finite and matching elsewhere. dQ and dBias are compared on the elements the
    /// reference leaves finite only, so a NaN in dQ's row or in dBias's element is neither
    /// required nor refused: no kernel contract says whether those paths propagate it.
    std::optional<std::pair<int64_t, int64_t>> nanBiasAt;
    BwdData data = BwdData::NOISE;
    /// What the padding of O's rows holds. The reference never reads it.
    BwdOPadFill oPadFill = BwdOPadFill::ZERO;
    /// K and/or V hold @p poisonValue at every key no query row sees (outside every row's window,
    /// past the batch's valid key length) on the device; the reference reads the clean inputs. No
    /// gradient may take the value: each is finite and matches the reference, and dK and dV are
    /// exactly zero at those keys.
    BwdPoison poison = BwdPoison::NONE;
    float poisonValue = std::numeric_limits<float>::quiet_NaN();
    int64_t biasLeadingKeys = 40;
    /// Per-batch valid lengths of a padded varlen graph; empty for a dense one.
    std::vector<int32_t> lengthsQ;
    std::vector<int32_t> lengthsKv;
    /// Packed (THD): sequence b's tokens are stored end to end, lengthsQ[b] query and lengthsKv[b]
    /// key tokens each, every tensor ragged through its own offset table (multiplier: its own
    /// sequence stride) and the log-sum-exp packed (H, T). Sequence-major, with per-batch lengths;
    /// seqQ and seqKv stay the graph's declared extents.
    bool packed = false;
    /// The tensors that are ragged; anything but NONE needs a padded case in BwdLayout::SEQ_MAJOR.
    BwdRagged ragged = BwdRagged::NONE;
    float dropout = 0.0F;
    int64_t seed = 0x1234567;
    int64_t offset = 77;
    /// When set, the keep mask of the reference: 1.0 where the score at (batch, head, row, column)
    /// is kept, FLOAT [B, H, seqQ, seqKv] row-major (a forward engine's rng_dump), instead of the
    /// oracle's.
    std::vector<float> keepMask;
    BwdScale scaleForm = BwdScale::VALUE;
    /// The value of a RUNTIME_TENSOR scale.
    float runtimeScale = 0.07F;
    BwdLayout layout = BwdLayout::HEAD_MAJOR;
    bool headMajorStats = false;
    bool tightPitch = false;
    // Bound the CPU reference by repeating at most two independent batches
    // and two complete KV groups. The GPU still checks every output row.
    bool repeatReferenceHeads = false;
    /// Also require dQ to be exactly zero (not merely within the tolerance of the reference) in every row no key
    /// reaches, and the case to have such a row.
    bool keylessDqExactlyZero = false;
    /// Also require every element of dQ, dK and dV past a padded batch's valid lengths to be
    /// exactly zero (the tail-zero kernel's write set), and the case to have such elements.
    bool tailRowsZero = false;
    /// How many times the graph is launched. Every launch (the first included) starts from poisoned
    /// outputs and workspace (the poison byte alternates 0xFF, NaN, and 0x7B, a finite value, per
    /// launch) and must leave every logical gradient element (a padded row's pitch gap is not
    /// compared) bit-for-bit as the first launch did; the reference comparison is made on the first
    /// launch, so the later ones are within tolerance too.
    int repeatLaunches = 1;
    /// The bound of each gradient element is the tolerance times the largest reference element of
    /// its ROW (the innermost axis) instead of of the whole tensor, so an error in an ordinary row
    /// fails even when another row is far larger.
    bool perRowTolerance = false;
    /// The workspace size the plan must report, when set.
    std::optional<size_t> expectedWorkspaceBytes;
    /// The graph has a sink and a dSink, both [1, Hq, 1, 1] in `sinkDtype()`: O and the
    /// log-sum-exp carry the sink, and dSink is compared with the reference. The split engine
    /// serves it through the prep sink twin and the dsink_reduce kernel.
    bool dsink = false;
    /// Unset uses Q's dtype; FLOAT uses 32-bit sink and dSink beside a 16-bit Q.
    std::optional<DataType> sinkType;

    bool padded() const
    {
        return !lengthsQ.empty();
    }

    int64_t valueDim() const
    {
        return headDimV == 0 ? headDim : headDimV;
    }

    int32_t validQ(int64_t batchIndex) const
    {
        return padded() ? lengthsQ[static_cast<size_t>(batchIndex)] : static_cast<int32_t>(seqQ);
    }

    int32_t validKv(int64_t batchIndex) const
    {
        return padded() ? lengthsKv[static_cast<size_t>(batchIndex)] : static_cast<int32_t>(seqKv);
    }

    DataType biasDtype() const
    {
        return biasType.value_or(dtype);
    }

    DataType sinkDtype() const
    {
        return sinkType.value_or(dtype);
    }

    int64_t valueHeadCount() const
    {
        return valueHeads == 0 ? kvHeads : valueHeads;
    }

    /// The head of V and dV that query head @p head reads and feeds.
    int64_t valueHeadOf(int64_t head) const
    {
        return head / (heads / valueHeadCount());
    }

    int64_t biasRowStride() const
    {
        return biasPitch != 0 ? biasPitch : ceilToVectorOf(biasDtype(), seqKv);
    }

    int64_t biasBatch() const
    {
        return biasOverBatch ? 1 : batch;
    }

    int64_t biasHeads() const
    {
        return biasOverHead ? 1 : heads;
    }

    /// Rows of the bias: one when it broadcasts over the queries.
    int64_t biasRows() const
    {
        return biasOverRows ? 1 : seqQ;
    }

    /// Element strides of the bias (and dBias) axes (Bb, Hb, rows, Skv).
    std::array<int64_t, 4> biasStrides() const
    {
        const auto pitch = biasRowStride();
        return {biasHeads() * biasRows() * pitch, biasRows() * pitch, pitch, 1};
    }

    size_t biasElements() const
    {
        return static_cast<size_t>(biasBatch() * biasHeads() * biasRows() * seqKv);
    }

    /// The scale the kernels apply, as the float the graph or the execute call carries.
    double scale() const
    {
        switch(scaleForm)
        {
        case BwdScale::RUNTIME_TENSOR:
            return static_cast<double>(runtimeScale);
        case BwdScale::NONE:
            return 1.0;
        default:
            return static_cast<double>(
                static_cast<float>(1.0 / std::sqrt(static_cast<double>(headDim))));
        }
    }
};

/// One tensor's place in device memory: its logical (B, H, S, D) extents, the element strides
/// of those axes, and where it starts in its buffer group.
struct TensorView
{
    std::array<int64_t, 4> dims{};
    std::array<int64_t, 4> strides{};
    int64_t offset = 0;
    size_t group = 0;
    /// Packed (THD) views: the elements from `offset` to each batch's first row, and the rows each
    /// batch holds (its valid length); the batch stride is unused. Empty for a dense view.
    std::vector<int64_t> batchStart;
    std::vector<int64_t> batchRows;

    /// Elements from `offset` to batch @p b's first row.
    int64_t startOf(int64_t b) const
    {
        return batchStart.empty() ? b * strides[0] : batchStart[static_cast<size_t>(b)];
    }

    /// Rows batch @p b holds.
    int64_t rowsOf(int64_t b) const
    {
        return batchRows.empty() ? dims[2] : batchRows[static_cast<size_t>(b)];
    }

    /// Elements from the group's start to one past the last element this view addresses.
    size_t extent() const
    {
        int64_t last = offset;
        if(batchStart.empty())
        {
            for(size_t axis = 0; axis < 4; ++axis)
            {
                last += (dims[axis] - 1) * strides[axis];
            }
            return static_cast<size_t>(last + 1);
        }
        for(int64_t b = 0; b < dims[0]; ++b)
        {
            if(rowsOf(b) > 0)
            {
                last = std::max(last, offset + startOf(b) + (rowsOf(b) - 1) * strides[2]);
            }
        }
        last += (dims[1] - 1) * strides[1] + (dims[3] - 1) * strides[3];
        return static_cast<size_t>(last + 1);
    }
};

/// The ragged-offset table of a packed operand: the cumulative token counts, B + 1 entries.
inline std::vector<int32_t> packedTable(const std::vector<int32_t>& lengths)
{
    std::vector<int32_t> table{0};
    for(const auto length : lengths)
    {
        table.push_back(table.back() + length);
    }
    return table;
}

inline constexpr size_t GROUP_COUNT = 9;

/// Where every tensor of a case lives. Tensors of one group share a buffer.
struct BwdViews
{
    TensorView q;
    TensorView k;
    TensorView v;
    TensorView o;
    TensorView dO;
    TensorView stats;
    TensorView dq;
    TensorView dk;
    TensorView dv;

    std::array<TensorView*, GROUP_COUNT> all()
    {
        return {&q, &k, &v, &o, &dO, &stats, &dq, &dk, &dv};
    }

    std::array<const TensorView*, GROUP_COUNT> all() const
    {
        return {&q, &k, &v, &o, &dO, &stats, &dq, &dk, &dv};
    }

    /// Elements of each group's buffer.
    std::array<size_t, GROUP_COUNT> groupElements() const
    {
        std::array<size_t, GROUP_COUNT> elements{};
        for(const auto* view : all())
        {
            elements[view->group] = std::max(elements[view->group], view->extent());
        }
        return elements;
    }
};

inline BwdViews viewsOf(const BwdCase& c)
{
    const auto pitchQk = c.tightPitch ? c.headDim : ceilToVectorOf(c.dtype, c.headDim);
    const auto pitchV = c.tightPitch ? c.valueDim() : ceilToVectorOf(c.dtype, c.valueDim());
    const auto headMajor = [&](int64_t heads, int64_t seq, int64_t width, int64_t pitch) {
        TensorView view;
        view.dims = {c.batch, heads, seq, width};
        view.strides = {heads * seq * pitch, seq * pitch, pitch, 1};
        return view;
    };
    const auto seqMajor = [&](int64_t heads, int64_t seq, int64_t width, int64_t pitch) {
        TensorView view;
        view.dims = {c.batch, heads, seq, width};
        view.strides = {seq * heads * pitch, pitch, heads * pitch, 1};
        return view;
    };

    BwdViews views;
    const bool valueSeqMajor
        = c.layout == BwdLayout::SEQ_MAJOR || c.layout == BwdLayout::SEQ_MAJOR_VALUE;
    const bool qkSeqMajor = c.layout == BwdLayout::SEQ_MAJOR;
    views.q = qkSeqMajor ? seqMajor(c.heads, c.seqQ, c.headDim, pitchQk)
                         : headMajor(c.heads, c.seqQ, c.headDim, pitchQk);
    views.k = qkSeqMajor ? seqMajor(c.kvHeads, c.seqKv, c.headDim, pitchQk)
                         : headMajor(c.kvHeads, c.seqKv, c.headDim, pitchQk);
    views.v = valueSeqMajor ? seqMajor(c.valueHeadCount(), c.seqKv, c.valueDim(), pitchV)
                            : headMajor(c.valueHeadCount(), c.seqKv, c.valueDim(), pitchV);
    views.o = valueSeqMajor ? seqMajor(c.heads, c.seqQ, c.valueDim(), pitchV)
                            : headMajor(c.heads, c.seqQ, c.valueDim(), pitchV);
    views.dO = views.o;
    views.dq = views.q;
    views.dk = views.k;
    views.dv = views.v;

    views.stats.dims = {c.batch, c.heads, c.seqQ, 1};
    views.stats.strides = valueSeqMajor && !c.headMajorStats
                              ? std::array<int64_t, 4>{c.seqQ * c.heads, 1, c.heads, 1}
                              : std::array<int64_t, 4>{c.heads * c.seqQ, c.seqQ, 1, 1};

    if(c.packed)
    {
        if(c.layout != BwdLayout::SEQ_MAJOR || !c.padded())
        {
            throw std::invalid_argument(
                "a packed (THD) case is sequence-major, with per-batch lengths");
        }
        // The log-sum-exp is packed (H, T): the head stride spans the declared tokens.
        views.stats.strides = {int64_t{1} << 20, c.batch * c.seqQ, 1, 1};
        const auto raggedBy = [&](TensorView& view, const std::vector<int32_t>& lengths) {
            const auto table = packedTable(lengths);
            for(int64_t b = 0; b < c.batch; ++b)
            {
                view.batchStart.push_back(int64_t{table[static_cast<size_t>(b)]} * view.strides[2]);
                view.batchRows.push_back(lengths[static_cast<size_t>(b)]);
            }
        };
        for(auto* view : {&views.q, &views.o, &views.dO, &views.dq, &views.stats})
        {
            raggedBy(*view, c.lengthsQ);
        }
        for(auto* view : {&views.k, &views.v, &views.dk, &views.dv})
        {
            raggedBy(*view, c.lengthsKv);
        }
    }

    if(c.layout == BwdLayout::PACKED_QKV)
    {
        if(c.heads != c.kvHeads || c.valueHeadCount() != c.kvHeads || c.seqQ != c.seqKv
           || c.headDim != c.valueDim())
        {
            throw std::invalid_argument(
                "a packed QKV case needs equal head counts, lengths and head dims");
        }
        const auto slab = c.heads * pitchQk;
        for(auto* view : {&views.q, &views.k, &views.v})
        {
            view->strides = {c.seqQ * 3 * slab, pitchQk, 3 * slab, 1};
        }
        views.k.offset = slab;
        views.v.offset = 2 * slab;
        views.dq = views.q;
        views.dk = views.k;
        views.dv = views.v;
    }

    // Every tensor has a buffer of its own except the packed ones, which share per direction.
    const auto groups = std::array<TensorView*, GROUP_COUNT>{&views.q,
                                                             &views.k,
                                                             &views.v,
                                                             &views.o,
                                                             &views.dO,
                                                             &views.stats,
                                                             &views.dq,
                                                             &views.dk,
                                                             &views.dv};
    for(size_t index = 0; index < groups.size(); ++index)
    {
        groups[index]->group = index;
    }
    if(c.layout == BwdLayout::PACKED_QKV)
    {
        views.k.group = views.q.group;
        views.v.group = views.q.group;
        views.dk.group = views.dq.group;
        views.dv.group = views.dq.group;
    }
    return views;
}

/// The dense bias's place in its own buffer: (Bb, Hb, Sq, Skv), rows biasRowStride() apart.
inline TensorView biasViewOf(const BwdCase& c)
{
    TensorView view;
    view.dims = {c.biasBatch(), c.biasHeads(), c.biasRows(), c.seqKv};
    view.strides = c.biasStrides();
    return view;
}

/// A ragged tensor of a case: its name in the graph, the uid of its offset tensor, the multiplier
/// that puts batch b at the address of the sequence-major layout, and whether its sequence is the
/// query's.
struct RaggedTensor
{
    std::string_view name;
    int64_t offsetUid;
    int64_t multiplier;
    bool queryAxis;
};

/// The ragged tensors of @p c, in the order of the graph's tensors.
inline std::vector<RaggedTensor> raggedTensorsOf(const BwdCase& c)
{
    if(c.ragged == BwdRagged::NONE)
    {
        return {};
    }
    if(!c.padded() || c.layout != BwdLayout::SEQ_MAJOR)
    {
        throw std::invalid_argument(
            "a ragged case needs a padded case in the sequence-major layout");
    }
    const auto pitchQk = ceilToVectorOf(c.dtype, c.headDim);
    const auto pitchV = ceilToVectorOf(c.dtype, c.valueDim());
    const RaggedTensor q{"q", uid::RAGGED_OFFSET_Q, c.heads * pitchQk, true};
    const RaggedTensor k{"k", uid::RAGGED_OFFSET_K, c.kvHeads * pitchQk, false};
    const RaggedTensor v{"v", uid::RAGGED_OFFSET_V, c.kvHeads * pitchV, false};
    const RaggedTensor o{"o", uid::RAGGED_OFFSET_O, c.heads * pitchV, true};
    const RaggedTensor dO{"do", uid::RAGGED_OFFSET_DO, c.heads * pitchV, true};
    const RaggedTensor dQ{"dq", uid::RAGGED_OFFSET_DQ, c.heads * pitchQk, true};
    const RaggedTensor dK{"dk", uid::RAGGED_OFFSET_DK, c.kvHeads * pitchQk, false};
    const RaggedTensor dV{"dv", uid::RAGGED_OFFSET_DV, c.kvHeads * pitchV, false};
    const RaggedTensor stats{"stats", uid::RAGGED_OFFSET_STATS, c.heads, true};
    switch(c.ragged)
    {
    case BwdRagged::QUERY_SIDE:
        return {q, o, dO, dQ, stats};
    case BwdRagged::KEY_SIDE:
        return {k, v, dK, dV};
    default:
        return {dQ, dK, dV};
    }
}

inline SdpaBwdSpec specOf(const BwdCase& c)
{
    SdpaBwdSpec spec;
    spec.dtype = c.dtype;
    spec.batch = c.batch;
    spec.heads = c.heads;
    spec.kvHeads = c.kvHeads;
    spec.seqQ = c.seqQ;
    spec.seqKv = c.seqKv;
    spec.headDimQk = c.headDim;
    spec.headDimV = c.valueDim();
    const auto views = viewsOf(c);
    spec = spec.withEdit([=](SdpaBwdGraph& g) {
        g.tensor("q").strides.assign(views.q.strides.begin(), views.q.strides.end());
        g.tensor("k").strides.assign(views.k.strides.begin(), views.k.strides.end());
        g.tensor("v").strides.assign(views.v.strides.begin(), views.v.strides.end());
        g.tensor("o").strides.assign(views.o.strides.begin(), views.o.strides.end());
        g.tensor("do").strides.assign(views.dO.strides.begin(), views.dO.strides.end());
        g.tensor("stats").strides.assign(views.stats.strides.begin(), views.stats.strides.end());
        g.tensor("dq").strides.assign(views.dq.strides.begin(), views.dq.strides.end());
        g.tensor("dk").strides.assign(views.dk.strides.begin(), views.dk.strides.end());
        g.tensor("dv").strides.assign(views.dv.strides.begin(), views.dv.strides.end());
    });
    if(c.valueHeads != 0)
    {
        const auto valueHeads = c.valueHeads;
        spec = spec.withEdit([=](SdpaBwdGraph& g) {
            g.tensor("v").dims[1] = valueHeads;
            g.tensor("dv").dims[1] = valueHeads;
        });
    }
    if(c.scaleForm == BwdScale::VALUE)
    {
        const auto scale = static_cast<float>(c.scale());
        spec = spec.withEdit([=](SdpaBwdGraph& g) { g.attributes.attnScaleValue = scale; });
    }
    else if(c.scaleForm == BwdScale::RUNTIME_TENSOR)
    {
        spec = spec.withEdit([](SdpaBwdGraph& g) { addScaleTensor(g, std::nullopt); });
    }
    if(c.mask == BwdMask::TOP_LEFT)
    {
        spec = spec.withEdit([](SdpaBwdGraph& g) { g.attributes.causalMask = true; });
    }
    else if(c.mask == BwdMask::BOTTOM_RIGHT)
    {
        spec = spec.withEdit([](SdpaBwdGraph& g) { g.attributes.causalMaskBottomRight = true; });
    }
    if(c.windowLeft >= 0 || c.windowRight >= 0)
    {
        const auto left = c.windowLeft;
        const auto right = c.windowRight;
        spec = spec.withEdit([=](SdpaBwdGraph& g) {
            if(left >= 0)
            {
                g.attributes.leftBound = left;
            }
            if(right >= 0)
            {
                g.attributes.rightBound = right;
            }
        });
    }
    if(c.bias)
    {
        const auto overBatch = c.biasOverBatch;
        const auto overHead = c.biasOverHead;
        const auto withDbias = c.dbias;
        const auto biasType = c.biasType;
        const auto biasPitch = c.biasPitch;
        const auto overRows = c.biasOverRows;
        const auto biasStrides = c.biasStrides();
        spec = spec.withEdit([=](SdpaBwdGraph& g) {
            addBroadcastBias(g, overBatch, overHead, withDbias, biasType, biasPitch);
            if(overRows)
            {
                auto& bias = g.tensor("bias");
                bias.dims[2] = 1;
                bias.strides.assign(biasStrides.begin(), biasStrides.end());
            }
        });
    }
    if(c.padded())
    {
        spec = spec.withEdit([](SdpaBwdGraph& g) { addSeqLens(g); });
    }
    if(c.packed)
    {
        spec = spec.withEdit([=](SdpaBwdGraph& g) {
            const std::array<std::pair<const char*, const TensorView*>, 9> operands{
                {{"q", &views.q},
                 {"k", &views.k},
                 {"v", &views.v},
                 {"o", &views.o},
                 {"do", &views.dO},
                 {"dq", &views.dq},
                 {"dk", &views.dk},
                 {"dv", &views.dv},
                 {"stats", &views.stats}}};
            for(const auto& [name, view] : operands)
            {
                addRagged(g, name, view->strides[2]);
            }
        });
    }
    for(const auto& tensor : raggedTensorsOf(c))
    {
        const auto name = std::string(tensor.name);
        const auto multiplier = tensor.multiplier;
        spec = spec.withEdit([=](SdpaBwdGraph& g) { addRagged(g, name, multiplier); });
    }
    if(c.dsink)
    {
        const auto sinkType = c.sinkDtype();
        spec = spec.withEdit([=](SdpaBwdGraph& g) {
            addSink(g, sinkType);
            addDsink(g, sinkType);
        });
    }
    if(c.dropout > 0.0F)
    {
        const auto probability = c.dropout;
        spec = spec.withEdit(
            [=](SdpaBwdGraph& g) { addDropout(g, probability, DataType::INT64, false); });
    }
    return spec;
}

// ---------------------------------------------------------------------------
// Host reference
// ---------------------------------------------------------------------------

/// Deterministic k/32 values for |k| <= 32: exact in every dtype under test, so the reference
/// reads exactly what the device does.
inline std::vector<double> fillValues(size_t count, uint32_t seed)
{
    std::vector<double> values(count);
    uint32_t state = seed;
    for(auto& value : values)
    {
        state = state * 1664525U + 1013904223U;
        value = static_cast<double>(static_cast<int32_t>((state >> 16) % 65U) - 32) / 32.0;
    }
    return values;
}

/// Where score (batch, head, row, column) lives in the Philox stream: a plane per (batch, query
/// head), `ceil(Skv / 4)` blocks per row, with Sq and Skv the graph's declared extents -- a
/// padded or packed graph's included, not a batch's valid lengths.
inline philox_oracle::MaskCoordinates
    maskCoordinates(const BwdCase& c, int64_t batchIndex, int64_t head, int64_t row, int64_t column)
{
    return {batchIndex, head, row, column, c.heads, c.seqQ, c.seqKv};
}

/// Whether the kernels keep score (batch, head, row, column): by the host Philox oracle and the
/// engines' keep threshold, or by the case's keep mask when it has one.
inline bool keeps(const BwdCase& c, int64_t batchIndex, int64_t head, int64_t row, int64_t column)
{
    if(c.dropout <= 0.0F)
    {
        return true;
    }
    if(!c.keepMask.empty())
    {
        return c.keepMask[static_cast<size_t>(
                   ((batchIndex * c.heads + head) * c.seqQ + row) * c.seqKv + column)]
               == 1.0F;
    }
    return philox_oracle::keeps(static_cast<uint64_t>(c.seed),
                                static_cast<uint64_t>(c.offset),
                                maskCoordinates(c, batchIndex, head, row, column),
                                flydsl_sdpa::dropoutThreshold(c.dropout));
}

inline double dropoutScale(const BwdCase& c)
{
    return c.dropout > 0.0F ? static_cast<double>(flydsl_sdpa::dropoutScale(c.dropout)) : 1.0;
}

/// Every operand the reference and the device share, as the device will read it, in dense
/// logical (B, H, S, D) order.
struct Inputs
{
    std::vector<double> q;
    std::vector<double> k;
    std::vector<double> v;
    std::vector<double> dO;
    std::vector<double> bias;
    /// One value per query head; empty without a sink.
    std::vector<double> sink;
};

inline size_t
    at(int64_t b, int64_t h, int64_t s, int64_t e, int64_t heads, int64_t seq, int64_t width)
{
    return static_cast<size_t>(((b * heads + h) * seq + s) * width + e);
}

/// Index of a score's bias in the dense (Bb, Hb, Sq, Skv) bias, whose broadcast axes have
/// extent 1.
inline size_t biasAt(const BwdCase& c, int64_t b, int64_t h, int64_t s, int64_t e)
{
    return at(c.biasOverBatch ? 0 : b,
              c.biasOverHead ? 0 : h,
              c.biasOverRows ? 0 : s,
              e,
              c.biasHeads(),
              c.biasRows(),
              c.seqKv);
}

/// Whether query row @p row may see key @p column.
inline bool visible(const BwdCase& c, int64_t batchIndex, int64_t row, int64_t column)
{
    if(column >= c.validKv(batchIndex))
    {
        return false;
    }
    const int64_t left = c.windowLeft;
    int64_t right = c.windowRight;
    if(c.mask != BwdMask::NONE && right < 0)
    {
        right = 0;
    }
    const int64_t diagonal
        = row
          + (c.mask == BwdMask::BOTTOM_RIGHT ? c.validKv(batchIndex) - c.validQ(batchIndex) : 0);
    if(left >= 0 && column <= diagonal - left)
    {
        return false;
    }
    return right < 0 || column <= diagonal + right;
}

/// Whether no query row of batch @p batchIndex sees key @p column.
inline bool keyRemoved(const BwdCase& c, int64_t batchIndex, int64_t column)
{
    for(int64_t row = 0; row < c.validQ(batchIndex); ++row)
    {
        if(visible(c, batchIndex, row, column))
        {
            return false;
        }
    }
    return true;
}

/// Score of one (row, key) pair: the scaled dot product plus the bias; -inf where the bias is.
inline double scoreOf(const BwdCase& c,
                      const Inputs& in,
                      int64_t batchIndex,
                      int64_t head,
                      int64_t row,
                      int64_t column)
{
    const int64_t kvHead = head / (c.heads / c.kvHeads);
    double dot = 0.0;
    for(int64_t e = 0; e < c.headDim; ++e)
    {
        dot += in.q[at(batchIndex, head, row, e, c.heads, c.seqQ, c.headDim)]
               * in.k[at(batchIndex, kvHead, column, e, c.kvHeads, c.seqKv, c.headDim)];
    }
    double score = c.scale() * dot;
    if(c.bias)
    {
        score += in.bias[biasAt(c, batchIndex, head, row, column)];
    }
    return score;
}

/// What the forward pass hands the backward: its output and the log-sum-exp of each row.
struct Forward
{
    std::vector<double> o;
    std::vector<float> lse;
};

// A non-power-of-two period keeps adjacent GPU tiles from seeing identical keys.
inline constexpr int64_t KEY_PERIOD = 7;

inline bool hasSparseDo(int64_t row, int64_t seq)
{
    return row == 0 || row == 31 || row == seq / 2 - 1 || row == seq / 2 || row == seq - 1;
}

// Evaluate one score and value per key class and weight it by that class's
// multiplicity in the visible prefix. This computes the saved O and LSE even
// at rows with zero dO, without enumerating the full score matrix.
inline void periodicForwardRow(
    const BwdCase& c, const Inputs& in, Forward& out, int64_t b, int64_t h, int64_t row)
{
    const auto diagonal = row + (c.mask == BwdMask::BOTTOM_RIGHT ? c.seqKv - c.seqQ : 0);
    const auto count
        = c.mask == BwdMask::NONE ? c.seqKv : std::clamp(diagonal + 1, int64_t{0}, c.seqKv);
    if(count == 0)
    {
        return;
    }
    std::array<double, KEY_PERIOD> weights{};
    double sum = 0;
    for(int64_t j = 0; j < std::min(count, KEY_PERIOD); ++j)
    {
        auto& weight = weights[static_cast<size_t>(j)];
        const int64_t copyCount = (count - 1 - j) / KEY_PERIOD + 1;
        const auto copies = static_cast<double>(copyCount);
        weight = copies * std::exp(scoreOf(c, in, b, h, row, j));
        sum += weight;
    }
    out.lse[static_cast<size_t>((b * c.heads + h) * c.seqQ + row)]
        = static_cast<float>(std::log(sum));
    const auto dv = c.valueDim();
    const auto v = at(b, c.valueHeadOf(h), 0, 0, c.valueHeadCount(), c.seqKv, dv);
    const auto o = at(b, h, row, 0, c.heads, c.seqQ, dv);
    for(int64_t j = 0; j < std::min(count, KEY_PERIOD); ++j)
    {
        const auto p = weights[static_cast<size_t>(j)] / sum;
        const auto base = v + static_cast<size_t>(j * dv);
        for(int64_t e = 0; e < dv; ++e)
        {
            const auto offset = static_cast<size_t>(e);
            out.o[o + offset] += p * in.v[base + offset];
        }
    }
}

inline Forward forwardOf(const BwdCase& c, const Inputs& in)
{
    const int64_t dv = c.valueDim();
    Forward out;
    out.o.assign(static_cast<size_t>(c.batch * c.heads * c.seqQ * dv), 0.0);
    out.lse.assign(static_cast<size_t>(c.batch * c.heads * c.seqQ),
                   -std::numeric_limits<float>::infinity());
    const double dropScale = dropoutScale(c);
    for(int64_t b = 0; b < c.batch; ++b)
    {
        for(int64_t h = 0; h < c.heads; ++h)
        {
            const int64_t vHead = c.valueHeadOf(h);
            for(int64_t row = 0; row < c.validQ(b); ++row)
            {
                if(c.data == BwdData::PERIODIC_KEYS_SPARSE_DO)
                {
                    periodicForwardRow(c, in, out, b, h, row);
                    continue;
                }
                std::vector<double> scores(static_cast<size_t>(c.seqKv), 0.0);
                double maximum = -std::numeric_limits<double>::infinity();
                for(int64_t j = 0; j < c.seqKv; ++j)
                {
                    if(visible(c, b, row, j))
                    {
                        scores[static_cast<size_t>(j)] = scoreOf(c, in, b, h, row, j);
                        maximum = std::max(maximum, scores[static_cast<size_t>(j)]);
                    }
                }
                const double sinkValue = c.dsink ? in.sink[static_cast<size_t>(h)]
                                                 : -std::numeric_limits<double>::infinity();
                maximum = std::max(maximum, sinkValue);
                if(maximum == -std::numeric_limits<double>::infinity())
                {
                    // No key reaches the row, and there is no sink: O = 0 and LSE = -inf.
                    continue;
                }
                // The sink is one more column of the softmax, with no value row.
                double sum = c.dsink ? std::exp(sinkValue - maximum) : 0.0;
                for(int64_t j = 0; j < c.seqKv; ++j)
                {
                    if(visible(c, b, row, j))
                    {
                        sum += std::exp(scores[static_cast<size_t>(j)] - maximum);
                    }
                }
                const double lse = maximum + std::log(sum);
                out.lse[static_cast<size_t>((b * c.heads + h) * c.seqQ + row)]
                    = static_cast<float>(lse);
                for(int64_t j = 0; j < c.seqKv; ++j)
                {
                    if(!visible(c, b, row, j) || !keeps(c, b, h, row, j))
                    {
                        continue;
                    }
                    const double weight
                        = std::exp(scores[static_cast<size_t>(j)] - lse) * dropScale;
                    for(int64_t e = 0; e < dv; ++e)
                    {
                        out.o[at(b, h, row, e, c.heads, c.seqQ, dv)]
                            += weight * in.v[at(b, vHead, j, e, c.valueHeadCount(), c.seqKv, dv)];
                    }
                }
            }
        }
    }
    return out;
}

/// The gradients a backward pass produces, each in dense logical (B, H, S, D) order.
struct Gradients
{
    std::vector<double> dq;
    std::vector<double> dk;
    std::vector<double> dv;
    std::vector<double> dbias;
    /// One value per query head; empty without a sink.
    std::vector<double> dsink;
};

/// Whether the reference of a graph in @p dtype on the device named @p gcnArchName flushes fp16
/// denormals: gfx90a's MFMA flushes them, so an fp16 backward pass there sees P and dS below
/// 2^-14 as zero (they approach that for long key sequences). Every other device and dtype is
/// compared with the exact reference.
inline bool usesFlushAwareReference(std::string_view gcnArchName, DataType dtype)
{
    constexpr std::string_view FLUSHING = "gfx90a";
    const bool isFlushing
        = gcnArchName.substr(0, FLUSHING.size()) == FLUSHING
          && (gcnArchName.size() == FLUSHING.size() || gcnArchName[FLUSHING.size()] == ':');
    return isFlushing && dtype == DataType::HALF;
}

/// Narrows @p value to fp16 and zeroes the result when it is a denormal.
inline double flushedToHalf(double value)
{
    constexpr double SMALLEST_NORMAL = 6.103515625e-05; // 2^-14
    const auto narrowed = static_cast<double>(
        static_cast<float>(hipdnn_data_sdk::types::half(static_cast<float>(value))));
    return std::abs(narrowed) < SMALLEST_NORMAL ? 0.0 : narrowed;
}

/// The backward pass in double precision, from the (rounded) output and statistics the
/// device is given. dBias is dS, the gradient of the score before its scale. With
/// @p flushFp16 (``usesFlushAwareReference``), P and dS are narrowed to fp16 with denormals
/// flushed before the dV, dK and dQ products, as the MFMA sees them; dBias is the exact dS.
/// Delta = rowsum(dO * O) is formed from that same stored (rounded) output, as the kernels
/// form it, so no Delta-path rounding term separates this reference from the device and the
/// tolerance carries none.
inline Gradients backwardOf(const BwdCase& c,
                            const Inputs& in,
                            const std::vector<double>& o,
                            const std::vector<float>& lse,
                            bool flushFp16 = false)
{
    const int64_t dv = c.valueDim();
    Gradients grads;
    grads.dq.assign(in.q.size(), 0.0);
    grads.dk.assign(in.k.size(), 0.0);
    grads.dv.assign(in.v.size(), 0.0);
    grads.dbias.assign(in.bias.size(), 0.0);
    grads.dsink.assign(c.dsink ? static_cast<size_t>(c.heads) : 0U, 0.0);
    const double dropScale = dropoutScale(c);
    for(int64_t b = 0; b < c.batch; ++b)
    {
        for(int64_t h = 0; h < c.heads; ++h)
        {
            const int64_t kvHead = h / (c.heads / c.kvHeads);
            const int64_t vHead = c.valueHeadOf(h);
            for(int64_t row = 0; row < c.validQ(b); ++row)
            {
                if(c.data == BwdData::PERIODIC_KEYS_SPARSE_DO && !hasSparseDo(row, c.seqQ))
                {
                    continue; // dO is exactly zero, so this row contributes nothing.
                }
                const auto rowLse = static_cast<double>(
                    lse[static_cast<size_t>((b * c.heads + h) * c.seqQ + row)]);
                if(rowLse == -std::numeric_limits<double>::infinity())
                {
                    // A row no key reaches contributes nothing.
                    continue;
                }
                double delta = 0.0;
                for(int64_t e = 0; e < dv; ++e)
                {
                    const auto index = at(b, h, row, e, c.heads, c.seqQ, dv);
                    delta += in.dO[index] * o[index];
                }
                if(c.dsink)
                {
                    // The sink column has no value row: dS_sink = -P_sink * rowsum(dO * O).
                    grads.dsink[static_cast<size_t>(h)]
                        -= std::exp(in.sink[static_cast<size_t>(h)] - rowLse) * delta;
                }
                for(int64_t j = 0; j < c.seqKv; ++j)
                {
                    if(!visible(c, b, row, j))
                    {
                        continue;
                    }
                    const double score = scoreOf(c, in, b, h, row, j);
                    if(score == -std::numeric_limits<double>::infinity())
                    {
                        continue;
                    }
                    const double p = std::exp(score - rowLse);
                    double dp = 0.0;
                    for(int64_t e = 0; e < dv; ++e)
                    {
                        dp += in.dO[at(b, h, row, e, c.heads, c.seqQ, dv)]
                              * in.v[at(b, vHead, j, e, c.valueHeadCount(), c.seqKv, dv)];
                    }
                    const bool kept = keeps(c, b, h, row, j);
                    const double dsExact = p * ((kept ? dp * dropScale : 0.0) - delta);
                    const double ds = flushFp16 ? flushedToHalf(dsExact) : dsExact;
                    const double pDropped = kept ? p * dropScale : 0.0;
                    const double pOperand = flushFp16 ? flushedToHalf(pDropped) : pDropped;
                    for(int64_t e = 0; e < c.headDim; ++e)
                    {
                        const auto qIndex = at(b, h, row, e, c.heads, c.seqQ, c.headDim);
                        const auto kIndex = at(b, kvHead, j, e, c.kvHeads, c.seqKv, c.headDim);
                        grads.dq[qIndex] += c.scale() * ds * in.k[kIndex];
                        grads.dk[kIndex] += c.scale() * ds * in.q[qIndex];
                    }
                    for(int64_t e = 0; e < dv; ++e)
                    {
                        grads.dv[at(b, vHead, j, e, c.valueHeadCount(), c.seqKv, dv)]
                            += pOperand * in.dO[at(b, h, row, e, c.heads, c.seqQ, dv)];
                    }
                    if(c.bias)
                    {
                        // A broadcast axis sums the scores it repeats over.
                        grads.dbias[biasAt(c, b, h, row, j)] += dsExact;
                    }
                }
            }
        }
    }
    return grads;
}

/// The bias's values: k/32 noise, then what @p c's fill overwrites with a mask value. The
/// masked values are written in the bias's dtype, so @p lowest is that dtype's lowest finite
/// value.
inline std::vector<double> biasValues(const BwdCase& c, double lowest)
{
    auto values = fillValues(c.biasElements(), 5U);
    if(c.biasFill == BwdBiasFill::VALUES)
    {
        return values;
    }
    if(c.biasFill == BwdBiasFill::CONSTANT)
    {
        return std::vector<double>(values.size(), c.biasValue);
    }
    const double infinity = std::numeric_limits<double>::infinity();
    for(int64_t b = 0; b < c.biasBatch(); ++b)
    {
        for(int64_t h = 0; h < c.biasHeads(); ++h)
        {
            for(int64_t row = 0; row < c.biasRows(); ++row)
            {
                for(int64_t column = 0; column < c.seqKv; ++column)
                {
                    auto& value
                        = values[at(b, h, row, column, c.biasHeads(), c.biasRows(), c.seqKv)];
                    switch(c.biasFill)
                    {
                    case BwdBiasFill::LOWEST_ROWS:
                        value = row % 3 == 0 ? lowest : value;
                        break;
                    case BwdBiasFill::NEG_INF_ROWS:
                        value = row % 3 == 0 ? -infinity : value;
                        break;
                    default:
                        value = column < c.biasLeadingKeys ? -infinity : value;
                        break;
                    }
                }
            }
        }
    }
    return values;
}

// ---------------------------------------------------------------------------
// Device data
// ---------------------------------------------------------------------------

/// Copies @p bytes from host @p source to device @p destination; a failed copy fails the test.
inline void uploadBytes(void* destination, const void* source, size_t bytes)
{
    ASSERT_EQ(hipSuccess, hipMemcpy(destination, source, bytes, hipMemcpyHostToDevice));
}

/// Copies @p bytes from device @p source to host @p destination; a failed copy fails the test.
inline void downloadBytes(void* destination, const void* source, size_t bytes)
{
    EXPECT_EQ(hipSuccess, hipMemcpy(destination, source, bytes, hipMemcpyDeviceToHost));
}

/// Sets @p bytes of device memory at @p destination to @p byte; a failure fails the test.
inline void fillBytes(void* destination, unsigned char byte, size_t bytes)
{
    ASSERT_EQ(hipSuccess, hipMemset(destination, byte, bytes));
}

/// Device memory freed on every exit, including a failed ASSERT part-way through a case.
class DeviceBuffer
{
public:
    explicit DeviceBuffer(size_t bytes)
        : _bytes(bytes)
    {
        EXPECT_EQ(hipSuccess, hipMalloc(&_ptr, bytes));
    }

    ~DeviceBuffer()
    {
        static_cast<void>(hipFree(_ptr));
    }

    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    DeviceBuffer(DeviceBuffer&&) = delete;
    DeviceBuffer& operator=(DeviceBuffer&&) = delete;

    void* get() const
    {
        return _ptr;
    }

    size_t bytes() const
    {
        return _bytes;
    }

    template <typename T>
    void upload(const std::vector<T>& values)
    {
        ASSERT_EQ(values.size() * sizeof(T), _bytes);
        uploadBytes(_ptr, values.data(), _bytes);
    }

    /// Every byte set to @p byte.
    void poison(unsigned char byte = 0xFF)
    {
        fillBytes(_ptr, byte, _bytes);
    }

    template <typename T>
    std::vector<T> download() const
    {
        std::vector<T> values(_bytes / sizeof(T));
        downloadBytes(values.data(), _ptr, _bytes);
        return values;
    }

private:
    void* _ptr = nullptr;
    size_t _bytes;
};

template <typename T>
std::vector<T> roundedTo(const std::vector<double>& values)
{
    std::vector<T> rounded(values.size());
    std::transform(values.begin(), values.end(), rounded.begin(), [](double value) {
        return T(static_cast<float>(value));
    });
    return rounded;
}

template <typename T>
std::vector<double> widened(const std::vector<T>& values)
{
    std::vector<double> wide(values.size());
    std::transform(values.begin(), values.end(), wide.begin(), [](const T& value) {
        return static_cast<double>(static_cast<float>(value));
    });
    return wide;
}

/// Writes the dense logical tensor @p dense, rounded to @p T, into @p buffer through @p view.
/// The elements the view does not address keep their value, and a packed view has no rows past
/// a batch's length to write.
template <typename T>
void scatter(std::vector<T>& buffer, const std::vector<double>& dense, const TensorView& view)
{
    size_t next = 0;
    for(int64_t b = 0; b < view.dims[0]; ++b)
    {
        for(int64_t h = 0; h < view.dims[1]; ++h)
        {
            for(int64_t s = 0; s < view.dims[2]; ++s)
            {
                for(int64_t e = 0; e < view.dims[3]; ++e)
                {
                    const auto value = dense[next++];
                    if(s >= view.rowsOf(b))
                    {
                        continue;
                    }
                    const auto index = view.offset + view.startOf(b) + h * view.strides[1]
                                       + s * view.strides[2] + e * view.strides[3];
                    buffer[static_cast<size_t>(index)] = T(static_cast<float>(value));
                }
            }
        }
    }
}

/// Writes @p fill into the elements of each row of @p view that lie between its head dim
/// (dims[3]) and @p pitch, the row pitch scatter left at zero.
template <typename T>
void fillRowPadding(std::vector<T>& buffer, const TensorView& view, int64_t pitch, float fill)
{
    for(int64_t b = 0; b < view.dims[0]; ++b)
    {
        for(int64_t h = 0; h < view.dims[1]; ++h)
        {
            for(int64_t s = 0; s < view.rowsOf(b); ++s)
            {
                for(int64_t e = view.dims[3]; e < pitch; ++e)
                {
                    const auto index = view.offset + view.startOf(b) + h * view.strides[1]
                                       + s * view.strides[2] + e * view.strides[3];
                    buffer[static_cast<size_t>(index)] = T(fill);
                }
            }
        }
    }
}

/// The inverse of scatter: the dense logical tensor @p view addresses in @p buffer, widened (zero
/// at the rows a packed view lacks).
template <typename T>
std::vector<double> gather(const std::vector<T>& buffer, const TensorView& view)
{
    std::vector<double> dense;
    dense.reserve(static_cast<size_t>(view.dims[0] * view.dims[1] * view.dims[2] * view.dims[3]));
    for(int64_t b = 0; b < view.dims[0]; ++b)
    {
        for(int64_t h = 0; h < view.dims[1]; ++h)
        {
            for(int64_t s = 0; s < view.dims[2]; ++s)
            {
                for(int64_t e = 0; e < view.dims[3]; ++e)
                {
                    if(s >= view.rowsOf(b))
                    {
                        // A packed view has no such row: it reads as zero.
                        dense.push_back(0.0);
                        continue;
                    }
                    const auto index = view.offset + view.startOf(b) + h * view.strides[1]
                                       + s * view.strides[2] + e * view.strides[3];
                    dense.push_back(static_cast<double>(
                        static_cast<float>(buffer[static_cast<size_t>(index)])));
                }
            }
        }
    }
    return dense;
}

/// The bias's dense (Bb, Hb, Sq, Skv) values rounded to @p B, its own dtype: Q's, or FLOAT beside
/// a 16-bit Q. The masked values are the lowest finite value of the bias's dtype, not Q's.
template <typename B>
std::vector<double> biasInputsOf(const BwdCase& c)
{
    auto lowest = static_cast<double>(std::numeric_limits<float>::lowest());
    if(c.biasDtype() == DataType::HALF)
    {
        lowest = -65504.0;
    }
    else if(c.biasDtype() == DataType::BFLOAT16)
    {
        lowest = -3.3895313892515355e38;
    }
    return widened(roundedTo<B>(biasValues(c, lowest)));
}

/// The bias's host buffer: @p dense scattered through the bias's row pitch, the elements
/// between rows zero.
template <typename B>
std::vector<B> stagedBias(const BwdCase& c, const std::vector<double>& dense)
{
    const auto view = biasViewOf(c);
    std::vector<B> host(view.extent(), B(0.0F));
    scatter(host, dense, view);
    return host;
}

/// Relative tolerance of a gradient in @p dtype, against the largest reference element.
inline double toleranceOf(DataType dtype)
{
    switch(dtype)
    {
    case DataType::FLOAT:
        return 4e-3;
    case DataType::HALF:
        return 2e-2;
    default:
        return 4e-2;
    }
}

/// The element of a gradient that misses its bound by the most.
struct GradientMiss
{
    size_t index = 0;
    double error = 0.0;
    /// The tolerance times the largest in-scope reference element of the element's row, which is
    /// the whole tensor when no row width is given.
    double bound = 0.0;
    /// That largest element.
    double scale = 0.0;
};

/// The in-scope element of @p got that misses @p relativeTolerance times the largest in-scope
/// reference element by the most, or nullopt when every one is within it. The largest element is
/// taken over the whole tensor, or over each run of @p rowWidth consecutive elements when it is
/// not 0, so an ordinary row is held to its own scale. An unwritten (NaN) or infinite element
/// is a miss, and so is any error in a row whose reference is all zero.
inline std::optional<GradientMiss> worstGradientMiss(const std::vector<double>& got,
                                                     const std::vector<double>& expected,
                                                     const std::vector<bool>& inScope,
                                                     double relativeTolerance,
                                                     size_t rowWidth = 0)
{
    const size_t width = rowWidth == 0 ? expected.size() : rowWidth;
    std::optional<GradientMiss> worst;
    double worstExcess = 0.0;
    for(size_t begin = 0; begin < expected.size(); begin += width)
    {
        const size_t end = std::min(begin + width, expected.size());
        double largest = 0.0;
        for(size_t i = begin; i < end; ++i)
        {
            largest = inScope[i] ? std::max(largest, std::abs(expected[i])) : largest;
        }
        const double bound = relativeTolerance * largest;
        for(size_t i = begin; i < end; ++i)
        {
            if(!inScope[i])
            {
                continue;
            }
            const double error = std::isfinite(got[i]) ? std::abs(got[i] - expected[i])
                                                       : std::numeric_limits<double>::infinity();
            if(error > bound && (!worst.has_value() || error - bound > worstExcess))
            {
                worstExcess = error - bound;
                worst = GradientMiss{i, error, bound, largest};
            }
        }
    }
    return worst;
}

/// @p inScope narrowed to the elements @p expected holds finite.
inline std::vector<bool> finiteInScope(const std::vector<double>& expected,
                                       const std::vector<bool>& inScope)
{
    std::vector<bool> finite(inScope);
    for(size_t i = 0; i < finite.size(); ++i)
    {
        finite[i] = inScope[i] && std::isfinite(expected[i]);
    }
    return finite;
}

/// Every in-scope element of @p got is non-finite exactly where @p expected is, and there is such
/// an element: a kernel that clamps a NaN score away leaves the gradient finite where the
/// reference is NaN.
inline void expectNonFiniteWhereTheReferenceIs(const char* name,
                                               const std::vector<double>& got,
                                               const std::vector<double>& expected,
                                               const std::vector<bool>& inScope)
{
    ASSERT_EQ(got.size(), expected.size());
    size_t nonFinite = 0;
    size_t wrong = 0;
    size_t first = 0;
    for(size_t i = 0; i < expected.size(); ++i)
    {
        if(!inScope[i])
        {
            continue;
        }
        const bool expectedNonFinite = !std::isfinite(expected[i]);
        nonFinite += expectedNonFinite ? 1U : 0U;
        if(std::isfinite(got[i]) == expectedNonFinite && wrong++ == 0)
        {
            first = i;
        }
    }
    EXPECT_GT(nonFinite, 0U) << name
                             << ": the reference is finite everywhere, the case checks nothing";
    EXPECT_EQ(wrong, 0U) << name << ": " << wrong
                         << " element(s) are non-finite where the reference is finite or finite "
                            "where it is NaN, the first at "
                         << first << " (got " << got[first] << ", expected " << expected[first]
                         << ")";
}

/// Compares @p got with @p expected over the elements @p inScope names, against
/// worstGradientMiss()'s bound; an unwritten (NaN) element is a miss.
inline void expectGradient(const char* name,
                           const std::vector<double>& got,
                           const std::vector<double>& expected,
                           const std::vector<bool>& inScope,
                           double relativeTolerance,
                           size_t rowWidth = 0)
{
    ASSERT_EQ(got.size(), expected.size());
    double largest = 0.0;
    for(size_t i = 0; i < expected.size(); ++i)
    {
        largest = inScope[i] ? std::max(largest, std::abs(expected[i])) : largest;
    }
    ASSERT_GT(largest, 0.0) << name << ": the reference is all zero, the case checks nothing";
    const auto miss = worstGradientMiss(got, expected, inScope, relativeTolerance, rowWidth);
    EXPECT_FALSE(miss.has_value())
        << name << ": worst error " << miss->error << " at element " << miss->index << " (got "
        << got[miss->index] << ", expected " << expected[miss->index] << "), against a bound of "
        << miss->bound << " (" << relativeTolerance << " of the largest element " << miss->scale
        << (rowWidth == 0 ? ")" : " of its row of " + std::to_string(rowWidth) + ")");
}

/// Every element of a gradient the reference makes exactly zero is zero, and so not NaN.
inline void expectAllZero(const char* name, const std::vector<double>& got)
{
    const auto bad = std::find_if(got.begin(), got.end(), [](double v) { return v != 0.0; });
    EXPECT_TRUE(bad == got.end()) << name << ": element " << (bad - got.begin()) << " is " << *bad
                                  << ", expected 0";
}

/// The index of the first element of @p launch whose bits differ from @p first's, or nullopt when
/// the two are identical. Bits, not values: a NaN equals the same NaN and differs from a number,
/// and -0 differs from +0, so an element a later launch left at its poison or wrote differently
/// is a mismatch. A length difference is a mismatch at the shorter one's end.
template <typename V>
std::optional<size_t> firstBitwiseMismatch(const std::vector<V>& first,
                                           const std::vector<V>& launch)
{
    const size_t common = std::min(first.size(), launch.size());
    for(size_t i = 0; i < common; ++i)
    {
        std::array<unsigned char, sizeof(V)> firstBytes{};
        std::array<unsigned char, sizeof(V)> launchBytes{};
        std::memcpy(firstBytes.data(), &first[i], sizeof(V));
        std::memcpy(launchBytes.data(), &launch[i], sizeof(V));
        if(firstBytes != launchBytes)
        {
            return i;
        }
    }
    return first.size() == launch.size() ? std::nullopt : std::optional<size_t>(common);
}

/// dQ (B, Hq, Sq, Dqk) is exactly zero in every row of @p c that no key reaches, and @p c has such a row.
inline void expectKeylessDqRowsAreZero(const BwdCase& c, const std::vector<double>& dq)
{
    int64_t keylessRows = 0;
    int64_t nonZero = 0;
    for(int64_t b = 0; b < c.batch; ++b)
    {
        for(int64_t row = 0; row < c.validQ(b); ++row)
        {
            bool reached = false;
            for(int64_t j = 0; j < c.seqKv && !reached; ++j)
            {
                reached = visible(c, b, row, j);
            }
            if(reached)
            {
                continue;
            }
            keylessRows += c.heads;
            for(int64_t h = 0; h < c.heads; ++h)
            {
                for(int64_t e = 0; e < c.headDim; ++e)
                {
                    nonZero += dq[at(b, h, row, e, c.heads, c.seqQ, c.headDim)] != 0.0 ? 1 : 0;
                }
            }
        }
    }
    EXPECT_GT(keylessRows, 0) << "the case has no row that no key reaches";
    EXPECT_EQ(nonZero, 0) << "dQ is not exactly zero in " << nonZero << " element(s) of the "
                          << keylessRows << " (batch, head, row) triples no key reaches";
}

/// Every element of a gradient outside @p inScope (the rows past a padded batch's valid
/// lengths) is exactly zero, and there is such an element. An unwritten (NaN) element is not
/// zero.
inline void expectTailRowsAreZero(const char* name,
                                  const std::vector<double>& got,
                                  const std::vector<bool>& inScope)
{
    size_t tail = 0;
    size_t nonZero = 0;
    size_t first = 0;
    for(size_t i = 0; i < got.size(); ++i)
    {
        if(inScope[i])
        {
            continue;
        }
        ++tail;
        if(got[i] != 0.0 && nonZero++ == 0)
        {
            first = i;
        }
    }
    EXPECT_GT(tail, 0U) << name << ": the case has no element past a valid length";
    EXPECT_EQ(nonZero, 0U) << name << ": " << nonZero << " of " << tail
                           << " tail element(s) are not zero, the first at " << first << " (got "
                           << got[first] << ")";
}

/// Which elements of a (B, H, S, D) tensor lie inside each batch's valid length.
inline std::vector<bool> scopeOf(const BwdCase& c, bool queryAxis, int64_t heads, int64_t width)
{
    const int64_t seq = queryAxis ? c.seqQ : c.seqKv;
    std::vector<bool> scope(static_cast<size_t>(c.batch * heads * seq * width), false);
    for(int64_t b = 0; b < c.batch; ++b)
    {
        const int64_t valid = queryAxis ? c.validQ(b) : c.validKv(b);
        for(int64_t h = 0; h < heads; ++h)
        {
            for(int64_t s = 0; s < valid; ++s)
            {
                for(int64_t e = 0; e < width; ++e)
                {
                    scope[at(b, h, s, e, heads, seq, width)] = true;
                }
            }
        }
    }
    return scope;
}

// ---------------------------------------------------------------------------
// Engine runs
// ---------------------------------------------------------------------------

inline hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper
    wrap(const flatbuffers::FlatBufferBuilder& builder)
{
    return hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(builder.GetBufferPointer(),
                                                                      builder.GetSize());
}

inline int64_t idOf(std::string_view engine)
{
    return hipdnn_data_sdk::utilities::engineNameToId(engine);
}

inline void stubEngineId(hipdnn_test_sdk::utilities::MockEngineConfig& config, int64_t engineId)
{
    EXPECT_CALL(config, isValid()).WillRepeatedly(::testing::Return(false));
    EXPECT_CALL(config, engineId()).WillRepeatedly(::testing::Return(engineId));
}

/// An engine configuration that sets integer and word knobs.
class KnobConfig
{
public:
    using Value = std::variant<int64_t, std::string>;
    using Settings = std::vector<std::pair<std::string, Value>>;

    KnobConfig(int64_t engineId, const Settings& settings)
        : _wrapper(build(_builder, engineId, settings))
    {
    }

    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IEngineConfig& get() const
    {
        return _wrapper;
    }

private:
    static hipdnn_flatbuffers_sdk::flatbuffer_utilities::EngineConfigWrapper
        build(flatbuffers::FlatBufferBuilder& builder, int64_t engineId, const Settings& settings)
    {
        using namespace hipdnn_flatbuffers_sdk::data_objects;
        std::vector<flatbuffers::Offset<KnobSetting>> knobs;
        knobs.reserve(settings.size());
        for(const auto& [name, value] : settings)
        {
            if(const auto* number = std::get_if<int64_t>(&value))
            {
                knobs.push_back(CreateKnobSettingDirect(builder,
                                                        name.c_str(),
                                                        KnobValue::IntValue,
                                                        CreateIntValue(builder, *number).Union()));
            }
            else
            {
                knobs.push_back(CreateKnobSettingDirect(
                    builder,
                    name.c_str(),
                    KnobValue::StringValue,
                    CreateStringValueDirect(builder, std::get<std::string>(value).c_str())
                        .Union()));
            }
        }
        builder.Finish(CreateEngineConfig(builder, engineId, builder.CreateVector(knobs)));
        return hipdnn_flatbuffers_sdk::flatbuffer_utilities::EngineConfigWrapper(
            builder.GetBufferPointer(), builder.GetSize());
    }

    flatbuffers::FlatBufferBuilder _builder;
    hipdnn_flatbuffers_sdk::flatbuffer_utilities::EngineConfigWrapper _wrapper;
};

/// One staged object of one slot of the split engine, and what selects it.
struct ObjectPin
{
    /// The slot the object belongs to: prep, dkdv or dq.
    std::string slot;
    std::string kernelName;
    /// The kernel's descriptor id, as a candidate's composite id spells it.
    std::string kernelId;
    /// `<slot>.<knob>` settings that narrow the slot to the object and its look-alikes: its
    /// integer-valued enrolled knobs.
    KnobConfig::Settings narrowing;
    /// The digest of the dBias reduce companion the object launches; empty for none.
    std::string reduceDigest;
    /// The launches, besides the stage's own kernel, the object's plan must carry as sources: a
    /// `u2` dkdv object also launches its dV-only partner (`dvonly`), a `u2` dq object its V-head
    /// tail zero (`tailzero`).
    std::vector<std::string> sources;
};

/// A slot's value of a candidate composite id (`prep=<id>|dkdv=<id>|dq=<id>`).
inline std::string slotIdOf(const std::string& compositeId, const std::string& slot)
{
    const auto prefix = slot + "=";
    size_t begin = 0;
    while(begin <= compositeId.size())
    {
        const auto end = std::min(compositeId.find('|', begin), compositeId.size());
        const auto part = compositeId.substr(begin, end - begin);
        if(part.rfind(prefix, 0) == 0)
        {
            return part.substr(prefix.size());
        }
        begin = end + 1;
    }
    return {};
}

/// The knob settings of @p pin's slot that identify its object among the candidates the engine
/// enumerates for @p graph, the way a sweep takes them; empty (and a failure recorded) when
/// the engine enumerates no candidate that launches the object.
template <typename Manager>
KnobConfig::Settings pinnedKnobs(Manager& manager,
                                 Handle& handle,
                                 const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph& graph,
                                 int64_t engineId,
                                 const ObjectPin& pin)
{
    using namespace hipdnn_flatbuffers_sdk::data_objects;
    constexpr uint64_t PAGE = 10000;
    const KnobConfig narrowed(engineId, pin.narrowing);
    uint64_t total = 1;
    for(uint64_t offset = 0; offset < total; offset += PAGE)
    {
        hipdnnPluginConstData_t details{};
        manager.enumerateCandidates(handle, graph, narrowed.get(), offset, PAGE, details);
        const auto* page = GetEngineDetails(details.ptr)->candidate_page();
        total = page->total_count();
        if(page->candidates() == nullptr)
        {
            break;
        }
        for(const auto* candidate : *page->candidates())
        {
            if(slotIdOf(candidate->id()->str(), pin.slot) != pin.kernelId)
            {
                continue;
            }
            KnobConfig::Settings settings;
            for(const auto* setting : *candidate->knob_settings())
            {
                const auto name = setting->knob_id()->str();
                if(name.rfind(pin.slot + ".", 0) == 0)
                {
                    if(const auto* number = setting->value_as_IntValue())
                    {
                        settings.emplace_back(name, number->value());
                    }
                    else if(const auto* word = setting->value_as_StringValue())
                    {
                        settings.emplace_back(name, word->value()->str());
                    }
                }
            }
            return settings;
        }
    }
    ADD_FAILURE() << "the engine enumerates no candidate that launches " << pin.kernelName << " ("
                  << pin.kernelId << ") for the graph; " << total
                  << " candidates match the narrowing of its integer knobs";
    return {};
}

/// The object the plan's @p slot stage launches, or nullptr (with a gtest failure) if missing.
inline const hipdnn_plugin_sdk::ingestor::KernelDefinition* stageKernelOf(const Context& context,
                                                                          const std::string& slot)
{
    const auto* program = dynamic_cast<const hipdnn_plugin_sdk::ingestor::SlotProgramPlan<Handle>*>(
        &context.plan());
    if(program == nullptr)
    {
        ADD_FAILURE() << "the plan is not a slot program";
        return nullptr;
    }
    for(const auto& stage : program->stages())
    {
        if(stage.slot == slot)
        {
            return &stage.plan->kernel();
        }
    }
    ADD_FAILURE() << "the plan has no " << slot << " stage";
    return nullptr;
}

/// Checks that the plan built for @p pin's engine launches the pinned object in its slot.
inline void expectPlanLaunches(const Context& context, const ObjectPin& pin)
{
    const auto* launchedPtr = stageKernelOf(context, pin.slot);
    ASSERT_NE(launchedPtr, nullptr);
    const auto& launched = *launchedPtr;
    EXPECT_EQ(launched.name, pin.kernelName)
        << "the plan launches another " << pin.slot << " object than the pinned one";
    for(const auto& source : pin.sources)
    {
        EXPECT_NE(launched.sources.find(source), launched.sources.end())
            << launched.name << " launches no " << source;
    }
    if(!pin.reduceDigest.empty())
    {
        const auto companion = launched.sources.find("dbias_reduce");
        ASSERT_NE(companion, launched.sources.end())
            << launched.name << " launches no dBias reduce";
        EXPECT_EQ(companion->second.sha256, pin.reduceDigest);
    }
}

/// The deterministic inputs of @p c, rounded to the graph's dtype @p T (the bias to @p B): Q, K,
/// V and dO from fixed seeds, or the constant zero-score data, the bias, and a padded graph's
/// dO zeroed past its lengths.
template <typename T, typename B = T>
Inputs makeBwdInputs(const BwdCase& c)
{
    const int64_t dqk = c.headDim;
    const int64_t dv = c.valueDim();
    Inputs in;
    const auto qCount = static_cast<size_t>(c.batch * c.heads * c.seqQ * dqk);
    const auto kCount = static_cast<size_t>(c.batch * c.kvHeads * c.seqKv * dqk);
    const auto vCount = static_cast<size_t>(c.batch * c.valueHeadCount() * c.seqKv * dv);
    const auto oCount = static_cast<size_t>(c.batch * c.heads * c.seqQ * dv);
    in.q = widened(roundedTo<T>(fillValues(qCount, 1U)));
    in.k = widened(roundedTo<T>(fillValues(kCount, 2U)));
    in.v = widened(roundedTo<T>(fillValues(vCount, 3U)));
    in.dO = widened(roundedTo<T>(fillValues(oCount, 4U)));
    if(c.data == BwdData::ZERO_SCORES)
    {
        std::fill(in.q.begin(), in.q.end(), 0.0);
        std::fill(in.k.begin(), in.k.end(), 0.0);
        std::fill(in.v.begin(), in.v.end(), 1.0);
        std::fill(in.dO.begin(), in.dO.end(), 1.0);
    }
    else if(c.data == BwdData::PERIODIC_KEYS_SPARSE_DO)
    {
        EXPECT_TRUE(!c.bias && !c.dsink && !c.padded() && !c.packed && c.dropout == 0
                    && c.poison == BwdPoison::NONE && c.windowLeft < 0 && c.windowRight < 0);
        const auto repeatKeys = [&](std::vector<double>& values, int64_t heads, int64_t width) {
            for(int64_t b = 0; b < c.batch; ++b)
            {
                for(int64_t h = 0; h < heads; ++h)
                {
                    const auto base = at(b, h, 0, 0, heads, c.seqKv, width);
                    for(int64_t j = KEY_PERIOD; j < c.seqKv; ++j)
                    {
                        std::copy_n(values.data() + base + j % KEY_PERIOD * width,
                                    width,
                                    values.data() + base + j * width);
                    }
                }
            }
        };
        repeatKeys(in.k, c.kvHeads, dqk);
        repeatKeys(in.v, c.valueHeadCount(), dv);
        for(int64_t bh = 0; bh < c.batch * c.heads; ++bh)
        {
            for(int64_t row = 0; row < c.seqQ; ++row)
            {
                if(!hasSparseDo(row, c.seqQ))
                {
                    std::fill_n(in.dO.data() + (bh * c.seqQ + row) * dv, dv, 0.0);
                }
            }
        }
    }
    if(c.bias)
    {
        in.bias = biasInputsOf<B>(c);
    }
    if(c.dsink)
    {
        // [0, 4] in steps of 1/16: exact in f16, bf16 and fp32, and a real share of every softmax row.
        auto raw = fillValues(static_cast<size_t>(c.heads), 6U);
        for(auto& value : raw)
        {
            value = 2.0 + 2.0 * value;
        }
        in.sink = c.sinkDtype() == DataType::FLOAT ? raw : widened(roundedTo<T>(raw));
    }
    // A padded graph's rows past its lengths carry no data: the gradient's input is zero
    // there, as a packed batch's padding is.
    if(c.padded())
    {
        const auto scope = scopeOf(c, true, c.heads, dv);
        for(size_t i = 0; i < in.dO.size(); ++i)
        {
            in.dO[i] = scope[i] ? in.dO[i] : 0.0;
        }
    }
    return in;
}

/// The log-sum-exp @p lse (dense, in (batch, head, row) order) laid out through @p view's own
/// strides, in a zero-filled buffer of @p elements; rows past a packed batch's length stay zero.
inline std::vector<float>
    statsHostOf(const TensorView& view, const std::vector<float>& lse, size_t elements)
{
    std::vector<float> statsHost(elements, 0.0F);
    size_t next = 0;
    for(int64_t b = 0; b < view.dims[0]; ++b)
    {
        for(int64_t h = 0; h < view.dims[1]; ++h)
        {
            for(int64_t s = 0; s < view.dims[2]; ++s)
            {
                const auto value = lse[next++];
                if(s < view.rowsOf(b))
                {
                    statsHost[static_cast<size_t>(view.startOf(b) + h * view.strides[1]
                                                  + s * view.strides[2])]
                        = value;
                }
            }
        }
    }
    return statsHost;
}

/// The nine device buffers every backward graph binds, in the order Q, K, V, O, dO, stats, dQ,
/// dK, dV, each at its view's element offset (elements of @p T) into its group's buffer in
/// @p device.
template <typename T, typename Memory>
std::vector<hipdnnPluginDeviceBuffer_t>
    bufferListOf(const BwdViews& views, const std::vector<std::unique_ptr<Memory>>& device)
{
    const auto pointerOf = [&](const TensorView& view) {
        return static_cast<char*>(device[view.group]->get())
               + static_cast<size_t>(view.offset) * sizeof(T);
    };
    return {{uid::Q, pointerOf(views.q)},
            {uid::K, pointerOf(views.k)},
            {uid::V, pointerOf(views.v)},
            {uid::O, pointerOf(views.o)},
            {uid::DO, pointerOf(views.dO)},
            {uid::STATS, device[views.stats.group]->get()},
            {uid::DQ, pointerOf(views.dq)},
            {uid::DK, pointerOf(views.dk)},
            {uid::DV, pointerOf(views.dv)}};
}

/// The host side of one case's device inputs, in the dtype @p T of Q and @p B of the bias: the
/// inputs and the forward results the backward consumes, rounded to the graph's dtype, and each
/// buffer group's contents laid out through the views of the case. `in` is what the reference
/// reads; the device's K and V hold the case's poison at the keys no row sees.
template <typename T, typename B = T>
struct HostStaging
{
    Inputs in;
    Forward forward;
    std::vector<double> oRounded;
    BwdViews views;
    std::array<size_t, GROUP_COUNT> elements{};
    std::array<std::vector<T>, GROUP_COUNT> data;
    std::vector<float> stats;
    std::vector<B> bias;
};

/// Stages @p c: the deterministic inputs of makeBwdInputs, the case's NaN bias element, the
/// padding of O's rows holding what the case says and the poison in the device's K and V. The
/// elements between a view's rows start as zero.
template <typename T, typename B = T>
HostStaging<T, B> hostStagingOf(const BwdCase& c, Gradients* expected = nullptr)
{
    HostStaging<T, B> host;
    const int64_t dqk = c.headDim;
    const int64_t dv = c.valueDim();
    std::optional<BwdCase> compact;
    if(c.repeatReferenceHeads)
    {
        EXPECT_TRUE(c.kvHeads == c.valueHeadCount() && !c.bias && !c.dsink && !c.padded()
                    && !c.packed && c.dropout == 0 && c.poison == BwdPoison::NONE);
        compact = c;
        compact->batch = std::min<int64_t>(c.batch, 2);
        compact->kvHeads = std::min<int64_t>(c.kvHeads, 2);
        compact->heads = compact->kvHeads * (c.heads / c.kvHeads);
        compact->valueHeads = 0;
    }
    const auto& reference = compact ? *compact : c;
    host.in = makeBwdInputs<T, B>(reference);
    auto& in = host.in;
    host.forward = forwardOf(reference, in);
    host.oRounded = widened(roundedTo<T>(host.forward.o));
    if(c.nanBiasAt.has_value())
    {
        EXPECT_TRUE(c.bias) << "a NaN bias element needs a bias";
        for(int64_t b = 0; b < c.biasBatch() && c.bias; ++b)
        {
            for(int64_t h = 0; h < c.biasHeads(); ++h)
            {
                const int64_t row = c.biasOverRows ? 0 : c.nanBiasAt->first;
                in.bias[biasAt(c, b, h, row, c.nanBiasAt->second)]
                    = std::numeric_limits<double>::quiet_NaN();
            }
        }
    }
    if(expected != nullptr)
    {
        *expected = backwardOf(
            reference,
            in,
            host.oRounded,
            host.forward.lse,
            usesFlushAwareReference(packedArchDeviceProperties().gcnArchName, c.dtype));
    }
    if(compact)
    {
        const auto expand = [&](auto& values, int64_t heads, int64_t referenceHeads) {
            if(reference.batch == c.batch && referenceHeads == heads)
            {
                return;
            }
            const auto headElements
                = values.size() / static_cast<size_t>(reference.batch * referenceHeads);
            if(headElements == 0)
            {
                return;
            }
            std::decay_t<decltype(values)> expanded(static_cast<size_t>(c.batch * heads)
                                                    * headElements);
            for(int64_t b = 0; b < c.batch; ++b)
            {
                for(int64_t h = 0; h < heads; ++h)
                {
                    const auto source = static_cast<size_t>((b % reference.batch) * referenceHeads
                                                            + h % referenceHeads)
                                        * headElements;
                    const auto target = static_cast<size_t>(b * heads + h) * headElements;
                    std::copy_n(values.data() + source, headElements, expanded.data() + target);
                }
            }
            values = std::move(expanded);
        };
        expand(in.q, c.heads, reference.heads);
        expand(in.k, c.kvHeads, reference.kvHeads);
        expand(in.v, c.valueHeadCount(), reference.valueHeadCount());
        expand(in.dO, c.heads, reference.heads);
        expand(host.oRounded, c.heads, reference.heads);
        expand(host.forward.lse, c.heads, reference.heads);
        if(expected != nullptr)
        {
            expand(expected->dq, c.heads, reference.heads);
            expand(expected->dk, c.kvHeads, reference.kvHeads);
            expand(expected->dv, c.valueHeadCount(), reference.valueHeadCount());
        }
    }
    // The reference reads the clean K and V; the device's hold the poison at the keys no row
    // sees.
    std::vector<double> poisonedKeys;
    std::vector<double> poisonedValues;
    if(c.poison != BwdPoison::NONE)
    {
        size_t removed = 0;
        const auto poisonOut = [&](std::vector<double>& values, int64_t heads, int64_t width) {
            for(int64_t b = 0; b < c.batch; ++b)
            {
                for(int64_t h = 0; h < heads; ++h)
                {
                    for(int64_t j = 0; j < c.seqKv; ++j)
                    {
                        if(!keyRemoved(c, b, j))
                        {
                            continue;
                        }
                        for(int64_t d = 0; d < width; ++d)
                        {
                            values[static_cast<size_t>(((b * heads + h) * c.seqKv + j) * width + d)]
                                = static_cast<double>(c.poisonValue);
                            ++removed;
                        }
                    }
                }
            }
        };
        if(c.poison != BwdPoison::V)
        {
            poisonedKeys = in.k;
            poisonOut(poisonedKeys, c.kvHeads, dqk);
        }
        if(c.poison != BwdPoison::K)
        {
            poisonedValues = in.v;
            poisonOut(poisonedValues, c.valueHeadCount(), dv);
        }
        EXPECT_GT(removed, 0U) << "the case has no key that no row sees";
    }

    host.views = viewsOf(c);
    const auto& views = host.views;
    host.elements = views.groupElements();
    const auto oPitch = ceilToVectorOf(c.dtype, c.valueDim());
    if(c.oPadFill != BwdOPadFill::ZERO)
    {
        // O's buffer reaches past its last logical element, to the end of the last row's pitch,
        // so every row's padding exists on the host and on the device.
        const auto& o = views.o;
        const auto lastRow = o.offset + (o.dims[0] - 1) * o.strides[0]
                             + (o.dims[1] - 1) * o.strides[1] + (o.dims[2] - 1) * o.strides[2];
        host.elements[o.group]
            = std::max(host.elements[o.group], static_cast<size_t>(lastRow + oPitch));
    }
    for(size_t group = 0; group < GROUP_COUNT; ++group)
    {
        host.data[group].assign(host.elements[group], T(0.0F));
    }
    scatter(host.data[views.q.group], in.q, views.q);
    scatter(host.data[views.k.group], poisonedKeys.empty() ? in.k : poisonedKeys, views.k);
    scatter(host.data[views.v.group], poisonedValues.empty() ? in.v : poisonedValues, views.v);
    scatter(host.data[views.o.group], host.oRounded, views.o);
    if(c.oPadFill != BwdOPadFill::ZERO)
    {
        fillRowPadding(host.data[views.o.group],
                       views.o,
                       oPitch,
                       c.oPadFill == BwdOPadFill::NAN_VALUE
                           ? std::numeric_limits<float>::quiet_NaN()
                           : std::numeric_limits<float>::infinity());
    }
    scatter(host.data[views.dO.group], in.dO, views.dO);
    host.stats = statsHostOf(views.stats, host.forward.lse, host.elements[views.stats.group]);
    if(c.bias)
    {
        host.bias = stagedBias<B>(c, in.bias);
    }
    return host;
}

/// One device buffer per buffer group of a case's views, indexed by group; a group with no
/// elements holds none.
using DeviceGroups = std::vector<std::unique_ptr<DeviceBuffer>>;

/// A device buffer for every group of @p host, the inputs uploaded and dQ, dK and dV poisoned.
template <typename T, typename B>
DeviceGroups uploadStaging(const HostStaging<T, B>& host)
{
    const auto& views = host.views;
    DeviceGroups device(GROUP_COUNT);
    for(size_t group = 0; group < GROUP_COUNT; ++group)
    {
        const auto bytes
            = host.elements[group] * (group == views.stats.group ? sizeof(float) : sizeof(T));
        if(bytes > 0)
        {
            device[group] = std::make_unique<DeviceBuffer>(bytes);
        }
    }
    device[views.q.group]->upload(host.data[views.q.group]);
    if(views.k.group != views.q.group)
    {
        device[views.k.group]->upload(host.data[views.k.group]);
    }
    if(views.v.group != views.q.group)
    {
        device[views.v.group]->upload(host.data[views.v.group]);
    }
    device[views.o.group]->upload(host.data[views.o.group]);
    device[views.dO.group]->upload(host.data[views.dO.group]);
    device[views.stats.group]->upload(host.stats);
    for(const auto* view : {&views.dq, &views.dk, &views.dv})
    {
        device[view->group]->poison();
    }
    return device;
}

/// Executes @p plan, the plan of the graph of @p c, on deterministic inputs and checks every
/// gradient against the reference; with @p c's repeatLaunches above 1 it then launches again on
/// poisoned outputs and workspace and checks every output is bit-for-bit the first launch's.
template <typename T, typename B = T>
void expectPlanMatchesReference(const BwdCase& c,
                                const hipdnn_plugin_sdk::IPlan<Handle>& plan,
                                const Handle& handle)
{
    ASSERT_TRUE(c.heads % c.kvHeads == 0 && c.heads % c.valueHeadCount() == 0)
        << "the query heads are not a multiple of K's or of V's";
    ASSERT_GE(c.repeatLaunches, 1);

    Gradients expected;
    const auto host = hostStagingOf<T, B>(c, &expected);
    const auto& in = host.in;
    const auto& views = host.views;
    const int64_t dqk = c.headDim;
    const int64_t dv = c.valueDim();
    auto device = uploadStaging(host);
    auto buffers = bufferListOf<T>(views, device);

    const auto biasView = biasViewOf(c);
    const auto& biasHost = host.bias;
    std::unique_ptr<DeviceBuffer> bias;
    std::unique_ptr<DeviceBuffer> dbias;
    if(c.bias)
    {
        bias = std::make_unique<DeviceBuffer>(biasHost.size() * sizeof(B));
        bias->upload(biasHost);
        buffers.push_back({uid::BIAS, bias->get()});
        if(c.dbias)
        {
            dbias = std::make_unique<DeviceBuffer>(biasHost.size() * sizeof(B));
            buffers.push_back({uid::DBIAS, dbias->get()});
        }
    }
    // The sink and dSink are 16-byte aligned (hipMalloc) and at least one vector long.
    std::unique_ptr<DeviceBuffer> sink;
    std::unique_ptr<DeviceBuffer> dsink;
    const auto sinkElements = static_cast<size_t>((c.heads + 7) / 8 * 8);
    if(c.dsink)
    {
        if(c.sinkDtype() == DataType::FLOAT)
        {
            std::vector<float> sinkHost(sinkElements, 0.0F);
            for(size_t h = 0; h < in.sink.size(); ++h)
            {
                sinkHost[h] = static_cast<float>(in.sink[h]);
            }
            sink = std::make_unique<DeviceBuffer>(sinkElements * sizeof(float));
            sink->upload(sinkHost);
            dsink = std::make_unique<DeviceBuffer>(sinkElements * sizeof(float));
        }
        else
        {
            std::vector<T> sinkHost(sinkElements, T(0.0F));
            for(size_t h = 0; h < in.sink.size(); ++h)
            {
                sinkHost[h] = T(static_cast<float>(in.sink[h]));
            }
            sink = std::make_unique<DeviceBuffer>(sinkElements * sizeof(T));
            sink->upload(sinkHost);
            dsink = std::make_unique<DeviceBuffer>(sinkElements * sizeof(T));
        }
        buffers.push_back({uid::SINK, sink->get()});
        buffers.push_back({uid::DSINK, dsink->get()});
    }
    DeviceBuffer lengthsQ(c.lengthsQ.size() * sizeof(int32_t));
    DeviceBuffer lengthsKv(c.lengthsKv.size() * sizeof(int32_t));
    if(c.padded())
    {
        lengthsQ.upload(c.lengthsQ);
        lengthsKv.upload(c.lengthsKv);
        buffers.push_back({uid::SEQ_LEN_Q, lengthsQ.get()});
        buffers.push_back({uid::SEQ_LEN_KV, lengthsKv.get()});
    }
    // A packed graph's offset tables: Q's, O's, dO's, dQ's and the log-sum-exp's count query
    // tokens; K's, V's, dK's and dV's key tokens.
    const auto tableQ = packedTable(c.lengthsQ);
    const auto tableKv = packedTable(c.lengthsKv);
    DeviceBuffer tablesQ(c.packed ? tableQ.size() * sizeof(int32_t) : 0);
    DeviceBuffer tablesKv(c.packed ? tableKv.size() * sizeof(int32_t) : 0);
    if(c.packed)
    {
        tablesQ.upload(tableQ);
        tablesKv.upload(tableKv);
        for(const auto id : {uid::RAGGED_OFFSET_Q,
                             uid::RAGGED_OFFSET_O,
                             uid::RAGGED_OFFSET_DO,
                             uid::RAGGED_OFFSET_DQ,
                             uid::RAGGED_OFFSET_STATS})
        {
            buffers.push_back({id, tablesQ.get()});
        }
        for(const auto id : {uid::RAGGED_OFFSET_K,
                             uid::RAGGED_OFFSET_V,
                             uid::RAGGED_OFFSET_DK,
                             uid::RAGGED_OFFSET_DV})
        {
            buffers.push_back({id, tablesKv.get()});
        }
    }
    DeviceBuffer seed(sizeof(int64_t));
    DeviceBuffer offset(sizeof(int64_t));
    if(c.dropout > 0.0F)
    {
        seed.upload(std::vector<int64_t>{c.seed});
        offset.upload(std::vector<int64_t>{c.offset});
        buffers.push_back({uid::SEED, seed.get()});
        buffers.push_back({uid::OFFSET, offset.get()});
    }
    // A pass-by-value scale is read from host memory at execute.
    float runtimeScale = c.runtimeScale;
    if(c.scaleForm == BwdScale::RUNTIME_TENSOR)
    {
        buffers.push_back({uid::SCALE, &runtimeScale});
    }

    const auto workspaceBytes = plan.getWorkspaceSize(handle);
    if(c.expectedWorkspaceBytes.has_value())
    {
        EXPECT_EQ(workspaceBytes, *c.expectedWorkspaceBytes)
            << "the workspace size the plan reports";
    }
    const GuardedWorkspace workspace(workspaceBytes);
    // Every launch starts from poisoned gradients, dBias, dSink and workspace, so a kernel that leaves
    // an element unwritten, or reads workspace it did not write, fails the case. The poison byte
    // alternates per launch (poisonByteOfLaunch), so a kernel that reads stale memory sees two
    // patterns.
    const auto launchOnPoison = [&](int launchIndex) -> bool {
        const unsigned char poisonByte = poisonByteOfLaunch(launchIndex);
        for(const auto* view : {&views.dq, &views.dk, &views.dv})
        {
            device[view->group]->poison(poisonByte);
        }
        if(dbias)
        {
            dbias->poison(poisonByte);
        }
        if(dsink)
        {
            dsink->poison(poisonByte);
        }
        if(workspaceBytes > 0
           && hipMemset(workspace.get(), poisonByte, workspaceBytes) != hipSuccess)
        {
            ADD_FAILURE() << "could not poison the workspace";
            return false;
        }
        try
        {
            plan.execute(
                handle, buffers.data(), static_cast<uint32_t>(buffers.size()), workspace.get());
        }
        catch(const std::exception& error)
        {
            ADD_FAILURE() << "execute threw: " << error.what();
            return false;
        }
        if(hipDeviceSynchronize() != hipSuccess)
        {
            ADD_FAILURE() << "the launch did not complete";
            return false;
        }
        EXPECT_EQ(workspace.overwrittenGuardBytes(), 0U)
            << "the launch wrote past the " << workspaceBytes << "-byte workspace it reported";
        return true;
    };
    ASSERT_TRUE(launchOnPoison(0));

    const double tolerance = toleranceOf(c.dtype);
    const auto rowOf
        = [&](int64_t width) { return c.perRowTolerance ? static_cast<size_t>(width) : 0; };
    const auto dqHost = device[views.dq.group]->template download<T>();
    const auto dqGot = gather(dqHost, views.dq);
    if(c.data == BwdData::ZERO_SCORES)
    {
        expectAllZero("dQ", dqGot);
    }
    else if(c.nanBiasAt.has_value())
    {
        // dQ's own NaN row is not held: the finite rows are.
        expectGradient("dQ",
                       dqGot,
                       expected.dq,
                       finiteInScope(expected.dq, scopeOf(c, true, c.heads, dqk)),
                       tolerance,
                       rowOf(dqk));
    }
    else
    {
        expectGradient(
            "dQ", dqGot, expected.dq, scopeOf(c, true, c.heads, dqk), tolerance, rowOf(dqk));
    }
    if(c.keylessDqExactlyZero)
    {
        expectKeylessDqRowsAreZero(c, dqGot);
    }
    if(c.tailRowsZero)
    {
        expectTailRowsAreZero("dQ", dqGot, scopeOf(c, true, c.heads, dqk));
    }
    const auto dkGot = gather(device[views.dk.group]->template download<T>(), views.dk);
    if(c.data == BwdData::ZERO_SCORES)
    {
        expectAllZero("dK", dkGot);
    }
    else if(c.nanBiasAt.has_value())
    {
        const auto scope = scopeOf(c, false, c.kvHeads, dqk);
        expectNonFiniteWhereTheReferenceIs("dK", dkGot, expected.dk, scope);
        expectGradient(
            "dK", dkGot, expected.dk, finiteInScope(expected.dk, scope), tolerance, rowOf(dqk));
    }
    else
    {
        expectGradient(
            "dK", dkGot, expected.dk, scopeOf(c, false, c.kvHeads, dqk), tolerance, rowOf(dqk));
    }
    const auto dvGot = gather(device[views.dv.group]->template download<T>(), views.dv);
    if(c.nanBiasAt.has_value())
    {
        const auto scope = scopeOf(c, false, c.valueHeadCount(), dv);
        expectNonFiniteWhereTheReferenceIs("dV", dvGot, expected.dv, scope);
        expectGradient(
            "dV", dvGot, expected.dv, finiteInScope(expected.dv, scope), tolerance, rowOf(dv));
    }
    else
    {
        expectGradient("dV",
                       dvGot,
                       expected.dv,
                       scopeOf(c, false, c.valueHeadCount(), dv),
                       tolerance,
                       rowOf(dv));
    }
    if(c.poison != BwdPoison::NONE)
    {
        const auto nonFinite = [](const std::vector<double>& values) {
            return std::count_if(
                values.begin(), values.end(), [](double v) { return !std::isfinite(v); });
        };
        EXPECT_EQ(nonFinite(dqGot), 0) << "dQ LEAK: non-finite elements";
        EXPECT_EQ(nonFinite(dkGot), 0) << "dK LEAK: non-finite elements";
        EXPECT_EQ(nonFinite(dvGot), 0) << "dV LEAK: non-finite elements";
        // The removed keys' own gradients are exactly zero in both runs' reference.
        const auto removedNonZero = [](const std::vector<double>& got,
                                       const std::vector<bool>& removed,
                                       const std::vector<bool>& inScope) {
            size_t count = 0;
            for(size_t i = 0; i < got.size(); ++i)
            {
                count += (removed[i] && inScope[i] && got[i] != 0.0) ? 1U : 0U;
            }
            return count;
        };
        const auto removedKeys = [&](int64_t heads, int64_t width) {
            std::vector<bool> removed(static_cast<size_t>(c.batch * heads * c.seqKv * width));
            for(int64_t b = 0; b < c.batch; ++b)
            {
                for(int64_t h = 0; h < heads; ++h)
                {
                    for(int64_t j = 0; j < c.seqKv; ++j)
                    {
                        for(int64_t d = 0; d < width; ++d)
                        {
                            removed[static_cast<size_t>(((b * heads + h) * c.seqKv + j) * width
                                                        + d)]
                                = keyRemoved(c, b, j);
                        }
                    }
                }
            }
            return removed;
        };
        EXPECT_EQ(removedNonZero(
                      dkGot, removedKeys(c.kvHeads, dqk), std::vector<bool>(dkGot.size(), true)),
                  0U)
            << "dK is not exactly zero at keys no row sees";
        EXPECT_EQ(removedNonZero(dvGot,
                                 removedKeys(c.valueHeadCount(), dv),
                                 std::vector<bool>(dvGot.size(), true)),
                  0U)
            << "dV is not exactly zero at keys no row sees";
    }
    if(c.tailRowsZero)
    {
        expectTailRowsAreZero("dK", dkGot, scopeOf(c, false, c.kvHeads, dqk));
        expectTailRowsAreZero("dV", dvGot, scopeOf(c, false, c.valueHeadCount(), dv));
    }
    if(c.bias && c.dbias)
    {
        expectGradient(
            "dBias",
            gather(dbias->template download<B>(), biasView),
            expected.dbias,
            finiteInScope(expected.dbias, std::vector<bool>(expected.dbias.size(), true)),
            tolerance,
            c.perRowTolerance ? static_cast<size_t>(c.seqKv) : 0);
    }

    if(c.repeatLaunches > 1)
    {
        // The logical elements of each gradient, as the first launch left them. Bytes no view
        // addresses (a padded row's gap) keep each launch's poison byte, so they are not
        // compared; the tail suites check that the kernels leave them untouched. The widening
        // to double is exact, so a bitwise match of the gathered values is one of the outputs.
        const std::array<const TensorView*, 3> gradients{&views.dq, &views.dk, &views.dv};
        const std::array<const char*, 3> names{"dQ", "dK", "dV"};
        const auto gathered = [&](const TensorView& view) {
            return gather(device[view.group]->template download<T>(), view);
        };
        std::vector<std::vector<double>> first;
        first.reserve(gradients.size());
        for(const auto* view : gradients)
        {
            first.push_back(gathered(*view));
        }
        std::vector<double> firstDbias;
        if(dbias)
        {
            firstDbias = gather(dbias->template download<B>(), biasView);
        }
        int unstable = 0;
        std::string firstMismatch;
        for(int launchIndex = 1; launchIndex < c.repeatLaunches; ++launchIndex)
        {
            ASSERT_TRUE(launchOnPoison(launchIndex));
            std::string mismatch;
            for(size_t i = 0; i < gradients.size() && mismatch.empty(); ++i)
            {
                if(const auto at = firstBitwiseMismatch(first[i], gathered(*gradients[i])))
                {
                    mismatch = std::string(names[i]) + " element " + std::to_string(*at);
                }
            }
            if(dbias && mismatch.empty())
            {
                if(const auto at = firstBitwiseMismatch(
                       firstDbias, gather(dbias->template download<B>(), biasView)))
                {
                    mismatch = "dBias element " + std::to_string(*at);
                }
            }
            if(!mismatch.empty() && unstable++ == 0)
            {
                firstMismatch = "launch " + std::to_string(launchIndex) + ", " + mismatch;
            }
        }
        EXPECT_EQ(unstable, 0) << unstable << " of " << c.repeatLaunches - 1
                               << " repeat launches differ bitwise from the first, the first at "
                               << firstMismatch;
    }
    if(c.dsink)
    {
        auto dsinkGot = c.sinkDtype() == DataType::FLOAT
                            ? widened(dsink->template download<float>())
                            : widened(dsink->template download<T>());
        dsinkGot.resize(expected.dsink.size());
        expectGradient("dSink",
                       dsinkGot,
                       expected.dsink,
                       std::vector<bool>(expected.dsink.size(), true),
                       tolerance);
    }
}

/// Executes @p c on @p engine and checks every gradient against the reference. With @p pin,
/// the split engine's plan is built with the object's knob settings and must launch it.
template <typename T, typename B = T>
void expectEngineMatchesReference(std::string_view engine,
                                  const BwdCase& c,
                                  const ObjectPin* pin = nullptr)
{
    const auto builder = buildSdpaBwdGraph(specOf(c));
    const auto graph = wrap(builder);

    core::Container container;
    auto& manager = container.getEngineManager();
    Handle handle;
    const auto engineId = idOf(engine);

    const auto applicable = manager.getApplicableEngineIds(handle, graph);
    ASSERT_NE(std::find(applicable.begin(), applicable.end(), engineId), applicable.end())
        << engine << " does not claim the graph";

    hipdnn_test_sdk::utilities::MockEngineConfig mockConfig;
    std::unique_ptr<KnobConfig> pinnedConfig;
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IEngineConfig* config = &mockConfig;
    if(pin == nullptr)
    {
        stubEngineId(mockConfig, engineId);
    }
    else
    {
        const auto knobs = pinnedKnobs(manager, handle, graph, engineId, *pin);
        ASSERT_FALSE(knobs.empty());
        pinnedConfig = std::make_unique<KnobConfig>(engineId, knobs);
        config = &pinnedConfig->get();
    }
    Context context;
    ASSERT_NO_THROW(manager.initializeExecutionContext(handle, graph, *config, context));
    ASSERT_TRUE(context.hasValidPlan());
    if(pin != nullptr)
    {
        expectPlanLaunches(context, *pin);
        if(::testing::Test::HasFatalFailure())
        {
            return;
        }
    }
    expectPlanMatchesReference<T, B>(c, context.plan(), handle);
}

/// Executes @p c on @p kernel through @p handler alone, as a plan of that one object: neither
/// the engine's graph matcher nor the kernel matcher is asked, so an object the engine declines
/// to serve is launched all the same.
template <typename T, typename B = T>
void expectObjectMatchesReference(
    const hipdnn_plugin_sdk::ingestor::KernelDefinition& kernel,
    const hipdnn_plugin_sdk::ingestor::IKernelDispatchHandler<Handle>& handler,
    const BwdCase& c)
{
    const GraphFixture fixture(buildSdpaBwdGraph(specOf(c)), packedArchDeviceProperties());
    const Handle handle;
    std::unique_ptr<hipdnn_plugin_sdk::ingestor::GenericPlan<Handle>> plan;
    try
    {
        plan = std::make_unique<hipdnn_plugin_sdk::ingestor::GenericPlan<Handle>>(
            hipdnn_plugin_sdk::ingestor::KernelDispatcher<Handle>{kernel, &handler},
            fixture.context(),
            hipdnn_plugin_sdk::ingestor::BoundTokens{});
    }
    catch(const std::exception& error)
    {
        ADD_FAILURE() << kernel.name << " builds no plan: " << error.what();
        return;
    }
    expectPlanMatchesReference<T, B>(c, *plan, handle);
}

/// The dtypes of a case's Q and of its bias.
template <typename T, typename B = T>
struct CaseTypes
{
    using Q = T;
    using Bias = B;
};

/// Calls @p run with the CaseTypes of @p c: the bias is Q's dtype, or FLOAT beside a 16-bit Q.
template <typename Run>
void withCaseTypes(const BwdCase& c, Run&& run)
{
    ASSERT_TRUE(!c.bias || c.biasDtype() == c.dtype || c.biasDtype() == DataType::FLOAT)
        << "a bias is in Q's dtype or FLOAT";
    const bool f32Bias = c.bias && c.biasDtype() == DataType::FLOAT;
    switch(c.dtype)
    {
    case DataType::HALF:
        if(f32Bias)
        {
            run(CaseTypes<hipdnn_data_sdk::types::half, float>{});
        }
        else
        {
            run(CaseTypes<hipdnn_data_sdk::types::half>{});
        }
        break;
    case DataType::BFLOAT16:
        if(f32Bias)
        {
            run(CaseTypes<hipdnn_data_sdk::types::bfloat16, float>{});
        }
        else
        {
            run(CaseTypes<hipdnn_data_sdk::types::bfloat16>{});
        }
        break;
    default:
        run(CaseTypes<float>{});
        break;
    }
}

/// Runs @p c on @p engine; see expectEngineMatchesReference().
inline void expectCase(std::string_view engine, const BwdCase& c, const ObjectPin* pin = nullptr)
{
    withCaseTypes(c, [&](auto types) {
        using Types = decltype(types);
        expectEngineMatchesReference<typename Types::Q, typename Types::Bias>(engine, c, pin);
    });
}

/// Runs @p c on @p kernel alone; see expectObjectMatchesReference().
inline void
    expectObjectCase(const hipdnn_plugin_sdk::ingestor::KernelDefinition& kernel,
                     const hipdnn_plugin_sdk::ingestor::IKernelDispatchHandler<Handle>& handler,
                     const BwdCase& c)
{
    withCaseTypes(c, [&](auto types) {
        using Types = decltype(types);
        expectObjectMatchesReference<typename Types::Q, typename Types::Bias>(kernel, handler, c);
    });
}

/// The graph is not among the engine's applicable graphs, and selecting the engine by id
/// for it is refused.
inline void expectDeclined(std::string_view engine, const SdpaBwdSpec& spec)
{
    const auto builder = buildSdpaBwdGraph(spec);
    const auto graph = wrap(builder);
    core::Container container;
    auto& manager = container.getEngineManager();
    Handle handle;
    const auto engineId = idOf(engine);

    const auto applicable = manager.getApplicableEngineIds(handle, graph);
    EXPECT_EQ(std::find(applicable.begin(), applicable.end(), engineId), applicable.end())
        << engine << " claims a graph it must decline";

    hipdnn_test_sdk::utilities::MockEngineConfig config;
    stubEngineId(config, engineId);
    Context context;
    EXPECT_THROW(manager.initializeExecutionContext(handle, graph, config, context),
                 hipdnn_plugin_sdk::HipdnnPluginException);
}

/// Whether this device's staged merged catalog contains at least one kernel with integer metadata
/// @p field equal to 1 (e.g. "has_bias" or "has_dropout").
inline bool flydslMergedShipsFeature(std::string_view field)
{
    const auto kernels = stagedKernels(MERGED_ENGINE);
    return std::any_of(kernels.begin(), kernels.end(), [field](const auto& kernel) {
        const auto it = kernel.metadata.find(std::string(field));
        return it != kernel.metadata.end() && std::holds_alternative<int64_t>(it->second)
               && std::get<int64_t>(it->second) == 1;
    });
}

inline bool flydslMergedShipsBias()
{
    return flydslMergedShipsFeature("has_bias");
}

/// Whether this device's staged merged catalog contains a bias kernel with `head_dim == tile`.
inline bool flydslMergedShipsBiasTile(int64_t tile)
{
    const auto kernels = stagedKernels(MERGED_ENGINE);
    return std::any_of(kernels.begin(), kernels.end(), [tile](const auto& kernel) {
        const auto biasIt = kernel.metadata.find("has_bias");
        const auto dimIt = kernel.metadata.find("head_dim");
        return biasIt != kernel.metadata.end() && std::holds_alternative<int64_t>(biasIt->second)
               && std::get<int64_t>(biasIt->second) == 1 && dimIt != kernel.metadata.end()
               && std::holds_alternative<int64_t>(dimIt->second)
               && std::get<int64_t>(dimIt->second) == tile;
    });
}

inline bool flydslMergedShipsDropout()
{
    return flydslMergedShipsFeature("has_dropout");
}

/// Skips the case unless this install ships every op of an engine for the current device,
/// whichever architecture's content serves it.
class FlydslSdpaBwdDevice : public ::testing::Test
{
protected:
    explicit FlydslSdpaBwdDevice(const std::vector<std::string_view>& ops)
        : _ops(ops)
    {
    }

    void SetUp() override
    {
        SKIP_IF_NO_DEVICES();
        for(const auto op : _ops)
        {
            if(!flydslShipsForThisDevice(op))
            {
                GTEST_SKIP() << "this install ships no " << op << " objects for "
                             << packedArchDeviceProperties().gcnArchName;
            }
        }
    }

private:
    const std::vector<std::string_view>& _ops;
};

// ---------------------------------------------------------------------------
// Launch contract samples
// ---------------------------------------------------------------------------

/// One sample of every launch input, each member a distinct value, so a swapped or dropped
/// mapping shows. The values are valid for every reader but are not one launchable problem's:
/// the host tests of the `.v1` contracts read and write them, and nothing launches them. The
/// contract the samples are written under is spelled out in commonValues(): the names are the
/// stored contract, and a test that shared the constants would not see a rename.
namespace launch_sample
{

namespace bwd = hip_kernel_provider::kernel_ingestor_engine::flydsl_sdpa_bwd;
using hip_kernel_provider::kernel_ingestor_engine::FlydslSdpaBwdDkdvLaunchInputs;
using hip_kernel_provider::kernel_ingestor_engine::FlydslSdpaBwdDqLaunchInputs;
using hip_kernel_provider::kernel_ingestor_engine::FlydslSdpaBwdMergedLaunchInputs;
using hip_kernel_provider::kernel_ingestor_engine::FlydslSdpaBwdPrepLaunchInputs;
using hip_kernel_provider::kernel_ingestor_engine::FlydslSdpaBwdUids;
using hipdnn_plugin_sdk::ingestor::MetadataValues;

/// A broadcast-over-batch dBias, a padded varlen mask, a pass-by-value tensor scale and a
/// pass-by-value 64-bit seed (user supplied) and offset (baked).
inline bwd::SdpaBwdProblem problem()
{
    bwd::SdpaBwdProblem p;
    p.elementBytes = 2;
    // An f32 bias beside the 16-bit Q: the width the dBias reduce launch divides by.
    p.biasElementBytes = 4;
    p.batch = 2;
    p.numHeads = 8;
    p.numKvHeads = 4;
    p.numVHeads = 4;
    p.seqLenQ = 96;
    p.seqLenKv = 112;
    p.headDimQk = 96;
    p.headDimV = 80;
    p.q = {0, 112, 113};
    p.k = {0, 122, 123};
    p.v = {131, 132, 133};
    p.o = {0, 142, 143};
    p.dO = {151, 152, 153};
    p.dQ = {0, 162, 163};
    p.dK = {171, 172, 173};
    p.dV = {181, 182, 183};
    p.scaleSource = bwd::ScaleSource::TENSOR;
    p.scaleValue = 0.5F;
    p.scaleUid = 91;
    p.masked = true;
    p.alignBottomRight = true;
    p.diagonalOffset = 7;
    p.windowLeft = 33;
    p.windowRight = 44;
    p.paddingMask = true;
    p.seqLenQUid = 61;
    p.seqLenKvUid = 62;
    p.biasUid = 71;
    p.dbiasUid = 72;
    p.biasStrides = {201, 202, 203};
    p.dbiasStrides = {211, 212, 213};
    p.biasBroadcastBatch = true;
    p.biasBroadcastHead = false;
    p.dropoutP = 0.25F;
    p.seedWidth = bwd::SeedWidth::INT64;
    p.seedForm = bwd::SeedForm::PASS_BY_VALUE;
    p.seedUid = 81;
    p.offsetUid = 82;
    // Q, K, O, dQ and the stats are ragged, each with an offset tensor and multiplier of its own;
    // V, dO, dK and dV are dense. A ragged tensor has no batch stride.
    p.ragged.q = {301, 3};
    p.ragged.k = {302, 5};
    p.ragged.o = {304, 7};
    p.ragged.dQ = {306, 11};
    p.ragged.stats = {309, 13};
    p.stats = {0, 321, 322};
    return p;
}

/// The sample problem as the merged engine serves it: the merged engine declines an f32 bias, so
/// the bias is as wide as Q.
inline bwd::SdpaBwdProblem mergedProblem()
{
    auto p = problem();
    p.biasElementBytes = p.elementBytes;
    return p;
}

/// The sample problem as a u2 handler serves it: V has fewer heads than K, and there is no bias,
/// no dropout and no ragged tensor. The tensors the sample made ragged are dense, with batch
/// strides.
inline bwd::SdpaBwdProblem u2Problem()
{
    auto p = problem();
    p.numVHeads = 2;
    p.biasElementBytes = p.elementBytes;
    p.ragged = {};
    p.q.batch = 114;
    p.k.batch = 124;
    p.o.batch = 144;
    p.dQ.batch = 164;
    p.stats.batch = 323;
    p.biasUid = bwd::NO_UID;
    p.dbiasUid = bwd::NO_UID;
    p.biasStrides = {};
    p.dbiasStrides = {};
    p.biasBroadcastBatch = false;
    p.biasBroadcastHead = false;
    p.dropoutP = 0.0F;
    p.seedWidth = bwd::SeedWidth::NONE;
    p.seedForm = bwd::SeedForm::NONE;
    p.seedUid = bwd::NO_UID;
    p.offsetUid = bwd::NO_UID;
    return p;
}

inline FlydslSdpaBwdUids uids()
{
    return FlydslSdpaBwdUids{101, 102, 103, 104, 105, 106, 107, 108, 109};
}

inline hip_kernel_provider::kernel_ingestor_engine::flydsl_sdpa_bwd_native::ScalarOperands scalars()
{
    hip_kernel_provider::kernel_ingestor_engine::flydsl_sdpa_bwd_native::ScalarOperands operands;
    hipdnn_plugin_sdk::ScalarOperand scale;
    scale.uid = 91;
    scale.dataType = DataType::FLOAT;
    scale.isRuntimeUserSupplied = false;
    scale.bakedDefault = hipdnn_plugin_sdk::ScalarValue{0.5F};
    operands.scale = scale;
    hipdnn_plugin_sdk::ScalarOperand seed;
    seed.uid = 81;
    seed.dataType = DataType::INT64;
    seed.isRuntimeUserSupplied = true;
    operands.seed = seed;
    hipdnn_plugin_sdk::ScalarOperand offset;
    offset.uid = 82;
    offset.dataType = DataType::INT64;
    offset.isRuntimeUserSupplied = false;
    offset.bakedDefault = hipdnn_plugin_sdk::ScalarValue{int64_t{123}};
    operands.offset = offset;
    return operands;
}

/// The scale alone: a u2 problem has no dropout, so no seed or offset binding.
inline hip_kernel_provider::kernel_ingestor_engine::flydsl_sdpa_bwd_native::ScalarOperands
    u2Scalars()
{
    auto operands = scalars();
    operands.seed.reset();
    operands.offset.reset();
    return operands;
}

/// The values every `.v1` contract of the sample problem holds, by name and type.
inline MetadataValues commonValues()
{
    return {{"element_bytes", int64_t{2}},
            {"bias_element_bytes", int64_t{4}},
            {"num_v_heads", int64_t{4}},
            {"batch", int64_t{2}},
            {"num_heads", int64_t{8}},
            {"num_kv_heads", int64_t{4}},
            {"seqlen_q", int64_t{96}},
            {"seqlen_kv", int64_t{112}},
            {"head_dim_qk", int64_t{96}},
            {"head_dim_v", int64_t{80}},
            {"q.uid", int64_t{101}},
            {"k.uid", int64_t{102}},
            {"v.uid", int64_t{103}},
            {"o.uid", int64_t{104}},
            {"do.uid", int64_t{105}},
            {"dq.uid", int64_t{106}},
            {"dk.uid", int64_t{107}},
            {"dv.uid", int64_t{108}},
            {"stats.uid", int64_t{109}},
            {"q.stride_batch", int64_t{0}},
            {"q.stride_head", int64_t{112}},
            {"q.stride_seq", int64_t{113}},
            {"k.stride_batch", int64_t{0}},
            {"k.stride_head", int64_t{122}},
            {"k.stride_seq", int64_t{123}},
            {"v.stride_batch", int64_t{131}},
            {"v.stride_head", int64_t{132}},
            {"v.stride_seq", int64_t{133}},
            {"o.stride_batch", int64_t{0}},
            {"o.stride_head", int64_t{142}},
            {"o.stride_seq", int64_t{143}},
            {"do.stride_batch", int64_t{151}},
            {"do.stride_head", int64_t{152}},
            {"do.stride_seq", int64_t{153}},
            {"dq.stride_batch", int64_t{0}},
            {"dq.stride_head", int64_t{162}},
            {"dq.stride_seq", int64_t{163}},
            {"dk.stride_batch", int64_t{171}},
            {"dk.stride_head", int64_t{172}},
            {"dk.stride_seq", int64_t{173}},
            {"dv.stride_batch", int64_t{181}},
            {"dv.stride_head", int64_t{182}},
            {"dv.stride_seq", int64_t{183}},
            {"stats.stride_batch", int64_t{0}},
            {"stats.stride_head", int64_t{321}},
            {"stats.stride_seq", int64_t{322}},
            {"q.ragged_offset_uid", int64_t{301}},
            {"q.ragged_offset_multiplier", int64_t{3}},
            {"k.ragged_offset_uid", int64_t{302}},
            {"k.ragged_offset_multiplier", int64_t{5}},
            {"v.ragged_offset_uid", int64_t{-1}},
            {"v.ragged_offset_multiplier", int64_t{0}},
            {"o.ragged_offset_uid", int64_t{304}},
            {"o.ragged_offset_multiplier", int64_t{7}},
            {"do.ragged_offset_uid", int64_t{-1}},
            {"do.ragged_offset_multiplier", int64_t{0}},
            {"dq.ragged_offset_uid", int64_t{306}},
            {"dq.ragged_offset_multiplier", int64_t{11}},
            {"dk.ragged_offset_uid", int64_t{-1}},
            {"dk.ragged_offset_multiplier", int64_t{0}},
            {"dv.ragged_offset_uid", int64_t{-1}},
            {"dv.ragged_offset_multiplier", int64_t{0}},
            {"stats.ragged_offset_uid", int64_t{309}},
            {"stats.ragged_offset_multiplier", int64_t{13}},
            {"scale_source", std::string("tensor")},
            {"scale_value", 0.5},
            {"scale.uid", int64_t{91}},
            {"scale.data_type", std::string("FLOAT")},
            {"scale.user_supplied", false},
            {"scale.baked", 0.5},
            {"masked", true},
            {"align_bottom_right", true},
            {"diagonal_offset", int64_t{7}},
            {"window_left", int64_t{33}},
            {"window_right", int64_t{44}},
            {"padding_mask", true},
            {"seq_len_q.uid", int64_t{61}},
            {"seq_len_kv.uid", int64_t{62}},
            {"bias.uid", int64_t{71}},
            {"dbias.uid", int64_t{72}},
            {"bias.stride_batch", int64_t{201}},
            {"bias.stride_head", int64_t{202}},
            {"bias.stride_seq", int64_t{203}},
            {"dbias.stride_batch", int64_t{211}},
            {"dbias.stride_head", int64_t{212}},
            {"dbias.stride_seq", int64_t{213}},
            {"bias_broadcast_batch", true},
            {"bias_broadcast_head", false},
            {"dropout_p", 0.25},
            {"seed_width", std::string("int64")},
            {"seed_form", std::string("pass_by_value")},
            {"seed.uid", int64_t{81}},
            {"seed.data_type", std::string("INT64")},
            {"seed.user_supplied", true},
            {"offset.uid", int64_t{82}},
            {"offset.data_type", std::string("INT64")},
            {"offset.user_supplied", false},
            {"offset.baked", int64_t{123}}};
}

/// The values of @p contract: the common values plus the row fields @p row.
inline MetadataValues withRow(const MetadataValues& row)
{
    auto values = commonValues();
    for(const auto& entry : row)
    {
        values[entry.first] = entry.second;
    }
    return values;
}

/// The values of a u2 contract: the common values of u2Problem() plus the row fields @p row.
inline MetadataValues u2WithRow(const MetadataValues& row)
{
    auto values = withRow(row);
    const MetadataValues changed{{"bias_element_bytes", int64_t{2}},
                                 {"num_v_heads", int64_t{2}},
                                 {"q.stride_batch", int64_t{114}},
                                 {"k.stride_batch", int64_t{124}},
                                 {"o.stride_batch", int64_t{144}},
                                 {"dq.stride_batch", int64_t{164}},
                                 {"stats.stride_batch", int64_t{323}},
                                 {"bias.uid", int64_t{-1}},
                                 {"dbias.uid", int64_t{-1}},
                                 {"bias.stride_batch", int64_t{0}},
                                 {"bias.stride_head", int64_t{0}},
                                 {"bias.stride_seq", int64_t{0}},
                                 {"dbias.stride_batch", int64_t{0}},
                                 {"dbias.stride_head", int64_t{0}},
                                 {"dbias.stride_seq", int64_t{0}},
                                 {"bias_broadcast_batch", false},
                                 {"dropout_p", 0.0},
                                 {"seed_width", std::string("none")},
                                 {"seed_form", std::string("none")}};
    for(const auto& entry : changed)
    {
        values[entry.first] = entry.second;
    }
    for(const char* tensor : {"q", "k", "v", "o", "do", "dq", "dk", "dv", "stats"})
    {
        values[std::string(tensor) + ".ragged_offset_uid"] = int64_t{-1};
        values[std::string(tensor) + ".ragged_offset_multiplier"] = int64_t{0};
    }
    for(const char* dropped : {"seed.uid",
                               "seed.data_type",
                               "seed.user_supplied",
                               "offset.uid",
                               "offset.data_type",
                               "offset.user_supplied",
                               "offset.baked"})
    {
        values.erase(dropped);
    }
    return values;
}

inline FlydslSdpaBwdPrepLaunchInputs prepInputs()
{
    return FlydslSdpaBwdPrepLaunchInputs{
        problem(), uids(), scalars(), 128, "qblocks_by_heads_by_seqs"};
}

inline MetadataValues prepRowValues()
{
    return {{"head_dim", int64_t{128}}, {"grid", std::string("qblocks_by_heads_by_seqs")}};
}

inline FlydslSdpaBwdDkdvLaunchInputs dkdvInputs()
{
    return FlydslSdpaBwdDkdvLaunchInputs{
        problem(), uids(), scalars(), 128, 256, 32, "kheads_by_kvblocks_by_seqs"};
}

/// The dkdv row, with the dSink uid the split dkdv and dq contracts hold: -1, as the sample
/// problem has no dSink.
inline MetadataValues dkdvRowValues()
{
    return {{"dsink.uid", int64_t{-1}},
            {"head_dim", int64_t{128}},
            {"block_threads", int64_t{256}},
            {"block_kv", int64_t{32}},
            {"grid", std::string("kheads_by_kvblocks_by_seqs")}};
}

inline FlydslSdpaBwdDqLaunchInputs dqInputs()
{
    return FlydslSdpaBwdDqLaunchInputs{
        problem(), uids(), scalars(), 128, 256, 64, "qheads_by_qblocks_by_seqs"};
}

/// The dq row, with the dSink uid as in dkdvRowValues().
inline MetadataValues dqRowValues()
{
    return {{"dsink.uid", int64_t{-1}},
            {"head_dim", int64_t{128}},
            {"block_threads", int64_t{256}},
            {"block_m", int64_t{64}},
            {"grid", std::string("qheads_by_qblocks_by_seqs")}};
}

inline FlydslSdpaBwdMergedLaunchInputs mergedInputs()
{
    return FlydslSdpaBwdMergedLaunchInputs{mergedProblem(), uids(), scalars(), 128, 256, 32, 64};
}

inline MetadataValues mergedRowValues()
{
    return {{"bias_element_bytes", int64_t{2}},
            {"head_dim", int64_t{128}},
            {"block_threads", int64_t{256}},
            {"block_kv", int64_t{32}},
            {"block_m", int64_t{64}}};
}

/// A dkdv split_q v2 contract's launch: fp32, padded varlen, dBias, no dropout, 4 splits.
inline FlydslSdpaBwdDkdvLaunchInputs dkdvSplitQV2Inputs()
{
    auto launch = dkdvInputs();
    launch.problem.elementBytes = 4;
    launch.problem.paddingMask = true;
    launch.problem.seqLenQUid = 501;
    launch.problem.seqLenKvUid = 502;
    launch.problem.dbiasUid = 504;
    launch.problem.dropoutP = 0.0F;
    launch.problem.seedWidth = flydsl_sdpa_bwd::SeedWidth::NONE;
    launch.problem.seedForm = flydsl_sdpa_bwd::SeedForm::NONE;
    launch.problem.seedUid = flydsl_sdpa_bwd::NO_UID;
    launch.problem.offsetUid = flydsl_sdpa_bwd::NO_UID;
    launch.scalars.seed.reset();
    launch.scalars.offset.reset();
    launch.numSplits = 4;
    return launch;
}

/// A dq split_kv v2 contract's launch: D=16, fp32, padded varlen, no bias/dropout, 8 splits.
inline FlydslSdpaBwdDqLaunchInputs dqSplitKvV2Inputs()
{
    auto launch = dqInputs();
    launch.problem.headDimQk = 16;
    launch.problem.headDimV = 16;
    launch.headDim = 16;
    launch.problem.elementBytes = 4;
    launch.problem.paddingMask = true;
    launch.problem.seqLenQUid = 501;
    launch.problem.seqLenKvUid = 502;
    launch.problem.masked = false;
    launch.problem.biasUid = flydsl_sdpa_bwd::NO_UID;
    launch.problem.dbiasUid = flydsl_sdpa_bwd::NO_UID;
    launch.problem.biasBroadcastBatch = false;
    launch.problem.biasBroadcastHead = false;
    launch.problem.dropoutP = 0.0F;
    launch.problem.seedWidth = flydsl_sdpa_bwd::SeedWidth::NONE;
    launch.problem.seedForm = flydsl_sdpa_bwd::SeedForm::NONE;
    launch.problem.seedUid = flydsl_sdpa_bwd::NO_UID;
    launch.problem.offsetUid = flydsl_sdpa_bwd::NO_UID;
    launch.scalars.seed.reset();
    launch.scalars.offset.reset();
    launch.numSplits = 8;
    return launch;
}

/// The dkdv u2 contract's launch: the dkdv inputs over u2Problem().
inline FlydslSdpaBwdDkdvLaunchInputs dkdvU2Inputs()
{
    return FlydslSdpaBwdDkdvLaunchInputs{
        u2Problem(), uids(), u2Scalars(), 128, 256, 32, "kheads_by_kvblocks_by_seqs"};
}

/// The dq u2 contract's launch: the dq inputs over u2Problem(). Its problem is padded and its dQ,
/// dK and dV are dense, so the plan has a tail-zero launch.
inline FlydslSdpaBwdDqLaunchInputs dqU2Inputs()
{
    return FlydslSdpaBwdDqLaunchInputs{
        u2Problem(), uids(), u2Scalars(), 128, 256, 64, "qheads_by_qblocks_by_seqs"};
}

/// Expects @p got to be @p want, problem() by default: every member the launch reads. The data
/// type and the bias alignment are not saved, so they are not compared.
inline void expectSampleProblem(const bwd::SdpaBwdProblem& got,
                                const bwd::SdpaBwdProblem& want = problem())
{
    EXPECT_EQ(got.elementBytes, want.elementBytes);
    EXPECT_EQ(got.biasElementBytes, want.biasElementBytes);
    EXPECT_EQ(got.batch, want.batch);
    EXPECT_EQ(got.numHeads, want.numHeads);
    EXPECT_EQ(got.numKvHeads, want.numKvHeads);
    EXPECT_EQ(got.numVHeads, want.numVHeads);
    EXPECT_EQ(got.seqLenQ, want.seqLenQ);
    EXPECT_EQ(got.seqLenKv, want.seqLenKv);
    EXPECT_EQ(got.headDimQk, want.headDimQk);
    EXPECT_EQ(got.headDimV, want.headDimV);
    const auto sameStrides = [](const char* name, const bwd::Strides& a, const bwd::Strides& b) {
        EXPECT_EQ(a.batch, b.batch) << name;
        EXPECT_EQ(a.head, b.head) << name;
        EXPECT_EQ(a.seq, b.seq) << name;
    };
    sameStrides("q", got.q, want.q);
    sameStrides("k", got.k, want.k);
    sameStrides("v", got.v, want.v);
    sameStrides("o", got.o, want.o);
    sameStrides("dO", got.dO, want.dO);
    sameStrides("dQ", got.dQ, want.dQ);
    sameStrides("dK", got.dK, want.dK);
    sameStrides("dV", got.dV, want.dV);
    sameStrides("stats", got.stats, want.stats);
    const auto sameRagged
        = [](const char* name, const bwd::RaggedOffset& a, const bwd::RaggedOffset& b) {
              EXPECT_EQ(a.uid, b.uid) << name;
              EXPECT_EQ(a.multiplier, b.multiplier) << name;
          };
    sameRagged("q", got.ragged.q, want.ragged.q);
    sameRagged("k", got.ragged.k, want.ragged.k);
    sameRagged("v", got.ragged.v, want.ragged.v);
    sameRagged("o", got.ragged.o, want.ragged.o);
    sameRagged("dO", got.ragged.dO, want.ragged.dO);
    sameRagged("dQ", got.ragged.dQ, want.ragged.dQ);
    sameRagged("dK", got.ragged.dK, want.ragged.dK);
    sameRagged("dV", got.ragged.dV, want.ragged.dV);
    sameRagged("stats", got.ragged.stats, want.ragged.stats);
    sameStrides("bias", got.biasStrides, want.biasStrides);
    sameStrides("dbias", got.dbiasStrides, want.dbiasStrides);
    EXPECT_EQ(got.scaleSource, want.scaleSource);
    EXPECT_EQ(got.scaleValue, want.scaleValue);
    EXPECT_EQ(got.scaleUid, want.scaleUid);
    EXPECT_EQ(got.masked, want.masked);
    EXPECT_EQ(got.alignBottomRight, want.alignBottomRight);
    EXPECT_EQ(got.diagonalOffset, want.diagonalOffset);
    EXPECT_EQ(got.windowLeft, want.windowLeft);
    EXPECT_EQ(got.windowRight, want.windowRight);
    EXPECT_EQ(got.paddingMask, want.paddingMask);
    EXPECT_EQ(got.seqLenQUid, want.seqLenQUid);
    EXPECT_EQ(got.seqLenKvUid, want.seqLenKvUid);
    EXPECT_EQ(got.biasUid, want.biasUid);
    EXPECT_EQ(got.dbiasUid, want.dbiasUid);
    EXPECT_EQ(got.biasBroadcastBatch, want.biasBroadcastBatch);
    EXPECT_EQ(got.biasBroadcastHead, want.biasBroadcastHead);
    EXPECT_EQ(got.dropoutP, want.dropoutP);
    EXPECT_EQ(got.seedWidth, want.seedWidth);
    EXPECT_EQ(got.seedForm, want.seedForm);
    EXPECT_EQ(got.seedUid, want.seedUid);
    EXPECT_EQ(got.offsetUid, want.offsetUid);
}

/// Expects @p got to be uids().
inline void expectSampleUids(const FlydslSdpaBwdUids& got)
{
    const auto want = uids();
    EXPECT_EQ(got.q, want.q);
    EXPECT_EQ(got.k, want.k);
    EXPECT_EQ(got.v, want.v);
    EXPECT_EQ(got.o, want.o);
    EXPECT_EQ(got.dO, want.dO);
    EXPECT_EQ(got.dQ, want.dQ);
    EXPECT_EQ(got.dK, want.dK);
    EXPECT_EQ(got.dV, want.dV);
    EXPECT_EQ(got.stats, want.stats);
}

/// Expects @p scalars to hold the baked scale alone: a u2 problem has no seed or offset.
inline void expectSampleScaleOnly(
    const hip_kernel_provider::kernel_ingestor_engine::flydsl_sdpa_bwd_native::ScalarOperands&
        scalars)
{
    ASSERT_TRUE(scalars.scale.has_value());
    EXPECT_EQ(scalars.scale->uid, 91);
    EXPECT_EQ(scalars.scale->dataType, DataType::FLOAT);
    EXPECT_FALSE(scalars.scale->isRuntimeUserSupplied);
    EXPECT_FALSE(scalars.seed.has_value());
    EXPECT_FALSE(scalars.offset.has_value());
}

/// Expects @p got to be uids() and scalars(): the tensor uids and the three bindings, the
/// scale and the offset baked, the seed left to the user.
inline void expectSampleUidsAndScalars(
    const FlydslSdpaBwdUids& got,
    const hip_kernel_provider::kernel_ingestor_engine::flydsl_sdpa_bwd_native::ScalarOperands&
        scalars)
{
    expectSampleUids(got);
    ASSERT_TRUE(scalars.scale.has_value());
    EXPECT_EQ(scalars.scale->uid, 91);
    EXPECT_EQ(scalars.scale->dataType, DataType::FLOAT);
    EXPECT_FALSE(scalars.scale->isRuntimeUserSupplied);
    ASSERT_TRUE(std::holds_alternative<float>(scalars.scale->bakedDefault));
    EXPECT_EQ(std::get<float>(scalars.scale->bakedDefault), 0.5F);
    ASSERT_TRUE(scalars.seed.has_value());
    EXPECT_EQ(scalars.seed->uid, 81);
    EXPECT_EQ(scalars.seed->dataType, DataType::INT64);
    EXPECT_TRUE(scalars.seed->isRuntimeUserSupplied);
    ASSERT_TRUE(scalars.offset.has_value());
    EXPECT_EQ(scalars.offset->uid, 82);
    EXPECT_EQ(scalars.offset->dataType, DataType::INT64);
    EXPECT_FALSE(scalars.offset->isRuntimeUserSupplied);
    ASSERT_TRUE(std::holds_alternative<int64_t>(scalars.offset->bakedDefault));
    EXPECT_EQ(std::get<int64_t>(scalars.offset->bakedDefault), 123);
}

} // namespace launch_sample

// ---------------------------------------------------------------------------
// A plan built through the engine, and its device inputs
// ---------------------------------------------------------------------------

/// The plain case: no bias, no dBias.
inline BwdCase plainCase()
{
    return BwdCase{};
}

/// A padded sequence-major case with the ragged tensors @p ragged names.
inline BwdCase raggedCase(BwdRagged ragged)
{
    BwdCase c;
    c.layout = BwdLayout::SEQ_MAJOR;
    c.lengthsQ = {96, 70};
    c.lengthsKv = {96, 50};
    c.ragged = ragged;
    return c;
}

/// A padded case with a ragged query side. dK and dV are dense, so the tail-zero launch runs
/// beside the kernel.
inline BwdCase raggedQuerySideCase()
{
    return raggedCase(BwdRagged::QUERY_SIDE);
}

/// A padded case with a ragged key side: K, V, dK and dV are ragged, dQ is dense.
inline BwdCase raggedKeySideCase()
{
    return raggedCase(BwdRagged::KEY_SIDE);
}

/// A padded case whose dQ, dK and dV are all ragged beside dense inputs: no gradient is dense, so
/// no tail-zero launch runs.
inline BwdCase raggedGradientsCase()
{
    return raggedCase(BwdRagged::GRADIENTS);
}

/// A padded case with nothing ragged: every gradient is dense, so the tail-zero launch runs.
inline BwdCase paddedCase()
{
    return raggedCase(BwdRagged::NONE);
}

/// A dBias gradient the reduce kernel sums over the batch and head axes.
inline BwdCase broadcastBiasCase()
{
    BwdCase c;
    c.bias = true;
    c.dbias = true;
    c.biasOverBatch = true;
    c.biasOverHead = true;
    return c;
}

/// A broadcast dBias beside an f32 bias: the bias is wider than the half-precision Q.
inline BwdCase f32BroadcastBiasCase()
{
    auto c = broadcastBiasCase();
    c.biasType = DataType::FLOAT;
    return c;
}

/// A graph whose V and dV have @p valueHeads heads beside @p kvHeads key heads: the split engine
/// serves it with its u2 dkdv and dq objects. With @p padded every batch has lengths of its own,
/// so the dq stage also launches the tail-zero kernel for the dense dK and dV.
inline BwdCase splitValueHeadsCase(
    DataType dtype, int64_t heads, int64_t kvHeads, int64_t valueHeads, bool padded)
{
    BwdCase c;
    c.dtype = dtype;
    c.heads = heads;
    c.kvHeads = kvHeads;
    c.valueHeads = valueHeads;
    if(padded)
    {
        c.lengthsQ = {96, 70};
        c.lengthsKv = {96, 50};
    }
    return c;
}

/// An engine's plan for a graph, and the context that owns it.
class BwdEnginePlan
{
public:
    /// Records a fatal failure when the engine does not claim the graph of @p spec.
    void build(std::string_view engine, const SdpaBwdSpec& spec)
    {
        _builder = buildSdpaBwdGraph(spec);
        _graph.emplace(_builder.GetBufferPointer(), _builder.GetSize());
        auto& manager = _container.getEngineManager();
        const auto engineId = idOf(engine);
        const auto applicable = manager.getApplicableEngineIds(_handle, *_graph);
        ASSERT_NE(std::find(applicable.begin(), applicable.end(), engineId), applicable.end())
            << engine << " does not claim the graph";
        stubEngineId(_config, engineId);
        ASSERT_NO_THROW(manager.initializeExecutionContext(_handle, *_graph, _config, _context));
        ASSERT_TRUE(_context.hasValidPlan());
    }

    Handle& handle()
    {
        return _handle;
    }

    Context& context()
    {
        return _context;
    }

    const hipdnn_plugin_sdk::IPlan<Handle>& plan() const
    {
        return _context.plan();
    }

private:
    flatbuffers::FlatBufferBuilder _builder;
    std::optional<hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper> _graph;
    core::Container _container;
    Handle _handle;
    Context _context;
    hipdnn_test_sdk::utilities::MockEngineConfig _config;
};

/// The deterministic half-precision inputs of one case on the device: the forward results the
/// backward consumes, the buffers of every tensor the case binds, and the gradient outputs,
/// poisoned. The forward reference reads the case's own dropout seed and scale: the values of an
/// execute are not the reference's, and the comparisons are of one plan's output with another's.
class BwdStagedInputs
{
public:
    void stage(const BwdCase& c)
    {
        if(c.bias && c.biasDtype() == DataType::FLOAT)
        {
            stageWithBias<float>(c);
        }
        else
        {
            stageWithBias<hipdnn_data_sdk::types::half>(c);
        }
    }

    /// The device buffers of every tensor the case binds, by tensor uid.
    const std::vector<hipdnnPluginDeviceBuffer_t>& buffers() const
    {
        return _buffers;
    }

    /// The bytes of dQ, dK, dV and, when the case asks for it, dBias, as they are now (dBias
    /// is empty otherwise).
    std::vector<std::vector<uint8_t>> outputs() const
    {
        std::vector<std::vector<uint8_t>> bytes;
        for(const auto* group : {&_dq, &_dk, &_dv, &_dbias})
        {
            bytes.push_back(*group != nullptr ? (*group)->template download<uint8_t>()
                                              : std::vector<uint8_t>{});
        }
        if(_dsink != nullptr)
        {
            bytes.push_back(_dsink->download<uint8_t>());
        }
        return bytes;
    }

    /// Fills every output with all-ones bytes, NaN in half precision, so an element no kernel
    /// wrote is never mistaken for a result.
    void poisonOutputs()
    {
        for(const auto* group : {&_dq, &_dk, &_dv, &_dbias, &_dsink})
        {
            if(*group != nullptr)
            {
                (*group)->poison();
            }
        }
    }

private:
    /// Stages the case with a bias of type @p B: the bias and the dBias buffers hold one B per
    /// element of the bias view.
    template <typename B>
    void stageWithBias(const BwdCase& c)
    {
        using T = hipdnn_data_sdk::types::half;
        const auto host = hostStagingOf<T, B>(c);
        const auto& views = host.views;
        _device = uploadStaging(host);
        _buffers = bufferListOf<T>(views, _device);
        _dq = _device[views.dq.group].get();
        _dk = _device[views.dk.group].get();
        _dv = _device[views.dv.group].get();

        if(c.padded())
        {
            _buffers.push_back({uid::SEQ_LEN_Q, stageInt32(c.lengthsQ)});
            _buffers.push_back({uid::SEQ_LEN_KV, stageInt32(c.lengthsKv)});
        }
        for(const auto& tensor : raggedTensorsOf(c))
        {
            const auto rows = tensor.queryAxis ? c.seqQ : c.seqKv;
            std::vector<int32_t> offsets;
            offsets.reserve(static_cast<size_t>(c.batch) + 1);
            for(int64_t b = 0; b <= c.batch; ++b)
            {
                offsets.push_back(static_cast<int32_t>(b * rows));
            }
            _buffers.push_back({tensor.offsetUid, stageInt32(offsets)});
        }

        if(c.bias)
        {
            const auto biasBytes
                = biasViewOf(c).extent() * (c.biasDtype() == DataType::FLOAT ? 4U : 2U);
            _bias = std::make_unique<DeviceBuffer>(host.bias.size() * sizeof(B));
            EXPECT_EQ(_bias->bytes(), biasBytes);
            _bias->upload(host.bias);
            _buffers.push_back({uid::BIAS, _bias->get()});
            if(c.dbias)
            {
                _dbiasOwner = std::make_unique<DeviceBuffer>(host.bias.size() * sizeof(B));
                EXPECT_EQ(_dbiasOwner->bytes(), biasBytes);
                _dbiasOwner->poison();
                _buffers.push_back({uid::DBIAS, _dbiasOwner->get()});
                _dbias = _dbiasOwner.get();
            }
        }
        if(c.dsink)
        {
            const auto elements = static_cast<size_t>((c.heads + 7) / 8 * 8);
            if(c.sinkDtype() == DataType::FLOAT)
            {
                std::vector<float> sinkHost(elements, 0.0F);
                for(size_t head = 0; head < host.in.sink.size(); ++head)
                {
                    sinkHost[head] = static_cast<float>(host.in.sink[head]);
                }
                _sink = std::make_unique<DeviceBuffer>(elements * sizeof(float));
                _sink->upload(sinkHost);
                _dsinkOwner = std::make_unique<DeviceBuffer>(elements * sizeof(float));
            }
            else
            {
                std::vector<T> sinkHost(elements, T(0.0F));
                for(size_t head = 0; head < host.in.sink.size(); ++head)
                {
                    sinkHost[head] = T(static_cast<float>(host.in.sink[head]));
                }
                _sink = std::make_unique<DeviceBuffer>(elements * sizeof(T));
                _sink->upload(sinkHost);
                _dsinkOwner = std::make_unique<DeviceBuffer>(elements * sizeof(T));
            }
            _dsinkOwner->poison();
            _dsink = _dsinkOwner.get();
            _buffers.push_back({uid::SINK, _sink->get()});
            _buffers.push_back({uid::DSINK, _dsink->get()});
        }
    }

    /// A device copy of @p values, which this object owns.
    void* stageInt32(const std::vector<int32_t>& values)
    {
        auto& buffer = _int32Buffers.emplace_back(
            std::make_unique<DeviceBuffer>(values.size() * sizeof(int32_t)));
        buffer->upload(values);
        return buffer->get();
    }

    DeviceGroups _device;
    std::vector<std::unique_ptr<DeviceBuffer>> _int32Buffers;
    std::unique_ptr<DeviceBuffer> _bias;
    std::unique_ptr<DeviceBuffer> _dbiasOwner;
    std::unique_ptr<DeviceBuffer> _sink;
    std::unique_ptr<DeviceBuffer> _dsinkOwner;
    DeviceBuffer* _dq = nullptr;
    DeviceBuffer* _dk = nullptr;
    DeviceBuffer* _dv = nullptr;
    DeviceBuffer* _dbias = nullptr;
    DeviceBuffer* _dsink = nullptr;
    std::vector<hipdnnPluginDeviceBuffer_t> _buffers;
};

/// An engine's plan for one half-precision case (dense, no dropout, scale as a value), with
/// deterministic device inputs and poisoned outputs. A handler-level test takes the plan's
/// prepared dispatches out of it and launches them over these buffers: the stages of a split
/// plan one by one, the one kernel of a merged plan.
class BwdPlanRig
{
public:
    /// Records a fatal failure when the engine does not claim the case.
    void build(std::string_view engine, const BwdCase& c)
    {
        ASSERT_EQ(c.dtype, DataType::HALF) << "the rig builds half-precision cases";
        ASSERT_FALSE(c.padded());
        ASSERT_EQ(c.dropout, 0.0F);
        ASSERT_TRUE(c.scaleForm == BwdScale::VALUE);

        ASSERT_NO_FATAL_FAILURE(_enginePlan.build(engine, specOf(c)));
        ASSERT_NO_FATAL_FAILURE(_inputs.stage(c));
    }

    Handle& handle()
    {
        return _enginePlan.handle();
    }

    const hipdnn_plugin_sdk::IPlan<Handle>& plan() const
    {
        return _enginePlan.plan();
    }

    /// The built kernel of @p slot of a slotted plan, or of the plan itself for an empty
    /// @p slot; null when there is none.
    const hipdnn_plugin_sdk::ingestor::GenericPlan<Handle>*
        kernelPlan(const std::string& slot) const
    {
        if(slot.empty())
        {
            return _enginePlan.plan().saveablePlan();
        }
        const auto* program
            = dynamic_cast<const hipdnn_plugin_sdk::ingestor::SlotProgramPlan<Handle>*>(
                &_enginePlan.plan());
        if(program == nullptr)
        {
            return nullptr;
        }
        for(const auto& stage : program->stages())
        {
            if(stage.slot == slot)
            {
                return stage.plan.get();
            }
        }
        return nullptr;
    }

    /// The device buffers of every tensor the case binds, by tensor uid.
    const std::vector<hipdnnPluginDeviceBuffer_t>& buffers() const
    {
        return _inputs.buffers();
    }

    /// Launches one prepared dispatch over the rig's buffers and waits for it.
    void launch(const hipdnn_plugin_sdk::ingestor::IKernelDispatchHandler<Handle>& handler,
                const hipdnn_plugin_sdk::ingestor::PreparedDispatch& prepared,
                void* workspace)
    {
        const auto& buffers = _inputs.buffers();
        ASSERT_NO_THROW(handler.launch(_enginePlan.handle(),
                                       prepared,
                                       buffers.data(),
                                       static_cast<uint32_t>(buffers.size()),
                                       workspace));
        ASSERT_EQ(hipSuccess, hipDeviceSynchronize());
    }

    /// The bytes of dQ, dK, dV and, when the case asks for it, dBias, as they are now.
    std::vector<std::vector<uint8_t>> outputs() const
    {
        return _inputs.outputs();
    }

    /// Fills every output with all-ones bytes, NaN in half precision, so an element no kernel
    /// wrote is never mistaken for a result.
    void poisonOutputs()
    {
        _inputs.poisonOutputs();
    }

private:
    BwdEnginePlan _enginePlan;
    BwdStagedInputs _inputs;
};

/// The bytes at @p device, @p bytes of them.
inline std::vector<uint8_t> downloadBytes(const void* device, size_t bytes)
{
    std::vector<uint8_t> host(bytes);
    EXPECT_EQ(hipSuccess, hipMemcpy(host.data(), device, bytes, hipMemcpyDeviceToHost));
    return host;
}

// ---------------------------------------------------------------------------
// A plan run twice over identical inputs: fresh, and again after a save and a load
// ---------------------------------------------------------------------------

/// How a round trip case passes its scale, seed and offset.
enum class BwdScalarMode
{
    /// The scale is a value of the graph and there is no dropout: nothing is passed by value.
    NONE,
    /// Scale, seed and offset are pass-by-value tensors without a value: the caller supplies
    /// each one at every execute, as a host pointer.
    RUNTIME,
    /// Scale, seed and offset are pass-by-value tensors that carry their values in the graph.
    BAKED
};

/// The user-supplied values of one execute of a RUNTIME plan, or the baked values of a BAKED
/// graph.
struct BwdScalarValues
{
    float scale = 0.07F;
    int64_t seed = 0x1234567;
    int64_t offset = 77;
};

/// The graph of @p c with its scalars in the form @p mode names. A mode other than NONE turns
/// the scale into a tensor and gives the case dropout, so the graph has all three scalars.
inline SdpaBwdSpec roundTripSpecOf(BwdCase c, BwdScalarMode mode, const BwdScalarValues& baked)
{
    if(mode != BwdScalarMode::NONE)
    {
        c.scaleForm = BwdScale::RUNTIME_TENSOR;
        c.dropout = 0.2F;
    }
    auto spec = specOf(c);
    if(mode == BwdScalarMode::RUNTIME)
    {
        spec = spec.withEdit([](SdpaBwdGraph& g) {
            g.tensor("seed").runtimePassByValue = true;
            g.tensor("offset").runtimePassByValue = true;
        });
    }
    else if(mode == BwdScalarMode::BAKED)
    {
        spec = spec.withEdit([=](SdpaBwdGraph& g) {
            auto& scale = g.tensor("scale");
            scale.runtimePassByValue = false;
            scale.value = baked.scale;
            g.tensor("seed").value = baked.seed;
            g.tensor("offset").value = baked.offset;
        });
    }
    return spec;
}

/// An engine's plan for one half-precision dense case, with deterministic device inputs.
/// run() executes any plan over them, the fresh one or one a load created, and returns the
/// raw bytes of dQ, dK, dV and, when the case asks for it, dBias. Every run starts from the
/// same poisoned outputs and the same poisoned workspace.
class BwdRoundTripRig
{
public:
    /// Records a fatal failure when the engine does not claim the case.
    void build(std::string_view engine,
               const BwdCase& c,
               BwdScalarMode mode = BwdScalarMode::NONE,
               const BwdScalarValues& baked = {})
    {
        ASSERT_EQ(c.dtype, DataType::HALF) << "the rig builds half-precision cases";
        _mode = mode;
        ASSERT_NO_FATAL_FAILURE(_enginePlan.build(engine, roundTripSpecOf(c, mode, baked)));
        ASSERT_NO_FATAL_FAILURE(_inputs.stage(c));
    }

    Handle& handle()
    {
        return _enginePlan.handle();
    }

    /// The context the engine built: the plan the save hook is given.
    Context& context()
    {
        return _enginePlan.context();
    }

    const hipdnn_plugin_sdk::IPlan<Handle>& plan() const
    {
        return _enginePlan.plan();
    }

    /// Executes @p plan on @p handle and gives the output bytes, in the order dQ, dK, dV, dBias
    /// (empty when there is no dBias). @p values is read when the case's scalars are RUNTIME:
    /// it is what the caller supplies at this execute.
    void run(const hipdnn_plugin_sdk::IPlan<Handle>& plan,
             const Handle& handle,
             const BwdScalarValues* values,
             std::vector<std::vector<uint8_t>>& outputs)
    {
        _inputs.poisonOutputs();

        // The scalars are host values that stay alive until the execute returns.
        auto buffers = _inputs.buffers();
        float scale = 0.0F;
        int64_t seed = 0;
        int64_t offset = 0;
        if(_mode == BwdScalarMode::RUNTIME)
        {
            ASSERT_NE(values, nullptr) << "a RUNTIME plan needs the values of this execute";
            scale = values->scale;
            seed = values->seed;
            offset = values->offset;
            buffers.push_back({uid::SCALE, &scale});
            buffers.push_back({uid::SEED, &seed});
            buffers.push_back({uid::OFFSET, &offset});
        }

        const size_t bytes = plan.getWorkspaceSize(handle);
        const GuardedWorkspace workspace(bytes);
        if(bytes > 0)
        {
            ASSERT_EQ(hipSuccess, hipMemset(workspace.get(), 0xFF, bytes));
        }
        ASSERT_NO_THROW(plan.execute(
            handle, buffers.data(), static_cast<uint32_t>(buffers.size()), workspace.get()));
        ASSERT_EQ(hipSuccess, hipDeviceSynchronize());
        EXPECT_EQ(workspace.overwrittenGuardBytes(), 0U)
            << "the launch wrote past the " << bytes << "-byte workspace it reported";

        outputs = _inputs.outputs();
    }

private:
    BwdScalarMode _mode = BwdScalarMode::NONE;
    BwdEnginePlan _enginePlan;
    BwdStagedInputs _inputs;
};

} // namespace hip_kernel_provider::kernel_ingestor_engine::testing::bwd_device

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_FLYDSL
