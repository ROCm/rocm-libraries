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
#include <hipdnn_test_sdk/utilities/MockEngineConfig.hpp>
#include <hipdnn_test_sdk/utilities/TestUtilities.hpp>

#include "core/Container.hpp"
#include "core/Context.hpp"
#include "core/Handle.hpp"
#include "engines/kernel_ingestor_engine/packs/FlydslNormDeviceTestSupport.hpp"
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
 * A case can launch its graph several times (`repeatLaunches`): each launch starts from
 * NaN-poisoned gradients, dBias and workspace, and every output must equal the first launch's
 * bit for bit.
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
    /// How many times the graph is launched. Every launch after the first starts from NaN-poisoned
    /// outputs and workspace and must leave every output bit-for-bit as the first launch did; the
    /// reference comparison is made on the first launch, so the later ones are within tolerance
    /// too.
    int repeatLaunches = 1;
    /// The bound of each gradient element is the tolerance times the largest reference element of
    /// its ROW (the innermost axis) instead of of the whole tensor, so an error in an ordinary row
    /// fails even when another row is far larger.
    bool perRowTolerance = false;
    /// The workspace size the plan must report, when set.
    std::optional<size_t> expectedWorkspaceBytes;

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
    const int64_t diagonal = row + (c.mask == BwdMask::BOTTOM_RIGHT ? c.seqKv - c.seqQ : 0);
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
        const auto copies = static_cast<double>((count - 1 - j) / KEY_PERIOD + 1);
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
                if(maximum == -std::numeric_limits<double>::infinity())
                {
                    // No key reaches the row: O = 0 and LSE = -inf.
                    continue;
                }
                double sum = 0.0;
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

    template <typename T>
    void upload(const std::vector<T>& values)
    {
        ASSERT_EQ(values.size() * sizeof(T), _bytes);
        ASSERT_EQ(hipSuccess, hipMemcpy(_ptr, values.data(), _bytes, hipMemcpyHostToDevice));
    }

    /// All-ones bytes: NaN in f16, bf16 and f32, so an element no kernel wrote fails the
    /// comparison instead of reading as a zero.
    void poison()
    {
        ASSERT_EQ(hipSuccess, hipMemset(_ptr, 0xFF, _bytes));
    }

    template <typename T>
    std::vector<T> download() const
    {
        std::vector<T> values(_bytes / sizeof(T));
        EXPECT_EQ(hipSuccess, hipMemcpy(values.data(), _ptr, _bytes, hipMemcpyDeviceToHost));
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

/// Checks that the plan built for @p pin's engine launches the pinned object in its slot.
inline void expectPlanLaunches(const Context& context, const ObjectPin& pin)
{
    const auto* program = dynamic_cast<const hipdnn_plugin_sdk::ingestor::SlotProgramPlan<Handle>*>(
        &context.plan());
    ASSERT_NE(program, nullptr) << "the plan is not a slot program";
    const auto stage
        = std::find_if(program->stages().begin(),
                       program->stages().end(),
                       [&](const auto& candidate) { return candidate.slot == pin.slot; });
    ASSERT_NE(stage, program->stages().end()) << "the plan has no " << pin.slot << " stage";
    const auto& launched = stage->plan->kernel();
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

    std::optional<BwdCase> compact;
    if(c.repeatReferenceHeads)
    {
        ASSERT_TRUE(c.kvHeads == c.valueHeadCount() && !c.bias && !c.padded() && !c.packed
                    && c.dropout == 0 && c.poison == BwdPoison::NONE);
        compact = c;
        compact->batch = std::min<int64_t>(c.batch, 2);
        compact->kvHeads = std::min<int64_t>(c.kvHeads, 2);
        compact->heads = compact->kvHeads * (c.heads / c.kvHeads);
        compact->valueHeads = 0;
    }
    const auto& reference = compact ? *compact : c;
    const auto expand = [&](auto& values, int64_t heads, int64_t referenceHeads) {
        if(reference.batch == c.batch && referenceHeads == heads)
        {
            return;
        }
        using Vector = std::decay_t<decltype(values)>;
        const auto headElements
            = values.size() / static_cast<size_t>(reference.batch * referenceHeads);
        Vector expanded(static_cast<size_t>(c.batch * heads) * headElements);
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

    // Inputs, and the forward results the backward consumes, rounded to the graph's dtype.
    const int64_t dqk = c.headDim;
    const int64_t dv = c.valueDim();
    Inputs in;
    const auto qCount = static_cast<size_t>(reference.batch * reference.heads * c.seqQ * dqk);
    const auto kCount = static_cast<size_t>(reference.batch * reference.kvHeads * c.seqKv * dqk);
    const auto vCount
        = static_cast<size_t>(reference.batch * reference.valueHeadCount() * c.seqKv * dv);
    const auto oCount = static_cast<size_t>(reference.batch * reference.heads * c.seqQ * dv);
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
        ASSERT_TRUE(!c.bias && !c.padded() && !c.packed && c.dropout == 0
                    && c.poison == BwdPoison::NONE && c.windowLeft < 0 && c.windowRight < 0);
        const auto repeatKeys = [&](std::vector<double>& values, int64_t heads, int64_t width) {
            for(int64_t b = 0; b < reference.batch; ++b)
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
        repeatKeys(in.k, reference.kvHeads, dqk);
        repeatKeys(in.v, reference.valueHeadCount(), dv);
        for(int64_t bh = 0; bh < reference.batch * reference.heads; ++bh)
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
    auto forward = forwardOf(reference, in);
    auto oRounded = widened(roundedTo<T>(forward.o));
    if(c.nanBiasAt.has_value())
    {
        ASSERT_TRUE(c.bias) << "a NaN bias element needs a bias";
        for(int64_t b = 0; b < c.biasBatch(); ++b)
        {
            for(int64_t h = 0; h < c.biasHeads(); ++h)
            {
                const int64_t row = c.biasOverRows ? 0 : c.nanBiasAt->first;
                in.bias[biasAt(c, b, h, row, c.nanBiasAt->second)]
                    = std::numeric_limits<double>::quiet_NaN();
            }
        }
    }
    auto expected
        = backwardOf(reference,
                     in,
                     oRounded,
                     forward.lse,
                     usesFlushAwareReference(packedArchDeviceProperties().gcnArchName, c.dtype));
    expand(in.q, c.heads, reference.heads);
    expand(in.k, c.kvHeads, reference.kvHeads);
    expand(in.v, c.valueHeadCount(), reference.valueHeadCount());
    expand(in.dO, c.heads, reference.heads);
    expand(oRounded, c.heads, reference.heads);
    expand(forward.lse, c.heads, reference.heads);
    expand(expected.dq, c.heads, reference.heads);
    expand(expected.dk, c.kvHeads, reference.kvHeads);
    expand(expected.dv, c.valueHeadCount(), reference.valueHeadCount());
    // The device's K and V hold the poison at the keys no row sees; the reference above read the
    // clean values.
    std::vector<bool> removedK(in.k.size(), false);
    std::vector<bool> removedV(in.v.size(), false);
    if(c.poison != BwdPoison::NONE)
    {
        const auto poisonOut = [&](std::vector<double>& values,
                                   std::vector<bool>& removed,
                                   int64_t heads,
                                   int64_t width) {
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
                            const auto at
                                = static_cast<size_t>(((b * heads + h) * c.seqKv + j) * width + d);
                            values[at] = static_cast<double>(c.poisonValue);
                            removed[at] = true;
                        }
                    }
                }
            }
        };
        if(c.poison != BwdPoison::V)
        {
            poisonOut(in.k, removedK, c.kvHeads, dqk);
        }
        if(c.poison != BwdPoison::K)
        {
            poisonOut(in.v, removedV, c.valueHeadCount(), dv);
        }
        ASSERT_TRUE(std::count(removedK.begin(), removedK.end(), true) > 0
                    || std::count(removedV.begin(), removedV.end(), true) > 0)
            << "the case has no key that no row sees";
    }

    // Each group's buffer holds the tensors that share it; the elements between a view's
    // rows start as zero.
    const auto views = viewsOf(c);
    auto elements = views.groupElements();
    const auto oPitch = ceilToVectorOf(c.dtype, c.valueDim());
    if(c.oPadFill != BwdOPadFill::ZERO)
    {
        // O's buffer reaches past its last logical element, to the end of the last row's pitch,
        // so every row's padding exists on the host and on the device.
        const auto& o = views.o;
        const auto lastRow = o.offset + (o.dims[0] - 1) * o.strides[0]
                             + (o.dims[1] - 1) * o.strides[1] + (o.dims[2] - 1) * o.strides[2];
        elements[o.group] = std::max(elements[o.group], static_cast<size_t>(lastRow + oPitch));
    }
    std::array<std::vector<T>, GROUP_COUNT> hostData;
    for(size_t group = 0; group < GROUP_COUNT; ++group)
    {
        hostData[group].assign(elements[group], T(0.0F));
    }
    scatter(hostData[views.q.group], in.q, views.q);
    scatter(hostData[views.k.group], in.k, views.k);
    scatter(hostData[views.v.group], in.v, views.v);
    scatter(hostData[views.o.group], oRounded, views.o);
    if(c.oPadFill != BwdOPadFill::ZERO)
    {
        fillRowPadding(hostData[views.o.group],
                       views.o,
                       oPitch,
                       c.oPadFill == BwdOPadFill::NAN_VALUE
                           ? std::numeric_limits<float>::quiet_NaN()
                           : std::numeric_limits<float>::infinity());
    }
    scatter(hostData[views.dO.group], in.dO, views.dO);
    std::vector<float> statsHost(elements[views.stats.group], 0.0F);
    {
        // The log-sum-exp through its own strides.
        const auto& view = views.stats;
        size_t next = 0;
        for(int64_t b = 0; b < view.dims[0]; ++b)
        {
            for(int64_t h = 0; h < view.dims[1]; ++h)
            {
                for(int64_t s = 0; s < view.dims[2]; ++s)
                {
                    const auto lse = forward.lse[next++];
                    if(s < view.rowsOf(b))
                    {
                        statsHost[static_cast<size_t>(view.startOf(b) + h * view.strides[1]
                                                      + s * view.strides[2])]
                            = lse;
                    }
                }
            }
        }
    }

    std::vector<std::unique_ptr<DeviceBuffer>> device(GROUP_COUNT);
    for(size_t group = 0; group < GROUP_COUNT; ++group)
    {
        const auto bytes
            = elements[group] * (group == views.stats.group ? sizeof(float) : sizeof(T));
        if(bytes > 0)
        {
            device[group] = std::make_unique<DeviceBuffer>(bytes);
        }
    }
    device[views.q.group]->upload(hostData[views.q.group]);
    if(views.k.group != views.q.group)
    {
        device[views.k.group]->upload(hostData[views.k.group]);
    }
    if(views.v.group != views.q.group)
    {
        device[views.v.group]->upload(hostData[views.v.group]);
    }
    device[views.o.group]->upload(hostData[views.o.group]);
    device[views.dO.group]->upload(hostData[views.dO.group]);
    device[views.stats.group]->upload(statsHost);
    const auto pointerOf = [&](const TensorView& view) {
        return static_cast<char*>(device[view.group]->get())
               + static_cast<size_t>(view.offset) * sizeof(T);
    };
    std::vector<hipdnnPluginDeviceBuffer_t> buffers{{uid::Q, pointerOf(views.q)},
                                                    {uid::K, pointerOf(views.k)},
                                                    {uid::V, pointerOf(views.v)},
                                                    {uid::O, pointerOf(views.o)},
                                                    {uid::DO, pointerOf(views.dO)},
                                                    {uid::STATS, device[views.stats.group]->get()},
                                                    {uid::DQ, pointerOf(views.dq)},
                                                    {uid::DK, pointerOf(views.dk)},
                                                    {uid::DV, pointerOf(views.dv)}};

    const auto biasView = biasViewOf(c);
    std::vector<B> biasHost;
    std::unique_ptr<DeviceBuffer> bias;
    std::unique_ptr<DeviceBuffer> dbias;
    if(c.bias)
    {
        biasHost = stagedBias<B>(c, in.bias);
        bias = std::make_unique<DeviceBuffer>(biasHost.size() * sizeof(B));
        bias->upload(biasHost);
        buffers.push_back({uid::BIAS, bias->get()});
        if(c.dbias)
        {
            dbias = std::make_unique<DeviceBuffer>(biasHost.size() * sizeof(B));
            buffers.push_back({uid::DBIAS, dbias->get()});
        }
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
    // Every launch starts from poisoned gradients, dBias and workspace, so a kernel that leaves
    // an element unwritten, or reads workspace it did not write, fails the case.
    const auto launchOnPoison = [&]() -> bool {
        for(const auto* view : {&views.dq, &views.dk, &views.dv})
        {
            device[view->group]->poison();
        }
        if(dbias)
        {
            dbias->poison();
        }
        if(workspaceBytes > 0 && hipMemset(workspace.get(), 0xFF, workspaceBytes) != hipSuccess)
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
    ASSERT_TRUE(launchOnPoison());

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
        // The buffers the gradients live in, each once, as the first launch left them.
        std::vector<size_t> groups{views.dq.group};
        for(const auto* view : {&views.dk, &views.dv})
        {
            if(std::find(groups.begin(), groups.end(), view->group) == groups.end())
            {
                groups.push_back(view->group);
            }
        }
        std::vector<std::vector<T>> first;
        first.reserve(groups.size());
        for(const auto group : groups)
        {
            first.push_back(device[group]->template download<T>());
        }
        std::vector<B> firstDbias;
        if(dbias)
        {
            firstDbias = dbias->template download<B>();
        }
        int unstable = 0;
        std::string firstMismatch;
        for(int launchIndex = 1; launchIndex < c.repeatLaunches; ++launchIndex)
        {
            ASSERT_TRUE(launchOnPoison());
            std::string mismatch;
            for(size_t i = 0; i < groups.size() && mismatch.empty(); ++i)
            {
                if(const auto at
                   = firstBitwiseMismatch(first[i], device[groups[i]]->template download<T>()))
                {
                    mismatch = "gradient buffer " + std::to_string(groups[i]) + " element "
                               + std::to_string(*at);
                }
            }
            if(dbias && mismatch.empty())
            {
                if(const auto at = firstBitwiseMismatch(firstDbias, dbias->template download<B>()))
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

} // namespace hip_kernel_provider::kernel_ingestor_engine::testing::bwd_device

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_FLYDSL
