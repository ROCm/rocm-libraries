// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <ostream>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

#include <hipdnn_data_sdk/utilities/StringUtil.hpp>
#include <hipdnn_flatbuffers_sdk/data_objects/sdpa_attributes_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/tensor_attributes_generated.h>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/FlatbufferTypeHelpers.hpp>
#include <hipdnn_flatbuffers_sdk/utilities/FlatbufferUtils.hpp>
#include <hipdnn_plugin_sdk/PluginDeviceBuffers.hpp>
#include <hipdnn_plugin_sdk/PluginException.hpp>
#include <hipdnn_plugin_sdk/PluginLogging.hpp>
#include <hipdnn_plugin_sdk/ingestor/Descriptors.hpp>
#include <hipdnn_plugin_sdk/ingestor/IKernelDispatchHandler.hpp>
#include <hipdnn_plugin_sdk/ingestor/KernelDefinition.hpp>
#include <hipdnn_plugin_sdk/ingestor/MatchContext.hpp>
#include <hipdnn_plugin_sdk/ingestor/SavedDispatch.hpp>
#include <hipdnn_plugin_sdk/ingestor/SymbolScope.hpp>

#include "compilation/KpackKernelLoader.hpp"
#include "core/Handle.hpp"
#include "engines/asm_sdpa_engine/plans/SdpaPlanUtils.hpp"
#include "engines/kernel_ingestor_engine/IngestorKernelCode.hpp"
#include "engines/kernel_ingestor_engine/IngestorLaunchRestore.hpp"
#include "engines/kernel_ingestor_engine/IngestorPreparedDispatch.hpp"
#include "engines/kernel_ingestor_engine/packs/AttentionDenseCommon.hpp"
#include "engines/kernel_ingestor_engine/packs/AttentionDropout.hpp"
#include "engines/kernel_ingestor_engine/packs/AttentionDropoutDump.hpp"
#include "engines/kernel_ingestor_engine/packs/PackFeatures.hpp"
#include "engines/kernel_ingestor_engine/packs/SdpaGraphMatch.hpp"

/**
 * @file AttentionDenseNative.cpp
 * @brief The native half hipkernel:Gfx942AttentionDense and hipkernel:Gfx950AttentionDense
 *        share: graph and kernel matching, the kernel signature, dispatch, and the saved
 *        launch values.
 *
 * The kernels are `rocke/library/kernels/gfx942/attention_dense.py` and
 * `rocke/library/kernels/gfx950/attention_dense.py`'s `build_attention_dense`, packaged
 * (kind: rocke -> kpack) for their own arch only. Their applicability rules live only in
 * that Python; this file is where they become enforceable. Each engine's
 * `Gfx9xxAttentionDenseNative.cpp` binds these functions to its AttentionDenseArch and
 * registers them under its own symbols.
 *
 * Every KMD field read here is one both engine manifests declare, except kv_segments,
 * which only gfx942's declares (KV_SEGMENTS_FIELD), and dropout and dropout_mask, which
 * only the dropout catalogs' manifests declare (candidateDropoutForm). The optional features
 * an arch opts into through its descriptor, the LSE (stats) output, the launch grids and the
 * additive bias, are matched, saved and launched here. The KMD field that says whether a
 * candidate has an LSE output or a grid stays in that engine's own file; the additive bias's,
 * which both manifests declare, is read here by candidateAdditiveBias().
 */
namespace hip_kernel_provider::kernel_ingestor_engine::attention_dense
{

using namespace hipdnn_plugin_sdk::ingestor;

namespace
{

// The KMD fields both engines' schemas carry and this file reads. The KMD carries only
// what varies between candidates; a variant that moved a field absent from it would
// collide on the catalog key and the loader would drop one. The metadata's batch and
// sequence lengths are canonical build inputs of a shape-generic kernel and are never
// read here.
constexpr std::string_view DTYPE_FIELD = "dtype";
constexpr std::string_view HEAD_SIZE_FIELD = "head_size";
constexpr std::string_view CAUSAL_FIELD = "causal";
constexpr std::string_view SLIDING_WINDOW_FIELD = "sliding_window";
constexpr std::string_view BLOCK_M_FIELD = "block_m";
constexpr std::string_view BLOCK_N_FIELD = "block_n";
// A split-KV build multiplies the grid's x extent by kv_segments and takes a workspace and
// a combine launch this dispatch does not make. The gfx942 KMD declares it; the gfx950 KMD
// does not and every gfx950 variant is built at 1, so an absent field reads as 1, the one
// value served.
constexpr std::string_view KV_SEGMENTS_FIELD = "kv_segments";
// 1 for a kernel that adds an fp32 bias. Both KMDs declare it with the default 0, which
// completes a record without it.
constexpr std::string_view USE_ADDITIVE_BIAS_FIELD = "use_additive_bias";

/// The largest bias stride and bias element index a launch may use: the kernel takes each
/// stride as an int32_t and addresses the bias with 32-bit element offsets. rocKE states the
/// same bound as ADDITIVE_BIAS_INDEX_LIMIT (an exclusive 2^31) in
/// kernels/common/_attention_additive_bias.py. additiveBiasFor(), the dispatch's bound-token
/// reader (attentionDenseBinding()) and the saved-plan reader all check against this one
/// constant; test_registry_regeneration.py ties it to the rocKE limit.
constexpr int64_t MAX_BIAS_INDEX = std::numeric_limits<int32_t>::max();

// sdpa_graph's single-node SDPA-forward helpers this pack reads the graph with.
using sdpa_graph::BATCH_AXIS;
using sdpa_graph::computesInFloat;
using sdpa_graph::describeOperand;
using sdpa_graph::findTensor;
using sdpa_graph::hasSdpaForwardNode;
using sdpa_graph::HEAD_AXIS;
using sdpa_graph::HEAD_SIZE_AXIS;
using sdpa_graph::problemFor;
using sdpa_graph::SDPA_RANK;
using sdpa_graph::sdpaNode;
using sdpa_graph::SEQ_AXIS;

// Every product of graph-controlled extents goes through this: an unchecked product is
// signed overflow. Every factor here is an extent isWellFormedOperand already held positive.
using pack_features::checkedProduct;

/// The base alignment every dense operand must declare. Both arches' builders declare the
/// q/k/v/o kernel parameters `align=16` (rocke/library/kernels/gfx9{42,50}/attention_dense.py),
/// which lowers to a literal `align 16` LLVM parameter attribute, so the promise is made about
/// the base pointer itself and does not depend on which kernel variant dispatch picks. The
/// backend enforces only the alignment a graph declares, so a graph declaring less would hand
/// the kernel a pointer it has already told LLVM cannot arrive: that is UB, not a fault, so it
/// has to be refused here rather than left to misbehave. 16 is also the schema default, so only
/// a graph that explicitly under-declares is turned away.
constexpr int64_t OPERAND_ALIGNMENT_BYTES = 16;

/// sdpa_graph::isWellFormedOperand, and no ragged offset tensor: a ragged tensor packs the
/// sequences back to back, and the dense kernels index the buffer as (B, S, H, D), so they
/// would read and write past each sequence. The dense packs' own check.
bool isWellFormedOperand(const data_objects::TensorAttributes& tensor)
{
    return sdpa_graph::isWellFormedOperand(tensor)
           && !tensor.ragged_offset_tensor_uid().has_value();
}

// The softmax scales both kernels compute correctly: a chosen margin, not a hardware limit,
// and the range both rocKE runners check (check_dense_scale). gfx950 takes the row max on
// unscaled scores (valid only for scale > 0), folds the scale into an fma whose rounding
// residue grows with the scale, and masks raw scores with a power-of-two sentinel. gfx942
// multiplies the f32 QK accumulator by scale * log2(e), then masks with the finite sentinel
// -1e30 (its attention_dense.py qk_scale, do_mask): a visible score below -1e30 loses the
// row max to a masked key, and a product past FLT_MAX makes s - m = inf - inf = NaN. At 2^4 the
// multiplier is 16 * log2(e) ~= 23.08, and fp16 inputs at D <= 128 give
// |q.k| <= 128 * 65504^2 ~= 5.5e11, so every score stays within ~1.3e13, far inside -1e30.
// bf16 shares f32's exponent range, so no scale bound covers every bf16 input, but a score
// reaches -1e30 only past |q.k| ~= 4.3e28 and FLT_MAX only past ~1.5e37. NaN, ±inf, zero
// and negative scales are outside the range.
bool isSupportedScale(float scale)
{
    return !std::isnan(scale) && scale >= 0x1p-64F && scale <= 0x1p4F;
}

/// The graph decline and saved-plan refusal text for a scale isSupportedScale rejects.
constexpr std::string_view UNSUPPORTED_SCALE_REASON = "is outside the supported [2^-64, 2^4]";

// ---------------------------------------------------------------------------
// Decline logging
//
// hipDNN reports a declined graph to its caller only as "No engine configurations
// available for the graph", so each decline logs its cause at INFO. graph_match runs on
// every catalog miss, so every piece of that work, these helpers included, sits inside
// HIPDNN_PLUGIN_LOG_INFO's argument: the macro tests the level first, and with INFO off
// nothing below is called and no message is built.
// ---------------------------------------------------------------------------

/// The decline head of @p arch's engine for @p cause. A function rather than a braced
/// DeclinedBy, so the logging macro does not split its argument at the comma.
sdpa_graph::DeclinedBy declined(const AttentionDenseArch& arch, std::string_view cause)
{
    return sdpa_graph::DeclinedBy{arch.engineName, cause};
}

/// The kernel's dtype spelling for a graph dtype, or nullopt for one it cannot be built for.
std::optional<std::string> supportedDataTypeName(data_objects::DataType dataType)
{
    if(dataType == data_objects::DataType::BFLOAT16)
    {
        return std::string("BF16");
    }
    if(dataType == data_objects::DataType::HALF)
    {
        return std::string("FP16");
    }
    return std::nullopt;
}

/// Whether a top-left causal window of @p slidingWindow keys leaves the last query rows no
/// key: row q sees (q - W, q], and q - W + 1 >= seqlen_kv once seqlen_q - seqlen_kv >= W.
/// The kernel zeroes such rows, with or without a stats output, and a pack built from it
/// compiles every variant that way, so a graph without stats is served. A graph that binds
/// stats is not yet served: the keyless rows are graded only against an infinite LSE, which
/// no device-site validator compares. A zero window (no window) leaves none. This is the one
/// place the reason is stated; every other site names this function.
bool windowLeavesRowsWithoutKeys(int64_t seqLenQ, int64_t seqLenKv, int64_t slidingWindow)
{
    return slidingWindow > 0 && seqLenQ - seqLenKv >= slidingWindow;
}

/// The decline reason for windowLeavesRowsWithoutKeys, shared by the graph match's log and
/// the saved-plan reader's refusal. @p bindsStats picks the cause: a stats output, or an arch
/// that serves no window.
std::string
    keylessWindowReason(int64_t slidingWindow, int64_t seqLenQ, int64_t seqLenKv, bool bindsStats)
{
    const std::string cause
        = bindsStats ? "not yet supported with a stats output (no device-site check of the "
                       "infinite LSE)"
                     : "this arch serves no sliding window";
    return "sliding_window " + std::to_string(slidingWindow) + " over seqlen_q "
           + std::to_string(seqLenQ) + " and seqlen_kv " + std::to_string(seqLenKv)
           + " leaves the last query rows no key; " + cause;
}

/// head_size is 64 or 128 (AttentionDenseSpec.__post_init__).
bool isSupportedHeadSize(int64_t headSize)
{
    return headSize == 64 || headSize == 128;
}

// The kernel addresses K/V with 32-bit byte offsets and Q/O with 32-bit element offsets. A
// product too large for int64_t is past the limit, so it fails like one that fits and
// exceeds it.
constexpr int64_t OFFSET_LIMIT = 2147483648LL; // 2^31
constexpr int64_t BYTES_PER_ELEMENT = 2; // bf16 and fp16 only

/// Whether K and V are each below 2^31 bytes.
bool kvFitByteOffsets(const AttentionDenseProblem& problem)
{
    const auto kvBytes = checkedProduct(
        {problem.batch, problem.seqLenKv, problem.numKvHeads, problem.headSize, BYTES_PER_ELEMENT});
    return kvBytes.has_value() && *kvBytes < OFFSET_LIMIT;
}

/// Whether Q and O each have fewer than 2^31 elements.
bool qoFitElementOffsets(const AttentionDenseProblem& problem)
{
    const auto qElements
        = checkedProduct({problem.batch, problem.seqLenQ, problem.numQueryHeads, problem.headSize});
    return qElements.has_value() && *qElements < OFFSET_LIMIT;
}

/// The tile a graph-level admission assumes. Both the padding to the tile and the slack of a
/// K/V slab grow with block_n, so block_n 1 is the loosest reach any candidate can have: a
/// graph declined at it is one no candidate could serve. Each candidate then asks again with
/// its own tile (kernelMatches), and prepare() once more.
constexpr int64_t GRAPH_LEVEL_BLOCK_N = 1;

/// @p tensor as the stride predicate sees it. Total: a missing dims or strides vector is an
/// empty one, which the predicate declines as a tensor of another rank.
DenseOperand denseOperandOf(const data_objects::TensorAttributes& tensor)
{
    DenseOperand operand;
    operand.dims
        = hipdnn_flatbuffers_sdk::utilities::convertFlatBufferVectorToStdVector(tensor.dims());
    operand.strides
        = hipdnn_flatbuffers_sdk::utilities::convertFlatBufferVectorToStdVector(tensor.strides());
    // A declared alignment of 0 or less promises nothing about the base address, so the
    // predicate sees it as 1 and declines it (pointer_alignment); as declared, 0 and -16 would
    // pass its multiple-of-16 test. The graph match declines such a tensor first
    // (declaresAlignment), but prepare() also runs for a caller that never matched.
    operand.align = tensor.alignment() > 0 ? tensor.alignment() : int64_t{1};
    operand.isVirtual
        = tensor.virtual_() || hipdnn_flatbuffers_sdk::utilities::isPassByValueTensor(&tensor);
    operand.isRagged = tensor.ragged_offset_tensor_uid().has_value();
    return operand;
}

/// The stride predicate over a graph's four operands, for a candidate tile of block_n
/// @p blockN: the operands' layouts, their declared alignment and the slab rule.
DenseStrideVerdict admitDenseLayout(const AttentionDenseProblem& problem,
                                    int64_t blockN,
                                    const data_objects::TensorAttributes& q,
                                    const data_objects::TensorAttributes& k,
                                    const data_objects::TensorAttributes& v,
                                    const data_objects::TensorAttributes& o)
{
    return denseStridesAdmit(
        denseStrideProblem(problem, blockN),
        {denseOperandOf(q), denseOperandOf(k), denseOperandOf(v), denseOperandOf(o)});
}

/// The strides the four operands declare, extent-1 axes canonicalized, without judging them
/// (denseStridesAdmit does that); nullopt for a tensor without rank-4 strides. Cheap and
/// allocation-free, for the per-candidate match.
std::optional<AttentionDenseStrides> declaredLaunchStrides(const AttentionDenseProblem& problem,
                                                           const data_objects::TensorAttributes& q,
                                                           const data_objects::TensorAttributes& k,
                                                           const data_objects::TensorAttributes& v,
                                                           const data_objects::TensorAttributes& o)
{
    AttentionDenseStrides raw{};
    const std::array<const data_objects::TensorAttributes*, 4> tensors{&q, &k, &v, &o};
    for(std::size_t tensor = 0; tensor < tensors.size(); ++tensor)
    {
        const auto* strides = tensors.at(tensor)->strides();
        if(strides == nullptr || strides->size() != SDPA_RANK)
        {
            return std::nullopt;
        }
        for(std::size_t axis = 0; axis < 3; ++axis)
        {
            raw.at(denseStrideIndex(tensor, axis)) = strides->Get(static_cast<uint32_t>(axis));
        }
    }
    return canonicalDenseStrides(denseStrideProblem(problem, GRAPH_LEVEL_BLOCK_N), raw);
}

/**
 * @brief The layout-versus-body rule: a body that does not read the stride arguments addresses
 *        packed BSHD storage, so it serves the packed strides and no others.
 *
 * The one statement of the rule. The kernel match, prepare() and the saved-plan reader each
 * ask it after the stride predicate has admitted @p strides, and act on the answer their own
 * way: decline the candidate, fault the prepare, or refuse the plan by the stride's name.
 *
 * @param strides          The canonical strides the launch would pass.
 * @param packed           The packed BSHD strides of the same problem, or nullopt when one
 *                         does not fit int64_t (then no layout of it is packed).
 * @param bodyReadsStrides Whether the kernel's body reads the strides.
 * @return The DENSE_STRIDE_NAMES index of the first stride the body would misread, or nullopt
 *         when the body serves @p strides: it reads them, or they are the packed ones.
 */
std::optional<std::size_t> strideTheBodyIgnores(const AttentionDenseStrides& strides,
                                                const std::optional<AttentionDenseStrides>& packed,
                                                bool bodyReadsStrides)
{
    if(bodyReadsStrides)
    {
        return std::nullopt;
    }
    if(!packed.has_value())
    {
        return std::size_t{0};
    }
    for(std::size_t index = 0; index < strides.size(); ++index)
    {
        if(strides.at(index) != packed->at(index))
        {
            return index;
        }
    }
    return std::nullopt;
}

/// The decline detail for stride @p index of @p strides, which a body that does not read the
/// strides would misread: its name and value, and the packed BSHD value where @p packed has one.
std::string packedStrideMismatch(const AttentionDenseStrides& strides,
                                 const std::optional<AttentionDenseStrides>& packed,
                                 std::size_t index)
{
    std::string text
        = std::string(DENSE_STRIDE_NAMES.at(index)) + " is " + std::to_string(strides.at(index));
    if(packed.has_value())
    {
        text += ", where packed BSHD has " + std::to_string(packed->at(index));
    }
    return text;
}

/// The stats tensor's trailing unit axis: [B, H, S_q, 1].
constexpr uint32_t STATS_UNIT_AXIS = 3;

/**
 * @brief Is this the stats tensor the kernel writes: rank 4 with dims [B, Hq, Sq, 1] and
 *        packed strides [Hq * Sq, Sq, 1, any], not virtual, ragged or pass-by-value?
 *
 * The kernel writes row (b, h, s) at element (b * Hq + h) * Sq + s of a FLOAT buffer and
 * takes no stride arguments, so any other layout is written as if it were this one. As in
 * the stride predicate, a unit-extent axis is exempt: its stride multiplies an index that is
 * always 0. The data type is checked separately.
 */
bool isServableStatsTensor(const data_objects::TensorAttributes& stats,
                           const AttentionDenseProblem& problem)
{
    const auto* dims = stats.dims();
    const auto* strides = stats.strides();
    if(dims == nullptr || strides == nullptr || dims->size() != SDPA_RANK
       || strides->size() != SDPA_RANK || stats.virtual_()
       || stats.ragged_offset_tensor_uid().has_value()
       || hipdnn_flatbuffers_sdk::utilities::isPassByValueTensor(&stats))
    {
        return false;
    }
    if(dims->Get(BATCH_AXIS) != problem.batch || dims->Get(HEAD_AXIS) != problem.numQueryHeads
       || dims->Get(SEQ_AXIS) != problem.seqLenQ || dims->Get(STATS_UNIT_AXIS) != 1)
    {
        return false;
    }

    const auto axisOk = [&](uint32_t axis, std::optional<int64_t> expected) {
        return dims->Get(axis) == 1 || (expected.has_value() && strides->Get(axis) == *expected);
    };
    return axisOk(BATCH_AXIS, checkedProduct({problem.numQueryHeads, problem.seqLenQ}))
           && axisOk(HEAD_AXIS, problem.seqLenQ) && axisOk(SEQ_AXIS, 1);
}

/// The largest bias element index a launch reaches: (seqlen_kv - 1) plus, for each
/// leading axis, (extent - 1) * stride, with the problem's batch, query-head and query-row
/// extents. nullopt when a product or the sum overflows int64_t. The kernel addresses the
/// bias with 32-bit element offsets, so a launch needs this at most MAX_BIAS_INDEX.
///
/// Not checkedProduct: that one refuses a non-positive factor, and a broadcast axis has a
/// zero stride (and an extent of 1 makes the other factor zero), both legitimate here.
std::optional<int64_t> largestAdditiveBiasIndex(const AttentionDenseProblem& problem,
                                                const std::array<int32_t, 3>& strides)
{
    const std::array<int64_t, 3> extents{problem.batch, problem.numQueryHeads, problem.seqLenQ};
    int64_t largest = problem.seqLenKv - 1;
    for(size_t axis = 0; axis < extents.size(); ++axis)
    {
        int64_t reach = 0;
        if(__builtin_mul_overflow(extents[axis] - 1, int64_t{strides[axis]}, &reach)
           || __builtin_add_overflow(largest, reach, &largest))
        {
            return std::nullopt;
        }
    }
    return largest;
}

/// The mask the kernel is built for: causal or not, and the window in keys (0 = none).
struct AttentionDenseMask
{
    int64_t causal = 0;
    int64_t slidingWindow = 0;
};

/**
 * @brief The mask the graph asks for, as the kernel spells it, or nullopt for one the
 *        kernel cannot compute.
 *
 * Deprecated causal booleans are merged with the bounds and alignment by
 * asm_sdpa_engine::plan_utils::resolveDiagonalBand, then classified by getMaskType
 * without makeCoveringBoundsUnbound (the Python shape miner does not unbound covering
 * windows either). Both booleans set, invalid bounds, or any band other than unmasked,
 * causal or (where the arch serves one) a causal window, is declined.
 *
 * The kernel's causal clamp and window are anchored TOP-LEFT: key k is visible to query q
 * iff `q - sliding_window < k <= q`. The hipDNN reference keeps k iff
 * `q - left_bound < k <= q + right_bound` (SEM-001), so a causal window of left_bound L
 * is the kernel's sliding_window L. resolveDiagonalBand hands back L - 1, the keys left of
 * the diagonal, and rejects L == 0. Bottom-right alignment coincides with top-left exactly
 * when seqlen_q == seqlen_kv, and is declined otherwise: the kernels build a bottom-right
 * causal mask (causal_bottom_right), but no shipped variant carries one, and neither
 * builds a bottom-right window. A band with a right bound other than 0 is not causal and
 * is declined; this pack ships no lookahead or non-causal window.
 *
 * An arch that serves no window (servesSlidingWindow() false) declines every windowed
 * band: its catalog carries no non-zero sliding_window.
 *
 * A top-left window that leaves the last query rows no key is served: the kernel zeroes
 * them. graphMatches declines it only for a graph that binds stats
 * (windowLeavesRowsWithoutKeys says why). Both packs decline sinks.
 */
std::optional<AttentionDenseMask> maskFor(const data_objects::SdpaAttributes& attributes,
                                          const AttentionDenseProblem& problem,
                                          const AttentionDenseArch& arch)
{
    using asm_sdpa_engine::plan_utils::getMaskType;
    using asm_sdpa_engine::plan_utils::resolveDiagonalBand;
    using PlanMaskType = asm_sdpa_engine::plan_utils::MaskType;

    asm_sdpa_engine::plan_utils::DiagonalBand band{};
    PlanMaskType planMask{};
    try
    {
        band = resolveDiagonalBand(attributes);
        planMask = getMaskType(band.leftBound, band.rightBound, band.alignment);
    }
    catch(const hipdnn_plugin_sdk::HipdnnPluginException& e)
    {
        HIPDNN_PLUGIN_LOG_INFO(declined(arch, "mask") << e.what());
        return std::nullopt;
    }

    const bool sameLengths = problem.seqLenQ == problem.seqLenKv;
    const bool bottomRight = band.alignment == data_objects::DiagonalAlignment::BOTTOM_RIGHT;

    switch(planMask)
    {
    case PlanMaskType::NO_MASK:
        return AttentionDenseMask{0, 0};
    case PlanMaskType::TOP_LEFT_CAUSAL:
        return AttentionDenseMask{1, 0};
    case PlanMaskType::BOTTOM_RIGHT_CAUSAL:
        if(!sameLengths)
        {
            HIPDNN_PLUGIN_LOG_INFO(declined(arch, "mask")
                                   << "bottom-right causal needs seqlen_q == seqlen_kv, got "
                                   << problem.seqLenQ << " and " << problem.seqLenKv
                                   << "; not yet supported by this pack, whose variants are "
                                      "all top-left");
            return std::nullopt;
        }
        return AttentionDenseMask{1, 0};
    case PlanMaskType::SLIDING_WINDOW:
    {
        if(!arch.servesSlidingWindow())
        {
            HIPDNN_PLUGIN_LOG_INFO(declined(arch, "mask")
                                   << "left_bound " << attributes.left_bound().value_or(-1)
                                   << ", right_bound " << attributes.right_bound().value_or(-1)
                                   << " is a window; the kernel is causal or unmasked only and "
                                      "no shipped variant carries a sliding_window");
            return std::nullopt;
        }
        if(band.rightBound != 0 || band.leftBound < 0)
        {
            HIPDNN_PLUGIN_LOG_INFO(declined(arch, "mask")
                                   << "left_bound " << band.leftBound << ", right_bound "
                                   << band.rightBound
                                   << " is not a causal window; the gfx942 and gfx950 kernels "
                                      "implement right_bound 0 windows only");
            return std::nullopt;
        }
        if(bottomRight && !sameLengths)
        {
            HIPDNN_PLUGIN_LOG_INFO(declined(arch, "mask")
                                   << "a bottom-right window needs seqlen_q == seqlen_kv, got "
                                   << problem.seqLenQ << " and " << problem.seqLenKv
                                   << "; the kernel builds top-left windows only");
            return std::nullopt;
        }
        const int64_t window = band.leftBound + 1;
        return AttentionDenseMask{1, window};
    }
    default:
        HIPDNN_PLUGIN_LOG_INFO(declined(arch, "mask") << "mask type " << static_cast<int>(planMask)
                                                      << " is not supported");
        return std::nullopt;
    }
}

/**
 * @brief The graph's additive bias as the kernel reads it, or nullopt (logged) when the
 *        kernel cannot read it.
 *
 * For an arch that serves a bias. hipDNN's attn_mask is an additive bias on the scaled
 * scores. The kernel reads it as fp32 [B|1, Hq|1, Sq|1, Skv] with a unit-stride key axis,
 * indexed by the query head, through one runtime stride per leading axis; an extent-1 axis
 * broadcasts through stride 0. It indexes in i32, so the largest element it can reach must
 * be at most MAX_BIAS_INDEX.
 *
 * Gfx1151WmmaAttentionNative.cpp's biasFor checks the same layout with two differences: it
 * range-checks a broadcast axis's stride before replacing it with 0 (this pack ignores it:
 * a size-1 axis is never stepped along), and it bounds the tensor's byte address where this
 * pack bounds the largest element index the kernel reads (the rocKE kernels index the bias
 * in i32 elements). Merging the two is a follow-up (see the rocKE known_gaps.md).
 */
std::optional<AttentionDenseBias> additiveBiasFor(const MatchContext& context,
                                                  int64_t uid,
                                                  const AttentionDenseProblem& problem,
                                                  const AttentionDenseArch& arch)
{
    const auto* tensor = findTensor(context, uid);
    if(tensor == nullptr || !isWellFormedOperand(*tensor))
    {
        HIPDNN_PLUGIN_LOG_INFO(declined(arch, "attn_mask")
                               << "the attn_mask tensor (uid " << uid
                               << ") must be a rank-4 tensor in the graph with positive "
                                  "extents, not virtual, not ragged and not pass-by-value");
        return std::nullopt;
    }
    const auto* dims = tensor->dims();
    const auto* strides = tensor->strides();
    if(dims->Get(HEAD_SIZE_AXIS) != problem.seqLenKv
       || (problem.seqLenKv > 1 && strides->Get(HEAD_SIZE_AXIS) != 1))
    {
        HIPDNN_PLUGIN_LOG_INFO(declined(arch, "attn_mask")
                               << describeOperand("attn_mask", *tensor)
                               << " must be rank-4 [B|1, Hq|1, Sq|1, Skv] with Skv = "
                               << problem.seqLenKv << " at unit stride");
        return std::nullopt;
    }
    if(tensor->data_type() != data_objects::DataType::FLOAT)
    {
        HIPDNN_PLUGIN_LOG_INFO(declined(arch, "attn_mask")
                               << "attn_mask data type " << tensor->data_type()
                               << " is not supported; the kernel reads an FP32 bias");
        return std::nullopt;
    }

    const std::array<int64_t, 3> extents{problem.batch, problem.numQueryHeads, problem.seqLenQ};
    AttentionDenseBias bias;
    bias.uid = uid;
    for(uint32_t axis = 0; axis < extents.size(); ++axis)
    {
        const int64_t extent = dims->Get(axis);
        const int64_t stride = extent == 1 ? 0 : strides->Get(axis);
        if((extent != 1 && extent != extents[axis]) || stride < 0 || stride > MAX_BIAS_INDEX)
        {
            HIPDNN_PLUGIN_LOG_INFO(declined(arch, "attn_mask")
                                   << describeOperand("attn_mask", *tensor) << " axis " << axis
                                   << " must have extent 1 or " << extents[axis]
                                   << " and a stride in [0, 2^31)");
            return std::nullopt;
        }
        bias.strides[axis] = static_cast<int32_t>(stride);
    }
    const auto maxIndex = largestAdditiveBiasIndex(problem, bias.strides);
    if(!maxIndex.has_value() || *maxIndex > MAX_BIAS_INDEX)
    {
        HIPDNN_PLUGIN_LOG_INFO(declined(arch, "size_limit")
                               << "attn_mask reaches element 2^31 or beyond; the kernel "
                                  "addresses the bias with 32-bit element offsets");
        return std::nullopt;
    }
    return bias;
}

/**
 * @brief The stats output the graph binds -- its uid, or ATTENTION_DENSE_NO_STATS for
 *        none -- or nullopt for a stats request the kernel cannot honour, logged.
 *
 * For an arch that serves stats. The rule is the FlyDSL packs': a stats_tensor_uid is
 * served unless generate_stats is explicitly false, because the references write the LSE
 * whenever the uid is set; generate_stats true without a uid names no tensor to write and
 * is declined (stats_flag). The tensor must be FLOAT (stats_dtype) and laid out as
 * isServableStatsTensor describes (stats_layout). Max and Sum_exp are outputs the kernel
 * cannot write (stats_rowstats).
 */
std::optional<int64_t> statsFor(const MatchContext& context,
                                const data_objects::SdpaAttributes& attributes,
                                const AttentionDenseProblem& problem,
                                const AttentionDenseArch& arch)
{
    if(attributes.max_tensor_uid().has_value() || attributes.sum_exp_tensor_uid().has_value())
    {
        HIPDNN_PLUGIN_LOG_INFO(declined(arch, "stats_rowstats")
                               << "the Max and Sum_exp outputs are not supported; the kernel "
                                  "writes the LSE (stats) only");
        return std::nullopt;
    }

    const auto generateStats = attributes.generate_stats();
    if(!attributes.stats_tensor_uid().has_value())
    {
        if(generateStats.has_value() && generateStats.value())
        {
            HIPDNN_PLUGIN_LOG_INFO(declined(arch, "stats_flag")
                                   << "generate_stats is true, but the node names no stats "
                                      "tensor to write the LSE to");
            return std::nullopt;
        }
        return ATTENTION_DENSE_NO_STATS;
    }

    const int64_t statsUid = attributes.stats_tensor_uid().value();
    if(generateStats.has_value() && !generateStats.value())
    {
        HIPDNN_PLUGIN_LOG_INFO(declined(arch, "stats_flag")
                               << "the node names stats tensor uid " << statsUid
                               << " but sets generate_stats to false");
        return std::nullopt;
    }
    // A negative uid would read back as ATTENTION_DENSE_NO_STATS, or be refused on restore.
    const auto* stats = statsUid < 0 ? nullptr : findTensor(context, statsUid);
    if(stats == nullptr)
    {
        HIPDNN_PLUGIN_LOG_INFO(declined(arch, "stats_layout")
                               << "the node names stats tensor uid " << statsUid
                               << ", which is negative or names no tensor of the graph");
        return std::nullopt;
    }
    if(stats->data_type() != data_objects::DataType::FLOAT)
    {
        HIPDNN_PLUGIN_LOG_INFO(declined(arch, "stats_dtype")
                               << describeOperand("stats", *stats) << " is " << stats->data_type()
                               << "; the kernel writes the LSE as FLOAT (a stats tensor whose "
                                  "data type is left unset takes the graph's io data type)");
        return std::nullopt;
    }
    if(!isServableStatsTensor(*stats, problem))
    {
        HIPDNN_PLUGIN_LOG_INFO(declined(arch, "stats_layout")
                               << describeOperand("stats", *stats)
                               << " is not the tensor the kernel writes: rank 4, dims [B, Hq, "
                                  "Sq, 1] = ["
                               << problem.batch << ", " << problem.numQueryHeads << ", "
                               << problem.seqLenQ
                               << ", 1], packed strides [Hq * Sq, Sq, 1, any] (unit-extent "
                                  "axes exempt), not virtual, ragged or pass-by-value; the "
                                  "kernel takes no stride arguments");
        return std::nullopt;
    }
    return statsUid;
}

/// The head of every error the dense dispatch throws for @p arch.
std::string denseErrorPrefix(const AttentionDenseArch& arch)
{
    return std::string(arch.label) + " attention_dense: ";
}

} // namespace

/**
 * Each decline of a graph with an SDPA-forward node logs its cause at INFO (see
 * sdpa_graph::DeclinedBy); any other graph declines silently. The message is built inside
 * the logging macro, so with INFO off a decline costs the check and nothing more. Both
 * arches run the same checks in the same order, so a graph with several problems reports
 * the same first cause on either, except that a stats output is a decline only on an arch
 * that does not serve stats (gfx950), which reports it where gfx942 binds it.
 */
std::optional<BoundTokens> graphMatches(const MatchContext& context, const AttentionDenseArch& arch)
{
    // --- 1. Node shape. One SDPA-forward node; this engine serves a whole graph.
    const auto* attributesPtr = sdpaNode(context);
    if(attributesPtr == nullptr)
    {
        if(HIPDNN_PLUGIN_LOG_IS_INFO_ENABLED() && hasSdpaForwardNode(context))
        {
            HIPDNN_PLUGIN_LOG_INFO(declined(arch, "node")
                                   << "the graph is not a single SDPA-forward node ("
                                   << context.graph.nodeCount() << " node(s))");
        }
        return std::nullopt;
    }
    // The schema these engines declare for a dropout seed and offset passed by value also
    // admits override-shape graphs; launch arguments are bound from the graph's shapes at
    // prepare, so those are declined.
    if(context.graph.getGraph().is_override_shape_enabled())
    {
        HIPDNN_PLUGIN_LOG_INFO(declined(arch, "override_shape")
                               << "the graph enables override shapes, which this engine does "
                                  "not read");
        return std::nullopt;
    }
    const auto& attributes = *attributesPtr;

    // --- 2. Operands. Q/K/V/O are the four the shipped ABI has pointers for.
    const auto* q = findTensor(context, attributes.q_tensor_uid());
    const auto* k = findTensor(context, attributes.k_tensor_uid());
    const auto* v = findTensor(context, attributes.v_tensor_uid());
    const auto* o = findTensor(context, attributes.o_tensor_uid());
    if(q == nullptr || k == nullptr || v == nullptr || o == nullptr)
    {
        HIPDNN_PLUGIN_LOG_INFO(declined(arch, "operand")
                               << "the SDPA node names a Q, K, V or O uid the graph has no "
                                  "tensor for");
        return std::nullopt;
    }

    // --- 3. Total predicates, before anything indexes an axis.
    for(const auto& [role, tensor] :
        {std::pair{"Q", q}, std::pair{"K", k}, std::pair{"V", v}, std::pair{"O", o}})
    {
        if(!isWellFormedOperand(*tensor))
        {
            HIPDNN_PLUGIN_LOG_INFO(declined(arch, "operand")
                                   << describeOperand(role, *tensor)
                                   << " must be a rank-4 (B, H, S, D) tensor with positive "
                                      "extents, not virtual, not ragged and not pass-by-value");
            return std::nullopt;
        }
        if(!sdpa_graph::declaresAlignment(*tensor, OPERAND_ALIGNMENT_BYTES))
        {
            HIPDNN_PLUGIN_LOG_INFO(
                declined(arch, "alignment")
                << describeOperand(role, *tensor) << " declares " << tensor->alignment()
                << "-byte alignment, which does not guarantee the " << OPERAND_ALIGNMENT_BYTES
                << " these kernels declare on their pointer parameters");
            return std::nullopt;
        }
    }

    // --- 4. Layout is judged at section 6, once the operands agree on their dims: the stride
    // predicate holds each one to the problem's own extents.

    // --- 5. Cross-tensor consistency.
    const auto problem = problemFor(*q, *k);

    if(k->data_type() != problem.dataType || v->data_type() != problem.dataType
       || o->data_type() != problem.dataType)
    {
        HIPDNN_PLUGIN_LOG_INFO(declined(arch, "data_type")
                               << "Q, K, V and O must share one data type, got " << problem.dataType
                               << ", " << k->data_type() << ", " << v->data_type() << ", "
                               << o->data_type());
        return std::nullopt;
    }
    if(!supportedDataTypeName(problem.dataType).has_value())
    {
        HIPDNN_PLUGIN_LOG_INFO(declined(arch, "data_type")
                               << "data type " << problem.dataType
                               << " is not supported; the kernel is built for BFLOAT16 and HALF");
        return std::nullopt;
    }

    // V shares K's base and stride in the builder, so it must share K's shape exactly.
    if(v->dims()->Get(BATCH_AXIS) != problem.batch
       || v->dims()->Get(HEAD_AXIS) != problem.numKvHeads
       || v->dims()->Get(SEQ_AXIS) != problem.seqLenKv
       || v->dims()->Get(HEAD_SIZE_AXIS) != problem.headSize)
    {
        HIPDNN_PLUGIN_LOG_INFO(declined(arch, "shape")
                               << describeOperand("V", *v)
                               << " must have K's batch, heads and sequence and Q's head size; "
                               << describeOperand("K", *k));
        return std::nullopt;
    }
    if(k->dims()->Get(BATCH_AXIS) != problem.batch
       || k->dims()->Get(HEAD_SIZE_AXIS) != problem.headSize)
    {
        HIPDNN_PLUGIN_LOG_INFO(declined(arch, "shape")
                               << describeOperand("K", *k) << " must have Q's batch and head size; "
                               << describeOperand("Q", *q));
        return std::nullopt;
    }
    // O is Q's shape: the epilogue reuses the query base and stride verbatim.
    if(o->dims()->Get(BATCH_AXIS) != problem.batch
       || o->dims()->Get(HEAD_AXIS) != problem.numQueryHeads
       || o->dims()->Get(SEQ_AXIS) != problem.seqLenQ
       || o->dims()->Get(HEAD_SIZE_AXIS) != problem.headSize)
    {
        HIPDNN_PLUGIN_LOG_INFO(declined(arch, "shape")
                               << describeOperand("O", *o) << " must have Q's dims; "
                               << describeOperand("Q", *q));
        return std::nullopt;
    }

    // GQA: the kernel derives its group size by integer division, so a non-divisible
    // pair silently drops heads.
    if(problem.numKvHeads <= 0 || problem.numQueryHeads % problem.numKvHeads != 0)
    {
        HIPDNN_PLUGIN_LOG_INFO(declined(arch, "gqa")
                               << "query heads " << problem.numQueryHeads
                               << " must be a multiple of key/value heads " << problem.numKvHeads);
        return std::nullopt;
    }

    if(!isSupportedHeadSize(problem.headSize))
    {
        HIPDNN_PLUGIN_LOG_INFO(declined(arch, "head_size")
                               << "head size " << problem.headSize
                               << " is not supported; the kernel is built for 64 and 128");
        return std::nullopt;
    }

    // --- 6. 32-bit addressing. K/V bound is bytes, Q/O is elements.
    if(!kvFitByteOffsets(problem))
    {
        HIPDNN_PLUGIN_LOG_INFO(declined(arch, "size_limit")
                               << "K or V is 2^31 bytes or larger; the kernel addresses K/V "
                                  "with 32-bit byte offsets");
        return std::nullopt;
    }
    if(!qoFitElementOffsets(problem))
    {
        HIPDNN_PLUGIN_LOG_INFO(declined(arch, "size_limit")
                               << "Q or O has 2^31 elements or more; the kernel addresses them "
                                  "with 32-bit element offsets");
        return std::nullopt;
    }

    // --- 6b. Layout. The whole-tensor limits above are the spec's own preflight; the stride
    // predicate then holds each operand to the launch-time stride rules (aligned, positive,
    // non-overlapping, base alignment) and to the slab rule, which is what the kernel's
    // 64-bit base and 32-bit offsets are bounded by. It runs at the loosest tile
    // (GRAPH_LEVEL_BLOCK_N): each candidate asks again with its own. Declined causes are the
    // predicate's own reason tokens. Whether a body reads the strides is a question for each
    // candidate (kernelMatches), since every arch has bodies that do; a graph with a bias is
    // the exception, answered at section 8, since no bias body does.
    const auto layout = admitDenseLayout(problem, GRAPH_LEVEL_BLOCK_N, *q, *k, *v, *o);
    if(!layout.ok)
    {
        HIPDNN_PLUGIN_LOG_INFO(declined(arch, denseStrideReasonToken(layout.reason))
                               << layout.detail);
        return std::nullopt;
    }

    // --- 7. The mask. hipDNN has no `causal` boolean; see maskFor, which logs its own
    // declines. The window is bound even when it is zero: kernelMatches compares it
    // against the candidate's sliding_window field, so a variant built with a window is
    // never matched by a graph that asks for a different one or none.
    const auto mask = maskFor(attributes, problem, arch);
    if(!mask.has_value())
    {
        return std::nullopt;
    }

    // --- 8. Every optional attribute this kernel cannot honour, declined explicitly.

    // Additive attention bias: served by an arch whose catalog has bias kernels (additiveBiasFor
    // logs its own declines), over packed operands only; any other arch declines it.
    std::optional<AttentionDenseBias> bias;
    if(const auto maskUid = attributes.attn_mask_tensor_uid(); maskUid.has_value())
    {
        if(!arch.servesBias())
        {
            HIPDNN_PLUGIN_LOG_INFO(declined(arch, "attn_mask")
                                   << "an additive attention mask (attn_mask tensor) is not "
                                      "supported");
            return std::nullopt;
        }
        bias = additiveBiasFor(context, *maskUid, problem, arch);
        if(!bias.has_value())
        {
            return std::nullopt;
        }
        // The bias bodies address packed Q, K, V and O (BIAS_BODIES_READ_STRIDES), so no
        // candidate serves a bias over operands that are not packed BSHD. Declined here, by name:
        // left to the kernel match, each bias candidate would decline it and nothing would say
        // why.
        const auto packed = packedLaunchStrides(denseStrideProblem(problem, GRAPH_LEVEL_BLOCK_N));
        if(const auto ignored
           = strideTheBodyIgnores(layout.strides, packed, BIAS_BODIES_READ_STRIDES);
           ignored.has_value())
        {
            HIPDNN_PLUGIN_LOG_INFO(declined(arch, "attn_mask")
                                   << "an attn_mask is served only over packed BSHD Q, K, V and "
                                      "O: the bias kernels address packed storage and do not "
                                      "read the stride arguments, and "
                                   << packedStrideMismatch(layout.strides, packed, *ignored));
            return std::nullopt;
        }
    }
    // Device-resident scale: the ABI takes `scale` as an f32 kernarg.
    if(attributes.scale_tensor_uid().has_value())
    {
        HIPDNN_PLUGIN_LOG_INFO(declined(arch, "scale_tensor")
                               << "a scale tensor is not supported; the kernel takes the scale "
                                  "as a host value (attn_scale_value)");
        return std::nullopt;
    }
    // varlen: per-batch lengths (seq_len_*) and cumulative lengths (cu_seq_len_*).
    if(attributes.seq_len_q_tensor_uid().has_value()
       || attributes.seq_len_kv_tensor_uid().has_value()
       || attributes.cu_seq_len_q_tensor_uid().has_value()
       || attributes.cu_seq_len_kv_tensor_uid().has_value())
    {
        HIPDNN_PLUGIN_LOG_INFO(declined(arch, "varlen")
                               << "variable sequence lengths (seq_len_q/seq_len_kv or "
                                  "cu_seq_len_q/cu_seq_len_kv tensors) are not implemented in the "
                                  "kernel");
        return std::nullopt;
    }
    // Dropout, served by the kernels built with its form, and its rng_dump, written by the
    // dump kernel after the attention launch.
    const auto dropout = attention_dropout::admitDropout(context, attributes, problem);
    if(!dropout.served())
    {
        HIPDNN_PLUGIN_LOG_INFO(declined(arch, "dropout") << dropout.declineReason);
        return std::nullopt;
    }
    if(const auto dumpProblem = attention_dropout::dropoutDumpProblem(context,
                                                                      attributes,
                                                                      dropout.dropout,
                                                                      problem.batch,
                                                                      problem.numQueryHeads,
                                                                      problem.seqLenQ,
                                                                      problem.seqLenKv);
       !dumpProblem.empty())
    {
        HIPDNN_PLUGIN_LOG_INFO(declined(arch, "dropout_dump") << dumpProblem);
        return std::nullopt;
    }
    // Paged KV.
    if(attributes.page_table_k_tensor_uid().has_value()
       || attributes.page_table_v_tensor_uid().has_value()
       || attributes.max_seq_len_kv().has_value())
    {
        HIPDNN_PLUGIN_LOG_INFO(declined(arch, "paged_kv")
                               << "paged K/V (page tables or max_seq_len_kv) is not "
                                  "implemented in the kernel");
        return std::nullopt;
    }
    // Block-sparse, and attention SINKS.
    if(attributes.block_mask_tensor_uid().has_value())
    {
        HIPDNN_PLUGIN_LOG_INFO(declined(arch, "block_mask") << "a block mask is not supported");
        return std::nullopt;
    }
    if(attributes.sink_token_tensor_uid().has_value())
    {
        HIPDNN_PLUGIN_LOG_INFO(declined(arch, "sinks")
                               << "attention sinks (sink_token tensor) are not yet supported "
                                  "by this pack (a follow-up)");
        return std::nullopt;
    }
    // FP8 quantization.
    if(attributes.descale_q_tensor_uid().has_value()
       || attributes.descale_k_tensor_uid().has_value()
       || attributes.descale_v_tensor_uid().has_value()
       || attributes.descale_s_tensor_uid().has_value()
       || attributes.scale_s_tensor_uid().has_value() || attributes.scale_o_tensor_uid().has_value()
       || attributes.amax_s_tensor_uid().has_value() || attributes.amax_o_tensor_uid().has_value())
    {
        HIPDNN_PLUGIN_LOG_INFO(declined(arch, "fp8")
                               << "FP8 scaling tensors (descale, scale or amax) are not "
                                  "supported");
        return std::nullopt;
    }
    // Auxiliary softmax outputs. An arch that serves stats binds the LSE output (statsFor
    // logs its own declines); any other declines every one of them. For the latter,
    // generate_stats is optional<bool> and an explicit false with no stats uid is fine.
    int64_t statsUid = ATTENTION_DENSE_NO_STATS;
    if(arch.servesStats())
    {
        const auto stats = statsFor(context, attributes, problem, arch);
        if(!stats.has_value())
        {
            return std::nullopt;
        }
        statsUid = *stats;
    }
    else if(attributes.stats_tensor_uid().has_value() || attributes.max_tensor_uid().has_value()
            || attributes.sum_exp_tensor_uid().has_value()
            || (attributes.generate_stats().has_value() && attributes.generate_stats().value()))
    {
        HIPDNN_PLUGIN_LOG_INFO(declined(arch, "stats")
                               << "softmax statistics outputs (stats, max, sum_exp or "
                                  "generate_stats) are not supported");
        return std::nullopt;
    }
    // A window that leaves the last query rows no key is served, but not with a stats
    // output: windowLeavesRowsWithoutKeys says why.
    if(statsUid != ATTENTION_DENSE_NO_STATS
       && windowLeavesRowsWithoutKeys(problem.seqLenQ, problem.seqLenKv, mask->slidingWindow))
    {
        HIPDNN_PLUGIN_LOG_INFO(
            declined(arch, "mask") << keylessWindowReason(
                mask->slidingWindow, problem.seqLenQ, problem.seqLenKv, /*bindsStats=*/true));
        return std::nullopt;
    }
    // ALiBi slopes and padding masks.
    if(attributes.alibi_mask())
    {
        HIPDNN_PLUGIN_LOG_INFO(declined(arch, "alibi_mask") << "alibi_mask is not supported");
        return std::nullopt;
    }
    if(attributes.padding_mask())
    {
        HIPDNN_PLUGIN_LOG_INFO(declined(arch, "padding_mask") << "padding_mask is not supported");
        return std::nullopt;
    }
    // mma_core_mode is the MMA operand precision. This kernel's MFMA operands are the
    // graph's own fp16/bf16 inputs, so UNSET (the provider's choice), HALF and BFLOAT16
    // describe what it runs. The mode is not compared with the graph dtype: HALF is
    // accepted on bf16 graphs too, because the cuDNN-compat shim writes HALF whenever the
    // caller leaves the field unset. An allow-list, so an enum value added later declines
    // until judged.
    const auto mmaCoreMode = attributes.mma_core_mode();
    if(mmaCoreMode != data_objects::DataType::UNSET && mmaCoreMode != data_objects::DataType::HALF
       && mmaCoreMode != data_objects::DataType::BFLOAT16)
    {
        HIPDNN_PLUGIN_LOG_INFO(declined(arch, "mma_core_mode")
                               << "mma_core_mode " << mmaCoreMode
                               << " is not supported; the kernel runs HALF or BFLOAT16 MFMA");
        return std::nullopt;
    }
    // The kernel accumulates and keeps the softmax statistics in FLOAT.
    if(!computesInFloat(context))
    {
        HIPDNN_PLUGIN_LOG_INFO(declined(arch, "compute_data_type")
                               << "compute data type "
                               << context.graph.getNodeWrapper(0).computeDataType()
                               << " is not supported; the kernel accumulates in FLOAT");
        return std::nullopt;
    }
    // `implementation` is an execution-strategy hint. AUTO leaves the choice to the provider.
    if(attributes.implementation() != data_objects::AttentionImplementation::AUTO)
    {
        HIPDNN_PLUGIN_LOG_INFO(declined(arch, "implementation")
                               << "implementation hint " << attributes.implementation()
                               << " is not supported; only AUTO is");
        return std::nullopt;
    }

    // The softmax scale is an f32 launch argument. An absent attn_scale_value means 1.0,
    // cuDNN's default: its SDPA node multiplies by attn_scale only when one is set. It is
    // resolved here, once, and prepare() launches with the bound value.
    const float scale = attributes.attn_scale_value().value_or(1.0F);
    if(!isSupportedScale(scale))
    {
        HIPDNN_PLUGIN_LOG_INFO(declined(arch, "scale")
                               << "attn_scale " << scale << " " << UNSUPPORTED_SCALE_REASON);
        return std::nullopt;
    }

    BoundTokens bound;
    bound[std::string(arch.tokens.q)] = attributes.q_tensor_uid();
    bound[std::string(arch.tokens.k)] = attributes.k_tensor_uid();
    bound[std::string(arch.tokens.v)] = attributes.v_tensor_uid();
    bound[std::string(arch.tokens.o)] = attributes.o_tensor_uid();
    bound[std::string(arch.tokens.causal)] = mask->causal;
    bound[std::string(arch.tokens.slidingWindow)] = mask->slidingWindow;
    int32_t scaleBits = 0;
    static_assert(sizeof(scaleBits) == sizeof(scale), "float must be 32-bit to round-trip");
    std::memcpy(&scaleBits, &scale, sizeof(scale));
    bound[std::string(arch.tokens.scaleBits)] = static_cast<int64_t>(scaleBits);
    if(arch.servesStats())
    {
        bound[std::string(arch.tokens.stats)] = statsUid;
    }
    attention_dropout::bindDropoutTokens(bound, arch.tokens.dropout, dropout.dropout, attributes);
    if(arch.servesBias())
    {
        bound[std::string(arch.tokens.bias)] = int64_t{bias.has_value() ? 1 : 0};
        if(bias.has_value())
        {
            bound[std::string(arch.tokens.biasUid)] = bias->uid;
            bound[std::string(arch.tokens.biasStrideBatch)]
                = static_cast<int64_t>(bias->strides[0]);
            bound[std::string(arch.tokens.biasStrideHead)] = static_cast<int64_t>(bias->strides[1]);
            bound[std::string(arch.tokens.biasStrideQuery)]
                = static_cast<int64_t>(bias->strides[2]);
        }
    }
    return bound;
}

namespace
{

/// Re-reads the bindings a match established.
AttentionDenseBinding attentionDenseBinding(const BoundTokens& bound,
                                            const AttentionDenseArch& arch)
{
    const auto read = [&bound, &arch](std::string_view token) {
        const auto value = hipdnn_plugin_sdk::ingestor::tryGetBoundInt(bound, token);
        if(!value.has_value())
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
                std::string(arch.label) + " attention_dense dispatch is missing bound token '"
                    + std::string(token) + "', or it does not hold an integer");
        }
        return *value;
    };

    AttentionDenseBinding binding;
    binding.q = read(arch.tokens.q);
    binding.k = read(arch.tokens.k);
    binding.v = read(arch.tokens.v);
    binding.o = read(arch.tokens.o);
    binding.causal = read(arch.tokens.causal);
    binding.slidingWindow = read(arch.tokens.slidingWindow);

    const auto scaleBits = static_cast<int32_t>(read(arch.tokens.scaleBits));
    std::memcpy(&binding.scale, &scaleBits, sizeof(binding.scale));
    if(arch.servesStats())
    {
        binding.stats = read(arch.tokens.stats);
    }
    if(arch.servesBias() && read(arch.tokens.bias) != 0)
    {
        // graph_match binds strides in [0, MAX_BIAS_INDEX] (the message's [0, 2^31));
        // re-checked so a wrapped kernarg cannot reach the kernel from a binding graph_match
        // did not produce.
        const auto readStride = [&read, &arch](std::string_view token) {
            const int64_t value = read(token);
            if(value < 0 || value > MAX_BIAS_INDEX)
            {
                throw hipdnn_plugin_sdk::HipdnnPluginException(
                    HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
                    std::string(arch.label) + " attention_dense dispatch: bound token '"
                        + std::string(token) + "' is outside [0, 2^31)");
            }
            return static_cast<int32_t>(value);
        };
        AttentionDenseBias bias;
        bias.uid = read(arch.tokens.biasUid);
        bias.strides = {readStride(arch.tokens.biasStrideBatch),
                        readStride(arch.tokens.biasStrideHead),
                        readStride(arch.tokens.biasStrideQuery)};
        binding.bias = bias;
    }

    std::tie(binding.dropout, binding.dropoutDump) = attention_dropout::readDropoutTokens(
        arch.tokens.dropout, read, std::string(arch.label) + " attention_dense");
    return binding;
}

bool tileDivides(const AttentionDenseTile& tile, const AttentionDenseProblem& problem)
{
    return problem.seqLenQ % tile.blockM == 0 && problem.seqLenKv % tile.blockN == 0;
}

} // namespace

std::optional<int64_t> integerMetadata(const KernelDefinition& kernel, std::string_view field)
{
    const auto it = kernel.metadata.find(std::string(field));
    if(it == kernel.metadata.end())
    {
        return std::nullopt;
    }
    const auto* value = std::get_if<int64_t>(&it->second);
    if(value == nullptr)
    {
        return std::nullopt;
    }
    return *value;
}

std::optional<std::string> stringMetadata(const KernelDefinition& kernel, std::string_view field)
{
    const auto it = kernel.metadata.find(std::string(field));
    if(it == kernel.metadata.end())
    {
        return std::nullopt;
    }
    const auto* value = std::get_if<std::string>(&it->second);
    if(value == nullptr)
    {
        return std::nullopt;
    }
    return *value;
}

bool AttentionDenseArch::readsStrides(const KernelDefinition& kernel) const
{
    // A record that adds a bias reads the strides only if the bias bodies do
    // (BIAS_BODIES_READ_STRIDES); one whose bias field is malformed is not assumed to.
    if(servesBias())
    {
        const auto addsBias = candidateAddsBias(kernel);
        if(!addsBias.has_value() || (*addsBias && !BIAS_BODIES_READ_STRIDES))
        {
            return false;
        }
    }
    return candidateReadsStrides(kernel);
}

std::optional<bool> candidateAdditiveBias(const KernelDefinition& kernel)
{
    const auto it = kernel.metadata.find(std::string(USE_ADDITIVE_BIAS_FIELD));
    if(it == kernel.metadata.end())
    {
        return false;
    }
    const auto* value = std::get_if<int64_t>(&it->second);
    if(value == nullptr || (*value != 0 && *value != 1))
    {
        return std::nullopt;
    }
    return *value == 1;
}

void requireBiasBindingMatchesContract(const AttentionDenseBinding& binding,
                                       const AttentionDenseContract& contract,
                                       std::string_view archLabel,
                                       std::string_view kernelName)
{
    const bool contractAddsBias = addsBias(contract.abi);
    if(binding.bias.has_value() == contractAddsBias)
    {
        return;
    }
    const std::string where = std::string(archLabel) + " attention_dense: kernel '"
                              + std::string(kernelName) + "' is prepared under "
                              + std::string(contract.symbol) + ", which ";
    throw hipdnn_plugin_sdk::HipdnnPluginException(
        HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
        binding.bias.has_value()
            ? where + "passes no bias arguments, but the plan binds an additive bias (uid "
                  + std::to_string(binding.bias->uid) + "): the kernel would ignore it"
            : where + "passes a bias pointer and strides, but the plan binds no additive bias");
}

namespace
{

/// The buffers denseOutputOverlapsInput and denseStatsOverlapsOperand report, by the index they
/// report them with (Q, K, V, O, then DENSE_BIAS_BUFFER), as the refusals name them.
constexpr std::array<std::string_view, DENSE_BIAS_BUFFER + 1> DENSE_BUFFER_NAMES{
    "query input", "key input", "value input", "output", "additive bias"};

/// The base addresses of Q, K, V and O, in that order.
std::array<std::uintptr_t, 4> operandBases(const std::array<const void*, 4>& operands)
{
    std::array<std::uintptr_t, 4> bases{};
    for(std::size_t tensor = 0; tensor < bases.size(); ++tensor)
    {
        bases.at(tensor) = reinterpret_cast<std::uintptr_t>(operands.at(tensor));
    }
    return bases;
}

/// The (batch, query head, query row) element strides of the bias @p launch binds, or nullopt
/// for a launch that binds none.
std::optional<std::array<int64_t, 3>> boundBiasStrides(const AttentionDenseLaunchInputs& launch)
{
    if(!launch.binding.bias.has_value())
    {
        return std::nullopt;
    }
    const auto& strides = launch.binding.bias->strides;
    return std::array<int64_t, 3>{strides.at(0), strides.at(1), strides.at(2)};
}

} // namespace

void requireOutputDisjointFromInputs(const AttentionDenseLaunchInputs& launch,
                                     const std::array<const void*, 4>& operands,
                                     const void* bias,
                                     std::string_view archLabel)
{
    const auto shared
        = denseOutputOverlapsInput(denseStrideProblem(launch.problem, launch.binding.blockN),
                                   launch.binding.strides,
                                   operandBases(operands),
                                   reinterpret_cast<std::uintptr_t>(bias),
                                   boundBiasStrides(launch));
    if(!shared.has_value())
    {
        return;
    }
    throw hipdnn_plugin_sdk::HipdnnPluginException(
        HIPDNN_PLUGIN_STATUS_BAD_PARAM,
        std::string(archLabel) + " attention_dense: the output shares memory with the "
            + std::string(DENSE_BUFFER_NAMES.at(*shared))
            + "; the kernel writes the output while other workgroups still read the "
              "inputs, so it would give a wrong result. Give the output storage of its own");
}

void requireStatsDisjointFromOperands(const AttentionDenseLaunchInputs& launch,
                                      const std::array<const void*, 4>& operands,
                                      const void* lse,
                                      const void* bias,
                                      std::string_view archLabel)
{
    const auto shared
        = denseStatsOverlapsOperand(denseStrideProblem(launch.problem, launch.binding.blockN),
                                    launch.binding.strides,
                                    operandBases(operands),
                                    reinterpret_cast<std::uintptr_t>(lse),
                                    reinterpret_cast<std::uintptr_t>(bias),
                                    boundBiasStrides(launch));
    if(!shared.has_value())
    {
        return;
    }
    throw hipdnn_plugin_sdk::HipdnnPluginException(
        HIPDNN_PLUGIN_STATUS_BAD_PARAM,
        std::string(archLabel) + " attention_dense: the stats output shares memory with the "
            + std::string(DENSE_BUFFER_NAMES.at(*shared))
            + "; the kernel writes the LSE while other workgroups still read the inputs and "
              "write the output, so it would give a wrong result. Give the stats output storage "
              "of its own");
}

AttentionDenseGridShape gridShape(const AttentionDenseLaunchInputs& launch)
{
    AttentionDenseGridShape shape;
    shape.batch = launch.problem.batch;
    shape.seqLenQ = launch.problem.seqLenQ;
    shape.seqLenKv = launch.problem.seqLenKv;
    shape.numQueryHeads = launch.problem.numQueryHeads;
    shape.numKvHeads = launch.problem.numKvHeads;
    shape.blockM = launch.blockM;
    shape.causal = launch.binding.causal != 0;
    shape.slidingWindow = launch.binding.slidingWindow;
    return shape;
}

std::optional<AttentionDenseTile> candidateTile(const KernelDefinition& kernel,
                                                const AttentionDenseArch& arch)
{
    const auto headSize = integerMetadata(kernel, HEAD_SIZE_FIELD);
    const auto blockM = integerMetadata(kernel, BLOCK_M_FIELD);
    const auto blockN = integerMetadata(kernel, BLOCK_N_FIELD);
    if(!headSize.has_value() || !blockM.has_value() || !blockN.has_value()
       || !arch.isSupportedTile(*headSize, *blockM, *blockN))
    {
        return std::nullopt;
    }
    return AttentionDenseTile{*blockM, *blockN};
}

namespace
{

/// Whether @p kernel, built for @p tile, addresses the graph's operands correctly: the K and
/// V slabs fit its own block_n reach, and a layout other than packed BSHD meets a body that
/// reads the strides. Total: an operand without rank-4 strides is not served.
bool candidateServesLayout(const MatchContext& context,
                           const data_objects::SdpaAttributes& attributes,
                           const AttentionDenseProblem& problem,
                           const AttentionDenseTile& tile,
                           const KernelDefinition& kernel,
                           const AttentionDenseArch& arch)
{
    const auto* q = findTensor(context, attributes.q_tensor_uid());
    const auto* k = findTensor(context, attributes.k_tensor_uid());
    const auto* v = findTensor(context, attributes.v_tensor_uid());
    const auto* o = findTensor(context, attributes.o_tensor_uid());
    if(q == nullptr || k == nullptr || v == nullptr || o == nullptr)
    {
        return false;
    }
    const auto strides = declaredLaunchStrides(problem, *q, *k, *v, *o);
    if(!strides.has_value())
    {
        return false;
    }
    for(const std::size_t tensor : {std::size_t{1}, std::size_t{2}})
    {
        if(!denseKvSlabFits(problem.seqLenKv,
                            strides->at(denseStrideIndex(tensor, 2)),
                            problem.headSize,
                            tile.blockN))
        {
            return false;
        }
    }
    const auto packed = packedLaunchStrides(denseStrideProblem(problem, tile.blockN));
    return !strideTheBodyIgnores(*strides, packed, arch.readsStrides(kernel)).has_value();
}

} // namespace

/**
 * Only shape-generic candidates are served. A ragged build bakes its exact shape and pads
 * boundary tiles on-chip; neither catalog ships one, and one arriving from elsewhere is
 * declined even at its authored shape rather than matched on metadata equality. So is a
 * split-KV build (kv_segments other than 1), whose grid and combine launch dispatch does
 * not reproduce.
 *
 * A served candidate receives batch, both sequence lengths and both head counts as
 * runtime kernel arguments, so one binary serves any valid shape for the same
 * dtype/head size/mask/window; the metadata's shape fields are canonical build inputs and
 * are not compared, and no arch's catalog carries head counts to compare.
 *
 * Divisibility is against the candidate's OWN tile -- `Sq % block_m == 0` and
 * `Skv % block_n == 0` -- so one graph can admit some tiles of a cohort and not others.
 * That is all a candidate's window adds: a block that sees no key tile is not checked here.
 *
 * On an arch that serves stats, LSE is baked at compile time: a candidate that writes it
 * takes a trailing lse_ptr and serves exactly the graphs that bind a stats output, and
 * one that does not serves exactly the graphs that bind none.
 *
 * Dropout is baked at compile time too: a graph with dropout pairs only with a candidate
 * built with its form, and a graph without with a candidate built without, since the
 * kernels' arguments and results differ.
 *
 * On an arch that serves a bias, the same holds for the bias: a candidate that adds it takes
 * the bias pointer and strides and serves exactly the graphs that carry an attn_mask, and
 * one that does not serves exactly the graphs that carry none.
 *
 * On an arch that serves grids, the candidate's launch grid must be legal at the graph's
 * shape (AttentionDensePersistent.hpp gridIllegality): hq_minor_swz or xcd_local at a head
 * count that is not a multiple of the XCD count, or a persistent decode past its
 * fast-division bound, is declined so another grid serves the graph.
 *
 * The operands' layout was admitted by graphMatches at the loosest tile. Here the K/V slab
 * rule is asked again with the candidate's own block_n (its reach past the data grows with
 * the tile), and a graph whose operands are not packed BSHD is served only by a candidate
 * whose body reads the strides (AttentionDenseArch::readsStrides); every other
 * candidate addresses packed storage. No bias body reads them, so the graph match has already
 * declined a bias graph whose operands are not packed; the check here still holds for it.
 */
bool kernelMatches(const MatchContext& context,
                   const BoundTokens& bound,
                   const KernelDefinition& kernel,
                   const AttentionDenseArch& arch)
{
    const auto* attributesPtr = sdpaNode(context);
    if(attributesPtr == nullptr)
    {
        return false;
    }
    const auto& attributes = *attributesPtr;

    const auto* q = findTensor(context, attributes.q_tensor_uid());
    const auto* k = findTensor(context, attributes.k_tensor_uid());
    if(q == nullptr || k == nullptr)
    {
        return false;
    }
    const auto problem = problemFor(*q, *k);

    // Before any comparison that could divide by it.
    const auto tile = candidateTile(kernel, arch);
    if(!tile.has_value())
    {
        return false;
    }

    const auto ragged = integerMetadata(kernel, RAGGED_FIELD);
    if(!ragged.has_value() || *ragged != 0)
    {
        return false;
    }

    const auto kvSegments = kernel.metadata.find(std::string(KV_SEGMENTS_FIELD));
    if(kvSegments != kernel.metadata.end())
    {
        const auto* segments = std::get_if<int64_t>(&kvSegments->second);
        if(segments == nullptr || *segments != 1)
        {
            return false;
        }
    }

    const auto dataTypeName = supportedDataTypeName(problem.dataType);
    if(!dataTypeName.has_value()
       || kernel.getStringMetadata(std::string(DTYPE_FIELD)) != *dataTypeName)
    {
        return false;
    }

    const auto intField
        = [&kernel](std::string_view field) { return kernel.getIntMetadata(std::string(field)); };

    if(intField(HEAD_SIZE_FIELD) != problem.headSize)
    {
        return false;
    }

    const auto causal = hipdnn_plugin_sdk::ingestor::tryGetBoundInt(bound, arch.tokens.causal);
    if(!causal.has_value() || intField(CAUSAL_FIELD) != *causal)
    {
        return false;
    }

    // Sliding window: the KV-loop bound (and, where served, the window mask) is baked at
    // compile time.
    const auto slidingWindow
        = hipdnn_plugin_sdk::ingestor::tryGetBoundInt(bound, arch.tokens.slidingWindow);
    if(!slidingWindow.has_value() || intField(SLIDING_WINDOW_FIELD) != *slidingWindow)
    {
        return false;
    }

    if(arch.servesStats())
    {
        const auto stats = hipdnn_plugin_sdk::ingestor::tryGetBoundInt(bound, arch.tokens.stats);
        const auto writesLse = arch.candidateWritesLse(kernel);
        if(!stats.has_value() || !writesLse.has_value()
           || *writesLse != (*stats != ATTENTION_DENSE_NO_STATS))
        {
            return false;
        }
    }

    if(!attention_dropout::candidateServesDropout(bound, arch.tokens.dropout, kernel))
    {
        return false;
    }

    // A bias graph needs a bias candidate and a plain graph a plain one: the scores and the
    // kernel arguments differ.
    if(arch.servesBias())
    {
        const auto bias = hipdnn_plugin_sdk::ingestor::tryGetBoundInt(bound, arch.tokens.bias);
        const auto addsBias = arch.candidateAddsBias(kernel);
        if(!bias.has_value() || !addsBias.has_value() || *addsBias != (*bias != 0))
        {
            return false;
        }
        // No dense contract carries both, and a dropout contract would drop the bias
        // arguments, so a record of both forms serves nothing.
        if(*addsBias
           && attention_dropout::candidateDropoutForm(kernel)
                  != std::optional<attention_dropout::DropoutForm>{
                      attention_dropout::DropoutForm::NONE})
        {
            return false;
        }
    }

    // No per-block check here: a block that sees no key tile runs a zero-trip key loop and the
    // kernel zeroes its rows. A graph that binds stats and has such rows is declined by the
    // graph match (windowLeavesRowsWithoutKeys says why), before any candidate is matched.
    if(!tileDivides(*tile, problem))
    {
        return false;
    }

    if(!candidateServesLayout(context, attributes, problem, *tile, kernel, arch))
    {
        return false;
    }

    if(arch.servesGrids())
    {
        const auto grid = arch.candidateGrid(kernel);
        if(!grid.has_value())
        {
            return false;
        }
        AttentionDenseLaunchInputs launch;
        launch.problem = problem;
        launch.blockM = tile->blockM;
        launch.binding.causal = *causal;
        launch.binding.slidingWindow = *slidingWindow;
        if(gridIllegality(*grid, gridShape(launch)).has_value())
        {
            return false;
        }
    }
    return true;
}

namespace
{

// ---------------------------------------------------------------------------
// Dispatch
// ---------------------------------------------------------------------------

/// The saved stats uid as restore's selector reads it, before any value is checked. An
/// absent or non-integer value selects the argument list without lse_ptr; the reader
/// refuses it afterwards.
int64_t savedStatsUidSelector(const SavedLaunchInputs& inputs)
{
    const auto found = inputs.values.find(std::string(STATS_UID_VALUE));
    const auto* uid = found == inputs.values.end() ? nullptr : std::get_if<int64_t>(&found->second);
    return uid == nullptr ? ATTENTION_DENSE_NO_STATS : *uid;
}

/// The saved grid as restore's selector reads it, before any value is checked: the
/// persistent grid at the saved decode when `grid_order` is `persistent` and
/// `persist_decode` names a runtime decode, else the qb_minor grid (every non-persistent
/// order takes the same arguments). Anything malformed is refused by the reader afterwards.
AttentionDenseGrid savedGridSelector(const SavedLaunchInputs& inputs)
{
    const auto savedString = [&inputs](std::string_view name) -> std::string {
        const auto found = inputs.values.find(std::string(name));
        const auto* value
            = found == inputs.values.end() ? nullptr : std::get_if<std::string>(&found->second);
        return value == nullptr ? std::string() : *value;
    };
    AttentionDenseGrid grid;
    const auto decode = parsePersistDecode(savedString(PERSIST_DECODE_VALUE));
    if(parseGridOrder(savedString(GRID_ORDER_VALUE)) == AttentionDenseGridOrder::PERSISTENT
       && decode.has_value())
    {
        grid.order = AttentionDenseGridOrder::PERSISTENT;
        grid.decode = *decode;
    }
    return grid;
}

} // namespace

/// The kernel signature a contract's launch passes, for a kernel on @p grid that writes LSE
/// (@p writesLse) or not, and draws or reads dropout of @p dropout's form or none.
///
/// RUNTIME_STRIDES is the form every plain kernel in both catalogs takes; RUNTIME_HEAD_COUNTS
/// is the form of plain kernels built before the strides became runtime arguments, and
/// BAKED_HEAD_COUNTS the 8-argument form of kernels built before the head counts did.
/// RUNTIME_HEAD_COUNTS_WITH_BIAS is RUNTIME_HEAD_COUNTS plus the bias pointer and its three
/// strides, appended after everything else, lse_ptr included (14 arguments on a plain grid
/// kernel), and RUNTIME_STRIDES_WITH_BIAS is RUNTIME_STRIDES with those four before the twelve
/// strides. A kernel on the persistent grid (gfx942 only) takes a `<d>_magic`, `<d>_shift` i32
/// pair per fast-division divisor of its decode after the shape (runtime_kernarg_fields), 14
/// or 16 arguments; a non-persistent order takes none. An emit_lse kernel (gfx942 only) takes
/// one more argument, lse_ptr, after them. A dropout kernel then takes its form's block, in
/// rocKE's order (`DROPOUT_PARAMS` and `DROPOUT_MASK_PARAMS` of
/// kernels/common/_attention_dropout.py), before any bias arguments and the strides. Under
/// RUNTIME_STRIDES the twelve DENSE_STRIDE_NAMES i32 strides follow last of all: 22, 23, 26,
/// 27, 28 or 29 arguments without dropout. use_sinks=False everywhere, so there is no sink_ptr
/// slot.
///
/// NAMES ARE LOAD-BEARING. requireSignatureMatch compares kind and size always, but names
/// only when BOTH sides carry one. Kind and size alone cannot tell the four pointers
/// apart, nor `scale` (f32) from `batch` (i32) -- both are by_value/4 -- so without names
/// an operand permutation passes the check and the kernel reads the wrong buffers with no
/// error and no status code. hkp_pack lowers the recorded names out of the rocKE builder's
/// own parameter list, so keep these spellings identical to the Python
/// (kernels/gfx9xx/attention_dense.py, the attention_dense_signature parameter list); a
/// divergence here fails every dispatch rather than silently weakening the check. The dense
/// signature tests check every form against the one rocKE declares, generated from rocKE at
/// build time (tests/.../packs/RockeKernelSignatures.hpp).
///
/// Offsets mirror the packed kernarg layout. They are not compared -- they exist so the
/// mismatch diagnostic prints the real layout beside the recorded one instead of ten
/// zeroes that read as data.
std::vector<KernelArgument> kernelSignature(AttentionDenseAbi abi,
                                            const AttentionDenseGrid& grid,
                                            bool writesLse,
                                            attention_dropout::DropoutForm dropout)
{
    constexpr auto PTR = static_cast<uint32_t>(sizeof(void*));
    constexpr auto I32 = static_cast<uint32_t>(sizeof(int32_t));
    constexpr auto F32 = static_cast<uint32_t>(sizeof(float));

    std::vector<KernelArgument> signature{KernelArgument{"global_buffer", PTR, 0, "q_ptr"},
                                          KernelArgument{"global_buffer", PTR, 8, "k_ptr"},
                                          KernelArgument{"global_buffer", PTR, 16, "v_ptr"},
                                          KernelArgument{"global_buffer", PTR, 24, "o_ptr"},
                                          KernelArgument{"by_value", F32, 32, "scale"},
                                          KernelArgument{"by_value", I32, 36, "batch"},
                                          KernelArgument{"by_value", I32, 40, "seqlen_q"},
                                          KernelArgument{"by_value", I32, 44, "seqlen_kv"}};
    if(takesHeadCounts(abi))
    {
        signature.push_back(KernelArgument{"by_value", I32, 48, "num_query_heads"});
        signature.push_back(KernelArgument{"by_value", I32, 52, "num_kv_heads"});
    }
    if(grid.persistent())
    {
        for(const auto divisor : fastDivDivisors(grid.decode))
        {
            for(const char* part : {"_magic", "_shift"})
            {
                const uint32_t end = signature.back().offset + signature.back().size;
                signature.push_back(
                    KernelArgument{"by_value", I32, end, std::string(divisorName(divisor)) + part});
            }
        }
    }
    if(writesLse)
    {
        // At the next pointer-aligned offset: 56 after num_kv_heads, 72 or 80 after two or
        // three fast-division pairs.
        const uint32_t end = signature.back().offset + signature.back().size;
        signature.push_back(
            KernelArgument{"global_buffer", PTR, (end + PTR - 1) / PTR * PTR, "lse_ptr"});
    }
    attention_dropout::appendDropoutArguments(signature, dropout);
    if(addsBias(abi))
    {
        // Spelled as kernels/common/_attention_additive_bias.py declares them: the pointer
        // at the next pointer-aligned offset (56 after num_kv_heads), then the strides.
        const uint32_t end = signature.back().offset + signature.back().size;
        const uint32_t pointerOffset = (end + PTR - 1) / PTR * PTR;
        signature.push_back(
            KernelArgument{"global_buffer", PTR, pointerOffset, "additive_bias_ptr"});
        signature.push_back(
            KernelArgument{"by_value", I32, pointerOffset + PTR, "additive_bias_batch_stride"});
        signature.push_back(KernelArgument{
            "by_value", I32, pointerOffset + PTR + I32, "additive_bias_head_stride"});
        signature.push_back(KernelArgument{
            "by_value", I32, pointerOffset + PTR + 2 * I32, "additive_bias_sq_stride"});
    }
    if(takesStrides(abi))
    {
        // Packed after whatever precedes them: 48 bytes more kernarg on every form.
        for(const auto name : DENSE_STRIDE_NAMES)
        {
            const uint32_t end = signature.back().offset + signature.back().size;
            signature.push_back(KernelArgument{"by_value", I32, end, std::string(name)});
        }
    }
    return signature;
}

AttentionDenseKernelArguments::AttentionDenseKernelArguments(
    const AttentionDenseLaunchInputs& launch,
    AttentionDenseAbi abi,
    const std::vector<AttentionDenseFastDivPair>& fastDiv,
    const std::array<void*, 4>& operands,
    void* lse,
    void* bias,
    std::string_view archLabel,
    attention_dropout::DropoutForm dropoutForm,
    const attention_dropout::DropoutArguments& dropout)
    : _operands(operands)
    , _scale(launch.binding.scale)
    , _shape{static_cast<int32_t>(launch.problem.batch),
             static_cast<int32_t>(launch.problem.seqLenQ),
             static_cast<int32_t>(launch.problem.seqLenKv),
             static_cast<int32_t>(launch.problem.numQueryHeads),
             static_cast<int32_t>(launch.problem.numKvHeads)}
    , _fastDiv(fastDiv)
    , _lse(lse)
    , _dropout(dropout)
    , _bias(bias)
{
    // The first point at which the buffers are known: the stride checks saw each operand
    // alone, so an output inside an input's storage is refused here, before any argument is
    // packed. Every launch builds its arguments here, so none can skip the check.
    // A contract without a bias passes no bias pointer, so it is compared with nothing there.
    const void* readBias = addsBias(abi) ? bias : nullptr;
    requireOutputDisjointFromInputs(
        launch,
        {operands.at(0), operands.at(1), operands.at(2), operands.at(3)},
        readBias,
        archLabel);
    // The LSE is written the same way, so a launch that writes it holds the stats output apart
    // from every buffer the kernel touches. A launch without LSE passes no lse_ptr, so its LSE
    // pointer is not compared.
    const bool writesLse = launch.binding.stats != ATTENTION_DENSE_NO_STATS;
    if(writesLse)
    {
        requireStatsDisjointFromOperands(
            launch,
            {operands.at(0), operands.at(1), operands.at(2), operands.at(3)},
            lse,
            readBias,
            archLabel);
    }
    // Exactly the arguments kernelSignature lists for this ABI: a BAKED_HEAD_COUNTS code
    // object bakes the head counts, every other one reads them after seqlen_kv, a persistent
    // one then takes its fast-division pairs, one that writes LSE takes lse_ptr, a dropout one
    // its form's block, one that adds a bias takes the bias pointer and its three strides, and a
    // strides one takes the twelve strides last. Only gfx950 has a BAKED_HEAD_COUNTS contract, and it binds no stats output
    // and launches no persistent grid. Every value fits its i32: the graph match and the
    // saved-plan reader hold the shape and the strides to [1, INT32_MAX] and [0, INT32_MAX].
    _params.reserve(_operands.size() + 1 + _shape.size() + 2 * _fastDiv.size() + 1 + 6 + 1
                    + _biasStrides.size() + _strides.size());
    for(auto& pointer : _operands)
    {
        _params.push_back(static_cast<void*>(&pointer));
    }
    _params.push_back(&_scale);
    for(size_t index = 0; index < (takesHeadCounts(abi) ? _shape.size() : 3); ++index)
    {
        _params.push_back(&_shape.at(index));
    }
    for(auto& pair : _fastDiv)
    {
        _params.push_back(&pair.magic);
        _params.push_back(&pair.shift);
    }
    if(writesLse)
    {
        _params.push_back(static_cast<void*>(&_lse));
    }
    if(dropoutForm == attention_dropout::DropoutForm::PHILOX)
    {
        for(void* argument : {static_cast<void*>(&_dropout.seedPointer),
                              static_cast<void*>(&_dropout.offsetPointer),
                              static_cast<void*>(&_dropout.seed),
                              static_cast<void*>(&_dropout.offset),
                              static_cast<void*>(&_dropout.threshold),
                              static_cast<void*>(&_dropout.scale)})
        {
            _params.push_back(argument);
        }
    }
    else if(dropoutForm == attention_dropout::DropoutForm::MASK)
    {
        for(void* argument : {static_cast<void*>(&_dropout.mask),
                              static_cast<void*>(&_dropout.maskStrides.at(0)),
                              static_cast<void*>(&_dropout.maskStrides.at(1)),
                              static_cast<void*>(&_dropout.maskStrides.at(2)),
                              static_cast<void*>(&_dropout.scalePointer),
                              static_cast<void*>(&_dropout.scale)})
        {
            _params.push_back(argument);
        }
    }
    if(addsBias(abi))
    {
        // The binding has a bias wherever the contract adds one (requireBiasBindingMatchesContract
        // refuses the others at prepare and restore), and attentionDenseBinding() bounded each
        // stride to [0, INT32_MAX].
        _biasStrides = launch.binding.bias.value().strides;
        _params.push_back(static_cast<void*>(&_bias));
        for(auto& stride : _biasStrides)
        {
            _params.push_back(&stride);
        }
    }
    if(takesStrides(abi))
    {
        for(std::size_t index = 0; index < _strides.size(); ++index)
        {
            _strides.at(index) = static_cast<int32_t>(launch.binding.strides.at(index));
            _params.push_back(&_strides.at(index));
        }
    }
}

namespace
{

/// The compiled kernel plus everything launch() needs, owning nothing that points back
/// into the MatchContext or BoundTokens it came from.
class PreparedAttentionDense : public IngestorPreparedDispatch
{
public:
    PreparedAttentionDense(IngestorKernelCode code,
                           AttentionDenseLaunchInputs launch,
                           AttentionDenseContract contract,
                           std::optional<attention_dropout::DropoutDumpLaunch> dropoutDump)
        : _code(std::move(code))
        , _launch(launch)
        , _contract(contract)
        , _fastDiv(fastDivKernargs(launch.grid, gridShape(launch)))
        , _dropoutDump(std::move(dropoutDump))
    {
    }

    const IngestorKernelCode& kernelCode() const override
    {
        return _code;
    }

    compilation::IRunnableKernel& kernelForStream(hipStream_t stream) const
    {
        return _code.kernelForStream(stream);
    }

    const AttentionDenseLaunchInputs& launchInputs() const
    {
        return _launch;
    }

    /// The contract the code object was checked against, so launch() passes the kernel
    /// arguments that code object takes and a save stores the plan under its name.
    const AttentionDenseContract& contract() const
    {
        return _contract;
    }

    /// The persistent grid's fast-division kernargs, computed from the launch shape; empty
    /// off it.
    const std::vector<AttentionDenseFastDivPair>& fastDiv() const
    {
        return _fastDiv;
    }

    /// The dump kernel's launch after the attention kernel, for a graph with an rng_dump.
    const std::optional<attention_dropout::DropoutDumpLaunch>& dropoutDump() const
    {
        return _dropoutDump;
    }

private:
    IngestorKernelCode _code;
    AttentionDenseLaunchInputs _launch;
    AttentionDenseContract _contract;
    std::vector<AttentionDenseFastDivPair> _fastDiv;
    std::optional<attention_dropout::DropoutDumpLaunch> _dropoutDump;
};

// Applies the launch geometry to `code` and builds the prepared dispatch. A plan built
// from a graph and a plan restored from a saved payload both come through here.
// `kernelName` is only for the diagnostic.
//
// Grid from the SELECTED CANDIDATE'S block_m and launch grid and the GRAPH PROBLEM, not
// from descriptor shape metadata: that carries canonical build inputs (B=1, Sq=Skv=512),
// not runtime constraints. block_n does not enter the launch. The arch's geometry validates
// block_m and sizes the workgroup and the qb_minor grid; another order is sized by
// AttentionDensePersistent.hpp, the persistent grid being exactly num_persistent workgroups.
std::unique_ptr<PreparedDispatch>
    makePreparedAttentionDense(IngestorKernelCode code,
                               const AttentionDenseLaunchInputs& launch,
                               const std::string& kernelName,
                               const AttentionDenseArch& arch,
                               const AttentionDenseContract& contract,
                               std::optional<attention_dropout::DropoutDumpLaunch> dropoutDump
                               = std::nullopt)
{
    // Both callers derive the contract and the binding's bias from one another (a bias
    // binding is prepared under the bias contract, a saved plan's bias is read only under
    // that contract's name); this is the one place that holds a future change to it.
    requireBiasBindingMatchesContract(launch.binding, contract, arch.label, kernelName);

    const auto& problem = launch.problem;
    const auto geometry = arch.geometry(
        launch.blockM, problem.seqLenQ, problem.numQueryHeads, problem.batch, kernelName);

    code.setBlockSize(geometry.blockX, 1, 1);
    if(launch.grid.order == AttentionDenseGridOrder::QB_MINOR)
    {
        code.setGridSize(geometry.gridX, geometry.gridY, geometry.gridZ);
    }
    else
    {
        const auto shape = gridShape(launch);
        const auto illegal = gridIllegality(launch.grid, shape);
        if(illegal.has_value())
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                std::string(arch.label) + " attention_dense: kernel '" + kernelName
                    + "' cannot launch its " + std::string(gridOrderName(launch.grid.order))
                    + " grid over this shape: " + *illegal);
        }
        const auto dims = gridDims(launch.grid, shape);
        for(const int64_t dim : dims)
        {
            if(dim <= 0 || dim > std::numeric_limits<int32_t>::max())
            {
                throw hipdnn_plugin_sdk::HipdnnPluginException(
                    HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                    std::string(arch.label) + " attention_dense: kernel '" + kernelName
                        + "' has a grid dimension of " + std::to_string(dim) + " over this shape");
            }
        }
        code.setGridSize(static_cast<unsigned>(dims[0]),
                         static_cast<unsigned>(dims[1]),
                         static_cast<unsigned>(dims[2]));
    }

    return std::make_unique<PreparedAttentionDense>(
        std::move(code), launch, contract, std::move(dropoutDump));
}

const AttentionDenseContract& dropoutContractOf(const AttentionDenseArch& arch,
                                                attention_dropout::DropoutForm form)
{
    return form == attention_dropout::DropoutForm::MASK ? arch.dropoutMaskContract
                                                        : arch.dropoutContract;
}

} // namespace

AttentionDenseLaunchInputs resolveLaunch(const MatchContext& context,
                                         const BoundTokens& bound,
                                         const KernelDefinition& kernel,
                                         const AttentionDenseArch& arch)
{
    auto binding = attentionDenseBinding(bound, arch);

    // kernel_match declines a candidate without a supported tile, so this is the same
    // defence in depth: the grid and workgroup below come from block_m, and there is no
    // tile to substitute that would not launch this binary with another's geometry.
    const auto tile = candidateTile(kernel, arch);
    if(!tile.has_value())
    {
        throw hipdnn_plugin_sdk::HipdnnPluginException(
            HIPDNN_PLUGIN_STATUS_BAD_PARAM,
            std::string(arch.label) + " attention_dense: kernel '" + toString(kernel.kernelId)
                + "' declares no supported block_m/block_n tile");
    }

    // kernel_match declines a candidate without a grid the arch launches; the same
    // defence in depth, since the grid decides the workgroup count and the kernel arguments.
    AttentionDenseGrid grid;
    if(arch.servesGrids())
    {
        const auto candidateGrid = arch.candidateGrid(kernel);
        if(!candidateGrid.has_value())
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                std::string(arch.label) + " attention_dense: kernel '" + toString(kernel.kernelId)
                    + "' declares no launch grid the engine "
                      "launches");
        }
        grid = *candidateGrid;
    }

    // graph_match and kernel_match are the gates for the operands' layout: a graph whose
    // operands the stride predicate declines never reaches prepare(). This re-checks all
    // four, with this candidate's own tile, as defence in depth for a caller that reaches
    // the handler without having matched, which is why it faults rather than declines --
    // by this point the engine has been chosen and there is no one left to defer to.
    const auto* q = findTensor(context, binding.q);
    const auto* k = findTensor(context, binding.k);
    const auto* v = findTensor(context, binding.v);
    const auto* o = findTensor(context, binding.o);
    for(const auto& [role, tensor] :
        {std::pair{"query", q}, std::pair{"key", k}, std::pair{"value", v}, std::pair{"output", o}})
    {
        if(tensor == nullptr || !isWellFormedOperand(*tensor))
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                std::string(arch.label) + " attention_dense: the " + role
                    + " tensor is missing or is not a rank-4 tensor with positive extents");
        }
    }
    const auto problem = problemFor(*q, *k);
    if(!kvFitByteOffsets(problem) || !qoFitElementOffsets(problem))
    {
        throw hipdnn_plugin_sdk::HipdnnPluginException(
            HIPDNN_PLUGIN_STATUS_BAD_PARAM,
            std::string(arch.label)
                + " attention_dense: the operands are past the kernel's 32-bit offset limits");
    }
    const auto layout = admitDenseLayout(problem, tile->blockN, *q, *k, *v, *o);
    if(!layout.ok)
    {
        throw hipdnn_plugin_sdk::HipdnnPluginException(
            HIPDNN_PLUGIN_STATUS_BAD_PARAM,
            std::string(arch.label) + " attention_dense: the operands are not a layout the "
                + "kernel can address (" + std::string(denseStrideReasonToken(layout.reason))
                + "): " + layout.detail);
    }
    // A body that does not read the strides addresses packed storage: the same rule as
    // kernel_match, with the same word the output case always used.
    const bool readsStrides = arch.readsStrides(kernel);
    const auto packed = packedLaunchStrides(denseStrideProblem(problem, tile->blockN));
    if(strideTheBodyIgnores(layout.strides, packed, readsStrides).has_value())
    {
        throw hipdnn_plugin_sdk::HipdnnPluginException(
            HIPDNN_PLUGIN_STATUS_BAD_PARAM,
            std::string(arch.label) + " attention_dense: the operands are not dense BSHD; kernel '"
                + toString(kernel.kernelId)
                + "' reads packed operands only and does not read the stride arguments");
    }
    binding.strides = layout.strides;
    // Saved with the plan, so a restore knows the tile the slab was checked at and whether
    // the strides are the ones this kernel reads.
    binding.blockN = tile->blockN;
    binding.readsStrides = readsStrides;

    // The same defence in depth for the stats output: graph_match binds only one the
    // kernel can write, and the kernel takes no stride arguments for it.
    const bool writesLse = binding.stats != ATTENTION_DENSE_NO_STATS;
    if(writesLse)
    {
        const auto* stats = findTensor(context, binding.stats);
        if(stats == nullptr || stats->data_type() != data_objects::DataType::FLOAT
           || !isServableStatsTensor(*stats, problem))
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                std::string(arch.label)
                    + " attention_dense: the stats tensor is not the packed [B, Hq, Sq, 1] "
                      "FLOAT tensor the kernel writes the LSE to");
        }
    }

    const auto dropout
        = attention_dropout::dropoutLaunchFor(context, binding.dropout, denseErrorPrefix(arch));
    return AttentionDenseLaunchInputs{binding, problem, tile->blockM, grid, dropout};
}

namespace
{

class AttentionDenseDispatchHandler : public IKernelDispatchHandler<Handle>
{
public:
    AttentionDenseDispatchHandler(const compilation::KpackKernelLoader& kpackLoader,
                                  const AttentionDenseArch& arch,
                                  const AttentionDenseContract& contract)
        : _kpackLoader(kpackLoader)
        , _arch(arch)
        , _contract(contract)
        , _servesBias(arch.servesBias() && contract.symbol == arch.currentContract.symbol)
    {
    }

    /// Zero: the kernel's only scratch is LDS and registers; no global scratch, and
    /// neither ABI has a workspace pointer.
    size_t workspaceBytes(const MatchContext& /*context*/,
                          const BoundTokens& /*bound*/,
                          const KernelDefinition& /*kernel*/) const override
    {
        return 0;
    }

    std::unique_ptr<PreparedDispatch> prepare(const MatchContext& context,
                                              const BoundTokens& bound,
                                              const KernelDefinition& kernel) const override
    {
        const auto launch = resolveLaunch(context, bound, kernel, _arch);
        const bool writesLse = launch.binding.stats != ATTENTION_DENSE_NO_STATS;

        // The dropout contract below replaces the bias one, which would launch the kernel
        // without its bias arguments, so the pair is refused before either is chosen.
        if(launch.binding.bias.has_value()
           && launch.binding.dropout.form != attention_dropout::DropoutForm::NONE)
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                std::string(_arch.label)
                    + " attention_dense: no dense contract carries an additive bias together "
                      "with dropout");
        }

        // kernel_match pairs a bias graph with a bias candidate only, so the binding and the
        // kernel agree here; the same defence in depth, since a bias adds kernel arguments. A
        // bias binding is prepared under the bias contract, a plain one under this handler's.
        AttentionDenseContract contract = _contract;
        if(_arch.servesBias())
        {
            const auto kernelAddsBias = _arch.candidateAddsBias(kernel);
            if(!kernelAddsBias.has_value() || launch.binding.bias.has_value() != *kernelAddsBias)
            {
                throw hipdnn_plugin_sdk::HipdnnPluginException(
                    HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                    std::string(_arch.label) + " attention_dense: kernel '"
                        + toString(kernel.kernelId)
                        + "' and the graph disagree on the additive bias");
            }
            if(launch.binding.bias.has_value())
            {
                if(!_servesBias)
                {
                    throw hipdnn_plugin_sdk::HipdnnPluginException(
                        HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                        std::string(_arch.label) + " attention_dense: the "
                            + std::string(_contract.symbol)
                            + " contract has no additive bias form");
                }
                // attentionDenseBinding() bounded each stride; the reach over this problem's
                // extents is bounded here, since a binding that did not come from the graph
                // match may pair any strides with any shape, and the kernel wraps its i32 index.
                const auto largest
                    = largestAdditiveBiasIndex(launch.problem, launch.binding.bias->strides);
                if(!largest.has_value() || *largest > MAX_BIAS_INDEX)
                {
                    throw hipdnn_plugin_sdk::HipdnnPluginException(
                        HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                        std::string(_arch.label)
                            + " attention_dense: the bound bias strides reach element 2^31 or "
                              "beyond; the kernel addresses the bias with 32-bit element offsets");
                }
                contract = _arch.biasContract;
            }
        }

        // kernel_match pairs a dropout graph only with a candidate of its form; the same
        // defence in depth, since the form decides the kernel arguments. Only the current
        // contract's handler launches a dropout kernel.
        const auto form = launch.binding.dropout.form;
        const auto candidateForm = attention_dropout::candidateDropoutForm(kernel);
        const bool launchesDropout = _contract.symbol == _arch.currentContract.symbol;
        if(!candidateForm.has_value() || *candidateForm != form
           || (form != attention_dropout::DropoutForm::NONE && !launchesDropout))
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                std::string(_arch.label) + " attention_dense: kernel '" + toString(kernel.kernelId)
                    + "' and the graph disagree on dropout, or " + std::string(_contract.symbol)
                    + " launches no dropout kernel");
        }
        if(form != attention_dropout::DropoutForm::NONE)
        {
            contract = dropoutContractOf(_arch, form);
        }

        auto code = buildIngestorKernelCode(
            _kpackLoader,
            context,
            kernel,
            kernelSignature(contract.abi, launch.grid, writesLse, contract.dropout));
        auto dropoutDump = attention_dropout::prepareDropoutDump(_kpackLoader,
                                                                 context,
                                                                 kernel,
                                                                 launch.binding.dropoutDump,
                                                                 launch.problem.batch,
                                                                 launch.problem.numQueryHeads,
                                                                 launch.problem.seqLenQ,
                                                                 launch.problem.seqLenKv,
                                                                 denseErrorPrefix(_arch));

        return makePreparedAttentionDense(std::move(code),
                                          launch,
                                          toString(kernel.kernelId),
                                          _arch,
                                          contract,
                                          std::move(dropoutDump));
    }

    std::unique_ptr<PreparedDispatch> restoreLaunch(const SavedLaunchInputs& inputs,
                                                    SavedKernelCode code,
                                                    int deviceOrdinal) const override
    {
        const std::string kernelName = toString(code.kernelId);
        // A plan saved with a bias or with dropout carries the bias or a dropout contract's
        // name, which this handler also serves when it is the current one (it saved them); any
        // other name is read against this handler's own contract, which refuses it unless it
        // is that contract's.
        const AttentionDenseContract* named = _arch.contractNamed(inputs.dispatchSymbol);
        const bool savedWithBias = _servesBias && named == &_arch.biasContract;
        const bool savedWithDropout = _contract.symbol == _arch.currentContract.symbol
                                      && named != nullptr
                                      && named->dropout != attention_dropout::DropoutForm::NONE;
        const AttentionDenseContract contract
            = savedWithBias || savedWithDropout ? *named : _contract;
        // The saved code object must take this contract's arguments (checked first, inside
        // restoreIngestorLaunch), and its values must be saved under this contract's name.
        const auto readThisContract = [this, contract](const SavedLaunchInputs& saved) {
            requireLaunchContract(saved, contract.symbol);
            return readLaunchInputs(saved, _arch);
        };
        // Which of the contract's argument lists the saved kernel must take is selected by
        // the saved stats uid and grid, read before restoreIngestorLaunch checks anything. A
        // kernel whose arguments disagree with them -- an LSE kernel saved without a stats
        // output, a persistent kernel saved under a decode with other fast-division pairs or
        // as a grid, or the reverse -- is then refused by the signature check. Orders that
        // take the same arguments (the one-CTA-per-block orders; the hq_minor_swz and
        // xcd_local decodes) are not told apart here: a plan saves its code and its launch
        // values together.
        const bool writesLse
            = _arch.servesStats() && savedStatsUidSelector(inputs) != ATTENTION_DENSE_NO_STATS;
        const AttentionDenseGrid grid
            = _arch.servesGrids() ? savedGridSelector(inputs) : AttentionDenseGrid{};
        auto restored = restoreIngestorLaunch<AttentionDenseLaunchInputs>(
            inputs,
            std::move(code),
            kernelSignature(contract.abi, grid, writesLse, contract.dropout),
            readThisContract,
            deviceOrdinal);
        return makePreparedAttentionDense(
            std::move(restored.code), restored.launch, kernelName, _arch, contract);
    }

    std::optional<SavedLaunchInputs>
        saveLaunchInputs(const PreparedDispatch& prepared) const override
    {
        const auto& preparedDense = dynamic_cast<const PreparedAttentionDense&>(prepared);
        // A saved plan restores one launch, so a plan that also writes an rng_dump is not
        // saved. The engine details of such a graph already lack the serialization note
        // (ApplicabilityManager::getEngineDetails); this refusal covers a caller that saves
        // regardless.
        if(preparedDense.dropoutDump().has_value())
        {
            return std::nullopt;
        }
        const auto& launch = preparedDense.launchInputs();
        return SavedLaunchInputs{std::string(preparedDense.contract().symbol),
                                 launchValues(launch.binding,
                                              launch.problem,
                                              launch.blockM,
                                              _arch,
                                              preparedDense.contract(),
                                              launch.grid,
                                              launch.dropout)};
    }

    bool supportsSaving() const override
    {
        return true;
    }

    void launch(const Handle& handle,
                const PreparedDispatch& prepared,
                const hipdnnPluginDeviceBuffer_t* deviceBuffers,
                uint32_t numDeviceBuffers,
                void* /*workspace*/) const override
    {
        const auto& preparedDense = dynamic_cast<const PreparedAttentionDense&>(prepared);
        const auto& binding = preparedDense.launchInputs().binding;

        const auto q
            = hipdnn_plugin_sdk::findDeviceBuffer(binding.q, deviceBuffers, numDeviceBuffers);
        const auto k
            = hipdnn_plugin_sdk::findDeviceBuffer(binding.k, deviceBuffers, numDeviceBuffers);
        const auto v
            = hipdnn_plugin_sdk::findDeviceBuffer(binding.v, deviceBuffers, numDeviceBuffers);
        const auto o
            = hipdnn_plugin_sdk::findDeviceBuffer(binding.o, deviceBuffers, numDeviceBuffers);

        const auto& launchInputs = preparedDense.launchInputs();
        const bool writesLse = binding.stats != ATTENTION_DENSE_NO_STATS;
        void* lse = writesLse ? hipdnn_plugin_sdk::findDeviceBuffer(
                                    binding.stats, deviceBuffers, numDeviceBuffers)
                                    .ptr
                              : nullptr;

        // Exactly the arguments the code object was checked against (kernelSignature), for
        // the contract it was prepared or restored under.
        const auto abi = preparedDense.contract().abi;
        const auto dropoutForm = preparedDense.contract().dropout;
        const auto dropout
            = dropoutForm == attention_dropout::DropoutForm::NONE
                  ? attention_dropout::DropoutArguments{}
                  : attention_dropout::resolveDropoutArguments(launchInputs.binding.dropout,
                                                               launchInputs.dropout,
                                                               deviceBuffers,
                                                               numDeviceBuffers,
                                                               denseErrorPrefix(_arch));
        // A bias contract's code object takes the bias pointer and its strides: the bound
        // bias's buffer comes from the launch's own buffers, like the operands.
        void* biasPointer = nullptr;
        if(addsBias(abi))
        {
            if(!binding.bias.has_value())
            {
                throw hipdnn_plugin_sdk::HipdnnPluginException(
                    HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
                    std::string(_arch.label)
                        + " attention_dense: a bias launch has no bias binding");
            }
            biasPointer = hipdnn_plugin_sdk::findDeviceBuffer(
                              binding.bias->uid, deviceBuffers, numDeviceBuffers)
                              .ptr;
        }
        // Refuses an output that shares memory with an input (requireOutputDisjointFromInputs),
        // and a stats output that shares memory with an operand or the bias
        // (requireStatsDisjointFromOperands), before the code object is loaded for the stream.
        AttentionDenseKernelArguments arguments(launchInputs,
                                                abi,
                                                preparedDense.fastDiv(),
                                                {q.ptr, k.ptr, v.ptr, o.ptr},
                                                lse,
                                                biasPointer,
                                                _arch.label,
                                                dropoutForm,
                                                dropout);
        const auto& kernel = preparedDense.kernelForStream(handle.getStream());
        // The count is the signature's by construction; checked so a skew can never launch.
        const auto expected
            = kernelSignature(abi, launchInputs.grid, writesLse, dropoutForm).size();
        if(arguments.params().size() != expected)
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
                std::string(_arch.label) + " attention_dense: the launch packs "
                    + std::to_string(arguments.params().size())
                    + " kernel arguments, the signature " + std::to_string(expected));
        }
        kernel.launchWithParams(handle.getStream(), arguments.data());
        if(preparedDense.dropoutDump().has_value())
        {
            preparedDense.dropoutDump()->launch(
                handle.getStream(), deviceBuffers, numDeviceBuffers, dropout);
        }
    }

private:
    const compilation::KpackKernelLoader& _kpackLoader;
    const AttentionDenseArch& _arch;
    AttentionDenseContract _contract;
    /// Whether this handler also serves the arch's bias contract: the current handler of an
    /// arch with bias kernels does; the legacy handler has no bias form.
    bool _servesBias;
};

// Refuses a saved launch value of the dense-attention contract.
[[noreturn]] void refuseAttentionDenseLaunchValue(const SavedLaunchInputs& inputs,
                                                  std::string_view name,
                                                  const std::string& reason)
{
    serialization::refuseIngestorPlan(serialization::IngestorPlanRefusal::INCOMPATIBLE,
                                      "launch value '" + std::string(name) + "' of dispatch '"
                                          + inputs.dispatchSymbol + "' " + reason);
}

// Refuses a saved causal flag or window outside maskFor's rules, without asking whether the
// arch serves a window (see readLaunchInputs for gfx950's exception). The one exception is a
// window that leaves the last query rows no key: an arch that serves windows restores it for
// a plan without a stats output, and every other plan is refused (windowLeavesRowsWithoutKeys
// says why). Both are baked into the code object and the launch does not read them, so these
// are checks of the plan's integrity, not of the launch.
void requireServedSavedMask(const SavedLaunchInputs& inputs,
                            const AttentionDenseLaunchInputs& launch,
                            const AttentionDenseArch& arch)
{
    const auto& binding = launch.binding;
    const auto& problem = launch.problem;
    if(binding.causal != 0 && binding.causal != 1)
    {
        refuseAttentionDenseLaunchValue(inputs,
                                        CAUSAL_VALUE,
                                        "must be 0 or 1; the plan holds "
                                            + std::to_string(binding.causal));
    }
    if(binding.slidingWindow < 0)
    {
        refuseAttentionDenseLaunchValue(inputs,
                                        SLIDING_WINDOW_VALUE,
                                        "must not be negative; the plan holds "
                                            + std::to_string(binding.slidingWindow));
    }
    if(binding.slidingWindow > 0 && binding.causal != 1)
    {
        refuseAttentionDenseLaunchValue(
            inputs,
            SLIDING_WINDOW_VALUE,
            "must be 0 unless 'causal' is 1; the kernel's window is causal");
    }
    // A window that leaves the last query rows no key is served only where the arch serves
    // windows and the plan binds no stats output.
    const bool keylessWindowServed
        = arch.servesSlidingWindow() && binding.stats == ATTENTION_DENSE_NO_STATS;
    if(!keylessWindowServed
       && windowLeavesRowsWithoutKeys(problem.seqLenQ, problem.seqLenKv, binding.slidingWindow))
    {
        refuseAttentionDenseLaunchValue(
            inputs,
            SLIDING_WINDOW_VALUE,
            keylessWindowReason(binding.slidingWindow,
                                problem.seqLenQ,
                                problem.seqLenKv,
                                binding.stats != ATTENTION_DENSE_NO_STATS));
    }
}

// Refuses a saved shape graphMatches or kernelMatches never binds, in their order. Each
// would launch out of bounds, except head_size: the launch does not read it, but the size
// limits are computed from it. block_m must already be a tile the arch builds.
void requireServedSavedShape(const SavedLaunchInputs& inputs,
                             const AttentionDenseLaunchInputs& launch)
{
    const auto& problem = launch.problem;
    if(problem.numQueryHeads % problem.numKvHeads != 0)
    {
        refuseAttentionDenseLaunchValue(
            inputs,
            NUM_QUERY_HEADS_VALUE,
            "must be a multiple of 'num_kv_heads' " + std::to_string(problem.numKvHeads)
                + "; the plan holds " + std::to_string(problem.numQueryHeads)
                + ", and the kernel derives the kv head by integer division");
    }
    if(!isSupportedHeadSize(problem.headSize))
    {
        refuseAttentionDenseLaunchValue(inputs,
                                        HEAD_SIZE_VALUE,
                                        "must be 64 or 128; the plan holds "
                                            + std::to_string(problem.headSize));
    }
    if(!kvFitByteOffsets(problem))
    {
        serialization::refuseIngestorPlan(
            serialization::IngestorPlanRefusal::INCOMPATIBLE,
            "launch values 'batch', 'seqlen_kv', 'num_kv_heads' and 'head_size' of dispatch '"
                + inputs.dispatchSymbol
                + "' give K and V of 2^31 bytes or more; the kernel addresses them with 32-bit "
                  "byte offsets");
    }
    if(!qoFitElementOffsets(problem))
    {
        serialization::refuseIngestorPlan(
            serialization::IngestorPlanRefusal::INCOMPATIBLE,
            "launch values 'batch', 'seqlen_q', 'num_query_heads' and 'head_size' of dispatch '"
                + inputs.dispatchSymbol
                + "' give Q and O of 2^31 elements or more; the kernel addresses them with "
                  "32-bit element offsets");
    }
    if(problem.seqLenQ % launch.blockM != 0)
    {
        refuseAttentionDenseLaunchValue(
            inputs,
            SEQLEN_Q_VALUE,
            "must be a multiple of 'block_m' " + std::to_string(launch.blockM) + "; the plan holds "
                + std::to_string(problem.seqLenQ)
                + ", and the kernel reads Q and writes O without a bounds check");
    }
}

// Refuses saved strides the graph match never binds, by re-running its gate on them. A plan
// whose kernel does not read the strides (reads_strides 0) takes only the packed strides
// (@p packed): the first other one is refused by its own name. Then the saved dims with the
// saved strides, at the default 16-byte alignment and the kernel's own saved block_n, must
// pass the stride predicate. Last, the saved values must be the predicate's canonical form,
// the values the launch passes.
void requireServedSavedStrides(const SavedLaunchInputs& inputs,
                               const AttentionDenseStrides& saved,
                               const AttentionDenseStrides& packed,
                               const AttentionDenseLaunchInputs& launch)
{
    const auto& binding = launch.binding;
    if(const auto ignored = strideTheBodyIgnores(saved, packed, binding.readsStrides);
       ignored.has_value())
    {
        const std::size_t index = *ignored;
        refuseAttentionDenseLaunchValue(
            inputs,
            DENSE_STRIDE_NAMES.at(index),
            "must be " + std::to_string(packed.at(index))
                + ", the packed BSHD stride of the saved dims; the plan holds "
                + std::to_string(saved.at(index))
                + ", and its kernel does not read the strides (reads_strides is 0)");
    }

    const auto denseProblem = denseStrideProblem(launch.problem, binding.blockN);
    std::array<DenseOperand, 4> operands;
    for(std::size_t tensor = 0; tensor < operands.size(); ++tensor)
    {
        const auto dims = denseOperandDims(denseProblem, tensor);
        operands.at(tensor).dims.assign(dims.begin(), dims.end());
        operands.at(tensor).strides = {saved.at(denseStrideIndex(tensor, 0)),
                                       saved.at(denseStrideIndex(tensor, 1)),
                                       saved.at(denseStrideIndex(tensor, 2)),
                                       1};
    }
    const auto verdict = denseStridesAdmit(denseProblem, operands);
    if(!verdict.ok)
    {
        serialization::refuseIngestorPlan(
            serialization::IngestorPlanRefusal::INCOMPATIBLE,
            "the stride launch values of dispatch '" + inputs.dispatchSymbol
                + "' are not a layout the kernel can address ("
                + std::string(denseStrideReasonToken(verdict.reason)) + "): " + verdict.detail);
    }
    for(std::size_t index = 0; index < saved.size(); ++index)
    {
        if(saved.at(index) != verdict.strides.at(index))
        {
            refuseAttentionDenseLaunchValue(
                inputs,
                DENSE_STRIDE_NAMES.at(index),
                "must be " + std::to_string(verdict.strides.at(index))
                    + ", the canonical value (an axis of extent 1 saves 0, or the head size for "
                      "the token axis); the plan holds "
                    + std::to_string(saved.at(index)));
        }
    }
}

// Reads the saved grid of an arch that serves grids, and refuses one the kernel match never
// admits at the saved shape. The shape must already have been validated.
AttentionDenseGrid readSavedGrid(const SavedLaunchInputs& inputs,
                                 const AttentionDenseLaunchInputs& launch)
{
    constexpr int64_t INT32_LIMIT = std::numeric_limits<int32_t>::max();
    const std::string orderName = requireLaunchString(inputs, GRID_ORDER_VALUE);
    const auto order = parseGridOrder(orderName);
    if(!order.has_value())
    {
        refuseAttentionDenseLaunchValue(inputs,
                                        GRID_ORDER_VALUE,
                                        "must be qb_minor, bt_hkv_minor, hq_minor_swz or "
                                        "persistent; the plan holds '"
                                            + orderName + "'");
    }
    AttentionDenseGrid grid;
    grid.order = *order;
    const std::string decodeName = requireLaunchString(inputs, PERSIST_DECODE_VALUE);
    if(grid.persistent())
    {
        const auto decode = parsePersistDecode(decodeName);
        if(!decode.has_value())
        {
            refuseAttentionDenseLaunchValue(
                inputs,
                PERSIST_DECODE_VALUE,
                "must name a decode the persistent kernel reads the shape for at run time "
                "(qb_major, hkv_major, bt_hkv_minor, hq_minor_swz or xcd_local); the plan "
                "holds '"
                    + decodeName + "'");
        }
        grid.decode = *decode;
        grid.numPersistent = requireLaunchInt(inputs, NUM_PERSISTENT_VALUE, 1, INT32_LIMIT);
    }
    else
    {
        if(!decodeName.empty())
        {
            refuseAttentionDenseLaunchValue(inputs,
                                            PERSIST_DECODE_VALUE,
                                            "must be empty off the persistent grid; the plan "
                                            "holds '"
                                                + decodeName + "'");
        }
        static_cast<void>(requireLaunchInt(inputs, NUM_PERSISTENT_VALUE, 0, 0));
    }
    AttentionDenseLaunchInputs withGrid = launch;
    withGrid.grid = grid;
    const auto illegal = gridIllegality(grid, gridShape(withGrid));
    if(illegal.has_value())
    {
        refuseAttentionDenseLaunchValue(inputs, GRID_ORDER_VALUE, "cannot launch: " + *illegal);
    }
    return grid;
}

/// The `dropout.*` values a contract of dropout @p form saves; none without dropout.
std::vector<std::string_view> dropoutValueNames(attention_dropout::DropoutForm form)
{
    if(form == attention_dropout::DropoutForm::PHILOX)
    {
        return {DROPOUT_FORM_VALUE,
                DROPOUT_PROBABILITY_VALUE,
                DROPOUT_SEED_UID_VALUE,
                DROPOUT_SEED_SOURCE_VALUE,
                DROPOUT_SEED_DATA_TYPE_VALUE,
                DROPOUT_SEED_VALUE_VALUE,
                DROPOUT_OFFSET_UID_VALUE,
                DROPOUT_OFFSET_SOURCE_VALUE,
                DROPOUT_OFFSET_DATA_TYPE_VALUE,
                DROPOUT_OFFSET_VALUE_VALUE};
    }
    if(form == attention_dropout::DropoutForm::MASK)
    {
        return {DROPOUT_FORM_VALUE,
                DROPOUT_MASK_UID_VALUE,
                DROPOUT_MASK_STRIDE_B_VALUE,
                DROPOUT_MASK_STRIDE_H_VALUE,
                DROPOUT_MASK_STRIDE_Q_VALUE,
                DROPOUT_SCALE_UID_VALUE,
                DROPOUT_SCALE_SOURCE_VALUE,
                DROPOUT_SCALE_VALUE_VALUE};
    }
    return {};
}

std::string_view dropoutSourceName(const attention_dropout::DropoutScalar& scalar)
{
    if(scalar.onDevice)
    {
        return DROPOUT_DEVICE_SOURCE;
    }
    return scalar.operand.isRuntimeUserSupplied ? DROPOUT_RUNTIME_VALUE_SOURCE
                                                : DROPOUT_VALUE_SOURCE;
}

/// The baked value of a seed or offset with the `value` source, widened as the kernel takes
/// it; 0 for every other source.
int64_t savedPhiloxValue(const attention_dropout::DropoutScalar& scalar)
{
    if(scalar.onDevice || scalar.operand.isRuntimeUserSupplied)
    {
        return 0;
    }
    return attention_dropout::widenPhiloxValue(scalar.operand.bakedDefault).value_or(0);
}

/// Reads a saved seed or offset. A device one must be INT64 (the kernels read 8 bytes
/// there); a baked value must fit its data type; every other source saves 0.
attention_dropout::DropoutScalar readSavedPhiloxScalar(const SavedLaunchInputs& inputs,
                                                       std::string_view uidName,
                                                       std::string_view sourceName,
                                                       std::string_view dataTypeName,
                                                       std::string_view valueName)
{
    const int64_t uid = requireLaunchInt(inputs, uidName);
    const std::string source = requireLaunchString(inputs, sourceName);
    const std::string typeText = requireLaunchString(inputs, dataTypeName);
    const auto int64Type = data_objects::DataType::INT64;
    const auto int32Type = data_objects::DataType::INT32;
    data_objects::DataType dataType = data_objects::DataType::UNSET;
    if(typeText == data_objects::EnumNameDataType(int64Type))
    {
        dataType = int64Type;
    }
    else if(typeText == data_objects::EnumNameDataType(int32Type))
    {
        dataType = int32Type;
    }
    else
    {
        refuseAttentionDenseLaunchValue(
            inputs, dataTypeName, "must be INT64 or INT32; the plan holds '" + typeText + "'");
    }

    if(source == DROPOUT_DEVICE_SOURCE)
    {
        if(dataType != int64Type)
        {
            refuseAttentionDenseLaunchValue(
                inputs,
                dataTypeName,
                "must be INT64 for a device tensor; the kernels read 8 bytes");
        }
        static_cast<void>(requireLaunchInt(inputs, valueName, 0, 0));
        return attention_dropout::DropoutScalar{
            hipdnn_plugin_sdk::ScalarOperand{uid, dataType, false, 0.0}, true};
    }
    if(source == DROPOUT_RUNTIME_VALUE_SOURCE)
    {
        static_cast<void>(requireLaunchInt(inputs, valueName, 0, 0));
        return attention_dropout::DropoutScalar{
            hipdnn_plugin_sdk::ScalarOperand{uid, dataType, true, 0.0}, false};
    }
    if(source != DROPOUT_VALUE_SOURCE)
    {
        refuseAttentionDenseLaunchValue(inputs,
                                        sourceName,
                                        "must be 'device', 'value' or 'runtime_value'; the plan "
                                        "holds '"
                                            + source + "'");
    }
    if(dataType == int64Type)
    {
        const int64_t value = requireLaunchInt(inputs, valueName);
        return attention_dropout::DropoutScalar{
            hipdnn_plugin_sdk::ScalarOperand{
                uid, dataType, false, hipdnn_plugin_sdk::ScalarValue{value}},
            false};
    }
    const int64_t value = requireLaunchInt(inputs,
                                           valueName,
                                           std::numeric_limits<int32_t>::min(),
                                           std::numeric_limits<int32_t>::max());
    return attention_dropout::DropoutScalar{
        hipdnn_plugin_sdk::ScalarOperand{
            uid, dataType, false, hipdnn_plugin_sdk::ScalarValue{static_cast<int32_t>(value)}},
        false};
}

/// Reads the saved mask scale: FLOAT, a finite float for the `value` source, 0 otherwise.
attention_dropout::DropoutScalar readSavedMaskScale(const SavedLaunchInputs& inputs, int64_t uid)
{
    const auto floatType = data_objects::DataType::FLOAT;
    const std::string source = requireLaunchString(inputs, DROPOUT_SCALE_SOURCE_VALUE);
    const double value = requireLaunchDouble(inputs, DROPOUT_SCALE_VALUE_VALUE);
    const bool baked = source == DROPOUT_VALUE_SOURCE;
    if(!baked && source != DROPOUT_DEVICE_SOURCE && source != DROPOUT_RUNTIME_VALUE_SOURCE)
    {
        refuseAttentionDenseLaunchValue(inputs,
                                        DROPOUT_SCALE_SOURCE_VALUE,
                                        "must be 'device', 'value' or 'runtime_value'; the plan "
                                        "holds '"
                                            + source + "'");
    }
    if(!baked && value != 0.0)
    {
        refuseAttentionDenseLaunchValue(
            inputs, DROPOUT_SCALE_VALUE_VALUE, "must be 0 unless the scale is baked by value");
    }
    if(baked
       && (!std::isfinite(value)
           || std::fabs(value) > static_cast<double>(std::numeric_limits<float>::max())
           || static_cast<double>(static_cast<float>(value)) != value))
    {
        refuseAttentionDenseLaunchValue(inputs,
                                        DROPOUT_SCALE_VALUE_VALUE,
                                        "must be a finite double that a float holds exactly");
    }
    if(source == DROPOUT_DEVICE_SOURCE)
    {
        return attention_dropout::DropoutScalar{
            hipdnn_plugin_sdk::ScalarOperand{uid, floatType, false, 0.0}, true};
    }
    if(!baked)
    {
        return attention_dropout::DropoutScalar{
            hipdnn_plugin_sdk::ScalarOperand{uid, floatType, true, 0.0}, false};
    }
    return attention_dropout::DropoutScalar{
        hipdnn_plugin_sdk::ScalarOperand{
            uid, floatType, false, hipdnn_plugin_sdk::ScalarValue{static_cast<float>(value)}},
        false};
}

/// Reads the `dropout.*` values of a contract of dropout @p form into @p launch.
void readSavedDropout(const SavedLaunchInputs& inputs,
                      attention_dropout::DropoutForm form,
                      AttentionDenseLaunchInputs& launch)
{
    const auto formValue = static_cast<int64_t>(form);
    static_cast<void>(requireLaunchInt(inputs, DROPOUT_FORM_VALUE, formValue, formValue));
    auto& dropout = launch.binding.dropout;
    dropout.form = form;
    if(form == attention_dropout::DropoutForm::PHILOX)
    {
        // A saved PHILOX plan has p in (0, 1): a p = 0 PHILOX graph only writes a dump,
        // and such graphs are saved without a plan.
        const double probability = requireLaunchDouble(inputs, DROPOUT_PROBABILITY_VALUE);
        if(std::isnan(probability) || probability <= 0.0 || probability >= 1.0
           || static_cast<double>(static_cast<float>(probability)) != probability)
        {
            refuseAttentionDenseLaunchValue(
                inputs, DROPOUT_PROBABILITY_VALUE, "must be a float in (0, 1)");
        }
        dropout.probability = static_cast<float>(probability);
        launch.dropout.seed = readSavedPhiloxScalar(inputs,
                                                    DROPOUT_SEED_UID_VALUE,
                                                    DROPOUT_SEED_SOURCE_VALUE,
                                                    DROPOUT_SEED_DATA_TYPE_VALUE,
                                                    DROPOUT_SEED_VALUE_VALUE);
        launch.dropout.offset = readSavedPhiloxScalar(inputs,
                                                      DROPOUT_OFFSET_UID_VALUE,
                                                      DROPOUT_OFFSET_SOURCE_VALUE,
                                                      DROPOUT_OFFSET_DATA_TYPE_VALUE,
                                                      DROPOUT_OFFSET_VALUE_VALUE);
        dropout.seed = launch.dropout.seed.operand.uid;
        dropout.offset = launch.dropout.offset.operand.uid;
        return;
    }
    dropout.mask = requireLaunchInt(inputs, DROPOUT_MASK_UID_VALUE);
    launch.dropout.maskStrides = {
        requireLaunchInt(inputs, DROPOUT_MASK_STRIDE_B_VALUE, 0),
        requireLaunchInt(inputs, DROPOUT_MASK_STRIDE_H_VALUE, 0),
        requireLaunchInt(inputs, DROPOUT_MASK_STRIDE_Q_VALUE, 0),
    };
    dropout.scale = requireLaunchInt(inputs, DROPOUT_SCALE_UID_VALUE);
    launch.dropout.scale = readSavedMaskScale(inputs, dropout.scale);
}

// The kernels form each mask element's address as an unsigned i64 byte offset, so a restored
// mask must reach below 2^63 bytes, the bound maskProblem() puts on a graph's mask. A saved
// plan does not hold the mask's dims, so the problem's extents stand in for them.
void requireSavedMaskReach(const SavedLaunchInputs& inputs,
                           const AttentionDenseProblem& problem,
                           const AttentionDenseLaunchInputs& launch)
{
    const std::array<int64_t, 3> extents{problem.batch, problem.numQueryHeads, problem.seqLenQ};
    int64_t lastElement = problem.seqLenKv - 1;
    bool fits = true;
    for(std::size_t axis = 0; axis < extents.size(); ++axis)
    {
        int64_t reach = 0;
        fits = fits
               && !__builtin_mul_overflow(
                   extents.at(axis) - 1, launch.dropout.maskStrides.at(axis), &reach)
               && !__builtin_add_overflow(lastElement, reach, &lastElement);
    }
    int64_t bytes = 0;
    if(!fits
       || __builtin_mul_overflow(lastElement + 1, static_cast<int64_t>(sizeof(float)), &bytes))
    {
        refuseAttentionDenseLaunchValue(inputs,
                                        DROPOUT_MASK_STRIDE_B_VALUE,
                                        "and its stride_h and stride_q put the mask's reach "
                                        "at 2^63 bytes or beyond");
    }
}

} // namespace

AttentionDenseDispatchHandlers::AttentionDenseDispatchHandlers(
    const compilation::KpackKernelLoader& kpackLoader, const AttentionDenseArch& arch)
    : _arch(arch)
    , _current(
          std::make_unique<AttentionDenseDispatchHandler>(kpackLoader, arch, arch.currentContract))
{
    for(std::size_t slot = 0; slot < _legacy.size(); ++slot)
    {
        const auto& legacy = arch.legacyContracts.at(slot);
        if(!legacy.symbol.empty())
        {
            _legacy.at(slot)
                = std::make_unique<AttentionDenseDispatchHandler>(kpackLoader, arch, legacy);
        }
    }
}

void AttentionDenseDispatchHandlers::registerWith(SymbolScope<Handle>& scope,
                                                  std::string_view unversionedSymbol) const
{
    // A save stores the versioned name, which must resolve to the handler that saved it: the
    // current handler saves a plain plan under the current name and a plan with an additive
    // bias under the bias name.
    scope.add(std::string(unversionedSymbol), _current.get());
    scope.add(std::string(_arch.currentContract.symbol), _current.get());
    if(_arch.servesBias())
    {
        scope.add(std::string(_arch.biasContract.symbol), _current.get());
    }
    // The current handler also saves dropout plans, under their own contracts.
    for(const auto* dropout : {&_arch.dropoutContract, &_arch.dropoutMaskContract})
    {
        if(!dropout->symbol.empty())
        {
            scope.add(std::string(dropout->symbol), _current.get());
        }
    }
    for(std::size_t slot = 0; slot < _legacy.size(); ++slot)
    {
        if(_legacy.at(slot) != nullptr)
        {
            scope.add(std::string(_arch.legacyContracts.at(slot).symbol), _legacy.at(slot).get());
        }
    }
}

DenseStrideProblem denseStrideProblem(const AttentionDenseProblem& problem, int64_t blockN)
{
    DenseStrideProblem dense;
    dense.batch = problem.batch;
    dense.seqLenQ = problem.seqLenQ;
    dense.seqLenKv = problem.seqLenKv;
    dense.numQueryHeads = problem.numQueryHeads;
    dense.numKvHeads = problem.numKvHeads;
    dense.headSize = problem.headSize;
    dense.blockN = blockN;
    return dense;
}

std::optional<AttentionDenseStrides> packedI32LaunchStrides(const AttentionDenseProblem& problem)
{
    const auto packed = packedLaunchStrides(denseStrideProblem(problem, GRAPH_LEVEL_BLOCK_N));
    if(!packed.has_value())
    {
        return std::nullopt;
    }
    for(const auto stride : *packed)
    {
        if(stride < 0 || stride >= DENSE_INT32_LIMIT)
        {
            return std::nullopt;
        }
    }
    return packed;
}

MetadataValues launchValues(const AttentionDenseBinding& binding,
                            const AttentionDenseProblem& problem,
                            int64_t blockM,
                            const AttentionDenseArch& arch,
                            const AttentionDenseContract& contract,
                            const AttentionDenseGrid& grid,
                            const AttentionDenseDropoutLaunch& dropout)
{
    MetadataValues values{{std::string(Q_UID_VALUE), binding.q},
                          {std::string(K_UID_VALUE), binding.k},
                          {std::string(V_UID_VALUE), binding.v},
                          {std::string(O_UID_VALUE), binding.o},
                          {std::string(CAUSAL_VALUE), binding.causal},
                          {std::string(SLIDING_WINDOW_VALUE), binding.slidingWindow},
                          {std::string(BATCH_VALUE), problem.batch},
                          {std::string(SEQLEN_Q_VALUE), problem.seqLenQ},
                          {std::string(SEQLEN_KV_VALUE), problem.seqLenKv},
                          {std::string(NUM_QUERY_HEADS_VALUE), problem.numQueryHeads},
                          {std::string(NUM_KV_HEADS_VALUE), problem.numKvHeads},
                          {std::string(HEAD_SIZE_VALUE), problem.headSize},
                          {std::string(BLOCK_M_VALUE), blockM},
                          {std::string(SCALE_VALUE), static_cast<double>(binding.scale)},
                          {std::string(DATA_TYPE_VALUE),
                           std::string(data_objects::EnumNameDataType(problem.dataType))}};
    if(takesStrides(contract.abi))
    {
        for(std::size_t index = 0; index < DENSE_STRIDE_NAMES.size(); ++index)
        {
            values.emplace(std::string(DENSE_STRIDE_NAMES.at(index)), binding.strides.at(index));
        }
        values.emplace(std::string(BLOCK_N_VALUE), binding.blockN);
        values.emplace(std::string(READS_STRIDES_VALUE), int64_t{binding.readsStrides ? 1 : 0});
    }
    else
    {
        values.emplace(std::string(STRIDE_LAYOUT_VALUE), std::string(BSHD_LAYOUT));
    }
    if(arch.servesStats())
    {
        values.emplace(std::string(STATS_UID_VALUE), binding.stats);
    }
    if(arch.servesGrids())
    {
        values.emplace(std::string(GRID_ORDER_VALUE), std::string(gridOrderName(grid.order)));
        values.emplace(std::string(PERSIST_DECODE_VALUE),
                       grid.persistent() ? std::string(persistDecodeName(grid.decode))
                                         : std::string());
        values.emplace(std::string(NUM_PERSISTENT_VALUE),
                       grid.persistent() ? grid.numPersistent : int64_t{0});
    }
    if(arch.servesBias() && binding.bias.has_value())
    {
        const auto& bias = *binding.bias;
        values.emplace(std::string(BIAS_UID_VALUE), bias.uid);
        values.emplace(std::string(BIAS_STRIDE_BATCH_VALUE), int64_t{bias.strides[0]});
        values.emplace(std::string(BIAS_STRIDE_HEAD_VALUE), int64_t{bias.strides[1]});
        values.emplace(std::string(BIAS_STRIDE_QUERY_VALUE), int64_t{bias.strides[2]});
    }
    const auto& drop = binding.dropout;
    if(drop.form == attention_dropout::DropoutForm::NONE)
    {
        return values;
    }
    values.emplace(std::string(DROPOUT_FORM_VALUE), static_cast<int64_t>(drop.form));
    if(drop.form == attention_dropout::DropoutForm::PHILOX)
    {
        values.emplace(std::string(DROPOUT_PROBABILITY_VALUE),
                       static_cast<double>(drop.probability));
        for(const auto& [uid, scalar, uidName, sourceName, dataTypeName, valueName] :
            {std::tuple{drop.seed,
                        &dropout.seed,
                        DROPOUT_SEED_UID_VALUE,
                        DROPOUT_SEED_SOURCE_VALUE,
                        DROPOUT_SEED_DATA_TYPE_VALUE,
                        DROPOUT_SEED_VALUE_VALUE},
             std::tuple{drop.offset,
                        &dropout.offset,
                        DROPOUT_OFFSET_UID_VALUE,
                        DROPOUT_OFFSET_SOURCE_VALUE,
                        DROPOUT_OFFSET_DATA_TYPE_VALUE,
                        DROPOUT_OFFSET_VALUE_VALUE}})
        {
            values.emplace(std::string(uidName), uid);
            values.emplace(std::string(sourceName), std::string(dropoutSourceName(*scalar)));
            values.emplace(std::string(dataTypeName),
                           std::string(data_objects::EnumNameDataType(scalar->operand.dataType)));
            values.emplace(std::string(valueName), savedPhiloxValue(*scalar));
        }
        return values;
    }
    values.emplace(std::string(DROPOUT_MASK_UID_VALUE), drop.mask);
    values.emplace(std::string(DROPOUT_MASK_STRIDE_B_VALUE), dropout.maskStrides.at(0));
    values.emplace(std::string(DROPOUT_MASK_STRIDE_H_VALUE), dropout.maskStrides.at(1));
    values.emplace(std::string(DROPOUT_MASK_STRIDE_Q_VALUE), dropout.maskStrides.at(2));
    values.emplace(std::string(DROPOUT_SCALE_UID_VALUE), drop.scale);
    values.emplace(std::string(DROPOUT_SCALE_SOURCE_VALUE),
                   std::string(dropoutSourceName(dropout.scale)));
    const auto* bakedScale = std::get_if<float>(&dropout.scale.operand.bakedDefault);
    const bool baked = !dropout.scale.onDevice && !dropout.scale.operand.isRuntimeUserSupplied;
    values.emplace(std::string(DROPOUT_SCALE_VALUE_VALUE),
                   baked && bakedScale != nullptr ? static_cast<double>(*bakedScale) : 0.0);
    return values;
}

AttentionDenseLaunchInputs readLaunchInputs(const SavedLaunchInputs& inputs,
                                            const AttentionDenseArch& arch)
{
    // The current contract, the bias contract or a legacy one; anything else, including the
    // unversioned name, is refused against the current contract.
    const AttentionDenseContract* named = arch.contractNamed(inputs.dispatchSymbol);
    const AttentionDenseContract& contract = named != nullptr ? *named : arch.currentContract;
    requireLaunchContract(inputs, contract.symbol);
    const bool savesStrides = takesStrides(contract.abi);
    const bool withBias = addsBias(contract.abi);
    // The fifteen values both arches share; then the twelve strides with block_n and
    // reads_strides, or the stride layout of a contract without them; an arch that serves
    // stats also saves the stats uid; a contract that adds a bias saves the bias values.
    std::vector<std::string_view> names{Q_UID_VALUE,
                                        K_UID_VALUE,
                                        V_UID_VALUE,
                                        O_UID_VALUE,
                                        CAUSAL_VALUE,
                                        SLIDING_WINDOW_VALUE,
                                        BATCH_VALUE,
                                        SEQLEN_Q_VALUE,
                                        SEQLEN_KV_VALUE,
                                        NUM_QUERY_HEADS_VALUE,
                                        NUM_KV_HEADS_VALUE,
                                        HEAD_SIZE_VALUE,
                                        BLOCK_M_VALUE,
                                        SCALE_VALUE,
                                        DATA_TYPE_VALUE};
    if(savesStrides)
    {
        names.insert(names.end(), DENSE_STRIDE_NAMES.begin(), DENSE_STRIDE_NAMES.end());
        names.push_back(BLOCK_N_VALUE);
        names.push_back(READS_STRIDES_VALUE);
    }
    else
    {
        names.push_back(STRIDE_LAYOUT_VALUE);
    }
    if(arch.servesStats())
    {
        names.push_back(STATS_UID_VALUE);
    }
    if(arch.servesGrids())
    {
        names.push_back(GRID_ORDER_VALUE);
        names.push_back(PERSIST_DECODE_VALUE);
        names.push_back(NUM_PERSISTENT_VALUE);
    }
    const auto dropoutNames = dropoutValueNames(contract.dropout);
    names.insert(names.end(), dropoutNames.begin(), dropoutNames.end());
    if(withBias)
    {
        names.insert(names.end(),
                     {BIAS_UID_VALUE,
                      BIAS_STRIDE_BATCH_VALUE,
                      BIAS_STRIDE_HEAD_VALUE,
                      BIAS_STRIDE_QUERY_VALUE});
    }
    requireOnlyLaunchValues(inputs, names);

    constexpr int64_t INT32_LIMIT = std::numeric_limits<int32_t>::max();

    AttentionDenseLaunchInputs launch;
    auto& binding = launch.binding;
    auto& problem = launch.problem;
    binding.q = requireLaunchInt(inputs, Q_UID_VALUE);
    binding.k = requireLaunchInt(inputs, K_UID_VALUE);
    binding.v = requireLaunchInt(inputs, V_UID_VALUE);
    binding.o = requireLaunchInt(inputs, O_UID_VALUE);
    binding.causal = requireLaunchInt(inputs, CAUSAL_VALUE);
    binding.slidingWindow = requireLaunchInt(inputs, SLIDING_WINDOW_VALUE);
    // A uid, or ATTENTION_DENSE_NO_STATS: graph_match binds no negative uid.
    if(arch.servesStats())
    {
        binding.stats = requireLaunchInt(inputs, STATS_UID_VALUE, ATTENTION_DENSE_NO_STATS);
    }

    // The kernel takes these three as int32_t arguments.
    problem.batch = requireLaunchInt(inputs, BATCH_VALUE, 1, INT32_LIMIT);
    problem.seqLenQ = requireLaunchInt(inputs, SEQLEN_Q_VALUE, 1, INT32_LIMIT);
    problem.seqLenKv = requireLaunchInt(inputs, SEQLEN_KV_VALUE, 1, INT32_LIMIT);
    // num_query_heads is a grid dimension.
    problem.numQueryHeads = requireLaunchInt(inputs, NUM_QUERY_HEADS_VALUE, 1, INT32_LIMIT);
    problem.numKvHeads = requireLaunchInt(inputs, NUM_KV_HEADS_VALUE, 1, INT32_LIMIT);
    problem.headSize = requireLaunchInt(inputs, HEAD_SIZE_VALUE, 1, INT32_LIMIT);
    launch.blockM = requireLaunchInt(inputs, BLOCK_M_VALUE);

    requireServedSavedMask(inputs, launch, arch);

    // The kernel takes the scale as a float. A double that a float cannot hold exactly was
    // not written from one.
    const double scale = requireLaunchDouble(inputs, SCALE_VALUE);
    if(!std::isfinite(scale)
       || std::fabs(scale) > static_cast<double>(std::numeric_limits<float>::max())
       || static_cast<double>(static_cast<float>(scale)) != scale)
    {
        refuseAttentionDenseLaunchValue(
            inputs, SCALE_VALUE, "must be a finite double that a float holds exactly");
    }
    binding.scale = static_cast<float>(scale);
    if(!isSupportedScale(binding.scale))
    {
        refuseAttentionDenseLaunchValue(inputs, SCALE_VALUE, std::string(UNSUPPORTED_SCALE_REASON));
    }

    const std::string dataTypeName = requireLaunchString(inputs, DATA_TYPE_VALUE);
    bool dataTypeFound = false;
    for(const auto dataType : data_objects::EnumValuesDataType())
    {
        if(dataTypeName == data_objects::EnumNameDataType(dataType))
        {
            problem.dataType = dataType;
            dataTypeFound = true;
            break;
        }
    }
    if(!dataTypeFound || !supportedDataTypeName(problem.dataType).has_value())
    {
        refuseAttentionDenseLaunchValue(
            inputs,
            DATA_TYPE_VALUE,
            "must name a data type the kernel is built for (BFLOAT16 or HALF); the plan "
            "holds '"
                + dataTypeName + "'");
    }

    // A contract without strides launches a kernel that reads every operand as dense BSHD.
    // One with them passes each stride as an i32 kernel argument.
    AttentionDenseStrides savedStrides{};
    if(savesStrides)
    {
        for(std::size_t index = 0; index < DENSE_STRIDE_NAMES.size(); ++index)
        {
            savedStrides.at(index)
                = requireLaunchInt(inputs, DENSE_STRIDE_NAMES.at(index), 0, INT32_LIMIT);
        }
        // The kernel's own tile and whether its body reads the strides, both written by
        // prepare(): block_n is checked against the arch's tile rule below, once the head size
        // is.
        binding.blockN = requireLaunchInt(inputs, BLOCK_N_VALUE, 1, INT32_LIMIT);
        binding.readsStrides = requireLaunchInt(inputs, READS_STRIDES_VALUE, 0, 1) == 1;
        // The one flag value a contract rules out: prepare() saves a bias plan from a bias
        // kernel, whose body does not read the strides. Nothing else here knows the body, so
        // the flag is otherwise trusted (see the header).
        if(withBias && binding.readsStrides && !BIAS_BODIES_READ_STRIDES)
        {
            refuseAttentionDenseLaunchValue(
                inputs,
                READS_STRIDES_VALUE,
                "must be 0 under the bias contract: its kernels' bias bodies address packed Q, "
                "K, V and O and do not read the strides; the plan holds 1");
        }
    }
    else
    {
        const std::string strideLayout = requireLaunchString(inputs, STRIDE_LAYOUT_VALUE);
        if(strideLayout != BSHD_LAYOUT)
        {
            refuseAttentionDenseLaunchValue(inputs,
                                            STRIDE_LAYOUT_VALUE,
                                            "must be '" + std::string(BSHD_LAYOUT)
                                                + "'; the plan holds '" + strideLayout + "'");
        }
    }

    try
    {
        static_cast<void>(arch.geometry(
            launch.blockM, problem.seqLenQ, problem.numQueryHeads, problem.batch, "saved plan"));
    }
    catch(const hipdnn_plugin_sdk::HipdnnPluginException& error)
    {
        if(error.getStatus() != HIPDNN_PLUGIN_STATUS_BAD_PARAM)
        {
            throw;
        }
        refuseAttentionDenseLaunchValue(
            inputs, BLOCK_M_VALUE, "is not a tile the kernel is built with: " + error.getMessage());
    }

    requireServedSavedShape(inputs, launch);
    // Not re-checked here: seqlen_kv % block_n == 0. The reader re-checks memory safety (the slab
    // rule below), not every matching rule; prepare() guarantees the divisibility.
    if(savesStrides && !arch.isSupportedTile(problem.headSize, launch.blockM, binding.blockN))
    {
        refuseAttentionDenseLaunchValue(inputs,
                                        BLOCK_N_VALUE,
                                        "is not a tile the kernel is built with at head size "
                                            + std::to_string(problem.headSize) + " and block_m "
                                            + std::to_string(launch.blockM) + "; the plan holds "
                                            + std::to_string(binding.blockN));
    }
    // The shape passed the size limits, so its packed strides are i32 values.
    const auto packed = packedI32LaunchStrides(problem);
    if(!packed.has_value())
    {
        serialization::refuseIngestorPlan(
            serialization::IngestorPlanRefusal::INCOMPATIBLE,
            "the launch values of dispatch '" + inputs.dispatchSymbol
                + "' give a packed stride that is not a 32-bit kernel argument");
    }
    if(savesStrides)
    {
        requireServedSavedStrides(inputs, savedStrides, *packed, launch);
    }
    binding.strides = savesStrides ? savedStrides : *packed;
    if(arch.servesGrids())
    {
        launch.grid = readSavedGrid(inputs, launch);
    }
    if(contract.dropout != attention_dropout::DropoutForm::NONE)
    {
        readSavedDropout(inputs, contract.dropout, launch);
        if(contract.dropout == attention_dropout::DropoutForm::MASK)
        {
            requireSavedMaskReach(inputs, problem, launch);
        }
    }
    if(withBias)
    {
        // The same bounds additiveBiasFor() puts on a graph's bias: the kernel takes each
        // stride as an int32_t and addresses the bias with 32-bit element offsets.
        AttentionDenseBias bias;
        bias.uid = requireLaunchInt(inputs, BIAS_UID_VALUE);
        const auto readStride = [&inputs](std::string_view name) {
            return static_cast<int32_t>(requireLaunchInt(inputs, name, 0, MAX_BIAS_INDEX));
        };
        bias.strides = {readStride(BIAS_STRIDE_BATCH_VALUE),
                        readStride(BIAS_STRIDE_HEAD_VALUE),
                        readStride(BIAS_STRIDE_QUERY_VALUE)};
        const auto largest = largestAdditiveBiasIndex(problem, bias.strides);
        if(!largest.has_value() || *largest > MAX_BIAS_INDEX)
        {
            serialization::refuseIngestorPlan(
                serialization::IngestorPlanRefusal::INCOMPATIBLE,
                "the bias strides of dispatch '" + inputs.dispatchSymbol
                    + "' reach element 2^31 or beyond; the kernel addresses the bias with "
                      "32-bit element offsets");
        }
        binding.bias = bias;
    }
    return launch;
}

} // namespace hip_kernel_provider::kernel_ingestor_engine::attention_dense

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
