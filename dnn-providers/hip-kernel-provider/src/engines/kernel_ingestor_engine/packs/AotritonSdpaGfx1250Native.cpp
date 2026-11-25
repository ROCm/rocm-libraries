// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_AOTRITON)

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <hip/hip_runtime_api.h>
#include <hipdnn_plugin_sdk/PluginDeviceBuffers.hpp>
#include <hipdnn_plugin_sdk/PluginException.hpp>
#include <hipdnn_plugin_sdk/RuntimePassByValue.hpp>
#include <hipdnn_plugin_sdk/ingestor/SymbolScope.hpp>

#include "compilation/KpackKernelLoader.hpp"
#include "compilation/KpackModuleCache.hpp"
#include "core/Handle.hpp"
#include "engines/kernel_ingestor_engine/IngestorKernelCode.hpp"
#include "engines/kernel_ingestor_engine/IngestorPacks.hpp"
#include "engines/kernel_ingestor_engine/packs/FlydslSdpaShared.hpp"
#include "engines/kernel_ingestor_engine/packs/SdpaGraphMatch.hpp"

namespace hip_kernel_provider::kernel_ingestor_engine
{
namespace
{
using namespace hipdnn_plugin_sdk::ingestor;
using namespace sdpa_graph;
using data_objects::DataType;
using flydsl_sdpa::integerMetadata;
using flydsl_sdpa::stringMetadata;
using Tensor = data_objects::TensorAttributes;

constexpr unsigned int BASELINE_BLOCK_THREADS = 256;
constexpr unsigned int TUNED_BLOCK_THREADS = 128;
constexpr int64_t MAX_HEAD_DIM = 256;
constexpr int64_t GRID_YZ_LIMIT = 65535;
// Triton uses signed i32 for row/column coordinates and causal interval arithmetic.
constexpr int64_t SEQUENCE_LIMIT = INT32_LIMIT / 4;
constexpr int64_t WAVE_SIZE = 32;
constexpr std::string_view ARCH = "gfx1250";
constexpr unsigned int DIRECT_TAIL_ALIGNMENT = 16;
constexpr int64_t DIRECT_TAIL_KERNARG_BYTES = 72;
constexpr std::string_view DIRECT_TAIL_ABI = "direct_tail_v1";
constexpr std::string_view DIRECT_TAIL_SYMBOL = "attn_fwd_direct_tail";

using Strides = std::array<int64_t, 3>; // batch, head, sequence in elements

enum class Operand : size_t
{
    Q,
    K,
    V,
    O,
    LSE,
    COUNT
};

constexpr size_t index(Operand operand)
{
    return static_cast<size_t>(operand);
}

constexpr size_t NUM_OPERANDS = index(Operand::COUNT);

std::string_view dtypeName(DataType dtype)
{
    switch(dtype)
    {
    case DataType::HALF:
        return "fp16";
    case DataType::BFLOAT16:
        return "bf16";
    case DataType::FLOAT:
        return "fp32";
    default:
        return {};
    }
}

bool supportedDevice(const DeviceProperties& device)
{
    return hipdnn_plugin_sdk::stripArchFeatures(device.gcnArchName) == ARCH
           && (device.warpSize == 0 || device.warpSize == WAVE_SIZE);
}

bool supportedFeatures(const data_objects::SdpaAttributes& a, DataType dtype)
{
    const auto mma = a.mma_core_mode();
    const bool supportedMma
        = mma == DataType::UNSET
          || (dtype == DataType::FLOAT ? mma == DataType::FLOAT
                                       : mma == DataType::HALF || mma == DataType::BFLOAT16);
    return supportedMma && a.implementation() == data_objects::AttentionImplementation::AUTO
           && !a.attn_mask_tensor_uid().has_value() && !a.sink_token_tensor_uid().has_value()
           && !a.alibi_mask() && !a.padding_mask() && !a.seq_len_q_tensor_uid().has_value()
           && !a.seq_len_kv_tensor_uid().has_value() && !a.cu_seq_len_q_tensor_uid().has_value()
           && !a.cu_seq_len_kv_tensor_uid().has_value() && !a.max_seq_len_kv().has_value()
           && !a.page_table_k_tensor_uid().has_value() && !a.page_table_v_tensor_uid().has_value()
           && !a.block_mask_tensor_uid().has_value()
           && a.dropout_probability().value_or(0.0F) == 0.0F && !a.seed_tensor_uid().has_value()
           && !a.offset_tensor_uid().has_value() && !a.dropout_mask_tensor_uid().has_value()
           && !a.dropout_scale_tensor_uid().has_value() && !a.rng_dump_tensor_uid().has_value()
           && !a.max_tensor_uid().has_value() && !a.sum_exp_tensor_uid().has_value()
           && !a.descale_q_tensor_uid().has_value() && !a.descale_k_tensor_uid().has_value()
           && !a.descale_v_tensor_uid().has_value() && !a.descale_s_tensor_uid().has_value()
           && !a.scale_s_tensor_uid().has_value() && !a.scale_o_tensor_uid().has_value()
           && !a.amax_s_tensor_uid().has_value() && !a.amax_o_tensor_uid().has_value();
}

std::optional<int64_t> causalType(const data_objects::SdpaAttributes& attributes)
{
    const auto mask = flydsl_sdpa::resolveMaskBounds(attributes);
    if(!mask || mask->left != flydsl_sdpa::UNBOUNDED)
    {
        return std::nullopt;
    }
    if(mask->right == flydsl_sdpa::UNBOUNDED)
    {
        return 0;
    }
    return mask->right == 0 ? std::optional<int64_t>(mask->alignBottomRight ? 2 : 1) : std::nullopt;
}

bool denseOperand(const Tensor& tensor, DataType dtype, bool output, bool stats = false)
{
    if(!isWellFormedOperand(tensor) || tensor.ragged_offset_tensor_uid().has_value()
       || tensor.data_type() != dtype || (!stats && tensor.strides()->Get(HEAD_SIZE_AXIS) != 1))
    {
        return false;
    }
    const int64_t elementBytes = dtype == DataType::FLOAT ? 4 : 2;
    if(!declaresAlignment(tensor, elementBytes))
    {
        return false;
    }
    // Offsets are i64 in the compiled kernel. Include room for masked tile lanes: they
    // still compute addresses, although no load or store is issued for those lanes.
    int64_t last = 0;
    for(uint32_t axis = 0; axis < SDPA_RANK; ++axis)
    {
        const auto dim = tensor.dims()->Get(axis);
        const auto stride = tensor.strides()->Get(axis);
        if(dim > INT32_LIMIT || stride < 0 || (dim > 1 && stride == 0))
        {
            return false;
        }
        const int64_t reach = axis == SEQ_AXIS ? dim + 63 : dim - 1; // BLOCK_M/N <= 64
        const auto term = checkedProduct({reach, stride});
        if(!term
           || *term > std::numeric_limits<int64_t>::max() / elementBytes - last - MAX_HEAD_DIM)
        {
            return false;
        }
        last += *term;
    }
    return !output || elementsDoNotOverlap(tensor);
}

bool hasDims(const Tensor& tensor, int64_t b, int64_t h, int64_t s, int64_t d)
{
    return tensor.dims()->Get(BATCH_AXIS) == b && tensor.dims()->Get(HEAD_AXIS) == h
           && tensor.dims()->Get(SEQ_AXIS) == s && tensor.dims()->Get(HEAD_SIZE_AXIS) == d;
}

struct Problem
{
    SdpaShape shape;
    int64_t valueWidth;
    int64_t mask;
};

std::optional<BoundTokens> graphMatches(const MatchContext& context)
{
    const auto* a = sdpaNode(context);
    if(!supportedDevice(context.deviceProperties) || a == nullptr || !computesInFloat(context)
       || flydsl_sdpa::usesUnreadSchemaFields(context))
    {
        return std::nullopt;
    }
    const auto* q = findTensor(context, a->q_tensor_uid());
    const auto* k = findTensor(context, a->k_tensor_uid());
    const auto* v = findTensor(context, a->v_tensor_uid());
    const auto* o = findTensor(context, a->o_tensor_uid());
    if(q == nullptr || k == nullptr || v == nullptr || o == nullptr
       || dtypeName(q->data_type()).empty() || !supportedFeatures(*a, q->data_type())
       || !causalType(*a))
    {
        return std::nullopt;
    }
    const auto dtype = q->data_type();
    if(!denseOperand(*q, dtype, false) || !denseOperand(*k, dtype, false)
       || !denseOperand(*v, dtype, false) || !denseOperand(*o, dtype, true))
    {
        return std::nullopt;
    }
    const auto p = problemFor(*q, *k);
    const auto dv = v->dims()->Get(HEAD_SIZE_AXIS);
    if(p.headSize > MAX_HEAD_DIM || dv > MAX_HEAD_DIM || p.seqLenQ > SEQUENCE_LIMIT
       || p.seqLenKv > SEQUENCE_LIMIT || p.numQueryHeads % p.numKvHeads != 0
       || !hasDims(*k, p.batch, p.numKvHeads, p.seqLenKv, p.headSize)
       || !hasDims(*v, p.batch, p.numKvHeads, p.seqLenKv, dv)
       || !hasDims(*o, p.batch, p.numQueryHeads, p.seqLenQ, dv))
    {
        return std::nullopt;
    }
    const auto isInput = [&](int64_t uid) {
        return uid == a->q_tensor_uid() || uid == a->k_tensor_uid() || uid == a->v_tensor_uid()
               || (a->scale_tensor_uid().has_value() && uid == *a->scale_tensor_uid());
    };
    if(isInput(a->o_tensor_uid())
       || a->generate_stats().value_or(a->stats_tensor_uid().has_value())
              != a->stats_tensor_uid().has_value())
    {
        return std::nullopt;
    }
    if(const auto uid = a->stats_tensor_uid(); uid.has_value())
    {
        const auto* stats = findTensor(context, *uid);
        if(stats == nullptr || isInput(*uid) || *uid == a->o_tensor_uid()
           || !denseOperand(*stats, DataType::FLOAT, true, true)
           || !hasDims(*stats, p.batch, p.numQueryHeads, p.seqLenQ, 1))
        {
            return std::nullopt;
        }
    }
    if(a->scale_tensor_uid().has_value()
           ? (a->attn_scale_value().has_value()
              || !flydsl_sdpa::isServableScaleTensor(context, *a->scale_tensor_uid()))
           : !flydsl_sdpa::isServableScale(
                 static_cast<double>(a->attn_scale_value().value_or(1.0F))))
    {
        return std::nullopt;
    }
    // The graph already stores all needed operands. No scratch or external state is
    // allocated just to match it, and there are no tokens for declarative matchers.
    return BoundTokens{};
}

int64_t sequenceBin(int64_t length)
{
    return length <= 64 ? 0 : length <= 256 ? 1 : 2;
}

struct Launch
{
    std::array<unsigned int, 3> grid;
    unsigned int sharedBytes;
    unsigned int blockThreads;
    bool padded;
    bool persistent;
    bool vectorAligned = false;
    bool directTail = false;
};

std::optional<Launch> launchFor(const DeviceProperties& device,
                                const Problem& problem,
                                const KernelDefinition& kernel)
{
    const auto& p = problem.shape;
    const auto width = std::max(p.headSize, problem.valueWidth);
    int64_t tile = 16;
    while(tile < width)
    {
        tile *= 2;
    }
    const bool padded = p.headSize != tile || problem.valueWidth != tile;
    const auto blockM = integerMetadata(kernel, "block_m").value_or(0);
    const auto blockN = integerMetadata(kernel, "block_n").value_or(0);
    const auto bins = integerMetadata(kernel, "seq_bins").value_or(0);
    const auto shared = integerMetadata(kernel, "shared_bytes").value_or(-1);
    const auto blockThreads = integerMetadata(kernel, "block_size").value_or(0);
    const auto aligned = integerMetadata(kernel, "vector_aligned").value_or(0);
    const bool tuned = blockThreads == TUNED_BLOCK_THREADS;
    const bool persistent = !tuned && problem.mask != 0;
    // Only these aligned exact-width windows were qualified with four waves.
    const auto inLongWindow = [](int64_t length) { return length >= 1024 && length <= 8192; };
    const bool tunedTile = !padded && aligned == 1 && p.dataType != DataType::FLOAT && blockN == 64
                           && ((tile == 64 && blockM == 32 && problem.mask != 0 && p.seqLenQ <= 256
                                && p.seqLenKv <= 256)
                               || (tile == 128 && blockM == 64 && inLongWindow(p.seqLenQ)
                                   && inLongWindow(p.seqLenKv)));
    const bool baselineTile
        = (blockM == 16 && blockN == 16) || ((blockM == 32 || blockM == 64) && blockN == 32);
    if(tuned ? !tunedTile : (blockThreads != BASELINE_BLOCK_THREADS || !baselineTile))
    {
        return std::nullopt;
    }
    const int64_t binMask = int64_t{1} << (3 * sequenceBin(p.seqLenQ) + sequenceBin(p.seqLenKv));
    // Exact source arguments (184 bytes) plus Triton's two scratch pointers,
    // with optional dimensions and the aligned persistent-counter argument pair.
    const int64_t kernargSize = 200 + (padded ? 8 : 0) + (persistent ? 16 : 0);
    if(kernel.source.kind != KernelSourceKind::KPACK
       || stringMetadata(kernel, "dtype") != dtypeName(p.dataType)
       || integerMetadata(kernel, "head_dim_max") != tile
       || integerMetadata(kernel, "padded_head") != static_cast<int64_t>(padded)
       || integerMetadata(kernel, "causal_type") != problem.mask
       || integerMetadata(kernel, "persistent_type") != (persistent ? 2 : 0)
       || integerMetadata(kernel, "grid_cu_multip") != 2
       // block_size selects the qualified schedule above; the explicit ABI must match it.
       || integerMetadata(kernel, "kernarg_size") != kernargSize || bins <= 0
       || bins >= (int64_t{1} << 9) || (bins & binMask) == 0 || shared < 0
       || shared > std::numeric_limits<unsigned int>::max()
       || (device.sharedMemPerBlock != 0 && static_cast<size_t>(shared) > device.sharedMemPerBlock))
    {
        return std::nullopt;
    }

    const auto queryTiles = (p.seqLenQ - 1) / blockM + 1;
    const auto threads = static_cast<unsigned int>(blockThreads);
    const int64_t gridXLimit = std::numeric_limits<unsigned int>::max() / threads;
    const auto lds = static_cast<unsigned int>(shared);
    if(!persistent)
    {
        if(queryTiles > gridXLimit || p.batch > GRID_YZ_LIMIT || p.numQueryHeads > GRID_YZ_LIMIT)
        {
            return std::nullopt;
        }
        return Launch{{static_cast<unsigned int>(queryTiles),
                       static_cast<unsigned int>(p.numQueryHeads),
                       static_cast<unsigned int>(p.batch)},
                      lds,
                      threads,
                      padded,
                      persistent};
    }

    // Match AOTriton's grid: two workgroups per unit reported by HIP. Both tile count
    // and final queue tickets (one extra per workgroup) must fit the signed i32 counter.
    const auto tiles = checkedProduct({queryTiles, p.numQueryHeads, p.batch});
    if(!tiles || device.multiProcessorCount <= 0)
    {
        return std::nullopt;
    }
    const auto groups = std::min(*tiles, int64_t{2} * device.multiProcessorCount);
    if(groups > gridXLimit || *tiles > INT32_LIMIT - groups)
    {
        return std::nullopt;
    }
    return Launch{{static_cast<unsigned int>(groups), 1, 1}, lds, threads, padded, persistent};
}

// kernel_match follows graph_match. prepare also checks the graph, including for
// restored plans, before reading its matched tensor attributes again.
const Tensor& tensorFor(const MatchContext& context, int64_t uid)
{
    return flydsl_sdpa::requireSdpaTensor(context, uid, "aotriton_sdpa_gfx1250");
}

// Direct-tail pitches are computed from the geometry in the kernel. Accept only
// the corresponding compact layout and promise 16-byte base (not row) alignment.
bool directTailLayout(const Tensor& t, std::string_view layout)
{
    const auto& d = *t.dims();
    const auto& s = *t.strides();
    const auto h = d.Get(HEAD_AXIS);
    const auto seq = d.Get(SEQ_AXIS);
    const auto width = d.Get(HEAD_SIZE_AXIS);
    const auto batchPitch = checkedProduct({h, seq, width});
    const auto extentBytes = checkedProduct({d.Get(BATCH_AXIS), h, seq, width, 2});
    if(!batchPitch || !extentBytes || *extentBytes > INT32_LIMIT
       || !declaresAlignment(t, DIRECT_TAIL_ALIGNMENT) || s.Get(BATCH_AXIS) != *batchPitch)
    {
        return false;
    }
    if(layout == "bshd")
    {
        return s.Get(HEAD_AXIS) == width && s.Get(SEQ_AXIS) == *batchPitch / seq;
    }
    return layout == "bhsd" && s.Get(HEAD_AXIS) == *batchPitch / h && s.Get(SEQ_AXIS) == width;
}

std::optional<Launch> directTailLaunch(const MatchContext& context,
                                      const data_objects::SdpaAttributes& a,
                                      const KernelDefinition& kernel,
                                      const Problem& problem,
                                      const std::array<const Tensor*, 4>& operands)
{
    const auto& p = problem.shape;
    const auto mask = problem.mask;
    const auto blockM = integerMetadata(kernel, "block_m").value_or(0);
    const auto blockN = integerMetadata(kernel, "block_n").value_or(0);
    const auto threads = integerMetadata(kernel, "block_size").value_or(0);
    const auto shared = integerMetadata(kernel, "shared_bytes").value_or(-1);
    const auto layout = stringMetadata(kernel, "layout");
    const auto cap = mask == 1 ? std::min(p.seqLenQ, p.seqLenKv) : p.seqLenKv;
    const auto singleTile = integerMetadata(kernel, "single_tile");
    const auto inWindow = [](int64_t x, std::optional<int64_t> min, std::optional<int64_t> max) {
        return min && max && *min <= x && x <= *max;
    };
    // graphMatches already verifies the common dense inference features and both KV head
    // counts. The measured path does not implement stats, scale tensors or a forced MMA mode.
    if(a.stats_tensor_uid().has_value() || a.scale_tensor_uid().has_value()
       || a.mma_core_mode() != DataType::UNSET || p.dataType == DataType::FLOAT
       || (mask == 2 && p.seqLenKv < p.seqLenQ) || problem.valueWidth != p.headSize
       || kernel.source.kind != KernelSourceKind::KPACK || kernel.source.symbol != DIRECT_TAIL_SYMBOL
       || integerMetadata(kernel, "kernarg_size") != DIRECT_TAIL_KERNARG_BYTES
       || stringMetadata(kernel, "dtype") != dtypeName(p.dataType)
       || p.batch > integerMetadata(kernel, "max_batch").value_or(0)
       || integerMetadata(kernel, "heads_q") != p.numQueryHeads
       || integerMetadata(kernel, "group") != p.numQueryHeads / p.numKvHeads
       || !inWindow(p.seqLenQ,
                    integerMetadata(kernel, "min_seq_q"),
                    integerMetadata(kernel, "max_seq_q"))
       || !inWindow(p.seqLenKv,
                    integerMetadata(kernel, "min_seq_kv"),
                    integerMetadata(kernel, "max_seq_kv"))
       || integerMetadata(kernel, "head_dim") != p.headSize
       || integerMetadata(kernel, "causal_type") != mask
       || !singleTile || (*singleTile != 0 && (*singleTile != 1 || cap > blockN)) || !layout
       || !std::all_of(operands.begin(),
                       operands.end(),
                       [&](const Tensor* t) { return directTailLayout(*t, *layout); })
       || (blockM != 16 && blockM != 64) || (blockN != 32 && blockN != 64 && blockN != 128)
       || (threads != WAVE_SIZE && threads != 2 * WAVE_SIZE && threads != 4 * WAVE_SIZE)
       || shared < 0 || shared > std::numeric_limits<unsigned int>::max()
       || (context.deviceProperties.sharedMemPerBlock != 0
           && static_cast<size_t>(shared) > context.deviceProperties.sharedMemPerBlock))
    {
        return std::nullopt;
    }

    // Linear workgroup order is head, then batch, then query tile as in the prototype.
    const auto queryTiles = (p.seqLenQ - 1) / blockM + 1;
    const auto batchHeads = checkedProduct({p.batch, p.numQueryHeads});
    if(!batchHeads || *batchHeads > std::numeric_limits<unsigned int>::max() / threads
       || queryTiles > GRID_YZ_LIMIT)
    {
        return std::nullopt;
    }
    return Launch{{static_cast<unsigned int>(*batchHeads),
                   static_cast<unsigned int>(queryTiles),
                   1},
                  static_cast<unsigned int>(shared),
                  static_cast<unsigned int>(threads),
                  false,
                  false,
                  true,
                  true};
}

std::optional<Launch> matchCandidate(const MatchContext& context, const KernelDefinition& kernel)
{
    const auto* a = sdpaNode(context);
    if(a == nullptr || !supportedDevice(context.deviceProperties))
    {
        return std::nullopt;
    }
    const auto& q = tensorFor(context, a->q_tensor_uid());
    const auto& k = tensorFor(context, a->k_tensor_uid());
    const auto& v = tensorFor(context, a->v_tensor_uid());
    const auto mask = causalType(*a);
    const auto alignment = integerMetadata(kernel, "vector_aligned").value_or(0);
    if(!mask)
    {
        return std::nullopt;
    }
    const auto problem = Problem{problemFor(q, k), v.dims()->Get(HEAD_SIZE_AXIS), *mask};
    if(kernel.tryGetMetadata("abi"))
    {
        if(stringMetadata(kernel, "abi") != DIRECT_TAIL_ABI)
        {
            return std::nullopt;
        }
        const auto& o = tensorFor(context, a->o_tensor_uid());
        return directTailLaunch(context, *a, kernel, problem, {&q, &k, &v, &o});
    }
    auto launch = launchFor(context.deviceProperties, problem, kernel);
    if(!launch || (alignment != 0 && alignment != 1))
    {
        return std::nullopt;
    }
    const auto vectorRows = [](const Tensor& t) {
        return declaresAlignment(t, 16) && t.strides()->Get(BATCH_AXIS) % 8 == 0
               && t.strides()->Get(HEAD_AXIS) % 8 == 0 && t.strides()->Get(SEQ_AXIS) % 8 == 0;
    };
    const auto* stats
        = a->stats_tensor_uid().has_value() ? findTensor(context, *a->stats_tensor_uid()) : nullptr;
    const bool vectorAligned = !launch->padded && q.data_type() != DataType::FLOAT && vectorRows(q)
                               && vectorRows(k) && vectorRows(v)
                               && vectorRows(tensorFor(context, a->o_tensor_uid()))
                               && (stats == nullptr || declaresAlignment(*stats, 16));
    if(vectorAligned != (alignment == 1))
    {
        return std::nullopt;
    }
    launch->vectorAligned = vectorAligned;
    return launch;
}

bool kernelMatches(const MatchContext& context,
                   const BoundTokens& /*bound*/,
                   const KernelDefinition& kernel)
{
    return matchCandidate(context, kernel).has_value();
}

double score(const MatchContext& /*context*/,
             const BoundTokens& /*bound*/,
             const KernelDefinition& kernel)
{
    return static_cast<double>(kernel.priority);
}

// ASTSource specializes away unused arguments. Exact-width rows leave out both head
// dimensions; nonpersistent rows leave out the counter and Batch. LSE strides
// are always present. The pinned Triton backend appends two explicit pointer
// slots (global scratch, profiling scratch); these objects require neither.
std::vector<KernelArgument> signatureFor(const Launch& launch)
{
    const KernelArgument pointer{"global_buffer", static_cast<uint32_t>(sizeof(void*)), 0, ""};
    const KernelArgument f32{"by_value", sizeof(float), 0, ""};
    const KernelArgument i32{"by_value", sizeof(int32_t), 0, ""};
    const KernelArgument i64{"by_value", sizeof(int64_t), 0, ""};
    if(launch.directTail)
    {
        // Q, K, V, O, Hq, Hkv, Sq, Sk, scale, and two unused scratch pointers.
        return {pointer, pointer, pointer, pointer, i32, i32, i32, i32, f32, pointer, pointer};
    }
    std::vector<KernelArgument> signature{pointer, pointer, pointer, f32, pointer, pointer};
    signature.insert(signature.end(), 12, i64);
    signature.insert(signature.end(), launch.padded ? 6 : 4, i32);
    if(launch.persistent)
    {
        signature.insert(signature.end(), {pointer, i32});
    }
    signature.insert(signature.end(), 3, i64);
    signature.insert(signature.end(), 2, pointer);
    return signature;
}

Strides stridesOf(const Tensor& tensor)
{
    const auto& s = *tensor.strides();
    return {s.Get(BATCH_AXIS), s.Get(HEAD_AXIS), s.Get(SEQ_AXIS)};
}

struct Prepared final : PreparedDispatch
{
    explicit Prepared(IngestorKernelCode&& kernelCode)
        : code(std::move(kernelCode))
    {
    }

    IngestorKernelCode code;
    std::array<int64_t, NUM_OPERANDS> uids{};
    std::array<Strides, NUM_OPERANDS> strides{};
    SdpaShape shape;
    int32_t valueWidth = 0;
    float defaultScale = 1.0F;
    std::optional<hipdnn_plugin_sdk::ScalarOperand> scalar;
    bool stats = false;
    bool padded = false;
    bool persistent = false;
    bool vectorAligned = false;
    bool directTail = false;
};

[[noreturn]] void invalid(const char* message)
{
    throw hipdnn_plugin_sdk::HipdnnPluginException(HIPDNN_PLUGIN_STATUS_BAD_PARAM, message);
}

class DispatchHandler final : public IKernelDispatchHandler<Handle>
{
public:
    explicit DispatchHandler(compilation::KpackModuleCache& cache)
        : _loader(cache)
    {
    }

    size_t workspaceBytes(const MatchContext& /*context*/,
                          const BoundTokens& /*bound*/,
                          const KernelDefinition& kernel) const override
    {
        return !kernel.tryGetMetadata("abi") && integerMetadata(kernel, "persistent_type") == 2
                   ? sizeof(int32_t)
                   : 0;
    }

    std::unique_ptr<PreparedDispatch> prepare(const MatchContext& context,
                                              const BoundTokens& /*bound*/,
                                              const KernelDefinition& kernel) const override
    {
        const auto launch = graphMatches(context) ? matchCandidate(context, kernel) : std::nullopt;
        if(!launch)
        {
            invalid("aotriton_sdpa_gfx1250: incompatible kernel candidate");
        }
        auto code = buildIngestorKernelCode(_loader, context, kernel, signatureFor(*launch));
        code.setBlockSize(launch->blockThreads, 1, 1);
        code.setGridSize(launch->grid[0], launch->grid[1], launch->grid[2]);
        code.setSharedMemBytes(launch->sharedBytes);

        const auto& a = *sdpaNode(context);
        auto prepared = std::make_unique<Prepared>(std::move(code));
        prepared->stats = a.stats_tensor_uid().has_value();
        prepared->directTail = launch->directTail;
        prepared->uids = {a.q_tensor_uid(),
                          a.k_tensor_uid(),
                          a.v_tensor_uid(),
                          a.o_tensor_uid(),
                          a.stats_tensor_uid().value_or(0)};
        prepared->shape = problemFor(tensorFor(context, a.q_tensor_uid()),
                                     tensorFor(context, a.k_tensor_uid()));
        prepared->defaultScale = a.attn_scale_value().value_or(1.0F);
        prepared->vectorAligned = launch->vectorAligned;
        if(prepared->directTail)
        {
            return prepared;
        }
        for(size_t i = 0; i < (prepared->stats ? NUM_OPERANDS : index(Operand::LSE)); ++i)
        {
            prepared->strides[i] = stridesOf(tensorFor(context, prepared->uids[i]));
        }
        prepared->valueWidth = static_cast<int32_t>(
            tensorFor(context, a.v_tensor_uid()).dims()->Get(HEAD_SIZE_AXIS));
        if(a.scale_tensor_uid().has_value())
        {
            prepared->scalar = hipdnn_plugin_sdk::makeScalarOperand(
                context.graph.getTensorMap(), *a.scale_tensor_uid(), "scale");
        }
        prepared->padded = launch->padded;
        prepared->persistent = launch->persistent;
        return prepared;
    }

    void launch(const Handle& handle,
                const PreparedDispatch& dispatch,
                const hipdnnPluginDeviceBuffer_t* buffers,
                uint32_t count,
                void* workspace) const override
    {
        const auto& p = dynamic_cast<const Prepared&>(dispatch);
        const auto& shape = p.shape;
        const size_t elementBytes = shape.dataType == DataType::FLOAT ? 4 : 2;
        std::array<void*, NUM_OPERANDS> pointers{};
        for(size_t i = 0; i < (p.stats ? NUM_OPERANDS : index(Operand::LSE)); ++i)
        {
            auto* ptr = hipdnn_plugin_sdk::findDeviceBuffer(p.uids[i], buffers, count).ptr;
            const size_t alignment = p.vectorAligned ? DIRECT_TAIL_ALIGNMENT
                                     : i == index(Operand::LSE) ? sizeof(float)
                                                               : elementBytes;
            if(ptr == nullptr || reinterpret_cast<uintptr_t>(ptr) % alignment != 0)
            {
                invalid("aotriton_sdpa_gfx1250: null or misaligned device operand");
            }
            if(i >= index(Operand::O)
               && std::find(pointers.begin(), pointers.end(), ptr) != pointers.end())
            {
                invalid("aotriton_sdpa_gfx1250: aliased output");
            }
            pointers[i] = ptr;
        }
        if(p.directTail)
        {
            const auto stream = handle.getStream();
            void* scratch = nullptr;
            p.code.kernelForStream(stream).launch(stream,
                                                  pointers[index(Operand::Q)],
                                                  pointers[index(Operand::K)],
                                                  pointers[index(Operand::V)],
                                                  pointers[index(Operand::O)],
                                                  static_cast<int32_t>(shape.numQueryHeads),
                                                  static_cast<int32_t>(shape.numKvHeads),
                                                  static_cast<int32_t>(shape.seqLenQ),
                                                  static_cast<int32_t>(shape.seqLenKv),
                                                  p.defaultScale,
                                                  scratch,
                                                  scratch);
            return;
        }
        const auto scale
            = p.scalar.has_value()
                  ? hipdnn_plugin_sdk::toDouble(
                        hipdnn_plugin_sdk::resolveScalarOperand(*p.scalar, buffers, count))
                  : static_cast<double>(p.defaultScale);
        if(!flydsl_sdpa::isServableScale(scale))
        {
            invalid("aotriton_sdpa_gfx1250: scale must be finite and at most 2^20 in magnitude");
        }

        const auto stream = handle.getStream();
        auto& kernel = p.code.kernelForStream(stream);
        if(p.persistent)
        {
            if(workspace == nullptr
               || reinterpret_cast<uintptr_t>(workspace) % alignof(int32_t) != 0
               || std::find(pointers.begin(), pointers.end(), workspace) != pointers.end())
            {
                invalid(
                    "aotriton_sdpa_gfx1250: a separate, aligned work queue counter is required");
            }
            // Every execution (including each graph replay) starts a new tile queue.
            const auto status = hipMemsetAsync(workspace, 0, sizeof(int32_t), stream);
            if(status != hipSuccess)
            {
                throw hipdnn_plugin_sdk::HipdnnPluginException(
                    HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
                    std::string("aotriton_sdpa_gfx1250: could not clear the tile counter: ")
                        + hipGetErrorString(status));
            }
        }

        const auto& s = p.strides;
        const auto scaleF32 = static_cast<float>(scale);
        const auto headsQ = static_cast<int32_t>(shape.numQueryHeads);
        const auto headsK = static_cast<int32_t>(shape.numKvHeads);
        const auto seqQ = static_cast<int32_t>(shape.seqLenQ);
        const auto seqK = static_cast<int32_t>(shape.seqLenKv);
        const auto widthQk = static_cast<int32_t>(shape.headSize);
        const auto batch = static_cast<int32_t>(shape.batch);
        const auto& q = s[index(Operand::Q)];
        const auto& k = s[index(Operand::K)];
        const auto& v = s[index(Operand::V)];
        const auto& o = s[index(Operand::O)];
        const auto& lse = s[index(Operand::LSE)];
        const auto dispatchWith = [&](const auto&... specializedArgs) {
            void* scratch = nullptr;
            kernel.launch(stream,
                          pointers[index(Operand::Q)],
                          pointers[index(Operand::K)],
                          pointers[index(Operand::V)],
                          scaleF32,
                          pointers[index(Operand::LSE)],
                          pointers[index(Operand::O)],
                          q[0],
                          q[1],
                          q[2],
                          k[0],
                          k[1],
                          k[2],
                          v[0],
                          v[1],
                          v[2],
                          o[0],
                          o[1],
                          o[2],
                          headsQ,
                          headsK,
                          seqQ,
                          seqK,
                          specializedArgs...,
                          lse[0],
                          lse[1],
                          lse[2],
                          scratch,
                          scratch);
        };
        if(p.padded && p.persistent)
        {
            dispatchWith(widthQk, p.valueWidth, workspace, batch);
        }
        else if(p.padded)
        {
            dispatchWith(widthQk, p.valueWidth);
        }
        else if(p.persistent)
        {
            dispatchWith(workspace, batch);
        }
        else
        {
            dispatchWith();
        }
    }

private:
    compilation::KpackKernelLoader _loader;
};

compilation::KpackModuleCache& moduleCache()
{
    static compilation::KpackModuleCache s_cache;
    return s_cache;
}
} // namespace

void registerAotritonSdpaGfx1250Symbols(SymbolScope<Handle>& scope)
{
    static const DispatchHandler s_handler(moduleCache());
    scope.add("hipkernel.aotriton_sdpa_gfx1250.graph_match", &graphMatches);
    scope.add("hipkernel.aotriton_sdpa_gfx1250.kernel_match", &kernelMatches);
    scope.add("hipkernel.aotriton_sdpa_gfx1250.score", &score);
    scope.add("hipkernel.aotriton_sdpa_gfx1250.dispatch", &s_handler);
}

void resetAotritonSdpaGfx1250ModuleCache()
{
    moduleCache().clear();
}
} // namespace hip_kernel_provider::kernel_ingestor_engine

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_AOTRITON
