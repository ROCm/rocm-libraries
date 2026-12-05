// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_AOTRITON_BWD)

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include <hipdnn_plugin_sdk/ArchMatch.hpp>
#include <hipdnn_plugin_sdk/PluginDeviceBuffers.hpp>
#include <hipdnn_plugin_sdk/PluginException.hpp>
#include <hipdnn_plugin_sdk/PluginLogging.hpp>
#include <hipdnn_plugin_sdk/RuntimePassByValue.hpp>
#include <hipdnn_plugin_sdk/ingestor/IKernelDispatchHandler.hpp>
#include <hipdnn_plugin_sdk/ingestor/SymbolScope.hpp>

#include "compilation/KpackKernelLoader.hpp"
#include "compilation/KpackModuleCache.hpp"
#include "core/Handle.hpp"
#include "engines/kernel_ingestor_engine/IngestorKernelCode.hpp"
#include "engines/kernel_ingestor_engine/IngestorPacks.hpp"
#include "engines/kernel_ingestor_engine/KernelIngestorEngine.hpp"
#include "engines/kernel_ingestor_engine/LaunchKernelDefinition.hpp"
#include "engines/kernel_ingestor_engine/packs/FlydslSdpaBwdCommon.hpp"

namespace hip_kernel_provider::kernel_ingestor_engine
{
namespace
{
using namespace hipdnn_plugin_sdk::ingestor;
namespace bwd = flydsl_sdpa_bwd;
using bwd::SdpaBwdProblem;
using bwd::data_objects::DataType;
using sdpa_graph::checkedProduct;

// Offline AOTriton/Triton objects only. Prep packs Stats and computes
// Delta = sum(O * dO); the selected gradient family determines the L base.

constexpr std::string_view ENGINE = "aotriton_sdpa_bwd_gfx1250";
constexpr int64_t PREP_ROWS = 32;
constexpr unsigned int BLOCK_THREADS = 128;
constexpr std::array<int64_t, 4> WIDTHS{32, 64, 128, 256};
constexpr int64_t GRID_YZ_LIMIT = 65535;
// The Triton kernels use signed i32 row coordinates and causal interval arithmetic.
constexpr int64_t SEQUENCE_LIMIT = sdpa_graph::INT32_LIMIT / 4;
constexpr size_t WORKSPACE_ALIGNMENT = 256;
constexpr size_t OPERAND_ALIGNMENT = bwd::detail::REQUIRED_ALIGNMENT_BYTES;
constexpr int64_t LONG_DENSE_PREP_ROWS = 128;
constexpr int64_t LONG_DENSE_GRADIENT_ROWS = 64;
constexpr size_t LONG_DENSE_WORKSPACE_CAP = 64 * 1024 * 1024;

enum Stage : size_t
{
    PREP,
    DKDV,
    DQ_STAGE,
    STAGE_COUNT
};
constexpr std::array<const char*, STAGE_COUNT> LAUNCH_NAMES{"prep", "dkdv", "dq"};
constexpr std::array<const char*, STAGE_COUNT> SHARED_FIELDS{
    "prep_shared_bytes", "dkdv_shared_bytes", "dq_shared_bytes"};

enum Operand : size_t
{
    Q,
    K,
    V,
    O,
    DO,
    STATS,
    Q_LENGTH,
    KV_LENGTH,
    DQ,
    DK,
    DV,
    OPERAND_COUNT
};
using Uids = std::array<int64_t, OPERAND_COUNT>;
using Pointers = std::array<void*, OPERAND_COUNT>;
using OperandBytes = std::array<size_t, OPERAND_COUNT>;

struct Workspace
{
    size_t deltaOffset;
    size_t bytes;
};

std::optional<Workspace> workspaceFor(const SdpaBwdProblem& p)
{
    // Both planes are dense fp32 [B, Hq, Sq], independent of the caller's Stats strides.
    const auto bytes
        = checkedProduct({p.batch, p.numHeads, p.seqLenQ, bwd::detail::STATS_BYTES_PER_ELEMENT});
    constexpr size_t LIMIT = static_cast<size_t>(std::numeric_limits<std::ptrdiff_t>::max());
    if(!bytes || *bytes <= 0 || static_cast<uint64_t>(*bytes) > LIMIT - (WORKSPACE_ALIGNMENT - 1))
    {
        return std::nullopt;
    }
    const auto lBytes = static_cast<size_t>(*bytes);
    const auto delta
        = (lBytes + WORKSPACE_ALIGNMENT - 1) / WORKSPACE_ALIGNMENT * WORKSPACE_ALIGNMENT;
    if(lBytes > LIMIT - delta)
    {
        return std::nullopt;
    }
    return Workspace{delta, delta + lBytes};
}

int64_t gradientTile(int64_t width, DataType dtype)
{
    // Wide variants use a smaller score tile to reduce private spills.
    return width == WIDTHS.back() || (dtype == DataType::FLOAT && width >= 128) ? 16 : 32;
}

int64_t tilesFor(int64_t rows, int64_t tile)
{
    return (rows - 1) / tile + 1;
}

bool addressFits(const bwd::Strides& s,
                 int64_t batch,
                 int64_t heads,
                 int64_t rows,
                 int64_t bytes,
                 int64_t paddedRows = PREP_ROWS)
{
    // Masked lanes can still compute an address; allow the full padded tile and width.
    int64_t elements = WIDTHS.back();
    const int64_t limit = std::numeric_limits<int64_t>::max() / bytes;
    const std::array<std::pair<int64_t, int64_t>, 3> axes{
        {{batch - 1, s.batch},
         {heads - 1, s.head},
         {tilesFor(rows, paddedRows) * paddedRows - 1, s.seq}}};
    for(const auto& [count, stride] : axes)
    {
        const auto contribution = checkedProduct({count, stride});
        if(!contribution || *contribution > limit - elements)
        {
            return false;
        }
        elements += *contribution;
    }
    return true;
}

struct BwdBinding
{
    SdpaBwdProblem bwd;
    Uids uids;
};

struct Problem : BwdBinding
{
    Workspace workspace;
    int64_t widthTile;
    int64_t causalType;
};

std::nullopt_t reject(std::string_view cause,
                      std::string_view detail,
                      bool log,
                      std::string_view engine = ENGINE)
{
    if(log)
    {
        const sdpa_graph::DeclinedBy declined{engine, cause};
        HIPDNN_PLUGIN_LOG_INFO(declined << detail);
    }
    return std::nullopt;
}

std::optional<BwdBinding>
    matchBwdBinding(const MatchContext& context, bool log, std::string_view engine = ENGINE)
{
    const auto& device = context.deviceProperties;
    if(hipdnn_plugin_sdk::stripArchFeatures(device.gcnArchName) != "gfx1250"
       || (device.warpSize != 0 && device.warpSize != 32))
    {
        return std::nullopt;
    }

    bwd::MatchOptions options;
    options.acceptFloat = true;
    options.acceptUnalignedDataStrides = true;
    const auto matched = bwd::matchSdpaBackward(context, options);
    if(const auto* failure = std::get_if<bwd::Decline>(&matched))
    {
        return reject(failure->cause, failure->detail, log, engine);
    }
    const auto& p = std::get<SdpaBwdProblem>(matched);
    const auto& a
        = context.graph.getNodeWrapper(0).attributesAs<bwd::data_objects::SdpaBackwardAttributes>();

    // Padding lengths are supported for dense storage, not packed/ragged offsets.
    // The common matcher rejects ALiBi, override shapes and mixed operand dtypes.
    if(p.ragged.any() || (p.paddingMask && p.dtype == DataType::FLOAT))
    {
        return reject("varlen", "ragged layouts and padded FP32 are unsupported", log, engine);
    }
    if(p.biasUid != bwd::NO_UID || p.dbiasUid != bwd::NO_UID)
    {
        return reject("bias", "additive bias and bias gradients are unsupported", log, engine);
    }
    if(p.dropoutP != 0.0F || a.seed_tensor_uid().has_value() || a.offset_tensor_uid().has_value())
    {
        return reject("dropout", "dropout and its RNG operands are unsupported", log, engine);
    }
    return BwdBinding{p,
                      {a.q_tensor_uid(),
                       a.k_tensor_uid(),
                       a.v_tensor_uid(),
                       a.o_tensor_uid(),
                       a.do_tensor_uid(),
                       a.stats_tensor_uid(),
                       p.seqLenQUid,
                       p.seqLenKvUid,
                       a.dq_tensor_uid(),
                       a.dk_tensor_uid(),
                       a.dv_tensor_uid()}};
}

std::optional<Problem> matchProblem(const MatchContext& context, bool log = false)
{
    auto binding = matchBwdBinding(context, log);
    if(!binding)
    {
        return std::nullopt;
    }
    const auto& p = binding->bwd;
    if(p.windowLeft != bwd::NO_WINDOW || (p.masked && p.windowRight != 0))
    {
        return reject("mask", "only unmasked and simple causal attention are supported", log);
    }
    const int64_t causalType = p.masked ? (p.alignBottomRight ? 2 : 1) : 0;
    const auto width
        = std::lower_bound(WIDTHS.begin(), WIDTHS.end(), std::max(p.headDimQk, p.headDimV));
    if(width == WIDTHS.end())
    {
        return reject("shape", "Q/K and V head widths must each be at most 256", log);
    }
    const auto tile = gradientTile(*width, p.dtype);
    const int64_t xLimit = std::numeric_limits<unsigned int>::max() / BLOCK_THREADS;
    if(p.batch > GRID_YZ_LIMIT || p.numHeads > GRID_YZ_LIMIT || p.numKvHeads > GRID_YZ_LIMIT
       || p.seqLenQ > SEQUENCE_LIMIT || p.seqLenKv > SEQUENCE_LIMIT
       || tilesFor(p.seqLenQ, tile) > xLimit || tilesFor(p.seqLenKv, tile) > xLimit)
    {
        return reject("shape", "sequence lengths or grid dimensions exceed launch limits", log);
    }
    for(const auto s : {p.q, p.o, p.dO, p.dQ})
    {
        if(!addressFits(s, p.batch, p.numHeads, p.seqLenQ, p.elementBytes))
        {
            return reject("layout", "query-side tensor byte offsets exceed signed i64", log);
        }
    }
    for(const auto s : {p.k, p.v, p.dK, p.dV})
    {
        if(!addressFits(s, p.batch, p.numKvHeads, p.seqLenKv, p.elementBytes))
        {
            return reject("layout", "KV-side tensor byte offsets exceed signed i64", log);
        }
    }
    if(!addressFits(p.stats, p.batch, p.numHeads, p.seqLenQ, sizeof(float)))
    {
        return reject("layout", "Stats byte offsets exceed signed i64", log);
    }
    const auto workspace = workspaceFor(p);
    if(!workspace)
    {
        return reject("workspace", "L and Delta workspace size overflows", log);
    }
    return Problem{std::move(*binding), *workspace, *width, causalType};
}

std::optional<BoundTokens> graphMatches(const MatchContext& context)
{
    if(!matchProblem(context, true))
    {
        return std::nullopt;
    }
    return BoundTokens{};
}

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

template <typename T, typename Kernel>
const T* metadata(const Kernel& kernel, const char* field)
{
    const auto found = kernel.metadata.find(field);
    return found == kernel.metadata.end() ? nullptr : std::get_if<T>(&found->second);
}

template <typename Kernel>
bool intMetadataEquals(const Kernel& kernel, const char* field, int64_t expected)
{
    const auto* value = metadata<int64_t>(kernel, field);
    return value != nullptr && *value == expected;
}

template <size_t N, typename Kernel>
std::optional<std::array<unsigned int, N>>
    matchKpackStages(const MatchContext& context,
                     const Kernel& kernel,
                     const std::array<const char*, N>& launchNames,
                     const std::array<const char*, N>& sharedFields)
{
    if(kernel.sources.size() != N)
    {
        return std::nullopt;
    }
    const auto ldsLimit = context.deviceProperties.sharedMemPerBlock;
    std::array<unsigned int, N> result{};
    for(size_t i = 0; i < N; ++i)
    {
        const auto source = kernel.sources.find(launchNames[i]);
        const auto* bytes = metadata<int64_t>(kernel, sharedFields[i]);
        if(source == kernel.sources.end() || source->second.kind != KernelSourceKind::KPACK
           || bytes == nullptr || *bytes < 0 || *bytes > std::numeric_limits<unsigned int>::max()
           || (ldsLimit != 0 && static_cast<size_t>(*bytes) > ldsLimit))
        {
            return std::nullopt;
        }
        result[i] = static_cast<unsigned int>(*bytes);
    }
    return result;
}

using SharedBytes = std::array<unsigned int, STAGE_COUNT>;

bool shortDenseShape(const Problem& problem)
{
    const auto& p = problem.bwd;
    const auto packed = [](const auto& stride) { return stride.seq == 64 && stride.head == 8192; };
    return !p.paddingMask && p.dtype == DataType::BFLOAT16 && problem.causalType == 0
           && p.batch == 1 && p.numHeads == 4 && p.numKvHeads == 2
           && p.seqLenQ == 128 && p.seqLenKv == 128 && p.headDimQk == 64 && p.headDimV == 64
           && packed(p.q) && packed(p.k) && packed(p.v) && packed(p.dO)
           && packed(p.dQ) && packed(p.dK) && packed(p.dV);
}

bool paddedDirectD111Shape(const Problem& problem)
{
    const auto& p = problem.bwd;
    if(!p.paddingMask || p.dtype != DataType::BFLOAT16 || problem.causalType != 0
       || p.batch != 4 || p.numHeads != 8 || p.numKvHeads != 8 || p.numVHeads != 8
       || p.seqLenQ != 2048 || p.seqLenKv != 2048 || p.headDimQk != 111 || p.headDimV != 111)
    {
        return false;
    }
    // The direct dQ source uses the validated packed BSHD offsets. Retain
    // the exact fixture layouts for the shared padded prep and dK/dV too.
    const auto packed = [](const bwd::Strides& s) {
        return s.batch == 1818624 && s.head == 111 && s.seq == 888;
    };
    return packed(p.q) && packed(p.k) && packed(p.v) && packed(p.o) && packed(p.dO)
           && packed(p.dQ) && packed(p.dK) && packed(p.dV)
           && p.stats.batch == 16384 && p.stats.head == 2048 && p.stats.seq == 1;
}

constexpr int64_t RECT_Q985_MODE = 4;
constexpr int64_t RECT_Q1024_MODE = 5;

int64_t rectangularLongMode(const Problem& problem)
{
    const auto& p = problem.bwd;
    if(p.batch != 1 || p.numHeads != 9 || p.numKvHeads != 9 || p.numVHeads != 9
       || p.seqLenKv != 62208 || p.headDimQk != 128 || p.headDimV != 128
       || p.dtype != DataType::BFLOAT16 || p.paddingMask || problem.causalType != 0)
    {
        return 0;
    }
    const auto packed = [](const bwd::Strides& s) {
        return s.head == 128 && s.seq == 1152;
    };
    if(!packed(p.o) || p.stats.head != p.seqLenQ || p.stats.seq != 1)
    {
        return 0;
    }
    return p.seqLenQ == 985 ? RECT_Q985_MODE : p.seqLenQ == 1024 ? RECT_Q1024_MODE : 0;
}

bool longDenseShape(const Problem& problem, int64_t mode)
{
    const auto& p = problem.bwd;
    const bool rectangular = mode == RECT_Q985_MODE || mode == RECT_Q1024_MODE;
    if(rectangular && rectangularLongMode(problem) != mode)
    {
        return false;
    }
    const bool singleBatchMha = mode == 1 || rectangular;
    const bool headsMatch = singleBatchMha ? p.numHeads == p.numKvHeads
                            : problem.causalType == 0 ? p.numHeads > p.numKvHeads
                                                      : p.numHeads >= p.numKvHeads;
    const bool supported = singleBatchMha || mode == 3
                               ? problem.causalType == 0 && p.headDimQk == 128
                               : ((problem.causalType != 2 && p.headDimQk == 128)
                                  || (problem.causalType != 0 && p.headDimQk == 256));
    if(p.paddingMask || p.dtype != DataType::BFLOAT16 || !supported
       || !headsMatch || p.numKvHeads != p.numVHeads || (singleBatchMha && p.batch != 1)
       || (!rectangular && std::min(p.seqLenQ, p.seqLenKv) < 1024)
       || p.headDimV != p.headDimQk
       || problem.workspace.bytes > LONG_DENSE_WORKSPACE_CAP
       || (mode == 3 && (p.batch != 16 || p.numHeads != 64 || p.numKvHeads != 8
                         || p.seqLenQ != 8192 || p.seqLenKv != 8192)))
    {
        return false;
    }
    const auto packed = [&](const bwd::Strides& s, int64_t heads, int64_t rows) {
        const auto row = checkedProduct({heads, p.headDimQk});
        const auto batch = row ? checkedProduct({rows, *row}) : std::nullopt;
        const auto extent = row ? checkedProduct({mode == 3 ? 1 : p.batch,
                                                  rows + LONG_DENSE_GRADIENT_ROWS,
                                                  *row, p.elementBytes})
                                : std::nullopt;
        return batch && extent && *extent <= sdpa_graph::INT32_LIMIT && s.head == p.headDimQk
               && s.seq == *row && (p.batch == 1 || s.batch == *batch);
    };
    const auto q = [&](const auto& s) { return packed(s, p.numHeads, p.seqLenQ); };
    const auto kv = [&](const auto& s) { return packed(s, p.numKvHeads, p.seqLenKv); };
    if(!(q(p.q) && kv(p.k) && kv(p.v) && q(p.dO) && q(p.dQ) && kv(p.dK) && kv(p.dV)))
    {
        return false;
    }
    // Prep retains the existing runtime O and Stats strides. Its larger
    // masked row tile needs its own signed-i64 address proof.
    return addressFits(p.o, p.batch, p.numHeads, p.seqLenQ, p.elementBytes,
                       LONG_DENSE_PREP_ROWS)
           && addressFits(p.dO, p.batch, p.numHeads, p.seqLenQ, p.elementBytes,
                          LONG_DENSE_PREP_ROWS)
           && addressFits(p.stats, p.batch, p.numHeads, p.seqLenQ, sizeof(float),
                          LONG_DENSE_PREP_ROWS);
}

bool compactFp32Shape(const Problem& problem)
{
    const auto& p = problem.bwd;
    const auto packed = [](const auto& s) {
        return s.batch == 65536 && s.head == 128 && s.seq == 1024;
    };
    return !p.paddingMask && p.dtype == DataType::FLOAT && problem.causalType == 0
           && p.batch == 64 && p.numHeads == 8 && p.numKvHeads == 8
           && p.seqLenQ == 64 && p.seqLenKv == 64 && p.headDimQk == 128 && p.headDimV == 128
           && packed(p.q) && packed(p.k) && packed(p.v) && packed(p.dO)
           && packed(p.dQ) && packed(p.dK) && packed(p.dV);
}

bool compactFp32CaseMatches(const Problem& problem, int64_t compactCase)
{
    constexpr int64_t SEQUENCE = 512;
    const auto& p = problem.bwd;
    if(p.paddingMask || p.dtype != DataType::FLOAT || problem.causalType != 0
       || p.batch != 64 || p.seqLenQ != SEQUENCE || p.seqLenKv != SEQUENCE)
    {
        return false;
    }

    int64_t heads;
    int64_t width;
    switch(compactCase)
    {
    case 1:
        heads = 8;
        width = 128;
        break;
    case 2:
        heads = 16;
        width = 32;
        break;
    default:
        return false;
    }
    if(p.numHeads != heads || p.numKvHeads != heads || p.numVHeads != heads
       || p.headDimQk != width || p.headDimV != width)
    {
        return false;
    }

    // The shared matcher proves each operand's logical shape and unit D stride.
    // The compact gradients hardcode BSHD addressing for these seven tensors.
    // Prep still reads O and Stats with their runtime strides.
    const int64_t rowStride = heads * width;
    const int64_t batchStride = SEQUENCE * rowStride;
    const auto packed = [&](const bwd::Strides& s) {
        return s.batch == batchStride && s.head == width && s.seq == rowStride;
    };
    return packed(p.q) && packed(p.k) && packed(p.v) && packed(p.dO)
           && packed(p.dQ) && packed(p.dK) && packed(p.dV);
}

template <typename Kernel>
std::optional<SharedBytes>
    matchKernel(const MatchContext& context, const Problem& problem, const Kernel& kernel)
{
    const auto intEquals
        = [&](const char* key, int64_t expected) { return intMetadataEquals(kernel, key, expected); };
    const auto* dtype = metadata<std::string>(kernel, "dtype");
    const auto* blockM = metadata<int64_t>(kernel, "block_m");
    const auto tile = gradientTile(problem.widthTile, problem.bwd.dtype);
    static const std::string s_longDenseField = "long_dense";
    const auto longField = kernel.metadata.find(s_longDenseField);
    const auto* mode = metadata<int64_t>(kernel, "long_dense");
    if(longField != kernel.metadata.end()
       && (mode == nullptr || *mode < 0 || *mode > RECT_Q1024_MODE))
    {
        return std::nullopt;
    }
    const bool longDense = mode != nullptr && *mode != 0;
    const auto longKvTile = problem.widthTile == 256 ? 16 : problem.causalType == 0 ? 64 : 32;
    const auto longQTile = problem.widthTile == 256 ? 32 : 64;
    const auto* prepRows = metadata<int64_t>(kernel, "prep_rows");
    if((longDense && (prepRows == nullptr || *prepRows != LONG_DENSE_PREP_ROWS))
       || (!longDense && prepRows != nullptr && *prepRows != 0))
    {
        return std::nullopt;
    }
    if(dtype == nullptr || *dtype != dtypeName(problem.bwd.dtype) || blockM == nullptr
       || !intEquals("head_dim_max", problem.widthTile)
       || !intEquals("causal_type", problem.causalType)
       || !intEquals("padded", static_cast<int64_t>(problem.bwd.paddingMask))
       || !intEquals("block_n", longDense ? longKvTile : tile)
       || !intEquals("block_size", BLOCK_THREADS))
    {
        return std::nullopt;
    }

    // The new variants share the generic outer tile sizes, so validate the case
    // before allowing a kernel through the legacy/generic block_m match.
    static const std::string s_compactCaseField = "compact_fp32_case";
    const auto compact = kernel.metadata.find(s_compactCaseField);
    int64_t compactCase = 0;
    if(compact != kernel.metadata.end())
    {
        const auto* value = std::get_if<int64_t>(&compact->second);
        if(value == nullptr)
        {
            return std::nullopt;
        }
        compactCase = *value;
    }

    static const std::string s_paddedDirectField = "padded_direct_d111";
    const auto direct = kernel.metadata.find(s_paddedDirectField);
    bool paddedDirect = false;
    if(direct != kernel.metadata.end())
    {
        const auto* value = std::get_if<int64_t>(&direct->second);
        if(value == nullptr || (*value != 0 && *value != 1))
        {
            return std::nullopt;
        }
        paddedDirect = *value == 1;
    }
    if(paddedDirect
       && (longDense || compactCase != 0 || *blockM != 64 || !paddedDirectD111Shape(problem)))
    {
        return std::nullopt;
    }
    if(longDense)
    {
        if(compactCase != 0 || *blockM != longQTile || !longDenseShape(problem, *mode))
        {
            return std::nullopt;
        }
    }
    else if(compactCase != 0)
    {
        if(*blockM != tile || !compactFp32CaseMatches(problem, compactCase))
        {
            return std::nullopt;
        }
    }
    else if(!paddedDirect && *blockM != tile && !(*blockM == 64 && shortDenseShape(problem))
            && !(*blockM == 32 && compactFp32Shape(problem)))
    {
        return std::nullopt;
    }
    return matchKpackStages(context, kernel, LAUNCH_NAMES, SHARED_FIELDS);
}

bool kernelMatches(const MatchContext& context, const BoundTokens&, const KernelDefinition& kernel)
{
    const auto problem = matchProblem(context);
    return problem && matchKernel(context, *problem, kernel).has_value();
}

double score(const MatchContext&, const BoundTokens&, const KernelDefinition& kernel)
{
    return static_cast<double>(kernel.priority);
}

KernelArgument pointerArg()
{
    return {"global_buffer", static_cast<uint32_t>(sizeof(void*)), 0, ""};
}

template <typename T>
KernelArgument valueArg()
{
    return {"by_value", sizeof(T), 0, ""};
}

// Triton emits two trailing explicit scratch pointers even when the object needs neither.
// Its ELF argument entries may be unnamed, so check the recorded kinds and sizes.
std::vector<KernelArgument> signatureFor(Stage stage, bool padded)
{
    const auto ptr = pointerArg();
    const auto i64 = valueArg<int64_t>();
    const auto i32 = valueArg<int32_t>();
    const auto f32 = valueArg<float>();
    if(stage == PREP)
    {
        std::vector<KernelArgument> signature(5, ptr); // O, dO, Stats, L, Delta
        signature.insert(signature.end(), 9, i64);
        signature.insert(signature.end(), 2, i32);
        if(padded)
        {
            signature.push_back(ptr); // query lengths
        }
        signature.insert(signature.end(), 2, ptr);
        return signature;
    }
    const bool kv = stage == DKDV;
    std::vector<KernelArgument> signature{ptr, ptr, ptr, f32}; // Q, K, V, scale
    signature.insert(signature.end(), kv ? 5 : 4, ptr); // dO, output(s), L, Delta
    signature.insert(signature.end(), kv ? 18 : 15, i64);
    signature.insert(signature.end(), 6, i32);
    if(padded)
    {
        signature.insert(signature.end(), 2, ptr); // query and KV lengths
    }
    signature.insert(signature.end(), 2, ptr);
    return signature;
}

struct Prepared final : PreparedDispatch
{
    Prepared(Problem problemIn, std::array<IngestorKernelCode, STAGE_COUNT> stagesIn)
        : problem(std::move(problemIn))
        , stages(std::move(stagesIn))
    {
    }

    Problem problem;
    std::array<IngestorKernelCode, STAGE_COUNT> stages;
    std::optional<hipdnn_plugin_sdk::ScalarOperand> scale;
};

[[noreturn]] void badParam(const char* message, std::string_view engine = ENGINE)
{
    throw hipdnn_plugin_sdk::HipdnnPluginException(HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                                                   std::string(engine) + ": " + message);
}

Pointers resolvePointers(const BwdBinding& binding,
                         const hipdnnPluginDeviceBuffer_t* buffers,
                         uint32_t count,
                         void* workspace,
                         size_t workspaceBytes,
                         const char* workspaceError,
                         std::string_view engine = ENGINE,
                         const OperandBytes* operandBytes = nullptr)
{
    const auto base = reinterpret_cast<uintptr_t>(workspace);
    if(workspace == nullptr || base % OPERAND_ALIGNMENT != 0
       || workspaceBytes > std::numeric_limits<uintptr_t>::max() - base)
    {
        badParam(workspaceError, engine);
    }
    const auto workspaceEnd = base + workspaceBytes;

    Pointers ptr{};
    for(size_t i = 0; i < ptr.size(); ++i)
    {
        const bool length = i == Q_LENGTH || i == KV_LENGTH;
        if(length && !binding.bwd.paddingMask)
        {
            continue;
        }
        auto* operand = hipdnn_plugin_sdk::findDeviceBuffer(binding.uids[i], buffers, count).ptr;
        const auto address = reinterpret_cast<uintptr_t>(operand);
        if(operand == nullptr || address % (length ? alignof(int32_t) : OPERAND_ALIGNMENT) != 0)
        {
            badParam("null or misaligned device operand", engine);
        }
        // The regular engine checks base-pointer aliases. Decode's packed layouts also
        // give us exact contiguous extents to catch overlap from offset pointers.
        const auto bytes = operandBytes == nullptr ? size_t{1} : (*operandBytes)[i];
        if(bytes > std::numeric_limits<uintptr_t>::max() - address)
        {
            badParam("device operand address range overflows", engine);
        }
        const auto end = address + bytes;
        if(address < workspaceEnd && base < end)
        {
            badParam("device operand aliases the workspace", engine);
        }
        if(i >= DQ)
        {
            // All read-only device operands precede the outputs in Operand.
            for(size_t j = 0; j < i; ++j)
            {
                const auto prior = reinterpret_cast<uintptr_t>(ptr[j]);
                const bool aliases = operandBytes == nullptr
                                         ? prior == address
                                         : prior < end && address < prior + (*operandBytes)[j];
                if(aliases)
                {
                    badParam("aliased gradient output", engine);
                }
            }
        }
        ptr[i] = operand;
    }
    return ptr;
}

std::optional<hipdnn_plugin_sdk::ScalarOperand> prepareScale(const MatchContext& context,
                                                           const SdpaBwdProblem& p)
{
    if(p.scaleSource == bwd::ScaleSource::TENSOR)
    {
        return hipdnn_plugin_sdk::makeScalarOperand(context.graph.getTensorMap(), p.scaleUid, "scale");
    }
    return std::nullopt;
}

float resolveScale(const SdpaBwdProblem& p,
                   const std::optional<hipdnn_plugin_sdk::ScalarOperand>& operand,
                   const hipdnnPluginDeviceBuffer_t* buffers,
                   uint32_t count,
                   std::string_view engine = ENGINE)
{
    double scale = static_cast<double>(p.scaleValue);
    if(operand)
    {
        scale = hipdnn_plugin_sdk::toDouble(
            hipdnn_plugin_sdk::resolveScalarOperand(*operand, buffers, count));
    }
    if(!std::isfinite(scale) || std::fabs(scale) > sdpa_graph::MAX_SOFTMAX_SCALE)
    {
        badParam("scale must be finite and at most 2^20 in magnitude", engine);
    }
    return static_cast<float>(scale);
}

class DispatchHandler final : public IKernelDispatchHandler<Handle>
{
public:
    explicit DispatchHandler(compilation::KpackModuleCache& cache)
        : _loader(cache)
    {
    }

    std::set<std::string> launchNames() const override
    {
        return std::set<std::string>(LAUNCH_NAMES.begin(), LAUNCH_NAMES.end());
    }

    size_t workspaceBytes(const MatchContext& context,
                          const BoundTokens&,
                          const KernelDefinition& kernel) const override
    {
        const auto problem = matchProblem(context);
        if(!problem || !matchKernel(context, *problem, kernel))
        {
            badParam("incompatible graph or kernel candidate");
        }
        return problem->workspace.bytes;
    }

    std::unique_ptr<PreparedDispatch> prepare(const MatchContext& context,
                                              const BoundTokens&,
                                              const KernelDefinition& kernel) const override
    {
        auto problem = matchProblem(context);
        const auto shared = problem ? matchKernel(context, *problem, kernel) : std::nullopt;
        if(!shared)
        {
            badParam("incompatible graph or kernel candidate");
        }
        const auto makeStage = [&](Stage stage) {
            auto code = buildIngestorKernelCode(_loader,
                                                context,
                                                launchKernelDefinition(kernel, LAUNCH_NAMES[stage]),
                                                signatureFor(stage, problem->bwd.paddingMask));
            const auto& p = problem->bwd;
            const bool kv = stage == DKDV;
            const auto* prepRows = metadata<int64_t>(kernel, "prep_rows");
            const auto tile = stage == PREP
                                  ? (prepRows != nullptr && *prepRows != 0 ? *prepRows : PREP_ROWS)
                                  : *metadata<int64_t>(kernel, kv ? "block_n" : "block_m");
            code.setBlockSize(BLOCK_THREADS, 1, 1);
            code.setGridSize(static_cast<unsigned int>(tilesFor(kv ? p.seqLenKv : p.seqLenQ, tile)),
                             static_cast<unsigned int>(kv ? p.numKvHeads : p.numHeads),
                             static_cast<unsigned int>(p.batch));
            code.setSharedMemBytes((*shared)[stage]);
            return code;
        };
        // As in the Unified3D attention handler, use each named source's own kpack entry and
        // signature. Stages may come from distinct objects; the loader handles any sharing.
        std::array<IngestorKernelCode, STAGE_COUNT> stages{
            makeStage(PREP), makeStage(DKDV), makeStage(DQ_STAGE)};
        auto prepared = std::make_unique<Prepared>(std::move(*problem), std::move(stages));
        prepared->scale = prepareScale(context, prepared->problem.bwd);
        return prepared;
    }

    void launch(const Handle& handle,
                const PreparedDispatch& dispatch,
                const hipdnnPluginDeviceBuffer_t* buffers,
                uint32_t count,
                void* workspace) const override
    {
        const auto& prepared = dynamic_cast<const Prepared&>(dispatch);
        const auto& problem = prepared.problem;
        const auto& p = problem.bwd;
        const auto ptr = resolvePointers(problem,
                                         buffers,
                                         count,
                                         workspace,
                                         problem.workspace.bytes,
                                         "a separate, aligned L and Delta workspace is required");
        const auto scaleF32 = resolveScale(p, prepared.scale, buffers, count);
        const auto hq = static_cast<int32_t>(p.numHeads);
        const auto hkv = static_cast<int32_t>(p.numKvHeads);
        const auto sq = static_cast<int32_t>(p.seqLenQ);
        const auto sk = static_cast<int32_t>(p.seqLenKv);
        const auto dq = static_cast<int32_t>(p.headDimQk);
        const auto dv = static_cast<int32_t>(p.headDimV);
        void* const delta = static_cast<char*>(workspace) + problem.workspace.deltaOffset;
        void* const scratch = nullptr;
        const auto stream = handle.getStream();
        // Resolve all three before submitting work. Stream ordering is the only dependency:
        // prep writes every live L and Delta element, so no workspace clear is needed.
        const auto& prep = prepared.stages[PREP].kernelForStream(stream);
        const auto& dkdv = prepared.stages[DKDV].kernelForStream(stream);
        const auto& dqKernel = prepared.stages[DQ_STAGE].kernelForStream(stream);
        const auto launchPrep = [&](auto... lengths) {
            prep.launch(stream,
                        ptr[O],
                        ptr[DO],
                        ptr[STATS],
                        workspace,
                        delta,
                        p.o.batch,
                        p.o.head,
                        p.o.seq,
                        p.dO.batch,
                        p.dO.head,
                        p.dO.seq,
                        p.stats.batch,
                        p.stats.head,
                        p.stats.seq,
                        sq,
                        dv,
                        lengths...,
                        scratch,
                        scratch);
        };
        const auto launchDkdv = [&](auto... lengths) {
            dkdv.launch(stream,
                        ptr[Q],
                        ptr[K],
                        ptr[V],
                        scaleF32,
                        ptr[DO],
                        ptr[DK],
                        ptr[DV],
                        workspace,
                        delta,
                        p.q.batch,
                        p.q.head,
                        p.q.seq,
                        p.k.batch,
                        p.k.head,
                        p.k.seq,
                        p.v.batch,
                        p.v.head,
                        p.v.seq,
                        p.dO.batch,
                        p.dO.head,
                        p.dO.seq,
                        p.dK.batch,
                        p.dK.head,
                        p.dK.seq,
                        p.dV.batch,
                        p.dV.head,
                        p.dV.seq,
                        hq,
                        hkv,
                        sq,
                        sk,
                        dq,
                        dv,
                        lengths...,
                        scratch,
                        scratch);
        };
        const auto launchDq = [&](auto... lengths) {
            dqKernel.launch(stream,
                            ptr[Q],
                            ptr[K],
                            ptr[V],
                            scaleF32,
                            ptr[DO],
                            ptr[DQ],
                            workspace,
                            delta,
                            p.q.batch,
                            p.q.head,
                            p.q.seq,
                            p.k.batch,
                            p.k.head,
                            p.k.seq,
                            p.v.batch,
                            p.v.head,
                            p.v.seq,
                            p.dO.batch,
                            p.dO.head,
                            p.dO.seq,
                            p.dQ.batch,
                            p.dQ.head,
                            p.dQ.seq,
                            hq,
                            hkv,
                            sq,
                            sk,
                            dq,
                            dv,
                            lengths...,
                            scratch,
                            scratch);
        };
        if(p.paddingMask)
        {
            launchPrep(ptr[Q_LENGTH]);
            launchDkdv(ptr[Q_LENGTH], ptr[KV_LENGTH]);
            launchDq(ptr[Q_LENGTH], ptr[KV_LENGTH]);
        }
        else
        {
            launchPrep();
            launchDkdv();
            launchDq();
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

constexpr std::string_view D59_ENGINE = "hipkernel:aotriton_sdpa_bwd_gfx1250_d59";
constexpr float D59_SCALE = 0.13018891098082389F;
constexpr size_t D59_WIDTH = 59;
constexpr size_t D59_Q_ROWS = 1023;
constexpr size_t D59_KV_ROWS = 1024;
constexpr size_t D59_HEADS = 8;
constexpr size_t D59_Q_ELEMENTS = D59_Q_ROWS * D59_HEADS * D59_WIDTH;
constexpr size_t D59_KV_ELEMENTS = D59_KV_ROWS * D59_WIDTH;
constexpr size_t D59_DELTA_BYTES = D59_HEADS * D59_Q_ROWS * sizeof(float);
constexpr size_t D59_PART_K
    = (D59_DELTA_BYTES + WORKSPACE_ALIGNMENT - 1) / WORKSPACE_ALIGNMENT * WORKSPACE_ALIGNMENT;
constexpr size_t D59_PART_BYTES = D59_HEADS * D59_KV_ROWS * 64 * sizeof(float);
constexpr size_t D59_PART_V = D59_PART_K + D59_PART_BYTES;
constexpr size_t D59_WORKSPACE = D59_PART_V + D59_PART_BYTES;

constexpr std::array<const char*, 4> D59_LAUNCHES{"prep", "dkdv", "dq", "reduce"};
constexpr std::array<const char*, 4> D59_LDS_FIELDS{
    "prep_shared_bytes", "dkdv_shared_bytes", "dq_shared_bytes", "reduce_shared_bytes"};
constexpr std::array<unsigned int, 4> D59_LDS{256, 4096, 4096, 512};
constexpr std::array<std::array<unsigned int, 2>, 4> D59_GRID{
    {{32, 8}, {32, 8}, {64, 8}, {256, 1}}};
constexpr OperandBytes D59_OPERAND_BYTES{
    2 * D59_Q_ELEMENTS, 2 * D59_KV_ELEMENTS, 2 * D59_KV_ELEMENTS,
    2 * D59_Q_ELEMENTS, 2 * D59_Q_ELEMENTS, D59_DELTA_BYTES, sizeof(int32_t),
    sizeof(int32_t), 2 * D59_Q_ELEMENTS, 2 * D59_KV_ELEMENTS, 2 * D59_KV_ELEMENTS};

std::optional<BwdBinding> matchD59Problem(const MatchContext& context, bool log = false)
{
    auto binding = matchBwdBinding(context, log, D59_ENGINE);
    if(!binding)
    {
        return std::nullopt;
    }
    const auto& p = binding->bwd;
    if(p.dtype != DataType::HALF || !p.paddingMask || p.masked || p.alignBottomRight
       || p.windowLeft != bwd::NO_WINDOW || p.windowRight != bwd::NO_WINDOW
       || p.batch != 1 || p.numHeads != D59_HEADS || p.numKvHeads != 1 || p.numVHeads != 1
       || p.seqLenQ != D59_Q_ROWS || p.seqLenKv != D59_KV_ROWS || p.headDimQk != D59_WIDTH
       || p.headDimV != D59_WIDTH || p.scaleSource != bwd::ScaleSource::VALUE
       || p.scaleValue != D59_SCALE)
    {
        return reject("specialization", "not the supported padded FP16 rectangle", log, D59_ENGINE);
    }
    // Kernel indexing is fixed. Check authored strides, including singleton
    // axes that are otherwise normalized away by the common matcher.
    const auto packed = [&](Operand operand, const std::array<int64_t, 4>& expected) {
        const auto* tensor = sdpa_graph::findTensor(context, binding->uids[operand]);
        const auto* strides = tensor == nullptr ? nullptr : tensor->strides();
        return strides != nullptr && strides->size() == expected.size()
               && std::equal(strides->begin(), strides->end(), expected.begin());
    };
    for(const auto operand : {Q, O, DO, DQ})
    {
        if(!packed(operand, {D59_Q_ELEMENTS, D59_WIDTH, D59_HEADS * D59_WIDTH, 1}))
        {
            return reject("layout", "query-side operands must be packed BSHD", log, D59_ENGINE);
        }
    }
    for(const auto operand : {K, V, DK, DV})
    {
        if(!packed(operand, {D59_KV_ELEMENTS, D59_WIDTH, D59_WIDTH, 1}))
        {
            return reject("layout", "KV-side operands must be packed BSHD", log, D59_ENGINE);
        }
    }
    if(!packed(STATS, {D59_HEADS * D59_Q_ROWS, D59_Q_ROWS, 1, 1})
       || !packed(Q_LENGTH, {1, 1, 1, 1}) || !packed(KV_LENGTH, {1, 1, 1, 1}))
    {
        return reject("layout", "Stats and both lengths must be packed", log, D59_ENGINE);
    }
    return binding;
}

std::optional<BoundTokens> d59GraphMatches(const MatchContext& context)
{
    if(!matchD59Problem(context, true))
    {
        return std::nullopt;
    }
    return BoundTokens{};
}

bool matchesD59Objects(const MatchContext& context, const KernelDefinition& kernel)
{
    const auto lds = matchKpackStages(context, kernel, D59_LAUNCHES, D59_LDS_FIELDS);
    return intMetadataEquals(kernel, "layout_version", 1) && lds && *lds == D59_LDS;
}

bool d59KernelMatches(const MatchContext& context, const BoundTokens&, const KernelDefinition& kernel)
{
    return matchD59Problem(context) && matchesD59Objects(context, kernel);
}

std::vector<KernelArgument> d59Signature(size_t stage)
{
    const auto ptr = pointerArg();
    if(stage == 0)
    {
        return std::vector<KernelArgument>(6, ptr);
    }
    // Pointer arguments preceding the FP32 scale, then two scratch pointers.
    constexpr std::array<size_t, 4> SCALE_INDEX{0, 10, 9, 5};
    std::vector<KernelArgument> result(SCALE_INDEX.at(stage), ptr);
    result.insert(result.end(), {valueArg<float>(), ptr, ptr});
    return result;
}

struct D59Prepared final : PreparedDispatch
{
    D59Prepared(BwdBinding problemIn, DeviceId deviceIn, std::array<IngestorKernelCode, 4> stagesIn)
        : problem(std::move(problemIn))
        , device(deviceIn)
        , stages(std::move(stagesIn))
        , prep(stages[0].kernelFor(device))
        , dkdv(stages[1].kernelFor(device))
        , dq(stages[2].kernelFor(device))
        , reduce(stages[3].kernelFor(device))
    {
    }

    BwdBinding problem;
    DeviceId device;
    std::array<IngestorKernelCode, 4> stages;
    const compilation::IRunnableKernel& prep;
    const compilation::IRunnableKernel& dkdv;
    const compilation::IRunnableKernel& dq;
    const compilation::IRunnableKernel& reduce;
};

class D59DispatchHandler final : public IKernelDispatchHandler<Handle>
{
public:
    explicit D59DispatchHandler(compilation::KpackModuleCache& cache)
        : _loader(cache)
    {
    }

    std::set<std::string> launchNames() const override
    {
        return {D59_LAUNCHES.begin(), D59_LAUNCHES.end()};
    }

    size_t workspaceBytes(const MatchContext& context,
                          const BoundTokens&,
                          const KernelDefinition& kernel) const override
    {
        if(!matchD59Problem(context) || !matchesD59Objects(context, kernel))
        {
            badParam("incompatible graph or kernel candidate", D59_ENGINE);
        }
        return D59_WORKSPACE;
    }

    std::unique_ptr<PreparedDispatch> prepare(const MatchContext& context,
                                              const BoundTokens&,
                                              const KernelDefinition& kernel) const override
    {
        auto problem = matchD59Problem(context);
        if(!problem || !matchesD59Objects(context, kernel))
        {
            badParam("incompatible graph or kernel candidate", D59_ENGINE);
        }
        const auto stage = [&](size_t i) {
            auto code = buildIngestorKernelCode(_loader,
                                                context,
                                                launchKernelDefinition(kernel, D59_LAUNCHES[i]),
                                                d59Signature(i));
            code.setBlockSize(BLOCK_THREADS, 1, 1);
            code.setGridSize(D59_GRID[i][0], D59_GRID[i][1], 1);
            code.setSharedMemBytes(D59_LDS[i]);
            return code;
        };
        return std::make_unique<D59Prepared>(std::move(*problem),
                                              context.deviceId,
                                              std::array{stage(0), stage(1), stage(2), stage(3)});
    }

    void launch(const Handle& handle,
                const PreparedDispatch& dispatch,
                const hipdnnPluginDeviceBuffer_t* buffers,
                uint32_t count,
                void* workspace) const override
    {
        const auto& prepared = dynamic_cast<const D59Prepared&>(dispatch);
        const auto stream = handle.getStream();
        if(buffers == nullptr || launchDeviceOrdinal(stream) != prepared.device)
        {
            badParam("device buffers on the prepare device are required", D59_ENGINE);
        }
        const auto ptr = resolvePointers(prepared.problem, buffers, count, workspace,
                                         D59_WORKSPACE, "a separate aligned workspace is required",
                                         D59_ENGINE, &D59_OPERAND_BYTES);
        auto* const partK = static_cast<char*>(workspace) + D59_PART_K;
        auto* const partV = static_cast<char*>(workspace) + D59_PART_V;
        const auto scale = prepared.problem.bwd.scaleValue;
        void* const scratch = nullptr;
        // workspace is Delta; Stats stays in its original natural-log format.
        prepared.prep.launch(stream, ptr[O], ptr[DO], workspace, ptr[Q_LENGTH], scratch, scratch);
        prepared.dkdv.launch(stream, ptr[Q], ptr[K], ptr[V], ptr[DO], ptr[STATS], workspace,
                             ptr[Q_LENGTH], ptr[KV_LENGTH], partK, partV, scale, scratch, scratch);
        prepared.dq.launch(stream, ptr[Q], ptr[K], ptr[V], ptr[DO], ptr[STATS], workspace,
                           ptr[Q_LENGTH], ptr[KV_LENGTH], ptr[DQ], scale, scratch, scratch);
        prepared.reduce.launch(stream, partK, partV, ptr[DK], ptr[DV], ptr[KV_LENGTH],
                               scale, scratch, scratch);
    }

private:
    compilation::KpackKernelLoader _loader;
};

constexpr auto DECODE_ENGINE = AOTRITON_SDPA_BWD_GFX1250_DECODE_ENGINE_NAME;
constexpr int64_t DECODE_HEAD_TILE = 16;
constexpr int64_t DECODE_REDUCE_WIDTH = 16;
constexpr std::array<int64_t, 6> DECODE_KEY_COUNTS{512, 1024, 2048, 4096, 16384, 32768};
constexpr int64_t PADDED_DECODE_KV_TILE = 16;
constexpr size_t PADDED_DECODE_WORKSPACE_CAP = 256 * 1024;

constexpr int64_t decodeKvTile(int64_t width)
{
    return width == 256 ? 16 : 32;
}

enum DecodeStage : size_t
{
    GROUPED,
    REDUCE,
    DECODE_STAGE_COUNT
};
constexpr std::array<const char*, DECODE_STAGE_COUNT> DECODE_LAUNCH_NAMES{"grouped", "reduce"};
constexpr std::array<const char*, DECODE_STAGE_COUNT> DECODE_SHARED_FIELDS{
    "grouped_shared_bytes", "reduce_shared_bytes"};
using DecodeSharedBytes = std::array<unsigned int, DECODE_STAGE_COUNT>;

struct DecodeProblem : BwdBinding
{
    size_t workspaceBytes;
    OperandBytes operandBytes;
    bool paddedMha = false;
};

std::optional<DecodeProblem>
    matchPaddedDecodeProblem(const MatchContext& context, BwdBinding&& binding, bool log)
{
    const auto& p = binding.bwd;
    if((p.dtype != DataType::BFLOAT16 && p.dtype != DataType::HALF) || p.batch != 4
       || p.numHeads != 9 || p.numKvHeads != 9 || p.numVHeads != 9 || p.seqLenQ != 1
       || p.seqLenKv != 147 || (p.headDimQk != 59 && p.headDimQk != 111)
       || p.headDimV != p.headDimQk)
    {
        return reject("shape", "outside the padded MHA decode cohort", log, DECODE_ENGINE);
    }
    if(p.windowLeft != bwd::NO_WINDOW
       || (p.masked && (p.windowRight != 0 || p.alignBottomRight)))
    {
        return reject("mask", "padded decode supports full or top-left causal", log, DECODE_ENGINE);
    }
    const auto width = p.headDimQk == 59 ? int64_t{64} : int64_t{128};
    const auto tiles = tilesFor(p.seqLenKv, PADDED_DECODE_KV_TILE);
    const auto bytes = checkedProduct({p.batch, p.numHeads, tiles, width, sizeof(float)});
    if(!bytes || *bytes <= 0 || static_cast<uint64_t>(*bytes) > PADDED_DECODE_WORKSPACE_CAP)
    {
        return reject("workspace", "padded decode exceeds the 256 KiB cap", log, DECODE_ENGINE);
    }
    // Fixed cohort bounds keep all padded element coordinates within signed i32.
    // Check authored singleton pitches as well as the non-singleton dimensions.
    const auto qElements = p.numHeads * p.headDimQk;
    const auto kvElements = p.seqLenKv * qElements;
    const std::array<int64_t, 4> queryStrides{qElements, p.headDimQk, qElements, 1};
    const std::array<int64_t, 4> kvStrides{kvElements, p.headDimQk, qElements, 1};
    const std::array<int64_t, 4> statsStrides{p.numHeads, 1, 1, 1};
    const std::array<int64_t, 4> lengthStrides{1, 1, 1, 1};
    const auto packed = [&](Operand operand, const std::array<int64_t, 4>& expected) {
        const auto* tensor = sdpa_graph::findTensor(context, binding.uids[operand]);
        const auto* strides = tensor == nullptr ? nullptr : tensor->strides();
        return strides != nullptr
               && std::equal(strides->begin(), strides->end(), expected.begin(), expected.end());
    };
    OperandBytes operandBytes{};
    for(const auto operand : {Q, O, DO, DQ})
    {
        if(!packed(operand, queryStrides))
        {
            return reject("layout", "padded query operands must be packed BSHD", log, DECODE_ENGINE);
        }
        operandBytes[operand] = static_cast<size_t>(p.batch * qElements * p.elementBytes);
    }
    for(const auto operand : {K, V, DK, DV})
    {
        if(!packed(operand, kvStrides))
        {
            return reject("layout", "padded KV operands must be packed BSHD", log, DECODE_ENGINE);
        }
        operandBytes[operand] = static_cast<size_t>(p.batch * kvElements * p.elementBytes);
    }
    if(!packed(STATS, statsStrides) || !packed(Q_LENGTH, lengthStrides)
       || !packed(KV_LENGTH, lengthStrides))
    {
        return reject("layout", "Stats and lengths must be packed", log, DECODE_ENGINE);
    }
    operandBytes[STATS] = static_cast<size_t>(p.batch * p.numHeads) * sizeof(float);
    operandBytes[Q_LENGTH] = operandBytes[KV_LENGTH] = static_cast<size_t>(p.batch) * sizeof(int32_t);
    return DecodeProblem{std::move(binding), static_cast<size_t>(*bytes), operandBytes, true};
}

std::optional<DecodeProblem> matchDecodeProblem(const MatchContext& context, bool log = false)
{
    if(context.deviceProperties.warpSize != 32)
    {
        return std::nullopt;
    }
    auto binding = matchBwdBinding(context, log, DECODE_ENGINE);
    if(!binding)
    {
        return std::nullopt;
    }

    const auto& p = binding->bwd;
    if(p.paddingMask)
    {
        return matchPaddedDecodeProblem(context, std::move(*binding), log);
    }
    if(p.paddingMask || p.masked)
    {
        return reject("mask", "decode requires dense, unmasked attention", log, DECODE_ENGINE);
    }
    const auto group = p.numHeads / p.numKvHeads;
    const auto width = p.headDimQk;
    if(p.dtype != DataType::BFLOAT16 || p.batch != 1 || p.seqLenQ != 1
       || (width != 128 && width != 256) || p.headDimV != width
       || (group != 4 && group != 8 && group != DECODE_HEAD_TILE && !(width == 256 && group == 1))
       || p.numKvHeads > GRID_YZ_LIMIT
       || std::find(DECODE_KEY_COUNTS.begin(), DECODE_KEY_COUNTS.end(), p.seqLenKv)
              == DECODE_KEY_COUNTS.end())
    {
        return reject("shape", "outside the BF16 grouped decode cohort", log, DECODE_ENGINE);
    }

    // Triton computes the element offsets in i32, including masked head lanes.
    // Full tiles are guaranteed by DECODE_KEY_COUNTS.
    const auto tiles = p.seqLenKv / decodeKvTile(width);
    const auto partialElements = checkedProduct({p.numHeads, tiles, width});
    const auto maskedElements = checkedProduct({p.numHeads + DECODE_HEAD_TILE - group, tiles, width});
    const auto kvElements = checkedProduct({p.numKvHeads, p.seqLenKv, width});
    if(!partialElements || !maskedElements || !kvElements
       || *maskedElements > sdpa_graph::INT32_LIMIT || *kvElements > sdpa_graph::INT32_LIMIT)
    {
        return reject("shape", "decode offsets exceed signed i32", log, DECODE_ENGINE);
    }
    const auto workspaceBytes = checkedProduct({*partialElements, sizeof(float)});
    const auto kvBytes = checkedProduct({*kvElements, p.elementBytes});
    constexpr auto LIMIT = static_cast<uint64_t>(std::numeric_limits<std::ptrdiff_t>::max());
    if(!workspaceBytes || !kvBytes || static_cast<uint64_t>(*workspaceBytes) > LIMIT
       || static_cast<uint64_t>(*kvBytes) > LIMIT)
    {
        return reject("workspace", "decode buffer sizes overflow", log, DECODE_ENGINE);
    }

    // Both launches hardcode packed indexing. Check the authored layout, including
    // singleton strides that the shared backward matcher normalizes away.
    const auto qElements = p.numHeads * width;
    const std::array<int64_t, 4> queryStrides{qElements, width, qElements, 1};
    const std::array<int64_t, 4> kvStrides{*kvElements, width, p.numKvHeads * width, 1};
    const std::array<int64_t, 4> statsStrides{p.numHeads, 1, 1, 1};
    const auto packed = [&](Operand operand, const std::array<int64_t, 4>& expected) {
        const auto* tensor = sdpa_graph::findTensor(context, binding->uids[operand]);
        const auto* strides = tensor == nullptr ? nullptr : tensor->strides();
        return strides != nullptr
               && std::equal(strides->begin(), strides->end(), expected.begin(), expected.end());
    };
    OperandBytes operandBytes{};
    for(const auto operand : {Q, O, DO, DQ})
    {
        if(!packed(operand, queryStrides))
        {
            return reject("layout", "Q/O/dO/dQ must be packed BSHD", log, DECODE_ENGINE);
        }
        operandBytes[operand] = static_cast<size_t>(qElements * p.elementBytes);
    }
    for(const auto operand : {K, V, DK, DV})
    {
        if(!packed(operand, kvStrides))
        {
            return reject("layout", "K/V/dK/dV must be packed BSHD", log, DECODE_ENGINE);
        }
        operandBytes[operand] = static_cast<size_t>(*kvBytes);
    }
    if(!packed(STATS, statsStrides))
    {
        return reject("layout", "Stats must be packed FP32", log, DECODE_ENGINE);
    }
    operandBytes[STATS] = static_cast<size_t>(p.numHeads * bwd::detail::STATS_BYTES_PER_ELEMENT);
    return DecodeProblem{std::move(*binding), static_cast<size_t>(*workspaceBytes), operandBytes};
}

std::optional<DecodeSharedBytes> matchDecodeKernel(const MatchContext& context,
                                                 const DecodeProblem& problem,
                                                 const KernelDefinition& kernel)
{
    const auto& p = problem.bwd;
    if(problem.paddedMha)
    {
        const auto* dtype = metadata<std::string>(kernel, "dtype");
        if(!intMetadataEquals(kernel, "padded_mha_zero_tails", 1)
           || !intMetadataEquals(kernel, "batch", p.batch)
           || !intMetadataEquals(kernel, "heads_q", p.numHeads)
           || !intMetadataEquals(kernel, "heads_kv", p.numKvHeads)
           || !intMetadataEquals(kernel, "keys", p.seqLenKv)
           || !intMetadataEquals(kernel, "head_width", p.headDimQk)
           || !intMetadataEquals(kernel, "causal_type", p.masked ? 1 : 0)
           || !intMetadataEquals(kernel, "kv_tile", PADDED_DECODE_KV_TILE)
           || !intMetadataEquals(kernel, "workspace_cap_bytes", PADDED_DECODE_WORKSPACE_CAP)
           || dtype == nullptr || *dtype != dtypeName(p.dtype))
        {
            return std::nullopt;
        }
        return matchKpackStages(context, kernel, DECODE_LAUNCH_NAMES, DECODE_SHARED_FIELDS);
    }
    // Every pair is compiled for one exact tuple. The installed catalog, not the graph
    // predicate, decides which tuples within the cohort are actually available.
    const bool widthMatches = kernel.metadata.find("head_width") == kernel.metadata.end()
                                  ? p.headDimQk == 128
                                  : intMetadataEquals(kernel, "head_width", p.headDimQk);
    if(!intMetadataEquals(kernel, "heads_q", p.numHeads)
       || !intMetadataEquals(kernel, "heads_kv", p.numKvHeads)
       || !intMetadataEquals(kernel, "keys", p.seqLenKv) || !widthMatches)
    {
        return std::nullopt;
    }
    return matchKpackStages(context, kernel, DECODE_LAUNCH_NAMES, DECODE_SHARED_FIELDS);
}

std::optional<BoundTokens> decodeGraphMatches(const MatchContext& context)
{
    if(!matchDecodeProblem(context, true))
    {
        return std::nullopt;
    }
    return BoundTokens{};
}

bool decodeKernelMatches(const MatchContext& context,
                         const BoundTokens&,
                         const KernelDefinition& kernel)
{
    const auto problem = matchDecodeProblem(context);
    return problem && matchDecodeKernel(context, *problem, kernel).has_value();
}

std::vector<KernelArgument> decodeSignatureFor(DecodeStage stage, bool paddedMha)
{
    const auto ptr = pointerArg();
    if(paddedMha)
    {
        if(stage == GROUPED)
        {
            // Q, K, V, O, dO, Stats, dQ, dK, dV, Partial, QL, KL, scale, scratch x2.
            std::vector<KernelArgument> signature(12, ptr);
            signature.insert(signature.end(), {valueArg<float>(), ptr, ptr});
            return signature;
        }
        return {ptr, ptr, ptr, ptr, ptr}; // Partial, dQ, QL, scratch x2
    }
    if(stage == GROUPED)
    {
        std::vector<KernelArgument> signature(9, ptr); // Q, K, V, O, dO, Stats, dK, dV, Partial
        signature.insert(signature.end(), {valueArg<float>(), ptr, ptr});
        return signature;
    }
    return {ptr, ptr, ptr, ptr}; // Partial, dQ, Triton's two scratch pointers
}

struct DecodePrepared final : PreparedDispatch
{
    DecodePrepared(DecodeProblem problemIn,
                   DeviceId deviceIdIn,
                   std::array<IngestorKernelCode, DECODE_STAGE_COUNT> stagesIn,
                   std::optional<hipdnn_plugin_sdk::ScalarOperand> scaleIn)
        : problem(std::move(problemIn))
        , deviceId(deviceIdIn)
        , stages(std::move(stagesIn))
        , scale(std::move(scaleIn))
        , grouped(stages[GROUPED].kernelFor(deviceId))
        , reduce(stages[REDUCE].kernelFor(deviceId))
    {
    }

    DecodeProblem problem;
    DeviceId deviceId;
    std::array<IngestorKernelCode, DECODE_STAGE_COUNT> stages;
    std::optional<hipdnn_plugin_sdk::ScalarOperand> scale;
    // Owned by stages, resolved here rather than on enqueue so no module can be loaded
    // while submitting an execution.
    const compilation::IRunnableKernel& grouped;
    const compilation::IRunnableKernel& reduce;
};

class DecodeDispatchHandler final : public IKernelDispatchHandler<Handle>
{
public:
    explicit DecodeDispatchHandler(compilation::KpackModuleCache& cache)
        : _loader(cache)
    {
    }

    std::set<std::string> launchNames() const override
    {
        return {DECODE_LAUNCH_NAMES.begin(), DECODE_LAUNCH_NAMES.end()};
    }

    size_t workspaceBytes(const MatchContext& context,
                          const BoundTokens&,
                          const KernelDefinition& kernel) const override
    {
        const auto problem = matchDecodeProblem(context);
        if(!problem || !matchDecodeKernel(context, *problem, kernel))
        {
            badParam("incompatible graph or kernel candidate", DECODE_ENGINE);
        }
        return problem->workspaceBytes;
    }

    std::unique_ptr<PreparedDispatch> prepare(const MatchContext& context,
                                              const BoundTokens&,
                                              const KernelDefinition& kernel) const override
    {
        auto problem = matchDecodeProblem(context);
        const auto shared = problem ? matchDecodeKernel(context, *problem, kernel) : std::nullopt;
        if(!shared)
        {
            badParam("incompatible graph or kernel candidate", DECODE_ENGINE);
        }
        auto scale = prepareScale(context, problem->bwd);
        const auto makeStage = [&](DecodeStage stage,
                                   unsigned int gridX,
                                   unsigned int gridY,
                                   unsigned int gridZ = 1) {
            auto code = buildIngestorKernelCode(
                _loader,
                context,
                launchKernelDefinition(kernel, DECODE_LAUNCH_NAMES[stage]),
                decodeSignatureFor(stage, problem->paddedMha));
            code.setBlockSize(BLOCK_THREADS, 1, 1);
            code.setGridSize(gridX, gridY, gridZ);
            code.setSharedMemBytes((*shared)[stage]);
            return code;
        };
        const auto& p = problem->bwd;
        std::array<IngestorKernelCode, DECODE_STAGE_COUNT> stages = problem->paddedMha
            ? std::array<IngestorKernelCode, DECODE_STAGE_COUNT>{
                  makeStage(GROUPED,
                            static_cast<unsigned int>(tilesFor(p.seqLenKv, PADDED_DECODE_KV_TILE)),
                            static_cast<unsigned int>(p.numHeads),
                            static_cast<unsigned int>(p.batch)),
                  makeStage(REDUCE,
                            static_cast<unsigned int>(p.batch * p.numHeads),
                            static_cast<unsigned int>(tilesFor(p.headDimQk, DECODE_REDUCE_WIDTH)))}
            : std::array<IngestorKernelCode, DECODE_STAGE_COUNT>{
                  makeStage(GROUPED,
                            static_cast<unsigned int>(p.seqLenKv / decodeKvTile(p.headDimQk)),
                            static_cast<unsigned int>(p.numKvHeads)),
                  makeStage(REDUCE,
                            static_cast<unsigned int>(p.numHeads),
                            static_cast<unsigned int>(p.headDimQk / DECODE_REDUCE_WIDTH))};
        return std::make_unique<DecodePrepared>(
            std::move(*problem), context.deviceId, std::move(stages), std::move(scale));
    }

    void launch(const Handle& handle,
                const PreparedDispatch& dispatch,
                const hipdnnPluginDeviceBuffer_t* buffers,
                uint32_t count,
                void* workspace) const override
    {
        const auto& prepared = dynamic_cast<const DecodePrepared&>(dispatch);
        const auto& problem = prepared.problem;
        if(buffers == nullptr)
        {
            badParam("device buffer array is required", DECODE_ENGINE);
        }
        const auto ptr = resolvePointers(problem,
                                         buffers,
                                         count,
                                         workspace,
                                         problem.workspaceBytes,
                                         "a separate, aligned partial dQ workspace is required",
                                         DECODE_ENGINE,
                                         &problem.operandBytes);
        const auto scale = resolveScale(problem.bwd, prepared.scale, buffers, count, DECODE_ENGINE);

        const auto stream = handle.getStream();
        // Do not take the lazy module-loading path on enqueue. Both kernels are resident
        // on the prepare device; a different stream on that device may reuse the plan.
        if(launchDeviceOrdinal(stream) != prepared.deviceId)
        {
            badParam("decode dispatch must run on the device it was prepared for", DECODE_ENGINE);
        }
        void* const scratch = nullptr;
        // Keep both argument lists in sync with decodeSignatureFor().
        if(problem.paddedMha)
        {
            prepared.grouped.launch(stream,
                                    ptr[Q], ptr[K], ptr[V], ptr[O], ptr[DO], ptr[STATS],
                                    ptr[DQ], ptr[DK], ptr[DV], workspace,
                                    ptr[Q_LENGTH], ptr[KV_LENGTH], scale, scratch, scratch);
            prepared.reduce.launch(stream, workspace, ptr[DQ], ptr[Q_LENGTH], scratch, scratch);
            return;
        }
        prepared.grouped.launch(stream,
                                ptr[Q],
                                ptr[K],
                                ptr[V],
                                ptr[O],
                                ptr[DO],
                                ptr[STATS],
                                ptr[DK],
                                ptr[DV],
                                workspace,
                                scale,
                                scratch,
                                scratch);
        // Grouped overwrites all Partial elements consumed by reduce. Same-stream order
        // is sufficient; no workspace allocation, initial clear or synchronization.
        prepared.reduce.launch(stream, workspace, ptr[DQ], scratch, scratch);
    }

private:
    compilation::KpackKernelLoader _loader;
};

compilation::KpackModuleCache& decodeModuleCache()
{
    static compilation::KpackModuleCache s_cache;
    return s_cache;
}
} // namespace

bool shouldPreferDenseAotritonBwd(const MatchContext& context)
{
    const auto problem = matchProblem(context);
    if(!problem)
    {
        return false;
    }
    const bool shortDense = shortDenseShape(*problem);
    const auto& p = problem->bwd;
    const auto s = p.seqLenQ;
    const bool square = s == p.seqLenKv;
    const bool longDense = square
                           && ((p.numHeads == 9 && s == 62208)
                               || (p.numHeads == 32 && s >= 13376 && s <= 17556)
                               || (p.numHeads == 32 && s >= 30240 && s <= 37632)
                               || (p.numHeads == 40 && s >= 17160 && s <= 75600))
                           && problem->causalType == 0 && longDenseShape(*problem, 1);
    const bool longGqa = square && p.batch == 2 && p.numHeads == 64 && p.numKvHeads == 8
                         && s >= 16384 && s <= 32768 && problem->causalType == 0
                         && p.headDimQk == 128 && longDenseShape(*problem, 2);
    const bool wideBatch = longDenseShape(*problem, 3);
    const bool causal128 = problem->causalType == 1 && square && p.batch == 2
                           && p.numHeads == 64 && p.numKvHeads == 8 && p.headDimQk == 128
                           && s >= 16384 && s <= 32768 && longDenseShape(*problem, 2);
    const bool causal256 = problem->causalType == 1 && square && p.batch == 1
                           && p.headDimQk == 256
                           && ((p.numHeads == 64 && p.numKvHeads == 64 && s == 32768)
                               || (p.numHeads == 32 && p.numKvHeads == 2
                                   && (s == 4096 || s == 32768)))
                           && longDenseShape(*problem, 2);
    const bool bottomRight256 = problem->causalType == 2 && p.batch == 1
                               && p.headDimQk == 256 && p.numHeads == 32 && p.numKvHeads == 2
                               && s == 1024 && p.seqLenKv == 131072 && longDenseShape(*problem, 2);
    const auto rectMode = rectangularLongMode(*problem);
    const bool directD111 = paddedDirectD111Shape(*problem);
    if(!shortDense && !longDense && !longGqa && !wideBatch && !causal128 && !causal256
       && !bottomRight256 && !directD111 && rectMode == 0)
    {
        return false;
    }
    const std::string_view preferredName
        = rectMode == RECT_Q985_MODE ? "attn_bwd_bf16_d128_c0_rect_q985_kv62208"
          : rectMode == RECT_Q1024_MODE ? "attn_bwd_bf16_d128_c0_rect_q1024_kv62208"
          : shortDense ? "attn_bwd_bf16_d64_c0_short_dense"
          : directD111 ? "attn_bwd_bf16_d128_c0_padded_direct_d111"
          : longDense ? "attn_bwd_bf16_d128_c0_long_dense"
          : longGqa ? "attn_bwd_bf16_d128_c0_long_gqa"
          : wideBatch ? "attn_bwd_bf16_d128_c0_long_wide_batch"
          : causal128 ? "attn_bwd_bf16_d128_c1_long_gqa"
          : causal256 ? "attn_bwd_bf16_d256_c1_long_gqa"
                      : "attn_bwd_bf16_d256_c2_long_gqa";
    const auto preferredMode = rectMode != 0 ? rectMode : longDense ? 1 : wideBatch ? 3 : 2;
    // Availability alone must not demote the incumbent to a generic hosted row.
    // Use the same invocation/LDS/source checks as explicit kernel selection.
    for(const auto& set : discoverDescriptorSets())
    {
        if(set.engine.name != "hipkernel:aotriton_sdpa_bwd_gfx1250")
        {
            continue;
        }
        for(const auto& pack : set.packs)
        {
            if(std::find(pack.arch.begin(), pack.arch.end(), "gfx1250") == pack.arch.end())
            {
                continue;
            }
            for(const auto& kernel : pack.kernels)
            {
                if(kernel.name == preferredName
                   && (shortDense ? intMetadataEquals(kernel, "block_m", 64)
                       : directD111 ? intMetadataEquals(kernel, "padded_direct_d111", 1)
                                    : intMetadataEquals(kernel, "long_dense", preferredMode))
                   && matchKernel(context, *problem, kernel).has_value())
                {
                    return true;
                }
            }
        }
    }
    return false;
}

void registerAotritonSdpaBwdGfx1250Symbols(SymbolScope<Handle>& scope)
{
    static const DispatchHandler s_handler(moduleCache());
    scope.add("hipkernel.aotriton_sdpa_bwd_gfx1250.graph_match", &graphMatches);
    scope.add("hipkernel.aotriton_sdpa_bwd_gfx1250.kernel_match", &kernelMatches);
    scope.add("hipkernel.aotriton_sdpa_bwd_gfx1250.score", &score);
    scope.add("hipkernel.aotriton_sdpa_bwd_gfx1250.dispatch", &s_handler);
    // Separate descriptor set and four-stage ABI; reuse module-cache lifetime.
    static const D59DispatchHandler s_d59Handler(moduleCache());
    scope.add("hipkernel.aotriton_sdpa_bwd_gfx1250_d59.graph_match", &d59GraphMatches);
    scope.add("hipkernel.aotriton_sdpa_bwd_gfx1250_d59.kernel_match", &d59KernelMatches);
    scope.add("hipkernel.aotriton_sdpa_bwd_gfx1250_d59.score", &score);
    scope.add("hipkernel.aotriton_sdpa_bwd_gfx1250_d59.dispatch", &s_d59Handler);
}

void resetAotritonSdpaBwdGfx1250ModuleCache()
{
    moduleCache().clear();
}

void registerAotritonSdpaBwdGfx1250DecodeSymbols(SymbolScope<Handle>& scope)
{
    static const DecodeDispatchHandler s_handler(decodeModuleCache());
    scope.add("hipkernel.aotriton_sdpa_bwd_gfx1250_decode.graph_match", &decodeGraphMatches);
    scope.add("hipkernel.aotriton_sdpa_bwd_gfx1250_decode.kernel_match", &decodeKernelMatches);
    scope.add("hipkernel.aotriton_sdpa_bwd_gfx1250_decode.score", &score);
    scope.add("hipkernel.aotriton_sdpa_bwd_gfx1250_decode.dispatch", &s_handler);
}

void resetAotritonSdpaBwdGfx1250DecodeModuleCache()
{
    decodeModuleCache().clear();
}
} // namespace hip_kernel_provider::kernel_ingestor_engine

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_AOTRITON_BWD
