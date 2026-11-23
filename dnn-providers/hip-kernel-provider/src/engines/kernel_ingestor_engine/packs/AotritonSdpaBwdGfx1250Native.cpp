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

// Offline AOTriton/Triton objects only. Prep converts natural-log Stats to log2 L,
// computes Delta = sum(O * dO), and writes both for the two gradient passes.

constexpr std::string_view ENGINE = "aotriton_sdpa_bwd_gfx1250";
constexpr int64_t PREP_ROWS = 32;
constexpr unsigned int BLOCK_THREADS = 128;
constexpr std::array<int64_t, 4> WIDTHS{32, 64, 128, 256};
constexpr int64_t GRID_YZ_LIMIT = 65535;
// The Triton kernels use signed i32 row coordinates and causal interval arithmetic.
constexpr int64_t SEQUENCE_LIMIT = sdpa_graph::INT32_LIMIT / 4;
constexpr size_t WORKSPACE_ALIGNMENT = 256;
constexpr size_t OPERAND_ALIGNMENT = bwd::detail::REQUIRED_ALIGNMENT_BYTES;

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
    DQ,
    DK,
    DV,
    OPERAND_COUNT
};
using Uids = std::array<int64_t, OPERAND_COUNT>;
using Pointers = std::array<void*, OPERAND_COUNT>;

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

bool addressFits(const bwd::Strides& s, int64_t batch, int64_t heads, int64_t rows, int64_t bytes)
{
    // Masked lanes can still compute an address; allow the full padded tile and width.
    int64_t elements = WIDTHS.back();
    const int64_t limit = std::numeric_limits<int64_t>::max() / bytes;
    const std::array<std::pair<int64_t, int64_t>, 3> axes{
        {{batch - 1, s.batch},
         {heads - 1, s.head},
         {tilesFor(rows, PREP_ROWS) * PREP_ROWS - 1, s.seq}}};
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

struct Problem
{
    SdpaBwdProblem bwd;
    Uids uids;
    Workspace workspace;
    int64_t widthTile;
    int64_t causalType;
};

std::optional<Problem> reject(std::string_view cause, std::string_view detail, bool log)
{
    if(log)
    {
        const sdpa_graph::DeclinedBy declined{ENGINE, cause};
        HIPDNN_PLUGIN_LOG_INFO(declined << detail);
    }
    return std::nullopt;
}

std::optional<Problem> matchProblem(const MatchContext& context, bool log = false)
{
    const auto& device = context.deviceProperties;
    if(hipdnn_plugin_sdk::stripArchFeatures(device.gcnArchName) != "gfx1250"
       || (device.warpSize != 0 && device.warpSize != 32))
    {
        return std::nullopt;
    }

    bwd::MatchOptions options;
    options.acceptFloat = true;
    const auto matched = bwd::matchSdpaBackward(context, options);
    if(const auto* failure = std::get_if<bwd::Decline>(&matched))
    {
        return reject(failure->cause, failure->detail, log);
    }
    const auto& p = std::get<SdpaBwdProblem>(matched);
    const auto& a
        = context.graph.getNodeWrapper(0).attributesAs<bwd::data_objects::SdpaBackwardAttributes>();

    // The prebuilt path is dense SDPA only. The common matcher already rejects ALiBi,
    // override shapes, device scales, mixed tensor dtypes and independent K/V head counts.
    if(p.paddingMask || p.ragged.any())
    {
        return reject(
            "varlen", "padding masks, length tensors and ragged layouts are unsupported", log);
    }
    if(p.biasUid != bwd::NO_UID || p.dbiasUid != bwd::NO_UID)
    {
        return reject("bias", "additive bias and bias gradients are unsupported", log);
    }
    if(p.dropoutP != 0.0F || a.seed_tensor_uid().has_value() || a.offset_tensor_uid().has_value())
    {
        return reject("dropout", "dropout and its RNG operands are unsupported", log);
    }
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
    return Problem{p,
                   {a.q_tensor_uid(),
                    a.k_tensor_uid(),
                    a.v_tensor_uid(),
                    a.o_tensor_uid(),
                    a.do_tensor_uid(),
                    a.stats_tensor_uid(),
                    a.dq_tensor_uid(),
                    a.dk_tensor_uid(),
                    a.dv_tensor_uid()},
                   *workspace,
                   *width,
                   causalType};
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

template <typename T>
const T* metadata(const KernelDefinition& kernel, const char* field)
{
    const auto found = kernel.metadata.find(field);
    return found == kernel.metadata.end() ? nullptr : std::get_if<T>(&found->second);
}

using SharedBytes = std::array<unsigned int, STAGE_COUNT>;

bool shortDenseShape(const Problem& problem)
{
    const auto& p = problem.bwd;
    const auto packed = [](const auto& stride) { return stride.seq == 64 && stride.head == 8192; };
    return p.dtype == DataType::BFLOAT16 && problem.causalType == 0
           && p.batch == 1 && p.numHeads == 4 && p.numKvHeads == 2
           && p.seqLenQ == 128 && p.seqLenKv == 128 && p.headDimQk == 64 && p.headDimV == 64
           && packed(p.q) && packed(p.k) && packed(p.v) && packed(p.dO)
           && packed(p.dQ) && packed(p.dK) && packed(p.dV);
}

std::optional<SharedBytes>
    matchKernel(const MatchContext& context, const Problem& problem, const KernelDefinition& kernel)
{
    const auto intEquals = [&](const char* key, int64_t expected) {
        const auto* value = metadata<int64_t>(kernel, key);
        return value != nullptr && *value == expected;
    };
    const auto* dtype = metadata<std::string>(kernel, "dtype");
    const auto tile = gradientTile(problem.widthTile, problem.bwd.dtype);
    if(dtype == nullptr || *dtype != dtypeName(problem.bwd.dtype)
       || !intEquals("head_dim_max", problem.widthTile)
       || !intEquals("causal_type", problem.causalType)
       || !(intEquals("block_m", tile) || (shortDenseShape(problem) && intEquals("block_m", 64)))
       || !intEquals("block_n", tile) || !intEquals("block_size", BLOCK_THREADS)
       || kernel.sources.size() != STAGE_COUNT)
    {
        return std::nullopt;
    }
    const auto ldsLimit = context.deviceProperties.sharedMemPerBlock;
    SharedBytes result{};
    for(size_t i = 0; i < STAGE_COUNT; ++i)
    {
        const auto source = kernel.sources.find(LAUNCH_NAMES[i]);
        const auto* bytes = metadata<int64_t>(kernel, SHARED_FIELDS[i]);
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

bool kernelMatches(const MatchContext& context, const BoundTokens&, const KernelDefinition& kernel)
{
    const auto problem = matchProblem(context);
    return problem && matchKernel(context, *problem, kernel).has_value();
}

double score(const MatchContext&, const BoundTokens&, const KernelDefinition& kernel)
{
    return static_cast<double>(kernel.priority);
}

// Triton emits two trailing explicit scratch pointers even when the object needs neither.
// Its ELF argument entries may be unnamed, so check the recorded kinds and sizes.
std::vector<KernelArgument> signatureFor(Stage stage)
{
    const KernelArgument ptr{"global_buffer", static_cast<uint32_t>(sizeof(void*)), 0, ""};
    const KernelArgument i64{"by_value", sizeof(int64_t), 0, ""};
    const KernelArgument i32{"by_value", sizeof(int32_t), 0, ""};
    const KernelArgument f32{"by_value", sizeof(float), 0, ""};
    if(stage == PREP)
    {
        std::vector<KernelArgument> signature(5, ptr); // O, dO, Stats, L, Delta
        signature.insert(signature.end(), 9, i64);
        signature.insert(signature.end(), 2, i32);
        signature.insert(signature.end(), 2, ptr);
        return signature;
    }
    const bool kv = stage == DKDV;
    std::vector<KernelArgument> signature{ptr, ptr, ptr, f32}; // Q, K, V, scale
    signature.insert(signature.end(), kv ? 5 : 4, ptr); // dO, output(s), L, Delta
    signature.insert(signature.end(), kv ? 18 : 15, i64);
    signature.insert(signature.end(), 6, i32);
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

[[noreturn]] void badParam(const char* message)
{
    throw hipdnn_plugin_sdk::HipdnnPluginException(HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                                                   std::string(ENGINE) + ": " + message);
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
                                                signatureFor(stage));
            const auto& p = problem->bwd;
            const bool kv = stage == DKDV;
            const auto tile = stage == PREP ? PREP_ROWS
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
        const auto& p = prepared->problem.bwd;
        if(p.scaleSource == bwd::ScaleSource::TENSOR)
        {
            prepared->scale = hipdnn_plugin_sdk::makeScalarOperand(
                context.graph.getTensorMap(), p.scaleUid, "scale");
        }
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
        const auto base = reinterpret_cast<uintptr_t>(workspace);
        if(workspace == nullptr || base % OPERAND_ALIGNMENT != 0
           || problem.workspace.bytes > std::numeric_limits<uintptr_t>::max() - base)
        {
            badParam("a separate, aligned L and Delta workspace is required");
        }
        Pointers ptr{};
        for(size_t i = 0; i < ptr.size(); ++i)
        {
            auto* operand
                = hipdnn_plugin_sdk::findDeviceBuffer(problem.uids[i], buffers, count).ptr;
            const auto address = reinterpret_cast<uintptr_t>(operand);
            if(operand == nullptr || address % OPERAND_ALIGNMENT != 0)
            {
                badParam("null or misaligned device operand");
            }
            if(address >= base && address - base < problem.workspace.bytes)
            {
                badParam("device operand aliases the workspace");
            }
            if(i >= DQ && std::find(ptr.begin(), ptr.end(), operand) != ptr.end())
            {
                badParam("aliased gradient output");
            }
            ptr[i] = operand;
        }

        double scale = static_cast<double>(p.scaleValue);
        if(prepared.scale)
        {
            scale = hipdnn_plugin_sdk::toDouble(
                hipdnn_plugin_sdk::resolveScalarOperand(*prepared.scale, buffers, count));
        }
        if(!std::isfinite(scale) || std::fabs(scale) > sdpa_graph::MAX_SOFTMAX_SCALE)
        {
            badParam("scale must be finite and at most 2^20 in magnitude");
        }
        const auto scaleF32 = static_cast<float>(scale);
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
                    scratch,
                    scratch);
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
                    scratch,
                    scratch);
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
                        scratch,
                        scratch);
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

bool shouldPreferShortDenseAotritonBwd(const MatchContext& context)
{
    const auto problem = matchProblem(context);
    if(!problem || !shortDenseShape(*problem))
    {
        return false;
    }
    static const bool hasShortDense = [] {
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
                if(std::any_of(pack.kernels.begin(), pack.kernels.end(), [](const auto& kernel) {
                       return kernel.name == "attn_bwd_bf16_d64_c0_short_dense";
                   }))
                {
                    return true;
                }
            }
        }
        return false;
    }();
    return hasShortDense;
}

void registerAotritonSdpaBwdGfx1250Symbols(SymbolScope<Handle>& scope)
{
    static const DispatchHandler s_handler(moduleCache());
    scope.add("hipkernel.aotriton_sdpa_bwd_gfx1250.graph_match", &graphMatches);
    scope.add("hipkernel.aotriton_sdpa_bwd_gfx1250.kernel_match", &kernelMatches);
    scope.add("hipkernel.aotriton_sdpa_bwd_gfx1250.score", &score);
    scope.add("hipkernel.aotriton_sdpa_bwd_gfx1250.dispatch", &s_handler);
}

void resetAotritonSdpaBwdGfx1250ModuleCache()
{
    moduleCache().clear();
}
} // namespace hip_kernel_provider::kernel_ingestor_engine

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_AOTRITON_BWD
