// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

#include <hip/hip_runtime_api.h>

#include <hipdnn_flatbuffers_sdk/utilities/FlatbufferUtils.hpp>
#include <hipdnn_plugin_sdk/PluginDeviceBuffers.hpp>
#include <hipdnn_plugin_sdk/PluginException.hpp>
#include <hipdnn_plugin_sdk/PluginLogging.hpp>
#include <hipdnn_plugin_sdk/RuntimePassByValue.hpp>
#include <hipdnn_plugin_sdk/ingestor/Descriptors.hpp>
#include <hipdnn_plugin_sdk/ingestor/IKernelDispatchHandler.hpp>
#include <hipdnn_plugin_sdk/ingestor/KernelDefinition.hpp>
#include <hipdnn_plugin_sdk/ingestor/MatchContext.hpp>

#include "compilation/KpackKernelLoader.hpp"
#include "core/Handle.hpp"
#include "device/LaunchDeviceOrdinal.hpp"
#include "engines/kernel_ingestor_engine/IngestorKernelCode.hpp"
#include "engines/kernel_ingestor_engine/helpers/MetadataFillProgram.hpp"
#include "engines/kernel_ingestor_engine/helpers/UnifiedAttentionMetadataSections.hpp"
#include "engines/kernel_ingestor_engine/packs/AttentionDropout.hpp"
#include "engines/kernel_ingestor_engine/packs/UnifiedAttentionGeometry.hpp"
#include "engines/kernel_ingestor_engine/packs/UnifiedAttentionGraphMatch.hpp"

/**
 * @file UnifiedAttention2DCommon.hpp
 * @brief What the unified-attention 2D packs share (hipkernel:Gfx950AttentionUnified2D and
 *        hipkernel:Gfx942AttentionUnified2D): the graph match, the kernel match against a
 *        candidate's baked metadata, and the native dispatch, parameterised by one
 *        descriptor per architecture.
 *
 * Both packs serve a dense BSHD SDPA-forward node through rocKE's tiled 2D paged-KV kernel,
 * with or without dropout (a kernel built with it appends its form's arguments), with the
 * same ABI, the same identity block table in the plan's workspace and the same grid
 * formula (UnifiedAttentionGeometry.hpp), so one copy of that code serves both. What differs
 * per architecture reaches it through Unified2DGraphArch and Unified2DArch: the traits, the
 * engine and its tokens, the decode hand-off rule, which GQA ratios the catalog ships, whether
 * the mask is restricted, how the candidate's record is read (`candidateFor`), which head
 * facts a candidate bakes (`headsMatch`) and the extra checks prepare() makes. Scoring, the
 * KMD field names and the candidate record stay in each pack's own native file, which also
 * owns its module cache and registration.
 *
 * Header-only: the candidate type is the pack's own, so the kernel match and the handler are
 * templates over it.
 */
namespace hip_kernel_provider::kernel_ingestor_engine::unified_attention
{

using hipdnn_plugin_sdk::ingestor::IKernelDispatchHandler;
using hipdnn_plugin_sdk::ingestor::KernelArgument;
using hipdnn_plugin_sdk::ingestor::PreparedDispatch;

/// The KMD `dtype` field both packs' variants carry.
inline constexpr std::string_view DTYPE_FIELD = "dtype";

/// The GQA group (query heads per key/value head) of a head pair, or nullopt when the pair has
/// none: no key/value heads, or a query head count they do not divide.
inline std::optional<int64_t> gqaRatio(int64_t numQueryHeads, int64_t numKvHeads)
{
    if(numKvHeads <= 0 || numQueryHeads % numKvHeads != 0)
    {
        return std::nullopt;
    }
    return numQueryHeads / numKvHeads;
}

/// What the graph match asks of one architecture's engine.
struct Unified2DGraphArch
{
    /// "gfx942" or "gfx950": the head of every error this module throws for the arch.
    std::string_view label;
    /// The engine name its decline lines carry.
    std::string_view engineName;
    const UnifiedAttentionArchTraits* traits = nullptr;
    BoundTokenNames tokens;
    /// Whether decode (seqlen_q 1) of a head size and head pair is the split-KV engine's.
    bool (*decodeHandedOff)(int64_t headSize, int64_t numQueryHeads, int64_t numKvHeads) = nullptr;
    /// The split-KV engine's name as its decline line spells it.
    std::string_view decodeEngineLabel;
    /// Whether a graph asking for a mask other than the bottom-right causal band is declined
    /// by name: the catalog carries only that kernel. False serves every mask kind.
    bool bottomRightOnly = false;
    /// The GQA groups the catalog ships, or nullptr when no group is judged: a catalog keyed
    /// by head pair rather than by ratio lists pairs a ratio list cannot name.
    const int64_t* shippedGqaRatios = nullptr;
    std::size_t numShippedGqaRatios = 0;
};

/// Whether the catalog ships a kernel for GQA group @p ratio: the one ratio rule. graph_match
/// declines a group this refuses by name, so it cannot empty the catalog at kernel_match.
inline bool servesGqaRatio(const Unified2DGraphArch& arch, int64_t ratio)
{
    if(arch.shippedGqaRatios == nullptr)
    {
        return true;
    }
    for(std::size_t i = 0; i < arch.numShippedGqaRatios; ++i)
    {
        if(arch.shippedGqaRatios[i] == ratio)
        {
            return true;
        }
    }
    return false;
}

/// The shipped groups as a decline line spells them: "1, 2, 4, 8 and 16".
inline std::string describeShippedGqaRatios(const Unified2DGraphArch& arch)
{
    std::string text;
    for(std::size_t i = 0; i < arch.numShippedGqaRatios; ++i)
    {
        if(i > 0)
        {
            text += i + 1 == arch.numShippedGqaRatios ? " and " : ", ";
        }
        text += std::to_string(arch.shippedGqaRatios[i]);
    }
    return text;
}

/**
 * @brief Graph-scoped applicability for the whole engine.
 *
 * The shared unified-attention match (UnifiedAttentionGraphMatch.hpp) around the 2D engines'
 * rules: a whole GQA group the catalog ships (up to the traits' widest), head_size 64 or 128,
 * q_len <= kv_len, decode handed to the split-KV engine, and the arch's mask restriction. Each
 * decline of a graph with an SDPA-forward node logs its cause at INFO under the engine's name;
 * any other graph declines silently.
 *
 * @warning Returning std::nullopt empties this engine's WHOLE catalog and skips EVERY
 *          remaining pack, not just this one.
 */
inline std::optional<BoundTokens> graphMatches(const MatchContext& context,
                                               const Unified2DGraphArch& arch)
{
    const auto operands = matchOperands(context, arch.engineName);
    if(!operands.has_value())
    {
        return std::nullopt;
    }
    const auto& problem = operands->problem;

    // GQA: the kernel derives its group size by integer division, so a non-divisible pair
    // silently drops heads, and a group over the traits' widest is a shape it is not built
    // for.
    const auto ratio = gqaRatio(problem.numQueryHeads, problem.numKvHeads);
    if(!ratio.has_value() || *ratio > arch.traits->maxQueriesPerKv)
    {
        HIPDNN_PLUGIN_LOG_INFO(
            (DeclinedBy{arch.engineName, "gqa"})
            << "query heads " << problem.numQueryHeads << " must be a whole multiple, at most "
            << arch.traits->maxQueriesPerKv << ", of key/value heads " << problem.numKvHeads);
        return std::nullopt;
    }

    // A group the catalog ships no kernel for would pass every check below and then empty the
    // catalog at kernel_match, with no line to say why. Every group reaching here is one the
    // kernel runs (the check above), so this is catalog coverage, not a kernel limit.
    if(!servesGqaRatio(arch, *ratio))
    {
        HIPDNN_PLUGIN_LOG_INFO((DeclinedBy{arch.engineName, "gqa"})
                               << "a GQA group of " << *ratio
                               << " has no kernel in this catalog yet; the kernel runs groups "
                                  "up to "
                               << arch.traits->maxQueriesPerKv << ", the catalog ships "
                               << describeShippedGqaRatios(arch));
        return std::nullopt;
    }

    // head_size 64 or 128: the catalog contains only those two.
    if(problem.headSize != 64 && problem.headSize != 128)
    {
        HIPDNN_PLUGIN_LOG_INFO((DeclinedBy{arch.engineName, "head_size"})
                               << "head size " << problem.headSize
                               << ": this catalog contains kernels for 64 and 128 only");
        return std::nullopt;
    }

    // The kernel's seq_lens contract (vLLM's) is q_len <= kv_len per sequence: its causal
    // limit is seq_len - q_len, which a longer query makes negative.
    if(problem.seqLenQ > problem.seqLenKv)
    {
        HIPDNN_PLUGIN_LOG_INFO((DeclinedBy{arch.engineName, "shape"})
                               << "seqlen_q " << problem.seqLenQ << " exceeds seqlen_kv "
                               << problem.seqLenKv << "; the kernel needs q_len <= kv_len");
        return std::nullopt;
    }

    const auto matched = matchAttributes(context,
                                         *operands->attributes,
                                         problem,
                                         arch.engineName,
                                         *arch.traits,
                                         /*servesDropout=*/true);
    if(!matched.has_value())
    {
        return std::nullopt;
    }

    // Decode (one query token per sequence) is the split-KV engine's wherever it can be
    // built: there the 2D kernel runs one under-filled Q block per sequence while the
    // split-KV kernel splits the keys across CTAs. No select_path crossover is replayed: the
    // boundary is this static rule. The split-KV kernels have no dropout, so a dropout decode
    // stays here, as in rocKE's dispatch.
    if(problem.seqLenQ == 1 && matched->dropout.form == attention_dropout::DropoutForm::NONE
       && arch.decodeHandedOff(problem.headSize, problem.numQueryHeads, problem.numKvHeads))
    {
        HIPDNN_PLUGIN_LOG_INFO((DeclinedBy{arch.engineName, "decode"})
                               << "decode (seqlen_q 1) at head size " << problem.headSize
                               << " with a GQA group of " << *ratio << " is served by the split-KV "
                               << arch.decodeEngineLabel << " engine");
        return std::nullopt;
    }

    // The tiled 2D body of some archs computes only the bottom-right causal band, so the
    // catalog carries only that mask. A graph asking for another is declined by name here
    // rather than left to empty the catalog at kernel_match. Top-left at Sq == Skv is the same
    // computation; declining it too is a scope choice, not a kernel limit.
    if(arch.bottomRightOnly && matched->mask != MaskType::BOTTOM_RIGHT_CAUSAL)
    {
        HIPDNN_PLUGIN_LOG_INFO(
            (DeclinedBy{arch.engineName, "mask"})
            << (matched->mask == MaskType::NO_MASK ? "no causal mask" : "a top-left causal mask")
            << " is not supported; the " << arch.label
            << " kernel computes the bottom-right causal band only");
        return std::nullopt;
    }
    return bindGraph(*operands->attributes,
                     matched->mask,
                     matched->scale,
                     matched->stats,
                     arch.tokens,
                     matched->dropout);
}

/// What the kernel match and the handler ask of one architecture's engine, over its candidate
/// record @p Candidate (which must carry `headSize`, `blockSize`, `maskType`, `slidingWindow`,
/// `numWarps`, `blockMPerWarp` and `emitLse`: whether the kernel also writes the stats output,
/// always false where no LSE-on kernel ships).
template <typename Candidate>
struct Unified2DArch
{
    Unified2DGraphArch graph;
    /// The candidate's baked configuration, or nullopt when it has none this engine can
    /// launch. Total: an absent or malformed field declines, never throws.
    std::optional<Candidate> (*candidateFor)(const KernelDefinition& kernel) = nullptr;
    /// Whether @p candidate's baked head facts fit @p problem: the head pair itself or only
    /// its ratio. Must be total over a non-dividing pair.
    bool (*headsMatch)(const Candidate& candidate, const SdpaShape& problem) = nullptr;
    /// The checks prepare() makes beyond the shared ones, once the candidate and the problem
    /// are known: throws HipdnnPluginException with HIPDNN_PLUGIN_STATUS_BAD_PARAM for a
    /// launch the candidate cannot serve. nullptr for none.
    void (*prepareChecks)(const Candidate& candidate,
                          const SdpaShape& problem,
                          const KernelDefinition& kernel)
        = nullptr;
};

/// The head of every error the dispatch throws for @p label's engine.
inline std::string errorPrefix(std::string_view label)
{
    return std::string(label) + " attention_unified_2d: ";
}

/// Throws HIPDNN_PLUGIN_STATUS_BAD_PARAM with @p text under @p label's engine prefix.
[[noreturn]] inline void refuse(std::string_view label, const std::string& text)
{
    throw hipdnn_plugin_sdk::HipdnnPluginException(HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                                                   errorPrefix(label) + text);
}

/**
 * @brief Kernel-scoped applicability: does THIS candidate's baked metadata fit?
 *
 * One binary serves any sequence length and batch of its configuration: batch, seqlen_q and
 * seqlen_kv reach the kernel as runtime arguments and in the metadata the fill kernel writes, so
 * the metadata carries no shape and none is compared. What a candidate does bake, and what this
 * checks against the graph:
 *
 *   - dtype, head_size, the arch's head facts (Unified2DArch::headsMatch), the mask kind and
 *     the sliding window;
 *   - the stats output: a candidate that writes it (emit_lse) serves only a graph that asks
 *     for it, and every other candidate only a graph that does not;
 *   - the dropout form, likewise: the kernels' arguments and results differ by form;
 *   - block_size, which must divide seqlen_kv (the identity cache is whole blocks).
 */
template <typename Candidate>
bool kernelMatches(const MatchContext& context,
                   const BoundTokens& bound,
                   const KernelDefinition& kernel,
                   const Unified2DArch<Candidate>& arch)
{
    const auto* attributesPtr = sdpaNode(context);
    if(attributesPtr == nullptr)
    {
        return false;
    }
    const auto& attributes = *attributesPtr;

    // Checked, since a direct caller (not behind graph_match) may pass a malformed operand.
    const auto read = readProblem(context, attributes.q_tensor_uid(), attributes.k_tensor_uid());
    if(!read.has_value())
    {
        return false;
    }
    const auto& problem = *read;

    // Before any comparison that could divide by it.
    const auto candidate = arch.candidateFor(kernel);
    if(!candidate.has_value())
    {
        return false;
    }

    const auto dataTypeName = supportedDataTypeName(problem.dataType);
    if(!dataTypeName.has_value() || stringMetadata(kernel, DTYPE_FIELD) != dataTypeName)
    {
        return false;
    }

    if(candidate->headSize != problem.headSize || !arch.headsMatch(*candidate, problem))
    {
        return false;
    }

    const auto mask
        = hipdnn_plugin_sdk::ingestor::tryGetBoundInt(bound, arch.graph.tokens.maskType);
    if(!mask.has_value() || candidate->maskType != *mask)
    {
        return false;
    }

    // Sliding window: the kernel's mask structure differs with a window, so a windowed
    // variant is a different binary.
    const auto slidingWindow
        = hipdnn_plugin_sdk::ingestor::tryGetBoundInt(bound, arch.graph.tokens.slidingWindow);
    if(!slidingWindow.has_value() || candidate->slidingWindow != *slidingWindow)
    {
        return false;
    }

    // Only an LSE-on kernel serves a graph that asks for stats, and only such a graph: the
    // LSE store is baked in, with its trailing lse_ptr.
    const auto stats = hipdnn_plugin_sdk::ingestor::tryGetBoundInt(bound, arch.graph.tokens.stats);
    if(!stats.has_value() || candidate->emitLse != (*stats != NO_STATS))
    {
        return false;
    }

    if(!attention_dropout::candidateServesDropout(bound, arch.graph.tokens.dropout, kernel))
    {
        return false;
    }

    // The identity cache must be whole blocks of THIS candidate's size, and small enough for
    // the table the kernel indexes in 32 bits.
    return unifiedAttentionWorkspaceLayout(problem.batch, problem.seqLenKv, candidate->blockSize)
        .has_value();
}

/// The kernel signature for all variants of the 2D engines: 10 pointers, 6 scalars, the two
/// strides (`_attn_signature(include_bt_stride=True, include_qq_bias_stride=True)`) and the
/// runtime shape kernargs (`RUNTIME_KERNARG_FIELDS`: head counts and window).
///
/// NAMES ARE LOAD-BEARING. requireSignatureMatch compares kind and size always, but names
/// only when BOTH sides carry one. Kind and size alone cannot tell the ten pointers apart, nor
/// the f32 scalars from the i32 ones, so without names an operand permutation passes the check
/// and the kernel reads the wrong buffers with no error and no status code. hkp_pack lowers
/// the recorded names out of the rocKE builder's own parameter list, so keep these spellings
/// identical to the Python (kernels/<arch>/attention_tiled_2d.py,
/// build_unified_attention_2d_tiled's `b.param` calls); a divergence here fails every
/// dispatch rather than silently weakening the check. The Unified2D signature tests check
/// this list against the one rocKE declares, generated from rocKE at build time with the
/// rocKE engine on or off (tests/.../packs/RockeKernelSignatures.hpp).
///
/// Offsets mirror the packed kernarg layout. They are not compared; they exist so the
/// mismatch diagnostic prints the real layout beside the recorded one. An LSE-on kernel
/// (@p emitLse) appends lse_ptr, and a dropout kernel then its form's block (@p dropout), in
/// rocKE's order (`tiled_2d_signature(..., dropout=True)` / `dropout_mask=True`).
inline std::vector<KernelArgument> unified2DKernelSignature(bool emitLse = false,
                                                            attention_dropout::DropoutForm dropout
                                                            = attention_dropout::DropoutForm::NONE)
{
    constexpr auto PTR = static_cast<uint32_t>(sizeof(void*));
    constexpr auto I32 = static_cast<uint32_t>(sizeof(int32_t));
    constexpr auto F32 = static_cast<uint32_t>(sizeof(float));

    std::vector<KernelArgument> arguments{
        KernelArgument{"global_buffer", PTR, 0, "output_ptr"},
        KernelArgument{"global_buffer", PTR, 8, "query_ptr"},
        KernelArgument{"global_buffer", PTR, 16, "key_cache_ptr"},
        KernelArgument{"global_buffer", PTR, 24, "value_cache_ptr"},
        KernelArgument{"global_buffer", PTR, 32, "sink_ptr"},
        KernelArgument{"global_buffer", PTR, 40, "block_tables_ptr"},
        KernelArgument{"global_buffer", PTR, 48, "seq_lens_ptr"},
        KernelArgument{"global_buffer", PTR, 56, "alibi_slopes_ptr"},
        KernelArgument{"global_buffer", PTR, 64, "qq_bias_ptr"},
        KernelArgument{"global_buffer", PTR, 72, "query_start_len_ptr"},
        KernelArgument{"by_value", F32, 80, "scale"},
        KernelArgument{"by_value", F32, 84, "k_scale"},
        KernelArgument{"by_value", F32, 88, "v_scale"},
        KernelArgument{"by_value", F32, 92, "out_scale"},
        KernelArgument{"by_value", F32, 96, "softcap"},
        KernelArgument{"by_value", I32, 100, "num_seqs"},
        KernelArgument{"by_value", I32, 104, "block_table_stride"},
        KernelArgument{"by_value", I32, 108, "qq_bias_stride0"},
        KernelArgument{"by_value", I32, 112, "num_query_heads"},
        KernelArgument{"by_value", I32, 116, "num_kv_heads"},
        KernelArgument{"by_value", I32, 120, "sliding_window"}};
    if(emitLse)
    {
        // After the runtime kernargs, 8-byte aligned (read off the compiled LSE kernel).
        arguments.push_back(KernelArgument{"global_buffer", PTR, 128, "lse_ptr"});
    }
    attention_dropout::appendDropoutArguments(arguments, dropout);
    if(dropout == attention_dropout::DropoutForm::PHILOX)
    {
        // The unified kernels also take the extents their Philox counters run over.
        for(const char* name : {"dropout_max_seqlen_q", "dropout_max_seqlen_k"})
        {
            const uint32_t end = arguments.back().offset + arguments.back().size;
            arguments.push_back(KernelArgument{"by_value", I32, (end + I32 - 1) / I32 * I32, name});
        }
    }
    return arguments;
}

/// The compiled kernel plus everything launch() needs, owning nothing that points back into
/// the MatchContext or BoundTokens it came from.
class PreparedUnified2D : public PreparedDispatch
{
public:
    PreparedUnified2D(IngestorKernelCode code,
                      UnifiedAttentionBinding binding,
                      SdpaShape problem,
                      UnifiedAttentionWorkspaceLayout layout,
                      MetadataFillPlan fillPlan,
                      std::string fillArch,
                      int64_t slidingWindow,
                      attention_dropout::DropoutLaunch dropout = {},
                      std::optional<attention_dropout::DropoutDumpLaunch> dropoutDump
                      = std::nullopt)
        : _code(std::move(code))
        , _binding(binding)
        , _problem(problem)
        , _layout(layout)
        , _fillPlan(fillPlan)
        , _fillArch(std::move(fillArch))
        , _slidingWindow(slidingWindow)
        , _dropout(dropout)
        , _dropoutDump(std::move(dropoutDump))
    {
    }

    compilation::IRunnableKernel& kernelForStream(hipStream_t stream) const
    {
        return _code.kernelForStream(stream);
    }

    const UnifiedAttentionBinding& binding() const
    {
        return _binding;
    }

    const SdpaShape& problem() const
    {
        return _problem;
    }

    const UnifiedAttentionWorkspaceLayout& layout() const
    {
        return _layout;
    }

    /// What the metadata fill kernel writes on every launch. Immutable, so concurrent launches
    /// of one plan share it.
    const MetadataFillPlan& fillPlan() const
    {
        return _fillPlan;
    }

    /// The architecture name the fill kernel was prepared under, as the device reports it.
    const std::string& fillArch() const
    {
        return _fillArch;
    }

    /// The variant's window, which the kernel reads as a kernarg.
    int64_t slidingWindow() const
    {
        return _slidingWindow;
    }

    /// Read only when the binding's dropout form is not NONE.
    const attention_dropout::DropoutLaunch& dropout() const
    {
        return _dropout;
    }

    /// The dump kernel's launch after the attention kernel, for a graph with an rng_dump.
    const std::optional<attention_dropout::DropoutDumpLaunch>& dropoutDump() const
    {
        return _dropoutDump;
    }

private:
    IngestorKernelCode _code;
    UnifiedAttentionBinding _binding;
    SdpaShape _problem;
    UnifiedAttentionWorkspaceLayout _layout;
    MetadataFillPlan _fillPlan;
    std::string _fillArch;
    int64_t _slidingWindow = 0;
    attention_dropout::DropoutLaunch _dropout;
    std::optional<attention_dropout::DropoutDumpLaunch> _dropoutDump;
};

/// The graph's problem, read from the bound Q and K uids. A null tensor means a bound uid
/// names no tensor: refused by name, since everything after indexes dims.
inline SdpaShape boundProblem(const MatchContext& context,
                              const UnifiedAttentionBinding& binding,
                              std::string_view label)
{
    const auto problem = readProblem(context, binding.q, binding.k);
    if(!problem.has_value())
    {
        refuse(label, "the bound Q or K tensor is missing or malformed");
    }
    return *problem;
}

/// The layout for a candidate's @p blockSize over @p problem, or a refusal that says which rule
/// failed.
inline UnifiedAttentionWorkspaceLayout requireLayout(int64_t blockSize,
                                                     const SdpaShape& problem,
                                                     const KernelDefinition& kernel,
                                                     std::string_view label)
{
    const auto layout = unifiedAttentionWorkspaceLayout(problem.batch, problem.seqLenKv, blockSize);
    if(!layout.has_value())
    {
        refuse(label,
               "kernel '" + hipdnn_plugin_sdk::ingestor::toString(kernel.kernelId)
                   + "' has block_size " + std::to_string(blockSize)
                   + ", which does not divide seqlen_kv " + std::to_string(problem.seqLenKv)
                   + " into a table the kernel can index");
    }
    return *layout;
}

/**
 * @brief The native dispatch behind an engine's UDD.
 *
 * Process-lifetime: the caller keeps @p arch and @p kpackLoader alive for as long as the
 * handler is registered.
 */
template <typename Candidate>
class Unified2DDispatchHandler : public IKernelDispatchHandler<Handle>
{
public:
    Unified2DDispatchHandler(const compilation::KpackKernelLoader& kpackLoader,
                             const Unified2DArch<Candidate>& arch)
        : _kpackLoader(kpackLoader)
        , _arch(arch)
    {
    }

    /// The identity block table, seq_lens and query_start_len, each section 256-byte aligned.
    size_t workspaceBytes(const MatchContext& context,
                          const BoundTokens& bound,
                          const KernelDefinition& kernel) const override
    {
        const auto binding = readBinding(bound, _arch.graph.tokens);
        const auto problem = boundProblem(context, binding, _arch.graph.label);
        const auto candidate = requireCandidate(kernel);
        return requireLayout(candidate.blockSize, problem, kernel, _arch.graph.label).totalBytes;
    }

    std::unique_ptr<PreparedDispatch> prepare(const MatchContext& context,
                                              const BoundTokens& bound,
                                              const KernelDefinition& kernel) const override
    {
        const auto binding = readBinding(bound, _arch.graph.tokens);

        // graph_match is the gate for this: a non-BSHD output declines there and never
        // reaches prepare(). This re-check is defence in depth for a caller that reaches the
        // handler without having matched, which is why it faults rather than declines: by
        // this point the engine has been chosen and there is no one left to defer to.
        const auto* o = findTensor(context, binding.o);
        if(o == nullptr || !isWellFormedOperand(*o) || !hasBshdStrides(*o))
        {
            refuse(_arch.graph.label,
                   "the output tensor is not dense BSHD; the kernel bakes that layout and "
                   "takes no stride arguments");
        }

        const auto candidate = requireCandidate(kernel);
        // kernelMatches pairs them; a caller that skipped it would launch the wrong kernarg
        // list.
        if(candidate.emitLse != (binding.stats != NO_STATS))
        {
            refuse(_arch.graph.label,
                   "kernel '" + hipdnn_plugin_sdk::ingestor::toString(kernel.kernelId)
                       + (candidate.emitLse ? "' writes stats, but the graph asks for none"
                                            : "' writes no stats, but the graph asks for them"));
        }
        // The same defence in depth for the dropout form, which decides the kernel arguments.
        const auto candidateForm = attention_dropout::candidateDropoutForm(kernel);
        if(!candidateForm.has_value() || *candidateForm != binding.dropout.form)
        {
            refuse(_arch.graph.label,
                   "kernel '" + hipdnn_plugin_sdk::ingestor::toString(kernel.kernelId)
                       + "' and the graph disagree on dropout");
        }
        const auto problem = boundProblem(context, binding, _arch.graph.label);
        if(_arch.prepareChecks != nullptr)
        {
            _arch.prepareChecks(candidate, problem, kernel);
        }
        const auto layout = requireLayout(candidate.blockSize, problem, kernel, _arch.graph.label);

        // The fill sections are checked before the code object is loaded, so a graph the
        // metadata cannot describe is refused by name without touching an archive. Their
        // offsets come from the same layout the kernel reads, so none can lie outside the
        // workspace.
        const auto fillPlan = unifiedAttentionIdentityFillPlan(
            layout,
            problem.batch,
            problem.seqLenQ,
            problem.seqLenKv,
            errorPrefix(_arch.graph.label) + "kernel '"
                + hipdnn_plugin_sdk::ingestor::toString(kernel.kernelId) + "' ");

        auto dropoutLaunch = attention_dropout::dropoutLaunchFor(
            context, binding.dropout, errorPrefix(_arch.graph.label));

        auto code = buildIngestorKernelCode(
            _kpackLoader,
            context,
            kernel,
            unified2DKernelSignature(candidate.emitLse, binding.dropout.form));

        // Grid from the SELECTED CANDIDATE'S geometry and the GRAPH PROBLEM, not from
        // descriptor shape metadata: the binary takes its shape at runtime.
        const auto geometry = unifiedAttention2DLaunchGeometry(
            *_arch.graph.traits,
            candidate.numWarps,
            candidate.blockMPerWarp,
            problem.numQueryHeads,
            problem.numKvHeads,
            problem.seqLenQ,
            problem.batch,
            hipdnn_plugin_sdk::ingestor::toString(kernel.kernelId));

        code.setBlockSize(geometry.blockX, 1, 1);
        code.setGridSize(geometry.gridX, geometry.gridY, geometry.gridZ);

        auto dropoutDump = attention_dropout::prepareDropoutDump(_kpackLoader,
                                                                 context,
                                                                 kernel,
                                                                 binding.dropoutDump,
                                                                 problem.batch,
                                                                 problem.numQueryHeads,
                                                                 problem.seqLenQ,
                                                                 problem.seqLenKv,
                                                                 errorPrefix(_arch.graph.label));

        // The fill kernel is compiled and loaded here, at plan build, after the attention
        // kernel's loader, so launch() never compiles and never allocates; a build that cannot
        // compile it is refused with the reason.
        std::string fillArch = context.deviceProperties.gcnArchName;
        static_cast<void>(metadataFillPrograms().prepare(context.deviceId, fillArch));

        return std::make_unique<PreparedUnified2D>(std::move(code),
                                                   binding,
                                                   problem,
                                                   layout,
                                                   fillPlan,
                                                   std::move(fillArch),
                                                   candidate.slidingWindow,
                                                   std::move(dropoutLaunch),
                                                   std::move(dropoutDump));
    }

    void launch(const Handle& handle,
                const PreparedDispatch& prepared,
                const hipdnnPluginDeviceBuffer_t* deviceBuffers,
                uint32_t numDeviceBuffers,
                void* workspace) const override
    {
        const auto& preparedUnified = dynamic_cast<const PreparedUnified2D&>(prepared);
        const auto& binding = preparedUnified.binding();
        const auto& layout = preparedUnified.layout();
        hipStream_t stream = handle.getStream();

        if(workspace == nullptr)
        {
            refuse(_arch.graph.label,
                   "launched without the " + std::to_string(layout.totalBytes)
                       + "-byte workspace workspaceBytes() asked for");
        }

        const auto q
            = hipdnn_plugin_sdk::findDeviceBuffer(binding.q, deviceBuffers, numDeviceBuffers);
        const auto k
            = hipdnn_plugin_sdk::findDeviceBuffer(binding.k, deviceBuffers, numDeviceBuffers);
        const auto v
            = hipdnn_plugin_sdk::findDeviceBuffer(binding.v, deviceBuffers, numDeviceBuffers);
        const auto o
            = hipdnn_plugin_sdk::findDeviceBuffer(binding.o, deviceBuffers, numDeviceBuffers);

        // The attention kernel and the stats buffer are resolved first: that is where a handle
        // from another architecture is refused, before anything is enqueued, and it loads this
        // device's attention module on first use. The fill function for the same device then
        // comes from bytes prepare() compiled.
        const auto& kernel = preparedUnified.kernelForStream(stream);
        void* statsPtr = nullptr;
        if(binding.stats != NO_STATS)
        {
            statsPtr = hipdnn_plugin_sdk::findDeviceBuffer(
                           binding.stats, deviceBuffers, numDeviceBuffers)
                           .ptr;
        }

        auto dropout = attention_dropout::resolveDropoutArguments(binding.dropout,
                                                                  preparedUnified.dropout(),
                                                                  deviceBuffers,
                                                                  numDeviceBuffers,
                                                                  errorPrefix(_arch.graph.label));

        // The block table, sequence lengths and query offsets are written by one fill launch on
        // the handle's stream, so the kernel launched next sees them. It reads no host memory,
        // so a captured replay needs nothing the plan owns, and the plan is immutable, so
        // concurrent launches of one plan share it safely.
        launchMetadataFillOnStream(device::launchDeviceOrdinal(stream),
                                   preparedUnified.fillArch(),
                                   preparedUnified.fillPlan(),
                                   workspace,
                                   stream);

        auto* const base = static_cast<unsigned char*>(workspace);
        void* const blockTables = base + layout.blockTablesOffset;
        void* const seqLens = base + layout.seqLensOffset;
        void* const queryStartLen = base + layout.queryStartLenOffset;

        // Unused pointers are null and the unused scalars neutral: the shipped variants have
        // no sinks, ALiBi, qq-bias, softcap or fp8, so the kernel never reads them.
        void* const unused = nullptr;
        const float neutralScale = 1.0F;
        const float noSoftcap = 0.0F;
        const int32_t noQqBiasStride = 0;

        const auto& p = preparedUnified.problem();
        // The Philox counters take the graph's declared extents.
        const auto maxSeqLenQ = static_cast<int32_t>(p.seqLenQ);
        const auto maxSeqLenKv = static_cast<int32_t>(p.seqLenKv);
        // The kernarg list, which an LSE-on kernel continues with the stats output and a
        // dropout kernel then ends with its form's block.
        const auto launchWith = [&](auto... tailArguments) {
            kernel.launch(stream,
                          o.ptr,
                          q.ptr,
                          k.ptr,
                          v.ptr,
                          unused,
                          blockTables,
                          seqLens,
                          unused,
                          unused,
                          queryStartLen,
                          binding.scale,
                          neutralScale,
                          neutralScale,
                          neutralScale,
                          noSoftcap,
                          static_cast<int32_t>(p.batch),
                          static_cast<int32_t>(layout.blocksPerSeq),
                          noQqBiasStride,
                          static_cast<int32_t>(p.numQueryHeads),
                          static_cast<int32_t>(p.numKvHeads),
                          static_cast<int32_t>(preparedUnified.slidingWindow()),
                          tailArguments...);
        };
        const auto launchWithDropout = [&](auto... statsArgument) {
            if(binding.dropout.form == attention_dropout::DropoutForm::PHILOX)
            {
                launchWith(statsArgument...,
                           dropout.seedPointer,
                           dropout.offsetPointer,
                           dropout.seed,
                           dropout.offset,
                           dropout.threshold,
                           dropout.scale,
                           maxSeqLenQ,
                           maxSeqLenKv);
            }
            else if(binding.dropout.form == attention_dropout::DropoutForm::MASK)
            {
                launchWith(statsArgument...,
                           dropout.mask,
                           dropout.maskStrides.at(0),
                           dropout.maskStrides.at(1),
                           dropout.maskStrides.at(2),
                           dropout.scalePointer,
                           dropout.scale);
            }
            else
            {
                launchWith(statsArgument...);
            }
        };
        if(binding.stats != NO_STATS)
        {
            launchWithDropout(statsPtr);
        }
        else
        {
            launchWithDropout();
        }
        if(preparedUnified.dropoutDump().has_value())
        {
            preparedUnified.dropoutDump()->launch(stream, deviceBuffers, numDeviceBuffers, dropout);
        }
    }

private:
    /// The candidate, or a refusal that names the kernel: kernel_match declines a candidate it
    /// cannot launch, so this is defence in depth for a caller that reaches the handler without
    /// having matched. The grid and CTA come from it, and there is no geometry to substitute
    /// that would not launch this binary with another binary's.
    Candidate requireCandidate(const KernelDefinition& kernel) const
    {
        const auto candidate = _arch.candidateFor(kernel);
        if(!candidate.has_value())
        {
            refuse(_arch.graph.label,
                   "kernel '" + hipdnn_plugin_sdk::ingestor::toString(kernel.kernelId)
                       + "' declares no supported geometry");
        }
        return *candidate;
    }

    const compilation::KpackKernelLoader& _kpackLoader;
    const Unified2DArch<Candidate>& _arch;
};

} // namespace hip_kernel_provider::kernel_ingestor_engine::unified_attention

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
