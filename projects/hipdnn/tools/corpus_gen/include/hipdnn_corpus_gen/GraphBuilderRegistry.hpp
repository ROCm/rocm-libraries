// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <hipdnn_corpus_gen/ArgumentResolver.hpp>

#include <hipdnn_corpus_gen/GraphBuilders.hpp>

#include <hipdnn_flatbuffers_sdk/utilities/json/Common.hpp>

#include <nlohmann/json.hpp>

#include <cstdint>
#include <functional>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

/// @file GraphBuilderRegistry.hpp
/// @brief Name-to-adapter table for the builder a metadata file names (RFC 0019.13 §4.3.6).
/// An adapter uses only the arguments it was given; a missing one is a refusal, never a guess.

namespace hipdnn_corpus_gen
{

/// A built graph, as the serialized bytes a problem file carries.
using GraphBytes = std::vector<uint8_t>;

struct BuildResult
{
    GraphBytes bytes;
    std::string error;

    bool ok() const
    {
        return error.empty() && !bytes.empty();
    }
};

namespace detail
{

/// The FlatBuffers dtype a declared name denotes, or nullopt for an unknown name (never a
/// silent FLOAT default).
inline std::optional<hipdnn_flatbuffers_sdk::data_objects::DataType>
    dataTypeFor(const std::string& name)
{
    using hipdnn_flatbuffers_sdk::data_objects::DataType;

    // Defers to the SDK's name table. Only runtime spellings (`to_string(DataType)`) and these
    // aliases are accepted: numpy spellings like `float16` would put names in the corpus that
    // the runtime's categorical encoding (RFC 0019 §6.5) never emits.
    static const std::map<std::string, std::string> s_aliases{
        {"fp32", "float"},
        {"fp64", "double"},
        {"fp16", "half"},
        {"bf16", "bfloat16"},
    };

    const auto alias = s_aliases.find(name);
    const auto& canonical = alias == s_aliases.end() ? name : alias->second;

    const nlohmann::json encodedName = canonical;
    try
    {
        const auto type = encodedName.get<DataType>();
        return type == DataType::UNSET ? std::nullopt : std::optional{type};
    }
    catch(const std::invalid_argument&)
    {
        return std::nullopt;
    }
}

/// Reads a resolved argument as a dims list, by name. Never by position: metadata argument
/// order need not match the builder's (§4.2's example declares dims before strides).
inline const std::vector<int64_t>* dims(const ArgumentResolution& resolved, const char* name)
{
    const auto* argument = resolved.find(name);
    return argument == nullptr ? nullptr : std::get_if<std::vector<int64_t>>(&argument->value);
}

inline std::optional<hipdnn_flatbuffers_sdk::data_objects::DataType>
    dtype(const ArgumentResolution& resolved, const char* name)
{
    const auto* argument = resolved.find(name);
    if(argument == nullptr)
    {
        return std::nullopt;
    }
    const auto* declared = std::get_if<std::string>(&argument->value);
    return declared == nullptr ? std::nullopt : dataTypeFor(*declared);
}

/// Reads a resolved argument as a boolean; absent reads as false, as the builders default.
inline bool flag(const ArgumentResolution& resolved, const char* name)
{
    const auto* argument = resolved.find(name);
    if(argument == nullptr)
    {
        return false;
    }
    if(const auto* held = std::get_if<bool>(&argument->value))
    {
        return *held;
    }
    // A bool parameter may arrive as its declared spelling.
    const auto* text = std::get_if<std::string>(&argument->value);
    return text != nullptr && (*text == "true" || *text == "1");
}

inline std::string enumName(const ArgumentResolution& resolved, const char* name)
{
    const auto* argument = resolved.find(name);
    if(argument == nullptr)
    {
        return {};
    }
    const auto* declared = std::get_if<std::string>(&argument->value);
    return declared == nullptr ? std::string{} : *declared;
}

/// Reads the causal diagonal's anchor. Absent is TOP_LEFT (the schema default); an unknown
/// spelling is nullopt, since the anchors mask different triangles when seqlen_q < seqlen_k.
inline std::optional<hipdnn_flatbuffers_sdk::data_objects::DiagonalAlignment>
    diagonalAlignment(const ArgumentResolution& resolved, const char* name)
{
    using hipdnn_flatbuffers_sdk::data_objects::DiagonalAlignment;

    const auto declared = enumName(resolved, name);
    if(declared.empty())
    {
        return DiagonalAlignment::TOP_LEFT;
    }
    if(declared == "top_left")
    {
        return DiagonalAlignment::TOP_LEFT;
    }
    if(declared == "bottom_right")
    {
        return DiagonalAlignment::BOTTOM_RIGHT;
    }
    return std::nullopt;
}

/// @brief Assembles one tensor role from `<role>Dims`, `<role>Strides` and an element type.
/// Undeclared dims or strides are a refusal, not a packed default.
inline std::optional<builders::TensorSpec>
    tensorRole(const ArgumentResolution& resolved,
               int64_t uid,
               const std::string& role,
               hipdnn_flatbuffers_sdk::data_objects::DataType type)
{
    const auto* d = dims(resolved, (role + "Dims").c_str());
    const auto* st = dims(resolved, (role + "Strides").c_str());
    if(d == nullptr || st == nullptr)
    {
        return std::nullopt;
    }
    builders::TensorSpec spec;
    spec.uid = uid;
    spec.name = role;
    spec.dims = *d;
    spec.strides = *st;
    // `<role>DataType` overrides the dtype for one tensor, e.g. fp32 saved norm statistics.
    spec.dataType = dtype(resolved, (role + "DataType").c_str()).value_or(type);
    // A declared `rank` pads with trailing unit dims (see padToDeclaredRank), row-major.
    const auto declared = enumName(resolved, "rank");
    if(!declared.empty() && spec.dims.size() < static_cast<size_t>(std::stoll(declared)))
    {
        spec.dims.resize(static_cast<size_t>(std::stoll(declared)), 1);
        spec.strides = hipdnn_data_sdk::utilities::generateStrides(spec.dims);
    }
    return spec;
}

/// @brief The graph's element types: io as given, compute and intermediate as declared.
/// An absent computeDataType is io's type; a declaration that draws it (the conv ones draw
/// half beside float) sets it explicitly.
inline builders::GraphTypes graphTypesFrom(const ArgumentResolution& resolved,
                                           hipdnn_flatbuffers_sdk::data_objects::DataType io)
{
    builders::GraphTypes types = builders::GraphTypes::uniform(io);
    types.compute = dtype(resolved, "computeDataType").value_or(io);
    types.intermediate = dtype(resolved, "intermediateDataType").value_or(io);
    return types;
}

inline builders::TensorSpec tensorFrom(int64_t uid,
                                       const char* name,
                                       const std::vector<int64_t>& dims,
                                       const std::vector<int64_t>& strides,
                                       hipdnn_flatbuffers_sdk::data_objects::DataType type)
{
    builders::TensorSpec spec;
    spec.uid = uid;
    spec.name = name;
    spec.dims = dims;
    spec.strides = strides;
    spec.dataType = type;
    return spec;
}

/// A norm's scale/bias shape for @p x: x's rank, 1 everywhere but the trailing (normalized)
/// dimension. The frontend reads which dimensions are normalized off where scale is not 1.
inline std::vector<int64_t> normAffineDims(const std::vector<int64_t>& x)
{
    std::vector<int64_t> dims(x.size(), 1);
    if(!dims.empty())
    {
        dims.back() = x.back();
    }
    return dims;
}

/// A norm's epsilon: a pass-by-value fp32 scalar, which the frontend requires it to be.
inline builders::TensorSpec normEpsilon(int64_t uid)
{
    auto spec = tensorFrom(
        uid, "epsilon", {1}, {1}, hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT);
    spec.scalarValue = 1e-5F;
    return spec;
}

/// One batchnorm tensor. Activations carry the declared dtype; stats and affine tensors carry
/// `statsDataType` if declared (MIOpen and HIP_MLOPS take them only in fp32).
inline std::optional<builders::TensorSpec>
    batchnormRole(const ArgumentResolution& resolved,
                  int64_t uid,
                  const std::string& role,
                  hipdnn_flatbuffers_sdk::data_objects::DataType io)
{
    if(role == "epsilon")
    {
        return normEpsilon(uid);
    }
    const bool activation = role == "x" || role == "y" || role == "dy" || role == "dx";
    return tensorRole(
        resolved, uid, role, activation ? io : dtype(resolved, "statsDataType").value_or(io));
}

/// @p dims padded with trailing unit dims to the declared `rank`, if any: the same problem,
/// spelled for engines (HIP_MLOPS) that take only 4-D or 5-D tensors.
inline std::vector<int64_t> padToDeclaredRank(const ArgumentResolution& resolved,
                                              std::vector<int64_t> dims)
{
    const auto declared = enumName(resolved, "rank");
    if(!declared.empty())
    {
        const auto rank = static_cast<size_t>(std::stoll(declared));
        while(dims.size() < rank)
        {
            dims.push_back(1);
        }
    }
    return dims;
}

/// Normalized trailing-dim count after padding to the declared rank: the padded unit dims fall
/// inside the normalized span, so they are added to @p declaredCount.
inline int64_t paddedNormalizedDimCount(const ArgumentResolution& resolved,
                                        size_t declaredRank,
                                        int64_t declaredCount)
{
    const auto padded = padToDeclaredRank(resolved, std::vector<int64_t>(declaredRank, 1));
    return declaredCount + static_cast<int64_t>(padded.size() - declaredRank);
}

/// The forward phase a norm declares in its `phase` argument: absent or "inference" is the
/// inference graph, "training" the one that also writes the statistics its backward reads.
/// Anything else is nullopt.
inline std::optional<hipdnn_flatbuffers_sdk::data_objects::NormFwdPhase>
    normPhase(const ArgumentResolution& resolved)
{
    using hipdnn_flatbuffers_sdk::data_objects::NormFwdPhase;

    const auto declared = enumName(resolved, "phase");
    if(declared.empty() || declared == "inference")
    {
        return NormFwdPhase::INFERENCE;
    }
    if(declared == "training")
    {
        return NormFwdPhase::TRAINING;
    }
    return std::nullopt;
}

/// A statistics tensor a training forward writes for @p x, always fp32: x's extent where
/// @p affine (the scale shape) is 1 -- the batch dimensions -- and 1 where it spans the
/// normalized dimensions.
inline builders::TensorSpec normStatsFor(int64_t uid,
                                         const char* name,
                                         const std::vector<int64_t>& x,
                                         const std::vector<int64_t>& affine)
{
    std::vector<int64_t> shape(x.size(), 1);
    for(size_t i = 0; i < x.size() && i < affine.size(); ++i)
    {
        if(affine[i] == 1)
        {
            shape[i] = x[i];
        }
    }
    return tensorFrom(uid,
                      name,
                      shape,
                      hipdnn_data_sdk::utilities::generateStrides(shape),
                      hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT);
}

/// The saved statistics a norm backward reads, when the declaration gives them as
/// `meanDims`/`meanStrides` and `invVarianceDims`/`invVarianceStrides` (uids @p firstUid and
/// the next). Neither declared is a backward that recomputes them; one alone sets @p error.
inline std::optional<builders::NormSavedStats>
    savedStats(const ArgumentResolution& resolved,
               int64_t firstUid,
               hipdnn_flatbuffers_sdk::data_objects::DataType type,
               std::string& error)
{
    if(dims(resolved, "meanDims") == nullptr && dims(resolved, "invVarianceDims") == nullptr)
    {
        return std::nullopt;
    }
    const auto mean = tensorRole(resolved, firstUid, "mean", type);
    const auto invVariance = tensorRole(resolved, firstUid + 1, "invVariance", type);
    if(!mean.has_value() || !invVariance.has_value())
    {
        error = "saved statistics need meanDims/Strides and invVarianceDims/Strides together";
        return std::nullopt;
    }
    return builders::NormSavedStats{*mean, *invVariance};
}

/// Reads a resolved argument as a floating-point scalar; absent reads as @p fallback.
inline double scalar(const ArgumentResolution& resolved, const char* name, double fallback = 0.0)
{
    const auto* argument = resolved.find(name);
    if(argument == nullptr)
    {
        return fallback;
    }
    if(const auto* held = std::get_if<double>(&argument->value))
    {
        return *held;
    }
    if(const auto* held = std::get_if<int64_t>(&argument->value))
    {
        return static_cast<double>(*held);
    }
    return fallback;
}

/// Reads a resolved argument as an integer; absent reads as @p fallback.
inline int64_t integer(const ArgumentResolution& resolved, const char* name, int64_t fallback = 0)
{
    const auto* argument = resolved.find(name);
    if(argument == nullptr)
    {
        return fallback;
    }
    if(const auto* held = std::get_if<int64_t>(&argument->value))
    {
        return *held;
    }
    if(const auto* held = std::get_if<std::vector<int64_t>>(&argument->value))
    {
        return held->empty() ? fallback : held->front();
    }
    return fallback;
}

/// A pointwise node's mode (by FlatBuffers enumerator name) and its activation scalars. Two
/// parameterised activations networks use are spelled as one name, because a corpus draws
/// them as one choice: RELU6 (RELU_FWD with an upper clip of 6, MobileNetV2) and LEAKY_RELU
/// (RELU_FWD with a 0.1 slope below zero, YOLO); each sets only its own scalar. A backward or
/// binary node cannot carry those scalars, so its reader names itself in @p refusingReader and
/// either name is refused rather than built as plain RELU_FWD.
inline bool pointwiseModeAndScalars(const ArgumentResolution& resolved,
                                    hipdnn_flatbuffers_sdk::data_objects::PointwiseMode& mode,
                                    builders::PointwiseScalars& scalars,
                                    std::string& error,
                                    const char* refusingReader = nullptr)
{
    // An absent argument leaves its field null, as the schema intends.
    const auto optional = [&resolved](const char* name) -> flatbuffers::Optional<float> {
        if(resolved.find(name) == nullptr)
        {
            return flatbuffers::nullopt;
        }
        return static_cast<float>(scalar(resolved, name));
    };
    scalars.reluLowerClip = optional("reluLowerClip");
    scalars.reluUpperClip = optional("reluUpperClip");
    scalars.reluLowerClipSlope = optional("reluLowerClipSlope");
    scalars.swishBeta = optional("swishBeta");
    scalars.eluAlpha = optional("eluAlpha");
    scalars.softplusBeta = optional("softplusBeta");
    const auto declared = enumName(resolved, "mode");
    if(declared == "RELU6" || declared == "LEAKY_RELU")
    {
        if(refusingReader != nullptr)
        {
            error
                = std::string(refusingReader) + ": mode '" + declared + "' is a forward activation";
            return false;
        }
        mode = hipdnn_flatbuffers_sdk::data_objects::PointwiseMode::RELU_FWD;
        if(declared == "RELU6")
        {
            scalars.reluUpperClip = 6.0F;
        }
        else
        {
            scalars.reluLowerClipSlope = 0.1F;
        }
        return true;
    }
    if(!declared.empty())
    {
        const auto* names = hipdnn_flatbuffers_sdk::data_objects::EnumNamesPointwiseMode();
        bool matched = false;
        for(size_t i = 0; names[i] != nullptr; ++i)
        {
            if(declared == names[i])
            {
                mode = static_cast<hipdnn_flatbuffers_sdk::data_objects::PointwiseMode>(i);
                matched = true;
            }
        }
        if(!matched)
        {
            error = "unknown pointwise mode '" + declared + "'";
            return false;
        }
    }
    return true;
}

/// The activation a fused graph ends with, when `fusion` declares one: read from `mode` like any
/// pointwise node, its scalars into @p scalars. nullopt when `fusion` is absent or "none".
inline std::optional<hipdnn_flatbuffers_sdk::data_objects::PointwiseMode> fusedActivation(
    const ArgumentResolution& resolved, builders::PointwiseScalars& scalars, std::string& error)
{
    const auto fusion = enumName(resolved, "fusion");
    if(fusion.empty() || fusion == "none")
    {
        return std::nullopt;
    }
    auto mode = hipdnn_flatbuffers_sdk::data_objects::PointwiseMode::RELU_FWD;
    if(!pointwiseModeAndScalars(resolved, mode, scalars, error))
    {
        return std::nullopt;
    }
    return mode;
}

/// Resolves a declared enumerator name against a FlatBuffers EnumNames table; false if
/// unknown. MIN and MAX are reserved in the schemas, so the names are MIN_OP and MAX_OP.
template <typename Enum>
bool resolveEnum(const ArgumentResolution& resolved,
                 const char* name,
                 const char* const* table,
                 Enum& out)
{
    const auto declared = enumName(resolved, name);
    if(declared.empty())
    {
        return true; // not declared; the caller's default stands
    }
    for(size_t i = 0; table[i] != nullptr; ++i)
    {
        if(declared == table[i])
        {
            out = static_cast<Enum>(i);
            return true;
        }
    }
    return false;
}

inline GraphBytes toBytes(const flatbuffers::FlatBufferBuilder& builder)
{
    const auto* data = builder.GetBufferPointer();
    return {data, data + builder.GetSize()};
}

/// Uids of an attention graph's optional operands, clear of the nine its roles take.
enum SdpaOperandUid : int64_t
{
    SDPA_SCALE_UID = 11,
    SDPA_BIAS_UID,
    SDPA_SEQ_LEN_Q_UID,
    SDPA_SEQ_LEN_KV_UID,
    SDPA_SEED_UID,
    SDPA_DROPOUT_OFFSET_UID,
    SDPA_SINK_UID,
    SDPA_Q_OFFSETS_UID,
    SDPA_KV_OFFSETS_UID,
    SDPA_DESCALE_Q_UID,
    SDPA_DESCALE_K_UID,
    SDPA_DESCALE_V_UID,
    SDPA_DBIAS_UID,
    SDPA_DSINK_UID,
    SDPA_PAGE_TABLE_K_UID,
    SDPA_PAGE_TABLE_V_UID
};

/// What the `dropout` form drops. Any non-zero rate selects the dropout kernel; this one is the
/// rate the test SDK's dropout graphs use.
constexpr float SDPA_FORM_DROPOUT_PROBABILITY = 0.1F;

/// @brief One optional attention operand from `<role>Dims`, `<role>Strides` and
/// `<role>DataType`, or nullopt with @p error set when one is undeclared.
///
/// The element type is required, not defaulted to the graph's: an operand's type is part of what
/// it is (INT32 lengths, an INT64 seed, sink logits in their declared type).
inline std::optional<builders::TensorSpec> sdpaOperand(const ArgumentResolution& resolved,
                                                       const std::string& builder,
                                                       const std::string& form,
                                                       int64_t uid,
                                                       const char* name,
                                                       const std::string& role,
                                                       std::string& error)
{
    const auto* d = dims(resolved, (role + "Dims").c_str());
    const auto* st = dims(resolved, (role + "Strides").c_str());
    const auto type = dtype(resolved, (role + "DataType").c_str());
    if(d == nullptr || st == nullptr || !type.has_value())
    {
        error = builder + ": form '" + form + "' needs " + role + "Dims/" + role + "Strides/" + role
                + "DataType";
        return std::nullopt;
    }
    return tensorFrom(uid, name, *d, *st, *type);
}

/// Whether @p type is one of the four fp8 encodings an attention graph takes its Q, K and V in.
/// FP8_E8M0 is a block-scale type, never an operand's.
inline bool isFp8Operand(hipdnn_flatbuffers_sdk::data_objects::DataType type)
{
    using hipdnn_flatbuffers_sdk::data_objects::DataType;
    return type == DataType::FP8_E4M3 || type == DataType::FP8_E5M2
           || type == DataType::FP8_E4M3_FNUZ || type == DataType::FP8_E5M2_FNUZ;
}

/// @brief Binds the Q, K and V descales of an fp8 forward, one FLOAT element each from the
/// shared `descaleDims`, `descaleStrides` and `descaleDataType`. Returns the reason it cannot,
/// empty on success.
///
/// An fp8 attention graph is not valid without them: the plans that take fp8 decline a graph
/// missing one (SdpaFwdPlanBuilder.cpp checkFp8Descales; the references' isSupportedSdpaFwdNode),
/// and the graph's dtype says it is fp8, so no `form` selects them.
inline std::string applySdpaFp8Descales(const ArgumentResolution& resolved,
                                        const std::string& builder,
                                        builders::SdpaForwardOperands& operands)
{
    const auto* d = dims(resolved, "descaleDims");
    const auto* st = dims(resolved, "descaleStrides");
    const auto type = dtype(resolved, "descaleDataType");
    if(d == nullptr || st == nullptr || !type.has_value())
    {
        return builder + ": fp8 inputs need descaleDims/descaleStrides/descaleDataType";
    }
    operands.descaleQ = tensorFrom(SDPA_DESCALE_Q_UID, "descale_q", *d, *st, *type);
    operands.descaleK = tensorFrom(SDPA_DESCALE_K_UID, "descale_k", *d, *st, *type);
    operands.descaleV = tensorFrom(SDPA_DESCALE_V_UID, "descale_v", *d, *st, *type);
    return {};
}

/// @brief Binds the per-batch valid lengths, INT32 [B, 1, 1, 1] seq_len_q and seq_len_kv, with
/// the padding mask that reads them. Returns the reason it cannot, empty on success.
inline std::string applySdpaLengths(const ArgumentResolution& resolved,
                                    const std::string& builder,
                                    const std::string& form,
                                    builders::SdpaOptions& options,
                                    builders::SdpaOperands& operands)
{
    std::string error;
    auto seqLenQ
        = sdpaOperand(resolved, builder, form, SDPA_SEQ_LEN_Q_UID, "seqLenQ", "seqLen", error);
    auto seqLenKv
        = sdpaOperand(resolved, builder, form, SDPA_SEQ_LEN_KV_UID, "seqLenKv", "seqLen", error);
    if(!seqLenQ.has_value() || !seqLenKv.has_value())
    {
        return error;
    }
    options.paddingMask = true;
    operands.seqLenQ = std::move(seqLenQ);
    operands.seqLenKv = std::move(seqLenKv);
    return {};
}

/// @brief Applies the declared `form` of an attention graph that both directions build the same
/// way: which optional attributes and tensors it binds, everything else as the plain graph has
/// it.
///
/// Absent or `plain` binds none, so a declaration without a form builds the graph it always did.
/// Returns the reason a form cannot be built, empty on success. The forms only one direction has
/// (`paged` forward, `dsink` and `dbias` backward) and `ragged` (built differently per
/// direction) are the adapters' own; here they are unknown, which is what an adapter that does
/// not build them reports.
inline std::string applySdpaCommonForm(const ArgumentResolution& resolved,
                                       const std::string& builder,
                                       const std::string& form,
                                       builders::SdpaOptions& options,
                                       builders::SdpaOperands& operands)
{
    std::string error;
    if(form.empty() || form == "plain")
    {
        return {};
    }
    if(form == "alibi")
    {
        // No tensor: the slopes are cuDNN's, fixed by the query head count (SEM-021).
        options.alibiMask = true;
        return {};
    }
    if(form == "sink")
    {
        // The sink logits, read by either direction (a frozen sink in the backward).
        operands.sink = sdpaOperand(resolved, builder, form, SDPA_SINK_UID, "sink", "sink", error);
        return error;
    }
    if(form == "scale_unset")
    {
        options.attnScale = 0.0F;
        return {};
    }
    if(form == "scale_tensor")
    {
        // The scale is the tensor's default, so the graph executes as stated whether or not the
        // caller overrides it; the frontend requires a pass-by-value scalar here.
        if(options.attnScale == 0.0F)
        {
            return builder + ": form 'scale_tensor' needs attnScale, the tensor's default";
        }
        auto scale = sdpaOperand(resolved, builder, form, SDPA_SCALE_UID, "scale", "scale", error);
        if(!scale.has_value())
        {
            return error;
        }
        scale->scalarValue = options.attnScale;
        scale->runtimePassByValue = true;
        options.attnScale = 0.0F;
        operands.scale = std::move(scale);
        return {};
    }
    if(form == "dropout")
    {
        // One role for both: Philox's seed and offset are alike scalars.
        auto seed = sdpaOperand(resolved, builder, form, SDPA_SEED_UID, "seed", "seed", error);
        auto offset = sdpaOperand(
            resolved, builder, form, SDPA_DROPOUT_OFFSET_UID, "dropoutOffset", "seed", error);
        if(!seed.has_value() || !offset.has_value())
        {
            return error;
        }
        options.dropoutProbability = SDPA_FORM_DROPOUT_PROBABILITY;
        operands.seed = std::move(seed);
        operands.dropoutOffset = std::move(offset);
        return {};
    }
    if(form == "padded")
    {
        return applySdpaLengths(resolved, builder, form, options, operands);
    }
    if(form == "bias")
    {
        auto bias = sdpaOperand(resolved, builder, form, SDPA_BIAS_UID, "bias", "bias", error);
        if(!bias.has_value())
        {
            return error;
        }
        // An optional `biasDtype` argument: fp32 writes the bias in FLOAT whatever type
        // `biasDataType` gave (the dense attention engines read no other); same, or a declaration
        // without the argument, keeps that type, so an existing declaration builds the graph it
        // always did. Any other spelling is refused, as diagonalAlignment's is.
        const auto biasDtype = enumName(resolved, "biasDtype");
        if(biasDtype == "fp32")
        {
            bias->dataType = hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT;
        }
        else if(!biasDtype.empty() && biasDtype != "same")
        {
            return builder + ": biasDtype must be same or fp32";
        }
        operands.bias = std::move(bias);
        return {};
    }
    return builder + ": form '" + form + "' is not one it builds";
}

/// @brief Packs @p querySide through one INT32 [B + 1, 1, 1, 1] offset tensor and @p keySide
/// through another, each tensor's elements per token being its token stride (so the strides
/// must lay the tokens out contiguously). The forward's ragged form is the test SDK's
/// vLLM-form compact THD (Q, O and the statistics, then K and V; no length tensors); the
/// backward's packs Q, O, dO, dQ and the statistics, then K, V, dK and dV, and adds the
/// lengths (applySdpaLengths). Returns the reason it cannot, empty on success.
inline std::string applySdpaRaggedOffsets(const ArgumentResolution& resolved,
                                          const std::string& builder,
                                          const std::string& form,
                                          const std::vector<builders::TensorSpec*>& querySide,
                                          const std::vector<builders::TensorSpec*>& keySide,
                                          builders::SdpaOperands& operands)
{
    std::string error;
    auto qOffsets
        = sdpaOperand(resolved, builder, form, SDPA_Q_OFFSETS_UID, "qOffsets", "offsets", error);
    auto kvOffsets
        = sdpaOperand(resolved, builder, form, SDPA_KV_OFFSETS_UID, "kvOffsets", "offsets", error);
    if(!qOffsets.has_value() || !kvOffsets.has_value())
    {
        return error;
    }

    constexpr size_t TOKEN_AXIS = 2;
    const auto pack = [&](builders::TensorSpec& tensor, const builders::TensorSpec& offsets) {
        if(tensor.strides.size() <= TOKEN_AXIS || tensor.strides[TOKEN_AXIS] < 1)
        {
            error = builder + ": form '" + form + "' needs " + tensor.name
                    + "Strides with a positive token stride at axis 2";
            return;
        }
        tensor.raggedOffsetUid = offsets.uid;
        tensor.raggedOffsetMultiplier = tensor.strides[TOKEN_AXIS];
    };
    for(auto* tensor : querySide)
    {
        pack(*tensor, *qOffsets);
    }
    for(auto* tensor : keySide)
    {
        pack(*tensor, *kvOffsets);
    }
    if(!error.empty())
    {
        return error;
    }
    operands.raggedOffsets = {*qOffsets, *kvOffsets};
    return {};
}

/// @brief Pages a forward's K and V (cuDNN's paged attention, SEM-009): each becomes a container
/// [B x M, H_kv, kvBlockSize, D] of M blocks per sequence, sequence b's keys in blocks b x M up to
/// b x M + M - 1, read through INT32 [B, 1, M, 1] tables (`pageTableDims`, `pageTableStrides`,
/// `pageTableDataType`), with the per-batch lengths the frontend requires of a paged graph and
/// max_seq_len_kv the declared key extent. A block keeps the declared token-major layout: its
/// stride is kvBlockSize tokens, its head and token strides are the dense tensor's. Returns the
/// reason it cannot, empty on success.
inline std::string applySdpaPagedKv(const ArgumentResolution& resolved,
                                    const std::string& builder,
                                    const std::string& form,
                                    builders::TensorSpec& k,
                                    builders::TensorSpec& v,
                                    builders::SdpaOptions& options,
                                    builders::SdpaForwardOperands& operands)
{
    std::string error = applySdpaLengths(resolved, builder, form, options, operands);
    if(!error.empty())
    {
        return error;
    }
    auto tableK = sdpaOperand(
        resolved, builder, form, SDPA_PAGE_TABLE_K_UID, "page_table_k", "pageTable", error);
    auto tableV = sdpaOperand(
        resolved, builder, form, SDPA_PAGE_TABLE_V_UID, "page_table_v", "pageTable", error);
    if(!tableK.has_value() || !tableV.has_value())
    {
        return error;
    }
    // An expression yields a number, integral or not; a block size must be a whole count.
    const double declaredBlockSize = scalar(resolved, "kvBlockSize", 0.0);
    const auto blockSize = static_cast<int64_t>(declaredBlockSize);
    if(blockSize < 1 || static_cast<double>(blockSize) != declaredBlockSize)
    {
        return builder + ": form '" + form + "' needs a positive whole kvBlockSize";
    }

    constexpr size_t RANK = 4;
    constexpr size_t HEAD_AXIS = 1;
    constexpr size_t TOKEN_AXIS = 2;
    const auto& table = tableK->dims;
    if(table.size() != RANK || k.dims.size() != RANK || v.dims.size() != RANK
       || table[0] != k.dims[0] || table[2] < 1)
    {
        return builder + ": form '" + form + "' needs rank-4 K and V and a [B, 1, M, 1] page table";
    }
    const int64_t keys = k.dims[TOKEN_AXIS];
    if(keys > table[2] * blockSize || keys > std::numeric_limits<int32_t>::max())
    {
        return builder + ": form '" + form + "' pages " + std::to_string(keys)
               + " keys into fewer than that many slots";
    }
    for(auto* tensor : {&k, &v})
    {
        if(tensor->strides.size() != RANK
           || tensor->strides[TOKEN_AXIS] < tensor->strides[HEAD_AXIS])
        {
            std::string why = builder;
            why += ": form '";
            why += form;
            why += "' needs a token-major ";
            why += tensor->name;
            return why;
        }
        const int64_t tokenStride = tensor->strides[TOKEN_AXIS];
        tensor->dims = {table[0] * table[2], tensor->dims[HEAD_AXIS], blockSize, tensor->dims[3]};
        tensor->strides = {
            blockSize * tokenStride, tensor->strides[HEAD_AXIS], tokenStride, tensor->strides[3]};
    }
    operands.pageTableK = std::move(tableK);
    operands.pageTableV = std::move(tableV);
    operands.maxSeqLenKv = static_cast<int32_t>(keys);
    return {};
}

/// @brief Applies a backward form the forward does not have: `dbias` binds the bias and writes
/// its gradient in the bias's dims and type; `dsink` binds the sink logits and writes their
/// gradient, in the sink's dims and type. Any other form, `sink` (a frozen sink) among them,
/// goes to applySdpaCommonForm. Returns the reason it cannot, empty on success.
inline std::string applySdpaBackwardForm(const ArgumentResolution& resolved,
                                         const std::string& builder,
                                         const std::string& form,
                                         builders::SdpaOptions& options,
                                         builders::SdpaBackwardOperands& operands)
{
    std::string error;
    if(form == "dbias")
    {
        operands.bias = sdpaOperand(resolved, builder, form, SDPA_BIAS_UID, "bias", "bias", error);
        operands.dbias
            = sdpaOperand(resolved, builder, form, SDPA_DBIAS_UID, "dbias", "bias", error);
        return error;
    }
    if(form == "dsink")
    {
        operands.sink = sdpaOperand(resolved, builder, form, SDPA_SINK_UID, "sink", "sink", error);
        operands.dsink
            = sdpaOperand(resolved, builder, form, SDPA_DSINK_UID, "dsink", "sink", error);
        return error;
    }
    return applySdpaCommonForm(resolved, builder, form, options, operands);
}

/// The mode a convolution declares as `convMode`, a FlatBuffers ConvMode name; absent is
/// CROSS_CORRELATION, what every framework means by a convolution. nullopt for UNSET or a name
/// the schema does not have.
inline std::optional<hipdnn_flatbuffers_sdk::data_objects::ConvMode>
    convMode(const ArgumentResolution& resolved)
{
    using hipdnn_flatbuffers_sdk::data_objects::ConvMode;
    auto mode = ConvMode::CROSS_CORRELATION;
    if(!resolveEnum(
           resolved, "convMode", hipdnn_flatbuffers_sdk::data_objects::EnumNamesConvMode(), mode)
       || mode == ConvMode::UNSET)
    {
        return std::nullopt;
    }
    return mode;
}

/// A convolution's padding, stride, dilation and mode; nullopt with @p error naming @p builder
/// when one is absent or `convMode` names no mode.
inline std::optional<builders::ConvGeometry>
    convGeometry(const ArgumentResolution& resolved, const char* builder, std::string& error)
{
    const auto* pre = dims(resolved, "prePadding");
    const auto* post = dims(resolved, "postPadding");
    const auto* stride = dims(resolved, "convStrides");
    const auto* dil = dims(resolved, "convDilation");
    if(pre == nullptr || post == nullptr || stride == nullptr || dil == nullptr)
    {
        error = std::string(builder) + " needs prePadding, postPadding, convStrides, convDilation";
        return std::nullopt;
    }
    const auto mode = convMode(resolved);
    if(!mode.has_value())
    {
        error = std::string(builder) + ": convMode must be CROSS_CORRELATION or CONVOLUTION";
        return std::nullopt;
    }
    return builders::ConvGeometry{*pre, *post, *stride, *dil, *mode};
}

/// The stages a fused convolution's `fusion` names, in graph order after the convolution.
struct ConvFusionStages
{
    bool scale = false;
    bool bias = false;
    bool activation = false;
};

/// Every `fusion` name a fused convolution takes, with its stages.
inline const std::map<std::string, ConvFusionStages>& convFusionTable()
{
    static const std::map<std::string, ConvFusionStages> s_stages{
        {"bias_activation", {false, true, true}},
        {"activation", {false, false, true}},
        {"bias", {false, true, false}},
        {"scale_bias", {true, true, false}},
        {"scale_bias_activation", {true, true, true}},
    };
    return s_stages;
}

/// The stages @p fusion names; absent is bias_activation, the one shape there was before the
/// others. nullopt with @p error listing the names for a name convFusionTable lacks.
inline std::optional<ConvFusionStages> convFusionStages(const std::string& fusion,
                                                        std::string& error)
{
    const auto& table = convFusionTable();
    const auto found = table.find(fusion.empty() ? "bias_activation" : fusion);
    if(found == table.end())
    {
        error = "fusion must be one of";
        for(const auto& [name, stages] : table)
        {
            error += (name == table.begin()->first ? " " : ", ") + name;
        }
        return std::nullopt;
    }
    return found->second;
}

} // namespace detail

/// One adapter: resolved arguments in, serialized graph out.
using BuilderAdapter = std::function<BuildResult(const ArgumentResolution&)>;

/// @brief The builders a metadata file may name (§4.4 check 5 requires the name to resolve).
inline const std::map<std::string, BuilderAdapter>& builderRegistry()
{
    static const std::map<std::string, BuilderAdapter> s_registry{
        {"convolutionForward",
         [](const ArgumentResolution& resolved) -> BuildResult {
             const auto* x = detail::dims(resolved, "xDims");
             const auto* xs = detail::dims(resolved, "xStrides");
             const auto* w = detail::dims(resolved, "wDims");
             const auto* ws = detail::dims(resolved, "wStrides");
             const auto* y = detail::dims(resolved, "yDims");
             const auto* ys = detail::dims(resolved, "yStrides");
             const auto type = detail::dtype(resolved, "dataType");
             if(x == nullptr || xs == nullptr || w == nullptr || ws == nullptr || y == nullptr
                || ys == nullptr || !type.has_value())
             {
                 return {{},
                         "convolutionForward needs xDims, xStrides, wDims, wStrides, yDims, "
                         "yStrides, dataType"};
             }
             std::string error;
             const auto geometry = detail::convGeometry(resolved, "convolutionForward", error);
             if(!geometry.has_value())
             {
                 return {{}, error};
             }
             return {builders::convolutionForward(detail::tensorFrom(1, "x", *x, *xs, *type),
                                                  detail::tensorFrom(2, "w", *w, *ws, *type),
                                                  detail::tensorFrom(3, "y", *y, *ys, *type),
                                                  *geometry,
                                                  detail::graphTypesFrom(resolved, *type)),
                     ""};
         }},

        {"convolutionBiasActivation",
         [](const ArgumentResolution& resolved) -> BuildResult {
             const auto* x = detail::dims(resolved, "xDims");
             const auto* xs = detail::dims(resolved, "xStrides");
             const auto* w = detail::dims(resolved, "wDims");
             const auto* ws = detail::dims(resolved, "wStrides");
             const auto* y = detail::dims(resolved, "yDims");
             const auto* ys = detail::dims(resolved, "yStrides");
             const auto type = detail::dtype(resolved, "dataType");
             if(x == nullptr || xs == nullptr || w == nullptr || ws == nullptr || y == nullptr
                || ys == nullptr || !type.has_value())
             {
                 return {{}, "convolutionBiasActivation needs the convolutionForward arguments"};
             }
             std::string error;
             const auto geometry
                 = detail::convGeometry(resolved, "convolutionBiasActivation", error);
             if(!geometry.has_value())
             {
                 return {{}, error};
             }
             // `fusion` names the stages after the convolution (detail::convFusionTable);
             // only the stages it names read their argument.
             const auto stages
                 = detail::convFusionStages(detail::enumName(resolved, "fusion"), error);
             if(!stages.has_value())
             {
                 return {{}, "convolutionBiasActivation: " + error};
             }
             builders::ConvEpilogue epilogue;
             if(stages->activation)
             {
                 auto activation = hipdnn_flatbuffers_sdk::data_objects::PointwiseMode::RELU_FWD;
                 if(!detail::pointwiseModeAndScalars(
                        resolved, activation, epilogue.activationScalars, error))
                 {
                     return {{}, error};
                 }
                 epilogue.activation = activation;
             }
             if(stages->bias)
             {
                 epilogue.bias = detail::tensorRole(resolved, 3, "bias", *type);
                 if(!epilogue.bias.has_value())
                 {
                     return {{}, "convolutionBiasActivation with a bias needs biasDims/Strides"};
                 }
             }
             if(stages->scale)
             {
                 epilogue.scale = detail::tensorRole(resolved, 5, "scale", *type);
                 if(!epilogue.scale.has_value())
                 {
                     return {{}, "convolutionBiasActivation with a scale needs scaleDims/Strides"};
                 }
             }
             return {builders::convolutionBiasActivation(detail::tensorFrom(1, "x", *x, *xs, *type),
                                                         detail::tensorFrom(2, "w", *w, *ws, *type),
                                                         detail::tensorFrom(4, "y", *y, *ys, *type),
                                                         *geometry,
                                                         epilogue,
                                                         detail::graphTypesFrom(resolved, *type)),
                     ""};
         }},

        {"sdpaForward",
         [](const ArgumentResolution& resolved) -> BuildResult {
             const auto* q = detail::dims(resolved, "qDims");
             const auto* qs = detail::dims(resolved, "qStrides");
             const auto* k = detail::dims(resolved, "kDims");
             const auto* ks = detail::dims(resolved, "kStrides");
             const auto* v = detail::dims(resolved, "vDims");
             const auto* vs = detail::dims(resolved, "vStrides");
             const auto* o = detail::dims(resolved, "oDims");
             const auto* os = detail::dims(resolved, "oStrides");
             const auto type = detail::dtype(resolved, "dataType");
             if(q == nullptr || qs == nullptr || k == nullptr || ks == nullptr || v == nullptr
                || vs == nullptr || o == nullptr || os == nullptr || !type.has_value())
             {
                 return {{},
                         "sdpaForward needs qDims/qStrides, kDims/kStrides, vDims/vStrides, "
                         "oDims/oStrides, dataType"};
             }
             const auto alignment = detail::diagonalAlignment(resolved, "diagonalAlignment");
             if(!alignment.has_value())
             {
                 return {{}, "sdpaForward: diagonalAlignment must be top_left or bottom_right"};
             }
             builders::SdpaOptions options;
             options.causalMask = detail::flag(resolved, "causalMask");
             options.paddingMask = detail::flag(resolved, "paddingMask");
             options.alibiMask = detail::flag(resolved, "alibiMask");
             options.generateStats = detail::flag(resolved, "generateStats");
             options.attnScale = static_cast<float>(detail::scalar(resolved, "attnScale"));
             options.dropoutProbability
                 = static_cast<float>(detail::scalar(resolved, "dropoutProbability"));
             options.leftBound = detail::integer(resolved, "leftBound", -1);
             options.rightBound = detail::integer(resolved, "rightBound", -1);
             options.diagonalAlignment = *alignment;

             auto qTensor = detail::tensorFrom(1, "q", *q, *qs, *type);
             auto kTensor = detail::tensorFrom(2, "k", *k, *ks, *type);
             auto vTensor = detail::tensorFrom(3, "v", *v, *vs, *type);
             // O takes `oDataType` when declared (an fp8 forward writes bf16), else the inputs'.
             const auto oType = detail::dtype(resolved, "oDataType");
             if(resolved.find("oDataType") != nullptr && !oType.has_value())
             {
                 return {{}, "sdpaForward: oDataType is not a dtype name"};
             }
             auto oTensor = detail::tensorFrom(4, "o", *o, *os, oType.value_or(*type));
             auto stats = options.generateStats ? detail::tensorRole(resolved, 5, "stats", *type)
                                                : std::nullopt;

             const auto form = detail::enumName(resolved, "form");
             builders::SdpaForwardOperands operands;
             std::string error;
             if(form == "ragged")
             {
                 std::vector<builders::TensorSpec*> querySide{&qTensor, &oTensor};
                 if(stats.has_value())
                 {
                     querySide.push_back(&*stats);
                 }
                 error = detail::applySdpaRaggedOffsets(
                     resolved, "sdpaForward", form, querySide, {&kTensor, &vTensor}, operands);
             }
             else if(form == "paged")
             {
                 error = detail::applySdpaPagedKv(
                     resolved, "sdpaForward", form, kTensor, vTensor, options, operands);
             }
             else
             {
                 error = detail::applySdpaCommonForm(
                     resolved, "sdpaForward", form, options, operands);
             }
             if(error.empty() && detail::isFp8Operand(*type))
             {
                 error = detail::applySdpaFp8Descales(resolved, "sdpaForward", operands);
             }
             if(!error.empty())
             {
                 return {{}, error};
             }
             return {builders::sdpaForward(qTensor,
                                           kTensor,
                                           vTensor,
                                           oTensor,
                                           options,
                                           detail::graphTypesFrom(resolved, *type),
                                           stats,
                                           operands),
                     ""};
         }},

        {"convolutionBackwardData",
         [](const ArgumentResolution& resolved) -> BuildResult {
             const auto* dy = detail::dims(resolved, "dyDims");
             const auto* dys = detail::dims(resolved, "dyStrides");
             const auto* w = detail::dims(resolved, "wDims");
             const auto* ws = detail::dims(resolved, "wStrides");
             const auto* dx = detail::dims(resolved, "dxDims");
             const auto* dxs = detail::dims(resolved, "dxStrides");
             const auto type = detail::dtype(resolved, "dataType");
             if(dy == nullptr || dys == nullptr || w == nullptr || ws == nullptr || dx == nullptr
                || dxs == nullptr || !type.has_value())
             {
                 return {{},
                         "convolutionBackwardData needs dyDims/dyStrides, wDims/wStrides, "
                         "dxDims/dxStrides, dataType"};
             }
             std::string error;
             const auto geometry = detail::convGeometry(resolved, "convolutionBackwardData", error);
             if(!geometry.has_value())
             {
                 return {{}, error};
             }
             return {
                 builders::convolutionBackwardData(detail::tensorFrom(1, "dy", *dy, *dys, *type),
                                                   detail::tensorFrom(2, "w", *w, *ws, *type),
                                                   detail::tensorFrom(3, "dx", *dx, *dxs, *type),
                                                   *geometry,
                                                   detail::graphTypesFrom(resolved, *type)),
                 ""};
         }},

        {"convolutionBackwardWeights",
         [](const ArgumentResolution& resolved) -> BuildResult {
             const auto* x = detail::dims(resolved, "xDims");
             const auto* xs = detail::dims(resolved, "xStrides");
             const auto* dy = detail::dims(resolved, "dyDims");
             const auto* dys = detail::dims(resolved, "dyStrides");
             const auto* dw = detail::dims(resolved, "dwDims");
             const auto* dws = detail::dims(resolved, "dwStrides");
             const auto type = detail::dtype(resolved, "dataType");
             if(x == nullptr || xs == nullptr || dy == nullptr || dys == nullptr || dw == nullptr
                || dws == nullptr || !type.has_value())
             {
                 return {{},
                         "convolutionBackwardWeights needs xDims/xStrides, dyDims/dyStrides, "
                         "dwDims/dwStrides, dataType"};
             }
             std::string error;
             const auto geometry
                 = detail::convGeometry(resolved, "convolutionBackwardWeights", error);
             if(!geometry.has_value())
             {
                 return {{}, error};
             }
             return {
                 builders::convolutionBackwardWeights(detail::tensorFrom(1, "x", *x, *xs, *type),
                                                      detail::tensorFrom(2, "dy", *dy, *dys, *type),
                                                      detail::tensorFrom(3, "dw", *dw, *dws, *type),
                                                      *geometry,
                                                      detail::graphTypesFrom(resolved, *type)),
                 ""};
         }},

        {"resampleForward",
         [](const ArgumentResolution& resolved) -> BuildResult {
             const auto* x = detail::dims(resolved, "xDims");
             const auto* xs = detail::dims(resolved, "xStrides");
             const auto* y = detail::dims(resolved, "yDims");
             const auto* ys = detail::dims(resolved, "yStrides");
             const auto* window = detail::dims(resolved, "window");
             const auto* stride = detail::dims(resolved, "poolStrides");
             const auto* pre = detail::dims(resolved, "prePadding");
             const auto* post = detail::dims(resolved, "postPadding");
             const auto type = detail::dtype(resolved, "dataType");
             if(x == nullptr || xs == nullptr || y == nullptr || ys == nullptr || window == nullptr
                || stride == nullptr || pre == nullptr || post == nullptr || !type.has_value())
             {
                 return {{},
                         "resampleForward needs xDims/xStrides, yDims/yStrides, window, "
                         "poolStrides, prePadding, postPadding, dataType"};
             }
             builders::ResampleGeometry geometry{
                 *window,
                 *stride,
                 *pre,
                 *post,
                 hipdnn_flatbuffers_sdk::data_objects::ResampleMode::MAXPOOL,
                 hipdnn_flatbuffers_sdk::data_objects::PaddingMode::ZERO_PAD};
             if(!detail::resolveEnum(resolved,
                                     "resampleMode",
                                     hipdnn_flatbuffers_sdk::data_objects::EnumNamesResampleMode(),
                                     geometry.mode))
             {
                 return {{}, "unknown resample mode"};
             }
             if(!detail::resolveEnum(resolved,
                                     "paddingMode",
                                     hipdnn_flatbuffers_sdk::data_objects::EnumNamesPaddingMode(),
                                     geometry.paddingMode))
             {
                 return {{}, "unknown padding mode"};
             }
             // `index` = "yes" adds max pooling's index output, int32 and shaped like y.
             std::optional<builders::TensorSpec> index;
             if(detail::enumName(resolved, "index") == "yes")
             {
                 index = detail::tensorRole(
                     resolved, 3, "index", hipdnn_flatbuffers_sdk::data_objects::DataType::INT32);
                 if(!index)
                 {
                     return {{}, "resampleForward with an index needs indexDims/Strides"};
                 }
             }
             return {builders::resampleForward(detail::tensorFrom(1, "x", *x, *xs, *type),
                                               detail::tensorFrom(2, "y", *y, *ys, *type),
                                               geometry,
                                               detail::graphTypesFrom(resolved, *type),
                                               index),
                     ""};
         }},

        {"sdpaBackward",
         [](const ArgumentResolution& resolved) -> BuildResult {
             const auto type = detail::dtype(resolved, "dataType");
             if(!type.has_value())
             {
                 return {{}, "sdpaBackward needs dataType"};
             }
             const std::vector<std::string> roles
                 = {"q", "k", "v", "o", "dO", "stats", "dq", "dk", "dv"};
             std::vector<builders::TensorSpec> t;
             for(size_t i = 0; i < roles.size(); ++i)
             {
                 auto one
                     = detail::tensorRole(resolved, static_cast<int64_t>(i) + 1, roles[i], *type);
                 if(!one.has_value())
                 {
                     return {{}, std::string("sdpaBackward needs ") + roles[i] + "Dims/Strides"};
                 }
                 t.push_back(*one);
             }
             builders::SdpaOptions options;
             options.causalMask = detail::flag(resolved, "causalMask");
             options.paddingMask = detail::flag(resolved, "paddingMask");
             options.alibiMask = detail::flag(resolved, "alibiMask");
             options.attnScale = static_cast<float>(detail::scalar(resolved, "attnScale"));
             options.dropoutProbability
                 = static_cast<float>(detail::scalar(resolved, "dropoutProbability"));
             options.leftBound = detail::integer(resolved, "leftBound", -1);
             options.rightBound = detail::integer(resolved, "rightBound", -1);
             const auto alignment = detail::diagonalAlignment(resolved, "diagonalAlignment");
             if(!alignment.has_value())
             {
                 return {{}, "sdpaBackward: diagonalAlignment must be top_left or bottom_right"};
             }
             options.diagonalAlignment = *alignment;

             // t holds q, k, v, o, dO, stats, dq, dk, dv in that order.
             const auto form = detail::enumName(resolved, "form");
             builders::SdpaBackwardOperands operands;
             std::string error;
             if(form == "ragged")
             {
                 // cuDNN's THD backward: the offsets locate each sequence and the lengths
                 // bound it, so the lengths and the padding mask come with the offsets (the
                 // forward's compact THD form has neither). A ragged backward without them is
                 // one no engine serves: FlyDSL's matcher declines it (checkVarlen).
                 error
                     = detail::applySdpaLengths(resolved, "sdpaBackward", form, options, operands);
                 if(error.empty())
                 {
                     error = detail::applySdpaRaggedOffsets(resolved,
                                                            "sdpaBackward",
                                                            form,
                                                            {t.data(), &t[3], &t[4], &t[5], &t[6]},
                                                            {&t[1], &t[2], &t[7], &t[8]},
                                                            operands);
                 }
             }
             else
             {
                 error = detail::applySdpaBackwardForm(
                     resolved, "sdpaBackward", form, options, operands);
             }
             if(!error.empty())
             {
                 return {{}, error};
             }
             return {builders::sdpaBackward(t[0],
                                            t[1],
                                            t[2],
                                            t[3],
                                            t[4],
                                            t[5],
                                            t[6],
                                            t[7],
                                            t[8],
                                            options,
                                            detail::graphTypesFrom(resolved, *type),
                                            operands),
                     ""};
         }},

        {"layernormBackward",
         [](const ArgumentResolution& resolved) -> BuildResult {
             const auto type = detail::dtype(resolved, "dataType");
             if(!type.has_value())
             {
                 return {{}, "layernormBackward needs dataType"};
             }
             const std::vector<std::string> roles = {"dy", "x", "scale", "dx", "dscale", "dbias"};
             std::vector<builders::TensorSpec> t;
             for(size_t i = 0; i < roles.size(); ++i)
             {
                 auto one
                     = detail::tensorRole(resolved, static_cast<int64_t>(i) + 1, roles[i], *type);
                 if(!one.has_value())
                 {
                     return {{},
                             std::string("layernormBackward needs ") + roles[i] + "Dims/Strides"};
                 }
                 t.push_back(*one);
             }
             std::string error;
             const auto saved = detail::savedStats(
                 resolved, static_cast<int64_t>(roles.size()) + 1, *type, error);
             if(!error.empty())
             {
                 return {{}, "layernormBackward: " + error};
             }
             return {builders::layernormBackward(
                         t[0],
                         t[1],
                         t[2],
                         t[3],
                         t[4],
                         t[5],
                         detail::paddedNormalizedDimCount(
                             resolved,
                             detail::dims(resolved, "xDims")->size(),
                             detail::integer(resolved, "normalizedDimCount", 1)),
                         detail::graphTypesFrom(resolved, *type),
                         saved),
                     ""};
         }},

        {"rmsNormBackward",
         [](const ArgumentResolution& resolved) -> BuildResult {
             const auto type = detail::dtype(resolved, "dataType");
             if(!type.has_value())
             {
                 return {{}, "rmsNormBackward needs dataType"};
             }
             const std::vector<std::string> roles = {"dy", "x", "scale", "invRms", "dx", "dscale"};
             std::vector<builders::TensorSpec> t;
             for(size_t i = 0; i < roles.size(); ++i)
             {
                 auto one
                     = detail::tensorRole(resolved, static_cast<int64_t>(i) + 1, roles[i], *type);
                 if(!one.has_value())
                 {
                     return {{}, std::string("rmsNormBackward needs ") + roles[i] + "Dims/Strides"};
                 }
                 t.push_back(*one);
             }
             return {
                 builders::rmsNormBackward(
                     t[0], t[1], t[2], t[3], t[4], t[5], detail::graphTypesFrom(resolved, *type)),
                 ""};
         }},

        {"batchnormForwardTraining",
         [](const ArgumentResolution& resolved) -> BuildResult {
             const auto type = detail::dtype(resolved, "dataType");
             if(!type.has_value())
             {
                 return {{}, "batchnormForwardTraining needs dataType"};
             }
             const std::vector<std::string> roles
                 = {"x", "scale", "bias", "epsilon", "y", "mean", "invVariance"};
             std::vector<builders::TensorSpec> t;
             for(size_t i = 0; i < roles.size(); ++i)
             {
                 auto one = detail::batchnormRole(
                     resolved, static_cast<int64_t>(i) + 1, roles[i], *type);
                 if(!one.has_value())
                 {
                     return {{},
                             std::string("batchnormForwardTraining needs ") + roles[i]
                                 + "Dims/Strides"};
                 }
                 t.push_back(*one);
             }
             std::string error;
             builders::PointwiseScalars scalars;
             const auto activation = detail::fusedActivation(resolved, scalars, error);
             if(!error.empty())
             {
                 return {{}, error};
             }
             // Running statistics, when declared: four per-channel stats tensors and a
             // pass-by-value momentum.
             std::optional<builders::BatchnormRunningStats> running;
             if(detail::enumName(resolved, "runningStats") == "yes")
             {
                 const auto stat = [&](int64_t uid, const char* role) {
                     return detail::batchnormRole(resolved, uid, role, *type);
                 };
                 const auto pm = stat(8, "prevRunningMean");
                 const auto pv = stat(9, "prevRunningVariance");
                 const auto nm = stat(11, "nextRunningMean");
                 const auto nv = stat(12, "nextRunningVariance");
                 if(!pm || !pv || !nm || !nv)
                 {
                     return {{},
                             "batchnormForwardTraining with running statistics needs "
                             "prev/nextRunningMean and prev/nextRunningVariance Dims/Strides"};
                 }
                 auto momentum = detail::normEpsilon(10);
                 momentum.name = "momentum";
                 momentum.scalarValue = 0.1F;
                 running = builders::BatchnormRunningStats{*pm, *pv, momentum, *nm, *nv};
             }
             return {builders::batchnormForwardTraining(t[0],
                                                        t[1],
                                                        t[2],
                                                        t[3],
                                                        t[4],
                                                        t[5],
                                                        t[6],
                                                        detail::graphTypesFrom(resolved, *type),
                                                        running,
                                                        activation,
                                                        scalars),
                     ""};
         }},

        {"batchnormInference",
         [](const ArgumentResolution& resolved) -> BuildResult {
             const auto type = detail::dtype(resolved, "dataType");
             if(!type.has_value())
             {
                 return {{}, "batchnormInference needs dataType"};
             }
             const std::vector<std::string> roles
                 = {"x", "mean", "invVariance", "scale", "bias", "y"};
             std::vector<builders::TensorSpec> t;
             for(size_t i = 0; i < roles.size(); ++i)
             {
                 auto one = detail::batchnormRole(
                     resolved, static_cast<int64_t>(i) + 1, roles[i], *type);
                 if(!one.has_value())
                 {
                     return {{},
                             std::string("batchnormInference needs ") + roles[i] + "Dims/Strides"};
                 }
                 t.push_back(*one);
             }
             std::string error;
             builders::PointwiseScalars scalars;
             const auto activation = detail::fusedActivation(resolved, scalars, error);
             if(!error.empty())
             {
                 return {{}, error};
             }
             return {builders::batchnormInference(t[0],
                                                  t[1],
                                                  t[2],
                                                  t[3],
                                                  t[4],
                                                  t[5],
                                                  detail::graphTypesFrom(resolved, *type),
                                                  activation,
                                                  scalars),
                     ""};
         }},

        {"batchnormInferenceActivationBackward",
         [](const ArgumentResolution& resolved) -> BuildResult {
             const auto type = detail::dtype(resolved, "dataType");
             if(!type.has_value())
             {
                 return {{}, "batchnormInferenceActivationBackward needs dataType"};
             }
             const std::vector<std::string> roles
                 = {"x", "mean", "invVariance", "scale", "bias", "dy", "dx", "dscale", "dbias"};
             std::vector<builders::TensorSpec> t;
             for(size_t i = 0; i < roles.size(); ++i)
             {
                 auto one = detail::batchnormRole(
                     resolved, static_cast<int64_t>(i) + 1, roles[i], *type);
                 if(!one.has_value())
                 {
                     return {{},
                             "batchnormInferenceActivationBackward needs " + roles[i]
                                 + "Dims/Strides"};
                 }
                 t.push_back(*one);
             }
             auto mode = hipdnn_flatbuffers_sdk::data_objects::PointwiseMode::RELU_BWD;
             builders::PointwiseScalars unused;
             std::string error;
             if(!detail::pointwiseModeAndScalars(
                    resolved, mode, unused, error, "batchnormInferenceActivationBackward"))
             {
                 return {{}, error};
             }
             return {builders::batchnormInferenceActivationBackward(
                         t[0],
                         t[1],
                         t[2],
                         t[3],
                         t[4],
                         t[5],
                         t[6],
                         t[7],
                         t[8],
                         mode,
                         detail::graphTypesFrom(resolved, *type)),
                     ""};
         }},

        {"batchnormBackward",
         [](const ArgumentResolution& resolved) -> BuildResult {
             const auto type = detail::dtype(resolved, "dataType");
             if(!type.has_value())
             {
                 return {{}, "batchnormBackward needs dataType"};
             }
             const std::vector<std::string> roles = {"dy", "x", "scale", "dx", "dscale", "dbias"};
             std::vector<builders::TensorSpec> t;
             for(size_t i = 0; i < roles.size(); ++i)
             {
                 auto one = detail::batchnormRole(
                     resolved, static_cast<int64_t>(i) + 1, roles[i], *type);
                 if(!one.has_value())
                 {
                     return {{},
                             std::string("batchnormBackward needs ") + roles[i] + "Dims/Strides"};
                 }
                 t.push_back(*one);
             }
             std::string error;
             const auto saved
                 = detail::savedStats(resolved,
                                      static_cast<int64_t>(roles.size()) + 1,
                                      detail::dtype(resolved, "statsDataType").value_or(*type),
                                      error);
             if(!error.empty())
             {
                 return {{}, "batchnormBackward: " + error};
             }
             return {builders::batchnormBackward(t[0],
                                                 t[1],
                                                 t[2],
                                                 t[3],
                                                 t[4],
                                                 t[5],
                                                 detail::graphTypesFrom(resolved, *type),
                                                 saved),
                     ""};
         }},

        {"resampleBackward",
         [](const ArgumentResolution& resolved) -> BuildResult {
             const auto type = detail::dtype(resolved, "dataType");
             const auto* window = detail::dims(resolved, "window");
             const auto* stride = detail::dims(resolved, "poolStrides");
             const auto* pre = detail::dims(resolved, "prePadding");
             const auto* post = detail::dims(resolved, "postPadding");
             if(!type.has_value() || window == nullptr || stride == nullptr || pre == nullptr
                || post == nullptr)
             {
                 return {{},
                         "resampleBackward needs window, poolStrides, prePadding, "
                         "postPadding, dataType"};
             }
             const auto dy = detail::tensorRole(resolved, 1, "dy", *type);
             const auto dx = detail::tensorRole(resolved, 2, "dx", *type);
             if(!dy.has_value() || !dx.has_value())
             {
                 return {{}, "resampleBackward needs dyDims/dyStrides and dxDims/dxStrides"};
             }
             builders::ResampleGeometry geometry{
                 *window,
                 *stride,
                 *pre,
                 *post,
                 hipdnn_flatbuffers_sdk::data_objects::ResampleMode::MAXPOOL,
                 hipdnn_flatbuffers_sdk::data_objects::PaddingMode::ZERO_PAD};
             if(!detail::resolveEnum(resolved,
                                     "resampleMode",
                                     hipdnn_flatbuffers_sdk::data_objects::EnumNamesResampleMode(),
                                     geometry.mode)
                || !detail::resolveEnum(
                    resolved,
                    "paddingMode",
                    hipdnn_flatbuffers_sdk::data_objects::EnumNamesPaddingMode(),
                    geometry.paddingMode))
             {
                 return {{}, "unknown resample or padding mode"};
             }
             std::optional<builders::TensorSpec> index;
             if(detail::enumName(resolved, "index") == "yes")
             {
                 index = detail::tensorRole(
                     resolved, 3, "index", hipdnn_flatbuffers_sdk::data_objects::DataType::INT32);
                 if(!index)
                 {
                     return {{}, "resampleBackward with an index needs indexDims/Strides"};
                 }
             }
             return {builders::resampleBackward(
                         *dy, *dx, geometry, detail::graphTypesFrom(resolved, *type), index),
                     ""};
         }},

        {"blockScaleQuantize",
         [](const ArgumentResolution& resolved) -> BuildResult {
             const auto type = detail::dtype(resolved, "dataType");
             const auto scaleType = detail::dtype(resolved, "scaleDataType");
             if(!type.has_value())
             {
                 return {{}, "blockScaleQuantize needs dataType"};
             }
             const auto x = detail::tensorRole(resolved, 1, "x", *type);
             const auto y = detail::tensorRole(resolved, 2, "y", *type);
             // Scale has its own dtype: quantization exists to make it differ from the data's.
             const auto scale = detail::tensorRole(resolved, 3, "scale", scaleType.value_or(*type));
             if(!x.has_value() || !y.has_value() || !scale.has_value())
             {
                 return {{},
                         "blockScaleQuantize needs xDims/xStrides, yDims/yStrides, "
                         "scaleDims/scaleStrides"};
             }
             return {builders::blockScaleQuantize(
                         *x,
                         *y,
                         *scale,
                         static_cast<int32_t>(detail::integer(resolved, "blockSize", 32)),
                         detail::flag(resolved, "transpose"),
                         detail::graphTypesFrom(resolved, *type)),
                     ""};
         }},

        {"moeGroupedMatmul",
         [](const ArgumentResolution& resolved) -> BuildResult {
             const auto type = detail::dtype(resolved, "dataType");
             const auto offsetType = detail::dtype(resolved, "offsetDataType");
             if(!type.has_value())
             {
                 return {{}, "moeGroupedMatmul needs dataType"};
             }
             const auto token = detail::tensorRole(resolved, 1, "token", *type);
             const auto weight = detail::tensorRole(resolved, 2, "weight", *type);
             // Offsets are indices, typed independently of the GEMM's element type.
             const auto offset = detail::tensorRole(
                 resolved,
                 3,
                 "firstTokenOffset",
                 offsetType.value_or(hipdnn_flatbuffers_sdk::data_objects::DataType::INT32));
             const auto output = detail::tensorRole(resolved, 4, "output", *type);
             if(!token.has_value() || !weight.has_value() || !offset.has_value()
                || !output.has_value())
             {
                 return {{},
                         "moeGroupedMatmul needs token, weight, firstTokenOffset and output "
                         "Dims/Strides"};
             }
             auto mode = hipdnn_flatbuffers_sdk::data_objects::MoeGroupedMatmulMode::NONE;
             if(!detail::resolveEnum(
                    resolved,
                    "moeMode",
                    hipdnn_flatbuffers_sdk::data_objects::EnumNamesMoeGroupedMatmulMode(),
                    mode))
             {
                 return {{}, "unknown MoE grouped matmul mode"};
             }
             if(mode != hipdnn_flatbuffers_sdk::data_objects::MoeGroupedMatmulMode::NONE)
             {
                 // GATHER reads token_index and SCATTER token_index and token_ks, tensors
                 // this builder declares no shape for; the graph would not deserialize.
                 return {
                     {},
                     std::string("moeGroupedMatmul builds mode NONE only, not ")
                         + hipdnn_flatbuffers_sdk::data_objects::EnumNameMoeGroupedMatmulMode(mode)
                         + ": that mode needs routing index tensors this builder does not "
                           "declare"};
             }
             return {builders::moeGroupedMatmul(
                         *token,
                         *weight,
                         *offset,
                         *output,
                         mode,
                         static_cast<int32_t>(detail::integer(resolved, "topK", 1)),
                         detail::graphTypesFrom(resolved, *type)),
                     ""};
         }},

        {"moeGroupedMatmulBackward",
         [](const ArgumentResolution& resolved) -> BuildResult {
             const auto type = detail::dtype(resolved, "dataType");
             const auto offsetType = detail::dtype(resolved, "offsetDataType");
             if(!type.has_value())
             {
                 return {{}, "moeGroupedMatmulBackward needs dataType"};
             }
             const auto dOutput = detail::tensorRole(resolved, 1, "dOutput", *type);
             const auto token = detail::tensorRole(resolved, 2, "token", *type);
             const auto offset = detail::tensorRole(
                 resolved,
                 3,
                 "firstTokenOffset",
                 offsetType.value_or(hipdnn_flatbuffers_sdk::data_objects::DataType::INT32));
             const auto dWeight = detail::tensorRole(resolved, 4, "dWeight", *type);
             if(!dOutput.has_value() || !token.has_value() || !offset.has_value()
                || !dWeight.has_value())
             {
                 return {{},
                         "moeGroupedMatmulBackward needs dOutput, token, firstTokenOffset "
                         "and dWeight Dims/Strides"};
             }
             return {
                 builders::moeGroupedMatmulBackward(
                     *dOutput, *token, *offset, *dWeight, detail::graphTypesFrom(resolved, *type)),
                 ""};
         }},

        {"matmul",
         [](const ArgumentResolution& resolved) -> BuildResult {
             const auto* a = detail::dims(resolved, "aDims");
             const auto* as = detail::dims(resolved, "aStrides");
             const auto* b = detail::dims(resolved, "bDims");
             const auto* bs = detail::dims(resolved, "bStrides");
             const auto* c = detail::dims(resolved, "cDims");
             const auto* cs = detail::dims(resolved, "cStrides");
             const auto type = detail::dtype(resolved, "dataType");
             if(a == nullptr || as == nullptr || b == nullptr || bs == nullptr || c == nullptr
                || cs == nullptr || !type.has_value())
             {
                 return {{},
                         "matmul needs aDims, aStrides, bDims, bStrides, cDims, cStrides, "
                         "dataType"};
             }
             return {builders::matmul(detail::tensorFrom(1, "a", *a, *as, *type),
                                      detail::tensorFrom(2, "b", *b, *bs, *type),
                                      detail::tensorFrom(3, "c", *c, *cs, *type),
                                      detail::graphTypesFrom(resolved, *type)),
                     ""};
         }},

        {"matmulEpilogue",
         [](const ArgumentResolution& resolved) -> BuildResult {
             const auto type = detail::dtype(resolved, "dataType");
             if(!type.has_value())
             {
                 return {{}, "matmulEpilogue needs dataType"};
             }
             const auto a = detail::tensorRole(resolved, 1, "a", *type);
             const auto b = detail::tensorRole(resolved, 2, "b", *type);
             const auto c = detail::tensorRole(resolved, 3, "c", *type);
             if(!a || !b || !c)
             {
                 return {{}, "matmulEpilogue needs a, b, c Dims/Strides"};
             }
             // `epilogue` names what follows the matmul: bias, activation, or bias_activation.
             const auto epilogue = detail::enumName(resolved, "epilogue");
             std::optional<builders::TensorSpec> bias;
             std::optional<hipdnn_flatbuffers_sdk::data_objects::PointwiseMode> activation;
             builders::PointwiseScalars scalars;
             if(epilogue != "activation")
             {
                 bias = detail::tensorRole(resolved, 4, "bias", *type);
                 if(!bias)
                 {
                     return {{}, "matmulEpilogue with a bias needs biasDims/Strides"};
                 }
             }
             if(epilogue != "bias")
             {
                 auto mode = hipdnn_flatbuffers_sdk::data_objects::PointwiseMode::RELU_FWD;
                 std::string error;
                 if(!detail::pointwiseModeAndScalars(resolved, mode, scalars, error))
                 {
                     return {{}, error};
                 }
                 activation = mode;
             }
             return {builders::matmulEpilogue(*a,
                                              *b,
                                              bias,
                                              activation,
                                              *c,
                                              detail::graphTypesFrom(resolved, *type),
                                              scalars),
                     ""};
         }},

        {"blockScaledMatmul",
         [](const ArgumentResolution& resolved) -> BuildResult {
             // The operands carry the declared MX dtype, the scales `scaleDataType`, and the
             // result `outputDataType`; each is a separate declared fact.
             const auto type = detail::dtype(resolved, "dataType");
             const auto scaleType = detail::dtype(resolved, "scaleDataType");
             const auto outType = detail::dtype(resolved, "outputDataType");
             const auto block = detail::integer(resolved, "blockSize", 0);
             if(!type.has_value() || !scaleType.has_value() || !outType.has_value() || block <= 0)
             {
                 return {{},
                         "blockScaledMatmul needs dataType, scaleDataType, outputDataType, "
                         "blockSize"};
             }
             const auto a = detail::tensorRole(resolved, 1, "a", *type);
             const auto aScale = detail::tensorRole(resolved, 2, "aScale", *scaleType);
             const auto b = detail::tensorRole(resolved, 3, "b", *type);
             const auto bScale = detail::tensorRole(resolved, 4, "bScale", *scaleType);
             const auto c = detail::tensorRole(resolved, 5, "c", *outType);
             if(!a || !aScale || !b || !bScale || !c)
             {
                 return {{}, "blockScaledMatmul needs a, aScale, b, bScale, c Dims/Strides"};
             }
             return {builders::blockScaledMatmul(*a,
                                                 *aScale,
                                                 *b,
                                                 *bScale,
                                                 *c,
                                                 static_cast<int32_t>(block),
                                                 detail::graphTypesFrom(resolved, *type)),
                     ""};
         }},

        {"pointwiseBinary",
         [](const ArgumentResolution& resolved) -> BuildResult {
             const auto* d = detail::dims(resolved, "dims");
             const auto* st = detail::dims(resolved, "strides");
             const auto type = detail::dtype(resolved, "dataType");
             if(d == nullptr || st == nullptr || !type.has_value())
             {
                 return {{}, "pointwiseBinary needs dims, strides, mode, dataType"};
             }
             auto mode = hipdnn_flatbuffers_sdk::data_objects::PointwiseMode::ADD;
             builders::PointwiseScalars scalars;
             std::string error;
             if(!detail::pointwiseModeAndScalars(resolved, mode, scalars, error, "pointwiseBinary"))
             {
                 return {{}, error};
             }
             return {builders::pointwiseBinary(detail::tensorFrom(1, "in_0", *d, *st, *type),
                                               detail::tensorFrom(2, "in_1", *d, *st, *type),
                                               detail::tensorFrom(3, "out_0", *d, *st, *type),
                                               mode,
                                               scalars,
                                               detail::graphTypesFrom(resolved, *type)),
                     ""};
         }},

        {"pointwiseUnary",
         [](const ArgumentResolution& resolved) -> BuildResult {
             const auto* d = detail::dims(resolved, "dims");
             const auto* st = detail::dims(resolved, "strides");
             const auto type = detail::dtype(resolved, "dataType");
             if(d == nullptr || st == nullptr || !type.has_value())
             {
                 return {{}, "pointwiseUnary needs dims, strides, mode, dataType"};
             }
             auto mode = hipdnn_flatbuffers_sdk::data_objects::PointwiseMode::IDENTITY;
             builders::PointwiseScalars scalars;
             std::string error;
             if(!detail::pointwiseModeAndScalars(resolved, mode, scalars, error))
             {
                 return {{}, error};
             }
             return {builders::pointwiseUnary(detail::tensorFrom(1, "in_0", *d, *st, *type),
                                              detail::tensorFrom(2, "out_0", *d, *st, *type),
                                              mode,
                                              scalars,
                                              detail::graphTypesFrom(resolved, *type)),
                     ""};
         }},

        {"layernormForward",
         [](const ArgumentResolution& resolved) -> BuildResult {
             const auto* d = detail::dims(resolved, "dims");
             const auto* st = detail::dims(resolved, "strides");
             const auto type = detail::dtype(resolved, "dataType");
             if(d == nullptr || st == nullptr || !type.has_value())
             {
                 return {{}, "layernormForward needs dims, strides, dataType"};
             }
             const auto phase = detail::normPhase(resolved);
             if(!phase.has_value())
             {
                 return {{}, "layernormForward phase must be inference or training"};
             }
             // Scale and bias: x's rank, 1 except the normalized trailing dim (normAffineDims).
             const auto x = detail::padToDeclaredRank(resolved, *d);
             const auto xStrides
                 = x.size() == d->size() ? *st : hipdnn_data_sdk::utilities::generateStrides(x);
             const auto affine = detail::padToDeclaredRank(resolved, detail::normAffineDims(*d));
             // A training forward writes the mean and inverse variance its backward reads.
             std::optional<builders::NormSavedStats> stats;
             if(*phase == hipdnn_flatbuffers_sdk::data_objects::NormFwdPhase::TRAINING)
             {
                 stats
                     = builders::NormSavedStats{detail::normStatsFor(6, "mean", x, affine),
                                                detail::normStatsFor(7, "invVariance", x, affine)};
             }
             return {builders::layernormForward(
                         detail::tensorFrom(1, "x", x, xStrides, *type),
                         detail::tensorFrom(2,
                                            "scale",
                                            affine,
                                            hipdnn_data_sdk::utilities::generateStrides(affine),
                                            *type),
                         detail::tensorFrom(3,
                                            "bias",
                                            affine,
                                            hipdnn_data_sdk::utilities::generateStrides(affine),
                                            *type),
                         detail::normEpsilon(4),
                         detail::tensorFrom(5, "y", x, xStrides, *type),
                         detail::paddedNormalizedDimCount(resolved, d->size(), 1),
                         *phase,
                         detail::graphTypesFrom(resolved, *type),
                         stats),
                     ""};
         }},

        {"rmsNormForward",
         [](const ArgumentResolution& resolved) -> BuildResult {
             const auto* d = detail::dims(resolved, "dims");
             const auto* st = detail::dims(resolved, "strides");
             const auto type = detail::dtype(resolved, "dataType");
             if(d == nullptr || st == nullptr || !type.has_value())
             {
                 return {{}, "rmsNormForward needs dims, strides, dataType"};
             }
             const auto phase = detail::normPhase(resolved);
             if(!phase.has_value())
             {
                 return {{}, "rmsNormForward phase must be inference or training"};
             }
             const auto x = detail::padToDeclaredRank(resolved, *d);
             const auto xStrides
                 = x.size() == d->size() ? *st : hipdnn_data_sdk::utilities::generateStrides(x);
             const auto affine = detail::padToDeclaredRank(resolved, detail::normAffineDims(*d));
             // A training forward writes the inverse RMS its backward reads.
             std::optional<builders::TensorSpec> invRms;
             if(*phase == hipdnn_flatbuffers_sdk::data_objects::NormFwdPhase::TRAINING)
             {
                 invRms = detail::normStatsFor(5, "invRms", x, affine);
             }
             return {builders::rmsNormForward(
                         detail::tensorFrom(1, "x", x, xStrides, *type),
                         detail::tensorFrom(2,
                                            "scale",
                                            affine,
                                            hipdnn_data_sdk::utilities::generateStrides(affine),
                                            *type),
                         detail::normEpsilon(3),
                         detail::tensorFrom(4, "y", x, xStrides, *type),
                         *phase,
                         detail::graphTypesFrom(resolved, *type),
                         invRms),
                     ""};
         }},

        {"reduction",
         [](const ArgumentResolution& resolved) -> BuildResult {
             const auto* in = detail::dims(resolved, "inDims");
             const auto* ins = detail::dims(resolved, "inStrides");
             const auto* out = detail::dims(resolved, "outDims");
             const auto* outs = detail::dims(resolved, "outStrides");
             const auto type = detail::dtype(resolved, "dataType");
             if(in == nullptr || ins == nullptr || out == nullptr || outs == nullptr
                || !type.has_value())
             {
                 return {{},
                         "reduction needs inDims, inStrides, outDims, outStrides, mode, "
                         "dataType"};
             }
             auto mode = hipdnn_flatbuffers_sdk::data_objects::ReductionMode::ADD;
             const auto declared = detail::enumName(resolved, "mode");
             if(!declared.empty())
             {
                 const auto* names = hipdnn_flatbuffers_sdk::data_objects::EnumNamesReductionMode();
                 bool matched = false;
                 for(size_t i = 0; names[i] != nullptr; ++i)
                 {
                     if(declared == names[i])
                     {
                         mode = static_cast<hipdnn_flatbuffers_sdk::data_objects::ReductionMode>(i);
                         matched = true;
                     }
                 }
                 if(!matched)
                 {
                     return {{}, "unknown reduction mode '" + declared + "'"};
                 }
             }
             return {builders::reduction(detail::tensorFrom(1, "in", *in, *ins, *type),
                                         detail::tensorFrom(2, "out", *out, *outs, *type),
                                         mode,
                                         /*deterministic=*/false,
                                         detail::graphTypesFrom(resolved, *type)),
                     ""};
         }},
    };
    return s_registry;
}

/// @brief Builds the graph @p metadata describes for @p point: resolves the declared
/// arguments, then calls the named builder. Either failure is reported in the error.
inline BuildResult buildGraphFor(const OperationMetadata& metadata, const ProblemPoint& point)
{
    const auto& registry = builderRegistry();
    const auto adapter = registry.find(metadata.graphBuilder.function);
    if(adapter == registry.end())
    {
        // §4.4 check 5: the metadata names a builder nobody registered.
        return {{}, "no builder registered for '" + metadata.graphBuilder.function + "'"};
    }

    const auto resolved = resolveArguments(metadata.graphBuilder, point);
    if(!resolved.ok())
    {
        return {{}, resolved.error};
    }
    return adapter->second(resolved);
}

/// Builder names this generator can call, for reporting what a metadata file may name.
inline std::vector<std::string> registeredBuilders()
{
    std::vector<std::string> names;
    for(const auto& entry : builderRegistry())
    {
        names.push_back(entry.first);
    }
    return names;
}

} // namespace hipdnn_corpus_gen
