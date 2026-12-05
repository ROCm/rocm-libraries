// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

#include <hipdnn_flatbuffers_sdk/data_objects/sdpa_attributes_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/tensor_attributes_generated.h>
#include <hipdnn_flatbuffers_sdk/utilities/FlatbufferUtils.hpp>
#include <hipdnn_plugin_sdk/PluginDeviceBuffers.hpp>
#include <hipdnn_plugin_sdk/PluginException.hpp>
#include <hipdnn_plugin_sdk/RuntimePassByValue.hpp>
#include <hipdnn_plugin_sdk/ingestor/Descriptors.hpp>
#include <hipdnn_plugin_sdk/ingestor/KernelDefinition.hpp>
#include <hipdnn_plugin_sdk/ingestor/MatchContext.hpp>

#include "engines/kernel_ingestor_engine/packs/SdpaGraphMatch.hpp"

/**
 * @file AttentionDropout.hpp
 * @brief The dropout a graph asks of rocKE's dense and unified attention kernels, and
 *        whether they serve it (SdpaSemanticsRegister SEM-015).
 *
 * The kernels take one of two forms, fixed per kernel by its `dropout` or `dropout_mask`
 * spec field: a mask they draw themselves from a probability, a seed and an offset
 * (AOTriton 0.14.1's layout, the one FlyDSL's forward and backward draw, so a rocKE forward
 * pairs with a FlyDSL backward), or a mask the graph supplies with its scale. These rules
 * restate rocKE's SDPA binder (`rocke/library/dispatch/sdpa/bind_shared.py`), so a graph is
 * served here exactly when rocKE serves it from Python. The rng_dump output is
 * AttentionDropoutDump.hpp's.
 */
namespace hip_kernel_provider::kernel_ingestor_engine::attention_dropout
{

namespace data_objects = hipdnn_flatbuffers_sdk::data_objects;

/// The uid a dropout field holds when the graph has no such tensor.
inline constexpr int64_t NO_DROPOUT_TENSOR = -1;

/// The uid a dropout dump token holds when the graph names no dump (AttentionDropoutDump.hpp).
inline constexpr int64_t NO_DROPOUT_DUMP = -1;

/// Which dropout kernels a graph needs. The values are bound in tokens and saved in plans.
enum class DropoutForm : int64_t
{
    NONE = 0,
    /// The kernels draw the mask from the probability, seed and offset.
    PHILOX = 1,
    /// The kernels multiply P by the graph's mask and its scale.
    MASK = 2,
};

/// What a served graph's dropout fields bind.
struct AttentionDropout
{
    DropoutForm form = DropoutForm::NONE;
    /// The drop probability, in (0, 1) for PHILOX, 0 otherwise.
    float probability = 0.0F;
    /// PHILOX: the seed and offset tensors, each on the device or given by value.
    int64_t seed = NO_DROPOUT_TENSOR;
    int64_t offset = NO_DROPOUT_TENSOR;
    /// MASK: the mask and its one-element scale (on the device or given by value).
    int64_t mask = NO_DROPOUT_TENSOR;
    int64_t scale = NO_DROPOUT_TENSOR;
};

/// The tokens a graph match binds for dropout, spelled per engine.
struct DropoutTokenNames
{
    /// The DropoutForm, bound for every graph of an engine that serves dropout. Empty for an
    /// engine that declines dropout, which binds none of these.
    std::string_view form;
    /// PHILOX: the probability's f32 bits and the seed and offset uids.
    std::string_view probabilityBits;
    std::string_view seed;
    std::string_view offset;
    /// MASK: the mask and scale uids.
    std::string_view mask;
    std::string_view scale;
    /// The rng_dump's uid, or NO_DROPOUT_DUMP.
    std::string_view dump;
};

/// Binds @p dropout and the graph's rng_dump under @p names: the form always, the other
/// values only for the form that reads them.
inline void bindDropoutTokens(hipdnn_plugin_sdk::ingestor::BoundTokens& bound,
                              const DropoutTokenNames& names,
                              const AttentionDropout& dropout,
                              const data_objects::SdpaAttributes& attributes)
{
    bound[std::string(names.form)] = static_cast<int64_t>(dropout.form);
    if(dropout.form == DropoutForm::PHILOX)
    {
        int32_t probabilityBits = 0;
        static_assert(sizeof(probabilityBits) == sizeof(dropout.probability),
                      "float must be 32-bit to round-trip");
        std::memcpy(&probabilityBits, &dropout.probability, sizeof(dropout.probability));
        bound[std::string(names.probabilityBits)] = static_cast<int64_t>(probabilityBits);
        bound[std::string(names.seed)] = dropout.seed;
        bound[std::string(names.offset)] = dropout.offset;
    }
    else if(dropout.form == DropoutForm::MASK)
    {
        bound[std::string(names.mask)] = dropout.mask;
        bound[std::string(names.scale)] = dropout.scale;
    }
    bound[std::string(names.dump)] = attributes.rng_dump_tensor_uid().value_or(NO_DROPOUT_DUMP);
}

/**
 * @brief Re-reads what bindDropoutTokens bound: the dropout and the rng_dump's uid.
 *
 * @p read is the engine's reader of one bound integer, which throws in the engine's words
 * when the token is missing. A form token naming no DropoutForm throws under
 * @p dispatchLabel.
 */
template <typename ReadToken>
std::pair<AttentionDropout, int64_t> readDropoutTokens(const DropoutTokenNames& names,
                                                       const ReadToken& read,
                                                       std::string_view dispatchLabel)
{
    AttentionDropout dropout;
    const int64_t form = read(names.form);
    if(form == static_cast<int64_t>(DropoutForm::PHILOX))
    {
        dropout.form = DropoutForm::PHILOX;
        const auto probabilityBits = static_cast<int32_t>(read(names.probabilityBits));
        std::memcpy(&dropout.probability, &probabilityBits, sizeof(dropout.probability));
        dropout.seed = read(names.seed);
        dropout.offset = read(names.offset);
    }
    else if(form == static_cast<int64_t>(DropoutForm::MASK))
    {
        dropout.form = DropoutForm::MASK;
        dropout.mask = read(names.mask);
        dropout.scale = read(names.scale);
    }
    else if(form != static_cast<int64_t>(DropoutForm::NONE))
    {
        throw hipdnn_plugin_sdk::HipdnnPluginException(
            HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
            std::string(dispatchLabel) + " dispatch reads bound token '" + std::string(names.form)
                + "' = " + std::to_string(form) + ", which names no dropout form");
    }
    return {dropout, read(names.dump)};
}

/// The verdict on a graph's dropout fields: what they bind, or why the kernels cannot take
/// them (each a wrong answer if it were ignored, so the graph declines).
struct DropoutAdmission
{
    AttentionDropout dropout;
    std::string declineReason;

    bool served() const
    {
        return declineReason.empty();
    }
};

/**
 * @brief The kernels' keep threshold for a drop probability @p p: a key is kept iff its
 *        random, read as int32, is greater.
 *
 * `int32(f32(p - 0.5) * 2^32)`, in f32 as AOTriton's and FlyDSL's kernels evaluate it, then
 * truncated toward zero; rocKE's `rocke.numeric.philox_dropout.dropout_threshold` computes
 * the same. hipDNN's `_philox.py` evaluates it in double and differs by up to 2^7, which
 * would break a rocKE forward paired with a FlyDSL backward. Clamped to int32, which no p in
 * [0, 1) leaves.
 */
inline int32_t dropoutThreshold(float p)
{
    const float scaled = (p - 0.5F) * 4294967296.0F;
    if(!(scaled < 2147483648.0F))
    {
        return std::numeric_limits<int32_t>::max();
    }
    if(!(scaled > -2147483648.0F))
    {
        return std::numeric_limits<int32_t>::min();
    }
    return static_cast<int32_t>(scaled);
}

/// The scale the kept probabilities take: `1 / (1 - p)` in double, rounded to the kernel's
/// f32 argument, as rocKE's Python binder passes it.
inline float dropoutScale(float p)
{
    return static_cast<float>(1.0 / (1.0 - static_cast<double>(p)));
}

/// Whether @p tensor is a single element the kernels can read as a scalar: every extent 1,
/// neither virtual nor ragged.
inline bool isOneElement(const data_objects::TensorAttributes& tensor)
{
    if(tensor.dims() == nullptr || tensor.virtual_()
       || tensor.ragged_offset_tensor_uid().has_value())
    {
        return false;
    }
    for(const auto extent : *tensor.dims())
    {
        if(extent != 1)
        {
            return false;
        }
    }
    return true;
}

/// Why a seed or offset cannot be read by the kernels, or empty when it can: one INT64 or
/// INT32 element, by value (widened on the host) or on the device (INT64 only, 8-byte
/// aligned: the kernels read 8 bytes there, and copying an INT32 would cost a launch).
inline std::string philoxTensorProblem(const hipdnn_plugin_sdk::ingestor::MatchContext& context,
                                       int64_t uid,
                                       std::string_view name)
{
    const auto* tensor = sdpa_graph::findTensor(context, uid);
    if(tensor == nullptr)
    {
        return "the " + std::string(name) + " tensor is not in the graph";
    }
    const auto dataType = tensor->data_type();
    if(!isOneElement(*tensor)
       || (dataType != data_objects::DataType::INT64 && dataType != data_objects::DataType::INT32))
    {
        return "the " + std::string(name) + " must be one INT64 or INT32 element";
    }
    if(hipdnn_flatbuffers_sdk::utilities::isPassByValueTensor(tensor))
    {
        return {};
    }
    if(dataType != data_objects::DataType::INT64)
    {
        return "the kernels read a device " + std::string(name)
               + " as int64; a device INT32 one is not supported";
    }
    if(!sdpa_graph::declaresAlignment(*tensor, static_cast<int64_t>(sizeof(int64_t))))
    {
        return "the device " + std::string(name) + " must be 8-byte aligned";
    }
    return {};
}

/// Why the graph's mask and scale cannot be read by the kernels, or empty when they can: a
/// FLOAT mask `[B|1, Hq|1, Sq, Skv]` on the device, 4-byte aligned, with key stride 1 (a
/// lane's consecutive keys are one vector load), and one FLOAT scale by value or on the
/// device.
inline std::string maskProblem(const hipdnn_plugin_sdk::ingestor::MatchContext& context,
                               const data_objects::SdpaAttributes& attributes,
                               const sdpa_graph::SdpaShape& problem)
{
    const auto* mask
        = sdpa_graph::findTensor(context, attributes.dropout_mask_tensor_uid().value());
    if(mask == nullptr || !sdpa_graph::isWellFormedOperand(*mask)
       || mask->ragged_offset_tensor_uid().has_value())
    {
        return "the dropout mask must be a rank-4 device tensor";
    }
    if(mask->data_type() != data_objects::DataType::FLOAT)
    {
        return "the kernels read a FLOAT dropout mask";
    }
    const auto* dims = mask->dims();
    const int64_t batch = dims->Get(sdpa_graph::BATCH_AXIS);
    const int64_t heads = dims->Get(sdpa_graph::HEAD_AXIS);
    if((batch != 1 && batch != problem.batch) || (heads != 1 && heads != problem.numQueryHeads)
       || dims->Get(sdpa_graph::SEQ_AXIS) != problem.seqLenQ || dims->Get(3) != problem.seqLenKv)
    {
        return "the dropout mask must have dims [B|1, H_q|1, Sq, Skv]";
    }
    if(problem.seqLenKv > 1 && mask->strides()->Get(3) != 1)
    {
        return "the kernels read the dropout mask with key stride 1";
    }
    // The kernels form each element's address as an unsigned i64 offset from the base.
    int64_t lastElement = 0;
    for(flatbuffers::uoffset_t axis = 0; axis < sdpa_graph::SDPA_RANK; ++axis)
    {
        const int64_t stride = mask->strides()->Get(axis);
        const auto reach = sdpa_graph::checkedProduct({dims->Get(axis) - 1, stride});
        if((stride < 0 && dims->Get(axis) > 1) || !reach.has_value()
           || __builtin_add_overflow(lastElement, *reach, &lastElement))
        {
            return "the dropout mask's strides must be non-negative and its extent below 2^63 "
                   "bytes";
        }
    }
    if(!sdpa_graph::checkedProduct({lastElement + 1, static_cast<int64_t>(sizeof(float))}))
    {
        return "the dropout mask's strides must be non-negative and its extent below 2^63 bytes";
    }
    if(!sdpa_graph::declaresAlignment(*mask, static_cast<int64_t>(sizeof(float))))
    {
        return "the dropout mask must be 4-byte aligned";
    }
    if(!attributes.dropout_scale_tensor_uid().has_value())
    {
        return "a dropout mask needs its one-element FLOAT dropout scale";
    }
    const auto* scale
        = sdpa_graph::findTensor(context, attributes.dropout_scale_tensor_uid().value());
    if(scale == nullptr || !isOneElement(*scale)
       || scale->data_type() != data_objects::DataType::FLOAT)
    {
        return "the dropout scale must be one FLOAT element";
    }
    if(!hipdnn_flatbuffers_sdk::utilities::isPassByValueTensor(scale)
       && !sdpa_graph::declaresAlignment(*scale, static_cast<int64_t>(sizeof(float))))
    {
        return "the device dropout scale must be 4-byte aligned";
    }
    if(scale->value_type() != data_objects::TensorValue::NONE)
    {
        const auto baked = hipdnn_flatbuffers_sdk::utilities::extractValueFromTensorValue<float>(
            scale, "dropout scale");
        if(!std::isfinite(baked))
        {
            return "the dropout scale must be finite";
        }
    }
    return {};
}

/**
 * @brief What the graph's dropout fields ask of the kernels, or why they cannot serve it.
 *
 * A probability of 0 with no mask, scale or RNG dump is the undropped result: hipDNN's
 * register leaves the seed and offset unread then, so they are not checked. With an RNG dump
 * it declines, as rocKE's Python binder and FlyDSL's forward do. A seed or
 * offset with no probability is a request hipDNN does not define, and a mask with a
 * probability, seed or offset names two forms. @p problem is the graph's declared extents,
 * which the Philox counters use also for ragged and padded graphs.
 */
inline DropoutAdmission admitDropout(const hipdnn_plugin_sdk::ingestor::MatchContext& context,
                                     const data_objects::SdpaAttributes& attributes,
                                     const sdpa_graph::SdpaShape& problem)
{
    DropoutAdmission admission;
    const auto decline = [&admission](std::string reason) {
        admission.declineReason = std::move(reason);
        return admission;
    };
    const bool hasSeed = attributes.seed_tensor_uid().has_value();
    const bool hasOffset = attributes.offset_tensor_uid().has_value();
    const bool hasProbability = attributes.dropout_probability().has_value();
    const float probability = hasProbability ? attributes.dropout_probability().value() : 0.0F;

    if(attributes.dropout_mask_tensor_uid().has_value()
       || attributes.dropout_scale_tensor_uid().has_value())
    {
        if(!attributes.dropout_mask_tensor_uid().has_value())
        {
            return decline("the kernels take a dropout scale only with a dropout mask");
        }
        if(probability != 0.0F || hasSeed || hasOffset)
        {
            return decline("a dropout mask with a probability, seed or offset names two "
                           "dropout forms");
        }
        if(attributes.rng_dump_tensor_uid().has_value())
        {
            return decline("a dropout mask draws nothing, so there is no rng_dump to write");
        }
        if(auto problemText = maskProblem(context, attributes, problem); !problemText.empty())
        {
            return decline(std::move(problemText));
        }
        admission.dropout.form = DropoutForm::MASK;
        admission.dropout.mask = attributes.dropout_mask_tensor_uid().value();
        admission.dropout.scale = attributes.dropout_scale_tensor_uid().value();
        return admission;
    }
    if(!hasProbability)
    {
        if(hasSeed || hasOffset)
        {
            return decline("a seed or offset without a dropout probability");
        }
        return admission;
    }
    if(std::isnan(probability) || probability < 0.0F || probability >= 1.0F)
    {
        return decline("the kernels take a dropout probability in [0, 1), got "
                       + std::to_string(probability));
    }
    if(probability == 0.0F)
    {
        if(attributes.rng_dump_tensor_uid().has_value())
        {
            return decline("the kernels write no rng_dump at dropout probability 0");
        }
        return admission;
    }
    if(!hasSeed || !hasOffset)
    {
        return decline("a dropout probability needs both a seed and an offset tensor");
    }
    for(const auto& [uid, name] : {std::pair{attributes.seed_tensor_uid().value(), "seed"},
                                   std::pair{attributes.offset_tensor_uid().value(), "offset"}})
    {
        if(auto problemText = philoxTensorProblem(context, uid, name); !problemText.empty())
        {
            return decline(std::move(problemText));
        }
    }
    // The kernels form batch * Hq + head in signed i32 and each row's counter base,
    // ((b * Hq + h) * Sq + i) * ceil(Skv / 4), in signed i64.
    const auto rows = sdpa_graph::checkedProduct({problem.batch, problem.numQueryHeads});
    const auto counters = sdpa_graph::checkedProduct(
        {problem.batch, problem.numQueryHeads, problem.seqLenQ, (problem.seqLenKv + 3) / 4});
    if(!rows.has_value() || *rows > sdpa_graph::INT32_LIMIT || !counters.has_value())
    {
        return decline("the dropout counters of this shape overflow the kernels' arithmetic");
    }
    admission.dropout.form = DropoutForm::PHILOX;
    admission.dropout.probability = probability;
    admission.dropout.seed = attributes.seed_tensor_uid().value();
    admission.dropout.offset = attributes.offset_tensor_uid().value();
    return admission;
}

/// The spec fields that pick a kernel's dropout form.
inline constexpr std::string_view DROPOUT_FIELD = "dropout";
inline constexpr std::string_view DROPOUT_MASK_FIELD = "dropout_mask";

/// The dropout form a candidate is built with, or nullopt for a record whose dropout or
/// dropout_mask field is not an integer 0 or 1, or that sets both (rocKE builds no such
/// kernel). An absent field reads as 0, as the records of kernels without dropout carry
/// neither.
inline std::optional<DropoutForm>
    candidateDropoutForm(const hipdnn_plugin_sdk::ingestor::KernelDefinition& kernel)
{
    const auto flag = [&kernel](std::string_view field) -> std::optional<bool> {
        const auto it = kernel.metadata.find(std::string(field));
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
    };
    const auto philox = flag(DROPOUT_FIELD);
    const auto mask = flag(DROPOUT_MASK_FIELD);
    if(!philox.has_value() || !mask.has_value() || (*philox && *mask))
    {
        return std::nullopt;
    }
    if(*philox)
    {
        return DropoutForm::PHILOX;
    }
    return *mask ? DropoutForm::MASK : DropoutForm::NONE;
}

/// Appends @p form's dropout block to a kernel @p signature, each argument at its next
/// aligned offset, in rocKE's order (`DROPOUT_PARAMS` and `DROPOUT_MASK_PARAMS` of
/// kernels/common/_attention_dropout.py). An engine whose kernels take more dropout arguments
/// appends them after.
inline void
    appendDropoutArguments(std::vector<hipdnn_plugin_sdk::ingestor::KernelArgument>& signature,
                           DropoutForm form)
{
    constexpr auto PTR = static_cast<uint32_t>(sizeof(void*));
    constexpr auto I32 = static_cast<uint32_t>(sizeof(int32_t));
    constexpr auto I64 = static_cast<uint32_t>(sizeof(int64_t));
    constexpr auto F32 = static_cast<uint32_t>(sizeof(float));
    const auto append = [&signature](const char* kind, uint32_t size, const char* name) {
        const uint32_t end = signature.back().offset + signature.back().size;
        signature.push_back(hipdnn_plugin_sdk::ingestor::KernelArgument{
            kind, size, (end + size - 1) / size * size, name});
    };
    if(form == DropoutForm::PHILOX)
    {
        append("global_buffer", PTR, "dropout_seed_ptr");
        append("global_buffer", PTR, "dropout_offset_ptr");
        append("by_value", I64, "dropout_seed");
        append("by_value", I64, "dropout_offset");
        append("by_value", I32, "dropout_threshold");
        append("by_value", F32, "dropout_scale");
    }
    else if(form == DropoutForm::MASK)
    {
        append("global_buffer", PTR, "dropout_mask");
        append("by_value", I64, "dropout_mask_stride_b");
        append("by_value", I64, "dropout_mask_stride_h");
        append("by_value", I64, "dropout_mask_stride_q");
        append("global_buffer", PTR, "dropout_scale_ptr");
        append("by_value", F32, "dropout_scale");
    }
}

/// Throws HIPDNN_PLUGIN_STATUS_BAD_PARAM with @p text under @p prefix, the engine's error
/// head (each engine words its own).
[[noreturn]] inline void refuseDropout(std::string_view prefix, const std::string& text)
{
    throw hipdnn_plugin_sdk::HipdnnPluginException(HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                                                   std::string(prefix) + text);
}

/// A dropout seed, offset or mask scale, as the launch passes it.
struct DropoutScalar
{
    /// The tensor's uid and data type. For a tensor given by value, also its value baked at
    /// plan build, or that it is read from the variant pack at execute.
    hipdnn_plugin_sdk::ScalarOperand operand{};
    /// A device tensor: the launch passes its address and 0 in the value argument.
    bool onDevice = false;
};

/// What a dropout launch reads from the graph beyond the binding's uids, derived by
/// prepare() or read back from a saved plan.
struct DropoutLaunch
{
    /// PHILOX only.
    DropoutScalar seed{};
    DropoutScalar offset{};
    /// MASK only: the mask's element strides over batch, head and query, 0 on an axis of
    /// extent 1 so a `[1, 1, Sq, Skv]` mask broadcasts.
    std::array<int64_t, 3> maskStrides{};
    DropoutScalar scale{};
};

/// One dropout seed, offset or mask scale of the graph as the launch passes it: a device
/// tensor by address, a host one by value (resolveScalarOperand: a default value is baked, a
/// runtime one without a default is read from the variant pack at execute).
inline DropoutScalar dropoutScalar(const hipdnn_plugin_sdk::ingestor::MatchContext& context,
                                   int64_t uid,
                                   const char* name,
                                   std::string_view errorPrefix)
{
    const auto* tensor = sdpa_graph::findTensor(context, uid);
    if(tensor == nullptr)
    {
        refuseDropout(errorPrefix,
                      std::string("the ") + name + " tensor uid " + std::to_string(uid)
                          + " names no tensor of the graph");
    }
    if(hipdnn_flatbuffers_sdk::utilities::isPassByValueTensor(tensor))
    {
        return DropoutScalar{
            hipdnn_plugin_sdk::makeScalarOperand(context.graph.getTensorMap(), uid, name), false};
    }
    return DropoutScalar{hipdnn_plugin_sdk::ScalarOperand{uid, tensor->data_type(), false, 0.0},
                         true};
}

/// What a launch of @p dropout reads from the graph. admitDropout admitted each tensor; one
/// gone from the graph is the same defence in depth as prepare()'s other checks.
inline DropoutLaunch dropoutLaunchFor(const hipdnn_plugin_sdk::ingestor::MatchContext& context,
                                      const AttentionDropout& dropout,
                                      std::string_view errorPrefix)
{
    DropoutLaunch launch;
    if(dropout.form == DropoutForm::PHILOX)
    {
        launch.seed = dropoutScalar(context, dropout.seed, "dropout seed", errorPrefix);
        launch.offset = dropoutScalar(context, dropout.offset, "dropout offset", errorPrefix);
    }
    else if(dropout.form == DropoutForm::MASK)
    {
        const auto* mask = sdpa_graph::findTensor(context, dropout.mask);
        if(mask == nullptr || !sdpa_graph::isWellFormedOperand(*mask))
        {
            refuseDropout(errorPrefix, "the dropout mask is not a rank-4 tensor of the graph");
        }
        for(uint32_t axis = 0; axis < launch.maskStrides.size(); ++axis)
        {
            launch.maskStrides.at(axis)
                = mask->dims()->Get(axis) == 1 ? int64_t{0} : mask->strides()->Get(axis);
        }
        launch.scale = dropoutScalar(context, dropout.scale, "dropout scale", errorPrefix);
    }
    return launch;
}

/// A seed or offset value as the kernels take it, i64 (an INT32 one sign-extended), or
/// nullopt for a value of any other type.
inline std::optional<int64_t> widenPhiloxValue(const hipdnn_plugin_sdk::ScalarValue& value)
{
    if(const auto* wide = std::get_if<int64_t>(&value))
    {
        return *wide;
    }
    if(const auto* narrow = std::get_if<int32_t>(&value))
    {
        return static_cast<int64_t>(*narrow);
    }
    return std::nullopt;
}

/// The dropout block's kernel arguments, resolved at execute: device tensors by address with
/// 0 in the value argument, host ones by value with a null pointer, which tells the kernel to
/// take the value.
struct DropoutArguments
{
    void* seedPointer = nullptr;
    void* offsetPointer = nullptr;
    int64_t seed = 0;
    int64_t offset = 0;
    int32_t threshold = 0;
    void* mask = nullptr;
    std::array<int64_t, 3> maskStrides{};
    void* scalePointer = nullptr;
    float scale = 0.0F;
};

inline DropoutArguments resolveDropoutArguments(const AttentionDropout& dropout,
                                                const DropoutLaunch& launch,
                                                const hipdnnPluginDeviceBuffer_t* deviceBuffers,
                                                uint32_t numDeviceBuffers,
                                                std::string_view errorPrefix)
{
    // The kernels take a null seed, offset or scale pointer to mean "use the value argument",
    // so a null device buffer would draw the seed-0 mask or scale by 0 without an error.
    const auto devicePointer = [&](int64_t uid, const char* name) {
        void* pointer
            = hipdnn_plugin_sdk::findDeviceBuffer(uid, deviceBuffers, numDeviceBuffers).ptr;
        if(pointer == nullptr)
        {
            refuseDropout(errorPrefix,
                          std::string("the device ") + name + " (uid " + std::to_string(uid)
                              + ") has a null pointer");
        }
        return pointer;
    };
    const auto value = [&](const DropoutScalar& scalar) {
        return hipdnn_plugin_sdk::resolveScalarOperand(
            scalar.operand, deviceBuffers, numDeviceBuffers);
    };
    const auto philoxValue = [&](const DropoutScalar& scalar) -> int64_t {
        if(const auto widened = widenPhiloxValue(value(scalar)))
        {
            return *widened;
        }
        refuseDropout(errorPrefix,
                      "a dropout seed or offset given by value must be INT64 or INT32");
    };

    DropoutArguments arguments;
    if(dropout.form == DropoutForm::PHILOX)
    {
        for(auto [scalar, pointer, slot, name] :
            {std::tuple{&launch.seed, &arguments.seedPointer, &arguments.seed, "dropout seed"},
             std::tuple{
                 &launch.offset, &arguments.offsetPointer, &arguments.offset, "dropout offset"}})
        {
            if(scalar->onDevice)
            {
                *pointer = devicePointer(scalar->operand.uid, name);
            }
            else
            {
                *slot = philoxValue(*scalar);
            }
        }
        arguments.threshold = dropoutThreshold(dropout.probability);
        arguments.scale = dropoutScale(dropout.probability);
    }
    else if(dropout.form == DropoutForm::MASK)
    {
        arguments.mask = devicePointer(dropout.mask, "dropout mask");
        arguments.maskStrides = launch.maskStrides;
        if(launch.scale.onDevice)
        {
            arguments.scalePointer = devicePointer(launch.scale.operand.uid, "dropout scale");
        }
        else
        {
            const auto resolved = value(launch.scale);
            const auto* scale = std::get_if<float>(&resolved);
            if(scale == nullptr)
            {
                refuseDropout(errorPrefix, "a dropout scale given by value must be FLOAT");
            }
            arguments.scale = *scale;
        }
    }
    return arguments;
}

} // namespace hip_kernel_provider::kernel_ingestor_engine::attention_dropout

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
