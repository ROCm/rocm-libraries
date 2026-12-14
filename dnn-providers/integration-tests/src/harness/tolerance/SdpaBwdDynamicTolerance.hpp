// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <optional>

#include <hipdnn-gpu-ref/GpuReferenceValidationFactory.hpp>
#include <hipdnn_data_sdk/types.hpp>
#include <hipdnn_data_sdk/utilities/Tensor.hpp>
#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/GraphWrapper.hpp>
#include <hipdnn_test_sdk/utilities/SdkFrontendTypeConversions.hpp>

#include "harness/ValidationSite.hpp"
#include "harness/tolerance/ConvFwdDynamicTolerance.hpp"

// The dynamic tolerance for the outputs of an SDPA backward graph stored as half, bfloat16 or
// float: dQ, dK, dV and dBias.
//
// For each element i of one output tensor g, with M the largest |reference| of the whole tensor:
//
//   |engine_i - reference_i| <= atol + rtol * |reference_i|
//   rtol = 2 * eps
//   atol = max(lambda * eps * M, floor)
//
// eps is the machine epsilon of the output tensor's own type. lambda depends on the gradient and
// the type, and floor on the type. The allowance never decreases when M grows.
//
// The constants in librarySdpaBwdConstants() are provisional: they come from measurements of
// engine outputs on gfx942 and gfx950 and are not final.

namespace hipdnn_integration_tests::tolerance
{

enum class SdpaBwdGradient
{
    DQ,
    DK,
    DV,
    DBIAS,
};

struct SdpaBwdTypeConstants
{
    double lambdaDq = 0.0;
    double lambdaDk = 0.0;
    double lambdaDv = 0.0;
    double lambdaDbias = 0.0;
    double floorAtol = 0.0;
};

struct SdpaBwdConstants
{
    SdpaBwdTypeConstants bfloat16;
    SdpaBwdTypeConstants half;
    SdpaBwdTypeConstants floatType;
};

/// Constants that replace the library's for one output type. An empty field keeps the library
/// number.
struct SdpaBwdTypeOverride
{
    std::optional<double> lambdaDq;
    std::optional<double> lambdaDk;
    std::optional<double> lambdaDv;
    std::optional<double> lambdaDbias;
    std::optional<double> floorAtol;
};

/// `constants` with the fields of `typeOverride` set in the entry of outputType. A type without a
/// rule keeps every constant.
inline SdpaBwdConstants
    applySdpaBwdOverride(SdpaBwdConstants constants,
                         hipdnn_flatbuffers_sdk::data_objects::DataType outputType,
                         const SdpaBwdTypeOverride& typeOverride)
{
    using hipdnn_flatbuffers_sdk::data_objects::DataType;
    SdpaBwdTypeConstants* target = nullptr;
    switch(outputType)
    {
    case DataType::BFLOAT16:
        target = &constants.bfloat16;
        break;
    case DataType::HALF:
        target = &constants.half;
        break;
    case DataType::FLOAT:
        target = &constants.floatType;
        break;
    default:
        return constants;
    }
    target->lambdaDq = typeOverride.lambdaDq.value_or(target->lambdaDq);
    target->lambdaDk = typeOverride.lambdaDk.value_or(target->lambdaDk);
    target->lambdaDv = typeOverride.lambdaDv.value_or(target->lambdaDv);
    target->lambdaDbias = typeOverride.lambdaDbias.value_or(target->lambdaDbias);
    target->floorAtol = typeOverride.floorAtol.value_or(target->floorAtol);
    return constants;
}

/// The constants every SDPA backward output is graded with. An empty result keeps the flat
/// default tolerance for every SDPA backward output.
inline const std::optional<SdpaBwdConstants>& librarySdpaBwdConstants()
{
    static const std::optional<SdpaBwdConstants> TABLE = SdpaBwdConstants{
        {0.541, 0.56, 0.455, 0.238, 1.75e-06},
        {0.523, 0.553, 0.413, 0.279, 2.4e-05},
        {73.7, 107, 14.9, 2.83, 1.77e-05},
    };
    return TABLE;
}

inline bool hasSdpaBwdDynamicToleranceFor(hipdnn_flatbuffers_sdk::data_objects::DataType type)
{
    using hipdnn_flatbuffers_sdk::data_objects::DataType;
    return type == DataType::HALF || type == DataType::BFLOAT16 || type == DataType::FLOAT;
}

/// The gradient an output tensor of a graph holds. Empty unless the graph is exactly one SDPA
/// backward node and the uid is one of its output uids.
inline std::optional<SdpaBwdGradient>
    sdpaBwdGradientOf(const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper& wrapper,
                      int64_t uid)
{
    if(wrapper.nodeCount() != 1)
    {
        return std::nullopt;
    }
    const auto* attrs = wrapper.getNode(0).attributes_as_SdpaBackwardAttributes();
    if(attrs == nullptr)
    {
        return std::nullopt;
    }
    if(uid == attrs->dq_tensor_uid())
    {
        return SdpaBwdGradient::DQ;
    }
    if(uid == attrs->dk_tensor_uid())
    {
        return SdpaBwdGradient::DK;
    }
    if(uid == attrs->dv_tensor_uid())
    {
        return SdpaBwdGradient::DV;
    }
    const auto dbias = attrs->dbias_tensor_uid();
    if(dbias.has_value() && uid == *dbias)
    {
        return SdpaBwdGradient::DBIAS;
    }
    return std::nullopt;
}

struct SdpaBwdBand
{
    double atol = 0.0;
    double rtol = 0.0;
};

/// The band of one output tensor of type outputType. Empty for a type without a rule, a
/// maxAbsRef that is not a finite non-negative number, and a band that does not fit a float.
inline std::optional<SdpaBwdBand>
    sdpaBwdOutputBand(SdpaBwdGradient gradient,
                      hipdnn_flatbuffers_sdk::data_objects::DataType outputType,
                      double maxAbsRef,
                      const SdpaBwdConstants& constants)
{
    using hipdnn_flatbuffers_sdk::data_objects::DataType;
    const SdpaBwdTypeConstants* typeConstants = nullptr;
    switch(outputType)
    {
    case DataType::BFLOAT16:
        typeConstants = &constants.bfloat16;
        break;
    case DataType::HALF:
        typeConstants = &constants.half;
        break;
    case DataType::FLOAT:
        typeConstants = &constants.floatType;
        break;
    default:
        return std::nullopt;
    }
    if(!std::isfinite(maxAbsRef) || maxAbsRef < 0.0)
    {
        return std::nullopt;
    }

    double lambda = 0.0;
    switch(gradient)
    {
    case SdpaBwdGradient::DQ:
        lambda = typeConstants->lambdaDq;
        break;
    case SdpaBwdGradient::DK:
        lambda = typeConstants->lambdaDk;
        break;
    case SdpaBwdGradient::DV:
        lambda = typeConstants->lambdaDv;
        break;
    case SdpaBwdGradient::DBIAS:
        lambda = typeConstants->lambdaDbias;
        break;
    default:
        return std::nullopt;
    }

    const double eps = *detail::epsilonOf(outputType);
    const double atol = std::max(lambda * eps * maxAbsRef, typeConstants->floorAtol);
    if(!(atol <= static_cast<double>(std::numeric_limits<float>::max())))
    {
        return std::nullopt;
    }
    return SdpaBwdBand{atol, 2.0 * eps};
}

/// max|reference| of the output tensor with this uid; empty when it cannot be read.
using MaxAbsLookup = std::function<std::optional<double>(int64_t uid)>;

/// The band of one graded output tensor, or empty when the flat default grades it. outputUid is
/// empty when two outputs share a label; hasLiveRows is true when the output has live rows. The
/// lookup is asked for the graded uid only, after every other test passed. typeOverride holds the
/// constants that replace the library's for the output's own type.
inline std::optional<SdpaBwdBand>
    sdpaBwdDynamicBand(const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper& wrapper,
                       std::optional<int64_t> outputUid,
                       bool hasLiveRows,
                       const MaxAbsLookup& maxAbsOf,
                       const std::optional<SdpaBwdConstants>& constants,
                       const SdpaBwdTypeOverride& typeOverride)
{
    if(!constants.has_value() || !outputUid.has_value() || hasLiveRows)
    {
        return std::nullopt;
    }
    const auto gradient = sdpaBwdGradientOf(wrapper, *outputUid);
    if(!gradient.has_value())
    {
        return std::nullopt;
    }
    const auto& tensors = wrapper.getTensorMap();
    const auto tensor = tensors.find(*outputUid);
    if(tensor == tensors.end() || !hasSdpaBwdDynamicToleranceFor(tensor->second->data_type()))
    {
        return std::nullopt;
    }
    const auto maxAbs = maxAbsOf(*outputUid);
    if(!maxAbs.has_value())
    {
        return std::nullopt;
    }
    const auto outputType = tensor->second->data_type();
    return sdpaBwdOutputBand(
        *gradient, outputType, *maxAbs, applySdpaBwdOverride(*constants, outputType, typeOverride));
}

namespace detail
{

template <typename T>
std::optional<double> accumulateMaxAbs(hipdnn_data_sdk::utilities::ITensor& tensor)
{
    double maxAbs = 0.0;
    uint64_t count = 0;
    const auto add = [&](double v) {
        if(!std::isfinite(v))
        {
            return false;
        }
        maxAbs = std::max(maxAbs, std::abs(v));
        ++count;
        return true;
    };
    if(tensor.isPacked() && !tensor.raggedIterationInfo().has_value())
    {
        const auto* data = static_cast<const T*>(tensor.rawHostData());
        const auto n = tensor.elementCount();
        for(size_t i = 0; i < n; ++i)
        {
            if(!add(static_cast<double>(data[i])))
            {
                return std::nullopt;
            }
        }
    }
    else
    {
        for(auto it = tensor.begin(); it != tensor.end(); ++it)
        {
            if(!add(static_cast<double>(*static_cast<const T*>(*it))))
            {
                return std::nullopt;
            }
        }
    }
    if(count == 0)
    {
        return std::nullopt;
    }
    return maxAbs;
}

} // namespace detail

/// max|x| of a tensor read on the host. Empty for a type without a rule, an empty tensor and
/// data that holds a NaN or an infinity.
inline std::optional<double> hostMaxAbs(hipdnn_data_sdk::utilities::ITensor& tensor,
                                        hipdnn_flatbuffers_sdk::data_objects::DataType dataType)
{
    using hipdnn_flatbuffers_sdk::data_objects::DataType;
    switch(dataType)
    {
    case DataType::FLOAT:
        return detail::accumulateMaxAbs<float>(tensor);
    case DataType::HALF:
        return detail::accumulateMaxAbs<hipdnn_data_sdk::types::half>(tensor);
    case DataType::BFLOAT16:
        return detail::accumulateMaxAbs<hipdnn_data_sdk::types::bfloat16>(tensor);
    default:
        return std::nullopt;
    }
}

/// max|x| of a reference output tensor. The device kernel reads a tensor that sits on the device
/// when it supports the type; the host reads the others. Empty for a ragged tensor and for every
/// case hostMaxAbs refuses.
inline std::optional<double>
    referenceMaxAbs(hipdnn_data_sdk::utilities::ITensor& reference,
                    hipdnn_flatbuffers_sdk::data_objects::DataType dataType,
                    ValidationSite site)
{
    if(reference.raggedIterationInfo().has_value())
    {
        return std::nullopt;
    }
    const auto frontendType = hipdnn_test_sdk::utilities::sdkToFrontendDataType(dataType);
    if(site == ValidationSite::DEVICE && hipdnn_gpu_ref::hasGpuMaxAbs(frontendType))
    {
        const double maxAbs = hipdnn_gpu_ref::computeGpuMaxAbs(frontendType, reference);
        if(!std::isfinite(maxAbs))
        {
            return std::nullopt;
        }
        return maxAbs;
    }
    return hostMaxAbs(reference, dataType);
}

} // namespace hipdnn_integration_tests::tolerance
