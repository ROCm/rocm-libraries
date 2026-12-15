// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>

#ifdef __HIPCC__
#define HKP_POINTWISE_DEVICE __host__ __device__
#else
#define HKP_POINTWISE_DEVICE
#endif

namespace hkp_standalone_pointwise_v2
{

enum Storage : int32_t
{
    FLOAT = 0,
    HALF = 1,
    BFLOAT16 = 2,
    BOOLEAN = 3,
    INT32 = 4
};

// Values are pinned to the existing V2 launch and saved-plan encoding.
enum class Operation : int32_t
{
    UNSET = 0,
    ABS = 1,
    ADD = 2,
    BINARY_SELECT = 4,
    CMP_GT = 8,
    ELU_BWD = 13,
    ELU_FWD = 14,
    GELU_APPROX_TANH_FWD = 19,
    GELU_FWD = 21,
    GEN_INDEX = 22,
    IDENTITY = 23,
    MAX_OP = 28,
    MIN_OP = 29,
    MUL = 30,
    NEG = 31,
    RELU_BWD = 33,
    RELU_FWD = 34,
    SIGMOID_BWD = 36,
    SIGMOID_FWD = 37,
    SOFTPLUS_BWD = 39,
    SOFTPLUS_FWD = 40,
    SUB = 42,
    SWISH_BWD = 43,
    SWISH_FWD = 44,
    TANH_BWD = 46,
    TANH_FWD = 47
};

// Fixed-size launch metadata, not compile-time specialization: every rank, shape,
// stride, mode, storage combination and scalar shares one code object per arch.
struct Metadata
{
    int64_t elements = 0;
    std::array<int64_t, 5> dims = {};
    std::array<std::array<int64_t, 5>, 4> strides = {};
    std::array<int32_t, 4> types = {};
    int32_t scalarMask = 0;
    Operation operation = Operation::UNSET;
    float lower = 0;
    float upper = 0;
    float slope = 0;
    float beta = 1;
    std::array<float, 3> scalars = {};
    int32_t reluParameterized = 0;
    float alpha = 1;
    int32_t axis = 0;
};

static_assert(sizeof(Metadata) == 272, "standalone pointwise launch ABI");

HKP_POINTWISE_DEVICE inline int64_t
    offset(const Metadata& meta, std::size_t operand, int64_t linear)
{
    int64_t result = 0;
    for(auto axis = meta.dims.size(); axis > 0; --axis)
    {
        const auto index = axis - 1;
        result += (linear % meta.dims[index]) * meta.strides[operand][index];
        linear /= meta.dims[index];
    }
    return result;
}

HKP_POINTWISE_DEVICE inline float evaluate(const Metadata& meta, float a, float b, bool mask)
{
    switch(meta.operation)
    {
    case Operation::ABS:
        return fabsf(a);
    case Operation::ADD:
        return a + b;
    case Operation::BINARY_SELECT:
        return mask ? a : b;
    case Operation::CMP_GT:
        return a > b ? 1.0f : 0.0f;
    case Operation::ELU_BWD:
        return a * (b > 0.0f ? 1.0f : meta.alpha * expf(b));
    case Operation::ELU_FWD:
        return a > 0.0f ? a : meta.alpha * expm1f(a);
    case Operation::GELU_APPROX_TANH_FWD:
    {
        const float inner = sqrtf(2.0f / 3.14159265f) * (a + 0.044715f * a * a * a);
        return 0.5f * a * (1.0f + tanhf(inner));
    }
    case Operation::GELU_FWD:
        return 0.5f * a * (1.0f + erff(a / sqrtf(2.0f)));
    case Operation::IDENTITY:
        return a;
    case Operation::MAX_OP:
        return a < b ? b : a;
    case Operation::MIN_OP:
        return b < a ? b : a;
    case Operation::MUL:
        return a * b;
    case Operation::NEG:
        return -a;
    case Operation::RELU_BWD:
        if(meta.reluParameterized == 0)
        {
            return a * (b > 0.0f ? 1.0f : 0.0f);
        }
        if(b <= meta.lower)
        {
            return a * meta.slope;
        }
        return a * (b > meta.upper ? 0.0f : 1.0f);
    case Operation::RELU_FWD:
        if(a <= meta.lower)
        {
            return meta.slope * (a - meta.lower) + meta.lower;
        }
        return a >= meta.upper ? meta.upper : a;
    case Operation::SIGMOID_BWD:
    {
        const float sigmoid = 1.0f / (1.0f + expf(-b));
        return a * (sigmoid * (1.0f - sigmoid));
    }
    case Operation::SIGMOID_FWD:
        return 1.0f / (1.0f + expf(-a));
    case Operation::SOFTPLUS_BWD:
    {
        const auto value = meta.beta * b;
        const auto sigmoid
            = value >= 0.0f ? 1.0f / (1.0f + expf(-value)) : expf(value) / (1.0f + expf(value));
        return a * sigmoid;
    }
    case Operation::SOFTPLUS_FWD:
    {
        // Keep the scaled input and exponential in double until after division:
        // either can exceed float's range even when the final result does not.
        const auto beta = static_cast<double>(meta.beta);
        const auto value = beta * static_cast<double>(a);
        return value > 20.0 ? a : static_cast<float>(log1p(exp(value)) / beta);
    }
    case Operation::SUB:
        return a - b;
    case Operation::SWISH_FWD:
        return a / (1.0f + expf(-meta.beta * a));
    case Operation::SWISH_BWD:
    {
        const auto sigmoid = 1.0f / (1.0f + expf(-meta.beta * b));
        if(sigmoid == 0.0f || sigmoid == 1.0f)
        {
            // The correction is zero at saturation, even if beta * b overflowed.
            return a * sigmoid;
        }
        return a * (sigmoid + meta.beta * b * sigmoid * (1.0f - sigmoid));
    }
    case Operation::TANH_BWD:
    {
        const float value = tanhf(b);
        return a * (1.0f - value * value);
    }
    case Operation::TANH_FWD:
        return tanhf(a);
    default:
        return NAN;
    }
}

} // namespace hkp_standalone_pointwise_v2

#undef HKP_POINTWISE_DEVICE
