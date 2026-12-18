// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "GpuRefTypes.h"
#include "GpuRefUtils.hpp"

using namespace gpu_ref;

template <int Op, typename ComputeType, typename OutputType>
struct UnaryOp
{
    static_assert(false, "This Op is not supported.");
};

template <typename ComputeType, typename OutputType>
struct UnaryOp<POINTWISE_UNARY_OP_IDENTITY, ComputeType, OutputType>
{
    __device__ UnaryOp(float, float, float, float, float, float) {}

    template <typename X>
    static __forceinline__ __device__ OutputType impl(const X& x)
    {
        ComputeType xCompute = safeConvert<ComputeType>(x);
        return safeConvert<OutputType>(xCompute);
    }
};

template <typename ComputeType, typename OutputType>
struct UnaryOp<POINTWISE_UNARY_OP_ABS, ComputeType, OutputType>
{
    __device__ UnaryOp(float, float, float, float, float, float) {}

    template <typename X>
    static __forceinline__ __device__ OutputType impl(const X& x)
    {
        ComputeType xCompute = safeConvert<ComputeType>(x);
        ComputeType result = fabs(xCompute);
        return safeConvert<OutputType>(result);
    }
};

template <typename ComputeType, typename OutputType>
struct UnaryOp<POINTWISE_UNARY_OP_NEG, ComputeType, OutputType>
{
    __device__ UnaryOp(float, float, float, float, float, float) {}

    template <typename X>
    static __forceinline__ __device__ OutputType impl(const X& x)
    {
        ComputeType xCompute = safeConvert<ComputeType>(x);
        ComputeType result = -xCompute;
        return safeConvert<OutputType>(result);
    }
};

template <typename ComputeType, typename OutputType>
struct UnaryOp<POINTWISE_UNARY_OP_RELU_FWD, ComputeType, OutputType>
{
    const ComputeType _lowerClip;
    const ComputeType _upperClip;
    const ComputeType _lowerSlope;

    __device__ UnaryOp(float lowerClip, float upperClip, float lowerSlope, float, float, float)
        : _lowerClip(safeConvert<ComputeType>(lowerClip))
        , _upperClip(safeConvert<ComputeType>(upperClip))
        , _lowerSlope(safeConvert<ComputeType>(lowerSlope))
    {
    }

    template <typename X>
    __forceinline__ __device__ OutputType impl(const X& x)
    {
        ComputeType xCompute = safeConvert<ComputeType>(x);

        ComputeType result;
        if(xCompute <= _lowerClip)
        {
            result = (_lowerSlope * (xCompute - _lowerClip)) + _lowerClip;
        }
        else if(xCompute >= _upperClip)
        {
            result = _upperClip;
        }
        else
        {
            result = xCompute;
        }
        return safeConvert<OutputType>(result);
    }
};

template <typename ComputeType, typename OutputType>
struct UnaryOp<POINTWISE_UNARY_OP_SIGMOID_FWD, ComputeType, OutputType>
{
    __device__ UnaryOp(float, float, float, float, float, float) {}

    template <typename X>
    static __forceinline__ __device__ OutputType impl(const X& x)
    {
        ComputeType xCompute = safeConvert<ComputeType>(x);
        auto result = ComputeType{1} / (ComputeType{1} + math::exp(-xCompute));
        return safeConvert<OutputType>(result);
    }
};

template <typename ComputeType, typename OutputType>
struct UnaryOp<POINTWISE_UNARY_OP_TANH_FWD, ComputeType, OutputType>
{
    __device__ UnaryOp(float, float, float, float, float, float) {}

    template <typename X>
    static __forceinline__ __device__ OutputType impl(const X& x)
    {
        ComputeType xCompute = safeConvert<ComputeType>(x);
        ComputeType result = math::tanh(xCompute);
        return safeConvert<OutputType>(result);
    }
};

template <typename ComputeType, typename OutputType>
struct UnaryOp<POINTWISE_UNARY_OP_GELU_FWD, ComputeType, OutputType>
{
    __device__ UnaryOp(float, float, float, float, float, float) {}

    static constexpr ComputeType s_kSqrt2 = static_cast<ComputeType>(math::K_SQRT_2);

    template <typename X>
    static __forceinline__ __device__ OutputType impl(const X& x)
    {
        ComputeType xCompute = safeConvert<ComputeType>(x);

        // GELU(x) = 0.5 * x * (1 + erf(x / sqrt(2)))
        ComputeType result
            = ComputeType{0.5} * xCompute * (ComputeType{1} + math::erf(xCompute / s_kSqrt2));
        return safeConvert<OutputType>(result);
    }
};

template <typename ComputeType, typename OutputType>
struct UnaryOp<POINTWISE_UNARY_OP_GELU_APPROX_TANH_FWD, ComputeType, OutputType>
{
    __device__ UnaryOp(float, float, float, float, float, float) {}

    static constexpr ComputeType s_kCoeff = static_cast<ComputeType>(math::K_GELU_TANH_COEFF);
    static constexpr ComputeType s_kSqrt2OverPi = static_cast<ComputeType>(math::K_SQRT_2_OVER_PI);

    template <typename X>
    static __forceinline__ __device__ OutputType impl(const X& x)
    {
        ComputeType xCompute = safeConvert<ComputeType>(x);
        ComputeType inner = s_kSqrt2OverPi * (xCompute + s_kCoeff * xCompute * xCompute * xCompute);
        ComputeType result = ComputeType{0.5} * xCompute * (ComputeType{1} + math::tanh(inner));
        return safeConvert<OutputType>(result);
    }
};

template <typename ComputeType, typename OutputType>
struct UnaryOp<POINTWISE_UNARY_OP_SWISH_FWD, ComputeType, OutputType>
{
    const ComputeType _beta;

    __device__ UnaryOp(float, float, float, float beta, float, float)
        : _beta(safeConvert<ComputeType>(beta))
    {
    }

    template <typename X>
    __forceinline__ __device__ OutputType impl(const X& x)
    {
        ComputeType xCompute = safeConvert<ComputeType>(x);
        ComputeType result = xCompute / (ComputeType{1} + math::exp(-_beta * xCompute));
        return safeConvert<OutputType>(result);
    }
};

template <typename ComputeType, typename OutputType>
struct UnaryOp<POINTWISE_UNARY_OP_EXP, ComputeType, OutputType>
{
    __device__ UnaryOp(float, float, float, float, float, float) {}

    template <typename X>
    static __forceinline__ __device__ OutputType impl(const X& x)
    {
        ComputeType xCompute = safeConvert<ComputeType>(x);
        ComputeType result = math::exp(xCompute);
        return safeConvert<OutputType>(result);
    }
};

template <typename ComputeType, typename OutputType>
struct UnaryOp<POINTWISE_UNARY_OP_LOG, ComputeType, OutputType>
{
    __device__ UnaryOp(float, float, float, float, float, float) {}

    template <typename X>
    static __forceinline__ __device__ OutputType impl(const X& x)
    {
        ComputeType xCompute = safeConvert<ComputeType>(x);
        ComputeType result = math::log(xCompute);
        return safeConvert<OutputType>(result);
    }
};

template <typename ComputeType, typename OutputType>
struct UnaryOp<POINTWISE_UNARY_OP_SQRT, ComputeType, OutputType>
{
    __device__ UnaryOp(float, float, float, float, float, float) {}

    template <typename X>
    static __forceinline__ __device__ OutputType impl(const X& x)
    {
        ComputeType xCompute = safeConvert<ComputeType>(x);
        ComputeType result = math::sqrt(xCompute);
        return safeConvert<OutputType>(result);
    }
};

template <typename ComputeType, typename OutputType>
struct UnaryOp<POINTWISE_UNARY_OP_RSQRT, ComputeType, OutputType>
{
    __device__ UnaryOp(float, float, float, float, float, float) {}

    template <typename X>
    static __forceinline__ __device__ OutputType impl(const X& x)
    {
        ComputeType xCompute = safeConvert<ComputeType>(x);
        ComputeType result = ComputeType{1} / math::sqrt(xCompute);
        return safeConvert<OutputType>(result);
    }
};

template <typename ComputeType, typename OutputType>
struct UnaryOp<POINTWISE_UNARY_OP_RECIPROCAL, ComputeType, OutputType>
{
    __device__ UnaryOp(float, float, float, float, float, float) {}

    template <typename X>
    static __forceinline__ __device__ OutputType impl(const X& x)
    {
        ComputeType xCompute = safeConvert<ComputeType>(x);
        ComputeType result = ComputeType{1} / xCompute;
        return safeConvert<OutputType>(result);
    }
};

template <typename ComputeType, typename OutputType>
struct UnaryOp<POINTWISE_UNARY_OP_SIN, ComputeType, OutputType>
{
    __device__ UnaryOp(float, float, float, float, float, float) {}

    template <typename X>
    static __forceinline__ __device__ OutputType impl(const X& x)
    {
        ComputeType xCompute = safeConvert<ComputeType>(x);
        ComputeType result = math::sin(xCompute);
        return safeConvert<OutputType>(result);
    }
};

template <typename ComputeType, typename OutputType>
struct UnaryOp<POINTWISE_UNARY_OP_TAN, ComputeType, OutputType>
{
    __device__ UnaryOp(float, float, float, float, float, float) {}

    template <typename X>
    static __forceinline__ __device__ OutputType impl(const X& x)
    {
        ComputeType xCompute = safeConvert<ComputeType>(x);
        ComputeType result = math::tan(xCompute);
        return safeConvert<OutputType>(result);
    }
};

template <typename ComputeType, typename OutputType>
struct UnaryOp<POINTWISE_UNARY_OP_ERF, ComputeType, OutputType>
{
    __device__ UnaryOp(float, float, float, float, float, float) {}

    template <typename X>
    static __forceinline__ __device__ OutputType impl(const X& x)
    {
        ComputeType xCompute = safeConvert<ComputeType>(x);
        ComputeType result = math::erf(xCompute);
        return safeConvert<OutputType>(result);
    }
};

template <typename ComputeType, typename OutputType>
struct UnaryOp<POINTWISE_UNARY_OP_CEIL, ComputeType, OutputType>
{
    __device__ UnaryOp(float, float, float, float, float, float) {}

    template <typename X>
    static __forceinline__ __device__ OutputType impl(const X& x)
    {
        ComputeType xCompute = safeConvert<ComputeType>(x);
        ComputeType result = math::ceil(xCompute);
        return safeConvert<OutputType>(result);
    }
};

template <typename ComputeType, typename OutputType>
struct UnaryOp<POINTWISE_UNARY_OP_FLOOR, ComputeType, OutputType>
{
    __device__ UnaryOp(float, float, float, float, float, float) {}

    template <typename X>
    static __forceinline__ __device__ OutputType impl(const X& x)
    {
        ComputeType xCompute = safeConvert<ComputeType>(x);
        ComputeType result = math::floor(xCompute);
        return safeConvert<OutputType>(result);
    }
};

// ELU(x) = x for x > 0, alpha * expm1(x) otherwise. expm1 is evaluated in double, as on the CPU.
template <typename ComputeType, typename OutputType>
struct UnaryOp<POINTWISE_UNARY_OP_ELU_FWD, ComputeType, OutputType>
{
    const ComputeType _alpha;

    __device__ UnaryOp(float, float, float, float, float alpha, float)
        : _alpha(safeConvert<ComputeType>(alpha))
    {
    }

    template <typename X>
    __forceinline__ __device__ OutputType impl(const X& x)
    {
        ComputeType xCompute = safeConvert<ComputeType>(x);
        ComputeType result
            = xCompute > ComputeType{0}
                  ? xCompute
                  : _alpha * safeConvert<ComputeType>(expm1(safeConvert<double>(xCompute)));
        return safeConvert<OutputType>(result);
    }
};

// Softplus(x) = log1p(math::exp(beta * x)) / beta, evaluated in double until the final result, with a
// fall back to x above a threshold of 20. Matches the CPU reference.
template <typename ComputeType, typename OutputType>
struct UnaryOp<POINTWISE_UNARY_OP_SOFTPLUS_FWD, ComputeType, OutputType>
{
    const double _beta;

    __device__ UnaryOp(float, float, float, float, float, float beta)
        : _beta(safeConvert<double>(safeConvert<ComputeType>(beta)))
    {
    }

    template <typename X>
    __forceinline__ __device__ OutputType impl(const X& x)
    {
        const double xDouble = safeConvert<double>(safeConvert<ComputeType>(x));
        const double scaled = _beta * xDouble;
        const double result = scaled > 20.0 ? xDouble : log1p(math::exp(scaled)) / _beta;
        return safeConvert<OutputType>(safeConvert<ComputeType>(result));
    }
};

template <typename X>
static constexpr __device__ bool toBool(const X& x)
{
    if constexpr(__is_same(X, bool))
    {
        return x;
    }
    else
    {
        return x != safeConvert<X>(0.0);
    }
}

template <typename ComputeType, typename OutputType>
struct UnaryOp<POINTWISE_UNARY_OP_LOGICAL_NOT, ComputeType, OutputType>
{
    __device__ UnaryOp(float, float, float, float, float, float) {}

    template <typename X>
    static __forceinline__ __device__ OutputType impl(const X& x)
    {
        bool xBool = toBool(x);
        return safeConvert<OutputType>(!xBool);
    }
};

extern "C" __global__ void PointwiseUnaryRef(PointwiseUnaryArgs args)
{
    auto* input = static_cast<const INPUT_TYPE*>(args.input);
    auto* output = static_cast<OUTPUT_TYPE*>(args.output);
    long long totalSize = args.size;

    constexpr long long localSize = LOCAL_SIZE;
    long long lid = threadIdx.x;
    long long gid = blockIdx.x;

    long long index = lid + localSize * gid;

    if(index >= totalSize)
    {
        return;
    }

    // Decompose the float output index into strided broadcasted accesses
    long long inIdx = 0;
    long long outIdx = 0;

    // This loop could be unrolled using macros set at compile time for ndim and strides,
    // however prefer save that implementation for a hipdnn backend plugin implementation
    // rather than the reference.
    long long remaining = index;
    for(int d = args.nDim - 1; d >= 0; --d)
    {
        long long coord = remaining % args.outputDims[d];
        remaining /= args.outputDims[d];
        inIdx += coord * args.inputStrides[d];
        outIdx += coord * args.outputStrides[d];
    }

    output[outIdx] = UnaryOp<OP, COMPUTE_TYPE, OUTPUT_TYPE>(args.lowerClip,
                                                            args.upperClip,
                                                            args.lowerSlope,
                                                            args.swishBeta,
                                                            args.eluAlpha,
                                                            args.softplusBeta)
                         .impl(input[inIdx]);
}
