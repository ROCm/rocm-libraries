// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "GpuRefTypes.h"
#include "GpuRefUtils.hpp"

using namespace gpu_ref;

template <int Op, typename ComputeType, typename OutputType>
struct BinaryOp
{
    static_assert(false, "This Op is not supported.");
};

template <typename ComputeType, typename OutputType>
struct BinaryOp<POINTWISE_BINARY_OP_ADD, ComputeType, OutputType>
{
    __device__ BinaryOp(float, float, float, float, float, float) {}

    template <typename X0, typename X1>
    static __forceinline__ __device__ OutputType impl(const X0& x0, const X1& x1)
    {
        ComputeType x0Compute = safeConvert<ComputeType>(x0);
        ComputeType x1Compute = safeConvert<ComputeType>(x1);
        return safeConvert<OutputType>(x0Compute + x1Compute);
    }
};

template <typename ComputeType, typename OutputType>
struct BinaryOp<POINTWISE_BINARY_OP_SUB, ComputeType, OutputType>
{
    __device__ BinaryOp(float, float, float, float, float, float) {}

    template <typename X0, typename X1>
    static __forceinline__ __device__ OutputType impl(const X0& x0, const X1& x1)
    {
        ComputeType x0Compute = safeConvert<ComputeType>(x0);
        ComputeType x1Compute = safeConvert<ComputeType>(x1);
        return safeConvert<OutputType>(x0Compute - x1Compute);
    }
};

template <typename ComputeType, typename OutputType>
struct BinaryOp<POINTWISE_BINARY_OP_MUL, ComputeType, OutputType>
{
    __device__ BinaryOp(float, float, float, float, float, float) {}

    template <typename X0, typename X1>
    static __forceinline__ __device__ OutputType impl(const X0& x0, const X1& x1)
    {
        ComputeType x0Compute = safeConvert<ComputeType>(x0);
        ComputeType x1Compute = safeConvert<ComputeType>(x1);
        return safeConvert<OutputType>(x0Compute * x1Compute);
    }
};

template <typename ComputeType, typename OutputType>
struct BinaryOp<POINTWISE_BINARY_OP_SIGMOID_BWD, ComputeType, OutputType>
{
    __device__ BinaryOp(float, float, float, float, float, float) {}

    template <typename Dy, typename X>
    static __forceinline__ __device__ OutputType impl(const Dy& dy, const X& x)
    {
        ComputeType dyCompute = safeConvert<ComputeType>(dy);
        ComputeType xCompute = safeConvert<ComputeType>(x);

        ComputeType sigmoidVal = ComputeType{1} / (ComputeType{1} + math::exp(-xCompute));
        auto localGradient = sigmoidVal * (ComputeType{1} - sigmoidVal);

        return safeConvert<OutputType>(dyCompute * localGradient);
    }
};

template <typename ComputeType, typename OutputType>
struct BinaryOp<POINTWISE_BINARY_OP_TANH_BWD, ComputeType, OutputType>
{
    __device__ BinaryOp(float, float, float, float, float, float) {}

    template <typename Dy, typename X>
    static __forceinline__ __device__ OutputType impl(const Dy& dy, const X& x)
    {
        ComputeType dyCompute = safeConvert<ComputeType>(dy);
        ComputeType xCompute = safeConvert<ComputeType>(x);

        ComputeType tanhVal = math::tanh(xCompute);
        auto localGradient = ComputeType{1} - (tanhVal * tanhVal);
        return safeConvert<OutputType>(dyCompute * localGradient);
    }
};

template <typename ComputeType, typename OutputType>
struct BinaryOp<POINTWISE_BINARY_OP_RELU_BWD, ComputeType, OutputType>
{
    ComputeType _lowerClip;
    ComputeType _upperClip;
    ComputeType _lowerSlope;

    __device__ BinaryOp(float lowerClip, float upperClip, float lowerSlope, float, float, float)
        : _lowerClip(safeConvert<ComputeType>(lowerClip))
        , _upperClip(safeConvert<ComputeType>(upperClip))
        , _lowerSlope(safeConvert<ComputeType>(lowerSlope))
    {
    }

    template <typename Dy, typename X>
    __forceinline__ __device__ OutputType impl(const Dy& dy, const X& x)
    {
        ComputeType dyCompute = safeConvert<ComputeType>(dy);
        ComputeType xCompute = safeConvert<ComputeType>(x);

        ComputeType localGradient;
        if(xCompute <= _lowerClip)
        {
            localGradient = _lowerSlope;
        }
        else if(xCompute > _upperClip)
        {
            localGradient = ComputeType{0};
        }
        else
        {
            localGradient = ComputeType{1};
        }
        return safeConvert<OutputType>(dyCompute * localGradient);
    }
};

// MAX and MIN mirror the CPU reference's std::max / std::min: (x0 < x1) ? x1 : x0 and
// (x1 < x0) ? x1 : x0. A NaN first operand propagates; a NaN second operand is dropped.
template <typename ComputeType, typename OutputType>
struct BinaryOp<POINTWISE_BINARY_OP_MAX, ComputeType, OutputType>
{
    __device__ BinaryOp(float, float, float, float, float, float) {}

    template <typename X0, typename X1>
    static __forceinline__ __device__ OutputType impl(const X0& x0, const X1& x1)
    {
        ComputeType x0Compute = safeConvert<ComputeType>(x0);
        ComputeType x1Compute = safeConvert<ComputeType>(x1);
        return safeConvert<OutputType>((x0Compute < x1Compute) ? x1Compute : x0Compute);
    }
};

template <typename ComputeType, typename OutputType>
struct BinaryOp<POINTWISE_BINARY_OP_MIN, ComputeType, OutputType>
{
    __device__ BinaryOp(float, float, float, float, float, float) {}

    template <typename X0, typename X1>
    static __forceinline__ __device__ OutputType impl(const X0& x0, const X1& x1)
    {
        ComputeType x0Compute = safeConvert<ComputeType>(x0);
        ComputeType x1Compute = safeConvert<ComputeType>(x1);
        return safeConvert<OutputType>((x1Compute < x0Compute) ? x1Compute : x0Compute);
    }
};

// OutputType is bool; any comparison with NaN is false, as on the CPU.
template <typename ComputeType, typename OutputType>
struct BinaryOp<POINTWISE_BINARY_OP_CMP_GT, ComputeType, OutputType>
{
    __device__ BinaryOp(float, float, float, float, float, float) {}

    template <typename X0, typename X1>
    static __forceinline__ __device__ OutputType impl(const X0& x0, const X1& x1)
    {
        // Two integral inputs compare exactly, as on the CPU; rounding them through ComputeType
        // would make large values compare equal.
        if constexpr(__is_integral(X0) && __is_integral(X1))
        {
            return static_cast<OutputType>(static_cast<long long>(x0) > static_cast<long long>(x1));
        }
        else
        {
            ComputeType x0Compute = safeConvert<ComputeType>(x0);
            ComputeType x1Compute = safeConvert<ComputeType>(x1);
            return static_cast<OutputType>(x0Compute > x1Compute);
        }
    }
};

template <typename ComputeType, typename OutputType>
struct BinaryOp<POINTWISE_BINARY_OP_DIV, ComputeType, OutputType>
{
    __device__ BinaryOp(float, float, float, float, float, float) {}

    template <typename X0, typename X1>
    static __forceinline__ __device__ OutputType impl(const X0& x0, const X1& x1)
    {
        ComputeType x0Compute = safeConvert<ComputeType>(x0);
        ComputeType x1Compute = safeConvert<ComputeType>(x1);
        return safeConvert<OutputType>(x0Compute / x1Compute);
    }
};

template <typename ComputeType, typename OutputType>
struct BinaryOp<POINTWISE_BINARY_OP_ADD_SQUARE, ComputeType, OutputType>
{
    __device__ BinaryOp(float, float, float, float, float, float) {}

    template <typename X0, typename X1>
    static __forceinline__ __device__ OutputType impl(const X0& x0, const X1& x1)
    {
        ComputeType x0Compute = safeConvert<ComputeType>(x0);
        ComputeType x1Compute = safeConvert<ComputeType>(x1);
        return safeConvert<OutputType>(x0Compute + x1Compute * x1Compute);
    }
};

// OutputType is bool; any comparison with NaN is false, as on the CPU.
template <typename ComputeType, typename OutputType>
struct BinaryOp<POINTWISE_BINARY_OP_CMP_EQ, ComputeType, OutputType>
{
    __device__ BinaryOp(float, float, float, float, float, float) {}

    template <typename X0, typename X1>
    static __forceinline__ __device__ OutputType impl(const X0& x0, const X1& x1)
    {
        // Two integral inputs compare exactly, as on the CPU; rounding them through ComputeType
        // would make large values compare equal.
        if constexpr(__is_integral(X0) && __is_integral(X1))
        {
            return static_cast<OutputType>(static_cast<long long>(x0)
                                           == static_cast<long long>(x1));
        }
        else
        {
            ComputeType x0Compute = safeConvert<ComputeType>(x0);
            ComputeType x1Compute = safeConvert<ComputeType>(x1);
            return static_cast<OutputType>(x0Compute == x1Compute);
        }
    }
};

// OutputType is bool; any comparison with NaN is false, as on the CPU.
template <typename ComputeType, typename OutputType>
struct BinaryOp<POINTWISE_BINARY_OP_CMP_GE, ComputeType, OutputType>
{
    __device__ BinaryOp(float, float, float, float, float, float) {}

    template <typename X0, typename X1>
    static __forceinline__ __device__ OutputType impl(const X0& x0, const X1& x1)
    {
        // Two integral inputs compare exactly, as on the CPU; rounding them through ComputeType
        // would make large values compare equal.
        if constexpr(__is_integral(X0) && __is_integral(X1))
        {
            return static_cast<OutputType>(static_cast<long long>(x0)
                                           >= static_cast<long long>(x1));
        }
        else
        {
            ComputeType x0Compute = safeConvert<ComputeType>(x0);
            ComputeType x1Compute = safeConvert<ComputeType>(x1);
            return static_cast<OutputType>(x0Compute >= x1Compute);
        }
    }
};

// OutputType is bool; any comparison with NaN is false, as on the CPU.
template <typename ComputeType, typename OutputType>
struct BinaryOp<POINTWISE_BINARY_OP_CMP_LE, ComputeType, OutputType>
{
    __device__ BinaryOp(float, float, float, float, float, float) {}

    template <typename X0, typename X1>
    static __forceinline__ __device__ OutputType impl(const X0& x0, const X1& x1)
    {
        // Two integral inputs compare exactly, as on the CPU; rounding them through ComputeType
        // would make large values compare equal.
        if constexpr(__is_integral(X0) && __is_integral(X1))
        {
            return static_cast<OutputType>(static_cast<long long>(x0)
                                           <= static_cast<long long>(x1));
        }
        else
        {
            ComputeType x0Compute = safeConvert<ComputeType>(x0);
            ComputeType x1Compute = safeConvert<ComputeType>(x1);
            return static_cast<OutputType>(x0Compute <= x1Compute);
        }
    }
};

// OutputType is bool; any comparison with NaN is false, as on the CPU.
template <typename ComputeType, typename OutputType>
struct BinaryOp<POINTWISE_BINARY_OP_CMP_LT, ComputeType, OutputType>
{
    __device__ BinaryOp(float, float, float, float, float, float) {}

    template <typename X0, typename X1>
    static __forceinline__ __device__ OutputType impl(const X0& x0, const X1& x1)
    {
        // Two integral inputs compare exactly, as on the CPU; rounding them through ComputeType
        // would make large values compare equal.
        if constexpr(__is_integral(X0) && __is_integral(X1))
        {
            return static_cast<OutputType>(static_cast<long long>(x0) < static_cast<long long>(x1));
        }
        else
        {
            ComputeType x0Compute = safeConvert<ComputeType>(x0);
            ComputeType x1Compute = safeConvert<ComputeType>(x1);
            return static_cast<OutputType>(x0Compute < x1Compute);
        }
    }
};

// OutputType is bool; any comparison with NaN is true (IEEE-754), as on the CPU.
template <typename ComputeType, typename OutputType>
struct BinaryOp<POINTWISE_BINARY_OP_CMP_NEQ, ComputeType, OutputType>
{
    __device__ BinaryOp(float, float, float, float, float, float) {}

    template <typename X0, typename X1>
    static __forceinline__ __device__ OutputType impl(const X0& x0, const X1& x1)
    {
        // Two integral inputs compare exactly, as on the CPU; rounding them through ComputeType
        // would make large values compare equal.
        if constexpr(__is_integral(X0) && __is_integral(X1))
        {
            return static_cast<OutputType>(static_cast<long long>(x0)
                                           != static_cast<long long>(x1));
        }
        else
        {
            ComputeType x0Compute = safeConvert<ComputeType>(x0);
            ComputeType x1Compute = safeConvert<ComputeType>(x1);
            return static_cast<OutputType>(x0Compute != x1Compute);
        }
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
        return x != static_cast<X>(0.0);
    }
}

template <typename ComputeType, typename OutputType>
struct BinaryOp<POINTWISE_BINARY_OP_LOGICAL_AND, ComputeType, OutputType>
{
    __device__ BinaryOp(float, float, float, float, float, float) {}

    template <typename X0, typename X1>
    static __forceinline__ __device__ OutputType impl(const X0& x0, const X1& x1)
    {
        bool x0Bool = toBool(x0);
        bool x1Bool = toBool(x1);
        bool result = x0Bool & x1Bool;
        return static_cast<OutputType>(result);
    }
};

template <typename ComputeType, typename OutputType>
struct BinaryOp<POINTWISE_BINARY_OP_LOGICAL_OR, ComputeType, OutputType>
{
    __device__ BinaryOp(float, float, float, float, float, float) {}

    template <typename X0, typename X1>
    static __forceinline__ __device__ OutputType impl(const X0& x0, const X1& x1)
    {
        bool x0Bool = toBool(x0);
        bool x1Bool = toBool(x1);
        bool result = x0Bool | x1Bool;
        return static_cast<OutputType>(result);
    }
};

template <typename ComputeType, typename OutputType>
struct BinaryOp<POINTWISE_BINARY_OP_GELU_BWD, ComputeType, OutputType>
{
    __device__ BinaryOp(float, float, float, float, float, float) {}

    static constexpr ComputeType s_kInvSqrt2Pi = static_cast<ComputeType>(math::K_INV_SQRT_2_PI);

    template <typename Dy, typename X>
    static __forceinline__ __device__ OutputType impl(const Dy& dy, const X& x)
    {
        ComputeType dyCompute = safeConvert<ComputeType>(dy);
        ComputeType xCompute = safeConvert<ComputeType>(x);

        // erfc is evaluated in double, as on the CPU.
        ComputeType cdf = static_cast<ComputeType>(0.5)
                          * static_cast<ComputeType>(
                              math::erfc(-static_cast<double>(xCompute) / math::K_SQRT_2));
        ComputeType pdf
            = math::exp(static_cast<ComputeType>(-0.5) * xCompute * xCompute) * s_kInvSqrt2Pi;
        return safeConvert<OutputType>(dyCompute * (cdf + xCompute * pdf));
    }
};

template <typename ComputeType, typename OutputType>
struct BinaryOp<POINTWISE_BINARY_OP_GELU_APPROX_TANH_BWD, ComputeType, OutputType>
{
    __device__ BinaryOp(float, float, float, float, float, float) {}

    static constexpr ComputeType s_kSqrt2OverPi = static_cast<ComputeType>(math::K_SQRT_2_OVER_PI);
    static constexpr ComputeType s_kCoeff = static_cast<ComputeType>(math::K_GELU_TANH_COEFF);

    template <typename Dy, typename X>
    static __forceinline__ __device__ OutputType impl(const Dy& dy, const X& x)
    {
        ComputeType dyCompute = safeConvert<ComputeType>(dy);
        ComputeType xCompute = safeConvert<ComputeType>(x);

        ComputeType inner = s_kSqrt2OverPi * (xCompute + s_kCoeff * xCompute * xCompute * xCompute);
        ComputeType tanhVal = math::tanh(inner);
        ComputeType innerGradient
            = s_kSqrt2OverPi
              * (static_cast<ComputeType>(1.0)
                 + static_cast<ComputeType>(3.0) * s_kCoeff * xCompute * xCompute);
        ComputeType localGradient
            = static_cast<ComputeType>(0.5)
              * (static_cast<ComputeType>(1.0) + tanhVal
                 + xCompute * (static_cast<ComputeType>(1.0) - tanhVal * tanhVal) * innerGradient);
        return safeConvert<OutputType>(dyCompute * localGradient);
    }
};

template <typename ComputeType, typename OutputType>
struct BinaryOp<POINTWISE_BINARY_OP_SWISH_BWD, ComputeType, OutputType>
{
    const ComputeType _beta;

    __device__ BinaryOp(float, float, float, float beta, float, float)
        : _beta(beta)
    {
    }

    template <typename Dy, typename X>
    __forceinline__ __device__ OutputType impl(const Dy& dy, const X& x)
    {
        ComputeType dyCompute = safeConvert<ComputeType>(dy);
        ComputeType xCompute = safeConvert<ComputeType>(x);

        ComputeType sigmoidVal = static_cast<ComputeType>(1.0)
                                 / (static_cast<ComputeType>(1.0) + math::exp(-_beta * xCompute));
        if(sigmoidVal == static_cast<ComputeType>(0.0)
           || sigmoidVal == static_cast<ComputeType>(1.0))
        {
            return safeConvert<OutputType>(dyCompute * sigmoidVal);
        }
        ComputeType localGradient
            = sigmoidVal
              + _beta * xCompute * sigmoidVal * (static_cast<ComputeType>(1.0) - sigmoidVal);
        return safeConvert<OutputType>(dyCompute * localGradient);
    }
};

template <typename ComputeType, typename OutputType>
struct BinaryOp<POINTWISE_BINARY_OP_ELU_BWD, ComputeType, OutputType>
{
    ComputeType _alpha;

    __device__ BinaryOp(float, float, float, float, float alpha, float)
        : _alpha(alpha)
    {
    }

    template <typename Dy, typename X>
    __forceinline__ __device__ OutputType impl(const Dy& dy, const X& x)
    {
        ComputeType dyCompute = safeConvert<ComputeType>(dy);
        ComputeType xCompute = safeConvert<ComputeType>(x);

        ComputeType localGradient = xCompute > static_cast<ComputeType>(0.0)
                                        ? static_cast<ComputeType>(1.0)
                                        : _alpha * math::exp(xCompute);
        return safeConvert<OutputType>(dyCompute * localGradient);
    }
};

template <typename ComputeType, typename OutputType>
struct BinaryOp<POINTWISE_BINARY_OP_SOFTPLUS_BWD, ComputeType, OutputType>
{
    ComputeType _beta;

    __device__ BinaryOp(float, float, float, float, float, float beta)
        : _beta(beta)
    {
    }

    template <typename Dy, typename X>
    __forceinline__ __device__ OutputType impl(const Dy& dy, const X& x)
    {
        ComputeType dyCompute = safeConvert<ComputeType>(dy);
        ComputeType xCompute = safeConvert<ComputeType>(x);

        ComputeType localGradient
            = static_cast<ComputeType>(1.0)
              / (static_cast<ComputeType>(1.0) + math::exp(-_beta * xCompute));
        return safeConvert<OutputType>(dyCompute * localGradient);
    }
};

extern "C" __global__ void PointwiseBinaryRef(PointwiseBinaryArgs args)
{
    auto* input0 = static_cast<const INPUT0_TYPE*>(args.input0);
    auto* input1 = static_cast<const INPUT1_TYPE*>(args.input1);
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
    long long in0Idx = 0;
    long long in1Idx = 0;
    long long outIdx = 0;

    // This loop could be unrolled using macros set at compile time for ndim and strides,
    // however prefer save that implementation for a hipdnn backend plugin implementation
    // rather than the reference.
    long long remaining = index;
    for(int d = args.nDim - 1; d >= 0; --d)
    {
        long long coord = remaining % args.outputDims[d];
        remaining /= args.outputDims[d];
        in0Idx += coord * args.input0Strides[d];
        in1Idx += coord * args.input1Strides[d];
        outIdx += coord * args.outputStrides[d];
    }

    output[outIdx] = BinaryOp<OP, COMPUTE_TYPE, OUTPUT_TYPE>(args.lowerClip,
                                                             args.upperClip,
                                                             args.lowerSlope,
                                                             args.swishBeta,
                                                             args.eluAlpha,
                                                             args.softplusBeta)
                         .impl(input0[in0Idx], input1[in1Idx]);
}
