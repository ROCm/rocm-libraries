// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

template <typename T>
struct NumericLimits;

template <>
struct NumericLimits<double>
{
    static constexpr double maxVal = 1.7976931348623157e+308;
    static constexpr double minVal = -1.7976931348623157e+308;
};

template <>
struct NumericLimits<float>
{
    static constexpr float maxVal = 3.402823466e+38f;
    static constexpr float minVal = -3.402823466e+38f;
};

template <>
struct NumericLimits<_Float16>
{
    static constexpr _Float16 maxVal = static_cast<_Float16>(65504.0);
    static constexpr _Float16 minVal = static_cast<_Float16>(-65504.0);
};

template <>
struct NumericLimits<__bf16>
{
    static constexpr __bf16 maxVal = static_cast<__bf16>(0x1.fep+127);
    static constexpr __bf16 minVal = static_cast<__bf16>(-0x1.fep+127);
};

// --- Math function overloads ---
// Without these, a call with a _Float16 or __bf16 argument is ambiguous between the float and
// double overloads, so a pointwise node with fp16 or bf16 compute would fail to compile.

namespace math
{

// Double

static __forceinline__ __device__ double exp(double x)
{
    return ::exp(x);
}

static __forceinline__ __device__ double sqrt(double x)
{
    return ::sqrt(x);
}

static __forceinline__ __device__ double log(double x)
{
    return ::log(x);
}

static __forceinline__ __device__ double sin(double x)
{
    return ::sin(x);
}

static __forceinline__ __device__ double cos(double x)
{
    return ::cos(x);
}

static __forceinline__ __device__ double tan(double x)
{
    return ::tan(x);
}

static __forceinline__ __device__ double tanh(double x)
{
    return ::tanh(x);
}

static __forceinline__ __device__ double ceil(double x)
{
    return ::ceil(x);
}

static __forceinline__ __device__ double floor(double x)
{
    return ::floor(x);
}

static __forceinline__ __device__ double erf(double x)
{
    return ::erf(x);
}

static __forceinline__ __device__ double erfc(double x)
{
    return ::erfc(x);
}

// Float

static __forceinline__ __device__ float sqrt(float x)
{
    return sqrtf(x);
}

static __forceinline__ __device__ float exp(float x)
{
    return expf(x);
}

static __forceinline__ __device__ float log(float x)
{
    return logf(x);
}

static __forceinline__ __device__ float sin(float x)
{
    return sinf(x);
}

static __forceinline__ __device__ float cos(float x)
{
    return cosf(x);
}

static __forceinline__ __device__ float tan(float x)
{
    return tanf(x);
}

static __forceinline__ __device__ float tanh(float x)
{
    return tanhf(x);
}

static __forceinline__ __device__ float ceil(float x)
{
    return ceilf(x);
}

static __forceinline__ __device__ float floor(float x)
{
    return floorf(x);
}

static __forceinline__ __device__ float erf(float x)
{
    return erff(x);
}

static __forceinline__ __device__ float erfc(float x)
{
    return erfcf(x);
}

// Float16

static __forceinline__ __device__ _Float16 sqrt(_Float16 x)
{
    return __ocml_sqrt_f16(x);
}

static __forceinline__ __device__ _Float16 exp(_Float16 x)
{
    return __ocml_exp_f16(x);
}

static __forceinline__ __device__ _Float16 log(_Float16 x)
{
    return __ocml_log_f16(x);
}

static __forceinline__ __device__ _Float16 sin(_Float16 x)
{
    return __ocml_sin_f16(x);
}

static __forceinline__ __device__ _Float16 cos(_Float16 x)
{
    return __ocml_cos_f16(x);
}

static __forceinline__ __device__ _Float16 tan(_Float16 x)
{
    return static_cast<_Float16>(tan(static_cast<float>(x)));
}

static __forceinline__ __device__ _Float16 tanh(_Float16 x)
{
    return static_cast<_Float16>(tanh(static_cast<float>(x)));
}

static __forceinline__ __device__ _Float16 ceil(_Float16 x)
{
    return static_cast<_Float16>(ceil(static_cast<float>(x)));
}

static __forceinline__ __device__ _Float16 floor(_Float16 x)
{
    return static_cast<_Float16>(floor(static_cast<float>(x)));
}

static __forceinline__ __device__ _Float16 erf(_Float16 x)
{
    return static_cast<_Float16>(erf(static_cast<float>(x)));
}

static __forceinline__ __device__ _Float16 erfc(_Float16 x)
{
    return static_cast<_Float16>(erfc(static_cast<float>(x)));
}

// Bfloat16

static __forceinline__ __device__ __bf16 sqrt(__bf16 x)
{
    return static_cast<__bf16>(sqrt(static_cast<float>(x)));
}

static __forceinline__ __device__ __bf16 exp(__bf16 x)
{
    return static_cast<__bf16>(exp(static_cast<float>(x)));
}

static __forceinline__ __device__ __bf16 log(__bf16 x)
{
    return static_cast<__bf16>(log(static_cast<float>(x)));
}

static __forceinline__ __device__ __bf16 sin(__bf16 x)
{
    return static_cast<__bf16>(sin(static_cast<float>(x)));
}

static __forceinline__ __device__ __bf16 cos(__bf16 x)
{
    return static_cast<__bf16>(cos(static_cast<float>(x)));
}

static __forceinline__ __device__ __bf16 tan(__bf16 x)
{
    return static_cast<__bf16>(tan(static_cast<float>(x)));
}

static __forceinline__ __device__ __bf16 tanh(__bf16 x)
{
    return static_cast<__bf16>(tanh(static_cast<float>(x)));
}

static __forceinline__ __device__ __bf16 ceil(__bf16 x)
{
    return static_cast<__bf16>(ceil(static_cast<float>(x)));
}

static __forceinline__ __device__ __bf16 floor(__bf16 x)
{
    return static_cast<__bf16>(floor(static_cast<float>(x)));
}

static __forceinline__ __device__ __bf16 erf(__bf16 x)
{
    return static_cast<__bf16>(erf(static_cast<float>(x)));
}

static __forceinline__ __device__ __bf16 erfc(__bf16 x)
{
    return static_cast<__bf16>(erfc(static_cast<float>(x)));
}

} // namespace math
