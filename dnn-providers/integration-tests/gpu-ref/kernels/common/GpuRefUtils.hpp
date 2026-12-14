// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include "GpuRefTypes.h"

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

template <>
struct NumericLimits<gpu_ref::GpuRefFp8E4M3>
{
    static constexpr unsigned char maxValData = 0x7eu;
    static constexpr unsigned char minValData = 0xfeu;
    static constexpr gpu_ref::GpuRefFp8E4M3 maxVal{maxValData};
    static constexpr gpu_ref::GpuRefFp8E4M3 minVal{minValData};
};

template <>
struct NumericLimits<gpu_ref::GpuRefFp8E5M2>
{
    static constexpr unsigned char maxValData = 0x7bu;
    static constexpr unsigned char minValData = 0xfbu;
    static constexpr gpu_ref::GpuRefFp8E5M2 maxVal{maxValData};
    static constexpr gpu_ref::GpuRefFp8E5M2 minVal{minValData};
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

// Fp8_e4m3

static __forceinline__ __device__ gpu_ref::GpuRefFp8E4M3 sqrt(gpu_ref::GpuRefFp8E4M3 x)
{
    return static_cast<gpu_ref::GpuRefFp8E4M3>(sqrt(static_cast<float>(x)));
}

static __forceinline__ __device__ gpu_ref::GpuRefFp8E4M3 exp(gpu_ref::GpuRefFp8E4M3 x)
{
    return static_cast<gpu_ref::GpuRefFp8E4M3>(exp(static_cast<float>(x)));
}

static __forceinline__ __device__ gpu_ref::GpuRefFp8E4M3 log(gpu_ref::GpuRefFp8E4M3 x)
{
    return static_cast<gpu_ref::GpuRefFp8E4M3>(log(static_cast<float>(x)));
}

static __forceinline__ __device__ gpu_ref::GpuRefFp8E4M3 sin(gpu_ref::GpuRefFp8E4M3 x)
{
    return static_cast<gpu_ref::GpuRefFp8E4M3>(sin(static_cast<float>(x)));
}

static __forceinline__ __device__ gpu_ref::GpuRefFp8E4M3 cos(gpu_ref::GpuRefFp8E4M3 x)
{
    return static_cast<gpu_ref::GpuRefFp8E4M3>(cos(static_cast<float>(x)));
}

static __forceinline__ __device__ gpu_ref::GpuRefFp8E4M3 tan(gpu_ref::GpuRefFp8E4M3 x)
{
    return static_cast<gpu_ref::GpuRefFp8E4M3>(tan(static_cast<float>(x)));
}

static __forceinline__ __device__ gpu_ref::GpuRefFp8E4M3 tanh(gpu_ref::GpuRefFp8E4M3 x)
{
    return static_cast<gpu_ref::GpuRefFp8E4M3>(tanh(static_cast<float>(x)));
}

static __forceinline__ __device__ gpu_ref::GpuRefFp8E4M3 ceil(gpu_ref::GpuRefFp8E4M3 x)
{
    return static_cast<gpu_ref::GpuRefFp8E4M3>(ceil(static_cast<float>(x)));
}

static __forceinline__ __device__ gpu_ref::GpuRefFp8E4M3 floor(gpu_ref::GpuRefFp8E4M3 x)
{
    return static_cast<gpu_ref::GpuRefFp8E4M3>(floor(static_cast<float>(x)));
}

static __forceinline__ __device__ gpu_ref::GpuRefFp8E4M3 erf(gpu_ref::GpuRefFp8E4M3 x)
{
    return static_cast<gpu_ref::GpuRefFp8E4M3>(erf(static_cast<float>(x)));
}

static __forceinline__ __device__ gpu_ref::GpuRefFp8E4M3 erfc(gpu_ref::GpuRefFp8E4M3 x)
{
    return static_cast<gpu_ref::GpuRefFp8E4M3>(erfc(static_cast<float>(x)));
}

// Fp8_e5m2

static __forceinline__ __device__ gpu_ref::GpuRefFp8E5M2 sqrt(gpu_ref::GpuRefFp8E5M2 x)
{
    return static_cast<gpu_ref::GpuRefFp8E5M2>(sqrt(static_cast<float>(x)));
}

static __forceinline__ __device__ gpu_ref::GpuRefFp8E5M2 exp(gpu_ref::GpuRefFp8E5M2 x)
{
    return static_cast<gpu_ref::GpuRefFp8E5M2>(exp(static_cast<float>(x)));
}

static __forceinline__ __device__ gpu_ref::GpuRefFp8E5M2 log(gpu_ref::GpuRefFp8E5M2 x)
{
    return static_cast<gpu_ref::GpuRefFp8E5M2>(log(static_cast<float>(x)));
}

static __forceinline__ __device__ gpu_ref::GpuRefFp8E5M2 sin(gpu_ref::GpuRefFp8E5M2 x)
{
    return static_cast<gpu_ref::GpuRefFp8E5M2>(sin(static_cast<float>(x)));
}

static __forceinline__ __device__ gpu_ref::GpuRefFp8E5M2 cos(gpu_ref::GpuRefFp8E5M2 x)
{
    return static_cast<gpu_ref::GpuRefFp8E5M2>(cos(static_cast<float>(x)));
}

static __forceinline__ __device__ gpu_ref::GpuRefFp8E5M2 tan(gpu_ref::GpuRefFp8E5M2 x)
{
    return static_cast<gpu_ref::GpuRefFp8E5M2>(tan(static_cast<float>(x)));
}

static __forceinline__ __device__ gpu_ref::GpuRefFp8E5M2 tanh(gpu_ref::GpuRefFp8E5M2 x)
{
    return static_cast<gpu_ref::GpuRefFp8E5M2>(tanh(static_cast<float>(x)));
}

static __forceinline__ __device__ gpu_ref::GpuRefFp8E5M2 ceil(gpu_ref::GpuRefFp8E5M2 x)
{
    return static_cast<gpu_ref::GpuRefFp8E5M2>(ceil(static_cast<float>(x)));
}

static __forceinline__ __device__ gpu_ref::GpuRefFp8E5M2 floor(gpu_ref::GpuRefFp8E5M2 x)
{
    return static_cast<gpu_ref::GpuRefFp8E5M2>(floor(static_cast<float>(x)));
}

static __forceinline__ __device__ gpu_ref::GpuRefFp8E5M2 erf(gpu_ref::GpuRefFp8E5M2 x)
{
    return static_cast<gpu_ref::GpuRefFp8E5M2>(erf(static_cast<float>(x)));
}

static __forceinline__ __device__ gpu_ref::GpuRefFp8E5M2 erfc(gpu_ref::GpuRefFp8E5M2 x)
{
    return static_cast<gpu_ref::GpuRefFp8E5M2>(erfc(static_cast<float>(x)));
}

// Int32 (via double instead of float to match the C++ standard library on the host)

static __forceinline__ __device__ int sqrt(int x)
{
    return static_cast<int>(sqrt(static_cast<double>(x)));
}

static __forceinline__ __device__ int exp(int x)
{
    return static_cast<int>(exp(static_cast<double>(x)));
}

static __forceinline__ __device__ int log(int x)
{
    return static_cast<int>(log(static_cast<double>(x)));
}

static __forceinline__ __device__ int sin(int x)
{
    return static_cast<int>(sin(static_cast<double>(x)));
}

static __forceinline__ __device__ int cos(int x)
{
    return static_cast<int>(cos(static_cast<double>(x)));
}

static __forceinline__ __device__ int tan(int x)
{
    return static_cast<int>(tan(static_cast<double>(x)));
}

static __forceinline__ __device__ int tanh(int x)
{
    return static_cast<int>(tanh(static_cast<double>(x)));
}

static __forceinline__ __device__ int ceil(int x)
{
    return x;
}

static __forceinline__ __device__ int floor(int x)
{
    return x;
}

static __forceinline__ __device__ int erf(int x)
{
    return static_cast<int>(erf(static_cast<double>(x)));
}

static __forceinline__ __device__ int erfc(int x)
{
    return static_cast<int>(erfc(static_cast<double>(x)));
}

} // namespace math
