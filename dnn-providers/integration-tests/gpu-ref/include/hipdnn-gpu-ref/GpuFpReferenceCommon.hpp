// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <hipdnn-gpu-ref/detail/GpuRefHipError.hpp>
#include <hipdnn-gpu-ref/detail/GpuRefKernelCompiler.hpp>
#include <hipdnn-gpu-ref/detail/HipRtcTypeName.hpp>
#include <hipdnn_data_sdk/utilities/Tensor.hpp>

#if defined(USE_ROCRAND)
#include <rocrand/rocrand.h>
#endif

#include <cstdint>
#include <random>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace hipdnn_gpu_ref
{

namespace common
{

// Shared argument structs — single definition used by both host and device (HipRTC).
#include <GpuRefCommonArgs.h> // NOLINT(misc-include-cleaner)

using namespace hipdnn_gpu_ref::detail;

namespace detail
{

#if defined(USE_ROCRAND)

inline void throwOnRocRandError(rocrand_status status, const char* what)
{
    if(status != ROCRAND_STATUS_SUCCESS)
    {
        throw std::runtime_error(std::string(what) + " failed with rocRAND status "
                                 + std::to_string(static_cast<int>(status)));
    }
}

// RAII wrapper for hipMalloc and hipFree
template <class T>
struct HipDeviceBuffer
{
    explicit HipDeviceBuffer(size_t count)
    {
        throwOnHipError(hipMalloc(&data, count * sizeof(T)), "hipMalloc");
    }

    ~HipDeviceBuffer()
    {
        if(data != nullptr)
        {
            (void)hipFree(data);
            data = nullptr;
        }
    }

    HipDeviceBuffer(const HipDeviceBuffer&) = delete;
    HipDeviceBuffer& operator=(const HipDeviceBuffer&) = delete;

    HipDeviceBuffer(HipDeviceBuffer&&) = delete;
    HipDeviceBuffer& operator=(HipDeviceBuffer&&) = delete;

    T* data = nullptr;
};

#endif // defined(USE_ROCRAND)

} // namespace detail

#if defined(USE_ROCRAND)
// RAII wrapper for rocrand_generator. Public so a harness that fills many tensors can
// create one generator and pass it to each gpuFillWithRandomValues() call.
struct RocRandGenerator
{
    explicit RocRandGenerator(rocrand_rng_type type)
    {
        detail::throwOnRocRandError(rocrand_create_generator(&generator, type),
                                    "rocrand_create_generator");
    }

    ~RocRandGenerator()
    {
        if(generator != nullptr)
        {
            (void)rocrand_destroy_generator(generator);
            generator = nullptr;
        }
    }

    RocRandGenerator(const RocRandGenerator&) = delete;
    RocRandGenerator& operator=(const RocRandGenerator&) = delete;

    RocRandGenerator(RocRandGenerator&&) = delete;
    RocRandGenerator& operator=(RocRandGenerator&&) = delete;

    rocrand_generator generator{};
};
#endif // defined(USE_ROCRAND)

namespace gpu_fp_reference_tensor
{
static constexpr unsigned int BLOCK_SIZE = 256;

#if defined(USE_ROCRAND)
template <class T>
static void
    launchScaleUniform(const void* srcPtr, void* dstPtr, size_t count, T minValue, T maxValue)
{
    if(count == 0)
    {
        return;
    }

    // For bfloat16 and half, we use float as the source type as we generate random
    // floats and then convert them to the target type. For ints, we generate completely random data and bring it into the value range using modulos. For bool, we generate floats in [0, 1] and turn them into bools by comparing to 0.5.
    using SrcType = std::conditional_t<std::is_same_v<T, hipdnn_data_sdk::types::bfloat16>
                                           || std::is_same_v<T, hipdnn_data_sdk::types::half>
                                           || std::is_same_v<T, hipdnn_data_sdk::types::fp8_e4m3>
                                           || std::is_same_v<T, hipdnn_data_sdk::types::fp8_e5m2>
                                           || std::is_same_v<T, bool>,
                                       float,
                                       T>;
    using ComputeType = std::conditional_t<std::is_same_v<T, int>, int, double>;

    const std::vector<std::string> defines{
        std::string("-DTARGET_TYPE=") + HipRtcTypeName<T>::VALUE,
        std::string("-DSOURCE_TYPE=") + HipRtcTypeName<SrcType>::VALUE,
        std::string("-DCOMPUTE_TYPE=") + HipRtcTypeName<ComputeType>::VALUE};

    auto& compiler = GpuRefKernelCompiler::instance();
    const auto& kernel = compiler.getOrCompile("GpuRefScaleUniform.cpp", defines, "ScaleUniform");

    ScaleUniformArgs<ComputeType> args{srcPtr,
                                       dstPtr,
                                       static_cast<long long>(count),
                                       static_cast<ComputeType>(minValue),
                                       static_cast<ComputeType>(maxValue)};
    size_t argsSize = sizeof(args);

    // NOLINTNEXTLINE(modernize-avoid-c-arrays)
    void* config[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER,
                      &args,
                      HIP_LAUNCH_PARAM_BUFFER_SIZE,
                      &argsSize,
                      HIP_LAUNCH_PARAM_END};

    // The grid is one thread per element, so the element count is bounded by the
    // device's grid limit. hipDeviceGetAttribute rather than hipGetDeviceProperties:
    // the latter fills in the whole property block, a real cost for a call made once
    // per input tensor of every test case.
    int deviceId = 0;
    throwOnHipError(hipGetDevice(&deviceId), "hipGetDevice failed");

    int maxGridSizeX = 0;
    throwOnHipError(hipDeviceGetAttribute(&maxGridSizeX, hipDeviceAttributeMaxGridDimX, deviceId),
                    "hipDeviceGetAttribute failed");

    const size_t gridSize = (count + BLOCK_SIZE - 1) / BLOCK_SIZE;

    if(gridSize > static_cast<size_t>(maxGridSizeX))
    {
        throw std::runtime_error("Grid size exceeds device limit: " + std::to_string(gridSize)
                                 + " > " + std::to_string(maxGridSizeX));
    }

    throwOnHipError(hipModuleLaunchKernel(kernel.function(),
                                          static_cast<unsigned int>(gridSize),
                                          1,
                                          1,
                                          BLOCK_SIZE,
                                          1,
                                          1,
                                          0,
                                          nullptr,
                                          nullptr,
                                          config),
                    "hipModuleLaunchKernel failed");
}

// Fills `tensor` on the device using `generator`, which the caller owns. Creating a
// generator allocates its state on the device, so a caller that fills many tensors
// builds one and passes it to each fill. Not thread-safe: a generator belongs to one
// thread at a time. The seed is set again on every fill, which restarts the sequence,
// so reuse does not change what a given seed produces.
//
// `synchronize` false leaves the fill in flight on the device, for a caller that fills
// several tensors and waits once afterwards. Nothing may read the tensor on another
// stream, or on the host, until a hipDeviceSynchronize() has returned, and `generator`
// must outlive that wait.
template <class T>
static void gpuFillWithRandomValues(hipdnn_data_sdk::utilities::TensorBase<T>& tensor,
                                    T minValue,
                                    T maxValue,
                                    unsigned int seed,
                                    const RocRandGenerator& generator,
                                    bool synchronize)
{
    tensor.memory().markDeviceModified();

    // Using elementSpace() to fill the entire allocated buffer
    // which could be larger than the number of elements in the
    // tensor's elementCount(), for example, in the case of
    // strided tensors.
    const auto count = tensor.elementSpace();
    auto* dstPtr = tensor.memory().deviceData();

    detail::throwOnRocRandError(rocrand_set_seed(generator.generator, seed), "rocrand_set_seed");

    // Launch the appropriate rocrand_generate_uniform function based on the data type
    if constexpr(std::is_same_v<T, hipdnn_data_sdk::types::bfloat16>
                 || std::is_same_v<T, hipdnn_data_sdk::types::half>
                 || std::is_same_v<T, hipdnn_data_sdk::types::fp8_e4m3>
                 || std::is_same_v<T, hipdnn_data_sdk::types::fp8_e5m2>)
    {
        // Drawn as full-precision floats and converted by the scaling kernel.
        // rocrand_generate_uniform_half would give a 16-bit uniform in (0, 1], which
        // after scaling to [-1, 1] has about 1000 distinct positive values and lands
        // exactly on zero about once per 2700 elements; the host fill has neither.
        const detail::HipDeviceBuffer<float> scratch(count);

        detail::throwOnRocRandError(
            rocrand_generate_uniform(generator.generator, scratch.data, count),
            "rocrand_generate_uniform");

        launchScaleUniform<T>(scratch.data, dstPtr, count, minValue, maxValue);

        // Not deferred: the scaling kernel is still reading `scratch`, which is freed
        // when this block ends.
        throwOnHipError(hipDeviceSynchronize(), "hipDeviceSynchronize failed");
    }
    else if constexpr(std::is_same_v<T, double>)
    {
        detail::throwOnRocRandError(rocrand_generate_uniform_double(
                                        generator.generator, static_cast<double*>(dstPtr), count),
                                    "rocrand_generate_uniform_double");

        if(minValue != 0.0 || maxValue != 1.0)
        {
            launchScaleUniform<T>(dstPtr, dstPtr, count, minValue, maxValue);
        }
    }
    else if constexpr(std::is_same_v<T, bool>)
    {
        // Drawn as full-precision floats and converted by the scaling kernel.
        // rocrand_generate_uniform generates uniformly in [0, 1] and is converted to booleans by comparing whether the values are greater than 0.5
        const detail::HipDeviceBuffer<float> scratch(count);

        detail::throwOnRocRandError(
            rocrand_generate_uniform(generator.generator, scratch.data, count),
            "rocrand_generate_uniform");

        launchScaleUniform<T>(scratch.data, dstPtr, count, minValue, maxValue);

        // Not deferred: the scaling kernel is still reading `scratch`, which is freed
        // when this block ends.
        throwOnHipError(hipDeviceSynchronize(), "hipDeviceSynchronize failed");
    }
    else if constexpr(std::is_same_v<T, int>)
    {
        detail::throwOnRocRandError(
            rocrand_generate(generator.generator, static_cast<unsigned int*>(dstPtr), count),
            "rocrand_generate");

        launchScaleUniform<T>(dstPtr, dstPtr, count, minValue, maxValue);
    }
    else // float or other unsupported types
    {
        static_assert(std::is_same_v<T, float>, "Unsupported type for gpuFillWithRandomValues");

        detail::throwOnRocRandError(
            rocrand_generate_uniform(generator.generator, static_cast<float*>(dstPtr), count),
            "rocrand_generate_uniform");

        if(minValue != 0.0f || maxValue != 1.0f)
        {
            launchScaleUniform<T>(dstPtr, dstPtr, count, minValue, maxValue);
        }
    }

    if(synchronize)
    {
        throwOnHipError(hipDeviceSynchronize(), "hipDeviceSynchronize failed");
    }
}

// One fill with a generator of its own, finished before it returns.
template <class T>
static void gpuFillWithRandomValues(hipdnn_data_sdk::utilities::TensorBase<T>& tensor,
                                    T minValue,
                                    T maxValue,
                                    unsigned int seed)
{
    const RocRandGenerator generator(ROCRAND_RNG_PSEUDO_DEFAULT);
    gpuFillWithRandomValues(tensor, minValue, maxValue, seed, generator, /*synchronize=*/true);
}
#endif // USE_ROCRAND

// Fills `tensor` with uniform random values in [minValue, maxValue]: on the device
// with rocRAND when it is available, on the host otherwise. With rocRAND the data
// lives on the device afterwards and is migrated to the host by the first non-const
// host access; a const access cannot migrate and throws.
template <class T>
static void fillWithRandomValues(hipdnn_data_sdk::utilities::TensorBase<T>& tensor,
                                 T minValue,
                                 T maxValue,
                                 unsigned int seed = std::random_device{}())
{
#if defined(USE_ROCRAND)
    gpuFillWithRandomValues(tensor, minValue, maxValue, seed);
#else
    tensor.fillWithRandomValues(minValue, maxValue, seed);
#endif
}

}; // namespace gpu_fp_reference_tensor

} // namespace common

} // namespace hipdnn_gpu_ref
