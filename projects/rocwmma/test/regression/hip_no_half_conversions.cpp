/*******************************************************************************
 *
 * MIT License
 *
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
 * THE SOFTWARE.
 *
 *******************************************************************************/

// ROCM-36490: even including rocwmma.hpp must work with the PyTorch half flags.
#include <rocwmma/rocwmma.hpp>

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>
#include <hip/hiprtc.h>

#include <algorithm>
#include <cctype>
#include <memory>
#include <string>

#include "hip_device.hpp"
#include "reg_common.hpp"

#if !defined(__HIP_NO_HALF_CONVERSIONS__) || !defined(__HIP_NO_HALF_OPERATORS__)
#error "This regression must be compiled with both PyTorch half flags"
#endif

namespace
{
    bool isSupportedDevice(std::string archName, int waveSize)
    {
        if(waveSize != 32 && waveSize != 64)
            return false;

        // HIP may append features such as :sramecc+:xnack- to the target ID.
        archName = archName.substr(0, archName.find(':'));
        std::transform(archName.begin(), archName.end(), archName.begin(), [](unsigned char c) {
            return std::toupper(c);
        });

        // Reuse the test framework's support list without its static GPU guard.
#define ROCWMMA_HALF_TEST_ARCH_NAME(ARCH, UNUSED) #ARCH,
        static constexpr char const* supportedArchs[]
            = {ROCWMMA_FOR_EACH_TEST_ARCH(ROCWMMA_HALF_TEST_ARCH_NAME, )};
#undef ROCWMMA_HALF_TEST_ARCH_NAME
        for(auto const* supportedArch : supportedArchs)
        {
            if(archName == supportedArch)
                return true;
        }
        return false;
    }

    template <typename T, unsigned Rank>
    __host__ __device__ bool scalarConstructorWorks(T value)
    {
        // This is the scalar constructor, not make_vector's broadcast operation.
        HIP_vector_type<T, Rank> vec(value);
        auto const*              expected = reinterpret_cast<unsigned char const*>(&value);
        for(unsigned i = 0; i < Rank; ++i)
        {
            auto const* actual = reinterpret_cast<unsigned char const*>(&vec[i]);
            for(unsigned byte = 0; byte < sizeof(T); ++byte)
            {
                // HIP < 7 broadcasts; HIP >= 7 zeroes the trailing elements.
                auto wanted = (HIP_VERSION_MAJOR < 7 || i == 0) ? expected[byte] : 0;
                if(actual[byte] != wanted)
                    return false;
            }
        }
        return true;
    }

    template <typename T>
    __host__ __device__ bool customScalarConstructorsWork()
    {
        auto value = rocwmma::convert<T>(3.0f);
        return scalarConstructorWorks<T, 1>(value) && scalarConstructorWorks<T, 2>(value)
               && scalarConstructorWorks<T, 3>(value) && scalarConstructorWorks<T, 4>(value)
               && scalarConstructorWorks<T, 8>(value) && scalarConstructorWorks<T, 16>(value)
               && scalarConstructorWorks<T, 32>(value) && scalarConstructorWorks<T, 64>(value)
               && scalarConstructorWorks<T, 128>(value) && scalarConstructorWorks<T, 256>(value);
    }

    __host__ __device__ bool scalarConstructorsWork()
    {
        return customScalarConstructorsWork<rocwmma::hfloat16_t>()
               && customScalarConstructorsWork<rocwmma::bfloat16_t>()
               && customScalarConstructorsWork<rocwmma::xfloat32_t>()
#if ROCWMMA_FP8
               && customScalarConstructorsWork<rocwmma::float8_t>()
               && customScalarConstructorsWork<rocwmma::bfloat8_t>()
#endif
#if ROCWMMA_FP8_FNUZ
               && customScalarConstructorsWork<rocwmma::float8_fnuz_t>()
               && customScalarConstructorsWork<rocwmma::bfloat8_fnuz_t>()
#endif
               && scalarConstructorWorks<rocwmma::float16_t, 8>(rocwmma::float16_t(3.0f))
               && scalarConstructorWorks<float, 8>(3.0f) && scalarConstructorWorks<double, 8>(3.0)
               && scalarConstructorWorks<rocwmma::int32_t, 8>(3);
    }

    template <typename T>
    struct TestData
    {
        T     a[256];
        T     b[256];
        float result[256];
        bool  constructors;
    };

    template <typename T>
    __global__ void halfMma(TestData<T>* data)
    {
        if(threadIdx.x == 0)
            data->constructors = scalarConstructorsWork();

#if ROCWMMA_BLOCK_DIM_16_SUPPORTED
        using namespace rocwmma;
        fragment<matrix_a, 16, 16, 16, T, row_major> a;
        fragment<matrix_b, 16, 16, 16, T, col_major> b;
        fragment<accumulator, 16, 16, 16, float>     c;
        load_matrix_sync(a, data->a, 16);
        load_matrix_sync(b, data->b, 16);
        fill_fragment(c, 1.0f);
        mma_sync(c, a, b, c);
        store_matrix_sync(data->result, c, 16, mem_row_major);
#endif
    }

    template <typename T>
    void checkHalfMma(unsigned waveSize)
    {
        TestData<T>* raw = nullptr;
        ASSERT_EQ(hipMallocManaged(&raw, sizeof(TestData<T>)), hipSuccess);
        std::unique_ptr<TestData<T>, decltype(&hipFree)> data(raw, hipFree);
        for(unsigned i = 0; i < 256; ++i)
        {
            // A varies by row and column-major B by column. All results are exact.
            data->a[i]      = rocwmma::convert<T>(float(i / 16 + 1));
            data->b[i]      = rocwmma::convert<T>(float(i / 16 + 1));
            data->result[i] = -1.0f;
        }
        data->constructors = false;
        hipLaunchKernelGGL(halfMma<T>, dim3(1), dim3(waveSize), 0, 0, data.get());
        ASSERT_EQ(hipGetLastError(), hipSuccess);
        ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
        EXPECT_TRUE(data->constructors);
        for(unsigned i = 0; i < 256; ++i)
            EXPECT_EQ(data->result[i], float(16 * (i / 16 + 1) * (i % 16 + 1) + 1))
                << "element " << i;
    }

    // hipRTC supplies the HIP types itself. Use the base constructor directly so
    // this tests rocWMMA's specialization independently of HIP's wrapper traits.
    constexpr char rtcSource[] = R"(
// FIXME: Remove once ROCM-864 is resolved.
typedef signed char int8_t;
typedef unsigned char uint8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
#include <rocwmma/rocwmma.hpp>
extern "C" __global__ void halfVector(float* out)
{
    HIP_vector_base<rocwmma::hfloat16_t, 4> vec(__float2half(3.0f));
    out[0] = __half2float(vec.x);
    out[1] = __half2float(vec.y);
    out[2] = __half2float(vec.z);
    out[3] = __half2float(vec.w);
}
)";
}

TEST(HipNoHalfConversions, HostScalarConstructors)
{
    EXPECT_TRUE(scalarConstructorsWork());
}

TEST(HipNoHalfConversions, DeviceSupport)
{
    for(auto const* arch : {"gfx908", "gfx90a", "gfx942", "gfx950", "gfx942:sramecc+:xnack-"})
        EXPECT_TRUE(isSupportedDevice(arch, 64)) << arch;
    for(auto const* arch : {"gfx1100", "gfx1151", "gfx1170", "gfx1201", "gfx1251", "GFX1201"})
        EXPECT_TRUE(isSupportedDevice(arch, 32)) << arch;
    for(auto const* arch : {"", "gfx900", "gfx906", "gfx906:xnack-", "gfx1030", "gfx9420"})
        EXPECT_FALSE(isSupportedDevice(arch, 64)) << arch;
    EXPECT_FALSE(isSupportedDevice("gfx942", 16));
    EXPECT_FALSE(isSupportedDevice("gfx1201", 128));
}

TEST(HipNoHalfConversions, DeviceConstructorsAndMma)
{
    int  count  = 0;
    auto status = hipGetDeviceCount(&count);
    if(status == hipErrorNoDevice || (status == hipSuccess && count == 0))
        GTEST_SKIP() << "no ROCm-capable device";
    ASSERT_EQ(status, hipSuccess);

    int             device = 0;
    hipDeviceProp_t props{};
    ASSERT_EQ(hipGetDevice(&device), hipSuccess);
    ASSERT_EQ(hipGetDeviceProperties(&props, device), hipSuccess);
    if(!isSupportedDevice(props.gcnArchName, props.warpSize))
        GTEST_SKIP() << "unsupported host device: " << props.gcnArchName;

    checkHalfMma<rocwmma::float16_t>(props.warpSize);
    checkHalfMma<rocwmma::hfloat16_t>(props.warpSize);
}

TEST(HipNoHalfConversions, HipRtc)
{
    // Compile without a device, checking each flag independently and together.
    for(auto const* arch : {"gfx942", "gfx1201"})
    {
        for(unsigned flags = 0; flags < 4; ++flags)
        {
            SCOPED_TRACE(arch);
            SCOPED_TRACE(flags);
            hiprtcProgram program = nullptr;
            ASSERT_HIPRTC_SUCCESS(
                hiprtcCreateProgram(&program, rtcSource, "half_vector.cpp", 0, nullptr, nullptr));

            auto archArg = std::string("--offload-arch=") + arch;
            auto options = buildCompileOptions();
            options.push_back(archArg.c_str());
            if(flags & 1)
                options.push_back("-D__HIP_NO_HALF_CONVERSIONS__=1");
            if(flags & 2)
                options.push_back("-D__HIP_NO_HALF_OPERATORS__=1");

            EXPECT_HIPRTC_SUCCESS_COMPILE(
                program,
                hiprtcCompileProgram(program, static_cast<int>(options.size()), options.data()));
            ASSERT_HIPRTC_SUCCESS(hiprtcDestroyProgram(&program));
        }
    }
}
