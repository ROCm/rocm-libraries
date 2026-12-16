// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include "compilation/CompileCounters.hpp"
#include "compilation/HiprtcKernelCompiler.hpp"
#include "device/ScopedDevice.hpp"
#include <hipdnn_test_sdk/utilities/TestUtilities.hpp>

#include <gtest/gtest.h>
#include <hip/hip_runtime_api.h>

#include <string>
#include <vector>

namespace hip_kernel_provider::compilation
{
namespace
{

TEST(TestHiprtcKernelCompiler, InvalidParams)
{
    SKIP_IF_NO_DEVICES();

    const HiprtcKernelCompiler compiler;
    EXPECT_THROW(compiler.compile("invalid.cpp", {"-O3", "-DFLOAT=float"}),
                 hipdnn_plugin_sdk::HipdnnPluginException);
}

TEST(TestHiprtcKernelCompiler, ValidParams)
{
    SKIP_IF_NO_DEVICES();

    const HiprtcKernelCompiler compiler;
    const auto& cache = HiprtcKernelCompiler::moduleCache();
    EXPECT_EQ(cache.size(), 0);

    const auto result = compiler.compile("vector_add.cpp", {"-O3", "-DFLOAT=float"});
    EXPECT_NE(result, nullptr);

    // Loaded on the current device, the one the caller read its properties from.
    int currentDevice = -1;
    ASSERT_EQ(hipSuccess, hipGetDevice(&currentDevice));
    EXPECT_EQ(cache.size(), 1);
    EXPECT_TRUE(cache.contains("vector_add.cpp", {"-O3", "-DFLOAT=float"}, currentDevice));
}

// Which device a compile is made under: the current one, or a second device made current.
struct CompileDeviceCase
{
    const char* name;
    int ordinal;
};

class TestGpuHiprtcKernelCompilerDevice : public ::testing::TestWithParam<CompileDeviceCase>
{
};

// A compile loads its program on the current device and caches it under that ordinal, so
// the program's kernels are bound there and another device gets its own entry.
TEST_P(TestGpuHiprtcKernelCompilerDevice, LoadsOnTheCurrentDeviceAndCachesItsOrdinal)
{
    SKIP_IF_NO_DEVICES();

    const int ordinal = GetParam().ordinal;
    int count = 0;
    ASSERT_EQ(hipSuccess, hipGetDeviceCount(&count));
    if(ordinal >= count)
    {
        GTEST_SKIP() << "needs device " << ordinal;
    }

    // Restores the caller's device on every exit, a failed assertion included.
    const device::ScopedDevice onOrdinal(ordinal);
    ASSERT_TRUE(onOrdinal.bound());

    // A define no other test or case uses, so the cache entries checked below are this
    // case's own: the module cache is process-wide.
    const std::vector<std::string> options{
        "-O3", "-DFLOAT=float", "-DCOMPILE_DEVICE_TEST=" + std::to_string(ordinal)};
    const HiprtcKernelCompiler compiler;
    const auto program = compiler.compile("vector_add.cpp", options);
    ASSERT_NE(program, nullptr);
    EXPECT_NE(program->getKernel("vector_add"), nullptr);

    EXPECT_TRUE(HiprtcKernelCompiler::moduleCache().contains("vector_add.cpp", options, ordinal));
    for(int other = 0; other < count; ++other)
    {
        if(other != ordinal)
        {
            EXPECT_FALSE(
                HiprtcKernelCompiler::moduleCache().contains("vector_add.cpp", options, other))
                << "device " << other << " was given a module it never loaded";
        }
    }
}

INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuHiprtcKernelCompilerDevice,
                         ::testing::Values(CompileDeviceCase{"FirstDevice", 0},
                                           CompileDeviceCase{"SecondDevice", 1}),
                         [](const ::testing::TestParamInfo<CompileDeviceCase>& info) {
                             return std::string(info.param.name);
                         });

// A program that fails to build is compiled once: the cache's own failure is what the caller
// sees, naming the program and carrying HIPRTC's log.
TEST(TestHiprtcKernelCompiler, AFailingProgramCompilesOnceAndThrowsItsOwnError)
{
    SKIP_IF_NO_DEVICES();

    const HiprtcKernelCompiler compiler;
    const auto before = compileCounters().compileFailures;
    try
    {
        // vector_add.cpp needs FLOAT defined.
        static_cast<void>(compiler.compile("vector_add.cpp", {"-O3", "-DFAILS_ONCE=1"}));
        ADD_FAILURE() << "the compile did not fail";
    }
    catch(const hipdnn_plugin_sdk::HipdnnPluginException& error)
    {
        EXPECT_NE(std::string(error.what()).find("hiprtcCompileProgram failed for vector_add.cpp"),
                  std::string::npos)
            << error.what();
    }
    EXPECT_EQ(compileCounters().compileFailures - before, 1u);
    EXPECT_FALSE(HiprtcKernelCompiler::moduleCache().contains(
        "vector_add.cpp", {"-O3", "-DFAILS_ONCE=1"}, device::currentDeviceOrdinal()));
}

} // namespace
} // namespace hip_kernel_provider::compilation
