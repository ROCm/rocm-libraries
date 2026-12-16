// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>

#include "compilation/Kernel.hpp"
#include "compilation/LaunchLimits.hpp"
#include "compilation/Program.hpp"

#include <hipdnn_data_sdk/utilities/CacheRoot.hpp>
#include <hipdnn_plugin_sdk/PluginException.hpp>
#include <hipdnn_test_sdk/utilities/ScopedEnvironmentVariableSetter.hpp>
#include <hipdnn_test_sdk/utilities/ScopedTestCacheDir.hpp>
#include <hipdnn_test_sdk/utilities/TestUtilities.hpp>

#include <array>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <string>
#include <tuple>
#include <type_traits>
#include <vector>

using namespace hip_kernel_provider;
using namespace hip_kernel_provider::compilation;

TEST(TestProgram, CompilesAndGetsKernel)
{
    SKIP_IF_NO_DEVICES();

    const Program program("vector_add.cpp", {"-O3", "-DFLOAT=float"});
    hipFunction_t kernel = program.getKernel("vector_add");
    EXPECT_NE(nullptr, kernel);
}

TEST(TestProgram, InvalidProgramName)
{
    SKIP_IF_NO_DEVICES();
    EXPECT_THROW(Program("bad_filename.cpp", {"-O3", "-DFLOAT=float"}),
                 hipdnn_plugin_sdk::HipdnnPluginException);
}

TEST(TestProgram, CompileFails)
{
    SKIP_IF_NO_DEVICES();

    // Missing "TYPE" macro definition
    EXPECT_THROW(Program("vector_add.cpp", {"-O3"}), hipdnn_plugin_sdk::HipdnnPluginException);
}

namespace
{

/// The code objects the hipRTC cache holds under the current cache root.
std::vector<std::filesystem::path> cachedCodeObjects()
{
    std::vector<std::filesystem::path> files;
    const auto root = hipdnn_data_sdk::utilities::cacheRoot();
    const auto directory = root / "hip-kernel-provider" / "hiprtc";
    std::error_code error;
    if(root.empty() || !std::filesystem::is_directory(directory, error))
    {
        return files;
    }
    for(const auto& entry : std::filesystem::directory_iterator(directory))
    {
        if(entry.path().extension() == ".co")
        {
            files.push_back(entry.path());
        }
    }
    return files;
}

} // namespace

TEST(TestGpuProgramCache, StoresOneCodeObjectPerSourceAndOptions)
{
    SKIP_IF_NO_DEVICES();
    const hipdnn_test_sdk::utilities::ScopedTestCacheDir cacheDir(
        "program-cache", hipdnn_test_sdk::utilities::ScopedTestCacheDir::Scope::TEST);

    const Program first("vector_add.cpp", {"-O3", "-DFLOAT=float"});
    ASSERT_EQ(cachedCodeObjects().size(), 1u);

    // The same inputs reuse the entry; different options make their own.
    const Program again("vector_add.cpp", {"-O3", "-DFLOAT=float"});
    EXPECT_NE(again.getKernel("vector_add"), nullptr);
    EXPECT_EQ(cachedCodeObjects().size(), 1u);

    const Program other("vector_add.cpp", {"-O2", "-DFLOAT=float"});
    EXPECT_EQ(cachedCodeObjects().size(), 2u);
}

TEST(TestGpuProgramCache, RecompilesOverACorruptEntry)
{
    SKIP_IF_NO_DEVICES();
    const hipdnn_test_sdk::utilities::ScopedTestCacheDir cacheDir(
        "program-cache-corrupt", hipdnn_test_sdk::utilities::ScopedTestCacheDir::Scope::TEST);

    {
        const Program first("vector_add.cpp", {"-O3", "-DFLOAT=float"});
    }
    const auto files = cachedCodeObjects();
    ASSERT_EQ(files.size(), 1u);
    const auto size = std::filesystem::file_size(files[0]);
    {
        std::ofstream corrupt(files[0], std::ios::binary | std::ios::trunc);
        corrupt << "not a code object";
    }

    const Program rebuilt("vector_add.cpp", {"-O3", "-DFLOAT=float"});
    EXPECT_NE(rebuilt.getKernel("vector_add"), nullptr);
    EXPECT_EQ(std::filesystem::file_size(files[0]), size);
}

// A truncated entry and one with a changed byte inside the code object both read as corrupt:
// the program is recompiled and the entry restored, rather than the damaged bytes loaded.
TEST(TestGpuProgramCache, RecompilesOverATruncatedOrFlippedEntry)
{
    SKIP_IF_NO_DEVICES();
    const hipdnn_test_sdk::utilities::ScopedTestCacheDir cacheDir(
        "program-cache-damaged", hipdnn_test_sdk::utilities::ScopedTestCacheDir::Scope::TEST);

    {
        const Program first("vector_add.cpp", {"-O3", "-DFLOAT=float"});
    }
    const auto files = cachedCodeObjects();
    ASSERT_EQ(files.size(), 1u);
    const auto readAll = [](const std::filesystem::path& path) {
        std::ifstream file(path, std::ios::binary);
        return std::vector<char>((std::istreambuf_iterator<char>(file)),
                                 std::istreambuf_iterator<char>());
    };
    const auto writeAll = [](const std::filesystem::path& path, const std::vector<char>& bytes) {
        std::ofstream file(path, std::ios::binary | std::ios::trunc);
        file.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    };
    const auto original = readAll(files[0]);
    ASSERT_GT(original.size(), 256u);

    const auto half = static_cast<std::ptrdiff_t>(original.size() / 2);
    writeAll(files[0], std::vector<char>(original.begin(), original.begin() + half));
    {
        const Program rebuilt("vector_add.cpp", {"-O3", "-DFLOAT=float"});
        EXPECT_NE(rebuilt.getKernel("vector_add"), nullptr);
    }
    EXPECT_EQ(readAll(files[0]), original);

    auto flipped = original;
    flipped[flipped.size() - 64] = static_cast<char>(flipped[flipped.size() - 64] ^ 0x01);
    writeAll(files[0], flipped);
    {
        const Program rebuilt("vector_add.cpp", {"-O3", "-DFLOAT=float"});
        EXPECT_NE(rebuilt.getKernel("vector_add"), nullptr);
    }
    EXPECT_EQ(readAll(files[0]), original);
}

// The test hook fails a matching program with a real HIPRTC error, ahead of any cache entry,
// and leaves the cache untouched.
TEST(TestGpuProgramCache, InjectedCompileFailureBypassesTheCache)
{
    SKIP_IF_NO_DEVICES();
    const hipdnn_test_sdk::utilities::ScopedTestCacheDir cacheDir(
        "program-cache-injected", hipdnn_test_sdk::utilities::ScopedTestCacheDir::Scope::TEST);
    {
        const Program first("vector_add.cpp", {"-O3", "-DFLOAT=float"});
    }
    ASSERT_EQ(cachedCodeObjects().size(), 1u);

    {
        const hipdnn_test_sdk::utilities::ScopedEnvironmentVariableSetter inject(
            TEST_FAIL_COMPILE_ENV, "vector_add");
        try
        {
            const Program failed("vector_add.cpp", {"-O3", "-DFLOAT=float"});
            ADD_FAILURE() << "the injected failure did not fail the compile";
        }
        catch(const hipdnn_plugin_sdk::HipdnnPluginException& error)
        {
            EXPECT_NE(std::string(error.what()).find("compile failure injected by"),
                      std::string::npos)
                << error.what();
        }
        // A name the pattern does not match compiles.
        const hipdnn_test_sdk::utilities::ScopedEnvironmentVariableSetter other(
            TEST_FAIL_COMPILE_ENV, "some_other_program");
        const Program compiled("vector_add.cpp", {"-O3", "-DFLOAT=float"});
        EXPECT_NE(compiled.getKernel("vector_add"), nullptr);
    }
    EXPECT_EQ(cachedCodeObjects().size(), 1u);
}

// With HIPRTC disabled a program the disk cache holds still loads, and any other fails with
// NOT_APPLICABLE rather than compiling.
TEST(TestGpuProgramCache, WithHiprtcDisabledACachedProgramLoadsAndAMissDeclines)
{
    SKIP_IF_NO_DEVICES();
    const hipdnn_test_sdk::utilities::ScopedTestCacheDir cacheDir(
        "program-cache-no-hiprtc", hipdnn_test_sdk::utilities::ScopedTestCacheDir::Scope::TEST);
    {
        const hipdnn_test_sdk::utilities::ScopedEnvironmentVariableSetter disabled(
            DISABLE_HIPRTC_ENV, "1");
        try
        {
            const Program missing("vector_add.cpp", {"-O3", "-DFLOAT=float"});
            ADD_FAILURE() << "a program with no cache entry was built with HIPRTC disabled";
        }
        catch(const hipdnn_plugin_sdk::HipdnnPluginException& error)
        {
            EXPECT_EQ(error.getStatus(), HIPDNN_PLUGIN_STATUS_NOT_APPLICABLE);
            EXPECT_NE(std::string(error.what()).find(DISABLE_HIPRTC_ENV), std::string::npos)
                << error.what();
        }
        EXPECT_TRUE(cachedCodeObjects().empty());
    }
    {
        const Program compiled("vector_add.cpp", {"-O3", "-DFLOAT=float"});
    }
    ASSERT_EQ(cachedCodeObjects().size(), 1u);
    const hipdnn_test_sdk::utilities::ScopedEnvironmentVariableSetter disabled(DISABLE_HIPRTC_ENV,
                                                                               "1");
    const Program cached("vector_add.cpp", {"-O3", "-DFLOAT=float"});
    EXPECT_NE(cached.getKernel("vector_add"), nullptr);
}

TEST(TestKernel, LaunchesVectorAdd)
{
    SKIP_IF_NO_DEVICES();

    constexpr int N = 256;

    // Allocate and initialize
    float* devA = nullptr;
    float* devB = nullptr;
    float* devC = nullptr;
    ASSERT_EQ(hipSuccess, hipMalloc(&devA, N * sizeof(float)));
    ASSERT_EQ(hipSuccess, hipMalloc(&devB, N * sizeof(float)));
    ASSERT_EQ(hipSuccess, hipMalloc(&devC, N * sizeof(float)));

    std::vector<float> hostA(N, 1.0f);
    std::vector<float> hostB(N, 2.0f);
    std::vector<float> hostC(N);

    ASSERT_EQ(hipSuccess, hipMemcpy(devA, hostA.data(), N * sizeof(float), hipMemcpyHostToDevice));
    ASSERT_EQ(hipSuccess, hipMemcpy(devB, hostB.data(), N * sizeof(float), hipMemcpyHostToDevice));

    // Launch kernel
    const Program program("vector_add.cpp", {"-O3", "-DFLOAT=float"});
    Kernel kernel(program, "vector_add");
    kernel.setBlockSize(256);
    kernel.setGridSize(1);
    kernel.launch(nullptr, devA, devB, devC, N);

    ASSERT_EQ(hipSuccess, hipDeviceSynchronize());
    ASSERT_EQ(hipSuccess, hipMemcpy(hostC.data(), devC, N * sizeof(float), hipMemcpyDeviceToHost));

    // Verify
    EXPECT_FLOAT_EQ(3.0f, hostC[0]);
    EXPECT_FLOAT_EQ(3.0f, hostC[N - 1]);

    ASSERT_EQ(hipSuccess, hipFree(devA));
    ASSERT_EQ(hipSuccess, hipFree(devB));
    ASSERT_EQ(hipSuccess, hipFree(devC));
}

namespace
{

void freeDeviceBuffer(float* buffer)
{
    EXPECT_EQ(hipSuccess, hipFree(buffer));
}

void destroyStream(hipStream_t stream)
{
    EXPECT_EQ(hipSuccess, hipStreamDestroy(stream));
}

class TestKernelDeviceBinding : public ::testing::Test
{
protected:
    static constexpr int N = 256;

    void SetUp() override
    {
        SKIP_IF_NO_DEVICES();
        ASSERT_EQ(hipSuccess, hipGetDeviceCount(&_deviceCount));
        ASSERT_EQ(hipSuccess, hipGetDevice(&_moduleDevice));

        for(auto* buffer : {&_a, &_b, &_c})
        {
            float* allocation = nullptr;
            const hipError_t status = hipMalloc(&allocation, N * sizeof(float));
            buffer->reset(allocation);
            ASSERT_EQ(hipSuccess, status);
        }
        const std::vector<float> hostA(N, 1.0f);
        const std::vector<float> hostB(N, 2.0f);
        ASSERT_EQ(hipSuccess,
                  hipMemcpy(_a.get(), hostA.data(), N * sizeof(float), hipMemcpyHostToDevice));
        ASSERT_EQ(hipSuccess,
                  hipMemcpy(_b.get(), hostB.data(), N * sizeof(float), hipMemcpyHostToDevice));
        ASSERT_EQ(hipSuccess, hipMemset(_c.get(), 0, N * sizeof(float)));
        ASSERT_EQ(hipSuccess, hipDeviceSynchronize());
        _program = std::make_unique<Program>("vector_add.cpp",
                                             std::vector<std::string>{"-O3", "-DFLOAT=float"});
    }

    ~TestKernelDeviceBinding() override
    {
        // The fixture owns every HIP resource and restores the device captured in SetUp,
        // including when a fatal assertion or exception interrupts a cross-device test.
        if(_stream)
        {
            EXPECT_EQ(hipSuccess, hipSetDevice(_streamDevice));
            EXPECT_EQ(hipSuccess, hipDeviceSynchronize());
            _stream.reset();
        }
        if(_moduleDevice >= 0)
        {
            EXPECT_EQ(hipSuccess, hipSetDevice(_moduleDevice));
            EXPECT_EQ(hipSuccess, hipDeviceSynchronize());
            _program.reset();
            _a.reset();
            _b.reset();
            _c.reset();
        }
    }

    void createStream(int ordinal)
    {
        ASSERT_EQ(hipSuccess, hipSetDevice(ordinal));
        _streamDevice = ordinal;
        hipStream_t stream = nullptr;
        const hipError_t status = hipStreamCreate(&stream);
        _stream.reset(stream);
        ASSERT_EQ(hipSuccess, status);
    }

    void expectOutput(float expected)
    {
        ASSERT_EQ(hipSuccess, hipSetDevice(_moduleDevice));
        ASSERT_EQ(hipSuccess, hipDeviceSynchronize());
        std::vector<float> output(N);
        ASSERT_EQ(hipSuccess,
                  hipMemcpy(output.data(), _c.get(), N * sizeof(float), hipMemcpyDeviceToHost));
        for(std::size_t i = 0; i < output.size(); ++i)
        {
            EXPECT_FLOAT_EQ(expected, output[i]) << "element " << i;
        }
    }

    int _deviceCount = 0;
    int _moduleDevice = -1;
    int _streamDevice = -1;
    std::unique_ptr<Program> _program;
    std::unique_ptr<float, decltype(&freeDeviceBuffer)> _a{nullptr, freeDeviceBuffer};
    std::unique_ptr<float, decltype(&freeDeviceBuffer)> _b{nullptr, freeDeviceBuffer};
    std::unique_ptr<float, decltype(&freeDeviceBuffer)> _c{nullptr, freeDeviceBuffer};
    std::unique_ptr<std::remove_pointer_t<hipStream_t>, decltype(&destroyStream)> _stream{
        nullptr, destroyStream};
};

enum class StreamKind
{
    NULL_STREAM,
    LEGACY,
    PER_THREAD,
    CONCRETE
};

class TestKernelStreamDeviceBinding
    : public TestKernelDeviceBinding,
      public ::testing::WithParamInterface<std::tuple<StreamKind, bool>>
{
};

TEST_P(TestKernelStreamDeviceBinding, LaunchesOnModuleDeviceAndRestoresCaller)
{
    const auto [kind, differentCurrentDevice] = GetParam();
    if(differentCurrentDevice && _deviceCount < 2)
    {
        GTEST_SKIP() << "cross-device launches require two devices";
    }

    hipStream_t stream = nullptr;
    switch(kind)
    {
    case StreamKind::NULL_STREAM:
        break;
    case StreamKind::LEGACY:
        stream = hipStreamLegacy;
        break;
    case StreamKind::PER_THREAD:
        stream = hipStreamPerThread;
        break;
    case StreamKind::CONCRETE:
        ASSERT_NO_FATAL_FAILURE(createStream(_moduleDevice));
        stream = _stream.get();
        break;
    default:
        FAIL() << "unknown stream kind";
    }

    Kernel kernel(_program->getKernel("vector_add"), "vector_add", _moduleDevice);
    kernel.setBlockSize(N);
    kernel.setGridSize(1);
    const int callerDevice
        = differentCurrentDevice ? (_moduleDevice + 1) % _deviceCount : _moduleDevice;
    ASSERT_EQ(hipSuccess, hipSetDevice(callerDevice));

    int afterLaunch = -1;
    kernel.launch(stream, _a.get(), _b.get(), _c.get(), N);
    ASSERT_EQ(hipSuccess, hipGetDevice(&afterLaunch));
    EXPECT_EQ(callerDevice, afterLaunch);
    expectOutput(3.0f);
}

INSTANTIATE_TEST_SUITE_P(StreamKinds,
                         TestKernelStreamDeviceBinding,
                         ::testing::Combine(::testing::Values(StreamKind::NULL_STREAM,
                                                              StreamKind::LEGACY,
                                                              StreamKind::PER_THREAD,
                                                              StreamKind::CONCRETE),
                                            ::testing::Bool()));

TEST_F(TestKernelDeviceBinding, RejectsAConcreteStreamFromAnotherDevice)
{
    if(_deviceCount < 2)
    {
        GTEST_SKIP() << "foreign-stream rejection requires two devices";
    }
    const int peerDevice = (_moduleDevice + 1) % _deviceCount;
    Kernel kernel(_program->getKernel("vector_add"), "vector_add", _moduleDevice);
    kernel.setBlockSize(N);
    kernel.setGridSize(1);
    ASSERT_NO_FATAL_FAILURE(createStream(peerDevice));

    int afterLaunch = -1;
    EXPECT_THROW(kernel.launch(_stream.get(), _a.get(), _b.get(), _c.get(), N),
                 hipdnn_plugin_sdk::HipdnnPluginException);
    ASSERT_EQ(hipSuccess, hipGetDevice(&afterLaunch));
    EXPECT_EQ(peerDevice, afterLaunch);
    ASSERT_EQ(hipSuccess, hipSetDevice(peerDevice));
    ASSERT_EQ(hipSuccess, hipDeviceSynchronize());
    expectOutput(0.0f);
}

TEST_F(TestKernelDeviceBinding, RefusesALaunchItCannotBindTheDeviceFor)
{
    // The loaded function and buffers are valid; only the requested ordinal is invalid.
    Kernel kernel(_program->getKernel("vector_add"), "vector_add", _deviceCount);
    kernel.setBlockSize(N);
    kernel.setGridSize(1);

    int afterLaunch = -1;
    EXPECT_THROW(kernel.launch(nullptr, _a.get(), _b.get(), _c.get(), N),
                 hipdnn_plugin_sdk::HipdnnPluginException);
    const hipError_t deviceStatus = hipGetDevice(&afterLaunch);

    // A refused hipSetDevice leaves both HIP error slots populated.
    static_cast<void>(hipGetLastError());
    static_cast<void>(hipExtGetLastError());
    ASSERT_EQ(hipSuccess, deviceStatus);
    EXPECT_EQ(_moduleDevice, afterLaunch);
    expectOutput(0.0f);
}

// Which stream a kernel built from a peer device's Program is launched on while device 0
// is current: the null stream, which the kernel's bind makes the peer's, or a concrete
// stream of device 0, which it must refuse.
struct ProgramKernelCase
{
    const char* name;
    bool callerDeviceStream;
};

/// A Program loaded on device 1 while device 0 is current, and the buffers its kernel
/// writes, on device 1. Only Program's own bind puts the module on device 1, and only
/// Kernel(const Program&, ...) carrying the Program's ordinal launches it there.
class TestGpuKernelProgramDevice : public ::testing::TestWithParam<ProgramKernelCase>
{
protected:
    static constexpr int N = 256;
    static constexpr int PEER = 1;

    void SetUp() override
    {
        SKIP_IF_NO_DEVICES();
        ASSERT_EQ(hipSuccess, hipGetDevice(&_callerDevice));
        int devices = 0;
        ASSERT_EQ(hipSuccess, hipGetDeviceCount(&devices));
        if(devices < 2)
        {
            GTEST_SKIP() << "needs a second device";
        }

        ASSERT_EQ(hipSuccess, hipSetDevice(PEER));
        for(auto* buffer : {&_a, &_b, &_c})
        {
            float* allocation = nullptr;
            const hipError_t status = hipMalloc(&allocation, N * sizeof(float));
            buffer->reset(allocation);
            ASSERT_EQ(hipSuccess, status);
        }
        const std::vector<float> hostA(N, 1.0f);
        const std::vector<float> hostB(N, 2.0f);
        ASSERT_EQ(hipSuccess,
                  hipMemcpy(_a.get(), hostA.data(), N * sizeof(float), hipMemcpyHostToDevice));
        ASSERT_EQ(hipSuccess,
                  hipMemcpy(_b.get(), hostB.data(), N * sizeof(float), hipMemcpyHostToDevice));
        ASSERT_EQ(hipSuccess, hipMemset(_c.get(), 0, N * sizeof(float)));
        ASSERT_EQ(hipSuccess, hipDeviceSynchronize());

        // Compiled for the peer's architecture, then loaded with device 0 current.
        hipDeviceProp_t properties{};
        ASSERT_EQ(hipSuccess, hipGetDeviceProperties(&properties, PEER));
        const auto binary = Program::compileBinary(
            "vector_add.cpp",
            {"-O3", "-DFLOAT=float", "--offload-arch=" + std::string(properties.gcnArchName)});
        ASSERT_EQ(hipSuccess, hipSetDevice(0));
        _program = std::make_unique<Program>("vector_add.cpp", binary, PEER);
    }

    void TearDown() override
    {
        if(_callerDevice < 0)
        {
            return;
        }
        if(_stream)
        {
            EXPECT_EQ(hipSuccess, hipSetDevice(0));
            EXPECT_EQ(hipSuccess, hipStreamSynchronize(_stream.get()));
            _stream.reset();
        }
        if(_a)
        {
            EXPECT_EQ(hipSuccess, hipSetDevice(PEER));
            EXPECT_EQ(hipSuccess, hipDeviceSynchronize());
        }
        _program.reset();
        _a.reset();
        _b.reset();
        _c.reset();
        EXPECT_EQ(hipSuccess, hipSetDevice(_callerDevice));
    }

    void expectOutput(float expected)
    {
        ASSERT_EQ(hipSuccess, hipSetDevice(PEER));
        ASSERT_EQ(hipSuccess, hipDeviceSynchronize());
        std::vector<float> output(N);
        ASSERT_EQ(hipSuccess,
                  hipMemcpy(output.data(), _c.get(), N * sizeof(float), hipMemcpyDeviceToHost));
        for(std::size_t i = 0; i < output.size(); ++i)
        {
            EXPECT_FLOAT_EQ(expected, output[i]) << "element " << i;
        }
    }

    int _callerDevice = -1;
    std::unique_ptr<Program> _program;
    std::unique_ptr<float, decltype(&freeDeviceBuffer)> _a{nullptr, freeDeviceBuffer};
    std::unique_ptr<float, decltype(&freeDeviceBuffer)> _b{nullptr, freeDeviceBuffer};
    std::unique_ptr<float, decltype(&freeDeviceBuffer)> _c{nullptr, freeDeviceBuffer};
    std::unique_ptr<std::remove_pointer_t<hipStream_t>, decltype(&destroyStream)> _stream{
        nullptr, destroyStream};
};

TEST_P(TestGpuKernelProgramDevice, LaunchesOnTheProgramDevice)
{
    Kernel kernel(*_program, "vector_add");
    kernel.setBlockSize(N);
    kernel.setGridSize(1);

    hipStream_t stream = nullptr;
    if(GetParam().callerDeviceStream)
    {
        hipStream_t created = nullptr;
        const hipError_t status = hipStreamCreate(&created);
        _stream.reset(created);
        ASSERT_EQ(hipSuccess, status);
        stream = created;
    }

    int beforeLaunch = -1;
    ASSERT_EQ(hipSuccess, hipGetDevice(&beforeLaunch));
    ASSERT_EQ(0, beforeLaunch);

    if(GetParam().callerDeviceStream)
    {
        try
        {
            kernel.launch(stream, _a.get(), _b.get(), _c.get(), N);
            ADD_FAILURE() << "a stream of device 0 was accepted for a kernel on device " << PEER;
        }
        catch(const hipdnn_plugin_sdk::HipdnnPluginException& error)
        {
            // The refusal names the Program's device, so the kernel took its ordinal from it.
            const std::string what = error.what();
            EXPECT_NE(what.find("was loaded on device " + std::to_string(PEER)), std::string::npos)
                << what;
        }
    }
    else
    {
        kernel.launch(stream, _a.get(), _b.get(), _c.get(), N);
    }

    int afterLaunch = -1;
    ASSERT_EQ(hipSuccess, hipGetDevice(&afterLaunch));
    EXPECT_EQ(0, afterLaunch) << "the launch's device switch leaked into the caller";
    expectOutput(GetParam().callerDeviceStream ? 0.0f : 3.0f);
}

INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuKernelProgramDevice,
                         ::testing::Values(ProgramKernelCase{"NullStream", false},
                                           ProgramKernelCase{"CallerDeviceStream", true}),
                         [](const ::testing::TestParamInfo<ProgramKernelCase>& info) {
                             return std::string(info.param.name);
                         });

TEST(TestKernelLaunchLimit, RefusesAGridPastOneAxisBeforeAnyHipCall)
{
    // 2^22 workgroups x 1024 threads = 2^32 work-items on one axis; the other two stay at 1 x 1.
    // The refusal comes before the device binding and hipModuleLaunchKernel, so a Kernel with
    // no function and no device throws it host-only.
    constexpr unsigned int GRID = 1U << 22;
    constexpr unsigned int BLOCK = 1024;
    constexpr std::array<char, 3> AXES = {'x', 'y', 'z'};
    for(std::size_t axis = 0; axis < AXES.size(); ++axis)
    {
        Kernel kernel(nullptr, "k", Kernel::NO_DEVICE);
        kernel.setBlockSize(axis == 0 ? BLOCK : 1, axis == 1 ? BLOCK : 1, axis == 2 ? BLOCK : 1);
        kernel.setGridSize(axis == 0 ? GRID : 1, axis == 1 ? GRID : 1, axis == 2 ? GRID : 1);
        try
        {
            kernel.launch(nullptr);
            FAIL() << "expected axis " << AXES[axis] << " to be refused";
        }
        catch(const hipdnn_plugin_sdk::HipdnnPluginException& error)
        {
            const std::string what = error.what();
            EXPECT_EQ(error.getStatus(), HIPDNN_PLUGIN_STATUS_BAD_PARAM) << what;
            EXPECT_NE(what.find("kernel 'k'"), std::string::npos) << what;
            EXPECT_NE(what.find(std::string("axis ") + AXES[axis] + ","), std::string::npos)
                << what;
            EXPECT_NE(what.find("grid 4194304 x block 1024"), std::string::npos) << what;
        }
    }
}

TEST(TestLaunchLimits, LaunchAxisFitsPinsTheBoundary)
{
    EXPECT_TRUE(launchAxisFits((1 << 22) - 1, 1024));
    EXPECT_TRUE(launchAxisFits(4294967295LL, 1));
    EXPECT_FALSE(launchAxisFits(1 << 22, 1024));
    EXPECT_FALSE(launchAxisFits(4294967296LL, 1));
    EXPECT_FALSE(launchAxisFits(-1, 1));
    EXPECT_FALSE(launchAxisFits(1, 0));
}

} // namespace
