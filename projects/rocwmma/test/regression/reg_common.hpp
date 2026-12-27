/*******************************************************************************
 *
 * MIT License
 *
 * Copyright (C) 2021-2026 Advanced Micro Devices, Inc. All rights reserved.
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
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 *
 *******************************************************************************/

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <string>
#include <system_error>
#include <vector>
#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif
#include "common.hpp"
#include "reference.hpp"

#ifndef ROCWMMA_TEST_REGRESSION_COMMON_HPP
#define ROCWMMA_TEST_REGRESSION_COMMON_HPP

// GTest-compatible error handling macros for HIP RTC
// Unlike the samples/common.hpp CHECK_HIPRTC_ERROR macro which calls exit(),
// these macros use GTest's ASSERT/EXPECT to allow proper test failure reporting

#define PRINT_COMPILE_LOG(hiprtcProgram)                                              \
    do                                                                                \
    {                                                                                 \
        size_t logSize;                                                               \
        hiprtcGetProgramLogSize(hiprtcProgram, &logSize);                             \
        if (logSize) {                                                                \
            std::string log(logSize, '\0');                                           \
            hiprtcGetProgramLog(hiprtcProgram, &log[0]);                              \
            std::cout << log << std::endl;                                            \
        }                                                                             \
    } while(0)

#define ASSERT_HIPRTC_SUCCESS_HELPER(hiprtcProgram, expression)                              \
    do                                                                                \
    {                                                                                 \
        hiprtcResult status = (expression);                                           \
        if (hiprtcProgram && status != HIPRTC_SUCCESS) PRINT_COMPILE_LOG(hiprtcProgram);               \
        ASSERT_EQ(status, HIPRTC_SUCCESS) << "hipRTC error: " << hiprtcGetErrorString(status) \
                                          << " at " << __FILE__ << ":" << __LINE__;   \
    } while(0)

#define EXPECT_HIPRTC_SUCCESS_HELPER(hiprtcProgram, expression)                              \
    do                                                                                \
    {                                                                                 \
        hiprtcResult status = (expression);                                           \
        if (hiprtcProgram && status != HIPRTC_SUCCESS) PRINT_COMPILE_LOG(hiprtcProgram);               \
        EXPECT_EQ(status, HIPRTC_SUCCESS) << "hipRTC error: " << hiprtcGetErrorString(status) \
                                          << " at " << __FILE__ << ":" << __LINE__;   \
    } while(0)

#define ASSERT_HIPRTC_SUCCESS_COMPILE(hiprtcProgram, expression)                              \
        ASSERT_HIPRTC_SUCCESS_HELPER(hiprtcProgram, expression)

#define ASSERT_HIPRTC_SUCCESS(expression) \
        ASSERT_HIPRTC_SUCCESS_HELPER(nullptr, expression)

#define EXPECT_HIPRTC_SUCCESS_COMPILE(hiprtcProgram, expression)                              \
        EXPECT_HIPRTC_SUCCESS_HELPER(hiprtcProgram, expression)

#define EXPECT_HIPRTC_SUCCESS(expression) \
        EXPECT_HIPRTC_SUCCESS_HELPER(nullptr, expression)

// ============================================================================
// Helper Functions
// ============================================================================

// Directory of the running test binary, or empty if it cannot be found.
static inline std::filesystem::path getTestBinaryDir()
{
    namespace fs = std::filesystem;
    std::error_code ec;
#if defined(_WIN32)
    std::wstring buffer(MAX_PATH, L'\0');
    while(true)
    {
        auto size = GetModuleFileNameW(nullptr, buffer.data(), static_cast<DWORD>(buffer.size()));
        if(size == 0)
            return {};
        if(size < buffer.size())
        {
            buffer.resize(size);
            break;
        }
        buffer.resize(buffer.size() * 2);
    }
    auto binary = fs::canonical(fs::path(buffer), ec);
#else
    auto binary = fs::canonical("/proc/self/exe", ec);
#endif
    return ec ? fs::path() : binary.parent_path();
}

// rocWMMA include directory of the headers under test, or empty if unknown.
//
// - Build tree: the binary runs from the directory CMake built it in, and
//   the source headers (ROCWMMA_TEST_SOURCE_INCLUDE_DIR) are under test.
// - Installed: <prefix>/bin/<binary> tests <prefix>/include.
static inline std::string getTestedRocwmmaIncludePath()
{
    namespace fs = std::filesystem;
    std::error_code ec;

    auto binaryDir = getTestBinaryDir();
    if(binaryDir.empty())
        return "";

#if defined(ROCWMMA_TEST_BUILD_DIR) && defined(ROCWMMA_TEST_SOURCE_INCLUDE_DIR)
    if(fs::equivalent(binaryDir, ROCWMMA_TEST_BUILD_DIR, ec))
        return ROCWMMA_TEST_SOURCE_INCLUDE_DIR;
#endif

    auto installed = fs::canonical(binaryDir / ".." / "include", ec);
    if(!ec && fs::exists(installed / "rocwmma" / "rocwmma.hpp", ec))
        return installed.string();

    return "";
}

// rocWMMA include search directories for hipRTC, highest precedence first:
// 1. ROCWMMA_INCLUDE_PATH (explicit override)
// 2. The headers under test (build-tree sources or the matching install)
// 3. System fallbacks: $ROCM_PATH/include, $HIP_PATH/include (set by the
//    Windows HIP SDK), then /opt/rocm/include on Linux
static inline std::vector<std::string> getRocwmmaIncludePaths()
{
    std::vector<std::string> paths;
    auto                     add = [&paths](std::string const& path) {
        if(!path.empty() && std::find(paths.begin(), paths.end(), path) == paths.end())
            paths.push_back(path);
    };

    if(const char* rocwmmaPath = std::getenv("ROCWMMA_INCLUDE_PATH"))
        add(rocwmmaPath);
    add(getTestedRocwmmaIncludePath());
    if(const char* rocmPath = std::getenv("ROCM_PATH"))
        add(std::string(rocmPath) + "/include");
    if(const char* hipPath = std::getenv("HIP_PATH"))
        add(std::string(hipPath) + "/include");
#if !defined(_WIN32)
    add("/opt/rocm/include");
#endif

    return paths;
}

// Build standard compilation options for HIP RTC
static inline std::vector<const char*> buildCompileOptions()
{
    static const std::vector<std::string> includeArgs = [] {
        std::vector<std::string> args;
        for(auto const& path : getRocwmmaIncludePaths())
            args.push_back("-I" + path);
        std::cout << "hipRTC rocWMMA include search order:";
        for(auto const& arg : args)
            std::cout << " " << arg;
        std::cout << std::endl;
        return args;
    }();

    std::vector<const char*> options;
    options.push_back("-D__HIP_PLATFORM_AMD__");
    options.push_back("--std=c++17");
    for(auto const& arg : includeArgs)
        options.push_back(arg.c_str());

    return options;
}

// CPU reference implementation for vector addition
static inline void vectorAddCPU(const int* a, const int* b, int* c, int n)
{
    for(int i = 0; i < n; i++)
    {
        c[i] = a[i] + b[i];
    }
}

// CPU reference implementation for vector multiplication
static inline void vectorMultiplyCPU(const float* a, const float* b, float* c, int n)
{
    for(int i = 0; i < n; i++)
    {
        c[i] = a[i] * b[i];
    }
}

// Host matrix data random initialization
template <typename DataT>
__host__ static inline void fillRand(DataT* mat, uint32_t m, uint32_t n)
{
    auto randInit = []() {
        srand(time(0));
        return 0u;
    };
    static auto init = randInit();
#pragma omp parallel for
    for(int i = 0; i < m; ++i)
    {
        auto rando = rand() % 5u;
        for(int j = 0; j < n; j++)
        {
            // Assign random integer values within 0-64, alternating
            // sign if the value is a multiple of 3
            auto value     = (rando + j) % 5u;
            mat[i * n + j] = ((value % 3u == 0u) && rocwmma::is_signed<DataT>::value)
                                 ? -static_cast<DataT>(value)
                                 : static_cast<DataT>(value);
        }
    }
}

// HIP Host function to retrieve the warp size
enum hipWarpSize_t : uint32_t
{
    Wave32 = 32,
    Wave64 = 64,
    UNSUPPORTED_WARP_SIZE,
};

static inline uint32_t getWarpSize()
{
    hipDevice_t     mHandle;
    hipDeviceProp_t mProps;
    uint32_t        mWarpSize = hipWarpSize_t::UNSUPPORTED_WARP_SIZE;

    CHECK_HIP_ERROR(hipGetDevice(&mHandle));
    CHECK_HIP_ERROR(hipGetDeviceProperties(&mProps, mHandle));

    switch(mProps.warpSize)
    {
    case hipWarpSize_t::Wave32:
    case hipWarpSize_t::Wave64:
        mWarpSize = mProps.warpSize;
    default:;
    }

    if(mWarpSize == hipWarpSize_t::UNSUPPORTED_WARP_SIZE)
    {
        std::cerr << "Cannot proceed: unsupported warp sizev detected. Exiting." << std::endl;
        exit(EXIT_FAILURE);
    }

    return mWarpSize;
}

#endif // ROCWMMA_TEST_REGRESSION_COMMON_HPP
