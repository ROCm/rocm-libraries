// Copyright (c) 2019-2026 Advanced Micro Devices, Inc. All rights reserved.
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
// THE SOFTWARE.

#ifndef TEST_COMMON_HPP_
#define TEST_COMMON_HPP_

#include <hip/hip_runtime.h>

#include <cctype>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <random>
#include <string>
#include <vector>

// GoogleTest-compatible HIP_CHECK macro. FAIL is called to log the Google Test trace.
// The lambda is invoked immediately as assertions that generate a fatal failure can
// only be used in void-returning functions.
#define HIP_CHECK(condition)                                                                \
    {                                                                                       \
        hipError_t error = condition;                                                       \
        if(error != hipSuccess)                                                             \
        {                                                                                   \
            [error]()                                                                       \
                { FAIL() << "HIP error " << error << ": " << hipGetErrorString(error); }(); \
            exit(error);                                                                    \
        }                                                                                   \
    }

#define HIPRAND_CHECK(state) ASSERT_EQ(state, HIPRAND_STATUS_SUCCESS)

#define HIP_CHECK_NON_VOID(condition)         \
{                                    \
    hipError_t error = condition;    \
    if(error != hipSuccess){         \
        std::cout << "HIP error: " << error << " line: " << __LINE__ << std::endl; \
        exit(error); \
    } \
}

#ifdef _MSC_VER
inline bool use_hmm()
{
    char   buffer[2]{};
    size_t size;
    if(getenv_s(&size, buffer, "HIPRAND_USE_HMM") != 0)
    {
        return false;
    }
    return strcmp(buffer, "1") == 0;
}
#else
inline bool use_hmm()
{
    if(getenv("HIPRAND_USE_HMM") == nullptr)
    {
        return false;
    }

    if(strcmp(getenv("HIPRAND_USE_HMM"), "1") == 0)
    {
        return true;
    }
    return false;
}
#endif

// Helper for HMM allocations: if HMM is requested through
// setting environment variable HIPRAND_USE_HMM=1
template <class T>
hipError_t hipMallocHelper(T** devPtr, size_t size)
{
    if (use_hmm())
    {
        return hipMallocManaged((void**)devPtr, size);
    }
    else
    {
        return hipMalloc((void**)devPtr, size);
    }
    return hipSuccess;
}

namespace test_seed_detail
{

// Reads a seed list from the environment variable env_name. The value must be a single unsigned
// integer, or a comma-delimited list of unsigned integers (e.g. "123" or "123,456,789").
// Returns an empty vector if the variable is unset or empty. Terminates the process if the value
// cannot be parsed, so that a typo does not silently fall back to the default seeds.
inline std::vector<unsigned long long> read_fixed_seeds(const char* env_name)
{
#ifdef _MSC_VER
    char*  env = nullptr;
    size_t len = 0;
    if(_dupenv_s(&env, &len, env_name) != 0 || env == nullptr)
    {
        return {};
    }
    const std::string value(env);
    free(env);
#else
    const char* env = std::getenv(env_name);
    if(env == nullptr)
    {
        return {};
    }
    const std::string value(env);
#endif

    // An empty (or all-whitespace) value is treated the same as an unset variable.
    if(value.find_first_not_of(" \t") == std::string::npos)
    {
        return {};
    }

    std::vector<unsigned long long> result;
    size_t                          pos = 0;
    while(true)
    {
        const size_t comma = value.find(',', pos);
        const size_t end   = comma == std::string::npos ? value.size() : comma;

        // Trim surrounding whitespace.
        size_t token_begin = pos;
        size_t token_end   = end;
        while(token_begin < token_end
              && std::isspace(static_cast<unsigned char>(value[token_begin])))
        {
            ++token_begin;
        }
        while(token_end > token_begin
              && std::isspace(static_cast<unsigned char>(value[token_end - 1])))
        {
            --token_end;
        }
        const std::string token = value.substr(token_begin, token_end - token_begin);

        bool valid = !token.empty() && token.find_first_not_of("0123456789") == std::string::npos;
        unsigned long long seed = 0;
        if(valid)
        {
            errno = 0;
            seed  = std::strtoull(token.c_str(), nullptr, 10);
            valid = errno == 0;
        }
        if(!valid)
        {
            std::cerr << "ERROR: Invalid value \"" << value << "\" for environment variable "
                      << env_name
                      << ". Expected a single unsigned 64-bit integer or a comma-delimited list "
                         "of unsigned 64-bit integers."
                      << std::endl;
            std::exit(EXIT_FAILURE);
        }
        result.push_back(seed);

        if(comma == std::string::npos)
        {
            break;
        }
        pos = comma + 1;
    }

    std::cerr << "WARNING: Environment variable " << env_name
              << " is set. Tests that support it will use the following seed(s) instead of "
                 "their default seeds: ";
    for(size_t i = 0; i < result.size(); ++i)
    {
        std::cerr << (i == 0 ? "" : ", ") << result[i];
    }
    std::cerr << std::endl;
    return result;
}

} // namespace test_seed_detail

// Returns the seeds read from the HIPRAND_FIXED_SEED environment variable, or an empty vector if it
// is unset. A warning is printed the first time this is called with the variable set.
inline const std::vector<unsigned long long>& get_fixed_seeds()
{
    static const std::vector<unsigned long long> fixed_seeds
        = test_seed_detail::read_fixed_seeds("HIPRAND_FIXED_SEED");
    return fixed_seeds;
}

// Returns the first seed from HIPRAND_FIXED_SEED if it is set, or default_seed otherwise.
inline unsigned long long get_fixed_seed_or(const unsigned long long default_seed)
{
    const std::vector<unsigned long long>& fixed_seeds = get_fixed_seeds();
    return fixed_seeds.empty() ? default_seed : fixed_seeds[0];
}

// Use this instead of std::random_device{}() when seeding a generator in a test.
// Returns the first seed from HIPRAND_FIXED_SEED if it is set, or a random value otherwise.
inline unsigned long long get_random_device_seed()
{
    const std::vector<unsigned long long>& fixed_seeds = get_fixed_seeds();
    return fixed_seeds.empty() ? std::random_device{}() : fixed_seeds[0];
}

#endif // TEST_COMMON_HPP_
