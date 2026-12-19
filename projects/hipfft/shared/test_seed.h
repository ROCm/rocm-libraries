// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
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

#ifndef TEST_SEED_H
#define TEST_SEED_H

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <ctime>
#include <optional>
#include <random>
#include <string>

#include "environment.h"
#include "stable_hash.h"

struct test_seed
{
    size_t      value;
    std::string origin;
};

inline test_seed select_test_seed(std::optional<size_t> user_seed)
{
    if(user_seed)
        return {*user_seed, "--seed"};

    if(std::atol(rocfft_getenv("GTEST_TOTAL_SHARDS").c_str()) < 2)
        return {std::random_device()(), "std::random_device"};

    // every gtest shard generates the whole test list and runs a slice of it, hence a common seed
    std::string origin = "the UTC day";
    std::string run    = std::to_string(std::time(nullptr) / (24 * 60 * 60));
    for(const char* var : {"GITHUB_RUN_ID", "SLURM_ARRAY_JOB_ID"})
    {
        const auto id = rocfft_getenv(var);
        if(!id.empty())
        {
            origin = var;
            run    = id;
            break;
        }
    }

    uint64_t hash = 0;
    for(const unsigned char c : origin + '=' + run)
        hash = stable_hash(hash ^ c);
    return {static_cast<size_t>(hash), origin};
}

#endif // TEST_SEED_H
