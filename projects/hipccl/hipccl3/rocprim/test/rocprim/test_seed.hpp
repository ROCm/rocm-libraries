// Copyright (c) 2020-2026 Advanced Micro Devices, Inc. All rights reserved.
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

#ifndef TEST_SEED_HPP_
#define TEST_SEED_HPP_

#include <cctype>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include "../../common/utils.hpp"

using engine_type = std::default_random_engine;
using seed_type   = typename engine_type::result_type;

namespace test_seed_detail
{

// Reads a seed list from the environment variable env_name. The value must be a single unsigned
// integer, or a comma-delimited list of unsigned integers (e.g. "123" or "123,456,789").
// Returns an empty vector if the variable is unset or empty. Terminates the process if the value
// cannot be parsed, so that a typo does not silently fall back to the default seeds.
inline std::vector<seed_type> read_fixed_seeds(const char* env_name)
{
    char* env = common::__get_env(env_name);
    if(env == nullptr)
    {
        return {};
    }
    const std::string value(env);
    common::clean_env(env);

    // An empty (or all-whitespace) value is treated the same as an unset variable.
    if(value.find_first_not_of(" \t") == std::string::npos)
    {
        return {};
    }

    std::vector<seed_type> result;
    size_t                 pos = 0;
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
            valid = errno == 0 && seed <= std::numeric_limits<uint32_t>::max();
        }
        if(!valid)
        {
            std::cerr << "ERROR: Invalid value \"" << value << "\" for environment variable "
                      << env_name
                      << ". Expected a single unsigned 32-bit integer or a comma-delimited list "
                         "of unsigned 32-bit integers."
                      << std::endl;
            std::exit(EXIT_FAILURE);
        }
        result.push_back(static_cast<seed_type>(seed));

        if(comma == std::string::npos)
        {
            break;
        }
        pos = comma + 1;
    }

    std::cerr << "WARNING: Environment variable " << env_name
              << " is set. Tests will use the following seed(s) instead of their default fixed "
                 "and random seeds: ";
    for(size_t i = 0; i < result.size(); ++i)
    {
        std::cerr << (i == 0 ? "" : ", ") << result[i];
    }
    std::cerr << std::endl;
    return result;
}

} // namespace test_seed_detail

// Seeds read from the ROCPRIM_FIXED_SEED environment variable. Empty if it is unset.
// When set, these seeds replace both the predefined and the random seeds below.
inline const std::vector<seed_type> fixed_seeds
    = test_seed_detail::read_fixed_seeds("ROCPRIM_FIXED_SEED");
inline const bool use_fixed_seeds = !fixed_seeds.empty();

inline const char* env_p = common::__get_env("ROCPRIM_TEST_RUNS");
// "env_var" determines the number of iterations.
// If undefined or incorrectly defined, it defaults to 0.
inline const size_t env_var = (env_p == nullptr) ? 0ul : std::atoi(env_p);

// Predefined seeds (or the seeds from ROCPRIM_FIXED_SEED, if set).
inline const std::vector<seed_type> seeds
    = use_fixed_seeds ? fixed_seeds : std::vector<seed_type>{0, 1997132004};
inline const size_t seed_size = seeds.size();

// Calculate the number of random seeds.
// Zero if ROCPRIM_FIXED_SEED is set. Otherwise, always at least 1, or (env_var - seed_size)
// if env_var exceeds seed_size.
inline const size_t random_seeds_count
    = use_fixed_seeds ? 0 : ((env_var > seed_size) ? (env_var - seed_size) : 1);

// Calculate the total number of runs.
// If ROCPRIM_FIXED_SEED is set, this is the number of seeds it contains. Otherwise, default to
// random_seeds_count + seed_size if env_var is 0, otherwise use env_var.
inline const size_t number_of_runs
    = use_fixed_seeds ? seed_size : ((env_var == 0) ? (random_seeds_count + seed_size) : env_var);

// Use this instead of std::random_device{}() when seeding a generator in a test.
// Returns the first seed from ROCPRIM_FIXED_SEED if set, or a random value otherwise.
inline seed_type get_random_device_seed()
{
    return use_fixed_seeds ? fixed_seeds[0] : static_cast<seed_type>(std::random_device{}());
}

#endif // TEST_SEED_HPP_
