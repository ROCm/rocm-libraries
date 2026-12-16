/*
 *  Copyright 2008-2013 NVIDIA Corporation
 *  Modifications Copyright© 2020-2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 *  Licensed under the Apache License, Version 2.0 (the "License");
 *  you may not use this file except in compliance with the License.
 *  You may obtain a copy of the License at
 *
 *      http://www.apache.org/licenses/LICENSE-2.0
 *
 *  Unless required by applicable law or agreed to in writing, software
 *  distributed under the License is distributed on an "AS IS" BASIS,
 *  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 *  See the License for the specific language governing permissions and
 *  limitations under the License.
 */

#ifndef TEST_SEED_HPP_
#define TEST_SEED_HPP_

#include <cctype>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <initializer_list>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <vector>

using random_engine = std::minstd_rand;
using seed_type     = random_engine::result_type;

static constexpr size_t rng_seed_count                  = ${RNG_SEED_COUNT};
static const std::initializer_list<uint32_t> prng_seeds = {${PRNG_SEEDS_INITIALIZER}};
static constexpr seed_type seed_value_addition          = 100;

namespace test_seed_detail
{

// Reads a seed list from the environment variable env_name. The value must be a single unsigned
// integer, or a comma-delimited list of unsigned integers (e.g. "123" or "123,456,789").
// Returns an empty vector if the variable is unset or empty. Terminates the process if the value
// cannot be parsed, so that a typo does not silently fall back to the default seeds.
inline std::vector<seed_type> read_fixed_seeds(const char* env_name)
{
#ifdef _MSC_VER
  char* env  = nullptr;
  size_t len = 0;
  if (_dupenv_s(&env, &len, env_name) != 0 || env == nullptr)
  {
    return {};
  }
  const std::string value(env);
  free(env);
#else
  const char* env = std::getenv(env_name);
  if (env == nullptr)
  {
    return {};
  }
  const std::string value(env);
#endif

  // An empty (or all-whitespace) value is treated the same as an unset variable.
  if (value.find_first_not_of(" \t") == std::string::npos)
  {
    return {};
  }

  std::vector<seed_type> result;
  size_t pos = 0;
  while (true)
  {
    const size_t comma = value.find(',', pos);
    const size_t end   = comma == std::string::npos ? value.size() : comma;

    // Trim surrounding whitespace.
    size_t token_begin = pos;
    size_t token_end   = end;
    while (token_begin < token_end && std::isspace(static_cast<unsigned char>(value[token_begin])))
    {
      ++token_begin;
    }
    while (token_end > token_begin && std::isspace(static_cast<unsigned char>(value[token_end - 1])))
    {
      --token_end;
    }
    const std::string token = value.substr(token_begin, token_end - token_begin);

    bool valid              = !token.empty() && token.find_first_not_of("0123456789") == std::string::npos;
    unsigned long long seed = 0;
    if (valid)
    {
      errno = 0;
      seed  = std::strtoull(token.c_str(), nullptr, 10);
      valid = errno == 0 && seed <= std::numeric_limits<uint32_t>::max();
    }
    if (!valid)
    {
      std::cerr
        << "ERROR: Invalid value \"" << value << "\" for environment variable " << env_name
        << ". Expected a single unsigned 32-bit integer or a comma-delimited list "
           "of unsigned 32-bit integers."
        << std::endl;
      std::exit(EXIT_FAILURE);
    }
    result.push_back(static_cast<seed_type>(seed));

    if (comma == std::string::npos)
    {
      break;
    }
    pos = comma + 1;
  }

  std::cerr
    << "WARNING: Environment variable " << env_name
    << " is set. Tests will use the following seed(s) instead of their default fixed "
       "and random seeds: ";
  for (size_t i = 0; i < result.size(); ++i)
  {
    std::cerr << (i == 0 ? "" : ", ") << result[i];
  }
  std::cerr << std::endl;
  return result;
}

} // namespace test_seed_detail

// Seeds read from the ROCTHRUST_FIXED_SEED environment variable. Empty if it is unset.
// When set, get_seeds() returns these seeds instead of the PRNG_SEEDS and RNG_SEED_COUNT
// random seeds configured at build time.
inline const std::vector<seed_type> fixed_seeds = test_seed_detail::read_fixed_seeds("ROCTHRUST_FIXED_SEED");
inline const bool use_fixed_seeds               = !fixed_seeds.empty();

#endif // TEST_SEED_HPP_
