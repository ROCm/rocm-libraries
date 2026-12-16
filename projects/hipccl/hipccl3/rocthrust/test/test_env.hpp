// Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

// Portable environment variable access for the tests. Kept free of other test
// dependencies (gtest, thrust, ...) so it can also be used by lightweight
// headers such as xnack_config_check.hpp.

#pragma once

#include <cstdlib>

namespace test
{

// Returns the value of the environment variable `name`, or nullptr if it is not
// set. The result must be released with clean_env().
inline char* get_env(const char* name)
{
  char* env;
#ifdef _MSC_VER
  size_t len;
  errno_t err = _dupenv_s(&env, &len, name);
  if (err)
  {
    return nullptr;
  }
#else
  env = std::getenv(name);
#endif
  return env;
}

// Releases a value returned by get_env().
inline void clean_env(char* name)
{
#ifdef _MSC_VER
  if (name != nullptr)
  {
    free(name);
  }
#endif
  (void) name;
}

} // namespace test
