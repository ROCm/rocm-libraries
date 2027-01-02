// Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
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

// Adapted from rocPRIM's test/rocprim/test_utils_memory_check.hpp.

#pragma once

#include <hip/hip_runtime.h>

#ifdef _WIN32
#  include <windows.h>
#else
#  include <fstream>
#  include <string>
#endif

#include <cstddef>
#include <cstring>
#include <iostream>

// Provides HIP_CHECK, test::get_env and test::clean_env.
#include "test_utils.hpp"

namespace test_utils
{

// MemCheck checks whether a prospective allocation would exceed currently available
// memory, querying the OS on every call to account for other processes. This is
// needed on APU systems where CPU and GPU share a single memory pool, making it
// easy to exhaust memory with large test inputs.
//
// A reasonable rule-of-thumb is that if a test can allocate more than about ~100MB of
// total host+device memory, it may be a good candidate for MemCheck.
//
// The alloc() functions are called before the actual memory allocation so the
// code can gracefully handle an out-of-memory situation.
//
// For tests with a single input size (skip the whole test):
//
//   MemCheck mem_check;
//   if (!mem_check.alloc_device_bytes(sizeof(type) * size)) GTEST_SKIP();
//
// For tests with multiple input sizes (skip the size or break out):
//
//   for (auto size : sizes)
//   {
//     MemCheck mem_check;
//     if (!mem_check.alloc_host_bytes(sizeof(type) * size)) continue;
//     thrust::host_vector<type> h_vec(size);
//     if (!mem_check.alloc_device_bytes(sizeof(type) * size)) continue;
//     thrust::device_vector<type> d_vec(size);
//     // ... run test ...
//   }
//
// Set the ROCTHRUST_MEMCHECK_LOGGING environment variable to 1 to enable diagnostic output.
class MemCheck
{
public:
  // padding_factor is a value in [0, 1] that indicates how much of a buffer we should leave
  // below the available memory.
  // i.e. when a prospective allocation >= free_memory * (1 - padding_factor), assume OOM.
  MemCheck(const float padding_factor = 0.1f)
      : padding_factor(padding_factor)
  {
    char* env       = test::get_env("ROCTHRUST_MEMCHECK_LOGGING");
    logging_enabled = (env != nullptr) && (std::strcmp(env, "1") == 0);
    test::clean_env(env);
  }

  template <typename T>
  bool alloc_host(const std::size_t size)
  {
    return alloc_host_bytes(sizeof(T) * size);
  }

  bool alloc_host_bytes(const std::size_t bytes)
  {
    const std::size_t free_host = get_free_host_bytes();
    const bool success          = bytes <= static_cast<std::size_t>(free_host * (1.0f - padding_factor));

    if (logging_enabled)
    {
      std::cout << "alloc_host_bytes: " << toMB(bytes) << " MiB, free_host=" << toMB(free_host) << " MiB"
                << (success ? "" : " -- out of memory") << std::endl;
    }
    return success;
  }

  template <typename T>
  bool alloc_device(const std::size_t size)
  {
    return alloc_device_bytes(sizeof(T) * size);
  }

  bool alloc_device_bytes(const std::size_t bytes)
  {
    const std::size_t free_dev = get_free_device_bytes();
    const bool success         = bytes <= static_cast<std::size_t>(free_dev * (1.0f - padding_factor));

    if (logging_enabled)
    {
      std::cout << "alloc_device_bytes: " << toMB(bytes) << " MiB, free_dev=" << toMB(free_dev) << " MiB"
                << (success ? "" : " -- out of memory") << std::endl;
    }
    return success;
  }

private:
  static std::size_t toMB(std::size_t bytes)
  {
    return bytes >> 20;
  }

  static std::size_t get_free_device_bytes()
  {
    std::size_t free_dev  = 0;
    std::size_t total_dev = 0;
    HIP_CHECK(hipMemGetInfo(&free_dev, &total_dev));
    return free_dev;
  }

  static std::size_t get_free_host_bytes()
  {
#ifdef _WIN32
    MEMORYSTATUSEX mem_status;
    mem_status.dwLength = sizeof(mem_status);
    GlobalMemoryStatusEx(&mem_status);
    return static_cast<std::size_t>(mem_status.ullAvailPhys);
#else
    // MemAvailable accounts for reclaimable page cache and slab memory,
    // so it more accurately reflects what the OS can give to a new allocation
    // than MemFree alone.
    std::ifstream meminfo("/proc/meminfo");
    std::string label;
    std::size_t value;
    std::string unit;
    while (meminfo >> label >> value >> unit)
    {
      if (label == "MemAvailable:")
      {
        return value * 1024; // kB -> bytes
      }
    }
    return 0;
#endif
  }

  bool logging_enabled = false;
  float padding_factor;
};

} // namespace test_utils
