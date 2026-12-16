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

// Advisory check, run once before any test, that warns when the GPU targets the
// test binary was compiled for, the address sanitizer setting, and the XNACK mode
// the device is actually running in do not fit together. Such combinations tend
// to show up later as confusing failures (no loadable code object, device-side
// ASAN silently not instrumenting anything, or page-fault related crashes).
//
// The check only prints warnings; it never fails or skips a test.
//
// Rules, evaluated per visible device (base arch + current XNACK mode taken from
// hipDeviceProp_t::gcnArchName, which reflects HSA_XNACK and the driver default):
//   A. No compiled code object for this arch is compatible with the device's
//      current XNACK mode (":xnack+" needs XNACK on, ":xnack-" needs it off,
//      no suffix runs in either mode).
//   B. Address sanitizer build, but no ":xnack+" code object for this arch, so
//      device code is not instrumented.
//   C. Address sanitizer build, but the device is running with XNACK off.
//
// Generic targets (e.g. "gfx9-4-generic") are treated conservatively, because we
// can't tell which devices they cover: a generic target compatible with the
// device's XNACK mode suppresses rule A, and a generic ":xnack+" target
// suppresses rule B.
//
// The compiled target list comes from the ROCTHRUST_TEST_GPU_TARGETS macro (a
// comma-separated list set by CMake). If it is not defined, rules A and B are
// skipped.
//
// The implementation itself avoids heap allocation, because the hipstdpar
// tests (which call it at the top of main()) interpose the global allocator.

#pragma once

#include <hip/hip_runtime_api.h>

#if defined(__HIP_PLATFORM_AMD__)

#  include <cstdio>
#  include <cstdlib>
#  include <cstring>

#  include "test_env.hpp"

namespace rocthrust_test
{
namespace xnack_config_check_detail
{

// XNACK setting of a compiled target or of a running device.
enum class xnack_mode
{
  any, // target: no xnack suffix (runs in both modes); device: does not report xnack
  on,
  off
};

struct target_id
{
  char       arch[64]; // e.g. "gfx90a"
  xnack_mode xnack;
  bool       generic; // e.g. "gfx9-4-generic"; we can't tell which devices it covers
};

// Parses one target ID ("gfx90a", "gfx90a:xnack+", "gfx90a:sramecc+:xnack-")
// from [begin, end). Returns false if the arch part is empty or too long.
inline bool parse_target_id(const char* begin, const char* end, target_id& out)
{
  // Trim surrounding whitespace
  while (begin < end && (*begin == ' ' || *begin == '\t'))
  {
    ++begin;
  }
  while (end > begin && (end[-1] == ' ' || end[-1] == '\t'))
  {
    --end;
  }

  const char* arch_end = static_cast<const char*>(std::memchr(begin, ':', static_cast<size_t>(end - begin)));
  if (arch_end == nullptr)
  {
    arch_end = end;
  }
  const size_t arch_len = static_cast<size_t>(arch_end - begin);
  if (arch_len == 0 || arch_len >= sizeof(out.arch))
  {
    return false;
  }
  std::memcpy(out.arch, begin, arch_len);
  out.arch[arch_len] = '\0';

  const char*  generic_suffix = "-generic";
  const size_t generic_len    = std::strlen(generic_suffix);
  out.generic = arch_len > generic_len && std::strcmp(out.arch + arch_len - generic_len, generic_suffix) == 0;

  out.xnack = xnack_mode::any;
  for (const char* feature = arch_end; feature < end;)
  {
    ++feature; // skip ':'
    const char* feature_end = static_cast<const char*>(std::memchr(feature, ':', static_cast<size_t>(end - feature)));
    if (feature_end == nullptr)
    {
      feature_end = end;
    }
    const size_t feature_len = static_cast<size_t>(feature_end - feature);
    if (feature_len == 6 && std::strncmp(feature, "xnack+", 6) == 0)
    {
      out.xnack = xnack_mode::on;
    }
    else if (feature_len == 6 && std::strncmp(feature, "xnack-", 6) == 0)
    {
      out.xnack = xnack_mode::off;
    }
    feature = feature_end;
  }
  return true;
}

// Calls fn(const target_id&) for every target in a comma- or semicolon-separated list.
template <typename Fn>
void for_each_target(const char* list, Fn fn)
{
  const char* p = list;
  while (*p != '\0')
  {
    const char* q = p;
    while (*q != '\0' && *q != ',' && *q != ';')
    {
      ++q;
    }
    target_id id;
    if (parse_target_id(p, q, id))
    {
      fn(id);
    }
    p = (*q == '\0') ? q : q + 1;
  }
}

inline const char* to_string(xnack_mode mode)
{
  switch (mode)
  {
    case xnack_mode::on:
      return "on";
    case xnack_mode::off:
      return "off";
    default:
      return "not reported";
  }
}

inline void print_warning_header(bool& printed)
{
  if (!printed)
  {
    std::printf("[ WARNING  ] rocThrust test configuration check (XNACK / GPU targets / address sanitizer):\n");
    printed = true;
  }
}

} // namespace xnack_config_check_detail

// Prints a warning for every visible device whose configuration matches one of
// the rules described at the top of this file. Safe to call more than once; it
// only does work the first time.
inline void warn_on_xnack_config_mismatch()
{
  using namespace xnack_config_check_detail;

  static bool already_ran = false;
  if (already_ran)
  {
    return;
  }
  already_ran = true;

#  if defined(ADDRESS_SANITIZER_BUILD)
  const bool asan_build = true;
#  else
  const bool asan_build = false;
#  endif

#  if defined(ROCTHRUST_TEST_GPU_TARGETS)
  const char* compiled_targets = ROCTHRUST_TEST_GPU_TARGETS;
#  else
  const char* compiled_targets = nullptr;
#  endif
  const bool have_targets = compiled_targets != nullptr && compiled_targets[0] != '\0';

  int device_count = 0;
  if (hipGetDeviceCount(&device_count) != hipSuccess)
  {
    (void)hipGetLastError(); // don't leave a sticky error behind for the tests
    return;
  }

  char* hsa_xnack_env = test::get_env("HSA_XNACK");

  bool printed_header = false;
  for (int device = 0; device < device_count; ++device)
  {
    hipDeviceProp_t props;
    if (hipGetDeviceProperties(&props, device) != hipSuccess)
    {
      (void)hipGetLastError();
      continue;
    }

    target_id dev;
    if (!parse_target_id(props.gcnArchName, props.gcnArchName + std::strlen(props.gcnArchName), dev))
    {
      continue;
    }

    // Classify the compiled targets that apply to this device's arch.
    bool any_for_arch        = false; // any code object for this arch
    bool compatible_for_arch = false; // one that can load in the device's current XNACK mode
    bool xnack_on_for_arch   = false; // an explicit ":xnack+" one (needed for device ASAN)
    // Generic targets might cover this device; we can't tell, so they only ever
    // suppress warnings.
    bool compatible_generic = false; // a generic one that could load in the current XNACK mode
    bool xnack_on_generic   = false; // a generic ":xnack+" one
    if (have_targets)
    {
      for_each_target(compiled_targets, [&](const target_id& t) {
        const bool compatible = t.xnack == xnack_mode::any || dev.xnack == xnack_mode::any || t.xnack == dev.xnack;
        if (t.generic)
        {
          compatible_generic = compatible_generic || compatible;
          xnack_on_generic   = xnack_on_generic || t.xnack == xnack_mode::on;
          return;
        }
        if (std::strcmp(t.arch, dev.arch) != 0)
        {
          return;
        }
        any_for_arch        = true;
        compatible_for_arch = compatible_for_arch || compatible;
        xnack_on_for_arch   = xnack_on_for_arch || t.xnack == xnack_mode::on;
      });
    }

    const bool rule_a = have_targets && !compatible_for_arch && !compatible_generic;
    const bool rule_b = have_targets && asan_build && !xnack_on_for_arch && !xnack_on_generic;
    const bool rule_c = asan_build && dev.xnack == xnack_mode::off;

    if (!rule_a && !rule_b && !rule_c)
    {
      continue;
    }

    print_warning_header(printed_header);
    std::printf("[ WARNING  ]   device %d: %s (XNACK %s), HSA_XNACK=%s, address sanitizer %s\n",
                device,
                props.gcnArchName,
                to_string(dev.xnack),
                hsa_xnack_env != nullptr ? hsa_xnack_env : "<unset>",
                asan_build ? "ON" : "OFF");
    std::printf("[ WARNING  ]   compiled GPU targets: %s\n", have_targets ? compiled_targets : "<unknown>");

    if (rule_a)
    {
      if (!any_for_arch)
      {
        std::printf("[ WARNING  ]   - no code object was compiled for %s, and no generic target matches the device's "
                    "current XNACK mode; kernel launches on this device will fail.\n",
                    dev.arch);
      }
      else
      {
        std::printf("[ WARNING  ]   - no compiled %s code object matches the device's current XNACK mode (%s); "
                    "kernel launches on this device will likely fail (e.g. hipErrorNoBinaryForGpu). "
                    "Set HSA_XNACK=%d or rebuild with a matching (or suffix-free) target.\n",
                    dev.arch,
                    to_string(dev.xnack),
                    dev.xnack == xnack_mode::on ? 0 : 1);
      }
    }
    if (rule_b)
    {
      if (dev.xnack == xnack_mode::any)
      {
        std::printf("[ WARNING  ]   - address sanitizer build, but %s does not support XNACK; "
                    "device code is not instrumented, so device-side memory errors will not be reported.\n",
                    dev.arch);
      }
      else
      {
        std::printf("[ WARNING  ]   - address sanitizer build, but no %s:xnack+ code object was compiled; "
                    "device code is not instrumented, so device-side memory errors will not be reported. "
                    "Add %s:xnack+ to GPU_TARGETS (CMAKE_HIP_ARCHITECTURES for USE_HIPCXX builds) and reconfigure.\n",
                    dev.arch,
                    dev.arch);
      }
    }
    if (rule_c)
    {
      std::printf("[ WARNING  ]   - address sanitizer build, but the device is running with XNACK off; "
                  "device-side address sanitizer requires XNACK. Run with HSA_XNACK=1.\n");
    }
  }
  test::clean_env(hsa_xnack_env);
  std::fflush(stdout);
}

} // namespace rocthrust_test

#else // !__HIP_PLATFORM_AMD__

namespace rocthrust_test
{
inline void warn_on_xnack_config_mismatch() {}
} // namespace rocthrust_test

#endif // __HIP_PLATFORM_AMD__
