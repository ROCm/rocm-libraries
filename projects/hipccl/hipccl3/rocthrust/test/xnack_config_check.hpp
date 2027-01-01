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
// The device that is checked is the one the tests will use: the device CTest
// assigned through its resource groups (CTEST_RESOURCE_GROUP_0*) if set, and the
// current HIP device otherwise. Callers that run tests on several devices can
// check those explicitly (see warn_on_xnack_config_mismatch_for_device).
//
// Rules, evaluated per checked device (base arch + current XNACK mode taken from
// hipDeviceProp_t::gcnArchName, which reflects HSA_XNACK and the driver default):
//   A. No compiled code object for this arch is compatible with the device's
//      current XNACK mode (":xnack+" needs XNACK on, ":xnack-" needs it off,
//      no suffix runs in either mode).
//   B. Address sanitizer build, but no ":xnack+" code object for this arch, so
//      device code is not instrumented. Only reported for devices that support
//      XNACK; on devices without XNACK, a one-line note is printed instead.
//   C. Address sanitizer build, but the device is running with XNACK off.
//
// Portable targets are handled as follows:
//   - Generic targets (e.g. "gfx9-4-generic") count for every device they cover,
//     according to the CoveredGPUs lists in LLVM's GCNProcessors.td. If either
//     the generic target or the device's arch is not in that table, the generic
//     target is assumed to cover the device, so unknown targets only ever
//     suppress warnings.
//   - "amdgcnspirv" is compiled for the device at load time, so it suppresses
//     rule A. Whether it gets device-side ASAN can't be determined here, so it
//     also suppresses rule B.
//
// The compiled target list comes from the ROCTHRUST_TEST_GPU_TARGETS macro (a
// comma-separated list set by CMake). If it is not defined, rules A and B are
// skipped.
//
// The implementation itself avoids heap allocation, because the hipstdpar
// tests (which call it at the top of main()) interpose the global allocator.

#pragma once

#include <hip/hip_runtime_api.h>

#include "test_env.hpp"

#if defined(__HIP_PLATFORM_AMD__)

#  include <cstddef>
#  include <cstdio>
#  include <cstdlib>
#  include <cstring>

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
  char arch[64]; // e.g. "gfx90a"
  xnack_mode xnack;
  bool generic; // e.g. "gfx9-4-generic"
  bool spirv; // "amdgcnspirv"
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

  const char* generic_suffix = "-generic";
  const size_t generic_len   = std::strlen(generic_suffix);
  out.generic = arch_len > generic_len && std::strcmp(out.arch + arch_len - generic_len, generic_suffix) == 0;
  out.spirv   = std::strcmp(out.arch, "amdgcnspirv") == 0;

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

// Returns true if `arch` is one of the entries of the comma-separated `list`.
inline bool list_contains(const char* list, const char* arch)
{
  const size_t arch_len = std::strlen(arch);
  for (const char* p = list; *p != '\0';)
  {
    const char* q = std::strchr(p, ',');
    if (q == nullptr)
    {
      q = p + std::strlen(p);
    }
    if (static_cast<size_t>(q - p) == arch_len && std::strncmp(p, arch, arch_len) == 0)
    {
      return true;
    }
    p = (*q == '\0') ? q : q + 1;
  }
  return false;
}

struct generic_family
{
  const char* name; // generic target, or nullptr for archs that no generic target covers
  const char* members;
};

// The CoveredGPUs lists from llvm/lib/Target/AMDGPU/GCNProcessors.td, plus the
// (supported) archs that no generic target covers, so that a generic target can
// be ruled out for those too.
constexpr generic_family generic_families[] = {
  {"gfx9-generic", "gfx900,gfx902,gfx904,gfx906,gfx909,gfx90c"},
  {"gfx9-4-generic", "gfx942,gfx950"},
  {"gfx10-1-generic", "gfx1010,gfx1011,gfx1012,gfx1013"},
  {"gfx10-3-generic", "gfx1030,gfx1031,gfx1032,gfx1033,gfx1034,gfx1035,gfx1036"},
  {"gfx11-generic", "gfx1100,gfx1101,gfx1102,gfx1103,gfx1150,gfx1151,gfx1152,gfx1153,gfx1154"},
  {"gfx11-7-generic", "gfx1170,gfx1171,gfx1172"},
  {"gfx12-generic", "gfx1200,gfx1201"},
  {"gfx12-5-generic", "gfx1250,gfx1251"},
  {"gfx13-generic", "gfx1310"},
  {nullptr, "gfx908,gfx90a"},
};

// Returns false only if the generic target `generic` is known not to cover
// `arch`. If either of them is unknown, assumes it does.
inline bool generic_may_cover(const char* generic, const char* arch)
{
  bool generic_known = false;
  bool arch_known    = false;
  for (const generic_family& family : generic_families)
  {
    const bool member = list_contains(family.members, arch);
    if (family.name != nullptr && std::strcmp(family.name, generic) == 0)
    {
      if (member)
      {
        return true;
      }
      generic_known = true;
    }
    arch_known = arch_known || member;
  }
  return !(generic_known && arch_known);
}

struct check_result
{
  bool no_code_object_for_arch; // detail of rule A: nothing at all was compiled for the arch
  bool rule_a; // no loadable code object for the current XNACK mode
  bool rule_b; // ASAN build, but device code for this XNACK-capable device is not instrumented
  bool rule_c; // ASAN build, but XNACK is off
  bool asan_without_xnack_support; // ASAN build on a device that does not support XNACK

  bool any_warning() const
  {
    return rule_a || rule_b || rule_c;
  }
};

// Evaluates the rules described at the top of this file for a device `dev`
// (parsed from its gcnArchName). `targets` may be nullptr or empty if
// the compiled target list is unknown, in which case rules A and B are skipped.
inline check_result evaluate(const char* targets, bool asan, const target_id& dev)
{
  const bool have_targets = targets != nullptr && targets[0] != '\0';

  bool any_for_arch        = false; // any code object for this arch
  bool compatible_for_arch = false; // one that can load in the device's current XNACK mode
  bool xnack_on_for_arch   = false; // an explicit ":xnack+" one (needed for device ASAN)
  if (have_targets)
  {
    for_each_target(targets, [&](const target_id& t) {
      if (t.spirv)
      {
        // Compiled for the device at load time.
        compatible_for_arch = true;
        xnack_on_for_arch   = true;
        return;
      }
      if (t.generic ? !generic_may_cover(t.arch, dev.arch) : std::strcmp(t.arch, dev.arch) != 0)
      {
        return;
      }
      any_for_arch = true;
      compatible_for_arch =
        compatible_for_arch || t.xnack == xnack_mode::any || dev.xnack == xnack_mode::any || t.xnack == dev.xnack;
      xnack_on_for_arch = xnack_on_for_arch || t.xnack == xnack_mode::on;
    });
  }

  check_result result;
  result.no_code_object_for_arch    = have_targets && !any_for_arch;
  result.rule_a                     = have_targets && !compatible_for_arch;
  result.rule_b                     = have_targets && asan && dev.xnack != xnack_mode::any && !xnack_on_for_arch;
  result.rule_c                     = asan && dev.xnack == xnack_mode::off;
  result.asan_without_xnack_support = asan && dev.xnack == xnack_mode::any;
  return result;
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

#  if defined(ADDRESS_SANITIZER_BUILD)
constexpr bool asan_build = true;
#  else
constexpr bool asan_build = false;
#  endif

inline const char* compiled_targets()
{
#  if defined(ROCTHRUST_TEST_GPU_TARGETS)
  return ROCTHRUST_TEST_GPU_TARGETS;
#  else
  return nullptr;
#  endif
}

// Checks one device and prints what it finds. `printed_header` tracks whether
// the warning header was already printed (when checking several devices).
inline void check_device(int device, bool& printed_header)
{
  hipDeviceProp_t props;
  if (hipGetDeviceProperties(&props, device) != hipSuccess)
  {
    (void) hipGetLastError(); // don't leave a sticky error behind for the tests
    return;
  }

  target_id dev;
  if (!parse_target_id(props.gcnArchName, props.gcnArchName + std::strlen(props.gcnArchName), dev))
  {
    return;
  }

  const char* targets       = compiled_targets();
  const check_result result = evaluate(targets, asan_build, dev);

  if (result.asan_without_xnack_support)
  {
    std::printf("[ INFO     ] rocThrust: address sanitizer build, but device %d (%s) does not support XNACK, so its "
                "device code is not instrumented.\n",
                device,
                dev.arch);
  }

  if (!result.any_warning())
  {
    return;
  }

  if (!printed_header)
  {
    std::printf("[ WARNING  ] rocThrust test configuration check (XNACK / GPU targets / address sanitizer):\n");
    printed_header = true;
  }

  char* hsa_xnack_env = test::get_env("HSA_XNACK");
  std::printf("[ WARNING  ]   device %d: %s (XNACK %s), HSA_XNACK=%s, address sanitizer %s\n",
              device,
              props.gcnArchName,
              to_string(dev.xnack),
              hsa_xnack_env != nullptr ? hsa_xnack_env : "<unset>",
              asan_build ? "ON" : "OFF");
  test::clean_env(hsa_xnack_env);
  std::printf("[ WARNING  ]   compiled GPU targets: %s\n",
              targets != nullptr && targets[0] != '\0' ? targets : "<unknown>");

  if (result.rule_a)
  {
    if (result.no_code_object_for_arch)
    {
      std::printf("[ WARNING  ]   - no code object was compiled for %s (and no compiled generic target covers it); "
                  "kernel launches on this device will fail.\n",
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
  if (result.rule_b)
  {
    std::printf("[ WARNING  ]   - address sanitizer build, but no %s:xnack+ code object was compiled; "
                "device code is not instrumented, so device-side memory errors will not be reported. "
                "Add %s:xnack+ to GPU_TARGETS (CMAKE_HIP_ARCHITECTURES for USE_HIPCXX builds) and reconfigure.\n",
                dev.arch,
                dev.arch);
  }
  if (result.rule_c)
  {
    std::printf("[ WARNING  ]   - address sanitizer build, but the device is running with XNACK off; "
                "device-side address sanitizer requires XNACK. Run with HSA_XNACK=1.\n");
  }
}

} // namespace xnack_config_check_detail

// Checks `device`, or every visible device if `device` is negative. Prints a
// warning for each one whose configuration matches one of the rules described
// at the top of this file. Safe to call more than once; it only does work the
// first time.
inline void warn_on_xnack_config_mismatch_for_device(int device)
{
  using namespace xnack_config_check_detail;

  static bool already_ran = false;
  if (already_ran)
  {
    return;
  }
  already_ran = true;

  int device_count = 0;
  if (hipGetDeviceCount(&device_count) != hipSuccess)
  {
    (void) hipGetLastError(); // don't leave a sticky error behind for the tests
    return;
  }

  bool printed_header = false;
  if (device >= 0)
  {
    if (device < device_count)
    {
      check_device(device, printed_header);
    }
  }
  else
  {
    for (int d = 0; d < device_count; ++d)
    {
      check_device(d, printed_header);
    }
  }
  std::fflush(stdout);
}

// Checks the device the tests will run on: the one assigned by CTest resource
// groups if set, and the current HIP device otherwise.
inline void warn_on_xnack_config_mismatch()
{
  int device = test::get_device_from_ctest_env();
  if (device < 0 && hipGetDevice(&device) != hipSuccess)
  {
    (void) hipGetLastError();
    return;
  }
  warn_on_xnack_config_mismatch_for_device(device);
}

} // namespace rocthrust_test

#else // !__HIP_PLATFORM_AMD__

namespace rocthrust_test
{
inline void warn_on_xnack_config_mismatch_for_device(int) {}
inline void warn_on_xnack_config_mismatch() {}
} // namespace rocthrust_test

#endif // __HIP_PLATFORM_AMD__
