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

// Tests for the target ID parsing and rule evaluation behind the startup
// XNACK / GPU target / address sanitizer configuration check.

#include "xnack_config_check.hpp"
#include <gtest/gtest.h>

#if defined(__HIP_PLATFORM_AMD__)

#  include <cstring>
#  include <string>
#  include <vector>

using namespace rocthrust_test::xnack_config_check_detail;

namespace
{
target_id parse(const char* s)
{
  target_id id{};
  EXPECT_TRUE(parse_target_id(s, s + std::strlen(s), id)) << s;
  return id;
}

std::vector<std::string> archs(const char* list)
{
  std::vector<std::string> result;
  for_each_target(list, [&](const target_id& t) {
    result.emplace_back(t.arch);
  });
  return result;
}
} // namespace

TEST(XnackConfigCheckTests, ParseTargetId)
{
  target_id t = parse("gfx90a");
  EXPECT_STREQ(t.arch, "gfx90a");
  EXPECT_EQ(t.xnack, xnack_mode::any);
  EXPECT_FALSE(t.generic);
  EXPECT_FALSE(t.spirv);

  t = parse("gfx90a:sramecc+:xnack-");
  EXPECT_STREQ(t.arch, "gfx90a");
  EXPECT_EQ(t.xnack, xnack_mode::off);

  t = parse("  gfx942:xnack+:sramecc- ");
  EXPECT_STREQ(t.arch, "gfx942");
  EXPECT_EQ(t.xnack, xnack_mode::on);

  t = parse("gfx9-4-generic:xnack+");
  EXPECT_STREQ(t.arch, "gfx9-4-generic");
  EXPECT_TRUE(t.generic);
  EXPECT_EQ(t.xnack, xnack_mode::on);

  t = parse("amdgcnspirv");
  EXPECT_TRUE(t.spirv);
  EXPECT_FALSE(t.generic);

  target_id ignored;
  const char* empty = "  ";
  const std::string too_long(80, 'x');
  EXPECT_FALSE(parse_target_id(empty, empty + std::strlen(empty), ignored));
  EXPECT_FALSE(parse_target_id(too_long.data(), too_long.data() + too_long.size(), ignored));
  const char* no_arch = ":xnack+";
  EXPECT_FALSE(parse_target_id(no_arch, no_arch + std::strlen(no_arch), ignored));
}

TEST(XnackConfigCheckTests, ForEachTarget)
{
  EXPECT_EQ(archs(""), std::vector<std::string>{});
  EXPECT_EQ(archs("gfx90a"), std::vector<std::string>{"gfx90a"});
  EXPECT_EQ(archs(" gfx942 ; gfx9-4-generic:xnack+,gfx1151"),
            (std::vector<std::string>{"gfx942", "gfx9-4-generic", "gfx1151"}));
  EXPECT_EQ(archs(",,gfx90a:xnack-,"), std::vector<std::string>{"gfx90a"});
}

TEST(XnackConfigCheckTests, GenericCoverage)
{
  EXPECT_TRUE(generic_may_cover("gfx9-4-generic", "gfx942"));
  EXPECT_TRUE(generic_may_cover("gfx11-generic", "gfx1151"));
  EXPECT_FALSE(generic_may_cover("gfx11-generic", "gfx90a"));
  EXPECT_FALSE(generic_may_cover("gfx9-generic", "gfx942"));
  EXPECT_FALSE(generic_may_cover("gfx9-4-generic", "gfx1170"));
  // Unknown generic target or unknown device arch: assume it covers the device.
  EXPECT_TRUE(generic_may_cover("gfx99-generic", "gfx942"));
  EXPECT_TRUE(generic_may_cover("gfx11-generic", "gfx1999"));
}

TEST(XnackConfigCheckTests, RuleA)
{
  const target_id xnack_off = parse("gfx90a:sramecc+:xnack-");
  const target_id xnack_on  = parse("gfx90a:sramecc+:xnack+");

  // Suffix-free targets and the default gfx90a:xnack-;gfx90a:xnack+ build run in either mode.
  EXPECT_FALSE(evaluate("gfx90a", false, xnack_off).rule_a);
  EXPECT_FALSE(evaluate("gfx90a:xnack-,gfx90a:xnack+", false, xnack_off).rule_a);
  EXPECT_FALSE(evaluate("gfx90a:xnack-,gfx90a:xnack+", false, xnack_on).rule_a);

  // Only a code object for the other XNACK mode.
  check_result r = evaluate("gfx90a:xnack+", false, xnack_off);
  EXPECT_TRUE(r.rule_a);
  EXPECT_FALSE(r.no_code_object_for_arch);

  // Nothing at all for this arch.
  r = evaluate("gfx942,gfx1151", false, xnack_off);
  EXPECT_TRUE(r.rule_a);
  EXPECT_TRUE(r.no_code_object_for_arch);

  // A generic target that doesn't cover gfx90a doesn't help, one that might does.
  EXPECT_TRUE(evaluate("gfx11-generic", false, xnack_off).rule_a);
  EXPECT_FALSE(evaluate("gfx99-generic", false, xnack_off).rule_a);
  EXPECT_FALSE(evaluate("gfx9-4-generic", false, parse("gfx942:sramecc+:xnack-")).rule_a);

  // SPIR-V is compiled for the device at load time.
  EXPECT_FALSE(evaluate("amdgcnspirv", false, xnack_off).rule_a);
  EXPECT_FALSE(evaluate("amdgcnspirv", false, parse("gfx1151")).rule_a);

  // Unknown target list: rule A is skipped.
  EXPECT_FALSE(evaluate(nullptr, false, xnack_off).rule_a);
  EXPECT_FALSE(evaluate("", false, xnack_off).rule_a);
}

TEST(XnackConfigCheckTests, RulesBAndC)
{
  const target_id xnack_off = parse("gfx90a:sramecc+:xnack-");
  const target_id xnack_on  = parse("gfx90a:sramecc+:xnack+");
  const target_id no_xnack  = parse("gfx1151");

  // Not an ASAN build: nothing to report.
  check_result r = evaluate("gfx90a", false, xnack_on);
  EXPECT_FALSE(r.rule_b || r.rule_c || r.asan_without_xnack_support);

  // ASAN build without an :xnack+ code object.
  EXPECT_TRUE(evaluate("gfx90a", true, xnack_on).rule_b);
  EXPECT_TRUE(evaluate("gfx90a:xnack-", true, xnack_on).rule_a);
  EXPECT_FALSE(evaluate("gfx90a:xnack+", true, xnack_on).any_warning());
  // gfx9-generic does not cover gfx90a, so its :xnack+ code object does not count.
  EXPECT_TRUE(evaluate("gfx9-generic:xnack+,gfx90a", true, xnack_on).rule_b);
  EXPECT_FALSE(evaluate("gfx99-generic:xnack+,gfx90a", true, xnack_on).rule_b);
  EXPECT_FALSE(evaluate("amdgcnspirv", true, xnack_on).rule_b);

  // ASAN build running with XNACK off.
  r = evaluate("gfx90a:xnack+", true, xnack_off);
  EXPECT_TRUE(r.rule_c);
  EXPECT_TRUE(r.rule_a);
  EXPECT_FALSE(r.rule_b);
  EXPECT_TRUE(evaluate(nullptr, true, xnack_off).rule_c);

  // ASAN build on a device without XNACK support: a note, not a warning.
  r = evaluate("gfx1151", true, no_xnack);
  EXPECT_FALSE(r.any_warning());
  EXPECT_TRUE(r.asan_without_xnack_support);
}

#endif // __HIP_PLATFORM_AMD__
