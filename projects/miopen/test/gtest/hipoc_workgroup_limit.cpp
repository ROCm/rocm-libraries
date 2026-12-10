// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <miopen/hipoc_kernel.hpp>
#include <gtest/gtest.h>

#include <limits>
#include <string>

// NOLINTBEGIN(google-readability-avoid-underscore-in-googletest-name)

using CPU_hipoc_workgroup_limit_NONE = testing::TestWithParam<int>;

TEST_P(CPU_hipoc_workgroup_limit_NONE, arch_limits)
{
    using miopen::GetMaxWorkgroupsYZ;

    EXPECT_EQ(GetMaxWorkgroupsYZ("gfx1201"), 65536u);
    EXPECT_EQ(GetMaxWorkgroupsYZ("gfx1200"), 65536u);
    EXPECT_EQ(GetMaxWorkgroupsYZ("gfx1250"), 65535u);
    // Later members of the gfx120X and gfx125X families.
    EXPECT_EQ(GetMaxWorkgroupsYZ("gfx1202"), 65536u);
    EXPECT_EQ(GetMaxWorkgroupsYZ("gfx1251"), 65535u);
    // Feature suffixes reported by gcnArchName.
    EXPECT_EQ(GetMaxWorkgroupsYZ("gfx1250-strict"), 65535u);
    EXPECT_EQ(GetMaxWorkgroupsYZ("gfx1201:sramecc+:xnack-"), 65536u);
    for(const char* arch : {"gfx942", "gfx950", "gfx1100", "gfx1151", "gfx90a"})
        EXPECT_EQ(GetMaxWorkgroupsYZ(arch), std::numeric_limits<size_t>::max()) << arch;
}

// NOLINTEND(google-readability-avoid-underscore-in-googletest-name)

INSTANTIATE_TEST_SUITE_P(Quick, CPU_hipoc_workgroup_limit_NONE, testing::Values(0));
