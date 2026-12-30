// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// Host-only tests for uid_mapping_arch.hpp, reached by relative #include: the
// architecture read from a UID map's file name, and the check that makes
// getAlgosFromUid return HIPBLAS_STATUS_ARCH_MISMATCH for a handle on a device
// the loaded map does not serve.

#include "../../../library/src/amd_detail/rocblaslt/src/include/uid_mapping_arch.hpp"

#include <gtest/gtest.h>

namespace
{
    using rocblaslt::uidMappingArch;
    using rocblaslt::uidMappingServesArch;

    TEST(HostUnitUidMappingArch, smoke_ReadsTheArchFromTheFileName)
    {
        EXPECT_EQ(uidMappingArch("/opt/rocm/lib/hipblaslt/library/"
                                 "TensileLiteLibrary_lazy_gfx950_UidMapping.dat"),
                  "gfx950");
        EXPECT_EQ(uidMappingArch("TensileLiteLibrary_lazy_gfx942_UidMapping.dat"), "gfx942");
        EXPECT_EQ(uidMappingArch("lib\\TensileLiteLibrary_lazy_gfx1201_UidMapping.dat"), "gfx1201");
        EXPECT_EQ(uidMappingArch("dir/TensileLiteLibrary_lazy_gfx90a_UidMapping.dat.zlib"),
                  "gfx90a");
    }

    TEST(HostUnitUidMappingArch, smoke_AnotherNameGivesNoArch)
    {
        EXPECT_EQ(uidMappingArch(""), "");
        EXPECT_EQ(uidMappingArch("dir/"), "");
        EXPECT_EQ(uidMappingArch("dir/TensileLiteLibrary_lazy__UidMapping.dat"), "");
        EXPECT_EQ(uidMappingArch("dir/TensileLiteLibrary_lazy_gfx950.dat"), "");
        EXPECT_EQ(uidMappingArch("dir/Other_lazy_gfx950_UidMapping.dat"), "");
        EXPECT_EQ(uidMappingArch("TensileLiteLibrary_lazy_gfx950_UidMapping.dat/x"), "");
    }

    TEST(HostUnitUidMappingArch, smoke_AMapServesOnlyItsArch)
    {
        const std::string map = "dir/TensileLiteLibrary_lazy_gfx942_UidMapping.dat";
        EXPECT_TRUE(uidMappingServesArch(map, "gfx942"));
        EXPECT_FALSE(uidMappingServesArch(map, "gfx950"));
        EXPECT_FALSE(uidMappingServesArch(map, "gfx94"));
        EXPECT_FALSE(uidMappingServesArch(map, ""));
    }

    TEST(HostUnitUidMappingArch, smoke_AMapWithoutAnArchServesEveryDevice)
    {
        EXPECT_TRUE(uidMappingServesArch("dir/custom_map.dat", "gfx950"));
        EXPECT_TRUE(uidMappingServesArch("", "gfx942"));
    }
}
