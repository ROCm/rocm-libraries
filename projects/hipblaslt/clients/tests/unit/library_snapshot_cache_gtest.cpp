// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// The relative include avoids shadowing the clients' utility.hpp with the
// library's internal header of the same name.

#include "../../../library/src/amd_detail/rocblaslt/src/include/library_snapshot_cache.hpp"

#include <gtest/gtest.h>

#include <memory>

namespace
{
    struct Library
    {
    };

    TEST(HostUnitLibrarySnapshotCache, smoke_ReusesSnapshotForSameLibraryAndCount)
    {
        // Match the non-owning aliases returned by get_library_and_adapter.
        Library                        a, b;
        const std::shared_ptr<Library> libraryA(std::shared_ptr<Library>{}, &a);
        const std::shared_ptr<Library> libraryB(std::shared_ptr<Library>{}, &b);

        LibrarySnapshotCache<int> cache;
        int                       builds = 0;
        auto                      build  = [&] { return std::make_shared<int>(++builds); };

        const auto first = cache.get(libraryA, 3, build);
        ASSERT_NE(first, nullptr);
        EXPECT_EQ(cache.get(libraryA, 3, build), first);
        EXPECT_EQ(builds, 1);

        const auto grown = cache.get(libraryA, 4, build);
        ASSERT_NE(grown, nullptr);
        EXPECT_EQ(*grown, 2);

        const auto other = cache.get(libraryB, 4, build);
        ASSERT_NE(other, nullptr);
        EXPECT_EQ(*other, 3);
    }
} // namespace
