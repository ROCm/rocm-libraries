// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// Host-only tests of the cache that keeps one snapshot derived from a
// solution library, such as the list of checked-in rocRoller kernels.
// The relative include avoids shadowing the clients' utility.hpp with the
// library's internal header of the same name.

#include "../../../library/src/amd_detail/rocblaslt/src/include/library_snapshot_cache.hpp"

#include <gtest/gtest.h>

#include <memory>
#include <stdexcept>

namespace
{
    struct Library
    {
    };

    // A pointer to the library that does not own it, as get_library_and_adapter
    // hands out.
    std::shared_ptr<Library> nonOwning(std::shared_ptr<Library> const& p)
    {
        return std::shared_ptr<Library>(std::shared_ptr<Library>(), p.get());
    }

    // Counts the snapshots built; each snapshot holds its own number.
    struct Builder
    {
        int builds = 0;

        std::shared_ptr<int> operator()()
        {
            return std::make_shared<int>(++builds);
        }
    };

    TEST(HostUnitLibrarySnapshotCache, smoke_NonOwningPointerHitsTheCache)
    {
        const auto                owner = std::make_shared<Library>();
        LibrarySnapshotCache<int> cache;
        Builder                   build;

        const auto first  = cache.get(nonOwning(owner), 3, build);
        const auto second = cache.get(nonOwning(owner), 3, build);

        EXPECT_EQ(build.builds, 1);
        ASSERT_NE(first, nullptr);
        EXPECT_EQ(first, second);
    }

    TEST(HostUnitLibrarySnapshotCache, smoke_OwningAndNonOwningPointersShareTheSnapshot)
    {
        const auto                owner = std::make_shared<Library>();
        LibrarySnapshotCache<int> cache;
        Builder                   build;

        const auto first  = cache.get(owner, 3, build);
        const auto second = cache.get(nonOwning(owner), 3, build);

        EXPECT_EQ(build.builds, 1);
        EXPECT_EQ(first, second);
    }

    TEST(HostUnitLibrarySnapshotCache, smoke_RebuildsWhenTheSolutionCountChanges)
    {
        const auto                owner = std::make_shared<Library>();
        LibrarySnapshotCache<int> cache;
        Builder                   build;

        const auto first  = cache.get(nonOwning(owner), 3, build);
        const auto second = cache.get(nonOwning(owner), 4, build);
        const auto third  = cache.get(nonOwning(owner), 4, build);

        EXPECT_EQ(build.builds, 2);
        EXPECT_EQ(*first, 1);
        EXPECT_EQ(*second, 2);
        EXPECT_EQ(second, third);
    }

    TEST(HostUnitLibrarySnapshotCache, smoke_AnotherLibraryGetsItsOwnSnapshot)
    {
        const auto                ownerA = std::make_shared<Library>();
        const auto                ownerB = std::make_shared<Library>();
        LibrarySnapshotCache<int> cache;
        Builder                   build;

        const auto a = cache.get(nonOwning(ownerA), 3, build);
        const auto b = cache.get(nonOwning(ownerB), 3, build);

        EXPECT_EQ(build.builds, 2);
        EXPECT_EQ(*a, 1);
        EXPECT_EQ(*b, 2);
    }

    TEST(HostUnitLibrarySnapshotCache, smoke_ThrowingBuildKeepsThePreviousSnapshot)
    {
        const auto                owner = std::make_shared<Library>();
        LibrarySnapshotCache<int> cache;
        Builder                   build;

        const auto first = cache.get(nonOwning(owner), 3, build);
        EXPECT_THROW(cache.get(nonOwning(owner),
                               4,
                               []() -> std::shared_ptr<int> { throw std::runtime_error("build"); }),
                     std::runtime_error);
        const auto second = cache.get(nonOwning(owner), 3, build);

        EXPECT_EQ(build.builds, 1);
        EXPECT_EQ(first, second);
    }
} // namespace
