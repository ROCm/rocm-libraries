// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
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

#include "field_transposition.h"
#include <algorithm>
#include <gtest/gtest.h>
#include <numeric>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace field_transposition;

namespace
{
    // (source brick, destination brick) of an intersection
    using transfer_t = std::pair<size_t, size_t>;

    struct expected_group_t
    {
        transport_t                    transport;
        std::vector<int>               ranks;
        std::vector<rocfft_location_t> locations;
        std::vector<transfer_t>        transfers;
    };

    struct case_t
    {
        const char*                   name;
        std::vector<rocfft_brick_t>   src;
        std::vector<rocfft_brick_t>   dst;
        backends_t                    backends;
        std::vector<transfer_t>       local_copies;
        std::vector<transfer_t>       peer_copies;
        std::vector<expected_group_t> groups;
    };

    rocfft_location_t loc(int rank, int device)
    {
        return rocfft_location_t(rank, device);
    }

    // packed bricks of a field of the given lengths (one batch), split into a grid of
    // grid[0] x grid[1] x ... bricks; brick i is grid cell i (axis 0 fastest)
    // and is on locations[i]
    std::vector<rocfft_brick_t> grid_of(const std::vector<size_t>&            lengths,
                                        const std::vector<size_t>&            grid,
                                        const std::vector<rocfft_location_t>& locations)
    {
        const auto                  rank = lengths.size();
        std::vector<rocfft_brick_t> bricks;
        for(size_t i = 0; i < locations.size(); ++i)
        {
            std::vector<size_t> lower(rank + 1), upper(rank + 1), strides(rank + 1);
            size_t              cell = i, stride = 1;
            for(size_t d = 0; d < rank; ++d)
            {
                lower[d] = lengths[d] * (cell % grid[d]) / grid[d];
                upper[d] = lengths[d] * (cell % grid[d] + 1) / grid[d];
                cell /= grid[d];
                strides[d] = stride;
                stride *= upper[d] - lower[d];
            }
            lower[rank]   = 0;
            upper[rank]   = 1;
            strides[rank] = stride;
            bricks.emplace_back(lower, upper, strides, locations[i]);
        }
        return bricks;
    }

    backends_t mpi_only()
    {
        backends_t backends;
        backends.mpi = true;
        return backends;
    }

    backends_t with_rccl(const std::vector<rocfft_location_t>& locations,
                         bool                                  mpi      = false,
                         bool                                  alltoall = true)
    {
        backends_t backends;
        backends.mpi = mpi;
        backends.rccl_locations.insert(locations.begin(), locations.end());
        backends.rccl_alltoall = alltoall;
        return backends;
    }

    // slabs of an 8 x 8 field along axis 1 (source) and axis 0 (destination)
    std::vector<rocfft_brick_t> slabs_along_1(const std::vector<rocfft_location_t>& locations)
    {
        return grid_of({8, 8}, {1, locations.size()}, locations);
    }
    std::vector<rocfft_brick_t> slabs_along_0(const std::vector<rocfft_location_t>& locations)
    {
        return grid_of({8, 8}, {locations.size(), 1}, locations);
    }

    // every (s, d) with s != d, s and d in [0, n)
    std::vector<transfer_t> all_to_all(size_t n)
    {
        std::vector<transfer_t> ret;
        for(size_t s = 0; s < n; ++s)
            for(size_t d = 0; d < n; ++d)
                if(s != d)
                    ret.emplace_back(s, d);
        return ret;
    }
    std::vector<transfer_t> diagonal(size_t n)
    {
        std::vector<transfer_t> ret;
        for(size_t i = 0; i < n; ++i)
            ret.emplace_back(i, i);
        return ret;
    }

    const std::vector<rocfft_location_t> four_ranks  = {loc(0, 0), loc(1, 0), loc(2, 0), loc(3, 0)};
    const std::vector<rocfft_location_t> two_devices = {loc(0, 0), loc(0, 1)};
    // two ranks with two devices each
    const std::vector<rocfft_location_t> two_by_two = {loc(0, 0), loc(0, 1), loc(1, 0), loc(1, 1)};

    // pencils of a 4 x 4 x 4 field on a 2 x 2 grid of ranks, along axis 0 (source)
    // and along axis 1 (destination), where ranks sharing the axis-2 split exchange data
    const auto pencils_along_0 = grid_of({4, 4, 4}, {1, 2, 2}, four_ranks);
    const auto pencils_along_1 = grid_of({4, 4, 4}, {2, 1, 2}, four_ranks);

    const std::vector<case_t> cases = {
        // every rank owns one brick per field and exchanges with all others, so one MPI all-to-all
        {"slabs, one MPI group",
         slabs_along_1(four_ranks),
         slabs_along_0(four_ranks),
         mpi_only(),
         diagonal(4),
         {},
         {{transport_t::mpi_alltoall, {0, 1, 2, 3}, {}, all_to_all(4)}}},
        // same, with RCCL available, and all transfers have the same size, so ncclAllToAll
        {"slabs, one RCCL group",
         slabs_along_1(four_ranks),
         slabs_along_0(four_ranks),
         with_rccl(four_ranks, true),
         diagonal(4),
         {},
         {{transport_t::rccl_alltoall, {}, four_ranks, all_to_all(4)}}},
        // ncclAllToAll is forbidden by the user, so RCCL point-to-point transfers instead
        {"slabs, ROCFFT_RCCL_BACKEND=grouped",
         slabs_along_1(four_ranks),
         slabs_along_0(four_ranks),
         with_rccl(four_ranks, true, false),
         diagonal(4),
         {},
         {{transport_t::rccl_point_to_point, {}, four_ranks, all_to_all(4)}}},
        // ranks sharing the axis-2 split only exchange among themselves, so there is one group
        // per pair and a rank never waits for ranks it has no data to exchange with
        {"independent pencil rows, MPI",
         pencils_along_0,
         pencils_along_1,
         mpi_only(),
         diagonal(4),
         {},
         {{transport_t::mpi_alltoall, {0, 1}, {}, {{0, 1}, {1, 0}}},
          {transport_t::mpi_alltoall, {2, 3}, {}, {{2, 3}, {3, 2}}}}},
        // same with RCCL, with one communicator per pair of ranks and not one over all four
        {"independent pencil rows, RCCL sub-communicators",
         pencils_along_0,
         pencils_along_1,
         with_rccl(four_ranks, true),
         diagonal(4),
         {},
         {{transport_t::rccl_alltoall, {}, {loc(0, 0), loc(1, 0)}, {{0, 1}, {1, 0}}},
          {transport_t::rccl_alltoall, {}, {loc(2, 0), loc(3, 0)}, {{2, 3}, {3, 2}}}}},
        // rank 0 only sends and rank 2 only receives
        {"ranks with bricks on one side only",
         slabs_along_1({loc(0, 0), loc(1, 0)}),
         slabs_along_0({loc(1, 0), loc(2, 0)}),
         mpi_only(),
         {{1, 0}},
         {},
         {{transport_t::mpi_point_to_point, {0, 1, 2}, {}, {{0, 0}, {0, 1}, {1, 1}}}}},
        // an MPI all-to-all needs a single send and receive buffer per rank, so point-to-point;
        // transfers between bricks of the same rank are copies, not messages
        {"several bricks per rank",
         slabs_along_1(two_by_two),
         slabs_along_0(two_by_two),
         mpi_only(),
         diagonal(4),
         {{0, 1}, {1, 0}, {2, 3}, {3, 2}},
         {{transport_t::mpi_point_to_point,
           {0, 1},
           {},
           {{0, 2}, {0, 3}, {1, 2}, {1, 3}, {2, 0}, {2, 1}, {3, 0}, {3, 1}}}}},
        // nothing leaves a device, so there is no communication and no communicator is needed
        {"local copies only, bricks on their own devices",
         slabs_along_1(two_devices),
         grid_of({8, 8}, {1, 2}, two_devices),
         backends_t{},
         diagonal(2),
         {},
         {}},
        // same, with every brick on a single device
        {"local copies only, bricks on one device",
         slabs_along_1({loc(0, 0), loc(0, 0)}),
         slabs_along_0({loc(0, 0), loc(0, 0)}),
         backends_t{},
         {{0, 0}, {0, 1}, {1, 0}, {1, 1}},
         {},
         {}},
        // devices of one process exchange data directly (peer copies) if RCCL is unavailable
        {"devices of a process, without RCCL",
         slabs_along_1(two_devices),
         slabs_along_0(two_devices),
         backends_t{},
         diagonal(2),
         {{0, 1}, {1, 0}},
         {}},
        // devices of one process use RCCL if available
        {"devices of a process, with RCCL",
         slabs_along_1(two_devices),
         slabs_along_0(two_devices),
         with_rccl(two_devices),
         diagonal(2),
         {},
         {{transport_t::rccl_alltoall, {}, two_devices, {{0, 1}, {1, 0}}}}},
        // RCCL can only be used between locations of its communicator, so peer copies instead
        {"devices of a process, a member outside of the RCCL communicator",
         slabs_along_1(two_devices),
         slabs_along_0(two_devices),
         with_rccl({loc(0, 0), loc(0, 2)}),
         diagonal(2),
         {{0, 1}, {1, 0}},
         {}},
        // 7 = 2 + 2 + 3 rows, which gives slots of unequal sizes
        {"unequal slots, RCCL",
         grid_of({7, 9}, {1, 3}, {loc(0, 0), loc(0, 1), loc(0, 2)}),
         grid_of({7, 9}, {3, 1}, {loc(0, 0), loc(0, 1), loc(0, 2)}),
         with_rccl({loc(0, 0), loc(0, 1), loc(0, 2)}),
         diagonal(3),
         {},
         {{transport_t::rccl_point_to_point,
           {},
           {loc(0, 0), loc(0, 1), loc(0, 2)},
           all_to_all(3)}}},
    };

    std::vector<transfer_t> transfers_of(const decisions_t&         decisions,
                                         const std::vector<size_t>& ts)
    {
        std::vector<transfer_t> ret;
        for(auto t : ts)
            ret.emplace_back(decisions.intersections[t].src_brick,
                             decisions.intersections[t].dst_brick);
        return ret;
    }

    size_t volume(const std::vector<rocfft_brick_t>& bricks)
    {
        return std::accumulate(
            bricks.begin(), bricks.end(), size_t{0}, [](size_t sum, const rocfft_brick_t& b) {
                return sum + b.layout.logical_count();
            });
    }
}

TEST(field_transposition_test, groups_and_transports)
{
    for(const auto& c : cases)
    {
        const auto decisions = decide(c.src, c.dst, c.backends);
        SCOPED_TRACE(std::string(c.name) + "\n" + decisions.str());

        EXPECT_EQ(transfers_of(decisions, decisions.local_copies), c.local_copies);
        EXPECT_EQ(transfers_of(decisions, decisions.peer_copies), c.peer_copies);
        ASSERT_EQ(decisions.groups.size(), c.groups.size());
        for(size_t g = 0; g < c.groups.size(); ++g)
        {
            const auto& group = decisions.groups[g];
            EXPECT_EQ(to_string(group.transport), to_string(c.groups[g].transport));
            EXPECT_EQ(group.ranks, c.groups[g].ranks);
            EXPECT_EQ(group.locations, c.groups[g].locations);
            EXPECT_EQ(transfers_of(decisions, group.transfers), c.groups[g].transfers);
        }
    }
}

// every rank computes the same decisions, so they must not depend on anything but
// the bricks and backends, and must cover each intersection exactly once
TEST(field_transposition_test, intersections_are_listed_once_in_order)
{
    for(const auto& c : cases)
    {
        const auto decisions = decide(c.src, c.dst, c.backends);
        SCOPED_TRACE(std::string(c.name) + "\n" + decisions.str());

        const auto& xs = decisions.intersections;
        for(size_t t = 1; t < xs.size(); ++t)
            EXPECT_LT(std::make_pair(xs[t - 1].src_brick, xs[t - 1].dst_brick),
                      std::make_pair(xs[t].src_brick, xs[t].dst_brick));
        size_t count = 0;
        for(const auto& x : xs)
        {
            EXPECT_FALSE(x.data.is_empty());
            count += x.data.logical_count();
        }
        EXPECT_EQ(count, volume(c.src));
        EXPECT_EQ(count, volume(c.dst));

        std::vector<size_t> all = decisions.local_copies;
        all.insert(all.end(), decisions.peer_copies.begin(), decisions.peer_copies.end());
        for(const auto& group : decisions.groups)
        {
            EXPECT_TRUE(std::is_sorted(group.transfers.begin(), group.transfers.end()));
            all.insert(all.end(), group.transfers.begin(), group.transfers.end());
        }
        std::sort(all.begin(), all.end());
        std::vector<size_t> expected(xs.size());
        std::iota(expected.begin(), expected.end(), size_t{0});
        EXPECT_EQ(all, expected);

        EXPECT_EQ(decide(c.src, c.dst, c.backends).str(), decisions.str());
    }
}

TEST(field_transposition_test, moving_data_between_ranks_requires_mpi)
{
    EXPECT_THROW(decide(slabs_along_1(four_ranks), slabs_along_0(four_ranks), backends_t{}),
                 std::invalid_argument);
    // RCCL connects the ranks' devices, but not the ranks
    EXPECT_THROW(decide(slabs_along_1(four_ranks),
                        slabs_along_0(four_ranks),
                        with_rccl({loc(0, 0), loc(1, 0)})),
                 std::invalid_argument);
    EXPECT_NO_THROW(
        decide(slabs_along_1(four_ranks), slabs_along_0(four_ranks), with_rccl(four_ranks)));
}
