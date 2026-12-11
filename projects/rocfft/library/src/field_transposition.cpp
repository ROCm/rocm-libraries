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
#include <map>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace field_transposition
{
    namespace
    {
        // disjoint sets of dense indices
        class disjoint_sets_t
        {
        public:
            explicit disjoint_sets_t(size_t count)
                : parent(count)
            {
                std::iota(parent.begin(), parent.end(), size_t{0});
            }

            size_t root(size_t i)
            {
                while(parent[i] != i)
                {
                    parent[i] = parent[parent[i]];
                    i         = parent[i];
                }
                return i;
            }

            void merge(size_t a, size_t b)
            {
                parent[root(a)] = root(b);
            }

        private:
            std::vector<size_t> parent;
        };

        template <typename Member>
        struct connected_group_t
        {
            std::vector<Member> members;
            std::vector<size_t> transfers;
        };

        // Splits transfers (increasing) into groups whose members only exchange data
        // with each other, by increasing first transfer. `ends(t)` returns the members
        // that transfer t connects.
        template <typename Member, typename Ends>
        std::vector<connected_group_t<Member>>
            connected_groups(const std::vector<size_t>& transfers, Ends ends)
        {
            std::map<Member, size_t> member_index;
            for(auto t : transfers)
            {
                const auto [a, b] = ends(t);
                member_index.emplace(a, member_index.size());
                member_index.emplace(b, member_index.size());
            }
            disjoint_sets_t sets(member_index.size());
            for(auto t : transfers)
            {
                const auto [a, b] = ends(t);
                sets.merge(member_index.at(a), member_index.at(b));
            }

            std::map<size_t, size_t>               group_of_root;
            std::vector<std::set<Member>>          members;
            std::vector<connected_group_t<Member>> ret;
            for(auto t : transfers)
            {
                const auto [a, b] = ends(t);
                const auto [it, inserted]
                    = group_of_root.emplace(sets.root(member_index.at(a)), ret.size());
                if(inserted)
                {
                    ret.emplace_back();
                    members.emplace_back();
                }
                members[it->second].insert({a, b});
                ret[it->second].transfers.push_back(t);
            }
            for(size_t g = 0; g < ret.size(); ++g)
                ret[g].members.assign(members[g].begin(), members[g].end());
            return ret;
        }

        template <typename T>
        std::string to_str(const std::vector<T>& values)
        {
            std::stringstream ss;
            ss << "{";
            for(size_t i = 0; i < values.size(); ++i)
            {
                ss << (i ? ", " : "");
                if constexpr(std::is_same_v<T, rocfft_location_t>)
                    ss << values[i].str();
                else
                    ss << values[i];
            }
            ss << "}";
            return ss.str();
        }
    }

    bool is_rccl(transport_t transport)
    {
        return transport == transport_t::rccl_alltoall
               || transport == transport_t::rccl_point_to_point;
    }

    bool group_t::operator==(const group_t& other) const
    {
        return transport == other.transport && ranks == other.ranks && locations == other.locations
               && transfers == other.transfers;
    }

    std::string to_string(transport_t transport)
    {
        switch(transport)
        {
        case transport_t::mpi_alltoall:
            return "MPI_Ialltoall(v)";
        case transport_t::mpi_point_to_point:
            return "MPI_Isend/MPI_Irecv";
        case transport_t::rccl_alltoall:
            return "ncclAllToAll";
        case transport_t::rccl_point_to_point:
            return "grouped ncclSend/ncclRecv";
        }
        throw std::invalid_argument("unknown transport_t value");
    }

    std::string decisions_t::str() const
    {
        std::stringstream ss;
        ss << intersections.size() << " intersections, local copies " << to_str(local_copies)
           << ", peer copies " << to_str(peer_copies) << ", " << groups.size() << " groups";
        for(const auto& group : groups)
        {
            ss << "\n  " << to_string(group.transport) << " between "
               << (is_rccl(group.transport) ? "locations " + to_str(group.locations)
                                            : "ranks " + to_str(group.ranks))
               << ": transfers " << to_str(group.transfers);
        }
        return ss.str();
    }

    decisions_t decide(const std::vector<rocfft_brick_t>& src,
                       const std::vector<rocfft_brick_t>& dst,
                       const backends_t&                  backends)
    {
        decisions_t ret;
        for(size_t s = 0; s < src.size(); ++s)
        {
            for(size_t d = 0; d < dst.size(); ++d)
            {
                auto data
                    = data_set_t::make_contiguous_intersection_of(src[s].layout, dst[d].layout);
                if(!data.is_empty())
                    ret.intersections.push_back({s, d, std::move(data)});
            }
        }

        auto ends = [&](size_t t) {
            const auto& x = ret.intersections[t];
            return std::make_pair(src[x.src_brick].location, dst[x.dst_brick].location);
        };

        std::vector<size_t> exchanges;
        for(size_t t = 0; t < ret.intersections.size(); ++t)
        {
            const auto [from, to] = ends(t);
            (from == to ? ret.local_copies : exchanges).push_back(t);
        }

        // RCCL groups connect locations; groups with a location outside of the RCCL
        // communicator are handled without RCCL
        std::vector<size_t> without_rccl;
        if(backends.rccl_locations.empty())
            without_rccl = exchanges;
        else
        {
            for(auto& group : connected_groups<rocfft_location_t>(exchanges, ends))
            {
                if(!std::all_of(group.members.begin(),
                                group.members.end(),
                                [&](const rocfft_location_t& loc) {
                                    return backends.rccl_locations.contains(loc);
                                }))
                {
                    without_rccl.insert(
                        without_rccl.end(), group.transfers.begin(), group.transfers.end());
                    continue;
                }

                // ncclAllToAll sends one slot of equal size from every member to every other
                const auto n     = group.members.size();
                const auto count = ret.intersections[group.transfers.front()].data.logical_count();
                bool alltoall    = backends.rccl_alltoall && group.transfers.size() == n * (n - 1);
                std::set<std::pair<rocfft_location_t, rocfft_location_t>> pairs;
                for(auto t : group.transfers)
                {
                    alltoall = alltoall && pairs.insert(ends(t)).second
                               && ret.intersections[t].data.logical_count() == count;
                }
                ret.groups.push_back(
                    {alltoall ? transport_t::rccl_alltoall : transport_t::rccl_point_to_point,
                     {},
                     std::move(group.members),
                     std::move(group.transfers)});
            }
            std::sort(without_rccl.begin(), without_rccl.end());
        }

        // without RCCL, devices of a process exchange data with peer copies and
        // processes exchange data with MPI
        std::vector<size_t> between_ranks;
        for(auto t : without_rccl)
        {
            const auto [from, to] = ends(t);
            (from.comm_rank == to.comm_rank ? ret.peer_copies : between_ranks).push_back(t);
        }
        if(!between_ranks.empty() && !backends.mpi)
            throw std::invalid_argument("field transposition moves data between ranks, but MPI is "
                                        "not available");

        // MPI_Ialltoall(v) takes one send and one receive buffer per rank
        std::map<int, size_t> src_bricks_on, dst_bricks_on;
        for(const auto& brick : src)
            ++src_bricks_on[brick.location.comm_rank];
        for(const auto& brick : dst)
            ++dst_bricks_on[brick.location.comm_rank];
        auto rank_ends = [&](size_t t) {
            const auto [from, to] = ends(t);
            return std::make_pair(from.comm_rank, to.comm_rank);
        };
        for(auto& group : connected_groups<int>(between_ranks, rank_ends))
        {
            const bool alltoall
                = std::all_of(group.members.begin(), group.members.end(), [&](int rank) {
                      return src_bricks_on[rank] == 1 && dst_bricks_on[rank] == 1;
                  });
            ret.groups.push_back(
                {alltoall ? transport_t::mpi_alltoall : transport_t::mpi_point_to_point,
                 std::move(group.members),
                 {},
                 std::move(group.transfers)});
        }

        std::sort(ret.groups.begin(), ret.groups.end(), [](const group_t& a, const group_t& b) {
            return a.transfers.front() < b.transfers.front();
        });
        return ret;
    }
}
