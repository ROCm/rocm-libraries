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

// Creates the communicators and plan items of field transpositions, as decided by
// the decide function of the field_transposition namespace. Backend specific plan
// building for field transpositions exists only here.

#include "../../shared/precision_type.h"
#include "field_transposition.h"
#include "logging.h"
#include "plan.h"
#include "rocfft_current_function.h"
#include "rocfft_mpi.h"
#include "tree_node.h"

#include <algorithm>
#include <memory>
#include <numeric>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace field_transposition
{
    class plan_items_t
    {
    public:
        using field_view_t = rocfft_plan_t::field_view_t;

        plan_items_t(rocfft_plan_t&      _plan,
                     const field_view_t& _src,
                     const field_view_t& _dst,
                     const decisions_t&  _decisions)
            : plan(_plan)
            , src(_src)
            , dst(_dst)
            , decisions(_decisions)
            , local_comm_rank(_plan.desc.get_local_comm_rank())
            , src_array_type(_src.array_type)
            , dst_array_type(_dst.array_type)
            , elem_size(element_size(_plan.precision, _src.array_type))
            , group_name("transpose_from_" + _src.group_name + "_into_" + _dst.group_name)
            , first_item(_plan.multiPlan.size())
            , src_writers(_src.field.num_bricks())
            , dst_users(_dst.field.num_bricks())
        {
        }

        // Adds the transposition's items to the plan. Returns the items that later
        // operations on the destination may depend on.
        std::vector<size_t> build()
        {
            find_in_place_intersections();
            reject_overlaps();

            // communicators are created before any item, as creation is collective over
            // the plan's communicator and a rank failing to create items must not skip it
#ifdef ROCFFT_RCCL_ENABLE
            std::vector<rocfft_rccl_comm_t> rccl_comms(decisions.groups.size());
            for(size_t g = 0; g < decisions.groups.size(); ++g)
            {
                if(is_rccl(decisions.groups[g].transport))
                    rccl_comms[g] = rccl_communicator(decisions.groups[g]);
            }
#endif
            auto subcomm = mpi_subcommunicator();

            for(auto t : decisions.local_copies)
                add_local_copy(t);
            for(auto t : decisions.peer_copies)
                add_point_to_point(t);
            for(size_t g = 0; g < decisions.groups.size(); ++g)
            {
                const auto& group = decisions.groups[g];
                switch(group.transport)
                {
                case transport_t::mpi_alltoall:
                    add_mpi_alltoall(group, subcomm);
                    break;
                case transport_t::mpi_point_to_point:
                    for(auto t : group.transfers)
                        add_point_to_point(t);
                    break;
#ifdef ROCFFT_RCCL_ENABLE
                case transport_t::rccl_alltoall:
                    add_rccl_alltoall(group, rccl_comms[g]);
                    break;
                case transport_t::rccl_point_to_point:
                    add_rccl_point_to_point(group, rccl_comms[g]);
                    break;
#else
                case transport_t::rccl_alltoall:
                case transport_t::rccl_point_to_point:
                    throw std::logic_error("RCCL transport chosen without RCCL support");
#endif
                }
            }

            std::sort(ret.begin(), ret.end());
            ret.erase(std::unique(ret.begin(), ret.end()), ret.end());
            return ret;
        }

    private:
        rocfft_plan_t&      plan;
        const field_view_t& src;
        const field_view_t& dst;
        const decisions_t&  decisions;
        const int           local_comm_rank;
        // array types of the field views, read once here
        const rocfft_array_type src_array_type, dst_array_type;
        const size_t            elem_size;
        const std::string       group_name;
        // items of the plan before the transposition's
        const size_t first_item;
        // dependencies per brick, computed once
        std::vector<std::optional<std::vector<size_t>>> src_writers;
        std::vector<std::optional<std::vector<size_t>>> dst_users;
        // per intersection, true if its source and destination are the same addresses
        std::vector<bool> in_place;

        std::vector<size_t> ret;

        void find_in_place_intersections()
        {
            in_place.assign(decisions.intersections.size(), false);
            for(auto t : decisions.local_copies)
            {
                const auto& x = decisions.intersections[t];
                const auto& s = src.field.get_brick(x.src_brick);
                const auto& d = dst.field.get_brick(x.dst_brick);
                if(src.buffers[x.src_brick] != dst.buffers[x.dst_brick]
                   || x.data.offset_in(s.layout) != x.data.offset_in(d.layout))
                    continue;
                // strides along axes of a single element are never used
                const auto lengths     = x.data.lengths_and_batches();
                const auto src_strides = s.layout.strides_and_distances();
                const auto dst_strides = d.layout.strides_and_distances();
                bool       same        = true;
                for(size_t i = 0; i < lengths.size(); ++i)
                    same = same && (lengths[i] == 1 || src_strides[i] == dst_strides[i]);
                in_place[t] = same;
            }
        }

        // no ordering is wired between the transposition's own items, so a buffer
        // must not be both read and written by them
        void reject_overlaps() const
        {
            std::vector<bool> read(src.field.num_bricks()), written(dst.field.num_bricks());
            for(size_t t = 0; t < decisions.intersections.size(); ++t)
            {
                if(in_place[t])
                    continue;
                read[decisions.intersections[t].src_brick]    = true;
                written[decisions.intersections[t].dst_brick] = true;
            }
            for(size_t s = 0; s < read.size(); ++s)
            {
                if(!read[s])
                    continue;
                const auto& location = src.field.get_brick(s).location;
                for(size_t d = 0; d < written.size(); ++d)
                {
                    if(written[d] && dst.field.get_brick(d).location == location
                       && dst.buffers[d] == src.buffers[s])
                        throw std::invalid_argument("field transposition both reads and writes "
                                                    + src.buffers[s].str() + " on location "
                                                    + location.str());
                }
            }
        }

        // earlier items of the brick's rank writing its buffer, or also reading it
        std::vector<size_t>
            earlier_items(const rocfft_brick_t& brick, const BufferPtr& buffer, bool readers) const
        {
            std::vector<size_t> items;
            for(size_t i = 0; i < first_item; ++i)
            {
                const auto& item = plan.multiPlan[i];
                if(item && item->ExecutesOnRank(brick.location.comm_rank)
                   && (item->WritesToBuffer(buffer) || (readers && item->ReadsFromBuffer(buffer))))
                    items.push_back(i);
            }
            return items;
        }

        // read after write
        const std::vector<size_t>& writers_of_src(size_t b)
        {
            auto& deps = src_writers[b];
            if(!deps)
                deps = earlier_items(src.field.get_brick(b), src.buffers[b], false);
            return *deps;
        }

        // write after read, write after write
        const std::vector<size_t>& users_of_dst(size_t b)
        {
            auto& deps = dst_users[b];
            if(!deps)
                deps = earlier_items(dst.field.get_brick(b), dst.buffers[b], true);
            return *deps;
        }

        std::string label(const char* what, size_t t) const
        {
            const auto& x = decisions.intersections[t];
            return std::string(what) + " " + std::to_string(x.src_brick) + " -> "
                   + std::to_string(x.dst_brick);
        }

        template <typename Item>
        size_t
            add(std::unique_ptr<Item>&& item, std::vector<size_t> antecedents, std::string&& what)
        {
            std::sort(antecedents.begin(), antecedents.end());
            antecedents.erase(std::unique(antecedents.begin(), antecedents.end()),
                              antecedents.end());
            item->group       = group_name;
            item->description = std::move(what);
            return plan.AddMultiPlanItem(std::move(item), antecedents);
        }

        void add_local_copy(size_t t)
        {
            const auto& x = decisions.intersections[t];
            if(in_place[t])
            {
                // nothing to move, as the data is ready once its writers are done
                const auto& writers = writers_of_src(x.src_brick);
                ret.insert(ret.end(), writers.begin(), writers.end());
                return;
            }
            const auto& s     = src.field.get_brick(x.src_brick);
            const auto& d     = dst.field.get_brick(x.dst_brick);
            auto        deps  = writers_of_src(x.src_brick);
            const auto& users = users_of_dst(x.dst_brick);
            deps.insert(deps.end(), users.begin(), users.end());
            ret.push_back(add(transpose_brick(local_comm_rank,
                                              s.location,
                                              x.data.lengths_and_batches(),
                                              plan.precision,
                                              src_array_type,
                                              src.buffers[x.src_brick],
                                              x.data.offset_in(s.layout),
                                              s.layout.strides_and_distances(),
                                              dst.buffers[x.dst_brick],
                                              x.data.offset_in(d.layout),
                                              d.layout.strides_and_distances(),
                                              label("copy", t)),
                              std::move(deps),
                              label("copy", t)));
        }

        // packs intersection t from its source brick into buffer, at offset
        size_t add_pack(size_t t, const BufferPtr& buffer, size_t offset)
        {
            const auto& x = decisions.intersections[t];
            const auto& s = src.field.get_brick(x.src_brick);
            return add(transpose_brick(local_comm_rank,
                                       s.location,
                                       x.data.lengths_and_batches(),
                                       plan.precision,
                                       src_array_type,
                                       src.buffers[x.src_brick],
                                       x.data.offset_in(s.layout),
                                       s.layout.strides_and_distances(),
                                       buffer,
                                       offset,
                                       x.data.strides_and_distances(),
                                       label("pack", t)),
                       writers_of_src(x.src_brick),
                       label("pack", t));
        }

        // unpacks intersection t from buffer, at offset, into its destination brick,
        // once the communication item comm has received it
        void add_unpack(size_t t, const BufferPtr& buffer, size_t offset, size_t comm)
        {
            const auto& x    = decisions.intersections[t];
            const auto& d    = dst.field.get_brick(x.dst_brick);
            auto        deps = users_of_dst(x.dst_brick);
            deps.push_back(comm);
            ret.push_back(add(transpose_brick(local_comm_rank,
                                              d.location,
                                              x.data.lengths_and_batches(),
                                              plan.precision,
                                              dst_array_type,
                                              buffer,
                                              offset,
                                              x.data.strides_and_distances(),
                                              dst.buffers[x.dst_brick],
                                              x.data.offset_in(d.layout),
                                              d.layout.strides_and_distances(),
                                              label("unpack", t)),
                              std::move(deps),
                              label("unpack", t)));
        }

        // hipMemcpyPeerAsync within a process, MPI_Isend/MPI_Irecv between processes
        void add_point_to_point(size_t t)
        {
            const auto& x      = decisions.intersections[t];
            const auto& s      = src.field.get_brick(x.src_brick);
            const auto& d      = dst.field.get_brick(x.dst_brick);
            const auto  count  = x.data.logical_count();
            const auto  pack   = plan.tempBuffers.emplace(s.location, count * elem_size);
            const auto  recv   = plan.tempBuffers.emplace(d.location, count * elem_size);
            const auto  packed = add_pack(t, pack, 0);
            const auto  send   = add(std::make_unique<CommPointToPoint>(local_comm_rank,
                                                                     plan.precision,
                                                                     src_array_type,
                                                                     count,
                                                                     s.location,
                                                                     pack,
                                                                     0,
                                                                     d.location,
                                                                     recv,
                                                                     0),
                                  {packed},
                                  label("send", t));
            add_unpack(t, recv, 0, send);
        }

        // communicator of the local rank's MPI all-to-all group, if any group is
        // narrower than the plan's communicator, and empty if the local rank is in none
        std::optional<MPI_Comm_wrapper_t> mpi_subcommunicator() const
        {
            std::optional<MPI_Comm_wrapper_t> subcomm;
#ifdef ROCFFT_MPI_ENABLE
            const auto       comm_size = static_cast<size_t>(plan.desc.get_local_comm_size());
            bool             narrower  = false;
            std::vector<int> local_group;
            for(const auto& group : decisions.groups)
            {
                if(group.transport != transport_t::mpi_alltoall)
                    continue;
                narrower = narrower || group.ranks.size() < comm_size;
                if(std::binary_search(group.ranks.begin(), group.ranks.end(), local_comm_rank))
                    local_group = group.ranks;
            }
            // collective, so every rank creates its group's subcommunicator at once
            if(narrower)
                subcomm = make_subcommunicator(plan.desc.mpi_comm, local_group);
#endif
            return subcomm;
        }

        static rocfft_location_t location_on_rank(const field_view_t& view, int rank)
        {
            for(const auto& brick : view.field.get_bricks())
            {
                if(brick.location.comm_rank == rank)
                    return brick.location;
            }
            throw std::logic_error("no brick on rank " + std::to_string(rank));
        }

        // every member rank, as a rank of the plan's communicator, owns one brick per
        // field and sends from (resp. receives into) one buffer, in slots ordered by
        // peer rank
        void add_mpi_alltoall(const group_t& group, std::optional<MPI_Comm_wrapper_t>& subcomm)
        {
            const auto& ranks    = group.ranks;
            const auto  n        = ranks.size();
            auto        position = [&](int rank) {
                return static_cast<size_t>(std::lower_bound(ranks.begin(), ranks.end(), rank)
                                           - ranks.begin());
            };
            auto ends = [&](size_t t) {
                const auto& x = decisions.intersections[t];
                return std::make_pair(
                    position(src.field.get_brick(x.src_brick).location.comm_rank),
                    position(dst.field.get_brick(x.dst_brick).location.comm_rank));
            };

            // counts by member, then by peer; members exchange at most one intersection
            std::vector<std::vector<size_t>> send_counts(n, std::vector<size_t>(n));
            std::vector<std::vector<size_t>> recv_counts(n, std::vector<size_t>(n));
            for(auto t : group.transfers)
            {
                const auto [a, b] = ends(t);
                const auto count  = decisions.intersections[t].data.logical_count();
                send_counts[a][b] = count;
                recv_counts[b][a] = count;
            }
            auto offsets_of = [](const std::vector<size_t>& counts) {
                std::vector<size_t> offsets(counts.size());
                std::exclusive_scan(counts.begin(), counts.end(), offsets.begin(), size_t{0});
                return offsets;
            };
            std::vector<std::vector<size_t>> send_offsets, recv_offsets;
            std::vector<BufferPtr>           send_bufs, recv_bufs;
            for(size_t i = 0; i < n; ++i)
            {
                send_offsets.push_back(offsets_of(send_counts[i]));
                recv_offsets.push_back(offsets_of(recv_counts[i]));
                const auto send_elems
                    = std::accumulate(send_counts[i].begin(), send_counts[i].end(), size_t{0});
                const auto recv_elems
                    = std::accumulate(recv_counts[i].begin(), recv_counts[i].end(), size_t{0});
                send_bufs.push_back(plan.tempBuffers.emplace(location_on_rank(src, ranks[i]),
                                                             send_elems * elem_size));
                recv_bufs.push_back(plan.tempBuffers.emplace(location_on_rank(dst, ranks[i]),
                                                             recv_elems * elem_size));
            }

            std::vector<size_t> packs;
            for(auto t : group.transfers)
            {
                const auto [a, b] = ends(t);
                packs.push_back(add_pack(t, send_bufs[a], send_offsets[a][b]));
            }

            std::unique_ptr<CommAllToAll> alltoall;
            if(std::binary_search(ranks.begin(), ranks.end(), local_comm_rank))
            {
                const auto i = position(local_comm_rank);
                alltoall     = std::make_unique<CommAllToAll>(plan.precision,
                                                          src_array_type,
                                                          send_offsets[i],
                                                          send_counts[i],
                                                          recv_offsets[i],
                                                          recv_counts[i],
                                                          send_bufs[i],
                                                          recv_bufs[i],
                                                          std::move(subcomm),
                                                          ranks);
            }
            else
            {
                const std::vector<size_t> none;
                alltoall = std::make_unique<CommAllToAll>(plan.precision,
                                                          src_array_type,
                                                          none,
                                                          none,
                                                          none,
                                                          none,
                                                          BufferPtr{},
                                                          BufferPtr{},
                                                          std::nullopt,
                                                          ranks);
            }
            const auto comm = add(std::move(alltoall), packs, "MPI all-to-all");

            for(auto t : group.transfers)
            {
                const auto [a, b] = ends(t);
                add_unpack(t, recv_bufs[b], recv_offsets[b][a], comm);
            }
        }

#ifdef ROCFFT_RCCL_ENABLE
        // the plan's RCCL communicator if its locations are the group's; otherwise a
        // communicator over the group's locations, cached by location set. Collective
        // over the plan's communicator, so ranks outside of the group take part, too.
        rocfft_rccl_comm_t rccl_communicator(const group_t& group) const
        {
            const std::set<rocfft_location_t> members(group.locations.begin(),
                                                      group.locations.end());
            const auto                        plan_locations = plan.rccl.get_locations();
            if(members == std::set<rocfft_location_t>(plan_locations.begin(), plan_locations.end()))
                return plan.rccl;
#ifdef ROCFFT_MPI_ENABLE
            if(plan.desc.get_local_comm_size() > 1)
                return rocfft_rccl_comm_t::create(plan.desc.mpi_comm, local_comm_rank, members);
#endif
            std::set<int> devices;
            for(const auto& location : members)
                devices.insert(location.device);
            return rocfft_rccl_comm_t::create(devices);
        }

        // every member sends one slot of count elements to every other member, slots
        // being ordered by NCCL rank in each member's send and receive buffers
        void add_rccl_alltoall(const group_t& group, const rocfft_rccl_comm_t& comm)
        {
            const auto locations = comm.get_locations();
            const auto n         = locations.size();
            const auto count
                = decisions.intersections[group.transfers.front()].data.logical_count();
            std::vector<CommRCCLAllToAll::agent_t> agents(n);
            for(size_t r = 0; r < n; ++r)
            {
                agents[r].sendBuffer
                    = plan.tempBuffers.emplace(locations[r], n * count * elem_size);
                agents[r].recvBuffer
                    = plan.tempBuffers.emplace(locations[r], n * count * elem_size);
            }
            auto ends = [&](size_t t) {
                const auto& x = decisions.intersections[t];
                return std::make_pair(
                    static_cast<size_t>(comm.get_rank(src.field.get_brick(x.src_brick).location)),
                    static_cast<size_t>(comm.get_rank(dst.field.get_brick(x.dst_brick).location)));
            };

            std::vector<size_t> packs;
            for(auto t : group.transfers)
            {
                const auto [a, b] = ends(t);
                packs.push_back(add_pack(t, agents[a].sendBuffer, b * count));
            }
            std::vector<BufferPtr> recv_bufs;
            for(const auto& agent : agents)
                recv_bufs.push_back(agent.recvBuffer);
            const auto alltoall
                = add(std::make_unique<CommRCCLAllToAll>(
                          comm, plan.precision, src_array_type, count, std::move(agents)),
                      packs,
                      "ncclAllToAll");
            for(auto t : group.transfers)
            {
                const auto [a, b] = ends(t);
                add_unpack(t, recv_bufs[b], a * count, alltoall);
            }
        }

        void add_rccl_point_to_point(const group_t& group, const rocfft_rccl_comm_t& comm)
        {
            auto grouped = std::make_unique<CommRCCLGrouped>(comm, plan.precision, src_array_type);
            std::vector<size_t>    packs;
            std::vector<BufferPtr> recv_bufs;
            for(auto t : group.transfers)
            {
                const auto& x     = decisions.intersections[t];
                const auto& s     = src.field.get_brick(x.src_brick);
                const auto& d     = dst.field.get_brick(x.dst_brick);
                const auto  count = x.data.logical_count();
                const auto  pack  = plan.tempBuffers.emplace(s.location, count * elem_size);
                const auto  recv  = plan.tempBuffers.emplace(d.location, count * elem_size);
                packs.push_back(add_pack(t, pack, 0));
                grouped->AddTransfer<rccl_op::send>(
                    d.location, s.location, pack, 0, count, local_comm_rank);
                grouped->AddTransfer<rccl_op::recv>(
                    s.location, d.location, recv, 0, count, local_comm_rank);
                recv_bufs.push_back(recv);
            }
            const auto sendrecv = add(std::move(grouped), packs, "grouped ncclSend/ncclRecv");
            for(size_t i = 0; i < group.transfers.size(); ++i)
                add_unpack(group.transfers[i], recv_bufs[i], 0, sendrecv);
        }
#endif
    };
}

std::vector<size_t> rocfft_plan_t::GlobalTranspose(const field_view_t&        input,
                                                   const field_view_t&        output,
                                                   const std::vector<size_t>& antecedents)
{
    if(input.precision != output.precision)
        throw std::invalid_argument(
            "Inconsistent precisions between input and output field views given to "
            + ROCFFT_CURRENT_FUNCTION);
    if(array_type_is_complex(input.array_type) != array_type_is_complex(output.array_type))
        throw std::invalid_argument(
            "Inconsistent array types between input and output field views given to "
            + ROCFFT_CURRENT_FUNCTION);
    if(input.field.get_global_data_range() != output.field.get_global_data_range())
        throw std::invalid_argument(
            "Inconsistent full data ranges between input and output field views given to "
            + ROCFFT_CURRENT_FUNCTION);
    // the transposition waits for every earlier item accessing its buffers
    if(std::any_of(antecedents.begin(), antecedents.end(), [this](size_t i) {
           return i >= multiPlan.size();
       }))
        throw std::invalid_argument("Invalid antecedent given to " + ROCFFT_CURRENT_FUNCTION);

    field_transposition::backends_t backends;
    backends.mpi = desc.get_local_comm_size() > 1;
#ifdef ROCFFT_RCCL_ENABLE
    if(rccl)
    {
        const auto locations = rccl.get_locations();
        backends.rccl_locations.insert(locations.begin(), locations.end());
    }
    backends.rccl_alltoall = rccl_alltoall;
#endif

    auto make_decisions = [&]() {
        auto decisions = field_transposition::decide(
            input.field.get_bricks(), output.field.get_bricks(), backends);
        if(LOG_PLAN_ENABLED())
            log_plan("field transposition from " + input.group_name + " into " + output.group_name
                     + ": " + decisions.str() + "\n");
        return decisions;
    };
    auto decisions = make_decisions();
    if(std::none_of(decisions.groups.begin(), decisions.groups.end(), [](const auto& group) {
           return field_transposition::is_rccl(group.transport);
       }))
        return field_transposition::plan_items_t(*this, input, output, decisions).build();

    // RCCL may fail on some ranks only, so all ranks agree on whether to fall back to
    // transports without RCCL, discarding the items and buffers created meanwhile
    const size_t        multiPlanRollback   = multiPlan.size();
    const size_t        tempBuffersRollback = tempBuffers.size();
    std::vector<size_t> ret;
    int                 rccl_ok = 0;
    try
    {
        ret     = field_transposition::plan_items_t(*this, input, output, decisions).build();
        rccl_ok = 1;
    }
    catch(const std::exception& e)
    {
        if(LOG_PLAN_ENABLED())
            log_plan(std::string("field transposition could not use RCCL: ") + e.what() + "\n");
    }
    catch(...)
    {
        if(LOG_PLAN_ENABLED())
            log_plan("field transposition could not use RCCL: unknown exception\n");
    }
#ifdef ROCFFT_MPI_ENABLE
    if(desc.get_local_comm_size() > 1
       && MPI_Allreduce(MPI_IN_PLACE, &rccl_ok, 1, MPI_INT, MPI_MIN, desc.mpi_comm) != MPI_SUCCESS)
        throw std::runtime_error("MPI_Allreduce failed in " + ROCFFT_CURRENT_FUNCTION);
#endif
    if(rccl_ok)
        return ret;

    multiPlan.resize(multiPlanRollback);
    multiPlanAntecedents.resize(multiPlanRollback);
    tempBuffers.truncate(tempBuffersRollback);
    backends.rccl_locations.clear();
    decisions = make_decisions();
    return field_transposition::plan_items_t(*this, input, output, decisions).build();
}
