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

#ifndef ROCFFT_FIELD_TRANSPOSITION_H
#define ROCFFT_FIELD_TRANSPOSITION_H

#include <set>
#include <string>
#include <vector>

#include "data_set.h"
#include "rocfft_brick.h"
#include "rocfft_location.h"

/**
 * Decisions of a field transposition, i.e., of how the data of a source field's bricks
 * reaches the bricks of a destination field covering the same global data range.
 *
 * Decisions are pure functions of the bricks' locations and layouts and of the available
 * backends, so every rank computes them from the global field description and reaches
 * the same ones without communicating. The GlobalTranspose member function of
 * `rocfft_plan_t` turns them into communicators and plan items, and nothing else in
 * plan building selects transports.
 */
namespace field_transposition
{
    /**
     * Backends available to a transposition, as read from the plan.
     */
    struct backends_t
    {
        // MPI connects the ranks of the plan's communicator (required by any transfer
        // between ranks)
        bool mpi = false;
        // locations (rank of the plan's communicator and device) of the plan's RCCL
        // communicator, empty if RCCL is unavailable
        std::set<rocfft_location_t> rccl_locations;
        // false if ncclAllToAll must not be used (ROCFFT_RCCL_BACKEND=grouped)
        bool rccl_alltoall = true;
    };

    /**
     * Data that a source brick sends to a destination brick.
     */
    struct intersection_t
    {
        size_t src_brick;
        size_t dst_brick;
        // logical range shared by both bricks, with default contiguous strides
        data_set_t data;
    };

    enum class transport_t
    {
        // MPI_Ialltoall(v) over the group's ranks, with one send and one receive buffer per rank
        mpi_alltoall,
        // MPI_Isend/MPI_Irecv over the plan's communicator, one pair per transfer
        mpi_point_to_point,
        // ncclAllToAll over the group's locations, with slots of equal size
        rccl_alltoall,
        // grouped ncclSend/ncclRecv over the group's locations, one pair per transfer
        rccl_point_to_point,
    };

    bool is_rccl(transport_t transport);

    /**
     * Members that only exchange data with each other, and how they do it.
     */
    struct group_t
    {
        transport_t transport;
        // sorted members, which are ranks of the plan's communicator for MPI transports
        // (`locations` is then empty) and locations for RCCL transports (`ranks` is then
        // empty)
        std::vector<int>               ranks;
        std::vector<rocfft_location_t> locations;
        // indices of the group's intersections, increasing
        std::vector<size_t> transfers;

        bool operator==(const group_t& other) const;
    };

    struct decisions_t
    {
        // non-empty intersections, by increasing source then destination brick index
        std::vector<intersection_t> intersections;
        // intersections whose bricks share a location, done by a strided copy kernel
        std::vector<size_t> local_copies;
        // intersections between devices of a process, outside of any RCCL group, done
        // by hipMemcpyPeerAsync without a communicator
        std::vector<size_t> peer_copies;
        // all other intersections, by increasing first transfer
        std::vector<group_t> groups;

        std::string str() const;
    };

    /**
     * @brief Decides how to transpose a field into another one covering the same
     * global data range.
     *
     * Intersections between different locations are split into groups of members that
     * only exchange data with each other, by location if all of a group's locations
     * belong to the RCCL communicator and by rank otherwise (transfers within a process
     * are then peer copies instead). A group uses a collective if its transfers allow
     * it, and point-to-point transfers otherwise. An RCCL group uses ncclAllToAll if
     * every ordered pair of members exchanges exactly one intersection, all of the same
     * size, and `backends.rccl_alltoall` is set. An MPI group uses MPI_Ialltoall(v) if
     * every member rank owns exactly one brick of each field.
     *
     * @param[in] src source bricks.
     * @param[in] dst destination bricks.
     * @param[in] backends backends the transposition may use.
     * @throw An invalid_argument exception is thrown if bricks are not dimensionally
     * consistent with one another, or if data must move between ranks and
     * `backends.mpi` is not set.
     */
    decisions_t decide(const std::vector<rocfft_brick_t>& src,
                       const std::vector<rocfft_brick_t>& dst,
                       const backends_t&                  backends);

    std::string to_string(transport_t transport);
}

#endif // ROCFFT_FIELD_TRANSPOSITION_H
