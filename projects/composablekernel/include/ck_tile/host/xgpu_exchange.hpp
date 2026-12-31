// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <hip/hip_ext.h>
#include <hip/hip_runtime.h>

#include "ck_tile/core/config.hpp"
#include "ck_tile/core/numeric/integer.hpp"
#include "ck_tile/host/hip_check_error.hpp"

namespace ck_tile {

/// @file
/// Host side of the cross-GPU megakernel phases (ck_tile/ops/megakernel/megakernel_xgpu.hpp), for
/// one process that drives every rank: rank r runs on HIP device r (choose the devices with
/// HIP_VISIBLE_DEVICES).
///  - xgpu_enable_peer_access: makes a device pointer valid on every peer.
///  - xgpu_host_buffer: memory on one of the devices.
///  - xgpu_host_exchange: the buffers and peer tables of one exchange, and each rank's
///    xgpu_exchange view of it for the phase arguments.

// Defined in ck_tile/ops/megakernel/megakernel_xgpu.hpp; only named here.
template <index_t kMaxWorld>
struct xgpu_exchange;

/// Enables peer access between every pair of HIP devices [0, world). Returns false, with the pair
/// in @p from and @p to, when a device cannot reach another one; throws on a HIP error.
CK_TILE_HOST bool xgpu_enable_peer_access(int world, int* from = nullptr, int* to = nullptr)
{
    for(int i = 0; i < world; ++i)
    {
        HIP_CHECK_ERROR(hipSetDevice(i));
        for(int j = 0; j < world; ++j)
        {
            if(i == j)
                continue;
            int can = 0;
            HIP_CHECK_ERROR(hipDeviceCanAccessPeer(&can, i, j));
            if(!can)
            {
                if(from != nullptr)
                    *from = i;
                if(to != nullptr)
                    *to = j;
                return false;
            }
            const hipError_t e = hipDeviceEnablePeerAccess(j, 0);
            if(e != hipSuccess && e != hipErrorPeerAccessAlreadyEnabled)
                HIP_CHECK_ERROR(e);
        }
    }
    return true;
}

/// Memory on one HIP device of a process that drives several: every call selects the device
/// first. Uncached (fine-grained) memory is what the exchange buffers need: no L2 line of it is
/// ever dirty or stale.
struct xgpu_host_buffer
{
    int dev      = 0;
    void* p      = nullptr;
    size_t bytes = 0; ///< as asked for; the allocation itself is at least 16 bytes

    xgpu_host_buffer() = default;
    xgpu_host_buffer(int device, size_t n, bool uncached = false) { alloc(device, n, uncached); }
    ~xgpu_host_buffer() { release(); }
    xgpu_host_buffer(const xgpu_host_buffer&)            = delete;
    xgpu_host_buffer& operator=(const xgpu_host_buffer&) = delete;
    xgpu_host_buffer(xgpu_host_buffer&& o) noexcept : dev(o.dev), p(o.p), bytes(o.bytes)
    {
        o.p = nullptr;
    }
    xgpu_host_buffer& operator=(xgpu_host_buffer&& o) noexcept
    {
        std::swap(dev, o.dev);
        std::swap(p, o.p);
        std::swap(bytes, o.bytes);
        return *this;
    }

    void alloc(int device, size_t n, bool uncached = false)
    {
        release();
        dev               = device;
        bytes             = n;
        const size_t size = std::max<size_t>(n, 16);
        HIP_CHECK_ERROR(hipSetDevice(dev));
        if(uncached)
            HIP_CHECK_ERROR(hipExtMallocWithFlags(&p, size, hipDeviceMallocUncached));
        else
            HIP_CHECK_ERROR(hipMalloc(&p, size));
    }

    void release() noexcept
    {
        if(p != nullptr)
        {
            (void)hipSetDevice(dev);
            (void)hipFree(p);
            p = nullptr;
        }
    }

    template <typename T>
    T* as() const
    {
        return static_cast<T*>(p);
    }

    void upload(const void* src, size_t n) const
    {
        HIP_CHECK_ERROR(hipSetDevice(dev));
        HIP_CHECK_ERROR(hipMemcpy(p, src, n, hipMemcpyHostToDevice));
    }
    template <typename T>
    void upload(const std::vector<T>& v) const
    {
        upload(v.data(), v.size() * sizeof(T));
    }

    /// The first @p n elements.
    template <typename T>
    std::vector<T> download(size_t n) const
    {
        std::vector<T> v(n);
        HIP_CHECK_ERROR(hipSetDevice(dev));
        HIP_CHECK_ERROR(hipMemcpy(v.data(), p, n * sizeof(T), hipMemcpyDeviceToHost));
        return v;
    }
    /// The whole buffer.
    template <typename T>
    std::vector<T> download() const
    {
        return download<T>(bytes / sizeof(T));
    }

    /// Sets the first @p n bytes (0: all of them) to @p b.
    void fill(uint8_t b, size_t n = 0) const
    {
        HIP_CHECK_ERROR(hipSetDevice(dev));
        HIP_CHECK_ERROR(hipMemset(p, b, n != 0 ? n : bytes));
    }

    /// Sets the whole buffer (a multiple of 4 bytes) to the 32-bit @p word.
    void fill32(uint32_t word) const
    {
        HIP_CHECK_ERROR(hipSetDevice(dev));
        HIP_CHECK_ERROR(hipMemsetD32(static_cast<hipDeviceptr_t>(p), word, bytes / sizeof(word)));
    }
};

/// Host side of one exchange: per rank an uncached buffer, filled once with the codec's empty
/// pattern and never reset by the host, and a device table of the buffers that rank pushes to.
/// Needs peer access (xgpu_enable_peer_access): with IPC handles instead, each rank would put its
/// own mappings into its table.
///
/// Rank r exchanges with members(r), an ordered list of ranks that contains r: entry q of its
/// table is the buffer of members(r)[q], and its own entry is its slot number in the exchange.
/// The all-reduce and all-gather phases need every member of a group to hold the same list (slot
/// q then belongs to the same rank in each of their buffers); the default is one group of all the
/// ranks. Two lists of different groups let a collective run in levels (the two halves of a chip
/// first, then one rank per chip). A phase with its own slot rule may use any list.
struct xgpu_host_exchange
{
    /// Entries of every peer table. The phases bound their world by kMaxWorld <= 16, so no table
    /// read leaves the allocation.
    static constexpr int kTableEntries = 16;

    xgpu_host_exchange() = default;

    /// One group of all @p world ranks: rank q owns slot q of every buffer.
    xgpu_host_exchange(int world, uint32_t slot_bytes, int buffers, uint32_t fill_word)
    {
        init(world, slot_bytes, buffers, fill_word, [world](int) {
            std::vector<int> all(static_cast<size_t>(world));
            std::iota(all.begin(), all.end(), 0);
            return all;
        });
    }

    /// @param members members(r) -> std::vector<int>, see the class comment.
    template <typename Members>
    xgpu_host_exchange(
        int world, uint32_t slot_bytes, int buffers, uint32_t fill_word, Members&& members)
    {
        init(world, slot_bytes, buffers, fill_word, members);
    }

    /// The exchange of the phase type @p Phase (its kBuffers and kFillWord).
    /// @param slot_bytes Phase::SlotBytes(...) of the largest use that shares the exchange.
    template <typename Phase>
    static xgpu_host_exchange make(int world, uint32_t slot_bytes)
    {
        return xgpu_host_exchange(world, slot_bytes, Phase::kBuffers, Phase::kFillWord);
    }
    template <typename Phase, typename Members>
    static xgpu_host_exchange make(int world, uint32_t slot_bytes, Members&& members)
    {
        return xgpu_host_exchange(world, slot_bytes, Phase::kBuffers, Phase::kFillWord, members);
    }

    /// Rank @p rank's view of the exchange, for the arguments of one phase: use @p use_index of
    /// the @p uses_per_launch uses the launch makes of this exchange (the same on every rank).
    /// @param spin_limit polls before a wait traps, 0 = unbounded.
    template <index_t kMaxWorld>
    xgpu_exchange<kMaxWorld>
    view(int rank, uint32_t spin_limit, uint32_t uses_per_launch = 1, uint32_t use_index = 0) const
    {
        static_assert(kMaxWorld <= kTableEntries, "peer tables hold kTableEntries entries");
        const size_t r = static_cast<size_t>(rank);
        if(r >= bufs_.size())
            throw std::runtime_error("xgpu_host_exchange: no such rank");
        if(size_[r] > kMaxWorld)
            throw std::runtime_error("xgpu_host_exchange: more members than the phase's kMaxWorld");
        xgpu_exchange<kMaxWorld> x{};
        x.peers           = tables_[r].as<void* const>();
        x.rank            = index_[r];
        x.world           = size_[r];
        x.slot_bytes      = slot_bytes_;
        x.buffer_bytes    = static_cast<uint32_t>(bufs_[r].bytes);
        x.uses_per_launch = uses_per_launch;
        x.use_index       = use_index;
        x.spin_limit      = spin_limit;
        return x;
    }

    int world() const { return static_cast<int>(bufs_.size()); }
    uint32_t slot_bytes() const { return slot_bytes_; }
    /// Rank @p rank's exchange buffer.
    const xgpu_host_buffer& buffer(int rank) const { return bufs_[static_cast<size_t>(rank)]; }

    private:
    template <typename Members>
    void init(int world, uint32_t slot_bytes, int buffers, uint32_t fill_word, Members&& members)
    {
        if(world < 1 || buffers < 1 || slot_bytes == 0 || slot_bytes % 16 != 0)
            throw std::runtime_error("xgpu_host_exchange: bad world, buffer count or slot size");
        slot_bytes_ = slot_bytes;
        std::vector<std::vector<int>> groups;
        for(int r = 0; r < world; ++r)
        {
            groups.push_back(members(r));
            const std::vector<int>& g = groups.back();
            const auto self           = std::find(g.begin(), g.end(), r);
            if(g.empty() || g.size() > static_cast<size_t>(kTableEntries) || self == g.end())
                throw std::runtime_error("xgpu_host_exchange: members(r) must hold r and at most " +
                                         std::to_string(kTableEntries) + " ranks");
            for(int q : g)
                if(q < 0 || q >= world)
                    throw std::runtime_error("xgpu_host_exchange: members(r) names no rank");
            // The phases address a buffer with 32-bit offsets.
            const uint64_t total = static_cast<uint64_t>(buffers) * g.size() * slot_bytes;
            if(total > 0xFFFFFFFFull)
                throw std::runtime_error("xgpu_host_exchange: buffer of 4 GiB or more");
            bufs_.emplace_back(r, static_cast<size_t>(total), true);
            bufs_.back().fill32(fill_word);
            HIP_CHECK_ERROR(hipDeviceSynchronize());
            size_.push_back(static_cast<index_t>(g.size()));
            index_.push_back(static_cast<index_t>(self - g.begin()));
        }
        for(int r = 0; r < world; ++r)
        {
            std::vector<void*> ptrs;
            for(int q : groups[static_cast<size_t>(r)])
                ptrs.push_back(bufs_[static_cast<size_t>(q)].p);
            ptrs.resize(static_cast<size_t>(kTableEntries), nullptr);
            tables_.emplace_back(r, ptrs.size() * sizeof(void*));
            tables_.back().upload(ptrs);
        }
    }

    std::vector<xgpu_host_buffer> bufs_, tables_;
    std::vector<index_t> index_, size_;
    uint32_t slot_bytes_ = 0;
};

} // namespace ck_tile
