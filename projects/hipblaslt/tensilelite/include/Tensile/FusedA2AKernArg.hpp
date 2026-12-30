// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

// Host side of the fused GEMM.A2A kernarg segment ABI. Must stay
// byte-identical with the kernel side (fusedA2AKernArgLayout in
// tensilelite/Components/FusedA2ALayout.py, emitted by addArg in Signature.py).

#include <Tensile/FusedA2A.hpp>

#include <array>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace TensileLite
{
    // Compile-time slot count for the fused-A2A kernarg segment; must match
    // FUSED_A2A_MAX_RANKS in tensilelite/Components/FusedA2ALayout.py. The host
    // always appends 8 peer groups (unused groups j>=W filled with
    // nullptr), regardless of the runtime world size. 8 is the world size
    // this ABI is built for, not a placeholder: raising it grows the segment
    // and deepens the unrolled per-rank scans in GlobalWriteBatch.py.
    constexpr int FUSED_A2A_MAX_RANKS = 8;

    // FUSED_A2A_MAX_RANKS must fit within what the DRAIN barrier's EXEC
    // mask (tensilelite/Components/GlobalWriteBatch.py _emitFusedA2AHandshake)
    // can encode; twin-checked at FusedA2ALayout.py's FUSED_A2A_MAX_RANKS.
    static_assert(FUSED_A2A_MAX_RANKS <= 31,
                  "FUSED_A2A_MAX_RANKS exceeds the 31 the DRAIN EXEC mask can encode: "
                  "the S_BFM width operand is 5 bits on the wave32 arm and 6 on the "
                  "wave64 arm, so a world size of 32 (resp. 64) wraps the width to 0, "
                  "EXEC becomes empty, the DRAIN poll never issues, and the barrier is "
                  "silently skipped -- the epilogue then reads peer tiles that have not "
                  "arrived. That is a wrong answer, not a hang. Re-derive the mask "
                  "before raising this.");

    constexpr size_t FUSED_A2A_LINE_BYTES = 64;

    constexpr size_t fusedA2AAlignLine(size_t nbytes)
    {
        return (nbytes + FUSED_A2A_LINE_BYTES - 1) / FUSED_A2A_LINE_BYTES
               * FUSED_A2A_LINE_BYTES;
    }

    // Twinned with their namesakes in tensilelite/Components/FusedA2ALayout.py.
    constexpr size_t FUSED_A2A_OUTBOUND_OFFSET
        = fusedA2AAlignLine((size_t)FUSED_A2A_MAX_RANKS * sizeof(uint32_t));
    constexpr size_t FUSED_A2A_FLAG_BLOCK_BYTES
        = fusedA2AAlignLine(FUSED_A2A_OUTBOUND_OFFSET + sizeof(uint32_t));
    constexpr uint32_t FUSED_A2A_DRAIN_RECV = 1u;
    constexpr uint32_t FUSED_A2A_DRAIN_SEND = 2u;

    constexpr size_t FUSED_A2A_TAIL_COPY_BYTES = 65536;

    constexpr const char* FUSED_A2A_COMM_WAIT_KERNEL  = "CommWait_GemmA2A";
    constexpr uint32_t    FUSED_A2A_COMM_WAIT_THREADS = FUSED_A2A_MAX_RANKS;

    // Number of output tiles along the fused extent, as the kernel computes it.
    inline uint32_t fusedA2AAmTiles(uint32_t am, uint32_t mt0)
    {
        if(mt0 == 0 || (mt0 & (mt0 - 1)) != 0)
            throw std::runtime_error("[fused-a2a] MT0 " + std::to_string(mt0)
                                     + " is not a power of two");
        uint32_t shift = 0;
        while((mt0 >> shift) != 1)
            shift++;
        return am >> shift;
    }

    // One group per peer: flag base, buffer base, then the queue pointers.
    // Order is the contract with SdmaRingEmitter.py FUSED_A2A_PEER_FIELDS.
    enum FusedA2APeerSlot : size_t
    {
        FUSED_A2A_SLOT_FLAG_PTR = 0,
        FUSED_A2A_SLOT_BUF_PTR,
        FUSED_A2A_SLOT_QUEUE_BUF,
        FUSED_A2A_SLOT_RPTR,
        FUSED_A2A_SLOT_WPTR,
        FUSED_A2A_SLOT_DOORBELL,
        FUSED_A2A_SLOT_COUNT
    };

    constexpr const char* FUSED_A2A_PEER_FIELD_NAMES[FUSED_A2A_SLOT_COUNT]
        = {"flagPtr", "bufPtr", "queueBuf", "rptr", "wptr", "doorbell"};

    // (MAX_RANKS groups + 1 counter) pointers * 8B + 5 scalars * 4B.
    constexpr size_t FUSED_A2A_SEGMENT_BYTES
        = (FUSED_A2A_MAX_RANKS * FUSED_A2A_SLOT_COUNT + 1) * 8 + 5 * 4;

    // Whether worldSize fits the fixed segment above: ranks >=
    // FUSED_A2A_MAX_RANKS have no peer group, and worldSize <= 0 would
    // later be used as a divisor.
    constexpr bool fusedA2AWorldSizeValid(int worldSize)
    {
        return worldSize >= 1 && worldSize <= FUSED_A2A_MAX_RANKS;
    }

    // One peer's kernarg group, indexed by FusedA2APeerSlot.
    using FusedA2APeerFields = std::array<void*, FUSED_A2A_SLOT_COUNT>;
    // One group per rank, in rank order.
    using FusedA2APeerTable = std::array<FusedA2APeerFields, FUSED_A2A_MAX_RANKS>;

    // Append the fixed-size fused-A2A kernarg segment to `args`, in the
    // exact emission order of FusedA2ALayout.py fusedA2AKernArgLayout().
    // peer_0_flagPtr is appendAligned<void*> to land on an 8-byte boundary,
    // mirroring the kernel metadata. Every group of `peers` is emitted,
    // including those at or past worldSize.
    // flag and buffer carry no fixed offset from each other.
    template <typename KA>
    inline void appendFusedSegment(KA&                      args,
                                   FusedA2APeerTable const& peers,
                                   void*                    counterPtr,
                                   uint32_t                 myRank,
                                   uint32_t                 worldSize,
                                   uint32_t                 drain,
                                   uint32_t                 am,
                                   uint32_t                 numCu)
    {
        if(!fusedA2AWorldSizeValid((int)worldSize))
        {
            throw std::runtime_error("[fused-a2a] worldSize " + std::to_string(worldSize)
                                     + " outside [1, " + std::to_string(FUSED_A2A_MAX_RANKS) + "]");
        }

        if(myRank >= worldSize)
            throw std::runtime_error("[fused-a2a] rank " + std::to_string(myRank)
                                     + " outside world " + std::to_string(worldSize));
        if(numCu == 0)
            throw std::runtime_error("[fused-a2a] no CU count for FusedNumCu.");
        size_t before = args.size();

        for(int j = 0; j < FUSED_A2A_MAX_RANKS; j++)
        {
            const std::string         g = "peer_" + std::to_string(j) + "_";
            FusedA2APeerFields const& f = peers[j];
            const std::string flagName  = g + FUSED_A2A_PEER_FIELD_NAMES[FUSED_A2A_SLOT_FLAG_PTR];
            if(j == 0)
                args.template appendAligned<void*>(flagName, f[FUSED_A2A_SLOT_FLAG_PTR]);
            else
                args.template append<void*>(flagName, f[FUSED_A2A_SLOT_FLAG_PTR]);
            for(size_t k = FUSED_A2A_SLOT_BUF_PTR; k < FUSED_A2A_SLOT_COUNT; k++)
                args.template append<void*>(g + FUSED_A2A_PEER_FIELD_NAMES[k], f[k]);
        }
        args.template append<void*>("counter_ptr", counterPtr);
        args.template append<uint32_t>("FusedMyRank", myRank);
        args.template append<uint32_t>("FusedW", worldSize);
        args.template append<uint32_t>("FusedDrain", drain);
        args.template append<uint32_t>("FusedAM", am);
        args.template append<uint32_t>("FusedNumCu", numCu);

        size_t grew = args.size() - before;
        if(grew != FUSED_A2A_SEGMENT_BYTES)
        {
            throw std::runtime_error(
                "[fused-a2a] fused segment grew args by " + std::to_string(grew)
                + " bytes, expected " + std::to_string(FUSED_A2A_SEGMENT_BYTES)
                + " (alignment/padding mismatch; the epilogue would read wrong offsets)");
        }
    }

    inline void checkFusedA2ABufAligned(FusedA2A                 mode,
                                        FusedA2APeerTable const& peers,
                                        uint32_t                 myRank)
    {
        if((mode == FusedA2A::A2AGemm || mode == FusedA2A::GemmRS) && myRank < peers.size()
           && reinterpret_cast<uintptr_t>(peers[myRank][FUSED_A2A_SLOT_BUF_PTR]) % 128 != 0)
            throw std::runtime_error("[fused-a2a] " + ToString(mode)
                                     + " requires a 128-byte aligned a2aBuf.");
    }

    inline void checkFusedA2AGsu(FusedA2A mode, uint32_t gsu)
    {
        if((mode == FusedA2A::GemmA2A || mode == FusedA2A::GemmRS) && gsu != 1)
            throw std::runtime_error("[fused-a2a] " + ToString(mode) + " requires GSU 1; got "
                                     + std::to_string(gsu) + ".");
    }
} // namespace TensileLite
