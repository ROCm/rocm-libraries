// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

// Builds the per-peer kernarg groups for a fused GEMM.A2A launch. Depends on the
// Tensile ABI header and the GEMM_A2A experimental types alone.

#include "rocblaslt-types.h"
#include <Tensile/FusedA2AKernArg.hpp>

#include <cstdint>

namespace rocblaslt
{
    // A caller's region aligned to the public constant must keep every channel's
    // flag block, biased below by a whole number of blocks, on a line boundary.
    static_assert(HIPBLASLT_EXPERIMENTAL_DEVICE_COMM_FLAG_ALIGNMENT
                              % TensileLite::FUSED_A2A_LINE_BYTES
                          == 0
                      && TensileLite::FUSED_A2A_FLAG_BLOCK_BYTES
                                 % HIPBLASLT_EXPERIMENTAL_DEVICE_COMM_FLAG_ALIGNMENT
                             == 0,
                  "HIPBLASLT_EXPERIMENTAL_DEVICE_COMM_FLAG_ALIGNMENT no longer matches the flag "
                  "block layout");

    constexpr bool sdmaQueueEmpty(const hipblasLtExperimentalSdmaQueue_t& q)
    {
        return q.queueBuf == nullptr && q.rptr == nullptr && q.wptr == nullptr
               && q.doorbell == nullptr;
    }

    // True if an entry of a rank j without direct[j] is all null; a null `direct` has none.
    inline bool emptySdmaQueueOutside(const hipblasLtExperimentalSdmaQueue_t* queues,
                                      uint32_t                                world,
                                      const bool*                             direct)
    {
        for(uint32_t j = 0; queues != nullptr && j < world; ++j)
            if(!(direct != nullptr && direct[j]) && sdmaQueueEmpty(queues[j]))
                return true;
        return false;
    }

    // True if every entry but `rank` is complete or, with `mayShare`, all null, and one is
    // complete when world > 1.
    inline bool prologueSdmaQueuesValid(const hipblasLtExperimentalSdmaQueue_t* queues,
                                        uint32_t                                world,
                                        uint32_t                                rank,
                                        bool                                    mayShare)
    {
        bool remote = false;
        for(uint32_t j = 0; j < world; ++j)
        {
            const hipblasLtExperimentalSdmaQueue_t& q = queues[j];
            if(j == rank || (mayShare && sdmaQueueEmpty(q)))
                continue;
            if(q.queueBuf == nullptr || q.rptr == nullptr || q.wptr == nullptr
               || q.doorbell == nullptr)
                return false;
            remote = true;
        }
        return world <= 1 || remote;
    }

    inline bool peerRelationsValid(const hipblasLtExperimentalPeerRelation_t* relation,
                                   uint32_t                                   world,
                                   uint32_t                                   rank)
    {
        for(uint32_t j = 0; j < world; ++j)
            if((relation[j] == HIPBLASLT_EXPERIMENTAL_PEER_SELF) != (j == rank)
               || (relation[j] != HIPBLASLT_EXPERIMENTAL_PEER_SELF
                   && relation[j] != HIPBLASLT_EXPERIMENTAL_PEER_SAME_CARD
                   && relation[j] != HIPBLASLT_EXPERIMENTAL_PEER_SAME_NODE))
                return false;
        return true;
    }

    // direct[j]: a GemmA2A epilogue writes rank j with kernel stores. A null `relation`
    // is SELF at `rank` and SAME_NODE elsewhere.
    inline void fusedA2ADirectRanks(const hipblasLtExperimentalPeerRelation_t* relation,
                                    uint32_t                                   world,
                                    uint32_t                                   rank,
                                    bool                                       sameCardDirect,
                                    bool*                                      direct)
    {
        for(uint32_t j = 0; j < world; ++j)
        {
            const hipblasLtExperimentalPeerRelation_t r
                = relation != nullptr ? relation[j]
                  : j == rank         ? HIPBLASLT_EXPERIMENTAL_PEER_SELF
                                      : HIPBLASLT_EXPERIMENTAL_PEER_SAME_NODE;
            direct[j] = sameCardDirect
                        && (r == HIPBLASLT_EXPERIMENTAL_PEER_SELF
                            || r == HIPBLASLT_EXPERIMENTAL_PEER_SAME_CARD);
        }
    }

    // The drain bits this layer asks for. IN_KERNEL_FULL maps to both.
    constexpr uint32_t fusedA2ADrainFor(hipblasLtExperimentalA2ACompletionMode_t mode)
    {
        return mode == HIPBLASLT_EXPERIMENTAL_A2A_COMPLETION_IN_KERNEL_FULL
                   ? (TensileLite::FUSED_A2A_DRAIN_RECV | TensileLite::FUSED_A2A_DRAIN_SEND)
                   : 0u;
    }

    // One group per rank in FUSED_A2A_PEER_FIELDS order. Fills the flag, recv and SDMA
    // queue slots. Any of the three sources may be null, leaving its slots null, and the
    // queue slots of a rank j with direct[j] stay null. Returns an all-null table when
    // world does not fit the segment. The flag slot is biased to the caller's channel
    // within each peer's region.
    inline TensileLite::FusedA2APeerTable
        buildFusedA2APeerFields(void* const*                            peerFlag,
                                void* const*                            recvPtrs,
                                uint32_t                                world,
                                uint32_t                                channel,
                                const hipblasLtExperimentalSdmaQueue_t* queues,
                                const bool*                             direct)
    {
        if(!TensileLite::fusedA2AWorldSizeValid(static_cast<int>(world)))
            return {};

        const size_t flagBias = size_t(channel) * TensileLite::FUSED_A2A_FLAG_BLOCK_BYTES;

        TensileLite::FusedA2APeerTable peers = {};
        for(uint32_t j = 0; j < world; ++j)
        {
            peers[j][TensileLite::FUSED_A2A_SLOT_FLAG_PTR]
                = peerFlag != nullptr && peerFlag[j] != nullptr
                      ? static_cast<char*>(peerFlag[j]) + flagBias
                      : nullptr;
            peers[j][TensileLite::FUSED_A2A_SLOT_BUF_PTR]
                = recvPtrs != nullptr ? recvPtrs[j] : nullptr;
            if(queues != nullptr && !(direct != nullptr && direct[j]))
            {
                peers[j][TensileLite::FUSED_A2A_SLOT_QUEUE_BUF] = queues[j].queueBuf;
                peers[j][TensileLite::FUSED_A2A_SLOT_RPTR]      = queues[j].rptr;
                peers[j][TensileLite::FUSED_A2A_SLOT_WPTR]      = queues[j].wptr;
                peers[j][TensileLite::FUSED_A2A_SLOT_DOORBELL]  = queues[j].doorbell;
            }
        }
        return peers;
    }
}
