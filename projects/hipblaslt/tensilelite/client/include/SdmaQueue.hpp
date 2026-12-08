// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
//
// Host-side SDMA queue management for the fused GEMM+AllToAll SDMA offload
// route: allocates the ring, creates the KFD SDMA queue, and exports the ring
// base and HsaQueueResource that the kernarg packer reads.
//
// Header-only, and therefore hsakmt-DEPENDENT: including it requires the
// hsakmt/hsa headers on the include path. Only TUs in tensilelite-client-common
// have that (the dependency is PRIVATE to that target), and each includer
// gates itself on TENSILELITE_ENABLE_SDMA.

#pragma once

#include <hip/hip_runtime.h>

#include "FusedA2ATopology.hpp"

#include "hsa/hsa.h"
#include "hsa/hsa_ext_amd.h"
#include "hsakmt/hsakmt.h"
#include "hsakmt/hsakmttypes.h"

#include <bitset>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace TensileLite
{
    namespace Client
    {
        // 256KB SDMA ring. wptr/rptr/doorbell are monotonically increasing
        // BYTE counts; wrap happens only when indexing into the ring
        // (index % SDMA_QUEUE_SIZE).
        constexpr uint32_t SDMA_QUEUE_SIZE = 256 * 1024;

        // A NAMED namespace, not an anonymous one: the state below must be one
        // object per PROCESS, and an anonymous namespace in a header gives each
        // TU its own copy -- `inline` would not merge them either, since each
        // TU's entity is distinct.
        namespace detail
        {
            inline void checkHip(hipError_t e, const char* what, const char* file, int line)
            {
                if(e != hipSuccess)
                    throw std::runtime_error(std::string("HIP error at ") + file + ":"
                                             + std::to_string(line) + " - " + what + " ("
                                             + hipGetErrorString(e) + ")");
            }

            inline void checkHsakmt(HSAKMT_STATUS s, const char* what, const char* file, int line)
            {
                if(s != HSAKMT_STATUS_SUCCESS)
                    throw std::runtime_error(std::string("HSAKMT error ") + std::to_string((int)s)
                                             + " at " + file + ":" + std::to_string(line) + " - "
                                             + what);
            }

            inline void checkHsa(hsa_status_t s, const char* what, const char* file, int line)
            {
                if(s != HSA_STATUS_SUCCESS && s != HSA_STATUS_INFO_BREAK)
                {
                    const char* msg = nullptr;
                    hsa_status_string(s, &msg);
                    throw std::runtime_error(std::string("HSA error at ") + file + ":"
                                             + std::to_string(line) + " - " + what + " ("
                                             + (msg ? msg : "?") + ")");
                }
            }

            // HSA + KFD are process-global; initialize once.
            //
            // Indexed by HIP DEVICE ORDINAL, which is what every caller has and
            // is not what hsa_iterate_agents hands back: HSA enumerates in its
            // own order and ignores HIP_VISIBLE_DEVICES, so under it the two
            // orderings name different cards. ensureHsaKfd() reindexes once, at
            // the only place the vector is built, rather than leaving raw
            // enumeration order around for callers to get right.
            inline std::once_flag           gHsaInitFlag;
            inline std::vector<hsa_agent_t> gGpuAgentsByHipDevice;

            inline hsa_status_t gpuAgentCb(hsa_agent_t agent, void* data)
            {
                auto*             agents = static_cast<std::vector<hsa_agent_t>*>(data);
                hsa_device_type_t type{};
                hsa_status_t      st = hsa_agent_get_info(agent, HSA_AGENT_INFO_DEVICE, &type);
                if(st != HSA_STATUS_SUCCESS)
                    return st;
                if(type == HSA_DEVICE_TYPE_GPU)
                    agents->push_back(agent);
                return HSA_STATUS_SUCCESS;
            }
        } // namespace detail

// Scoped to this header: #undef'd at the bottom, after the last use, so a
// header-only include does not leak three very generic names.
#define CHK_HIP(cmd) ::TensileLite::Client::detail::checkHip((cmd), #cmd, __FILE__, __LINE__)
#define CHK_KMT(cmd) ::TensileLite::Client::detail::checkHsakmt((cmd), #cmd, __FILE__, __LINE__)
#define CHK_HSA(cmd) ::TensileLite::Client::detail::checkHsa((cmd), #cmd, __FILE__, __LINE__)

        namespace detail
        {
            inline void ensureHsaKfd()
            {
                std::call_once(gHsaInitFlag, [] {
                    CHK_HSA(hsa_init());
                    std::vector<hsa_agent_t> hsaOrder;
                    CHK_HSA(hsa_iterate_agents(&gpuAgentCb, &hsaOrder));
                    CHK_KMT(hsaKmtOpenKFD());
                    HsaSystemProperties props{};
                    CHK_KMT(hsaKmtAcquireSystemProperties(&props));

                    // Reindex HSA's enumeration into HIP device order, keyed on
                    // PCI domain+bus+device+function so the result does not depend
                    // on how either runtime filters. Agents HIP cannot see are dropped.
                    int hipCount = 0;
                    CHK_HIP(hipGetDeviceCount(&hipCount));
                    gGpuAgentsByHipDevice.reserve(hipCount);
                    for(int d = 0; d < hipCount; ++d)
                    {
                        char busId[64] = {};
                        CHK_HIP(hipDeviceGetPCIBusId(busId, sizeof(busId), d));
                        PciBusId pci;
                        if(!parsePciBusId(busId, pci))
                            throw std::runtime_error("ensureHsaKfd: cannot parse PCI bus id '"
                                                     + std::string(busId) + "' of HIP device "
                                                     + std::to_string(d));

                        const hsa_agent_t* match = nullptr;
                        for(const hsa_agent_t& agent : hsaOrder)
                        {
                            uint32_t bdfid = 0, domain = 0;
                            CHK_HSA(hsa_agent_get_info(
                                agent, (hsa_agent_info_t)HSA_AMD_AGENT_INFO_BDFID, &bdfid));
                            CHK_HSA(hsa_agent_get_info(
                                agent, (hsa_agent_info_t)HSA_AMD_AGENT_INFO_DOMAIN, &domain));
                            if(domain == pci.domain && bdfid == pciBdfId(pci))
                            {
                                match = &agent;
                                break;
                            }
                        }
                        if(!match)
                            throw std::runtime_error(
                                "ensureHsaKfd: no HSA GPU agent matches HIP device "
                                + std::to_string(d) + " at PCI " + busId + " ("
                                + std::to_string(hsaOrder.size()) + " GPU agents visible to HSA)");
                        gGpuAgentsByHipDevice.push_back(*match);
                    }
                });
            }
        } // namespace detail

        // ---- Topology helpers ---------------------------------------------
        // KFD topology node id for a HIP device ordinal (via the HSA agent's
        // NODE info). Initializes HSA + KFD on first call, which is also what
        // puts the agent vector into HIP device order.
        inline uint32_t sdmaNodeIdForDevice(int hipDeviceId)
        {
            detail::ensureHsaKfd();
            if(hipDeviceId < 0 || hipDeviceId >= (int)detail::gGpuAgentsByHipDevice.size())
                throw std::runtime_error("sdmaNodeIdForDevice: HIP device "
                                         + std::to_string(hipDeviceId) + " out of range ("
                                         + std::to_string(detail::gGpuAgentsByHipDevice.size())
                                         + " GPU agents)");
            uint32_t node = 0;
            CHK_HSA(hsa_agent_get_info(
                detail::gGpuAgentsByHipDevice[hipDeviceId], HSA_AGENT_INFO_NODE, &node));
            return node;
        }

        // KFD's RecSdmaEngIdMask for the srcNode -> dstNode io-link; 0 without one
        // or on a failed KFD query.
        inline uint32_t sdmaRecommendedEngineMask(uint32_t srcNode, uint32_t dstNode)
        {
            detail::ensureHsaKfd();
            HsaNodeProperties props{};
            if(hsaKmtGetNodeProperties(srcNode, &props) != HSAKMT_STATUS_SUCCESS
               || props.NumIOLinks == 0)
                return 0;

            std::vector<HsaIoLinkProperties> links(props.NumIOLinks);
            if(hsaKmtGetNodeIoLinkProperties(srcNode, props.NumIOLinks, links.data())
               != HSAKMT_STATUS_SUCCESS)
                return 0;

            for(const auto& link : links)
                if(link.NodeTo == dstNode)
                    return link.RecSdmaEngIdMask;
            return 0;
        }

        inline HsaNodeProperties sdmaNodeProperties(uint32_t node)
        {
            detail::ensureHsaKfd();
            HsaNodeProperties props{};
            CHK_KMT(hsaKmtGetNodeProperties(node, &props));
            return props;
        }

        // On gfx942 and gfx950 a remote peer queue needs an even engine in 2..14.
        inline bool sdmaRemoteEngineEvenOnly(HSA_ENGINE_ID gfx)
        {
            return gfx.ui32.Major == 9
                   && ((gfx.ui32.Minor == 4 && gfx.ui32.Stepping == 2)
                       || (gfx.ui32.Minor == 5 && gfx.ui32.Stepping == 0));
        }

        // `engine` moved `steps` places around the ring 2, 4, ..., 14. `xgmiEngines`
        // is the node's NumSdmaXgmiEngines.
        inline uint32_t sdmaRotateEngine(uint32_t engine, int steps, uint32_t xgmiEngines)
        {
            if(engine < 2 || engine > 14 || engine % 2 != 0)
                throw std::runtime_error(
                    "[fused-a2a] a remote peer queue requires an even xGMI SDMA engine in "
                    "2..14; got "
                    + std::to_string(engine) + ".");
            if(steps != 0 && xgmiEngines != 14)
                throw std::runtime_error("[fused-a2a] an SDMA engine rotate of "
                                         + std::to_string(steps)
                                         + " requires 14 xGMI SDMA engines; the node has "
                                         + std::to_string(xgmiEngines) + ".");
            if(steps == 0)
                return engine;
            return 2 + 2 * ((((int)engine - 2) / 2 + steps % 7 + 7) % 7);
        }

        // The k-th engine set in `mask`, wrapping, without engine 0 unless it is the
        // only one.
        inline uint32_t sdmaSpreadEngine(uint32_t mask, size_t k)
        {
            if(mask & ~1u)
                mask &= ~1u;
            return sdmaMaskEngine(mask, k);
        }

        // Engine of the `remote`-th remote peer queue of a node with target `gfx`, given
        // KFD's recommended `mask` for the link. On gfx942 and gfx950 the mask's first
        // engine rotated by `rotate` (sdmaRotateEngine); elsewhere sdmaSpreadEngine, and
        // `rotate` is ignored.
        inline uint32_t sdmaRemoteEngine(
            HSA_ENGINE_ID gfx, uint32_t mask, uint32_t xgmiEngines, size_t remote, int rotate)
        {
            if(!sdmaRemoteEngineEvenOnly(gfx))
                return sdmaSpreadEngine(mask, remote);
            uint32_t first = 0;
            while(mask != 0 && !(mask & (1u << first)))
                ++first;
            return sdmaRotateEngine(first, rotate, xgmiEngines);
        }

        // Engine for srcNode's queue to dstNode: engine 0 for the loopback queue,
        // sdmaRemoteEngine otherwise.
        inline uint32_t
            sdmaQueueEngine(uint32_t srcNode, uint32_t dstNode, size_t remote, int rotate)
        {
            if(srcNode == dstNode)
                return 0;
            const HsaNodeProperties props = sdmaNodeProperties(srcNode);
            return sdmaRemoteEngine(props.EngineId,
                                    sdmaRecommendedEngineMask(srcNode, dstNode),
                                    props.NumSdmaXgmiEngines,
                                    remote,
                                    rotate);
        }

        // Engine for the sdmaQueuePlan entry `q` of srcNode's queue to dstNode.
        inline uint32_t
            sdmaPlanEngine(uint32_t srcNode, uint32_t dstNode, SdmaQueuePlan const& q, int rotate)
        {
            return q.spread ? sdmaMaskEngine(sdmaRecommendedEngineMask(srcNode, dstNode), q.k)
                            : sdmaQueueEngine(srcNode, dstNode, q.k, rotate);
        }

        // The `engines` of sdmaQueuePlan for HIP device `device`: the engines in the union of
        // KFD's recommended masks for its links to the other devices of `peers`.
        inline size_t sdmaRecommendedEngineCount(int device, std::vector<int> const& peers)
        {
            const uint32_t node = sdmaNodeIdForDevice(device);
            uint32_t       mask = 0;
            for(int peer : peers)
                if(peer != device)
                    mask |= sdmaRecommendedEngineMask(node, sdmaNodeIdForDevice(peer));
            return std::bitset<32>(mask).count();
        }

        // One SDMA queue: owns a 256KB Uncached ring and the KFD queue resource.
        // Non-copyable (owns HW resources). The two software cursors are not
        // here: they are a u64 pair in the client's counter buffer
        // (DeviceContext.cpp).
        //
        // localNode / engineId are KFD topology ids; use sdmaNodeIdForDevice()
        // and sdmaQueueEngine() above to derive them from a HIP device id.
        class SdmaQueue
        {
        public:
            SdmaQueue(uint32_t localNode, uint32_t engineId)
            {
                detail::ensureHsaKfd();

                // Ring: NonPaged + HostAccess + ExecuteAccess + Uncached, 4KB pages.
                // Uncached is load-bearing (packet writes bypass L2 -> no flush).
                HsaMemFlags memFlags{};
                memFlags.ui32.NonPaged      = 1;
                memFlags.ui32.HostAccess    = 1;
                memFlags.ui32.PageSize      = HSA_PAGE_SIZE_4KB;
                memFlags.ui32.NoNUMABind    = 1;
                memFlags.ui32.ExecuteAccess = 1;
                memFlags.ui32.Uncached      = 1;

                // ~SdmaQueue() will not run on a throw here, so run the same
                // teardown on any exception before rethrowing.
                try
                {
                    CHK_KMT(hsaKmtAllocMemory(localNode, SDMA_QUEUE_SIZE, memFlags, &queueBuffer_));
                    CHK_KMT(hsaKmtMapMemoryToGPU(queueBuffer_, SDMA_QUEUE_SIZE, nullptr));

                    std::memset(&queue_, 0, sizeof(HsaQueueResource));
                    CHK_KMT(hsaKmtCreateQueueExt(localNode,
                                                 HSA_QUEUE_SDMA_BY_ENG_ID,
                                                 100, // queue percentage
                                                 HSA_QUEUE_PRIORITY_MAXIMUM,
                                                 engineId,
                                                 queueBuffer_,
                                                 SDMA_QUEUE_SIZE,
                                                 nullptr,
                                                 &queue_));
                }
                catch(...)
                {
                    teardown();
                    throw;
                }
            }

            ~SdmaQueue()
            {
                teardown();
            }

            SdmaQueue(const SdmaQueue&)            = delete;
            SdmaQueue& operator=(const SdmaQueue&) = delete;

            // Not part of HsaQueueResource: we pass it INTO hsaKmtCreateQueueExt.
            void* ringBase() const
            {
                return queueBuffer_;
            }

            const HsaQueueResource& queueResource() const
            {
                return queue_;
            }

        private:
            // Best-effort release, shared by the destructor and the ctor's failure
            // path, so it must stay safe after a partial construction.
            void teardown() noexcept
            {
                if(queue_.QueueId)
                {
                    (void)hsaKmtDestroyQueue(queue_.QueueId);
                    queue_.QueueId = 0;
                }
                if(queueBuffer_)
                {
                    (void)hsaKmtUnmapMemoryToGPU(queueBuffer_);
                    (void)hsaKmtFreeMemory(queueBuffer_, SDMA_QUEUE_SIZE);
                    queueBuffer_ = nullptr;
                }
            }

            void*            queueBuffer_ = nullptr; // ring (Uncached)
            HsaQueueResource queue_{}; // KFD queue resource
        };

    } // namespace Client
} // namespace TensileLite

// Last use is above; do not let these escape to includers.
#undef CHK_HIP
#undef CHK_KMT
#undef CHK_HSA
