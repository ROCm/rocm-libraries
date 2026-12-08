// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <stdexcept>

#include <Tensile/RocRollerWgmKernargs.hpp>
#include <Tensile/Solution/Rocroller/RocRollerStreamKKernargs.hpp>
#include <Tensile/geom.hpp>

namespace TensileLite
{
    namespace RocRoller
    {
        // Per-launch state: each group of derived arguments is computed on first use.
        class ArgState
        {
        public:
            ArgState(std::span<size_t const> sizes, dim3 macrotile, uint32_t streamKGrid)
                : m_sizes(sizes)
                , m_macrotile(macrotile)
                , m_streamKGrid(streamKGrid)
            {
            }

            RocRollerWgmKernargs const& rocRollerWgm()
            {
                if(!m_rocRollerWgm)
                {
                    if(m_sizes.size() < 2)
                        throw std::runtime_error(
                            "rocRoller WGM kernargs need M and N problem sizes");
                    m_rocRollerWgm = evaluateRocRollerWgmKernargs(static_cast<int64_t>(m_sizes[0]),
                                                                static_cast<int64_t>(m_sizes[1]),
                                                                m_macrotile.x,
                                                                m_macrotile.y,
                                                                RocRollerDefaultWgm);
                }
                return *m_rocRollerWgm;
            }

            RocRollerStreamKKernargs const& rocRollerStreamK()
            {
                if(!m_rocRollerStreamK)
                {
                    if(m_sizes.size() < 3)
                        throw std::runtime_error(
                            "rocRoller Stream-K kernargs need M, N and K problem sizes");
                    m_rocRollerStreamK = evaluateRocRollerStreamKKernargs(
                        static_cast<int64_t>(m_sizes[0]),
                        static_cast<int64_t>(m_sizes[1]),
                        static_cast<int64_t>(m_sizes.back()),
                        m_macrotile.x,
                        m_macrotile.y,
                        m_macrotile.z,
                        m_streamKGrid);
                }
                return *m_rocRollerStreamK;
            }

        private:
            std::span<size_t const>                 m_sizes;
            dim3                                    m_macrotile;
            uint32_t                                m_streamKGrid;
            std::optional<RocRollerWgmKernargs>     m_rocRollerWgm;
            std::optional<RocRollerStreamKKernargs> m_rocRollerStreamK;
        };
    }
}
