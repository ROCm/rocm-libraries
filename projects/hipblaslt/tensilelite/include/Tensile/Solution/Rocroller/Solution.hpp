// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <stdexcept>
#include <string>

#include <Tensile/ContractionSolution.hpp>
#include <Tensile/Solution/Rocroller/StreamKArgs.hpp>

namespace TensileLite
{
    namespace RocRoller
    {
        // These launch refusals map to invalid_value in the rocblaslt host.
        // A generic runtime_error would be reported as an internal error.

        // The kernel cannot execute data-parallel tiles.
        class StreamKDataParallelError : public std::runtime_error
        {
        public:
            explicit StreamKDataParallelError(const std::string& what)
                : std::runtime_error(what)
            {
            }
        };

        // The kernargs do not count batch, so only a single batch is supported.
        class StreamKBatchError : public std::runtime_error
        {
        public:
            explicit StreamKBatchError(const std::string& what)
                : std::runtime_error(what)
            {
            }
        };

        class TENSILELITEHOST_EXPORT Solution final : public ContractionSolution
        {
        public:
            Solution() = default;

            // Used during the descriptor scan, before the solution is published.
            // Defined here so the scan can inline them.
            void registerFeature(CustomArgSemantic semantic)
            {
                m_needsStreamKGrid |= StreamKArgs::isStreamKArg(semantic);
            }

            void registerFeature(CustomGridSize grid)
            {
                m_needsStreamKGrid |= grid == CustomGridSize::RocRollerStreamKGrid;
            }

            void registerFeature(CustomWorkspaceType workspace)
            {
                m_needsStreamKGrid |= workspace == CustomWorkspaceType::RocRollerStreamK;
            }

            bool usesStreamKFlags() const override;
            bool isSolutionSupported(Problem const& problem, Hardware const& hardware) const override;

        private:
            size_t getGridExtent(CustomGridSize                      mode,
                                 CustomKernelLaunchAttributes const& attributes,
                                 Problem const&                      problem,
                                 Hardware const&                     hardware) const override;

            KernelInvocation buildCustomInvocation(CustomCallRequest const& request) const override;
            size_t customWorkspaceSize(CustomWorkspaceType workspace,
                                       Problem const&      problem,
                                       Hardware const&     hardware) const override;
            std::string
                customUniformSummationOrderObstacle(Problem const&  problem,
                                                    Hardware const& hardware,
                                                    char const**    obstacleToken) const override;

            bool m_needsStreamKGrid = false;
        };
    }
}
