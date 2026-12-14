// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>

#include <Tensile/ContractionProblem.hpp>
#include <Tensile/ContractionSolution.hpp>
#include <Tensile/KernelArguments/Rocroller/RocRollerErrors.hpp>
#include <Tensile/KernelArguments/Rocroller/RocRollerStreamKArgs.hpp>
#include <Tensile/KernelArguments/Rocroller/RocRollerStreamKKernargs.hpp>
#include <Tensile/KernelArguments/Rocroller/RocRollerWgmKernargs.hpp>

namespace TensileLite
{
    namespace RocRoller
    {
        inline bool isRocRollerKernel(ContractionSolution const& solution)
        {
            return solution.isHandwrittenCustomKernel() && solution.getCustomKernel().unroll > 0;
        }

        inline bool areRocRollerSemanticsUsed(ContractionSolution const& solution)
        {
            return solution.getGeneratorType() == Generator::RocRoller;
        }

        class TENSILELITEHOST_EXPORT Solution final : public ContractionSolution
        {
        public:
            Solution() = default;

            bool isStreamK() const override;
            bool isSolutionSupported(Problem const&  problem,
                                     Hardware const& hardware) const override;

        private:
            static constexpr Generator kGeneratorType = Generator::RocRoller;

            Generator getGeneratorType() const override
            {
                return kGeneratorType;
            }

            // The shared launch state plus the kernargs rocRoller derives from the
            // problem. Each group of kernargs is computed on first use.
            class LaunchState final : public ContractionSolution::LaunchState
            {
            public:
                LaunchState(Solution const&                     solution,
                            CustomCallRequest const&            request,
                            CustomKernelLaunchAttributes const& attributes,
                            uint32_t                            streamKGrid)
                    : ContractionSolution::LaunchState(solution, request, attributes)
                    , m_sizes(request.problem.problemSizes())
                    , m_macrotile(solution.getCustomKernel().macrotile)
                    , m_streamKGrid(streamKGrid)
                {
                }

                // Packs a semantic rocRoller owns. Returns whether it did.
                bool append(KernelArguments& args, CustomArgDefinition const& arg) override;

            private:
                RocRollerWgmKernargs const& rocRollerWgm()
                {
                    if(!m_rocRollerWgm)
                    {
                        if(m_sizes.size() < 2)
                            throw std::runtime_error(
                                "rocRoller WGM kernargs need M and N problem sizes");
                        m_rocRollerWgm
                            = evaluateRocRollerWgmKernargs(static_cast<int64_t>(m_sizes[0]),
                                                           static_cast<int64_t>(m_sizes[1]),
                                                           m_macrotile.x,
                                                           m_macrotile.y,
                                                           RocRollerDefaultWgm);
                    }
                    return *m_rocRollerWgm;
                }

                StreamKKernargs const& rocRollerStreamK()
                {
                    if(!m_rocRollerStreamK)
                    {
                        if(m_sizes.size() < 3)
                            throw std::runtime_error(
                                "rocRoller Stream-K kernargs need M, N and K problem sizes");
                        m_rocRollerStreamK = evaluateStreamKKernargs(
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

                std::span<size_t const>             m_sizes;
                dim3                                m_macrotile;
                uint32_t                            m_streamKGrid;
                std::optional<RocRollerWgmKernargs> m_rocRollerWgm;
                std::optional<StreamKKernargs>      m_rocRollerStreamK;
            };

            void registerFeature(CustomArgSemantic semantic) override
            {
                m_needsStreamKGrid = m_needsStreamKGrid || StreamKArgs::isStreamKArg(semantic);
            }

            void registerFeature(CustomGridSize grid) override
            {
                m_needsStreamKGrid
                    = m_needsStreamKGrid || grid == CustomGridSize::RocRollerStreamKGrid;
            }

            void registerFeature(CustomWorkspaceType workspace) override
            {
                m_needsStreamKGrid
                    = m_needsStreamKGrid || workspace == CustomWorkspaceType::RocRollerStreamK;
            }

            KernelInvocation buildCustomInvocation(CustomCallRequest const& request) const override;
            size_t customWorkspaceSize(CustomWorkspaceType workspace,
                                       Problem const&      problem,
                                       Hardware const&     hardware) const override;
            std::string
                customUniformSummationOrderObstacle(Problem const&  problem,
                                                    Hardware const& hardware,
                                                    char const**    obstacleToken) const override;

            size_t resolveGridExtent(CustomGridSize                      mode,
                                     uint32_t                            streamKGrid,
                                     CustomKernelLaunchAttributes const& attributes,
                                     Problem const&                      problem) const
            {
                return mode == CustomGridSize::RocRollerStreamKGrid
                           ? streamKGrid
                           : getGridExtent(mode, attributes, problem);
            }

            // True once the descriptor uses a StreamK argument, grid or workspace.
            // Set only by registerFeature while the descriptor is installed.
            bool m_needsStreamKGrid = false;
        };
    }
}
