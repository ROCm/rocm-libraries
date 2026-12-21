// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <Tensile/ContractionProblem.hpp>
#include <Tensile/KernelArguments/Rocroller/RocRollerSolution.hpp>
#include <Tensile/KernelArguments/Rocroller/RocRollerStreamKArgs.hpp>
#include <Tensile/KernelArguments/Rocroller/RocRollerWgmArgs.hpp>

namespace TensileLite
{
    namespace RocRoller
    {
        bool Solution::LaunchState::append(KernelArguments& args, CustomArgDefinition const& arg)
        {
            using enum CustomArgSemantic;
            switch(arg.semantic)
            {
            case RR_WorkgroupMapping:
                WgmArgs::appendOne<RR_WorkgroupMapping>(rocRollerWgm(), args, arg);
                return true;
            case RR_MagicMultipleWgm:
                WgmArgs::appendOne<RR_MagicMultipleWgm>(rocRollerWgm(), args, arg);
                return true;
            case RR_MagicShiftAndSignWgm:
                WgmArgs::appendOne<RR_MagicShiftAndSignWgm>(rocRollerWgm(), args, arg);
                return true;
            case RR_MagicMultipleNumTilesN:
                WgmArgs::appendOne<RR_MagicMultipleNumTilesN>(rocRollerWgm(), args, arg);
                return true;
            case RR_MagicShiftAndSignNumTilesN:
                WgmArgs::appendOne<RR_MagicShiftAndSignNumTilesN>(rocRollerWgm(), args, arg);
                return true;
            case RR_QuotientTilesMByWgm:
                WgmArgs::appendOne<RR_QuotientTilesMByWgm>(rocRollerWgm(), args, arg);
                return true;
            case RR_MagicMultipleWgmTail:
                WgmArgs::appendOne<RR_MagicMultipleWgmTail>(rocRollerWgm(), args, arg);
                return true;
            case RR_MagicShiftAndSignWgmTail:
                WgmArgs::appendOne<RR_MagicShiftAndSignWgmTail>(rocRollerWgm(), args, arg);
                return true;
            case RR_QuotientTilesByBlock:
                WgmArgs::appendOne<RR_QuotientTilesByBlock>(rocRollerWgm(), args, arg);
                return true;
            case RR_MagicMultipleWgmMainBlock:
                WgmArgs::appendOne<RR_MagicMultipleWgmMainBlock>(rocRollerWgm(), args, arg);
                return true;
            case RR_MagicShiftAndSignWgmMainBlock:
                WgmArgs::appendOne<RR_MagicShiftAndSignWgmMainBlock>(rocRollerWgm(), args, arg);
                return true;
            case RR_NumTilesM:
                WgmArgs::appendOne<RR_NumTilesM>(rocRollerWgm(), args, arg);
                return true;
            case RR_NumTilesN:
                WgmArgs::appendOne<RR_NumTilesN>(rocRollerWgm(), args, arg);
                return true;
            case RR_SKNumTilesN:
                StreamKArgs::appendOne<RR_SKNumTilesN>(rocRollerStreamK(), args, arg);
                return true;
            case RR_SKNumWGs:
                StreamKArgs::appendOne<RR_SKNumWGs>(rocRollerStreamK(), args, arg);
                return true;
            case RR_SKNumSKTiles:
                StreamKArgs::appendOne<RR_SKNumSKTiles>(rocRollerStreamK(), args, arg);
                return true;
            case RR_SKNumSKTilesPerWG:
                StreamKArgs::appendOne<RR_SKNumSKTilesPerWG>(rocRollerStreamK(), args, arg);
                return true;
            case RR_SKNumDPTiles:
                StreamKArgs::appendOne<RR_SKNumDPTiles>(rocRollerStreamK(), args, arg);
                return true;
            case RR_SKNumDPTilesPerWG:
                StreamKArgs::appendOne<RR_SKNumDPTilesPerWG>(rocRollerStreamK(), args, arg);
                return true;
            case RR_SKMagicMultipleIters:
                StreamKArgs::appendOne<RR_SKMagicMultipleIters>(rocRollerStreamK(), args, arg);
                return true;
            case RR_SKMagicShiftsIters:
                StreamKArgs::appendOne<RR_SKMagicShiftsIters>(rocRollerStreamK(), args, arg);
                return true;
            case RR_SKMagicMultipleNumTilesN:
                StreamKArgs::appendOne<RR_SKMagicMultipleNumTilesN>(rocRollerStreamK(), args, arg);
                return true;
            case RR_SKMagicShiftsNumTilesN:
                StreamKArgs::appendOne<RR_SKMagicShiftsNumTilesN>(rocRollerStreamK(), args, arg);
                return true;
            default:
                return false;
            }
        }

        bool Solution::isStreamK() const
        {
            return m_needsStreamKGrid;
        }

        KernelInvocation Solution::buildCustomInvocation(CustomCallRequest const& request) const
        {
            auto const& problem  = request.problem;
            auto const& hardware = request.hardware;
            auto attributes = prepareCustomLaunchAttributes(
                problem, hardware, request.launch, request.gsuSettings);

            uint32_t grid = 0;
            if(m_needsStreamKGrid)
            {
                grid = StreamKArgs::validateStreamKGridConditions(
                    getCustomKernel(), sizeMapping.workspaceSizePerElemC, problem, hardware);
            }

            auto const& modes = getCustomKernel().grid;
            if(modes.x == CustomGridSize::RocRollerStreamKGrid
               || modes.y == CustomGridSize::RocRollerStreamKGrid
               || modes.z == CustomGridSize::RocRollerStreamKGrid)
            {
                attributes.numWorkGroups
                    = {resolveGridExtent(modes.x, grid, attributes, problem),
                       resolveGridExtent(modes.y, grid, attributes, problem),
                       resolveGridExtent(modes.z, grid, attributes, problem)};
            }
            else
            {
                attributes.numWorkGroups = getGridSize(attributes, problem);
            }
            finalizeCustomLaunchGeometry(attributes);
            LaunchState state(*this, request, attributes, grid);
            return packCustomCall(request, attributes, state);
        }

        size_t Solution::customWorkspaceSize(CustomWorkspaceType workspace,
                                             Problem const&      problem,
                                             Hardware const&     hardware) const
        {
            if(workspace != CustomWorkspaceType::RocRollerStreamK)
                return ContractionSolution::customWorkspaceSize(workspace, problem, hardware);

            // Reserve one partial tile per workgroup, even when tiles % grid == 0.
            auto const workspaceSizePerElemC = sizeMapping.workspaceSizePerElemC;
            auto const grid = StreamKArgs::streamKGrid(
                getCustomKernel(), workspaceSizePerElemC, problem, hardware);
            return sizeMapping.macroTile.x * sizeMapping.macroTile.y * workspaceSizePerElemC * grid;
        }

        std::string Solution::customUniformSummationOrderObstacle(Problem const&  problem,
                                                                  Hardware const& hardware,
                                                                  char const** obstacleToken) const
        {
            if(!m_needsStreamKGrid)
                return ContractionSolution::customUniformSummationOrderObstacle(
                    problem, hardware, obstacleToken);

            auto refuse = [&](char const* token, char const* detail) -> std::string {
                if(obstacleToken != nullptr)
                    *obstacleToken = token;
                return detail;
            };

            uint32_t grid = 0;
            try
            {
                grid = StreamKArgs::streamKGrid(
                    getCustomKernel(), sizeMapping.workspaceSizePerElemC, problem, hardware);
            }
            catch(StreamKBatchError const&)
            {
                return refuse("RocRollerStreamKBatch",
                              "rocRoller Stream-K launches a single batch");
            }
            catch(std::runtime_error const&)
            {
                return refuse("RocRollerStreamKGrid", "rocRoller Stream-K grid is not available");
            }
            auto const& sizes = problem.problemSizes();
            if(sizes.size() >= 3
               && streamKSplitsTilesUnevenly(static_cast<int64_t>(sizes[0]),
                                             static_cast<int64_t>(sizes[1]),
                                             getCustomKernel().macrotile.x,
                                             getCustomKernel().macrotile.y,
                                             grid))
                return refuse("RocRollerStreamKSplit",
                              "rocRoller Stream-K splits output tiles unevenly");
            return {};
        }

        bool Solution::isSolutionSupported(Problem const& problem, Hardware const& hardware) const
        {
            if(!m_needsStreamKGrid || problem.problemSizes().size() < 3)
                return true;

            // These rocRoller Stream-K kernels cannot use the data-parallel loop.
            // A smaller workspace may force the grid to the tile count, so
            // use the same workspace budget here as at launch.
            auto const grid = StreamKArgs::streamKGrid(
                getCustomKernel(), sizeMapping.workspaceSizePerElemC, problem, hardware);
            return !StreamKArgs::hasDataParallelTiles(getCustomKernel(), problem, grid);
        }
    }
}
