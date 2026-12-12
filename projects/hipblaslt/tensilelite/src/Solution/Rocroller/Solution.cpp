// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <Tensile/ContractionProblem.hpp>
#include <Tensile/Solution/Rocroller/ArgState.hpp>
#include <Tensile/Solution/Rocroller/Solution.hpp>
#include <Tensile/Solution/Rocroller/StreamKArgs.hpp>
#include <Tensile/Solution/Rocroller/WgmArgs.hpp>

#include <algorithm>
#include <iterator>

namespace TensileLite
{
    namespace RocRoller
    {
        namespace
        {
            bool appendRocRollerArg(void* state,
                                    KernelArguments& args,
                                    CustomArgDefinition const& arg)
            {
                auto& context = *static_cast<ArgState*>(state);
                using enum CustomArgSemantic;
                switch(arg.semantic)
                {
                case RR_WorkgroupMapping:
                    WgmArgs::appendOne<RR_WorkgroupMapping>(context, args, arg);
                    return true;
                case RR_MagicMultipleWgm:
                    WgmArgs::appendOne<RR_MagicMultipleWgm>(context, args, arg);
                    return true;
                case RR_MagicShiftAndSignWgm:
                    WgmArgs::appendOne<RR_MagicShiftAndSignWgm>(context, args, arg);
                    return true;
                case RR_MagicMultipleNumTilesN:
                    WgmArgs::appendOne<RR_MagicMultipleNumTilesN>(context, args, arg);
                    return true;
                case RR_MagicShiftAndSignNumTilesN:
                    WgmArgs::appendOne<RR_MagicShiftAndSignNumTilesN>(context, args, arg);
                    return true;
                case RR_QuotientTilesMByWgm:
                    WgmArgs::appendOne<RR_QuotientTilesMByWgm>(context, args, arg);
                    return true;
                case RR_MagicMultipleWgmTail:
                    WgmArgs::appendOne<RR_MagicMultipleWgmTail>(context, args, arg);
                    return true;
                case RR_MagicShiftAndSignWgmTail:
                    WgmArgs::appendOne<RR_MagicShiftAndSignWgmTail>(context, args, arg);
                    return true;
                case RR_QuotientTilesByBlock:
                    WgmArgs::appendOne<RR_QuotientTilesByBlock>(context, args, arg);
                    return true;
                case RR_MagicMultipleWgmMainBlock:
                    WgmArgs::appendOne<RR_MagicMultipleWgmMainBlock>(context, args, arg);
                    return true;
                case RR_MagicShiftAndSignWgmMainBlock:
                    WgmArgs::appendOne<RR_MagicShiftAndSignWgmMainBlock>(context, args, arg);
                    return true;
                case RR_NumTilesM:
                    WgmArgs::appendOne<RR_NumTilesM>(context, args, arg);
                    return true;
                case RR_NumTilesN:
                    WgmArgs::appendOne<RR_NumTilesN>(context, args, arg);
                    return true;
                case RR_SKNumTilesN:
                    StreamKArgs::appendOne<RR_SKNumTilesN>(context, args, arg);
                    return true;
                case RR_SKNumWGs:
                    StreamKArgs::appendOne<RR_SKNumWGs>(context, args, arg);
                    return true;
                case RR_SKNumSKTiles:
                    StreamKArgs::appendOne<RR_SKNumSKTiles>(context, args, arg);
                    return true;
                case RR_SKNumSKTilesPerWG:
                    StreamKArgs::appendOne<RR_SKNumSKTilesPerWG>(context, args, arg);
                    return true;
                case RR_SKNumDPTiles:
                    StreamKArgs::appendOne<RR_SKNumDPTiles>(context, args, arg);
                    return true;
                case RR_SKNumDPTilesPerWG:
                    StreamKArgs::appendOne<RR_SKNumDPTilesPerWG>(context, args, arg);
                    return true;
                case RR_SKMagicMultipleIters:
                    StreamKArgs::appendOne<RR_SKMagicMultipleIters>(context, args, arg);
                    return true;
                case RR_SKMagicShiftsIters:
                    StreamKArgs::appendOne<RR_SKMagicShiftsIters>(context, args, arg);
                    return true;
                case RR_SKMagicMultipleNumTilesN:
                    StreamKArgs::appendOne<RR_SKMagicMultipleNumTilesN>(context, args, arg);
                    return true;
                case RR_SKMagicShiftsNumTilesN:
                    StreamKArgs::appendOne<RR_SKMagicShiftsNumTilesN>(context, args, arg);
                    return true;
                default:
                    return false;
                }
            }
        }

        bool Solution::usesStreamKFlags() const
        {
            return m_needsStreamKGrid || ContractionSolution::usesStreamKFlags();
        }

        size_t Solution::getGridExtent(CustomGridSize                      mode,
                                       CustomKernelLaunchAttributes const& attributes,
                                       Problem const&                      problem,
                                       Hardware const&                     hardware) const
        {
            if(mode == CustomGridSize::RocRollerStreamKGrid)
                return StreamKArgs::checkedStreamKGrid(
                    getCustomKernel(), sizeMapping.workspaceSizePerElemC, problem, hardware);
            return ContractionSolution::getGridExtent(mode, attributes, problem, hardware);
        }

        KernelInvocation Solution::buildCustomInvocation(CustomCallRequest const& request) const
        {
            auto const& problem  = request.problem;
            auto const& hardware = request.hardware;
            auto attributes = prepareCustomLaunchAttributes(
                problem, hardware, request.launch, request.gsuSettings);
            attributes.numWorkGroups = getGridSize(attributes, problem, hardware);

            uint32_t grid = 0;
            if(m_needsStreamKGrid)
            {
                // Reuse the raw axis before the shared launch rules can flatten the grid.
                // A workspace or kernarg can need the grid even without a matching axis.
                auto const& descriptorGrid = getCustomKernel().grid;
                CustomGridSize const modes[] = {descriptorGrid.x, descriptorGrid.y, descriptorGrid.z};
                auto const axis = std::find(std::begin(modes), std::end(modes), CustomGridSize::RocRollerStreamKGrid);
                auto const&  groups    = attributes.numWorkGroups;
                size_t const extents[] = {groups.x, groups.y, groups.z};
                grid = axis != std::end(modes)
                           ? static_cast<uint32_t>(extents[axis - std::begin(modes)])
                           : StreamKArgs::checkedStreamKGrid(
                               getCustomKernel(), sizeMapping.workspaceSizePerElemC, problem, hardware);
            }
            finalizeCustomLaunchGeometry(attributes);
            ArgState state(problem.problemSizes(), getCustomKernel().macrotile, grid);
            return packCustomCall(request, attributes, {&state, &appendRocRollerArg});
        }

        size_t Solution::customWorkspaceSize(CustomWorkspaceType workspace,
                                             Problem const&      problem,
                                             Hardware const&     hardware) const
        {
            if(workspace != CustomWorkspaceType::RocRollerStreamK)
                return ContractionSolution::customWorkspaceSize(workspace, problem, hardware);

            // Reserve one partial tile per workgroup, even when tiles % grid == 0.
            auto const workspaceSizePerElemC = sizeMapping.workspaceSizePerElemC;
            auto const grid
                = StreamKArgs::streamKGrid(getCustomKernel(), workspaceSizePerElemC, problem, hardware);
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

            uint32_t grid;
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
               && rocRollerStreamKSplitsTilesUnevenly(static_cast<int64_t>(sizes[0]),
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
