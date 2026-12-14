// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <Tensile/AMDGPU.hpp>
#include <Tensile/ContractionProblem.hpp>
#include <Tensile/ContractionSolution.hpp>
#include <Tensile/KernelArguments/Rocroller/RocRollerErrors.hpp>
#include <Tensile/KernelArguments/Rocroller/RocRollerStreamKArgs.hpp>
#include <Tensile/KernelArguments/Rocroller/RocRollerStreamKGrid.hpp>
#include <Tensile/KernelArguments/Rocroller/RocRollerStreamKKernargs.hpp>
#include <Tensile/Utils.hpp>
#include <Tensile/UtilsOrigami.hpp>
#include <Tensile/hip/HipHardware.hpp>

#include <stdexcept>
#include <vector>

namespace TensileLite
{
    namespace RocRoller
    {
        bool StreamKArgs::hasDataParallelTiles(CustomKernel const&           descriptor,
                                               ContractionProblemGemm const& problem,
                                               uint32_t                      grid)
        {
            constexpr size_t kMinProblemSizes = 3;
            auto const& sizes = problem.problemSizes();
            if(sizes.size() < kMinProblemSizes)
                return false;
            return streamKHasDataParallelTiles(static_cast<int64_t>(sizes[0]),
                                               static_cast<int64_t>(sizes[1]),
                                               static_cast<int64_t>(sizes.back()),
                                               descriptor.macrotile.x,
                                               descriptor.macrotile.y,
                                               descriptor.macrotile.z,
                                               grid);
        }

        uint32_t StreamKArgs::streamKGrid(CustomKernel const&           descriptor,
                                          size_t                        workspaceSizePerElemC,
                                          ContractionProblemGemm const& problem,
                                          Hardware const&               hardware)
        {
            AMDGPU const* pAMDGPU = dynamic_cast<AMDGPU const*>(&hardware);
            if(pAMDGPU == nullptr)
                throw std::runtime_error("rocRoller Stream-K grid needs AMDGPU hardware");

            auto extents = [](size_t n, auto&& at) {
                std::vector<size_t> out;
                out.reserve(n);
                for(size_t i = 0; i < n; ++i)
                    out.push_back(static_cast<size_t>(at(i)));
                return out;
            };

            StreamKGridRequest req;
            req.freeA = extents(problem.freeIndicesA().size(), [&](size_t i) {
                return problem.freeSizeA(i);
            });
            req.freeB = extents(problem.freeIndicesB().size(), [&](size_t i) {
                return problem.freeSizeB(i);
            });
            req.bound = extents(problem.boundIndices().size(), [&](size_t i) {
                return problem.boundSize(i);
            });
            req.batch = extents(problem.batchIndices().size(), [&](size_t i) {
                return problem.batchSize(i);
            });
            req.smCountTarget         = problem.getParams().smCountTarget();
            req.computeUnitCount      = pAMDGPU->computeUnitCount;
            req.persistentMaxCUs      = pAMDGPU->persistentMaxCUs;
            req.tileM                 = static_cast<size_t>(descriptor.macrotile.x);
            req.tileN                 = static_cast<size_t>(descriptor.macrotile.y);
            req.tileK                 = static_cast<size_t>(descriptor.macrotile.z);
            req.occupancy             = static_cast<int>(descriptor.occupancy);
            req.workspaceSize         = problem.workspaceSize();
            req.workspaceSizePerElemC = workspaceSizePerElemC;

            // The kernargs count tiles in M and N only, whereas the grid folds batch in.
            // Selection emits BatchSizeEqual(1) for RR_GEMM_ kernels; enforce it at launch too.
            for(size_t extent : req.batch)
            {
                if(extent != 1)
                    throw StreamKBatchError(
                        "rocRoller Stream-K kernels launch a single batch; the grid "
                        "counts every batch and the kernargs do not");
            }

            hip::HipAMDGPU const* hipAMDGPU = dynamic_cast<hip::HipAMDGPU const*>(&hardware);
            req.hasAnalyticalHardware
                = hipAMDGPU != nullptr && hipAMDGPU->analyticalHardware != nullptr;
            // rocRoller reads the element widths off its kernel's own A/B types;
            // for the kernel selected to serve this problem those are the problem's types.
            if(req.hasAnalyticalHardware)
            {
                auto elementBits = [](rocisa::DataType type) -> size_t {
                    return static_cast<size_t>(rocisa::GetElementSize(type) * 8.0f + 0.5f);
                };
                req.aDtype       = datatypeToAnalyticalDatatype(problem.a().dataType());
                req.bDtype       = datatypeToAnalyticalDatatype(problem.b().dataType());
                req.aElementBits = elementBits(problem.a().dataType());
                req.bElementBits = elementBits(problem.b().dataType());
            }

            // With occupancy 0, missing analytical hardware, or empty M, N or batch,
            // use the CU count capped by smCountTarget, persistentMaxCUs and the flag region.
            auto const plan = assembleStreamKGrid(req, StreamKFlagElements);
            if(!plan.useOrigami)
                return plan.fallbackGrid;

            // A workgroup writes a flag only when it holds a partial tile.
            // A whole-tile grid can exceed the flag slot; a partial-tile grid cannot.
            uint32_t grid = RocRoller::streamKGrid(plan.inputs, *(hipAMDGPU->analyticalHardware));
            uint64_t tiles = 1;
            if(plan.inputs.tileM != 0 && plan.inputs.tileN != 0)
                tiles = ((plan.inputs.m + plan.inputs.tileM - 1) / plan.inputs.tileM)
                        * ((plan.inputs.n + plan.inputs.tileN - 1) / plan.inputs.tileN);
            if(grid > StreamKFlagElements && grid != 0 && tiles % grid != 0)
                grid = StreamKFlagElements;
            return grid;
        }

        uint32_t
            StreamKArgs::validateStreamKGridConditions(CustomKernel const&           descriptor,
                                                       size_t                        workspaceSizePerElemC,
                                                       ContractionProblemGemm const& problem,
                                                       Hardware const&               hardware)
        {
            if(problem.problemSizes().size() < 3)
                throw std::runtime_error(
                    "rocRoller Stream-K launches need M, N and K problem sizes");
            uint32_t grid = streamKGrid(descriptor, workspaceSizePerElemC, problem, hardware);
            if(hasDataParallelTiles(descriptor, problem, grid))
                throw StreamKDataParallelError(
                    concatenate("rocRoller Stream-K kernel ",
                                descriptor.name,
                                " cannot run data-parallel tiles: grid ",
                                grid,
                                " is too small for problem ",
                                problem.problemSizes()[0],
                                "x",
                                problem.problemSizes()[1],
                                " with macrotile ",
                                descriptor.macrotile.x,
                                "x",
                                descriptor.macrotile.y));
            return grid;
        }
    }
}
