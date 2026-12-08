// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "analytical_utils.hpp"
#include "gemm.hpp"
#include "rocroller_interop.hpp"
#include "runtime_args_selection.hpp"

#include <Tensile/Solution/Rocroller/RocRollerStreamKGrid.hpp>

#include <stdexcept>

int chooseStreamKGridSize(std::shared_ptr<GemmKernel> gemm, const RocblasltContractionProblem& prob)
{
    if(!gemm->streamKHardware)
        throw std::runtime_error("Stream-K kernel without an origami hardware model");

    // One implementation, shared with the rocRoller-off launch. Filling the
    // inputs here and calling the shared grid helper means an edit
    // to the origami sequence cannot land on only one of the two paths.
    size_t elementSizeA_bits
        = rocRoller::DataTypeInfo::Get(hipblaslt::hip2RocRollerType(gemm->params->kernelType.typeA))
              .elementBits;
    size_t elementSizeB_bits
        = rocRoller::DataTypeInfo::Get(hipblaslt::hip2RocRollerType(gemm->params->kernelType.typeB))
              .elementBits;
    size_t elementSizeAcc = rocRoller::DataTypeInfo::Get(
                                hipblaslt::hip2RocRollerType(gemm->params->kernelType.typeAcc))
                                .elementBytes;

    TensileLite::RocRoller::RocRollerStreamKGridInputs inputs;
    inputs.m                     = prob.m;
    inputs.n                     = prob.n;
    inputs.k                     = prob.k;
    inputs.batch                 = prob.batch_count;
    inputs.numCUs                = static_cast<size_t>(prob.sm_count_target);
    inputs.tileM                 = static_cast<size_t>(gemm->params->workgroupTile.m);
    inputs.tileN                 = static_cast<size_t>(gemm->params->workgroupTile.n);
    inputs.tileK                 = static_cast<size_t>(gemm->params->workgroupTile.k);
    inputs.occupancy             = gemm->occupancy;
    inputs.workspaceSize         = prob.workspaceSize;
    inputs.workspaceSizePerElemC = elementSizeAcc;
    inputs.aDtype                = hipDataType_to_analytical_type(gemm->params->kernelType.typeA);
    inputs.bDtype                = hipDataType_to_analytical_type(gemm->params->kernelType.typeB);
    inputs.aElementBits          = elementSizeA_bits;
    inputs.bElementBits          = elementSizeB_bits;

    return static_cast<int>(
        TensileLite::RocRoller::rocRollerStreamKGrid(inputs, *gemm->streamKHardware));
}
