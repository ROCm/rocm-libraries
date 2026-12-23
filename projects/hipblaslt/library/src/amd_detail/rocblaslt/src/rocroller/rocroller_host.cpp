// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

/*********************************************************
 * The implementation of the rocblaslt<->rocRoller interface layer. *
 *********************************************************/

#include "rocroller_host.hpp"
#include "analytical_utils.hpp"
#include "custom_kernels.hpp"
#include "gemm.hpp"
#include "kernel_type.hpp"
#include "parameter_selection.hpp"
#include "runtime_args_selection.hpp"
#include "solution_cache.hpp"
#include "solution_selection.hpp"

#include "Debug.hpp"
#include "handle.h"
#include "rocblaslt-auxiliary.h"
#include "rocblaslt_algo_fields.hpp"
#include "utility.hpp"

#include <rocRoller/GPUArchitecture/GPUArchitectureLibrary.hpp>

#include <optional>

using namespace rocRoller;

std::string rocRollerShortKernelNameFromEncodedSolutionIndex(int encodedSolutionIndex)
{
    return shortRocRollerKernelNameFromSolutionIndex(indexToParameters(encodedSolutionIndex));
}

/**
 * @brief RocRollerHandle
 *
 * State that is needed for executing rocRoller kernels
 *
 */
struct RocRollerHandle
{
    SolutionCache cache;

    // Looked up on the first block-scaled problem, so other workloads never load the
    // rocRoller architecture library for it.
    std::optional<bool> hasBlockScaling;
};

/**
 * @brief Create a new rocRoller handle.
 *
 * This should be done whenever a hipBLASLt handle is created.
 *
 * @param handle
 */
void rocroller_create_handle(void** handle)
{
    auto rr_handle = std::make_unique<RocRollerHandle>();

    // The custom kernels are built for gfx950 only. The handle belongs to the
    // current device.
    int             device = 0;
    hipDeviceProp_t prop;
    const bool      isGfx950 = hipGetDevice(&device) == hipSuccess
                          && hipGetDeviceProperties(&prop, device) == hipSuccess
                          && rocblaslt_internal_get_arch_name(prop) == "gfx950";
    if(isGfx950 && getenv("HIPBLASLT_ROCROLLER_NO_CUSTOM_KERNEL") == nullptr)
    {
        // If these kernels are loaded, they are used instead of RocRoller kernels
        preloadCustomKernels(rr_handle->cache);
    }
    *handle = rr_handle.release();
}

/**
 * @brief Destroy a rocRoller handle
 *
 * This should be done whenever a hipBLASLt handle is destroyed.
 *
 * @param handle
 */
void rocroller_destroy_handle(void* handle)
{
    delete static_cast<RocRollerHandle*>(handle);
}

inline std::string scaleModeOption(RocblasltContractionProblem::ScalingFormat scale)
{
    switch(scale)
    {
    case RocblasltContractionProblem::ScalingFormat::Scalar:
        return "1";
    case RocblasltContractionProblem::ScalingFormat::Vector:
        return "2";
    case RocblasltContractionProblem::ScalingFormat::Block_32_UE8M0:
        return "3";
    case RocblasltContractionProblem::ScalingFormat::Block_32_UE8M0_32_8_EXT:
        return "1001";
    default:
        return "";
    }
}

inline void logBench(const RocblasltContractionProblem& prob,
                     const int&                         solutionIndex,
                     bool                               flush,
                     const int32_t&                     rotatingBufferSize,
                     const int32_t&                     coldIterations,
                     const int32_t&                     hotIterations)
{
    auto s = log_str(__func__,
                     "--api_method",
                     "c",
                     "-m",
                     prob.m,
                     "-n",
                     prob.n,
                     "-k",
                     prob.k,
                     "--lda",
                     prob.col_stride_a,
                     "--ldb",
                     prob.col_stride_b,
                     "--ldc",
                     prob.col_stride_c,
                     "--ldd",
                     prob.col_stride_d,
                     "--stride_a",
                     prob.batch_stride_a,
                     "--stride_b",
                     prob.batch_stride_b,
                     "--stride_c",
                     prob.batch_stride_c,
                     "--stride_d",
                     prob.batch_stride_d,
                     "--alpha",
                     *((float*)prob.alpha),
                     "--beta",
                     *((float*)prob.beta),
                     "--transA",
                     prob.trans_a ? "T" : "N",
                     "--transB",
                     prob.trans_b ? "T" : "N",
                     "--batch_count",
                     prob.batch_count,
                     "--scaleA",
                     scaleModeOption(prob.scaleAType),
                     "--scaleB",
                     scaleModeOption(prob.scaleBType),
                     "--a_type",
                     hipDataType_to_bench_string(prob.a_type),
                     "--b_type",
                     hipDataType_to_bench_string(prob.b_type),
                     "--c_type",
                     hipDataType_to_bench_string(prob.c_type),
                     "--d_type",
                     hipDataType_to_bench_string(prob.d_type),
                     "--compute_type",
                     "f32_r",
                     "--algo_method",
                     "index",
                     "--solution_index",
                     solutionIndex,
                     flush ? "--flush" : "",
                     "--rotating",
                     rotatingBufferSize,
                     "--cold_iters",
                     coldIterations,
                     "--iters",
                     hotIterations);

    if(get_logger_layer_mode() & rocblaslt_layer_mode_log_bench)
        log_bench_from_str(s);
    if(rocblaslt::Debug::Instance().printLogAsMarker())
    {
        rocblaslt::Debug::Instance().logMarkerStart(s.c_str());
        rocblaslt::Debug::Instance().logMarkerStop();
    }
}

inline void logProfile(const RocblasltContractionProblem& prob,
                       bool                               flush,
                       const int32_t&                     rotatingBufferSize,
                       const int32_t&                     coldIterations,
                       const int32_t&                     hotIterations)
{
    log_profile("matmul",
                "M",
                prob.m,
                "N",
                prob.n,
                "K",
                prob.k,
                "lda",
                prob.col_stride_a,
                "ldb",
                prob.col_stride_b,
                "ldc",
                prob.col_stride_c,
                "ldd",
                prob.col_stride_d,
                "stride_a",
                prob.batch_stride_a,
                "stride_b",
                prob.batch_stride_b,
                "stride_c",
                prob.batch_stride_c,
                "stride_d",
                prob.batch_stride_e,
                "alpha",
                *((float*)prob.alpha),
                "beta",
                *((float*)prob.beta),
                "transA",
                prob.trans_a == HIPBLAS_OP_T ? "T" : "N",
                "transB",
                prob.trans_b == HIPBLAS_OP_T ? "T" : "N",
                "batch_count",
                prob.batch_count,
                "scaleA",
                scaleModeOption(prob.scaleAType),
                "scaleB",
                scaleModeOption(prob.scaleBType),
                "a_type",
                hipDataType_to_bench_string(prob.a_type),
                "b_type",
                hipDataType_to_bench_string(prob.b_type),
                "c_type",
                hipDataType_to_bench_string(prob.c_type),
                "d_type",
                hipDataType_to_bench_string(prob.d_type),
                "compute_type",
                "f32_r",
                "flush",
                flush ? "true" : "false",
                "rotating",
                rotatingBufferSize,
                "cold_iters",
                coldIterations,
                "iters",
                hotIterations);
}

inline void logExtendedProfile(const RocblasltContractionProblem& prob,
                               const int&                         solutionIndex,
                               const std::string&                 kernelName,
                               bool                               flush,
                               const int32_t&                     rotatingBufferSize,
                               const int32_t&                     coldIterations,
                               const int32_t&                     hotIterations)
{
    log_profile("matmul",
                "M",
                prob.m,
                "N",
                prob.n,
                "K",
                prob.k,
                "lda",
                prob.col_stride_a,
                "ldb",
                prob.col_stride_b,
                "ldc",
                prob.col_stride_c,
                "ldd",
                prob.col_stride_d,
                "stride_a",
                prob.batch_stride_a,
                "stride_b",
                prob.batch_stride_b,
                "stride_c",
                prob.batch_stride_c,
                "stride_d",
                prob.batch_stride_e,
                "alpha",
                *((float*)prob.alpha),
                "beta",
                *((float*)prob.beta),
                "transA",
                prob.trans_a == HIPBLAS_OP_T ? "T" : "N",
                "transB",
                prob.trans_b == HIPBLAS_OP_T ? "T" : "N",
                "batch_count",
                prob.batch_count,
                "scaleA",
                scaleModeOption(prob.scaleAType),
                "scaleB",
                scaleModeOption(prob.scaleBType),
                "a_type",
                hipDataType_to_bench_string(prob.a_type),
                "b_type",
                hipDataType_to_bench_string(prob.b_type),
                "c_type",
                hipDataType_to_bench_string(prob.c_type),
                "d_type",
                hipDataType_to_bench_string(prob.d_type),
                "compute_type",
                "f32_r",
                "flush",
                flush ? "true" : "false",
                "rotating",
                rotatingBufferSize,
                "cold_iters",
                coldIterations,
                "iters",
                hotIterations,
                "solution_index",
                solutionIndex,
                "kernel_name",
                kernelName);
}

/**
 * Generate a kernel from a given SolutionIndexParameters value.
 */
rocblaslt_status
    genKernelFromSolutionIndexParameters(rocblaslt_handle             handle,
                                         KernelType                   kernelType,
                                         SolutionIndexParameters      solutionIndexParameter,
                                         int                          solutionIndex,
                                         std::shared_ptr<GemmKernel>& kernel)
{
    RocRollerHandle* rocroller_handle
        = static_cast<RocRollerHandle*>(handle->rocroller_handle.get());
    auto             params           = genSolutionParameters(kernelType, solutionIndexParameter);

    // Kernels whose LDS ops leave diverging waitcnt states at the KLoop labels are rejected by
    // rocRoller; regenerating them with the LDS queue drained at those labels makes the states
    // agree. Kernels that build on the first attempt are left untouched.
    for(bool syncLDSQueue : {false, true})
    {
        params->syncLDSQueueAtKLoop = syncLDSQueue;
        try
        {
            kernel = RocRollerGemmKernel::generate(params);
            if(solutionIndexParameter.streamK)
                kernel->streamKHardware.emplace(origami::hardware_t::get_hardware_for_device(
                    handle->device, handle->properties));
            rocroller_handle->cache.addKernel(kernelType, solutionIndexParameter, kernel);
            return rocblaslt_status_success;
        }
        catch(const std::exception& e)
        {
            std::stringstream msg;
            msg << "Error building the following kernel:" << std::endl;
            msg << params->toString() << std::endl;
            msg << e.what() << std::endl;
            log_info(__func__, msg.str());

            bool waitcntStateDiverged
                = std::string(e.what()).find("with a different waitcnt state") != std::string::npos;
            if(syncLDSQueue || !waitcntStateDiverged)
                return rocblaslt_status_not_implemented;
        }
    }

    return rocblaslt_status_not_implemented;
}

/**
 * Whether the handle's device has the block scaling that kernelType asks for. Without it
 * every candidate kernel fails to generate, each after seconds of work.
 */
static bool supportsBlockScaling(rocblaslt_handle handle, const KernelType& kernelType)
{
    if(!isBlockScaling(kernelType.scaleTypeA.format)
       && !isBlockScaling(kernelType.scaleTypeB.format))
        return true;

    auto& hasBlockScaling
        = static_cast<RocRollerHandle*>(handle->rocroller_handle.get())->hasBlockScaling;
    if(!hasBlockScaling)
    {
        hasBlockScaling = false;
        try
        {
            auto target     = GPUArchitectureTarget::fromString(handle->properties.gcnArchName,
                                                            handle->properties.asicRevision);
            hasBlockScaling = GPUArchitectureLibrary::getInstance()->HasCapability(
                target, GPUCapability::HasBlockScaling32);
        }
        catch(const std::exception& e)
        {
            // fromString throws on an architecture rocRoller does not know, such as gfx1100.
            log_info(__func__, e.what());
        }
    }
    return *hasBlockScaling;
}

bool rocRollerUsesOcpFp8(rocblaslt_handle handle)
{
    try
    {
        const auto target = GPUArchitectureTarget::fromString(handle->properties.gcnArchName,
                                                              handle->properties.asicRevision);
        const auto archs  = GPUArchitectureLibrary::getInstance();
        // HasCapability also returns false for unregistered feature variants.
        // Only treat the target as OCP if rocRoller knows its matrix instructions.
        return (archs->HasCapability(target, GPUCapability::HasMFMA)
                || archs->HasCapability(target, GPUCapability::HasWMMA))
               && !archs->HasCapability(target, GPUCapability::HasNaNoo);
    }
    catch(const std::exception&)
    {
        // rocRoller cannot run kernels on an unrecognized architecture.
        return false;
    }
}

/**
 * @brief Find the best rocRoller kernels for a given problem
 *
 * This mimics the functionality of getBestSolutions in tensile_host.cpp
 *
 * For a given kernel type and problem, determines the SolutionIndexParameters
 * that should be used.
 *
 * Checks to see if a kernel has already been generated for the chosen SolutionIndexParameters.
 *
 * If it hasn't, a new kernel will be generated and stored in generatedKernels.
 *
 * At the moment, only returns a single solution.
 *
 * @param handle
 * @param prob
 * @param requestedAlgoCount
 * @param heuristicResultsArray
 * @param maxWorkSpaceBytes
 * @param returnAlgoCount
 * @return rocblaslt_status
 */
rocblaslt_status
    getRocRollerBestSolutions(rocblaslt_handle                   handle,
                              const RocblasltContractionProblem& prob,
                              int                                requestedAlgoCount,
                              rocblaslt_matmul_heuristic_result  heuristicResultsArray[],
                              size_t                             maxWorkSpaceBytes,
                              int*                               returnAlgoCount)
{
    RocRollerHandle* rocroller_handle
        = static_cast<RocRollerHandle*>(handle->rocroller_handle.get());
    auto             kernelType       = genKernelType(prob);
    int              index;
    *returnAlgoCount = 0;

    if(prob.bias != nullptr)
    {
        std::cerr << "rocRoller does not support bias" << std::endl;
        return rocblaslt_status_invalid_value;
    }

    if(prob.batch_count != 1)
    {
        std::cerr << "rocRoller only supports 1 batch_count not " << prob.batch_count << std::endl;
        return rocblaslt_status_invalid_value;
    }

    auto scale_type = normalizeOperandType(prob.scale_type);
    if(scale_type != HIPBLASLT_DATATYPE_INVALID && scale_type != HIP_R_32F)
    {
        // hip2RocRollerType throws on a format rocRoller does not name.
        std::cerr << "rocRoller only supports F32 as scale type not "
                  << hipDataType_to_string(scale_type) << std::endl;
        return rocblaslt_status_invalid_value;
    }

    if(kernelType.typeAcc != HIP_R_32F)
    {
        std::cerr << "rocRoller only supports F32 accumulation, not "
                  << hipDataType_to_string(kernelType.typeAcc) << std::endl;
        return rocblaslt_status_invalid_value;
    }

    std::vector<SolutionIndexParameters> solutionIndexParameters;
    if(!origamiHasHardwareModel(handle->properties.gcnArchName))
        log_info(__func__,
                 "no origami hardware model to rank rocRoller kernels for ",
                 handle->properties.gcnArchName);
    else if(supportsBlockScaling(handle, kernelType))
        solutionIndexParameters = chooseSolutionIndexParameters(
            kernelType, prob, requestedAlgoCount, handle->device, handle->properties);
    else
        log_info(
            __func__, "no block-scaled rocRoller kernels for ", handle->properties.gcnArchName);

    int i = 0;
    for(auto const& solutionIndexParameter : solutionIndexParameters)
    {
        if(requestedAlgoCount != -1 && i >= requestedAlgoCount)
            break;

        index = parametersToIndex(solutionIndexParameter);

        auto existingSolution = rocroller_handle->cache.getKernel(
            kernelType, solutionIndexParameter, ProblemDims{prob.m, prob.n, prob.k});
        std::shared_ptr<GemmKernel> kernel;
        // If kernel doesn't already exist, generate it
        if(!existingSolution)
        {
            // Validate problem dimensions match kernel tile requirements before generating kernel
            // to avoid rocRoller expression evaluation with invalid dimensions
            if(solutionIndexParameter.workgroupTile.m > 0 && solutionIndexParameter.workgroupTile.n > 0
                && solutionIndexParameter.workgroupTile.k > 0)
            {
                if(prob.m % solutionIndexParameter.workgroupTile.m != 0
                    || prob.n % solutionIndexParameter.workgroupTile.n != 0
                    || prob.k % solutionIndexParameter.workgroupTile.k != 0)
                {
                    continue;  // Skip this solution entirely
                }
            }

            auto status = genKernelFromSolutionIndexParameters(
                handle, kernelType, solutionIndexParameter, index, kernel);
            if(status != rocblaslt_status_success)
                continue;
        }
        else
        {
            kernel = *existingSolution;
        }

        if (!kernel->isSupportedProblem(prob))
        {
            continue;
        }

        // Fill out heuristicResultsArray
        // The most important thing to do is set the solutionIndex
        // A rocRoller solution has no SolutionUID, so the algo records none.
        heuristicResultsArray[i].algo = rocblaslt_matmul_algo{};
        rocblaslt::algo::setSolution(heuristicResultsArray[i].algo, index, 0);
        rocblaslt::algo::setMaxWorkspaceBytes(heuristicResultsArray[i].algo, maxWorkSpaceBytes);
        heuristicResultsArray[i].state                    = rocblaslt_status_success;
        heuristicResultsArray[i].workspaceSize            = kernel->workspaceRequired(prob);
        i++;
    }

    *returnAlgoCount = i;
    for(; i < requestedAlgoCount; i++)
    {
        heuristicResultsArray[i].state = rocblaslt_status_invalid_value;
    }

    return rocblaslt_status_success;
}

/**
 * Return all of the possible solutions for a KernelType
 */
rocblaslt_status
    getAllSolutionsRocRoller(RocblasltContractionProblem&                    prob,
                             rocblaslt_handle                                handle,
                             std::vector<rocblaslt_matmul_heuristic_result>& heuristicResults,
                             size_t                                          maxWorkSpaceBytes)
{
    heuristicResults.resize(maxNumberSolutions());
    int  returnAlgoCount;
    auto result = getRocRollerBestSolutions(
        handle, prob, -1, heuristicResults.data(), maxWorkSpaceBytes, &returnAlgoCount);
    heuristicResults.resize(returnAlgoCount);
    return result;
}

/**
 * Return a list of heuristicResults for a given list of solution indices
 */
void getRocRollerSolutionsFromIndex(
    rocblaslt_handle                                handle,
    int                                             solutionIndex,
    std::vector<rocblaslt_matmul_heuristic_result>& heuristicResults,
    size_t                                          maxWorkSpaceBytes)
{
    rocblaslt_matmul_heuristic_result result;
    memset(&result, 0, sizeof(rocblaslt_matmul_heuristic_result));
    // A rocRoller solution has no SolutionUID, so the algo records none.
    rocblaslt::algo::setSolution(result.algo, solutionIndex, 0);
    rocblaslt::algo::setMaxWorkspaceBytes(result.algo, maxWorkSpaceBytes);
    result.state                    = rocblaslt_status_success;
    result.workspaceSize            = 0;
    heuristicResults.push_back(result);
}

/**
 * @brief Get a kernel based on the provided problem and algo.
 *
 * @param handle
 * @param prob
 * @param algo
 * @param kernel
 * @return rocblaslt_status
 */
rocblaslt_status getKernelFromAlgo(rocblaslt_handle                   handle,
                                   const RocblasltContractionProblem& prob,
                                   const rocblaslt_matmul_algo*       algo,
                                   std::shared_ptr<GemmKernel>&       kernel)
{
    if(algo == nullptr)
        return rocblaslt_status_invalid_pointer;

    // An algo from the Tensile path holds a Tensile index. Decoding it as a rocRoller index
    // yields an arbitrary tile whose kernel can take minutes to generate.
    const int solutionIndex = rocblaslt::algo::buildIndex(*algo);
    if(!isRocRollerSolutionIndex(solutionIndex))
    {
        log_info(__func__, "not a rocRoller solution index: ", solutionIndex);
        return rocblaslt_status_invalid_value;
    }

    RocRollerHandle* rocroller_handle
        = static_cast<RocRollerHandle*>(handle->rocroller_handle.get());
    auto             kernelType       = genKernelType(prob);

    auto solutionIndexParameters = indexToParameters(solutionIndex);

    // rocRoller's StreamK implementation is not USO compliant.
    if(solutionIndexParameters.streamK && prob.uniform_summation_order != 0)
    {
        log_info(__func__, "Stream-K solution under uniform summation order: ", solutionIndex);
        return rocblaslt_status_invalid_value;
    }

    // A Stream-K kernel sizes its grid with origami's model of the handle's device.
    if(solutionIndexParameters.streamK && !origamiHasHardwareModel(handle->properties.gcnArchName))
    {
        log_info(__func__, "Stream-K solution without an origami hardware model: ", solutionIndex);
        return rocblaslt_status_invalid_value;
    }

    auto existingKernel = rocroller_handle->cache.getKernel(
        kernelType, solutionIndexParameters, ProblemDims{prob.m, prob.n, prob.k});
    if(existingKernel)
    {
        kernel = *existingKernel;
        return rocblaslt_status_success;
    }
    else
    {
        auto status = genKernelFromSolutionIndexParameters(
            handle, kernelType, solutionIndexParameters, solutionIndex, kernel);
        return status;
    }
}

rocblaslt_status isRocRollerSolutionSupported(rocblaslt_handle             handle,
                                              RocblasltContractionProblem& prob,
                                              rocblaslt_matmul_algo*       algo,
                                              size_t*                      workspaceSizeInBytes)
{
    std::shared_ptr<GemmKernel> kernel;
    auto                        status = getKernelFromAlgo(handle, prob, algo, kernel);
    if(status != rocblaslt_status_success)
        return status;

    if(!kernel->isSupportedProblem(prob))
    {
        return rocblaslt_status_invalid_value;
    }

    *workspaceSizeInBytes = kernel->workspaceRequired(prob);
    return rocblaslt_status_success;
}

/**
 * @brief Execute a contraction problem.
 *
 * This mimics the behavior of runContractionProblem in tensile_host.cpp
 *
 * If an algo has not been provided, call getRocRollerBestSolutions to find one.
 *
 * Find the kernel to run in generatedKernels and execute it.
 *
 * @param handle
 * @param algo
 * @param prob
 * @return rocblaslt_status
 */
rocblaslt_status runRocRollerContractionProblem(rocblaslt_handle                   handle,
                                                const rocblaslt_matmul_algo*       algo,
                                                const RocblasltContractionProblem& prob)
{
    rocblaslt_matmul_heuristic_result heuristicResult;
    if(algo == nullptr)
    {
        int  returnAlgoCount;
        auto status = getRocRollerBestSolutions(
            handle, prob, 1, &heuristicResult, prob.workspaceSize, &returnAlgoCount);
        if(status != rocblaslt_status_success)
            return status;
        if(returnAlgoCount == 0)
        {
            return rocblaslt_status_not_implemented;
        }
        algo = &heuristicResult.algo;
    }

    // Get the values of static member variables flush and rotating size from UserClientArguments
    UserClientArguments ClientArguments;
    bool                flush              = ClientArguments.GetFlushValue();
    int32_t             rotatingBufferSize = ClientArguments.GetRotatingBufferSizeValue();
    int32_t             hotIterations      = ClientArguments.GetHotIterationsValue();
    int32_t             coldIterations     = ClientArguments.GetColdIterationsValue();

    const int32_t solutionIndex = rocblaslt::algo::buildIndex(*algo);

    if((get_logger_layer_mode() & rocblaslt_layer_mode_log_bench)
       || rocblaslt::Debug::Instance().printLogAsMarker())
    {
        logBench(prob, solutionIndex, flush, rotatingBufferSize, coldIterations, hotIterations);
    }

    if(get_logger_layer_mode() & rocblaslt_layer_mode_log_profile)
    {
        logProfile(prob, flush, rotatingBufferSize, coldIterations, hotIterations);
    }

    std::shared_ptr<GemmKernel> kernel;
    auto                        status = getKernelFromAlgo(handle, prob, algo, kernel);
    if(status != rocblaslt_status_success)
        return status;

    if(get_logger_layer_mode() & rocblaslt_layer_mode_log_extended_profile)
    {
        auto kernelName = genKernelName(kernel->params);
        logExtendedProfile(prob,
                           solutionIndex,
                           kernelName,
                           flush,
                           rotatingBufferSize,
                           coldIterations,
                           hotIterations);
    }

    return kernel->run(prob);
}
