// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <algorithm>
#include <cstdlib>
#include <hip/hip_runtime.h>
#include <hipblaslt/hipblaslt-ext.hpp>
#include <iostream>
#include <string>

#include "helper.h"

/**
 * Format a SolutionUID the way hipBLASLt logs and tuning files write it.
 *
 * @param solutionUid Unsigned 64-bit SolutionUID.
 * @return "0u" followed by unpadded base62 digits; "0u0" for no UID.
 * @throws Nothing.
 */
static std::string formatSolutionUid(uint64_t solutionUid)
{
    static constexpr char alphabet[]
        = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";
    if(solutionUid == 0)
        return "0u0";

    std::string payload;
    while(solutionUid != 0)
    {
        payload.push_back(alphabet[solutionUid % 62]);
        solutionUid /= 62;
    }
    std::reverse(payload.begin(), payload.end());
    return "0u" + payload;
}

/**
 * Save the SolutionUID of the heuristic's solution, look it up again with
 * getAlgosFromUid, and run the GEMM with the algo found.
 *
 * @return false when no solution is found or the saved UID is not found;
 *         true otherwise, including when the heuristic's solution has no UID.
 * @throws Nothing; a failed HIP or hipBLASLt call in CHECK_* exits the program.
 */
bool simpleGemmGetAlgoByUidExt(hipblasLtHandle_t  handle,
                               hipblasOperation_t trans_a,
                               hipblasOperation_t trans_b,
                               int64_t            m,
                               int64_t            n,
                               int64_t            k,
                               int64_t            batch_count,
                               float&             alpha,
                               float&             beta,
                               void*              d_a,
                               void*              d_b,
                               void*              d_c,
                               void*              d_d,
                               void*              d_workspace,
                               int64_t            max_workspace_size,
                               hipStream_t        stream);

int main()
{
    /** This is an example using hipblaslt extension API.
     *  This is a NN example with
     *  a = (m, k). lda = m
     *  b = (k, n). ldb = k
     *  c = d = (m, n). ldc = ldd = m
     */
    Runner<hipblasLtHalf, hipblasLtHalf, hipblasLtHalf, float, float> runner(
        1024, 512, 1024, 1, 1.f, 1.f, 32 * 1024 * 1024);

    bool ok = false;
    runner.run([&runner, &ok] {
        ok = simpleGemmGetAlgoByUidExt(runner.handle,
                                       HIPBLAS_OP_N,
                                       HIPBLAS_OP_N,
                                       runner.m,
                                       runner.n,
                                       runner.k,
                                       runner.batch_count,
                                       runner.alpha,
                                       runner.beta,
                                       runner.d_a,
                                       runner.d_b,
                                       runner.d_c,
                                       runner.d_d,
                                       runner.d_workspace,
                                       runner.max_workspace_size,
                                       runner.stream);
    });

    return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}

bool simpleGemmGetAlgoByUidExt(hipblasLtHandle_t  handle,
                               hipblasOperation_t trans_a,
                               hipblasOperation_t trans_b,
                               int64_t            m,
                               int64_t            n,
                               int64_t            k,
                               int64_t            batch_count,
                               float&             alpha,
                               float&             beta,
                               void*              d_a,
                               void*              d_b,
                               void*              d_c,
                               void*              d_d,
                               void*              d_workspace,
                               int64_t            max_workspace_size,
                               hipStream_t        stream)
{
    hipblaslt_ext::GemmPreference gemmPref;
    gemmPref.setMaxWorkspaceBytes(max_workspace_size);
    hipblaslt_ext::Gemm gemm(
        handle, trans_a, trans_b, HIP_R_16F, HIP_R_16F, HIP_R_16F, HIP_R_16F, HIPBLAS_COMPUTE_32F);

    hipblaslt_ext::GemmEpilogue
        epilogue; // No action needed, default is HIPBLASLT_EPILOGUE_DEFAULT. (Gemm only)
    hipblaslt_ext::GemmInputs inputs;
    inputs.setA(d_a);
    inputs.setB(d_b);
    inputs.setC(d_c);
    inputs.setD(d_d);
    inputs.setAlpha(&alpha);
    inputs.setBeta(&beta);
    gemm.setProblem(m, n, k, batch_count, epilogue, inputs);

    std::vector<hipblasLtMatmulHeuristicResult_t> heuristicResult;
    gemm.algoGetHeuristic(1, gemmPref, heuristicResult);
    if(heuristicResult.empty())
    {
        std::cerr << "No valid solution found!" << std::endl;
        return false;
    }

    // Save the UID, not the index: a UID names the same solution in every build
    // whose logic YAML records it, while an index can move when the library is rebuilt.
    const uint64_t savedUid = hipblaslt_ext::getUidFromAlgo(handle, heuristicResult[0].algo);
    if(savedUid == 0)
    {
        std::cout << "The heuristic solution has no UID; save its index instead." << std::endl;
        return true;
    }
    std::cout << "Saved solution UID: " << formatSolutionUid(savedUid) << std::endl;

    // Later, possibly with another build of the library, look the saved UID up.
    // The lookup needs the library's SolutionUID map. A build with
    // HIPBLASLT_ENABLE_LAZY_LOAD=OFF has none: its algos still report their UID,
    // but getAlgosFromUid returns HIPBLAS_STATUS_NOT_SUPPORTED.
    // isAlgoSupported is not necessary if the user is sure that the algo supports the problem.
    std::vector<uint64_t>                         algoUid{savedUid};
    std::vector<hipblasLtMatmulHeuristicResult_t> testResults;
    const hipblasStatus_t lookup = hipblaslt_ext::getAlgosFromUid(handle, algoUid, testResults);
    if(lookup == HIPBLAS_STATUS_NOT_SUPPORTED)
    {
        std::cout << "This build has no SolutionUID map; save the index instead." << std::endl;
        return true;
    }
    if(lookup != HIPBLAS_STATUS_SUCCESS)
    {
        std::cerr << "Solution UID was not found." << std::endl;
        return false;
    }

    heuristicResult.clear();
    for(size_t i = 0; i < testResults.size(); i++)
    {
        size_t workspaceSizeInBytes = 0;
        size_t workspace_size       = 0;
        if(gemm.isAlgoSupported(testResults[i].algo, workspaceSizeInBytes)
           == HIPBLAS_STATUS_SUCCESS)
        {
            if(workspaceSizeInBytes <= max_workspace_size)
            {
                workspace_size = max(workspace_size, workspaceSizeInBytes);
                std::cout << "Algo UID found: "
                          << formatSolutionUid(
                                 hipblaslt_ext::getUidFromAlgo(handle, testResults[i].algo))
                          << ", index in this build: "
                          << hipblaslt_ext::getIndexFromAlgo(testResults[i].algo) << std::endl;
                heuristicResult.push_back(testResults[i]);
                break;
            }
        }
    }

    if(heuristicResult.empty())
    {
        std::cerr << "No valid solution found!" << std::endl;
        return false;
    }

    // In this sample, the workspace is already allocated with max_workspace_size
    // If not, allocate d_workspace here
    // Then initialize gemm with calculated d_workspace and workspace_size
    // CHECK_HIP_ERRORhipMalloc(&d_workspace, workspace_size));

    // Make sure to initialize every time when algo changes
    gemm.setMaxWorkspaceBytes(max_workspace_size);
    CHECK_HIPBLASLT_ERROR(gemm.initialize(heuristicResult[0].algo, d_workspace));
    CHECK_HIPBLASLT_ERROR(gemm.run(stream));
    return true;
}
