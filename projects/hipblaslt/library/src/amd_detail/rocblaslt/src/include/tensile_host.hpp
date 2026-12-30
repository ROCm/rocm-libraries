/*! \file */
/* ************************************************************************
 *
 * MIT License
 *
 * Copyright (C) 2022-2026 Advanced Micro Devices, Inc.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
 * THE SOFTWARE.
 *
 * ************************************************************************ */

/*********************************************************
 * Declaration of the rocBLAS<->Tensile interface layer. *
 *********************************************************/

#pragma once

/*****************************************************************************
 * WARNING: Tensile-specific data types, functions and macros should only be *
 * referenced from tensile_host.cpp. This header file defines the interface  *
 * that the rest of rocBLAS uses to access Tensile. If another Tensile       *
 * feature needs to be accessed, the API for accessing it should be defined  *
 * in this file, without referencing any Tensile-specific identifiers here.  *
 *****************************************************************************/

#include "handle.h"
//#include "tuple_helper.hpp"
#include "UserDrivenTuningParser.hpp"
#include "tensile_type_map.hpp"
#include "utility.hpp"
#include <Tensile/Contractions.hpp>
#include <Tensile/DataTypes.hpp>
#include <Tensile/SolutionLibrary.hpp>
#include <atomic>
#include <cstdint>

// Return the value category for a value, as a double precision value, such
// such as whether it's 0, 1, -1 or some other value. Tensile uses a double
// precision value to express the category of beta. This function is to
// convert complex or other types to a double representing the category.
template <typename T>
constexpr double value_category(const T& beta)
{
    return beta == T(0) ? 0.0 : beta == T(1) ? 1.0 : beta == T(-1) ? -1.0 : 2.0;
}

void initTensileGemmData(rocblaslt_handle       handle,
                         rocblaslt::RocGemmType gemmType,
                         hipblasOperation_t     opA,
                         hipblasOperation_t     opB,
                         hipDataType            typeA,
                         hipDataType            typeB,
                         hipDataType            typeC,
                         hipDataType            typeD,
                         rocblaslt_compute_type typeCompute,
                         size_t                 maxWorkspaceBytes,
                         std::shared_ptr<void>& gemmData);

// Acquire fresh or reset descriptor problem data. Returns the key for release, or -1
// when the thread cache has already been destroyed.
int  acquireTensileGemmData(hipDataType            dataType,
                            rocblaslt_compute_type typeCompute,
                            std::shared_ptr<void>& gemmData);
void releaseTensileGemmData(int poolKey, std::shared_ptr<void>& gemmData);

/*******************************************************************************
 * runContractionProblem() solves a RocblasltContractionProblem *
 *******************************************************************************/
rocblaslt_status runContractionProblem(rocblaslt_handle                   handle,
                                       const rocblaslt_matmul_algo*       algo,
                                       RocblasltContractionProblem const& problem,
                                       std::shared_ptr<void>              gemmData);

rocblaslt_status gemmCreate(rocblaslt_handle                   handle,
                            RocblasltContractionProblem const& problem,
                            std::shared_ptr<void>&             gemmData,
                            size_t&                            gemmCount);

rocblaslt_status groupedGemmCreate(std::vector<RocblasltContractionProblem>& probs,
                                   std::shared_ptr<void>&                    gemmData,
                                   size_t&                                   gemmCount);

template <typename Tuning>
rocblaslt_status makeArgument(rocblaslt_handle             handle,
                              const rocblaslt::RocGemmType gemmType,
                              const rocblaslt_matmul_algo& algo,
                              const Tuning*                tuning,
                              void*                        workspace,
                              size_t                       workspaceSizeInBytes,
                              bool                         useUserArgs,
                              hipStream_t                  stream,
                              std::shared_ptr<void>        gemmData);

// Run gemm only, without creating args, problems,...
rocblaslt_status runKernelFromInvocation(rocblaslt_handle       handle,
                                         rocblaslt::RocGemmType gemmType,
                                         std::shared_ptr<void>  gemmData,
                                         hipStream_t            stream,
                                         hipEvent_t             start = nullptr,
                                         hipEvent_t             stop  = nullptr);

rocblaslt_status getDeviceUserArgumentsValuesFromContractionProblem(rocblaslt_handle       handle,
                                                                    rocblaslt::RocGemmType gemmType,
                                                                    std::shared_ptr<void>  gemmData,
                                                                    void* hostDeviceUserArgs);

rocblaslt_status runKernelFromNewDeviceUserArguments(rocblaslt_handle       handle,
                                                     rocblaslt::RocGemmType gemmType,
                                                     std::shared_ptr<void>  gemmData,
                                                     void*                  deviceUserArgs,
                                                     hipStream_t            stream);

// The kernel reads the native argument block (TensileLite Common/GroupedNativeArgs.py
// NATIVE_FLAG_BIT and NATIVE_BASE) when ArgType 2 comes with this gemm-count bit, from
// this kernarg offset.
constexpr uint32_t kGroupedNativeArgsFlag   = 1u << 28;
constexpr size_t   kGroupedNativeArgsOffset = 16;

// Whether the grouped gemm's kernel declares native arguments (with universal arguments),
// with *kernels set to the number of kernels its launch runs.
bool groupedNativeArgsDeclared(rocblaslt_handle      handle,
                               std::shared_ptr<void> gemmData,
                               size_t*               kernels);

// Whether the grouped gemm's kernel reads native arguments and runs alone.
bool groupedNativeArgsSupported(rocblaslt_handle handle, std::shared_ptr<void> gemmData);

// Runs the grouped gemm from a native argument block of nativeBytes bytes (TensileLite
// Common/GroupedNativeArgs.py) instead of records.
rocblaslt_status runKernelFromGroupedNativeArgs(rocblaslt_handle      handle,
                                                std::shared_ptr<void> gemmData,
                                                const void*           native,
                                                size_t                nativeBytes,
                                                hipStream_t           stream);

rocblaslt_status runKernelFromDeviceUserArguments(rocblaslt_handle             handle,
                                                  rocblaslt::RocGemmType       gemmType,
                                                  size_t                       gemmCount,
                                                  std::shared_ptr<void>        gemmData,
                                                  const rocblaslt_matmul_algo& algo,
                                                  void*                        deviceUserArgs,
                                                  void*                        workspace,
                                                  hipStream_t                  stream);

std::string getKernelNameFromData(rocblaslt_handle             handle,
                                  const rocblaslt::RocGemmType gemmType,
                                  std::shared_ptr<void>        gemmData);

std::string getSolutionNameFromData(rocblaslt_handle             handle,
                                    const rocblaslt::RocGemmType gemmType,
                                    std::shared_ptr<void>        gemmData);

std::string getKernelNameFromAlgoIndex(rocblaslt_handle handle, const rocblaslt_matmul_algo& algo);

std::string getSolutionNameFromAlgoIndex(rocblaslt_handle             handle,
                                         const rocblaslt_matmul_algo& algo);

uint64_t getSolutionUidFromAlgoIndex(rocblaslt_handle handle, const rocblaslt_matmul_algo& algo);

// In-device MX scale layout the algo's kernel expects (0 = canonical, 1 = gfx950 host
// pre-swizzled, 2 = in-memory swizzled), or -1 if the algo is not a Tensile solution.
int getMXScaleFormatFromAlgoIndex(rocblaslt_handle handle, const rocblaslt_matmul_algo& algo);

/***********************************************************************************
 * Whether Tensile has been initialized for at least one device (used for
 *testing) *
 ***********************************************************************************/
std::atomic_bool& rocblaslt_internal_tensile_is_initialized();

#ifdef HIPBLASLT_ENABLE_LOCAL_KERNELS
/***********************************************************************************
 * Local kernel library. See hipblaslt-local-kernel.h for the public contract.
 ***********************************************************************************/
rocblaslt_status rocblaslt_local_kernel_register(rocblaslt_handle  handle,
                                                 const char*       libraryPath,
                                                 const char*       codeObjectPath,
                                                 std::vector<int>& kernelIndices);

rocblaslt_status rocblaslt_local_kernel_set_exact_match(
    rocblaslt_handle handle, int kernelIndex, size_t m, size_t n, size_t batch, size_t k);

rocblaslt_status rocblaslt_local_kernel_refresh(rocblaslt_handle handle, size_t* registered);

rocblaslt_status
    rocblaslt_local_kernel_counts(rocblaslt_handle handle, size_t* registered, size_t* selectable);

bool rocblaslt_is_local_kernel_index(int index);
#endif

/**********************************************
 * Whether to suppress Tensile error messages *
 **********************************************/
inline bool& rocblaslt_suppress_tensile_error_messages()
{
    thread_local bool t_suppress = false;
    return t_suppress;
}

// searchType selects how the solution library filters rows. Callers that have
// already collected the GridBased and Prediction candidates pass
// GEMM_TYPE_ONLY_NO_RANKING so those rows are not searched again.
// The value applies only to this call.
rocblaslt_status getAllSolutions(RocblasltContractionProblem&                    prob,
                                 rocblaslt_handle                                handle,
                                 std::vector<rocblaslt_matmul_heuristic_result>& heuristicResults,
                                 size_t                                          maxWorkSpaceBytes,
                                 TensileLite::SolutionLibrarySearchType          searchType
                                 = TensileLite::SolutionLibrarySearchType::GEMM_TYPE_ONLY);

rocblaslt_status getAllSolutions(std::vector<RocblasltContractionProblem>&       probs,
                                 rocblaslt_handle                                handle,
                                 std::vector<rocblaslt_matmul_heuristic_result>& heuristicResults,
                                 size_t                                          maxWorkSpaceBytes,
                                 TensileLite::SolutionLibrarySearchType          searchType
                                 = TensileLite::SolutionLibrarySearchType::GEMM_TYPE_ONLY);

rocblaslt_status getAllSolutions(std::shared_ptr<void>                           gemmData,
                                 rocblaslt_handle                                handle,
                                 rocblaslt::RocGemmType                          gemmType,
                                 std::vector<rocblaslt_matmul_heuristic_result>& heuristicResults,
                                 size_t                                          maxWorkSpaceBytes,
                                 TensileLite::SolutionLibrarySearchType          searchType
                                 = TensileLite::SolutionLibrarySearchType::GEMM_TYPE_ONLY);

rocblaslt_status
    getSolutionsFromIndex(rocblaslt_handle                                handle,
                          std::vector<int>&                               solutionIndex,
                          std::vector<rocblaslt_matmul_heuristic_result>& heuristicResults,
                          size_t                                          maxWorkSpaceBytes);

/**
 * Resolve each SolutionUID through the installed library's UID map and append
 * one heuristic result per UID found. Results for the UIDs found are appended even
 * when others are unknown. Returns rocblaslt_status_invalid_value when any UID is
 * neither in the map nor kept by a registered local kernel, including zero;
 * rocblaslt_status_not_supported when no map is loaded; and
 * rocblaslt_status_arch_mismatch for a device of another architecture. JIT
 * kernels are never returned.
 */
rocblaslt_status
    getSolutionsFromUid(rocblaslt_handle                                handle,
                        const std::vector<uint64_t>&                    solutionUid,
                        std::vector<rocblaslt_matmul_heuristic_result>& heuristicResults,
                        size_t                                          maxWorkSpaceBytes);

rocblaslt_status isSolutionSupported(rocblaslt_handle             handle,
                                     RocblasltContractionProblem& prob,
                                     std::shared_ptr<void>        gemmData,
                                     rocblaslt_matmul_algo*       algo,
                                     size_t*                      workspaceSizeInBytes);

/**
 * isSolutionSupported without leaving gemmData's Tensile problem modified. A
 * cache probe may test a math mode or algorithm other than the one the call
 * goes on to launch.
 */
rocblaslt_status isSolutionSupportedNoMutation(rocblaslt_handle                   handle,
                                               const RocblasltContractionProblem& prob,
                                               std::shared_ptr<void>              gemmData,
                                               rocblaslt_matmul_algo*             algo,
                                               size_t* workspaceSizeInBytes);

/**
 * isSolutionSupported, leaving gemmData's Tensile problem as
 * updateTensileProblem(prob) makes it rather than as the check leaves it. It
 * copies no problem, as isSolutionSupportedNoMutation does at an allocation per
 * tensor, so it suits a caller that goes on to launch prob, as cache replay
 * does.
 */
rocblaslt_status isSolutionSupportedInPlace(rocblaslt_handle                   handle,
                                            const RocblasltContractionProblem& prob,
                                            std::shared_ptr<void>              gemmData,
                                            rocblaslt_matmul_algo*             algo,
                                            size_t* workspaceSizeInBytes);

template <typename Tuning>
rocblaslt_status isSolutionSupported(rocblaslt_handle              handle,
                                     const rocblaslt::RocGemmType& gemmType,
                                     std::shared_ptr<void>         gemmData,
                                     rocblaslt_matmul_algo&        algo,
                                     const Tuning*                 tuning,
                                     size_t&                       workspaceSizeInBytes);

std::vector<std::shared_ptr<TensileLite::ContractionSolution>>
    getBestRawSolutions(RocblasltContractionProblem const& prob,
                        rocblaslt_handle                   handle,
                        std::shared_ptr<void>              gemmData,
                        int                                requestedAlgoCount,
                        size_t                             maxWorkSpaceBytes);

namespace TensileLite
{
    class ProblemOverride;
    struct TunedEntry;
}

/**
 * How the caller uses the answer. Online tuning serves and explores only
 * PerDispatch lookups (hipblasLtMatmul with algo == nullptr); a Heuristic
 * lookup's caller keeps the algo, so it never reaches the tuner.
 */
enum class SolutionLookup
{
    PerDispatch,
    Heuristic,
};

/*******************************************************************************
 * getBestSolutions() calls finTopSolutions from Tensile and converts to       *
 * rocblaslt_matmul_heuristic_result. With online tuning on, a PerDispatch     *
 * lookup with tuningKey, prob's tuning-cache key, may be served a measured    *
 * winner or explore; tuningKey is null if the caller has not built it.        *
 *******************************************************************************/
// In both getBestSolutions overloads, layoutRuledOut, if given, is set when no
// solution is returned and the MX scale layout rule refused a candidate, or the
// scale modes accept no layout.
rocblaslt_status getBestSolutions(RocblasltContractionProblem const&  prob,
                                  rocblaslt_handle                    handle,
                                  std::shared_ptr<void>               gemmData,
                                  int                                 requestedAlgoCount,
                                  rocblaslt_matmul_heuristic_result   heuristicResultsArray[],
                                  int*                                returnAlgoCount,
                                  size_t                              maxWorkSpaceBytes,
                                  SolutionLookup                      lookup,
                                  const TensileLite::ProblemOverride* tuningKey,
                                  bool*                               layoutRuledOut = nullptr);

rocblaslt_status getBestSolutions(rocblaslt_handle       handle,
                                  rocblaslt::RocGemmType gemmType,
                                  std::shared_ptr<void>  gemmData,
                                  const size_t           workspaceBytes,
                                  const int              requestedAlgoCount,
                                  std::vector<rocblaslt_matmul_heuristic_result>& heuristicResults,
                                  bool* layoutRuledOut = nullptr);

// Whether this problem is served by rocRoller. Declared here so callers do not
// put the declaration inside an extern "C" block.
bool useRocRoller(rocblaslt_handle handle, const RocblasltContractionProblem& prob);

rocblaslt_status validateFp8InputEncoding(rocblaslt_handle                   handle,
                                          const RocblasltContractionProblem& prob);

#ifndef HIPBLASLT_USE_ROCROLLER
// Object-API counterpart: the gemm object was created from a problem useRocRoller
// would route. False when gemmData holds no such problem.
bool rocblaslt_routed_to_rocroller(rocblaslt_handle handle, const std::shared_ptr<void>& gemmData);
#endif

/**
 * Tops heuristicResultsArray up to requestedAlgoCount from the size-independent
 * libraries, as hipblasLtMatmulAlgoGetHeuristic does when the ranked libraries
 * return fewer: in their order, skipping indexes the array already holds and
 * algorithms prob does not support. Returns whether those libraries could be read.
 */
bool topUpWithSizeIndependentSolutions(rocblaslt_handle                  handle,
                                       RocblasltContractionProblem&      prob,
                                       std::shared_ptr<void>             gemmData,
                                       rocblaslt_matmul_heuristic_result heuristicResultsArray[],
                                       int*                              returnAlgoCount,
                                       int                               requestedAlgoCount,
                                       size_t                            maxWorkSpaceBytes);

TensileLite::ProblemOverride
    RocblasltContractionProblem2ProblemOverride(const RocblasltContractionProblem&);

TensileLite::ProblemOverride TensileDataGemm2ProblemOverride(std::shared_ptr<void>);

/**
 * Whether one row still names the kernel its index resolves to and supports
 * this problem within the workspace, the checks replay makes. Leaves gemmData's
 * problem as updateTensileProblem makes it from problem.
 */
bool tuning_cache_entry_is_usable(rocblaslt_handle                    handle,
                                  const TensileLite::ProblemOverride& key,
                                  const TensileLite::TunedEntry&      entry,
                                  const RocblasltContractionProblem&  problem,
                                  std::shared_ptr<void>               gemmData,
                                  size_t                              max_workspace_bytes);

/**
 * The solution index of the first entry for this key that still resolves to its
 * recorded kernel and supports this problem, or -1 when there is none.
 *
 * Which entries still resolve to their recorded kernels is worked out once per
 * key and kept until the loaded entries change; support depends on the call and
 * is checked every time, leaving gemmData's problem as updateTensileProblem
 * makes it from problem.
 *
 * A pure probe: the caller counts the lookup, because only it knows whether the
 * probe decided which kernel the call launches.
 */
int tuning_cache_find_valid_entry(rocblaslt_handle                    handle,
                                  const TensileLite::ProblemOverride& key,
                                  const RocblasltContractionProblem&  problem,
                                  std::shared_ptr<void>               gemmData,
                                  size_t                              max_workspace_bytes);

/**
 * Cache replay for a matmul that passed no algo: tuning_cache_find_valid_entry
 * within the problem's workspace, filling *algo to launch the entry it finds.
 * Counts the lookup, except a miss when countMiss is false: a call that can go
 * on to tune is counted by what it finds once it can.
 */
int tuning_cache_replay(rocblaslt_handle                    handle,
                        const TensileLite::ProblemOverride& key,
                        const RocblasltContractionProblem&  problem,
                        std::shared_ptr<void>               gemmData,
                        rocblaslt_matmul_algo*              algo,
                        bool                                countMiss);

/**
 * Drop the edit approved for gemmData. Kernels already solved with the edit
 * run with it until the next initialize.
 */
void clearGemmTuningOverlay(const std::shared_ptr<void>& gemmData);

/**
 * Approve the edit of a replayed cache entry for gemmData, its problem and the
 * entry's solution. The approval requires that selected is that solution and
 * has the UID and workspace the entry records, that the problem has the scalars
 * and aliasing the edit was measured with, and that the kernel supports the
 * edit within the algo's workspace limit. selected then stores the solution's
 * UID and a workspace size that serves the launch with and without the edit.
 * Otherwise selected is unchanged.
 *
 * A later initialize on gemmData without an explicit tuning launches with the
 * edit when it has the same problem, an algo that names that solution and
 * stores its UID, and at least that workspace. The call that returned the algo
 * does not matter.
 */
void setGemmTuningOverlay(rocblaslt_handle                   handle,
                          const std::shared_ptr<void>&       gemmData,
                          const TensileLite::TunedEntry&     entry,
                          rocblaslt_matmul_heuristic_result& selected);

/**
 * The solution index this thread last launched through runContractionProblem,
 * or -1, clearing it.
 */
int tuningLastLaunchedIndexForTest();

/**
 * The SolutionUID stored in the algo this thread last re-selected for an
 * adaptive launch hint, clearing it.
 *
 * Args:
 *     None.
 *
 * Returns:
 *     uint64_t. The stored UID, or 0 when nothing was re-selected since the
 *     last call or the re-selected algo stores none.
 *
 * Raises:
 *     None.
 */
uint64_t adaptiveLastReselectedUidForTest();

/**
 * Make later tuning attempts go wrong at one stage: 1 fails setup, 2 fails
 * enumeration, 3 throws after the first measured candidate, 4 stops the search
 * after the first measured candidate the way an expiring budget does, 5 makes
 * a configured budget read as already spent, 6 makes the device refuse the
 * scratch allocation, 7 fails seeding the rotation blocks, 8 fails timing the
 * instruction cache flush; 0 restores normal behaviour.
 */
void tuningInjectFailureForTest(int stage);

/** The span tuning gives a tensor it copies or writes, as its scratch plan sizes it. */
size_t tuningTensorSpanForTest(size_t elementSize,
                               size_t rows,
                               size_t cols,
                               size_t colStride,
                               size_t batchCount,
                               size_t batchStride,
                               bool*  expanded);

/**
 * The scratch tuning would lay out for prob, given the rotating budget and cap,
 * as values in the order hipblaslt_tuning_scratch_plan_for_test documents.
 * Returns how many there are.
 */
size_t tuningScratchPlanForTest(const RocblasltContractionProblem& prob,
                                size_t                             rotatingBytes,
                                size_t                             cap,
                                int32_t                            coldIters,
                                int32_t                            hotIters,
                                uint64_t*                          values,
                                size_t                             count);

/**
 * The indexes tune mode would measure for prob, in order and before the
 * baseline is moved to the front; the first count go to indexes. Returns how
 * many there are, 0 when they cannot be enumerated.
 */
size_t tuningCandidatesForTest(const RocblasltContractionProblem& prob,
                               rocblaslt_handle                   handle,
                               std::shared_ptr<void>              gemmData,
                               int*                               indexes,
                               size_t                             count);

// Memoised adaptive re-selections held by a TensileDataGemm.
size_t adaptiveReselectionCount(std::shared_ptr<void> gemmData);

TensileLite::ContractionProblemGemm* ExtractProblemGemm(std::shared_ptr<void>);

// Apply a C++ instance or preference scheduling mode to every contraction problem.
// A negative mode leaves the existing problem setting unchanged.
void applyStreamKTileSchedulingMode(std::shared_ptr<void>  gemmData,
                                rocblaslt::RocGemmType gemmType,
                                int32_t                mode);

// Likewise for the uniform-summation-order request. ORs into any value
// already on the problem so a default-false preference cannot clear a
// desc- or handle-level enable.
void applyUniformSummationOrder(std::shared_ptr<void>  gemmData,
                                rocblaslt::RocGemmType gemmType,
                                int32_t                value);

// MX scale tensor padding on the current device. When true (gfx950) the K blocks are
// padded to a multiple of 8 and the free dimension to a multiple of 32; otherwise only the
// K blocks are padded, to a multiple of 128 / block size.
bool mxScaleTensorPadsFreeDim();
