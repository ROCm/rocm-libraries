// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include "handle.h"

inline rocblaslt_status validate_a2a_gemm(const _rocblaslt_handle*           handle,
                                          const RocblasltContractionProblem& problem,
                                          const RocblasltFusionInfo&         info)
{
    const int64_t world = handle->device_comm_world;
    if(info.a2aPeerBPtrs == nullptr || info.a2aPeerBCount != (size_t)world
       || info.a2aStagingBuffer == nullptr || (info.a2aStagingKeep && world < 2))
        return rocblaslt_status_invalid_value;

    const int64_t k = problem.k;
    if(info.a2aExtent != 0 && info.a2aExtent != k)
        return rocblaslt_status_invalid_value;
    if(k <= 0 || k % world != 0)
        return rocblaslt_status_invalid_value;
    if(problem.trans_b != HIPBLAS_OP_N || problem.swizzleB || problem.b_type != HIP_R_16BF
       || problem.col_stride_b != (size_t)k)
        return rocblaslt_status_invalid_value;

    // A gathered row is one copy, with a 14-bit width field in 16-byte units;
    // a rank's part of a row is a multiple of 128 bytes.
    const int64_t rowBytes = (k / world) * (int64_t)sizeof(hip_bfloat16);
    if(rowBytes / 16 > (int64_t{1} << 14) || rowBytes % 128 != 0)
        return rocblaslt_status_invalid_value;

    return rocblaslt_status_success;
}

// Everything about a fused A2A request that is checkable before the heuristic runs.
inline rocblaslt_status validate_fused_a2a(const _rocblaslt_handle*           handle,
                                           const RocblasltContractionProblem& problem)
{
    RocblasltFusionInfo info;
    const bool          fused = rocblaslt_resolve_fused_a2a(problem, info);
    if(info.misattached)
        return rocblaslt_status_invalid_value;
    if(!fused)
        return rocblaslt_status_success;

    if(handle == nullptr || handle->device_comm_world == 0)
        return rocblaslt_status_invalid_value;
    if(problem.epilogue != ROCBLASLT_EPILOGUE_DEFAULT)
        return rocblaslt_status_invalid_value;
    if(problem.batch_count != 1)
        return rocblaslt_status_invalid_value;
    if(info.commChannel >= handle->device_comm_channels)
        return rocblaslt_status_invalid_value;

    if(info.mode == RocblasltFusionInfo::Mode::A2AGemm)
        return validate_a2a_gemm(handle, problem, info);

    if(info.a2aExtent > int64_t(problem.m)
       || info.a2aExtent % int64_t(handle->device_comm_world) != 0)
        return rocblaslt_status_invalid_value;
    if(info.a2aRecvPtrs == nullptr)
        return rocblaslt_status_invalid_value;
    return rocblaslt_status_success;
}

inline bool fused_a2a_lacks_sdma_queues(const RocblasltContractionProblem& problem)
{
    RocblasltFusionInfo info;
    return rocblaslt_resolve_fused_a2a(problem, info) && info.a2aSdmaQueues == nullptr;
}

inline bool fused_a2a_channel_has_pending_wait(const _rocblaslt_handle*           handle,
                                               const RocblasltContractionProblem& problem)
{
    RocblasltFusionInfo info;
    return rocblaslt_resolve_fused_a2a(problem, info)
           && handle->pending_comm_wait[info.commChannel].has_value();
}
