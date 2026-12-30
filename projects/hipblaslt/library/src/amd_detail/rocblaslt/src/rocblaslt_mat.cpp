/* ************************************************************************
 *
 * MIT License
 *
 * Copyright (C) 2022-2025 Advanced Micro Devices, Inc.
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

#include "check_numerics_matrix.hpp"
#include "alpha_mode_logging.hpp"
#include "check_synchronizer.hpp"
#include "definitions.h"
#include "emulation.hpp"
#include "handle.h"
#include "rocblaslt_algo_fields.hpp"
#include "rocblaslt_fused_a2a_validate.hpp"
#include "rocblaslt_mat_utils.hpp"
#include "tensile_host.hpp"
#include <algorithm>
#include <array>
#include <optional>

#include <hip/hip_runtime_api.h>

extern "C" {

/********************************************************************************
 * \brief
 *******************************************************************************/

rocblaslt_status rocblaslt_matmul_impl(const rocblaslt_handle       handle,
                                       const rocblaslt_matmul_desc  matmul_descr,
                                       const void*                  A,
                                       const void*                  B,
                                       const void*                  C,
                                       void*                        D,
                                       rocblaslt_matrix_layout      matA,
                                       rocblaslt_matrix_layout      matB,
                                       rocblaslt_matrix_layout      matC,
                                       rocblaslt_matrix_layout      matD,
                                       const void*                  alpha,
                                       const void*                  beta,
                                       const rocblaslt_matmul_algo* algo,
                                       void*                        workspace,
                                       size_t                       workspaceSizeInBytes,
                                       hipStream_t                  stream)
{
    int64_t m, n, k, lda, ldb, ldc, ldd, lde;
    int64_t batch_stride_a, batch_stride_b, batch_stride_c, batch_stride_d, batch_stride_e;
    int64_t batch_offset_a, batch_offset_b, batch_offset_c, batch_offset_d;

    hipDataType            bias_type;
    hipDataType            aux_type;
    hipDataType            type_a, type_b, type_c, type_d;
    rocblaslt_compute_type compute_type;
    void *                 bias = nullptr, *scaleAlphaVec = nullptr, *E = nullptr;
    bool                   gradient = false;
    bool swizzleA = matA->order != HIPBLASLT_ORDER_COL && matA->order != HIPBLASLT_ORDER_ROW;
    bool swizzleB = matB->order != HIPBLASLT_ORDER_COL && matB->order != HIPBLASLT_ORDER_ROW;
    // no need to do batched swizzle stride check here, it was done in set-problem stage

    rocblaslt_status isValid = rocblaslt_matmul_valid_args(matmul_descr,
                                                           A,
                                                           B,
                                                           C,
                                                           D,
                                                           matA,
                                                           matB,
                                                           matC,
                                                           matD,
                                                           alpha,
                                                           beta,
                                                           m,
                                                           n,
                                                           k,
                                                           type_a,
                                                           lda,
                                                           batch_stride_a,
                                                           batch_offset_a,
                                                           type_b,
                                                           ldb,
                                                           batch_stride_b,
                                                           batch_offset_b,
                                                           type_c,
                                                           ldc,
                                                           batch_stride_c,
                                                           batch_offset_c,
                                                           type_d,
                                                           ldd,
                                                           batch_stride_d,
                                                           batch_offset_d,
                                                           lde,
                                                           batch_stride_e,
                                                           bias,
                                                           bias_type,
                                                           scaleAlphaVec,
                                                           E,
                                                           aux_type,
                                                           gradient,
                                                           compute_type,
                                                           swizzleA,
                                                           swizzleB);
    if(isValid != rocblaslt_status_continue)
        return isValid;

    // Internal assign
    hipblasOperation_t opA           = matmul_descr->op_A;
    hipblasOperation_t opB           = matmul_descr->op_B;
    int                num_batches_a = matA->batch_count;
    hipblasLtBatchMode_t batch_mode  = matA->batch_mode;
    rocblaslt_epilogue epilogue      = matmul_descr->epilogue;
    void*              scaleA        = matmul_descr->scaleA;
    void*              scaleB        = matmul_descr->scaleB;
    void*              scaleC        = matmul_descr->scaleC;
    void*              scaleD        = matmul_descr->scaleD;
    void*              scaleE        = matmul_descr->scaleE;
    void*              amaxD         = matmul_descr->amaxD;
    hipDataType        scale_type    = matmul_descr->scale_type;

    // -----------------------------------------------------------------------
    // Emulation intercept via Ozaki Scheme II (fixed-point emulation)
    //
    // Conditions for emulation:
    //   • Compute type is HIPBLAS_COMPUTE_{64F,32F}_EMULATED_FIXEDPOINT, or
    //     plain 64F/32F with HIPBLAS_EMULATE_{DOUBLE,SINGLE}_PRECISION=1
    //   • A, B, C and D are all of the emulated real type (FP64 / FP32); the
    //     plain 64F/32F compute types are also used for complex and
    //     mixed-precision (FP16 / BF16) GEMMs, which are never emulated
    //   • Non-empty product (m, n, k > 0)
    //   • Non-batched, strided layout (batch_count == 1, batch_mode == STRIDED)
    //   • Plain GEMM epilogue (no activation, no bias, no auxiliary outputs)
    //   • alpha/beta are host (non-device-pointer) scalars
    //   • alpha != 0 (BLAS leaves A and B unreferenced when alpha == 0, so
    //     callers may pass null A/B; the native path computes beta * C)
    //   • Arithmetic intensity exceeds the threshold (compute-bound region),
    //     unless the EAGER strategy is selected
    // Invalid emulation environment variables are ignored.
    //
    // On success the emulated result is returned directly; the native path
    // is used as fall-back when emulation returns non-success.
    // -----------------------------------------------------------------------
    if(bias          == nullptr
       && scaleAlphaVec == nullptr
       && E             == nullptr
       && !matmul_descr->pointermode
       && epilogue      == ROCBLASLT_EPILOGUE_DEFAULT
       && batch_mode    == HIPBLASLT_BATCH_MODE_STRIDED)
    {
        FixedPointEmulationSettings emulDecision
            = fixedPointEmulationDecision(handle,
                                          matmul_descr,
                                          compute_type,
                                          type_a,
                                          type_b,
                                          type_c,
                                          type_d,
                                          m,
                                          n,
                                          k,
                                          num_batches_a,
                                          workspaceSizeInBytes);
        if(emulDecision.status != rocblaslt_status_success)
            return emulDecision.status;
        // BLAS leaves A and B unreferenced when alpha == 0, so callers may pass
        // null pointers; the native path computes beta * C without reading them.
        // alpha is a host pointer (!pointermode above). Once the decision
        // applies, A, B, C and D are all FP64 or all FP32 and the emulated GEMM
        // reads *alpha as that type, so read it the same way here: the scale
        // type can be narrower (a 64F compute type with a 32F scale type passes
        // a double alpha, whose low 4 bytes are zero for 1.0).
        if(emulDecision.apply
           && !hostScalarIsZero(fixedPointEmulatedComputeDataType(compute_type), alpha))
        {
            /* Fill in the caller workspace pointer; all other fields are
             * already resolved by fixedPointEmulationDecision(). */
            emulDecision.workspace = workspace;

            /* Dispatch on the emulated data type implied by the compute type. */
            rocblaslt_status emulSt;
            if(fixedPointEmulatedComputeDataType(compute_type) == HIP_R_32F)
            {
                emulSt = fp32EmulatedGemm(handle, opA, opB, m, n, k,
                                          static_cast<const float*>(alpha),
                                          static_cast<const float*>(A), lda,
                                          static_cast<const float*>(B), ldb,
                                          static_cast<const float*>(beta),
                                          static_cast<const float*>(C), ldc,
                                          static_cast<float*>(D), ldd,
                                          stream, emulDecision);
            }
            else /* HIP_R_64F */
            {
                emulSt = fp64EmulatedGemm(handle, opA, opB, m, n, k,
                                          static_cast<const double*>(alpha),
                                          static_cast<const double*>(A), lda,
                                          static_cast<const double*>(B), ldb,
                                          static_cast<const double*>(beta),
                                          static_cast<const double*>(C), ldc,
                                          static_cast<double*>(D), ldd,
                                          stream, emulDecision);
            }
            if(emulSt == rocblaslt_status_success)
                return rocblaslt_status_success;
            /* Non-success: fall through to native DGEMM.
             * Emit a rate-limited warning so the caller knows emulation was skipped
             * and the reason why.  Rate cap: ≤5 messages per process lifetime.   */
            {
                static std::atomic<unsigned> fallback_warns{0u};
                if(fallback_warns.fetch_add(1u, std::memory_order_relaxed) < 5u) {
                    const char* reason =
                        (emulSt == rocblaslt_status_memory_error)  ?
                            "workspace absent or too small (see stderr for details)" :
                        (emulSt == rocblaslt_status_invalid_value)  ?
                            "NaN/Inf detected in inputs or ADP precision overflow" :
                            "INT8 GEMM failed (hipblasLtMatmul returned error)";
                    std::fprintf(stderr,
                        "[hipBLASLt emulation] INFO: falling back to native GEMM "
                        "(m=%lld, n=%lld, k=%lld, reason: %s).\n",
                        (long long)m, (long long)n, (long long)k, reason);
                }
            }
        }
    }


    // Native (Tensile) path from here on: a fixed-point emulated compute type
    // that was not emulated (or fell back) runs as plain FP64 / FP32.
    compute_type = fixedPointEmulationNativeComputeType(compute_type);

    // Others
    // Use strided_batch=true for kernel selection (StridedBatched=true kernels with SupportUserArgs)
    // The actual batch mode is tracked via problem.batchMode() for argument passing
    bool strided_batch = true;
    bool grouped_gemm  = false;

    auto& gemmData = matmul_descr->m_data;

    int8_t alpha_1[16] = {0}; // use dScaleAlphaVec instead, original alpha => 1.0
    if(scaleAlphaVec)
        setTo1(compute_type, alpha_1, &alpha);

    // FIXME: Is this still needed?
    // // check alignment of pointers before casting
    // if(!isAligned(a, sizeof(TiA)) || !isAligned(b, sizeof(TiB)) || !isAligned(c, sizeof(To))
    //    || !isAligned(d, sizeof(To)))
    // {
    //     std::cerr << "memmory is not aligned" << std::endl;
    //     return rocblaslt_status_invalid_size;
    // }

    /* Clamp the workspace size for tensilelite kernels, which use 32-bit byte
     * offsets and cannot address beyond 4 GiB.  The emulation path (above) uses
     * standard 64-bit pointers and must not be constrained by this limit. */
    const size_t native_workspace_bytes
        = clampWorkspaceSize(__func__, workspaceSizeInBytes);
    size_t clamped_ws = native_workspace_bytes;
    if(algo)
    {
        clamped_ws = std::min<size_t>(native_workspace_bytes, rocblaslt::algo::maxWorkspaceBytes(*algo));
    }

    RocblasltContractionProblem problem{opA,
                                        opB,
                                        m,
                                        n,
                                        k,
                                        alpha,
                                        type_a,
                                        A,
                                        nullptr,
                                        lda,
                                        batch_stride_a,
                                        batch_offset_a,
                                        type_b,
                                        B,
                                        nullptr,
                                        ldb,
                                        batch_stride_b,
                                        batch_offset_b,
                                        beta,
                                        type_c,
                                        C,
                                        nullptr,
                                        ldc,
                                        batch_stride_c,
                                        batch_offset_c,
                                        type_d,
                                        D,
                                        nullptr,
                                        ldd,
                                        batch_stride_d,
                                        batch_offset_d,
                                        E,
                                        nullptr,
                                        lde,
                                        batch_stride_e,
                                        num_batches_a,
                                        strided_batch,
                                        grouped_gemm,
                                        gradient,
                                        compute_type,
                                        matmul_descr->scale_type,
                                        bias,
                                        scaleA,
                                        scaleB,
                                        scaleC,
                                        scaleD,
                                        scaleE,
                                        scaleAlphaVec,
                                        matmul_descr->scaleAType,
                                        matmul_descr->scaleBType,
                                        bias_type,
                                        aux_type,
                                        epilogue,
                                        amaxD,
                                        workspace,
                                        clamped_ws,
                                        matmul_descr->act0,
                                        matmul_descr->act1,
                                        stream,
                                        handle->Synchronizer.get(),
                                        swizzleA,
                                        swizzleB,
                                        batch_mode,
                                        matmul_descr->bias_stride,
                                        matmul_descr->streamk_tile_scheduling_ext,
                                        effective_sm_count_target(handle, matmul_descr, nullptr),
                                        effective_uniform_summation_order(handle, matmul_descr)};
    problem.int4EncodingA = matmul_descr->int4_encoding_a_ext;
    problem.deviceScalarAlpha = isDeviceScalarAlphaPointerMode(matmul_descr->pointermode);

    problem.fused_epilogue      = matmul_descr->fused_epilogue;
    problem.fused_prologue      = matmul_descr->fused_prologue;
    problem.fused_a2a_world     = handle->device_comm_world;
    problem.fused_a2a_rank      = handle->device_comm_rank;
    problem.fused_a2a_peer_flag = handle->device_comm_peer_flags;
    problem.fused_a2a_direct    = handle->device_comm_direct;

    if(auto gate = validateFp8InputEncoding(handle, problem); gate != rocblaslt_status_success)
        return gate;

    const auto skStatus = handle->streamKFlagsForStream(stream, 0, &problem.streamKFlags);
    if(skStatus != rocblaslt_status_success)
    {
        log_error(__func__,
                  "no Stream-K flag region left: this handle has already handed one to "
                  "c_syncSkStreamSlots distinct streams");
        return skStatus;
    }

    if(auto gate = validate_fused_a2a(handle, problem); gate != rocblaslt_status_success)
        return gate;

    if(fused_a2a_channel_has_pending_wait(handle, problem))
    {
        RocblasltFusionInfo info;
        rocblaslt_resolve_fused_a2a(problem, info);
        log_error(__func__,
                  "a deferred fused all-to-all is still pending on communicator channel ",
                  info.commChannel,
                  "; call hipblasLtExperimentalDeviceCommWait first");
        return rocblaslt_status_invalid_value;
    }

    if(fused_a2a_lacks_sdma_queues(problem))
    {
        log_error(__func__, "fused all-to-all requires SDMA queues on the communicator channel");
        return rocblaslt_status_invalid_value;
    }

    // Ends right after the launch, recording the completion of a probe it ran.
    std::optional<rocblaslt::adaptive_sm::Launch> adaptive;
    if(adaptive_sm_count_applies(handle, matmul_descr)
       && !rocblaslt::adaptive_sm::streamCapturing(stream))
    {
        const bool tiny = rocblaslt::adaptive_sm::tinyProblem(
            m, n, k, matD->batch_count, rocblaslt_adaptive_sm_config());
        problem.adaptive_launch = &adaptive.emplace(
            handle->adaptive_sm->begin(stream, handle->streamSlot(stream), tiny));
        problem.sm_count_target   = int32_t(adaptive->hint);
        problem.adaptive_sm_count = true;
    }

    rocblaslt_status st = runContractionProblem(handle, algo, problem, gemmData);
    adaptive.reset();
    problem.adaptive_launch = nullptr;

    if(st == rocblaslt_status_success)
    {
        // No-op unless HIPBLASLT_CHECK_SYNCHRONIZER is set.
        hipblaslt_check_synchronizer_scan(handle, stream, "rocblaslt_matmul_impl");

        const uint32_t call_id = hipblaslt_check_numerics_begin_call(handle);
        if(call_id != 0)
        {
            st = hipblaslt_check_numerics_scan_D(handle,
                                                 stream,
                                                 call_id,
                                                 m, n,
                                                 matD->batch_count,
                                                 type_d,
                                                 D,
                                                 ldd,
                                                 batch_stride_d,
                                                 (matD->order == HIPBLASLT_ORDER_ROW),
                                                 (matD->batch_mode
                                                  == HIPBLASLT_BATCH_MODE_POINTER_ARRAY),
                                                 batch_offset_d);
        }
    }

    return st;
}

rocblaslt_status rocblaslt_gemm_create_cpp_impl(const rocblaslt_handle           handle,
                                                rocblaslt_matmul_desc            matmul_descr,
                                                const void*                      A,
                                                const void*                      B,
                                                const void*                      C,
                                                void*                            D,
                                                rocblaslt_matrix_layout          matA,
                                                rocblaslt_matrix_layout          matB,
                                                rocblaslt_matrix_layout          matC,
                                                rocblaslt_matrix_layout          matD,
                                                const void*                      alpha,
                                                const void*                      beta,
                                                rocblaslt::RocGemmProblemTypeV2& problemtype,
                                                std::shared_ptr<void>&           gemmData,
                                                size_t&                          gemmCount)
{
    int64_t m, n, k, lda, ldb, ldc, ldd, lde;
    int64_t batch_stride_a, batch_stride_b, batch_stride_c, batch_stride_d, batch_stride_e;
    int64_t batch_offset_a, batch_offset_b, batch_offset_c, batch_offset_d;

    hipDataType            bias_type;
    hipDataType            aux_type;
    hipDataType            type_a, type_b, type_c, type_d;
    rocblaslt_compute_type compute_type;
    void *                 bias = nullptr, *scaleAlphaVec = nullptr, *E = nullptr;
    bool                   gradient = false;
    bool swizzleA = matA->order != HIPBLASLT_ORDER_COL && matA->order != HIPBLASLT_ORDER_ROW;
    bool swizzleB = matB->order != HIPBLASLT_ORDER_COL && matB->order != HIPBLASLT_ORDER_ROW;

    rocblaslt_status isValid = rocblaslt_matmul_valid_args(matmul_descr,
                                                           A,
                                                           B,
                                                           C,
                                                           D,
                                                           matA,
                                                           matB,
                                                           matC,
                                                           matD,
                                                           alpha,
                                                           beta,
                                                           m,
                                                           n,
                                                           k,
                                                           type_a,
                                                           lda,
                                                           batch_stride_a,
                                                           batch_offset_a,
                                                           type_b,
                                                           ldb,
                                                           batch_stride_b,
                                                           batch_offset_b,
                                                           type_c,
                                                           ldc,
                                                           batch_stride_c,
                                                           batch_offset_c,
                                                           type_d,
                                                           ldd,
                                                           batch_stride_d,
                                                           batch_offset_d,
                                                           lde,
                                                           batch_stride_e,
                                                           bias,
                                                           bias_type,
                                                           scaleAlphaVec,
                                                           E,
                                                           aux_type,
                                                           gradient,
                                                           compute_type,
                                                           swizzleA,
                                                           swizzleB);
    if(isValid != rocblaslt_status_continue)
        return isValid;

    // Internal assign
    hipblasOperation_t opA           = matmul_descr->op_A;
    hipblasOperation_t opB           = matmul_descr->op_B;
    int                num_batches_a = matA->batch_count;
    hipblasLtBatchMode_t batch_mode  = matA->batch_mode;    
    rocblaslt_epilogue epilogue      = matmul_descr->epilogue;
    void*              scaleA        = matmul_descr->scaleA;
    void*              scaleB        = matmul_descr->scaleB;
    void*              scaleC        = matmul_descr->scaleC;
    void*              scaleD        = matmul_descr->scaleD;
    void*              scaleE        = matmul_descr->scaleE;
    void*              amaxD         = matmul_descr->amaxD;

    // Others
    // Use strided_batch=true for kernel selection (StridedBatched=true kernels with SupportUserArgs)
    // The actual batch mode is tracked via problem.batchMode() for argument passing
    bool strided_batch = true;
    bool grouped_gemm  = false;

    int8_t alpha_1[16] = {0}; // use dScaleAlphaVec instead, original alpha => 1.0
    if(scaleAlphaVec)
    {
        setTo1(matmul_descr->compute_type, (void*)alpha_1, &alpha);
    }

    // // check alignment of pointers before casting
    // if(!isAligned(a, sizeof(TiA)) || !isAligned(b, sizeof(TiB)) || !isAligned(c, sizeof(To))
    //    || !isAligned(d, sizeof(To)))
    // {
    //     std::cerr << "memmory is not aligned" << std::endl;
    //     return rocblaslt_status_invalid_size;
    // }

    RocblasltContractionProblem problem{opA,
                                        opB,
                                        m,
                                        n,
                                        k,
                                        alpha,
                                        type_a,
                                        A,
                                        nullptr,
                                        lda,
                                        batch_stride_a,
                                        batch_offset_a,
                                        type_b,
                                        B,
                                        nullptr,
                                        ldb,
                                        batch_stride_b,
                                        batch_offset_b,
                                        beta,
                                        type_c,
                                        C,
                                        nullptr,
                                        ldc,
                                        batch_stride_c,
                                        batch_offset_c,
                                        type_d,
                                        D,
                                        nullptr,
                                        ldd,
                                        batch_stride_d,
                                        batch_offset_d,
                                        E,
                                        nullptr,
                                        lde,
                                        batch_stride_e,
                                        num_batches_a,
                                        strided_batch,
                                        grouped_gemm,
                                        gradient,
                                        compute_type,
                                        matmul_descr->scale_type,
                                        bias,
                                        scaleA,
                                        scaleB,
                                        scaleC,
                                        scaleD,
                                        scaleE,
                                        scaleAlphaVec,
                                        matmul_descr->scaleAType,
                                        matmul_descr->scaleBType,
                                        bias_type,
                                        aux_type,
                                        epilogue,
                                        amaxD,
                                        nullptr,
                                        0,
                                        matmul_descr->act0,
                                        matmul_descr->act1,
                                        0,
                                        handle->Synchronizer.get(),
                                        swizzleA,
                                        swizzleB,
                                        batch_mode,
                                        matmul_descr->bias_stride,
                                        matmul_descr->streamk_tile_scheduling_ext,
                                        effective_sm_count_target(handle, matmul_descr, nullptr),
                                        effective_uniform_summation_order(handle, matmul_descr)};
    problem.int4EncodingA = matmul_descr->int4_encoding_a_ext;
    problem.deviceScalarAlpha = isDeviceScalarAlphaPointerMode(matmul_descr->pointermode);

    problem.fused_epilogue = matmul_descr->fused_epilogue;
    problem.fused_prologue = matmul_descr->fused_prologue;

    // The all-to-all stage is available through hipblasLtMatmul only.
    RocblasltFusionInfo fused_info;
    if(rocblaslt_resolve_fused_a2a(problem, fused_info) || fused_info.misattached)
    {
        log_error(__func__, "fused all-to-all is not available through the extension GEMM API");
        return rocblaslt_status_invalid_value;
    }
    return gemmCreate(handle, problem, gemmData, gemmCount);
}

rocblaslt_status
    rocblaslt_groupedgemm_create_cpp_impl(const rocblaslt_handle                handle,
                                          std::vector<rocblaslt_matmul_desc>&   matmul_descr,
                                          std::vector<const void*>&             A,
                                          std::vector<const void*>&             B,
                                          std::vector<const void*>&             C,
                                          std::vector<void*>&                   D,
                                          std::vector<rocblaslt_matrix_layout>& matA,
                                          std::vector<rocblaslt_matrix_layout>& matB,
                                          std::vector<rocblaslt_matrix_layout>& matC,
                                          std::vector<rocblaslt_matrix_layout>& matD,
                                          std::vector<const void*>&             alpha,
                                          std::vector<const void*>&             beta,
                                          std::vector<rocblaslt::RocGemmProblemTypeV2>& problemtype,
                                          std::shared_ptr<void>&                        gemmData,
                                          size_t&                                       gemmCount)
{
    hipblasOperation_t     opA          = matmul_descr[0]->op_A;
    hipblasOperation_t     opB          = matmul_descr[0]->op_B;
    rocblaslt_compute_type compute_type = matmul_descr[0]->compute_type;
    hipDataType            type_a       = matA[0]->type;
    hipDataType            type_b       = matB[0]->type;
    hipDataType            type_c       = matC[0]->type;
    hipDataType            type_d       = matD[0]->type;

    std::vector<const void*>            A_vec, B_vec, C_vec, alpha_vec, beta_vec;
    std::vector<void*>                  D_vec, E_vec, amaxD_vec;
    std::vector<const void*>            bias_vec;
    std::vector<const void*>            scaleA_vec;
    std::vector<const void*>            scaleB_vec;
    std::vector<const void*>            scaleC_vec;
    std::vector<const void*>            scaleD_vec;
    std::vector<const void*>            scaleE_vec;
    std::vector<const void*>            scaleAlpha_vec;
    std::vector<hipDataType>            bias_type_vec;
    std::vector<hipDataType>            aux_type_vec;
    std::vector<rocblaslt_epilogue>     epilogue_vec;
    std::vector<int64_t>                m_vec, n_vec, k_vec;
    std::vector<int64_t>                lda_vec, batch_stride_a_vec, num_batches_a_vec;
    std::vector<int64_t>                ldb_vec, batch_stride_b_vec, num_batches_b_vec;
    std::vector<int64_t>                ldc_vec, batch_stride_c_vec, num_batches_c_vec;
    std::vector<int64_t>                ldd_vec, batch_stride_d_vec, num_batches_d_vec;
    std::vector<int64_t>                lde_vec, batch_stride_e_vec, num_batches_e_vec;
    std::vector<std::array<int8_t, 16>> alpha_1(matmul_descr.size());

    std::vector<bool> gradient_vec;

    const bool deviceScalarAlpha = isDeviceScalarAlphaPointerMode(matmul_descr[0]->pointermode);
    for(const auto& descriptor : matmul_descr)
    {
        auto alphaTypeStatus = validateDeviceScalarAlphaType(descriptor);
        if(alphaTypeStatus != rocblaslt_status_continue)
            return alphaTypeStatus;
        if(isDeviceScalarAlphaPointerMode(descriptor->pointermode) != deviceScalarAlpha)
            return rocblaslt_status_invalid_value;
    }

    for(int i = 0; i < matmul_descr.size(); i++)
    {
        // matrix A
        int64_t num_rows_a     = matA[i]->m;
        int64_t num_cols_a     = matA[i]->n;
        int64_t lda            = matA[i]->ld;
        int64_t batch_stride_a = matA[i]->batch_stride;
        int     num_batches_a  = matA[i]->batch_count;

        // matrix B
        // int64_t num_rows_b = matB[i]->m;
        // int64_t num_cols_b = matB[i]->n;
        int64_t ldb            = matB[i]->ld;
        int64_t batch_stride_b = matB[i]->batch_stride;
        int     num_batches_b  = matB[i]->batch_count;

        // matrix C
        // int64_t num_rows_c = matC[i]->m;
        // int64_t num_cols_c = matC[i]->n;
        int64_t ldc            = matC[i]->ld;
        int64_t batch_stride_c = matC[i]->batch_stride;
        int     num_batches_c  = matC[i]->batch_count;

        // matrix D
        int64_t num_rows_d     = matD[i]->m;
        int64_t num_cols_d     = matD[i]->n;
        int64_t ldd            = matD[i]->ld;
        int64_t batch_stride_d = matD[i]->batch_stride;
        int     num_batches_d  = matD[i]->batch_count;

        int64_t m = num_rows_d;
        int64_t n = num_cols_d;
        int64_t k = (opA == HIPBLAS_OP_N) ? num_cols_a : num_rows_a;

        auto validArgs = validateMatmulArgs(m,
                                            n,
                                            k,
                                            alpha[i],
                                            A[i],
                                            B[i],
                                            beta[i],
                                            C[i],
                                            D[i],
                                            matA[i]->type,
                                            matB[i]->type,
                                            matC[i]->type,
                                            matD[i]->type,
                                            matmul_descr[i]->compute_type,
                                            matmul_descr[i]->op_A,
                                            matmul_descr[i]->op_B,
                                            lda,
                                            ldb,
                                            ldc,
                                            ldd,
                                            num_batches_a,
                                            num_batches_b,
                                            num_batches_c,
                                            num_batches_d,
                                            batch_stride_a,
                                            batch_stride_b,
                                            batch_stride_c,
                                            batch_stride_d,
                                            0,
                                            0,
                                            0,
                                            0,
                                            matmul_descr[i]->pointermode,
                                            matmul_descr[i]->scale_type);
        if(rocblaslt_status status = validateGroupedScaleFormat(matmul_descr[i]->scaleAType,
                                                                matmul_descr[i]->scaleBType);
           status != rocblaslt_status_continue)
            return status;
        if(validArgs == rocblaslt_status_success)
            continue;

        void*              bias = nullptr;
        hipDataType        bias_type;
        hipDataType        aux_type;
        void*              scaleAlphaVec = nullptr;
        void*              E             = nullptr;
        int64_t            lde, batch_stride_e;
        bool               gradient;
        rocblaslt_epilogue epilogue    = matmul_descr[i]->epilogue;
        const void* alphaVecPtr = isScaleAlphaVecPointerMode(matmul_descr[i]->pointermode)
                                      ? alpha[i]
                                      : nullptr;
        if(validArgs == rocblaslt_status_continue)
            validArgs = rocblaslt_epilogue_valid_args(epilogue, // add alpha
                                                      num_rows_d,
                                                      num_cols_d,
                                                      matD[i]->type,
                                                      matmul_descr[i]->bias_type,
                                                      matmul_descr[i]->e,
                                                      matmul_descr[i]->aux_type,
                                                      matmul_descr[i]->lde,
                                                      matmul_descr[i]->stride_e,
                                                      matmul_descr[i]->bias,
                                                      alphaVecPtr,
                                                      alpha[i],
                                                      matmul_descr[i]->scaleAType,
                                                      matmul_descr[i]->scaleBType,
                                                      E,
                                                      aux_type,
                                                      lde,
                                                      batch_stride_e,
                                                      bias,
                                                      bias_type,
                                                      scaleAlphaVec,
                                                      gradient);
        if(validArgs == rocblaslt_status_continue)
            validArgs = validateW4A16Args(matA[i]->type,
                                          matB[i]->type,
                                          matmul_descr[i]->scaleAType,
                                          matmul_descr[i]->scaleA,
                                          num_batches_a,
                                          num_rows_a,
                                          lda);
        if(validArgs == rocblaslt_status_continue)
            validArgs = validateFp6Tile128x4Args(matA[i]->type,
                                                 matB[i]->type,
                                                 matmul_descr[i]->op_A,
                                                 matmul_descr[i]->op_B,
                                                 matA[i]->order,
                                                 matB[i]->order,
                                                 matmul_descr[i]->scaleAType,
                                                 matmul_descr[i]->scaleBType,
                                                 m,
                                                 n,
                                                 k,
                                                 lda,
                                                 ldb);
        if(validArgs == rocblaslt_status_continue)
            validArgs = validateMxFp8SwizzleArgs(matA[i]->type,
                                                 matB[i]->type,
                                                 matA[i]->order,
                                                 matB[i]->order,
                                                 matmul_descr[i]->scaleAType,
                                                 matmul_descr[i]->scaleBType,
                                                 m,
                                                 n,
                                                 k);
        if(validArgs != rocblaslt_status_continue)
            return validArgs;

        const void* alphaTmp = nullptr;
        memset(alpha_1[i].data(), 0, sizeof(int8_t) * 16);
        if(scaleAlphaVec)
        {
            setTo1(compute_type, (void*)alpha_1[i].data(), &alphaTmp);
        }
        else
        {
            alphaTmp = alpha[i];
        }

        problemtype.push_back({matmul_descr[i]->op_A,
                               matmul_descr[i]->op_B,
                               matA[i]->type,
                               matB[i]->type,
                               matC[i]->type,
                               matD[i]->type,
                               compute_type});

        bias_type_vec.push_back(bias_type);
        aux_type_vec.push_back(aux_type);
        epilogue_vec.push_back(epilogue);
        bias_vec.push_back(bias);
        scaleA_vec.push_back(matmul_descr[i]->scaleA);
        scaleB_vec.push_back(matmul_descr[i]->scaleB);
        scaleC_vec.push_back(matmul_descr[i]->scaleC);
        scaleD_vec.push_back(matmul_descr[i]->scaleD);
        scaleE_vec.push_back(matmul_descr[i]->scaleE);
        scaleAlpha_vec.push_back(scaleAlphaVec);
        amaxD_vec.push_back(matmul_descr[i]->amaxD);

        // matrix A
        // int64_t           num_rows_a     = matA[i]->m;
        // int64_t           num_cols_a     = matA[i]->n;
        lda_vec.push_back(lda);
        batch_stride_a_vec.push_back(batch_stride_a);
        num_batches_a_vec.push_back(num_batches_a);

        // matrix B
        ldb_vec.push_back(ldb);
        batch_stride_b_vec.push_back(batch_stride_b);
        num_batches_b_vec.push_back(num_batches_b);

        // matrix C
        ldc_vec.push_back(ldc);
        batch_stride_c_vec.push_back(batch_stride_c);
        num_batches_c_vec.push_back(num_batches_c);

        // matrix D
        // int64_t           num_rows_d     = matD[i]->m;
        // int64_t           num_cols_d     = matD[i]->n;
        ldd_vec.push_back(ldd);
        batch_stride_d_vec.push_back(batch_stride_d);
        num_batches_d_vec.push_back(num_batches_d);

        lde_vec.push_back(lde);
        batch_stride_e_vec.push_back(batch_stride_e);
        num_batches_e_vec.push_back(num_batches_d);

        m_vec.push_back(num_rows_d);
        n_vec.push_back(num_cols_d);
        k_vec.push_back((opA == HIPBLAS_OP_N) ? num_cols_a : num_rows_a);

        A_vec.push_back(A[i]);
        B_vec.push_back(B[i]);
        C_vec.push_back(C[i]);
        D_vec.push_back(D[i]);
        E_vec.push_back(E);
        alpha_vec.push_back(alphaTmp);
        beta_vec.push_back(beta[i]);

        gradient_vec.push_back(gradient);
    }

    bool strided_batch = true;
    bool grouped_gemm  = true;

    std::vector<RocblasltContractionProblem> problems;
    for(int i = 0; i < m_vec.size(); i++)
    {
        bool swizzleA
            = matA[i]->order != HIPBLASLT_ORDER_COL && matA[i]->order != HIPBLASLT_ORDER_ROW;
        bool swizzleB
            = matB[i]->order != HIPBLASLT_ORDER_COL && matB[i]->order != HIPBLASLT_ORDER_ROW;
        problems.push_back(
            RocblasltContractionProblem{opA,
                                        opB,
                                        m_vec[i],
                                        n_vec[i],
                                        k_vec[i],
                                        alpha_vec[i],
                                        type_a,
                                        A_vec[i],
                                        nullptr,
                                        lda_vec[i],
                                        batch_stride_a_vec[i],
                                        0, // batch_offset_a
                                        type_b,
                                        B_vec[i],
                                        nullptr,
                                        ldb_vec[i],
                                        batch_stride_b_vec[i],
                                        0, // batch_offset_b
                                        beta_vec[i],
                                        type_c,
                                        C_vec[i],
                                        nullptr,
                                        ldc_vec[i],
                                        batch_stride_c_vec[i],
                                        0, // batch_offset_c
                                        type_d,
                                        D_vec[i],
                                        nullptr,
                                        ldd_vec[i],
                                        batch_stride_d_vec[i],
                                        0, // batch_offset_d
                                        E_vec[i],
                                        nullptr,
                                        lde_vec[i],
                                        batch_stride_e_vec[i],
                                        num_batches_a_vec[i],
                                        strided_batch,
                                        grouped_gemm,
                                        gradient_vec[i],
                                        compute_type,
                                        matmul_descr[i]->scale_type,
                                        bias_vec[i],
                                        scaleA_vec[i],
                                        scaleB_vec[i],
                                        scaleC_vec[i],
                                        scaleD_vec[i],
                                        scaleE_vec[i],
                                        scaleAlpha_vec[i],
                                        matmul_descr[i]->scaleAType,
                                        matmul_descr[i]->scaleBType,
                                        bias_type_vec[i],
                                        aux_type_vec[i],
                                        epilogue_vec[i],
                                        amaxD_vec[i],
                                        nullptr,
                                        0,
                                        matmul_descr[i]->act0,
                                        matmul_descr[i]->act1,
                                        0,
                                        // GSU region, per problem, shared across
                                        // streams, null past the last slot. The
                                        // separate Stream-K region is bound per
                                        // stream in makeArgument().
                                        handle->gsuFlagsForProblem(i),
                                        swizzleA,
                                        swizzleB,
                                        hipblasLtBatchMode_t::HIPBLASLT_BATCH_MODE_STRIDED,
                                        matmul_descr[i]->bias_stride,
                                        matmul_descr[i]->streamk_tile_scheduling_ext,
                                        effective_sm_count_target(handle, matmul_descr[i], nullptr),
                                        effective_uniform_summation_order(handle, matmul_descr[i])});
        problems.back().int4EncodingA = matmul_descr[i]->int4_encoding_a_ext;
        problems.back().deviceScalarAlpha = deviceScalarAlpha;
    }
    return groupedGemmCreate(problems, gemmData, gemmCount);
}

/********************************************************************************
 * \brief
 *******************************************************************************/
rocblaslt_status rocblaslt_matmul(rocblaslt_handle             handle,
                                  rocblaslt_matmul_desc        matmul_descr,
                                  const void*                  alpha,
                                  const void*                  A,
                                  rocblaslt_matrix_layout      matA,
                                  const void*                  B,
                                  rocblaslt_matrix_layout      matB,
                                  const void*                  beta,
                                  const void*                  C,
                                  rocblaslt_matrix_layout      matC,
                                  void*                        D,
                                  rocblaslt_matrix_layout      matD,
                                  const rocblaslt_matmul_algo* algo,
                                  void*                        workspace,
                                  size_t                       workspaceSizeInBytes,
                                  hipStream_t                  stream)

{
    // Only a NULL handle means the library is not initialized; a NULL descriptor is an
    // invalid value.
    if(handle == nullptr)
    {
        log_error(__func__, "invalid handle pointer");
        return rocblaslt_status_invalid_handle;
    }
    if(matmul_descr == nullptr || matA == nullptr || matB == nullptr || matC == nullptr
       || matD == nullptr)
    {
        log_error(__func__, "invalid descriptor pointer");
        return rocblaslt_status_invalid_pointer;
    }

    if(matA->batch_mode == HIPBLASLT_BATCH_MODE_GROUPED
       || matB->batch_mode == HIPBLASLT_BATCH_MODE_GROUPED
       || matC->batch_mode == HIPBLASLT_BATCH_MODE_GROUPED
       || matD->batch_mode == HIPBLASLT_BATCH_MODE_GROUPED)
        return rocblaslt_grouped_matmul(handle,
                                        matmul_descr,
                                        alpha,
                                        A,
                                        matA,
                                        B,
                                        matB,
                                        beta,
                                        C,
                                        matC,
                                        D,
                                        matD,
                                        algo,
                                        workspace,
                                        workspaceSizeInBytes,
                                        stream);

    // A host alpha of 0 may leave A or B null. Load alpha at the scale-type
    // width: a 4-byte read of a HIP_R_16F alpha over-reads the caller (ROCM-31553).
    const hipDataType scalar_type = alphaBetaScalarType(
        matmul_descr->scale_type, matmul_descr->compute_type, matA->type);
    const bool alpha_A_B_violation = alphaForbidsNullAB(
        scalar_type, matmul_descr->pointermode, alpha, A, B);

    // Check if pointer is valid
    if(alpha == nullptr || beta == nullptr || C == nullptr || D == nullptr || alpha_A_B_violation)
    {
        log_error(__func__, "invalid data pointer");
        return rocblaslt_status_invalid_pointer;
    }
    if(workspace == nullptr && workspaceSizeInBytes > 0)
    {
        log_error(__func__, "invalid workspace pointer");
        return rocblaslt_status_invalid_pointer;
    }

    if(matC->type != matD->type)
    {
        log_error(__func__, "invalid  matrix datatype");
        return rocblaslt_status_type_mismatch;
    }

    if(get_logger_layer_mode() != rocblaslt_layer_mode_none)
    {
        log_api(__func__,
                "A",
                A,
                "Adesc",
                matA,
                "B",
                B,
                "Bdesc",
                matB,
                "C",
                C,
                "Cdesc",
                matC,
                "D",
                D,
                "Ddesc",
                matD,
                "computeDesc",
                matmul_descr,
                "algo",
                algo,
                "workSpace",
                workspace,
                "workSpaceSizeInBytes",
                workspaceSizeInBytes,
                "stream",
                stream);
    }

    if(get_logger_layer_mode() != rocblaslt_layer_mode_none)
    {
        // alpha is a device pointer when scaleAlpha_vector (pointermode != 0) is set;
        // avoid CPU dereference which causes an access violation on Windows.
        // Both scalars have the descriptor scale type, which can be narrower
        // than a float (HIP_R_16F is 2 bytes).
        auto alpha_scalar = (!matmul_descr->pointermode && alpha)
                            ? get_alpha_beta_scalar(matmul_descr->scale_type, alpha)
                            : hipblaslt_complex_double{0.0, 0.0};
        auto beta_scalar  = (!matmul_descr->pointermode && beta)
                            ? get_alpha_beta_scalar(matmul_descr->scale_type, beta)
                            : hipblaslt_complex_double{0.0, 0.0};

        log_trace(
            __func__,
            "A",
            A,
            "Adesc",
            rocblaslt_matrix_layout_to_string(matA),
            "B",
            B,
            "Bdesc",
            rocblaslt_matrix_layout_to_string(matB),
            "C",
            C,
            "Cdesc",
            rocblaslt_matrix_layout_to_string(matC),
            "D",
            D,
            "Ddesc",
            rocblaslt_matrix_layout_to_string(matD),
            "computeDesc",
            rocblaslt_matmul_desc_to_string(matmul_descr),
            "workSpace",
            workspace,
            "workSpaceSizeInBytes",
            workspaceSizeInBytes,
            rocblaslt::traceAlphaLabel(matmul_descr->pointermode),
            alpha_scalar, 
            "beta",
            beta_scalar,
            "stream",
            stream);
    }
    return rocblaslt_matmul_impl(handle,
                                 matmul_descr,
                                 A,
                                 B,
                                 C,
                                 D,
                                 matA,
                                 matB,
                                 matC,
                                 matD,
                                 alpha,
                                 beta,
                                 algo,
                                 workspace,
                                 workspaceSizeInBytes,
                                 stream);
}
}

template <typename ProblemType, typename Epilogue, typename Inputs>
rocblaslt_status rocblaslt_gemm_create_cpp_impl_2(const rocblaslt_handle handle,
                                                  int64_t                m,
                                                  int64_t                n,
                                                  int64_t                b,
                                                  int64_t                k,
                                                  int64_t                lda,
                                                  int64_t                ldb,
                                                  int64_t                ldc,
                                                  int64_t                ldd,
                                                  int64_t                batch_stride_a,
                                                  int64_t                batch_stride_b,
                                                  int64_t                batch_stride_c,
                                                  int64_t                batch_stride_d,
                                                  Epilogue&              rocEpilogue,
                                                  Inputs&                inputs,
                                                  ProblemType&           problemtype,
                                                  std::shared_ptr<void>& gemmData,
                                                  size_t&                gemmCount)
{
    // Internal assign
    void*                   A             = inputs.a;
    void*                   B             = inputs.b;
    void*                   C             = inputs.c;
    void*                   D             = inputs.d;
    void*                   alpha         = inputs.alpha;
    void*                   beta          = inputs.beta;
    void*                   scaleA        = inputs.scaleA;
    void*                   scaleB        = inputs.scaleB;
    void*                   scaleC        = inputs.scaleC;
    void*                   scaleD        = inputs.scaleD;
    void*                   scaleE        = inputs.scaleE;
    void*                   amaxD         = nullptr;
    hipblasOperation_t&     opA           = problemtype.op_a;
    hipblasOperation_t&     opB           = problemtype.op_b;
    hipDataType&            type_a        = problemtype.type_a;
    hipDataType&            type_b        = problemtype.type_b;
    hipDataType&            type_c        = problemtype.type_c;
    hipDataType&            type_d        = problemtype.type_d;
    int                     num_batches_a = b;
    rocblaslt_compute_type& compute_type  = problemtype.type_compute;
    rocblaslt_epilogue&     epilogue      = rocEpilogue.mode;

    // Others
    bool strided_batch = true;
    bool grouped_gemm  = false;

    bool swizzleA
        = problemtype.order_a != HIPBLASLT_ORDER_COL && problemtype.order_a != HIPBLASLT_ORDER_ROW;
    bool swizzleB
        = problemtype.order_b != HIPBLASLT_ORDER_COL && problemtype.order_b != HIPBLASLT_ORDER_ROW;

    alignas(double) int8_t alpha_1[16] = {0};
    if(inputs.deviceScalarAlpha)
    {
        if(!inputs.scaleAlphaVec)
            return rocblaslt_status_invalid_pointer;
        if(compute_type == rocblaslt_compute_f64 || compute_type == rocblaslt_compute_i32)
            return rocblaslt_status_not_implemented;
        // Validation must not read the ignored host alpha or use its zero shortcut.
        setTo1(compute_type, alpha_1, (const void**)&alpha);
    }

    auto status = validateMatmulArgs(m,
                                     n,
                                     k,
                                     alpha,
                                     inputs.a,
                                     inputs.b,
                                     inputs.beta,
                                     inputs.c,
                                     inputs.d,
                                     type_a,
                                     type_b,
                                     type_c,
                                     type_d,
                                     compute_type,
                                     opA,
                                     opB,
                                     lda,
                                     ldb,
                                     ldc,
                                     ldd,
                                     b,
                                     b,
                                     b,
                                     b,
                                     batch_stride_a,
                                     batch_stride_b,
                                     batch_stride_c,
                                     batch_stride_d);

    // Bypasses rocblaslt_matmul_valid_args; apply the w4a16 checks here.
    if(status == rocblaslt_status_continue)
        status = validateW4A16Args(
            type_a,
            type_b,
            static_cast<RocblasltContractionProblem::ScalingFormat>(rocEpilogue.scaling_a_type),
            inputs.scaleA,
            b,
            opA == HIPBLAS_OP_N ? m : k,
            lda);
    if(status == rocblaslt_status_continue)
        status = validateFp6Tile128x4Args(
            type_a,
            type_b,
            opA,
            opB,
            problemtype.order_a,
            problemtype.order_b,
            static_cast<RocblasltContractionProblem::ScalingFormat>(rocEpilogue.scaling_a_type),
            static_cast<RocblasltContractionProblem::ScalingFormat>(rocEpilogue.scaling_b_type),
            m,
            n,
            k,
            lda,
            ldb);
    if(status == rocblaslt_status_continue)
        status = validateMxFp8SwizzleArgs(
            type_a,
            type_b,
            problemtype.order_a,
            problemtype.order_b,
            static_cast<RocblasltContractionProblem::ScalingFormat>(rocEpilogue.scaling_a_type),
            static_cast<RocblasltContractionProblem::ScalingFormat>(rocEpilogue.scaling_b_type),
            m,
            n,
            k);
    if(status == rocblaslt_status_continue)
        status = validateBlock32x32Args(
            type_a,
            type_b,
            opA,
            opB,
            static_cast<RocblasltContractionProblem::ScalingFormat>(rocEpilogue.scaling_a_type),
            k);

    void *      bias = nullptr, *scaleAlphaVec = nullptr, *E = nullptr;
    int64_t     lde = 0, batch_stride_e = 0;
    hipDataType bias_type = HIPBLASLT_DATATYPE_INVALID;
    hipDataType aux_type  = HIPBLASLT_DATATYPE_INVALID;
    bool        gradient  = false;

    if(status == rocblaslt_status_continue)
    {
        status = rocblaslt_epilogue_valid_args(rocEpilogue.mode,
                                               m,
                                               n,
                                               problemtype.type_d,
                                               rocEpilogue.bias_data_type,
                                               inputs.aux,
                                               rocEpilogue.aux_data_type,
                                               rocEpilogue.aux_ld,
                                               rocEpilogue.aux_stride,
                                               inputs.bias,
                                               inputs.scaleAlphaVec,
                                               alpha,
                                               rocEpilogue.scaling_a_type,
                                               rocEpilogue.scaling_b_type,
                                               E,
                                               aux_type,
                                               lde,
                                               batch_stride_e,
                                               bias,
                                               bias_type,
                                               scaleAlphaVec,
                                               gradient);
    }
    if(status != rocblaslt_status_continue)
        return status;

    if(scaleAlphaVec)
    {
        setTo1(compute_type, (void*)alpha_1, (const void**)&alpha);
    }

    if constexpr(std::is_same<Inputs, rocblaslt::RocGemmInputsV2>::value)
    {
        amaxD = inputs.amaxD;
    }

    // // check alignment of pointers before casting
    // if(!isAligned(a, sizeof(TiA)) || !isAligned(b, sizeof(TiB)) || !isAligned(c, sizeof(To))
    //    || !isAligned(d, sizeof(To)))
    // {
    //     std::cerr << "memmory is not aligned" << std::endl;
    //     return rocblaslt_status_invalid_size;
    // }

    RocblasltContractionProblem problem{
        opA,
        opB,
        m,
        n,
        k,
        alpha,
        type_a,
        A,
        nullptr,
        lda,
        batch_stride_a,
        0, // batch_offset_a,
        type_b,
        B,
        nullptr,
        ldb,
        batch_stride_b,
        0, // batch_offset_b,
        beta,
        type_c,
        C,
        nullptr,
        ldc,
        batch_stride_c,
        0, // batch_offset_c,
        type_d,
        D,
        nullptr,
        ldd,
        batch_stride_d,
        0, // batch_offset_d,
        E,
        nullptr,
        lde,
        batch_stride_e,
        num_batches_a,
        strided_batch,
        grouped_gemm,
        gradient,
        compute_type,
        HIPBLASLT_DATATYPE_INVALID,
        bias,
        scaleA,
        scaleB,
        scaleC,
        scaleD,
        scaleE,
        scaleAlphaVec,
        static_cast<RocblasltContractionProblem::ScalingFormat>(rocEpilogue.scaling_a_type),
        static_cast<RocblasltContractionProblem::ScalingFormat>(rocEpilogue.scaling_b_type),
        bias_type,
        aux_type,
        epilogue,
        amaxD,
        nullptr,
        0,
        rocEpilogue.act0,
        rocEpilogue.act1,
        0,
        handle->Synchronizer.get(),
        swizzleA,
        swizzleB,
        HIPBLASLT_BATCH_MODE_STRIDED,
        0,
        0, // streamk_tile_scheduling_ext: OFF (matches struct default)
        effective_sm_count_target(handle, nullptr, nullptr),
        effective_uniform_summation_order(handle, nullptr)};
    problem.int4EncodingA = problemtype.int4_encoding_a;
    problem.deviceScalarAlpha = inputs.deviceScalarAlpha;
    if constexpr(std::is_same<Inputs, rocblaslt::RocGemmInputsV2>::value)
        problem.dPeer = inputs.dPeer;
    return gemmCreate(handle, problem, gemmData, gemmCount);
}

rocblaslt_status rocblaslt_gemm_create_cpp(const rocblaslt_handle           handle,
                                           int64_t                          m,
                                           int64_t                          n,
                                           int64_t                          b,
                                           int64_t                          k,
                                           int64_t                          lda,
                                           int64_t                          ldb,
                                           int64_t                          ldc,
                                           int64_t                          ldd,
                                           int64_t                          strideA,
                                           int64_t                          strideB,
                                           int64_t                          strideC,
                                           int64_t                          strideD,
                                           rocblaslt::RocGemmEpilogueV2&    epilogue,
                                           rocblaslt::RocGemmInputsV2&      inputs,
                                           rocblaslt::RocGemmProblemTypeV2& problemtype,
                                           std::shared_ptr<void>&           gemmData,
                                           size_t&                          gemmCount)
{
    return rocblaslt_gemm_create_cpp_impl_2(handle,
                                            m,
                                            n,
                                            b,
                                            k,
                                            lda,
                                            ldb,
                                            ldc,
                                            ldd,
                                            strideA,
                                            strideB,
                                            strideC,
                                            strideD,
                                            epilogue,
                                            inputs,
                                            problemtype,
                                            gemmData,
                                            gemmCount);
}

rocblaslt_status rocblaslt_gemm_create_cpp(const rocblaslt_handle           handle,
                                           rocblaslt_matmul_desc            matmul_descr,
                                           const void*                      alpha,
                                           const void*                      A,
                                           rocblaslt_matrix_layout          matA,
                                           const void*                      B,
                                           rocblaslt_matrix_layout          matB,
                                           const void*                      beta,
                                           const void*                      C,
                                           rocblaslt_matrix_layout          matC,
                                           void*                            D,
                                           rocblaslt_matrix_layout          matD,
                                           rocblaslt::RocGemmProblemTypeV2& problemtype,
                                           std::shared_ptr<void>&           gemmData,
                                           size_t&                          gemmCount)
{
    // Check if handle is valid
    if(matmul_descr == nullptr || matA == nullptr || matB == nullptr || matC == nullptr
       || matD == nullptr)
    {
        log_error(__func__, "invalid handle pointer");
        return rocblaslt_status_invalid_handle;
    }

    if(matC->type != matD->type)
    {
        log_error(__func__, "invalid matrix datatype");
        return rocblaslt_status_type_mismatch;
    }

    return rocblaslt_gemm_create_cpp_impl(handle,
                                          matmul_descr,
                                          A,
                                          B,
                                          C,
                                          D,
                                          matA,
                                          matB,
                                          matC,
                                          matD,
                                          alpha,
                                          beta,
                                          problemtype,
                                          gemmData,
                                          gemmCount);
}

template <typename ProblemType, typename Epilogue, typename Inputs>
rocblaslt_status rocblaslt_groupedgemm_create_cpp_impl_2(const rocblaslt_handle    handle,
                                                         std::vector<int64_t>&     m,
                                                         std::vector<int64_t>&     n,
                                                         std::vector<int64_t>&     b,
                                                         std::vector<int64_t>&     k,
                                                         std::vector<int64_t>&     lda,
                                                         std::vector<int64_t>&     ldb,
                                                         std::vector<int64_t>&     ldc,
                                                         std::vector<int64_t>&     ldd,
                                                         std::vector<int64_t>&     strideA,
                                                         std::vector<int64_t>&     strideB,
                                                         std::vector<int64_t>&     strideC,
                                                         std::vector<int64_t>&     strideD,
                                                         std::vector<Epilogue>&    rocEpilogue,
                                                         std::vector<Inputs>&      inputs,
                                                         std::vector<ProblemType>& problemtype,
                                                         std::shared_ptr<void>&    gemmData,
                                                         size_t&                   gemmCount)
{
    // internalArg0[11] is launch-wide; each record still owns its scalar pointer.
    if(inputs.size() < m.size())
        return rocblaslt_status_invalid_value;
    // Problems without an epilogue entry reuse the last one, so one entry is required.
    if(rocEpilogue.empty() && !m.empty())
    {
        log_error(__func__, "grouped GEMM needs at least one epilogue");
        return rocblaslt_status_invalid_value;
    }
    const bool deviceScalarAlpha = !inputs.empty() && inputs[0].deviceScalarAlpha;
    for(const auto& input : inputs)
        if(input.deviceScalarAlpha != deviceScalarAlpha)
            return rocblaslt_status_invalid_value;

    hipblasOperation_t     opA          = problemtype[0].op_a;
    hipblasOperation_t     opB          = problemtype[0].op_b;
    rocblaslt_compute_type compute_type = problemtype[0].type_compute;
    hipDataType            type_a       = problemtype[0].type_a;
    hipDataType            type_b       = problemtype[0].type_b;
    hipDataType            type_c       = problemtype[0].type_c;
    hipDataType            type_d       = problemtype[0].type_d;
    hipblasLtOrder_t       orderA       = problemtype[0].order_a;
    hipblasLtOrder_t       orderB       = problemtype[0].order_b;
    int32_t                int4EncA     = problemtype[0].int4_encoding_a;

    std::vector<const void*>        A_vec, B_vec, C_vec, alpha_vec, beta_vec;
    std::vector<void*>              D_vec, E_vec, amaxD_vec;
    std::vector<const void*>        bias_vec;
    std::vector<const void*>        scaleA_vec;
    std::vector<const void*>        scaleB_vec;
    std::vector<const void*>        scaleC_vec;
    std::vector<const void*>        scaleD_vec;
    std::vector<const void*>        scaleE_vec;
    std::vector<const void*>        scaleAlpha_vec;
    std::vector<hipDataType>        bias_type_vec;
    std::vector<hipDataType>        aux_type_vec;
    std::vector<rocblaslt_epilogue> epilogue_vec;

    std::vector<int64_t> lde_vec, batch_stride_e_vec, num_batches_e_vec;
    std::vector<bool>    gradient_vec;

    std::vector<std::array<int8_t, 16>> alpha_1(m.size());

    for(int i = 0; i < m.size(); i++)
    {
        const void* effectiveAlpha = inputs[i].alpha;
        if(deviceScalarAlpha)
        {
            if(!inputs[i].scaleAlphaVec)
                return rocblaslt_status_invalid_pointer;
            if(compute_type == rocblaslt_compute_f64 || compute_type == rocblaslt_compute_i32)
                return rocblaslt_status_not_implemented;
            setTo1(compute_type, alpha_1[i].data(), &effectiveAlpha);
        }
        auto validArgs = validateMatmulArgs(m[i],
                                            n[i],
                                            k[i],
                                            effectiveAlpha,
                                            inputs[i].a,
                                            inputs[i].b,
                                            inputs[i].beta,
                                            inputs[i].c,
                                            inputs[i].d,
                                            type_a,
                                            type_b,
                                            type_c,
                                            type_d,
                                            compute_type,
                                            opA,
                                            opB,
                                            lda[i],
                                            ldb[i],
                                            ldc[i],
                                            ldd[i],
                                            b[i],
                                            b[i],
                                            b[i],
                                            b[i],
                                            strideA[i],
                                            strideB[i],
                                            strideC[i],
                                            strideD[i]);
        const int64_t iIdx = std::min<int64_t>(i, static_cast<int64_t>(rocEpilogue.size()) - 1);
        if(rocblaslt_status status = validateGroupedScaleFormat(
               static_cast<RocblasltContractionProblem::ScalingFormat>(
                   rocEpilogue[iIdx].scaling_a_type),
               static_cast<RocblasltContractionProblem::ScalingFormat>(
                   rocEpilogue[iIdx].scaling_b_type));
           status != rocblaslt_status_continue)
            return status;
        if(validArgs == rocblaslt_status_success)
            continue;

        void*       bias = nullptr;
        hipDataType bias_type;
        hipDataType aux_type;
        void*       scaleAlphaVec = nullptr;
        void*       E             = nullptr;
        int64_t     lde, batch_stride_e;
        bool        gradient;

        int                iIdx2    = (problemtype.size() <= i) ? problemtype.size() - 1 : i;
        rocblaslt_epilogue epilogue = rocEpilogue[iIdx].mode;
        if(validArgs == rocblaslt_status_continue)
        {
            validArgs = rocblaslt_epilogue_valid_args(
                epilogue,
                m[i],
                n[i],
                problemtype[iIdx2].type_d,
                rocEpilogue[iIdx].bias_data_type,
                inputs[i].aux,
                rocEpilogue[iIdx].aux_data_type,
                rocEpilogue[iIdx].aux_ld,
                rocEpilogue[iIdx].aux_stride,
                inputs[i].bias,
                inputs[i].scaleAlphaVec,
                inputs[i].alpha,
                static_cast<RocblasltContractionProblem::ScalingFormat>(
                    rocEpilogue[iIdx].scaling_a_type),
                static_cast<RocblasltContractionProblem::ScalingFormat>(
                    rocEpilogue[iIdx].scaling_b_type),
                E,
                aux_type,
                lde,
                batch_stride_e,
                bias,
                bias_type,
                scaleAlphaVec,
                gradient);
        }
        // Bypasses rocblaslt_matmul_valid_args; apply the w4a16 checks here.
        if(validArgs == rocblaslt_status_continue)
            validArgs = validateW4A16Args(type_a,
                                          type_b,
                                          static_cast<RocblasltContractionProblem::ScalingFormat>(
                                              rocEpilogue[iIdx].scaling_a_type),
                                          inputs[i].scaleA,
                                          b[i],
                                          opA == HIPBLAS_OP_N ? m[i] : k[i],
                                          lda[i]);
        if(validArgs == rocblaslt_status_continue)
            validArgs
                = validateFp6Tile128x4Args(type_a,
                                           type_b,
                                           opA,
                                           opB,
                                           orderA,
                                           orderB,
                                           static_cast<RocblasltContractionProblem::ScalingFormat>(
                                               rocEpilogue[iIdx].scaling_a_type),
                                           static_cast<RocblasltContractionProblem::ScalingFormat>(
                                               rocEpilogue[iIdx].scaling_b_type),
                                           m[i],
                                           n[i],
                                           k[i],
                                           lda[i],
                                           ldb[i]);
        if(validArgs == rocblaslt_status_continue)
            validArgs
                = validateMxFp8SwizzleArgs(type_a,
                                           type_b,
                                           orderA,
                                           orderB,
                                           static_cast<RocblasltContractionProblem::ScalingFormat>(
                                               rocEpilogue[iIdx].scaling_a_type),
                                           static_cast<RocblasltContractionProblem::ScalingFormat>(
                                               rocEpilogue[iIdx].scaling_b_type),
                                           m[i],
                                           n[i],
                                           k[i]);
        if(validArgs != rocblaslt_status_continue)
            return validArgs;

        const void* alphaTmp = nullptr;
        memset(alpha_1[i].data(), 0, sizeof(int8_t) * 16);
        if(scaleAlphaVec)
        {
            setTo1(compute_type, (void*)alpha_1[i].data(), &alphaTmp);
        }
        else
        {
            alphaTmp = inputs[i].alpha;
        }

        bias_type_vec.push_back(bias_type);
        aux_type_vec.push_back(aux_type);
        epilogue_vec.push_back(epilogue);
        bias_vec.push_back(bias);
        scaleA_vec.push_back(inputs[i].scaleA);
        scaleB_vec.push_back(inputs[i].scaleB);
        scaleC_vec.push_back(inputs[i].scaleC);
        scaleD_vec.push_back(inputs[i].scaleD);
        scaleE_vec.push_back(inputs[i].scaleE);
        scaleAlpha_vec.push_back(scaleAlphaVec);

        if constexpr(std::is_same<Inputs, rocblaslt::RocGemmInputsV2>::value)
            amaxD_vec.push_back(inputs[i].amaxD);
        else
            amaxD_vec.push_back(nullptr);

        A_vec.push_back(inputs[i].a);
        B_vec.push_back(inputs[i].b);
        C_vec.push_back(inputs[i].c);
        D_vec.push_back(inputs[i].d);
        E_vec.push_back(E);
        alpha_vec.push_back(alphaTmp);
        beta_vec.push_back(inputs[i].beta);

        lde_vec.push_back(lde);
        batch_stride_e_vec.push_back(batch_stride_e);
        gradient_vec.push_back(gradient);
    }

    bool strided_batch = true;
    bool grouped_gemm  = true;

    bool swizzleA = orderA != HIPBLASLT_ORDER_COL && orderA != HIPBLASLT_ORDER_ROW;
    bool swizzleB = orderB != HIPBLASLT_ORDER_COL && orderB != HIPBLASLT_ORDER_ROW;

    std::vector<RocblasltContractionProblem> problems;
    for(int i = 0; i < m.size(); i++)
    {
        const int64_t iIdx = std::min<int64_t>(i, static_cast<int64_t>(rocEpilogue.size()) - 1);
        problems.push_back(
            RocblasltContractionProblem{opA,
                                        opB,
                                        m[i],
                                        n[i],
                                        k[i],
                                        alpha_vec[i],
                                        type_a,
                                        A_vec[i],
                                        nullptr,
                                        lda[i],
                                        strideA[i],
                                        0, // batch_offset_a
                                        type_b,
                                        B_vec[i],
                                        nullptr,
                                        ldb[i],
                                        strideB[i],
                                        0, // batch_offset_b
                                        beta_vec[i],
                                        type_c,
                                        C_vec[i],
                                        nullptr,
                                        ldc[i],
                                        strideC[i],
                                        0, // batch_offset_c
                                        type_d,
                                        D_vec[i],
                                        nullptr,
                                        ldd[i],
                                        strideD[i],
                                        0, // batch_offset_d
                                        E_vec[i],
                                        nullptr,
                                        lde_vec[i],
                                        batch_stride_e_vec[i],
                                        b[i],
                                        strided_batch,
                                        grouped_gemm,
                                        gradient_vec[i],
                                        compute_type,
                                        HIPBLASLT_DATATYPE_INVALID,
                                        bias_vec[i],
                                        scaleA_vec[i],
                                        scaleB_vec[i],
                                        scaleC_vec[i],
                                        scaleD_vec[i],
                                        scaleE_vec[i],
                                        scaleAlpha_vec[i],
                                        static_cast<RocblasltContractionProblem::ScalingFormat>(
                                            rocEpilogue[iIdx].scaling_a_type),
                                        static_cast<RocblasltContractionProblem::ScalingFormat>(
                                            rocEpilogue[iIdx].scaling_b_type),
                                        bias_type_vec[i],
                                        aux_type_vec[i],
                                        epilogue_vec[i],
                                        amaxD_vec[i],
                                        nullptr,
                                        0,
                                        rocEpilogue[iIdx].act0,
                                        rocEpilogue[iIdx].act1,
                                        0,
                                        // GSU region, per problem and null past
                                        // the last slot; Stream-K is bound per
                                        // stream in makeArgument().
                                        handle->gsuFlagsForProblem(i),
                                        swizzleA,
                                        swizzleB,
                                        hipblasLtBatchMode_t::HIPBLASLT_BATCH_MODE_STRIDED,
                                        0,
                                        0, // streamk_tile_scheduling_ext: OFF (matches struct default)
                                        effective_sm_count_target(handle, nullptr, nullptr),
                                        effective_uniform_summation_order(handle, nullptr)});
        problems.back().int4EncodingA = int4EncA;
        problems.back().deviceScalarAlpha = deviceScalarAlpha;
    }
    return groupedGemmCreate(problems, gemmData, gemmCount);
}

rocblaslt_status
    rocblaslt_groupedgemm_create_cpp(const rocblaslt_handle                        handle,
                                     std::vector<int64_t>&                         m,
                                     std::vector<int64_t>&                         n,
                                     std::vector<int64_t>&                         b,
                                     std::vector<int64_t>&                         k,
                                     std::vector<int64_t>&                         lda,
                                     std::vector<int64_t>&                         ldb,
                                     std::vector<int64_t>&                         ldc,
                                     std::vector<int64_t>&                         ldd,
                                     std::vector<int64_t>&                         strideA,
                                     std::vector<int64_t>&                         strideB,
                                     std::vector<int64_t>&                         strideC,
                                     std::vector<int64_t>&                         strideD,
                                     std::vector<rocblaslt::RocGemmEpilogueV2>&    epilogue,
                                     std::vector<rocblaslt::RocGemmInputsV2>&      inputs,
                                     std::vector<rocblaslt::RocGemmProblemTypeV2>& problemtype,
                                     std::shared_ptr<void>&                        gemmData,
                                     size_t&                                       gemmCount)
{
    if(problemtype.size() != 1)
    {
        log_error(__func__, "Currently only supports same problem type for grouped gemm.");
        return rocblaslt_status_invalid_value;
    }
    return rocblaslt_groupedgemm_create_cpp_impl_2(handle,
                                                   m,
                                                   n,
                                                   b,
                                                   k,
                                                   lda,
                                                   ldb,
                                                   ldc,
                                                   ldd,
                                                   strideA,
                                                   strideB,
                                                   strideC,
                                                   strideD,
                                                   epilogue,
                                                   inputs,
                                                   problemtype,
                                                   gemmData,
                                                   gemmCount);
}

rocblaslt_status
    rocblaslt_groupedgemm_create_cpp(const rocblaslt_handle                        handle,
                                     std::vector<rocblaslt_matmul_desc>&           matmul_descr,
                                     std::vector<const void*>&                     alpha,
                                     std::vector<const void*>&                     A,
                                     std::vector<rocblaslt_matrix_layout>&         matA,
                                     std::vector<const void*>&                     B,
                                     std::vector<rocblaslt_matrix_layout>&         matB,
                                     std::vector<const void*>&                     beta,
                                     std::vector<const void*>&                     C,
                                     std::vector<rocblaslt_matrix_layout>&         matC,
                                     std::vector<void*>&                           D,
                                     std::vector<rocblaslt_matrix_layout>&         matD,
                                     std::vector<rocblaslt::RocGemmProblemTypeV2>& problemtype,
                                     std::shared_ptr<void>&                        gemmData,
                                     size_t&                                       gemmCount)
{
    for(int i = 0; i < matmul_descr.size(); i++)
    {
        // Check if handle is valid
        if(matmul_descr[i] == nullptr || matA[i] == nullptr || matB[i] == nullptr
           || matC[i] == nullptr || matD[i] == nullptr)
        {
            log_error(__func__, "invalid handle pointer");
            return rocblaslt_status_invalid_handle;
        }

        if(matC[i]->type != matD[i]->type || matA[0]->type != matA[i]->type
           || matB[0]->type != matB[i]->type || matC[0]->type != matC[i]->type)
        {
            log_error(__func__, "invalid  matrix datatype");
            return rocblaslt_status_type_mismatch;
        }

        RocblasltFusionInfo fused_info;
        if(rocblaslt_resolve_fused_a2a(*matmul_descr[i], fused_info) || fused_info.misattached)
        {
            log_error(__func__, "fused all-to-all is not available through the extension GEMM API");
            return rocblaslt_status_invalid_value;
        }
    }

    return rocblaslt_groupedgemm_create_cpp_impl(handle,
                                                 matmul_descr,
                                                 A,
                                                 B,
                                                 C,
                                                 D,
                                                 matA,
                                                 matB,
                                                 matC,
                                                 matD,
                                                 alpha,
                                                 beta,
                                                 problemtype,
                                                 gemmData,
                                                 gemmCount);
}

rocblaslt_status rocblaslt_run_cpp(rocblaslt_handle       handle,
                                   rocblaslt::RocGemmType gemmType,
                                   std::shared_ptr<void>  gemmData,
                                   hipStream_t            stream,
                                   hipEvent_t             start,
                                   hipEvent_t             stop)
{
    return runKernelFromInvocation(handle, gemmType, gemmData, stream, start, stop);
}

rocblaslt_status rocblaslt_run_user_args_cpp(rocblaslt_handle       handle,
                                             rocblaslt::RocGemmType gemmType,
                                             std::shared_ptr<void>  gemmData,
                                             void*                  deviceUserArgs,
                                             hipStream_t            stream)
{
    return runKernelFromNewDeviceUserArguments(handle, gemmType, gemmData, deviceUserArgs, stream);
}

rocblaslt_status rocblaslt_run_user_args_cpp(rocblaslt_handle             handle,
                                             rocblaslt::RocGemmType       gemmType,
                                             size_t                       gemmCount,
                                             std::shared_ptr<void>        gemmData,
                                             const rocblaslt_matmul_algo& algo,
                                             void*                        deviceUserArgs,
                                             void*                        workspace,
                                             hipStream_t                  stream)
{
    return runKernelFromDeviceUserArguments(
        handle, gemmType, gemmCount, gemmData, algo, deviceUserArgs, workspace, stream);
}

rocblaslt_status rocblaslt_get_default_user_args(rocblaslt_handle       handle,
                                                 rocblaslt::RocGemmType gemmType,
                                                 std::shared_ptr<void>  gemmData,
                                                 void*                  hostDeviceUserArgs)
{
    return getDeviceUserArgumentsValuesFromContractionProblem(
        handle, gemmType, gemmData, hostDeviceUserArgs);
}

rocblaslt_status rocblaslt_makeArgument_cpp(rocblaslt_handle              handle,
                                            const rocblaslt::RocGemmType  gemmType,
                                            const rocblaslt_matmul_algo&  algo,
                                            const rocblaslt::RocTuningV2* tuning,
                                            void*                         workspace,
                                            size_t                        workspaceSizeInBytes,
                                            bool                          useUserArgs,
                                            hipStream_t                   stream,
                                            std::shared_ptr<void>         gemmData)
{
    return makeArgument(handle,
                        gemmType,
                        algo,
                        tuning,
                        workspace,
                        clampWorkspaceSize(__func__, workspaceSizeInBytes),
                        useUserArgs,
                        stream,
                        gemmData);
}

std::string rocblaslt_get_kernel_name_from_data_cpp(rocblaslt_handle             handle,
                                                    const rocblaslt::RocGemmType gemmType,
                                                    std::shared_ptr<void>        gemmData)
{
    return getKernelNameFromData(handle, gemmType, gemmData);
}

std::string rocblaslt_get_solution_name_from_data_cpp(rocblaslt_handle             handle,
                                                      const rocblaslt::RocGemmType gemmType,
                                                      std::shared_ptr<void>        gemmData)
{
    return getSolutionNameFromData(handle, gemmType, gemmData);
}

std::string rocblaslt_get_kernel_name_from_algo(rocblaslt_handle             handle,
                                                const rocblaslt_matmul_algo& algo)
{
    return getKernelNameFromAlgoIndex(handle, algo);
}

std::string rocblaslt_get_solution_name_from_algo(rocblaslt_handle             handle,
                                                  const rocblaslt_matmul_algo& algo)
{
    return getSolutionNameFromAlgoIndex(handle, algo);
}

uint64_t rocblaslt_get_solution_uid_from_algo(rocblaslt_handle             handle,
                                              const rocblaslt_matmul_algo& algo)
{
    // An algo from an older build, or one built by writing only bytes 0-3,
    // records no UID, so its index is looked up. So is a registered local
    // kernel's, which can give up the UID an earlier algo stored.
    if(TensileLite::isLocalKernelIndex(rocblaslt::algo::buildIndex(algo)))
        return getSolutionUidFromAlgoIndex(handle, algo);
    if(const uint64_t stored = rocblaslt::algo::uid(algo))
        return stored;
    return getSolutionUidFromAlgoIndex(handle, algo);
}
