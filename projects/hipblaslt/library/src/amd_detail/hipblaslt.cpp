/*******************************************************************************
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
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 *
 *******************************************************************************/

#include "hipblaslt/hipblaslt.h"
#include "UserDrivenTuningParser.hpp"
#include "check_numerics_matrix.hpp"
#include "emulation.hpp"
#include "exceptions.hpp"
#include "handle.h"
#include "rocblaslt_refused_frees.hpp"
#include "hipblaslt/hipblaslt-ext-op.h"
#include "hipblaslt_internal.hpp"
#include "rocblaslt_fused_a2a_peers.hpp"
#include "rocblaslt_mat_utils.hpp"
#include "status.h"
#include "utility.hpp" /* fixedPointEmulatedComputeDataType */

#include <atomic>
#include <cstdint>
#include <hip/hip_runtime_api.h>
#include <iostream>
#include <memory>
#include <rocblaslt.h>
#include <stdio.h>
#include <stdlib.h>
#include <string>
#include <utility>
#include <vector>

#include "Debug.hpp"

#define TO_STR2(x) #x
#define TO_STR(x) TO_STR2(x)

hipblasStatus_t RocBlasLtStatusToHIPStatus(rocblaslt_status_ status)
{
    switch(status)
    {
    case rocblaslt_status_success:
        return HIPBLAS_STATUS_SUCCESS;
    case rocblaslt_status_invalid_handle:
        return HIPBLAS_STATUS_NOT_INITIALIZED;
    case rocblaslt_status_not_implemented:
        return HIPBLAS_STATUS_INTERNAL_ERROR;
    case rocblaslt_status_invalid_pointer:
        return HIPBLAS_STATUS_INVALID_VALUE;
    case rocblaslt_status_invalid_size:
        return HIPBLAS_STATUS_INVALID_VALUE;
    case rocblaslt_status_memory_error:
        return HIPBLAS_STATUS_ALLOC_FAILED;
    case rocblaslt_status_internal_error:
        return HIPBLAS_STATUS_INTERNAL_ERROR;
    case rocblaslt_status_invalid_value:
        return HIPBLAS_STATUS_INVALID_VALUE;
    case rocblaslt_status_arch_mismatch:
        return HIPBLAS_STATUS_ARCH_MISMATCH;
    case rocblaslt_status_not_supported:
        return HIPBLAS_STATUS_NOT_SUPPORTED;
    default:
        throw HIPBLAS_STATUS_INVALID_ENUM;
    }
}

hipblasStatus_t refuse_unsupported_order(const char*      caller,
                                         hipblasLtOrder_t orderA,
                                         hipblasLtOrder_t orderB,
                                         hipblasLtOrder_t orderC,
                                         hipblasLtOrder_t orderD)
{
    const hipblasLtOrder_t orders[] = {orderA, orderB, orderC, orderD};
    const char* const      names[]  = {"A", "B", "C", "D"};
    for(int i = 0; i < 4; ++i)
    {
        if(orders[i] == HIPBLASLT_ORDER_ROW)
        {
            log_error(caller,
                      "HIPBLASLT_ORDER_ROW is not supported by this API; hipblasLtMatmul "
                      "accepts it for A and B, and hipblasLtMatrixTransform accepts it",
                      "matrix",
                      names[i]);
            return HIPBLAS_STATUS_NOT_SUPPORTED;
        }
    }
    // The kernels write D, and read C, column-major only. Swizzled orders exist for A and B.
    for(int i = 2; i < 4; ++i)
    {
        if(orders[i] != HIPBLASLT_ORDER_COL)
        {
            log_error(caller,
                      "C and D must be HIPBLASLT_ORDER_COL",
                      "matrix",
                      names[i],
                      "order",
                      int(orders[i]));
            return HIPBLAS_STATUS_NOT_SUPPORTED;
        }
    }
    return HIPBLAS_STATUS_SUCCESS;
}

hipblasStatus_t refuse_unsupported_order(const char*             caller,
                                         rocblaslt_matrix_layout matA,
                                         rocblaslt_matrix_layout matB,
                                         rocblaslt_matrix_layout matC,
                                         rocblaslt_matrix_layout matD)
{
    // A null layout is reported by the caller's own validation.
    for(auto mat : {matA, matB, matC, matD})
        if(!mat)
            return HIPBLAS_STATUS_SUCCESS;

    return refuse_unsupported_order(caller, matA->order, matB->order, matC->order, matD->order);
}

bool gemm_pointers_missing(int64_t                m,
                           int64_t                n,
                           int64_t                k,
                           int64_t                batchCount,
                           bool                   grouped,
                           rocblaslt_compute_type computeType,
                           hipDataType            scaleType,
                           hipDataType            typeA,
                           rocblaslt_pointer_mode pointerMode,
                           const void*            alpha,
                           const void*            beta,
                           const void*            A,
                           const void*            B,
                           const void*            C,
                           const void*            D)
{
    // validateMatmulArgs returns early for an empty problem, before it checks pointers.
    if(!m || !batchCount)
        return false;
    if(!beta)
        return true;
    // After validateMatmulArgs, groupedGemmCreate requires every pointer of a GEMM with n > 0,
    // and gemmCreate requires alpha, C, and D whatever n and k are, and A and B unless a host
    // alpha of 0 makes them unused.
    if(grouped)
        return n && (!alpha || !A || !B || !C || !D);
    return !alpha || !C || !D
           || alphaForbidsNullAB(
               alphaBetaScalarType(scaleType, computeType, typeA), pointerMode, alpha, A, B);
}

bool gemm_pointers_missing(bool                    grouped,
                           rocblaslt_matmul_desc   desc,
                           rocblaslt_matrix_layout matA,
                           rocblaslt_matrix_layout matB,
                           rocblaslt_matrix_layout matC,
                           rocblaslt_matrix_layout matD,
                           const void*             alpha,
                           const void*             beta,
                           const void*             A,
                           const void*             B,
                           const void*             C,
                           const void*             D)
{
    if(!desc || !matA || !matB || !matC || !matD)
        return true;
    return gemm_pointers_missing(matD->m,
                                 matD->n,
                                 desc->op_A == HIPBLAS_OP_N ? matA->n : matA->m,
                                 matA->batch_count,
                                 grouped,
                                 desc->compute_type,
                                 desc->scale_type,
                                 matA->type,
                                 desc->pointermode,
                                 alpha,
                                 beta,
                                 A,
                                 B,
                                 C,
                                 D);
}

namespace
{
    // The arguments rocblaslt_matmul checks before anything else. A missing one keeps its
    // usual status rather than being reported as an unsupported order.
    bool matmul_arguments_present(hipblasLtHandle_t       handle,
                                  hipblasLtMatmulDesc_t   matmulDesc,
                                  const void*             alpha,
                                  const void*             A,
                                  hipblasLtMatrixLayout_t matA,
                                  const void*             B,
                                  hipblasLtMatrixLayout_t matB,
                                  const void*             beta,
                                  const void*             C,
                                  hipblasLtMatrixLayout_t matC,
                                  void*                   D,
                                  hipblasLtMatrixLayout_t matD,
                                  void*                   workspace,
                                  size_t                  workspaceSizeInBytes)
    {
        if(!handle || !matmulDesc || !matA || !matB || !matC || !matD || !alpha || !beta || !C || !D
           || (!workspace && workspaceSizeInBytes > 0))
            return false;
        auto desc = (rocblaslt_matmul_desc)matmulDesc;
        return !alphaForbidsNullAB(alphaBetaScalarType(desc->scale_type,
                                                       desc->compute_type,
                                                       ((rocblaslt_matrix_layout)matA)->type),
                                   desc->pointermode,
                                   alpha,
                                   A,
                                   B);
    }

    // The arguments rocblaslt_matmul_algo_get_heuristic checks before anything else.
    bool heuristic_arguments_present(hipblasLtHandle_t           handle,
                                     hipblasLtMatmulDesc_t       matmulDesc,
                                     hipblasLtMatmulPreference_t pref,
                                     int                         requestedAlgoCount,
                                     int*                        returnAlgoCount)
    {
        return handle && matmulDesc && pref && returnAlgoCount && requestedAlgoCount >= 1;
    }

    /********************************************************************************
     * Row-major A and B for hipblasLtMatmul and hipblasLtMatmulAlgoGetHeuristic.
     *
     * The kernels read every matrix as column-major. A row-major r x c matrix with
     * leading dimension ld has the same bytes as a column-major c x r matrix with the
     * same ld, so a row-major A or B becomes its column-major transpose with its op
     * flipped. D is not rewritten, so C and D must be column-major. The heuristic and
     * matmul rewrite the same way, so an algo from one is valid for the other.
     *******************************************************************************/
    struct ColumnMajorProblem
    {
        _rocblaslt_matmul_desc   desc;
        _rocblaslt_matrix_layout a, b;
    };

    // Only called for HIPBLAS_OP_N and HIPBLAS_OP_T; rewrite_row_major refuses the rest.
    hipblasOperation_t flip(hipblasOperation_t op)
    {
        return op == HIPBLAS_OP_N ? HIPBLAS_OP_T : HIPBLAS_OP_N;
    }

    bool is_n_or_t(hipblasOperation_t op)
    {
        return op == HIPBLAS_OP_N || op == HIPBLAS_OP_T;
    }

    void to_column_major(_rocblaslt_matrix_layout& layout)
    {
        std::swap(layout.m, layout.n);
        layout.order = HIPBLASLT_ORDER_COL;
    }

    bool is_scalar_scale(RocblasltContractionProblem::ScalingFormat format)
    {
        return format == RocblasltContractionProblem::ScalingFormat::None
               || format == RocblasltContractionProblem::ScalingFormat::Scalar;
    }

    hipblasStatus_t refuse_rewrite(const char* caller, const char* reason)
    {
        log_error(caller, "HIPBLASLT_ORDER_ROW is not supported here", "reason", reason);
        return HIPBLAS_STATUS_NOT_SUPPORTED;
    }

    // Sets `rewritten` and fills `out` when A or B is row-major. Leaves `rewritten`
    // false for an all-column-major call, a grouped call (the grouped path refuses
    // row-major itself), a null argument, or HIPBLASLT_OPERATION_INVALID (the normal
    // validation reports both).
    hipblasStatus_t rewrite_row_major(const char*             caller,
                                      rocblaslt_matmul_desc   desc,
                                      rocblaslt_matrix_layout matA,
                                      rocblaslt_matrix_layout matB,
                                      rocblaslt_matrix_layout matC,
                                      rocblaslt_matrix_layout matD,
                                      ColumnMajorProblem&     out,
                                      bool&                   rewritten)
    {
        rewritten = false;
        if(!desc || !matA || !matB || !matC || !matD)
            return HIPBLAS_STATUS_SUCCESS;
        for(auto mat : {matA, matB, matC, matD})
            if(mat->batch_mode == HIPBLASLT_BATCH_MODE_GROUPED)
                return HIPBLAS_STATUS_SUCCESS;

        const bool rowA = matA->order == HIPBLASLT_ORDER_ROW;
        const bool rowB = matB->order == HIPBLASLT_ORDER_ROW;
        const bool colC = matC->order == HIPBLASLT_ORDER_COL;
        const bool colD = matD->order == HIPBLASLT_ORDER_COL;
        if(!rowA && !rowB && colC && colD)
            return HIPBLAS_STATUS_SUCCESS;

        if(desc->op_A == HIPBLASLT_OPERATION_INVALID || desc->op_B == HIPBLASLT_OPERATION_INVALID)
            return HIPBLAS_STATUS_SUCCESS;
        // The kernels write D, and read C, column-major only. Swizzled orders exist for A and B.
        if(!colC || !colD)
        {
            log_error(caller,
                      "C and D must be HIPBLASLT_ORDER_COL",
                      "order_c",
                      int(matC->order),
                      "order_d",
                      int(matD->order));
            return HIPBLAS_STATUS_NOT_SUPPORTED;
        }
        if(!is_n_or_t(desc->op_A) || !is_n_or_t(desc->op_B))
            return refuse_rewrite(caller,
                                  "only HIPBLAS_OP_N and HIPBLAS_OP_T have a row-major equivalent");
        if(!is_scalar_scale(desc->scaleAType) || !is_scalar_scale(desc->scaleBType))
            return refuse_rewrite(caller, "block and vector scale tensors have a fixed layout");
        if(matA->type == HIP_R_4I || matB->type == HIP_R_4I)
            return refuse_rewrite(caller, "int4 weights have a fixed layout");

        out.desc.copy(*desc);
        out.desc.m_data = desc->m_data;
        out.a           = *matA;
        out.b           = *matB;
        if(rowA)
        {
            to_column_major(out.a);
            out.desc.op_A = flip(out.desc.op_A);
        }
        if(rowB)
        {
            to_column_major(out.b);
            out.desc.op_B = flip(out.desc.op_B);
        }
        rewritten = true;
        return HIPBLAS_STATUS_SUCCESS;
    }
} // namespace

/********************************************************************************
 * Fusion descriptor.
 *
 * Opaque to the caller. Its contents are read only here, in the C-API layer that
 * knows what the stages mean; rocBLASLt carries it as a forward-declared pointer.
 *******************************************************************************/
struct hipblasLtExperimentalFusionDescriptor
{
    std::vector<hipblasLtExperimentalFuseableEpilogue_t> epilogue_stages;
    std::vector<hipblasLtExperimentalFuseablePrologue_t> prologue_stages;

    // HIPBLASLT_EXPERIMENTAL_FUSEABLE_EPILOGUE_A2A_PREFIX parameters. The per-rank arrays are
    // sized by the caller's SetAttribute call; that their length is the
    // communicator's world size is checked where the communicator is visible.
    int64_t                                  a2a_extent     = 0;
    bool                                     a2a_extent_set = false;
    hipblasLtExperimentalA2ACompletionMode_t a2a_completion
        = HIPBLASLT_EXPERIMENTAL_A2A_COMPLETION_IN_KERNEL_FULL;
    uint32_t                                      comm_channel = 0;
    std::vector<void*>                            a2a_recv_ptrs;
    std::vector<hipblasLtExperimentalSdmaQueue_t> a2a_queues;

    // HIPBLASLT_EXPERIMENTAL_FUSEABLE_PROLOGUE_A2A_PREFIX parameters.
    std::vector<void*> a2a_peer_b_ptrs;
    void*              a2a_gather_buffer = nullptr;
};

namespace
{
    bool fused_epilogue_has_stage(const hipblasLtExperimentalFusionDescriptor* d,
                                  hipblasLtExperimentalFuseableEpilogue_t      e)
    {
        for(auto s : d->epilogue_stages)
            if(s == e)
                return true;
        return false;
    }

    bool fused_prologue_has_stage(const hipblasLtExperimentalFusionDescriptor* d,
                                  hipblasLtExperimentalFuseablePrologue_t      p)
    {
        for(auto s : d->prologue_stages)
            if(s == p)
                return true;
        return false;
    }

    bool fused_epilogue_stage_recognized(hipblasLtExperimentalFuseableEpilogue_t stage)
    {
        switch(stage)
        {
        case HIPBLASLT_EXPERIMENTAL_FUSEABLE_EPILOGUE_A2A_PREFIX:
            return true;
        }
        return false;
    }

    bool fused_prologue_stage_recognized(hipblasLtExperimentalFuseablePrologue_t stage)
    {
        switch(stage)
        {
        case HIPBLASLT_EXPERIMENTAL_FUSEABLE_PROLOGUE_A2A_PREFIX:
            return true;
        }
        return false;
    }

    // The collective family holds one stage and composes with nothing. Rejecting a
    // companion here rather than at launch is deliberate: the caller is asking for
    // something the API does not define, so it should learn that at the call that
    // expresses the mistake. Legalizing a combination later turns this into
    // success, which is the compatible direction.
    bool fused_epilogue_stage_composes(const hipblasLtExperimentalFusionDescriptor* desc,
                                       hipblasLtExperimentalFuseableEpilogue_t      stage)
    {
        if(desc->epilogue_stages.empty())
            return true;
        if(stage == HIPBLASLT_EXPERIMENTAL_FUSEABLE_EPILOGUE_A2A_PREFIX)
            return false;
        return !fused_epilogue_has_stage(desc, HIPBLASLT_EXPERIMENTAL_FUSEABLE_EPILOGUE_A2A_PREFIX);
    }

    // Every stage present must have the parameters it cannot run without. World
    // size is not known here, so the per-rank arrays are checked for content but
    // not length; validate_fused_a2a_launch compares both against it.
    hipblasStatus_t
        validate_fused_epilogue_contents(const hipblasLtExperimentalFusionDescriptor* desc)
    {
        if(!fused_epilogue_has_stage(desc, HIPBLASLT_EXPERIMENTAL_FUSEABLE_EPILOGUE_A2A_PREFIX))
            return HIPBLAS_STATUS_SUCCESS;

        if(!desc->a2a_extent_set || desc->a2a_recv_ptrs.empty() || desc->a2a_queues.empty())
        {
            log_error(__func__, "all-to-all stage is missing a required attribute");
            return HIPBLAS_STATUS_INVALID_VALUE;
        }

        for(size_t j = 0; j < desc->a2a_recv_ptrs.size(); ++j)
        {
            if(desc->a2a_recv_ptrs[j] == nullptr)
            {
                log_error(__func__, "null all-to-all peer-recv pointer for rank", (int)j);
                return HIPBLAS_STATUS_INVALID_VALUE;
            }
        }

        for(size_t j = 0; j < desc->a2a_queues.size(); ++j)
        {
            const hipblasLtExperimentalSdmaQueue_t& q = desc->a2a_queues[j];
            if(!rocblaslt::sdmaQueueEmpty(q)
               && (q.queueBuf == nullptr || q.rptr == nullptr || q.wptr == nullptr
                   || q.doorbell == nullptr))
            {
                log_error(__func__, "incomplete all-to-all SDMA queue for rank", (int)j);
                return HIPBLAS_STATUS_INVALID_VALUE;
            }
        }

        return HIPBLAS_STATUS_SUCCESS;
    }

    // Checked before a solution is selected and again at launch, this being the
    // first point where both the communicator and D's layout are in hand.
    //
    // The requirements that depend on the selected solution's macro tile -
    // n_shard % MT0 == 0, MT1 < 2^14, MT0/MT1 in {128, 256}, data-parallel only,
    // and no split-K - are enforced by the kernel generator as solution
    // rejections, so they become "no usable algo" rather than a return code here.
    hipblasStatus_t validate_fused_a2a_launch(rocblaslt_handle                             handle,
                                              const hipblasLtExperimentalFusionDescriptor* desc,
                                              rocblaslt_matrix_layout                      matD)
    {
        if(handle == nullptr || matD == nullptr)
            return HIPBLAS_STATUS_INVALID_VALUE;

        // Registration is optional, but it is not a fallback: an all-to-all stage
        // without a communicator is an error, not a silent unfused GEMM.
        const uint32_t world = handle->device_comm_world;
        if(world == 0)
        {
            log_error(
                __func__,
                "all-to-all stage requires hipblasLtExperimentalSetDeviceComm_v2 on this handle");
            return HIPBLAS_STATUS_INVALID_VALUE;
        }

        if(desc->comm_channel >= handle->device_comm_channels)
        {
            log_error(__func__, "comm channel out of range", (int)desc->comm_channel);
            return HIPBLAS_STATUS_INVALID_VALUE;
        }

        if(desc->a2a_recv_ptrs.size() != world || desc->a2a_queues.size() != world)
        {
            log_error(__func__, "all-to-all per-rank arrays do not have world entries");
            return HIPBLAS_STATUS_INVALID_VALUE;
        }

        if(rocblaslt::emptySdmaQueueOutside(
               desc->a2a_queues.data(), world, handle->device_comm_direct))
        {
            log_error(
                __func__,
                "empty all-to-all SDMA queue entry for a rank this rank does not write directly");
            return HIPBLAS_STATUS_INVALID_VALUE;
        }

        // The receive-buffer layout has no batch axis.
        if(matD->batch_count > 1)
        {
            log_error(__func__, "all-to-all does not support batched GEMM", matD->batch_count);
            return HIPBLAS_STATUS_INVALID_VALUE;
        }

        const int64_t am = desc->a2a_extent;
        if(am % (int64_t)world != 0)
        {
            log_error(__func__, "all-to-all extent does not divide by world", am);
            return HIPBLAS_STATUS_INVALID_VALUE;
        }
        if(am > (int64_t)matD->m)
        {
            log_error(__func__, "all-to-all extent exceeds D's free-0 extent", am);
            return HIPBLAS_STATUS_INVALID_VALUE;
        }

        // The copy moves n_shard contiguous elements per token row, so a strided
        // feature axis would ship unrelated data.
        if(matD->order != HIPBLASLT_ORDER_COL)
        {
            log_error(__func__, "all-to-all requires a unit free-0 stride on D");
            return HIPBLAS_STATUS_INVALID_VALUE;
        }

        if(matD->type != HIP_R_16BF)
        {
            log_error(__func__, "all-to-all supports a BF16 D only", (int)matD->type);
            return HIPBLAS_STATUS_NOT_SUPPORTED;
        }

        // Copy widths and pitches are expressed in the descriptor's 16-byte
        // addressing granularity and are not rounded, and its extent and pitch
        // fields are narrow: 14 bits for an extent, 19 for the source pitch.
        constexpr int64_t elemsPer16B = 16 / sizeof(hip_bfloat16);
        const int64_t     shard       = am / (int64_t)world;
        const int64_t     ldd         = matD->ld;
        if(shard % elemsPer16B != 0 || ldd % elemsPer16B != 0)
        {
            log_error(__func__, "all-to-all shard extent and ldd must be 16-byte multiples");
            return HIPBLAS_STATUS_INVALID_VALUE;
        }
        if(shard / elemsPer16B >= (int64_t{1} << 14) || ldd / elemsPer16B >= (int64_t{1} << 19))
        {
            log_error(__func__, "all-to-all shard extent or ldd exceeds the copy descriptor");
            return HIPBLAS_STATUS_INVALID_VALUE;
        }

        return HIPBLAS_STATUS_SUCCESS;
    }

    hipblasStatus_t
        validate_fused_prologue_launch(rocblaslt_handle                             handle,
                                       const hipblasLtExperimentalFusionDescriptor* desc,
                                       rocblaslt_matrix_layout                      matB,
                                       rocblaslt_matrix_layout                      matD)
    {
        if(handle == nullptr || matB == nullptr || matD == nullptr)
            return HIPBLAS_STATUS_INVALID_VALUE;

        const uint32_t world = handle->device_comm_world;
        if(world == 0)
        {
            log_error(
                __func__,
                "all-to-all stage requires hipblasLtExperimentalSetDeviceComm_v2 on this handle");
            return HIPBLAS_STATUS_INVALID_VALUE;
        }

        if(desc->comm_channel >= handle->device_comm_channels)
        {
            log_error(__func__, "comm channel out of range", (int)desc->comm_channel);
            return HIPBLAS_STATUS_INVALID_VALUE;
        }

        if(desc->a2a_peer_b_ptrs.size() != world)
        {
            log_error(__func__, "all-to-all peer-B array does not have world entries");
            return HIPBLAS_STATUS_INVALID_VALUE;
        }
        for(size_t j = 0; j < desc->a2a_peer_b_ptrs.size(); ++j)
        {
            if(j != handle->device_comm_rank && desc->a2a_peer_b_ptrs[j] == nullptr)
            {
                log_error(__func__, "null all-to-all peer-B pointer for rank", (int)j);
                return HIPBLAS_STATUS_INVALID_VALUE;
            }
        }

        if(desc->a2a_gather_buffer == nullptr)
        {
            log_error(__func__, "all-to-all prologue is missing its gather buffer");
            return HIPBLAS_STATUS_INVALID_VALUE;
        }

        if(!desc->a2a_queues.empty())
        {
            if(desc->a2a_queues.size() != world)
            {
                log_error(__func__, "all-to-all SDMA queue array does not have world entries");
                return HIPBLAS_STATUS_INVALID_VALUE;
            }
            for(size_t j = 0; j < desc->a2a_queues.size(); ++j)
            {
                const hipblasLtExperimentalSdmaQueue_t& q = desc->a2a_queues[j];
                if(j != handle->device_comm_rank
                   && (q.queueBuf == nullptr || q.rptr == nullptr || q.wptr == nullptr
                       || q.doorbell == nullptr))
                {
                    log_error(__func__, "incomplete all-to-all SDMA queue for rank", (int)j);
                    return HIPBLAS_STATUS_INVALID_VALUE;
                }
            }
        }

        if(matB->batch_count > 1 || matD->batch_count > 1)
        {
            log_error(__func__, "all-to-all does not support batched GEMM");
            return HIPBLAS_STATUS_INVALID_VALUE;
        }

        if(matB->type != HIP_R_16BF)
        {
            log_error(__func__, "all-to-all prologue supports a BF16 B only", (int)matB->type);
            return HIPBLAS_STATUS_NOT_SUPPORTED;
        }

        return HIPBLAS_STATUS_SUCCESS;
    }

    // Runs the checks a matmul carrying a fused epilogue or prologue owes before
    // it is dispatched. A descriptor with no communicating stage passes through.
    hipblasStatus_t validate_fusion_dispatch(hipblasLtHandle_t       handle,
                                             hipblasLtMatmulDesc_t   matmulDesc,
                                             hipblasLtMatrixLayout_t Bdesc,
                                             hipblasLtMatrixLayout_t Ddesc)
    {
        if(matmulDesc == nullptr)
            return HIPBLAS_STATUS_SUCCESS;

        const rocblaslt_matmul_desc desc = (rocblaslt_matmul_desc)matmulDesc;
        RocblasltFusionInfo         info;
        if(!rocblaslt_resolve_fusion(desc->fused_epilogue, desc->fused_prologue, info))
            return HIPBLAS_STATUS_SUCCESS;

        if(info.misattached)
        {
            log_error(__func__,
                      "fused stages attached through the wrong attribute, or an all-to-all on "
                      "both sides");
            return HIPBLAS_STATUS_INVALID_VALUE;
        }

        switch(info.mode)
        {
        case RocblasltFusionInfo::Mode::GemmA2A:
        {
            const hipblasStatus_t contents = validate_fused_epilogue_contents(desc->fused_epilogue);
            if(contents != HIPBLAS_STATUS_SUCCESS)
                return contents;
            return validate_fused_a2a_launch(
                (rocblaslt_handle)handle, desc->fused_epilogue, (rocblaslt_matrix_layout)Ddesc);
        }
        case RocblasltFusionInfo::Mode::A2AGemm:
            return validate_fused_prologue_launch((rocblaslt_handle)handle,
                                                  desc->fused_prologue,
                                                  (rocblaslt_matrix_layout)Bdesc,
                                                  (rocblaslt_matrix_layout)Ddesc);
        case RocblasltFusionInfo::Mode::Disabled:
            break;
        }
        return HIPBLAS_STATUS_SUCCESS;
    }
}

// The pointers alias the descriptor's own storage; they stay valid only as long as
// the descriptor does.
bool rocblaslt_resolve_fusion(const hipblasLtExperimentalFusionDescriptor* epilogue,
                              const hipblasLtExperimentalFusionDescriptor* prologue,
                              RocblasltFusionInfo&                         out)
{
    if(epilogue == nullptr && prologue == nullptr)
        return false;

    const bool gemmA2A = epilogue
                         && fused_epilogue_has_stage(
                             epilogue, HIPBLASLT_EXPERIMENTAL_FUSEABLE_EPILOGUE_A2A_PREFIX);
    const bool a2aGemm = prologue
                         && fused_prologue_has_stage(
                             prologue, HIPBLASLT_EXPERIMENTAL_FUSEABLE_PROLOGUE_A2A_PREFIX);

    out.misattached = (epilogue && !epilogue->prologue_stages.empty())
                      || (prologue && !prologue->epilogue_stages.empty()) || (gemmA2A && a2aGemm);
    out.mode = a2aGemm   ? RocblasltFusionInfo::Mode::A2AGemm
               : gemmA2A ? RocblasltFusionInfo::Mode::GemmA2A
                         : RocblasltFusionInfo::Mode::Disabled;

    const hipblasLtExperimentalFusionDescriptor* desc
        = a2aGemm || epilogue == nullptr ? prologue : epilogue;
    out.a2aSdmaQueues     = desc->a2a_queues.empty() ? nullptr : desc->a2a_queues.data();
    out.a2aRecvPtrs       = desc->a2a_recv_ptrs.empty() ? nullptr : desc->a2a_recv_ptrs.data();
    out.a2aPeerBPtrs      = desc->a2a_peer_b_ptrs.empty() ? nullptr : desc->a2a_peer_b_ptrs.data();
    out.a2aPeerBCount     = desc->a2a_peer_b_ptrs.size();
    out.a2aGatherBuffer   = desc->a2a_gather_buffer;
    out.a2aExtent         = desc->a2a_extent;
    out.a2aCompletionMode = desc->a2a_completion;
    out.commChannel       = desc->comm_channel;
    return true;
}

rocblaslt_status rocblaslt_validate_fusion_dispatch(rocblaslt_handle        handle,
                                                    rocblaslt_matmul_desc   matmulDesc,
                                                    rocblaslt_matrix_layout matB,
                                                    rocblaslt_matrix_layout matD)
{
    return validate_fusion_dispatch((hipblasLtHandle_t)handle,
                                    (hipblasLtMatmulDesc_t)matmulDesc,
                                    (hipblasLtMatrixLayout_t)matB,
                                    (hipblasLtMatrixLayout_t)matD)
                   == HIPBLAS_STATUS_SUCCESS
               ? rocblaslt_status_success
               : rocblaslt_status_invalid_value;
}

namespace
{
    // Buffers whose free HIP refused because a stream capture was in progress, at a
    // point where no handle can own them: the rollback hipFree in hipblasLtCreate,
    // and the handle's setup frees of its optional buffers (check-numerics flag,
    // mirror, adaptive SM probe). HIP accepts the same free once the capture ends,
    // so each later hipblasLtCreate, and hipblasLtDestroy of a non-null handle,
    // makes one best-effort pass over them. The slots are a fixed array of
    // lock-free atomics, so keeping or retrying a buffer never allocates, locks or
    // throws, and no failure can lose a buffer already kept.
    // They need no cleanup: nothing may call hipFree at unload, when HIP may
    // already be shut down. hipblaslt.h and the fault helper rely on the capacity.
    constexpr size_t c_pendingRollbackSlots = 32;
    static_assert(std::atomic<void*>::is_always_lock_free);
    std::atomic<void*> pendingRollbackFrees[c_pendingRollbackSlots] = {};

    // Marks a slot whose buffer a retry is freeing. hipMalloc returns memory
    // aligned for any type, so it can't return this odd value. A host object's
    // address wouldn't do: on Windows, device addresses come from a GPU address
    // space that need not be the process's CPU address space. It's a function
    // rather than a constant so that it has its value during static initialization.
    void* retrying() noexcept
    {
        return reinterpret_cast<void*>(std::uintptr_t{1});
    }

    // A pinned host buffer's slot holds its address with this bit set, so the
    // retry frees it with hipHostFree. The tag needs only bits 0 and 1 of a buffer
    // clear: hipHostMalloc documents a 4 KB allocation granularity, and hipMalloc
    // returns aligned memory. hipblaslt_keep_refused_free rejects any pointer with
    // either bit set, which then leaks with a log line. A tagged address is even,
    // so it can't equal the odd retrying() marker.
    constexpr std::uintptr_t c_hostFreeTag = 2;

    // Best-effort: it never changes the caller's status. A retry claims a slot
    // before freeing its buffer, so two threads retrying at once never free the
    // same buffer, and no lock is held during hipFree. A buffer HIP refuses again
    // goes back in its slot; any other error drops it, so a bad pointer can't stay
    // forever.
    void retryPendingRollbackFrees() noexcept
    {
        for(auto& slot : pendingRollbackFrees)
        {
            void* entry = slot.load();
            if(entry == nullptr || entry == retrying()
               || !slot.compare_exchange_strong(entry, retrying()))
                continue;
            const auto       address = reinterpret_cast<std::uintptr_t>(entry);
            const bool       host    = (address & c_hostFreeTag) != 0;
            void* const      buffer  = reinterpret_cast<void*>(address & ~c_hostFreeTag);
            const hipError_t e       = host ? hipHostFree(buffer) : hipFree(buffer);
            slot.store(e == hipErrorStreamCaptureUnsupported ? entry : nullptr);
            if(e != hipSuccess && e != hipErrorStreamCaptureUnsupported)
            {
                try
                {
                    log_error("hipblasLt",
                              host ? "hipHostFree(refused buffer)" : "hipFree(refused buffer)",
                              hipGetErrorString(e),
                              "hipError",
                              int(e));
                }
                catch(...)
                {
                }
            }
        }
    }
} // namespace

bool hipblaslt_keep_refused_free(void* buffer, bool host) noexcept
{
    const auto address = reinterpret_cast<std::uintptr_t>(buffer);
    if(buffer == nullptr || (address & (c_hostFreeTag | 1)) != 0)
        return false;
    void* const entry = reinterpret_cast<void*>(host ? address | c_hostFreeTag : address);
    for(auto& slot : pendingRollbackFrees)
    {
        void* empty = nullptr;
        if(slot.compare_exchange_strong(empty, entry))
            return true;
    }
    return false;
}

extern "C" {

#define RETURN_IF_HIPBLASLT_ERROR(INPUT_STATUS_FOR_CHECK)              \
    {                                                                  \
        hipblasStatus_t TMP_STATUS_FOR_CHECK = INPUT_STATUS_FOR_CHECK; \
        if(TMP_STATUS_FOR_CHECK != HIPBLAS_STATUS_SUCCESS)             \
        {                                                              \
            return TMP_STATUS_FOR_CHECK;                               \
        }                                                              \
    }

#define RETURN_IF_ROCBLASLT_ERROR(INPUT_STATUS_FOR_CHECK)               \
    {                                                                   \
        rocblaslt_status TMP_STATUS_FOR_CHECK = INPUT_STATUS_FOR_CHECK; \
        if(TMP_STATUS_FOR_CHECK != rocblaslt_status_success)            \
        {                                                               \
            return RocBlasLtStatusToHIPStatus(TMP_STATUS_FOR_CHECK);    \
        }                                                               \
    }

// Logs a failed HIP call and converts its error to the status the public function returns.
static hipblasStatus_t
    hip_error_to_hipblas_status(const char* caller, const char* call, hipError_t e)
{
    // The log stream can throw (HIPBLASLT_LOG_FILE is opened with exceptions on),
    // and that must not skip the caller's cleanup or replace the HIP status.
    try
    {
        log_error(caller, call, hipGetErrorString(e), "hipError", int(e));
    }
    catch(...)
    {
    }
    return RocBlasLtStatusToHIPStatus(get_rocblaslt_status_for_hip_status(e));
}

hipblasStatus_t hipblasLtCreate(hipblasLtHandle_t* handle)
try
{
    rocblaslt::Debug::Instance().markerStart("hipblasLtCreate");

    // Check if handle is valid
    if(handle == nullptr)
    {
        rocblaslt::Debug::Instance().markerStop();
        return HIPBLAS_STATUS_INVALID_VALUE;
    }
    *handle = nullptr;
    retryPendingRollbackFrees();

    // Two flag regions with different shapes: GSU reduction keeps the large
    // per-problem buffer it has always had, Stream-K gets a small one that can
    // afford a private region per stream. Both are allocated here so that no
    // matmul path allocates device memory, which would break hipGraph capture.
    // The deleter can run while an exception unwinds, so it must not throw. A free
    // HIP refuses because a capture started meanwhile is kept for a later call,
    // unless every slot is in use; then the buffer leaks, as other failures do.
    auto freeDevice = [](void* p) {
        if(hipError_t e = hipFree(p); e != hipSuccess)
        {
            const bool kept
                = e == hipErrorStreamCaptureUnsupported && hipblaslt_keep_refused_free(p, false);
            try
            {
                log_error("hipblasLtCreate",
                          kept ? "hipFree during cleanup (kept for a later retry)"
                               : "hipFree during cleanup (buffer leaked)",
                          hipGetErrorString(e),
                          "hipError",
                          int(e));
            }
            catch(...)
            {
            }
        }
    };
    std::unique_ptr<void, decltype(freeDevice)> d_Synchronizer(nullptr, freeDevice);
    std::unique_ptr<void, decltype(freeDevice)> d_StreamKFlags(nullptr, freeDevice);
    constexpr size_t gsuBytes = _rocblaslt_handle::c_syncGsuTotalElements * sizeof(int);
    constexpr size_t skBytes  = _rocblaslt_handle::c_syncSkTotalElements * sizeof(int);

    auto fail = [](hipblasStatus_t status) {
        rocblaslt::Debug::Instance().markerStop();
        return status;
    };
    void* p = nullptr;
    if(hipError_t e = hipMalloc(&p, gsuBytes); e != hipSuccess)
        return fail(hip_error_to_hipblas_status(__func__, "hipMalloc(Synchronizer)", e));
    d_Synchronizer.reset(p);
    if(hipError_t e = hipMemset(d_Synchronizer.get(), 0, gsuBytes); e != hipSuccess)
        return fail(hip_error_to_hipblas_status(__func__, "hipMemset(Synchronizer)", e));
    p = nullptr;
    if(hipError_t e = hipMalloc(&p, skBytes); e != hipSuccess)
        return fail(hip_error_to_hipblas_status(__func__, "hipMalloc(StreamKFlags)", e));
    d_StreamKFlags.reset(p);
    if(hipError_t e = hipMemset(d_StreamKFlags.get(), 0, skBytes); e != hipSuccess)
        return fail(hip_error_to_hipblas_status(__func__, "hipMemset(StreamKFlags)", e));

    int deviceId;
    if(hipError_t e = hipGetDevice(&deviceId); e != hipSuccess)
        return fail(hip_error_to_hipblas_status(__func__, "hipGetDevice", e));

    hipblasStatus_t retval
        = RocBlasLtStatusToHIPStatus(rocblaslt_create((rocblaslt_handle*)handle));
    if(retval != HIPBLAS_STATUS_SUCCESS)
        return fail(retval);
    (*(rocblaslt_handle*)handle)->Synchronizer = d_Synchronizer.release();
    (*(rocblaslt_handle*)handle)->StreamKFlags = d_StreamKFlags.release();
    rocblaslt::Debug::Instance().markerStop();
    return retval;
}
catch(...)
{
    rocblaslt::Debug::Instance().markerStop();
    return exception_to_hipblas_status();
}

hipblasStatus_t hipblasLtDestroy(const hipblasLtHandle_t handle)
try
{
    rocblaslt::Debug::Instance().markerStart("hipblasLtDestroy");
    // HIP refuses hipFree while a stream capture is in progress and accepts the
    // same free once the capture ends. After such a refusal the handle is kept,
    // still owning every buffer it couldn't free for any reason, and
    // HIPBLAS_STATUS_NOT_SUPPORTED tells the caller to destroy it again later. Only
    // freed buffers are cleared. Without a refusal the handle is destroyed, and a
    // buffer that failed to free for another reason stays allocated.
    hipblasStatus_t freeStatus     = HIPBLAS_STATUS_SUCCESS;
    bool            captureRefused = false;
    auto            freed          = [&, func = __func__](hipError_t e, const char* call) {
        if(e == hipSuccess)
            return true;
        const auto status = hip_error_to_hipblas_status(func, call, e);
        if(e == hipErrorStreamCaptureUnsupported)
            captureRefused = true;
        else if(freeStatus == HIPBLAS_STATUS_SUCCESS)
            freeStatus = status;
        return false;
    };
    if(handle != nullptr)
    {
        retryPendingRollbackFrees();
        auto h = (rocblaslt_handle)handle;
        for(auto [buffer, call] : {std::pair{&h->Synchronizer, "hipFree(Synchronizer)"},
                                   std::pair{&h->StreamKFlags, "hipFree(StreamKFlags)"}})
        {
            if(*buffer != nullptr && freed(hipFree(*buffer), call))
                *buffer = nullptr;
        }
        if(captureRefused)
        {
            rocblaslt::Debug::Instance().markerStop();
            return HIPBLAS_STATUS_NOT_SUPPORTED;
        }
    }

    // rocblaslt_destroy applies the same rule to the optional buffers.
    auto status = RocBlasLtStatusToHIPStatus(rocblaslt_destroy((const rocblaslt_handle)handle));
    rocblaslt::Debug::Instance().markerStop();
    if(status == HIPBLAS_STATUS_NOT_SUPPORTED || freeStatus == HIPBLAS_STATUS_SUCCESS)
        return status;
    return freeStatus;
}
catch(...)
{
    rocblaslt::Debug::Instance().markerStop();
    return exception_to_hipblas_status();
}

hipblasStatus_t hipblasLtSetSmCountTarget(hipblasLtHandle_t handle, int32_t smCountTarget)
try
{
    rocblaslt::Debug::Instance().markerStart("hipblasLtSetSmCountTarget");
    auto status = RocBlasLtStatusToHIPStatus(
        rocblaslt_set_sm_count_target((rocblaslt_handle)handle, smCountTarget));
    rocblaslt::Debug::Instance().markerStop();
    return status;
}
catch(...)
{
    return exception_to_hipblas_status();
}

hipblasStatus_t hipblasLtGetSmCountTarget(hipblasLtHandle_t handle, int32_t* smCountTarget)
try
{
    rocblaslt::Debug::Instance().markerStart("hipblasLtGetSmCountTarget");
    auto status = RocBlasLtStatusToHIPStatus(
        rocblaslt_get_sm_count_target((rocblaslt_handle)handle, smCountTarget));
    rocblaslt::Debug::Instance().markerStop();
    return status;
}
catch(...)
{
    return exception_to_hipblas_status();
}

hipblasStatus_t hipblasLtSetUniformSummationOrder(hipblasLtHandle_t handle,
                                                  int32_t           uniformSummationOrder)
try
{
    rocblaslt::Debug::Instance().markerStart("hipblasLtSetUniformSummationOrder");
    auto status = RocBlasLtStatusToHIPStatus(
        rocblaslt_set_uniform_summation_order((rocblaslt_handle)handle, uniformSummationOrder));
    rocblaslt::Debug::Instance().markerStop();
    return status;
}
catch(...)
{
    return exception_to_hipblas_status();
}

hipblasStatus_t hipblasLtGetUniformSummationOrder(hipblasLtHandle_t handle,
                                                  int32_t*          uniformSummationOrder)
try
{
    rocblaslt::Debug::Instance().markerStart("hipblasLtGetUniformSummationOrder");
    auto status = RocBlasLtStatusToHIPStatus(
        rocblaslt_get_uniform_summation_order((rocblaslt_handle)handle, uniformSummationOrder));
    rocblaslt::Debug::Instance().markerStop();
    return status;
}
catch(...)
{
    return exception_to_hipblas_status();
}

hipblasStatus_t hipblasLtCheckNumericsDrain(hipblasLtHandle_t handle, uint32_t* first_nan_call_id)
try
{
    if(handle == nullptr)
        return HIPBLAS_STATUS_NOT_INITIALIZED;
    const uint32_t first_nan = hipblaslt_check_numerics_drain_handle((rocblaslt_handle)handle);
    if(first_nan_call_id)
        *first_nan_call_id = first_nan;
    return HIPBLAS_STATUS_SUCCESS;
}
catch(...)
{
    return exception_to_hipblas_status();
}

hipblasStatus_t hipblasLtMatrixLayoutCreate(hipblasLtMatrixLayout_t* matDescr,
                                            hipDataType              valueType,
                                            uint64_t                 rows,
                                            uint64_t                 cols,
                                            int64_t                  ld)
try
{
    rocblaslt::Debug::Instance().markerStart("hipblasLtMatrixLayoutCreate");
    auto status = RocBlasLtStatusToHIPStatus(rocblaslt_matrix_layout_create(
        (rocblaslt_matrix_layout*)matDescr, valueType, rows, cols, ld));
    rocblaslt::Debug::Instance().markerStop();
    return status;
}
catch(...)
{
    return exception_to_hipblas_status();
}

hipblasStatus_t hipblasLtGroupedMatrixLayoutCreate(hipblasLtMatrixLayout_t* matLayout,
                                                   hipDataType              type,
                                                   int                      groupCount,
                                                   const void*              rowsArray,
                                                   const void*              colsArray,
                                                   const void*              ldArray)
try
{
    rocblaslt::Debug::Instance().markerStart("hipblasLtGroupedMatrixLayoutCreate");
    auto status = RocBlasLtStatusToHIPStatus(
        rocblaslt_grouped_matrix_layout_create((rocblaslt_matrix_layout*)matLayout,
                                               type,
                                               groupCount,
                                               rowsArray,
                                               colsArray,
                                               ldArray));
    rocblaslt::Debug::Instance().markerStop();
    return status;
}
catch(...)
{
    return exception_to_hipblas_status();
}

hipblasStatus_t hipblasLtMatrixLayoutDestroy(const hipblasLtMatrixLayout_t descr)
try
{
    rocblaslt::Debug::Instance().markerStart("hipblasLtMatrixLayoutDestroy");
    auto status = RocBlasLtStatusToHIPStatus(
        rocblaslt_matrix_layout_destroy((const rocblaslt_matrix_layout)descr));
    rocblaslt::Debug::Instance().markerStop();
    return status;
}
catch(...)
{
    return exception_to_hipblas_status();
}

hipblasStatus_t hipblasLtMatmulDescCreate(hipblasLtMatmulDesc_t* matmulDesc,
                                          hipblasComputeType_t   computeType,
                                          hipDataType            scaleType)
try
{
    rocblaslt::Debug::Instance().markerStart("hipblasLtMatmulDescCreate");
    char* override = std::getenv("HIPBLASLT_OVERRIDE_COMPUTE_TYPE_XF32");
    if(override && (computeType == hipblasComputeType_t::HIPBLAS_COMPUTE_32F_FAST_TF32)
       && (std::string(override) != ""))
    {
        switch(std::stoi(std::string(override)))
        {
        case 0:
            computeType = hipblasComputeType_t::HIPBLAS_COMPUTE_32F;
            break;
        case 2:
            computeType = hipblasComputeType_t::HIPBLAS_COMPUTE_32F_FAST_16BF;
            break;
        case 1:
        default:
            break;
        }
    }
    auto status = RocBlasLtStatusToHIPStatus(rocblaslt_matmul_desc_create(
        (rocblaslt_matmul_desc*)matmulDesc, (rocblaslt_compute_type)computeType, scaleType));
    rocblaslt::Debug::Instance().markerStop();
    return status;
}
catch(...)
{
    return exception_to_hipblas_status();
}

hipblasStatus_t hipblasLtMatrixLayoutSetAttribute(hipblasLtMatrixLayout_t          matLayout,
                                                  hipblasLtMatrixLayoutAttribute_t attr,
                                                  const void*                      buf,
                                                  size_t                           sizeInBytes)
try
{
    rocblaslt::Debug::Instance().markerStart("hipblasLtMatrixLayoutSetAttribute");
    auto status = RocBlasLtStatusToHIPStatus(
        rocblaslt_matrix_layout_set_attribute((rocblaslt_matrix_layout)matLayout,
                                              (rocblaslt_matrix_layout_attribute)attr,
                                              buf,
                                              sizeInBytes));
    rocblaslt::Debug::Instance().markerStop();
    return status;
}
catch(...)
{
    return exception_to_hipblas_status();
}

hipblasStatus_t hipblasLtMatrixLayoutGetAttribute(hipblasLtMatrixLayout_t          matLayout,
                                                  hipblasLtMatrixLayoutAttribute_t attr,
                                                  void*                            buf,
                                                  size_t                           sizeInBytes,
                                                  size_t*                          sizeWritten)
try
{
    rocblaslt::Debug::Instance().markerStart("hipblasLtMatrixLayoutGetAttribute");
    auto status = RocBlasLtStatusToHIPStatus(
        rocblaslt_matrix_layout_get_attribute((rocblaslt_matrix_layout)matLayout,
                                              (rocblaslt_matrix_layout_attribute)attr,
                                              buf,
                                              sizeInBytes,
                                              sizeWritten));
    rocblaslt::Debug::Instance().markerStop();
    return status;
}
catch(...)
{
    return exception_to_hipblas_status();
}

hipblasStatus_t hipblasLtMatmulDescDestroy(const hipblasLtMatmulDesc_t descr)
try
{
    rocblaslt::Debug::Instance().markerStart("hipblasLtMatmulDescDestroy");
    auto status = RocBlasLtStatusToHIPStatus(
        rocblaslt_matmul_desc_destroy((const rocblaslt_matmul_desc)descr));
    rocblaslt::Debug::Instance().markerStop();
    return status;
}
catch(...)
{
    return exception_to_hipblas_status();
}

hipblasStatus_t hipblasLtMatmulDescSetAttribute(hipblasLtMatmulDesc_t           matmulDesc,
                                                hipblasLtMatmulDescAttributes_t matmulAttr,
                                                const void*                     buf,
                                                size_t                          sizeInBytes)
try
{
    rocblaslt::Debug::Instance().markerStart("hipblasLtMatmulDescSetAttribute");

    // No kernel applies an aux scale, so refuse one rather than leave E unscaled.
    if(matmulAttr == HIPBLASLT_MATMUL_DESC_EPILOGUE_AUX_SCALE_POINTER && buf != nullptr
       && sizeInBytes >= sizeof(void*))
    {
        const void* scaleAux = nullptr;
        memcpy(&scaleAux, buf, sizeof(void*));
        if(scaleAux != nullptr)
        {
            log_error(__func__,
                      "MatmulDesc: an epilogue aux scale is not supported and is not applied",
                      "attribute",
                      "HIPBLASLT_MATMUL_DESC_EPILOGUE_AUX_SCALE_POINTER",
                      "scale_aux",
                      scaleAux,
                      "size_in_bytes",
                      sizeInBytes);
            rocblaslt::Debug::Instance().markerStop();
            return HIPBLAS_STATUS_NOT_SUPPORTED;
        }
    }

    auto status = RocBlasLtStatusToHIPStatus(
        rocblaslt_matmul_desc_set_attribute((rocblaslt_matmul_desc)matmulDesc,
                                            (rocblaslt_matmul_desc_attributes)matmulAttr,
                                            buf,
                                            sizeInBytes));
    rocblaslt::Debug::Instance().markerStop();
    return status;
}
catch(...)
{
    return exception_to_hipblas_status();
}
hipblasStatus_t hipblasLtMatmulDescGetAttribute(hipblasLtMatmulDesc_t           matmulDesc,
                                                hipblasLtMatmulDescAttributes_t matmulAttr,
                                                void*                           buf,
                                                size_t                          sizeInBytes,
                                                size_t*                         sizeWritten)
try
{
    rocblaslt::Debug::Instance().markerStart("hipblasLtMatmulDescGetAttribute");
    auto status = RocBlasLtStatusToHIPStatus(
        rocblaslt_matmul_desc_get_attribute((rocblaslt_matmul_desc)matmulDesc,
                                            (rocblaslt_matmul_desc_attributes)matmulAttr,
                                            buf,
                                            sizeInBytes,
                                            sizeWritten));
    rocblaslt::Debug::Instance().markerStop();
    return status;
}
catch(...)
{
    return exception_to_hipblas_status();
}

hipblasStatus_t hipblasLtExperimentalFusionCreate(hipblasLtExperimentalFusionDescriptor_t* desc)
try
{
    rocblaslt::Debug::Instance().markerStart("hipblasLtExperimentalFusionCreate");
    if(desc == nullptr)
    {
        rocblaslt::Debug::Instance().markerStop();
        return HIPBLAS_STATUS_INVALID_VALUE;
    }

    *desc = new hipblasLtExperimentalFusionDescriptor();
    rocblaslt::Debug::Instance().markerStop();
    return HIPBLAS_STATUS_SUCCESS;
}
catch(...)
{
    return exception_to_hipblas_status();
}

hipblasStatus_t
    hipblasLtExperimentalFusionAddEpilogue(hipblasLtExperimentalFusionDescriptor_t desc,
                                           hipblasLtExperimentalFuseableEpilogue_t epilogue)
try
{
    rocblaslt::Debug::Instance().markerStart("hipblasLtExperimentalFusionAddEpilogue");
    hipblasStatus_t status = HIPBLAS_STATUS_SUCCESS;

    if(desc == nullptr || !fused_epilogue_stage_recognized(epilogue))
    {
        status = HIPBLAS_STATUS_INVALID_VALUE;
    }
    else if(fused_epilogue_has_stage(desc, epilogue)
            || !fused_epilogue_stage_composes(desc, epilogue) || !desc->prologue_stages.empty())
    {
        log_error(__func__, "epilogue stage does not compose with the stages already added");
        status = HIPBLAS_STATUS_INVALID_VALUE;
    }
    else
    {
        desc->epilogue_stages.push_back(epilogue);
    }

    rocblaslt::Debug::Instance().markerStop();
    return status;
}
catch(...)
{
    return exception_to_hipblas_status();
}

hipblasStatus_t
    hipblasLtExperimentalFusionAddPrologue(hipblasLtExperimentalFusionDescriptor_t desc,
                                           hipblasLtExperimentalFuseablePrologue_t prologue)
try
{
    rocblaslt::Debug::Instance().markerStart("hipblasLtExperimentalFusionAddPrologue");
    hipblasStatus_t status = HIPBLAS_STATUS_SUCCESS;

    if(desc == nullptr || !fused_prologue_stage_recognized(prologue))
    {
        status = HIPBLAS_STATUS_INVALID_VALUE;
    }
    else if(!desc->prologue_stages.empty() || !desc->epilogue_stages.empty())
    {
        log_error(__func__, "prologue stage does not compose with the stages already added");
        status = HIPBLAS_STATUS_INVALID_VALUE;
    }
    else
    {
        desc->prologue_stages.push_back(prologue);
    }

    rocblaslt::Debug::Instance().markerStop();
    return status;
}
catch(...)
{
    return exception_to_hipblas_status();
}

hipblasStatus_t
    hipblasLtExperimentalFusionSetAttribute(hipblasLtExperimentalFusionDescriptor_t desc,
                                            hipblasLtExperimentalFusionAttribute_t  attr,
                                            const void*                             buf,
                                            size_t                                  sizeInBytes)
try
{
    rocblaslt::Debug::Instance().markerStart("hipblasLtExperimentalFusionSetAttribute");
    hipblasStatus_t status = HIPBLAS_STATUS_SUCCESS;

    if(desc == nullptr || buf == nullptr)
    {
        rocblaslt::Debug::Instance().markerStop();
        return HIPBLAS_STATUS_INVALID_VALUE;
    }

    switch(attr)
    {
    case HIPBLASLT_EXPERIMENTAL_FUSION_A2A_EXTENT:
    {
        if(sizeInBytes < sizeof(int64_t))
        {
            log_error(__func__, "invalid all-to-all extent buf size", sizeInBytes);
            status = HIPBLAS_STATUS_INVALID_VALUE;
            break;
        }
        int64_t am = 0;
        memcpy(&am, buf, sizeof(am));
        if(am <= 0)
        {
            log_error(__func__, "all-to-all extent must be positive", (int)am);
            status = HIPBLAS_STATUS_INVALID_VALUE;
            break;
        }
        desc->a2a_extent     = am;
        desc->a2a_extent_set = true;
        break;
    }
    case HIPBLASLT_EXPERIMENTAL_FUSION_A2A_COMPLETION_MODE:
    {
        if(sizeInBytes < sizeof(hipblasLtExperimentalA2ACompletionMode_t))
        {
            log_error(__func__, "invalid all-to-all completion mode buf size", sizeInBytes);
            status = HIPBLAS_STATUS_INVALID_VALUE;
            break;
        }
        hipblasLtExperimentalA2ACompletionMode_t mode
            = HIPBLASLT_EXPERIMENTAL_A2A_COMPLETION_IN_KERNEL_FULL;
        memcpy(&mode, buf, sizeof(mode));
        if(mode != HIPBLASLT_EXPERIMENTAL_A2A_COMPLETION_IN_KERNEL_FULL)
        {
            log_error(__func__, "unsupported all-to-all completion mode", (int)mode);
            status = HIPBLAS_STATUS_INVALID_VALUE;
            break;
        }
        desc->a2a_completion = mode;
        break;
    }
    case HIPBLASLT_EXPERIMENTAL_FUSION_COMM_CHANNEL:
    {
        if(sizeInBytes < sizeof(uint32_t))
        {
            log_error(__func__, "invalid comm channel buf size", sizeInBytes);
            status = HIPBLAS_STATUS_INVALID_VALUE;
            break;
        }
        // The upper bound is the communicator's nChannels, which lives on the
        // library handle and is not in hand here, so it is checked where the
        // handle is: before a solution is selected, and again at launch.
        memcpy(&desc->comm_channel, buf, sizeof(desc->comm_channel));
        break;
    }
    case HIPBLASLT_EXPERIMENTAL_FUSION_A2A_RECV_PTRS:
    {
        if(sizeInBytes == 0 || sizeInBytes % sizeof(void*) != 0
           || sizeInBytes / sizeof(void*) > HIPBLASLT_EXPERIMENTAL_DEVICE_COMM_MAX_WORLD)
        {
            log_error(__func__, "invalid all-to-all peer-recv array size", sizeInBytes);
            status = HIPBLAS_STATUS_INVALID_VALUE;
            break;
        }
        const size_t count = sizeInBytes / sizeof(void*);
        desc->a2a_recv_ptrs.assign(count, nullptr);
        memcpy(desc->a2a_recv_ptrs.data(), buf, sizeInBytes);
        break;
    }
    case HIPBLASLT_EXPERIMENTAL_FUSION_A2A_SDMA_QUEUES:
    {
        if(sizeInBytes == 0 || sizeInBytes % sizeof(hipblasLtExperimentalSdmaQueue_t) != 0
           || sizeInBytes / sizeof(hipblasLtExperimentalSdmaQueue_t)
                  > HIPBLASLT_EXPERIMENTAL_DEVICE_COMM_MAX_WORLD)
        {
            log_error(__func__, "invalid all-to-all SDMA queue array size", sizeInBytes);
            status = HIPBLAS_STATUS_INVALID_VALUE;
            break;
        }
        const size_t count = sizeInBytes / sizeof(hipblasLtExperimentalSdmaQueue_t);
        desc->a2a_queues.assign(count, hipblasLtExperimentalSdmaQueue_t{});
        memcpy(desc->a2a_queues.data(), buf, sizeInBytes);
        break;
    }
    case HIPBLASLT_EXPERIMENTAL_FUSION_A2A_PEER_B_PTRS:
    {
        if(sizeInBytes == 0 || sizeInBytes % sizeof(void*) != 0
           || sizeInBytes / sizeof(void*) > HIPBLASLT_EXPERIMENTAL_DEVICE_COMM_MAX_WORLD)
        {
            log_error(__func__, "invalid all-to-all peer-B array size", sizeInBytes);
            status = HIPBLAS_STATUS_INVALID_VALUE;
            break;
        }
        const size_t count = sizeInBytes / sizeof(void*);
        desc->a2a_peer_b_ptrs.assign(count, nullptr);
        memcpy(desc->a2a_peer_b_ptrs.data(), buf, sizeInBytes);
        break;
    }
    case HIPBLASLT_EXPERIMENTAL_FUSION_A2A_GATHER_BUFFER:
    {
        if(sizeInBytes < sizeof(void*))
        {
            log_error(__func__, "invalid all-to-all gather buffer buf size", sizeInBytes);
            status = HIPBLAS_STATUS_INVALID_VALUE;
            break;
        }
        void* buffer = nullptr;
        memcpy(&buffer, buf, sizeof(buffer));
        if(reinterpret_cast<uintptr_t>(buffer) % 128 != 0)
        {
            log_error(__func__, "all-to-all gather buffer must be 128-byte aligned");
            status = HIPBLAS_STATUS_INVALID_VALUE;
            break;
        }
        desc->a2a_gather_buffer = buffer;
        break;
    }
    default:
        log_error(__func__, "invalid fusion attribute", (int)attr);
        status = HIPBLAS_STATUS_INVALID_VALUE;
        break;
    }

    rocblaslt::Debug::Instance().markerStop();
    return status;
}
catch(...)
{
    return exception_to_hipblas_status();
}

hipblasStatus_t hipblasLtExperimentalFusionDestroy(hipblasLtExperimentalFusionDescriptor_t desc)
try
{
    rocblaslt::Debug::Instance().markerStart("hipblasLtExperimentalFusionDestroy");
    delete desc;
    rocblaslt::Debug::Instance().markerStop();
    return HIPBLAS_STATUS_SUCCESS;
}
catch(...)
{
    return exception_to_hipblas_status();
}

hipblasStatus_t hipblasLtExperimentalDeviceCommFlagBytes(uint32_t nChannels, size_t* bytes)
try
{
    if(nChannels == 0 || bytes == nullptr)
        return HIPBLAS_STATUS_INVALID_VALUE;

    // The kernel owns the flag region's layout, so its size is asked for rather
    // than recomputed here; that keeps one definition of it.
    *bytes = (size_t)nChannels * rocblaslt_device_comm_flag_block_bytes();
    return HIPBLAS_STATUS_SUCCESS;
}
catch(...)
{
    return exception_to_hipblas_status();
}

hipblasStatus_t
    hipblasLtExperimentalSetDeviceComm_v2(hipblasLtHandle_t                          handle,
                                          uint32_t                                   rank,
                                          uint32_t                                   world,
                                          uint32_t                                   nChannels,
                                          void* const*                               peerFlags,
                                          const hipblasLtExperimentalPeerRelation_t* peerRelation)
try
{
    rocblaslt::Debug::Instance().markerStart("hipblasLtExperimentalSetDeviceComm_v2");

    if(handle == nullptr)
    {
        rocblaslt::Debug::Instance().markerStop();
        return HIPBLAS_STATUS_NOT_INITIALIZED;
    }

    rocblaslt_handle h = (rocblaslt_handle)handle;

    if(world < 1 || world > HIPBLASLT_EXPERIMENTAL_DEVICE_COMM_MAX_WORLD || rank >= world
       || nChannels == 0 || peerFlags == nullptr)
    {
        log_error(__func__, "invalid communicator arguments; world", (int)world);
        rocblaslt::Debug::Instance().markerStop();
        return HIPBLAS_STATUS_INVALID_VALUE;
    }

    // Exactly once per handle, matching arguments or not. That is what makes world
    // immutable, and world participates in solution selection.
    if(h->device_comm_world != 0)
    {
        log_error(__func__, "this handle already carries a communicator");
        rocblaslt::Debug::Instance().markerStop();
        return HIPBLAS_STATUS_INVALID_VALUE;
    }

    for(uint32_t j = 0; j < world; ++j)
    {
        if(peerFlags[j] == nullptr
           || reinterpret_cast<uintptr_t>(peerFlags[j])
                      % HIPBLASLT_EXPERIMENTAL_DEVICE_COMM_FLAG_ALIGNMENT
                  != 0)
        {
            log_error(__func__, "null or misaligned flag region for rank", (int)j);
            rocblaslt::Debug::Instance().markerStop();
            return HIPBLAS_STATUS_INVALID_VALUE;
        }
    }

    // Peers' entries may be addresses in another process, but this rank's own entry is
    // local, so a host pointer or one on another device is caught here rather than as a
    // hang in the kernel.
    hipPointerAttribute_t ownAttr{};
    if(hipPointerGetAttributes(&ownAttr, peerFlags[rank]) != hipSuccess
       || ownAttr.type != hipMemoryTypeDevice || ownAttr.device != h->device)
    {
        log_error(__func__, "own flag region is not device memory on this device; rank", (int)rank);
        rocblaslt::Debug::Instance().markerStop();
        return HIPBLAS_STATUS_INVALID_VALUE;
    }

    if(peerRelation != nullptr && !rocblaslt::peerRelationsValid(peerRelation, world, rank))
    {
        log_error(__func__, "invalid peer relations; rank", (int)rank);
        rocblaslt::Debug::Instance().markerStop();
        return HIPBLAS_STATUS_INVALID_VALUE;
    }

    rocblaslt::fusedA2ADirectRanks(peerRelation,
                                   world,
                                   rank,
                                   rocblaslt_internal_get_arch_name(h->device).find("gfx1250")
                                       != std::string::npos,
                                   h->device_comm_direct);
    for(uint32_t j = 0; j < world; ++j)
        h->device_comm_peer_flags[j] = peerFlags[j];
    h->device_comm_rank     = rank;
    h->device_comm_channels = nChannels;
    // Last, and what makes the handle registered: every peer's region is in hand.
    h->device_comm_world = world;

    rocblaslt::Debug::Instance().markerStop();
    return HIPBLAS_STATUS_SUCCESS;
}
catch(...)
{
    return exception_to_hipblas_status();
}

hipblasStatus_t hipblasLtMatmulPreferenceCreate(hipblasLtMatmulPreference_t* pref)
try
{
    rocblaslt::Debug::Instance().markerStart("hipblasLtMatmulPreferenceCreate");
    auto status = RocBlasLtStatusToHIPStatus(
        rocblaslt_matmul_preference_create((rocblaslt_matmul_preference*)pref));
    rocblaslt::Debug::Instance().markerStop();
    return status;
}
catch(...)
{
    return exception_to_hipblas_status();
}
hipblasStatus_t hipblasLtMatmulPreferenceDestroy(const hipblasLtMatmulPreference_t pref)
try
{
    rocblaslt::Debug::Instance().markerStart("hipblasLtMatmulPreferenceDestroy");
    auto status = RocBlasLtStatusToHIPStatus(
        rocblaslt_matmul_preference_destroy((const rocblaslt_matmul_preference)pref));
    rocblaslt::Debug::Instance().markerStop();
    return status;
}
catch(...)
{
    return exception_to_hipblas_status();
}

hipblasStatus_t
    hipblasLtMatmulPreferenceSetAttribute(hipblasLtMatmulPreference_t           pref,
                                          hipblasLtMatmulPreferenceAttributes_t attribute,
                                          const void*                           data,
                                          size_t                                dataSize)
try
{
    rocblaslt::Debug::Instance().markerStart("hipblasLtMatmulPreferenceSetAttribute");
    auto status = RocBlasLtStatusToHIPStatus(
        rocblaslt_matmul_preference_set_attribute((rocblaslt_matmul_preference)pref,
                                                  (rocblaslt_matmul_preference_attributes)attribute,
                                                  data,
                                                  dataSize));
    rocblaslt::Debug::Instance().markerStop();
    return status;
}
catch(...)
{
    return exception_to_hipblas_status();
}

hipblasStatus_t
    hipblasLtMatmulPreferenceGetAttribute(hipblasLtMatmulPreference_t           pref,
                                          hipblasLtMatmulPreferenceAttributes_t attribute,
                                          void*                                 data,
                                          size_t                                sizeInBytes,
                                          size_t*                               sizeWritten)
try
{
    rocblaslt::Debug::Instance().markerStart("hipblasLtMatmulPreferenceGetAttribute");
    auto status = RocBlasLtStatusToHIPStatus(
        rocblaslt_matmul_preference_get_attribute((rocblaslt_matmul_preference)pref,
                                                  (rocblaslt_matmul_preference_attributes)attribute,
                                                  data,
                                                  sizeInBytes,
                                                  sizeWritten));
    rocblaslt::Debug::Instance().markerStop();
    return status;
}
catch(...)
{
    return exception_to_hipblas_status();
}

hipblasStatus_t
    hipblasLtMatmulAlgoGetHeuristic(hipblasLtHandle_t                handle,
                                    hipblasLtMatmulDesc_t            matmulDesc,
                                    hipblasLtMatrixLayout_t          Adesc,
                                    hipblasLtMatrixLayout_t          Bdesc,
                                    hipblasLtMatrixLayout_t          Cdesc,
                                    hipblasLtMatrixLayout_t          Ddesc,
                                    hipblasLtMatmulPreference_t      pref,
                                    int                              requestedAlgoCount,
                                    hipblasLtMatmulHeuristicResult_t heuristicResultsArray[],
                                    int*                             returnAlgoCount)
try
{
    rocblaslt::Debug::Instance().markerStart("hipblasLtMatmulAlgoGetHeuristic");

    // Everything a communicating stage can be judged on before a solution exists
    // is judged here: an all-to-all's extent participates in tile selection, so a
    // request that cannot be served must not come back as a usable algo.
    hipblasStatus_t fused_status = validate_fusion_dispatch(handle, matmulDesc, Bdesc, Ddesc);
    if(fused_status != HIPBLAS_STATUS_SUCCESS)
    {
        rocblaslt::Debug::Instance().markerStop();
        return fused_status;
    }

    auto               desc = (rocblaslt_matmul_desc)matmulDesc;
    auto               matA = (rocblaslt_matrix_layout)Adesc;
    auto               matB = (rocblaslt_matrix_layout)Bdesc;
    auto               matC = (rocblaslt_matrix_layout)Cdesc;
    auto               matD = (rocblaslt_matrix_layout)Ddesc;
    ColumnMajorProblem columnMajor;
    bool               rewritten = false;
    if(auto order_status
       = heuristic_arguments_present(handle, matmulDesc, pref, requestedAlgoCount, returnAlgoCount)
             ? rewrite_row_major(__func__, desc, matA, matB, matC, matD, columnMajor, rewritten)
             : HIPBLAS_STATUS_SUCCESS;
       order_status != HIPBLAS_STATUS_SUCCESS)
    {
        *returnAlgoCount = 0;
        rocblaslt::Debug::Instance().markerStop();
        return order_status;
    }
    if(rewritten)
    {
        desc = &columnMajor.desc;
        matA = &columnMajor.a;
        matB = &columnMajor.b;
    }

    auto status = RocBlasLtStatusToHIPStatus(rocblaslt_matmul_algo_get_heuristic(
        (rocblaslt_handle)handle,
        desc,
        matA,
        matB,
        matC,
        matD,
        (rocblaslt_matmul_preference)pref,
        requestedAlgoCount,
        (rocblaslt_matmul_heuristic_result*)heuristicResultsArray,
        returnAlgoCount));

    /* FP64 emulation workspace override. Only inspect descriptors after the
     * normal heuristic path has accepted the caller's arguments.  Pointer-array
     * layouts are never emulated (see rocblaslt_matmul_impl), so they keep the
     * native workspace size. */
    if(status == HIPBLAS_STATUS_SUCCESS && handle && matmulDesc && Adesc && Bdesc && Cdesc
       && Ddesc && heuristicResultsArray && returnAlgoCount
       && reinterpret_cast<const _rocblaslt_matrix_layout*>(Adesc)->batch_mode
              == HIPBLASLT_BATCH_MODE_STRIDED)
    {
        const auto* h = reinterpret_cast<const _rocblaslt_handle*>(handle);
        /* Read layout dimensions directly from the internal struct — the public
         * get_attribute API only exposes attributes managed via set_attribute;
         * creation-time fields (m, n, type) live in the struct itself.        */
        const auto* A_layout = reinterpret_cast<const _rocblaslt_matrix_layout*>(Adesc);
        const auto* B_layout = reinterpret_cast<const _rocblaslt_matrix_layout*>(Bdesc);
        const auto* C_layout = reinterpret_cast<const _rocblaslt_matrix_layout*>(Cdesc);
        const auto* D_layout = reinterpret_cast<const _rocblaslt_matrix_layout*>(Ddesc);
        const auto* desc_ptr = reinterpret_cast<const _rocblaslt_matmul_desc*>(matmulDesc);

        const int64_t     m           = static_cast<int64_t>(D_layout->m);
        const int64_t     n           = static_cast<int64_t>(D_layout->n);
        const int64_t     k           = (desc_ptr->op_A == HIPBLAS_OP_N)
                                        ? static_cast<int64_t>(A_layout->n)
                                        : static_cast<int64_t>(A_layout->m);
        const int32_t                batch_count  = A_layout->batch_count;
        const rocblaslt_compute_type compute_type = desc_ptr->compute_type;

        const FixedPointEmulationSettings emulDecision =
            fixedPointEmulationDecision(h, desc_ptr, compute_type,
                                        A_layout->type, B_layout->type, C_layout->type,
                                        D_layout->type,
                                        m, n, k, batch_count,
                                          reinterpret_cast<const _rocblaslt_matmul_preference*>(pref)->max_workspace_bytes);
        if(emulDecision.status != rocblaslt_status_success)
            return RocBlasLtStatusToHIPStatus(emulDecision.status);
        if(emulDecision.apply && *returnAlgoCount > 0)
        {
            const size_t emul_ws = fixedPointEmulationWorkspaceSize(
                h, fixedPointEmulatedComputeDataType(compute_type), desc_ptr->op_A, desc_ptr->op_B,
                                           m, n, k, emulDecision);
            for(int i = 0; i < *returnAlgoCount; ++i)
                heuristicResultsArray[i].workspaceSize = emul_ws;
        }
    }

    rocblaslt::Debug::Instance().markerStop();
    return status;
}
catch(...)
{
    return exception_to_hipblas_status();
}

hipblasStatus_t hipblasLtMatmul(hipblasLtHandle_t            handle,
                                hipblasLtMatmulDesc_t        matmul_descr,
                                const void*                  alpha,
                                const void*                  A,
                                hipblasLtMatrixLayout_t      matA,
                                const void*                  B,
                                hipblasLtMatrixLayout_t      matB,
                                const void*                  beta,
                                const void*                  C,
                                hipblasLtMatrixLayout_t      matC,
                                void*                        D,
                                hipblasLtMatrixLayout_t      matD,
                                const hipblasLtMatmulAlgo_t* algo,
                                void*                        workspace,
                                size_t                       workspaceSizeInBytes,
                                hipStream_t                  stream)
try
{
    rocblaslt::Debug::Instance().markerStart("hipblasLtMatmul");
    hipblasStatus_t return_status = HIPBLAS_STATUS_SUCCESS;

    return_status = validate_fusion_dispatch(handle, matmul_descr, matB, matD);
    if(return_status != HIPBLAS_STATUS_SUCCESS)
    {
        rocblaslt::Debug::Instance().markerStop();
        return return_status;
    }

    auto               desc    = (rocblaslt_matmul_desc)matmul_descr;
    auto               layoutA = (rocblaslt_matrix_layout)matA;
    auto               layoutB = (rocblaslt_matrix_layout)matB;
    auto               layoutC = (rocblaslt_matrix_layout)matC;
    auto               layoutD = (rocblaslt_matrix_layout)matD;
    ColumnMajorProblem columnMajor;
    bool               rewritten = false;
    if(matmul_arguments_present(handle,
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
                                workspace,
                                workspaceSizeInBytes))
        return_status = rewrite_row_major(
            __func__, desc, layoutA, layoutB, layoutC, layoutD, columnMajor, rewritten);
    if(return_status != HIPBLAS_STATUS_SUCCESS)
    {
        rocblaslt::Debug::Instance().markerStop();
        return return_status;
    }
    if(rewritten)
    {
        desc    = &columnMajor.desc;
        layoutA = &columnMajor.a;
        layoutB = &columnMajor.b;
    }

    return_status = RocBlasLtStatusToHIPStatus(rocblaslt_matmul((rocblaslt_handle)handle,
                                                                desc,
                                                                alpha,
                                                                A,
                                                                layoutA,
                                                                B,
                                                                layoutB,
                                                                beta,
                                                                C,
                                                                layoutC,
                                                                D,
                                                                layoutD,
                                                                (const rocblaslt_matmul_algo*)algo,
                                                                workspace,
                                                                workspaceSizeInBytes,
                                                                stream));
    rocblaslt::Debug::Instance().markerStop();
    return return_status;
}
catch(...)
{
    return exception_to_hipblas_status();
}

hipblasStatus_t hipblasLtMatrixTransformDescCreate(hipblasLtMatrixTransformDesc_t* transformDesc,
                                                   hipDataType                     scaleType)
{
    rocblaslt::Debug::Instance().markerStart("hipblasLtMatrixTransformDescCreate");
    static_assert(sizeof(rocblaslt_matrix_transform_desc)
                      <= sizeof(hipblasLtMatrixTransformDescOpaque_t),
                  "hipblasLtMatrixTransformDescOpaque_t must have enough space");
    rocblaslt_matrix_transform_desc desc;
    desc.scaleType = scaleType;
    *transformDesc = new hipblasLtMatrixTransformDescOpaque_t;
    memcpy((*transformDesc)->data, &desc, sizeof(desc));
    rocblaslt::Debug::Instance().markerStop();
    return HIPBLAS_STATUS_SUCCESS;
}

hipblasStatus_t hipblasLtMatrixTransformDescDestroy(hipblasLtMatrixTransformDesc_t transformDesc)
{
    rocblaslt::Debug::Instance().markerStart("hipblasLtMatrixTransformDescDestroy");
    if(transformDesc)
        delete transformDesc;
    rocblaslt::Debug::Instance().markerStop();
    return HIPBLAS_STATUS_SUCCESS;
}

hipblasStatus_t
    hipblasLtMatrixTransformDescSetAttribute(hipblasLtMatrixTransformDesc_t           transformDesc,
                                             hipblasLtMatrixTransformDescAttributes_t attr,
                                             const void*                              buf,
                                             size_t                                   sizeInBytes)
{
    rocblaslt::Debug::Instance().markerStart("hipblasLtMatrixTransformDescSetAttribute");
    if(!buf || sizeInBytes != sizeof(int32_t))
    {
        rocblaslt::Debug::Instance().markerStop();
        return HIPBLAS_STATUS_INVALID_VALUE;
    }

    rocblaslt_matrix_transform_desc* desc
        = reinterpret_cast<rocblaslt_matrix_transform_desc*>(&transformDesc->data[0]);
    // all possible values should be int32_t
    assert(sizeInBytes == sizeof(int32_t));
    int32_t value{};
    memcpy(&value, buf, sizeInBytes);

    switch(attr)
    {
    case HIPBLASLT_MATRIX_TRANSFORM_DESC_SCALE_TYPE:
    {
        desc->scaleType = static_cast<hipDataType>(value);
        break;
    }
    case HIPBLASLT_MATRIX_TRANSFORM_DESC_POINTER_MODE:
    {
        desc->pointerMode = static_cast<hipblasLtPointerMode_t>(value);
        break;
    }
    case HIPBLASLT_MATRIX_TRANSFORM_DESC_TRANSA:
    {
        desc->opA = static_cast<hipblasOperation_t>(value);
        break;
    }
    case HIPBLASLT_MATRIX_TRANSFORM_DESC_TRANSB:
    {
        desc->opB = static_cast<hipblasOperation_t>(value);
        break;
    }
    default:
        assert(false && "Unknown attribute");
        rocblaslt::Debug::Instance().markerStop();
        return HIPBLAS_STATUS_INVALID_VALUE;
        break;
    }
    rocblaslt::Debug::Instance().markerStop();
    return HIPBLAS_STATUS_SUCCESS;
}

hipblasStatus_t
    hipblasLtMatrixTransformDescGetAttribute(hipblasLtMatrixTransformDesc_t           transformDesc,
                                             hipblasLtMatrixTransformDescAttributes_t attr,
                                             void*                                    buf,
                                             size_t                                   sizeInBytes,
                                             size_t*                                  sizeWritten)
{
    rocblaslt::Debug::Instance().markerStart("hipblasLtMatrixTransformDescGetAttribute");
    if(!sizeInBytes && !sizeWritten)
    {
        rocblaslt::Debug::Instance().markerStop();
        return HIPBLAS_STATUS_INVALID_VALUE;
    }

    if(sizeInBytes && !sizeWritten)
    {
        rocblaslt::Debug::Instance().markerStop();
        return HIPBLAS_STATUS_INVALID_VALUE;
    }

    if(sizeInBytes != sizeof(int32_t))
    {
        rocblaslt::Debug::Instance().markerStop();
        return HIPBLAS_STATUS_INVALID_VALUE;
    }

    rocblaslt_matrix_transform_desc* desc
        = reinterpret_cast<rocblaslt_matrix_transform_desc*>(&transformDesc->data[0]);
    int32_t value{};

    switch(attr)
    {
    case HIPBLASLT_MATRIX_TRANSFORM_DESC_SCALE_TYPE:
    {
        value = static_cast<int32_t>(desc->scaleType);
        break;
    }
    case HIPBLASLT_MATRIX_TRANSFORM_DESC_POINTER_MODE:
    {
        value = static_cast<int32_t>(desc->pointerMode);
        break;
    }
    case HIPBLASLT_MATRIX_TRANSFORM_DESC_TRANSA:
    {
        value = static_cast<int32_t>(desc->opA);
        break;
    }
    case HIPBLASLT_MATRIX_TRANSFORM_DESC_TRANSB:
    {
        value = static_cast<int32_t>(desc->opB);
        break;
    }
    default:
        rocblaslt::Debug::Instance().markerStop();
        return HIPBLAS_STATUS_INVALID_VALUE;
        assert(false && "Unknown attribute");
        break;
    }

    memcpy(buf, &value, sizeInBytes);
    *sizeWritten = sizeof(int32_t);
    rocblaslt::Debug::Instance().markerStop();
    return HIPBLAS_STATUS_SUCCESS;
}

hipblasStatus_t hipblasLtMatrixTransform(hipblasLtHandle_t              lightHandle,
                                         hipblasLtMatrixTransformDesc_t transformDesc,
                                         const void*             alpha, /* host or device pointer */
                                         const void*             A,
                                         hipblasLtMatrixLayout_t Adesc,
                                         const void*             beta, /* host or device pointer */
                                         const void*             B,
                                         hipblasLtMatrixLayout_t Bdesc,
                                         void*                   C,
                                         hipblasLtMatrixLayout_t Cdesc,
                                         hipStream_t             stream)
{
    rocblaslt::Debug::Instance().markerStart("hipblasLtMatrixTransform");
    auto status = RocBlasLtStatusToHIPStatus(rocblaslt_matrix_transform(
        (rocblaslt_handle)lightHandle,
        reinterpret_cast<rocblaslt_matrix_transform_desc*>(&transformDesc->data[0]),
        alpha,
        A,
        (rocblaslt_matrix_layout)Adesc,
        beta,
        B,
        (rocblaslt_matrix_layout)Bdesc,
        C,
        (rocblaslt_matrix_layout)Cdesc,
        stream));
    rocblaslt::Debug::Instance().markerStop();
    return status;
}

// Other Utilities
hipblasStatus_t hipblasLtGetVersion(hipblasLtHandle_t handle, int* version)
try
{
    if(handle == nullptr)
    {
        return HIPBLAS_STATUS_NOT_INITIALIZED;
    }

    *version = HIPBLASLT_VERSION_MAJOR * 100000 + HIPBLASLT_VERSION_MINOR * 100
               + HIPBLASLT_VERSION_PATCH;

    return HIPBLAS_STATUS_SUCCESS;
}
catch(...)
{
    return exception_to_hipblas_status();
}
hipblasStatus_t hipblasLtGetGitRevision(hipblasLtHandle_t handle, char* rev)
try
{
    // Get hipBLASLt revision
    if(handle == nullptr)
    {
        return HIPBLAS_STATUS_NOT_INITIALIZED;
    }

    if(rev == nullptr)
    {
        return HIPBLAS_STATUS_INVALID_VALUE;
    }

    static constexpr char v[] = TO_STR(HIPBLASLT_VERSION_TWEAK);
    static_assert(v[0] != '"',
                  "HIPBLASLT_VERSION_TWEAK must stay a bare token in C++: this function and "
                  "downstream projects stringize it");

    memcpy(rev, v, sizeof(v));

    return HIPBLAS_STATUS_SUCCESS;
}
catch(...)
{
    return exception_to_hipblas_status();
}

hipblasStatus_t hipblasLtGetArchName(char** archName)
try
{
    *archName        = nullptr;
    std::string arch = rocblaslt_internal_get_arch_name();
    *archName        = (char*)malloc(arch.size() + 1);
    memcpy(*archName, arch.c_str(), arch.size() + 1);
    return HIPBLAS_STATUS_SUCCESS;
}
catch(...)
{
    if(archName != nullptr)
    {
        free(*archName);
        *archName = nullptr;
    }
    return exception_to_hipblas_status();
}

/* =========================================================================
 * Emulation API — per-matmul settings live in a hipblasLtEmulationDesc_t
 * (hipblasLtEmulationDescCreate / ...SetAttribute with HIPBLASLT_EMULATION_DESC_*),
 * attached to a matmul descriptor via HIPBLASLT_MATMUL_DESC_EMULATION_DESCRIPTOR.
 * The old handle-level setters have been removed.
 * ========================================================================= */

/* Forward declarations: emulation descriptor helpers (rocblaslt_auxiliary.cpp,
 * same shared library, same extern "C" block). */
rocblaslt_status rocblaslt_emulation_desc_create(hipblasLtEmulationDesc_t* desc);
rocblaslt_status rocblaslt_emulation_desc_destroy(hipblasLtEmulationDesc_t desc);
rocblaslt_status rocblaslt_emulation_desc_set_attribute(hipblasLtEmulationDesc_t           desc,
                                                        hipblasLtEmulationDescAttributes_t attr,
                                                        const void*                        buf,
                                                        size_t sizeInBytes);
rocblaslt_status rocblaslt_emulation_desc_get_attribute(hipblasLtEmulationDesc_t           desc,
                                                        hipblasLtEmulationDescAttributes_t attr,
                                                        void*   buf,
                                                        size_t  sizeInBytes,
                                                        size_t* sizeWritten);

hipblasStatus_t hipblasLtEmulationDescCreate(hipblasLtEmulationDesc_t* desc)
{
    auto st = rocblaslt_emulation_desc_create(desc);
    return (st == rocblaslt_status_success) ? HIPBLAS_STATUS_SUCCESS : HIPBLAS_STATUS_ALLOC_FAILED;
}

hipblasStatus_t hipblasLtEmulationDescDestroy(hipblasLtEmulationDesc_t desc)
{
    rocblaslt_emulation_desc_destroy(desc);
    return HIPBLAS_STATUS_SUCCESS;
}

hipblasStatus_t hipblasLtEmulationDescSetAttribute(hipblasLtEmulationDesc_t           desc,
                                                    hipblasLtEmulationDescAttributes_t attr,
                                                    const void*                        buf,
                                                    size_t                             sizeInBytes)
{
    auto st = rocblaslt_emulation_desc_set_attribute(desc, attr, buf, sizeInBytes);
    return (st == rocblaslt_status_success) ? HIPBLAS_STATUS_SUCCESS
                                             : HIPBLAS_STATUS_INVALID_VALUE;
}

hipblasStatus_t hipblasLtEmulationDescGetAttribute(hipblasLtEmulationDesc_t           desc,
                                                    hipblasLtEmulationDescAttributes_t attr,
                                                    void*                              buf,
                                                    size_t                             sizeInBytes,
                                                    size_t*                            sizeWritten)
{
    auto st = rocblaslt_emulation_desc_get_attribute(desc, attr, buf, sizeInBytes, sizeWritten);
    return (st == rocblaslt_status_success) ? HIPBLAS_STATUS_SUCCESS
                                             : HIPBLAS_STATUS_INVALID_VALUE;
}


size_t hipblasLtEmulationWorkspaceSize(hipblasLtHandle_t     handle,
                                       hipblasLtMatmulDesc_t matmulDesc,
                                       hipDataType           computeInputType,
                                       int64_t               m,
                                       int64_t               n,
                                       int64_t               k,
                                       int32_t               batch_count)
try
{
    if(m < 0 || n < 0 || k < 0) return 0;
    /* Only FP64/FP32 emulation is supported; reject any other input type. */
    if(computeInputType != HIP_R_64F && computeInputType != HIP_R_32F) return 0;
    /* batch_count != 1: emulation only supports non-batched GEMMs for now.
     * Return 0 so callers can detect the unsupported configuration.
     * Reserved for future batched support. */
    if(batch_count != 1) return 0;
    /* Resolve emulation settings via the canonical decision function.
     * Reads from matmulDesc (if non-null) then falls back to env vars.
     * Returns 0 when emulation is disabled for this type or the device is
     * unsupported. */
    const auto* h    = reinterpret_cast<const _rocblaslt_handle*>(handle);
    const auto* desc = reinterpret_cast<const _rocblaslt_matmul_desc*>(matmulDesc);
    const hipblasOperation_t opA = desc ? desc->op_A : HIPBLAS_OP_N;
    const hipblasOperation_t opB = desc ? desc->op_B : HIPBLAS_OP_N;
    /* Compute type: taken from matmulDesc when given (it must emulate the
     * requested input type); without a descriptor the query is treated as a
     * request for fixed-point emulation of computeInputType.                 */
    const rocblaslt_compute_type ctype
        = desc ? desc->compute_type
               : (computeInputType == HIP_R_64F ? rocblaslt_compute_f64_emulated_fixedpoint
                                                : rocblaslt_compute_f32_emulated_fixedpoint);
    if(fixedPointEmulatedComputeDataType(ctype) != computeInputType) return 0;
    const FixedPointEmulationSettings d = fixedPointEmulationDecision(
        h, desc, ctype, computeInputType, computeInputType, computeInputType, computeInputType,
        m, n, k, 1, ~size_t{0});
    if(d.status != rocblaslt_status_success || !d.apply) return 0;
    return fixedPointEmulationWorkspaceSize(h, computeInputType, opA, opB, m, n, k, d);
}
catch(...)
{
    return 0;
}
}
