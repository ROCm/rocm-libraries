// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// Second C translation unit for the header check; see c_headers_a_test.c.

#include <hipblaslt/hipblaslt-ext-op.h>
#include <hipblaslt/hipblaslt-local-kernel.h>
#include <hipblaslt/hipblaslt.h>

#define ROCM_ENABLE_EXPERIMENTAL_APIS 1
#include <hipblaslt/hipblaslt-experimental.h>

#include <string.h>

// The GEMM_A2A experimental API is C: its matmul attributes are integer constant expressions
// and its functions and types are declared for C callers.
static int hipblaslt_c_headers_gemm_a2a(int attr)
{
    hipblasLtExperimentalSdmaQueue_t queue;
    memset(&queue, 0, sizeof(queue));
    hipblasStatus_t (*create)(hipblasLtExperimentalFusionDescriptor_t*)
        = hipblasLtExperimentalFusionCreate;
    if (!create || queue.doorbell)
        return 1;

    switch (attr) {
    case HIPBLASLT_EXPERIMENTAL_MATMUL_DESC_FUSED_EPILOGUE:
    case HIPBLASLT_EXPERIMENTAL_MATMUL_DESC_FUSED_PROLOGUE:
        return 1;
    default:
        return 0;
    }
}

int hipblaslt_c_headers_b(int dataType)
{
    hipblasLtMatmulAlgo_t algo;
    memset(&algo, 0, sizeof(algo));

    hipblasStatus_t (*destroy)(const hipblasLtHandle_t) = hipblasLtDestroy;
    if (!destroy || algo.max_workspace_bytes != 0
        || hipblaslt_c_headers_gemm_a2a(HIPBLASLT_MATMUL_DESC_EPILOGUE) != 0)
        return 1;

    // Case labels need integer constant expressions, which C requires of
    // these extension type ids.
    switch(dataType)
    {
    case HIP_R_6F_E2M3_EXT:
    case HIP_R_6F_E3M2_EXT:
    case HIP_R_4F_E2M1_EXT:
    case HIP_R_8F_E5M3_EXT:
        return 1;
    default:
        return 0;
    }
}
