// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// Without ROCM_ENABLE_EXPERIMENTAL_APIS, the experimental header must declare nothing, so a
// consumer's feature checks take the fallback path. Checked at compile time. hipblaslt-test links
// roc::hipblaslt_experimental, which defines the switch for every file, so undefine it first.
#undef ROCM_ENABLE_EXPERIMENTAL_APIS
#define ROCM_ENABLE_EXPERIMENTAL_APIS 0
#include <hipblaslt/hipblaslt-experimental.h>

#if defined(HIPBLASLT_EXPERIMENTAL_PARTITIONED_GEMM) || defined(HIPBLASLT_EXPERIMENTAL_GEMM_A2A) \
    || defined(HIPBLASLT_EXPERIMENTAL_ENUM_BIT)
#error "hipblaslt-experimental.h declared experimental APIs with ROCM_ENABLE_EXPERIMENTAL_APIS=0"
#endif
