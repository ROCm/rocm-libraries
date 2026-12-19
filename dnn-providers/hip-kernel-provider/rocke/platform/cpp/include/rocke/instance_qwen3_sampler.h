/* Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 * SPDX-License-Identifier: MIT
 *
 * rocke/instance_qwen3_sampler.h -- C ABI of the C++ twin of
 * platform/python/rocke/instances/gfx1250/qwen3_sampler.py;
 * hand-maintained.
 *
 * Rules: what a function returns is owned by the caller (free with free(); a
 * list of strings: free each string, then the list); errors of entries
 * that take the builder are recorded on it (false / NULL / -1), the
 * others fill reason.
 */
#ifndef ROCKE_INSTANCE_QWEN3_SAMPLER_H
#define ROCKE_INSTANCE_QWEN3_SAMPLER_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "rocke/ir.h"

#ifdef __cplusplus
extern "C" {
#endif
typedef struct rocke_qwen3_sampler_spec rocke_qwen3_sampler_spec_t;

/* py: Qwen3GreedySamplerSpec */
typedef struct rocke_qwen3_sampler_spec
{
    const char* logits_dtype;
    int block_size;
    const char* name;
} rocke_qwen3_sampler_spec_t;

/* py: Qwen3GreedySamplerSpec.__post_init__ */
bool rocke_qwen3_sampler_spec_validate(const rocke_qwen3_sampler_spec_t* self,
                                       char* reason,
                                       size_t reason_cap);

/* py: Qwen3GreedySamplerSpec.kernel_name */
rocke_status_t rocke_qwen3_sampler_spec_kernel_name(const rocke_qwen3_sampler_spec_t* self,
                                                    char* out,
                                                    size_t out_cap);

/* py: Qwen3GreedySamplerSpec<default>. Python's field defaults. */
rocke_qwen3_sampler_spec_t rocke_qwen3_sampler_spec_default(void);

/* py: build_qwen3_greedy_sampler */
rocke_kernel_def_t* rocke_build_qwen3_greedy_sampler_new(rocke_ir_builder_t* b,
                                                         const rocke_qwen3_sampler_spec_t* spec,
                                                         const char* arch);

/* py: qwen3_greedy_sampler_grid. One workgroup per token row. */
bool rocke_qwen3_sampler_qwen3_greedy_sampler_grid(int num_tokens,
                                                   const rocke_qwen3_sampler_spec_t* spec,
                                                   int* out);
#ifdef __cplusplus
}
#endif
#endif /* ROCKE_INSTANCE_QWEN3_SAMPLER_H */
