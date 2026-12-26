/* Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 * SPDX-License-Identifier: MIT
 *
 * rocke/instance_attention_dropout_dump.h -- C port of
 * library/kernels/common/attention_dropout_dump.py (AttentionDropoutDumpSpec,
 * build_attention_dropout_dump): the dropout keep mask written as a dense FP32
 * [B, Hq, Sq, Skv] plane with the attention kernels' dropout helpers, so the
 * two engines emit the same IR.
 *
 * Symbol map:
 *   AttentionDropoutDumpSpec      -> rocke_attention_dropout_dump_spec_t
 *   spec.__post_init__            -> checked by rocke_build_attention_dropout_dump
 *   spec.kernel_name()            -> ROCKE_ATTENTION_DROPOUT_DUMP_NAME
 *   dropout_round_forms(arch)     -> rocke_attention_dropout_dump_is_valid_arch
 *   build_attention_dropout_dump  -> rocke_build_attention_dropout_dump(_new)
 * Not ported: the signature, grid, check and launch helpers (host side, no C
 * caller).
 */
#ifndef ROCKE_INSTANCE_ATTENTION_DROPOUT_DUMP_H
#define ROCKE_INSTANCE_ATTENTION_DROPOUT_DUMP_H

#include <stdbool.h>
#include <stddef.h>

#include "rocke/ir.h"

#ifdef __cplusplus
extern "C" {
#endif

/* One name for both arches: the arch only picks the Philox round forms. */
#define ROCKE_ATTENTION_DROPOUT_DUMP_NAME "rocke_attention_dropout_dump"

/* The Python spec's default block_threads. */
#define ROCKE_ATTENTION_DROPOUT_DUMP_BLOCK_THREADS 256

typedef struct rocke_attention_dropout_dump_spec
{
    int block_threads; /* workgroup size: a power of two in [64, 1024] */
} rocke_attention_dropout_dump_spec_t;

/* False + the Python ValueError text in reason for an arch without a dump. */
bool rocke_attention_dropout_dump_is_valid_arch(const char* arch, char* reason, size_t reason_cap);

/* Build into the initialised builder b. Returns b->kernel, or NULL with b's
 * sticky error set. */
rocke_kernel_def_t* rocke_build_attention_dropout_dump(
    rocke_ir_builder_t* b, const rocke_attention_dropout_dump_spec_t* spec, const char* arch);

/* Validate arch, zero and init b with the kernel name, then build. On any
 * failure b holds the error and can be queried and rocke_ir_builder_free()d. */
rocke_kernel_def_t* rocke_build_attention_dropout_dump_new(
    rocke_ir_builder_t* b, const rocke_attention_dropout_dump_spec_t* spec, const char* arch);

#ifdef __cplusplus
}
#endif
#endif /* ROCKE_INSTANCE_ATTENTION_DROPOUT_DUMP_H */
