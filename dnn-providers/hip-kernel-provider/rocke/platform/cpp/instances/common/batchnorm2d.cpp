// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
/*
 * instance_batchnorm2d.cpp -- C99 port of
 * rocke/instances/common/batchnorm2d.py.
 *
 * Byte-faithful reproduction of build_batchnorm2d()'s builder-call sequence.
 * See instance_batchnorm2d.h for the public surface.
 */

#include "rocke/instance_batchnorm2d.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "rocke/arena.h"
#include "rocke/error_boundary.hpp" /* ckc::guard_builder boundary shim */
#include "rocke/helper_rocke.core.arch.h"
#include "rocke/helper_rocke.helpers.io.h"
#include "rocke/helper_rocke.helpers.reduction.h"
#include "rocke/helper_rocke.helpers.spec.h"
#include "rocke/helper_rocke.helpers.sweep.h"
#include "rocke/helper_rocke.helpers.tensor_view.h"
#include "rocke/instance_batchnorm2d_bwd_internal.h"
#include "rocke/ir.h"
#include "rocke/ir_internal.h" /* rocke_i_set_err */
#include "rocke/lower_llvm.h"

/* ------------------------------------------------------------------ *
 * spec defaults / properties
 * ------------------------------------------------------------------ */

rocke_batchnorm2d_spec_t rocke_batchnorm2d_spec_default(void)
{
    rocke_batchnorm2d_spec_t s;
    s.n = 0; /* required: caller must set */
    s.c = 0; /* required: caller must set */
    s.h = 0; /* required: caller must set */
    s.w = 0; /* required: caller must set */
    s.block_size = 256;
    s.vec = 4;
    s.dtype = "f16";
    s.out_dtype = "";
    s.training = true;
    s.channels_per_block = 1;
    s.n_groups = 1;
    s.fast_reduce = false;
    s.wave_size = 64;
    s.dynamic = false;
    s.name = "rocke_batchnorm2d_fwd";
    s.reg_chunks = 0;
    s.ragged = false;
    return s;
}

int rocke_batchnorm2d_hw(const rocke_batchnorm2d_spec_t* spec)
{
    if(spec == NULL)
    {
        return 0;
    }
    return spec->h * spec->w;
}

int rocke_batchnorm2d_n_per_channel(const rocke_batchnorm2d_spec_t* spec)
{
    if(spec == NULL)
    {
        return 0;
    }
    return spec->n * spec->h * spec->w;
}

int rocke_batchnorm2d_elems_per_thread(const rocke_batchnorm2d_spec_t* spec)
{
    if(spec == NULL || spec->block_size == 0)
    {
        return 0;
    }
    return rocke_batchnorm2d_n_per_channel(spec) / spec->block_size;
}

/* BatchNorm2DSpec.kernel_name():
 *   kernel_name_join(self.name, self.dtype, f"N{n}C{c}H{h}W{w}", f"b{block_size}",
 *                    f"v{vec}",
 *                    f"cpb{channels_per_block}" if channels_per_block != 1 else "",
 *                    f"ng{n_groups}" if n_groups != 1 else "",
 *                    f"k{reg_chunks}" if reg_chunks else "",
 *                    flags={"rg": ragged, "train": training, "fr": fast_reduce,
 *                           "dyn": dynamic, **bn_out_name_flag(self)})
 * kernel_name_join drops empty-string parts, so empty part_cpb/part_ng (the
 * channels_per_block==1 / n_groups==1 defaults) reproduce the pre-lever name
 * exactly. */
rocke_status_t
    rocke_batchnorm2d_kernel_name(const rocke_batchnorm2d_spec_t* spec, char* out, size_t out_cap)
{
    char part_dims[64];
    char part_b[32];
    char part_v[32];
    char part_cpb[32];
    char part_ng[32];
    char part_k[32];
    const char* parts[7];
    const char* flag_names[5];
    int flag_on[5];
    char out_flag[16];

    if(spec == NULL || out == NULL)
    {
        return ROCKE_ERR_VALUE;
    }

    /* A dynamic kernel reads N/C/H/W at run time: its n/c/h/w are
     * placeholders that change no code, so they stay out of its name. */
    if(spec->dynamic)
    {
        part_dims[0] = '\0';
    }
    else
    {
        snprintf(part_dims, sizeof part_dims, "N%dC%dH%dW%d", spec->n, spec->c, spec->h, spec->w);
    }
    snprintf(part_b, sizeof part_b, "b%d", spec->block_size);
    snprintf(part_v, sizeof part_v, "v%d", spec->vec);
    if(spec->channels_per_block != 1)
    {
        snprintf(part_cpb, sizeof part_cpb, "cpb%d", spec->channels_per_block);
    }
    else
    {
        part_cpb[0] = '\0';
    }
    if(spec->n_groups != 1)
    {
        snprintf(part_ng, sizeof part_ng, "ng%d", spec->n_groups);
    }
    else
    {
        part_ng[0] = '\0';
    }
    if(spec->reg_chunks)
    {
        snprintf(part_k, sizeof part_k, "k%d", spec->reg_chunks);
    }
    else
    {
        part_k[0] = '\0';
    }

    parts[0] = spec->dtype;
    parts[1] = part_dims;
    parts[2] = part_b;
    parts[3] = part_v;
    parts[4] = part_cpb;
    parts[5] = part_ng;
    parts[6] = part_k;

    flag_names[0] = "rg";
    flag_on[0] = spec->ragged ? 1 : 0;
    flag_names[1] = "train";
    flag_on[1] = spec->training ? 1 : 0;
    flag_names[2] = "fr";
    flag_on[2] = spec->fast_reduce ? 1 : 0;
    flag_names[3] = "dyn";
    flag_on[3] = spec->dynamic ? 1 : 0;
    flag_on[4]
        = rocke_bn_out_name_flag(spec->dtype, spec->out_dtype, true, out_flag, sizeof out_flag);
    flag_names[4] = out_flag;

    return rocke_kernel_name_join(spec->name, parts, 7, flag_names, flag_on, 5, out, out_cap, NULL);
}

/* ------------------------------------------------------------------ *
 * is_valid_spec
 * ------------------------------------------------------------------ */

/* allowed_dtypes / allowed_vecs of is_valid_spec's IOSpecRule. */
static const char* const k_bn_dtypes[] = {"f16", "fp16", "bf16", "f32"};
static const int k_bn_vecs_16[] = {2, 4, 8};
static const int k_bn_vecs_f32[] = {2, 4};
/* The register-cached forward also admits vec 1. */
static const int k_bn_vecs_16_cached[] = {1, 2, 4, 8};
static const int k_bn_vecs_f32_cached[] = {1, 2, 4};

static void bn_set_reason(char* reason, size_t reason_cap, const char* msg)
{
    rocke_spec_set_reason(reason, reason_cap, msg);
}

/* Rule helpers shared by rocke_batchnorm2d_is_valid_spec and
 * rocke_batchnorm2d_is_valid_split_spec, mirroring batchnorm2d.py's
 * _shape_reason / _channels_reason / _wave_reason / _launch_reason. Each
 * writes Python's text, values included, and returns false on a refusal. */

/* Positive n, c, h, w; with `bounded`, at most 2**31-1 elements: every
 * address the kernels compute is i32, and past that the index wraps onto the
 * wrong rows. */
static bool bn_shape_ok(int n, int c, int h, int w, bool bounded, char* reason, size_t reason_cap)
{
    long long elems;
    if(n <= 0 || c <= 0 || h <= 0 || w <= 0)
    {
        bn_set_reason(reason, reason_cap, "n, c, h, w must all be positive");
        return false;
    }
    elems = (long long)n * (long long)c * (long long)h * (long long)w;
    if(bounded && elems > 2147483647LL)
    {
        rocke_spec_set_reasonf(
            reason, reason_cap, "n*c*h*w %lld > 2**31-1; i32 addressing would wrap", elems);
        return false;
    }
    return true;
}

/* A static kernel unrolls its N-loop at build time, so its body grows linearly
 * with n: refuse n > 128. The reason states only the cap: each caller
 * names its own remedy (a dynamic spec for a larger batch). Mirrors batchnorm2d_static_n_reason
 * and STATIC_N_MAX. */
#define BN_STATIC_N_MAX 128
static bool bn_static_n_ok(int n, char* reason, size_t reason_cap)
{
    if(n > BN_STATIC_N_MAX)
    {
        rocke_spec_set_reasonf(reason,
                               reason_cap,
                               "n %d > %d: the static kernel unrolls the N-loop at build time "
                               "(code size grows linearly with n)",
                               n,
                               BN_STATIC_N_MAX);
        return false;
    }
    return true;
}

/* Training needs n*h*w > 1 values per channel: the unbiased RunningVar
 * update multiplies by n*h*w / (n*h*w - 1). Mirrors batchnorm2d_count_reason. */
static bool bn_count_ok(int n, int h, int w, bool training, char* reason, size_t reason_cap)
{
    if(training && (long long)n * h * w == 1)
    {
        bn_set_reason(reason,
                      reason_cap,
                      "training needs more than one value per channel (n*h*w =="
                      " 1): the unbiased running variance divides by n*h*w - 1");
        return false;
    }
    return true;
}

/* Positive channels_per_block; with `divisible`, dividing c (otherwise the
 * last channels are never normalized). */
static bool bn_channels_ok(int c, int cpb, bool divisible, char* reason, size_t reason_cap)
{
    if(cpb <= 0)
    {
        bn_set_reason(reason, reason_cap, "channels_per_block must be positive");
        return false;
    }
    if(divisible && c % cpb != 0)
    {
        rocke_spec_set_reasonf(
            reason, reason_cap, "c %d not divisible by channels_per_block %d", c, cpb);
        return false;
    }
    return true;
}

/* wave_size a positive power of two equal to the target's, and, for
 * fast_reduce, block_size a whole number of waves. */
static bool bn_wave_ok(int wave_size,
                       int block_size,
                       bool fast_reduce,
                       const rocke_archtarget_t* target,
                       const char* arch,
                       char* reason,
                       size_t reason_cap)
{
    if(wave_size <= 0 || (wave_size & (wave_size - 1)) != 0)
    {
        rocke_spec_set_reasonf(
            reason, reason_cap, "wave_size %d must be a positive power of two", wave_size);
        return false;
    }
    if(wave_size != target->wave_size)
    {
        rocke_spec_set_reasonf(reason,
                               reason_cap,
                               "wave_size %d does not match %s's real wave size %d",
                               wave_size,
                               arch,
                               target->wave_size);
        return false;
    }
    if(fast_reduce && block_size % wave_size != 0)
    {
        rocke_spec_set_reasonf(reason,
                               reason_cap,
                               "fast_reduce requires block_size %d divisible by wave_size %d",
                               block_size,
                               wave_size);
        return false;
    }
    return true;
}

/* validate_io(IOSpecRule(dtype, block_size, vec)) with no n_per_block rule:
 * the H*W tail is masked, never exact-fit. With `bn_vecs`, the rule takes
 * is_valid_spec's allowed dtypes (f16 / bf16 / f32) and vecs (2/4/8, f32
 * 2/4; `cached`, the register-cached forward, adds vec 1 in front);
 * otherwise IOSpecRule's defaults. */
static bool bn_io_ok_vecs(const char* dtype,
                          int block_size,
                          int vec,
                          bool bn_vecs,
                          bool cached,
                          char* reason,
                          size_t reason_cap)
{
    rocke_io_spec_rule_t rule;
    rocke_arena_t arena;
    const char* why = NULL;
    int io_ok;

    /* init leaves n_per_block and max_elems_per_thread unset (None); the
     * static path checks its per-thread cap separately. */
    rocke_io_spec_rule_init(&rule, dtype, block_size, vec);
    if(bn_vecs)
    {
        rule.allowed_dtypes = k_bn_dtypes;
        rule.num_allowed_dtypes = sizeof k_bn_dtypes / sizeof k_bn_dtypes[0];
        if(dtype != NULL && strcmp(dtype, "f32") == 0)
        {
            rule.allowed_vecs = cached ? k_bn_vecs_f32_cached : k_bn_vecs_f32;
            rule.num_allowed_vecs = cached ? sizeof k_bn_vecs_f32_cached / sizeof(int)
                                           : sizeof k_bn_vecs_f32 / sizeof(int);
        }
        else
        {
            rule.allowed_vecs = cached ? k_bn_vecs_16_cached : k_bn_vecs_16;
            rule.num_allowed_vecs = cached ? sizeof k_bn_vecs_16_cached / sizeof(int)
                                           : sizeof k_bn_vecs_16 / sizeof(int);
        }
    }
    if(rocke_arena_init(&arena, 4096) != ROCKE_OK)
    {
        bn_set_reason(reason, reason_cap, "arena init failed");
        return false;
    }
    io_ok = rocke_validate_io(&arena, &rule, &why);
    if(!io_ok)
    {
        bn_set_reason(reason, reason_cap, why != NULL ? why : "validate_io failed");
    }
    rocke_arena_destroy(&arena);
    return io_ok != 0;
}

static bool bn_io_ok(const char* dtype, int block_size, int vec, char* reason, size_t reason_cap)
{
    return bn_io_ok_vecs(dtype, block_size, vec, false, false, reason, reason_cap);
}

/* block_size within the target's thread limit and, when the kernel reduces,
 * the three f32 Welford LDS buffers within its LDS. */
static bool bn_launch_ok(int block_size,
                         bool needs_lds,
                         const rocke_archtarget_t* target,
                         const char* arch,
                         char* reason,
                         size_t reason_cap)
{
    int max_thr = rocke_archtarget_max_threads_per_block(target);
    long bytes_lds;
    if(block_size > max_thr)
    {
        rocke_spec_set_reasonf(reason,
                               reason_cap,
                               "block_size %d > max_threads_per_block %d on %s",
                               block_size,
                               max_thr,
                               arch);
        return false;
    }
    if(needs_lds)
    {
        bytes_lds = (long)3 * (long)block_size * 4L;
        if(!rocke_archtarget_fits_lds(target, bytes_lds))
        {
            rocke_spec_set_reasonf(reason,
                                   reason_cap,
                                   "LDS budget %ld > %d cap on %s",
                                   bytes_lds,
                                   target->lds_capacity_bytes,
                                   arch);
            return false;
        }
    }
    return true;
}

/* Resolve `arch` (NULL => "gfx950") to its target, or write Python's
 * unknown-target text. */
static const rocke_archtarget_t* bn_target(const char** arch, char* reason, size_t reason_cap)
{
    const rocke_archtarget_t* target;
    if(*arch == NULL)
    {
        *arch = "gfx950";
    }
    target = rocke_archtarget_from_gfx(*arch);
    if(target == NULL)
    {
        rocke_spec_set_reasonf(reason, reason_cap, "unknown gfx target '%s'", *arch);
    }
    return target;
}

bool rocke_batchnorm2d_is_valid_spec(const rocke_batchnorm2d_spec_t* spec,
                                     const char* arch,
                                     char* reason,
                                     size_t reason_cap)
{
    const rocke_archtarget_t* target;
    int elems;
    bool two_pass;

    if(reason != NULL && reason_cap > 0)
    {
        reason[0] = '\0';
    }
    if(spec == NULL)
    {
        bn_set_reason(reason, reason_cap, "null spec");
        return false;
    }
    target = bn_target(&arch, reason, reason_cap);
    if(target == NULL)
    {
        return false;
    }

    {
        const char* why = rocke_bn_out_dtype_error(spec->dtype, spec->out_dtype);
        if(why != NULL)
        {
            bn_set_reason(reason, reason_cap, why);
            return false;
        }
    }

    /* In dynamic mode n/h/w are compile-time capacity placeholders, not the
     * real shape, so the i32 element bound does not apply here -- the
     * dispatcher's dynamic candidates refuse a runtime shape that would
     * overflow i32 addressing instead. */
    if(!bn_shape_ok(spec->n, spec->c, spec->h, spec->w, !spec->dynamic, reason, reason_cap))
    {
        return false;
    }
    if(!spec->dynamic
       && (!bn_static_n_ok(spec->n, reason, reason_cap)
           || !bn_count_ok(spec->n, spec->h, spec->w, spec->training, reason, reason_cap)))
    {
        return false;
    }

    /* In dynamic mode spec->c is a capacity placeholder: "CPB divides C"
     * moves to a dispatch-time admission check against the REAL runtime C. */
    if(!bn_channels_ok(spec->c, spec->channels_per_block, !spec->dynamic, reason, reason_cap))
    {
        return false;
    }

    if(spec->n_groups <= 0)
    {
        bn_set_reason(reason, reason_cap, "n_groups must be positive");
        return false;
    }
    if(spec->block_size % spec->n_groups != 0)
    {
        rocke_spec_set_reasonf(reason,
                               reason_cap,
                               "block_size %d not divisible by n_groups %d",
                               spec->block_size,
                               spec->n_groups);
        return false;
    }
    if(!spec->dynamic && spec->n % spec->n_groups != 0)
    {
        rocke_spec_set_reasonf(
            reason, reason_cap, "n %d not divisible by n_groups %d", spec->n, spec->n_groups);
        return false;
    }

    if(spec->reg_chunks)
    {
        if(!rocke_bn_reg_chunks_ok(spec->reg_chunks))
        {
            bn_set_reason(reason, reason_cap, ROCKE_BN_REG_CHUNKS_REASON);
            return false;
        }
        if(!(spec->dynamic && spec->training))
        {
            bn_set_reason(
                reason, reason_cap, "register-cached forward is the dynamic training kind");
            return false;
        }
        if(spec->channels_per_block != 1 || spec->n_groups != 1)
        {
            bn_set_reason(
                reason, reason_cap, "register-cached forward is one channel per CTA, one group");
            return false;
        }
        /* A wave_size <= 0 is left to the wave rule below. */
        if(spec->wave_size > 0 && spec->block_size % spec->wave_size != 0)
        {
            bn_set_reason(reason, reason_cap, "block_size must be a wave multiple");
            return false;
        }
    }
    else if(spec->ragged)
    {
        bn_set_reason(reason, reason_cap, "ragged applies to the register-cached forward only");
        return false;
    }

    if(spec->fast_reduce && !spec->training)
    {
        bn_set_reason(
            reason,
            reason_cap,
            "fast_reduce requires training=True (inference has no reduction to speed up)");
        return false;
    }
    if(!bn_wave_ok(
           spec->wave_size, spec->block_size, spec->fast_reduce, target, arch, reason, reason_cap))
    {
        return false;
    }

    /* block_size is the real launch parameter (one CTA's thread count), so it
     * alone -- not hw_threads = block_size/n_groups -- must come from the
     * allowed-block-sizes set; both n_groups paths mask their H*W tail.
     * f32 data: 4 or 2 elements per thread (16 B / 8 B accesses); 8 would be
     * a 32 B access per thread and is not a candidate. */
    if(!bn_io_ok_vecs(spec->dtype,
                      spec->block_size,
                      spec->vec,
                      true,
                      spec->reg_chunks != 0,
                      reason,
                      reason_cap))
    {
        return false;
    }

    if(!spec->dynamic)
    {
        /* The dynamic path always streams X twice (no per-sample register
         * cache), so it carries no VGPR cap; n/h/w are capacity
         * placeholders there, not the real shape. */
        elems = rocke_batchnorm2d_elems_per_thread(spec);
        two_pass = rocke_row_norm_needs_two_pass(elems, ROCKE_REGISTER_TILE_MAX_ELEMS_PER_THREAD);
        if(!two_pass && elems > ROCKE_REGISTER_TILE_MAX_ELEMS_PER_THREAD)
        {
            rocke_spec_set_reasonf(
                reason,
                reason_cap,
                "elems_per_thread %d > %d; pick a larger block_size or a multi-pass kernel",
                elems,
                ROCKE_REGISTER_TILE_MAX_ELEMS_PER_THREAD);
            return false;
        }
    }

    /* Inference does no reduction, so it allocates no Welford LDS and is
     * exempt from the budget check. */
    return bn_launch_ok(spec->block_size, spec->training, target, arch, reason, reason_cap);
}

/* hw_row_split(hw, threads, vec) -> (ept_row, main_elems_per_row,
 * tail_chunks): one H*W row over `threads` lanes as a vectorized main sweep of
 * whole threads*vec chunks plus `tail_chunks` masked scalar passes. Mirrors
 * batchnorm2d.py::hw_row_split, the one home of this rule. */
static void bn_hw_row_split(
    int hw, int threads, int vec, int* ept_row, int* main_elems_per_row, int* tail_chunks)
{
    int tail_per_row;
    *ept_row = (hw / (threads * vec)) * vec;
    *main_elems_per_row = *ept_row * threads;
    tail_per_row = hw - *main_elems_per_row;
    *tail_chunks = tail_per_row ? (tail_per_row + threads - 1) / threads : 0;
}

/* ------------------------------------------------------------------ *
 * tree_reduce combiner cookie: forward b.fadd as a rocke_combine_fn.
 * ------------------------------------------------------------------ */

static rocke_value_t*
    bn_fadd_combine(rocke_ir_builder_t* b, rocke_value_t* a, rocke_value_t* c, void* user)
{
    (void)user;
    return rocke_b_fadd(b, a, c);
}

/* ------------------------------------------------------------------ *
 * Shared parameter / statistic ABI (Python "Shared parameter / statistic
 * ABI of every batchnorm kind" section). Declared in
 * instance_batchnorm2d_bwd_internal.h.
 * ------------------------------------------------------------------ */

static const char* const k_bn_out_dtypes[] = {"f16", "bf16", "f32"};

const char* rocke_bn_out_dtype(const char* dtype, const char* out_dtype)
{
    return (out_dtype != NULL && out_dtype[0] != '\0') ? out_dtype : dtype;
}

bool rocke_bn_out_is_mixed(const char* dtype, const char* out_dtype)
{
    const char* od = rocke_bn_out_dtype(dtype, out_dtype);
    if(od == NULL || dtype == NULL)
        return od != dtype;
    return strcmp(od, dtype) != 0;
}

const char* rocke_bn_out_dtype_error(const char* dtype, const char* out_dtype)
{
    size_t i;
    bool known = false;
    if(out_dtype == NULL || out_dtype[0] == '\0'
       || (dtype != NULL && strcmp(out_dtype, dtype) == 0))
        return NULL;
    for(i = 0; i < sizeof k_bn_out_dtypes / sizeof k_bn_out_dtypes[0]; ++i)
        if(strcmp(out_dtype, k_bn_out_dtypes[i]) == 0)
            known = true;
    if(!known)
        return "out_dtype must be one of ('f16', 'bf16', 'f32')";
    if(dtype != NULL && (strcmp(dtype, "f16") == 0 || strcmp(dtype, "bf16") == 0)
       && strcmp(out_dtype, "f32") == 0)
        return NULL;
    return "out_dtype is not supported with this dtype: only the f32 upcast of an f16 / bf16 "
           "tensor is";
}

int rocke_bn_out_name_flag(
    const char* dtype, const char* out_dtype, bool used, char* buf, size_t cap)
{
    if(used && rocke_bn_out_is_mixed(dtype, out_dtype))
    {
        snprintf(buf, cap, "o%s", rocke_bn_out_dtype(dtype, out_dtype));
        return 1;
    }
    if(cap > 0)
        buf[0] = '\0';
    return 0;
}

rocke_value_t* rocke_bn_f32_param(rocke_ir_builder_t* b, const char* name, int access)
{
    return rocke_bn_ptr_param(b, name, rocke_f32(), access, 0);
}

void rocke_bn_gamma_beta_params(rocke_ir_builder_t* b, rocke_value_t** gamma, rocke_value_t** beta)
{
    *gamma = rocke_bn_f32_param(b, "Gamma", ROCKE_BN_PARAM_READONLY);
    *beta = rocke_bn_f32_param(b, "Beta", ROCKE_BN_PARAM_READONLY);
}

void rocke_bn_stat_ptr_params(rocke_ir_builder_t* b, rocke_bn_stat_ptrs_t* st)
{
    st->rm_in = rocke_b_param(b, "RunningMeanIn", rocke_ptr_type(b, rocke_f32(), "global"), NULL);
    st->rv_in = rocke_b_param(b, "RunningVarIn", rocke_ptr_type(b, rocke_f32(), "global"), NULL);
    st->rm_out = rocke_b_param(b, "RunningMeanOut", rocke_ptr_type(b, rocke_f32(), "global"), NULL);
    st->rv_out = rocke_b_param(b, "RunningVarOut", rocke_ptr_type(b, rocke_f32(), "global"), NULL);
    st->saved_mean = rocke_bn_f32_param(b, "SavedMean", ROCKE_BN_PARAM_WRITEONLY);
    st->saved_inv_std = rocke_bn_f32_param(b, "SavedInvStd", ROCKE_BN_PARAM_WRITEONLY);
}

void rocke_bn_infer_stat_params(rocke_ir_builder_t* b, rocke_value_t** mean, rocke_value_t** var)
{
    *mean = rocke_bn_f32_param(b, "Mean", ROCKE_BN_PARAM_READONLY);
    *var = rocke_bn_f32_param(b, ROCKE_BN_INFER_STAT_PARAM, ROCKE_BN_PARAM_READONLY);
}

void rocke_bn_infer_scalar_params(rocke_ir_builder_t* b,
                                  rocke_value_t** eps,
                                  rocke_value_t** inv_flag)
{
    *eps = rocke_b_param(b, "eps", rocke_f32(), NULL);
    *inv_flag = rocke_b_param(b, ROCKE_BN_INFER_FLAG_PARAM, rocke_i32(), NULL);
}

rocke_value_t* rocke_bn_inv_flag_set(rocke_ir_builder_t* b, rocke_value_t* inv_flag)
{
    rocke_value_t* zero = rocke_b_const_i32(b, 0);
    return rocke_b_cmp_ne(b, inv_flag, zero);
}

rocke_value_t* rocke_bn_ptr_nonnull(rocke_ir_builder_t* b, rocke_value_t* ptr)
{
    rocke_value_t* addr = rocke_b_global_ptr_to_i64(b, ptr);
    rocke_value_t* zero = rocke_b_const_i64(b, 0);
    return rocke_b_cmp_ne(b, addr, zero);
}

rocke_value_t* rocke_bn_unbias_factor(rocke_ir_builder_t* b, rocke_value_t* count)
{
    rocke_value_t* one = rocke_b_const_f32(b, 1.0);
    rocke_value_t* cm1 = rocke_b_fsub(b, count, one);
    rocke_value_t* one2 = rocke_b_const_f32(b, 1.0);
    rocke_value_t* den = rocke_b_fmax(b, cm1, one2);
    return rocke_b_fdiv(b, count, den);
}

void rocke_bn_running_update(rocke_ir_builder_t* b,
                             const rocke_bn_stat_ptrs_t* st,
                             rocke_value_t* ch,
                             rocke_value_t* mean,
                             rocke_value_t* var,
                             rocke_value_t* unbias,
                             rocke_value_t* momentum)
{
    rocke_value_t* old_mean = rocke_b_global_load_f32(b, st->rm_in, ch, 4);
    rocke_value_t* old_var = rocke_b_global_load_f32(b, st->rv_in, ch, 4);
    rocke_value_t* one = rocke_b_const_f32(b, 1.0);
    rocke_value_t* one_minus = rocke_b_fsub(b, one, momentum);
    rocke_value_t* m1 = rocke_b_fmul(b, one_minus, old_mean);
    rocke_value_t* m2 = rocke_b_fmul(b, momentum, mean);
    rocke_value_t* new_mean = rocke_b_fadd(b, m1, m2);
    rocke_value_t *v1, *vu, *v2, *new_var;
    rocke_b_global_store(b, st->rm_out, ch, new_mean, 1);
    v1 = rocke_b_fmul(b, one_minus, old_var);
    vu = rocke_b_fmul(b, var, unbias);
    v2 = rocke_b_fmul(b, momentum, vu);
    new_var = rocke_b_fadd(b, v1, v2);
    rocke_b_global_store(b, st->rv_out, ch, new_var, 1);
}

void rocke_bn_save_stats(rocke_ir_builder_t* b,
                         const rocke_bn_stat_ptrs_t* st,
                         rocke_value_t* ch,
                         rocke_value_t* mean,
                         rocke_value_t* inv_std)
{
    rocke_b_global_store(b, st->saved_mean, ch, mean, 1);
    rocke_b_global_store(b, st->saved_inv_std, ch, inv_std, 1);
}

void rocke_bn_emit_stat_outputs(rocke_ir_builder_t* b,
                                const rocke_bn_stat_ptrs_t* st,
                                rocke_value_t* ch,
                                rocke_value_t* mean,
                                rocke_value_t* var,
                                rocke_value_t* count,
                                rocke_value_t* eps,
                                rocke_value_t* momentum)
{
    {
        rocke_if_t iff = rocke_b_scf_if(b, rocke_bn_ptr_nonnull(b, st->rm_out));
        rocke_b_region_enter(b, iff.then_region);
        {
            rocke_value_t* unbias = rocke_bn_unbias_factor(b, count);
            rocke_bn_running_update(b, st, ch, mean, var, unbias, momentum);
        }
        rocke_b_region_leave(b);
    }
    {
        rocke_if_t iff = rocke_b_scf_if(b, rocke_bn_ptr_nonnull(b, st->saved_mean));
        rocke_b_region_enter(b, iff.then_region);
        {
            rocke_value_t* inv = rocke_b_rsqrt(b, rocke_b_fadd(b, var, eps));
            rocke_bn_save_stats(b, st, ch, mean, inv);
        }
        rocke_b_region_leave(b);
    }
}

/* _reduce_channel_stats: block-reduce one channel's per-thread Welford
 * partials with the reducer fast_reduce picks, then, when x0 is non-NULL,
 * undo the per-channel shift (var is shift-invariant). Mirrors
 * batchnorm2d.py::_reduce_channel_stats; every reducing path calls it. */
static void bn_reduce_channel_stats(rocke_ir_builder_t* b,
                                    bool fast_reduce,
                                    int block_size,
                                    int wave_size,
                                    rocke_value_t* mean_p,
                                    rocke_value_t* m2_p,
                                    rocke_value_t* count,
                                    rocke_value_t* lds_mean,
                                    rocke_value_t* lds_m2,
                                    rocke_value_t* lds_count,
                                    rocke_value_t* tid,
                                    rocke_value_t* x0,
                                    rocke_value_t** out_mean,
                                    rocke_value_t** out_var)
{
    if(fast_reduce)
    {
        rocke_welford_block_reduce_stable_wave_prologue(b,
                                                        mean_p,
                                                        m2_p,
                                                        count,
                                                        lds_mean,
                                                        lds_m2,
                                                        lds_count,
                                                        tid,
                                                        block_size,
                                                        wave_size,
                                                        out_mean,
                                                        out_var);
    }
    else
    {
        rocke_welford_block_reduce_stable(b,
                                          mean_p,
                                          m2_p,
                                          count,
                                          lds_mean,
                                          lds_m2,
                                          lds_count,
                                          tid,
                                          block_size,
                                          out_mean,
                                          out_var);
    }
    if(x0 != NULL)
    {
        *out_mean = rocke_b_fadd(b, *out_mean, x0);
    }
}

rocke_value_t* rocke_bn_inv_std(rocke_ir_builder_t* b,
                                rocke_value_t* inv_flag,
                                rocke_value_t* var_or_inv,
                                rocke_value_t* eps)
{
    rocke_value_t* rs = rocke_b_rsqrt(b, rocke_b_fadd(b, var_or_inv, eps));
    if(inv_flag == NULL)
        return rs;
    return rocke_b_select(b, rocke_bn_inv_flag_set(b, inv_flag), var_or_inv, rs);
}

/* Per-channel shift of the training statistics: the channel's first sample
 * (sample 0, pixel 0). The training sums are accumulated as sum(x - shift) and
 * sum((x - shift)^2), which keeps the variance free of the cancellation
 * E[x^2] - E[x]^2 suffers when the mean dwarfs the spread. Every thread and
 * every block of one channel reads the same element, so split partials of a
 * channel share the shift. Mirrors Python's bn_channel_shift: ``hw_dyn`` is
 * the runtime H*W Value, or NULL to use the compile-time ``hw_static``. */
static rocke_value_t* bn_channel_shift(rocke_ir_builder_t* b,
                                       const char* dtype,
                                       rocke_value_t* X,
                                       rocke_value_t* channel,
                                       rocke_value_t* hw_dyn,
                                       int hw_static)
{
    rocke_value_t* hw = hw_dyn != NULL ? hw_dyn : rocke_b_const_i32(b, hw_static);
    rocke_value_t* flat = rocke_b_mul(b, channel, hw);
    return rocke_b_load_scalar_as_f32(b, X, flat, dtype);
}

rocke_value_t* rocke_bn_channel_shift(rocke_ir_builder_t* b,
                                      const char* dtype,
                                      rocke_value_t* X,
                                      rocke_value_t* channel,
                                      rocke_value_t* hw)
{
    return bn_channel_shift(b, dtype, X, channel, hw, 0);
}

/* x - shift, then 0 outside the row: the masked scalar tail of pass 1. */
static rocke_value_t* bn_masked_shifted(rocke_ir_builder_t* b,
                                        rocke_value_t* valid,
                                        rocke_value_t* x_raw,
                                        rocke_value_t* shift)
{
    rocke_value_t* d = rocke_b_fsub(b, x_raw, shift);
    rocke_value_t* zero_f = rocke_b_const_f32(b, 0.0);
    return rocke_b_select(b, valid, d, zero_f);
}

/* ------------------------------------------------------------------ *
 * pass-1 / pass-2 body contexts (Python closures over nonlocal state).
 * ------------------------------------------------------------------ */

typedef struct bn_pass1_ctx
{
    rocke_value_t* sum_p;
    rocke_value_t* sumsq_p;
    rocke_value_t* shift; /* channel shift (training) */
} bn_pass1_ctx_t;

static void bn_pass1_body(rocke_ir_builder_t* b,
                          rocke_value_t* n_off,
                          rocke_value_t* const* x_scalars,
                          int vec,
                          void* user)
{
    bn_pass1_ctx_t* ctx = (bn_pass1_ctx_t*)user;
    rocke_value_t* sq[8];
    rocke_value_t* xs[8];
    rocke_value_t* part_sum;
    rocke_value_t* part_sumsq;
    int i;

    (void)n_off;
    if(vec > 8)
    {
        return;
    }

    for(i = 0; i < vec; ++i)
    {
        xs[i] = rocke_b_fsub(b, x_scalars[i], ctx->shift);
    }
    for(i = 0; i < vec; ++i)
    {
        sq[i] = rocke_b_fmul(b, xs[i], xs[i]);
    }

    part_sum = rocke_tree_reduce(b, bn_fadd_combine, NULL, xs, vec);
    ctx->sum_p = rocke_b_fadd(b, ctx->sum_p, part_sum);

    part_sumsq = rocke_tree_reduce(b, bn_fadd_combine, NULL, sq, vec);
    ctx->sumsq_p = rocke_b_fadd(b, ctx->sumsq_p, part_sumsq);
}

typedef struct bn_pass2_ctx
{
    bool two_pass;
    bool training;
    int vec;
    const rocke_tile_window_t* x_tile_n;
    rocke_value_t* mean;
    rocke_value_t* scale; /* inv_std * gamma */
    rocke_value_t* beta_v;
} bn_pass2_ctx_t;

static void bn_pass2_body(rocke_ir_builder_t* b,
                          rocke_value_t* n_off,
                          int k,
                          rocke_value_t* const* x_scalars,
                          int num_x,
                          rocke_value_t** out,
                          int vec,
                          void* user)
{
    bn_pass2_ctx_t* ctx = (bn_pass2_ctx_t*)user;
    rocke_value_t* xs[8];
    rocke_value_t* li[2];
    int i;

    (void)k;
    if(vec > 8)
    {
        return;
    }

    if(ctx->two_pass || !ctx->training)
    {
        li[0] = rocke_b_const_i32(b, 0);
        li[1] = n_off;
        rocke_tile_window_load_vec_as_f32(b, ctx->x_tile_n, li, 2, vec, xs);
    }
    else
    {
        for(i = 0; i < vec && i < num_x; ++i)
        {
            xs[i] = x_scalars[i];
        }
    }

    for(i = 0; i < vec; ++i)
    {
        rocke_value_t* dx = rocke_b_fsub(b, xs[i], ctx->mean);
        out[i] = rocke_b_fadd(b, rocke_b_fmul(b, dx, ctx->scale), ctx->beta_v);
    }
}

/* ------------------------------------------------------------------ *
 * build_batchnorm2d_dynamic -- AOT-generic variant (runtime N/H/W)
 *
 * C mirror of Python's _build_batchnorm2d_dynamic: see that function's
 * docstring. Requires channels_per_block == n_groups == 1 (enforced by
 * is_valid_spec). The N-loop is a genuine scf.for (rocke_b_scf_for_iter)
 * carrying the running sum/sumsq/tail-count accumulators; nested inside
 * it, the per-sample H*W sweep is itself a runtime loop
 * (rocke_sweep_row_chunks_dynamic) plus a vec-wide masked scalar tail.
 * ------------------------------------------------------------------ */

static void bn_dyn_pass1_body(rocke_ir_builder_t* b,
                              rocke_value_t* n_off,
                              rocke_value_t* const* x_scalars,
                              int vec,
                              rocke_value_t* const* iter_vars,
                              int num_iter_vars,
                              rocke_value_t** new_iter_vals,
                              void* user)
{
    rocke_value_t* shift = (rocke_value_t*)user; /* channel shift */
    rocke_value_t* ds[8];
    rocke_value_t* sq[8];
    rocke_value_t* part_sum;
    rocke_value_t* part_sumsq;
    int i;
    (void)n_off;
    (void)num_iter_vars;

    if(vec > 8)
    {
        return;
    }
    for(i = 0; i < vec; ++i)
    {
        ds[i] = rocke_b_fsub(b, x_scalars[i], shift);
    }
    for(i = 0; i < vec; ++i)
    {
        sq[i] = rocke_b_fmul(b, ds[i], ds[i]);
    }
    part_sum = rocke_tree_reduce(b, bn_fadd_combine, NULL, ds, vec);
    new_iter_vals[0] = rocke_b_fadd(b, iter_vars[0], part_sum);
    part_sumsq = rocke_tree_reduce(b, bn_fadd_combine, NULL, sq, vec);
    new_iter_vals[1] = rocke_b_fadd(b, iter_vars[1], part_sumsq);
}

typedef struct bn_dyn_pass2_ctx
{
    rocke_value_t* mean;
    rocke_value_t* scale;
    rocke_value_t* beta_v;
    const rocke_tile_window_t* x_tile;
} bn_dyn_pass2_ctx_t;

static void bn_dyn_pass2_body(
    rocke_ir_builder_t* b, rocke_value_t* n_off, rocke_value_t** out, int vec, void* user)
{
    bn_dyn_pass2_ctx_t* ctx = (bn_dyn_pass2_ctx_t*)user;
    rocke_value_t* xs[8];
    rocke_value_t* li[2];
    int i;

    li[0] = rocke_b_const_i32(b, 0);
    li[1] = n_off;
    rocke_tile_window_load_vec_as_f32(b, ctx->x_tile, li, 2, vec, xs);
    for(i = 0; i < vec; ++i)
    {
        rocke_value_t* dx = rocke_b_fsub(b, xs[i], ctx->mean);
        out[i] = rocke_b_fadd(b, rocke_b_fmul(b, dx, ctx->scale), ctx->beta_v);
    }
}

static rocke_kernel_def_t* rocke_build_batchnorm2d_dynamic(rocke_ir_builder_t* b,
                                                           const rocke_batchnorm2d_spec_t* spec)
{
    const rocke_type_t* io_ty;
    const rocke_type_t* out_ty;
    const char* out_dt;
    rocke_value_t* inv_flag = NULL;
    int BS, VEC, CAP;
    rocke_value_t *X, *Gamma, *Beta, *Y;
    rocke_bn_stat_ptrs_t stat;
    rocke_value_t *MeanIn = NULL, *VarIn = NULL;
    rocke_value_t *p_n, *p_c, *p_h, *p_w, *eps = NULL, *momentum = NULL;
    rocke_value_t *HW, *tid, *base_channel, *channel, *y_nn = NULL;
    int CPB, NG;
    int cb;
    rocke_tensor_view_t x_view, y_view;
    rocke_tensor_view_t lds_mean_v, lds_m2_v, lds_count_v;
    rocke_value_t *lds_mean = NULL, *lds_m2 = NULL, *lds_count = NULL;
    rocke_value_t *mean = NULL, *var = NULL, *inv_std, *gamma_v, *beta_v, *scale;
    rocke_stride_t row_stride[2];
    int shape2[2];
    int ldsshape[1];
    int lengths2[2];
    rocke_value_t* origin[2];
    rocke_param_opts_t opts;
    int tc;

    io_ty = rocke_b_io_ir_type(b, spec->dtype);
    if(io_ty == NULL)
        return NULL;
    out_dt = rocke_bn_out_dtype(spec->dtype, spec->out_dtype);
    out_ty = rocke_b_io_ir_type(b, out_dt);
    if(out_ty == NULL)
        return NULL;
    memset(&stat, 0, sizeof stat);
    BS = spec->block_size;
    VEC = spec->vec;
    CPB = spec->channels_per_block;
    NG = spec->n_groups;
    CAP = spec->n * spec->c;
    if(CAP <= 0)
        CAP = 1;

    rocke_attr_set_int(b, &b->kernel->attrs, "max_workgroup_size", BS);

    memset(&opts, 0, sizeof opts);
    opts.noalias = true;
    opts.noalias_set = true;
    opts.readonly = true;
    opts.readonly_set = true;
    opts.align = 16;
    opts.align_set = true;
    X = rocke_b_param(b, "X", rocke_ptr_type(b, io_ty, "global"), &opts);
    rocke_bn_gamma_beta_params(b, &Gamma, &Beta);

    memset(&opts, 0, sizeof opts);
    opts.noalias = true;
    opts.noalias_set = true;
    opts.writeonly = true;
    opts.writeonly_set = true;
    opts.align = 16;
    opts.align_set = true;
    Y = rocke_b_param(b, "Y", rocke_ptr_type(b, out_ty, "global"), &opts);

    if(spec->training)
        rocke_bn_stat_ptr_params(b, &stat);
    else
        rocke_bn_infer_stat_params(b, &MeanIn, &VarIn);

    p_n = rocke_b_param(b, "N", rocke_i32(), NULL);
    p_c = rocke_b_param(b, "C", rocke_i32(), NULL);
    p_h = rocke_b_param(b, "H", rocke_i32(), NULL);
    p_w = rocke_b_param(b, "W", rocke_i32(), NULL);
    if(spec->training)
        eps = rocke_b_param(b, "eps", rocke_f32(), NULL);
    else
        rocke_bn_infer_scalar_params(b, &eps, &inv_flag);
    if(spec->training)
        momentum = rocke_b_param(b, "momentum", rocke_f32(), NULL);

    HW = rocke_b_mul(b, p_h, p_w);
    tid = rocke_b_thread_id_x(b);
    base_channel = rocke_b_block_id_x(b);
    /* A null Y (statistics-only launch) runs both write loops zero times
     * (training only; an inference kernel always writes). */
    if(spec->training)
        y_nn = rocke_bn_ptr_nonnull(b, Y);

    shape2[0] = CAP;
    shape2[1] = CAP;
    row_stride[0] = rocke_stride_value(HW);
    row_stride[1] = rocke_stride_imm(1);
    rocke_make_global_view(&x_view, X, shape2, 2, io_ty, row_stride);
    rocke_make_global_view(&y_view, Y, shape2, 2, out_ty, row_stride);

    if(spec->training)
    {
        ldsshape[0] = BS;
        rocke_make_lds_view(b, &lds_mean_v, rocke_f32(), ldsshape, 1, "lds_mean", NULL);
        rocke_make_lds_view(b, &lds_m2_v, rocke_f32(), ldsshape, 1, "lds_m2", NULL);
        rocke_make_lds_view(b, &lds_count_v, rocke_f32(), ldsshape, 1, "lds_count", NULL);
        lds_mean = lds_mean_v.base;
        lds_m2 = lds_m2_v.base;
        lds_count = lds_count_v.base;
    }

    /* CPB channels, one fully resolved at a time -- same shape as
     * build_batchnorm2d's own CPB loop, including the "every lane done
     * reading channel cb's LDS before any lane writes channel cb+1's LDS"
     * sync. CPB==1 collapses to exactly the pre-CPB-support emission. */
    for(cb = 0; cb < CPB; ++cb)
    {
        if(CPB == 1)
        {
            channel = base_channel;
        }
        else
        {
            {
                rocke_value_t* cb_mul = rocke_b_mul(b, base_channel, rocke_b_const_i32(b, CPB));
                rocke_value_t* cb_const = rocke_b_const_i32(b, cb);
                channel = rocke_b_add(b, cb_mul, cb_const);
            }
            if(spec->training && cb > 0)
            {
                rocke_b_sync(b);
            }
        }

        if(NG == 1)
        {
            if(spec->training)
            {
                rocke_value_t* shift = bn_channel_shift(b, spec->dtype, X, channel, HW, 0);
                rocke_iter_arg_t outer_iter_args[3];
                rocke_for_t outer_for;
                rocke_value_t *sum_p, *sumsq_p, *tail_count_p;
                rocke_value_t *trip_count, *main_per_thread_total, *count_val, *count_safe;
                rocke_value_t *mean_p, *m2_p;

                {
                    /* Python emits scf_for_iter's bound constants (0, 1)
                     * before building its iter_args list, so this must build
                     * them in that order too -- both to match emission order
                     * and because sibling side-effecting call arguments have
                     * unspecified evaluation order in C. */
                    rocke_value_t* c_zero_n0 = rocke_b_const_i32(b, 0);
                    rocke_value_t* c_one_n0 = rocke_b_const_i32(b, 1);

                    outer_iter_args[0].name = "sum_p";
                    outer_iter_args[0].init = rocke_b_const_f32(b, 0.0);
                    outer_iter_args[1].name = "sumsq_p";
                    outer_iter_args[1].init = rocke_b_const_f32(b, 0.0);
                    outer_iter_args[2].name = "tail_count_p";
                    outer_iter_args[2].init = rocke_b_const_f32(b, 0.0);

                    outer_for = rocke_b_scf_for_iter(
                        b, c_zero_n0, p_n, c_one_n0, outer_iter_args, 3, "n0", false, true);
                }
                rocke_b_region_enter(b, outer_for.body);
                {
                    rocke_value_t* n_iv = outer_for.iv;
                    rocke_value_t* row_n = rocke_b_add(b, rocke_b_mul(b, n_iv, p_c), channel);
                    rocke_tile_window_t x_tile_n;
                    rocke_iter_arg_t inner_iter_args[2];
                    rocke_sweep_dynamic_result_t sweep_res;
                    rocke_value_t *sp, *sqp, *tcp;
                    rocke_value_t* new_vals[3];

                    lengths2[0] = 1;
                    lengths2[1] = 1;
                    origin[0] = row_n;
                    origin[1] = rocke_b_const_i32(b, 0);
                    rocke_make_tile_window(&x_tile_n, &x_view, lengths2, origin, 2);

                    inner_iter_args[0].name = "sum_p_hw";
                    inner_iter_args[0].init = outer_for.iter_vars[0];
                    inner_iter_args[1].name = "sumsq_p_hw";
                    inner_iter_args[1].init = outer_for.iter_vars[1];

                    sweep_res = rocke_sweep_row_chunks_dynamic(b,
                                                               &x_tile_n,
                                                               tid,
                                                               BS,
                                                               VEC,
                                                               HW,
                                                               inner_iter_args,
                                                               2,
                                                               NULL,
                                                               bn_dyn_pass1_body,
                                                               shift,
                                                               "hw0");
                    sp = sweep_res.final_iter_vals[0];
                    sqp = sweep_res.final_iter_vals[1];
                    tcp = outer_for.iter_vars[2];

                    for(tc = 0; tc < VEC; ++tc)
                    {
                        rocke_value_t* idx_col = rocke_b_add(
                            b,
                            rocke_b_add(
                                b, sweep_res.main_elems_per_row, rocke_b_const_i32(b, tc * BS)),
                            tid);
                        rocke_value_t* valid = rocke_b_cmp_lt(b, idx_col, HW);
                        rocke_value_t* idx_safe
                            = rocke_b_smin(b, idx_col, rocke_b_sub(b, HW, rocke_b_const_i32(b, 1)));
                        rocke_value_t* flat = rocke_b_add(b, rocke_b_mul(b, row_n, HW), idx_safe);
                        rocke_value_t* x_raw = rocke_b_load_scalar_as_f32(b, X, flat, spec->dtype);
                        rocke_value_t* x_masked = bn_masked_shifted(b, valid, x_raw, shift);
                        rocke_value_t* one_f2 = rocke_b_const_f32(b, 1.0);
                        rocke_value_t* zero_f2 = rocke_b_const_f32(b, 0.0);
                        rocke_value_t* valid_f = rocke_b_select(b, valid, one_f2, zero_f2);
                        sp = rocke_b_fadd(b, sp, x_masked);
                        sqp = rocke_b_fadd(b, sqp, rocke_b_fmul(b, x_masked, x_masked));
                        tcp = rocke_b_fadd(b, tcp, valid_f);
                    }

                    new_vals[0] = sp;
                    new_vals[1] = sqp;
                    new_vals[2] = tcp;
                    rocke_b_scf_yield(b, new_vals, 3);
                }
                rocke_b_region_leave(b);

                sum_p = outer_for.op->results[0];
                sumsq_p = outer_for.op->results[1];
                tail_count_p = outer_for.op->results[2];

                trip_count = rocke_b_div(b, HW, rocke_b_const_i32(b, BS * VEC));
                main_per_thread_total
                    = rocke_b_mul(b, p_n, rocke_b_mul(b, trip_count, rocke_b_const_i32(b, VEC)));
                count_val
                    = rocke_b_fadd(b, rocke_b_sitofp_f32(b, main_per_thread_total), tail_count_p);
                /* A thread can own zero elements (H*W < block_size*vec);
         * max(count,1) keeps its partial at (0, 0, 0) instead of NaN. */
                count_safe = rocke_b_fmax(b, count_val, rocke_b_const_f32(b, 1.0));

                mean_p = rocke_b_fdiv(b, sum_p, count_safe);
                m2_p = rocke_b_fsub(b, sumsq_p, rocke_b_fmul(b, mean_p, sum_p));

                bn_reduce_channel_stats(b,
                                        spec->fast_reduce,
                                        BS,
                                        spec->wave_size,
                                        mean_p,
                                        m2_p,
                                        count_val,
                                        lds_mean,
                                        lds_m2,
                                        lds_count,
                                        tid,
                                        shift,
                                        &mean,
                                        &var);

                {
                    rocke_if_t iff
                        = rocke_b_scf_if(b, rocke_b_cmp_eq(b, tid, rocke_b_const_i32(b, 0)));
                    rocke_b_region_enter(b, iff.then_region);
                    {
                        /* Running variance is Bessel-corrected over M = N * H * W;
                         * Y and SavedInvStd use the biased one. */
                        rocke_value_t* m_total = rocke_b_sitofp_f32(b, rocke_b_mul(b, p_n, HW));
                        rocke_bn_emit_stat_outputs(
                            b, &stat, channel, mean, var, m_total, eps, momentum);
                    }
                    rocke_b_region_leave(b);
                }
            }
            else
            {
                mean = rocke_b_global_load_f32(b, MeanIn, channel, 4);
                var = rocke_b_global_load_f32(b, VarIn, channel, 4);
            }

            inv_std = rocke_bn_inv_std(b, inv_flag, var, eps);
            gamma_v = rocke_b_global_load_f32(b, Gamma, channel, 4);
            beta_v = rocke_b_global_load_f32(b, Beta, channel, 4);
            scale = rocke_b_fmul(b, inv_std, gamma_v);

            {
                rocke_value_t* n1_lo = rocke_b_const_i32(b, 0);
                rocke_value_t* n1_hi = p_n;
                rocke_for_t outer_for2;
                if(y_nn != NULL)
                {
                    rocke_value_t* zero_trip = rocke_b_const_i32(b, 0);
                    n1_hi = rocke_b_select(b, y_nn, p_n, zero_trip);
                }
                outer_for2 = rocke_b_scf_for(b, n1_lo, n1_hi, rocke_b_const_i32(b, 1), "n1");
                rocke_b_region_enter(b, outer_for2.body);
                {
                    rocke_value_t* n_iv = outer_for2.iv;
                    rocke_value_t* row_n = rocke_b_add(b, rocke_b_mul(b, n_iv, p_c), channel);
                    rocke_tile_window_t x_tile_n, y_tile_n;
                    rocke_value_t *trip_count2, *main_elems2;
                    bn_dyn_pass2_ctx_t p2;

                    lengths2[0] = 1;
                    lengths2[1] = 1;
                    origin[0] = row_n;
                    origin[1] = rocke_b_const_i32(b, 0);
                    rocke_make_tile_window(&x_tile_n, &x_view, lengths2, origin, 2);
                    origin[0] = row_n;
                    origin[1] = rocke_b_const_i32(b, 0);
                    rocke_make_tile_window(&y_tile_n, &y_view, lengths2, origin, 2);

                    trip_count2 = rocke_b_div(b, HW, rocke_b_const_i32(b, BS * VEC));
                    main_elems2 = rocke_b_mul(b, trip_count2, rocke_b_const_i32(b, BS * VEC));

                    p2.mean = mean;
                    p2.scale = scale;
                    p2.beta_v = beta_v;
                    p2.x_tile = &x_tile_n;

                    rocke_pass2_row_chunks_dynamic(b,
                                                   &y_tile_n,
                                                   tid,
                                                   BS,
                                                   VEC,
                                                   main_elems2,
                                                   trip_count2,
                                                   NULL,
                                                   bn_dyn_pass2_body,
                                                   &p2,
                                                   "hw1");

                    for(tc = 0; tc < VEC; ++tc)
                    {
                        rocke_value_t* idx_col = rocke_b_add(
                            b, rocke_b_add(b, main_elems2, rocke_b_const_i32(b, tc * BS)), tid);
                        rocke_value_t* valid = rocke_b_cmp_lt(b, idx_col, HW);
                        rocke_if_t iff = rocke_b_scf_if(b, valid);
                        rocke_b_region_enter(b, iff.then_region);
                        {
                            rocke_value_t* flat
                                = rocke_b_add(b, rocke_b_mul(b, row_n, HW), idx_col);
                            rocke_value_t* x_raw
                                = rocke_b_load_scalar_as_f32(b, X, flat, spec->dtype);
                            rocke_value_t* y_val = rocke_b_fadd(
                                b, rocke_b_fmul(b, rocke_b_fsub(b, x_raw, mean), scale), beta_v);
                            rocke_b_store_scalar_from_f32(b, Y, flat, y_val, out_dt);
                        }
                        rocke_b_region_leave(b);
                    }
                }
                rocke_b_region_leave(b);
            }
        } /* if(NG == 1) */
        else
        {
            /* n_groups > 1: N and H*W split across the CTA's threads
         * simultaneously -- runtime-generic counterpart of
         * build_batchnorm2d's n_groups>1 branch. ``og`` ranges over a
         * RUNTIME N // NG instead of a Python/C-build-time one; each
         * thread's sample index is still n_runtime = og*NG + lidihw, and
         * the per-og row sweep is the same sweep_row_chunks_dynamic +
         * masked-tail idiom the n_groups==1 branch uses, just scoped to
         * hw_threads = BS / NG threads and tid_within_row instead of the
         * full block / tid. */
            int hw_threads = BS / NG;
            rocke_value_t* c_hw_threads = rocke_b_const_i32(b, hw_threads);
            rocke_value_t* lidihw = rocke_b_div(b, tid, c_hw_threads);
            rocke_value_t* tid_within_row = rocke_b_mod(b, tid, c_hw_threads);
            rocke_value_t* n_outer_trip = rocke_b_div(b, p_n, rocke_b_const_i32(b, NG));

            if(spec->training)
            {
                rocke_value_t* shift = bn_channel_shift(b, spec->dtype, X, channel, HW, 0);
                rocke_iter_arg_t outer_iter_args_ng[3];
                rocke_for_t outer_for_ng;
                rocke_value_t *sum_p, *sumsq_p, *tail_count_p;
                rocke_value_t *trip_count_ng, *main_per_thread_total_ng, *count_val, *count_safe;
                rocke_value_t *mean_p, *m2_p;

                {
                    /* Sequence these explicitly -- see the NG==1 "n0" loop's
                     * identical note above. */
                    rocke_value_t* c_zero_og0 = rocke_b_const_i32(b, 0);
                    rocke_value_t* c_one_og0 = rocke_b_const_i32(b, 1);

                    outer_iter_args_ng[0].name = "sum_p";
                    outer_iter_args_ng[0].init = rocke_b_const_f32(b, 0.0);
                    outer_iter_args_ng[1].name = "sumsq_p";
                    outer_iter_args_ng[1].init = rocke_b_const_f32(b, 0.0);
                    outer_iter_args_ng[2].name = "tail_count_p";
                    outer_iter_args_ng[2].init = rocke_b_const_f32(b, 0.0);

                    outer_for_ng = rocke_b_scf_for_iter(b,
                                                        c_zero_og0,
                                                        n_outer_trip,
                                                        c_one_og0,
                                                        outer_iter_args_ng,
                                                        3,
                                                        "og0",
                                                        false,
                                                        true);
                }
                rocke_b_region_enter(b, outer_for_ng.body);
                {
                    rocke_value_t* og_iv = outer_for_ng.iv;
                    rocke_value_t* n_runtime_mul = rocke_b_mul(b, og_iv, rocke_b_const_i32(b, NG));
                    rocke_value_t* n_runtime = rocke_b_add(b, n_runtime_mul, lidihw);
                    rocke_value_t* row_n = rocke_b_add(b, rocke_b_mul(b, n_runtime, p_c), channel);
                    rocke_tile_window_t x_tile_n;
                    rocke_iter_arg_t inner_iter_args[2];
                    rocke_sweep_dynamic_result_t sweep_res;
                    rocke_value_t *sp, *sqp, *tcp;
                    rocke_value_t* new_vals[3];

                    lengths2[0] = 1;
                    lengths2[1] = 1;
                    origin[0] = row_n;
                    origin[1] = rocke_b_const_i32(b, 0);
                    rocke_make_tile_window(&x_tile_n, &x_view, lengths2, origin, 2);

                    inner_iter_args[0].name = "sum_p_hw_ng";
                    inner_iter_args[0].init = outer_for_ng.iter_vars[0];
                    inner_iter_args[1].name = "sumsq_p_hw_ng";
                    inner_iter_args[1].init = outer_for_ng.iter_vars[1];

                    sweep_res = rocke_sweep_row_chunks_dynamic(b,
                                                               &x_tile_n,
                                                               tid_within_row,
                                                               hw_threads,
                                                               VEC,
                                                               HW,
                                                               inner_iter_args,
                                                               2,
                                                               NULL,
                                                               bn_dyn_pass1_body,
                                                               shift,
                                                               "hw0_ng");
                    sp = sweep_res.final_iter_vals[0];
                    sqp = sweep_res.final_iter_vals[1];
                    tcp = outer_for_ng.iter_vars[2];

                    for(tc = 0; tc < VEC; ++tc)
                    {
                        rocke_value_t* idx_col
                            = rocke_b_add(b,
                                          rocke_b_add(b,
                                                      sweep_res.main_elems_per_row,
                                                      rocke_b_const_i32(b, tc * hw_threads)),
                                          tid_within_row);
                        rocke_value_t* valid = rocke_b_cmp_lt(b, idx_col, HW);
                        rocke_value_t* idx_safe
                            = rocke_b_smin(b, idx_col, rocke_b_sub(b, HW, rocke_b_const_i32(b, 1)));
                        rocke_value_t* flat = rocke_b_add(b, rocke_b_mul(b, row_n, HW), idx_safe);
                        rocke_value_t* x_raw = rocke_b_load_scalar_as_f32(b, X, flat, spec->dtype);
                        rocke_value_t* x_masked = bn_masked_shifted(b, valid, x_raw, shift);
                        rocke_value_t* one_f2 = rocke_b_const_f32(b, 1.0);
                        rocke_value_t* zero_f2 = rocke_b_const_f32(b, 0.0);
                        rocke_value_t* valid_f = rocke_b_select(b, valid, one_f2, zero_f2);
                        sp = rocke_b_fadd(b, sp, x_masked);
                        sqp = rocke_b_fadd(b, sqp, rocke_b_fmul(b, x_masked, x_masked));
                        tcp = rocke_b_fadd(b, tcp, valid_f);
                    }

                    new_vals[0] = sp;
                    new_vals[1] = sqp;
                    new_vals[2] = tcp;
                    rocke_b_scf_yield(b, new_vals, 3);
                }
                rocke_b_region_leave(b);

                sum_p = outer_for_ng.op->results[0];
                sumsq_p = outer_for_ng.op->results[1];
                tail_count_p = outer_for_ng.op->results[2];

                trip_count_ng = rocke_b_div(b, HW, rocke_b_const_i32(b, hw_threads * VEC));
                main_per_thread_total_ng = rocke_b_mul(
                    b, n_outer_trip, rocke_b_mul(b, trip_count_ng, rocke_b_const_i32(b, VEC)));
                count_val = rocke_b_fadd(
                    b, rocke_b_sitofp_f32(b, main_per_thread_total_ng), tail_count_p);
                count_safe = rocke_b_fmax(b, count_val, rocke_b_const_f32(b, 1.0));

                mean_p = rocke_b_fdiv(b, sum_p, count_safe);
                m2_p = rocke_b_fsub(b, sumsq_p, rocke_b_fmul(b, mean_p, sum_p));

                bn_reduce_channel_stats(b,
                                        spec->fast_reduce,
                                        BS,
                                        spec->wave_size,
                                        mean_p,
                                        m2_p,
                                        count_val,
                                        lds_mean,
                                        lds_m2,
                                        lds_count,
                                        tid,
                                        shift,
                                        &mean,
                                        &var);

                {
                    rocke_if_t iff
                        = rocke_b_scf_if(b, rocke_b_cmp_eq(b, tid, rocke_b_const_i32(b, 0)));
                    rocke_b_region_enter(b, iff.then_region);
                    {
                        /* Running variance is Bessel-corrected over M = N * H * W;
                         * Y and SavedInvStd use the biased one. */
                        rocke_value_t* m_total = rocke_b_sitofp_f32(b, rocke_b_mul(b, p_n, HW));
                        rocke_bn_emit_stat_outputs(
                            b, &stat, channel, mean, var, m_total, eps, momentum);
                    }
                    rocke_b_region_leave(b);
                }
            }
            else
            {
                mean = rocke_b_global_load_f32(b, MeanIn, channel, 4);
                var = rocke_b_global_load_f32(b, VarIn, channel, 4);
            }

            inv_std = rocke_bn_inv_std(b, inv_flag, var, eps);
            gamma_v = rocke_b_global_load_f32(b, Gamma, channel, 4);
            beta_v = rocke_b_global_load_f32(b, Beta, channel, 4);
            scale = rocke_b_fmul(b, inv_std, gamma_v);

            {
                rocke_value_t* og1_lo = rocke_b_const_i32(b, 0);
                rocke_value_t* og1_hi = n_outer_trip;
                rocke_for_t outer_for2_ng;
                if(y_nn != NULL)
                {
                    rocke_value_t* zero_trip = rocke_b_const_i32(b, 0);
                    og1_hi = rocke_b_select(b, y_nn, n_outer_trip, zero_trip);
                }
                outer_for2_ng = rocke_b_scf_for(b, og1_lo, og1_hi, rocke_b_const_i32(b, 1), "og1");
                rocke_b_region_enter(b, outer_for2_ng.body);
                {
                    rocke_value_t* og_iv = outer_for2_ng.iv;
                    rocke_value_t* n_runtime_mul = rocke_b_mul(b, og_iv, rocke_b_const_i32(b, NG));
                    rocke_value_t* n_runtime = rocke_b_add(b, n_runtime_mul, lidihw);
                    rocke_value_t* row_n = rocke_b_add(b, rocke_b_mul(b, n_runtime, p_c), channel);
                    rocke_tile_window_t x_tile_n, y_tile_n;
                    rocke_value_t *trip_count2_ng, *main_elems2_ng;
                    bn_dyn_pass2_ctx_t p2;

                    lengths2[0] = 1;
                    lengths2[1] = 1;
                    origin[0] = row_n;
                    origin[1] = rocke_b_const_i32(b, 0);
                    rocke_make_tile_window(&x_tile_n, &x_view, lengths2, origin, 2);
                    origin[0] = row_n;
                    origin[1] = rocke_b_const_i32(b, 0);
                    rocke_make_tile_window(&y_tile_n, &y_view, lengths2, origin, 2);

                    trip_count2_ng = rocke_b_div(b, HW, rocke_b_const_i32(b, hw_threads * VEC));
                    main_elems2_ng
                        = rocke_b_mul(b, trip_count2_ng, rocke_b_const_i32(b, hw_threads * VEC));

                    p2.mean = mean;
                    p2.scale = scale;
                    p2.beta_v = beta_v;
                    p2.x_tile = &x_tile_n;

                    rocke_pass2_row_chunks_dynamic(b,
                                                   &y_tile_n,
                                                   tid_within_row,
                                                   hw_threads,
                                                   VEC,
                                                   main_elems2_ng,
                                                   trip_count2_ng,
                                                   NULL,
                                                   bn_dyn_pass2_body,
                                                   &p2,
                                                   "hw1_ng");

                    for(tc = 0; tc < VEC; ++tc)
                    {
                        rocke_value_t* idx_col = rocke_b_add(
                            b,
                            rocke_b_add(b, main_elems2_ng, rocke_b_const_i32(b, tc * hw_threads)),
                            tid_within_row);
                        rocke_value_t* valid = rocke_b_cmp_lt(b, idx_col, HW);
                        rocke_if_t iff = rocke_b_scf_if(b, valid);
                        rocke_b_region_enter(b, iff.then_region);
                        {
                            rocke_value_t* flat
                                = rocke_b_add(b, rocke_b_mul(b, row_n, HW), idx_col);
                            rocke_value_t* x_raw
                                = rocke_b_load_scalar_as_f32(b, X, flat, spec->dtype);
                            rocke_value_t* y_val = rocke_b_fadd(
                                b, rocke_b_fmul(b, rocke_b_fsub(b, x_raw, mean), scale), beta_v);
                            rocke_b_store_scalar_from_f32(b, Y, flat, y_val, out_dt);
                        }
                        rocke_b_region_leave(b);
                    }
                }
                rocke_b_region_leave(b);
            }
        } /* else NG > 1 */
    } /* for(cb = 0; cb < CPB; ++cb) */

    if(!rocke_ir_builder_ok(b))
        return NULL;
    return b->kernel;
}

/* ------------------------------------------------------------------ *
 * build_batchnorm2d
 * ------------------------------------------------------------------ */

/* ------------------------------------------------------------------ *
 * register-cached training forward
 * ------------------------------------------------------------------ */

bool rocke_batchnorm2d_train_cached_admits(const rocke_batchnorm2d_spec_t* spec,
                                           long long n,
                                           long long c,
                                           long long h,
                                           long long w,
                                           char* reason,
                                           size_t reason_cap)
{
    if(spec == NULL)
    {
        bn_set_reason(reason, reason_cap, "null spec");
        return false;
    }
    return rocke_bn_cached_admits(spec->ragged,
                                  spec->vec,
                                  spec->reg_chunks,
                                  spec->block_size,
                                  n,
                                  c,
                                  h,
                                  w,
                                  reason,
                                  reason_cap);
}

/* Python _train_block_sums2: block-wide sums of two per-thread f32 partials in
 * one reduction round (result on every lane); fast_reduce = the wave
 * butterflies, otherwise one paired LDS tree. */
static void bn_train_block_sums2(rocke_ir_builder_t* b,
                                 const rocke_batchnorm2d_spec_t* spec,
                                 rocke_value_t* const vals[2],
                                 rocke_value_t* const lds[2],
                                 rocke_value_t* tid,
                                 rocke_value_t* out[2])
{
    if(spec->fast_reduce)
    {
        rocke_bn_wave_block_sums(b, spec->block_size, spec->wave_size, 2, vals, lds, tid, out);
        return;
    }
    (void)rocke_block_lds_reduce_pair(b,
                                      vals[0],
                                      vals[1],
                                      lds[0],
                                      lds[1],
                                      tid,
                                      spec->block_size,
                                      ROCKE_REDUCE_SUM,
                                      ROCKE_REDUCE_SUM,
                                      &out[0],
                                      &out[1]);
}

/* build_batchnorm2d_train_cached: register-cached single-pass training forward
 * (dynamic N/H/W), one CTA per channel. Every thread loads its reg_chunks
 * chunks of X up front; the statistics come from the registers in one
 * reduction round of the shifted sums sum(x - s), sum((x - s)^2) (s = the
 * channel's first sample) and Y is written from the same registers. Blocks of
 * up to 512 threads prefetch the running statistics next to the chunk loads
 * and write the statistics after the stores; a 1024-thread block keeps the
 * statistics epilogue ahead of the stores (its extra live values would spill
 * the deep caches). Same ABI as the dynamic training kernel; a null Y skips
 * the write pass. */
static rocke_kernel_def_t* bn_build_train_cached(rocke_ir_builder_t* b,
                                                 const rocke_batchnorm2d_spec_t* spec,
                                                 const char* arch)
{
    char why[256];
    const rocke_type_t* io_ty;
    const rocke_type_t* out_ty;
    const char* out_dt;
    int BS, VEC, K, j, i;
    bool early;
    rocke_value_t *X, *Gamma, *Beta, *Y;
    rocke_bn_stat_ptrs_t stat;
    rocke_value_t *p_n, *p_c, *p_h, *p_w, *eps, *momentum;
    rocke_value_t *HW, *total, *tid, *channel, *zero, *c;
    rocke_bn_cached_geom_t geom;
    rocke_value_t* lds[2];
    rocke_value_t* valid[ROCKE_BN_MAX_REG_CHUNKS];
    rocke_value_t* flats[ROCKE_BN_MAX_REG_CHUNKS];
    rocke_value_t* lane_ok[ROCKE_BN_MAX_REG_CHUNKS][8];
    rocke_value_t* xs[ROCKE_BN_MAX_REG_CHUNKS][8];
    rocke_value_t *gamma_v, *beta_v, *shift, *is_t0, *run_nn;
    rocke_value_t *old_mean = NULL, *old_var = NULL;
    rocke_value_t *sd, *sq, *m_f, *inv_m, *mean_d, *mean, *var, *inv_std, *scale;
    rocke_value_t* ds[8];
    rocke_value_t* tmp[8];
    rocke_param_opts_t opts;

    if(!rocke_batchnorm2d_is_valid_spec(spec, arch, why, sizeof why) || !spec->reg_chunks)
    {
        rocke_i_set_err(b,
                        ROCKE_ERR_VALUE,
                        "invalid batchnorm2d cached training spec: %s",
                        why[0] != '\0' ? why : "reg_chunks == 0");
        return NULL;
    }
    if(spec->reg_chunks > ROCKE_BN_MAX_REG_CHUNKS || spec->vec > 8)
    {
        rocke_i_set_err(b, ROCKE_ERR_VALUE, "invalid batchnorm2d cached training spec");
        return NULL;
    }
    io_ty = rocke_b_io_ir_type(b, spec->dtype);
    out_dt = rocke_bn_out_dtype(spec->dtype, spec->out_dtype);
    out_ty = rocke_b_io_ir_type(b, out_dt);
    if(io_ty == NULL || out_ty == NULL)
    {
        return NULL;
    }
    BS = spec->block_size;
    VEC = spec->vec;
    K = spec->reg_chunks;

    rocke_attr_set_int(b, &b->kernel->attrs, "max_workgroup_size", BS);
    memset(&opts, 0, sizeof opts);
    opts.noalias = true;
    opts.noalias_set = true;
    opts.readonly = true;
    opts.readonly_set = true;
    opts.align = 16;
    opts.align_set = true;
    X = rocke_b_param(b, "X", rocke_ptr_type(b, io_ty, "global"), &opts);
    rocke_bn_gamma_beta_params(b, &Gamma, &Beta);
    memset(&opts, 0, sizeof opts);
    opts.noalias = true;
    opts.noalias_set = true;
    opts.writeonly = true;
    opts.writeonly_set = true;
    opts.align = 16;
    opts.align_set = true;
    Y = rocke_b_param(b, "Y", rocke_ptr_type(b, out_ty, "global"), &opts);
    rocke_bn_stat_ptr_params(b, &stat);
    p_n = rocke_b_param(b, "N", rocke_i32(), NULL);
    p_c = rocke_b_param(b, "C", rocke_i32(), NULL);
    p_h = rocke_b_param(b, "H", rocke_i32(), NULL);
    p_w = rocke_b_param(b, "W", rocke_i32(), NULL);
    eps = rocke_b_param(b, "eps", rocke_f32(), NULL);
    momentum = rocke_b_param(b, "momentum", rocke_f32(), NULL);

    HW = rocke_b_mul(b, p_h, p_w);
    total = rocke_b_mul(b, p_n, HW);
    tid = rocke_b_thread_id_x(b);
    channel = rocke_b_block_id_x(b);
    rocke_bn_cached_geom_init(b, &geom, spec->ragged, VEC, BS, HW, total, tid, channel, p_n, p_c);
    {
        int shape[1] = {BS};
        rocke_tensor_view_t v1, v2;
        rocke_make_lds_view(b, &v1, rocke_f32(), shape, 1, "lds_s1", NULL);
        rocke_make_lds_view(b, &v2, rocke_f32(), shape, 1, "lds_s2", NULL);
        lds[0] = v1.base;
        lds[1] = v2.base;
    }
    zero = rocke_b_const_f32(b, 0.0);

    /* Phase 1: every chunk's address math and loads (clamped, in bounds). */
    for(j = 0; j < K; ++j)
    {
        rocke_bn_cached_chunk(b, &geom, j, &valid[j], &flats[j], lane_ok[j]);
        rocke_bn_cached_load(b, &geom, X, flats[j], spec->dtype, xs[j]);
    }
    gamma_v = rocke_b_global_load_f32(b, Gamma, channel, 4);
    beta_v = rocke_b_global_load_f32(b, Beta, channel, 4);
    shift = rocke_bn_channel_shift(b, spec->dtype, X, channel, HW);
    /* Blocks of up to 512 threads read the running statistics of the channel
     * (by the thread that writes them, so In == Out stays ordered) up front;
     * a 1024-thread block keeps the epilogue ahead of the stores. */
    early = BS <= 512;
    c = rocke_b_const_i32(b, 0);
    is_t0 = rocke_b_cmp_eq(b, tid, c);
    run_nn = rocke_bn_ptr_nonnull(b, stat.rm_out);
    if(early)
    {
        const rocke_type_t* rtypes[2] = {rocke_f32(), rocke_f32()};
        rocke_value_t* yields[2];
        rocke_value_t* cond = rocke_b_land(b, is_t0, run_nn);
        rocke_if_else_t pf = rocke_b_scf_if_else_results(b, cond, rtypes, 2);
        if(!rocke_ir_builder_ok(b))
        {
            return NULL;
        }
        rocke_b_region_enter(b, pf.then_region);
        yields[0] = rocke_b_global_load_f32(b, stat.rm_in, channel, 4);
        yields[1] = rocke_b_global_load_f32(b, stat.rv_in, channel, 4);
        rocke_b_scf_yield(b, yields, 2);
        rocke_b_region_leave(b);
        rocke_b_region_enter(b, pf.else_region);
        yields[0] = rocke_b_const_f32(b, 0.0);
        yields[1] = rocke_b_const_f32(b, 0.0);
        rocke_b_scf_yield(b, yields, 2);
        rocke_b_region_leave(b);
        old_mean = pf.op->results[0];
        old_var = pf.op->results[1];
    }

    sd = zero;
    sq = zero;
    for(j = 0; j < K; ++j)
    {
        for(i = 0; i < VEC; ++i)
        {
            rocke_value_t* ok = rocke_bn_lane_valid(b, valid[j], lane_ok[j], i);
            rocke_value_t* d = rocke_b_fsub(b, xs[j][i], shift);
            ds[i] = rocke_b_select(b, ok, d, zero);
        }
        sd = rocke_b_fadd(b, sd, rocke_tree_reduce(b, rocke_bn_fadd_combine, NULL, ds, VEC));
        for(i = 0; i < VEC; ++i)
        {
            tmp[i] = rocke_b_fmul(b, ds[i], ds[i]);
        }
        sq = rocke_b_fadd(b, sq, rocke_tree_reduce(b, rocke_bn_fadd_combine, NULL, tmp, VEC));
    }
    {
        rocke_value_t* vals[2] = {sd, sq};
        rocke_value_t* red[2] = {NULL, NULL};
        bn_train_block_sums2(b, spec, vals, lds, tid, red);
        sd = red[0];
        sq = red[1];
    }

    m_f = rocke_b_sitofp_f32(b, total);
    inv_m = rocke_b_fdiv(b, rocke_b_const_f32(b, 1.0), m_f);
    mean_d = rocke_b_fmul(b, sd, inv_m);
    mean = rocke_b_fadd(b, mean_d, shift);
    {
        rocke_value_t* a = rocke_b_fmul(b, sq, inv_m);
        rocke_value_t* m2 = rocke_b_fmul(b, mean_d, mean_d);
        var = rocke_b_fmax(b, rocke_b_fsub(b, a, m2), zero);
    }
    if(!early)
    {
        rocke_if_t iff = rocke_b_scf_if(b, is_t0);
        rocke_b_region_enter(b, iff.then_region);
        rocke_bn_emit_stat_outputs(b, &stat, channel, mean, var, m_f, eps, momentum);
        rocke_b_region_leave(b);
    }
    inv_std = rocke_b_rsqrt(b, rocke_b_fadd(b, var, eps));
    scale = rocke_b_fmul(b, inv_std, gamma_v);
    {
        rocke_if_t y_if = rocke_b_scf_if(b, rocke_bn_ptr_nonnull(b, Y));
        rocke_b_region_enter(b, y_if.then_region);
        for(j = 0; j < K; ++j)
        {
            rocke_if_t iff;
            for(i = 0; i < VEC; ++i)
            {
                rocke_value_t* t = rocke_b_fsub(b, xs[j][i], mean);
                t = rocke_b_fmul(b, t, scale);
                tmp[i] = rocke_b_fadd(b, t, beta_v);
            }
            iff = rocke_b_scf_if(b, valid[j]);
            rocke_b_region_enter(b, iff.then_region);
            rocke_bn_cached_store(b, &geom, Y, flats[j], out_dt, tmp);
            rocke_b_region_leave(b);
        }
        rocke_b_region_leave(b);
    }
    if(early)
    {
        rocke_if_t t0_if = rocke_b_scf_if(b, is_t0);
        rocke_b_region_enter(b, t0_if.then_region);
        {
            rocke_if_t run_if = rocke_b_scf_if(b, run_nn);
            rocke_value_t *one_minus, *unbias, *m1, *m2, *v1, *v2;
            rocke_b_region_enter(b, run_if.then_region);
            one_minus = rocke_b_fsub(b, rocke_b_const_f32(b, 1.0), momentum);
            unbias = rocke_bn_unbias_factor(b, m_f);
            m1 = rocke_b_fmul(b, one_minus, old_mean);
            m2 = rocke_b_fmul(b, momentum, mean);
            rocke_b_global_store(b, stat.rm_out, channel, rocke_b_fadd(b, m1, m2), 1);
            v1 = rocke_b_fmul(b, one_minus, old_var);
            v2 = rocke_b_fmul(b, var, unbias);
            v2 = rocke_b_fmul(b, momentum, v2);
            rocke_b_global_store(b, stat.rv_out, channel, rocke_b_fadd(b, v1, v2), 1);
            rocke_b_region_leave(b);
        }
        {
            rocke_if_t sv_if = rocke_b_scf_if(b, rocke_bn_ptr_nonnull(b, stat.saved_mean));
            rocke_b_region_enter(b, sv_if.then_region);
            rocke_bn_save_stats(b, &stat, channel, mean, inv_std);
            rocke_b_region_leave(b);
        }
        rocke_b_region_leave(b);
    }

    if(!rocke_ir_builder_ok(b))
    {
        return NULL;
    }
    return b->kernel;
}

rocke_kernel_def_t* rocke_build_batchnorm2d(rocke_ir_builder_t* b,
                                            const rocke_batchnorm2d_spec_t* spec,
                                            const char* arch)
{
    const rocke_type_t* io_ty;
    int BS;
    int VEC;
    int N;
    int C;
    int HW;
    int ept_row;
    int main_elems_per_row;
    int tail_chunks;
    bool two_pass;
    bool ok;

    rocke_value_t* X;
    rocke_value_t* Gamma;
    rocke_value_t* Beta;
    rocke_value_t* Y;
    rocke_bn_stat_ptrs_t stat;
    rocke_value_t* MeanIn = NULL;
    rocke_value_t* VarIn = NULL;
    rocke_value_t* eps = NULL;
    rocke_value_t* momentum = NULL;
    const rocke_type_t* out_ty;
    const char* out_dt;
    rocke_value_t* inv_flag = NULL;

    rocke_value_t* tid;
    rocke_value_t* channel;

    rocke_tensor_view_t x_view;
    rocke_tensor_view_t y_view;

    rocke_tensor_view_t lds_mean_v;
    rocke_tensor_view_t lds_m2_v;
    rocke_tensor_view_t lds_count_v;
    rocke_value_t* lds_mean = NULL;
    rocke_value_t* lds_m2 = NULL;
    rocke_value_t* lds_count = NULL;

    rocke_value_t* mean = NULL;
    rocke_value_t* var = NULL;
    rocke_value_t* inv_std;
    rocke_value_t* gamma_v;
    rocke_value_t* beta_v;
    rocke_value_t* scale;

    int shape2[2];
    int lengths2[2];
    rocke_value_t* origin[2];
    rocke_param_opts_t opts;

    rocke_value_t** row_values = NULL;
    rocke_tile_window_t* x_tiles = NULL;
    rocke_value_t*** cached_by_n = NULL;
    int* num_cached_by_n = NULL;

    int n;

    if(b == NULL || spec == NULL)
    {
        return NULL;
    }

    ok = rocke_batchnorm2d_is_valid_spec(spec, arch, NULL, 0);
    if(!ok)
    {
        (void)rocke_i_set_err(b, ROCKE_ERR_VALUE, "%s", "invalid batchnorm2d spec");
        return NULL;
    }

    if(spec->dynamic)
    {
        if(spec->reg_chunks)
        {
            return bn_build_train_cached(b, spec, arch);
        }
        return rocke_build_batchnorm2d_dynamic(b, spec);
    }

    io_ty = rocke_b_io_ir_type(b, spec->dtype);
    if(io_ty == NULL)
    {
        return NULL;
    }
    out_dt = rocke_bn_out_dtype(spec->dtype, spec->out_dtype);
    out_ty = rocke_b_io_ir_type(b, out_dt);
    if(out_ty == NULL)
    {
        return NULL;
    }
    memset(&stat, 0, sizeof stat);
    BS = spec->block_size;
    VEC = spec->vec;
    N = spec->n;
    C = spec->c;
    HW = rocke_batchnorm2d_hw(spec);
    /* Mirrors the Python builder's ``chunks_main``/``tail_chunks`` block: NG==1's
     * row sweep now tolerates an HW not divisible by block_size*vec via a
     * scalar tail (see the ``tail_chunks`` loops below), so ``ept_row`` here is
     * the vectorized-main-loop count only -- identical to the historical value
     * when HW % (BS*VEC) == 0, strictly smaller otherwise. */
    bn_hw_row_split(HW, BS, VEC, &ept_row, &main_elems_per_row, &tail_chunks);
    two_pass = rocke_row_norm_needs_two_pass(rocke_batchnorm2d_elems_per_thread(spec),
                                             ROCKE_REGISTER_TILE_MAX_ELEMS_PER_THREAD);

    rocke_attr_set_int(b, &b->kernel->attrs, "max_workgroup_size", BS);

    /* --- params (ABI order matches the Python build) --- */
    memset(&opts, 0, sizeof opts);
    opts.noalias = true;
    opts.noalias_set = true;
    opts.readonly = true;
    opts.readonly_set = true;
    opts.align = 16;
    opts.align_set = true;
    X = rocke_b_param(b, "X", rocke_ptr_type(b, io_ty, "global"), &opts);
    rocke_bn_gamma_beta_params(b, &Gamma, &Beta);

    memset(&opts, 0, sizeof opts);
    opts.noalias = true;
    opts.noalias_set = true;
    opts.writeonly = true;
    opts.writeonly_set = true;
    opts.align = 16;
    opts.align_set = true;
    Y = rocke_b_param(b, "Y", rocke_ptr_type(b, out_ty, "global"), &opts);

    if(spec->training)
        rocke_bn_stat_ptr_params(b, &stat);
    else
        rocke_bn_infer_stat_params(b, &MeanIn, &VarIn);

    (void)rocke_b_param(b, "N", rocke_i32(), NULL);
    (void)rocke_b_param(b, "C", rocke_i32(), NULL);
    (void)rocke_b_param(b, "H", rocke_i32(), NULL);
    (void)rocke_b_param(b, "W", rocke_i32(), NULL);
    if(spec->training)
        eps = rocke_b_param(b, "eps", rocke_f32(), NULL);
    else
        rocke_bn_infer_scalar_params(b, &eps, &inv_flag);
    if(spec->training)
        momentum = rocke_b_param(b, "momentum", rocke_f32(), NULL);

    tid = rocke_b_thread_id_x(b);
    {
        rocke_value_t* base_channel_early = rocke_b_block_id_x(b);
        channel = base_channel_early; /* reused as the loop's base_channel below */
    }

    /* Packed (N*C, H*W) view: see the Python module docstring for the NCHW
     * row-per-(n,c) layout rationale. */
    shape2[0] = N * C;
    shape2[1] = HW;
    rocke_make_naive_tensor_view_packed(&x_view, X, shape2, 2, io_ty);
    rocke_make_naive_tensor_view_packed(&y_view, Y, shape2, 2, out_ty);

    if(spec->training)
    {
        int ldsshape[1];
        ldsshape[0] = BS;
        rocke_make_lds_view(b, &lds_mean_v, rocke_f32(), ldsshape, 1, "lds_mean", NULL);
        rocke_make_lds_view(b, &lds_m2_v, rocke_f32(), ldsshape, 1, "lds_m2", NULL);
        rocke_make_lds_view(b, &lds_count_v, rocke_f32(), ldsshape, 1, "lds_count", NULL);
        lds_mean = lds_mean_v.base;
        lds_m2 = lds_m2_v.base;
        lds_count = lds_count_v.base;
    }

    row_values = (rocke_value_t**)malloc(sizeof(rocke_value_t*) * (size_t)N);
    x_tiles = (rocke_tile_window_t*)malloc(sizeof(rocke_tile_window_t) * (size_t)N);
    cached_by_n = (rocke_value_t***)calloc((size_t)N, sizeof(rocke_value_t**));
    num_cached_by_n = (int*)calloc((size_t)N, sizeof(int));

    {
        /* channels_per_block (default 1, byte-identical to the original
         * single-channel-per-CTA emission): a build-time loop over the CPB
         * channels this CTA owns, run sequentially with the full block of
         * threads on each in turn. See the Python builder's matching
         * comment for the LDS-reuse-barrier rationale. */
        rocke_value_t* base_channel = channel; /* captured right after tid, above */
        int CPB = spec->channels_per_block;
        int NG = spec->n_groups;
        int cb;

        for(cb = 0; cb < CPB; ++cb)
        {
            bn_pass1_ctx_t p1;

            if(CPB == 1)
            {
                channel = base_channel;
            }
            else
            {
                /* Match Python's left-to-right argument evaluation
                 * (b.mul(...) emitted before b.const_i32(cb)): C/C++
                 * argument evaluation order is unspecified, so each operand
                 * is materialised into its own statement in emission order
                 * rather than nested in the rocke_b_add call. */
                rocke_value_t* scaled = rocke_b_mul(b, base_channel, rocke_b_const_i32(b, CPB));
                rocke_value_t* cb_const = rocke_b_const_i32(b, cb);
                channel = rocke_b_add(b, scaled, cb_const);
                if(spec->training && cb > 0)
                {
                    rocke_b_sync(b);
                }
            }

            lengths2[0] = 1;
            lengths2[1] = HW;

            if(NG == 1)
            {
                p1.sum_p = rocke_b_const_f32(b, 0.0);
                p1.sumsq_p = rocke_b_const_f32(b, 0.0);
                rocke_value_t* tail_count_p = tail_chunks ? rocke_b_const_f32(b, 0.0) : NULL;
                p1.shift = spec->training ? bn_channel_shift(b, spec->dtype, X, channel, NULL, HW)
                                          : NULL;

                for(n = 0; n < N; ++n)
                {
                    rocke_value_t* row_n = rocke_b_add(b, rocke_b_const_i32(b, n * C), channel);
                    row_values[n] = row_n;
                    origin[0] = row_n;
                    origin[1] = rocke_b_const_i32(b, 0);
                    rocke_make_tile_window(&x_tiles[n], &x_view, lengths2, origin, 2);

                    if(spec->training)
                    {
                        rocke_row_chunk_sweep_result_t res
                            = rocke_sweep_row_chunks(b,
                                                     &x_tiles[n],
                                                     tid,
                                                     BS,
                                                     VEC,
                                                     ept_row,
                                                     NULL, /* row -- origin already placed */
                                                     bn_pass1_body,
                                                     &p1,
                                                     !two_pass);
                        cached_by_n[n] = res.cached;
                        num_cached_by_n[n] = res.num_cached;

                        /* Scalar tail, branch-free (masked via rocke_b_select,
                     * not an scf_if guard): mirrors the Python builder's
                     * tail_chunks block exactly -- the load index is
                     * clamped with rocke_b_smin to stay inside this row's
                     * HW span before the mask is applied to its value, so
                     * an out-of-range lane still issues an in-bounds load,
                     * just a discarded one. */
                        {
                            int tc;
                            for(tc = 0; tc < tail_chunks; ++tc)
                            {
                                rocke_value_t* idx_col = rocke_b_add(
                                    b, rocke_b_const_i32(b, main_elems_per_row + tc * BS), tid);
                                rocke_value_t* valid
                                    = rocke_b_cmp_lt(b, idx_col, rocke_b_const_i32(b, HW));
                                rocke_value_t* idx_safe
                                    = rocke_b_smin(b, idx_col, rocke_b_const_i32(b, HW - 1));
                                rocke_value_t* flat = rocke_b_add(
                                    b, rocke_b_mul(b, row_n, rocke_b_const_i32(b, HW)), idx_safe);
                                rocke_value_t* x_raw
                                    = rocke_b_load_scalar_as_f32(b, X, flat, spec->dtype);
                                rocke_value_t* x_masked
                                    = bn_masked_shifted(b, valid, x_raw, p1.shift);
                                /* One const per statement: sibling call arguments have unspecified
                                 * evaluation order in C, and Python emits 1.0 before 0.0. */
                                rocke_value_t* one_f_tail = rocke_b_const_f32(b, 1.0);
                                rocke_value_t* zero_f_tail = rocke_b_const_f32(b, 0.0);
                                rocke_value_t* valid_f
                                    = rocke_b_select(b, valid, one_f_tail, zero_f_tail);
                                p1.sum_p = rocke_b_fadd(b, p1.sum_p, x_masked);
                                p1.sumsq_p = rocke_b_fadd(
                                    b, p1.sumsq_p, rocke_b_fmul(b, x_masked, x_masked));
                                tail_count_p = rocke_b_fadd(b, tail_count_p, valid_f);
                            }
                        }
                    }
                }

                if(spec->training)
                {
                    rocke_value_t* mean_p;
                    rocke_value_t* m2_p;
                    rocke_value_t* count_val = NULL;
                    double count_p = 0.0;

                    if(tail_chunks)
                    {
                        rocke_value_t* count_safe;
                        count_val = rocke_b_fadd(
                            b, rocke_b_const_f32(b, (double)(N * ept_row)), tail_count_p);
                        /* A thread whose tail lanes are all masked out (possible
                         * when HW < BS) gets a real count_val of 0 -- sum_p is
                         * 0 too -- dividing by max(count_val, 1) instead of
                         * count_val avoids a literal 0/0 = NaN that would
                         * otherwise poison the block merge below even at weight
                         * 0 (its delta term is NaN * 0 = NaN, not 0). The merge
                         * still uses the REAL count_val as that thread's
                         * weight. */
                        count_safe = rocke_b_fmax(b, count_val, rocke_b_const_f32(b, 1.0));
                        mean_p = rocke_b_fdiv(b, p1.sum_p, count_safe);
                    }
                    else
                    {
                        rocke_value_t* inv_count_p;
                        count_p = (double)rocke_batchnorm2d_elems_per_thread(spec);
                        inv_count_p = rocke_b_const_f32(b, 1.0 / count_p);
                        mean_p = rocke_b_fmul(b, p1.sum_p, inv_count_p);
                    }
                    m2_p = rocke_b_fsub(b, p1.sumsq_p, rocke_b_fmul(b, mean_p, p1.sum_p));
                    if(!tail_chunks)
                    {
                        /* Byte-identical to the pre-tail-support emission: two
                     * independent rocke_b_const_f32(count_p) calls, not a
                     * single value reused, and emitted in the same relative
                     * position (after m2_p) -- deduplicating or reordering
                     * either would shift the op/value numbering the Python
                     * engine must match byte-for-byte. */
                        count_val = rocke_b_const_f32(b, count_p);
                    }

                    bn_reduce_channel_stats(b,
                                            spec->fast_reduce,
                                            BS,
                                            spec->wave_size,
                                            mean_p,
                                            m2_p,
                                            count_val,
                                            lds_mean,
                                            lds_m2,
                                            lds_count,
                                            tid,
                                            p1.shift,
                                            &mean,
                                            &var);
                    {
                        rocke_if_t iff
                            = rocke_b_scf_if(b, rocke_b_cmp_eq(b, tid, rocke_b_const_i32(b, 0)));

                        rocke_b_region_enter(b, iff.then_region);
                        {
                            rocke_value_t* m_total = rocke_b_const_f32(b, (double)N * (double)HW);
                            rocke_bn_emit_stat_outputs(
                                b, &stat, channel, mean, var, m_total, eps, momentum);
                        }
                        rocke_b_region_leave(b);
                    }
                }
                else
                {
                    mean = rocke_b_global_load_f32(b, MeanIn, channel, 4);
                    var = rocke_b_global_load_f32(b, VarIn, channel, 4);
                }

                inv_std = rocke_bn_inv_std(b, inv_flag, var, eps);

                /* Gamma / Beta are per-channel scalars -- load once per CTA. */
                gamma_v = rocke_b_global_load_f32(b, Gamma, channel, 4);
                beta_v = rocke_b_global_load_f32(b, Beta, channel, 4);
                scale = rocke_b_fmul(b, inv_std, gamma_v);

                /* --- Pass 2: N-loop of per-sample row writes --- */
                for(n = 0; n < N; ++n)
                {
                    rocke_tile_window_t y_tile_n;
                    bn_pass2_ctx_t p2;

                    origin[0] = row_values[n];
                    origin[1] = rocke_b_const_i32(b, 0);
                    rocke_make_tile_window(&y_tile_n, &y_view, lengths2, origin, 2);

                    p2.two_pass = two_pass;
                    p2.training = spec->training;
                    p2.vec = VEC;
                    p2.x_tile_n = &x_tiles[n];
                    p2.mean = mean;
                    p2.scale = scale;
                    p2.beta_v = beta_v;

                    rocke_pass2_row_chunks(b,
                                           &y_tile_n,
                                           tid,
                                           BS,
                                           VEC,
                                           ept_row,
                                           NULL, /* row -- origin already placed */
                                           bn_pass2_body,
                                           &p2,
                                           cached_by_n[n],
                                           num_cached_by_n[n]);

                    /* Scalar tail write-back. Unlike pass 1's masked reduction,
                 * a store cannot be branch-free (clamping an out-of-range
                 * lane's index would make multiple lanes race to store into
                 * the SAME element), so this uses a real scf_if guard,
                 * matching the Python builder's elementwise.py-derived
                 * idiom, and always reloads X directly (the tail is at most
                 * BS*VEC - 1 elements -- not worth caching). */
                    {
                        int tc;
                        for(tc = 0; tc < tail_chunks; ++tc)
                        {
                            rocke_value_t* idx_col = rocke_b_add(
                                b, rocke_b_const_i32(b, main_elems_per_row + tc * BS), tid);
                            rocke_value_t* valid
                                = rocke_b_cmp_lt(b, idx_col, rocke_b_const_i32(b, HW));
                            rocke_if_t tail_iff = rocke_b_scf_if(b, valid);
                            rocke_value_t* flat;
                            rocke_value_t* x_raw;
                            rocke_value_t* y_val;

                            rocke_b_region_enter(b, tail_iff.then_region);
                            flat = rocke_b_add(
                                b,
                                rocke_b_mul(b, row_values[n], rocke_b_const_i32(b, HW)),
                                idx_col);
                            x_raw = rocke_b_load_scalar_as_f32(b, X, flat, spec->dtype);
                            y_val = rocke_b_fadd(
                                b, rocke_b_fmul(b, rocke_b_fsub(b, x_raw, mean), scale), beta_v);
                            rocke_b_store_scalar_from_f32(b, Y, flat, y_val, out_dt);
                            rocke_b_region_leave(b);
                        }
                    }
                }
            }
            else
            {
                /* n_groups > 1: N and H*W split across the CTA's threads
                 * simultaneously (mirrors MIOpen's spatial batchnorm thread
                 * mapping). Training and inference are kept as two separate
                 * emission orders below (not a shared preamble) so the
                 * pre-existing inference emission stays byte-for-byte
                 * identical to before training support was added -- only
                 * the spec->training arm is new. */
                int hw_threads = BS / NG;
                /* Same tail shape as NG==1's chunks_main/tail_chunks (see
                 * that block's comment above), scoped to hw_threads instead
                 * of BS: the vectorized main sweep covers whole
                 * hw_threads*vec chunks of one og's row, and the remaining
                 * tail_per_row_ng elements are handled by a masked scalar
                 * tail below. When HW % (hw_threads*vec) == 0 (the old exact-
                 * divisibility case), tail_chunks_ng == 0 and every path
                 * below collapses back to the original emission. */
                int ept_row_ng;
                int main_elems_per_row_ng;
                int tail_chunks_ng;
                bn_hw_row_split(
                    HW, hw_threads, VEC, &ept_row_ng, &main_elems_per_row_ng, &tail_chunks_ng);

                if(spec->training)
                {
                    /* Each thread accumulates its own Welford partial over
                     * its assigned (og, tid_within_row) slice of elements,
                     * then merges via the SAME welford_block_reduce_stable/
                     * _wave_prologue call the NG==1 path uses over the full
                     * tid/block_size=BS -- that merge only needs each of the
                     * BS threads to hand in its own (mean, M2, count)
                     * triple, it does not care how a thread's slice was
                     * chosen, so no new reduction helper or two-tier merge
                     * is needed. Unlike NG==1's training path this never
                     * caches X in registers across pass 1/pass 2 (cache=0
                     * below) -- see the Python builder's matching comment
                     * for why that scope cut doesn't cost much for the
                     * small-HW shapes this lever targets. */
                    rocke_value_t* c_hw_threads = rocke_b_const_i32(b, hw_threads);
                    rocke_value_t* lidihw = rocke_b_div(b, tid, c_hw_threads);
                    rocke_value_t* tid_within_row = rocke_b_mod(b, tid, c_hw_threads);
                    int num_og = N / NG;
                    rocke_value_t** og_rows
                        = (rocke_value_t**)malloc(sizeof(rocke_value_t*) * (size_t)num_og);
                    rocke_tile_window_t* og_x_tiles = (rocke_tile_window_t*)malloc(
                        sizeof(rocke_tile_window_t) * (size_t)num_og);
                    bn_pass1_ctx_t p1ng;
                    rocke_value_t* mean_p;
                    rocke_value_t* m2_p;
                    rocke_value_t* count_val;
                    rocke_value_t* inv_count_p;
                    double count_p;
                    int og;

                    for(og = 0; og < num_og; ++og)
                    {
                        rocke_value_t* n_runtime
                            = rocke_b_add(b, rocke_b_const_i32(b, og * NG), lidihw);
                        rocke_value_t* row_n = rocke_b_add(
                            b, rocke_b_mul(b, n_runtime, rocke_b_const_i32(b, C)), channel);
                        og_rows[og] = row_n;
                        origin[0] = row_n;
                        origin[1] = rocke_b_const_i32(b, 0);
                        rocke_make_tile_window(&og_x_tiles[og], &x_view, lengths2, origin, 2);
                    }

                    rocke_value_t* tail_count_p_ng;

                    /* Python's order: sum_p, sumsq_p, tail_count_p, shift. */
                    p1ng.sum_p = rocke_b_const_f32(b, 0.0);
                    p1ng.sumsq_p = rocke_b_const_f32(b, 0.0);
                    tail_count_p_ng = tail_chunks_ng ? rocke_b_const_f32(b, 0.0) : NULL;
                    p1ng.shift = bn_channel_shift(b, spec->dtype, X, channel, NULL, HW);

                    for(og = 0; og < num_og; ++og)
                    {
                        rocke_sweep_row_chunks(b,
                                               &og_x_tiles[og],
                                               tid_within_row,
                                               hw_threads,
                                               VEC,
                                               ept_row_ng,
                                               NULL, /* row -- origin already placed */
                                               bn_pass1_body,
                                               &p1ng,
                                               0 /* cache = false */);

                        /* Masked scalar tail, same idiom as NG==1's pass-1
                         * tail (clamp + select, not scf_if, since a
                         * reduction contribution is naturally zero-able). */
                        {
                            int tc;
                            for(tc = 0; tc < tail_chunks_ng; ++tc)
                            {
                                rocke_value_t* idx_col = rocke_b_add(
                                    b,
                                    rocke_b_const_i32(b, main_elems_per_row_ng + tc * hw_threads),
                                    tid_within_row);
                                rocke_value_t* valid
                                    = rocke_b_cmp_lt(b, idx_col, rocke_b_const_i32(b, HW));
                                rocke_value_t* idx_safe
                                    = rocke_b_smin(b, idx_col, rocke_b_const_i32(b, HW - 1));
                                rocke_value_t* flat = rocke_b_add(
                                    b,
                                    rocke_b_mul(b, og_rows[og], rocke_b_const_i32(b, HW)),
                                    idx_safe);
                                rocke_value_t* x_raw
                                    = rocke_b_load_scalar_as_f32(b, X, flat, spec->dtype);
                                rocke_value_t* x_masked
                                    = bn_masked_shifted(b, valid, x_raw, p1ng.shift);
                                /* One const per statement: sibling call arguments have unspecified
                                 * evaluation order in C, and Python emits 1.0 before 0.0. */
                                rocke_value_t* one_f_tail = rocke_b_const_f32(b, 1.0);
                                rocke_value_t* zero_f_tail = rocke_b_const_f32(b, 0.0);
                                rocke_value_t* valid_f
                                    = rocke_b_select(b, valid, one_f_tail, zero_f_tail);
                                p1ng.sum_p = rocke_b_fadd(b, p1ng.sum_p, x_masked);
                                p1ng.sumsq_p = rocke_b_fadd(
                                    b, p1ng.sumsq_p, rocke_b_fmul(b, x_masked, x_masked));
                                tail_count_p_ng = rocke_b_fadd(b, tail_count_p_ng, valid_f);
                            }
                        }
                    }

                    if(tail_chunks_ng)
                    {
                        rocke_value_t* count_safe;
                        count_val
                            = rocke_b_fadd(b,
                                           rocke_b_const_f32(b, (double)(num_og * ept_row_ng)),
                                           tail_count_p_ng);
                        /* A thread whose tid_within_row falls entirely
                         * outside every og's valid HW range gets a real
                         * count_val of 0 (sum_p is 0 too) -- dividing by
                         * max(count_val, 1) instead of count_val avoids a
                         * literal 0/0 = NaN that would otherwise poison the
                         * block merge below even at weight 0 (its delta
                         * term is NaN * 0 = NaN, not 0). The merge still
                         * uses the REAL count_val as that thread's weight. */
                        count_safe = rocke_b_fmax(b, count_val, rocke_b_const_f32(b, 1.0));
                        mean_p = rocke_b_fdiv(b, p1ng.sum_p, count_safe);
                        m2_p = rocke_b_fsub(b, p1ng.sumsq_p, rocke_b_fmul(b, mean_p, p1ng.sum_p));
                    }
                    else
                    {
                        /* No-tail formula: byte-identical to the original
                         * (pre-tail-support) emission -- a single
                         * count_val = rocke_b_const_f32(count_p) call
                         * emitted right after m2_p and reused by both
                         * Welford branches below. */
                        count_p = (double)rocke_batchnorm2d_elems_per_thread(spec);
                        inv_count_p = rocke_b_const_f32(b, 1.0 / count_p);
                        mean_p = rocke_b_fmul(b, p1ng.sum_p, inv_count_p);
                        m2_p = rocke_b_fsub(b, p1ng.sumsq_p, rocke_b_fmul(b, mean_p, p1ng.sum_p));
                        count_val = rocke_b_const_f32(b, count_p);
                    }

                    bn_reduce_channel_stats(b,
                                            spec->fast_reduce,
                                            BS,
                                            spec->wave_size,
                                            mean_p,
                                            m2_p,
                                            count_val,
                                            lds_mean,
                                            lds_m2,
                                            lds_count,
                                            tid,
                                            p1ng.shift,
                                            &mean,
                                            &var);
                    {
                        rocke_if_t iff
                            = rocke_b_scf_if(b, rocke_b_cmp_eq(b, tid, rocke_b_const_i32(b, 0)));

                        rocke_b_region_enter(b, iff.then_region);
                        {
                            rocke_value_t* m_total = rocke_b_const_f32(b, (double)N * (double)HW);
                            rocke_bn_emit_stat_outputs(
                                b, &stat, channel, mean, var, m_total, eps, momentum);
                        }
                        rocke_b_region_leave(b);
                    }

                    inv_std = rocke_bn_inv_std(b, inv_flag, var, eps);
                    gamma_v = rocke_b_global_load_f32(b, Gamma, channel, 4);
                    beta_v = rocke_b_global_load_f32(b, Beta, channel, 4);
                    scale = rocke_b_fmul(b, inv_std, gamma_v);

                    for(og = 0; og < num_og; ++og)
                    {
                        rocke_tile_window_t y_tile_n_ng;
                        bn_pass2_ctx_t p2;

                        origin[0] = og_rows[og];
                        origin[1] = rocke_b_const_i32(b, 0);
                        rocke_make_tile_window(&y_tile_n_ng, &y_view, lengths2, origin, 2);

                        p2.two_pass = true; /* always reload: no register cache */
                        p2.training = true;
                        p2.vec = VEC;
                        p2.x_tile_n = &og_x_tiles[og];
                        p2.mean = mean;
                        p2.scale = scale;
                        p2.beta_v = beta_v;

                        rocke_pass2_row_chunks(b,
                                               &y_tile_n_ng,
                                               tid_within_row,
                                               hw_threads,
                                               VEC,
                                               ept_row_ng,
                                               NULL, /* row -- origin already placed */
                                               bn_pass2_body,
                                               &p2,
                                               NULL,
                                               0);

                        /* Masked scalar tail write-back, same idiom as
                         * NG==1's pass-2 tail: a real scf_if guard, not
                         * select -- a store cannot be branch-free. */
                        {
                            int tc;
                            for(tc = 0; tc < tail_chunks_ng; ++tc)
                            {
                                rocke_value_t* idx_col = rocke_b_add(
                                    b,
                                    rocke_b_const_i32(b, main_elems_per_row_ng + tc * hw_threads),
                                    tid_within_row);
                                rocke_value_t* valid
                                    = rocke_b_cmp_lt(b, idx_col, rocke_b_const_i32(b, HW));
                                rocke_if_t tail_iff = rocke_b_scf_if(b, valid);
                                rocke_value_t* flat;
                                rocke_value_t* x_raw;
                                rocke_value_t* y_val;

                                rocke_b_region_enter(b, tail_iff.then_region);
                                flat = rocke_b_add(
                                    b,
                                    rocke_b_mul(b, og_rows[og], rocke_b_const_i32(b, HW)),
                                    idx_col);
                                x_raw = rocke_b_load_scalar_as_f32(b, X, flat, spec->dtype);
                                y_val = rocke_b_fadd(
                                    b,
                                    rocke_b_fmul(b, rocke_b_fsub(b, x_raw, mean), scale),
                                    beta_v);
                                rocke_b_store_scalar_from_f32(b, Y, flat, y_val, out_dt);
                                rocke_b_region_leave(b);
                            }
                        }
                    }

                    free(og_rows);
                    free(og_x_tiles);
                }
                else
                {
                    /* Inference: emission order preserved byte-for-byte
                     * from before training support was added above. */
                    rocke_value_t* c_hw_threads;
                    rocke_value_t* lidihw;
                    rocke_value_t* tid_within_row;
                    int og;

                    mean = rocke_b_global_load_f32(b, MeanIn, channel, 4);
                    var = rocke_b_global_load_f32(b, VarIn, channel, 4);
                    inv_std = rocke_bn_inv_std(b, inv_flag, var, eps);
                    gamma_v = rocke_b_global_load_f32(b, Gamma, channel, 4);
                    beta_v = rocke_b_global_load_f32(b, Beta, channel, 4);
                    scale = rocke_b_fmul(b, inv_std, gamma_v);

                    c_hw_threads = rocke_b_const_i32(b, hw_threads);
                    lidihw = rocke_b_div(b, tid, c_hw_threads);
                    tid_within_row = rocke_b_mod(b, tid, c_hw_threads);

                    for(og = 0; og < N / NG; ++og)
                    {
                        rocke_value_t* n_runtime
                            = rocke_b_add(b, rocke_b_const_i32(b, og * NG), lidihw);
                        rocke_value_t* row_n = rocke_b_add(
                            b, rocke_b_mul(b, n_runtime, rocke_b_const_i32(b, C)), channel);
                        rocke_tile_window_t y_tile_n_ng;
                        rocke_tile_window_t x_tile_n_ng;
                        bn_pass2_ctx_t p2;

                        origin[0] = row_n;
                        origin[1] = rocke_b_const_i32(b, 0);
                        rocke_make_tile_window(&y_tile_n_ng, &y_view, lengths2, origin, 2);
                        origin[0] = row_n;
                        origin[1] = rocke_b_const_i32(b, 0);
                        rocke_make_tile_window(&x_tile_n_ng, &x_view, lengths2, origin, 2);

                        p2.two_pass = false;
                        p2.training = false;
                        p2.vec = VEC;
                        p2.x_tile_n = &x_tile_n_ng;
                        p2.mean = mean;
                        p2.scale = scale;
                        p2.beta_v = beta_v;

                        rocke_pass2_row_chunks(b,
                                               &y_tile_n_ng,
                                               tid_within_row,
                                               hw_threads,
                                               VEC,
                                               ept_row_ng,
                                               NULL, /* row -- origin already placed */
                                               bn_pass2_body,
                                               &p2,
                                               NULL,
                                               0);

                        /* Masked scalar tail write-back -- same idiom as
                         * the training sub-branch's pass-2 tail above. */
                        {
                            int tc;
                            for(tc = 0; tc < tail_chunks_ng; ++tc)
                            {
                                rocke_value_t* idx_col = rocke_b_add(
                                    b,
                                    rocke_b_const_i32(b, main_elems_per_row_ng + tc * hw_threads),
                                    tid_within_row);
                                rocke_value_t* valid
                                    = rocke_b_cmp_lt(b, idx_col, rocke_b_const_i32(b, HW));
                                rocke_if_t tail_iff = rocke_b_scf_if(b, valid);
                                rocke_value_t* flat;
                                rocke_value_t* x_raw;
                                rocke_value_t* y_val;

                                rocke_b_region_enter(b, tail_iff.then_region);
                                flat = rocke_b_add(
                                    b, rocke_b_mul(b, row_n, rocke_b_const_i32(b, HW)), idx_col);
                                x_raw = rocke_b_load_scalar_as_f32(b, X, flat, spec->dtype);
                                y_val = rocke_b_fadd(
                                    b,
                                    rocke_b_fmul(b, rocke_b_fsub(b, x_raw, mean), scale),
                                    beta_v);
                                rocke_b_store_scalar_from_f32(b, Y, flat, y_val, out_dt);
                                rocke_b_region_leave(b);
                            }
                        }
                    }
                }
            }
        }
    }

    free(row_values);
    free(x_tiles);
    free(cached_by_n);
    free(num_cached_by_n);

    if(!rocke_ir_builder_ok(b))
    {
        return NULL;
    }
    return b->kernel;
}

rocke_kernel_def_t* rocke_build_batchnorm2d_new(rocke_ir_builder_t* b,
                                                const rocke_batchnorm2d_spec_t* spec,
                                                const char* arch)
{
    return ckc::guard_builder(b, [&]() -> rocke_kernel_def_t* {
        char name[256];
        if(b == NULL || spec == NULL)
        {
            return NULL;
        }
        if(rocke_batchnorm2d_kernel_name(spec, name, sizeof name) != ROCKE_OK)
        {
            return NULL;
        }
        if(rocke_ir_builder_init(b, name) != ROCKE_OK)
        {
            return NULL;
        }
        return rocke_build_batchnorm2d(b, spec, arch);
    });
}

/* ------------------------------------------------------------------ *
 * grid / signature
 * ------------------------------------------------------------------ */

/* CTAs along x for a launch over `c` channels, or -1 when the kernel would
 * not cover `c` exactly: a static kernel bakes spec_c into its row offset, so
 * another c reads/writes out of bounds, and a c that cpb does not divide
 * leaves the last channels unnormalized. Mirrors batchnorm2d.py's
 * _grid_channels. */
static int bn_grid_channels(int c, int spec_c, int cpb, bool is_static)
{
    if(c <= 0 || cpb <= 0 || (is_static && c != spec_c) || c % cpb != 0)
    {
        return -1;
    }
    return c / cpb;
}

rocke_status_t rocke_batchnorm2d_grid(int c, const rocke_batchnorm2d_spec_t* spec, int out[3])
{
    int x;
    if(out == NULL || spec == NULL)
    {
        return ROCKE_ERR_VALUE;
    }
    x = bn_grid_channels(c, spec->c, spec->channels_per_block, !spec->dynamic);
    if(x < 0)
    {
        return ROCKE_ERR_VALUE;
    }
    out[0] = x;
    out[1] = 1;
    out[2] = 1;
    return ROCKE_OK;
}

rocke_status_t rocke_batchnorm2d_signature(rocke_signature_builder_t* sb,
                                           const rocke_batchnorm2d_spec_t* spec,
                                           const rocke_sig_entry_t** out_items,
                                           size_t* out_count)
{
    if(sb == NULL || spec == NULL)
    {
        return ROCKE_ERR_VALUE;
    }
    rocke_signature_builder_ptr(sb, "X", spec->dtype, NULL);
    rocke_signature_builder_ptr(sb, "Gamma", "f32", NULL);
    rocke_signature_builder_ptr(sb, "Beta", "f32", NULL);
    rocke_signature_builder_ptr(sb, "Y", rocke_bn_out_dtype(spec->dtype, spec->out_dtype), NULL);
    if(spec->training)
    {
        rocke_signature_builder_ptr(sb, "RunningMeanIn", "f32", NULL);
        rocke_signature_builder_ptr(sb, "RunningVarIn", "f32", NULL);
        rocke_signature_builder_ptr(sb, "RunningMeanOut", "f32", NULL);
        rocke_signature_builder_ptr(sb, "RunningVarOut", "f32", NULL);
        rocke_signature_builder_ptr(sb, "SavedMean", "f32", NULL);
        rocke_signature_builder_ptr(sb, "SavedInvStd", "f32", NULL);
    }
    else
    {
        rocke_signature_builder_ptr(sb, "Mean", "f32", NULL);
        rocke_signature_builder_ptr(sb, ROCKE_BN_INFER_STAT_PARAM, "f32", NULL);
    }
    rocke_signature_builder_scalar(sb, "N", "i32");
    rocke_signature_builder_scalar(sb, "C", "i32");
    rocke_signature_builder_scalar(sb, "H", "i32");
    rocke_signature_builder_scalar(sb, "W", "i32");
    rocke_signature_builder_scalar(sb, "eps", "f32");
    if(spec->training)
        rocke_signature_builder_scalar(sb, "momentum", "f32");
    else
        rocke_signature_builder_scalar(sb, ROCKE_BN_INFER_FLAG_PARAM, "i32");
    return rocke_signature_builder_build(sb, out_items, out_count);
}

/* ------------------------------------------------------------------ *
 * lower-to-.ll convenience
 * ------------------------------------------------------------------ */

rocke_status_t rocke_batchnorm2d_lower_to_llvm(const rocke_batchnorm2d_spec_t* spec,
                                               const char* arch,
                                               rocke_llvm_flavor_t flavor,
                                               char** out_ll,
                                               char* err,
                                               size_t err_cap)
{
    rocke_ir_builder_t b = {};
    rocke_kernel_def_t* kernel;
    rocke_status_t st;

    if(out_ll != NULL)
    {
        *out_ll = NULL;
    }
    if(spec == NULL || out_ll == NULL)
    {
        if(err != NULL && err_cap > 0)
        {
            bn_set_reason(err, err_cap, "lower_to_llvm: null spec/out");
        }
        return ROCKE_ERR_VALUE;
    }
    if(arch == NULL)
    {
        arch = "gfx950";
    }

    kernel = rocke_build_batchnorm2d_new(&b, spec, arch);
    if(kernel == NULL)
    {
        st = rocke_ir_builder_status(&b);
        if(err != NULL && err_cap > 0)
        {
            const char* m = rocke_ir_builder_error(&b);
            bn_set_reason(err, err_cap, m != NULL ? m : "build_batchnorm2d failed");
        }
        rocke_ir_builder_free(&b);
        return (st == ROCKE_OK) ? ROCKE_ERR_VALUE : st;
    }

    st = rocke_lower_kernel_to_llvm_ex(kernel, flavor, arch, out_ll, err, err_cap);
    rocke_ir_builder_free(&b);
    return st;
}

/* ===================================================================== *
 * Cross-CTA spatial-split reduction (two-kernel, workspace-based)
 *
 * C99 port of batchnorm2d.py's "Cross-CTA spatial-split reduction" section
 * -- see that module docstring for the full design rationale. Byte-
 * faithful reproduction of build_batchnorm2d_reduce_partial /
 * build_batchnorm2d_combine_apply's builder-call sequences.
 * ===================================================================== */

rocke_batchnorm2d_split_spec_t rocke_batchnorm2d_split_spec_default(void)
{
    rocke_batchnorm2d_split_spec_t s;
    s.n = 0;
    s.c = 0;
    s.h = 0;
    s.w = 0;
    s.split_hw = 0;
    s.block_size = 256;
    s.vec = 4;
    s.dtype = "f16";
    s.out_dtype = "";
    s.channels_per_block = 1;
    s.fast_reduce = false;
    s.wave_size = 64;
    s.name = "rocke_batchnorm2d_split";
    return s;
}

int rocke_batchnorm2d_split_hw(const rocke_batchnorm2d_split_spec_t* spec)
{
    if(spec == NULL)
    {
        return 0;
    }
    return spec->h * spec->w;
}

int rocke_batchnorm2d_split_hw_chunk(const rocke_batchnorm2d_split_spec_t* spec)
{
    int hw;
    if(spec == NULL || spec->split_hw <= 0)
    {
        return 0;
    }
    hw = rocke_batchnorm2d_split_hw(spec);
    return (hw + spec->split_hw - 1) / spec->split_hw;
}

int rocke_batchnorm2d_split_workspace_floats(const rocke_batchnorm2d_split_spec_t* spec)
{
    if(spec == NULL)
    {
        return 0;
    }
    return spec->c * spec->split_hw * 3;
}

static rocke_status_t bn_split_kernel_name(const rocke_batchnorm2d_split_spec_t* spec,
                                           const char* suffix,
                                           char* out,
                                           size_t out_cap)
{
    char part_dims[64];
    char part_b[32];
    char part_v[32];
    char part_split[32];
    char part_cpb[32];
    const char* parts[6];
    const char* flag_names[2];
    int flag_on[2];
    char out_flag[16];

    if(spec == NULL || out == NULL)
    {
        return ROCKE_ERR_VALUE;
    }

    snprintf(part_dims, sizeof part_dims, "N%dC%dH%dW%d", spec->n, spec->c, spec->h, spec->w);
    snprintf(part_b, sizeof part_b, "b%d", spec->block_size);
    snprintf(part_v, sizeof part_v, "v%d", spec->vec);
    snprintf(part_split, sizeof part_split, "split%d", spec->split_hw);
    if(spec->channels_per_block != 1)
    {
        snprintf(part_cpb, sizeof part_cpb, "cpb%d", spec->channels_per_block);
    }
    else
    {
        part_cpb[0] = '\0';
    }

    parts[0] = spec->dtype;
    parts[1] = part_dims;
    parts[2] = part_b;
    parts[3] = part_v;
    parts[4] = part_split;
    parts[5] = part_cpb;

    flag_names[0] = "fr";
    flag_on[0] = spec->fast_reduce ? 1 : 0;
    /* The reduce kernel touches no Y: it keeps the same-dtype name. */
    flag_on[1] = rocke_bn_out_name_flag(spec->dtype,
                                        spec->out_dtype,
                                        suffix == NULL || strcmp(suffix, "reduce") != 0,
                                        out_flag,
                                        sizeof out_flag);
    flag_names[1] = out_flag;

    /* `suffix` ("reduce"/"combine") is itself a plain part, appended after
     * the flag-eligible fields -- matching the Python builder's
     * kernel_name_join(self.name, dtype, dims, b, v, split, cpb, suffix,
     * flags={"fr": ...}) call, where positional parts precede flags in the
     * joined string regardless of argument order (flags are a separate
     * trailing pass over the dict, not interleaved with *parts). To keep
     * `suffix` in that exact trailing position next to (not before) the
     * flag suffix, it is passed as a 7th part here via a second call. */
    {
        char body[200];
        rocke_status_t st
            = rocke_kernel_name_join(spec->name, parts, 6, NULL, NULL, 0, body, sizeof body, NULL);
        if(st != ROCKE_OK)
        {
            return st;
        }
        {
            const char* parts2[2];
            parts2[0] = body;
            parts2[1] = suffix;
            return rocke_kernel_name_join(
                NULL, parts2, 2, flag_names, flag_on, 2, out, out_cap, NULL);
        }
    }
}

bool rocke_batchnorm2d_is_valid_split_spec(const rocke_batchnorm2d_split_spec_t* spec,
                                           const char* arch,
                                           char* reason,
                                           size_t reason_cap)
{
    const rocke_archtarget_t* target;

    if(reason != NULL && reason_cap > 0)
    {
        reason[0] = '\0';
    }
    if(spec == NULL)
    {
        bn_set_reason(reason, reason_cap, "null spec");
        return false;
    }
    if(!rocke_bn_wave_size_ok(spec->wave_size))
    {
        bn_set_reason(reason, reason_cap, "wave_size must be a positive power of two");
        return false;
    }
    {
        const char* why = rocke_bn_out_dtype_error(spec->dtype, spec->out_dtype);
        if(why != NULL)
        {
            bn_set_reason(reason, reason_cap, why);
            return false;
        }
    }
    target = bn_target(&arch, reason, reason_cap);
    if(target == NULL)
    {
        return false;
    }

    if(!bn_shape_ok(spec->n, spec->c, spec->h, spec->w, true, reason, reason_cap))
    {
        return false;
    }
    if(!bn_static_n_ok(spec->n, reason, reason_cap)
       || !bn_count_ok(spec->n, spec->h, spec->w, true, reason, reason_cap))
    {
        return false;
    }
    if(spec->split_hw <= 1)
    {
        bn_set_reason(
            reason, reason_cap, "split_hw must be > 1 (use the single-kernel path otherwise)");
        return false;
    }
    if(!bn_channels_ok(spec->c, spec->channels_per_block, true, reason, reason_cap))
    {
        return false;
    }
    if(spec->split_hw > spec->block_size)
    {
        rocke_spec_set_reasonf(reason,
                               reason_cap,
                               "split_hw %d > block_size %d: the combine kernel gives each "
                               "thread at most one workspace slot",
                               spec->split_hw,
                               spec->block_size);
        return false;
    }
    if(!bn_wave_ok(
           spec->wave_size, spec->block_size, spec->fast_reduce, target, arch, reason, reason_cap))
    {
        return false;
    }
    /* every HW chunk is masked, not exact-fit */
    if(!bn_io_ok(spec->dtype, spec->block_size, spec->vec, reason, reason_cap))
    {
        return false;
    }
    return bn_launch_ok(spec->block_size, true, target, arch, reason, reason_cap);
}

rocke_status_t rocke_batchnorm2d_reduce_partial_grid(int c,
                                                     const rocke_batchnorm2d_split_spec_t* spec,
                                                     int out[3])
{
    int x;
    if(out == NULL || spec == NULL)
    {
        return ROCKE_ERR_VALUE;
    }
    x = bn_grid_channels(c, spec->c, spec->channels_per_block, true);
    if(x < 0)
    {
        return ROCKE_ERR_VALUE;
    }
    out[0] = x;
    out[1] = spec->split_hw;
    out[2] = 1;
    return ROCKE_OK;
}

rocke_status_t rocke_batchnorm2d_combine_apply_grid(int c,
                                                    const rocke_batchnorm2d_split_spec_t* spec,
                                                    int out[3])
{
    int x;
    if(out == NULL || spec == NULL)
    {
        return ROCKE_ERR_VALUE;
    }
    x = bn_grid_channels(c, spec->c, spec->channels_per_block, true);
    if(x < 0)
    {
        return ROCKE_ERR_VALUE;
    }
    out[0] = x;
    out[1] = 1;
    out[2] = 1;
    return ROCKE_OK;
}

/* ------------------------------------------------------------------ *
 * build_batchnorm2d_reduce_partial (kernel A)
 * ------------------------------------------------------------------ */

rocke_kernel_def_t* rocke_build_batchnorm2d_reduce_partial(
    rocke_ir_builder_t* b, const rocke_batchnorm2d_split_spec_t* spec, const char* arch)
{
    const rocke_type_t* io_ty;
    int BS, VEC, N, C, HW, hw_chunk, chunks_per_thread, CPB;
    bool ok;

    rocke_value_t* X;
    rocke_value_t* Workspace;
    rocke_value_t* tid;
    rocke_value_t* base_channel;
    rocke_value_t* split_id;
    rocke_value_t* lds_mean = NULL;
    rocke_value_t* lds_m2 = NULL;
    rocke_value_t* lds_count = NULL;
    rocke_value_t* hw_start;
    rocke_value_t* c_hw;
    rocke_value_t* remaining;
    rocke_value_t* valid_len;
    rocke_value_t* total_count;
    rocke_param_opts_t opts;

    rocke_tensor_view_t lds_mean_v, lds_m2_v, lds_count_v;
    int ldsshape[1];
    int cb;

    if(b == NULL || spec == NULL)
    {
        return NULL;
    }
    ok = rocke_batchnorm2d_is_valid_split_spec(spec, arch, NULL, 0);
    if(!ok)
    {
        (void)rocke_i_set_err(b, ROCKE_ERR_VALUE, "%s", "invalid batchnorm2d split spec");
        return NULL;
    }

    io_ty = rocke_b_io_ir_type(b, spec->dtype);
    if(io_ty == NULL)
    {
        return NULL;
    }
    BS = spec->block_size;
    VEC = spec->vec;
    N = spec->n;
    C = spec->c;
    HW = rocke_batchnorm2d_split_hw(spec);
    hw_chunk = rocke_batchnorm2d_split_hw_chunk(spec);
    chunks_per_thread = (hw_chunk + BS * VEC - 1) / (BS * VEC);
    CPB = spec->channels_per_block;

    rocke_attr_set_int(b, &b->kernel->attrs, "max_workgroup_size", BS);

    memset(&opts, 0, sizeof opts);
    opts.noalias = true;
    opts.noalias_set = true;
    opts.readonly = true;
    opts.readonly_set = true;
    opts.align = 16;
    opts.align_set = true;
    X = rocke_b_param(b, "X", rocke_ptr_type(b, io_ty, "global"), &opts);

    memset(&opts, 0, sizeof opts);
    opts.noalias = true;
    opts.noalias_set = true;
    Workspace = rocke_b_param(b, "Workspace", rocke_ptr_type(b, rocke_f32(), "global"), &opts);

    (void)rocke_b_param(b, "N", rocke_i32(), NULL);
    (void)rocke_b_param(b, "C", rocke_i32(), NULL);
    (void)rocke_b_param(b, "H", rocke_i32(), NULL);
    (void)rocke_b_param(b, "W", rocke_i32(), NULL);

    tid = rocke_b_thread_id_x(b);
    base_channel = rocke_b_block_id_x(b);
    split_id = rocke_b_block_id_y(b);

    ldsshape[0] = BS;
    rocke_make_lds_view(b, &lds_mean_v, rocke_f32(), ldsshape, 1, "lds_mean", NULL);
    rocke_make_lds_view(b, &lds_m2_v, rocke_f32(), ldsshape, 1, "lds_m2", NULL);
    rocke_make_lds_view(b, &lds_count_v, rocke_f32(), ldsshape, 1, "lds_count", NULL);
    lds_mean = lds_mean_v.base;
    lds_m2 = lds_m2_v.base;
    lds_count = lds_count_v.base;

    hw_start = rocke_b_mul(b, split_id, rocke_b_const_i32(b, hw_chunk));
    c_hw = rocke_b_const_i32(b, HW);

    remaining = rocke_b_sub(b, c_hw, hw_start);
    valid_len = rocke_b_smin(b, remaining, rocke_b_const_i32(b, hw_chunk));
    total_count = rocke_b_sitofp_f32(b, rocke_b_mul(b, rocke_b_const_i32(b, N), valid_len));

    for(cb = 0; cb < CPB; ++cb)
    {
        rocke_value_t* channel;
        rocke_value_t* sum_p;
        rocke_value_t* sumsq_p;
        rocke_value_t* count_p;
        rocke_value_t* shift;
        int n;

        if(CPB == 1)
        {
            channel = base_channel;
        }
        else
        {
            rocke_value_t* scaled = rocke_b_mul(b, base_channel, rocke_b_const_i32(b, CPB));
            rocke_value_t* cb_const = rocke_b_const_i32(b, cb);
            channel = rocke_b_add(b, scaled, cb_const);
            if(cb > 0)
            {
                rocke_b_sync(b);
            }
        }

        sum_p = rocke_b_const_f32(b, 0.0);
        sumsq_p = rocke_b_const_f32(b, 0.0);
        count_p = rocke_b_const_f32(b, 0.0);
        shift = bn_channel_shift(b, spec->dtype, X, channel, NULL, HW);

        for(n = 0; n < N; ++n)
        {
            rocke_value_t* row_n = rocke_b_add(b, rocke_b_const_i32(b, n * C), channel);
            rocke_value_t* row_base = rocke_b_mul(b, row_n, c_hw);
            int k, i;
            for(k = 0; k < chunks_per_thread; ++k)
            {
                for(i = 0; i < VEC; ++i)
                {
                    /* Match Python's left-to-right argument evaluation at
                     * every call below (C/C++ argument evaluation order is
                     * unspecified): each operand is materialised into its
                     * own statement in emission order rather than nested in
                     * the enclosing call. */
                    rocke_value_t* c_off = rocke_b_const_i32(b, k * BS * VEC + i);
                    rocke_value_t* c_vec = rocke_b_const_i32(b, VEC);
                    rocke_value_t* tid_vec = rocke_b_mul(b, tid, c_vec);
                    rocke_value_t* local = rocke_b_add(b, c_off, tid_vec);
                    rocke_value_t* idx_local = rocke_b_add(b, hw_start, local);
                    rocke_value_t* c_hw_chunk = rocke_b_const_i32(b, hw_chunk);
                    rocke_value_t* lt_local = rocke_b_cmp_lt(b, local, c_hw_chunk);
                    rocke_value_t* lt_abs = rocke_b_cmp_lt(b, idx_local, c_hw);
                    rocke_value_t* valid = rocke_b_land(b, lt_local, lt_abs);
                    rocke_value_t* idx_safe
                        = rocke_b_smin(b, idx_local, rocke_b_const_i32(b, HW - 1));
                    rocke_value_t* flat = rocke_b_add(b, row_base, idx_safe);
                    rocke_value_t* x_raw = rocke_b_load_scalar_as_f32(b, X, flat, spec->dtype);
                    rocke_value_t* x_masked = bn_masked_shifted(b, valid, x_raw, shift);
                    rocke_value_t* c_one = rocke_b_const_f32(b, 1.0);
                    rocke_value_t* c_zero = rocke_b_const_f32(b, 0.0);
                    rocke_value_t* valid_f = rocke_b_select(b, valid, c_one, c_zero);
                    sum_p = rocke_b_fadd(b, sum_p, x_masked);
                    sumsq_p = rocke_b_fadd(b, sumsq_p, rocke_b_fmul(b, x_masked, x_masked));
                    count_p = rocke_b_fadd(b, count_p, valid_f);
                }
            }
        }

        {
            rocke_value_t* is_empty = rocke_b_fcmp(b, "oeq", count_p, rocke_b_const_f32(b, 0.0));
            rocke_value_t* safe_count
                = rocke_b_select(b, is_empty, rocke_b_const_f32(b, 1.0), count_p);
            rocke_value_t* mean_p = rocke_b_fdiv(b, sum_p, safe_count);
            rocke_value_t* m2_zero = rocke_b_const_f32(b, 0.0);
            rocke_value_t* m2_fmul = rocke_b_fmul(b, mean_p, sum_p);
            rocke_value_t* m2_fsub = rocke_b_fsub(b, sumsq_p, m2_fmul);
            rocke_value_t* m2_p = rocke_b_select(b, is_empty, m2_zero, m2_fsub);
            mean_p = rocke_b_select(b, is_empty, rocke_b_const_f32(b, 0.0), mean_p);

            rocke_value_t* mean;
            rocke_value_t* var;
            bn_reduce_channel_stats(b,
                                    spec->fast_reduce,
                                    BS,
                                    spec->wave_size,
                                    mean_p,
                                    m2_p,
                                    count_p,
                                    lds_mean,
                                    lds_m2,
                                    lds_count,
                                    tid,
                                    NULL,
                                    &mean,
                                    &var);

            {
                rocke_if_t iff = rocke_b_scf_if(b, rocke_b_cmp_eq(b, tid, rocke_b_const_i32(b, 0)));
                rocke_value_t* slot;
                rocke_value_t* m2_out;

                rocke_b_region_enter(b, iff.then_region);
                {
                    rocke_value_t* c_split = rocke_b_const_i32(b, spec->split_hw);
                    rocke_value_t* ch_split = rocke_b_mul(b, channel, c_split);
                    rocke_value_t* slot_base = rocke_b_add(b, ch_split, split_id);
                    rocke_value_t* c_three = rocke_b_const_i32(b, 3);
                    slot = rocke_b_mul(b, slot_base, c_three);
                }
                m2_out = rocke_b_fmul(b, var, total_count);
                /* ``mean`` is relative to the channel shift: the workspace
                 * holds the true mean so the combine merge needs no shift. */
                rocke_b_global_store(b, Workspace, slot, rocke_b_fadd(b, mean, shift), 1);
                rocke_b_global_store(
                    b, Workspace, rocke_b_add(b, slot, rocke_b_const_i32(b, 1)), m2_out, 1);
                rocke_b_global_store(
                    b, Workspace, rocke_b_add(b, slot, rocke_b_const_i32(b, 2)), total_count, 1);
                rocke_b_region_leave(b);
            }
        }
    }

    if(!rocke_ir_builder_ok(b))
    {
        return NULL;
    }
    return b->kernel;
}

rocke_kernel_def_t* rocke_build_batchnorm2d_reduce_partial_new(
    rocke_ir_builder_t* b, const rocke_batchnorm2d_split_spec_t* spec, const char* arch)
{
    return ckc::guard_builder(b, [&]() -> rocke_kernel_def_t* {
        char name[256];
        if(b == NULL || spec == NULL)
        {
            return NULL;
        }
        if(bn_split_kernel_name(spec, "reduce", name, sizeof name) != ROCKE_OK)
        {
            return NULL;
        }
        if(rocke_ir_builder_init(b, name) != ROCKE_OK)
        {
            return NULL;
        }
        return rocke_build_batchnorm2d_reduce_partial(b, spec, arch);
    });
}

/* ------------------------------------------------------------------ *
 * build_batchnorm2d_combine_apply (kernel B)
 * ------------------------------------------------------------------ */

rocke_kernel_def_t* rocke_build_batchnorm2d_combine_apply(
    rocke_ir_builder_t* b, const rocke_batchnorm2d_split_spec_t* spec, const char* arch)
{
    const rocke_type_t* io_ty;
    int BS, VEC, N, C, HW, CPB, split_hw;
    int ept_row_main, main_elems_per_row, tail_chunks;
    bool ok;

    rocke_value_t* X;
    rocke_value_t* Workspace;
    rocke_value_t* Gamma;
    rocke_value_t* Beta;
    rocke_value_t* Y;
    rocke_bn_stat_ptrs_t stat;
    const rocke_type_t* out_ty;
    const char* out_dt;
    rocke_value_t* eps;
    rocke_value_t* momentum;
    rocke_value_t* tid;
    rocke_value_t* base_channel;
    rocke_value_t* lds_mean = NULL;
    rocke_value_t* lds_m2 = NULL;
    rocke_value_t* lds_count = NULL;
    rocke_param_opts_t opts;

    rocke_tensor_view_t x_view, y_view;
    rocke_tensor_view_t lds_mean_v, lds_m2_v, lds_count_v;
    int shape2[2];
    int lengths2[2];
    rocke_value_t* origin[2];
    int ldsshape[1];
    int cb;

    if(b == NULL || spec == NULL)
    {
        return NULL;
    }
    ok = rocke_batchnorm2d_is_valid_split_spec(spec, arch, NULL, 0);
    if(!ok)
    {
        (void)rocke_i_set_err(b, ROCKE_ERR_VALUE, "%s", "invalid batchnorm2d split spec");
        return NULL;
    }

    io_ty = rocke_b_io_ir_type(b, spec->dtype);
    if(io_ty == NULL)
    {
        return NULL;
    }
    out_dt = rocke_bn_out_dtype(spec->dtype, spec->out_dtype);
    out_ty = rocke_b_io_ir_type(b, out_dt);
    if(out_ty == NULL)
    {
        return NULL;
    }
    BS = spec->block_size;
    VEC = spec->vec;
    N = spec->n;
    C = spec->c;
    HW = rocke_batchnorm2d_split_hw(spec);
    CPB = spec->channels_per_block;
    split_hw = spec->split_hw;

    bn_hw_row_split(HW, BS, VEC, &ept_row_main, &main_elems_per_row, &tail_chunks);

    rocke_attr_set_int(b, &b->kernel->attrs, "max_workgroup_size", BS);

    memset(&opts, 0, sizeof opts);
    opts.noalias = true;
    opts.noalias_set = true;
    opts.readonly = true;
    opts.readonly_set = true;
    opts.align = 16;
    opts.align_set = true;
    X = rocke_b_param(b, "X", rocke_ptr_type(b, io_ty, "global"), &opts);

    memset(&opts, 0, sizeof opts);
    opts.noalias = true;
    opts.noalias_set = true;
    opts.readonly = true;
    opts.readonly_set = true;
    Workspace = rocke_b_param(b, "Workspace", rocke_ptr_type(b, rocke_f32(), "global"), &opts);

    rocke_bn_gamma_beta_params(b, &Gamma, &Beta);

    memset(&opts, 0, sizeof opts);
    opts.noalias = true;
    opts.noalias_set = true;
    opts.writeonly = true;
    opts.writeonly_set = true;
    opts.align = 16;
    opts.align_set = true;
    Y = rocke_b_param(b, "Y", rocke_ptr_type(b, out_ty, "global"), &opts);
    rocke_bn_stat_ptr_params(b, &stat);

    (void)rocke_b_param(b, "N", rocke_i32(), NULL);
    (void)rocke_b_param(b, "C", rocke_i32(), NULL);
    (void)rocke_b_param(b, "H", rocke_i32(), NULL);
    (void)rocke_b_param(b, "W", rocke_i32(), NULL);
    eps = rocke_b_param(b, "eps", rocke_f32(), NULL);
    momentum = rocke_b_param(b, "momentum", rocke_f32(), NULL);

    tid = rocke_b_thread_id_x(b);
    base_channel = rocke_b_block_id_x(b);

    shape2[0] = N * C;
    shape2[1] = HW;
    rocke_make_naive_tensor_view_packed(&x_view, X, shape2, 2, io_ty);
    rocke_make_naive_tensor_view_packed(&y_view, Y, shape2, 2, out_ty);

    ldsshape[0] = BS;
    rocke_make_lds_view(b, &lds_mean_v, rocke_f32(), ldsshape, 1, "lds_mean", NULL);
    rocke_make_lds_view(b, &lds_m2_v, rocke_f32(), ldsshape, 1, "lds_m2", NULL);
    rocke_make_lds_view(b, &lds_count_v, rocke_f32(), ldsshape, 1, "lds_count", NULL);
    lds_mean = lds_mean_v.base;
    lds_m2 = lds_m2_v.base;
    lds_count = lds_count_v.base;

    lengths2[0] = 1;
    lengths2[1] = HW;

    for(cb = 0; cb < CPB; ++cb)
    {
        rocke_value_t* channel;
        rocke_value_t* has_slot;
        rocke_value_t* slot_tid;
        rocke_value_t* slot;
        rocke_value_t* mean_raw;
        rocke_value_t* m2_raw;
        rocke_value_t* count_raw;
        rocke_value_t* mean_p;
        rocke_value_t* m2_p;
        rocke_value_t* count_p;
        rocke_value_t* mean = NULL;
        rocke_value_t* var = NULL;
        rocke_value_t* inv_std;
        rocke_value_t* gamma_v;
        rocke_value_t* beta_v;
        rocke_value_t* scale;
        int n;

        if(CPB == 1)
        {
            channel = base_channel;
        }
        else
        {
            rocke_value_t* scaled = rocke_b_mul(b, base_channel, rocke_b_const_i32(b, CPB));
            rocke_value_t* cb_const = rocke_b_const_i32(b, cb);
            channel = rocke_b_add(b, scaled, cb_const);
            if(cb > 0)
            {
                rocke_b_sync(b);
            }
        }

        has_slot = rocke_b_cmp_lt(b, tid, rocke_b_const_i32(b, split_hw));
        slot_tid = rocke_b_select(b, has_slot, tid, rocke_b_const_i32(b, 0));
        {
            rocke_value_t* c_split = rocke_b_const_i32(b, split_hw);
            rocke_value_t* ch_split = rocke_b_mul(b, channel, c_split);
            rocke_value_t* slot_base = rocke_b_add(b, ch_split, slot_tid);
            rocke_value_t* c_three = rocke_b_const_i32(b, 3);
            slot = rocke_b_mul(b, slot_base, c_three);
        }
        mean_raw = rocke_b_global_load_f32(b, Workspace, slot, 4);
        m2_raw = rocke_b_global_load_f32(
            b, Workspace, rocke_b_add(b, slot, rocke_b_const_i32(b, 1)), 4);
        count_raw = rocke_b_global_load_f32(
            b, Workspace, rocke_b_add(b, slot, rocke_b_const_i32(b, 2)), 4);
        mean_p = rocke_b_select(b, has_slot, mean_raw, rocke_b_const_f32(b, 0.0));
        m2_p = rocke_b_select(b, has_slot, m2_raw, rocke_b_const_f32(b, 0.0));
        count_p = rocke_b_select(b, has_slot, count_raw, rocke_b_const_f32(b, 0.0));

        bn_reduce_channel_stats(b,
                                spec->fast_reduce,
                                BS,
                                spec->wave_size,
                                mean_p,
                                m2_p,
                                count_p,
                                lds_mean,
                                lds_m2,
                                lds_count,
                                tid,
                                NULL,
                                &mean,
                                &var);

        {
            rocke_if_t iff = rocke_b_scf_if(b, rocke_b_cmp_eq(b, tid, rocke_b_const_i32(b, 0)));

            rocke_b_region_enter(b, iff.then_region);
            {
                rocke_value_t* full_count = rocke_b_const_f32(b, (double)N * (double)HW);
                rocke_bn_emit_stat_outputs(b, &stat, channel, mean, var, full_count, eps, momentum);
            }
            rocke_b_region_leave(b);
        }

        inv_std = rocke_bn_inv_std(b, NULL, var, eps);
        gamma_v = rocke_b_global_load_f32(b, Gamma, channel, 4);
        beta_v = rocke_b_global_load_f32(b, Beta, channel, 4);
        scale = rocke_b_fmul(b, inv_std, gamma_v);

        for(n = 0; n < N; ++n)
        {
            rocke_value_t* row_n = rocke_b_add(b, rocke_b_const_i32(b, n * C), channel);
            rocke_tile_window_t y_tile_n;
            rocke_tile_window_t x_tile_n;
            bn_pass2_ctx_t p2;
            int tc;

            origin[0] = row_n;
            origin[1] = rocke_b_const_i32(b, 0);
            rocke_make_tile_window(&y_tile_n, &y_view, lengths2, origin, 2);
            origin[0] = row_n;
            origin[1] = rocke_b_const_i32(b, 0);
            rocke_make_tile_window(&x_tile_n, &x_view, lengths2, origin, 2);

            p2.two_pass = true;
            p2.training = true;
            p2.vec = VEC;
            p2.x_tile_n = &x_tile_n;
            p2.mean = mean;
            p2.scale = scale;
            p2.beta_v = beta_v;

            rocke_pass2_row_chunks(
                b, &y_tile_n, tid, BS, VEC, ept_row_main, NULL, bn_pass2_body, &p2, NULL, 0);

            for(tc = 0; tc < tail_chunks; ++tc)
            {
                rocke_value_t* idx_col
                    = rocke_b_add(b, rocke_b_const_i32(b, main_elems_per_row + tc * BS), tid);
                rocke_value_t* valid_tail = rocke_b_cmp_lt(b, idx_col, rocke_b_const_i32(b, HW));
                rocke_if_t tail_iff = rocke_b_scf_if(b, valid_tail);
                rocke_value_t* flat;
                rocke_value_t* x_raw;
                rocke_value_t* y_val;

                rocke_b_region_enter(b, tail_iff.then_region);
                flat = rocke_b_add(b, rocke_b_mul(b, row_n, rocke_b_const_i32(b, HW)), idx_col);
                x_raw = rocke_b_load_scalar_as_f32(b, X, flat, spec->dtype);
                y_val
                    = rocke_b_fadd(b, rocke_b_fmul(b, rocke_b_fsub(b, x_raw, mean), scale), beta_v);
                rocke_b_store_scalar_from_f32(b, Y, flat, y_val, out_dt);
                rocke_b_region_leave(b);
            }
        }
    }

    if(!rocke_ir_builder_ok(b))
    {
        return NULL;
    }
    return b->kernel;
}

rocke_kernel_def_t* rocke_build_batchnorm2d_combine_apply_new(
    rocke_ir_builder_t* b, const rocke_batchnorm2d_split_spec_t* spec, const char* arch)
{
    return ckc::guard_builder(b, [&]() -> rocke_kernel_def_t* {
        char name[256];
        if(b == NULL || spec == NULL)
        {
            return NULL;
        }
        if(bn_split_kernel_name(spec, "combine", name, sizeof name) != ROCKE_OK)
        {
            return NULL;
        }
        if(rocke_ir_builder_init(b, name) != ROCKE_OK)
        {
            return NULL;
        }
        return rocke_build_batchnorm2d_combine_apply(b, spec, arch);
    });
}

/* ===================================================================== *
 * Shared param-option helpers for the AOT-generic kernels below.
 * ===================================================================== */

static rocke_param_opts_t bn_opts(bool readonly, bool writeonly, int align)
{
    rocke_param_opts_t o;
    memset(&o, 0, sizeof o);
    o.noalias = true;
    o.noalias_set = true;
    if(readonly)
    {
        o.readonly = true;
        o.readonly_set = true;
    }
    if(writeonly)
    {
        o.writeonly = true;
        o.writeonly_set = true;
    }
    if(align > 0)
    {
        o.align = align;
        o.align_set = true;
    }
    return o;
}

/* ===================================================================== *
 * Flat elementwise inference (AOT-generic)
 *
 * C99 port of batchnorm2d.py's "Flat elementwise inference" section:
 * BatchNorm2DFlatInferSpec / build_batchnorm2d_flat_infer.
 * ===================================================================== */

rocke_batchnorm2d_flat_infer_spec_t rocke_batchnorm2d_flat_infer_spec_default(void)
{
    rocke_batchnorm2d_flat_infer_spec_t s;
    s.block_size = 256;
    s.vec = 8;
    s.unroll = 1;
    s.aligned = true;
    s.dtype = "f16";
    s.out_dtype = "";
    s.wave_size = 64;
    s.name = "rocke_batchnorm2d_flat_infer";
    return s;
}

int rocke_batchnorm2d_flat_infer_tile_elems(const rocke_batchnorm2d_flat_infer_spec_t* spec)
{
    if(spec == NULL)
    {
        return 0;
    }
    return spec->block_size * spec->vec * spec->unroll;
}

/* kernel_name_join(name, dtype, f"b{bs}", f"v{vec}", f"u{unroll}",
 *                  flags={"al": aligned, "dyn": True, **bn_out_name_flag(self)}) */
rocke_status_t rocke_batchnorm2d_flat_infer_kernel_name(
    const rocke_batchnorm2d_flat_infer_spec_t* spec, char* out, size_t out_cap)
{
    char part_b[32];
    char part_v[32];
    char part_u[32];
    const char* parts[4];
    const char* flag_names[3];
    int flag_on[3];
    char out_flag[16];

    if(spec == NULL || out == NULL)
    {
        return ROCKE_ERR_VALUE;
    }
    snprintf(part_b, sizeof part_b, "b%d", spec->block_size);
    snprintf(part_v, sizeof part_v, "v%d", spec->vec);
    snprintf(part_u, sizeof part_u, "u%d", spec->unroll);
    parts[0] = spec->dtype;
    parts[1] = part_b;
    parts[2] = part_v;
    parts[3] = part_u;
    flag_names[0] = "al";
    flag_on[0] = spec->aligned ? 1 : 0;
    flag_names[1] = "dyn";
    flag_on[1] = 1;
    flag_on[2]
        = rocke_bn_out_name_flag(spec->dtype, spec->out_dtype, true, out_flag, sizeof out_flag);
    flag_names[2] = out_flag;
    return rocke_kernel_name_join(spec->name, parts, 4, flag_names, flag_on, 3, out, out_cap, NULL);
}

bool rocke_batchnorm2d_is_valid_flat_infer_spec(const rocke_batchnorm2d_flat_infer_spec_t* spec,
                                                const char* arch,
                                                char* reason,
                                                size_t reason_cap)
{
    char msg[96];
    const char* why;
    (void)arch;
    if(reason != NULL && reason_cap > 0)
    {
        reason[0] = '\0';
    }
    if(spec == NULL)
    {
        bn_set_reason(reason, reason_cap, "null spec");
        return false;
    }
    if(!rocke_bn_wave_size_ok(spec->wave_size))
    {
        bn_set_reason(reason, reason_cap, "wave_size must be a positive power of two");
        return false;
    }
    why = rocke_bn_out_dtype_error(spec->dtype, spec->out_dtype);
    if(why != NULL)
    {
        bn_set_reason(reason, reason_cap, why);
        return false;
    }
    if(spec->dtype == NULL
       || (strcmp(spec->dtype, "f16") != 0 && strcmp(spec->dtype, "bf16") != 0
           && strcmp(spec->dtype, "f32") != 0))
    {
        snprintf(msg, sizeof msg, "unsupported dtype '%s'", spec->dtype ? spec->dtype : "None");
        bn_set_reason(reason, reason_cap, msg);
        return false;
    }
    if(spec->vec != 1 && spec->vec != 2 && spec->vec != 4 && spec->vec != 8)
    {
        bn_set_reason(reason, reason_cap, "vec must be 1/2/4/8");
        return false;
    }
    if(strcmp(spec->dtype, "f32") == 0 && spec->vec == 8)
    {
        bn_set_reason(reason, reason_cap, "f32 vec must be 1/2/4 (16-byte vectors)");
        return false;
    }
    if(spec->unroll != 1 && spec->unroll != 2 && spec->unroll != 4 && spec->unroll != 8
       && spec->unroll != 16)
    {
        bn_set_reason(reason, reason_cap, "unroll must be 1/2/4/8/16");
        return false;
    }
    if(spec->wave_size <= 0 || spec->block_size % spec->wave_size != 0 || spec->block_size <= 0
       || spec->block_size > 1024)
    {
        bn_set_reason(reason, reason_cap, "block_size must be a wave multiple <= 1024");
        return false;
    }
    if(spec->vec == 1 && !spec->aligned)
    {
        bn_set_reason(reason, reason_cap, "vec=1 never straddles rows; use aligned");
        return false;
    }
    return true;
}

bool rocke_batchnorm2d_flat_infer_admits(const rocke_batchnorm2d_flat_infer_spec_t* spec,
                                         int n,
                                         int c,
                                         int h,
                                         int w,
                                         char* reason,
                                         size_t reason_cap)
{
    long long hw;
    long long total;
    if(reason != NULL && reason_cap > 0)
    {
        reason[0] = '\0';
    }
    if(spec == NULL)
    {
        bn_set_reason(reason, reason_cap, "null spec");
        return false;
    }
    hw = (long long)h * (long long)w;
    total = (long long)n * (long long)c * hw;
    if(total <= 0
       || !rocke_bn_i32_index_fits(total, (long long)rocke_batchnorm2d_flat_infer_tile_elems(spec)))
    {
        bn_set_reason(reason, reason_cap, "element count out of i32 range");
        return false;
    }
    if(total % spec->vec != 0)
    {
        bn_set_reason(reason, reason_cap, "N*C*H*W not a multiple of vec");
        return false;
    }
    if(spec->aligned)
    {
        if(hw % spec->vec != 0)
        {
            bn_set_reason(reason, reason_cap, "aligned variant needs H*W % vec == 0");
            return false;
        }
    }
    else
    {
        if(hw % spec->vec == 0)
        {
            bn_set_reason(reason, reason_cap, "unaligned variant only for H*W % vec != 0");
            return false;
        }
        if(hw < spec->vec)
        {
            bn_set_reason(reason, reason_cap, "H*W smaller than vec");
            return false;
        }
    }
    return true;
}

rocke_status_t rocke_batchnorm2d_flat_infer_grid(
    int n, int c, int h, int w, const rocke_batchnorm2d_flat_infer_spec_t* spec, int out[3])
{
    long long total;
    long long tile;
    if(out == NULL || spec == NULL)
    {
        return ROCKE_ERR_VALUE;
    }
    tile = rocke_batchnorm2d_flat_infer_tile_elems(spec);
    if(tile <= 0)
    {
        return ROCKE_ERR_VALUE;
    }
    total = (long long)n * (long long)c * (long long)h * (long long)w;
    out[0] = (int)((total + tile - 1) / tile);
    out[1] = 1;
    out[2] = 1;
    return ROCKE_OK;
}

typedef struct bn_flat_group
{
    rocke_value_t* es;
    rocke_value_t* valid;
    rocke_value_t* xs[8];
    rocke_value_t* sc0;
    rocke_value_t* sh0;
    bool has_lanes;
    rocke_value_t* col0;
    rocke_value_t* sc1;
    rocke_value_t* sh1;
} bn_flat_group_t;

typedef struct bn_flat_ctx
{
    const rocke_batchnorm2d_flat_infer_spec_t* spec;
    rocke_value_t* X;
    rocke_value_t* Gamma;
    rocke_value_t* Beta;
    rocke_value_t* MeanIn;
    rocke_value_t* VarIn;
    rocke_value_t* eps;
    rocke_value_t* inv_flag;
} bn_flat_ctx_t;

/* Python scale_shift(ch) closure. */
static void bn_flat_scale_shift(rocke_ir_builder_t* b,
                                const bn_flat_ctx_t* ctx,
                                rocke_value_t* ch,
                                rocke_value_t** out_sc,
                                rocke_value_t** out_sh)
{
    rocke_value_t* mean = rocke_b_global_load_f32(b, ctx->MeanIn, ch, 4);
    rocke_value_t* var = rocke_b_global_load_f32(b, ctx->VarIn, ch, 4);
    rocke_value_t* g = rocke_b_global_load_f32(b, ctx->Gamma, ch, 4);
    rocke_value_t* bt = rocke_b_global_load_f32(b, ctx->Beta, ch, 4);
    rocke_value_t* sc = rocke_b_fmul(b, rocke_bn_inv_std(b, ctx->inv_flag, var, ctx->eps), g);
    rocke_value_t* ms = rocke_b_fmul(b, mean, sc);
    *out_sc = sc;
    *out_sh = rocke_b_fsub(b, bt, ms);
}

/* Python load_x(e) closure. */
static void bn_flat_load_x(rocke_ir_builder_t* b,
                           const bn_flat_ctx_t* ctx,
                           rocke_value_t* e,
                           rocke_value_t** xs)
{
    int VEC = ctx->spec->vec;
    int i;
    if(VEC == 1)
    {
        xs[0] = rocke_b_load_scalar_as_f32(b, ctx->X, e, ctx->spec->dtype);
        return;
    }
    {
        rocke_value_t* v = rocke_b_load_vec(b, ctx->X, e, ctx->spec->dtype, VEC);
        for(i = 0; i < VEC; ++i)
        {
            xs[i] = rocke_b_cast_to_f32(b, rocke_b_vec_extract(b, v, i));
        }
    }
}

rocke_kernel_def_t*
    rocke_build_batchnorm2d_flat_infer(rocke_ir_builder_t* b,
                                       const rocke_batchnorm2d_flat_infer_spec_t* spec)
{
    const rocke_type_t* io_ty;
    const rocke_type_t* out_ty;
    const char* out_dt;
    rocke_value_t* inv_flag;
    int BS, VEC, U, u, i;
    rocke_param_opts_t opts;
    rocke_value_t *X, *Gamma, *Beta, *Y, *MeanIn, *VarIn;
    rocke_value_t *p_n, *p_c, *p_h, *p_w, *eps = NULL;
    rocke_value_t *HW, *total, *tid, *tile_base, *last_start, *c_last;
    bn_flat_ctx_t ctx;
    bn_flat_group_t* groups;
    char why[128];

    if(b == NULL || spec == NULL)
    {
        return NULL;
    }
    if(!rocke_batchnorm2d_is_valid_flat_infer_spec(spec, "gfx950", why, sizeof why))
    {
        (void)rocke_i_set_err(b, ROCKE_ERR_VALUE, "%s", why);
        return NULL;
    }
    io_ty = rocke_b_io_ir_type(b, spec->dtype);
    if(io_ty == NULL)
    {
        return NULL;
    }
    out_dt = rocke_bn_out_dtype(spec->dtype, spec->out_dtype);
    out_ty = rocke_b_io_ir_type(b, out_dt);
    if(out_ty == NULL)
    {
        return NULL;
    }
    BS = spec->block_size;
    VEC = spec->vec;
    U = spec->unroll;

    rocke_attr_set_int(b, &b->kernel->attrs, "max_workgroup_size", BS);

    opts = bn_opts(true, false, 16);
    X = rocke_b_param(b, "X", rocke_ptr_type(b, io_ty, "global"), &opts);
    rocke_bn_gamma_beta_params(b, &Gamma, &Beta);
    opts = bn_opts(false, true, 16);
    Y = rocke_b_param(b, "Y", rocke_ptr_type(b, out_ty, "global"), &opts);
    rocke_bn_infer_stat_params(b, &MeanIn, &VarIn);
    p_n = rocke_b_param(b, "N", rocke_i32(), NULL);
    p_c = rocke_b_param(b, "C", rocke_i32(), NULL);
    p_h = rocke_b_param(b, "H", rocke_i32(), NULL);
    p_w = rocke_b_param(b, "W", rocke_i32(), NULL);
    rocke_bn_infer_scalar_params(b, &eps, &inv_flag);

    HW = rocke_b_mul(b, p_h, p_w);
    total = rocke_b_mul(b, rocke_b_mul(b, p_n, p_c), HW);
    tid = rocke_b_thread_id_x(b);
    {
        rocke_value_t* bid = rocke_b_block_id_x(b);
        tile_base = rocke_b_mul(b, bid, rocke_b_const_i32(b, BS * VEC * U));
    }
    /* >= 0: total is a positive multiple of VEC */
    last_start = rocke_b_sub(b, total, rocke_b_const_i32(b, VEC));
    c_last = rocke_b_sub(b, p_c, rocke_b_const_i32(b, 1));

    ctx.spec = spec;
    ctx.X = X;
    ctx.Gamma = Gamma;
    ctx.Beta = Beta;
    ctx.MeanIn = MeanIn;
    ctx.VarIn = VarIn;
    ctx.eps = eps;
    ctx.inv_flag = inv_flag;

    groups = (bn_flat_group_t*)calloc((size_t)U, sizeof(bn_flat_group_t));
    if(groups == NULL)
    {
        (void)rocke_i_set_err(b, ROCKE_ERR_VALUE, "%s", "out of memory");
        return NULL;
    }

    /* Phase 1: issue every group's index math, X load and parameter loads. */
    for(u = 0; u < U; ++u)
    {
        bn_flat_group_t* g = &groups[u];
        rocke_value_t *t_u, *e0, *row, *q, *ch0;
        t_u = rocke_b_add(b, tid, rocke_b_const_i32(b, u * BS));
        e0 = rocke_b_add(b, tile_base, rocke_b_mul(b, t_u, rocke_b_const_i32(b, VEC)));
        g->valid = rocke_b_cmp_lt(b, e0, total);
        g->es = rocke_b_smin(b, e0, last_start); /* clamped: loads always in-bounds */
        row = rocke_b_div(b, g->es, HW);
        q = rocke_b_mul(b, rocke_b_div(b, row, p_c), p_c);
        ch0 = rocke_b_sub(b, row, q);
        bn_flat_load_x(b, &ctx, g->es, g->xs);
        bn_flat_scale_shift(b, &ctx, ch0, &g->sc0, &g->sh0);
        if(spec->aligned)
        {
            g->has_lanes = false;
        }
        else
        {
            rocke_value_t *ge, *zero, *ch0p1, *ch1;
            g->col0 = rocke_b_sub(b, g->es, rocke_b_mul(b, row, HW));
            ge = rocke_b_cmp_ge(b, ch0, c_last);
            zero = rocke_b_const_i32(b, 0);
            ch0p1 = rocke_b_add(b, ch0, rocke_b_const_i32(b, 1));
            ch1 = rocke_b_select(b, ge, zero, ch0p1);
            bn_flat_scale_shift(b, &ctx, ch1, &g->sc1, &g->sh1);
            g->has_lanes = true;
        }
    }

    /* Phase 2: compute and store. */
    for(u = 0; u < U; ++u)
    {
        bn_flat_group_t* g = &groups[u];
        rocke_value_t* ys[8];
        for(i = 0; i < VEC; ++i)
        {
            rocke_value_t *sc, *sh;
            if(!g->has_lanes)
            {
                sc = g->sc0;
                sh = g->sh0;
            }
            else
            {
                rocke_value_t* col_i = rocke_b_add(b, g->col0, rocke_b_const_i32(b, i));
                rocke_value_t* cross = rocke_b_cmp_ge(b, col_i, HW);
                sc = rocke_b_select(b, cross, g->sc1, g->sc0);
                sh = rocke_b_select(b, cross, g->sh1, g->sh0);
            }
            ys[i] = rocke_b_fma(b, g->xs[i], sc, sh);
        }
        {
            rocke_if_t iff = rocke_b_scf_if(b, g->valid);
            rocke_b_region_enter(b, iff.then_region);
            if(VEC == 1)
            {
                rocke_b_store_scalar_from_f32(b, Y, g->es, ys[0], out_dt);
            }
            else
            {
                rocke_value_t* packed = rocke_b_pack_f32_to(b, ys, VEC, out_dt);
                rocke_b_store_vec(b, Y, g->es, packed, VEC);
            }
            rocke_b_region_leave(b);
        }
    }
    free(groups);

    if(!rocke_ir_builder_ok(b))
    {
        return NULL;
    }
    return b->kernel;
}

rocke_kernel_def_t*
    rocke_build_batchnorm2d_flat_infer_new(rocke_ir_builder_t* b,
                                           const rocke_batchnorm2d_flat_infer_spec_t* spec)
{
    return ckc::guard_builder(b, [&]() -> rocke_kernel_def_t* {
        char name[256];
        if(b == NULL || spec == NULL)
        {
            return NULL;
        }
        if(rocke_batchnorm2d_flat_infer_kernel_name(spec, name, sizeof name) != ROCKE_OK)
        {
            return NULL;
        }
        if(rocke_ir_builder_init(b, name) != ROCKE_OK)
        {
            return NULL;
        }
        return rocke_build_batchnorm2d_flat_infer(b, spec);
    });
}

/* ===================================================================== *
 * Dynamic (AOT-generic) cross-CTA split reduction, training forward
 *
 * C99 port of batchnorm2d.py's BatchNorm2DSplitDynSpec /
 * build_batchnorm2d_split_dyn_reduce / build_batchnorm2d_split_dyn_apply.
 * ===================================================================== */

rocke_batchnorm2d_split_dyn_spec_t rocke_batchnorm2d_split_dyn_spec_default(void)
{
    rocke_batchnorm2d_split_dyn_spec_t s;
    s.block_size = 256;
    s.vec = 8;
    s.dtype = "f16";
    s.out_dtype = "";
    s.fast_reduce = false;
    s.wave_size = 64;
    s.dynamic = true;
    s.name = "rocke_batchnorm2d_splitdyn";
    return s;
}

/* kernel_name_join(name, dtype, f"b{bs}", f"v{vec}", kind, "dyn",
 *                  flags={"fr": fast_reduce}) */
rocke_status_t rocke_batchnorm2d_split_dyn_kernel_name(
    const rocke_batchnorm2d_split_dyn_spec_t* spec, const char* kind, char* out, size_t out_cap)
{
    char part_b[32];
    char part_v[32];
    const char* parts[5];
    const char* flag_names[2];
    int flag_on[2];
    char out_flag[16];

    if(spec == NULL || out == NULL)
    {
        return ROCKE_ERR_VALUE;
    }
    snprintf(part_b, sizeof part_b, "b%d", spec->block_size);
    snprintf(part_v, sizeof part_v, "v%d", spec->vec);
    parts[0] = spec->dtype;
    parts[1] = part_b;
    parts[2] = part_v;
    parts[3] = kind != NULL ? kind : "reduce";
    parts[4] = "dyn";
    flag_names[0] = "fr";
    flag_on[0] = spec->fast_reduce ? 1 : 0;
    /* The forward reduce kind reads no Y (Python reduce_uses_out = False). */
    flag_on[1] = rocke_bn_out_name_flag(
        spec->dtype, spec->out_dtype, strcmp(parts[3], "reduce") != 0, out_flag, sizeof out_flag);
    flag_names[1] = out_flag;
    return rocke_kernel_name_join(spec->name, parts, 5, flag_names, flag_on, 2, out, out_cap, NULL);
}

/* Per-CTA element counts ride in f32 partial counts: stay below 2**24. */
#define BN_SPLIT_MAX_CTA_ELEMS (1LL << 24)

static long long bn_ceil_div(long long a, long long d)
{
    return (a + d - 1) / d;
}

bool rocke_batchnorm2d_split_plan(const rocke_batchnorm2d_split_dyn_spec_t* spec,
                                  int n,
                                  int h,
                                  int w,
                                  int sn_req,
                                  int sh_req,
                                  rocke_batchnorm2d_split_plan_t* out)
{
    long long hw, g, hw_chunk, sh, n_chunk, sn, splits;
    if(spec == NULL || out == NULL)
    {
        return false;
    }
    hw = (long long)h * (long long)w;
    g = (long long)spec->block_size * (long long)spec->vec;
    if(sn_req < 1 || sh_req < 1 || n <= 0 || hw <= 0 || g <= 0)
    {
        return false;
    }
    hw_chunk = bn_ceil_div(bn_ceil_div(hw, sh_req), g) * g;
    sh = bn_ceil_div(hw, hw_chunk);
    n_chunk = bn_ceil_div(n, sn_req);
    sn = bn_ceil_div(n, n_chunk);
    splits = sn * sh;
    if(splits < 2 || splits > spec->block_size)
    {
        return false;
    }
    if(n_chunk * (hw_chunk < hw ? hw_chunk : hw) >= BN_SPLIT_MAX_CTA_ELEMS)
    {
        return false;
    }
    out->n_chunk = (int)n_chunk;
    out->hw_chunk = (int)hw_chunk;
    out->sn = (int)sn;
    out->sh = (int)sh;
    return true;
}

int rocke_batchnorm2d_split_dyn_workspace_floats(int c, const rocke_batchnorm2d_split_plan_t* plan)
{
    if(plan == NULL)
    {
        return 0;
    }
    return c * plan->sn * plan->sh * 3;
}

rocke_status_t
    rocke_batchnorm2d_split_dyn_grid(int c, const rocke_batchnorm2d_split_plan_t* plan, int out[3])
{
    if(out == NULL || plan == NULL)
    {
        return ROCKE_ERR_VALUE;
    }
    out[0] = c;
    out[1] = plan->sh;
    out[2] = plan->sn;
    return ROCKE_OK;
}

static const char* const k_bn_split_dyn_dtypes[] = {"f16", "bf16", "f32"};
static const int k_bn_split_dyn_vecs_16[] = {4, 8};

bool rocke_batchnorm2d_is_valid_split_dyn_spec(const rocke_batchnorm2d_split_dyn_spec_t* spec,
                                               const char* arch,
                                               char* reason,
                                               size_t reason_cap)
{
    const rocke_archtarget_t* target;
    rocke_io_spec_rule_t rule;
    rocke_arena_t arena;
    const char* why = NULL;
    int io_ok;

    if(reason != NULL && reason_cap > 0)
    {
        reason[0] = '\0';
    }
    if(spec == NULL)
    {
        bn_set_reason(reason, reason_cap, "null spec");
        return false;
    }
    if(!rocke_bn_wave_size_ok(spec->wave_size))
    {
        bn_set_reason(reason, reason_cap, "wave_size must be a positive power of two");
        return false;
    }
    why = rocke_bn_out_dtype_error(spec->dtype, spec->out_dtype);
    if(why != NULL)
    {
        bn_set_reason(reason, reason_cap, why);
        return false;
    }
    if(arch == NULL)
    {
        arch = "gfx950";
    }
    target = rocke_archtarget_from_gfx(arch);
    if(target == NULL)
    {
        bn_set_reason(reason, reason_cap, "unknown arch");
        return false;
    }
    if(spec->fast_reduce && spec->block_size % spec->wave_size != 0)
    {
        bn_set_reason(reason, reason_cap, "fast_reduce requires block_size divisible by wave_size");
        return false;
    }
    /* 16-bit data: 4 or 8 elements per thread; f32 data: 2 or 4 (8 / 16 B
     * accesses). */
    rocke_io_spec_rule_init(&rule, spec->dtype, spec->block_size, spec->vec);
    rule.n_per_block_set = 0;
    rule.allowed_dtypes = k_bn_split_dyn_dtypes;
    rule.num_allowed_dtypes = sizeof k_bn_split_dyn_dtypes / sizeof k_bn_split_dyn_dtypes[0];
    if(spec->dtype != NULL && strcmp(spec->dtype, "f32") == 0)
    {
        rule.allowed_vecs = k_bn_vecs_f32;
        rule.num_allowed_vecs = sizeof k_bn_vecs_f32 / sizeof k_bn_vecs_f32[0];
    }
    else
    {
        rule.allowed_vecs = k_bn_split_dyn_vecs_16;
        rule.num_allowed_vecs = sizeof k_bn_split_dyn_vecs_16 / sizeof k_bn_split_dyn_vecs_16[0];
    }
    if(rocke_arena_init(&arena, 4096) != ROCKE_OK)
    {
        bn_set_reason(reason, reason_cap, "arena init failed");
        return false;
    }
    io_ok = rocke_validate_io(&arena, &rule, &why);
    if(!io_ok)
    {
        bn_set_reason(reason, reason_cap, why != NULL ? why : "validate_io failed");
        rocke_arena_destroy(&arena);
        return false;
    }
    rocke_arena_destroy(&arena);
    if(spec->block_size > rocke_archtarget_max_threads_per_block(target))
    {
        bn_set_reason(reason, reason_cap, "block_size exceeds max_threads_per_block");
        return false;
    }
    if(!rocke_archtarget_fits_lds(target, (long)3 * (long)spec->block_size * 4L))
    {
        bn_set_reason(reason, reason_cap, "LDS budget exceeded");
        return false;
    }
    return true;
}

/* _split_dyn_block_reduce */
static void bn_split_dyn_block_reduce(rocke_ir_builder_t* b,
                                      const rocke_batchnorm2d_split_dyn_spec_t* spec,
                                      rocke_value_t* mean_p,
                                      rocke_value_t* m2_p,
                                      rocke_value_t* count_p,
                                      rocke_value_t* const* lds,
                                      rocke_value_t* tid,
                                      rocke_value_t** mean,
                                      rocke_value_t** var)
{
    bn_reduce_channel_stats(b,
                            spec->fast_reduce,
                            spec->block_size,
                            spec->wave_size,
                            mean_p,
                            m2_p,
                            count_p,
                            lds[0],
                            lds[1],
                            lds[2],
                            tid,
                            NULL,
                            mean,
                            var);
}

/* _split_dyn_geometry (shared with the backward split builders). */
void rocke_bn_split_dyn_geometry(rocke_ir_builder_t* b,
                                 rocke_value_t* p_n,
                                 rocke_value_t* p_nch,
                                 rocke_value_t* p_hwch,
                                 rocke_value_t* HW,
                                 rocke_bn_split_geom_t* out)
{
    rocke_bn_split_geom_t g;
    rocke_value_t *hw_lo, *hw_m1, *rem, *seg_min, *n_end;
    g.sh_id = rocke_b_block_id_y(b);
    g.sn_id = rocke_b_block_id_z(b);
    hw_lo = rocke_b_mul(b, g.sh_id, p_hwch);
    hw_m1 = rocke_b_sub(b, HW, rocke_b_const_i32(b, 1));
    g.hw_lo = rocke_b_smin(b, hw_lo, hw_m1);
    rem = rocke_b_sub(b, HW, hw_lo);
    seg_min = rocke_b_smin(b, rem, p_hwch);
    g.seg_len = rocke_b_smax(b, seg_min, rocke_b_const_i32(b, 0));
    g.n_lo = rocke_b_mul(b, g.sn_id, p_nch);
    n_end = rocke_b_add(b, g.n_lo, p_nch);
    g.n_hi = rocke_b_smin(b, p_n, n_end);
    n_end = rocke_b_sub(b, g.n_hi, g.n_lo);
    g.n_cnt = rocke_b_smax(b, n_end, rocke_b_const_i32(b, 0));
    *out = g;
}

static void bn_split_dyn_lds(rocke_ir_builder_t* b, int BS, rocke_value_t** lds)
{
    static const char* const names[3] = {"lds_mean", "lds_m2", "lds_count"};
    int shape1[1];
    int k;
    shape1[0] = BS;
    for(k = 0; k < 3; ++k)
    {
        rocke_tensor_view_t v;
        rocke_make_lds_view(b, &v, rocke_f32(), shape1, 1, names[k], NULL);
        lds[k] = v.base;
    }
}

rocke_kernel_def_t*
    rocke_build_batchnorm2d_split_dyn_reduce(rocke_ir_builder_t* b,
                                             const rocke_batchnorm2d_split_dyn_spec_t* spec)
{
    const rocke_type_t* io_ty;
    int BS, VEC, tc;
    rocke_param_opts_t opts;
    rocke_value_t *X, *Workspace, *p_n, *p_c, *p_h, *p_w, *p_nch, *p_hwch, *p_sh, *p_sn;
    rocke_value_t *HW, *tid, *channel, *seg_last, *shift;
    rocke_value_t* lds[3];
    rocke_tensor_view_t x_view;
    rocke_stride_t row_stride[2];
    int shape2[2];
    int lengths2[2];
    rocke_value_t* origin[2];
    rocke_bn_split_geom_t g;
    rocke_iter_arg_t outer_iter_args[3];
    rocke_for_t outer_for;
    rocke_value_t *sum_p, *sumsq_p, *tail_count_p;
    rocke_value_t *trip_count, *main_per_thread_total, *count_val, *count_safe, *mean_p, *m2_p;
    rocke_value_t *mean = NULL, *var = NULL;
    rocke_value_t *total_count, *is_empty, *mean_out, *m2_out;
    char why[128];

    if(b == NULL || spec == NULL)
    {
        return NULL;
    }
    if(!rocke_batchnorm2d_is_valid_split_dyn_spec(spec, "gfx950", why, sizeof why))
    {
        (void)rocke_i_set_err(
            b, ROCKE_ERR_VALUE, "invalid batchnorm2d dynamic split spec: %s", why);
        return NULL;
    }
    io_ty = rocke_b_io_ir_type(b, spec->dtype);
    if(io_ty == NULL)
    {
        return NULL;
    }
    BS = spec->block_size;
    VEC = spec->vec;

    rocke_attr_set_int(b, &b->kernel->attrs, "max_workgroup_size", BS);

    opts = bn_opts(true, false, 16);
    X = rocke_b_param(b, "X", rocke_ptr_type(b, io_ty, "global"), &opts);
    opts = bn_opts(false, false, 0);
    Workspace = rocke_b_param(b, "Workspace", rocke_ptr_type(b, rocke_f32(), "global"), &opts);
    p_n = rocke_b_param(b, "N", rocke_i32(), NULL);
    p_c = rocke_b_param(b, "C", rocke_i32(), NULL);
    p_h = rocke_b_param(b, "H", rocke_i32(), NULL);
    p_w = rocke_b_param(b, "W", rocke_i32(), NULL);
    p_nch = rocke_b_param(b, "NChunk", rocke_i32(), NULL);
    p_hwch = rocke_b_param(b, "HwChunk", rocke_i32(), NULL);
    p_sh = rocke_b_param(b, "SplitHw", rocke_i32(), NULL);
    p_sn = rocke_b_param(b, "SplitN", rocke_i32(), NULL);

    HW = rocke_b_mul(b, p_h, p_w);
    tid = rocke_b_thread_id_x(b);
    channel = rocke_b_block_id_x(b);
    rocke_bn_split_dyn_geometry(b, p_n, p_nch, p_hwch, HW, &g);

    shape2[0] = 1;
    shape2[1] = 1;
    row_stride[0] = rocke_stride_value(HW);
    row_stride[1] = rocke_stride_imm(1);
    rocke_make_global_view(&x_view, X, shape2, 2, io_ty, row_stride);
    bn_split_dyn_lds(b, BS, lds);
    {
        rocke_value_t* s_m1 = rocke_b_sub(b, g.seg_len, rocke_b_const_i32(b, 1));
        seg_last = rocke_b_smax(b, s_m1, rocke_b_const_i32(b, 0));
    }
    shift = bn_channel_shift(b, spec->dtype, X, channel, HW, 0);

    {
        rocke_value_t* step = rocke_b_const_i32(b, 1);
        outer_iter_args[0].name = "sum_p";
        outer_iter_args[0].init = rocke_b_const_f32(b, 0.0);
        outer_iter_args[1].name = "sumsq_p";
        outer_iter_args[1].init = rocke_b_const_f32(b, 0.0);
        outer_iter_args[2].name = "tail_count_p";
        outer_iter_args[2].init = rocke_b_const_f32(b, 0.0);
        outer_for
            = rocke_b_scf_for_iter(b, g.n_lo, g.n_hi, step, outer_iter_args, 3, "n0", false, true);
    }
    rocke_b_region_enter(b, outer_for.body);
    {
        rocke_value_t* n_iv = outer_for.iv;
        rocke_value_t* row_n = rocke_b_add(b, rocke_b_mul(b, n_iv, p_c), channel);
        rocke_tile_window_t x_tile_n;
        rocke_iter_arg_t inner_iter_args[2];
        rocke_sweep_dynamic_result_t sweep_res;
        rocke_value_t *sp, *sqp, *tcp;
        rocke_value_t* new_vals[3];

        lengths2[0] = 1;
        lengths2[1] = 1;
        origin[0] = row_n;
        origin[1] = g.hw_lo;
        rocke_make_tile_window(&x_tile_n, &x_view, lengths2, origin, 2);

        inner_iter_args[0].name = "sum_p_hw";
        inner_iter_args[0].init = outer_for.iter_vars[0];
        inner_iter_args[1].name = "sumsq_p_hw";
        inner_iter_args[1].init = outer_for.iter_vars[1];

        sweep_res = rocke_sweep_row_chunks_dynamic(b,
                                                   &x_tile_n,
                                                   tid,
                                                   BS,
                                                   VEC,
                                                   g.seg_len,
                                                   inner_iter_args,
                                                   2,
                                                   NULL,
                                                   bn_dyn_pass1_body,
                                                   shift,
                                                   "hw0");
        sp = sweep_res.final_iter_vals[0];
        sqp = sweep_res.final_iter_vals[1];
        tcp = outer_for.iter_vars[2];

        for(tc = 0; tc < VEC; ++tc)
        {
            rocke_value_t* idx_col = rocke_b_add(
                b,
                rocke_b_add(b, sweep_res.main_elems_per_row, rocke_b_const_i32(b, tc * BS)),
                tid);
            rocke_value_t* valid = rocke_b_cmp_lt(b, idx_col, g.seg_len);
            rocke_value_t* idx_safe = rocke_b_smin(b, idx_col, seg_last);
            rocke_value_t* rb = rocke_b_add(b, rocke_b_mul(b, row_n, HW), g.hw_lo);
            rocke_value_t* flat = rocke_b_add(b, rb, idx_safe);
            rocke_value_t* x_raw = rocke_b_load_scalar_as_f32(b, X, flat, spec->dtype);
            rocke_value_t* x_masked = bn_masked_shifted(b, valid, x_raw, shift);
            rocke_value_t* one_f = rocke_b_const_f32(b, 1.0);
            rocke_value_t* zero_f = rocke_b_const_f32(b, 0.0);
            rocke_value_t* valid_f = rocke_b_select(b, valid, one_f, zero_f);
            sp = rocke_b_fadd(b, sp, x_masked);
            sqp = rocke_b_fadd(b, sqp, rocke_b_fmul(b, x_masked, x_masked));
            tcp = rocke_b_fadd(b, tcp, valid_f);
        }
        new_vals[0] = sp;
        new_vals[1] = sqp;
        new_vals[2] = tcp;
        rocke_b_scf_yield(b, new_vals, 3);
    }
    rocke_b_region_leave(b);
    sum_p = outer_for.op->results[0];
    sumsq_p = outer_for.op->results[1];
    tail_count_p = outer_for.op->results[2];

    trip_count = rocke_b_div(b, g.seg_len, rocke_b_const_i32(b, BS * VEC));
    main_per_thread_total
        = rocke_b_mul(b, g.n_cnt, rocke_b_mul(b, trip_count, rocke_b_const_i32(b, VEC)));
    count_val = rocke_b_fadd(b, rocke_b_sitofp_f32(b, main_per_thread_total), tail_count_p);
    count_safe = rocke_b_fmax(b, count_val, rocke_b_const_f32(b, 1.0));
    mean_p = rocke_b_fdiv(b, sum_p, count_safe);
    m2_p = rocke_b_fsub(b, sumsq_p, rocke_b_fmul(b, mean_p, sum_p));

    bn_split_dyn_block_reduce(b, spec, mean_p, m2_p, count_val, lds, tid, &mean, &var);

    total_count = rocke_b_sitofp_f32(b, rocke_b_mul(b, g.n_cnt, g.seg_len));
    is_empty = rocke_b_fcmp(b, "oeq", total_count, rocke_b_const_f32(b, 0.0));
    /* the merge ran relative to the channel shift; the workspace holds the true mean */
    {
        rocke_value_t* zero_m = rocke_b_const_f32(b, 0.0);
        rocke_value_t* true_mean = rocke_b_fadd(b, mean, shift);
        mean_out = rocke_b_select(b, is_empty, zero_m, true_mean);
    }
    {
        rocke_value_t* zero_f = rocke_b_const_f32(b, 0.0);
        rocke_value_t* m2_tot = rocke_b_fmul(b, var, total_count);
        m2_out = rocke_b_select(b, is_empty, zero_f, m2_tot);
    }
    {
        rocke_if_t iff = rocke_b_scf_if(b, rocke_b_cmp_eq(b, tid, rocke_b_const_i32(b, 0)));
        rocke_b_region_enter(b, iff.then_region);
        {
            rocke_value_t* split_idx = rocke_b_add(b, rocke_b_mul(b, g.sn_id, p_sh), g.sh_id);
            rocke_value_t* splits = rocke_b_mul(b, p_sh, p_sn);
            rocke_value_t* cs = rocke_b_add(b, rocke_b_mul(b, channel, splits), split_idx);
            rocke_value_t* slot = rocke_b_mul(b, cs, rocke_b_const_i32(b, 3));
            rocke_b_global_store(b, Workspace, slot, mean_out, 1);
            rocke_b_global_store(
                b, Workspace, rocke_b_add(b, slot, rocke_b_const_i32(b, 1)), m2_out, 1);
            rocke_b_global_store(
                b, Workspace, rocke_b_add(b, slot, rocke_b_const_i32(b, 2)), total_count, 1);
        }
        rocke_b_region_leave(b);
    }

    if(!rocke_ir_builder_ok(b))
    {
        return NULL;
    }
    return b->kernel;
}

rocke_kernel_def_t*
    rocke_build_batchnorm2d_split_dyn_reduce_new(rocke_ir_builder_t* b,
                                                 const rocke_batchnorm2d_split_dyn_spec_t* spec)
{
    return ckc::guard_builder(b, [&]() -> rocke_kernel_def_t* {
        char name[256];
        if(b == NULL || spec == NULL)
        {
            return NULL;
        }
        if(rocke_batchnorm2d_split_dyn_kernel_name(spec, "reduce", name, sizeof name) != ROCKE_OK)
        {
            return NULL;
        }
        if(rocke_ir_builder_init(b, name) != ROCKE_OK)
        {
            return NULL;
        }
        return rocke_build_batchnorm2d_split_dyn_reduce(b, spec);
    });
}

rocke_kernel_def_t*
    rocke_build_batchnorm2d_split_dyn_apply(rocke_ir_builder_t* b,
                                            const rocke_batchnorm2d_split_dyn_spec_t* spec)
{
    const rocke_type_t* io_ty;
    const rocke_type_t* out_ty;
    const char* out_dt;
    int BS, VEC, tc;
    rocke_param_opts_t opts;
    rocke_value_t *X, *Workspace, *Gamma, *Beta, *Y;
    rocke_bn_stat_ptrs_t stat;
    rocke_value_t *p_n, *p_c, *p_h, *p_w, *eps, *momentum, *p_nch, *p_hwch, *p_sh, *p_sn;
    rocke_value_t *HW, *tid, *channel;
    rocke_value_t* lds[3];
    rocke_tensor_view_t x_view, y_view;
    rocke_stride_t row_stride[2];
    int shape2[2];
    int lengths2[2];
    rocke_value_t* origin[2];
    rocke_bn_split_geom_t g;
    rocke_value_t *splits, *has_slot, *slot_tid, *slot;
    rocke_value_t *mean_raw, *m2_raw, *count_raw, *mean_p, *m2_p, *count_p;
    rocke_value_t *mean = NULL, *var = NULL;
    rocke_value_t *owner, *inv_std, *gamma_v, *beta_v, *scale, *trip_count, *main_elems;
    char why[128];

    if(b == NULL || spec == NULL)
    {
        return NULL;
    }
    if(!rocke_batchnorm2d_is_valid_split_dyn_spec(spec, "gfx950", why, sizeof why))
    {
        (void)rocke_i_set_err(
            b, ROCKE_ERR_VALUE, "invalid batchnorm2d dynamic split spec: %s", why);
        return NULL;
    }
    io_ty = rocke_b_io_ir_type(b, spec->dtype);
    if(io_ty == NULL)
    {
        return NULL;
    }
    out_dt = rocke_bn_out_dtype(spec->dtype, spec->out_dtype);
    out_ty = rocke_b_io_ir_type(b, out_dt);
    if(out_ty == NULL)
    {
        return NULL;
    }
    BS = spec->block_size;
    VEC = spec->vec;

    rocke_attr_set_int(b, &b->kernel->attrs, "max_workgroup_size", BS);

    opts = bn_opts(true, false, 16);
    X = rocke_b_param(b, "X", rocke_ptr_type(b, io_ty, "global"), &opts);
    opts = bn_opts(true, false, 0);
    Workspace = rocke_b_param(b, "Workspace", rocke_ptr_type(b, rocke_f32(), "global"), &opts);
    rocke_bn_gamma_beta_params(b, &Gamma, &Beta);
    opts = bn_opts(false, true, 16);
    Y = rocke_b_param(b, "Y", rocke_ptr_type(b, out_ty, "global"), &opts);
    rocke_bn_stat_ptr_params(b, &stat);
    p_n = rocke_b_param(b, "N", rocke_i32(), NULL);
    p_c = rocke_b_param(b, "C", rocke_i32(), NULL);
    p_h = rocke_b_param(b, "H", rocke_i32(), NULL);
    p_w = rocke_b_param(b, "W", rocke_i32(), NULL);
    eps = rocke_b_param(b, "eps", rocke_f32(), NULL);
    momentum = rocke_b_param(b, "momentum", rocke_f32(), NULL);
    p_nch = rocke_b_param(b, "NChunk", rocke_i32(), NULL);
    p_hwch = rocke_b_param(b, "HwChunk", rocke_i32(), NULL);
    p_sh = rocke_b_param(b, "SplitHw", rocke_i32(), NULL);
    p_sn = rocke_b_param(b, "SplitN", rocke_i32(), NULL);

    HW = rocke_b_mul(b, p_h, p_w);
    tid = rocke_b_thread_id_x(b);
    channel = rocke_b_block_id_x(b);
    rocke_bn_split_dyn_geometry(b, p_n, p_nch, p_hwch, HW, &g);

    shape2[0] = 1;
    shape2[1] = 1;
    row_stride[0] = rocke_stride_value(HW);
    row_stride[1] = rocke_stride_imm(1);
    rocke_make_global_view(&x_view, X, shape2, 2, io_ty, row_stride);
    rocke_make_global_view(&y_view, Y, shape2, 2, out_ty, row_stride);
    bn_split_dyn_lds(b, BS, lds);

    /* Merge this channel's partials: thread t owns split slot t. */
    splits = rocke_b_mul(b, p_sh, p_sn);
    has_slot = rocke_b_cmp_lt(b, tid, splits);
    slot_tid = rocke_b_select(b, has_slot, tid, rocke_b_const_i32(b, 0));
    {
        rocke_value_t* cs = rocke_b_add(b, rocke_b_mul(b, channel, splits), slot_tid);
        slot = rocke_b_mul(b, cs, rocke_b_const_i32(b, 3));
    }
    mean_raw = rocke_b_global_load_f32(b, Workspace, slot, 4);
    m2_raw
        = rocke_b_global_load_f32(b, Workspace, rocke_b_add(b, slot, rocke_b_const_i32(b, 1)), 4);
    count_raw
        = rocke_b_global_load_f32(b, Workspace, rocke_b_add(b, slot, rocke_b_const_i32(b, 2)), 4);
    mean_p = rocke_b_select(b, has_slot, mean_raw, rocke_b_const_f32(b, 0.0));
    m2_p = rocke_b_select(b, has_slot, m2_raw, rocke_b_const_f32(b, 0.0));
    count_p = rocke_b_select(b, has_slot, count_raw, rocke_b_const_f32(b, 0.0));
    bn_split_dyn_block_reduce(b, spec, mean_p, m2_p, count_p, lds, tid, &mean, &var);

    {
        rocke_value_t* sh0 = rocke_b_cmp_eq(b, g.sh_id, rocke_b_const_i32(b, 0));
        rocke_value_t* sn0 = rocke_b_cmp_eq(b, g.sn_id, rocke_b_const_i32(b, 0));
        rocke_value_t* t0;
        owner = rocke_b_land(b, sh0, sn0);
        t0 = rocke_b_cmp_eq(b, tid, rocke_b_const_i32(b, 0));
        owner = rocke_b_land(b, owner, t0);
    }
    {
        rocke_if_t iff = rocke_b_scf_if(b, owner);
        rocke_b_region_enter(b, iff.then_region);
        {
            rocke_value_t* m_total = rocke_b_sitofp_f32(b, rocke_b_mul(b, p_n, HW));
            rocke_bn_emit_stat_outputs(b, &stat, channel, mean, var, m_total, eps, momentum);
        }
        rocke_b_region_leave(b);
    }

    inv_std = rocke_bn_inv_std(b, NULL, var, eps);
    gamma_v = rocke_b_global_load_f32(b, Gamma, channel, 4);
    beta_v = rocke_b_global_load_f32(b, Beta, channel, 4);
    scale = rocke_b_fmul(b, inv_std, gamma_v);

    trip_count = rocke_b_div(b, g.seg_len, rocke_b_const_i32(b, BS * VEC));
    main_elems = rocke_b_mul(b, trip_count, rocke_b_const_i32(b, BS * VEC));

    {
        /* A null Y (statistics-only launch) skips the write loop. */
        rocke_value_t* n_end = rocke_b_select(b, rocke_bn_ptr_nonnull(b, Y), g.n_hi, g.n_lo);
        rocke_for_t outer_for = rocke_b_scf_for(b, g.n_lo, n_end, rocke_b_const_i32(b, 1), "n1");
        rocke_b_region_enter(b, outer_for.body);
        {
            rocke_value_t* n_iv = outer_for.iv;
            rocke_value_t* row_n = rocke_b_add(b, rocke_b_mul(b, n_iv, p_c), channel);
            rocke_tile_window_t x_tile_n, y_tile_n;
            bn_dyn_pass2_ctx_t p2;

            lengths2[0] = 1;
            lengths2[1] = 1;
            origin[0] = row_n;
            origin[1] = g.hw_lo;
            rocke_make_tile_window(&x_tile_n, &x_view, lengths2, origin, 2);
            rocke_make_tile_window(&y_tile_n, &y_view, lengths2, origin, 2);

            p2.mean = mean;
            p2.scale = scale;
            p2.beta_v = beta_v;
            p2.x_tile = &x_tile_n;
            rocke_pass2_row_chunks_dynamic(b,
                                           &y_tile_n,
                                           tid,
                                           BS,
                                           VEC,
                                           main_elems,
                                           trip_count,
                                           NULL,
                                           bn_dyn_pass2_body,
                                           &p2,
                                           "hw1");
            for(tc = 0; tc < VEC; ++tc)
            {
                rocke_value_t* idx_col = rocke_b_add(
                    b, rocke_b_add(b, main_elems, rocke_b_const_i32(b, tc * BS)), tid);
                rocke_if_t iff = rocke_b_scf_if(b, rocke_b_cmp_lt(b, idx_col, g.seg_len));
                rocke_b_region_enter(b, iff.then_region);
                {
                    rocke_value_t* rb = rocke_b_add(b, rocke_b_mul(b, row_n, HW), g.hw_lo);
                    rocke_value_t* flat = rocke_b_add(b, rb, idx_col);
                    rocke_value_t* x_raw = rocke_b_load_scalar_as_f32(b, X, flat, spec->dtype);
                    rocke_value_t* y_val = rocke_b_fadd(
                        b, rocke_b_fmul(b, rocke_b_fsub(b, x_raw, mean), scale), beta_v);
                    rocke_b_store_scalar_from_f32(b, Y, flat, y_val, out_dt);
                }
                rocke_b_region_leave(b);
            }
        }
        rocke_b_region_leave(b);
    }

    if(!rocke_ir_builder_ok(b))
    {
        return NULL;
    }
    return b->kernel;
}

rocke_kernel_def_t*
    rocke_build_batchnorm2d_split_dyn_apply_new(rocke_ir_builder_t* b,
                                                const rocke_batchnorm2d_split_dyn_spec_t* spec)
{
    return ckc::guard_builder(b, [&]() -> rocke_kernel_def_t* {
        char name[256];
        if(b == NULL || spec == NULL)
        {
            return NULL;
        }
        if(rocke_batchnorm2d_split_dyn_kernel_name(spec, "apply", name, sizeof name) != ROCKE_OK)
        {
            return NULL;
        }
        if(rocke_ir_builder_init(b, name) != ROCKE_OK)
        {
            return NULL;
        }
        return rocke_build_batchnorm2d_split_dyn_apply(b, spec);
    });
}
