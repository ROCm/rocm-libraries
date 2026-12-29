// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
/*
 * instance_conv_direct_grouped_spec_and_validate.c -- C99 port of the SPEC +
 * VALIDITY + SIGNATURE surface of
 * rocke/instances/common/conv_direct_grouped.py.
 *
 * This translation unit owns the "host-side, IR-free" value/property layer that
 * both kernels (16c / 4c) share. NONE of it calls the IR builder (rocke_b_*):
 *
 *   Python (conv_direct_grouped.py)            C99 (this file)
 *   --------------------------------------     ----------------------------------
 *   DirectConvProblem defaults                 rocke_direct_conv_problem_default()
 *     .total_c / .total_k / .flops             rocke_direct_conv_problem_total_c/...
 *     .Ho / .Wo                                rocke_direct_conv_problem_Ho / _Wo
 *     .short()                                 rocke_direct_conv_problem_short()
 *   DirectConv16cSpec defaults                 rocke_direct_conv_16c_spec_default()
 *     .threads_per_block / .n_acc_slots        rocke_direct_conv_16c_*
 *     .kernel_name() / .validate()             rocke_direct_conv_16c_kernel_name / _validate
 *   DirectConv4cSpec defaults                  rocke_direct_conv_4c_spec_default()
 *     .threads_per_block                       rocke_direct_conv_4c_threads_per_block
 *     .kernel_name() / .validate()             rocke_direct_conv_4c_kernel_name / _validate
 *   is_valid_spec_16c(spec, arch)              rocke_direct_conv_16c_is_valid_spec()
 *   is_valid_spec_4c(spec, arch)               rocke_direct_conv_4c_is_valid_spec()
 *
 * The reason strings + the kernel name are formatted byte-identically to Python
 * (kernel_name_join, the ValueError messages) so a sweep driver sees the same
 * accept/reject and the same kernel identifier. The IR-emitting builders + their
 * phase closures live in the sibling TUs that bind to
 * rocke/instance_conv_direct_grouped_internal.h.
 */

#include "rocke/instance_conv_direct_grouped.h"

#include <stdio.h>
#include <string.h>

#include "rocke/arena.h"
#include "rocke/helper_rocke.core.arch.h" /* rocke_archtarget_from_gfx, has_shape */
#include "rocke/helper_rocke.helpers.fuse.h" /* rocke_fuse_dtype_to_ir_str          */
#include "rocke/helper_rocke.helpers.spec.h" /* rocke_kernel_name_join, sig entry   */
#include "rocke/instance_conv_direct_grouped_dw_dgrad.h" /* tiled dgrad padding */
#include "rocke/instance_conv_direct_grouped_internal.h" /* ROCKE_DCONV4C_* bounds */

/* ===================================================================== *
 *  DirectConvProblem
 * ===================================================================== */

rocke_direct_conv_problem_t rocke_direct_conv_problem_default(void)
{
    rocke_direct_conv_problem_t p;
    memset(&p, 0, sizeof(p));
    /* Required dims (N,H,W,groups,cpg,kpg) have no Python default -> 0.    */
    p.N = 0;
    p.H = 0;
    p.W = 0;
    p.groups = 0;
    p.cpg = 0;
    p.kpg = 0;
    /* Dataclass defaults. */
    p.KH = 3;
    p.KW = 3;
    p.PAD = 1;
    p.stride = 1;
    p.dtype = "fp16";
    p.dil_h = 1;
    p.dil_w = 1;
    p.pad_w = -1;
    return p;
}

const char* rocke_direct_conv_problem_dtype(const rocke_direct_conv_problem_t* p)
{
    return p->dtype != NULL ? p->dtype : "fp16";
}

bool rocke_direct_conv_problem_is_bf16(const rocke_direct_conv_problem_t* p)
{
    return strcmp(rocke_direct_conv_problem_dtype(p), "bf16") == 0;
}

long long rocke_direct_conv_problem_total_c(const rocke_direct_conv_problem_t* p)
{
    return (long long)p->groups * p->cpg;
}

long long rocke_direct_conv_problem_total_k(const rocke_direct_conv_problem_t* p)
{
    return (long long)p->groups * p->kpg;
}

long long rocke_direct_conv_problem_Ho(const rocke_direct_conv_problem_t* p)
{
    return rocke_floor_div((long long)p->H + 2LL * p->PAD - (long long)(p->KH - 1) * p->dil_h - 1,
                           p->stride)
           + 1;
}

long long rocke_direct_conv_problem_Wo(const rocke_direct_conv_problem_t* p)
{
    return rocke_floor_div((long long)p->W + 2LL * rocke_direct_conv_problem_pad_w(p)
                               - (long long)(p->KW - 1) * p->dil_w - 1,
                           p->stride)
           + 1;
}

long long rocke_direct_conv_problem_flops(const rocke_direct_conv_problem_t* p)
{
    /* 2 * N * H * W * groups * kpg * KH * KW * cpg, accumulated in int64. */
    long long f = 2;
    f *= (long long)p->N;
    f *= (long long)p->H;
    f *= (long long)p->W;
    f *= (long long)p->groups;
    f *= (long long)p->kpg;
    f *= (long long)p->KH;
    f *= (long long)p->KW;
    f *= (long long)p->cpg;
    return f;
}

rocke_status_t
    rocke_direct_conv_problem_short(const rocke_direct_conv_problem_t* p, char* out, size_t out_cap)
{
    int n;
    if(p == NULL || out == NULL || out_cap == 0)
    {
        return ROCKE_ERR_VALUE;
    }
    /* f"N{N}H{H}W{W}_g{groups}_c{cpg}k{kpg}" */
    n = snprintf(out, out_cap, "N%dH%dW%d_g%d_c%dk%d", p->N, p->H, p->W, p->groups, p->cpg, p->kpg);
    if(n < 0 || (size_t)n >= out_cap)
    {
        return ROCKE_ERR_VALUE;
    }
    return ROCKE_OK;
}

/* ===================================================================== *
 *  DirectConv16cSpec
 * ===================================================================== */

rocke_direct_conv_16c_spec_t rocke_direct_conv_16c_spec_default(void)
{
    rocke_direct_conv_16c_spec_t s;
    memset(&s, 0, sizeof(s));
    s.problem = rocke_direct_conv_problem_default();
    s.name = "direct_conv_16c";
    s.block_q = 16;
    s.block_groups = 8;
    s.wave_size = 64;
    s.double_buffer = true;
    s.fold_k32 = true;
    return s;
}

int rocke_direct_conv_16c_threads_per_block(const rocke_direct_conv_16c_spec_t* spec)
{
    /* block_groups * wave_size */
    return spec->block_groups * spec->wave_size;
}

int rocke_direct_conv_16c_n_acc_slots(const rocke_direct_conv_16c_spec_t* spec)
{
    /* problem.KH */
    return spec->problem.KH;
}

rocke_status_t rocke_direct_conv_16c_kernel_name(const rocke_direct_conv_16c_spec_t* spec,
                                                 char* out,
                                                 size_t out_cap)
{
    char short_buf[128];
    char bq_buf[32];
    char bg_buf[32];
    const char* db_part;
    const char* parts[4];
    const char* flag_names[4];
    int flag_on[4];
    rocke_status_t st;
    const char* dtype;

    if(spec == NULL || out == NULL)
    {
        return ROCKE_ERR_VALUE;
    }

    /* p.short() */
    st = rocke_direct_conv_problem_short(&spec->problem, short_buf, sizeof(short_buf));
    if(st != ROCKE_OK)
    {
        return st;
    }
    snprintf(bq_buf, sizeof(bq_buf), "bq%d", spec->block_q);
    snprintf(bg_buf, sizeof(bg_buf), "bg%d", spec->block_groups);
    db_part = spec->double_buffer ? "db" : "sb";

    /* kernel_name_join(name, short, "bq..", "bg..", "db"/"sb",
     *                  flags={"k32": fold_k32, "bf16": dtype=="bf16"}) */
    parts[0] = short_buf;
    parts[1] = bq_buf;
    parts[2] = bg_buf;
    parts[3] = db_part;

    dtype = spec->problem.dtype ? spec->problem.dtype : "fp16";
    flag_names[0] = "k32";
    flag_on[0] = spec->fold_k32 ? 1 : 0;
    flag_names[1] = "bf16";
    flag_on[1] = (strcmp(dtype, "bf16") == 0) ? 1 : 0;
    /* **_mfma_dtype_flags(p.dtype) */
    flag_names[2] = "f32";
    flag_names[3] = "tf32";
    rocke_dconv_mfma_dtype_flags(dtype, &flag_on[2], &flag_on[3]);

    return rocke_kernel_name_join(spec->name, parts, 4, flag_names, flag_on, 4, out, out_cap, NULL);
}

/* Why a forward direct-conv kernel cannot compute `p`; false when it can.
 *
 * Mirrors conv_direct_grouped.forward_padding_reason. Every forward
 * direct-conv kernel streams input rows and flushes output row y - (KH-1)
 * while it is below H -- it indexes output rows by input rows. That is only
 * right under "same" padding PAD == (KH-1)/2 with an odd filter; any other
 * padding makes the kernel write wrong rows (including the next image's)
 * rather than fail, so it is refused before a binary is built. */
/* channel_totals_reason(p): declared in rocke/instance_conv_direct_grouped.h. */
bool rocke_direct_channel_totals_reason(const rocke_direct_conv_problem_t* p,
                                        char* why,
                                        size_t why_cap)
{
    const long long total_c = rocke_direct_conv_problem_total_c(p);
    const long long total_k = rocke_direct_conv_problem_total_k(p);
    if(total_c <= INT32_MAX && total_k <= INT32_MAX)
        return false;
    rocke_spec_set_reasonf(why,
                           why_cap,
                           "groups * cpg = %lld and groups * kpg = %lld must fit in i32",
                           total_c,
                           total_k);
    return true;
}

/* problem_dims_reason(p): declared in rocke/instance_conv_direct_grouped.h;
 * the extents in Python's PROBLEM_DIMS order. */
bool rocke_direct_problem_dims_reason(const rocke_direct_conv_problem_t* p,
                                      char* why,
                                      size_t why_cap)
{
    const struct
    {
        const char* name;
        int value;
    } dims[] = {{"N", p->N},
                {"H", p->H},
                {"W", p->W},
                {"groups", p->groups},
                {"cpg", p->cpg},
                {"kpg", p->kpg},
                {"KH", p->KH},
                {"KW", p->KW}};
    for(const auto& d : dims)
    {
        if(d.value < 1)
        {
            rocke_spec_set_reasonf(why, why_cap, "%s must be >= 1 (got %d)", d.name, d.value);
            return true;
        }
    }
    return false;
}

/* direct_lds_dma_mfma_caps_reason: declared in rocke/instance_conv_direct_grouped.h. */
bool rocke_direct_lds_dma_mfma_caps_reason(const rocke_arch_target_t* target,
                                           const char* arch,
                                           const char* family,
                                           int wave_size,
                                           bool needs_ds_read_tr,
                                           bool bf16,
                                           char* why,
                                           size_t why_cap)
{
    if(target->wave_size != 64 || wave_size != 64)
    {
        rocke_spec_set_reasonf(why, why_cap, "%s is a wave64 MFMA kernel", family);
        return true;
    }
    if(needs_ds_read_tr && !target->memory.has_ds_read_tr)
    {
        rocke_spec_set_reasonf(
            why, why_cap, "%s needs ds_read_b64_tr_b16 (absent on %s)", family, arch);
        return true;
    }
    if(rocke_archtarget_async_lds_max_dwords(target) < 4)
    {
        rocke_spec_set_reasonf(
            why, why_cap, "%s needs the 16-byte LDS DMA (absent on %s)", family, arch);
        return true;
    }
    const char* ab = bf16 ? "bf16" : "f16";
    if(!rocke_mma_catalog_has_shape(
           rocke_archtarget_mma(target), "mma", ab, ab, "fp32", 16, 16, 32))
    {
        rocke_spec_set_reasonf(why, why_cap, "missing mfma_f32_16x16x32_%s on %s", ab, arch);
        return true;
    }
    return false;
}

/* dilation_reason(p): declared in rocke/instance_conv_direct_grouped.h. */
bool rocke_direct_dilation_reason(const rocke_direct_conv_problem_t* p, char* why, size_t why_cap)
{
    if(p->dil_h != 1 || p->dil_w != 1)
    {
        if(why == NULL || why_cap == 0)
            return true;
        snprintf(why,
                 why_cap,
                 "this direct conv kernel has no dilation (got %dx%d)",
                 p->dil_h,
                 p->dil_w);
        return true;
    }
    return false;
}

static bool rocke_direct_forward_padding_reason(const rocke_direct_conv_problem_t* p,
                                                char* why,
                                                size_t why_cap)
{
    if(rocke_direct_dilation_reason(p, why, why_cap))
        return true;
    if(p->KH % 2 == 0 || p->KW % 2 == 0)
    {
        snprintf(
            why, why_cap, "forward direct conv needs odd filter extents (got %dx%d)", p->KH, p->KW);
        return true;
    }
    if(p->PAD != (p->KH - 1) / 2)
    {
        snprintf(why,
                 why_cap,
                 "forward direct conv needs 'same' padding PAD == (KH-1)/2 = %d (got PAD=%d); "
                 "the row stream indexes output rows by input rows",
                 (p->KH - 1) / 2,
                 p->PAD);
        return true;
    }
    return false;
}

/* The dtype message shared by the MFMA validators (Python's
 * "expected 'fp16', 'bf16', 'fp32' or 'tf32'"). */
#define ROCKE_DCONV_STORAGE_DTYPES "'fp16', 'bf16', 'fp32' or 'tf32'"

/* _fixed_cpg_f32_reason: fp32-storage legality of a fixed-cpg (8c / 16c / 32c)
 * spec -- the MMA has to be issuable, and the input row ring has to fit LDS at
 * 4 bytes an element (PASSES * threads 4-element slots, twice when double
 * buffered). True (and `why`) when illegal. */
static bool dconv_fixed_cpg_f32_reason(const rocke_direct_conv_problem_t* p,
                                       int block_q,
                                       int block_groups,
                                       int threads,
                                       bool double_buffer,
                                       const char* arch,
                                       int m,
                                       int frag,
                                       char* why,
                                       size_t why_cap)
{
    if(rocke_dconv_f32_mma_reason(arch, p->dtype, m, frag, why, why_cap))
        return true;
    const long lds_w = (long)(block_q - 1) * p->stride + p->KW;
    const long num_vec4 = lds_w * block_groups * p->cpg / 4;
    const long passes = (num_vec4 + threads - 1) / threads;
    const long lds_bytes
        = passes * threads * 4 * rocke_dconv_elem_bytes(p->dtype) * (double_buffer ? 2 : 1);
    const rocke_archtarget_t* target = rocke_archtarget_from_gfx(arch);
    if(!rocke_archtarget_fits_lds(target, lds_bytes))
    {
        if(why != NULL && why_cap > 0)
            snprintf(why,
                     why_cap,
                     "fp32 input row ring needs %ld bytes of LDS, over the %d on %s; lower "
                     "block_q or block_groups",
                     lds_bytes,
                     target->lds_capacity_bytes,
                     arch);
        return true;
    }
    return false;
}

rocke_status_t rocke_direct_conv_16c_validate(const rocke_direct_conv_16c_spec_t* spec,
                                              char* reason,
                                              size_t reason_cap)
{
    const rocke_direct_conv_problem_t* p;
    if(spec == NULL)
    {
        return ROCKE_ERR_VALUE;
    }
    p = &spec->problem;
    /* if p.dtype not in ("fp16", "bf16"): raise ValueError(...) */
    {
        const char* dt = p->dtype ? p->dtype : "fp16";
        if(rocke_dconv_storage_dtype(dt) == NULL)
        {
            if(reason != NULL && reason_cap > 0)
            {
                snprintf(reason, reason_cap, "DirectConv16cSpec: unsupported dtype '%s'", dt);
            }
            return ROCKE_ERR_VALUE;
        }
    }
    /* if p.cpg != 16 or p.kpg != 16: raise ValueError(...) */
    if(p->cpg != 16 || p->kpg != 16)
    {
        if(reason != NULL && reason_cap > 0)
        {
            snprintf(reason,
                     reason_cap,
                     "DirectConv16cSpec expects cpg=kpg=16 (got %d, %d)",
                     p->cpg,
                     p->kpg);
        }
        return ROCKE_ERR_VALUE;
    }
    /* if p.groups % self.block_groups != 0: raise ValueError(...) */
    if(spec->block_groups == 0 || (p->groups % spec->block_groups) != 0)
    {
        if(reason != NULL && reason_cap > 0)
        {
            snprintf(reason,
                     reason_cap,
                     "groups %d not divisible by block_groups %d",
                     p->groups,
                     spec->block_groups);
        }
        return ROCKE_ERR_VALUE;
    }
    return ROCKE_OK;
}

bool rocke_direct_conv_16c_is_valid_spec(const rocke_direct_conv_16c_spec_t* spec,
                                         const char* arch,
                                         char* reason,
                                         size_t reason_cap)
{
    const rocke_archtarget_t* target;
    const rocke_arch_mma_catalog_t* mma;
    const rocke_direct_conv_problem_t* p;

    if(spec == NULL)
    {
        ROCKE_SPEC_FAIL(reason, reason_cap, "spec is NULL");
    }
    if(arch == NULL)
    {
        arch = "gfx950";
    }
    if(rocke_direct_channel_totals_reason(&spec->problem, reason, reason_cap))
        return false;

    /* try: target = ArchTarget.from_gfx(arch) except KeyError as e: return False, str(e) */
    target = rocke_archtarget_from_gfx(arch);
    if(target == NULL)
    {
        /* Full Python str(KeyError) text, reproduced verbatim. */
        rocke_set_unknown_arch_reason(reason, reason_cap, arch);
        return false;
    }

    p = &spec->problem;
    {
        const char* dt = p->dtype ? p->dtype : "fp16";
        if(rocke_dconv_storage_dtype(dt) == NULL)
        {
            ROCKE_SPEC_FAIL(reason,
                            reason_cap,
                            "unsupported dtype '%s'; expected " ROCKE_DCONV_STORAGE_DTYPES,
                            dt);
        }
    }
    {
        char why_[256];
        if(rocke_direct_forward_padding_reason(p, why_, sizeof why_))
        {
            if(reason != NULL && reason_cap > 0)
                snprintf(reason, reason_cap, "%s", why_);
            return false;
        }
    }
    /* the fold_k32 16c kernel folds taps s=0/1 into one MFMA atom and handles s=2 as
     * a separate residual, so the filter has to be exactly three wide. */
    if(spec->fold_k32 && p->KW != 3)
    {
        if(reason != NULL && reason_cap > 0)
            snprintf(reason,
                     reason_cap,
                     "the fold_k32 16c kernel is built for a 3-wide filter (got KW=%d)",
                     p->KW);
        return false;
    }
    if(p->stride != 1)
    {
        ROCKE_SPEC_FAIL(reason, reason_cap, "stride > 1 is not supported (got %d)", p->stride);
    }
    /* if p.cpg != 16 or p.kpg != 16: return False, ... */
    if(p->cpg != 16 || p->kpg != 16)
    {
        ROCKE_SPEC_FAIL(reason,
                        reason_cap,
                        "DirectConv16cSpec expects cpg=kpg=16 (got %d, %d)",
                        p->cpg,
                        p->kpg);
    }
    /* if p.groups % spec.block_groups != 0: return False, ... */
    if(spec->block_groups == 0 || (p->groups % spec->block_groups) != 0)
    {
        ROCKE_SPEC_FAIL(reason,
                        reason_cap,
                        "groups %d not divisible by block_groups %d",
                        p->groups,
                        spec->block_groups);
    }

    if(rocke_dconv_is_f32_storage(p->dtype))
    {
        if(dconv_fixed_cpg_f32_reason(p,
                                      spec->block_q,
                                      spec->block_groups,
                                      rocke_direct_conv_16c_threads_per_block(spec),
                                      spec->double_buffer,
                                      arch,
                                      16,
                                      spec->fold_k32 ? 8 : 4,
                                      reason,
                                      reason_cap))
            return false;
        rocke_spec_set_reason(reason, reason_cap, "ok");
        return true;
    }

    mma = rocke_archtarget_mma(target);
    {
        /* ab_dtype: "f16" or "bf16" based on problem.dtype */
        const char* ab = (p->dtype && strcmp(p->dtype, "bf16") == 0) ? "bf16" : "f16";
        /* if not target.mma.has_shape(ab,ab,fp32, 16,16,16): return False, ... */
        if(!rocke_mma_catalog_has_shape(mma, "mma", ab, ab, "fp32", 16, 16, 16))
        {
            ROCKE_SPEC_FAIL(reason, reason_cap, "missing 16x16x16 %s MFMA atom on %s", ab, arch);
        }
        /* if spec.fold_k32 and not target.mma.has_shape(ab,ab,fp32, 16,16,32): ... */
        if(spec->fold_k32 && !rocke_mma_catalog_has_shape(mma, "mma", ab, ab, "fp32", 16, 16, 32))
        {
            ROCKE_SPEC_FAIL(reason,
                            reason_cap,
                            "fold_k32=True needs the 16x16x32 %s MFMA atom, absent on %s; use "
                            "fold_k32=False for a %s-capable kernel",
                            ab,
                            arch,
                            arch);
        }
    }

    if(reason != NULL && reason_cap > 0)
    {
        snprintf(reason, reason_cap, "ok");
    }
    return true;
}

/* ===================================================================== *
 *  DirectConv4cSpec
 * ===================================================================== */

rocke_direct_conv_4c_spec_t rocke_direct_conv_4c_spec_default(void)
{
    rocke_direct_conv_4c_spec_t s;
    memset(&s, 0, sizeof(s));
    s.problem = rocke_direct_conv_problem_default();
    s.name = "direct_conv_4c";
    s.block_q = 4;
    s.block_groups = 16;
    s.wave_size = 64;
    s.dgrad_fused_weights = false;
    s.dgrad_weights_lds = false;
    s.stage_rows = false;
    s.waves_q = 1;
    return s;
}

int rocke_direct_conv_4c_threads_per_block(const rocke_direct_conv_4c_spec_t* spec)
{
    /* (block_groups // 16) * waves_q * wave_size */
    return (spec->block_groups / 16) * spec->waves_q * spec->wave_size;
}

/* Python _staged_4c_geometry. */
void rocke_dconv4c_staged_geometry(const rocke_direct_conv_4c_spec_t* spec,
                                   rocke_dconv4c_staged_geo_t* geo)
{
    const rocke_direct_conv_problem_t* p = &spec->problem;
    const int threads = rocke_direct_conv_4c_threads_per_block(spec);
    const int wl_vecs = spec->block_groups * p->cpg * p->KH * p->KW * p->kpg / 8;
    const int wl_elems = ((wl_vecs + threads - 1) / threads) * threads * 8;

    geo->bc = spec->block_groups * p->cpg;
    geo->lds_w = spec->block_q + p->KW - 1;
    geo->vpc = geo->bc / 8;
    geo->row_stride = geo->bc + 32;
    geo->nchunk = geo->lds_w * geo->vpc;
    geo->passes = (geo->nchunk + threads - 1) / threads;
    geo->row_elems = ((geo->passes * threads + geo->vpc - 1) / geo->vpc) * geo->row_stride;
    geo->lds_bytes = (2 * geo->row_elems + wl_elems) * 2;
}

/* Python _stage_rows_reject_reason: true + reason when illegal. */
bool rocke_dconv4c_stage_rows_reject(const rocke_direct_conv_4c_spec_t* spec,
                                     char* reason,
                                     size_t reason_cap)
{
    const rocke_direct_conv_problem_t* p = &spec->problem;
    char buf[ROCKE_ERR_MSG_CAP];
    bool bad = true;

    buf[0] = '\0';
    if(spec->waves_q < 1)
    {
        snprintf(buf, sizeof buf, "waves_q must be >= 1 (got %d)", spec->waves_q);
    }
    else if(!spec->stage_rows)
    {
        if(spec->waves_q != 1)
            snprintf(
                buf, sizeof buf, "waves_q > 1 needs stage_rows (got waves_q=%d)", spec->waves_q);
        else
            bad = false;
    }
    else if(!(spec->dgrad_fused_weights && spec->dgrad_weights_lds))
    {
        snprintf(buf, sizeof buf, "stage_rows needs dgrad_fused_weights and dgrad_weights_lds");
    }
    else if(spec->block_q != 4 * spec->waves_q)
    {
        snprintf(buf,
                 sizeof buf,
                 "stage_rows needs block_q == 4*waves_q (got block_q=%d, waves_q=%d)",
                 spec->block_q,
                 spec->waves_q);
    }
    else if(p->stride != 1 || p->KH != 2 * p->PAD + 1 || p->KW != 2 * p->PAD + 1)
    {
        snprintf(buf,
                 sizeof buf,
                 "stage_rows needs stride 1 and 'same' padding (Ho == H, Wo == W: "
                 "KH == KW == 2*PAD+1; got stride=%d, KH=%d, KW=%d, PAD=%d)",
                 p->stride,
                 p->KH,
                 p->KW,
                 p->PAD);
    }
    else if(rocke_direct_conv_4c_threads_per_block(spec) > ROCKE_DCONV4C_MAX_THREADS)
    {
        snprintf(buf,
                 sizeof buf,
                 "stage_rows needs threads_per_block <= %d (got %d)",
                 ROCKE_DCONV4C_MAX_THREADS,
                 rocke_direct_conv_4c_threads_per_block(spec));
    }
    else
    {
        bad = false;
    }
    if(bad && reason != NULL && reason_cap > 0)
    {
        snprintf(reason, reason_cap, "%s", buf);
    }
    return bad;
}

rocke_status_t rocke_direct_conv_4c_kernel_name(const rocke_direct_conv_4c_spec_t* spec,
                                                char* out,
                                                size_t out_cap)
{
    char short_buf[128];
    char bq_buf[32];
    char bg_buf[32];
    const char* parts[3];
    rocke_status_t st;

    if(spec == NULL || out == NULL)
    {
        return ROCKE_ERR_VALUE;
    }

    /* p.short() */
    st = rocke_direct_conv_problem_short(&spec->problem, short_buf, sizeof(short_buf));
    if(st != ROCKE_OK)
    {
        return st;
    }
    snprintf(bq_buf, sizeof(bq_buf), "bq%d", spec->block_q);
    snprintf(bg_buf, sizeof(bg_buf), "bg%d", spec->block_groups);

    /* kernel_name_join(name, short, "bq..", "bg..",
     *                  flags={"bf16", "fw", "fwl", f"sr{waves_q}"}) */
    parts[0] = short_buf;
    parts[1] = bq_buf;
    parts[2] = bg_buf;
    {
        const char* dt4c = spec->problem.dtype ? spec->problem.dtype : "fp16";
        const char* flag_names4c[4];
        int flag_on4c[4];
        char sr_buf[32];
        snprintf(sr_buf, sizeof(sr_buf), "sr%d", spec->waves_q);
        flag_names4c[0] = "bf16";
        flag_names4c[1] = "fw";
        flag_names4c[2] = "fwl";
        flag_names4c[3] = sr_buf;
        flag_on4c[0] = (strcmp(dt4c, "bf16") == 0) ? 1 : 0;
        flag_on4c[1] = (spec->dgrad_fused_weights && !spec->dgrad_weights_lds) ? 1 : 0;
        flag_on4c[2] = (spec->dgrad_fused_weights && spec->dgrad_weights_lds) ? 1 : 0;
        flag_on4c[3] = spec->stage_rows ? 1 : 0;
        return rocke_kernel_name_join(
            spec->name, parts, 3, flag_names4c, flag_on4c, 4, out, out_cap, NULL);
    }
}

/* _DIRECT_4C_F32_WHY: no 4x4 TF32 / fp32 atom exists, so fp32-storage
 * requests belong to the generic DirectConvSpec (cpg=4 as a partial K-atom). */
static void dconv_4c_f32_why(const char* dtype, char* reason, size_t reason_cap)
{
    if(reason != NULL && reason_cap > 0)
        snprintf(reason,
                 reason_cap,
                 "direct_conv_4c: no 4x4 TF32/fp32 MFMA atom exists (dtype '%s'); use the "
                 "generic DirectConvSpec, which runs cpg=4 as a partial 16x16 K-atom",
                 dtype);
}

rocke_status_t rocke_direct_conv_4c_validate(const rocke_direct_conv_4c_spec_t* spec,
                                             char* reason,
                                             size_t reason_cap)
{
    const rocke_direct_conv_problem_t* p;
    if(spec == NULL)
    {
        return ROCKE_ERR_VALUE;
    }
    p = &spec->problem;
    /* if p.dtype in ("fp32", "tf32"): raise ValueError(_DIRECT_4C_F32_WHY) */
    if(rocke_dconv_is_f32_storage(p->dtype))
    {
        dconv_4c_f32_why(p->dtype, reason, reason_cap);
        return ROCKE_ERR_VALUE;
    }
    /* if p.dtype not in ("fp16", "bf16"): raise ValueError(...) */
    {
        const char* dt = p->dtype ? p->dtype : "fp16";
        if(strcmp(dt, "fp16") != 0 && strcmp(dt, "bf16") != 0)
        {
            if(reason != NULL && reason_cap > 0)
            {
                snprintf(reason, reason_cap, "DirectConv4cSpec: unsupported dtype '%s'", dt);
            }
            return ROCKE_ERR_VALUE;
        }
    }
    /* if p.cpg != 4 or p.kpg != 4: raise ValueError(...) */
    if(p->cpg != 4 || p->kpg != 4)
    {
        if(reason != NULL && reason_cap > 0)
        {
            snprintf(reason,
                     reason_cap,
                     "DirectConv4cSpec expects cpg=kpg=4 (got %d, %d)",
                     p->cpg,
                     p->kpg);
        }
        return ROCKE_ERR_VALUE;
    }
    /* if self.block_groups % 16 != 0: raise ValueError("...") */
    if((spec->block_groups % 16) != 0)
    {
        if(reason != NULL && reason_cap > 0)
        {
            snprintf(reason, reason_cap, "DirectConv4cSpec block_groups must be a multiple of 16");
        }
        return ROCKE_ERR_VALUE;
    }
    /* if self.block_q % 4 != 0: raise ValueError("...") */
    if((spec->block_q % 4) != 0)
    {
        if(reason != NULL && reason_cap > 0)
        {
            snprintf(reason, reason_cap, "DirectConv4cSpec block_q must be a multiple of 4");
        }
        return ROCKE_ERR_VALUE;
    }
    /* if p.groups % self.block_groups != 0: raise ValueError(...) */
    if(spec->block_groups == 0 || (p->groups % spec->block_groups) != 0)
    {
        if(reason != NULL && reason_cap > 0)
        {
            snprintf(reason,
                     reason_cap,
                     "groups %d not divisible by block_groups %d",
                     p->groups,
                     spec->block_groups);
        }
        return ROCKE_ERR_VALUE;
    }
    /* if self.dgrad_weights_lds and not self.dgrad_fused_weights: raise */
    if(spec->dgrad_weights_lds && !spec->dgrad_fused_weights)
    {
        if(reason != NULL && reason_cap > 0)
        {
            snprintf(reason,
                     reason_cap,
                     "DirectConv4cSpec dgrad_weights_lds requires dgrad_fused_weights");
        }
        return ROCKE_ERR_VALUE;
    }
    /* why = _stage_rows_reject_reason(self); raise ValueError(f"DirectConv4cSpec {why}") */
    {
        char why[ROCKE_ERR_MSG_CAP];
        if(rocke_dconv4c_stage_rows_reject(spec, why, sizeof why))
        {
            if(reason != NULL && reason_cap > 0)
            {
                snprintf(reason, reason_cap, "DirectConv4cSpec %s", why);
            }
            return ROCKE_ERR_VALUE;
        }
    }
    return ROCKE_OK;
}

bool rocke_direct_conv_4c_is_valid_spec(const rocke_direct_conv_4c_spec_t* spec,
                                        const char* arch,
                                        char* reason,
                                        size_t reason_cap)
{
    const rocke_archtarget_t* target;
    const rocke_direct_conv_problem_t* p;

    if(spec == NULL)
    {
        ROCKE_SPEC_FAIL(reason, reason_cap, "spec is NULL");
    }
    if(arch == NULL)
    {
        arch = "gfx950";
    }
    if(rocke_direct_channel_totals_reason(&spec->problem, reason, reason_cap))
        return false;

    /* try: ArchTarget.from_gfx(arch) except KeyError as e: return False, str(e) */
    target = rocke_archtarget_from_gfx(arch);
    if(target == NULL)
    {
        /* Full Python str(KeyError) text, reproduced verbatim. */
        rocke_set_unknown_arch_reason(reason, reason_cap, arch);
        return false;
    }

    p = &spec->problem;
    /* if p.dtype in ("fp32", "tf32"): return False, _DIRECT_4C_F32_WHY */
    if(rocke_dconv_is_f32_storage(p->dtype))
    {
        dconv_4c_f32_why(p->dtype, reason, reason_cap);
        return false;
    }
    /* if p.dtype not in ("fp16", "bf16"): return False, ... */
    {
        const char* dt = p->dtype ? p->dtype : "fp16";
        if(strcmp(dt, "fp16") != 0 && strcmp(dt, "bf16") != 0)
        {
            ROCKE_SPEC_FAIL(
                reason, reason_cap, "unsupported dtype '%s'; expected 'fp16' or 'bf16'", dt);
        }
    }
    {
        char why_[256];
        if(rocke_direct_forward_padding_reason(p, why_, sizeof why_))
        {
            if(reason != NULL && reason_cap > 0)
                snprintf(reason, reason_cap, "%s", why_);
            return false;
        }
    }
    /* if p.cpg != 4 or p.kpg != 4: return False, ... */
    if(p->cpg != 4 || p->kpg != 4)
    {
        ROCKE_SPEC_FAIL(
            reason, reason_cap, "DirectConv4cSpec expects cpg=kpg=4 (got %d, %d)", p->cpg, p->kpg);
    }
    /* if spec.block_groups % 16 != 0: return False, ... */
    if((spec->block_groups % 16) != 0)
    {
        ROCKE_SPEC_FAIL(
            reason, reason_cap, "DirectConv4cSpec block_groups must be a multiple of 16");
    }
    /* if spec.block_q % 4 != 0: return False, ... */
    if((spec->block_q % 4) != 0)
    {
        ROCKE_SPEC_FAIL(reason, reason_cap, "DirectConv4cSpec block_q must be a multiple of 4");
    }
    /* if p.groups % spec.block_groups != 0: return False, ... */
    if(spec->block_groups == 0 || (p->groups % spec->block_groups) != 0)
    {
        ROCKE_SPEC_FAIL(reason,
                        reason_cap,
                        "groups %d not divisible by block_groups %d",
                        p->groups,
                        spec->block_groups);
    }
    /* if p.KH * p.KW > DCONV4C_MAX_TAPS: return False, ... (the builder's
     * per-tap arrays are sized ROCKE_DCONV4C_MAX_TAPS). */
    if(p->KH * p->KW > ROCKE_DCONV4C_MAX_TAPS)
    {
        ROCKE_SPEC_FAIL(reason,
                        reason_cap,
                        "DirectConv4cSpec supports KH*KW <= %d (got %d)",
                        ROCKE_DCONV4C_MAX_TAPS,
                        p->KH * p->KW);
    }
    /* why = _stage_rows_reject_reason(spec); if why: return False, why */
    if(rocke_dconv4c_stage_rows_reject(spec, reason, reason_cap))
    {
        return false;
    }
    /* if spec.dgrad_weights_lds: needs fused weights + transpose LDS reads. */
    if(spec->dgrad_weights_lds)
    {
        if(!spec->dgrad_fused_weights)
        {
            ROCKE_SPEC_FAIL(reason, reason_cap, "dgrad_weights_lds requires dgrad_fused_weights");
        }
        if(!target->memory.has_ds_read_tr)
        {
            ROCKE_SPEC_FAIL(reason,
                            reason_cap,
                            "dgrad_weights_lds needs ds_read_b64_tr_b16 (absent on %s)",
                            arch);
        }
        /* wl_passes = ceil(block_groups*cpg*KH*KW*kpg/8 / threads) <= bound */
        {
            const int wl_vecs = spec->block_groups * p->cpg * p->KH * p->KW * p->kpg / 8;
            const int wl_threads = rocke_direct_conv_4c_threads_per_block(spec);
            const int wl_passes = (wl_vecs + wl_threads - 1) / wl_threads;
            if(wl_passes > ROCKE_DCONV4C_MAX_WL_PASSES)
            {
                ROCKE_SPEC_FAIL(reason,
                                reason_cap,
                                "dgrad_weights_lds needs %d staging passes (max %d)",
                                wl_passes,
                                ROCKE_DCONV4C_MAX_WL_PASSES);
            }
        }
    }
    /* stage_rows: row-staging pass bound and the target's LDS capacity. */
    if(spec->stage_rows)
    {
        rocke_dconv4c_staged_geo_t geo;
        rocke_dconv4c_staged_geometry(spec, &geo);
        if(geo.passes > ROCKE_DCONV4C_MAX_ROW_PASSES)
        {
            ROCKE_SPEC_FAIL(reason,
                            reason_cap,
                            "stage_rows needs %d row staging passes (max %d)",
                            geo.passes,
                            ROCKE_DCONV4C_MAX_ROW_PASSES);
        }
        if(geo.lds_bytes > target->lds_capacity_bytes)
        {
            ROCKE_SPEC_FAIL(reason,
                            reason_cap,
                            "stage_rows needs %d bytes of LDS (more than %d on %s)",
                            geo.lds_bytes,
                            target->lds_capacity_bytes,
                            arch);
        }
    }

    /* The 4x4x4 atom is deliberately NOT gated through has_shape (catalog lists
     * only the warp-tile shapes; comgr selects the 4x4x4 intrinsic on both
     * targets). `target` is validated for resolution only. */
    (void)target;

    if(reason != NULL && reason_cap > 0)
    {
        snprintf(reason, reason_cap, "ok");
    }
    return true;
}

/* The launch signature is not built here: every direct kernel takes the AOT
 * argument list of rocke_conv_direct_arg_names() (conv_abi.cpp), which hosts
 * pack from directly. */

/* ===================================================================== *
 *  DirectConv8cSpec  (cpg = kpg = 8)
 * ===================================================================== */

rocke_direct_conv_8c_spec_t rocke_direct_conv_8c_spec_default(void)
{
    rocke_direct_conv_8c_spec_t spec;
    memset(&spec, 0, sizeof(spec));
    spec.problem = rocke_direct_conv_problem_default();
    spec.name = "direct_conv_8c";
    spec.block_q = 16;
    spec.block_groups = 8;
    spec.wave_size = 64;
    spec.double_buffer = true;
    return spec;
}

int rocke_direct_conv_8c_threads_per_block(const rocke_direct_conv_8c_spec_t* spec)
{
    return spec->block_groups * spec->wave_size;
}

rocke_status_t rocke_direct_conv_8c_kernel_name(const rocke_direct_conv_8c_spec_t* spec,
                                                char* out,
                                                size_t out_cap)
{
    char prob_short[128];
    const char* parts[4];
    char bq_buf[24];
    char bg_buf[24];

    if(spec == NULL || out == NULL || out_cap == 0)
    {
        return ROCKE_ERR_VALUE;
    }
    if(rocke_direct_conv_problem_short(&spec->problem, prob_short, sizeof(prob_short)) != ROCKE_OK)
    {
        return ROCKE_ERR_VALUE;
    }
    snprintf(bq_buf, sizeof(bq_buf), "bq%d", spec->block_q);
    snprintf(bg_buf, sizeof(bg_buf), "bg%d", spec->block_groups);
    parts[0] = prob_short;
    parts[1] = bq_buf;
    parts[2] = bg_buf;
    parts[3] = spec->double_buffer ? "db" : "sb";
    {
        /* flags={"bf16": dtype=="bf16"} */
        /* flags={"bf16": ..., **_mfma_dtype_flags(p.dtype)} */
        const char* flag_names8c[3] = {"bf16", "f32", "tf32"};
        const char* dt8c = spec->problem.dtype ? spec->problem.dtype : "fp16";
        int flag_on8c[3];
        flag_on8c[0] = (strcmp(dt8c, "bf16") == 0) ? 1 : 0;
        rocke_dconv_mfma_dtype_flags(dt8c, &flag_on8c[1], &flag_on8c[2]);
        return rocke_kernel_name_join(
            spec->name, parts, 4, flag_names8c, flag_on8c, 3, out, out_cap, NULL);
    }
}

rocke_status_t rocke_direct_conv_8c_validate(const rocke_direct_conv_8c_spec_t* spec,
                                             char* reason,
                                             size_t reason_cap)
{
    const rocke_direct_conv_problem_t* p;
    if(spec == NULL)
    {
        return ROCKE_ERR_VALUE;
    }
    p = &spec->problem;
    {
        const char* dt = p->dtype ? p->dtype : "fp16";
        if(rocke_dconv_storage_dtype(dt) == NULL)
        {
            if(reason && reason_cap > 0)
            {
                snprintf(reason, reason_cap, "DirectConv8cSpec: unsupported dtype '%s'", dt);
            }
            return ROCKE_ERR_VALUE;
        }
    }
    if(p->cpg != 8 || p->kpg != 8)
    {
        if(reason && reason_cap > 0)
        {
            snprintf(reason,
                     reason_cap,
                     "DirectConv8cSpec expects cpg=kpg=8 (got %d, %d)",
                     p->cpg,
                     p->kpg);
        }
        return ROCKE_ERR_VALUE;
    }
    if(p->groups % spec->block_groups != 0)
    {
        if(reason && reason_cap > 0)
        {
            snprintf(reason,
                     reason_cap,
                     "groups %d not divisible by block_groups %d",
                     p->groups,
                     spec->block_groups);
        }
        return ROCKE_ERR_VALUE;
    }
    if(spec->block_q % 16 != 0)
    {
        if(reason && reason_cap > 0)
        {
            snprintf(reason, reason_cap, "DirectConv8cSpec block_q must be a multiple of 16");
        }
        return ROCKE_ERR_VALUE;
    }
    rocke_spec_set_reason(reason, reason_cap, "ok");
    return ROCKE_OK;
}

bool rocke_direct_conv_8c_is_valid_spec(const rocke_direct_conv_8c_spec_t* spec,
                                        const char* arch,
                                        char* reason,
                                        size_t reason_cap)
{
    const rocke_direct_conv_problem_t* p;
    const rocke_archtarget_t* target;
    const rocke_arch_mma_catalog_t* mma;
    const char* ab;

    if(spec == NULL)
    {
        rocke_spec_set_reason(reason, reason_cap, "null spec");
        return false;
    }
    if(arch == NULL)
    {
        arch = "gfx950";
    }
    if(rocke_direct_channel_totals_reason(&spec->problem, reason, reason_cap))
        return false;
    target = rocke_archtarget_from_gfx(arch);
    if(target == NULL)
    {
        rocke_set_unknown_arch_reason(reason, reason_cap, arch);
        return false;
    }
    p = &spec->problem;
    {
        const char* dt = p->dtype ? p->dtype : "fp16";
        if(rocke_dconv_storage_dtype(dt) == NULL)
        {
            if(reason && reason_cap > 0)
            {
                snprintf(reason,
                         reason_cap,
                         "unsupported dtype '%s'; expected " ROCKE_DCONV_STORAGE_DTYPES,
                         dt);
            }
            return false;
        }
    }
    {
        char why_[256];
        if(rocke_direct_forward_padding_reason(p, why_, sizeof why_))
        {
            if(reason != NULL && reason_cap > 0)
                snprintf(reason, reason_cap, "%s", why_);
            return false;
        }
    }
    /* the 8c kernel folds taps s=0/1 into one MFMA atom and handles s=2 as
     * a separate residual, so the filter has to be exactly three wide. */
    if(p->KW != 3)
    {
        if(reason != NULL && reason_cap > 0)
            snprintf(reason,
                     reason_cap,
                     "the 8c kernel is built for a 3-wide filter (got KW=%d)",
                     p->KW);
        return false;
    }
    if(p->stride != 1)
    {
        ROCKE_SPEC_FAIL(reason, reason_cap, "stride > 1 is not supported (got %d)", p->stride);
    }
    if(p->cpg != 8 || p->kpg != 8)
    {
        if(reason && reason_cap > 0)
        {
            snprintf(reason,
                     reason_cap,
                     "DirectConv8cSpec expects cpg=kpg=8 (got %d, %d)",
                     p->cpg,
                     p->kpg);
        }
        return false;
    }
    if(p->groups % spec->block_groups != 0)
    {
        if(reason && reason_cap > 0)
        {
            snprintf(reason,
                     reason_cap,
                     "groups %d not divisible by block_groups %d",
                     p->groups,
                     spec->block_groups);
        }
        return false;
    }
    if(spec->block_q % 16 != 0)
    {
        if(reason && reason_cap > 0)
        {
            snprintf(reason, reason_cap, "DirectConv8cSpec block_q must be a multiple of 16");
        }
        return false;
    }
    if(rocke_dconv_is_f32_storage(p->dtype))
    {
        if(dconv_fixed_cpg_f32_reason(p,
                                      spec->block_q,
                                      spec->block_groups,
                                      rocke_direct_conv_8c_threads_per_block(spec),
                                      spec->double_buffer,
                                      arch,
                                      16,
                                      4,
                                      reason,
                                      reason_cap))
            return false;
        rocke_spec_set_reason(reason, reason_cap, "ok");
        return true;
    }
    mma = rocke_archtarget_mma(target);
    ab = (p->dtype && strcmp(p->dtype, "bf16") == 0) ? "bf16" : "f16";
    if(!rocke_mma_catalog_has_shape(mma, "mma", ab, ab, "fp32", 16, 16, 16))
    {
        if(reason && reason_cap > 0)
        {
            snprintf(reason, reason_cap, "missing 16x16x16 %s MFMA atom on %s", ab, arch);
        }
        return false;
    }
    rocke_spec_set_reason(reason, reason_cap, "ok");
    return true;
}

/* ===================================================================== *
 *  DirectConv32cSpec  (cpg = kpg = 32)
 * ===================================================================== */

rocke_direct_conv_32c_spec_t rocke_direct_conv_32c_spec_default(void)
{
    rocke_direct_conv_32c_spec_t spec;
    memset(&spec, 0, sizeof(spec));
    spec.problem = rocke_direct_conv_problem_default();
    spec.name = "direct_conv_32c";
    spec.block_q = 32;
    spec.block_groups = 4;
    spec.wave_size = 64;
    spec.double_buffer = true;
    return spec;
}

int rocke_direct_conv_32c_threads_per_block(const rocke_direct_conv_32c_spec_t* spec)
{
    return spec->block_groups * spec->wave_size;
}

rocke_status_t rocke_direct_conv_32c_kernel_name(const rocke_direct_conv_32c_spec_t* spec,
                                                 char* out,
                                                 size_t out_cap)
{
    char prob_short[128];
    const char* parts[4];
    char bq_buf[24];
    char bg_buf[24];

    if(spec == NULL || out == NULL || out_cap == 0)
    {
        return ROCKE_ERR_VALUE;
    }
    if(rocke_direct_conv_problem_short(&spec->problem, prob_short, sizeof(prob_short)) != ROCKE_OK)
    {
        return ROCKE_ERR_VALUE;
    }
    snprintf(bq_buf, sizeof(bq_buf), "bq%d", spec->block_q);
    snprintf(bg_buf, sizeof(bg_buf), "bg%d", spec->block_groups);
    parts[0] = prob_short;
    parts[1] = bq_buf;
    parts[2] = bg_buf;
    parts[3] = spec->double_buffer ? "db" : "sb";
    {
        /* flags={"bf16": dtype=="bf16"} */
        /* flags={"bf16": ..., **_mfma_dtype_flags(p.dtype)} */
        const char* flag_names32c[3] = {"bf16", "f32", "tf32"};
        const char* dt32c = spec->problem.dtype ? spec->problem.dtype : "fp16";
        int flag_on32c[3];
        flag_on32c[0] = (strcmp(dt32c, "bf16") == 0) ? 1 : 0;
        rocke_dconv_mfma_dtype_flags(dt32c, &flag_on32c[1], &flag_on32c[2]);
        return rocke_kernel_name_join(
            spec->name, parts, 4, flag_names32c, flag_on32c, 3, out, out_cap, NULL);
    }
}

rocke_status_t rocke_direct_conv_32c_validate(const rocke_direct_conv_32c_spec_t* spec,
                                              char* reason,
                                              size_t reason_cap)
{
    const rocke_direct_conv_problem_t* p;
    if(spec == NULL)
    {
        return ROCKE_ERR_VALUE;
    }
    p = &spec->problem;
    {
        const char* dt = p->dtype ? p->dtype : "fp16";
        if(rocke_dconv_storage_dtype(dt) == NULL)
        {
            if(reason && reason_cap > 0)
            {
                snprintf(reason, reason_cap, "DirectConv32cSpec: unsupported dtype '%s'", dt);
            }
            return ROCKE_ERR_VALUE;
        }
    }
    if(p->cpg != 32 || p->kpg != 32)
    {
        if(reason && reason_cap > 0)
        {
            snprintf(reason,
                     reason_cap,
                     "DirectConv32cSpec expects cpg=kpg=32 (got %d, %d)",
                     p->cpg,
                     p->kpg);
        }
        return ROCKE_ERR_VALUE;
    }
    if(p->groups % spec->block_groups != 0)
    {
        if(reason && reason_cap > 0)
        {
            snprintf(reason,
                     reason_cap,
                     "groups %d not divisible by block_groups %d",
                     p->groups,
                     spec->block_groups);
        }
        return ROCKE_ERR_VALUE;
    }
    if(spec->block_q % 32 != 0)
    {
        if(reason && reason_cap > 0)
        {
            snprintf(reason, reason_cap, "DirectConv32cSpec block_q must be a multiple of 32");
        }
        return ROCKE_ERR_VALUE;
    }
    rocke_spec_set_reason(reason, reason_cap, "ok");
    return ROCKE_OK;
}

bool rocke_direct_conv_32c_is_valid_spec(const rocke_direct_conv_32c_spec_t* spec,
                                         const char* arch,
                                         char* reason,
                                         size_t reason_cap)
{
    const rocke_direct_conv_problem_t* p;
    const rocke_archtarget_t* target;
    const rocke_arch_mma_catalog_t* mma;
    const char* ab;

    if(spec == NULL)
    {
        rocke_spec_set_reason(reason, reason_cap, "null spec");
        return false;
    }
    if(arch == NULL)
    {
        arch = "gfx950";
    }
    if(rocke_direct_channel_totals_reason(&spec->problem, reason, reason_cap))
        return false;
    target = rocke_archtarget_from_gfx(arch);
    if(target == NULL)
    {
        rocke_set_unknown_arch_reason(reason, reason_cap, arch);
        return false;
    }
    p = &spec->problem;
    {
        const char* dt = p->dtype ? p->dtype : "fp16";
        if(rocke_dconv_storage_dtype(dt) == NULL)
        {
            if(reason && reason_cap > 0)
            {
                snprintf(reason,
                         reason_cap,
                         "unsupported dtype '%s'; expected " ROCKE_DCONV_STORAGE_DTYPES,
                         dt);
            }
            return false;
        }
    }
    {
        char why_[256];
        if(rocke_direct_forward_padding_reason(p, why_, sizeof why_))
        {
            if(reason != NULL && reason_cap > 0)
                snprintf(reason, reason_cap, "%s", why_);
            return false;
        }
    }
    if(p->stride != 1)
    {
        ROCKE_SPEC_FAIL(reason, reason_cap, "stride > 1 is not supported (got %d)", p->stride);
    }
    if(p->cpg != 32 || p->kpg != 32)
    {
        if(reason && reason_cap > 0)
        {
            snprintf(reason,
                     reason_cap,
                     "DirectConv32cSpec expects cpg=kpg=32 (got %d, %d)",
                     p->cpg,
                     p->kpg);
        }
        return false;
    }
    if(p->groups % spec->block_groups != 0)
    {
        if(reason && reason_cap > 0)
        {
            snprintf(reason,
                     reason_cap,
                     "groups %d not divisible by block_groups %d",
                     p->groups,
                     spec->block_groups);
        }
        return false;
    }
    if(spec->block_q % 32 != 0)
    {
        if(reason && reason_cap > 0)
        {
            snprintf(reason, reason_cap, "DirectConv32cSpec block_q must be a multiple of 32");
        }
        return false;
    }
    if(rocke_dconv_is_f32_storage(p->dtype))
    {
        if(dconv_fixed_cpg_f32_reason(p,
                                      spec->block_q,
                                      spec->block_groups,
                                      rocke_direct_conv_32c_threads_per_block(spec),
                                      spec->double_buffer,
                                      arch,
                                      32,
                                      4,
                                      reason,
                                      reason_cap))
            return false;
        rocke_spec_set_reason(reason, reason_cap, "ok");
        return true;
    }
    mma = rocke_archtarget_mma(target);
    ab = (p->dtype && strcmp(p->dtype, "bf16") == 0) ? "bf16" : "f16";
    if(!rocke_mma_catalog_has_shape(mma, "mma", ab, ab, "fp32", 32, 32, 8))
    {
        if(reason && reason_cap > 0)
        {
            snprintf(reason, reason_cap, "missing 32x32x8 %s MFMA atom on %s", ab, arch);
        }
        return false;
    }
    rocke_spec_set_reason(reason, reason_cap, "ok");
    return true;
}

/* ===================================================================== *
 *  DirectDepthwiseSpec  (cpg = kpg = 1)
 * ===================================================================== */

rocke_direct_depthwise_spec_t rocke_direct_depthwise_spec_default(void)
{
    rocke_direct_depthwise_spec_t spec;
    memset(&spec, 0, sizeof(spec));
    spec.problem = rocke_direct_conv_problem_default();
    spec.name = "direct_depthwise";
    spec.block_w = 8;
    spec.block_waves = 1;
    spec.wave_size = 64;
    spec.cpl = 1;
    return spec;
}

int rocke_direct_depthwise_threads_per_block(const rocke_direct_depthwise_spec_t* spec)
{
    return spec->block_waves * spec->wave_size;
}

int rocke_direct_depthwise_block_ch(const rocke_direct_depthwise_spec_t* spec)
{
    return spec->block_waves * spec->wave_size * spec->cpl;
}

int rocke_direct_depthwise_acc_rows(const rocke_direct_depthwise_spec_t* spec)
{
    /* @property acc_rows -> ceil(KH / stride) if stride_skip else KH */
    const rocke_direct_conv_problem_t* p = &spec->problem;
    if(spec->stride_skip)
        return (p->KH + p->stride - 1) / p->stride;
    return p->KH;
}

rocke_status_t rocke_direct_depthwise_kernel_name(const rocke_direct_depthwise_spec_t* spec,
                                                  char* out,
                                                  size_t out_cap)
{
    char prob_short[128];
    const char* parts[7];
    char bw_buf[24];
    char bwv_buf[24];
    char cpl_buf[24];
    char bh_buf[24];
    int n_parts = 3;

    if(spec == NULL || out == NULL || out_cap == 0)
    {
        return ROCKE_ERR_VALUE;
    }
    if(rocke_direct_conv_problem_short(&spec->problem, prob_short, sizeof(prob_short)) != ROCKE_OK)
    {
        return ROCKE_ERR_VALUE;
    }
    /* kernel_name_join(name, p.short(), f"bw{block_w}", f"bw{block_waves}wv",
     *                  [f"cpl{cpl}"], ["ss"], [f"bh{block_h}"],
     *                  flags=_scalar_name_flags(dtype)) */
    snprintf(bw_buf, sizeof(bw_buf), "bw%d", spec->block_w);
    snprintf(bwv_buf, sizeof(bwv_buf), "bw%dwv", spec->block_waves);
    parts[0] = prob_short;
    parts[1] = bw_buf;
    parts[2] = bwv_buf;
    if(spec->cpl > 1)
    {
        snprintf(cpl_buf, sizeof(cpl_buf), "cpl%d", spec->cpl);
        parts[n_parts++] = cpl_buf;
    }
    if(spec->stride_skip)
        parts[n_parts++] = "ss";
    if(spec->block_h)
    {
        snprintf(bh_buf, sizeof(bh_buf), "bh%d", spec->block_h);
        parts[n_parts++] = bh_buf;
    }
    {
        /* flags=_scalar_name_flags(dtype) */
        const char* flag_names[2] = {"bf16", "f32"};
        int flag_on[2];
        const char* dt = spec->problem.dtype ? spec->problem.dtype : "fp16";
        flag_on[0] = (strcmp(dt, "bf16") == 0) ? 1 : 0;
        flag_on[1] = rocke_dconv_scalar_f32_flag(dt);
        return rocke_kernel_name_join(
            spec->name, parts, n_parts, flag_names, flag_on, 2, out, out_cap, NULL);
    }
}

rocke_status_t rocke_direct_depthwise_validate(const rocke_direct_depthwise_spec_t* spec,
                                               char* reason,
                                               size_t reason_cap)
{
    int block_ch;
    const rocke_direct_conv_problem_t* p;
    if(spec == NULL)
    {
        return ROCKE_ERR_VALUE;
    }
    p = &spec->problem;
    /* if p.dtype not in ("fp16", "bf16"): raise ValueError(...) */
    {
        const char* dt = p->dtype ? p->dtype : "fp16";
        if(rocke_dconv_scalar_dtype_reason("DirectDepthwiseSpec", dt, reason, reason_cap))
            return ROCKE_ERR_VALUE;
    }
    if(p->cpg != 1 || p->kpg != 1)
    {
        if(reason && reason_cap > 0)
        {
            snprintf(reason,
                     reason_cap,
                     "DirectDepthwiseSpec requires cpg=kpg=1 (got cpg=%d, kpg=%d)",
                     p->cpg,
                     p->kpg);
        }
        return ROCKE_ERR_VALUE;
    }
    block_ch = rocke_direct_depthwise_block_ch(spec);
    (void)block_ch;
    rocke_spec_set_reason(reason, reason_cap, "ok");
    return ROCKE_OK;
}

/* Mirrors Python _DW_MAX_PRELOAD_TAPS in
 * library/kernels/common/conv_direct_grouped.py. */
#define ROCKE_DCONV_DW_MAX_PRELOAD_TAPS 200
/* Mirrors Python _DW_CPL_MAX_ACC: bound on cpl * block_w * KH for the
 * channel-packed row-streaming depthwise kernel. */
#define ROCKE_DCONV_DW_CPL_MAX_ACC 192

/* Python _depthwise_cpl_reason(cpl, groups): true (and the reason) when a
 * depthwise kernel cannot pack `cpl` channels per lane. */
bool rocke_dconv_depthwise_cpl_reason(
    int cpl, int groups, const char* dtype, char* reason, size_t reason_cap)
{
    if(cpl != 1 && cpl != 2 && cpl != 4)
    {
        if(reason && reason_cap > 0)
            snprintf(reason, reason_cap, "cpl must be 1, 2 or 4 (got %d)", cpl);
        return true;
    }
    if(cpl > 1 && rocke_dconv_is_f32_storage(dtype))
    {
        rocke_spec_set_reason(reason, reason_cap, ROCKE_DCONV_CPL_16BIT_ONLY);
        return true;
    }
    if(groups % cpl)
    {
        if(reason && reason_cap > 0)
            snprintf(reason, reason_cap, "%d channels are not a multiple of cpl=%d", groups, cpl);
        return true;
    }
    return false;
}

/* Python _grid_z_reason: whether a launch grid Z of grid_z blocks exceeds the
 * hardware cap; writes the reason when it does. */
bool rocke_dconv_grid_z_reason(long long grid_z, char* reason, size_t reason_cap)
{
    if(grid_z <= ROCKE_DCONV_MAX_GRID_DIM)
        return false;
    if(reason && reason_cap > 0)
        snprintf(reason,
                 reason_cap,
                 "grid Z %lld exceeds the hardware cap of %d",
                 grid_z,
                 ROCKE_DCONV_MAX_GRID_DIM);
    return true;
}

bool rocke_direct_depthwise_is_valid_spec(const rocke_direct_depthwise_spec_t* spec,
                                          const char* arch,
                                          char* reason,
                                          size_t reason_cap)
{
    int block_ch;
    int taps;
    const rocke_direct_conv_problem_t* p;
    if(spec == NULL)
    {
        rocke_spec_set_reason(reason, reason_cap, "null spec");
        return false;
    }
    if(arch == NULL)
    {
        arch = "gfx950";
    }
    if(rocke_direct_channel_totals_reason(&spec->problem, reason, reason_cap))
        return false;
    if(rocke_archtarget_from_gfx(arch) == NULL)
    {
        rocke_set_unknown_arch_reason(reason, reason_cap, arch);
        return false;
    }
    p = &spec->problem;
    if(rocke_dconv_scalar_dtype_reason(
           "DirectDepthwiseSpec", rocke_direct_conv_problem_dtype(p), reason, reason_cap))
        return false;
    {
        char why_[256];
        if(rocke_direct_forward_padding_reason(p, why_, sizeof why_))
        {
            if(reason != NULL && reason_cap > 0)
                snprintf(reason, reason_cap, "%s", why_);
            return false;
        }
    }
    if(p->cpg != 1 || p->kpg != 1)
    {
        if(reason && reason_cap > 0)
        {
            snprintf(reason,
                     reason_cap,
                     "cpg and kpg must both be 1 (got cpg=%d, kpg=%d)",
                     p->cpg,
                     p->kpg);
        }
        return false;
    }
    if(p->KH < 1 || p->KH > ROCKE_DCONV_DW_MAX_KH)
    {
        if(reason && reason_cap > 0)
        {
            snprintf(
                reason, reason_cap, "KH must be in 1..%d (got %d)", ROCKE_DCONV_DW_MAX_KH, p->KH);
        }
        return false;
    }
    if(p->KW < 1 || p->KW > ROCKE_DCONV_DW_MAX_KW)
    {
        if(reason && reason_cap > 0)
        {
            snprintf(
                reason, reason_cap, "KW must be in 1..%d (got %d)", ROCKE_DCONV_DW_MAX_KW, p->KW);
        }
        return false;
    }
    /* Python _DW_MAX_PRELOAD_TAPS: this variant hoists all KH*KW weights into
     * registers before the H sweep, so the filter area is the register-pressure
     * bound. Past the cap the caller must use DirectDepthwiseColSpec. */
    taps = p->KH * p->KW;
    if(taps > ROCKE_DCONV_DW_MAX_PRELOAD_TAPS)
    {
        if(reason && reason_cap > 0)
        {
            snprintf(reason,
                     reason_cap,
                     "preloaded filter of %d taps (= KH*KW = %d*%d) exceeds max %d; "
                     "use DirectDepthwiseColSpec, whose live-register cost is linear "
                     "in KH and independent of KW",
                     taps,
                     p->KH,
                     p->KW,
                     ROCKE_DCONV_DW_MAX_PRELOAD_TAPS);
        }
        return false;
    }
    if(rocke_dconv_depthwise_cpl_reason(spec->cpl, p->groups, p->dtype, reason, reason_cap))
        return false;
    if(spec->stride_skip && (spec->cpl == 1 || p->stride == 1))
    {
        rocke_spec_set_reason(reason, reason_cap, "stride_skip needs cpl > 1 and stride > 1");
        return false;
    }
    if(spec->block_h < 0 || (spec->block_h && spec->cpl == 1))
    {
        if(reason && reason_cap > 0)
            snprintf(reason, reason_cap, "block_h %d needs cpl > 1 (and >= 0)", spec->block_h);
        return false;
    }
    {
        const int acc = rocke_direct_depthwise_acc_rows(spec);
        if(spec->cpl > 1
           && (spec->cpl * taps > ROCKE_DCONV_DW_MAX_PRELOAD_TAPS
               || spec->cpl * spec->block_w * acc > ROCKE_DCONV_DW_CPL_MAX_ACC))
        {
            /* Past these the packed weights or accumulator slots spill. */
            if(reason && reason_cap > 0)
            {
                snprintf(reason,
                         reason_cap,
                         "cpl=%d holds %d weights and %d accumulator-rows per lane "
                         "(max %d / %d)",
                         spec->cpl,
                         spec->cpl * taps,
                         spec->cpl * spec->block_w * acc,
                         ROCKE_DCONV_DW_MAX_PRELOAD_TAPS,
                         ROCKE_DCONV_DW_CPL_MAX_ACC);
            }
            return false;
        }
    }
    {
        /* Grid Z = N * row blocks (direct_launch_geometry). */
        long long grid_z
            = (long long)p->N
              * (spec->block_h ? rocke_ceil_div(rocke_direct_conv_problem_Ho(p), spec->block_h)
                               : 1);
        if(rocke_dconv_grid_z_reason(grid_z, reason, reason_cap))
            return false;
    }
    block_ch = rocke_direct_depthwise_block_ch(spec);
    (void)block_ch;
    rocke_spec_set_reason(reason, reason_cap, "ok");
    return true;
}

/* ===================================================================== *
 *  DirectDepthwiseSpatialSpec implementations
 * ===================================================================== */

rocke_direct_depthwise_spatial_spec_t rocke_direct_depthwise_spatial_spec_default(void)
{
    rocke_direct_depthwise_spatial_spec_t spec;
    memset(&spec, 0, sizeof(spec));
    spec.problem = rocke_direct_conv_problem_default();
    spec.name = "direct_depthwise_spatial";
    spec.block_waves = 1;
    spec.wave_size = 64;
    spec.block_h = 0;
    spec.dgrad = 0;
    spec.row_tile = 0;
    return spec;
}

int rocke_direct_depthwise_spatial_n_w_per_wave(const rocke_direct_depthwise_spatial_spec_t* spec)
{
    int groups = spec->problem.groups;
    if(groups <= 0)
    {
        return 0;
    }
    return spec->wave_size / groups;
}

int rocke_direct_depthwise_spatial_block_w(const rocke_direct_depthwise_spatial_spec_t* spec)
{
    return spec->block_waves * rocke_direct_depthwise_spatial_n_w_per_wave(spec);
}

int rocke_direct_depthwise_spatial_threads_per_block(
    const rocke_direct_depthwise_spatial_spec_t* spec)
{
    return spec->block_waves * spec->wave_size;
}

/* Python: DW_SPATIAL_MAX_BLOCK_H. A row tile's walk, (block_h - 1) * stride + KH
 * padded input rows, is a build-time i32 constant, so block_h stays well inside
 * i32. */
#define ROCKE_DW_SPATIAL_MAX_BLOCK_H 1024

/* Python: _dw_spatial_block_h_reason. True (and the reason) when block_h is out of
 * 0..ROCKE_DW_SPATIAL_MAX_BLOCK_H. */
static bool rocke_dw_spatial_block_h_reason(int block_h, char* reason, size_t reason_cap)
{
    if(block_h < 0)
    {
        if(reason && reason_cap > 0)
            snprintf(reason, reason_cap, "block_h must be >= 0 (got %d)", block_h);
        return true;
    }
    if(block_h > ROCKE_DW_SPATIAL_MAX_BLOCK_H)
    {
        if(reason && reason_cap > 0)
            snprintf(reason,
                     reason_cap,
                     "block_h must be <= %d (got %d)",
                     ROCKE_DW_SPATIAL_MAX_BLOCK_H,
                     block_h);
        return true;
    }
    return false;
}

rocke_status_t rocke_direct_depthwise_spatial_kernel_name(
    const rocke_direct_depthwise_spatial_spec_t* spec, char* out, size_t out_cap)
{
    char prob_short[128];
    const char* parts[4];
    char bwv_buf[32];
    char bh_buf[32];
    char ry_buf[32];
    int n_parts = 2;

    if(spec == NULL || out == NULL || out_cap == 0)
    {
        return ROCKE_ERR_VALUE;
    }
    if(rocke_direct_conv_problem_short(&spec->problem, prob_short, sizeof(prob_short)) != ROCKE_OK)
    {
        return ROCKE_ERR_VALUE;
    }
    /* kernel_name_join(name, p.short(), f"bwv{block_waves}",
     *                  *([f"bh{block_h}"] if block_h else []),
     *                  *([f"ry{row_tile}"] if row_tile else []),
     *                  flags={"dg": dgrad, **_scalar_name_flags(dtype)}) */
    snprintf(bwv_buf, sizeof(bwv_buf), "bwv%d", spec->block_waves);
    parts[0] = prob_short;
    parts[1] = bwv_buf;
    /* *([f"bh{block_h}"] if block_h else []) */
    if(spec->block_h)
    {
        snprintf(bh_buf, sizeof(bh_buf), "bh%d", spec->block_h);
        parts[n_parts++] = bh_buf;
    }
    /* *([f"ry{row_tile}"] if row_tile else []) */
    if(spec->row_tile)
    {
        snprintf(ry_buf, sizeof(ry_buf), "ry%d", spec->row_tile);
        parts[n_parts++] = ry_buf;
    }
    {
        /* flags={"dg": dgrad, **_scalar_name_flags(dtype)} + optional dot2 */
        const char* flag_names[4] = {"dg", "bf16", "f32", "dot2"};
        int flag_on[4];
        const char* dt = spec->problem.dtype ? spec->problem.dtype : "fp16";
        flag_on[0] = spec->dgrad ? 1 : 0;
        flag_on[1] = (strcmp(dt, "bf16") == 0) ? 1 : 0;
        flag_on[2] = rocke_dconv_scalar_f32_flag(dt);
        flag_on[3] = spec->dot2 ? 1 : 0;
        return rocke_kernel_name_join(
            spec->name, parts, n_parts, flag_names, flag_on, 4, out, out_cap, NULL);
    }
}

/* Shared arch-free dot2 validation (Python: _dw_spatial_dot2_reason). */
static bool dw_spatial_dot2_reason(const rocke_direct_depthwise_spatial_spec_t* spec,
                                   char* reason,
                                   size_t reason_cap)
{
    if(spec->dot2 && rocke_dconv_is_f32_storage(spec->problem.dtype))
    {
        rocke_spec_set_reason(
            reason, reason_cap, "DirectDepthwiseSpatialSpec: dot2 requires 16-bit storage");
        return true;
    }
    return false;
}

bool rocke_direct_depthwise_spatial_is_valid_spec(const rocke_direct_depthwise_spatial_spec_t* spec,
                                                  const char* arch,
                                                  char* reason,
                                                  size_t reason_cap)
{
    const rocke_direct_conv_problem_t* p;
    int n_w;

    if(spec == NULL)
    {
        rocke_spec_set_reason(reason, reason_cap, "null spec");
        return false;
    }
    if(arch == NULL)
    {
        arch = "gfx950";
    }
    if(rocke_direct_channel_totals_reason(&spec->problem, reason, reason_cap))
        return false;
    if(rocke_archtarget_from_gfx(arch) == NULL)
    {
        rocke_set_unknown_arch_reason(reason, reason_cap, arch);
        return false;
    }
    p = &spec->problem;
    if(rocke_dconv_scalar_dtype_reason(
           "DirectDepthwiseSpatialSpec", rocke_direct_conv_problem_dtype(p), reason, reason_cap))
        return false;
    {
        char why_[256];
        if(rocke_direct_forward_padding_reason(p, why_, sizeof why_))
        {
            if(reason != NULL && reason_cap > 0)
                snprintf(reason, reason_cap, "%s", why_);
            return false;
        }
    }
    /* The row stream offsets columns by PAD alone. */
    if(rocke_direct_conv_one_padding_reason(p, "", reason, reason_cap))
        return false;
    if(p->cpg != 1 || p->kpg != 1)
    {
        if(reason && reason_cap > 0)
        {
            snprintf(reason,
                     reason_cap,
                     "cpg and kpg must both be 1 (got cpg=%d, kpg=%d)",
                     p->cpg,
                     p->kpg);
        }
        return false;
    }
    if(p->KH < 1 || p->KH > ROCKE_DCONV_DW_MAX_KH)
    {
        if(reason && reason_cap > 0)
        {
            snprintf(
                reason, reason_cap, "KH must be in 1..%d (got %d)", ROCKE_DCONV_DW_MAX_KH, p->KH);
        }
        return false;
    }
    if(p->KW < 1 || p->KW > ROCKE_DCONV_DW_MAX_KW)
    {
        if(reason && reason_cap > 0)
        {
            snprintf(
                reason, reason_cap, "KW must be in 1..%d (got %d)", ROCKE_DCONV_DW_MAX_KW, p->KW);
        }
        return false;
    }
    if(p->groups > spec->wave_size)
    {
        if(reason && reason_cap > 0)
        {
            snprintf(reason, reason_cap, "groups %d > wave_size %d", p->groups, spec->wave_size);
        }
        return false;
    }
    n_w = rocke_direct_depthwise_spatial_n_w_per_wave(spec);
    if(n_w <= 0)
    {
        if(reason && reason_cap > 0)
        {
            snprintf(reason,
                     reason_cap,
                     "groups == wave_size: no W positions per wave (n_w_per_wave=0)");
        }
        return false;
    }
    if(rocke_dw_spatial_block_h_reason(spec->block_h, reason, reason_cap))
        return false;
    {
        /* bz = image * row tiles + row tile (direct_launch_geometry): a small
         * block_h on a large N * Ho would launch past the z cap. */
        long long grid_z
            = (long long)p->N
              * (spec->block_h ? rocke_ceil_div(rocke_direct_conv_problem_Ho(p), spec->block_h)
                               : 1);
        if(rocke_dconv_grid_z_reason(grid_z, reason, reason_cap))
            return false;
    }
    if(spec->dgrad && p->stride != 1)
    {
        if(reason && reason_cap > 0)
        {
            snprintf(reason, reason_cap, "the dgrad mode needs stride 1 (got %d)", p->stride);
        }
        return false;
    }
    if(spec->dgrad && p->KH != p->KW)
    {
        if(reason && reason_cap > 0)
        {
            snprintf(reason,
                     reason_cap,
                     "the dgrad mode needs a square filter (got %dx%d)",
                     p->KH,
                     p->KW);
        }
        return false;
    }
    if(spec->row_tile < 0)
    {
        if(reason && reason_cap > 0)
        {
            snprintf(reason, reason_cap, "row_tile must be >= 0 (got %d)", spec->row_tile);
        }
        return false;
    }
    if(spec->block_h && spec->row_tile)
    {
        rocke_spec_set_reason(reason, reason_cap, ROCKE_DCONV_DW_SPATIAL_BH_RT_REASON);
        return false;
    }
    if(dw_spatial_dot2_reason(spec, reason, reason_cap))
        return false;
    if(spec->dot2 && strcmp(arch, "gfx950") != 0)
    {
        if(reason && reason_cap > 0)
            snprintf(reason, reason_cap, "dot2 needs one of ('gfx950',) (got %s)", arch);
        return false;
    }
    rocke_spec_set_reason(reason, reason_cap, "ok");
    return true;
}

rocke_status_t rocke_direct_depthwise_spatial_validate(
    const rocke_direct_depthwise_spatial_spec_t* spec, char* reason, size_t reason_cap)
{
    const rocke_direct_conv_problem_t* p;
    if(spec == NULL)
        return ROCKE_ERR_VALUE;
    p = &spec->problem;
    if(rocke_dw_spatial_block_h_reason(spec->block_h, reason, reason_cap))
        return ROCKE_ERR_VALUE;
    /* if p.dtype not in ("fp16", "bf16"): raise ValueError(...) */
    {
        const char* dt = p->dtype ? p->dtype : "fp16";
        if(rocke_dconv_scalar_dtype_reason("DirectDepthwiseSpatialSpec", dt, reason, reason_cap))
            return ROCKE_ERR_VALUE;
    }
    if(p->cpg != 1 || p->kpg != 1)
    {
        if(reason && reason_cap > 0)
            snprintf(reason,
                     reason_cap,
                     "DirectDepthwiseSpatialSpec requires cpg=kpg=1 (got cpg=%d, kpg=%d)",
                     p->cpg,
                     p->kpg);
        return ROCKE_ERR_VALUE;
    }
    if(spec->dgrad && p->stride != 1)
    {
        if(reason && reason_cap > 0)
            snprintf(reason,
                     reason_cap,
                     "DirectDepthwiseSpatialSpec(dgrad=True) needs stride 1 (got %d)",
                     p->stride);
        return ROCKE_ERR_VALUE;
    }
    if(spec->dgrad && p->KH != p->KW)
    {
        if(reason && reason_cap > 0)
            snprintf(reason,
                     reason_cap,
                     "DirectDepthwiseSpatialSpec(dgrad=True) needs a square filter (got %dx%d)",
                     p->KH,
                     p->KW);
        return ROCKE_ERR_VALUE;
    }
    if(spec->row_tile < 0)
    {
        if(reason && reason_cap > 0)
            snprintf(reason, reason_cap, "row_tile must be >= 0 (got %d)", spec->row_tile);
        return ROCKE_ERR_VALUE;
    }
    if(spec->block_h && spec->row_tile)
    {
        rocke_spec_set_reason(reason, reason_cap, ROCKE_DCONV_DW_SPATIAL_BH_RT_REASON);
        return ROCKE_ERR_VALUE;
    }
    if(dw_spatial_dot2_reason(spec, reason, reason_cap))
        return ROCKE_ERR_VALUE;
    rocke_spec_set_reason(reason, reason_cap, "ok");
    return ROCKE_OK;
}

/* ===================================================================== *
 *  DirectDepthwiseColSpec  (column-streamed depthwise)
 * ===================================================================== */

/* Python's `//` floors; C's `/` truncates toward zero. DirectConvProblem.Ho/.Wo
 * use `//`, and the validator reports those values for degenerate geometries
 * where the numerator IS negative, so the difference is observable. */
static int rocke_dconv_col__floor_div(int a, int b)
{
    int q;
    if(b == 0)
    {
        return 0;
    }
    q = a / b;
    if((a % b != 0) && ((a < 0) != (b < 0)))
    {
        --q;
    }
    return q;
}

/* DirectConvProblem.Ho / .Wo. */
static int rocke_dconv_col__Ho(const rocke_direct_conv_problem_t* p)
{
    return rocke_dconv_col__floor_div(p->H + 2 * p->PAD - p->KH, p->stride) + 1;
}

static int rocke_dconv_col__Wo(const rocke_direct_conv_problem_t* p)
{
    return rocke_dconv_col__floor_div(p->W + 2 * rocke_direct_conv_problem_pad_w(p) - p->KW,
                                      p->stride)
           + 1;
}

/* Python `f"dtype {spec.dtype!r}"`: repr of a str is quoted, repr of None is
 * the bare word None. A NULL const char* stands in for Python's None. */
static void rocke_dconv_col__dtype_repr(const char* dtype, char* out, size_t out_cap)
{
    if(out == NULL || out_cap == 0)
    {
        return;
    }
    if(dtype == NULL)
    {
        snprintf(out, out_cap, "None");
    }
    else
    {
        snprintf(out, out_cap, "'%s'", dtype);
    }
}

rocke_direct_depthwise_col_spec_t rocke_direct_depthwise_col_spec_default(void)
{
    rocke_direct_depthwise_col_spec_t spec;
    memset(&spec, 0, sizeof(spec));
    spec.problem = rocke_direct_conv_problem_default();
    spec.name = "direct_depthwise_col";
    spec.block_w = 1;
    spec.block_waves = 1;
    spec.wave_size = 64;
    spec.dtype = "fp16";
    spec.max_live_f32 = 0; /* Python None */
    spec.block_h = 16;
    return spec;
}

int rocke_direct_depthwise_col_threads_per_block(const rocke_direct_depthwise_col_spec_t* spec)
{
    return spec->block_waves * spec->wave_size;
}

int rocke_direct_depthwise_col_block_ch(const rocke_direct_depthwise_col_spec_t* spec)
{
    return spec->block_waves * spec->wave_size;
}

int rocke_direct_depthwise_col_n_iters(const rocke_direct_depthwise_col_spec_t* spec)
{
    return (spec->block_h - 1) * spec->problem.stride + spec->problem.KH;
}

int rocke_direct_depthwise_col_live_f32(const rocke_direct_depthwise_col_spec_t* spec)
{
    return spec->block_h * spec->block_w + spec->problem.KH;
}

int rocke_direct_depthwise_col_resolve_max_live_f32(const rocke_direct_depthwise_col_spec_t* spec,
                                                    const char* arch)
{
    const rocke_archtarget_t* target;
    int budget;
    if(spec == NULL)
    {
        return 0;
    }
    if(arch == NULL)
    {
        arch = "gfx950";
    }
    target = rocke_archtarget_from_gfx(arch);
    if(target == NULL)
    {
        return 0;
    }
    budget = target->limits.vgprs * 3 / 8; /* assumes vgprs % 8 == 0 (holds for all CDNAx) */
    if(spec->max_live_f32 == 0)
    {
        return budget; /* 0 is the sentinel for Python None: take the arch budget as-is */
    }
    return (spec->max_live_f32 < budget) ? spec->max_live_f32 : budget;
}

rocke_status_t rocke_direct_depthwise_col_dtype_tag(const rocke_direct_depthwise_col_spec_t* spec,
                                                    char* out,
                                                    size_t out_cap)
{
    const rocke_type_t* dt;
    const char* s;
    size_t i;
    size_t n;
    if(spec == NULL || out == NULL || out_cap == 0)
    {
        return ROCKE_ERR_VALUE;
    }
    /* _dw_col_storage: tf32 names the fp32 kernel (one binary for both). */
    dt = (spec->dtype != NULL) ? rocke_dconv_dw_col_storage(spec->dtype) : NULL;
    if(dt != NULL)
    {
        if(strlen(dt->name) + 1 > out_cap)
        {
            return ROCKE_ERR_VALUE;
        }
        strcpy(out, dt->name);
        return ROCKE_OK;
    }
    /* Python fallback: "".join(c if c.isalnum() else "_" for c in str(self.dtype)) */
    s = (spec->dtype != NULL) ? spec->dtype : "None";
    n = strlen(s);
    if(n + 1 > out_cap)
    {
        return ROCKE_ERR_VALUE;
    }
    for(i = 0; i < n; ++i)
    {
        char c = s[i];
        bool alnum = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
        out[i] = alnum ? c : '_';
    }
    out[n] = '\0';
    return ROCKE_OK;
}

rocke_status_t rocke_direct_depthwise_col_kernel_name(const rocke_direct_depthwise_col_spec_t* spec,
                                                      char* out,
                                                      size_t out_cap)
{
    char prob_short[128];
    char r_buf[32];
    char p_buf[24];
    char s_buf[24];
    char dt_buf[64];
    char bh_buf[24];
    char bw_buf[24];
    char bwv_buf[24];
    const char* parts[8];

    if(spec == NULL || out == NULL || out_cap == 0)
    {
        return ROCKE_ERR_VALUE;
    }
    if(rocke_direct_conv_problem_short(&spec->problem, prob_short, sizeof(prob_short)) != ROCKE_OK)
    {
        return ROCKE_ERR_VALUE;
    }
    if(rocke_direct_depthwise_col_dtype_tag(spec, dt_buf, sizeof(dt_buf)) != ROCKE_OK)
    {
        return ROCKE_ERR_VALUE;
    }
    /* kernel_name_join(name, p.short(), f"r{KH}x{KW}", f"p{PAD}", f"s{stride}",
     *                  dtype_tag(), f"bh{block_h}", f"bw{block_w}",
     *                  f"bw{block_waves}wv") */
    snprintf(r_buf, sizeof(r_buf), "r%dx%d", spec->problem.KH, spec->problem.KW);
    snprintf(p_buf, sizeof(p_buf), "p%d", spec->problem.PAD);
    snprintf(s_buf, sizeof(s_buf), "s%d", spec->problem.stride);
    snprintf(bh_buf, sizeof(bh_buf), "bh%d", spec->block_h);
    snprintf(bw_buf, sizeof(bw_buf), "bw%d", spec->block_w);
    snprintf(bwv_buf, sizeof(bwv_buf), "bw%dwv", spec->block_waves);
    parts[0] = prob_short;
    parts[1] = r_buf;
    parts[2] = p_buf;
    parts[3] = s_buf;
    parts[4] = dt_buf;
    parts[5] = bh_buf;
    parts[6] = bw_buf;
    parts[7] = bwv_buf;
    return rocke_kernel_name_join(spec->name, parts, 8, NULL, NULL, 0, out, out_cap, NULL);
}

/* Prerequisite check only (cpg=kpg=1, block_h > 0).
 * Call rocke_direct_depthwise_col_is_valid_spec() for the full constraint set
 * (dtype, geometry, VGPR budget) before dispatch. */
rocke_status_t rocke_direct_depthwise_col_validate(const rocke_direct_depthwise_col_spec_t* spec,
                                                   char* reason,
                                                   size_t reason_cap)
{
    const rocke_direct_conv_problem_t* p;
    if(spec == NULL)
    {
        return ROCKE_ERR_VALUE;
    }
    p = &spec->problem;
    if(p->cpg != 1 || p->kpg != 1)
    {
        if(reason && reason_cap > 0)
        {
            snprintf(reason,
                     reason_cap,
                     "DirectDepthwiseColSpec requires cpg=kpg=1 (got cpg=%d, kpg=%d)",
                     p->cpg,
                     p->kpg);
        }
        return ROCKE_ERR_VALUE;
    }
    /* The tap indexing has no dilation term. */
    {
        char dil_why[256];
        if(rocke_direct_dilation_reason(p, dil_why, sizeof dil_why))
        {
            if(reason != NULL && reason_cap > 0)
                snprintf(reason, reason_cap, "%s", dil_why);
            return ROCKE_ERR_VALUE;
        }
    }
    if(spec->block_h <= 0)
    {
        if(reason && reason_cap > 0)
        {
            snprintf(reason,
                     reason_cap,
                     "DirectDepthwiseColSpec block_h must be > 0 (got %d): the input-row "
                     "loop is unrolled at build time, so an untiled kernel would have to "
                     "bake the output height into its trip count and could not serve "
                     "other shapes",
                     spec->block_h);
        }
        return ROCKE_ERR_VALUE;
    }
    rocke_spec_set_reason(reason, reason_cap, "ok");
    return ROCKE_OK;
}

bool rocke_direct_depthwise_col_is_valid_spec(const rocke_direct_depthwise_col_spec_t* spec,
                                              const char* arch,
                                              char* reason,
                                              size_t reason_cap)
{
    const rocke_archtarget_t* target;
    const rocke_direct_conv_problem_t* p;
    const rocke_type_t* dt;
    char dtype_repr[96];
    int Ho;
    int Wo;
    int max_threads;
    int threads;
    int live;
    int allowed;
    if(spec == NULL)
    {
        rocke_spec_set_reason(reason, reason_cap, "null spec");
        return false;
    }
    if(arch == NULL)
    {
        arch = "gfx950";
    }
    if(rocke_direct_channel_totals_reason(&spec->problem, reason, reason_cap))
        return false;
    target = rocke_archtarget_from_gfx(arch);
    if(target == NULL)
    {
        rocke_set_unknown_arch_reason(reason, reason_cap, arch);
        return false;
    }
    /* dtype allow-list _DW_COL_DTYPES: fp16 / bf16 / fp32 (aliases resolved by
     * dtype_to_ir; tf32 resolves to f32 storage, see _dw_col_storage). */
    dt = (spec->dtype != NULL) ? rocke_dconv_dw_col_storage(spec->dtype) : NULL;
    if(dt == NULL
       || !(strcmp(dt->name, "f16") == 0 || strcmp(dt->name, "bf16") == 0
            || strcmp(dt->name, "f32") == 0))
    {
        if(reason && reason_cap > 0)
        {
            rocke_dconv_col__dtype_repr(spec->dtype, dtype_repr, sizeof(dtype_repr));
            snprintf(reason,
                     reason_cap,
                     "dtype %s is not supported; expected fp16, bf16, fp32 or tf32",
                     dtype_repr);
        }
        return false;
    }
    p = &spec->problem;
    if(p->cpg != 1 || p->kpg != 1)
    {
        if(reason && reason_cap > 0)
        {
            snprintf(reason,
                     reason_cap,
                     "cpg and kpg must both be 1 (got cpg=%d, kpg=%d)",
                     p->cpg,
                     p->kpg);
        }
        return false;
    }
    /* The tap indexing has no dilation term. */
    {
        char dil_why[256];
        if(rocke_direct_dilation_reason(p, dil_why, sizeof dil_why))
        {
            if(reason != NULL && reason_cap > 0)
                snprintf(reason, reason_cap, "%s", dil_why);
            return false;
        }
    }
    if(p->stride < 1)
    {
        if(reason && reason_cap > 0)
        {
            snprintf(reason, reason_cap, "stride must be >= 1 (got %d)", p->stride);
        }
        return false;
    }
    if(p->KH < 1 || p->KW < 1)
    {
        if(reason && reason_cap > 0)
        {
            snprintf(
                reason, reason_cap, "filter extents must be >= 1 (got KH=%d, KW=%d)", p->KH, p->KW);
        }
        return false;
    }
    if(p->PAD < 0)
    {
        if(reason && reason_cap > 0)
        {
            snprintf(reason, reason_cap, "PAD must be >= 0 (got %d)", p->PAD);
        }
        return false;
    }
    Ho = rocke_dconv_col__Ho(p);
    Wo = rocke_dconv_col__Wo(p);
    if(Ho < 1 || Wo < 1)
    {
        if(reason && reason_cap > 0)
        {
            snprintf(reason,
                     reason_cap,
                     "filter does not fit the padded input: Ho=%d, Wo=%d "
                     "(H=%d, W=%d, KH=%d, KW=%d, PAD=%d, stride=%d)",
                     Ho,
                     Wo,
                     p->H,
                     p->W,
                     p->KH,
                     p->KW,
                     p->PAD,
                     p->stride);
        }
        return false;
    }
    /* Over-padded configs (PAD > (KH-1)/2) at stride=1 push Ho > H.
     * They are geometrically valid at stride>1 but are rejected here because
     * the current builder does not need them. Remove if a use-case arises. */
    if(Ho > p->H)
    {
        if(reason && reason_cap > 0)
        {
            snprintf(reason, reason_cap, "requires Ho <= H (got Ho=%d, H=%d)", Ho, p->H);
        }
        return false;
    }
    /* PAD >= KH is degenerate -- the first output row's receptive field is then
     * entirely padding, so it is identically zero -- and at stride > 1 the
     * Ho <= H check above no longer bounds it. */
    if(p->PAD >= p->KH || p->PAD >= p->KW)
    {
        if(reason && reason_cap > 0)
        {
            snprintf(reason,
                     reason_cap,
                     "PAD %d must be < min(KH, KW) = %d; at or beyond the filter extent "
                     "the first output row reads only padding",
                     p->PAD,
                     (p->KH < p->KW) ? p->KH : p->KW);
        }
        return false;
    }
    if(spec->block_h < 1)
    {
        if(reason && reason_cap > 0)
        {
            snprintf(reason, reason_cap, "block_h must be >= 1 (got %d)", spec->block_h);
        }
        return false;
    }
    if(spec->max_live_f32 < 0)
    {
        if(reason && reason_cap > 0)
        {
            snprintf(reason,
                     reason_cap,
                     "max_live_f32 must be 0 (Python None, use arch budget) or positive "
                     "(got %d)",
                     spec->max_live_f32);
        }
        return false;
    }
    if(spec->block_w < 1)
    {
        if(reason && reason_cap > 0)
        {
            snprintf(reason, reason_cap, "block_w must be >= 1 (got %d)", spec->block_w);
        }
        return false;
    }
    if(spec->block_w > Wo)
    {
        if(reason && reason_cap > 0)
        {
            snprintf(reason,
                     reason_cap,
                     "block_w %d > Wo %d; reduce block_w to avoid wasted masked loads",
                     spec->block_w,
                     Wo);
        }
        return false;
    }
    if(spec->block_waves < 1)
    {
        if(reason && reason_cap > 0)
        {
            snprintf(reason, reason_cap, "block_waves must be >= 1 (got %d)", spec->block_waves);
        }
        return false;
    }
    /* The builder derives the per-lane channel index from wave_size, so a spec
     * whose wave_size disagrees with the target's would emit a kernel that
     * silently reads the wrong channel; wave_size=0 divides by zero outright. */
    if(spec->wave_size != target->wave_size)
    {
        if(reason && reason_cap > 0)
        {
            snprintf(reason,
                     reason_cap,
                     "wave_size %d does not match the %s wave_size %d",
                     spec->wave_size,
                     arch,
                     target->wave_size);
        }
        return false;
    }
    max_threads = target->limits.max_threads_per_block;
    threads = rocke_direct_depthwise_col_threads_per_block(spec);
    if(threads > max_threads)
    {
        if(reason && reason_cap > 0)
        {
            snprintf(reason,
                     reason_cap,
                     "threads_per_block %d (= block_waves*wave_size = %d*%d) exceeds the "
                     "%s limit of %d",
                     threads,
                     spec->block_waves,
                     spec->wave_size,
                     arch,
                     max_threads);
        }
        return false;
    }
    live = rocke_direct_depthwise_col_live_f32(spec);
    allowed = rocke_direct_depthwise_col_resolve_max_live_f32(spec, arch);
    if(live > allowed)
    {
        if(reason && reason_cap > 0)
        {
            snprintf(reason,
                     reason_cap,
                     "live f32 per lane %d (= block_h*block_w + KH = %d*%d + %d) exceeds "
                     "max_live_f32=%d on %s; lower block_h or block_w",
                     live,
                     spec->block_h,
                     spec->block_w,
                     p->KH,
                     allowed,
                     arch);
        }
        return false;
    }
    /* Grid Z = N * ceil(Ho / block_h) (direct_launch_geometry). */
    if(rocke_dconv_grid_z_reason(
           (long long)p->N * rocke_ceil_div(Ho, spec->block_h), reason, reason_cap))
        return false;
    rocke_spec_set_reason(reason, reason_cap, "ok");
    return true;
}

/* ===================================================================== *
 *  DirectConvDgradSpec  (grouped dgrad — scalar FMA)
 * ===================================================================== */

rocke_direct_conv_dgrad_spec_t rocke_direct_conv_dgrad_spec_default(void)
{
    rocke_direct_conv_dgrad_spec_t spec;
    spec.problem = rocke_direct_conv_problem_default();
    spec.name = "direct_conv_dgrad";
    spec.block_q = 16;
    spec.block_groups = 8;
    spec.wave_size = 64;
    return spec;
}

int rocke_direct_conv_dgrad_threads_per_block(const rocke_direct_conv_dgrad_spec_t* spec)
{
    return spec->block_groups * spec->wave_size;
}

rocke_status_t rocke_direct_conv_dgrad_kernel_name(const rocke_direct_conv_dgrad_spec_t* spec,
                                                   char* out,
                                                   size_t out_cap)
{
    char prob_short[128];
    const char* parts[3];
    char bq_buf[32];
    char bg_buf[32];

    if(spec == NULL || out == NULL || out_cap == 0)
    {
        return ROCKE_ERR_VALUE;
    }
    if(rocke_direct_conv_problem_short(&spec->problem, prob_short, sizeof(prob_short)) != ROCKE_OK)
    {
        return ROCKE_ERR_VALUE;
    }
    /* kernel_name_join(name, p.short(), f"bq{block_q}", f"bg{block_groups}",
     *                  flags={"bf16": dtype=="bf16"}) */
    snprintf(bq_buf, sizeof(bq_buf), "bq%d", spec->block_q);
    snprintf(bg_buf, sizeof(bg_buf), "bg%d", spec->block_groups);
    parts[0] = prob_short;
    parts[1] = bq_buf;
    parts[2] = bg_buf;
    {
        /* flags=_scalar_name_flags(dtype): bf16, or f32 for fp32 / tf32 */
        const char* flag_names[2] = {"bf16", "f32"};
        int flag_on[2];
        const char* dt = spec->problem.dtype ? spec->problem.dtype : "fp16";
        flag_on[0] = (strcmp(dt, "bf16") == 0) ? 1 : 0;
        flag_on[1] = rocke_dconv_scalar_f32_flag(dt);
        return rocke_kernel_name_join(
            spec->name, parts, 3, flag_names, flag_on, 2, out, out_cap, NULL);
    }
}

rocke_status_t rocke_direct_conv_dgrad_validate(const rocke_direct_conv_dgrad_spec_t* spec,
                                                char* reason,
                                                size_t reason_cap)
{
    const rocke_direct_conv_problem_t* p;
    if(spec == NULL)
    {
        return ROCKE_ERR_VALUE;
    }
    p = &spec->problem;
    /* if p.dtype not in ("fp16", "bf16"): raise ValueError(...) */
    {
        const char* dt = p->dtype ? p->dtype : "fp16";
        if(rocke_dconv_scalar_dtype_reason("DirectConvDgradSpec", dt, reason, reason_cap))
            return ROCKE_ERR_VALUE;
    }
    if(p->cpg < 1)
    {
        if(reason && reason_cap > 0)
        {
            snprintf(reason, reason_cap, "DirectConvDgradSpec requires cpg >= 1 (got %d)", p->cpg);
        }
        return ROCKE_ERR_VALUE;
    }
    if(p->kpg < 1)
    {
        if(reason && reason_cap > 0)
        {
            snprintf(reason, reason_cap, "DirectConvDgradSpec requires kpg >= 1 (got %d)", p->kpg);
        }
        return ROCKE_ERR_VALUE;
    }
    if(spec->block_groups > 0 && p->groups % spec->block_groups != 0)
    {
        if(reason && reason_cap > 0)
        {
            snprintf(reason,
                     reason_cap,
                     "groups %d not divisible by block_groups %d",
                     p->groups,
                     spec->block_groups);
        }
        return ROCKE_ERR_VALUE;
    }
    return ROCKE_OK;
}

bool rocke_direct_conv_dgrad_is_valid_spec(const rocke_direct_conv_dgrad_spec_t* spec,
                                           const char* arch,
                                           char* reason,
                                           size_t reason_cap)
{
    const rocke_direct_conv_problem_t* p;
    if(spec == NULL)
    {
        rocke_spec_set_reason(reason, reason_cap, "null spec");
        return false;
    }
    if(arch == NULL)
    {
        arch = "gfx950";
    }
    if(rocke_direct_channel_totals_reason(&spec->problem, reason, reason_cap))
        return false;
    if(rocke_archtarget_from_gfx(arch) == NULL)
    {
        rocke_set_unknown_arch_reason(reason, reason_cap, arch);
        return false;
    }
    p = &spec->problem;
    {
        char dil_why[256];
        if(rocke_direct_dilation_reason(p, dil_why, sizeof dil_why))
        {
            if(reason != NULL && reason_cap > 0)
                snprintf(reason, reason_cap, "%s", dil_why);
            return false;
        }
    }
    /* if p.dtype not in ("fp16", "bf16"): return False, ... */
    {
        const char* dt = p->dtype ? p->dtype : "fp16";
        if(rocke_dconv_scalar_dtype_reason("DirectConvDgradSpec", dt, reason, reason_cap))
            return false;
    }
    if(p->cpg < 1)
    {
        if(reason && reason_cap > 0)
        {
            snprintf(reason, reason_cap, "cpg must be >= 1 (got %d)", p->cpg);
        }
        return false;
    }
    if(p->kpg < 1)
    {
        if(reason && reason_cap > 0)
        {
            snprintf(reason, reason_cap, "kpg must be >= 1 (got %d)", p->kpg);
        }
        return false;
    }
    if(spec->block_groups > 0 && p->groups % spec->block_groups != 0)
    {
        if(reason && reason_cap > 0)
        {
            snprintf(reason,
                     reason_cap,
                     "groups %d not divisible by block_groups %d",
                     p->groups,
                     spec->block_groups);
        }
        return false;
    }
    rocke_spec_set_reason(reason, reason_cap, "ok");
    return true;
}

/* ===================================================================== *
 *  DirectDepthwiseDgradSpec  (cpg=kpg=1 dgrad — scalar FMA)
 * ===================================================================== */

rocke_direct_depthwise_dgrad_spec_t rocke_direct_depthwise_dgrad_spec_default(void)
{
    rocke_direct_depthwise_dgrad_spec_t spec;
    spec.problem = rocke_direct_conv_problem_default();
    spec.name = "direct_depthwise_dgrad";
    spec.block_w = 8;
    spec.block_waves = 1;
    spec.wave_size = 64;
    return spec;
}

int rocke_direct_depthwise_dgrad_threads_per_block(const rocke_direct_depthwise_dgrad_spec_t* spec)
{
    return spec->block_waves * spec->wave_size;
}

int rocke_direct_depthwise_dgrad_block_ch(const rocke_direct_depthwise_dgrad_spec_t* spec)
{
    return spec->block_waves * spec->wave_size;
}

rocke_status_t rocke_direct_depthwise_dgrad_kernel_name(
    const rocke_direct_depthwise_dgrad_spec_t* spec, char* out, size_t out_cap)
{
    char prob_short[128];
    const char* parts[3];
    char bw_buf[32];
    char bwv_buf[32];

    if(spec == NULL || out == NULL || out_cap == 0)
    {
        return ROCKE_ERR_VALUE;
    }
    if(rocke_direct_conv_problem_short(&spec->problem, prob_short, sizeof(prob_short)) != ROCKE_OK)
    {
        return ROCKE_ERR_VALUE;
    }
    /* kernel_name_join(name, p.short(), f"bw{block_w}", f"bw{block_waves}wv",
     *                  flags={"bf16": dtype=="bf16"}) */
    snprintf(bw_buf, sizeof(bw_buf), "bw%d", spec->block_w);
    snprintf(bwv_buf, sizeof(bwv_buf), "bw%dwv", spec->block_waves);
    parts[0] = prob_short;
    parts[1] = bw_buf;
    parts[2] = bwv_buf;
    {
        /* flags=_scalar_name_flags(dtype): bf16, or f32 for fp32 / tf32 */
        const char* flag_names[2] = {"bf16", "f32"};
        int flag_on[2];
        const char* dt = spec->problem.dtype ? spec->problem.dtype : "fp16";
        flag_on[0] = (strcmp(dt, "bf16") == 0) ? 1 : 0;
        flag_on[1] = rocke_dconv_scalar_f32_flag(dt);
        return rocke_kernel_name_join(
            spec->name, parts, 3, flag_names, flag_on, 2, out, out_cap, NULL);
    }
}

rocke_status_t rocke_direct_depthwise_dgrad_validate(
    const rocke_direct_depthwise_dgrad_spec_t* spec, char* reason, size_t reason_cap)
{
    const rocke_direct_conv_problem_t* p;
    if(spec == NULL)
    {
        return ROCKE_ERR_VALUE;
    }
    p = &spec->problem;
    /* if p.dtype not in ("fp16", "bf16"): raise ValueError(...) */
    {
        const char* dt = p->dtype ? p->dtype : "fp16";
        if(rocke_dconv_scalar_dtype_reason("DirectDepthwiseDgradSpec", dt, reason, reason_cap))
            return ROCKE_ERR_VALUE;
    }
    if(p->cpg != 1 || p->kpg != 1)
    {
        if(reason && reason_cap > 0)
        {
            snprintf(reason,
                     reason_cap,
                     "DirectDepthwiseDgradSpec requires cpg=kpg=1 (got %d, %d)",
                     p->cpg,
                     p->kpg);
        }
        return ROCKE_ERR_VALUE;
    }
    return ROCKE_OK;
}

bool rocke_direct_depthwise_dgrad_is_valid_spec(const rocke_direct_depthwise_dgrad_spec_t* spec,
                                                const char* arch,
                                                char* reason,
                                                size_t reason_cap)
{
    const rocke_direct_conv_problem_t* p;
    if(spec == NULL)
    {
        rocke_spec_set_reason(reason, reason_cap, "null spec");
        return false;
    }
    if(arch == NULL)
    {
        arch = "gfx950";
    }
    if(rocke_archtarget_from_gfx(arch) == NULL)
    {
        rocke_set_unknown_arch_reason(reason, reason_cap, arch);
        return false;
    }
    p = &spec->problem;
    {
        char dil_why[256];
        if(rocke_direct_dilation_reason(p, dil_why, sizeof dil_why))
        {
            if(reason != NULL && reason_cap > 0)
                snprintf(reason, reason_cap, "%s", dil_why);
            return false;
        }
    }
    if(rocke_dconv_scalar_dtype_reason(
           "DirectDepthwiseDgradSpec", rocke_direct_conv_problem_dtype(p), reason, reason_cap))
        return false;
    if(p->cpg != 1 || p->kpg != 1)
    {
        if(reason && reason_cap > 0)
        {
            snprintf(reason, reason_cap, "requires cpg=kpg=1 (got %d, %d)", p->cpg, p->kpg);
        }
        return false;
    }
    /* Grid Z = N (direct_launch_geometry). */
    if(rocke_dconv_grid_z_reason(p->N, reason, reason_cap))
        return false;
    rocke_spec_set_reason(reason, reason_cap, "ok");
    return true;
}

/* ===================================================================== *
 *  DirectConvWgradSpec  (backward weights)
 * ===================================================================== */

/* The row loop walks INPUT rows and pairs row hi with output row hi + PAD - r,
 * and one LDS strip row serves all KW s-taps by being read at a one-column
 * shift. Both identities hold only at stride 1. Python: _WGRAD_STRIDE_WHY. */
#define ROCKE_WGRAD_STRIDE_WHY                                                   \
    "direct wgrad is a stride-1 algorithm (input-row iteration + shifted S-row " \
    "strip); got stride=%d"

/* Two lane->fragment regimes: wave64 MFMA with ds_read_tr16_b64 (gfx950), and
 * wave32 WMMA 16x16x32 with ds_load_tr16_b128 (gfx1250). The arch picks one.
 * Python: _WGRAD_WAVE_WHY. */
#define ROCKE_WGRAD_WAVE_WHY                                                 \
    "direct wgrad needs wave_size 64 (MFMA + ds_read_tr16_b64) or 32 (WMMA " \
    "16x16x32 + ds_load_tr16_b128); got wave_size=%d"
/* The wave32 regime has one atom, WMMA 16x16x32: its K is the 32-wide spatial
 * tile, so there is no 16-wide (mfma_k=16) variant. Python: _WGRAD_WAVE32_MK_WHY. */
#define ROCKE_WGRAD_WAVE32_MK_WHY \
    "direct wgrad on wave32 needs mfma_k=32 (WMMA 16x16x32); got mfma_k=%d"
/* Register budget for the image-per-block body, in VGPRs. Python:
 * _WGRAD_IMG_VGPR_BUDGET. */
#define ROCKE_WGRAD_IMG_VGPR_BUDGET 224
/* Deepest TDM ring the image-per-block wgrad builds. Python:
 * _WGRAD_TDM_MAX_STAGES. */
#define ROCKE_WGRAD_TDM_MAX_STAGES 4

/* The wave32 regime's transpose read, ds_load_tr16_b128, has no capability bit
 * of its own (has_ds_read_tr names the gfx950 ds_read_tr16_b64). It ships with
 * the GFX12.5 memory path, so a wave32 target with TDM stands in for it, as in
 * direct_dgrad_wmma; the WMMA 16x16x32 atom is checked separately. Python:
 * _WGRAD_WAVE32_TARGET_WHY / _wgrad_wave32_target_ok. */
#define ROCKE_WGRAD_WAVE32_TARGET_WHY \
    "%s needs a wave32 target with TDM and ds_load_tr16_b128 (got %s)"
/* fp32 / tf32 storage reads its operands with ds_read_b32 gathers, which only
 * the wave64 MFMA path implements; every wave32 variant (plain,
 * image-per-block, small-C) stages 16-bit tiles for ds_load_tr16_b128.
 * Python: _WGRAD_F32_WAVE32_WHY. */
#define ROCKE_WGRAD_F32_WAVE32_WHY                                             \
    "fp32-storage direct wgrad is wave64 only: the wave32 WMMA variants read " \
    "16-bit tiles through ds_load_tr16_b128 (got dtype=%s)"
static bool rocke_wgrad_wave32_target_ok(const rocke_archtarget_t* target)
{
    return target->wave_size == 32 && target->memory.has_tdm;
}

/* _wgrad_image_reason(spec): why the image-per-block / register-blocking knobs
 * cannot be honoured. Writes the reason and returns true when they cannot. */
static bool rocke_wgrad_image_reason(const rocke_direct_conv_wgrad_spec_t* spec,
                                     char* reason,
                                     size_t reason_cap)
{
    const rocke_direct_conv_problem_t* p = &spec->problem;
    bool blocked;
    long regs;
    int n_waves;

#define ROCKE_WGRAD_IMG_WHY(...)                                 \
    do                                                           \
    {                                                            \
        rocke_spec_set_reasonf(reason, reason_cap, __VA_ARGS__); \
        return true;                                             \
    } while(0)

    if(spec->wave_tiles_k < 1 || spec->wave_tiles_c < 1)
    {
        ROCKE_WGRAD_IMG_WHY("wave_tiles_k and wave_tiles_c must be >= 1 (got %d, %d)",
                            spec->wave_tiles_k,
                            spec->wave_tiles_c);
    }
    if(spec->sub_steps != 1 || spec->vec_x || spec->uniform_wave)
    {
        ROCKE_WGRAD_IMG_WHY("sub_steps / vec_x / uniform_wave need small_c=True (got sub_steps=%d, "
                            "vec_x=%d, uniform_wave=%s)",
                            spec->sub_steps,
                            spec->vec_x,
                            spec->uniform_wave ? "True" : "False");
    }
    if(spec->small_k)
    {
        ROCKE_WGRAD_IMG_WHY("small_k needs small_c=True");
    }
    blocked = spec->wave_tiles_k > 1 || spec->wave_tiles_c > 1;
    if(!spec->image_per_block)
    {
        if(blocked)
        {
            ROCKE_WGRAD_IMG_WHY(
                "wave_tiles_k / wave_tiles_c > 1 need image_per_block=True (got %d, %d)",
                spec->wave_tiles_k,
                spec->wave_tiles_c);
        }
        if(spec->rows_per_sync != 1)
        {
            ROCKE_WGRAD_IMG_WHY("rows_per_sync > 1 needs image_per_block=True (got %d)",
                                spec->rows_per_sync);
        }
        if(spec->row_blocks != 1)
        {
            ROCKE_WGRAD_IMG_WHY("row_blocks > 1 needs image_per_block=True (got %d)",
                                spec->row_blocks);
        }
        if(spec->tdm_stages)
        {
            ROCKE_WGRAD_IMG_WHY("tdm_stages needs image_per_block=True (got %d)", spec->tdm_stages);
        }
        if(spec->ws_replicas != 1)
        {
            ROCKE_WGRAD_IMG_WHY("ws_replicas > 1 needs image_per_block=True (got %d)",
                                spec->ws_replicas);
        }
        if(spec->lds_epilogue)
        {
            ROCKE_WGRAD_IMG_WHY("lds_epilogue needs image_per_block=True");
        }
        return false;
    }
    if(spec->ws_replicas < 1)
    {
        ROCKE_WGRAD_IMG_WHY("ws_replicas must be >= 1 (got %d)", spec->ws_replicas);
    }
    if(spec->lds_epilogue)
    {
        const long epi_bytes = 4L * rocke_direct_conv_wgrad_block_k(spec) * p->KH * p->KW
                               * (rocke_direct_conv_wgrad_block_c(spec) + ROCKE_WGRAD_LDS_EPI_PAD);
        if(epi_bytes > ROCKE_WGRAD_LDS_EPI_MAX_BYTES)
        {
            ROCKE_WGRAD_IMG_WHY("lds_epilogue stages %ld B of dW in LDS (> %d)",
                                epi_bytes,
                                ROCKE_WGRAD_LDS_EPI_MAX_BYTES);
        }
    }
    if(spec->row_blocks < 1)
    {
        ROCKE_WGRAD_IMG_WHY("row_blocks must be >= 1 (got %d)", spec->row_blocks);
    }
    if(spec->tdm_stages
       && !(2 <= spec->tdm_stages && spec->tdm_stages <= ROCKE_WGRAD_TDM_MAX_STAGES))
    {
        ROCKE_WGRAD_IMG_WHY(
            "tdm_stages must be 0 or 2..%d (got %d)", ROCKE_WGRAD_TDM_MAX_STAGES, spec->tdm_stages);
    }
    n_waves = spec->waves_k * spec->waves_c;
    if(spec->tdm_stages > 2 && n_waves < 2 * spec->rows_per_sync)
    {
        ROCKE_WGRAD_IMG_WHY("tdm_stages > 2 needs a wave per TDM transfer of a step "
                            "(%d), got %d waves",
                            2 * spec->rows_per_sync,
                            n_waves);
    }
    if(spec->rows_per_sync != 1 && spec->rows_per_sync != p->KH)
    {
        ROCKE_WGRAD_IMG_WHY(
            "rows_per_sync must be 1 or KH=%d (got %d)", p->KH, spec->rows_per_sync);
    }
    if(spec->wave_size != 32)
    {
        ROCKE_WGRAD_IMG_WHY(
            "image_per_block is implemented for wave32 (gfx1250) only (got wave_size=%d)",
            spec->wave_size);
    }
    if(spec->waves_q != 1)
    {
        ROCKE_WGRAD_IMG_WHY(
            "image_per_block walks every wo tile itself; waves_q must be 1 (got %d)",
            spec->waves_q);
    }
    regs = 8L
           * ((long)p->KH * p->KW * spec->wave_tiles_k * spec->wave_tiles_c
              + (long)p->KH * spec->wave_tiles_k
              + (long)spec->rows_per_sync * p->KW * spec->wave_tiles_c);
    if(regs > ROCKE_WGRAD_IMG_VGPR_BUDGET)
    {
        ROCKE_WGRAD_IMG_WHY("image_per_block body needs ~%ld VGPRs for accumulators and "
                            "fragments (> %d)",
                            regs,
                            ROCKE_WGRAD_IMG_VGPR_BUDGET);
    }
    return false;

#undef ROCKE_WGRAD_IMG_WHY
}

/* Small-C register budget (f32 accumulators, 8 VGPRs per 16x16 tile) and
 * staging-depth cap. Python: _WGRAD_SMALL_C_ACC_BUDGET /
 * _WGRAD_SMALL_C_MAX_SUB_STEPS. */
#define ROCKE_WGRAD_SMALL_C_ACC_BUDGET 128
#define ROCKE_WGRAD_SMALL_C_MAX_SUB_STEPS 8
/* Small-C uniform_wave spill limit. Python: _WGRAD_SMALL_C_UNIFORM_MAX_WAVES. */
#define ROCKE_WGRAD_SMALL_C_UNIFORM_MAX_WAVES 8

/* _wgrad_small_c_reason(spec): why a small_c spec cannot be built. Writes the
 * reason and returns true when it cannot. */
static bool rocke_wgrad_small_c_reason(const rocke_direct_conv_wgrad_spec_t* spec,
                                       char* reason,
                                       size_t reason_cap)
{
    const rocke_direct_conv_problem_t* p = &spec->problem;
    int acc, waves, tiles;

#define ROCKE_WGRAD_SC_WHY(...)                                  \
    do                                                           \
    {                                                            \
        rocke_spec_set_reasonf(reason, reason_cap, __VA_ARGS__); \
        return true;                                             \
    } while(0)

    if(spec->image_per_block)
    {
        ROCKE_WGRAD_SC_WHY("small_c and image_per_block are separate variants");
    }
    if(spec->wave_size != 32)
    {
        ROCKE_WGRAD_SC_WHY("small_c is implemented for wave32 (gfx1250) only (got wave_size=%d)",
                           spec->wave_size);
    }
    if(spec->mfma_k != 32)
    {
        ROCKE_WGRAD_SC_WHY(ROCKE_WGRAD_WAVE32_MK_WHY, spec->mfma_k);
    }
    if(p->groups != 1)
    {
        ROCKE_WGRAD_SC_WHY("small_c needs groups=1 (got %d)", p->groups);
    }
    if(p->cpg < 1 || p->kpg < 1)
    {
        ROCKE_WGRAD_SC_WHY(
            "small_c needs cpg >= 1 and kpg >= 1 (got cpg %d, kpg %d)", p->cpg, p->kpg);
    }
    if(spec->small_k)
    {
        int pad_w = rocke_direct_conv_problem_pad_w(p);
        if(p->stride != 1)
        {
            ROCKE_WGRAD_SC_WHY("small_k swaps X and dY, which needs stride 1 (got %d)", p->stride);
        }
        if(p->KH != p->KW || pad_w != p->PAD)
        {
            ROCKE_WGRAD_SC_WHY("small_k needs a square filter and one padding "
                               "(got %dx%d, PAD %d, pad_w %d)",
                               p->KH,
                               p->KW,
                               p->PAD,
                               pad_w);
        }
        if(!(0 <= p->PAD && p->PAD <= p->KH - 1))
        {
            ROCKE_WGRAD_SC_WHY(
                "small_k needs 0 <= PAD <= KH - 1 (got PAD %d, KH %d)", p->PAD, p->KH);
        }
        if(p->cpg % 8)
        {
            ROCKE_WGRAD_SC_WHY(
                "small_k loads X as 8-channel vectors; cpg must be a multiple of 8 (got %d)",
                p->cpg);
        }
    }
    else if(p->kpg % 8)
    {
        ROCKE_WGRAD_SC_WHY(
            "small_c loads dY as 8-channel vectors; kpg must be a multiple of 8 (got %d)", p->kpg);
    }
    if(p->KH < 1 || p->KW < 1)
    {
        ROCKE_WGRAD_SC_WHY("KH and KW must be >= 1 (got %d, %d)", p->KH, p->KW);
    }
    if(spec->wave_tile_k != 16 || spec->wave_tile_c != 16)
    {
        ROCKE_WGRAD_SC_WHY("wave_tile_k and wave_tile_c must be 16 (got %d, %d)",
                           spec->wave_tile_k,
                           spec->wave_tile_c);
    }
    if(spec->waves_k < 1 || spec->waves_c < 1)
    {
        ROCKE_WGRAD_SC_WHY(
            "waves_k and waves_c must be >= 1 (got %d, %d)", spec->waves_k, spec->waves_c);
    }
    if(spec->waves_k * spec->waves_c > 16)
    {
        ROCKE_WGRAD_SC_WHY("waves_k * waves_c must be <= 16 (got %d * %d = %d)",
                           spec->waves_k,
                           spec->waves_c,
                           spec->waves_k * spec->waves_c);
    }
    if(spec->waves_q != 1)
    {
        ROCKE_WGRAD_SC_WHY("small_c walks its pixel range itself; waves_q must be 1 (got %d)",
                           spec->waves_q);
    }
    if(spec->wave_tiles_k < 1 || spec->wave_tiles_c < 1)
    {
        ROCKE_WGRAD_SC_WHY("wave_tiles_k and wave_tiles_c must be >= 1 (got %d, %d)",
                           spec->wave_tiles_k,
                           spec->wave_tiles_c);
    }
    if(spec->rows_per_sync != 1 || spec->tdm_stages || spec->lds_epilogue)
    {
        ROCKE_WGRAD_SC_WHY("rows_per_sync / tdm_stages / lds_epilogue are image_per_block knobs "
                           "(got rows_per_sync=%d, tdm_stages=%d, lds_epilogue=%s)",
                           spec->rows_per_sync,
                           spec->tdm_stages,
                           spec->lds_epilogue ? "True" : "False");
    }
    if(spec->runtime_channels)
    {
        ROCKE_WGRAD_SC_WHY("small_c bakes its channel counts; runtime_channels is not supported");
    }
    if(spec->row_blocks < 1)
    {
        ROCKE_WGRAD_SC_WHY("row_blocks must be >= 1 (got %d)", spec->row_blocks);
    }
    if(spec->ws_replicas < 1)
    {
        ROCKE_WGRAD_SC_WHY("ws_replicas must be >= 1 (got %d)", spec->ws_replicas);
    }
    if(spec->sub_steps < 1 || spec->sub_steps > ROCKE_WGRAD_SMALL_C_MAX_SUB_STEPS)
    {
        ROCKE_WGRAD_SC_WHY("sub_steps must be in 1..%d (got %d)",
                           ROCKE_WGRAD_SMALL_C_MAX_SUB_STEPS,
                           spec->sub_steps);
    }
    if(spec->vec_x != 0 && spec->vec_x != 4 && spec->vec_x != 8)
    {
        ROCKE_WGRAD_SC_WHY("vec_x must be 0, 4 or 8 (got %d)", spec->vec_x);
    }
    acc = 8 * spec->wave_tiles_k * spec->wave_tiles_c;
    if(acc > ROCKE_WGRAD_SMALL_C_ACC_BUDGET)
    {
        ROCKE_WGRAD_SC_WHY(
            "small_c accumulators need %d VGPRs (> %d)", acc, ROCKE_WGRAD_SMALL_C_ACC_BUDGET);
    }
    waves = spec->waves_k * spec->waves_c;
    tiles = spec->wave_tiles_k * spec->wave_tiles_c;
    if(spec->uniform_wave && waves > ROCKE_WGRAD_SMALL_C_UNIFORM_MAX_WAVES && spec->vec_x == 4
       && spec->sub_steps >= 4 && tiles >= 4)
    {
        ROCKE_WGRAD_SC_WHY("uniform_wave with more than %d waves, vec_x=4, sub_steps >= 4 and >= 4 "
                           "wave tiles spills SGPRs into VGPR lanes and returns an all-zero dW "
                           "(got %d waves, sub_steps=%d, %d wave tiles)",
                           ROCKE_WGRAD_SMALL_C_UNIFORM_MAX_WAVES,
                           waves,
                           spec->sub_steps,
                           tiles);
    }
    return false;

#undef ROCKE_WGRAD_SC_WHY
}

rocke_direct_conv_wgrad_spec_t rocke_direct_conv_wgrad_spec_default(void)
{
    rocke_direct_conv_wgrad_spec_t spec;
    memset(&spec, 0, sizeof(spec));
    spec.problem = rocke_direct_conv_problem_default();
    spec.name = "direct_conv_wgrad";
    spec.wave_tile_k = 16;
    spec.wave_tile_c = 16;
    spec.waves_k = 1;
    spec.waves_c = 1;
    spec.waves_q = 1;
    spec.wave_size = 64;
    spec.ho_per_block = 4;
    spec.mfma_k = 32;
    spec.image_per_block = 0;
    spec.wave_tiles_k = 1;
    spec.wave_tiles_c = 1;
    spec.rows_per_sync = 1;
    spec.row_blocks = 1;
    spec.tdm_stages = 0;
    spec.ws_replicas = 1;
    spec.lds_epilogue = 0;
    spec.small_c = 0;
    spec.sub_steps = 1;
    spec.vec_x = 0;
    spec.uniform_wave = 0;
    spec.small_k = 0;
    return spec;
}

int rocke_direct_conv_wgrad_sc_cpg(const rocke_direct_conv_wgrad_spec_t* spec)
{
    return spec->small_k ? spec->problem.kpg : spec->problem.cpg;
}

int rocke_direct_conv_wgrad_sc_kpg(const rocke_direct_conv_wgrad_spec_t* spec)
{
    return spec->small_k ? spec->problem.cpg : spec->problem.kpg;
}

int rocke_direct_conv_wgrad_sc_pad(const rocke_direct_conv_wgrad_spec_t* spec)
{
    const rocke_direct_conv_problem_t* p = &spec->problem;
    return spec->small_k ? p->KH - 1 - p->PAD : p->PAD;
}

int rocke_direct_conv_wgrad_small_c_run(const rocke_direct_conv_wgrad_spec_t* spec)
{
    int run = spec->problem.KW * rocke_direct_conv_wgrad_sc_cpg(spec);
    if(spec->vec_x)
        return (run + spec->vec_x - 1) / spec->vec_x * spec->vec_x;
    return run;
}

int rocke_direct_conv_wgrad_small_c_n(const rocke_direct_conv_wgrad_spec_t* spec)
{
    return spec->problem.KH * rocke_direct_conv_wgrad_small_c_run(spec);
}

int rocke_direct_conv_wgrad_block_k(const rocke_direct_conv_wgrad_spec_t* spec)
{
    return spec->waves_k * spec->wave_tile_k * spec->wave_tiles_k;
}

int rocke_direct_conv_wgrad_block_c(const rocke_direct_conv_wgrad_spec_t* spec)
{
    return spec->waves_c * spec->wave_tile_c * spec->wave_tiles_c;
}

int rocke_direct_conv_wgrad_threads_per_block(const rocke_direct_conv_wgrad_spec_t* spec)
{
    return spec->waves_k * spec->waves_c * spec->waves_q * spec->wave_size;
}

int rocke_direct_conv_wgrad_wo_block(const rocke_direct_conv_wgrad_spec_t* spec)
{
    return spec->mfma_k;
}

int rocke_direct_conv_wgrad_n_ho_blocks(const rocke_direct_conv_wgrad_spec_t* spec)
{
    /* INPUT height: the builder decodes `by` as an input-row block
     * (hi_block_start = by * HPB) and the row loop walks hi. Mirrors
     * DirectConvWgradSpec.n_ho_blocks. One block per image under
     * image_per_block (row_blocks of them): the workgroup walks every row
     * of its block itself. */
    if(spec->image_per_block || spec->small_c)
        return spec->row_blocks;
    return (spec->problem.H + spec->ho_per_block - 1) / spec->ho_per_block;
}

int rocke_direct_conv_wgrad_n_wo_tiles(const rocke_direct_conv_wgrad_spec_t* spec)
{
    int Wo = (int)rocke_direct_conv_problem_Wo(&spec->problem);
    int wo_block = rocke_direct_conv_wgrad_wo_block(spec);
    return (Wo + wo_block - 1) / wo_block;
}

int rocke_direct_conv_wgrad_n_q_blocks(const rocke_direct_conv_wgrad_spec_t* spec)
{
    int n_wo_tiles;
    if(spec->image_per_block || spec->small_c)
        return 1;
    n_wo_tiles = rocke_direct_conv_wgrad_n_wo_tiles(spec);
    return (n_wo_tiles + spec->waves_q - 1) / spec->waves_q;
}

rocke_status_t rocke_direct_conv_wgrad_kernel_name(const rocke_direct_conv_wgrad_spec_t* spec,
                                                   char* out,
                                                   size_t out_cap)
{
    char prob_short[128];
    const char* parts[5];
    char bk_buf[24];
    char bc_buf[24];
    char hpb_buf[24];
    char mk_buf[24];
    const char* flag_names[19];
    int flag_on[19];
    char tk_buf[24];
    char tc_buf[24];
    char rps_buf[24];
    char rb_buf[24];
    char tdm_buf[24];
    char wsr_buf[24];
    char ss_buf[24];
    char vx_buf[24];
    const char* dtype;
    int nf = 0;

    if(spec == NULL || out == NULL || out_cap == 0)
    {
        return ROCKE_ERR_VALUE;
    }
    if(rocke_direct_conv_problem_short(&spec->problem, prob_short, sizeof(prob_short)) != ROCKE_OK)
    {
        return ROCKE_ERR_VALUE;
    }
    snprintf(bk_buf, sizeof(bk_buf), "bk%d", rocke_direct_conv_wgrad_block_k(spec));
    snprintf(bc_buf, sizeof(bc_buf), "bc%d", rocke_direct_conv_wgrad_block_c(spec));
    snprintf(hpb_buf, sizeof(hpb_buf), "hpb%d", spec->ho_per_block);
    snprintf(mk_buf, sizeof(mk_buf), "mk%d", spec->mfma_k);
    snprintf(tk_buf, sizeof(tk_buf), "tk%d", spec->wave_tiles_k);
    snprintf(tc_buf, sizeof(tc_buf), "tc%d", spec->wave_tiles_c);
    snprintf(rps_buf, sizeof(rps_buf), "rps%d", spec->rows_per_sync);
    snprintf(rb_buf, sizeof(rb_buf), "rb%d", spec->row_blocks);
    snprintf(tdm_buf, sizeof(tdm_buf), "tdm%d", spec->tdm_stages);
    snprintf(wsr_buf, sizeof(wsr_buf), "wsr%d", spec->ws_replicas);
    snprintf(ss_buf, sizeof(ss_buf), "ss%d", spec->sub_steps);
    snprintf(vx_buf, sizeof(vx_buf), "vx%d", spec->vec_x);
    parts[0] = prob_short;
    parts[1] = bk_buf;
    parts[2] = bc_buf;
    parts[3] = hpb_buf;
    parts[4] = mk_buf;
    /* Python: flags={"wq": waves_q} if waves_q > 1 else {}, then w32, img,
     * tk<n>, tc<n>, rps<n>, rb<n>, tdm<n>, wsr<n>, ldsepi, sc, sk, ss<n>, vx<n>, uw, bf16 and
     * rtc, each only when set.
     * kernel_name_join appends the NAME (not the value) for a truthy entry, so
     * a false entry and an absent one name the same kernel. Order matches the
     * Python dict's insertion order. */
    dtype = spec->problem.dtype ? spec->problem.dtype : "fp16";
    flag_names[nf] = "wq";
    flag_on[nf++] = (spec->waves_q > 1) ? 1 : 0;
    flag_names[nf] = "w32";
    flag_on[nf++] = (spec->wave_size == 32) ? 1 : 0;
    flag_names[nf] = "img";
    flag_on[nf++] = spec->image_per_block ? 1 : 0;
    flag_names[nf] = tk_buf;
    flag_on[nf++] = (spec->wave_tiles_k > 1) ? 1 : 0;
    flag_names[nf] = tc_buf;
    flag_on[nf++] = (spec->wave_tiles_c > 1) ? 1 : 0;
    flag_names[nf] = rps_buf;
    flag_on[nf++] = (spec->rows_per_sync > 1) ? 1 : 0;
    flag_names[nf] = rb_buf;
    flag_on[nf++] = (spec->row_blocks > 1) ? 1 : 0;
    flag_names[nf] = tdm_buf;
    flag_on[nf++] = spec->tdm_stages ? 1 : 0;
    flag_names[nf] = wsr_buf;
    flag_on[nf++] = (spec->ws_replicas > 1) ? 1 : 0;
    flag_names[nf] = "ldsepi";
    flag_on[nf++] = spec->lds_epilogue ? 1 : 0;
    flag_names[nf] = "sc";
    flag_on[nf++] = spec->small_c ? 1 : 0;
    flag_names[nf] = "sk";
    flag_on[nf++] = spec->small_k ? 1 : 0;
    flag_names[nf] = ss_buf;
    flag_on[nf++] = (spec->sub_steps > 1) ? 1 : 0;
    flag_names[nf] = vx_buf;
    flag_on[nf++] = spec->vec_x ? 1 : 0;
    flag_names[nf] = "uw";
    flag_on[nf++] = spec->uniform_wave ? 1 : 0;
    flag_names[nf] = "bf16";
    flag_on[nf++] = (strcmp(dtype, "bf16") == 0) ? 1 : 0;
    /* fp32 storage: exact fp32 MFMAs ("f32") or TF32 operands ("tf32"). */
    flag_names[nf] = "f32";
    flag_names[nf + 1] = "tf32";
    rocke_dconv_mfma_dtype_flags(dtype, &flag_on[nf], &flag_on[nf + 1]);
    nf += 2;
    flag_names[nf] = "rtc";
    flag_on[nf++] = spec->runtime_channels ? 1 : 0;
    return rocke_kernel_name_join(
        spec->name, parts, 5, flag_names, flag_on, nf, out, out_cap, NULL);
}

rocke_status_t rocke_direct_conv_wgrad_validate(const rocke_direct_conv_wgrad_spec_t* spec,
                                                char* reason,
                                                size_t reason_cap)
{
    const rocke_direct_conv_problem_t* p;

#define ROCKE_DCONV_WGRAD_RAISE(...)                             \
    do                                                           \
    {                                                            \
        rocke_spec_set_reasonf(reason, reason_cap, __VA_ARGS__); \
        return ROCKE_ERR_VALUE;                                  \
    } while(0)

    if(spec == NULL)
    {
        return ROCKE_ERR_VALUE;
    }
    p = &spec->problem;
    /* if p.dtype not in ("fp16", "bf16"): raise ValueError(...) */
    {
        const char* dt = p->dtype ? p->dtype : "fp16";
        if(rocke_dconv_storage_dtype(dt) == NULL)
        {
            ROCKE_DCONV_WGRAD_RAISE("DirectConvWgradSpec: unsupported dtype '%s'", dt);
        }
    }
    if(spec->small_c)
    {
        if(rocke_wgrad_small_c_reason(spec, reason, reason_cap))
        {
            return ROCKE_ERR_VALUE;
        }
        rocke_spec_set_reason(reason, reason_cap, "ok");
        return ROCKE_OK;
    }
    if(p->kpg < spec->wave_tile_k)
    {
        ROCKE_DCONV_WGRAD_RAISE("kpg %d must be >= wave_tile_k %d", p->kpg, spec->wave_tile_k);
    }
    if(p->cpg < spec->wave_tile_c)
    {
        ROCKE_DCONV_WGRAD_RAISE("cpg %d must be >= wave_tile_c %d", p->cpg, spec->wave_tile_c);
    }
    if(spec->wave_tile_k != 16)
    {
        ROCKE_DCONV_WGRAD_RAISE("wave_tile_k must be 16");
    }
    if(spec->wave_tile_c != 16)
    {
        ROCKE_DCONV_WGRAD_RAISE("wave_tile_c must be 16");
    }
    if(p->KH < 1 || p->KH > ROCKE_DCONV_WGRAD_MAX_KH)
    {
        ROCKE_DCONV_WGRAD_RAISE("KH must be in 1..%d (got %d)", ROCKE_DCONV_WGRAD_MAX_KH, p->KH);
    }
    if(p->KW < 1 || p->KW > ROCKE_DCONV_WGRAD_MAX_KW)
    {
        ROCKE_DCONV_WGRAD_RAISE("KW must be in 1..%d (got %d)", ROCKE_DCONV_WGRAD_MAX_KW, p->KW);
    }
    /* Checked before the product: waves_k=0 would sail through
     * `waves_k * waves_c <= 16` and then divide by a zero block_k. */
    if(spec->waves_k < 1)
    {
        ROCKE_DCONV_WGRAD_RAISE("waves_k must be >= 1");
    }
    if(spec->waves_c < 1)
    {
        ROCKE_DCONV_WGRAD_RAISE("waves_c must be >= 1");
    }
    if(spec->waves_k * spec->waves_c > 16)
    {
        ROCKE_DCONV_WGRAD_RAISE("waves_k * waves_c must be <= 16");
    }
    if(spec->waves_q < 1)
    {
        ROCKE_DCONV_WGRAD_RAISE("waves_q must be >= 1");
    }
    if(spec->wave_size != 64 && spec->wave_size != 32)
    {
        ROCKE_DCONV_WGRAD_RAISE(ROCKE_WGRAD_WAVE_WHY, spec->wave_size);
    }
    if(spec->wave_size == 32 && spec->mfma_k != 32)
    {
        ROCKE_DCONV_WGRAD_RAISE(ROCKE_WGRAD_WAVE32_MK_WHY, spec->mfma_k);
    }
    if(spec->ho_per_block <= 0)
    {
        ROCKE_DCONV_WGRAD_RAISE("ho_per_block must be > 0");
    }
    if(spec->mfma_k != 16 && spec->mfma_k != 32)
    {
        ROCKE_DCONV_WGRAD_RAISE("mfma_k must be 16 or 32 (got %d)", spec->mfma_k);
    }
    if(p->stride != 1)
    {
        ROCKE_DCONV_WGRAD_RAISE(ROCKE_WGRAD_STRIDE_WHY, p->stride);
    }
    if(rocke_wgrad_image_reason(spec, reason, reason_cap))
    {
        return ROCKE_ERR_VALUE;
    }
    rocke_spec_set_reason(reason, reason_cap, "ok");
    return ROCKE_OK;

#undef ROCKE_DCONV_WGRAD_RAISE
}

bool rocke_direct_conv_wgrad_is_valid_spec(const rocke_direct_conv_wgrad_spec_t* spec,
                                           const char* arch,
                                           char* reason,
                                           size_t reason_cap)
{
    const rocke_archtarget_t* target;
    const rocke_arch_mma_catalog_t* mma;
    const rocke_direct_conv_problem_t* p;

    if(spec == NULL)
    {
        ROCKE_SPEC_FAIL(reason, reason_cap, "spec is NULL");
    }
    if(arch == NULL)
    {
        arch = "gfx950";
    }
    if(rocke_direct_channel_totals_reason(&spec->problem, reason, reason_cap))
        return false;
    target = rocke_archtarget_from_gfx(arch);
    if(target == NULL)
    {
        rocke_set_unknown_arch_reason(reason, reason_cap, arch);
        return false;
    }
    p = &spec->problem;
    {
        char dil_why[256];
        if(rocke_direct_dilation_reason(p, dil_why, sizeof dil_why))
        {
            if(reason != NULL && reason_cap > 0)
                snprintf(reason, reason_cap, "%s", dil_why);
            return false;
        }
    }
    {
        const char* dt = p->dtype ? p->dtype : "fp16";
        if(rocke_dconv_storage_dtype(dt) == NULL)
        {
            ROCKE_SPEC_FAIL(reason,
                            reason_cap,
                            "unsupported dtype '%s'; expected " ROCKE_DCONV_STORAGE_DTYPES,
                            dt);
        }
        if(rocke_dconv_is_f32_storage(dt)
           && (spec->wave_size == 32 || spec->small_c || spec->image_per_block))
        {
            ROCKE_SPEC_FAIL(reason, reason_cap, ROCKE_WGRAD_F32_WAVE32_WHY, dt);
        }
    }
    if(spec->small_c)
    {
        const char* ab = (p->dtype && strcmp(p->dtype, "bf16") == 0) ? "bf16" : "f16";
        if(rocke_wgrad_small_c_reason(spec, reason, reason_cap))
        {
            return false;
        }
        if(!rocke_wgrad_wave32_target_ok(target) || spec->wave_size != target->wave_size)
        {
            ROCKE_SPEC_FAIL(
                reason, reason_cap, ROCKE_WGRAD_WAVE32_TARGET_WHY, "small_c direct wgrad", arch);
        }
        if(rocke_direct_conv_wgrad_threads_per_block(spec)
           > rocke_archtarget_max_threads_per_block(target))
        {
            ROCKE_SPEC_FAIL(reason,
                            reason_cap,
                            "threads_per_block %d > %d (hardware cap) on %s",
                            rocke_direct_conv_wgrad_threads_per_block(spec),
                            rocke_archtarget_max_threads_per_block(target),
                            arch);
        }
        if(!rocke_mma_catalog_has_shape(
               rocke_archtarget_mma(target), "wmma", ab, ab, "fp32", 16, 16, 32))
        {
            ROCKE_SPEC_FAIL(reason, reason_cap, "missing wmma 16x16x32 %s on %s", ab, arch);
        }
        rocke_spec_set_reason(reason, reason_cap, "ok");
        return true;
    }
    if(p->kpg < spec->wave_tile_k)
    {
        ROCKE_SPEC_FAIL(
            reason, reason_cap, "kpg %d must be >= wave_tile_k %d", p->kpg, spec->wave_tile_k);
    }
    if(p->cpg < spec->wave_tile_c)
    {
        ROCKE_SPEC_FAIL(
            reason, reason_cap, "cpg %d must be >= wave_tile_c %d", p->cpg, spec->wave_tile_c);
    }
    if(spec->wave_tile_k != 16 || spec->wave_tile_c != 16)
    {
        ROCKE_SPEC_FAIL(reason, reason_cap, "wave_tile_k and wave_tile_c must be 16");
    }
    if(p->KH < 1 || p->KH > ROCKE_DCONV_WGRAD_MAX_KH)
    {
        ROCKE_SPEC_FAIL(
            reason, reason_cap, "KH must be in 1..%d (got %d)", ROCKE_DCONV_WGRAD_MAX_KH, p->KH);
    }
    if(p->KW < 1 || p->KW > ROCKE_DCONV_WGRAD_MAX_KW)
    {
        ROCKE_SPEC_FAIL(
            reason, reason_cap, "KW must be in 1..%d (got %d)", ROCKE_DCONV_WGRAD_MAX_KW, p->KW);
    }
    if(spec->waves_k < 1)
    {
        ROCKE_SPEC_FAIL(reason, reason_cap, "waves_k must be >= 1");
    }
    if(spec->waves_c < 1)
    {
        ROCKE_SPEC_FAIL(reason, reason_cap, "waves_c must be >= 1");
    }
    if(spec->waves_k * spec->waves_c > 16)
    {
        ROCKE_SPEC_FAIL(reason, reason_cap, "waves_k * waves_c must be <= 16");
    }
    if(spec->waves_q < 1)
    {
        ROCKE_SPEC_FAIL(reason, reason_cap, "waves_q must be >= 1");
    }
    if(spec->wave_size != target->wave_size)
    {
        ROCKE_SPEC_FAIL(reason,
                        reason_cap,
                        "wave_size %d does not match the %s wave size %d",
                        spec->wave_size,
                        arch,
                        target->wave_size);
    }
    if(spec->wave_size != 64 && spec->wave_size != 32)
    {
        ROCKE_SPEC_FAIL(reason, reason_cap, ROCKE_WGRAD_WAVE_WHY, spec->wave_size);
    }
    if(spec->wave_size == 32 && spec->mfma_k != 32)
    {
        ROCKE_SPEC_FAIL(reason, reason_cap, ROCKE_WGRAD_WAVE32_MK_WHY, spec->mfma_k);
    }
    if(rocke_direct_conv_wgrad_threads_per_block(spec)
       > rocke_archtarget_max_threads_per_block(target))
    {
        ROCKE_SPEC_FAIL(reason,
                        reason_cap,
                        "threads_per_block %d > %d (hardware cap) on %s",
                        rocke_direct_conv_wgrad_threads_per_block(spec),
                        rocke_archtarget_max_threads_per_block(target),
                        arch);
    }
    if(spec->ho_per_block <= 0)
    {
        ROCKE_SPEC_FAIL(reason, reason_cap, "ho_per_block must be > 0");
    }
    if(spec->mfma_k != 16 && spec->mfma_k != 32)
    {
        ROCKE_SPEC_FAIL(reason, reason_cap, "mfma_k must be 16 or 32 (got %d)", spec->mfma_k);
    }
    if(p->stride != 1)
    {
        ROCKE_SPEC_FAIL(reason, reason_cap, ROCKE_WGRAD_STRIDE_WHY, p->stride);
    }
    if(rocke_wgrad_image_reason(spec, reason, reason_cap))
    {
        return false;
    }
    if(rocke_dconv_is_f32_storage(p->dtype))
    {
        /* fp32 / tf32: the operands are gathered with ds_read_b32 (there is
         * no 32-bit transpose read), so only a 16x16 atom the K-contiguous
         * fragment maps onto is needed. */
        rocke_dconv_f32_mma_plan_t plan;
        if(!rocke_dconv_f32_mma_plan(arch, p->dtype, 16, spec->mfma_k / 4, &plan))
            ROCKE_SPEC_FAIL(reason, reason_cap, "no 16x16 %s MMA atom on %s", p->dtype, arch);
        rocke_spec_set_reason(reason, reason_cap, "ok");
        return true;
    }
    mma = rocke_archtarget_mma(target);
    {
        /* ab_dtype: "f16" or "bf16" based on problem.dtype */
        const char* ab = (p->dtype && strcmp(p->dtype, "bf16") == 0) ? "bf16" : "f16";
        if(spec->wave_size == 32)
        {
            /* WMMA 16x16x32 and the ds_load_tr16_b128 transpose read. */
            if(!rocke_wgrad_wave32_target_ok(target))
            {
                ROCKE_SPEC_FAIL(
                    reason, reason_cap, ROCKE_WGRAD_WAVE32_TARGET_WHY, "wave32 direct wgrad", arch);
            }
            if(!rocke_mma_catalog_has_shape(mma, "wmma", ab, ab, "fp32", 16, 16, 32))
            {
                ROCKE_SPEC_FAIL(reason, reason_cap, "missing wmma 16x16x32 %s on %s", ab, arch);
            }
            rocke_spec_set_reason(reason, reason_cap, "ok");
            return true;
        }
        if(!rocke_mma_catalog_has_shape(mma, "mma", ab, ab, "fp32", 16, 16, 16))
        {
            ROCKE_SPEC_FAIL(reason, reason_cap, "missing mfma_f32_16x16x16_%s on %s", ab, arch);
        }
        if(spec->mfma_k == 32
           && !rocke_mma_catalog_has_shape(mma, "mma", ab, ab, "fp32", 16, 16, 32))
        {
            ROCKE_SPEC_FAIL(
                reason, reason_cap, "mfma_k=32 needs mfma_f32_16x16x32_%s, absent on %s", ab, arch);
        }
    }
    if(!target->memory.has_ds_read_tr)
    {
        ROCKE_SPEC_FAIL(reason,
                        reason_cap,
                        "wgrad LDS staging requires ds_read_tr16_b64 (gfx950+), absent on %s",
                        arch);
    }
    rocke_spec_set_reason(reason, reason_cap, "ok");
    return true;
}

/* ===================================================================== *
 *  DirectDepthwiseTiledSpec implementations
 * ===================================================================== */

rocke_direct_depthwise_tiled_spec_t rocke_direct_depthwise_tiled_spec_default(void)
{
    rocke_direct_depthwise_tiled_spec_t spec;
    memset(&spec, 0, sizeof(spec));
    spec.problem = rocke_direct_conv_problem_default();
    spec.name = "direct_depthwise_tiled";
    spec.block_w = 8;
    spec.block_h = 4;
    spec.block_waves = 1;
    spec.unroll_rows = false;
    spec.wave_size = 64;
    spec.dgrad = false;
    spec.cpl = 1;
    return spec;
}

int rocke_direct_depthwise_tiled_threads_per_block(const rocke_direct_depthwise_tiled_spec_t* spec)
{
    return spec->block_waves * spec->wave_size;
}

int rocke_direct_depthwise_tiled_block_ch(const rocke_direct_depthwise_tiled_spec_t* spec)
{
    return spec->block_waves * spec->wave_size * spec->cpl;
}

int rocke_direct_depthwise_tiled_n_cols(const rocke_direct_depthwise_tiled_spec_t* spec)
{
    return (spec->block_w - 1) * spec->problem.stride + spec->problem.KW;
}

int rocke_direct_depthwise_tiled_live_regs(const rocke_direct_depthwise_tiled_spec_t* spec)
{
    return spec->cpl
           * (spec->block_h * spec->block_w
              + spec->block_h * rocke_direct_depthwise_tiled_n_cols(spec) + 2 * spec->problem.KW);
}

int rocke_direct_depthwise_tiled_unrolled_fmas(const rocke_direct_depthwise_tiled_spec_t* spec)
{
    return spec->problem.KH * spec->block_h * spec->block_w * spec->problem.KW;
}

rocke_status_t rocke_direct_depthwise_tiled_kernel_name(
    const rocke_direct_depthwise_tiled_spec_t* spec, char* out, size_t out_cap)
{
    char prob_short[128];
    const char* parts[7];
    char f_buf[32];
    char pad_buf[32];
    char bw_buf[24];
    char bh_buf[24];
    char bwv_buf[24];
    int n_parts = 0;
    int pad_w;
    char cpl_buf[24];

    if(spec == NULL || out == NULL || out_cap == 0)
    {
        return ROCKE_ERR_VALUE;
    }
    if(rocke_direct_conv_problem_short(&spec->problem, prob_short, sizeof(prob_short)) != ROCKE_OK)
    {
        return ROCKE_ERR_VALUE;
    }
    /* kernel_name_join(name, p.short(), f"f{KH}x{KW}",
     *                  f"p{PAD}x{PAD_W}" if PAD_W != PAD else "",
     *                  f"bw{block_w}", f"bh{block_h}", f"bw{block_waves}wv",
     *                  f"cpl{cpl}" if cpl > 1 else "",
     *                  flags={"ur": unroll_rows, "dg": dgrad,
     *                         "bf16": dtype=="bf16"}) */
    snprintf(f_buf, sizeof(f_buf), "f%dx%d", spec->problem.KH, spec->problem.KW);
    snprintf(bw_buf, sizeof(bw_buf), "bw%d", spec->block_w);
    snprintf(bh_buf, sizeof(bh_buf), "bh%d", spec->block_h);
    snprintf(bwv_buf, sizeof(bwv_buf), "bw%dwv", spec->block_waves);
    parts[n_parts++] = prob_short;
    parts[n_parts++] = f_buf;
    /* Only a per-axis padding is named: an equal one keeps its historical name. */
    pad_w = rocke_direct_conv_problem_pad_w(&spec->problem);
    if(pad_w != spec->problem.PAD)
    {
        snprintf(pad_buf, sizeof(pad_buf), "p%dx%d", spec->problem.PAD, pad_w);
        parts[n_parts++] = pad_buf;
    }
    parts[n_parts++] = bw_buf;
    parts[n_parts++] = bh_buf;
    parts[n_parts++] = bwv_buf;
    if(spec->cpl > 1)
    {
        snprintf(cpl_buf, sizeof(cpl_buf), "cpl%d", spec->cpl);
        parts[n_parts++] = cpl_buf;
    }
    {
        /* flags={"ur", "dg", **_scalar_name_flags(dtype)} */
        const char* flag_names[4] = {"ur", "dg", "bf16", "f32"};
        int flag_on[4];
        const char* dt = spec->problem.dtype ? spec->problem.dtype : "fp16";
        flag_on[0] = spec->unroll_rows ? 1 : 0;
        flag_on[1] = spec->dgrad ? 1 : 0;
        flag_on[2] = (strcmp(dt, "bf16") == 0) ? 1 : 0;
        flag_on[3] = rocke_dconv_scalar_f32_flag(dt);
        return rocke_kernel_name_join(
            spec->name, parts, n_parts, flag_names, flag_on, 4, out, out_cap, NULL);
    }
}

rocke_status_t rocke_direct_depthwise_tiled_validate(
    const rocke_direct_depthwise_tiled_spec_t* spec, char* reason, size_t reason_cap)
{
    const rocke_direct_conv_problem_t* p;
    if(spec == NULL)
        return ROCKE_ERR_VALUE;
    p = &spec->problem;
    if(rocke_dconv_dw_tiled_padding_reason(spec, reason, reason_cap))
        return ROCKE_ERR_VALUE;
    {
        const char* dt = p->dtype ? p->dtype : "fp16";
        if(rocke_dconv_scalar_dtype_reason("DirectDepthwiseTiledSpec", dt, reason, reason_cap))
            return ROCKE_ERR_VALUE;
    }
    if(p->cpg != 1 || p->kpg != 1)
    {
        if(reason && reason_cap > 0)
            snprintf(reason,
                     reason_cap,
                     "DirectDepthwiseTiledSpec requires cpg=kpg=1 (got cpg=%d, kpg=%d)",
                     p->cpg,
                     p->kpg);
        return ROCKE_ERR_VALUE;
    }
    if(spec->block_w < 1 || spec->block_h < 1 || spec->block_waves < 1 || spec->wave_size < 1)
    {
        if(reason && reason_cap > 0)
            snprintf(reason,
                     reason_cap,
                     "DirectDepthwiseTiledSpec: block_w, block_h, block_waves and "
                     "wave_size must be positive");
        return ROCKE_ERR_VALUE;
    }
    if(p->stride < 1 || p->PAD < 0)
    {
        if(reason && reason_cap > 0)
            snprintf(reason,
                     reason_cap,
                     "DirectDepthwiseTiledSpec: stride must be >= 1 and PAD >= 0 "
                     "(got stride=%d, PAD=%d)",
                     p->stride,
                     p->PAD);
        return ROCKE_ERR_VALUE;
    }
    {
        const int Ho = rocke_dconv_col__Ho(p);
        const int Wo = rocke_dconv_col__Wo(p);
        if(Ho < 1 || Wo < 1)
        {
            if(reason && reason_cap > 0)
                snprintf(reason,
                         reason_cap,
                         "DirectDepthwiseTiledSpec: filter does not fit the padded input: "
                         "Ho=%d, Wo=%d (H=%d, W=%d, KH=%d, KW=%d, PAD=%d, stride=%d)",
                         Ho,
                         Wo,
                         p->H,
                         p->W,
                         p->KH,
                         p->KW,
                         p->PAD,
                         p->stride);
            return ROCKE_ERR_VALUE;
        }
    }
    rocke_spec_set_reason(reason, reason_cap, "ok");
    return ROCKE_OK;
}

bool rocke_direct_depthwise_tiled_is_valid_spec(const rocke_direct_depthwise_tiled_spec_t* spec,
                                                const char* arch,
                                                char* reason,
                                                size_t reason_cap)
{
    const rocke_archtarget_t* target;
    const rocke_direct_conv_problem_t* p;
    int live, fmas;

    if(spec == NULL)
    {
        rocke_spec_set_reason(reason, reason_cap, "null spec");
        return false;
    }
    if(arch == NULL)
        arch = "gfx950";
    target = rocke_archtarget_from_gfx(arch);
    if(target == NULL)
    {
        rocke_set_unknown_arch_reason(reason, reason_cap, arch);
        return false;
    }
    if(rocke_direct_depthwise_tiled_validate(spec, reason, reason_cap) != ROCKE_OK)
        return false;
    p = &spec->problem;
    {
        char dil_why[256];
        if(rocke_direct_dilation_reason(p, dil_why, sizeof dil_why))
        {
            if(reason != NULL && reason_cap > 0)
                snprintf(reason, reason_cap, "%s", dil_why);
            return false;
        }
    }
    /* The dgrad mode's filter-row loop is a runtime loop with one row
     * register-resident: it is bounded by ROCKE_DCONV_DW_TILED_DGRAD_MAX_K
     * (and the register budget) rather than by the forward filter limit. */
    if(!(spec->dgrad && (p->KH > p->KW ? p->KH : p->KW) <= ROCKE_DCONV_DW_TILED_DGRAD_MAX_K))
    {
        if(p->KH < 1 || p->KH > ROCKE_DCONV_DW_MAX_KH)
        {
            if(reason && reason_cap > 0)
                snprintf(reason,
                         reason_cap,
                         "KH must be in 1..%d (got %d)",
                         ROCKE_DCONV_DW_MAX_KH,
                         p->KH);
            return false;
        }
        if(p->KW < 1 || p->KW > ROCKE_DCONV_DW_MAX_KW)
        {
            if(reason && reason_cap > 0)
                snprintf(reason,
                         reason_cap,
                         "KW must be in 1..%d (got %d)",
                         ROCKE_DCONV_DW_MAX_KW,
                         p->KW);
            return false;
        }
    }
    if(p->stride > p->KH)
    {
        if(reason && reason_cap > 0)
            snprintf(reason,
                     reason_cap,
                     "stride %d > KH %d: some phases see no filter row",
                     p->stride,
                     p->KH);
        return false;
    }
    /* A filter larger than the padded input leaves nothing to compute and a
     * non-positive launch grid. Floored like Python's Ho / Wo (no dilation
     * term: a dilated problem is refused above). */
    {
        const int Ho = rocke_dconv_col__Ho(p);
        const int Wo = rocke_dconv_col__Wo(p);
        if(Ho < 1 || Wo < 1)
        {
            if(reason && reason_cap > 0)
                snprintf(reason,
                         reason_cap,
                         "filter does not fit the padded input: Ho=%d, Wo=%d (H=%d, W=%d, KH=%d, "
                         "KW=%d, PAD=%d, stride=%d)",
                         Ho,
                         Wo,
                         p->H,
                         p->W,
                         p->KH,
                         p->KW,
                         p->PAD,
                         p->stride);
            return false;
        }
    }
    if(spec->wave_size != target->wave_size)
    {
        if(reason && reason_cap > 0)
            snprintf(reason,
                     reason_cap,
                     "wave_size %d != %s wave %d",
                     spec->wave_size,
                     arch,
                     target->wave_size);
        return false;
    }
    if(rocke_direct_depthwise_tiled_threads_per_block(spec)
       > rocke_archtarget_max_threads_per_block(target))
    {
        if(reason && reason_cap > 0)
            snprintf(reason,
                     reason_cap,
                     "threads_per_block %d exceeds arch limit",
                     rocke_direct_depthwise_tiled_threads_per_block(spec));
        return false;
    }
    if(rocke_dconv_depthwise_cpl_reason(spec->cpl, p->groups, p->dtype, reason, reason_cap))
        return false;
    live = rocke_direct_depthwise_tiled_live_regs(spec);
    if(live > ROCKE_DCONV_DW_TILED_REG_BUDGET)
    {
        if(reason && reason_cap > 0)
            snprintf(reason,
                     reason_cap,
                     "~%d live registers per lane exceed the %d-register budget: "
                     "shrink block_h or block_w",
                     live,
                     ROCKE_DCONV_DW_TILED_REG_BUDGET);
        return false;
    }
    fmas = rocke_direct_depthwise_tiled_unrolled_fmas(spec);
    if(spec->unroll_rows && fmas > ROCKE_DCONV_DW_TILED_UNROLL_MAX_FMAS)
    {
        if(reason && reason_cap > 0)
            snprintf(reason,
                     reason_cap,
                     "unrolling the filter-row loop emits %d FMAs (max %d)",
                     fmas,
                     ROCKE_DCONV_DW_TILED_UNROLL_MAX_FMAS);
        return false;
    }
    {
        /* Grid Z = N * ceil(out_h / block_h) (direct_launch_geometry). */
        int out_h = 0;
        int out_w = 0;
        rocke_direct_depthwise_tiled_out_hw(spec, &out_h, &out_w);
        if(rocke_dconv_grid_z_reason(
               (long long)p->N * rocke_ceil_div(out_h, spec->block_h), reason, reason_cap))
            return false;
    }
    rocke_spec_set_reason(reason, reason_cap, "ok");
    return true;
}

/* ===================================================================== *
 *  DirectConvSpec (parametric kernel; also the MFMA dgrad compute pass)
 * ===================================================================== */

/* PRELOAD_WEIGHT_VGPR_BUDGET / DGRAD_WEIGHTS_LDS_BUDGET /
 * XCD_TILES_MIN_ROW_BANDS. */
#define ROCKE_DCONV_GEN_PRELOAD_VGPR_BUDGET 128
#define ROCKE_DCONV_GEN_WEIGHTS_LDS_BUDGET (64 * 1024)
#define ROCKE_DCONV_GEN_XCD_MIN_ROW_BANDS 8
/* Python's ZeroDivisionError text for an int // or % by zero. */
#define ROCKE_DCONV_GEN_ZERO_DIV "integer division or modulo by zero"
#define ROCKE_DCONV_GEN_ZERO_MOD "integer modulo by zero"

rocke_direct_conv_spec_t rocke_direct_conv_spec_default(void)
{
    rocke_direct_conv_spec_t s;
    memset(&s, 0, sizeof(s));
    s.problem = rocke_direct_conv_problem_default();
    s.name = "direct_conv";
    s.block_q = 16;
    s.block_groups = 8;
    s.wave_size = 64;
    s.double_buffer = true;
    s.block_h = 16;
    s.waves_q = 1;
    s.waves_k = 1;
    s.runtime_k_loop = false;
    s.persistent_grid = false;
    s.persistent_rounds = 64;
    s.fold_k32 = false;
    s.runtime_channels = false;
    s.k_atoms = 0;
    s.m_tiles = 0;
    s.preload_weights = false;
    s.dgrad_fused_weights = false;
    s.dgrad_weights_lds = false;
    s.waves_per_eu = 0;
    s.row_guard = false;
    s.prefetch_rows = 0;
    s.lds_only_sync = false;
    s.waves_m = 1;
    s.xcd_tiles = false;
    s.lds_pad = 0;
    s.stage_out = false;
    s.row_exit = false;
    return s;
}

int rocke_direct_conv_threads_per_block(const rocke_direct_conv_spec_t* spec)
{
    return (spec->block_groups * spec->waves_q * spec->waves_k * spec->waves_m) * spec->wave_size;
}

/* The preloads_weights property: every weight fragment is loaded once in the
 * prologue. */
static bool dconv_gen_preloads_weights(const rocke_direct_conv_spec_t* spec)
{
    return spec->waves_k > 1 || spec->preload_weights || spec->dgrad_fused_weights;
}

int rocke_direct_conv_preload_weight_vgprs(const rocke_direct_conv_spec_t* spec)
{
    const rocke_direct_conv_problem_t* p = &spec->problem;
    const long k_atom = spec->fold_k32 ? 32 : 16;
    const long n_k_atoms
        = spec->fold_k32 ? rocke_floor_div(p->cpg, k_atom) : rocke_ceil_div(p->cpg, k_atom);
    /* Each of the waves_m waves of a group keeps only its own M-tiles. */
    const long n_m_tiles = rocke_floor_div(rocke_ceil_div(p->kpg, 16), spec->waves_m);
    /* Fragments of k_atom / 4 elements, counted at storage width: two 16-bit
     * elements or one fp32 element per VGPR. */
    const long frag_bytes = rocke_floor_div(k_atom, 4) * rocke_dconv_elem_bytes(p->dtype);
    return (int)rocke_floor_div((long)p->KH * p->KW * n_k_atoms * n_m_tiles * frag_bytes, 4);
}

/* dgrad_weights_lds_bytes(spec). */
static long dconv_gen_weights_lds_bytes(const rocke_direct_conv_spec_t* spec)
{
    const rocke_direct_conv_problem_t* p = &spec->problem;
    return (long)spec->block_groups * p->cpg * p->KH * p->KW * p->kpg * 2;
}

/* direct_conv_stage_out_stride(spec). */
static long dconv_gen_stage_out_stride(const rocke_direct_conv_spec_t* spec)
{
    return (long)spec->block_groups * spec->problem.kpg + 8;
}

long rocke_direct_conv_lds_bytes(const rocke_direct_conv_spec_t* spec)
{
    const rocke_direct_conv_problem_t* p = &spec->problem;
    const long load_vec = spec->fold_k32 ? 8 : 4;
    const long threads = rocke_direct_conv_threads_per_block(spec);
    const long lds_w = (long)(spec->block_q - 1) * p->stride + p->KW;
    const long num_chunks = lds_w * spec->block_groups * rocke_floor_div(p->cpg, load_vec);
    const long passes = rocke_floor_div(num_chunks + threads - 1, threads);
    /* Row buffers, pads and output tiles hold storage elements. */
    const long eb = rocke_dconv_elem_bytes(p->dtype);
    long stage = passes * threads * load_vec * eb;
    long total;
    if(spec->lds_pad)
    {
        const long cols = rocke_ceil_div(passes * threads,
                                         spec->block_groups * rocke_floor_div(p->cpg, load_vec))
                          + 1;
        stage += cols * spec->lds_pad * eb;
    }
    if(spec->dgrad_weights_lds)
    {
        const long wl_vecs = rocke_floor_div(dconv_gen_weights_lds_bytes(spec), 16);
        const long wl_passes = rocke_floor_div(wl_vecs + threads - 1, threads);
        const long wl = wl_passes * threads * 16;
        total = stage > wl ? stage : wl;
        if(spec->double_buffer)
            total += stage;
    }
    else
        total = stage * (spec->double_buffer ? 2 : 1);
    if(spec->waves_k > 1)
        total += (long)spec->waves_q * spec->waves_k * spec->wave_size * 4 * 4;
    if(spec->stage_out)
        total += 2L * spec->block_q * dconv_gen_stage_out_stride(spec) * eb;
    return total;
}

rocke_status_t
    rocke_direct_conv_kernel_name(const rocke_direct_conv_spec_t* spec, char* out, size_t out_cap)
{
    char short_buf[128];
    char bq_buf[32];
    char bg_buf[32];
    char bh_buf[32];
    char wq_buf[32];
    char wk_buf[32];
    char rtc_buf[64];
    char we_buf[32];
    char pf_buf[32];
    char wm_buf[32];
    char lp_buf[32];
    const char* parts[22];
    const char* dtype;
    rocke_status_t st;

    if(spec == NULL || out == NULL)
        return ROCKE_ERR_VALUE;
    st = rocke_direct_conv_problem_short(&spec->problem, short_buf, sizeof(short_buf));
    if(st != ROCKE_OK)
        return st;
    if(spec->problem.dtype == NULL)
        return ROCKE_ERR_VALUE;
    dtype = spec->problem.dtype;
    snprintf(bq_buf, sizeof(bq_buf), "bq%d", spec->block_q);
    snprintf(bg_buf, sizeof(bg_buf), "bg%d", spec->block_groups);
    bh_buf[0] = '\0';
    if(spec->block_h > 0)
        snprintf(bh_buf, sizeof(bh_buf), "bh%d", spec->block_h);
    wq_buf[0] = '\0';
    if(spec->waves_q > 1)
        snprintf(wq_buf, sizeof(wq_buf), "wq%d", spec->waves_q);
    wk_buf[0] = '\0';
    if(spec->waves_k > 1)
        snprintf(wk_buf, sizeof(wk_buf), "wk%d", spec->waves_k);
    rtc_buf[0] = '\0';
    if(spec->runtime_channels)
        snprintf(rtc_buf, sizeof(rtc_buf), "rtc_ka%d_mt%d", spec->k_atoms, spec->m_tiles);
    we_buf[0] = '\0';
    if(spec->waves_per_eu > 0)
        snprintf(we_buf, sizeof(we_buf), "we%d", spec->waves_per_eu);
    pf_buf[0] = '\0';
    if(spec->prefetch_rows > 1)
        snprintf(pf_buf, sizeof(pf_buf), "pf%d", spec->prefetch_rows);
    wm_buf[0] = '\0';
    if(spec->waves_m > 1)
        snprintf(wm_buf, sizeof(wm_buf), "wm%d", spec->waves_m);
    lp_buf[0] = '\0';
    if(spec->lds_pad > 0)
        snprintf(lp_buf, sizeof(lp_buf), "lp%d", spec->lds_pad);

    /* kernel_name_join(name, p.short(), bq, bg, db|sb, bh, wq, wk, rk, k32,
     *                  bf16, rtc, pw, fw|fwl, we, pf, lso, wm, xc, lp, so, rg,
     *                  rx) -- empty parts are dropped. */
    parts[0] = short_buf;
    parts[1] = bq_buf;
    parts[2] = bg_buf;
    parts[3] = spec->double_buffer ? "db" : "sb";
    parts[4] = bh_buf;
    parts[5] = wq_buf;
    parts[6] = wk_buf;
    parts[7] = spec->runtime_k_loop ? "rk" : "";
    parts[8] = spec->fold_k32 ? "k32" : "";
    parts[9] = (strcmp(dtype, "bf16") == 0) ? "bf16" : "";
    parts[10] = rtc_buf;
    parts[11] = (spec->preload_weights && !spec->dgrad_fused_weights) ? "pw" : "";
    parts[12] = spec->dgrad_fused_weights ? (spec->dgrad_weights_lds ? "fwl" : "fw") : "";
    parts[13] = we_buf;
    parts[14] = pf_buf;
    parts[15] = spec->lds_only_sync ? "lso" : "";
    parts[16] = wm_buf;
    parts[17] = spec->xcd_tiles ? "xc" : "";
    parts[18] = lp_buf;
    parts[19] = spec->stage_out ? "so" : "";
    parts[20] = spec->row_guard ? "rg" : "";
    parts[21] = spec->row_exit ? "rx" : "";
    {
        /* flags=_mfma_dtype_flags(p.dtype) */
        const char* flag_names[2] = {"f32", "tf32"};
        int flag_on[2];
        rocke_dconv_mfma_dtype_flags(dtype, &flag_on[0], &flag_on[1]);
        return rocke_kernel_name_join(
            spec->name, parts, 22, flag_names, flag_on, 2, out, out_cap, NULL);
    }
}

/* _direct_conv_weight_knobs_reason(spec): 0 when the weight knobs combine, 1
 * with the reason in `out`, 2 where Python raises ZeroDivisionError (waves_m
 * == 0 under a weight preload; `out` holds its text, which is not prefixed). */
static int
    dconv_gen_weight_knobs_reason(const rocke_direct_conv_spec_t* spec, char* out, size_t cap)
{
    const rocke_direct_conv_problem_t* p = &spec->problem;
    if(spec->dgrad_fused_weights && rocke_dconv_is_f32_storage(p->dtype))
    {
        /* The fused-weights fragment is gathered with 16-bit loads (or the
         * 16-bit transpose read): no fp32 form. */
        snprintf(out,
                 cap,
                 "dgrad_fused_weights is 16-bit only; a %s problem uses the "
                 "transposed-weights MFMA dgrad",
                 p->dtype);
        return 1;
    }
    if(spec->preload_weights || spec->dgrad_fused_weights)
    {
        if(spec->waves_k != 1 || spec->runtime_k_loop || spec->persistent_grid
           || spec->runtime_channels)
        {
            snprintf(out,
                     cap,
                     "preload_weights / dgrad_fused_weights require waves_k=1, "
                     "runtime_k_loop=False, persistent_grid=False and baked channels");
            return 1;
        }
        if(spec->waves_m == 0)
        {
            snprintf(out, cap, ROCKE_DCONV_GEN_ZERO_DIV);
            return 2;
        }
        if(rocke_direct_conv_preload_weight_vgprs(spec) > ROCKE_DCONV_GEN_PRELOAD_VGPR_BUDGET)
        {
            snprintf(out,
                     cap,
                     "weight preload needs %d VGPRs per lane (budget %d)",
                     rocke_direct_conv_preload_weight_vgprs(spec),
                     ROCKE_DCONV_GEN_PRELOAD_VGPR_BUDGET);
            return 1;
        }
    }
    if(spec->dgrad_weights_lds)
    {
        if(!spec->dgrad_fused_weights)
        {
            snprintf(out, cap, "dgrad_weights_lds requires dgrad_fused_weights");
            return 1;
        }
        if(p->kpg % 4 != 0)
        {
            snprintf(out, cap, "dgrad_weights_lds requires kpg %% 4 == 0 (got %d)", p->kpg);
            return 1;
        }
        if(dconv_gen_weights_lds_bytes(spec) > ROCKE_DCONV_GEN_WEIGHTS_LDS_BUDGET)
        {
            snprintf(out,
                     cap,
                     "dgrad_weights_lds stages %ld bytes per workgroup (budget %d)",
                     dconv_gen_weights_lds_bytes(spec),
                     ROCKE_DCONV_GEN_WEIGHTS_LDS_BUDGET);
            return 1;
        }
    }
    if(spec->waves_per_eu < 0)
    {
        snprintf(out, cap, "waves_per_eu must be >= 0 (got %d)", spec->waves_per_eu);
        return 1;
    }
    if(spec->row_guard && !dconv_gen_preloads_weights(spec))
    {
        snprintf(
            out, cap, "row_guard needs preloaded weights (preload_weights, fused or waves_k > 1)");
        return 1;
    }
    if(spec->row_guard && spec->persistent_grid)
    {
        snprintf(out, cap, "row_guard needs persistent_grid=False");
        return 1;
    }
    return 0;
}

/* _direct_conv_row_stream_reason(spec): true with the reason in `out`. */
static bool dconv_gen_row_stream_reason(const rocke_direct_conv_spec_t* spec, char* out, size_t cap)
{
    const rocke_direct_conv_problem_t* p = &spec->problem;
    if(spec->waves_m < 1)
    {
        snprintf(out, cap, "waves_m must be >= 1 (got %d)", spec->waves_m);
        return true;
    }
    if(!(0 <= spec->prefetch_rows && spec->prefetch_rows <= 3))
    {
        snprintf(out, cap, "prefetch_rows must be in 0..3 (got %d)", spec->prefetch_rows);
        return true;
    }
    if(spec->lds_pad < 0 || spec->lds_pad % 8 != 0)
    {
        snprintf(out, cap, "lds_pad must be a multiple of 8 >= 0 (got %d)", spec->lds_pad);
        return true;
    }
    if(spec->lds_pad && spec->runtime_channels)
    {
        snprintf(out, cap, "lds_pad needs baked channels");
        return true;
    }
    if(spec->stage_out
       && (p->kpg % 16 != 0 || spec->waves_q != 1 || spec->waves_k != 1 || spec->persistent_grid
           || spec->runtime_channels))
    {
        snprintf(out,
                 cap,
                 "stage_out needs kpg %% 16 == 0, waves_q == waves_k == 1, baked channels and "
                 "no persistent grid");
        return true;
    }
    if(spec->waves_m > 1
       && (p->kpg % (16 * spec->waves_m) != 0 || spec->waves_q != 1 || spec->waves_k != 1
           || spec->runtime_k_loop || spec->persistent_grid || spec->runtime_channels
           || !(spec->preload_weights || spec->dgrad_fused_weights)))
    {
        snprintf(out,
                 cap,
                 "waves_m > 1 needs kpg %% (16*waves_m) == 0, waves_q == waves_k == 1, "
                 "preloaded or fused weights, baked channels and no runtime K loop / "
                 "persistent grid");
        return true;
    }
    if((spec->prefetch_rows > 1 || spec->lds_only_sync)
       && (!spec->double_buffer || spec->persistent_grid))
    {
        snprintf(out,
                 cap,
                 "prefetch_rows > 1 / lds_only_sync need double_buffer=True and "
                 "persistent_grid=False");
        return true;
    }
    if(spec->xcd_tiles && spec->persistent_grid)
    {
        snprintf(out, cap, "xcd_tiles needs persistent_grid=False");
        return true;
    }
    if(spec->row_exit && spec->persistent_grid)
    {
        snprintf(out, cap, "row_exit needs persistent_grid=False");
        return true;
    }
    return false;
}

rocke_status_t rocke_direct_conv_validate(const rocke_direct_conv_spec_t* spec,
                                          char* reason,
                                          size_t reason_cap)
{
    const rocke_direct_conv_problem_t* p;
    char why[ROCKE_ERR_MSG_CAP];
#define ROCKE_DCONV_GEN_RAISE(...)                               \
    do                                                           \
    {                                                            \
        rocke_spec_set_reasonf(reason, reason_cap, __VA_ARGS__); \
        return ROCKE_ERR_VALUE;                                  \
    } while(0)

    if(spec == NULL)
        return ROCKE_ERR_VALUE;
    p = &spec->problem;
    if(p->dtype == NULL)
        ROCKE_DCONV_GEN_RAISE("DirectConvSpec: dtype is not set");
    if(rocke_dconv_storage_dtype(p->dtype) == NULL)
        ROCKE_DCONV_GEN_RAISE("DirectConvSpec: unsupported dtype '%s'", p->dtype);
    if(p->cpg % 4 != 0 || p->cpg < 4)
        ROCKE_DCONV_GEN_RAISE(
            "DirectConvSpec requires cpg to be a positive multiple of 4 (got cpg=%d)", p->cpg);
    if(p->kpg < 1)
        ROCKE_DCONV_GEN_RAISE("DirectConvSpec requires kpg >= 1 (got %d)", p->kpg);
    if(spec->block_groups == 0)
        ROCKE_DCONV_GEN_RAISE(ROCKE_DCONV_GEN_ZERO_MOD);
    if(spec->block_groups < 0 || p->groups % spec->block_groups != 0)
        ROCKE_DCONV_GEN_RAISE(
            "groups %d not divisible by block_groups %d", p->groups, spec->block_groups);
    if(spec->block_q % 16 != 0)
        ROCKE_DCONV_GEN_RAISE("DirectConvSpec block_q must be a multiple of 16");
    if(spec->persistent_grid && spec->persistent_rounds < 1)
        ROCKE_DCONV_GEN_RAISE("DirectConvSpec persistent_rounds must be >= 1");
    if(spec->block_h <= 0)
        ROCKE_DCONV_GEN_RAISE(
            "DirectConvSpec block_h must be > 0: the H-row loop is unrolled at build time, so an "
            "untiled kernel would have to bake the image height into its trip count and could "
            "not serve other shapes. Pick a tile height (16 is a reasonable default).");
    if(spec->fold_k32 && p->cpg % 32 != 0)
        ROCKE_DCONV_GEN_RAISE(
            "DirectConvSpec fold_k32 requires cpg to be a multiple of 32 (got %d)", p->cpg);
    if(spec->block_groups > 1 && spec->waves_k > 1)
        ROCKE_DCONV_GEN_RAISE(
            "block_groups=%d > 1 combined with waves_k=%d > 1 is not supported: the LDS reduction "
            "row index does not account for wave_group_idx, causing cross-group partial-sum "
            "corruption",
            spec->block_groups,
            spec->waves_k);
    /* Python divides by these below; a zero is a ZeroDivisionError there. */
    if(spec->waves_k == 0)
        ROCKE_DCONV_GEN_RAISE(ROCKE_DCONV_GEN_ZERO_MOD);
    {
        const int n_k_atoms = (p->cpg + 15) / 16;
        if(n_k_atoms % spec->waves_k != 0)
            ROCKE_DCONV_GEN_RAISE("N_K_ATOMS=%d (ceil(cpg/16)) must be divisible by waves_k=%d",
                                  n_k_atoms,
                                  spec->waves_k);
    }
    if(spec->waves_q == 0)
        ROCKE_DCONV_GEN_RAISE(ROCKE_DCONV_GEN_ZERO_DIV);
    if(rocke_floor_div(spec->block_q, spec->waves_q) < 16)
        ROCKE_DCONV_GEN_RAISE("block_q//waves_q must be >= 16 (got %d//%d=%lld)",
                              spec->block_q,
                              spec->waves_q,
                              rocke_floor_div(spec->block_q, spec->waves_q));
    /* Not a Python rule: a negative wave count passes the checks above there
     * and fails later; the C builder sizes arrays from it, so stop here. */
    if(spec->waves_k < 0 || spec->waves_q < 0)
        ROCKE_DCONV_GEN_RAISE("DirectConvSpec waves_q and waves_k must be >= 1");
    switch(dconv_gen_weight_knobs_reason(spec, why, sizeof why))
    {
    case 1:
        ROCKE_DCONV_GEN_RAISE("DirectConvSpec %s", why);
    case 2:
        ROCKE_DCONV_GEN_RAISE("%s", why);
    default:
        break;
    }
    if(dconv_gen_row_stream_reason(spec, why, sizeof why))
        ROCKE_DCONV_GEN_RAISE("DirectConvSpec %s", why);
    if(spec->xcd_tiles)
    {
        /* The one extent rule of the row-stream knobs (direct_conv_grid()[2]):
         * it does not change the IR. */
        const long gz = (long)p->N * rocke_ceil_div(p->H, spec->block_h);
        if(gz < ROCKE_DCONV_GEN_XCD_MIN_ROW_BANDS)
            ROCKE_DCONV_GEN_RAISE("DirectConvSpec xcd_tiles needs at least %d image row bands "
                                  "(got %ld); the remap would be the identity",
                                  ROCKE_DCONV_GEN_XCD_MIN_ROW_BANDS,
                                  gz);
    }
    if(!spec->runtime_channels)
    {
        if(spec->k_atoms != 0 || spec->m_tiles != 0)
            ROCKE_DCONV_GEN_RAISE("DirectConvSpec k_atoms / m_tiles only apply with "
                                  "runtime_channels (a baked kernel takes them from the problem)");
        return ROCKE_OK;
    }
    if(spec->k_atoms < 1 || spec->m_tiles < 1)
        ROCKE_DCONV_GEN_RAISE("DirectConvSpec runtime_channels needs k_atoms >= 1 and m_tiles >= 1 "
                              "(got %d, %d)",
                              spec->k_atoms,
                              spec->m_tiles);
    if(spec->k_atoms % spec->waves_k != 0)
        ROCKE_DCONV_GEN_RAISE(
            "k_atoms=%d must be divisible by waves_k=%d", spec->k_atoms, spec->waves_k);
    {
        const int atom = spec->fold_k32 ? 32 : 16;
        const int need = spec->fold_k32 ? p->cpg / 32 : (p->cpg + 15) / 16;
        if(need != spec->k_atoms)
            ROCKE_DCONV_GEN_RAISE(
                "cpg=%d needs %d K-atoms of %d; this kernel is built for k_atoms=%d",
                p->cpg,
                need,
                atom,
                spec->k_atoms);
    }
    if((p->kpg + 15) / 16 != spec->m_tiles)
        ROCKE_DCONV_GEN_RAISE("kpg=%d needs %d M-tiles; this kernel is built for m_tiles=%d",
                              p->kpg,
                              (p->kpg + 15) / 16,
                              spec->m_tiles);
    if(p->kpg % 4 != 0)
        ROCKE_DCONV_GEN_RAISE("DirectConvSpec runtime_channels requires kpg %% 4 == 0 (got %d)",
                              p->kpg);
    return ROCKE_OK;
#undef ROCKE_DCONV_GEN_RAISE
}

bool rocke_direct_conv_is_valid_spec(const rocke_direct_conv_spec_t* spec,
                                     const char* arch,
                                     char* reason,
                                     size_t reason_cap)
{
    const rocke_archtarget_t* target;
    const rocke_arch_mma_catalog_t* mma;
    const rocke_direct_conv_problem_t* p;
    const char* ab;
    char why[ROCKE_ERR_MSG_CAP];

    if(spec == NULL)
        ROCKE_SPEC_FAIL(reason, reason_cap, "spec is NULL");
    if(arch == NULL)
        arch = "gfx950";
    if(rocke_direct_channel_totals_reason(&spec->problem, reason, reason_cap))
        return false;
    target = rocke_archtarget_from_gfx(arch);
    if(target == NULL)
    {
        rocke_set_unknown_arch_reason(reason, reason_cap, arch);
        return false;
    }
    p = &spec->problem;
    if(p->dtype == NULL)
        ROCKE_SPEC_FAIL(
            reason, reason_cap, "dtype is not set; expected " ROCKE_DCONV_STORAGE_DTYPES);
    if(rocke_dconv_storage_dtype(p->dtype) == NULL)
        ROCKE_SPEC_FAIL(reason,
                        reason_cap,
                        "unsupported dtype '%s'; expected " ROCKE_DCONV_STORAGE_DTYPES,
                        p->dtype);
    if(rocke_direct_forward_padding_reason(p, why, sizeof why))
        ROCKE_SPEC_FAIL(reason, reason_cap, "%s", why);
    if(2 * p->PAD != p->KW - 1)
        ROCKE_SPEC_FAIL(reason,
                        reason_cap,
                        "needs same padding 2*PAD == KW-1 on the column axis too "
                        "(got KH=%d, KW=%d, PAD=%d)",
                        p->KH,
                        p->KW,
                        p->PAD);
    if(p->stride != 1)
        ROCKE_SPEC_FAIL(reason, reason_cap, "stride > 1 is not supported (got %d)", p->stride);
    if(p->cpg % 4 != 0 || p->cpg < 4)
        ROCKE_SPEC_FAIL(
            reason, reason_cap, "cpg must be a positive multiple of 4 (got %d)", p->cpg);
    if(p->kpg < 1)
        ROCKE_SPEC_FAIL(reason, reason_cap, "kpg must be >= 1 (got %d)", p->kpg);
    if(p->kpg % 4 != 0)
        ROCKE_SPEC_FAIL(reason, reason_cap, "kpg must be a multiple of 4 (got kpg=%d)", p->kpg);
    if(dconv_gen_weight_knobs_reason(spec, why, sizeof why) != 0)
        ROCKE_SPEC_FAIL(reason, reason_cap, "%s", why);
    if(spec->dgrad_weights_lds && !target->memory.has_ds_read_tr)
        ROCKE_SPEC_FAIL(
            reason, reason_cap, "dgrad_weights_lds needs ds_read_b64_tr_b16 (absent on %s)", arch);
    if(dconv_gen_row_stream_reason(spec, why, sizeof why))
        ROCKE_SPEC_FAIL(reason, reason_cap, "%s", why);
    if(spec->xcd_tiles && rocke_direct_conv_xcd_tiles_count(arch) == 0)
        ROCKE_SPEC_FAIL(
            reason, reason_cap, "xcd_tiles is built for ['gfx950'] only (got %s)", arch);
    if(spec->block_groups <= 0 || p->groups % spec->block_groups != 0)
        ROCKE_SPEC_FAIL(reason,
                        reason_cap,
                        "groups %d not divisible by block_groups %d",
                        p->groups,
                        spec->block_groups);
    if(spec->block_q % 16 != 0)
        ROCKE_SPEC_FAIL(reason, reason_cap, "block_q must be a multiple of 16");
    if(rocke_dconv_is_f32_storage(p->dtype))
    {
        if(rocke_dconv_f32_mma_reason(arch, p->dtype, 16, spec->fold_k32 ? 8 : 4, why, sizeof why))
            ROCKE_SPEC_FAIL(reason, reason_cap, "%s", why);
    }
    else
    {
        ab = (strcmp(p->dtype, "bf16") == 0) ? "bf16" : "f16";
        mma = rocke_archtarget_mma(target);
        if(!rocke_mma_catalog_has_shape(mma, "mma", ab, ab, "fp32", 16, 16, 16))
            ROCKE_SPEC_FAIL(reason, reason_cap, "missing mfma_f32_16x16x16_%s on %s", ab, arch);
        if(spec->fold_k32 && !rocke_mma_catalog_has_shape(mma, "mma", ab, ab, "fp32", 16, 16, 32))
            ROCKE_SPEC_FAIL(
                reason, reason_cap, "fold_k32 requires mfma_f32_16x16x32_%s on %s", ab, arch);
    }
    {
        /* LDS budget: the A/B staging ring plus the waves_k > 1 cross-wave
         * reduction scratch (build_direct_conv's own sizing). */
        const long load_vec = spec->fold_k32 ? 8 : 4;
        const long n_vecs = rocke_floor_div(p->cpg, load_vec);
        const long lds_w = (long)(spec->block_q - 1) * p->stride + p->KW;
        const long threads = rocke_direct_conv_threads_per_block(spec);
        const long num_chunks = lds_w * spec->block_groups * n_vecs;
        const long passes = rocke_floor_div(num_chunks + threads - 1, threads);
        const long lds_total_fp16 = passes * threads * load_vec;
        const long eb = rocke_dconv_elem_bytes(p->dtype);
        const long ab_bytes = lds_total_fp16 * eb * (spec->double_buffer ? 2 : 1);
        const long red_bytes = spec->waves_k > 1
                                   ? (long)(spec->waves_q * spec->waves_k) * spec->wave_size * 4 * 4
                                   : 0;
        const long total = ab_bytes + red_bytes;
        if(!rocke_archtarget_fits_lds(target, total))
            ROCKE_SPEC_FAIL(reason,
                            reason_cap,
                            "LDS budget %ld bytes (A/B=%s%ld, red=%ld) > %d cap on %s",
                            total,
                            spec->double_buffer ? "x2 " : "",
                            lds_total_fp16 * eb,
                            red_bytes,
                            target->lds_capacity_bytes,
                            arch);
    }
    if(spec->dgrad_weights_lds || spec->lds_pad || spec->stage_out)
    {
        /* The staged weight slice shares a pool slot with the first row
         * buffer; the column pad and the output tiles add to the footprint. */
        const long lds = rocke_direct_conv_lds_bytes(spec);
        if(!rocke_archtarget_fits_lds(target, lds))
            ROCKE_SPEC_FAIL(reason,
                            reason_cap,
                            "LDS footprint %ld B (row buffers, staged weights, output "
                            "tiles) exceeds %d cap on %s",
                            lds,
                            target->lds_capacity_bytes,
                            arch);
    }
    if(reason != NULL && reason_cap > 0)
        snprintf(reason, reason_cap, "ok");
    return true;
}

/* ===================================================================== *
 *  DirectDepthwiseWgradSpec
 * ===================================================================== */

/* Python: _DW_WGRAD_ACC_BUDGET. */
#define ROCKE_DW_WGRAD_ACC_BUDGET 128

rocke_direct_depthwise_wgrad_spec_t rocke_direct_depthwise_wgrad_spec_default(void)
{
    rocke_direct_depthwise_wgrad_spec_t spec;
    memset(&spec, 0, sizeof(spec));
    spec.problem = rocke_direct_conv_problem_default();
    spec.name = "direct_depthwise_wgrad";
    spec.wave_size = 64;
    spec.chan_per_lane = 2;
    spec.waves = 8;
    spec.rows_per_wave = 4;
    spec.wo_chunk = 8;
    spec.r_split = 1;
    spec.ws_replicas = 16;
    spec.prefetch = 1;
    spec.carry = 1;
    return spec;
}

int rocke_direct_depthwise_wgrad_threads_per_block(const rocke_direct_depthwise_wgrad_spec_t* spec)
{
    return spec->waves * spec->wave_size;
}

int rocke_direct_depthwise_wgrad_block_ch(const rocke_direct_depthwise_wgrad_spec_t* spec)
{
    return spec->wave_size * spec->chan_per_lane;
}

int rocke_direct_depthwise_wgrad_row_waves(const rocke_direct_depthwise_wgrad_spec_t* spec)
{
    return spec->waves / spec->r_split;
}

int rocke_direct_depthwise_wgrad_rows_per_group(const rocke_direct_depthwise_wgrad_spec_t* spec)
{
    return (spec->problem.KH + spec->r_split - 1) / spec->r_split;
}

long rocke_direct_depthwise_wgrad_lds_bytes(const rocke_direct_depthwise_wgrad_spec_t* spec)
{
    return 4L * spec->waves * spec->problem.KH * spec->problem.KW
           * rocke_direct_depthwise_wgrad_block_ch(spec);
}

rocke_status_t rocke_direct_depthwise_wgrad_kernel_name(
    const rocke_direct_depthwise_wgrad_spec_t* spec, char* out, size_t out_cap)
{
    char prob_short[128];
    const char* parts[7];
    char f_buf[48];
    char cpl_buf[24];
    char wv_buf[24];
    char rpw_buf[24];
    char woc_buf[24];
    char w_buf[24];
    char rs_buf[24];
    char wsr_buf[24];
    const char* flag_names[6];
    int flag_on[6];
    const char* dt;
    const rocke_direct_conv_problem_t* p;

    if(spec == NULL || out == NULL || out_cap == 0)
    {
        return ROCKE_ERR_VALUE;
    }
    p = &spec->problem;
    if(rocke_direct_conv_problem_short(p, prob_short, sizeof(prob_short)) != ROCKE_OK)
    {
        return ROCKE_ERR_VALUE;
    }
    /* kernel_name_join(name, p.short(), f"f{KH}x{KW}s{stride}p{PAD}",
     *     f"cpl{..}", f"wv{waves}", f"rpw{..}", f"woc{..}", flags={w<n>: True,
     *     rs<n>: r_split > 1, wsr<n>: ws_replicas > 1, pf, cy, bf16}) */
    snprintf(f_buf, sizeof(f_buf), "f%dx%ds%dp%d", p->KH, p->KW, p->stride, p->PAD);
    snprintf(cpl_buf, sizeof(cpl_buf), "cpl%d", spec->chan_per_lane);
    snprintf(wv_buf, sizeof(wv_buf), "wv%d", spec->waves);
    snprintf(rpw_buf, sizeof(rpw_buf), "rpw%d", spec->rows_per_wave);
    snprintf(woc_buf, sizeof(woc_buf), "woc%d", spec->wo_chunk);
    snprintf(w_buf, sizeof(w_buf), "w%d", spec->wave_size);
    snprintf(rs_buf, sizeof(rs_buf), "rs%d", spec->r_split);
    snprintf(wsr_buf, sizeof(wsr_buf), "wsr%d", spec->ws_replicas);
    parts[0] = prob_short;
    parts[1] = f_buf;
    parts[2] = cpl_buf;
    parts[3] = wv_buf;
    parts[4] = rpw_buf;
    parts[5] = woc_buf;
    dt = p->dtype ? p->dtype : "fp16";
    flag_names[0] = w_buf;
    flag_on[0] = 1;
    flag_names[1] = rs_buf;
    flag_on[1] = spec->r_split > 1 ? 1 : 0;
    flag_names[2] = wsr_buf;
    flag_on[2] = spec->ws_replicas > 1 ? 1 : 0;
    flag_names[3] = "pf";
    flag_on[3] = spec->prefetch ? 1 : 0;
    flag_names[4] = "cy";
    flag_on[4] = spec->carry ? 1 : 0;
    flag_names[5] = "bf16";
    flag_on[5] = (strcmp(dt, "bf16") == 0) ? 1 : 0;
    return rocke_kernel_name_join(spec->name, parts, 6, flag_names, flag_on, 6, out, out_cap, NULL);
}

/* _depthwise_wgrad_reason(spec): writes the reason and returns true when the
 * spec cannot be built. */
static bool rocke_depthwise_wgrad_reason(const rocke_direct_depthwise_wgrad_spec_t* spec,
                                         char* reason,
                                         size_t reason_cap)
{
    const rocke_direct_conv_problem_t* p = &spec->problem;
    const char* dt = p->dtype ? p->dtype : "fp16";
    int acc;

#define ROCKE_DW_WGRAD_WHY(...)                                  \
    do                                                           \
    {                                                            \
        rocke_spec_set_reasonf(reason, reason_cap, __VA_ARGS__); \
        return true;                                             \
    } while(0)

    if(strcmp(dt, "fp16") != 0 && strcmp(dt, "bf16") != 0)
    {
        ROCKE_DW_WGRAD_WHY("unsupported dtype '%s'; expected fp16 or bf16", dt);
    }
    if(p->cpg != 1 || p->kpg != 1)
    {
        ROCKE_DW_WGRAD_WHY("requires cpg=kpg=1 (got %d, %d)", p->cpg, p->kpg);
    }
    if(p->KH < 1 || p->KW < 1)
    {
        ROCKE_DW_WGRAD_WHY("KH and KW must be >= 1 (got %d, %d)", p->KH, p->KW);
    }
    if(spec->wave_size != 32 && spec->wave_size != 64)
    {
        ROCKE_DW_WGRAD_WHY("wave_size must be 32 or 64 (got %d)", spec->wave_size);
    }
    if(spec->chan_per_lane != 2 && spec->chan_per_lane != 4 && spec->chan_per_lane != 8)
    {
        ROCKE_DW_WGRAD_WHY("chan_per_lane must be 2, 4 or 8 (got %d)", spec->chan_per_lane);
    }
    if(p->groups % spec->chan_per_lane)
    {
        ROCKE_DW_WGRAD_WHY("channels %d must be a multiple of chan_per_lane %d (one vector load "
                           "per lane)",
                           p->groups,
                           spec->chan_per_lane);
    }
    if(spec->waves < 1 || spec->rows_per_wave < 1 || spec->wo_chunk < 1)
    {
        ROCKE_DW_WGRAD_WHY("waves, rows_per_wave and wo_chunk must be >= 1 (got %d, %d, %d)",
                           spec->waves,
                           spec->rows_per_wave,
                           spec->wo_chunk);
    }
    if(spec->r_split < 1 || spec->r_split > p->KH || spec->waves % spec->r_split)
    {
        ROCKE_DW_WGRAD_WHY("r_split must be in 1..KH=%d and divide waves=%d (got %d)",
                           p->KH,
                           spec->waves,
                           spec->r_split);
    }
    if(spec->ws_replicas < 1)
    {
        ROCKE_DW_WGRAD_WHY("ws_replicas must be >= 1 (got %d)", spec->ws_replicas);
    }
    acc = rocke_direct_depthwise_wgrad_rows_per_group(spec) * p->KW * spec->chan_per_lane;
    if(acc > ROCKE_DW_WGRAD_ACC_BUDGET)
    {
        ROCKE_DW_WGRAD_WHY("accumulators need %d VGPRs (> %d)", acc, ROCKE_DW_WGRAD_ACC_BUDGET);
    }
    return false;

#undef ROCKE_DW_WGRAD_WHY
}

rocke_status_t rocke_direct_depthwise_wgrad_validate(
    const rocke_direct_depthwise_wgrad_spec_t* spec, char* reason, size_t reason_cap)
{
    char why[256];
    if(spec == NULL)
    {
        return ROCKE_ERR_VALUE;
    }
    if(rocke_depthwise_wgrad_reason(spec, why, sizeof why))
    {
        rocke_spec_set_reasonf(reason, reason_cap, "DirectDepthwiseWgradSpec: %s", why);
        return ROCKE_ERR_VALUE;
    }
    return ROCKE_OK;
}

bool rocke_direct_depthwise_wgrad_is_valid_spec(const rocke_direct_depthwise_wgrad_spec_t* spec,
                                                const char* arch,
                                                char* reason,
                                                size_t reason_cap)
{
    const rocke_archtarget_t* target;

    if(spec == NULL)
    {
        ROCKE_SPEC_FAIL(reason, reason_cap, "spec is NULL");
    }
    if(arch == NULL)
    {
        arch = "gfx950";
    }
    target = rocke_archtarget_from_gfx(arch);
    if(target == NULL)
    {
        rocke_set_unknown_arch_reason(reason, reason_cap, arch);
        return false;
    }
    {
        char dil_why[256];
        if(rocke_direct_dilation_reason(&spec->problem, dil_why, sizeof dil_why))
        {
            ROCKE_SPEC_FAIL(reason, reason_cap, "%s", dil_why);
        }
    }
    if(rocke_depthwise_wgrad_reason(spec, reason, reason_cap))
    {
        return false;
    }
    if(spec->wave_size != target->wave_size)
    {
        ROCKE_SPEC_FAIL(reason,
                        reason_cap,
                        "wave_size %d does not match the %s wave size %d",
                        spec->wave_size,
                        arch,
                        target->wave_size);
    }
    if(rocke_direct_depthwise_wgrad_threads_per_block(spec)
       > rocke_archtarget_max_threads_per_block(target))
    {
        ROCKE_SPEC_FAIL(reason,
                        reason_cap,
                        "threads_per_block %d > %d (hardware cap) on %s",
                        rocke_direct_depthwise_wgrad_threads_per_block(spec),
                        rocke_archtarget_max_threads_per_block(target),
                        arch);
    }
    if(rocke_direct_depthwise_wgrad_lds_bytes(spec) > target->lds_capacity_bytes)
    {
        ROCKE_SPEC_FAIL(reason,
                        reason_cap,
                        "epilogue LDS %ld B > %d on %s",
                        rocke_direct_depthwise_wgrad_lds_bytes(spec),
                        target->lds_capacity_bytes,
                        arch);
    }
    rocke_spec_set_reason(reason, reason_cap, "ok");
    return true;
}
