// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
/*
 * C++ port of the implicit-GEMM backward-weight convolution builder
 * (rocke/instances/common/conv_implicit_gemm_wgrad.py).
 *
 * GEMM orientation (wgrad):
 *   M     = K          (output channels -- weight rows)
 *   N_wg  = Y*X*C      (filter spatial x input channel -- weight cols)
 *   K_wg  = N*Ho*Wo    (output spatial positions -- reduction)
 *
 * Operand roles:
 *   A  = dY  (NHWK, output gradient)  -- the M-row / K_wg-reduction operand
 *   B  = X   (NHWC, input activations) -- reuses the forward make_a_descriptor
 *   D  = dW  (KYXC, weight gradient)  -- written at the end
 *
 * Implementation strategy: reuse the forward-conv phase infrastructure
 * (rocke_conv_build_ctx_t, all K-loop drivers, MFMA/WMMA phases, epilogue) by
 * building an ImplicitGemmConvSpec that matches the wgrad GEMM geometry
 * (tile_m/n/k come from wgrad spec; problem is adapted so the existing code
 * sees M/N/K_gemm correctly) and substituting wgrad-specific descriptors into
 * the ctx after rocke_conv_build_ctx_init populates it.
 *
 * load_vec_a = load_vec_b = 1 always (Python comment: "Force vec=1 for both
 * operands regardless of what the auto-picker or the caller requests.").
 */
#include "rocke/instance_conv_implicit_gemm_wgrad.h"

/* Mirrors _DEFAULT_WS_REPLICAS in the Python instance. */
#ifndef ROCKE_WGRAD_DEFAULT_WS_REPLICAS
#define ROCKE_WGRAD_DEFAULT_WS_REPLICAS 8
#endif

#include <cstdint> /* int64_t */
#include <cstdio> /* snprintf */
#include <cstring> /* strcmp, memset, memcpy */

#include "rocke/error_boundary.hpp"
#include "rocke/helper_rocke.core.arch.h" /* rocke_archtarget_* */
#include "rocke/helper_rocke.helpers.spec.h"
#include "rocke/helper_rocke.helpers.transforms.h"
#include "rocke/instance_conv_abi.h"
#include "rocke/instance_conv_implicit_gemm.h"
#include "rocke/instance_conv_implicit_gemm_internal.h"
#include "rocke/instance_conv_tf32_presplit.h" /* rocke_tf32_presplit_image_nbytes */
#include "rocke/ir.h"
#include "rocke/ir_internal.h"
#include "rocke/lower_llvm.h"

/* The target with an XCD-contiguous wgrad tile walk and its XCD count.
 * Mirrors Python _WGRAD_XCD_TILE_ORDER_ARCHES. */
#define ROCKE_WGRAD_XCD_TILE_ORDER_ARCH "gfx950"
#define ROCKE_WGRAD_XCD_TILE_ORDER_XCDS 8
/* The target whose split-K wgrad kernels can clear dW in-kernel
 * (zero_flag). Mirrors Python _WGRAD_ZERO_FLAG_ARCHES. */
#define ROCKE_WGRAD_ZERO_FLAG_ARCH "gfx950"

// ---------------------------------------------------------------------------
// Pure-arithmetic spec properties  (Python WgradConvSpec @property)
// ---------------------------------------------------------------------------

rocke_implicit_gemm_conv_wgrad_spec_t rocke_implicit_gemm_conv_wgrad_spec_default(void)
{
    rocke_implicit_gemm_conv_wgrad_spec_t s;
    memset(&s, 0, sizeof(s));
    s.name = "conv_igemm_wgrad";
    s.dtype_a = "fp16";
    s.dtype_b = "fp16";
    s.dtype_d = "fp16";
    s.dtype_acc = "fp32";
    s.mma_dtype = NULL;
    s.tile_m = 64;
    s.tile_n = 64;
    s.tile_k = 64;
    s.warp_m = 2;
    s.warp_n = 2;
    s.warp_tile_m = 32;
    s.warp_tile_n = 32;
    s.warp_tile_k = 16;
    s.wave_size = 64;
    s.pipeline = "mem";
    s.epilogue = "default";
    s.chiplet_wgm = 8;
    s.chiplet_num_xcds = 8;
    s.chiplet_chunk_size = 64;
    s.split_k = 1;
    s.ws_replicas = ROCKE_WGRAD_DEFAULT_WS_REPLICAS;
    s.prefetch_addr = false;
    s.register_prefetch = false;
    s.prefetch_global_regs = false;
    s.uniform_k_decode = false;
    s.xcd_tile_order = false;
    s.zero_flag = false;
    s.tf32_global_presplit_a = false;
    s.tf32_global_presplit_b = false;
    s.x_halo_image = false;
    s.streamk = "off";
    s.streamk_reduction = "linear";
    s.streamk_ctas = -1;
    s.group_merge = 1;
    return s;
}

/* Python: spec.streamk != "off". A NULL field is the default. */
static bool wgrad_streamk_on(const rocke_implicit_gemm_conv_wgrad_spec_t* s)
{
    return s->streamk != NULL && strcmp(s->streamk, "off") != 0;
}

static const char* wgrad_streamk_reduction(const rocke_implicit_gemm_conv_wgrad_spec_t* s)
{
    return s->streamk_reduction ? s->streamk_reduction : "linear";
}

int rocke_wgrad_conv_spec_block_size(const rocke_implicit_gemm_conv_wgrad_spec_t* s)
{
    return s->warp_m * s->warp_n * s->wave_size;
}

int rocke_wgrad_conv_spec_k_atoms_per_tile_k(const rocke_implicit_gemm_conv_wgrad_spec_t* s)
{
    return s->tile_k / s->warp_tile_k;
}

int rocke_wgrad_conv_spec_mfmas_per_warp_m(const rocke_implicit_gemm_conv_wgrad_spec_t* s)
{
    return s->tile_m / (s->warp_m * s->warp_tile_m);
}

int rocke_wgrad_conv_spec_mfmas_per_warp_n(const rocke_implicit_gemm_conv_wgrad_spec_t* s)
{
    return s->tile_n / (s->warp_n * s->warp_tile_n);
}

bool rocke_wgrad_kouter_plain_read(const rocke_implicit_gemm_conv_wgrad_spec_t* s)
{
    const char* da = s->dtype_a ? s->dtype_a : "fp16";
    const char* db = s->dtype_b ? s->dtype_b : "fp16";
    return strcmp(da, "fp32") == 0 && strcmp(db, "fp32") == 0;
}

bool rocke_wgrad_tf32_presplit(const rocke_implicit_gemm_conv_wgrad_spec_t* s)
{
    return rocke_conv_data_is_tf32(s->mma_dtype) && s->lds_k_outer && s->wave_size == 64
           && !s->async_dma && (!s->prefetch_global_regs || s->unroll_k);
}

const char* rocke_wgrad_tf32_global_presplit_reason(const rocke_implicit_gemm_conv_wgrad_spec_t* s)
{
    if(!s->tf32_global_presplit_a && !s->tf32_global_presplit_b)
        return NULL;
    if(!rocke_conv_data_is_tf32(s->mma_dtype))
        return "tf32_global_presplit needs TF32 compute";
    if(!rocke_wgrad_tf32_presplit(s))
        return "tf32_global_presplit needs the pre-split K-outer TF32 tiles "
               "(lds_k_outer, wave64, register-staged loads: not async_dma nor the "
               "single-buffer register-prefetch loop)";
    return NULL;
}

const char* rocke_wgrad_x_halo_reason(const rocke_implicit_gemm_conv_wgrad_spec_t* s)
{
    if(!s->x_halo_image)
        return NULL;
    if(!s->uniform_k_decode)
        return "x_halo_image needs uniform_k_decode";
    return NULL;
}

bool rocke_wgrad_uniform_k_decode_serves(int tile_k, int wo, char* reason, size_t reason_cap)
{
    if(wo >= tile_k)
        return true;
    if(reason && reason_cap)
        snprintf(reason,
                 reason_cap,
                 "uniform_k_decode needs Wo >= tile_k; Wo=%d, tile_k=%d",
                 wo,
                 tile_k);
    return false;
}

size_t rocke_wgrad_zero_flag_workspace_bytes(const rocke_implicit_gemm_conv_wgrad_spec_t* s)
{
    if(!s)
        return 0;
    const size_t groups = s->problem.groups > 1 ? (size_t)s->problem.groups : 1;
    const size_t m_tiles = ((size_t)rocke_wgrad_conv_spec_wg_M(s) + s->tile_m - 1) / s->tile_m;
    const size_t n_tiles = ((size_t)rocke_wgrad_conv_spec_wg_N(s) + s->tile_n - 1) / s->tile_n;
    return groups * m_tiles * n_tiles * 8;
}

bool rocke_wgrad_zero_flag_buffer_ok(const rocke_implicit_gemm_conv_wgrad_spec_t* s,
                                     size_t have_bytes,
                                     char* reason,
                                     size_t reason_cap)
{
    const size_t need = rocke_wgrad_zero_flag_workspace_bytes(s);
    if(need >= 8 && have_bytes >= need && have_bytes % 4 == 0)
        return true;
    if(reason && reason_cap)
        snprintf(reason,
                 reason_cap,
                 "zero_flag ready-word buffer holds %zu bytes; the launch's tiles need %zu "
                 "(two i32 words per tile)",
                 have_bytes,
                 need);
    return false;
}

long long rocke_wgrad_x_halo_image_nbytes(const rocke_implicit_gemm_conv_wgrad_spec_t* s)
{
    if(!s)
        return 0;
    const rocke_conv_problem_t* p = &s->problem;
    const long long d = p->is_3d ? p->Di + 2LL * p->pD : 1;
    const long long elems
        = (long long)p->N * d * (p->Hi + 2LL * p->pH) * (p->Wi + 2LL * p->pW) * p->C;
    return rocke_tf32_presplit_image_nbytes(elems);
}

bool rocke_wgrad_x_halo_buffer_ok(const rocke_implicit_gemm_conv_wgrad_spec_t* s,
                                  long long x_bytes,
                                  char* reason,
                                  size_t reason_cap)
{
    const long long want = rocke_wgrad_x_halo_image_nbytes(s);
    if(want > 2147483647LL)
    {
        if(reason && reason_cap)
            snprintf(reason, reason_cap, "halo image of %lld bytes exceeds i32", want);
        return false;
    }
    if(x_bytes == want)
        return true;
    if(reason && reason_cap)
        snprintf(reason,
                 reason_cap,
                 "X buffer of %lld bytes is not the halo image of the problem (%lld bytes)",
                 x_bytes,
                 want);
    return false;
}

int rocke_wgrad_kouter_storage_pad(const rocke_implicit_gemm_conv_wgrad_spec_t* s,
                                   int tile_mn,
                                   int warp_tile_mn)
{
    if(rocke_wgrad_tf32_presplit(s))
        return ROCKE_WGRAD_PRESPLIT_KOUTER_PAD;
    return rocke_conv_data_is_tf32(s->mma_dtype)
               ? 0
               : rocke_wgrad_kouter_fp32_pad(tile_mn, warp_tile_mn);
}

int rocke_wgrad_kouter_fp32_pad(int tile_mn, int warp_tile_mn)
{
    if(warp_tile_mn != 16)
        return 0;
    return ((16 - tile_mn) % 32 + 32) % 32;
}

/* wg_M = kpg  (output channels per group; K when groups == 1) */
int rocke_wgrad_conv_spec_wg_M(const rocke_implicit_gemm_conv_wgrad_spec_t* s)
{
    return rocke_conv_problem_kpg(&s->problem);
}

/* wg_N = Z*Y*X*cpg  (filter spatial x input channels per group) */
int rocke_wgrad_conv_spec_wg_N(const rocke_implicit_gemm_conv_wgrad_spec_t* s)
{
    const rocke_conv_problem_t* p = &s->problem;
    int z = p->is_3d ? p->Z : 1;
    return z * p->Y * p->X * rocke_conv_problem_cpg(p);
}

/* wg_K = N*Ho*Wo  (output spatial positions) */
int rocke_wgrad_conv_spec_wg_K(const rocke_implicit_gemm_conv_wgrad_spec_t* s)
{
    const rocke_conv_problem_t* p = &s->problem;
    int ho = rocke_conv_problem_ho(p);
    int wo = rocke_conv_problem_wo(p);
    int base = p->N * ho * wo;
    if(p->is_3d)
    {
        base *= rocke_conv_problem_do(p);
    }
    return base;
}

/* Python WGRAD_MAX_SLICE_K: longest K slice one CTA may accumulate per dW
 * element, by (arch, MMA compute dtype); 0 = no limit. */
static long long wgrad_max_slice_k(const char* arch, const char* compute_dtype)
{
    if(arch == NULL)
        arch = "gfx950";
    if(compute_dtype != NULL && strcmp(arch, "gfx950") == 0 && strcmp(compute_dtype, "tf32") == 0)
        return 1LL << 20;
    return 0;
}

int rocke_wgrad_accuracy_min_split_k(long long wg_K, const char* arch, const char* compute_dtype)
{
    const long long limit = wgrad_max_slice_k(arch, compute_dtype);
    if(limit == 0 || wg_K <= limit)
        return 1;
    return (int)((wg_K + limit - 1) / limit);
}

int rocke_wgrad_conv_spec_accuracy_min_split_k(const rocke_implicit_gemm_conv_wgrad_spec_t* s,
                                               const char* arch)
{
    if(s == NULL)
        return 1;
    const char* mma_a
        = (s->mma_dtype != NULL && s->mma_dtype[0] != '\0') ? s->mma_dtype : s->dtype_a;
    return rocke_wgrad_accuracy_min_split_k(rocke_wgrad_conv_spec_wg_K(s), arch, mma_a);
}

bool rocke_wgrad_conv_spec_is_deterministic(const rocke_implicit_gemm_conv_wgrad_spec_t* s)
{
    /* split_k == 1 (and the -1 auto sentinel, which only ever resolves to >= 1):
     *   plain store, no atomics, deterministic.
     * split_k > 1: non-deterministic, two_stage or not. The two-stage path is
     *   NOT an exception. It used to be -- Stage 1 wrote one private slab per
     *   K-slice and Stage 2 folded them in a fixed order -- but Stage 1 now
     *   f32-atomic-adds into ws_replicas shared slabs, so the order in which a
     *   group's slices land in a slab is scheduler-dependent and f32 addition
     *   is not associative. Stage 2's fold over the replicas is ordered, which
     *   does nothing for partial sums that were already reordered.
     * streamk: the linear and tree fixups fold the partials of a tile in a
     *   fixed order, so they are reproducible; atomic and workspace are the
     *   split-K cases above by another name. */
    if(wgrad_streamk_on(s))
    {
        const char* red = wgrad_streamk_reduction(s);
        return strcmp(red, "linear") == 0 || strcmp(red, "tree") == 0;
    }
    return s->split_k <= 1;
}

/* Per-arch CU counts. Mirrors the static table rocke.helpers.split_k
 * ARCH_NUM_CUS / DEFAULT_NUM_CUS that Python wgrad_streamk_default_pool
 * reads; test_conv_wgrad_streamk.py checks the two agree key by key. The
 * other gfx11 processors are left out on purpose, as in Python: the repo has
 * no CU count for them, so they take the default. */
static int wgrad_arch_num_cus(const char* arch)
{
    static const struct
    {
        const char* gfx;
        int num_cus;
    } table[] = {
        {"gfx942", 304}, /* MI300X: 8 XCDs * 38 CUs */
        {"gfx950", 256}, /* MI350X: 8 XCDs * 32 CUs */
        {"gfx1151", 64}, /* RDNA gfx1151 (WMMA) */
        {"gfx1201", 64}, /* RDNA4 Navi48 */
        {"gfx1200", 32}, /* RDNA4 Navi44 */
        {"gfx12-generic", 64}, /* one binary for gfx1200/gfx1201: the larger part */
        {"gfx1100", 96}, /* RDNA3 Navi31 */
        {"gfx11-generic", 96}, /* one binary for gfx1100-gfx1153: the largest part */
    };
    if(arch != NULL)
        for(const auto& e : table)
            if(strcmp(arch, e.gfx) == 0)
                return e.num_cus;
    return 256; /* DEFAULT_NUM_CUS */
}

/* Python _STREAMK_CTAS_PER_CU: CTAs per CU in the default pool of the
 * reductions that never wait (atomic, workspace). */
#define ROCKE_WGRAD_STREAMK_CTAS_PER_CU 4

/* Python wgrad_streamk_default_pool. */
int rocke_wgrad_conv_streamk_default_pool(const char* reduction, const char* arch)
{
    const int num_cus = wgrad_arch_num_cus(arch ? arch : "gfx950");
    const char* red = reduction ? reduction : "linear";
    if(strcmp(red, "linear") == 0 || strcmp(red, "tree") == 0)
        return num_cus;
    return num_cus * ROCKE_WGRAD_STREAMK_CTAS_PER_CU;
}

/* Python wgrad_streamk_launch(spec, arch=arch).pool. */
int rocke_wgrad_conv_streamk_ctas(const rocke_implicit_gemm_conv_wgrad_spec_t* s, const char* arch)
{
    if(s == NULL || !wgrad_streamk_on(s))
        return 0;
    if(s->streamk_ctas > 0)
        return s->streamk_ctas;
    if(s->streamk_ctas == -1)
        return rocke_wgrad_conv_streamk_default_pool(wgrad_streamk_reduction(s), arch);
    return 0;
}

/* Python wgrad_streamk_partition (a NULL arch is gfx950, Python's default). */
rocke_streamk_iter_partition_t rocke_wgrad_conv_streamk_partition(
    const rocke_implicit_gemm_conv_wgrad_spec_t* s, const char* arch, rocke_status_t* out_status)
{
    rocke_streamk_iter_partition_t zero;
    memset(&zero, 0, sizeof(zero));
    const int pool = rocke_wgrad_conv_streamk_ctas(s, arch);
    if(pool <= 0)
    {
        if(out_status)
            *out_status = ROCKE_ERR_VALUE;
        return zero;
    }
    const int groups = s->problem.groups > 0 ? s->problem.groups : 1;
    const int wg_M = rocke_wgrad_conv_spec_wg_M(s);
    const int wg_N = rocke_wgrad_conv_spec_wg_N(s);
    const int wg_K = rocke_wgrad_conv_spec_wg_K(s);
    return rocke_streamk_iter_partition_make((wg_M + s->tile_m - 1) / s->tile_m * groups,
                                             (wg_N + s->tile_n - 1) / s->tile_n,
                                             (wg_K + s->tile_k - 1) / s->tile_k,
                                             pool,
                                             strcmp(s->streamk, "persistent") == 0,
                                             out_status);
}

rocke_status_t rocke_wgrad_conv_streamk_grid(const rocke_implicit_gemm_conv_wgrad_spec_t* s,
                                             const char* arch,
                                             int out[3])
{
    rocke_status_t st = ROCKE_OK;
    rocke_streamk_iter_partition_t part = rocke_wgrad_conv_streamk_partition(s, arch, &st);
    if(st != ROCKE_OK || out == NULL)
        return ROCKE_ERR_VALUE;
    out[0] = rocke_streamk_iter_plan(&part).grid_size;
    out[1] = 1;
    out[2] = 1;
    return ROCKE_OK;
}

rocke_status_t
    rocke_wgrad_conv_streamk_workspace_layout(const rocke_implicit_gemm_conv_wgrad_spec_t* s,
                                              const char* arch,
                                              size_t* flags_bytes,
                                              size_t* partials_bytes)
{
    if(s == NULL || flags_bytes == NULL || partials_bytes == NULL)
        return ROCKE_ERR_VALUE;
    *flags_bytes = 0;
    *partials_bytes = 0;
    const char* red = wgrad_streamk_reduction(s);
    if(strcmp(red, "linear") != 0 && strcmp(red, "tree") != 0)
        return ROCKE_OK;
    rocke_status_t st = ROCKE_OK;
    rocke_streamk_iter_partition_t part = rocke_wgrad_conv_streamk_partition(s, arch, &st);
    if(st != ROCKE_OK)
        return st;
    const rocke_streamk_iter_plan_t plan = rocke_streamk_iter_plan(&part);
    *flags_bytes = rocke_streamk_flags_bytes(&plan, s->warp_m * s->warp_n, &st);
    if(st != ROCKE_OK)
        return st;
    *partials_bytes = (size_t)plan.sk_ctas * (size_t)s->tile_m * (size_t)s->tile_n * sizeof(float);
    return ROCKE_OK;
}

size_t rocke_wgrad_conv_streamk_workspace_bytes(const rocke_implicit_gemm_conv_wgrad_spec_t* s,
                                                const char* arch)
{
    if(s == NULL || !wgrad_streamk_on(s))
        return 0;
    const char* red = wgrad_streamk_reduction(s);
    if(strcmp(red, "atomic") == 0)
        return 0;
    if(strcmp(red, "workspace") == 0)
    {
        const int groups = s->problem.groups > 0 ? s->problem.groups : 1;
        return (size_t)groups * (size_t)s->ws_replicas * (size_t)rocke_wgrad_conv_spec_wg_M(s)
               * (size_t)rocke_wgrad_conv_spec_wg_N(s) * sizeof(float);
    }
    size_t flags_bytes = 0;
    size_t partials_bytes = 0;
    if(rocke_wgrad_conv_streamk_workspace_layout(s, arch, &flags_bytes, &partials_bytes)
       != ROCKE_OK)
        return 0;
    return flags_bytes + partials_bytes;
}

size_t rocke_wgrad_conv_workspace_bytes(const rocke_implicit_gemm_conv_wgrad_spec_t* s)
{
    if(!s->two_stage)
        return 0;
    /* Two-stage needs a split (split_k > 1); the scratch does not depend on
     * the degree. */
    if(s->split_k <= 1)
        return 0;
    int wg_M = rocke_wgrad_conv_spec_wg_M(s);
    int wg_N = rocke_wgrad_conv_spec_wg_N(s);
    int groups = s->problem.groups > 0 ? s->problem.groups : 1;
    /* R replica slabs per group, no split_k factor: a group's K-slices
     * atomic-add on top of each other inside those slabs rather than each
     * getting its own. Mirrors Python wgrad_two_stage_workspace_nbytes. */
    int reps = s->ws_replicas > 0 ? s->ws_replicas : 1;
    return (size_t)groups * (size_t)reps * (size_t)wg_M * (size_t)wg_N * sizeof(float);
}

/* wg_K_padded = ceil(wg_K / (tile_k * split_k)) * (tile_k * split_k) */
int rocke_wgrad_conv_spec_wg_K_padded(const rocke_implicit_gemm_conv_wgrad_spec_t* s)
{
    int sk = (s->split_k > 1) ? s->split_k : 1;
    int stride = s->tile_k * sk;
    int k = rocke_wgrad_conv_spec_wg_K(s);
    return ((k + stride - 1) / stride) * stride;
}

// ---------------------------------------------------------------------------
// Kernel name
// ---------------------------------------------------------------------------

rocke_status_t rocke_wgrad_conv_spec_kernel_name(const rocke_implicit_gemm_conv_wgrad_spec_t* s,
                                                 char* out,
                                                 size_t out_cap)
{
    /*
     * Python:
     *   kernel_name_join(
     *     self.name,
     *     p.short(),
     *     f"t{tile_m}x{tile_n}x{tile_k}",
     *     f"w{warp_m}x{warp_n}",
     *     f"a{warp_tile_m}x{warp_tile_n}x{warp_tile_k}",
     *     f"{pipeline}_{epilogue}",
     *     self.acc_epilogue.tag(),   -- always "" (omitted) in this port
     *     flags={"async": async_dma, "kouter": lds_k_outer, "pad{N}": ...,
     *            "spk": split_k>1, "spkauto": split_k==-1, "gm{G}": ...,
     *            "twostage": ...,
     *            "wsr{N}": ..., "unroll": unroll_k, "pfa": prefetch_addr},
     *   )
     */
    if(s == NULL || out == NULL)
        return ROCKE_ERR_VALUE;

    char short_buf[128];
    char t_buf[48];
    char w_buf[32];
    char a_buf[48];
    char pe_buf[64];

    rocke_status_t st = rocke_conv_problem_short(&s->problem, short_buf, sizeof(short_buf), NULL);
    if(st != ROCKE_OK)
        return st;

    snprintf(t_buf, sizeof(t_buf), "t%dx%dx%d", s->tile_m, s->tile_n, s->tile_k);
    snprintf(w_buf, sizeof(w_buf), "w%dx%d", s->warp_m, s->warp_n);
    snprintf(a_buf, sizeof(a_buf), "a%dx%dx%d", s->warp_tile_m, s->warp_tile_n, s->warp_tile_k);
    snprintf(pe_buf,
             sizeof(pe_buf),
             "%s_%s",
             s->pipeline ? s->pipeline : "",
             s->epilogue ? s->epilogue : "");

    /* acc_epilogue.tag() is always "" in this port (field omitted from struct). */
    const char* parts[5] = {short_buf, t_buf, w_buf, a_buf, pe_buf};

    /* flags: async, kouter, pad{N}, spk/spkauto, gm{G}, twostage, wsr{N}, unroll, pfa,
     * rpf, pgr, ukd, xcd, zf, sk, skpers, skr{reduction}, gpsa, gpsb, hlo, tf32 -- at most WGRAD_NAME_MAX_FLAGS
     * when every conditional tag is present. The name is built before
     * validation, so an invalid spec can reach the maximum too. */
    enum
    {
        WGRAD_NAME_MAX_FLAGS = 24
    };
    char pad_flag[32] = {0};
    const char* flag_names[WGRAD_NAME_MAX_FLAGS];
    int flag_on[WGRAD_NAME_MAX_FLAGS];
    int n_flags = 0;

    flag_names[n_flags] = "async";
    flag_on[n_flags] = s->async_dma ? 1 : 0;
    n_flags++;

    flag_names[n_flags] = "kouter";
    flag_on[n_flags] = s->lds_k_outer ? 1 : 0;
    n_flags++;

    /* An explicit lds_k_pad changes the LDS row stride and so the emitted code;
     * without it in the name two pads collide on one symbol and a cache keyed on
     * the kernel name hands them the same binary.  Only tagged when set, so a
     * spec that leaves it unset keeps its historical name.  Mirrors Python. */
    if(s->has_lds_k_pad)
    {
        snprintf(pad_flag, sizeof(pad_flag), "pad%d", s->lds_k_pad);
        flag_names[n_flags] = pad_flag;
        flag_on[n_flags] = 1;
        n_flags++;
    }

    /* The split degree is a launch parameter, so the name records only that
     * the kernel splits: every degree > 1 is one binary. Mirrors Python. */
    if(s->split_k > 1)
    {
        flag_names[n_flags] = "spk";
        flag_on[n_flags] = 1;
        n_flags++;
    }
    else if(s->split_k == -1)
    {
        flag_names[n_flags] = "spkauto";
        flag_on[n_flags] = 1;
        n_flags++;
    }

    /* gm<G>: group_merge changes the emitted code but nothing else in the
     * name reflects it, so a Gm sweep would collide on one symbol. Only tagged
     * when > 1, so the default keeps its name. Mirrors Python. */
    char gm_buf[24];
    if(s->group_merge > 1)
    {
        snprintf(gm_buf, sizeof(gm_buf), "gm%d", s->group_merge);
        flag_names[n_flags] = gm_buf;
        flag_on[n_flags] = 1;
        n_flags++;
    }

    /* Tag the EFFECTIVE two-stage flag, not the raw field.  The builder promotes
     * two_stage into a local (effective_two_stage) without writing back to
     * spec->two_stage, so naming
     * off s->two_stage would emit a two-stage body -- which carries an extra
     * `ws` workspace pointer parameter and needs a Stage-2 reduce launch --
     * under a symbol identical to the split-K atomic kernel built from the same
     * spec with two_stage=false.  That is both an ABI collision for a
     * cache keyed on the kernel name (same hazard the lds_k_pad comment above
     * describes) and a byte-identity break against Python, which promotes by
     * rewriting the spec before the IRBuilder is named. */
    flag_names[n_flags] = "twostage";
    flag_on[n_flags] = s->two_stage ? 1 : 0;
    n_flags++;

    /* wsr<R>: same reasoning as gm/pad -- the replica count changes the scratch
     * addressing and so the emitted body. Gated on two_stage as well as on the
     * default, because there is no scratch at all on the atomic path; tagging
     * it there renames every single-stage wgrad kernel over a knob its body
     * never reads. Tracks the `twostage` flag above. */
    char wsr_buf[32];
    if(s->two_stage && s->ws_replicas > 1)
    {
        snprintf(wsr_buf, sizeof(wsr_buf), "wsr%d", s->ws_replicas);
        flag_names[n_flags] = wsr_buf;
        flag_on[n_flags] = 1;
        n_flags++;
    }

    /* unroll_k hand-rolls a double-buffered K-loop -- a different body under
     * the same name otherwise. Only tagged when set, so every other kernel
     * keeps its name. Mirrors Python. */
    flag_names[n_flags] = "unroll";
    flag_on[n_flags] = s->unroll_k ? 1 : 0;
    n_flags++;

    /* prefetch_addr is a different K-loop body; only tagged when set. */
    flag_names[n_flags] = "pfa";
    flag_on[n_flags] = s->prefetch_addr ? 1 : 0;
    n_flags++;

    /* rocke_implicit_gemm_conv_wgrad_is_valid_spec rejects register_prefetch=true
     * unless prefetch_addr and pipeline="compv3" both hold, so the flag alone
     * is enough to tag it here. Mirrors Python. */
    flag_names[n_flags] = "rpf";
    flag_on[n_flags] = s->register_prefetch ? 1 : 0;
    n_flags++;
    /* prefetch_global_regs is a different K-loop body; only tagged when set. */
    flag_names[n_flags] = "pgr";
    flag_on[n_flags] = s->prefetch_global_regs ? 1 : 0;
    n_flags++;
    /* uniform_k_decode is a different load-address decode; only tagged when set. */
    flag_names[n_flags] = "ukd";
    flag_on[n_flags] = s->uniform_k_decode ? 1 : 0;
    n_flags++;
    /* xcd_tile_order is a different tile walk; only tagged when set. */
    flag_names[n_flags] = "xcd";
    flag_on[n_flags] = s->xcd_tile_order ? 1 : 0;
    n_flags++;
    /* zero_flag adds a prologue, an epilogue wait and kernargs; only tagged
     * when set. */
    flag_names[n_flags] = "zf";
    flag_on[n_flags] = s->zero_flag ? 1 : 0;
    n_flags++;
    /* Stream-K tags, in the Python flag order: sk, skpers, skr<reduction>
     * (the last only when not the default "linear"). The CTA pool is a launch
     * parameter and so is NOT in the name, same as the split-K degree. */
    char skr_buf[48];
    if(wgrad_streamk_on(s))
    {
        const char* red = wgrad_streamk_reduction(s);
        flag_names[n_flags] = "sk";
        flag_on[n_flags] = 1;
        n_flags++;
        if(strcmp(s->streamk, "persistent") == 0)
        {
            flag_names[n_flags] = "skpers";
            flag_on[n_flags] = 1;
            n_flags++;
        }
        if(strcmp(red, "linear") != 0)
        {
            snprintf(skr_buf, sizeof(skr_buf), "skr%s", red);
            flag_names[n_flags] = skr_buf;
            flag_on[n_flags] = 1;
            n_flags++;
        }
    }
    /* TF32 global pre-split operands; only tagged when set. Mirrors Python. */
    flag_names[n_flags] = "gpsa";
    flag_on[n_flags] = s->tf32_global_presplit_a ? 1 : 0;
    n_flags++;
    flag_names[n_flags] = "gpsb";
    flag_on[n_flags] = s->tf32_global_presplit_b ? 1 : 0;
    n_flags++;
    /* The zero-halo X image is a different X addressing; only tagged when set. */
    flag_names[n_flags] = "hlo";
    flag_on[n_flags] = s->x_halo_image ? 1 : 0;
    n_flags++;
    /* The name carries no dtype, and on gfx950 the TF32 and BF16 atoms share a
     * shape tag (a32x32x16), so without this a TF32 kernel could collide with a
     * BF16 one in the compile cache. Last, and only when set, so every other
     * name is unchanged. Mirrors Python. */
    flag_names[n_flags] = "tf32";
    flag_on[n_flags] = rocke_conv_data_is_tf32(s->mma_dtype) ? 1 : 0;
    n_flags++;

    return rocke_kernel_name_join(
        s->name, parts, 5, flag_names, flag_on, n_flags, out, out_cap, NULL);
}

// ---------------------------------------------------------------------------
// is_valid_wgrad_spec
// ---------------------------------------------------------------------------

/* Python is_valid_wgrad_spec's arch gate plus wgrad_streamk_available: the
 * stream-K gates, with byte-identical reason strings. */
static bool wgrad_streamk_gates(const rocke_implicit_gemm_conv_wgrad_spec_t* s,
                                const char* arch,
                                char* reason,
                                size_t reason_cap)
{
    const char* mode = s->streamk ? s->streamk : "off";
    if(strcmp(mode, "off") != 0 && strcmp(arch, "gfx942") != 0 && strcmp(arch, "gfx950") != 0)
        ROCKE_SPEC_FAIL(
            reason, reason_cap, "stream-K wgrad supports only gfx942, gfx950 (got %s)", arch);
    if(strcmp(mode, "off") != 0 && strcmp(mode, "dp_sk") != 0 && strcmp(mode, "persistent") != 0)
        ROCKE_SPEC_FAIL(
            reason, reason_cap, "streamk must be 'off', 'dp_sk' or 'persistent' (got '%s')", mode);
    if(strcmp(mode, "off") == 0)
        return true;
    const char* red = wgrad_streamk_reduction(s);
    if(strcmp(red, "linear") != 0 && strcmp(red, "tree") != 0 && strcmp(red, "atomic") != 0
       && strcmp(red, "workspace") != 0)
        ROCKE_SPEC_FAIL(reason,
                        reason_cap,
                        "streamk_reduction must be 'linear', 'tree', 'atomic' or 'workspace' "
                        "(got '%s')",
                        red);
    if(s->streamk_ctas == 0 || s->streamk_ctas < -1)
        ROCKE_SPEC_FAIL(
            reason, reason_cap, "streamk_ctas must be -1 (auto) or > 0 (got %d)", s->streamk_ctas);
    if(s->wave_size != 64)
        ROCKE_SPEC_FAIL(reason,
                        reason_cap,
                        "stream-K wgrad is MFMA wave64 only (got wave_size=%d)",
                        s->wave_size);
    if(s->split_k != 1)
        ROCKE_SPEC_FAIL(reason,
                        reason_cap,
                        "streamk and split_k both partition K_wg; use split_k=1 with streamk "
                        "(got split_k=%d)",
                        s->split_k);
    if(s->two_stage)
        ROCKE_SPEC_FAIL(reason,
                        reason_cap,
                        "two_stage is the split-K scratch path; use "
                        "streamk_reduction='workspace' for the stream-K equivalent");
    if(s->async_dma || s->unroll_k)
        ROCKE_SPEC_FAIL(reason,
                        reason_cap,
                        "streamk runs one plain K loop per work item; async_dma/unroll_k "
                        "pipeline the K loop across items");
    if(s->prefetch_addr)
        ROCKE_SPEC_FAIL(reason,
                        reason_cap,
                        "streamk runs its own K loop per work item; prefetch_addr rewrites "
                        "the data-parallel K loop, which stream-K never reaches");
    if(s->prefetch_global_regs)
        ROCKE_SPEC_FAIL(reason,
                        reason_cap,
                        "streamk runs its own K loop per work item; prefetch_global_regs rewrites "
                        "the data-parallel K loop, which stream-K never reaches");
    const char* epi = s->epilogue ? s->epilogue : "default";
    if(strcmp(epi, "default") != 0)
        ROCKE_SPEC_FAIL(reason,
                        reason_cap,
                        "streamk requires epilogue='default' (got '%s'): the epilogue runs once "
                        "per tile inside the stream-K tile loop",
                        epi);
    if(s->chiplet_swizzle)
        ROCKE_SPEC_FAIL(reason,
                        reason_cap,
                        "chiplet_swizzle remaps the 2-D tile grid; stream-K decodes its tiles "
                        "from a linear CTA index instead");
    if(s->group_merge > 1)
        ROCKE_SPEC_FAIL(reason,
                        reason_cap,
                        "streamk folds conv groups into GEMM-M; use group_merge=1 (got %d)",
                        s->group_merge);
    const char* dd = s->dtype_d ? s->dtype_d : "fp16";
    if(strcmp(red, "atomic") == 0 && strcmp(dd, "fp32") != 0)
        ROCKE_SPEC_FAIL(reason,
                        reason_cap,
                        "streamk_reduction='atomic' needs dtype_d='fp32' (got '%s'); use "
                        "'linear', 'tree' or 'workspace'",
                        dd);
    return true;
}

/* Python wgrad_group_merge_available, with byte-identical reason strings.
 * Python checks it right after the arch lookup, before any other gate. */
static bool wgrad_group_merge_available(const rocke_implicit_gemm_conv_wgrad_spec_t* s,
                                        char* reason,
                                        size_t reason_cap)
{
    const int gm = s->group_merge;
    if(gm == 1)
        return true;
    /* Python _GROUP_MERGE_DEGREES */
    if(gm != 2 && gm != 4 && gm != 8 && gm != 16 && gm != 32 && gm != 64)
        ROCKE_SPEC_FAIL(reason,
                        reason_cap,
                        "group_merge must be 1 or one of (2, 4, 8, 16, 32, 64); got %d",
                        gm);
    const rocke_conv_problem_t* p = &s->problem;
    if(p->groups % gm != 0)
        ROCKE_SPEC_FAIL(reason,
                        reason_cap,
                        "group_merge %d does not divide groups %d: a workgroup would own a "
                        "partial group",
                        gm,
                        p->groups);
    const int cpg = rocke_conv_problem_cpg(p);
    const int kpg = rocke_conv_problem_kpg(p);
    if(cpg != 1 || kpg != 1)
        ROCKE_SPEC_FAIL(reason,
                        reason_cap,
                        "group_merge is implemented for depthwise only (cpg == kpg == 1); got "
                        "cpg=%d kpg=%d. The merged index math is correct for wider groups but is "
                        "not covered, so it is gated off.",
                        cpg,
                        kpg);
    if(s->wave_size != 64)
        ROCKE_SPEC_FAIL(reason,
                        reason_cap,
                        "group_merge is MFMA-only (wave_size 64); got wave_size=%d",
                        s->wave_size);
    if(s->split_k > 1 && !s->two_stage)
        ROCKE_SPEC_FAIL(reason,
                        reason_cap,
                        "group_merge with split_k=%d needs the two-stage path (two_stage=True); "
                        "the packed-atomic split-K epilogue cannot drop off-diagonal group pairs",
                        s->split_k);
    /* grid_M / grid_N: the merged GEMM extents, kpg*Gm and Z*Y*X*cpg*Gm. */
    const int grid_M = kpg * gm;
    const int grid_N = (p->is_3d ? p->Z : 1) * p->Y * p->X * cpg * gm;
    if(grid_M > s->tile_m)
        ROCKE_SPEC_FAIL(reason,
                        reason_cap,
                        "merged GEMM-M %d (kpg*%d) exceeds tile_m %d",
                        grid_M,
                        gm,
                        s->tile_m);
    if(grid_N > s->tile_n)
        ROCKE_SPEC_FAIL(reason,
                        reason_cap,
                        "merged GEMM-N %d (Z*Y*X*cpg*%d) exceeds tile_n %d",
                        grid_N,
                        gm,
                        s->tile_n);
    return true;
}

/* Python _wgrad_free_axis_vec(chan, dtype, override): the widest of {8,4,2,1}
 * ({4,2,1} for fp32) dividing the channel run, clamped by an explicit
 * vector_size_a / vector_size_b. The override is a cap, not a replacement. */
static int wgrad_free_axis_vec(int chan, const char* dtype, bool has_override, int override_vec)
{
    const bool f32 = dtype != NULL && strcmp(dtype, "fp32") == 0;
    int v = f32 ? 4 : 8;
    while(v > 1 && chan % v != 0)
        v /= 2;
    return (has_override && override_vec < v) ? override_vec : v;
}

/* Python _sync_staged_chunks: the (A, B) global loads per thread of the
 * synchronous tile loaders, with the widths the builder picks when async_dma
 * is off (row-axis on an M-outer tile, scalar when no width above 1 fits;
 * column-axis on a K-outer tile). Returns false when the tile admits no width
 * at all; the builder reports that itself. */
static bool wgrad_sync_staged_chunks(const rocke_implicit_gemm_conv_wgrad_spec_t* s, int out[2])
{
    const int threads = s->warp_m * s->warp_n * s->wave_size;
    /* spec.merged_problem: folding Gm groups multiplies kpg and cpg by Gm. */
    const int gm = s->group_merge > 1 ? s->group_merge : 1;
    const int caps[2] = {wgrad_free_axis_vec(rocke_conv_problem_kpg(&s->problem) * gm,
                                             s->dtype_a,
                                             s->has_vector_size_a,
                                             s->vector_size_a),
                         wgrad_free_axis_vec(rocke_conv_problem_cpg(&s->problem) * gm,
                                             s->dtype_b,
                                             s->has_vector_size_b,
                                             s->vector_size_b)};
    const int frees[2] = {s->tile_m, s->tile_n};
    if(threads <= 0)
        return false;
    for(int i = 0; i < 2; ++i)
    {
        int vec = 0;
        rocke_status_t st = s->lds_k_outer
                                ? rocke_coalesced_tile_loader_choose_vec_axis(
                                      s->tile_k, frees[i], threads, caps[i], /*row=*/false, &vec)
                                : rocke_coalesced_tile_loader_choose_vec_axis(
                                      frees[i], s->tile_k, threads, caps[i], /*row=*/true, &vec);
        if(st != ROCKE_OK || vec <= 0)
            return false;
        out[i] = frees[i] * s->tile_k / (vec * threads);
    }
    return true;
}

/* Mirrors Python _wmma_async_available: whether a wave32 spec can take the
 * gfx1250 async global->LDS K loop. global_load_async_to_lds moves 4, 8 or 16
 * bytes per lane, so a 16-bit chunk needs at least two elements on both
 * operands. */
static bool wgrad_wmma_async_available(const rocke_implicit_gemm_conv_wgrad_spec_t* s,
                                       const char* arch,
                                       char* reason,
                                       size_t reason_cap)
{
    const rocke_archtarget_t* t = rocke_archtarget_from_gfx(arch);
    if(t == NULL || !t->memory.has_async_global_lds)
    {
        if(reason && reason_cap)
            snprintf(reason,
                     reason_cap,
                     "WMMA wgrad async_dma needs global_load_async_to_lds (not on %s)",
                     arch);
        return false;
    }
    if(!s->lds_k_outer)
    {
        if(reason && reason_cap)
            snprintf(reason, reason_cap, "WMMA wgrad async_dma requires lds_k_outer=True");
        return false;
    }
    const int threads = s->warp_m * s->warp_n * s->wave_size;
    /* Python _wmma_async_vecs passes no override: the async K loop does not
     * honour vector_size_a/b (the validator rejects them there). */
    const int cap_a
        = wgrad_free_axis_vec(rocke_conv_problem_kpg(&s->problem), s->dtype_a, false, 0);
    const int cap_b
        = wgrad_free_axis_vec(rocke_conv_problem_cpg(&s->problem), s->dtype_b, false, 0);
    int va = 1;
    int vb = 1;
    if(rocke_coalesced_tile_loader_choose_vec_axis(s->tile_k, s->tile_m, threads, cap_a, false, &va)
           != ROCKE_OK
       || rocke_coalesced_tile_loader_choose_vec_axis(
              s->tile_k, s->tile_n, threads, cap_b, false, &vb)
              != ROCKE_OK)
    {
        if(reason && reason_cap)
            snprintf(reason, reason_cap, "no usable load_vec for the K-outer tile geometry");
        return false;
    }
    const int eb = (s->dtype_a != NULL && strcmp(s->dtype_a, "fp32") == 0) ? 4 : 2;
    const int widths[2] = {va * eb, vb * eb};
    for(int i = 0; i < 2; ++i)
    {
        if(widths[i] != 4 && widths[i] != 8 && widths[i] != 16)
        {
            if(reason && reason_cap)
                snprintf(reason,
                         reason_cap,
                         "WMMA wgrad async_dma needs a 4/8/16-byte %s chunk "
                         "(global_load_async_to_lds width); got %d x %d B",
                         i == 0 ? "A" : "B",
                         i == 0 ? va : vb,
                         eb);
            return false;
        }
    }
    return true;
}

/* Mirrors Python wgrad_atomic_store_vec(): the dW store-vector width of the
 * cshuffle epilogue. The spec's vector_size_c when set, otherwise
 * default_vector_sizes(..., split_k=1): the widest of 8/4/2/1 (4/2/1 for an
 * fp32 dW) dividing the dW channel run, C, or cpg when grouped. The one width
 * rule for the validator's packed-atomic gate, the split-K atomic epilogue
 * and the split_k = 1 store epilogue. */
static int wgrad_atomic_store_vec(const rocke_implicit_gemm_conv_wgrad_spec_t* s)
{
    if(s->has_vector_size_c)
        return s->vector_size_c;
    const rocke_conv_problem_t* p = &s->problem;
    const int vc_c = (p->groups > 1) ? p->C / p->groups : p->C;
    const char* dtype_d = s->dtype_d ? s->dtype_d : "fp16";
    if(strcmp(dtype_d, "fp32") != 0 && vc_c % 8 == 0)
        return 8;
    return (vc_c % 4 == 0) ? 4 : (vc_c % 2 == 0) ? 2 : 1;
}

/* Python _wgrad_tf32_reason(spec, arch=None): the shared TF32 gate
 * (_tf32_conv_spec_reason) for wgrad, whose direct global->LDS load (async_dma)
 * needs the K-outer tile. validate() calls it arch-free (arch NULL);
 * is_valid_wgrad_spec with the arch. Returns true and writes the reason when
 * the spec cannot build. */
static bool wgrad_tf32_reason(const rocke_implicit_gemm_conv_wgrad_spec_t* s,
                              const char* arch,
                              char* reason,
                              size_t reason_cap)
{
    rocke_conv_tf32_spec_view_t v;
    memset(&v, 0, sizeof(v));
    v.dtype_a = s->dtype_a;
    v.dtype_b = s->dtype_b;
    v.dtype_d = s->dtype_d;
    v.mma_dtype = s->mma_dtype;
    v.wave_size = s->wave_size;
    v.tile_m = s->tile_m;
    v.tile_n = s->tile_n;
    v.warp_m = s->warp_m;
    v.warp_n = s->warp_n;
    v.warp_tile_m = s->warp_tile_m;
    v.warp_tile_n = s->warp_tile_n;
    v.warp_tile_k = s->warp_tile_k;
    /* Python passes k_outer_plain_read=True: wgrad's fp32-storage K-outer
     * tile reads its fragments in place, so lds_k_outer is no TF32 refusal. */
    v.lds_k_outer = false;
    v.async_dma = s->async_dma;
    /* WgradConvSpec.effective_lds_layout() is the forward rule (padded_k on an
     * explicit lds_k_pad, packed_async on async_dma, else the default pad), so
     * the forward accessor computes it, raising ValueError text included. */
    rocke_implicit_gemm_conv_spec_t lay_spec = rocke_implicit_gemm_conv_spec_default();
    lay_spec.tile_k = s->tile_k;
    lay_spec.async_dma = s->async_dma;
    lay_spec.has_lds_k_pad = s->has_lds_k_pad;
    lay_spec.lds_k_pad = s->lds_k_pad;
    rocke_conv_lds_layout_t layout;
    char layout_err[256];
    if(rocke_implicit_gemm_conv_spec_effective_lds_layout(
           &lay_spec, &layout, layout_err, sizeof(layout_err)))
        v.lds_row_stride = layout.row_stride;
    else
        v.lds_layout_error = layout_err;
    return rocke_conv_tf32_conv_spec_reason(&v, arch, true, reason, reason_cap);
}

bool rocke_implicit_gemm_conv_wgrad_is_valid_spec(const rocke_implicit_gemm_conv_wgrad_spec_t* s,
                                                  const char* arch,
                                                  char* reason,
                                                  size_t reason_cap)
{
    /*
     * Mirror Python is_valid_wgrad_spec -- geometry + block size + MMA atom +
     * LDS + WMMA narrow subset + split_k + vec_c gates.
     * Build an equivalent ImplicitGemmConvSpec and delegate to the forward-conv
     * validator (rocke_implicit_gemm_conv_is_valid_spec) which implements the
     * same gates.  The spec adapter: M=tile_m, N=tile_n, K=tile_k, same atoms.
     */
    if(s == NULL)
    {
        if(reason && reason_cap)
            snprintf(reason, reason_cap, "null spec");
        return false;
    }
    if(arch == NULL)
        arch = "gfx950";

    /* The gates below run in Python is_valid_wgrad_spec's order -- arch lookup,
     * group_merge, geometry, block size, vec_c, wave size, stream-K -- so a
     * spec that fails several of them is rejected with the same reason by
     * both engines. */

    /* Python: ArchTarget.from_gfx(arch) -> KeyError. The forward validator
     * checks the arch first and reproduces str(KeyError) verbatim, so an
     * unknown arch is handed to it for the reason text. */
    const rocke_archtarget_t* target = rocke_archtarget_from_gfx(arch);
    if(target == NULL)
    {
        rocke_implicit_gemm_conv_spec_t probe = rocke_implicit_gemm_conv_spec_default();
        return rocke_implicit_gemm_conv_is_valid_spec(&probe, arch, reason, reason_cap);
    }

    /* First: a TF32 spelling mix-up would otherwise be sized as a 2-byte dtype
     * by the vector-width and LDS gates below. */
    if(wgrad_tf32_reason(s, arch, reason, reason_cap))
        return false;

    if(!wgrad_group_merge_available(s, reason, reason_cap))
        return false;

    /* geometry */
    if(s->tile_m % (s->warp_m * s->warp_tile_m))
    {
        if(reason && reason_cap)
            snprintf(reason, reason_cap, "tile_m not divisible by warp_m * warp_tile_m");
        return false;
    }
    if(s->tile_n % (s->warp_n * s->warp_tile_n))
    {
        if(reason && reason_cap)
            snprintf(reason, reason_cap, "tile_n not divisible by warp_n * warp_tile_n");
        return false;
    }
    if(s->tile_k % s->warp_tile_k)
    {
        if(reason && reason_cap)
            snprintf(reason, reason_cap, "tile_k not divisible by warp_tile_k");
        return false;
    }
    const int block_size = rocke_wgrad_conv_spec_block_size(s);
    const int max_tpb = rocke_archtarget_max_threads_per_block(target);
    if(block_size > max_tpb)
    {
        if(reason && reason_cap)
            snprintf(reason,
                     reason_cap,
                     "block_size %d > %d (hardware cap) on %s",
                     block_size,
                     max_tpb,
                     arch);
        return false;
    }

    /* vector_size_c > 1 needs the cshuffle epilogue. Mirrors Python
     * is_valid_wgrad_spec (and the dgrad port's gate). */
    {
        const char* epi = s->epilogue ? s->epilogue : "default";
        if(s->has_vector_size_c && s->vector_size_c > 1 && strcmp(epi, "default") == 0)
        {
            if(reason && reason_cap)
                snprintf(reason,
                         reason_cap,
                         "default epilogue is not supported with vector size c: %d",
                         s->vector_size_c);
            return false;
        }
    }

    if(s->wave_size != target->wave_size)
    {
        if(reason && reason_cap)
            snprintf(reason,
                     reason_cap,
                     "spec wave_size %d != %s wave_size %d",
                     s->wave_size,
                     arch,
                     target->wave_size);
        return false;
    }

    if(!wgrad_streamk_gates(s, arch, reason, reason_cap))
        return false;

    /* C-port-only gates, after every gate Python shares: grouped wgrad
     * (groups > 1) and group merging are only ported on the stream-K path,
     * which folds the group into its linear tile index; the grid-per-group
     * path stays Python-only. This is an intentional divergence -- Python
     * accepts these specs, the C port rejects them. */
    const bool sk_on = wgrad_streamk_on(s);
    if(s->problem.groups != 1 && !sk_on)
    {
        if(reason && reason_cap)
            snprintf(reason,
                     reason_cap,
                     "grouped convolution (groups=%d > 1) is not supported for wgrad",
                     s->problem.groups);
        return false;
    }
    if(s->group_merge != 1 && !sk_on)
    {
        if(reason && reason_cap)
            snprintf(reason,
                     reason_cap,
                     "group_merge=%d is not supported for wgrad in the C port",
                     s->group_merge);
        return false;
    }
    /* Explicit vector widths fit one 16-byte per-lane access (Python:
     * vector_width_reason in is_valid_wgrad_spec). */
    if(!rocke_conv_vector_width_ok(
           "a", s->has_vector_size_a, s->vector_size_a, s->dtype_a, reason, reason_cap)
       || !rocke_conv_vector_width_ok(
           "b", s->has_vector_size_b, s->vector_size_b, s->dtype_b, reason, reason_cap)
       || !rocke_conv_vector_width_ok(
           "c", s->has_vector_size_c, s->vector_size_c, s->dtype_d, reason, reason_cap))
    {
        return false;
    }

    int sk = s->split_k;
    if(sk < -1 || sk == 0)
    {
        if(reason && reason_cap)
            snprintf(reason, reason_cap, "split_k must be -1 (auto), 1, or >1 (got %d)", sk);
        return false;
    }
    /* two_stage=true requires split_k > 1 (or -1 for auto); mirrors Python validate(). */
    if(s->two_stage && sk == 1)
    {
        if(reason && reason_cap)
            snprintf(reason,
                     reason_cap,
                     "two_stage=true requires split_k > 1 (got split_k=1); "
                     "with split_k=1 there is nothing to reduce and two_stage is a no-op");
        return false;
    }
    /* Mirrors Python is_valid_wgrad_spec / WgradConvSpec.validate(). Without
     * this a C++-built spec with a zero or negative count is accepted, the
     * emitter's `reps > 1` guards elide the slab term, and Stage 1 silently
     * writes a single slab -- a layout Stage 2 (which validates the same field)
     * will not fold. */
    if(s->ws_replicas < 1)
    {
        if(reason && reason_cap)
            snprintf(reason,
                     reason_cap,
                     "ws_replicas must be >= 1 (got %d); it is the number of scratch "
                     "slabs a group's K-slices spread over",
                     s->ws_replicas);
        return false;
    }

    /* WMMA (wave32) split-K takes the WMMA atomic epilogue
     * (wgrad_emit_split_k_epilogue_wmma), which decodes the C fragment from the
     * WMMA layout rather than from ctx->atom. Mirrors Python is_valid_wgrad_spec,
     * which derives the family from the target wave size. */
    const bool is_wmma_family = target->wave_size == 32;
    if(sk > 1)
    {
        /* The two-stage scratch-atomic epilogue decodes the C fragment through
         * ctx->atom on MFMA and through op.dst_layout() on WMMA, so every wave32 and
         * wave64 target has it (Python wgrad_two_stage_available). */
        /* WMMA split-K is enabled for every dW dtype where the arch catalog marks
         * the float global atomics as run on a device. Mirrors Python
         * wgrad_wmma_split_k_available. */
        if(is_wmma_family && !target->memory.has_global_float_atomic_add)
        {
            if(reason && reason_cap)
                snprintf(reason,
                         reason_cap,
                         "WMMA split_k atomic is enabled only on arches with validated float "
                         "global atomics (has_global_float_atomic_add; got %s)",
                         arch);
            return false;
        }

        /* For fp16/bf16 output the packed atomic writes pairs of elements via
         * global_atomic_add_pk_f16/bf16.  The pair is addressed as a flat
         * `m * wg_N + n` element index with n rounded down to even, so it is
         * dword-aligned iff the dW row length wg_N = Z*Y*X*(C/groups) is even.
         *
         * Two corrections to the previous form of this gate, both mirrored from
         * Python is_valid_wgrad_spec / WgradConvSpec.validate():
         *   - it tested the dense problem.C, but the dW row is per-group, so on
         *     any grouped conv it disagreed with Python (which tests cpg);
         *   - it did not exempt the two-stage path, which stores f32 to a
         *     workspace and emits no atomic at all.
         * The product is recomputed locally in 64-bit rather than through
         * rocke_wgrad_conv_spec_wg_N() (the same per-group value, as an int). */
        const bool effective_two_stage_gate = s->two_stage && sk > 1;
        const char* dt = s->dtype_d ? s->dtype_d : "fp16";
        if(!effective_two_stage_gate && (strcmp(dt, "fp16") == 0 || strcmp(dt, "bf16") == 0))
        {
            const int groups_v = s->problem.groups > 0 ? s->problem.groups : 1;
            const int cpg_v = s->problem.C / groups_v;
            const int z_v = s->problem.is_3d ? s->problem.Z : 1;
            /* 64-bit: every factor is an int from the problem description, so a
             * 32-bit product is UB on a pathological shape even though no real
             * conv reaches it. The comparison below only needs the parity. */
            const int64_t wg_N_v = (int64_t)z_v * s->problem.Y * s->problem.X * cpg_v;

            /* The packed atomic needs BOTH halves of "can this problem form
             * pairs at all", mirroring Python wgrad_atomic_epilogue_available():
             *   - an even dW row length wg_N = Z*Y*X*(C/groups), so the flat
             *     `m * wg_N + n` pair index stays dword-aligned; and
             *   - an even store-vector width, because the epilogue emits sv/2
             *     pairs per thread and sv == 1 (what cpg == 1 yields) leaves no
             *     partner.
             * Checking only wg_N admits a spec that CShuffleEpilogue::atomic_store
             * then rejects -- the same admits/build split this gate exists to
             * close. store_vec mirrors default_vector_sizes(..., split_k=1):
             * widest of 8/4/2/1 dividing the channel run (per-group when grouped).
             * Not for the WMMA default epilogue (wave32): it issues one pair per
             * accumulator element with a zero partner and never reads the store
             * width, so only the row parity applies there. The WMMA cshuffle
             * epilogue pairs from LDS as MFMA does and needs the even width. */
            const bool cshuffle_epi = s->epilogue && strcmp(s->epilogue, "cshuffle") == 0;
            int store_vec;
            if(is_wmma_family && !cshuffle_epi)
            {
                store_vec = 2;
            }
            else
            {
                store_vec = wgrad_atomic_store_vec(s);
            }

            if(wg_N_v % 2 != 0 || store_vec % 2 != 0)
            {
                if(reason && reason_cap)
                    snprintf(reason,
                             reason_cap,
                             "split_k atomic with dtype_d=%s requires an even dW row length "
                             "wg_N=Z*Y*X*(C/groups) and an even store-vector width (packed "
                             "<2 x dtype> atomic pairs are dword-aligned only on an even row, "
                             "and sv=1 leaves no partner); got wg_N=%lld, store_vec=%d "
                             "(Z=%d, Y=%d, X=%d, cpg=%d). Use two_stage=true "
                             "to reach split-K via the f32 "
                             "workspace path, which emits no atomics.",
                             dt,
                             (long long)wg_N_v,
                             store_vec,
                             z_v,
                             s->problem.Y,
                             s->problem.X,
                             cpg_v);
                return false;
            }
        }
    }

    /* For bf16/fp16 output the *packed atomic* store emits zero-fill pairs at
     * the scattered MFMA layout, so it needs cshuffle's contiguous pairs.  This
     * is an atomic-epilogue constraint only, and there are two ways to not be
     * on it: at split_k == 1 the epilogue is a direct store, and under
     * two_stage (with split_k > 1) it is a
     * workspace store.  Neither emits packed atomics, so the default epilogue
     * is fine for both.  Guarding on sk rather than on dtype alone keeps the
     * non-atomic 16-bit output path reachable -- it is the only one WMMA wgrad
     * can use, since WMMA rejects cshuffle.  Where WMMA split-K is admitted
     * (memory.has_global_float_atomic_add) the WMMA epilogue forms each packed
     * pair itself, so 'default' is admitted there.
     * Matches Python is_valid_wgrad_spec / validate(): _needs_atomic guard. */
    if(sk > 1)
    {
        /* Mirrors the builder's is_two_stage = is_split_k && two_stage: a
         * two-stage spec takes the f32 scratch epilogue, not the packed atomic. */
        bool effective_two_stage_v = s->two_stage;
        if(!effective_two_stage_v && !is_wmma_family)
        {
            const char* dt = s->dtype_d ? s->dtype_d : "fp16";
            bool is_default_epi = (s->epilogue == NULL || strcmp(s->epilogue, "default") == 0);
            if(is_default_epi && (strcmp(dt, "fp16") == 0 || strcmp(dt, "bf16") == 0))
            {
                if(reason && reason_cap)
                    snprintf(reason,
                             reason_cap,
                             "split_k atomic with dtype_d=%s requires epilogue='cshuffle' "
                             "(default emits zero-fill packed atomics with scattered MFMA "
                             "layout; cshuffle produces contiguous pairs)",
                             dt);
                return false;
            }
        }
    }

    /* wgrad can only use the direct global->LDS load on the K-outer tile.
     * raw_ptr_buffer_load_lds
     * maps contiguous-global bytes to contiguous-LDS bytes, so the contiguous
     * LDS axis must be the global stride-1 axis; wgrad reduces over
     * K_wg = N*Ho*Wo, which is stride-K in dY (NHWK) and stride-C in X (NHWC).
     * Emitting it produces numerically wrong dW.  Mirrors Python
     * is_valid_wgrad_spec / WgradConvSpec.validate(). */
    /* The K-outer row stride comes from ROCKE_WGRAD_KOUTER_PAD in the builder,
     * so an explicit pad changes the kernel name and the LDS budget charged
     * here without changing a single emitted op. Reject rather than ignore.
     * Mirrors Python is_valid_wgrad_spec / WgradConvSpec.validate. */
    if(s->lds_k_outer && s->has_lds_k_pad)
    {
        if(reason && reason_cap)
            snprintf(reason,
                     reason_cap,
                     "lds_k_outer does not honour an explicit lds_k_pad: the "
                     "K-outer row stride is fixed by the transpose-read bank "
                     "analysis, not by the layout; got lds_k_pad=%d",
                     s->lds_k_pad);
        return false;
    }

    /* validate() covers the dtype/atom/wave_size half of the lds_k_outer gate,
     * but it has no arch to check against. Without this an older target builds
     * cleanly and emits ds_read_tr16_b64, which only exists on CDNA4.
     * Mirrors Python _LDS_K_OUTER_ARCH in conv_implicit_gemm_wgrad.py. */
    if(s->lds_k_outer)
    {
        /* Two regimes: gfx950 wave64 (ds_read_b64_tr_b16) and gfx1250 wave32
         * (ds_load_tr16_b128). The arch and the wave must agree, since the lane
         * mapping is derived per wave size. Mirrors _LDS_K_OUTER_ARCH_WAVE. */
        const bool ko_950 = (arch && strcmp(arch, "gfx950") == 0);
        const bool ko_1250 = (arch && strcmp(arch, "gfx1250") == 0);
        if(!ko_950 && !ko_1250)
        {
            if(reason && reason_cap)
                snprintf(reason,
                         reason_cap,
                         "lds_k_outer requires gfx950 or gfx1250 (the LDS transpose "
                         "read); got %s",
                         arch ? arch : "(null)");
            return false;
        }
        const int ko_wave = ko_950 ? 64 : 32;
        if(s->wave_size != ko_wave)
        {
            if(reason && reason_cap)
                snprintf(reason,
                         reason_cap,
                         "lds_k_outer on %s requires wave_size=%d; got %d",
                         arch,
                         ko_wave,
                         s->wave_size);
            return false;
        }
    }

    if(s->async_dma && !s->lds_k_outer)
    {
        if(reason && reason_cap)
            snprintf(reason,
                     reason_cap,
                     "wgrad async_dma requires lds_k_outer=True: the direct "
                     "global->LDS load needs a stride-1 reduction axis, which wgrad "
                     "only has once the tile is stored K-outer");
        return false;
    }

    /* The A/B load widths are a cap on the free-axis auto-selection, so an
     * inadmissible request is rejected rather than silently downgraded. The
     * async K loop derives its chunk widths from the channel counts alone
     * (wgrad_wmma_async_available and the gfx9 async loaders), so an explicit
     * cap there is rejected rather than ignored. Mirrors the vector_size_a/b
     * loop of Python is_valid_wgrad_spec, in its order (the range uses
     * dtype_a for both operands, as Python does). */
    {
        const char* da = s->dtype_a ? s->dtype_a : "fp16";
        const int vec_cap = strcmp(da, "fp32") == 0 ? 4 : 8;
        const struct
        {
            const char* name;
            bool has;
            int v;
            int chan;
        } caps[2] = {
            {"vector_size_a",
             s->has_vector_size_a,
             s->vector_size_a,
             rocke_conv_problem_kpg(&s->problem)},
            {"vector_size_b",
             s->has_vector_size_b,
             s->vector_size_b,
             rocke_conv_problem_cpg(&s->problem)},
        };
        for(const auto& c : caps)
        {
            if(!c.has)
                continue;
            if(s->async_dma)
            {
                if(reason && reason_cap)
                    snprintf(reason,
                             reason_cap,
                             "%s is not honoured on the async_dma path (the direct "
                             "global->LDS intrinsic derives its own width); leave it None",
                             c.name);
                return false;
            }
            if(c.v < 1 || c.v > vec_cap)
            {
                if(reason && reason_cap)
                    snprintf(reason,
                             reason_cap,
                             "%s=%d out of range 1..%d for this dtype",
                             c.name,
                             c.v,
                             vec_cap);
                return false;
            }
            if(c.chan % c.v)
            {
                if(reason && reason_cap)
                    snprintf(reason,
                             reason_cap,
                             "%s=%d must divide the stride-1 channel run (%d); a wider "
                             "vector would read across the contiguous boundary",
                             c.name,
                             c.v,
                             c.chan);
                return false;
            }
        }
    }

    if(s->pipeline && strcmp(s->pipeline, "basic") == 0 && s->async_dma)
    {
        if(reason && reason_cap)
            snprintf(reason, reason_cap, "pipeline='basic' is incompatible with async_dma=True");
        return false;
    }

    /* prefetch_addr rewrites the single-buffer synchronous K loop; the
     * async_dma ping-pong and the unroll_k loop never reach it. Mirrors Python
     * _prefetch_addr_conflict. */
    if(s->prefetch_addr && (s->async_dma || s->unroll_k))
    {
        if(reason && reason_cap)
        {
            if(s->async_dma)
                snprintf(reason,
                         reason_cap,
                         "prefetch_addr is not supported with async_dma: the direct "
                         "global->LDS ping-pong has its own K loop");
            else
                snprintf(reason,
                         reason_cap,
                         "prefetch_addr is not supported with unroll_k: the "
                         "double-buffered K loop has its own address schedule");
        }
        return false;
    }

    /* register_prefetch only changes the compv3 body, and only together with
     * prefetch_addr; accepting it anywhere else would tag a byte-identical
     * kernel under a new name. Mirrors Python _register_prefetch_conflict. */
    if(s->register_prefetch
       && (!s->prefetch_addr || !s->pipeline || strcmp(s->pipeline, "compv3") != 0))
    {
        if(reason && reason_cap)
        {
            if(!s->prefetch_addr)
                snprintf(reason, reason_cap, "register_prefetch requires prefetch_addr=True");
            else
                snprintf(reason,
                         reason_cap,
                         "register_prefetch requires pipeline='compv3'; got pipeline='%s'",
                         s->pipeline ? s->pipeline : "");
        }
        return false;
    }

    /* prefetch_global_regs rewrites the plain single-buffer synchronous K loop
     * (and, with unroll_k, builds the overlapped two-buffer loop); the
     * async_dma ping-pong and the prefetch_addr loop never reach it. Mirrors
     * Python _prefetch_global_regs_conflict. */
    if(s->prefetch_global_regs && (s->async_dma || s->prefetch_addr))
    {
        if(reason && reason_cap)
        {
            if(s->async_dma)
                snprintf(reason,
                         reason_cap,
                         "prefetch_global_regs is not supported with async_dma: the direct "
                         "global->LDS ping-pong has its own K loop");
            else
                snprintf(reason,
                         reason_cap,
                         "prefetch_global_regs is not supported with prefetch_addr: the "
                         "carried-offset K loop has its own schedule");
        }
        return false;
    }
    if(s->prefetch_global_regs)
    {
        /* The loop carries every global load of the next tile as a loop
         * value, staged in ROCKE_CTL_MAX_VECS_PER_THREAD slots per operand.
         * Mirrors Python _prefetch_global_regs_conflict / _sync_staged_chunks. */
        int chunks[2];
        if(wgrad_sync_staged_chunks(s, chunks))
        {
            for(int i = 0; i < 2; ++i)
            {
                if(chunks[i] > ROCKE_CTL_MAX_VECS_PER_THREAD)
                {
                    if(reason && reason_cap)
                        snprintf(
                            reason,
                            reason_cap,
                            "prefetch_global_regs carries at most %d global loads per thread per "
                            "operand; the %s tile needs %d (use a wider vector or a "
                            "smaller tile)",
                            ROCKE_CTL_MAX_VECS_PER_THREAD,
                            i == 0 ? "A" : "B",
                            chunks[i]);
                    return false;
                }
            }
        }
    }

    /* The per-tile reduction decode replaces the implicit-GEMM dY / X
     * descriptors of the synchronous wave64 loaders, and a K tile may cross at
     * most one output row. Mirrors Python _uniform_k_decode_conflict. */
    if(s->uniform_k_decode)
    {
        const char* why = NULL;
        if(rocke_conv_problem_is_pointwise(&s->problem))
            why = "uniform_k_decode does not apply to the pointwise flat addressing";
        else if(s->group_merge > 1)
            why = "uniform_k_decode is not supported with group_merge > 1";
        else if(wgrad_streamk_on(s))
            why = "uniform_k_decode is not supported with stream-K";
        else if(s->async_dma)
            why = "uniform_k_decode is not supported with async_dma";
        else if(s->wave_size != 64)
            why = "uniform_k_decode is implemented for the wave64 MFMA loaders only";
        if(why != NULL)
        {
            if(reason && reason_cap)
                snprintf(reason, reason_cap, "%s", why);
            return false;
        }
        if(!rocke_wgrad_uniform_k_decode_serves(
               s->tile_k, rocke_conv_problem_wo(&s->problem), reason, reason_cap))
            return false;
    }

    /* XCD-contiguous tile walk. Mirrors Python _xcd_tile_order_conflict. */
    if(s->xcd_tile_order)
    {
        const char* why = NULL;
        if(wgrad_streamk_on(s))
            why = "xcd_tile_order is not supported with stream-K (its own tile walk)";
        else if(s->chiplet_swizzle)
            why = "xcd_tile_order and chiplet_swizzle both remap the tile grid";
        else if(arch == NULL || strcmp(arch, ROCKE_WGRAD_XCD_TILE_ORDER_ARCH) != 0)
            why = "xcd_tile_order is evaluated on ['gfx950'] only";
        if(why != NULL)
        {
            if(reason && reason_cap)
                snprintf(reason, reason_cap, "%s", why);
            return false;
        }
    }

    /* In-kernel dW clear. Mirrors Python _zero_flag_conflict. */
    if(s->zero_flag)
    {
        const char* why = NULL;
        char dbuf[96];
        const char* dtype_d = s->dtype_d ? s->dtype_d : "fp16";
        if(s->split_k == 1)
            why = "zero_flag clears dW for the atomic split-K reduction; split_k is 1";
        else if(s->two_stage)
            why = "zero_flag is the atomic split-K reduction; two_stage folds a workspace";
        else if(wgrad_streamk_on(s))
            why = "zero_flag is not supported with stream-K";
        else if(strcmp(dtype_d, "fp32") != 0)
        {
            snprintf(dbuf, sizeof(dbuf), "zero_flag needs an fp32 dW (got dtype_d='%s')", dtype_d);
            why = dbuf;
        }
        else if(s->group_merge > 1)
            why = "zero_flag is not supported with group_merge";
        else if(s->xcd_tile_order || s->chiplet_swizzle)
            why = "zero_flag needs the plain launch order: slice 0 of a tile must precede the "
                  "slices that wait for it";
        else if(s->wave_size != 64 || arch == NULL || strcmp(arch, ROCKE_WGRAD_ZERO_FLAG_ARCH) != 0)
            why = "zero_flag is evaluated on ['gfx950'] (wave64 MFMA) only";
        if(why != NULL)
        {
            if(reason && reason_cap)
                snprintf(reason, reason_cap, "%s", why);
            return false;
        }
    }

    /* TF32 global pre-split operands. Mirrors Python
     * _wgrad_tf32_global_presplit_reason. */
    {
        const char* why = rocke_wgrad_tf32_global_presplit_reason(s);
        if(why != NULL)
        {
            if(reason && reason_cap)
                snprintf(reason, reason_cap, "%s", why);
            return false;
        }
    }

    /* Zero-halo X image. Mirrors Python _wgrad_x_halo_reason. */
    {
        const char* why = rocke_wgrad_x_halo_reason(s);
        if(why != NULL)
        {
            if(reason && reason_cap)
                snprintf(reason, reason_cap, "%s", why);
            return false;
        }
    }

    /* The wgrad builder has no load/math wave split, so "wavelet" would build
     * the "mem" kernel under another name. Mirrors Python is_valid_wgrad_spec. */
    if(s->pipeline && strcmp(s->pipeline, "wavelet") == 0)
    {
        if(reason && reason_cap)
            snprintf(reason,
                     reason_cap,
                     "pipeline='wavelet' is not implemented for wgrad (it would build "
                     "the 'mem' kernel); use pipeline='mem'");
        return false;
    }

    /* lds_k_outer with fp32 A/B (Python _kouter_plain_read): the fp32 MFMA
     * atoms take one element per lane, so the fragment is read in place -- no
     * transpose read. wave64 and the fp32 atoms only. Mirrors
     * WgradConvSpec.validate(). */
    if(s->lds_k_outer && rocke_wgrad_kouter_plain_read(s))
    {
        /* fp32 math: 16x16x4 / 32x32x2; TF32 (gfx950 BF16x3): 32x32x16 /
         * 16x16x32 (Python _KOUTER_FP32_ATOMS / _KOUTER_TF32_ATOMS). */
        const bool tf32 = rocke_conv_data_is_tf32(s->mma_dtype);
        const bool atom_ok
            = tf32 ? ((s->warp_tile_m == 32 && s->warp_tile_n == 32 && s->warp_tile_k == 16)
                      || (s->warp_tile_m == 16 && s->warp_tile_n == 16 && s->warp_tile_k == 32))
                   : ((s->warp_tile_m == 16 && s->warp_tile_n == 16 && s->warp_tile_k == 4)
                      || (s->warp_tile_m == 32 && s->warp_tile_n == 32 && s->warp_tile_k == 2));
        if(s->wave_size != 64 || !atom_ok)
        {
            if(reason && reason_cap)
                snprintf(reason,
                         reason_cap,
                         "lds_k_outer with fp32 A/B requires a wave64 MFMA atom in "
                         "[(16, 16, 4), (32, 32, 2)] (fp32) or [(16, 16, 32), (32, 32, 16)] "
                         "(tf32); got %dx%dx%d on wave%d",
                         s->warp_tile_m,
                         s->warp_tile_n,
                         s->warp_tile_k,
                         s->wave_size);
            return false;
        }
    }
    /* lds_k_outer: ds_read_b64_tr_b16 is a gfx950 wave64 16-bit transpose read.
     * The fragment formula is derived per 16-lane group over a 16- or 32-wide
     * atom edge; it carries the per-lane fragment length (4 for 16x16x16, 8 for
     * 16x16x32 and 32x32x16) rather than assuming 8, so every 16-bit atom on
     * those edges is covered.  Mirrors WgradConvSpec.validate(). */
    else if(s->lds_k_outer)
    {
        const char* da = s->dtype_a ? s->dtype_a : "fp16";
        const char* db = s->dtype_b ? s->dtype_b : "fp16";
        bool a16 = (strcmp(da, "fp16") == 0 || strcmp(da, "bf16") == 0);
        bool b16 = (strcmp(db, "fp16") == 0 || strcmp(db, "bf16") == 0);
        if(!a16 || !b16)
        {
            if(reason && reason_cap)
                snprintf(reason,
                         reason_cap,
                         "lds_k_outer requires 16-bit A/B dtypes (ds_read_b64_tr_b16 "
                         "is a 16-bit transpose read); got dtype_a=%s dtype_b=%s",
                         da,
                         db);
            return false;
        }
        if((s->warp_tile_m != 16 && s->warp_tile_m != 32)
           || (s->warp_tile_n != 16 && s->warp_tile_n != 32))
        {
            if(reason && reason_cap)
                snprintf(reason,
                         reason_cap,
                         "lds_k_outer requires warp_tile_m/n in (16, 32) -- the "
                         "transpose-read lane mapping is derived per 16-lane group "
                         "over the atom edge; got %dx%d",
                         s->warp_tile_m,
                         s->warp_tile_n);
            return false;
        }
        if(s->wave_size != 64 && s->wave_size != 32)
        {
            if(reason && reason_cap)
                snprintf(reason,
                         reason_cap,
                         "lds_k_outer requires wave_size 64 (ds_read_b64_tr_b16) or "
                         "32 (ds_load_tr16_b128); got %d",
                         s->wave_size);
            return false;
        }
        /* One atom in the wave32 regime: gfx1250 WMMA 16x16x32, whose A/B
         * fragment is 16 per lane and whose B lane map is col = lane % 16,
         * k = (lane / 16) * 16 + i. Nothing else is derived. */
        if(s->wave_size == 32
           && (s->warp_tile_m != 16 || s->warp_tile_n != 16 || s->warp_tile_k != 32))
        {
            if(reason && reason_cap)
                snprintf(reason,
                         reason_cap,
                         "lds_k_outer on wave32 supports only the 16x16x32 atom "
                         "(got %dx%dx%d)",
                         s->warp_tile_m,
                         s->warp_tile_n,
                         s->warp_tile_k);
            return false;
        }
    }

    /* Python checks this between the MMA atom and the LDS budget, both of
     * which the forward validator below owns; checking it just before is the
     * closest order the delegation allows. */
    if(s->problem.groups > 1 && rocke_conv_problem_is_pointwise(&s->problem))
    {
        if(reason && reason_cap)
            snprintf(reason, reason_cap, "grouped pointwise (1x1) wgrad is not yet supported");
        return false;
    }

    /* Delegate the MMA-atom + LDS + WMMA gates to the forward validator via an
     * adapter spec.  The forward validator only reads: tile_m/n/k, warp_m/n,
     * warp_tile_m/n/k, wave_size, pipeline, epilogue, async_dma, unroll_k,
     * dtype_a/b/d, block_size (derived), and lds_k_pad/lds_layout for LDS.
     * All other fields (groups, chiplet_swizzle, etc.) default to non-blocking
     * values. */
    rocke_implicit_gemm_conv_spec_t fwd = rocke_implicit_gemm_conv_spec_default();
    fwd.tile_m = s->tile_m;
    fwd.tile_n = s->tile_n;
    fwd.tile_k = s->tile_k;
    fwd.warp_m = s->warp_m;
    fwd.warp_n = s->warp_n;
    fwd.warp_tile_m = s->warp_tile_m;
    fwd.warp_tile_n = s->warp_tile_n;
    fwd.warp_tile_k = s->warp_tile_k;
    fwd.wave_size = s->wave_size;
    fwd.pipeline = s->pipeline;
    fwd.epilogue = s->epilogue;
    fwd.async_dma = s->async_dma;
    fwd.unroll_k = s->unroll_k;
    fwd.dtype_a = s->dtype_a;
    fwd.dtype_b = s->dtype_b;
    fwd.dtype_d = s->dtype_d;
    /* The catalog is asked for the MMA dtypes: a TF32 spec stores fp32 and
     * issues its (tf32, tf32, fp32) atom. The TF32 gate above already ran the
     * rules the forward gate repeats. */
    fwd.mma_dtype = s->mma_dtype;
    /* effective_lds_layout() honours an explicit lds_k_pad, and the LDS budget
     * is charged on that layout, as in Python. */
    fwd.has_lds_k_pad = s->has_lds_k_pad;
    fwd.lds_k_pad = s->lds_k_pad;
    /* Use a dummy problem that keeps K_gemm/M positive for the LDS calc. */
    fwd.problem = rocke_conv_problem_default(1, 8, 8, 16, 16, 1, 1);
    /* The forward WMMA subset has no async K loop, which wgrad's WMMA path has
     * on gfx1250, so hand it the synchronous equivalent and charge the
     * double-buffered LDS below, the way Python is_valid_wgrad_spec does. */
    const bool is_wave32 = s->wave_size == 32;
    if(is_wave32)
        fwd.async_dma = false;

    if(!rocke_implicit_gemm_conv_is_valid_spec(&fwd, arch, reason, reason_cap))
        return false;

    if(is_wave32 && s->async_dma)
    {
        /* Python: the A/B tile charged twice for the buffer-alternating loops,
         * K-outer (tile_k, tile_mn + _kouter_pad) or the M-outer layout rows. */
        const char* da = s->dtype_a ? s->dtype_a : "fp16";
        const long eb = strcmp(da, "fp32") == 0 ? 4 : 2;
        long ab;
        if(s->lds_k_outer)
        {
            const long pad = ROCKE_WGRAD_KOUTER_PAD; /* wave32: never the gfx9 pad 0 */
            ab = ((long)s->tile_k * (s->tile_m + pad) + (long)s->tile_k * (s->tile_n + pad)) * eb;
        }
        else
        {
            rocke_conv_lds_layout_t lay;
            char lay_reason[256];
            if(!rocke_implicit_gemm_conv_spec_effective_lds_layout(
                   &fwd, &lay, lay_reason, sizeof(lay_reason)))
            {
                if(reason && reason_cap)
                    snprintf(reason, reason_cap, "%s", lay_reason);
                return false;
            }
            ab = ((long)s->tile_m * lay.row_stride + (long)s->tile_n * lay.row_stride) * eb;
        }
        const rocke_archtarget_t* t32 = rocke_archtarget_from_gfx(arch);
        if(!rocke_archtarget_fits_lds(t32, 2 * ab))
        {
            if(reason && reason_cap)
                snprintf(reason,
                         reason_cap,
                         "LDS budget %ld bytes (A/B=x2 %ld, C=0, aliased) > %d cap on %s",
                         2 * ab,
                         ab,
                         t32->lds_capacity_bytes,
                         arch);
            return false;
        }
    }

    /* The forward validator has pinned wave_size to the arch, so wave32 is the
     * WMMA family here. Its WMMA subset is the forward conv's, which is wider
     * than wgrad's (it also admits cshuffle, wavelet and 16x16x4); mirror the
     * Python wgrad WMMA gates so both engines admit the same specs -- the WMMA
     * split-K epilogue in particular is only defined for this subset. */
    if(s->wave_size == 32)
    {
        const bool atom_ok = s->warp_tile_m == 16 && s->warp_tile_n == 16
                             && (s->warp_tile_k == 16 || s->warp_tile_k == 32);
        if(!atom_ok)
        {
            if(reason && reason_cap)
                snprintf(reason,
                         reason_cap,
                         "WMMA wgrad supports only 16x16x16 or 16x16x32 (got (%d, %d, %d)) on %s",
                         s->warp_tile_m,
                         s->warp_tile_n,
                         s->warp_tile_k,
                         arch);
            return false;
        }
        const char* pipeline = s->pipeline ? s->pipeline : "mem";
        if(strcmp(pipeline, "mem") != 0)
        {
            if(reason && reason_cap)
                snprintf(reason,
                         reason_cap,
                         "WMMA wgrad supports only the 'mem' pipeline (got '%s') on %s",
                         pipeline,
                         arch);
            return false;
        }
        /* cshuffle reads the results through op.dst_layout(), the WMMA path
         * the forward and dgrad cshuffle epilogues use. */
        const char* epilogue = s->epilogue ? s->epilogue : "default";
        if(strcmp(epilogue, "default") != 0 && strcmp(epilogue, "cshuffle") != 0)
        {
            if(reason && reason_cap)
                snprintf(reason,
                         reason_cap,
                         "WMMA wgrad supports only the 'default' and 'cshuffle' epilogues "
                         "(got '%s') on %s",
                         epilogue,
                         arch);
            return false;
        }
        if(s->chiplet_swizzle)
        {
            if(reason && reason_cap)
                snprintf(
                    reason, reason_cap, "WMMA wgrad does not support chiplet_swizzle on %s", arch);
            return false;
        }
        if(s->async_dma && !wgrad_wmma_async_available(s, arch, reason, reason_cap))
            return false;
    }

    /* Mirrors the Python WMMA flag gate. */
    if(s->prefetch_addr && s->wave_size == 32)
    {
        if(reason && reason_cap)
            snprintf(reason, reason_cap, "WMMA wgrad does not support prefetch_addr on %s", arch);
        return false;
    }
    if(s->prefetch_global_regs && s->wave_size == 32)
    {
        if(reason && reason_cap)
            snprintf(
                reason, reason_cap, "WMMA wgrad does not support prefetch_global_regs on %s", arch);
        return false;
    }

    return true;
}

// ---------------------------------------------------------------------------
// Wgrad-specific tensor descriptors
// ---------------------------------------------------------------------------

/*
 * wgrad_make_dy_descriptor:
 *   dY stored NHWK layout.  In the wgrad GEMM:
 *     - M dimension (wg_M = K) indexes output channels -> called "m" to match
 *       the forward rocke_conv_a_descriptor which queries ctx->A_desc with ("m","k")
 *     - K_wg reduction (output positions) -> called "k"
 *
 * So the user-facing coords must be ("m"=k_out, "k"=k_wg_red).
 *
 * Python original uses ("k_wg", "k_out") but we rename to ("k"=k_wg_red, "m"=k_out)
 * so rocke_conv_a_descriptor (which calls A_desc.offset(m=m_val, k=k_val)) works
 * correctly: m_val = block_m_off + row (indexes the M tile = output channels)
 *             k_val = k_off + col (indexes the K reduction = output positions).
 */
static rocke_tensor_descriptor_t* wgrad_make_dy_descriptor(rocke_ir_builder_t* b,
                                                           const rocke_conv_problem_t* p)
{
    int ho = rocke_conv_problem_ho(p);
    int wo = rocke_conv_problem_wo(p);

    const char* into[4];
    int dims[4];
    int n_into;

    if(p->is_3d)
    {
        int do_ = rocke_conv_problem_do(p);
        /* naive(NDHWK): last coord is "m" (= k_out, the M dimension of wgrad) */
        int lengths[5] = {p->N, do_, ho, wo, p->K};
        const char* coords[5] = {"n", "do_", "ho", "wo", "m"};
        rocke_tensor_descriptor_t* desc
            = rocke_tensor_descriptor_naive(b, "dY_ndhwk", lengths, 5, NULL, coords, 5);
        if(desc == NULL)
            return NULL;
        /* unmerge "k" (k_wg_red) -> (n, do_, ho, wo) so the user sees (k, m) */
        into[0] = "n";
        into[1] = "do_";
        into[2] = "ho";
        into[3] = "wo";
        dims[0] = p->N;
        dims[1] = do_;
        dims[2] = ho;
        dims[3] = wo;
        n_into = 4;
        const rocke_transform_t* xf = rocke_unmerge_magic(b, "k", into, n_into, dims);
        if(xf == NULL)
            return NULL;
        return rocke_tensor_descriptor_transform(b, desc, &xf, 1);
    }

    /* 2-D: naive(NHWK), last coord "m" (= k_out, the M/output-channel dimension) */
    int lengths[4] = {p->N, ho, wo, p->K};
    const char* coords[4] = {"n", "ho", "wo", "m"};
    rocke_tensor_descriptor_t* desc
        = rocke_tensor_descriptor_naive(b, "dY_nhwk", lengths, 4, NULL, coords, 4);
    if(desc == NULL)
        return NULL;
    /* unmerge "k" (= k_wg_red, the K-reduction dimension) -> (n, ho, wo) */
    into[0] = "n";
    into[1] = "ho";
    into[2] = "wo";
    dims[0] = p->N;
    dims[1] = ho;
    dims[2] = wo;
    n_into = 3;
    const rocke_transform_t* xf = rocke_unmerge_magic(b, "k", into, n_into, dims);
    if(xf == NULL)
        return NULL;
    return rocke_tensor_descriptor_transform(b, desc, &xf, 1);
}

/*
 * wgrad_make_x_descriptor:
 *   X (input activations) is the B operand in the wgrad GEMM.
 *   rocke_conv_b_descriptor queries ctx->B_desc with coord names ("k_out", "k_gemm")
 *   where: k_out = block_n_off + row  (= n_wg, the filter+channel N dimension)
 *          k_gemm = k_off + col        (= k_wg_red, the output-position K reduction)
 *
 *   This is the same NHWC transform DAG as make_a_descriptor(decompose_m=True)
 *   but with coord name aliases:
 *     "k_gemm" (outer, = output position)   <-> "m" in the A descriptor
 *     "k_out"  (inner, = filter+channel)    <-> "k" in the A descriptor
 *
 *   We build it by calling make_a_descriptor(decompose_m=True) which produces
 *   ("m", "k") as top-level coords.  Then we alias "m"->"k_gemm" and "k"->"k_out"
 *   via rename transforms.  If the transforms API lacks rename, we build the
 *   full DAG manually with the correct names.
 *
 *   Simple approach: build the DAG manually mirroring make_a_descriptor but
 *   substituting "m"->"k_gemm" and "k"->"k_out" throughout.
 */
/* Grouped X channel decode (Python _a_channel_decode, groups > 1):
 *   embed(["group", "c_in_group"] -> "c", strides=[cpg, 1], offset=0, lo=0, hi=C)
 * so the group selects its [g*cpg, (g+1)*cpg) slab of the NHWC channel axis. */
static const rocke_transform_t* wgrad_group_channel_embed(rocke_ir_builder_t* b,
                                                          const rocke_conv_problem_t* p)
{
    const char* up[2] = {"group", "c_in_group"};
    int strides[2] = {rocke_conv_problem_cpg(p), 1};
    return rocke_embed_bounded(b, up, 2, "c", strides, 0, 0, p->C);
}

static rocke_tensor_descriptor_t* wgrad_make_x_descriptor(rocke_ir_builder_t* b,
                                                          const rocke_conv_problem_t* p)
{
    /*
     * 2-D DAG (same as make_a_descriptor(decompose_m=True) with name aliases):
     *   unmerge_magic("k_gemm" -> [n, ho, wo], [N, Ho, Wo])
     *   embed(["ho","y"] -> "hi", strides=[sH,dH], offset=-pH, lo=0, hi=Hi)
     *   embed(["wo","x"] -> "wi", strides=[sW,dW], offset=-pW, lo=0, hi=Wi)
     *   unmerge_magic("k_out" -> [y, x, c], [Y, X, C])
     *   pad("y"), pad("x")
     *   naive("X_nhwc", [N, Hi, Wi, C], coords=["n","hi","wi","c"])
     */
    int Ho = rocke_conv_problem_ho(p);
    int Wo = rocke_conv_problem_wo(p);

    const rocke_transform_t* xforms[10];
    int n_x = 0;

    if(p->is_3d)
    {
        int Do = rocke_conv_problem_do(p);
        /* naive(X_ndhwc) */
        int lengths[5] = {p->N, p->Di, p->Hi, p->Wi, p->C};
        const char* coords[5] = {"n", "di", "hi", "wi", "c"};
        rocke_tensor_descriptor_t* desc
            = rocke_tensor_descriptor_naive(b, "X_ndhwc", lengths, 5, NULL, coords, 5);
        if(desc == NULL)
            return NULL;

        /* unmerge_magic("k_gemm" -> [n,do,ho,wo]) */
        const char* into_m[4] = {"n", "do", "ho", "wo"};
        int dims_m[4] = {p->N, Do, Ho, Wo};
        xforms[n_x] = rocke_unmerge_magic(b, "k_gemm", into_m, 4, dims_m);
        if(xforms[n_x] == NULL)
            return NULL;
        n_x++;

        /* embed(["do","z"] -> "di") */
        const char* up_do[2] = {"do", "z"};
        int strides_do[2] = {p->sD, p->dD};
        xforms[n_x] = rocke_embed_bounded(b, up_do, 2, "di", strides_do, -p->pD, 0, p->Di);
        if(xforms[n_x] == NULL)
            return NULL;
        n_x++;

        /* embed(["ho","y"] -> "hi") */
        const char* up_ho[2] = {"ho", "y"};
        int strides_ho[2] = {p->sH, p->dH};
        xforms[n_x] = rocke_embed_bounded(b, up_ho, 2, "hi", strides_ho, -p->pH, 0, p->Hi);
        if(xforms[n_x] == NULL)
            return NULL;
        n_x++;

        /* embed(["wo","x"] -> "wi") */
        const char* up_wo[2] = {"wo", "x"};
        int strides_wo[2] = {p->sW, p->dW};
        xforms[n_x] = rocke_embed_bounded(b, up_wo, 2, "wi", strides_wo, -p->pW, 0, p->Wi);
        if(xforms[n_x] == NULL)
            return NULL;
        n_x++;

        /* unmerge_magic("k_out" -> [z,y,x,c]); grouped: Python _a_channel_decode */
        const bool grouped3 = p->groups > 1;
        const char* into_k[4] = {"z", "y", "x", grouped3 ? "c_in_group" : "c"};
        int dims_k[4] = {p->Z, p->Y, p->X, grouped3 ? rocke_conv_problem_cpg(p) : p->C};
        xforms[n_x] = rocke_unmerge_magic(b, "k_out", into_k, 4, dims_k);
        if(xforms[n_x] == NULL)
            return NULL;
        n_x++;
        if(grouped3)
        {
            xforms[n_x] = wgrad_group_channel_embed(b, p);
            if(xforms[n_x] == NULL)
                return NULL;
            n_x++;
        }

        xforms[n_x] = rocke_pad(b, "z", 0, p->Z);
        if(xforms[n_x] == NULL)
            return NULL;
        n_x++;
        xforms[n_x] = rocke_pad(b, "y", 0, p->Y);
        if(xforms[n_x] == NULL)
            return NULL;
        n_x++;
        xforms[n_x] = rocke_pad(b, "x", 0, p->X);
        if(xforms[n_x] == NULL)
            return NULL;
        n_x++;

        return rocke_tensor_descriptor_transform(b, desc, xforms, n_x);
    }

    /* 2-D */
    int lengths[4] = {p->N, p->Hi, p->Wi, p->C};
    const char* coords[4] = {"n", "hi", "wi", "c"};
    rocke_tensor_descriptor_t* desc
        = rocke_tensor_descriptor_naive(b, "X_nhwc", lengths, 4, NULL, coords, 4);
    if(desc == NULL)
        return NULL;

    /* unmerge_magic("k_gemm" -> [n, ho, wo]) */
    const char* into_m[3] = {"n", "ho", "wo"};
    int dims_m[3] = {p->N, Ho, Wo};
    xforms[n_x] = rocke_unmerge_magic(b, "k_gemm", into_m, 3, dims_m);
    if(xforms[n_x] == NULL)
        return NULL;
    n_x++;

    /* embed(["ho","y"] -> "hi") */
    const char* up_ho[2] = {"ho", "y"};
    int strides_ho[2] = {p->sH, p->dH};
    xforms[n_x] = rocke_embed_bounded(b, up_ho, 2, "hi", strides_ho, -p->pH, 0, p->Hi);
    if(xforms[n_x] == NULL)
        return NULL;
    n_x++;

    /* embed(["wo","x"] -> "wi") */
    const char* up_wo[2] = {"wo", "x"};
    int strides_wo[2] = {p->sW, p->dW};
    xforms[n_x] = rocke_embed_bounded(b, up_wo, 2, "wi", strides_wo, -p->pW, 0, p->Wi);
    if(xforms[n_x] == NULL)
        return NULL;
    n_x++;

    /* unmerge_magic("k_out" -> [y, x, c]); grouped: Python _a_channel_decode */
    const bool grouped = p->groups > 1;
    const char* into_k[3] = {"y", "x", grouped ? "c_in_group" : "c"};
    int dims_k[3] = {p->Y, p->X, grouped ? rocke_conv_problem_cpg(p) : p->C};
    xforms[n_x] = rocke_unmerge_magic(b, "k_out", into_k, 3, dims_k);
    if(xforms[n_x] == NULL)
        return NULL;
    n_x++;
    if(grouped)
    {
        xforms[n_x] = wgrad_group_channel_embed(b, p);
        if(xforms[n_x] == NULL)
            return NULL;
        n_x++;
    }

    xforms[n_x] = rocke_pad(b, "y", 0, p->Y);
    if(xforms[n_x] == NULL)
        return NULL;
    n_x++;
    xforms[n_x] = rocke_pad(b, "x", 0, p->X);
    if(xforms[n_x] == NULL)
        return NULL;
    n_x++;

    return rocke_tensor_descriptor_transform(b, desc, xforms, n_x);
}

/*
 * wgrad_make_dw_descriptor:
 *   dW stored KYXC (2-D) / KZYXC (3-D).
 *   The epilogue queries D_desc with coord names ("k_out", "n_wg") where:
 *     "k_out" = output channel index (= K dimension of dW, wg_M = K)
 *     "n_wg"  = filter+channel index (= Y*X*C dimension, wg_N)
 *
 * Matches Python original: dW_desc.offset(b_, k_out=m_val, n_wg=n_val).
 *
 * Layout: naive("dW_kyxc", [K,Y,X,C], coords=["k_out","y","x","c"]).transform(
 *           unmerge_magic("n_wg" -> [y,x,c], [Y,X,C]), pad('y'), pad('x'))
 */
static rocke_tensor_descriptor_t* wgrad_make_dw_descriptor(rocke_ir_builder_t* b,
                                                           const rocke_conv_problem_t* p)
{
    /* Grouped dW is packed per group: [K, [Z,] Y, X, cpg] (Python cdim). */
    const int cdim = p->groups > 1 ? rocke_conv_problem_cpg(p) : p->C;
    if(p->is_3d)
    {
        /* naive coords: first dim "m" = K (output channels), rest are spatial */
        int lengths[5] = {p->K, p->Z, p->Y, p->X, cdim};
        const char* coords[5] = {"k_out", "z", "y", "x", "c"};
        rocke_tensor_descriptor_t* desc
            = rocke_tensor_descriptor_naive(b, "dW_kzyxc", lengths, 5, NULL, coords, 5);
        if(desc == NULL)
            return NULL;
        const char* into[4] = {"z", "y", "x", "c"};
        int dims[4] = {p->Z, p->Y, p->X, cdim};
        const rocke_transform_t* xforms[4];
        int n_x = 0;
        xforms[n_x] = rocke_unmerge_magic(b, "n_wg", into, 4, dims);
        if(xforms[n_x] == NULL)
            return NULL;
        n_x++;
        xforms[n_x] = rocke_pad(b, "z", 0, p->Z);
        if(xforms[n_x] == NULL)
            return NULL;
        n_x++;
        xforms[n_x] = rocke_pad(b, "y", 0, p->Y);
        if(xforms[n_x] == NULL)
            return NULL;
        n_x++;
        xforms[n_x] = rocke_pad(b, "x", 0, p->X);
        if(xforms[n_x] == NULL)
            return NULL;
        n_x++;
        return rocke_tensor_descriptor_transform(b, desc, xforms, n_x);
    }

    /* 2-D: naive("dW_kyxc", [K,Y,X,C], coords=["k_out","y","x","c"]) */
    int lengths[4] = {p->K, p->Y, p->X, cdim};
    const char* coords[4] = {"k_out", "y", "x", "c"};
    rocke_tensor_descriptor_t* desc
        = rocke_tensor_descriptor_naive(b, "dW_kyxc", lengths, 4, NULL, coords, 4);
    if(desc == NULL)
        return NULL;
    const char* into[3] = {"y", "x", "c"};
    int dims[3] = {p->Y, p->X, cdim};
    const rocke_transform_t* xforms[4];
    int n_x = 0;
    xforms[n_x] = rocke_unmerge_magic(b, "n_wg", into, 3, dims);
    if(xforms[n_x] == NULL)
        return NULL;
    n_x++;
    xforms[n_x] = rocke_pad(b, "y", 0, p->Y);
    if(xforms[n_x] == NULL)
        return NULL;
    n_x++;
    xforms[n_x] = rocke_pad(b, "x", 0, p->X);
    if(xforms[n_x] == NULL)
        return NULL;
    n_x++;
    return rocke_tensor_descriptor_transform(b, desc, xforms, n_x);
}

// Public descriptor wrappers declared in the header
struct rocke_tensor_descriptor* rocke_wgrad_make_dy_descriptor(rocke_ir_builder_t* b,
                                                               const rocke_conv_problem_t* p,
                                                               const char* /*dtype*/)
{
    return wgrad_make_dy_descriptor(b, p);
}

struct rocke_tensor_descriptor* rocke_wgrad_make_x_descriptor(rocke_ir_builder_t* b,
                                                              const rocke_conv_problem_t* p,
                                                              const char* /*dtype*/)
{
    return wgrad_make_x_descriptor(b, p);
}

struct rocke_tensor_descriptor* rocke_wgrad_make_dw_descriptor(rocke_ir_builder_t* b,
                                                               const rocke_conv_problem_t* p,
                                                               const char* /*dtype*/)
{
    return wgrad_make_dw_descriptor(b, p);
}

// ---------------------------------------------------------------------------
// uniform_k_decode (Python ukd block: _ukd_uniforms / dy_offset_ukd /
// x_offset_ukd). k_wg = k0 + r with r < tile_k <= Wo: the K tile's base k0 is
// uniform (scalar divisions once per tile) and a row lies on k0's output row
// or the next one, picked by r >= Wo - wo0.
// ---------------------------------------------------------------------------
enum
{
    UKD_THR = 0,
    UKD_DY0,
    UKD_DY1,
    UKD_X0,
    UKD_X1,
    UKD_W0,
    UKD_W1,
    UKD_H0,
    UKD_H1,
    UKD_D0,
    UKD_D1
};

static rocke_value_t* wgrad_ukd_dot(rocke_ir_builder_t* b,
                                    rocke_value_t* const* digits,
                                    rocke_value_t* const* st,
                                    int n)
{
    rocke_value_t* acc = rocke_b_mul(b, digits[0], st[0]);
    for(int i = 1; i < n; ++i)
    {
        rocke_value_t* t = rocke_b_mul(b, digits[i], st[i]);
        acc = rocke_b_add(b, acc, t);
    }
    return acc;
}

static rocke_value_t* const* wgrad_ukd_uniforms(rocke_conv_build_ctx_t* ctx)
{
    rocke_ir_builder_t* b = ctx->b;
    rocke_value_t* k0 = ctx->k_off_capture;
    if(ctx->ukd_k0 == k0)
        return ctx->ukd_u;
    const bool is3 = ctx->ukd_n_dig == 4;
    rocke_value_t *q_wo, *wo0, *q_ho, *ho0, *n0, *do0 = NULL;
    rocke_conv_magic_divmod(
        b, k0, ctx->p_magic_k_Wo_mult, ctx->p_magic_k_Wo_shift, ctx->p_Wo, false, &q_wo, &wo0);
    if(is3)
    {
        rocke_conv_magic_divmod(b,
                                q_wo,
                                ctx->p_magic_k_Ho_mult,
                                ctx->p_magic_k_Ho_shift,
                                ctx->p_Ho,
                                false,
                                &q_ho,
                                &ho0);
        rocke_conv_magic_divmod(
            b, q_ho, ctx->p_magic_k_Do_mult, ctx->p_magic_k_Do_shift, ctx->p_Do, false, &n0, &do0);
    }
    else
    {
        rocke_conv_magic_divmod(
            b, q_wo, ctx->p_magic_k_Ho_mult, ctx->p_magic_k_Ho_shift, ctx->p_Ho, false, &n0, &ho0);
    }
    if(ctx->ukd_halo)
    {
        /* dY is dense NHWK (linear in k_wg); the next output row's X offset is
         * this row's plus a constant per carry. */
        rocke_value_t* h1 = rocke_b_add(b, ho0, ctx->ukd_c1);
        rocke_value_t* c_h = rocke_b_cmp_ge(b, h1, ctx->p_Ho);
        rocke_value_t* dig[4];
        if(is3)
            dig[0] = n0, dig[1] = do0, dig[2] = ho0, dig[3] = wo0;
        else
            dig[0] = n0, dig[1] = ho0, dig[2] = wo0;
        rocke_value_t* x0 = wgrad_ukd_dot(b, dig, ctx->ukd_s_x, ctx->ukd_n_dig);
        rocke_value_t* sel = rocke_b_select(b, c_h, ctx->ukd_halo_k[1], ctx->c0);
        rocke_value_t* step = rocke_b_add(b, sel, ctx->ukd_halo_k[0]);
        if(is3)
        {
            rocke_value_t* d1 = rocke_b_add(b, do0, ctx->ukd_c1);
            rocke_value_t* ge = rocke_b_cmp_ge(b, d1, ctx->p_Do);
            rocke_value_t* c_d = rocke_b_land(b, c_h, ge);
            rocke_value_t* sel2 = rocke_b_select(b, c_d, ctx->ukd_halo_k[2], ctx->c0);
            step = rocke_b_add(b, step, sel2);
        }
        rocke_value_t** uh = ctx->ukd_u;
        uh[UKD_THR] = rocke_b_sub(b, ctx->p_Wo, wo0);
        uh[UKD_DY0] = rocke_b_mul(b, k0, ctx->ukd_s_dy[ctx->ukd_n_dig - 1]);
        uh[UKD_X0] = x0;
        uh[UKD_X1] = rocke_b_add(b, x0, step);
        ctx->ukd_k0 = k0;
        return ctx->ukd_u;
    }
    /* The next output row: ho + 1, carried into do (3-D) and n. */
    rocke_value_t* ho1 = rocke_b_add(b, ho0, ctx->ukd_c1);
    rocke_value_t* c_ho = rocke_b_cmp_ge(b, ho1, ctx->p_Ho);
    ho1 = rocke_b_select(b, c_ho, ctx->c0, ho1);
    rocke_value_t *do1 = NULL, *n1;
    if(is3)
    {
        rocke_value_t* z = rocke_b_zext(b, c_ho, rocke_i32());
        do1 = rocke_b_add(b, do0, z);
        rocke_value_t* c_do = rocke_b_cmp_ge(b, do1, ctx->p_Do);
        do1 = rocke_b_select(b, c_do, ctx->c0, do1);
        rocke_value_t* z2 = rocke_b_zext(b, c_do, rocke_i32());
        n1 = rocke_b_add(b, n0, z2);
    }
    else
    {
        rocke_value_t* z = rocke_b_zext(b, c_ho, rocke_i32());
        n1 = rocke_b_add(b, n0, z);
    }
    /* A row past the carry has wo = wo0 + r - Wo. */
    rocke_value_t* wo1 = rocke_b_sub(b, wo0, ctx->p_Wo);
    rocke_value_t* row0[4];
    rocke_value_t* row1[4];
    if(is3)
    {
        row0[0] = n0, row0[1] = do0, row0[2] = ho0, row0[3] = wo0;
        row1[0] = n1, row1[1] = do1, row1[2] = ho1, row1[3] = wo1;
    }
    else
    {
        row0[0] = n0, row0[1] = ho0, row0[2] = wo0;
        row1[0] = n1, row1[1] = ho1, row1[2] = wo1;
    }
    const int nd = ctx->ukd_n_dig;
    rocke_value_t** u = ctx->ukd_u;
    u[UKD_THR] = rocke_b_sub(b, ctx->p_Wo, wo0);
    u[UKD_DY0] = wgrad_ukd_dot(b, row0, ctx->ukd_s_dy, nd);
    u[UKD_DY1] = wgrad_ukd_dot(b, row1, ctx->ukd_s_dy, nd);
    u[UKD_X0] = wgrad_ukd_dot(b, row0, ctx->ukd_s_x, nd);
    u[UKD_X1] = wgrad_ukd_dot(b, row1, ctx->ukd_s_x, nd);
    u[UKD_W0] = rocke_b_mul(b, wo0, ctx->p_sW);
    u[UKD_W1] = rocke_b_mul(b, wo1, ctx->p_sW);
    u[UKD_H0] = rocke_b_mul(b, ho0, ctx->p_sH);
    u[UKD_H1] = rocke_b_mul(b, ho1, ctx->p_sH);
    if(is3)
    {
        u[UKD_D0] = rocke_b_mul(b, do0, ctx->p_sD);
        u[UKD_D1] = rocke_b_mul(b, do1, ctx->p_sD);
    }
    ctx->ukd_k0 = k0;
    return ctx->ukd_u;
}

/* Python dy_offset_ukd: the picked row's uniform offset, r * wo stride, k_out. */
static rocke_value_t*
    wgrad_dy_offset_ukd(rocke_conv_build_ctx_t* ctx, rocke_value_t* k_out, rocke_value_t* r)
{
    rocke_ir_builder_t* b = ctx->b;
    rocke_value_t* const* u = wgrad_ukd_uniforms(ctx);
    if(ctx->ukd_halo)
    {
        rocke_value_t* l = rocke_b_mul(b, r, ctx->ukd_s_dy[ctx->ukd_n_dig - 1]);
        rocke_value_t* o = rocke_b_add(b, u[UKD_DY0], l);
        return rocke_b_add(b, o, k_out);
    }
    rocke_value_t* nxt = rocke_b_cmp_ge(b, r, u[UKD_THR]);
    rocke_value_t* sel = rocke_b_select(b, nxt, u[UKD_DY1], u[UKD_DY0]);
    rocke_value_t* lane = rocke_b_mul(b, r, ctx->ukd_s_dy[ctx->ukd_n_dig - 1]);
    rocke_value_t* off = rocke_b_add(b, sel, lane);
    return rocke_b_add(b, off, k_out);
}

/* Python x_offset_ukd. */
static rocke_value_t* wgrad_x_offset_ukd(rocke_conv_build_ctx_t* ctx,
                                         rocke_value_t* n_wg,
                                         rocke_value_t* r,
                                         rocke_value_t** out_valid)
{
    rocke_ir_builder_t* b = ctx->b;
    const bool is3 = ctx->ukd_n_dig == 4;
    rocke_value_t *q_c, *c, *q_x, *x, *z = NULL, *y;
    rocke_conv_magic_divmod(
        b, n_wg, ctx->p_magic_n_cpg_mult, ctx->p_magic_n_cpg_shift, ctx->p_cpg, false, &q_c, &c);
    rocke_conv_magic_divmod(
        b, q_c, ctx->p_magic_n_X_mult, ctx->p_magic_n_X_shift, ctx->p_X, false, &q_x, &x);
    if(is3)
        rocke_conv_magic_divmod(
            b, q_x, ctx->p_magic_n_Y_mult, ctx->p_magic_n_Y_shift, ctx->p_Y, false, &z, &y);
    else
        y = q_x;
    rocke_value_t *yo, *xo;
    if(ctx->ukd_halo)
    {
        /* The image carries the pads: tap coordinates start at 0. */
        yo = rocke_b_mul(b, y, ctx->p_dH);
        xo = rocke_b_mul(b, x, ctx->p_dW);
    }
    else
    {
        yo = rocke_b_sub(b, rocke_b_mul(b, y, ctx->p_dH), ctx->p_pH);
        xo = rocke_b_sub(b, rocke_b_mul(b, x, ctx->p_dW), ctx->p_pW);
    }
    if(ctx->wgrad_c_kpg != NULL)
    {
        /* Grouped: the group's channel slab starts at group * cpg. */
        rocke_value_t* g = rocke_b_mul(b, ctx->group_idx, ctx->p_cpg);
        c = rocke_b_add(b, g, c);
    }
    rocke_value_t* t_y = rocke_b_mul(b, yo, ctx->p_X_stride_hi);
    rocke_value_t* t_x = rocke_b_mul(b, xo, ctx->p_X_stride_wi);
    rocke_value_t* tap = rocke_b_add(b, rocke_b_add(b, t_y, t_x), c);
    rocke_value_t* zo = NULL;
    if(is3)
    {
        if(ctx->ukd_halo)
            zo = rocke_b_mul(b, z, ctx->p_dD);
        else
            zo = rocke_b_sub(b, rocke_b_mul(b, z, ctx->p_dD), ctx->p_pD);
        rocke_value_t* t_z = rocke_b_mul(b, zo, ctx->p_X_stride_di);
        tap = rocke_b_add(b, t_z, tap);
    }
    rocke_value_t* const* u = wgrad_ukd_uniforms(ctx);
    rocke_value_t* nxt = rocke_b_cmp_ge(b, r, u[UKD_THR]);
    rocke_value_t* sel = rocke_b_select(b, nxt, u[UKD_X1], u[UKD_X0]);
    rocke_value_t* lane = rocke_b_mul(b, r, ctx->ukd_s_x[ctx->ukd_n_dig - 1]);
    rocke_value_t* off = rocke_b_add(b, rocke_b_add(b, sel, lane), tap);
    if(ctx->ukd_halo)
    {
        /* No bounds mask: the zero-halo image holds every tap read. */
        *out_valid = NULL;
        return off;
    }
    /* Bounds: the picked row's uniform part plus the tap's offset, in range
     * iff below the extent as unsigned. */
    rocke_value_t* wsel = rocke_b_select(b, nxt, u[UKD_W1], u[UKD_W0]);
    rocke_value_t* wl = rocke_b_mul(b, r, ctx->p_sW);
    rocke_value_t* wi = rocke_b_add(b, rocke_b_add(b, wsel, wl), xo);
    rocke_value_t* hsel = rocke_b_select(b, nxt, u[UKD_H1], u[UKD_H0]);
    rocke_value_t* hi = rocke_b_add(b, hsel, yo);
    rocke_value_t* hi_ok = rocke_b_cmp_ult(b, hi, ctx->p_Hi);
    rocke_value_t* wi_ok = rocke_b_cmp_ult(b, wi, ctx->p_Wi);
    rocke_value_t* ok = rocke_b_land(b, hi_ok, wi_ok);
    if(is3)
    {
        rocke_value_t* dsel = rocke_b_select(b, nxt, u[UKD_D1], u[UKD_D0]);
        rocke_value_t* di = rocke_b_add(b, dsel, zo);
        rocke_value_t* di_ok = rocke_b_cmp_ult(b, di, ctx->p_Di);
        ok = rocke_b_land(b, di_ok, ok);
        /* Columns past N_wg decode to z >= Z. */
        ok = rocke_b_land(b, ok, rocke_b_cmp_lt(b, z, ctx->p_Z));
    }
    else
    {
        ok = rocke_b_land(b, ok, rocke_b_cmp_lt(b, y, ctx->p_Y));
    }
    *out_valid = ok;
    return off;
}

// Wgrad A-descriptor (dY): mirrors Python dy_descriptor closure order.
//
// Python wgrad dy_descriptor (build_implicit_gemm_conv_wgrad.py):
//     k_out   = b_.add(block_m_off_v, row)   <- m_val computed FIRST
//     k_wg_red = b_.add(k_off_capture[0], col) <- k_val computed SECOND
//     return dY_desc.offset(b_, k_wg=k_wg_red, k_out=k_out)
//
// The forward rocke_conv_a_descriptor computes k_val first then m_val, which
// matches the forward Python a_descriptor.  Wgrad is opposite -- m_val first --
// so we need a wgrad-specific closure rather than reusing the forward one.
static rocke_value_t* wgrad_dy_descriptor(rocke_ir_builder_t* b,
                                          rocke_value_t* row,
                                          rocke_value_t* col,
                                          rocke_value_t** out_valid,
                                          void* ctx_user)
{
    rocke_conv_build_ctx_t* ctx = (rocke_conv_build_ctx_t*)ctx_user;
    /* k_out = block_m_off + row (= output channel, m_val) -- computed FIRST */
    rocke_value_t* m_val = rocke_b_add(b, ctx->block_m_off_v, row);
    if(ctx->wgrad_c_kpg != NULL)
    {
        /* Grouped: group g owns the dY output-channel slab [g*kpg, (g+1)*kpg).
         * Python: k_out = b_.add(k_out, b_.mul(group_v, c_kpg)) */
        rocke_value_t* g_base = rocke_b_mul(b, ctx->group_idx, ctx->wgrad_c_kpg);
        m_val = rocke_b_add(b, m_val, g_base);
    }
    /* k_wg_red = k_off + col (= output position, k_val) -- computed SECOND */
    rocke_value_t* k_val = rocke_b_add(b, ctx->k_off_capture, col);

    /* Pointwise fast path: flat offset = k_wg_red * kpg + k_out
     * Use pre-emitted constants to match Python's SSA ordering. */
    if(ctx->is_pointwise)
    {
        rocke_value_t* c_K = ctx->ir_c_C_pw; /* kpg (pre-emitted as 1st const) */
        rocke_value_t* c_wgM = ctx->ir_c_M_pw; /* wg_M (3rd) */
        rocke_value_t* c_wgK = ctx->ir_c_wgN_pw; /* wg_K (5th, stored in ir_c_wgN_pw) */
        rocke_value_t* off = rocke_b_add(b, rocke_b_mul(b, k_val, c_K), m_val);
        rocke_value_t* kred_ok = rocke_b_cmp_lt(b, k_val, c_wgK);
        rocke_value_t* kout_ok = rocke_b_cmp_lt(b, m_val, c_wgM);
        if(out_valid)
            *out_valid = rocke_b_land(b, kred_ok, kout_ok);
        return off;
    }

    if(ctx->ukd)
    {
        if(out_valid)
            *out_valid = NULL;
        return wgrad_dy_offset_ukd(ctx, m_val, col);
    }

    const char* names[2] = {"m", "k"};
    rocke_value_t* vals[2] = {m_val, k_val};
    rocke_value_t* off = NULL;
    rocke_value_t* valid = NULL;
    rocke_transforms_descriptor_offset(b, ctx->A_desc, names, vals, 2, &off, &valid);
    if(out_valid)
        *out_valid = valid;
    return off;
}

// Wgrad x_descriptor: B-operand address closure for the X (input) tensor.
// Python wgrad x_descriptor (build_implicit_gemm_conv_wgrad.py):
//   k_val = b_.add(block_n_off_v, row)    # N_wg: filter+channel position
//   m_val = b_.add(k_off_capture[0], col) # K_wg: output spatial position
//   if p.is_pointwise:
//     off = b_.add(b_.mul(m_val, _c_C_ir), k_val)  # k_wg * C + n_wg
//     return off, land(cmp_lt(m_val, wg_K), cmp_lt(k_val, wg_N))
//   return X_desc.offset(b_, m=m_val, k=k_val)
//
// When is_pointwise, the flat formula is: offset = k_wg * C + n_wg.
// Note the operand order is reversed vs the forward b_descriptor (which computes
// k_out * C + c). wg_N (filter+channel count) is stored in ctx->c_N_pw.
static rocke_value_t* wgrad_x_descriptor(rocke_ir_builder_t* b,
                                         rocke_value_t* row,
                                         rocke_value_t* col,
                                         rocke_value_t** out_valid,
                                         void* ctx_user)
{
    rocke_conv_build_ctx_t* ctx = (rocke_conv_build_ctx_t*)ctx_user;
    /* k_val = block_n_off + row (N_wg: filter+channel position) */
    rocke_value_t* k_val = rocke_b_add(b, ctx->block_n_off_v, row);
    /* m_val = k_off + col (K_wg: output spatial position) */
    rocke_value_t* m_val = rocke_b_add(b, ctx->k_off_capture, col);

    if(ctx->is_pointwise)
    {
        /* Flat: offset = k_wg * cpg + n_wg. Use pre-emitted constants. */
        rocke_value_t* c_C = ctx->ir_c_K_pw; /* cpg (pre-emitted as 2nd const) */
        rocke_value_t* c_wgK = ctx->ir_c_wgN_pw; /* wg_K (5th, stored in ir_c_wgN_pw) */
        rocke_value_t* c_wgN = ctx->ir_always_valid; /* wg_N (4th, stored in ir_always_valid) */
        rocke_value_t* off = rocke_b_add(b, rocke_b_mul(b, m_val, c_C), k_val);
        rocke_value_t* kwg_ok = rocke_b_cmp_lt(b, m_val, c_wgK);
        rocke_value_t* nwg_ok = rocke_b_cmp_lt(b, k_val, c_wgN);
        if(out_valid)
            *out_valid = rocke_b_land(b, kwg_ok, nwg_ok);
        return off;
    }

    if(ctx->ukd)
    {
        rocke_value_t* valid = NULL;
        rocke_value_t* off = wgrad_x_offset_ukd(ctx, k_val, col, &valid);
        if(out_valid)
            *out_valid = valid;
        return off;
    }

    /* Full descriptor path: X_desc.offset(k_gemm=m_val, k_out=k_val[, group=g])
     * X descriptor top-level coords: "k_gemm" (K_wg reduction) and "k_out" (N_wg);
     * grouped adds "group", which selects the channel slab. */
    const char* names[3] = {"k_gemm", "k_out", "group"};
    rocke_value_t* vals[3] = {m_val, k_val, ctx->group_idx};
    const int n_coords = ctx->wgrad_c_kpg != NULL ? 3 : 2;
    rocke_value_t* off = NULL;
    rocke_value_t* valid = NULL;
    rocke_transforms_descriptor_offset(b, ctx->B_desc, names, vals, n_coords, &off, &valid);
    if(out_valid)
        *out_valid = valid;
    return off;
}

// K-outer descriptor adapters: the K-outer tile is indexed (k, free) while the
// descriptors take (free, k). Swapping the two coordinates keeps the descriptors
// -- and therefore the global addressing -- byte-identical.
static rocke_value_t* wgrad_dy_descriptor_kouter(rocke_ir_builder_t* b,
                                                 rocke_value_t* row,
                                                 rocke_value_t* col,
                                                 rocke_value_t** out_valid,
                                                 void* ctx_user)
{
    return wgrad_dy_descriptor(b, col, row, out_valid, ctx_user);
}

static rocke_value_t* wgrad_x_descriptor_kouter(rocke_ir_builder_t* b,
                                                rocke_value_t* row,
                                                rocke_value_t* col,
                                                rocke_value_t** out_valid,
                                                void* ctx_user)
{
    return wgrad_x_descriptor(b, col, row, out_valid, ctx_user);
}

// Python _PresplitStores.store_lds: the LDS store of operand t (0 = A, 1 = B)
// of values a load_global staged -- split into the BF16x3 halves on the
// pre-split K-outer tiles, the loader's own store otherwise.
static void wgrad_store_lds(rocke_ir_builder_t* b,
                            rocke_conv_build_ctx_t* ctx,
                            int t,
                            rocke_ctl_staged_t* staged)
{
    const rocke_coalesced_tile_loader_t* loader = t ? &ctx->b_sync_loader : &ctx->a_sync_loader;
    rocke_value_t* smem = t ? ctx->B_smem : ctx->A_smem;
    if(!ctx->tf32_presplit_kouter)
    {
        rocke_coalesced_tile_loader_store_lds(b, loader, smem, staged);
        return;
    }
    const int small_col = t ? ctx->presplit_kouter_col_b : ctx->presplit_kouter_col_a;
    const bool pre_split = t ? ctx->gps_b : ctx->gps_a;
    for(int i = 0; i < staged->count; ++i)
        rocke_conv_tf32_presplit_store_ex(b,
                                          smem,
                                          staged->vecs[i].row,
                                          staged->vecs[i].col,
                                          staged->vecs[i].v,
                                          loader->load_vec,
                                          small_col,
                                          pre_split);
}

// Wgrad a_load_override: calls the sync coalesced loader with wgrad_dy_descriptor
// instead of the shared rocke_conv_a_descriptor, preserving Python's
// m_val-first / k_val-second SSA emission order inside the dy_descriptor closure.
static void wgrad_a_load_override(rocke_ir_builder_t* b,
                                  const rocke_implicit_gemm_conv_spec_t* /*spec*/,
                                  rocke_value_t* /*k_off*/, /* already in ctx->k_off_capture */
                                  rocke_value_t* A_dst,
                                  struct rocke_warp_grid* /*grid*/,
                                  void* /*input_cache_context*/,
                                  void* user)
{
    rocke_conv_build_ctx_t* ctx = (rocke_conv_build_ctx_t*)user;
    rocke_coalesced_tile_loader_load(b,
                                     &ctx->a_sync_loader,
                                     ctx->tid,
                                     A_dst,
                                     ctx->lds_k_outer ? wgrad_dy_descriptor_kouter
                                                      : wgrad_dy_descriptor,
                                     ctx,
                                     ctx->a_rsrc,
                                     NULL);
}

// ---------------------------------------------------------------------------
// Additional includes for split-K epilogue and ctx init helpers
// ---------------------------------------------------------------------------
#include "rocke/arena.h"
#include "rocke/helper_rocke.helpers.atoms.h"
#include "rocke/helper_rocke.helpers.distribution.h"
#include "rocke/helper_rocke.helpers.epilogues.h"
#include "rocke/helper_rocke.helpers.grid.h"
#include "rocke/helper_rocke.helpers.io.h"
#include "rocke/helper_rocke.helpers.schedule.h"

// ---------------------------------------------------------------------------
// Two-stage deterministic workspace store epilogue
// ---------------------------------------------------------------------------

/*
 * Emit per-lane f32 atomic-adds into the scratch accumulator for two_stage=True.
 * Mirrors Python _emit_wgrad_workspace_store_epilogue.
 *
 * Every CTA adds its partial into one of its group's R replica slabs:
 *   ws_ptr[(group * R + blockIdx.z % R) * wg_M * wg_N + c_m * wg_N + c_n]
 * so the reduction over split_k is done by the hardware atomics and Stage 2
 * (conv_wgrad_workspace_reduce) only folds the R slabs and casts.  R > 1 exists
 * because a dW-sized scratch is a few dozen cache lines and pointing every CTA
 * at one slab serialises the atomics in L2.
 *
 * The scratch is always f32 regardless of dtype_d; the dtype conversion happens
 * in Stage 2.  The caller must zero the scratch first -- these are adds.
 * Out-of-bounds elements are guarded by scf_if rather than a sentinel offset
 * (an atomic to a sentinel would compute a real address and fault).
 */
static void wgrad_emit_workspace_store_epilogue(rocke_ir_builder_t* b,
                                                const rocke_conv_build_ctx_t* ctx,
                                                const rocke_implicit_gemm_conv_wgrad_spec_t* spec,
                                                rocke_value_t* ws_ptr,
                                                int wg_M /*unused: bounds are kernargs*/,
                                                int wg_N /*unused: bounds are kernargs*/)
{
    (void)wg_M; /* bounds come from the ctx kernargs now */
    (void)wg_N;
    /* Mirrors Python _emit_wgrad_workspace_store_epilogue exactly.
     * Ordering of IR operations must match Python's line-by-line. */
    const rocke_mfma_atom_t* atom = ctx->atom;
    int mfmas_m = ctx->mfmas_m;
    int mfmas_n = ctx->mfmas_n;
    int c_per_lane = ctx->c_per_lane;

    /* 1. wg_M_v, wg_N_v -- Python: wg_M_v = b.const_i32(wg_M) */
    /* AOT: the GEMM extents are kernargs, not folded constants. */
    rocke_value_t* wg_M_v = ctx->p_wg_M;
    rocke_value_t* wg_N_v = ctx->p_wg_N;
    rocke_value_t* slab_v = rocke_b_mul(b, wg_M_v, wg_N_v);

    /* 2. slab_off -- Python: slab index = group * R + (block_id_z % R), elided
     *    entirely for the ungrouped R == 1 case so that path keeps its SSA
     *    numbering. */
    /* Every sub-expression is sequenced through a local: C++ leaves the
     * evaluation order of call arguments unspecified, and the builder hands
     * out SSA ids in call order, so an inline nest renumbers the module
     * against Python (which evaluates left-to-right). The order below is
     * Python's, statement for statement. */
    /* R is a build-time knob; the slab size is the runtime wg_M * wg_N. */
    const int reps = spec->ws_replicas;
    rocke_value_t* group_v = ctx->group_idx;
    rocke_value_t* slab_idx = NULL;
    /* Python replica_sel: a stream-K launch is one-dimensional and hashes its
     * linear CTA index into the replica instead of block_id_z. */
    if(group_v != NULL && reps > 1)
    {
        rocke_value_t* c_reps_a = rocke_b_const_i32(b, reps);
        rocke_value_t* grp_term = rocke_b_mul(b, group_v, c_reps_a);
        rocke_value_t* z = ctx->wgrad_replica_sel ? ctx->wgrad_replica_sel : rocke_b_block_id_z(b);
        rocke_value_t* c_reps_b = rocke_b_const_i32(b, reps);
        rocke_value_t* rep_term = rocke_b_mod(b, z, c_reps_b);
        slab_idx = rocke_b_add(b, grp_term, rep_term);
    }
    else if(group_v != NULL)
    {
        slab_idx = group_v;
    }
    else if(reps > 1)
    {
        rocke_value_t* z = ctx->wgrad_replica_sel ? ctx->wgrad_replica_sel : rocke_b_block_id_z(b);
        rocke_value_t* c_reps = rocke_b_const_i32(b, reps);
        slab_idx = rocke_b_mod(b, z, c_reps);
    }
    rocke_value_t* slab_off = NULL;
    if(slab_idx != NULL)
        slab_off = rocke_b_mul(b, slab_idx, slab_v);

    /* 3. Per-warp M/N offsets -- Python: warp_m_off = b.mul(warp_m_idx, ...) */
    rocke_value_t* warp_m_off
        = rocke_b_mul(b, ctx->warp_m_idx, rocke_b_const_i32(b, mfmas_m * spec->warp_tile_m));
    rocke_value_t* warp_n_off
        = rocke_b_mul(b, ctx->warp_n_idx, rocke_b_const_i32(b, mfmas_n * spec->warp_tile_n));
    rocke_value_t* block_warp_m_off = rocke_b_add(b, ctx->block_m_off_v, warp_m_off);
    rocke_value_t* block_warp_n_off = rocke_b_add(b, ctx->block_n_off_v, warp_n_off);

    /* 4-7. Per-slot (row, col) within the atom. WMMA (Python op is not None):
     * the result fragment is decoded through op.dst_layout(), as the WMMA
     * atomic epilogue does. MFMA: through the atom's C-warp distribution. */
    rocke_value_t* slot_rows[ROCKE_CONV_MAX_ACCS * 4];
    rocke_value_t* slot_cols[ROCKE_CONV_MAX_ACCS * 4];
    if(ctx->is_wmma)
    {
        const rocke_arch_layout_map_t* dst_map = rocke_mma_op_dst_layout(ctx->op, b);
        if(dst_map == NULL)
            return;
        for(int i = 0; i < c_per_lane; ++i)
            rocke_arch_layout_map_coord(dst_map, b, ctx->lane, i, &slot_rows[i], &slot_cols[i]);
    }
    else
    {
        /* 4. c_warp_params: compile-time lookup, no IR ops -- Python: c_warp_params(atom) */
        int m0, m_lane, m1, n_lane;
        if(rocke_b_c_warp_params(b, atom, &m0, &m_lane, &m1, &n_lane) != ROCKE_OK)
            return;

        /* 5. c_dist -- Python: c_dist = make_static_tile_distribution(make_c_warp_dstr_encoding) */
        rocke_tile_distribution_encoding_t* enc = rocke_make_c_warp_dstr_encoding(b, atom);
        if(enc == NULL)
            return;
        rocke_tile_distribution_t* c_dist = rocke_make_static_tile_distribution(b, enc);
        if(c_dist == NULL)
            return;

        /* 6. c_nlane, n_in_atom, m_blk -- Python ordering */
        rocke_value_t* c_nlane_v = rocke_b_const_i32(b, n_lane);
        rocke_value_t* n_in_atom = rocke_b_mod(b, ctx->lane, c_nlane_v);
        rocke_value_t* m_blk = rocke_b_div(b, ctx->lane, c_nlane_v);
        rocke_value_t* p_lane_subs[2] = {m_blk, n_in_atom};
        rocke_value_t* const* p_arr[1] = {p_lane_subs};
        int p_counts[1] = {2};

        /* 7. Pre-compute per-slot (row, col) within the atom */
        for(int i = 0; i < c_per_lane; ++i)
        {
            rocke_value_t* y0 = rocke_b_const_i32(b, i / m1);
            rocke_value_t* y1 = rocke_b_const_i32(b, i % m1);
            rocke_value_t* ys[2] = {y0, y1};
            rocke_value_t* out_x[2] = {NULL, NULL};
            rocke_tile_distribution_calculate_x(b, c_dist, ys, 2, p_arr, p_counts, 1, out_x, 2);
            slot_rows[i] = out_x[0];
            slot_cols[i] = out_x[1];
        }
    }

    /* 8. Main mi/ni/i loop */
    int flat = 0;
    for(int mi = 0; mi < mfmas_m; ++mi)
    {
        rocke_value_t* atom_m_base
            = rocke_b_add(b, block_warp_m_off, rocke_b_const_i32(b, mi * spec->warp_tile_m));

        for(int ni = 0; ni < mfmas_n; ++ni)
        {
            rocke_value_t* acc = ctx->final_accs[flat++];
            rocke_value_t* atom_n_base
                = rocke_b_add(b, block_warp_n_off, rocke_b_const_i32(b, ni * spec->warp_tile_n));

            for(int i = 0; i < c_per_lane; ++i)
            {
                rocke_value_t* c_m = rocke_b_add(b, atom_m_base, slot_rows[i]);
                rocke_value_t* c_n = rocke_b_add(b, atom_n_base, slot_cols[i]);
                rocke_value_t* val_f32 = rocke_b_vec_extract(b, acc, i);

                /* OOB guard: scf_if instead of sentinel -- an atomic to a
                 * sentinel offset would compute a real address and fault. */
                rocke_value_t* m_ok = rocke_b_cmp_lt(b, c_m, wg_M_v);
                rocke_value_t* n_ok = rocke_b_cmp_lt(b, c_n, wg_N_v);
                rocke_value_t* in_bounds = rocke_b_land(b, m_ok, n_ok);

                rocke_if_t if_op = rocke_b_scf_if(b, in_bounds);
                rocke_b_region_enter(b, if_op.then_region);
                {
                    rocke_value_t* ws_off = rocke_b_add(b, rocke_b_mul(b, c_m, wg_N_v), c_n);
                    if(slab_off != NULL)
                        ws_off = rocke_b_add(b, slab_off, ws_off);
                    rocke_b_global_atomic_add(b, ws_ptr, ws_off, val_f32, NULL);
                }
                rocke_b_region_leave(b);
            }
        }
    }
}

// Split-K atomic epilogue for wgrad
// ---------------------------------------------------------------------------

/*
 * Emit per-lane atomic-adds into dW for split_k > 1.
 * Mirrors Python _emit_wgrad_split_k_epilogue for fp32, bf16, and fp16 outputs.
 *
 * fp32: scalar global_atomic_add per slot (exact, monotonic).
 * fp16/bf16: _emit_single_packed_atomic per slot -- packs into <2 x dtype> with
 *   the correct even/odd column placement, then global_atomic_add_pk_f16/bf16.
 *   Note: each CTA rounds its partial to output precision before the atomic add,
 *   so accumulation error grows with split_k.  For large split_k consider using
 *   an fp32 workspace and downcasting after the kernel completes.
 */
/* Python _row_addr: c_m, or c_m + group*kpg on the grouped path. */
static rocke_value_t* wgrad_row_addr(rocke_ir_builder_t* b,
                                     rocke_value_t* c_m,
                                     rocke_value_t* group,
                                     rocke_value_t* c_kpg)
{
    if(group == NULL)
        return c_m;
    rocke_value_t* g_base = rocke_b_mul(b, group, c_kpg);
    return rocke_b_add(b, c_m, g_base);
}

static void wgrad_emit_split_k_epilogue_f32(rocke_ir_builder_t* b,
                                            const rocke_conv_build_ctx_t* ctx,
                                            const rocke_implicit_gemm_conv_wgrad_spec_t* spec,
                                            rocke_value_t* dw_ptr,
                                            int wg_M /*unused: bounds are kernargs*/,
                                            int wg_N /*unused: bounds are kernargs*/)
{
    (void)wg_M; /* bounds come from the ctx kernargs now */
    (void)wg_N;
    const rocke_mfma_atom_t* atom = ctx->atom;
    int mfmas_m = ctx->mfmas_m;
    int mfmas_n = ctx->mfmas_n;
    int c_per_lane = ctx->c_per_lane;
    const char* dtype_d = spec->dtype_d ? spec->dtype_d : "fp16";
    bool is_fp32 = (strcmp(dtype_d, "fp32") == 0);
    bool is_bf16 = (strcmp(dtype_d, "bf16") == 0);
    (void)is_bf16; /* used conditionally below */

    /* Python emission order: warp offsets first, then c_warp_params / c_dist. */
    rocke_value_t* warp_m_off_v
        = rocke_b_mul(b, ctx->warp_m_idx, rocke_b_const_i32(b, mfmas_m * spec->warp_tile_m));
    rocke_value_t* warp_n_off_v
        = rocke_b_mul(b, ctx->warp_n_idx, rocke_b_const_i32(b, mfmas_n * spec->warp_tile_n));
    rocke_value_t* block_warp_m_off = rocke_b_add(b, ctx->block_m_off_v, warp_m_off_v);
    rocke_value_t* block_warp_n_off = rocke_b_add(b, ctx->block_n_off_v, warp_n_off_v);

    int m0, m_lane, m1, n_lane;
    if(rocke_b_c_warp_params(b, atom, &m0, &m_lane, &m1, &n_lane) != ROCKE_OK)
        return;

    rocke_tile_distribution_encoding_t* enc = rocke_make_c_warp_dstr_encoding(b, atom);
    if(enc == NULL)
        return;
    rocke_tile_distribution_t* c_dist = rocke_make_static_tile_distribution(b, enc);
    if(c_dist == NULL)
        return;

    rocke_value_t* c_nlane_v = rocke_b_const_i32(b, n_lane);
    rocke_value_t* n_in_atom = rocke_b_mod(b, ctx->lane, c_nlane_v);
    rocke_value_t* m_blk = rocke_b_div(b, ctx->lane, c_nlane_v);
    rocke_value_t* p_lane_subs[2] = {m_blk, n_in_atom};
    rocke_value_t* const* p_arr[1] = {p_lane_subs};
    int p_counts[1] = {2};

    /* Pre-compute per-slot (row, col) within the atom.
     * Python creates wg_M_v / wg_N_v AFTER this decode loop, so defer them.
     * Python: kc_m1 = c_warp_params(atom)[2] = m1 (index 2, not m0=index 0).
     * ys = [i // kc_m1, i % kc_m1] -> [i // m1, i % m1]. */
    rocke_value_t* slot_rows[ROCKE_CONV_MAX_ACCS * 4]; /* generous */
    rocke_value_t* slot_cols[ROCKE_CONV_MAX_ACCS * 4];
    for(int i = 0; i < c_per_lane; ++i)
    {
        rocke_value_t* y0 = rocke_b_const_i32(b, i / m1); /* i // kc_m1 */
        rocke_value_t* y1 = rocke_b_const_i32(b, i % m1); /* i % kc_m1 */
        rocke_value_t* ys[2] = {y0, y1};
        rocke_value_t* out_x[2] = {NULL, NULL};
        rocke_tile_distribution_calculate_x(b, c_dist, ys, 2, p_arr, p_counts, 1, out_x, 2);
        slot_rows[i] = out_x[0];
        slot_cols[i] = out_x[1];
    }

    /* Python creates wg_M_v / wg_N_v after the slot decode loop. */
    /* AOT: the GEMM extents are kernargs, not folded constants. */
    rocke_value_t* wg_M_v = ctx->p_wg_M;
    rocke_value_t* wg_N_v = ctx->p_wg_N;
    /* Grouped: Python _c_kpg = params["p_kpg"]; the atomic row lands in the
     * group's absolute output-channel slab (_row_addr) while the bounds stay on
     * the per-group row. */
    rocke_value_t* c_kpg_e = ctx->group_idx != NULL ? ctx->p_kpg : NULL;

    int flat = 0;
    for(int mi = 0; mi < mfmas_m; ++mi)
    {
        /* atom_m_base = add(block_warp_m_off, mi * warp_tile_m) */
        rocke_value_t* atom_m_base
            = rocke_b_add(b, block_warp_m_off, rocke_b_const_i32(b, mi * spec->warp_tile_m));
        for(int ni = 0; ni < mfmas_n; ++ni)
        {
            rocke_value_t* acc = ctx->final_accs[flat++];
            rocke_value_t* atom_n_base
                = rocke_b_add(b, block_warp_n_off, rocke_b_const_i32(b, ni * spec->warp_tile_n));

            for(int i = 0; i < c_per_lane; ++i)
            {
                rocke_value_t* c_m = rocke_b_add(b, atom_m_base, slot_rows[i]);
                rocke_value_t* c_n = rocke_b_add(b, atom_n_base, slot_cols[i]);
                /* Python: val = vec_extract evaluated before _emit_scalar_atomic body */
                rocke_value_t* val_f32 = rocke_b_vec_extract(b, acc, i);

                if(is_fp32)
                {
                    /* _emit_scalar_atomic fp32 path:
                     *   c_off = add(mul(c_m, wg_N_v), c_n)
                     *   ok    = land(cmp_lt(c_m, wg_M_v), cmp_lt(c_n, wg_N_v))
                     *   scf_if(ok): global_atomic_add(ptr, c_off, val) */
                    rocke_value_t* row = wgrad_row_addr(b, c_m, ctx->group_idx, c_kpg_e);
                    rocke_value_t* c_off = rocke_b_add(b, rocke_b_mul(b, row, wg_N_v), c_n);
                    rocke_value_t* m_ok = rocke_b_cmp_lt(b, c_m, wg_M_v);
                    rocke_value_t* n_ok = rocke_b_cmp_lt(b, c_n, wg_N_v);
                    rocke_value_t* ok = rocke_b_land(b, m_ok, n_ok);
                    rocke_if_t if_op = rocke_b_scf_if(b, ok);
                    rocke_b_region_enter(b, if_op.then_region);
                    rocke_b_global_atomic_add(b, dw_ptr, c_off, val_f32, NULL);
                    rocke_b_region_leave(b);
                }
                else
                {
                    /* _emit_single_packed_atomic for fp16/bf16:
                     *   zero = trunc_f32_to_dtype(const_f32(0.0))
                     *   val  = trunc_f32_to_dtype(val_f32)
                     *   m_ok = cmp_lt(c_m, wg_M_v); n_ok = cmp_lt(c_n, wg_N_v)
                     *   scf_if(land(m_ok, n_ok)):
                     *     c_n_is_odd = mod(c_n, 2)
                     *     is_odd = cmp_ne(c_n_is_odd, 0)
                     *     c_n_even  = sub(c_n, c_n_is_odd)
                     *     c_off_even = add(mul(c_m, wg_N_v), c_n_even)
                     *     v_even = select(is_odd, zero, val)
                     *     v_odd  = select(is_odd, val, zero)
                     *     vec    = vec_pack([v_even, v_odd])
                     *     global_atomic_add_pk_f16/bf16(ptr, c_off_even, vec) */
                    rocke_value_t* zero
                        = (is_bf16) ? rocke_b_trunc_f32_to_bf16(b, rocke_b_const_f32(b, 0.0))
                                    : rocke_b_trunc_f32_to_f16(b, rocke_b_const_f32(b, 0.0));
                    rocke_value_t* val = (is_bf16) ? rocke_b_trunc_f32_to_bf16(b, val_f32)
                                                   : rocke_b_trunc_f32_to_f16(b, val_f32);
                    rocke_value_t* m_ok = rocke_b_cmp_lt(b, c_m, wg_M_v);
                    rocke_value_t* n_ok = rocke_b_cmp_lt(b, c_n, wg_N_v);
                    rocke_value_t* ok = rocke_b_land(b, m_ok, n_ok);
                    rocke_if_t if_op = rocke_b_scf_if(b, ok);
                    rocke_b_region_enter(b, if_op.then_region);
                    {
                        rocke_value_t* c2 = rocke_b_const_i32(b, 2);
                        rocke_value_t* c_n_is_odd = rocke_b_mod(b, c_n, c2);
                        rocke_value_t* is_odd
                            = rocke_b_cmp_ne(b, c_n_is_odd, rocke_b_const_i32(b, 0));
                        rocke_value_t* c_n_even = rocke_b_sub(b, c_n, c_n_is_odd);
                        rocke_value_t* row = wgrad_row_addr(b, c_m, ctx->group_idx, c_kpg_e);
                        rocke_value_t* c_off_even
                            = rocke_b_add(b, rocke_b_mul(b, row, wg_N_v), c_n_even);
                        rocke_value_t* v_even = rocke_b_select(b, is_odd, zero, val);
                        rocke_value_t* v_odd = rocke_b_select(b, is_odd, val, zero);
                        rocke_value_t* elems[2] = {v_even, v_odd};
                        rocke_value_t* vec = rocke_b_vec_pack(b, elems, 2, val->type);
                        if(is_bf16)
                            rocke_b_global_atomic_add_pk_bf16(b, dw_ptr, c_off_even, vec, NULL);
                        else
                            rocke_b_global_atomic_add_pk_f16(b, dw_ptr, c_off_even, vec, NULL);
                    }
                    rocke_b_region_leave(b);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Wgrad split-K WMMA epilogue
// Mirrors Python _emit_wgrad_split_k_epilogue_wmma: the per-slot (row, col)
// comes from the WMMA result layout (op.dst_layout().coord), not from the
// MFMA distribution decoder, so it needs no ctx->atom.
//   fp32      -- scalar global_atomic_add per element.
//   fp16/bf16 -- one packed <2 x dtype> atomic per element, value in its half
//                and zero in the partner (the validator guarantees an even
//                dW row length, so the pair is dword-aligned).
// The caller must zero-initialise dW before launch.
// ---------------------------------------------------------------------------
static void wgrad_emit_split_k_epilogue_wmma(rocke_ir_builder_t* b,
                                             const rocke_conv_build_ctx_t* ctx,
                                             const rocke_implicit_gemm_conv_wgrad_spec_t* spec,
                                             rocke_value_t* dw_ptr)
{
    const rocke_mmaop_t* op = ctx->op;
    int mfmas_m = ctx->mfmas_m;
    int mfmas_n = ctx->mfmas_n;
    const char* dtype_d = spec->dtype_d ? spec->dtype_d : "fp16";
    bool is_fp32 = (strcmp(dtype_d, "fp32") == 0);
    bool is_bf16 = (strcmp(dtype_d, "bf16") == 0);

    rocke_value_t* warp_m_off
        = rocke_b_mul(b, ctx->warp_m_idx, rocke_b_const_i32(b, mfmas_m * spec->warp_tile_m));
    rocke_value_t* warp_n_off
        = rocke_b_mul(b, ctx->warp_n_idx, rocke_b_const_i32(b, mfmas_n * spec->warp_tile_n));
    rocke_value_t* block_warp_m_off = rocke_b_add(b, ctx->block_m_off_v, warp_m_off);
    rocke_value_t* block_warp_n_off = rocke_b_add(b, ctx->block_n_off_v, warp_n_off);

    /* AOT: the GEMM extents are kernargs, not folded constants. */
    rocke_value_t* wg_M_v = ctx->p_wg_M;
    rocke_value_t* wg_N_v = ctx->p_wg_N;
    /* Grouped: the atomic row lands in the group's output-channel slab
     * (Python _row_addr) while the bounds stay on the per-group row. */
    rocke_value_t* c_kpg_e = ctx->group_idx != NULL ? ctx->p_kpg : NULL;

    const rocke_arch_layout_map_t* c_map = rocke_mma_op_dst_layout(op, b);

    int flat = 0;
    for(int mi = 0; mi < mfmas_m; ++mi)
    {
        rocke_value_t* atom_m_base
            = rocke_b_add(b, block_warp_m_off, rocke_b_const_i32(b, mi * spec->warp_tile_m));
        for(int ni = 0; ni < mfmas_n; ++ni)
        {
            rocke_value_t* acc = ctx->final_accs[flat++];
            rocke_value_t* atom_n_base
                = rocke_b_add(b, block_warp_n_off, rocke_b_const_i32(b, ni * spec->warp_tile_n));
            for(int i = 0; i < op->dst.frag_len; ++i)
            {
                rocke_value_t* row_off = NULL;
                rocke_value_t* col_off = NULL;
                rocke_arch_layout_map_coord(c_map, b, ctx->lane, i, &row_off, &col_off);
                rocke_value_t* c_m = rocke_b_add(b, atom_m_base, row_off);
                rocke_value_t* c_n = rocke_b_add(b, atom_n_base, col_off);

                if(is_fp32)
                {
                    /* Python: the element is extracted inside the bounds check. */
                    rocke_value_t* m_ok = rocke_b_cmp_lt(b, c_m, wg_M_v);
                    rocke_value_t* n_ok = rocke_b_cmp_lt(b, c_n, wg_N_v);
                    rocke_value_t* row = wgrad_row_addr(b, c_m, ctx->group_idx, c_kpg_e);
                    rocke_value_t* c_off = rocke_b_add(b, rocke_b_mul(b, row, wg_N_v), c_n);
                    rocke_if_t if_op = rocke_b_scf_if(b, rocke_b_land(b, m_ok, n_ok));
                    rocke_b_region_enter(b, if_op.then_region);
                    rocke_b_global_atomic_add(
                        b, dw_ptr, c_off, rocke_b_vec_extract(b, acc, i), NULL);
                    rocke_b_region_leave(b);
                    continue;
                }

                /* Python _emit_single_packed_atomic: the element is extracted by
                 * the caller, before the pair is built. */
                rocke_value_t* val_f32 = rocke_b_vec_extract(b, acc, i);
                rocke_value_t* zero = is_bf16
                                          ? rocke_b_trunc_f32_to_bf16(b, rocke_b_const_f32(b, 0.0))
                                          : rocke_b_trunc_f32_to_f16(b, rocke_b_const_f32(b, 0.0));
                rocke_value_t* val = is_bf16 ? rocke_b_trunc_f32_to_bf16(b, val_f32)
                                             : rocke_b_trunc_f32_to_f16(b, val_f32);
                rocke_value_t* m_ok = rocke_b_cmp_lt(b, c_m, wg_M_v);
                rocke_value_t* n_ok = rocke_b_cmp_lt(b, c_n, wg_N_v);
                rocke_if_t if_op = rocke_b_scf_if(b, rocke_b_land(b, m_ok, n_ok));
                rocke_b_region_enter(b, if_op.then_region);
                {
                    rocke_value_t* c_n_is_odd = rocke_b_mod(b, c_n, rocke_b_const_i32(b, 2));
                    rocke_value_t* is_odd = rocke_b_cmp_ne(b, c_n_is_odd, rocke_b_const_i32(b, 0));
                    rocke_value_t* c_n_even = rocke_b_sub(b, c_n, c_n_is_odd);
                    rocke_value_t* row = wgrad_row_addr(b, c_m, ctx->group_idx, c_kpg_e);
                    rocke_value_t* c_off_even
                        = rocke_b_add(b, rocke_b_mul(b, row, wg_N_v), c_n_even);
                    rocke_value_t* v_even = rocke_b_select(b, is_odd, zero, val);
                    rocke_value_t* v_odd = rocke_b_select(b, is_odd, val, zero);
                    rocke_value_t* elems[2] = {v_even, v_odd};
                    rocke_value_t* vec = rocke_b_vec_pack(b, elems, 2, val->type);
                    if(is_bf16)
                        rocke_b_global_atomic_add_pk_bf16(b, dw_ptr, c_off_even, vec, NULL);
                    else
                        rocke_b_global_atomic_add_pk_f16(b, dw_ptr, c_off_even, vec, NULL);
                }
                rocke_b_region_leave(b);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Wgrad split-K cshuffle epilogue
// Mirrors Python _emit_wgrad_split_k_cshuffle_epilogue:
//   CShuffleEpilogue.from_grid(atom, grid, max_store_vec=vec_c)
//       .atomic_store(b, accs, dw_ptr=dW, wg_N=wg_N_v, bounds=(wg_M_v, wg_N_v))
// vec_c is the spec's vector_size_c when set; otherwise it uses split_k=1
// semantics (same as the non-atomic cshuffle path) because the cshuffle atomic
// path is not contraindicated by wide store_vec.
// groups > 1 is not supported for C++ wgrad (rejected by the validator).
// ---------------------------------------------------------------------------
static void wgrad_emit_split_k_cshuffle_epilogue(rocke_ir_builder_t* b,
                                                 const rocke_conv_build_ctx_t* ctx,
                                                 const rocke_implicit_gemm_conv_wgrad_spec_t* spec,
                                                 rocke_value_t* dw_ptr,
                                                 int wg_M,
                                                 int wg_N)
{
    const char* dtype_d = spec->dtype_d ? spec->dtype_d : "fp16";
    (void)wg_M; /* bounds come from the ctx kernargs now */
    (void)wg_N;
    /* wgrad_atomic_store_vec(): vector_size_c, else split_k=1 semantics. */
    const int vec_c = wgrad_atomic_store_vec(spec);

    /* WMMA reads the result through op.dst_layout() (Python _cshuffle_epilogue). */
    rocke_cshuffle_epilogue_t cepi
        = ctx->is_wmma ? rocke_cshuffle_epilogue_from_grid_op(ctx->op, &ctx->grid, vec_c)
                       : rocke_cshuffle_epilogue_from_grid(ctx->atom, &ctx->grid, vec_c);
    cepi.out_dtype = dtype_d;

    rocke_cshuffle_epilogue_atomic_store(b,
                                         &cepi,
                                         ctx->final_accs,
                                         ctx->num_final_accs,
                                         dw_ptr,
                                         ctx->p_wg_N,
                                         ctx->p_wg_M,
                                         ctx->p_wg_N);
}

// ---------------------------------------------------------------------------
// Wgrad direct epilogue (split_k == 1, default path)
// Mirrors Python _emit_wgrad_direct_epilogue:
//   DirectEpilogue(atom, grid, out_dtype).store(b, accs, addr_fn=dw_addr,
//       d_rsrc=dw_rsrc, bounds=(wg_M, wg_N))
// where dw_addr queries dW_desc with ("k_out"=m_val, "n_wg"=n_val).
// ---------------------------------------------------------------------------

struct WgradDwAddrCtx
{
    rocke_tensor_descriptor_t* dW_desc;
    /* Grouped: the per-group row m_val gains group*kpg (Python dw_addr). */
    rocke_value_t* group;
    rocke_value_t* c_kpg;
};

static rocke_value_t* wgrad_dw_addr(rocke_ir_builder_t* b,
                                    rocke_value_t* m_global,
                                    rocke_value_t* n_global,
                                    rocke_value_t** out_valid,
                                    void* user)
{
    WgradDwAddrCtx* wc = static_cast<WgradDwAddrCtx*>(user);
    if(wc->group != NULL)
    {
        /* Python: m_g = b_.add(m_val, b_.mul(group, _c_kpg)) */
        rocke_value_t* g_base = rocke_b_mul(b, wc->group, wc->c_kpg);
        m_global = rocke_b_add(b, m_global, g_base);
    }
    /* Python: dW_desc.offset(b_, k_out=m_val, n_wg=n_val)
     * dW_desc top-level coords: ("k_out" = output channel, "n_wg" = filter+chan).
     * The epilogue calls addr_fn(m_global=output_channel, n_global=filter+channel). */
    const char* names[2] = {"k_out", "n_wg"};
    rocke_value_t* vals[2] = {m_global, n_global};
    rocke_value_t* off = NULL;
    rocke_value_t* valid = NULL;
    rocke_transforms_descriptor_offset(b, wc->dW_desc, names, vals, 2, &off, &valid);
    if(out_valid)
        *out_valid = valid;
    return off;
}

/* Pointwise dW addr: flat offset = k_out * wg_N + n_wg, always valid.
 * Python: def dw_addr(b_, m_val, n_val): return b_.add(b_.mul(m_val, _c_N), n_val), 1 */
static rocke_value_t* wgrad_dw_addr_pointwise(rocke_ir_builder_t* b,
                                              rocke_value_t* m_global,
                                              rocke_value_t* n_global,
                                              rocke_value_t** out_valid,
                                              void* user)
{
    rocke_value_t* c_N = (rocke_value_t*)user;
    rocke_value_t* off = rocke_b_add(b, rocke_b_mul(b, m_global, c_N), n_global);
    if(out_valid)
        *out_valid = rocke_b_const_i32(b, 1);
    return off;
}

/* dW descriptor, built at the point of use.
 *
 * Python builds it inside the epilogue rather than up front, so its stride
 * constant lands after the K-loop; building it earlier would shift every SSA
 * id in between and break byte-identity. */
static rocke_tensor_descriptor_t* wgrad_build_dw_descriptor(rocke_ir_builder_t* b,
                                                            const rocke_conv_build_ctx_t* ctx)
{
    rocke_conv_dyn_desc_opts_t opts;
    memset(&opts, 0, sizeof(opts));
    opts.name = ctx->p->is_3d ? "dW_kzyxc" : "dW_kyxc";
    opts.stride_n = ctx->p_dW_stride_k;
    opts.stride_di = ctx->p_dW_stride_z;
    opts.stride_hi = ctx->p_dW_stride_y;
    opts.stride_wi = ctx->p_dW_stride_x;
    opts.channel_y.mult = ctx->p_magic_n_Y_mult;
    opts.channel_y.shift = ctx->p_magic_n_Y_shift;
    opts.channel_x.mult = ctx->p_magic_n_X_mult;
    opts.channel_x.shift = ctx->p_magic_n_X_shift;
    opts.channel_c.mult = ctx->p_magic_n_cpg_mult;
    opts.channel_c.shift = ctx->p_magic_n_cpg_shift;
    return (rocke_tensor_descriptor_t*)rocke_conv_make_b_descriptor_dynamic_opts(
        b, ctx, "n_wg", &opts);
}

static void wgrad_emit_direct_epilogue(rocke_ir_builder_t* b,
                                       const rocke_conv_build_ctx_t* ctx,
                                       const rocke_implicit_gemm_conv_wgrad_spec_t* spec,
                                       rocke_value_t* dw_rsrc,
                                       int wg_M,
                                       int wg_N)
{
    /* AOT: the store bounds are the p_wg_M / p_wg_N kernargs. */
    (void)wg_M;
    (void)wg_N;
    const char* dtype_d = spec->dtype_d ? spec->dtype_d : "fp16";

    if(!ctx->is_wmma)
    {
        /* MFMA path: use DirectEpilogue.store with wgrad addr fn */
        rocke_direct_epilogue_t epi;
        epi.atom = ctx->atom;
        epi.grid = ctx->grid;
        epi.out_dtype = dtype_d;

        if(ctx->is_pointwise)
        {
            /* Pointwise: Python _emit_wgrad_direct_epilogue emits _c_N FIRST:
             *   _c_N = b.const_i32(wg_N)                      <- first
             *   bounds = (b.const_i32(wg_M), b.const_i32(wg_N)) <- second/third */
            rocke_value_t* c_N = ctx->p_wg_N;
            rocke_value_t* bound_m = ctx->p_wg_M;
            rocke_value_t* bound_n = ctx->p_wg_N;
            rocke_direct_epilogue_store(b,
                                        &epi,
                                        ctx->final_accs,
                                        ctx->num_final_accs,
                                        wgrad_dw_addr_pointwise,
                                        (void*)c_N,
                                        dw_rsrc,
                                        bound_m,
                                        bound_n,
                                        false);
        }
        else
        {
            WgradDwAddrCtx addr_ctx;
            /* Built here, where Python builds it: its stride constant must
             * land at this point in the SSA sequence. */
            addr_ctx.dW_desc = wgrad_build_dw_descriptor(b, ctx);
            addr_ctx.group = ctx->group_idx;
            addr_ctx.c_kpg = ctx->group_idx != NULL ? ctx->p_kpg : NULL;
            rocke_value_t* bound_m = ctx->p_wg_M;
            rocke_value_t* bound_n = ctx->p_wg_N;
            rocke_direct_epilogue_store(b,
                                        &epi,
                                        ctx->final_accs,
                                        ctx->num_final_accs,
                                        wgrad_dw_addr,
                                        &addr_ctx,
                                        dw_rsrc,
                                        bound_m,
                                        bound_n,
                                        false);
        }
        return;
    }

    /* WMMA path: mirrors Python _emit_wgrad_direct_epilogue_wmma.
     * op.dst_layout().coord(b, lane, i) gives per-slot (row_off, col_off);
     * dW_desc.offset(k_out=m_val, n_wg=n_val) gives the byte offset. */
    const rocke_mmaop_t* op = ctx->op;
    int mfmas_m = ctx->mfmas_m;
    int mfmas_n = ctx->mfmas_n;

    rocke_value_t* warp_m_off
        = rocke_b_mul(b, ctx->warp_m_idx, rocke_b_const_i32(b, mfmas_m * spec->warp_tile_m));
    rocke_value_t* warp_n_off
        = rocke_b_mul(b, ctx->warp_n_idx, rocke_b_const_i32(b, mfmas_n * spec->warp_tile_n));
    /* Python builds the dW descriptor after the warp offsets on the WMMA
     * path, so its stride constant lands here. */
    rocke_tensor_descriptor_t* dW_desc
        = ctx->is_pointwise ? NULL : wgrad_build_dw_descriptor(b, ctx);

    /* AOT: bounds are the p_wg_M / p_wg_N kernargs. */
    rocke_value_t* c_M = ctx->p_wg_M;
    rocke_value_t* c_N = ctx->p_wg_N;

    bool _fp32_out = (strcmp(dtype_d, "fp32") == 0);
    bool _bf16_out = (strcmp(dtype_d, "bf16") == 0);
    int elem_bytes = _fp32_out ? 4 : 2;

    bool _is_pw = ctx->is_pointwise;
    rocke_value_t* c_wgN_wmma = _is_pw ? rocke_b_const_i32(b, wg_N) : NULL;

    const rocke_arch_layout_map_t* c_map = rocke_mma_op_dst_layout(op, b);
    rocke_value_t* c0 = ctx->c0;

    int flat = 0;
    for(int mi = 0; mi < mfmas_m; ++mi)
    {
        for(int ni = 0; ni < mfmas_n; ++ni)
        {
            rocke_value_t* acc = ctx->final_accs[flat++];

            rocke_value_t* m_inner = rocke_b_add(b, ctx->block_m_off_v, warp_m_off);
            rocke_value_t* m_const = rocke_b_const_i32(b, mi * spec->warp_tile_m);
            rocke_value_t* atom_m_off = rocke_b_add(b, m_inner, m_const);

            rocke_value_t* n_inner = rocke_b_add(b, ctx->block_n_off_v, warp_n_off);
            rocke_value_t* n_const = rocke_b_const_i32(b, ni * spec->warp_tile_n);
            rocke_value_t* atom_n_off = rocke_b_add(b, n_inner, n_const);

            for(int i = 0; i < op->dst.frag_len; ++i)
            {
                rocke_value_t* row_off = NULL;
                rocke_value_t* col_off = NULL;
                rocke_arch_layout_map_coord(c_map, b, ctx->lane, i, &row_off, &col_off);

                rocke_value_t* m_val = rocke_b_add(b, atom_m_off, row_off);
                rocke_value_t* n_val = rocke_b_add(b, atom_n_off, col_off);
                rocke_value_t* m_ok = rocke_b_cmp_lt(b, m_val, c_M);
                rocke_value_t* n_ok = rocke_b_cmp_lt(b, n_val, c_N);
                rocke_value_t* ok = rocke_b_land(b, m_ok, n_ok);
                rocke_value_t* v_f32 = rocke_b_vec_extract(b, acc, i);

                /* dW_desc.offset(k_out=m_val, n_wg=n_val)
                 * Pointwise: flat offset = m_val * wg_N + n_val */
                rocke_value_t* d_off_elems = NULL;
                if(_is_pw)
                {
                    d_off_elems = rocke_b_add(b, rocke_b_mul(b, m_val, c_wgN_wmma), n_val);
                }
                else
                {
                    const char* names[2] = {"k_out", "n_wg"};
                    rocke_value_t* vals[2] = {m_val, n_val};
                    rocke_value_t* valid = NULL;
                    rocke_transforms_descriptor_offset(
                        b, dW_desc, names, vals, 2, &d_off_elems, &valid);
                }
                rocke_value_t* d_off_bytes
                    = rocke_b_mul(b, d_off_elems, rocke_b_const_i32(b, elem_bytes));
                rocke_value_t* safe_off = rocke_b_select(
                    b, ok, d_off_bytes, rocke_b_const_i32(b, (int64_t)((1u << 31) - 1u)));
                if(_fp32_out)
                    rocke_b_buffer_store_f32(b, dw_rsrc, safe_off, c0, v_f32);
                else if(_bf16_out)
                    rocke_b_buffer_store_bf16(
                        b, dw_rsrc, safe_off, c0, rocke_b_trunc_f32_to_bf16(b, v_f32));
                else
                    rocke_b_buffer_store_f16(
                        b, dw_rsrc, safe_off, c0, rocke_b_trunc_f32_to_f16(b, v_f32));
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Wgrad ctx init -- mirrors rocke_conv_build_ctx_init but uses wgrad param names
// and sets the wg_K K-loop bound (not K_gemm from an adapter problem).
// ---------------------------------------------------------------------------

/* Python _emit_wgrad_zero_flag_clear (ungrouped: the C++ engine builds no
 * grouped split-K kernel). K slice 0 stores zeros over its in-bounds dW tile,
 * releases them, and thread 0 writes the token's high then low ready word.
 * Each subexpression is bound to a temp in Python's left-to-right order. */
static void wgrad_emit_zero_flag_clear(rocke_ir_builder_t* b,
                                       rocke_conv_build_ctx_t* ctx,
                                       const rocke_implicit_gemm_conv_wgrad_spec_t* spec)
{
    rocke_value_t* wg_M_v = ctx->p_wg_M;
    rocke_value_t* wg_N_v = ctx->p_wg_N;
    rocke_value_t* c0 = rocke_b_const_i32(b, 0);
    const int tile_m = spec->tile_m;
    const int tile_n = spec->tile_n;
    rocke_value_t* by = rocke_b_block_id_y(b);
    rocke_value_t* t_y = rocke_b_mul(b, by, ctx->p_num_pid_n);
    rocke_value_t* bx = rocke_b_block_id_x(b);
    rocke_value_t* tile_idx = rocke_b_add(b, t_y, bx);
    rocke_value_t* c2 = rocke_b_const_i32(b, 2);
    rocke_value_t* w_lo = rocke_b_to_sgpr_u32(b, rocke_b_mul(b, tile_idx, c2));
    rocke_value_t* c1 = rocke_b_const_i32(b, 1);
    rocke_value_t* w_hi = rocke_b_to_sgpr_u32(b, rocke_b_add(b, w_lo, c1));
    rocke_value_t* row0 = ctx->block_m_off_v;
    rocke_value_t* tid = ctx->tid;
    ctx->zf_w_lo = w_lo;
    ctx->zf_w_hi = w_hi;
    ctx->zf_c0 = c0;
    rocke_value_t* is_first = rocke_b_cmp_eq(b, ctx->zf_slice, c0);
    rocke_if_t first = rocke_b_scf_if(b, is_first);
    rocke_b_region_enter(b, first.then_region);
    {
        const int elems = tile_m * tile_n;
        rocke_value_t* c_elems = rocke_b_const_i32(b, elems);
        rocke_value_t* c_bs = rocke_b_const_i32(b, rocke_wgrad_conv_spec_block_size(spec));
        rocke_for_t loop = rocke_b_scf_for(b, c0, c_elems, c_bs, "zf_e");
        rocke_b_region_enter(b, loop.body);
        {
            rocke_value_t* e = rocke_b_add(b, loop.iv, tid);
            rocke_value_t* m = rocke_b_div(b, e, rocke_b_const_i32(b, tile_n));
            rocke_value_t* n = rocke_b_mod(b, e, rocke_b_const_i32(b, tile_n));
            rocke_value_t* c_m = rocke_b_add(b, ctx->block_m_off_v, m);
            rocke_value_t* c_n = rocke_b_add(b, ctx->block_n_off_v, n);
            rocke_value_t* c_el = rocke_b_const_i32(b, elems);
            rocke_value_t* e_ok = rocke_b_cmp_lt(b, e, c_el);
            rocke_value_t* m_ok = rocke_b_cmp_lt(b, c_m, wg_M_v);
            rocke_value_t* n_ok = rocke_b_cmp_lt(b, c_n, wg_N_v);
            rocke_value_t* mn_ok = rocke_b_land(b, m_ok, n_ok);
            rocke_value_t* ok = rocke_b_land(b, e_ok, mn_ok);
            rocke_if_t st = rocke_b_scf_if(b, ok);
            rocke_b_region_enter(b, st.then_region);
            {
                rocke_value_t* r = rocke_b_add(b, row0, m);
                rocke_value_t* rr = rocke_b_mul(b, r, wg_N_v);
                rocke_value_t* off = rocke_b_add(b, rr, c_n);
                rocke_value_t* zero = rocke_b_const_f32(b, 0.0);
                rocke_b_global_store(b, ctx->D, off, zero, 4);
            }
            rocke_b_region_leave(b);
        }
        rocke_b_region_leave(b);
        rocke_b_fence(b, "agent", "release");
        rocke_b_sync(b);
        rocke_value_t* t0 = rocke_b_cmp_eq(b, tid, c0);
        rocke_if_t one = rocke_b_scf_if(b, t0);
        rocke_b_region_enter(b, one.then_region);
        rocke_b_global_flag_store(b, ctx->zf_flags, w_hi, ctx->zf_tok_hi, "agent", "monotonic");
        rocke_b_global_flag_store(b, ctx->zf_flags, w_lo, ctx->zf_tok_lo, "agent", "release");
        rocke_b_region_leave(b);
    }
    rocke_b_region_leave(b);
}

/* The epilogue half of Python _emit_wgrad_zero_flag_clear (its _wait). */
static void wgrad_emit_zero_flag_wait(rocke_ir_builder_t* b,
                                      rocke_conv_build_ctx_t* ctx,
                                      const rocke_implicit_gemm_conv_wgrad_spec_t* spec)
{
    rocke_value_t* waiter = rocke_b_cmp_ne(b, ctx->zf_slice, ctx->zf_c0);
    rocke_if_t w = rocke_b_scf_if(b, waiter);
    rocke_b_region_enter(b, w.then_region);
    {
        rocke_value_t* c_wave = rocke_b_const_i32(b, spec->wave_size);
        rocke_value_t* wave0 = rocke_b_cmp_lt(b, ctx->tid, c_wave);
        rocke_if_t p = rocke_b_scf_if(b, wave0);
        rocke_b_region_enter(b, p.then_region);
        rocke_b_global_flag_wait_eq_ordered(
            b, ctx->zf_flags, ctx->zf_w_lo, ctx->zf_tok_lo, "agent", "monotonic");
        rocke_b_global_flag_wait_eq_ordered(
            b, ctx->zf_flags, ctx->zf_w_hi, ctx->zf_tok_hi, "agent", "monotonic");
        rocke_b_region_leave(b);
        rocke_b_sync(b);
    }
    rocke_b_region_leave(b);
}

static bool wgrad_build_ctx_init(rocke_conv_build_ctx_t* ctx,
                                 rocke_ir_builder_t* b,
                                 const rocke_implicit_gemm_conv_wgrad_spec_t* spec,
                                 const char* arch,
                                 int wg_K, /* rocke_wgrad_conv_spec_wg_K(spec) */
                                 rocke_value_t* ks_param, /* slice width  (always) */
                                 rocke_value_t* ks_count_param) /* slice count (always) */
{
    if(ctx == NULL || b == NULL || spec == NULL)
        return false;

    /* The caller has already emitted the AOT kernarg block into ctx, so this
     * must not clear it -- the params are ctx state, not scratch. Only the
     * fields this function owns are (re)initialised below. */
    ctx->b = b;
    ctx->arch = arch;

    /* Set up wgrad-specific overrides.  The only override needed is
     * a_load_override, which calls the sync loader with wgrad_dy_descriptor
     * (m_val-first SSA order) instead of the shared rocke_conv_a_descriptor
     * (k_val-first).  The async path goes through rocke_conv_emit_load_phase
     * which calls rocke_conv_a_descriptor directly for the async slot; wgrad
     * supplies the wgrad dY descriptor through ctx->a_descriptor_fn. */
    {
        rocke_conv_build_overrides_t* ov_ptr = (rocke_conv_build_overrides_t*)rocke_arena_alloc(
            &b->arena, sizeof(rocke_conv_build_overrides_t));
        if(!ov_ptr)
        {
            rocke_i_set_err(b, ROCKE_ERR_VALUE, "wgrad: arena alloc for overrides failed");
            return false;
        }
        memset(ov_ptr, 0, sizeof(*ov_ptr));
        ov_ptr->a_load_override = wgrad_a_load_override;
        ov_ptr->user = ctx; /* ctx pointer re-used as user; populated after this block */
        ctx->ov = ov_ptr;
    }

    /* Arena-allocate the stub problem so it lives for the builder's lifetime.
     *
     * The stub is queried by the epilogue phase for bounds and D descriptor:
     *   p.M        = N*Ho*Wo  -> must equal wg_M
     *   p.N_gemm   = K        -> must equal wg_N
     *   p.K_gemm   = Y*X*C    -> must equal wg_K  (used by kloop_unroll only)
     *
     * Use N=wg_M, Hi=Wi=1 (so Ho=Wo=1), C=wg_K, K=wg_N, Y=X=1:
     *   K_gemm = 1*1*wg_K = wg_K  (ok)   M = wg_M*1*1 = wg_M  (ok)   N_gemm = wg_N  (ok)
     *   Ho = (1 + 0 - 1*(1-1) - 1)/1 + 1 = 1  (ok)  (not negative!) */
    rocke_conv_problem_t* stub_p
        = (rocke_conv_problem_t*)rocke_arena_alloc(&b->arena, sizeof(rocke_conv_problem_t));
    if(!stub_p)
    {
        rocke_i_set_err(b, ROCKE_ERR_VALUE, "wgrad: arena alloc failed");
        return false;
    }
    {
        int wg_M_val = rocke_wgrad_conv_spec_wg_M(spec); /* kpg */
        int wg_N_val = rocke_wgrad_conv_spec_wg_N(spec);
        /* N=wg_M, Hi=1, Wi=1, C=wg_K, K=wg_N, Y=1, X=1 -> Ho=Wo=1, all positive */
        *stub_p = rocke_conv_problem_default(wg_M_val, 1, 1, wg_K, wg_N_val, 1, 1);
        /* The shared descriptor builders read the group count off ctx->p to
         * decide whether the X channel axis carries the per-group slab embed
         * (_a_channel_decode). The stub stands in for the GEMM shape only, so
         * the true count has to be carried across. */
        stub_p->groups = spec->problem.groups > 0 ? spec->problem.groups : 1;
    }
    ctx->p = stub_p;

    /* Pointwise fast path: mirrors Python `if p.is_pointwise:` where p is the
     * real conv problem (not the stub).  The stub always has Y=X=1 so we must
     * set is_pointwise from the real problem here and store wgrad-specific
     * constants used by wgrad_dy_descriptor, wgrad_x_descriptor, and epilogues. */
    {
        bool pw = rocke_conv_problem_is_pointwise(&spec->problem);
        ctx->is_pointwise = pw;
        if(pw)
        {
            /* Python:
             *   _c_K_ir   = b.const_i32(p.kpg)  -> kpg   (output channels per group)
             *   _c_C_ir   = b.const_i32(p.cpg)  -> cpg   (input channels per group)
             *   _c_wgM_ir = b.const_i32(wg_M)   -> wg_M  (= kpg for groups==1)
             *   _c_wgN_ir = b.const_i32(wg_N)   -> wg_N  (= Y*X*C)
             *   _c_wgK_ir = b.const_i32(wg_K)   -> wg_K  (= N*Ho*Wo reduction) */
            ctx->c_K_pw = rocke_conv_problem_kpg(&spec->problem); /* kpg */
            ctx->c_C_pw = rocke_conv_problem_cpg(&spec->problem); /* cpg */
            ctx->c_M_pw = spec->problem.K; /* wg_M (groups==1) */
            ctx->c_wgK_pw = wg_K; /* wg_K (reduction) */
            ctx->c_wgN_pw = rocke_wgrad_conv_spec_wg_N(spec); /* wg_N */
            /* Use wgrad_x_descriptor for B (X) tile: different pointwise formula. */
            ctx->b_descriptor_fn
                = spec->lds_k_outer ? wgrad_x_descriptor_kouter : wgrad_x_descriptor;
        }
        else
        {
            ctx->c_K_pw = 0;
            ctx->c_C_pw = 0;
            ctx->c_M_pw = 0;
            ctx->c_wgK_pw = 0;
            ctx->c_wgN_pw = 0;
            /* always use the wgrad X descriptor (swapped coords when K-outer) */
            ctx->b_descriptor_fn
                = spec->lds_k_outer ? wgrad_x_descriptor_kouter : wgrad_x_descriptor;
        }
    }

    /* waves_per_eu */
    if(spec->has_waves_per_eu && b->kernel != NULL)
        rocke_attr_set_int(b, &b->kernel->attrs, "waves_per_eu", spec->waves_per_eu);

    /* Resolve op + atom */
    {
        /* Build a dummy forward conv spec to route through rocke_conv_resolve_op. */
        rocke_implicit_gemm_conv_spec_t fwd = rocke_implicit_gemm_conv_spec_default();
        fwd.problem = *ctx->p;
        fwd.tile_m = spec->tile_m;
        fwd.tile_n = spec->tile_n;
        fwd.tile_k = spec->tile_k;
        fwd.warp_m = spec->warp_m;
        fwd.warp_n = spec->warp_n;
        fwd.warp_tile_m = spec->warp_tile_m;
        fwd.warp_tile_n = spec->warp_tile_n;
        fwd.warp_tile_k = spec->warp_tile_k;
        fwd.wave_size = spec->wave_size;
        fwd.pipeline = spec->pipeline;
        fwd.epilogue = spec->epilogue;
        fwd.dtype_a = spec->dtype_a;
        fwd.dtype_b = spec->dtype_b;
        fwd.dtype_d = spec->dtype_d;
        /* _resolve_wgrad_op asks the catalog for the MMA dtypes. */
        fwd.mma_dtype = spec->mma_dtype;
        /* spec.effective_lds_layout(): an explicit lds_k_pad sets the M-outer
         * row stride (padded_k), exactly as in the forward rule. */
        fwd.has_lds_k_pad = spec->has_lds_k_pad;
        fwd.lds_k_pad = spec->lds_k_pad;
        /* The shared load phase and k-loop drivers branch on the forward spec,
         * so these must be carried across or the async / unrolled paths are
         * silently unreachable from wgrad. */
        fwd.async_dma = spec->async_dma;
        fwd.unroll_k = spec->unroll_k;
        /* A temporary spec we keep alive for the duration; store pointer */
        rocke_implicit_gemm_conv_spec_t* tmp_fwd_spec
            = (rocke_implicit_gemm_conv_spec_t*)rocke_arena_alloc(
                &b->arena, sizeof(rocke_implicit_gemm_conv_spec_t));
        if(!tmp_fwd_spec)
        {
            rocke_i_set_err(b, ROCKE_ERR_VALUE, "wgrad: arena alloc");
            return false;
        }
        *tmp_fwd_spec = fwd;
        ctx->spec = tmp_fwd_spec;
        ctx->op = rocke_conv_resolve_op(b, tmp_fwd_spec, arch);
        if(ctx->op == NULL)
            return false;
        ctx->is_wmma = (ctx->op->family != NULL && strcmp(ctx->op->family, "wmma") == 0);
        /* spec.atom: keyed on the MMA dtype, not storage -- a TF32 spec stores
         * fp32 and issues a tf32 atom. Equal to dtype_a for every other spec. */
        ctx->atom
            = ctx->is_wmma
                  ? NULL
                  : rocke_mfma_atom(rocke_conv_data_mma_operand(
                                        spec->dtype_a ? spec->dtype_a : "fp16", spec->mma_dtype),
                                    spec->warp_tile_m,
                                    spec->warp_tile_n,
                                    spec->warp_tile_k);
    }
    ctx->a_per_lane = ctx->op->srcs[0].frag_len;
    ctx->b_per_lane = ctx->op->srcs[1].frag_len;
    ctx->c_per_lane = ctx->op->dst.frag_len;

    /* Block tile dims */
    ctx->block_m = spec->tile_m;
    ctx->block_n = spec->tile_n;
    ctx->block_k = spec->tile_k;

    /* WarpGrid.bind -- emit the same SSA in the same order as the forward conv */
    ctx->grid.tile_m = ctx->block_m;
    ctx->grid.tile_n = ctx->block_n;
    ctx->grid.tile_k = ctx->block_k;
    ctx->grid.warp_m = spec->warp_m;
    ctx->grid.warp_n = spec->warp_n;
    ctx->grid.warp_k = 1;
    ctx->grid.warp_tile_m = spec->warp_tile_m;
    ctx->grid.warp_tile_n = spec->warp_tile_n;
    ctx->grid.warp_tile_k = spec->warp_tile_k;
    ctx->grid.wave_size = spec->wave_size;

    if(b->kernel != NULL)
        rocke_attr_set_int(
            b, &b->kernel->attrs, "max_workgroup_size", rocke_warp_grid_block_size(&ctx->grid));

    rocke_value_t* wave = rocke_b_const_i32(b, spec->wave_size);
    rocke_value_t* c_warps_n = rocke_b_const_i32(b, spec->warp_n);
    rocke_value_t* c_warps_nm = rocke_b_const_i32(b, spec->warp_n * spec->warp_m);
    rocke_value_t* c_tile_m = rocke_b_const_i32(b, ctx->block_m);
    rocke_value_t* c_tile_n = rocke_b_const_i32(b, ctx->block_n);
    rocke_value_t* c_tile_k = rocke_b_const_i32(b, ctx->block_k);
    (void)c_warps_nm;
    (void)c_tile_k;

    rocke_value_t* tid_v = rocke_b_thread_id_x(b);
    rocke_value_t* lane_v = rocke_b_mod(b, tid_v, wave);
    rocke_value_t* warp_id_v = rocke_b_div(b, tid_v, wave);
    rocke_value_t* warp_m_v = rocke_b_div(b, warp_id_v, c_warps_n);
    rocke_value_t* warp_n_v = rocke_b_mod(b, warp_id_v, c_warps_n);
    rocke_value_t* warp_k_v = rocke_b_const_i32(b, 0);
    rocke_value_t* bm_off = rocke_b_mul(b, rocke_b_block_id_y(b), c_tile_m);
    rocke_value_t* bn_off = rocke_b_mul(b, rocke_b_block_id_x(b), c_tile_n);
    rocke_value_t* bk_off = rocke_b_const_i32(b, 0);

    ctx->grid.tid = tid_v;
    ctx->grid.lane = lane_v;
    ctx->grid.warp_id = warp_id_v;
    ctx->grid.warp_m_idx = warp_m_v;
    ctx->grid.warp_n_idx = warp_n_v;
    ctx->grid.warp_k_idx = warp_k_v;
    ctx->grid.block_m_off = bm_off;
    ctx->grid.block_n_off = bn_off;
    ctx->grid.block_k_off = bk_off;
    ctx->tid = tid_v;
    ctx->lane = lane_v;
    ctx->warp_id = warp_id_v;
    ctx->warp_m_idx = warp_m_v;
    ctx->warp_n_idx = warp_n_v;

    /* Geometry constants -- K-loop bound is wg_K (or split-K slice size).
     *
     * Creation order must mirror Python (build_implicit_gemm_conv_wgrad, after bind):
     *   c0        = b.const_i32(0)         -- always
     *   c_block_k = b.const_i32(block_k)   -- always
     *   c_wg_K    = p_wg_K kernarg         -- always
     *   c_ks = ks_param, slice = z % ks_count, k_lo = to_sgpr(slice * c_ks),
     *   k_hi = to_sgpr(k_lo + c_ks) -- always; the degree is a kernarg
     */
    /* c0: always const(0). For split_k=1 this is also k_lo. */
    rocke_value_t* c0_node = rocke_b_const_i32(b, 0);
    /* c_block_k: always created here (matches Python ordering). */
    ctx->c_block_k = rocke_b_const_i32(b, ctx->block_k);
    /* AOT: the reduction extent is the p_wg_K kernarg, not a folded constant. */
    rocke_value_t* c_wg_K = ctx->p_wg_K;
    /* Grouped (stream-K only in this port): Python
     *   if grouped: c_kpg = p_kpg
     * The group index itself comes from the stream-K tile decode. */
    if(spec->problem.groups > 1)
        ctx->wgrad_c_kpg = ctx->p_kpg;

    /* Split-K K-slice bounds. The degree is a launch parameter (ks_count),
     * never a compile-time constant, so there is exactly one shape of decode:
     *
     *     slice = z % ks_count
     *     k_lo  = slice * ks ;  k_hi = k_lo + ks
     *
     * An unsplit launch passes ks_count = 1 and ks = wg_K rounded up to a
     * whole number of K tiles, which collapses that to k_lo = 0, k_hi = padded
     * wg_K. The tail past wg_K reads zero through the descriptor bounds, so
     * the padding contributes nothing -- which is what lets the split and
     * unsplit cases share one computation instead of two branches that have to
     * be kept in step. Grouped wgrad is rejected by the validator here, so the
     * group half of the decode is not emitted.
     *
     * C leaves argument evaluation order unspecified, so each subexpression is
     * bound to a temp in Python's left-to-right order. */
    /* Stream-K launches a one-dimensional grid and folds the group into its
     * linear tile index, so it skips this decode and binds both per work
     * item (wgrad_emit_streamk). */
    /* XCD-contiguous tile walk (Python: the `if spec.xcd_tile_order` block
     * before the K-slice decode): remap the flat launch id (x fastest, then y,
     * then z) and decode the N tile, the M tile and z from it. */
    rocke_value_t* xcd_z = NULL;
    if(spec->xcd_tile_order && !wgrad_streamk_on(spec))
    {
        rocke_value_t* n_xy = rocke_b_mul(b, ctx->p_num_pid_n, ctx->p_num_pid_m);
        rocke_value_t* n_z = spec->problem.groups > 1
                                 ? rocke_b_mul(b, ctx->p_groups, ks_count_param)
                                 : ks_count_param;
        rocke_value_t* bz = rocke_b_block_id_z(b);
        rocke_value_t* t_z = rocke_b_mul(b, bz, n_xy);
        rocke_value_t* by = rocke_b_block_id_y(b);
        rocke_value_t* t_y = rocke_b_mul(b, by, ctx->p_num_pid_n);
        rocke_value_t* flat = rocke_b_add(b, t_z, t_y);
        flat = rocke_b_add(b, flat, rocke_b_block_id_x(b));
        rocke_value_t* num_wgs = rocke_b_mul(b, n_xy, n_z);
        rocke_value_t* remapped
            = rocke_xcd_remap_contiguous(b, flat, num_wgs, ROCKE_WGRAD_XCD_TILE_ORDER_XCDS);
        rocke_value_t* tile_id = rocke_b_to_sgpr_u32(b, remapped);
        rocke_value_t* tile_n = rocke_b_mod(b, tile_id, ctx->p_num_pid_n);
        rocke_value_t* tile_mz = rocke_b_div(b, tile_id, ctx->p_num_pid_n);
        rocke_value_t* tile_m = rocke_b_mod(b, tile_mz, ctx->p_num_pid_m);
        xcd_z = rocke_b_to_sgpr_u32(b, rocke_b_div(b, tile_mz, ctx->p_num_pid_m));
        rocke_value_t* bm = rocke_b_mul(b, tile_m, rocke_b_const_i32(b, ctx->block_m));
        rocke_value_t* bn = rocke_b_mul(b, tile_n, rocke_b_const_i32(b, ctx->block_n));
        ctx->grid.block_m_off = bm;
        ctx->grid.block_n_off = bn;
    }
    rocke_value_t* k_lo = c0_node;
    rocke_value_t* k_hi_v = c_wg_K;
    if(!wgrad_streamk_on(spec))
    {
        rocke_value_t* z_id = xcd_z != NULL ? xcd_z : rocke_b_block_id_z(b);
        rocke_value_t* slice_id = rocke_b_mod(b, z_id, ks_count_param);
        ctx->zf_slice = slice_id;
        rocke_value_t* mul_lo = rocke_b_mul(b, slice_id, ks_param);
        k_lo = rocke_b_to_sgpr_u32(b, mul_lo);
        rocke_value_t* add_hi = rocke_b_add(b, k_lo, ks_param);
        k_hi_v = rocke_b_to_sgpr_u32(b, add_hi);
    }
    /* ctx->c0 is the literal zero the epilogue passes as a buffer soffset.
     * It used to be aliased to k_lo, which only worked while the unsplit path
     * made k_lo the constant 0; now that every launch computes k_lo from the
     * slice index, the two have to stay separate or the stores pick up the
     * slice base as their soffset. */
    ctx->c0 = c0_node;
    ctx->c_K_gemm = k_hi_v;
    /* wgrad's async k-loop offsets are b.add(k_lo, const_i32(...)) -- the slice
     * base is part of the expression, unlike the forward conv which uses a bare
     * const. Handing the driver k_lo keeps the emitted SSA identical. */
    ctx->kloop_k_lo = k_lo;
    /* AOT: the drivers walk a runtime [k_lo, k_hi) range, so there is no
     * build-time iteration count left to derive. */
    ctx->kloop_k_hi = ctx->c_K_gemm;
    /* k_hi is a slice end inside the tensor under split-K; past wg_K the
     * descriptor zero-fills, so that is where a stray prefetch is sent. */
    ctx->kloop_k_zero_fill = c_wg_K;
    ctx->kloop_num_iters = 0;

    /* Chiplet swizzle */
    if(spec->chiplet_swizzle)
    {
        /* AOT: the tile counts are kernargs -- the host computes them from
         * the launch shape and the tile size it dispatched. */
        rocke_value_t* bid_y = rocke_b_block_id_y(b);
        rocke_value_t* mul_y = rocke_b_mul(b, bid_y, ctx->p_num_pid_n);
        rocke_value_t* bid_x = rocke_b_block_id_x(b);
        rocke_value_t* wgflat = rocke_b_add(b, mul_y, bid_x);
        rocke_super_tile_swizzle_result_t swz
            = rocke_chiplet_aware_super_tile_dynamic(b,
                                                     wgflat,
                                                     ctx->p_num_pid_m,
                                                     ctx->p_num_pid_n,
                                                     spec->chiplet_wgm,
                                                     spec->chiplet_num_xcds,
                                                     spec->chiplet_chunk_size);
        ctx->block_m_off_v = rocke_b_mul(b, swz.row, rocke_b_const_i32(b, ctx->block_m));
        ctx->block_n_off_v = rocke_b_mul(b, swz.col, rocke_b_const_i32(b, ctx->block_n));
        ctx->grid.block_m_off = ctx->block_m_off_v;
        ctx->grid.block_n_off = ctx->block_n_off_v;
    }
    else
    {
        ctx->block_m_off_v = ctx->grid.block_m_off;
        ctx->block_n_off_v = ctx->grid.block_n_off;
    }

    /* In-kernel dW clear (zero_flag): slice 0 clears the tile and publishes
     * the launch token; the other slices wait for it before their atomics. */
    if(spec->zero_flag)
        wgrad_emit_zero_flag_clear(b, ctx, spec);

    /* LDS layout -- reuse the forward accessor (same logic) */
    {
        rocke_implicit_gemm_conv_spec_t lds_fwd = *ctx->spec;
        char lds_reason[256];
        if(!rocke_implicit_gemm_conv_spec_effective_lds_layout(
               &lds_fwd, &ctx->lds_layout, lds_reason, sizeof(lds_reason)))
        {
            rocke_i_set_err(b, ROCKE_ERR_VALUE, "%s", lds_reason);
            return false;
        }
    }

    /* smem_alloc A_smem / B_smem */
    {
        /* K-outer: rows are K_wg, columns are the free axis (M for dY, N_wg for
         * X), with an 8-element pad so the row stride is not a multiple of the
         * LDS bank period (see the Python comment for the derivation). */
        int a_sh[2] = {ctx->block_m, ctx->lds_layout.row_stride};
        int b_sh[2] = {ctx->block_n, ctx->lds_layout.row_stride};
        if(spec->lds_k_outer)
        {
            a_sh[0] = ctx->block_k;
            /* The gfx9 direct load writes packed lane-contiguous bytes and
             * cannot skip a row pad, so its async path uses a pad of 0; the
             * gfx1250 async copy writes a per-lane address and keeps the pad.
             * Mirrors Python _kouter_pad. */
            const int kpad
                = (spec->async_dma && spec->wave_size == 64) ? 0 : ROCKE_WGRAD_KOUTER_PAD;
            /* fp32: per-operand pads, Python _kouter_fp32_pad. */
            const bool plain = rocke_wgrad_kouter_plain_read(spec);
            a_sh[1]
                = ctx->block_m
                  + (plain ? rocke_wgrad_kouter_storage_pad(spec, ctx->block_m, spec->warp_tile_m)
                           : kpad);
            b_sh[0] = ctx->block_k;
            b_sh[1]
                = ctx->block_n
                  + (plain ? rocke_wgrad_kouter_storage_pad(spec, ctx->block_n, spec->warp_tile_n)
                           : kpad);
        }
        /* Element type must follow the operand dtype, exactly as Python does with
         * ir_dtype_a / ir_dtype_b. Hardcoding f16 typed the LDS pool and every
         * tile store `half` for a bf16 kernel, diverging from Python -- invisible
         * until now because no wgrad parity config used bf16 A/B operands. */
        const rocke_type_t* ir_dtype_a = rocke_conv_tr_elem_dtype(spec->dtype_a);
        const rocke_type_t* ir_dtype_b = rocke_conv_tr_elem_dtype(spec->dtype_b);
        /* Python presplit (_wgrad_tf32_presplit): bf16 K-outer tiles of the
         * fp32 tiles' bytes, big at [0, S) and small at [S, 2 S) of a K row. */
        ctx->tf32_presplit_kouter = rocke_wgrad_tf32_presplit(spec);
        /* Python: the operand buffers hold pre-split images, which only the
         * pre-split LDS store consumes. */
        ctx->gps_a = spec->tf32_global_presplit_a;
        ctx->gps_b = spec->tf32_global_presplit_b;
        if((ctx->gps_a || ctx->gps_b) && !ctx->tf32_presplit_kouter)
        {
            rocke_i_set_err(b,
                            ROCKE_ERR_VALUE,
                            "tf32_global_presplit needs the pre-split K-outer TF32 tiles of the "
                            "register-staged loads");
            return false;
        }
        if(ctx->tf32_presplit_kouter)
        {
            if(rocke_arch_mma_op_is_native(ctx->op)
               || ctx->op->emulation_recipe != ROCKE_MMA_EMULATION_BF16X3)
            {
                rocke_i_set_err(b,
                                ROCKE_ERR_VALUE,
                                "pre-split TF32 wgrad needs the BF16x3 TF32 atom; %s has %s",
                                arch,
                                ctx->op->op_id);
                return false;
            }
            ctx->presplit_kouter_col_a = a_sh[1];
            ctx->presplit_kouter_col_b = b_sh[1];
            a_sh[1] *= 2;
            b_sh[1] *= 2;
            ir_dtype_a = rocke_bf16();
            ir_dtype_b = rocke_bf16();
        }
        ctx->A_smem = rocke_b_smem_alloc(b, ir_dtype_a, a_sh, 2, "A_smem");
        ctx->B_smem = rocke_b_smem_alloc(b, ir_dtype_b, b_sh, 2, "B_smem");
        /* Only async_dma and unroll_k reach a K-loop that alternates buffers:
         * async_dma takes the SoftwarePipeline branch and unroll_k hand-rolls a
         * ping-pong.  "compv4" alone shares the plain single-buffer loop with
         * "mem"/"compv3" and differs only in scheduling hints, so allocating a
         * second A/B tile for it was dead and charged LDS the kernel never used.
         * Mirrors the Python double_buffer condition. */
        ctx->double_buffer = spec->async_dma || spec->unroll_k;
        if(ctx->double_buffer)
        {
            ctx->A_smem2 = rocke_b_smem_alloc(b, ir_dtype_a, a_sh, 2, "A_smem2");
            ctx->B_smem2 = rocke_b_smem_alloc(b, ir_dtype_b, b_sh, 2, "B_smem2");
        }
        else
        {
            ctx->A_smem2 = ctx->A_smem;
            ctx->B_smem2 = ctx->B_smem;
        }
    }

    /* Per-warp MFMA tile counts */
    ctx->mfmas_m = spec->tile_m / (spec->warp_m * spec->warp_tile_m);
    ctx->mfmas_n = spec->tile_n / (spec->warp_n * spec->warp_tile_n);
    ctx->k_atoms = spec->tile_k / spec->warp_tile_k;

    /* Accumulators */
    ctx->acc_init = rocke_b_zero_vec_f32(b, ctx->op->srcs[2].frag_len);
    ctx->num_accs = ctx->mfmas_m * ctx->mfmas_n;
    if(ctx->num_accs <= 0 || ctx->num_accs > ROCKE_CONV_MAX_ACCS)
    {
        rocke_i_set_err(b, ROCKE_ERR_VALUE, "wgrad: too many accumulators (%d)", ctx->num_accs);
        return false;
    }
    for(int i = 0, mi = 0; mi < ctx->mfmas_m; ++mi)
        for(int ni = 0; ni < ctx->mfmas_n; ++ni, ++i)
        {
            char tmp[32];
            snprintf(tmp, sizeof(tmp), "acc_m%d_n%d", mi, ni);
            ctx->acc_names[i] = rocke_arena_strdup(&b->arena, tmp);
            ctx->acc_inits[i] = ctx->acc_init;
        }

    /* Load plan.  See the Python comment in conv_implicit_gemm_wgrad.py: A (dY,
     * NHWK) and B (X, NHWC) have their GEMM reduction axis K_wg = N*Ho*Wo, which
     * is NOT the stride-1 tensor axis.  The stride-1 axis is the free axis
     * (k_out = M for dY, inner C of N_wg for X), so vectorise the global load
     * along that axis and transpose-on-store into the (M/N, K) LDS tile
     * (vector_axis="row").  The transpose-on-store fills the SAME row-major LDS
     * the scalar path produced, so the MMA consumer (MFMA or WMMA) reads it
     * unchanged.  Enabled for every sync path (MFMA and WMMA); only the async
     * path is excluded (it writes lane-contiguous LDS and cannot host a
     * transpose-on-store).  vec_a | K and vec_b | C keep the free-axis vector
     * within one stride-1 run; choose_vec_axis enforces even tile distribution;
     * width 1 falls back to the scalar vector_axis="col" path (byte-identical). */
    ctx->threads = spec->warp_m * spec->warp_n * spec->wave_size;
    ctx->load_vec = 1;

    /* Loaders */
    ctx->async_dma = spec->async_dma;
    ctx->lds_k_outer = spec->lds_k_outer;
    ctx->kouter_plain_read
        = spec->lds_k_outer && rocke_wgrad_kouter_plain_read(spec) && !ctx->tf32_presplit_kouter;
    /* The async A slot has no a_load_override; give it the wgrad dY descriptor
     * (swapped coordinates on the K-outer tile) so it does not fall back to the
     * forward descriptor. */
    ctx->a_descriptor_fn = spec->lds_k_outer ? wgrad_dy_descriptor_kouter : wgrad_dy_descriptor;
    /* gfx1250 async (Python _wmma_async): reuses the synchronous K-outer
     * loaders for the slot partition and swaps only the copy. */
    ctx->async_global_lds = spec->async_dma && ctx->is_wmma;
    if(ctx->async_dma && !ctx->async_global_lds)
    {
        /* K-outer: rows are K_wg, columns are the free axis, so a chunk is a run
         * along the free axis at one k_wg -- contiguous in global for both
         * operands, which is exactly what the intrinsic requires. contig_cols
         * keeps a chunk inside one such run: kpg for dY (NHWK, dense over the
         * output-channel slab) and cpg for X (NHWC, dense only within one
         * filter position). Mirrors the Python call.
         * max_dwords is the arch's own buffer_load_lds width cap (CDNA3 moves
         * only a dword per lane; the b96/b128 forms arrived with CDNA4). An
         * over-wide one is not diagnosed -- the backend aborts the process. */
        const int a_rows = ctx->lds_k_outer ? ctx->block_k : ctx->block_m;
        const int a_cols = ctx->lds_k_outer ? ctx->block_m : ctx->block_k;
        const int b_rows = ctx->lds_k_outer ? ctx->block_k : ctx->block_n;
        const int b_cols = ctx->lds_k_outer ? ctx->block_n : ctx->block_k;
        const int a_contig = ctx->lds_k_outer ? rocke_conv_problem_kpg(&spec->problem) : 0;
        const int b_contig = ctx->lds_k_outer ? rocke_conv_problem_cpg(&spec->problem) : 0;
        const int max_dwords
            = rocke_archtarget_async_lds_max_dwords(rocke_archtarget_from_gfx(ctx->arch));
        /* elem_dtype=ir_dtype_a / ir_dtype_b */
        rocke_status_t sa
            = rocke_async_tile_loader_from_tile_typed(a_rows,
                                                      a_cols,
                                                      ctx->threads,
                                                      spec->wave_size,
                                                      rocke_conv_tr_elem_dtype(spec->dtype_a),
                                                      max_dwords,
                                                      a_contig,
                                                      &ctx->a_loader);
        rocke_status_t sb
            = rocke_async_tile_loader_from_tile_typed(b_rows,
                                                      b_cols,
                                                      ctx->threads,
                                                      spec->wave_size,
                                                      rocke_conv_tr_elem_dtype(spec->dtype_b),
                                                      max_dwords,
                                                      b_contig,
                                                      &ctx->b_loader);
        if(sa != ROCKE_OK || sb != ROCKE_OK)
        {
            rocke_i_set_err(b, ROCKE_ERR_VALUE, "wgrad: async tile loader init failed");
            return false;
        }
        ctx->have_async_loaders = true;
        ctx->have_sync_loaders = false;
    }
    else
    {
        int va = 1;
        int vb = 1;
        bool axis_a = false;
        bool axis_b = false;
        /* Every sync path (MFMA and WMMA); the async branch is handled above. */
        {
            /* free-axis width: widest of {8,4,2,1} ({4,2,1} for fp32) dividing
             * the channel count, clamped by an explicit vector_size_a/b --
             * Python _wgrad_free_axis_vec(kpg/cpg, dtype, spec.vector_size_a/b). */
            const int cap_a = wgrad_free_axis_vec(rocke_conv_problem_kpg(&spec->problem),
                                                  spec->dtype_a,
                                                  spec->has_vector_size_a,
                                                  spec->vector_size_a);
            const int cap_b = wgrad_free_axis_vec(rocke_conv_problem_cpg(&spec->problem),
                                                  spec->dtype_b,
                                                  spec->has_vector_size_b,
                                                  spec->vector_size_b);
            /* Mirror the Python choose_vec, which RAISES ValueError when the tile
             * geometry admits no usable width (not even 1): fail fast here too so
             * a bad geometry surfaces as a clear error instead of silently
             * degrading to the scalar path and diverging from the Python engine. */
            rocke_status_t sva = rocke_coalesced_tile_loader_choose_vec_axis(
                ctx->block_m, ctx->block_k, ctx->threads, cap_a, /*row=*/true, &va);
            rocke_status_t svb = rocke_coalesced_tile_loader_choose_vec_axis(
                ctx->block_n, ctx->block_k, ctx->threads, cap_b, /*row=*/true, &vb);
            if(sva != ROCKE_OK || svb != ROCKE_OK)
            {
                rocke_i_set_err(
                    b, ROCKE_ERR_VALUE, "wgrad: no usable free-axis load_vec for tile geometry");
                return false;
            }
            if(va > 1)
                axis_a = true;
            else
                va = 1;
            if(vb > 1)
                axis_b = true;
            else
                vb = 1;

            if(spec->lds_k_outer)
            {
                /* K-outer tile: the free axis is stride-1 in global AND contiguous in
                 * LDS, so the classic vector_axis="col" loader applies directly and
                 * its store collapses to one wide smem_store_vN. */
                rocke_status_t ka = rocke_coalesced_tile_loader_choose_vec_axis(
                    ctx->block_k, ctx->block_m, ctx->threads, cap_a, /*row=*/false, &va);
                rocke_status_t kb = rocke_coalesced_tile_loader_choose_vec_axis(
                    ctx->block_k, ctx->block_n, ctx->threads, cap_b, /*row=*/false, &vb);
                if(ka != ROCKE_OK || kb != ROCKE_OK)
                {
                    rocke_i_set_err(
                        b, ROCKE_ERR_VALUE, "wgrad: no usable load_vec for K-outer tile geometry");
                    return false;
                }
                axis_a = false;
                axis_b = false;
            }
        }

        /* Direct struct construction mirrors the Python CoalescedTileLoader(...)
         * call (not from_tile): explicit load_vec + vector_axis, elem_dtype =
         * ir_dtype_a / ir_dtype_b (the LDS tile element types; only load_global,
         * i.e. the prefetch_global_regs loop, reads it), use_buffer_rsrc default True,
         * oob_sentinel default (1 << 31) - 1. */
        ctx->a_sync_loader.tile_rows = spec->lds_k_outer ? ctx->block_k : ctx->block_m;
        ctx->a_sync_loader.tile_cols = spec->lds_k_outer ? ctx->block_m : ctx->block_k;
        ctx->a_sync_loader.block_size = ctx->threads;
        ctx->a_sync_loader.load_vec = va;
        ctx->a_sync_loader.elem_dtype = rocke_conv_tr_elem_dtype(spec->dtype_a);
        ctx->a_sync_loader.use_buffer_rsrc = true;
        ctx->a_sync_loader.oob_sentinel = 2147483647;
        ctx->a_sync_loader.vector_axis_row = axis_a;
        ctx->a_sync_loader.has_inner_dim = false;
        ctx->a_sync_loader.inner_dim = 0;
        ctx->a_sync_loader.has_col_xor = false;
        ctx->a_sync_loader.elem_dtype = rocke_conv_tr_elem_dtype(spec->dtype_a);

        ctx->b_sync_loader.tile_rows = spec->lds_k_outer ? ctx->block_k : ctx->block_n;
        ctx->b_sync_loader.tile_cols = spec->lds_k_outer ? ctx->block_n : ctx->block_k;
        ctx->b_sync_loader.block_size = ctx->threads;
        ctx->b_sync_loader.load_vec = vb;
        ctx->b_sync_loader.elem_dtype = rocke_conv_tr_elem_dtype(spec->dtype_b);
        ctx->b_sync_loader.use_buffer_rsrc = true;
        ctx->b_sync_loader.oob_sentinel = 2147483647;
        ctx->b_sync_loader.vector_axis_row = axis_b;
        ctx->b_sync_loader.has_inner_dim = false;
        ctx->b_sync_loader.inner_dim = 0;
        ctx->b_sync_loader.has_col_xor = false;
        ctx->b_sync_loader.elem_dtype = rocke_conv_tr_elem_dtype(spec->dtype_b);

        ctx->have_sync_loaders = true;
        ctx->have_async_loaders = false;
    }

    /* Schedule -- only compute the policy here; the caller emits the prologue
     * AFTER the buffer resources so the SSA order matches Python:
     *   buffer_rsrc(dY/X/dW) -> schedule.emit_prologue(b) -> k-loop. */
    ctx->schedule = rocke_schedule_policy_for_pipeline(
        b, (ctx->async_dma && !ctx->async_global_lds) ? "async_dma" : spec->pipeline);

    return rocke_ir_builder_ok(b);
}

// ---------------------------------------------------------------------------
// Stream-K body (Python _emit_streamk_tiles in build_implicit_gemm_conv_wgrad)
// ---------------------------------------------------------------------------
//
// Every helper below sequences each builder call into its own local: C++ leaves
// the evaluation order of call arguments unspecified and the builder numbers
// SSA values in call order, so the statement order here is Python's
// left-to-right argument evaluation, call for call.

/* The stream-K kernargs (Python params["sk_*"]), in ABI order. */
typedef struct wgrad_streamk_args
{
    rocke_value_t* iters_per_tile;
    rocke_value_t* dp_tiles;
    rocke_value_t* ctas;
    rocke_value_t* iters_per_cta;
    rocke_value_t* extra_iters;
    rocke_value_t* pool;
    rocke_value_t* tree_rounds;
} wgrad_streamk_args_t;

typedef struct wgrad_streamk_env
{
    rocke_conv_build_ctx_t* ctx;
    const rocke_implicit_gemm_conv_wgrad_spec_t* spec;
    wgrad_streamk_args_t k;
    rocke_streamk_iter_args_t iter;
    rocke_value_t* sk_flags;
    rocke_value_t* sk_partials;
    rocke_value_t* c_one;
    int n_waves;
    int n_slots;
    int threads;
} wgrad_streamk_env_t;

/* _flag_idx: add(mul(sk_idx, const(n_waves)), warp_id) */
static rocke_value_t* wgrad_sk_flag_idx(wgrad_streamk_env_t* e, rocke_value_t* sk_idx)
{
    rocke_ir_builder_t* b = e->ctx->b;
    rocke_value_t* c_waves = rocke_b_const_i32(b, e->n_waves);
    rocke_value_t* scaled = rocke_b_mul(b, sk_idx, c_waves);
    return rocke_b_add(b, scaled, e->ctx->warp_id);
}

/* _slot_base: add(mul(sk_idx, const(n_slots * threads)), tid) */
static rocke_value_t* wgrad_sk_slot_base(wgrad_streamk_env_t* e, rocke_value_t* sk_idx)
{
    rocke_ir_builder_t* b = e->ctx->b;
    rocke_value_t* c_stride = rocke_b_const_i32(b, e->n_slots * e->threads);
    rocke_value_t* scaled = rocke_b_mul(b, sk_idx, c_stride);
    return rocke_b_add(b, scaled, e->ctx->tid);
}

/* _store_partial: coalesced scalar stores, release fence, per-wave flag. */
static void wgrad_sk_store_partial(wgrad_streamk_env_t* e,
                                   rocke_value_t* sk_idx,
                                   rocke_value_t* const* vals)
{
    rocke_ir_builder_t* b = e->ctx->b;
    const int c_per_lane = e->ctx->c_per_lane;
    rocke_value_t* base = wgrad_sk_slot_base(e, sk_idx);
    for(int ai = 0; ai < e->ctx->num_accs; ++ai)
    {
        for(int i = 0; i < c_per_lane; ++i)
        {
            rocke_value_t* c_slot = rocke_b_const_i32(b, (ai * c_per_lane + i) * e->threads);
            rocke_value_t* off = rocke_b_add(b, base, c_slot);
            rocke_value_t* v = rocke_b_vec_extract(b, vals[ai], i);
            rocke_b_global_store(b, e->sk_partials, off, v, 4);
        }
    }
    rocke_b_fence(b, "agent", "release");
    rocke_value_t* flag = wgrad_sk_flag_idx(e, sk_idx);
    rocke_b_global_flag_store(b, e->sk_flags, flag, e->c_one, "agent", "release");
}

/* _load_partial: one <c_per_lane x f32> per accumulator. */
static void
    wgrad_sk_load_partial(wgrad_streamk_env_t* e, rocke_value_t* sk_idx, rocke_value_t** out)
{
    rocke_ir_builder_t* b = e->ctx->b;
    const int c_per_lane = e->ctx->c_per_lane;
    rocke_value_t* base = wgrad_sk_slot_base(e, sk_idx);
    rocke_value_t* comps[64];
    for(int ai = 0; ai < e->ctx->num_accs; ++ai)
    {
        for(int i = 0; i < c_per_lane; ++i)
        {
            rocke_value_t* c_slot = rocke_b_const_i32(b, (ai * c_per_lane + i) * e->threads);
            rocke_value_t* off = rocke_b_add(b, base, c_slot);
            comps[i] = rocke_b_global_load_f32(b, e->sk_partials, off, 4);
        }
        out[ai] = rocke_b_vec_pack(b, comps, c_per_lane, rocke_f32());
    }
}

/* _sk_cta_of: the stream-K CTA owning global iteration `it`. */
static rocke_value_t* wgrad_sk_cta_of(wgrad_streamk_env_t* e, rocke_value_t* it)
{
    rocke_ir_builder_t* b = e->ctx->b;
    rocke_value_t* rel = rocke_b_sub(b, it, e->iter.total_dp_iters);
    rocke_value_t* wide = rocke_b_add(b, e->k.iters_per_cta, e->c_one);
    rocke_value_t* boundary = rocke_b_mul(b, e->k.extra_iters, wide);
    rocke_value_t* lead = rocke_b_div(b, rel, wide);
    rocke_value_t* past = rocke_b_sub(b, rel, boundary);
    rocke_value_t* past_ctas = rocke_b_div(b, past, e->k.iters_per_cta);
    rocke_value_t* tail = rocke_b_add(b, e->k.extra_iters, past_ctas);
    rocke_value_t* in_lead = rocke_b_cmp_lt(b, rel, boundary);
    return rocke_b_select(b, in_lead, lead, tail);
}

/* _store_tile: the plain dW store of a finished tile. */
static void
    wgrad_sk_store_tile(wgrad_streamk_env_t* e, rocke_value_t* const* vals, int wg_M, int wg_N)
{
    rocke_conv_build_ctx_t* ctx = e->ctx;
    for(int i = 0; i < ctx->num_accs; ++i)
        ctx->final_accs[i] = vals[i];
    ctx->num_final_accs = ctx->num_accs;
    wgrad_emit_direct_epilogue(ctx->b, ctx, e->spec, ctx->d_rsrc, wg_M, wg_N);
}

static void wgrad_emit_streamk(rocke_conv_build_ctx_t* ctx,
                               const rocke_implicit_gemm_conv_wgrad_spec_t* spec,
                               rocke_value_t* dW,
                               rocke_value_t* ws_ptr,
                               rocke_value_t* sk_flags,
                               rocke_value_t* sk_partials,
                               const wgrad_streamk_args_t* sk_args,
                               int wg_M,
                               int wg_N)
{
    rocke_ir_builder_t* b = ctx->b;
    wgrad_streamk_env_t e;
    memset(&e, 0, sizeof(e));
    e.ctx = ctx;
    e.spec = spec;
    e.k = *sk_args;
    e.sk_flags = sk_flags;
    e.sk_partials = sk_partials;
    e.n_waves = spec->warp_m * spec->warp_n;
    e.n_slots = ctx->num_accs * ctx->c_per_lane;
    e.threads = ctx->threads;
    if(ctx->c_per_lane > 64)
    {
        rocke_i_set_err(b, ROCKE_ERR_VALUE, "wgrad: stream-K partial too wide");
        return;
    }
    const char* reduction = wgrad_streamk_reduction(spec);
    const bool persistent = strcmp(spec->streamk, "persistent") == 0;
    const bool grouped = spec->problem.groups > 1;

    e.c_one = rocke_b_const_i32(b, 1);
    rocke_value_t* c_one = e.c_one;
    rocke_value_t* c_ipt = e.k.iters_per_tile;
    rocke_value_t* c_pool = e.k.pool;
    e.iter.iters_per_tile = e.k.iters_per_tile;
    e.iter.dp_tiles = e.k.dp_tiles;
    e.iter.total_dp_iters
        = rocke_b_to_sgpr_u32(b, rocke_b_mul(b, e.k.dp_tiles, e.k.iters_per_tile));
    e.iter.iters_per_sk_cta = e.k.iters_per_cta;
    e.iter.extra_iters = e.k.extra_iters;
    rocke_value_t* cta = rocke_b_to_sgpr_u32(b, rocke_b_block_id_x(b));
    rocke_value_t* n_dp = NULL;
    rocke_value_t* first_tile = NULL;
    rocke_value_t* n_items = NULL;
    rocke_value_t* sk_cta = NULL;
    rocke_value_t* c0 = ctx->c0; /* k_lo of the classic path == const 0 */
    rocke_streamk_iter_range_t rng;
    memset(&rng, 0, sizeof(rng));
    if(persistent)
    {
        rocke_value_t* left = rocke_b_sub(b, e.k.dp_tiles, cta);
        rocke_value_t* c_round = rocke_b_sub(b, c_pool, c_one);
        rocke_value_t* rounded = rocke_b_add(b, left, c_round);
        n_dp = rocke_b_div(b, rounded, c_pool);
        rng = rocke_emit_streamk_iter_range(b, cta, &e.iter, false);
        first_tile = rocke_b_div(b, rng.start, c_ipt);
        rocke_value_t* last_it = rocke_b_sub(b, rng.end, c_one);
        rocke_value_t* last_tile = rocke_b_div(b, last_it, c_ipt);
        rocke_value_t* span = rocke_b_sub(b, last_tile, first_tile);
        rocke_value_t* n_sk_raw = rocke_b_add(b, span, c_one);
        rocke_value_t* is_sk = rocke_b_cmp_lt(b, cta, e.k.ctas);
        rocke_value_t* n_sk = rocke_b_select(b, is_sk, n_sk_raw, c0);
        n_items = rocke_b_to_sgpr_u32(b, rocke_b_add(b, n_dp, n_sk));
        sk_cta = cta;
    }
    else
    {
        rng = rocke_emit_streamk_iter_range(b, cta, &e.iter, true);
        first_tile = rocke_b_div(b, rng.start, c_ipt);
        rocke_value_t* last_it = rocke_b_sub(b, rng.end, c_one);
        rocke_value_t* last_tile = rocke_b_div(b, last_it, c_ipt);
        rocke_value_t* span = rocke_b_sub(b, last_tile, first_tile);
        n_items = rocke_b_to_sgpr_u32(b, rocke_b_add(b, span, c_one));
        sk_cta = rng.sk_cta;
    }

    rocke_for_t loop = rocke_b_scf_for(b, c0, n_items, c_one, "sk_item");
    rocke_b_region_enter(b, loop.body);
    {
        rocke_value_t* item = loop.iv;
        rocke_value_t* tile;
        rocke_value_t* item_start;
        rocke_value_t* item_end;
        if(persistent)
        {
            rocke_value_t* is_dp = rocke_b_cmp_lt(b, item, n_dp);
            rocke_value_t* stride = rocke_b_mul(b, item, c_pool);
            rocke_value_t* dp_tile = rocke_b_add(b, cta, stride);
            rocke_value_t* sk_off = rocke_b_sub(b, item, n_dp);
            rocke_value_t* sk_tile = rocke_b_add(b, first_tile, sk_off);
            tile = rocke_b_to_sgpr_u32(b, rocke_b_select(b, is_dp, dp_tile, sk_tile));
            rocke_value_t* dp_start = rocke_b_mul(b, tile, c_ipt);
            item_start = rocke_b_select(b, is_dp, dp_start, rng.start);
            rocke_value_t* dp_end = rocke_b_add(b, dp_start, c_ipt);
            item_end = rocke_b_select(b, is_dp, dp_end, rng.end);
        }
        else
        {
            tile = rocke_b_to_sgpr_u32(b, rocke_b_add(b, first_tile, item));
            item_start = rng.start;
            item_end = rng.end;
        }
        rocke_value_t* tile_start = rocke_b_mul(b, tile, c_ipt);
        rocke_value_t* tile_end = rocke_b_add(b, tile_start, c_ipt);
        rocke_value_t* lo_max = rocke_b_smax(b, item_start, tile_start);
        rocke_value_t* lo = rocke_b_sub(b, lo_max, tile_start);
        rocke_value_t* hi_min = rocke_b_smin(b, item_end, tile_end);
        rocke_value_t* hi = rocke_b_sub(b, hi_min, tile_start);

        /* Tile -> (group, m_tile, n_tile), groups folded into GEMM-M. */
        rocke_value_t* n_tile = rocke_b_mod(b, tile, ctx->p_num_pid_n);
        rocke_value_t* m_idx = rocke_b_div(b, tile, ctx->p_num_pid_n);
        rocke_value_t* m_tile = m_idx;
        if(grouped)
        {
            ctx->group_idx = rocke_b_to_sgpr_u32(b, rocke_b_mod(b, m_idx, ctx->p_groups));
            m_tile = rocke_b_div(b, m_idx, ctx->p_groups);
        }
        rocke_value_t* c_bm = rocke_b_const_i32(b, ctx->block_m);
        ctx->block_m_off_v = rocke_b_to_sgpr_u32(b, rocke_b_mul(b, m_tile, c_bm));
        rocke_value_t* c_bn = rocke_b_const_i32(b, ctx->block_n);
        ctx->block_n_off_v = rocke_b_to_sgpr_u32(b, rocke_b_mul(b, n_tile, c_bn));
        ctx->grid.block_m_off = ctx->block_m_off_v;
        ctx->grid.block_n_off = ctx->block_n_off_v;

        /* The item's K slice. kloop_k_lo is what the loop driver reads;
         * ctx->c0 stays the literal zero the epilogue uses as a soffset. */
        ctx->kloop_k_lo = rocke_b_to_sgpr_u32(b, rocke_b_mul(b, lo, ctx->c_block_k));
        ctx->c_K_gemm = rocke_b_to_sgpr_u32(b, rocke_b_mul(b, hi, ctx->c_block_k));
        ctx->kloop_k_hi = ctx->c_K_gemm;
        rocke_conv_emit_kloop_simple(ctx);
        rocke_value_t* tile_accs[ROCKE_CONV_MAX_ACCS];
        for(int i = 0; i < ctx->num_accs; ++i)
            tile_accs[i] = ctx->final_accs[i];

        /* Whether this item covers the start / the end of its tile. Built only
         * for the flag-handoff fixups, so the atomic and workspace bodies carry
         * no dead compares. Mirrors Python. */
        rocke_value_t* started = NULL;
        rocke_value_t* ended = NULL;
        if(strcmp(reduction, "linear") == 0 || strcmp(reduction, "tree") == 0)
        {
            started = rocke_b_cmp_eq(b, lo, c0);
            ended = rocke_b_cmp_eq(b, hi, c_ipt);
        }

        if(strcmp(reduction, "atomic") == 0)
        {
            wgrad_emit_split_k_epilogue_f32(b, ctx, spec, dW, wg_M, wg_N);
        }
        else if(strcmp(reduction, "workspace") == 0)
        {
            ctx->wgrad_replica_sel = cta;
            wgrad_emit_workspace_store_epilogue(b, ctx, spec, ws_ptr, wg_M, wg_N);
        }
        else if(strcmp(reduction, "linear") == 0)
        {
            rocke_if_else_t ie = rocke_b_scf_if_else(b, started);
            rocke_b_region_enter(b, ie.then_region);
            {
                rocke_value_t* last_it = rocke_b_sub(b, tile_end, c_one);
                rocke_value_t* last = wgrad_sk_cta_of(&e, last_it);
                rocke_value_t* span = rocke_b_sub(b, last, sk_cta);
                rocke_value_t* n_partners = rocke_b_select(b, ended, c0, span);
                rocke_iter_arg_t iter_args[ROCKE_CONV_MAX_ACCS];
                for(int i = 0; i < ctx->num_accs; ++i)
                {
                    iter_args[i].name = rocke_arena_printf(&b->arena, "sk_%s", ctx->acc_names[i]);
                    iter_args[i].init = tile_accs[i];
                }
                rocke_value_t* fold_hi = rocke_b_to_sgpr_u32(b, rocke_b_add(b, n_partners, c_one));
                rocke_for_t fold = rocke_b_scf_for_iter(
                    b, c_one, fold_hi, c_one, iter_args, ctx->num_accs, "sk_p", false, true);
                rocke_b_region_enter(b, fold.body);
                {
                    rocke_value_t* partner = rocke_b_add(b, sk_cta, fold.iv);
                    rocke_value_t* flag = wgrad_sk_flag_idx(&e, partner);
                    rocke_b_global_flag_wait_eq(b, sk_flags, flag, c_one, "agent");
                    rocke_value_t* parts[ROCKE_CONV_MAX_ACCS];
                    wgrad_sk_load_partial(&e, partner, parts);
                    rocke_value_t* sums[ROCKE_CONV_MAX_ACCS];
                    for(int i = 0; i < ctx->num_accs; ++i)
                        sums[i] = rocke_b_vector_add(b, fold.iter_vars[i], parts[i]);
                    rocke_b_scf_yield(b, sums, ctx->num_accs);
                }
                rocke_b_region_leave(b);
                wgrad_sk_store_tile(&e, fold.op->results, wg_M, wg_N);
            }
            rocke_b_region_leave(b);
            rocke_b_region_enter(b, ie.else_region);
            wgrad_sk_store_partial(&e, sk_cta, tile_accs);
            rocke_b_region_leave(b);
        }
        else
        {
            /* Tree: the round count is a kernarg, so the rounds are a loop
             * carrying the partial sums, the pair stride and a dropped-out
             * flag (see the Python comment). */
            rocke_value_t* not_started = rocke_b_lnot(b, started);
            rocke_value_t* owner = wgrad_sk_cta_of(&e, tile_start);
            rocke_value_t* local = rocke_b_sub(b, sk_cta, owner);
            rocke_value_t* zero_acc = rocke_b_zero_vec_f32(b, ctx->c_per_lane);
            rocke_value_t* c_two = rocke_b_const_i32(b, 2);
            const int n_acc = ctx->num_accs;
            rocke_iter_arg_t round_args[ROCKE_CONV_MAX_ACCS + 2];
            for(int i = 0; i < n_acc; ++i)
            {
                round_args[i].name = rocke_arena_printf(&b->arena, "skt_%s", ctx->acc_names[i]);
                round_args[i].init = tile_accs[i];
            }
            round_args[n_acc].name = "skt_stride";
            round_args[n_acc].init = c_one;
            round_args[n_acc + 1].name = "skt_done";
            round_args[n_acc + 1].init = c0;
            rocke_for_t rounds = rocke_b_scf_for_iter(
                b, c0, e.k.tree_rounds, c_one, round_args, n_acc + 2, "sk_r", false, true);
            rocke_b_region_enter(b, rounds.body);
            {
                rocke_value_t* vals[ROCKE_CONV_MAX_ACCS];
                for(int i = 0; i < n_acc; ++i)
                    vals[i] = rounds.iter_vars[i];
                rocke_value_t* stride = rounds.iter_vars[n_acc];
                rocke_value_t* live = rocke_b_cmp_eq(b, rounds.iter_vars[n_acc + 1], c0);
                rocke_value_t* partner = rocke_b_add(b, sk_cta, stride);
                rocke_value_t* not_ended = rocke_b_lnot(b, ended);
                rocke_value_t* p_start = rocke_emit_streamk_sk_start_iter(b, partner, &e.iter);
                rocke_value_t* p_before_end = rocke_b_cmp_lt(b, p_start, tile_end);
                rocke_value_t* in_tile = rocke_b_land(b, not_ended, p_before_end);
                rocke_value_t* pair = rocke_b_mul(b, stride, c_two);
                rocke_value_t* rem = rocke_b_mod(b, local, pair);
                rocke_value_t* is_recv = rocke_b_cmp_eq(b, rem, c0);
                rocke_value_t* recv_in = rocke_b_land(b, is_recv, in_tile);
                rocke_value_t* recv = rocke_b_land(b, recv_in, live);
                rocke_if_t wait_if = rocke_b_scf_if(b, recv);
                rocke_b_region_enter(b, wait_if.then_region);
                {
                    rocke_value_t* flag = wgrad_sk_flag_idx(&e, partner);
                    rocke_b_global_flag_wait_eq(b, sk_flags, flag, c_one, "agent");
                }
                rocke_b_region_leave(b);
                rocke_value_t* src = rocke_b_select(b, recv, partner, c0);
                rocke_value_t* parts[ROCKE_CONV_MAX_ACCS];
                wgrad_sk_load_partial(&e, src, parts);
                for(int i = 0; i < n_acc; ++i)
                {
                    rocke_value_t* q = rocke_b_select(b, recv, parts[i], zero_acc);
                    vals[i] = rocke_b_vector_add(b, vals[i], q);
                }
                rocke_value_t* not_recv = rocke_b_lnot(b, is_recv);
                rocke_value_t* send_ns = rocke_b_land(b, not_started, not_recv);
                rocke_value_t* send = rocke_b_land(b, send_ns, live);
                rocke_if_t send_if = rocke_b_scf_if(b, send);
                rocke_b_region_enter(b, send_if.then_region);
                wgrad_sk_store_partial(&e, sk_cta, vals);
                rocke_b_region_leave(b);
                rocke_value_t* yields[ROCKE_CONV_MAX_ACCS + 2];
                for(int i = 0; i < n_acc; ++i)
                    yields[i] = vals[i];
                yields[n_acc] = rocke_b_mul(b, stride, c_two);
                yields[n_acc + 1] = rocke_b_select(b, send, c_one, rounds.iter_vars[n_acc + 1]);
                rocke_b_scf_yield(b, yields, n_acc + 2);
            }
            rocke_b_region_leave(b);
            rocke_value_t* vals[ROCKE_CONV_MAX_ACCS];
            for(int i = 0; i < n_acc; ++i)
                vals[i] = rounds.op->results[i];
            rocke_if_t store_if = rocke_b_scf_if(b, started);
            rocke_b_region_enter(b, store_if.then_region);
            wgrad_sk_store_tile(&e, vals, wg_M, wg_N);
            rocke_b_region_leave(b);
        }
    }
    rocke_b_region_leave(b);
}

// ---------------------------------------------------------------------------
// rocke_build_implicit_gemm_conv_wgrad
// ---------------------------------------------------------------------------

/* Pointer declarations for the wgrad kernarg list. The attributes are
 * builder-specific (dW is read-modify-write under split-K atomics), so the
 * ABI list names the slot and this callback owns the type and the opts. */
struct WgradPtrDecl
{
    const rocke_type_t* a_type;
    const rocke_type_t* b_type;
    const rocke_type_t* d_type;
    const rocke_param_opts_t* ro_opts;
    const rocke_param_opts_t* d_opts;
    const rocke_param_opts_t* ws_opts;
};

static rocke_value_t* wgrad_declare_ptr(rocke_ir_builder_t* b,
                                        const char* name,
                                        rocke_conv_arg_kind_t kind,
                                        void* user)
{
    const WgradPtrDecl* d = static_cast<const WgradPtrDecl*>(user);
    switch(kind)
    {
    case ROCKE_CONV_ARG_A:
        return rocke_b_param(b, name, d->a_type, d->ro_opts);
    case ROCKE_CONV_ARG_B:
        return rocke_b_param(b, name, d->b_type, d->ro_opts);
    case ROCKE_CONV_ARG_D:
        return rocke_b_param(b, name, d->d_type, d->d_opts);
    case ROCKE_CONV_ARG_F32_PTR:
        /* Two-stage workspace, or the stream-K partial slots. */
        return rocke_b_param(b, name, rocke_ptr_type(b, rocke_f32(), "global"), d->ws_opts);
    case ROCKE_CONV_ARG_I32_PTR:
        /* Stream-K linear/tree ready flags. */
        return rocke_b_param(b, name, rocke_ptr_type(b, rocke_i32(), "global"), d->ws_opts);
    default:
        return (rocke_value_t*)rocke_i_set_err(
            b, ROCKE_ERR_VALUE, "wgrad: unexpected pointer kind for %s", name);
    }
}

// ---------------------------------------------------------------------------
// prefetch_addr K loop
// ---------------------------------------------------------------------------

/* Mirrors the Python ``elif spec.prefetch_addr:`` K-loop branch: the simple
 * single-buffer loop with the current tile's global byte offsets carried as
 * iteration arguments. Each iteration issues every buffer load from the
 * carried offsets, derives the next tile's offsets while those loads are in
 * flight, then writes LDS. The (row, col) slot decode is loop-invariant and is
 * emitted once ahead of the loop.
 *
 * pipeline="compv3" with register_prefetch also prefetches the data (CK's
 * compv3: one LDS buffer, the next tile in registers): a prologue stages tile
 * k_lo into LDS, and each iteration issues tile k+1's loads before tile k's
 * MFMAs and writes them to LDS only after those MFMAs. Off register_prefetch,
 * pipeline="compv3" takes the same loop as every other pipeline here. */

/* Iteration arguments of that loop: the accumulators plus one byte offset per
 * staged A and B vector. Python has no fixed cap, so this one must cover every
 * plan the loaders can produce. */
#define WGRAD_PFA_MAX_ITER_ARGS (ROCKE_CONV_MAX_ACCS + 2 * ROCKE_CTL_MAX_VECS_PER_THREAD)

static void wgrad_emit_kloop_prefetch_addr(rocke_conv_build_ctx_t* ctx, bool register_prefetch)
{
    rocke_ir_builder_t* b = ctx->b;
    const int num_accs = ctx->num_accs;

    /* _split_desc_fns(): the wgrad descriptors, coordinate-swapped on the
     * K-outer tile. ctx->a_descriptor_fn / b_descriptor_fn already carry that
     * choice. */
    rocke_loads_descriptor_fn a_fn = ctx->a_descriptor_fn;
    rocke_loads_descriptor_fn b_fn = ctx->b_descriptor_fn;

    rocke_ctl_staged_t a_slots;
    rocke_ctl_staged_t b_slots;
    rocke_coalesced_tile_loader_plan_slots(b, &ctx->a_sync_loader, ctx->tid, &a_slots);
    rocke_coalesced_tile_loader_plan_slots(b, &ctx->b_sync_loader, ctx->tid, &b_slots);
    if(!rocke_ir_builder_ok(b))
        return;

    const int n_a = a_slots.count;
    const int n_off = a_slots.count + b_slots.count;
    if(num_accs + n_off > WGRAD_PFA_MAX_ITER_ARGS)
    {
        rocke_i_set_err(b,
                        ROCKE_ERR_VALUE,
                        "prefetch_addr: %d accumulators + %d offsets exceed %d iter args",
                        num_accs,
                        n_off,
                        WGRAD_PFA_MAX_ITER_ARGS);
        return;
    }

    /* _tile_offsets(k_lo): A offsets then B offsets. */
    rocke_value_t* k_lo = (ctx->kloop_k_lo != NULL) ? ctx->kloop_k_lo : ctx->c0;
    rocke_value_t* offs0[WGRAD_PFA_MAX_ITER_ARGS];
    ctx->k_off_capture = k_lo;
    rocke_coalesced_tile_loader_slot_offsets(b, &ctx->a_sync_loader, &a_slots, a_fn, ctx, offs0);
    rocke_coalesced_tile_loader_slot_offsets(
        b, &ctx->b_sync_loader, &b_slots, b_fn, ctx, offs0 + n_a);
    if(!rocke_ir_builder_ok(b))
        return;

    /* rocke_implicit_gemm_conv_wgrad_is_valid_spec rejects register_prefetch=true
     * unless pipeline="compv3" (and this function only runs inside the
     * prefetch_addr branch), so the flag alone decides the body here. */
    const bool compv3 = register_prefetch;
    if(compv3)
    {
        /* Prologue: stage tile k_lo into LDS and publish it; the loop starts
         * from the offsets of tile k_lo + block_k. */
        rocke_ctl_staged_t a_st;
        rocke_ctl_staged_t b_st;
        rocke_coalesced_tile_loader_issue_slots(
            b, &ctx->a_sync_loader, ctx->a_rsrc, &a_slots, offs0, &a_st);
        rocke_coalesced_tile_loader_issue_slots(
            b, &ctx->b_sync_loader, ctx->b_rsrc, &b_slots, offs0 + n_a, &b_st);
        rocke_value_t* k_one = rocke_b_add(b, k_lo, ctx->c_block_k);
        ctx->k_off_capture = k_one;
        rocke_coalesced_tile_loader_slot_offsets(
            b, &ctx->a_sync_loader, &a_slots, a_fn, ctx, offs0);
        rocke_coalesced_tile_loader_slot_offsets(
            b, &ctx->b_sync_loader, &b_slots, b_fn, ctx, offs0 + n_a);
        wgrad_store_lds(b, ctx, 0, &a_st);
        wgrad_store_lds(b, ctx, 1, &b_st);
        rocke_b_sync(b);
        if(!rocke_ir_builder_ok(b))
            return;
    }

    rocke_iter_arg_t iter_args[WGRAD_PFA_MAX_ITER_ARGS];
    char off_names[WGRAD_PFA_MAX_ITER_ARGS][24];
    for(int i = 0; i < num_accs; ++i)
    {
        iter_args[i].name = ctx->acc_names[i];
        iter_args[i].init = ctx->acc_inits[i];
    }
    for(int i = 0; i < n_off; ++i)
    {
        snprintf(off_names[i], sizeof(off_names[i]), "pfa_off%d", i);
        iter_args[num_accs + i].name = off_names[i];
        iter_args[num_accs + i].init = offs0[i];
    }

    rocke_for_t for_op = rocke_b_scf_for_iter(b,
                                              k_lo,
                                              ctx->c_K_gemm,
                                              ctx->c_block_k,
                                              iter_args,
                                              num_accs + n_off,
                                              "k0",
                                              /*unroll=*/false,
                                              /*elide_trailing_barrier=*/true);
    if(!rocke_ir_builder_ok(b))
        return;

    rocke_value_t* iter_vars[WGRAD_PFA_MAX_ITER_ARGS];
    for(int i = 0; i < for_op.num_iter_vars; ++i)
        iter_vars[i] = for_op.iter_vars[i];

    rocke_b_region_enter(b, for_op.body);
    {
        rocke_ctl_staged_t a_staged;
        rocke_ctl_staged_t b_staged;
        rocke_coalesced_tile_loader_issue_slots(
            b, &ctx->a_sync_loader, ctx->a_rsrc, &a_slots, iter_vars + num_accs, &a_staged);
        rocke_coalesced_tile_loader_issue_slots(
            b, &ctx->b_sync_loader, ctx->b_rsrc, &b_slots, iter_vars + num_accs + n_a, &b_staged);

        /* _tile_offsets(k0 + block_k), or k0 + 2*block_k under compv3: the
         * loads just issued are already tile k0 + block_k's. */
        rocke_value_t* k_step = compv3 ? rocke_b_const_i32(b, 2 * ctx->block_k) : ctx->c_block_k;
        rocke_value_t* k_next = rocke_b_add(b, for_op.iv, k_step);
        rocke_value_t* yields[WGRAD_PFA_MAX_ITER_ARGS];
        ctx->k_off_capture = k_next;
        rocke_coalesced_tile_loader_slot_offsets(
            b, &ctx->a_sync_loader, &a_slots, a_fn, ctx, yields + num_accs);
        rocke_coalesced_tile_loader_slot_offsets(
            b, &ctx->b_sync_loader, &b_slots, b_fn, ctx, yields + num_accs + n_a);

        if(compv3)
        {
            /* MFMAs out of LDS while the loads fly, then overwrite LDS. */
            rocke_conv_emit_mfma_phase(ctx, ctx->A_smem, ctx->B_smem, iter_vars, num_accs, yields);
            rocke_b_sync(b);
            wgrad_store_lds(b, ctx, 0, &a_staged);
            wgrad_store_lds(b, ctx, 1, &b_staged);
            rocke_b_sync(b);
        }
        else
        {
            wgrad_store_lds(b, ctx, 0, &a_staged);
            wgrad_store_lds(b, ctx, 1, &b_staged);
            rocke_b_sync(b);
            rocke_conv_emit_mfma_phase(ctx, ctx->A_smem, ctx->B_smem, iter_vars, num_accs, yields);
            rocke_b_sync(b);
        }
        rocke_b_scf_yield(b, yields, num_accs + n_off);
    }
    rocke_b_region_leave(b);
    if(!rocke_ir_builder_ok(b))
        return;

    /* final_accs = for_op.results[:n_acc] */
    ctx->num_final_accs = num_accs;
    for(int i = 0; i < num_accs; ++i)
        ctx->final_accs[i] = for_op.op->results[i];
}

// ---------------------------------------------------------------------------
// prefetch_global_regs K loop
// ---------------------------------------------------------------------------

/* Mirrors the Python ``elif spec.prefetch_global_regs:`` K-loop branch. The prologue
 * issues tile k_lo's global reads into VGPRs. Each iteration writes the tile
 * it carries to LDS, publishes it, and only then issues tile k+1's reads,
 * which stay in flight under tile k's MFMAs and arrive as the next
 * iteration's carried values. Both barriers are LDS-only: a full barrier would
 * wait for those reads too. The reads issued in the last iteration are never
 * stored. */
static void wgrad_emit_kloop_prefetch_global_regs(rocke_conv_build_ctx_t* ctx)
{
    rocke_ir_builder_t* b = ctx->b;
    const int num_accs = ctx->num_accs;

    /* _split_desc_fns(): ctx->a_descriptor_fn / b_descriptor_fn already carry
     * the K-outer coordinate swap. */
    rocke_loads_descriptor_fn a_fn = ctx->a_descriptor_fn;
    rocke_loads_descriptor_fn b_fn = ctx->b_descriptor_fn;

    /* _load_regs(k_lo) */
    rocke_value_t* k_lo = (ctx->kloop_k_lo != NULL) ? ctx->kloop_k_lo : ctx->c0;
    rocke_ctl_staged_t a0;
    rocke_ctl_staged_t b0;
    ctx->k_off_capture = k_lo;
    rocke_coalesced_tile_loader_load_global(
        b, &ctx->a_sync_loader, ctx->tid, a_fn, ctx, ctx->a_rsrc, NULL, &a0);
    rocke_coalesced_tile_loader_load_global(
        b, &ctx->b_sync_loader, ctx->tid, b_fn, ctx, ctx->b_rsrc, NULL, &b0);
    if(!rocke_ir_builder_ok(b))
        return;

    const int n_a = a0.count;
    const int n_v = a0.count + b0.count;
    if(num_accs + n_v > WGRAD_PFA_MAX_ITER_ARGS)
    {
        rocke_i_set_err(
            b,
            ROCKE_ERR_VALUE,
            "prefetch_global_regs: %d accumulators + %d staged vectors exceed %d iter args",
            num_accs,
            n_v,
            WGRAD_PFA_MAX_ITER_ARGS);
        return;
    }

    rocke_iter_arg_t iter_args[WGRAD_PFA_MAX_ITER_ARGS];
    char reg_names[WGRAD_PFA_MAX_ITER_ARGS][24];
    for(int i = 0; i < num_accs; ++i)
    {
        iter_args[i].name = ctx->acc_names[i];
        iter_args[i].init = ctx->acc_inits[i];
    }
    for(int i = 0; i < n_a; ++i)
    {
        snprintf(reg_names[i], sizeof(reg_names[i]), "pgra%d", i);
        iter_args[num_accs + i].name = reg_names[i];
        iter_args[num_accs + i].init = a0.vecs[i].v;
    }
    for(int i = 0; i < b0.count; ++i)
    {
        snprintf(reg_names[n_a + i], sizeof(reg_names[n_a + i]), "pgrb%d", i);
        iter_args[num_accs + n_a + i].name = reg_names[n_a + i];
        iter_args[num_accs + n_a + i].init = b0.vecs[i].v;
    }

    rocke_for_t for_op = rocke_b_scf_for_iter(b,
                                              k_lo,
                                              ctx->c_K_gemm,
                                              ctx->c_block_k,
                                              iter_args,
                                              num_accs + n_v,
                                              "k0",
                                              /*unroll=*/false,
                                              /*elide_trailing_barrier=*/true);
    if(!rocke_ir_builder_ok(b))
        return;

    rocke_b_region_enter(b, for_op.body);
    {
        /* The (row, col) of each chunk depends only on tid, so the prologue's
         * slots address the carried values of every tile. */
        rocke_ctl_staged_t a_cur = a0;
        rocke_ctl_staged_t b_cur = b0;
        for(int i = 0; i < n_a; ++i)
            a_cur.vecs[i].v = for_op.iter_vars[num_accs + i];
        for(int i = 0; i < b0.count; ++i)
            b_cur.vecs[i].v = for_op.iter_vars[num_accs + n_a + i];
        wgrad_store_lds(b, ctx, 0, &a_cur);
        wgrad_store_lds(b, ctx, 1, &b_cur);
        rocke_b_sync_lds_only(b);

        /* _load_regs(k0 + block_k) */
        rocke_ctl_staged_t a_next;
        rocke_ctl_staged_t b_next;
        ctx->k_off_capture = rocke_b_add(b, for_op.iv, ctx->c_block_k);
        rocke_coalesced_tile_loader_load_global(
            b, &ctx->a_sync_loader, ctx->tid, a_fn, ctx, ctx->a_rsrc, NULL, &a_next);
        rocke_coalesced_tile_loader_load_global(
            b, &ctx->b_sync_loader, ctx->tid, b_fn, ctx, ctx->b_rsrc, NULL, &b_next);

        ctx->k_off_capture = for_op.iv;
        rocke_value_t* yields[WGRAD_PFA_MAX_ITER_ARGS];
        rocke_conv_emit_mfma_phase(
            ctx, ctx->A_smem, ctx->B_smem, for_op.iter_vars, num_accs, yields);
        rocke_b_sync_lds_only(b);
        for(int i = 0; i < a_next.count; ++i)
            yields[num_accs + i] = a_next.vecs[i].v;
        for(int i = 0; i < b_next.count; ++i)
            yields[num_accs + n_a + i] = b_next.vecs[i].v;
        rocke_b_scf_yield(b, yields, num_accs + n_v);
    }
    rocke_b_region_leave(b);
    if(!rocke_ir_builder_ok(b))
        return;

    /* final_accs = for_op.results[:n_acc] */
    ctx->num_final_accs = num_accs;
    for(int i = 0; i < num_accs; ++i)
        ctx->final_accs[i] = for_op.op->results[i];
}

// ---------------------------------------------------------------------------
// Overlapped register-prefetch K loop (prefetch_global_regs + unroll_k)
// ---------------------------------------------------------------------------

/* One staged chunk of the overlapped loop: the operand (0 = A, 1 = B), the LDS
 * buffer it goes to and the carried vector. */
typedef struct wgrad_overlap_work
{
    int t;
    rocke_value_t* dst;
    rocke_ctl_staged_vec_t vec;
} wgrad_overlap_work_t;

typedef struct wgrad_overlap_phase
{
    wgrad_overlap_work_t work[2 * ROCKE_CTL_MAX_VECS_PER_THREAD];
    int count;
    int done;
} wgrad_overlap_phase_t;

/* loader.store_lds(b, smem_dst=dst, staged=[item]) of the (pre-split) loader. */
static void wgrad_overlap_store_chunk(rocke_conv_build_ctx_t* ctx, const wgrad_overlap_work_t* w)
{
    rocke_ir_builder_t* b = ctx->b;
    const rocke_coalesced_tile_loader_t* loader = w->t ? &ctx->b_sync_loader : &ctx->a_sync_loader;
    if(ctx->tf32_presplit_kouter)
    {
        const int small_col = w->t ? ctx->presplit_kouter_col_b : ctx->presplit_kouter_col_a;
        rocke_conv_tf32_presplit_store_ex(b,
                                          w->dst,
                                          w->vec.row,
                                          w->vec.col,
                                          w->vec.v,
                                          loader->load_vec,
                                          small_col,
                                          w->t ? ctx->gps_b : ctx->gps_a);
        return;
    }
    rocke_ctl_staged_t one;
    one.count = 1;
    one.vecs[0] = w->vec;
    rocke_coalesced_tile_loader_store_lds(b, loader, w->dst, &one);
}

static void
    wgrad_overlap_store_until(rocke_conv_build_ctx_t* ctx, wgrad_overlap_phase_t* ph, int end)
{
    while(ph->done < end)
    {
        wgrad_overlap_store_chunk(ctx, &ph->work[ph->done]);
        ++ph->done;
    }
}

static void wgrad_overlap_between(rocke_conv_build_ctx_t* ctx, int step, int steps)
{
    wgrad_overlap_phase_t* ph = (wgrad_overlap_phase_t*)ctx->between_steps_user;
    wgrad_overlap_store_until(ctx, ph, (ph->count * (step + 1)) / steps);
}

/* _chunks(staged, A_dst, B_dst): A's chunks, then B's. */
static void wgrad_overlap_chunks(wgrad_overlap_phase_t* ph,
                                 const rocke_ctl_staged_t* a_st,
                                 const rocke_ctl_staged_t* b_st,
                                 rocke_value_t* A_dst,
                                 rocke_value_t* B_dst)
{
    ph->count = 0;
    ph->done = 0;
    for(int i = 0; i < a_st->count; ++i)
    {
        wgrad_overlap_work_t* w = &ph->work[ph->count++];
        w->t = 0;
        w->dst = A_dst;
        w->vec = a_st->vecs[i];
    }
    for(int i = 0; i < b_st->count; ++i)
    {
        wgrad_overlap_work_t* w = &ph->work[ph->count++];
        w->t = 1;
        w->dst = B_dst;
        w->vec = b_st->vecs[i];
    }
}

/* _overlapped_phase(bufs, accs_in, staged) */
static void wgrad_overlap_phase(rocke_conv_build_ctx_t* ctx,
                                rocke_value_t* A_src,
                                rocke_value_t* B_src,
                                rocke_value_t* A_dst,
                                rocke_value_t* B_dst,
                                rocke_value_t* const* accs_in,
                                const rocke_ctl_staged_t* a_st,
                                const rocke_ctl_staged_t* b_st,
                                rocke_value_t** accs_out)
{
    wgrad_overlap_phase_t ph;
    wgrad_overlap_chunks(&ph, a_st, b_st, A_dst, B_dst);
    ctx->between_steps = wgrad_overlap_between;
    ctx->between_steps_user = &ph;
    rocke_conv_emit_mfma_phase(ctx, A_src, B_src, accs_in, ctx->num_accs, accs_out);
    ctx->between_steps = NULL;
    ctx->between_steps_user = NULL;
    wgrad_overlap_store_until(ctx, &ph, ph.count);
}

/* _clamp(k_next): a read past the slice end goes to the zero-filled wg_K. */
static rocke_value_t* wgrad_overlap_clamp(rocke_conv_build_ctx_t* ctx, rocke_value_t* k_next)
{
    if(ctx->kloop_k_zero_fill == NULL)
        return k_next;
    rocke_ir_builder_t* b = ctx->b;
    rocke_value_t* in_slice = rocke_b_cmp_lt(b, k_next, ctx->c_K_gemm);
    return rocke_b_select(b, in_slice, k_next, ctx->kloop_k_zero_fill);
}

/* _load_regs(k_off) */
static void wgrad_overlap_load_regs(rocke_conv_build_ctx_t* ctx,
                                    rocke_value_t* k_off,
                                    rocke_ctl_staged_t* a_st,
                                    rocke_ctl_staged_t* b_st)
{
    rocke_ir_builder_t* b = ctx->b;
    ctx->k_off_capture = k_off;
    a_st->count = 0;
    b_st->count = 0;
    rocke_coalesced_tile_loader_load_global(
        b, &ctx->a_sync_loader, ctx->tid, ctx->a_descriptor_fn, ctx, ctx->a_rsrc, NULL, a_st);
    rocke_coalesced_tile_loader_load_global(
        b, &ctx->b_sync_loader, ctx->tid, ctx->b_descriptor_fn, ctx, ctx->b_rsrc, NULL, b_st);
}

/* Mirrors the Python ``if spec.prefetch_global_regs and spec.unroll_k:`` K-loop
 * branch: the forward kernel's overlapped register-prefetch loop on two LDS
 * buffers, with the unroll_k loop's split-K redirect. The phase of tile t
 * issues tile t+2's global reads, then runs tile t's MFMAs out of one buffer
 * while it stores (splits, pre-split) the carried tile t+1 into the other,
 * the stores placed between the MFMA steps through the between_steps hook.
 * One LDS-only barrier per phase. */
static void wgrad_emit_kloop_prefetch_overlap(rocke_conv_build_ctx_t* ctx)
{
    rocke_ir_builder_t* b = ctx->b;
    const int num_accs = ctx->num_accs;
    const int block_k = ctx->block_k;
    rocke_value_t* c_2block_k = rocke_b_const_i32(b, 2 * block_k);
    rocke_value_t* k_lo = (ctx->kloop_k_lo != NULL) ? ctx->kloop_k_lo : ctx->c0;

    /* Prologue: tile k_lo into buffer 0, tile k_lo + 1 in flight in VGPRs. */
    rocke_ctl_staged_t a0;
    rocke_ctl_staged_t b0;
    wgrad_overlap_load_regs(ctx, k_lo, &a0, &b0);
    if(!rocke_ir_builder_ok(b))
        return;
    {
        wgrad_overlap_phase_t ph;
        wgrad_overlap_chunks(&ph, &a0, &b0, ctx->A_smem, ctx->B_smem);
        wgrad_overlap_store_until(ctx, &ph, ph.count);
    }
    rocke_ctl_staged_t a1;
    rocke_ctl_staged_t b1;
    wgrad_overlap_load_regs(
        ctx, wgrad_overlap_clamp(ctx, rocke_b_add(b, k_lo, ctx->c_block_k)), &a1, &b1);
    rocke_b_sync_lds_only(b);
    if(!rocke_ir_builder_ok(b))
        return;

    const int n_a = a1.count;
    const int n_v = a1.count + b1.count;
    if(num_accs + n_v > WGRAD_PFA_MAX_ITER_ARGS)
    {
        rocke_i_set_err(
            b,
            ROCKE_ERR_VALUE,
            "prefetch_global_regs: %d accumulators + %d staged vectors exceed %d iter args",
            num_accs,
            n_v,
            WGRAD_PFA_MAX_ITER_ARGS);
        return;
    }

    rocke_iter_arg_t iter_args[WGRAD_PFA_MAX_ITER_ARGS];
    char reg_names[WGRAD_PFA_MAX_ITER_ARGS][24];
    for(int i = 0; i < num_accs; ++i)
    {
        iter_args[i].name = ctx->acc_names[i];
        iter_args[i].init = ctx->acc_inits[i];
    }
    for(int i = 0; i < n_a; ++i)
    {
        snprintf(reg_names[i], sizeof(reg_names[i]), "pgra%d", i);
        iter_args[num_accs + i].name = reg_names[i];
        iter_args[num_accs + i].init = a1.vecs[i].v;
    }
    for(int i = 0; i < b1.count; ++i)
    {
        snprintf(reg_names[n_a + i], sizeof(reg_names[n_a + i]), "pgrb%d", i);
        iter_args[num_accs + n_a + i].name = reg_names[n_a + i];
        iter_args[num_accs + n_a + i].init = b1.vecs[i].v;
    }

    rocke_for_t for_op = rocke_b_scf_for_iter(b,
                                              k_lo,
                                              ctx->c_K_gemm,
                                              c_2block_k,
                                              iter_args,
                                              num_accs + n_v,
                                              "k_unroll",
                                              /*unroll=*/false,
                                              /*elide_trailing_barrier=*/true);
    if(!rocke_ir_builder_ok(b))
        return;

    rocke_b_region_enter(b, for_op.body);
    {
        /* The (row, col) of each chunk depends only on tid, so the prologue's
         * slots address the carried values of every tile. */
        rocke_ctl_staged_t a_car = a1;
        rocke_ctl_staged_t b_car = b1;
        for(int i = 0; i < n_a; ++i)
            a_car.vecs[i].v = for_op.iter_vars[num_accs + i];
        for(int i = 0; i < b1.count; ++i)
            b_car.vecs[i].v = for_op.iter_vars[num_accs + n_a + i];
        rocke_value_t* k_odd = rocke_b_add(b, for_op.iv, ctx->c_block_k);

        /* Phase A: tile k out of buffer 0, tile k+1 into buffer 1. */
        rocke_ctl_staged_t a_ld;
        rocke_ctl_staged_t b_ld;
        wgrad_overlap_load_regs(
            ctx, wgrad_overlap_clamp(ctx, rocke_b_add(b, for_op.iv, c_2block_k)), &a_ld, &b_ld);
        ctx->k_off_capture = for_op.iv;
        rocke_value_t* accs_a[ROCKE_CONV_MAX_ACCS];
        wgrad_overlap_phase(ctx,
                            ctx->A_smem,
                            ctx->B_smem,
                            ctx->A_smem2,
                            ctx->B_smem2,
                            for_op.iter_vars,
                            &a_car,
                            &b_car,
                            accs_a);
        rocke_b_sync_lds_only(b);

        /* Phase B: the buffers swap roles. */
        rocke_value_t* c_3block_k = rocke_b_const_i32(b, 3 * block_k);
        wgrad_overlap_load_regs(
            ctx, wgrad_overlap_clamp(ctx, rocke_b_add(b, for_op.iv, c_3block_k)), &a_car, &b_car);
        ctx->k_off_capture = k_odd;
        rocke_value_t* yields[WGRAD_PFA_MAX_ITER_ARGS];
        wgrad_overlap_phase(ctx,
                            ctx->A_smem2,
                            ctx->B_smem2,
                            ctx->A_smem,
                            ctx->B_smem,
                            accs_a,
                            &a_ld,
                            &b_ld,
                            yields);
        rocke_b_sync_lds_only(b);
        for(int i = 0; i < a_car.count; ++i)
            yields[num_accs + i] = a_car.vecs[i].v;
        for(int i = 0; i < b_car.count; ++i)
            yields[num_accs + n_a + i] = b_car.vecs[i].v;
        rocke_b_scf_yield(b, yields, num_accs + n_v);
    }
    rocke_b_region_leave(b);
    if(!rocke_ir_builder_ok(b))
        return;

    /* final_accs = for_op.results[:n_acc] */
    ctx->num_final_accs = num_accs;
    for(int i = 0; i < num_accs; ++i)
        ctx->final_accs[i] = for_op.op->results[i];
}

rocke_kernel_def_t* rocke_build_implicit_gemm_conv_wgrad(
    rocke_ir_builder_t* b, const rocke_implicit_gemm_conv_wgrad_spec_t* spec, const char* arch)
{
    if(b == NULL || spec == NULL)
        return NULL;
    if(arch == NULL)
        arch = "gfx950";

    /* --- validation --- */
    char reason[512];
    /* spec.validate() opens with the arch-free TF32 gate, raised as its bare
     * ValueError before is_valid_wgrad_spec runs. */
    if(wgrad_tf32_reason(spec, NULL, reason, sizeof(reason)))
    {
        rocke_i_set_err(b, ROCKE_ERR_VALUE, "%s", reason);
        return NULL;
    }
    if(!rocke_implicit_gemm_conv_wgrad_is_valid_spec(spec, arch, reason, sizeof(reason)))
    {
        rocke_i_set_err(b, ROCKE_ERR_VALUE, "wgrad: %s", reason);
        return NULL;
    }

    /* split_k=-1 (auto) is not supported in this port: Python resolves it via
     * resolve_conv_split_k / select_split_k_wgrad
     * (library/kernels/common/conv_split_k.py), which picks a degree > 1 for
     * most shapes.  Silently collapsing to 1 would mismatch the Python source
     * of truth (wrong kernel name, wrong grid) and could cause races if the
     * host launches with the degree Python's formula implies.  Callers must
     * resolve -1 before calling this function or pass an explicit degree. */
    int split_k = spec->split_k;
    if(split_k == -1)
    {
        rocke_i_set_err(b,
                        ROCKE_ERR_VALUE,
                        "wgrad: split_k=-1 (auto) is not supported in the C port; "
                        "resolve via select_split_k_wgrad and pass the explicit degree");
        return NULL;
    }

    /* streamk_ctas needs no resolution here: the CTA pool is a launch
     * parameter, so -1 (auto) and any explicit pool build the same kernel. */
    const bool is_streamk = wgrad_streamk_on(spec);
    const char* sk_red = wgrad_streamk_reduction(spec);
    const bool streamk_atomic
        = is_streamk && (strcmp(sk_red, "atomic") == 0 || strcmp(sk_red, "workspace") == 0);

    bool effective_two_stage = spec->two_stage;

    bool is_split_k = split_k > 1;

    /* split_k atomic (>1) supported for fp32, fp16, bf16 output dtypes */
    if(is_split_k)
    {
        const char* dt = spec->dtype_d ? spec->dtype_d : "fp16";
        if(strcmp(dt, "fp32") != 0 && strcmp(dt, "fp16") != 0 && strcmp(dt, "bf16") != 0)
        {
            rocke_i_set_err(
                b, ROCKE_ERR_VALUE, "wgrad: split_k atomic requires dtype_d in fp32/fp16/bf16");
            return NULL;
        }
    }

    int wg_K = rocke_wgrad_conv_spec_wg_K(spec);
    int wg_M = rocke_wgrad_conv_spec_wg_M(spec);
    int wg_N = rocke_wgrad_conv_spec_wg_N(spec);

    /* --- wgrad ctx: host state only, filled as the params are declared --- */
    rocke_conv_build_ctx_t ctx;
    bool is_two_stage = is_split_k && effective_two_stage;
    rocke_value_t* ks_param = NULL;
    rocke_value_t* ks_count_param = NULL;
    rocke_value_t* ws_ptr = NULL;
    memset(&ctx, 0, sizeof(ctx));

    /* --- kernel params with wgrad names (Python: dY, X, dW, *_bytes) --- */
    rocke_param_opts_t ro_opts;
    memset(&ro_opts, 0, sizeof(ro_opts));
    ro_opts.noalias = true;
    ro_opts.noalias_set = true;
    ro_opts.readonly = true;
    ro_opts.readonly_set = true;
    ro_opts.align = 16;
    ro_opts.align_set = true;

    rocke_param_opts_t d_opts;
    memset(&d_opts, 0, sizeof(d_opts));
    d_opts.noalias = true;
    d_opts.noalias_set = true;
    /* split_k>1: dW is read+write (atomic); split_k=1: writeonly.
     * Caller MUST zero-init dW before launch for atomic paths -- the kernel only
     * issues atomic-adds.  See the header contract note for details. */
    d_opts.writeonly = !is_split_k && !streamk_atomic;
    d_opts.writeonly_set = true;
    d_opts.align = 16;
    d_opts.align_set = true;

    /* dtype for dW/dY/X: rocke_b_io_ir_type handles f16/bf16 only.
     * fp32 inputs/outputs use rocke_f32() directly. */
#define _WGRAD_ELEM_TYPE(dt_field, fallback)                                             \
    (((dt_field) && (strcmp((dt_field), "fp32") == 0 || strcmp((dt_field), "f32") == 0)) \
         ? rocke_f32()                                                                   \
         : rocke_b_io_ir_type(b, (dt_field) ? (dt_field) : (fallback)))

    const rocke_type_t* dw_elem = _WGRAD_ELEM_TYPE(spec->dtype_d, "fp16");
    const rocke_type_t* dw_glob = rocke_ptr_type(b, dw_elem, "global");

    const rocke_type_t* dy_glob
        = rocke_ptr_type(b, _WGRAD_ELEM_TYPE(spec->dtype_a, "fp16"), "global");
    const rocke_type_t* x_glob
        = rocke_ptr_type(b, _WGRAD_ELEM_TYPE(spec->dtype_b, "fp16"), "global");
#undef _WGRAD_ELEM_TYPE
    rocke_value_t* dY = NULL;
    rocke_value_t* X = NULL;
    rocke_value_t* dW = NULL;
    rocke_value_t* dY_bytes = NULL;
    rocke_value_t* X_bytes = NULL;
    rocke_value_t* dW_bytes = NULL;

    /* Stream-K linear/tree: per-wave ready flags and per-CTA partial slots.
     * Both are read back by the tile owner, so neither is writeonly. */
    rocke_value_t* sk_flags = NULL;
    rocke_value_t* sk_partials = NULL;
    wgrad_streamk_args_t sk_args;
    memset(&sk_args, 0, sizeof(sk_args));

    /* ---- the whole kernarg list ----
     * Pointers, byte sizes, the shared extent block, wgrad's own GEMM dims,
     * strides and magic pairs, then the variant-specific extras -- emitted
     * from the ordered ABI list, as the Python builder emits from
     * conv_arg_names(direction="wgrad"), so the order cannot drift from the
     * launch signature. */
    {
        const bool is_3d = spec->problem.is_3d;
        rocke_param_opts_t ws_opts;
        memset(&ws_opts, 0, sizeof(ws_opts));
        ws_opts.noalias = true;
        ws_opts.noalias_set = true;
        /* Not writeonly: an atomicrmw reads its target. */
        ws_opts.align = 16;
        ws_opts.align_set = true;
        WgradPtrDecl ptrs;
        ptrs.a_type = dy_glob;
        ptrs.b_type = x_glob;
        ptrs.d_type = dw_glob;
        ptrs.ro_opts = &ro_opts;
        ptrs.d_opts = &d_opts;
        ptrs.ws_opts = &ws_opts;
        const rocke_conv_param_slot_t slots[] = {
            {"dY", &dY},
            {"X", &X},
            {"dW", &dW},
            {"dY_bytes", &dY_bytes},
            {"X_bytes", &X_bytes},
            {"dW_bytes", &dW_bytes},
            {"p_N", &ctx.p_N},
            {"p_Hi", &ctx.p_Hi},
            {"p_Wi", &ctx.p_Wi},
            {"p_C", &ctx.p_C},
            {"p_K", &ctx.p_K},
            {"p_Y", &ctx.p_Y},
            {"p_X", &ctx.p_X},
            {"p_Z", &ctx.p_Z},
            {"p_Di", &ctx.p_Di},
            {"p_sH", &ctx.p_sH},
            {"p_sW", &ctx.p_sW},
            {"p_pH", &ctx.p_pH},
            {"p_pW", &ctx.p_pW},
            {"p_dH", &ctx.p_dH},
            {"p_dW", &ctx.p_dW},
            {"p_sD", &ctx.p_sD},
            {"p_pD", &ctx.p_pD},
            {"p_dD", &ctx.p_dD},
            {"p_groups", &ctx.p_groups},
            {"p_Ho", &ctx.p_Ho},
            {"p_Wo", &ctx.p_Wo},
            {"p_Do", &ctx.p_Do},
            {"p_cpg", &ctx.p_cpg},
            {"p_kpg", &ctx.p_kpg},
            {"p_wg_M", &ctx.p_wg_M},
            {"p_wg_N", &ctx.p_wg_N},
            {"p_wg_K", &ctx.p_wg_K},
            {"p_dY_stride_n", &ctx.p_dY_stride_n},
            {"p_dY_stride_do", &ctx.p_dY_stride_do},
            {"p_dY_stride_ho", &ctx.p_dY_stride_ho},
            {"p_dY_stride_wo", &ctx.p_dY_stride_wo},
            {"p_X_stride_n", &ctx.p_X_stride_n},
            {"p_X_stride_di", &ctx.p_X_stride_di},
            {"p_X_stride_hi", &ctx.p_X_stride_hi},
            {"p_X_stride_wi", &ctx.p_X_stride_wi},
            {"p_dW_stride_k", &ctx.p_dW_stride_k},
            {"p_dW_stride_z", &ctx.p_dW_stride_z},
            {"p_dW_stride_y", &ctx.p_dW_stride_y},
            {"p_dW_stride_x", &ctx.p_dW_stride_x},
            {"p_magic_k_Do_mult", &ctx.p_magic_k_Do_mult},
            {"p_magic_k_Do_shift", &ctx.p_magic_k_Do_shift},
            {"p_magic_k_Ho_mult", &ctx.p_magic_k_Ho_mult},
            {"p_magic_k_Ho_shift", &ctx.p_magic_k_Ho_shift},
            {"p_magic_k_Wo_mult", &ctx.p_magic_k_Wo_mult},
            {"p_magic_k_Wo_shift", &ctx.p_magic_k_Wo_shift},
            {"p_magic_n_Y_mult", &ctx.p_magic_n_Y_mult},
            {"p_magic_n_Y_shift", &ctx.p_magic_n_Y_shift},
            {"p_magic_n_X_mult", &ctx.p_magic_n_X_mult},
            {"p_magic_n_X_shift", &ctx.p_magic_n_X_shift},
            {"p_magic_n_cpg_mult", &ctx.p_magic_n_cpg_mult},
            {"p_magic_n_cpg_shift", &ctx.p_magic_n_cpg_shift},
            {"p_num_pid_m", &ctx.p_num_pid_m},
            {"p_num_pid_n", &ctx.p_num_pid_n},
            /* ws_bytes is consumed by the host only; it has no slot. */
            {"ws_ptr", &ws_ptr},
            {"ks", &ks_param},
            {"ks_count", &ks_count_param},
            {"sk_flags", &sk_flags},
            {"sk_partials", &sk_partials},
            {"sk_iters_per_tile", &sk_args.iters_per_tile},
            {"sk_dp_tiles", &sk_args.dp_tiles},
            {"sk_ctas", &sk_args.ctas},
            {"sk_iters_per_cta", &sk_args.iters_per_cta},
            {"sk_extra_iters", &sk_args.extra_iters},
            {"sk_pool", &sk_args.pool},
            {"sk_tree_rounds", &sk_args.tree_rounds},
            {"zf_flags", &ctx.zf_flags},
            {"zf_tok_lo", &ctx.zf_tok_lo},
            {"zf_tok_hi", &ctx.zf_tok_hi},
        };
        rocke_conv_arg_list_t abi;
        ctx.params_is_3d = is_3d;
        if(!rocke_conv_arg_names_ex("wgrad", is_3d, is_two_stage, is_streamk ? sk_red : NULL, &abi))
        {
            rocke_i_set_err(b, ROCKE_ERR_VALUE, "wgrad: no kernarg ABI for this variant");
            return NULL;
        }
        if(spec->zero_flag)
            rocke_conv_wgrad_append_zero_flag(&abi);
        if(!rocke_conv_emit_param_block(
               b, &abi, wgrad_declare_ptr, &ptrs, slots, (int)(sizeof(slots) / sizeof(slots[0]))))
        {
            return NULL;
        }
    }
    /* The zero_flag prologue (emitted inside the init) stores into dW. */
    ctx.D = dW;
    if(!wgrad_build_ctx_init(&ctx, b, spec, arch, wg_K, ks_param, ks_count_param))
        return NULL;

    /* Wire the params we declared into the ctx slots the phases read */
    ctx.A = dY;
    ctx.Bp = X;
    ctx.D = dW;
    ctx.A_bytes = dY_bytes;
    ctx.B_bytes = X_bytes;
    ctx.D_bytes = dW_bytes;

    /* Pointwise prologue IR constants (mirrors Python build_implicit_gemm_conv_wgrad,
     * before dy_buf_rsrc = make_buffer_resource):
     *   if p.is_pointwise:
     *     _c_K_ir   = b.const_i32(p.kpg)  <- first
     *     _c_C_ir   = b.const_i32(p.cpg)  <- second
     *     _c_wgM_ir = b.const_i32(wg_M)   <- third
     *     _c_wgN_ir = b.const_i32(wg_N)   <- fourth
     *     _c_wgK_ir = b.const_i32(wg_K)   <- fifth
     * Emitted before buffer_rsrc so the SSA sequence matches Python. */
    if(ctx.is_pointwise)
    {
        /* AOT: every pointwise bound is a kernarg, so nothing is emitted here.
         * The slot names below are historical; the comment gives the Python
         * name each one carries. */
        ctx.ir_c_C_pw = ctx.p_kpg; /* _c_K_ir   */
        ctx.ir_c_K_pw = ctx.p_cpg; /* _c_C_ir   */
        ctx.ir_c_M_pw = ctx.p_wg_M; /* _c_wgM_ir */
        ctx.ir_always_valid = ctx.p_wg_N; /* _c_wgN_ir */
        ctx.ir_c_wgN_pw = ctx.p_wg_K; /* _c_wgK_ir */
    }
    else
    {
        ctx.ir_c_C_pw = ctx.ir_c_K_pw = ctx.ir_c_M_pw = ctx.ir_always_valid = NULL;
        ctx.ir_c_wgN_pw = NULL;
    }

    /* --- wgrad-specific descriptors ---
     * Pointwise fast path (Y=X=1, stride=1, pad=0): descriptors are NULL; the
     * wgrad_dy_descriptor / wgrad_x_descriptor closures use flat arithmetic.
     * Non-pointwise: build the full coordinate-transform descriptor DAGs. */
    rocke_tensor_descriptor_t* dY_desc = NULL;
    rocke_tensor_descriptor_t* X_desc = NULL;
    if(!ctx.is_pointwise)
    {
        /* AOT: every extent, stride and magic constant is a kernarg. The dY
         * and X descriptors are the forward D/A DAGs under wgrad's coord
         * names, so they reuse the shared builders with wgrad's stride slots
         * and magic families (k_ for the reduction, n_ for the filter). */
        rocke_conv_dyn_desc_opts_t dy_opts;
        rocke_conv_dyn_desc_opts_t x_opts;
        rocke_conv_dyn_desc_opts_t dw_opts;
        const bool is_3d = spec->problem.is_3d;

        memset(&dy_opts, 0, sizeof(dy_opts));
        dy_opts.name = is_3d ? "dY_ndhwk" : "dY_nhwk";
        dy_opts.stride_n = ctx.p_dY_stride_n;
        dy_opts.stride_di = ctx.p_dY_stride_do;
        dy_opts.stride_hi = ctx.p_dY_stride_ho;
        dy_opts.stride_wi = ctx.p_dY_stride_wo;
        dy_opts.spatial_di.mult = ctx.p_magic_k_Do_mult;
        dy_opts.spatial_di.shift = ctx.p_magic_k_Do_shift;
        dy_opts.spatial_hi.mult = ctx.p_magic_k_Ho_mult;
        dy_opts.spatial_hi.shift = ctx.p_magic_k_Ho_shift;
        dy_opts.spatial_wi.mult = ctx.p_magic_k_Wo_mult;
        dy_opts.spatial_wi.shift = ctx.p_magic_k_Wo_shift;
        dY_desc
            = (rocke_tensor_descriptor_t*)rocke_conv_make_dy_descriptor_dynamic(b, &ctx, &dy_opts);

        memset(&x_opts, 0, sizeof(x_opts));
        x_opts.name = is_3d ? "X_ndhwc" : "X_nhwc";
        /* The shared load phase queries B_desc with ("k_out", "k_gemm"), so
         * the wgrad X descriptor exposes those names for the same axes the
         * forward A descriptor calls ("m", "k"). */
        x_opts.spatial_upper = "k_gemm";
        x_opts.channel_upper = "k_out";
        x_opts.stride_n = ctx.p_X_stride_n;
        x_opts.stride_di = ctx.p_X_stride_di;
        x_opts.stride_hi = ctx.p_X_stride_hi;
        x_opts.stride_wi = ctx.p_X_stride_wi;
        x_opts.spatial_di.mult = ctx.p_magic_k_Do_mult;
        x_opts.spatial_di.shift = ctx.p_magic_k_Do_shift;
        x_opts.spatial_hi.mult = ctx.p_magic_k_Ho_mult;
        x_opts.spatial_hi.shift = ctx.p_magic_k_Ho_shift;
        x_opts.spatial_wi.mult = ctx.p_magic_k_Wo_mult;
        x_opts.spatial_wi.shift = ctx.p_magic_k_Wo_shift;
        x_opts.channel_y.mult = ctx.p_magic_n_Y_mult;
        x_opts.channel_y.shift = ctx.p_magic_n_Y_shift;
        x_opts.channel_x.mult = ctx.p_magic_n_X_mult;
        x_opts.channel_x.shift = ctx.p_magic_n_X_shift;
        x_opts.channel_c.mult = ctx.p_magic_n_cpg_mult;
        x_opts.channel_c.shift = ctx.p_magic_n_cpg_shift;
        X_desc = (rocke_tensor_descriptor_t*)rocke_conv_make_a_descriptor_dynamic_opts(
            b, &ctx, /*decompose_m=*/true, &x_opts);

        /* dW is built lazily at the epilogue, where Python builds it -- doing
         * it here would emit its stride constant before the K-loop and shift
         * every SSA id in between. */
        (void)dw_opts;

        if(dY_desc == NULL || X_desc == NULL)
        {
            rocke_i_set_err(b, ROCKE_ERR_VALUE, "wgrad: descriptor build failed");
            return NULL;
        }
    }
    /* The forward phase functions query A_desc with ("m","k") and B_desc with
     * ("k_out","k_gemm") -- our descriptors are built with exactly those names. */
    ctx.A_desc = dY_desc;
    ctx.B_desc = X_desc;
    /* dW is built at the epilogue; see wgrad_build_dw_descriptor. */
    ctx.D_desc = NULL;

    /* Buffer resources */
    rocke_conv_buffer_resource_t a_rsrc, b_rsrc, d_rsrc;
    {
        a_rsrc.ptr = dY;
        a_rsrc.num_bytes = dY_bytes;
        a_rsrc.rsrc = rocke_b_buffer_rsrc(b, dY, dY_bytes);
        a_rsrc.soffset = rocke_b_const_i32(b, 0);
        b_rsrc.ptr = X;
        b_rsrc.num_bytes = X_bytes;
        b_rsrc.rsrc = rocke_b_buffer_rsrc(b, X, X_bytes);
        b_rsrc.soffset = rocke_b_const_i32(b, 0);
        d_rsrc.ptr = dW;
        d_rsrc.num_bytes = dW_bytes;
        d_rsrc.rsrc = rocke_b_buffer_rsrc(b, dW, dW_bytes);
        d_rsrc.soffset = rocke_b_const_i32(b, 0);
    }
    ctx.a_buf_rsrc = a_rsrc;
    ctx.b_buf_rsrc = b_rsrc;
    ctx.d_buf_rsrc = d_rsrc;
    ctx.a_rsrc = a_rsrc.rsrc;
    ctx.b_rsrc = b_rsrc.rsrc;
    ctx.d_rsrc = d_rsrc.rsrc;
    /* Plain global pointers for the gfx1250 async copy (no IR emitted). */
    ctx.a_ptr = dY;
    ctx.b_ptr = X;

    /* uniform_k_decode's loop-invariant strides (Python: the `if ukd:` block
     * after k_off_capture, i.e. after the buffer resources). */
    ctx.ukd = spec->uniform_k_decode;
    ctx.ukd_k0 = NULL;
    if(ctx.ukd)
    {
        const bool is3 = spec->problem.is_3d;
        int i = 0;
        ctx.ukd_s_dy[i] = ctx.p_dY_stride_n;
        ctx.ukd_s_x[i++] = ctx.p_X_stride_n;
        if(is3)
        {
            ctx.ukd_s_dy[i] = ctx.p_dY_stride_do;
            ctx.ukd_s_x[i++] = rocke_b_mul(b, ctx.p_sD, ctx.p_X_stride_di);
        }
        ctx.ukd_s_dy[i] = ctx.p_dY_stride_ho;
        ctx.ukd_s_dy[i + 1] = ctx.p_dY_stride_wo;
        ctx.ukd_s_x[i] = rocke_b_mul(b, ctx.p_sH, ctx.p_X_stride_hi);
        ctx.ukd_s_x[i + 1] = rocke_b_mul(b, ctx.p_sW, ctx.p_X_stride_wi);
        ctx.ukd_n_dig = i + 2;
        ctx.ukd_c1 = rocke_b_const_i32(b, 1);
        /* Python `halo`: the loop-invariant X offset steps between output rows. */
        ctx.ukd_halo = spec->x_halo_image;
        if(ctx.ukd_halo)
        {
            if(is3)
            {
                rocke_value_t* m0 = rocke_b_mul(b, ctx.p_Wo, ctx.ukd_s_x[3]);
                ctx.ukd_halo_k[0] = rocke_b_sub(b, ctx.ukd_s_x[2], m0);
                rocke_value_t* m1 = rocke_b_mul(b, ctx.p_Ho, ctx.ukd_s_x[2]);
                ctx.ukd_halo_k[1] = rocke_b_sub(b, ctx.ukd_s_x[1], m1);
                rocke_value_t* m2 = rocke_b_mul(b, ctx.p_Do, ctx.ukd_s_x[1]);
                ctx.ukd_halo_k[2] = rocke_b_sub(b, ctx.ukd_s_x[0], m2);
            }
            else
            {
                rocke_value_t* m0 = rocke_b_mul(b, ctx.p_Wo, ctx.ukd_s_x[2]);
                ctx.ukd_halo_k[0] = rocke_b_sub(b, ctx.ukd_s_x[1], m0);
                rocke_value_t* m1 = rocke_b_mul(b, ctx.p_Ho, ctx.ukd_s_x[1]);
                ctx.ukd_halo_k[1] = rocke_b_sub(b, ctx.ukd_s_x[0], m1);
            }
        }
    }

    /* Emit schedule prologue AFTER buffer resources -- mirrors Python ordering:
     *   make_buffer_resource(dY/X/dW) then schedule.emit_prologue(b). */
    rocke_schedule_policy_emit_prologue(&ctx.schedule, b);

    /* Element type for the transpose read. Mirrors Python's
     *   _smem_dtype = BF16 if a_dtype == bf16 else F32 if fp32 else None
     *   tr_dtype    = _smem_dtype if not None else F16
     * Type selection only -- emits no IR, so it is unconditional. Leaving this
     * NULL lets rocke_b_ds_read_tr16_b128 default to f16, which on gfx1250
     * (where the opcode is element-typed) would emit .v8f16 for a bf16 kernel. */
    ctx.tr_dtype = rocke_conv_tr_elem_dtype(spec->dtype_a);
    /* The LDS element type follows STORAGE: a TF32 kernel keeps fp32 tiles and
     * reinterprets each fragment it reads (_to_mma_operand). */
    ctx.smem_dtype = rocke_conv_smem_dtype_for(spec->dtype_a);
    ctx.is_tf32 = rocke_conv_data_is_tf32(spec->mma_dtype);
    /* Scheduling-hint multipliers: what one fragment read and one logical MMA
     * become in the ISA. 1 and 1 for every non-TF32 spec; under TF32 an
     * N-wide fp32 fragment is ceil(N / 4) ds_reads and an emulated atom issues
     * three BF16 MFMAs (bf16x3). */
    ctx.ds_reads_per_frag = 1;
    ctx.mfmas_per_mma = 1;
    if(ctx.is_tf32)
    {
        ctx.ds_reads_per_frag
            = (ctx.a_per_lane + ROCKE_CONV_TF32_LDS_LOAD_MAX - 1) / ROCKE_CONV_TF32_LDS_LOAD_MAX;
        ctx.mfmas_per_mma = rocke_conv_mfma_issues_per_mma(ctx.op);
    }

    /* K-outer transpose-read lane constants. Python emits these immediately
     * after schedule.emit_prologue() and before the k-loop (the intervening
     * closures emit no IR), so they must be materialised here to keep the SSA
     * numbering byte-identical. Emitted only on the K-outer path: an
     * unconditional emission would add ops to every existing config. */
    if(ctx.lds_k_outer && spec->wave_size == 64 && !ctx.kouter_plain_read)
    {
        /* Python: b.mul(b.mod(lane, b.const_i32(4)), b.const_i32(4)) -- evaluated
         * strictly left-to-right. C argument order is unspecified, so sequence
         * every operand into a temporary or the SSA numbering drifts. */
        rocke_value_t* c4a = rocke_b_const_i32(b, 4);
        rocke_value_t* m4 = rocke_b_mod(b, ctx.lane, c4a);
        rocke_value_t* c4b = rocke_b_const_i32(b, 4);
        ctx.tr_lane_mod4 = rocke_b_mul(b, m4, c4b);

        /* Python: b.div(b.mod(lane, b.const_i32(16)), b.const_i32(4)) */
        rocke_value_t* c16 = rocke_b_const_i32(b, 16);
        rocke_value_t* m16 = rocke_b_mod(b, ctx.lane, c16);
        rocke_value_t* c4c = rocke_b_const_i32(b, 4);
        ctx.tr_grp16 = rocke_b_div(b, m16, c4c);
    }

    if(!rocke_ir_builder_ok(b))
        return NULL;

    if(is_streamk)
    {
        wgrad_emit_streamk(&ctx, spec, dW, ws_ptr, sk_flags, sk_partials, &sk_args, wg_M, wg_N);
        if(!rocke_ir_builder_ok(b))
            return NULL;
        return b->kernel;
    }

    /* --- K-loop --- */
    if(spec->prefetch_global_regs && spec->unroll_k)
        wgrad_emit_kloop_prefetch_overlap(&ctx);
    else if(spec->unroll_k)
        rocke_conv_emit_kloop_unroll(&ctx);
    else if(spec->prefetch_global_regs)
        wgrad_emit_kloop_prefetch_global_regs(&ctx);
    else if(spec->prefetch_addr)
        wgrad_emit_kloop_prefetch_addr(&ctx, spec->register_prefetch);
    else if(ctx.async_global_lds)
        rocke_conv_emit_kloop_async_global_lds(&ctx);
    else if(!spec->async_dma)
        rocke_conv_emit_kloop_simple(&ctx);
    else
        rocke_conv_emit_kloop_async(&ctx);

    if(!rocke_ir_builder_ok(b))
        return NULL;

    /* --- epilogue --- */
    if(is_two_stage)
    {
        /* Two-stage deterministic: plain f32 store to per-k workspace slice. */
        rocke_conv_acc_epilogue_t identity = rocke_conv_acc_epilogue_default();
        rocke_value_t* post_accs[ROCKE_CONV_MAX_ACCS];
        rocke_conv_apply_accumulator_epilogue(
            b, &identity, ctx.final_accs, ctx.num_final_accs, post_accs);
        for(int i = 0; i < ctx.num_final_accs; ++i)
            ctx.final_accs[i] = post_accs[i];

        wgrad_emit_workspace_store_epilogue(b, &ctx, spec, ws_ptr, wg_M, wg_N);
    }
    else if(is_split_k)
    {
        /* Apply identity acc epilogue (wgrad spec has no acc_epilogue field). */
        rocke_conv_acc_epilogue_t identity = rocke_conv_acc_epilogue_default();
        rocke_value_t* post_accs[ROCKE_CONV_MAX_ACCS];
        rocke_conv_apply_accumulator_epilogue(
            b, &identity, ctx.final_accs, ctx.num_final_accs, post_accs);
        /* Overwrite final_accs with the post-epilogue values */
        for(int i = 0; i < ctx.num_final_accs; ++i)
            ctx.final_accs[i] = post_accs[i];
        if(spec->zero_flag)
            wgrad_emit_zero_flag_wait(b, &ctx, spec);

        /* Same order as Python: WMMA takes its own atomic epilogue unless the
         * cshuffle epilogue was asked for, which pairs through LDS on both
         * families. */
        const bool cshuffle_epi = spec->epilogue && strcmp(spec->epilogue, "cshuffle") == 0;
        if(ctx.is_wmma && !cshuffle_epi)
            wgrad_emit_split_k_epilogue_wmma(b, &ctx, spec, dW);
        else if(cshuffle_epi)
            wgrad_emit_split_k_cshuffle_epilogue(b, &ctx, spec, dW, wg_M, wg_N);
        else
            wgrad_emit_split_k_epilogue_f32(b, &ctx, spec, dW, wg_M, wg_N);
    }
    else
    {
        /* Apply identity acc epilogue (wgrad spec has no acc_epilogue field). */
        rocke_conv_acc_epilogue_t identity = rocke_conv_acc_epilogue_default();
        rocke_value_t* post_accs[ROCKE_CONV_MAX_ACCS];
        rocke_conv_apply_accumulator_epilogue(
            b, &identity, ctx.final_accs, ctx.num_final_accs, post_accs);
        for(int i = 0; i < ctx.num_final_accs; ++i)
            ctx.final_accs[i] = post_accs[i];

        /* The dW descriptor is built inside whichever epilogue runs, at the
         * point Python builds it -- the cshuffle path builds it first thing,
         * the direct path after the warp offsets. Building it out here would
         * emit its stride constant for both and in the wrong place. */
        WgradDwAddrCtx dw_addr_ctx;
        dw_addr_ctx.dW_desc = NULL;
        dw_addr_ctx.group = NULL;
        dw_addr_ctx.c_kpg = NULL;

        if(spec->epilogue && strcmp(spec->epilogue, "cshuffle") == 0)
        {
            dw_addr_ctx.dW_desc = ctx.is_pointwise ? NULL : wgrad_build_dw_descriptor(b, &ctx);
            /* _emit_wgrad_cshuffle_epilogue: CShuffleEpilogue.from_grid(...).store(...)
             * with max_store_vec = spec.vector_size_c when set, else
             * default_vector_sizes(C, K, dtype_d, split_k=1)[2]: the same width
             * as the split-K atomic epilogue (wgrad_atomic_store_vec). */
            const char* dtype_d = spec->dtype_d ? spec->dtype_d : "fp16";
            const int vec_c = wgrad_atomic_store_vec(spec);
            rocke_cshuffle_epilogue_t cepi
                = ctx.is_wmma ? rocke_cshuffle_epilogue_from_grid_op(ctx.op, &ctx.grid, vec_c)
                              : rocke_cshuffle_epilogue_from_grid(ctx.atom, &ctx.grid, vec_c);
            cepi.out_dtype = dtype_d;
            if(ctx.is_pointwise)
            {
                rocke_value_t* c_wgN = rocke_b_const_i32(b, wg_N);
                rocke_cshuffle_epilogue_store(b,
                                              &cepi,
                                              post_accs,
                                              ctx.num_final_accs,
                                              wgrad_dw_addr_pointwise,
                                              (void*)c_wgN,
                                              ctx.d_rsrc,
                                              ctx.p_wg_M,
                                              ctx.p_wg_N);
            }
            else
            {
                rocke_cshuffle_epilogue_store(b,
                                              &cepi,
                                              post_accs,
                                              ctx.num_final_accs,
                                              wgrad_dw_addr,
                                              &dw_addr_ctx,
                                              ctx.d_rsrc,
                                              ctx.p_wg_M,
                                              ctx.p_wg_N);
            }
        }
        else
        {
            /* Use wgrad-specific direct epilogue. Mirrors Python
             * _emit_wgrad_direct_epilogue for MFMA,
             * _emit_wgrad_direct_epilogue_wmma for WMMA. */
            /* Pointwise uses flat arithmetic and never touches dW_desc, so
             * building one would emit a stride constant Python does not. */
            wgrad_emit_direct_epilogue(b, &ctx, spec, ctx.d_rsrc, wg_M, wg_N);
        }
    }

    if(!rocke_ir_builder_ok(b))
        return NULL;

    return b->kernel;
}

// ---------------------------------------------------------------------------
// rocke_build_implicit_gemm_conv_wgrad_new
// ---------------------------------------------------------------------------

rocke_kernel_def_t* rocke_build_implicit_gemm_conv_wgrad_new(
    rocke_ir_builder_t* b, const rocke_implicit_gemm_conv_wgrad_spec_t* spec, const char* arch)
{
    return ckc::guard_builder(b, [&]() -> rocke_kernel_def_t* {
        if(b == NULL || spec == NULL)
            return NULL;
        char name[256];
        if(rocke_wgrad_conv_spec_kernel_name(spec, name, sizeof(name)) != ROCKE_OK)
            return NULL;
        if(rocke_ir_builder_init(b, name) != ROCKE_OK)
            return NULL;
        return rocke_build_implicit_gemm_conv_wgrad(b, spec, arch);
    });
}

// ---------------------------------------------------------------------------
// rocke_conv_implicit_gemm_wgrad_lower_to_llvm
// ---------------------------------------------------------------------------

rocke_status_t
    rocke_conv_implicit_gemm_wgrad_lower_to_llvm(const rocke_implicit_gemm_conv_wgrad_spec_t* spec,
                                                 const char* arch,
                                                 rocke_llvm_flavor_t flavor,
                                                 char** out_ll,
                                                 char* err,
                                                 size_t err_cap)
{
    auto set_err = [&](const char* msg) {
        if(err && err_cap && msg)
        {
            size_t n = strlen(msg);
            if(n >= err_cap)
                n = err_cap - 1;
            memcpy(err, msg, n);
            err[n] = '\0';
        }
    };

    if(out_ll)
        *out_ll = NULL;
    if(spec == NULL || out_ll == NULL)
    {
        set_err("lower_to_llvm: null spec/out");
        return ROCKE_ERR_VALUE;
    }
    if(arch == NULL)
        arch = "gfx950";

    rocke_ir_builder_t b;
    rocke_kernel_def_t* kernel = rocke_build_implicit_gemm_conv_wgrad_new(&b, spec, arch);
    if(kernel == NULL)
    {
        /* Capture status BEFORE free — free memsets the struct to zero. */
        rocke_status_t st = rocke_ir_builder_status(&b);
        const char* m = rocke_ir_builder_error(&b);
        set_err((m && m[0]) ? m : "build_implicit_gemm_conv_wgrad failed");
        rocke_ir_builder_free(&b);
        return (st == ROCKE_OK) ? ROCKE_ERR_VALUE : st;
    }

    rocke_status_t st = rocke_lower_kernel_to_llvm_ex(kernel, flavor, arch, out_ll, err, err_cap);
    rocke_ir_builder_free(&b);
    return st;
}
