// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
/*
 * Host-only test of the C++ mirrors of the gfx950 native-NCHW families: the
 * dense forward / dgrad / wgrad (rocke/instance_conv_direct_nchw_{fwd,dgrad,
 * wgrad}.h), the depthwise family (rocke/instance_conv_direct_nchw_dw.h) and
 * the patch family (rocke/instance_conv_direct_nchw_patch.h).
 *
 * The byte-identity gate compares only the kernels both engines build (its
 * parity pairs, library/tests/parity/conv_direct_nchw_*_emit.{py,c}, also
 * hold both engines to refusing the same configs), and these families have no
 * pybind binding, so the C++ validators' verdicts and refusal texts are pinned
 * here to those of Python's is_valid_direct_nchw_*_spec: the coverage knobs
 * (w_tail, c_tail, c_mask, grouped, row_bands), dilation and the wide-halo
 * limits, the column padding of the wgrad, and the depthwise and patch
 * validators. The public spec structs also get layout canaries (callers
 * allocate them from their own copy of the header).
 */
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include <stddef.h>

#include "rocke/abi.h"
#include "rocke/helper_rocke.helpers.epilogues.h"
#include "rocke/instance_conv_direct_nchw_dgrad.h"
#include "rocke/instance_conv_direct_nchw_dw.h"
#include "rocke/instance_conv_direct_nchw_fwd.h"
#include "rocke/instance_conv_direct_nchw_patch.h"
#include "rocke/instance_conv_direct_nchw_wgrad.h"
#include "rocke/instance_conv_implicit_gemm.h"
#include "rocke/instance_conv_implicit_gemm_dgrad.h"
#include "rocke/instance_conv_nchw_phase.h"
#include "rocke/instance_conv_nchw_stem_wgrad.h"

#define ERR_CAP 1024

/* Layout canaries (64-bit): growing one of these public structs must move
 * ROCKE_ABI_VERSION in rocke/abi.h and BINARY_ABI in
 * platform/python/rocke/portable_ir/src/abi.py; then update the pin. The fwd
 * spec's pin lives in conv_direct_dw_dgrad_host.cpp. */
#if INTPTR_MAX == INT64_MAX
static_assert(sizeof(rocke_direct_nchw_dgrad_spec_t) == 136 && ROCKE_ABI_VERSION >= 40,
              "rocke_direct_nchw_dgrad_spec_t changed size: bump ROCKE_ABI_VERSION");
static_assert(sizeof(rocke_direct_nchw_wgrad_spec_t) == 176 && ROCKE_ABI_VERSION >= 37,
              "rocke_direct_nchw_wgrad_spec_t changed size: bump ROCKE_ABI_VERSION");
static_assert(sizeof(rocke_direct_nchw_dw_fwd_spec_t) == 104
                  && sizeof(rocke_direct_nchw_dw_dgrad_spec_t) == 104
                  && sizeof(rocke_direct_nchw_dw_wgrad_spec_t) == 104 && ROCKE_ABI_VERSION >= 22,
              "a native-NCHW depthwise spec changed size: bump ROCKE_ABI_VERSION");
static_assert(sizeof(rocke_direct_nchw_patch_spec_t) == 104 && ROCKE_ABI_VERSION >= 22,
              "rocke_direct_nchw_patch_spec_t changed size: bump ROCKE_ABI_VERSION");
static_assert(sizeof(rocke_nchw_subsample_spec_t) == 16 && sizeof(rocke_nchw_scatter_spec_t) == 16
                  && ROCKE_ABI_VERSION >= 37,
              "a native-NCHW phase helper spec changed size: bump ROCKE_ABI_VERSION");
static_assert(sizeof(rocke_nchw_stem_phase_split_spec_t) == 24
                  && sizeof(rocke_nchw_stem_gather_spec_t) == 24 && ROCKE_ABI_VERSION >= 37,
              "a native-NCHW stem helper spec changed size: bump ROCKE_ABI_VERSION");
/* v35 appended w_kcyx / dot2 / mfma into tail padding, which sizeof cannot see. */
static_assert(offsetof(rocke_direct_nchw_fwd_spec_t, w_kcyx) == 178
                  && offsetof(rocke_direct_nchw_dgrad_spec_t, w_kcyx) == 121
                  && ROCKE_ABI_VERSION >= 35,
              "a native-NCHW spec moved w_kcyx: bump ROCKE_ABI_VERSION");
/* v40 appended tap_gemm / tg_ng / tg_kchunks after w_kcyx. */
static_assert(offsetof(rocke_direct_nchw_dgrad_spec_t, tap_gemm) == 124
                  && offsetof(rocke_direct_nchw_dgrad_spec_t, tg_ng) == 128
                  && offsetof(rocke_direct_nchw_dgrad_spec_t, tg_kchunks) == 132
                  && ROCKE_ABI_VERSION >= 40,
              "rocke_direct_nchw_dgrad_spec_t moved its tap-GEMM fields: bump ROCKE_ABI_VERSION");
/* v39 appended out_nchw to the implicit-GEMM fwd / dgrad specs (the NCHW
 * output of the direct-NCHW recipes' implicit-GEMM twins) and m_major_vec /
 * m_major_x to the cshuffle epilogue that stores it. */
static_assert(sizeof(rocke_implicit_gemm_conv_spec_t) == 352
                  && offsetof(rocke_implicit_gemm_conv_spec_t, out_nchw) == 332
                  && sizeof(rocke_dgrad_conv_spec_t) == 344
                  && offsetof(rocke_dgrad_conv_spec_t, out_nchw) == 340 && ROCKE_ABI_VERSION >= 39,
              "an implicit-GEMM conv spec moved or resized out_nchw: bump ROCKE_ABI_VERSION");
/* v42 appended the RDNA4 forward knobs to the fwd spec after out_nchw. */
static_assert(offsetof(rocke_implicit_gemm_conv_spec_t, uniform_k_decode) == 336
                  && offsetof(rocke_implicit_gemm_conv_spec_t, regt_prefetch) == 340
                  && offsetof(rocke_implicit_gemm_conv_spec_t, lds_swizzle) == 344
                  && offsetof(rocke_implicit_gemm_conv_spec_t, group_fast_raster) == 345
                  && ROCKE_ABI_VERSION >= 42,
              "the fwd implicit-GEMM spec moved its RDNA4 knobs: bump ROCKE_ABI_VERSION");
static_assert(sizeof(rocke_cshuffle_epilogue_t) == 168
                  && offsetof(rocke_cshuffle_epilogue_t, m_major_vec) == 160
                  && offsetof(rocke_cshuffle_epilogue_t, m_major_x) == 164
                  && ROCKE_ABI_VERSION >= 39,
              "rocke_cshuffle_epilogue_t moved its m_major fields: bump ROCKE_ABI_VERSION");
static_assert(offsetof(rocke_direct_nchw_dw_fwd_spec_t, dot2) == 100
                  && offsetof(rocke_direct_nchw_dw_fwd_spec_t, mfma) == 101
                  && offsetof(rocke_direct_nchw_dw_dgrad_spec_t, dot2) == 100
                  && offsetof(rocke_direct_nchw_dw_dgrad_spec_t, mfma) == 101
                  && ROCKE_ABI_VERSION >= 35,
              "a native-NCHW depthwise spec moved dot2 / mfma: bump ROCKE_ABI_VERSION");
#endif

static int g_failures = 0;

static void set_problem(rocke_direct_conv_problem_t* p,
                        int N,
                        int H,
                        int W,
                        int groups,
                        int cpg,
                        int kpg,
                        int KH,
                        int KW,
                        int PAD,
                        int stride)
{
    p->N = N;
    p->H = H;
    p->W = W;
    p->groups = groups;
    p->cpg = cpg;
    p->kpg = kpg;
    p->KH = KH;
    p->KW = KW;
    p->PAD = PAD;
    p->stride = stride;
}

/* `expected` NULL: the spec must be accepted; else refused with exactly that
 * reason. */
static void check_reason(const char* what, bool ok, const char* why, const char* expected)
{
    if(expected == NULL)
    {
        if(!ok)
        {
            fprintf(stderr, "FAIL %s: refused: %s\n", what, why);
            ++g_failures;
        }
        return;
    }
    if(ok)
    {
        fprintf(stderr, "FAIL %s: accepted, want refusal '%s'\n", what, expected);
        ++g_failures;
    }
    else if(strcmp(why, expected) != 0)
    {
        fprintf(stderr, "FAIL %s: reason '%s', want '%s'\n", what, why, expected);
        ++g_failures;
    }
}

/* One case per validator rule of the coverage knobs (and a spec each that
 * passes), the reasons as Python's is_valid_direct_nchw_*_spec gives them. */
static void test_validators(void)
{
    char why[ERR_CAP];
    { /* fwd: W=15, w_tail=True */
        rocke_direct_nchw_fwd_spec_t s = rocke_direct_nchw_fwd_spec_default();
        set_problem(&s.problem, 1, 16, 15, 1, 64, 64, 3, 3, 1, 1);
        s.w_tail = true;
        check_reason(
            "fwd", rocke_direct_nchw_fwd_is_valid_spec(&s, "gfx950", why, sizeof why), why, NULL);
    }
    { /* fwd: w_tail=True */
        rocke_direct_nchw_fwd_spec_t s = rocke_direct_nchw_fwd_spec_default();
        set_problem(&s.problem, 1, 16, 16, 1, 64, 64, 3, 3, 1, 1);
        s.w_tail = true;
        check_reason("fwd",
                     rocke_direct_nchw_fwd_is_valid_spec(&s, "gfx950", why, sizeof why),
                     why,
                     "w_tail binaries serve W % 8 != 0 only (W 16)");
    }
    { /* fwd: W=15, w_tail=True, persist=1 */
        rocke_direct_nchw_fwd_spec_t s = rocke_direct_nchw_fwd_spec_default();
        set_problem(&s.problem, 1, 16, 15, 1, 64, 64, 3, 3, 1, 1);
        s.w_tail = true;
        s.persist = 1;
        check_reason(
            "fwd", rocke_direct_nchw_fwd_is_valid_spec(&s, "gfx950", why, sizeof why), why, NULL);
    }
    { /* fwd: cpg=40, c_tail=True */
        rocke_direct_nchw_fwd_spec_t s = rocke_direct_nchw_fwd_spec_default();
        set_problem(&s.problem, 1, 16, 16, 1, 40, 64, 3, 3, 1, 1);
        s.c_tail = true;
        check_reason(
            "fwd", rocke_direct_nchw_fwd_is_valid_spec(&s, "gfx950", why, sizeof why), why, NULL);
    }
    { /* fwd: c_tail=True */
        rocke_direct_nchw_fwd_spec_t s = rocke_direct_nchw_fwd_spec_default();
        set_problem(&s.problem, 1, 16, 16, 1, 64, 64, 3, 3, 1, 1);
        s.c_tail = true;
        check_reason("fwd",
                     rocke_direct_nchw_fwd_is_valid_spec(&s, "gfx950", why, sizeof why),
                     why,
                     "c_tail binaries serve C % ck != 0 only (C 64, ck 32)");
    }
    { /* fwd: cpg=36, c_tail=True */
        rocke_direct_nchw_fwd_spec_t s = rocke_direct_nchw_fwd_spec_default();
        set_problem(&s.problem, 1, 16, 16, 1, 36, 64, 3, 3, 1, 1);
        s.c_tail = true;
        check_reason("fwd",
                     rocke_direct_nchw_fwd_is_valid_spec(&s, "gfx950", why, sizeof why),
                     why,
                     "c_tail: C 36 must be a multiple of 8");
    }
    { /* fwd: cpg=3, atom=32x32x8, ck=8, lds_pad=0, c_mask=True */
        rocke_direct_nchw_fwd_spec_t s = rocke_direct_nchw_fwd_spec_default();
        set_problem(&s.problem, 1, 16, 16, 1, 3, 64, 3, 3, 1, 1);
        s.atom = "32x32x8";
        s.ck = 8;
        s.lds_pad = 0;
        s.c_mask = true;
        check_reason(
            "fwd", rocke_direct_nchw_fwd_is_valid_spec(&s, "gfx950", why, sizeof why), why, NULL);
    }
    { /* fwd: atom=32x32x8, ck=8, c_mask=True */
        rocke_direct_nchw_fwd_spec_t s = rocke_direct_nchw_fwd_spec_default();
        set_problem(&s.problem, 1, 16, 16, 1, 64, 64, 3, 3, 1, 1);
        s.atom = "32x32x8";
        s.ck = 8;
        s.c_mask = true;
        check_reason("fwd",
                     rocke_direct_nchw_fwd_is_valid_spec(&s, "gfx950", why, sizeof why),
                     why,
                     "c_mask binaries serve C % 8 != 0 only (C 64)");
    }
    { /* fwd: cpg=3, atom=32x32x8, ck=8, c_mask=True, c_tail=True */
        rocke_direct_nchw_fwd_spec_t s = rocke_direct_nchw_fwd_spec_default();
        set_problem(&s.problem, 1, 16, 16, 1, 3, 64, 3, 3, 1, 1);
        s.atom = "32x32x8";
        s.ck = 8;
        s.c_mask = true;
        s.c_tail = true;
        check_reason("fwd",
                     rocke_direct_nchw_fwd_is_valid_spec(&s, "gfx950", why, sizeof why),
                     why,
                     "c_mask and c_tail are exclusive");
    }
    { /* fwd: groups=2, cpg=32, kpg=32, tile_k=32, waves_m=1, waves_n=4, atom=16x16x32, grouped=True */
        rocke_direct_nchw_fwd_spec_t s = rocke_direct_nchw_fwd_spec_default();
        set_problem(&s.problem, 1, 16, 16, 2, 32, 32, 3, 3, 1, 1);
        s.tile_k = 32;
        s.waves_m = 1;
        s.waves_n = 4;
        s.atom = "16x16x32";
        s.grouped = true;
        check_reason(
            "fwd", rocke_direct_nchw_fwd_is_valid_spec(&s, "gfx950", why, sizeof why), why, NULL);
    }
    { /* fwd: grouped=True */
        rocke_direct_nchw_fwd_spec_t s = rocke_direct_nchw_fwd_spec_default();
        set_problem(&s.problem, 1, 16, 16, 1, 64, 64, 3, 3, 1, 1);
        s.grouped = true;
        check_reason("fwd",
                     rocke_direct_nchw_fwd_is_valid_spec(&s, "gfx950", why, sizeof why),
                     why,
                     "grouped binaries serve groups > 1 only");
    }
    { /* fwd: groups=64, cpg=1, kpg=1, grouped=True */
        rocke_direct_nchw_fwd_spec_t s = rocke_direct_nchw_fwd_spec_default();
        set_problem(&s.problem, 1, 16, 16, 64, 1, 1, 3, 3, 1, 1);
        s.grouped = true;
        check_reason("fwd",
                     rocke_direct_nchw_fwd_is_valid_spec(&s, "gfx950", why, sizeof why),
                     why,
                     "grouped: depthwise (1 channel per group) not served");
    }
    { /* fwd: groups=2, cpg=64, kpg=64, grouped=True, split_c=2 */
        rocke_direct_nchw_fwd_spec_t s = rocke_direct_nchw_fwd_spec_default();
        set_problem(&s.problem, 1, 16, 16, 2, 64, 64, 3, 3, 1, 1);
        s.grouped = true;
        s.split_c = 2;
        check_reason(
            "fwd", rocke_direct_nchw_fwd_is_valid_spec(&s, "gfx950", why, sizeof why), why, NULL);
    }
    { /* fwd: groups=2, cpg=64, kpg=64, grouped=True, persist=1 */
        rocke_direct_nchw_fwd_spec_t s = rocke_direct_nchw_fwd_spec_default();
        set_problem(&s.problem, 1, 16, 16, 2, 64, 64, 3, 3, 1, 1);
        s.grouped = true;
        s.persist = 1;
        check_reason("fwd",
                     rocke_direct_nchw_fwd_is_valid_spec(&s, "gfx950", why, sizeof why),
                     why,
                     "grouped: persist not supported");
    }
    { /* fwd: dil_h=2, dil_w=2, PAD=2 */
        rocke_direct_nchw_fwd_spec_t s = rocke_direct_nchw_fwd_spec_default();
        set_problem(&s.problem, 1, 16, 16, 1, 64, 64, 3, 3, 2, 1);
        s.problem.dil_h = 2;
        s.problem.dil_w = 2;
        check_reason(
            "fwd", rocke_direct_nchw_fwd_is_valid_spec(&s, "gfx950", why, sizeof why), why, NULL);
    }
    { /* fwd: dil_h=2, dil_w=2, PAD=2, stride=2 */
        rocke_direct_nchw_fwd_spec_t s = rocke_direct_nchw_fwd_spec_default();
        set_problem(&s.problem, 1, 16, 16, 1, 64, 64, 3, 3, 2, 2);
        s.problem.dil_h = 2;
        s.problem.dil_w = 2;
        check_reason("fwd",
                     rocke_direct_nchw_fwd_is_valid_spec(&s, "gfx950", why, sizeof why),
                     why,
                     "a dilated filter takes stride 1 only");
    }
    { /* fwd: dil_h=12, dil_w=12, PAD=12, H=64, W=64 */
        rocke_direct_nchw_fwd_spec_t s = rocke_direct_nchw_fwd_spec_default();
        set_problem(&s.problem, 1, 64, 64, 1, 64, 64, 3, 3, 12, 1);
        s.problem.dil_h = 12;
        s.problem.dil_w = 12;
        check_reason("fwd",
                     rocke_direct_nchw_fwd_is_valid_spec(&s, "gfx950", why, sizeof why),
                     why,
                     "a halo wider than 8 columns needs whole_halo");
    }
    { /* fwd: dil_h=12, dil_w=12, PAD=12, H=64, W=64, whole_halo=True, row_bands=True, tile_i=2, waves_n=2 */
        rocke_direct_nchw_fwd_spec_t s = rocke_direct_nchw_fwd_spec_default();
        set_problem(&s.problem, 1, 64, 64, 1, 64, 64, 3, 3, 12, 1);
        s.problem.dil_h = 12;
        s.problem.dil_w = 12;
        s.whole_halo = true;
        s.row_bands = true;
        s.tile_i = 2;
        s.waves_n = 2;
        check_reason(
            "fwd", rocke_direct_nchw_fwd_is_valid_spec(&s, "gfx950", why, sizeof why), why, NULL);
    }
    { /* fwd: row_bands=True */
        rocke_direct_nchw_fwd_spec_t s = rocke_direct_nchw_fwd_spec_default();
        set_problem(&s.problem, 1, 16, 16, 1, 64, 64, 3, 3, 1, 1);
        s.row_bands = true;
        check_reason("fwd",
                     rocke_direct_nchw_fwd_is_valid_spec(&s, "gfx950", why, sizeof why),
                     why,
                     "row_bands: a dilated filter (dil_h > 1, KH > 1), stride 1");
    }
    { /* fwd: w_flip, stride=2 */
        rocke_direct_nchw_fwd_spec_t s = rocke_direct_nchw_fwd_spec_default();
        set_problem(&s.problem, 1, 16, 16, 1, 64, 64, 3, 3, 1, 2);
        s.w_flip = true;
        check_reason("fwd",
                     rocke_direct_nchw_fwd_is_valid_spec(&s, "gfx950", why, sizeof why),
                     why,
                     "w_flip (dgrad via the forward): stride 1, no dilation, no small-K, "
                     "padding within the filter (KH-1-PAD, KW-1-PAD_W >= 0)");
    }
    { /* fwd: w_flip, dil_h=2, dil_w=2, PAD=2 */
        rocke_direct_nchw_fwd_spec_t s = rocke_direct_nchw_fwd_spec_default();
        set_problem(&s.problem, 1, 16, 16, 1, 64, 64, 3, 3, 2, 1);
        s.problem.dil_h = 2;
        s.problem.dil_w = 2;
        s.w_flip = true;
        check_reason("fwd",
                     rocke_direct_nchw_fwd_is_valid_spec(&s, "gfx950", why, sizeof why),
                     why,
                     "w_flip (dgrad via the forward): stride 1, no dilation, no small-K, "
                     "padding within the filter (KH-1-PAD, KW-1-PAD_W >= 0)");
    }
    { /* fwd: w_flip, smallk */
        rocke_direct_nchw_fwd_spec_t s = rocke_direct_nchw_fwd_spec_default();
        set_problem(&s.problem, 1, 16, 16, 1, 64, 64, 3, 3, 1, 1);
        s.w_flip = true;
        s.smallk = true;
        check_reason("fwd",
                     rocke_direct_nchw_fwd_is_valid_spec(&s, "gfx950", why, sizeof why),
                     why,
                     "w_flip (dgrad via the forward): stride 1, no dilation, no small-K, "
                     "padding within the filter (KH-1-PAD, KW-1-PAD_W >= 0)");
    }
    { /* fwd: w_flip, PAD=-1 */
        rocke_direct_nchw_fwd_spec_t s = rocke_direct_nchw_fwd_spec_default();
        set_problem(&s.problem, 1, 16, 16, 1, 64, 64, 3, 3, -1, 1);
        s.w_flip = true;
        check_reason("fwd",
                     rocke_direct_nchw_fwd_is_valid_spec(&s, "gfx950", why, sizeof why),
                     why,
                     "w_flip (dgrad via the forward): stride 1, no dilation, no small-K, "
                     "padding within the filter (KH-1-PAD, KW-1-PAD_W >= 0)");
    }
    { /* fwd: w_flip, pad_w=-2 */
        rocke_direct_nchw_fwd_spec_t s = rocke_direct_nchw_fwd_spec_default();
        set_problem(&s.problem, 1, 16, 16, 1, 64, 64, 3, 3, 1, 1);
        s.problem.pad_w = -2;
        s.w_flip = true;
        check_reason("fwd",
                     rocke_direct_nchw_fwd_is_valid_spec(&s, "gfx950", why, sizeof why),
                     why,
                     "w_flip (dgrad via the forward): stride 1, no dilation, no small-K, "
                     "padding within the filter (KH-1-PAD, KW-1-PAD_W >= 0)");
    }
    { /* fwd: w_kcyx, smallk */
        rocke_direct_nchw_fwd_spec_t s = rocke_direct_nchw_fwd_spec_default();
        set_problem(&s.problem, 1, 16, 16, 1, 64, 64, 3, 3, 1, 1);
        s.w_kcyx = true;
        s.smallk = true;
        check_reason("fwd",
                     rocke_direct_nchw_fwd_is_valid_spec(&s, "gfx950", why, sizeof why),
                     why,
                     "w_kcyx: no smallk");
    }
    { /* fwd: w_kcyx, c_mask, w_flip */
        rocke_direct_nchw_fwd_spec_t s = rocke_direct_nchw_fwd_spec_default();
        set_problem(&s.problem, 1, 16, 16, 1, 64, 64, 3, 3, 1, 1);
        s.w_kcyx = true;
        s.c_mask = true;
        s.w_flip = true;
        check_reason("fwd",
                     rocke_direct_nchw_fwd_is_valid_spec(&s, "gfx950", why, sizeof why),
                     why,
                     "w_kcyx with c_mask: no w_flip");
    }
    { /* fwd: w_kcyx, w_flip, persist=1 */
        rocke_direct_nchw_fwd_spec_t s = rocke_direct_nchw_fwd_spec_default();
        set_problem(&s.problem, 1, 16, 16, 1, 64, 64, 3, 3, 1, 1);
        s.w_kcyx = true;
        s.w_flip = true;
        s.persist = 1;
        check_reason("fwd",
                     rocke_direct_nchw_fwd_is_valid_spec(&s, "gfx950", why, sizeof why),
                     why,
                     "w_kcyx with w_flip: no persist");
    }
    { /* fwd: kpg=1, w_kcyx, w_flip */
        rocke_direct_nchw_fwd_spec_t s = rocke_direct_nchw_fwd_spec_default();
        set_problem(&s.problem, 1, 16, 16, 1, 64, 1, 3, 3, 1, 1);
        s.w_kcyx = true;
        s.w_flip = true;
        check_reason("fwd",
                     rocke_direct_nchw_fwd_is_valid_spec(&s, "gfx950", why, sizeof why),
                     why,
                     "w_kcyx with w_flip: K * KH * KW % 8 (aligned W rows)");
    }
    { /* fwd: w_kcyx, w_flip */
        rocke_direct_nchw_fwd_spec_t s = rocke_direct_nchw_fwd_spec_default();
        set_problem(&s.problem, 1, 16, 16, 1, 64, 64, 3, 3, 1, 1);
        s.w_kcyx = true;
        s.w_flip = true;
        check_reason(
            "fwd", rocke_direct_nchw_fwd_is_valid_spec(&s, "gfx950", why, sizeof why), why, NULL);
    }
    { /* dgrad: W=15, w_tail=True */
        rocke_direct_nchw_dgrad_spec_t s = rocke_direct_nchw_dgrad_spec_default();
        set_problem(&s.problem, 1, 16, 15, 1, 64, 64, 3, 3, 1, 1);
        s.w_tail = true;
        check_reason("dgrad",
                     rocke_direct_nchw_dgrad_is_valid_spec(&s, "gfx950", why, sizeof why),
                     why,
                     NULL);
    }
    { /* dgrad: w_tail=True */
        rocke_direct_nchw_dgrad_spec_t s = rocke_direct_nchw_dgrad_spec_default();
        set_problem(&s.problem, 1, 16, 16, 1, 64, 64, 3, 3, 1, 1);
        s.w_tail = true;
        check_reason("dgrad",
                     rocke_direct_nchw_dgrad_is_valid_spec(&s, "gfx950", why, sizeof why),
                     why,
                     "w_tail binaries serve Wo % 8 != 0 only (Wo 16)");
    }
    { /* dgrad: kpg=40, c_tail=True */
        rocke_direct_nchw_dgrad_spec_t s = rocke_direct_nchw_dgrad_spec_default();
        set_problem(&s.problem, 1, 16, 16, 1, 64, 40, 3, 3, 1, 1);
        s.c_tail = true;
        check_reason("dgrad",
                     rocke_direct_nchw_dgrad_is_valid_spec(&s, "gfx950", why, sizeof why),
                     why,
                     NULL);
    }
    { /* dgrad: kpg=36, c_tail=True */
        rocke_direct_nchw_dgrad_spec_t s = rocke_direct_nchw_dgrad_spec_default();
        set_problem(&s.problem, 1, 16, 16, 1, 64, 36, 3, 3, 1, 1);
        s.c_tail = true;
        check_reason("dgrad",
                     rocke_direct_nchw_dgrad_is_valid_spec(&s, "gfx950", why, sizeof why),
                     why,
                     "c_tail: K 36 must be a multiple of 8");
    }
    { /* dgrad: kpg=3, atom=32x32x8, ck=8, c_mask=True */
        rocke_direct_nchw_dgrad_spec_t s = rocke_direct_nchw_dgrad_spec_default();
        set_problem(&s.problem, 1, 16, 16, 1, 64, 3, 3, 3, 1, 1);
        s.atom = "32x32x8";
        s.ck = 8;
        s.c_mask = true;
        check_reason("dgrad",
                     rocke_direct_nchw_dgrad_is_valid_spec(&s, "gfx950", why, sizeof why),
                     why,
                     NULL);
    }
    { /* dgrad: atom=32x32x8, ck=8, c_mask=True */
        rocke_direct_nchw_dgrad_spec_t s = rocke_direct_nchw_dgrad_spec_default();
        set_problem(&s.problem, 1, 16, 16, 1, 64, 64, 3, 3, 1, 1);
        s.atom = "32x32x8";
        s.ck = 8;
        s.c_mask = true;
        check_reason("dgrad",
                     rocke_direct_nchw_dgrad_is_valid_spec(&s, "gfx950", why, sizeof why),
                     why,
                     "c_mask binaries serve K % 8 != 0 only (K 64)");
    }
    { /* dgrad: groups=2, cpg=32, kpg=32, grouped=True */
        rocke_direct_nchw_dgrad_spec_t s = rocke_direct_nchw_dgrad_spec_default();
        set_problem(&s.problem, 1, 16, 16, 2, 32, 32, 3, 3, 1, 1);
        s.grouped = true;
        check_reason("dgrad",
                     rocke_direct_nchw_dgrad_is_valid_spec(&s, "gfx950", why, sizeof why),
                     why,
                     NULL);
    }
    { /* dgrad: groups=64, cpg=1, kpg=1, grouped=True */
        rocke_direct_nchw_dgrad_spec_t s = rocke_direct_nchw_dgrad_spec_default();
        set_problem(&s.problem, 1, 16, 16, 64, 1, 1, 3, 3, 1, 1);
        s.grouped = true;
        check_reason("dgrad",
                     rocke_direct_nchw_dgrad_is_valid_spec(&s, "gfx950", why, sizeof why),
                     why,
                     "grouped: depthwise (1 channel per group) not served");
    }
    { /* dgrad: dil_h=2, dil_w=2, PAD=2, stride=2 */
        rocke_direct_nchw_dgrad_spec_t s = rocke_direct_nchw_dgrad_spec_default();
        set_problem(&s.problem, 1, 16, 16, 1, 64, 64, 3, 3, 2, 2);
        s.problem.dil_h = 2;
        s.problem.dil_w = 2;
        check_reason("dgrad",
                     rocke_direct_nchw_dgrad_is_valid_spec(&s, "gfx950", why, sizeof why),
                     why,
                     "a dilated filter takes stride 1 only");
    }
    { /* dgrad: dil_h=36, dil_w=36, PAD=0, H=96, W=96 */
        rocke_direct_nchw_dgrad_spec_t s = rocke_direct_nchw_dgrad_spec_default();
        set_problem(&s.problem, 1, 96, 96, 1, 64, 64, 3, 3, 0, 1);
        s.problem.dil_h = 36;
        s.problem.dil_w = 36;
        check_reason("dgrad",
                     rocke_direct_nchw_dgrad_is_valid_spec(&s, "gfx950", why, sizeof why),
                     why,
                     "halo wider than 64 columns");
    }
    { /* dgrad: dil_h=12, dil_w=12, PAD=12, H=64, W=64, row_bands=True, tile_i=2, waves_n=2 */
        rocke_direct_nchw_dgrad_spec_t s = rocke_direct_nchw_dgrad_spec_default();
        set_problem(&s.problem, 1, 64, 64, 1, 64, 64, 3, 3, 12, 1);
        s.problem.dil_h = 12;
        s.problem.dil_w = 12;
        s.row_bands = true;
        s.tile_i = 2;
        s.waves_n = 2;
        check_reason("dgrad",
                     rocke_direct_nchw_dgrad_is_valid_spec(&s, "gfx950", why, sizeof why),
                     why,
                     NULL);
    }
    { /* dgrad: row_bands=True */
        rocke_direct_nchw_dgrad_spec_t s = rocke_direct_nchw_dgrad_spec_default();
        set_problem(&s.problem, 1, 16, 16, 1, 64, 64, 3, 3, 1, 1);
        s.row_bands = true;
        check_reason("dgrad",
                     rocke_direct_nchw_dgrad_is_valid_spec(&s, "gfx950", why, sizeof why),
                     why,
                     "row_bands: a dilated filter (dil_h > 1, KH > 1), stride 1");
    }
    { /* dgrad: w_kcyx, c_mask */
        rocke_direct_nchw_dgrad_spec_t s = rocke_direct_nchw_dgrad_spec_default();
        set_problem(&s.problem, 1, 16, 16, 1, 64, 64, 3, 3, 1, 1);
        s.w_kcyx = true;
        s.c_mask = true;
        check_reason("dgrad",
                     rocke_direct_nchw_dgrad_is_valid_spec(&s, "gfx950", why, sizeof why),
                     why,
                     "w_kcyx: no c_mask / row_bands, C * KH * KW % 8 == 0");
    }
    { /* dgrad: w_kcyx, row_bands, dil_h=12, dil_w=12, PAD=12, tile_i=2, waves_n=2 */
        rocke_direct_nchw_dgrad_spec_t s = rocke_direct_nchw_dgrad_spec_default();
        set_problem(&s.problem, 1, 64, 64, 1, 64, 64, 3, 3, 12, 1);
        s.problem.dil_h = 12;
        s.problem.dil_w = 12;
        s.w_kcyx = true;
        s.row_bands = true;
        s.tile_i = 2;
        s.waves_n = 2;
        check_reason("dgrad",
                     rocke_direct_nchw_dgrad_is_valid_spec(&s, "gfx950", why, sizeof why),
                     why,
                     "w_kcyx: no c_mask / row_bands, C * KH * KW % 8 == 0");
    }
    { /* dgrad: cpg=3, w_kcyx */
        rocke_direct_nchw_dgrad_spec_t s = rocke_direct_nchw_dgrad_spec_default();
        set_problem(&s.problem, 1, 16, 16, 1, 3, 64, 3, 3, 1, 1);
        s.w_kcyx = true;
        check_reason("dgrad",
                     rocke_direct_nchw_dgrad_is_valid_spec(&s, "gfx950", why, sizeof why),
                     why,
                     "w_kcyx: no c_mask / row_bands, C * KH * KW % 8 == 0");
    }
    { /* dgrad: w_kcyx */
        rocke_direct_nchw_dgrad_spec_t s = rocke_direct_nchw_dgrad_spec_default();
        set_problem(&s.problem, 1, 16, 16, 1, 64, 64, 3, 3, 1, 1);
        s.w_kcyx = true;
        check_reason("dgrad",
                     rocke_direct_nchw_dgrad_is_valid_spec(&s, "gfx950", why, sizeof why),
                     why,
                     NULL);
    }
    { /* wgrad: W=15, w_tail=True */
        rocke_direct_nchw_wgrad_spec_t s = rocke_direct_nchw_wgrad_spec_default();
        set_problem(&s.problem, 1, 16, 15, 1, 64, 64, 3, 3, 1, 1);
        s.w_tail = true;
        check_reason("wgrad",
                     rocke_direct_nchw_wgrad_is_valid_spec(&s, "gfx950", why, sizeof why),
                     why,
                     NULL);
    }
    { /* wgrad: w_tail=True */
        rocke_direct_nchw_wgrad_spec_t s = rocke_direct_nchw_wgrad_spec_default();
        set_problem(&s.problem, 1, 16, 16, 1, 64, 64, 3, 3, 1, 1);
        s.w_tail = true;
        check_reason("wgrad",
                     rocke_direct_nchw_wgrad_is_valid_spec(&s, "gfx950", why, sizeof why),
                     why,
                     "w_tail binaries serve W or Wo % 8 != 0 only (W 16, Wo 16)");
    }
    { /* wgrad: cpg=40, kpg=40, c_tail=True */
        rocke_direct_nchw_wgrad_spec_t s = rocke_direct_nchw_wgrad_spec_default();
        set_problem(&s.problem, 1, 16, 16, 1, 40, 40, 3, 3, 1, 1);
        s.c_tail = true;
        check_reason("wgrad",
                     rocke_direct_nchw_wgrad_is_valid_spec(&s, "gfx950", why, sizeof why),
                     why,
                     NULL);
    }
    { /* wgrad: c_tail=True */
        rocke_direct_nchw_wgrad_spec_t s = rocke_direct_nchw_wgrad_spec_default();
        set_problem(&s.problem, 1, 16, 16, 1, 64, 64, 3, 3, 1, 1);
        s.c_tail = true;
        check_reason("wgrad",
                     rocke_direct_nchw_wgrad_is_valid_spec(&s, "gfx950", why, sizeof why),
                     why,
                     "c_tail binaries serve K % tile_m or C % tile_c != 0 only (K 64, C 64)");
    }
    { /* wgrad: cpg=40, kpg=40, c_tail=True, epilogue=direct */
        rocke_direct_nchw_wgrad_spec_t s = rocke_direct_nchw_wgrad_spec_default();
        set_problem(&s.problem, 1, 16, 16, 1, 40, 40, 3, 3, 1, 1);
        s.c_tail = true;
        s.epilogue = "direct";
        check_reason("wgrad",
                     rocke_direct_nchw_wgrad_is_valid_spec(&s, "gfx950", why, sizeof why),
                     why,
                     "c_tail needs the lds epilogue");
    }
    { /* wgrad on gfx942: two 16x16x16 per K=32 step, no transpose read; pp's
       * one-dword DMAs */
        rocke_direct_nchw_wgrad_spec_t s = rocke_direct_nchw_wgrad_spec_default();
        set_problem(&s.problem, 2, 32, 32, 1, 64, 64, 3, 3, 1, 1);
        check_reason("wgrad gfx942",
                     rocke_direct_nchw_wgrad_is_valid_spec(&s, "gfx942", why, sizeof why),
                     why,
                     NULL);
        s.pp = true;
        s.tile_h = 0;
        check_reason("wgrad gfx942 pp",
                     rocke_direct_nchw_wgrad_is_valid_spec(&s, "gfx942", why, sizeof why),
                     why,
                     NULL);
    }
    { /* wgrad stride 2: the default window outgrows gfx942's 64 KiB of LDS */
        rocke_direct_nchw_wgrad_spec_t s = rocke_direct_nchw_wgrad_spec_default();
        set_problem(&s.problem, 2, 32, 32, 1, 64, 64, 3, 3, 1, 2);
        check_reason("wgrad s2",
                     rocke_direct_nchw_wgrad_is_valid_spec(&s, "gfx950", why, sizeof why),
                     why,
                     NULL);
        check_reason("wgrad s2 gfx942",
                     rocke_direct_nchw_wgrad_is_valid_spec(&s, "gfx942", why, sizeof why),
                     why,
                     "LDS 101680 B exceeds 65536 B");
        s.tile_w = 16;
        check_reason("wgrad s2 tile_w 16 gfx942",
                     rocke_direct_nchw_wgrad_is_valid_spec(&s, "gfx942", why, sizeof why),
                     why,
                     NULL);
    }
    { /* wgrad without any MFMA (RDNA): neither atom of K32Mfma */
        rocke_direct_nchw_wgrad_spec_t s = rocke_direct_nchw_wgrad_spec_default();
        set_problem(&s.problem, 2, 32, 32, 1, 64, 64, 3, 3, 1, 1);
        check_reason("wgrad gfx1201",
                     rocke_direct_nchw_wgrad_is_valid_spec(&s, "gfx1201", why, sizeof why),
                     why,
                     "missing mfma_f32_16x16x32_f16 and mfma_f32_16x16x16_f16 on gfx1201");
    }
    { /* wgrad with the MFMAs and wave64 on an arch not validated on device */
        rocke_direct_nchw_wgrad_spec_t s = rocke_direct_nchw_wgrad_spec_default();
        set_problem(&s.problem, 2, 32, 32, 1, 64, 64, 3, 3, 1, 1);
        check_reason("wgrad gfx90a",
                     rocke_direct_nchw_wgrad_is_valid_spec(&s, "gfx90a", why, sizeof why),
                     why,
                     "native NCHW wgrad is validated on gfx950 and gfx942 only (not gfx90a)");
    }
    { /* wgrad: cpg=3, tile_c=16, waves_c=1, epilogue=direct, c_mask=True */
        rocke_direct_nchw_wgrad_spec_t s = rocke_direct_nchw_wgrad_spec_default();
        set_problem(&s.problem, 1, 16, 16, 1, 3, 64, 3, 3, 1, 1);
        s.tile_c = 16;
        s.waves_c = 1;
        s.epilogue = "direct";
        s.c_mask = true;
        check_reason("wgrad",
                     rocke_direct_nchw_wgrad_is_valid_spec(&s, "gfx950", why, sizeof why),
                     why,
                     NULL);
    }
    { /* wgrad: c_mask=True */
        rocke_direct_nchw_wgrad_spec_t s = rocke_direct_nchw_wgrad_spec_default();
        set_problem(&s.problem, 1, 16, 16, 1, 64, 64, 3, 3, 1, 1);
        s.c_mask = true;
        check_reason("wgrad",
                     rocke_direct_nchw_wgrad_is_valid_spec(&s, "gfx950", why, sizeof why),
                     why,
                     "c_mask binaries serve C or K % 8 != 0 only (K 64, C 64)");
    }
    { /* wgrad: cpg=3, tile_c=16, waves_c=1, c_mask=True, atomic=False */
        rocke_direct_nchw_wgrad_spec_t s = rocke_direct_nchw_wgrad_spec_default();
        set_problem(&s.problem, 1, 16, 16, 1, 3, 64, 3, 3, 1, 1);
        s.tile_c = 16;
        s.waves_c = 1;
        s.c_mask = true;
        s.atomic = false;
        check_reason("wgrad",
                     rocke_direct_nchw_wgrad_is_valid_spec(&s, "gfx950", why, sizeof why),
                     why,
                     "c_mask needs the atomic epilogue");
    }
    { /* wgrad: groups=2, cpg=32, kpg=32, tile_m=32, tile_c=32, waves_m=1, waves_c=1, grouped=True */
        rocke_direct_nchw_wgrad_spec_t s = rocke_direct_nchw_wgrad_spec_default();
        set_problem(&s.problem, 1, 16, 16, 2, 32, 32, 3, 3, 1, 1);
        s.tile_m = 32;
        s.tile_c = 32;
        s.waves_m = 1;
        s.waves_c = 1;
        s.grouped = true;
        check_reason("wgrad",
                     rocke_direct_nchw_wgrad_is_valid_spec(&s, "gfx950", why, sizeof why),
                     why,
                     NULL);
    }
    { /* wgrad: grouped=True */
        rocke_direct_nchw_wgrad_spec_t s = rocke_direct_nchw_wgrad_spec_default();
        set_problem(&s.problem, 1, 16, 16, 1, 64, 64, 3, 3, 1, 1);
        s.grouped = true;
        check_reason("wgrad",
                     rocke_direct_nchw_wgrad_is_valid_spec(&s, "gfx950", why, sizeof why),
                     why,
                     "grouped binaries serve groups > 1 only");
    }
    { /* wgrad: KH=1, KW=7, PAD=0, pad_w=3 */
        rocke_direct_nchw_wgrad_spec_t s = rocke_direct_nchw_wgrad_spec_default();
        set_problem(&s.problem, 1, 16, 16, 1, 64, 64, 1, 7, 0, 1);
        s.problem.pad_w = 3;
        check_reason("wgrad",
                     rocke_direct_nchw_wgrad_is_valid_spec(&s, "gfx950", why, sizeof why),
                     why,
                     NULL);
    }
    { /* wgrad: dil_h=70, dil_w=70, PAD=70, H=256, W=256 */
        rocke_direct_nchw_wgrad_spec_t s = rocke_direct_nchw_wgrad_spec_default();
        set_problem(&s.problem, 1, 256, 256, 1, 64, 64, 3, 3, 70, 1);
        s.problem.dil_h = 70;
        s.problem.dil_w = 70;
        check_reason("wgrad",
                     rocke_direct_nchw_wgrad_is_valid_spec(&s, "gfx950", why, sizeof why),
                     why,
                     "halo wider than 64 columns");
    }
    { /* wgrad: cpg=36, c_tail=True */
        rocke_direct_nchw_wgrad_spec_t s = rocke_direct_nchw_wgrad_spec_default();
        set_problem(&s.problem, 1, 16, 16, 1, 36, 64, 3, 3, 1, 1);
        s.c_tail = true;
        check_reason("wgrad",
                     rocke_direct_nchw_wgrad_is_valid_spec(&s, "gfx950", why, sizeof why),
                     why,
                     "c_tail: C and K must be multiples of 8");
    }
    { /* dw_fwd: groups=64, cpg=1, kpg=1 */
        rocke_direct_nchw_dw_fwd_spec_t s = rocke_direct_nchw_dw_fwd_spec_default();
        set_problem(&s.problem, 1, 16, 16, 64, 1, 1, 3, 3, 1, 1);
        check_reason("dw_fwd",
                     rocke_direct_nchw_dw_fwd_is_valid_spec(&s, "gfx950", why, sizeof why),
                     why,
                     NULL);
    }
    { /* dw_fwd: groups=1, cpg=64, kpg=64 */
        rocke_direct_nchw_dw_fwd_spec_t s = rocke_direct_nchw_dw_fwd_spec_default();
        set_problem(&s.problem, 1, 16, 16, 1, 64, 64, 3, 3, 1, 1);
        check_reason("dw_fwd",
                     rocke_direct_nchw_dw_fwd_is_valid_spec(&s, "gfx950", why, sizeof why),
                     why,
                     "depthwise (1 input and 1 output channel per group) only (cpg 64, kpg 64)");
    }
    { /* dw_fwd: mfma */
        rocke_direct_nchw_dw_fwd_spec_t s = rocke_direct_nchw_dw_fwd_spec_default();
        set_problem(&s.problem, 1, 56, 56, 8, 1, 1, 3, 3, 1, 1);
        s.tile_h = 32;
        s.tile_w = 64;
        s.rows = 1;
        s.vec = 4;
        s.planes = 4;
        s.mfma = true;
        check_reason("dw_fwd",
                     rocke_direct_nchw_dw_fwd_is_valid_spec(&s, "gfx950", why, sizeof why),
                     why,
                     NULL);
    }
    { /* dw_fwd: mfma, wave_size=32 */
        rocke_direct_nchw_dw_fwd_spec_t s = rocke_direct_nchw_dw_fwd_spec_default();
        set_problem(&s.problem, 1, 56, 56, 8, 1, 1, 3, 3, 1, 1);
        s.tile_h = 32;
        s.tile_w = 64;
        s.rows = 1;
        s.vec = 4;
        s.planes = 4;
        s.mfma = true;
        s.wave_size = 32;
        check_reason("dw_fwd",
                     rocke_direct_nchw_dw_fwd_is_valid_spec(&s, "gfx950", why, sizeof why),
                     why,
                     "mfma: the 16x16x32 lane mapping assumes wave64");
    }
    { /* dw_fwd: mfma, stride=2 */
        rocke_direct_nchw_dw_fwd_spec_t s = rocke_direct_nchw_dw_fwd_spec_default();
        set_problem(&s.problem, 1, 56, 56, 8, 1, 1, 3, 3, 1, 1);
        s.tile_h = 32;
        s.tile_w = 64;
        s.rows = 1;
        s.vec = 4;
        s.planes = 4;
        s.mfma = true;
        s.problem.stride = 2;
        check_reason("dw_fwd",
                     rocke_direct_nchw_dw_fwd_is_valid_spec(&s, "gfx950", why, sizeof why),
                     why,
                     "mfma: stride 1 only");
    }
    { /* dw_fwd: mfma, vec=8 */
        rocke_direct_nchw_dw_fwd_spec_t s = rocke_direct_nchw_dw_fwd_spec_default();
        set_problem(&s.problem, 1, 56, 56, 8, 1, 1, 3, 3, 1, 1);
        s.tile_h = 32;
        s.tile_w = 64;
        s.rows = 1;
        s.vec = 4;
        s.planes = 4;
        s.mfma = true;
        s.vec = 8;
        check_reason("dw_fwd",
                     rocke_direct_nchw_dw_fwd_is_valid_spec(&s, "gfx950", why, sizeof why),
                     why,
                     "mfma: vec must be 4 (the 4 output columns of a lane)");
    }
    { /* dw_fwd: mfma, tile_w=40 */
        rocke_direct_nchw_dw_fwd_spec_t s = rocke_direct_nchw_dw_fwd_spec_default();
        set_problem(&s.problem, 1, 56, 56, 8, 1, 1, 3, 3, 1, 1);
        s.tile_h = 32;
        s.tile_w = 64;
        s.rows = 1;
        s.vec = 4;
        s.planes = 4;
        s.mfma = true;
        s.tile_w = 40;
        check_reason("dw_fwd",
                     rocke_direct_nchw_dw_fwd_is_valid_spec(&s, "gfx950", why, sizeof why),
                     why,
                     "mfma: tile_w a multiple of 16, tile_h of 16 * rows");
    }
    { /* dw_fwd: mfma, KH=1, KW=11, PAD=0, pad_w=1 */
        rocke_direct_nchw_dw_fwd_spec_t s = rocke_direct_nchw_dw_fwd_spec_default();
        set_problem(&s.problem, 1, 56, 56, 8, 1, 1, 3, 3, 1, 1);
        s.tile_h = 32;
        s.tile_w = 64;
        s.rows = 1;
        s.vec = 4;
        s.planes = 4;
        s.mfma = true;
        s.problem.KH = 1;
        s.problem.KW = 11;
        s.problem.PAD = 0;
        s.problem.pad_w = 1;
        check_reason("dw_fwd",
                     rocke_direct_nchw_dw_fwd_is_valid_spec(&s, "gfx950", why, sizeof why),
                     why,
                     "mfma: a filter row must fit one 32-column chunk run");
    }
    { /* dw_fwd: mfma, KH=17, KW=1, PAD=8, pad_w=0 */
        rocke_direct_nchw_dw_fwd_spec_t s = rocke_direct_nchw_dw_fwd_spec_default();
        set_problem(&s.problem, 1, 56, 56, 8, 1, 1, 3, 3, 1, 1);
        s.tile_h = 32;
        s.tile_w = 64;
        s.rows = 1;
        s.vec = 4;
        s.planes = 4;
        s.mfma = true;
        s.problem.KH = 17;
        s.problem.KW = 1;
        s.problem.PAD = 8;
        s.problem.pad_w = 0;
        check_reason("dw_fwd",
                     rocke_direct_nchw_dw_fwd_is_valid_spec(&s, "gfx950", why, sizeof why),
                     why,
                     "mfma: filter too large");
    }
    { /* dw_fwd: mfma on gfx942 */
        rocke_direct_nchw_dw_fwd_spec_t s = rocke_direct_nchw_dw_fwd_spec_default();
        set_problem(&s.problem, 1, 56, 56, 8, 1, 1, 3, 3, 1, 1);
        s.tile_h = 32;
        s.tile_w = 64;
        s.rows = 1;
        s.vec = 4;
        s.planes = 4;
        s.mfma = true;
        check_reason("dw_fwd",
                     rocke_direct_nchw_dw_fwd_is_valid_spec(&s, "gfx942", why, sizeof why),
                     why,
                     "missing mfma 16x16x32 f16 on gfx942");
    }
    { /* dw_fwd: mfma, dot2 */
        rocke_direct_nchw_dw_fwd_spec_t s = rocke_direct_nchw_dw_fwd_spec_default();
        set_problem(&s.problem, 1, 56, 56, 8, 1, 1, 3, 3, 1, 1);
        s.tile_h = 32;
        s.tile_w = 64;
        s.rows = 1;
        s.vec = 4;
        s.planes = 4;
        s.mfma = true;
        s.dot2 = true;
        check_reason("dw_fwd",
                     rocke_direct_nchw_dw_fwd_is_valid_spec(&s, "gfx950", why, sizeof why),
                     why,
                     "mfma and dot2 are exclusive");
    }
    { /* dw_fwd: bf16, vec=8, dot2 */
        rocke_direct_nchw_dw_fwd_spec_t s = rocke_direct_nchw_dw_fwd_spec_default();
        set_problem(&s.problem, 1, 56, 56, 8, 1, 1, 3, 3, 1, 1);
        s.tile_h = 32;
        s.tile_w = 64;
        s.rows = 1;
        s.vec = 4;
        s.planes = 4;
        s.vec = 8;
        s.dot2 = true;
        s.problem.dtype = "bf16";
        check_reason("dw_fwd",
                     rocke_direct_nchw_dw_fwd_is_valid_spec(&s, "gfx950", why, sizeof why),
                     why,
                     NULL);
    }
    { /* dw_fwd: bf16, vec=8, dot2 on gfx942 */
        rocke_direct_nchw_dw_fwd_spec_t s = rocke_direct_nchw_dw_fwd_spec_default();
        set_problem(&s.problem, 1, 56, 56, 8, 1, 1, 3, 3, 1, 1);
        s.tile_h = 32;
        s.tile_w = 64;
        s.rows = 1;
        s.vec = 4;
        s.planes = 4;
        s.vec = 8;
        s.dot2 = true;
        s.problem.dtype = "bf16";
        check_reason("dw_fwd",
                     rocke_direct_nchw_dw_fwd_is_valid_spec(&s, "gfx942", why, sizeof why),
                     why,
                     "dot2: no bf16 dot2 on gfx942");
    }
    { /* dw_fwd: fp16, vec=8, dot2 on gfx942 */
        rocke_direct_nchw_dw_fwd_spec_t s = rocke_direct_nchw_dw_fwd_spec_default();
        set_problem(&s.problem, 1, 56, 56, 8, 1, 1, 3, 3, 1, 1);
        s.tile_h = 32;
        s.tile_w = 64;
        s.rows = 1;
        s.vec = 4;
        s.planes = 4;
        s.vec = 8;
        s.dot2 = true;
        check_reason("dw_fwd",
                     rocke_direct_nchw_dw_fwd_is_valid_spec(&s, "gfx942", why, sizeof why),
                     why,
                     NULL);
    }
    { /* dw_dgrad: groups=64, cpg=1, kpg=1, stride=2 */
        rocke_direct_nchw_dw_dgrad_spec_t s = rocke_direct_nchw_dw_dgrad_spec_default();
        set_problem(&s.problem, 1, 16, 16, 64, 1, 1, 3, 3, 1, 2);
        check_reason("dw_dgrad",
                     rocke_direct_nchw_dw_dgrad_is_valid_spec(&s, "gfx950", why, sizeof why),
                     why,
                     "vec / stride must be a multiple of 4 (whole 16-byte LDS reads)");
    }
    { /* dw_fwd: dot2, tile_w 12: the origin advances by 12 columns */
        rocke_direct_nchw_dw_fwd_spec_t s = rocke_direct_nchw_dw_fwd_spec_default();
        set_problem(&s.problem, 1, 56, 56, 8, 1, 1, 3, 3, 1, 1);
        s.tile_h = 16;
        s.tile_w = 12;
        s.rows = 1;
        s.vec = 4;
        s.planes = 4;
        s.dot2 = true;
        check_reason("dw_fwd",
                     rocke_direct_nchw_dw_fwd_is_valid_spec(&s, "gfx950", why, sizeof why),
                     why,
                     "dot2: the tile origin must advance by 8 columns");
    }
    { /* dw_dgrad: dot2, tile_w 12: the origin advances by 12 columns */
        rocke_direct_nchw_dw_dgrad_spec_t s = rocke_direct_nchw_dw_dgrad_spec_default();
        set_problem(&s.problem, 1, 56, 56, 8, 1, 1, 3, 3, 1, 1);
        s.tile_h = 16;
        s.tile_w = 12;
        s.rows = 1;
        s.vec = 4;
        s.planes = 4;
        s.dot2 = true;
        check_reason("dw_dgrad",
                     rocke_direct_nchw_dw_dgrad_is_valid_spec(&s, "gfx950", why, sizeof why),
                     why,
                     "dot2: the tile origin must advance by 8 columns");
    }
    { /* dw_dgrad: dot2, stride 2: a thread column step of 2 */
        rocke_direct_nchw_dw_dgrad_spec_t s = rocke_direct_nchw_dw_dgrad_spec_default();
        set_problem(&s.problem, 1, 56, 56, 8, 1, 1, 3, 3, 1, 2);
        s.tile_h = 8;
        s.tile_w = 16;
        s.rows = 1;
        s.vec = 4;
        s.planes = 4;
        s.dot2 = true;
        check_reason("dw_dgrad",
                     rocke_direct_nchw_dw_dgrad_is_valid_spec(&s, "gfx950", why, sizeof why),
                     why,
                     "dot2: thread column step must be a multiple of 4");
    }
    { /* dw_dgrad: dot2 */
        rocke_direct_nchw_dw_dgrad_spec_t s = rocke_direct_nchw_dw_dgrad_spec_default();
        set_problem(&s.problem, 1, 56, 56, 8, 1, 1, 3, 3, 1, 1);
        s.tile_h = 8;
        s.tile_w = 8;
        s.rows = 1;
        s.vec = 4;
        s.planes = 4;
        s.dot2 = true;
        check_reason("dw_dgrad",
                     rocke_direct_nchw_dw_dgrad_is_valid_spec(&s, "gfx950", why, sizeof why),
                     why,
                     NULL);
    }
    { /* dw_dgrad: mfma */
        rocke_direct_nchw_dw_dgrad_spec_t s = rocke_direct_nchw_dw_dgrad_spec_default();
        set_problem(&s.problem, 1, 56, 56, 8, 1, 1, 3, 3, 1, 1);
        s.tile_h = 16;
        s.tile_w = 16;
        s.rows = 1;
        s.vec = 4;
        s.planes = 4;
        s.mfma = true;
        check_reason("dw_dgrad",
                     rocke_direct_nchw_dw_dgrad_is_valid_spec(&s, "gfx950", why, sizeof why),
                     why,
                     NULL);
    }
    { /* dw_wgrad: groups=64, cpg=1, kpg=1, target_blocks=0 */
        rocke_direct_nchw_dw_wgrad_spec_t s = rocke_direct_nchw_dw_wgrad_spec_default();
        set_problem(&s.problem, 1, 16, 16, 64, 1, 1, 3, 3, 1, 1);
        s.target_blocks = 0;
        check_reason("dw_wgrad",
                     rocke_direct_nchw_dw_wgrad_is_valid_spec(&s, "gfx950", why, sizeof why),
                     why,
                     "target_blocks must be >= 1");
    }
    { /* patch_fwd: KH=4, KW=4, PAD=0, stride=4, cpg=3 */
        rocke_direct_nchw_patch_fwd_spec_t s = rocke_direct_nchw_patch_fwd_spec_default();
        set_problem(&s.problem, 1, 16, 16, 1, 3, 64, 4, 4, 0, 4);
        check_reason("patch_fwd",
                     rocke_direct_nchw_patch_fwd_is_valid_spec(&s, "gfx950", why, sizeof why),
                     why,
                     NULL);
    }
    { /* patch_fwd: KH=4, KW=4, PAD=0, stride=2, cpg=3 */
        rocke_direct_nchw_patch_fwd_spec_t s = rocke_direct_nchw_patch_fwd_spec_default();
        set_problem(&s.problem, 1, 16, 16, 1, 3, 64, 4, 4, 0, 2);
        check_reason("patch_fwd",
                     rocke_direct_nchw_patch_fwd_is_valid_spec(&s, "gfx950", why, sizeof why),
                     why,
                     "stride, KW, column padding and W must be multiples of 4 (whole aligned "
                     "4-element patch runs)");
    }
    { /* patch_dgrad: KH=4, KW=4, PAD=0, stride=4, cpg=3, kpg=12 */
        rocke_direct_nchw_patch_dgrad_spec_t s = rocke_direct_nchw_patch_dgrad_spec_default();
        set_problem(&s.problem, 1, 16, 16, 1, 3, 12, 4, 4, 0, 4);
        check_reason("patch_dgrad",
                     rocke_direct_nchw_patch_dgrad_is_valid_spec(&s, "gfx950", why, sizeof why),
                     why,
                     "K 12 must be a multiple of 8");
    }
    { /* patch_wgrad: KH=4, KW=4, PAD=0, stride=4, cpg=3, kpg=6 */
        rocke_direct_nchw_patch_wgrad_spec_t s = rocke_direct_nchw_patch_wgrad_spec_default();
        set_problem(&s.problem, 1, 16, 16, 1, 3, 6, 4, 4, 0, 4);
        check_reason("patch_wgrad",
                     rocke_direct_nchw_patch_wgrad_is_valid_spec(&s, "gfx950", why, sizeof why),
                     why,
                     "K 6 must be a multiple of 4");
    }
}

static void check_name(const char* what, rocke_status_t st, const char* got, const char* want)
{
    if(st != ROCKE_OK || strcmp(got, want) != 0)
    {
        fprintf(stderr, "FAIL %s: name '%s' (status %d), want '%s'\n", what, got, (int)st, want);
        ++g_failures;
    }
}

/* The row-pipelined (pp) wgrad mode and the polyphase stem and phase helpers:
 * names and refusals as Python's kernel_name / is_valid_direct_nchw_wgrad_spec
 * give them. */
static void test_pp_and_stem(void)
{
    char why[ERR_CAP];
    char name[512];
    rocke_direct_nchw_wgrad_spec_t pp = rocke_direct_nchw_wgrad_spec_default();
    set_problem(&pp.problem, 2, 32, 32, 1, 64, 64, 3, 3, 1, 1);
    pp.pp = true;
    pp.tile_h = 0;
    check_reason(
        "pp", rocke_direct_nchw_wgrad_is_valid_spec(&pp, "gfx950", why, sizeof why), why, NULL);
    check_name("pp",
               rocke_direct_nchw_wgrad_kernel_name(&pp, name, sizeof name),
               name,
               "conv_direct_nchw_wgrad_f3x3s1p1_t64x64_s0x32_w2x2x1_g4_p8_pp2h");
    {
        rocke_direct_nchw_wgrad_spec_t s = pp;
        s.pp_pong = false;
        s.pp_depth = 3;
        check_name("pp3",
                   rocke_direct_nchw_wgrad_kernel_name(&s, name, sizeof name),
                   name,
                   "conv_direct_nchw_wgrad_f3x3s1p1_t64x64_s0x32_w2x2x1_g4_p8_pp3");
    }
    {
        rocke_direct_nchw_wgrad_spec_t s = pp;
        s.problem.cpg = 63;
        check_reason("pp",
                     rocke_direct_nchw_wgrad_is_valid_spec(&s, "gfx950", why, sizeof why),
                     why,
                     "pp: C must be even (packed 16-bit dW atomics)");
    }
    {
        /* Two-stage adds one f32 per tap, unpaired: odd C is served. */
        rocke_direct_nchw_wgrad_spec_t s = pp;
        s.problem.cpg = 63;
        s.two_stage = true;
        s.tile_m = 32;
        s.waves_m = 1;
        check_reason("pp two_stage odd C",
                     rocke_direct_nchw_wgrad_is_valid_spec(&s, "gfx950", why, sizeof why),
                     why,
                     NULL);
    }
    {
        rocke_direct_nchw_wgrad_spec_t s = pp;
        s.pp_depth = 9;
        s.pp_pong = false;
        check_reason("pp",
                     rocke_direct_nchw_wgrad_is_valid_spec(&s, "gfx950", why, sizeof why),
                     why,
                     "pp_depth must be <= 8");
    }
    {
        rocke_direct_nchw_wgrad_spec_t s = pp;
        s.tile_h = 4;
        check_reason("pp",
                     rocke_direct_nchw_wgrad_is_valid_spec(&s, "gfx950", why, sizeof why),
                     why,
                     "pp: tile_h must be 0 or a multiple of 12");
    }
    { /* PP_IGNORED_KNOBS: each non-default ignored knob is refused by name */
        const struct
        {
            const char* knob;
            void (*set)(rocke_direct_nchw_wgrad_spec_t*);
        } ignored[] = {
            {"stage_group", [](rocke_direct_nchw_wgrad_spec_t* s) { s->stage_group = 8; }},
            {"lds_pad", [](rocke_direct_nchw_wgrad_spec_t* s) { s->lds_pad = 0; }},
            {"waves_per_eu", [](rocke_direct_nchw_wgrad_spec_t* s) { s->waves_per_eu = 2; }},
            {"mfma_order", [](rocke_direct_nchw_wgrad_spec_t* s) { s->mfma_order = "col"; }},
            {"prefetch", [](rocke_direct_nchw_wgrad_spec_t* s) { s->prefetch = false; }},
            {"xcd_remap", [](rocke_direct_nchw_wgrad_spec_t* s) { s->xcd_remap = false; }},
            {"epilogue", [](rocke_direct_nchw_wgrad_spec_t* s) { s->epilogue = "direct"; }},
            {"kmap", [](rocke_direct_nchw_wgrad_spec_t* s) { s->kmap = "col"; }},
            {"lds_wpad", [](rocke_direct_nchw_wgrad_spec_t* s) { s->lds_wpad = 4; }},
            {"lds_buffers", [](rocke_direct_nchw_wgrad_spec_t* s) { s->lds_buffers = 2; }},
        };
        for(const auto& k : ignored)
        {
            rocke_direct_nchw_wgrad_spec_t s = pp;
            k.set(&s);
            char want[96];
            snprintf(want, sizeof want, "pp: ignores %s (leave it at the default)", k.knob);
            check_reason("pp ignored knob",
                         rocke_direct_nchw_wgrad_is_valid_spec(&s, "gfx950", why, sizeof why),
                         why,
                         want);
        }
    }
    {
        rocke_direct_nchw_wgrad_spec_t s = pp;
        s.waves_t = 3;
        check_reason("pp",
                     rocke_direct_nchw_wgrad_is_valid_spec(&s, "gfx950", why, sizeof why),
                     why,
                     "pp: waves_t and y_groups must be 1");
    }
    {
        rocke_nchw_stem_phase_split_spec_t s = rocke_nchw_stem_phase_split_spec_default();
        check_name("phase_split",
                   rocke_nchw_stem_phase_split_kernel_name(&s, name, sizeof name),
                   name,
                   "conv_nchw_stem_phase_split");
        s.dtype = "bf16";
        s.factor = 4;
        check_name("phase_split",
                   rocke_nchw_stem_phase_split_kernel_name(&s, name, sizeof name),
                   name,
                   "conv_nchw_stem_phase_split_f4_bf16");
    }
    {
        rocke_nchw_subsample_spec_t s = rocke_nchw_subsample_spec_default();
        check_name("subsample",
                   rocke_nchw_subsample_kernel_name(&s, name, sizeof name),
                   name,
                   "conv_nchw_subsample2");
        s.dtype = "bf16";
        check_name("subsample",
                   rocke_nchw_subsample_kernel_name(&s, name, sizeof name),
                   name,
                   "conv_nchw_subsample2_bf16");
    }
    {
        rocke_nchw_scatter_spec_t s = rocke_nchw_scatter_spec_default();
        check_name("scatter",
                   rocke_nchw_scatter_kernel_name(&s, name, sizeof name),
                   name,
                   "conv_nchw_scatter2");
        s.dtype = "bf16";
        check_name("scatter",
                   rocke_nchw_scatter_kernel_name(&s, name, sizeof name),
                   name,
                   "conv_nchw_scatter2_bf16");
    }
    {
        rocke_nchw_stem_gather_spec_t s = rocke_nchw_stem_gather_spec_default();
        check_name("gather",
                   rocke_nchw_stem_gather_kernel_name(&s, name, sizeof name),
                   name,
                   "conv_nchw_stem_wgrad_gather_r7p3");
        s.R = 3;
        s.P = 1;
        s.dtype = "bf16";
        check_name("gather",
                   rocke_nchw_stem_gather_kernel_name(&s, name, sizeof name),
                   name,
                   "conv_nchw_stem_wgrad_gather_r3p1_bf16");
    }
}

/* The tap-GEMM dgrad (tap_gemm): a valid spec (parity config 78) and one
 * refusal per tile / chunk rule, in Python's order and words
 * (conv_direct_nchw_dgrad_tapgemm.py tapgemm_reason). */
static rocke_direct_nchw_dgrad_spec_t tapgemm_spec(void)
{
    rocke_direct_nchw_dgrad_spec_t s = rocke_direct_nchw_dgrad_spec_default();
    set_problem(&s.problem, 2, 64, 64, 1, 3, 32, 3, 3, 1, 2);
    s.atom = "16x16x32";
    s.waves_m = 1;
    s.waves_n = 4;
    s.ck = 32;
    s.tap_gemm = 3;
    s.tile_i = 4;
    s.tile_j = 64;
    return s;
}

static void test_tapgemm_validators(void)
{
    char why[ERR_CAP];
    const struct
    {
        int tile_i, tile_j, ck, waves_n;
        const char* expected;
    } cases[] = {
        {4, 64, 32, 4, NULL},
        {4, 0, 32, 4, "tap_gemm: tile_j a positive multiple of 16"},
        {4, -16, 32, 4, "tap_gemm: tile_j a positive multiple of 16"},
        {4, 8, 32, 4, "tap_gemm: tile_j a positive multiple of 16"},
        {4, 24, 32, 4, "tap_gemm: tile_j a positive multiple of 16"},
        {0, 64, 32, 4, "tap_gemm: tile_i >= 1"},
        {4, 64, 0, 4, "tap_gemm: ck 32, K % ck"},
        {4, 64, -32, 4, "tap_gemm: ck 32, K % ck"},
        {4, 64, 48, 4, "tap_gemm: ck 32, K % ck"},
        /* Outside the envelope the parity configs and GPU cases cover: two
         * k-atoms per chunk, two overlap-add passes, 2 waves. */
        {4, 64, 64, 4, "tap_gemm: ck 32, K % ck"},
        {8, 64, 32, 4, "tap_gemm: tile_i * tile_j <= 64 * waves_n"},
        {8, 64, 32, 8, NULL},
        {2, 64, 32, 2, "tap_gemm: waves_n 4/8"},
    };
    for(const auto& c : cases)
    {
        rocke_direct_nchw_dgrad_spec_t s = tapgemm_spec();
        s.tile_i = c.tile_i;
        s.tile_j = c.tile_j;
        s.ck = c.ck;
        s.waves_n = c.waves_n;
        check_reason("dgrad tap_gemm",
                     rocke_direct_nchw_dgrad_is_valid_spec(&s, "gfx950", why, sizeof why),
                     why,
                     c.expected);
    }
    /* A 1x1 or even filter leaves a stride phase without taps. */
    const struct
    {
        int kh, kw, pad;
        const char* expected;
    } filters[] = {
        {3, 3, 1, NULL},
        {5, 5, 2, NULL},
        {7, 7, 3, NULL},
        {1, 1, 0, "tap_gemm: KH, KW odd and >= 3"},
        {2, 2, 0, "tap_gemm: KH, KW odd and >= 3"},
        {4, 4, 1, "tap_gemm: KH, KW odd and >= 3"},
        {3, 4, 1, "tap_gemm: KH, KW odd and >= 3"},
    };
    for(const auto& f : filters)
    {
        rocke_direct_nchw_dgrad_spec_t s = tapgemm_spec();
        set_problem(&s.problem, 2, 64, 64, 1, 3, 32, f.kh, f.kw, f.pad, 2);
        s.tg_ng = 1;
        check_reason("dgrad tap_gemm filter",
                     rocke_direct_nchw_dgrad_is_valid_spec(&s, "gfx950", why, sizeof why),
                     why,
                     f.expected);
    }
    /* A zero-filled tg_kchunks (a caller that skips ..._spec_default()) is one
     * chunk: the same verdict and name as 1, with and without tap_gemm. */
    char name0[256], name1[256];
    for(int tap = 0; tap < 2; ++tap)
    {
        rocke_direct_nchw_dgrad_spec_t s = tapgemm_spec();
        if(!tap)
        {
            s = rocke_direct_nchw_dgrad_spec_default();
            set_problem(&s.problem, 1, 16, 16, 1, 64, 64, 3, 3, 1, 1);
        }
        s.tg_kchunks = 0;
        check_reason("dgrad tg_kchunks 0",
                     rocke_direct_nchw_dgrad_is_valid_spec(&s, "gfx950", why, sizeof why),
                     why,
                     NULL);
        if(rocke_direct_nchw_dgrad_kernel_name(&s, name0, sizeof name0) != ROCKE_OK)
        {
            fprintf(stderr, "FAIL dgrad tg_kchunks 0: no kernel name\n");
            ++g_failures;
            continue;
        }
        s.tg_kchunks = 1;
        rocke_direct_nchw_dgrad_kernel_name(&s, name1, sizeof name1);
        if(strcmp(name0, name1) != 0)
        {
            fprintf(stderr, "FAIL dgrad tg_kchunks 0: name '%s', want '%s'\n", name0, name1);
            ++g_failures;
        }
    }
}

int main(void)
{
    test_validators();
    test_tapgemm_validators();
    test_pp_and_stem();
    if(g_failures != 0)
    {
        fprintf(stderr, "%d failure(s)\n", g_failures);
        return 1;
    }
    printf("conv_direct_nchw_host: all checks passed\n");
    return 0;
}
