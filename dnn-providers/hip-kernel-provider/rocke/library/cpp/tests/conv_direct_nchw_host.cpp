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

#include "rocke/abi.h"
#include "rocke/instance_conv_direct_nchw_dgrad.h"
#include "rocke/instance_conv_direct_nchw_dw.h"
#include "rocke/instance_conv_direct_nchw_fwd.h"
#include "rocke/instance_conv_direct_nchw_patch.h"
#include "rocke/instance_conv_direct_nchw_wgrad.h"

#define ERR_CAP 1024

/* Layout canaries (64-bit): growing one of these public structs must move
 * ROCKE_ABI_VERSION in rocke/abi.h and BINARY_ABI in
 * platform/python/rocke/portable_ir/src/abi.py; then update the pin. The fwd
 * spec's pin lives in conv_direct_dw_dgrad_host.cpp. */
#if INTPTR_MAX == INT64_MAX
static_assert(sizeof(rocke_direct_nchw_dgrad_spec_t) == 128 && ROCKE_ABI_VERSION >= 22,
              "rocke_direct_nchw_dgrad_spec_t changed size: bump ROCKE_ABI_VERSION");
static_assert(sizeof(rocke_direct_nchw_wgrad_spec_t) == 168 && ROCKE_ABI_VERSION >= 22,
              "rocke_direct_nchw_wgrad_spec_t changed size: bump ROCKE_ABI_VERSION");
static_assert(sizeof(rocke_direct_nchw_dw_fwd_spec_t) == 104
                  && sizeof(rocke_direct_nchw_dw_dgrad_spec_t) == 104
                  && sizeof(rocke_direct_nchw_dw_wgrad_spec_t) == 104 && ROCKE_ABI_VERSION >= 22,
              "a native-NCHW depthwise spec changed size: bump ROCKE_ABI_VERSION");
static_assert(sizeof(rocke_direct_nchw_patch_spec_t) == 104 && ROCKE_ABI_VERSION >= 22,
              "rocke_direct_nchw_patch_spec_t changed size: bump ROCKE_ABI_VERSION");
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
    { /* dw_dgrad: groups=64, cpg=1, kpg=1, stride=2 */
        rocke_direct_nchw_dw_dgrad_spec_t s = rocke_direct_nchw_dw_dgrad_spec_default();
        set_problem(&s.problem, 1, 16, 16, 64, 1, 1, 3, 3, 1, 2);
        check_reason("dw_dgrad",
                     rocke_direct_nchw_dw_dgrad_is_valid_spec(&s, "gfx950", why, sizeof why),
                     why,
                     "vec / stride must be a multiple of 4 (whole 16-byte LDS reads)");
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

int main(void)
{
    test_validators();
    if(g_failures != 0)
    {
        fprintf(stderr, "%d failure(s)\n", g_failures);
        return 1;
    }
    printf("conv_direct_nchw_host: all checks passed\n");
    return 0;
}
