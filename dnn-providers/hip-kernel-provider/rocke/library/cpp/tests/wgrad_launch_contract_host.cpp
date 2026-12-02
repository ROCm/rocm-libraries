// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
/*
 * Host-only test of the wgrad launch contracts the kernels rest on, in the C++
 * engine (mirrors tests/test_conv_wgrad_launch_contract.py):
 *
 *  - uniform_k_decode serves Wo >= tile_k only: the spec validator and
 *    rocke_wgrad_uniform_k_decode_serves refuse a narrower output;
 *  - zero_flag: the ready-word buffer size (two i32 words per tile) and the
 *    refusal of a smaller buffer;
 *  - x_halo_image: the halo image byte count, and the refusal of an X buffer of
 *    any other size (the unhaloed tensor) and of an image past the i32 kernarg.
 *
 * It takes its specs from the C parity emitter (configs 120, 124, 142, 146), so
 * the two cannot drift. The expected byte counts are Python's
 * wgrad_zero_flag_workspace_nbytes / halo_image_nbytes for the same problems.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Reuse the parity emitter's spec table (make_cfg) without its main(). */
#define main conv_implicit_gemm_wgrad_emit_main
#include "conv_implicit_gemm_wgrad_emit.c"
#undef main

namespace
{

int g_failures = 0;

void check(bool ok, const char* what)
{
    if(!ok)
    {
        fprintf(stderr, "FAIL: %s\n", what);
        ++g_failures;
    }
}

bool spec_of(int idx, rocke_implicit_gemm_conv_wgrad_spec_t* spec, const char** arch)
{
    return make_cfg(idx, spec, arch) == 0;
}

void case_ukd_needs_wo_at_least_tile_k()
{
    char why[256] = {0};
    check(rocke_wgrad_uniform_k_decode_serves(16, 16, why, sizeof why), "Wo == tile_k is served");
    check(rocke_wgrad_uniform_k_decode_serves(16, 40, why, sizeof why), "Wo > tile_k is served");
    check(!rocke_wgrad_uniform_k_decode_serves(16, 15, why, sizeof why),
          "Wo < tile_k is refused");
    check(!strcmp(why, "uniform_k_decode needs Wo >= tile_k; Wo=15, tile_k=16"),
          "refusal text matches Python");

    /* config 120 (Wo 20) is valid; config 124 (Wo 8) is the same spec on a
     * narrower output and must be refused by the spec validator. */
    rocke_implicit_gemm_conv_wgrad_spec_t s;
    const char* arch = NULL;
    check(spec_of(120, &s, &arch), "config 120");
    char reason[256] = {0};
    check(rocke_implicit_gemm_conv_wgrad_is_valid_spec(&s, arch, reason, sizeof reason),
          "config 120 is valid");
    check(spec_of(124, &s, &arch), "config 124");
    reason[0] = 0;
    check(!rocke_implicit_gemm_conv_wgrad_is_valid_spec(&s, arch, reason, sizeof reason),
          "config 124 (Wo < tile_k) is refused");
    check(strstr(reason, "uniform_k_decode needs Wo >= tile_k; Wo=8") != NULL,
          "config 124 reason names Wo >= tile_k");
    /* x_halo_image on the narrow output is refused for the same reason. */
    check(spec_of(146, &s, &arch), "config 146");
    check(rocke_implicit_gemm_conv_wgrad_is_valid_spec(&s, arch, reason, sizeof reason),
          "config 146 is valid");
    check(spec_of(152, &s, &arch), "config 152");
    reason[0] = 0;
    check(!rocke_implicit_gemm_conv_wgrad_is_valid_spec(&s, arch, reason, sizeof reason),
          "x_halo_image on Wo < tile_k is refused");
}

void case_zero_flag_buffer()
{
    rocke_implicit_gemm_conv_wgrad_spec_t s;
    const char* arch = NULL;
    check(spec_of(142, &s, &arch), "config 142");
    const size_t need = rocke_wgrad_zero_flag_workspace_bytes(&s);
    /* Config 142: wg_M = 3, wg_N = 256 on 16x64 tiles: 1 x 4 tiles of two
     * i32 words (Python wgrad_zero_flag_workspace_nbytes). */
    check(s.tile_m == 16 && s.tile_n == 64, "config 142 tiles");
    check(need == 32, "workspace bytes are two i32 words per tile");
    check(need >= 8, "at least two words");
    char why[256] = {0};
    check(rocke_wgrad_zero_flag_buffer_ok(&s, need, why, sizeof why), "exact size is accepted");
    check(rocke_wgrad_zero_flag_buffer_ok(&s, need + 64, why, sizeof why),
          "a larger buffer is accepted");
    why[0] = 0;
    check(!rocke_wgrad_zero_flag_buffer_ok(&s, need - 4, why, sizeof why),
          "a buffer one word short is refused");
    check(strstr(why, "two i32 words per tile") != NULL, "reason names the words per tile");
    check(!rocke_wgrad_zero_flag_buffer_ok(&s, 0, why, sizeof why), "an empty buffer is refused");
    check(!rocke_wgrad_zero_flag_buffer_ok(&s, need + 2, why, sizeof why),
          "a buffer that is not whole i32 words is refused");
    check(rocke_wgrad_zero_flag_workspace_bytes(NULL) == 0, "NULL spec");
}

void case_halo_image_buffer()
{
    rocke_implicit_gemm_conv_wgrad_spec_t s;
    const char* arch = NULL;
    check(spec_of(120, &s, &arch), "config 120");
    s.x_halo_image = true;
    /* The un-haloed problem of config 120: N=1, D=4, H=5, W=20, C=16, pads 1. */
    const long long elems = 1LL * (4 + 2) * (5 + 2) * (20 + 2) * 16;
    const long long want = (4 * elems + 255) / 256 * 256;
    check(rocke_wgrad_x_halo_image_nbytes(&s) == want, "halo image bytes");
    char why[256] = {0};
    check(rocke_wgrad_x_halo_buffer_ok(&s, want, why, sizeof why), "the halo image is accepted");
    const long long plain = 4LL * 1 * 4 * 5 * 20 * 16;
    check(plain < want, "the plain tensor is smaller than its halo image");
    why[0] = 0;
    check(!rocke_wgrad_x_halo_buffer_ok(&s, plain, why, sizeof why),
          "the unhaloed X buffer is refused");
    check(strstr(why, "not the halo image") != NULL, "reason names the halo image");
    check(!rocke_wgrad_x_halo_buffer_ok(&s, want + 256, why, sizeof why),
          "a larger buffer is refused too (wrong extents)");
    /* An image past the i32 bytes kernarg is refused whatever the buffer. */
    s.problem.N = 1 << 20;
    why[0] = 0;
    check(!rocke_wgrad_x_halo_buffer_ok(&s, rocke_wgrad_x_halo_image_nbytes(&s), why, sizeof why),
          "an image past i32 is refused");
    check(strstr(why, "exceeds i32") != NULL, "reason names i32");
}

} // namespace

int main()
{
    case_ukd_needs_wo_at_least_tile_k();
    case_zero_flag_buffer();
    case_halo_image_buffer();
    if(g_failures != 0)
    {
        fprintf(stderr, "%d failure(s)\n", g_failures);
        return 1;
    }
    printf("wgrad_launch_contract_host: all cases passed\n");
    return 0;
}
