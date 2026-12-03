// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
/*
 * Host-only test of the one C++ home of the universal GEMM validity rules
 * (gemm_spec.cpp, rocke_gemm_universal_rules) through both of its callers --
 * the engine's rocke_gemm_universal_is_valid_spec and the C++ dispatcher's
 * rocke::gemm_dispatch::is_valid_spec -- and of the staged builder's DTL issue
 * spread. It runs in CI without the pybind rocke_engine (which CI does not
 * build); tests/instances/test_gemm_universal_validity_differential.py compares
 * the engine validator with Python's on seeded random specs where the binding
 * is built.
 *
 * Each expected reason is the one gemm_universal.is_valid_spec returns for the
 * same spec.
 */
#include <stdio.h>
#include <string.h>

#include <functional>
#include <string>

#include "rocke/gemm_dispatch.h"
#include "rocke/instance_gemm_universal.h"
#include "rocke/ir.h"

namespace
{

int g_failures = 0;

using Spec = rocke_gemm_universal_spec_t;

void check(bool ok, const char* label, const std::string& detail = "")
{
    if(!ok)
    {
        ++g_failures;
        printf("FAIL %s %s\n", label, detail.c_str());
    }
}

/* the engine verdict: "ok" or the reason */
std::string engine(const Spec& s, const char* arch = "gfx950")
{
    char why[1024];
    why[0] = '\0';
    bool ok = rocke_gemm_universal_is_valid_spec(&s, arch, why, sizeof why);
    return ok ? std::string("ok") : std::string(why);
}

bool starts_with(const std::string& s, const char* prefix)
{
    return s.compare(0, strlen(prefix), prefix) == 0;
}

/* 128x128x64, 2x2 waves of 16x16x32 fp16 atoms on the gfx950 DTL ring */
Spec ring_spec()
{
    Spec s = rocke_gemm_universal_spec_default();
    s.name = "rule_home";
    s.tile.tile_m = 128;
    s.tile.tile_n = 128;
    s.tile.tile_k = 64;
    s.tile.warp_m = 2;
    s.tile.warp_n = 2;
    s.tile.warp_k = 1;
    s.tile.warp_tile_m = 16;
    s.tile.warp_tile_n = 16;
    s.tile.warp_tile_k = 32;
    s.trait.pipeline = "compv4";
    s.trait.epilogue = "default";
    s.trait.direct_to_lds = true;
    s.trait.dtl_prefetch = true;
    s.trait.dtl_cache_a = 0;
    s.trait.dtl_cache_b = 0;
    s.trait.dtl_stages = 2;
    s.wave_size = 64;
    s.block_size = 256;
    return s;
}

/* The padded row-interleave body of test_gemm_rilv_pad_class (_PAD) with
 * rve_pad 1, on a 256 x tile_n tile of 2x2 waves. */
Spec rve_spec(int tile_n)
{
    Spec s = ring_spec();
    s.data.dtype_a = s.data.dtype_b = s.data.dtype_c = "bf16";
    s.tile.tile_m = 256;
    s.tile.tile_n = tile_n;
    s.trait.lds_swizzle = false;
    s.trait.chiplet_swizzle = true;
    s.trait.chiplet_wgm = 16;
    s.trait.chiplet_chunk_size = 8;
    s.trait.acc_agpr = true;
    s.trait.dtl_frag_prefetch = true;
    s.trait.mfma_interleave = true;
    s.trait.dtl_hoist = true;
    s.trait.lds_row_interleave = true;
    s.trait.rilv_pad = 32;
    s.trait.hb_sched = true;
    s.trait.hb_read_every = 2;
    s.trait.rilv_vec_epilogue = true;
    s.trait.rve_store_nt = true;
    s.trait.pad_n = true;
    s.trait.dtl_tight_rsrc = true;
    s.trait.pad_fast_tile = true;
    s.trait.rve_pad = 1;
    return s;
}

void test_rve_pad_column_guard()
{
    std::string w = engine(rve_spec(256));
    check(w == "ok", "rve_pad 1, 8 columns per lane is valid", w);
    w = engine(rve_spec(512));
    check(w
              == "rve_pad 1 with pad_n guards 8 columns per lane: it requires "
                 "mfmas_per_warp_n == 8 (got 16)",
          "rve_pad 1, 16 columns per lane is refused",
          w);
}

void test_streamk_counts_waves_per_eu()
{
    Spec s = ring_spec();
    s.trait.persistent_ctas = 512;
    s.trait.streamk = true;
    std::string w = engine(s);
    check(w
              == "streamk needs all persistent_ctas = 512 workgroups co-resident, but at most "
                 "256 fit on gfx950 (256 CUs x 1 per CU: LDS 65536 of 163840 B, 4 waves at the "
                 "512-register worst case)",
          "stream-K at the worst case",
          w);
    s.trait.waves_per_eu_set = true;
    s.trait.waves_per_eu = 2;
    w = engine(s);
    check(w == "ok", "stream-K with waves_per_eu 2 fits 2 per CU", w);
}

void test_explicit_zeros_are_not_defaults()
{
    struct Z
    {
        const char* label;
        std::function<void(Spec&)> set;
        const char* reason;
    };
    const Z cases[] = {
        {"rilv_pad 0",
         [](Spec& s) { s.trait.rilv_pad = 0; },
         "rilv_pad requires lds_row_interleave and one of 16, 32, 48, 64 bytes (got 0)"},
        {"vgpr_prefetch_depth 0",
         [](Spec& s) { s.trait.vgpr_prefetch_depth = 0; },
         "vgpr_prefetch_depth requires vgpr_prefetch"},
        {"vp_release_atoms 0",
         [](Spec& s) { s.trait.vp_release_atoms = 0; },
         "vp_release_atoms must be 1 .. K atoms per tile - 1 and requires vgpr_prefetch 4 "
         "without vp_late_reads"},
        {"lds_swizzle_l 0",
         [](Spec& s) { s.trait.lds_swizzle_l = 0; },
         "lds_swizzle_l must be -1 (auto) or 1..4 with lds_swizzle on the vgpr_prefetch body, "
         "tile_k / 2^L a power of two >= 2 (got 0)"},
    };
    for(const Z& z : cases)
    {
        Spec s = ring_spec();
        z.set(s);
        std::string w = engine(s);
        check(w == z.reason, z.label, w);
    }
}

void test_dtl_prefetch_needs_direct_to_lds()
{
    Spec s = ring_spec();
    s.trait.dtl_stages = 0;
    s.trait.direct_to_lds = false;
    std::string w = engine(s);
    check(w == "dtl_prefetch requires direct_to_lds", "dtl_prefetch without direct_to_lds", w);
}

void test_zero_divisor_is_refused()
{
    Spec s = ring_spec();
    s.tile.warp_m = 0;
    std::string w = engine(s);
    check(w != "ok", "warp_m 0 is refused, not divided by", w);
}

/* the DTL issue spread of a K tile of 8 K atoms x 8 x 8 MFMAs (512 > the old
 * 256-row table) in each staged order */
void test_issue_spread_wide_tile()
{
    for(int form = 0; form < 3; ++form)
    {
        Spec s = rocke_gemm_universal_spec_default();
        s.name = "spread";
        s.tile.tile_m = s.tile.tile_n = s.tile.tile_k = 128;
        s.tile.warp_m = s.tile.warp_n = s.tile.warp_k = 1;
        s.tile.warp_tile_m = s.tile.warp_tile_n = s.tile.warp_tile_k = 16;
        s.trait.pipeline = "compv4";
        s.trait.epilogue = "default";
        s.trait.direct_to_lds = true;
        s.trait.dtl_prefetch = true;
        s.trait.dtl_stages = 2;
        s.trait.dtl_issue_spread = true;
        s.trait.dtl_stream_barrier = form == 1;
        s.trait.dtl_frag_prefetch = form == 2;
        s.wave_size = 64;
        s.block_size = 64;
        std::string w = engine(s);
        check(w == "ok", "spread spec is valid", w);
        rocke_ir_builder_t b;
        rocke_kernel_def_t* k = rocke_build_universal_gemm_new(&b, &s, "gfx950");
        bool built = k != NULL && rocke_ir_builder_ok(&b);
        check(built, "spread spec builds", built ? "" : rocke_ir_builder_error(&b));
        rocke_ir_builder_free(&b);
    }
}

/* ---------------------------------------------------------------- dispatcher */

rocke::gemm_dispatch::UGemm dispatch_spec(const char* cfg)
{
    rocke::gemm_dispatch::UGemm u;
    std::string why;
    bool parsed = rocke::gemm_dispatch::parse_config(cfg, &u.tile, &u.trait, &why);
    check(parsed, "dispatch config parses", why);
    u.name = "rule_home";
    u.post_init();
    return u;
}

void test_dispatcher_uses_the_same_rules()
{
    using rocke::gemm_dispatch::is_valid_spec;
    const char* ring = "t128x128x64_w2x2x1_a16x16x32|direct_to_lds=True,dtl_cache_a=0,"
                       "dtl_cache_b=0,dtl_prefetch=True,dtl_stages=2,epilogue=default";
    std::string w;
    check(is_valid_spec(dispatch_spec(ring), "gfx950", &w), "dispatcher ring spec is valid", w);
    /* a mirrored rule: the engine's reason */
    rocke::gemm_dispatch::UGemm u = dispatch_spec(ring);
    u.trait.rilv_pad = 0;
    w.clear();
    check(
        !is_valid_spec(u, "gfx950", &w)
            && w == "rilv_pad requires lds_row_interleave and one of 16, 32, 48, 64 bytes (got 0)",
        "dispatcher rilv_pad 0",
        w);
    /* Python-engine-only levers: their rules apply through the full mirror */
    u = dispatch_spec(ring);
    u.trait.pingpong = 4;
    u.trait.dtl_stages = 3;
    w.clear();
    check(!is_valid_spec(u, "gfx950", &w) && w == "pingpong 4 / 5 / 6 requires dtl_stages == 2",
          "dispatcher pingpong",
          w);
    u = dispatch_spec(ring);
    u.trait.sk_xcd_local = true;
    w.clear();
    check(!is_valid_spec(u, "gfx950", &w)
              && starts_with(w, "sk_xcd_local requires streamk and chiplet_swizzle"),
          "dispatcher sk_xcd_local",
          w);
    /* a body only the C++ engine lacks is Python's verdict here: the MN-contiguous
     * VGPR-staged loader */
    u = dispatch_spec("t128x128x64_w2x2x1_a16x16x32|epilogue=default,mn_vec=8");
    u.data.layout = "RRR";
    w.clear();
    check(is_valid_spec(u, "gfx950", &w), "dispatcher VGPR-staged MN layout", w);
}

void test_dispatcher_launch_refuses_zero_tile()
{
    rocke::gemm_dispatch::UGemm u = dispatch_spec("t128x128x64_w2x2x1_a16x16x32|");
    u.tile.tile_n = 0;
    std::string w = rocke::gemm_dispatch::launch_shape_error(u, 256, 256, 256);
    check(w == "tile_m / tile_n / tile_k must be positive (got 128 / 0 / 64)",
          "launch_shape_error tile_n 0",
          w);
}

} // namespace

int main()
{
    test_rve_pad_column_guard();
    test_streamk_counts_waves_per_eu();
    test_explicit_zeros_are_not_defaults();
    test_dtl_prefetch_needs_direct_to_lds();
    test_zero_divisor_is_refused();
    test_issue_spread_wide_tile();
    test_dispatcher_uses_the_same_rules();
    test_dispatcher_launch_refuses_zero_tile();
    if(g_failures)
    {
        printf("%d failure(s)\n", g_failures);
        return 1;
    }
    printf("gemm_universal_rule_home: all checks passed\n");
    return 0;
}
