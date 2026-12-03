// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
/*
 * tests/instances/test_gemm_dispatch_parity.cpp -- the C++ GEMM dispatcher
 * (rocke/gemm_dispatch.h), its config-string parsers and the cf32 constants
 * (rocke/instance_gemm_cf32.h) against the Python package.
 *
 * None of these reach the emitted IR, so the byte-identity gate cannot hold
 * them to Python. Both engines are pinned to one file instead,
 * platform/tests/golden/gemm_dispatch_parity_vectors.json. Its Python side,
 * tests/dispatch/dispatch_tests/gemm/test_gemm_dispatch_cpp_parity.py,
 * recomputes every recorded answer with the current Python and owns
 * regenerating the file; this test requires the same answers from the C++
 * port, with the selector models the Python dispatcher reads
 * (python/rocke/dispatch/gemm/selector_models, DVC data).
 *
 * gfx942 rows: the dispatcher's scope is gfx950 (gemm_dispatch.h), so a gfx942
 * request must be refused; the rows are counted and reported as not mirrored.
 *
 * Then the checks no Python twin answers: the request bounds (F3), the C ABI
 * parser's int range and Python-only levers (rocke::parse_universal_config),
 * the int64 range of the dispatcher's parser.
 *
 * usage: rocke_gemm_dispatch_parity <vectors.json> <selector_models dir>
 */
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <tuple>

#include "rocke/arena.h"
#include "rocke/gemm_dispatch.h"
#include "rocke/instance_gemm_cf32.h"
#include "rocke/instance_gemm_config.h"
#include "rocke/json_dom.h"

namespace gd = rocke::gemm_dispatch;

namespace
{

int g_failures = 0;

void fail(const std::string& where, const std::string& what)
{
    std::fprintf(stderr, "FAIL %s: %s\n", where.c_str(), what.c_str());
    ++g_failures;
}

#define CHECK(where, cond)                                                                \
    do                                                                                    \
    {                                                                                     \
        if(!(cond))                                                                       \
            fail(where, std::string(#cond) + " (line " + std::to_string(__LINE__) + ")"); \
    } while(0)

std::string jstr(const jd_val_t* o, const char* k)
{
    const char* s = rocke_jstr(rocke_jget(o, k));
    return s != nullptr ? s : "";
}

int64_t jint(const jd_val_t* o, const char* k)
{
    double d = 0.0;
    rocke_jnum(rocke_jget(o, k), &d);
    return (int64_t)d;
}

double jdbl(const jd_val_t* v)
{
    double d = 0.0;
    rocke_jnum(v, &d);
    return d;
}

bool jbool(const jd_val_t* o, const char* k)
{
    const jd_val_t* v = rocke_jget(o, k);
    return v != nullptr && v->kind == JD_BOOL && v->b;
}

/* ------------------------------------------------------------------ dispatch */

void check_dispatch(const jd_val_t* rows, const std::string& models_dir)
{
    std::map<std::string, gd::Models> models;
    for(const char* arch : {"gfx950", "gfx942"})
    {
        std::string why;
        if(!models[arch].load_dir(models_dir, arch, &why))
            fail(std::string("models ") + arch, why);
    }
    int checked = 0, unmirrored = 0;
    for(int i = 0; i < rows->arr_len; ++i)
    {
        const jd_val_t* r = rows->arr[i];
        gd::Request req;
        req.M = jint(r, "M");
        req.N = jint(r, "N");
        req.K = jint(r, "K");
        req.arch = jstr(r, "arch");
        req.dtype = jstr(r, "dtype");
        req.layout = jstr(r, "layout");
        gd::Context ctx;
        ctx.cus = jint(r, "cus");
        ctx.models = &models[req.arch];
        std::string where = req.arch + " " + req.dtype + " " + req.layout + " "
                            + std::to_string(req.M) + "x" + std::to_string(req.N) + "x"
                            + std::to_string(req.K);
        gd::Pick p;
        std::string why;
        bool ok = gd::dispatch_gemm(req, ctx, &p, &why);
        if(req.arch != "gfx950")
        {
            /* outside the dispatcher's scope: refused, counted */
            if(ok)
                fail(where, "a gfx942 request was not refused (" + p.candidate + ")");
            if(jbool(r, "ok"))
                ++unmirrored;
            continue;
        }
        ++checked;
        if(ok != jbool(r, "ok"))
        {
            fail(where,
                 std::string("C++ ") + (ok ? "picks " + p.candidate : "refuses: " + why)
                     + ", Python "
                     + (jbool(r, "ok") ? "picks " + jstr(r, "candidate") : "refuses"));
            continue;
        }
        if(!ok)
            continue;
        std::string cfg = gd::config_string(p.spec);
        std::string dt = p.spec.skinny ? p.spec.s.dtype : p.spec.u.data.dtype_a;
        std::string lay = p.spec.skinny ? p.spec.s.layout : p.spec.u.data.layout;
        for(auto& c : lay)
            c = (char)toupper((unsigned char)c);
        const std::pair<std::string, std::string> cmp[] = {
            {p.candidate, jstr(r, "candidate")},
            {p.spec_id, jstr(r, "spec_id")},
            {p.spec.skinny ? "skinny" : "universal", jbool(r, "skinny") ? "skinny" : "universal"},
            {cfg, jstr(r, "config")},
            {dt, jstr(r, "dtype_body")},
            {lay, jstr(r, "layout_body")},
        };
        for(const auto& c : cmp)
            if(c.first != c.second)
            {
                fail(where, "C++ '" + c.first + "' != Python '" + c.second + "'");
                break;
            }
    }
    std::printf("dispatch: %d gfx950 rows checked; %d gfx942 rows Python picks and the C++ "
                "dispatcher does not mirror (refused)\n",
                checked,
                unmirrored);
}

/* ---------------------------------------------------------------- configs */

void check_configs(const jd_val_t* rows)
{
    for(int i = 0; i < rows->arr_len; ++i)
    {
        const jd_val_t* r = rows->arr[i];
        std::string cfg = jstr(r, "cfg");
        const jd_val_t* want = rocke_jget(r, "canonical");
        gd::UGemm u;
        std::string why;
        bool ok = gd::parse_config(cfg, &u.tile, &u.trait, &why);
        if(want == nullptr || want->kind == JD_NULL)
        {
            if(ok)
                fail("parse_config '" + cfg + "'", "accepted; Python refuses");
            continue;
        }
        if(!ok)
        {
            fail("parse_config '" + cfg + "'", "refused (" + why + "); Python accepts");
            continue;
        }
        std::string got = gd::config_string(u);
        if(got != rocke_jstr(want))
            fail("parse_config '" + cfg + "'", got + " != " + rocke_jstr(want));
        /* the C ABI parser accepts what the dispatcher's accepts (no Python-only lever, no
         * value outside int) */
        rocke_gemm_tile_spec_t t;
        rocke_gemm_trait_spec_t tr;
        if(!rocke::parse_universal_config(cfg, &t, &tr, &why))
            fail("parse_universal_config '" + cfg + "'", "refused: " + why);
    }
}

/* ------------------------------------------------------------------ cf32 */

void check_cf32(const jd_val_t* c)
{
    const jd_val_t* th = rocke_jget(c, "thresholds");
    CHECK("cf32 thresholds",
          jdbl(rocke_jget(th, "sk_always_waves")) == ROCKE_GEMM_CF32_SK_ALWAYS_WAVES);
    CHECK("cf32 thresholds", jdbl(rocke_jget(th, "sk_max_waves")) == ROCKE_GEMM_CF32_SK_MAX_WAVES);
    CHECK("cf32 thresholds", jdbl(rocke_jget(th, "sk_max_tail")) == ROCKE_GEMM_CF32_SK_MAX_TAIL);
    CHECK("cf32 thresholds",
          jdbl(rocke_jget(th, "small_max_waves")) == ROCKE_GEMM_CF32_SMALL_MAX_WAVES);
    const jd_val_t* cost = rocke_jget(c, "cost");
    for(int i = 0; i < cost->arr_len; ++i)
    {
        const jd_val_t* r = cost->arr[i];
        std::string route = jstr(r, "route"), body = jstr(r, "body");
        std::string where = "cf32 cost " + route + "/" + body;
        const jd_val_t* coef = rocke_jget(r, "coef");
        double a = 0, b = 0;
        int occ = 0;
        bool ok = rocke_gemm_cf32_body_cost(body.c_str(), route.c_str(), &a, &b, &occ);
        if(coef == nullptr || coef->kind == JD_NULL)
        {
            CHECK(where, !ok);
            continue;
        }
        CHECK(where, ok);
        CHECK(where,
              a == jdbl(coef->arr[0]) && b == jdbl(coef->arr[1]) && occ == (int)jdbl(coef->arr[2]));
    }
    const jd_val_t* sm = rocke_jget(c, "split_mode");
    for(int i = 0; i < sm->arr_len; ++i)
    {
        const jd_val_t* r = sm->arr[i];
        std::string arch = jstr(r, "arch"), route = jstr(r, "route");
        CHECK("cf32 split_mode " + arch + "/" + route,
              jstr(r, "mode") == rocke_gemm_cf32_split_mode(arch.c_str(), route.c_str()));
    }
    const jd_val_t* nf = rocke_jget(c, "native_first");
    for(int i = 0; i < nf->arr_len; ++i)
    {
        const jd_val_t* r = nf->arr[i];
        std::string arch = jstr(r, "arch"), route = jstr(r, "route");
        CHECK("cf32 native_first " + arch + "/" + route,
              jdbl(rocke_jget(r, "lim"))
                  == rocke_gemm_cf32_native_first(arch.c_str(), route.c_str()));
    }
    const jd_val_t* ll = rocke_jget(c, "launch_limits");
    for(int i = 0; i < ll->arr_len; ++i)
    {
        const jd_val_t* r = ll->arr[i];
        std::string arch = jstr(r, "arch"), body = jstr(r, "body");
        std::string where = "cf32 launch_limits " + arch + "/" + body;
        rocke_gemm_universal_spec_t spec = rocke_gemm_universal_spec_default();
        if(!rocke_gemm_cf32_body(body.c_str(), arch.c_str(), &spec))
        {
            fail(where, "unknown body");
            continue;
        }
        rocke_gemm_cf32_limits_t l;
        rocke_gemm_cf32_launch_limits(&spec, &l);
        CHECK(where, l.operand_bytes == jint(r, "limit_operand_bytes"));
        CHECK(where, l.c_elements == jint(r, "limit_c_elements"));
        CHECK(where, l.tile_operand_bytes == jint(r, "limit_tile_operand_bytes"));
        CHECK(where, l.c_tile_elements == jint(r, "limit_c_tile_elements"));
        CHECK(where, l.grid_yz == jint(r, "limit_grid_yz"));
    }
}

/* -------------------------------------------------- checks with no Python twin */

void check_request_bounds()
{
    gd::Context ctx;
    gd::Pick p;
    std::string why;
    gd::Request ok;
    ok.M = ok.N = ok.K = 1024;
    CHECK("bounds", gd::dispatch_gemm(ok, ctx, &p, &why));
    /* a CU count <= 0 divides by zero in the wave rules */
    for(int64_t cus : {0, -256})
    {
        ctx.cus = cus;
        CHECK("bounds cus", !gd::dispatch_gemm(ok, ctx, &p, &why));
        CHECK("bounds cus", why.find("CU count must be positive") != std::string::npos);
    }
    ctx.cus = 256;
    /* extents at 2^31, and pairwise products at 2^56 (their sums would leave int64) */
    const int64_t big = int64_t(1) << 31;
    for(auto [M, N, K] : {std::tuple<int64_t, int64_t, int64_t>{big, 64, 64},
                          {64, big, 64},
                          {64, 64, big},
                          {int64_t(1) << 28, int64_t(1) << 28, 64},
                          {int64_t(1) << 30, 64, int64_t(1) << 26},
                          {0, 64, 64},
                          {64, -1, 64}})
    {
        gd::Request r = ok;
        r.M = M;
        r.N = N;
        r.K = K;
        CHECK("bounds " + std::to_string(M) + "x" + std::to_string(N) + "x" + std::to_string(K),
              !gd::dispatch_gemm(r, ctx, &p, &why));
    }
    /* just inside the product bound */
    gd::Request edge = ok;
    edge.M = (int64_t(1) << 28) - 64;
    edge.N = int64_t(1) << 28;
    edge.K = 64;
    std::string w2;
    gd::dispatch_gemm(edge, ctx, &p, &w2);
    CHECK("bounds edge", w2.find("must be below") == std::string::npos);
    /* the dtype aliases are the family's dtype; anything else is refused */
    gd::Pick a, b;
    gd::Request h = ok;
    CHECK("alias fp16", gd::dispatch_gemm(h, ctx, &a, &why));
    for(const char* d : {"half", "f16", "F16", "FP16", "Half"})
    {
        h.dtype = d;
        CHECK(std::string("alias ") + d, gd::dispatch_gemm(h, ctx, &b, &why) && b.spec == a.spec);
    }
    h.dtype = "BF16";
    gd::Request bf = ok;
    bf.dtype = "bf16";
    CHECK("alias BF16",
          gd::dispatch_gemm(h, ctx, &a, &why) && gd::dispatch_gemm(bf, ctx, &b, &why)
              && a.spec == b.spec);
    h.dtype = "fp32";
    CHECK("dtype fp32", !gd::dispatch_gemm(h, ctx, &a, &why));
    /* predicted_us: a zero tile extent is refused up front */
    gd::UGemm z;
    z.tile.tile_m = 0;
    z.tile.tile_n = 128;
    z.tile.tile_k = 32;
    z.tile.warp_m = z.tile.warp_n = 2;
    double us = 0.0;
    CHECK("predicted_us zero tile", !gd::predicted_us(ok, z, ctx, &us));
}

void check_parsers()
{
    gd::Tile t;
    gd::Trait tr;
    std::string why;
    const std::string head = "t128x128x32_w2x2x1_a32x32x16|";
    /* the dispatcher's parser: Python's int grammar, int64 range */
    CHECK("parse split_k= 2",
          gd::parse_config(head + "split_k= 2", &t, &tr, &why) && tr.split_k == 2);
    CHECK("parse split_k=1_0",
          gd::parse_config(head + "split_k=1_0", &t, &tr, &why) && tr.split_k == 10);
    CHECK("parse int64 max",
          gd::parse_config(head + "persistent_ctas=9223372036854775807", &t, &tr, &why)
              && tr.persistent_ctas == INT64_MAX);
    CHECK("parse int64 min",
          gd::parse_config(head + "persistent_ctas=-9223372036854775808", &t, &tr, &why)
              && tr.persistent_ctas == INT64_MIN);
    CHECK("parse int64 overflow",
          !gd::parse_config(head + "persistent_ctas=9223372036854775808", &t, &tr, &why)
              && why.find("out of range") != std::string::npos);
    CHECK("parse tile overflow",
          !gd::parse_config("t99999999999999999999x128x32_w2x2x1_a32x32x16|", &t, &tr, &why));
    /* the C ABI parser: the same grammar, the C int range, no Python-only lever */
    rocke_gemm_tile_spec_t ct;
    rocke_gemm_trait_spec_t ctr;
    CHECK("abi split_k= 2",
          rocke::parse_universal_config(head + "split_k= 2", &ct, &ctr, &why) && ctr.split_k == 2);
    CHECK("abi split_k=1_0",
          rocke::parse_universal_config(head + "split_k=1_0", &ct, &ctr, &why)
              && ctr.split_k == 10);
    CHECK("abi 4294967298",
          !rocke::parse_universal_config(head + "split_k=4294967298", &ct, &ctr, &why)
              && why.find("out of the int range") != std::string::npos);
    CHECK("abi tile 2^31",
          !rocke::parse_universal_config("t2147483648x128x32_w2x2x1_a32x32x16|", &ct, &ctr, &why));
    CHECK("abi python-only lever",
          !rocke::parse_universal_config(head + "sab_vec16=True", &ct, &ctr, &why)
              && why.find("implemented by the Python engine only") != std::string::npos);
    CHECK("abi python-only lever at its default",
          rocke::parse_universal_config(head + "sab_vec16=False", &ct, &ctr, &why));
    CHECK("abi vgpr_prefetch",
          rocke::parse_universal_config(
              head + "vgpr_prefetch=4,vp_unroll=1,lds_swizzle_l=3", &ct, &ctr, &why)
              && ctr.vgpr_prefetch == 4 && ctr.vp_unroll == 1 && ctr.lds_swizzle_l == 3);
    CHECK("abi waves_per_eu",
          rocke::parse_universal_config(
              head + "waves_per_eu=2,emit_sched_hints=False", &ct, &ctr, &why)
              && ctr.waves_per_eu_set && ctr.waves_per_eu == 2 && ctr.emit_sched_hints_set
              && !ctr.emit_sched_hints);
    CHECK("abi tile",
          rocke::parse_universal_config(head, &ct, &ctr, &why) && ct.tile_m == 128
              && ct.warp_tile_k == 16);
    CHECK("abi unknown", !rocke::parse_universal_config(head + "nope=1", &ct, &ctr, &why));
}

} // namespace

int main(int argc, char** argv)
{
    if(argc != 3)
    {
        std::fprintf(stderr, "usage: %s <vectors.json> <selector_models dir>\n", argv[0]);
        return 2;
    }
    std::ifstream f(argv[1], std::ios::binary);
    if(!f)
    {
        std::fprintf(stderr, "cannot read %s\n", argv[1]);
        return 1;
    }
    std::stringstream ss;
    ss << f.rdbuf();
    std::string text = ss.str();
    rocke_arena_t arena;
    if(rocke_arena_init(&arena, 0) != 0)
        return 1;
    char err[256] = {};
    const jd_val_t* root = rocke_json_parse(text.c_str(), &arena, err, sizeof err);
    if(root == nullptr)
    {
        std::fprintf(stderr, "bad vectors file: %s\n", err);
        rocke_arena_destroy(&arena);
        return 1;
    }
    check_dispatch(rocke_jget(root, "dispatch"), argv[2]);
    check_configs(rocke_jget(root, "configs"));
    check_cf32(rocke_jget(root, "cf32"));
    check_request_bounds();
    check_parsers();
    rocke_arena_destroy(&arena);
    if(g_failures)
    {
        std::fprintf(stderr, "%d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("OK\n");
    return 0;
}
