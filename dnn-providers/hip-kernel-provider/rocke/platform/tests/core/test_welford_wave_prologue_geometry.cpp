// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
/*
 * tests/core/test_welford_wave_prologue_geometry.cpp --
 * rocke_welford_block_reduce_stable_wave_prologue refuses a wave_size that is
 * not a positive power of two and a block_size that is not a whole number (at
 * least one) of waves, with the Python helper's texts
 * (tests/test_welford_wave_prologue_geometry.py pins the Python side). A
 * wave_size of 0 passes a bare power-of-two test and would otherwise divide by
 * zero computing num_warps.
 */
#include <cstdio>
#include <cstring>
#include <string>

#include "rocke/error_boundary.hpp"
#include "rocke/ir.h"

extern "C" {
#include "rocke/helper_rocke.helpers.reduction.h"
#include "rocke/helper_rocke.helpers.tensor_view.h"
}

namespace
{

int failures = 0;

void expect(bool ok, const std::string& what)
{
    if(!ok)
    {
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
        ++failures;
    }
}

/* Run the helper for one geometry; return "" on success, else the builder's
 * sticky error message. */
std::string run(int block_size, int wave_size)
{
    rocke_ir_builder_t b = {};
    std::string err;
    if(rocke_ir_builder_init(&b, "welford_wave_prologue_geometry") != ROCKE_OK)
    {
        return "builder init failed";
    }
    rocke_value_t* res = ckc::guard_builder(&b, [&]() -> rocke_value_t* {
        rocke_value_t* v = rocke_b_const_f32(&b, 1.0);
        rocke_value_t* tid = rocke_b_thread_id_x(&b);
        int shape[1] = {block_size > 0 ? block_size : 1};
        rocke_tensor_view_t lm, l2, lc;
        rocke_make_lds_view(&b, &lm, rocke_f32(), shape, 1, "lds_mean", NULL);
        rocke_make_lds_view(&b, &l2, rocke_f32(), shape, 1, "lds_m2", NULL);
        rocke_make_lds_view(&b, &lc, rocke_f32(), shape, 1, "lds_count", NULL);
        rocke_value_t* mean = NULL;
        rocke_value_t* var = NULL;
        if(!rocke_welford_block_reduce_stable_wave_prologue(
               &b, v, v, v, lm.base, l2.base, lc.base, tid, block_size, wave_size, &mean, &var))
        {
            return NULL;
        }
        return (mean != NULL && var != NULL) ? mean : NULL;
    });
    if(res == NULL)
    {
        const char* m = rocke_ir_builder_error(&b);
        err = (m != NULL && m[0] != '\0') ? m : "failed without a message";
    }
    rocke_ir_builder_free(&b);
    return err;
}

/* The older wave-prologue reduction refuses the same geometries; return its
 * sticky error for one (block_size, wave_size) ("" on success). */
std::string run_block_lds(int block_size, int wave_size)
{
    rocke_ir_builder_t b = {};
    std::string err;
    if(rocke_ir_builder_init(&b, "warp_xor_reduce_wave_size") != ROCKE_OK)
    {
        return "builder init failed";
    }
    rocke_value_t* res = ckc::guard_builder(&b, [&]() -> rocke_value_t* {
        int shape[1] = {block_size > 0 ? block_size : 1};
        rocke_tensor_view_t lds;
        rocke_make_lds_view(&b, &lds, rocke_f32(), shape, 1, "lds", NULL);
        return rocke_block_lds_reduce_with_wave_prologue(&b,
                                                         rocke_b_const_f32(&b, 1.0),
                                                         lds.base,
                                                         rocke_b_thread_id_x(&b),
                                                         block_size,
                                                         ROCKE_REDUCE_SUM,
                                                         wave_size);
    });
    if(res == NULL)
    {
        const char* m = rocke_ir_builder_error(&b);
        err = (m != NULL && m[0] != '\0') ? m : "failed without a message";
    }
    rocke_ir_builder_free(&b);
    return err;
}

void expect_refused(int block_size, int wave_size, const char* want)
{
    std::string got = run(block_size, wave_size);
    expect(got.find(want) != std::string::npos,
           "block " + std::to_string(block_size) + " wave " + std::to_string(wave_size)
               + ": error '" + got + "' lacks '" + want + "'");
}

} // namespace

int main()
{
    expect_refused(256, 0, "wave_size 0 must be positive");
    expect_refused(256, -64, "wave_size -64 must be positive");
    expect_refused(192, 48, "wave_size 48 is not a power of two");
    expect_refused(32, 64, "block_size 32 is smaller than wave_size 64");
    expect_refused(96, 64, "block_size 96 is not a multiple of wave_size 64");

    {
        struct Case
        {
            int block, wave;
            const char* want;
        };
        const Case bad[] = {
            {256, 0, "wave_size 0 must be positive"},
            {256, -32, "wave_size -32 must be positive"},
            {192, 48, "wave_size 48 is not a power of two"},
            {32, 64, "block_size 32 is smaller than wave_size 64"},
            {96, 64, "block_size 96 is not a multiple of wave_size 64"},
        };
        for(const auto& c : bad)
        {
            std::string got = run_block_lds(c.block, c.wave);
            expect(got.find(c.want) != std::string::npos,
                   "block_lds block " + std::to_string(c.block) + " wave " + std::to_string(c.wave)
                       + ": error '" + got + "' lacks '" + c.want + "'");
        }
    }
    expect(run_block_lds(256, 64).empty(), "block_lds 256/64 refused");
    expect(run_block_lds(96, 32).empty(), "block_lds 96/32 refused");

    const int ok_cases[][2] = {{64, 64}, {256, 64}, {32, 32}, {96, 32}};
    for(const auto& c : ok_cases)
    {
        std::string got = run(c[0], c[1]);
        expect(got.empty(),
               "block " + std::to_string(c[0]) + " wave " + std::to_string(c[1])
                   + " refused: " + got);
    }

    if(failures != 0)
    {
        std::fprintf(stderr, "%d failure(s)\n", failures);
        return 1;
    }
    std::printf("OK\n");
    return 0;
}
