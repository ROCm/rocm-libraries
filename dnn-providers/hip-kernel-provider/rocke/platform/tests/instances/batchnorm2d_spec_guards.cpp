// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
/*
 * Host-only spec-validation test for batchnorm2d: every refusal of
 * rocke_batchnorm2d_is_valid_spec and rocke_batchnorm2d_is_valid_split_spec,
 * with its reason string. The byte-identity gate only compares specs both
 * engines accept, so it cannot see an accept/reject or reason-text drift.
 *
 * It also checks the grid helpers refuse a channel count the kernel would not
 * cover exactly (TestBatchNorm2DGrid on the Python side), and that the
 * batchnorm2d and layernorm2d lower_to_llvm entry points report an error,
 * rather than reading and freeing an uninitialised builder, when the kernel
 * name does not fit the builder's name buffer.
 *
 * The cases mirror SPEC_REFUSALS / SPLIT_SPEC_REFUSALS in
 * tests/dispatch/dispatch_tests/batchnorm/test_batchnorm.py case for case:
 * each reason below is the one batchnorm2d.is_valid_spec /
 * is_valid_split_spec returns for the same spec. The Python-only field-type
 * refusals have no twin here: the C struct's fields are typed.
 */
#include <stdio.h>
#include <string.h>

#include <functional>
#include <string>
#include <vector>

#include "rocke/instance_batchnorm2d.h"
#include "rocke/instance_layernorm2d.h"

namespace
{

int g_failures = 0;

template <class Spec>
struct Case
{
    const char* label;
    const char* arch;
    std::function<void(Spec&)> mutate;
    const char* reason; /* "" => must be accepted */
    bool substring; /* reason is a prefix/substring (validate_io set order, arch list) */
};

template <class Spec, class Validate>
void run(const char* table,
         const Spec& base,
         const std::vector<Case<Spec>>& cases,
         Validate validate)
{
    for(const auto& c : cases)
    {
        Spec s = base;
        c.mutate(s);
        char why[512] = "unset";
        bool ok = validate(&s, c.arch, why, sizeof why);
        bool want_ok = c.reason[0] == '\0';
        bool text_ok = want_ok ? why[0] == '\0'
                               : (c.substring ? strstr(why, c.reason) != nullptr
                                              : strcmp(why, c.reason) == 0);
        if(ok != want_ok || !text_ok)
        {
            fprintf(stderr,
                    "FAIL %s/%s: ok=%d (want %d) reason '%s' (want '%s')\n",
                    table,
                    c.label,
                    ok,
                    want_ok,
                    why,
                    c.reason);
            ++g_failures;
        }
    }
}

} // namespace

int main()
{
    using S = rocke_batchnorm2d_spec_t;
    S base = rocke_batchnorm2d_spec_default();
    base.n = 2;
    base.c = 8;
    base.h = 16;
    base.w = 16;
    base.block_size = 64;
    base.vec = 2;

    const std::vector<Case<S>> spec_cases = {
        {"accepted", "gfx950", [](S&) {}, "", false},
        {"nonpositive", "gfx950", [](S& s) { s.n = 0; }, "n, c, h, w must all be positive", false},
        {"i32 bound",
         "gfx950",
         [](S& s) {
             s.n = 1024;
             s.c = 1024;
             s.h = 64;
             s.w = 64;
         },
         "n*c*h*w 4294967296 > 2**31-1; i32 addressing would wrap",
         false},
        {"static n cap",
         "gfx950",
         [](S& s) { s.n = 129; },
         "n 129 > 128: the static kernel unrolls the N-loop at build time (code size grows "
         "linearly with n); use dynamic=True for a larger batch",
         false},
        {"static n cap, dynamic exempt",
         "gfx950",
         [](S& s) {
             s.n = 129;
             s.dynamic = true;
         },
         "",
         false},
        {"i32 bound, dynamic exempt",
         "gfx950",
         [](S& s) {
             s.n = 1024;
             s.c = 1024;
             s.h = 64;
             s.w = 64;
             s.dynamic = true;
         },
         "",
         false},
        {"one value per channel, training",
         "gfx950",
         [](S& s) {
             s.n = 1;
             s.h = 1;
             s.w = 1;
         },
         "training needs more than one value per channel (n*h*w == 1): the unbiased running "
         "variance divides by n*h*w - 1",
         false},
        {"one value per channel, inference",
         "gfx950",
         [](S& s) {
             s.n = 1;
             s.h = 1;
             s.w = 1;
             s.training = false;
         },
         "",
         false},
        {"save stats in inference",
         "gfx950",
         [](S& s) {
             s.training = false;
             s.save_mean_invstd = true;
         },
         "save_mean_invstd requires training=True (inference has no batch mean/var to save)",
         false},
        {"cpb 0",
         "gfx950",
         [](S& s) { s.channels_per_block = 0; },
         "channels_per_block must be positive",
         false},
        {"cpb not dividing c",
         "gfx950",
         [](S& s) { s.channels_per_block = 3; },
         "c 8 not divisible by channels_per_block 3",
         false},
        {"cpb not dividing c, dynamic",
         "gfx950",
         [](S& s) {
             s.channels_per_block = 3;
             s.dynamic = true;
         },
         "",
         false},
        {"ng 0", "gfx950", [](S& s) { s.n_groups = 0; }, "n_groups must be positive", false},
        {"ng not dividing block",
         "gfx950",
         [](S& s) { s.n_groups = 3; },
         "block_size 64 not divisible by n_groups 3",
         false},
        {"ng not dividing n",
         "gfx950",
         [](S& s) { s.n_groups = 4; },
         "n 2 not divisible by n_groups 4",
         false},
        {"fast_reduce in inference",
         "gfx950",
         [](S& s) {
             s.training = false;
             s.fast_reduce = true;
         },
         "fast_reduce requires training=True (inference has no reduction to speed up)",
         false},
        {"wave 0",
         "gfx950",
         [](S& s) { s.wave_size = 0; },
         "wave_size 0 must be a positive power of two",
         false},
        {"wave 48",
         "gfx950",
         [](S& s) { s.wave_size = 48; },
         "wave_size 48 must be a positive power of two",
         false},
        {"wave64 on wave32",
         "gfx1100",
         [](S& s) { s.wave_size = 64; },
         "wave_size 64 does not match gfx1100's real wave size 32",
         false},
        {"wave32 on wave32", "gfx1100", [](S& s) { s.wave_size = 32; }, "", false},
        {"fast_reduce partial wave",
         "gfx950",
         [](S& s) {
             s.block_size = 96;
             s.fast_reduce = true;
         },
         "fast_reduce requires block_size 96 divisible by wave_size 64",
         false},
        {"block outside set",
         "gfx950",
         [](S& s) { s.block_size = 32; },
         "block_size 32 not in",
         true},
        {"unknown arch", "gfx000", [](S&) {}, "unknown gfx target 'gfx000'", true},
    };
    run("spec", base, spec_cases, rocke_batchnorm2d_is_valid_spec);

    using T = rocke_batchnorm2d_split_spec_t;
    T sbase = rocke_batchnorm2d_split_spec_default();
    sbase.n = 1;
    sbase.c = 16;
    sbase.h = 32;
    sbase.w = 32;
    sbase.split_hw = 4;
    sbase.block_size = 64;
    sbase.vec = 2;

    const std::vector<Case<T>> split_cases = {
        {"accepted", "gfx950", [](T&) {}, "", false},
        {"i32 bound",
         "gfx950",
         [](T& s) {
             s.c = 1024;
             s.h = 2048;
             s.w = 2048;
         },
         "n*c*h*w 4294967296 > 2**31-1; i32 addressing would wrap",
         false},
        {"static n cap",
         "gfx950",
         [](T& s) { s.n = 129; },
         "n 129 > 128: the static kernel unrolls the N-loop at build time (code size grows "
         "linearly with n); use dynamic=True for a larger batch",
         false},
        {"one value per channel",
         "gfx950",
         [](T& s) {
             s.h = 1;
             s.w = 1;
         },
         "training needs more than one value per channel (n*h*w == 1): the unbiased running "
         "variance divides by n*h*w - 1",
         false},
        {"split_hw 1",
         "gfx950",
         [](T& s) { s.split_hw = 1; },
         "split_hw must be > 1 (use the single-kernel path otherwise)",
         false},
        {"cpb not dividing c",
         "gfx950",
         [](T& s) { s.channels_per_block = 3; },
         "c 16 not divisible by channels_per_block 3",
         false},
        {"split_hw over block",
         "gfx950",
         [](T& s) { s.split_hw = 128; },
         "split_hw 128 > block_size 64: the combine kernel gives each thread at most one "
         "workspace slot",
         false},
        {"wave64 on wave32",
         "gfx1100",
         [](T& s) { s.wave_size = 64; },
         "wave_size 64 does not match gfx1100's real wave size 32",
         false},
        {"fast_reduce partial wave",
         "gfx950",
         [](T& s) {
             s.block_size = 96;
             s.fast_reduce = true;
         },
         "fast_reduce requires block_size 96 divisible by wave_size 64",
         false},
    };
    run("split", sbase, split_cases, rocke_batchnorm2d_is_valid_split_spec);

    /* Grids: refuse a channel count the kernel would not cover exactly. */
    {
        int g[3] = {0, 0, 0};
        S st = base;
        st.channels_per_block = 2;
        if(rocke_batchnorm2d_grid(8, &st, g) != ROCKE_OK || g[0] != 4)
        {
            fprintf(stderr, "FAIL grid: static c == spec.c\n");
            ++g_failures;
        }
        for(int bad : {16, 0, -8, 7})
        {
            if(rocke_batchnorm2d_grid(bad, &st, g) != ROCKE_ERR_VALUE)
            {
                fprintf(stderr, "FAIL grid: static c %d accepted\n", bad);
                ++g_failures;
            }
        }
        S dyn = base;
        dyn.channels_per_block = 4;
        dyn.dynamic = true;
        if(rocke_batchnorm2d_grid(64, &dyn, g) != ROCKE_OK || g[0] != 16)
        {
            fprintf(stderr, "FAIL grid: dynamic c 64\n");
            ++g_failures;
        }
        if(rocke_batchnorm2d_grid(6, &dyn, g) != ROCKE_ERR_VALUE)
        {
            fprintf(stderr, "FAIL grid: dynamic c 6 accepted with cpb 4\n");
            ++g_failures;
        }
        if(rocke_batchnorm2d_reduce_partial_grid(16, &sbase, g) != ROCKE_OK || g[0] != 16
           || g[1] != 4 || rocke_batchnorm2d_combine_apply_grid(16, &sbase, g) != ROCKE_OK
           || rocke_batchnorm2d_reduce_partial_grid(32, &sbase, g) != ROCKE_ERR_VALUE
           || rocke_batchnorm2d_combine_apply_grid(32, &sbase, g) != ROCKE_ERR_VALUE)
        {
            fprintf(stderr, "FAIL grid: split grids\n");
            ++g_failures;
        }
    }

    /* lower_to_llvm with a kernel name past the 256-byte buffer: the build
     * fails before the builder is initialised; the entry must still return
     * an error status and message, not touch an uninitialised builder. */
    {
        static const std::string long_name(300, 'x');
        char err[256] = "";
        char* ll = NULL;
        S bn = base;
        bn.name = long_name.c_str();
        rocke_status_t st = rocke_batchnorm2d_lower_to_llvm(
            &bn, "gfx950", ROCKE_LLVM_FLAVOR_LLVM20, &ll, err, sizeof err);
        if(st == ROCKE_OK || ll != NULL)
        {
            fprintf(stderr, "FAIL batchnorm2d lower_to_llvm accepted an over-long name\n");
            ++g_failures;
        }
        rocke_layernorm2d_spec_t ln = rocke_layernorm2d_spec_default();
        ln.n_per_block = 4096;
        ln.name = long_name.c_str();
        err[0] = '\0';
        st = rocke_layernorm2d_lower_to_llvm(
            &ln, "gfx950", ROCKE_LLVM_FLAVOR_LLVM20, &ll, err, sizeof err);
        if(st == ROCKE_OK || ll != NULL)
        {
            fprintf(stderr, "FAIL layernorm2d lower_to_llvm accepted an over-long name\n");
            ++g_failures;
        }
    }

    if(g_failures != 0)
    {
        fprintf(stderr, "%d failure(s)\n", g_failures);
        return 1;
    }
    printf("OK\n");
    return 0;
}
