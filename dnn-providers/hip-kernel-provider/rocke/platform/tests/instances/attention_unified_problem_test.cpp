// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
/*
 * Host-only test for the C port of UnifiedAttentionProblem
 * (library/kernels/common/attention_unified.py): field defaults, the
 * @property helpers, the single problem struct shared by the scalar builders
 * and the selectors, the selectors' explicit ``arch`` argument, and the
 * problem's __post_init__ band rules on the scalar entries.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "rocke/helper_helper_rocke.instances.common.attention_unified_selectors.h"
#include "rocke/helper_rocke.helpers.attention.h"
#include "rocke/instance_attention_unified.h"

static int g_failures = 0;

#define CHECK(cond)                                                                  \
    do                                                                               \
    {                                                                                \
        if(!(cond))                                                                  \
        {                                                                            \
            fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #cond); \
            ++g_failures;                                                            \
        }                                                                            \
    } while(0)

#define CHECK_EQ_INT(got, want)                                                                   \
    do                                                                                            \
    {                                                                                             \
        int got_ = (got);                                                                         \
        int want_ = (want);                                                                       \
        if(got_ != want_)                                                                         \
        {                                                                                         \
            fprintf(stderr, "%s:%d: %s == %d, want %d\n", __FILE__, __LINE__, #got, got_, want_); \
            ++g_failures;                                                                         \
        }                                                                                         \
    } while(0)

static void test_defaults(void)
{
    rocke_unified_attention_problem_t p = rocke_unified_attention_problem_default();
    CHECK(!p.use_additive_bias);
    CHECK(!p.fp8_fnuz);
    CHECK_EQ_INT(p.target_ctas, 0);
    CHECK(!p.causal_top_left);
    CHECK_EQ_INT(p.right_bound, 0);
    CHECK_EQ_INT(p.num_cus, 120);
}

static void test_causal_and_default_mask(void)
{
    rocke_unified_attention_problem_t p = rocke_unified_attention_problem_default();

    CHECK(rocke_unified_attention_problem_causal(&p));
    CHECK(rocke_unified_attention_problem_default_mask(&p));

    p.causal_top_left = true;
    CHECK(rocke_unified_attention_problem_causal(&p));
    CHECK(!rocke_unified_attention_problem_default_mask(&p));

    p.causal_top_left = false;
    p.right_bound = -1;
    CHECK(!rocke_unified_attention_problem_causal(&p));
    CHECK(!rocke_unified_attention_problem_default_mask(&p));

    p.right_bound = 4;
    CHECK(!rocke_unified_attention_problem_causal(&p));
    CHECK(!rocke_unified_attention_problem_default_mask(&p));
}

/* Expected values computed from au.py:182-190 with total_q=100, num_seqs=3. */
static void test_total_num_q_blocks_upper_bound(void)
{
    rocke_unified_attention_problem_t p = rocke_unified_attention_problem_default();
    p.total_q = 100;
    p.num_seqs = 3;
    p.num_kv_heads = 2;

    p.num_query_heads = 2; /* nqpk=1:  block_m=16, block_q=16 -> 6 + 3 */
    CHECK_EQ_INT(rocke_unified_attention_problem_total_num_q_blocks_upper_bound(&p), 9);

    p.num_query_heads = 8; /* nqpk=4:  block_m=16, block_q=4  -> 25 + 3 */
    CHECK_EQ_INT(rocke_unified_attention_problem_total_num_q_blocks_upper_bound(&p), 28);

    p.num_query_heads = 32; /* nqpk=16: block_m=16, block_q=1 -> 100 + 3 */
    CHECK_EQ_INT(rocke_unified_attention_problem_total_num_q_blocks_upper_bound(&p), 103);

    p.num_query_heads = 40; /* nqpk=20: block_m=next_pow2(20)=32, block_q=1 */
    CHECK_EQ_INT(rocke_unified_attention_problem_total_num_q_blocks_upper_bound(&p), 103);

    p.num_query_heads = 6; /* nqpk=3:  block_m=16, block_q=5  -> 20 + 3 */
    CHECK_EQ_INT(rocke_unified_attention_problem_total_num_q_blocks_upper_bound(&p), 23);

    p.num_query_heads = 3; /* non-divisible head ratio */
    CHECK_EQ_INT(rocke_unified_attention_problem_total_num_q_blocks_upper_bound(&p), -1);
}

static void test_effective_target_ctas(void)
{
    rocke_unified_attention_problem_t p = rocke_unified_attention_problem_default();
    p.num_cus = 80;
    CHECK_EQ_INT(rocke_unified_attention_problem_effective_target_ctas(&p), 320);
    p.target_ctas = 500;
    CHECK_EQ_INT(rocke_unified_attention_problem_effective_target_ctas(&p), 500);
}

/* A bf16 d64 bs32 nqpk=8 multi-batch prefill problem: in the gfx950 combo
 * cohort, which every combo gate rejects on any other arch. */
static rocke_unified_attention_problem_t make_gfx950_combo_problem(void)
{
    rocke_unified_attention_problem_t p = rocke_unified_attention_problem_default();
    p.total_q = 2048;
    p.num_seqs = 4;
    p.num_query_heads = 64;
    p.num_kv_heads = 8;
    p.head_size = 64;
    p.block_size = 32;
    p.max_seqlen_q = 512;
    p.max_seqlen_k = 512;
    p.dtype = "bf16";
    return p;
}

/* One instance feeds both a scalar-builder helper and a selector. */
static void test_one_struct_for_builders_and_selectors(void)
{
    rocke_unified_attention_problem_t p = make_gfx950_combo_problem();
    CHECK_EQ_INT(rocke_unified_attention_problem_num_queries_per_kv(&p), 8);
    CHECK_EQ_INT(rocke_unified_attn_num_queries_per_kv(NULL, &p), 8);
    CHECK(rocke_unified_attn_select_2d_tile_size(&p, "gfx950") > 0);
}

static void test_selectors_use_explicit_arch(void)
{
    rocke_unified_attention_problem_t p = make_gfx950_combo_problem();
    rocke_attention_tiled_2d_spec_t s;

    CHECK(rocke_unified_attn_enable_combo_2d(&p, "gfx950"));
    CHECK(!rocke_unified_attn_enable_combo_2d(&p, "gfx942"));
    CHECK(!rocke_unified_attn_enable_combo_2d(&p, NULL));

    s = rocke_unified_attn_tiled_spec_from_problem(&p, "gfx950");
    CHECK(s.use_transposed_qk_32x32);
    CHECK(s.use_transposed_scalar_state);
}

/* A bf16 d128 bs16 prefill problem the scalar path admits. */
static rocke_unified_attention_problem_t make_scalar_problem(void)
{
    rocke_unified_attention_problem_t p = rocke_unified_attention_problem_default();
    p.total_q = 256;
    p.num_seqs = 2;
    p.num_query_heads = 8;
    p.num_kv_heads = 2;
    p.head_size = 128;
    p.block_size = 16;
    p.max_seqlen_q = 128;
    p.max_seqlen_k = 128;
    p.dtype = "bf16";
    return p;
}

/* The scalar kernels a problem lowers to: the 2D kernel, and the split-3D
 * segment and reduce kernels. */
typedef enum scalar_kernel_kind
{
    SCALAR_KERNEL_2D,
    SCALAR_KERNEL_3D_SEGMENT,
    SCALAR_KERNEL_3D_REDUCE
} scalar_kernel_kind_t;

static const scalar_kernel_kind_t SCALAR_KERNEL_KINDS[]
    = {SCALAR_KERNEL_2D, SCALAR_KERNEL_3D_SEGMENT, SCALAR_KERNEL_3D_REDUCE};

/* The 3D kernel's Python default segment count, which the reduce kernel takes
 * as its input count. */
#define SCALAR_SPLIT_SEGMENTS 8

/* Lowers `p` through the scalar wrapper of `kind` with a named LLVM flavor, so no
 * COMGR is needed. Returns the status, sets *produced_output when the wrapper
 * returned LLVM text (which it frees), and leaves the diagnostic in `err`. */
static rocke_status_t lower_scalar_kernel(scalar_kernel_kind_t kind,
                                          const rocke_unified_attention_problem_t* p,
                                          bool* produced_output,
                                          char* err,
                                          size_t err_cap)
{
    char* ll = NULL;
    rocke_status_t st = ROCKE_ERR_VALUE;
    switch(kind)
    {
    case SCALAR_KERNEL_2D:
        st = rocke_unified_attention_2d_scalar_lower_to_llvm(
            p, "band_rule_probe", ROCKE_LLVM_FLAVOR_LLVM20, &ll, err, err_cap);
        break;
    case SCALAR_KERNEL_3D_SEGMENT:
        st = rocke_unified_attention_3d_scalar_lower_to_llvm(
            p, NULL, SCALAR_SPLIT_SEGMENTS, ROCKE_LLVM_FLAVOR_LLVM20, &ll, err, err_cap);
        break;
    case SCALAR_KERNEL_3D_REDUCE:
        st = rocke_unified_attention_reduce_scalar_lower_to_llvm(
            p, SCALAR_SPLIT_SEGMENTS, NULL, ROCKE_LLVM_FLAVOR_LLVM20, &ll, err, err_cap);
        break;
    }
    *produced_output = ll != NULL;
    free(ll);
    return st;
}

/* Each refused band is refused by the validator, the scalar support gate and
 * every scalar lower (2D, 3D segment, reduce) with the Python ValueError text;
 * the bounds just inside are admitted and lower through every wrapper. */
static void test_band_rules_on_the_scalar_entries(void)
{
    static const struct
    {
        int right_bound;
        int sliding_window;
        const char* reason;
    } refused[] = {
        {-2, 0, "right_bound must be >= -1 (-1 = unbounded), got -2"},
        {1 << 30,
         0,
         "right_bound must be < 1073741824 (2**30): a larger bound is past every key and "
         "would overflow the i32 band arithmetic; use -1 for unbounded, got 1073741824"},
        {2147483647,
         0,
         "right_bound must be < 1073741824 (2**30): a larger bound is past every key and "
         "would overflow the i32 band arithmetic; use -1 for unbounded, got 2147483647"},
        {-1,
         1 << 30,
         "sliding_window must be < 1073741824 (2**30): a larger bound is past every key and "
         "would overflow the i32 band arithmetic; use 0 for no window, got 1073741824"},
        {-1,
         2147483647,
         "sliding_window must be < 1073741824 (2**30): a larger bound is past every key and "
         "would overflow the i32 band arithmetic; use 0 for no window, got 2147483647"},
    };
    for(size_t i = 0; i < sizeof(refused) / sizeof(refused[0]); ++i)
    {
        rocke_unified_attention_problem_t p = make_scalar_problem();
        p.right_bound = refused[i].right_bound;
        p.sliding_window = refused[i].sliding_window;
        char reason[512] = "";
        CHECK(!rocke_unified_attention_problem_validate(&p, reason, sizeof(reason)));
        CHECK(strcmp(reason, refused[i].reason) == 0);

        reason[0] = '\0';
        CHECK(!rocke_unified_attention_supports_scalar(&p, "gfx950", reason, sizeof(reason)));
        CHECK(strcmp(reason, refused[i].reason) == 0);

        for(size_t kind_index = 0;
            kind_index < sizeof(SCALAR_KERNEL_KINDS) / sizeof(SCALAR_KERNEL_KINDS[0]);
            ++kind_index)
        {
            char err[512] = "";
            bool produced_output = true;
            const rocke_status_t st = lower_scalar_kernel(
                SCALAR_KERNEL_KINDS[kind_index], &p, &produced_output, err, sizeof(err));
            CHECK(st == ROCKE_ERR_VALUE && !produced_output);
            CHECK(strcmp(err, refused[i].reason) == 0);
        }
    }

    rocke_unified_attention_problem_t p = make_scalar_problem();
    p.right_bound = (1 << 30) - 1;
    p.sliding_window = (1 << 30) - 1;
    char reason[512] = "";
    CHECK(rocke_unified_attention_problem_validate(&p, reason, sizeof(reason)));
    for(size_t kind_index = 0;
        kind_index < sizeof(SCALAR_KERNEL_KINDS) / sizeof(SCALAR_KERNEL_KINDS[0]);
        ++kind_index)
    {
        char err[512] = "";
        bool produced_output = false;
        const rocke_status_t st = lower_scalar_kernel(
            SCALAR_KERNEL_KINDS[kind_index], &p, &produced_output, err, sizeof(err));
        CHECK(st == ROCKE_OK && produced_output);
    }
    p.right_bound = -1;
    CHECK(rocke_unified_attention_problem_validate(&p, reason, sizeof(reason)));
}

static void test_next_power_of_2_bound(void)
{
    rocke_attention_2d_config_t cfg;
    rocke_attention_3d_config_t attn;
    rocke_attention_3d_config_t reduce;
    rocke_unified_attention_problem_t p = rocke_unified_attention_problem_default();

    CHECK_EQ_INT(rocke_attention_next_power_of_2(0), 1);
    CHECK_EQ_INT(rocke_attention_next_power_of_2(17), 32);
    CHECK_EQ_INT(rocke_attention_next_power_of_2(1 << 30), 1 << 30);
    CHECK_EQ_INT(rocke_attention_next_power_of_2((1 << 30) + 1), 0);
    CHECK_EQ_INT(rocke_attention_next_power_of_2(0x7FFFFFFF), 0);

    /* A query/KV head ratio past 2^30 has no int block_m: rejected, not a hang. */
    p.total_q = 4;
    p.num_seqs = 1;
    p.num_kv_heads = 1;
    p.num_query_heads = (1 << 30) + 1;
    CHECK_EQ_INT(rocke_unified_attention_problem_total_num_q_blocks_upper_bound(&p), -1);
    CHECK(rocke_unified_attention_problem_select_path(&p) == NULL);
    CHECK(!rocke_unified_attention_problem_select_2d(&p, &cfg));
    CHECK(!rocke_unified_attention_problem_select_3d(&p, &attn, &reduce));
    CHECK(!rocke_attention_select_2d_config(16, 64, 0, true, 1, 64, (1 << 30) + 1, 1, &cfg));

    /* A segment count past 128 still clamps to 128. */
    CHECK(rocke_attention_select_3d_config(64, 16, 2, 4096, 0x7FFFFFFF, 1, &attn, &reduce));
    CHECK_EQ_INT(attn.num_segments_per_seq, 128);
}

int main(void)
{
    test_defaults();
    test_causal_and_default_mask();
    test_total_num_q_blocks_upper_bound();
    test_effective_target_ctas();
    test_one_struct_for_builders_and_selectors();
    test_selectors_use_explicit_arch();
    test_next_power_of_2_bound();
    test_band_rules_on_the_scalar_entries();

    if(g_failures != 0)
    {
        fprintf(stderr, "%d check(s) failed\n", g_failures);
        return 1;
    }
    printf("attention_unified_problem: all checks passed\n");
    return 0;
}
