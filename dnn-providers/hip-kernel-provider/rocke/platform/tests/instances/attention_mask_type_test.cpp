// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
/*
 * Host-only test for the C port of the band's spec checks
 * (library/kernels/common/attention_mask_type.py, twin of
 * library/tests/test_attention_band_helpers.py): the right-bound check and its
 * messages, the kernel-name parts, and the op counts the tiled band's IR
 * helpers (rocke_tiled_band_*) emit for each band kind (nothing extra for the
 * causal band). Their exact IR is pinned by the gfx942 / gfx950 tiled attention
 * parity pairs.
 */
#include <stdio.h>
#include <string.h>

#include "rocke/helper_rocke.helpers.attention_band.h"
#include "rocke/helper_rocke.instances.common.attention_mask_type.h"
#include "rocke/ir.h"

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

#define CHECK_EQ_STR(got, want)                           \
    do                                                    \
    {                                                     \
        const char* got_ = (got);                         \
        const char* want_ = (want);                       \
        if(strcmp(got_, want_) != 0)                      \
        {                                                 \
            fprintf(stderr,                               \
                    "%s:%d: %s == \"%s\", want \"%s\"\n", \
                    __FILE__,                             \
                    __LINE__,                             \
                    #got,                                 \
                    got_,                                 \
                    want_);                               \
            ++g_failures;                                 \
        }                                                 \
    } while(0)

static void test_check_right_bound(void)
{
    char why[160];
    CHECK(rocke_attn_check_right_bound(0, true, true, why, sizeof(why)));
    CHECK(rocke_attn_check_right_bound(-1, false, false, why, sizeof(why)));
    CHECK(rocke_attn_check_right_bound(7, false, false, why, sizeof(why)));
    CHECK(!rocke_attn_check_right_bound(-2, false, false, why, sizeof(why)));
    CHECK_EQ_STR(why, "right_bound must be >= -1 (-1 = unbounded), got -2");
    CHECK(!rocke_attn_check_right_bound(3, true, false, why, sizeof(why)));
    CHECK_EQ_STR(why,
                 "right_bound != 0 is incompatible with use_alibi / use_qq_bias "
                 "(their offsets are defined on the causal diagonal)");
    CHECK(!rocke_attn_check_right_bound(-1, false, true, NULL, 0));
}

static void test_name_parts(void)
{
    char buf[16];
    CHECK_EQ_STR(rocke_attn_right_bound_tag(0, buf, sizeof(buf)), "");
    CHECK_EQ_STR(rocke_attn_right_bound_tag(-1, buf, sizeof(buf)), "rbu");
    CHECK_EQ_STR(rocke_attn_right_bound_tag(16, buf, sizeof(buf)), "rb16");

    rocke_attn_band_name_parts_t parts = rocke_attn_tiled_band_name_parts(false, 0);
    CHECK_EQ_STR(parts.tl, "");
    CHECK_EQ_STR(parts.rb, "");
    parts = rocke_attn_tiled_band_name_parts(true, -1);
    CHECK_EQ_STR(parts.tl, "tl");
    CHECK_EQ_STR(parts.rb, "rbu");
    parts = rocke_attn_tiled_band_name_parts(false, 5);
    CHECK_EQ_STR(parts.tl, "");
    CHECK_EQ_STR(parts.rb, "rb5");
}

static int num_ops(const rocke_ir_builder_t* b)
{
    return b->region_stack[b->region_depth - 1]->num_ops;
}

/* Ops the tiled band helpers emit per band kind: causal (0), lookahead (R > 0)
 * and unbounded (-1). A lookahead adds one const + one add to every limit. */
static void test_band_mask_op_counts(void)
{
    const int bounds[] = {0, 4, -1};
    for(size_t i = 0; i < sizeof(bounds) / sizeof(bounds[0]); ++i)
    {
        const int rb = bounds[i];
        rocke_ir_builder_t b;
        CHECK(rocke_ir_builder_init(&b, "band") == ROCKE_OK);
        rocke_value_t* x = rocke_b_param(&b, "x", rocke_i32(), NULL);
        rocke_value_t* y = rocke_b_param(&b, "y", rocke_i32(), NULL);
        rocke_value_t* z = rocke_b_param(&b, "z", rocke_i32(), NULL);
        rocke_tiled_band_t m;
        CHECK(rocke_tiled_band_init(&m, &b, rb, NULL) == ROCKE_OK);
        const int extra = rb > 0 ? 2 : 0;

        int n = num_ops(&b);
        rocke_value_t* lim = rocke_tiled_band_upper_lim(&m, x);
        CHECK((lim == x) == (rb <= 0));
        CHECK(num_ops(&b) - n == extra);

        n = num_ops(&b);
        rocke_value_t* ok = rocke_tiled_band_upper_ok(&m, y, x);
        CHECK((ok == NULL) == (rb < 0));
        CHECK(num_ops(&b) - n == (rb < 0 ? 0 : 1 + extra));

        rocke_value_t* row_ok = rocke_b_cmp_le(&b, x, z);
        n = num_ops(&b);
        CHECK(rocke_tiled_band_row_mask(&m, row_ok, ok, row_ok) != NULL);
        CHECK(num_ops(&b) - n == (ok == NULL ? 1 : 2));

        n = num_ops(&b);
        rocke_value_t* msp = rocke_tiled_band_max_prefix_len(&m, x, y, 3, z);
        CHECK((msp == z) == (rb < 0));
        CHECK(num_ops(&b) - n == (rb < 0 ? 0 : 5));

        n = num_ops(&b);
        CHECK(rocke_tiled_band_last_key(&m, x, y, z) != NULL);
        CHECK(num_ops(&b) - n == (rb < 0 ? 2 : 1 + extra));

        n = num_ops(&b);
        rocke_value_t* tail = rocke_tiled_band_valid_tail(&m, x, z);
        CHECK((tail == z) == (rb < 0));
        CHECK(num_ops(&b) - n == (rb < 0 ? 0 : 2 + extra));

        CHECK(rocke_ir_builder_ok(&b));
        rocke_ir_builder_free(&b);
    }
}

static void test_diagonal_offset(void)
{
    rocke_ir_builder_t b;
    CHECK(rocke_ir_builder_init(&b, "diag") == ROCKE_OK);
    rocke_value_t* kv = rocke_b_param(&b, "kv", rocke_i32(), NULL);
    rocke_value_t* q = rocke_b_param(&b, "q", rocke_i32(), NULL);
    CHECK(rocke_attn_diagonal_offset(&b, false, kv, q) != NULL);
    CHECK(rocke_attn_diagonal_offset(&b, true, kv, q) != NULL);
    CHECK(rocke_ir_builder_ok(&b));
    rocke_ir_builder_free(&b);
}

int main(void)
{
    test_check_right_bound();
    test_name_parts();
    test_band_mask_op_counts();
    test_diagonal_offset();
    if(g_failures != 0)
    {
        fprintf(stderr, "%d failure(s)\n", g_failures);
        return 1;
    }
    printf("attention_mask_type: OK\n");
    return 0;
}
