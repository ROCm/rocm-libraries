// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
/*
 * test_lds_pool_64bit.cpp -- the LDS pool layout of the C++ LLVM lowerer is 64-bit.
 *
 * Python's ints do not wrap, so a kernel that allocates 2**30-element f32
 * buffers (4 GiB each) lowers to a pool of N * 2**32 bytes with the later
 * allocations at byte offsets past 2**32. The lowerer used to keep sizes,
 * offsets and the pool size in `int`: the second buffer then landed at offset 0
 * (no base GEP) and the pool global read as a wrapped or negative size. The
 * expected text is what Python's `_compute_smem_layout` and lowerer produce for the
 * same kernel (all buffers live at once, so they pack end to end), generated into
 * lds_pool_expected.inc by gen_lowerer_fixtures.py.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "rocke/checked_arith.h"
#include "rocke/exact_int.h"
#include "rocke/ir.h"
#include "rocke/lower_llvm.h"

static int failures = 0;

static void check(bool ok, const char* what)
{
    if(!ok)
    {
        fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}

/* `count` simultaneously-live f32 buffers, buffer i of elems[i] elements (zero
 * or negative included): each is stored to and loaded back, so every one is
 * used and none can share a slot. */
static char* lower(int count, const int* elems, const char* arch)
{
    rocke_ir_builder_t b;
    char* text = NULL;
    if(rocke_ir_builder_init(&b, "lds_pool_64bit") != ROCKE_OK)
        return NULL;
    rocke_value_t* tid = rocke_b_thread_id_x(&b);
    rocke_value_t* one = rocke_b_const_f32(&b, 1.0);
    rocke_value_t* bufs[4] = {NULL, NULL, NULL, NULL};
    for(int i = 0; i < count; i++)
    {
        int dims[1] = {elems[i]};
        char name[16];
        snprintf(name, sizeof name, "buf%d", i);
        bufs[i] = rocke_b_smem_alloc(&b, rocke_f32(), dims, 1, name);
        rocke_value_t* idx[1] = {tid};
        rocke_b_smem_store_vN_f32(&b, bufs[i], idx, 1, one, 1);
    }
    rocke_b_sync(&b);
    for(int i = 0; i < count; i++)
    {
        rocke_value_t* idx[1] = {tid};
        (void)rocke_b_smem_load_vN_f32(&b, bufs[i], idx, 1, 1);
    }
    rocke_b_ret(&b);
    if(rocke_ir_builder_ok(&b))
    {
        rocke_kernel_def_t* k = rocke_ir_builder_kernel(&b);
        if(rocke_lower_kernel_to_llvm(k, ROCKE_LLVM_FLAVOR_AUTO, arch, &text) != ROCKE_OK)
            text = NULL;
    }
    rocke_ir_builder_free(&b);
    return text;
}

static void check_pool_dims(int count,
                            const int* elems,
                            const char* pool_decl,
                            const char* last_offset,
                            bool allow_negative)
{
    char* ll = lower(count, elems, "gfx942");
    check(ll != NULL, "lower the pool kernel");
    if(!ll)
        return;
    check(strstr(ll, pool_decl) != NULL, pool_decl);
    if(last_offset != NULL)
    {
        char want[64];
        snprintf(want, sizeof want, ", i32 %s", last_offset);
        check(strstr(ll, want) != NULL, want);
    }
    check(strstr(ll, "x i8] poison") != NULL, "a pool global is emitted");
    if(!allow_negative)
        check(strstr(ll, "[-") == NULL, "no negative array size");
    free(ll);
}

/* The pool global and the offset of the last buffer for each case are what the
 * PYTHON lowerer emits for the same kernel (lds_pool_expected.inc, written by
 * gen_lowerer_fixtures.py; refresh it there, not by hand). */
static void check_pool_cases(void)
{
    static const struct
    {
        const char* label;
        int count;
        int elems[4];
        const char* pool_decl;
        const char* last_offset;
    } cases[] = {
#include "lds_pool_expected.inc"
    };
    for(const auto& c : cases)
    {
        fprintf(stderr, "case: %s\n", c.label);
        bool negative = false;
        for(int i = 0; i < c.count; ++i)
            negative |= c.elems[i] < 0;
        check_pool_dims(c.count, c.elems, c.pool_decl, c.last_offset, negative);
    }
}

/* rocke/checked_arith.h: the portable replacement of __builtin_*_overflow. */
static void check_checked_arith(void)
{
    int64_t r = 0;
    check(!rocke_add_overflow_i64(INT64_MAX - 1, 1, &r) && r == INT64_MAX, "add to MAX");
    check(rocke_add_overflow_i64(INT64_MAX, 1, &r), "add past MAX");
    check(!rocke_add_overflow_i64(INT64_MIN + 1, -1, &r) && r == INT64_MIN, "add to MIN");
    check(rocke_add_overflow_i64(INT64_MIN, -1, &r), "add past MIN");
    check(!rocke_add_overflow_i64(INT64_MAX, INT64_MIN, &r) && r == -1, "add opposite extremes");
    check(!rocke_mul_overflow_i64(INT64_MAX, 1, &r) && r == INT64_MAX, "mul by 1");
    check(!rocke_mul_overflow_i64(INT64_MIN, 1, &r) && r == INT64_MIN, "MIN times 1");
    check(rocke_mul_overflow_i64(INT64_MIN, -1, &r), "MIN times -1");
    check(rocke_mul_overflow_i64(-1, INT64_MIN, &r), "-1 times MIN");
    check(!rocke_mul_overflow_i64(0, INT64_MIN, &r) && r == 0, "0 times MIN");
    check(!rocke_mul_overflow_i64(3037000499LL, 3037000499LL, &r) && r == 9223372030926249001LL,
          "largest square");
    check(rocke_mul_overflow_i64(3037000500LL, 3037000500LL, &r), "square past MAX");
    check(!rocke_mul_overflow_i64(-3037000499LL, 3037000499LL, &r), "negative square in range");
    check(!rocke_mul_overflow_i64(INT64_MIN / 2, 2, &r) && r == INT64_MIN, "MIN/2 times 2");
    check(rocke_mul_overflow_i64(INT64_MIN / 2 - 1, 2, &r), "past MIN");
    check(!rocke_mul_overflow_i64(-3, -3074457345618258602LL, &r) && r == 9223372036854775806LL,
          "negative pair in range");
    check(rocke_mul_overflow_i64(-3, -3074457345618258603LL, &r), "negative pair past MAX");
    check(rocke_mul_overflow_i64(-4611686018427387904LL, -2, &r), "2**62 pair past MAX");
}

/* rocke/exact_int.h (the portable replacement of __int128) and the clamped
 * four-int product: decimal text, sign handling and carries at the extremes,
 * and, where the compiler has __int128, a random cross-check against it. */
static void check_exact_int(void)
{
    using namespace rocke_exact;
    char buf[48];
    check(strcmp(to_str(from_i64(0), buf), "0") == 0, "0 prints");
    check(strcmp(to_str(from_i64(INT64_MIN), buf), "-9223372036854775808") == 0,
          "INT64_MIN prints");
    /* (2**31-1)**4 = 21267647892944572736998860269687930881 (a 124-bit product) */
    I128 p = from_i64(2147483647LL);
    for(int i = 0; i < 3; ++i)
        p = mul(p, 2147483647LL);
    check(strcmp(to_str(p, buf), "21267647892944572736998860269687930881") == 0, "(2**31-1)**4");
    I128 n = mul(p, -1);
    check(strcmp(to_str(n, buf), "-21267647892944572736998860269687930881") == 0, "its negation");
    check(cmp(n, p) < 0 && cmp(p, n) > 0 && cmp(p, p) == 0, "order");
    check(cmp(from_i64(0), mul(from_i64(0), -5)) == 0, "negative zero is zero");
    check(strcmp(to_str(add(p, n), buf), "0") == 0, "p + (-p) is 0");
    check(strcmp(to_str(add(from_i64(-3), from_i64(5)), buf), "2") == 0, "-3 + 5");
    check(strcmp(to_str(add(from_i64(3), from_i64(-5)), buf), "-2") == 0, "3 + -5");
    check(cmp(mul(from_i64(INT64_MAX), 4), from_i64(INT64_MAX)) > 0, "past 64 bits still compares");
    bool in_range = true;
    check(rocke_product4_clamped_i32(2, 3, 4, 5, &in_range) == 120 && in_range, "small product");
    check(rocke_product4_clamped_i32(INT32_MAX, INT32_MAX, INT32_MAX, 2, &in_range) == INT32_MAX
              && !in_range,
          "huge positive product clamps");
    check(rocke_product4_clamped_i32(INT32_MIN, INT32_MAX, INT32_MAX, INT32_MAX, &in_range)
                  == INT32_MIN
              && !in_range,
          "huge negative product clamps by the true sign");
    check(rocke_product4_clamped_i32(INT32_MIN, INT32_MIN, INT32_MAX, INT32_MIN, &in_range)
                  == INT32_MIN
              && !in_range,
          "three negatives clamp negative");
    check(rocke_product4_clamped_i32(0, INT32_MAX, INT32_MAX, INT32_MAX, &in_range) == 0
              && in_range,
          "a zero factor is 0");
    check(rocke_product4_clamped_i32(65536, 32768, 1, 1, &in_range) == INT32_MAX && !in_range,
          "2**31 is past int");
#ifdef __SIZEOF_INT128__
    uint64_t x = 88172645463325252ull;
    for(int i = 0; i < 20000; ++i)
    {
        int64_t v[4];
        for(int k = 0; k < 4; ++k)
        {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            v[k]
                = (int32_t)(x >> ((i + k) % 3 == 0 ? 20 : 3)); /* mixes small and full-width ints */
        }
        __int128 want = (__int128)v[0] * v[1] * v[2] * v[3] + (__int128)v[0] * v[3];
        I128 got = add(mul(mul(mul(from_i64(v[0]), v[1]), v[2]), v[3]), mul(from_i64(v[0]), v[3]));
        char want_s[48];
        char* w = want_s + 47;
        *w = '\0';
        unsigned __int128 u
            = want < 0 ? (unsigned __int128)0 - (unsigned __int128)want : (unsigned __int128)want;
        do
        {
            *--w = (char)('0' + (int)(u % 10));
            u /= 10;
        } while(u != 0);
        if(want < 0)
            *--w = '-';
        if(strcmp(to_str(got, buf), w) != 0)
        {
            check(false, "exact_int matches __int128");
            break;
        }
    }
#endif
}

/* A shape whose byte size passes 64 bits is refused, not wrapped. */
static void check_size_overflow_is_refused(void)
{
    rocke_ir_builder_t b;
    char* text = NULL;
    if(rocke_ir_builder_init(&b, "lds_pool_overflow") != ROCKE_OK)
    {
        check(false, "init");
        return;
    }
    rocke_value_t* tid = rocke_b_thread_id_x(&b);
    rocke_value_t* one = rocke_b_const_f32(&b, 1.0);
    int dims[4] = {0x7fffffff, 0x7fffffff, 0x7fffffff, 0x7fffffff};
    rocke_value_t* buf = rocke_b_smem_alloc(&b, rocke_f32(), dims, 4, "huge");
    rocke_value_t* idx[4] = {tid, tid, tid, tid};
    rocke_b_smem_store_vN_f32(&b, buf, idx, 4, one, 1);
    rocke_b_ret(&b);
    if(rocke_ir_builder_ok(&b))
    {
        rocke_kernel_def_t* k = rocke_ir_builder_kernel(&b);
        check(rocke_lower_kernel_to_llvm(k, ROCKE_LLVM_FLAVOR_AUTO, "gfx942", &text) != ROCKE_OK,
              "a 2**126-byte allocation is refused");
        free(text);
    }
    rocke_ir_builder_free(&b);
}

int main(void)
{
    check_pool_cases();
    check_checked_arith();
    check_exact_int();
    check_size_overflow_is_refused();
    if(failures != 0)
        return 1;
    puts("test_lds_pool_64bit: PASS");
    return 0;
}
