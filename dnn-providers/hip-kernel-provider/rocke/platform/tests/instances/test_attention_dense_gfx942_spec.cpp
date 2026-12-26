// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// Concrete gfx942 parity: only raw inputs cross into the implementation. Shared
// hook fixtures are not an oracle for gfx942. Optional --vectors FILE accepts
// the same oracle schema for live Python/native smoke cases, without pybind.
#include "rocke/instance_gfx942_attention_dense.h"
#include "rocke/intexpr.h"
#include "rocke/json_dom.h"
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <limits>
#include <string>

namespace
{
const char vectors[] = {
#include "attention_dense_gfx942_spec_vectors.inc"
    0};
using Spec = rocke_gfx942_attention_dense_spec_t;
using Base = rocke_attention_dense_spec_t;
int failures = 0;
std::string where;
#define CHECK(x)                                                                          \
    do                                                                                    \
    {                                                                                     \
        if(!(x))                                                                          \
        {                                                                                 \
            std::fprintf(stderr, "FAIL %s: %s (line %d)\n", where.c_str(), #x, __LINE__); \
            ++failures;                                                                   \
        }                                                                                 \
    } while(0)
const jd_val_t* get(const jd_val_t* v, const char* k)
{
    return rocke_jget(v, k);
}
bool eqstr(const char* a, const jd_val_t* b)
{
    const char* s = rocke_jstr(b);
    return a && s && std::strcmp(a, s) == 0;
}
bool eqnum(int64_t a, const jd_val_t* b)
{
    double d;
    return rocke_jnum(b, &d) && static_cast<double>(a) == d;
}
bool eqbool(bool a, const jd_val_t* b)
{
    return b && b->kind == JD_BOOL && a == b->b;
}
bool arr(const jd_val_t* v, size_t n)
{
    return v && v->kind == JD_ARR && static_cast<size_t>(v->arr_len) == n;
}
enum Kind
{
    Integer,
    Boolean,
    String,
    OptInt,
    OptBool
};
struct Field
{
    const char* name;
    Kind kind;
    size_t offset;
    size_t presence;
};
#define B(n, k)                                            \
    {                                                      \
        #n, k, offsetof(Spec, base) + offsetof(Base, n), 0 \
    }
#define F(n, k)                     \
    {                               \
        #n, k, offsetof(Spec, n), 0 \
    }
#define O(n, k)                                           \
    {                                                     \
        #n, k, offsetof(Spec, n), offsetof(Spec, has_##n) \
    }
const Field fields[] = {B(batch, Integer),
                        B(seqlen_q, Integer),
                        B(seqlen_kv, Integer),
                        B(num_query_heads, Integer),
                        B(num_kv_heads, Integer),
                        B(head_size, Integer),
                        B(sliding_window, Integer),
                        B(block_m, Integer),
                        B(block_n, Integer),
                        B(waves_per_eu, Integer),
                        B(lds_k_group_pad, Integer),
                        B(num_persistent, Integer),
                        B(block_size, Integer),
                        B(num_kv_blocks, Integer),
                        B(chiplet_num_xcds, Integer),
                        B(causal, Boolean),
                        B(ragged, Boolean),
                        B(varlen, Boolean),
                        B(persistent, Boolean),
                        B(interleave, Boolean),
                        B(lazy_rescale, Boolean),
                        B(paged, Boolean),
                        B(use_sinks, Boolean),
                        B(causal_bottom_right, Boolean),
                        B(dtype, String),
                        B(persist_decode, String),
                        B(nonpersist_decode, String),
                        F(lds_row_pad, Integer),
                        O(v_row_pad, OptInt),
                        O(use_cfvst, OptBool),
                        O(use_v_swizzle, OptBool),
                        O(use_exp2_fast, OptBool),
                        F(iglp, Boolean),
                        F(lds_num_buffers, Integer),
                        F(v_reg_prefetch, Boolean),
                        F(iglp_mode, Integer),
                        F(pv_loop_order, String),
                        F(o_store_width, Integer),
                        F(pv_priority, Integer),
                        O(pv_sched_fence_mask, OptInt),
                        F(causal_diag_split, Boolean),
                        F(window_wave_skip, Boolean),
                        F(emit_lse, Boolean),
                        F(kv_segments, Integer),
                        F(dropout, Boolean),
                        F(dropout_mask, Boolean),
                        F(use_additive_bias, Boolean),
                        O(use_bias_x4, OptBool),
                        F(qk_lookahead, Boolean),
                        F(kv_storage_dtype, String)};

bool to_i32(const jd_val_t* v, int* out)
{
    double d;
    if(!rocke_jnum(v, &d) || d < std::numeric_limits<int>::min()
       || d > std::numeric_limits<int>::max() || static_cast<int>(d) != d)
        return false;
    *out = static_cast<int>(d);
    return true;
}

bool field(Spec& s, const Field& f, const jd_val_t* v, bool write)
{
    auto* raw = reinterpret_cast<char*>(&s);
    auto* has = f.presence ? reinterpret_cast<bool*>(raw + f.presence) : nullptr;
    auto* ip = reinterpret_cast<int*>(raw + f.offset);
    auto* bp = reinterpret_cast<bool*>(raw + f.offset);
    auto* sp = reinterpret_cast<const char**>(raw + f.offset);
    if(!v)
        return false;
    switch(f.kind)
    {
    case Integer:
    {
        int n = 0;
        if(!to_i32(v, &n))
            return false;
        if(write)
            *ip = n;
        return *ip == n;
    }
    case Boolean:
        if(v->kind != JD_BOOL)
            return false;
        if(write)
            *bp = v->b;
        return *bp == v->b;
    case String:
    {
        if(v->kind != JD_STR && v->kind != JD_NULL)
            return false;
        const char* str = rocke_jstr(v);
        if(write)
            *sp = str;
        return (!str && !*sp) || (str && *sp && std::strcmp(*sp, str) == 0);
    }
    case OptInt:
        if(v->kind == JD_NULL)
        {
            if(write)
            {
                *has = false;
                *ip = 0;
            }
            return !*has;
        }
        {
            int n = 0;
            if(!to_i32(v, &n))
                return false;
            if(write)
            {
                *has = true;
                *ip = n;
            }
            return *has && *ip == n;
        }
    case OptBool:
        if(v->kind == JD_NULL)
        {
            if(write)
            {
                *has = false;
                *bp = false;
            }
            return !*has;
        }
        if(v->kind != JD_BOOL)
            return false;
        if(write)
        {
            *has = true;
            *bp = v->b;
        }
        return *has && *bp == v->b;
    }
    return false;
}

bool load(Spec& s, const jd_val_t* v)
{
    if(!v || v->kind != JD_OBJ)
        return false;
    for(int i = 0; i < v->obj_len; ++i)
    {
        bool known = false;
        for(const auto& f : fields)
            if(std::strcmp(v->obj[i].key, f.name) == 0)
            {
                known = true;
                if(!field(s, f, v->obj[i].val, true))
                    return false;
                break;
            }
        if(!known)
            return false;
    }
    return true;
}

// Verdicts, resolved knobs, LDS/strides, decode choices and launch geometry.
// Refusal wording and full kernarg lists/values are additionally compared live
// against Python in the optional binding lane.
void check_case(const jd_val_t* c, const jd_val_t* root)
{
    Spec s = rocke_gfx942_attention_dense_spec_default();
    if(const auto* base = get(root, "base"))
        CHECK(load(s, base));
    CHECK(load(s, get(c, "spec")));
    const auto* e = get(c, "expect");
    char reason[ROCKE_ATTENTION_DENSE_REASON_CAP] = {};
    bool valid = rocke_gfx942_attention_dense_spec_validate(&s, reason, sizeof(reason));
    CHECK(eqbool(valid, get(e, "valid")));
    CHECK(valid == (reason[0] == '\0'));
    bool ok = rocke_gfx942_supports_attention_dense(
        &s, rocke_jstr(get(c, "arch")), reason, sizeof(reason));
    CHECK(eqbool(ok, get(e, "supports")));
    CHECK(ok == (reason[0] == '\0'));
    if(!ok)
        return;
#define NUM(n) CHECK(eqnum(rocke_gfx942_attention_dense_##n(&s), get(e, #n)))
#define BOOL(n) CHECK(eqbool(rocke_gfx942_attention_dense_##n(&s), get(e, #n)))
    BOOL(resolved_use_cfvst);
    NUM(resolved_v_row_pad);
    BOOL(resolved_use_v_swizzle);
    BOOL(resolved_use_exp2_fast);
    BOOL(resolved_use_bias_x4);
    NUM(resolved_waves_per_eu);
    BOOL(runtime_shape);
#undef NUM
#undef BOOL
    CHECK(eqbool(rocke_gfx942_dense_reads_strides(&s), get(e, "reads_strides")));
    CHECK(eqbool(rocke_gfx942_dense_bf16_cfvst_supported(&s), get(e, "bf16_cfvst_supported")));
    CHECK(eqnum(rocke_gfx942_dense_lds_row_stride(&s), get(e, "lds_row_stride")));
    CHECK(eqbool(rocke_gfx942_dense_k_group_pad_active(&s.base), get(e, "k_group_pad_active")));
    CHECK(eqnum(rocke_gfx942_dense_k_group_stride(&s.base), get(e, "k_group_stride")));
    CHECK(eqstr(rocke_attention_dense_spec_resolved_persist_decode(&s.base, false),
                get(e, "resolved_persist_decode")));
    CHECK(eqstr(rocke_attention_dense_spec_resolved_nonpersist_decode(&s.base, false),
                get(e, "resolved_nonpersist_decode")));
    int64_t lds = 0;
    CHECK(rocke_gfx942_dense_lds_bytes(&s, &lds) == ROCKE_OK);
    CHECK(eqnum(lds, get(e, "lds_bytes")));
    int dims[3];
    CHECK(rocke_gfx942_attention_dense_grid(&s, dims) == ROCKE_OK);
    const auto* grid = get(e, "grid");
    CHECK(arr(grid, 3));
    if(arr(grid, 3))
        for(int i = 0; i < 3; ++i)
            CHECK(eqnum(dims[i], grid->arr[i]));
    CHECK(rocke_gfx942_attention_dense_block(&s, dims) == ROCKE_OK);
    const auto* block = get(e, "block");
    CHECK(arr(block, 3));
    if(arr(block, 3))
        for(int i = 0; i < 3; ++i)
            CHECK(eqnum(dims[i], block->arr[i]));
    rocke_attention_dense_runtime_args_t args{};
    bool runtime_ok = rocke_gfx942_attention_dense_runtime_args(&s, &args, reason, sizeof(reason));
    CHECK(eqbool(runtime_ok, get(e, "runtime_args_ok")));
    CHECK(runtime_ok == (reason[0] == '\0'));
}

void check_vectors(const char* text)
{
    rocke_arena_t arena;
    where = "JSON";
    CHECK(rocke_arena_init(&arena, 0) == 0);
    char error[256] = {};
    const auto* root = rocke_json_parse(text, &arena, error, sizeof(error));
    if(!root)
    {
        std::fprintf(stderr, "JSON: %s\n", error);
        ++failures;
        rocke_arena_destroy(&arena);
        return;
    }
    where = "fields";
    {
        const auto* fs = get(root, "fields");
        CHECK(arr(fs, sizeof(fields) / sizeof(fields[0])));
        if(fs && fs->kind == JD_ARR)
            for(int i = 0; i < fs->arr_len; ++i)
            {
                bool found = false;
                for(const auto& f : fields)
                    found = found || eqstr(f.name, fs->arr[i]);
                CHECK(found);
            }
    }
    if(const auto* defaults = get(root, "defaults"))
    {
        where = "defaults";
        Spec s = rocke_gfx942_attention_dense_spec_default();
        for(const auto& f : fields)
            CHECK(field(s, f, get(defaults, f.name), false) || !get(defaults, f.name));
    }
    if(const auto* wpe = get(root, "tuned_waves_per_eu"))
    {
        where = "tuned_waves_per_eu";
        CHECK(eqnum(rocke_gfx942_dense_tuned_waves_per_eu(64, "bf16"), get(wpe, "64_bf16")));
        CHECK(eqnum(rocke_gfx942_dense_tuned_waves_per_eu(64, "fp16"), get(wpe, "64_fp16")));
        CHECK(eqnum(rocke_gfx942_dense_tuned_waves_per_eu(128, "bf16"), get(wpe, "128_bf16")));
        CHECK(eqnum(rocke_gfx942_dense_tuned_waves_per_eu(128, "fp16"), get(wpe, "128_fp16")));
    }
    if(const auto* swz = get(root, "v_swizzle_width"))
    {
        where = "v_swizzle_width";
        for(int bn : {1, 16, 32, 48, 64, 96, 128, 256})
            CHECK(eqnum(rocke_gfx942_dense_v_swizzle_width(bn),
                        get(swz, std::to_string(bn).c_str())));
    }
    const auto* cases = get(root, "cases");
    CHECK(cases && cases->kind == JD_ARR);
    if(cases && cases->kind == JD_ARR)
        for(int i = 0; i < cases->arr_len; ++i)
        {
            where = "case " + std::to_string(i);
            check_case(cases->arr[i], root);
        }
    rocke_arena_destroy(&arena);
}

// Packed [B, S, H, D] launch strides are i32 kernargs: a stride value of 2^31
// or more is refused, 2^31 - 1 and below is accepted, and an extent-1 axis is
// canonical (batch and head 0) so it never counts.
void check_packed_launch_stride_bound()
{
    where = "packed_launch_strides";
    Spec s = rocke_gfx942_attention_dense_spec_default();
    auto& b = s.base;
    b.batch = 2;
    b.num_query_heads = 16;
    b.num_kv_heads = 16;
    b.head_size = 128;
    b.seqlen_q = 64;
    b.seqlen_kv = 64;
    int32_t strides[ROCKE_DENSE_STRIDE_COUNT] = {};
    char reason[ROCKE_ATTENTION_DENSE_REASON_CAP] = {};
    const int64_t row = 16 * 128; // heads * head_size

    // Q/O batch stride = seqlen_q * 16 * 128: 2^20 rows is exactly 2^31.
    b.seqlen_q = (1 << 20) - 1;
    CHECK(rocke_attention_dense_packed_launch_strides(&b, strides, reason, sizeof(reason)));
    CHECK(reason[0] == '\0');
    CHECK(strides[0] == (1LL << 31) - row);
    b.seqlen_q = 1 << 20;
    CHECK(!rocke_attention_dense_packed_launch_strides(&b, strides, reason, sizeof(reason)));
    CHECK(std::strstr(reason, "stride_q_batch=2147483648") != nullptr);
    // The same bound on K (index 3 of the stride table).
    b.seqlen_q = 64;
    b.seqlen_kv = 1 << 20;
    CHECK(!rocke_attention_dense_packed_launch_strides(&b, strides, reason, sizeof(reason)));
    CHECK(std::strstr(reason, "stride_k_batch=2147483648") != nullptr);
    // A batch of 1 never steps the batch axis: its stride is canonical 0.
    b.batch = 1;
    CHECK(rocke_attention_dense_packed_launch_strides(&b, strides, reason, sizeof(reason)));
    CHECK(strides[0] == 0);
    CHECK(strides[3] == 0);

    // The gfx942 runtime args carry the same refusal.
    b.batch = 2;
    rocke_attention_dense_runtime_args_t args{};
    CHECK(!rocke_gfx942_attention_dense_runtime_args(&s, &args, reason, sizeof(reason)));
    CHECK(std::strstr(reason, "2147483648") != nullptr);
    CHECK(args.count == 0);
}

void check_bias_reach()
{
    where = "additive_bias_reach";
    auto b = rocke_gfx942_attention_dense_spec_default().base;
    b.batch = b.num_query_heads = b.seqlen_q = 2;
    b.seqlen_kv = 64;
    constexpr uint64_t count = 1ULL << 31;
    const auto fits = [&](int32_t batch, int32_t head, int32_t row, uint64_t elements) {
        return rocke_attention_dense_check_additive_bias_reach(
            &b, batch, head, row, elements, nullptr, 0);
    };
    // Broadcast, backed-storage boundary, then the very last positive i32 index.
    CHECK(fits(0, 0, 0, 64));
    CHECK(!fits(0, 0, 0, 63));
    CHECK(!fits(0, -1, 0, count));
    CHECK(fits(1 << 30, (1 << 30) - 128, 64, count));
    CHECK(!fits(1 << 30, (1 << 30) - 128, 65, count + 1));
    b.batch = std::numeric_limits<int>::max();
    CHECK(!fits(4, 0, 0, count * 4));
}

void check_overflow_and_paged_launch()
{
    where = "checked_int64_overflow";
    int64_t out = 0;
    CHECK(!rocke_intexpr_checked_mul(-1, std::numeric_limits<int64_t>::min(), &out));
    CHECK(!rocke_intexpr_checked_mul(std::numeric_limits<int64_t>::min(), -1, &out));
    CHECK(!rocke_intexpr_checked_mul(-2, -(1LL << 62), &out));
    CHECK(!rocke_intexpr_checked_mul(std::numeric_limits<int64_t>::max(), 2, &out));
    CHECK(rocke_intexpr_checked_mul(-2, -(1LL << 61), &out) && out == (1LL << 62));
    CHECK(rocke_intexpr_checked_mul(std::numeric_limits<int64_t>::min(), 1, &out)
          && out == std::numeric_limits<int64_t>::min());

    // Overflowing LDS footprint rejected cleanly with ROCKE_ERR_VALUE (no signed UB).
    Spec ov = rocke_gfx942_attention_dense_spec_default();
    ov.base.head_size = 128;
    ov.base.block_n = std::numeric_limits<int>::max();
    ov.lds_row_pad = std::numeric_limits<int>::max();
    ov.lds_num_buffers = std::numeric_limits<int>::max();
    int64_t lds = 0;
    CHECK(rocke_gfx942_dense_lds_bytes(&ov, &lds) == ROCKE_ERR_VALUE);
    ov.base.head_size = 128;
    CHECK(rocke_gfx942_dense_lds_row_stride(&ov)
          == static_cast<int64_t>(128) + std::numeric_limits<int>::max());
    ov.base.head_size = 64;
    ov.base.lds_k_group_pad = std::numeric_limits<int>::max();
    CHECK(rocke_gfx942_dense_k_group_stride(&ov.base)
          == static_cast<int64_t>(128) + std::numeric_limits<int>::max());

    for(int head : {-1, 0, 129, 256})
    {
        auto invalid = rocke_gfx942_attention_dense_spec_default();
        invalid.base.head_size = head;
        CHECK(rocke_gfx942_dense_lds_bytes(&invalid, &lds) == ROCKE_ERR_VALUE);
    }
    CHECK(rocke_gfx942_dense_v_swizzle_width(1 << 30) == (1LL << 30));
    CHECK(rocke_gfx942_dense_v_swizzle_width((1 << 30) + 1) == (1LL << 31));
    CHECK(rocke_gfx942_dense_v_swizzle_width(-100) == 128);

    // Paged launch host validation: positive + negative checks for every launch input.
    where = "paged_launch_validation";
    Spec pg = rocke_gfx942_attention_dense_spec_default();
    pg.base.batch = 1;
    pg.base.seqlen_q = 256;
    pg.base.seqlen_kv = 64;
    pg.base.num_query_heads = 16;
    pg.base.num_kv_heads = 4;
    pg.base.head_size = 128;
    pg.base.dtype = "fp16";
    pg.base.causal = true;
    pg.base.paged = true;
    pg.base.block_size = 16;
    pg.base.num_kv_blocks = 12;
    pg.base.sliding_window = 64;

    // 4 pages/seq (64 / 16), row stride 6 (padded).
    int32_t table_ok[6] = {0, 1, 2, 11, 99, 99};
    int32_t lens_ok[1] = {64};
    rocke_attention_dense_paged_launch_t valid_launch{};
    const int kv_shape[4] = {12, 16, 4, 128};
    std::memcpy(valid_launch.k_shape, kv_shape, sizeof(kv_shape));
    std::memcpy(valid_launch.v_shape, kv_shape, sizeof(kv_shape));
    valid_launch.k_contiguous = true;
    valid_launch.v_contiguous = true;
    valid_launch.k_dtype = "fp16";
    valid_launch.v_dtype = "fp16";
    valid_launch.block_tables_rows = 1;
    valid_launch.block_tables_cols = 4;
    valid_launch.block_table_stride = 6;
    valid_launch.block_tables_inner_stride = 1;
    valid_launch.block_tables_dtype = "i32";
    valid_launch.kv_lens_len = 1;
    valid_launch.kv_lens_inner_stride = 1;
    valid_launch.kv_lens_dtype = "i32";
    valid_launch.block_tables_host = table_ok;
    valid_launch.kv_lens_host = lens_ok;

    char reason[512] = {};
    CHECK(rocke_gfx942_attention_dense_spec_validate(&pg, reason, sizeof(reason)));
    CHECK(rocke_attention_dense_validate_paged_launch(
        &pg.base, &valid_launch, true, reason, sizeof(reason)));
    CHECK(reason[0] == '\0');
    auto metadata = valid_launch;
    metadata.block_tables_host = nullptr;
    metadata.kv_lens_host = nullptr;

    // Non-paged spec rejects non-NULL launch, accepts NULL.
    Spec nonpg = pg;
    nonpg.base.paged = false;
    CHECK(rocke_attention_dense_validate_paged_launch(
        &nonpg.base, nullptr, true, reason, sizeof(reason)));
    CHECK(!rocke_attention_dense_validate_paged_launch(
        &nonpg.base, &valid_launch, true, reason, sizeof(reason)));
    CHECK(!rocke_attention_dense_validate_paged_launch(
        &pg.base, nullptr, true, reason, sizeof(reason)));

    // Negative: page id < 0 and page id >= num_kv_blocks (caught by default-on contents check).
    {
        int32_t bad_neg[6] = {0, 1, -1, 3, 99, 99};
        auto l = valid_launch;
        l.block_tables_host = bad_neg;
        CHECK(!rocke_attention_dense_validate_paged_launch(
            &pg.base, &l, true, reason, sizeof(reason)));
        CHECK(std::strstr(reason, "physical block id -1 outside") != nullptr);
        CHECK(rocke_attention_dense_validate_paged_launch(
            &pg.base, &l, false, reason, sizeof(reason)));
    }
    {
        int32_t bad_oob[6] = {0, 1, 12, 3, 99, 99};
        auto l = valid_launch;
        l.block_tables_host = bad_oob;
        CHECK(!rocke_attention_dense_validate_paged_launch(
            &pg.base, &l, true, reason, sizeof(reason)));
        CHECK(std::strstr(reason, "physical block id 12 outside") != nullptr);
    }
    // Negative: kv_lens < seqlen_kv and kv_lens > seqlen_kv.
    {
        int32_t lens_short[1] = {48};
        auto l = valid_launch;
        l.kv_lens_host = lens_short;
        CHECK(!rocke_attention_dense_validate_paged_launch(
            &pg.base, &l, true, reason, sizeof(reason)));
        CHECK(std::strstr(reason, "kv_lens[0]=48 != seqlen_kv=64") != nullptr);
    }
    {
        int32_t lens_long[1] = {80};
        auto l = valid_launch;
        l.kv_lens_host = lens_long;
        CHECK(!rocke_attention_dense_validate_paged_launch(
            &pg.base, &l, true, reason, sizeof(reason)));
        CHECK(std::strstr(reason, "kv_lens[0]=80 != seqlen_kv=64") != nullptr);
    }
    // Negative: bt_stride < cols, cols < n_pages, bt_stride > INT32_MAX, non-unit inner stride.
    {
        auto l = metadata;
        l.block_table_stride = 3;
        CHECK(!rocke_attention_dense_validate_paged_launch(
            &pg.base, &l, true, reason, sizeof(reason)));
        CHECK(std::strstr(reason, "row stride") != nullptr);
    }
    {
        auto l = metadata;
        l.block_tables_cols = 3;
        CHECK(!rocke_attention_dense_validate_paged_launch(
            &pg.base, &l, true, reason, sizeof(reason)));
        CHECK(std::strstr(reason, "block_tables shape") != nullptr);
    }
    {
        auto l = metadata;
        l.block_table_stride = static_cast<int64_t>(std::numeric_limits<int32_t>::max()) + 1;
        CHECK(!rocke_attention_dense_validate_paged_launch(
            &pg.base, &l, true, reason, sizeof(reason)));
        CHECK(std::strstr(reason, "row stride") != nullptr);
    }
    {
        auto l = metadata;
        l.block_tables_inner_stride = 2;
        CHECK(!rocke_attention_dense_validate_paged_launch(
            &pg.base, &l, true, reason, sizeof(reason)));
        CHECK(std::strstr(reason, "innermost stride must be 1") != nullptr);
    }
    // Negative: K/V cache shape, contiguity, and dtype mismatches.
    {
        auto l = metadata;
        l.k_shape[0] = 11;
        CHECK(!rocke_attention_dense_validate_paged_launch(
            &pg.base, &l, true, reason, sizeof(reason)));
        CHECK(std::strstr(reason, "paged k cache shape") != nullptr);
    }
    {
        auto l = metadata;
        l.v_contiguous = false;
        CHECK(!rocke_attention_dense_validate_paged_launch(
            &pg.base, &l, true, reason, sizeof(reason)));
        CHECK(std::strstr(reason, "contiguous") != nullptr);
    }
    {
        auto l = metadata;
        l.v_dtype = "bf16";
        CHECK(!rocke_attention_dense_validate_paged_launch(
            &pg.base, &l, true, reason, sizeof(reason)));
        CHECK(std::strstr(reason, "cache dtype") != nullptr);
    }
    // Positive: "int32" spelling is accepted alongside "i32".
    {
        auto l = valid_launch;
        l.block_tables_dtype = "int32";
        l.kv_lens_dtype = "int32";
        CHECK(rocke_attention_dense_validate_paged_launch(
            &pg.base, &l, true, reason, sizeof(reason)));
    }
    // Negative: non-int32 block_tables / kv_lens dtypes (including int64 and NULL),
    // caught by metadata validation even when validate_contents is false.
    for(const char* bad_dt : {"int64", "i64", "u32", static_cast<const char*>(nullptr)})
    {
        auto l = valid_launch;
        l.block_tables_dtype = bad_dt;
        CHECK(!rocke_attention_dense_validate_paged_launch(
            &pg.base, &l, false, reason, sizeof(reason)));
        CHECK(std::strstr(reason, "paged block_tables dtype must be int32") != nullptr);
    }
    for(const char* bad_dt : {"int64", "i64", "u32", static_cast<const char*>(nullptr)})
    {
        auto l = valid_launch;
        l.kv_lens_dtype = bad_dt;
        CHECK(!rocke_attention_dense_validate_paged_launch(
            &pg.base, &l, false, reason, sizeof(reason)));
        CHECK(std::strstr(reason, "paged kv_lens dtype must be int32") != nullptr);
    }

    // All invalid metadata must fail before reading host copies.
    const auto refused = [&](const rocke_attention_dense_spec_t* spec,
                             const rocke_attention_dense_paged_launch_t& launch,
                             const char* diagnostic,
                             bool contents = true) {
        CHECK(!rocke_attention_dense_validate_paged_launch(
            spec, &launch, contents, reason, sizeof(reason)));
        CHECK(std::strstr(reason, diagnostic) != nullptr);
    };
    {
        auto l = metadata;
        l.block_tables_device = 1;
        refused(&pg.base, l, "block_tables must be on the K/V device 0, got 1");
        l = metadata;
        l.kv_lens_device = -1;
        refused(&pg.base, l, "kv_lens must be a GPU array");
        l = metadata;
        l.k_device = -1;
        refused(&pg.base, l, "must be on the K/V device None");
        l = metadata;
        l.v_device = 1;
        refused(&pg.base, l, "v cache must be a GPU array on the K device 0, got 1");
    }
    // No host copy may be read before the metadata checks, even when contents
    // validation is requested. A missing copy must not hide a bad shape or type.
    for(int dim = 0; dim < 4; ++dim)
    {
        auto l = metadata;
        --l.k_shape[dim];
        refused(&pg.base, l, "paged k cache shape");
        l = metadata;
        --l.v_shape[dim];
        refused(&pg.base, l, "paged v cache shape");
    }
    for(bool table : {true, false})
    {
        auto l = metadata;
        if(table)
        {
            l.block_tables_dtype = "i64";
            l.block_tables_inner_stride = 2;
        }
        else
        {
            l.kv_lens_dtype = "i64";
            l.kv_lens_inner_stride = 2;
        }
        refused(&pg.base, l, table ? "block_tables dtype" : "kv_lens dtype");
    }
    refused(nullptr, valid_launch, "attention dense spec is NULL");
    {
        auto invalid_spec = pg.base;
        invalid_spec.num_kv_blocks = 0;
        refused(&invalid_spec, valid_launch, "paged spec has non-positive");
    }
    {
        auto l = metadata;
        l.kv_lens_len = pg.base.batch - 1;
        refused(&pg.base, l, "paged kv_lens shape");
    }
    {
        auto l = metadata;
        l.kv_lens_inner_stride = 2;
        refused(&pg.base, l, "paged kv_lens innermost stride must be 1");
    }
    {
        auto l = valid_launch;
        l.block_tables_host = nullptr;
        refused(&pg.base, l, "contents validation requires host-visible");
        l = valid_launch;
        l.kv_lens_host = nullptr;
        refused(&pg.base, l, "contents validation requires host-visible");
    }
    {
        auto l = metadata;
        l.block_tables_rows = pg.base.batch + 1;
        refused(&pg.base, l, "paged block_tables shape");
    }
    {
        auto l = metadata;
        l.k_contiguous = false;
        refused(&pg.base, l, "paged k cache must be contiguous");
    }
    {
        auto l = metadata;
        l.k_dtype = nullptr;
        refused(&pg.base, l, "paged k cache dtype NULL");
    }
    {
        auto l = metadata;
        l.block_tables_inner_stride = 2;
        l.kv_lens_dtype = "u8";
        refused(&pg.base, l, "paged block_tables innermost stride must be 1");
    }
    {
        auto alias_spec = pg;
        alias_spec.base.dtype = "bf16";
        CHECK(rocke_gfx942_attention_dense_spec_validate(&alias_spec, reason, sizeof(reason)));
        auto l = valid_launch;
        l.block_tables_dtype = "INT32";
        l.kv_lens_dtype = "int32";
        l.k_dtype = "bfloat16";
        l.v_dtype = "BFLOAT16";
        CHECK(rocke_attention_dense_validate_paged_launch(
            &alias_spec.base, &l, true, reason, sizeof(reason)));
        alias_spec.base.dtype = "bfloat16";
        CHECK(rocke_attention_dense_validate_paged_launch(
            &alias_spec.base, &l, false, reason, sizeof(reason)));
    }
    // Indexing-only check, deliberately outside the supported batch-1 contract:
    // padded row stride must select the second row, not its predecessor's padding.
    {
        auto indexing_spec = pg;
        indexing_spec.base.batch = 2;
        CHECK(!rocke_gfx942_attention_dense_spec_validate(&indexing_spec, reason, sizeof(reason)));
        CHECK(std::strstr(reason, "paged multi-sequence") != nullptr);
        int32_t rows[12] = {0, 1, 2, 3, 99, 99, 4, 5, 12, 7, 99, 99};
        int32_t lengths[2] = {64, 64};
        auto l = valid_launch;
        l.block_tables_rows = 2;
        l.kv_lens_len = 2;
        l.block_tables_host = rows;
        l.kv_lens_host = lengths;
        refused(&indexing_spec.base, l, "block_tables[1] physical block id 12 outside");
        rows[8] = 6;
        CHECK(rocke_attention_dense_validate_paged_launch(
            &indexing_spec.base, &l, true, reason, sizeof(reason)));
    }
}
} // namespace

int main(int argc, char** argv)
{
    std::string input;
    if(argc == 3 && std::strcmp(argv[1], "--vectors") == 0)
    {
        std::ifstream f(argv[2]);
        if(!f)
        {
            std::fprintf(stderr, "cannot read %s\n", argv[2]);
            return 2;
        }
        input.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
    }
    else if(argc != 1)
    {
        std::fprintf(stderr, "usage: %s [--vectors FILE]\n", argv[0]);
        return 2;
    }
    check_vectors(input.empty() ? vectors : input.c_str());
    check_packed_launch_stride_bound();
    check_bias_reach();
    check_overflow_and_paged_launch();
    if(failures)
    {
        std::fprintf(stderr, "gfx942 spec: %d failures\n", failures);
        return 1;
    }
    std::puts("rocke_attention_dense_gfx942_spec: OK");
    return 0;
}
