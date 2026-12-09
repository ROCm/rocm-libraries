// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// Concrete gfx942 parity: only raw inputs cross into the implementation. Shared
// hook fixtures are not an oracle for gfx942. Optional --vectors FILE accepts
// the same oracle schema for live Python/native smoke cases, without pybind.
#include "rocke/instance_gfx942_attention_dense.h"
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
                        F(use_additive_bias, Boolean),
                        O(use_bias_x4, OptBool)};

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
        if(v->kind == JD_NULL)
        {
            if(write)
                *sp = nullptr;
            return *sp == nullptr;
        }
        if(v->kind != JD_STR)
            return false;
        if(write)
            *sp = v->str;
        return *sp != nullptr && std::strcmp(*sp, v->str) == 0;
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

void strings(const char* const* values, size_t n, const jd_val_t* want)
{
    CHECK(arr(want, n));
    if(!arr(want, n))
        return;
    for(size_t i = 0; i < n; ++i)
        CHECK(eqstr(values[i], want->arr[i]));
}

void parts(const char values[][ROCKE_ATTENTION_DENSE_NAME_PART_CAP], int n, const jd_val_t* want)
{
    CHECK(arr(want, n));
    if(!arr(want, n))
        return;
    for(int i = 0; i < n; ++i)
        CHECK(eqstr(values[i], want->arr[i]));
}

void check_case(const jd_val_t* c, const jd_val_t* root, rocke_arena_t* arena)
{
    Spec s = rocke_gfx942_attention_dense_spec_default();
    if(const auto* base = get(root, "base"))
        CHECK(load(s, base));
    CHECK(load(s, get(c, "spec")));
    const auto* e = get(c, "expect");
    char reason[4096] = {};
    bool valid = rocke_gfx942_attention_dense_spec_validate(&s, reason, sizeof(reason));
    CHECK(eqbool(valid, get(e, "valid")));
    const auto* validation_reason = get(e, "reason");
    CHECK(validation_reason);
    if(validation_reason && validation_reason->kind != JD_NULL)
    {
        if(!eqstr(reason, validation_reason))
            std::fprintf(stderr,
                         "  %s validate reason:\n    got:  %s\n    want: %s\n",
                         where.c_str(),
                         reason,
                         rocke_jstr(validation_reason));
        CHECK(eqstr(reason, validation_reason));
    }
    bool ok = rocke_gfx942_supports_attention_dense(
        &s, rocke_jstr(get(c, "arch")), reason, sizeof(reason));
    CHECK(eqbool(ok, get(e, "supports")));
    const auto* support_reason = get(e, "supports_reason");
    CHECK(support_reason);
    if(support_reason && support_reason->kind != JD_NULL)
    {
        if(!eqstr(reason, support_reason))
            std::fprintf(stderr,
                         "  %s supports reason:\n    got:  %s\n    want: %s\n",
                         where.c_str(),
                         reason,
                         rocke_jstr(support_reason));
        CHECK(eqstr(reason, support_reason));
    }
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
    rocke_gfx942_dense_fields_t names{};
    CHECK(rocke_gfx942_attention_dense_runtime_param_fields(&s, &names) == ROCKE_OK);
    strings(names.names, names.count, get(e, "runtime_param_fields"));
    CHECK(rocke_gfx942_attention_dense_runtime_kernarg_fields(&s, &names) == ROCKE_OK);
    strings(names.names, names.count, get(e, "runtime_kernarg_fields"));
    char name[4096];
    CHECK(rocke_gfx942_attention_dense_kernel_name(&s, name, sizeof(name)) == ROCKE_OK);
    if(!eqstr(name, get(e, "kernel_name")))
        std::fprintf(stderr,
                     "  %s kernel_name:\n    got:  %s\n    want: %s\n",
                     where.c_str(),
                     name,
                     rocke_jstr(get(e, "kernel_name")));
    CHECK(eqstr(name, get(e, "kernel_name")));
    rocke_attention_dense_name_parts_t p{};
    CHECK(rocke_gfx942_attention_dense_name_parts(&s, &p) == ROCKE_OK);
    const auto* np = get(e, "name_parts");
    CHECK(eqbool(p.head_parts, get(np, "head_parts")));
    CHECK(eqbool(p.shape_parts, get(np, "shape_parts")));
    parts(p.layout, p.num_layout, get(np, "layout"));
    parts(p.band, p.num_band, get(np, "band"));
    parts(p.algorithm, p.num_algorithm, get(np, "algorithm"));
    CHECK(eqstr(s.base.persistent ? p.persist_decode : p.nonpersist_decode,
                get(np, s.base.persistent ? "persist_decode" : "nonpersist_decode")));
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
    const rocke_sig_entry_t* sig = nullptr;
    size_t n = 0;
    CHECK(rocke_gfx942_attention_dense_signature(arena, &s, &sig, &n) == ROCKE_OK);
    const auto* signature = get(e, "signature");
    if(!signature)
    {
        const auto* table = get(root, "signatures");
        double id;
        if(table && table->kind == JD_ARR && rocke_jnum(get(e, "signature_id"), &id) && id >= 0
           && id < table->arr_len && static_cast<int>(id) == id)
            signature = table->arr[static_cast<int>(id)];
    }
    CHECK(arr(signature, n));
    if(arr(signature, n))
        for(size_t i = 0; i < n; ++i)
        {
            CHECK(eqstr(sig[i].name, get(signature->arr[i], "name")));
            CHECK(eqstr(sig[i].type, get(signature->arr[i], "type")));
        }
    rocke_gfx942_dense_runtime_args_t args{};
    bool runtime_ok = rocke_gfx942_attention_dense_runtime_args(&s, &args, reason, sizeof(reason));
    const auto* expected_args = get(e, "runtime_args");
    CHECK(expected_args && runtime_ok == (expected_args->kind != JD_NULL));
    CHECK(eqstr(reason, get(e, "runtime_args_reason")));
    if(runtime_ok)
    {
        CHECK(arr(expected_args, args.count));
        if(arr(expected_args, args.count))
            for(size_t i = 0; i < args.count; ++i)
            {
                const auto* a = expected_args->arr[i];
                CHECK(arr(a, 2));
                if(arr(a, 2))
                {
                    CHECK(eqstr(args.items[i].name, a->arr[0]));
                    CHECK(eqnum(args.items[i].value, a->arr[1]));
                }
            }
    }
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
    const auto* defaults = get(root, "defaults");
    if(defaults)
    {
        where = "defaults";
        Spec s = rocke_gfx942_attention_dense_spec_default();
        for(const auto& f : fields)
            CHECK(field(s, f, get(defaults, f.name), false) || !get(defaults, f.name));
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
            check_case(cases->arr[i], root, &arena);
        }
    rocke_arena_destroy(&arena);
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
    if(failures)
    {
        std::fprintf(stderr, "gfx942 spec: %d failures\n", failures);
        return 1;
    }
    std::puts("rocke_attention_dense_gfx942_spec: OK");
    return 0;
}
