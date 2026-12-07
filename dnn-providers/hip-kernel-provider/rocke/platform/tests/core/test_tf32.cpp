// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <vector>

#include "rocke/error.hpp"
#include "rocke/instance_tf32_mma_probe.h"
#include "rocke/ir_internal.h"
#include "rocke/ir_serialize.h"
#include "rocke/lower_hip.h"
#include "rocke/lower_llvm.h"
#include "rocke/verify.h"
#include "tf32_mma_probe_internal.h"

#define CHECK(expr)                                                 \
    do                                                              \
    {                                                               \
        if(!(expr))                                                 \
        {                                                           \
            std::fprintf(stderr, "line %d: %s\n", __LINE__, #expr); \
            return 1;                                               \
        }                                                           \
    } while(0)

static int test_probe_rejects_incompatible_result_layout()
{
    const auto* target = rocke_arch_target_from_gfx("gfx942");
    const char* fields[] = {"width",
                            "layout",
                            "wave_size",
                            "capacity",
                            "zero",
                            "negative",
                            "src_missing",
                            "dst_missing",
                            "both_missing",
                            "src_short",
                            "dst_short",
                            "both_short",
                            "src_long",
                            "dst_long",
                            "both_long",
                            "src_no_fn",
                            "dst_no_fn",
                            "both_no_fn"};
    for(int m : {16, 32})
        for(const char* mode : {"raw", "carrier", "rne", "prepacked", "fp32"})
            for(const char* field : fields)
            {
                // Copy the catalog: never cast away const or mutate shared arch data.
                std::vector<rocke_mma_op_t> ops(target->mma.ops,
                                                target->mma.ops + target->mma.num_ops);
                rocke_mma_catalog_t catalog = {ops.data(), static_cast<int>(ops.size())};
                const auto* selected = rocke_mma_catalog_op_for_shape(
                    &catalog, "mma", "tf32", "tf32", "fp32", m, m, 128 / m, nullptr);
                CHECK(selected);
                auto& atom = ops[selected - ops.data()];
                auto src_map = *atom.srcs[2].layout;
                auto dst_map = *atom.dst.layout;
                atom.srcs[2].layout = &src_map;
                atom.dst.layout = &dst_map;
                if(std::strcmp(field, "width") == 0)
                    atom.dst.frag_len = atom.srcs[2].frag_len - 1;
                else if(std::strcmp(field, "layout") == 0)
                    dst_map.fn = atom.srcs[0].layout->fn;
                else if(std::strcmp(field, "wave_size") == 0)
                    dst_map.wave_size = 32;
                else if(std::strcmp(field, "capacity") == 0 || std::strcmp(field, "zero") == 0
                        || std::strcmp(field, "negative") == 0)
                {
                    int width = std::strcmp(field, "capacity") == 0 ? 17
                                : std::strcmp(field, "zero") == 0   ? 0
                                                                    : -1;
                    atom.srcs[2].frag_len = atom.dst.frag_len = width;
                }
                else
                {
                    bool src = std::strncmp(field, "dst_", 4) != 0;
                    bool dst = std::strncmp(field, "src_", 4) != 0;
                    const char* change = std::strchr(field, '_') + 1;
                    if(std::strcmp(change, "missing") == 0)
                    {
                        if(src)
                            atom.srcs[2].layout = nullptr;
                        if(dst)
                            atom.dst.layout = nullptr;
                    }
                    else if(std::strcmp(change, "no_fn") == 0)
                    {
                        if(src)
                            src_map.fn = nullptr;
                        if(dst)
                            dst_map.fn = nullptr;
                    }
                    else
                    {
                        int delta = std::strcmp(change, "short") == 0 ? -1 : 1;
                        if(src)
                            src_map.frag_len += delta;
                        if(dst)
                            dst_map.frag_len += delta;
                    }
                }
                rocke_ir_builder_t b;
                auto* kernel = ckc::build_tf32_mma_probe(&b, m, mode, &catalog);
                CHECK(kernel == nullptr);
                CHECK(b.status == ROCKE_ERR_VALUE);
                CHECK(std::strcmp(
                          b.err,
                          "TF32 probe requires the fixed gfx942 instruction and layout contract")
                      == 0);
                CHECK(b.kernel->num_params == 0);
                CHECK(b.kernel->body->num_ops == 0);
                rocke_ir_builder_free(&b);
            }
    return 0;
}

static int test_probe_fixed_contracts()
{
    const auto* target = rocke_arch_target_from_gfx("gfx942");
    for(int m : {16, 32})
        for(const char* mode : {"raw", "carrier", "rne", "prepacked", "fp32"})
            for(int variant = 0; variant < 24; ++variant)
            {
                const bool comparison = variant >= 13;
                if(comparison && strcmp(mode, "fp32"))
                    continue;
                std::vector<rocke_mma_op_t> ops(target->mma.ops,
                                                target->mma.ops + target->mma.num_ops);
                rocke_mma_catalog_t catalog = {ops.data(), static_cast<int>(ops.size())};
                const auto* selected = rocke_mma_catalog_op_for_shape(&catalog,
                                                                      "mma",
                                                                      comparison ? "fp32" : "tf32",
                                                                      comparison ? "fp32" : "tf32",
                                                                      "fp32",
                                                                      m,
                                                                      m,
                                                                      (comparison ? 64 : 128) / m,
                                                                      nullptr);
                CHECK(selected);
                auto& atom = ops[selected - ops.data()];
                auto src = *atom.srcs[2].layout;
                auto dst = *atom.dst.layout;
                atom.srcs[2].layout = &src;
                atom.dst.layout = &dst;
                if(variant < 2)
                    atom.srcs[2].frag_len = atom.dst.frag_len = src.frag_len = dst.frag_len
                        = atom.dst.frag_len + (variant == 0 ? -1 : 1);
                else if(variant == 2)
                    src.wave_size = dst.wave_size = 32;
                else if(variant == 3)
                    src.fn = dst.fn = atom.srcs[0].layout->fn;
                else if(variant == 4 || variant == 15)
                    atom.wave_size = 32;
                else if(variant == 5 || variant == 14)
                    atom.op_id = "wrong";
                else if(variant == 6 || variant == 7)
                    atom.srcs[variant - 6].frag_len = 1;
                else if(variant == 8 || variant == 9)
                    atom.srcs[variant - 8].dtype = "i32";
                else if(variant == 10)
                    atom.srcs[2].dtype = "i32";
                else if(variant == 11)
                    atom.dst.dtype = "i32";
                else if(variant == 12 || variant == 13)
                    atom.family = "absent";
                else
                {
                    int role = (variant - 16) % 4;
                    if(variant < 20)
                    {
                        if(role == 3)
                            ++atom.dst.frag_len;
                        else
                            ++atom.srcs[role].frag_len;
                    }
                    else if(role == 3)
                        atom.dst.dtype = "i32";
                    else
                        atom.srcs[role].dtype = "i32";
                }
                rocke_ir_builder_t b;
                CHECK(ckc::build_tf32_mma_probe(&b, m, mode, &catalog) == nullptr);
                CHECK(b.status == ROCKE_ERR_VALUE);
                CHECK(strcmp(b.err,
                             "TF32 probe requires the fixed gfx942 instruction and layout contract")
                      == 0);
                CHECK(b.kernel->num_params == 0 && b.kernel->body->num_ops == 0);
                rocke_ir_builder_free(&b);
            }
    return 0;
}

static int test_invalid_tf32_ops_rejected()
{
    for(int variant = 0; variant < 8; ++variant)
    {
        rocke_ir_builder_t b, parsed;
        CHECK(rocke_ir_builder_init(&b, "invalid_tf32_vector") == ROCKE_OK);
        CHECK(rocke_ir_builder_init(&parsed, "parsed") == ROCKE_OK);
        auto* elem = variant == 5 ? rocke_i32() : rocke_tf32();
        auto* v = rocke_b_param(&b, "v", rocke_vector_type(&b, elem, 2), nullptr);
        switch(variant)
        {
        case 0:
            rocke_b_vector_add(&b, v, v);
            break;
        case 1:
            rocke_b_vector_mul(&b, v, v);
            break;
        case 2:
            rocke_b_vector_sum(&b, v);
            break;
        case 3:
            rocke_b_vector_reduce_max(&b, v);
            break;
        case 4:
        {
            /* rocke_b_vector_cmp refuses non-integer lanes, so the compare is
             * written past it, as hand-assembled IR can reach the parser and
             * the lowerings; there the TF32 rule, checked before any op rule,
             * refuses it first. */
            rocke_value_t* operands[2] = {v, v};
            rocke_attr_map_t attrs = rocke_i_attrs(&b);
            rocke_attr_set_str(&b, &attrs, "pred", "lt");
            rocke_i_op1(&b,
                        ROCKE_OP_VECTOR_CMP,
                        operands,
                        2,
                        rocke_vector_type(&b, rocke_i1(), 2),
                        &attrs,
                        "vcmp_lt");
            break;
        }
        case 5:
            rocke_b_vector_trunc(&b, v, rocke_tf32());
            break;
        }
        if(variant >= 6)
        {
            rocke_ir_builder_free(&b);
            auto* probe = rocke_build_tf32_mma_probe(&b, variant == 6 ? 16 : 32, "fp32");
            CHECK(probe);
            for(int i = 0; i < probe->body->num_ops; ++i)
            {
                auto* op = probe->body->ops[i];
                if(std::strcmp(op->name, "tile.mma") == 0)
                    op->results[0]->type
                        = rocke_vector_type(&b, rocke_tf32(), variant == 6 ? 4 : 16);
            }
        }
        else
            rocke_b_ret(&b);
        const char* message = variant >= 6 ? "MMA results must not use TF32" : "TF32 arithmetic";
        char* text = nullptr;
        CHECK(rocke_ir_serialize(b.kernel, &text) == ROCKE_OK);
        rocke_kernel_def_t* kernel = nullptr;
        CHECK(rocke_ir_parse(text, &parsed, &kernel) == ROCKE_OK);
        std::free(text);
        rocke_diag_t* diagnostics = nullptr;
        size_t count = 0;
        CHECK(rocke_verify(kernel, &diagnostics, &count) == ROCKE_OK);
        bool rejected = false;
        for(size_t i = 0; i < count; ++i)
            rejected |= std::strstr(diagnostics[i].message, message) != nullptr;
        CHECK(rejected);
        rocke_diags_free(diagnostics, count);
        for(int f = 0; f < rocke_llvm_flavor_count(); ++f)
        {
            char* ll = nullptr;
            auto flavor = rocke_llvm_flavor_from_name(rocke_llvm_flavor_at(f));
            CHECK(rocke_lower_kernel_to_llvm(kernel, flavor, "gfx942", &ll) == ROCKE_ERR_VALUE);
            std::free(ll);
        }
        rocke_strbuf_t hip;
        CHECK(rocke_strbuf_init(&hip, 0) == 0);
        rocke_lower_hip_opts_t opts = {};
        opts.arch = "gfx942";
        CHECK(rocke_lower_kernel_to_hip(&parsed, kernel, &opts, &hip) == ROCKE_ERR_VALUE);
        rocke_strbuf_free(&hip);
        rocke_ir_builder_free(&parsed);
        rocke_ir_builder_free(&b);
    }
    return 0;
}

static int test_vector_load()
{
    for(int n : {0, 1, 2, 3, 4, 6, 8, 16})
        for(int alignment : {0, 4})
        {
            rocke_ir_builder_t b;
            CHECK(rocke_ir_builder_init(&b, "tf32_vector_load") == ROCKE_OK);
            auto* p = rocke_b_param(&b, "p", rocke_ptr_type(&b, rocke_tf32(), "global"), nullptr);
            auto* index = rocke_b_const_i32(&b, 0);
            if(n != 2 && n != 3 && n != 4 && n != 8)
            {
                try
                {
                    rocke_b_global_load_vN(&b, p, index, rocke_tf32(), n, alignment);
                    CHECK(false);
                }
                catch(const ckc::Error& error)
                {
                    CHECK(error.code() == ROCKE_ERR_VALUE);
                    CHECK(std::strstr(error.what(), "unsupported vector width for tf32"));
                }
                rocke_ir_builder_free(&b);
                continue;
            }
            auto* values = rocke_b_global_load_vN(&b, p, index, rocke_tf32(), n, alignment);
            CHECK(values);
            rocke_b_global_store(&b, p, index, rocke_b_vec_extract(&b, values, n - 1), 4);
            rocke_b_ret(&b);
            int expected_align = alignment ? alignment : (n == 3 ? 4 : n * 4);
            for(int f = 0; f < rocke_llvm_flavor_count(); ++f)
            {
                char* ll = nullptr;
                auto flavor = rocke_llvm_flavor_from_name(rocke_llvm_flavor_at(f));
                CHECK(rocke_lower_kernel_to_llvm(b.kernel, flavor, "gfx942", &ll) == ROCKE_OK);
                char load[64], align[32];
                std::snprintf(load, sizeof(load), "load <%d x i32>", n);
                std::snprintf(align, sizeof(align), "align %d", expected_align);
                CHECK(std::strstr(ll, load));
                CHECK(std::strstr(ll, align));
                std::free(ll);
            }
            rocke_strbuf_t hip;
            CHECK(rocke_strbuf_init(&hip, 0) == 0);
            rocke_lower_hip_opts_t opts = {};
            opts.arch = "gfx942";
            CHECK(rocke_lower_kernel_to_hip(&b, b.kernel, &opts, &hip) == ROCKE_OK);
            if(expected_align < n * 4 || n == 3)
            {
                char size[32];
                std::snprintf(size, sizeof(size), "%d);", n * 4);
                CHECK(std::strstr(hip.data, "__builtin_memcpy"));
                CHECK(std::strstr(hip.data, size));
            }
            rocke_strbuf_free(&hip);
            rocke_ir_builder_free(&b);
        }
    return 0;
}

static int test_invalid_store_alignment()
{
    for(int align : {0, -4, 3, 12})
    {
        rocke_ir_builder_t b, parsed;
        CHECK(rocke_ir_builder_init(&b, "invalid_store_alignment") == ROCKE_OK);
        CHECK(rocke_ir_builder_init(&parsed, "parsed") == ROCKE_OK);
        auto* p = rocke_b_param(&b, "p", rocke_ptr_type(&b, rocke_tf32(), "global"), nullptr);
        auto* zero = rocke_b_const_i32(&b, 0);
        auto* value = rocke_b_bitcast(&b, zero, rocke_tf32());
        rocke_value_t* lanes[] = {value, value, value, value};
        auto* values = rocke_b_vec_pack(&b, lanes, 4, rocke_tf32());
        /* The builder refuses these; serialized IR can contain them literally. */
        rocke_b_global_store_vN(&b, p, zero, values, 4, 0);
        auto* body = b.kernel->body;
        rocke_attr_set_int(&b, &body->ops[body->num_ops - 1]->attrs, "align", align);
        rocke_b_ret(&b);
        char* text = nullptr;
        CHECK(rocke_ir_serialize(b.kernel, &text) == ROCKE_OK);
        rocke_kernel_def_t* kernel = nullptr;
        CHECK(rocke_ir_parse(text, &parsed, &kernel) == ROCKE_OK);
        std::free(text);
        for(int f = 0; f < rocke_llvm_flavor_count(); ++f)
        {
            char* ll = nullptr;
            auto flavor = rocke_llvm_flavor_from_name(rocke_llvm_flavor_at(f));
            CHECK(rocke_lower_kernel_to_llvm(kernel, flavor, "gfx942", &ll) == ROCKE_ERR_VALUE);
            std::free(ll);
        }
        rocke_strbuf_t hip;
        CHECK(rocke_strbuf_init(&hip, 0) == 0);
        rocke_lower_hip_opts_t opts = {};
        opts.arch = "gfx942";
        CHECK(rocke_lower_kernel_to_hip(&parsed, kernel, &opts, &hip) == ROCKE_ERR_VALUE);
        rocke_strbuf_free(&hip);
        rocke_ir_builder_free(&parsed);
        rocke_ir_builder_free(&b);
    }
    return 0;
}

/* Mirrors test_rejects_unsupported_target: a target whose MMA catalog does not
 * list the XF32 instruction refuses it in both C++ lowerers, with the text
 * Python raises. The HIP lowerer reports it on the builder's error channel. */
static int test_rejects_unsupported_target()
{
    for(const char* gfx : {"gfx950", "gfx1151", "gfx1250"})
    {
        char message[256];
        std::snprintf(message,
                      sizeof(message),
                      "no MMA instruction found for 'mfma_f32_16x16x8_xf32' on '%s' -- the "
                      "target's MMA catalog does not list it; it is listed for gfx942",
                      gfx);
        rocke_ir_builder_t b;
        auto* kernel = rocke_build_tf32_mma_probe(&b, 16, "raw");
        CHECK(kernel);
        char* ll = nullptr;
        char err[ROCKE_ERR_MSG_CAP] = {};
        CHECK(rocke_lower_kernel_to_llvm_ex(
                  kernel, ROCKE_LLVM_FLAVOR_LLVM20, gfx, &ll, err, sizeof(err))
              == ROCKE_ERR_VALUE);
        CHECK(std::strcmp(err, message) == 0);
        std::free(ll);
        rocke_strbuf_t hip;
        CHECK(rocke_strbuf_init(&hip, 0) == 0);
        rocke_lower_hip_opts_t opts = {};
        opts.arch = gfx;
        CHECK(rocke_lower_kernel_to_hip(&b, kernel, &opts, &hip) == ROCKE_ERR_VALUE);
        CHECK(std::strcmp(rocke_ir_builder_error(&b), message) == 0);
        rocke_strbuf_free(&hip);
        rocke_ir_builder_free(&b);
    }
    return 0;
}

int main()
{
    CHECK(test_probe_rejects_incompatible_result_layout() == 0);
    CHECK(test_probe_fixed_contracts() == 0);
    CHECK(test_invalid_store_alignment() == 0);
    CHECK(test_invalid_tf32_ops_rejected() == 0);
    CHECK(test_vector_load() == 0);
    CHECK(test_rejects_unsupported_target() == 0);
    CHECK(!rocke_type_eq(rocke_tf32(), rocke_i32()));
    CHECK(!rocke_type_eq(rocke_tf32(), rocke_f32()));
    CHECK(rocke_scalar_by_name("tf32") == rocke_tf32());
    const char* modes[] = {"raw", "carrier", "rne", "prepacked", "fp32"};
    for(int m : {16, 32})
    {
        for(const char* mode : modes)
        {
            rocke_ir_builder_t b;
            auto* kernel = rocke_build_tf32_mma_probe(&b, m, mode);
            CHECK(kernel);
            rocke_diag_t* diagnostics = nullptr;
            size_t count = 0;
            rocke_verify(kernel, &diagnostics, &count);
            CHECK(count == 0);
            rocke_diags_free(diagnostics, count);
            rocke_lower_hip_opts_t opts = {};
            opts.arch = "gfx942";
            rocke_strbuf_t hip;
            CHECK(rocke_strbuf_init(&hip, 0) == 0);
            CHECK(rocke_lower_kernel_to_hip(&b, kernel, &opts, &hip) == ROCKE_OK);
            CHECK(std::strstr(rocke_strbuf_cstr(&hip), "__builtin_amdgcn_mfma_f32_"));
            rocke_strbuf_free(&hip);
            if(std::strcmp(mode, "fp32") != 0)
            {
                // gfx950 lists no XF32 MMA, so every flavor refuses it; an explicit
                // flavor keeps the refusal from depending on an installed COMGR.
                char* ll = nullptr;
                CHECK(rocke_lower_kernel_to_llvm(kernel, ROCKE_LLVM_FLAVOR_LLVM20, "gfx950", &ll)
                      == ROCKE_ERR_VALUE);
                std::free(ll);
            }
            rocke_ir_builder_free(&b);
        }
    }
    // Mirror test_global_vector_store: native authoring must accept the same widths.
    for(int n : {1, 2, 4, 8, 16})
        for(int alignment : {0, 4, 64})
        {
            rocke_ir_builder_t b;
            CHECK(rocke_ir_builder_init(&b, "tf32_vector_store") == ROCKE_OK);
            auto* p = rocke_b_param(&b, "p", rocke_ptr_type(&b, rocke_tf32(), "global"), nullptr);
            auto* index = rocke_b_const_i32(&b, 0);
            auto* value = rocke_b_bitcast(&b, index, rocke_tf32());
            rocke_value_t* components[16];
            for(int i = 0; i < n; ++i)
                components[i] = value;
            auto* values = rocke_b_vec_pack(&b, components, n, rocke_tf32());
            if(n == 16)
            {
                try
                {
                    rocke_b_global_store_vN(&b, p, index, values, n, alignment);
                    CHECK(false);
                }
                catch(const ckc::Error& error)
                {
                    CHECK(error.code() == ROCKE_ERR_VALUE);
                    CHECK(std::strstr(error.what(), "n=16 not supported for tf32"));
                }
            }
            else
            {
                rocke_b_global_store_vN(&b, p, index, values, n, alignment);
                rocke_b_ret(&b);
                for(int f = 0; f < rocke_llvm_flavor_count(); ++f)
                {
                    char* ll = nullptr;
                    auto flavor = rocke_llvm_flavor_from_name(rocke_llvm_flavor_at(f));
                    CHECK(rocke_lower_kernel_to_llvm(
                              rocke_ir_builder_kernel(&b), flavor, "gfx950", &ll)
                          == ROCKE_OK);
                    char store[64], align[32];
                    std::snprintf(store, sizeof(store), "store <%d x i32>", n);
                    std::snprintf(align, sizeof(align), "align %d", alignment ? alignment : n * 4);
                    CHECK(std::strstr(ll, store));
                    CHECK(std::strstr(ll, align));
                    std::free(ll);
                }
                rocke_strbuf_t hip;
                CHECK(rocke_strbuf_init(&hip, 0) == 0);
                rocke_lower_hip_opts_t opts = {};
                opts.arch = "gfx942";
                CHECK(rocke_lower_kernel_to_hip(&b, b.kernel, &opts, &hip) == ROCKE_OK);
                if(alignment && alignment < n * 4)
                {
                    char size[32];
                    std::snprintf(size, sizeof(size), ", %d);", n * 4);
                    CHECK(std::strstr(hip.data, "__builtin_memcpy(__builtin_assume_aligned("));
                    CHECK(std::strstr(hip.data, size));
                    CHECK(!std::strstr(hip.data, "*reinterpret_cast<"));
                }
                else
                    CHECK(std::strstr(hip.data, "*reinterpret_cast<"));
                rocke_strbuf_free(&hip);
            }
            rocke_ir_builder_free(&b);
        }
    rocke_ir_builder_t b;
    CHECK(rocke_ir_builder_init(&b, "invalid") == ROCKE_OK);
    auto* integer = rocke_b_const_i32(&b, 1);
    try
    {
        rocke_b_cvt_f32_to_tf32(&b, integer);
        CHECK(false);
    }
    catch(const ckc::Error& error)
    {
        CHECK(error.code() == ROCKE_ERR_VALUE);
    }
    rocke_ir_builder_free(&b);
    return 0;
}
