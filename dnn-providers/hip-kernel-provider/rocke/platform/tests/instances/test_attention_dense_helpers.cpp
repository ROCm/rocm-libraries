// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// Native unit tests for the shared 32x32 MFMA builder-kit helpers
// (rocke_mfma_32x32x8_for_dtype, rocke_mfma_32x32_c_*) and the shared dense
// spec grid/block helpers (rocke_dense_detail::{grid,block}).
#include "../../cpp/instances/common/attention_dense_spec_internal.h"
#include "rocke/error_boundary.hpp"
#include "rocke/helper_helper_rocke.helpers.attention.h"
#include "rocke/instance_gfx950_attention_dense.h"
#include "rocke/ir_serialize.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace
{
int failures = 0;
#define CHECK(expr)                                                      \
    do                                                                   \
    {                                                                    \
        if(!(expr))                                                      \
        {                                                                \
            std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #expr); \
            ++failures;                                                  \
        }                                                                \
    } while(0)

void check_mfma_32x32x8_emit(const rocke_type_t* dtype, const char* expected_op)
{
    rocke_ir_builder_t b{};
    CHECK(rocke_ir_builder_init(&b, "mfma_32x32x8_test") == ROCKE_OK);
    auto* k = ckc::guard_builder(&b, [&]() -> rocke_kernel_def_t* {
        rocke_value_t* a = rocke_b_param(&b, "a", rocke_vector_type(&b, dtype, 4), nullptr);
        rocke_value_t* bv = rocke_b_param(&b, "b", rocke_vector_type(&b, dtype, 4), nullptr);
        rocke_value_t* c = rocke_b_zero_vec_f32(&b, 16);
        rocke_value_t* d = rocke_mfma_32x32x8_for_dtype(&b, dtype, a, bv, c);
        (void)d;
        rocke_b_ret(&b);
        return rocke_ir_builder_kernel(&b);
    });
    CHECK(k != nullptr);
    CHECK(rocke_ir_builder_status(&b) == ROCKE_OK);
    char* text = nullptr;
    CHECK(rocke_ir_serialize(k, &text) == ROCKE_OK && text != nullptr);
    if(text)
    {
        CHECK(std::string_view(text).find(expected_op) != std::string_view::npos);
        std::free(text);
    }
    rocke_ir_builder_free(&b);
}

void check_mfma_32x32x8_refusal(const rocke_type_t* bad_dtype)
{
    rocke_ir_builder_t b{};
    CHECK(rocke_ir_builder_init(&b, "mfma_32x32x8_bad") == ROCKE_OK);
    auto* k = ckc::guard_builder(&b, [&]() -> rocke_kernel_def_t* {
        rocke_value_t* a = rocke_b_param(&b, "a", rocke_vector_type(&b, rocke_f16(), 4), nullptr);
        rocke_value_t* bv = rocke_b_param(&b, "b", rocke_vector_type(&b, rocke_f16(), 4), nullptr);
        rocke_value_t* c = rocke_b_zero_vec_f32(&b, 16);
        rocke_mfma_32x32x8_for_dtype(&b, bad_dtype, a, bv, c);
        return rocke_ir_builder_kernel(&b);
    });
    CHECK(k == nullptr);
    CHECK(rocke_ir_builder_status(&b) == ROCKE_ERR_VALUE);
    CHECK(std::string_view(rocke_ir_builder_error(&b)).find("32x32x8") != std::string_view::npos);
    rocke_ir_builder_free(&b);
}

void check_c32_mapping()
{
    for(int elem = 0; elem < 16; ++elem)
        CHECK(rocke_mfma_32x32_c_row_elem_offset(elem) == (elem / 4) * 8 + (elem % 4));

    // Verify per-build reset across two independent builders (no dangling cache).
    for(int pass = 0; pass < 2; ++pass)
    {
        rocke_ir_builder_t b{};
        CHECK(rocke_ir_builder_init(&b, "c32_map_test") == ROCKE_OK);
        rocke_mfma_32x32_c_dist_reset();
        auto* k = ckc::guard_builder(&b, [&]() -> rocke_kernel_def_t* {
            rocke_value_t* lane
                = rocke_b_mod(&b, rocke_b_thread_id_x(&b), rocke_b_const_i32(&b, 64));
            for(int i = 0; i < 16; ++i)
                CHECK(rocke_mfma_32x32_c_row(&b, lane, i) != nullptr);
            CHECK(rocke_mfma_32x32_c_col(&b, lane, 0) != nullptr);
            CHECK(rocke_mfma_32x32_c_col(&b, lane, 2) != nullptr);
            rocke_b_ret(&b);
            return rocke_ir_builder_kernel(&b);
        });
        CHECK(k != nullptr);
        CHECK(rocke_ir_builder_status(&b) == ROCKE_OK);
        rocke_ir_builder_free(&b);
    }

    // Out-of-range elem_idx raises ROCKE_ERR_VALUE.
    for(int bad : {-1, 16})
    {
        rocke_ir_builder_t b{};
        CHECK(rocke_ir_builder_init(&b, "c32_oob") == ROCKE_OK);
        rocke_mfma_32x32_c_dist_reset();
        auto* k = ckc::guard_builder(&b, [&]() -> rocke_kernel_def_t* {
            rocke_value_t* lane = rocke_b_thread_id_x(&b);
            rocke_mfma_32x32_c_row(&b, lane, bad);
            return rocke_ir_builder_kernel(&b);
        });
        CHECK(k == nullptr);
        CHECK(rocke_ir_builder_status(&b) == ROCKE_ERR_VALUE);
        rocke_ir_builder_free(&b);
    }
}

// Value of `name` in `env`; a missing name is a reported failure, not an exception.
int64_t env_get(const std::map<std::string, int64_t>& env, const std::string& name)
{
    const auto it = env.find(name);
    CHECK(it != env.end());
    return it == env.end() ? INT64_MIN : it->second;
}

// Evaluates the serialized entry region for one lane. The 32x32 C helpers emit only
// gpu.thread_id and arith.{constant,add,mul,div,mod} on i32, so this pins the mapping
// itself rather than the IR text.
std::map<std::string, int64_t> eval_i32_ir(const std::string& text, int64_t lane)
{
    std::map<std::string, int64_t> env;
    std::istringstream in(text);
    for(std::string line; std::getline(in, line);)
    {
        const auto eq = line.find(" : i32 = ");
        if(eq == std::string::npos)
            continue;
        const auto name_at = line.find('%');
        const std::string name = line.substr(name_at, eq - name_at);
        const auto op_at = eq + std::string_view(" : i32 = ").size();
        const std::string op = line.substr(op_at, line.find(' ', op_at) - op_at);
        if(op == "gpu.thread_id")
        {
            env[name] = lane;
        }
        else if(op == "arith.constant")
        {
            const auto v = line.find("value = i:");
            CHECK(v != std::string::npos);
            env[name] = std::stoll(line.substr(v + std::string_view("value = i:").size()));
        }
        else
        {
            const auto open = line.find('(', op_at);
            const auto comma = line.find(',', open);
            const auto close = line.find(')', comma);
            const auto trim = [&](size_t from, size_t to) {
                const auto a = line.find('%', from);
                return line.substr(a, line.find_last_not_of(' ', to - 1) - a + 1);
            };
            const auto lhs = env.find(trim(open, comma));
            const auto rhs = env.find(trim(comma + 1, close));
            CHECK(lhs != env.end() && rhs != env.end());
            if(lhs == env.end() || rhs == env.end())
                continue;
            const int64_t a = lhs->second;
            const int64_t c = rhs->second;
            if(op == "arith.add")
                env[name] = a + c;
            else if(op == "arith.mul")
                env[name] = a * c;
            else if(op == "arith.div")
                env[name] = a / c;
            else if(op == "arith.mod")
                env[name] = a % c;
            else
                CHECK(!"unexpected op in the 32x32 C mapping IR");
        }
    }
    return env;
}

// The MFMA 32x32 C layout: lane l holds column l % 32; element e is row
// 8 * (e / 4) + 4 * (l / 32) + e % 4. n_tile32 shifts the column by 32 tiles.
void check_c32_mapping_values()
{
    constexpr int kTiles[] = {0, 1, 3};
    rocke_ir_builder_t b{};
    CHECK(rocke_ir_builder_init(&b, "c32_values") == ROCKE_OK);
    rocke_mfma_32x32_c_dist_reset();
    std::vector<std::string> row_names, col_names;
    auto* k = ckc::guard_builder(&b, [&]() -> rocke_kernel_def_t* {
        rocke_value_t* lane = rocke_b_thread_id_x(&b);
        for(int e = 0; e < 16; ++e)
        {
            rocke_value_t* row = rocke_mfma_32x32_c_row(&b, lane, e);
            CHECK(row != nullptr);
            row_names.push_back(row ? row->name : "");
        }
        for(int t : kTiles)
        {
            rocke_value_t* col = rocke_mfma_32x32_c_col(&b, lane, t);
            CHECK(col != nullptr);
            col_names.push_back(col ? col->name : "");
        }
        rocke_b_ret(&b);
        return rocke_ir_builder_kernel(&b);
    });
    CHECK(k != nullptr);
    char* text = nullptr;
    CHECK(rocke_ir_serialize(k, &text) == ROCKE_OK && text != nullptr);
    if(text != nullptr)
    {
        const std::string ir(text);
        std::free(text);
        for(int64_t lane = 0; lane < 64; ++lane)
        {
            const auto env = eval_i32_ir(ir, lane);
            for(int e = 0; e < 16; ++e)
                CHECK(env_get(env, row_names[e]) == 8 * (e / 4) + 4 * (lane / 32) + e % 4);
            for(size_t i = 0; i < col_names.size(); ++i)
                CHECK(env_get(env, col_names[i]) == lane % 32 + 32 * kTiles[i]);
        }
    }
    rocke_ir_builder_free(&b);
}

void check_dense_grid_and_block()
{
    int grid[3] = {}, block[3] = {};
    CHECK(rocke_dense_detail::grid(nullptr, false, 1, grid) == ROCKE_ERR_VALUE);
    CHECK(rocke_dense_detail::block(nullptr, block) == ROCKE_ERR_VALUE);

    auto make = []() {
        rocke_gfx950_attention_dense_spec_t s = rocke_gfx950_attention_dense_spec_default();
        s.base.batch = 2;
        s.base.seqlen_q = 512;
        s.base.seqlen_kv = 512;
        s.base.num_query_heads = 16;
        s.base.num_kv_heads = 4;
        s.base.head_size = 128;
        s.base.dtype = "bf16";
        s.base.causal = true;
        return s;
    };

    rocke_gfx950_attention_dense_spec_t cases[4] = {make(), make(), make(), make()};
    // 0: ordinary default
    // 1: kv_segments = 4 with qb_minor
    cases[1].kv_segments = 4;
    cases[1].base.nonpersist_decode = "qb_minor";
    // 2: persistent
    cases[2].base.persistent = true;
    cases[2].base.num_persistent = 256;
    // 3: lookahead (right_bound > 0) + smaller block_m
    cases[3].right_bound = 64;
    cases[3].base.block_m = 128;

    const int expected_grid[4][3] = {{2, 16, 2}, {8, 16, 2}, {256, 1, 1}, {4, 16, 2}};
    const int expected_block[4][3] = {{512, 1, 1}, {512, 1, 1}, {512, 1, 1}, {256, 1, 1}};
    for(size_t c = 0; c < 4; ++c)
    {
        CHECK(rocke_gfx950_attention_dense_grid(&cases[c], grid) == ROCKE_OK);
        CHECK(rocke_gfx950_attention_dense_block(&cases[c], block) == ROCKE_OK);
        for(int i = 0; i < 3; ++i)
        {
            CHECK(grid[i] == expected_grid[c][i]);
            CHECK(block[i] == expected_block[c][i]);
        }
    }
}

void check_fp8_kv_chunks_per_thread()
{
    int chunks = -1;
    char reason[256] = {};
    CHECK(
        rocke_attention_dense_fp8_kv_chunks_per_thread(64, 64, 256, &chunks, reason, sizeof(reason))
        && chunks == 2 && reason[0] == '\0');
    CHECK(rocke_attention_dense_fp8_kv_chunks_per_thread(
              64, 128, 512, &chunks, reason, sizeof(reason))
          && chunks == 2 && reason[0] == '\0');
    CHECK(rocke_attention_dense_fp8_kv_chunks_per_thread(64, 64, 256, nullptr, nullptr, 0));
    chunks = 99;
    CHECK(!rocke_attention_dense_fp8_kv_chunks_per_thread(
        32, 64, 1024, &chunks, reason, sizeof(reason)));
    CHECK(chunks == 0);
    CHECK(std::string(reason)
          == "fp8 KV sync loader: block_n*head_size=2048 must be divisible by "
             "threads*8=8192 (block_n=32, head_size=64, threads=1024); a tail chunk "
             "would need a bounds guard the loader does not emit");
    CHECK(!rocke_attention_dense_fp8_kv_chunks_per_thread(
        0, 64, 256, &chunks, reason, sizeof(reason)));
    CHECK(!rocke_attention_dense_fp8_kv_chunks_per_thread(
        64, 64, 0, &chunks, reason, sizeof(reason)));
}
} // namespace

int main()
{
    check_mfma_32x32x8_emit(rocke_f16(), "mfma_f32_32x32x8_f16");
    check_mfma_32x32x8_emit(rocke_bf16(), "mfma_f32_32x32x8_bf16");
    check_mfma_32x32x8_refusal(rocke_f32());
    check_mfma_32x32x8_refusal(nullptr);
    check_c32_mapping();
    check_c32_mapping_values();
    check_dense_grid_and_block();
    check_fp8_kv_chunks_per_thread();
    if(failures)
    {
        std::fprintf(stderr, "rocke_attention_dense_helpers: %d failures\n", failures);
        return 1;
    }
    std::puts("rocke_attention_dense_helpers: OK");
    return 0;
}
