// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
#include "rocke/ir_serialize.h"
#include "rocke/lower_llvm.h"
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <rocke/author.hpp>
#include <string>
#include <vector>

void gemm_flat(rocke_ir_builder_t&);
void gemm_expr(rocke_ir_builder_t&);
void energy_flat(rocke_ir_builder_t&);
void energy_expr(rocke_ir_builder_t&);
void gemm_bias_relu(rocke_ir_builder_t&);
void attn_p1(rocke_ir_builder_t&);
void attn_p2(rocke_ir_builder_t&);
namespace
{
struct kernel
{
    rocke_ir_builder_t ir;
    explicit kernel(const char* name)
    {
        if(rocke_ir_builder_init(&ir, name) != ROCKE_OK)
            throw std::runtime_error("init");
    }
    ~kernel()
    {
        rocke_ir_builder_free(&ir);
    }
    kernel(const kernel&) = delete;
    std::string text()
    {
        char* s = nullptr;
        if(rocke_ir_serialize(ir.kernel, &s) != ROCKE_OK || !s)
            throw std::runtime_error("serialize");
        std::string out(s);
        std::free(s);
        return out;
    }
};
using namespace rocke::author;

template <class Error = std::invalid_argument, class F>
void rejects(F f)
{
    try
    {
        f();
    }
    catch(const Error&)
    {
        return;
    }
    throw std::runtime_error("expected rejection");
}

template <class T>
concept public_take = requires(T x) { x.take(); };

template <class F>
concept two_slot_fold = requires(builder b, value v, std::array<carried, 2> args, F f) {
    b.for_fold(v, v, v, args, f);
};
template <std::size_t N>
using yield_fn = std::array<value, N> (*)(value, const std::array<value, 2>&);
static_assert(two_slot_fold<yield_fn<2>> && !two_slot_fold<yield_fn<1>>);
static_assert(!std::is_default_constructible_v<value>);

void contract()
{
    kernel k("contract"), other("other");
    builder b(k.ir), c(other.ir);
    auto x = b.let(2);
    auto foreign = c.let(3);
    auto before = k.text();
    auto pending = x + 3;
    static_assert(!std::is_copy_constructible_v<decltype(pending)>);
    static_assert(!public_take<decltype(pending)>);
    if(k.text() != before)
        throw std::runtime_error("construction emitted IR");
    rejects([&] { b.let((x + 1) * foreign); });
    rejects([&] { c.let(x + 1); });
    if(k.text() != before)
        throw std::runtime_error("mixed builders emitted IR");
    auto bound = b.let(std::move(pending));
    rejects([&] { b.let(std::move(pending)); });
    auto once = k.text();
    b.let(bound);
    b.let(bound);
    if(k.text() != once)
        throw std::runtime_error("bound value emitted again");
    rejects([&] { b.let(x + 1.5); });
}

void vector_contract()
{
    kernel k("vectors"), ref("vectors"), other("foreign");
    builder b(k.ir), c(other.ir);
    const int shape[] = {8, 16};
    auto tile = b.let(b.call<rocke_b_smem_alloc>(rocke_f16(), shape, 2, "tile"));
    auto row = b.let(0);
    auto col = b.let(4);
    auto [lo, hi] = b.permlane32_swap(row, col);
    b.pack(std::array{hi, lo});
    auto vec = b.smem_load(tile, std::array{row, col}, 4);
    b.smem_store(tile, std::array{col, row}, vec);

    // Byte parity checks the order of both swap results, vector components,
    // LDS indices and payload, and that each eager method emitted exactly once.
    auto* r = &ref.ir;
    auto* t = rocke_b_smem_alloc(r, rocke_f16(), shape, 2, "tile");
    auto* i = rocke_b_const_i32(r, 0);
    auto* j = rocke_b_const_i32(r, 4);
    rocke_value_t *low = nullptr, *high = nullptr;
    rocke_b_permlane32_swap(r, i, j, &low, &high);
    rocke_value_t* lanes[] = {high, low};
    rocke_b_vec_pack(r, lanes, 2, rocke_i32());
    rocke_value_t* ij[] = {i, j};
    auto* v = rocke_b_smem_load_vN_f16(r, t, ij, 2, 4);
    rocke_value_t* ji[] = {j, i};
    rocke_b_smem_store_vN_f16(r, t, ji, 2, v, 4);
    if(!rocke_ir_builder_ok(r) || ref.text() != k.text())
        throw std::runtime_error("eager vector/LDS operations differ from ordered C calls");

    auto f = b.let(1.0f);
    auto foreign = c.let(1);
    auto before = k.text();
    rejects([&] { b.pack(std::array{row, f}); });
    rejects([&] { b.pack(std::array{vec}); });
    rejects([&] { b.pack(std::array{row, foreign}); });
    rejects([&] { b.permlane32_swap(row, foreign); });
    rejects([&] { b.smem_load(tile, std::array{row, foreign}, 4); });
    rejects([&] { b.smem_store(tile, std::array{foreign, row}, vec); });
    rejects([&] { b.smem_store(tile, std::array{row, col}, foreign); });
    if(before != k.text() || !rocke_ir_builder_ok(&k.ir))
        throw std::runtime_error("invalid vector operands changed builder");
}

void loop_contract()
{
    kernel k("loop"), other("foreign");
    builder b(k.ir), c(other.ir);
    auto lo = b.let(0);
    auto hi = b.let(8);
    auto step = b.let(1);
    auto vec = b.pack(std::array{lo, step});
    std::array args{carried{"pos", lo}, carried{"pair", vec}};
    auto foreign = c.let(1);
    int calls = 0;
    auto body = [&](value iv, const std::array<value, 2>& state) {
        ++calls;
        if(std::string(iv.raw()->name) != "%j" || std::string(state[0].raw()->name) != "%pos"
           || std::string(state[1].raw()->name) != "%pair")
            throw std::runtime_error("wrong loop argument order or names");
        auto pos = b.let(iv + state[0]);
        // A fresh but structurally equal vector type is a valid yield.
        return std::array{pos, b.pack(std::array{iv, pos})};
    };
    auto before = k.text();
    rejects([&] { b.for_fold(lo, foreign, step, args, body); });
    rejects([&] { b.for_fold(lo, hi, step, std::array{args[0], carried{"pair", foreign}}, body); });
    if(calls || before != k.text())
        throw std::runtime_error("mixed loop inputs emitted IR");
    auto parent = rocke_b_current_region(&k.ir);
    auto [pos, pair] = b.for_fold(lo, hi, step, args, body, {"j", true, true});
    if(calls != 1 || rocke_b_current_region(&k.ir) != parent)
        throw std::runtime_error("loop callback or parent region contract violated");
    auto* op = pos.raw()->op;
    if(!op || op->num_results != 2 || !op->results || pos.raw() != op->results[0]
       || pair.raw() != op->results[1] || !rocke_type_eq(pos.raw()->type, lo.raw()->type)
       || !rocke_type_eq(pair.raw()->type, vec.raw()->type)
       || !rocke_attr_get_bool(&op->attrs, "unroll", false)
       || !rocke_attr_get_bool(&op->attrs, "elide_trailing_barrier", false))
        throw std::runtime_error("loop options or ordered results lost");
    if(op->num_regions != 1 || !op->regions || !op->regions[0])
        throw std::runtime_error("missing loop region");
    auto* region = op->regions[0];
    if(region->num_ops < 1 || !region->ops)
        throw std::runtime_error("empty loop region");
    auto* yield = region->ops[region->num_ops - 1];
    if(!yield || yield->opcode != ROCKE_OP_SCF_YIELD || yield->num_operands != 2 || !yield->operands
       || !yield->operands[0] || !yield->operands[1] || yield->operands[0]->type != rocke_i32()
       || !rocke_type_eq(yield->operands[1]->type, vec.raw()->type))
        throw std::runtime_error("missing or misordered loop yield");
}

// A failed kernel is not reusable, but the insertion point must always be
// restored, including when the sticky C error prevents region_leave itself.
template <class Error, class F>
void failed_loop(F fail, bool sticky = false)
{
    kernel k("failed_loop"), other("foreign");
    builder b(k.ir), c(other.ir);
    auto x = b.param("x", rocke_i32());
    auto f = b.let(0.0f);
    auto foreign = c.let(0.0f);
    auto parent = rocke_b_current_region(&k.ir);
    auto depth = k.ir.region_depth;
    rejects<Error>([&] {
        b.for_fold(
            x, x, x, std::array{carried{"a", x}, carried{"b", f}}, [&](value, const auto& state) {
                return fail(b, state, foreign);
            });
    });
    if(k.ir.region_depth != depth || rocke_b_current_region(&k.ir) != parent
       || rocke_ir_builder_ok(&k.ir) == sticky)
        throw std::runtime_error("failed loop changed parent region or lost C error");
}

void loop_failure_contract()
{
    failed_loop<std::invalid_argument>(
        [](builder&, const auto& s, value foreign) { return std::array{s[0], foreign}; });
    failed_loop<std::invalid_argument>(
        [](builder&, const auto& s, value) { return std::array{s[0], s[0]}; });
    failed_loop<std::logic_error>([](builder&, const auto&, value) -> std::array<value, 2> {
        throw std::logic_error("callback failed");
    });
    failed_loop<std::runtime_error>(
        [](builder&, const auto& s, value) {
            // Model a C boundary recording a sticky status instead of throwing.
            s[0].owner()->status = ROCKE_ERR_VALUE;
            return s;
        },
        true);
}

// Serialize the component sequence against independently ordered C calls. Five
// leaves distinguish a balanced tree with an odd tail from a left fold.
void component_api_contract()
{
    kernel k("components"), ref("components"), other("foreign");
    builder b(k.ir), c(other.ir);
    b.workgroup_limit(256);
    auto in = b.input("in", rocke_f16(), 16);
    auto out = b.output("out", rocke_f32(), 4);
    auto zero = b.let(0);
    auto scalar = b.load<1>(in, zero);
    auto vec = b.load<8>(in, zero);
    auto lanes = b.components<5>(vec, 2);
    auto as_float = b.op<rocke_b_cast_to_f32>();
    auto xs = b.map_values(lanes, as_float);
    auto [x, y] = b.slice<2>(xs, 3);
    if(x.raw() != xs[3].raw() || y.raw() != xs[4].raw())
        throw std::runtime_error("slice did not preserve the ordered bindings");
    auto subtract = [](value a, value z) { return a - z; };
    auto left = b.fold_values(lanes, subtract, as_float);
    auto tree = b.tree_reduce(xs, subtract);
    auto single = b.tree_reduce(std::array{scalar}, subtract);
    if(single.raw() != scalar.raw())
        throw std::runtime_error("singleton tree changed its value");
    b.statement<rocke_b_global_store>(out, zero, left - tree, 4);

    auto* r = &ref.ir;
    rocke_attr_set_int(r, &r->kernel->attrs, "max_workgroup_size", 256);
    rocke_param_opts_t ro{}, wo{};
    ro.readonly = ro.readonly_set = ro.align_set = true;
    ro.align = 16;
    wo.writeonly = wo.writeonly_set = wo.align_set = true;
    wo.align = 4;
    auto* src = rocke_b_param(r, "in", rocke_ptr_type(r, rocke_f16(), "global"), &ro);
    auto* dst = rocke_b_param(r, "out", rocke_ptr_type(r, rocke_f32(), "global"), &wo);
    auto* i = rocke_b_const_i32(r, 0);
    rocke_b_global_load_f16(r, src, i, 0);
    auto* v = rocke_b_global_load_vN_f16(r, src, i, 8, 0);
    rocke_value_t* parts[5];
    for(int j = 0; j < 5; ++j)
        parts[j] = rocke_b_vec_extract(r, v, j + 2);
    rocke_value_t* mapped[5];
    for(int j = 0; j < 5; ++j)
        mapped[j] = rocke_b_cast_to_f32(r, parts[j]);
    auto* acc = rocke_b_cast_to_f32(r, parts[0]);
    for(int j = 1; j < 5; ++j)
        acc = rocke_b_fsub(r, acc, rocke_b_cast_to_f32(r, parts[j]));
    auto* a = rocke_b_fsub(r, mapped[0], mapped[1]);
    auto* z = rocke_b_fsub(r, mapped[2], mapped[3]);
    auto* balanced = rocke_b_fsub(r, rocke_b_fsub(r, a, z), mapped[4]);
    rocke_b_global_store(r, dst, i, rocke_b_fsub(r, acc, balanced), 4);
    if(!rocke_ir_builder_ok(r) || ref.text() != k.text())
        throw std::runtime_error("component operations differ from ordered C calls");

    rejects([&] { b.components<9>(vec); });
    rejects([&] { b.components<5>(vec, 4); });
    rejects([&] { b.components<1>(scalar); });
    rejects([&] { b.slice<2>(xs, -1); });
    rejects([&] { b.slice<2>(xs, 4); });
    rejects([&] { b.load<1>(zero, zero); });
    rejects([&] { b.workgroup_limit(-1); });
    rejects([&] { b.workgroup_limit(0); });
    auto foreign = c.let(1.0f);
    rejects([&] { b.map_values(std::array{xs[0], foreign}, [](value t) { return t; }); });
    std::array mixed{xs[0], xs[1], foreign};
    auto never
        = [](value, value) -> value { throw std::logic_error("callback ran before owner check"); };
    rejects([&] { b.tree_reduce(mixed, never); });
    rejects([&] { b.tree_reduce(std::array{foreign}, never); });
    rejects([&] { b.fold_values(mixed, never); });
    rejects([&] { b.slice<1>(mixed, 0); });
    rejects([&] { b.components<2>(vec, std::numeric_limits<int>::max()); });
    rejects([&] { b.slice<2>(xs, std::numeric_limits<int>::max()); });
    rejects([&] { b.load<1>(foreign, zero + 1); });
    rejects([&] { b.input("bad", nullptr); });
    rejects([&] { b.output("bad", rocke_f32(), -1); });
    if(!rocke_ir_builder_ok(&k.ir) || k.text() != ref.text())
        throw std::runtime_error("invalid component operands changed builder");
}
using build = void (*)(rocke_ir_builder_t&);
using clock_type = std::chrono::steady_clock;
double batch(const char* name, build fn)
{
    constexpr int samples = 100;
    auto start = clock_type::now();
    for(int i = 0; i < samples; ++i)
    {
        kernel k(name);
        fn(k.ir);
        if(!rocke_ir_builder_ok(&k.ir))
            throw std::runtime_error(rocke_ir_builder_error(&k.ir));
    }
    return std::chrono::duration<double, std::micro>(clock_type::now() - start).count() / samples;
}
void compare(const char* name, build flat, build expr, bool bench)
{
    kernel a(name), b(name);
    flat(a.ir);
    expr(b.ir);
    if(!rocke_ir_builder_ok(&a.ir) || !rocke_ir_builder_ok(&b.ir) || a.text() != b.text())
        throw std::runtime_error(std::string(name) + ": flat / expr differ");
    std::cout << name << " flat/expr serialized IR identical\n";
    if(!bench)
        return;
    batch(name, flat);
    batch(name, expr);
    std::vector<double> ft, et;
    for(int i = 0; i < 15; ++i)
    {
        if(i % 2)
            et.push_back(batch(name, expr));
        ft.push_back(batch(name, flat));
        if(i % 2 == 0)
            et.push_back(batch(name, expr));
    }
    std::sort(ft.begin(), ft.end());
    std::sort(et.begin(), et.end());
    std::cout << name << " host_us flat=" << ft[7] << " expr=" << et[7]
              << " ratio=" << et[7] / ft[7] << "\n";
}

void dump(const std::filesystem::path& dir, bool llvm)
{
    auto emit = [&](const char* name, build fn) {
        kernel k(name);
        fn(k.ir);
        if(!rocke_ir_builder_ok(&k.ir))
            throw std::runtime_error(std::string(name) + ": " + rocke_ir_builder_error(&k.ir));
        std::ofstream out;
        out.exceptions(std::ios::failbit | std::ios::badbit);
        out.open(dir / (std::string(name) + (llvm ? ".ll" : ".ir")), std::ios::binary);
        if(llvm)
        {
            char* ll = nullptr;
            char error[ROCKE_ERR_MSG_CAP] = {};
            if(rocke_lower_kernel_to_llvm_ex(
                   k.ir.kernel, ROCKE_LLVM_FLAVOR_AUTO, "gfx950", &ll, error, sizeof(error))
                   != ROCKE_OK
               || !ll)
                throw std::runtime_error(std::string(name) + ": " + error);
            std::unique_ptr<char, decltype(&std::free)> storage(ll, std::free);
            out << ll;
        }
        else
            out << k.text();
        out.close();
    };
    emit("gemm", gemm_expr);
    emit("gemm_bias_relu", gemm_bias_relu);
    emit("energy", energy_expr);
    emit("attn_p1", attn_p1);
    emit("attn_p2", attn_p2);
}
}
int main(int argc, char** argv)
{
    try
    {
        if(argc == 3 && (std::string(argv[1]) == "--dump" || std::string(argv[1]) == "--llvm"))
        {
            dump(argv[2], std::string(argv[1]) == "--llvm");
            return 0;
        }
        bool bench = argc == 2 && std::string(argv[1]) == "--bench";
        if(argc != 1 && !bench)
            throw std::invalid_argument(
                "usage: rocke_author_expr [--bench | --dump DIR | --llvm DIR]");
        contract();
        vector_contract();
        loop_contract();
        loop_failure_contract();
        component_api_contract();
        compare("gemm", gemm_flat, gemm_expr, bench);
        compare("energy", energy_flat, energy_expr, bench);
        if(bench)
            dump(".", false);
        return 0;
    }
    catch(const std::exception& e)
    {
        std::cerr << e.what() << "\n";
        return 1;
    }
}
