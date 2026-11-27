// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
#pragma once

#include "rocke/ir.h"

#include <array>
#include <concepts>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <tuple>
#include <type_traits>
#include <utility>

// A borrowed C++20 interface to an initialized, live C builder. No new IR or ABI.
namespace rocke::author
{
class builder;
class value
{
    friend class builder;
    rocke_ir_builder_t* b_;
    rocke_value_t* v_;
    value(rocke_ir_builder_t* b, rocke_value_t* v)
        : b_(b)
        , v_(v)
    {
    }

public:
    rocke_ir_builder_t* owner() const
    {
        return b_;
    }
    rocke_value_t* raw() const
    {
        return v_;
    }
};

struct carried
{
    const char* name;
    value initial;
};

struct loop_options
{
    const char* iv_name = "i";
    bool unroll = false;
    bool elide_trailing_barrier = false;
};

namespace detail
{
using raw = rocke_value_t*;
using engine = rocke_ir_builder_t*;
inline void check_status(engine b)
{
    if(!rocke_ir_builder_ok(b))
        throw std::runtime_error(rocke_ir_builder_error(b));
}
inline raw checked(engine b, raw v)
{
    check_status(b);
    if(!v || !v->type)
        throw std::runtime_error("rocKE: builder did not return a typed value");
    return v;
}

// Move-only: bind a subexpression with let() to use its SSA value twice.
template <class F>
class recipe
{
    engine owner_;
    F fn_;

    engine release_owner()
    {
        if(!owner_)
            throw std::invalid_argument("rocKE: consumed expression");
        return std::exchange(owner_, nullptr);
    }

public:
    recipe(engine b, F f)
        : owner_(b)
        , fn_(std::move(f))
    {
    }
    recipe(recipe&& x)
        : owner_(x.release_owner())
        , fn_(std::move(x.fn_))
    {
    }
    engine owner() const
    {
        return owner_;
    }

private:
    template <class P, class T>
    friend P argument(engine, T&);

    raw take(engine b)
    {
        if(!b || owner_ != b)
            throw std::invalid_argument("rocKE: foreign or consumed expression");
        owner_ = nullptr; // single use, even if emission throws
        return checked(b, fn_());
    }
};
template <class T>
inline constexpr bool is_recipe = false;
template <class F>
inline constexpr bool is_recipe<recipe<F>> = true;
template <class T>
concept term = std::same_as<T, value> || is_recipe<T>;

template <class T>
void require_owner(engine b, const T& x)
{
    if constexpr(term<T>)
        if(x.owner() != b || !b)
            throw std::invalid_argument("rocKE: foreign or consumed operand");
}

template <class P, class T>
P argument(engine b, T& x)
{
    if constexpr(std::same_as<P, raw>)
    {
        if constexpr(std::same_as<T, value>)
            return x.raw();
        else if constexpr(is_recipe<T>)
            return x.take(b);
        else if constexpr(std::same_as<T, int>)
            return checked(b, rocke_b_const_i32(b, x));
        else if constexpr(std::same_as<T, float> || std::same_as<T, double>)
            return checked(b, rocke_b_const_f32(b, x));
        else
            static_assert(std::same_as<T, void>,
                          "expected value, expression, int or float literal");
    }
    else
        return x; // dtype, alignment, width, etc.: a C immediate, not an IR constant
}

template <class R, class... P, class... A>
auto pending(engine b, R (*fn)(engine, P...), A... args)
{
    (require_owner(b, args), ...); // reject a foreign child before emitting either subtree
    return [b, fn, args = std::tuple{std::move(args)...}]() mutable {
        return std::apply(
            [&](auto&... a) {
                // Unlike function arguments, braced initializer clauses run left to right.
                std::tuple<P...> prepared{argument<P>(b, a)...};
                return std::apply([&](auto... x) { return fn(b, x...); }, prepared);
            },
            args);
    };
}

// region_leave is a no-op on a sticky C error. Restore the saved insertion
// depth on every exit without clearing that error or undoing any emitted IR.
class region_scope
{
    engine b_;
    int depth_;

public:
    region_scope(engine b, rocke_region_t* region)
        : b_(b)
        , depth_(b->region_depth)
    {
        rocke_b_region_enter(b_, region);
        check_status(b_);
    }
    region_scope(const region_scope&) = delete;
    ~region_scope()
    {
        b_->region_depth = depth_;
    }
};

template <std::size_t N>
constexpr int count()
{
    static_assert(N <= std::numeric_limits<int>::max());
    return static_cast<int>(N);
}

// Build a fully initialized array in index order; there is no null value handle.
template <std::size_t N, class F>
std::array<value, N> value_array(F f)
{
    return [&]<std::size_t... I>(std::index_sequence<I...>) {
        return std::array<value, N>{f(I)...};
    }(std::make_index_sequence<N>{});
}
} // namespace detail

class builder
{
    detail::engine b_;

    template <std::size_t N>
    std::array<detail::raw, N> operands(const std::array<value, N>& vs) const
    {
        std::array<detail::raw, N> xs;
        for(std::size_t i = 0; i < N; ++i)
        {
            detail::require_owner(b_, vs[i]);
            xs[i] = vs[i].raw();
        }
        return xs;
    }

    template <std::size_t N>
    auto smem_indices(value smem, const std::array<value, N>& indices) const
    {
        static_assert(N > 0, "rocKE: SMEM access needs at least one index");
        detail::require_owner(b_, smem);
        auto type = smem.raw()->type;
        if(type->kind != ROCKE_TYPE_SMEM || !type->elem || type->rank != detail::count<N>())
            throw std::invalid_argument("rocKE: expected SMEM with one index per dimension");
        return operands(indices);
    }

    template <std::size_t N>
    void check_owners(const std::array<value, N>& xs) const
    {
        for(value x : xs)
            detail::require_owner(b_, x);
    }

    value global_param(const char* name, const rocke_type_t* elem, int align, bool read) const
    {
        if(!elem || align < 0)
            throw std::invalid_argument("rocKE: invalid global element type or alignment");
        rocke_param_opts_t opts{};
        if(read)
            opts.readonly = opts.readonly_set = true;
        else
            opts.writeonly = opts.writeonly_set = true;
        opts.align = align;
        opts.align_set = align != 0;
        return param(name, rocke_ptr_type(b_, elem, "global"), &opts);
    }

public:
    explicit builder(rocke_ir_builder_t& b)
        : b_(&b)
    {
    }
    // Only a value-returning, single-result C builder entry; no host callback DSL.
    template <auto Op, class... A>
    [[nodiscard]] auto call(A... a) const
    {
        auto fn = detail::pending(b_, Op, std::move(a)...);
        static_assert(std::same_as<decltype(fn()), detail::raw>);
        return detail::recipe{b_, std::move(fn)};
    }
    template <class E>
    value let(E e) const
    {
        detail::require_owner(b_, e);
        return value(b_, detail::argument<detail::raw>(b_, e));
    }
    template <auto Op, class... A>
    void statement(A... a) const
    {
        auto fn = detail::pending(b_, Op, std::move(a)...);
        static_assert(std::same_as<decltype(fn()), void>);
        fn();
        detail::check_status(b_);
    }
    value param(const char* name,
                const rocke_type_t* type,
                const rocke_param_opts_t* opts = nullptr) const
    {
        if(!type)
            throw std::invalid_argument("rocKE: param needs a type");
        return let(call<rocke_b_param>(name, type, opts));
    }
    // Eager shorthand: emit<Op>(args...) = let(call<Op>(args...))
    template <auto Op, class... A>
    value emit(A... a) const
    {
        return let(call<Op>(std::move(a)...));
    }

    // Lazy callable: op<Op>() returns a small bound callable forwarding to call<Op>
    template <auto Op>
    auto op() const
    {
        return [b = *this](auto... args) { return b.template call<Op>(std::move(args)...); };
    }

    // Generate: call f(int index) in ascending order and bind each result
    template <std::size_t N, class F>
    std::array<value, N> generate(F f) const
    {
        static_assert(N > 0, "rocKE: generate needs at least one element");
        static_assert(N <= std::numeric_limits<int>::max());
        return detail::value_array<N>([&](std::size_t i) { return let(f(static_cast<int>(i))); });
    }

    template <std::size_t N>
    value pack(const std::array<value, N>& lanes) const
    {
        static_assert(N > 0, "rocKE: pack needs at least one scalar");
        auto xs = operands(lanes);
        auto elem = xs.front()->type;
        if(elem->kind != ROCKE_TYPE_SCALAR)
            throw std::invalid_argument("rocKE: pack needs scalars");
        for(auto x : xs)
            if(!rocke_type_eq(x->type, elem))
                throw std::invalid_argument("rocKE: pack needs matching scalar types");
        return let(call<rocke_b_vec_pack>(xs.data(), detail::count<N>(), elem));
    }

    // Same vector LDS operations as the Python builder; width 1 loads a vector too.
    template <std::size_t N>
    value smem_load(value smem, const std::array<value, N>& indices, int width) const
    {
        auto xs = smem_indices(smem, indices);
        return let(call<rocke_b_smem_load_vN>(
            smem, xs.data(), detail::count<N>(), smem.raw()->type->elem, width));
    }
    template <std::size_t N>
    void smem_store(value smem, const std::array<value, N>& indices, value vec) const
    {
        detail::require_owner(b_, vec);
        auto xs = smem_indices(smem, indices);
        auto type = vec.raw()->type;
        bool vector = type->kind == ROCKE_TYPE_VECTOR;
        if(!rocke_type_eq(vector ? type->elem : type, smem.raw()->type->elem))
            throw std::invalid_argument("rocKE: smem_store element type mismatch");
        statement<rocke_b_smem_store_vN>(
            smem, xs.data(), detail::count<N>(), vec, vector ? type->count : 1);
    }

    std::array<value, 2> permlane32_swap(value lo, value hi) const
    {
        detail::raw low = nullptr, high = nullptr;
        statement<rocke_b_permlane32_swap>(lo, hi, &low, &high);
        return {value(b_, detail::checked(b_, low)), value(b_, detail::checked(b_, high))};
    }

    // Transform each component in increasing index order, repack the resulting scalars.
    template <int N, class F>
    value map_lanes(value v, F f) const
    {
        static_assert(N > 0);
        detail::require_owner(b_, v);
        if(v.raw()->type->kind != ROCKE_TYPE_VECTOR || v.raw()->type->count != N)
            throw std::invalid_argument("rocKE: map_lanes width mismatch");
        return pack(detail::value_array<N>(
            [&](int i) { return let(f(let(call<rocke_b_vec_extract>(v, i)))); }));
    }
    template <class F>
    value fold_lanes(value v, F combine) const
    {
        detail::require_owner(b_, v);
        if(v.raw()->type->kind != ROCKE_TYPE_VECTOR || v.raw()->type->count < 1)
            throw std::invalid_argument("rocKE: fold_lanes needs a nonempty vector");
        auto acc = let(call<rocke_b_vec_extract>(v, 0));
        for(int i = 1; i < v.raw()->type->count; ++i)
            acc = let(combine(acc, let(call<rocke_b_vec_extract>(v, i))));
        return acc;
    }
    // Project each extracted component before extracting the next; no implicit pack.
    template <std::size_t N, class Project>
    auto components(value v, int first, Project project) const
    {
        static_assert(N > 0);
        detail::require_owner(b_, v);
        auto t = v.raw()->type;
        if(t->kind != ROCKE_TYPE_VECTOR || first < 0 || first > t->count - detail::count<N>())
            throw std::invalid_argument("rocKE: invalid component window");
        return generate<N>([&](int i) { return project(emit<rocke_b_vec_extract>(v, first + i)); });
    }

    template <std::size_t N>
    auto components(value v, int first = 0) const
    {
        return components<N>(v, first, [](value x) { return x; });
    }

    template <std::size_t N, class F>
    auto map_values(const std::array<value, N>& xs, F f) const
    {
        check_owners(xs); // even a foreign last element must fail before the first callback
        return generate<N>([&](int i) { return f(xs[i]); });
    }

    template <std::size_t N, class F, class Project>
    value fold_values(const std::array<value, N>& xs, F combine, Project project) const
    {
        static_assert(N > 0);
        check_owners(xs);
        value acc = let(project(xs.front()));
        for(std::size_t i = 1; i < N; ++i)
        {
            value x = let(project(xs[i]));
            acc = let(combine(acc, x));
        }
        return acc;
    }

    template <std::size_t N, class F>
    value fold_values(const std::array<value, N>& xs, F combine) const
    {
        return fold_values(xs, std::move(combine), [](value x) { return x; });
    }

    // Bound each pair before processing the next; preserve an unpaired tail.
    template <std::size_t N, class F>
    value tree_reduce(std::array<value, N> level, F combine) const
    {
        static_assert(N > 0);
        check_owners(level);
        for(std::size_t n = N; n > 1; n = n / 2 + n % 2)
        {
            for(std::size_t i = 0; i < n / 2; ++i)
                level[i] = let(combine(level[2 * i], level[2 * i + 1]));
            if(n % 2)
                level[n / 2] = level[n - 1];
        }
        return level[0];
    }

    template <std::size_t K, std::size_t N>
    auto slice(const std::array<value, N>& xs, int first) const
    {
        static_assert(K > 0 && K <= N);
        if(first < 0 || static_cast<std::size_t>(first) > N - K)
            throw std::invalid_argument("rocKE: slice range out of bounds");
        check_owners(xs);
        return detail::value_array<K>([&](std::size_t i) { return xs[first + i]; });
    }

    // Width one is a scalar access, not a vector with a single component.
    template <std::size_t N, class Index>
    value load(value ptr, Index index, int align = 0) const
    {
        static_assert(N > 0);
        detail::require_owner(b_, ptr);
        detail::require_owner(b_, index);
        auto t = ptr.raw()->type;
        if(t->kind != ROCKE_TYPE_PTR || !t->pointee || align < 0)
            throw std::invalid_argument("rocKE: invalid global pointer or alignment");
        if constexpr(N == 1)
        {
            if(t->pointee == rocke_f16())
                return emit<rocke_b_global_load_f16>(ptr, std::move(index), align);
            return emit<rocke_b_global_load>(ptr, std::move(index), t->pointee, align);
        }
        else
            return emit<rocke_b_global_load_vN>(
                ptr, std::move(index), t->pointee, detail::count<N>(), align);
    }

    value input(const char* name, const rocke_type_t* elem, int align = 0) const
    {
        return global_param(name, elem, align, true);
    }
    value output(const char* name, const rocke_type_t* elem, int align = 0) const
    {
        return global_param(name, elem, align, false);
    }

    // Set the maximum workgroup size for this kernel.
    void workgroup_limit(int max_size) const
    {
        if(max_size <= 0)
            throw std::invalid_argument("rocKE: workgroup_limit requires positive size");
        auto kernel = rocke_ir_builder_kernel(b_);
        if(!kernel)
            throw std::runtime_error("rocKE: failed to get kernel");
        rocke_attr_set_int(b_, &kernel->attrs, "max_workgroup_size", (int64_t)max_size);
        detail::check_status(b_);
    }
    // Describe one scf.for body (once, irrespective of its dynamic trip count).
    // The array extent enforces the result count at compile time; types can
    // differ between slots, but are invariant for the lifetime of each slot.
    template <std::size_t N, class F>
        requires std::same_as<std::invoke_result_t<F&, value, const std::array<value, N>&>,
                              std::array<value, N>>
    std::array<value, N> for_fold(value lo,
                                  value hi,
                                  value step,
                                  const std::array<carried, N>& inits,
                                  F body,
                                  loop_options opts = {}) const
    {
        for(auto v : {lo, hi, step})
            detail::require_owner(b_, v);
        if(!rocke_type_eq(lo.raw()->type, hi.raw()->type)
           || !rocke_type_eq(lo.raw()->type, step.raw()->type))
            throw std::invalid_argument("rocKE: scf.for bound and step types must match");

        constexpr int n = detail::count<N>();
        std::array<rocke_iter_arg_t, N> args;
        for(std::size_t i = 0; i < N; ++i)
        {
            detail::require_owner(b_, inits[i].initial);
            args[i] = {inits[i].name, inits[i].initial.raw()};
        }
        auto loop = rocke_b_scf_for_iter(b_,
                                         lo.raw(),
                                         hi.raw(),
                                         step.raw(),
                                         args.data(),
                                         n,
                                         opts.iv_name,
                                         opts.unroll,
                                         opts.elide_trailing_barrier);
        detail::check_status(b_);
        if(!loop.op || !loop.body || loop.num_iter_vars != n || loop.op->num_results != n
           || (n != 0 && (!loop.iter_vars || !loop.op->results)))
            throw std::runtime_error("rocKE: incomplete scf.for handle");

        auto state_values = [&](detail::raw const* vs) {
            return detail::value_array<N>([&](std::size_t i) {
                auto v = detail::checked(b_, vs[i]);
                if(!rocke_type_eq(v->type, args[i].init->type))
                    throw std::runtime_error("rocKE: wrong scf.for state type");
                return value(b_, v);
            });
        };
        auto results = state_values(loop.op->results);
        const auto state = state_values(loop.iter_vars);
        auto iv = detail::checked(b_, loop.iv);
        detail::region_scope region(b_, loop.body);
        auto next = operands(body(value(b_, iv), state));
        for(std::size_t i = 0; i < N; ++i)
            if(!rocke_type_eq(next[i]->type, args[i].init->type))
                throw std::invalid_argument(
                    "rocKE: scf.for yield type does not match initial value");
        rocke_b_scf_yield(b_, next.data(), n);
        detail::check_status(b_);
        return results;
    }

    template <class F>
    value for_fold(value lo, value hi, value step, value init, F body) const
    {
        return for_fold(
            lo, hi, step, std::array{carried{"acc", init}}, [&](value iv, const auto& state) {
                return std::array{let(body(iv, state[0]))};
            })[0];
    }
};

namespace detail
{
template <auto Integer, auto Floating>
raw binary(engine b, raw x, raw y)
{
    if(x->type == rocke_i32() && y->type == rocke_i32())
        return Integer(b, x, y);
    if(x->type == rocke_f32() && y->type == rocke_f32())
        return Floating(b, x, y);
    throw std::invalid_argument("rocKE: arithmetic needs matching i32 or f32 scalars");
}
template <class T>
concept literal = std::same_as<T, int> || std::same_as<T, float> || std::same_as<T, double>;
template <class L, class R>
concept operands = (term<L> && (term<R> || literal<R>)) || (literal<L> && term<R>);
template <auto I, auto F, class L, class R>
auto arithmetic(L x, R y)
{
    engine b;
    if constexpr(term<L>)
        b = x.owner();
    else
        b = y.owner();
    if(!b)
        throw std::invalid_argument("rocKE: consumed expression");
    return builder(*b).call<binary<I, F>>(std::move(x), std::move(y));
}
#define ROCKE_AUTHOR_BINARY(symbol, iop, fop)                    \
    template <class L, class R>                                  \
        requires operands<L, R>                                  \
    auto operator symbol(L x, R y)                               \
    {                                                            \
        return arithmetic<iop, fop>(std::move(x), std::move(y)); \
    }
ROCKE_AUTHOR_BINARY(+, rocke_b_add, rocke_b_fadd)
ROCKE_AUTHOR_BINARY(-, rocke_b_sub, rocke_b_fsub)
ROCKE_AUTHOR_BINARY(*, rocke_b_mul, rocke_b_fmul)
ROCKE_AUTHOR_BINARY(/, rocke_b_div, rocke_b_fdiv)
#undef ROCKE_AUTHOR_BINARY
} // namespace detail
using detail::operator+;
using detail::operator-;
using detail::operator*;
using detail::operator/;
} // namespace rocke::author
