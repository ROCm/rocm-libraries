# C++ expression authoring reference

**Choose the interface:** include `<rocke/author.hpp>` in a C++20 translation unit and use `rocke::author`. This is a source-level wrapper over the existing C builder, not another engine, compiler or launcher. In a build tree link `rocke_core`; with the installed `ckc` package use `find_package(ckc CONFIG REQUIRED)`, `target_compile_features(your_target PRIVATE cxx_std_20)` and `target_link_libraries(your_target PRIVATE ckc::rocke_core)`. No Python or HIP is needed to build IR. See the [runtime guide](../runtime/comgr_and_hipmodule.md) for compile/load/launch and numeric checks.

To compile and launch in a standalone C++ process, use the optional Linux
[native runtime component](../architecture/cpp_author_expressions.md#native-compilation-and-launch-no-python-in-the-application).

## Lookup by intent

| What you want | Public spelling | Emits now? |
|---|---|---|
| Use an initialized engine builder | `builder b(ir)` where `ir` is `rocke_ir_builder_t&` | No; borrows the arena |
| Declare a parameter in ABI order | `b.param(name, type, opts)`; `opts` defaults to `nullptr` | Yes |
| Describe a single-result operation | `b.call<rocke_b_…>(arguments_after_builder…)` | No; returns a move-only recipe |
| Save a result for use twice | `auto x = b.let(recipe);` for a **temporary**; `b.let(std::move(named_recipe))` otherwise | Yes; returns a copyable `value` |
| Scalar arithmetic | `+`, `-`, `*`, `/` on same-type i32 or f32 values/recipes (no implicit int-to-float promotion) | No |
| Emit a store, return, barrier or other void C entry | `b.statement<rocke_b_…>(arguments_after_builder…)` | Yes |
| Pack already-bound scalars | `b.pack(std::array{x,y,…})` | Yes; ordered, one element type |
| Make an index-ordered list of bound values | `b.generate<N>(fn)` calls `fn(0)` through `fn(N-1)` | Yes; binds each result before calling `fn` again |
| Extract an ordered window from an IR vector | `b.components<N>(vec, first)` (`first=0` by default) | Yes; N extracts, **no pack** |
| Transform bound components, reuse the result | `b.map_values(xs, fn)` | Yes; one call per element, no extract or pack added |
| Reduce bound components in a precise order | `b.fold_values(xs, combine)`, `b.fold_values(xs, combine, project)`, `b.tree_reduce(xs, combine)` | Yes; see below |
| Select part of a bound list | `b.slice<K>(xs, first)` | No IR; returns K checked bound values |
| Bind a primitive or make a callable for a transform | `b.emit<Op>(args...)`, `auto max = b.op<rocke_b_fmax>();` | `emit` eagerly binds; invoking the callable returns a **lazy** recipe |
| Aligned global read-only / write-only pointer; scalar or vector load | `b.input(name, elem, align)`, `b.output(name, elem, align)`, `b.load<N>(ptr, index, align)` | Eager; load width counts elements, width 1 is a scalar |
| Declare a maximum workgroup size | `b.workgroup_limit(threads)` | Sets the kernel attribute; does not launch the kernel |
| Visit the components of a vector | `b.map_lanes<N>(v, transform)`; `b.fold_lanes(v, combine)` | Yes; map extracts/transforms/packs; fold reduces left to right |
| Read or write a vector in LDS | `b.smem_load(tile, std::array{row,col}, width)`; `b.smem_store(tile, std::array{row,col}, vec)` | Yes; one bound index per dimension; width counts elements |
| Swap two wave-half values | `auto [lo, hi] = b.permlane32_swap(x, y);` | Yes; underlying op accepts i32, bitcast float bits explicitly |
| Loop with one accumulator | `auto v = b.for_fold(lo,hi,step,init,body);` where `body(iv,acc)` returns its successor | Yes; `body` builds the loop region once |
| Loop with N named accumulators | `b.for_fold(lo,hi,step,inits,body,opts)` as below | Yes; returns N bound values in declaration order |

`call` is the lookup route for IDs, loads, casts, MFMA and other existing single-result primitives. **Do not invent method names**: the [public C header](../../cpp/include/rocke/ir.h) gives the name and signature, and the [Python IRBuilder](../../python/rocke/core/ir.py) gives the twin. Availability of an op depends on its lowering and target. Example: `b.call<rocke_b_global_load_vN>(x, row * 4, rocke_f32(), 4, 0)` — the index is an SSA expression; `4` at the width position is a host immediate. In an SSA slot, `int` creates an i32 constant and `double`/`float` an f32 constant. In arithmetic, write `1.0` rather than `1` when adding to f32.

`map_lanes<N>` calls `transform(value component)`; all N returned components must have the same scalar type. `fold_lanes` calls `combine(value accumulator, value next_component)`, starting with component zero. Either callback may return a bound `value` or a single-use scalar expression; the helper binds it. For example, `b.map_lanes<4>(v, [](value x) { return x * 3.0; })` returns an emitted vector, and `b.fold_lanes(v, [](value a, value x) { return a + x; })` returns an emitted scalar. Neither helper moves data between GPU threads.

### A component list is not a GPU vector

A `std::array<value,N>` is a fixed-size **host** list of SSA handles, not another register vector or a set of wavefront threads. `components` extracts once so several consumers can reuse the values. `generate` is useful instead when extraction and arithmetic must be interleaved for Python byte parity. `slice` selects handles without making an IR op. Only `pack` materializes a vector. A scalar broadcast is explicit in the callback: capture the bound scalar and use it for each component.

For an interleaved extract/transform over a contiguous window, use `b.components<N>(vec, first, project)`. It binds `project(component)` before extracting the next component; `b.map_values(b.components<N>(vec), project)` extracts **all** components first. Pick the order your reference uses. Both return a reusable list, not a packed vector.

For example, a GEMM lane owns multiple accumulator entries from one output column. Load the column's bias once, apply bias and ReLU to each entry, then pack four entries for a grouped store:

```cpp
auto offset = b.load<1>(bias_ptr, col, 4);
auto zero = b.let(0.0);
auto maximum = b.op<rocke_b_fmax>();
auto active = b.map_values(b.components<16>(acc),
                           [&](value x) { return maximum(x + offset, zero); });
auto group = b.pack(b.slice<4>(active, 4 * g));
```

`fold_values` is a left fold; its optional `project(value)` executes just before that element is consumed, **not** as a separate map first. `tree_reduce` combines adjacent pairs left to right **one entire level at a time** and carries an odd tail unchanged; one element needs no combine. Neither algorithm silently replaces the other, reassociates a floating-point expression, or inserts a cross-thread shuffle. `xs` and any captured bound operands must belong to this builder. Use the vector forms (`map_lanes`/`fold_lanes`) instead when starting or ending with a single IR vector.

## Worked example: two loop-carried values

This complete builder body reads `n` floats, accumulating their sum and sum of squares. Its caller initializes/frees the engine builder and launches **one thread**. Braces order the initial values and the two returned values. For an existing Python twin, match its IV name, carry names, op order and barrier option exactly.

```cpp
#include <rocke/author.hpp>

void build_stats(rocke_ir_builder_t& ir)
{
    using namespace rocke::author;
    builder b(ir);
    const auto ptr = rocke_ptr_type(&ir, rocke_f32(), "global");
    auto x = b.param("X", ptr);
    auto out = b.param("Y", ptr);
    auto n = b.param("n", rocke_i32());
    auto lo = b.let(0);
    auto step = b.let(1);
    std::array init{carried{"sum", b.let(0.0)}, carried{"squares", b.let(0.0)}};
    auto [sum, squares] = b.for_fold(lo, n, step, init,
        [&](value i, const std::array<value, 2>& state) {
            auto v = b.let(b.call<rocke_b_global_load>(x, i, rocke_f32(), 0));
            return std::array{b.let(state[0] + v), b.let(state[1] + v * v)};
        }, {.iv_name = "j", .elide_trailing_barrier = false});
    b.statement<rocke_b_global_store>(out, 0, sum, 0);
    b.statement<rocke_b_global_store>(out, 1, squares, 0);
    b.statement<rocke_b_ret>();
}
```

`carried` contains `{const char* name, value initial}`. `loop_options` defaults to IV `"i"`, `unroll=false`, `elide_trailing_barrier=false`; **Python's barrier default is different**. The multi-value body must return `std::array<value,N>`, with one result per initializer of the same type and from the same builder. Use `b.let(...)` to bind each expression before returning it. All state is SSA: a returned value describes the *next iteration*, not a mutation of a host variable. For a real four-value body and both settings of the barrier option see [attention.cpp](../../tests/core/author_expr/attention.cpp).

## Failure and ordering rules

- A recipe alone emits nothing; a bound `value` emits exactly once when first built. If the operand is reused, bind it before first use; copying a recipe is intentionally ill-formed. Do not access moved-from recipes or name their internal implementation types.
- Lazy children emit depth first, left to right when consumed. **Two eager calls in C++ sibling arguments are not sequenced.** Bind them in separate statements or use an ordered braced array. Ordinary C++ evaluation order is not changed for your own functions.
- A `value` borrows its builder's arena. Never reuse values after reset/free or let region-local values escape. `value::raw()` and `owner()` are interop handles, not lifetime extensions. Ordinary C immediate pointers (e.g. shape arrays and options) have their C lifetime requirements; do not defer an op past the lifetime of its arguments.
- The wrapper does not legalize unsupported ops or types. Treat an exception or failed builder as a failed build; do not serialize/launch it or assume it rolled back. Use public helpers for packed SSA operands and multi-output ops instead of manufacturing raw handle arrays. For a C operation the wrapper doesn't model, write a small, sequenced block against `ir.h` and obey its error contract.
- For Python parity, compare **serialized IR bytes** under both compilers, not just op counts. For correctness, also launch and compare actual output against a CPU reference; IR identity is not a numerical oracle.

## Examples and checks

- [GEMM and row reduction](../../tests/core/author_expr/expr.cpp): scalar vs vector shape, loop-carried MFMA accumulator, component reduction. Their [Python controls](../../tests/core/author_expr/reference.py) build the same IR.
- [Attention](../../tests/core/author_expr/attention.cpp): a four-value online softmax and double-buffered LDS; kernel-specific tile layout and math belong in the kernel, not this header.
- [Build and verification commands](../architecture/cpp_author_expressions.md#reproduce). The public surface is this header and namespace, not names in `detail`, a particular expression representation, a binary ABI for inline templates, or support for every operation on every architecture.
