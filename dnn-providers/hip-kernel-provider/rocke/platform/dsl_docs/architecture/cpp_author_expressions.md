# Build and check a C++ expression kernel

Use the [public API reference](../reference/cpp_author_api.md) for `<rocke/author.hpp>`, component transformations, loop-carried values and expression lifetime. An initialized `rocke_ir_builder_t` owns every value. Its C++ authoring interface adds no IR dialect, device library, kernel cache or extra link dependency. Existing C builders need not migrate. The header's host component lists are not GPU wavefronts: a reduction over such a list does not implicitly synchronize threads.

The [worked GEMM](../../tests/core/author_expr/expr.cpp) builds a plain MFMA kernel and a fused alternative using one shared main loop. The epilogue computes `max(0, (A @ B)[m,n] + bias[n])` without storing intermediate logits. The [attention kernels](../../tests/core/author_expr/attention.cpp) use the same component handling but different reduction orders for online softmax and different global/LDS schedules. All layout and attention math is counted as kernel code; none is part of the header.

## Reproduce

From `rocke/platform`, with the platform requirements installed:

```sh
cmake -S . -B /tmp/rocke-author -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON
cmake --build /tmp/rocke-author --target rocke_author_expr
ctest --test-dir /tmp/rocke-author -R '^rocke_author_expr($|_parity$|_numeric$)' --output-on-failure
```

- `rocke_author_expr`: host-only ownership, ordering and failure-path regression, including an odd-width reduction against explicitly ordered C calls.
- `rocke_author_expr_parity`: serialize native and live Python builders independently; byte-compare two attention schedules, GEMM, bias + ReLU GEMM and row energy. Repeat with a second compiler for a cross-compiler check.
- `rocke_author_expr_numeric`: run the native executable to lower its own kernels to LLVM IR; the **test harness** compiles that text through COMGR, launches it through HIP, and checks independent CPU references. The builder does not execute Python. A machine without gfx950 skips this numeric test, not the host tests. To require hardware rather than accepting skip 77, run `PYTHONPATH=python python3 tests/core/author_expr/check_numeric.py /tmp/rocke-author/tests/rocke_author_expr --require-device`.

For an out-of-tree consumer, install the development headers and `ckc` package from the same revision, request C++20 and link `ckc::rocke_core`. Only the C API crosses the library ABI. Raw handles and pointer-valued C arguments retain their existing lifetime requirements. `detail` names and the concrete C++ types of lazy expressions are not public API.
