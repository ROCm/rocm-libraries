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

## Native compilation and launch (no Python in the application)

On Linux with ROCm development packages, build the SDK with `-DROCKE_BUILD_RUNTIME=ON`.
The default core-only consumer has no HIP/COMGR dependency. From an external CMake project
use `find_package(ckc CONFIG REQUIRED COMPONENTS runtime)` and link `ckc::rocke_runtime`.
Include `<rocke_runtime/kernel.hpp>`. Call `rocke::compile_kernel(ir.kernel, target_id)`,
construct `rocke::Module` from `artifact.hsaco`, append `rocke::KernelArgs` in parameter order,
and call `rocke::launch` followed by `rocke::synchronize`. Keep buffers and arguments alive
and unchanged until completion. Use the HIP target ID including its feature suffixes.

[The native example](../../tests/core/author_expr/device.cpp) builds, compiles, launches and checks
ordinary GEMM, fused bias + ReLU GEMM and row energy without interpreting Python. Build the
`rocke_author_expr_native` target and run it with `--require-device` for a non-skipping gfx950
qualification. The helper uses the COMGR selected by the engine; it rejects LLVM backend options
that lack a positive entry in the SDK's measured compiler-option table.
