# hipTensor Testing Strategy

This document describes how hipTensor is tested today, which signals actually gate a merge, and
where the gaps are. It follows the ROCm-wide TESTING.md template.

It is written as an accurate description of the current state rather than an aspirational one.
Recording a gap is the point of the exercise — a gap written down is one that can be argued about
and closed.

---

## Component Overview

hipTensor is AMD's C++ library for tensor primitives accelerated by AMD GPU matrix cores (XDL/WMMA). It provides Contraction, Elementwise, and Reduction operations targeting CDNA (gfx908, gfx90a, gfx942, gfx950) and RDNA (gfx11xx, gfx12xx) architectures. hipTensor sits in the ROCm Expansion SDK layer, above the HIP runtime and directly above Composable Kernel (CK), which supplies all GPU kernels. Because every meaningful operation dispatches a CK kernel, nearly all behavior requires real AMD GPU hardware to validate; CPU-side testability is limited to argument validation, kernel selection logic, workspace calculation, and API lifecycle tests.

---

## Development Workflow

What a developer does between making a change and getting it merged.

**1. Build and install:**
```bash
cmake -B <build_dir> -DCMAKE_INSTALL_PREFIX=<prefix> .
cmake --build <build_dir> -- -j$(nproc)
cmake --install <build_dir> --component tests
```

**2. Run the tests that match what you touched:**

| You changed | Run this | Where | Needs a GPU |
|---|---|---|---|
| Any C++ source | `ctest` | Build tree | No (GPU-dependent tests will fail) |
| Contraction / elementwise / reduction logic | `ctest -L '^quick$'` | `<prefix>/bin/hiptensor` | Yes |
| Kernel selection or data types | `ctest -L '^standard$'` | `<prefix>/bin/hiptensor` | Yes |
| Performance-sensitive path | `./hiptensor_bench.py run --output-dir <dir> --label bench-quick` | `<prefix>/bin/hiptensor/bench/scripts` | Yes |

> **Run in parallel:** add `-j$(nproc)` (or `-j <N>`) to any validation run — e.g. `ctest -L '^standard$' -j$(nproc)` — to run test binaries concurrently. Do **not** parallelize the `bench` tier: concurrent runs contend for the GPU and corrupt timing measurements.

**3. Add the right kind of test.** See [Choosing the Right Test Type](#choosing-the-right-test-type).

**4. Open the PR** targeting `develop`. Standard-tier tests (`-L '^standard$'`) are the integration merge gate.

---

## Testing Strategy and Layers

### Unit Testing Strategy

**Purpose:** Validate hardware-independent logic without dispatching a GPU kernel.

Unit tests live in `test/00_unit/` and are built with the `add_hiptensor_unit_test()` CMake function, which links against `hiptensor::hiptensor` and GoogleTest. Most do **not** launch kernels. The test binaries are:

| Binary | What it tests |
|---|---|
| `logger_test` | Logger singleton identity, callback registration, log-level filtering, file-sink behavior |
| `yaml_test` | YAML config parsing and round-trip correctness |
| `elementwise_op_test` | CPU-side elementwise operator type traits and identity/scale op correctness |
| `util_test` | Utility helpers (type conversion, scalar reads and writes per compute type, including at unaligned addresses, index math, stride, element-space and contiguity calculation, and how log messages name a mode) |
| `check_error_test` | The `CHECK_HIP_ERROR` and `CHECK_HIPTENSOR_ERROR` macros of the samples and tests (`test/hiptensor_check_error.h`): `hiptensor.h` doesn't define them; a failed status (also one held in a caller's variable named `status`) is printed with its name and code and exits with `EXIT_FAILURE`, a successful one continues; a check is a single statement (it can be an `if` branch followed by `else`). CPU only, no device work |
| `hiptensor_options_test` | CLI/env option parsing (`--hot_runs`, `--cold_runs`, `-y`, `HIPTENSOR_*` env vars) |
| `plan_lifetime_test` | Plan object lifetime: using a permutation plan after its descriptor or preference object is destroyed. Despite living in `00_unit/`, it allocates device memory and launches a real permute kernel, so it **requires a GPU** and is registered as a device tier test |
| `plan_cache_lru_test` | Plan cache file round trip and LRU eviction: writing the cache to a file and then destroying the handle, a full cache evicting its least recently used line for a new problem, and updating an existing line without evicting. Also checks that the cache's internal priority queue is move-only. Launches a permute kernel to add a cache line, so it **requires a GPU** and is registered as a device tier test; skipped when `HIPTENSOR_DISABLE_PLAN_CACHE` is set |
| `plan_cache_api_test` | Argument checks of `hiptensorHandleResizePlanCache`, `hiptensorHandleWritePlanCacheToFile`, and `hiptensorHandleReadPlanCacheFromFile`: a `NULL` handle returns `NOT_INITIALIZED`; a `NULL` `fileName` or `numCachelinesRead`, or `numEntries` of 0, returns `INVALID_VALUE`; with `HIPTENSOR_DISABLE_PLAN_CACHE` set (by the test itself), a read succeeds and reports 0 cache lines. No kernel launch |
| `plan_cache_file_test` | The plan cache file format: `hiptensorHandleWritePlanCacheToFile` writes a header (magic, format version 1, platform, device architecture without target features, compute unit count) and the lines least recently used first, and a file read back keeps them in that order; `hiptensorHandleReadPlanCacheFromFile` refuses a file without the header (the layout of earlier versions) with `INVALID_VALUE`, a file of another format version, platform, device architecture or compute unit count with `NOT_SUPPORTED`, and a damaged file (truncated, data after the last line, more lines than the cache holds, a key twice) with `IO_ERROR`, leaving the plan cache and `numCachelinesRead` unchanged. Creates a hipTensor handle but launches no kernel; skipped when `HIPTENSOR_DISABLE_PLAN_CACHE` is set |
| `plan_cache_key_test` | The plan cache keys of every backend, Composable Kernel included: problems that differ only in an operator, an alignment, the scalar type, the trinary contraction's output, or the ranks of their operands (same lengths, strides and modes concatenated over the operands) get different keys, as do the backends, and every pair of strides up to 256 of a 64x64 operand gives its own key; the operator of an operand that is not given is part of the key, as kernel selection reads it. CPU only |
| `plan_cache_collision_test` | Problems that differ only in a unary operator (a permutation with `IDENTITY` and with `SQRT` on A), or only in the ranks of their operands (`D(m,n) = A(m,n) + C(m)` and `D(m,n) = A(m) + C(n,m)`), each get their own plan cache line on the Composable Kernel backend; the lines are counted by writing the cache to a file and reading it back. Launches small permute and elementwise binary kernels, so it **requires a GPU** and is registered as a device tier test; skipped when `HIPTENSOR_DISABLE_PLAN_CACHE` is set or no kernel runs a problem |
| `backend_seam_test` | Backend selection through the public API for every operation (contraction, trinary contraction, permutation, elementwise binary and trinary, reduction): the Composable Kernel backend serves plans by default and with `HIPTENSOR_BACKEND=ck`; unknown `HIPTENSOR_BACKEND`, `HIPTENSOR_BACKEND_FALLBACK` and `HIPTENSOR_BACKEND_AB` values are refused; a backend that declines a problem (or isn't built) falls back to the Composable Kernel backend, or returns `NOT_SUPPORTED` (or `ARCH_MISMATCH` when the backend has no kernels for the device) with `HIPTENSOR_BACKEND_FALLBACK=0`; `HIPTENSOR_BACKEND_AB` doesn't change the result; executions run on the caller's stream; a plan runs only with a handle of its device; a contraction's workspace estimate needs a plan preference; kernel cache argument checks. Launches kernels, so it **requires a GPU** and is registered as a device tier test. It's skipped only on an unsupported host device, not on `HIPTENSOR_STATUS_ARCH_MISMATCH`, which it prints itself |
| `bench_perf_model_test` | The benchmark columns of the test clients: the statistics of a list of call times, the lower bound of `--min_bench_ms` (the timing loop itself needs a GPU and runs in the device tests), contraction FLOPs and bytes found from the modes (any mode order, complex, C read only when beta is not zero), the contraction problem classes (checked on TCCG contractions), the elementwise and reduction classes, the CSV column count, the number of copies for cache flushing and its cap, the flush options, and (on a GPU, skipped without one) that every copy of the rotating operand buffers holds the operands |
| `batched_contraction_test` | `hiptensorCreateContraction` / `hiptensorCreateContractionTrinary` return `HIPTENSOR_STATUS_NOT_SUPPORTED` for batched modes (a mode shared by both inputs and the output) and accept non-batched ones. No kernel launch |
| `contraction_pack_util_test` | Layout helpers of the complex contractions, which split each tensor into packed real and imaginary buffers: the packed strides of normalized padded, row-major and non-unit-stride tensors keep the unit stride of the last mode of each mode group (so the kernels keep their vector access), packed tensors keep their strides, and the strided layout map drops modes of extent 1, enumerates the elements in destination-stride order, visits every element of both layouts once, and is the identity between equal layouts. CPU only |
| `contraction_mode_validation_test` | Contraction mode validation: `hiptensorCreateContraction` / `hiptensorCreateContractionTrinary` return `NOT_SUPPORTED` for a mode repeated within a tensor, a mode of extent above 1 carried by one tensor only, or a C (trinary: D) that does not carry the output's modes, and `INVALID_VALUE` for a mode with different extents in two tensors; they accept a C whose modes are reordered. With the Composable Kernel backend, a mode of extent 1 carried by A only or D only gets a plan, while `hiptensorCreatePlan` and `hiptensorEstimateWorkspaceSize` return `NOT_SUPPORTED` (leaving the plan handle unchanged) for a contraction step without an M or N mode or with more than 6 M modes; a complex contraction whose C is laid out differently from D gets a plan, as a real one does. Creating the plans of the accepted cases times the candidate kernels on tiny tensors, with the estimated workspace. The error messages name numeric modes (as in the bench configs) by their value |
| `elementwise_mode_test` | Elementwise mode validation: subset and reordered input modes are accepted; a mode missing from the output or repeated within a tensor returns `NOT_SUPPORTED`; a shared mode with mismatched extents returns `INVALID_VALUE`; a permute or trinary op whose output data type differs from its input's returns `NOT_SUPPORTED` from `hiptensorCreatePlan`, leaving the plan handle unchanged. Launches no kernel |
| `tensor_descriptor_test` | `hiptensorCreateTensorDescriptor` argument validation: a `NULL` `desc` returns `NOT_INITIALIZED`; `NULL` `lens` with modes or a non-positive extent returns `INVALID_VALUE`; a negative stride returns `NOT_SUPPORTED`; the output descriptor is untouched on error; packed, explicit, gapped, and zero strides and rank-0 tensors are accepted. No kernel launch |
| `elementwise_plan_check_test` | `hiptensorCreatePlan` returns `NOT_SUPPORTED` (leaving the plan handle unchanged) for a permutation, binary, or trinary operation whose output rank has no elementwise kernel (rank 1 or 7), and creates plans for supported ranks; `hiptensorEstimateWorkspaceSize` agrees, refusing the problems the plan refuses. Creates a hipTensor handle and descriptors but launches no kernel |
| `elementwise_instance_selection_test` | Tuned hyper-parameter lookup for permutation instances: extents above the largest tuned edge of the rank 2 and 3 tables use the last edge's entry instead of reading past the table. No kernel launch |
| `operator_validation_test` | Operator argument validation at descriptor creation: for permute, elementwise binary/trinary, reduction, and binary/trinary contraction, a per-operand operator (`opA`..`opD`) that is not unary, or a combining operator (`opAC`, `opAB`, `opABC`, `opReduce`) other than `ADD`/`MUL`/`MAX`/`MIN`, returns `INVALID_VALUE`, including values outside `hiptensorOperator_t`; the operator of an operand that is not given (contraction `opC` without C, trinary contraction `opD` without D) accepts any value. Contraction cases skip on `ARCH_MISMATCH`. Creates a hipTensor handle and descriptors but launches no kernel |
| `reduction_mode_test` | CPU reduction reference mode handling: an output mode that the input carries is reduced; an output mode missing from the input returns `NOT_SUPPORTED`, as `hiptensorCreateReduction` does. Creates a hipTensor handle and descriptors but launches no kernel |
| `reduction_plan_check_test` | Reduction shape checks: `hiptensorCreateReduction` returns `NOT_SUPPORTED` (handing back no descriptor) when D's descriptor or modes differ from C's, a mode is repeated within A or C, or C carries a mode A doesn't, and `INVALID_VALUE` when a mode of C has a different extent in A; with the Composable Kernel backend, `hiptensorCreatePlan` (leaving the plan handle unchanged) and `hiptensorEstimateWorkspaceSize` return `NOT_SUPPORTED` for an input of rank 7 and for FP32 tensors with an FP16 compute type, and plan a reduction to a reordered subset of A's modes. Creates a hipTensor handle and descriptors but launches no kernel |
| `compute_descriptor_test` | Every operation descriptor create function (contraction, trinary contraction, permutation, elementwise binary and trinary, reduction) hands back no descriptor for a compute descriptor without a scalar type: it returns `NOT_SUPPORTED` for the integer descriptors (`HIPTENSOR_COMPUTE_DESC_8U`, `_8I`, `_32U`, `_32I`) and `INVALID_VALUE` for `HIPTENSOR_COMPUTE_DESC_NONE` and a value that is not an enumerator. It accepts `HIPTENSOR_COMPUTE_DESC_32F`. Creates a hipTensor handle and descriptors but launches no kernel |
| `tensor_size_limit_test` | `hiptensorCreatePlan` returns `HIPTENSOR_STATUS_NOT_SUPPORTED` for tensors the kernels cannot address: a permutation, elementwise binary operation, reduction, or contraction with a tensor spanning 2^31 bytes, a permutation whose padded strides make a tensor of four elements span more than 2^31 bytes, a trinary contraction whose intermediate `A * B` tensor spans 2^31 bytes, and an f64 permutation with a transposed input of 2^29 bytes; the permutation, elementwise binary, reduction, contraction, and f64 cases just below their limits, the f64 permutation at 2^29 bytes with the output's layout, and an f64 reduction that keeps every mode of A with a transposed output of 2^29 bytes (it doesn't run on the elementwise kernels) are planned. Creates a hipTensor handle, descriptors, and plans but allocates no tensor memory and launches no kernel |
| `elementwise_broadcast_test` | Elementwise broadcast results for permute, binary, and trinary (inputs carrying a subset of the output modes). Launches kernels, so it **requires a GPU** |
| `api_attribute_test` | Attribute accessors (`hiptensorOperationDescriptorSetAttribute`/`GetAttribute`, `hiptensorPlanPreferenceSetAttribute`, `hiptensorPlanGetAttribute`): a `NULL` handle or object returns `NOT_INITIALIZED`, a `NULL` buffer or a buffer whose size doesn't match the attribute returns `INVALID_VALUE` and copies nothing, unknown attributes return `NOT_SUPPORTED`; values round-trip, padding takes one `uint32_t` per output mode and one output element for the value, and setting it leaves the other attributes intact. Creates a permutation plan but launches no kernel |
| `concurrency_test` | Thread safety of execution. Four threads run the same problem at once (scale, bilinear, and trinary contraction; permute; elementwise binary and trinary; reduction), each with its own inputs, output, and stream, with one plan per thread and with one plan shared by all threads. Every result is compared bit for bit with a single-threaded call (integer-valued FP32 inputs keep results exact regardless of accumulation order). `Serial` (calls under one mutex) and `Broken` (thread 1 given thread 0's inputs) controls prove the harness detects a swapped result. Also covers concurrent brute-force plan creation, concurrent workspace estimation, and `HIPTENSOR_AUTOTUNE_MODE_INCREMENTAL` (`ConcurrencyAutotuneTest`): concurrent calls on a shared plan each try a different candidate and the round caches one of them, a call that returns early does not stall its round, interleaved problems are tuned separately, an incremental count of 0 caches the first call or joins an open round, plans of one problem with different counts share a round, and plans with different unary operators do not; these skip under `HIPTENSOR_DISABLE_PLAN_CACHE`. `ConcurrencyPermuteTest` executes a shared permutation plan from several threads with alternating alphas (checked through the kernel ids in the performance trace and the plan cache file). Launches kernels, so it **requires a GPU**; contraction cases skip on architectures without contraction kernels (e.g. gfx12). `HIPTENSOR_CONCURRENCY_ITERS` overrides the 300 calls per thread |
| `scalar_alignment_test` | Complex FP64 and FP32 bilinear contractions whose alpha and beta are stored at addresses not aligned to the complex scalar type (8 mod 16 for FP64, 4 mod 8 for FP32), checked against a host reference. Launches kernels, so it **requires a GPU** and is registered as a device tier test; each case skips on architectures without the matching complex contraction kernels |
| `brute_force_selection_test` | Device memory handling of the brute-force kernel selection of `hiptensorCreatePlan` (FP32 contraction, `HIPTENSOR_ALGO_DEFAULT`, Composable Kernel backend): a workspace limit larger than the device memory makes the selection's workspace allocation fail, and plan creation returns `HIPTENSOR_STATUS_ALLOC_FAILED` without losing device memory (the 16 MiB tensors it allocated before are freed, checked with `hipMemGetInfo`) or leaving a HIP error behind; a small contraction is then planned. Allocates device memory and launches small contraction kernels, so it **requires a GPU**; it's registered once under `comprehensive` (nesting into `full`), with `RUN_SERIAL`, and not in the `quick`, `standard` or FFM tiers; skips on architectures without contraction kernels |
| `create_plan_args_test` | Argument handling of `hiptensorCreatePlan`, `hiptensorEstimateWorkspaceSize`, and `hiptensorCreatePlanPreference`: a null handle, plan pointer, descriptor, plan preference, workspace size pointer, or preference pointer returns `HIPTENSOR_STATUS_NOT_INITIALIZED` and leaves the caller's plan handle unchanged; a plan creation that fails afterwards (no kernel selected because the preference holds an unknown algorithm) leaves it unchanged too. Creates a hipTensor handle and descriptors but launches no kernel |
| `api_exception_test` | No exception leaves the C API: an exception thrown inside an API function (here by a logger callback) is returned as `HIPTENSOR_STATUS_ALLOC_FAILED` for `std::bad_alloc` and `HIPTENSOR_STATUS_INTERNAL_ERROR` for any other exception, `hiptensorGetHiprtVersion` returns -1 and `hiptensorGetErrorString` still returns the status name, and a create function that fails this way, also after allocating the object (`hiptensorCreateContractionTrinary`), leaves its output argument unchanged; every execute function (`hiptensorPermute`, `hiptensorElementwiseBinaryExecute`, `hiptensorElementwiseTrinaryExecute`, `hiptensorReduce`, `hiptensorContract`, `hiptensorContractTrinary`, Composable Kernel backend) that fails this way returns before writing its output and leaves no HIP error behind, also when the exception follows a failed HIP call; the library keeps working afterwards, and each execute function then gives the result of a host loop. Launches small FP32 kernels, so it **requires a GPU**; the contraction cases skip on architectures without contraction kernels |
| `contraction_runnable_selection_test` | Contraction kernel selection only picks kernels that can run the problem. Host-only cases with mock kernels check that the candidates that can run every problem within the workspace limit are kept in order, that `NOT_SUPPORTED` or `INSUFFICIENT_WORKSPACE` is returned when none is kept, that a kernel is checked with alpha and beta given in its compute type, and that no kernel is checked (or kept) for a problem whose output has no mode of A or no mode of B alone, or with more than six modes in its M, N or K group, or whose output has a mode of extent above 1 that neither input carries (one of extent 1 is accepted). Device cases plan and run FP32 contractions with the Composable Kernel backend: `HIPTENSOR_ALGO_ACTOR_CRITIC` on a problem its table names no kernel for, and a trinary contraction whose first step only some of the kernels that can run the second step can run, with `HIPTENSOR_ALGO_DEFAULT` and `HIPTENSOR_ALGO_ACTOR_CRITIC`; results must match a host loop bit for bit. `ModeGroupSelectionTest` expects `hiptensorCreatePlan` to return `NOT_SUPPORTED`, leaving the plan handle unchanged, with both algorithms for `D[n] = A[k] * B[n,k]`, `D[m] = A[m,k] * B[k]`, a contraction with seven contracted modes, and a trinary contraction whose first step `T[m] = A[k] * B[k,m]` has no mode of A in its output; `TrinaryTypeSelectionTest` expects the same for an FP32 trinary contraction with an FP16 C. The CTest entry `contraction_runnable_selection_test_row_major_tables` runs the `ActorCriticRowMajorTablesTest` cases with `HIPTENSOR_DEFAULT_STRIDES_COL_MAJOR=OFF`, whose actor-critic tables name a kernel that can't run the column-major problems; they're skipped in the other runs. Launches kernels, so it **requires a GPU**; like `concurrency_test` it's registered once under `quick` (nesting into the higher tiers, the row-major entry too) and not in the FFM tiers |
| `contraction_workspace_estimate_test` | Workspace of FP32 contraction and trinary contraction plans with the Composable Kernel backend. `hiptensorEstimateWorkspaceSize` with a new plan preference (`HIPTENSOR_WORKSPACE_MIN`, `DEFAULT`, `MAX`) gives a limit that plan creation accepts and that covers `HIPTENSOR_PLAN_REQUIRED_WORKSPACE`; a plan created with a much larger limit requires no more than the largest estimate, not its limit, and runs with exactly the workspace it requires; a trinary contraction requires at least its intermediate tensor, and plan creation with a smaller limit returns `HIPTENSOR_STATUS_INSUFFICIENT_WORKSPACE` and leaves the caller's plan handle unchanged; the estimate of a trinary contraction with an FP16 C, which no kernel can run, is its intermediate tensor alone, and plan creation returns `HIPTENSOR_STATUS_NOT_SUPPORTED`. Launches kernels, so it **requires a GPU**; like `concurrency_test` it's registered once under `quick` (nesting into the higher tiers) and not in the FFM tiers |

The rocKE backend's tests are built only with `-DHIPTENSOR_ENABLE_ROCKE_BACKEND=ON` (the JIT tests also need `HIPTENSOR_ENABLE_ROCKE_JIT`, the default with the rocKE backend):

| Binary or CTest name | What it tests |
|---|---|
| `rocke_backend_test` | The rocKE backend's kernels through the public API (`HIPTENSOR_BACKEND=rocke`, no fallback) for every operation, checked against loop references, without the cases on tensors of 2 GiB and more. Launches kernels, so it **requires a GPU** with a rocKE kernel pack |
| `rocke_backend_test_large` | `rocke_backend_test`'s cases on tensors of 2 GiB and more (`RockeLargeIndex`, `RockeLargeContraction`, `RockeHugeContraction`, `RockeHugeTensor`, tens of GiB of device and host memory), one test at a time (`RUN_SERIAL`) |
| `rocke_backend_test_f64_route` | `rocke_backend_test`'s contraction cases with `HIPTENSOR_ROCKE_CONTRACTION_ROUTE=f64` (every contraction on the f64 route) |
| `rocke_select_model_test` | The shipped selection models (`HIPTENSOR_ROCKE_SELECT_MODEL_DIR`) read and walked by the library's model code against the exporter's check vectors (`<class>.check`). CPU only |
| `rocke_pack_manifest_test` | The C++ pack builder lists the kernels, attributes, routes and JIT classes of rocKE's manifests (`library/builders/hiptensor/manifests` of `HIPTENSOR_ROCKE_SOURCE_DIR`). No GPU, no compile; added only when the builder is built and the manifests exist |
| `rocke_pack_cross_check_test` | rocKE's cross-check of the pack builder against rocKE's Python writer, byte for byte. Needs a Python with pytest; no GPU, long (every kernel compiles twice) |
| `rocke_jit_test` | The JIT and the kernel cache (with `HIPTENSOR_ENABLE_ROCKE_JIT`). **Requires a GPU** |
| `rocke_gett_jit_test` | The contraction JIT (rocKE's tensor GETT planner at plan creation), compared with rocKE's route tables (with `HIPTENSOR_ENABLE_ROCKE_JIT`). **Requires a GPU** |
| `rocke_backend_test_jit` | Every `rocke_backend_test` case (without the large ones) with every elementwise launch specialized (`HIPTENSOR_ROCKE_TEST_JIT=1`, `HIPTENSOR_ROCKE_JIT=all`; with `HIPTENSOR_ENABLE_ROCKE_JIT`) |

In the installed tests, these run in the `quick` tier (and so in every tier) like the host tests, with the same environment settings: `rocke_backend_test` (without its cases on tensors of 2 GiB and more), `rocke_backend_test_f64_route`, `rocke_select_model_test` (reading the models installed in `bin/hiptensor/rocke_select`; it fails when `HIPTENSOR_ROCKE_TEST_SELECT_MODEL_DIR` names a missing directory and skips when the directory holds no models), and, with the JIT, `rocke_jit_test`, `rocke_gett_jit_test` and `rocke_backend_test_jit` (also without the large cases). The large cases (`RockeLargeIndex`, `RockeLargeContraction`, `RockeHugeContraction`, `RockeHugeTensor`, which need tens of GiB of device and host memory) run as `rocke_backend_test_large` in the `full` tier, one test at a time (`RUN_SERIAL`). The rocKE tests are skipped only on an unsupported host device: the shared test main reports a device hipTensor doesn't support, and the rocKE device tests report a device that isn't a rocKE target (`HIPTENSOR_ROCKE_SUPPORTED_TARGETS`), where the rocKE backend declines every problem; a missing kernel pack on a rocKE target fails. A failure that prints an expected `HIPTENSOR_STATUS_ARCH_MISMATCH` still counts as a failure, in the build tree too. They have no other installed entries. The pack builder tests run only in the build tree.

> `interface_test` exists in the source tree but is commented out in `test/00_unit/CMakeLists.txt` — it is not currently built.

**Test framework:** GoogleTest v1.17.0 (fetched via CMake `FetchContent`; system gtest selectable with `-DHIPTENSOR_USE_SYSTEM_GOOGLETEST=ON`).

**Naming convention:** `<subsystem>_test` (e.g. `logger_test`, `yaml_test`).

**How to run:**

```bash
# From the build tree (no install needed):
ctest                          # runs all tests including unit tests
ctest -j$(nproc)               # same, running test binaries in parallel
./bin/logger_test              # run one unit test directly
./bin/hiptensor_options_test
...
```

There is no ctest filter to run only the unit tests currently.

To run a subset of GoogleTest cases in any hipTensor test binary, pass `--gtest_filter` (or set the `GTEST_FILTER` environment variable). The shared test `main()` hands the `--gtest_*` flags to GoogleTest and the remaining arguments to the hipTensor option parser. `--help` lists the hipTensor options followed by the GoogleTest flags.

```bash
./bin/concurrency_test --gtest_filter='AllOps/ConcurrencyTest.*/Permute_*'
```

**What is NOT covered by unit tests:**

- Kernel selection logic (`contraction_selection.cpp`, ActorCritic/DefaultPatient paths) — selection requires a live device to call `hipGetDeviceProperties`.
- Workspace size calculation for contraction — the CK template query requires a device.
- Any GPU memory allocation, data transfer, or kernel launch.
- Plan cache serialization/deserialization (reads/writes device-formatted blobs).

**Coverage expectation:** The hardware-independent surface area in hipTensor is small relative to the total codebase. The current unit test suite covers the identifiable CPU-only subsystems (logging, YAML parsing, option handling, utility math, op type traits). A target of >95% line coverage for the CPU-only subsystems is the goal; overall repository coverage is not meaningful because the dominant code paths are device kernels instantiated from CK templates. Coverage is currently not measured in CI — see the Coverage section below.

#### ABI export-surface test (`abi_exported_symbols`)

A host-only, non-GoogleTest check that guards the shared-library ABI. It runs
`scripts/check_exported_symbols.py` over the built `libhiptensor.so` and fails if any symbol
outside the public allowlist is exported. The allowlist is the public `extern "C"` C API plus
the two shared-state singletons that the test harness and the library must share
(`hiptensor::HiptensorOptions`, `hiptensor::Logger`); everything else, internal C++ classes and
Composable Kernel template instantiations, must be hidden. This enforces the hidden-visibility
baseline and the version script (`library/src/hiptensor.map`) so internal symbols cannot silently
re-leak.

- **Platform:** Linux/ELF only. On Windows the DLL export set is driven by `__declspec` and there
  is no version script, so the test is not registered there. It is also skipped if a Python 3.9+
  interpreter or an `nm`/`llvm-nm` tool is not found at configure time.
- **Requires a GPU:** No. It inspects the `.so` with `nm -D` and runs in any environment.
- **CTest label:** `symbol-visibility` (build tree). In the installed tree it is registered as
  `abi_exported_symbols quick`, so the tier nesting carries it into the `quick`, `standard`,
  `comprehensive`, and `full` label sets — it runs in every validation tier.

```bash
# Build tree:
ctest -R abi_exported_symbols            # run just the ABI check
# Or invoke the checker directly against any built/installed library:
python3 scripts/check_exported_symbols.py build/lib/libhiptensor.so
```

---

### Integration Testing Strategy

**Purpose:** Validate GPU-dispatch behavior: kernel selection, numerical correctness vs. CPU reference, and API contract across all supported data types and ranks.

Integration tests are device tests. They require a physical AMD GPU matching the compiled `GPU_TARGETS`. Each test binary accepts a YAML config file (`-y`) that parametrizes the type combinations, tensor ranks, shapes, and algorithms to exercise. Without `-y`, the binary uses the `validation/standard` config compiled in at build time.

**What is covered:**

| Group | Binaries | Scenarios |
|---|---|---|
| Contraction — bilinear (`C = alpha * A * B + beta * D`) | `bilinear_contraction_test_m{1-6}n{1-6}k{1-6}` | FP16/BF16/FP32/FP64/CF32/CF64; ranks 1–6; ACTOR_CRITIC and DEFAULT algorithms |
| Contraction — scale (`C = alpha * A * B`) | `scale_contraction_test_m{1-6}n{1-6}k{1-6}` | Same type matrix as bilinear |
| Contraction — complex bilinear/scale | `complex_{bilinear,scale}_contraction_test_m{1-6}...` | CF32, CF64 |
| Contraction — trinary | `trinary_bilinear_contraction_test`, `trinary_scale_contraction_test` | Three-tensor contractions |
| Contraction — trinary workspace | `trinary_contraction_workspace_test` | FP32 trinary contractions (with and without D, DEFAULT and ACTOR_CRITIC, with a unary operator on A) executed twice on a workspace filled with NaN before each call; the result must match a host reference bit for bit |
| Contraction — kernel selection | `contraction_runnable_selection_test` | FP32 contractions and trinary contractions planned with DEFAULT and ACTOR_CRITIC where some kernels can't run the problem (or a trinary step); the selected kernel must run it and match a host loop bit for bit. Contractions (or a trinary step) whose output has no mode of A or no mode of B alone, with seven contracted modes, or (trinary) with a C of another type than B return `NOT_SUPPORTED` at plan creation |
| Contraction — unary ops | `bilinear_contraction_with_unary_ops_test`, `scale_contraction_with_unary_ops_test` | Fused unary activation ops |
| Contraction — padded strides | `contraction_padded_strides_test` | Contractions whose tensors have padded (non-packed) strides, checked against a host reference with the padding of the output left untouched: an FP32 bilinear contraction whose tensors span several MB, planned with `HIPTENSOR_ALGO_DEFAULT` and `HIPTENSOR_ALGO_DEFAULT_PATIENT` (which time every candidate kernel during plan creation); and CF32/CF64 bilinear and scale contractions (padded, non-unit-stride, row-major, and 1M-stride layouts, C laid out differently from D, and rank-4 tensors with two padded modes per mode group and modes in different orders) and CF32/CF64 trinary contractions with and without D (D laid out differently from E included), planned with `HIPTENSOR_ALGO_DEFAULT` and `HIPTENSOR_ALGO_ACTOR_CRITIC`. Complex cases skip only on `ARCH_MISMATCH` |
| Contraction — any mode order | `contraction_bench` | Contractions whose problems pair `Lengths` and `Modes` entries, so mode counts and orders differ from one problem to the next: canonical, transposed-GEMM, interleaved and stride-1-conflict mode orders (TCCG index strings) in FP16 and BF16 (with a compute type of the same width, and with FP32), FP32, FP64 and CF32 bilinear, and FP32 and CF64 scale. The client the benchmark problems run on (quick and standard tiers) |
| Contraction — layouts | `contraction_layout_test` | FP32 bilinear, scale (no C) and trinary contractions whose tensors use permuted mode orders (interleaved mode groups, reversed contracted modes), packed column-major, packed row-major, padded and default layouts, operands in different layouts, and an additive input (C, or D for trinary) laid out differently from the output or carrying its modes in another order; planned with `HIPTENSOR_ALGO_DEFAULT` and compared bit for bit, padding gaps included, with a loop reference independent of the library |
| Plan cache | `plan_cache_test` | Cache write/read round-trip on device |
| Plan cache — file and LRU | `plan_cache_lru_test` | Write/read of plan cache files, handle destruction after a write, LRU eviction when full (launches a permute kernel) |
| Plan cache — file format | `plan_cache_file_test` | File header (format version, platform, device), refusal of headerless, foreign and damaged files, use order kept across a round trip (no kernel launch) |
| Plan lifetime | `plan_lifetime_test` | Permute plan reuse after descriptor/preference destruction (launches a kernel) |
| Scalar alignment | `scalar_alignment_test` | Complex FP64/FP32 contractions with alpha and beta at unaligned host addresses (launches kernels) |
| Brute-force selection memory | `brute_force_selection_test` | Failed device allocation during brute-force kernel selection: `ALLOC_FAILED`, no leaked device memory, a later plan creation succeeds (launches kernels) |
| Plan creation arguments | `create_plan_args_test` | Null arguments to `hiptensorCreatePlan`, `hiptensorEstimateWorkspaceSize`, and `hiptensorCreatePlanPreference`, and the plan handle on failure |
| API exception boundary | `api_exception_test` | Exceptions inside API functions returned as status codes, with output arguments unchanged, execute functions returning before their kernel, and no HIP error left behind (launches small kernels) |
| Concurrency | `concurrency_test` | Concurrent execution of every op with per-thread and shared plans, concurrent plan creation, concurrent workspace estimation, and incremental autotuning with shared plans; bit-exact against single-threaded results (FP32; launches kernels) |
| Plan cache — keys | `plan_cache_key_test` | Keys of every backend separating operators, alignments, the scalar type, the trinary output, operand ranks and the backend (CPU only) |
| Plan cache — key collisions | `plan_cache_collision_test` | Permutations differing only in a unary operator, and elementwise binary problems differing only in operand ranks, each get their own cache line (launches small kernels) |
| Backend selection | `backend_seam_test` | Backend selection, fallback and A/B comparison for every operation (launches kernels) |
| Contraction mode | `contraction_mode_test` | CPU-side mode validation (host test) |
| Contraction mode validation | `contraction_mode_validation_test` | Modes and extents refused when a contraction is created, and modes the contraction kernels cannot address refused when its plan is created (plan creation of the accepted cases times kernels) |
| Elementwise — permute | `rank{2-6}_elementwise_permute_test` | FP16/BF16/FP32/FP64; FP16 and BF16 also with an FP32 scalar; ranks 2–6 |
| Elementwise — binary op | `rank{2-6}_elementwise_binary_op_test` | FP16/BF16/FP32/FP64; FP16 and BF16 also with an FP32 scalar; ranks 2–6 |
| Elementwise — trinary op | `rank{2-6}_elementwise_trinary_op_test` | FP16/BF16/FP32/FP64; FP16 and BF16 also with an FP32 scalar; ranks 2–6 |
| Elementwise — output strides | `elementwise_output_strides_test` | User-supplied (gapped and packed) output strides for permute, binary, and trinary (FP32); launches kernels |
| Elementwise — trinary operator order | `elementwise_trinary_op_order_test` | Trinary results with distinct `opAB` and `opABC` (ADD, MUL, MAX, MIN) against a hand-computed `opABC(opAB(alpha * A, beta * B), gamma * C)` (FP32); launches kernels |
| Elementwise — zero scaling factors | `elementwise_zero_scales_test` | An input of `hiptensorPermute`, `hiptensorElementwiseBinaryExecute` or `hiptensorElementwiseTrinaryExecute` whose scaling factor is zero is not read and its operator is not applied: NaN and Inf in it, or produced by its operator (LOG of 0, SQRT of -1), don't reach D, and it may be `NULL`; its term in `opAC`, `opAB` and `opABC` (ADD, MUL, MAX, MIN) is zero; with every scaling factor zero, D is zero; inputs with permuted modes or broadcast, and a padded D whose gaps are not written; a `NULL` input with a nonzero scaling factor returns `NOT_INITIALIZED`. FP32, checked exactly against a hand-computed result. Pins the Composable Kernel backend; launches kernels |
| Elementwise — CPU impl | `elementwise_cpu_test` | CPU reference validation against fixed expected values (host test; compiles the `elementwise_cpu_impl`, `elementwise_binary_cpu_impl`, and `elementwise_trinary_cpu_impl` sources into one binary). Permute: FP32/FP16/BF16 (with a BF16 or FP32 scalar)/FP64 (checked at FP64 precision); binary and trinary: FP32/FP16/BF16, plus FP16 and BF16 with an FP32 scalar |
| Reduction | `rank{1-6}_reduction_test` | All rank/type combinations |
| Reduction — CPU impl | `reduction_cpu_impl_test` | CPU reference validation (host test) |
| Reduction — output keeps every mode | `reduction_keep_all_modes_test` | A reduction whose output keeps every mode of A computes `D = alpha * opA(A) + beta * opC(C)` whatever the reduction operator, at rank 0 (a scalar), rank 1 and rank 8 with the output's modes reversed (the reduction epilogue), and rank 3 with the output's modes reversed and `HIPTENSOR_OP_MAX` (the elementwise kernels) (FP32, checked exactly), without reading C when beta is 0 (C full of NaNs, at rank 1 and 3), and logs a performance trace with `HIPTENSOR_LOG_LEVEL_PERF_TRACE`; an output of rank 9, or FP32 tensors with an FP16 compute type, returns `NOT_SUPPORTED` from `hiptensorCreatePlan` and `hiptensorEstimateWorkspaceSize`. Pins the Composable Kernel backend; launches kernels |
| Reduction — output strides | `reduction_output_copy_test` | FP16, BF16, FP32 and FP64 sum reductions with `C != D` into a strided or padded output (rank 1 and 2, modes in A's order or reordered) and a packed reordered one: checks every element of D's buffer, the results and the gaps between the elements, which must stay untouched. Pins the Composable Kernel backend; launches kernels |
| Reduction — zero scaling factors | `reduction_zero_scales_test` | With alpha 0, `hiptensorReduce` does not read A (NaN and Inf in A don't reach D, and A may be `NULL`): D = beta * C; with beta 0, it reads neither C nor the previous contents of D (NaNs), and C may be `NULL`, also when C is D; with both 0, D is zero; a `NULL` A or C with a nonzero scaling factor returns `NOT_INITIALIZED`. A reduction of a rank-2 tensor along one mode and one whose output keeps every mode of A, checked exactly for every compute type (FP32, FP64, FP16 and BF16 data, with scaling factors of their own compute type and, for FP16 and BF16, of FP32); FP64 skips on devices without FP64. Pins the Composable Kernel backend; launches kernels |

All device tests compare GPU results against a CPU reference implementation using a per-type tolerance.

**Test tiers (CTest labels):**

Tiers are applied to the installed tree only (`<prefix>/bin/hiptensor/CTestTestfile.cmake`). Labels are nested: a `quick` test also carries `standard`, `comprehensive`, and `full`.

| Label | Config dir | Duration | When run |
|---|---|---|---|
| `quick` | `validation/quick` | Short | PR smoke |
| `standard` | `validation/standard` | Medium | PR gate |
| `comprehensive` | `validation/comprehensive` | Medium | Nightly |
| `full` | `validation/full` | Long | Nightly / release |
| `ffm-quick` | `emulation/quick` | Long | FFM simulator PR |
| `ffm-full` | `emulation/full` | Long | FFM simulator nightly |
| `bench` | `bench` | Very Long | Manual / nightly perf (own `bench/` subdir; excluded from bare `ctest`) |
| `bench-quick` | `bench` | Medium | Regression subset of `bench` (about 240 cases) |
| `bench-sweep` | `bench` (`sweep_*`) | Very Long | Size sweeps and grids for the performance curves and heatmaps (about 1,950 cases; not selected by the `bench` label) |

> See [test_categories.yaml](test_categories.yaml) for the specific timeouts on each category.

> **Anchored label selection:** Use `-L '^quick$'` not `-L 'quick'` — an unanchored regex matches `ffm-quick` as well.

> **Parallel runs:** append `-j$(nproc)` to any tier command to run test binaries concurrently, e.g. `ctest -L '^standard$' -j$(nproc)`. The `bench` tier is the exception — run it serially so concurrent binaries do not contend for the GPU and skew timings.

**Test shape scale:** The `quick` tier runs a minimal representative shape per rank (e.g., one small tensor shape). The `standard` tier adds more data-type coverage. `comprehensive` and `full` expand both type coverage and tensor shapes. Bench configs use the published problem sets and size sweeps described under Performance and Benchmarking Testing, with 5 hot runs and 1 cold run for stable timing.

**Test duration expectations:**
- Individual `quick` test case: seconds.
- Full `standard` run across all 50+ device binaries: ~20–30 min on gfx942.
- `full` tier: up to 2 h.

**What runs on PRs:** Build + unit tests + `standard` integration tier (per the CI configuration). The `ffm-quick` tier runs on PRs targeting FFM-enabled hardware queues.

**What runs nightly:** `comprehensive` and `full` tiers on all supported architectures; `bench` tier for performance tracking.

**What runs only at release qualification:** Full tier on all supported ASIC targets; manual comparison of bench results against release baseline.

---

### Performance and Benchmarking Testing

**Purpose:** Detect throughput regressions in contraction, elementwise, and reduction operations on each supported architecture.

| Item | Detail |
|---|---|
| Stack layer | Expansion SDK |
| Metrics measured | TFLOP/s and GB/s per problem; mean, median, minimum, maximum and standard deviation of the per-call times (an event is recorded between consecutive calls, so each call is timed from the end of the previous one; at most 10000 calls are timed); plan creation time; the backend and kernel that serve the plan (the Composable Kernel backend selects elementwise and reduction kernels at the first execution and reports `selected at the first execution` for them); device bytes of the operands; problem class (`canonical`, `gemm-transposed`, `interleaved` or `stride1-conflict` for contractions; `identity`, `stride1-kept`, `reversed` or `general` for elementwise; `full`, `fastest-kept` or `fastest-reduced` for reductions). FLOPs and bytes of contractions are found from the modes, and complex contractions count 8 FLOPs per multiply-add. `--min_bench_ms` keeps the timed loop running until it reaches a minimum time. `--flush_batch_count <n>` or `--flush_memory_size <bytes>` make the loop cycle through copies of the operands so they are evicted from the caches between uses (as in rocblas-bench and hipblas-bench). The copies are capped to nine tenths of the free device memory, less the memory complex contractions allocate on each call; `OperandCopies` reports the copies used. With `HIPTENSOR_BENCH_FREQ` (or `HIPTENSOR_BENCH_FREQ_ALL`, per XCD), the engine and memory clocks sampled with AMD SMI during the timed calls are added in MHz, with the column names of rocblas-bench, hipblas-bench and hipblaslt-bench, so results can be scaled to the clocks they ran at (the first sample is taken 5 ms into the timed calls: shorter loops report 0) |
| How benchmarks are run | `scripts/performance/hiptensor_bench.py run` (installed to `<prefix>/bin/hiptensor/bench/scripts`), which runs the bench CTest entries with validation off, writes one CSV per entry, keeps the contraction kernel selections in a plan cache file, sets the timing, flushing and clock options, and runs the GEMM baseline of the contractions; `hiptensor_plot.py` plots the results against the theoretical ceilings and compares two result sets (see `scripts/performance/README.md`). `ctest -V -O bench.log` from `<prefix>/bin/hiptensor/bench` also runs the entries (5 hot runs, 1 cold run per config, `-v OFF`), but writes no CSV, sets no `--min_bench_ms` (so `HIPTENSOR_BENCH_FREQ` mostly reports 0), and with no plan cache file the contraction configs, which select kernels with `HIPTENSOR_ALGO_DEFAULT`, time every candidate kernel on every run |
| Baseline stored per architecture | Yes — baselines must not be aggregated across GFX targets |
| Where results are stored | Log files written by the benchmark scripts; no centralized DB currently (known gap) |
| Regression threshold | Not automated — manual review (known gap) |
| Gating approach | Manual nightly review |
| GPU profiling | Not currently integrated |

**Problem set** (`test/{01_contraction,02_elementwise,03_reduction}/configs/bench/`, one config per suite, about 1,360 cases):

| Suite | Configs | Problems |
|---|---|---|
| Canonical contractions | `canonical`, `canonical_fp64` | A GEMM size sweep across the caches, skinny shapes (mn ≫ k, k ≫ mn), 1 to 4 modes per M, N and K, odd extents; scale contractions (no C) for f32 and f16 |
| GEMM-transposed contractions | `gemm_transposed`, `gemm_transposed_fp64` | Contractions that flatten to one GEMM with K stride-1 in A, in B or in both, or N stride-1 in D |
| TCCG | `tccg`, `tccg_fp64` | The 48 contractions of the TCCG benchmark (CCSD(T), CCSD, AO-MO, TTM-like) |
| Random contractions | `rand`, `rand_fp64` | 24 of the rand1000 contractions (tensornetwork.org), at evenly spaced ranks of arithmetic intensity |
| CCSD(T) triples | `ccsdt`, `ccsdt_outer` | The 27 NWChem triples contractions, f64 and cf64: the 18 that contract a mode (d1, d2), and the 9 outer products (s1) |
| Small extents | `small_extent` | Many modes of extent 2 to 12 per M, N and K, as in quantum chemistry |
| Unary operators | `unary_ops` | Canonical and TCCG contractions with unary operators |
| Permutations | `permute_rank<r>_<permutation>` | The 19 HPTT permutations (ranks 2 to 6), each at its 3 HPTT sizes |
| Elementwise binary and trinary | `binary_rank{3,5}`, `trinary_rank{3,5}` | Identity, stride-1-kept, reversed and general output permutations, at a size larger than the L2 cache and one that fits in it |
| Reductions | `reduction_rank{2,3,4,6}` | Of the fastest, slowest, middle or several modes, and of all modes, at two sizes; sums (and maxima at rank 3) |

- Every contraction suite runs with the generic `contraction_bench` client, whose problems pair `Lengths` with explicit `Modes`, so tensor-benchmark runs the same problems on cuTENSOR (those cuTENSOR supports). Config comments give each problem's index string and source.
- Types: f16, bf16 and f32 (canonical and TCCG also f16 and bf16 with f32 compute) in a config; f64, cf32 and cf64 in its `_fp64` config. Elementwise operations and reductions: f16, f16 with f32 compute, f32 and f64.
- Sizes are capped per call: at most 140 GFLOP and 64 Mi elements in the largest tensor in the f16/bf16/f32 configs, and 16 GFLOP (real) and 32 Mi elements in the `_fp64` configs. A published problem over a cap has all its extents multiplied by the largest factor that fits, then stride-1 extents of 64 or more rounded down to a multiple of 16; this keeps its index structure and, nearly, its extent ratios. The 24 random contractions are those at evenly spaced ranks of arithmetic intensity (FLOPs per element moved) among the 1,000. Problems that fit in the caches need cache flushing (`hiptensor_bench.py --flush-mb`) to measure memory bandwidth; so do 16-bit elementwise operations and reductions on GPUs with a large memory-side cache.
- A GPU skips the cases it does not support, so a run reports fewer: the contraction clients run f16 and bf16 with 16-bit compute only on RDNA GPUs, and RDNA GPUs run no f32, f64 or complex contractions. On gfx90a the full set reports about 1,150 results, in about 15 minutes with kernel selection and 2 more for a rerun of the contractions with the plan cache file.
- `bench-quick` labels a regression subset (about 240 cases: the `canonical` and `gemm_transposed` contractions in f16, bf16 and f32, the `ccsdt` contractions in f64 and cf64, `permute_rank3_021`, `binary_rank3` and `reduction_rank2`). Run it with `ctest -L '^bench-quick$'` from `<prefix>/bin/hiptensor/bench`, or `hiptensor_bench.py run --label bench-quick`.
- `bench-sweep` labels the size sweeps and grids (`sweep_*` configs, entries named `<binary> <config> bench-sweep`, about 1,950 cases), which the published suites have too few sizes for. They feed the performance curves and heatmaps of `hiptensor_plot.py`:
  - `sweep_gemm` (f16 and bf16, with a 16-bit and an f32 compute type), `sweep_gemm_f32` (f32 and cf32) and `sweep_gemm_fp64` (f64 and cf64): M = N = K = s from 128 up to 16,384, 8,192 and 4,096, in about sqrt(2) steps. Each size is in five layouts: canonical with one and with two modes per M, N and K (`ab-ac-bc`, `abcd-abef-cdef`), gemm-transposed (`ab-ca-cb`), interleaved (`abc-dca-bd`) and stride1-conflict (`abc-bda-dc`).
  - `sweep_gemm_grid` (f16, with f16 and f32 compute) and `sweep_gemm_grid_f32`: canonical `ab-ac-bc` over M = N from 256 to 16,384 (8,192 in f32) and K from 64, by powers of two.
  - `sweep_permute_rank2_grid`, `sweep_binary_rank2_grid` and `sweep_reduction_rank2_grid`: a x b from 256 to 16,384 by powers of two, up to 2^26 elements. Identity and transposed output orders; sums of either mode.
  - `sweep_permute_rank3`, `sweep_binary_rank3`, `sweep_trinary_rank3` and `sweep_reduction_rank3`: n x n x n for n from 32 to 512, with the identity, stride-1-kept, reversed and general output orders, and the fastest-reduced, fastest-kept and full reductions.
  - Memory-bound sweeps run f16, f32 and f64. f64 and complex contractions are skipped on GPUs without them (for example gfx1250).

**Gating:**

| Gating Level | Status | Notes |
|---|---|---|
| PR-level automated gate | No | Known gap |
| Nightly automated comparison | No | Known gap |
| Manual nightly review | Yes | Reviewer checks script output against prior run |
| Release qualification | Yes | Required before sign-off |

**Known gaps:**

- No per-architecture performance baseline stored in a queryable format (SQLite, dashboard, etc.).
- No automated regression threshold enforced in CI.
- Trinary contraction is not in the bench tier: `contraction_bench` runs bilinear and scale contractions only.

---

## Pre-submit / CI Gates

### Validation Gates and Ownership

| Validation Area | Required Before Merge | Owner | Notes |
|---|---|---|---|
| Build | Yes | CI / DevOps | `cmake --build` on all supported GPU_TARGETS |
| Unit tests | Yes | Component team | All `00_unit/` binaries pass |
| ABI export surface | Yes | Component team | `abi_exported_symbols` CTest (runs in the standard tier); Linux-only, no GPU |
| Integration / smoke tests | Yes | Component team | `ctest -L '^standard$'` on at least one supported ASIC |
| Static analysis | No | — | Not currently gated |
| Formatting checks | No | — | `clang-format` is available but not enforced in CI |
| Code coverage | No | — | Known gap; see Coverage section |
| Shared validation infra | N/A | TheRock team | Shared build and validation infrastructure |
| System validation | N/A | QA | System-level and release validation |
| Release qualification | N/A | Component team + QA + TPM | Readiness review |

### PR Test Classification

| Test | Status | Notes |
|---|---|---|
| `logger_test` | Trusted gate | CPU-only, reliable |
| `yaml_test` | Trusted gate | CPU-only, reliable |
| `elementwise_op_test` | Trusted gate | CPU-only, reliable |
| `util_test` | Trusted gate | CPU-only, reliable |
| `hiptensor_options_test` | Trusted gate | CPU-only, reliable |
| `check_error_test` | Trusted gate | CPU-only, reliable |
| `elementwise_instance_selection_test` | Trusted gate | CPU-only, reliable |
| `abi_exported_symbols` | Trusted gate | Host-only ABI allowlist check (Linux/ELF); no GPU |
| `plan_lifetime_test` | Trusted gate | Device test (launches a permute kernel); runs on GPU runners |
| `concurrency_test` | Trusted gate | Device test (launches kernels from four threads); runs on GPU runners. Registered once under `quick` (nesting into the higher tiers) and not in the FFM tiers, where multi-threaded runs are too slow |
| `plan_cache_lru_test` | Trusted gate | Device test (launches a permute kernel); runs on GPU runners |
| `plan_cache_key_test` | Trusted gate | CPU-only, reliable |
| `plan_cache_collision_test` | Trusted gate | Device test (launches small permute and elementwise binary kernels); runs on GPU runners |
| `backend_seam_test` | Trusted gate | Device test (launches small kernels of every operation); runs on GPU runners |
| `scalar_alignment_test` | Trusted gate | Device test (launches complex contraction kernels); runs on GPU runners |
| `brute_force_selection_test` | Informational | Device test (allocates device memory, launches small contraction kernels); runs on GPU runners. Registered once under `comprehensive` (nesting into `full`, nightly only) and not in the `quick`, `standard` or FFM tiers, with `RUN_SERIAL`: it fills the device memory and measures it with `hipMemGetInfo` |
| `*standard*` device tests | Trusted gate | Run on dedicated GPU runners |
| `*comprehensive*` / `*full*` | Informational | Nightly only; not PR gates |
| `*ffm-quick*` | Trusted gate | On FFM-equipped queues |
| `*bench*` | Informational | Manual nightly review |

**Flaky test policy:**
- Flaky tests must be tagged `UNSTABLE` and excluded from blocking merge criteria.
- Every flaky test requires a tracking bug.
- A flaky test is not an accepted permanent state.

---

## Coverage

**Tool:** Clang source-based coverage (`-fprofile-instr-generate -fcoverage-mapping`), enabled with `-DHIPTENSOR_ENABLE_COVERAGE=ON` (the `<PROJECT>_ENABLE_COVERAGE` flag that TheRock passes, see [RFC0014](https://github.com/ROCm/TheRock/blob/main/docs/rfcs/RFC0014-Code-Coverage-Infrastructure.md)). `-DHIPTENSOR_CODE_COVERAGE=ON` is a deprecated alias. Host and device code are both instrumented, so kernels run much slower than in a regular build. Host-only instrumentation (`-Xarch_host`) is not used: with the ROCm 10.1 compiler, every test executable then aborts at exit when its profile runtime looks for device profile data that was never generated.

**How to build and run:**
```bash
CC=/opt/rocm/llvm/bin/clang CXX=/opt/rocm/llvm/bin/clang++ cmake -B build -DGPU_TARGETS=<gfx> -DHIPTENSOR_ENABLE_COVERAGE=ON
cmake --build build -- -j$(nproc)
scripts/code_coverage/run_coverage.sh build   # outputs in build/coverage/
```

`run_coverage.sh` runs every test of the `codecoverage` set in its own process, merges the profiles, and writes the line-by-line HTML report (`report/html/`), a per-file summary, an lcov export, and a one-page dashboard (`report/dashboard.html`, rendered by `scripts/code_coverage/coverage_dashboard.py`). It lists `libhiptensor.so` and every test executable as `llvm-cov` objects, restricted to `library/` sources, so library header code compiled into the tests is counted. It puts `<build>/lib` first on `LD_LIBRARY_PATH`, because an `LD_LIBRARY_PATH` that contains `/opt/rocm/lib` (common in containers) overrides the binaries' RUNPATH and loads an uninstrumented `libhiptensor.so`.

The script gives each test the verdict CTest would: `SKIP` when the test exited by itself and its output matches the skip expression CTest has for it (`HIPTENSOR_STATUS_ARCH_MISMATCH` or `unsupported host device`), `FAIL` on any other non-zero exit status, including a timeout or a signal, and `PASS` otherwise. The verdicts are in `results.tsv`; the dashboard counts GoogleTest cases from the logs, takes the verdict of a test without GoogleTest output from `results.tsv`, and lists every failed process. The script exits with 1 when a test failed or a report could not be generated.

With `HIPTENSOR_ENABLE_COVERAGE=ON`, libhiptensor registers an exit handler when it is loaded. The handler writes libhiptensor's host profile and marks it written, so the profile runtime skips its own write. That write would also collect device counters through a per-TU device symbol that some CK instance TUs are built without (ROCm 10.1 compiler), and HIP aborts the process at exit. The handler appends libhiptensor's profile to the file that `LLVM_PROFILE_FILE` names. With `%m`, the runtime would merge the profile into the one already in libhiptensor's file; appended, the file holds one profile per process and `llvm-profdata merge` adds them up, so the counts are the same but the file grows with every process that shares it. Without `%m`, the test executable and libhiptensor write to the same file, and it holds both profiles. The script uses `%p-%m`: one file per process and instrumented binary.

**Coverage test configs:** the `codecoverage` set in `rtest.xml` reads its YAML configs from `<build_dir>/code_coverage_config/`, which the build populates (`copy_code_coverage_config_files` in `cmake/Functions/CopyYamlFolder.cmake`). Contraction and reduction copy from their `configs/code_coverage/` directories; elementwise copies from `configs/emulation/quick/` (permutation, binary_op, trinary_op). `test/02_elementwise/configs/code_coverage/` is not used — edit `emulation/quick` to change elementwise coverage.

The set runs every test and sample executable of the build except three: `plan_cache_test`, which does not finish in 15 minutes in an instrumented build, and the `simple_bilinear_contraction_unary_ops` and `simple_scale_contraction_unary_ops` samples, which end with `HIPTENSOR_STATUS_NOT_SUPPORTED` on their F64-input, F32-compute case (gfx950). Add a new test executable to the set when you add it to the build. `yaml_test` leaves through `std::quick_exit`, which skips the exit handlers, so it writes no profile.

**Coverage targets:**

| Scope | Target | Notes |
|---|---|---|
| CPU-only (hardware-independent) paths | >95% line coverage | Achievable today with unit tests |
| Device kernel dispatch paths | Not measured | CK template instantiations are device code |
| Overall repository | Not a meaningful target | Dominant LOC is device kernels |

**Code coverage vs. test coverage distinction:**
- *Code coverage:* percentage of lines executed by the test suite.
- *Test coverage:* percentage of intended functionality exercised (data types, ranks, layouts, algorithms, edge cases).

hipTensor's test coverage surface is wide: 6 tensor ranks × multiple data types × multiple algorithms × row/col-major layouts × alpha/beta combinations. The tier system (quick → full) progressively increases test coverage. Configurations that appear only in `full` (e.g., all type × rank × shape combinations for FP64) have low code-coverage contribution because they exercise the same dispatch paths as smaller configurations.

**Known gaps:**
- Code coverage is not measured in CI today.
- No per-Linux / per-Windows coverage split.

---

## Nightly Validation

Beyond PR validation, nightly runs add:

- `comprehensive` and `full` tier validation on all supported ASIC targets (gfx908, gfx90a, gfx942, gfx950, gfx11xx, gfx12xx).
- Benchmark runs (`hiptensor_bench.py run` from `<prefix>/bin/hiptensor/bench/scripts`, or `ctest` from `<prefix>/bin/hiptensor/bench`) with validation off (`-v OFF`); results retained for manual comparison, and `hiptensor_plot.py compare` compares two result sets.
- FFM simulator full suite (`ffm-full`) for pre-silicon targets.
- Cross-component smoke: downstream consumers (e.g., libraries built on top of hipTensor) are validated separately by those components' nightly suites.

---

## Supported Configurations

| Configuration | Validation Level | Frequency | Notes |
|---|---|---|---|
| Linux (gfx942 / MI300X) | Full | PR + Nightly | Primary CI target |
| Linux (gfx90a / MI210) | Full | Nightly + Release | FP64 coverage |
| Linux (gfx950 / MI350) | Partial | Nightly + Release | |
| Linux (gfx908 / MI100) | Partial | Nightly + Release | Older CDNA; reduced type support |
| Linux (gfx11xx / RDNA3) | Partial | Nightly + Release | |
| Linux (gfx12xx / RDNA4) | Partial | Nightly + Release | |
| Windows (gfx11xx) | Partial | PR + Nightly | |
| Windows (gfx12xx) | Partial | Nightly + Release | |

**Explicitly not tested / validated:**

- Multi-GPU (single-device API only).
- ROCm versions older than 7.0.
- hipTensor compiled with non-AMD toolchains.

---

## ASAN / TSAN / Sanitizer Coverage

No sanitizer build is currently gated in CI.

**Known GPU-specific limitations:** AddressSanitizer and ThreadSanitizer are not supported for device code on AMD GPUs. Sanitizer coverage is therefore limited to the CPU-side host logic only.

**How to build with ASAN (host-side only):**
```bash
cmake -B build -DCMAKE_CXX_FLAGS="-fsanitize=address" -DCMAKE_EXE_LINKER_FLAGS="-fsanitize=address"
cmake --build build -- -j$(nproc)
./bin/logger_test
./bin/yaml_test
```

**What is explicitly not covered:**
- Device memory access patterns (out-of-bounds GPU reads/writes).
- GPU data races (no TSAN equivalent for device code).
- Host-side data races are not checked by a sanitizer. `concurrency_test` exercises concurrent use of the shared state (solution registries, plan cache, autotune manager, shared plans) and detects races through crashes and bit-exact result checks, but a race that happens not to corrupt a result can still pass it.

---

## Known Bugs and Expected Failures

There is currently one suppression mechanism: CTest `SKIP_REGULAR_EXPRESSION`. Any test binary that prints `HIPTENSOR_STATUS_ARCH_MISMATCH` or `unsupported host device` is skipped rather than failed — this is the mechanism for running a single install across multiple GPU architectures without every test failing on incompatible hardware. It is applied at configure time in `test/CMakeLists.txt`, to every test binary except those that print `HIPTENSOR_STATUS_ARCH_MISMATCH` themselves (`backend_seam_test` and the rocKE tests), which are skipped only on `unsupported host device`.

Because the match applies to the whole binary, a test binary that skips only *some* of its cases must not print `HIPTENSOR_STATUS_ARCH_MISMATCH` in its skip messages: CTest would report the whole binary as skipped and hide failures in the cases that did run. `concurrency_test` prints a plain "operation not supported on this device" for that reason, and prints statuses as numbers in its failure messages.

There is no client-side known-bug list (analogous to `known_bugs.yaml` in other components). Tests that expose a known defect are either disabled via empty config files (which causes CMake to omit the `add_test` entry entirely) or manually skipped until a fix lands. A tracked quarantine list with ticket references does not exist today — see the Known Gaps table.

---

## Choosing the Right Test Type

| Scenario | What to add |
|---|---|
| New CPU-side logic (logging, YAML, option parsing, utility math) | Unit test in `test/00_unit/` using GoogleTest |
| New or changed GPU operation behavior | Integration test: add a YAML config entry in the appropriate `validation/` tier |
| Change to shared state (solution registries and `*Solution` classes, plan cache, autotune manager, plan objects) | Run `concurrency_test`; if the change adds a new execute path or operation, add a case to it |
| Bug fix | A regression test (unit if CPU-side, integration config entry if GPU-side) that fails before the fix |
| New data type or tensor rank | Config entries across all relevant validation tiers; empty config file for tiers where the test is already covered. Also add entries to `emulation/quick` **and** `emulation/full` (the FFM tiers do not nest, so `ffm-full` does not inherit `ffm-quick`), to `bench`, and a case in the op's host CPU-reference test (e.g. `elementwise_cpu_test`) where one exists |
| Performance-sensitive change | Run `hiptensor_bench.py run` from `<prefix>/bin/hiptensor/bench/scripts` before and after, into two output directories, and include the `hiptensor_plot.py compare` result in the PR description. |
| New GPU architecture | Validate on that target; update the Supported Configurations table |

---

## Known Gaps Summary

| Gap | Regression risk | Impact | Mitigation today |
|---|---|---|---|
| No automated performance regression threshold or alerting in CI | High | High | Manual nightly review of benchmark script output |
| No per-architecture perf baseline in queryable format | High | High | Log files only; comparison is manual |
| No tracked quarantine list for known-failing tests | Medium | Medium | Defects are handled ad-hoc; no ticket linkage or expiry |
| Kernel selection (ActorCritic/DefaultPatient) has no unit test — requires a live device | Medium | Medium | Covered by integration tests; slow feedback |
| Code coverage not measured in CI | Medium | Medium | None |
| `interface_test` commented out and not built | Low | Medium | None |
| Trinary contraction is not in the bench tier | Low | Low | Not performance-gated |
| `clang-format` and static analysis not enforced in CI | Low | Low | Manual enforcement in code review |
| No sanitizer (ASAN/TSAN) gate in CI | Low | High if hit | None; ASAN can be built manually |
| Thread-safety coverage is one FP32 problem per operation at four threads; no TSAN run of the host code | Low | High if hit | `concurrency_test` catches races that crash or corrupt a result |
| `test/02_elementwise/configs/code_coverage/` is unused (elementwise coverage reads `emulation/quick`) | Low | Low | Documented in the Coverage section |

---

## Owners and Review Cadence

**Review this document when:**
- A new test pattern, test lane, or CTest tier is added.
- A regression escapes to a downstream consumer — that is direct evidence of a gap in this strategy.
- Before a major release, alongside the known-gap review.

The measure of whether this document is working: the Known Gaps table shrinks over time.
