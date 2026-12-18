# Code organization

This page is a tour of the jitkc source tree, directory by directory. It says what each part does,
how the parts depend on each other, and where to start reading. The reasons behind the structure are in
the [design](design.md).

## The tree at a glance

| Directory | Holds |
|---|---|
| [`include/`](#include) | The public C API header, `jitkc/jitkc.h` |
| [`src/`](#src) | The compiler and the C API library |
| [`tools/`](#tools) | The `jitkc` command line, the compile worker, and developer tools any kernel tree uses |
| [`std/`](#std) | The standard library: kernel source shared by kernels |
| [`kb/`](#kb) | The knowledge base: references, playbooks, GPU facts, policy and its tools |
| [`ops/`](#ops) | The operation library: one definition per operation that kernels compute, for `jitkc-tools run` |
| [`tests/`](#tests) | The compiler and standard-library tests, with their own test kernels in `tests/kernels/` |
| [`examples/`](#examples) | Example kernels and small programs that use the C API |
| [`cmake/`](#cmake) | The CMake package (`find_package(jitkc)`), its functions, test registration and the library's export list |
| [`kernels/`](#kernels) | A separate kernel tree: native kernels by operation family |
| [`ported/`](#ported) | A separate, temporary kernel tree: kernels brought in from other projects |

The first nine are jitkc: the compiler, the standard library, the knowledge base and the operation library, with
their tools, tests and examples. `kernels/` and `ported/` are kernel trees built against jitkc through its CMake package, as a
tree in another repository would be ([design §3](design.md#3-separate-parts-and-kernels-outside-them)). Nothing in
the first ten refers to them, and jitkc builds and passes its tests without them.

## `include/`

`include/jitkc/jitkc.h` is the whole public interface: a C header with opaque handles and
status codes. Every exported function starts with `jitkc_`. A version script (`cmake/jitkc.map`) keeps
everything else out of the shared library's symbol table. The [C API guide](c-api.md) explains how to use it.

## `src/`

The compiler is a pipeline:

```text
descriptor (.jitkcd.json) ─► desc ─┐
                                 ├─► core ─► front ─► ir (BIR) ─► codegen ─► code object + metadata
kernel file (.jitkc) ──────────────┘    ▲
                                      └── worker: runs core + front + ir + codegen in jitkc-worker
```

| Subdirectory | What it does | Main files |
|---|---|---|
| `desc/` | Parses and validates descriptors; the one expression language used for constraints, applicability, parameter facts and launch formulas; the target table | `descriptor.{h,cpp}`, `expr.{h,cpp}` |
| `ir/` | BIR, jitkc's kernel intermediate representation: typed SSA values in structured regions, one kernel per module, with a verifier, a printer for the readable text form, and the size limits that bound compile time | `ir.{h,cpp}` |
| `front/` | The front end. It runs a kernel file's `code:` section in a sandboxed interpreter state that sees the descriptor's parameters, the knob values, the target facts and the `jitkc` builder, and builds BIR. Language control flow runs at compile time; device control flow is built with `jitkc.if_`, `jitkc.for_`, `jitkc.while_`, `jitkc.break_` and `jitkc.continue_` | `jkl_front.cpp` |
| `jkl/` | jkl, the kernel language's interpreter ([kb/language/jkl.md](../kb/language/jkl.md)): lexer, parser, evaluator, the base / table / string / math libraries, and the embedding API the front end calls | `parse.cpp`, `interp.cpp`, `capi.cpp`, `api.h` |
| `core/` | The compile pipeline: resolving knobs, the fusion request and imported modules; the content key; generation (front end to verified BIR); the fusion emitter that fills every hook; the per-target table of allowed intrinsics | `compiler.{h,cpp}`, `generate.cpp`, `fusion.{h,cpp}`, `modules.{h,cpp}`, `intrinsics.{h,cpp}` |
| `codegen/` | BIR to LLVM IR through the LLVM C API, optimization and object emission; the final link through comgr, with comgr's environment pinned; the toolchain identity in the content key; reading the code object's metadata note without LLVM | `llvm_emit.cpp`, `backend.{h,cpp}`, `toolchain.{h,cpp}`, `amdgpu_metadata.{h,cpp}` |
| `runtime/` | The HIP runtime, loaded on the first launch (`dlopen` / `LoadLibrary`), never linked: the entry points `jitkcLaunch` and `jitkcArtifactPrepare` call | `hip_runtime.{h,cpp}` |
| `worker/` | The compile worker: the host-side pool that starts and supervises `jitkc-worker` processes, the per-process negative cache and log sink, the platform process code, and the length-prefixed wire protocol | `client.{h,cpp}`, `process.{h,cpp}`, `protocol.{h,cpp}` |

`src/api.cpp` implements the C API on top of these. `src/api_internal.h` holds entry points that only programs
linking the static libraries use, such as `jitkc`; they are not exported.

### Two libraries: client and compiler

The sources build into two static libraries, and the split is what keeps LLVM out of applications:

| Library | Contents | Links LLVM? | Linked into |
|---|---|---|---|
| `jitkc_client` | The C API, the worker client and pool, descriptor parsing and expressions, BIR types, fusion requests, module resolution, the content key, launch helpers and `jitkcLaunch` (HIP loaded at run time), the in-process caches | **No** (no LLVM, comgr or HIP) | `libjitkc` (the shared library), and any host that embeds the C API, such as hipDNN's kernel provider |
| `jitkc_compiler` | The front end (with `jitkc_jkl`), generation, the intrinsic table and all of `codegen/` | **Yes** (the LLVM C API and comgr, both shared libraries) | `jitkc-worker`, `jitkc`, and test and parity tools |

`libjitkc` is `jitkc_client` as a shared library. A test (`jitkc_client_no_llvm`) checks that it needs
no LLVM or comgr symbols and links no GPU runtime. Every compile requested through it runs in `jitkc-worker`.

Code generation uses only LLVM's C API, and comgr only for the final link
([design](design.md#4-code-generation-through-the-llvm-c-api)). A test (`jitkc_worker_linkage`) checks that
`jitkc-worker` and `jitkc` link the LLVM shared library (`libLLVM.so`, `LLVM-C.dll`) and comgr and no LLD or static
LLVM library, and reference no LLVM C++ symbol.

## `tools/`

| Path | What it is |
|---|---|
| `jitkc.cpp` | The [`jitkc` command line](cli.md): compile, check, enumerate, schema, and hipDNN descriptor files. Every compile runs in `jitkc-worker`, as for a C API host; only `jitkc bir` (the front end, no code generation) runs in its own process |
| `jitkc_worker.cpp` | `jitkc-worker`, the compile worker: every compile, from the C API or `jitkc`, runs here. It reads compile requests from a private channel the library passes it (never standard input or output; its standard output goes to standard error) and writes results back, under a crash and fatal-error net. It is installed beside `libjitkc` |
| `empty.cpp` | The one source of the `libjitkc` target, which is otherwise the whole client archive |

The Python tools below are for any kernel tree. They are installed with the package (`<prefix>/share/jitkc/tools`,
with the knowledge-base tools and policy files they read) and take a build directory or an install prefix.

| Path | What it is |
|---|---|
| `jitkc-tools`, `jitkc_run/` | `jitkc-tools run`: launches, checks and times one variant with no test harness. The descriptor names the operation the kernel computes; the operation's references, tolerance classes and smoke problems come from the operation library (`ops/`). Also `jitkc-tools golden` and `jitkc-tools lds`. A developer tool, not part of the compile path |
| `golden.py` | Resource budgets (a gate) and the codegen change report for every kernel under the given directories; statistics are recorded in `<kernel>.golden.json` beside each descriptor |
| `check_determinism.py` | Every kernel under the given directories compiles to the same bytes, key and metadata in four processes; a compile that fails without declining, or a kernel that compiles on no target, fails; also reports compile latency |
| `check_isa_listing.py` | Every kernel under the given directories: the ISA text (`--emit isa`) leaves the code object, key and metadata unchanged and is LLVM's listing checked against the code object, and the disassembly fallback reports the listing's occupancy; a compile that fails without declining, or a kernel that compiles on no target, fails |
| `run_cases.py` | `jitkc-tools run` over a kernel tree: GPU runs against their references (cases files, or every per-kernel `<kernel>.cases.json` under a directory), or a dry run of every kernel that names an operation |
| `check_kernel_tree.py` | A kernel tree's layout: per-kernel files beside their descriptor, every kernel file used, test files valid, `NOTES.md` sections and paths, and each operation stated once (no run file beside a descriptor whose operation is in the library) |
| `check_boundaries.py` | The [boundary rules](design.md#3-separate-parts-and-kernels-outside-them), with no allowed violations (the `jitkc_check_boundaries` test) |
| `jitkc_ctypes.py` | A minimal ctypes binding of the C API, used by the robustness tests and the determinism tool |
| `gpu_lock.py` | Runs a command under the machine-wide GPU lock where `flock(1)` is missing (Windows) |

## `std/`

The standard library, written in the kernel language (jkl modules that call the `jitkc` builder). Kernels
import modules with `jitkc.import("std.<name>")`. There are 35 modules, 34 of them in five layers, from target atoms (L0)
to complete blocks (L4); [design §13](design.md#13-the-standard-library-is-layered-and-reuse-is-measured)
describes the layering and its rules.

- `std/*.lua`: layers L0 to L3, plus `std.epilogue`;
- `std/block/*.lua`: the L4 blocks (`gemm`, `igemm`, `attn`, `rows`, `quant`, `moe`);
- `std/VERSION` and `std/CHANGELOG.md`: one version for the whole library, and one line per API change.

Each module begins with a header giving its usage, semantics, targets and when not to use it. The module index
in `kb/language/modules.md` is generated from those headers. The build compiles `std/` into the client library,
so `std.*` names resolve without reading any file; a context's `stdDir` (or `jitkc --std-dir`) replaces it. The
compiler gives `std/` no other special treatment.

## `kb/`

The knowledge base. [`kb/AGENTS.md`](../kb/AGENTS.md) is the entry point and routes each task to its pages.

| Subdirectory | Holds |
|---|---|
| `language/` | Descriptor, kernel file, `jitkc` builder reference, C API call sequence, fusion, the generated module index, and a list of pitfalls |
| `playbooks/` | The optimization loop, and playbooks for GEMM, attention, convolution and row-wise kernels |
| `gpu/` | Per-target facts (each labelled verified, sourced or unverified), matrix instructions, CDNA profiling basics (counters, power and clock), and `probes/` that verify facts on hardware |
| `policy/` | What each kind of test proves, and the test defaults: the tolerance table (`tolerances.json` is the source; the other copies are generated) and the resource budget (`budgets.json`). A kernel's own rows and budgets live in its directory. Also the policy for kernel-family notes (`notes.md`) |
| `templates/` | The skeleton for a kernel family's or algorithm's `NOTES.md` |
| `skills/` | Step-by-step procedures for agents: author, port, optimize and inspect a kernel |
| `tools/` | Knowledge-base checks (`check_kb.py`, `check_reference.py`), the module index generator (`std_index.py`), ISA statistics (`isa_stats.py`), performance records (`perf_record.py`), tolerance generation (`gen_tolerances.py`), the per-kernel test policy (`kernel_policy.py`), the LDS bank-conflict predictor (`jitkc_lds.py`) and the reuse report (`jitkc_reuse.py`) |

## `ops/`

The operation library: one JSON file per operation a kernel computes (`rmsnorm.json`, `conv2d_fwd.json`,
`gemm.json`, ...). Each gives the operation's roles (its scalars, and its tensors with their logical axes and
default layouts), the tolerance class and reduction length of each output, input ranges, the FLOP count, smoke
problems, and the names of its float64 NumPy and PyTorch references (in `tools/jitkc_run/refs.py`). A kernel's
descriptor names its operation and binds its parameters to the roles (`op`); `jitkc-tools run` reads both, so a kernel's
shapes, references and problems are written once. The format is in the header of `tools/jitkc_run/ops.py`. No compile
reads this directory.

The convolution operations `conv_fprop`, `conv_dgrad` and `conv_wgrad` cover what hipDNN's conv nodes express:
- spatial rank 1, 2 or 3;
- groups, including depthwise;
- per-axis pre and post padding, stride and dilation;
- cross-correlation or convolution mode;
- FLOAT, HALF or BFLOAT16 compute;
- each tensor's layout, as a named layout or as explicit element strides.

`conv2d_fwd`, `conv3d_fwd`, `conv3d_bwd_data` and `conv3d_bwd_weights` are their symmetric-padding,
cross-correlation, channels-last forms. They share the same references.

Not covered: alpha/beta scaling (hipDNN's conv nodes have none), fp8/int8 data and DOUBLE/INT32 compute (no
hipDNN conv reference serves them), and output padding (a dgrad problem gives dx's extents directly).

## `kernels/`

A kernel tree of native kernels, laid out by operation family and then by algorithm:

```text
kernels/
  CMakeLists.txt        the tree's own project: find_package(jitkc) when built on its own
  conv/                 NOTES.md; direct/, grouped/, zring/; tests/
  norm/                 NOTES.md; rmsnorm/; tests/
  tests/, tools/        tree-wide run cases and the PyTorch comparison tool
```

An algorithm directory holds the kernels that share it: a descriptor (`<name>.jitkcd.json`) and a kernel file
(`<name>.jitkc`) per kernel, plus the kernel's own files beside them: its catalog of shipped variants, its test file
(`<name>.test.json`: tolerance rows, resource budgets and ISA rules) and its recorded codegen statistics (`<name>.golden.json`).
The operation a kernel computes is not a kernel file: its descriptor names it, and the operation is defined once in
the operation library (`ops/`); a `<name>.run.py` beside the descriptor defines an operation the library does not
have. Adding or changing a kernel edits no shared file (see the
[design](design.md#2-the-descriptor-is-the-single-source-of-truth)). An operation that takes several launches keeps
each kernel in its own descriptor and kernel file, in the same directory. Each family keeps one `NOTES.md` with its
findings, its catalogue of techniques and its decision journal ([kernel optimization and expertise](optimization-process.md)),
and a `tests/` directory with the family's GPU tests (`test_<name>.cpp`, each run on the family directory).

The tree builds through the jitkc CMake package only: `jitkc_add_kernel_tests` builds and registers the tests,
and the tree adds budget, determinism, layout and `jitkc-tools run` tests with the package's tools. Its tests carry the
label `kernels`. It would eventually move out to the libraries that ship its kernels.

## `ported/`

Every kernel brought in from another project, grouped by origin: today the hip kernel provider's HIP kernels
(`ported/hipdnn/`). They stay here until the production set is decided.
They show that jitkc matches
existing implementations: each port keeps the original's kernel symbol, argument list and launch geometry, so the
original's host code can launch it, and it is compared with the original's output or code object. Some are used by
hipDNN engines. The tree is temporary: each kernel moves to its family under `kernels/` with clean tests and an
independent reference, or is removed.

- `ported/hipdnn/`: `conv_fwd_igemm_wmma/` and `conv_fwd_dw_rowtile/`, ports of the hip kernel provider's HIP
  implicit-GEMM and depthwise convolution kernels, with their tests and the benchmark against the HIP originals.

Like `kernels/`, it is its own CMake project on the package interface; its tests carry the label `ported`.
`kb/tools/jitkc_reuse.py` reports, per kernel set, how much of each set is built from the standard library.

## `tests/`

The compiler and standard-library tests. They use only jitkc's own kernels: the small test kernels in
`tests/kernels/` (for example `vadd`, `rownorm`, `rowsoftmax`, `stencil2d`, `gemm_blocks`, `rows_bwd`, `rows_quant`,
`unrolled` for long compiles and `llvm_opts` for LLVM backend options) and the kernels beside the tests that use
them (`std/`, `lang/`, `mm/`, `diagnostics/`). They pass with no kernel tree present.

Tests are registered with CTest in `cmake/JitkcTests.cmake`. Each `tests/test_<name>.cpp` is found by glob
(`jitkc_add_kernel_tests`), built as `jitkc_test_<name>` and registered as a `gpu` test on `tests/kernels`, so adding a
test edits no shared file. A `// jitkc-ctest:` line in the test source adds labels (`labels=slow`), passes another
directory (`dir=tests/std`), links the compiler library (`link=compiler`) or leaves the test unregistered (`off`,
with the reason). Labels select what runs:

| Label | Meaning |
|---|---|
| `nogpu` | Runs without a GPU. `ctest -L nogpu` is the CPU gate |
| `gpu` | Needs a HIP device, and compiles for and runs on `JITKC_TEST_TARGET` (default `gfx1151`). Each test takes a machine-wide lock file (`JITKC_GPU_LOCK`) so GPU jobs do not overlap. Use `-L '^gpu$'`, because `-L` is a regular expression and `gpu` alone also matches `nogpu` |
| `slow` | Takes more than about 30 seconds. `ctest -L nogpu -LE slow` is the quick loop |
| `worker` | The compile-worker suite |
| `kb` | Knowledge-base drift checks (also `ninja jitkc_check_kb`) |
| `kernels`, `ported` | Tests of a kernel tree, when the build includes it: `ctest -LE 'kernels\|ported'` runs jitkc's own suites only |

| Path | What it tests |
|---|---|
| `kernels/` | The test kernels, each naming its operation, with its recorded codegen statistics |
| `test_*.cpp` | The C API launch path (`test_launch`), memory-model constructs (`test_mm`), standard-library self-tests (`test_std`) and a C++-built kernel (`test_vecadd_native`) on the GPU |
| `common/` | Shared test helpers, installed with the package for kernel tests (`jitkc::test_support`): HIP checks, host f16/bf16 conversion, device buffers, compile-and-launch wrappers, error budgets, the generated default tolerance table |
| `robust/` | Robustness: a fuzzer over the test kernels, regression inputs from earlier findings, determinism and key sensitivity, concurrency, LLVM option isolation, and an intrinsic matrix over every target |
| `worker/` | The compile worker: fault injection, crash and hang containment, concurrency, host death, equivalence with in-process compiles, and the check that `libjitkc` links no LLVM |
| `diagnostics/` | That diagnostics stay precise and actionable |
| `std/` | Standard-library self-tests at both wave sizes, the CPU gate (`check_std.py`), and the BIR dump used for byte-identity checks |
| `mm/` | Memory-model constructs (atomics, fences, ordered loads and stores): the IR and ISA they must produce |
| `lang/` | Language features (device functions, schedule regions, LDS names, alias scopes across inlining, the build id, the op cap, how `jitkc` finds `jitkc-worker`) |
| `launch/`, `test_launch.cpp` | `jitkcLaunch` and `jitkcArtifactPrepare`: no HIP runtime loaded by compiles, a missing runtime diagnosed (CPU); concurrent first launches, the null stream and HIP graph capture (GPU) |
| `cmake_aot/` | The `jitkc_add_aot_catalog` helper: rebuilds only what changed, and gives identical bytes on a clean rebuild |
| `run/` | `jitkc-tools run`, without and with a GPU, on the test kernels |

`jitkc_resource_budgets`, `jitkc_determinism` and `jitkc_isa_listing` run on the test kernels; each kernel tree runs the
same tools on its own kernels. `jitkc_check_boundaries` checks the boundary rules.

## `examples/`

Example kernels and programs that show jitkc in use, built with the tests (they need HIP) and registered as
`gpu` tests. [`vector_add`](../examples/vector_add/vector_add.jitkc) is the smallest complete kernel, with its run
spec. [`c_api_vecadd`](../examples/c_api_vecadd/main.c) compiles it, with and without a fusion request, launches it
with HIP, and saves and reloads an artifact. The [C API guide](c-api.md) walks through it.

## `cmake/`

| File | What it is |
|---|---|
| `jitkcConfig.cmake.in` | The installed package configuration: imported targets `jitkc::jitkc`, `jitkc::jitkc-worker`, `jitkc::jitkc_cli` and `jitkc::test_support`, and the `JITKC_*` locations (std, tools, the SDK) |
| `Jitkc.cmake` | `jitkc_add_aot_catalog`, which builds a prebuilt catalog at build time (see the [command line guide](cli.md#prebuilt-catalogs-in-cmake)) |
| `JitkcTesting.cmake` | `jitkc_add_kernel_tests` (glob registration of a directory's `test_*.cpp`), `jitkc_gpu_test` and `jitkc_linux_only_test` |
| `JitkcTests.cmake` | jitkc's own CTest registration and labels |
| `jitkc.map` | The version script that exports only the C API (`jitkc[A-Z]*`) from `libjitkc` |
| `build_id.cmake` | Writes the compiler build id (`jitkcBuildId()`) at build time |
| `embed_std.cmake` | Generates the table that compiles `std/` into the client library |

The jitkc build defines the same targets (as aliases), variables and functions, so a kernel tree added with
`add_subdirectory` sees exactly what `find_package(jitkc)` gives it.

## Build outputs

A build produces:

| Output | What it is | Installed to |
|---|---|---|
| `libjitkc.so` | The C API; no LLVM | `lib/` |
| `jitkc-worker` | The compile worker; must sit beside `libjitkc` (or be named by `JITKC_WORKER_PATH`). Finds the SDK's `libLLVM` and comgr through its `RUNPATH` | `lib/`, beside the library (Windows: `bin\`, beside `jitkc.dll`) |
| `jitkc` | The command line | `bin/` |
| `jitkc/jitkc.h` | The header | `include/` |
| the standard library sources | `std/*.lua` (the library already contains std; these are for reading and for `stdDir`) | `share/jitkc/std/` |
| the CMake package | `jitkcConfig.cmake`, `Jitkc.cmake`, `JitkcTesting.cmake` | `lib/cmake/jitkc/` |
| kernel-test helpers | `tests/common` headers (`jitkc::test_support`) | `include/jitkc/testing/` |
| developer tools | the Python tools in `tools/`, with `kb/tools` and `kb/policy` | `share/jitkc/tools/`, `share/jitkc/kb/` |

Tests, examples, kernel trees and robustness tools are built in the build tree and not installed.
