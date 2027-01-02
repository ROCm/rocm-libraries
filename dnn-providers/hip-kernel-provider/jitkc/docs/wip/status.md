> **Interim document — work in progress.** This describes current plans and open questions. It will be revised or replaced as decisions are made.

# Status

This page says what jitKC does today. The work ahead, with its gates, is in the [plan](plan.md); the decisions
behind it are in the [design](../design.md).

## Compiler

- **Inputs and outputs** are as the [project README](../../README.md) describes: a descriptor, a kernel source,
  knob values, a target and an optional fusion request go in; a code object, launch metadata and a content key
  come out.
- **Front end.** The `code:` section is jkl, a source-compatible subset of Lua 5.4, run by jitKC's own sandboxed
  interpreter (`src/jkl`) with compile-time budgets and an operation cap. It builds BIR, jitKC's typed intermediate representation,
  which is verified before code generation.
- **Code generation** uses the LLVM C API only, linked dynamically; the final link goes through comgr (cache off,
  environment pinned). Kernels contain no LLVM IR text. A compile that sets LLVM options ends its worker, so
  options never reach another compile.
- **Device language:** loops with explicit loop-carried values, `if` blocks that return values, ordered atomics
  and compare-and-swap, fences, ordered loads and stores, spin loops, waits, an LDS-only barrier, and inline
  assembly with several outputs.
- **Code generation controls:** a per-kernel machine-scheduler strategy (`jitkc.fn_attr("amdgpu-sched-strategy",
  ...)`, applied to the kernel's device functions too; no target sets one by default), scheduling fences and
  hot-loop schedule hints, and an allow-list of LLVM options. The KB's
  [scheduling playbook](../../kb/playbooks/scheduling.md) says which lever to use on CDNA and RDNA.
- **Kernel-argument loads.** Where scalar loads share a wait counter with LDS (gfx9 to gfx11), the kernel
  arguments an outermost LDS loop uses, and those used after it up to the next loop, are read before the loop, so
  its LDS waits are not drained by a pending argument load.
- **Determinism.** The same inputs give the same bytes. The content key covers the descriptor, kernel source,
  every imported module, knobs, target, fusion request, toolchain and the compiler's build identity.

## Compile worker

- Every compile, from the C API or the command line, runs in `jitkc-worker`, a supervised process with a time
  limit and a memory limit. `libjitkc` links no LLVM. A worker that crashes, hangs or runs out of memory yields
  a diagnostic and is restarted.
- A small pool runs compiles in parallel. A key that failed is remembered for the life of the process.
- Supervision is implemented for Linux (`posix_spawn`) and Windows (a Job Object). Only Linux is validated.

## C API (`include/jitkc/jitkc.h`, version 9)

- Available: loading a descriptor and kernel from files or memory; setting and checking knobs; checking a
  problem's applicability without compiling (`jitkcKernelCheckArgs`); compiling with an optional fusion
  request; the content key without compiling (`jitkcCompileKey`); an in-process artifact cache, serializing and
  reloading artifacts; argument packing and launch geometry; launching on the caller's stream (`jitkcLaunch`)
  and preparing for HIP graph capture (`jitkcArtifactPrepare`); diagnostics with a failure class and a log
  callback. The HIP runtime is loaded on first launch, never linked.
- Argument checks: an integer parameter must fit its type's signed range, and a launch whose grid passes one
  dispatch's 2^32 - 1 work items on an axis is refused, both in the applicability check and at launch.
- Not yet available: workspace size and preconditions; variant enumeration (the command line has it); a fusion
  admission check; three-state applicability (an expression naming an unsupplied parameter is skipped today); a
  SOVERSION and an ABI policy.

## Command line and tools

- `jitkc` compiles to files, emits intermediate forms, checks knobs, enumerates variants, prints a kernel's
  schema, and writes hipDNN descriptor files with `jitkc hipdnn`, for JIT or with prebuilt objects (`--aot`),
  with a manifest and `--verify`. A descriptor's `hipdnn.revision` sets the engine descriptor's content revision,
  so a kernel or catalog change bumps the revision while the engine id stays fixed.
- The CMake function `jitkc_add_aot_catalog` builds prebuilt catalogs incrementally, with dependency files.
- `tools/jitkc-tools` runs, checks and times one variant on a GPU, keeps resource budgets and a codegen change
  report, and predicts LDS bank conflicts. It is Python and never in the compile path.
- LDS analysis: a bank-conflict model per target with measured access classes (including `st64` pairs, RDNA
  `b64` pairs and sub-dword accesses), a probe that measures them, and an evaluator of the emitted ISA
  (`tests/lds_emitted/check_lds_emitted.py`) that follows control flow, models lane masks, `exec` and kernel
  arguments, prices later loop iterations and checks address ranges.
- `tools/gemm_tile_plan.py` plans GEMM macro tiles that fill a GPU's CUs within the LDS and register budgets.

## Standard library, operations and knowledge base

- `std/`: 36 modules at version 1.1.0, in five layers from target atoms to blocks, compiled into the client
  library. A descriptor pins the std major; `jitkc hipdnn` bundles every imported module with its digest. See
  [standard library design](std-library-design.md). `std.target` holds per-target facts, gfx906 included.
- `std.block.gemm` (module version 11): caller layouts, overlapped fragment reads, fused compute and chunked sums;
  gfx950's double-K MFMA atoms for 16-bit tiles; K-major operands, read with `ds_read_b64_tr_b16` on gfx950 or
  loaded straight into registers (`kmajor = "regs"`); AGPR accumulators (`acc = "agpr"` or `"auto"`) with only the
  waits the ISA requires; vector stores of a register-B tile; RDNA WMMA tiles of 128 accumulators a lane; and
  gfx11 replicated-fragment options.
- `std.fma_tile`: a VALU register-tile GEMM, issued in RDNA dual-issue order and as CDNA packed FMAs.
- `ops/`: one definition per operation (roles, references, tolerance classes, smoke problems), used by
  `jitkc-tools run`.
- `kb/`: language reference, playbooks (scheduling levers by target among them), pitfalls (including holding a
  load at its issue point with an `asm` statement on its base), GPU pages and test policy, checked against the
  source by `kb/tools/check_kb.py` and `check_reference.py`. [`kb/AGENTS.md`](../../kb/AGENTS.md) is the entry point.

## Kernels

jitKC ships no production kernel. Its own test kernels (`tests/kernels/`, `tests/std/selftest/`) stand in for
them in every test; `tests/kernel_tree` is the kernel tree example, built through the package interface alone.
The hip kernel provider ships one engine built with jitKC, `jitkc:rmsnorm`; further engines arrive in separate pull
requests (convolution, the rest of normalization).

## hipDNN integration

- hipDNN's plugin SDK (1.3.0) has a `jitkc` kernel-source kind; the knob vector is the UKD's metadata.
- `-DHIPKERNELPROVIDER_ENABLE_JITKC=ON` (off by default) builds jitKC, `jitkc-worker` beside the plugin, the
  generic adapter (`JitkcKernelCode`: matching, the JIT, AOT and prebuilt paths, generic targets,
  `HIPKERNELPROVIDER_JITKC_REQUIRE_JIT`) and the `jitkc:rmsnorm` engine.
- **AOT with JIT fallback.** `cmake/HkpJitkc.cmake` compiles each registered engine's catalog for the selected
  architectures (an RDNA architecture for its generic target), and the staging step packs the prebuilt objects
  and places the JIT entries beside them. Unfused graphs run the shipped object after checking its symbol, target
  and argument layout; fused graphs and the JIT entries compile at plan build. `jitkc_aot_verify_<engine>` checks
  the objects against their manifest.
- The adapter is tested with the test kernel `rownorm`: host cases read its descriptor from the test-kernel
  directory the package exports. `jitkc:rmsnorm`'s device suite runs on its staged objects and JIT entries.
- Each engine has its own C++ pack in the provider for graph matching and binding.
- See [hipDNN integration](../hipdnn-integration.md).

## Tests and CI

- CTest labels separate `nogpu` from `gpu`, with `slow`, `worker`, `kb`, `kernel_tree` and `jitkc` labels. GPU tests run on
  `JITKC_TEST_TARGET`, under the lock `JITKC_GPU_LOCK` names (an environment variable of that name sets it, so jobs
  that each own a GPU on one node can use their own lock).
- `JITKC_TEST_EMULATOR=<profile>` runs the `gpu` tests on TheRock's rocjitsu emulator through `tools/emu_run.py`,
  which proves each run is emulated and never reaches a real GPU; tests can select a smaller case set there.
- **CI flag.** The hipDNN superbuild CI builds jitKC (`-DHIPKERNELPROVIDER_ENABLE_JITKC=ON`) in its Linux and
  Windows jobs and runs its `nogpu` tests and any AOT verify checks, with slow tests nightly. Every TheRock build
  has jitKC off: pull requests, pushes, the nightly, and dispatches of TheRock Multi-Arch CI, on Linux and Windows.
  A jitKC-on TheRock run uses a throwaway test branch whose only extra commit adds
  `"extra_cmake_options": "-DTHEROCK_FLAG_HIPKERNELPROVIDER_ENABLE_JITKC=ON"` to the `external_repo` config in
  `therock-multi-arch-ci.yml`, then dispatches that branch; the recipe lives outside the repository. That run's
  hipkernelprovider test jobs run the jitKC suites of `hip_kernel_provider_tests`, including
  `jitkc:rmsnorm`'s device suite from the standard tier.
- **Prerequisite tests.** A missing prerequisite (Python and numpy, the LLVM tools, the HIP runtime, `jitkc-worker`,
  a GPU) is one failing CTest fixture setup; the tests that need it report as not run
  ([testing strategy](../testing-strategy.md#prerequisites)).
- **Known gap:** no CI job runs jitKC's `gpu`-labelled tests (the C API and standard-library tests,
  `jitkc_run_gpu`, the kernel tree example and the rest). The superbuild runners have no GPU, and TheRock does not install jitKC's
  tests. They run on a local GPU (`JITKC_TEST_TARGET`) only.
- **Not yet validated at the branch tip:** a scheduled GPU run of the test kernels on each supported family and
  the adapter's and `jitkc:rmsnorm`'s device cases (MVP gates in the [plan](plan.md)), and anything on native
  Windows.

## Targets

The target table covers every target in the [README](../../README.md#supported-targets). Each kernel declares
its own set. Hardware coverage is uneven: several targets are only compiled for.
