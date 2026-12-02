> **Interim document — work in progress.** This describes current plans and open questions. It will be revised or replaced as decisions are made.

# Status

This page says what jitkc does today. The work ahead, with its gates, is in the [plan](plan.md); the decisions
behind it are in the [design](../design.md).

## Compiler

- **Inputs and outputs** are as the [project README](../../README.md) describes: a descriptor, a kernel source,
  knob values, a target and an optional fusion request go in; a code object, launch metadata and a content key
  come out.
- **Front end.** The `code:` section is jkl, a source-compatible subset of Lua 5.4, run by jitkc's own sandboxed
  interpreter (`src/jkl`) with compile-time budgets and an operation cap. It builds BIR, jitkc's typed intermediate representation,
  which is verified before code generation.
- **Code generation** uses the LLVM C API only, linked dynamically; the final link goes through comgr (cache off,
  environment pinned). Kernels contain no LLVM IR text. A compile that sets LLVM options ends its worker, so
  options never reach another compile.
- **Device language:** loops with explicit loop-carried values, `if` blocks that return values, ordered atomics
  and compare-and-swap, fences, ordered loads and stores, spin loops, waits, an LDS-only barrier, and inline
  assembly with several outputs.
- **Determinism.** The same inputs give the same bytes. The content key covers the descriptor, kernel source,
  every imported module, knobs, target, fusion request, toolchain and the compiler's build identity.

## Compile worker

- Every compile, from the C API or the command line, runs in `jitkc-worker`, a supervised process with a time
  limit and a memory limit. `libjitkc` links no LLVM. A worker that crashes, hangs or runs out of memory yields
  a diagnostic and is restarted.
- A small pool runs compiles in parallel. A key that failed is remembered for the life of the process.
- Supervision is implemented for Linux (`posix_spawn`) and Windows (a Job Object). Only Linux is validated.

## C API (`include/jitkc/jitkc.h`, version 6)

- Available: loading a descriptor and kernel from files or memory; setting and checking knobs; checking a
  problem's applicability without compiling (`jitkcKernelCheckArgs`); compiling with an optional fusion
  request; the content key without compiling (`jitkcCompileKey`); an in-process artifact cache, serializing and
  reloading artifacts; argument packing and launch geometry; launching on the caller's stream (`jitkcLaunch`)
  and preparing for HIP graph capture (`jitkcArtifactPrepare`); diagnostics with a failure class and a log
  callback. The HIP runtime is loaded on first launch, never linked.
- Not yet available: workspace size and preconditions; variant enumeration (the command line has it); a fusion
  admission check; three-state applicability (an expression naming an unsupplied parameter is skipped today); a
  SOVERSION and an ABI policy.

## Command line and tools

- `jitkc` compiles to files, emits intermediate forms, checks knobs, enumerates variants, prints a kernel's
  schema, and writes hipDNN descriptor files with `jitkc hipdnn`, for JIT or with prebuilt objects (`--aot`),
  with a manifest and `--verify`.
- The CMake function `jitkc_add_aot_catalog` builds prebuilt catalogs incrementally, with dependency files.
- `tools/jitkc-tools` runs, checks and times one variant on a GPU, keeps resource budgets and a codegen change
  report, and predicts LDS bank conflicts. It is Python and never in the compile path.

## Standard library, operations and knowledge base

- `std/`: 35 modules at version 1.1.0, in five layers from target atoms to blocks, compiled into the client
  library. A descriptor pins the std major; `jitkc hipdnn` bundles every imported module with its digest. See
  [standard library design](std-library-design.md).
- `ops/`: one definition per operation (roles, references, tolerance classes, smoke problems), used by
  `jitkc-tools run`.
- `kb/`: language reference, playbooks, GPU pages and test policy, checked against the source by
  `kb/tools/check_kb.py` and `check_reference.py`. [`kb/AGENTS.md`](../../kb/AGENTS.md) is the entry point.

## Kernels

- `kernels/norm`: RMSNorm with fused epilogues.
- `kernels/attention`: a CDNA scaled dot-product attention forward derived from FlyDSL's prefill kernel.
- `kernels/conv`: direct (2-D NHWC), small-group WMMA and 3-D convolution forward. GPU-tested, not hipDNN
  engines.
- `ported/hipdnn`: the hip kernel provider's implicit-GEMM (WMMA) and depthwise convolution forward kernels,
  written in jitkc.

## hipDNN integration

- hipDNN's plugin SDK has a `jitkc` kernel-source kind, with an optional knob vector.
- `-DHIPKERNELPROVIDER_ENABLE_JITKC=ON` (off by default) builds jitkc and four engines: `jitkc:rmsnorm`,
  `jitkc:conv_fwd_igemm_wmma`, `jitkc:conv_fwd_dw_rowtile` and `jitkc:flydsl_sdpa_cdna`. Each ranks after the
  existing engines it overlaps.
- **AOT with JIT fallback.** `HkpJitkcAot.cmake` compiles each engine's catalog for the selected architectures
  and the descriptor packer packs it. Unfused graphs run the shipped object after checking its symbol, target
  and argument layout; fused graphs and knob vectors outside the catalog compile at plan build.
  `jitkc_aot_verify_<engine>` checks the objects against their manifest.
- Each engine has its own C++ pack in the provider for graph matching and binding.
- See [hipDNN integration](../hipdnn-integration.md).

## Tests and CI

- CTest labels separate `nogpu` from `gpu`, with `slow`, `worker`, `kb` and `jitkc` labels. GPU tests run on
  `JITKC_TEST_TARGET`.
- The Linux hipDNN superbuild lane builds jitkc and runs its `nogpu` tests and the AOT verify checks, with slow
  tests nightly. The Windows lane builds with jitkc off.
- **Not yet validated at the branch tip:** the GPU tests and the provider's jitkc lanes on gfx950, gfx942 and
  gfx1151 (an MVP gate in the [plan](plan.md)), and anything on native Windows.

## Targets

The target table covers every target in the [README](../../README.md#supported-targets). Each kernel declares
its own set. Hardware coverage is uneven: several targets are only compiled for.
