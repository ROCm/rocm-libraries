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

- `kernels/norm`: RMSNorm with fused epilogues.
- `kernels/conv`: direct (2-D NHWC), small-group WMMA and 3-D convolution forward. GPU-tested, not hipDNN
  engines.
- `ported/hipdnn`: the hip kernel provider's implicit-GEMM (WMMA) and depthwise convolution forward kernels,
  written in jitkc.

## hipDNN integration

- hipDNN's plugin SDK has a `jitkc` kernel-source kind, with an optional knob vector.
- `-DHIPKERNELPROVIDER_ENABLE_JITKC=ON` (off by default) builds jitkc and three engines: `jitkc:rmsnorm`,
  `jitkc:conv_fwd_igemm_wmma` and `jitkc:conv_fwd_dw_rowtile`. Each ranks after the
  existing engines it overlaps.
- **AOT with JIT fallback.** `HkpJitkcAot.cmake` compiles each engine's catalog for the selected architectures
  and the descriptor packer packs it. Unfused graphs run the shipped object after checking its symbol, target
  and argument layout; fused graphs and knob vectors outside the catalog compile at plan build.
  `jitkc_aot_verify_<engine>` checks the objects against their manifest.
- Each engine has its own C++ pack in the provider for graph matching and binding.
- See [hipDNN integration](../hipdnn-integration.md).

## Tests and CI

- CTest labels separate `nogpu` from `gpu`, with `slow`, `worker`, `kb` and `jitkc` labels. GPU tests run on
  `JITKC_TEST_TARGET`, under the lock `JITKC_GPU_LOCK` names (an environment variable of that name sets it, so jobs
  that each own a GPU on one node can use their own lock).
- `JITKC_TEST_EMULATOR=<profile>` runs the `gpu` tests on TheRock's rocjitsu emulator through `tools/emu_run.py`,
  which proves each run is emulated and never reaches a real GPU; tests can select a smaller case set there.
- **CI flag.** The hipDNN superbuild CI builds jitkc (`-DHIPKERNELPROVIDER_ENABLE_JITKC=ON`) in its Linux and
  Windows jobs and runs its `nogpu` tests and the AOT verify checks, with slow tests nightly. Every TheRock build
  has jitkc off: pull requests, pushes, the nightly, and a default dispatch of TheRock Multi-Arch CI, on Linux and
  Windows. A dispatch of TheRock Multi-Arch CI with the `enable_jitkc` input set turns it on for that run, and the
  run's hipkernelprovider GPU test jobs then run the jitkc integration lanes.
- **Known gap:** no CI job runs jitkc's `gpu`-labelled tests (the kernel tests, `jitkc_kernels_run_gpu`,
  `jitkc_ported_run_gpu` and the rest). The superbuild runners have no GPU, and TheRock does not install jitkc's
  tests. They run on a local GPU (`JITKC_TEST_TARGET`) only.
- **Not yet validated at the branch tip:** the GPU tests and the provider's jitkc lanes on gfx950, gfx942 and
  gfx1151 (an MVP gate in the [plan](plan.md)), and anything on native Windows.

## Targets

The target table covers every target in the [README](../../README.md#supported-targets). Each kernel declares
its own set. Hardware coverage is uneven: several targets are only compiled for.
