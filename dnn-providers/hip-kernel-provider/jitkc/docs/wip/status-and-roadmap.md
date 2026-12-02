> **Interim document — work in progress.** This describes current plans and open questions. It will be revised or replaced as decisions are made.

# Status and roadmap

This page says what jitkc can do today, what is being worked on, and the order of the work ahead.
The decisions behind it are in the [design](../design.md); the targets it works toward are in
[requirements](requirements.md).

## What works today

### Compiler

- **Inputs and outputs** are as the [project README](../../README.md) describes: a descriptor, a kernel
  source file, knob values, a target and an optional fusion request go in; a code object, launch metadata
  and a content key come out.
- **Front end.** The `code:` section runs in a sandboxed, embedded Lua 5.4 with compile-time budgets and an
  operation cap. It builds a typed intermediate representation, which is verified before code generation.
- **Code generation** goes through the LLVM C API only, linked dynamically, with the final link through
  comgr's link action (cache off, environment pinned). Kernels contain no LLVM IR text: every construct has
  a `jitkc.*` form. Identical constants are one value in the intermediate representation, and alias scopes
  stay one set of nodes when device functions are inlined. A compile that sets LLVM options ends its worker,
  so options never reach another compile.
- **Device language features** include loops with explicit loop-carried values, `if` blocks that return
  values, ordered atomics and compare-and-swap, fences, ordered loads and stores, spin loops, waits, an
  LDS-only barrier variant that leaves memory loads in flight, and inline assembly with several outputs.
- **Determinism.** The same inputs give the same bytes. The content key covers the descriptor, kernel
  source, every imported module, knobs, target, fusion request, compiler build identity and toolchain.
  The build identity is the source commit of the build, marked when the tree was modified, so two compiler
  builds never share keys.

### Compile worker

- Every compile requested through the C API runs in `jitkc-worker`, a supervised process with a time limit
  and a memory limit. `libjitkc` links no LLVM. A worker that crashes, hangs or runs out of memory
  produces a diagnostic and is restarted; the host continues.
- A small worker pool runs compiles in parallel. A key that failed once is remembered for the life of the
  process, so it is not retried on every request.
- Supervision is implemented for Linux (`posix_spawn`) and Windows (a Job Object). Only the Linux build has
  been validated so far.

### C API (`include/jitkc/jitkc.h`)

Available today:

- loading a descriptor and kernel, from files or from memory;
- setting knobs and checking them against their domains and constraints, without compiling;
- checking a problem's applicability without compiling (`jitkc_kernel_check_args`). Today, an expression that
  names a parameter the caller did not supply is skipped rather than reported;
- compiling, with an optional fusion request, and computing a request's content key without compiling;
- an in-process artifact cache keyed by content, and serializing and reloading artifacts. There is no disk
  cache;
- launching on the caller's stream (`jitkc_launch`), and loading a kernel on a device ahead of time for HIP
  graph capture (`jitkc_artifact_prepare`). The HIP runtime is loaded on first launch, never linked;
- packing kernel arguments, reporting argument offsets, and evaluating the launch grid, workgroup size and
  dynamic LDS, for callers that launch with their own HIP calls;
- diagnostics with a failure class, and a log callback.

Not yet available, although the [design](../design.md#7-the-c-api-works-on-single-kernels) places them in
the C API's scope:

- the workspace size a kernel needs, and preconditions such as an output that must be zeroed first;
- enumerating a kernel's variants (the command line can do this today);
- checking a fusion request without compiling;
- a shared library version (SOVERSION) and a written ABI policy.

### Command line and tools

- `jitkc` compiles to files and emits intermediate forms; checks knobs; enumerates valid knob vectors;
  prints a kernel's schema; and writes hipDNN descriptor files, either for compile-on-demand use or with
  prebuilt code objects (`--aot`).
- The CMake function `jitkc_add_aot_catalog` builds prebuilt catalogs with dependency files, so unchanged
  inputs do not rebuild.
- `tools/jitkc-tools` is a developer tool that runs, checks and times one variant on a GPU, maintains per-kernel
  resource budgets and a report of codegen changes, and predicts LDS bank conflicts. It is written in Python and is not part of the
  compile path.

### Standard library

- `std/` holds 35 modules at version 1.1.0, organized in five layers from target atoms to complete blocks.
  See [standard library design](std-library-design.md).
- The library is compiled into the client library. A kernel pins the std major it is written against (the
  descriptor's `"std"` field), and `jitkc hipdnn` bundles every imported module, with its digest, beside the
  descriptor files.
- Every module documents its usage, semantics, targets and when not to use it. The module index in the
  knowledge base is generated from those headers and checked for drift.

### Knowledge base and its tools

- `kb/` holds the language reference, playbooks, GPU pages, testing policy and tolerance table, and
  task-oriented skills. [`kb/AGENTS.md`](../../kb/AGENTS.md) is the entry point.
- `kb/tools/` checks the knowledge base against the source (`check_kb.py`, `check_reference.py`),
  generates the module index (`std_index.py`), compares ISA statistics (`isa_stats.py`), records
  performance (`perf_record.py`), generates tolerances (`gen_tolerances.py`), predicts LDS conflicts
  (`jitkc_lds.py`) and reports standard-library reuse (`jitkc_reuse.py`).

### hipDNN integration

- hipDNN's plugin SDK has a `jitkc` kernel source kind. The hip kernel provider compiles jitkc
  kernels at plan build through the C API, then loads and launches them itself.
- It is optional at build time: `-DHIPKERNELPROVIDER_ENABLE_JITKC=ON`, off by default.
- **JIT engines today:**
  - convolution forward, implicit GEMM, with fused pointwise epilogues;
  - convolution forward, depthwise;
  - RMSNorm, with fused pointwise epilogues;
  - scaled dot-product attention forward on CDNA (gfx90a, gfx942, gfx950): FlyDSL's generic prefill kernel,
    beside FlyDSL's own prebuilt objects of it.
- Each engine has its own C++ matching and binding code in the provider. Replacing that with generated,
  declarative matching is planned (phase 4).
- Prebuilt (AOT) hipDNN descriptor files can be generated, but loading them through hipDNN's packaging
  has not yet been exercised end to end.

### Targets

The compiler's target table covers every target in the [README](../../README.md#supported-targets). Which
targets a given kernel supports is up to the kernel. Hardware coverage so far is uneven: RDNA 3.5 and the
main CDNA targets have been exercised on hardware; several others have only been compiled for.

### Tests

CTest labels separate tests that need no GPU (`nogpu`) from GPU tests (`gpu`), with further labels for
slow, worker and knowledge-base checks. There are per-kernel GPU tests against CPU references, standard
library self-tests for wave32 and wave64, diagnostics tests, resource budgets and a fuzzing harness.

## In progress

The complete list of work, grouped by area with sizes and verification, is in
[work areas](work-areas.md).

- **Moving duplicated kernel code into the standard library,** under the byte-identity rule, tracked with
  `kb/tools/jitkc_reuse.py`.
- **Windows validation** of the compiler, the worker and the hipDNN integration.
- **Design decisions** on the descriptor format, the fusion request and the remaining
  [open decisions](open-decisions.md).

## Roadmap

The phases are ordered; a phase starts when the one before it passes its gate, except where noted.

### 1. Standard-library support in the compiler

- The compiler features std builds on are available (see [standard library design](std-library-design.md#compiler-features-std-depends-on));
  this phase closes with the gate below.
- **Gate:**
  - every existing kernel produces identical code objects before and after, or each difference is
    explained by an ISA comparison with unchanged resources;
  - a clean install resolves the standard library with no source tree present;
  - the standard-library self-tests pass on hardware at both wave sizes.

### 2. Trust boundary, portability and API stability

- Compile-time budgets that kernel code cannot catch or escape; bounded parsers for every input.
- Structured diagnostics with source locations throughout the C API; a SOVERSION and an ABI policy.
- Windows builds and tests, matching Linux.
- **Gate:**
  - a fuzzing campaign with no findings, including budget-escape and deep-nesting inputs;
  - the host survives forced worker crashes, hangs and memory exhaustion on Linux and Windows;
  - the full test suite passes on Windows.

### 3. Descriptor v1 and the complete single-kernel C API

- The next descriptor format (see [open decisions](open-decisions.md#descriptor-v1)): strict keys,
  fail-closed name resolution, tensor shapes on parameters, workspace size and preconditions, and the
  chosen form of consumer sections, derived values and inheritance.
- Three-state applicability (pass, fail, cannot evaluate), failing closed by default.
- The C API items listed above as not yet available, plus interface metadata so consumers never read the
  descriptor file directly.
- A converter from the current format.
- **Gate:**
  - every existing descriptor converts and produces identical code objects;
  - a consumer outside hipDNN can compile, check and launch a kernel without restating its interface.

### 4. hipDNN boundary

- hipDNN descriptor files generated from the descriptor's hipDNN section, with applicability published in
  hipDNN's expression form.
- One generic engine adapter in the provider in place of per-engine C++.
- Kernel chains, such as a kernel and its merge pass, expressed as engine recipes in the hipDNN section.
- Prebuilt catalogs delivered through hipDNN's packaging, end to end.
- **Gate:**
  - a new kernel ships into hipDNN with no C++ changes;
  - existing engines keep their test-bundle pass counts after their hand-written matchers are removed;
  - a prebuilt catalog loads and runs in hipDNN.

### 5. Fusion graphs

This phase needs phase 3's descriptor. Terminal reductions also use the atomics that exist today.

- The fusion request v1 (see [fusion design](fusion-design.md)): pointwise graphs with fan-out, fan-in,
  side outputs and per-node compute types; the full pointwise and reduction vocabulary; terminal
  reductions.
- A pointwise-only kernel for graphs with no core operation.
- A fusion admission check that needs no compile.
- **Gate:**
  - hipDNN's pointwise-only and core-operation-plus-pointwise test bundles pass with no failures;
  - every operation is checked against the CPU reference;
  - equivalent graphs produce one content key;
  - fused kernels are at least as fast as the unfused sequence.

### 6. Core kernel families (first release)

- **Compiler:** the remaining math functions and casts, and target rows for every supported target.
- **Standard library:** a non-matrix (dot-product) path, split-K and stream-K, and blocks for every
  family below.
- **Families:**
  - GEMM: batched, grouped, split-K and stream-K, fp32, and explicit TF32;
  - convolution: forward, data gradient and weight gradient; NCHW and NHWC; fp32; every supported target,
    including targets without matrix cores;
  - attention, normalization, reductions and softmax, and resampling.
- **Gate, per family:**
  - checked against the CPU reference on hardware for every target in the family's set;
  - performance at or above the best existing hipDNN engine under hipDNN autotuning;
  - hipDNN test bundles pass with no failures.

### 7. Low precision, mixture of experts and LLM serving (second release)

- Starts with a design proposal for fp8, fp6, fp4, MX scaling and int4 in the type system and the standard
  library. That design is deferred until this phase.
- Gather and scatter through index tensors, device-side problem tables, and scaled matrix instructions.
- Families: quantization; low-precision GEMM and attention; mixture-of-experts routing, grouped GEMM and
  combine; serving kernels such as rotary embedding, KV-cache writes and sampling.
- **Gate, per family:**
  - bit-exact against the CPU reference, following the OCP MX specification and PyTorch semantics;
  - performance at or above the existing ROCm kernels and hipDNN engines on the CDNA targets.

### 8. Knowledge base, authoring and Python

- A drift check for the knowledge base in CI; GPU pages and playbooks for every target class.
- Python bindings over the C API.
- **Gate:** an automated agent, given only the knowledge base, writes a correct CDNA kernel and a correct
  RDNA kernel that meet their performance targets.

### 9. ROCm integration

- jitkc as an optional component of the ROCm build, with CI on Linux and Windows.
- **Gate:** the [requirements](requirements.md) are reviewed and signed off by the owning teams.
