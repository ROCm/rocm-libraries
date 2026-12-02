> **Interim document — work in progress.** This describes current plans and open questions. It will be revised or replaced as decisions are made.

# Plan: land jitkc as hipDNN's kernel tool

## Goal

- **jitkc is a kernel compiler and toolchain for hipDNN's kernels.** It is designed so it could later
  become a product, but its first and only consumer is hipDNN, through the hip kernel provider.
- **The value for hipDNN:**
  - **Build-time AOT:** kernels compile from source during the hipDNN build, with `jitkc`. No prebuilt code
    objects are stored in DVC.
  - **Run-time JIT where wanted:** the same kernel source compiles at plan build, for shapes or knob values a
    build did not cover.
  - **Generated hipDNN files:** descriptors are generated from one kernel descriptor (`jitkc hipdnn`), not
    written and restated by hand.
- **The first goal after landing** is to move the new convolution kernels onto jitkc.

## What changes

### 1. Remove the ported attention kernels
- Delete the attention kernels ported from another kernel library, and everything that exists only to serve
  them:
  - their kernel sources, shared modules and tests;
  - their jitkc attention engines and catalogs in the hip kernel provider;
  - their UHD models and data paths, and the byte-identity tooling.
- **Stop matching another library's code objects byte for byte.** Kernels here are owned here.
- **Keep the engine fixes made along the way that also help the existing prebuilt engines.** Review each
  pack change before dropping it:
  - the attention launch path no longer waits on the host (per-launch metadata is written on the device);
  - the gfx942 GQA-group fix;
  - the test fixes (fixture paths, target-fact skips).

### 2. Land the core
- **Compiler and tooling:** the compiler core, C API, compile worker, `jitkc` (including `jitkc hipdnn`), the
  standard library, the operation library, `jitkc-tools run` / `jitkc_sweep` / profiling tools, the knowledge base and
  the docs.
- **The hip kernel provider integration:**
  - the jitkc build option;
  - the JIT path at plan build (`JitkcKernelCode`);
  - the generated-descriptor path.
- **Build-time AOT in the provider build.** The pieces exist: `jitkc hipdnn --aot` writes hipDNN descriptor files
  with prebuilt code objects, and the CMake function `jitkc_add_aot_catalog` builds catalogs incrementally. What is
  missing is wiring them into the provider build for the shipped targets, and loading the result through
  hipDNN's packaging end to end (not yet exercised). This replaces DVC for jitkc kernels. Key outputs by
  content and fail the build on drift, so a stale object can never ship.
- **CI:** nogpu tests in the hipDNN CI, GPU tests on the hipDNN CI GPUs, clang-tidy 20 on changed lines.
  Decide the build option's default.
- **One body of work,** with the reviewer guide in `docs/review/`.

### 3. Trial kernels for landing
Pick a small set that exercises AOT, JIT and a hipDNN engine end to end. Candidates:

| Kernel | Why |
|---|---|
| Convolution forward, implicit GEMM (WMMA) and depthwise (`ported/hipdnn`) | Already have hipDNN JIT engines (implicit GEMM with fused epilogues); the closest path to the new convs |
| FlyDSL-derived CDNA SDPA forward (`kernels/attention/fwd_prefill_flydsl`) | Has a hipDNN JIT engine; 1.39x (gfx950) and 1.19x (gfx942) over the original kernel after the optimization loop |
| RMSNorm (with fused epilogues) | Small, already has a hipDNN JIT engine, quick to review |

### 4. Move the new convolutions
- Write each conv kernel as a `.jitkc` kernel plus descriptor, with knobs kept to those that change the time.
- Generate the hipDNN files with `jitkc hipdnn`.
- Build them AOT for the shipped targets, and remove their DVC objects.
- Keep JIT available for shapes outside the AOT set.

### 5. Docs and positioning
- Replace the earlier proof-of-concept framing with "hipDNN's kernel compiler, designed to grow into a
  product".
- `docs/wip`: keep the general-product designs (descriptor v1 consumer sections, Python package, other
  consumers) as future work, not planned now.

## Order of work
1. Remove the ported attention kernels, keeping the general engine fixes (section 1).
2. Choose the trial kernels (section 3).
3. Build-time AOT in CMake, replacing DVC for those kernels (section 2).
4. CI enrollment, the reviewer guide, and the landing PR (section 2).
5. Move the new convolutions (section 4).
