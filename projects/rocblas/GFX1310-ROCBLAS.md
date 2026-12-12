# rocBLAS for gfx1310 (RDNA 5) — reference enablement

**Status: BUILD-VERIFIED ONLY.** No gfx1310 silicon exists as of this writing
(December 2026), so nothing in this patch set has been run on hardware. This
is prep work, offered as a reference: it demonstrates that rocBLAS can be
configured, generated, compiled, and installed for the gfx1310 target today,
using the gfx1310 support already present in ROCm's staging LLVM.

## What this changes

1. `projects/rocblas/CMakeLists.txt` — `gfx1310` appended to the
   `TARGET_LIST_ROCM_*` lists, so the target passes the supported-targets
   gate for current ROCm versions.
2. `shared/tensile/Tensile/TensileSupportedArchitectures.cmake` — `gfx1310`
   added to Tensile's supported-architecture list.
3. `shared/tensile/Tensile/Common.py` — `(13,1,0)` added to `SupportedISA`.
4. `shared/tensile/Tensile/AsmCaps.py` — a `(13, 1, 0)` capability entry,
   cloned from the `(12, 0, 1)` (gfx1201) entry as the nearest sibling.
5. `projects/rocblas/library/src/blas3/Tensile/Logic/asm_full/gfx1310/` —
   new Tensile logic directory, adapted from the `navi31` (gfx1100) logic
   with the architecture retagged to `gfx1310`. The public tree ships no
   gfx12 logic (production gfx1200/gfx1201 libraries are generated from
   unpublished logic), so gfx1100 is the nearest *published* sibling. The
   tuning data is therefore Navi 31's, including its CU counts and its
   device tags (73bf / 744c) — this logic is a starting point for
   bring-up, not a tuned gfx1310 set.

## Toolchain used

- ROCm `llvm-project`, branch `amd-staging` (clang 24.0.0git,
  commit b67459e717348739479e0e7ae84b36124a578055), built with
  AMDGPU+X86 targets; device libraries built from the same tree
  (`oclc_isa_version_1310.bc` present).
- Stock ROCm 7.2.4 HIP runtime/headers, with the staging compiler in
  front of it (`ROCM_PATH` pointing at a merged root).

## Build notes (the non-obvious parts)

- Tensile's assembler probe resolves its assembler from the ROCm root in
  its config, not from `PATH`. If `ROCM_PATH` points at a stock install,
  the probe silently uses the stock clang, every gfx1310 capability test
  fails ("invalid target ID"), and library generation aborts with
  "No requested architecture is supported". Point `ROCM_PATH` at the
  staging toolchain root.
- The staging header `__clang_hip_libdevice_declares.h` is missing four
  float declarations that the f64/f16 sections have: `__ocml_exp10_f32`,
  `__ocml_log_f32`, `__ocml_log10_f32`, `__ocml_log2_f32`. The functions
  themselves exist in the gfx1310 OCML bitcode. Declaring them (a local
  toolchain fix, *not* part of this patch set) unblocks compilation of
  `amd_hip_bf16.h` users such as TensileHost. Flagged here as a likely
  upstream LLVM header omission.

## Verification performed

- Configure: `GPU_TARGETS=gfx1310` completes against the staging toolchain.
- Build: full `ninja` build completes (487 steps); `librocblas.so.5.10`
  linked.
- Install: `ninja install` completes; the install tree contains
  `lib/rocblas/library/gfx1310/` with `Kernels.so-000-gfx1310.hsaco` and
  the lazy Tensile library data files for gfx1310.
- Not verified: any runtime behavior. There is no hardware to run it on.

## Provenance

Produced on a consumer system (Ryzen 9 9900X3D, Ubuntu 24.04) as an
independent reference contribution.

