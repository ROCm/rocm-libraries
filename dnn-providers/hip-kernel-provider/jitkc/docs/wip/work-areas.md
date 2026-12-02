> **Interim document — work in progress.** This describes current plans and open questions. It will be revised or replaced as decisions are made.

# Work areas

This page lists the work that jitkc needs, grouped by area, so that contributors can pick a piece and
work on it without colliding with others. It complements the [status and roadmap](status-and-roadmap.md),
which orders the larger phases.

## The goal: a complete compiler, not one grown on demand

Someone writing a kernel should not have to change the compiler, the standard library or the knowledge
base to do it. That only holds if each surface is complete for its whole domain: every type, every target,
every variant that the hardware and LLVM support. Today several surfaces cover only the cases that existing
kernels needed. Filling them out deliberately, once, gives authors a predictable tool and avoids many
authors patching the same shared code.

Each item below says what is needed, how big it is (S, M or L), and how to verify it. Items marked
**design first** need a decision recorded in [open decisions](open-decisions.md) before implementation.

## Rules for every change

- **Existing kernels keep their bytes.** Unless a change is meant to alter code generation, every existing
  kernel must produce an identical code object before and after. The byte-identity harness and the
  per-kernel resource budgets check this; the codegen change report shows what moved.
- **Measure the domain, do not guess it.** Take the complete set from an authoritative source (LLVM's
  intrinsic definitions, the assembler's acceptance per processor, the LLVM language reference) and record
  how the coverage was measured.
- **Hardware facts are per processor.** Processors inside one marketing family can differ. For example,
  gfx1150–gfx1153 have a scalar floating-point ALU that gfx1100–gfx1103 lack.
- **Keep changes local.** A kernel's tests, tolerances and budgets live with the kernel. Changes to a
  standard-library contract are discussed first, because they affect every kernel that uses it.

## 1. Compiler

Code: `src/front`, `src/ir`, `src/codegen`, `src/core`.

### Correctness fixes (S)

These are defects, not gaps. Each should come with a test that failed before the fix.

- The intrinsic table admits `fma.legacy` on gfx9 targets, where LLVM cannot select it and aborts.
- `div.scale` is admitted but cannot be called: it returns `{f32, i1}`, and `jitkc.intrinsic` accepts only
  struct results whose fields share one type.
- Casts: f16 ↔ bf16 fails LLVM verification; bf16 → i1 aborts code generation; float → i1 is emitted as
  a float-to-int conversion, so 1.0 becomes poison instead of following the documented `!= 0` rule.
- bf16 remainder (`%`) and f64 `log` and `log2` fail with "no libcall".
- `jitkc.for_(n, 0, -1)` silently runs zero times instead of being rejected or counting down.

### Control flow (S)

- `break` and `continue` in loops; `while_`; `switch`.
- Descending and unsigned loop ranges.

### Types and operations (M)

- Flat (generic) pointers; pointer parameters to other address spaces where the ABI allows them; i128.
- Indexing a vector with a runtime index.
- Integer `mulhi`; saturating conversions; conversions with an explicit rounding mode.
- A complete operation × type matrix: every arithmetic, comparison, bit and conversion operation on every
  type it applies to, with a compile test for each cell.

### Math functions (M)

- LLVM's `tan`, `tanh`, `atan`, `asin`, `acos`, `sinh`, `cosh` and `atan2` have no lowering on these
  targets. f64 `sin` and `pow` abort LLVM.
- `llvm.sin.f32` maps to the hardware instruction without range reduction, so it is accurate only near
  zero.
- **Design first:** whether accurate math comes from an existing device math library or from the standard
  library.

### Atomics and the memory model (M)

- Missing atomic operations: `uinc_wrap`, `udec_wrap`, `fminimum`, `fmaximum`. No i8 or i16 atomics;
  compare-and-swap only for i32 and i64.
- Missing scopes: `singlethread` and the "one address space" variants. `jitkc.fence` cannot be limited to an
  address space.
- Some atomics become compare-and-swap loops on some targets (f16 and bf16 atomics, and f32 min and max on
  gfx942 global memory) with no warning. The compiler should report this.
- Every wait counter on every target.

### Memory access (M)

- Byte loads and stores through buffer resources.
- Addressing dynamic LDS.
- **Design first:** named cache policies beyond nontemporal, volatile and last-use; buffer fat pointers.

### Intrinsic calls (S)

- Struct results with mixed field types.
- Metadata operands.
- Immediate operands typed from the intrinsic's signature.

## 2. Hardware facts

Code: `src/core/intrinsics.cpp`, `src/desc/descriptor.cpp` (target table).

### A generated intrinsic table (M)

The table admits 211 of the 629 LLVM AMDGPU compute intrinsics that compile on at least one supported
target. Per target, coverage runs from 32% (gfx1250) to 43% (gfx942).

- **Why a table at all:** LLVM does not check that a target has an instruction. Of all (intrinsic, target)
  pairs that a target lacks, most abort code generation with "Cannot select" or crash, and only a few
  produce a clean error. The table is what turns those into diagnostics.
- **The work:** generate the table once per toolchain instead of adding rows on demand.
  - Probe every compute intrinsic on every supported processor, out of process, and confirm each result
    with the assembler.
  - Group processors only where their results agree.
  - Keep a small hand-written file for overload choices and immediate operands, and for the few rules
    about operand values (which hardware-register fields `s.setreg` may write, which byte sizes LDS DMA
    accepts).
  - Check the generated table into the repository, and regenerate it whenever the toolchain or the target
    list changes.
- **Verify:** the probe matrix, the assembler, and the existing intrinsic matrix test. No existing kernel
  changes.

### The target table as the single source of hardware facts (S)

- Add gfx10-3-generic.
- Accept the `:xnack` and `:sramecc` target-ID suffixes on gfx1250.
- Check the gfx1250 buffer-resource flags word on hardware.
- Add the facts kernels and the standard library need, such as VGPR and SGPR budgets (including the 1.5×
  VGPR allocation that only some gfx11 processors have), LDS banks and the fp8 format. Expose them to
  descriptors and to kernel code.
- **Verify:** compare the table with LLVM's processor feature definitions for each toolchain.

## 3. Standard library

Code: `std/`. Read the [standard library design](std-library-design.md) first. A change to a module's
contract is a discussion, not a pull request.

### Correctness fixes (S)

- `std.target` has no facts for gfx906, gfx908 and gfx9-4-generic, so every module that uses it fails there.
- `std.reduce.block` with i32 fails on every wave32 target.
- `std.mma`'s dot-product fallback fails for f32 and bf16.
- `std.mma` on gfx1250 declines with a stale message saying intrinsic rows are missing; they exist.

### Breadth across targets and data types (M to L)

- **Matrix atoms.** `std.mma` covers only part of each target's matrix instructions:

  | Target | Covered |
  |---|---|
  | gfx11 | 3 of 8 |
  | gfx12 | 2 of 22 |
  | gfx90a | 6 of 27 |
  | gfx942 | 6 of 46 |
  | gfx950 | 10 of 66 |
  | gfx1250 | 0 of 43 |

  It has no int8, f64 or xf32 atoms. The goal is one atom for every matrix instruction the intrinsic table
  admits.
- **Data width.** `std.reduce`, `std.scan` and `std.shuffle` handle 32-bit values only; they need 16-bit
  and 64-bit values.
- **Math types.** `std.math` is f32 only; it needs f16, bf16 and f64.
- **gfx1250.** Copy and data-movement blocks for its tensor data mover and asynchronous copies.
- **Verify:** a compile matrix of module × target × data type in the test suite, plus self-tests on
  hardware for each family. Both wave sizes.

### Reuse and layering (M)

- Several ported kernel groups share code through a group-level `lib/` directory. That is a second
  standard library with no contract. Move what is general into `std/` under its rules, and make the rest
  private to one kernel.
- Each kernel moves only when its code objects stay identical. `kb/tools/jitkc_reuse.py` measures the
  result: kernels using std, private modules, duplicated lines.
- Make the five layers (atoms to blocks) explicit in every module, and remove upward dependencies.

### Low-precision formats (L, design first)

fp8, bf8, fp6, fp4 and the MX block-scaled formats. This decision gates 106 conversion intrinsics, 49
sparse matrix intrinsics, and the fp8 and MX matrix atoms. See
[open decisions](open-decisions.md#low-precision-formats).

## 4. Descriptor and C API

Code: `src/desc`, `src/api.cpp`, `include/jitkc/jitkc.h`. See
[consumers and the descriptor](consumers-and-descriptor.md).

- **Strict descriptors (S).** Unknown keys are ignored today, so a misspelling such as `"cluster"` passes
  silently. Reject unknown keys.
- **Check agrees with compile (S).** `check` accepts a 2048-thread workgroup that compiling then rejects.
- **Expressions (S).** Add bitwise and shift operators to the expression language.
- **Launch features (M).** Cluster launch on gfx1250, workspace size, and preconditions such as an output
  that must be zeroed first.
- **Arguments (S).** Setters for vector-typed by-value parameters.
- **Metadata (S).** Occupancy, per-parameter attributes (no-alias, read-only, alignment) and cluster
  dimensions.
- **The next descriptor format (design first):** see
  [open decisions](open-decisions.md#descriptor-v1).

## 5. Kernels

Code: `kernels/` (native kernels by family), `ported/` (kernels brought in from other projects).

- **Separate the kernels from the compiler (M). Done.** `kernels/` and `ported/` are kernel trees, laid out by
  operation family and by origin, each built through the jitkc CMake package; the compiler and standard
  library have test kernels of their own ([design §3](../design.md#3-separate-parts-and-kernels-outside-them),
  [kernel directory convention](open-decisions.md#kernel-directory-convention)).
- **Move `kernels/` out (M).** The native kernel tree builds on its own against an installed jitkc; move it
  to the libraries that ship its kernels, and the compiler to its own place in rocm-libraries.
- **Empty `ported/` (L).** Move each port to its family under `kernels/`, with clean tests and an independent
  reference, or remove it.
- **New kernel families** from the [requirements](requirements.md): GEMM variants, convolution directions
  and layouts, attention, normalization and pointwise, then the low-precision and mixture-of-experts
  families.
- **Consolidation.** Fewer knobs per kernel: test whether each knob earns its place, make proven choices
  the default, and derive shape-dependent values in the consumer's planner instead of exposing them.
- **Kernel pairs.** Kernels that run as a main pass plus a merge or reduce pass are two separate kernels,
  each with its own descriptor and code object. The consumer launches them in order.

## 6. Tests and tools

Code: `tests/`, `tools/`, `kb/tools/`, and each kernel tree's `tests/` and `tools/`.

The [testing strategy](testing-strategy.md) describes the target structure (compiler, standard library,
kernels, integrations), the smoke, wide and full tiers, and the full list of testing work. The largest
items:

- Tier labels and a smoke tier that runs in two minutes (S).
- Compiler unit tests, and a GPU conformance suite for every operation, type and target (M).
- A generic kernel test runner that reads each kernel's reference and problem sets from its own
  directory (M).
- Independent references for every ported kernel family (L).
- hipDNN's test bundles inside this project's tiers, and a standing GPU lane per hardware family (M).
- jitkc's tests running in CI at all (today they are turned off there), with a canary lane for the
  next compiler, and the gate rules in [keeping CI green](testing-strategy.md#keeping-ci-green) (M).

Smaller items:

- **Pick the shipping kernel set (M, decide first).** The ported kernels are here to show that jitkc can
  match existing implementations; they are not all meant to ship. Choose which kernels move into the
  shipping set. Those get clean, always-on tests and references; the rest stay as demonstrations, with
  whatever tests they have, until they are promoted or removed.
- **Enforce the boundary rules (S). Done.** `tools/check_boundaries.py` (the no-GPU test `jitkc_check_boundaries`)
  fails on any violation of the [boundary rules](../design.md#3-separate-parts-and-kernels-outside-them), with no
  allowance for existing ones.
- **Keep the compiler's tests independent of the kernel tree (S). Done.** The compiler and standard-library suites
  (determinism, the standard-library check, the worker suite, diagnostics, robustness, `jitkc-tools run`) use the test
  kernels in `tests/kernels/` and pass with `kernels/` and `ported/` absent. A CI lane that builds jitkc
  without the kernel trees would keep it that way (S).
- **Scope whole-tree test entries (S).** The budget and determinism entries of a kernel tree turn red for one
  kernel's failure and slow down as the tree grows. Split them per kernel family.
- Replace the one remaining central test list (the FlyDSL comparison operations in `ported/CMakeLists.txt`) with
  per-test registration, like the other kernel tests (S).

## 7. Knowledge base

Code: `kb/`.

- **Kernel learnings live with the kernels.** Findings about a kernel family, an algorithm or a kernel
  go in `NOTES.md` at that level of the kernel tree, not in shared knowledge-base files. See the
  [kernel directory convention](open-decisions.md#kernel-directory-convention). The knowledge base keeps
  the language, the standard library, hardware facts and practices that apply to every kernel.
- Keep the reference complete as the compiler grows. `ninja jitkc_check_kb` already fails when a `jitkc`
  function is undocumented.

## 8. Integrations

- **hipDNN.** Generated hipDNN descriptor files with applicability in hipDNN's expression form, one generic
  engine adapter instead of per-engine C++, and prebuilt catalogs delivered through hipDNN's packaging. See
  the roadmap's [hipDNN boundary phase](status-and-roadmap.md#4-hipdnn-boundary).
- **Windows.** Build and run the test suite on Windows, including the worker's Job Object supervision.
- **Python and tensor libraries.** See [Python interface](python-interface.md) and [hipTensor](hiptensor.md).

## Picking something up

- Small items (S) are good first tasks: each is local to one area, and the verification is a focused test.
- Medium and large items need a short plan first. Post it before writing code, especially if it touches a
  standard-library contract or the descriptor format.
- Items marked **design first** start with a written proposal in [open decisions](open-decisions.md).
