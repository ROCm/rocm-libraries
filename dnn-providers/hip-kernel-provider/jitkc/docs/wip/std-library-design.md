> **Interim document — work in progress.** This describes current plans and open questions. It will be revised or replaced as decisions are made.

# Standard library design

The standard library (`std/`, also called jitkc-std) is the set of reusable building blocks that kernels
are built from. This page describes its purpose, structure and rules, the compiler features it still
needs, and its plan. The per-module reference is generated into
[`kb/language/modules.md`](../../kb/language/modules.md).

## Purpose

- **Reuse.** Reductions, random numbers, conversions, buffer handling, matrix-multiply atoms, tile
  copies and epilogues are written once and shared. A bug fixed in the library is fixed in every
  kernel.
- **Building blocks for fused kernels.** A new fused kernel should be a short composition of library
  blocks, with fusion hooks exposed automatically. For example, the test kernel `rows_quant` (residual
  add, RMSNorm and int8 quantization) is built only from library pieces.
- **Hardware details in one place.** Raw intrinsics and per-architecture facts live in the library's
  lowest layer, not in kernels.
- **Changing the library means updating kernels, not the compiler.** The library is ordinary kernel
  source; the compiler has no knowledge of it ([design §3](../design.md#3-separate-parts-and-kernels-outside-them)).

## Where code belongs

| Put it in… | When |
|---|---|
| the compiler | The intermediate representation cannot express it, it affects semantics or safety, it must be allowed per target, or it reaches LLVM attributes. Examples: atomics, LDS allocation, types, loop-carried values. |
| the descriptor or the fusion emitter | It is an interface fact, or pointwise work requested at run time |
| the standard library | The same device code appears in two or more kernels, or will in two or more families; its contract does not depend on the kernel; its variants can be named and measured |
| the kernel | Algorithm-specific tiling and index maps; one-off techniques |
| the knowledge base | Why and when: decision rules, measured trade-offs, per-architecture facts |

The library never gets compiler privileges: it uses only the public `jitkc.*` builder, so a kernel can carry
a private copy of any module and get the same bytes.

## Layers and modules

The library has 35 modules; 34 sit in five layers (`std.hook` has none). Each module carries a usage example, its semantics, its targets
with their verification status, and a "do not use when" line.

| Layer | Role | Modules |
|---|---|---|
| L0 target atoms | Per-architecture facts and single instructions behind stable contracts | `std.target`, `std.types`, `std.version`, `std.mma`, `std.wmma`, `std.mfma`, `std.shuffle`, `std.buffer`, `std.convert`, `std.math` |
| L1 data movement | Views, index arithmetic, LDS layouts, tile copies, workgroup-to-tile mapping | `std.view`, `std.index`, `std.lds`, `std.copy`, `std.grid` |
| L2 compute | Register-resident values and the operations on them | `std.frag`, `std.reduce`, `std.scan`, `std.welford`, `std.xwg`, `std.softmax`, `std.rng`, `std.quant`, `std.mask` |
| L3 pipelines and schedules | Ordering and interleaving of stages across a loop | `std.pipeline`, `std.sched`, `std.tiles` |
| L4 blocks | Complete pieces of a kernel that own a loop or an LDS phase | `std.block.gemm`, `std.block.igemm`, `std.block.attn`, `std.block.rows`, `std.block.quant`, `std.block.moe`, `std.epilogue` |

**What each layer must not do:**

- Only L0 branches on the target. Higher layers ask L0.
- L0 to L2 emit no barriers, except inside a call that asks for a workgroup strategy.
- L3 owns the order of stages; blocks do not reorder each other.
- L4 blocks never allocate LDS at an arbitrary point, and never fix a knob value. Knobs flow in from the
  kernel as options.

**Naming:** short, flat module names; constructors are nouns, methods are verbs; options go in one table;
option values name the mechanism (for example `"bpermute"`), never the project a technique came from.

## The block and hook model

- **Values are plain compile-time jkl values over device values.** Views carry a pointer, extents,
  strides and bounds. Fragments carry a matrix atom, a role and a layout. Kernels pass these between
  blocks directly, in registers, with no memory round trip unless a conversion needs one.
- **Layouts are values, not inferred.** Every layout change is a named call (for example
  `frag.convert`). A mismatch is a compile-time error naming both sides, never a silent LDS round trip.
- **Compile-time quantities stay compile-time.** Offsets and shapes known at compile time remain jkl
  numbers, so they fold into instruction immediates.
- **The kernel owns LDS and phase boundaries.** A block that needs LDS reports its needs (`lds_need`), the
  kernel builds an arena at top level, and passes regions in. Each module documents its barrier contract:
  the state on entry and on exit.
- **Blocks are split by stage** (`issue`, `commit`, `compute`) so a pipeline can interleave stages of
  different blocks.
- **Every block that produces or loads an element value calls a fusion hook,** passing full coordinates
  and a `valid` predicate. The kernel author only declares the hook in the descriptor. A kernel built from
  blocks is therefore fusable with no fusion-specific code (see [fusion design](fusion-design.md)).
- **Terminal reductions without compiler privileges (planned).** An epilogue hook will return the values a
  fusion request wants reduced, and the block that owns the layout will reduce them with `std.reduce` and
  `std.xwg`. The fusion emitter stays independent of the library.

## Versioning

- **One version for the whole library,** in `std/VERSION` (currently 1.1.0), mirrored by `std.version`.
  Each module has its own API level, `M.VERSION`. `std/CHANGELOG.md` records one line per API change.
- **Compatibility rule:** a minor version may add functions or options, and may change a default only if
  every kernel that uses the library stays byte-identical. Any change to output bits is a major version.
  Deprecations live for one major version.
- **Pinning:** a descriptor's `"std": "1"` field pins the major version declaratively, and a kernel can also
  call `jitkc.import("std.version").pin(1)`; both fail at compile time on another major version.
- **Packaging:** the library is compiled into `libjitkc`, so no source path is needed at run time. The
  content key includes the library version and each imported module's token stream (comments and layout do
  not re-key); artifact metadata lists each module with its digest. `jitkc hipdnn` writes digest-checked
  module bundles beside its descriptor files.

## Zero cost and byte identity

**The rule:** an unused module, option or block emits nothing, and using a block produces the same code
object as the equivalent hand-written code.

- jkl runs at compile time, so a library call disappears: it emits exactly the operations hand-written
  code would. The only way a library call can change the binary is the order or shape of what it emits.
  That makes cost testable by comparing bytes.
- **Every refactor that moves kernel code into the library is checked for byte identity** over the
  kernels' knob spaces, on representative RDNA and CDNA targets:
  - tier 1 compares the intermediate representation produced by the front end alone, which is fast
    enough to cover very large knob spaces (identical intermediate representation implies identical
    code objects);
  - tier 2 compiles the variants whose intermediate representation differs and compares code objects.
- **A difference is fixed in the library, not accepted.** Where existing kernels made different measured
  choices (for example, reduction order or exchange mechanism), the library exposes each as a named
  option with a documented default, rather than one hidden "best" form.
- **Changes that would alter binaries are listed and deferred,** not applied as part of a reuse step.
- `tests/std/check_std.py` (ctest `jitkc_check_std`, `nogpu`) runs the library's CPU gate: a compile matrix over
  all targets against the recorded declines (`tests/std/support.json`), negative tests, and the drift check of
  the knowledge-base index. Module self-tests run on hardware at both wave sizes.

## Compiler features std depends on

| Feature | Needed by | Status |
|---|---|---|
| Explicit loop-carried values | pipelines, persistent loops, online softmax; deterministic register allocation | available |
| Multi-index addressing | views, LDS layouts | available |
| Ordered atomics, compare-and-swap, fences, ordered loads and stores | cross-workgroup reductions, split-K and stream-K, mixture-of-experts scatter | available |
| LDS barrier that leaves memory loads in flight; portable waits | asynchronous copy pipelines, schedules | available |
| Stable LDS symbol names, independent of where allocation happens | every block that takes or allocates scratch | available |
| Library version pin, key and metadata; embedded library | versioning, packaging | available |
| Hook introspection and reduction contributions from epilogues | fail-closed hook names, fused reductions | introspection available; contributions need fusion graphs |
| Schedule regions and priority control | `std.sched`, pipeline interleaving, matrix-core performance | available |
| Device functions (non-inlined) | large blocks, kernels near the operation cap | available |
| Uniformity hint | device-side problem tables, grouped GEMM | available |
| Capability query | choosing a path during the transition | available |
| Front-end-only compile mode in `jitkc` | the byte-identity harness | available |
| Values returned from device `if` blocks | composed control flow | available |
| Inline assembly with several outputs | matrix-core clusters with accumulators in AGPRs | available |
| Low-precision types and scaled conversions | `std.convert`, `std.quant`, MX blocks | deferred ([open](open-decisions.md#low-precision-formats)) |

## Plan

The library build-out so far covered five phases: consolidating duplicated helpers; data movement and
layouts; compute primitives; pipelines and schedules; and blocks. Kernels that are hand-scheduled keep their
own loops on the lower layers; the L4 blocks have reference kernels of their own in `tests/kernels/` (for
example `gemm_blocks` and `rows_bwd`).

The next steps move more duplicated kernel code into the library, cheapest and widest first. Each step
adds library options or modules first, then migrates kernels, under the byte-identity gate above:

1. **Synchronization and buffers:** a synchronization module (drains, LDS-only waits, split barriers), and
   options for buffer access, scheduling priority and index arithmetic.
2. **Compute options:** index division forms, reduction peers and argmax/argmin, Welford merge trees, scan
   forms, quantization and math forms.
3. **Memory:** the LDS arena (byte pools, liveness packing, typed views, more swizzles), copy options, a
   tensor-DMA module, and grid mapping options.
4. **Matrix atoms and epilogues:** atom coverage for every type and shape the targets offer, and epilogue
   options (walk order, atomic stores, staged stores).
5. **Pipelines and blocks:** schedule patterns in schedule regions, pipelines on loop-carried values, and
   GEMM, implicit-GEMM and Winograd blocks with named pipeline variants.
6. **Compiler features now available:** replace the remaining workarounds with them: `if` blocks that return
   values instead of variables, and inline assembly with several outputs.

Low-precision support is designed into the library later, with the type system. Modules written now keep
data-type handling table-driven so those types can be added without restructuring.

## Reuse tracking

`kb/tools/jitkc_reuse.py` reports, per kernel set: kernels and kernel code lines; private-module lines;
which library modules are used and how often; private-module call sites; raw intrinsic calls; duplicated
code lines (six-line windows that occur in more than one kernel file); and each module's fan-in.
`--record FILE` appends one JSON line per run, so reuse can be tracked over time. Each reuse step records
a line after it lands.

The aim is single copies, not fewer lines: byte identity pins each kernel's operation order, so migrating
existing kernels removes duplicated helpers rather than restructuring them. The larger size savings come
from new kernels written on the library from the start.
