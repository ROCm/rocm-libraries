# jitKC design

jitKC (JIT Kernel Compiler) is an internal name; code uses `jitkc`.

This document records the decisions that define how jitKC works, and why they were made. Each one
ends with the rule it implies for anyone changing the code. If a change would break one of these rules,
change this document first, with the reasoning, rather than eroding the rule quietly.

## At a glance

- **A compiler, and only a compiler** ([§1](#1-a-compiler-and-only-a-compiler)): one kernel in, one code
  object and its launch metadata out.
- **No Python at the core** ([§12](#12-no-python-in-the-compile-path)): compiling at build time or at run time
  needs only jitKC's own C/C++ libraries and executables.
- **Two entry points of its own** ([§8](#8-entry-points-each-with-a-clear-scope)): the `jitkc` command line for
  build systems and authors, and the C API (`libjitkc`) for libraries that compile on demand. hipDNN
  builds on both.
- **One source of truth per kernel** ([§2](#2-the-descriptor-is-the-single-source-of-truth)): the descriptor.
- **LLVM through its C API only** ([§4](#4-code-generation-through-the-llvm-c-api)), in a supervised worker
  process for every compile ([§5](#5-compiles-run-in-a-separate-worker-process)).
- **Three separate parts** ([§3](#3-separate-parts-and-kernels-outside-them)): compiler, standard library
  ([§13](#13-the-standard-library-is-layered-and-reuse-is-measured)) and knowledge base
  ([§14](#14-the-knowledge-base-drives-the-optimization-loop)). Kernels are built with them, outside them.

## 1. A compiler, and only a compiler

jitKC turns a kernel description into a code object and launch metadata. It does not select kernels
for a problem, rank or tune them, keep a persistent cache, or run sequences of kernels.

*Why:* those decisions depend on the consumer. hipDNN has a graph API, engine selection, plans, caching and
heuristics. A tensor library or a Python framework has its own. A compiler that tried to own them would
duplicate and conflict with every consumer.

Choosing knob values for a problem is one of those decisions. The C API compiles the knob values it is given,
and can say whether they satisfy the kernel's constraints and whether a problem applies, but it cannot say
which values are best. Instance selection (in hipDNN, through its heuristic models) and engine selection,
when several engines can run the same problem, belong to the consumer. The launch helpers launch exactly
the artifact they are given; they do not choose one. If a consumer outside hipDNN needs instance selection,
the answer is a separate selection library on top of jitKC, not a feature inside it.

**Rule:** new features belong in jitKC only if they concern a single compiled kernel.

## 2. The descriptor is the single source of truth

A kernel's parameters, knobs and their domains, constraints, applicability, launch geometry and fusion hooks
are declared once, in its descriptor. So are how each pointer parameter addresses its tensor (`tensor`: extents
and strides), the values several expressions share (`let`), and the operation the kernel computes, with each
parameter bound to the operation's roles (`op`). The kernel source uses those names and never restates them.
Every other artifact, such as hipDNN descriptor files or catalogs, is generated from the descriptor.

An operation (RMSNorm, a 2-D convolution, a GEMM) is defined once for all the kernels that
compute it, in the operation library (`ops/`): its roles, its tensors' logical axes, its references and tolerance
classes, and its smoke problems. A kernel states only how its own arguments follow from a problem of that
operation.

*Why:* any description kept in two places drifts. Generated artifacts stay correct by construction.

**Rule:** never add a second place where kernel parameters, knobs or launch formulas are written by hand.

The same principle decides where things live. Everything about a kernel lives in the kernel's directory: its
descriptor, its kernel file, its catalog, and its test policy (its own tolerance rows and resource budgets, in
`<name>.test.json`). Shared files hold only defaults, which rarely change. A kernel's remaining files outside its
directory (its test source and recorded codegen statistics) are one file per kernel, and the build and the
checks find them by name, with no central list. Adding or changing a kernel therefore edits no shared file,
and authors working on different kernels do not collide. Test policy stays out of the descriptor because the
descriptor is part of every artifact key: a tolerance or budget change must not re-key or rebuild a kernel.

## 3. Separate parts, and kernels outside them

jitKC is three separate parts: the compiler, the standard library and the knowledge base, with the
docs, tools and tests that go with them. Kernels are not part of jitKC; they are built with it.

- **The standard library is ordinary kernel source.** The compiler gives it no special treatment and
  never imports it on its own.
- **Changing the standard library means updating kernels, never the compiler.**
- **The knowledge base sits beside the compiler, not inside it.** It is checked against the source, so it
  cannot silently drift.
- **Kernels live outside the compiler.** A kernel tree, in the library that ships its kernels, uses an
  installed jitKC through its command line, C API and CMake package (`find_package(jitkc)`: the
  library, the worker, `jitkc`, the standard library's location, `jitkc_add_aot_catalog`, test registration and
  the kernel-tree tools). Nothing in the compiler, the standard library, the tests or the tools depends on
  where kernels are or how they are laid out.
- **Each part keeps its own tests and knowledge.** The compiler and standard library are tested with
  their own small test kernels. What was learned about particular kernels lives with those kernels, not in
  the knowledge base.

jitKC is a core library: it provides the tools to create kernels and ships no production kernel and no engine.
Production kernels live with the library that ships them (in this repository, the hip kernel provider's
engines), each landing on its own. jitKC holds only its own test and example kernels:

```text
src/ include/ std/ kb/ cmake/ tools/   jitkc: compiler, standard library, knowledge base, tools
tests/                                  compiler and standard-library tests, with their test kernels (tests/kernels/),
                                        and tests/kernel_tree/, the kernel tree example
examples/                               example kernels and C API programs
```

`tests/kernel_tree/` is the smallest kernel tree: its own CMake project on the package interface alone, built from
the test kernels. It proves the contract every kernel tree builds on; the jitKC build adds it with the tests, and it
also builds on its own against an installed jitKC.

*Why:* each part changes at a different pace and is owned by different people. Keeping them apart lets the
library grow, and new kernels appear, without compiler releases.

**Rule:** do not give the compiler knowledge of specific standard-library modules or kernels.

**Boundary rules.** Each part depends only downward. `tools/check_boundaries.py` checks the rules on every build
(the `jitkc_check_boundaries` test), with no allowance for violations:

| Boundary | Rule |
|---|---|
| jitKC and kernel trees | jitKC holds no kernel tree (no top-level `kernels/` or `ported/`). Kernel trees live with the libraries that ship them and depend on jitKC through its package; nothing in jitKC (`src/`, `include/`, `std/`, `cmake/`, `tests/`, `examples/`, `tools/`) refers to one. |
| Test and example kernels | jitKC keeps its own small kernels: test kernels beside the tests that use them (`tests/kernels/` and the suites' own directories), and example kernels under `examples/` for documentation and tutorials. Tests may use test kernels and check that every example builds and runs; nothing else depends on the examples. |
| Standard library and kernels | Standard-library modules import only standard-library modules. Standard-library tests use their own test kernels. No descriptor's `module_paths` leave jitKC. |
| Kernel families | In a kernel tree, a kernel under `<family>/` imports only the standard library and its own family's shared code. There is no code shared across families outside the standard library. |
| Tools | Developer tools may read any part; nothing in the compile path imports a developer tool. Tools a kernel tree uses take the tree as an argument. |
| Tests | Each test lives with the part it tests: the compiler's under `tests/`, a kernel's in its family's `tests/` in its kernel tree. |

*Why:* layers that reach across each other make every change risk breaking someone else's work, and the cost grows
as the project grows, even where it does not show up as a test failure. Checking the rules mechanically keeps them
from eroding one exception at a time.

### Kernel directory convention

Nothing in the compiler, the standard library, the tests or the tools depends on how kernels are laid out.
Kernel trees are expected to follow this convention (the kernel-tree tools assume it):

```text
<tree>/
  conv/              family: NOTES.md, tests/, tools/
    implicit_gemm/   algorithm: one directory per kernel, or per group of kernels that share code
    depthwise/
    ...
  attention/  gemm/  norm/  pointwise/  reduce/
```

- **Targets are data, not directories.** The descriptor says which targets a kernel supports. Where code
  really differs by hardware, the split is by instruction family (`wmma`, `mfma`), as a kernel or a knob
  inside the algorithm directory, never a per-GPU tree.
- **Origin is metadata, not a directory.** A kernel ported from another project records its origin in its
  descriptor or README, and lives with its family.
- **Shared code goes to the standard library or stays inside one family.** There are no cross-family `lib/`
  directories.
- **Knowledge lives with the family.** Each family keeps one `NOTES.md` covering every algorithm in it, so a
  technique found in one algorithm can inform the others. A finding moves out of the family only when it
  applies more widely. The knowledge base keeps what applies to every kernel: the language, the standard
  library, hardware facts and general practices.
- **References are copies.** Families that hipDNN covers start from copies of hipDNN's CPU and GPU
  references. Each copy records the hipDNN commit it came from. jitKC takes no dependency on hipDNN, not even
  for tests, because hipDNN builds on jitKC.

## 4. Code generation through the LLVM C API

The compiler builds LLVM IR through the LLVM C API, optimizes it with one O3 pipeline (as hipcc does),
and emits a relocatable object, all through the C API. The final link, from the relocatable object to the executable code object, runs through the
code-object manager (comgr), with its link action and nothing else. Both libraries come from the ROCm
installation, and both are linked dynamically: LLVM's shared library (`libLLVM.so` on Linux, `LLVM-C.dll` on
Windows) and comgr's. The compiler does not generate textual LLVM IR.

*Why:*

- **The C API is LLVM's stable public interface.** Textual IR changes between LLVM versions; IR built
  through the API does not suffer that drift.
- **A ROCm component links LLVM dynamically.** The C API is in the SDK's LLVM shared library: `libLLVM.so` on
  Linux, `LLVM-C.dll` (the C API alone, from TheRock 10.x) on Windows, linked into jitKC's two executables, never
  into `jitkc.dll`. The LLD linker exists only as static libraries, which would bring all of LLVM into the compiler
  statically. comgr already ships the linker as a shared library.
- **Every option and pass is explicit.** The compiler builds its own pass pipelines. comgr does only the
  link: no compilation, no device libraries, no options.
- **The environment cannot change the result.** comgr reads environment variables that turn on a disk
  cache, keep temporary files, add log lines, or redirect its logs. The worker's environment, built by the
  library that starts it, carries no `AMD_COMGR_*` variable from the application and sets
  `AMD_COMGR_CACHE=0`, so the link has no cache and writes nothing outside its own temporary directory.
- **The cache key can identify the exact toolchain:** the LLVM and comgr versions and the build identity
  of each loaded library ([§9](#9-deterministic-compiles)).

LLVM's command-line options are global to a process, and the C API can set them but cannot reset them. A
kernel that sets an LLVM option (`jitkc.llvm_option`) therefore ends its worker: the worker replies, exits,
and the next compile starts in a fresh worker ([§5](#5-compiles-run-in-a-separate-worker-process)). No
compile sees options another compile set.

**Rule:** use only the LLVM C API, and comgr only for the final link. No LLVM C++ API, no LLD library.
Kernels must not inject textual IR.

### IR defaults follow clang's HIP compile

Kernels ported from HIP were compiled by clang, whose defaults put facts into the IR that change the ISA. jitKC
gives every op the same facts by default, each with a scoped opt-out, so a port compiles the way its original
did. A change to a default changes most code objects and every content key.

| Since | Default | As clang | Opt-out | Reference |
|---|---|---|---|---|
| 2026-12-04 | `contract` on float ops: a multiply feeding an add may fuse into an FMA | `-ffp-contract=fast-honor-pragmas` | `jitkc.fast_math("nocontract", fn)` | `kb/language/reference.md`, `jitkc.fast_math` |
| 2026-12-04 | `nsw` on i32 / i64 add, sub, mul, negation and a `for_` step (not on `<<`, not on i8 / i16): a signed overflow is poison, so constant and uniform terms leave sign-extended indices (immediate offsets, `ds_read2` / `ds_write2` pairs) | signed `int` / `long` arithmetic | `jitkc.ir_flags("wrap", fn)` (`"nuw"` for unsigned sums) | `kb/language/reference.md`, `jitkc.ir_flags`; `kb/language/pitfalls.md` row 39 |

Ports of originals compiled without these facts build in the opt-out scopes to keep the original's ISA (an
MLIR-based DSL's arith ops carry neither).

Facts that clang takes from what the source says, rather than from a language default, are opt-in in jitKC too,
stated where they hold:
- `inbounds` on address arithmetic (`jitkc.ir_flags("inbounds", fn)`). Clang puts it on every subscript, but jkl
  code may form a pointer outside its object before a mask or a select guards the access, and that would be poison.
  On LLVM 24 it has not changed the ISA of any probe or conv kernel measured: global offset folding needs `nsw`, LDS
  offset folding needs neither, and buffer accesses have no GEP.
- A loop's unroll request (`jitkc.for_`'s `{unroll = n | 1 | "full"}`, clang's `#pragma unroll n` / `nounroll` /
  `unroll`), as `llvm.loop` metadata on the back edge.

## 5. Compiles run in a separate worker process

Every compile, from the library or from the command-line compiler `jitkc`, runs in `jitkc-worker`, a
supervised process with a time limit, a memory limit and a cap of 262,144 BIR operations per kernel. The
worker talks to its host over a private channel rather than its standard streams, receives a reduced
environment, and loads its code generator libraries from fixed locations, never from the host's search path.
`libjitkc` contains no code generator and links no LLVM. If a worker cannot start, compiles fail with
a clear diagnostic; there is no in-process fallback. One compile path means one set of limits, and the same
answer from a compile on demand (JIT) and an ahead-of-time (AOT) build.

*Why:* the code generator can abort or crash on unexpected input, and that must never take down the
application that asked for a kernel. The process boundary is the containment: an LLVM fatal error makes the
worker reply with a diagnostic and exit, and a crash or a fatal error inside the linker ends the worker; the
library reports the failure and starts a fresh worker for the next compile. A worker also exits after any
compile that set LLVM options, which outlive the compile in the process. A separate process keeps
jitKC's LLVM away from any other LLVM loaded in the same application, and lets compiles run in
parallel.

Memory is capped on both sides of the boundary: the worker's (4 GiB; address space on Linux, private commit on
Windows), and the `jitkc` command's own (16 GiB; it parses descriptors, enumerates knob spaces, writes catalogs and runs the front end for `jitkc bir`).
At a cap the run ends with a diagnostic that names the phase that was growing (front end, BIR, LLVM optimization,
code generation, link, enumerate, ...), the sizes reached and the request (descriptor, target, knobs). A library
host is not capped by jitKC; it runs no compiler work itself. A cap hit is a defect to root-cause, never a limit to
raise ([memory policy](../kb/policy/memory.md)).

**Rule:** library code must not link the compiler core or LLVM. Code that needs the code generator goes in
the worker. A memory cap hit gets a root cause and a fix (or a precise budget with its own diagnostic), not a
larger cap.

## 6. No disk cache in the library

The C API keeps an in-process cache of compiled artifacts, keyed by content. It does not write to disk.
It exposes the content key and lets you serialize and reload artifacts, so a consumer can build its own
persistent cache.

*Why:* persistent caching is a system concern: where caches live, how they are shared, invalidated and
cleaned. Each consumer answers those questions differently.

**Rule:** the library never writes files on its own.

## 7. The C API works on single kernels

The C API covers what a consumer needs for one kernel:

- loading a kernel, checking knob values, and checking whether a problem applies;
- compiling;
- loading and saving artifacts;
- launching on the caller's stream (`jitkcLaunch`), with modules loaded once per device and loadable ahead
  of time for HIP graph capture; the HIP runtime is loaded on first launch, never linked, so compiling needs
  no GPU runtime;
- launch helpers for callers that launch with their own HIP calls: kernel-argument offsets and packing, and
  evaluation of the launch grid, workgroup size and dynamic LDS.

Planned additions for single kernels: reporting the workspace size a kernel needs, and preconditions such as
an output that must be zeroed before launch.

It has no concept of a sequence of kernels. When an operation needs several kernels, the consumer chains
the launches, allocates any shared workspace, and keeps their knobs consistent.

Every artifact holds exactly one kernel, and so does every code object `jitkc` writes. A consumer that needs
several launches ships one code object per kernel; for hipDNN, a kernel descriptor (UKD) names them in a
`sources` map keyed by launch name.

*Why:* a sequence is a recipe that belongs to the consumer, for example a hipDNN engine definition. Putting
it in the C API would bring scheduling and memory policy into the compiler.

**Rule:** each descriptor and kernel source defines exactly one kernel, and each artifact holds exactly one.

## 8. Entry points, each with a clear scope

| Entry point | Provides | Built on |
|---|---|---|
| `jitkc` | Compile to files; hipDNN descriptor files for compile-on-demand use, or prebuilt (`--aot`) | the C API and the worker |
| C API | Compile on demand and launch single kernels | the worker |
| hipDNN | Graph matching, engine selection, plans, caching, heuristics around jitKC kernels | the C API |

**Rule:** a capability goes into the lowest entry point where it applies to every consumer, and no lower.

## 9. Deterministic compiles

The same inputs produce the same code object on any machine with the same compiler build. The content key
covers the inputs that affect the output: the descriptor, the kernel source, every imported module, the
knob values, the target, the fusion request, the compiler's build identity (the last commit that touched the
jitKC sources, marked when they were modified), the LLVM and comgr versions with the build identity of each loaded
library, the shape of the optimization pipeline and the link options. Nothing a compile leaves in its worker
reaches the next compile: LLVM options end the worker ([§4](#4-code-generation-through-the-llvm-c-api)), and comgr
runs with a pinned environment and no cache.

A code object names no path of the machine that built it, so its bytes do not depend on where the SDK, the
sources or the build tree live. The link passes `-fno-rtlib-add-rpath` (`src/codegen/toolchain.h`): without it
the LLVM 24 link driver records its runtime-library directories, under the SDK's install path, as a
`DT_RUNPATH`, which a GPU code object has no use for (it loads no shared libraries). Line tables, when
requested, use relative file names under the compilation directory `.`. `tests/reproducible` checks every
kind of object jitKC writes (a compile, line tables, `jitkc hipdnn --aot`) for absolute paths.

*Why:* reproducible builds, safe caching by consumers, and comparing code objects byte for byte as a test.

**Rule:** anything that can change the output must be part of the content key, and nothing about the build
machine may reach the output.

## 10. Fusion is available to every consumer

Kernels declare fusion hooks: points where a chain of pointwise operations can be applied to inputs or
outputs. Any consumer can send a fusion request, and the compiler fills the hooks.

- **Fusion is generated, not hand-written:** no kernel is written per fusion.
- **Prologues stay zero-safe** at padding and tile edges.
- **Compute precision is kept.**

*Why:* fusion is valuable to every user of a kernel, not just to one framework. Discovering *where* to fuse,
for example by partitioning a graph, is a consumer concern; *how* to fuse is the compiler's.

**Rule:** the fusion request format must not depend on any one consumer's graph representation.

## 11. Built for agent-driven development

Kernels are expected to be written, ported and optimized mostly by automated agents, and read by people for
review and debugging.

- **Machine-readable output:** every `jitkc` command answers in JSON, and diagnostics name the failing stage and
  carry source locations.
- **Fast checks:** knob values and applicability can be checked without compiling.
- **The knowledge base is the agents' entry point,** and its accuracy is checked automatically.

**Rule:** a feature isn't finished until the knowledge base describes it and its checks pass.

## 12. No Python in the compile path

Compiling, at build time or at run time, needs only jitKC's own libraries and executables. Python may
sit on top as a convenience interface, but nothing in the compile path requires it.

*Why:* jitKC must work inside build systems and production runtimes where Python is not available.

The developer tools beside the compiler, such as `tools/jitkc-tools run` and the knowledge-base tools, are written in
Python. They call `jitkc` or the C API; nothing in `jitkc`, `libjitkc` or `jitkc-worker` calls them.

**Rule:** no component of the compile path may depend on Python.

The kernel language follows the same rule. Kernel code is jkl, a source-compatible subset of Lua 5.4
([kb/language/jkl.md](../kb/language/jkl.md)), and jitKC's own interpreter (`src/jkl`) runs it, so the compile path
carries no third-party language runtime. jkl leaves out what a compile-time generator does not need (code loading,
coroutines, I/O, string patterns) and is deterministic where Lua is not (`pairs` order, `table.sort` pivots).

## 13. The standard library is layered, and reuse is measured

The standard library (`std/`) holds the building blocks that kernels share. It is organized in five layers,
and each layer may use only the layers below it:

| Layer | Holds | Examples |
|---|---|---|
| L0 target atoms | per-architecture facts and single instructions behind stable contracts | `std.target`, `std.wmma`, `std.mfma`, `std.buffer`, `std.shuffle` |
| L1 data movement | views, index arithmetic, LDS layouts, tile copies, workgroup-to-tile mapping | `std.view`, `std.lds`, `std.copy`, `std.grid` |
| L2 compute | register-resident values and the operations on them | `std.reduce`, `std.welford`, `std.softmax`, `std.rng`, `std.quant` |
| L3 pipelines and schedules | ordering and interleaving of stages across a loop | `std.pipeline`, `std.sched`, `std.tiles` |
| L4 blocks | complete pieces of a kernel that own a loop or an LDS phase | `std.block.gemm`, `std.block.attn`, `std.block.rows`, `std.epilogue` |

- **Only L0 branches on the target.** Higher layers ask L0, so a new target is mostly an L0 change.
- **Library code costs nothing it does not emit.** Library calls run at compile time, so a block produces the
  same operations as the equivalent hand-written code. Moving kernel code into the library is checked by
  comparing code objects byte for byte; where kernels made different measured choices, the library offers
  each as a named option rather than picking one silently.
- **Blocks call fusion hooks.** Every block that loads or produces an element value calls a hook, so a kernel
  assembled from blocks is fusable without fusion-specific code.
- **Reuse is measured, not assumed.** `kb/tools/jitkc_reuse.py` reports, per kernel set, kernel and private-module
  lines, which library modules are used and how often, raw intrinsic calls and duplicated code, and can
  append each report to a history file.
- **The library is versioned as a whole** (`std/VERSION`). Every imported module's token stream (its text without comments and
  layout) is part of the content key, and artifact metadata lists each module with its digest.

*Why:* duplicated device code is duplicated bugs and duplicated tuning. A layered library confines hardware
details to one layer, lets a new fused kernel be a short composition of blocks, and makes a fix in one place
reach every kernel. Because the library is ordinary kernel source ([§3](#3-separate-parts-and-kernels-outside-them)), it can
grow at its own pace.

**Rule:** changing the standard library means updating kernels, never the compiler. The library is versioned
by its API and semantic contract, not by code-object bytes: a major version removes or changes an API or its
documented semantics or numerics; a minor version adds API or fixes behaviour to match the contract; a patch
changes no API. A change to a kernel's code object is not by itself a version event: content keys hash the
library version and every imported module, so caches and AOT objects see it, and an engine bumps
`hipdnn.revision` when its kernels change.

## 14. The knowledge base drives the optimization loop

Kernels are written and optimized mostly by automated agents in repeated cycles: measure, form one
hypothesis, change, check, measure again. The knowledge base (`kb/`) is what those cycles run on. It holds:

- **routing:** `kb/AGENTS.md` sends each task (write, port, optimize, inspect, fuse) to the pages and tools it
  needs, in order;
- **language and API references:** the descriptor, the kernel file, the `jitkc` builder, the C API, fusion and the
  standard-library index;
- **playbooks:** the optimization loop itself, and family playbooks for GEMM, attention, convolution and
  row-wise kernels;
- **GPU facts:** per-target pages, each fact labelled verified, sourced or unverified, with the probes that
  verify them;
- **policy:** what each kind of test proves, the test defaults (tolerances, resource budgets), and how kernel
  families keep their notes (findings, technique catalogues and decision journals, which live beside the kernels).

The tools that close the loop sit beside it:

| Step of a cycle | Tool |
|---|---|
| Run, check and time one variant, with no test harness | `tools/jitkc-tools run` |
| See what the compiler built | `jitkc compile --emit bir,llvm,isa`, `kb/tools/isa_stats.py` (also `--diff`) |
| Record a measurement with its method and verdict | `kb/tools/perf_record.py` |
| Keep stated resource properties, and show what a change did to generated code | `tools/golden.py`: hand-written budgets fail (a default plus each kernel's own), and so does a compile that fails without declining; changes in resources and instruction counts are reported, never failed |
| Predict LDS bank conflicts before measuring | `kb/tools/jitkc_lds.py` |
| Keep the knowledge base true to the code | `kb/tools/check_kb.py`, `check_reference.py`, `std_index.py` (the `kb` test label) |

*Why:* an agent is only as good as the facts it starts from. A reference that drifts from the code, or a
hardware fact nobody verified, sends every cycle in the wrong direction. Putting process, facts and checks in
one place, and testing that place against the source, keeps the cycles short and their results
trustworthy.

**Rule:** every fact in the knowledge base has one home and a label for its evidence, and a drift check fails
when the code and the knowledge base disagree.

## Open decisions

These questions are still open; [open decisions](wip/open-decisions.md) has the options:

- **Low-precision formats** (fp8, fp6, fp4, MX scaling, int4): how they enter the type system and the
  standard library.
- **The next version of the descriptor format:**
  - inheritance between descriptors;
  - sections for specific consumers;
  - workspace;
  - an optional single-file form that combines descriptor and source.

## Future work

These are designs for jitKC beyond its first use in hipDNN. The [plan](wip/plan.md) orders them in its
longer-term phases, each with a gate.

- **Descriptor v1.** A consumer-neutral core with namespaced consumer sections (`consumers.hipdnn` and others),
  plus workspace and preconditions, the catalog's preference order, inheritance (`extends`) and per-hook fusion
  capabilities. A converter would migrate every v0 descriptor with identical code objects.
- **Workspace size in the C API.** Each kernel reports the workspace it needs and its preconditions, such as an
  output that must be zeroed before launch. Allocation stays with the consumer.
- **Variant enumeration in the C API.** Consumers list a kernel's valid knob vectors without running
  `jitkc enumerate`.
- **Fusion admission check in the C API.** A consumer checks a fusion request against a kernel's hooks without
  compiling.
- **Fail-closed applicability.** Applicability returns pass, fail or cannot evaluate, instead of skipping an
  expression that names a parameter the caller did not supply.
- **Fusion request v1.** Pointwise graphs with fan-out, fan-in, side outputs, per-node compute types and
  terminal reductions, in a format independent of any consumer's graph.
- **Generated declarative matching in hipDNN.** `jitkc hipdnn` publishes applicability in hipDNN's expression
  form, plus the binding of graph tensors to parameters, so one generic adapter replaces the per-engine packs.
  Kernel chains become engine recipes in the descriptor's hipDNN section.
- **Other consumers of the C API.** Tensor libraries such as hipTensor call the C API directly and keep their own
  selection and caches. They need tensor strides in the descriptor, workspace reporting, and a rule that C is not
  read when β is 0.
- **A Python package.** Bindings over the C API that call kernels on framework tensors and generate framework
  operators from descriptors. Python stays outside the compile path ([§12](#12-no-python-in-the-compile-path)).
- **Low-precision types.** fp8 (OCP and FNUZ), fp6, fp4, MX scales and int4 as storage types in the compiler,
  with defined conversions on every target. Scaling, packing and matrix atoms would live in the standard library.
- **Profiling.** A per-platform profiling runbook, then a thin `jitkc-tools profile` that records counters,
  derived ratios and power for one variant.
- **Windows validation.** The full build and test suite, the compile worker and the hipDNN integration
  validated on native Windows.
