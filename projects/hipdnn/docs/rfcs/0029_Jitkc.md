# RFC 0029: jitKC, hipDNN's JIT kernel compiler

- Contributors: Brad Pepers, Daryl Hawkins
- **Owners**: the jitKC maintainers (HKP)
- **Status**: In progress
- **Status notes**: jitKC is built on `users/brpepers/jitkc` behind `HIPKERNELPROVIDER_ENABLE_JITKC` (default OFF; ON
  only in the hipDNN superbuild CI). The branch holds the core, the HKP adapter with generic engine registration, and
  a test-only engine, and this RFC with its decision registry; the test tiers are not yet built. Until jitKC merges to `develop`,
  the status, every "Built" entry and every "Not yet built." refer to `users/brpepers/jitkc`.
- **Last verified**: 2026-12-19 against `users/brpepers/jitkc` (85769548360)
- **Follows**: [RFC 0017](./0017_UniversalKernelDescriptor.md) §9.3 (JIT follow-up)

**Paths.** `jitkc/...` means `dnn-providers/hip-kernel-provider/jitkc/...`, and `<hkp>/...` means
`dnn-providers/hip-kernel-provider/...`. "design" is `jitkc/docs/design.md`, "plan" is `jitkc/docs/wip/plan.md`,
"status" is `jitkc/docs/wip/status.md`, and "testing strategy" is `jitkc/docs/wip/testing-strategy.md`. Statements
marked **[inference]** are reasoning from the cited sources, not recorded facts.

**Terms.**

| Term | Meaning |
|---|---|
| JIT / AOT | Just-in-time (compile when a plan is built) / ahead-of-time (compile at build time) |
| HKP | hip-kernel-provider, the hipDNN provider plugin that holds jitKC |
| core | everything under `jitkc/`; the HKP adapter is separate (§3.1) |
| TheRock | ROCm's build and CI system, which builds HKP for release |
| superbuild | the rocm-libraries build of hipDNN with its providers, and its CI workflow |
| jkl | jitKC's kernel language, a Lua 5.4 source-compatible subset run by a restricted in-tree interpreter |
| BIR | jitKC's internal IR between jkl and LLVM IR |
| comgr | AMD's code object manager library; jitKC uses only its link action |
| worker | `jitkc-worker`, the supervised process every compile runs in |
| content key | a hash of every input that affects a compile's output (N1) |
| fusion hook | a point a descriptor declares, such as an output's epilogue, where fusion inserts a pointwise chain |
| std | `jitkc/std`, the standard library of kernel building blocks written in jkl |
| direction module | a std module that shows a possible design (`std.block.attn`, `std.softmax`, `std.mask`); no engine may depend on it yet |
| KB | `jitkc/kb`, the knowledge base for kernel authors: language reference, GPU facts, policies, playbooks |
| knob | a tuning parameter declared in a descriptor; one choice of every knob is a knob vector |
| UKD, UED, UMD, UHD, KMD, UDD, KDP | hipDNN descriptor formats: Universal Kernel, Engine, Match and Heuristic Descriptors (RFCs 0017-0020), Kernel Metadata Descriptor, Universal Dispatch Descriptor, Kernel Descriptor Pack |
| DVC / kpack | the store for checked-in prebuilt kernel objects / HKP's per-arch archive of code objects, built with the package |
| lane | an integration test run pinned to one engine and one GPU architecture |
| `nogpu` | the CTest label of tests that need no GPU |
| F*n*, N*n*, D*n* | functional and non-functional requirements (§4), decisions (§6) |

## Table of Contents

1. [Summary](#1-summary)
2. [Motivation](#2-motivation)
3. [Layering](#3-layering)
4. [Requirements](#4-requirements)
5. [Testing strategy](#5-testing-strategy)
6. [Critical decisions](#6-critical-decisions)
7. [Roadmap](#7-roadmap)
8. [Relationship to other RFCs](#8-relationship-to-other-rfcs)
9. [Risks](#9-risks)
10. [Open questions](#10-open-questions)

## 1. Summary

jitKC (JIT Kernel Compiler) is a GPU kernel compiler for AMD GPUs. It lives in HKP, and hipDNN is its only consumer
today. Its public surfaces carry no hipDNN dependency, and the core is separable (N10). jitKC is an internal name
and may change if the compiler is productized.

| | |
|---|---|
| Inputs | a descriptor (`.jitkcd.json`), a kernel source (`.jitkc`, in jkl), knob values, a target, an optional fusion request |
| Output | one code object and its launch metadata: symbol, argument layout, workgroup size, grid formulas, resources, content key |
| Modes | JIT: the C API compiles at plan build. AOT: the `jitkc` CLI runs the same compile at build time. With the same toolchain both give the same bytes (§4.5). |
| Pipeline | jkl → BIR → LLVM IR (through the LLVM C API) → object → comgr link, all in a supervised `jitkc-worker`; `libjitkc` links no LLVM |

**What lands.** The core, `jitkc/`: compiler, C API, CLI, worker, std, KB, tools, docs, and tests with their own
test kernels. Separately, the HKP adapter (§3.1) runs jitKC kernels as hipDNN engines, and a test-only engine,
`test:rownorm`, proves it. `jitkc/ops` holds operation contracts (signatures such as `conv3d_fwd`), not kernels;
`jitkc/examples` holds demos. Engines land in their own PRs (D5).

**Example** (`jitkc/examples/vector_add`, descriptor abridged):

```json
{"schema": "jitkc.descriptor/v0", "name": "vector_add", "kernel": "vector_add.jitkc",
 "params": [{"name": "a", "type": "ptr<${dtype},global>", "readonly": true}, "... b, c ...",
            {"name": "n", "type": "i32", "facts": ["n >= 1"]}],
 "knobs": [{"name": "dtype", "type": "enum", "values": ["f16", "bf16", "f32"], "default": "f32"},
           {"name": "block", "type": "int", "values": [64, 128, 256, 512], "default": 256}],
 "constraints": ["block % target.wave_size == 0"],
 "launch": {"workgroup": ["block"], "grid": ["ceil_div(n, block)"]},
 "fusion": {"epilogues": [{"name": "c", "param": "c", "coords": ["i"], "compute": "f32"}]}}
```

```lua
kernel: vector_add
language: jkl
code:
  local i = jitkc.global_id(0)
  jitkc.if_(i:lt(n), function()
    c[i] = jitkc.epilogue("c", a[i] + b[i], {i = i}, i:lt(n))
  end)
```

A UKD selecting one knob vector:
`"kernel_source": {"kind": "jitkc", "descriptor": "vector_add.jitkcd.json", "knobs": {"dtype": "f16", "block": 128}}`.

## 2. Motivation

[RFC 0017](./0017_UniversalKernelDescriptor.md) ships AOT kernels through the descriptor-driven ingestor and defers
JIT to a follow-up (§9.3). What jitKC gives hipDNN (plan, "Goal"):

| Need | What jitKC provides |
|---|---|
| Nothing checked into DVC | AOT objects built from source at build time and packed in kpack |
| Fused graphs and knob vectors hipDNN chooses outside the prebuilt set | JIT at plan build, from the same source; hipDNN chooses the vector (§3.4) |
| No hand-written hipDNN descriptors | `jitkc hipdnn` generates the UED, KMD, UMD, UHD, UDD and KDP from one descriptor |
| A compiler safe to run inside a hipDNN process | worker containment, no Python, deterministic output, Linux and Windows (§4) |

Kernels are expected to be written mostly by agents (design §11), so formats are machine-readable and checks fast.

**Alternatives.**

| Alternative | Why not hipDNN's JIT compiler |
|---|---|
| HIP C++ (hipcc, or hipRTC at run time) | Compiling a kernel from HIP C++ takes 1 s or more, too slow for JIT at plan build (N11). |
| rocKE | HKP's Python-based kernel authoring stack; its engines run kernels built ahead of time. Python rules it out of hipDNN's JIT path (N3). Also rejected: a C++ reimplementation of rocKE's builders kept in step with the Python ones, and recording rocKE's output offline to replay at run time. |
| FlyDSL | Python based and not part of TheRock, so its kernels are compiled ahead of time and checked in as DVC objects; no JIT. |
| Triton | Python based (N3), and its kernels do not perform best on AMD GPUs. In hipDNN's FlyDSL attention work, the FlyDSL kernels match or beat AOTriton's attention kernels in the large majority of cases, even though AOTriton ships thousands of tuned instances. |
| Loom (`loomc`, ROCm/hrx-system) | Evaluated in the initial analysis that led to jitKC. It is not yet as mature as hipDNN needs, and it is not part of ROCm or its main builds: using it would add an external build-time dependency, and part of it would ship for runtime JIT. That is a large cost for a component hipDNN does not drive or own. |

### 2.1 Non-goals

jitKC is a compiler and only a compiler (F8, D50). It does not:

- select, rank or tune kernels or knob vectors (hipDNN does, §3.4);
- keep a disk cache (only an in-process, content-keyed cache; design §6);
- allocate workspace;
- chain kernels (kernel sequences are consumer recipes, UKD `sources`);
- ship production kernels in the core (D5).

## 3. Layering

Each layer depends only downward; `jitkc_check_boundaries`, a `nogpu` ctest, enforces this on every test run
(design §3).

| Layer | Code | Role | User-facing surface |
|---|---|---|---|
| jkl | `jitkc/src/jkl` | Restricted interpreter with deterministic budgets; no I/O, code loading or coroutines | the kernel language |
| Front end, BIR, codegen | `jitkc/src/{desc,front,ir,core,codegen}` | Resolves descriptor and knobs; runs jkl; builds and verifies BIR; fills fusion hooks; lowers through the LLVM C API; links through comgr; computes the content key | `.jitkcd.json`, `.jitkc`, the `jitkc.*` builder API, `--emit bir,llvm,isa` (never changes the object) |
| C API | `jitkc/include/jitkc/jitkc.h` | Load, check, compile, key, artifact load, launch; in-process caches; never writes files | `libjitkc` |
| CLI | `jitkc/tools/jitkc.cpp` | The same path, through the worker | `jitkc compile, check, enumerate, schema, key, bir, hipdnn` |
| Compile worker | `jitkc/src/worker` | A pool (default 2) of supervised processes, no in-process fallback; a worker is replaced after a crash, a hang, a cap hit, or a compile that set an LLVM option | failure classes, `JITKC_WORKER_*` settings |
| std library | `jitkc/std` | jkl in five layers (L0 target atoms to L4 blocks); only L0 branches on the target | `jitkc.import("std.<m>")` |
| Knowledge base | `jitkc/kb` | Language, std index, GPU facts with evidence labels, policy, playbooks; checked against the source | pages for authors and agents, routed by `jitkc/kb/AGENTS.md` |

Developer tools (`jitkc-tools`, `golden.py`, KB tools) are Python and never in the compile path.

### 3.1 The HKP adapter

The adapter (`<hkp>/src/engines/kernel_ingestor_engine/JitkcKernelCode.cpp`, `<hkp>/cmake/HkpJitkcAot.cmake`) is
HKP code, outside the core, built only with the flag ON (`jitkc/docs/hipdnn-integration.md`).

- **Knob vector.** The first present of: the prebuilt `jitkc_artifact`, the source's `knobs`, or the UKD metadata
  without the `jitkc_*` fields.
- **UKD kinds.** Prebuilt knob vectors ship as `hsaco` UKDs, which the packer moves into the per-arch kpack; the
  adapter runs one after checking its symbol, target and argument layout. Every other vector ships as a `jitkc` UKD
  and compiles at plan build. A prebuilt UKD also carries `jitkc_artifact` and `jitkc_descriptor`, so a fused graph
  can JIT-compile the same vector.
- **Compile failure at plan build** (policy, D49). A failed compile is accepted as a failure: the adapter logs a
  warning naming the kernel, target and diagnostic, declines the UKD with `NOT_APPLICABLE` so hipDNN moves to the
  next candidate, and remembers the failure for the process, so later matches decline that key without compiling.
  A missing worker is remembered per worker path and declines every UKD that needs a compile at matching time. A
  malformed descriptor or kernel file is `INVALID_VALUE`. `HIPKERNELPROVIDER_JITKC_REQUIRE_JIT=1` (set on jitKC
  lanes) turns a missing worker into a failure. Not yet built: a retry for failures that may reflect a transient
  environment problem (low memory or disk, a worker killed by the OS, a deadline hit under load).
- **Rules for engines.** Each pack states order rules (`EngineOrderRule`) that rank it after every shipped engine
  it overlaps; these are a fallback when no heuristic model ranks it (§3.4), changed only with measurements in the
  engine's PR. Each engine writes its graph matching in its own C++ pack until generated matching exists (plan,
  "Longer term" phase 4).

**Generic engine registration** (`<hkp>/docs/jitkc-engines.md`, also the engine PR checklist). Each engine has its
own directory under `<hkp>/src/engines/jitkc/` (created with the first engine) with one `hkp_engine.cmake`, found by
a glob, so a new engine edits no shared file. The file calls `hkp_jitkc_pack(PACK SOURCES [INCLUDE_DIRECTORIES])`
for its host code and, per engine:

```cmake
hkp_jitkc_engine(NAME <name> DESCRIPTOR <path> AOT_SELECT <none|defaults|all>
                 [ARTIFACT_FIELDS <ON|OFF>] ARCHS <ALL|<arch>...>
                 [BUNDLES <bundle>... CATEGORIES <yaml>]
                 [LANE_TOML <file>] [LANE_ENVIRONMENT <VAR=value>...])
```

- `NAME`: unique; the descriptor's `hipdnn.engine` must be `jitkc:<NAME>` (`test:<NAME>` for a test-only engine).
- `AOT_SELECT`: prebuild nothing, the vectors with default tuning knobs, or every shipped vector.
- `ARTIFACT_FIELDS` (default ON): prebuilt UKDs carry `jitkc_artifact` and `jitkc_descriptor`.
- `ARCHS`: the engine's architectures, intersected with the build's targets and jitKC's target table.
- `BUNDLES`, `CATEGORIES`, `LANE_TOML`, `LANE_ENVIRONMENT`: the engine's integration lanes; without bundles, no lane.

A test-only engine lives under `<hkp>/src/tests/engines/jitkc/test/`, is read only with tests enabled, and is never
installed.

### 3.2 Placement

The core is built with HKP (`add_subdirectory(jitkc)`) but builds standalone and installs a CMake package (N10).
Its tests pass with no kernel tree present; `jitkc/tests/kernel_tree` is the example of an external kernel tree.
Engines live in HKP's engine tree, each with its kernels, references, tolerances, registration, matching and support
claims (D5).

### 3.3 Changes outside the flag

These change in every build, whatever `HIPKERNELPROVIDER_ENABLE_JITKC` says (D41):

| Area | Change |
|---|---|
| Plugin SDK `Descriptors.hpp` | `KernelSourceKind::JITKC` and `toString` → `"jitkc"`; a tenth `KernelSource` field, `knobs` (`std::map<std::string, MetadataValue>`), in `operator==` and the field-count `static_assert` |
| Plugin SDK `DescriptorLoader.hpp` | parses kind `jitkc` with `descriptor` and optional `knobs`; refuses `knobs` on any other kind; refuses `jitkc` entries in multi-launch `sources` (the adapter serves single launches only) |
| Plugin SDK `KernelIngestorStateManager.hpp` | `JITKC` counts as adaptable |
| Plugin SDK `MakeEngine.hpp` | selector code 4 for `JITKC`; `describeKnobs` adds a source's `knobs` to the selector identity (no key when empty, so existing revisions do not move) |
| HKP `KpackKernelLoader`, `KpackModuleCache` | `load` refactored through a shared helper; new `loadWithCodeObject` / `getOrLoadWithCodeObject` return the verified bytes with the module, under the same cache key |
| HKP `IngestorKernelCode.hpp` | the kpack path check moves into `resolveInsideDescriptorTree`, shared with the adapter; a name starting with two dots (`..cache`) now stays inside the tree |
| HKP `IngestorPacks`, `ApplicabilityManager` | `ENGINE_ORDER_RULES` is read through `engineOrderRules()`; jitKC packs and rules are appended only under `HIPDNN_ENGINE_JITKC` |
| HKP packaging (`descriptor-packaging`) | `jitkc` is a known UKD kind; with the flag OFF it is a disabled kind, so no `jitkc` UKD is packed |
| HKP CMake and tests | the two options; lane registration that is empty with no engine; `TestKernelIngestorEngine` saving census extended under `HIPDNN_ENGINE_JITKC` |
| Integration test harness | an unresolved ranked-engine query is `ERRORED`, not a decline |
| CI | superbuild builds jitKC ON in its own step; TheRock gains an opt-in `enable_jitkc` dispatch input (D23) |

**SDK version.** RFC 0005 §4.2 requires a minor bump for an API addition, with an "Introduced in" note on each new
symbol. The branch bumps `plugin_sdk/version.json` to 1.3.0 with those notes on `JITKC` and `knobs`.

A flag-OFF HKP keeps `jitkc` UKDs from an external descriptor tree, since the SDK calls them adaptable; plan build
then fails with "no kernel source adapter" (`INVALID_VALUE`) **[inference]**. Shipped trees hold none.

### 3.4 Kernel knob selection

- jitKC does no selection, ranking or tuning (F8).
- hipDNN selects: UHD heuristic models ([RFC 0019](./0019_UniversalHeuristicDescriptor.md)) pick the engine and
  knob vector, and hipDNN autotuning ([RFC 0013](./0013_Autotune.md)) can measure candidates. The models are built
  with hipDNN's UHD pipeline, which has an MCP interface for driving it.
- jitKC compiles whatever vector is chosen, prebuilt or not, if it passes the descriptor's domains and constraints.
- **Direction, not built:** lower this selection into a layer between hipDNN and jitKC, so jitKC users who do not
  want all of hipDNN still get knob selection. It has no owner yet (§9).

### 3.5 Running in applications

| Topic | Behaviour |
|---|---|
| Workers per process | One pool per process and worker configuration, shared by every jitKC context; default 2 (`JITKC_WORKER_POOL`), started on first need (§3.6). |
| Multi-process jobs | Each rank has its own pool and in-process artifact cache; nothing is shared, so N ranks run up to 2N workers and compile the same kernels N times. |
| No process spawning | If no worker starts, JIT is unavailable: the adapter declines every UKD that needs a compile at matching time, and prebuilt kpack objects still run; fused variants decline (§3.6). |
| Cold start | The first match of a UKD that needs a compile starts a worker; each new content key then pays one compile. No budget or published numbers yet (Q7). |
| Disk cache | None (§2.1); every process recompiles. Not yet built: persistent caching will use the shared caching design being proposed in a separate RFC by another team; jitKC adopts it when it lands rather than building its own (D58). |
| Seeing declines | hipDNN logging: a warning per declined compile (kernel, target, diagnostic) and an info line per JIT compile with its time. No counters reach the user; the C API's worker statistics (`jitkcContextWorkerStatsJson`) are not surfaced (Q9). |
| Turning jitKC off at run time | `HIPDNN_DISABLE_ENGINES` (RFC 0020 §12), the switch every hipDNN engine already has, disables jitKC engines by UED name, id or UUID before registration; no jitKC-specific switch exists, and HKP's other engine families have none either. Not yet built: a pattern entry (for example `jitkc:*`) so one entry disables every jitKC engine; it belongs in the plugin SDK, for every provider. |
| Graph capture | Not supported yet: no jitKC engine declares `SUPPORTS_GRAPH_CAPTURE`. Launches go on the caller's stream (F5), but each plan loads and unloads its own module, which can disturb a capture in progress on another stream. Not yet built: a shared, plan-independent module load so jitKC engines can declare capture support. |

### 3.6 The compile worker: costs, limits and bypass

**Why it exists** (design §4, §5; D7):
- Crash containment: a compiler fault ends the worker, never the host.
- LLVM option isolation: LLVM options are process-global, so a compile that sets one (`jitkc.llvm_option`)
  retires its worker and the next compile starts fresh.
- Environment reduction: the worker gets an allow-listed environment and `AMD_COMGR_CACHE=0`.
- Caps: a 120 s deadline per request and a 4 GiB memory cap per worker.

**Limits** (`jitkc/src/worker/client.h`, `process.cpp`):

| Limit | Effect | Mitigation today |
|---|---|---|
| Needs process spawning (`posix_spawn`, never `fork`; `CreateProcessW`) | Containers, seccomp profiles, sandboxed or embedded hosts and some MPI launchers may block it | JIT declines; AOT objects and other engines serve |
| Cold start per process | First compile in each process pays a worker start (limit 20 s spawn to hello) | AOT objects need no worker |
| Pool size, default 2 | Multiplied per rank in multi-process jobs | `JITKC_WORKER_POOL` |
| Memory, 4 GiB per worker | Address space on Linux, commit on Windows; a hit fails that compile | Treated as a defect to root-cause (N7) |
| Deadline, 120 s | A hung or slow compile fails and is remembered (D49) | Typical compiles take tens of ms (N11) |
| Worker must be found | After `JITKC_WORKER_PATH`, searched beside the plugin library, then beside the executable, then the install directory; `JITKC_WORKER_PATH` is ignored under secure execution | HKP installs `jitkc-worker` beside the plugin |
| Windows Job Object | Each worker runs in a Job Object (memory limit, kill-on-close); hosts that restrict job creation or nesting can block it [inference] | JIT declines; AOT objects serve |
| No persistent cache | Each process repays its compiles | AOT objects; saved plans once §3.7 is built; the shared caching RFC (D58) when it lands |

**Bypass. Not yet built.** Options:

| Option | Trade-off |
|---|---|
| (a) Opt-in in-process compile mode, set by an API option or environment setting | Works where spawning is blocked. Gives up crash containment and LLVM option isolation, and links LLVM into the host. Never a fallback: D7 stays, since a fallback would switch modes silently. |
| (b) AOT-only deployment | No worker, no compile cost; only prebuilt vectors, no fusion or other vectors |
| (c) Ship saved plans | No worker at run time; needs §3.7, and plans are per target and toolchain |
| (d) A long-lived compile service per node | Shares compiles and caches across ranks; adds a daemon to deploy, secure and own |

Recommendation: (b) and (c) cover most restricted environments now. (a) is the candidate future effort; its risk
is a compiler crash or leaked LLVM option inside the application (Q10).

### 3.7 Plan serialization (RFC 0009)

**Built.** Plans that use a jitKC engine are not saved. The engine does not advertise
`SUPPORTS_EXECUTION_PLAN_SERIALIZATION`: `isSerializableSourceKind` accepts only `KPACK`, and the jitKC dispatch
handlers keep the SDK default `supportsSaving() == false`. A save attempt is refused cleanly as `INCOMPATIBLE`
(`NOT_APPLICABLE`), naming its reason: the `jitkc` source kind, or a handler that saves nothing. Missing: a
JIT kernel keeps no bytes (`readCodeObject()` throws), and the codec's `SourceKind` has no `JITKC` value.

**Not yet built.** The design:

- Compiles happen at plan build, so a built plan already holds the code object. The adapter keeps the
  `jitkcArtifact` and saves its code object and metadata (symbol, target, argument layout, content key) as a
  `jitkc` source-kind entry. Saving needs no GPU and no recompile.
- A jitKC instance without an object yet (lazy compilation, a cache miss) is compiled at save time. That compile is
  host-only (worker, no GPU). HKP owns serialization; jitKC supplies only compile and artifact save and load
  through its C API.
- On load, `jitkcArtifactLoad` validates bytes and metadata, then the code object is loaded. No worker or JIT is
  needed, so a saved plan runs where JIT is unavailable. A target mismatch is refused as `INCOMPATIBLE`, as for
  kpack.
- Format: a `JITKC` value appended to the codec's `SourceKind` enum, which RFC 0009 §Versioning allows in a new
  minor version of the ingestor plan format, plus a note in RFC 0009 "Supported Engines".

The C API already has `jitkcArtifactCodeObject`, `jitkcArtifactMetadataJson` and `jitkcArtifactLoad`; there is no
single `jitkcArtifactSerialize` call.

### 3.8 Trust model

jitKC compiles code that the GPU runs, so a kernel source is code, not data. Inputs fall into three classes:

| Input | Where it comes from | Trust | Handling |
|---|---|---|---|
| Descriptors, kernel sources (`.jitkc`), std modules, `jitkc/ops` | The install tree, written by engine authors and reviewed with their engine | Trusted code, like a shipped code object. `jitkc.asm` and `jitkc.intrinsic` are allowed. | Validated for well-formedness and limits (N2, §4.4); never treated as hostile |
| Runtime descriptor trees (`HIPDNN_DESCRIPTOR_RUNTIME_DIR`, RFC 0017) | A directory the deployment points at | Same trust as installing a plugin: whoever can write there can run code on the GPU | Read through `getSecureEnv`, so ignored under secure execution; protected by file permissions, as plugin directories are |
| Fusion requests, knob vectors, launch arguments, shapes, saved plans and artifacts | The caller, or HKP built from the caller's graph | Untrusted data | Bounded parsers and input limits, deterministic jkl budgets; a malformed input is a diagnostic, never a host crash; a loaded artifact's code-object digest must match its metadata |
| Environment settings (`JITKC_*`) | The process environment | Configuration | Every setting that selects a binary or library, changes generated code or relaxes a limit is read through the secure-environment helper and ignored under secure execution; limit overrides are bounded, and `JITKC_LLVM_ARGS` is part of every content key |

**What N2 covers.** Robustness: a malformed input of any class never crashes, hangs or corrupts the host, and resource
use stays within §4.4. It does not cover confinement: the worker runs with the host's privileges (D8), and a hostile
kernel source is code execution by design, like a hostile plugin.

## 4. Requirements

Sources: `jitkc/docs/wip/requirements.md`, design and status.

### 4.1 Functional

| ID | Requirement | State |
|---|---|---|
| F1 | One descriptor plus one source defines one kernel; one artifact holds one kernel (design §7) | Built |
| F2 | The descriptor is the single source of truth for parameters, knobs, constraints, applicability, launch geometry and fusion hooks; every other artifact is generated from it (design §2) | Built; workspace size not yet built |
| F3 | Knobs and applicability are checked without compiling (`jitkcCheck`, `jitkcKernelCheckArgs`) | Built, fail-open: an applicability expression that names a parameter the caller did not supply is skipped (`jitkc.h`). Not yet built: three-state checking (true / false / unknown) where unknown declines; required before default-on. |
| F4 | JIT (C API) and AOT (CLI) share one compile path and, with the same toolchain, give the same bytes (design §5, §4.5) | Built |
| F5 | Launch helpers: argument packing (each integer must fit its declared type), grid and LDS evaluation, launch on the caller's stream, HIP graph capture. HIP is loaded on first launch, never linked. | Built |
| F6 | Fusion fills declared hooks with pointwise chains, the same for every consumer (design §10) | Built (`jitkc.fusion/v0`); graph fusion is future work |
| F7 | Targets: every target in jitKC's target table (`jitkc/README.md`), including gfx11-generic and gfx12-generic for RDNA and per-chip CDNA targets. A descriptor can restrict its targets; any other target is declined with a diagnostic, never miscompiled. Each engine chooses the targets it ships. | Built; some targets are compile-only |
| F8 | The non-goals of §2.1 belong to the consumer (design §1, §6) | Built |
| F9 | `jitkc hipdnn` writes hipDNN descriptors and AOT catalogs. On a kernel change the author bumps `hipdnn.revision` in the descriptor; `jitkc hipdnn` copies it into the UED, whose engine id stays the same. | Built |

### 4.2 Non-functional

| ID | Requirement | How it is met |
|---|---|---|
| N1 | **Determinism**: identical inputs and toolchain give identical bytes | The content key covers the descriptor, the source, every imported module, the knobs, the target, the fusion request, the build id (the last commit that touched the jitKC sources), the LLVM and comgr identities, and the pipeline and link options. No build-machine path is embedded in a code object (design §9). |
| N2 | **Robustness**: no input, trusted or not, crashes, hangs or corrupts the host; every failure is a diagnostic; containment, not confinement (§3.8) | Worker isolation; bounded parsers and input sizes (`jitkc/src/core/input_limits.h`); deterministic jkl budgets; extreme-input holes fixed when cheap |
| N3 | **Python-free compile path** | `libjitkc`, `jitkc` and `jitkc-worker` need no Python and start no external compiler process; they use only LLVM's C API and comgr (design §12) |
| N4 | **Environment independence** | Reduced worker environment; `AMD_COMGR_CACHE=0`; a compile that sets an LLVM option retires its worker; `JITKC_WORKER_PATH` and `JITKC_HIP_RUNTIME` are ignored under secure execution |
| N5 | **Public interfaces only, both ways** | Inbound: each dependency only through its public, supported API; for LLVM the C API, never textual IR. Outbound: declared public surfaces, each with a compatibility rule (§4.3); everything else may change. D6. |
| N6 | **Portability**: Linux and Windows, with the same output on both | Platform layer; `jitkc_portable` lint; jitKC's own float formatter; `LLVM-C.dll` and a Job Object on Windows. Windows is built and `nogpu`-tested in the superbuild CI (`jitkc/docs/building.md`). Not yet built: the Linux-Windows byte check (§5). |
| N7 | **Bounded resources**: a cap hit is a defect to root-cause, never fixed by raising the cap | Every compile runs under fixed limits: worker deadline and memory cap, BIR size, jkl step and memory budgets, nesting depths and input sizes (§4.4; `jitkc/kb/policy/memory.md`). |
| N8 | **Optional**: with the flag OFF no jitKC code is built and existing engines behave unchanged | `HIPKERNELPROVIDER_ENABLE_JITKC`, default OFF (D23). With it OFF no jitKC target, test, worker, adapter or `jitkc` UKD is built or packed. The additive SDK kind and the shared HKP refactors are always present (§3.3). Validation: the provider quick tests pass at the tip with the flag OFF. |
| N9 | **Numerics**: the std library and the test kernels meet the tolerance policy (`jitkc/kb/policy/tolerances.md`) on every target. NaN and Inf follow PyTorch. Reduced precision never happens silently. | IR defaults follow clang's HIP compile, each with a scoped opt-out (design §4); fusion keeps each node's compute type. |
| N10 | **Separable**: the core can move out of HKP | Standalone CMake build; installed package `find_package(jitkc)` with `jitkc::jitkc` and `jitkc_add_aot_catalog`; no link or include dependency on HKP or hipDNN. Not yet built: HKP consuming the core only through the package (D43). |
| N11 | **Compile latency**: tens of milliseconds for typical kernels, low hundreds at most; an order of magnitude or more below HIP C++ | `jitkc/docs/wip/requirements.md`: "SHOULD: compile typical convolution, GEMM and pointwise kernels in tens of milliseconds." The team observes jitKC, like rocKE, FlyDSL and Triton, compiling most kernels in tens of milliseconds, some in the low hundreds; HIP C++ takes 1 s or more. Published numbers are open (Q7). |

**Guiding compile times** (one laptop CPU run, WSL2, 2 cores, C API, median of 5 fresh processes; gfx942 and gfx1151
within about 1 ms; order of magnitude only):

| Kernel | Cold (ms) | Warm (ms) |
|---|---|---|
| vadd (test kernel) | 18 | 10 |
| rownorm (test kernel) | 29 | 20 |
| stencil2d with a fused relu | 37 | 30 |
| valu_gemm (test kernel) | 84 | 74 |

Worker startup is about 9 ms. `jitkc compile` end to end in a fresh process, including library load and file write, is
32-103 ms. For contrast, hipcc compiles an fp32 vector add for gfx942 in about 1,070 ms.

### 4.3 Public interfaces

**Inbound.** jitKC uses only the public, supported API of each dependency: LLVM's C API (through the SDK's shared
library), comgr's link action, and HIP's public runtime entry points (design §4).

**Outbound.** Only the surfaces below are public. BIR, the worker protocol, `jitkc/src/api_internal.h` and the
developer tools are internal and may change without notice.

| Surface | Compatibility |
|---|---|
| C API, `jitkc/include/jitkc/jitkc.h` | `JITKC_API_VERSION` / `jitkcApiVersion()`, current version 9, change log in the header; option structs carry `structSize`; exports limited by `jitkc/cmake/jitkc.map`. Not yet built: SOVERSION and ABI policy. |
| CLI, `jitkc/docs/cli.md` | One JSON object per command; exit codes 0, 1, 2 (usage) and 86 (memory cap) |
| jkl and the builder API (`jitkc/kb/language/jkl.md`) | Defined by the reviewed semantics record; the `language:` header is part of the content key |
| std modules | `jitkc/std/VERSION` (MAJOR.MINOR.PATCH, 1.1.0), per-module `M.VERSION`, `jitkc/std/CHANGELOG.md`. A descriptor pins the std major and fails closed against another. Versioning follows the API and semantic contract, not code-object bytes: see std versioning below. |
| Descriptor and fusion formats | Exact schema strings (`jitkc.descriptor/v0`, `jitkc.fusion/v0`); unknown keys are rejected. v1 comes with a v0 converter that keeps code objects identical. Not yet built: the content key hashes the descriptor's raw JSON today, so v1 must hash a canonical form (or the converted v1 form for both) to keep content keys, caches and AOT objects valid across the migration. |
| CMake package | `find_package(jitkc)`, `jitkc_add_aot_catalog` |

**std versioning.**

| Change | Version | Example |
|---|---|---|
| Removes or renames a function, changes a signature, or changes documented semantics or numerics beyond the tolerance policy | Major | A reduction changes its accumulation order contract |
| Adds API, or fixes behaviour to match the documented contract (code objects may change) | Minor | `std.epilogue.store_acc_staged` fixed for wave64 MFMA atoms |
| Documentation, diagnostics or internals with no API change (code objects may change) | Patch | A clearer error message |

Code-object changes are not a versioning event. Content keys hash the std version and the token stream of every
imported module (N1), so caches, AOT objects and engines see the change, and an engine bumps its
`hipdnn.revision` when its kernels change (F9). `CHANGELOG.md` collects entries under "Unreleased", and `VERSION`
moves when they are released.

### 4.4 Limits

| Limit | Value |
|---|---|
| Worker deadline / memory | 120 s / 4 GiB (address space on Linux, commit on Windows) |
| CLI memory | 16 GiB |
| BIR operations per kernel | 262,144 |
| jkl steps / memory | 50 M operations / 256 MiB |
| jkl depth | calls 1,000; syntax and host-call nesting 200; expression evaluation 4,000 |
| Host JSON nesting | 64 levels |
| Launch grid | ≤ 2^32 − 1 work items per axis |

Sources: `jitkc.h`, design §5, `jitkc/kb/language/jkl.md`, `input_limits.h`, status.

### 4.5 Toolchain policy

- "Same bytes" (F4, N1) holds for the same toolchain: the LLVM and comgr identities are in the content key.
- The supported LLVM and comgr are the ROCm release's. Today jitKC builds and runs against LLVM 23 (TheRock 7.13)
  and LLVM 24 (TheRock nightlies); one build uses the LLVM it was built against (`jitkc/docs/building.md`,
  "Supported LLVM versions").
- The C API keeps the build stable, not the generated code. AMDGPU intrinsics, target triples, target-ID features
  and metadata change between LLVM versions; `building.md` lists the LLVM 23→24 adaptations, and
  `jitkc/kb/language/reference.md` (`jitkc.intrinsic`) records which intrinsic changes LLVM upgrades and which
  become verifier diagnostics.
- The jitKC maintainers own LLVM bumps. At each toolchain bump the nightly determinism sweep and the golden checks
  run (D34). Not yet built: the sweep.

## 5. Testing strategy

Details are in the testing strategy, planned to move to `jitkc/docs/testing-strategy.md` (not yet built). Built
today: the core's CTest suites, labelled `nogpu`, `gpu` and `slow`, run by the superbuild CI (`nogpu`, Linux and
Windows) and by hand on GPUs, and the adapter's test-only engine. The tiers, the cross-platform byte check and the
determinism sweep are not yet built.

**Principles**
- Fail loudly: no log-and-pass, no skip-as-pass, no compile failure filed as "unsupported".
- With tests enabled, a missing prerequisite is a configure error.
- Skips are enumerated (family does not apply, platform cannot run it); an unknown target fails.
- Zero tests run, or nothing checked, is a failure.
- Every check names its oracle: independent reference, recorded semantics, property, mutation or pseudo-oracle.
- Python is allowed at test time, never in the compile path.

**Tiers** (not yet built)

| Tier | Where it runs | Owner | Budget |
|---|---|---|---|
| pre-commit hook | pre-commit CI, developer; each check also runs as a ctest in quick | pre-commit job | none |
| quick | developer loop; superbuild; TheRock with jitKC ON | HKP | ~5 min |
| standard | superbuild PR (`nogpu`); TheRock lanes with jitKC ON | HKP; superbuild job | ~30 min |
| comprehensive | superbuild nightly; TheRock nightly with jitKC ON | HKP; superbuild job | 60 min (RFC 0022) |
| full | release only | none | none |
| dev-optional | on demand (torch, emulator, mutation) | none | none |

Budgets are shared across HKP (Q1). TheRock runs the provider's jitKC tests and lanes; jitKC's own tests run only
in the superbuild.

**Oracles by layer**
- **jkl:** the reviewed 225-case semantics record; budget and memory properties; a mutation check.
- **Front end and codegen:** determinism, ISA side path, budgets, no crash; target facts against LLVM; device
  conformance against the CPU.
- **C API:** one mutated descriptor per loader rule; input limits; "compile never loads HIP".
- **CLI:** exit code agrees with the JSON; `enumerate` equals a brute-force walk.
- **Worker:** fault injection; worker output equals in-process output byte for byte.
- **std:** GPU self-tests against independently derived values; a std change leaves other code objects unchanged.
- **HKP adapter:** `test:rownorm` end to end; a missing worker fails. Engines add lanes against a CPU reference,
  pinned by their support claims.
- **KB:** drift checks against the source; content rules.
- **Determinism:** a path-filtered PR check. Not yet built: a perturbed nightly sweep and one at each toolchain
  bump.
- **Cross-platform (N6). Not yet built.** The superbuild CI compiles the test kernels on Linux and Windows and
  compares content keys and bytes.

## 6. Critical decisions

D-IDs live in the decision registry, [`jitkc/docs/decisions.md`](../../../../dnn-providers/hip-kernel-provider/jitkc/docs/decisions.md), with the full list,
rationale, date, status and enforcement; they do not appear in the source. IDs are permanent and never renumbered,
so the IDs below have gaps.

| ID | Decision | Reason |
|---|---|---|
| D5 | The core ships no kernels; each production kernel lands in its own PR | Kernels are owned and reviewed with their engines |
| D6 | Public interfaces only, both ways | Internal interfaces break without notice; declared surfaces let others depend on jitKC |
| D7 | Every compile runs in the worker, with no in-process fallback | A compiler fault never reaches the host; JIT and AOT get the same bytes |
| D8 | The worker is supervised, not a security sandbox | It contains crashes; it does not confine privileges |
| D17 | The jkl semantics record defines jkl; every change is explained in its commit | jkl departs from Lua where Lua is nondeterministic (`pairs` order, string hashing), so Lua cannot be the reference |
| D21 | No ties to FlyDSL | Keeps the landing independent |
| D23 | The flag is OFF in every TheRock build and ON only in the superbuild CI | Strictly opt-in until accepted |
| D24 | Generic engine registration, with no per-op flags | A new engine edits no shared file |
| D30 | Tests fail loudly; missing prerequisites are errors | A green result must mean the checks ran |
| D32 | Test budgets are shared across HKP: comprehensive 60 min, full at release only | HKP is tested as one component |
| D36 | GPU tests run on internal GPUs and opt-in TheRock dispatches until the flag is enabled, then in TheRock CI under HKP's tiers | The superbuild CI has no GPU; dispatches prove the CI path first |
| D40 | The landing gate is test coverage and green runs, with no engine runs | The core ships no engines |
| D41 | The plugin SDK accepts the `jitkc` kind in every build (§3.3) | An additive kind; flag-gating a header-only SDK would split one SDK version into two |
| D43 | The core lives in HKP while it incubates, is separable, and is consumed through its CMake package; where it lives long term is decided later | Any other home now adds effort and wider product oversight during incubation; separability keeps the later move cheap |
| D48 | Knob selection is hipDNN's (UHD, autotuning); jitKC compiles the chosen vector (§3.4) | Selection depends on the consumer's models and measurements |
| D49 | A compile failure at plan build is accepted as a failure: the UKD declines and the failure is remembered for the process (§3.1); a transient-failure retry is future work | A bad candidate must not fail the plan or be recompiled per match |

## 7. Roadmap

**Step 1: initial landing, core only, flag OFF by default** (D40). Gate:

- every layer has the tests §5 assigns to it, each with an oracle;
- the test-signal rules hold, so nothing passes on a failure;
- the superbuild CI jitKC steps are green on PR and nightly;
- GPU runs of the test kernels are green on gfx942, gfx950 and gfx1151 (internal runs, then opt-in TheRock
  dispatches; D36);
- with the flag OFF, the provider quick tests pass at the tip (N8);
- the plugin SDK minor version bump (§3.3);
- `test:rownorm` proves the adapter end to end;
- licence and doc review, a deep review with no open major finding, and one landing PR.

| Later step | Gate |
|---|---|
| 2. Norms PR | Engines registered through `hkp_jitkc_engine`; reference-checked; hipDNN bundles pass |
| 3. Conv PR | Conv bundles pass on gfx942, gfx950 and gfx1151; performance at or above the replaced kernels under hipDNN autotuning; their DVC objects are removed |
| 4. Default on | TheRock multi-arch, Windows and package builds (wheels, tar.gz, deb, rpm) with jitKC ON run a jitKC engine; an installed tree JIT-compiles with no `LD_LIBRARY_PATH` or `LD_PRELOAD`; plans using jitKC engines save and load (§3.7); hermetic SDK dependencies; signed binaries, ASAN and device tests on every multi-arch target; sign-off by the HKP and TheRock owners |

Later phases, each with its own gate, are in the plan under "Longer term".

## 8. Relationship to other RFCs

| RFC | Relationship |
|---|---|
| [0002](./0002_PluginSdkDesign.md) Plugin SDK | jitKC engines are HKP plugin engines; compiles happen at plan build, never in applicability. jitKC adds one source kind and the `KernelSource::knobs` field to the ingestor SDK, in every build (§3.3, D41). |
| [0005](./0005_Versioning.md) Versioning | The SDK addition takes a minor bump of `hipdnn_plugin_sdk` with "Introduced in" notes; not yet built (§3.3). |
| [0009](./0009_CompiledPlanSerialization.md) Plan serialization | Plans using jitKC engines are refused as `INCOMPATIBLE` today; the design saves the compiled object with its metadata under a new minor version of the ingestor plan format (§3.7). |
| [0013](./0013_Autotune.md) Autotune | Can measure jitKC candidates; a declined compile drops the candidate (§3.4). |
| [0015](./0015_EngineSupportClaims.md) Support claims | Each engine adds claims for its lanes; a claimed shape that the engine declines fails the claim test. The core adds none. |
| [0017](./0017_UniversalKernelDescriptor.md) UKD | jitKC is the §9.3 JIT follow-up. It adds the `jitkc` kernel-source kind (single launch; multi-launch `sources` refuse it); prebuilt objects use `hsaco` UKDs (§3.1). Not yet built: the §7 amendment listing the kind. |
| [0019](./0019_UniversalHeuristicDescriptor.md) UHD | Models pick the engine and knob vector (§3.4); §8.1 content revision via F9, so stale models are detected |
| [0020](./0020_UniversalEngineDescriptor.md) UED | Generated by `jitkc hipdnn`. Names are `jitkc:<name>`; ids are stable. |
| [0022](./0022_PerOpTestPlans.md) Per-op test plans | jitKC uses its tier labels and 60-min comprehensive budget; jitKC's full tier runs at release only, not weekly. Engine PRs follow the per-op template. |
| [0028](./0028_LazyEngineLoading.md) Lazy loading | Once UED 1.2 lands, `jitkc hipdnn` emits `operations` tags; compiling only at plan build fits host-only completion [inference]. |

## 9. Risks

- **SDK surface ahead of acceptance.** The `jitkc` kind and `knobs` field enter the public plugin SDK before jitKC
  is enabled anywhere (§3.3). Mitigation: additive only, with a minor version bump; D41.
- **LLVM churn.** Each ROCm LLVM bump can change intrinsics, metadata and generated code (§4.5). Mitigation:
  runtime adaptations, the toolchain-bump sweep and golden checks, owned by the jitKC maintainers.
- **Worker spawning in restricted hosts.** Containers, seccomp profiles and some launchers can forbid process
  creation (§3.6). Mitigation: JIT declines cleanly, prebuilt objects still run, and AOT-only or saved-plan
  deployments need no worker.
- **Shared HKP test budgets.** jitKC's tiers compete with other HKP engines for the 60-min comprehensive budget
  (Q1).
- **Windows parity not yet checked.** Windows is built and `nogpu`-tested, but the Linux-Windows byte check is not
  yet built (N6).
- **Unowned selection layer.** The selection layer below hipDNN (§3.4) is a direction with no owner.

## 10. Open questions

1. jitKC's slices of the HKP budgets, and whether Windows gfx1151 comprehensive (5–8 min headroom per shard) gets
   another shard.
2. A packaged C++ smoke for TheRock quick at default-on.
3. A hook to enforce "no engine kernel imports a std direction module".
4. *Decided (D41):* the plugin SDK accepts the `jitkc` kind in every build (§3.3). Still open: the RFC 0017 §7
   amendment.
5. Default-on scope: everywhere, or rocm-libraries builds only.
6. Design questions in `jitkc/docs/wip/open-decisions.md`: descriptor v1, fusion request v1, recipe kernels,
   low-precision types.
7. Measured compile times on production engine kernels (norm, conv, attention) and in multi-rank processes; a cold-start budget. Guiding numbers on test kernels are in §4.2.
8. *Decided (D58):* persistent compile caching waits for, and will use, the shared caching design in a separate team's RFC; jitKC builds no cache of its own (§3.5).
9. Decline telemetry: should compile counts, compile times and declines be visible without debug logging?
10. Do we need an opt-in in-process compile mode (§3.6, option (a)), and for which environments?
