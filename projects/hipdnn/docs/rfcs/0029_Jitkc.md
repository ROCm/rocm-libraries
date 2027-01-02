# RFC 0029: jitKC, hipDNN's JIT kernel compiler

- Contributors: Brad Pepers, Daryl Hawkins
- **Owners**: the jitKC maintainers (HKP)
- **Status**: In progress
- **Status notes**: jitKC is built on `users/brpepers/jitkc-landing` behind `HIPKERNELPROVIDER_ENABLE_JITKC`
  (default OFF; ON only in the hipDNN superbuild CI). The branch holds the core, the HKP adapter with generic engine
  registration, one engine (`jitkc:rmsnorm`), the plugin SDK `jitkc` kind, and this RFC with its decision registry;
  the test tiers are not yet built. Until jitKC merges to `develop`, the status, every "Built" entry and every
  "Not yet built." refer to `users/brpepers/jitkc-landing`.
- **Last verified**: 2026-12-21 against `users/brpepers/jitkc-landing` (438629011d0)
- **Follows**: [RFC 0017](./0017_UniversalKernelDescriptor.md) §9.3 (JIT follow-up)

**Paths.** `jitkc/...` means `dnn-providers/hip-kernel-provider/jitkc/...`, and `<hkp>/...` means
`dnn-providers/hip-kernel-provider/...`. "design" is `jitkc/docs/design.md`, "plan" is `jitkc/docs/wip/plan.md`,
"status" is `jitkc/docs/wip/status.md`, and "testing strategy" is
[`jitkc/docs/testing-strategy.md`](../../../../dnn-providers/hip-kernel-provider/jitkc/docs/testing-strategy.md).
Statements marked **[inference]** are reasoning from the cited sources, not recorded facts.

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
| L1 / L2 / L3 | catalog levels: L1, a fully specified entry backed by a prebuilt object; L2, a fully specified entry compiled at plan build; L3, knobs not fixed in the catalog, chosen per problem at run time |
| generic target | a code-object target that runs on every member processor, such as `gfx11-generic` (gfx1100-1103, gfx1150-1153); the plugin SDK's table lists them |
| J1 | the plugin SDK `jitkc` kernel-source kind (§3.3, D64) |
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

**What lands** (D62).
- The core, `jitkc/`: compiler, C API, CLI, worker, std, KB, tools, docs, and tests with their own test kernels.
  `jitkc/ops` holds operation contracts (signatures such as `conv3d_fwd`), not kernels; `jitkc/examples` holds demos.
  The core ships no kernels (D5).
- The HKP adapter (§3.1), which runs jitKC kernels as hipDNN engines.
- One HKP engine, `jitkc:rmsnorm`: RMSNorm forward inference, optionally with one parameter-free unary pointwise
  epilogue, in fp32, fp16 and bf16. L1: the default tuning vector of each dtype ships prebuilt. L2: every other shipped vector compiles at
  plan build. Fused graphs compile at plan build. L3 is later work.
- The plugin SDK `jitkc` kind (J1, §3.3).
- Further engines land in their own PRs.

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

A UKD selecting one knob vector, which is its metadata:
`{"kernel_source": {"kind": "jitkc", "descriptor": "vector_add.jitkcd.json"}, "metadata": {"dtype": "f16", "block": 128}}`.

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

The adapter (`<hkp>/src/engines/jitkc/adapter/`, `JitkcKernelCode.cpp`) is HKP code, outside the core, built
only with the flag ON (`jitkc/docs/hipdnn-integration.md`). `<hkp>/cmake/HkpJitkc.cmake` holds every jitKC CMake
function of HKP.

- **Knob vector.** The prebuilt `jitkc_artifact`'s knobs when the UKD carries one; otherwise the UKD metadata
  without the `jitkc_*` fields.
- **UKD kinds.** Prebuilt knob vectors ship as `hsaco` UKDs, which develop's packer moves into the per-arch kpack;
  the adapter runs one after checking its symbol, target and argument layout. Every other vector ships as a `jitkc`
  UKD and compiles at plan build. A prebuilt UKD also carries `jitkc_artifact` and `jitkc_descriptor`, so a fused
  graph can JIT-compile the same vector.
- **Targets** (D68). An instance compiles for exactly the target it declares and is never retargeted: a
  `gfx11-generic` object runs prebuilt on every member, and a `gfx11-generic` JIT entry or fused plan compiles for
  `gfx11-generic`. A processor-specific instance is a catalog entry of its own. HKP compiles an RDNA processor that
  is a member of a plugin SDK generic target for that generic target when the engine's `ARCHS` admits it; CDNA
  compiles per processor. Develop's packer copies a generic object into each member's shard (accepted for now).
  - A JIT entry's compile target is its `jitkc_target`, a matcher-only KMD string field of jitKC's catalog format
    that `jitkc hipdnn` writes on a generic target's JIT UKDs. Absent, the entry compiles for the device's
    processor. The adapter declines an entry whose `jitkc_target` is neither the device's processor nor a generic
    target containing it.
  - Pack `arch` names processors only: a generic target's JIT KDP lists the members, as its prebuilt KDP does, and
    staging narrows it to the shard's processor. No pack in a shard carries a generic target's name.
- **Staging.** `<hkp>/src/engines/jitkc/tools/hkp_jitkc_stage.py` packs each catalog's prebuilt objects with
  develop's packer, in an archive group of their own, after the product pack, and copies the JIT KDPs and the
  descriptor bundle beside them in the product content root.
- **Compile failure at plan build** (policy, D49). A failed compile is accepted as a failure: the adapter logs a
  warning naming the kernel, target and diagnostic, declines the UKD with `NOT_APPLICABLE` so hipDNN moves to the
  next candidate, and remembers the failure for the process, so later matches decline that key without compiling.
  A missing worker is remembered per worker path and declines every UKD that needs a compile at matching time. A
  malformed descriptor or kernel file is `INVALID_VALUE`. `HIPKERNELPROVIDER_JITKC_REQUIRE_JIT=1` (set on jitKC
  lanes) turns a missing worker into a failure. Not yet built: a retry for failures that may reflect a transient
  environment problem (low memory or disk, a worker killed by the OS, a deadline hit under load).
- **Engine order** (D67). A jitKC engine ranks after every shipped engine it overlaps. `jitkc:rmsnorm`'s two rows
  (after `hipkernel:RmsNormFwd` and after `hipkernel:flydsl_rmsnorm`) are fallback rows at the start of HKP's
  `ENGINE_ORDER_RULES`, under `#ifdef HIPDNN_ENGINE_JITKC`. They are not measurements; a UHD engine heuristic
  replaces them. Without rows, engine order is hash order.
- **Instance ranking** (D67, §3.4). For jitKC engines only, the family-pack helper registers each engine's score.
  Keys, in order: specificity (a specific entry before a generic one), the engine's tie-break, an instance for the
  device's processor before one for a generic target, a shipped object before a JIT entry. No other engine's
  ranking and no shared catalog sort changes.
- **Matching.** Each engine writes its graph matching in its own C++ pack until generated matching exists (plan,
  "Longer term" phase 4).

**Generic engine registration** (`<hkp>/docs/jitkc-engines.md`, also the engine PR checklist). Each engine has its
own directory under `<hkp>/src/engines/jitkc/` with one `hkp_engine.cmake`, found by a glob, so a new engine edits
no shared file. The file calls `hkp_jitkc_pack(PACK SOURCES [INCLUDE_DIRECTORIES])` for its host code (one pack per
family) and, per engine:

```cmake
hkp_jitkc_engine(NAME <name> DESCRIPTOR <path> AOT_SELECT <none|defaults|all>
                 [ARTIFACT_FIELDS <ON|OFF>] ARCHS <ALL|<arch>...>
                 [BUNDLES <bundle>... CATEGORIES <yaml>]
                 [LANE_TOML <file>] [LANE_ENVIRONMENT <VAR=value>...])
```

- `NAME`: unique; the descriptor's `hipdnn.engine` must be `jitkc:<NAME>`.
- `AOT_SELECT`: prebuild nothing (L2 only), the vectors with default tuning knobs (L1 for those, L2 for the rest),
  or every shipped vector (L1 only).
- `ARTIFACT_FIELDS` (default ON): prebuilt UKDs carry `jitkc_artifact` and `jitkc_descriptor`.
- `ARCHS`: the engine's architectures, intersected with the build's targets and jitKC's target table.
- `BUNDLES`, `CATEGORIES`, `LANE_TOML`, `LANE_ENVIRONMENT`: the engine's integration lanes; without bundles, no lane.
  `hkp_jitkc_register_lanes()` registers them through HKP's lane-registrar hook (§3.3); every lane sets
  `HIPKERNELPROVIDER_JITKC_REQUIRE_JIT=1`.

### 3.2 Placement

The core is built with HKP (`add_subdirectory(jitkc)`) but builds standalone and installs a CMake package (N10).
Its tests pass with no kernel tree present; `jitkc/tests/kernel_tree` is the example of an external kernel tree.
Engines live in HKP's engine tree, each with its kernels, references, tolerances, registration, matching and support
claims (D5).

**Package boundary** (D65):

| Rule | Statement | Check |
|---|---|---|
| A | Nothing under `jitkc/` outside its docs references HKP paths, targets, CMake names or scripts. Docs may describe hipDNN integration. `jitkc hipdnn` writes hipDNN's formats; that is format knowledge, not an HKP dependency. | `jitkc_check_boundaries` |
| B | HKP uses jitKC only through the `jitkc::` targets, the package's CMake functions (`jitkc_add_aot_catalog`, `jitkc_host_worker`, ...) and exported variables (`JITKC_TEST_KERNELS_DIR`, `JITKC_KB_DIR`, ...). `add_subdirectory(jitkc)` and `find_package(jitkc)` provide the same interface. | `hkp_jitkc_isolation`, also a pre-commit hook |
| C | HKP's changes are the minimum to build, package and test jitKC and its engines. | `hkp_jitkc_isolation` (gate files and allowed paths) |

So `jitkc/` is a package that could move out of HKP with no change inside it.

### 3.3 Changes outside the flag

One option, `HIPKERNELPROVIDER_ENABLE_JITKC`, gates jitKC in HKP (D66). With it OFF, behaviour changes in exactly two
places:

| Change | What it does in every build |
|---|---|
| **J1**, the plugin SDK `jitkc` kind (D64) | `Descriptors.hpp`: `KernelSourceKind::JITKC`, `toString` → `"jitkc"`; no new `KernelSource` field. `DescriptorLoader.hpp`: parses kind `jitkc` with its `descriptor` key (a `knobs` key is unknown and refused); refuses a `jitkc` launch in a multi-launch `sources` map; the "no implementation yet" message lists `jitkc`. `KernelIngestorStateManager.hpp`: `JITKC` is adaptable. `MakeEngine.hpp`: selector code 4. `version.json`: 1.3.0. |
| HKP's lane-registrar hook | `src/CMakeLists.txt` calls each command in the global property `HKP_LANE_REGISTRARS`; with jitKC OFF the property is empty. |

**SDK version.** RFC 0005 §4.2 requires a minor bump for an API addition, with an "Introduced in" note on each new
symbol. `hipdnn_plugin_sdk` is 1.3.0, with the note on `JITKC` and its selector code. `jitkc:rmsnorm`'s UED declares
`sdk_version` 1.3.0, so its matcher gates the 1.3.0 graph fields (alignment and ragged offsets).

**Inert with the flag OFF.** These edits sit outside `jitkc/` and HKP's jitKC directories, and compile or run to
develop's behaviour with the flag OFF:

| Area | Edit |
|---|---|
| HKP `CMakeLists.txt` | the two options and two gate blocks (`hkp_jitkc_configure()`, `hkp_jitkc_attach()`) |
| HKP `IngestorPacks.hpp`, `IngestorPacks.cpp` | `ENGINE_ORDER_RULES` built through a variadic helper, with the same three rules OFF; jitKC packs and order rows under `#ifdef HIPDNN_ENGINE_JITKC` |
| HKP tests | `TestKernelIngestorEngine` census and `TestContainer` schema pin, extended under `#ifdef HIPDNN_ENGINE_JITKC` |
| Integration-test bundles | `jitkc:rmsnorm` support claims in two RMSNorm `support.json` sidecars; read only for that engine's lanes **[inference]** |
| CI | the superbuild builds jitKC ON with its own test step; TheRock's workflow is unchanged, and a jitKC-on TheRock run dispatches a throwaway test branch (D23); the pre-commit isolation hook |
| Docs and metadata | this RFC, HKP docs, `environment-variables.rst`, `TESTING.md`, CODEOWNERS, AGENTS.md |

These tables describe the branch; the check is `hkp_jitkc_isolation`, which fails when a mention of jitKC outside
`jitkc/` and documentation sits neither in an allowed path nor in a gate block.

A flag-OFF HKP keeps `jitkc` UKDs from an external descriptor tree, since the SDK calls them adaptable; plan build
then fails with "no kernel source adapter" (`INVALID_VALUE`) **[inference]**. Shipped trees hold none.

### 3.4 Kernel knob selection

- jitKC does no selection, ranking or tuning (F8).
- hipDNN selects: UHD heuristic models ([RFC 0019](./0019_UniversalHeuristicDescriptor.md)) pick the engine and
  knob vector, and hipDNN autotuning ([RFC 0013](./0013_Autotune.md)) can measure candidates. The models are built
  with hipDNN's UHD pipeline, which has an MCP interface for driving it.
- jitKC compiles whatever vector is chosen, prebuilt or not, if it passes the descriptor's domains and constraints.
- Until a trained UHD model exists for a jitKC engine, its entries rank by the interim jitKC-only rule (§3.1, D67).
  Specificity is how many problems of a fixed lattice (every integer scalar parameter over 1..1024) the entry's knobs
  decline, evaluated by `jitkcKernelCheckArgs` without compiling: a generic entry declines none, `cols % 8 == 0`
  declines 896. A specific entry ranks first; at equal specificity and tie-break, an instance for the device's
  processor ranks above a generic-target one.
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
| Worker libraries (Linux) | Installed `RUNPATH`s are `$ORIGIN`-relative only (D10), so an install outside the SDK prefix needs `LD_LIBRARY_PATH` | The supervisor forwards `LD_LIBRARY_PATH` to the worker, except under secure execution (D71) |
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
| Environment settings (`JITKC_*`) | The process environment | Configuration | Read through the secure-environment helper and ignored under secure execution: the binary and library choices (`JITKC_WORKER_PATH`, `JITKC_HIP_RUNTIME`), the code switches (`JITKC_LLVM_ARGS`, `JITKC_KERNARG_PRELOAD`, `JITKC_DEBUG_LINES`), and the limit settings (`JITKC_WORKER_POOL`, `_DEADLINE_MS`, `_MEMORY_MB`, `JITKC_INPUT_LIMITS`, `JITKC_KNOB_WALK_BUDGET`, `JITKC_MEMORY_CAP_MB`), each bounded, and the check-relaxing switches (`JITKC_EXPERIMENT_NO_INTRINSIC_TABLE` drops the intrinsic-table check, `JITKC_WORKER_CORE` lifts the worker's core-dump limit). The code switches are part of the content key. One list (`SECURE_ENV_NAMES`) holds these names: the helper takes no other name (a name outside it does not compile), and under secure execution none of them reaches the worker, which is not itself in secure execution and would apply them (a worker that applied `JITKC_KERNARG_PRELOAD` would build an object the host's key does not describe). `JITKC_WORKER_ENV_PASS` is ignored and `LD_LIBRARY_PATH` stays in the host. Debug and measurement switches that relax nothing (`JITKC_PHASE_TIMES`, `JITKC_ISA_DISASSEMBLE`, `JITKC_LLVM_PREOPT`) are plain reads. |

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
| F7 | Targets: every target in jitKC's target table (`jitkc/README.md`), including gfx11-generic and gfx12-generic for RDNA and per-chip CDNA targets. A descriptor can restrict its targets; any other target is declined with a diagnostic, never miscompiled. Each engine chooses the targets it ships. An instance compiles for exactly the target it declares (D68). | Built; some targets are compile-only |
| F8 | The non-goals of §2.1 belong to the consumer (design §1, §6) | Built |
| F9 | `jitkc hipdnn` writes hipDNN descriptors and AOT catalogs. On a kernel change the author bumps `hipdnn.revision` in the descriptor; `jitkc hipdnn` copies it into the UED, whose engine id stays the same. | Built. Known gap (D72): a `jitkc` entry enters the selector revision as `{"sha256": ""}`, so a kernel change relies on the manual `hipdnn.revision` bump and a compiler change is not caught. |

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
| N8 | **Optional**: with the flag OFF no jitKC code is built and existing engines behave unchanged | `HIPKERNELPROVIDER_ENABLE_JITKC`, default OFF (D23, D66). With it OFF no jitKC target, test, worker, adapter, engine or `jitkc` UKD is built or packed. J1 and the empty lane-registrar hook are always present (§3.3). Validation: the provider quick tests pass at the tip with the flag OFF; `hkp_jitkc_isolation`. Not yet built: an automated flag-OFF equivalence check against `develop` (post-landing 3i, §7). |
| N9 | **Numerics**: the std library and the test kernels meet the tolerance policy (`jitkc/kb/policy/tolerances.md`) on every target. NaN and Inf follow PyTorch. Reduced precision never happens silently. | IR defaults follow clang's HIP compile, each with a scoped opt-out (design §4); fusion keeps each node's compute type. |
| N10 | **Separable**: the core can move out of HKP | Standalone CMake build; installed package `find_package(jitkc)` with the `jitkc::` targets, its CMake functions and exported variables; no link or include dependency on HKP or hipDNN. Rules A and B (§3.2, D65) are checked by `jitkc_check_boundaries` and `hkp_jitkc_isolation`; `jitkc_install_runpath` checks `find_package(jitkc)` against an install. Not yet built: a CI job that builds the core standalone (D43). |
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
| Descriptor and fusion formats | Exact schema strings (`jitkc.descriptor/v0`, `jitkc.fusion/v0`); unknown keys are rejected. The content key hashes the descriptor's canonical form (parsed and re-serialized), so layout and key order never move a key. v1 comes with a v0 converter that keeps code objects identical. |
| CMake package | `find_package(jitkc)`: the `jitkc::` targets, `jitkc_add_aot_catalog`, `jitkc_host_worker`, `jitkc_add_kernel_tests`, and the exported variables (`JITKC_TOOLS_DIR`, `JITKC_KB_DIR`, `JITKC_TEST_KERNELS_DIR`, ...). The KB installs under `share/jitkc/kb` (D69). |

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

The [testing strategy](../../../../dnn-providers/hip-kernel-provider/jitkc/docs/testing-strategy.md) holds the
details. Built: the core's CTest suites (labels `jitkc`, `nogpu`, `gpu`, `slow`) with their prerequisite tests, run by
the superbuild CI (`nogpu`, Linux and Windows; `slow` nightly) and by hand on GPUs; HKP's jitKC tests and
`jitkc:rmsnorm`'s lanes.

**Rules**
- Fail loudly: no log-and-pass, no skip-as-pass, no compile failure filed as "unsupported".
- No test inventory. Each prerequisite (Python and its modules, the LLVM tools, the HIP runtime, `jitkc-worker`, a
  GPU) is a CTest fixture setup that fails with a clear message; dependent tests use `FIXTURES_REQUIRED` and report
  as not run (D70).
- The only skips: a GPU of another family for a family-specific test, a platform stub, a named sub-check.
- Zero tests run, or nothing checked, is a failure.
- Every check names its oracle: independent reference, recorded semantics, property, mutation or pseudo-oracle.
- Python is allowed at test time, never in the compile path.

**Tiers.** Budgets are shared across HKP (D32); jitKC's slices are open (Q1).

| Tier | Budget | jitKC content |
|---|---|---|
| pre-commit hook | at most 5 s per hook | built: the HKP isolation hook. Each hook check also runs as a CTest in `quick`. |
| quick | about 5 min | HKP's jitKC host tests, isolation and staging tests |
| standard | about 30 min | `jitkc:rmsnorm`'s device suite (`Standard/`) and lanes |
| comprehensive | 60 min (RFC 0022) | lanes' comprehensive bundles |
| full | none; release only | full bundles |
| dev-optional | none | torch references, the emulator, mutation checks |

- TheRock never builds jitKC's own tests; they run in the superbuild. Not yet built: tier labels on them.
- A TheRock dispatch of a jitKC-on test branch (D23) runs the jitKC suites of the installed
  `hip_kernel_provider_tests` in its tiers (D36).

**Oracles by layer**
- **jkl:** the 225-case semantics record (`semantics.expected`), the maintained jkl record; every change is
  explained in its commit; no Lua cross-check (D17). Budget and memory properties; a mutation check.
- **Front end and codegen:** determinism, ISA side path, budgets, no crash; target facts against LLVM; device
  conformance against the CPU.
- **C API:** one mutated descriptor per loader rule; input limits; "compile never loads HIP".
- **CLI:** exit code agrees with the JSON; `enumerate` equals a brute-force walk.
- **Worker:** fault injection; worker output equals in-process output byte for byte; secure-execution reads.
- **std:** GPU self-tests against independently derived values; a std change leaves other code objects unchanged.
- **HKP adapter and engines:** host cases on jitKC's test kernel `rownorm`; `jitkc:rmsnorm`'s device suite plans
  and executes an L1 graph, an L2 graph and a fused graph against a host reference; lanes run hipDNN bundles,
  pinned by support claims; a missing worker fails.
- **KB:** drift checks against the source; content rules.
- **torch references:** dev opt-in; CI requires them only when `refs.py` or `ops/*.json` change (D33). Not yet
  built.
- **Determinism:** built: `jitkc_determinism` and `jitkc_isa_listing`, nightly. Not yet built: a path-filtered check on
  superbuild PRs, and a perturbed nightly sweep in the superbuild that also runs at each toolchain bump (D34).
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
| D23 | The flag is OFF in every TheRock build and ON only in the superbuild CI; a jitKC-on TheRock run dispatches a throwaway test branch that sets it through `extra_cmake_options` | Strictly opt-in until accepted; TheRock's shared workflow stays unchanged |
| D24 | Generic engine registration, with no per-op flags | A new engine edits no shared file |
| D32 | Test budgets are shared across HKP: comprehensive 60 min, full at release only | HKP is tested as one component |
| D36 | GPU tests run on internal GPUs and TheRock dispatches of a jitKC-on test branch until the flag is enabled, then in TheRock CI under HKP's tiers | The superbuild CI has no GPU; dispatches prove the CI path first |
| D43 | The core lives in HKP while it incubates, is separable, and is consumed through its CMake package; where it lives long term is decided later | Any other home now adds effort and wider product oversight during incubation; separability keeps the later move cheap |
| D48 | Knob selection is hipDNN's (UHD, autotuning); jitKC compiles the chosen vector (§3.4) | Selection depends on the consumer's models and measurements |
| D49 | A compile failure at plan build is accepted as a failure: the UKD declines and the failure is remembered for the process (§3.1); a transient-failure retry is future work | A bad candidate must not fail the plan or be recompiled per match |
| D62 | The landing ships one engine, `jitkc:rmsnorm`, at L1 and L2 with fused graphs compiled at plan build; L3 is later (§1) | One real engine proves adapter, staging, ranking and lanes end to end |
| D63 | Landing gate: test coverage with oracles, green superbuild CI, green GPU runs of the test kernels and of `jitkc:rmsnorm` on gfx942, gfx950 and gfx1151, flag-OFF quick tests, reviews (§7) | The landing ships one engine, so its tests join the gate |
| D64 | J1: the plugin SDK accepts the `jitkc` kind in every build, with no `knobs` field, and `jitkc hipdnn` writes none; SDK 1.3.0 (§3.3) | An additive kind; flag-gating a header-only SDK would split one SDK version into two; the knobs are the UKD metadata |
| D65 | Rules A, B and C: jitKC references nothing in HKP; HKP uses jitKC only as a package; HKP's changes are minimal (§3.2) | jitKC can move out of HKP with no change inside `jitkc/` |
| D66 | One gate and one CMake module; outside the gate only J1 and the lane-registrar hook (§3.3) | A leak outside the gate fails a check |
| D67 | Fallback order rows and a jitKC-only interim instance ranking, specific before generic, until UHD models replace them (§3.1, §3.4) | Hash order otherwise; a specific entry was written for the problem |
| D68 | An instance compiles for exactly its declared target; RDNA ships generic targets, CDNA per chip (§3.1) | One object serves every member |
| D70 | Tests fail loudly; prerequisites are failing CTest fixtures, not configure errors or skips; no test inventory (§5) | A green result must mean the checks ran |
| D71 | An install outside the SDK prefix sets `LD_LIBRARY_PATH`, which reaches the worker except under secure execution (§3.6) | No build-machine path in an installed tree |

## 7. Roadmap

**Step 1: initial landing, flag OFF by default** (D62, D63). Scope: the core, the HKP adapter, `jitkc:rmsnorm`
and J1. Gate:

- every layer has the tests §5 assigns to it, each with an oracle;
- the test-signal rules hold, so nothing passes on a failure;
- the superbuild CI jitKC steps are green on PR and nightly;
- GPU runs of the test kernels and of `jitkc:rmsnorm`'s device suite and lanes are green on gfx942, gfx950 and
  gfx1151 (internal runs, then TheRock dispatches of a jitKC-on test branch; D36);
- with the flag OFF, the provider quick tests pass at the tip (N8);
- licence and doc review, a deep review with no open blocking or important finding, and one landing PR.

| Later step | Gate |
|---|---|
| 2. Norm engines | The rest of the norm domain, registered through `hkp_jitkc_engine`; reference-checked; hipDNN bundles pass |
| 3. Conv PR | Shared PRs 3k-3n below land first. Conv bundles pass on gfx942, gfx950 and gfx1151; performance at or above the replaced kernels under hipDNN autotuning; their DVC objects are removed |
| 4. Default on | TheRock multi-arch, Windows and package builds (wheels, tar.gz, deb, rpm) with jitKC ON run a jitKC engine; an installed tree JIT-compiles with no `LD_LIBRARY_PATH` or `LD_PRELOAD`; plans using jitKC engines save and load (§3.7); hermetic SDK dependencies; signed binaries, ASAN and device tests on every multi-arch target; sign-off by the HKP and TheRock owners |

Later phases, each with its own gate, are in the plan under "Longer term".

**Post-landing PRs against `develop`.** Each is its own change; none is needed for the landing.

| PR | Change | Need |
|---|---|---|
| 3a | Integration-test harness: an unresolved ranked-engine query fails instead of skipping, with `TestEnforcementRungs` cases | Every provider: broken frontend queries stop passing as skips |
| 3b | `exposesCodeObject()` and the plan-save refusal, with tests | A save of a plan whose launch code keeps no bytes is `INCOMPATIBLE`, not `INTERNAL_ERROR` |
| 3c | One shared path-confinement check (`resolveInsideDescriptorTree`) with a `..name` test | The adapter drops its local copy |
| 3d | `loadWithCodeObject()` / `getOrLoadWithCodeObject()` | One verified read per prebuilt load |
| 3e | Pack-extension seam: `engineOrderRules()`, order rules declared by engine packs, lane registration through the seam | Removes the remaining `#ifdef` blocks; jitKC engines declare their own order rules |
| 3f | Packer extra roots | Optional: generated catalogs join the product pack, visible to the probe and census |
| 3g | Packer kind registry with an opt-in `--enable-kind jitkc` | Optional: the packer knows the `jitkc` kind with a flag-OFF command line identical to develop's |
| 3h | Plugin SDK extras: provider-declared adaptable kinds; a `knobs` field when L3 (run-time knob choice) needs one | A flag-OFF HKP drops `jitkc` UKDs at load |
| 3i | Flag-OFF equivalence job (configure, build and package diff against `develop`) | N8 checked by CI; the isolation lint is in the landing |
| 3j | (in the landing: `hkp_jitkc_register_lanes()`) | - |
| 3k | Per-launch grid and a split of module load from kernel lookup (HKP `compilation/`) | Conv engines |
| 3l | Plugin SDK concurrent prepare for benchmarking | Conv autotune compile time |
| 3m | Numerical-note tolerance classes | Conv lanes |
| 3n | CPU convolution-mode references and pointwise reference fixes | Conv lanes |
| 3o | Comprehensive ConvolutionBwd and Wrw sweep cases | Coverage |
| 3p | The adapter's JIT target keeps the device's `sramecc±` and `xnack±` features. `deviceJitkcTarget` strips them (`stripArchFeatures`: `gfx942:sramecc+:xnack-` compiles as `gfx942`), so JIT code is built for xnack "any" | Performance (conv, rmsnorm): xnack-any code breaks load clauses with `s_nop`s that a device running xnack off never needs (jitKC KB `gpu/cdna-common.md` §Target ID) |

Also after the landing: the JIT staleness fix (D72), and for the first UHD-trained jitKC engine, a UHD pipeline that
builds jitKC ON, collects with `HIPKERNELPROVIDER_JITKC_REQUIRE_JIT`, and accounts for one compile per JIT candidate
per graph.

## 8. Relationship to other RFCs

| RFC | Relationship |
|---|---|
| [0002](./0002_PluginSdkDesign.md) Plugin SDK | jitKC engines are HKP plugin engines; compiles happen at plan build, never in applicability. jitKC adds one source kind to the ingestor SDK, in every build, with no new `KernelSource` field (§3.3, D64). |
| [0005](./0005_Versioning.md) Versioning | The SDK addition takes a minor bump: `hipdnn_plugin_sdk` 1.3.0, with "Introduced in" notes (§3.3). |
| [0009](./0009_CompiledPlanSerialization.md) Plan serialization | Plans using jitKC engines are refused as `INCOMPATIBLE` today; the design saves the compiled object with its metadata under a new minor version of the ingestor plan format (§3.7). |
| [0013](./0013_Autotune.md) Autotune | Can measure jitKC candidates; a declined compile drops the candidate (§3.4). |
| [0015](./0015_EngineSupportClaims.md) Support claims | Each engine adds claims for its lanes; a claimed shape that the engine declines fails the claim test. The core adds none; `jitkc:rmsnorm` claims RMSNorm cases. |
| [0017](./0017_UniversalKernelDescriptor.md) UKD | jitKC is the §9.3 JIT follow-up. It adds the `jitkc` kernel-source kind (single launch; multi-launch `sources` refuse it); prebuilt objects use `hsaco` UKDs (§3.1). Not yet built: the §7 amendment listing the kind. |
| [0019](./0019_UniversalHeuristicDescriptor.md) UHD | Models pick the engine and knob vector (§3.4); a trained model replaces the interim jitKC ranking (D67); §8.1 content revision via F9, so stale models are detected, except for compiler changes to JIT entries (D72). L3 needs a role that produces knob vectors (§4.3 reserves one). |
| [0020](./0020_UniversalEngineDescriptor.md) UED | Generated by `jitkc hipdnn`. Names are `jitkc:<name>`; ids are stable; `jitkc:rmsnorm` declares `sdk_version` 1.3.0. |
| [0022](./0022_PerOpTestPlans.md) Per-op test plans | jitKC uses its tier labels and 60-min comprehensive budget; jitKC's full tier runs at release only, not weekly. Engine PRs follow the per-op template. |
| [0028](./0028_LazyEngineLoading.md) Lazy loading | Once UED 1.2 lands, `jitkc hipdnn` emits `operations` tags; compiling only at plan build fits host-only completion [inference]. |

## 9. Risks

- **SDK surface ahead of acceptance.** The `jitkc` kind enters the public plugin SDK before jitKC is enabled
  anywhere (§3.3). Mitigation: additive only, no new field, with a minor version bump; D64.
- **Stale JIT entries.** A compiler change does not move a JIT entry's selector revision (D72). Mitigation: the
  `hipdnn.revision` bump on kernel changes; a fix after the landing.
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
4. *Decided (D64):* the plugin SDK accepts the `jitkc` kind in every build (§3.3). Still open: the RFC 0017 §7
   amendment (D56).
5. Default-on scope: everywhere, or rocm-libraries builds only.
6. Design questions in `jitkc/docs/wip/open-decisions.md`: descriptor v1, fusion request v1, recipe kernels,
   low-precision types.
7. Measured compile times on production engine kernels (norm, conv, attention) and in multi-rank processes; a cold-start budget. Guiding numbers on test kernels are in §4.2.
8. *Decided (D58):* persistent compile caching waits for, and will use, the shared caching design in a separate team's RFC; jitKC builds no cache of its own (§3.5).
9. Decline telemetry: should compile counts, compile times and declines be visible without debug logging?
10. Do we need an opt-in in-process compile mode (§3.6, option (a)), and for which environments?
11. How JIT entries track compiler changes in their selector revision (D72): an `identity` digest stamped by
    `jitkc hipdnn`, or the compiler build id in the revision.
