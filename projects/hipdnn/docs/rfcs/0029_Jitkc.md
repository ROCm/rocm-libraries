# RFC 0029: jitKC, hipDNN's JIT kernel compiler

- Contributors: Brad Pepers, Daryl Hawkins
- **Status**: In progress
- **Status notes**: jitKC is built on `users/brpepers/jitkc` behind `HIPKERNELPROVIDER_ENABLE_JITKC` (default OFF; ON
  only in the hipDNN superbuild CI). The branch holds the core, the HKP adapter with generic engine registration, and
  a test-only engine; the test tiers and the decision registry are not yet built.
- **Last verified**: 2026-12-18 against `users/brpepers/jitkc` (cd8e7397cff)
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
9. [Open questions](#9-open-questions)

## 1. Summary

jitKC (JIT Kernel Compiler) is a GPU kernel compiler for AMD GPUs. It lives in HKP, and hipDNN is its only consumer
today. Its public surfaces carry no hipDNN dependency, and the core is separable (N10). jitKC is an internal name
and may change if the compiler is productized.

| | |
|---|---|
| Inputs | a descriptor (`.jitkcd.json`), a kernel source (`.jitkc`, in jkl), knob values, a target, an optional fusion request |
| Output | one code object and its launch metadata: symbol, argument layout, workgroup size, grid formulas, resources, content key |
| Modes | JIT: the C API compiles at plan build. AOT: the `jitkc` CLI runs the same compile at build time. Both give the same bytes. |
| Pipeline | jkl → BIR → LLVM IR (through the LLVM C API) → object → comgr link, all in a supervised `jitkc-worker`; `libjitkc` links no LLVM |

**What lands.** The core, `jitkc/`: compiler, C API, CLI, worker, std, KB, tools, docs, and tests with their own
test kernels. It ships no production kernels and no engines (D5). Separately, the HKP adapter (§3.1) runs jitKC
kernels as hipDNN engines, and a test-only engine, `test:rownorm`, proves it. `jitkc/ops` holds operation contracts
(signatures such as `conv3d_fwd` or `layernorm`), not kernels; `jitkc/examples` holds demos; std modules are
building blocks, never registered as engines. Engines land in their own PRs.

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
| Fused graphs and knob vectors outside the catalog | JIT at plan build, from the same source |
| No hand-written hipDNN descriptors | `jitkc hipdnn` generates the UED, KMD, UMD, UHD, UDD and KDP from one descriptor |
| A compiler safe to run inside a hipDNN process | worker containment, no Python, deterministic output, Linux and Windows (§4) |

Kernels are expected to be written mostly by agents (design §11), so formats are machine-readable and checks fast.

**Alternatives.**

| Alternative | Why not hipDNN's JIT compiler |
|---|---|
| HIP C++ (hipcc, or hipRTC at run time) | Compiling a kernel from HIP C++ takes 1 s or more, too slow for JIT at plan build (N11). |
| rocKE | HKP's Python-based kernel authoring stack; HKP's rocKE engines run kernels it builds ahead of time. It depends on Python, so it cannot serve hipDNN's JIT path (N3). Two other routes were rejected: a duplicate C++ path (a C++ reimplementation of rocKE's builders, kept in step with the Python ones) and record-and-replay (recording rocKE's output offline and replaying it at run time). |
| FlyDSL | Python based and not part of TheRock, so its kernels are compiled ahead of time and checked in as DVC objects; no JIT. |
| Triton | Python based (N3), and its kernels do not perform best on AMD GPUs. In hipDNN's FlyDSL attention work, the FlyDSL kernels outperformed AOTriton's attention kernels across the board, even though AOTriton ships thousands of tuned instances. |

## 3. Layering

Each layer depends only downward; `jitkc_check_boundaries` enforces this on every build (design §3).

| Layer | Code | Role | User-facing surface |
|---|---|---|---|
| jkl | `jitkc/src/jkl` | Restricted interpreter with deterministic budgets; no I/O, code loading or coroutines | the kernel language |
| Front end, BIR, codegen | `jitkc/src/{desc,front,ir,core,codegen}` | Resolves descriptor and knobs; runs jkl; builds and verifies BIR; fills fusion hooks; lowers through the LLVM C API; links through comgr; computes the content key | `.jitkcd.json`, `.jitkc`, the `jitkc.*` builder API, `--emit bir,llvm,isa` (never changes the object) |
| C API | `jitkc/include/jitkc/jitkc.h` | Load, check, compile, key, artifact serialize and load, launch; in-process caches; never writes files | `libjitkc` |
| CLI | `jitkc/tools/jitkc.cpp` | The same path, through the worker | `jitkc compile, check, enumerate, schema, key, bir, hipdnn` |
| Compile worker | `jitkc/src/worker` | A pool (default 2) of supervised processes, no in-process fallback; a worker is replaced after a crash, a hang, a cap hit, or a compile that set an LLVM option | failure classes, `JITKC_WORKER_*` settings |
| std library | `jitkc/std` | jkl in five layers (L0 target atoms to L4 blocks); only L0 branches on the target | `jitkc.import("std.<m>")` |
| Knowledge base | `jitkc/kb` | Language, std index, GPU facts with evidence labels, policy, playbooks; checked against the source | pages for authors and agents, routed by `jitkc/kb/AGENTS.md` |

Developer tools (`jitkc-tools`, `golden.py`, KB tools) are Python and never in the compile path.

### 3.1 The HKP adapter

The adapter (`<hkp>/src/engines/kernel_ingestor_engine/JitkcKernelCode.cpp`, `<hkp>/cmake/HkpJitkcAot.cmake`) is
HKP code, outside the core, built only with the flag ON (`jitkc/docs/hipdnn-integration.md`).

- **UKD source.** A `jitkc` UKD names a descriptor inside its descriptor tree, with optional `knobs` (§1).
- **Knob vector.** The first present of: the prebuilt `jitkc_artifact`, the source's `knobs`, or the UKD metadata
  without the `jitkc_*` fields.
- **UKD kinds.** Prebuilt knob vectors ship as `hsaco` UKDs, which the packer moves into the per-arch kpack; the
  adapter runs one after checking its symbol, target and argument layout. Every other vector ships as a `jitkc` UKD
  and compiles at plan build. A prebuilt UKD also carries `jitkc_artifact` and `jitkc_descriptor`, so a fused graph
  can JIT-compile the same vector.
- **Rule for engines: ranking.** Each engine's pack states order rules (`EngineOrderRule`) that rank it after every
  shipped engine it overlaps. An engine PR changes such a rule only with measurements, reviewed in that PR.
- **Rule for engines: graph matching.** Each engine writes its matching in its own C++ pack until generated matching
  exists (plan, "Longer term" phase 4).

**Generic engine registration** (`<hkp>/docs/jitkc-engines.md`). Each engine has its own directory under
`<hkp>/src/engines/jitkc/` with one `hkp_engine.cmake`, found by a glob, so a new engine edits no shared file. Only
`HIPKERNELPROVIDER_ENABLE_JITKC` gates it. The file calls `hkp_jitkc_pack(PACK SOURCES [INCLUDE_DIRECTORIES])` for
its host code and, per engine:

```cmake
hkp_jitkc_engine(NAME <name> DESCRIPTOR <path> AOT_SELECT <none|defaults|all>
                 [ARTIFACT_FIELDS <ON|OFF>] ARCHS <ALL|<arch>...>
                 [BUNDLES <bundle>... CATEGORIES <yaml>]
                 [LANE_TOML <file>] [LANE_ENVIRONMENT <VAR=value>...])
```

- `NAME`: unique; the descriptor's `hipdnn.engine` must be `jitkc:<NAME>` (`test:<NAME>` for a test-only engine).
- `DESCRIPTOR`: the engine's `.jitkcd.json`.
- `AOT_SELECT`: prebuild nothing, the vectors with default tuning knobs, or every shipped vector.
- `ARTIFACT_FIELDS` (default ON): prebuilt UKDs carry `jitkc_artifact` and `jitkc_descriptor`.
- `ARCHS`: the engine's architectures, intersected with the build's targets and jitKC's target table.
- `BUNDLES`, `CATEGORIES`: the integration test bundles and categories file for its lanes; without them, no lane.
- `LANE_TOML`, `LANE_ENVIRONMENT`: extra lane configuration (tolerances, skips) and environment.

A test-only engine lives under `<hkp>/src/tests/engines/jitkc/test/`, is read only with tests enabled, and is never
installed.

### 3.2 Placement

The core is built with HKP (`add_subdirectory(jitkc)`) but builds standalone and installs a CMake package (N10).
Its tests pass with no kernel tree present; `jitkc/tests/kernel_tree` is the example of an external kernel tree.
Engines live in HKP's engine tree, each with its kernels, references, tolerances, registration, matching and support
claims (D5).

## 4. Requirements

Sources: `jitkc/docs/wip/requirements.md`, design and status.

### 4.1 Functional

| ID | Requirement | State |
|---|---|---|
| F1 | One descriptor plus one source defines one kernel; one artifact holds one kernel (design §7) | Built |
| F2 | The descriptor is the single source of truth for parameters, knobs, constraints, applicability, launch geometry and fusion hooks; every other artifact is generated from it (design §2) | Built; workspace size not yet built |
| F3 | Knobs and applicability are checked without compiling (`jitkcCheck`, `jitkcKernelCheckArgs`) | Built |
| F4 | JIT (C API) and AOT (CLI) share one compile path and give the same bytes (design §5) | Built |
| F5 | Launch helpers: argument packing (each integer must fit its declared type), grid and LDS evaluation, launch on the caller's stream, HIP graph capture. HIP is loaded on first launch, never linked. | Built |
| F6 | Fusion fills declared hooks with pointwise chains, the same for every consumer (design §10) | Built (`jitkc.fusion/v0`); graph fusion is future work |
| F7 | Targets: every target in jitKC's target table (`jitkc/README.md`), including gfx11-generic and gfx12-generic for RDNA and per-chip CDNA targets. A descriptor can restrict its targets; any other target is declined with a diagnostic, never miscompiled. Each engine chooses the targets it ships. | Built; some targets are compile-only |
| F8 | No selection, ranking, tuning, disk cache, workspace allocation or kernel chaining; these belong to the consumer (design §1, §6) | Built |
| F9 | `jitkc hipdnn` writes hipDNN descriptors and AOT catalogs. On a kernel change the author bumps `hipdnn.revision` in the descriptor; `jitkc hipdnn` copies it into the UED, whose engine id stays the same. | Built |

### 4.2 Non-functional

| ID | Requirement | How it is met |
|---|---|---|
| N1 | **Determinism**: identical inputs and toolchain give identical bytes | The content key covers the descriptor, the source, every imported module, the knobs, the target, the fusion request, the build id (the last commit that touched the jitKC sources), the LLVM and comgr identities, and the pipeline and link options. No filesystem path from the build machine is embedded in a code object (design §9). |
| N2 | **Robustness under untrusted input**: the host is never terminated; every failure is a diagnostic | Worker isolation; bounded parsers and input sizes (`jitkc/src/core/input_limits.h`); deterministic jkl budgets; extreme-input holes fixed when cheap |
| N3 | **Python-free compile path** | `libjitkc`, `jitkc` and `jitkc-worker` need no Python and start no external compiler process; they use only LLVM's C API and comgr (design §12) |
| N4 | **Environment independence** | Reduced worker environment; `AMD_COMGR_CACHE=0`; a compile that sets an LLVM option retires its worker; `JITKC_WORKER_PATH` and `JITKC_HIP_RUNTIME` are ignored under secure execution |
| N5 | **Public interfaces only, both ways** | Inbound: every dependency is used only through its public, supported API; for LLVM that is the C API, never textual IR. Outbound: jitKC declares its public surfaces (C API, CLI, jkl and std module interfaces, descriptor and fusion formats, CMake package), each with a stated compatibility rule; everything else is internal and may change. Details in §4.3; decision D6. |
| N6 | **Portability**: Linux and Windows, with the same output on both | Platform layer; `jitkc_portable` lint; jitKC's own float formatter; `LLVM-C.dll` and a Job Object on Windows. Windows is built and `nogpu`-tested in the superbuild CI (`jitkc/docs/building.md`). Not yet built: the Linux-Windows byte check (§5). |
| N7 | **Bounded resources**: a cap hit is a defect to root-cause, never fixed by raising the cap | Every compile runs under fixed limits: the worker's deadline and memory cap, BIR size, deterministic jkl step and memory budgets, nesting depths and input sizes. Values in §4.4; policy in `jitkc/kb/policy/memory.md`. |
| N8 | **Optional**: nothing changes with the flag OFF | `HIPKERNELPROVIDER_ENABLE_JITKC`, default OFF. With it OFF no jitKC target, test, worker, adapter or `jitkc` UKD is built or packed, and HKP behaves as without jitKC (D23). The plugin SDK parses the `jitkc` kind either way (Q4). |
| N9 | **Numerics**: the std library and the test kernels meet the tolerance policy (`jitkc/kb/policy/tolerances.md`) on every target. NaN and Inf follow PyTorch. Reduced precision never happens silently. | IR defaults follow clang's HIP compile, each with a scoped opt-out (design §4); fusion keeps each node's compute type. |
| N10 | **Separable**: the core can move out of HKP | Standalone CMake build; installed package `find_package(jitkc)` with `jitkc::jitkc` and `jitkc_add_aot_catalog`; no link or include dependency on HKP or hipDNN; hipDNN formats are written as files. Not yet built: HKP consuming the core only through the package (D43). |
| N11 | **Compile latency**: tens of milliseconds for typical kernels, low hundreds at most; an order of magnitude or more below HIP C++ | `jitkc/docs/wip/requirements.md`: "SHOULD: compile typical convolution, GEMM and pointwise kernels in tens of milliseconds." The team observes jitKC, like the other kernel DSLs (rocKE, FlyDSL, Triton), compiling most kernels in tens of milliseconds, some in the low hundreds; HIP C++ takes 1 s or more. Published per-kernel numbers are open (Q7). |

### 4.3 Public interfaces

**Inbound.** jitKC uses only the public, supported API of each dependency: LLVM's C API (through the SDK's shared
library), comgr's link action, and HIP's public runtime entry points. Textual LLVM IR is not a stable interface and
changes between LLVM releases, so jitKC builds IR through the LLVM C API (design §4).

**Outbound.** Only the surfaces below are public. BIR, the worker protocol, `jitkc/src/api_internal.h` and the
developer tools are internal and may change without notice.

| Surface | Compatibility |
|---|---|
| C API, `jitkc/include/jitkc/jitkc.h` | `JITKC_API_VERSION` / `jitkcApiVersion()`, current version 9, change log in the header; option structs carry `structSize`; exports limited by `jitkc/cmake/jitkc.map`. Not yet built: SOVERSION and ABI policy. |
| CLI, `jitkc/docs/cli.md` | One JSON object per command; exit codes 0, 1, 2 (usage) and 86 (memory cap) |
| jkl and the builder API (`jitkc/kb/language/jkl.md`) | Defined by the reviewed semantics record; the `language:` header is part of the content key |
| std modules | `jitkc/std/VERSION` (1.1.0), per-module `M.VERSION`, `jitkc/std/CHANGELOG.md`. A descriptor pins the std major and fails closed against another; a std change that alters an existing code object is a new major. |
| Descriptor and fusion formats | Exact schema strings (`jitkc.descriptor/v0`, `jitkc.fusion/v0`); unknown keys are rejected; v1 will come with a v0 converter that keeps code objects identical |
| CMake package | `find_package(jitkc)`, `jitkc_add_aot_catalog` |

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

## 5. Testing strategy

Details are in the testing strategy, which moves to `jitkc/docs/testing-strategy.md`. Built today: the core's CTest
suites, labelled `nogpu`, `gpu` and `slow`, run by the superbuild CI (`nogpu`, Linux and Windows) and by hand on
GPUs, and the adapter's test-only engine. The tiers, the cross-platform byte check and the determinism sweep are not
yet built.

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

Not yet built: the decision registry `jitkc/docs/decisions.md`, with the full list, rationale, date, status and
enforcement. Decision IDs are permanent and never renumbered, so the IDs below have gaps.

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
| D43 | The core is separable and consumed through its CMake package | It can become its own project without a rewrite |

## 7. Roadmap

**Step 1: initial landing, core only, flag OFF by default** (D40). Gate:

- every layer has the tests §5 assigns to it, each with an oracle;
- the test-signal rules hold, so nothing passes on a failure;
- the superbuild CI jitKC steps are green on PR and nightly;
- GPU runs of the test kernels are green on gfx942, gfx950 and gfx1151 (internal runs, then opt-in TheRock
  dispatches; D36);
- the flag-OFF build is unchanged against `develop`;
- `test:rownorm` proves the adapter end to end;
- licence and doc review, a deep review with no open major finding, and one landing PR.

The gate runs no engine; engines are validated in their own PRs (steps 2 and 3).

| Later step | Gate |
|---|---|
| 2. Norms PR | Engines registered through `hkp_jitkc_engine`; reference-checked; hipDNN bundles pass |
| 3. Conv PR | Conv bundles pass on gfx942, gfx950 and gfx1151; performance at or above the replaced kernels under hipDNN autotuning; their DVC objects are removed |
| 4. Default on | TheRock multi-arch, Windows and package builds (wheels, tar.gz, deb, rpm) with jitKC ON run a jitKC engine; an installed tree JIT-compiles with no `LD_LIBRARY_PATH` or `LD_PRELOAD`; hermetic SDK dependencies; signed binaries, ASAN and device tests on every multi-arch target; sign-off by the HKP and TheRock owners |

Later phases, each with its own gate, are in the plan under "Longer term".

## 8. Relationship to other RFCs

| RFC | Relationship |
|---|---|
| [0002](./0002_PluginSdkDesign.md) Plugin SDK | jitKC engines are HKP plugin engines. JIT compiles happen at plan build; applicability never compiles. jitKC adds no plugin API. |
| [0015](./0015_EngineSupportClaims.md) Support claims | Each engine adds claims for its lanes; a claimed shape that the engine declines fails the claim test. The core adds none. |
| [0017](./0017_UniversalKernelDescriptor.md) UKD | jitKC is the §9.3 JIT follow-up. It adds the `jitkc` kernel-source kind (single and multi-launch); prebuilt objects use `hsaco` UKDs (§3.1). Not yet built: the §7 amendment listing the kind. |
| [0019](./0019_UniversalHeuristicDescriptor.md) UHD | §8.1 content revision via F9, so stale models are detected |
| [0020](./0020_UniversalEngineDescriptor.md) UED | Generated by `jitkc hipdnn`. Names are `jitkc:<name>`; ids are stable. |
| [0022](./0022_PerOpTestPlans.md) Per-op test plans | jitKC uses its tier labels and 60-min comprehensive budget; jitKC's full tier runs at release only, not weekly. Engine PRs follow the per-op template. |
| [0028](./0028_LazyEngineLoading.md) Lazy loading | Once UED 1.2 lands, `jitkc hipdnn` emits `operations` tags; compiling only at plan build fits host-only completion [inference]. |

## 9. Open questions

1. jitKC's slices of the HKP budgets, and whether Windows gfx1151 comprehensive (5–8 min headroom per shard) gets
   another shard.
2. A packaged C++ smoke for TheRock quick at default-on.
3. A hook to enforce "no engine kernel imports a std direction module".
4. Whether the plugin SDK should accept the `jitkc` kind with the flag OFF (and the RFC 0017 §7 amendment).
5. Default-on scope: everywhere, or rocm-libraries builds only.
6. Design questions in `jitkc/docs/wip/open-decisions.md`: descriptor v1, fusion request v1, recipe kernels,
   low-precision types.
7. Published per-kernel compile times against N11: cold and warm, and worker startup.
