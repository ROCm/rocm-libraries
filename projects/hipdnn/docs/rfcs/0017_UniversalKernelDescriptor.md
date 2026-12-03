# RFC 0017: Universal Kernel Descriptors (UKD/UMD/UDD/UED/UHD/KMD/KDP): A Data-Driven Kernel Ingestor

- Contributors: Brian Harrison, Daryl Hawkins, Jason Campbell, Brad Pepers
- **Status**: In progress
- **Status notes**: The generic kernel ingestor ships behind the `HIPDNN_ENABLE_KERNEL_INGESTOR` CMake option (#10606), ON by default, in `plugin_sdk/include/hipdnn_plugin_sdk/ingestor/`, with build-time kpack packaging in `dnn-providers/hip-kernel-provider/descriptor-packaging` (#10820, #11165) and runtime kpack loading (#11144). A native UDD's `dispatch_symbol` and `NATIVE` UHD logic resolve to C++ symbols through `NativeRegistry`, and the UED `graph_match.native` arm through `GraphMatchRegistry`; a UHD may instead rank with one of the data-driven adapters of RFC 0019 (#13028). A kernel may carry several launches in its `sources` map, run in order by its pack's native dispatch handler (#14215). A UDD may instead describe one launch declaratively (`CompiledLaunch.hpp`), run by one provider handler under the reserved `hipdnn.declarative_launch` symbol. A UMD either names a native symbol or carries declarative `criteria`, compiled with the SDK expression library (`CompiledCriteria.hpp`). The UED `graph_match.nodes` pattern is built (compiled against the generated op-schema registry). The UDD `launches[]` program and intermediates, the `scalar` and `attribute` argument sources, explicit kernarg offsets, runtime drop-in, and composition are not built.
- **Last verified**: 2026-12-02 against `develop` (6b60184429c) with #13177 and #14705 applied

## Table of Contents

1. [Overview](#1-overview)
2. [The Descriptors](#2-the-descriptors)
3. [How It Works](#3-how-it-works)
4. [Descriptor Formats](#4-descriptor-formats)
5. [Matching: the UED's Pattern and the UMD's Criteria](#5-matching-the-ueds-pattern-and-the-umds-criteria)
6. [Dispatch and Workspace](#6-dispatch-and-workspace)
7. [Kernel Source](#7-kernel-source)
8. [End-to-End Flow](#8-end-to-end-flow)
9. [Adapters and Extensibility](#9-adapters-and-extensibility)
10. [Observability and Diagnostics](#10-observability-and-diagnostics)
11. [Tooling](#11-tooling)
12. [Packaging and Delivery](#12-packaging-and-delivery)
13. [Worked Example: SDPA as a UKD](#13-worked-example-sdpa-as-a-ukd)
14. [Phased Delivery](#14-phased-delivery)
15. [Multiple Kernels and Composition](#15-multiple-kernels-and-composition)
16. [Risks](#16-risks)
17. [Open Questions](#17-open-questions)
18. [References and Prior Art](#18-references-and-prior-art)
19. [Glossary](#19-glossary)

---

## 1. Overview

Every kernel hipDNN's kernel provider runs today is hand-written C++: a plan builder that
matches the graph, an engine, a registration-table entry, launch code, and a selection
heuristic. Writing this by hand creates four compounding problems as the library grows.

- **Scale.** Kernels multiply combinatorially: one variant per architecture, data type,
  problem shape, and fused form. rocKE already has three to four scaled dot-product
  attention (SDPA) forward variants per architecture, and convolution alone spans several
  algorithm families (implicit GEMM, explicit GEMM, direct, and Winograd). Ten variants per
  architecture is a near-term floor; hundreds are likely as coverage grows, each one more
  hand-written engine.
- **Staleness.** Upstream authors keep revising these kernels, so each hand-ported variant
  falls behind: it misses a niche uplift (sometimes more than 2x) or keeps a solution that
  is now 2x slower. The value already built stays undelivered until someone prioritizes the
  re-port.
- **Maintainability.** Every hand-written variant is code the team must carry: tested, kept
  building, updated as interfaces change, fixed when broken. Near-identical copies drift
  apart over time, so that burden, test coverage included, is paid again for each one, with
  no single source of truth.
- **Feature velocity.** A cross-cutting change, such as hipGraph support or plan
  serialization, must be threaded by hand through every near-duplicate engine. Platform
  features arrive slowly and unevenly as a result.

This RFC moves kernel behavior out of code and into data: declarative descriptor files that
one **generic engine** loads and runs. An author drops in files, and that engine matches,
selects, and launches the kernel with no new code. The behavior lives in one shared base, so
a cross-cutting feature is written once and inherited by every descriptor-backed kernel. A
small family of reusable descriptors, bound together for a kernel family by a **KDP (Kernel
Descriptor Pack)**, does the work. There are five **Universal** descriptors, and the middle
letter of each says what it describes: a U**M**D matches, a U**D**D dispatches, a U**E**D is
the engine and states the graph shape it serves, a U**H**D is the heuristic, and a U**K**D is
the kernel. The **KMD** completes the set: the engine-wide metadata schema every UKD fills in.
[Section 2](#2-the-descriptors) defines each descriptor and maps it onto the hipDNN concept it
replaces.

A family of near-identical kernels launches the same way and matches the same graph shapes,
differing only in their compiled source and its build metadata. That family is a KDP: one
file that binds a **set of matchers** (referenced by ID and shared across packs), **one
engine descriptor**, and **one dispatch descriptor**, over a **vector of child kernels**
that each supply only their source and metadata values. The engine carries the heuristic
and metadata schema, so many KDPs may share one engine, and matchers and the UDD are
authored once and referenced by ID, so packs may share those too. One matcher set and UDD
per KDP is intentional: a kernel whose ABI or matcher set differs belongs in another pack,
and one whose engine, heuristic, or metadata schema differs belongs in another engine. A
family therefore reduces to a handful of shared descriptors plus one tiny entry per kernel,
avoiding hundreds of near-duplicate files.

A prototype for a single operation (SDPA) already matches and selects a prebuilt kernel end
to end, using a generic engine plus a thin operation-specific adapter. It proves the AOT
load path (rocKE, [PR #9207](https://github.com/ROCm/rocm-libraries/pull/9207)); only
running the selected kernel remains. This RFC generalizes that adapter into a complete data
description of a kernel, and makes that generalized form the delivery vehicle: any kernel
expressible as a code object plus a description of when and how to run it is ingested the
same way.

![Hand-written C++ per kernel today versus dropping in descriptor data](../images/ukd_before_after.svg)

**Vision.** The goal is to let kernel authors own delivery end to end: hipDNN provides the
tools and platform to describe, package, and release a kernel, and the author takes it from
there without waiting on a provider change or someone else's release train. How close a
given kernel comes to that goal depends on whether its family already exists. Adding a
variant to an established family reaches it fully: the author writes one descriptor and
ships. Standing up a new family costs more, because the matcher, engine, heuristic, and
metadata schema must be authored first; after that, every later kernel in that family is a
single descriptor. Neither path is meant to be walked by hand. The descriptor formats are
precise and machine-checkable so that agents can author them: the intended workflow is a
kernel author describing intent to an agentic skill that drafts the descriptors, validates
them against the schema, and reports what is wrong in the author's terms. Hand-authoring
stays available and the format is readable enough for it, but the agentic skills ship with
the capability and are the path a kernel author is expected to take. The end state is one
generalized description covering both AOT and just-in-time (JIT) kernels; AOT is the focus
here, JIT a future follow-on.

**Scope.** This document frames the system and its direction. Each descriptor format
(match, dispatch, engine, heuristic) and subsystem (graph matching, applicability, expression
language, packaging, and drop-in loader) is designed in its own follow-up RFC. The first deliverable
is the single-kernel path plus the kernel-descriptor half of multi-kernel launch
([§15.1](#151-several-kernels-for-one-operation)); the dispatch-descriptor half and composition are separate follow-ups. A
named escape hatch covers a step needing C++; anything needing a new runtime dependency
stays a full provider, one per dependency. This complements build-time codegen.

### 1.1 What Ships Now Versus Later

The single-kernel path ships. In the shipped loader, a UHD ranks through one of the adapters
`UhdAdapter` lists (`Descriptors.hpp`): `static_order`, a `native` scorer named by C++ symbol, the
data-driven `tree_data`, `table`, `linear_data` and `mlp_data`, or `custom_library`
([RFC 0019](0019_UniversalHeuristicDescriptor.md)); the `onnx` adapter is not yet built. A UMD either
names a native `matchSymbol` or carries the
declarative criteria of RFC 0018, which the loader compiles with the `jsonexpr` interpreter
(`plugin_sdk/include/hipdnn_plugin_sdk/ingestor/CompiledCriteria.hpp`). A UDD either names a native
`dispatch_symbol` or describes one launch with the declarative formulas of
[§6](#6-dispatch-and-workspace), compiled with the same interpreter (`CompiledLaunch.hpp`); the
multi-launch `launches[]` program is not yet built.

| Capability | This RFC (day-one) | Deferred to a follow-up |
|---|---|---|
| Single-kernel path: UKD + UMD + UDD + UED + UHD + KMD, bound by a KDP | Yes | None |
| Fusion **matching**: one engine's pattern matches a bounded multi-op subgraph that is the entire graph, run as one kernel | Via the pattern's declarative `nodes` arm, or its `native` arm for a shape `nodes` cannot state ([RFC 0020 §4.3](0020_UniversalEngineDescriptor.md#43-the-nodes-pattern-normative)) | matching a fused pattern *inside* a larger graph: JIT |
| Match criteria: dtype, rank, dim value and relation, stride order, packed, divisibility, attribute value and set, optional-operand presence, graph structure, cross-tensor arithmetic, device property, bounded `or` ([RFC 0018 §3](0018_UniversalMatchDescriptor.md#3-criteria-vocabulary)); opcode is the engine's pattern, not a criterion | Yes | None |
| General matching: N-ary commutative, unbounded chains, optional/variadic operands | None | JIT |
| Kernel sources | Authored build-time kinds `rocke` (runs the rocKE AOT build), `hip`, and `hsaco` (a prebuilt code object packed as-is); shipped runtime kind `kpack` | new authoring adapters, DSLs |
| Heuristic sources | `NATIVE` (a registered C++ score symbol). Not yet built: LightGBM model; custom C-API library | other model formats, static tables |
| Runtime drop-in | None | prebuilt code objects (opt-in, off by default); JIT-compiled sources. Prebuilt code objects ship through build-time packing (`kind: hsaco`) |
| Multi-kernel launch program (e.g. SDPA backward) | Kernel descriptor: a `sources` map of several launches ([§15.1](#151-several-kernels-for-one-operation)), authored as `rocke`, `hip` or `hsaco` entries (one kind per map) and launched in an order the pack's native handler owns | the dispatch-descriptor `launches[]` program, intermediates and cross-step checks; mixed-kind maps; composition |
| Independently selected kernels per engine (e.g. split SDPA backward) | None | kernel slots, [RFC 0021](0021_KernelSlots.md) (draft); orthogonal to `sources` ([§15.4](#154-execution-and-selection)) |
| Selection composition: UCD (Universal Composite Descriptor) decomposition | None | composition |
| JIT compilation; normalized providers | None | JIT |
| Authoring workflow | agentic skills that draft, validate, and inspect descriptors | further skills for retraining, packaging, and migration |

### 1.2 What This Revision Changed

This document was revised alongside its first two follow-ups, [RFC 0018](0018_UniversalMatchDescriptor.md)
and [RFC 0020](0020_UniversalEngineDescriptor.md), so a reader of the original finds the model
moved in eight places. RFC 0020 § 2 keeps the converse ledger, of where those follow-ups tighten or
diverge from this document; this one records what changed *here*.

- **The pattern moved from the UMD to the UED.** A matcher no longer carries `nodes`. The engine
  states the graph shape it serves through `graph_match`, and a UMD is criteria over the symbols
  that pattern bound ([§5](#5-matching-the-ueds-pattern-and-the-umds-criteria)). The reason is that
  `isApplicable` arrives per engine: a per-matcher pattern would re-walk one graph once per matcher
  of every pack naming the engine, where an engine-wide pattern binds once and every pack reads the
  same table. The root-opcode index that prunes candidates is promoted from matchers to engines
  with it.
- **Dims are read positionally.** `{"shape": ["$q", ["batch", "num_heads", ...]]}` and the named
  dims it bound are gone; a criterion reads `$q.dims[3]` and relates tensors with explicit
  cross-tensor equalities. Axis meaning is carried by comment and convention, which
  [RFC 0018 §16](0018_UniversalMatchDescriptor.md#16-risks) records as a risk.
- **`shape`, `rank`-as-binder, and `all` left the operator set.** With dims positional they bound
  nothing, and the variable-rank case they served is deferred to the shape-matching follow-up
  ([§14.2](#142-follow-up-rfcs)).
- **`opcode` is no longer a match criterion.** It is the engine's pattern
  ([RFC 0018 §3](0018_UniversalMatchDescriptor.md#3-criteria-vocabulary)).
- **The escape hatch moved beside the descriptor.** There is no registry-resolved custom operation
  inside an expression; the operator set is closed, and a check needing C++ is a native matcher the
  pack lists beside the UMD, or the engine's `graph_match.native`
  ([§5](#5-matching-the-ueds-pattern-and-the-umds-criteria)).
- **The umbrella-matcher rule was dropped.** The pattern is the topology, checked once and
  structurally, so no matcher in a pack needs to restate the complete graph shape.
- **Fused and unfused kernels separate by engine, not by `node_count`.** Each topology is its own
  pattern and therefore its own engine, so the two never share a candidate set by construction
  rather than by a criterion.
- **The graph-schema floor moved onto the engine alone.** A UMD no longer carries `sdk_version`;
  the UED declares it, and a matcher runs under the floor of the engine of each pack that lists it
  ([§4](#4-descriptor-formats)). The per-matcher floor an earlier revision described — a stale
  matcher skipped while other packs on the same engine carried on — is given up for one gate at the
  level that owns the symbol table the criteria read, so a matcher and its engine can no longer
  state contradictory floors.

Two conventions changed with them: the in-band `schema` type tag is gone from every example, the
kind being carried by the filename and compatibility by `version`
([RFC 0020 §2](0020_UniversalEngineDescriptor.md#2-relationship-to-rfc-0017)); and a matcher no
longer restates an override-shape decline as a criterion, since `allow_override_shape` gates it
([§5](#5-matching-the-ueds-pattern-and-the-umds-criteria)).

### 1.3 Provider or Kernel Pack

Both paths add a kernel to hipDNN; they differ in what they cost and what they can carry.

A **provider** is the unit that carries a **runtime dependency**: a whole project, built,
versioned, packaged, and shipped on its own, one per dependency. This mirrors the three
that exist today (MIOpen, hipBLASLt, and the HIP kernel provider), each wrapping exactly
one backend library. Choosing a provider means bringing an existing library into hipDNN and
taking on a project to build, maintain, and release.

A **KDP** is the unit for a standalone kernel someone wants to ship, with no new runtime
dependency of its own. It skips the project entirely: an author self-serves and
fast-tracks delivery instead of waiting on a release vehicle. Anything the kernel needs only
to *build*, an authoring toolchain, a compiler, a codegen step, is an **adapter**
([Section 9](#9-adapters-and-extensibility)) rather than a provider; the build-time
dependency never reaches the shipped runtime. rocKE is this case: a Python authoring
environment used only at build time, absorbed as a build-only adapter. The **HIP kernel
provider is the first home** for data-driven ingestion: HIP kernels, assembly, and AOT
rocKE.

**The pieces are shared across providers.** The machinery this system needs (the matcher, the
expression interpreter, the selector, the loader) is built as reusable static libraries in the
provider SDK, so any provider can adopt a piece without adopting the whole ingestor. Converting
MIOpen's hand-coded applicability checks to UMD-style declarative ones is the obvious candidate: the
same matcher, applied to a provider that keeps its own kernels and selection.

**JIT is where a technology can force a new provider.** A JIT engine may need runtime access
to a compiler or interpreter, a runtime dependency by definition, so a JIT technology can
warrant a provider scoped to it rather than an adapter. DSLs are the prime example: hipDNN
and TheRock cannot ship a native library carrying a Python dependency, so a Python DSL would
be delivered as its own project shipping an **extension wheel** that installs a provider
into hipDNN's plugin folder, published in as many builds as the Python ABIs it must support.
That provider extends hipDNN with the DSL and can itself accept drop-in KDPs written for
that technology, so the data-driven path survives the dependency split. hipDNN's plugin
mechanism already supports loading such a provider; bundling and releasing an extension
provider is future work, left to the delivery follow-up RFC.

---

## 2. The Descriptors

Each descriptor maps directly onto a concept hipDNN already has, expressed as data instead of
hand-written code.

| Descriptor | Purpose | Exists in hipDNN today as |
|---|---|---|
| **KMD** (metadata) | One schema per engine, shared across every kernel it owns: the variant fields each kernel carries, each with a type and an optional default (tile size, block size, and the like). Each kernel supplies concrete values, and that completed tuple is the kernel's unique key in the catalog, so the field set must uniquely describe every kernel variant. The heuristic ranks the catalog on it, and matchers read the fields as `$kernel.<field>` | The compile-time template and tuning parameters that distinguish one kernel variant from another |
| **UHD** (heuristic) | A kernel-selection model. Given the kernels that fit a graph, the engine's **catalog** for that graph, it ranks them on kernel metadata, problem shape, and device details, and picks the best one for the problem. An engine carries up to three role-scoped UHDs — kernel-catalog ranking, a cheap engine-level performance estimate, and a future candidate generator — each mapped by architecture ([RFC 0020 §4.6](0020_UniversalEngineDescriptor.md), [RFC 0019](0019_UniversalHeuristicDescriptor.md)) | A ranking model living inside an engine's dispatcher |
| **UED** (engine) | One engine, carrying no logic of its own: a stable identity, the **structural pattern** naming the graph shape it serves and the symbols matching it publishes, the KMD fields it exposes as knobs, and its behavior and numerical notes. It **names** the engine's role-scoped heuristics (UHDs) and one metadata schema (KMD) by id, arch-keyed, because these selectors rank the engine's kernels over one feature space. An engine is a named group of kernels | The provider's engine-registration table plus a `HIPDNN_REGISTER_ENGINE` id |
| **UMD** (match) | One applicability check over the graph, device properties, and kernel metadata, written as a declarative criteria expression over the symbols the engine's pattern bound; a pack's matcher **set** is its full applicability test, and what survives it is the engine's catalog for that graph | The provider's entire applicability implementation: graph-level, device-level, and per-kernel checks a hand-written `isApplicable` performs before a kernel is a candidate |
| **UDD** (dispatch) | How to invoke a kernel: the dispatch application binary interface (ABI), meaning argument binding and ordering, grid, block, shared memory, and workspace | The bespoke launch and argument-wiring code |
| **UKD** (kernel) | One launchable kernel, carrying no logic of its own: a source, either a compiled kernel or the details for building it ahead of time (AOT), plus concrete values for the fields the engine's KMD declares. It inherits everything else, matchers and dispatch from its pack, heuristic and metadata schema from that pack's engine, and it applies only when **all** of its pack's matchers pass | The compiled kernel module (code object) and its hand-tracked build config |
| **KDP** (pack) | Bind a matcher set, one engine, and one dispatch over a kernel vector | The engine-registration table plus the per-kernel registration and launch scaffolding |

A UED is 1:1 with a hipDNN engine, so "the engine" and "the UED" name the same unit going
forward. An engine serves a scoped family of kernels, tight enough that its heuristics and
one metadata schema cover the kernels it owns. Legacy engines are not scoped this way
today; mapping UED onto the existing registration restructures how engines are organized,
not merely describing current practice.

**A note on the name.** hipDNN's host-side engine descriptor and a UED describe the same
engine from two sides. The host object is what a caller holds: an engine plus the knob
settings it runs with for one graph. A UED is the provider-side definition that engine is
built from: its identity, heuristic, metadata schema, and the fields it exposes as knobs.
The knobs a caller sets through the host object are exactly the KMD fields the UED chose
to expose.

The KDP's one UDD holds one or more **Launches**, each a dispatch step paired at runtime with
the UKD source that fills it: a simple kernel is a one-Launch UDD, and a multi-launch kernel
such as SDPA backward is a several-Launch UDD run in order. The remaining term is the
**UCD (Universal Composite Descriptor)**, which splits a graph into child graphs, each
satisfied by an engine (future work).

![How the descriptors relate: an engine owning one heuristic and one metadata schema; a KDP binding a matcher set, that engine, and one UDD over a vector of child kernels](../images/ukd_concepts.svg)

Two independent selection levels exist, named apart to avoid conflation. The
**engine-selection heuristic** is hipDNN's existing heuristic plugin interface, choosing
which engine handles a graph. A UHD is a **kernel-selection heuristic** one level down,
choosing which kernel within an engine to run, part of the generic engine rather than a new
host interface. Both are needed: engine selection is unchanged, and the kernel-selection
heuristic is what makes dropping in a family of kernels useful, ranking them per problem.

**Cross-engine arbitration is hipDNN's, and the user controls it.** Which engine handles a
graph is decided above the descriptor system, by the caller, through three existing
mechanisms: **explicit selection** of an engine, **policy configuration**, where a resolved
sequence of heuristic-policy plugins supplies the ranked engine list and a policy may itself
be a heuristic, and **auto-tuning**, which measures engines and picks the winner outright
([RFC 0013](0013_Autotune.md)). Registration order plays no role. This proposal leaves that
unchanged, making engine selection only more visible as more engines become cheap to add.

Kernel selection is the UHD's job: given a catalog, it picks one kernel, the out-of-the-box
path with no measurement. Measurement is the opt-in path, one lever rather than an
enumeration: the caller asks the engine to measure, and the engine samples its own catalog
for this graph and keeps the winner. The precedent: the MIOpen provider already exposes
this as a knob, `global.benchmarking`, a single 0/1 value that makes the engine search its
candidates on the first execution and reuse the cached choice afterwards. A
descriptor-backed engine offers the same lever. Because it measures its own catalog rather
than the caller reaching kernels through knob settings, the whole catalog is reachable to
measurement even though only a subset of KMD fields is exposed as knobs. Restricting the
catalog by knob configuration remains available, and tuning across engines uses the
existing auto-tuning API ([RFC 0013](0013_Autotune.md)), which may ignore the heuristic's
suggestion or use it to converge faster. Exposing the catalog for kernel-by-kernel
enumeration would be a great deal of surface for a consumer to drive; the single lever
covers the case. How hipDNN consumes heuristic output on each path is left to the UHD
follow-up RFC.

---

## 3. How It Works

There is one family of descriptor formats, one generic engine, and two ways descriptors reach it:

- **Build-time (AOT).** Descriptors and kernel sources in the source tree are compiled (a prebuilt
  code object is taken as authored) and packed per GPU architecture, then installed beside the
  provider.
- **Runtime drop-in (deferred).** Descriptors backed by a prebuilt code object (or JIT source) are
  placed in a folder and picked up on demand, with no build step and no restart. Until it lands, a
  prebuilt code object ships through build-time packing (`kind: hsaco`).

Both paths produce the same thing the generic engine consumes, so everything downstream (matching,
selection, launch) is identical regardless of how a kernel arrived.

![Two ingestion paths converging on one generic engine and launcher](../images/ukd_flows.svg)

Loading is on demand and cached: nothing is parsed until a graph needs it. An engine whose
matchers reject a graph never pays to load its kernels, and a heuristic model is not read
until something needs the catalog ranked. What the provider keeps up front is only the
descriptor inventory: the ids, kinds, and locations that say what exists
([Section 8](#8-end-to-end-flow) has the exact order and what each step loads).

Each UED becomes an engine that names its heuristics (UHDs) and metadata schema (KMD) and
carries the pattern its kernels match; the KDPs naming it contribute their criteria,
dispatch, and kernels. Deciding which kernels apply to a graph is two cheap stages: the
engine's pattern binds the graph once, then each pack's criteria run over that binding,
per-kernel checks only for the survivors, and results are cached.

**The runtime lifecycle in one table.** hipDNN makes up to four calls per graph, each arriving only
after the one above it, in the order the rest of this document describes formats:

| Call | Asked of | Loads | Produces |
|---|---|---|---|
| `isApplicable` | every engine | UED and its `graph_match`, KMD, KDPs, UMDs, kernel metadata | the engine's binding, and over it the **catalog** and the **bound token state** |
| `getDetails` (knobs, optional) | engines the caller inspects | UHD | a ranked catalog |
| `getMaxWorkspaceSize` | candidate engines | UDD | a byte count |
| `initializeExecutionContext` | the selected engine | kernel sources | the plan |

Two terms from that first call recur throughout. The **catalog** is the set of an engine's
kernels that pass every matcher for one graph, keyed by each kernel's KMD values; an engine
is applicable exactly when its catalog is non-empty. The **bound token state** is every
`$`-prefixed value the engine's `graph_match` published (`$graph.*`, tensor fields, node
attributes), read alongside the two namespaces nothing binds (`$device.*`, `$kernel.*`), kept so
ranking, workspace, and dispatch read it instead of recomputing it. The engine's match is the
**only** producer: a matcher reads the binding and never adds to it, so no two descriptors can
write one token to different values. Both are cached per graph and device.

The engine has **one plan builder**, not one per kernel: a catalog entry is a candidate,
and the builder's job is to produce a plan that can launch them. Ranking the catalog builds
nothing, so an engine with 150 kernels still has one builder and pays only for the kernels
a plan needs. Ordinarily that is the heuristic's top choice, and the plan holds one kernel
loaded with its UDD bound. When the caller opts into measurement, the builder instead
prepares the sampled candidates, each loaded and dispatch-ready in the same plan, with a UDD
per pack they came from, so the measured winner can be chosen and cached.

The generic engine satisfies hipDNN's existing contracts using descriptor data, and the new machinery
(the matcher, the expression interpreter, the selector, and the predicate and native-dispatch registries)
lives inside the provider behind those contracts. Two engine-plugin ABI entry points are added beside
those contracts rather than inside the provider: **`hipdnnEnginePluginEnumerateCandidates`**, which pages
an engine's matched catalog as complete knob tuples with stable candidate ids, and
**`hipdnnEnginePluginGetPrediction`**, which describes or evaluates an engine-level or
configuration-level performance prediction without benchmarking, tuning, or executing GPU work. Both
are **owned by the plugin SDK**, not by this RFC
([RFC 0019 §11.3](0019_UniversalHeuristicDescriptor.md#113-cross-engine-comparison)), and both are
**optional exports an engine may decline**: an absent symbol, or `NOT_APPLICABLE`, means the engine does
not offer that surface — not an empty catalog and not a missing prediction that changes applicability —
so an engine that ignores both is unaffected by either.

Four things change outside the provider, none altering an interface an engine must implement, and each
additive:

| Addition | Why it is needed |
|---|---|
| A **graph identity**, an additive field carried on the graph | so logs and graph dumps name one graph across serialization round trips; no provider cache keys on it, the applicability cache keys on graph content (§8.1) |
| An extended **`$device.*` property set** | the expression vocabulary reads device facts hipDNN does not carry today |
| **UED names** in hipDNN's engine-id space, registered at load | a descriptor-backed engine needs an id the host already understands, and a name diagnostics can print |
| A **workspace entry point for native dispatch handlers** | the workspace query arrives before a plan exists, so a native dispatch handler must be able to answer it |

---

## 4. Descriptor Formats

Descriptors are authored in a human-readable, diffable text format and compiled to a
compact binary form for fast loading. Every descriptor carries a stable `id`, a GUID used
for cross-references, and a `name` mandatory for logging and diagnostics; both appear in
the examples. GUIDs let any author mint an id locally that never collides with another's,
with no central allocation authority to serialize through. The examples are illustrative;
version plumbing shown here is elided in later ones.

**A UED is the exception: an engine needs an id hipDNN already understands.** hipDNN
identifies engines by a 64-bit id derived from a registered engine name, and a
descriptor-backed engine hashes its UED `name` into that same id space, the way a
hand-written engine's name is hashed. Engine names must therefore be **globally unique**,
so a UED name should be scoped, for example `rocke:SDPA`, in the same spirit as the GUIDs
above but in a namespace humans read. Descriptor engines also register at load rather than
at build, so the collision a compile-time registration would have caught becomes a
**load-time check**: two UED names colliding, by name or by hash, is an error naming both,
reported like any other validation failure. The id space is sized for hundreds to low
thousands of engines, not millions.

Naming both descriptors takes one addition. hipDNN's name-to-id map, populated by a
compile-time registration macro, holds only engines built into the tree, so a
descriptor-backed engine falls back to its numeric id, rendered as hex, wherever a name is
wanted. The loader closes that gap by registering each UED's name against its id as it
loads, letting a collision name both descriptors, a support claim
([RFC 0015](0015_EngineSupportClaims.md)) key on the engine's real name, and an operator
read a log line naming the engine instead of a hex value.

**Each file type is versioned independently**, as `major.minor`, following ordinary semantic-version
rules:

| Condition | Result |
|---|---|
| `major` differs from the runtime's | Reject |
| `minor` newer than the runtime's | Reject |
| Otherwise | Load |

A descriptor is refused, never silently reinterpreted. A file stamped `1.0` loads on a
`1.1` runtime; a file stamped `1.1` does not load on a `1.0` runtime, since it carries
features that runtime cannot understand. Removing or retyping a field is a major bump;
adding one is a minor bump. Authors stamp the lowest version their descriptor needs, so it
stays loadable on the oldest runtime that can serve it.

Versioning is per file type, so a KMD and a UDD advance on their own schedules. These
versions should move rarely in practice, since the formats carry expressions rather than
fixed fields, so new behavior is usually authored in the expression language instead of a
schema change.

**The graph-schema floor is declared once, by the engine.** Besides its own format version,
a UED declares the hipDNN schema (SDK) version its pattern was authored against. No other
descriptor carries one — a UMD included — and every other descriptor needs only its own
format version.

The rule takes the same reject-what-you-do-not-understand shape, applied to the graph. A
graph reports the schema version its own contents require, computed from the optional fields
it sets. An engine declaring a version below that floor is declined before it runs, before it
binds anything and taking every pack that names it: the graph uses a feature its author never
accounted for.

The engine is the right level because it is the level that reads the graph. Its pattern walks
graph *structure*, the op tables, operand names, and UID fields, and it publishes the symbol
table every one of its packs' criteria then reads. A matcher constrains only what that pattern
already bound, and is already validated against the engine of each pack that lists it
([Section 5](#5-matching-the-ueds-pattern-and-the-umds-criteria)), so it inherits the engine's
floor rather than stating one of its own.

Concretely: an engine accepts SDPA graphs and is authored against schema `1.0`. hipDNN later
adds an optional SDPA field at `1.1`.

- A graph that leaves the new field unset still requires only `1.0`, so the engine and its
  packs run as before.
- A graph that sets it requires `1.1`. The engine declares `1.0`, so it is skipped instead of
  asked: its packs would otherwise match on the fields they know and silently ignore a field
  that changes what the graph means.

Nothing is broken and nothing needs reauthoring; the engine has stopped claiming graphs it was
never written for. Adopting `1.1` is a deliberate step whose cost is that **every** matcher on
that engine must be reviewed at the same time, since binding is registry-driven — the new
attribute is bound whether or not the pattern was touched, and what goes stale is a criteria
set that never gates it. Declaring the floor once makes that a single, visible decision instead
of a per-matcher one that can silently disagree with its engine.

This mirrors an existing hipDNN mechanism instead of inventing one: a graph already
carries a minimum-required engine-plugin API version, computed in the plugin SDK from the
optional features it uses, and providers below that floor are excluded before their
applicability check runs ([RFC 0016](0016_RuntimePassByValueTensors.md) and
[RFC 0008](0008_OverridableTensorShapesDesign.md) are the features that drive it today; the
plugin's side of the contract is [RFC 0005](0005_Versioning.md) section 4.6.4). Both
mechanisms are finer-grained than RFC 0005's component-level versioning, which advances
hipDNN's components in lockstep. The concrete serialization, schema, and version tags for
each format are specified in that format's follow-up RFC.

**UED, an engine with its pattern, heuristic, metadata schema, knobs, and notes:**

```jsonc
{
  "version": "1.0",      // descriptor format version, gated at load (Section 4)
  "id":     "efc9eae4-fe33-4cb0-a593-95d771dc13b2",  // stable, unique; referenced by the KDP
  "name":   "rocke:example_attention_fwd",           // globally-unique, scoped `namespace:local`
  "sdk_version": "1.0",   // hipDNN graph schema version this pattern was authored against
  "sort_kernel_catalog": {"default": "ae896b07-80cd-473c-b3f4-6a8892998519"},  // optional: ranks this engine's kernels, arch-keyed (RFC 0020 §4.6)
  "metadata":    "9ae0b215-32a7-49d1-96df-e9b05e1927ea",  // one KMD: the variant schema this engine's kernels fill
  "graph_match": {        // how this engine matches a graph and binds the symbols every consumer reads
    "nodes": [            // the declarative arm: the graph this engine serves
      {"kind": "op", "id": "sdpa", "op": "sdpa",
       "operands": {"q": "$q", "k": "$k", "v": "$v", "attn_mask": "$attn_mask?"},
       "results":  {"o": "$o"}}
    ]
  },
  "behavior_notes":  ["runtime_compilation"],   // hipDNN behavior notes for this engine
  "numerical_notes": ["nondeterministic"],  // any of the ten cuDNN numerical-note names; omit = NONDETERMINISTIC, [] claims determinism
  "knobs": ["split_k", "tile_m"]    // KMD fields this engine lets the user control
}
```

**The engine states the graph it serves, and it is the one thing that binds.** A UED's
`graph_match` is stage one: it decides whether the engine serves this graph and, when it does,
publishes the bound symbol table every consumer downstream reads — the pack's criteria, its UDD's
formulas, and the engine's own UHD features. So the engine that owns the heuristic and the
metadata schema also owns the symbols they are written against, and a matcher is a pure reader of
that table.

It takes one of two forms. The **declarative arm**, `nodes`, is a structural pattern over the op
DAG: named op nodes and the operand and result edges connecting them to the graph's tensors, each
mapped to a pattern variable. The **native arm**, `native`, is a registered symbol resolving to
C++ that returns the binding or declines the graph. Both arms are supported. Either way the match is engine-wide: a
UED carries exactly one, so every pack naming that engine matches the same graph shape and
constrains it differently. An engine may also omit `graph_match` entirely, binding nothing and
leaving applicability to its packs' criteria.
[Section 5](#5-matching-the-ueds-pattern-and-the-umds-criteria) covers matching; both arms'
formats and the matching semantics that bind them are specified in the engine follow-up
([RFC 0020 § 4](0020_UniversalEngineDescriptor.md#4-the-ued-schema),
[Section 14.2](#142-follow-up-rfcs)).

**A knob is a KMD field the engine chooses to expose.** It is a name, nothing more: the KMD
already declares the field's type and default, and every kernel already carries a value for
it, so restating that in the UED would be a second source of truth that can disagree with
the first. Exposing a field is additive and reversible: add a name to expose it, remove it
to withdraw it. Only KMD fields can appear in a UED's `knobs` list, and a name no field
matches is a load error.

That rule governs the knobs a UED *declares*, not hipDNN's reserved `global.` knobs, which
every engine answers and no plugin may register ([RFC 0004](0004_EngineConfigKnobs.md)). The
self-measure lever described earlier is one of those: it reaches a descriptor-backed engine
as `global.benchmarking`, the built-in knob the MIOpen provider already implements, not a
KMD field a UED exposes. The two namespaces do not overlap; a descriptor-backed engine
implements the reserved ones like any other engine.

**A knob's legal values come from the catalog, not the schema.** A knob offers the set of
values the field takes among the kernels in the catalog for this graph, never the KMD
field's theoretical range. If the KMD declares `tile_m` but every kernel matching this
graph declares `tile_m: 4`, the value set is `[4, 4]`: offering a range no kernel implements
would produce a request nothing can serve. This holds for the AOT path and the future JIT
path alike.

**A knob's default is the heuristic's choice, not a constant.** Whatever the UHD ranks
first is what the knob reports, so leaving every knob alone reproduces the out-of-the-box
selection. The reported default tracks the ranking: retraining the UHD can change it, as
can a kernel entering the catalog once a retrain has taught the model about it. A caller
needing a value stable across releases should set the knob rather than read the default;
one recording a configuration for later replay should record the resolved value, not the
default flag.

Order follows: the catalog is built first, its values determine what the knobs offer, and a
user-set knob then restricts it. Setting `split_k = 4` keeps only kernels whose `split_k`
is 4, and the UHD ranks those. Filtering and ranking commute: a UHD scores each kernel on
its own metadata and the problem, independent of the rest of the catalog. The scorer
interface enforces this: it takes one kernel at a time and is never handed the catalog, so
a scorer that ranks relative to its peers cannot be written against it.

**hipDNN already enforces this order.** A knob query reaches an engine as
`IEngine::getDetails(handle, opGraph, out)`, which fans out to the engine's plan builders.
It cannot arrive without a built graph, or before applicability, since the engine id it
needs came from the list hipDNN ranked after calling `isApplicable` on every engine. The
catalog already exists and is cached when the query lands, so ranking it is a read, not a
rebuild. MIOpen's convolution knob query already does comparable work, sweeping its
solvers to compute a workspace default.

**UHD, a kernel-selection model for one group:**

```jsonc
{
  "version": "1.0",
  "id":     "ae896b07-80cd-473c-b3f4-6a8892998519",       // stable, unique; referenced by a UED heuristic role
  "name":   "Example attention LightGBM selector",
  "adapter": "tree_data",     // the ranking mechanism, and the key of the body below (RFC 0019 §4.2)
  "tree_data": {"artifact": "example_attn/model.bin"},  // a GBDT tree table exported as data, inside this descriptor's directory
  "features_signature": [     // ordered model inputs, bound like a UDD args_signature; order and form must match training
    "$device.cu_count",                          // device property
    "$device.lds_size",                          // device property
    "$kernel.tile_m",                            // kernel metadata
    "$kernel.split_k",                           // kernel metadata
    "$q.dims[3]",                                // graph tensor dim (head size)
    "$q.dims[2]",                                // graph tensor dim (query sequence length)
    {"*": ["$q.dims[0]", "$q.dims[1]"]}          // a derived feature: batch times head count
  ],
  "features_hash": "sha256:…",  // fingerprint of the feature contract (RFC 0019 §6.3)
  "trained_against": {          // the descriptor content revisions the model was trained on (RFC 0019 §8.1)
    "ued": {"id": "efc9eae4-fe33-4cb0-a593-95d771dc13b2", "revision": "1.0"},
    "kmd": {"id": "9ae0b215-32a7-49d1-96df-e9b05e1927ea", "revision": "1.0"},
    "umd": [{"id": "…", "revision": "1.0"}]     // one entry per matcher
  },
  "objective": "max"          // higher predicted score wins
}
```

The `features_signature` binds the model's inputs the same way a UDD's `args_signature`
binds a kernel's arguments: an ordered list where each entry is a token or an expression
over the schema's declared fields, drawing on device properties (`$device.*`), kernel
metadata (`$kernel.*`), and graph and node properties (tensor dims and attributes the match
bound). Every value the model was trained on is bound here, in the same order and form as
training, so the feature vector the provider assembles at selection time matches what the
model expects.

**KMD, the metadata schema:** the variant fields every kernel in the engine carries, each
with a type and an optional default. It declares upfront which variants the engine spans;
each UKD fills in concrete values. When the engine's KDPs span different axes, the schema
is their union and unused fields take their defaults.

**The KMD field set is the engine's kernel key, and it must be unique.** A kernel's
metadata values, with defaults filled in for the fields it omits, form its key, and every
kernel in the engine must produce a distinct one. This is a hard requirement, not a style
rule: the KMD fields are the only per-kernel input selection has. A UHD scores a kernel on
its metadata plus device and graph features, and a matcher reads the same values as
`$kernel.*`. Two kernels with the same key are indistinguishable to both, so there is no
basis on which to prefer one over the other, and no answer to give. The catalog is
therefore keyed on the tuple: a duplicate key is logged as an error and the colliding
kernel dropped, rather than silently admitted into a set where selection cannot choose
between its entries. Uniqueness is engine-wide, not per-pack, because the catalog spans
every KDP that names the engine. A device sees at most one kernel per tuple: kernels sharing a
tuple are resolved by arch tier (step 4 of the load flow, below), and only same-tier
duplicates are errors. In a slotted engine the key is unique per slot, and a kernel id belongs
to one slot ([RFC 0021 § 4](0021_KernelSlots.md#4-descriptor-format)).

The remedy when two kernels must coexist is to add the KMD field that distinguishes them,
so the schema grows to describe the variants the engine spans. This is additive and
carries no retrain obligation until the new field is exposed to selection
([Section 16](#16-risks)).

The KMD is the feature space the engine's heuristics rank over, which is why the UED owns
both the KMD and the one UHD. The coupling is not unconditional: an additive change, a new
field or new legal values added to an existing field, does not require a retrain until the
change is exposed, because the old feature space is still valid. A breaking change, one
that removes or reinterprets an existing field's values, must land its retrain in the same
change, because a field the UHD was not trained on is not selected against until the model
learns it. [Section 16](#16-risks) has the full classification and what else counts as
breaking.

The KMD holds more than the fields the UHD ranks on. All per-kernel fields the UHD needs
must be in the KMD, but the KMD may also carry fields the UHD never reads: values a UDD
formula consumes to compute per-kernel dispatch detail, such as launch geometry.

```jsonc
{
  "version": "1.0",
  "id":     "9ae0b215-32a7-49d1-96df-e9b05e1927ea",       // stable, unique; referenced by the UED (one per engine)
  "name":   "Example attention variant fields",
  "fields": [                                             // the UED's knobs[] names a subset of these
    // every graph quantity the compiled binary bakes, so the §5 matcher can pin the graph to it
    {"name": "dtype",     "type": "string", "optional": false},  // read by the §5 matcher as $kernel.dtype
    {"name": "head_size", "type": "int",    "optional": false},  // read by the §5 matcher as $kernel.head_size
    {"name": "mask_mode", "type": "string", "optional": false},  // read by the §5 matcher as $kernel.mask_mode
    // and the tuning axes: baked too, but not derivable from the graph, so they are
    // catalog-key material and heuristic features rather than things a criterion pins
    {"name": "tile_m",    "type": "int",    "optional": true, "default": 1},
    {"name": "split_k",   "type": "int",    "optional": true, "default": 1}
  ]
}
```

**UMD, a matcher:** one shared, ID-referenced match descriptor: a declarative criteria
expression over the symbols the engine's pattern bound
([Section 5](#5-matching-the-ueds-pattern-and-the-umds-criteria)). A KDP lists the matcher
IDs its kernels require.

```jsonc
{
  "version":     "1.0",   // matcher format version, gated at load (Section 4); the graph-schema
                          // floor is the engine's and is not restated here (Section 4)
  "id":     "968156a8-ee21-4827-bcd7-893a8a72dccc",    // stable; listed in KDP matchers[], shared across packs
  "name":   "Example attention forward (d128, bf16) criteria",
  "scope":  "kernel",   // criteria read $kernel.*, so they are re-evaluated per candidate kernel
  "criteria": { ... }     // one boolean expression tree over the engine's bound tokens (Section 5)
}
```

**UDD, how to invoke a kernel:** the dispatch ABI, referenced by ID. A UDD's formulas use
the same declarative expression language as the UMD criteria and the same referencable
namespaces: kernel metadata, device properties, graph facts, node attributes, and tensor
fields ([Section 6](#6-dispatch-and-workspace) has the full list).

```jsonc
{
  "version": "1.0",
  "id":     "625df14f-f0cd-4beb-9297-1872d055c1cb",
  "name":   "Example attention forward (d128) dispatch",
  "grid":   { ... }, "block": { ... },  // Section 6
  "shared_mem_bytes": 32768,
  "workspace_bytes":  0,
  "args_signature":   [ ... ]           // argument binding + ordering (Section 6)
}
```

**UKD, one kernel:** its source details, either one `kernel_source` or, for a kernel
launched as several stages, a `sources` map keyed by launch name (UKD 1.1, rules in
[§15.1](#151-several-kernels-for-one-operation)), plus concrete metadata values for the fields the
KMD declares. The source points at a compiled kernel or says how to build it AOT; the
metadata gives the exact variant this kernel was built with (a field the UKD omits takes
the KMD's default). The engine's heuristic ranks the catalog on these values, and criteria
read them as `$kernel.*` tokens, checked against the engine's KMD at load. A UKD's
matchers, engine, and dispatch are all the KDP's, and its heuristic and metadata schema are
the engine's, so it names none of them.

A UKD's `id` identifies the descriptor; its **metadata values identify the kernel** to the system
that has to choose it, since applicability and ranking read only those. That completed tuple is the
kernel's catalog key and must be unique, by the KMD rule above.

```jsonc
{
  "version":   "1.0",
  "id":        "15b02840-05ba-40cf-ac17-384b50f56a7d",
  "name":      "Example attention forward (d128, bf16, gfx942)",
  "kernel_source": { ... },                       // Section 7: a compiled kernel, or how to build it AOT
  // every KMD field this instance bakes; split_k is omitted and takes the KMD default
  "metadata":  {"dtype": "BFLOAT16", "head_size": 128, "mask_mode": "none", "tile_m": 128},
  "priority":  100                                // tie-break when the UHD is not decisive
}
```

**KDP, a cohesive pack:** one file that binds a shared **matcher set**, **one engine**, and
**one dispatch descriptor**, over a **vector of child kernels** (the deployment shape and
its one-of-each rationale are in [Section 1](#1-overview)). Every referenced descriptor is
shared by ID across packs; only the child kernels are unique to this pack. A pack carries its
own `id` and `name` like every other descriptor: the id is what a diagnostic names when a pack
fails to load. A KDP of a slotted engine also carries `slot`, naming the slot its kernels serve
([RFC 0021 § 4](0021_KernelSlots.md#4-descriptor-format)).

```jsonc
{
  "id":      "b4f0c1d2-7a63-4e18-9c05-2f8ab41d6e37",  // stable GUID, as on every descriptor
  "name":    "rocke:sdpa_fwd_dense_gfx942",           // human-readable, for logs and diagnostics
  "version": "1.0",            // pack format version, major.minor, gated at load (Section 4)
  "arch":     ["gfx942"],      // arch is a pack property, resolved at selection (Section 5)
  "matchers": ["968156a8-ee21-4827-bcd7-893a8a72dccc"],   // UMD ids; a child kernel applies iff all listed matchers pass
  "engine":    "efc9eae4-fe33-4cb0-a593-95d771dc13b2",     // one UED id: the engine every child kernel joins (carries UHD + KMD)
  "dispatch":  "625df14f-f0cd-4beb-9297-1872d055c1cb",     // one UDD id, shared by every child kernel (Section 6)
  "kernelDescriptors": [       // the vector of child kernels; each is just source + metadata values
    { "id": "15b02840-05ba-40cf-ac17-384b50f56a7d", ... },
    { "id": "562e3777-8082-483d-82b8-12b0f7a363e4", ... }
    // ...
  ]
}
```

---

## 5. Matching: the UED's Pattern and the UMD's Criteria

Matching replaces a hand-coded applicability check with declarative data. Today the check is a C++
switch over the graph. The same idea splits across two descriptors. The **UED** carries a
**structural pattern**, its `nodes` block: named op nodes and their operand/result edges over the op
DAG, stating the graph shape the engine serves. The **UMD (Universal Match Descriptor)**, the
**matcher**, carries a **criteria expression** over the symbols that pattern bound. A **KDP (Kernel
Descriptor Pack)** lists a set of matcher IDs, and a kernel applies only when all of them pass;
matchers are shared by ID across packs. A validated study of MIOpen CK convolution and rocKE SDPA
applicability found that over a thousand concrete kernels collapse to a handful of shared matcher
shapes, with tile and vector constants carried as matcher *parameters* rather than new matchers.

**Matching is two stages over one graph.** The engine's `graph_match` runs first: on the
declarative arm the UED's `nodes` block resolves op and tensor names against the op-schema
registry and walks the graph; on the native arm a registered function does the same work in C++.
Either way it publishes the bound symbol table — every operand and result tensor with its dims and
strides, and every matched node's scalar attributes. It runs at most once per engine per graph,
and a graph it declines declines the engine outright. The criteria run second: each UMD a pack
lists evaluates its single boolean over that table, and a kernel applies only when every matcher
in its pack passes. Matching and the symbols it binds belong to the engine follow-up
([RFC 0020](0020_UniversalEngineDescriptor.md)), the criteria that read those symbols to the match
follow-up ([RFC 0018](0018_UniversalMatchDescriptor.md)), and the expression language both are
written in to its own ([Section 14.2](#142-follow-up-rfcs)); `graph_match` itself is the UED's,
sketched here and specified in [RFC 0020 § 4](0020_UniversalEngineDescriptor.md#4-the-ued-schema).

**Criteria are expressions, not flat token lists.** A criterion is a nested `{"op": [args]}` tree
over the symbols the engine's pattern bound. The expression language is specified in its own
follow-up ([Section 14.2](#142-follow-up-rfcs)); the table below is the operator vocabulary a
criteria or dispatch expression may use at this revision. The set is closed in the sense that binds
a descriptor author: there is no registry, namespace, dotted key, or provider hook by which a
descriptor introduces an operator of its own, and an operation key outside the published set is
refused at load validation. Closed does not mean frozen across spec revisions. The expression-language
follow-up owns the normative enumeration and grows it additively as consumers motivate operators;
what never changes is that an unlisted key fails closed at whatever revision is in force.

The table is a representative vocabulary for reading this RFC, not the normative enumeration:

| Class | Operators |
|---|---|
| Logical | `and`, `or`, `!` |
| Comparison | `==`, `!=`, `<`, `<=`, `>`, `>=`, `in` |
| Arithmetic | `+`, `-`, `*`, `/`, `%`, `ceil_div`, `min`, `max`, `rsqrt` |
| Presence | `present`, `not_present` |
| Short-hands | `divisible`, `value_or_default` |
| Escape hatch | None inside an expression: the set is closed, and a check the operators cannot express becomes a native matcher beside the descriptor |

`ceil_div`, `min`, `max`, and `rsqrt` earn their place in real dispatch code: every grid formula here
is a `ceil_div` over a sequence or spatial dim, and `min`/`max` size a workspace that depends on a
knob, such as a split-K GEMM whose scratch is the larger of its partials and its reduction, or one
floored at a minimum. `rsqrt` expresses a scale derived from the head extent (`1/sqrt` of
`$q.dims[3]`, read positionally), the conventional softmax scale a kernel computes for itself. It
is not the default for SDPA's `attn_scale_value`: hipDNN reads an unset scale as 1.0 (no scaling),
as cuDNN does, which `value_or_default` with a literal 1.0 expresses.
`value_or_default(["$field", <fallback>])` reads a possibly-absent optional field and substitutes
the fallback when unset, so a matcher treats an unset field like an explicitly-defaulted one, the way
hand-written applicability code already does. The fallback is usually a literal, but it may be any
expression of the same type, including a second field reference, so "this field, else that one" is
one operator instead of a branch. Both arms must be type-compatible, which the loader checks against
the schema's declared field types.

Operators nest to any depth, and either side of a comparison can itself be a computed expression
rather than a raw field. A leaf is a literal or a `$`-prefixed field reference (`"$q.dtype"`); the
`$` marks a reference, so no `var` wrapper is needed.

**Criteria are boolean; dispatch formulas produce values.** Both draw on the same operators and the
same five namespaces. A criterion's root must evaluate to a boolean. The value-producing roots, a
dispatch descriptor's `grid`, `block`, `shared_mem_bytes`, and `workspace_bytes`, plus the `expr`
form of an argument source ([Section 6](#6-dispatch-and-workspace)), evaluate to a number. The
root's expected type is the only thing that tells the two uses apart.

**The hipDNN schema declares every field an expression may reference**, so an author sees the whole
vocabulary up front, and the interpreter fails closed on anything undeclared. The fields fall into
five namespaces, and every criteria and dispatch expression draws from the same set:

- **Tensor:** a bound operand's fields: `$q.dtype`, `$q.rank`, its dims and strides read by
  position (`$q.dims[2]`, `$q.strides[2]`),
  evaluated flags (`$q.stride_order`, `$q.packed`), `$q.is_runtime_pass_by_value` (its value arrives
  per execution rather than being baked into the graph, [RFC 0016](0016_RuntimePassByValueTensors.md)),
  the precomputed scalar `$q.value_f32` (explained below), and `$q.virtual` (an internal intermediate
  between matched nodes, not a graph input or output).
- **Graph:** structural facts and graph-level flags of the matched graph: `$graph.node_count` pins an
  exact match (the graph has exactly this many nodes), and `$graph.is_override_shape_enabled` is the
  graph's opt-in to execute-time override shapes. That token reports the graph's state; declining
  such a graph is not a criterion but the matcher's own `allow_override_shape` field, which defaults
  to `false` and gates a matcher out before its criteria run
  ([RFC 0018 A.1](0018_UniversalMatchDescriptor.md#a1-the-umd-descriptor-object)).
- **Attributes:** a matched op node's attributes, named by the node's pattern `id`: an SDPA node
  `{"id": "sdpa"}` exposes `$sdpa.attn_scale_value`, a conv node `{"id": "conv"}` exposes `$conv.dilation`.
  Only what the operation's schema declares an attribute is here: head size, batch, and head count
  are tensor extents, read positionally from the Tensor namespace, not attributes.
- **Kernel metadata:** `$kernel.<field>`, the values a kernel descriptor (UKD) supplies for the fields
  its engine's metadata schema (KMD) declares, such as tile and vector constants or the dtype it
  targets. These are also the fields the heuristic ranks on. A check binds a kernel to the graph with
  them, for example `divisible($q.dims[3], $kernel.tile_m)`. A `$kernel.*` field a shared matcher
  reads must exist in the engine's KMD; the loader checks this.
- **Device properties:** `$device.<field>` such as `$device.lds_size` or `$device.warp_size`, for a
  check like an LDS budget `<=($kernel.lds_per_block, $device.lds_size)`. The device facts hipDNN
  carries today are narrower than this vocabulary needs, so the device-property set is extended as
  part of this work. Each addition is an additive schema field, not a new interface.

A bare token used on its own is a truthiness check on a boolean field: a lone `"$q.packed"` in an
`and` list reads as "the tensor is packed", equivalent to `==($q.packed, true)`, so such a token is a
criterion, not a stray element. Asking whether an *optional* operand or field was supplied at all is
a different question, answered further down by `present`/`not_present`.

New fields are added to the schema and referenced the same way. The full field vocabulary and the
operand-property set (broadcast, alignment, sparse and ragged kinds) are in the engine follow-up
([RFC 0020](0020_UniversalEngineDescriptor.md)), which owns what matching publishes; the operator
set and the interpreter profile are in the expression-language follow-up
([Section 14.2](#142-follow-up-rfcs)).

**A prebuilt match is exact.** A prebuilt kernel solves one complete graph, so a matcher asserts
`$graph.node_count` to accept only a graph of exactly that size, marking each intermediate tensor
`virtual`. A single-op kernel checks `node_count == 1`; a fused Conv-Bias-ReLU kernel checks
`node_count == 3` with its two intermediates `virtual`. A `nodes` pattern already declines a graph
with any node it does not name
([RFC 0020 § 4.3.1](0020_UniversalEngineDescriptor.md#431-grammar)), so the count criterion is
needed on a `native` engine and restates the pattern on a `nodes` one. Shared checks, like the tile
matcher below, stay graph-shape-agnostic, so one such matcher composes into packs on either engine.
Matching a pattern inside a larger graph, with no fixed count, is the looser JIT / general-matching mode
([Section 9.3](#93-future-jit-and-normalized-providers)).

**Exactness runs to the kernel, not just the graph.** Node count and topology pin the *shape of the
graph*, but they say nothing about whether a given candidate kernel can serve it. A prebuilt kernel
typically bakes quantities into its binary: a dtype, a head size, sometimes a full sequence length. A
graph that satisfies the pack's graph-level gates may still disagree with what a particular kernel
baked. The rule therefore has a second half: **every quantity a kernel bakes must be a KMD field,
and the pack's matcher must pin it against the graph with a `$kernel.*` criterion.** These are the
clauses the matcher re-evaluates per candidate, turning one matcher plus a kernel vector into a
per-kernel applicability test.

Getting this wrong is a common, silent failure in a prebuilt system: a matcher that gates dtype only
as `in ["HALF", "BFLOAT16"]` accepts an fp16 graph and may hand it to a bf16 binary, which does not
fail outright, it just returns wrong numbers. A field missing from the KMD also cannot be pinned, so
two kernels differing only in an unmodelled baked constant collide on the catalog key. One case is
mechanical, so the loader performs it: a UKD whose source declares a baked constant with no
corresponding KMD field is a load error. That narrows the gap without closing it — it cannot see
which concrete instances a kernel pack ships, so a pack whose criteria leave a graph unserved, or
whose kernels overlap, is still the author's responsibility
([RFC 0018 §3](0018_UniversalMatchDescriptor.md#3-criteria-vocabulary)).

**The engine's pattern is the topology.** One pattern per engine means the topology is checked once,
structurally, before any criterion runs, and a matcher can only constrain what the pattern already
bound.

**Architecture is handled at pack selection, not as a runtime criterion, at least for AOT.** A pack
carries code objects for the arches it targets, so its per-architecture `kpack` manifest gates both
loadability and arch applicability, and no arch criterion runs at match time. A JIT pack that
generates per arch may instead reference arch as a `$device` field at match time; that path belongs
to the JIT follow-up.

The `conv.tile_fit` matcher shows the form, checking a conv's implicit-GEMM dims (products of the
dims the engine's pattern bound) against the kernel instance's tile constants (its `$kernel.*`
metadata):

```jsonc
// conv.tile_fit: implicit-GEMM M/N/K (products of the conv's bound dims) must divide the tile constants
{
  "version": "1.0",
  "id":   "a541565e-09eb-471b-8507-0e00f5bf75d7",
  "name": "conv.tile_fit",
  "scope": "kernel",   // reads $kernel.* tile constants, so a failure prunes only that candidate
  "criteria": {"and": [
    {"==": ["$y.rank", 4]},   // output is (n, out channels, out h, out w)
    {"==": ["$w.rank", 4]},   // weights are (out channels, in channels, filter h, filter w)
    {"divisible": [{"*": ["$y.dims[0]", "$y.dims[2]", "$y.dims[3]"]}, "$kernel.MPerBlock"]},  // GEMM M = output positions
    {"divisible": ["$y.dims[1]", "$kernel.NPerBlock"]},                                       // GEMM N = output channels
    {"divisible": [{"*": ["$w.dims[1]", "$w.dims[2]", "$w.dims[3]"]}, "$kernel.KPerBlock"]}   // GEMM K = reduction (C*Y*X)
  ]}
}
```

This is the broadly reusable kind of matcher. It names no opcode and no topology, reading only
`$kernel.*` tile constants and the `$w` and `$y` dims, so it composes into a pack on any engine
whose pattern publishes a conv's weight and output tensors under those names, fused or plain. A
matcher that reaches for a symbol only one engine binds is reusable only across that engine's packs
([Section 16](#16-risks)).

**Fusion ships day one, but only fusion matching.** An engine's pattern is a multi-node subgraph, so
one engine can match a fused op sequence, bind all its tensors at once, and hand it to a single UKD
(the fused case is below). A fused engine (a three-node Conv-Bias-ReLU pattern) and its unfused
counterpart (a one-node Conv pattern) are mutually exclusive **by engine**: a UED carries exactly
one `nodes` block, so a structurally different graph shape is a different engine. They never share a
candidate set, and nothing in the heuristic's ranking can compare a fused kernel against its
decomposed equivalent. The two already need their own metadata schema and heuristic, so the engine
boundary was implied before the pattern moved onto it. Whether to fuse is the host's decision, made
through ordinary engine selection; there is no fusion cost model anywhere in this design. Fusion is
distinct from composition, running one graph as several kernels, which goes the opposite direction
and is future work.

The engine below serves SDPA forward, its `nodes` binding the tensor tokens, and the matcher after
it constrains them:

```jsonc
{
  "version": "1.0",
  "id":   "5c9d1f38-2a74-4b60-8e13-c4f70b2d9a56",
  "name": "rocke:sdpa_fwd",
  "sort_kernel_catalog": {"default": "ae896b07-80cd-473c-b3f4-6a8892998519"},  // ranks the catalog over the symbols below
  "metadata":  "9ae0b215-32a7-49d1-96df-e9b05e1927ea",   // one KMD, supplying $kernel.*
  "graph_match": {
    "nodes": [
      {"kind": "op", "id": "sdpa", "op": "sdpa",
       "operands": {"q": "$q", "k": "$k", "v": "$v"}, "results": {"o": "$o"}}
    ]
  }
}
```

```jsonc
{
  "version": "1.0",
  "id":   "daef2dc6-647d-4c9e-b0e0-85402d2dc2bd",
  "name": "SDPA forward (d128, bf16) criteria",
  "scope": "kernel",   // reads $kernel.*, so a failure prunes only that candidate
  "criteria": {"and": [
    {"==":    ["$q.dtype", "$kernel.dtype"]},                   // the dtype this binary baked
    {"==":    ["$q.rank", 4]},                                  // (batch, heads, query positions, head size)
    {"==":    ["$q.stride_order", [3, 2, 1, 0]]}, "$q.packed",  // densely packed, head size fastest
    {"==":    ["$k.dtype", "$q.dtype"]},
    {"==":    ["$k.rank", 4]},                                  // (batch, heads, key positions, head size)
    {"==":    ["$v.dtype", "$q.dtype"]},
    {"==":    ["$v.rank", 4]},                                  // same axes as K
    {"==":    ["$k.dims[0]", "$q.dims[0]"]},                    // one batch across Q, K, V
    {"==":    ["$v.dims[0]", "$q.dims[0]"]},
    {"==":    ["$k.dims[1]", "$q.dims[1]"]},                    // one head count: no grouped-query attention
    {"==":    ["$v.dims[1]", "$q.dims[1]"]},
    {"==":    ["$v.dims[2]", "$k.dims[2]"]},                    // V carries the same key positions as K
    {"==":    ["$k.dims[3]", "$q.dims[3]"]},                    // one head size across Q, K, V
    {"==":    ["$v.dims[3]", "$q.dims[3]"]},
    {"==":    ["$q.dims[3]", "$kernel.head_size"]},             // head size is a tensor extent, not an attribute
    {"!":     ["$sdpa.causal_mask"]},                       // an unmasked graph, served by a
    {"!":     ["$sdpa.causal_mask_bottom_right"]},          // kernel built for no mask mode
    {"==":    ["$kernel.mask_mode", "none"]},
    {"==":    ["$graph.node_count", 1]}  // exact: this kernel is the whole graph
  ]}
}
```

Every graph `$`-token the criteria read, the tensors `$q`, `$k`, `$v` and the node `$sdpa`, is
something the engine's pattern published; that is the whole interface between the two descriptors,
and the loader checks it. `$kernel.dtype`, `$kernel.head_size`, and `$kernel.mask_mode` are the
other kind of token, fields the engine's KMD declares and each UKD supplies. They are what makes
this a *per-kernel* test: the matcher is re-evaluated once per distinct combination of them in the
catalog, pinning the graph's dtype, head size, and mask state against what each candidate baked.
Writing `128` or `"BFLOAT16"` as a literal here instead would state the whole pack's range in one
descriptor and let a graph reach a binary built for a different one
([RFC 0018 §3](0018_UniversalMatchDescriptor.md#3-criteria-vocabulary)).

Matching does double duty: it decides the kernel applies, and it binds the fields the launch will
use. A field is **declared** by the engine's pattern, **bound** when the graph matches, then
**used** in the dispatch formulas: `$q.dims[2]` binds here and feeds `ceil_div($q.dims[2], 16)`
there ([Section 6](#6-dispatch-and-workspace)). A formula can only reference fields the match
produces. A cross-tensor relation is an ordinary criterion over two bound references, and equality
gets no special treatment: equal head dim across Q, K, and V is `==($k.dims[3], $q.dims[3])`
beside its V counterpart, and GQA grouping, which is not an equality, is
`divisible($q.dims[1], $k.dims[1])`. Both forms are plain data over the fields the match binds.

![A live graph is matched against a declarative pattern, binding named variables](../images/ukd_criteria_match.svg)

**Variable-rank tensors.** Reading a dim by position presumes a rank, so a criterion that does it
pins one: `{"==": ["$x.rank", 4]}` beside `$x.dims[2]`. When rank varies (NCHW vs NCDHW), a
matcher either pins each rank it accepts, in its own criteria set, or reasons over `$x.rank` and
the dims the two ranks share. This is variable dims within one tensor, distinct from variadic
*operands*; a richer treatment of shape matching, including whether dims may be named at all, is
left to a future shape-matching RFC ([Section 14.2](#142-follow-up-rfcs)).

**No escape hatch inside an expression.** The operator set is closed: there is no registry,
namespace, or provider hook by which a criterion introduces an operation of its own, and an
unlisted operation key is refused at load. A check the operators cannot express, for example a
probe into a backing library's own support query whose logic lives in vendor code and cannot be
reduced to schema fields, is written as **native code standing beside the descriptor** rather than
inside it: the descriptor names a registered symbol, never inline code.

Native code beside a descriptor has **two roles, at two scopes**, and they are not interchangeable:

- A **native match** is the engine's, named by its UED's `graph_match.native`
  ([RFC 0020 § 4.5](0020_UniversalEngineDescriptor.md#45-the-native-arm-normative)). It runs at
  stage one, and it *produces* the binding: it either declines the graph or returns the bound
  tokens. It is one of the two `graph_match` arms; the `nodes` pattern is the other.
- A **native criterion** is a pack's, named by a UMD, and it runs at stage two as one of the
  pack's applicability checks. It *reads* the binding the engine's match produced and returns a
  verdict; it cannot add to the binding.

Both are a last resort rather than a routine tool: across the two families whose applicability was
validated for this design, MIOpen CK convolution and rocKE SDPA, neither needed a native
*criterion*, though both engines shipped so far use a native *match* while the declarative pattern
is unimplemented.

**Precomputed fields** sit between the built-ins and the native matcher: values the schema layer
derives once and exposes as ordinary tokens, so a matcher compares them instead of
re-deriving them. `$q.packed` and `$q.stride_order` are the layout examples, standing in for
`inferLayout`'s dense-stride arithmetic. `$q.stride_order` is indexed by logical dimension and
holds that dimension's stride rank: `0` is the fastest-varying (unit-stride) dimension and
`rank - 1` the slowest, so a rank-4 NHWC tensor over logical `(n, c, h, w)` is `[3, 0, 2, 1]`.
`$q.value_f32` is the other kind: a tensor's
compile-time `value` is a tagged union over eight differently-typed arms in the schema, and the
expression language has no discriminator syntax to unwrap one, so the schema layer coerces whichever
arm is set to `f32` once and publishes it as a single typed token, present only when the tensor
carries a compile-time value at all. A precomputed field is declared in the hipDNN schema like any
other field and versioned with it, so adding one is an additive schema change, not a per-pack
extension point. A file naming a predicate the provider does not ship fails to resolve, so the
registry is part of its published contract. The dispatch layer has an analogous native dispatch
handler ([Section 6](#6-dispatch-and-workspace)); together they form a graded ladder from declarative data,
to a named escape hatch for a step that needs real C++, to a full provider.

**Applicability is two cheap stages.** The engine's `graph_match` runs first, at most once per
engine per graph, and a graph it declines declines the engine outright, before any of its packs'
criteria are touched. The criteria run second, over the binding that pass produced, and they only
ever read it. A matcher that reads only
graph fields (Tensor/Graph/Attributes/Device) runs once for the whole graph (*run-once
memoization*). On failure it disqualifies every pack that lists it (*fail-prune*), so evaluating the
most-shared checks first (dtype, layout) prunes the candidate set fast. A matcher that also reads
`$kernel.*` is the same matcher re-evaluated once per distinct value of the `$kernel.*` fields it
reads, memoized on those, and disqualifies per kernel rather than per pack. The projection matters,
and so does its cardinality: a kernel's full metadata tuple is unique by construction, so memoizing
on the whole tuple would save nothing, while a matcher that reads one low-cardinality field
collapses an engine's whole catalog to that field's handful of distinct values. A shape-specialized
pack sits at the unhelpful end — pinning every baked quantity is exactly what this section requires
of it, so its projection is nearly the full tuple — and there the win is the catalog index the
projection keys rather than the cache hit
([RFC 0018 §8](0018_UniversalMatchDescriptor.md#8-the-matcher-compilation-indexing-and-caching)
sizes both on a shipped catalog). The loader already computes which `$kernel.*` fields each
matcher reads, so the memoization key is available with no extra work; a matcher naming native C++
has no expression to derive it from and declares the set instead
([RFC 0018 §6](0018_UniversalMatchDescriptor.md#6-the-native-matcher-escape-hatch)). Kernel-level
checks run only for kernels whose packs survived the graph-only pruning. Results are cached across
queries, and a kernel whose matchers all pass goes to the heuristic to be ranked.

**Arbitration is deterministic.** When several UKDs accept the same graph, the heuristic ranks them
and the top-scored kernel wins. Ties break in a fixed order: explicit `priority`, then the
descriptor's stable `id`, compared as raw bytes. That byte order carries no meaning; it is a
tie-break chosen for being stable across runs, load orders, and machines, not because a lower id is
better. When the decision falls to `id`, the provider logs the conflict to the warning log. A tie
is only a last resort while the tiers above it discriminate: an engine whose heuristic scores on an
axis its catalog holds constant sends nearly every graph to that byte order, which is a real
performance hazard rather than a rare one
([RFC 0018 §9](0018_UniversalMatchDescriptor.md#9-arbitration)).

**Optional operands and optional fields.** The engine's pattern marks an operand optional with a `?`
suffix, `"bias": "$bias?"`, binding it only when the graph supplies it. Whether something optional
was supplied is asked directly: `{"present": ["$bias"]}` and `{"not_present": ["$bias"]}`. Both
apply to an optional operand or an optional schema field alike, and both always evaluate, since
answering "was this supplied?" is their whole job. Both are n-ary over **one or more** references:
`{"present": ["$a", "$b"]}` asks that every listed reference was supplied, and the one-argument
form is the ordinary case, not a special case.

A criterion over an optional operand's *fields* behaves differently, and the level matters. A dtype
or layout check on an absent `$bias` yields *unknown* for that operand: the field reference has no
value to read. Unknown propagates through the enclosing expression rather than short-circuiting the
criterion, so an `or` with a definite-true arm is still true. What fails closed is the **root**: a
criteria expression whose root still holds unknown declines the match. That is what lets presence
checks and field checks compose. A pack that cannot serve a bias at all writes
`{"not_present": ["$bias"]}`. A pack that serves one only in a particular form writes the pair it
means:
```jsonc
{"or": [
  {"not_present": ["$bias"]},                                  // no bias: fine
  {"and": [{"present": ["$bias"]},                             // or a bias, but only bf16 and packed
           {"==": ["$bias.dtype", "BFLOAT16"]}, "$bias.packed"]}
]}
```

This is the `or` table doing the work: on a graph with no bias the second arm is unknown, the first
is definitely true, so the root is true and no unknown reaches it. Without a presence operator that
first arm cannot be written at all: a bare field check on an absent operand is unknown, the root
inherits it, and the criterion declines every graph that omits the bias. "Absent, or present and
constrained" collapses into "present and constrained". Presence is
also how a pack refuses a feature outright. The worked example later uses exactly this to decline 19
of the 20 optional operands its kernel does not implement, admitting only the 20th.

**Out of scope for v1.** General N-ary commutative matching, unbounded variadic operands, and
unbounded chains are deferred to the JIT follow-up. A prebuilt kernel encodes one fixed graph shape,
so bounded matching covers it.

**A fused match.** The same pattern form matches several ops as one fusable unit. This
Conv-Bias-ReLU engine's three-node pattern binds the chain and pins the exact graph: a match covers
the whole graph, so only these three ops match
([RFC 0020 § 4.3.1](0020_UniversalEngineDescriptor.md#431-grammar)). Both trailing nodes are
`pointwise`, so the matcher fixes their modes through each node's `operation` attribute, and it
requires `$conv_out` and `$bias_out` to be `virtual`, so those intermediates are absorbed into the
fused kernel and one UKD serves the whole chain as a single kernel.

```jsonc
{
  "version": "1.0",
  "id":   "6f1a0c93-84be-4d27-9c3a-70b5e2d81f44",
  "name": "rocke:conv_bias_relu",
  "sort_kernel_catalog": {"default": "b3d81a52-0c47-4f9e-8a16-2d7c5e0b943f"},
  "metadata":  "c07e4b31-95a2-4d68-b1fc-3e8a06d25b7c",
  "graph_match": {
    "nodes": [
      {"kind": "op", "id": "conv", "op": "convolution",
       "operands": {"x": "$x", "w": "$w"},              "results": {"y": "$conv_out"}},
      {"kind": "op", "id": "bias", "op": "pointwise",
       "operands": {"in_0": "$conv_out", "in_1": "$b"}, "results": {"out_0": "$bias_out"}},
      {"kind": "op", "id": "act",  "op": "pointwise",
       "operands": {"in_0": "$bias_out"},               "results": {"out_0": "$y"}}
    ]
  }
}
```

```jsonc
{
  "version": "1.0",
  "id":   "963e2d15-9293-4eca-b071-793eb0a47d60",
  "name": "Conv-Bias-ReLU (NHWC, f16) criteria",
  "scope": "graph",   // no $kernel.* token, so one failure prunes the whole pack
  "criteria": {"and": [
    {"in":    ["$x.dtype", ["FLOAT16"]]},
    {"==":    ["$x.stride_order", [3, 0, 2, 1]]}, "$x.packed",  // NHWC
    {"in":    ["$y.dtype", ["FLOAT16"]]},
    {"==":    ["$y.stride_order", [3, 0, 2, 1]]}, "$y.packed",  // NHWC
    {"==":    ["$y.rank", 4]},                    // (n, out channels, out h, out w)
    {"==":    ["$b.rank", 1]},                    // one element per output channel
    {"==":    ["$b.dims[0]", "$y.dims[1]"]},
    {"==":    ["$bias.operation", "ADD"]},        // the bias node adds
    {"==":    ["$act.operation", "RELU_FWD"]},    // the activation node is a ReLU
    "$conv_out.virtual",                // internal intermediate, absorbed by the fused kernel
    "$bias_out.virtual"
  ]}
}
```

Its bound `$y` dims feed the fused kernel's launch formulas the same way the single-op case does.

---

## 6. Dispatch and Workspace

The second hard problem is dispatching a matched kernel with no bespoke code. The dispatch ABI
lives in a **UDD (Universal Dispatch Descriptor)**, referenced by ID: one UDD per KDP, shared by
every child kernel. A UDD carries exactly one of two arms. The **declarative arm**, the subject of
this section, holds one or more **Launches**, each a dispatch step (grid, block, shared memory,
workspace, argument signature) that a kernel's source fills to run. The **native arm**,
`dispatch_symbol`, names a registered C++ dispatch handler instead (the escape hatch at the end of
this section). A single-kernel UDD has one Launch, written at the top level of the UDD as shown
below; a multi-launch UDD runs several in order ([§15.1](#151-several-kernels-for-one-operation)).
The launch ABI is written once, so every kernel in the pack inherits it; a kernel needing a
different one belongs in a different pack.

**One expression language**, shared with the criteria
([Section 5](#5-matching-the-ueds-pattern-and-the-umds-criteria)) and specified in its own
follow-up ([Section 14.2](#142-follow-up-rfcs)), describes grid, block, shared memory, and
workspace as formulas over the schema's declared fields. A UDD formula draws on the same five
namespaces as the criteria: tensor fields (a bound
operand's dims and attributes, `$q.*`), graph facts (`$graph.*`), node attributes (`$conv.*`,
`$sdpa.*`), kernel metadata (`$kernel.*`, the values this UKD supplies for fields its engine's
KMD declares), and device properties (`$device.*`). A safe interpreter evaluates each formula,
failing closed on an undeclared field or invalid operation and never executing arbitrary code, so
descriptors stay pure data.

The UED publishes the bound-symbol set, and it is the single source every consumer is checked
against: a UMD's criteria, its pack's UDD formulas, and the engine's own UHD `features_signature`. A
reference none of them can resolve is rejected at load rather than failing closed later on a live
graph. So the pairing of a pack's UDD with its engine is checkable at build and at drop-in load: a
UDD referencing a graph field the engine's pattern does not bind is rejected then, before it can
reach a live graph. Plan-time fail-closed is only a backstop.

The loader runs this check for each pairing of a declarative UDD with an engine
(`launchReferenceError` in `CompiledLaunch.hpp`) and drops the pack, with an error naming the
reference, the UDD, the engine and the pack, when it fails. It applies the rules the criteria
check applies ([RFC 0018 A.5](0018_UniversalMatchDescriptor.md#a5-compile-time-validation-normative)):
`$kernel.*` must name a field of the engine's KMD and `$device.*` a device property on every arm;
every other reference, and the `ref` of every `pointer`, `dim` and `stride` argument, must be
something a `nodes` pattern binds. A `native` match publishes no set before a graph arrives, so
those references are not checked against it, and an engine with no `graph_match` binds no tensor,
so a UDD with any `pointer`, `dim` or `stride` argument cannot pair with it.

```jsonc
{  // a UDD; every $q.* field below is one the pack's matcher bound (Section 5)
  "version": "1.0",
  "grid":  {"x": {"ceil_div": ["$q.dims[2]", 16]},  // one workgroup per tile of query positions
            "y": "$q.dims[1]", "z": "$q.dims[0]"},  // then per head, then per batch entry
  "block": {"x": 256, "y": 1, "z": 1},
  "shared_mem_bytes": 32768,                        // dynamic LDS per workgroup: on-chip launch config
  "workspace_bytes": {"*": [{"*": ["$q.dims[0]", "$q.dims[1]"]},  // global scratch (provider-allocated):
                           {"*": ["$q.dims[2]", 4]}]}             // batch * heads * query positions * 4
}
```

Workspace, when non-zero, is an expression in this same language, most commonly a sum of
dimension products (from the graph) times per-element byte rates (author constants), gated by
knobs or attributes where needed. A kernel whose scratch depends on a knob, such as a split-K GEMM
sizing its partials by the split factor, uses the full expression language, including ceil-div and
max, beyond the sum-of-products form. The workspace query is answered before a kernel is chosen,
so it is evaluated for each kernel the caller's knobs leave in the catalog and reported as the
maximum, satisfying hipDNN's existing workspace-size query generically. The formula is the
author's contract: the provider allocates what it reports and hands the kernel that scratch, so a
wrong formula is an author bug caught by testing and code review, not a runtime guard.

**Declarative argument binding** describes each kernel argument and where its value comes from, so
the generic launcher assembles the call directly from the matched graph:

```jsonc
{  // the same UDD, continued
  ...,
  "args_signature": [
    {"name": "Q",          "kind": "pointer", "source": {"from": "tensor", "ref": "$q"}},
    {"name": "seqlen_q",   "kind": "scalar", "type": "i64", "source": {"from": "dim",    "ref": "$q", "axis": 2}},
    {"name": "stride_q",   "kind": "scalar", "type": "i64", "source": {"from": "stride", "ref": "$q", "axis": 2}},
    {"name": "scale_log2", "kind": "scalar", "type": "f32",
       "source": {"from": "expr",                  // 1/sqrt(head size), converted to log2 units
                  "expr": {"*": [{"rsqrt": ["$q.dims[3]"]}, 1.4426950408889634]}}},
    {"name": "__workspace__", "kind": "workspace"}
  ]
}
```

Each argument has a `kind`. A `pointer` passes the device address of a bound tensor and reads
`{"from": "tensor", "ref": "$q"}`. A `scalar` is passed by value as its `type`, one of `i32`,
`u32`, `i64` and `f32`. It reads a dim or stride off a bound tensor,
`{"from": "dim" | "stride", "ref": "$q", "axis": i}`, or a computed formula,
`{"from": "expr", "expr": ...}`. A `workspace` passes the plan-allocated scratch and takes no
`source`. These name the same schema fields the criteria use: a `dim` source is the field
`$q.dims[2]`, an `expr` source is a formula in the same token language, and together they
describe the full kernel call as data, letting the launcher assemble it without per-kernel code.
In `dim` and `stride` sources, `ref` is a `$`-prefixed pattern variable and `axis` a
non-negative integer that selects a logical dimension, the same indexing `$q.dims` and
`$q.strides` use; `$q.stride_order[axis]` is that dimension's stride rank. Argument names are
non-empty and unique. They name the argument in diagnostics, and they must match the kernel's
parameter names where its packaged signature records them (see *Kernel sources and saved plans*
below). The arguments bind to the kernel's parameters in written order.

**Explicit kernarg offsets.** Not yet built. An argument entry that carries an `offset` is refused
as not supported yet; the written order alone places each argument.

**Attribute and `scalar` sources.** Not yet built. The loader refuses `{"from": "attribute"}` and
`{"from": "scalar"}` as not supported yet. An `expr` source can read any symbol the engine's match
publishes, a node attribute included, so a value baked into the graph is reachable today. A
scalar operand carries its value one of two ways
([RFC 0016](0016_RuntimePassByValueTensors.md)): baked into the graph at build time, or marked
`is_runtime_pass_by_value` and supplied per execution through the variant pack, where its entry
is a host pointer to the scalar. A `scalar` source resolves whenever its value exists. A baked
value folds into the packed argument buffer once at plan build; a runtime one is read from the
variant pack on each launch, through the same uid lookup the launcher already performs for every
tensor pointer. Arguments are packed per launch, so the runtime case costs a read, and the UDD
does not name which case it is getting. The argument's declared `type` governs: the launcher
coerces the supplied scalar to it, so a kernel taking an `f32` accepts any scalar operand hipDNN
can carry.

**Keys and arms.** `grid`, `block` and `args_signature` are required, with all three axes of
`grid` and of `block`; `args_signature` may be empty. `shared_mem_bytes` and `workspace_bytes`
are optional and default to 0. A formula is an expression object, a `$` reference or a number.
Any declarative key selects the declarative arm, and a UDD that also carries `dispatch_symbol`,
or carries neither, is refused, as is an unknown key. The loader compiles the arm when it reads
the file (`compileLaunch` in `CompiledLaunch.hpp`) and gives the UDD the reserved dispatch symbol
`hipdnn.declarative_launch`, which no authored `dispatch_symbol` may use or extend.

**Evaluation and failure.** Formulas evaluate over the symbols criteria read: the engine's
binding, `$graph.*`, `$kernel.*` (including `name[i]` of an `int_list` field) and `$device.*`,
where a device property the runtime does not report reads as null. The language computes in
double, so a value is an integer only when it is a whole number of magnitude at most 2^53. Each
value then meets the rule of its field:

| Field | Rule |
|---|---|
| `grid` and `block` axes | integer in [1, 2^32 − 1] |
| `shared_mem_bytes` | integer in [0, 2^32 − 1] |
| `workspace_bytes` | integer in [0, 2^53] |
| `i32` argument | integer in the int32 range |
| `u32` argument | integer in [0, 2^32 − 1] |
| `i64` argument | integer (magnitude at most 2^53) |
| `f32` argument | finite number within the float range, narrowed to float |

A number literal that breaks its rule is refused when the UDD is read. A formula that, for one
graph, yields null, a bool, a string, an array, or a value that breaks its rule throws
`HIPDNN_PLUGIN_STATUS_BAD_PARAM` naming the UDD and the field, and so does a `pointer` whose tensor
the binding holds no uid for. So does a launch that cannot run on the device or past the kernel's
own limits:

- grid times block on any axis above 2^32 − 1 work-items;
- on a gfx12, gfx12.5 or gfx13 device, a grid of more than 65536 workgroups on y or on z. The
  limit counts workgroups, not work-items. Code for those targets reads `blockIdx.y` and
  `blockIdx.z` as 16-bit workgroup ids (0 to 65535), and the runtime does not refuse a larger
  grid, so it would repeat ids and compute wrong results rather than fail. The device's
  `gcnArchName` decides the rule; every other architecture reads 32-bit ids and has only the
  work-item limit;
- a block of more than 1024 work-items, or of more than the kernel's `max_flat_workgroup_size`
  (its `__launch_bounds__`), which `hipModuleLaunchKernel` refuses;
- the kernel's static LDS (`group_segment_fixed_size`) plus `shared_mem_bytes` above the device's
  LDS per workgroup. HIP adds the two without checking the sum.

A device fact the device does not report is not checked. The kernel's two limits come from its
packaged source ([§7](#7-kernel-source)); a pack from a packager that predates them records
neither, and its launches are checked against the device's limits alone. The catalog resolves
the launch when it admits each kernel, so any of these failures drops that kernel for the
graph, as a failed matcher would, and an engine left with no kernel declines the graph
([§8.6](#86-the-base-path-invariant)). An admitted kernel's launch resolves again at plan build
for the same graph and device.

**Kernel sources and saved plans.** A declarative launch runs precompiled code: the state manager
drops, with an error, a kernel of a declarative pack whose source is `embedded_source`, or whose
packaged `signature` differs from the arguments in count, kind or size
(8 bytes for a pointer, the workspace and an `i64`; 4 for the other scalars). Where the packaged
signature records parameter names, each must equal the argument name written in the same position,
so a swapped pair of same-sized operands is refused; clang records no names for an `extern "C"`
kernel, whose arguments match on kind and size alone. `hkp_pack` turns
authored `hip`, `hsaco` and `rocke` sources into `kpack` entries, so every authored kind
qualifies. A saved plan stores the resolved launch, its geometry, sizes, argument values and the
kernel's two limits, as plain data under `hipdnn.declarative_launch.v1`, because the formulas are
data that can change independently of the saved code object. Restoring the plan re-evaluates
nothing and refuses a launch that does not fit. It checks the stored grid and block against the
work-item limits and the stored `max_flat_workgroup_size`, then checks the grid's workgroups per
axis and the static plus dynamic LDS against the device it loads on.

The generic launcher runs the same steps for every kernel: resolve the argument sources against the
bound variables, evaluate the grid/block/shared/workspace formulas, pack the arguments, load the
kernel's code object, and launch. The provider registers one dispatch handler under the reserved
symbol; it resolves the launch at plan build and holds the resolved values, so a launch only
maps tensor uids to device pointers.

![The generic dispatch dataflow: a bound symbol table feeds the UDD's formula evaluator and argument resolver](../images/ukd_dispatch_flow.svg)

**Per-kernel dispatch detail via `$kernel.*`.** A UDD is shared by every child kernel in a pack,
so any launch quantity varying per kernel rather than per graph is expressed through `$kernel.*`,
reading the metadata values that kernel supplies ([Section 4](#4-descriptor-formats)).

rocKE's CTA-geometry heuristics are a concrete instance of the case this answers. Today
`num_warps`, `block_m_per_warp`, and `tile_size` come from measured-threshold branching over the
problem shape: a decision tree of roughly ten gates, each selecting a **cohort**, a bucket of
problem shapes sharing one measured tuning configuration and an out-of-tree performance sweep
rather than a graph-dimension formula. A UKD vector replaces that branch tree: each measured
cohort becomes one distinct UKD with fixed KMD geometry, and the engine's UHD, trained on the same
sweep data, replaces the hand-written thresholds. Ranking the catalog picks the cohort; the
winning UKD's KMD values carry its geometry into the shared UDD's formulas. `$kernel.*` carries
fixed per-instance metadata no formula over graph dimensions can derive, matching how rocKE's own
dispatcher already marks `CompileSpec` block-size fields kernel-internal and excluded from
matching.

One UDD per pack holds within one kernel family, where the argument list is single-sourced across
every shape and dtype variant that family builds, but not across FMHA families: paged-KV,
split-KV decode, varlen, and unified-attention builders differ in tensor count (roughly two to
five) and argument shape (extra stride scalars, workspace pointers, presence or absence of Q or
O). This clarifies the existing pack boundary: a kernel whose ABI differs from its siblings
belongs in a different pack, with its own UDD.

**One UDD per KDP is the rule.** A pack generalizes its dispatch once and expresses anything
kernel-specific through per-kernel metadata and expressions over it, excluding both a per-UKD UDD
reference and a layered UKD-overrides-UDD-default precedence. Every launch quantity that varies
per kernel, geometry included, is a KMD field a formula reads. The boundary is argument
*presence*, not *value*: an `args_signature` entry can resolve its value conditionally, but the
entry list itself is fixed for the pack, so a kernel that adds or drops a whole argument slot has
a different ABI and belongs in a different pack.

**Two triggers, not one.** Argument-slot presence is the first: a kernel that adds or drops a
whole argument slot has a different ABI. The second is **formula shape**: two kernels whose
`grid`, `block`, or workspace formulas differ in *shape*, not merely in the substituted values,
also belong in different packs, because a UDD carries one formula per launch quantity and no
substitution reconciles two different shapes. A grid sized `ceil_div($q.dims[2], <tile>)` over
graph dimensions and a fixed one-dimensional grid whose extent is a per-kernel constant with no
graph dimension are two shapes, not two values, even with identical argument lists. The
[worked example](./examples/0017_UniversalKernelDescriptor_WorkedExample.md) uses this case: two cohorts
of one real kernel family, same five-argument ABI,
different grid shape, split across two KDPs sharing one matcher and one engine. Splitting costs
little, since a KDP's matcher, engine, heuristic, and metadata schema are all shared by ID.

This is distinct from one kernel needing several dispatches: a multi-launch pack, one UDD holding
several Launches over a single match, not two packs.

**When optional groups multiply, count the ABIs, not the options.** Some operations vary their
argument list over more than one independent choice at once. Batch normalization is the standard
case: whether it saves mean and variance, and whether it maintains running statistics, are
separate options, with a kernel for each of the four combinations, four argument lists, hence
four packs, one per ABI, sharing a matcher set and an engine. What counts is how many distinct
`args_signature` shapes ship, usually far fewer than the combinations the options could describe,
since most operations build only the combinations worth building. Where the shipped set is the
full cross-product and large enough that per-pack authoring stops paying, that signals the family
wants a generated pack set rather than hand-written ones.

```jsonc
{  // one UDD shared by a two-kernel pack; per-kernel geometry comes from $kernel.* metadata
  "version": "1.0",
  "id":     "05d68b90-04b9-44ff-b6bb-d442fd9b7e3e",
  "name":   "Example attention forward (tiled) dispatch",
  // num_warps, block_m_per_warp, tile_size are KMD fields this engine declares (Section 4);
  // each child UKD below fixes its own values for them.
  "grid":  {"x": {"ceil_div": ["$q.dims[2]",              // query positions
                                {"*": ["$kernel.num_warps", "$kernel.block_m_per_warp"]}]},
            "y": "$q.dims[1]", "z": "$q.dims[0]"},        // heads, batch
  "block": {"x": {"*": ["$device.warp_size", "$kernel.num_warps"]}, "y": 1, "z": 1},
  "shared_mem_bytes": {"*": [{"*": ["$kernel.num_warps", "$kernel.tile_size"]}, 4]}
}
```

```jsonc
// two child UKDs in the same pack, sharing the UDD above; each fixes its own $kernel.* values
"kernelDescriptors": [
  {"version": "1.0", "id": "861f0b5f-e638-4590-997b-e79ad854a591",
   "name": "Example attention forward (short seqlen, gfx950)", "kernel_source": { ... },
   "metadata": {"num_warps": 2, "block_m_per_warp": 32, "tile_size": 64}},
  {"version": "1.0", "id": "697c23ee-5c6f-4d6f-983f-3fe21531298e",
   "name": "Example attention forward (long seqlen, gfx950)", "kernel_source": { ... },
   "metadata": {"num_warps": 4, "block_m_per_warp": 16, "tile_size": 128}}
]
```

**Escape hatch: a native dispatch handler.** When declarative dispatch cannot express what a
kernel needs, for example a swizzled or data-dependent grid, host-side logic between launches,
several launches, or compile options chosen at plan build, a UDD names a registered native
dispatch handler instead of the declarative fields:

```jsonc
{"version": "1.0", "id": "...", "name": "...", "dispatch_symbol": "hipkernel.conv_fwd.dispatch"}  // a UDD
```

As with the native matcher, the descriptor carries only a symbol name, never inline code, and the
handler resolves from the provider-internal registry (`DispatchRegistry`, an
`IKernelDispatchHandler`). Because a native handler replaces the UDD's declarative fields, it owns
everything those fields would have provided, including workspace: `workspaceBytes` answers the
workspace query before a kernel is chosen and before any plan is built, because that is when
hipDNN asks, and `prepare` and `launch` build and run the plan. `workspaceBytes` is asked only
about kernels the catalog admitted, so a throw from it is a fault, never a decline: whatever its
status, it fails the workspace query and the workspace-limit filter. A kernel that cannot serve a
graph declines at a matcher. Matching and applicability still
happen declaratively through the engine's pattern and the pack's matchers, so only the launch
itself becomes C++. On the drop-in path a native dispatch handler must be a built-in registered
handler, subject to the source-trust rules for drop-in packages. An engine with kernel slots uses
native handlers that read the offset tokens, because declarative workspace arguments are not offset
past the shared region ([RFC 0021 § 6](0021_KernelSlots.md#6-shared-workspace-and-arguments)). The
packer refuses a slotted engine's pack whose UDD is declarative, and the state manager drops it.

---

## 7. Kernel Source

Authored `hip`, `hsaco`, and `rocke` sources are packed into kpack at build time. The runtime
loader (`DescriptorLoader.hpp`) accepts the kinds `embedded_source`, `kpack`, `hsaco_file`, and
`rocke_builder`. Only `embedded_source` and `kpack` have adapters; the loader rejects the other
two as not yet implemented. A runtime `kpack` source carries `toc_key`, `sha256`, and the
packager-read `signature`, in addition to `library` and `symbol`. A source the packager compiled
from rocKE IR also carries `identity` (UKD 1.2): a sha256 of what it handed the compiler, which the
generic engine's selector revision reads in place of `sha256` so that a compiler bump within one
LLVM flavor does not move it ([RFC 0019 §8.1](0019_UniversalHeuristicDescriptor.md#81-descriptor-versions-and-uhd-coupling)).
Every packaged source also carries `max_flat_workgroup_size` and `group_segment_fixed_size`
(UKD 1.2), which the packager reads from the kernel's entry in the code object's AMDGPU metadata
beside the signature: the most work-items one workgroup of the kernel may hold, and the LDS bytes
it allocates statically. The two come together or not at all; a declarative launch is checked
against them ([§6](#6-dispatch-and-workspace)).

A kernel source points at code through a small tagged union, the one piece unique to a UKD,
and fills a Launch slot in the pack's shared UDD to run. A single-kernel UKD supplies one
source; a multi-launch UKD supplies one per Launch. The initial variants (at runtime a `sources`
entry is a `kpack` source; authored entries are `rocke`, `hip` or `hsaco`, one kind per map,
[§15.1](#151-several-kernels-for-one-operation)):

```jsonc
"kernel_source": {
  "kind": "kpack" | "hsaco" | "hip" | "rocke",
  // kind-specific fields point at a compiled kernel, or say how to build one; each yields one loadable handle:
  // kpack:  {"library": "rocke_attn.kpack", "symbol": "sdpa_fwd_d128_bf16_gfx942"}
  //           a function symbol resolved from a packed multi-arch library artifact (build-time)
  // hsaco:  {"file": "sdpa_fwd_d128_bf16_gfx942.co", "symbol": "sdpa_fwd_d128_bf16_gfx942"}
  //           a prebuilt code object named relative to its descriptor, packed as-is into kpack at
  //           build time (Section 12); a runtime drop-in form is deferred (Section 9.1)
  // hip:    {"source": "sdpa_fwd.hip", "entry": "sdpa_fwd_kernel"}
  //           a HIP source file, compiled ahead of time and packaged (build-time; covers hipRTC too)
  // rocke:  {"source": "kernels/gfx942/attention_tiled_2d.py",
  //          "builder": "build_unified_attention_2d_tiled",
  //          "spec": {"head_size": 64, "block_size": 16, ...}}
  //           a rocKE builder plus the spec values for this one instance; the adapter runs the
  //           rocKE AOT build and packs the resulting code object (build-time, Section 9.1).
  //           The field names differ from the hip kind deliberately: `builder` is a FUNCTION
  //           name, not a symbol (the launch symbol is captured from the compiled artifact and
  //           must not be authored), and `source` is a dotted MODULE path resolved through the
  //           importable `kernels` package -- NOT a file under the source root. `spec` rather
  //           than `build` because the values are constructed into the builder's own spec
  //           dataclass, whose fields and validation belong to the builder.
}
```

The set is open. Every source, however authored, terminates in a single loadable kernel
handle, and each source kind reaches it through an adapter, so growing the set never adds a
new launcher or dispatch path. A `build`-carrying source kind is not a second heuristic
surface: its values are the fixed build parameters of one instance, chosen by the author,
and the same values reappear as that UKD's KMD metadata so selection and matching can read
them ([Section 9](#9-adapters-and-extensibility) covers the adapter model and the order
sources arrive).

---

## 8. End-to-End Flow

This section covers the runtime order: what loads, when, why, and where the result is kept.
Everything happens behind `IEngine` and `IPlan`, the contracts a hand-written engine already
implements, so this flow introduces no engine or plugin-ABI interface of its own. The two optional
exports of [Section 3](#3-how-it-works) sit outside it: enumeration serves the generation tooling, and
prediction serves selection, before the phases below begin.

**hipDNN enforces this order.** Four host calls arrive, and each one can only arrive after the
last:

| Phase | Host call | Asked of | Loads | Produces |
|---|---|---|---|---|
| Applicability | `IEngine::isApplicable` | every loaded engine | UED and its `graph_match`, KMD, KDPs, UMDs, UKD metadata | the engine's binding, and over it the **catalog**, plus the **bound token state**: every `$`-prefixed value the match published, read alongside `$kernel.*` and `$device.*` |
| Knob query (optional) | `IEngine::getDetails` | engines the caller asks about | UHD | a **ranked** catalog, so knob value sets and defaults |
| Workspace | `IEngine::getMaxWorkspaceSize` | candidate engines | UDD | a byte count |
| Plan build | `IEngine::initializeExecutionContext` | the selected engine only | kernel sources | the plan |

A knob query cannot precede applicability. The engine id a caller passes came from the list hipDNN's
engine-selection heuristic ranked after calling `isApplicable` on every engine, and finalizing the
engine descriptor re-checks that id against the applicable set before requesting details. Every phase
therefore reads what the phase before it cached, and each descriptor kind loads exactly once, at the
first phase that needs it.

### 8.1 Applicability, Once Per Engine

**1. The host asks whether this engine can serve the graph.**
`IEngine::isApplicable(handle, opGraph)`. The provider receives the graph; the handle identifies
the device the answer is for.

**2. Check the cache.** Look up `(engine id, graph content, graph-level fields, tensor uids, device
id)` and, on a hit, return the cached verdict.
*Why this key:* the graph content, its graph-level fields and tensor uids, and the device describe
the problem, and the engine id says whose answer it is. The catalog is per-engine, so a key without
it would let one engine's catalog answer for another in the same provider. The handle is absent from
the key because the caller may swap it between calls.

**The graph content is a `GraphContentKey` over the serialized graph.** It folds the nodes, their
attributes, the tensors' types, shapes and values, and operand wiring, and drops names, the graph id,
and the other fields `graph.fbs` marks `(cache_ignore)`, so two structurally identical graphs built
separately share an entry. Equality is exact: the hash only narrows the lookup, and a
structural comparison of the retained bytes decides the match, so which catalog this is never rests
on a probability. The cost is one verified copy of the serialized bytes and one hash per lookup, on
a call that arrives a few times per engine per graph; a lookup builds the key once and carries it
through. Each cached catalog also retains its key's copy, so the cache holds up to its capacity
(256 per engine) of serialized graphs. A graph that supplies no serialized bytes has
no content key; its catalog is rematched on every call and never cached.

**Tensor uids are part of the key because the bound token state carries them.** The content key
compares tensor references by their ordinal in `Graph.tensors`, so it treats a graph whose uids were
renumbered as the same graph. A `graph_match`, however, publishes raw tensor uids into the bound token
state, and the dispatch binds variant-pack buffers through them. Keying on content alone would hand a
renumbered graph the uids of the graph that populated the entry. The key therefore also carries the
ordered list of `Graph.tensors[i].uid`: a rebuild of the same problem that assigns the same uids hits,
and a renumbered graph misses and rematches.

**The graph-level fields the content key drops are part of the key because a matcher can read
them.** The content key's `(cache_ignore)` set suits a measurement cache, which asks whether a
kernel timing carries over; the graph-level default data types, `preferred_engine_id`,
`is_override_shape_enabled`, and `min_required_engine_api_version` do not change that. The
catalog asks a different question: whether a verdict and its bound token state carry over, and
those depend on anything a matcher reads. `$graph.is_override_shape_enabled` is a matcher token,
so keying on content alone would let whichever of two otherwise identical graphs matched first
decide for the other, override shapes on or off. The key therefore carries every `(cache_ignore)`
field of `Graph` except `name` and `id`, exactly as stamped: an absent
`min_required_engine_api_version` is distinct from an explicit baseline. The name and id stay out
because no matcher reads them.

The graph id is not the key. It identifies a graph *object*, not its *content*: two structurally
identical graphs built separately carry different ids, so an id key would rematch every rebuild of
the same problem, which is the reuse this cache exists to provide.

**3. Resolve this engine's descriptor and load its metadata schema.** The engine descriptor
(**UED**) gives the engine identity, the `graph_match` its kernels are bound by, the metadata
fields it exposes as knobs, and the ids of its metadata schema (**KMD**) and, when it ships one,
its heuristic (**UHD**). The declarative pattern compiles, or the native symbol resolves, at
registration rather than here, so an unresolvable name is already a load error
([RFC 0020 § 12](0020_UniversalEngineDescriptor.md#12-engine-registration)). The metadata schema
loads with the descriptor, because its fields key the catalog and name the `$kernel.*` references
the matchers validate. The heuristic is named but **not** loaded; nothing ranks yet.
*Stored:* the parsed engine descriptor, its resolved `graph_match`, and the metadata schema, in the
provider's descriptor cache, reused by every later graph.

**4. Resolve the kernel packs that name this engine, and apply the arch gate.** Each pack (**KDP**)
contributes a matcher set, one dispatch-descriptor (**UDD**) id, and a kernel vector with each
kernel's metadata values. A pack whose `arch` list excludes this device is dropped here. The
dispatch descriptor is named but **not** loaded; nothing dispatches yet.

*Arch tiers.* For one device, each kernel sits in one tier: an explicit arch id (e.g. `gfx1151`)
outranks an LLVM generic target containing the device (e.g. `gfx11-generic`), which outranks an
empty `arch` (unrestricted). When kernels sharing one metadata tuple are admitted for the device,
the loader keeps the one in the best tier, so the tuple stays unique in the catalog. Two kernels
with the same tuple in the *same* tier on a device (two explicit lists naming `gfx1151`, two
generics sharing a member, two empty-`arch` kernels) are an identical definition with no basis to
pick one, and the collision is an error. A family may ship a generic-target
build for portability and a member-specialized build with identical metadata; the specialized build
is expected to be better tuned for its device, so it wins there, and the generic remains the
fallback on the other members. The same ranking picks which arch key of one kernel's archive is
loaded: explicit before generic.

*Stored:* the parsed packs, matchers, and kernel metadata, in the same descriptor cache.

**5. Run the engine's `graph_match`, lazily, on the first pack that cleared the gate.** It either
declines the graph — the engine is inapplicable here, with no criteria evaluated and an empty
catalog — or publishes the bound symbol table every later step reads. It is the **only** producer
of that table. The match runs at most once per (graph, device) and every surviving pack reads the
same binding, so an engine whose packs are all arch-excluded never runs it at all: there is no
device it could serve, so walking the graph could only reach the same answer more slowly.
*Stored:* the binding, cached per graph and device.

**6. Evaluate each pack's criteria over that binding, in pruning order.** Graph-level matchers
first, the ones reading only `$graph.*`, node-attribute, and tensor fields; per-kernel matchers,
the ones reading `$kernel.*`, last. A graph-level failure disqualifies every kernel in every pack
that lists that matcher, so the broadly shared checks prune before the per-kernel pass runs. A
criterion reads the binding and never adds to it.
*Produces two things, cached together under the applicability key:* the **catalog**, the kernels
whose full matcher set passed and, under a declarative UDD, whose launch resolved for this graph
and device ([§6](#6-dispatch-and-workspace)), keyed by each kernel's metadata value tuple; and the
**bound token state**, the match's binding read alongside the `$kernel.*` and `$device.*` values
the criteria resolved.

**7. Return.** True if and only if the catalog is non-empty: applicability is whether any kernel
survived matching. For an engine with kernel slots, every slot's catalog must be non-empty
([RFC 0021 § 3](0021_KernelSlots.md#3-the-slot-model)).

### 8.2 Selection, By hipDNN

**8. hipDNN picks the engine.** Its existing engine-selection heuristic, unchanged by this
proposal, decides among the engines that answered true. An engine that answered true but was not
selected does no further work.

### 8.3 Knobs, If The Caller Asks

**9. Rank the catalog to answer a knob query.** `IEngine::getDetails(handle, opGraph, out)` arrives
for an engine the caller is inspecting. Read the cached catalog and bound token state, load this
engine's heuristic, and score the catalog. A knob reports two things and the ranked catalog
supplies both: the **value set** is the distinct values that field takes across the catalog, the
**default** is the value the top-ranked kernel carries.
*Why the heuristic loads here:* this is the first call that needs an order rather than a membership
test.
*Stored:* the ranked catalog, cached with the catalog it came from, so a repeated query is a lookup
and the plan build reuses it.

This phase is optional: a caller enumerating its options queries knobs for every ranked engine id,
not only the winner's, so the heuristic may load for an engine that is never selected.

### 8.4 Workspace

**10. Report the workspace requirement.** `IEngine::getMaxWorkspaceSize(handle, opGraph, engineConfig)`
arrives with no execution context, so in general no kernel has been chosen yet. Apply whatever knob
filter the config carries, load the dispatch descriptor of each surviving kernel's pack, and
evaluate its workspace requirement over the cached bound token state: `workspace_bytes`, or for a
multi-launch program the sum of its intermediates and each Launch's own scratch
([Section 15.3](#153-intermediate-buffers)). Report the **maximum** across survivors. (For an engine
with kernel slots, the shared region plus the largest slot scratch;
[RFC 0021 § 6](0021_KernelSlots.md#6-shared-workspace-and-arguments).)
*Why the dispatch descriptor loads here:* workspace is the first question whose answer is a
dispatch property.
*Stored:* the parsed dispatch descriptors, in the descriptor cache; the plan build reuses them.

The maximum suffices because the buffer is reused, not partitioned: kernels launch one at a time on
one stream, so a candidate's scratch is live only while it runs. That holds under measurement too,
where the plan holds several candidates loaded at once but samples them one after another. A kernel
needing less over-allocates, which is accepted.

A workspace **limit** exposed as a knob follows the ordinary rule: default from the ranked winner,
range `[min, max]` across the catalog.

### 8.5 Plan Build and Execute, Selected Engine Only

**11. Choose the kernel.** `IEngine::initializeExecutionContext` arrives. Read the cached catalog,
bound token state, and ranked order. With no knobs set the kernel is the top-ranked one; with knobs
set, filter the catalog to the kernels whose metadata values match every setting and take the
highest-ranked survivor. If a knob query never ran, the heuristic loads here.

**12. Build the plan.** The engine's one plan builder produces a plan for the kernels it needs to
be able to launch, loading each one's `kernel_source` (for a multi-launch kernel, each launch's
`sources` entry, loaded by the pack's native handler) and evaluating its pack's dispatch grid,
block, shared-memory, and argument formulas over the bound token state from matching. Ordinarily
that is the single chosen kernel; under measurement it is the candidates being sampled, prepared
the same way in the same plan. Candidates can come from different packs, so a plan may hold several
dispatch descriptors, each bound to the kernels from its own pack.
*Stored:* the resulting plan, held by the execution context. Nothing is re-matched and nothing is
re-scanned; every decision was made before this step.

**13. Execute.** `IPlan::execute(handle, deviceBuffers, numDeviceBuffers, workspace)`. hipDNN passes
a flat array pairing each tensor uid with a device pointer, built from the caller's variant pack,
and the launcher resolves each dispatch argument against it by uid.

### 8.6 The Base-Path Invariant

**Accept implies a launchable kernel.** Returning true from `isApplicable` means at least one
kernel passed every matcher in some pack and, under a declarative UDD, resolved its launch for the
graph. It is a promise the engine keeps for the rest of the
flow. Applicability is the only stage where declining is free: an empty catalog answers false, and
hipDNN moves on to the next engine having lost nothing.

After that the promise is binding. hipDNN has already chosen this engine on the strength of it, so
a later failure (a heuristic that ranks nothing, a source that fails to resolve, a descriptor that
fails validation, a resource or device error, an internal error) is not a legal way to decline and,
over a stable inventory (scoped below), is a bug in the engine. The catalog is settled during
applicability and every later stage is a read, so there is nothing an engine can legitimately learn
late. Producing no launchable kernel after accepting is a bug, not a legal outcome. For a multi-launch kernel
([§15.1](#151-several-kernels-for-one-operation)) that includes the launch set: a kernel whose
launch names differ from those its pack's handler declares is dropped when the catalog is built,
never accepted. Likewise a kernel whose declarative launch does not resolve for the graph
([§6](#6-dispatch-and-workspace)) is dropped when the catalog is built. For an engine with kernel
slots, accepting promises a launchable kernel in every
slot. The same invariant applies to a composite's mandatory
stage.

The frontend nevertheless tolerates an engine that breaks the promise. The default
`build_plans` finalizes the active plan, and when that fails for any reason it logs a WARN naming
the engine and the failure and tries the other ranked plans, scanning from the top of the list, so
a faulty engine does not take down a graph another engine can run. Each plan that fails logs its
own WARN. When no plan builds, the call returns `GRAPH_EXECUTION_PLAN_CREATION_FAILED` with every
attempted engine's failure in the message. This is a safety net, not a way to decline after
applicability: it does not relax the invariant, and declining is returning false from
`isApplicable`.

The invariant is scoped to a stable inventory, which is the one thing the engine does not control.
A drop-in pack may be deleted between the applicability that accepted it and the plan build that
needs it, and a kernel's source is not loaded until that plan build. Inventory mutation is
therefore a legal cause of a failed plan build rather than a bug, and it is reported as such. It is
not a silent wrong answer: the generation counter below retires the cached verdict, so the next
query re-decides against the inventory that exists.

**The cache is provider-owned and keyed on the problem, not the caller.** hipDNN caches none of
this itself, so the provider keeps its own, keyed on the graph content, graph-level fields, tensor
uids, and device that describe the problem (§8.1).

**Nothing is keyed on the handle.** A handle is a caller-side object that can be swapped, rebound
to another device, or destroyed while a plan built through it is still in use, so keying on it
would tie cached work to a lifetime that has nothing to do with the work's validity. The provider
reads the device from whichever handle a call carries and keys on that; two handles on the same
device share a cache entry, and one handle rebound to a different device does not.

**The cache lives on the provider's shared container, not on an engine.** An engine is expected to
be stateless, with per-execution state held on an execution context, and the same plan may execute
concurrently from several threads. This state belongs on the container the provider already shares
across handles; reaching it through a handle works even when a call receives that handle by const
reference, since the container is shared, not owned by the handle. Access is synchronized, and a
hit on the applicability path takes no more than a short read-side lock.

**Descriptor inventory is part of the key.** A drop-in pack can appear or disappear while the
process runs, so the provider keeps a generation counter that advances whenever a discovery scan
changes the inventory and folds it into the key. Entries from a prior generation become
unreachable, so a newly dropped-in kernel is picked up even for a graph shape the process has
already seen.

**A scan is not triggered by an applicability query.** Rescanning the drop-in directory on every
`isApplicable` would put filesystem work on the hot path of a call that arrives once per engine
per graph, so a cached verdict is accepted against the generation current when the query arrives,
not against a freshly taken inventory. Discovery runs at provider startup and on the explicit
rescan trigger the drop-in loader defines; the counter records what that scan found. The
consequence worth stating plainly: a pack dropped in after a graph has already been decided is
not seen by that cached verdict until a scan advances the generation. The supported usage is
therefore to stage drop-in packs before the process starts and leave the directory alone while it
runs, which is what the user documentation will say when the feature ships. Mutating the
directory mid-run stays safe, never a wrong answer, because the generation retires the stale
verdict and the invariant above already makes a vanished pack a legal plan-build failure rather
than a bug; it is simply not guaranteed to be observed promptly. The
scan trigger and its exact timing belong to the drop-in packaging follow-up RFC
([Section 14.2](#142-follow-up-rfcs)).

The cache is LRU with a bounded entry count, sized generously because entries hold ids and bound
field values, not kernels or graphs. Eviction costs a rematch, never a wrong answer.

---

## 9. Adapters and Extensibility

Two of the descriptors are open-ended: a kernel source can be authored many ways, and a heuristic
descriptor can carry many kinds of selection model. Both reach their content through **adapters**,
each covering one authoring form: a loadable kernel module for a source, or a scorer for a
heuristic. Anything with an adapter is a supported target, and the set of adapters grows over
time.

Adapters come in two delivery classes, which decides where a target is available:

- **Build-only.** The adapter needs dependencies unavailable in the shipped runtime (for example a
  DSL's compiler or toolchain), so it runs at build time (AOT) and emits a prebuilt artifact; the
  runtime never needs the dependency.
- **Build and runtime drop-in.** The adapter is self-contained enough to run at load too, so its
  targets work on the drop-in path as well as AOT.

![Adapters extend kernel sources and heuristics, in build-only and build-and-runtime delivery classes](../images/ukd_adapters.svg)

### 9.1 Kernel-Source Adapters

The source variants of [Section 7](#7-kernel-source) are the first built-in adapters: `kpack` ships
prebuilt; `hsaco` is a build-time input that needs no producer and is packed into `kpack`; and
`hip` and `rocke` are build-only adapters since each needs its compiler or build to lower its
source to a code object ahead of time. A runtime drop-in of `hsaco` remains future work.
Adding a new authoring tool means adding one adapter that lowers its form to a code object, never a
new launcher or dispatch path: a DSL with its own compiler is typically build-only, and a
self-contained generator can be build-and-runtime.
Runtime JIT of source is a future direction (Section 9.3 below).

The rocKE prototype ([PR #9207](https://github.com/ROCm/rocm-libraries/pull/9207)) is the first
concrete case, the **build-only** `rocke` source kind. A rocKE kernel is a Python builder that
emits IR from a frozen spec, so the adapter takes the builder (`source` plus `entry`) and the
`build` values for one instance, calls it, runs the rocKE AOT compile, and packs the resulting
code object. Every kernel descriptor in a pack names the same builder and differs only in its
`build` values, so the pack's kernel vector *is* the AOT build list: what gets compiled is derived
from the descriptors instead of tracked beside them.

### 9.2 Heuristic Adapters

Heuristic descriptors extend the same way: a heuristic names an `adapter`, and that adapter interprets
its content into a scorer ([RFC 0019 §4.2](0019_UniversalHeuristicDescriptor.md#42-adapter-summary)).
The default adapter is a GBDT tree table shipped as data (`tree_data`), such as an exported LightGBM
model; alongside it, a **custom heuristic library** adapter (`custom_library`) satisfies a small C-API,
so a provider can supply a bespoke selector
without a model file. Further adapters extend what a heuristic can reference (other model formats,
or plain file types such as a static CSV lookup or a fixed static order) without changing the
spec. A heuristic runs at selection time, so its adapter is always build-and-runtime, never
build-only.

**Every adapter presents the same shape: score one kernel, given the problem.** A scorer receives
one kernel's metadata plus the graph and device features and returns a number; the engine calls it
once per catalog entry and sorts. It never receives the catalog, so it cannot normalize across
candidates, rank one kernel relative to another, or otherwise depend on which other kernels happen
to be present. That is what keeps knob filtering and ranking consistent: a subset of the catalog
scores exactly as it did in the whole, so the kernel a knob selects is the kernel the reported
default named. The property is structural, not advisory: the failure it prevents, a reported
default that a knob setting then contradicts, is silent and would surface to a user rather than to
the author who caused it.

Config in, ranked order out is the only shape offered now. It is not the last one: a future
selector may want to reason over the candidate set as a whole, for instance to spread a choice
across a batch or to rank by a criterion that is only meaningful relatively. Admitting one means
giving up that consistency, so it needs its own treatment of what a knob-filtered query
then means; that design is deferred to the heuristic follow-up.

### 9.3 Future: JIT and Normalized Providers

JIT is deferred to its **own deeper follow-up RFC**; only its shape is sketched here. The same
pieces built for this AOT ingestor (the match, dispatch, heuristic, and engine descriptors, and
the source/adapter model) carry over to JIT with no new *dispatch or engine* vocabulary: the
launch and selection machinery is unchanged. A kernel source already gives a clear path: at build
time (or, for supported runtime sources, at load) convert the authored source into a launchable
kernel module. A JIT source uses the same seam, except it either names custom functions to call
(like the escape hatches used for matching and dispatch) instead of lowering straight to a module,
or ties to a specific JIT definition and the system that runs it. Two things grow in the JIT
follow-up: the matcher gains the general-pattern extensions below, and a generated kernel's
metadata describes the space of variants it can emit instead of one fixed build, so the heuristic
ranks over that space.

![JIT reuses the whole KDP; only a UKD's kernel source swaps](../images/ukd_jit_seam.svg)

Because JIT is bound to a JIT engine and its source technology, it belongs in the **provider
SDK**: each provider reuses this same descriptor system to describe its own provider matches, so a
JIT source may be custom function sources, a kernel-authoring framework such as rocKE, or a DSL.
JIT sources need their own extensible adapters to register and describe them; for rocKE, a
template spec plus a builder maps the matched graph's details onto the final spec and build, which
is complex enough to warrant the dedicated follow-up.

The matcher's general-pattern extensions land here too: general matching is useful only once a
kernel can be generated for whatever was matched.

Longer term, some providers normalize onto this system: AOT sources become kernel packs, a C-API
provider becomes a custom JIT version, future fusions are ingested the same way, and the model is
expressive enough to describe compositions *within* a provider, where support is extended through
composition instead of a hand-fused kernel. This is not every provider's destination: MIOpen and
hipBLASLt keep their own internal kernel selection behind their existing C-API and are not
expected to converge onto this system. Comparison against descriptor-backed engines happens at the
engine-selection level instead of folding into a heuristic. This RFC describes a new ingestion
path for engines that want one, not a replacement mandate: its focus is giving kernel authors a
generic, self-serve recipe for delivering their kernels through hipDNN.

---

## 10. Observability and Diagnostics

A data-driven provider needs more diagnostic surface than hand-written code, not less. When a
kernel is a dropped-in file, an operator must see why one was not selected or not loaded, why one
winner beat another, and where time went. Because selection and launch are data-driven, they are
inspectable, so this design treats tooling as a first-class deliverable.
The provider surfaces:

- **A resolved-plan view**: the chosen kernel, its bound variables, and the concrete grid, block,
  and workspace values.
- **A why-not and arbitration trace**, in the two stages matching runs in: whether the engine's
  pattern matched the graph at all, which prunes every pack at once when it did not, and then which
  named criterion of which matcher was false for a pack that survived it, how the heuristic scored
  the kernels that matched, and where a tie fell to `priority` or stable `id`.
- **Load and compile diagnostics**: which descriptors were discovered, which were quarantined and
  why, and the wall-time that descriptor discovery, loading, and any JIT compilation took, using
  the same instrumentation the provider applies elsewhere. Because loading is on demand, that cost
  lands on the queries that first touch a descriptor rather than at startup: an operator on a
  machine with many dropped-in kernels can see which query paid for what, and what an inventory
  revalidation cost.
- **Load-time validation**: each descriptor is checked when first loaded, and a failure names the
  descriptor, the field, and the reason. The checks include expression syntax (balanced tree,
  known operators, right arity); token references that resolve (every `$`-field is declared in the
  schema, every graph token resolves against the set the engine's pattern publishes, and every
  `$kernel.*` a matcher or dispatch formula reads exists in the engine's metadata schema);
  cross-descriptor references that resolve (a pack's `engine`, `matchers`, and `dispatch`; an
  engine descriptor's heuristic roles and `metadata`); dispatch formulas that reference only fields the
  engine's pattern binds; and launch slots that every referenced kernel source fills. Where
  a code object exposes its kernarg layout, the dispatch descriptor's argument signature is checked
  against it, catching an ABI mismatch here rather than at a corrupted launch. An unbound token, an
  unknown operator, or a dangling reference is therefore a clear error that quarantines the
  offending descriptor at load time, never a runtime surprise.
- **Pair validation**: a matcher does not name its engine, so the reference check above is per
  `(UMD, UED)` pair, run and cached for each pack that binds the two. A criterion reading a symbol
  a given engine's pattern does not publish is a load error naming the matcher, the engine, the
  token, and the pack that paired them, because that same matcher may be perfectly valid on another
  engine. Criteria reading only `$kernel.*`, `$device.*`, and `$graph.*` clear every pairing.
- **Duplicate kernel keys**: a kernel whose completed metadata tuple collides with one already
  admitted to the engine is logged as an error and dropped, naming both ids and the tuple they
  share. Only the colliding kernel is dropped; the rest of its pack loads. Because the key is
  engine-wide, a collision can span two packs that were each valid alone, so the diagnostic names
  the pack as well as the kernel. In a slotted engine a collision is per slot, and a kernel id
  belongs to one slot.
- **Dormant versus ranked kernels**: each kernel in an engine is reported as ranked, meaning the
  engine's heuristic was trained on a catalog containing it, or dormant, meaning it is catalogued
  and measurable but the model cannot yet select it ([Section 16](#16-risks)). Without this an
  author has no way to distinguish a kernel waiting on a retrain from one the retrain already
  covered, and the two call for opposite fixes.
- **Operator opt-out**: an engine can be disabled at runtime by id or name through the
  `HIPDNN_DISABLE_ENGINES` environment variable (a comma-separated, whitespace-trimmed list of ids or
  names; unmatched entries are skipped silently), removing a problematic engine from selection without
  rebuilding or deleting files. Disabling an individual kernel pack (`HIPDNN_DISABLE_KDPS`) or a single
  kernel (`HIPDNN_DISABLE_UKDS`) is not yet built. The three levels would form a
  coherent ladder from coarsest to finest: engine, then pack, then individual kernel. Pulling one
  misbehaving kernel is the most common production hotfix, and no mechanism reaches that
  granularity today: editing a shared matcher to exclude one kernel breaks every other pack that
  references it, the engine and pack level disables over-block healthy sibling kernels, removing
  the kernel outright means an AOT redeploy, and a drop-in kernel source can only add a kernel,
  never remove one at runtime. Disabling a kernel carries a risk: a shared matcher written around
  the kernel set it was meant to cover may no longer be correct once one of those kernels is
  excluded, leaving the engine over-claiming applicability for cases the matcher no longer serves.
  The option is provided with that risk stated. Excluding a kernel this way does not mutate the
  metadata schema, so it never triggers a heuristic retrain; the heuristic ranks over a smaller
  catalog. Disabled descriptors of all three kinds are reported in the load diagnostics like any
  other exclusion.

- **Knob-flow visibility**: a knob's path from input to effect is observable at every step, since
  static ownership ([`ukd_concepts.svg`](../images/ukd_concepts.svg)) does not show configuration
  flow. The load and why-not diagnostics report the metadata field each knob names, the value set
  the catalog left it, which catalog entries its value filtered out, and what the heuristic then
  ranked. A knob naming a field the metadata schema does not declare is a load error, reported like
  any other validation failure.

These make a descriptor-backed kernel as debuggable as hand-written C++ and let an operator trust
a system whose behavior lives in data. [Section 11](#11-tooling) covers the tooling authors and
operators use to work with these descriptors.

---

## 11. Tooling

The authoring and validation tools are:

- `tools/IngestorGenerator` generates KMD, UED, UMD, UHD, UDD, and KDP JSON and native stubs from
  YAML. `tools/IngestorGenerator/ValidateDescriptors.cpp` validates descriptor sets.
- The agentic authoring skill is `tools/ai/skills/hipdnn-ingestor-engine`.
- The packaging tools are in `dnn-providers/hip-kernel-provider/descriptor-packaging`.

The descriptor formats in this document are the base representation: precise, diffable, and
machine-checkable, but low-level. Tooling grows around the format during rollout to handle
hand-writing, reviewing, and validating descriptors at scale, and much of it is expected to be
agentic: agent-driven skills that build and check descriptors from intent. Agentic authoring is a
committed first step; the specific tools in the other categories below are added as the need
becomes concrete.

- **Agentic skills**: agent-driven workflows that turn a kernel and its intent into a correct kernel
  pack, and that help validate and inspect descriptors conversationally, so an author does not
  hand-assemble descriptor files. An authoring skill is the first tool built, with further skills
  following for the categories below.
- **Heuristic retraining**: the pipeline that takes an engine's catalog and its measurements and
  produces the heuristic descriptor the engine ships. This is what promotes a newly added kernel
  from measurable to selected, so it sits on the critical path for adding a kernel. It is built to
  be self-serve: an author retrains their own engine's heuristic instead of filing a request.
- **Authoring**: generators that emit descriptors from higher-level inputs (an existing kernel's build
  config, a template, or an interactive definition) and mint their ids, so an author does not assemble
  descriptor files by hand.
- **Validation**: a linter and schema checker that runs the load-time checks
  ([Section 10](#10-observability-and-diagnostics)) offline, plus deeper checks such as criteria
  satisfiability, dispatch-to-ABI agreement, and metadata/heuristic feature-signature consistency,
  so problems surface at author time rather than at load.
- **Bundling and packaging**: tools that assemble a kernel pack and its per-arch code objects into
  installable kpack archives beside the descriptors that name them, and that check at build and test
  time that each packed descriptor matches the archive entry it names and its provenance sidecar
  ([Section 12](#12-packaging-and-delivery)).
- **Inspection**: viewers that render a descriptor set the way the provider sees it (the resolved plan,
  the why-not trace, the catalog of engines and packs), so a change can be reviewed without deploying it.

Beyond the agentic authoring skill, none of these tools is specified here; each is added as
needed during implementation, on top of the stable descriptor format this RFC defines.

---

## 12. Packaging and Delivery

The two ingestion paths differ only in where a kernel's code comes from:

- **Build-time (AOT).** Discover and validate descriptors, compile each kernel per target
  architecture, or take a prebuilt code object as authored, pack the code objects into one kpack
  archive per architecture, and install each archive beside the provider with the descriptors that
  name it. No separate manifest is emitted: each packed descriptor names its shard's architecture
  and, per kernel, the archive entry, symbol and payload sha256, and the archive's own architecture
  table refuses a device it holds no binary for, so an incompatible kernel is rejected before its
  module loads. The author restricts a prebuilt object to the architecture it was built for.
  Per-kernel provenance (authored source, spec, producing compiler and toolchain, or a prebuilt
  object's file and digest) is never read at load, so shipped UKDs carry none: the packer moves it
  to a sidecar (below).
- **Runtime drop-in.** The path is opt-in and off by default. When enabled, the provider scans a
  dedicated drop-in location for custom bundles, compiles each descriptor to a matcher once on first
  use, and registers it the same way as an installed one. A single package may declare many
  descriptors, and a bad one is quarantined on load without failing the rest. JIT kernels compile
  on first use and cache their result. (The concrete enablement and location mechanism is left to
  the delivery follow-up RFC.)

Packaging validation of a slotted engine applies the shape rules of
[RFC 0021 § 4](0021_KernelSlots.md#4-descriptor-format), and a pack's KMD is the KMD of its slot for
the packer's compilation completion and desk check
([RFC 0021 § 8](0021_KernelSlots.md#8-validation)).

Compatibility is gated the same way in both paths: a descriptor whose schema version this runtime
does not read ([Section 4](#4-descriptor-formats)) is skipped with a warning, and a kernel whose architecture
the device does not match is never loaded, rather than risking silent misexecution. The toolchain
that built a kernel is provenance for build and test tools, not a load-time check.

**Provenance sidecar (format v1).** In the build tree the packer writes each packed descriptor's
per-UKD provenance to a sidecar named after the descriptor file, `foo.kdp.provenance.json.gz`
beside `foo.kdp.json` and `foo.ukd.provenance.json.gz` beside `foo.ukd.json`: gzip-compressed JSON
`{"version": "1.0", "kdp_id": <id or null>, "entries": {<ukd id>: {"ukd_sha256": <hex>, "provenance": {...}}}}`.
`version` is major.minor, gated as a descriptor's is ([Section 4](#4-descriptor-formats)): a reader
accepts major 1 at minor 0 or earlier and refuses a missing version, another major, or a newer
minor. `ukd_sha256` is the sha256 of the UKD as packed, with `provenance` removed, serialised as
compact key-sorted UTF-8 JSON, so it binds every kernel-source kind, not only those that carry a
payload digest. A KDP's own header `provenance` stays inline. Build and test tools read sidecars
through one reader (`hkp_pack.provenance_sidecar`), which reports corrupt or oversized input as an
error. The packer also writes an empty `hkp-packed.marker` into every directory it writes a packed
descriptor into; a descriptor is packed exactly when its own directory holds one. A packed
descriptor must have its sidecar; any other is authored, its sidecar unread, and refused if it holds
a `kpack` UKD. A tree that lost its marker (a copy that kept only `*.json`, a hand-staged tree)
reads as authored, so a shard of only `embedded_source` UKDs then gets no provenance check.

**Sidecar install location.** Only build and test tools read provenance, so the runtime package
ships none: the installed `arch_content/hip-kernel-provider/` tree holds descriptors, archives and
the empty markers, a deliberate exception to keeping build and test data out of the runtime package:
a marker holds no provenance and sits under its `<arch>/` folder, so it splits with its shard. With
the provider's tests enabled, the sidecars install with the test package under
`test_arch_content/hip-kernel-provider/provenance/`, at the same relative paths as their
descriptors under `arch_content/hip-kernel-provider/`, so per-architecture packaging splits each
one with its architecture. A tool reading an installed tree takes that folder as its provenance
root: the sidecar for `<descriptor root>/<rel>/foo.kdp.json` is
`<provenance root>/<rel>/foo.kdp.provenance.json.gz`. The provenance root only relocates
sidecars; it does not make a descriptor without a marker packed.

**kpack archive lifetime.** An opened kpack archive is shared by every load that names it and stays
open while any hipDNN handle on the provider exists; destroying the last handle closes it. With no
handle alive, a load opens the archive, reads its entry and closes it. An archive that fails to
yield an intact entry (its entry fails to decompress, or its bytes miss the descriptor's sha256) is
closed, so the next load reopens it; a missing entry or architecture leaves it open. An archive
replaced on disk while open is not re-read, which is the inventory change
[Section 8.6](#86-the-base-path-invariant) already admits as a cause of a failed plan build; the
sha256 check refuses its changed bytes. Loaded modules stay resident for the life of the process
either way.

**Trust boundary.** Prebuilt code objects, whether packed in a bundle or installed into the
provider's tree, inherit the trust of that install tree: an actor who can write them there can
already replace hipDNN's own installed libraries, so this is not a new attack surface. Runtime JIT
of author source is different, since it invokes a compiler on author-controlled text; the intent
is still to support dropping in sources, so JIT source lives in a sibling directory beside the
installed `arch_content` and is enabled by its own opt-in. The exact source-trust requirements, up
to and including restricting drop-in to prebuilt code objects, are deferred to the delivery
follow-up RFC.

---

## 13. Worked Example: SDPA as a UKD

The dense flash-attention prefill kernel productized in
[PR #9480](https://github.com/ROCm/rocm-libraries/pull/9480) collapses into an engine carrying the
pattern, a criteria matcher, a dispatch descriptor, and a small kernel vector. It is a real kernel
that is not yet hipDNN-reachable, which is what makes it a useful test of the design rather than an
illustration of it: every gate in it traces to a condition the kernel enforces today, so the example
either encodes those conditions as data or exposes a gap in the format.

Because that walkthrough runs to several hundred lines of descriptor data, it lives in its own
document:
**[RFC 0017 Worked Example: SDPA as a UKD](./examples/0017_UniversalKernelDescriptor_WorkedExample.md)**.
It covers the engine's pattern and the complete criteria set,
the mask-mode classifier encoded as criteria data, one accept and three declines traced end to end,
the dispatch geometry for both of the family's performance cohorts, and the engine, metadata
schema, and two kernel packs that bind them. Three results from it are load-bearing for this RFC
and are worth stating here:

- **Decline is expressible.** The kernel's real reject set, not just its happy path, encodes in
  the criteria language of [Section 5](#5-matching-the-ueds-pattern-and-the-umds-criteria) with no
  native matcher. That is the half that matters for an allowlist: an under-specified decline
  accepts a graph the kernel cannot serve, which is a wrong answer rather than a missed
  optimization.
- **A 5-input precedence classifier needs no escape hatch, but does need its precedence.** The
  mask-mode state machine inverts into a boolean disjunction over `$kernel.mask_mode`, because the
  kernel's own metadata supplies the value the C++ would have computed and compared. That
  inversion is the general recipe for porting a classifier into criteria data. It carries one
  obligation the recipe must state: a first-match-wins machine obliges each arm to negate the arms
  above it (the mask machine was one until it became resolve-then-classify). Transcribing the arms in source order encodes a different function, and in this
  family it reproduces a defect that shipped — a windowed causal graph served as plain causal,
  with the window silently discarded.
- **Per-instance geometry rides on `$kernel.*`.** Measured cohorts that a formula over graph
  dimensions cannot derive become distinct UKDs with fixed metadata, and the shared dispatch
  descriptor's formulas read that metadata, so the cohort split costs kernel entries rather than
  bespoke launch code.

### 13.1 What an Author Actually Writes

The companion document is the whole system; this is the slice a kernel author touches. Adding one
kernel to an **existing** engine, the common case, is a single UKD: pick the build values for the
instance, write one UKD carrying an `id`, a `name`, a `kernel_source`, and a value for each field
the engine's KMD declares, then add it to a KDP's `kernelDescriptors` or ship it as a drop-in
pack. **That last step alone does not make the kernel the default choice.** Under an unchanged
KMD the new UKD is loaded, catalogued, and immediately measurable, but the heuristic's ordinary
ranking picks it only once retrained to expose it, or if it is the only kernel matching the graph
([Section 16](#16-risks) has the full rule).

**Standing up a new family costs more, and that example is one.** Everything the companion walks
through is the first-time case: `attention_dense` has no engine in hipDNN today, so its
descriptors are the whole set, not one UKD added to something existing. That is one UED, carrying
the pattern that states the graph shape the family serves, one UMD
([the criteria](./examples/0017_UniversalKernelDescriptor_WorkedExample.md#2-the-criteria), the
largest single artifact once the pattern is set beside it), one KMD, one UHD, two UDDs because the
cohorts differ in grid shape, two KDPs to bind them, and two UKDs. Ten descriptors, of which eight
are authored once for the family and shared by every kernel that joins it.

This ratio favors the pack boundary: the second kernel in this family costs one UKD, the tenth
costs one UKD, and the eight shared descriptors are written once. The first one is not free,
though; an author bringing a new family should expect to write and defend a pattern and a criteria
set, not just fill in metadata. Tooling is aimed squarely at this case.

| Change | What the author writes |
|---|---|
| A kernel with different metadata values, same grid shape | one UKD |
| A kernel matching a different graph *shape* (e.g. `ragged=True`, `varlen=True`) | a new UED: one pattern per engine, so a different shape is a different engine, with the UHD and KMD that go with it |
| A kernel with different *constraints* on the same shape | a new UMD, and a KDP that lists it |
| A kernel with a different launch ABI or grid-formula shape (the persistent/default cohort split) | a new UDD, and its own KDP |
| A kernel with a variant field the schema lacks | a KMD field, additive ([Section 16](#16-risks)) |
| A new family with its own ranking | a UED, a UHD, and a KMD, plus the pack |
| A kernel built from a source kind with no adapter yet | a new kernel-source adapter ([Section 9.1](#91-kernel-source-adapters)), not a new descriptor kind |

---

## 14. Phased Delivery

Each piece is designed in its own follow-up RFC (Section 14.2 below), one per descriptor format
bundled with the subsystem it drives, so the design is agreed before code lands. Implementation
proceeds against that series, validated against the SDPA path from the rocKE work with the checks
of [Section 14.1](#141-testing-and-performance).

**Most of the series is a prerequisite, not a menu.** Running one kernel end to end from descriptor
data requires the metadata schema (KMD), the match descriptor (decides fine-grained applicability),
the engine descriptor (to be an engine at all, and to do high-level graph applicability pattern
matching), the dispatch descriptor (to launch it), the kernel pack and its packaging (to bind and
deliver the above), the heuristic descriptor (to choose among matching kernels), and the expression
language (which the UED, UMD, UDD, and UHD use to express logic and calculations): seven of the
twelve follow-ups, forming a dependency chain where nothing runs until all seven land. The expression
language is the base layer, since other formats rely on expressions for dynamic logic and
calculations; among the descriptor formats the metadata schema comes first, because the matcher's
`$kernel.*` references, the dispatch descriptor's per-kernel formulas, and the heuristic's feature
space are all defined against it. The remaining five, runtime drop-in, adapters beyond the first,
shape matching, composition, and JIT, are independent and can land later without blocking a running
kernel.

No existing engine converts until the system can demonstrate a kernel running end to end from
descriptor data. Migration then proceeds incrementally and without disruption: a hand-written
engine and its descriptor-backed replacement coexist until the generic one reaches parity on the
graphs that engine covers, at which point the hand-written code retires.

The dispatch-descriptor half of multi-kernel launch and composition are separate follow-ups, outside this plan.

### 14.1 Testing and Performance

The descriptor-backed kernel reuses hipDNN's existing testing strategy (`docs/TESTING.md`,
`docs/testing/TESTING_STRATEGY.md`) and slots into the established tiers. A descriptor-backed kernel
runs through the generic engine as an ordinary engine, producing the same `graph.fbs` graphs
everything else consumes, so the existing correctness path applies unchanged: the plugin-agnostic
integration harness ([RFC 0006](0006_PluginAgnosticIntegrationTests.md)) validates the generic
engine against the CPU reference ([RFC 0001](0001_CpuGraphExecutorDesign.md)) with the
golden-reference tolerance chain ([RFC 0011](0011_BundleTestFramework.md)), and each
descriptor-backed engine carries support claims ([RFC 0015](0015_EngineSupportClaims.md)) like any
other. New tests go into those tiers.

Four areas are new here:

- **Fuzzing the descriptor pipeline.** The loader, matcher, and expression interpreter parse
  untrusted input on the drop-in path. This adds a seed corpus and a fuzzer over them, run under
  the existing ASAN build, backing the fail-closed requirement of [Section 16](#16-risks).
- **Generic-vs-hand-written parity.** A cross-engine test runs the same graph through the generic
  and a hand-written engine and asserts numerical agreement, proving the generic launch and
  argument packing equivalent to the code they replace, and that a loaded kernel descriptor leaves
  selection unchanged for graphs it covers.
- **Launch overhead.** Generic launch and plan-time matching add some overhead, kept minimal. As
  hipDNN's benchmarking and performance testing (the `dnn-benchmarking` tooling,
  [RFC 0013](0013_Autotune.md)) matures, this overhead is validated against the hand-written
  baseline. Loading is on demand and cached, so that cost is paid once, at first use, and only for
  descriptors a graph reaches.
- **Worked examples are executed against the shipped corpus.** Every criteria set this series
  publishes claims to encode a real kernel family's applicability, and
  [Section 13](#13-worked-example-sdpa-as-a-ukd) rests that claim on the format's adequacy. So each
  documented set is run against the integration bundles and the shipped descriptor catalog for the
  family it describes, and must decide as that family's native code decides. The mechanism is
  [RFC 0018 §13](0018_UniversalMatchDescriptor.md#13-testing-and-performance)'s match-equivalence
  harness pointed at the documents. It is here because a document that claims to prove the format
  sufficient is only evidence while something checks it: reviewing this series against a shipped
  integration of the same family turned up a layout gate that false-declines a real graph, a
  classifier whose arms encoded the wrong precedence, and two attribute references that do not
  resolve — all of them mechanically detectable, none of them caught by reading.

### 14.2 Follow-up RFCs

The state of each row is: KDP + AOT packaging is built (kpack). The UED has both arms
(`graph_match.nodes` and `graph_match.native`). The UMD has both arms (`criteria` and
`matchSymbol`). The UHD ships every adapter but `onnx` ([RFC 0019](0019_UniversalHeuristicDescriptor.md)). UDD + dispatch and KMD + metadata
schema have no RFC yet. The UDD has both arms: a native `dispatch_symbol`, and the single-launch
declarative arm of [§6](#6-dispatch-and-workspace); its `launches[]` program and intermediates, the
`scalar` and `attribute` sources and explicit kernarg offsets are not yet built. The KMD loads as
`MetadataSchema`. The expression language has no RFC yet; its `jsonexpr` interpreter compiles UMD
`criteria`, UDD launch formulas and UHD `features_signature` entries. Shape matching, runtime drop-in, adapters, composition, and JIT are not yet built.

The pieces this document frames but does not design land in focused follow-up RFCs, each bundling
a descriptor format with the subsystem it drives. Together they form the planned series below.

| Follow-up RFC | Covers |
|---|---|
| KDP + AOT packaging | The pack format plus the producer, packer, per-architecture manifest, and build-time validation ([§12](#12-packaging-and-delivery)) |
| Expression language | The shared dialect every descriptor is written in: its grammar, type system, closed operator set, three-valued semantics, safe bounded interpreter, and conformance suite |
| UED + graph matching ([RFC 0020](0020_UniversalEngineDescriptor.md), landed) | The engine format and the graph-matching specification: the `graph_match` member and both its arms — the `nodes` structural pattern and the `native` match, either of which produces an engine's binding — the matching semantics that bind them against a graph, the symbols matching publishes for every other descriptor to read, the op-schema registry that generates those bindings, and the registry that populates the generic engine and its plan builder from descriptor data |
| UMD + applicability ([RFC 0018](0018_UniversalMatchDescriptor.md), landed) | How the expression language is used to decide applicability: the criteria model over the symbols the engine's match published, evaluated per matcher with run-once memoization and fail-prune, the native-criterion escape hatch for a check that needs real C++, and arbitration when several packs match ([§5](#5-matching-the-ueds-pattern-and-the-umds-criteria)) |
| Shape matching | Variable-rank tensors: how a criterion reasons over `$x.rank` across the ranks one engine serves, whether a dim may be named rather than read by position, and how that relates to variadic operands ([§5](#5-matching-the-ueds-pattern-and-the-umds-criteria)) |
| UDD + dispatch | The dispatch format plus the symbolic grid, block, shared-memory, workspace, and argument descriptions |
| UHD + kernel selection | The heuristic format plus the generic selector that ranks the kernels matching a graph, the per-kernel scorer interface, the retraining pipeline, the training-set provenance that makes a kernel's dormant-or-ranked state observable, and whether a future selector may reason over the candidate set as a whole |
| KMD + metadata schema | The metadata format plus the field/type/default declaration and the feature contract the heuristic and matchers consume |
| Runtime drop-in | Loading custom bundles, compatibility gating, and source-trust rules. Five open questions land here: the enablement and location mechanism; the minimum trust requirement for drop-in source, including whether JIT source is allowed at all; whether a pack may carry its own engine/heuristic pair or must bind an installed one; how an extension provider (a DSL wheel) is bundled and released; and the three removal/deprecation cases |
| Adapters | Registering kernel-source and heuristic adapters |
| Composition | Multi-kernel launch, intermediate buffers, and composite (UCD) graph decomposition. Independently selected kernels per engine are kernel slots ([RFC 0021](0021_KernelSlots.md), draft) |
| JIT and normalized providers | JIT sources, general pattern matching, and normalizing existing providers onto the descriptor system |

---

## 15. Multiple Kernels and Composition

Without `sources`, a kernel descriptor is one kernel: it lives in a pack, matched by its engine's pattern and
the pack's matchers, and launched by the pack's one shared dispatch descriptor. That one kernel may
already cover a *fused* multi-op subgraph, where the pattern covers the whole subgraph (for example
Conv-Bias-ReLU) and the single Launch runs the fused kernel. This section covers two further
capabilities that differ in kind:

- **A multi-launch pack (several kernels for one operation).** Some operations are intrinsically
  multi-launch. A fused attention backward pass is three co-designed kernels over one problem: a
  preprocess that computes `D = rowsum(dO * O)`, a `dK/dV` kernel, and a `dQ` kernel. Split-K GEMM
  with a separate reduction has the same shape. These kernels share tiling and scratch, are
  authored together, and are selected as a unit: one pack whose shared dispatch descriptor holds
  several Launches over a single match, with each kernel descriptor supplying a source per Launch.
- **Composition (one graph split across several engines).** No single engine satisfies the graph,
  but a chain of them does, for example `Transpose -> Conv -> Transpose` where a reusable
  transpose adapts a layout the convolution requires. The composite splits the parent graph into
  child graphs and assigns each to an engine, which answers it the same way it answers any graph.
  Each engine is chosen on its own merits; the pieces are not co-designed. Composition is the one
  new descriptor kind here, the **composite descriptor (UCD)**.

The dispatch-descriptor half of the multi-launch pack (`launches[]`, intermediates, cross-step
checks) and composition are future work: not committed in this RFC or its first deliverable, each
specified in its own follow-up RFC, presented so the single-kernel format does not foreclose them.
The kernel-descriptor half of the multi-launch pack ships ([§15.1](#151-several-kernels-for-one-operation)).
The pack's dispatch descriptor resolves to a program: an ordered sequence of Launches over a shared symbol
table and a shared set of intermediate buffers. The single-Launch case is the one-step form, so
nothing authored today changes.

![A multi-kernel launch UKD (several kernels, one selection) versus composition (a graph split into child graphs, each answered by its own engine)](../images/ukd_composition.svg)

### 15.1 Several Kernels for One Operation

The pack's one dispatch descriptor generalizes from one Launch to several; nothing moves onto the
kernel descriptor. The graph is matched and its variables bound once; every Launch shares that
binding and symbol table. Each Launch is a dispatch step, its own grid, block, shared memory, and
argument signature, with a named source slot, and the Launches run in written order on the plan
stream so a producer's writes are visible to its consumers. The dispatch descriptor stays one per
pack and shared by the whole family; each kernel descriptor just fills the launch slots with its
own sources. The program is ranked as a unit by the engine's heuristic, competing against other
whole programs for the same graph rather than against its own Launches, and is selected atomically:
a caller never picks a subset of its Launches.

The engine's pattern (not shown) matches `sdpa_bwd` and binds the inputs `$q, $k, $v, $o, $do` and
the gradient outputs `$dq, $dk, $dv`; the Launch formulas and the `$D` intermediate read the dims
they need off those tensors by position. The pack's matcher (id
`fa32046b-c6e7-4270-8759-8bf879fd5a09`, not shown) constrains them.

```jsonc
// --- UDD: one per KDP, the launch program shared by every UKD in the family ---
{
  "version": "1.0",
  "id":   "f2513834-5b17-4084-b09f-f0c3b440588a",
  "name": "SDPA backward (d128) dispatch",
  "intermediates": [        // named scratch shared across the Launches (see 15.3)
    {"name": "$D", "dtype": "FLOAT", "shape": ["$q.dims[0]", "$q.dims[1]", "$q.dims[2]"]}  // batch, heads, query positions
  ],
  "launches": [             // three dispatch steps, run in order; each has a named source slot
    {"name": "preprocess",
     "grid":  {"x": {"ceil_div": ["$q.dims[2]", 128]},  // query positions
               "y": "$q.dims[1]", "z": "$q.dims[0]"},   // heads, batch
     "block": {"x": 128, "y": 1, "z": 1},
     "args_signature": [
       {"name": "O",  "kind": "pointer", "source": {"from": "tensor",       "ref": "$o"}},
       {"name": "dO", "kind": "pointer", "source": {"from": "tensor",       "ref": "$do"}},
       {"name": "D",  "kind": "pointer", "source": {"from": "intermediate", "ref": "$D", "access": "write"}}
     ]},
    {"name": "dkdv",
     "grid":  {"x": {"ceil_div": ["$k.dims[2]", 64]},   // key positions
               "y": "$q.dims[1]", "z": "$q.dims[0]"},
     "block": {"x": 256, "y": 1, "z": 1},
     "args_signature": [ /* $q, $k, $v, $do, $D (read), $dk, $dv */ ]},
    {"name": "dq",
     "grid":  {"x": {"ceil_div": ["$q.dims[2]", 64]},
               "y": "$q.dims[1]", "z": "$q.dims[0]"},
     "block": {"x": 256, "y": 1, "z": 1},
     "args_signature": [ /* $q, $k, $v, $do, $D (read), $dq */ ]}
  ]
}

// --- UKD: fills each Launch slot with a source, plus metadata (one per family member) ---
{
  "version": "1.1",
  "id":   "8e0f76d6-3522-4099-b5f1-7b1544bde29c",
  "name": "SDPA backward (d128, bf16, gfx942)",
  "sources": {              // replaces kernel_source: one source per Launch name in the pack's UDD
                            // (abridged: a packed entry also carries toc_key, sha256 and signature)
    "preprocess": {"kind": "kpack", "library": "rocke_attn.kpack", "symbol": "sdpa_bwd_preprocess_d128_bf16_gfx942"},
    "dkdv":       {"kind": "kpack", "library": "rocke_attn.kpack", "symbol": "sdpa_bwd_dkdv_d128_bf16_gfx942"},
    "dq":         {"kind": "kpack", "library": "rocke_attn.kpack", "symbol": "sdpa_bwd_dq_d128_bf16_gfx942"}
  },
  "metadata": {"head_size": 128, "dtype": "bf16"}
}
```

A multi-launch kernel descriptor replaces the single-Launch `kernel_source` object with a
`sources` map keyed by Launch name. Each Launch carries a `name` for diagnostics, wiring
intermediates, and matching a kernel's source to its slot; `preprocess` writes `$D` and both
`dkdv` and `dq` read it, so the producer-before-consumer order is explicit. A single-Launch
dispatch descriptor has one unnamed slot, filled directly by the kernel's `kernel_source`. Once
`launches[]` exists, the loader rejects a kernel descriptor that does not fill every Launch the
dispatch descriptor declares, the same gate that rejects a dispatch symbol the engine's pattern
does not bind; until then the handler's declared launch names stand in for it (below). A
sibling family member (d64) is one more kernel descriptor supplying its own sources against the
same dispatch descriptor; because the dispatch descriptor holds the launch structure, a variant
needing a different Launch count or wiring shares nothing at that level and belongs in its own
pack.

**Implementation status.** The kernel-descriptor half ships; the dispatch-descriptor half (the
`launches[]` program, its intermediates and the cross-step checks) is deferred. A UKD (version 1.1)
may carry a `sources` map keyed by launch name in place of `kernel_source`:

- **Shape.** At least two entries. A launch name is a lowercase identifier,
  `^[a-z][a-z0-9_]*$`. Each entry is a complete `kpack` kernel source. One kernel may appear under
  two launch names, for a stage that runs one kernel twice with different arguments.
- **Authoring.** Authored entries are `rocke`, `hip` or `hsaco` sources, and one map holds one
  kind. A `hip` entry has the shape of a single-launch `hip` source (`source`, `entry`, `build`),
  where `entry` is the launch's kernel symbol. An `hsaco` entry has the shape of a single-launch
  `hsaco` source (`file`, `symbol`), and the UKD must name its `arch`. `role` belongs to `rocke`
  entries only. `embedded_source` is never packed, so it cannot be a `sources` entry, and an
  already-packed `kpack` entry is not pack input. The loader accepts any `kpack` entry.
- **Consumer agreement.** Rocke-only evidence. A `hip` or `hsaco` `sources` UKD carries none, as a
  single-launch one carries none, and its consumer declaration may not list `metadata_fields`. For
  `rocke` entries: the UKD has one consumer metadata declaration. Each declared field must be
  reported by at least one launch, and every launch that reports it must match the metadata
  value; a launch whose spec lacks the attribute does not report it. A single-launch UKD keeps the
  strict rule: its one spec must report every declared field.
- **Compile once.** Entries with the same source, builder, spec and target compile once and share a
  library, toc key and digest. So do `hip` entries with the same `source` and `build`, which differ
  in `entry` and so name different kernels of one code object, and `hsaco` entries with the same
  `file`. Each launch keeps its own symbol and the signature read from the code object for it. A
  `hip` translation unit may export kernels that no launch names.
- **Launch set.** All kernels of one pack declare the same launch names, the set the pack's
  handler declares. In a slotted engine the rule holds per slot pack
  ([RFC 0021 § 4](0021_KernelSlots.md#4-descriptor-format)).

The pack's native dispatch handler launches the entries, in an order it owns, and owns workspace
and the hand-off between them. Until `launches[]` exists the handler declares the launch names it
launches (`launchNames()`, provisional), and the plugin SDK's kernel ingestor state manager drops
a kernel whose launch names differ from that set when it builds its catalog, so an accepted kernel
is always launchable ([§8.6](#86-the-base-path-invariant)). The default is no names, which is a
single-launch handler that reads `kernel_source`. The declarative-launch handler of
[§6](#6-dispatch-and-workspace) is single-launch too, so a pack with a declarative UDD keeps only
kernels that carry `kernel_source`.

### 15.2 One Graph Split Across Several Engines

Some graphs no single engine can serve, but a short chain of engines can. NCHW convolution with
only an NHWC convolution kernel available is the standard case: `Transpose -> Conv -> Transpose`
satisfies the request, and each of those three steps is an operation some engine already
implements well. Folding the chain into one kernel descriptor would be wrong: the transposes are
reusable, separately-tuned kernels that each deserve their own heuristic.

A **composite descriptor (UCD)** expresses this as a decomposition: it claims a parent graph,
splits it into an ordered set of **child graphs** wired by intermediate tensors, and assigns each
child graph to an engine. The child graphs together must satisfy the parent, making the composite
a legal substitute for it. Each assigned engine answers its child graph through the ordinary path,
its own applicability check and its own heuristic, exactly as it would answer a user's graph.

The unit of composition is the **engine**, not the kernel: a composite says "this engine
transposes, this engine convolves, this engine transposes back," and each engine resolves its own
step. That keeps the composite author in control of which pieces combine, while selection stays
where it already lives. Within one engine, picking a specific kernel is what the heuristic and
knobs do; across engines it is ordinary engine selection. A composite adds no third selection
mechanism and no way to hand-pick a kernel.

Sketch, not a proposed schema:

```jsonc
{
  "version": "1.0",  // a UCD: Universal Composite Descriptor
  "id":   "21d7eb92-5948-43f0-a4c7-d25bf60fca40",
  "name": "Layout-adapted convolution",
  "engine": "9a5d91ec-0b87-43dd-bb3e-69ebeabc6a76",  // its own engine; engine selection picks it vs. a native NCHW engine
  "match":  "aa038018-049d-4caf-a448-b26f6c2f5b5f",  // the parent graph it claims: NCHW conv; binds $x, $w, $y

  "intermediates": [
    {"name": "$x_t", "dtype": {"same_as": "$x"}, "shape": {"layout_of": "$x", "as": "nhwc"}},
    {"name": "$y_t", "dtype": {"same_as": "$y"}, "shape": {"layout_of": "$y", "as": "nhwc"}}
  ],
  "stages": [
    // each stage: a child graph, and the engine that must satisfy it
    {"name": "to_nhwc",   "engine": "1bd3d4c3-...", "graph": { ... transpose($x) -> $x_t ... }},
    {"name": "conv",      "engine": "7f2c60a1-...", "graph": { ... conv($x_t, $w) -> $y_t ... }},
    {"name": "to_nchw",   "engine": "1bd3d4c3-...", "graph": { ... transpose($y_t) -> $y ... }}
  ]
}
```

The choice between a fused kernel and a decomposed chain is not made inside a descriptor: each
alternative is its own engine, so ordinary engine selection picks between them, with no new
composite cost model.

**What is unresolved.** How a child graph is written is the substance of this feature. The open
questions are how much of the child graph the composite states literally versus derives from the
parent binding, whether a stage names its engine outright or states criteria and lets any matching
engine qualify (drop-in packs would then extend a composite without editing it), and how the split
is validated to reconstruct the parent rather than merely type-check. Each will be settled in the
composition RFC.

### 15.3 Intermediate Buffers

Kernel slots need neither the deferred `launches[]` program nor intermediate buffers: the native
graph match publishes the shared region
([RFC 0021 § 6](0021_KernelSlots.md#6-shared-workspace-and-arguments)).

Multi-launch dispatch (§15.1) and composition (§15.2) share one new data model: **intermediate
buffers**. A multi-launch dispatch descriptor (or a composite) declares named intermediate regions
that exist only across its Launches and are never part of the graph, each with a dtype, a symbolic
shape drawn from the same expression language and bound dims as grid and block, and an optional
`align` giving the region's byte alignment:

```jsonc
"intermediates": [
  {"name": "$D", "dtype": "FLOAT", "shape": ["$q.dims[0]", "$q.dims[1]", "$q.dims[2]"], "align": 256}
]
```

These are scratch shared between Launches, never part of the graph itself, distinct from a
matcher's `$x.virtual`, which marks a tensor that *is* in the matched graph as an internal one the
fused kernel absorbs. They, and each Launch's own scratch, are sub-allocated from the single flat
workspace pointer the host already provides in the execute call, so no ABI change is needed. The
existing execution contract makes this possible: the host hands a plan one workspace buffer valid
for the plan's whole execution, and all of the plan's kernels run on the one stream tied to its
handle, so a multi-launch program lives inside that same buffer and stream. Intermediates are
therefore just offsets into workspace the host has already sized and does not reclaim mid-plan,
and stream ordering makes each producer's writes visible to its consumers.

The plan's total workspace is the sum of the intermediate regions **plus** each Launch's own
`workspace_bytes`, its per-kernel scratch; the existing workspace-size query is answered with that
sum instead of a single term. The two are distinct sources: a Launch binds a shared region with
`{"from": "intermediate", "ref": "$D", "access": "read" | "write"}`, while its own private scratch
remains the `{"kind": "workspace"}` argument of a single kernel.

Each region has a single writer and is live from that write to its last read, so regions whose
lifetimes do not overlap can later share storage. The initial model sums the regions instead;
liveness and storage sharing are deferred to the composition follow-up.

### 15.4 Execution and Selection

The launcher gains one outer loop: sub-allocate each region from the plan workspace once, then
for each Launch bind arguments, evaluate the grid/block/shared formulas, load the code object,
pack, and launch on the plan stream. A resolved program is a fixed launch sequence over fixed
offsets, making it a natural capture-and-replay target when launch latency matters.

Selection reuses the two levels defined earlier: a program is one kernel descriptor ranked by its
heuristic descriptor, competing alternatives are separate engines ranked by the existing engine
chain, and within a composite each stage's engine answers its child graph in dependency order, its
own heuristic picking the kernel. A mandatory stage whose engine cannot satisfy its child graph
fails the composite closed **at applicability**: the composite declines and engine selection moves
on, the same free decline any engine gets at that stage. Comparing whole chains never arises,
since those alternatives are separate engines the existing chain already ranks.

Kernel slots ([RFC 0021](0021_KernelSlots.md)) are orthogonal to `sources`: a slot
selects among kernel descriptors, and a kernel descriptor with `sources` is one selection that
launches several kernels of one multi-stage kernel. A slot's UKD may carry `sources`, and the
launch-set check runs per slot pack.

Cross-step correctness is the new surface, validated at build and load: every read of an
intermediate is preceded by a write with matching dtype and shape, every region is written before
it is read, the stage graph is acyclic, and a composite is offered on a given architecture only if
every mandatory stage's engine can satisfy its child graph on that architecture.

### 15.5 What This Adds

| Capability | Existing piece | Extension |
|---|---|---|
| Multi-launch program | the pack's one shared dispatch descriptor | the dispatch descriptor's `launches[]` holds several dispatch steps; each kernel descriptor supplies a source per Launch; one Launch is the simple case |
| Intermediate buffers | workspace + argument sources | scalar workspace becomes named `intermediates[]`, summed; new `intermediate` argument source |
| Composite decomposition | engine and matching concepts | a composite descriptor (UCD) that splits a parent graph into child graphs, each assigned to an engine |
| Alternative selection | engine selection | each alternative is its own engine; the existing chain arbitrates |
| Cross-step safety | validation | producer-before-consumer, acyclicity, and per-arch coverage gates |

The only new descriptor kind is the composite descriptor (UCD). The dispatch-descriptor half of the
design adds no new plugin interfaces and no hipDNN core changes: a multi-step program is a dispatch
descriptor with several Launches, and a decomposition is one composite descriptor whose child graphs
are answered by ordinary engines. The kernel-descriptor half that ships adds three members to the
plugin SDK's ingestor headers: a defaulted `launchNames()` on the dispatch handler interface
(provisional until `launches[]` exists), a `sources` field on the SDK's kernel definition and a
`sources` field on its kernel descriptor, together with the UKD 1.1 version bump that gates the
key.

---

## 16. Risks

This proposal is high-level by design; several hard areas are called out here and deferred to
follow-up RFCs.

- **Performance.** Generic launch and plan-time matching add overhead; matching is compiled and indexed
  by root opcode so match cost does not grow linearly with descriptor count, though per-candidate
  constraint, predicate, and expression evaluation is separate and unbounded by that index. The overhead
  target and its validation live in [Section 14.1](#141-testing-and-performance).
- **Matcher reuse narrows.** A matcher does not name its engine, so it is reusable across packs, but
  only across packs whose engine publishes a compatible symbol set, which in practice means packs on
  the same engine. A criterion reading tensor or attribute symbols is written against one engine's
  pattern and fails pair validation ([Section 10](#10-observability-and-diagnostics)) anywhere else.
  Only criteria reading `$kernel.*`, `$device.*`, and `$graph.*` alone, an LDS budget or a tile-fit
  gate over kernel metadata, stay universally reusable. The compensating property is that a matcher
  can no longer silently mean something different on another engine.
- **The engine is the unit of graph shape.** A UED carries exactly one pattern, so a kernel family
  needing a structurally different graph shape is a different engine, with its own heuristic and
  metadata schema. Variation short of that is absorbed by the pattern itself: alternative opcodes,
  optional operands, and variable rank all stay within one engine. What it costs is that a genuinely
  new topology cannot be added to an existing engine as one more pack, and its kernels are ranked in
  their own catalog rather than against the old shape's. The two shapes already needed separate
  metadata schemas and heuristics, so the boundary was implied before the pattern moved onto it.
- **Trust and enablement.** Prebuilt drop-in inherits install-tree trust and is opt-in and off by
  default; runtime JIT of author source is a separate opt-in with trust rules deferred to the delivery
  follow-up RFC.
- **Hostile and malformed input.** The descriptor loader, the matcher, and the expression interpreter
  parse input that, on the drop-in path, may be untrusted or malformed. They must be bounded
  (recursion, step count, and size limits) and fail closed instead of crashing, and shape and workspace
  arithmetic must use checked-width integers that fail closed on overflow instead of under-allocating.
  The same applies to launch configuration: a dispatch descriptor that computes a grid or block extent
  of zero, negative, or past the device's limits is refused. A zero extent is the dangerous case: it is
  a legal argument that dispatches no work and returns success, so a kernel that never ran looks like
  one that ran and produced whatever the output buffer already held.
- **Identity collisions.** Ids are GUIDs, so independent authors do not collide by construction and
  no central allocation authority is needed. References are typed by field: a match descriptor and
  an engine descriptor are told apart by where the id appears. A duplicate id, normally a copy-paste
  mistake, is caught at load, logged, and ignored without taking down the provider. This framing is
  provisional: it does not yet cover an in-place kernel retune, the same id with different compiled
  bytes, which the copy-paste rule as stated would wrongly drop. Whether kernel ids stay mutable
  (retune keeps the id) or move to content identity (retune mints a new id) depends on how plan
  serialization for the generic ingestor, a future feature, ends up working. A plan that captures the
  compiled binary itself makes id mutability irrelevant to it; a plan that captures only which kernel
  was picked requires strict id immutability and stricter plan versioning, since a mutated id could
  then resolve to different compiled code on replay. Overlapping matches that are not id collisions
  are handled by arbitration.
- **Compatibility and caching.** Each descriptor file type is versioned independently as
  `major.minor`; a descriptor newer than the runtime understands is refused, an older minor within
  the same major always loads, and architecture is gated before load. This covers both
  directions: a pack built against an older minor keeps loading as the runtime advances, and a pack
  built against a newer runtime is refused by an older one. Whether a drop-in pack may carry its own
  engine/heuristic pair instead of binding an installed one is deferred to the drop-in packaging
  follow-up RFC. Additive schema evolution and JIT cache-key composition (architecture, toolchain,
  driver and runtime version, source hash, descriptor version) will be defined per subsystem.

- **Change classification and lifecycle.** Not every change needs a retrain immediately; which class
  it falls into decides when the retrain has to land.

  | Class | Examples | When it must land | Consumer expectation |
  |---|---|---|---|
  | A new kernel, schema unchanged | a new kernel descriptor whose metadata fits the existing schema | measurable at once, not ranked against peers until a retrain includes it; retrain may land whenever the author is ready | old state stays valid; new kernel is not default until the retrain, unless it is the only match |
  | Additive (non-breaking) | a new metadata field; new values for a field with no change to existing meanings; exposing or withdrawing a knob, which changes only what the user may set | no retrain required until the new capability is exposed; may land after the adding PR | old state stays valid, no change expected |
  | Breaking (mutates existing metadata) | removing a field; retyping a field; changing a default; new values that change existing meanings | the retrain must land in the same change as the metadata mutation | old state is invalid, or results changed; change is expected |

  The general rule: a breaking change updates every related piece (metadata schema, heuristic,
  matchers) as it lands; an additive change may land alone, since the old state stays valid, but it
  still owes a follow-up that exposes the new capability.

  **Adding a kernel is a two-step process.** A kernel that lands under an unchanged metadata schema
  is loaded, validated, and admitted to the catalog immediately, so it is applicable and
  **measurable**: the engine's measurement lever samples the catalog it has, so a brand-new kernel
  can be benchmarked against its peers the moment it exists. It is not yet *selected*, because a
  model ranks over the feature space it was trained on and a kernel it has never seen is not a
  candidate the ranking can choose. This delay is intentional: the kernel sits in the tree, gets
  measured, and proves itself while the retrain, which promotes it to the default choice, is
  pending. Authors who need it selected sooner retrain sooner, using the self-serve tooling of
  [Section 11](#11-tooling).

  Dormancy suppresses a kernel in a ranking against peers; it never turns an applicable engine into
  one that produces nothing. If a dormant kernel is the only survivor in the catalog for a graph,
  the engine has already answered true on the strength of it and the base-path invariant binds: that
  kernel is what runs.

  **Dormancy has to be observable, which makes the training set something the system tracks.**
  Whether a kernel is dormant or ranked is not a property of the kernel: it is a question about
  the heuristic, namely whether that kernel was in the catalog the model was trained against. If
  nothing records that, an author cannot tell a kernel awaiting a retrain from one the retrain
  already covered and the model simply ranks poorly, and those two need opposite responses. A
  heuristic descriptor therefore carries read-only provenance describing the catalog it was
  trained on, enough to answer "is this kernel in the training set" for every kernel in the
  engine. Validation tooling and the load diagnostics report each kernel as dormant or ranked
  from it, so the state is visible at author time rather than inferred from a selection that
  never happens. The heuristic's own lifecycle is broader than what the ingestor needs, so the
  provenance format, and how a retrain is tracked and maintained, belong to the heuristic
  follow-up RFC ([Section 14.2](#142-follow-up-rfcs)).

  Two corollaries. Adding a kernel that is a new *variant*, one the existing fields cannot tell
  apart from a sibling, needs a metadata field first, the additive row above, because the catalog
  key must stay unique. A kernel arriving by runtime drop-in obeys the identical rule: it is
  measurable on arrival and selected once the installed engine's heuristic has learned it.

  A kernel's dispatch ABI follows the same rule at the pack level: an existing dispatch descriptor,
  and the ABI it encodes, may be mutated in place, provided every kernel in the pack moves to the
  new ABI together and the change leaves the existing heuristics and metadata fields unaffected. If
  the dispatch descriptor is shared by another pack that still needs the old definition, splitting
  it into two is the escape valve. Breaking a shared descriptor that another pack still references
  surfaces as a logged, non-fatal pack-load error, the kind caught by testing; the load diagnostics
  report the malformed pack while applicability for the affected packs changes accordingly.

  Removal is straightforward for the cases that exist today. Removing a kernel is acceptable: the
  heuristic ranks only over the catalog of kernels available, so removing one does not break
  selection. The real risk is that a removed kernel's matcher may no longer be correct once the
  kernel is gone, a general risk of any change, not one specific to removal; over-claiming support
  is always a bug. Removing a shared descriptor another pack still references is caught, not silent:
  the dangling reference fails the load-time cross-reference validation, which quarantines the
  orphaned pack and names the missing id, in CI and at runtime alike.

  Removing a dropped-in pack is deleting its file: the provider notices the inventory change and
  drops it, along with anything cached from it, on the next query. What that pack contained is not
  hipDNN's to manage, since a drop-in pack is self-contained and its lifecycle belongs to whoever
  dropped it in. One case is unspecified here: a serialized plan that has baked in a removed id.
  Plan serialization for the generic ingestor does not exist yet, and how it captures a selected
  kernel is undecided, so there is nothing yet to keep consistent.

  The validation tooling flags a metadata change as a retraining event at author time, against the
  classification above, instead of leaving it to be discovered at review or at runtime.
- **Composition correctness (future).** When composition ([Section 15](#15-multiple-kernels-and-composition))
  is pursued, concatenating and remapping programs must preserve each sub-program's buffer
  assumptions (dtype, shape, alignment, single-writer, no aliasing between concurrently-live regions),
  all steps must run on the plan stream, and a composite must have per-arch stage coverage. The
  first deliverable carries none of this: its multi-launch kernel descriptors leave intermediates and
  the hand-off between launches to the pack's native handler.

---

## 17. Open Questions

1. **Source trust for drop-in:** what is the minimum trust requirement for drop-in JIT source, from
   restricting drop-in to prebuilt code objects, to bounding compiler inputs, to a separate opt-in?
2. **Composition:** the kernel-descriptor half of multi-kernel launch landed first
   ([§15.1](#151-several-kernels-for-one-operation)). If composition
   ([Section 15](#15-multiple-kernels-and-composition)) is pursued, should the dispatch-descriptor
   half (`launches[]`, intermediates) land before composite graph decomposition?
3. **Expression coverage:** validate the expression language against several real kernels (for
   example a split-K GEMM with workspace, a normalization, and a ragged attention that forces the
   data-dependent-launch discussion) before freezing it.
4. **Feature-vector contract:** standardize a graph/device feature extractor so selection models are
   portable across engines, or keep it per-model? The UED's pattern supplies the per-engine half of
   the answer already: its binding is the canonical extraction for that engine, so the question is
   narrowed to whether a common extractor should sit above those bindings.
5. **Static versus dynamic shared memory:** a dispatch descriptor's `shared_mem_bytes` describes the
   dynamic allocation passed at launch, but a kernel may instead size its LDS internally at build
   time, in which case the launch value is zero and the real figure is invisible to the descriptor
   ([the worked example's dispatch geometry](./examples/0017_UniversalKernelDescriptor_WorkedExample.md#5-dispatch-geometry-from-kernel)
   is such a kernel). Should the dispatch
   descriptor distinguish the two, so an operator can see a kernel's true LDS footprint, or is the
   launch value the only thing dispatch needs? The packaged source already records the static
   figure (`group_segment_fixed_size`, [§7](#7-kernel-source)), and a declarative launch is checked
   with the two added together; what remains open is whether to show it to operators.
6. **Deriving a conventional default versus requiring it explicitly:** where an operation defines a
   conventional default for an attribute, such as SDPA's scale (1.0 when `attn_scale_value` is
   unset), a pack may either derive it or require the graph to supply it
   ([the worked example's criteria](./examples/0017_UniversalKernelDescriptor_WorkedExample.md#2-the-criteria)). Deriving accepts
   more graphs; requiring keeps the pack's contract narrow and its dispatch free of derived values.
   Should this be an author's choice per pack, as it is today, or a convention the schema settles
   once for every operation?

---

## 18. References and Prior Art

The design borrows established ideas rather than inventing new ones. These systems informed specific
choices; none is a dependency.

| System | Idea borrowed |
|---|---|
| **MLIR PDL / PDLL** | Two-layer design (declarative pattern compiled to a fast matcher); constraints inline on the binding; named native-predicate escape hatch; pattern priority |
| **TVM Relax DFPattern** | Constraint vocabulary (op, dtype, symbolic shape, wildcard); dataflow use-def constraints; cross-tensor same-shape relations |
| **XLA pattern matcher** | Exact-vs-compatible equality; use-count vs user-count; layout as a distinct constraint; optional operands; capture-by-reference |
| **PyTorch Inductor / torch.library** | Node/edge pattern vocabulary; serialized precompiled patterns; duplicate-pattern detection; fake-tensor shape derivation as the basis for symbolic workspace sizing |
| **ExecuTorch** | Tag-then-lower seam; backend interface (is-available, init, execute); name-keyed registration; compatibility rejection |
| **ONNX Runtime** | Single-node vs fused-subgraph capability; shared-context blobs; session-scoped drop-in registration (not borrowed: first-claim-wins arbitration; hipDNN's engine selection is instead user-controlled through explicit choice, policy, or auto-tuning) |
| **MIGraphX** | Generic code-object launch (raw module load plus kernarg patching); problem-to-solution cache; module-of-instructions model for fused operations |
| **Triton AOT** | Generic launch stub with trailing scratch slots |
| **CUTLASS / CK / Tensile** | Description/configuration/arguments split; per-problem workspace sizing; workspace as a sum of dim-product terms times byte rates; natural-alignment argument packing |

---

## 19. Glossary

- **UKD (Universal Kernel Descriptor):** one launchable kernel, carrying no logic of its own. It holds
  a source, either a compiled kernel or how to build it AOT, with one source per Launch for a
  multi-launch pack; concrete metadata values for the fields its engine's KMD declares; and an
  optional `priority`. Everything shared it inherits: matchers, engine, and UDD from its KDP,
  heuristic and metadata schema from that engine. It names none of them.
- **UMD (Universal Match Descriptor) / matcher:** one shared, ID-referenced matcher: a declarative
  **criteria expression** over the symbols its engine's pattern bound, deciding whether a kernel
  applies to the graph that pattern already matched. A KDP lists a set of matcher IDs; a kernel
  applies only when all of them pass. Reused across packs by ID, and validated against each engine
  it is paired with.
- **UDD (Universal Dispatch Descriptor):** the dispatch ABI, meaning argument binding and ordering,
  grid, block, shared memory, and workspace. It holds one or more Launches (one for a single-kernel
  pack, several for a multi-launch one), or names a native dispatch handler by `dispatch_symbol`.
  One per KDP, shared by every child kernel, and reused across packs by ID.
- **Criteria expression:** the declarative `{"op": [args]}` tree that forms a matcher's checks, over
  `$`-prefixed references to the symbols the engine's pattern published plus the ambient
  `$graph.*` / `$device.*` and per-kernel `$kernel.*` namespaces. Plain data the safe interpreter
  walks; it fails closed on any field the schema does not declare.
- **UED (Universal Engine Descriptor):** one engine: a stable identity, the `graph_match` stating
  how it matches a graph and publishing the symbols every consumer reads, the KMD fields it exposes
  as knobs, and its behavior/numerical notes. It names the engine's one metadata schema (KMD) and,
  optionally, its role-scoped heuristics (UHDs, arch-keyed); many KDPs may share one engine, and they all inherit its one
  match.
- **`graph_match`:** the UED member holding stage one, in one of two arms — the declarative
  **structural pattern** (`nodes`) or the **native match** (`native`), a registered C++
  function. Absent means the engine binds nothing and its packs' criteria decide alone.
- **Structural pattern:** a UED's `graph_match.nodes` block, the op nodes and named operand/result
  edges the engine matches against the graph. It runs at most once per engine per graph, and its
  binding is what a UMD's criteria, a UDD's formulas, and the UHD's features are all written over.
- **UHD (Universal Heuristic Descriptor):** one kernel-selection model that ranks the kernels fitting
  a graph and picks one. An engine names up to three by role (catalog ranking, engine-level estimate,
  candidate generator), each mapped by architecture ([RFC 0020 §4.6](0020_UniversalEngineDescriptor.md)).
- **KMD (Kernel Metadata Descriptor):** despite the name, an **engine-wide schema, not a per-kernel
  file**: one KMD per engine, named by the UED, declaring the variant fields every kernel in that
  engine carries, each with a type and optional default. It is the feature space the UHD ranks over,
  so it and the UHD are both engine-owned and change together. Each UKD fills in concrete values, and
  that completed tuple is the kernel's unique key in the engine's catalog, so the fields must be rich
  enough to tell every variant apart. Matchers read them as `$kernel.<field>`.
- **Launch:** one dispatch step in a UDD (grid, block, shared memory, argument signature) with a
  named source slot, paired at runtime with the UKD source that fills it. A UDD holds one Launch for
  a single-kernel pack; several run in order for a multi-launch pack. It is always one shared UDD per
  pack.
- **KDP (Kernel Descriptor Pack):** one cohesive file binding a **set of matchers** (referenced by ID,
  shared across packs), **one engine**, and **one dispatch descriptor**, over a **vector of child
  kernels**, so a family of kernels is not hundreds of near-duplicate files. The engine carries the
  heuristic and metadata schema, so many KDPs may share one engine while differing in their matchers
  and dispatch. One of each is intentional: a kernel whose launch ABI, engine, or matcher set differs
  belongs in a different pack.
- **UCD (Universal Composite Descriptor):** a decomposition of one graph into ordered child graphs,
  each assigned to an engine that satisfies it with its own applicability check and heuristic.
- **id / name:** every descriptor carries a stable `id`, a GUID minted by the author so ids never
  collide without a central authority, and a human-readable `name`; references (a KDP's `matchers`,
  `engine`, and `dispatch`, and a UED's heuristic roles and `metadata`) use the id.
- **ABI:** the calling convention a kernel expects, its argument layout and order plus launch
  configuration, which a UDD encodes as data.
- **SDPA:** scaled dot-product attention, the running example operation used throughout this
  document ([Section 13](#13-worked-example-sdpa-as-a-ukd) summarizes it, and the
  [worked example](./examples/0017_UniversalKernelDescriptor_WorkedExample.md) walks it in full).
- **Engine-selection heuristic / kernel-selection heuristic:** the two selection levels; the
  engine-selection heuristic (existing) picks the engine, the kernel-selection heuristic (a UHD)
  picks the kernel within it.
- **Program / Launches:** a pack's UDD resolves to an ordered sequence of Launches sharing one symbol
  table and one set of intermediate buffers; a single-Launch UDD is the one-step case.
- **Intermediate buffer:** a named scratch region with a dtype and symbolic shape, written by one
  Launch and read by later ones; workspace size is the sum of a program's regions.
- **Engine:** a named group of kernels with a stable identity; hipDNN selects among engines, then a
  UHD selects a kernel within the chosen engine.
- **Catalog:** the set of an engine's kernels that pass every matcher for one graph, built during the
  applicability query over the binding the engine's pattern produced and cached for that graph,
  keyed on each kernel's KMD value tuple. An engine whose pattern does not match the graph has an
  empty one. The UHD ranks it, knobs restrict it, and it is what "applicable" means: a non-empty
  catalog.
- **Cohort:** a bucket of problem shapes that share one measured tuning configuration. rocKE's
  threshold branches pick a cohort today; under this design each cohort is one UKD carrying that
  configuration as KMD metadata.
- **Bound token state:** the field values matching binds for one graph: the engine's pattern
  publishes the tensor fields and node attributes, and the criteria resolve `$kernel`, `$graph`, and
  `$device` alongside them. Cached with the catalog so matching, ranking, and dispatch all read
  them without recomputing them.
- **Graph id:** the identity of one graph, minted when its descriptor is finalized and stable across
  serialization round trips. Logs and graph dumps name a graph by it; no provider cache keys on it,
  because it identifies a graph object rather than its content (§8.1).
- **Inventory generation:** a counter the provider advances whenever a discovery scan changes the set
  of descriptors it can see. It is folded into the cache key, so a pack appearing or disappearing
  retires every prior cached verdict rather than leaving one stale.
- **Dormant kernel:** a UKD that is loaded, catalogued, and measurable, but not yet chosen by its
  engine's heuristic, because the UHD has not been retrained to rank it. Dormancy is the normal state
  of a newly added kernel, not a fault.
- **Scorer:** what a UHD adapter produces: a function given one kernel's metadata plus the graph and
  device features, returning that kernel's score. It is never handed the catalog, which is what makes
  knob filtering and ranking commute.
- **knobs:** the KMD fields a UED exposes for user control, named only; type and default come from
  the KMD, the legal value set from the catalog, and the reported default from the heuristic's
  top-ranked kernel.
- **Behavior / numerical notes:** hipDNN's existing per-engine annotations that a UED carries;
  behavior notes describe execution properties (for example runtime compilation), numerical notes
  describe numerical behavior (for example nondeterminism; see [RFC 0025](./0025_NumericalNotes.md)).
- **GQA:** grouped-query attention, where several query heads share one key/value head, so
  `num_heads` is a multiple of `num_kv_heads` rather than equal to it.
- **LDS:** local data share, a GPU workgroup's on-chip scratch memory. A kernel either requests it
  dynamically at launch, which a UDD's `shared_mem_bytes` describes, or sizes it internally at build
  time, in which case the launch value is zero.
- **CTA:** cooperative thread array, one workgroup's worth of threads; the unit a launch grid counts.
- **FMHA:** fused multi-head attention, the family of attention kernels that fuse the whole
  attention computation into one kernel rather than materializing the intermediate score matrix.
- **Code object:** a loadable, prebuilt GPU kernel binary.
- **kpack:** a packed multi-architecture archive of code objects.
- **hsaco:** a single prebuilt GPU code-object file (Heterogeneous System Architecture Code Object).
  Authored as a build-time input (`file`, `symbol`) and packed as-is into kpack; a runtime drop-in
  is deferred.
- **hip:** a HIP source file compiled ahead of time into a code object and packaged (covers
  hipRTC-style sources, processed AOT rather than at runtime).
- **Adapter:** a plug-in that turns one supported authoring form into something the generic engine
  can use: a loadable kernel module for a kernel source, or a scorer for a UHD. Build-only adapters
  need dependencies not shipped in the runtime; build-and-runtime adapters also work on the drop-in
  path.
- **Provider SDK:** the shared machinery and registries a provider builds on, and the home for JIT
  sources and their adapters.
- **JIT (future):** runtime kernel generation reached through the same descriptors and a JIT-source
  adapter in the provider SDK; deferred to its own follow-up RFC.
- **Escape hatch:** a named, registry-resolved handler for logic the declarative model cannot
  express, carried as a symbol name, never inline code. It stands beside a descriptor, never inside
  an expression: the operator set is closed and admits no provider hook. Two instances, both
  at pack scope: the **native criterion** (named by a UMD — reads the binding) and the **native
  dispatch handler** (named by a UDD's `dispatch_symbol` — launches the kernel). The **native
  match** (engine, `graph_match.native`) uses the same named-symbol mechanism as one of the two
  `graph_match` arms.
