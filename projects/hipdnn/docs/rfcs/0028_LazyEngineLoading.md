# RFC 0028: Operation-family tags and lazy engine loading

- Contributors: Garby Gilbert
- **Status**: Planned
- **Status notes**: Not yet built. Specifies UED 1.2 operation-family tags (`operations`, `operations_match`), UED-only plugin load with per-engine lazy completion in hip-kernel-provider, and corresponding amendments to [RFC 0020](./0020_UniversalEngineDescriptor.md). Phase 2 (lazy plugin loading in hipDNN core) is planned and non-normative.
- **Last verified**: 2026-12-04 against `develop` (c1ee75d41ba)
- **Follows**: [RFC 0020](./0020_UniversalEngineDescriptor.md)

## Table of Contents

1. [Motivation and goals](#1-motivation-and-goals)
2. [Operation-family tags (UED 1.2)](#2-operation-family-tags-ued-12)
3. [Lazy loading architecture](#3-lazy-loading-architecture)
4. [Runtime behavior, failure semantics, and concurrency](#4-runtime-behavior-failure-semantics-and-concurrency)
5. [Public surface and tooling impact](#5-public-surface-and-tooling-impact)
6. [Rollout and migration](#6-rollout-and-migration)
7. [Testing and risks](#7-testing-and-risks)
8. [Non-goals and future work](#8-non-goals-and-future-work)
9. [Phase 2: lazy plugin loading](#9-phase-2-lazy-plugin-loading)
10. [Open questions](#10-open-questions)
- [Appendix A: Evaluation method](#appendix-a-evaluation-method)

## 1. Motivation and goals

The hip-kernel-provider currently loads all descriptor-backed engines eagerly. On the first plugin load, it parses every descriptor file under every descriptor root (on the order of dozens of UEDs and hundreds of other descriptor files—KDPs, KMDs, UMDs, UDDs, UHDs, and UKDs; see [RFC 0017 § 19](./0017_UniversalKernelDescriptor.md#19-glossary)—in the source tree, growing as new engines and heuristics ship), resolves every engine's descriptor set, and builds every engine object. A process that runs only convolutions pays the parse and setup cost for SDPA, normalization, resampling, and pointwise engines it never uses.

**Goals:**
- Reduce plugin-load time and retained memory at startup.
- Reduce net end-to-end time to first result on single-family workloads: the cost of unused engines is removed from startup, and the deferred cost of matched engines must stay smaller than that saving ([Appendix A](#appendix-a-evaluation-method)).
- Keep the host-facing plugin C interface unchanged ([RFC 0005](./0005_Versioning.md)); any Plugin SDK C++ changes are additive (minor version bump).

**Core design — three linked mechanisms:**
1. **Operation-family tags.** A UED may declare `operations` (opcodes the engine can serve) and `operations_match` (`"any"` or `"only"`). Absence means the engine is considered for every graph.
2. **UED-only plugin load and per-engine completion.** Plugin load reads only `*.ued.json` and advertises every valid engine by ID and name. An engine's other descriptors are read and its state built only on its first matching graph or first by-id request.
3. **Operation gate before applicability.** The provider computes a graph's operation set once per query and skips engines whose tag does not match, without completing them.

### Alternatives considered

| Alternative | Why rejected |
|---|---|
| Tag and filter at selection only; keep eager load | Saves no startup parse or memory cost. |
| Read every KDP header at plugin load | Opens every KDP on every startup, even for unused engines. |
| Packer-emitted manifest per root | Adds a new on-disk format for a small per-file saving at current descriptor counts; revisit if counts grow by orders of magnitude. |
| Defer engine objects only; keep eager parse | Parse volume, not engine count, is the cost driver. |
| Environment variable selecting lazy or eager | Tools and tests needing the full catalog keep the eager SDK API. |
| Gate on declarative `graph_match.nodes` root opcodes | Requires converting all native engines to declarative patterns first. |

## 2. Operation-family tags (UED 1.2)

### 2.1 Schema and semantics

UED 1.2 adds two optional fields (amending [RFC 0020 § 4.2](./0020_UniversalEngineDescriptor.md#42-normative-schema)):

| Field | Req. | Type | Semantics |
|---|---|---|---|
| `operations` | no | array of string | Non-empty, deduplicated list of opcodes ([Opcode vocabulary](#23-opcode-vocabulary)). Absent means the engine is considered for every graph. |
| `operations_match` | no | string | `"any"` (default) or `"only"`. Requires `operations`. |

```jsonc
{
  "version": "1.2",
  "id": "4b1f7d52-0a9e-4c35-8d71-6e2a93c05b18",
  "name": "example:batchnorm_inference",
  "metadata": "c8e5a0d3-7f12-4b96-a2d4-19b3f6e07c55",
  "graph_match": { "native": "example.batchnorm_inference.graph_match" },
  "operations": ["batchnorm_inference", "batchnorm_inference_variance_ext"]
}
```

**Matching rules:**
- **`"any"` (default):** The engine is considered if the graph contains at least one node whose `NodeAttributes` arm maps to an opcode in `operations`. An engine for a fused graph (for example, Conv+Bias) claims the family it serves (`convolution`), not its epilogue ops.
- **`"only"`:** The engine is considered only if the graph is non-empty and **every** node maps to an opcode in `operations`. This avoids waking single-node engines (such as standalone pointwise) on fused graphs that include a pointwise epilogue.
- **Absence is the only wildcard:** There is no `"*"` opcode, keeping the vocabulary free of wildcards as in [RFC 0020 § 4.3.1](./0020_UniversalEngineDescriptor.md#431-grammar).
- **Unknown nodes stay conservative:** A node with `NodeAttributes::NONE` or an arm newer than the build's table maps to no opcode and causes the graph to pass the gate for every tagged engine (in both `"any"` and `"only"` modes), letting each engine's own `isApplicable` decide.
- **Gate, not match:** Passing the tag gate only means the engine is asked; its own `isApplicable` still decides. Omitting an op an engine can serve silently hides it for graphs lacking the listed ops.

### 2.2 Validation and versioning

- **Minor version bump (UED 1.1 → 1.2):** Both fields are optional with well-defined absence semantics. Documents labelled below 1.2 that carry `operations` or `operations_match` are rejected. Older runtimes skip 1.2 UEDs whole with a WARN ([RFC 0020 § 14.1](./0020_UniversalEngineDescriptor.md#141-the-accept-rule)).
- **Minimum version stamping:** Authoring tools stamp 1.2 if and only if a UED carries `operations` (otherwise 1.1 if slotted, else 1.0).
- **Hard errors:** An unknown opcode, empty `operations` list, duplicate opcode, `operations_match` outside `{"any", "only"}`, or `operations_match` without `operations` drops the engine at load with an ERROR and fails `hkp_pack`. A shared fixture set pins the loader and packer to identical verdicts and first messages.
- **No other descriptor type changes version.**

### 2.3 Opcode vocabulary

Opcodes follow the schema `matcher_opcode` annotations: lowercase `snake_case`, no suffix for forward ops, `_bwd` (or refined `_bwd_data` / `_bwd_filter`) for backward ops, single-word normalization names, and case-insensitive uniqueness.

| Opcode | `NodeAttributes` arm | Opcode | `NodeAttributes` arm |
|---|---|---|---|
| `batchnorm` | `BatchnormAttributes` | `layernorm_bwd` | `LayernormBackwardAttributes` |
| `batchnorm_bwd` | `BatchnormBackwardAttributes` | `matmul` | `MatmulAttributes` |
| `batchnorm_inference` | `BatchnormInferenceAttributes` | `moe_grouped_matmul` | `MoeGroupedMatmulAttributes` |
| `batchnorm_inference_variance_ext` | `BatchnormInferenceAttributesVarianceExt` | `moe_grouped_matmul_bwd` | `MoeGroupedMatmulBwdAttributes` |
| `block_scale_dequantize` | `BlockScaleDequantizeAttributes` | `pointwise` | `PointwiseAttributes` |
| `block_scale_quantize` | `BlockScaleQuantizeAttributes` | `reduction` | `ReductionAttributes` |
| `convolution` | `ConvolutionFwdAttributes` | `resample` | `ResampleFwdAttributes` |
| `convolution_bwd_data` | `ConvolutionBwdAttributes` | `resample_bwd` | `ResampleBwdAttributes` |
| `convolution_bwd_filter` | `ConvolutionWrwAttributes` | `rmsnorm` | `RMSNormAttributes` |
| `custom_op` | `CustomOpAttributes` | `rmsnorm_bwd` | `RMSNormBackwardAttributes` |
| `gdn` | `GdnAttributes` | `sdpa` | `SdpaAttributes` |
| `kda` | `KdaAttributes` | `sdpa_bwd` | `SdpaBackwardAttributes` |
| `layernorm` | `LayernormAttributes` | | |

Until the generated op-schema registry lands, the Plugin SDK carries this mapping and pins it to the `NodeAttributes` enum by test; `hkp_pack` pins its copy to the SDK table.

**Vocabulary evolution:** Adding a new opcode for a new `NodeAttributes` arm is **not** a UED version event (amending [RFC 0020 § 14.2](./0020_UniversalEngineDescriptor.md#142-what-major-and-minor-are-permitted-to-mean) for `operations`); an older runtime drops only the engine naming the unknown opcode with an ERROR. Before the first release ships a tagged UED, opcode names can change freely with the table. Once shipped, renaming, removing, or remapping an opcode is a major-version event with prior deprecation ([RFC 0005 § 4.2](./0005_Versioning.md#42-version-bumps)).

### 2.4 Tag/pattern consistency rule

Not yet built. Enforced by the loader and `hkp_pack` once declarative `graph_match.nodes` patterns exist. `operations` and `graph_match.nodes` are complementary: `operations` is the coarse UED gate deciding whether to load an engine, whereas `graph_match.nodes` is the exact matcher checked after completion.

- For `operations_match` absent or `"any"`, a UED with a `nodes` pattern is rejected unless at least one pattern node has **all** its candidate opcodes (`op` or `one_of`) in `operations`. This guarantees every graph the pattern matches passes the tag gate.
- For `operations_match: "only"`, **every** candidate opcode of **every** pattern node must be in `operations`.
- Native `graph_match` engines and untagged UEDs are exempt.

## 3. Lazy loading architecture

Descriptor loading splits into three tiers, each running only when needed:

```
 time ----------------------------------------------------------------------->

 plugin load           first completion of any engine      later completions
 |                     |                                   |
 v                     v                                   v
 Tier 0: UED stage     Tier 1: descriptor index (once)     Tier 2: engine B, C, ...
                       Tier 2: engine A
 reads  *.ued.json     reads  streaming prefix of each     reads  only the engine's
        only                  non-UED file                        own descriptors
 result every engine   result key -> candidate paths,      result shared state per
        advertised            orphan-pack check once              engine, engine object
```

### Worked example

Suppose a descriptor root holds three UEDs: `example:sdpa_fwd` (`["sdpa"]`, healthy), `example:conv_fwd` (`["convolution"]`, missing KMD), and `example:fill` (untagged).

1. **Plugin load (Tier 0):** Opens only the three `*.ued.json` files. Advertises all three IDs and inserts three proxies into `Container`.
2. **Matmul graph:** Operation set `{matmul}`. The gate skips `sdpa_fwd` and `conv_fwd` without completing them. `example:fill` (untagged) triggers Tier 1 (index built once; orphan-pack diagnostic emitted once) and Tier 2 (completes `example:fill`, logs one INFO).
3. **Convolution graph:** Operation set `{convolution}`. `example:conv_fwd` passes the gate, completes against the existing index, fails KMD resolution, logs one ERROR, and permanently declines. `example:sdpa_fwd` stays uncompleted.
4. **By-id and pinned calls:** `getEngineDetails` for `example:sdpa_fwd` bypasses the gate, completes only `sdpa_fwd`'s files, and succeeds. By-id calls for declined `example:conv_fwd` return `"Engine with ID n not found."` (`PLUGIN_ERROR`, or `INVALID` status for `getPrediction`) without re-logging. Pinned finalize for `example:sdpa_fwd` on a matmul graph returns `BAD_PARAM` because the gate applies.
5. **Unload/reload:** Under `HIPDNN_PLUGIN_UNLOAD_EAGER`, destroying the last handle unloads the library; the next handle reruns Tier 0 and retries `example:conv_fwd` on its next convolution graph, logging its ERROR once per load cycle.

### 3.1 Tier 0: UED stage (at plugin load)

Plugin load walks every descriptor root and opens **only** `*.ued.json` files (native symbols are registered beforehand, and the eager resolver calls the same function so rules stay single-sourced):

1. Parse each UED's metadata (`id`, `name`, `sdk_version`, `operations`, `operations_match`, source path).
2. Apply `HIPDNN_DISABLE_ENGINES` **before** name-collision rules: a disabled engine is not advertised, but its ID is kept so Tier 1's orphan-pack check still recognizes it.
3. Enforce UED `id`/`name` conflict rules ([RFC 0020 § 13.2.1](./0020_UniversalEngineDescriptor.md#1321-duplicate-detection-descriptor-id-and-name)) and check local engine-id collisions.
4. Register each surviving engine's name.
5. Run `graph_match` pre-flight (native symbol lookup or declarative pattern compile).
6. Advertise every engine that passed steps 2–5.

### 3.2 Tier 1: descriptor index (at first completion of any engine)

Built once on the first completion of any engine—never at plugin load.

- **Streaming prefix read:** Streams each non-UED file through an aborting parser without buffering whole files, stopping once leading keys are read. A KDP carries `version`, `id`, and `engine` before `kernelDescriptors` on the fast path (taking `arch`, `name`, `matchers`, `dispatch`, and `slot` when they precede the kernels, and `arch` for standalone UKDs); if an authored KDP places a required header key (`version`, `id`, or `engine`) after `kernelDescriptors`, Tier 1 falls back to the loader's two-pass scan. A repeated `kernelDescriptors` array is caught at Tier 2 full parse.
- **Keying and per-architecture seam:** Non-KDP/non-UKD descriptors are keyed by `id`; standalone UKDs by `(id, arch)`. Each KDP is keyed by its own `(id, arch)` for collision resolution and looked up by `(engine id, arch)`. A KDP whose `arch` follows `kernelDescriptors` is indexed under `(id, engine)`, and its `(id, arch)` is resolved by the Tier 2 full parse. This RFC loads every architecture of a completed engine; the `(engine id, arch)` lookup lets a future per-architecture loader restrict Tier 2 completion to the active device's architecture with no descriptor format change.
- **Deferred collision resolution:** For each key, the index records all candidate paths in root order with their prefix keys and **never full-parses colliding files**. Multi-arch installs duplicate shared KMDs, UMDs, UDDs, and UHDs verbatim across arch shards, so full-parsing collisions in Tier 1 would defeat laziness. Resolution runs in Tier 2 only for keys referenced by a completing engine:

  | Outcome | Rule (in root order) |
  |---|---|
  | **Settle** | The earliest root holding a valid definition settles the key. |
  | **Collapse** | Multiple identical valid definitions in the same root collapse to one. |
  | **Poison** | Differing valid definitions in the same root poison the key (unresolved). |
  | **Refuse** | A differing definition in a later root is refused; the settled definition stands. |
  | **Fall through** | A candidate failing parse, version-gate, or Tier 2 full-parse disagreement with indexed prefix keys—or a settled file whose body fails to parse—falls through to the next retained candidate. |

- **Whole-tree diagnostics:** Orphan packs—KDPs whose `engine` ID matches no parsed UED—are reported once at index build. Unresolved references are completion diagnostics in Tier 2. The unreferenced-standalone-kernel diagnostic requires scanning every KDP body and is **dropped from the lazy runtime path** so a standalone UKD never forces full-parsing all engines' packs; it remains in the eager validation tools ([Public surface and tooling impact](#5-public-surface-and-tooling-impact)).
- **Two read moments:** UEDs are read at plugin load and non-UEDs at index build; files added after index build are seen only after a plugin library reload.
- **Hand-written engines:** The SDK adds no UHD lookup for hand-written engines. Until `ASM_SDPA_ENGINE` becomes a UED-backed ingestor engine, `AsmSdpaEngine` defers `bindDeclaredL1Models()` from its constructor to its first `getPrediction()` call behind a `std::call_once` guard (provider-local, zero new SDK surface) so `hipdnnCreate()` opens no non-UED files.
- **Design-time index fallback:** Opening every non-UED file at first completion has a cost. [Appendix A](#appendix-a-evaluation-method) compares the index build against an alternative pass that full-parses all non-KDP files and header-reads all KDPs at first completion. The design adopts that fallback **only** if `index time / fallback time >= 0.5` on every single-shard root and on the multi-arch root; otherwise the index stays so multi-arch installs never full-parse duplicated non-KDPs at first completion. If chosen, non-KDP files are parsed once at first completion while each engine still parses only its own KDPs.

### 3.3 Tier 2: per-engine completion

Triggered on the first graph passing an engine's gate, the first graph for an untagged engine, or the first by-id request for that engine. Completion:

1. Resolves only the engine's referenced descriptors through the index (KDPs, UED's KMD and UHDs, KDPs' UMDs, UDDs, and UKDs), applying the root-order resolution rules above and caching each parsed file once.
2. Runs the remaining per-engine checks (matcher, dispatch, and score symbols; KMD and knob validation; pack drops).
3. Builds the engine's shared state manager.

**Host-only contract:** Completion performs host work only—no device or pinned-host allocations, no code-object loads, and no synchronization. This preserves the support-query contract ([PluginDevelopment.md](../PluginDevelopment.md)) and leaves concurrent `hipGraph` captures intact. Code objects continue to load at plan build or deserialization.

## 4. Runtime behavior, failure semantics, and concurrency

### 4.1 Operation gate and applicability parity

The provider's `ApplicabilityManager` computes a graph's operation bitmask once per `collectApplicableEngineIds` call from each node's `attributes_type()` (no allocation, no attribute deserialization, and no out-of-range shift on unknown/`NONE` arms) and applies each engine's mask and match mode before querying the engine—and thus before completion. A skip logs nothing.

- Applies across all applicability paths (staged, guarded sequential, and base fast path; base fast path is taken only when no engine has a schema or operation guard).
- Untagged engines and hand-written engines are always considered.
- Pinned engine IDs reach the plugin through applicability (`EngineDescriptor::finalize` → `isEngineApplicable`), so the gate applies to pinned graphs.
- **Order and parity:** Applicable-ID order is the engine manager's `unordered_map` iteration order followed by `ENGINE_ORDER_RULES` rotation (not definition order). Because the manager is populated in definition order at `Container` construction and never mutated, the order matches an eager manager holding the same advertised engines (differing from an eager load of the same tree only when a declining engine is present). Staged and sequential paths return identical IDs.

### 4.2 Advertise-then-complete and decline semantics

This RFC amends RFC 0020 ([§ 11.2](./0020_UniversalEngineDescriptor.md#112-registration-timing), [§ 12](./0020_UniversalEngineDescriptor.md#12-engine-registration), [§ 13](./0020_UniversalEngineDescriptor.md#13-validation), [§ 15](./0020_UniversalEngineDescriptor.md#15-lifecycle-and-operational-policy)) from "registered before serving" to **advertise-then-complete**:

- **Advertised set:** Every UED passing Tier 0 is advertised (name → 64-bit ID) before any graph is served. An advertised engine is not guaranteed to construct; the advertised set is a superset of what an eager load constructs.
- **Stage assignment of checks:** Checks reading only the UED ([RFC 0020 § 13.1](./0020_UniversalEngineDescriptor.md#131-structural-validation) field contract, `id`/`name` uniqueness, disabled-engine filter, and `graph_match`) run in Tier 0 (failing drops the engine before advertisement). Checks reading any other descriptor (`metadata` and heuristic reference resolution, knob subset, one-model-per-metric, matcher/dispatch/score symbols, published symbol set per consumer, and pack checks) run in Tier 2.
- **Completion failures:** Each Tier 2 check keeps its eager outcome, except that an engine-level failure declines instead of dropping (and exceptions are caught inside the completion memo so an invalid engine never breaks selection):

  | Failure class | Examples | Effect |
  |---|---|---|
  | **Engine-level** | Any failure that drops an engine during eager resolution: zero loadable packs (unslotted engines only; a slotted engine with an empty slot completes and is applicable to no graph, [RFC 0021 § 8](./0021_KernelSlots.md#8-validation)), missing/conflicted `metadata` KMD or invalid knob reference (engine-wide or per-slot), unregistered matcher/dispatch symbol, slot ranker declaring `score.metric`, state-manager failure, the first engine-build failure (before any engine object for the engine was built), or a file vanishing before completion | Permanently **declines** the engine for the plugin library's lifetime; logs one ERROR naming the engine and the cause, after the resolver's own diagnostic for the failing descriptor. An engine-build failure after an engine object for the engine was built does not decline it: it fails only that build, so the requesting `Container` gets no engine object, and logs one WARN (`engine '<name>' failed to build an engine object: <cause>`); the engine stays available and the next `Container` builds again. |
  | **Pack-level** | Bad KDP, dangling matcher UUID, kernel/KMD mismatch | Drops only that pack; engine keeps its other packs. |
  | **UHD reference** | Missing/invalid UHD in `sort_kernel_catalog` (engine-wide or per-slot), `predict_engine`, or `predict_applicable_kernels`, or one-model-per-metric rule violation | Logs one ERROR, disables only the affected `(metric, arch)` pairs or slot/arch entry without falling back to `default`, and keeps the engine available with declared-order fallback. |

**Declined-engine observable surface** (matches an advertised engine whose construction returns null):
- Engine ID stays advertised; applicability omits it.
- Pinned-engine finalize returns `BAD_PARAM` ("not applicable").
- `getEngineDetails`, `enumerateCandidates`, `getMaxWorkspaceSize`, and `initializeExecutionContext` return `INVALID_VALUE` `"Engine with ID n not found."` (raised by the declined proxy itself, since `EngineManager::getEngine` finds the proxy), wrapped as `PLUGIN_ERROR`.
- `getPrediction` returns prediction status `INVALID` with `"Engine with ID n not found."` in `reason` (not `PLUGIN_ERROR`).
- Plan restore never consults the engine manager and is unaffected.

### 4.3 By-id calls and plan restore

- **By-id calls:** `getEngineDetails`, `enumerateCandidates`, `getPrediction`, `getMaxWorkspaceSize`, and `initializeExecutionContext` complete the target engine with no operation filter and forward to it (or return the decline surface above).
- **Plan restore:** hipDNN core routes `createExecutionContextFromSerialized` to the owning plugin by engine ID; the provider never consults the engine manager and completes nothing.

### 4.4 Proxy engine, concurrency, and lifetime

- **Provider-local proxy and construction invariant:** Each advertised engine occupies its slot in the engine manager via a provider-local proxy implementing `IEngine` and `IStagedApplicability` (so staged applicability covers it), inserted in definition order at `Container` construction. `Container` passes each UED's operation mask, match mode, and `sdk_version` (as max graph schema) to `ApplicabilityManager::addEngine` at construction; engine-manager order and staged-vs-sequential selection are fixed there and the registry is written only in the constructor. The SDK's `EngineManager` and `ApplicabilityScope` do not change.
- **Three `std::call_once` latches:**
  1. *Library-wide descriptor index latch:* builds the Tier 1 index once on first completion and logs one INFO summary line (indexed file count and elapsed time).
  2. *Library-wide per-engine completion memo:* completes shared state once (shared across `Container`s of one library load) or catches any exception and records a decline; logs one INFO line on success or one ERROR on failure. Once complete, shared state is immutable and shared without further locking.
  3. *Per-proxy engine latch:* builds the proxy's engine object once from completed shared state (the `Container` is shared across all live handles via `SharedContainerManager`).
- **Reload safety (`HIPDNN_PLUGIN_UNLOAD_EAGER`):** All lazy state lives in explicit library-owned objects (not process-wide state) and completed state is held by `shared_ptr`. Unloading and reloading the plugin library cleanly rebuilds Tier 0–2 state and retries any prior decline once per load cycle.

## 5. Public surface and tooling impact

| Surface | Change | Consumer impact |
|---|---|---|
| `EngineDescriptor` | Adds `operations` (C++ vector of opcodes; an empty vector means the key is absent, whereas an empty JSON array is a load error) and `operationsMatch` (enum defaulting to `"any"`); included in `operator==`. | Source-compatible; existing code compiles unchanged. |
| Plugin SDK opcode header | New installed header: opcode ↔ `NodeAttributes` table, operation mask type, mask build/test helpers. | Additive. |
| Plugin SDK lazy catalog header | New installed header: Tier 0 UED stage, Tier 1 index, Tier 2 per-engine completion, and fallback pass entry point. | Additive. |
| UED loader & `hkp_pack` | Accept `operations` / `operations_match` at UED 1.2; reject below 1.2; validate vocabulary and match mode. | Producers stamp 1.2 iff `operations` is present. |
| Plugin SDK version | Additive minor version bump ([RFC 0005 § 4.2](./0005_Versioning.md#42-version-bumps)). | Consumers gating on SDK version. |
| Provider internals | Provider-local proxy engine; `ApplicabilityManager` gains operation mask and match-mode gate; `AsmSdpaEngine` defers `bindDeclaredL1Models()` to first `getPrediction()` behind `std::call_once`. | Internal to hip-kernel-provider. |
| Plugin C ABI, SDK `EngineManager`, eager loader APIs | Unchanged. | None. |

**Tooling:** `loadValidatedDescriptorSets`, `loadDescriptorCatalog`, and provider discovery functions keep their eager behavior unchanged for validate/list tools, census (verifying loaded engines match staged UEDs), and pack tests—including whole-tree checks that inspect every KDP body (such as unreferenced standalone kernels). No environment variable selects lazy vs eager mode.

**RFC 0020 amendments:** [RFC 0020](./0020_UniversalEngineDescriptor.md) is updated with pointers at [§ 4.2](./0020_UniversalEngineDescriptor.md#42-normative-schema) (new fields and completion-stage resolution), [§ 11](./0020_UniversalEngineDescriptor.md#11-when-a-ued-is-loaded-and-registered)–[§ 12](./0020_UniversalEngineDescriptor.md#12-engine-registration) (two-stage load, advertise-then-complete, split pre-flight, query-thread concurrency), [§ 13](./0020_UniversalEngineDescriptor.md#13-validation) (stage assignment of checks), [§ 14.2](./0020_UniversalEngineDescriptor.md#142-what-major-and-minor-are-permitted-to-mean) (opcode-addition policy), and [§ 15](./0020_UniversalEngineDescriptor.md#15-lifecycle-and-operational-policy) (decline-on-failure).

## 6. Rollout and migration

- **Landing and merge gate:** Format and runtime land together in one implementation PR after this RFC is accepted. A passing [Appendix A](#appendix-a-evaluation-method) measurement record—covering both single-shard roots and the multi-arch root on the shipped tree built with `HIPKERNELPROVIDER_ENABLE_FLYDSL=ON`—gates merging the implementation PR.
- **Producers and shipped UEDs:** IngestorGenerator, FlyDSL generator, `hkp_pack`, and hand-authored UEDs emit/validate `operations`. Every shipped UED carries `operations` (checked against its `graph_match` and applicability code) and keeps its existing engine ID and name (verified by census).
- **Single-node engines (`operations_match: "only"`):** `standalone_pointwise` ships `operations: ["pointwise"]` with `operations_match: "only"` so fused graphs with pointwise epilogues skip it. Other shipped single-node engines that reject `nodeCount() != 1`—such as `flydsl_rmsnorm`, `flydsl_rmsnorm_bwd`, `Gfx950ConvFwdAot`, `Gfx950ConvDgradAot`, and `Gfx1250ConvDgradAot`—can likewise ship `operations_match: "only"` to skip fused graphs.
- **Helper engines:** Any shipped UED that admits no graphs directly and whose kernels another engine loads via `helperKernel()` is tagged with its users' family and listed in the mis-tag guard's explicit exemption list. Today `flydsl_sdpa_dropout_mask` and `flydsl_sdpa_head_pad` are the two, both tagged `["sdpa"]` so census needs no exceptions (meaning every SDPA graph completes two inert engines, reflected in the SDPA-forward measurement of [Appendix A](#appendix-a-evaluation-method)).
- **Test, example, and drop-in UEDs:** Test UEDs exercising absence stay untagged. Third-party or drop-in UEDs without `operations` keep working (always considered); drop-in UEDs with `operations` load lazily like shipped ones.
- **Compatibility and reversibility:** 1.0 and 1.1 UEDs load unchanged. Because UED 1.2 and lazy loading land together, rolling back across `1.1 → 1.2` rolls back the plugin binary and descriptor tree **together** (a `1.1`-capped binary skips `1.2` UEDs whole with a WARN). Once a `1.2`-aware runtime ships, format and runtime revert independently: an eager `1.2`-aware runtime ignores `operations`, and a lazy runtime treats untagged UEDs as always considered. `HIPDNN_DISABLE_ENGINES` remains the per-engine kill switch.

## 7. Testing and risks

### 7.1 Testing plan

Reusing the [RFC 0020 § 16](./0020_UniversalEngineDescriptor.md#16-testing) tiers, the implementation adds:

- **Schema & vocabulary:** UED 1.0/1.1/1.2 loading, rejection of `operations` or `operations_match` in documents labelled below 1.2, invalid-field rejections (pinned identically between loader and `hkp_pack` via shared fixtures), SDK-to-`NodeAttributes` and `hkp_pack`-to-SDK vocabulary pins, and unknown/`NONE` arm conservatism.
- **UED-only load:** Corrupt non-UED files beside a valid UED are never opened at plugin load, including on default builds with `ENABLE_ASM_SDPA_ENGINE=ON` (`AsmSdpaEngine` binds its L1 models only on first `getPrediction()`).
- **Index:** Streaming prefix reads that never buffer whole files (including garbage KDP bodies, late-`arch` authored KDPs resolving the same `(id, arch)` as a full parse, standalone UKDs, and repeated `kernelDescriptors` caught at completion). Under the index path, colliding non-KDPs and non-matching engines' non-UEDs are never parsed (including when a standalone UKD is present); under the [Appendix A](#appendix-a-evaluation-method) fallback, non-KDPs are parsed once at first completion while non-matching KDP bodies stay unparsed.
- **Completion parity:** Engine-by-engine parity with eager load on multi-root/multi-shard trees (collapse, poison, refuse, parse/prefix-mismatch fall-through, settled-file body-parse fall-through to the next retained candidate, pack drops, decline with one ERROR).
- **Advertised-set differential:** Advertised records match eager load modulo engines dropped only in Tier 2.
- **Mis-tag guard:** Across every shipped engine, every claimed architecture (via a GPU-free device-resolver test seam), and a graph set covering every served `NodeAttributes` arm plus fused graphs, admitted IDs with and without the operation filter must match. Every engine must be admitted at least once, except the helper exemption list (`flydsl_sdpa_dropout_mask`, `flydsl_sdpa_head_pad`), which is explicit and never derived from an engine's behaviour, and for which filter equality still runs. Census verifies loaded engines equal staged UEDs; unpacked engines report as not covered.
- **Gate, parity, and order:** Staged, guarded sequential, and base fast paths agree; gated-out engines never complete (verified by completion count, not only admitted IDs); `"only"` skips fused graphs and accepts single-family graphs while `"any"` completes on fused graphs; unknown arms pass `"only"`; the graph's mask is computed once per call; hand-written engines and by-id calls bypass the gate; in-process order differential matches eager manager.
- **By-id, restore, concurrency, and lifetime:** All five by-id calls complete without filtering; declined surface matches [§ 4.2](#42-advertise-then-complete-and-decline-semantics); plan restore completes nothing; concurrent threads racing index build, completion, and proxy init run each once; `HIPDNN_PLUGIN_UNLOAD_EAGER` unload/reload re-completes and retries declines.
- **Host-only completion:** Completion triggers zero HIP device/pinned allocations, code-object loads, or synchronizations.
- **Census, CI coverage & measurement:** Every packed UED has valid `operations` and unchanged ID/name. The shipped-tree mis-tag guard, census, and zero-non-UED-at-load test run in `hipdnn-linux-l1-census` (reusing its packed multi-arch FlyDSL shards, GPU-free) and `hipdnn-windows-superbuild`. [Appendix A](#appendix-a-evaluation-method) runs on the shipped tree (`HIPKERNELPROVIDER_ENABLE_FLYDSL=ON`) across every single-shard root and the multi-arch root.

### 7.2 Risks

| Risk | Impact | Mitigation |
|---|---|---|
| Tag omits a served op | Engine is silently never selected. | Checked against engine matcher code; mis-tag guard; future tag/pattern consistency check. |
| Tier 1 opens every non-UED file | Cost shifts from plugin load to first completion. | Measured in [Appendix A](#appendix-a-evaluation-method); design-time fallback if `index time / fallback time >= 0.5` on every root. |
| First-matching-query latency | Deferred parse runs on first matching query. | Reported separately and gated on net end-to-end ratio `< 1` ([Appendix A](#appendix-a-evaluation-method)). |
| Advertised engine declines | Listing does not guarantee constructibility. | Documented contract; one ERROR logged at completion; matches eager failure surface; `hipdnn_validate_descriptors` diagnoses descriptor trees offline when logging is off. |
| Late or eager-only diagnostics | Orphan packs appear at first completion; unresolved refs at engine completion; unreferenced standalone kernels only in eager tools. | Documented; default log level is off; eager validation tools keep full checks. |
| Descriptor mutated between Tier 0 and Tier 2 | Engine declines for the library's lifetime. | Handled as a standard completion failure; retried on reload. |
| Opcode churn before op-schema registry lands | Table, shipped tags, and packer copy could drift. | Single SDK table pinned to `NodeAttributes` and `hkp_pack`; post-release changes follow major-version policy. |

## 8. Non-goals and future work

**Non-goals:**
- Declarative `graph_match.nodes` parser, op-schema registry, and root-opcode index.
- Phase 1 operation tags for non-descriptor providers (MIOpen, hipBLASLt); addressed by Phase 2.
- Ahead-of-time/deviceless operation or an env var toggling lazy/eager loading.

**Future work:**
- Per-architecture KDP filtering: restrict Tier 2 completion to the active device's architecture using the Tier 1 `(engine id, arch)` lookup seam (follow-up work inside hip-kernel-provider, independent of Phase 2).
- Replace the SDK opcode table with the generated op-schema registry and enforce the [tag/pattern consistency rule](#24-tagpattern-consistency-rule).
- Derive `operations` automatically from declarative pattern root opcodes.
- Convert `ASM_SDPA_ENGINE` to a UED-backed ingestor engine, removing the hand-written transition exception.
- Remove `.ued.json` packaging for helper engines (`flydsl_sdpa_dropout_mask`, `flydsl_sdpa_head_pad`) once `helperKernel()` no longer needs UED-backed helpers, eliminating the mis-tag guard exemption and inert SDPA completions.
- Implement Phase 2 lazy plugin loading in hipDNN core.

## 9. Phase 2: lazy plugin loading

Not yet built. Phase 2 is a separate, later body of work in hipDNN core (specified in a future amendment); this section is non-normative.

**Why:** Today `hipdnnCreate` loads every engine plugin library (pulling in MIOpen and hipBLASLt and their static initializers) and creates per-handle library handles (`miopenCreate`, `hipblasLtCreate`) regardless of which operations the process runs. Load failures also affect processes that never need the failing plugin. Heuristic plugins stay eager; the load and handle cost sits in engine plugins.

**Proposed direction:**
- Engine plugins may ship an optional host-side sidecar beside their shared library declaring the opcodes they serve (reusing the [opcode vocabulary](#23-opcode-vocabulary)). Plugins without a sidecar load eagerly as today.
- Core represents a plugin with a sidecar as a lazy surrogate and skips it in `EnginePluginResourceManager::queryApplicableEngineIds` when the graph does not match, loading the real library only on first matching need.
- The hip-kernel-provider's sidecar is generated at build time from Phase 1 UED tags (keeping `"any"` unions and `"only"` sets distinct if split declarations are adopted) plus its hand-written engines (`ASM_SDPA_ENGINE`—transitional until converted to a UED-backed engine—and optional `HIP_FLASH2_ENGINE`). An untagged engine forces every family; a dormant pack emits no sidecar (never a stale one); and runtime root overrides (`HIPDNN_DESCRIPTOR_DIR`, `HIPDNN_DESCRIPTOR_RUNTIME_DIR`, `HIPDNN_DESCRIPTOR_PATH`) can introduce drop-in UEDs absent from the build-time sidecar.
- Core adds a generic per-plugin disable switch (acting before library load) and can later load surrogates in heuristic-predicted order.

**Design questions Phase 2 must settle:**
1. **Engine enumeration and by-id lookup without loading:** Whether the sidecar carries engine IDs/names (verified after load) or enumeration/by-id/plan-restore calls load surrogates, and how core updates its memoized engine index on late load.
2. **Sidecar format, naming, trust, and match rule:** Distinct filename and schema (including plugin API version, override support, build-hash binding, and unknown-opcode handling); wildcard spelling (omitted list vs `"*"`); and match rule (`"any"` presence, primary-node classification, or split `"any"` + `"only"` declarations—where the plugin is asked when the graph intersects the `"any"` families or is non-empty and a subset of one `"only"` set—so MIOpen's standalone pointwise does not wake on fused pointwise epilogues).
3. **Soundness and caches:** Authoring and mis-tag guarding hand-written sidecars (MIOpen, hipBLASLt)—including GPU-free cross-checking against committed integration-test support claims (`support_matrix_units.py`)—and how exact/autotune caches interact with heuristic-ordered loading.
4. **Concurrency, per-handle creation, and execution contract:** Lazy per-handle creation vs eager backfill (propagating streams and log levels), and how deferring `miopenCreate`/`hipblasLtCreate` reconciles with [PluginDevelopment.md](../PluginDevelopment.md) and `hipGraph` capture (contract revision, warm-up API, or opt-in eager load).
5. **Failure, teardown, packaging, and probes:** Decline lifetime on late load failure, exit-hook registration and `hipdnnSetPluginUnloadMode_ext` behavior, generic disable-switch naming/sanitization, deterministic plugin order, TheRock artifact packaging for non-library files, and updating probes that assume eager plugin load plus baseline measurements.

## 10. Open questions

1. **Index vs full non-KDP fallback:** Decided by the [Appendix A](#appendix-a-evaluation-method) wall-clock comparison across single-shard and multi-arch roots.
2. **Final opcode names:** Aligned to the op-schema registry once its review closes (for example, `rmsnorm` naming).
3. **Plugin SDK minor-version ordering:** Depends on whether this implementation or the declarative pattern work merges first.

## Appendix A: Evaluation method

This appendix fixes the measurement design; no startup, memory, or slope floors appear here. All floors and rules are recorded before data collection and kept with the measurement record.

- **Trees:** Baseline is measured at the base commit of the implementing PR on the shipped tree built with `HIPKERNELPROVIDER_ENABLE_FLYDSL=ON` (this option defaults to `OFF` in `dnn-providers/hip-kernel-provider/CMakeLists.txt`). Measurements cover **every single-shard root** (each packed architecture) and the **multi-arch root** (all packed shards installed together, where `pack_arch` duplicates shared non-KDP files across shards). The tree with rocKE engines enabled is reported only (convolution and large-attention workload).
- **Non-matching counters:** On a workload passing no engine's gate: non-UED files opened at plugin load, engines completed (from completion INFO logs), and descriptor bytes read at plugin load (must come exclusively from `*.ued.json`). Exact and deterministic.
- **Per-phase startup ratio:** Discover and create phases of plugin load, new vs eager (median and spread over repeated runs, with whole-process load reported alongside), per single-shard root and on the multi-arch root.
- **Attributable memory ratio:** Retained memory after create minus memory after library load, new vs eager, per single-shard root and on the multi-arch root.
- **Scaling slope:** Startup time and attributable memory per added unmatched engine and per added kernel (least-squares fit on each single-shard root grown with cloned families using fresh UED IDs/names), new vs eager.
- **First matching query:** Latency of the first query completing engines reported beside the eager cost of loading those engines' files. Enters the verdict only through net end-to-end time.
- **Net end-to-end time:** On single-family workloads (SDPA forward and RMSNorm forward), time from start of plugin load through the first matching query result (discover + create + Tier 1 + Tier 2), new over eager (median ratio and spread), per single-shard root and on the multi-arch root. Per-phase split stays reported separately. The floor is a ratio strictly under 1; a spread straddling 1 is re-measured once with a larger sample per the measurement record.
- **Index fallback:** Wall-clock comparison of the Tier 1 index build against the alternative pass (full parse of non-KDPs + header-only read of KDPs), on every single-shard root and on the multi-arch root. The fallback is chosen only if `index time / fallback time >= 0.5` on every single-shard root and on the multi-arch root. The same comparison is also cross-checked on Windows NTFS (informational, reported beside the Linux result).
- **Verdict:** The design is rejected if, on the non-matching workload, any non-UED file is opened/read at plugin load or any engine completes; if any startup or memory ratio floor is missed on any single-shard root or the multi-arch root, or any scaling-slope floor is missed on any single-shard root; or if the net end-to-end median ratio is not under 1 on any single-shard root or the multi-arch root for either single-family workload.
