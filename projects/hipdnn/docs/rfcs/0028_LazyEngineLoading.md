# RFC 0028: Operation-family tags and lazy engine loading

- Contributors: Garby Gilbert
- **Status**: Planned
- **Status notes**: Not yet built. This RFC specifies the `operations` and `operations_match` UED keys (UED 1.2), a plugin load that reads only `*.ued.json` and per-engine completion on the first graph that needs an engine, and amends [RFC 0020](./0020_UniversalEngineDescriptor.md) § 4.2 and § 11 to § 15. Phase 2, lazy plugin loading in hipDNN core (§ 19), is planned and not specified.
- **Last verified**: 2026-12-04 against `develop` (c1ee75d41ba)
- **Follows**: [RFC 0020](./0020_UniversalEngineDescriptor.md)

## Table of Contents

1. [Summary and relationship](#1-summary-and-relationship)
2. [The `operations` UED key](#2-the-operations-ued-key)
3. [Opcode vocabulary and `NodeAttributes` mapping](#3-opcode-vocabulary-and-nodeattributes-mapping)
4. [Versioning](#4-versioning)
5. [Load tiers](#5-load-tiers)
6. [Amendment to RFC 0020 § 11.2 and § 12](#6-amendment-to-rfc-0020--112-and--12)
7. [Pre-filter and parity](#7-pre-filter-and-parity)
8. [Concurrency and lifetime](#8-concurrency-and-lifetime)
9. [By-id paths and plan restore](#9-by-id-paths-and-plan-restore)
10. [Tooling](#10-tooling)
11. [Per-architecture loading seam](#11-per-architecture-loading-seam)
12. [Tag/pattern consistency rule](#12-tagpattern-consistency-rule)
13. [Worked example](#13-worked-example)
14. [Public surface changes](#14-public-surface-changes)
15. [Rollout and migration](#15-rollout-and-migration)
16. [Testing](#16-testing)
17. [Compatibility and risks](#17-compatibility-and-risks)
18. [Non-goals and future work](#18-non-goals-and-future-work)
19. [Phase 2: lazy plugin loading](#19-phase-2-lazy-plugin-loading)
20. [Open questions](#20-open-questions)
21. [Glossary](#21-glossary)
- [Appendix A: Evaluation method](#appendix-a-evaluation-method)

## 1. Summary and relationship

The hip-kernel-provider builds its descriptor-backed engines eagerly. The first plugin-load call parses every descriptor under every descriptor root, resolves every engine's descriptor set and builds a state manager for each, and every `Container` then builds every engine object. A process that runs only convolutions pays that cost for the SDPA, normalization, resampling and pointwise engines it never selects.

The goal is a lower plugin-load time and a lower memory footprint at plugin load, with no regression, and a reduction, in end-to-end time to the first result for a workload that uses one operation family. The cost an unneeded engine imposes is removed from startup; the cost of the engines a graph does need moves to that graph's first matching query and must be smaller than the saving. Appendix A measures both phases and judges the design on their sum.

The scale is set by file counts. The source tree of the provider's shipped descriptors (`dnn-providers/hip-kernel-provider/src/engines/kernel_ingestor_engine/descriptors`) holds 33 UED files and 220 other descriptor files: 13 KDP, 35 KMD, 37 UMD, 42 UDD and 93 UHD, and no UKD. These counts describe the source tree, not a packed build: a build packs the families its options enable. The eager load reads every such file in every root. The cost is the parse of kernel entries and the state-manager build, not the engine count, so the saving comes from not reading an engine's descriptors at all; Appendix A fixes how it is measured.

This RFC specifies three linked mechanisms:

- **An operation-family tag.** A UED may carry `operations`, the list of operation families, named by opcode (§ 3), that its engine can serve (§ 2). Absence means the engine is considered for every graph.
- **UED-only plugin load and per-engine completion.** Plugin load reads only `*.ued.json` and advertises every valid engine by id and name. An engine's other descriptors are read, validated and turned into an engine at its first completion: the first graph that passes its gate (§ 2.2), or the first by-id request (§ 5, § 6).
- **An operation gate before applicability.** The provider's applicability manager computes the set of operations a graph holds once per query and never asks, and so never completes, an engine whose gate the graph does not pass: no listed family for `"any"`, a node outside the list for `"only"` (§ 2.2, § 7).

§ 13 walks a three-engine tree through load, two graphs, a by-id call and a reload.

### 1.1 Relationship to other RFCs and work

- **[RFC 0020](./0020_UniversalEngineDescriptor.md).** This RFC follows RFC 0020 and amends it at the places below. The amendments to the § 4.2 note, to § 13, to § 14.2, to the § 15 load-failure bullet and to the `metadata` row are pointers. Nothing else in RFC 0020 changes.

  | RFC 0020 | Amended text | Defined in |
  |---|---|---|
  | § 4.2 field table | Adds the optional `operations` and `operations_match` fields; a note above the table says that cross-descriptor resolution in the `sort_kernel_catalog`, `predict_engine`, `predict_applicable_kernels`, `metadata` and `knobs` rows runs at completion, that a `metadata` or `knobs` failure declines the engine, and that a UHD reference failure disables only the affected `(metric, arch)` pairs and leaves the engine available, except that a slot ranker declaring `score.metric` declines it; the `metadata` row keeps its pointer to completion-stage resolution | § 2, § 6.5 |
  | § 11.1 Ingestion paths | One complete load becomes UED-stage validation at load plus completion-stage validation per engine | § 5 |
  | § 11.2 Registration timing | "registered before any graph is served" becomes "advertised before any graph is served"; construction may be deferred; a failed completion declines | § 6 |
  | § 11.3 Concurrency and § 15 concurrency bullet | The UED stage stays on the serialized load path; completion runs on query threads behind once-latches | § 8 |
  | § 12 Engine Registration, step 2 and the closing paragraph | The `graph_match` pre-flight stays at load; matcher, dispatch and score pre-flight and everything else that reads another descriptor moves to completion; a completion failure declines the engine | § 6 |
  | § 13 introduction, § 13.2 reference-resolution and native-symbol bullets, § 13.3 | Pointers: each check runs at the stage § 6.5 gives, and a completion-stage failure declines the engine | § 6.3, § 6.5 |
  | § 14.2 permitted values | Pointer: adding an opcode to the `operations` vocabulary is not a version event; renaming or removing one is a major-version event | § 3.4, § 3.5 |
  | § 15 load-failure bullet | Pointer: a completion failure declines the engine instead of skipping it | § 6.3 |

  RFC 0020 § 13 defines what each validation check is. This RFC fixes the stage at which each runs (§ 6.5).
- **#13177 (not merged).** The opcode vocabulary is the one defined by the op-schema work of RFC 0020 § 5 and Appendix B, as developed in #13177. The `graph_match.nodes` pattern of RFC 0020 § 4.3 and the `operations` tag are complementary (§ 2.5).
- **[RFC 0017](./0017_UniversalKernelDescriptor.md) § 8.1.** Resolving an engine's descriptors on its first applicability query is the order RFC 0017 § 8.1 gives. § 6.4 states why a loader that advertises only constructible engines must resolve at load and what this RFC trades for the later resolution.
- **Per-architecture descriptor loading** (future work) consumes the seam of § 11.
- **Plugin ABI.** The host-facing plugin contract does not change: no entry point, flatbuffer table or version constant of the plugin C interface changes ([RFC 0005](./0005_Versioning.md) § 4.2).
- **Plugin SDK C++ API.** Additive only: a minor version bump under [RFC 0005](./0005_Versioning.md) § 4.2. The eager loading API keeps its signatures. § 14 lists the surface.
- **Phase 2: lazy plugin loading** (planned, § 19). § 1 to § 18 are Phase 1. Phase 2 is a later body of work that applies the same operation-family gate in hipDNN core, to whole engine plugins. It builds on the vocabulary of § 3 and changes nothing in Phase 1.

### 1.2 Rejected boundaries

| Boundary | Why rejected |
|---|---|
| Add the tag and filter at selection only; keep the eager load | Meets the routing half of the goal and saves no load cost. |
| Read every KDP header at plugin load | The headers are a file open per KDP at every startup, and a process that never reaches the engine pays it. |
| A packer-emitted manifest per root | A new on-disk format for a per-file saving that is small at the current descriptor file count. Revisit if file counts grow by orders of magnitude. |
| Defer engine objects only; keep the eager parse | The cost driver is parse volume, not engine count (§ 1, Appendix A). |
| An environment variable that selects lazy or eager | Tools and tests that need the eager catalog keep the eager SDK API (§ 10). |
| Gate on a declarative pattern's root opcodes | Only declarative engines have a pattern; every native engine would have to be converted first (§ 2.5). |

## 2. The `operations` UED key

This section amends the RFC 0020 § 4.2 field table.

### 2.1 Field

| Field | Req. | JSON type | Value constraints |
|---|---|---|---|
| `operations` | no | array of string | The operation families the engine can serve, each an opcode of § 3. Non-empty, no duplicates, no unknown opcode. Absent => the engine is considered for every graph. Introduced in UED 1.2 (§ 4). |
| `operations_match` | no | string | `"any"` or `"only"`. Selects how the graph's operations are tested against `operations` (§ 2.2). Absent => `"any"`. Requires `operations`. Introduced in UED 1.2 (§ 4). |

An engine that serves two `NodeAttributes` arms lists both. An illustrative UED fragment:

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

### 2.2 Semantics

- **Any-of presence (`operations_match` `"any"` or absent).** An engine with `operations = [op1, op2]` is considered for a graph if and only if the graph holds at least one node whose `NodeAttributes` arm maps to `op1` or `op2` (§ 3.2).
- **Absence is the only wildcard.** A UED with no `operations` key is considered for every graph, completes on the first query, and behaves as an engine does when the field does not exist. There is no literal `"*"` and no wildcard opcode, which follows RFC 0020 § 4.3.1 ("There is no wildcard opcode"). A literal `"*"` would be a second spelling of the request that absence already makes for every graph, a value every validator and the packer must special-case, and a reserved word in a vocabulary that RFC 0020 keeps free of wildcards.
- **An engine claims a family it can serve, not every op in its graph.** An engine for a Conv+Bias fusion is tagged `convolution` and is considered for any graph that holds a convolution node.
- **A tag that omits an op the engine can serve makes the engine unselectable** for graphs that lack the tagged ops. The loader cannot detect this for a native `graph_match`; § 12 states the check that applies to a declarative one, and § 16 the test that guards the shipped engines.
- **The tag is a gate, not a match.** Passing the gate means only that the engine is asked. The engine's own `isApplicable` still decides.
- **`operations_match` selects the test.** `"any"`, the default when the key is absent, is the any-of rule above. `"only"` considers the engine only for a graph that holds at least one node and whose every node maps to a family in `operations`. The engine is skipped for an empty graph, and if one node maps to an opcode outside the list.
- **An unknown node keeps the graph conservative.** A node whose arm is `NONE`, or newer than the arms this build knows, maps to no opcode (§ 7). Such a graph is considered by every engine that carries `operations`, in both modes, so the engine's own `isApplicable` decides. The `"only"` test never skips an engine on the strength of a node it cannot classify.
- **`"only"` is for an engine that serves a whole graph of one family set.** The hip-kernel-provider's standalone pointwise engine accepts only a graph with exactly one node, a pointwise node (`binding` in `StandalonePointwiseNative.cpp`, which returns no launch when `nodeCount() != 1`). Its UED carries `operations: ["pointwise"]` and `operations_match: "only"`. A fused graph with a pointwise epilogue (convolution and bias, matmul and gelu, RMSNorm and an activation) holds a node outside the list, so the engine is not asked and does not complete; a graph of one pointwise node is asked. Under `"any"` the same tag would complete the engine on every graph that holds a pointwise node, and its own `isApplicable` would then decline almost all of them. The loader has no special case for pointwise: the key applies to any engine and any opcode list.

### 2.3 Validation

An unknown opcode, an empty list or a duplicate drops the engine at the UED stage (§ 5.1): the loader logs an ERROR and the engine is not advertised. A document labelled below UED 1.2 that uses `operations` is rejected (§ 4). An `operations_match` value other than `"any"` or `"only"`, an `operations_match` on a UED with no `operations`, and an `operations_match` in a document labelled below UED 1.2 each drop the engine the same way. `hkp_pack` rejects every one of these cases as an error. The loader and the packer agree on the verdict and on the first message for each case; the shared fixture set pins that. There is no wildcard value: absence of `operations` is the only way to ask for every graph.

### 2.4 Position in the schema

`operations` and `operations_match` are inert data like `behavior_notes` and `numerical_notes` (RFC 0020 § 4.2): they carry no structure and reference no other descriptor, so the UED stage validates them from the UED alone.

### 2.5 Relationship to `graph_match.nodes`

`operations` and the `graph_match.nodes` pattern of RFC 0020 § 4.3 are complementary and answer different questions.

| | `operations` | `graph_match.nodes` |
|---|---|---|
| Carried by | every engine, native or declarative | declarative engines only |
| Question | Is the engine worth asking about this graph? | Does the graph have the shape the engine serves? |
| Precision | Coarse: presence of an operation family | Exact: structure, operands, attributes |
| Runs | In the provider's pre-filter, before the engine completes (§ 7) | At applicability, after completion |
| Absent | Considered for every graph | `graph_match` absent binds nothing (RFC 0020 § 4.2) |

`operations` is the UED-level lazy-load gate for every engine. Gating on a pattern's root opcodes instead would give only declarative engines a gate and would require converting every native engine first; this RFC does not do that. A pattern is compiled where RFC 0020 § 12 puts it, when the UED is read, which is the UED stage (§ 5.1). § 12 makes the two agree. Deriving the tag from a pattern's root opcodes is future work (§ 18).

## 3. Opcode vocabulary and `NodeAttributes` mapping

### 3.1 Source and naming rules

The vocabulary is the set of opcodes the op-schema work defines: a table-level FlatBuffers annotation on each `NodeAttributes` table names the op the descriptors address it by (`matcher_opcode` at the head of #13177; RFC 0020 § 5 and Appendix B describe the registry). #13177 is not merged. Until it merges, the vocabulary follows #13177: if it renames an opcode, the table of § 3.2 follows it (§ 20). The opcode spellings in RFC 0020's illustrative pattern examples are not part of this vocabulary.

The naming rules are those of the annotation:

- lowercase snake_case;
- a forward op has no suffix (`convolution`, `sdpa`);
- a backward op ends in `_bwd` (`sdpa_bwd`); an op with separate backward variants refines it (`convolution_bwd_data`, `convolution_bwd_filter`);
- a normalization name is one word (`rmsnorm`, `rmsnorm_bwd`);
- opcodes are unique when compared case-insensitively.

### 3.2 Mapping

Each `NodeAttributes` table carries exactly one opcode, so the mapping is one to one. The SDK is the single place that maps an opcode to its arm or arms; a later registry may map an opcode to several arms without a format change.

| Opcode | `NodeAttributes` arm |
|---|---|
| `batchnorm` | `BatchnormAttributes` |
| `batchnorm_bwd` | `BatchnormBackwardAttributes` |
| `batchnorm_inference` | `BatchnormInferenceAttributes` |
| `batchnorm_inference_variance_ext` | `BatchnormInferenceAttributesVarianceExt` |
| `block_scale_dequantize` | `BlockScaleDequantizeAttributes` |
| `block_scale_quantize` | `BlockScaleQuantizeAttributes` |
| `convolution` | `ConvolutionFwdAttributes` |
| `convolution_bwd_data` | `ConvolutionBwdAttributes` |
| `convolution_bwd_filter` | `ConvolutionWrwAttributes` |
| `custom_op` | `CustomOpAttributes` |
| `gdn` | `GdnAttributes` |
| `kda` | `KdaAttributes` |
| `layernorm` | `LayernormAttributes` |
| `layernorm_bwd` | `LayernormBackwardAttributes` |
| `matmul` | `MatmulAttributes` |
| `moe_grouped_matmul` | `MoeGroupedMatmulAttributes` |
| `moe_grouped_matmul_bwd` | `MoeGroupedMatmulBwdAttributes` |
| `pointwise` | `PointwiseAttributes` |
| `reduction` | `ReductionAttributes` |
| `resample` | `ResampleFwdAttributes` |
| `resample_bwd` | `ResampleBwdAttributes` |
| `rmsnorm` | `RMSNormAttributes` |
| `rmsnorm_bwd` | `RMSNormBackwardAttributes` |
| `sdpa` | `SdpaAttributes` |
| `sdpa_bwd` | `SdpaBackwardAttributes` |

Until the op-schema registry is available, the SDK carries this mapping as a table of its own. A test pins the table to the `NodeAttributes` enumeration, so adding an arm without an opcode fails that test. The `hkp_pack` copy of the vocabulary is pinned to the SDK table the same way. The registry replaces both with no change to the descriptor format.

### 3.3 The operation set of a graph

A graph's operation set is computed from the `attributes_type()` of every node. Reading it needs no allocation and no deserialization of the node attributes. § 7 states what the provider does with it.

### 3.4 Opcode-addition policy

Adding an opcode, which is a new `NodeAttributes` arm, needs no UED format bump. This follows the `behavior_notes` and `numerical_notes` vocabularies, whose later additions are not a version event either. RFC 0020 § 14.2 literally calls a change to a field's permitted values a major change; this RFC states the exception explicitly for `operations`. Version skew is handled per file: a UED of a newer minor than the runtime supports is skipped whole with a WARN (RFC 0020 § 14.1). A new opcode with no version bump is per-value skew that the version gate does not catch: a runtime that does not know the opcode logs an ERROR and drops the engine that uses it (§ 2.3).

### 3.5 Changing the vocabulary

Renaming an opcode, removing one, or changing which `NodeAttributes` arm an opcode maps to removes a permitted value: a UED that names the old spelling is dropped with an ERROR (§ 2.3). That is a change to a field's permitted values, which RFC 0020 § 14.2 makes a major-version event, and the change is deprecated ahead of time as [RFC 0005](./0005_Versioning.md) § 4.2 requires. Adding an opcode is not a version event (§ 3.4). This applies from the first release that ships a UED using the opcode. Before that release, § 3.1 applies and the shipped tags are renamed with the table.

## 4. Versioning

- **UED 1.1 to 1.2.** `operations` and `operations_match` are added in a minor bump under RFC 0020 § 14.2: the absence of either is well-defined as the behavior before the field existed (§ 2.2), and the bump removes, renames and retypes nothing.
- **Older documents.** A 1.0 or 1.1 UED loads unchanged. A document labelled below 1.2 that uses `operations` or `operations_match` is rejected, as a document labelled below 1.1 that uses `slots` is: the field needs the version that defines it.
- **Older runtimes.** A 1.2 UED on a runtime that accepts only 1.0 or 1.1 is skipped whole with a WARN (RFC 0020 § 14.1). Unknown keys are a hard rejection (RFC 0020 § 13.1), so no runtime reads `operations` and silently ignores it.
- **Authoring tools stamp the lowest version a file needs** (RFC 0020 § 14.2): a UED is 1.2 if and only if it carries `operations`; otherwise 1.1 if it is slotted; otherwise 1.0. `operations_match` requires `operations` (§ 2.3), so it never makes a document 1.2 by itself. KDP versions are unchanged.
- **`hkp_pack`** accepts `operations` and `operations_match` at 1.2 and rejects either below.
- **No other file type changes version.**

## 5. Load tiers

Descriptor loading has three tiers. Each later tier runs only when something needs it.

### 5.1 Tier 0: the UED stage, at plugin load

Plugin load walks every descriptor root and reads only `*.ued.json`. It opens no KDP, KMD, UMD, UDD, UHD or UKD file. The UED stage:

- parses every UED and gathers each engine's UED record: id, name, `sdk_version`, `operations`, `operations_match` and source path;
- applies the `HIPDNN_DISABLE_ENGINES` filter before the name-collision count (RFC 0020 § 15). A disabled engine is not advertised, but the stage keeps its id, so that the index's orphan-pack check (§ 5.2) counts the engine as defined, as `resolveDescriptorSets` does;
- applies the UED conflict rules of RFC 0020 § 13.2.1: the drop-all rule for a colliding name or `id`, the content-identical exception, and root precedence for an `id` collision (the earlier root's UED stays and the later one is ignored; a `name` collision drops every UED involved, whatever its root);
- checks the local engine-id collision against the registered engine names;
- registers each engine name so diagnostics and support claims key on it;
- pre-flights the `graph_match` native symbol (§ 6.2) and compiles a `graph_match.nodes` pattern where RFC 0020 § 12 puts it.

The provider registers its native symbols before the UED stage runs, because the `graph_match` pre-flight reads the symbol registry. The UED stage is one function that the eager resolver also calls, so the two paths do not keep two copies of these rules. hipDNN core's cross-plugin engine-id check runs on the advertised ids as it does for any plugin.

### 5.2 Tier 1: the descriptor index, at the first completion of any engine

The first completion of any engine builds, once, an index over every non-UED descriptor file. Plugin load never builds it.

- **Prefix read.** The index reads only the leading keys of each file by an aborting SAX parse and stops once it has them. A KDP must carry `version`, `id` and `engine` before `kernelDescriptors`; the index also takes `arch`, `name`, `matchers`, `dispatch` and `slot` when they precede the kernels. A standalone UKD (`*.ukd.json`) also carries `arch`, because the catalog keys a kernel by `(id, arch)`. It parses no kernel value. The read streams from a `std::ifstream` straight into `nlohmann::json::sax_parse` and never buffers the whole file; the eager loader's whole-file buffer (`DescriptorLoader.hpp`, the `headerOnly` branch of the file read) is not used on this path. `arch` is optional in the KDP schema and an authored KDP often places it after `kernelDescriptors`, so a KDP whose `arch` is not in its prefix is indexed under its `id` and `engine`, and its `(id, arch)` is resolved by the Tier 2 full parse. The loader's two-pass scan (`scanKernelDescriptorPack`) does not run at the index for that layout. A repeated `kernelDescriptors` array is not caught at the index: the aborting read stops before the second array. The repeat is caught at completion, where the owning engine's full parse of the file runs the loader's scan, which lexes to the end of the file and counts arrays.
- **Per-key resolution in root order.** For each descriptor key (`id`, and `(id, arch)` for a pack or standalone kernel) the index stores every candidate path in root order, with the keys read from each file's prefix, and parses no colliding file. A packed multi-arch install repeats every shared KMD, UMD, UDD and UHD id in each arch shard (`pack_arch` in `dnn-providers/hip-kernel-provider/descriptor-packaging/python/hkp_pack/pipeline.py` stamps `arch` on each KDP and UKD but copies the other descriptors verbatim into every shard), so such collisions are the common case, and a full parse of them at the first completion would defeat the laziness of Tier 1. The settle, collapse, poison and refuse decision (§ 21) runs at Tier 2, when an engine that references the key completes, and only over that key's candidates, as the eager catalog does: a file that fails to parse or fails the version gate falls through to the next candidate and root; one valid definition settles the key; several valid definitions in one root collapse when they are identical and poison the key when they differ; a differing definition in a later root is refused. A prefix cannot tell an identical collapse from a poison or a refusal, which `insertCatalogEntry` decides by comparing the full parsed descriptors. A candidate whose full parse disagrees with any key the index stored from its prefix (`id`, `version`, a KDP's `engine`, and `arch` when indexed) is treated as a file that fails to parse, and resolution falls through to the next candidate. A settled file whose body fails to parse at completion falls through to the next retained candidate in the same way, as the eager load does for a file that fails to parse. A file is parsed at most once and cached.
- **Whole-tree diagnostics, once.** Orphan packs are reported once, at index build. The orphan check compares each pack's engine id with every UED the UED stage parsed, including engines that `HIPDNN_DISABLE_ENGINES` removed (§ 5.1). Unresolved references, such as a pack naming a missing UMD, UDD or UKD or a UED naming a missing KMD or UHD, are completion diagnostics (§ 5.3), reported when the owning engine completes. Tree-wide load diagnostics therefore appear at the first completion, not at plugin load. The unreferenced-standalone-kernel diagnostic needs every KDP's kernel bodies and is dropped from the lazy runtime path so a standalone UKD never forces a full parse of every engine's packs; it remains in the eager validation path and tools (§ 10).
- **Two read moments.** The UED set is read at plugin load and the non-UED set when the index is built. A descriptor added between the two is seen; one added after the index is built is seen only after the plugin library reloads (§ 8.4).
- **Cost.** The first completion pays one file open per non-UED file. Appendix A measures it and § 17.2 lists it as a risk. Whether the index or the alternative serves better is a design-time choice fixed by that measurement, not a runtime switch. The alternative is a full parse of every non-KDP file and a header-only read of every KDP at the first completion. Because a multi-arch root duplicates shared non-KDP files across every shard, the design uses that pass at the first completion only if the measured index build costs at least half as much as that pass on every single-shard root and on the multi-arch root alike; otherwise the index stays so multi-arch installs do not full-parse duplicated non-KDP files at first completion. If that fallback is chosen, the third row of § 5.5 changes to full-parsing non-KDP files once at first completion while each engine still parses only its own KDPs (§ 16, § 20).

The SDK adds no lookup for hand-written engines. `ASM_SDPA_ENGINE` reads its UHD models through the provider's `descriptorCatalog()` in its constructor (`bindDeclaredL1Models`, under `HIPDNN_ENABLE_KERNEL_INGESTOR`), which runs when the `Container` builds the engine. Until it is a UED-backed ingestor engine (§ 18), provider-local transition work keeps that read from forcing the eager catalog; that work adds no SDK surface.

### 5.3 Tier 2: per-engine completion

An engine completes on the first graph that passes its gate (§ 2.2, § 7), on the first graph for an engine with no tag, or on the first by-id request for it (§ 9). Completion:

- resolves the engine's own files through the index: its KDPs, the KMD and UHD ids its UED names, and the UMD, UDD and UKD ids its KDPs name; each engine parses only its own files, and a shared file is parsed once and cached;
- runs the per-engine checks the eager resolver runs: the matcher, dispatch and score symbol pre-flight, KMD and knob checks, and pack drops (§ 21);
- builds the engine's state manager and shared state.

Completion is host work only. It allocates no device or pinned host memory, loads no code object and does not synchronize, so it keeps the execution contract of `docs/PluginDevelopment.md` for support queries and leaves a concurrent hipGraph capture intact. Code objects load when a plan is built or deserialized, as they do with the eager load.

**Completion failure** is exactly "the eager resolve would have dropped the engine": zero loadable packs, a missing or conflicted KMD, a knob that names no KMD field, a matcher or dispatch symbol that is not registered, or a failure to build the state manager or the engine. A bad KDP, a dangling matcher or a kernel/KMD contradiction costs the pack only. A file that changed or vanished between the UED stage and completion is a completion failure like any other. After a failure the engine declines every later request for the lifetime of the plugin library and one ERROR names the cause (§ 6.3).

### 5.4 The advertised set

The advertised set is every UED that passes the UED stage. It is a superset of the engines an eager load constructs: an engine whose KMD is missing, whose packs do not load, whose matcher or dispatch symbol is not registered, or whose state manager throws, is advertised and declines at completion; the eager loader omits it. A listing of engines proves that a UED parsed and passed the UED-level checks. It does not prove that the engine's descriptors load or that the engine matches any graph.

### 5.5 Contract: properties and mechanisms

This table is normative.

| Required property | Mechanism |
|---|---|
| Every engine id and name is advertised at plugin load, complete and stable | The UED stage reads every UED. One UED record per UED carries id, name, `sdk_version`, `operations` and `operations_match`. The id is the hash of the name (RFC 0020 § 3). |
| UED-level conflicts are caught at load | The UED stage of § 5.1: disable filter, drop-all name and `id` collisions, local engine-id collision, name registration, `graph_match` native pre-flight. |
| Plugin load reads only UEDs | Non-UED descriptors are not opened before the first completion. The first completion reads a prefix of each non-UED file once; each engine then parses only its own files and shared files are cached. |
| An engine invalid after advertisement never breaks selection | A completion failure declines the engine for the plugin library's lifetime with one ERROR (§ 5.3). The status surface is that of an engine the eager loader fails to construct (§ 6.5). |
| A graph without family X never completes an X engine | The provider's `ApplicabilityManager` checks the graph's operation set against the engine's tag and match mode before asking the engine, so the proxy never completes it (§ 7). |
| An absent tag behaves as before | An engine with no `operations` is always considered, independent of the graph's operation set, and completes on the first query. |
| By-id calls work | The five by-id calls complete the engine with no operation filter and then forward (§ 9). |
| Plan restore needs no provider engine | hipDNN core routes the restore to the owning plugin by engine id; inside the provider, restore never consults the engine manager and completes nothing (§ 9). |
| Concurrent handles are safe | Completion runs once per engine behind a library-wide once-latch (shared by every `Container` of one library load); each proxy builds its engine object behind its own once-latch; the registry is immutable after construction; completed state is immutable and shared (§ 8). |
| Completion keeps the support-query contract | Completion is host work only: no device or pinned host memory, no code-object load, no synchronization (§ 5.3). Code objects load at plan build or deserialization, as with the eager load. |
| Engine order equals an eager manager's | The provider builds its engine manager in definition order at `Container` construction and never mutates it, so the order equals that of an eager manager holding the same advertised engines in the same insertion order. The order can differ from an eager load of the same tree when a declining engine is present (§ 7). |
| One engine slot per engine | A provider-local proxy engine occupies the slot from construction (§ 8.1). The SDK's `EngineManager` does not change. The provider's `ApplicabilityManager` takes each engine's operation mask and match mode at registration and applies the operation gate (§ 7, § 8.1). |
| `HIPDNN_PLUGIN_UNLOAD_EAGER` is safe | Lazy state lives in explicit objects owned by the plugin library and is rebuilt on reload (§ 8.4). |
| Per-architecture loading can narrow completion later | The index keys each KDP by engine id and architecture (§ 11). |

### 5.6 Timeline

```
 time ----------------------------------------------------------------------->

 plugin load           first completion of any engine      later completions
 |                     |                                   |
 v                     v                                   v
 tier 0: UED stage     tier 1: descriptor index (once)     tier 2: engine B, C, ...
                       tier 2: engine A
 reads  *.ued.json     reads  a prefix of every            reads  only the engine's
        only                  non-UED file                        own files
 result every engine   result key -> file index,           result shared state per
        advertised            diagnostics emitted once            engine, then its engine
```

## 6. Amendment to RFC 0020 § 11.2 and § 12

### 6.1 § 11.2: advertise, then complete

RFC 0020 § 11.2 states that every valid UED is registered before any graph is served, because the host must enumerate the engines it may select among. The guarantee this RFC fixes is:

> Every valid UED is **advertised** (name to 64-bit id) before any graph is served. Construction of the engine may be deferred. An advertised engine whose completion fails declines every later request.

The host still enumerates every engine before it selects. What the host may not assume is that an advertised engine can be constructed. A KDP's `engine` reference resolves against an already-advertised UED at completion.

### 6.2 § 12 step 2: the pre-flight splits

RFC 0020 § 12 step 2 resolves `graph_match` and drops the engine "before the engine's id is advertised". Under this RFC:

- The **`graph_match` pre-flight** stays at plugin load, in the UED stage: an unregistered native symbol drops the engine before its id is advertised, and a `nodes` pattern is compiled there. These read the UED and the provider's registries only.
- The **matcher, dispatch and score symbol pre-flight** moves to completion with the checks that read another descriptor (§ 6.5). RFC 0020 § 13.2 describes this pre-flight as running with the `graph_match` check; that coupling does not hold.
- Of the registration steps in RFC 0020 § 12, steps 1 and 2 and the name-to-id record of step 5 run in the UED stage; step 3, instantiating the generic engine, runs at completion. The proxy engine of § 8.1 holds the engine's place in the engine list from step 5 on; after step 3 it forwards to the instantiated engine.

### 6.3 § 12 closing paragraph: decline for completion failures

A UED that fails the UED stage registers no engine at all (RFC 0020 § 15), because a match that does not resolve cannot decline a graph honestly. A failure at completion cannot un-advertise an engine whose id the host already holds, so the engine is exposed as one that declines every request: it never matches, it stays advertised, and it is not retried. The decline is permanent for the plugin library's lifetime, and a reload of the library starts a fresh attempt (§ 8.4).

### 6.4 Against RFC 0017 § 8.1

RFC 0017 § 8.1 resolves an engine's descriptors on its first applicability query. A loader that must advertise only engines that will construct cannot do that: `Container::copyEngineIds` is static, runs before any engine exists, and has only the descriptors it has read, so it must build a state manager per engine to prove each constructs. This RFC trades that guarantee for decline-on-failure. The id of an engine that cannot construct is advertised; selection never returns it and by-id calls report it as not found (§ 6.5). The host sees nothing new on the plugin interface.

### 6.5 Decline surface and the stage of each check

**By-id failure surface.** A declined engine behaves exactly as an engine the eager loader fails to construct:

- its id stays advertised;
- applicability omits it;
- a pinned-engine finalize returns `BAD_PARAM`, "not applicable";
- `getEngineDetails`, `enumerateCandidates`, `getMaxWorkspaceSize` and `initializeExecutionContext` return `INVALID_VALUE` "Engine with ID n not found.", wrapped as `PLUGIN_ERROR`;
- `getPrediction` returns the prediction status `INVALID` with "Engine with ID n not found." in `reason`, not `PLUGIN_ERROR`: `EnginePluginResourceManager::getEnginePrediction` catches the `HipdnnException` that the plugin call raises;
- plan restore never consults the provider's engine and is unaffected;
- one ERROR naming the cause is logged at completion.

The declined engine's proxy raises the `INVALID_VALUE` "Engine with ID n not found." itself: the engine manager finds the proxy, so its own lookup does not throw.

**Which RFC 0020 § 13 check runs when.** RFC 0020 § 13 defines each check. A check that reads only UED data runs in the UED stage: the field contract of § 13.1, UED uniqueness by `id` and `name` (§ 13.2.1), the disabled-engine filter, and the `graph_match` resolution. A check that reads any other descriptor runs at completion: reference resolution of `metadata` and the heuristic role ids, the knob subset against the KMD, the one-model-per-metric rule, the matcher, dispatch and score symbols, the published symbol set per consumer, and the packs' own checks. The index stores each non-UED key's candidates in root order, and the settle, refuse and poison rules run at completion over the candidates of the keys the completing engine references (§ 5.2).

**What a completion-stage failure costs.** The outcome depends on the check, and it is the outcome of the eager loader. A failure of the `metadata` KMD reference, the knob subset, a matcher or dispatch symbol, or the packs (§ 5.3) declines the engine, as does a slot ranker in `sort_kernel_catalog` that declares `score.metric` (RFC 0021 § 7). A failure of a UHD reference in `sort_kernel_catalog`, `predict_engine` or `predict_applicable_kernels`, or of the one-model-per-metric rule, does not decline it: the loader logs one ERROR naming the role, the architecture key and the UHD, disables the affected `(metric, arch)` pairs (for `predict_applicable_kernels`, that entry) so they never fall back to the `default` key's model, and the engine stays available with the declared-order fallback.

## 7. Pre-filter and parity

- **The operation set.** The provider's `ApplicabilityManager` computes the graph's operation set once per applicability query from `attributes_type()` of every node (§ 3.3). A node whose arm is `NONE`, or newer than the arms this build knows, sets no specific bit and marks the graph as matching every tagged engine, so each engine's own `isApplicable` decides. The set is a sound over-approximation: it never skips an engine that could serve the graph, and no shift by an out-of-range value is taken.
- **The gate.** The gate sits in the provider's `ApplicabilityManager` and runs before the engine is asked, so before completion.
  - `addEngine` takes each engine's operation mask and its match mode (§ 2.2), as it takes the maximum graph schema.
  - `collectApplicableEngineIds` computes the graph's mask once, beside the schema floor, and tests it against each engine's mask by the engine's match mode: an `"any"` engine, the default, is skipped when its mask does not intersect the graph's mask; an `"only"` engine is skipped when the graph holds no node or the graph's mask is not a subset of its mask. A graph that holds a node of an unknown arm passes both tests for every tagged engine (§ 2.2). The skip logs nothing.
  - An untagged engine and a hand-written engine are always considered.
  - The gate holds on all three paths: the staged loop, the guarded sequential loop and the base fast path. The base fast path is taken only when no engine is guarded by schema or by operation set.
- **Order.** The applicable-id order is the iteration order of the engine manager's `unordered_map`, then the `ENGINE_ORDER_RULES` rotation. It is not definition order. It equals the order of an eager manager that holds the same advertised engines in the same insertion order, because the provider builds the manager in definition order at `Container` construction and never mutates it, and the iteration order of an `unordered_map` depends on insertion order and rehash history. When a declining engine is present, the lazy manager holds a proxy for it that an eager manager lacks, so the order can differ from an eager load of the same tree. An in-process differential pins the equality: a reference manager built eagerly from the same advertised engines in the same order, in the same test binary, lists the same ids in the same order as the lazy `Container`'s manager for every graph of a fixed test set.
- **Parity.** Staged and sequential applicability give the same ids on every path.
- **The pinned-id path.** A pinned engine id reaches the plugin as a graph query: `EngineDescriptor::finalize` calls `isEngineApplicable`, which runs a whole-plugin applicability query filtered by id in core. The plugin never sees the pin, and the query passes through the manager's gate, so the operation filter applies to it and a mis-tagged engine cannot be pinned for a graph its tag omits. By-id calls do not pass through the gate (§ 9).

## 8. Concurrency and lifetime

### 8.1 The proxy engine

An advertised engine that has not completed occupies its slot in the engine manager through a **proxy engine**. The proxy is provider-local and implements `IEngine` and `IStagedApplicability`.

**Invariant.** The order of the engine manager and the choice between the staged and the sequential path are fixed when the `Container` is constructed. Nothing a completion does changes them.

- **Built from UED data.** The `Container` builds one proxy per UED record at construction, from the record's id and name, and inserts it in definition order. It passes the record's operation mask and match mode to `ApplicabilityManager::addEngine` with the record's `sdk_version` (as the engine's maximum graph schema). The proxy neither stores nor evaluates them. Hand-written engines, which have no UED and no tag, are inserted as they are and are always considered.
- **Always staged.** The proxy implements the staged interface so the staged path covers it; the gate of § 7 runs in the manager before either `isApplicable` or `beginApplicability` is called.
- **Completes on use.** The proxy completes its engine on the first query that reaches it or the first by-id call (§ 8.2), then forwards to it. `finishApplicability` forwards to the held engine. The five by-id methods complete with no operation filter and forward (§ 9).
- **No change to the SDK engine manager.** The SDK's `EngineManager` and `ApplicabilityScope` do not change. The provider's `ApplicabilityManager` gains the operation gate (§ 7); its staged, sequential and base paths and its order are otherwise unchanged.

### 8.2 Latches and the completion memo

Three once-latches serve completion:

- **One per engine, library-wide.** A `std::call_once` memo, shared by every `Container` of one library load, runs the completion. It records either the completed shared state or a decline. Every exception is caught inside it; a failure writes the decline entry and logs one ERROR naming the cause. Each successful completion logs one INFO line naming the engine, whether a graph or a by-id call triggered it, and the file and kernel counts.
- **One per proxy engine.** Each proxy has its own once-latch that builds its engine object from the completed shared state. The `Container` is shared by every live handle (§ 8.3), so two query threads can reach one proxy at the same moment; the latch makes them build one engine object, and the proxy holds it after the latch returns. A second `Container` completes nothing again and builds only its own engine objects.
- **One for the descriptor index, library-wide.** The first completion of any engine builds the index behind it (§ 5.2).

### 8.3 The shared `Container`

One `Container` is shared by all live handles. `SharedContainerManager` hands every handle the same `Container` while any handle is alive and builds a new one only when none is. The `Container` is not per handle. The registry is written only in the `Container` constructor.

### 8.4 Lifetime

All lazy state is per plugin-library load, not per process: the UED records, the index, the completion memo and the decline entries. Under `HIPDNN_PLUGIN_UNLOAD_EAGER`, `PluginResourceManagerBase` drops its persistent reference, the library is unloaded when the last handle is destroyed and loaded again on the next use, and every function-local static and once-flag in the library is destroyed and rebuilt. Therefore:

- all lazy state lives in explicit objects the library owns, rebuilt on reload;
- a decline is an explicit entry, because a failure held in a throwing function-local static would be retried on every call;
- a reload re-completes engines and retries a decline, which is logged once per load cycle;
- completed state is held by `shared_ptr`, so an engine never outlives the state it references.

### 8.5 Amendments to RFC 0020 § 11.3 and § 15

RFC 0020 § 11.3 and the concurrency bullet of § 15 state that registration happens on the serialized plugin-load path and adds no concurrency model. The amended statements are:

- The UED stage runs on the serialized plugin-load path and needs no locking beyond it.
- Completion runs on query threads. It adds three once-latches (§ 8.2): one per engine for the shared state, one per proxy engine for its engine object, and one for the index. Once complete, the shared state is immutable and shared without further locking.
- Neither adds a per-handle resource manager.

## 9. By-id paths and plan restore

- **By-id calls.** The five by-id calls, `getEngineDetails`, `enumerateCandidates`, `getPrediction`, `getMaxWorkspaceSize` and `initializeExecutionContext`, reach the engine manager's `getEngine`. The proxy completes the engine for each with no operation filter and then forwards. A request by id therefore works for an engine whose gate no current graph passes. For a declined engine the returned surface is that of § 6.5, where `getPrediction` differs from the other four.
- **The pinned-id path.** The pinned-id path is a graph query, not a by-id call (§ 7). The operation filter applies to it.
- **Plan restore.** hipDNN core reads the engine id from the serialized plan and routes the restore (`createExecutionContextFromSerialized`) to the plugin that owns that id. Inside the provider, the restore never consults the engine manager and completes nothing. A restore needs no provider engine, so a declined engine does not block it.

## 10. Tooling

`loadValidatedDescriptorSets` and `loadDescriptorCatalog` keep their eager behavior. Tools that need the whole catalog (the descriptor validate and list tools, the census and the pack tests) call them unchanged, including whole-tree diagnostics that need every KDP body such as the unreferenced-standalone-kernel check dropped from the lazy runtime path (§ 5.2). Only the provider's runtime path is lazy, and the provider's discovery functions that the census and the pack suites read keep their eager behavior. There is no environment variable that selects lazy or eager loading.

## 11. Per-architecture loading seam

The index of § 5.2 holds one entry per KDP header: the engine id and, when the prefix carries it, the verbatim pack `arch` list and the generic-target resolution the loader already applies to that list. A KDP whose `arch` follows `kernelDescriptors` is indexed under its engine id alone, and its architecture comes from the Tier 2 full parse. A standalone UKD is indexed by `(id, arch)`. The index is therefore keyed by (engine id, architecture) without reducing an architecture to a raw string.

This RFC loads every architecture of a completed engine. A later per-architecture loader narrows completion to the architectures of the running device through the same index, with no descriptor format change.

## 12. Tag/pattern consistency rule

Not yet built. The rule is outside the change that implements Phase 1, because it needs the `nodes` pattern parser of #13177. The loader and `hkp_pack` enforce it once that parser exists. Until then no UED can carry a pattern, so the rule has nothing to check. Enforcement uses the vocabulary of § 3 and the same shared fixture discipline as § 2.3.

A UED whose `graph_match` carries a `nodes` pattern and that carries `operations` with `operations_match` absent or `"any"` is rejected unless some pattern node has **all** its candidate opcodes in `operations`. A node's candidates are its single `op`, or every member of its `one_of` set.

The condition is the one that keeps the gate sound. A pattern matches only a graph that holds, for each pattern node, a node whose op is one of that node's candidates. If some pattern node has every candidate in `operations`, every graph the pattern accepts holds a node that maps into the tag, so the gate never hides a graph the pattern accepts. The rule makes `operations` sound with respect to the pattern; it does not make it complete.

For an engine with `operations_match` `"only"` the rule is stricter: every candidate opcode of every pattern node must be in `operations`. A graph passes the `"only"` gate only if every node maps into the tag, so a pattern node with a candidate outside the tag could accept a graph the gate hides. The check bounds the pattern's own nodes; a pattern does not name the other nodes of a graph, and the `"only"` tag is the engine's claim about those.

An engine whose `graph_match` is native cannot be checked, because its match is an opaque function (RFC 0020 § 4.5), and is exempt. A UED with a `nodes` pattern and no `operations` is considered for every graph (§ 2.2); the rule has nothing to check for it.

## 13. Worked example

A tree holds three UEDs. `example:sdpa_fwd` is tagged `["sdpa"]` and is healthy. `example:conv_fwd` is tagged `["convolution"]` and names a KMD that is missing. `example:fill` has no `operations`.

1. **Plugin load.** Tier 0 opens the three `*.ued.json` files and no other file. The plugin advertises three ids and names, and the host lists all three. Each `Container` holds three proxy engines.
2. **A matmul graph.** Its operation set is `{matmul}`. The `sdpa` and `convolution` tags do not intersect it, so the manager's gate skips both proxies and neither completes. `example:fill` is untagged, so it is asked. This is the first completion of any engine: tier 1 builds the descriptor index once, reading a prefix of every non-UED file, and emits the orphan-pack diagnostic once. Tier 2 then completes `example:fill`, which logs one INFO line, and its own `isApplicable` decides.
3. **A convolution graph.** The operation set is `{convolution}`. `example:conv_fwd` passes the gate and completes against the existing index. Its KMD does not resolve, which is a completion failure: the engine declines, and one ERROR names the missing KMD. `example:fill` has already completed. `example:sdpa_fwd` is skipped by the gate. Applicability returns only what `example:fill` accepts.
4. **A by-id call.** `getEngineDetails` for `example:sdpa_fwd` has no graph, so the operation filter does not apply. The engine completes, parsing only its own files, and the proxy forwards. The same call for `example:conv_fwd` returns `INVALID_VALUE` "Engine with ID n not found.", wrapped as `PLUGIN_ERROR`; `getPrediction` instead returns the prediction status `INVALID` with that text in `reason`. The memo holds the decline, so no second ERROR is logged.
5. **Pinned ids.** Finalizing with the `example:conv_fwd` id pinned returns `BAD_PARAM`. Finalizing with the `example:sdpa_fwd` id pinned on a matmul graph also returns `BAD_PARAM`: the pinned id is a graph query, so the operation filter applies and the engine is not asked.
6. **Reload.** Under `HIPDNN_PLUGIN_UNLOAD_EAGER`, destroying the last handle unloads the library. The next handle loads it again: tier 0 runs again and every piece of lazy state is rebuilt. `example:conv_fwd` is retried on its next convolution graph and logs its ERROR once more.

## 14. Public surface changes

Unless a row says otherwise, existing code compiles and behaves as before. "Source" marks changes that affect code built against the SDK headers.

| Item | Change | Affected | How to adapt |
|---|---|---|---|
| `EngineDescriptor` | Gains `operations`, an ordered list of opcode strings, and `operationsMatch`, a match-mode enumeration that defaults to the `"any"` mode, as new members. An empty list means the key is absent. `operator==` compares both. | None: existing initializations compile unchanged. | Set `operations` only to tag an engine; set `operationsMatch` to the `"only"` mode only for an engine that serves only graphs whose every node is in `operations`. |
| Opcode table header | A new installed SDK header holds the opcode to `NodeAttributes` table, the operation mask type, and the helpers that build an engine's mask and a graph's mask and test them for intersection (`"any"`) or for the `"only"` mode (subset test). | None: additions. | Use the helpers to build a gate. |
| UED loader | Accepts UED 1.2 and parses and validates `operations` and `operations_match` (§ 2.3, § 4). | Descriptor producers. | Label a document 1.2 if and only if it uses `operations`. |
| Lazy catalog | A new SDK header holds the UED stage, the descriptor index, per-engine completion and the whole-pass entry point that parses every non-KDP file and reads every KDP header only (§ 5.2). It adds no lookup for hand-written engines. | None: additions. | Use it to load descriptors lazily. |
| `loadDescriptorCatalog`, `loadValidatedDescriptorSets` | Signatures and results unchanged. | None. | None. |
| `EngineManager` (SDK) | Unchanged. | None. | None. |
| `ApplicabilityManager` (provider) | `addEngine` gains operation-mask and match-mode parameters, and `collectApplicableEngineIds` gains the operation gate. | None outside the provider. | None. |
| Plugin C interface | Unchanged. | None. | None. |
| Provider internals | A provider-local proxy engine type; the engine definitions the `Container` builds from gain an operation mask and match mode, which the `ApplicabilityManager` registers and applies. | None outside the provider. | None. |
| `hkp_pack` | Accepts `operations` and `operations_match` at 1.2 and rejects either below; validates the opcode vocabulary and the match-mode value. | Bundle producers. | Tag every engine and label it 1.2. |
| Plugin SDK version | An additive minor bump under RFC 0005 § 4.2. | Consumers that gate on the SDK version. | None. The order of this bump relative to #13177's is open (§ 20). |

## 15. Rollout and migration

The format and the runtime land together, in the change that implements this RFC, after this RFC is accepted. No other landing order is specified. A passing Appendix A measurement record (covering both single-shard roots and the multi-arch root on the shipped tree with `HIPKERNELPROVIDER_ENABLE_FLYDSL=ON`) gates merging the implementation PR.

**Producers.** Each emits or validates `operations`:

- the IngestorGenerator emits it from a key in its engine configs;
- the FlyDSL generator emits it for each generated engine;
- `hkp_pack` validates it as the loader does (§ 2.3), accepts it at 1.2 and rejects it below, and one shared fixture set keeps the two verdicts equal;
- the hand-authored UEDs of the HIP MLOps and hip engines are edited.

**Source of each value.** The engine's own `graph_match` and applicability code. Each tag is checked against them before it is written, because a wrong tag stops the engine from ever being selected (§ 17.2).

**Version rule.** A UED is 1.2 if and only if it carries `operations`; otherwise 1.1 if it is slotted; otherwise 1.0 (§ 4). `operations_match` requires `operations`, so it adds no case.

**Standalone pointwise and other single-node engines.** The `standalone_pointwise` UED ships `operations: ["pointwise"]` and `operations_match: "only"` (§ 2.2), so it is a 1.2 document and completes only for a graph whose every node is pointwise. Other shipped single-node engines that reject `nodeCount() != 1`—such as `flydsl_rmsnorm`, `flydsl_rmsnorm_bwd`, `Gfx950ConvFwdAot`, `Gfx950ConvDgradAot` and `Gfx1250ConvDgradAot`—can likewise ship `operations_match: "only"` so they are skipped on fused graphs.

**Shipped UEDs.** Every shipped UED carries `operations`. Engine ids and names do not change: the generators reuse the ids of the previous bundle, and the census (§ 21) checks that no id or name moves.

**Helper engines.** A helper engine is a shipped UED whose `graph_match` admits no graph and whose kernels another engine loads directly. `flydsl_sdpa_dropout_mask` and `flydsl_sdpa_head_pad` are the two: the native `graph_match` of each (`FlydslSdpaDropoutMaskNative.cpp`, `FlydslSdpaHeadPadNative.cpp`) always returns `std::nullopt`, and the SDPA engines load their kernels through `helperKernel()` (`FlydslSdpaRngDump.hpp`, `FlydslSdpaHeadPad.hpp`). A helper engine carries `operations` like every other shipped UED, tagged with the family of the engines that use it: both are tagged `["sdpa"]`. It completes together with those engines on an SDPA graph and on no other, so an SDPA graph completes two inert engines. That cost keeps the census rule free of exceptions and keeps a helper on the same filter as its users. The mis-tag guard names the helpers by id (§ 16).

**Test and example UEDs.** UEDs outside the shipped tree stay untagged where they exist to exercise absence.

**Other UEDs.** A UED without `operations`, such as a third-party or drop-in UED, keeps working: it is always considered and gains no saving. A drop-in UED that carries `operations` loads like a shipped one: it is read at plugin load with the UED set, its other descriptors are read when the index is built, and it completes on the first graph that passes its gate (§ 2.2; § 5.2, two read moments).

**Tools.** The eager SDK API stays for tools (§ 10).

## 16. Testing

Reusing the RFC 0020 § 16 tiers, this RFC adds:

- **Schema.** A UED with `operations` loads at 1.2; a UED with no `operations` loads and is always considered; 1.0 and 1.1 still load; a document labelled below 1.2 that uses `operations` is rejected; an unknown opcode, an empty list and a duplicate each drop the engine with an ERROR. `operations_match` of `"any"` and of `"only"` loads at 1.2 and an absent key means `"any"`; a value other than those two, an `operations_match` with no `operations`, and an `operations_match` in a document labelled below 1.2 each drop the engine with an ERROR. The shared fixture set gives the loader and `hkp_pack` the same verdict and first message for each case.
- **Vocabulary.** The SDK table equals the `NodeAttributes` enumeration, and the `hkp_pack` copy equals the SDK table. The operation set of representative graphs (SDPA forward and backward, convolution forward, data and filter backward, a fused convolution and pointwise graph) yields the expected opcodes. A graph holding `NONE` or an arm above this build's maximum takes no out-of-range shift and matches every tagged engine.
- **UED-only load.** A tree with a corrupt non-UED file beside a valid UED loads at plugin load without opening the corrupt file.
- **Index and completion.** The index builds for a packed KDP whose body is garbage; an authored-layout KDP with `arch` after `kernelDescriptors` is indexed under its `id` and `engine` with no scan and resolves the same `(id, arch)` as a full parse at completion; a standalone UKD is indexed by `(id, arch)`; the prefix read streams from a `std::ifstream` and never buffers the whole file; a repeated `kernelDescriptors` array is caught at completion; under the index path, the index full-parses no colliding non-KDP file and a non-matching engine's non-UED file is never parsed when another engine completes (including when a standalone UKD is present), whereas if the Appendix A fallback (§ 5.2) is selected, non-KDP files are parsed once at first completion while non-matching KDP bodies are still never parsed. Completion equals the eager result for the same tree, engine by engine, including multi-root and multi-shard trees: identical duplicates collapse, differing duplicates in one root poison, a later root's differing duplicate is refused, a file that fails to parse falls through to the next root, a candidate whose full parse disagrees with the keys its prefix indexed falls through like a file that fails to parse, and a settled file whose body fails to parse at completion falls through to the retained candidate. A completion failure declines the engine for the library's lifetime with exactly one ERROR, other engines are unaffected, and a corrupt pack among valid ones costs the pack only.
- **Advertised set.** A differential of the advertised records against the eager API on a tree with a name collision, a disabled engine, a conflicted UED and a built-in name clash differs only by engines that the eager resolve drops later, which the test lists.
- **Mis-tag guard.** For every shipped engine, for every architecture its packs claim, and for a graph set that covers every `NodeAttributes` arm the shipped engines serve plus fused graphs (convolution with bias or activation, batchnorm with pointwise, SDPA forward and backward, RMSNorm, layernorm, resample), the admitted engine ids with the operation filter equal those without it. Each engine is admitted at least once; an engine admitted nowhere fails the test. The one exemption is an explicit id list naming exactly the helper engines (§ 15): `flydsl_sdpa_dropout_mask` and `flydsl_sdpa_head_pad`. The list is explicit, never derived from an engine's behaviour, so a new engine admitted nowhere still fails. The equality with and without the filter still runs for the listed engines (both sides are empty), so equality cannot hold by absence for any other engine. A test seam that substitutes the device resolver supplies each architecture without a GPU. A census asserts that the engines loaded from the build's production root equal the UEDs staged in it, so a dropped family fails instead of shrinking the test. An engine the build does not pack is reported as not covered, never as passed. The test is only as complete as its graph set.
- **Gate and parity.** One case per applicability path (staged, guarded sequential, base fast): a graph no ingestor engine tags completes no ingestor engine; a convolution graph completes only engines tagged for convolution; untagged engines complete on the first query; the admitted ids are the same on the three paths. A fused convolution and pointwise graph does not complete an `"only"`-mode pointwise engine, which is asked for a graph of a single pointwise node; the same engine tagged `"any"` completes on the fused graph. A graph holding a node of an unknown arm passes the `"only"` gate. The graph's mask is computed once per `collectApplicableEngineIds` call. A hand-written engine is never gated. By-id calls never run the gate. The in-process order differential of § 7.
- **By-id and restore.** The five by-id calls complete an engine with no operation filter; a declined engine returns the statuses of § 6.5, with `getPrediction` returning the prediction status `INVALID` instead of `PLUGIN_ERROR`; plan restore completes nothing.
- **Concurrency and lifetime.** Many threads racing the first completion and the first index build run each once; many threads racing the first use of one proxy build one engine object; two `Container`s share one completed state; a complete, unload and reload cycle re-completes and retries a decline.
- **Host-only completion.** Completing engines in the gate, decline and concurrency cases loads no code object, allocates no device or pinned host memory and does not synchronize, checked with a counter on those HIP calls or with no device visible (§ 5.3).
- **Census.** Every UED the build packs carries `operations` and every opcode is in the vocabulary; no engine id or name changes.
- **Measurement.** The evaluation of Appendix A runs on the shipped tree (`HIPKERNELPROVIDER_ENABLE_FLYDSL=ON`) for an SDPA forward graph and an RMSNorm forward graph: plugin-load startup and memory, and net end-to-end time (plugin load plus the first matching query) against the eager load, on every single-shard root and on the multi-arch root. The net median ratio must be under 1 on each; the per-phase split is reported.

## 17. Compatibility and risks

### 17.1 Compatibility

- **Descriptors.** 1.0 and 1.1 UEDs load unchanged and are always considered. A 1.2 UED is skipped whole by a runtime that accepts less (§ 4).
- **Engine ids and names.** Ids and names advertised at plugin load stay complete and stable. The advertised set is a superset of the eager one (§ 5.4).
- **Plugin interface.** No plugin C interface change (§ 1.1).
- **Plugin SDK C++ API.** Additive only, with a minor version bump under RFC 0005 § 4.2 (§ 14).
- **Eager API.** The SDK's eager loading API is unchanged (§ 10).
- **Hand-written engines.** Hand-written engines have no UED and no tag, are built in every `Container` and are always considered.
- **Reversibility.** The format and the runtime revert independently. An eager runtime that parses `operations` reads 1.2 files and ignores the tag; a lazy runtime reads untagged UEDs and considers every engine always. The only way to disable one misbehaving engine is `HIPDNN_DISABLE_ENGINES`, per engine (RFC 0020 § 15). Phase 1 proposes no global switch. Phase 2 plans a per-plugin switch that stops a plugin from loading at all (§ 19.2).

### 17.2 Risks

| Risk | Effect | Mitigation |
|---|---|---|
| A tag omits an op the engine can serve | The engine is never selected and no error is raised. | Each shipped tag is checked against the engine's `graph_match` and applicability code (§ 15); the mis-tag guard of § 16; § 12 covers declarative engines. |
| The first completion pays one file open per non-UED file | Cost moves from plugin load to the first completion; a process that never completes an engine never pays it. | Measured in Appendix A; the fallback of § 5.2 (a full parse of every non-KDP file and a header-only read of every KDP). |
| First-matching-query latency | The cost of loading an engine's files moves to its first matching query. | Reported beside the eager cost (Appendix A); the net end-to-end ratio of Appendix A must stay under 1. |
| An advertised engine declines | A listing does not prove that an engine loads. | Documented in § 5.4; one ERROR names the cause at completion. |
| Tree-wide diagnostics appear late or only in eager tools | Orphan-pack messages appear at the first completion, not at plugin load; unresolved-reference messages appear when the owning engine completes; unreferenced-standalone-kernel warnings are omitted on the lazy runtime path. | Stated in § 5.2; eager validation tools keep the unreferenced-standalone-kernel check (§ 10). The default log level is off. |
| A by-id call triggers completion | The first by-id request for an engine pays its completion. | Intended: a by-id call needs the engine (§ 9). |
| A file changes between the UED stage and completion | The engine declines for the library's lifetime. | Treated as a completion failure like any other (§ 5.3). |
| Opcode names change in #13177 | The table, the shipped tags and the `hkp_pack` copy go stale. | One table pinned to the `NodeAttributes` enumeration and one packer copy pinned to it; the table follows #13177 (§ 3.1); a later change follows § 3.5. |

## 18. Non-goals and future work

**Non-goals.**

- Lazy loading of KDPs by device architecture (ALMIOPEN-3266; the seam is § 11).
- The declarative `graph_match.nodes` parser, the op-schema registry and the root-opcode index of RFC 0020 § 7 (#13177).
- Operation-family tags for engines that are not descriptor-backed, such as the MIOpen and hipBLASLt provider engines, in Phase 1. Phase 2 declares operation families per plugin instead (§ 19).
- Ahead-of-time and deviceless operation.
- An environment variable that selects lazy or eager loading.

**Future work.**

- Replace the SDK's opcode table with the op-schema registry once #13177 merges, and enforce § 12 in the loader and in `hkp_pack`.
- Derive the tag from the root opcodes of a declarative pattern. This needs declarative engines to exist and is a later amendment of this RFC.
- Phase 2, lazy plugin loading: hipDNN core loads an engine plugin only when a graph needs one of the operation families the plugin declares (§ 19). It is a separate, later body of work.
- Convert `ASM_SDPA_ENGINE` to a UED-backed ingestor engine. It then completes like every other engine, which removes the hand-written exception of § 5.2 and § 19.3 and the provider-local transition work. It is not part of Phase 1.

## 19. Phase 2: lazy plugin loading

Not yet built. Phase 2 is outside the change that implements Phase 1 and is not specified. Phase 1 is § 1 to § 18: the operation-family tag, UED-only plugin load and per-engine completion inside the hip-kernel-provider. Phase 2 is planned as a separate, later body of work that applies the same gate one level up, in hipDNN core, to whole engine plugins; heuristic plugins stay eager, because the load and create cost is in engine plugins such as MIOpen and hipBLASLt. A later amendment of this RFC specifies it. This section is non-normative: it states why Phase 2 exists, what it proposes, how it relates to Phase 1 and which questions its design settles.

### 19.1 Why

hipDNN core loads and initializes every engine plugin when the first handle is created, whatever graphs the process builds later.

- **Load cost.** The first `hipdnnCreate` loads every shared library in the engine plugin directories, resolves its entry points, enumerates its engine ids and names, and checks the ids for collisions across plugins. Nothing about a plugin is read before its library is loaded.
- **Linked libraries.** The MIOpen provider links MIOpen and the hipBLASLt provider links hipBLASLt, so loading either plugin also loads that library and runs its static initialization.
- **Per-handle cost.** Every backend handle creates one plugin handle per loaded plugin. For each, the MIOpen provider creates a MIOpen handle (`miopenCreate`) and the hipBLASLt provider a hipBLASLt handle (`hipblasLtCreate`), whether or not the process runs a graph either provider serves.
- **Failure isolation.** A plugin that fails to load is dropped with a warning in every process, including processes that never need it. A load error in one plugin should reach only the callers whose graphs need that plugin.
- **Scaling.** Each new provider adds its load time, static initialization and memory to every process. A process that runs only SDPA graphs should not load the MIOpen provider at all.

### 19.2 Proposal

- **Family sidecar.** A plugin may ship an optional sidecar file beside its library. The sidecar declares the operation families, named by the opcodes of § 3, for which the plugin has at least one engine. The claim is broad: "this plugin has an engine for these families", not a per-engine list. A sidecar can declare every family, one family or several.
- **Read before load.** When hipDNN core discovers a plugin library, it looks for the plugin's sidecar before it loads the library.
- **No sidecar: eager.** A plugin without a sidecar loads on handle creation, exactly as today.
- **Sidecar: surrogate.** A plugin with a sidecar is represented by a surrogate, a lazy wrapper that stands in for the plugin in the plugin manager and the handle machinery and looks like any other plugin to them. The surrogate loads the real plugin on the first graph query that matches its declared families under the Phase 2 match rule (§ 19.4 Q5), then forwards to it.
- **Pre-filter in core.** The applicability query skips every plugin with a sidecar whose declared families do not match the graph under the Phase 2 match rule (§ 19.4 Q5); a plugin without a sidecar is always asked. The seat is the plugin loop of the backend's applicability query (`EnginePluginResourceManager::queryApplicableEngineIds`), before the existing plugin API-version and override-shape filters, because those read the loaded plugin. A skipped plugin is not asked and, if it is a surrogate, not loaded. A surrogate that passes the match rule answers the existing filters from its sidecar or loads first (§ 19.4).
- **Generated sidecar for the hip-kernel-provider.** A build-time generator derives the hip-kernel-provider's sidecar from its packed descriptors, whose `operations` tags Phase 1 adds (§ 2), and from its hand-written engines (§ 19.3).
- **Per-plugin disable switch.** A runtime switch per plugin stops hipDNN core from loading that plugin at all. Its name follows one generic formula, such as `HIPDNN_DISABLE_ENGINE_<NAME>=ON`, so no plugin needs code of its own for it. The Phase 2 design fixes the name (§ 19.4).
- **Heuristic-ordered loading, later.** With surrogates in place, the load order can follow the heuristic. For a predicted ranking A > B > C across plugins, core loads A's plugin and queries it, and loads B's only if A is not applicable.

### 19.3 Relationship to Phase 1

| | Phase 1 (§ 1 to § 18) | Phase 2 |
|---|---|---|
| Layer | Inside the hip-kernel-provider | hipDNN core |
| Unit | One engine | One plugin library |
| Families declared by | The UED `operations` key (§ 2) | The plugin's sidecar |
| Defers | Reading an engine's non-UED descriptors and building the engine | Loading the plugin library and creating its plugin handles |
| Plugin C interface | Unchanged (§ 1.1) | Unchanged if the sidecar is a host-side file only (§ 19.4) |

- **Shared vocabulary.** Both phases name families by the opcodes of § 3. hipDNN core has no operation-set helper today; if Phase 2 uses any-of presence or split declarations (§ 19.4 Q5), it reuses the SDK helpers of § 14, which core already links, and keeps their over-approximation (§ 7).
- **Coverage of the hip-kernel-provider sidecar.** The `"any"` tags of the engines form the union that the sidecar must cover, while the `"only"` tags stay separate sets and are not flattened into that union (under the split-declaration rule of § 19.4 Q5; under a flat any-of rule they would be flattened). An engine with no tag forces the plugin's set to every family. That covers an untagged UED (§ 2.2) and every hand-written engine, which has no UED to carry a tag (§ 8.1): `ASM_SDPA_ENGINE` serves `sdpa` and `sdpa_bwd`, a transitional case that its conversion to a UED-backed ingestor engine removes (§ 18), and `HIP_FLASH2_ENGINE`, built only under its build option, serves `sdpa`. A generator that reads only the packs omits both while they are hand-written, so it needs another source for them or it declares every family. The descriptor roots are also chosen at run time: `HIPDNN_DESCRIPTOR_DIR` replaces the shipped tree, and `HIPDNN_DESCRIPTOR_RUNTIME_DIR` and `HIPDNN_DESCRIPTOR_PATH` add roots. A build-time sidecar cannot see them, and a drop-in UED that is untagged or tagged with a family outside the sidecar would be hidden, against § 15. The design states how core treats the hip-kernel-provider when any of them is set, for example by ignoring its sidecar and loading it eagerly.
- **Two gates in series.** Phase 2 decides whether the hip-kernel-provider loads for a graph. Phase 1 then decides which of its engines complete. A graph that passes the plugin's gate still meets the engine gate of § 7.
- **Not Phase 2.** Per-architecture KDP loading (§ 11) is follow-up work to Phase 1, inside the provider. Phase 2 does not depend on it.
- **Not the rejected manifest.** § 1.2 rejects a per-root descriptor manifest because it saves one file open per descriptor. The sidecar saves a whole library load, its linked libraries and its plugin handles.

### 19.4 Questions the Phase 2 design settles

1. **Engine ids and names without loading.** Engine enumeration and info (`hipdnnGetEngineCount_ext`, `hipdnnGetEngineInfo_ext`) and find by name and by id (`hipdnnGetEngineIdByName_ext`, `hipdnnGetEngineNameById_ext`) find the owning plugin through the id-to-plugin map that core builds when a plugin loads; the cross-plugin id collision check runs at that load too. An engine-id pin, the by-id calls and plan restore use the id-to-handle map that each backend handle builds at construction. Either the sidecar lists engine ids and names and core checks them against the plugin after load, or these calls load every surrogate. Core memoizes its engine index and never invalidates it, so a late load leaves the index stale.
2. **Sidecar schema, versioning, build binding and trust.** The fields: the families; the plugin API version and whether the plugin supports override execution, which the existing pre-call filters read and which are required if a surrogate answers those filters without loading (§ 19.2); and possibly the plugin's name and version. Binding the file to one plugin build (for example by build version or hash) so a stale file is detected, and verifying it against the plugin's real engine list after load. The rule for an opcode that core's table does not know, which a plugin newer than core can name: treat it as every family, or fail validation. Opcode changes follow the UED policy (§ 3.4, § 3.5): adding an opcode is not a version event, while renaming or removing one is a major-version event; to core, the old name is then an unknown opcode, handled by the rule above (including for out-of-tree files). The sidecar's own version and compatibility rule; [RFC 0005](./0005_Versioning.md) lists no such artifact. The policy when a sidecar fails validation or does not match its build: ignore it and load eagerly, or fail the plugin. Its trust: it sits in the plugin directory and has that directory's trust.
3. **Sidecar file naming.** Every engine plugin installs into one directory, so a fixed name such as `sidecar.json` cannot serve several plugins; the name binds to the plugin file. "Sidecar" already names the provenance files of descriptor packaging and the support-claim files of the integration-test bundles, and "manifest" collides with the rejected per-root manifest of § 1.2, so the new file kind needs a distinct name.
4. **Wildcard spelling.** Phase 1 has no literal wildcard: an omitted `operations` key is the only way to ask for every graph (§ 2.2). The preferred option for Phase 2 follows Phase 1—an omitted family list means every family, with no literal `*` and an empty list rejected as invalid—while keeping `*` open as the alternative for the Phase 2 design. Under that option, a sidecar file with no family list is distinct from an absent sidecar file: no sidecar file means eager load at handle creation (§ 19.2), whereas a sidecar file with no family list is a lazy surrogate considered for every graph, deferring library load from handle creation to the first query.
5. **Match and listing rule.** As in § 2.2, a plugin lists the families it serves, not its epilogue nodes: the MIOpen and hipBLASLt providers accept a fused `pointwise` node after a convolution, batchnorm or matmul and do not list `pointwise` for it. Three match rules are open for Phase 2. Under **any-of presence** (the operation set of § 3.3), the pre-filter is a sound over-approximation that never hides a plugin, but because the MIOpen provider serves standalone `pointwise`, it must list `pointwise` and therefore loads for every graph holding a pointwise node (`matmul+bias`, `matmul+gelu`, `rmsnorm` with activation). Under **primary-node classification**, core skips MIOpen on fused pointwise graphs, but core must maintain a cross-provider classification rule (a naive root-node rule fails for graphs such as `rmsnorm_bwd` that begin with `pointwise`), and a misclassification hides a plugin with no error. Under **split declarations**, the sidecar declares its `"any"` families and its `"only"` sets separately, as Phase 1 does per engine with `operations_match` (§ 2.2): an engine that lists `["pointwise"]` with `"only"` is considered only for a graph whose every node is pointwise. The plugin is asked when the graph's operations intersect the `"any"` families, or when the graph is non-empty and a subset of one of the `"only"` sets. This rule is sound, because each half is the Phase 1 engine gate and so never hides a plugin that one of its engines would accept. It needs no cross-provider classifier in core, because core reuses the SDK helpers of § 14, and it skips both the MIOpen provider and the hip-kernel-provider on `matmul+gelu`. The Phase 2 design also chooses between keeping one `"only"` set per engine, which is exact, and merging them into one list, which is still sound but looser: a merged `["pointwise"]` and `["convolution"]` wake the plugin on a convolution+pointwise graph. The design chooses between the three rules and tests the chosen rule against fused graphs.
6. **Sidecar soundness.** A sidecar that omits a family one of its plugin's engines serves hides the whole plugin with no error: the mis-tag risk of § 17.2 at plugin granularity. A hand-written `"only"` declaration, such as the MIOpen provider's standalone pointwise, is the same kind of soundness claim, and the guard covers it too. Only the hip-kernel-provider's sidecar is generated (§ 19.2). The design names who writes the MIOpen and hipBLASLt sidecars, how a family missing from one is caught, and a guard, like the mis-tag guard of § 16, that compares the admitted engine ids with and without the plugin pre-filter.
7. **Caches and static ordering.** The exact engine cache, autotune rankings and static ordering reconcile against the candidates that applicability returns. A sound sidecar never hides an applicable engine. Caches can lose candidates only through an unsound sidecar or through heuristic-ordered loading, which queries some plugins and not others: a cached winner from a plugin that was not queried is skipped, and a cache entry declines when one of its candidates was not sampled. The design states whether that is intended or whether heuristic-ordered loading keeps the plugin of a cached candidate.
8. **Late load under concurrency and per-handle creation.** Core must choose between two per-handle creation policies: **lazy per-handle creation**, where each backend handle creates its plugin handle on its own first matching need (so handles that never need the plugin pay neither `miopenCreate` nor `hipblasLtCreate`), or **eager backfill**, where the first late load creates a plugin handle for every live backend handle (so every live handle pays immediately). Under either policy, each new plugin handle needs its backend handle's stored stream, the late-loaded plugin needs the current plugin log level (core pushes both today only to plugins and plugin handles that already exist), and the handle's handle-to-plugin and id-to-handle maps—fixed after handle construction today—change from a query thread while other threads query.
9. **Load failure at first use.** If the real load fails, the surrogate declines with one ERROR. Phase 1 declines for one plugin-library load and retries on reload (§ 6.3, § 8.4). The design states whether a surrogate declines for the process lifetime or for one plugin-manager lifetime, whether the plugin's ids stay listed, and whether a query pinned to one of them reports the load error as its status or returns a plain "not applicable".
10. **Exit hooks and unloading.** hipDNN core registers its exit-time shutdown handler after it loads the plugins, because a plugin registers its static destructors when its library loads and the handler must run before them. A late load needs its own registration, which must not grow without bound across reloads. The design also states how a surrogate behaves under each mode of `hipdnnSetPluginUnloadMode_ext`, and whether `hipdnnGetLoadedEnginePluginPaths_ext` reports loaded or discovered plugins.
11. **The disable switch's `<NAME>`.** A plugin's name is known only after its library loads (`hipdnnPluginGetName`), so `<NAME>` comes from the library file name, or from a sidecar field for plugins that have one; the loaded name cannot serve, because the switch must act before load. The switch applies to plugins with and without a sidecar. Environment variable names cannot portably hold `-` or `.`, so the name needs a sanitization rule. `HIPDNN_DISABLE_ENGINE_<NAME>` is a near miss of `HIPDNN_DISABLE_ENGINES`, which disables single engines and which only the ingestor reads (§ 5.1); the design may choose a different stem.
12. **Deterministic plugin order.** The backend's applicability loop visits plugins in the iteration order of an unordered map, and a find-first query stops at the first plugin that yields engines, so that plugin is arbitrary today. Heuristic-ordered loading needs a defined order, and a ranking across plugins that have not loaded has no candidates to rank.
13. **Generator gating and architectures.** The generator is gated on the same predicates as the packs. A dormant pack writes nothing, and its sidecar must then be absent too, which means eager, rather than stale. The packs are per-architecture shards; the design chooses one sidecar with the union of every shard or one sidecar per shard.
14. **Execution contract and hipGraph capture.** Deferring `miopenCreate` and `hipblasLtCreate` moves device allocations and library initialization out of handle creation and into support queries or plan building. The execution contract (`docs/PluginDevelopment.md`) allows persistent library state at handle creation and forbids device or pinned-host allocation and synchronization during support queries and plan build; a deferred allocation can also invalidate another thread's Global-mode hipGraph capture. Phase 1 completion does none of this (§ 5.3). The design settles whether to revise the contract, add a warm-up API or provide an opt-in eager load.
15. **Packaging.** Each provider installs the file beside its shared library. TheRock's default `lib` artifact component takes shared libraries by name pattern (`*.so`, `*.dll`, `*.dylib`), so a JSON file beside a plugin is not packaged unless the provider's artifact descriptor includes it, and it ships with the plugin library, not with the per-architecture content.
16. **Probes and baseline measurement.** Existing Python probes (such as `projects/hipdnn/python/frontend_wheel_package/tests/probes/pass_by_value.py`) assume plugins are already loaded after handle creation and must be updated. Phase 2 also needs its own per-plugin load, create, host-RSS and device-memory baseline before design; Appendix A measures Phase 1 only.

## 20. Open questions

1. **Index or the full non-KDP parse at the first completion?** § 5.2 states the design-time choice between the index and a full parse of every non-KDP file with a header-only read of every KDP. The evidence that decides it is the index-fallback comparison in Appendix A.
2. **Opcode names.** The vocabulary follows #13177 (§ 3.1), whose review has not closed; the `rmsnorm` name is under discussion. The decision is #13177's review outcome; the table of § 3.2 follows it.
3. **Plugin SDK minor-version order relative to #13177.** Both changes bump the plugin SDK minor version. Which lands first, and so which takes the next number, is open; it follows the order in which the changes merge.

## 21. Glossary

- **Operation family:** the set of graphs that hold a node of one `NodeAttributes` arm, named by its opcode (§ 3).
- **`operations`:** the optional UED key listing the opcodes an engine can serve (§ 2).
- **`operations_match`:** the optional UED key that selects the test of the graph's operations against `operations`: `"any"`, the default, or `"only"` (§ 2.2).
- **Operation set (of a graph):** the opcodes of the `attributes_type()` of the graph's nodes (§ 3.3).
- **UED stage:** the part of plugin load that reads every UED and applies the UED-level checks, and nothing else (§ 5.1).
- **UED record:** what the UED stage keeps for one engine: id, name, `sdk_version`, `operations`, `operations_match` and source path (§ 5.1). The stage also keeps the id of each disabled engine, which it does not advertise.
- **Descriptor index:** the once-built prefix index over every non-UED file, keyed by `id`, or by `(id, arch)` for a pack or standalone kernel (§ 5.2).
- **Completion:** reading an engine's own descriptors, running the per-engine checks and building its shared state (§ 5.3).
- **Eager resolver:** the loader path that resolves every engine's descriptor set and builds its state manager at load (`loadValidatedDescriptorSets`); tools call it, and completion runs the same per-engine checks (§ 10).
- **Pack drop:** the removal of one KDP from an engine when a matcher, dispatch or kernel check fails; the engine keeps its other packs (§ 5.3).
- **Settle, refuse, poison:** the rules by which the loader resolves one descriptor key across roots. The earliest root that holds a valid definition settles the key. Identical definitions collapse. Differing definitions in one root poison the key. A differing definition in a later root is refused (§ 5.2).
- **Census:** a test that compares the engines loaded from a build's production descriptor root with the UEDs staged in that root (§ 16).
- **Advertised:** an engine whose id and name the plugin has reported to the host (§ 6.1).
- **Decline (an engine that declined):** an advertised engine whose completion failed, which omits itself from applicability and reports as not found by id (§ 6.5).
- **Proxy engine:** the provider-local engine that holds an advertised engine's slot until it completes (§ 8.1).

## Appendix A: Evaluation method

A measurement judges the design. This appendix fixes its form; no number appears here. Every floor and rule is written down before any data is taken and is kept with the measurement record.

- **Counters on a non-matching workload.** On a workload whose graphs pass no engine's gate (§ 2.2): the number of non-UED descriptor files opened at plugin load; the number of engines completed; and the descriptor bytes read at plugin load, which must come only from `*.ued.json`. Each is exact and deterministic. The completion count comes from the completion log line of § 8.2.
- **Per-phase startup ratio.** The discover and create phases of plugin load, the new design against the eager load, reported as a median and a spread over repeated runs, with whole-process load reported beside them. Judged per single-shard root (each packed architecture of the shipped tree) and on the multi-arch root (all packed shards installed together under one root, where `pack_arch` duplicates shared non-KDP descriptors across shards).
- **Attributable memory ratio.** Retained memory after the create phase, minus the memory level after the library is loaded, new design against eager, per single-shard root and on the multi-arch root.
- **Scaling slope.** Unmatched engines are added by cloning a shipped family with a fresh UED id and name; startup time and attributable memory are measured per added unmatched engine and per added kernel, new design against eager, by a least-squares fit. The slope is measured on each shipped-tree shard grown with clones.
- **First matching query.** The latency of the first query that completes engines is reported beside the eager cost of loading the same engines' files, for every engine whose gate the graph passes (§ 2.2). It shows cost moved, not removed. It enters the verdict only through the net end-to-end ratio.
- **Net end-to-end time.** On realistic single-family workloads, an SDPA forward graph and an RMSNorm forward graph, the time from the start of plugin load to the first result of the matching query: the discover and create phases of plugin load plus the first matching query, which includes the Tier 1 index build and the Tier 2 completion of the matched engines. It is measured for the new design and for the eager load, and reported as a median ratio, new design over eager, with a spread over repeated runs, per single-shard root and on the multi-arch root. The startup phases and the first matching query stay reported separately. The floor is a direction, not a tuned number: net time below eager, a ratio under 1. A ratio whose spread straddles the floor is re-measured once with a larger sample, per the rule in the measurement record. The tree with the rocKE engines enabled is reported only.
- **Index fallback.** The index build against the pass of § 5.2 (a full parse of every non-KDP file and a header-only read of every KDP), on each single-shard root and on the multi-arch root, by wall clock; the rule of § 5.2 decides (selecting the fallback only when the index costs at least half as much on every single-shard root and on the multi-arch root).
- **Trees.** The baseline is taken at the base of the implementing change, on the shipped tree built with `HIPKERNELPROVIDER_ENABLE_FLYDSL=ON` (since `HIPKERNELPROVIDER_ENABLE_FLYDSL` defaults to `OFF` in `dnn-providers/hip-kernel-provider/CMakeLists.txt`). The tree with the rocKE engines enabled is reported only, as the convolution and large-attention workload.
- **Verdict.** The design is rejected if, on the non-matching workload, a non-UED descriptor file is opened or read at plugin load or an engine completes; if a ratio or slope floor is missed on any single-shard root or on the multi-arch root; or if the net end-to-end ratio is not under 1 on any single-shard root or on the multi-arch root for either single-family workload.
