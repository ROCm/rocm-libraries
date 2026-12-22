# Adding a New Operation to hipDNN

A contributor walkthrough for landing a new op across the hipDNN stack. The code generator handles the bulk of the implementation — schema wiring, descriptor boilerplate, frontend plumbing, and tests — leaving only review and a few judgment-heavy pieces for you. Without agentic AI, the same steps apply but the final integration details and polishing will need to be completed by hand.

## Table of Contents

**Quick Start**
- [Two Decisions Before You Run the Agent](#two-decisions-before-you-run-the-agent)
- [Run `/hipdnn-codegen`](#run-hipdnn-codegen)
- [Review Implementation](#review-implementation)
- [PR Checklist](#pr-checklist)

**Supplementary Reference** *(read when you need it, not by default)*
- [cuDNN Parity Rules](#cudnn-parity-rules)
- [Cache-Key Annotations](#cache-key-annotations)
- [Operand Features](#operand-features)
- [Work Model (FLOPs)](#work-model-flops)
- [Corpus Generation (UHD shapes)](#corpus-generation-uhd-shapes)
- [Op-Schema Registry Annotations](#op-schema-registry-annotations)
- [File Map (PR Diff Template)](#file-map-pr-diff-template)
- [Layer-by-Layer Reference](#layer-by-layer-reference)
- [Testing Requirements](#testing-requirements)
- [Troubleshooting](#troubleshooting)
- [Reference Links](#reference-links)

---

# Quick Start

Adding a new op touches FlatBuffers schemas, backend descriptors, frontend nodes, JSON utilities, and tests at four levels. Most of it is mechanical.

> [!IMPORTANT]
> Preferred workflow: use an agentic AI that can run the [`hipdnn-codegen`](../tools/DescriptorGenerator/.claude/skills/hipdnn-codegen/SKILL.md) skill. The skill drives the full workflow — schema construction, code generation, file placement, build, and tests — with only a handful of confirmation prompts from you.

```
Decisions (you) → /hipdnn-codegen (agent) → Review implementation (you) → PR
```

**Without agentic AI:** either follow the [`hipdnn-codegen` skill file](../tools/DescriptorGenerator/.claude/skills/hipdnn-codegen/SKILL.md) as the manual procedure, or use a chat-only AI as a reading assistant while you carry out the referenced repo edits yourself. Pair it with the [Layer-by-Layer Reference](#layer-by-layer-reference) and [Testing Requirements](#testing-requirements) below.

## Two Decisions Before You Run the Agent

1. **FBS schema** — decide whether to write the schema yourself or let the agent construct it. If you have a schema or a written description of one, point the agent at it. Otherwise, leave it to the agent: it derives the schema from the cudnn-frontend source and asks you to confirm before continuing.
2. **Op semantics** — anything that diverges from or extends cuDNN: discrete mode enum members (e.g., reduction op type, pointwise kind), extra inputs, different output-shape rules, hipDNN-only behavior. The agent uses mode members to populate the `enum_def` block; deviations become comments in the generated code.

The agent handles cuDNN naming parity (`_EXT` decisions) automatically and will prompt you if it cannot determine the cuDNN equivalent. See [cuDNN Parity Rules](#cudnn-parity-rules) for details.

## Run `/hipdnn-codegen`

```
/hipdnn-codegen <op-name>
```

| Scenario | Mode |
|---|---|
| Brand new operation (nothing exists yet) | `--mode full` |
| Adding backend only (frontend exists or will land later) | `--mode backend` |
| Adding frontend only (backend descriptor already exists) | `--mode frontend` |

The agent will:

1. Construct (or accept) the FBS schema and **ask you to confirm it** before continuing — this is the mandatory user gate.
2. Wire the schema into `flatbuffers_sdk/schemas/graph.fbs` and `flatbuffers_sdk/CMakeLists.txt`, then rebuild the FlatBuffers SDK target.
3. Pick the next free descriptor type and attribute name range, derive the YAML config, run the generator.
4. Place generated source files; insert fragment snippets into shared files (enum headers, factory switches, string utilities, CMake lists).
5. Build the project and run unit tests.
6. May ask clarifying questions afterward on isolated pieces of logic (e.g., output-shape strategy, custom validation rules).

If you've already written the FBS schema or have a written description of one, point the agent at it instead.

## Review Implementation

After the agent finishes, go through the output before opening a PR:

- **Schema** — re-read the generated FBS schema. Confirm field names, types, and any shared includes look right. The agent asks for confirmation before continuing, but a second read after generation catches anything missed in the preview.
- **Backend enums vs cuDNN** — open [`docs/PortingGuide.md`](./PortingGuide.md) and the cudnn-frontend node header side-by-side with the generated `HipdnnBackend*.h` entries. Verify `_EXT` is applied where expected and absent where the name matches cuDNN exactly. Pay particular attention to the compute-data-type attribute: `MATH_PREC` vs `COMP_TYPE` follows cuDNN — check what the cuDNN equivalent (or the closest op in the same family) uses if unsure.
- **Node logic** — read `<Op>Node.hpp` alongside the corresponding cudnn-frontend node class (`include/cudnn_frontend/node/<op>.h`). Compare `infer_properties_node()` and `pre_validate_node()` against the cuDNN equivalent: fill in stubs, add any validation rules or shape logic that cuDNN enforces but the agent did not emit, and verify that optional tensors and fields still have appropriate validation (e.g., conditional dim checks, presence guards).
- **Test cases** — skim the generated integration tests. Add operation-specific tests beyond the round-trips where needed: multi-input variants, multi-op graph chains, edge cases (zero-sized dims, fused activations).

**Optional (if applicable):**

- **End-user sample** under `samples/<op>/` — add if an engine is available for the op. Wrap `graph->build(handle)` with `HIPDNN_FE_CHECK_SKIPPABLE` so the test is gracefully skipped when no engine supports the configuration. See `samples/convolution/ConvFprop.cpp` as a template.
- **Python bindings** — the one piece the agent does not generate automatically. Add a `.def(...)` line in `python/frontend_bindings/src/graph_bindings.cpp` and register the attributes class in `python/frontend_bindings/src/attributes_bindings.cpp` (check that file for the current curated set). When cuDNN's Python frontend has the op, also add its cuDNN keyword overload in `python/frontend_bindings/src/graph_kwargs_bindings.cpp`; a new pointwise mode gets its cuDNN-named method in `python/frontend_bindings/src/pointwise_bindings.cpp`. You can also explicitly ask the agent to do this before it finishes.

## PR Checklist

Copy-paste this into your PR description.

```markdown
## Adding-a-New-Operation Checklist

### Review
- [ ] FBS schema field names, types, and shared includes look correct
- [ ] cuDNN equivalent identified (per docs/PortingGuide.md); attribute set and semantics aligned
- [ ] `_EXT` suffix correct: present on hipDNN-specific names, absent where the name matches cuDNN exactly (numeric value parity is NOT required)
- [ ] `infer_properties_node()` and `pre_validate_node()` reviewed against the cudnn-frontend node class; stubs filled in, validation rules aligned, and optional tensors/fields have appropriate presence guards
- [ ] Integration tests cover the op's meaningful variants; no important edge cases missing
- [ ] (Optional) Python bindings updated if op is on the Python surface, including the cuDNN keyword overload when cuDNN has the op

### Implementation
- [ ] FBS schema added in `flatbuffers_sdk/schemas/` (NOT `data_sdk/`)
- [ ] Schema added to the `_hipdnn_flatbuffers_sdk_schemas` list in `flatbuffers_sdk/CMakeLists.txt`
- [ ] `graph.fbs` `NodeAttributes` union updated and include added
- [ ] Operation family: a row for the new `NodeAttributes` arm, in enumerator order, in `OPERATION_FAMILIES` (`plugin_sdk/include/hipdnn_plugin_sdk/ingestor/OperationFamily.hpp`; a `static_assert` ties its size to the arm count), and the same opcode at the same position in the three copies the tests pin to it: the `operations` item enum (`properties.operations.items.enum`) in `plugin_sdk/schemas/universal_engine_descriptor.schema.json`, `_OPERATIONS` in `dnn-providers/hip-kernel-provider/descriptor-packaging/python/hkp_pack/descriptors.py` (repository root) and `OPERATIONS` in `tools/IngestorGenerator/codegen/models.py`. Without the opcode no UED can list the op in `operations`, so the op wakes no tagged engine (RFC 0028 § 2.3)
- [ ] `hipdnn_flatbuffers_sdk` target rebuilt; generated headers committed
- [ ] New/changed tensor-uid fields annotated `(cache_uid)` (or a documented reason they're not), plus `work_data_dependent` where the tensor's contents decide the work (with a `hipdnn_bench::declaredContents` rule for each such operand); `cachekey_generated.h` and `node_operands_generated.h` regenerated and committed (the same generator run also writes the tools-internal operand table `node_operand_table_generated.h`; an optional scalar or vector attribute also needs a row in `tools/uhd_gen/optional.py` `ATTRIBUTE_DEFAULTS`) — see [Cache-Key Annotations](#cache-key-annotations) and [Operand Features](#operand-features)
- [ ] Attribute table annotated `(matcher_opcode: "...")`; every scalar tensor-uid field carries `matcher_input_tensor` or `matcher_output_tensor` plus `matcher_name`, and every tensor-uid vector carries one direction flag only; `op_schema_registry_generated.h` and `op_schema_registry.json` regenerated and committed — see [Op-Schema Registry Annotations](#op-schema-registry-annotations)
- [ ] Work model: `nodeFlops` overload and `logicalFlops` case added in `EngineFeatures.hpp` with an entry in `EveryNodeTypeHasDeclaredWorkOrNoCountingConvention`, or the op listed in `NO_COUNTING_CONVENTION` with a reason — see [Work Model (FLOPs)](#work-model-flops)
- [ ] Corpus generation: `tools/corpus_gen/operations/<op>.opmeta.json` declares the operation's parameters, regimes and graph builder, the builder is in `GraphBuilders.hpp` and registered in `GraphBuilderRegistry.hpp`, and `TestEveryGraphBuilder` has a case for it; without these no engine for the op can be measured or given a UHD model — see [Corpus Generation (UHD shapes)](#corpus-generation-uhd-shapes)
- [ ] Backend descriptor type enum value assigned
- [ ] Backend attribute name range assigned
- [ ] (If new mode enum) `HipdnnBackendAttributeType.h` type tag added; `Hipdnn<Op>Mode.h` written; `hipdnn_backend.h` updated; `DataTypeConversion.{hpp,cpp}` and `DescriptorAttributeUtils.{hpp,cpp}` updated
- [ ] Backend descriptor + DescriptorFactory + NodeFactory.{hpp,cpp} + BackendEnumStringUtils.hpp updated
- [ ] Frontend `Types.hpp` enum + `toBackend*` + `fromHipdnn*` converters present (if new mode enum)
- [ ] Frontend attributes + packer + unpacker + OperationUnpacker switch + `NodeType.hpp` entry + node + Graph API method present
- [ ] All `CMakeLists.txt` updated (backend src, backend tests, frontend tests, tests/frontend)
- [ ] All test layers from the matrix have at least one test (see Testing Requirements)
- [ ] Lowering + lifting round-trip + tensor sharing + auto-UID + per-scalar tests present
- [ ] `TestBackendEnumStringUtils.cpp` updated with new enum entries
- [ ] `ninja check` passes.
- [ ] `ninja format` + `ninja check_format` pass
- [ ] ASAN build (`cmake -DBUILD_ADDRESS_SANITIZER=ON ..` + `ninja check`) clean
- [ ] No clang-tidy errors, no compiler warnings
- [ ] Test coverage ≥80% (no regression)
```

---

# Supplementary Reference

The sections below are for when you need them — debugging an agent failure, reviewing a PR, or doing a layer manually.

## cuDNN Parity Rules

hipDNN aims for **naming parity** with cuDNN where the operation has a cuDNN equivalent. The `_EXT` suffix encodes "this name has no cuDNN equivalent (or differs from cuDNN)".

> [!IMPORTANT]
> Parity is **nominal, not numeric**. Enum *names* mirror cuDNN; enum *values* do not. hipDNN values pack densely from 1 (e.g., `HIPDNN_BACKEND_OPERATION_REDUCTION_DESCRIPTOR = 31`); attribute names use clean 100/200/300 ranges. The agent picks the next free value when generating an enum entry.

### The `_EXT` Rule

A name **matches cuDNN** when everything after the `HIPDNN_` / `CUDNN_` prefix is identical. If a match exists, omit `_EXT`; if there is no cuDNN equivalent or the shape differs, add it.

| Case | Example | Suffix |
|---|---|---|
| Exact cuDNN equivalent | `HIPDNN_BACKEND_OPERATION_REDUCTION_DESCRIPTOR` ↔ `CUDNN_BACKEND_OPERATION_REDUCTION_DESCRIPTOR` | **No** `_EXT` |
| hipDNN-specific (no cuDNN equivalent) | `HIPDNN_OPERATION_TYPE_CONVOLUTION_FORWARD_EXT` — no cuDNN operation-type enum | `_EXT` |
| hipDNN name differs from cuDNN equivalent | `HIPDNN_BACKEND_OPERATION_BATCHNORM_DESCRIPTOR_EXT` — cuDNN uses `CUDNN_BACKEND_OPERATION_NORM_FORWARD_DESCRIPTOR`, not a batchnorm-specific name | `_EXT` |

The decision applies to four name surfaces: the descriptor type name, each per-tensor / per-data-field attribute name, the compute-data-type attribute name, and the operation-type enum name. Reviewers verify by inspecting the resulting `HipdnnBackend*.h` enums.

### Sources of Truth

- [`docs/PortingGuide.md`](./PortingGuide.md) — cuDNN ↔ hipDNN API mapping
- [`docs/OperationSupport.md`](./OperationSupport.md) — which cuDNN ops are currently supported
- The open-source [`cudnn-frontend`](https://github.com/NVIDIA/cudnn-frontend) headers — for the canonical `CUDNN_*` constant identifiers as referenced by the wrapper

### Recording Deviations

A `_EXT` suffix is itself the marker for "not in cuDNN". Add a short comment in the descriptor or schema for any non-obvious semantic difference.

---
## Cache-Key Annotations

The kernel-ingestor winner cache reuses a benchmarked kernel ranking across graphs that
describe the same work. Annotations in the `.fbs` files decide which fields identify that
work: they drive `scripts/gen_cache_key.py`, which generates the hash and logical-equality
functions in `cachekey_generated.h`.

### Choosing an annotation

A field participates in the key unless annotated. For each field you add, ask whether a
kernel measurement taken on one graph would still be valid for another differing only in
this field.

| Field | Annotation | Effect |
|---|---|---|
| Irrelevant to the measurement | `(cache_ignore)` | Excluded from the key. Names, ids, and routing hints — `Graph.name`, `Graph.id`, `Graph.preferred_engine_id`. |
| Holds a tensor uid | `(cache_uid)` | Folds the tensor's position in `Graph.tensors` rather than the caller's uid. |
| Anything else | none | Folded by value. |

`(cache_uid)` exists because a uid is a caller-assigned label, not structure. Folding it raw
would change the key when a graph is renumbered and preserve it when an operand is rewired —
both wrong. Positions come from the vector marked `(cache_uid_domain)` resolved against the
field marked `(cache_uid_key)`; both are already set, on `Graph.tensors` and
`TensorAttributes.uid`.

### Getting it wrong is silent

The generator checks that a `(cache_uid)` field is an integer, never that the annotation is
the right one. Both mistakes compile:

- **A missed `(cache_uid)`** keys on the raw uid, so structurally identical graphs numbered
  differently never share an entry. Costs a redundant benchmark.
- **`(cache_ignore)` on a field that changes the work** makes two different graphs share one
  entry, so the cache serves the wrong kernel. Costs correctness.

A name is not evidence: `PointwiseAttributes.axis_tensor_uid` is an axis index despite the
suffix, and is correctly unannotated.

The schema must contain exactly one domain-shaped vector: a root vector of tables whose element
carries one integer `cache_uid_key`. The generator refuses to emit when a second candidate
exists, because ordinals would have no defined answer.

### Adding a field

1. Annotate it, or deliberately leave it unannotated.
1. Regenerate `cachekey_generated.h`. It does not come from the ordinary `flatc` step, since
   `flatc` does not expose custom attributes to its C++ output; `scripts/gen_cache_key.py`
   re-derives it from the compiled schema. The `cache-key-hipdnn` pre-commit hook does this
   on any change under `flatbuffers_sdk/schemas/` or to the script, and CI runs pre-commit on
   every pull request, so a stale header fails there.
1. Add a case to
   [`TestGraphContentKey.cpp`](../flatbuffers_sdk/tests/flatbuffer_utilities/TestGraphContentKey.cpp): a keyed
   field needs a differs-implies-unequal case, an ignored field an equal-despite-difference
   case, and a tensor reference both equal-under-renumbering and unequal-under-rewiring.

A new `.fbs` file must redeclare any annotation it uses (`attribute "cache_uid";`). `flatc`
scopes attribute declarations to the schema being compiled; unlike types, they are not
inherited through `include`.

## Operand Features

UHD heuristics describe each graph node by its operands (`EngineFeatures.hpp`). The same
annotations drive `scripts/gen_node_operands.py`, which generates a per-node-type visitor in
`node_operands_generated.h`, so a new op publishes its operands with no per-op code:

| Field | Published as (`graph.nodes[i].…`) |
|---|---|
| `(cache_uid)` tensor reference `x_tensor_uid` | `x.data_type`, `x.rank`, `x.numel`, `x.virtual`, `x.dims[d]`, `x.strides[d]` |
| `(cache_uid)` uid vector `input_tensor_uids` | the same, per element, under `input[k].…` |
| scalar, enum or bool attribute | its name; an absent optional is not published |
| numeric vector attribute (`stride`, `window`) | `name[k]` per element |
| string, table, struct, union, byte vector | nothing |

Mark a `(cache_uid)` field `work_data_dependent` when the referenced tensor's **contents**
change how much work the node does — valid lengths (`seq_len_*`), page tables, block masks,
MoE `first_token_offset`, `TensorAttributes.ragged_offset_tensor_uid`. The node then
publishes `data_dependent = true`, and its work count is the declared extent its shapes give. Leave it
off an operand read densely whatever its values (an additive bias, dropout seed, MoE
`token_index`). The annotation changes neither the cache key nor `flatc`'s output.

A `work_data_dependent` operand also needs a rule in `hipdnn_bench::declaredContents`
(`tools/bench/include/hipdnn_bench/InputDomain.hpp`) that writes contents making a run the
declared problem; without one a timed run reads zeros (lengths and offsets of 0, a mask keeping
nothing). An operand whose declared
contents the rule cannot derive fails the bench run with an error naming it.

The same run writes `tools/common/include/hipdnn_tools/node_operand_table_generated.h`, the
tools-internal table `OPERANDS` (never installed): every operand of every node type, marked
optional when a valid node may leave it out. An optional scalar, an optional tensor reference,
a vector of tensor references and a vector attribute are optional (the schema fixes no vector
length). UHD models must read each such operand through `value_or_default` or behind `present`
([RFC 0019 §6.7](./rfcs/0019_UniversalHeuristicDescriptor.md#67-per-node-operand-features) and
§6.8 rule 9): the descriptor validator warns, and `uhd_gen promote` refuses, a signature that
reads one bare. A new optional scalar or vector attribute therefore needs a row in
`tools/uhd_gen/optional.py` `ATTRIBUTE_DEFAULTS`, stating what the API means when it is unset
(`test_every_optional_attribute_hipdnn_lists_has_a_default` fails until it has one).

Both headers are regenerated by the build and by the `node-operands-hipdnn` pre-commit hook on
any schema change. `node_operands_generated.h`'s `visit()` asserts at compile time that its last
case is `NodeAttributes::MAX`, so a header left stale by a new node type fails to compile; rerun
`scripts/gen_node_operands.py`.

## Work Model (FLOPs)

UHD heuristics also publish each node's logical work, `graph.nodes[i].flops`, and the graph
aggregates built from it: `graph.flops`, `graph.flops_by_type.<Type>` and
`graph.arithmetic_intensity`. `graph.flops` is the numerator of the `tflops` label, the default
ranking metric. Unlike operands, the count is not generated: every `NodeAttributes` member needs
one of two decisions in `plugin_sdk/include/hipdnn_plugin_sdk/heuristics/EngineFeatures.hpp`.

- **A formula.** Add a `nodeFlops(const Graph&, const <Op>Attributes&)` overload beside the
  others, and to the `logicalFlops` switch the case
  `case NodeAttributes::<Op>Attributes: return flopsOf(graph, node.attributes_as_<Op>Attributes());`.
  Count the problem's **logical** work, not the work an implementation executes
  ([RFC 0019 §6.8](./rfcs/0019_UniversalHeuristicDescriptor.md#68-the-work-model)): a
  multiply-add is 2 whatever the element type (an integer GEMM's count is its operations),
  elementwise work 1 per output element, a transcendental 1; tile padding, recomputation and
  skipped blocks do not count, so every engine reports the same number.
  Return `std::nullopt` (unknown, never 0) when the operands do not determine the count: a
  missing tensor, a non-positive dim, shapes that do not compose. The `perElement`, `windowed`,
  `convolutionFlops` and `attentionFlops` helpers cover the common shapes. Add the formula to the
  table in RFC 0019 §6.8. An op whose work its schema cannot express may take the count from a
  declared attribute instead, as `CustomOpAttributes` does with `declared_flops`: its plugin
  states the work, and an undeclared node is unknown.
- **No counting convention.** Add the member to `NO_COUNTING_CONVENTION`, with a one-line
  reason above it, as for `NONE` (not an operation); it then needs no overload and no case.
  Every node of that type has unknown work, so a graph containing one publishes no
  `graph.flops` and no `graph.arithmetic_intensity`:
  its benchmark rows carry no `tflops` label, no `tflops` model can score it, and no feature
  derived from FLOPs can be extracted for it. Its `graph.flops_by_type.<Type>` is absent; other
  types' entries are not. Models of `time` are unaffected, since measured time needs no work
  count. Reserve this for ops whose work neither the graph describes nor a plugin can declare.

An operand marked `work_data_dependent` does not make the count unknown: count the problem the
graph **declares** (padded lengths, every routed row, a paged cache's declared keys), and the
node's `data_dependent` feature tells a model that the operand's contents may cut it short
([Operand Features](#operand-features), RFC 0019 §6.8 rule 4). Never read an operand's contents
in `nodeFlops`.

`EveryNodeTypeHasDeclaredWorkOrNoCountingConvention` in
`plugin_sdk/tests/heuristics/TestEngineFeatures.cpp` holds one representative one-node graph per
counted type, built with `single(...)`, and its expected count. It iterates every
`NodeAttributes` member and fails for one that has neither an entry there nor a place in
`NO_COUNTING_CONVENTION`, or has both. A new op with a formula therefore adds an entry; a new op
with neither decision fails the test.

`/hipdnn-codegen` emits all three pieces as stubs under `fragments/`:
`node_flops_overload.txt`, `logical_flops_case.txt` (which also carries the
`NO_COUNTING_CONVENTION` alternative) and `work_model_test_case.txt`. Fill in their TODOs: the
stub overload returns unknown, and the stub test entry's expected count of 0 fails until replaced.

## Corpus Generation (UHD shapes)

Every UHD model of an engine is trained on problems `hipdnn_corpus_gen` generates and offers to
the engine, locally (the `hipdnn-uhd` skill) or on the UHD pipeline. It only generates the
operations declared in `projects/hipdnn/tools/corpus_gen/operations/`, one `<op>.opmeta.json` per
operation, so an engine for a new op type cannot be measured until the op is declared there.
Nothing else says so: `hipdnn_corpus_gen --operation <op>` stops with
`no declaration for operation '<op>'`, and a run without `--operation` offers the engine every
declared operation, finds it serves none of them, and generates 0 problems.

- **The declaration.** Copy the closest existing file (`rmsnorm_fwd.opmeta.json` for a norm,
  `sdpa_fwd.opmeta.json` for attention) and keep its layout: `operation`, `parameters` (name,
  type and values of each problem dimension, as the `--keep q.<p>=<v>` facets name them),
  `regimes` and `constraints` (what makes a problem valid), `graph_builder` (`function`,
  `source`, `arguments`), and the `archetypes` and `mixture` real workloads are drawn from. The
  `hipdnn-uhd` skill's `corpus-facets.md` describes how the parameters and facets are used.
- **The graph builder.** `graph_builder.function` names an adapter registered in
  `corpus_gen/include/hipdnn_corpus_gen/GraphBuilderRegistry.hpp`, which builds the operation's
  graph with the helpers in `GraphBuilders.hpp`. `TestGraphBuilderRegistry` fails when a shipped
  declaration names a builder that is not registered, and `TestEveryGraphBuilder` when a
  registered builder has no case.
- **The work model.** A `tflops` model also needs the op's `nodeFlops`
  ([Work Model (FLOPs)](#work-model-flops)); without it the generated problems train only a
  `time` model.

An engine whose match symbol is named after the operation (`<ns>.<op>.graph_match`) is matched
to it by name; otherwise the first corpus asks the engine which declared operations it serves.

---

## Op-Schema Registry Annotations

A Universal Engine Descriptor (UED) pattern names ops by opcode and binds their tensors by
edge name (RFC 0020 § 4.3). The op-schema registry supplies those names. It is generated
from annotations on each `NodeAttributes` table by `scripts/gen_op_schema_registry.py`,
which writes two files from one schema walk:

- `flatbuffers_sdk/include/hipdnn_flatbuffers_sdk/data_objects/op_schema_registry_generated.h`,
  which the kernel ingestor compiles.
- `flatbuffers_sdk/op_schema_registry.json`, each op's operand and result edges, which
  `hkp_pack` validates descriptors against.

### Annotating a table

| Annotation | Where | Meaning |
|---|---|---|
| `(matcher_opcode: "matmul")` | Table | The opcode a pattern matches. Required on every `NodeAttributes` table; one opcode per table. |
| `matcher_input_tensor` | Field | The field is an operand (input) tensor uid, or a vector of them. |
| `matcher_output_tensor` | Field | The field is a result (output) tensor uid, or a vector of them. |
| `matcher_name: "a"` | Field | The edge name a pattern binds a flagged scalar field by. Not allowed on a vector. |

```fbs
table MatmulAttributes (matcher_opcode: "matmul") {
    a_tensor_uid: long (cache_uid, matcher_input_tensor, matcher_name: "a");
    b_tensor_uid: long (cache_uid, matcher_input_tensor, matcher_name: "b");
    c_tensor_uid: long (cache_uid, matcher_output_tensor, matcher_name: "c");
}
```

Follow these conventions:

- **Opcode:** lowercase snake case of the op. A forward op has no suffix (`convolution`,
  `sdpa`); a backward op ends in `_bwd` (`sdpa_bwd`, or `convolution_bwd_data` and
  `convolution_bwd_filter` for separate variants); a normalization name is one word
  (`rmsnorm`, `rmsnorm_bwd`). Opcodes must be unique when compared case-insensitively; the
  registry generator enforces it. A table that
  serves several modes, such as `PointwiseAttributes`, still gets one opcode. Its mode stays
  an enum attribute (`operation`), so a pattern matches `pointwise` and its criteria test
  the mode.
- **Edge name:** the field name without the `_tensor_uid` suffix (`x_tensor_uid` becomes
  `x`).
- **Direction:** match the frontend attribute class. A tensor set with `setInput` is an
  input; one set with `setOutput` is an output.
- **Optionality:** derived, not annotated. A field declared `= null` is an optional edge or
  attribute; anything else is required.

A `[long] (cache_uid)` field, such as `CustomOpAttributes.input_tensor_uids`, is an **edge
list**: a variable-length set of tensor references. Give it exactly one direction flag and no
`matcher_name`:

```fbs
    input_tensor_uids: [long] (cache_uid, matcher_input_tensor);
    output_tensor_uids: [long] (cache_uid, matcher_output_tensor);
```

The registry lists it under `operandLists`/`resultLists`, named by the field. The ingestor
counts a result list's uids as tensors the node produces, exactly like a scalar result, so a
pattern can never treat a tensor an edge list produces as a graph input. A pattern cannot
bind an edge list by name: an edge naming one fails to resolve like any undeclared edge.

Every unflagged scalar field becomes a scalar attribute named by the field: integers as
`ValueKind::INT`, `float`/`double` as `FLOAT`, `bool` as `BOOL`, and enum-typed fields as
`ENUM_NAME`, the name of the enum value. The `Node` table's `compute_data_type` is added to
every op. Other vectors, strings, and sub-tables are skipped. A `long` field that is not a
tensor reference, such as `PointwiseAttributes.axis_tensor_uid`, stays unflagged and is an
`INT` attribute.

A new `.fbs` file must redeclare the `matcher_*` annotations it uses, as it does `cache_uid`.

### Build errors

When the registry cannot describe a table faithfully, the generator writes neither file and
stops with an `ERROR:` that names the table, the field, and the broken rule (RFC 0020
Appendix B.3).

### Regenerating

Like `cachekey_generated.h`, the registry does not come from the ordinary `flatc` step.
A normal build regenerates both files: the `generate_hipdnn_op_schema_registry` target
reruns the generator whenever a schema or the generator changes. It runs when
`HIPDNN_GENERATE_SDK_HEADERS` is on (the default) and CMake finds Python 3.

To regenerate both files by hand, run the generator from the repository root:

```shell
python3 projects/hipdnn/scripts/gen_op_schema_registry.py
```

This form needs `flatc` on `PATH`, at the exact version pinned in
`projects/hipdnn/cmake/default_flatc_version.txt`. The generator stops with an `ERROR:` naming
the required version if `flatc` is missing or a different version. A hipDNN build that fetches
FlatBuffers places a pinned `flatc` in its `bin` directory, so you can pass that binary
instead:

```shell
python3 projects/hipdnn/scripts/gen_op_schema_registry.py --flatc <build>/bin/flatc
```

The `op-schema-registry-hipdnn` pre-commit hook runs the first form on any change under
`flatbuffers_sdk/schemas/` or to the generator, so it also needs the pinned `flatc` on
`PATH`. The generator's own tests are
`scripts/test_gen_op_schema_registry.py`; `flatbuffers_sdk/tests/TestOpSchemaRegistry.cpp`
checks that the committed header covers every `NodeAttributes` member and reads real
nodes.

---

## File Map (PR Diff Template)

The complete surface area for a single op, using **Matmul** as the canonical example. Use as the diff template when reviewing your own PR.

| Layer | File |
|---|---|
| FBS schema | `flatbuffers_sdk/schemas/matmul_attributes.fbs` |
| FBS union entry | `flatbuffers_sdk/schemas/graph.fbs` (`NodeAttributes` union) |
| FBS CMake list | `flatbuffers_sdk/CMakeLists.txt` (`_hipdnn_flatbuffers_sdk_schemas` variable) |
| Cache-key annotation | `flatbuffers_sdk/schemas/matmul_attributes.fbs` (`(cache_uid)` on tensor-uid fields — see [Cache-Key Annotations](#cache-key-annotations)) |
| Op-schema registry annotation | `flatbuffers_sdk/schemas/matmul_attributes.fbs` (`matcher_opcode` on the table, direction flag and `matcher_name` on tensor-uid fields — see [Op-Schema Registry Annotations](#op-schema-registry-annotations)) |
| Generated schema headers | `flatbuffers_sdk/include/hipdnn_flatbuffers_sdk/data_objects/{cachekey,node_operands}_generated.h` (regenerated, committed — see [Operand Features](#operand-features)) |
| Backend descriptor type enum | `backend/include/HipdnnBackendDescriptorType.h` |
| Backend attribute name enum | `backend/include/HipdnnBackendAttributeName.h` |
| Backend attribute type enum | `backend/include/HipdnnBackendAttributeType.h` |
| Backend operation type enum | `backend/include/HipdnnOperationType.h` |
| Backend descriptor class | `backend/src/descriptors/MatmulOperationDescriptor.{hpp,cpp}` |
| Backend descriptor factory | `backend/src/descriptors/DescriptorFactory.cpp` |
| Backend node factory (lifting) | `backend/src/descriptors/NodeFactory.{hpp,cpp}` |
| Backend enum string utils | `backend/src/BackendEnumStringUtils.hpp` (header-only) |
| Backend type conversion | `backend/src/descriptors/DataTypeConversion.{hpp,cpp}` |
| Backend attribute set/get helpers | `backend/src/descriptors/DescriptorAttributeUtils.{hpp,cpp}` |
| Backend CMake | `backend/src/CMakeLists.txt` |
| Frontend Types (enum + converters) | `frontend/include/hipdnn_frontend/Types.hpp` |
| Frontend attributes class | `frontend/include/hipdnn_frontend/attributes/MatmulAttributes.hpp` |
| Frontend packer (lowering) | `frontend/include/hipdnn_frontend/detail/MatmulPacker.hpp` |
| Frontend unpacker (lifting) | `frontend/include/hipdnn_frontend/detail/MatmulUnpacker.hpp` |
| Frontend operation unpacker switch | `frontend/include/hipdnn_frontend/detail/OperationUnpacker.hpp` |
| Frontend node type enum | `frontend/include/hipdnn_frontend/node/NodeType.hpp` |
| Frontend node class | `frontend/include/hipdnn_frontend/node/MatmulNode.hpp` |
| Frontend Graph API | `frontend/include/hipdnn_frontend/Graph.hpp` (`Graph::matmul(...)`) |
| JSON utility | `flatbuffers_sdk/include/hipdnn_flatbuffers_sdk/utilities/json/MatmulAttributes.hpp` |
| Work model (FLOPs) | `plugin_sdk/include/hipdnn_plugin_sdk/heuristics/EngineFeatures.hpp` (`nodeFlops` overload + `logicalFlops` case, or a `NO_COUNTING_CONVENTION` entry — see [Work Model (FLOPs)](#work-model-flops)) |
| Operation family (UED `operations` opcode) | `plugin_sdk/include/hipdnn_plugin_sdk/ingestor/OperationFamily.hpp` (`OPERATION_FAMILIES` row), `plugin_sdk/schemas/universal_engine_descriptor.schema.json` (`properties.operations.items.enum`), `tools/IngestorGenerator/codegen/models.py` (`OPERATIONS`), `dnn-providers/hip-kernel-provider/descriptor-packaging/python/hkp_pack/descriptors.py` at the repository root (`_OPERATIONS`) |
| Python bindings (optional) | `python/frontend_bindings/src/graph_bindings.cpp`, `python/frontend_bindings/src/attributes_bindings.cpp`; cuDNN keyword overload in `python/frontend_bindings/src/graph_kwargs_bindings.cpp`; named pointwise methods in `python/frontend_bindings/src/pointwise_bindings.cpp` |
| Backend descriptor unit test | `backend/tests/descriptors/TestMatmulOperationDescriptor.cpp` |
| Backend fromNode test | `backend/tests/descriptors/TestMatmulOperationFromNode.cpp` |
| Backend graph descriptor test | `backend/tests/descriptors/TestGraphDescriptorMatmul.cpp` |
| Backend enum string test | `backend/tests/TestBackendEnumStringUtils.cpp` |
| Work model test | `plugin_sdk/tests/heuristics/TestEngineFeatures.cpp` (entry in `EveryNodeTypeHasDeclaredWorkOrNoCountingConvention`) |
| Frontend attributes test | `frontend/tests/TestMatmulAttributes.cpp` |
| Frontend node test | `frontend/tests/TestMatmulNode.cpp` |
| Integration lowering test | `tests/frontend/IntegrationMatmulDescriptorLowering.cpp` |
| Integration lifting test | `tests/frontend/IntegrationMatmulDescriptorLifting.cpp` |
| Test SDK constants | `test_sdk/include/hipdnn_test_sdk/constants/MatmulConstants.hpp` |
| YAML config | `tools/DescriptorGenerator/configs/matmul.yaml` |

---

## Layer-by-Layer Reference

For when an agent step fails or you need to do a layer by hand. Subsections are ordered by compile dependency.

### Backend Layer

| File | Purpose |
|---|---|
| `backend/include/HipdnnBackendDescriptorType.h` | Descriptor type enum entry. Pick the next free value. |
| `backend/include/HipdnnBackendAttributeName.h` | Attribute name range. Pick the next free 100-block. |
| `backend/include/HipdnnBackendAttributeType.h` | Type tag entry — required for new mode enums. |
| `backend/include/HipdnnOperationType.h` | Operation type enum entry — required for lifting. |
| `backend/include/Hipdnn<Op>Mode.h` | New C-API mode enum header (only if the op introduces a new mode enum). |
| `backend/include/hipdnn_backend.h` | `#include` for the new mode enum header. |
| `backend/src/descriptors/<Op>OperationDescriptor.{hpp,cpp}` | The descriptor class itself. |
| `backend/src/descriptors/DescriptorFactory.cpp` | Forward factory (lowering). |
| `backend/src/descriptors/NodeFactory.{hpp,cpp}` | Lifting factory. |
| `backend/src/BackendEnumStringUtils.hpp` | Enum-to-string utilities (header-only — there is no `.cpp`). |
| `backend/src/descriptors/DataTypeConversion.{hpp,cpp}` | `toSdk` / `fromSdk` converters for new mode enums. |
| `backend/src/descriptors/DescriptorAttributeUtils.{hpp,cpp}` | `set` / `get` helpers for new mode enums. |
| `backend/src/CMakeLists.txt`, `backend/tests/CMakeLists.txt` | Build glue. |

### Frontend Layer (Compile-Order)

| File | Purpose |
|---|---|
| `frontend/include/hipdnn_frontend/Types.hpp` | Frontend enum class + `toBackend<Op>Mode` + `fromHipdnn<Op>Mode` converters. **Must exist before the packer/unpacker compile.** |
| `frontend/include/hipdnn_frontend/attributes/<Op>Attributes.hpp` | Attribute class. |
| `frontend/include/hipdnn_frontend/detail/<Op>Packer.hpp` | Lowering serializer (frontend → backend). |
| `frontend/include/hipdnn_frontend/detail/<Op>Unpacker.hpp` | Lifting deserializer (backend → frontend). |
| `frontend/include/hipdnn_frontend/detail/OperationUnpacker.hpp` | Switch entry calling the unpacker. |
| `frontend/include/hipdnn_frontend/node/NodeType.hpp` | Node type enum entry. |
| `frontend/include/hipdnn_frontend/node/<Op>Node.hpp` | Node class. |
| `frontend/include/hipdnn_frontend/Graph.hpp` | `Graph::<op>(...)` API method + include. |
| `frontend/CMakeLists.txt`, `frontend/tests/CMakeLists.txt` | Build glue. |

### JSON Utilities and Python Bindings

See [Review Implementation](#review-implementation), especially the optional sample and Python binding follow-ups.

---

## Testing Requirements

Each layer has a required test. Every checkbox in the [PR Checklist](#pr-checklist) maps to a row here.

| Layer | Required test | Source | Matmul reference |
|---|---|---|---|
| Backend descriptor unit | construction, finalize, get/setAttribute | generator | `backend/tests/descriptors/TestMatmulOperationDescriptor.cpp` |
| `fromNode` | FlatBuffer → backend descriptor lifting | generator | `backend/tests/descriptors/TestMatmulOperationFromNode.cpp` |
| Backend graph descriptor | full graph including the node, descriptor mode | generator | `backend/tests/descriptors/TestGraphDescriptorMatmul.cpp` |
| Frontend attribute | getters/setters/validation | generator | `frontend/tests/TestMatmulAttributes.cpp` |
| Frontend node | construction, `pre_validate_node` | generator | `frontend/tests/TestMatmulNode.cpp` |
| Frontend graph | end-to-end frontend graph | generator | `frontend/tests/TestGraph.cpp` (generator emits a per-op `frontend/tests/TestGraph<Op>.cpp` for new ops) |
| Lowering integration | frontend node → backend descriptor round-trip | generator | `tests/frontend/IntegrationMatmulDescriptorLowering.cpp` |
| Lifting integration | backend descriptor → frontend node round-trip; tensor sharing; auto-assigned UIDs; per-scalar preservation | generator | `tests/frontend/IntegrationMatmulDescriptorLifting.cpp` |
| Constants header | shared per-op test constants | generator | `test_sdk/include/hipdnn_test_sdk/constants/MatmulConstants.hpp` |
| Backend enum string | one `EXPECT_STREQ` per new attribute and descriptor type | hand-add | `backend/tests/TestBackendEnumStringUtils.cpp` |
| Work model | the op's declared FLOPs on a representative one-node graph, or its `NO_COUNTING_CONVENTION` entry instead; `EveryNodeTypeHasDeclaredWorkOrNoCountingConvention` fails for a member with neither | generator stub (`fragments/work_model_test_case.txt`), hand-complete | `plugin_sdk/tests/heuristics/TestEngineFeatures.cpp` (`matmulBroadcastGraph`, 840 FLOPs) |
| Operand features (if any operand is `work_data_dependent`) | the operand, present, sets `graph.nodes[i].data_dependent` while the node still counts its declared work; every type's operand publication is covered by `EveryNodeTypePublishesItsOperands` | hand-add | `plugin_sdk/tests/heuristics/TestEngineFeatures.cpp` (`MoeRoutingCountsTheDeclaredRows`) |
| Sample (optional but expected) | end-user-style usage | hand-author | `samples/<op>/` |

> [!IMPORTANT]
> Reuse the shared helpers from [`test_sdk/include/hipdnn_test_sdk/utilities/`](../test_sdk/include/hipdnn_test_sdk/utilities/): `IntegrationTestFixture`, `LoweringTestHelpers`, `LiftingTestHelpers`. Do not roll your own fixtures.

> [!IMPORTANT]
> Run the AddressSanitizer build before submitting:
> ```bash
> cmake -DBUILD_ADDRESS_SANITIZER=ON ..
> ninja check
> ```
> See [Building.md](./Building.md) for the full toolchain invocation.

> [!IMPORTANT]
> Test coverage must remain ≥80% per [`CONTRIBUTING.md`](../CONTRIBUTING.md).

---

## Troubleshooting

| Symptom | Likely cause and fix |
|---|---|
| Linker error: missing `fromHipdnn<Op>Mode` | The mode enum was added to the backend but not to `Types.hpp`. Insert the converter from `mode_frontend_plumbing_<field>.txt`. |
| Backend reports "unknown attribute name" | `_EXT` suffix mismatch between `HipdnnBackendAttributeName.h` and the YAML. Verify both sides use the same suffix. |
| Compile error about a duplicate enum value | Enum value collision (someone landed on the same value while you were rebasing). Re-pick the next free value and re-run insertion. |
| Generator output not built | The CMake fragment was not inserted. Confirm the snippets from `fragments/cmake_entries.txt` and `fragments/frontend_cmake_entries.txt` were applied to the right `CMakeLists.txt`. |
| Lifting test fails on tensor sharing | The unpacker does not use `unpackAndRegisterTensor` with the shared `tensorMap`. Check the unpacker against `MatmulUnpacker.hpp`. |
| Unpacker references a converter that exists in backend headers but not in frontend `Types.hpp` | The mode-frontend-plumbing fragment was not fully applied. Insert the inverse converter from the fragment. |
| Segfaults during graph execution plan build | Plugins require PIC/PIE. Set `set(CMAKE_POSITION_INDEPENDENT_CODE ON)` in your consumer CMake. See [HowTo.md troubleshooting](./HowTo.md#troubleshooting). |

---

## Reference Links

- [Descriptor Code Generator README](../tools/DescriptorGenerator/README.md) — needed only if you want to inspect the generator's YAML format or run it directly
- [`CONTRIBUTING.md`](../CONTRIBUTING.md)
- [Design Guide](./Design.md)
- [cuDNN Porting Guide](./PortingGuide.md)
- [Operation Support Matrix](./OperationSupport.md)
- [Building Guide](./Building.md)
- [Testing Guide](./TESTING.md)
- [HowTo Guide](./HowTo.md)
