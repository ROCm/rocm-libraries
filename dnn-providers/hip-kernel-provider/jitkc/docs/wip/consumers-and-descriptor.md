> **Interim document — work in progress.** This describes current plans and open questions. It will be revised or replaced as decisions are made.

# Consumers and the descriptor

jitkc's first consumer is hipDNN. The design also serves libraries that call the C API directly, such as a
tensor-contraction library like hipTensor, and Python; both are future work in the [plan](plan.md). This page
sets out what each entry point provides, where the C API's scope ends, how each consumer builds on it, and the
options for the next descriptor format. The decided parts are in the [design](../design.md#8-entry-points-each-with-a-clear-scope);
this page adds the detail and the open parts.

## Entry points

Each entry point has a contract: what it provides, who it is for, what it leaves to others, and what it is
built on. Items marked *planned* do not exist yet; see [status](status.md).

### Command line: `jitkc`

- **Provides:** compiling to files (code object and metadata, optionally the intermediate forms);
  checking knobs; enumerating variants; printing a kernel's schema; prebuilt catalogs with dependency
  files; and emitters for consumer files, today hipDNN's descriptor files.
- **Designed for:** build systems, kernel authors inspecting output, and CI checks.
- **Does not include:** launching, selection, plans or caching policy.
- **Built on:** the C API; every compile runs in `jitkc-worker`, so it produces the same bytes as the C API.

### C API: `jitkc.h`

- **Provides:** everything about one kernel: loading its description, checking knobs and applicability,
  compiling with a fusion request in a supervised worker, an in-process artifact cache, serializing and
  loading artifacts, packing arguments, evaluating launch geometry, launching one kernel on the caller's
  stream, and diagnostics. *Planned:* enumerating variants, a fusion admission check, interface metadata,
  and workspace size and preconditions.
- **Designed for:** libraries with their own API and selection, embedders, and the hipDNN and Python
  layers.
- **Does not include:** selection, ranking or tuning; persistent caches; graph matching or partitioning;
  fallback between kernels; workspace allocation; sequences of kernels.
- **Built on:** the compile worker. The library itself links no LLVM.

### hipDNN

- **Provides:** the graph API, fusion discovery and partitioning, the engine and plugin model,
  heuristics and autotuning, plans and their serialization, fallback across engines, and jitkc
  engines alongside other providers, compiled on demand or prebuilt.
- **Designed for:** frameworks and applications that describe work as graphs and want selection, fusion
  and caching handled for them.
- **Does not include:** operations hipDNN has no node for, such as KV-cache writes, rotary embedding,
  sampling, or general tensor contractions and permutations.
- **Built on:** the C API for on-demand compiles, and `jitkc` emitters for prebuilt descriptor files.

### Python (planned)

- **Provides:** kernels as Python callables on framework tensors, generated framework operators, fusion
  from traced regions or user-written epilogues, and a fast edit-compile-check loop for kernel authors.
- **Designed for:** kernel authors, PyTorch and serving-framework users, and operations hipDNN does not
  model.
- **Does not include:** graph-level selection, multi-engine fallback or trained heuristics (use hipDNN);
  production packaging for C++ libraries (use `jitkc`).
- **Built on:** the C API, through bindings. Python is never in the compile path. Today, the developer
  tool `tools/jitkc-tools run` uses the C API from Python for testing; a supported Python package does not yet
  exist.

### Capabilities at a glance

| Capability | `jitkc` | C API | hipDNN | Python |
|---|---|---|---|---|
| Compile on demand | — | yes | yes, through the C API | planned, through the C API |
| Compile to files ahead of time | **yes** | caller writes the files | through `jitkc` at build time | through `jitkc` |
| Check knobs, enumerate variants | yes | check: yes; enumerate: planned | knob lists in its descriptor files | planned |
| Problem applicability | — | yes (three-state result planned) | yes, in its own expression form | planned |
| Fusion admission check | at compile time | planned | yes | planned |
| Fusion discovery and partitioning | — | — | **yes** | planned, from traced regions |
| Launch one kernel | — | yes (`jitkcLaunch`), plus argument packing and geometry for the caller's own launch | yes, its own launcher | planned |
| Workspace size | — | planned | yes | planned |
| Workspace allocation | — | — (caller) | **yes** | the framework allocator |
| In-process artifact cache | — | **yes** | through the C API | through the C API |
| Persistent artifact cache | tool option | — (serialize and load only) | **its own** | its own |
| Selection, heuristics, tuning | — | — | **yes** | its own tuning cache |
| Sequences of kernels | — | — | engine recipes | its own code |

## The C API's scope

**Guiding rule:** jitkc owns everything about one kernel: describing it, checking it, compiling it with
a requested fusion, loading it and launching it. Consumers own choosing among kernels and composing them,
and every resource that lives beyond one launch: memory, streams, persistent caches, and selection policy.

**Test for a borderline ability:** does the answer depend only on one descriptor, its knobs, a fusion
request, a target and runtime arguments? If so, it belongs in the C API. If it needs other kernels, a
graph, history or measurements, it belongs to the consumer.

| Ability | In the C API? |
|---|---|
| Compile; check knobs and constraints | Yes |
| Enumerate the variant space | Yes (planned; `jitkc` only today) |
| A kernel's catalog and static preference order | Yes, as data a consumer may ignore |
| Problem applicability, failing closed | Yes |
| Fusion request validation and admission | Yes (planned) |
| Fusion request construction | A small builder helper only; what to fuse is the consumer's decision ([open](open-decisions.md#fusion-details)) |
| Graph matching, fusion discovery, partitioning | No |
| Serialize and load artifacts | Yes |
| Pack arguments; evaluate grid, workgroup and LDS | Yes |
| Launch one kernel on the caller's stream | Yes |
| In-process artifact cache | Yes |
| Persistent artifact or plan cache | No: the consumer's, keyed by the content key |
| Compile worker, deadline, memory limit | Yes |
| Ranking, selection, tuning, benchmarking | No |
| Workspace size and preconditions | Yes (planned) |
| Workspace allocation | No |
| Sequences of kernels | No: the consumer chains single-kernel launches |
| Structured diagnostics, log callback | Yes (structured records planned) |
| hipDNN descriptor files | No: `jitkc` emits them |

### Sequences of kernels

Some operations need several kernels: a decode kernel and its merge pass, a backward kernel and its
reduction, a Winograd filter transform before the main kernel. The C API has no concept of a sequence.

- Each descriptor and kernel source defines one kernel.
- Each kernel reports its own workspace size and preconditions (planned), for example that an output
  must be zeroed before split-K atomics. The consumer meets them, for example with a memset.
- Keeping knobs consistent between kernels in a chain (for example, the number of splits a decode kernel
  produces and its merge kernel consumes) and laying out shared workspace are recipe concerns. hipDNN
  expresses them in its engine definitions; other consumers in their own code.

## How each consumer builds on the C API

```text
            jitkc: one kernel                          |  consumer: many kernels, resources, policy
 describe  check  enumerate  applicability  fusion check    |  select  rank  tune  plan cache  partition
 compile  load/save  in-process cache  pack  geometry       |  allocate workspace  streams  fallback
 launch one kernel  workspace size  preconditions           |  chain kernels  persistent caches  graphs
 ---------------------------------------------------------- + ------------------------------------------
 hipDNN          : left side through the C API, plus jitkc   |  all of the right side
 tensor library  : left side through the C API              |  right side, which it already has
 Python          : left side through bindings               |  a thin right side: tuning cache, tracing
```

- **hipDNN** uses the C API for on-demand compiles and `jitkc` for prebuilt descriptor files. Its engine
  selection, plans, heuristics and caches stay its own.
- **A tensor library that calls the C API** keeps its own selection, plan cache, autotuning and workspace
  handling. It maps its tensor descriptions (modes, extents, strides) onto a kernel's interface and
  chooses knob vectors. jitkc replaces the kernel source, not those systems. It builds fusion
  requests directly from its operation description, for example `α·acc + β·opC(C)` for a contraction,
  without constructing any graph. Compiles happen at its plan creation, and a failed compile is a failed
  candidate. What it needs beyond today's C API:
  - free strides: tensor shapes and strides in the descriptor's interface, so any mode can be the contiguous one;
  - each kernel's workspace size and preconditions, for split-K partials and multi-kernel contractions;
  - variant enumeration, three-state applicability and a fusion admission check, all without compiling;
  - the [β = 0 rule](open-decisions.md#fusion-details), so that C is not read when β is 0.
- **Python** adds ergonomics over the same API: framework operators generated from the descriptor,
  fusion from traced regions, and a tuning cache. Anything Python needs from jitkc must be
  expressible in the C API.

## Fusion layering

| Layer | Core (jitkc) | hipDNN | Tensor library | Python |
|---|---|---|---|---|
| Hook model | All of it: hooks declared in the descriptor and called in code, one emitter, zero-safety, compute precision | — | — | — |
| Hook capabilities (planned) | Per hook: allowed operations, maximum size, operand forms, data types, side outputs and reductions allowed | translated into its own form | read through the C API | read through the bindings |
| Request format | A neutral graph format, canonicalized for the key ([open](open-decisions.md#fusion-request-v1)) | built from a partitioned graph region | built from α, β and operators | built from a traced region |
| Admission | A check against the hook's capabilities, with no compile (planned) | per candidate during matching | when creating a plan | when fusing |
| Discovery and partitioning | None | grows the largest pointwise region around a core operation | none: the API call states the fusion | pattern matching on traced graphs |

## Descriptor v1 options

The current format (`jitkc.descriptor/v0`) has a consumer-neutral compiler core and C API. Three pieces of
option (b) below are in it already: tensor views on pointer parameters (`tensor`: dims and strides), derived values
(`let`), and the operation the kernel computes with its parameters bound to the operation's roles (`op`, against
the operation library in `ops/`), all evaluated through the C API (`jitkcKernelResolveJson`,
`jitkcKernelBindJson`). The loader rejects unknown keys. The coupling to hipDNN lies elsewhere:

- some kernel facts live in the `hipdnn` section, such as which variants ship prebuilt and which kernels
  run together;
- `jitkc` reads per-architecture catalogs only when emitting hipDNN files, and does not yet read `tensor` or `op`;
- workspace and scope (supported layouts, ranks and data types beyond what `tensor` and `op` state) are written as
  prose and restated in consumer code.

**The options** (this decision is [open](open-decisions.md#descriptor-v1)):

- **(a) Today's format,** with a `hipdnn` section. No migration, but the gaps above remain.
- **(b) A neutral core with namespaced consumer sections.** The core gains tensor shapes on parameters,
  workspace and preconditions, the catalog and its preference order, derived values (`let`), inheritance
  (`extends`) and hook capabilities. Consumer content moves under `consumers.hipdnn`,
  `consumers.torch` and so on, each validated by its emitter. Tensor shapes, `let` and the operation binding
  are adopted (above); the `consumers.*` restructure, workspace, the catalog's preference order, `extends` and
  hook capabilities are not.
- **(c) As (b), in one `.jitkc` file,** with the descriptor as a strict-JSON front-matter block. One file is
  easier to read and write, but every tool must either read `.jitkc` or a generated `.jitkcd.json`.
- **(d) Couple tightly to hipDNN,** with other consumers going through hipDNN's graph API. This leaves
  operations hipDNN does not model, such as general contractions, KV-cache writes and sampling,
  unreachable.

| Criterion | (a) | (b) | (c) | (d) |
|---|---|---|---|---|
| Tensor libraries | poor: no shapes, workspace or catalogs | **good** | good | poor: depends on hipDNN nodes that do not exist |
| Python | partial | **good** | good | weak |
| hipDNN effort | lowest today, but with known gaps | low: its emitter grows | low | lowest |
| Single source of truth | no: shapes and scope are restated | **yes** | yes, with code and descriptor together | for hipDNN only |
| Migration | none | a mechanical converter | (b) plus a fence parser and extraction tool | low for jitkc, high for others |

**Recommendation:** adopt (b) now. Keep (c) as a possible later authoring form, only if the front matter is
strict JSON between fixed fences, tools read only the extracted `.jitkcd.json`, and extraction reproduces it
byte for byte under a CI check.

A sketch of the rest of (b) for an RMSNorm kernel (`tensor` and `let` are valid today, in the v0 form: on
`params`, with `op` naming the operation):

```json
{"schema": "jitkc.descriptor/v1", "name": "rmsnorm", "kernel": "rmsnorm.jitkc",
 "let": {"tile": "block * vec"},
 "interface": [
   {"name": "x", "type": "ptr<${dtype},global>", "readonly": true, "align": 16,
    "tensor": {"dims": ["rows", "cols"], "strides": ["cols", 1]}},
   {"name": "y", "type": "ptr<${dtype},global>", "writeonly": true, "align": 16,
    "tensor": {"dims": ["rows", "cols"], "strides": ["cols", 1]}},
   {"name": "rows", "type": "i32", "facts": ["rows >= 1"]},
   {"name": "cols", "type": "i32", "facts": ["cols >= 1"]}],
 "knobs": ["..."],
 "applicability": ["cols % vec == 0"],
 "launch": {"workgroup": ["block"], "grid": ["rows"], "workspace": "0"},
 "fusion": {"epilogues": [{"name": "y", "param": "y", "coords": ["row", "col"],
                           "slots": {"ops": "pointwise", "max_nodes": 8}}]},
 "catalog": {"file": "rmsnorm.catalog.json", "preference": ["vec desc", "block asc"]},
 "consumers": {"hipdnn": {"engine": "jitkc:<engine>", "match": {"pattern": "RmsNorm"}}}}
```

As a whole, this is a proposal, not a valid input today.
