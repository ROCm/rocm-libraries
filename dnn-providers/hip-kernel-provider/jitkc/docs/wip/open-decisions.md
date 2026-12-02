> **Interim document — work in progress.** This describes current plans and open questions. It will be revised or replaced as decisions are made.

# Open decisions

Each entry gives the question, the options, and the current recommendation. A recommendation is a
proposal, not a decision. When a decision is made, it moves to the [design](../design.md) and leaves
this page.

## Descriptor v1

The current descriptor format is `jitkc.descriptor/v0`. It has adopted three pieces of the recommended
option (b): tensor views on pointer parameters, `let`, and the operation binding (`op`, against the operation
library in `ops/`); the loader rejects unknown keys. The gaps left: there is no workspace field, there is no
inheritance, and some kernel facts are kept in the hipDNN section where other consumers cannot use them.
[Consumers and the descriptor](consumers-and-descriptor.md#descriptor-v1-options) has the full comparison.

| Question | Options | Recommendation |
|---|---|---|
| Overall shape | (a) today's format; (b) a consumer-neutral core plus a namespaced section per consumer; (c) like (b), but in one `.jitkc` file with the descriptor as a front-matter block; (d) couple tightly to hipDNN and have other consumers go through hipDNN | **(b) now.** Consider (c) later as an authoring convenience, only if tools keep reading the plain JSON form (see below). Reject (d): it leaves libraries that call the C API directly and Python without a path for operations hipDNN does not model. |
| Consumer sections | Keep a top-level `hipdnn` section, or move consumer content under `consumers.<name>` | `consumers.<name>`, validated by that consumer's emitter. The core ignores the content, but checks that every name it references exists. |
| Single-file `.jitkc` | Two files (descriptor and source), or one file with the descriptor as front matter | Allow it later, behind three conditions: the front matter is strict JSON between fixed fences; tools read only the extracted `.jitkcd.json`; and extraction reproduces that file byte for byte, checked in CI. |
| Derived values and inheritance | Declarative `let` (named expressions) and `extends` (merge with explicit operators) in the core, or keep generator scripts that write large descriptors | `let` is adopted: launch, applicability, constraints, facts and tensors read it, artifacts carry it, and `jitkc_kernel_resolve_json` evaluates it. `extends` is open: declarative in the core, with consumers receiving resolved descriptors. Emitters for formats without `let` inline the expressions. |
| Tensor shapes | Shapes and strides on pointer parameters, or keep them in prose | Adopted: `tensor` on pointer parameters, with dims and strides as expressions in the bound operation's logical axis order (strides may name stride parameters). Data type and alignment stay in the parameter's type and `align`. |
| What the kernel computes | Per-kernel run specs (shapes, references, problems in a script beside each kernel), or the descriptor naming an operation defined once | Adopted: `op` names an operation of the library (`ops/`) and binds the kernel's parameters, struct fields and knobs to its roles (`require` for role conditions no bound name expresses). The library holds each operation's roles, references, tolerance classes and smoke problems; a run file defines only an operation the library does not have. |

## Fusion request v1

Today's request (`jitkc.fusion/v0`) applies one linear chain of operations per hook. The next version
must express graphs. See [fusion design](fusion-design.md).

| Question | Options | Recommendation |
|---|---|---|
| Container | hipDNN's normalized subgraph as the request, or a neutral graph format owned by jitkc | **A neutral graph** (`jitkc.fusion/v1`) whose operations have cuDNN and hipDNN semantics. hipDNN's subgraph becomes one producer; a tensor library's α/β/operator description and a Python trace are others. This keeps any consumer's graph schema out of the core and out of the content key. |
| Operation spelling | hipDNN's enumeration names (`RELU_FWD`) or jitkc's own lower-case names | hipDNN's names: no cost for hipDNN, harmless for others, one translation table fewer. |
| Canonical form | How equivalent graphs get one key | Topological order, sorted operands of commutative operations, and names replaced by positions. |

## Recipe kernels

Should a fused kernel be able to change its structure, or be assembled entirely from standard-library
blocks according to a graph? See [fusion design](fusion-design.md#runtime-generated-and-recipe-kernels).

- **Options:**
  1. hooks only: fused pointwise graphs, side outputs and terminal reductions through declared hooks;
  2. hooks, plus kernels that read the fusion request and adapt their structure within one kernel
     identity;
  3. all of the above, plus recipe kernels: kernels assembled from blocks according to a graph
     specification, with identity and knobs derived from the recipe.
- **Recommendation:** 1 and 2 first, then 3 as a later step. Open sub-questions:
  - whether a recipe's identity, applicability and tuning are derived from its blocks or each recipe is
    registered as its own kernel family;
  - how to give recipe kernels a correctness story and reproducer bundles.

## Low-precision formats

How fp8 (OCP and FNUZ), fp6, fp4, MX scaling (E8M0) and int4 enter the type system and the standard
library. The proposal, with measured hardware behaviour and its own list of decisions, is in the
[low-precision design](low-precision-design.md).

## Tuning-record format

jitkc does not tune. hipDNN has its own heuristics pipeline; other consumers need something to
select with.

- **Options:** hipDNN's heuristics pipeline only; or a neutral tuning-record format plus a static
  preference order in each kernel's catalog, which every consumer can use and hipDNN's pipeline can import.
- **Recommendation:** a neutral record (`jitkc.tune/v1`) and a preference order in the catalog. hipDNN
  keeps its pipeline and imports the same records; a library with its own selector uses enumeration,
  applicability and the preference order.

## Fusion-request builder

- **Options:** consumers write the request as JSON; or the C API offers a small builder (add nodes and
  inputs, canonicalize) that produces it.
- **Recommendation:** a small builder and canonicalizer in the C API. It saves every C consumer from
  writing JSON by hand. What to fuse stays the consumer's decision.

## The β = 0 rule

BLAS-style APIs compute `α·acc + β·C`, and require that C is not read at all when β is 0, so that NaN or
infinity in C cannot leak into the result.

- **Options:** leave it to consumers (they compile a separate request without the C term); or a core rule
  in the fusion request: a scalar input marked `zero_skips` makes the branch that multiplies by it read
  nothing when the runtime value is 0.
- **Recommendation:** a core rule. Tensor libraries need it, and any producer can use it for a scaled
  residual input without compiling a second variant.

## Kernel directory convention

Nothing in the compiler, the standard library, the tests or the tools depends on how kernels are laid
out. This is the convention the native kernel tree (`kernels/`) follows, and a suggestion for anyone else:

```text
kernels/
  conv/                  family: NOTES.md, tests/, tools/; later the reference binding, tier problem sets, edge-case generators
    implicit_gemm/       algorithm: one directory per kernel, or per kernel group sharing code
    direct/
    depthwise/
    grouped/
    zring/
  attention/             fwd/, bwd/, decode/ ...
  gemm/                  wmma/, mfma/, std/
  norm/                  rmsnorm/, layernorm/ ...
  pointwise/
  reduce/                softmax/, reduction/ ...
```

Open: whether a family also gets `fwd/`, `bwd/` levels as its kernels grow, and where the shared references and
problem sets of a family live inside it.

- **Targets are data, not directories.** The descriptor says which targets a kernel supports. Where code
  really differs by hardware, the split is by instruction family (`wmma`, `mfma`), as a kernel or knob
  inside the algorithm directory, never a per-GPU tree near the top. Someone working on convolution sees
  every convolution kernel in one place.
- **Origin is metadata, not a directory.** A kernel ported from another project records that in its
  descriptor or README, so it can still be found and compared, but it lives with its family. The temporary
  `ported/` tree is the one exception: ports that still prove parity with their original stay grouped by origin
  there until each moves to its family or is removed.
- **Shared code goes to the standard library or stays inside one family.** No cross-family `lib/`
  directories.
- **Knowledge lives with the family.** Each operation family keeps one `NOTES.md` covering every
  algorithm in it, for example all convolution learnings and optimization knowledge, whether about
  Winograd, implicit GEMM or depthwise kernels. Keeping the full set of algorithmic approaches in one place
  lets a technique found in one algorithm inform the others. Each finding states its scope, and is
  promoted out of the family only when it turns out to apply more widely. The knowledge base keeps what applies to every kernel: the
  language, the standard library, hardware facts and general practices.

**Shared references (decided: a copy).** Families that hipDNN covers start from copies of hipDNN's CPU
references (test SDK) and GPU references (integration tests). jitkc takes no dependency on hipDNN,
not even for tests: hipDNN builds on jitkc, and a dependency the other way would reverse that order.

- Each copy records the hipDNN commit it came from, so it can be compared with the original and updated
  deliberately.
- Families hipDNN does not cover keep their own reference in the family directory.
- Later, the references could move to a shared library that both projects use. Until then, a copy keeps
  the dependencies simple.

## Remaining items

| Question | Recommendation |
|---|---|
| Long-term kernel language: keep embedded Lua, or move to another language | Keep Lua through the first release and decide on evidence. The descriptor, artifact and API contracts do not depend on it. |
| How applicability is published to hipDNN | Translate the descriptor's expressions into hipDNN's expression form when generating hipDNN files, so hipDNN keeps one evaluator. |
| Kernel classes in the first release | Convolution on its full target set, GEMM, attention, normalization and pointwise graphs. Low-precision, mixture-of-experts and LLM-serving classes follow in the second. |
| Target sets for families other than convolution | Set per family by demand. LLM serving and mixture of experts start with gfx942, gfx950, gfx120x and gfx1250. |
| Who chooses knob values for a problem | **Decided:** the consumer. hipDNN selects the instance with its heuristic models and the engine when several apply. A standalone selection library on top of jitkc is possible later if a consumer outside hipDNN needs one; it would not be part of jitkc. |
| Who partitions a graph into fusion regions | hipDNN (and each consumer), using the hook capabilities each kernel publishes. jitkc compiles what it is given. |
| How serving frameworks reach kernels | Both routes: hipDNN graphs where hipDNN has the operation, and the C API or Python bindings for operations it does not model, such as KV-cache writes, rotary embedding and sampling. |
| Prebuilt bundle format | A neutral, content-keyed bundle (code objects, metadata and an index) produced by `jitkc`. hipDNN's packaging and Python wheels both consume it. |
| Selection in a library that calls the C API | The library keeps its own selector. jitkc supplies enumeration, applicability and the catalog's preference order. |
| Tuning with fusion | Whether to add the fusion's size or shape as a heuristic feature, or tune again for common fusion patterns. No recommendation yet. |
| Prebuilt fused kernels | A fixed set of common patterns per engine, or on-demand only. No recommendation yet. |
| Comment-insensitive content key | Hash a module's tokens without comments, so documentation edits in the standard library do not invalidate prebuilt artifacts. Recommended. |
| Knob rules | The open points in [kernel development best practices](../kernel-best-practices.md#open-questions). |

## Recently decided

These are settled and recorded in the [design](../design.md):

- The compiler and the kernels are separate ([§3](../design.md#3-separate-parts-and-kernels-outside-them)).
  jitkc is the compiler, the standard library and the knowledge base, with their tools, tests and examples,
  and an installable CMake package (`find_package(jitkc)`). Kernels live in kernel trees built against that
  package: in this repository, `kernels/` (native kernels by family) and `ported/`. The compiler and
  standard-library tests use their own test kernels and pass with no kernel tree present, kernel-side tests and
  tools moved with the kernels, and `tools/check_boundaries.py` enforces the boundary rules on every build.
  Every kernel compiles to the same code objects from its new location.
- Kernels brought in from other projects live in `ported/`, grouped by origin (`hipdnn/` for the hip kernel
  provider's HIP kernels), rather than in their families, until the production set is decided: they are there
  to prove that jitkc matches existing implementations, and they are temporary. Every port goes there,
  including those hipDNN engines use. Each one moves to its family under `kernels/`, with clean tests and an
  independent reference, or is removed.
  `kernels/` holds only native candidate kernels written for jitkc; a kernel that reimplements a published
  algorithm or matches another library's semantics in new code is native.

- jitkc is a compiler only ([§1](../design.md#1-a-compiler-and-only-a-compiler)).
- The descriptor is the single source of truth ([§2](../design.md#2-the-descriptor-is-the-single-source-of-truth)).
- Code generation uses the LLVM C API only, and comgr only for the final link
  ([§4](../design.md#4-code-generation-through-the-llvm-c-api)).
- Every compile, from the library or `jitkc`, runs in a worker process, with no in-process fallback
  ([§5](../design.md#5-compiles-run-in-a-separate-worker-process)).
- The library keeps no disk cache ([§6](../design.md#6-no-disk-cache-in-the-library)).
- The C API works on single kernels; consumers chain launches
  ([§7](../design.md#7-the-c-api-works-on-single-kernels)).
- Fusion is available to every consumer ([§10](../design.md#10-fusion-is-available-to-every-consumer)).
- No Python in the compile path ([§12](../design.md#12-no-python-in-the-compile-path)).

Also decided, and not yet reflected in the design:

- Launch helpers belong to the C API; there will be no separate runtime library.
- There are three first-class consumers: hipDNN, libraries that call the C API directly, and Python.
- Low-precision formats are deferred until the second release.
