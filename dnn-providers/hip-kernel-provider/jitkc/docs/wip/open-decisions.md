> **Interim document — work in progress.** This describes current plans and open questions. It will be revised or replaced as decisions are made.

# Open decisions

Each entry gives the question, the options and the current recommendation. A recommendation is a proposal,
not a decision. When a decision is made, it moves to the [design](../design.md) and leaves this page. The
[plan](plan.md) says when each one is needed.

## The kernel language and embedded Lua

A kernel's `code:` section is written in jkl, a source-compatible subset of Lua 5.4 ([jkl.md](../../kb/language/jkl.md)).
Two implementations run it: jitkc's own interpreter (`src/jkl`, `-DJITKC_FRONTEND=jkl`, no dependencies) and an
embedded, sandboxed Lua 5.4.7, vendored under `third_party/lua` (MIT licence, `-DJITKC_FRONTEND=lua`). Landing a
vendored interpreter may need DevOps third-party approval.

- **Options under research:**
  1. keep Lua, with the third-party approval;
  2. a custom minimal language for the `code:` section: done as jkl, source-compatible with the existing kernels and
     std, with identical BIR, diagnostics, code objects and content keys on the tree's corpus
     (`tools/frontend_gate.py`);
  3. kernel builders written as C or C++ generators against the same builder API;
  4. HIP source compiled through hipRTC.
- **What any option must keep:** the descriptor, artifact and C API contracts, which do not depend on the
  language; deterministic, content-keyed compiles in the worker; compile-time evaluation that folds into
  immediates; no Python in the compile path; source readable by people and agents.
- **Open:** whether the choice must be made, and any replacement done, before jitkc lands (an MVP item in the
  [plan](plan.md)).
- **Recommendation:** option 2 (jkl). Its identity gates pass and it is the default (`JITKC_FRONTEND=jkl`). Next:
  remove `third_party/lua`, the `lua` choice of `JITKC_FRONTEND` and the differential test that uses it (the semantic
  cases keep Lua's recorded outputs).

## Descriptor v1

The descriptor is `jitkc.descriptor/v0`. It already has tensor views on pointer parameters (`tensor`), derived
values (`let`) and the operation binding (`op`), and its loader rejects unknown keys. Still open: workspace,
inheritance, and kernel facts that live in the `hipdnn` section where other consumers cannot use them.
[Consumers and the descriptor](consumers-and-descriptor.md#descriptor-v1-options) has the full comparison.

| Question | Options | Recommendation |
|---|---|---|
| Overall shape | (a) today's format; (b) a consumer-neutral core plus a namespaced section per consumer; (c) like (b), in one `.jitkc` file with the descriptor as front matter; (d) couple tightly to hipDNN | **(b).** Consider (c) later as an authoring convenience. Reject (d): it leaves operations hipDNN does not model without a path. |
| Consumer sections | A top-level `hipdnn` section, or `consumers.<name>` | `consumers.<name>`, validated by that consumer's emitter. The core checks that every name it references exists. |
| Single-file `.jitkc` | Two files, or one with front matter | Later, only if the front matter is strict JSON between fixed fences, tools read only the extracted `.jitkcd.json`, and extraction reproduces it byte for byte, checked in CI. |
| Inheritance | Declarative `extends` in the core, or generator scripts | `extends` in the core, with consumers receiving resolved descriptors. |

## Fusion request v1

Today's request (`jitkc.fusion/v0`) applies one linear chain per hook. The next version must express graphs.
See [fusion design](fusion-design.md).

| Question | Options | Recommendation |
|---|---|---|
| Container | hipDNN's normalized subgraph, or a neutral graph owned by jitkc | **A neutral graph** (`jitkc.fusion/v1`) with cuDNN and hipDNN operation semantics; hipDNN's subgraph is one producer. |
| Operation spelling | hipDNN's names (`RELU_FWD`) or jitkc's own | hipDNN's names. |
| Canonical form | How equivalent graphs get one key | Topological order, sorted operands of commutative operations, names replaced by positions. |

## Recipe kernels

Can a fused kernel change its structure, or be assembled from standard-library blocks according to a graph?
See [fusion design](fusion-design.md#runtime-generated-and-recipe-kernels).

- **Options:** (1) hooks only; (2) hooks, plus kernels that read the request and adapt within one kernel
  identity; (3) both, plus recipe kernels assembled from blocks.
- **Recommendation:** 1 and 2 first, 3 later. Open: whether a recipe's identity, applicability and tuning are
  derived from its blocks or registered per recipe, and how recipes get references and reproducer bundles.

## Low-precision formats

How fp8 (OCP and FNUZ), fp6, fp4, MX scales (E8M0) and int4 enter the type system and the standard library.
The proposal and its own questions are in the [low-precision design](low-precision-design.md).

## Fusion details

| Question | Recommendation |
|---|---|
| Fusion-request builder | A small builder and canonicalizer in the C API, so C consumers need not write JSON. What to fuse stays the consumer's decision. |
| The β = 0 rule | A core rule: a scalar input marked `zero_skips` makes the branch it scales read nothing when its value is 0, so NaN or infinity in C cannot leak (BLAS semantics). |
| Tuning with fusion | A heuristic feature for the fusion, or tuning again for common patterns. No recommendation yet. |
| Prebuilt fused kernels | A fixed set of common patterns per engine, or on demand only. No recommendation yet. |

## Selection and packaging

| Question | Recommendation |
|---|---|
| Tuning-record format | A neutral record (`jitkc.tune/v1`) and a static preference order in each kernel's catalog. hipDNN keeps its pipeline and can import the records. |
| Selection in a library that calls the C API | The library keeps its own selector; jitkc supplies enumeration, applicability and the preference order. |
| Prebuilt bundle format | A neutral, content-keyed bundle (code objects, metadata, an index) written by `jitkc`, consumed by hipDNN's packaging and later by Python wheels. |

## hipDNN boundary and coverage

| Question | Recommendation |
|---|---|
| How applicability is published to hipDNN | Translate the descriptor's expressions into hipDNN's expression form in `jitkc hipdnn`, so hipDNN keeps one evaluator. |
| Target sets for families other than convolution | Per family, by demand. Low-precision and mixture-of-experts kernels start with gfx942, gfx950, gfx120x and gfx1250. |
| Operations hipDNN does not model (KV-cache writes, rotary embedding, sampling) | Reached through the C API or Python bindings, beside hipDNN graphs for the rest. |
| Family directory depth | Whether a family gains `fwd/` and `bwd/` levels as it grows, and where its shared references and problem sets live inside it. |
| Knob rules | The open points in [kernel development best practices](../kernel-best-practices.md#open-questions). |
