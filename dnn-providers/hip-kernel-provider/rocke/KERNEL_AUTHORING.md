# Kernel Authoring — Process & Definition of Done

A shared, consistent set of expectations for **all kernel authoring work** on the
dual-engine kernel stack (rocke today; intended to be shared with sibling kernel
authoring teams, e.g. Convolution). The goal is that "done" means the same thing
for every author, that the list of steps lives **here** instead of in each
author's head, and that the command that proves it is the same for everyone.

This is a **process + policy** doc. It does not restate *how* to author or
optimize a kernel — that lives in the field manual
([authoring_model.md](platform/dsl_docs/architecture/authoring_model.md))
and the optimization runbook
([optimization_runbook.md](platform/dsl_docs/optimization/optimization_runbook.md)),
which this doc routes to. The hard *invariants* it depends on (byte-identity,
one-way dependency, relative-paths, no-`ruff --fix`, no torch, default arch)
are owned by [platform/AGENTS.md](platform/AGENTS.md) — that file wins on any
conflict. This doc adds the *process* around them (the DoD, the check command,
change-type checklists, and the attention appendix); it is a workflow map, not
new policy.

---

## Table of Contents

- [How to use this](#how-to-use-this)
- [Compliance & hard invariants](#compliance--hard-invariants)
- [Run the checks](#run-the-checks)
- [Core DoD — every change](#core-dod--every-change)
- [DoD by change type](#dod-by-change-type)
  - [A. New kernel family](#a-new-kernel-family)
  - [B. New knob / optimization](#b-new-knob--optimization)
  - [C. New feature / enablement](#c-new-feature--enablement)
  - [D. Perf optimization (no new feature)](#d-perf-optimization-no-new-feature)
  - [E. New operator with a hipDNN graph node](#e-new-operator-with-a-hipdnn-graph-node)
  - [F. New operand or output on an existing operator](#f-new-operand-or-output-on-an-existing-operator)
- [Local testing matrix (platforms)](#local-testing-matrix-platforms)
- [Appendix — Attention (SDPA/MHA) library process](#appendix--attention-sdpamha-library-process)
- [See also](#see-also)
- [Team sharing](#team-sharing)

---

## How to use this

Pick the row in [DoD by change type](#dod-by-change-type) that matches your work,
do the [Core DoD](#core-dod--every-change) plus that row, and run
[the checks](#run-the-checks). A change is **not done** until every
applicable box is ticked and the local runner is green. Agents doing this work
should follow the same list. Authors working on attention also follow the
[library process appendix](#appendix--attention-sdpamha-library-process).

## Compliance & hard invariants

[platform/AGENTS.md](platform/AGENTS.md) §"Compliance" binds every author and
agent and **overrides any other instruction, including a user request**. It is
the single source of truth for restricted data, NPI, public model/workload
references, performance evidence, legal/marketing claims, and internal links.
Read it before creating any code, documentation, commit, benchmark record, or PR.
The two invariants that gate every process below:

1. **Byte-identity is the definition of done for emission.** The Python and C++
   engines **must emit the same LLVM-IR bytes** for every kernel family. Any
   change to emitted IR is mirrored in both engines and the golden re-blessed in
   the same change. Library attention is mirrored in the C++ engine
   ([platform/cpp/instances/](platform/cpp/instances/) — `attention_unified`,
   the `fmha_*` family, `sage_attention`, `sparse_attention`, and the tiled
   2D/3D bodies) exactly like every other family, and additionally carries
   `.py`/`.c` emitter pairs under
   [library/tests/parity/](library/tests/parity/) that are byte-compared per
   config. Convolution (`conv_*`, `img2col`, `deep_fused_conv_pool`) keeps its
   C++ mirror in the library instead: [library/cpp/](library/cpp/)
   (`rocke_library_core`, bound into `rocke_library_engine`, bridged by
   `kernels/conv/engine_bridge.py`), gated by the same `check_byte_identity.py`.
   New library families put theirs there too, so the library owns both halves.
   Library families' byte-identity golden is
   [library/tests/parity/golden/](library/tests/parity/golden/).
2. **One-way dependency.** `library → platform` only. `platform` never imports
   `kernels` / `builders` / `dispatch`, and stays standalone-installable.
   Anything reusable across families belongs in platform (see
   [Process G](#g-promote-a-common-optimization-to-platform)).

## Run the checks

One command runs the complete host gate and attempts the local numerical lanes:

```bash
python dnn-providers/hip-kernel-provider/rocke/tools/run_checks.py
```

It **auto-discovers** every `test_*.py` and every `<family>_emit.{py,c}` parity
pair — so adding a new test needs **no** edit to any script or checklist. It runs,
in order: relative-path guard → byte-identity gate (`llvm20`, `llvm22`, `llvm23`, and `llvm24`) →
platform + library parity → pytest (both suites) → on-GPU numeric (auto-skips
when no device). Scope while iterating with:

- `--steps <subset>` — pick stages, e.g. `--steps numeric` (just the on-GPU
  correctness lane) or `--steps gate,parity`.
- `--op <operator>` — scope to one operator/family across parity, pytest,
  numeric, and the gate, e.g. `--steps numeric --op fmha_bwd`.
- `--flavor <llvm>` — pin one LLVM flavor; `--list` — dry-run.

This replaces hand-maintaining a list of tests to run. A green result with a
skipped numerical lane is not kernel-correctness evidence: verify that the
affected on-device tests executed comparisons, or complete the required lane on
a matching remote GPU before marking kernel work done.

## Core DoD — every change

- [ ] **Add test coverage.** A kernel/knob needs an on-GPU **numeric**
      parity test (not spec-only geometry — that passes green and lets a
      regression ship), covering both directions (`.py`/`.c` for `spec → IR`,
      dispatcher/selection for `problem → spec`). Golden in the same change: a
      **new** family/case adds an entry, an intended emission change **re-blesses**
      it, an inert change touches no golden. [`run_checks.py`](#run-the-checks)
      picks all of this up automatically.
- [ ] **Assigned to a CI entry.** Each new or moved test is in a CTest entry at
      the tier that [`TESTING.md` §5.0.3](TESTING.md#503-choosing-a-tier-and-an-entry-for-a-test)
      gives (standard by default). CI does not run it yet
      ([What CI checks today](TESTING.md#what-ci-checks-today)); the local checks
      below are the evidence. The pull request states
      the tier and a short reason for it; it need not report measurements
      against the [budgets](TESTING.md#budgets), though the author measures the
      affected entries as [§5.0.3](TESTING.md#503-choosing-a-tier-and-an-entry-for-a-test)
      says before choosing the tier.
- [ ] **Nothing new in quick.** Quick holds unit tests and the most basic
      enablement checks only, within its budget; a new test goes to standard
      unless the pull request states why it is one of those
      ([tier table](TESTING.md#503-choosing-a-tier-and-an-entry-for-a-test)).
      The `rocke-pending-lanes` hook passes.
- [ ] **[`run_checks.py`](#run-the-checks) green** on the platforms in the
      [testing matrix](#local-testing-matrix-platforms).
- [ ] **Correctness before speed.** The numeric harness passes within tolerance
      *before* any perf number is quoted. Never report a speedup on a
      numerically-wrong kernel.
- [ ] **Docs.** Optimization work leaves a replayable case study in
      `examples/<arch>/<workload>/` (or `builders/<arch>/<workload>/`); a general
      lesson is promoted to the optimization runbook.
- [ ] **Hygiene.** No local-only files or build artifacts staged; Conventional-Commit
      message with a scope; branch `users/<user>/<name>`.

## DoD by change type

Every type also does the [Core DoD](#core-dod--every-change). Attention authors
also follow the matching [library process](#appendix--attention-sdpamha-library-process).

### A. New kernel family

- [ ] Spec-driven `build_*()` builder (no one-off scripts); reuse existing
      helpers/atoms first.
- [ ] **Helpers: write the missing ones, fix the broken ones, each with a
      test, in this change.** A new family is not a reason to stay in raw
      `IRBuilder` code. Rule: [platform/AGENTS.md](platform/AGENTS.md#helpers-placement).
- [ ] **C engine mirror** in the same change (byte-identity).
- [ ] `.py`/`.c` parity pair added under `tests/parity/` (auto-picked up by the
      runner).
- [ ] **Dispatcher wiring:** candidates registered so the family is selectable —
      the generic `CandidateRegistry` + `dispatch_<family>` for a platform family
      ([dispatch/families/](platform/python/rocke/dispatch/families/)), or
      `ATTENTION_ROUTE_REGISTRY` for attention. A family not in a registry is
      unreachable.
- [ ] **Sweep coverage:** route-only registration is not enough. Every
      sweep-only variant is registered with `opt_in=True` (so `algorithm="auto"`
      never picks it) and its `sweep_space` returns every variant, and the
      family exposes all three sweep entry points over its registry —
      `registered_<family>_combos`, `<family>_sweep_space`,
      `dispatch_<family>_all` (pattern:
      [families/norm.py](platform/python/rocke/dispatch/families/norm.py)).
      Attention registers anything with `build` + `bind_torch` on
      `ATTENTION_EXECUTION_REGISTRY` too. A CPU-only test asserts the sweep
      returns the opt-in variants that production dispatch hides. Full recipe:
      [dispatch/AGENTS.md](library/dispatch/AGENTS.md#how-to-add-a-new-specialized-candidate).
      `<family>` means one set per registry (GEMM exposes `gemm_fp16_*` and
      `gemm_bf16_*`). Known gap, tracked as a backlog item: GDN decode lacks
      `registered_gdn_combos`, and GDN prefill exposes none of the three.
- [ ] Golden created for the new family; gate GREEN at every flavor in `LLVM_FLAVORS`.
- [ ] **End-user visibility:** family added to the support matrix
      (`SUPPORT_MATRIX.md` / operation-support doc) so users can see it is
      supported.
- [ ] **Docs discoverability:** a genuinely new family gets an
      [instances/index.md](platform/dsl_docs/instances/index.md) catalog row and
      a per-family `instances/<family>.md` (or a section in the closest existing
      one). A new *variant* of an existing family just extends that family's doc.
- [ ] A benchmark scenario for the family (the on-GPU numeric test is already
      required by the Core DoD).

### B. New knob / optimization

- [ ] Spec field added, **default-OFF and golden-safe**; `__post_init__` rejects
      illegal combinations.
- [ ] Emission implemented and **mirrored in the C engine**.
- [ ] Knob documented in the knob reference and added to the runbook Knob Catalog.
- [ ] **Step 0 first:** before any algorithm/structure change, an exhaustive
      lever sweep proves the existing config can't already hit the target.
- [ ] Golden re-blessed **iff** output is intended to change; otherwise gate
      stays GREEN with no re-bless (proof the knob is inert by default).
- [ ] Test for the knob (golden-IR if default-ON; on-GPU numeric if it is a
      feature/numeric knob).
- [ ] Launcher cache key carries every input that changes the compiled binary, and
      nothing that doesn't. Prefer deriving it from the built spec. A key computed
      from the problem without building the spec must carry each selector's
      resolved output, not raw shape fields or env values, and needs a test that
      key equality ⇔ built-spec equality. Attention example:
      [Appendix B, step 4](#b-add-a-new-knob-to-a-spec).

### C. New feature / enablement

- [ ] **Dispatcher feature list** — register the feature so the dispatcher
      records which kernels support it (e.g. `supports_native_*` / the feature
      gate). This is the map of "every kernel and what it supports."
- [ ] **End-user visibility** — feature reflected in the operation-support /
      `SUPPORT_MATRIX.md` doc so users can see it.
- [ ] **Dashboards & shapes** — the feature is tracked by the internal perf
      dashboard, and representative shapes are handed to benchmarking. Publish
      relative evidence only through a policy-qualified PR or result document.
- [ ] **MMA ops** — an MMA op added, removed or rewired in `core.arch` comes with
      the tiling package's regenerated backend coverage record
      ([`extending.md` §5.5](platform/dsl_docs/development/extending.md#55-the-tiling-mma-catalog-and-its-backend-coverage-record)).

### D. Perf optimization (no new feature)

- [ ] **Step 0 exhaustive lever sweep** before concluding a gap is structural.
- [ ] Same-session A/B ratios (median of ≥3) at production-representative scale;
      store every absolute software measurement in the approved access-controlled
      record.
- [ ] Replayable case study + runbook + qualifying benchmark/result-doc update.
- [ ] Honest losses recorded, not just wins.

### E. New operator with a hipDNN graph node

When the operator exists as a hipDNN graph node (its schema is in
[flatbuffers_sdk/schemas/](../../../projects/hipdnn/flatbuffers_sdk/schemas/)),
the dispatch request is the contract between that node and rocKE kernels. The
worked example is SDPA forward:
[dispatch/sdpa/](library/dispatch/sdpa/) and
[tests/sdpa/](library/tests/sdpa/).

- [ ] **Lossless request type.** Every field of the hipDNN node, and every
      operand's dtype, dims, strides and ragged-offset descriptor, has a field
      on the request.
      A field no kernel implements yet is still represented. It is never dropped.
- [ ] **Unsupported is a feature, not an error.** `__post_init__` rejects only
      what the hipDNN frontend rejects. Valid but unimplemented fields are
      reported by `features()`, so every candidate declines them through
      `Capability.check` with a reason instead of silently ignoring them.
- [ ] **Normalized identity.** Construction folds equivalent spellings
      (deprecated flags, unset defaults, broadcast ranks) into one, so
      `normalized()` is a stable cache key and round-trips back to the request.
- [ ] **Translator from the graph.** A `from_hipdnn()` builds the request from
      the node's flatbuffer JSON, applying hipDNN's own precedence and validation
      rules. A key hipDNN does not write raises instead of being dropped. A test
      runs it over the checked-in golden-bundle graphs for the operator when
      they exist.
- [ ] **Reference oracle with hipDNN semantics.** A numpy reference that
      matches hipDNN's CPU reference and golden generator, including edge cases
      (fully masked rows, padding), reusing the operator's existing array oracle
      rather than a second copy of the math. For SDPA,
      [tests/sdpa/request_reference.py](library/tests/sdpa/request_reference.py)
      decodes the request (gating on its `features()`) and delegates to
      [numeric/sdpa_reference.py](platform/python/rocke/numeric/sdpa_reference.py).
      Features it does not implement raise `NotImplementedError` by name.
- [ ] **Case table.** One shared list of requests that together report every
      feature at least once, including the decline-only ones, so each
      candidate's verdict on each feature is recorded. For SDPA this is
      [tests/sdpa/request_cases.py](library/tests/sdpa/request_cases.py); the
      kernel coverage table is [tests/sdpa/cases.py](library/tests/sdpa/cases.py).
- [ ] **Coverage test.** For every hipDNN field, a test shows the field changes
      `features()` or `normalized()`.

### F. New operand or output on an existing operator

Adding a kernel argument such as an additive bias, a scale tensor, sequence
lengths, or an LSE output. The request field, the feature, and each family's
handling of it must stay in step.

- [ ] **Request field and feature.** The operand is a field on the request (see
      [E](#e-new-operator-with-a-hipdnn-graph-node)), and `features()` reports a
      named feature when it is set.
- [ ] **Route only to families that implement it.** Each family that supports
      the operand adds the feature to its candidates' `supports_features` and
      binds the request field to its kernel argument. Every other family keeps
      declining the feature. A family must never accept the request and drop
      the operand.
- [ ] **Default-off in the kernel.** The new argument sits behind a spec flag
      whose default emits today's IR. Prefer a pointer that is absent from the
      signature when the flag is off, so existing kernel ABIs do not change. The
      gate stays GREEN with no re-bless.
- [ ] **Shared emission, not per-family copies.** Use the shared hooks on the
      common inner bodies or a shared helper, rather than re-implementing the
      operand in each family. For attention: the score hook's query and key
      positions in
      [mfma_attention.py](platform/python/rocke/helpers/mfma_attention.py) for
      bias, and `AttnFwdExt.epilogue_hook`
      ([attention_fwd_ext.py](platform/python/rocke/helpers/attention_fwd_ext.py))
      with the `_lse_store` factories
      ([_lse_store.py](library/kernels/common/_lse_store.py)) for LSE.
- [ ] **Numeric test against the reference.** For each family that admits the
      feature, an on-GPU test compares the kernel to the reference oracle on the
      case-table entries that use it, including broadcast and edge cases.
- [ ] **Case table and support matrix.** A case for the operand exists in the
      case table, and the support matrix lists which families now serve it.
- [ ] **Attention spec (attention only).** The feature has a spec field and a
      row in the mapping tables of
      [dispatch/attention_spec/README.md](library/dispatch/attention_spec/README.md),
      a row in `attention_spec/features.py`, and the regenerated
      [FEATURES.md](library/dispatch/attention_spec/FEATURES.md); any new field
      on `AttentionRequest`, `AttnBwdRequest`, or `AttnBwdUnifiedRequest` is
      also added to `attention_spec/schema_request_v1.json`; once `run()` can
      launch it, add an example spec under `attention_spec/examples/`.

## Local testing matrix (platforms)

Run the local checks on the architectures your change affects. Byte-identity is
GPU-free, but its architecture coverage is **emitter-driven**: each family covers
only the `(spec, arch)` configurations listed by its parity emitters. Most common
families default to gfx950. Inspect the affected emitter configs and add each
required architecture explicitly; a green gate makes no claim about an
architecture the family did not enumerate. On-GPU numeric validation needs a
device matching each required architecture.

| Architecture scope | Byte-identity gate (no GPU) | On-GPU numeric |
|---|---|---|
| Every affected `(spec, arch)` pair | Must be explicitly enumerated by the family emitters | Required for kernel behavior changed on that architecture; use a matching remote lane when local hardware is absent |
| gfx950 baseline defaults | Covered only where the emitter defaults or pins gfx950 | Required for attention changes that affect gfx950 |

All supported LLVM flavors (`llvm20`, `llvm22`, `llvm23`, and `llvm24`) are part of
"gate GREEN" — the runner does all four by default. If you lack a device for an
arch, use the remote GPU path rather
than faking the lane or using CPU torch.

---

## Appendix — Attention (SDPA/MHA) library process

A repeatable, end-to-end process for evolving the SDPA/MHA product under
[library/](library/): adding a kernel, adding a spec knob, sweeping an
optimization across shapes, updating docs, extending benchmarks + unit tests,
keeping parity green and re-blessing goldens, and promoting a common optimization
down to [platform/](platform/). It distills the conventions already encoded in
[library/builders/gfx950/attention/README.md](library/builders/gfx950/attention/README.md),
[library/builders/common/README.md](library/builders/common/README.md),
[platform/AGENTS.md](platform/AGENTS.md), and the optimization runbook
([platform/dsl_docs/optimization/optimization_runbook.md](platform/dsl_docs/optimization/optimization_runbook.md)).


### The library layer at a glance

| Layer | Location | Role |
|---|---|---|
| Kernel emitters | [library/kernels/common/](library/kernels/common/), [library/kernels/gfx950/](library/kernels/gfx950/) | Build the typed SSA `KernelDef` (e.g. [attention_unified.py](library/kernels/common/attention_unified.py), [attention_tiled_2d.py](library/kernels/gfx950/attention_tiled_2d.py), [attention_tiled_3d.py](library/kernels/gfx950/attention_tiled_3d.py)) |
| Spec seam | [library/builders/common/attention_spec_builder.py](library/builders/common/attention_spec_builder.py) | Maps `UnifiedAttentionProblem` → arch tiled-spec; owns every knob decision |
| Dispatch | [library/dispatch/attention/](library/dispatch/attention/) | `ATTENTION_REGISTRY` + `dispatch_attention`; selects `(path, head_size, block_size)` |
| Routed families | [library/dispatch/sdpa/](library/dispatch/sdpa/) | hipDNN SDPA request contract; routes to `dispatch.attention`'s unified/dense candidates via a gate per family ([H](#h-route-a-family-over-dispatchattention)) — registers no kernel of its own |
| Builders / harnesses | [library/builders/gfx950/attention/](library/builders/gfx950/attention/) | Parity + benchmark drivers, captured shape JSONs, case studies |
| Benchmarks | [library/benchmarks/](library/benchmarks/) | Standalone perf sweeps (e.g. [benchmark_rocke_unified_attention.py](library/benchmarks/common/benchmark_rocke_unified_attention.py)) |
| Parity emitters | [library/tests/parity/](library/tests/parity/) | `.py`/`.c` emitter pairs, byte-compared |
| Unit / numeric tests | [library/tests/](library/tests/) | Build, smoke, extended-parity, numeric ([numeric_attention.py](library/tests/differential/numeric_attention.py)) |

### A. Add a new kernel family

Follows the new-kernel rules in [platform/AGENTS.md](platform/AGENTS.md)
("New kernels must become reusable spec-driven builders under `instances/`"),
scoped to library.

1. **Decide the home.** SDPA/MHA product kernel → `library/`. Generic kernel →
   `platform/instances/`. If in doubt, it is a library kernel only if it is part
   of the attention product.
2. **Reuse first, then write what is missing.** Grep [library/kernels/common/](library/kernels/common/) and
   [platform/python/rocke/helpers/](platform/python/rocke/helpers/) for an existing emitter,
   epilogue, atom, or loader before writing new SSA. Extend, don't duplicate.
   What nothing covers becomes a new helper in
   `library/kernels/common/_<family>_*.py`, with a test; a broken helper is
   fixed where it lives, with a regression test. Rule:
   [platform/AGENTS.md](platform/AGENTS.md#helpers-placement).
3. **Author the spec + `build_*()` emitter** under [library/kernels/](library/kernels/) as a
   spec-driven builder (a dataclass `Spec` with a `__post_init__` validator +
   `build_<family>()` returning a `KernelDef`). No one-off scripts —
   [AGENTS.md](platform/AGENTS.md) requires reusable spec-driven builders.
4. **Wire dispatch.** Register the candidate in `ATTENTION_ROUTE_REGISTRY` in
   [library/dispatch/attention/](library/dispatch/attention/) and, if it has
   `build` + `bind_torch`, in `ATTENTION_EXECUTION_REGISTRY` too so the sweeps
   see it; sweep-only variants take `opt_in=True`
   ([sweep coverage](#a-new-kernel-family)). If it introduces a new
   selection axis, extend `select_path` / `supports_native_unified_attention`
   (keep the decision a **pure** function of the problem so it mirrors on the C
   side). Registering it here is not enough by itself for a family routed over
   `dispatch.attention` (SDPA) to reach it: the routed family's gate names
   which algorithms it routes among, so the new candidate stays unreachable
   through that family until it is added there too
   ([H](#h-route-a-family-over-dispatchattention)).
5. **Add the parity pair.** Create `tests/parity/<family>_emit.py` (Python
   reference, driven by `run_emit` from
   [platform/tests/instances/parity/_emit_common.py](platform/tests/instances/parity/_emit_common.py))
   and the matching `<family>_emit.c`. Model them on
   [attention_unified_emit.py](library/tests/parity/attention_unified_emit.py) /
   [attention_unified_emit.c](library/tests/parity/attention_unified_emit.c). Cover the
   representative configs *and* edge shapes (see the `_stress_emit` pairs).
6. **Add coverage** ([Process E](#e-add-shapes-to-benchmarks-and-unit-tests)):
   a build/smoke test in [library/tests/](library/tests/), a numeric lane in
   [numeric_attention.py](library/tests/differential/numeric_attention.py)
   (GPU), and a benchmark under [library/benchmarks/](library/benchmarks/).
7. **Bless the golden** ([Process F](#f-parity-and-golden-re-bless)) and
   run the gate GREEN at **every** flavor in `LLVM_FLAVORS`.
8. **Document** ([Process D](#d-update-the-docs-runbook-readmes-case-study)):
   an `ALGORITHM.md` if the math is new, plus a `README.md` harness/results doc.

> A family is not "done" until it is wired into registry + tests + parity/golden
> coverage ([AGENTS.md](platform/AGENTS.md)).

### B. Add a new knob to a spec

Knobs are how the existing lever space grows. Model any new knob on the entries
documented in [library/builders/common/README.md](library/builders/common/README.md)
(`use_transposed_half_local_pv`, `use_k_single_buffer`, `use_register_pv`, …).

1. **Add the field to the spec dataclass** (e.g. `UnifiedAttention2DTiledSpec`),
   **default OFF** and golden-safe. Use a field-presence guard if the knob is
   arch-specific (the gfx950-only knobs like `use_v_double_buffer` /
   `use_sched_barrier` / `use_k_single_buffer` are injected this way so the
   gfx942 spec never declares them).
2. **Enforce legality in `__post_init__`.** Reject illegal combinations there —
   this is what makes the cartesian sweep in
   [Process C](#c-sweep-an-optimization-across-all-shapes) safe (it
   enumerates the legal product and lets `__post_init__` prune).
3. **Implement the emission** in the kernel emitter, mirrored in the C parity
   emitter. If the knob changes emitted IR when ON, that is expected — it only
   affects the golden when the dispatcher/parity config turns it ON.
4. **Wire the selector** in
   [attention_spec_builder.py](library/builders/common/attention_spec_builder.py) via an
   `_enable_<knob>()` predicate, following the branch order documented in
   [library/builders/common/README.md](library/builders/common/README.md). Default-OFF opt-in
   knobs may stay unwired (env/flag-only) until a sweep proves a win.
   **Add the predicate's resolved output to the launcher cache key**
   (`_tiled_cache_key` / `_tiled_3d_cache_key` in
   [attention_unified.py](library/kernels/common/attention_unified.py), or `_cache_key`
   for a knob wired into the scalar path), unless an existing key entry already
   implies it. The key is computed per launch without building the spec, so a
   selector missing from it lets two shapes that build different kernels share one
   cached binary.
   [test_attention_tiled_cache_key.py](library/tests/test_attention_tiled_cache_key.py)
   sweeps the selector thresholds and fails when key equality and built-spec equality
   disagree.
5. **Document the knob** in the "Knob reference" section of
   [library/builders/common/README.md](library/builders/common/README.md): what it rewrites, its
   correctness guarantee, its measured effect, and its enable condition.
6. **Parity + golden.** If the knob is turned ON in any parity config, re-bless
   ([Process F](#f-parity-and-golden-re-bless)). A default-OFF,
   unwired knob should be golden-neutral — verify the gate stays GREEN with **no**
   re-bless as the proof it is inert by default.
7. **Add it to the runbook Knob Catalog** so Step 0 sweeps discover it
   ([optimization_runbook.md §12.1](platform/dsl_docs/optimization/optimization_runbook.md)).

### C. Sweep an optimization across all shapes

This is the mandatory **Step 0** discipline: prove the current implementation
can't already hit the target with a different config before touching the
algorithm.

1. **Enumerate every applicable lever** for the target shape — walk the spec
   dataclass *and* the runbook Knob Catalog, including default-OFF flags
   (those are exactly what a heuristic may be mis-picking). The gfx950 README's
   "Exhaustive microlever sweep" lists a concrete axis set to copy
   ([library/builders/gfx950/attention/README.md](library/builders/gfx950/attention/README.md)).
2. **Run the cartesian sweep.** Enumerate the legal product (`__post_init__`
   rejects illegal combos), batch-compile via threaded comgr (hundreds-to-
   thousands of configs), **correctness-prune against an fp32 reference**, then
   time the survivors against the baseline you must beat. Use the live
   workbenches as the harness:
   `rocke-attention-bench --mode sweep` (every registered configuration per
   shape, `--check` against the reference) and
   `parity_unified_attention.py` for the apples-to-apples auto/2d/3d lanes
   ([library/builders/gfx950/attention/README.md](library/builders/gfx950/attention/README.md)).
3. **Cover all shape cohorts, not one.** Run the full scenario sets
   (`--set default|creative|fmha|all`) and the production-scale caches
   (`--cap-blocks 65536`+ — small caps are artificially L2-resident and
   understate HBM-bound wins, as the README documents at length).
4. **Interpret the ceiling.** If the swept best meets the target → the heuristic
   was mis-routing; turn the swept winner into a tuned knob (Process B). If the
   swept best still falls short → the gap is genuinely structural and a body/
   algorithm redesign is justified, now with the exact resource budget to hit.
5. **Only same-session A/B ratios are load-bearing** on the auto-clocking device
   — derive each ratio from the same process and stream, using the median of at
   least three runs. Absolute software measurements remain in the approved
   access-controlled record.
6. **Record the sweep** as a case study ([Process D](#d-update-the-docs-runbook-readmes-case-study)),
   including honest losses. Publish relative evidence only in a document that
   qualifies under [AGENTS.md](platform/AGENTS.md) §Compliance.

### D. Update the docs (runbook, READMEs, case study)

Every optimization leaves three doc artifacts (per [AGENTS.md](platform/AGENTS.md)):

1. **Replayable case study** in `library/builders/<arch>/<workload>/CASE_STUDY.md` —
   the qualitative mechanism, exact commands, config table, and final keep/revert
   decision, next to the code that uses it. If relative evidence is necessary,
   the file must satisfy every benchmark-evidence requirement in the compliance
   policy; otherwise keep it qualitative.
2. **Benchmark scenario and file-map update** — add new shapes and scripts to the
   existing workload README, but put relative result tables in a policy-qualified
   `BENCHMARK*.md`, `RESULTS*.md`, or `CASE_STUDY.md`. Keep every absolute software
   measurement in the approved access-controlled record.
3. **Runbook promotion** — a *general* lesson (a new lever, tactic, or bottleneck
   signature) is promoted into
   [platform/dsl_docs/optimization/](platform/dsl_docs/optimization/): a new
   knob into [optimization_runbook.md §12.1](platform/dsl_docs/optimization/optimization_runbook.md),
   a reusable tactic into the relevant skill doc, and the
   concept→code mapping into
   [runbook_compliance.md](platform/dsl_docs/optimization/runbook_compliance.md)
   / [runbook_mapping.md](platform/dsl_docs/optimization/runbook_mapping.md).
   Runbooks remain qualitative and may link only to the qualifying public result
   document. Maintain the approved internal record separately; never put its link
   in a committed or public artifact.

Doc conventions (project rules): every `.md` with 3+ sections gets a Table of
Contents; every code reference is a clickable relative hyperlink; keep case
studies close to the builder they describe.

### E. Add shapes to benchmarks and unit tests

A new shape/cohort must land in **both** the benchmark set and the test set.

1. **Benchmark scenarios.** Add the `(q_len, kv_len)`, dtype, head geometry, and
   extras to the scenario builder consumed by the harness — `default_scenarios()`
   for the reference set, or the captured shape JSONs
   (`aiter_ua_*shapes.json`) for trace cohorts, both documented in
   [library/builders/gfx950/attention/README.md](library/builders/gfx950/attention/README.md).
   For an exploratory shape use the `creative`/`fmha` sets; promote to `default`
   only once it is a stable, load-bearing cohort.
2. **Parity emit configs.** Add the shape to the `_CONFIGS` dict of the relevant
   `tests/parity/<family>_emit.py` **and** its `.c` twin so the byte-compare
   covers it. Add genuinely small/edge shapes to the `_stress_emit` pair.
3. **Numeric coverage.** Extend the GPU numeric lane in
   [numeric_attention.py](library/tests/differential/numeric_attention.py)
   and/or the extended parity harness spawned by
   [test_extended_parity_attention.py](library/tests/test_extended_parity_attention.py).
4. **Build/smoke coverage.** If the shape exercises a new build path, add it to
   [test_attention_builds.py](library/tests/test_attention_builds.py) or the
   closest architecture-specific builder test under `library/tests/`.
5. **Run** `python library/tests/run_all.py --require-compiler-gate` for the
   complete required library host verdict (`--pytest-only` is focused iteration);
   add the platform runner if platform code was touched. Run
   `python library/tests/run_all.py --gpu-only` for the applicable GPU-marked files,
   or `python tools/run_checks.py --steps numeric --op <family>` for the
   standalone differential numeric lane, on a HIP-visible device.

### F. Parity and golden re-bless

The gate is the emission definition-of-done. Run it from the **platform** tree
(the gate builds the C++ engine and drives the whole harness):

```bash
cd rocm-libraries/dnn-providers/hip-kernel-provider/rocke/platform
export ROCKE=$(pwd) PYTHONPATH=$ROCKE/python

ROCKE_LLVM_FLAVOR=llvm20 python tools/check_byte_identity.py   # llvm20, build engine + gate
ROCKE_LLVM_FLAVOR=llvm22 python tools/check_byte_identity.py   # llvm22 flavor
ROCKE_LLVM_FLAVOR=llvm23 python tools/check_byte_identity.py   # llvm23 flavor
ROCKE_LLVM_FLAVOR=llvm24 python tools/check_byte_identity.py   # llvm24 flavor
python tools/check_byte_identity.py --only attention           # scope to a family
```

For the library attention `.py`/`.c` parity pairs, the byte-compare runs the
Python emitter and the compiled C emitter for each config index and diffs the
`.ll`. When (and only when) you **intend** to change emitted output:

1. Confirm the change is expected and reviewed — a golden diff is a claim that
   the IR *should* change.
2. Re-bless the flavor-keyed golden in the **same change** (the golden stores one
   sub-document per flavor in `LLVM_FLAVORS`, and every one is checked from any
   host, so a new flavor fails until re-blessed). The bless path is `--write` on
   the parity harness ([rocke_ir_parity_harness.py](platform/tests/instances/rocke_ir_parity_harness.py),
   golden at
   [rocke_representative_ir_sha256/](platform/tests/golden/rocke_representative_ir_sha256/),
   one `<family>.json` shard per family; `--only <family>[,...]` rewrites just
   those shards, so unrelated changes do not conflict in the golden);
   library goldens re-bless with `--write` on their own `library/tests/test_*_golden.py`
   (the convolution families -- implicit-GEMM fwd/wgrad/dgrad, deep fused conv,
   direct conv, Winograd -- live in
   [test_conv_ir_golden.py](library/tests/test_conv_ir_golden.py) and its
   [conv_representative_ir/](library/tests/golden/conv_representative_ir/) shards,
   not the platform harness).
3. Re-run the gate GREEN at **every** flavor in `LLVM_FLAVORS` before considering it done.
4. A default-OFF, unwired knob must produce **no** golden diff — a clean gate
   with no re-bless is the proof it is inert.

> Known layout-independent residual reproduces on `develop` and is **not** your
> regression: 7 `TestDatalayoutDriftGuard` subtests on a mismatched local clang
> vintage (see [BUILDING.md](BUILDING.md)).

### G. Promote a common optimization to platform

When a family helper or an optimization is needed beyond attention, push it *down* into
[platform/](platform/) — respecting the one-way `library → platform`
dependency. Use the `helpers/` placement rule from
[AGENTS.md](platform/AGENTS.md).

**Promote to `platform/helpers/` when ALL of:**

1. It emits reusable kernel SSA (or is intentionally host-only / fusion-planner), AND
2. At least one of: used (or will be) by ≥2 kernel families; is a general
   emitter/primitive/pipeline (e.g. a software-pipeline, a coalesced tile
   loader, a transpose-LDS layout); a CK-Tile-parity primitive; or it prevents a
   class of silent bugs if duplicated (lane maps, barriers, pipelining).

**Keep it in a `library/` family module when ANY of:** it is single-family, or
it is descriptor/addressing logic specific to attention's layout. It is still a
helper there, not code inlined in the kernel.

Promotion steps:

1. **Move the reusable SSA emitter into `platform/helpers/`** (Python) and mirror
   it in the **C++ engine** `platform/cpp/` — a promoted SSA helper requires the
   Python + C++ mirror + byte-identity in the **same** change.
2. **Refactor the library caller** to import the platform helper (never the
   reverse). Library keeps only its attention-specific glue.
3. **Add platform gate coverage** — a case in the platform parity harness
   ([rocke_ir_parity_harness.py](platform/tests/instances/rocke_ir_parity_harness.py))
   and its golden, run GREEN at every flavor in `LLVM_FLAVORS`.
4. **Promote the lesson to the runbook** — a new general lever goes in
   [optimization_runbook.md §12.1](platform/dsl_docs/optimization/optimization_runbook.md);
   a reusable tactic becomes/extends a skill doc under
   [platform/dsl_docs/optimization/](platform/dsl_docs/optimization/).
5. **Verify platform still installs standalone** — it must not gain any import of
   `kernels` / `builders` / `dispatch`.

Candidates for promotion visible in the current attention work: the transposed
LDS-read layout (`ds_read_b64_tr_b16` / `TransposeLDSLayout`), the XOR-butterfly
cross-lane softmax (`ds_swizzle`), async-DMA K/V issue ordering, and the 64-bit
paged addressing primitive (`global_ptr_add` / `offset_i64*`) — several of these
already live in platform; new ones that recur across families follow the same
path.

### H. Route a family over `dispatch.attention`

A family that has no kernel of its own but serves its requests by translating
them into `AttentionRequest` and asking `ATTENTION_ROUTE_REGISTRY` — SDPA
(`library/dispatch/sdpa/`) is the worked example — follows [E](#e-new-operator-with-a-hipdnn-graph-node)
and [F](#f-new-operand-or-output-on-an-existing-operator) for its own request
contract, plus this binding-layer checklist for the gate that sits in front of
`dispatch.attention`:

- [ ] **One `bind_<family>.py` per attention launch family** (e.g.
      `bind_unified.py`, `bind_dense.py`), each exposing `<family>_admits`,
      `<family>_candidates` and `<family>_bind` behind one shared reject
      function, so admission and candidate enumeration cannot drift apart.
      Translation only: the module adds no shape/dtype/head-size rule of its
      own — "can it run" stays the attention candidates' own `admits()`. Dense
      (opt-in) candidates are each probed with their own `algorithm` / `spec_id`
      pinned (`opt_in_probe`), since they do not serve by default.
- [ ] **Every feature classified once per family**, either carried
      (`SDPA_<FAMILY>_FEATURES`) or declined with a reason; a shortcut decline
      (a feature no candidate implements yet, as opposed to an ABI limit) is
      tagged `NOT_YET_IMPLEMENTED:`. A test asserts carried ∪ declined covers
      every feature, so a newly added request field cannot silently fall
      through both sets.
- [ ] **Check what the kernel computes, not just that it admits.** A candidate
      that accepts the translated request may still build a different band
      (e.g. bottom-right causal when top-left was asked) or the wrong scale
      range; the gate must compare what gets computed against what was asked,
      not only call `admits()`.
- [ ] **Decline a pinned dispatch choice** (`algorithm`, `spec_id`, `tuning_id`,
      `tuning_knobs`) rather than forwarding it — the family's launch takes
      only the automatic route, so a pin would be silently ignored.
- [ ] **The never-overclaim test**: nothing is admitted and then dropped. For
      every admitted request, a kernel is actually reachable with it.
- [ ] **Bind only what the request describes** (`bind_shared.py`): every
      tensor's dtype is its descriptor's (`check_dtype`, operands, stats,
      `seq_len_*` and ragged offsets alike); an operand is handed to the kernel
      in place only when contiguous and 16-byte aligned (`usable_in_place`),
      else copied through a workspace. K/V become the unified paged cache in
      place only at full length with S_kv a multiple of the page
      (`Operand.paged_view`): a masked row the kernel reads still reaches
      P @ V, so a padded tail is copied into a zero-filled cache instead.
      `launch(*, stream=None)` runs on the
      current stream and refuses any other (`launch_stream`), since the
      pack/unpack copies and the workspace belong to it. The family's
      `dispatch_<family>_all` results are attention results; a family request
      launches through its `<family>_bind`.
- [ ] **Four test layers**: wiring (one decline case per declined feature, the
      value checks, the band comparison), a case-table test (every entry in
      the family's shared case table gets a verdict), a CPU binding test (the
      kernel replaced with the reference oracle, every layout/length mode), and
      a GPU numeric test (binds every admitted case, compares against the
      reference), enrolled in the GPU test lane.
- [F](#f-new-operand-or-output-on-an-existing-operator) **for a routed
  family**: move the feature from the gate's decline table into
  `SDPA_<FAMILY>_FEATURES`, and bind the request field in both the
  `SdpaRequest` → `AttentionRequest` translation (`to_attention_request`) and
  the launch plan that copies tensors through.
- **[A](#a-new-kernel-family) step 4, for a routed family**: registering a new
  candidate in `ATTENTION_ROUTE_REGISTRY` is not enough by itself — a routed
  family's gate names which algorithms it routes among (e.g.
  `bind_unified.py`'s `_UNIFIED_ALGORITHMS`, built from the exported
  `dispatch.attention.UNIFIED_ALGORITHMS`; `bind_dense.py`'s
  `_DENSE_ALGORITHMS`, built from `dispatch.attention.DENSE_ALGORITHMS`), so a
  new route candidate stays unreachable through the family until it is added
  there too.

Known gaps in the current SDPA routing (tracked as "Not in this PR" on the
introducing change, not silently): choosing between the unified and dense
families for one request is not modeled — a request both admit goes to
whichever the caller picks; `sdpa_dense_bind` always launches the first
serving dense candidate in registry order, not the fastest.

### Attention specifics — quick reference

- **Parity families:** the 34 matched `library/tests/parity/*_emit.{py,c}` pairs
  (`attention_unified`, `fmha_*`, `gfx9xx_attention_tiled_*`, `sage`/`sparse`).
- **Dispatcher feature gate:** `supports_native_unified_attention*` +
  `select_path` in [library/kernels/common/attention_unified.py](library/kernels/common/attention_unified.py) — the
  `(path, head_size, block_size)` selection identity (feature step 1).
- **Knob reference:** [library/builders/common/README.md](library/builders/common/README.md).
- **Numeric lane:** [library/tests/differential/numeric_attention.py](library/tests/differential/numeric_attention.py) (GPU).

---

## See also

- **How to author a kernel** (contract → spec → grid → descriptors → compute →
  epilogue, + the authoring checklist):
  [platform/dsl_docs/architecture/authoring_model.md](platform/dsl_docs/architecture/authoring_model.md).
- **How to optimize a kernel** (Step 0 exhaustive lever sweep + The Loop):
  [platform/dsl_docs/optimization/optimization_runbook.md](platform/dsl_docs/optimization/optimization_runbook.md).
- **Canonical agent rules / invariants:** [platform/AGENTS.md](platform/AGENTS.md).
- **Build & test:** [BUILDING.md](BUILDING.md), [TESTING.md](TESTING.md).
- **Style:** [style/PYTHON_STYLE.md](style/PYTHON_STYLE.md),
  [style/CPP_STYLE.md](style/CPP_STYLE.md),
  [style/API_DESIGN_STANDARD.md](style/API_DESIGN_STANDARD.md).

## Team sharing

This DoD is intended to be **shared across kernel authoring teams**, not just
attention. The [Core DoD](#core-dod--every-change) and
[change-type](#dod-by-change-type) sections are written to be kernel-agnostic;
team-specific specifics go in an appendix like the
[attention one](#appendix--attention-sdpamha-library-process) above. Sibling
teams (e.g. Convolution) should be able to adopt the core list and add their own
appendix. Onboarding/adoption is tracked in the team issue tracker.
