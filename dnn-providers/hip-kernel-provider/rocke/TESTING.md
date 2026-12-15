<!--
Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
SPDX-License-Identifier: MIT
-->

# rocKE Testing Strategy

> **Status: living document / work-in-progress.** This is the source of truth for
> *how rocKE is tested and why*. It describes the **target** strategy and is meant
> to read as an on-ramp for a developer or tester new to rocKE. Where the target
> is not yet reached, the gap is named in [§7](#7-current-state-vs-target-the-gap-registry-wip)
> and marked **⚠ WIP** — this doc does not pretend the aspiration is already true.
> When the code and this document disagree, that disagreement is a bug in one of
> them; fix it, don't route around it.

## What CI checks today

> - **CI builds rocKE once the follow-on CI pull request lands.** Until then no
>   CI job builds rocKE, and a pull request's own rocKE checks are the pre-commit
>   hooks below. That pull request turns rocKE on in two workflows
>   ([§5.0.2](#502-ci-shards-and-rocke-item-sharding)):
>   - `therock-multi-arch-ci.yml`, through its `external_repo` input
>     (`extra_cmake_options` sets `THEROCK_FLAG_HIPKERNELPROVIDER_ENABLE_ROCKE=ON`),
>     which then runs the installed entries of the pull-request tier, standard, in
>     the four hipkernelprovider test shards of Linux gfx94X and of Windows
>     gfx110X;
>   - both jobs of `hipdnn-superbuild-ci.yml`, Linux and Windows, which then
>     configure with `HIPKERNELPROVIDER_ENABLE_ROCKE=ON` and run the build-tree
>     entries (the native unit programs and the Python checks) on runners without
>     a GPU, as the superbuild's own nightly run does.
> - **The hipkernelprovider test shards gate merging** where they run: they are
>   jobs of `therock-multi-arch-ci.yml`, whose `Multi-Arch CI Summary` is a
>   required check of develop (the repository ruleset), and TheRock does not
>   mark them as allowed to fail, so a failed shard fails that check. rocKE's
>   entries join those shards once CI builds rocKE.
> - **No nightly or ASAN TheRock job builds rocKE**
>   ([G13](#72-platform-quality-gaps-question-b)): the nightly workflow and
>   both ASAN workflows (the pull-request presubmit and its nightly) pass no
>   `extra_cmake_options`, so the flag stays off. Everything moved to the
>   comprehensive tier, and the `exhaustive` cohort, runs in no CI job
>   (AICK-3471; building rocKE nightly is AICK-2925), and no pull request gets an
>   ASAN build of rocKE.
> - **The pull-request job tests GPUs on gfx942 (Linux) and gfx110X (Windows)
>   only**, at the pinned TheRock revision
>   ([§5.0.2, Which GPUs run tests](#502-ci-shards-and-rocke-item-sharding)).
>   No pull request tests gfx950 (AICK-3411).
> - **The pre-commit hooks** of the repository root `.pre-commit-config.yaml` run
>   on each pull request: the `rocke-*` hooks, which are rocKE's own checks, and
>   the generic ones (formatting, YAML, large files, bandit).
> - **Byte identity runs locally, not in CI**
>   ([G10](#72-platform-quality-gaps-question-b)). Run it yourself.
> - The `rocke-pending-lanes` hook checks that every test file is assigned to a
>   CI entry (one that the quick or standard tier selects) or has a recorded
>   reason ([§5.4](#54-tests-that-do-not-run-normally-one-registry)); an
>   assigned file runs in the CI shards of its entry's tier.

## 0. Purpose, scope, and the other two docs

**This doc defines the strategy**, validation requirements, and CI replay
procedure. The sibling docs provide the test inventory and general local
testing instructions:

| Doc | Owns | You want it when |
|---|---|---|
| **`TESTING.md`** (this file) | strategy, pre-merge validation, CI replay, what proves what | "how is rocKE tested, and why this way?" |
| [**`platform/tests/README.md`**](platform/tests/README.md) | inventory — what test lives where, exact counts, the CTest target names | "which file covers X? what exactly runs?" |
| [**`platform/dsl_docs/development/testing.md`**](platform/dsl_docs/development/testing.md) | how to run & debug tests locally | "how do I run this / why did it fail?" |

**Scope: the whole rocKE engine** — both the `platform/` tree (core engines, IR,
dispatch) and the `library/` tree (the operation-specific kernel surface). Platform vs.
library is an **emerging modular boundary**; the strategy spans both today and
will evolve to reflect that modularity. Out of scope: `ck4inductor` /
`example/ck_tile/dsl` tests, which drive external packages and live in
`composablekernel/`.

## 1. Two questions: kernel quality and platform quality

rocKE is an **(agentic) kernel-authoring platform**: a DSL and engine that authors
lower into GPU kernels. Every test here serves one of **two distinct quality
questions**, and keeping them separate is the whole point of this document —
conflating them is what produces false confidence and bad coverage decisions.

- **Question A — are the kernels good?** The *artifacts rocKE emits*: are they
  **correct** (right numerics on real hardware) and are they **fast**? This is the
  quality of the product. → [§3](#3-kernel-quality--are-the-kernels-correct-and-fast)
- **Question B — is the authoring platform good?** *rocKE itself* — the DSL,
  engine, IR, dispatch, optimization passes: is it a correct, trustworthy platform
  for authoring kernels (increasingly by agents)? This is the quality of the tool.
  → [§4](#4-platform-quality--is-rocke-a-sound-authoring-platform)

**Why this is hard (the oracle problem).** rocKE's output is LLVM IR / assembly,
not a number you can eyeball. So the first question of any test isn't "did it
pass?" — it's *"how do we even know the right answer?"* In the testing literature
that is the *oracle problem*, and a **test oracle** is whatever mechanism decides
pass/fail. rocKE stacks oracles of differing strength ([§2](#2-how-we-answer-them--the-oracle-types)).

**One structural fact spans both questions:** rocKE ships **two independent
implementations of the same engine** — a **Python engine** and a **C++ engine**
that mirror each other layer-for-layer (see
[`dsl_docs/architecture/engines_and_switching.md`](platform/dsl_docs/architecture/engines_and_switching.md)).
Keeping them equivalent during the migration to C++ is a platform-quality concern
all its own ([§4.3](#43-do-the-two-implementations-agree-the-migration-gate)).

> **Vocabulary bridge.** This doc says *engine* for the product and *the two
> engine implementations* (Python / C++) for its mirrored halves — rocKE is **one
> engine with two implementations**, not two engines. The gate scripts and
> [`dual_backend_unification_rfc.md`](platform/dsl_docs/architecture/dual_backend_unification_rfc.md)
> call the same halves the **dual backend**;
> read "backend" there as "engine implementation." Neither is the per-arch **ISA
> backend** (`Gfx950Backend`, `backend_for(...)`) — a third, unrelated use of the
> word in the code.

## 2. How we answer them — the oracle types

Five kinds of test oracle, in decreasing order of strength. The names are the
standard ones from the testing literature; naming them matters because each proves
something *different*, and conflating them is how false confidence creeps in.

| Oracle type | Question it answers | Mechanism in rocKE | Serves |
|---|---|---|---|
| **Reference oracle** | Is the math correct? | Run on GPU, compare to an independent reference (numpy; the legacy torch references are being removed) | Kernel correctness (A) |
| **Oracle-free (closed-form / property)** | Is the math correct, without a reference implementation? | Run on GPU on inputs whose exact output follows from first principles (e.g. zero-Q attention: uniform probabilities over the legal keys); check the stored bits exactly or against a modeled error bound, and re-run the check under deliberately wrong rules that must be rejected | Kernel correctness (A), on the constructed inputs |
| **Regression / characterization** | Did the output change? | sha256 of canonical IR vs. a pinned baseline | Platform output stability (B) |
| **Differential / pseudo-oracle** | Do the two implementations agree? | **Byte-identity** of emitted IR, Python engine vs C++ engine | Platform equivalence (B) |
| **Implicit oracle** | Did it crash / NaN / hang? | Signal death, non-finite output, timeout | Both A and B |

Two notes that matter:

- **The code's bare word "oracle" is the *reference oracle* row.** When
  [`_emit_common.py`](platform/tests/instances/parity/_emit_common.py) or
  [`fuzz_diff.py`](platform/tests/instances/differential/fuzz_diff.py) say "the
  oracle," they mean the trusted reference implementation — one specific type here,
  not the category. This doc uses the fuller taxonomy; the code's usage is a
  special case of it.
- **Agreement is not correctness.** The differential oracle is a *pseudo-oracle*
  (two implementations checking each other because no cheap true oracle exists).
  Two implementations can agree on a wrong answer. Only the reference oracle and
  the oracle-free checks establish ground truth — and only on real hardware. The
  oracle-free checks trade input generality for independence: they cover only
  the inputs they construct, but there is no reference implementation to share
  a bug with the kernel.

---

## 3. Kernel quality — are the kernels correct and fast?

Question A. The quality of the *artifacts* rocKE emits.

### 3.1 Are the kernels correct?

The **reference oracle**, and the *only* place ground-truth correctness is
established: emit → compile → launch on a **HIP device** → compare to an
independent numpy reference (legacy lanes still compare to torch until their
uses are removed). These lanes are the narrowest and slowest part
of the strategy, require a GPU (legacy lanes skip off-device; required pinned-reference lanes fail), and are where
the strategy's biggest holes live (see
[§7](#7-current-state-vs-target-the-gap-registry-wip)):

- The numeric reference lanes (e.g.
  [`instances/differential/numeric.py`](platform/tests/instances/differential/numeric.py))
  drive kernels on device and check the result within tolerance. Model-glue lanes
  exercise end-to-end kernel wiring for real model shapes.
- **A GPU test of a library kernel reaches it through the dispatcher.** It asks
  the dispatch factory for a real problem's spec and launches that, so it
  checks the kernel users get; pinning knobs on the dispatched spec (the grid, a
  tile, a load form) keeps that. A spec built by hand checks a kernel the shipped
  path may never select.
- **How a GPU numeric test bounds the error.** Hold each output element to its
  own bound, `|out - ref| <= atol + rtol * |ref|` (`Tolerance` and
  `assert_within_tolerance` in `rocke.numeric.compare`). A bound on the
  largest error alone, absolute or as a fraction of the peak, is sized by the
  largest outputs, so a zeroed element, a dropped term or a few-percent scale
  error on a small output passes it. A NaN or infinity never passes. Size the
  bound from the arithmetic, not from a measured run:
  - Outputs that each sum products (a GEMM, a convolution and its gradients):
    `rocke.numeric.tolerance.sum_of_products_tolerance`. It allows the output
    type's rounding, one subnormal step, and the rounding of the partial sums,
    sized per element by the same sum over the products' absolute values.
  - Attention outputs and their LSE: `attention_tolerance` and `LSE_TOLERANCE`
    in `library/tests/_attention_tolerance.py`. The output bound adds room
    relative to each output row's root mean square over the head dimension,
    because a row that averages many keys has small outputs and an error of
    the same size; a fixed absolute part would let a long reduction's outputs
    be several percent wrong.

  These tests use these bounds: the dense gfx942, gfx950 and strict, unified
  LSE, biased tiled 2D and scalar masked-tile attention numerics; the
  convolution wgrad and direct correctness tests and the fp16/bf16 branch of
  the forward one; and the block-scale GEMM tests. The tests that do not yet
  are in G5.
- The pinned SDPA reference lane qualifies old rocKE
  against independent NumPy SDPA offline, then executes old and current rocKE
  on each published architecture using a conservative triangle-inequality
  error budget. The gfx1151/gfx1201 cohorts exercise standalone FP16 WMMA kernels. The gfx1201
  replacement compiles for `gfx12-generic`; gfx1200 uses the same compile target
  but remains qualification-only until its own certificate and archive exist. Required
  executions fail when hardware or qualification is missing. Each published variant's
  cohort is enrolled in installed tests when its qualified bundle is supplied at build time.
  Provider builds enable `ROCKE_INSTALL_TEST_GPU_REFERENCES` by default. Run
  `dvc pull --recursive dnn-providers/hip-kernel-provider/rocke/library/tests/reference_bundles`
  from the repository root before configuring. TheRock already performs this
  DVC download during source preparation. CMake extracts each archive, validates
  every payload hash against its variant's lock, such as
  [`baseline_lock.json`](library/tests/sdpa_reference/architectures/gfx942/dense/baseline_lock.json), and
  installs it under `engines/test_arch_content/rocke/sdpa/<arch>/<variant>/` relative to
  the test root (`bin/hip_kernel_provider/` for provider builds). TheRock captures
  this in the test component and splits it into the matching architecture artifact,
  while the Python harness and trusted locks remain in the generic test artifact.
  Missing or corrupt data fails configuration. For builds that intentionally
  omit all pinned-reference GPU lanes, use `-DROCKE_INSTALL_TEST_GPU_REFERENCES=OFF`.
  Host checks remain installed.
  In rocm-libraries superbuild mode (`ROCM_LIBS_SUPERBUILD=ON`), this option
  defaults to OFF because the superbuild runs build-tree tests rather than the
  installed reference suite. To package the references in a superbuild, fetch
  the bundle and explicitly pass `-DROCKE_INSTALL_TEST_GPU_REFERENCES=ON`.
  Existing build directories retain their cached option value.
  To select a bundle for a pytest run without installing it, pass
  `--rocke-reference-bundle` with `--rocke-reference-operation` and
  `--rocke-reference-arch`, and `--rocke-reference-variant` when the architecture
  enrolls several variants. Use `--rocke-reference-lock` for a candidate lock.
  Normal installed CI omits path overrides and finds the packaged bundle
  automatically. CTest's explicit operation/architecture selection makes the
  suite required, including failure on a missing bundle. Standalone
  platform builds do not enable archive staging by default.
  For source verification, run
  `python library/tests/run_sdpa_reference.py verify --arch gfx942 --bundle <qualified-bundle> --current-root .`
  from the rocKE root with NumPy, HIP, and COMGR; Torch is not required.
  Add `--case <id>` to run only selected cases; that subset run is not a full
  verification. The same CLI's `cases`, `diff`, and `status` commands list an
  architecture's enrolled cases by variant, compare them with a bundle, and
  summarize every variant's publication without a GPU; see the
  [workflow](library/tests/reference_common/docs/gpu-reference-workflow.md#decide-what-must-change).
  The installed GPU suite reuses separate baseline and current worker processes
  across cases. Each case still executes both versions twice and validates its
  outputs independently; worker failures and timeouts fail the test.
  For replacement baselines and coverage changes, follow the
  [authoritative reference workflow](library/tests/reference_common/docs/gpu-reference-workflow.md).
  Architecture enrollments are listed in
  [`architectures/registry.json`](library/tests/sdpa_reference/architectures/registry.json),
  used by Python qualification and verification. CMake publication is separate.
  Each architecture enrolls one variant per kernel family: a source-dispatch
  adapter and, once published, baseline lock under
  `sdpa_reference/architectures/<arch>/<variant>/`, with a separate DVC archive
  `reference_bundles/sdpa/<arch>/<variant>.tar.gz`. gfx942 and gfx950 enroll
  `dense` with their own case lists; gfx1151, gfx1200, and gfx1201 enroll `wmma`
  and share its cohort in `sdpa_reference/implementations/wmma.py`, so editing it
  requires requalifying every published WMMA variant. Each operation owns its
  directory under `reference_bundles/`, and convolution references use
  `reference_bundles/conv/<arch>/<variant>.tar.gz`; each variant can be updated
  independently. Source pytest looks for extracted bundles under
  `reference_bundles/sdpa/<arch>/<variant>/`; the runtime override can select
  another directory. Installed bundles live under
  `engines/test_arch_content/rocke/sdpa/<arch>/<variant>/` relative to the test
  root. The `engines/test_arch_content` spelling is required by TheRock's artifact
  manifest and the hipkernelprovider kpack splitting handler. `arch_content` is
  reserved for runtime content and must not be used for these test references.
  When reference installation is enabled, CMake installs every variant with a
  committed lock under each architecture in
  `platform/cmake/PublishedGpuReferences.cmake`; TheRock splits the payloads by target.
  The operation's architecture registry describes supported qualification cohorts,
  not publication status; that CMake file lists the published architectures, and
  `library/tests/reference_common/artifact.py published` lists their variants.
  Publishing a variant requires its adapter, independently qualified lock,
  retrievable bundle, and, for a new architecture, its publication entry.
  Qualification accepts `--arch` and `--variant` and freezes the shared worker and
  architecture adapters into the new bundle. Existing bundles keep their original
  frozen code.

- The [convolution reference lane](library/tests/conv_reference/docs/conv-test-reference.md) implements the
  same offline qualification and GPU replay workflow for bounded forward cohorts.
  It shares artifact, digest, budget, snapshot, and worker transport code with
  SDPA. Its published bundles are installed by default alongside SDPA's. Verify
  replacement candidates with explicit bundle and lock paths through the
  offline CLI. Both operations use NumPy and ROCm without Torch in CI.
  Optional Torch cross-checking belongs only to offline qualification: CPU Torch
  for convolution, and CPU or ROCm GPU Torch for SDPA.
  Separate gradient tests run the dgrad and wgrad cases in
  `library/tests/conv_reference/gradient_cases.py` on gfx942 and gfx950
  against live NumPy oracles. The [coverage guide](docs/conv-coverage-roadmap.md)
  distinguishes production-selected instances from explicit kernel configurations.

- The [oracle-free attention lane](library/tests/oracle_free/README.md)
  (`rocke_oracle_free_pytest`, standard tier) launches the shipped gfx942 dense
  kernel, at whatever configuration dispatch resolves, on zero-Q inputs whose
  outputs are uniform probabilities over the legal keys. It requires every
  stored bit to equal the correctly rounded closed form (a proven zero-ULP
  result for single-pass dense attention), on GQA causal and sliding-window
  cases, and fails if any one-key or denominator mutation of the mask rule, or a
  head-0 broadcast, goes unrejected. The same entry runs the key-permutation
  relation on unmasked GQA cases: the outputs for K and V permuted together
  must agree with the unpermuted ones within a bound derived from the kernel's
  arithmetic path, and each mutation that breaks the key-value pairing must
  leave that bound in every head. The lane needs NumPy and HIP only; its CPU
  contracts run in `rocke_library_attention_cpu_pytest`.

- **Shipped packs through hipDNN.** The provider's external integration tests
  run each rocKE pack end to end through hipDNN, pinned to its engine
  (`--test-engine hipkernel:<engine>`). A lane is registered only when the
  build ships its engine for its arch, which needs
  `HIPKERNELPROVIDER_ENABLE_ROCKE=ON` (default off): with rocKE off the rocKE
  descriptors are pruned and no lane exists. The tiers come from the
  `hipkernel_*_test_categories_integration.yaml` files of the provider, not from
  rocKE's categories, so these lanes are outside rocKE's registry
  ([§5.4](#54-tests-that-do-not-run-normally-one-registry)) and budgets
  ([Budgets](#budgets)).

  | Pack (engine) | CTest name prefix (one suite per tier) | Tiers | Arch |
  |---|---|---|---|
  | gfx942 attention dense, unified 2D, unified 3D (`hipkernel:Gfx942AttentionDense`, `Gfx942AttentionUnified2D`, `Gfx942AttentionUnified3d`) | `hip-kernel-provider-gfx942-attention-<dense, unified-2d, unified-3d>-external-integration` | quick to full, and ffm-quick | gfx942 |
  | gfx950 attention dense, unified 2D, unified 3D (`hipkernel:Gfx950AttentionDense`, `Gfx950AttentionUnified2D`, `Gfx950AttentionUnified3D`) | `hip-kernel-provider-gfx950-attention-<dense, unified-2d, unified-3d>-external-integration`; dense also has a graph-capture lane (standard to full) | quick to full, and ffm-quick | gfx950 |
  | gfx950 conv forward AOT (`hipkernel:Gfx950ConvFwdAot`) | `hip-kernel-provider-gfx950-conv-fwd-aot-external-integration` | quick (smoke cases only) to full | gfx950 |

  The other rocKE packs (gfx1151 WMMA attention and decode, gfx950 and gfx1250
  conv dgrad AOT) and the gfx950 conv forward AOT seed catalog have no hipDNN
  lane; only the provider's own `hip_kernel_provider_integration_tests` binary
  runs them. The provider's `src/CMakeLists.txt` and
  `src/integration_tests/CMakeLists.txt` register both kinds.

- **Nothing else in this document proves the math is right.** Byte-identity
  ([§4.3](#43-do-the-two-implementations-agree-the-migration-gate)) and golden IR
  ([§4.2](#42-does-the-platforms-output-stay-stable)) are both blind to a
  wrong-but-stable, wrong-but-agreeing kernel.

### Reference input storage

Schema-2 reference bundles contain compiled kernels, the frozen replay runtime,
and qualification metadata, but no input or output tensor files. Tests regenerate
SDPA Q, K, and V using the versioned `numpy-pcg64-normal-f32-v1` recipe: a fresh
PCG64 stream seeded with zero, float32 normal samples in Q/K/V order, followed
by the existing fp16 or round-to-nearest-even bf16 encoding. Each tensor's shape,
dtype, and values must match its qualified digest before either GPU worker runs.
Convolution uses `numpy-pcg64-uniform-f32-conv-v1`: seed-zero PCG64 uniform
samples in [-1, 1), activation then weight order, cast to float32 and encoded
to the case's FP16/BF16 storage. Its input digests are checked in the same way.
A NumPy distribution implementation change that alters those bytes fails the test;
a seed alone is not considered sufficient evidence of reproducibility.

Generated inputs are passed to both isolated workers through a temporary `.npz`
file, which is removed after the comparison, including on worker failure. This
keeps the frozen baseline worker unchanged. Outputs remain temporary as before.
Neither input nor output tensors are included in the DVC archive or installed
reference bundle. Archive validation rejects `.npz` and `.npy` payloads for schema 2.

### 3.2 Are the kernels fast?

Performance is **non-functional** — it answers *"is it fast enough?"*, not *"is it
correct?"* — so it is not a correctness oracle, though its baseline check is a
regression-style comparison.

- **Exists:** `rocke.benchmark.perf` composes a kernel's counters, occupancy and
  timing into one record and compares a run with its baseline by their spread,
  and `library/benchmarks/` holds the sweep drivers. **⚠** This is *not* a sha
  "golden" — a slowdown within the spread passes and a correctness-preserving
  speedup passes.
- Benchmarks run in the benchmarking tier on its own system, never in a CI tier
  ([§5.0.3](#503-choosing-a-tier-and-an-entry-for-a-test)). That tier is only
  partially wired (gap **G8**).

---

## 4. Platform quality — is rocKE a sound authoring platform?

Question B. The quality of *rocKE itself* as the tool authors lower kernels
through. Most of this is host-only and fast (no GPU), which is exactly why it can
be the widest, cheapest part of the suite.

### 4.1 Does the engine do what it claims?

The platform machinery — the parts an author (human or agent) relies on to turn a
spec into correct IR:

- **DSL / optimization passes** — constant folding, unroll, barrier optimization,
  unrolled lowering.
- **Dispatch / selection** — registry, support gates, arch-family routing,
  split-k. Which kernel gets picked for a problem, decided without emitting.
- **Resolvers & heuristics** — e.g. the LDS-budget resolver.
- **SSOT invariants** — the MMA/arch fragment tables in C++ and Python describe
  the same hardware (a differential check across the two tables).
- **Serialize roundtrip** — `deserialize ∘ serialize == id`, a *property* test
  proven per implementation.
- **Emit → build & reentrancy** — instances build across arches; the engine is
  safe to invoke repeatedly in one process.

*Oracles: mostly self-evident assertions and property checks; SSOT is a
differential check across the two tables.*

### 4.2 Does the platform's output stay stable?

The **regression / characterization** oracle. Golden tests pin the canonical IR of
a representative set so an *unintended* change trips a diff. They are tripwires,
not correctness checks — a golden update is legitimate when the change is intended
and reviewed. rocKE keeps goldens at several granularities (representative-IR sha,
per-config anchors, installed-artifact statics), enumerated in
[`platform/tests/README.md`](platform/tests/README.md).

Note the division of labor: golden catches *any* change to emitted IR — including
a change that lands in **both** engine implementations identically, which
byte-identity ([§4.3](#43-do-the-two-implementations-agree-the-migration-gate)) is
blind to. Golden watches *change*; byte-identity watches *divergence*; neither
watches *correctness* (that's [§3.1](#31-are-the-kernels-correct)).

### 4.3 Do the two implementations agree? (the migration gate)

The **differential byte-identity gate** — the single most load-bearing gate in the
project today, and a platform-quality check, not a kernel one. For every parity
*family*, both engine implementations emit the artifact for a given `(spec, arch)`
and the outputs must be **byte-for-byte identical**. The `*_emit.py` / `*_emit.c`
pairs are the two mutually-checking reference sides (the pseudo-oracle); the corpus
spans **both** the [platform](platform/tests/instances/parity) and
[library](library/tests/parity) parity trees. The gate is driven by
[`check_byte_identity.py`](platform/tools/check_byte_identity.py) /
[`run_diff.py`](platform/tests/instances/differential/run_diff.py); its equivalence
contract is documented in
[`dsl_docs/development/engine_parity.md`](platform/dsl_docs/development/engine_parity.md).

**Its purpose is cross-implementation equivalence** — a migration/refactoring
safety net proving the C++ engine has not diverged from the Python engine (the
dual-engine unification). It answers *"have the two implementations drifted
apart?"* and nothing else:

- It is **not** a kernel-correctness test and **not** a kernel-regression test. A
  change that lands in *both* engines identically (e.g. a shared spec or
  fragment-table edit) leaves byte-identity green while changing the emitted code —
  catching that is [§4.2](#42-does-the-platforms-output-stay-stable)'s job;
  catching wrong-but-agreeing math is [§3.1](#31-are-the-kernels-correct)'s job.
- This gate is **migration-scoped by nature**: its role changes once the C++ engine
  fully subsumes the Python one. Until then it is the contract that lets the
  migration proceed safely.

Key semantics:

- **Both-reject is parity.** For an unsupported `(spec, arch)`, *both* engines must
  reject it — counted parity-faithful (`BOTH_REJECTED`), not failure. Divergence
  is: one accepts and one rejects, or both accept with different bytes. A family
  where that is *all* that happened is a different matter: it compared no bytes,
  so it fails as `ALL_REJECTED` rather than passing as green.
- **CRASH is an implicit-oracle signal**, deliberately *not* laundered into
  "both rejected" — a segfault is a real failure the gate surfaces.
- **RANGE_DRIFT** — the two emitters enumerating different config counts is itself
  a parity failure, caught independently of byte content.
- **The gate fails closed.** Every family status is classified as passing or
  failing in one place (`run_diff.py`'s `GATE_PASS` / `GATE_FAIL`); a status in
  neither fails. A run that compared nothing — no families, no configs, or only
  rejections — is a failure, not a green.
- **Property/fuzz generation**
  ([`fuzz_diff.py`](platform/tests/instances/differential/fuzz_diff.py)) feeds the
  differential oracle with generated `(spec, arch)` inputs rather than a fixed list.
- **The HIP-source route has its own identity test.** Both engines also lower a
  kernel to HIP source. [`test_hip_source_identity.py`](platform/tests/instances/differential/test_hip_source_identity.py)
  runs every parity emitter in its `hip-case` mode, which prints, for each
  kernel the Python builder made, its serialization and the Python HIP
  lowering's outcome, taken in the emitter's process; the emitter also requires
  the serialization to read back through the Python parser to the same text.
  The test lowers the serialization with the C++ HIP lowerer: the text must
  match, or both must refuse with the same error type and message. A config
  that fails other than by its builder refusing it fails the test. It runs in
  the developer's differential pytest pass with `rocke_engine`, and in
  installed host CI as the
  `rocke_hip_source_identity` CTest, which lowers through the installed
  `rocke_ir_lower_cli` program (`ROCKE_IR_LOWER_CLI`, one `--hip-batch` run per
  family) because the wheel has no binding. The op-by-op HIP parity files
  (`tests/core/test_hip_lowering_parity.py`, every MMA atom of each target, and
  `tests/core/test_mma_operand_register_type.py`) and the SSA name-scope test
  (`tests/core/test_serialized_ir_name_scopes.py`) all run there the same way,
  as the `rocke_hip_lowering_parity` CTest; the `rocke_pytest_*` parts do not
  collect these files. Both CTests run only their CI shard's share of their
  tests (rocKE item sharding, §5.0.2), and are registered on every platform
  but Windows, whose CI shards run close to their time limit, so CI does not
  compare the MSVC-built engine's HIP output with Python's. `tests/run_all.py`
  supplies the program from a configured build as well, so a developer run
  checks it against the binding.

### 4.4 Is the emitted IR legal? (the toolchain gate)

§4.2 and §4.3 both compare rocKE's output against *another copy of rocKE's
output* — a golden sha, or the other engine. Neither asks the AMDGPU toolchain
whether the IR is valid at all, so an illegal construct that is emitted stably
and by both engines is green in both. The **emitted-IR validity gate**,
[`check_ir_validity.py`](platform/tools/check_ir_validity.py), asks the external
question: it lowers every case in the representative corpus
([`rocke_ir_parity_harness.cases()`](platform/tests/instances/rocke_ir_parity_harness.py),
the same corpus §4.2 hashes) and pushes each module through `clang` to a linked
hsaco. Library families keep their representative cases beside their own golden
(convolution: [`library/tests/test_conv_ir_golden.py`](library/tests/test_conv_ir_golden.py));
`--cases <file>` points this gate, and the arch-domain gate below, at such a
corpus, and [`library/tests/run_all.py`](library/tests/run_all.py) runs both over
every library corpus.

Three design points, each of them load-bearing:

- **The oracle is a LINK, not a verify and not a codegen.** A `declare` for an
  intrinsic that does not exist passes `opt -passes=verify`, *and* passes
  `clang -S` — the backend silently treats the unknown `llvm.*` name as an
  ordinary external function and emits a GOT-relative call. The undefined symbol
  appears only when the relocatable is linked. Stopping anywhere earlier makes
  the gate blind to the whole *fictional-intrinsic* bug class.
- **Every compile is a subprocess.** A backend failure is a
  `report_fatal_error`, not an exception: it takes the process down. Compiling
  in-process (via comgr, which is otherwise faster) means one bad module kills
  the run and emits no report. The isolation is a correctness requirement, and
  it makes the per-module diagnostic free.
- **Only the host's own LLVM flavor can be validated.** Modules lower at any
  flavor, but there is no local compiler for the others; those report
  `UNVALIDATED`, never green. On a host with no LLVM tools at all the gate
  self-skips loudly — pass `--strict` to make that a failure instead.

Failures that are known and owned live in a `KNOWN_BAD` allowlist, same
convention and same rule as `KNOWN_VIOLATIONS` in
[`test_library_layering.py`](library/tests/test_library_layering.py): **it only
shrinks.** An entry that starts compiling is itself reported as a failure, so a
fix cannot leave dead weight behind.

### 4.5 Can this target lower this intrinsic? (the arch-domain gate)

§4.4 asks a compiler. The **arch-domain lane** asks *committed measured data*
instead: `tools/gen_arch_domain.py` probes, per (declaration key, gfx target),
whether that declaration actually links, and commits one JSON column per LLVM
flavor under `platform/python/rocke/core/arch/data/`. Both engines consult it at
their demand chokepoint — `_Lowerer._need` in Python, `rocke_ll_need` in C++ —
on every intrinsic a kernel demands. The C++ engine's copy of the table is
generated from the same columns at build time (`tools/gen_arch_domain_cpp.py`),
so there is one table and no hand-maintained mirror; regenerating a column needs
no other step.

What the lane does with a measured negative is `ROCKE_ARCH_DOMAIN`:

| mode | effect |
|---|---|
| `error` | refuse the lowering with `ArchDomainError` (a `NotImplementedError`), unless the cell is waived; both engines refuse with the same message |
| `warn` (default) | report it as `ArchDomainWarning` and keep lowering |
| `off` | skip the lookup |

Any other value raises in both engines rather than falling back to the
default. On the default `cpp` backend a refusal is raised, never "fallen back"
from: the Python lowerer reads the same table and would refuse the same kernel.
The C++ engine has no warning channel, so on that backend the reports come from
a pass over the IR it emitted, which also checks that it refused what it had to.

**Only a definite negative speaks.** `arch_absent` is the sole negative status.
A flavor with no committed column, an unswept target, a key absent from the
table, and the no-data statuses (`target_unsupported`, `toolchain_crash`,
`toolchain_timeout`, `probe_error`) are all silent — 14% of the llvm20 column is
no-data, and warning on those would train people to ignore the lane.
`name_absent` is deliberately *not* reported: §4.4 already catches a reachable
one with a real diagnostic.

**The escape hatch is one cell.** A row can be measured wrong, and in `error`
mode a wrong `arch_absent` would block every kernel that needs that intrinsic
until the column is fixed. `platform/python/rocke/core/arch/data/arch_domain_waivers.json`
lists waived `(key, arch, flavor)` cells, each with the reason the measurement is
wrong; both engines read it through the same build step as the columns, and a
waived cell is reported instead of refused — never silenced. It is for a wrong
measurement, not a kernel bug: a kernel that demands an intrinsic its target
cannot lower is fixed in the kernel. `ROCKE_ARCH_DOMAIN=warn` reports every
negative instead of stopping at the first, which is a way to diagnose, not to
ship.

The gate, [`check_arch_domain.py`](platform/tools/check_arch_domain.py), lowers
the same corpus §4.4 uses at every committed flavor with the lane in `warn` mode
and goes red on:

- a negative with no waiver: a kernel is demanding an intrinsic its target
  cannot lower;
- a stale waiver: its cell no longer measures negative, so the column was fixed
  and the waiver is deleted in the same change;
- when the `rocke_engine` extension is importable, the C++ engine in `error`
  mode refusing a different set of cases than the Python lowerer would.

This gate and §4.4 overlap on purpose and neither subsumes the other:

- **It needs no toolchain.** Lowering is pure Python and the table is committed
  data, so this gate rules on *every* flavor on any host — where §4.4 can only
  ever rule on the host's own and reports `UNVALIDATED` for the rest.
- **It names the intrinsic.** §4.4 reports whatever the backend chose to say,
  often an unnamed fatal error. This reports `(key, arch, flavor)` plus the
  diagnostic the probe recorded.

### 4.6 Does the toolchain retain the baseline's support?

The warning gate consumes committed measurements; it does not prove that this
host's toolchain retains the recorded support. The existing
`rocke_arch_domain_reproducibility` CTest runs
`tools/gen_arch_domain.py --check` over the full intrinsic/architecture matrix
for the host's LLVM flavor and checks a **monotonic support floor**, not exact
snapshot equality. In CI the entry passes `--rocke-shard-from-gtest-env`, so
each CI shard probes and compares only the declaration keys it owns, and the
toolchain, method and processor checks run on every shard; the shards together
check every key once. A formerly `ok` cell must still be `ok`; becoming unavailable,
crashing, or losing a measurement fails. A probe of an `ok` cell that does not
finish within the probe time limit says the host was slow, not that support was
lost: with no failure besides it, the check is unvalidated, which the entry
reports as a skip (exit 77) naming the cells. More timeouts than
`MAX_TIMED_OUT_WORKING_SHARE` (1 %) of the working cells compared, rounded
down, fail the check instead: the compiler hangs on supported intrinsics, or the
host cannot check the column. Previously accepted processor
names must remain accepted too. Both `ok` and `arch_absent` records require an
accepted processor; flavor-axis negatives and no-data can precede rejection.

Every retained positive must also use the same **effective probe contract**:
return/operand types, operand sources, and actual immediate/literal witnesses.
The generator derives `probe_contracts` from the same operand plan used by single
probes, positive batches, splits, and retries. A new `immarg` cannot turn the
baseline's variable operand into constant zero and still claim an unchanged
question. Canonical names, stripped attributes, and IR formatting are not this
contract; there is no IR, assembly, or HSACO hash comparison here.

A shared canonical column serializer keeps one named contract per line while
leaving ordinary measurement sections pretty-printed. Both generation and
pruning use it; a later tool run must not expand the metadata again. Every new
positive key requires its own evidence-backed contract before comparison, not
just keys present when the metadata was first introduced.

Support gains and unknown-to-unavailable transitions pass and are reported.
Unavailable-to-unknown transitions are reported as degraded measurement, not
support loss; remaining no-data cells are explicitly not qualified. Diagnostic
wording, canonical intrinsic names, and compiler identity do not define support.
Compiler identity is retained and printed as provenance. Invalid probes,
malformed data, missing coverage, and incompatible scope or probe methodology
still fail. This is a real-toolchain gate, not a Python unit test: it owns
external compiler processes, a dedicated timeout and resource policy, and an
explicit environmental CTest skip result.

`--check` never re-blesses the baseline. Reviewed gains must be recorded separately
to protect them from future loss and update the runtime availability table. That
table also controls lowering warnings/refusals, so a baseline update is a product
policy change, not merely a way to make this test pass.

#### Historical positive-probe contract recovery

Comparison-only contracts extend the v1 envelope without changing runtime `Cell`
lookup or the generated C++ availability table. Missing historical positive
contracts fail comparison: recover the original question from the recorded
compiler or auditable matching-source evidence, never infer it from a newer host
or silently fill it with default witnesses.

For a metadata-only recovery:

1. Verify the recorded compiler or matching LLVM source identity and executable
   provenance. Resolve the canonical declaration with that compiler's `opt`.
2. Recover the historical probe builder from version history. Render the resolved
   declaration with both the historical and contract-aware builders, using the
   column's datalayout and original explicit witnesses. Compare complete module
   bytes and check that the derived contract describes that same question,
   including default immediates absent from optional `probe_imm`.
3. Preserve every measurement field, compiler identity and unrelated contract.
   Independently check the recovered record, positive-cell inventory and generated
   runtime-table bytes. Support updates require their own review; metadata
   recovery must not re-bless a loss or invent a measurement.
4. Record the exact source/generator revisions, executable receipts, counts,
   validation results and limitations in the PR description. Attribute compiler
   and CI results to their tested snapshots, not a later untested head.

This establishes a historical probe question, not a replay of the original
compiler installation, a new support measurement or GPU numerical qualification.
Newly measured positives must record their effective contracts from the live
probe plan; they do not authorize guessing missing historical contracts.

#### Execution and test coverage

The gate is registered in both execution environments. A developer build runs
the source tool against the source package data. Provider CI runs a packaged,
test-only copy of the same implementation against the column in the relocated
installed `rocke` package. This follows the library-side test contract: CMake
stages every input, CTest supplies artifact-relative paths, and the test never
configures or reaches back into a source checkout.

The result mapping distinguishes applicability from failure: no clang, no
committed host-flavor column, or a clang/resolved-flavor mismatch skips with a
named reason. A partial or internally inconsistent LLVM installation fails.
Blank or `(unknown)` live clang/opt identities fail before probing, while a
nonblank vendor-reworded banner is not automatically a flavor mismatch. The
complete generated column is validated before either writing or comparing it,
so invalid produced records cannot overwrite an existing reference.
Flavor auto-detection errors, including unavailable COMGR evidence, also remain
failures during this migration.

The probe scheduler preserves exhaustive coverage while avoiding
redundant compiler startup. It batches declaration discovery, preflights each
target once, and combines expected-positive calls per architecture. The
committed artifact schedules those batches but cannot make them pass: every call
must survive compile, link, and target assembly, and a failed batch is bisected
to individual verdicts. Expected-negative cells remain individual and use
explicit operand witnesses. Independent work shares a quota-aware bounded
worker pool, with `--jobs` available for an explicit site override.
Expected crashes and timeouts whose normalized evidence still matches are not
retried; changed evidence, unexpected verdicts, and unclassified outcomes still
receive a contention-free retry.

Generator and compiler-probe units remain source-only in
`platform/tests/tools/test_arch_domain_artifact.py`. Column-structure and
support-policy checks live together in
`platform/tests/tools/test_arch_domain_support.py`, which runs in both source
pytest and the installed `rocke_pytest_runtime_tools` entry in the provider's standard
PR CI tier, using the staged generator in installed artifacts. They read every
column from the imported package, validate its records and filename/flavor
agreement, match its architecture list to the wired architectures, and require
canonical serialization with one contract per line. They also pin recorded
immediate witnesses and the measured `global.load.lds` support boundary. These
checks need no compiler or active-flavor filter. Declaration coverage rejects
stale keys in every column; missing measurements fail for the host flavor and
are reported as skips for other flavors. The synthetic controls check loss-fail,
gain-pass, invalid records, method/metadata guards, effective-probe contracts,
and processor consistency for both gfx942 and gfx950 without a real compiler.
Source-only CLI controls additionally check early live-provenance and
final-document admission in write/check modes. Normal pytest and the
`ROCKE_BACKEND=both` pytest pass do not re-run the compiler sweep. The dedicated
CTest is categorized as standard in both build-tree and installed manifests, so
installed-artifact CI can schedule the reproduction result without adding the
external process sweep to the quick or FFM pytest pools. A named skip is not
support-validation coverage: check the CTest result and reason, especially when the
compiler's major differs from rocKE's resolved flavor or no committed column
exists. Keeping one generator implementation behind two thin registrations
preserves local coverage while avoiding duplicated test logic.

**Kernel-author routing.** Ordinary kernel work does not need a separate focused
run beyond the full pre-merge `tests/run_all.py`; once that runner has configured
and built native tests, its unfiltered CTest phase includes this sweep. Run the
focused CTest while iterating on intrinsic declarations, architecture-domain
data or generation, LLVM discovery/classification, or this test's CMake/install
wiring. A skip confirms orchestration only, not the committed measurements.

---

## 5. Execution tiers & gating

The execution classes below have different selectors and verdicts; **do not
conflate registration, CI enrollment, hardware selection, and a test actually
performing comparisons**:

| Execution class | Environment and oracle | Verdict |
|---|---|---|
| **Developer pre-merge gate** | Unfiltered `run_all.py`: relative-path guard → byte identity → emitted-IR validity → arch-domain warning gate → platform pytest → conditional differential pytest → backend access-width gate → all configured build-tree CTests | Blocking. This is a complete gate, not a fast smoke; differential pytest runs only when `rocke_engine` is importable, and the CTest phase includes the standard-tier arch-domain reproduction sweep once native tests are built. `--only`, `--only-ir`, and `--pytest-target` are focused iteration selectors and do not produce this complete verdict. |
| **Installed host CI** | Selected CTests from the relocated provider artifact, including platform and explicitly enrolled library pytest cohorts | Blocking when selected. Registration alone is not enrollment. |
| **Installed pinned-reference GPU CI** | One independently qualified reference CTest per published operation/architecture pair | Blocking on its matching required lane; missing hardware, qualification, bundle, or comparisons fails. Other processors' entries skip. |
| **Legacy/manual GPU numeric** | Live NumPy/Torch reference tests and diagnostic harnesses not covered by a required pinned lane | Opt-in or capability-skipped; a skip proves no kernel correctness. |
| **Diagnostics and demos** | IR diff/fuzz tools, per-config golden checks, hand-compiled CLIs, and demos | Opt-in and non-gating. |

**Two entrypoints with different environments and selection.** [`run_all.py`](platform/tests/run_all.py) is
the **developer** runner (guard → byte identity → IR validity → arch-domain
warning gate → platform pytest → differential pytest when `rocke_engine` is
importable → backend access-width gate → CTest). **CI does not run
`run_all.py`** — it runs
**ctest** against the installed artifact, after the component script installs
the packaged wheels. Its registered pytest entries include the platform suite
and selected library host/GPU suites. Build-tree C++ test registration is
orchestrated by
[`platform/tests/CMakeLists.txt`](platform/tests/CMakeLists.txt) and owned by its
[concern-specific fragments](platform/tests/README.md#cmake-registration-ownership)
under `platform/tests/cmake/`. Installed Python CTest registration remains in
[`platform/CMakeLists.txt`](platform/CMakeLists.txt), which includes the library
suites' own list, [`library/tests/ctest_lists.cmake`](library/tests/ctest_lists.cmake). The provider's
external test-category YAML and TheRock's tier selection determine which
registered tests actually execute. Check the selected list in the job log or
with CTest's verbose listing. Registration alone does not establish CI coverage.

### 5.0.1 Unit discovery versus explicit resource gates

For every new or migrated host cohort, a `test_*.py` module is a promise that
ordinary pytest discovery is fast. GPU-marked reference-oracle suites are owned
separately by their GPU lane. A host unit module must not hide an exhaustive
product, invoke comgr or an object disassembler, or require a large resource
budget. A marker alone is insufficient because pytest imports modules and
materializes parameters before marker deselection. Existing violations remain
migration debt in G9.

Resource-bound validation lives outside the `test_*.py` pattern. Its target
ownership model has three parts: an explicit component `run_all.py` stage, a
separately named installed CTest with timeout/resource policy, and a provider
category at its cumulative tier. Such a gate pins its case manifest, fails on
zero selected work, checks external prerequisites once, and rejects selection
filters unless the caller explicitly requests a partial diagnostic run. The
developer runner stops before resource-bound stages after a fast-stage failure
by default; `--keep-going` is an explicit request to gather additional failures.

The counted backward synchronization split is the reference implementation:
fast validator/model/mutation contracts remain in source discovery; the
exhaustive IR/LDS matrix and pinned representative compile/final-ISA/resource
subset are explicit source-runner stages and registered installed CTests. The
new CTests start at comprehensive/full, the scheduled tiers, so they add no
work to quick/standard pre-merge and post-merge runs;
[§5.0.2](#502-ci-shards-and-rocke-item-sharding) says which CI jobs run
comprehensive and full today. Fast
counted/resource files remain source-runner coverage rather than expanding the
existing attention CTest. Tests use the loaded compiler
([the test compiler rule](platform/dsl_docs/reference/env_flags.md#compiler-detection-and-provenance)).
The backward resource gate is the one exception left: its thresholds keep the
toolchain they were calibrated on until AICK-3320 unpins it, so on any other
compiler the compiler gate skips every row
([how](platform/tests/README.md#library-unit-and-explicit-host-gates)). Exact installed
CTest names and scopes live in the
[rocKE test inventory](platform/tests/README.md#library-unit-and-explicit-host-gates).

[`library/tests/run_all.py`](library/tests/run_all.py) keeps the default local
lane affordable by collecting once, selecting files that own non-GPU,
non-`exhaustive`, non-`worker_integration`, non-`compiler_integration` items,
and running each selected file
in a fresh process. Real process-lifecycle contracts have their own
comprehensive/full CTest (and remain available in explicit `--exhaustive` source
runs). Host
runs use at most eight workers, further capped by process affinity and cgroup
quota; GPU-inclusive runs default to one. Fresh-process exit releases
module-local kernel/IR caches. The affordable lane has a five-minute default
whole-stage budget covering collection and all file workers; each file also has
an independently reported budget (60 seconds by default, 600 seconds for GPU or
`--exhaustive`). A timeout or outer termination kills the owned POSIX process
group or Windows Job Object so ordinary compiler children cannot outlive the
slot. A POSIX child that deliberately creates a new session leaves that ownership
boundary and is not part of this contract. `--jobs 0` retains one
traditional pytest process for focused debugging and suite-wide outputs. These
local defaults bound pathological work; they are not a general timeout policy
for pytest items, CTest, or outer CI.

The transitional `exhaustive` markers preserve the matrices under
`--exhaustive` while removing them from the affordable execution lane. Pytest
still imports and parameterizes those modules during the manifest collection,
so markers do not close G9; each cohort should eventually move behind a named
non-discovered gate. A compiler gate that skipped its cases off its reference
toolchain reports `INCOMPLETE` with a zero exit status, not plain `GREEN` (the
installed entry reports the same run as a skip); pass `--require-compiler-gate`
on the reference host to make that skip a failure. A broken toolchain fails the
gate in every run.
[`tools/run_checks.py`](tools/run_checks.py) coordinates its existing platform,
parity, pytest, and numeric checks, but does not enroll these new explicit
library gates. Run the library runner directly for their combined source verdict.
The separately registered CTests also support exact-name installed replay and
are enrolled only in comprehensive/full
([§5.0.2](#502-ci-shards-and-rocke-item-sharding) says which CI job runs those
tiers).

**The tree/gating reality (a second axis, orthogonal to the two questions).**
The developer pytest step collects `platform/tests`. The installed platform
pytest entry excludes the staged library tests, which have separate CTest
entries with explicit file lists. The byte-identity corpus also reaches
`library/`. Tests outside these selections need explicit enrollment; neither
their presence in the source tree nor their installation makes them gated.
Coverage gaps in [§7](#7-current-state-vs-target-the-gap-registry-wip) therefore
need to be checked against both registration and the selected CI tier.

**Advisory-wrapper source tests.**
[`library/tests/test_static_analysis_checks.py`](library/tests/test_static_analysis_checks.py)
covers the non-blocking pre-push wrapper in `tools/static_analysis/` (see the
[guide](docs/static-analysis.md)); it runs under `--noconftest`, so it needs no
kernel or GPU fixtures. No CI job runs it: it reads the wrapper and the files git
lists, which the installed test tree has neither of, so it is not part of
installed-artifact CTest, and `library/tests/run_all.py` runs it from a source
checkout (its record in `pending_lanes.py` says so). It does not run the advisory
hooks on PR code or enforce analyzer findings.

Installed library GPU selection includes attention tests, but their Torch and
architecture gates can still skip all numeric execution. The pinned SDPA lane
uses an independently qualified bundle to run its enrolled cases without Torch.
The published convolution lane uses the same workflow for its forward cohort.
Inspect collection and GPU comparison counts separately from host-test passes;
directory coverage alone does not establish GPU correctness.

**Embedded host-test assets.** The rocKE umbrella CMake project, not the
standalone `platform/` project, stages external assets used by installed library
tests. The hipDNN SDPA assets and provider geometry headers are optional and
independent. Missing content preserves the tests' skip behavior; staged SDPA
assets make the installed test require them. The umbrella resolves the asset
repository from `ROCM_LIBRARIES_ROOT`, with a source-relative fallback for an
in-repository build. Standalone platform builds have no external-asset dependency.

**Harness lane bridge.** The differential harness numbers its lanes `L1…L6` (L1
`verify`, L3 `ll` = the byte-identity gate, L5 the golden anchor, L6 numeric). Read
L3 ↔ [§4.3](#43-do-the-two-implementations-agree-the-migration-gate), L5 ↔
[§4.2](#42-does-the-platforms-output-stay-stable), L6 ↔
[§3.1](#31-are-the-kernels-correct).

### 5.0.2 CI shards and rocKE item sharding

Each term below has one meaning in this document:

| Term | Meaning | Who controls it |
|---|---|---|
| **CI shard** | One TheRock test job. It runs one `ctest -L ^<tier>$` invocation in one Test step. | TheRock, through the pinned TheRock revision |
| **Tier** | The CTest label that a CI run selects: quick, standard, comprehensive or full. An entry that `ROCKE_ENGINE_test_categories_external.yaml` matches gets the label of its tier and of all later tiers (`tier_labels` in `shared/ctest/parse_ctest_categories.py`). An entry the YAML does not match keeps only the labels registered for it in CMake. | The labels in `ROCKE_ENGINE_test_categories_external.yaml`; TheRock selects the tier for each run |
| **gtest sharding** | A gtest binary runs only its share of its cases. `GTEST_SHARD_INDEX` (0-based) and `GTEST_TOTAL_SHARDS` select the share. TheRock exports these two variables to every CTest entry. | gtest |
| **ctest striding** | Each CI shard runs every n-th CTest entry (`ctest -I`). TheRock does not use it for hipkernelprovider. | TheRock |
| **rocKE item sharding** | A rocKE pytest entry runs only its share of its pytest items. A stable hash of each item's shard key selects the share. In installed CI, the `rocke.tests.ctest_shard` plugin does this. In developer runs, `ROCKE_TEST_SHARD=i/n` does this in the library tests and in any run that loads the plugin with `-p rocke.tests.ctest_shard`. | rocKE |

**What is split.** TheRock shards hipkernelprovider with gtest sharding only.
Thus each CI shard starts every CTest entry of its tier. In each installed rocKE
pytest entry that uses `_ROCKE_INSTALLED_PYTEST`, the `rocke.tests.ctest_shard`
plugin keeps only the items of this CI shard. Each CI shard collects the whole
entry and runs only its share.

**How items are assigned.** The shard key of an item is its module path plus
its parameter id. An item without parameters uses its node id. A SHA-256 hash
of the key selects the shard. Thus all tests of one parameter set run on the
same CI shard. `ROCKE_TEST_SHARD`,
`library/tests/run_device_shards.py` and the library conftest use the same
rule. The plugin splits the items that remain after `-k`, `-m`, `--deselect`
and the conftest filters. Thus every CI shard divides the same set of items,
and each item runs on exactly one CI shard. On a large entry, the hash spreads
the items about evenly by count, but not by run time: a few heavy parameter
sets can land on one CI shard together. A heavy test declares its rough cost
in seconds with `@pytest.mark.rocke_shard_cost(seconds)`; the keys that carry
a cost are then spread over the CI shards heaviest first, each onto the CI
shard with the least declared cost so far (`rocke.tests.ci_shard.place_keys`).
Keys without a cost keep the hash. Mark only the few groups that unbalance an
entry, with the seconds that `--durations` measures for them on a CI shard:
the worker split below weighs a mark against `UNCOSTED_TEST_SECONDS` for each
test of a key without one, so the size of a mark matters there, not only its
rank. Tests that share costly work by some of
their parameters, such as GPU tests that compile one kernel per value of the
parameters that select it, or rows that check the same inputs against one
memoized reference, say which with
`@pytest.mark.rocke_shard_group(name, ...)`: their key is then the module path
plus the values of those parameters only, so they run on one CI shard, in one
worker, and the work is done once.

**How an entry turns on sharding.** `platform/CMakeLists.txt` defines
`_ROCKE_INSTALLED_PYTEST` as
`python -m pytest -p rocke.tests.ctest_shard --rocke-shard-from-gtest-env -p rocke.tests.collect_named_paths`
(the last plugin makes each process collect only the test files the entry
names: pytest alone collects their whole directory once for each named file);
a build that installs the shared C++ engine beside the package appends
`-p rocke.tests.require_cpp_engine` (the `ROCKE_REQUIRE_CPP_ENGINE` row of
[`platform/AGENTS.md`](platform/AGENTS.md)'s environment table says what it does).
Every installed rocKE pytest entry except the explicit gates is registered
through `rocke_installed_pytest_entry`
([`platform/tests/cmake/InstalledPytestEntry.cmake`](platform/tests/cmake/InstalledPytestEntry.cmake)),
which starts its command with this variable; register each new installed
pytest entry through it. The configure stops with an error when an installed
entry that runs pytest (its command runs `-m pytest`, or its program is
`pytest`) does not start with the variable, or when an explicit gate loads
the plugin. Without the variable, the entry would run all its items on every
CI shard. The explicit gates are listed
in `_ROCKE_EXPLICIT_PYTEST_GATES` in `library/tests/ctest_lists.cmake`; a new
gate goes there too.
The plugin takes the shard from the first source that applies:

1. A non-blank `ROCKE_TEST_SHARD` (`i/n` or `i,j,.../n`, 0-based).
2. `GTEST_SHARD_INDEX` and `GTEST_TOTAL_SHARDS` (0-based), only when the
   command line has `--rocke-shard-from-gtest-env`.
3. No source: every item runs.

The plugin does not read TheRock's 1-based `SHARD_INDEX` and `TOTAL_SHARDS`.
Without the flag, the plugin ignores the gtest variables. Thus exported gtest
variables do not split a developer's pytest run. A child pytest process that a
test starts without the flag is also not split by the gtest variables. When
`ROCKE_TEST_SHARD` is non-blank, the plugin does not read the gtest variables.
Then the header line names only `ROCKE_TEST_SHARD` as the source. A malformed
`ROCKE_TEST_SHARD` is a usage error. With the flag and a blank
`ROCKE_TEST_SHARD`, the gtest pair gives the shard. Then a malformed gtest
value is a usage error. A gtest pair with only one variable set is also a
usage error. On a usage error, pytest stops with exit code 4 before
collection.

**What the log shows.** The plugin prints one header line, for example:

```text
rocke-ctest-shard: 1/4 (GTEST_SHARD_INDEX=1, GTEST_TOTAL_SHARDS=4)
```

When no source applies, the line is `rocke-ctest-shard: off`. The plugin adds
this line to the pytest header. It also prints the line again at the end of
the run, so the line shows with `-q` and `--no-header`. TheRock runs CTest with
`-V`, so the CI log shows these lines also for a passing entry. When a shard
applies, the plugin prints the whole split after the header line at the end of
the run, for example:

```text
rocke-ctest-shard 1/4: split 3/2/4/3 of 12; kept 2
```

The total after `of` is the number of selected items before the split. The
counts before `of` give the items of each shard, and they add up to the total.
`kept` is the count of this shard. The `split ... of ...` part is the same on
every CI shard of one entry. The shard before the colon and `kept` are
different on each CI shard. To prove that no item is lost, compare the
`split ... of ...` part of one entry in the logs of all CI shards. The quick
tier uses one CI shard. There, the header line shows
`0/1 (GTEST_SHARD_INDEX=0, GTEST_TOTAL_SHARDS=1)` and the split line shows
`split N of N; kept N`. An entry that does not load the plugin prints none of
these lines. It runs all its items on every CI shard.

**Exit codes.**

- The selection has items, but none of them falls in this CI shard: the entry
  passes (exit 0). After the split line, the plugin prints
  `rocke-ctest-shard <shard>: no test of this entry falls in this shard; the entry passes`.
- The selection is empty before the split, for example a `-k` or `-m`
  expression that matches no item: pytest exits with 5 on every CI shard. The
  split line shows `of 0; kept 0`.
- A collection or import error: pytest exits with 2 on every CI shard, also on
  a CI shard that gets no items.
- A malformed shard value: exit 4, as above.
- A test path that does not exist: pytest exits with 4 on every CI shard.

The plugin never sets exit code 77. Some entries use 77 as their CTest skip
code when they cannot run on this machine.

**Worker processes within a CI shard.** CTest runs a CI shard's entries one at a
time, so one pytest entry runs on one CPU of the shard's machine. A pytest entry
that takes more than a few seconds of a shard gives `WORKERS` to
`rocke_installed_pytest_entry` when its tests launch kernels in few or none of
them, or when they compile their kernels on the CPU before they launch them (a
GPU entry), which
follows `_ROCKE_INSTALLED_PYTEST` with `_ROCKE_INSTALLED_PYTEST_WORKERS` (`-p
rocke.tests.ctest_workers --rocke-workers`, `platform/CMakeLists.txt`) and the
entry's `WORKER_COUNT`, four when it gives none. The library entries whose
tests spend most of their time on the CPU (`_ROCKE_LIBRARY_CPU_BOUND_WORKER_COUNT`
in `library/tests/ctest_lists.cmake`) give eight on Linux: a gfx942
CI-test-container run with 16 CPUs per shard ran them faster that way, with
the same peak memory of the shard's process tree. CI's own runners let each
entry use far more CPUs, so a pull request's own shard logs confirm the times
there. The
entry's process then starts up to that many pytest workers on its own command line,
each with an equal share of the CPUs the process may use (its own block of them
on Linux, and `OMP_NUM_THREADS` and the like lowered to the share), and exits
with their combined status. Each worker keeps the same items the CI shard keeps,
then its own part of them: the costed keys heaviest first, then the others,
each counted as `UNCOSTED_TEST_SECONDS` (0.2 s) per test, largest first and
then in the order of a hash salted apart from the shard's, each to the worker
with the least cost so far,
so the worker of a heavy key runs fewer of the others. Each item runs in
exactly one worker; since a key's worker depends on the whole selection, each
worker reports a digest of what it selected, and the run fails when two
workers selected different tests. The entry's
log shows each worker's output as it comes, every line prefixed with
`[w<index>]`. The GPU tests of such an entry share the shard's GPU among the
workers. A GPU entry whose tests share a compiled kernel across parameter sets
keys its shards by the parameters that select the kernel
(`rocke_shard_group`, above), so each kernel compiles in one worker. Mark a test `rocke_run_alone` when
another process using the device at the same time can change its result, as when
it needs most of the device's memory or reads the free memory. No worker runs
it: when the CI shard selects such tests, the entry runs them one after another
in one more pytest process, started once every worker has exited, so no other
process of this entry exists meanwhile; its lines are prefixed with `[alone]`.
That process collects only the test files that hold the run-alone tests worker
0 selected, not the whole entry again, and a reported test it does not keep
fails the run. A
run with `--collect-only`, `-x`, `--maxfail`, `--junitxml` or another option
that needs one process runs in one process. The workers of entries that a
parallel `ctest -j` runs at once take their CPU blocks from a rotation the entry
picks from its process id, so they mostly land apart. Why this plugin and not
pytest-xdist:
[`platform/tests/worker_processes_decision.md`](platform/tests/worker_processes_decision.md).

**The explicit gates are never sharded.** `rocke_library_counted_structural_gate`
and `rocke_library_counted_compiler_gate` do not use `_ROCKE_INSTALLED_PYTEST`.
Their command does not load the plugin. The gate conftest stops the session
on a partial run: a non-blank `ROCKE_TEST_SHARD`, a selection filter or a
deselected item. The gate entries set `ROCKE_EXPLICIT_GATE_PARTIAL=0`, so a
partial run is not permitted. A split would stop the gate on every CI shard.
Thus each gate runs whole on every CI shard of its tier.

**Which CI job runs which tier.** TheRock picks the tier of each run
(`_determine_test_type` in its `build_tools/github_actions/configure_multi_arch_ci.py`),
taking the first rule that applies: a `test_filter:<tier>` label, a nightly or
prerelease build, a scheduled run, a diff confined to TheRock CI plumbing, then
any other diff. The rows below follow the TheRock commit that
`therock-multi-arch-ci.yml` and `therock-multi-arch-ci-nightly.yml` pin (their
`@<ref>` workflow refs and `ref:` inputs); re-check them when that pin moves.

| CI job | Runs on | Tier | CI shards | Builds rocKE |
|---|---|---|---|---|
| `therock-multi-arch-ci.yml` | a pull request or push that changes any path outside TheRock CI plumbing (rocKE, the provider, any other source), and a manual dispatch, which has no diff | standard: the pull-request gate | 4 | once the follow-on CI pull request lands (below) |
| `therock-multi-arch-ci.yml` | a pull request or push whose every changed path, docs aside, is TheRock CI plumbing: the `.github/workflows/therock*` workflows, `.github/actions/ci-env/`, the project-discovery and shared CI scripts under `.github/scripts/`, `.github/repos-config.json` or `shared/ctest/` (`EXTERNAL_REPO_CI_PATTERNS` in TheRock's `configure_ci_path_filters.py`) | quick | 1 | once the follow-on CI pull request lands (below) |
| `therock-multi-arch-ci-nightly.yml` | the nightly schedule | comprehensive | 4 | no (below) |
| `hipdnn-superbuild-ci.yml` | a pull request that changes hipDNN or provider files other than docs, and its own nightly schedule | `full`, then entries without a tier label | n/a (one job per OS) | once the follow-on CI pull request lands (below) |

A `test_filter:<tier>` label on the pull request, or in a manual dispatch's
`pr_labels` input, overrides the tier. Which projects a run tests is decided
apart from its tier: hip-kernel-provider is tested when a change touches it or
a project TheRock's consumer graph links to it (such as hipDNN), and a change
to a TheRock CI workflow or shared CI file tests every configured project.
Quick also serves the families TheRock forces to quick (gfx125X, below).

The "Builds rocKE" column follows the workflow files. TheRock keeps its flag
`THEROCK_FLAG_HIPKERNELPROVIDER_ENABLE_ROCKE` off by default; the follow-on CI
pull request makes `therock-multi-arch-ci.yml` pass
`-DTHEROCK_FLAG_HIPKERNELPROVIDER_ENABLE_ROCKE=ON` in the `extra_cmake_options`
of its `external_repo` input. The nightly workflow,
`therock-multi-arch-ci-nightly.yml`, and both ASAN workflows, the pull-request
presubmit `therock-multi-arch-ci-asan.yml` and
`therock-multi-arch-ci-asan-nightly.yml`, pass no `extra_cmake_options`, so
neither the nightly run nor an ASAN run builds rocKE
([G13](#72-platform-quality-gaps-question-b)), and no CI job runs the
comprehensive tier or the `exhaustive` cohort (AICK-3471). The same
pull request makes both jobs of `hipdnn-superbuild-ci.yml` configure with
`-DHIPKERNELPROVIDER_ENABLE_ROCKE=ON` (the provider's default is off,
`dnn-providers/hip-kernel-provider/CMakeLists.txt`). TheRock jobs run the
installed entries of their tier, and the superbuild runs the build-tree entries
(the test binaries and Python checks that `platform/tests/cmake/` and
`library/cpp/tests/` register) on runners without a GPU.

The hipkernelprovider test shards of `therock-multi-arch-ci.yml` gate merging.
The repository ruleset of develop requires the workflow's `Multi-Arch CI
Summary` check; that job waits for the Linux and Windows build-and-test jobs
and fails when any of their jobs fails unless the job may fail
(`workflow_summary.py` in TheRock), and TheRock's test configuration does not
let hipkernelprovider fail (no `expect_failure` entry in its
`fetch_test_configurations.py`). So a failed shard on gfx94X or gfx110X fails a
required check. The superbuild's jobs are not required checks; the `pre-commit`
workflow, which runs the `rocke-*` hooks below, is. The source-tree checks
of a pull request run instead as pre-commit hooks of the
repository root `.pre-commit-config.yaml`, which the `pre-commit.yml` workflow
runs on each pull request to develop that changes rocKE:

- `rocke-library-reach`: platform's imports of the library packages only shrink;
- `rocke-pending-lanes`: every test file is assigned to a CI entry or has a
  recorded reason, no CTest entry without the GPU lock selects a test
  module that marks a test `gpu` (or that imports a GPU launch entry point
  and marks none), and the quick tier keeps to its budgets and runs no GPU
  entry ([Budgets](#budgets));
- `rocke-on-deletion`: runs each rocKE hook that takes no file names for a
  change that only deletes files they read;
- `rocke-compliance`: the files a change adds or edits pass the compliance
  patterns;
- `rocke-compliance-rules`: when the patterns or their scanner change, the
  scanner's tests and a scan of the whole tree;
- `rocke-no-torch`: no new torch use;
- `rocke-toolchain-pins`: no new toolchain pin in test or library code;
- `rocke-arch-table-engine-parity`: the two engines' arch tables agree;
- `rocke-gemm-spec-dict-binding-parity`: the GEMM spec dicts match the engine
  binding;
- `rocke-emitter-pair-parity`: the C and Python emitters agree on HIP text and
  refusals;
- `rocke-emitter-pair-files`: the emitter-pair hook's file pattern takes every
  file its entries read;
- `rocke-native-unit-tests`: builds the platform's native C++ programs and runs
  every build-tree CTest entry labelled `unit`, plus `rocke_arch_data_mirror`;
- `rocke-hook-checks`: the hook tools and the hook config pass their tests.

Each hook runs only when a change touches a file it reads, except
`rocke-on-deletion`, which runs on every change (a git diff when nothing is
deleted). The hooks whose tests configure the platform (`rocke-pending-lanes`,
`rocke-emitter-pair-files`, `rocke-hook-checks`) pass
`--require-build-programs`, so a test that needs `cmake` and `ctest` fails
where either is missing instead of skipping (`platform/tests/conftest.py`).
The tests that list the installed entries share one configure per session,
the `provider_ctest_layout` fixture of the same conftest, which follows that
option too.
The hooks run at every commit after `pre-commit install`;
`pre-commit install --hook-type pre-push` runs them, with every other hook of
the file, at push instead. With a warm build tree, `rocke-pending-lanes` and
`rocke-hook-checks` are the slowest rocKE hooks, and the first build of the
native programs adds to that. CI runs the hooks on each pull request, but checks out
only the directories the pull request touches: a hook runs there only when its
files are checked out, so a change to `.pre-commit-config.yaml` alone runs no
rocKE hook.

**Which GPUs run tests.** The pull-request job, `therock-multi-arch-ci.yml`,
and the nightly job, `therock-multi-arch-ci-nightly.yml`, select these GPU
families; TheRock's family matrix (`amdgpu_family_matrix.py` at the pinned
commit) decides on which triggers each one's tests run. A family's tests
include rocKE's entries only in a job that builds rocKE.

| Family (targets) | Platform | Pull-request job | Nightly job | rocKE entries run in rocm-libraries CI, once CI builds rocKE |
|---|---|---|---|---|
| gfx94X (gfx942) | Linux | yes | yes | pull requests and pushes; the nightly job tests the family without rocKE, which it does not build |
| gfx950 | Linux | yes | yes | none of rocKE's: TheRock tests gfx950 only on its own submodule-bump runs (a temporary hipBLASLt and hipSPARSELt trial tests only their labels on pull requests) |
| gfx125X (gfx1250) | Linux | build only | build only | none, for three reasons: TheRock leaves hipkernelprovider out on gfx125X for a hang (`exclude_family` in its `fetch_test_configurations.py`); the nightly job empties the gfx125X test runner and narrows its test labels to `hip-tests` and `rocrtst`; and TheRock tests the family on nightly runs only, always at the quick tier (`test_type_for_family`) |
| gfx110X (gfx1100-gfx1103) | Windows | yes | no | pull requests, pushes |
| gfx1151 | Windows | no | yes | none: only the nightly job tests it, and that job does not build rocKE |
| gfx90a | Linux | build only | no | none: TheRock tests gfx90a on nightly runs only |

Even with all three gfx125X obstacles removed, no rocKE device test would run
there: rocKE's GPU numeric suites start at standard, and no quick entry runs on
the GPU.

[What CI checks today](#what-ci-checks-today) gives what this means for a pull
request.

**Dependency on TheRock.** Item sharding needs two TheRock behaviours.
TheRock exports `GTEST_SHARD_INDEX` and `GTEST_TOTAL_SHARDS` to every CTest
entry. TheRock also shards hipkernelprovider with gtest sharding only
(`hipkernelprovider` is in `GTEST_ONLY_SHARDING_COMPONENTS` in TheRock's
`test_runner.py`). If TheRock also applies ctest striding to hipkernelprovider,
each entry runs on one CI shard only. That CI shard keeps only its own share of
the items. With n CI shards, only about 1/n of the items then run, and no test
fails. The logs show this problem: the split line of an entry is on one CI
shard only, not on all of them. The CI run audit also catches it: given the
run records of every shard of a lane, `tools/limbo_audit.py --every-shard`
fails on each test that every shard left to another shard
([§5.4](#54-tests-that-do-not-run-normally-one-registry)).

**Run one CI shard locally.** From a provider install, with the rocKE wheels
installed in the `python` on `PATH`:

```bash
GTEST_SHARD_INDEX=1 GTEST_TOTAL_SHARDS=4 \
  ctest --test-dir <install>/bin/hip_kernel_provider -V -R '^rocke_library_sdpa_pytest$'
```

From a source checkout, in `platform/`:

```bash
PYTHONPATH=python ROCKE_TEST_SHARD=1/4 \
  python -m pytest -p rocke.tests.ctest_shard tests/core -m "not integration" -v
```

Run each shard index of the same total, and compare the split lines.
An installed tree and a source checkout collect slightly different tests. Only
the installed tree has the hipDNN golden-bundle cases, and some source tests do
not install. Thus the split total of an entry can differ between the two trees.
A test in both trees has the same id and lands on the same shard.
The tests of the plugin, `platform/tests/test_ctest_shard.py`, run in their own
installed entry, `rocke_ctest_shard_pytest`, in the standard tier.

**The `rocke` package must be importable.** Each installed pytest entry,
except the gates, loads `rocke.tests.ctest_shard` before it collects. If the
`python` on `PATH` cannot import `rocke`, the entry fails before it runs a
test. A provider install puts the `rocke` package in the CTest directory.
CTest starts each entry in that directory, and `python -m` puts that directory
first on `sys.path`. A standalone install puts the package in `site-packages`,
outside the CTest directory. There, entries that put only `tests/library` on
`PYTHONPATH` need `rocke` installed in the `python` on `PATH`. Examples are
`rocke_library_attention_pytest` and the
`rocke_<operation>_reference_unit_pytest` entries.

### 5.0.3 Choosing a tier and an entry for a test

**Adding a test.** Each step's rule lives in the section it links to.

1. Place it: the cheapest level that proves the claim, a tier and an existing
   CTest entry (this section), or a registry record with its lane, a live
   ticket and an expiry ([§5.4](#54-tests-that-do-not-run-normally-one-registry)).
2. No torch ([§6](#6-invariants--contracts)).
3. Make it prove its claim: against an independent reference, not the kernel
   or spec under test ([§3.1](#31-are-the-kernels-correct)), and failing on a
   planted bug ("Make the test prove the claim", below).
4. Reach a library kernel through the dispatcher
   ([§3.1](#31-are-the-kernels-correct)).
5. A test for a target nobody has run it on ships disabled, with a record
   ([§5.4](#54-tests-that-do-not-run-normally-one-registry)).
6. When the test grows an entry, re-record the entry's time ([Budgets](#budgets)).
7. Run the pre-commit hooks ([What CI checks today](#what-ci-checks-today)).

A test that no CTest entry runs does not run in CI, so choosing its place is
part of writing it. [§5.0.1](#501-unit-discovery-versus-explicit-resource-gates)
and [§5.0.2](#502-ci-shards-and-rocke-item-sharding) say how tests are
discovered, gated and split; this section says where a new or moved test goes.
The owners of the hip-kernel-provider test tiers set this policy; change this
section with it.

**The tiers.** This table is the one definition of each tier; every other
description of the tiers points here. The budgets themselves are in
[Budgets](#budgets).

| Tier | What passing proves | What belongs there | What does not | Budget (rocKE's share) |
|---|---|---|---|---|
| quick | rocKE compiled, packaged and imports, and one trivial thing runs end to end. It does not prove that rocKE works. | Unit tests and the most basic enablement checks. | Coverage of any kind: goldens, parity, GPU numeric and reference suites, sweeps. | Q1 for the tier, Q2 per item; no GPU entry outside its allowlist |
| standard | The change keeps rocKE correct on the regular cases. It is the pre-merge tier, for every pull request that touches the provider. | Regular cases: unit suites at full breadth, goldens and byte stability, parity, GPU numeric checks and pinned references. New tests go here by default. | Exhaustive matrices and heavy resource gates. | S4 per CI shard |
| comprehensive, full | The exhaustive and heavy cases still pass. Scheduled runs only; no CI job runs them today ([§5.0.2](#502-ci-shards-and-rocke-item-sharding)). | Exhaustive sweeps and explicit resource gates; say in the pull request which job runs the entry. | Anything a pull request must pass; a test moved there only to make room. | None set |
| benchmarks | Nothing in CI: never in any tier above. | Timing, throughput and performance-baseline checks, run separately on a dedicated benchmarking system. | Correctness checks, which take a CI tier. | Not a CI budget |

**Why quick stays tiny.** Quick is the fast check that a build works: that
rocKE compiled, packaged, imports and runs one trivial thing end to end. Being
that small, it can also be used to bring up simulators, new hardware or new CI
environments.

**The quick rule.** Quick is for unit tests and the most basic enablement
checks only: did it build, package, import and run one trivial thing. It is not
where coverage goes. rocKE's whole quick share is capped (Q1), and it holds no
GPU numeric or reference test. New tests go to standard by default. Adding to
quick needs a reason stated in the pull request and must stay within budget;
the checks fail a quick entry that is over its budgets or uses the GPU
([Budgets](#budgets)).

A pull request runs standard (quick when its diff is only TheRock CI plumbing);
no scheduled job runs comprehensive yet
([G13](#72-platform-quality-gaps-question-b)). Which job runs which tier is in
[§5.0.2](#502-ci-shards-and-rocke-item-sharding).

**Test at the cheapest level that proves the claim.** Go up a level only for
what the level below cannot see.

| Level | Proves | Default tier |
|---|---|---|
| 1. Host unit and contract | A spec rule, a pure function, a typed refusal | standard |
| 2. IR structure | The emitted IR has the claimed shape | standard |
| 3. Golden | The Python engine's output bytes are stable | standard, as a case in the existing golden corpus |
| 4. Installed artifact | The installed tree imports and packages | quick for the import smoke and the engine-modules check; otherwise standard |
| 5. GPU numeric | A kernel computes the right result | standard, including each published operation's pinned reference lane |
| 6. Explicit resource gate | An exhaustive matrix, a compiler or resource qualification | comprehensive or full (see below) |

**Make the test prove the claim.** Each new refusal has a test that asserts the
error's type and message. A claim people rely on has a test that fails if the
claim is false: assert the property claimed (the `align N` of a load, not only
its vector type). Use real inputs, not stubs. A test that would still pass with a
bug planted in the code it covers proves nothing: an assertion that cannot fail,
a sweep whose every case can skip, an empty parametrization. A one-time claim (a
measurement, "IR unchanged") needs evidence in the PR instead. Drop a claim you
can't back.

The golden entries lower with the Python engine only. The byte-identity
gate over the kernel families runs in `tests/run_all.py`, through
`tools/check_byte_identity.py`
([§4.3](#43-do-the-two-implementations-agree-the-migration-gate)), and in no CTest
entry (⚠ [G10](#72-platform-quality-gaps-question-b)).

**The quick entries.** The `quick` category of
`ROCKE_ENGINE_test_categories_external.yaml` lists them, and only that list puts
an entry in quick: no registration carries the quick label itself. The
`ffm-quick` category is a YAML alias of that list, so a run that selects
ffm-quick runs exactly the quick entries. Quick runs unsplit on one CI shard.
The import smoke, `rocke_python_import_smoke`, which
builds one GEMM kernel and lowers it to LLVM IR, is its one end-to-end check, and
`rocke_engine_modules_check` checks that the engine pieces the build made are
packaged (not registered on Windows, where provider builds make no C++ engine).
Both run on the host: launching a kernel would take several seconds of
Q1, and the standard tier's GPU checks launch kernels. A quick entry registered
as GPU work (the `gpu` label or the `rocke_gpu` lock) needs
`GPU_ENTRY_ALLOWLIST` in
[`tools/check_entry_times.py`](tools/check_entry_times.py) to name it with its
reason; only the one end-to-end check may be there.

**Which standard entries split across the CI shards.** Only entries whose
command starts with `_ROCKE_INSTALLED_PYTEST`, and the runners that take their
share under `--rocke-shard-from-gtest-env`, are split over the CI shards item by
item; every other entry runs whole on every CI shard
([§5.0.2](#502-ci-shards-and-rocke-item-sharding)).

**Benchmarks.** A benchmark's verdict is a time, a throughput or a comparison
with a performance baseline, so it is never a CTest entry. A host test of the
benchmark tooling checks correctness and takes a CI tier like any other test.

| Test | Placement |
|---|---|
| A host test of the benchmark tooling, such as `platform/tests/benchmark/test_occupancy_targets.py` (the occupancy model of `rocke.benchmark.perf`); it times nothing | A CI tier, as any host test. |
| Anti-example: a CTest entry that runs a kernel sweep and fails when a kernel is slower than its baseline | Its verdict is a time: it belongs in the benchmarking tier, not in CI. |

**Where a new file lands.** The platform pytest parts (`rocke_pytest_<part>`),
the tiling entries and the library unit, IR and GPU numeric suites start at
standard. A new file under `platform/tests`, under the tiling tests, or under
`library/tests/dispatch/attention/` or `library/tests/sdpa/` joins one of them
with no edit if it is installed and its entry's filters select it, so it runs in
standard. The `rocke_pytest_<part>` entries deselect `integration`-marked tests,
which run only in `tests/run_all.py`; tiling `visualization/` tests that use no
GPU fixture run in the comprehensive `rocke_tiling_visualization_pytest`, which
no CI job runs today; and only the golden check of
`platform/tests/instances/differential/` is installed, so a new test file there
runs only in `tests/run_all.py`.
`rocke_library_attention_pytest` and `rocke_library_sdpa_pytest` collect the two
library directories whole. Another library file runs once it is added to an
entry's file list.
A test that needs an entry of its own, such as one that starts child pytest or
CTest processes, gets a standard entry modeled on `rocke_ctest_shard_pytest` in
`platform/CMakeLists.txt`:

- register it through `rocke_installed_pytest_entry`, as
  [§5.0.2](#502-ci-shards-and-rocke-item-sharding) requires;
- list it under `python-standard` in `ROCKE_ENGINE_test_categories_external.yaml`,
  which gives it the labels of standard and every later tier; leave the
  name patterns of the pinned reference lanes (`*_reference_unit_pytest`,
  `*_gpu_gfx<target>_pytest`) to those lanes and the `rocke_pytest_` prefix to
  the platform parts;
- keep its files out of the shared entries: for `platform/tests`, `list(APPEND)`
  the file to `_ROCKE_PLATFORM_PYTEST_IGNORE_<part>`; for the two library
  directories, add an `--ignore` for the file to its entry in
  `library/tests/ctest_lists.cmake`. The tiling entries split only by directory
  and the `gpu` marker, so moving a tiling file to its own entry needs a CMake
  change.

A quick addition is a unit test or a basic enablement check that the tier table
admits, with its reason stated in the pull request. It goes in its own entry
under the `quick` category; each of its items stays within Q2, and the change
adds at most Q3 to quick.

**Place a test so that sharding can split it.**

1. Prefer an existing sharded entry of the right tier: each new entry adds its
   start-up and collection time to every CI shard.
2. Avoid non-pytest entries (binaries, scripts): they run whole on every CI
   shard. Keep a new one within S3.
3. Keep each shard key within S1. A key gets heavy when one item loops over
   every case, or when many tests of a module share one slow parameter id.
   Parameterize per case, so a sweep is many small keys, not one large one. A
   module fixture is paid on every CI shard that gets an item of the module.
4. Give a new entry the CTest `TIMEOUT` of its class (quick, cpu, toolchain,
   gpu, or scheduled for a toolchain or GPU entry only the comprehensive tier
   runs) from
   [`platform/tests/cmake/TestTimeouts.cmake`](platform/tests/cmake/TestTimeouts.cmake),
   which says what each class covers and why the limit is not tuned per entry;
   `platform/tests/test_engine_linkage.py` fails an entry with no `TIMEOUT` or
   with any value that file does not set. Each limit is at most the cap of the
   cheapest CI tier whose entries take it, twice the tier's budget: 60 s for
   quick (2 x Q1) and 1080 s for standard (2 x S4), so a hang ends its entry,
   named in the CI log, well inside the 30-minute step. The comprehensive tier
   has no budget yet, and so no cap. Set the entry's pytest `--timeout`
   from measured time with the headroom of S2. A GPU pytest entry gives
   `rocke_installed_pytest_entry` the `GPU` option, which ends its command
   with `_ROCKE_INSTALLED_PYTEST_GPU_TEST_LIMIT`, or, with a lower
   `--timeout=<seconds>` of its own in `ARGUMENTS`, `GPU_OWN_TEST_LIMIT`, which
   ends it with the GPU test policy alone (`platform/CMakeLists.txt` says why);
   either takes the GPU resource lock.

**Keep a slow test inside its limits.** The budgets below and the limits of
every lane that runs a test (pytest `--timeout`, CTest `TIMEOUT`, any
child-process timeout) hold on the slowest runner the test is enabled for, not
on a workstation, with the headroom of S2; make the test cheaper rather than
raise any limit. When a test is slow or near a limit:

1. Measure where its time goes (interpreter and imports, runtime start-up,
   lowering, compile, launch) before changing it.
2. Remove the cost at its root: do expensive work once (compile once, share
   code objects or a cache, one process per group of tests where isolation
   allows), keep child processes light, and avoid heavy imports.
3. Only when that is not enough, split the test into smaller tests or entries.

Enable a test on a target only after it has passed there within the stock
limits.

**Measure before you choose.** In `platform/`, the setup, call and teardown
times of a file's items (`-q` hides those under 5 ms), and its split over 4 CI
shards:

```bash
PYTHONPATH=python python -m pytest tests/dispatch/dispatch_tests/core/test_example_parity.py \
  --durations=0 -q
PYTHONPATH=python ROCKE_TEST_SHARD=1/4 python -m pytest -p rocke.tests.ctest_shard \
  tests/dispatch/dispatch_tests/core/test_example_parity.py --collect-only -q
```

Run each shard index from 0 to 3; in `library/`, use
`PYTHONPATH=../platform/python`. Sum an item's setup, call and teardown, and
sum the items that share a shard key, as they run on the same shard. For Q3 and
S2, time each affected entry whole, before and after the change, from a provider
install: `ctest --test-dir <install>/bin/hip_kernel_provider -R '^<entry>$'`.
For GC1, time the new golden case alone, at every LLVM flavor the golden entries
check. After the first CI run, check the entry's time and split lines in the CI
log.

**Examples.**

| Test | Placement |
|---|---|
| A typed refusal of an invalid spec of a shipped family, well under a second | The family's existing entry, which runs in standard. |
| An IR check of every tile of a family, tens of seconds in total | One case per tile, in a standard entry; never quick. |
| A test that starts child pytest or CTest processes | Its own standard entry, as `rocke_ctest_shard_pytest`. |
| Anti-example: an AOT packaging entry registered as plain `python -m pytest`, listed in quick, with items of up to a minute or more | It runs whole on every CI shard and in every quick run. Register it through `rocke_installed_pytest_entry`, split the heavy items, tier it standard. |
| Anti-example: one item that compiles every tile of a family | One key that one shard carries whole. Parameterize per tile. |

#### Budgets

Times are wall time on a CI runner, as the CI log shows it; the Test step of a
CI shard has a 30-minute limit. Q1, Q2 and S4 are checked (below the table).
The other budgets are proposed, pending agreement with the owners of the
hip-kernel-provider test tiers, and no check holds them; change them here only.

| Id | Budget | Value | Why |
|---|---|---|---|
| Q1 | rocKE's share of the quick shard | 30 s | The whole quick shard, of every project in it, targets 5 min; rocKE is one of many, so its share stays a small fraction. Checked. |
| Q2 | One item in a quick entry | 2 s | One slow item takes a large share of Q1. Checked: a pytest test, or the whole run of a non-pytest entry. |
| Q3 | A new quick entry, or what one change adds to quick | 5 s | A sixth of Q1; every entry also pays start-up and collection. |
| GC1 | One new golden case, over all golden entries and LLVM flavors | 0.25 s | `rocke_golden_static`, `rocke_differential_golden_ll` and `rocke_differential_golden_canonical` split across CI shards under `--rocke-shard-from-gtest-env` (by case and by family). `rocke_arch_domain_reproducibility` (standard) splits its declaration keys the same way; its toolchain, method and processor checks run on every shard. `rocke_optimization_barrier_hip_pair` splits its HIP emitter configurations and its range-boundary check the same way. |
| S1 | One shard key in a sharded entry | 30 s | A key runs whole on one shard; this is half of the 60 s per-item `--timeout` of the `rocke_pytest_<part>` and tiling entries. In an entry with a lower `--timeout` (several library entries use 30 s), S2 holds each item to half of it. |
| S2 | Limit headroom | The slowest item under half its pytest `--timeout`; the entry's longest run, which is its unsplit run if the entry is in quick, under half its CTest `TIMEOUT` | The worst case stays under half of each limit. The CTest `TIMEOUT` is its class's limit, so an entry near half of it gets cheaper or splits; the limit does not move. |
| S3 | A new non-pytest entry in quick or standard | 1 s | It runs whole on every CI shard unless it takes its share under `--rocke-shard-from-gtest-env`. The golden entries and `rocke_optimization_barrier_hip_pair` are existing exceptions: each splits across the CI shards that way. |
| S4 | rocKE's share of each standard shard | 540 s | Under a third of the 30-minute step; the rest of the step is left to the provider's other tests. Checked for the slowest shard, not the average. |

[`tools/check_entry_times.py`](tools/check_entry_times.py) enforces Q1, Q2, S4,
quick's GPU rule and the tier caps on CTest `TIMEOUT` (its `CI_TIERS` holds
the same values), and the standard-tier CTest entry `rocke_entry_time_check`
runs its `check`. The time
rules judge the installed entries, which CI runs. It projects every shard from
the times in `tools/entry_times.json` (one column per operating system) and the
live CTest registration. It places the cases of each split entry
as CI does: it collects a pytest entry's tests, and every other split runner
(the non-pytest entries of GC1 and S3) lists its cases under
`--rocke-list-shard-keys` (`rocke.tests.ci_shard.LIST_KEYS_FLAG`, which
`add_shard_argument` gives a runner with its shard flag). It places their shard
keys by their `rocke_shard_cost` marks and the hash, and spreads each shard's
keys over the entry's workers. So heavy keys that the hash puts on one shard
show on that shard. It fails when:

- one entry alone is over its tier's budget on a shard;
- any shard is over its limit: the budget, or the ceiling `entry_times.json`
  records for a tier already over budget. A ceiling only goes down
  (`lower-ceiling`), and one at or below its tier's budget holds nothing and
  fails the check until it is removed;
- an entry that quick or standard runs has no recorded time (a new entry, or
  one whose time was removed), so no entry counts as 0 s;
- a quick entry may have an item over Q2 (a quick pytest entry over Q2 as a
  whole needs its test times, recorded from a log of a run with pytest's
  `--durations` report);
- a quick entry uses the GPU outside its allowlist;
- an entry's CTest `TIMEOUT` is over the cap of a tier that runs it, twice the
  tier's budget (60 s quick, 1080 s standard; `TIMEOUT_CAP_FACTOR`);
- the column's `sources` misdescribe its times: each timed entry sits under
  exactly one source, the description of the run that measured it;
- a collected split entry selects more cases than its recorded time covers
  (the column's `test_counts`; the check lists the cases of split entries only,
  so an unsplit entry's growth is not judged). The projection divides an
  entry's recorded time over its shards, so cases added to an entry would not
  move it: the grown entry fails until its time is re-recorded from a run of its
  current cases. An entry without a recorded count (a column recorded before
  counts existed, an unsplit runner that is not pytest, or a pytest entry whose
  logs hold no whole run) is named as not judged and fails nothing. A build
  that makes the C++ engine's Python modules (`ROCKE_BUILD_PYBIND` on) passes
  `--build-makes-engine-modules`: CI's build does not make them, so there
  entries select tests CI does not run, and the check says growth is not
  judged instead of comparing their counts with CI's.

It also prints the comprehensive tier's projection per shard against the 1800 s
step and names the comprehensive entries with no time; that line fails nothing
until the tier has a budget.

`check_entry_times.py record --column <os> --source "<what these runs are>"
LOG...` records times from `ctest -V` logs and moves each recorded entry under
its `--source` text in the column's `sources`. With each entry's time it
records the cases that time covers, its `test_counts`: for a pytest entry, the
tests every process of every shard of a whole run reports in its summary line
(passed, failed, skipped, xfailed, xpassed, errors), added up; for a split
runner that is not pytest, the cases its split line says the run splits; `--entry <name>` records only the
named entries, so an entry that outgrew its time is re-recorded alone. It
refuses a time below half of the entry's previous time (by at least 1 s) and
writes nothing, since a run that skipped most of an entry's tests still passes;
pass `--accept-drops` when the entry really got cheaper. `check_entry_times.py
prune` drops the times of entries no longer registered. The tool's docstring
gives the `check`, `record`, `prune` and `lower-ceiling` commands.

A new entry gets its first time before it lands: run the installed entry with
`ctest -V -R '^<entry>$'` in `<install>/bin/hip_kernel_provider` and record that
log, with a `--source` that says it is a local run; then re-record it from a
CI log once one exists. An entry with no Windows time yet is left out of the
Windows registration: `platform/tests/cmake/WindowsUntimedEntries.cmake` lists
those entries. A Windows host configured with
`-DROCKE_REGISTER_WINDOWS_UNTIMED_ENTRIES=ON` registers them, so it can run one
and record its first Windows time as above; the entry is then removed from the
list, and a Windows CI log re-records its time.

The check needs a provider install on the operating system it judges, because
the tier labels and the tests it collects exist only there; run
`ctest -R '^rocke_entry_time_check$'` in `<install>/bin/hip_kernel_provider`.
The `rocke-pending-lanes` pre-commit hook runs
`platform/tests/tools/test_quick_tier.py` for every change to rocKE or its
categories. It configures each operating system's registration (on a Linux
host, the Windows one with `-DWIN32=ON`) and judges that system's column against
it: every entry that quick or standard runs has a time, quick keeps to its
budgets and item budget, and no entry of either tier, installed or build tree,
has a CTest `TIMEOUT` over the tier's cap. So a new standard entry fails the
hook, not only CI, until its time is recorded. A column's known failures are
listed in the test's `_KNOWN_GAPS`, empty in both columns today; a new gap
fails, and so does a listed one that has been fixed.
The test also refuses a GPU entry among the build-tree quick entries.

**GPU tests.** A test that launches GPU work (device memory, a code object or a
kernel launch) carries the `gpu` mark. The host CTest entries deselect it, and
only a GPU entry runs it: a GPU entry takes the CTest resource lock `rocke_gpu`,
so a parallel `ctest -j` never runs two of them at once on the one GPU.
`platform/tests/tools/test_gpu_work_placement.py` refuses an entry without the
lock that selects a module marking a test `gpu`, or one importing a GPU launch
entry point with no test marked; its docstring says what it does not see. A GPU pytest entry limits each test to 120 s
(`ROCKE_TEST_ITEM_TIMEOUT_GPU` in `platform/tests/cmake/TestTimeouts.cmake`),
or to its own lower `--timeout`. A test slower than half of that declares its
slowest measured CI time with `@pytest.mark.rocke_measured_seconds(seconds)`,
which raises that test's limit alone to twice the time
(`rocke.tests.item_time_limit`). The `rocke_pytest_<part>` entries load the
same plugin with their 60 s per-test limit, so the mark works in every platform
pytest entry, not only the GPU ones. Every GPU pytest entry also loads
`rocke.tests.require_gpu`, which fails a run that finds no GPU (its docstring
says why). Where the build installs the shared C++ engine beside the package,
every GPU pytest entry also loads `rocke.tests.differential_engines`, which
sets `ROCKE_BACKEND=both`: its tests run the kernels the Python engine builds,
which the provider ships, and each lowering fails when the C++ engine's output
differs.

#### Which engine lowers an installed entry's kernels

In a build that installs the shared C++ engine (`librocke`) beside the
package, as the Linux provider build does:

| Installed entries | Engine |
|---|---|
| GPU pytest entries | Both: `rocke.tests.differential_engines` sets `ROCKE_BACKEND=both`, so each lowering runs both engines, fails when they differ, and returns the Python engine's kernel, which the provider ships |
| The other pytest entries, except the explicit gates | The C++ engine, the package default, in strict mode (`rocke.tests.require_cpp_engine`): a missing or broken engine fails instead of falling back to the Python engine |
| The explicit gates (`rocke_library_counted_structural_gate`, `rocke_library_counted_compiler_gate`) | The C++ engine, the package default, not in strict mode: they load no plugin, so a missing engine falls back to the Python engine |
| The golden entries (`rocke_golden_static`, `rocke_differential_golden_ll`, `rocke_differential_golden_canonical`) | The Python engine only |
| The import smoke (`rocke_python_import_smoke`) | The Python engine, then the C++ engine on the same kernel, which must give the same bytes |
| The pinned reference lanes, and any test or kernel entry that passes `backend="python"` | The Python engine only: an explicit backend outranks `ROCKE_BACKEND` |

To review where a test lives (level, tier, entry, shard keys, budgets), use the
checklist in [`agents/team_members/test_architect.md`](agents/team_members/test_architect.md).

### 5.1 Before merging: source backends and installed CI

Run both lanes below when changing backend selection, rejection tests, test
dependencies, or packaging. A source-tree pytest pass does not validate the
installed test artifact. `run_all.py` builds native code and can expose a binding
that the CI test environment does not have.

#### 5.1.1 Source backend matrix

Use a fresh virtualenv outside the platform tree. Install the test requirements
from the CI job's TheRock revision; keep Torch out of the minimal lane. Build a
fresh shared engine (the `rocke_shared` target, `ROCKE_BUILD_SHARED_ENGINE=ON`)
for the engine-present rows. Run each row in a separate process, with
`PYTHONPATH` containing the platform Python root and, only where indicated,
`ROCKE_ONLINE_LIB` naming the built `librocke` (`ROCKE_ONLINE_LIB=none` for the
engine-absent row).

| Lane | `ROCKE_BACKEND` | `ROCKE_CPP_STRICT` | Shared engine (`librocke`) found? | Rejection observed by the caller |
|---|---|---|---|---|
| Default installed fallback | unset | unset | No | Python exception after the C++ engine is not found |
| Explicit Python | `python` | unset | Either | Python exception |
| Permissive C++ | `cpp` | `0` | Yes | Python exception after native rejection |
| Strict C++ | `cpp` | `1` | Yes | Native exception; fallback is an error |
| Differential | `both` | `1` | Yes | Python runs first; its rejection prevents a native comparison |

On Linux, direct source pytest runs need a matching engine archive for the native
compiler-detection fixture. Build it once outside the source tree and set
`ROCKE_TEST_ENGINE_ARCHIVE` to its absolute path before the commands below:

```bash
cmake -S . -B "$TMPDIR/engine" -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF -DROCKE_BUILD_PYBIND=OFF -DROCKE_INSTALL_TESTS=OFF
cmake --build "$TMPDIR/engine" --target rocke_core --parallel 2
export ROCKE_TEST_ENGINE_ARCHIVE="$TMPDIR/engine/librocke_core.a"
```

Use an absolute, unique `TMPDIR` as described below. With a multi-config generator,
select `--config Release` and use `engine/Release/librocke_core.a`. The developer
runner supplies an archive from its build root to both pytest passes automatically;
an explicit archive override takes precedence. Installed tests use the packaged
archive beside the detector module. Missing or invalid explicit archives fail.
Without either archive, standalone source tests build the engine in their fixture
setup, which counts toward the per-test timeout; prebuilding keeps that work outside
the documented `--timeout=60` run.

For rejection-contract changes, run these affected modules from `platform/` under
every row, then the complete platform pytest suite in the default missing-binding
lane:

```text
python -m pytest tests/test_rocke.py tests/core/test_gfx1250_scaled_wmma.py tests/core/test_storage.py -q -rs
python -m pytest tests -v -rs --timeout=60
```

Verify imports before each lane: print `rocke.__file__`, and use
`rocke.core.native_engine.native_lowering_available()` to check the engine's
absence; in the native lanes print `native_engine.loaded_shared_engine_path()`
after it. Clear inherited backend,
fixture, and runtime overrides before configuring a lane. In particular, a
developer's `ROCKE_CPP_STRICT=1` must not leak into the default fallback run.
Use a unique temporary directory for each validation run (`TMPDIR` on POSIX,
`TEMP`/`TMP` on Windows). Some tests discover native artifacts under the system
temporary directory; an old `rocke_online` or `rocke_verify` build can otherwise
change which tests run and which library they load.

Native rejection tests must account for strict mode as well as the requested
backend. `resolve_backend() == "cpp"` does not establish which engine produced
the exception. Preserve the exact exception type and diagnostic for each mode;
accepting a tuple of unrelated exceptions would hide a broken dispatch contract.
The missing-binding regression tests deliberately block the import even when a
native extension is available. To pin one refusal in every row from a single
test run, use `rocke.tests.engines.assert_backend_lane_rejects`, parametrized
over `BACKEND_LANES`: it holds this table's rows and the exception each row's
caller sees.

Changes to emitted IR still require the byte-identity and golden checks, and
kernel changes require the relevant GPU numerical tests. This matrix adds
fallback coverage; it does not replace those checks.

#### 5.1.2 Installed artifact replay

Start from the failing job's **Print test reproduction command**. It pins the
artifact run, GPU family, test script, requirements files, and tier. TheRock's
`build_tools/github_actions/reproduce_test_failure.py` downloads and tests that
artifact; replaying it reproduces the old result, not an unbuilt local fix.
Validate a fix by rebuilding and packaging the changed revision with the same
settings, then testing its relocated artifact.

Run the component test script's setup as well as its CTest command. The
hipkernelprovider script installs the artifact's `rocke` and `rocke_library`
wheels with `--no-deps --reinstall` before running CTest. Those wheels are part
of the tested configuration: library imports in child processes can depend on
the installed `rocke_library` wheel even when the parent pytest process finds
the staged library through `conftest.py`. Building only the standalone CMake
install does not reproduce this setup. Use wheels built from the same revision
as the artifact, never an editable install or a wheel from an older build.

For example, [job 110907294612](https://github.com/ROCm/rocm-libraries/actions/runs/37019571757/job/110907294612)
used this selection after artifact setup:

```text
ctest -L ^standard$ -LE ex_gpu --output-on-failure --parallel 1 --timeout 7200 --test-dir build/bin/hip_kernel_provider -V --tests-information 1,,1
```

Before execution, use `ctest --test-dir build/bin/hip_kernel_provider -N -V`
with the same selection flags to check the selected names, working directory,
commands, and environment. `ROCKE_ENGINE_test_categories_external.yaml` in the
provider and TheRock's categorization script determine tier membership. A
passing command that selected zero tests is not validation. In particular,
check that the `rocke_pytest_*` entries are selected when they are part of the
intended coverage.

They run the platform pytest suite in parts, each a group of directories under
`tests/`, so that no single entry runs the whole suite under one time limit.
`_ROCKE_PLATFORM_PYTEST_GROUPS` in [`platform/CMakeLists.txt`](platform/CMakeLists.txt)
names the groups. `rocke_pytest_other` runs the rest of `tests/` without
`tests/library`: the files at its top level and every directory no group names.
It does not run `tests/test_ctest_shard.py`, which `rocke_ctest_shard_pytest`
runs in the standard tier.
To print each part's command and environment:

```text
ctest --test-dir build/bin/hip_kernel_provider -N -V -R '^rocke_pytest_'
```

`platform/tests/test_engine_linkage.py::test_installed_platform_pytest_parts_partition_the_suite`
checks that the parts split `tests/` by directory with no directory in two
parts.

The tiling package's tests (`rocke/tests/helpers/tiling`) live outside `tests/`
and run in four entries of their own:

| Entry | Runs | Tier | CI jobs that run it |
|---|---|---|---|
| `rocke_tiling_pytest` | every test without the `gpu` marker, except `visualization/` | standard | the standard runs of `therock-multi-arch-ci.yml` |
| `rocke_tiling_gpu_pytest` | every test with the `gpu` marker | standard | the standard runs of `therock-multi-arch-ci.yml` |
| `rocke_tiling_visualization_pytest` | `visualization/`, without the `gpu` marker | comprehensive | none today |
| `rocke_tiling_backend_width_pytest` | `check_backend_access_width.py`, a compile check outside discovery (section 5.0.1) | standard | a TheRock job that runs the standard tier |

The tree's `conftest.py` says which tests carry the `gpu` marker.
`ROCKE_ENGINE_test_categories_external.yaml` lists the three standard tiling
entries under its standard categories and the visualization entry under
comprehensive; [§5.0.2](#502-ci-shards-and-rocke-item-sharding) says which
labels that gives each entry and which CI jobs run each tier. No CI job runs the
comprehensive visualization entry today, and `tests/run_all.py` does not run the
visualization tests (it collects `platform/tests`). Run them before merging a
change to the visualization package, from `platform/`:

```bash
PYTHONPATH=$(pwd)/python python -m pytest python/rocke/tests/helpers/tiling/visualization -q
```

`tests/run_all.py` does run the backend access-width check, as a stage of its
own. Its CTest entry takes the compiler requirement policy (section 5.1.4).

Use a clean runtime environment with no editable source installs, no binding
build directory on `PYTHONPATH`, and no inherited native fixture paths. Verify
that `rocke.__file__` is under the relocated artifact and `rocke_engine` is absent.
Start from an unexecuted install when relocating it; omit `__pycache__` and
pytest caches so cached code objects cannot retain paths to the original tree.
Do not add a source directory to repair an installed import failure: install the
required module or data through CMake and the artifact manifest. Include imported
runner helpers even when their developer entry point is not executed by CI.

Record source SHA, artifact run, Python/dependency versions, LLVM/ROCm versions,
backend variables, selected CTest names, and pytest failures/skips. Compare the
same environment before and after the fix. Use CI-matched LLVM tools for object
tests; an older local compiler failure is separate evidence. Review skipped
tests explicitly: Torch-free execution, missing native fixtures, and unavailable
GPUs each leave different coverage gaps. Host pytest is not a full GPU job replay.

#### 5.1.3 Writing native recipe replay tests

Native replay APIs can hide a source-build dependency. In particular,
[`online.recipe_cbor_to_llvm()`](platform/python/rocke/portable_ir/src/online.py)
calls `online.load()`, which calls `build_lib()` when it finds no prebuilt shared
library. A test can pass in a source checkout or with a cached library, then fail
in an installed artifact because the source tree and `CMakeLists.txt` are absent.
Do not let replay test setup implicitly configure or build native code.

When adding or changing a native replay test:

- Build the native artifact during build/setup, from the same revision as the
  Python oracle. Run a prebuilt replay CLI, or supply a prebuilt shared-library
  path explicitly before calling the online API. Never fall back to a cached
  library or an automatic source build to make the test pass.
- If the prebuilt CLI is unset or missing, skip the native replay lane with a
  reason identifying the missing artifact, following the existing portable-IR
  tests. Once present, execution errors and IR mismatches are failures; do not
  catch them as capability skips. Keep independent Python coverage enabled.
- Let the launcher supply artifact paths. Installed CTest paths must be relative
  to its working directory so relocation works. Do not infer artifact presence
  or location from test-file paths, nearby source files, or conventional build
  directories. Install required content through CMake and the artifact manifest.
- Keep a suite-specific fixture local to its module. Do not mutate shared
  environment settings during fixture setup or add an autouse fixture that
  changes other suites' native-lane discovery or skips. Shared launcher wiring
  or fixtures need an intentional consumer contract and validation of every
  affected suite.

The existing replay CLI target is `rocke_portable_ir_replay_cli`; its installed
location is `tests/portable_ir/`. `ROCKE_REPLAY_CLI` is the single launcher setting
for native CLI replay, including TF32 and the portable-IR suites. Installed CTest
supplies the relative executable path once for the pytest run, enabling all
consumers of that artifact. It also supplies `ROCKE_PROVENANCE_MANIFEST`, a
build-generated version/build-ID record installed beside the CLI. A relative
value of either is taken beside the installed `rocke` package (relative to the
directory holding it, `rocke.assets.beside_package`), not the working directory,
so a process a test starts elsewhere reads the same files; CMake writes them
relative to that directory in both install layouts. Read them only through
`rocke.portable_ir.src.online.resolve_replay_cli_path` and
`rocke.core.engine_provenance`, never with a path of your own. Source-less
tests validate the CLI against that independent expectation instead of trying
to hash or build from unavailable sources.

For source execution, build the target first and supply its executable through
`ROCKE_REPLAY_CLI`. Reuse this setting for new replay consumers rather than adding
a kernel-specific setting. When changing its launcher wiring, validate every
consumer, including suites whose native lanes previously skipped. Check absent
and present artifacts, a broken executable, and unrelated suites' skips.
Repeat the native lane in a clean
relocated install without source directories or native caches available; a
source-only pass cannot establish installed-artifact support.

#### 5.1.4 Installed CTest environment contracts

An installed CTest entry's `ENVIRONMENT` property is part of its external
contract. It is generated during configuration, evaluated from a relocated test
tree, and can change whether a test runs, skips, or fails. Keep these concerns
separate:

- **Tool discovery** says where an executable or resource can be found, such as
  compiler directories in `PATH` or `HIP_DEVICE_LIB_PATH`.
- **Enforcement policy** says that a normally optional check is mandatory, such
  as `ROCKE_REQUIRE_COMPILER_TOOLS=1` turning an unavailable-tool skip into a
  failure.

A shared discovery environment does not imply shared policy. Add an enforcement
variable only to CTest entries whose tests consume it, and validate every
consumer when changing a shared environment list. Exact environment assertions
are intentional: an unexpected variable is observable behavior, especially when
it changes skip/fail semantics.

The current installed compiler-tool contract is:

| Runtime environment | Compiler paths injected | Compiler checks required (MLA, backend access width) |
|---|---:|---:|
| Linux with `ROCM_PATH` | yes | yes |
| Linux without `ROCM_PATH` | no | no |
| Windows | no Unix-derived paths | no inferred requirement |

Every `rocke_pytest_*` part takes the compiler paths. Any other entry takes the
paths when its registration passes `COMPILER_TOOLS`, and the requirement when it
passes `COMPILER_REQUIREMENT` (`rocke_installed_pytest_entry` in
`platform/CMakeLists.txt`, `rocke_library_pytest_entry` in
`library/tests/ctest_lists.cmake`); the registrations are the list. Tests apply the
requirement through one helper, `require_tools_or_skip` in
`platform/python/rocke/tests/compiler_tools.py`.
`rocke_library_attention_cpu_pytest` takes neither: the reduce-LDS cases of
`test_attention_tiled_3d_reduce_lds.py` that read a code object need `llvm-objdump`,
which this entry's CI environment does not put on `PATH`, so they skip there as
waiting for a build variant (their record in `pending_lanes.py`).

The table describes values added by the generated manifest. CTest still passes
through its parent process environment, so a caller that explicitly exports
`ROCKE_REQUIRE_COMPILER_TOOLS=1` opts into strict checks independently of this
automatic policy. Under it a test that needs COMGR to build for an arch the loaded
COMGR does not list (an older ROCm lacks the newest targets) fails rather than
skips, as it does when a tool is missing.

These are native-host contracts. Linux tests must not pretend to cover Windows
by patching Python platform values. If a Windows TheRock lane must require the
MLA compiler checks, give that lane an explicit capability contract and its own
tool-discovery rules; do not copy Unix `ROCM_PATH` layout assumptions or infer
capability from the operating system alone.

The source breadcrumb beside the environment construction in
[`platform/CMakeLists.txt`](platform/CMakeLists.txt) names the focused regression
test. Run it after changing an installed Python test environment:

```bash
python -m pytest \
  platform/tests/test_engine_linkage.py::test_installed_ctest_entries_get_scoped_environment_contracts \
  -q
```

The test reads the standalone and provider-layout generated manifests through
CTest, rejects duplicate variable names, and compares the complete environments
of every `rocke_pytest_*` part, the four tiling entries (`rocke_tiling_pytest`,
`rocke_tiling_visualization_pytest`, `rocke_tiling_gpu_pytest` and
`rocke_tiling_backend_width_pytest`), `rocke_library_mla_pytest` and
`rocke_library_gdn_pytest` (not on Windows) with and without a synthetic
`ROCM_PATH`. Keep the expectations independently constructed rather than
reusing the production CMake lists; otherwise production and test can repeat
the same mistake.

### 5.2 Single-arch tests: `arch_specific`

A test that names one gfx target can hide a gap. The code under test may support more targets.
Run such a test for each supported target. Use `subTest` or `pytest.mark.parametrize`.

If the feature exists on a subset of targets only, mark the test with `arch_specific`.
The decorator records the target list and the reason. It does not skip the test.

```python
from rocke.tests.arch_marks import arch_specific

@arch_specific(("gfx950",), reason="mxfp6 A-scale layout exists on gfx950 only")
def test_mxfp6_scale_thread_broadcast_across_k_blocks() -> None: ...
```

- **`archs`**: a non-empty list of names that `ArchTarget.from_gfx` accepts. A string raises `TypeError`.
- **`reason`**: a non-empty sentence. A blank reason raises `ValueError`.
- **Scope**: the decorator works on a function, a method, and a class. It works with `unittest` and `pytest`.
- **Dependencies**: the helper imports no `torch`.

The helper lives in `platform/python/rocke/tests/arch_marks.py`. Both `platform/tests` and `library/tests` import it as `rocke.tests.arch_marks`.

### 5.3 After merging: develop breaks

A deterministic failure on develop (it fails again on re-run, or on two develop
runs) is reverted or fixed within **1 working day** by the CODEOWNERS team of the
change that caused it. Reverting is the default when no fix is ready: re-run the
failure once, name the suspect change, revert it or merge the fix, and post in
the suspect's PR.

### 5.4 Tests that do not run normally: one registry

Every test that the CI entries do not run normally is recorded in one data module,
[`platform/python/rocke/tests/pending_lanes.py`](platform/python/rocke/tests/pending_lanes.py).
Each record names its reason, the GitHub team that owns the test (`team`, one of
`TEAMS`, a CODEOWNERS team of its path) and the issue that tracks it (`issue`, a
Jira id or `ROCm/<repo>#<n>`). A record without a filed issue is refused: file
one first. It holds three kinds of record:

| Kind | Records | Longest expiry | Expired record |
|---|---|---|---|
| `PendingTest` | a test file (or one test of it, `node`) waiting for a lane; the file is not known to be broken. With `whole_file=True` the file is assigned to no CI entry, and the record covers every case of it and is its file's only record. Otherwise the file is assigned to a CI entry, and the record covers only the cases that declare its lane where they skip (below). One record per lane a file's cases wait for | 90 days from when it is written | fails a change that touches it (its lines in the registry, or its test file); otherwise a warning. A run with `--strict-expiry` fails every one; no CI job passes it yet |
| `MeasuredBudget` | the scratch bytes one test allows one kernel on the compilers it was measured on (`Compilers`: an LLVM major, llvm-project commits, or both; two builds of one major can differ), while its retune is decided; any other compiler gets the strict rule | 90 days | as `PendingTest` |
| `QuarantinedTest` | one test known to fail (a flake, or a defect that turns develop red), by item id `<file>::<node name>` of a test function, or of a class with `tests` naming its test functions (a class alone is refused); a name without parameters covers all of them, or, with `params`, those whose parameter ids include each of them (`params` and `tests` make one record for one defect across several cases or tests). May name the GPU arches and the compilers (`Compilers`) it fails with, to be held out there only; no two entries may cover one test, so one entry names every arch and compiler it fails on; the registry holds out at most `QUARANTINE_CAP` (10) tests at once, each test a record names counting (`held_out_test_count`) | 30 days | as `PendingTest`; its test stays held out until the record is re-decided, and its skip reason ends with `(expired <date>)` |

Every pending entry holds a lane ticket (`LaneTicket`, listed in
`LANE_TICKETS`) and takes its lane, issue and expiry from it: the issue that
tracks one lane's entries and the one date, set to when the lane's capability
is expected, by which all of them are re-decided. The check refuses an entry
whose ticket `LANE_TICKETS` does not list. The measured budgets share one issue
and one date the same way.

A record whose expiry is further away than its longest window is refused when
the registry loads. Reaching the date means re-deciding the record: fix the
test, move it, or write a new date with the reason; dates are spread so the
records of one area come due together, not the whole registry at once. The
windows and the expiry dates are reviewed at each expiry wave. The check's
`--strict-expiry` option fails on every expired record, but no CI job passes
it yet. A scheduled report of expired entries in this repository, which never
fails a build, is tracked by AICK-3631; until it lands, expired entries are
re-decided at each expiry wave.

**Four lanes.** A lane is what pull-request CI lacks that a test needs
([`rocke.tests.lanes`](platform/python/rocke/tests/lanes.py)). The finer
distinction (which arch, which tool, which ticket) is in the reason and the
record's issue, not in the lane:

| Lane | Waits for | Examples |
|---|---|---|
| `RUNNER_HARDWARE` (`runner-hardware`) | hardware no pull-request runner has: a GPU of an arch outside `PR_RUNNER_ARCHES` (gfx942 and gfx1100, the runners' confirmed hardware), or a second GPU | gfx950, gfx908, gfx90a, gfx1101 to gfx1103, gfx115x, gfx1200, gfx1201 and gfx1250 cases; the two-GPU cases (`skip_needing_gpus`) |
| `BUILD_VARIANT` (`build-variant`) | a build or test environment CI does not provide | the C++ engine's Python modules (pybind11), the shared librocke on the Windows build, hipcc and the LLVM tools, optional packages |
| `TICKET` (`ticket`) | work the record's issue tracks | CTest entries not added yet, a tier decision, a scheduled run (comprehensive tier, exhaustive cohort: `-m 'not exhaustive'` deselects to this lane), a torch-free rewrite |
| `SOURCE_TREE` (`source-tree`) | a source checkout (`run_all.py`) | cases that read platform tools, C++ sources, docs or git history; `-m 'not integration'` deselects to this lane |

**A skipped case names its lane where it skips.** A case that skips because CI
lacks what a lane gives says so with the lane, never with words a script has to
interpret; a case that needs a GPU states the arches it needs, and the lanes
module books `RUNNER_HARDWARE` when no pull-request runner has any of them:

```python
from rocke.tests.lanes import (
    BUILD_VARIANT, TICKET,
    arch_skip_reason, import_or_skip_until, skip_needing_arch, skip_until_reason,
)

skip_needing_arch(("gfx950",), reason="needs a gfx950 GPU, found gfx942")
@pytest.mark.skipif(arch != "gfx950", reason=arch_skip_reason(("gfx950",), "..."))
torch = import_or_skip_until("torch", TICKET)  # its record names the torch follow-up
@pytest.mark.skipif(no_engine, reason=skip_until_reason(BUILD_VARIANT, reason="..."))
```

The shared helpers declare for you: `rocke.tests.gpu.current_device_arch_in`
and `run_on_device` the runner hardware of the arches a case needs; the engine
helpers and the missing-tool helpers (`rocke.tests.compiler_tools`,
`rocke.tests.llc`) `BUILD_VARIANT` (a module that is installed but fails to
import is a defect, not a wait); the source-tree helpers `SOURCE_TREE`. A skip
for any other reason (a defect, a configuration refused on its own arch, a
missing installed artifact, a platform a developer machine lacks) names no lane
and says what it needs in plain words; no record can cover it, so in CI
it shows up in limbo until it is fixed or quarantined. A case that can never run
(a refused request, a state the code cannot build) is not kept as a skip: after
the owner's review it is left out of the parametrization, or the test is
deleted. A case that waits for hardware, engine support or data that has not
landed is kept on purpose, under a ticket record that says what it waits for.
A test for a target nobody has run it on ships disabled: its cases for that
target skip under a record until their first green run on that target enables
them.

The pytest roots of `platform/tests`, `library/tests` and the tiling tests
(`platform/python/rocke/tests/helpers/tiling`, which its CI entries collect on
its own) skip a quarantined test with the reason `quarantined: <issue>` (plus
`on <arch>` for an arch-scoped entry and `with llvm-project <commit>`, or
`with LLVM <major>`, for a compiler-scoped one), so it stays visible in every
report; `ROCKE_QUARANTINE=ignore` runs it to debug or fix it. A pending file
that fails once its lane runs moves to quarantine; it does not stay pending.

Two checks hold the tree to the registry. The PR gate
[`platform/tests/tools/test_pending_lanes.py`](platform/tests/tools/test_pending_lanes.py)
(the `rocke-pending-lanes` pre-commit hook in pull-request CI, [§5.0.2](#502-ci-shards-and-rocke-item-sharding))
works per file. It fails when:

- a test file is assigned to no CI entry and has no record, or a record is
  stale (its test gone, a whole-file record's file assigned to a CI entry, or a
  case record's file assigned to none);
- a record's team is not a CODEOWNERS team of its test;
- a pending entry's lane ticket is missing from `LANE_TICKETS`, or two listed
  tickets share an issue;
- a test file calls an arch helper with arches no pull-request runner has (a
  literal, or a module-level name bound to one) and has no `RUNNER_HARDWARE`
  or whole-file record;
- a test names the runner lane, or writes a lane reason by hand: a skip reason
  written at the skip that says "waits for" or "waiting on", or names CI or a
  runner, without the lane helpers, or any string that reads as a lane
  declaration;
- an expired record this change touches (the hook's diff base is
  `ROCKE_CHANGE_BASE`, else pre-commit's `--from-ref`; a run that names neither,
  such as the CTest entry, has no change, and its expired records only warn).

It fails, rather than skips, when it cannot read CODEOWNERS (from the checkout,
or with `git show` in a sparse one) and when it runs outside a git work tree:
a skip would pass the hook having checked nothing.

[`tools/limbo_audit.py`](tools/limbo_audit.py) audits CI runs per case, from
the run records (`rocke.tests.run_records`) of the CI lanes. It fails:

- on each case no lane ran that no record covers, which the file-level check
  cannot see (arches computed at run time, a skip with no lane);
- on each test that failed in any run a lane's records hold, even if another
  run of it passed: with the records kept across a CI step's retries, a test
  that passed only on a retry is red;
- on a lane whose records show no test it ran.

Its report counts the tests each lane ran and failed, lists each failed test
with how each of its failed runs ended, and lists the tests that every shard of
a lane left to another shard; `--every-shard`, which says each lane's records
hold every shard of its run, makes those fail too. The docstrings of
`rocke.tests.run_records` and `tools/limbo_audit.py` give the commands that
write the records and run the audit.

Run records are written only when a run sets `ROCKE_RUN_RECORDS_DIR`, and no CI
job sets it, uploads the records or runs the audit; the audit is run by hand
over records written outside CI. So in CI, TheRock's one retry of a failed test
step (`RETRY_THIS_STEP` and `RETRY_COUNT=1` in its `test_component.yml`) can
turn a flaky rocKE test green with nothing to report it. A test that starts
pytest over a fixture tree of its own passes `fixture_session_environment()`
from `rocke.tests.run_records` to that process, so its sessions write no
records.

**A sweep that checked nothing fails.** The same pytest roots fail a test whose
subtests all skipped (`rocke.tests.sweep_guard`): skip such a test as a whole
before its first subtest when none of its cases can run here, and report every
combination as a subtest, not only those that fail or skip. A lane a subtest
declares does not book its test, which ran. The guard reads the subtest reports
of pytest 9, which runs subtests itself; the test requirements
(`platform/requirements.txt`, the platform `dev` extra) declare pytest 9 or
newer, and an older pytest fails the session at start rather than run without
the guard. A sweep whose runner reports each case as `(ok, why)` checks it with
`rocke.tests.sweep_guard.assert_case_ran`, so a case stepped past fails.

## 6. Invariants & contracts

Cross-cutting properties every change must preserve:

- **Byte-identity (parity)** — the two engine implementations emit identical bytes
  for every `(spec, arch)`, including symmetric rejection ([§4.3](#43-do-the-two-implementations-agree-the-migration-gate)).
- **Roundtrip** — `deserialize ∘ serialize == id` per implementation ([§4.1](#41-does-the-engine-do-what-it-claims)).
- **Copyability / relative-path guard** — no code/build file under a rocKE tree may
  reference an absolute or repo-rooted path; the tree drops into another repo
  verbatim.
- **SSOT** — the MMA/arch fragment tables have one meaning shared by both engines.
- **No torch** — rocKE does not use torch: references are numpy
  (`rocke.numeric`), device data is `DeviceArray`. Existing uses are being
  removed; the allowlist only shrinks. `rocke_no_torch_check`
  (`platform/tests/tools/test_no_torch.py`, build tree, standard tier; in
  pull-request CI the `rocke-no-torch` pre-commit hook) reads every
  Python, requirements, `pyproject.toml` and CMake file under `rocke/` with
  `rocke.tests.torch_uses` and fails on a use that
  `platform/tests/tools/no_torch_allowlist.txt` does not list, and on a listed
  line that no longer matches the tree. Until a test's use is removed, it
  declares torch with `import_or_skip_until("torch", TICKET)`, under a record
  that names the torch follow-up ticket; code that
  still needs torch imports it lazily behind a guard. When you
  remove a use, remove its line (or its kind); never add one. Names that only
  carry torch (`run_unified_attention_torch`) are not uses:
  `python -m rocke.tests.torch_uses --names` lists them.
- **No toolchain pins** — tests use the compiler rocKE's discovery loads; the
  rule is in
  [`env_flags.md`](platform/dsl_docs/reference/env_flags.md#compiler-detection-and-provenance).
  `rocke_toolchain_pins_check` (`platform/tests/tools/test_toolchain_pins.py`,
  build tree, standard tier; in pull-request CI the `rocke-toolchain-pins`
  pre-commit hook) reads every test and library Python file with
  `rocke.tests.toolchain_pins` (which names the kinds of pin) and fails on a
  pin that `platform/tests/tools/toolchain_pins_allowlist.txt` does not list,
  and on a listed line that no longer matches the tree. Each line names the
  issue that removes it; when you remove a pin, remove its line (or its kind);
  never add one.

## 7. Current state vs target: the gap registry (WIP)

The **single registry** of known gaps between this strategy and today's reality,
grouped by the two questions. Inline ⚠ markers elsewhere point here; close a gap by
deleting its row and its pointer, so the doc self-heals rather than accumulating
stale markers.

**Coverage is emitter-driven.** Byte-identity is a property of one `(spec, arch)`;
arch coverage is exactly the pairs the emitters enumerate — there is no global arch
override. Most common families default to **gfx950**; a minority are arch-prefixed.
**Risk:** it is easy to *believe* an arch is covered when only gfx950 is enumerated.
Read coverage from the emitter configs ([`platform/tests/README.md`](platform/tests/README.md)), never assume.

### 7.1 Kernel-quality gaps (Question A)

| # | Gap | Impact | Target |
|---|---|---|---|
| G1 | **Many legacy numeric lanes still require Torch** | Pinned SDPA and the bounded forward-convolution cohort run without Torch. Other Torch-gated cohorts remain uncovered in environments without Torch | Extend independently qualified references to the remaining cohorts |
| G2 | **Numeric coverage is narrow** — only fp32/fp16/bf16 across a handful of families | Pinned reference coverage is bounded; broader convolution directions, low-precision and fused families need independent numeric coverage beyond differential agreement | Extend correctness lanes to the low-precision & fused families |
| G3 | **No C-engine on-GPU correctness lane** | No kernel the C++ engine lowers runs on a GPU; its numerics are covered only through byte identity with the Python engine, which the developer gate checks over the parity corpus and, where the build installs `librocke`, every lowering of the installed GPU entries checks ([which engine each entry uses](#which-engine-lowers-an-installed-entrys-kernels)) | Add a C-emitted `.ll` → HSACO → launch → compare lane |
| G4 | **Two overlapping correctness lanes** | Duplication between the platform and legacy numeric lanes | Consolidate to one canonical lane (needs GPU validation) |
| G5 | **Some correctness verdicts are still loose** — the element-wise bounds of [§3.1](#31-are-the-kernels-correct) are not used everywhere | About 120 `assert_allclose` calls in the platform and library tests use hand-picked bounds; the other convolution tests (the pp, flex, WMMA and TF32 files) and the convolution and attention benchmarks' verify bounds still judge the largest error as a fraction of the peak, which a wrong small output can pass; the other attention numeric tests (paged mask, SWA and sink, additive bias, runtime shape, scalar block table, backward) check one `max_abs` bound, and the fp32/TF32 branch of the forward convolution correctness test checks a peak-relative bound; NaN, infinity and subnormal inputs are caught only incidentally | Move the rest to `rocke.numeric.tolerance` and `_attention_tolerance`; add special-value input tests |
| G8 | **Performance largely ungated** ([§3.2](#32-are-the-kernels-fast)) | Perf regression caught only by a manual smoke gate | Run the benchmark suites in the benchmarking tier, on its own system; performance does not run in CI |
| G12 | **Every numeric oracle comes from one team** | With torch gone from CI, the NumPy references (`rocke.numeric`, the library's reference harnesses) are written in this repository by the team that writes the kernels. They are tested against scalar loops and identities, but a misreading of a mask, padding or rounding rule that kernel and reference share passes | Check one case per operator against hipDNN's CPU reference through the provider's integration tests |

> **Reference CI policy:** pinned-reference verification runs with NumPy and
> ROCm, without installing Torch. Independent oracles, including optional Torch,
> run offline during qualification. BF16 storage has explicit encoding and
> rounding. Extending this coverage to legacy lanes remains G1.

### 7.2 Platform-quality gaps (Question B)

| # | Gap | Impact | Target |
|---|---|---|---|
| G6 | **Partially enrolled `library/` behavioral pytest** | Installed CTest registers explicit attention, convolution, DSA, MLA, GDN/KDA, library-host (`rocke_library_host_pytest`: shared dispatch helpers, benchmark early stop, occupancy calibration), reference-contract, and GPU cohorts, plus the comprehensive-tier `rocke_library_conv_exhaustive_pytest` for the `exhaustive` items of the conv files, but source tests outside the explicit CMake selections remain ungated; the C++/Python engine parity files (`test_selector_cpp_parity.py`, the unified-attention `test_attention_*_cpp_parity.py` files, `test_attention_binding_spec_fields.py`, `test_attention_ir_cpp_parity.py`, `test_gdn_decode_ir_cpp_parity.py`) run in `rocke_library_engine_parity_pytest`, not registered on Windows, where provider builds make no C++ engine; on Linux the attention and GDN/KDA files lower through the shared engine (`librocke`), which a provider build installs, while the selector file needs the engine's Python module, which only a configure with `ROCKE_BUILD_PYBIND=ON` builds and a provider build does not (it uses no pybind11), so its cases skip there; the selector's full grid runs in the comprehensive-tier `rocke_library_engine_parity_exhaustive_pytest`, registered only in a build with that module; the standard-tier `rocke_engine_modules_check` reports that reason (it reads the configure's marker `tests/rocke_engine_modules.json`, and fails instead when a module the build made does not import or the `cpp` backend falls back to the Python engine); registration or adding a file under `library/tests/` does not establish CI coverage; the GDN/KDA host entry `rocke_library_gdn_pytest` is not registered on Windows (a slow case in `test_gdn_decode_fused.py`), so Windows runs no GDN/KDA decode host pytest (the KDA chunkwise IR hashes stay covered by `rocke_golden_static`); the TF32 conv build-and-lower matrices and comgr ISA checks (`rocke_library_conv_tf32_lowering_pytest`) are not registered on Windows either, to fit the Windows shard time, so Windows runs only the representative TF32 builds in `rocke_library_conv_tf32_pytest`; on Windows, `rocke_library_attention_cpu_pytest` leaves out the gfx942 dense prefill host tests and their IR golden; the GDN/KDA GPU numeric files skip on the Windows GPU lanes, which lack gfx950/gfx942 devices | Audit registered-but-unselected entries and unregistered files; enroll each in an owned CTest tier or document why it remains manual |
| G7 | **Orphaned `platform/python` pytest** (heuristics, benchmark) | `platform/python/rocke/tests/in_tree_suites.py` lists the in-package directories `platform/tests/in_tree` runs; every test file that is assigned to no CI entry is in `platform/python/rocke/tests/pending_lanes.py` with its reason and the lane it waits for | Enrol each listed file as its lane lands |
| G9 | **Legacy discovered pytest contains resource-bound work** | The affordable runner now excludes the largest marked matrices from execution and isolates selected files, but collection still imports and parameterizes every discovered module; additional unmarked structural/compiler cohorts remain in the default lane | Move each remaining resource-bound cohort behind a named structural/compiler CTest, then remove its transitional `exhaustive` marker |
| G10 | **No CI job runs the byte-identity gate** ([§4.3](#43-do-the-two-implementations-agree-the-migration-gate)) | Only `tests/run_all.py` runs `tools/check_byte_identity.py`; no CTest entry or workflow does. Where the build made no engine modules (see G6), the C++-engine cases of the installed IR tests skip. A pull request whose author skipped the developer gate can merge with the two engines emitting different IR | Run the gate in pull-request CI (tracked in AICK-2301) and on each merge to develop (tracked in AICK-2929) |
| G13 | **No nightly or ASAN TheRock job builds rocKE** ([§5.0.2](#502-ci-shards-and-rocke-item-sharding)) | The nightly TheRock workflow and both ASAN workflows (the pull-request presubmit and its nightly) pass no `extra_cmake_options`, so `THEROCK_FLAG_HIPKERNELPROVIDER_ENABLE_ROCKE` stays off and no comprehensive or full entry runs in CI (AICK-3471), a regression that only the scheduled tier catches waits for a developer run, and no pull request gets an ASAN build of rocKE | Build rocKE in the nightly TheRock job once the comprehensive tier's shard projection fits its step (the scheduled job tracked in AICK-2925), and in the ASAN jobs |

### 7.3 What "green" does and does not mean today

A green **developer pre-merge gate** proves: the two engine implementations agree
byte-for-byte across the enumerated parity corpus (both trees), emitted IR passes
the host-toolchain validity gate where available, arch-domain warnings match the
allowlist, platform pytest passes, configured build-tree CTests pass or report an
accepted named skip, and the copyability contract holds. If `rocke_engine` was
not importable, GREEN also does not prove that the differential pytest pass ran;
its explicit skip must be reviewed. A green developer gate does not prove that
kernels are numerically correct on hardware, that they are fast (G8), that every
`library/tests/` file is enrolled (G6), or that an architecture absent from the
enumerated configs works.

A green **matching installed pinned-reference lane** additionally proves the
enrolled operation/architecture cases matched their independent qualified
reference under that lane's numerical contract. A green installed host lane or a
GPU lane that selected no matching test, skipped, or performed zero comparisons
does not make that claim. The remaining numerical holes are G1–G5 and G12.

A green **CI run** proves what [What CI checks today](#what-ci-checks-today)
lists: the pre-commit hooks passed; the installed entries of the standard tier
(quick for a diff that is only TheRock CI plumbing) passed in the Linux gfx94X
and Windows gfx110X shards; and the build-tree entries passed in both superbuild
jobs, on runners without a GPU. It proves nothing about the comprehensive tier
(G13), about gfx950, or about byte identity (G10).

---

*Maintenance: change this document when the testing **strategy** changes. Exact
file paths, counts, and CTest target names live in
[`platform/tests/README.md`](platform/tests/README.md) and the CMake files —
reference them, don't copy them here.*

## Pinned-reference documentation

Detailed guides live in the reference harnesses' `docs/` directories under
`library/tests/`. Kernel authors start with the
[quickstart](library/tests/reference_common/docs/quickstart.md), which covers
running the pinned suites and adding cases, variants, architectures, and
operations. The
[documentation hub](library/tests/reference_common/docs/README.md) covers kernel
compatibility, the baseline lifecycle, a glossary, and migration from the
per-architecture layout.

- [Adding or updating a reference: authoritative workflow](library/tests/reference_common/docs/gpu-reference-workflow.md)
- [Variants, new kernel families, and concurrent pull requests](library/tests/reference_common/docs/gpu-reference-workflow.md#variants-and-concurrent-changes)
- [Triage a failing pinned test](library/tests/reference_common/docs/gpu-reference-workflow.md#triage)

- [SDPA implementation and usage](library/tests/sdpa_reference/docs/sdpa-test-reference.md)
- [Convolution implementation and usage](library/tests/conv_reference/docs/conv-test-reference.md)
- [GPU attention coverage and gaps](docs/gpu-attention-test-coverage.md)
- [Reference methodology and extension strategy](library/tests/reference_common/docs/gpu-ci-pinned-rocke-test-reference-plan.md)

## Pinned convolution references

Each published forward suite runs the cases of every variant its architecture
publishes, with three failure controls per variant, without Torch; from the
rocKE root,
`python library/tests/run_conv_reference.py cases --arch <arch>` lists them.
Published bundles are installed by default for provider artifact builds. See the
[convolution reference guide](library/tests/conv_reference/docs/conv-test-reference.md)
for the numerical contract and the [shared workflow](library/tests/reference_common/docs/gpu-reference-workflow.md)
for qualification, publication, and candidate verification.

From an installed provider test directory, run the convolution suites; the
suites of other processors skip as described below:

```bash
ctest -R '^rocke_conv_gpu_gfx[0-9a-z]+_pytest$' --output-on-failure
```

The shared selector consumes TheRock's concrete `AMDGPU_TARGETS` and detected
processor. Another requested processor's suite skips with exit 77; matching
hardware requires its own valid bundle. Build-family names do not enroll a
processor or authorize reuse of another processor's certificate.

Gradient host checks join `rocke_library_conv_pytest`; gradient GPU checks join
`rocke_library_gpu_pytest`. They use live NumPy oracles, including atomic and
two-stage execution, with three repetitions per case. Inspect that every
gradient case in `library/tests/conv_reference/gradient_cases.py` executed on
the matching processor; aggregate passes in the omnibus suite can include host
checks and skip unrelated GPU tests. For a focused installed run:

```bash
python -m pytest tests/library/tests/test_conv_gradient_correctness.py \
  --rocke-reference-operation conv --rocke-reference-arch gfx942 -v -rs
```

Use `gfx950` on that processor. Gradients do not need a pinned bundle. Their
source and installed checks cover Python-emitted kernels, not native provider
or kernel-pack execution. See the [six-lane validation record](docs/conv-six-lane-validation.md).

## Shared GPU reference artifacts

Use [Adding or updating a pinned GPU reference](library/tests/reference_common/docs/gpu-reference-workflow.md)
for archive creation, qualification, publication, and enrollment. Both operations
use `library/tests/reference_common/artifact.py`; archive commands require an
explicit `--operation`, accept the lock's `--variant`, authenticate against a
reviewed lock, and use only the Python standard library. They do not qualify
GPU results. Schema-1 tensor bundles are not supported. The `published` command
lists the published variants for tools that would otherwise build archive or
install paths; see the
[migration note](library/tests/reference_common/docs/README.md#migrating-from-the-per-architecture-layout).

### Installing enrolled GPU reference bundles

`ROCKE_INSTALL_TEST_GPU_REFERENCES` is the single installation switch. It defaults
ON for provider artifact builds and OFF for standalone and rocm-libraries
superbuild configurations. Host reference tests remain installed when it is OFF.
CMake installs every variant with a committed lock under the architectures
listed in [`PublishedGpuReferences.cmake`](platform/cmake/PublishedGpuReferences.cmake),
failing on missing archives, missing locks, or failed integrity checks. Fetch all
published archives before configuring. Each variant keeps its own archive,
committed lock, and installed payload. Qualification registries enable offline
work; only the CMake publication lists enroll installation. Every configuration
that installs the Python tests, the default, also fails, even with the option
OFF, when a committed lock lacks its adapter, DVC pointer, or publication entry,
or when a lock or pointer remains at its path from before variants.

### Running installed reference tests without Torch

Use an environment containing NumPy, pytest, and pytest-timeout, with HIP and
COMGR available. Do not install Torch for these suites. From the installed
provider test directory:

```bash
python -c 'import importlib.util; assert importlib.util.find_spec("torch") is None'
ctest -V -R '^rocke_(reference_common|[a-z0-9_]+_reference_unit|[a-z0-9_]+_gpu_gfx[0-9a-z]+)_pytest$' --output-on-failure --no-tests=error
```

The patterns follow the `rocke_<operation>_reference_unit_pytest` and
`rocke_<operation>_gpu_<arch>_pytest` names, so they need no edit when a pair
is published. Inspect the selected tests: disabling reference installation omits
the GPU entries, and entries for other architectures skip. A successful CTest
command alone does not establish GPU coverage. On the matching GPU, each
operation's entry runs, for each published variant, one comparison for every
case that `python library/tests/run_<operation>_reference.py cases --arch <arch>`
lists for it from the rocKE root, plus three failure controls. Confirm the
matching entries executed with zero selected GPU skips.

For `AMDGPU_TARGETS=gfx1200,gfx1201`, a gfx1200 runner skips the gfx1201 pinned
entry with code 77. There is no installed gfx1200 pinned entry until its own
archive is qualified and published. See
[gfx120X family selection](library/tests/sdpa_reference/docs/sdpa-test-reference.md#gfx120x-family-ci-selection)
for the distinction between a valid skip and GPU reference coverage.

Default publication supplies one bundle for each published variant of the
architectures that `PublishedGpuReferences.cmake` lists. Fetch all of their DVC
archives before configuring; missing published archives fail configuration.

The generic gfx1201 replacement is published. A fresh anonymous download matches
its committed DVC pointer and baseline lock. From the rocm-libraries root:

```bash
dvc pull --recursive dnn-providers/hip-kernel-provider/rocke/library/tests/reference_bundles
```

See the [reference inventory](platform/tests/README.md#installed-pinned-reference-suites)
for the expected entries and cases, and the
[WMMA runtime requirements](library/tests/sdpa_reference/docs/sdpa-test-reference.md#standalone-wmma-coverage)
for the tested gfx1151/gfx1201 environments.

The shared launcher blocks Torch imports in baseline and current worker
interpreters, including frozen replay workers. Neither CPU oracle runs during
verification. This restriction is confined to reference workers and does not
change the runtime's behavior for other callers or the legacy Torch test suites.

Each installed operation/architecture pair has its own CTest entry:
`rocke_<operation>_gpu_<arch>_pytest`, with the gpu class CTest `TIMEOUT` and
the GPU per-test limit ([§5.0.3](#503-choosing-a-tier-and-an-entry-for-a-test));
each request to a reference worker has its own timeout. The
[GPU reference workflow](library/tests/reference_common/docs/gpu-reference-workflow.md#enroll-provider-test-selection)
says how the CTest limit covers the variants of one entry. CTest passes
`--rocke-reference-operation` and `--rocke-reference-arch` to select that
architecture's variants; shared
negative checks still run for each selected variant. A different GPU
lane exits with code 77, recorded by CTest as skipped. On the intended lane,
missing hardware, missing bundles, and validation errors fail the test.

The provider's existing category filters remain unchanged. Reference entries do
not add `ex_gpu_*` labels: the current provider runner would use those labels
as an inclusion filter and omit unrelated tests. Architecture selection occurs
inside the reference test entry, before collection and bundle lookup. TheRock
passes `AMDGPU_FAMILIES` for the family and comma-separated `AMDGPU_TARGETS`
for the fetched target artifacts. The gate uses exact targets when available
and selects by the physical HIP processor when they are absent. It does not
infer reference enrollment from family names. A processor without a published
cohort skips the other processors' suites; this records absent pinned-reference
coverage. Explicit candidate requests still require their bundle and lock.
See the [processor-selection rules](library/tests/reference_common/docs/gpu-reference-workflow.md#processor-selection-in-therock-jobs).
Adding a
published architecture creates a separate CTest automatically, which the
provider category YAML selects by pattern. The new architecture also needs an
adapter, a qualified bundle, and matching CI hardware. A new variant on a
published architecture joins that architecture's existing entry.
