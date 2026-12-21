> **Interim document — work in progress.** This describes current plans and open questions. It will be revised or replaced as decisions are made.

# Plan

This is the single plan for jitKC. Each item ends with its **gate**: the check that closes it. What works today
is in [status](status.md); open questions are in [open decisions](open-decisions.md).

## Goal

- **jitKC is hipDNN's kernel compiler,** designed so it could grow into a product later. Its first consumer is
  hipDNN, through the hip kernel provider.
- **What it gives hipDNN:**
  - **build-time AOT from source:** kernels compile during the hipDNN build, so no prebuilt code objects are
    stored in DVC;
  - **JIT where wanted:** the same source compiles at plan build, for fused graphs and for knob vectors the
    build did not cover;
  - **generated hipDNN descriptors:** `jitkc hipdnn` writes them from one kernel descriptor.
- **First real use after landing:** the new convolution kernels.

## MVP: what this branch needs before it lands

jitKC lands as a core library: the compiler, the standard library, the knowledge base, their tools and tests, and the
hip kernel provider's generic jitKC adapter. **One engine ships with it, `jitkc:rmsnorm`** (decision D62): prebuilt
objects for its default tuning vectors, JIT entries for the rest, fused graphs compiled at plan build. Further
engines arrive in separate pull requests: the convolutions and the rest of the normalizations. jitKC lands with
`HIPKERNELPROVIDER_ENABLE_JITKC` off.

The MVP gates are test coverage and successful test runs, including `jitkc:rmsnorm`'s device suite and lanes
(D63). Everything that only matters for turning the flag on by default is under [Before default on](#before-default-on).

| Item | State |
|---|---|
| 7, 8, 9 | Done |
| 1, 2, 3, 6 | To be confirmed at the landing tip |
| 4 | Pending: the scheduled GPU run of the test kernels on each supported family |
| 5 | Pending: the flag-off comparison with `develop` |
| 10 | In review: licence coverage, README and docs brought to the tip |
| 11 | Pending: the deep review of the landing branch |
| 12 | Pending: the landing PR |

1. **Every layer has its assigned tests, each with an oracle.** The compiler, the standard library, the tools,
   the kernel-tree contract (`tests/kernel_tree`) and the provider's adapter each have the suites the
   [testing strategy](../testing-strategy.md#oracles-by-layer) assigns them, and every test names its oracle
   ([`kb/policy/testing.md`](../../kb/policy/testing.md)).
   - **Gate:** every compiler path a removed or future kernel depends on is exercised by a test kernel; every std
     module has a self-test.
2. **The test-signal rules hold.** No snapshot gates, nothing passes by doing nothing, registered means run, no
   skip counted as a pass ([testing strategy](../testing-strategy.md#rules)).
   - **Gate:** a review of the registered tests finds none that can pass without checking anything.
3. **Superbuild CI.** The hipDNN superbuild CI builds jitKC in its Linux and Windows jobs and runs its `nogpu`
   tests, with slow tests nightly. Every TheRock build has jitKC off; a dispatch of TheRock Multi-Arch CI with
   `enable_jitkc` set builds it on for one run.
   - **Gate:** the jitKC steps are green on the landing PR and on the nightly.
4. **GPU runs of the test kernels.** jitKC's `gpu`-labelled tests (C API, standard-library self-tests,
   `jitkc-tools run` on the test kernels, the kernel tree example) on each supported family.
   - **Gate:** a scheduled run on each supported family is green.
5. **Nothing changes with jitKC off.** Outside the gate only the plugin SDK `jitkc` kind and the provider's
   lane-registrar hook change (D66), and the existing engines behave as before.
   - **Gate:** with the flag off, the provider quick tests pass at the tip; `hkp_jitkc_isolation` passes;
     TheRock's multi-arch dry run is green. The full flag-off comparison with `develop` follows the landing.
6. **The generic adapter and `jitkc:rmsnorm`, end to end.** The provider's adapter (matching, the JIT, AOT and
   prebuilt paths, generic targets, worker discovery, `HIPKERNELPROVIDER_JITKC_REQUIRE_JIT`): host cases on jitKC's
   test kernel `rownorm`, from the test-kernel directory the package exports; `jitkc:rmsnorm`'s device suite on its
   staged objects (an L1 graph, an L2 graph and a fused graph); its RMSNorm and RMSNormPointwise lanes.
   - **Gate:** the adapter's host and device cases and the lanes pass on each supported family.
7. **The kernel language.** Done: kernel code is jkl, run by jitKC's own interpreter (`src/jkl`), with no
   third-party language runtime ([jkl.md](../../kb/language/jkl.md)).
8. **Device `while_`, `break_` and `continue_`.** Loops with a data-dependent end and early exits (persistent and
   stream-K tile loops, skipping masked or empty work, searches), on every supported target, with the
   `for_`-style explicit carried values.
   - **Gate:** existing kernels keep identical code objects; the new tests (uniform and divergent conditions,
     nesting, carried values, zero-trip loops, one decline per misuse) pass, and the GPU tests pass on gfx950,
     gfx942 and gfx1151.
   - **State:** done.
9. **Windows guardrails.** jitKC's output does not depend on the OS, and what breaks Windows fails on Linux too.
   - One portability check over all of jitKC's C and C++ and std's jkl (`jitkc_portable`): compiler extensions,
     platform code outside the platform layer, the environment, locale, paths, C runtime text for doubles and
     inexact generation-time math (kernel trees: `check_kernel_tree.py`).
   - Doubles print through jitKC's own formatter (`src/core/float_text.h`) in jkl, BIR and code-object
     metadata, recorded against Lua 5.4.7 (`jitkc_float_text`, the `float_text_*` jkl cases).
   - The worker's failure exit is 70, so a crash is classified the same on Linux and Windows.
   - **Gate:** `jitkc_portable`, `jitkc_float_text` and the jkl semantics pass; compile, enumerate and
     `jitkc hipdnn` output on Linux is byte-identical to the previous tip; jitKC's `nogpu` tests pass on Windows.
   - **State:** done.
10. **Licensing, README and docs.** `THIRD_PARTY_LICENSES.md` covers every derived file (today only
    `src/jkl/sort_lua_derived.cpp`, from Lua's `ltablib.c`, MIT); the README, the docs and the
    [reviewer guide](../reviewer-guide.md) match the landing tip.
    - **Gate:** the licence review and the doc review are signed off.
    - **State:** in review.
11. **Deep review.** The landing branch goes through `hipdnn-deep-review` rounds.
    - **Gate:** no blocking or important finding is open.
    - **State:** pending.
12. **The landing PR,** as one body of work.
    - **Gate:** items 1 to 11 are closed, the branch is merged with `develop`, and the PR is reviewed and merged.
    - **State:** pending.

## Before default on

These follow the MVP. Each matters once jitKC is built on.

1. **TheRock multi-arch build with jitKC on**, through a dispatch with `enable_jitkc` set.
   - **Gate:** the multi-arch build passes and each architecture's AOT catalog builds.
2. **Packages with jitKC on.** The Linux and Windows wheels, and the tar.gz, deb and rpm packages.
   - **Gate:** each installs and runs a jitKC engine from the installed tree.
3. **Windows build and install in TheRock** with jitKC on. Every TheRock build, Windows included, has it off.
   - **Gate:** TheRock's Windows build installs hipDNN with jitKC on; the full suite on Windows is phase 10 of
     the longer term.
4. **Install layout.** jitKC's parts sit beside the hip kernel provider and are found as its peers, never
   preloaded: `jitkc-worker` beside the plugin (installed there today), the jitKC client in or beside the
   plugin, the standard library under the install prefix.
   - **Gate:** an installed tree, with no build or source tree and no `LD_LIBRARY_PATH` or `LD_PRELOAD`, compiles
     and runs a JIT kernel.
5. **Hermetic dependencies.** Every build dependency comes from the ROCm SDK or is declared to DevOps: the LLVM
   shared library (`libLLVM.so`, or `LLVM-C.dll` on Windows), `amd_comgr` and `nlohmann_json`. jitKC vendors no
   third-party runtime.
   - **Gate:** TheRock's hermetic build with jitKC on finds every dependency in its own SDK.
6. **Hardening and testing.** Signing of the shipped binaries (the plugin, `jitkc-worker`, the CLI), an ASAN
   lane, test projects arranged as hipDNN's are, and device tests on every architecture the multi-arch build
   targets.
   - **Gate:** the ASAN lane is clean; the signed binaries load; the device tests pass on every target in the
     multi-arch set.
7. **Default on.** jitKC turns on by default, either everywhere or in rocm-libraries builds only.
   - **Gate:** items 1 to 6 are closed for the chosen scope, and the owning teams decide.

## Next: the new convolutions on jitKC

The convolution kernels and their engines land in their own pull request after the MVP; the normalization
kernels and engines in another.

- Each convolution is a `.jitkc` kernel plus descriptor, with only the knobs that change the time.
- `jitkc hipdnn` generates its hipDNN files.
- It is built AOT for the shipped targets, and its DVC objects are removed.
- JIT covers shapes outside the AOT set.
- **Gate:** hipDNN's convolution test bundles pass on the three GPUs; performance is at or above the kernels
  replaced, under hipDNN autotuning; no DVC objects remain for them.

## Longer term

Ordered; each phase starts when the one before it passes its gate, unless noted.

1. **Compiler and standard-library completeness.** Fill each surface for its whole domain instead of on
   demand:
   - compiler defects (unselectable intrinsics, broken casts, missing libcalls, negative-step loops), `switch`,
     flat pointers, runtime vector indexing, the full operation × type matrix;
   - math functions without lowerings, accurate `sin`; missing atomics and scopes, with a warning for
     compare-and-swap expansions;
   - an intrinsic table generated per toolchain by probing every compute intrinsic on every processor; the
     target table as the single source of hardware facts;
   - std breadth: matrix atoms for every admitted instruction, 16- and 64-bit reductions and shuffles, f16,
     bf16 and f64 math; see [standard library design](std-library-design.md).
   - **Gate:** existing kernels keep identical code objects unless a change says otherwise; a clean install
     resolves the standard library with no source tree; std self-tests pass on hardware at both wave sizes.
2. **Trust boundary and API stability.** Budgets kernel code cannot escape, bounded parsers, structured
   diagnostics, a SOVERSION and a written ABI policy.
   - **Gate:** a fuzzing campaign with no findings; the host survives forced worker crashes, hangs and memory
     exhaustion.
3. **Descriptor v1 and the complete single-kernel C API.** Strict, fail-closed descriptors; workspace size and
   preconditions; three-state applicability; variant enumeration; a fusion admission check; interface
   metadata; a converter from v0. See [consumers and the descriptor](consumers-and-descriptor.md).
   - **Gate:** every descriptor converts with identical code objects; a consumer can compile, check and launch
     a kernel without restating its interface.
4. **Generated engine matching (the hipDNN boundary).** Applicability published in hipDNN's expression form,
   one generic engine adapter instead of per-engine packs, kernel chains as engine recipes.
   - **Gate:** a new kernel reaches hipDNN with no C++ change; existing engines keep their test-bundle pass
     counts with their packs removed.
5. **Fusion graphs.** Fusion request v1 (fan-out, fan-in, side outputs, per-node compute types, terminal
   reductions), a pointwise-only kernel, the β = 0 rule. See [fusion design](fusion-design.md). Needs phase 3.
   - **Gate:** hipDNN's pointwise and core-plus-pointwise bundles pass; equivalent graphs share a key; fused
     kernels beat the unfused sequence.
6. **More kernel families.** GEMM (batched, grouped, split-K, stream-K, explicit TF32); convolution in every
   direction, NCHW and NHWC, every target including those without matrix cores; attention, normalization,
   reductions and softmax, resampling, each with independent references.
   - **Gate, per family:** reference-checked on hardware for its target set; at or above the best hipDNN engine
     under autotuning; hipDNN bundles pass.
7. **Low precision, mixture of experts and serving.** fp8, fp6, fp4, MX scales and int4 per the
   [low-precision design](low-precision-design.md); gather and scatter, device-side problem tables; quantization,
   MoE routing and grouped GEMM, serving kernels.
   - **Gate, per family:** bit-exact against the reference (OCP MX, PyTorch semantics); at or above existing
     ROCm kernels on CDNA.
8. **Testing, knowledge base and authoring.** Test tiers, a generic kernel runner and family references
   ([testing strategy](testing-strategy.md)); the profiling runbook and `jitkc-tools profile`
   ([profiling design](profiling-design.md)); a KB drift check in CI.
   - **Gate:** an agent given only the KB writes a correct CDNA kernel and a correct RDNA kernel that meet their
     performance targets.
9. **Python bindings.** A package over the C API, framework operators generated from descriptors, a fast launch
   plan. See [Python interface](python-interface.md).
   - **Gate:** generated operators pass against the framework reference, with launch overhead at or below a
     native framework operator.
10. **Windows.** The compiler, worker and hipDNN integration built and tested on native Windows.
    - **Gate:** the full suite passes on a Windows CI lane with jitKC on.
11. **ROCm-wide integration.** jitKC as an optional ROCm build component; other consumers of the C API, such as
    a tensor-contraction library, with free strides, workspace reporting and the β = 0 rule.
    - **Gate:** the [requirements](requirements.md) are signed off by the owning teams.
12. **A possible product path.** jitKC as a standalone, modular kernel compiler, with hipDNN integration as one
    extension.
    - **Gate:** a decision by the owning teams, taken on the evidence of phases 1 to 11.
