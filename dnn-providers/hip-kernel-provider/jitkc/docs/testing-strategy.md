# Testing strategy

How jitKC and the provider's jitKC engines are tested: the rules every test follows, prerequisites, tiers and
budgets, where each tier runs, and the oracle of each layer. Decisions are in the
[decision registry](decisions.md) (D17, D31-D39, D70); RFC 0029 §5 summarizes this page.
Plans not yet decided (kernel references by family, a conformance suite, the canary lane) are in the
[interim testing notes](wip/testing-strategy.md). Day-to-day mechanics (labels, `jitkc-tools run`, resource budgets,
tolerances) are in [`kb/policy/testing.md`](../kb/policy/testing.md).

**Terms.**

| Term | Meaning |
|---|---|
| HKP | the hip kernel provider, hipDNN's provider plugin that builds jitKC |
| superbuild | the rocm-libraries build of hipDNN with its providers, and its CI workflow (`hipdnn-superbuild-ci.yml`) |
| TheRock | ROCm's build and CI system; it builds HKP for release and runs its installed tests by tier |
| tier | a CTest label that selects tests by cost: `quick`, `standard`, `comprehensive`, `full` (cumulative) |
| prerequisite test | a CTest fixture setup that checks one thing a set of tests needs, and fails with a message naming it |
| oracle | what decides pass or fail: an independent reference, recorded semantics, a property, a mutation or a pseudo-oracle |
| lane | an integration-test run pinned to one engine and one GPU architecture |

**Paths.** Relative to `jitkc/`, except `<hkp>/...` (the provider root) and `.github/...` (the repository root).

## Rules

- **Fail loudly.** A test passes only if it ran its checks and every check held. No log-and-pass, no skip counted as
  a pass, no failure filed as "unsupported" or "declined".
- **Nothing checked is a failure.** Zero cases, kernels, targets or comparisons fails, and every CI `ctest` call
  passes `--no-tests=error`. The checking tools each have a fault-injection test (`jitkc_tool_fault_*`).
- **A missing prerequisite is a failing test, never a missing test.** Every test is registered whether or not
  configure found what it needs. See [Prerequisites](#prerequisites).
- **Skips are enumerated.** See [Allowed skips](#allowed-skips).
- **Every check names its oracle.** A test whose only oracle is the code under test is a change detector and is
  labelled as one.
- **No test inventory.** No list of expected tests is kept; prerequisite tests stop the registered set from
  shrinking silently.
- **Python is allowed at test time**, through the configured interpreter. Never in the compile path.

## Prerequisites

Each prerequisite is one CTest fixture setup (`tools/check_prerequisites.py`, `cmake/JitkcTesting.cmake`). Every test
that needs it declares `FIXTURES_REQUIRED`, so when the prerequisite fails it is reported as not run, which is a
failure, next to one red test that names what is missing.

| Prerequisite test | Fixture | Checks | Required by |
|---|---|---|---|
| `jitkc_prerequisite_python` | `jitkc_python` | Python 3.10+ and the modules the tools import (numpy) | every Python test |
| `jitkc_prerequisite_llvm_tools` | `jitkc_llvm_tools` | `clang` and `llvm-objdump` at the resolved ROCm path, with the executable suffix | tests that read ISA or DWARF |
| `jitkc_prerequisite_worker` | `jitkc_worker` | a compile through `jitkc-worker` | tests that compile |
| `jitkc_prerequisite_hip_runtime` | `jitkc_hip_runtime` | the HIP runtime library loads (on Windows, the DLL of the import library configure found); needs no GPU | `gpu` tests, and the `nogpu` tests that link HIP (`jitkc_gemm_sched_compile_*`) |
| `jitkc_prerequisite_gpu` | `jitkc_gpu` | a usable GPU | `gpu` tests |
| `hkp_jitkc_prerequisite_worker` | `hkp_jitkc_worker` | `jitkc-worker` beside the plugin compiles a kernel | `hkp_jitkc_host_tests`, `hkp_jitkc_device_tests` |
| `hkp_jitkc_prerequisite_gpu` | `hkp_jitkc_gpu` | a usable GPU | `hkp_jitkc_device_tests` |

- Kernel trees get the same prerequisites through `jitkc_kernel_tree_test_environment()`.
- The provider's lanes run generated category suites, which cannot carry fixtures. They set
  `HIPKERNELPROVIDER_JITKC_REQUIRE_JIT=1` instead: a missing or unrunnable worker fails the case that needs it.

## Allowed skips

A test skips only for one of these reasons. It prints the reason and exits 77 (`SKIP_RETURN_CODE`).

| # | Skip | Example |
|---|---|---|
| S1 | The GPU's family does not apply to a family-specific test | a WMMA test on a CDNA GPU; an HKP staged-catalog test in an install that carries none of the catalog's family shards; an unknown target is a failure |
| S2 | A platform stub: the test cannot run on this platform | Linux-only tests on Windows (`jitkc_linux_only_test`) |
| S3 | A named sub-check cannot run here, and the rest of the test passes | `/proc/locks` on Windows; the build-id git case outside a git checkout |

Not skip reasons: no GPU on a GPU lane, a missing tool or Python module, an absent monorepo directory.

## Tiers and budgets

Every budget belongs to HKP as a whole (rocKE, FlyDSL, the kernel ingestor, the MLOps lanes and jitKC).

| Tier | HKP budget | Runs in TheRock |
|---|---|---|
| `quick` | about 5 min | dispatches; the fallback for changes CI cannot map |
| `standard` | about 30 min | every PR and push that touches hipDNN or its providers |
| `comprehensive` | 60 min (RFC 0022) | nightly |
| `full` | none | release only |
| dev-optional | none | never; on demand: torch, the emulator, mutation checks, perf |

- The superbuild applies no tier filter: it runs every tier's tests.
- TheRock also limits each test step to 30 min per shard. Comprehensive on Windows gfx1151 is the tightest: 5-8 min
  of headroom per shard.
- jitKC's own tests count against the superbuild job, not TheRock's tiers: TheRock never builds them.
- jitKC's slices of the HKP budgets are open (D37). The proposal:

| Where | Proposed jitKC slice |
|---|---|
| TheRock quick | at most 5 s (the provider's jitKC host tests) |
| TheRock standard | at most 2 min serial per GPU family |
| TheRock comprehensive | at most 4 min serial per GPU family |
| Superbuild PR step | at most 2 min wall |
| Superbuild nightly step | at most 3 min wall |

**Labels.** Every jitKC test carries `jitkc` and `nogpu` or `gpu`; long tests (over about 30 s) also carry `slow`.
The provider's jitKC tests and lanes carry tier labels. **Not yet built:** tier labels on jitKC's own tests, and the
`jitkc-own` and `jitkc-dev` labels that separate jitKC's tests from the provider's lanes and mark dev-optional ones.
Until then the superbuild selects jitKC's tests by `jitkc` and `nogpu`, and runs `slow` ones nightly.

**Pre-commit hooks.** A hook checks source-only mistakes before a build: stdlib Python, the source only, at most 5 s.
Each hook check also runs as a CTest in `quick`, so a missed hook is still caught. Built: the provider's isolation
check (hook `hip-kernel-provider-jitkc-isolation`, CTest `hkp_jitkc_isolation`). Not yet built: jitKC's own hooks.

## Where tests run

| Environment | jitKC's own tests | Provider jitKC tests and lanes |
|---|---|---|
| Developer box | `ctest -L nogpu`, and `-L '^gpu$'` on the local GPU (`JITKC_TEST_TARGET`) | the provider's tiers |
| Superbuild PR (Linux gfx942 and Windows gfx1151 builds; no GPU) | `-L '^jitkc$' -L '^nogpu$' -LE '^slow$'`, in its own step | the `nogpu` `hkp_jitkc_*` tests in the jitKC step; the provider's category suites and the lanes in the `full` call; `hkp_jitkc_device_tests` (`gpu`) not selected |
| Superbuild nightly | as PR, `slow` included | as PR |
| TheRock (every PR, push and nightly) | not built: jitKC is OFF | not built |
| TheRock dispatch of a jitKC-on test branch (D23) | not built | `hip_kernel_provider_tests` with jitKC's host cases and `jitkc:rmsnorm`'s device suites (`Standard/` prefix, standard tier) |

- GPU tests of jitKC itself run on internal GPUs (gfx942, gfx950, gfx1151), one GPU per run, until a CI GPU lane
  exists (D36).
- **Not yet built:** a CI lane for jitKC's own GPU tests; a packaged C++ smoke for TheRock quick (D39).

## Oracles by layer

| Layer | Oracle |
|---|---|
| jkl | Recorded semantics: the 225-case `tests/jkl/cases/semantics.expected`. Properties: step, memory and depth budgets. Mutation: `tests/jkl/mutation_check.py` (dev-optional). |
| Front end and codegen | Properties: determinism, the ISA side path, budgets, no crash on fuzz and regression inputs. Target facts against LLVM. Device conformance against the CPU. |
| C API | One mutated descriptor per loader rule; input limits; "compile never loads HIP". |
| CLI | The exit code agrees with the JSON result; `enumerate` equals a brute-force walk. |
| Worker | Fault injection; worker output equals in-process output byte for byte; secure-execution reads (`jitkc_worker_secure_env`). |
| std | GPU self-tests against independently derived values; a std change leaves other code objects unchanged. |
| `jitkc-tools run` | CPU f64 numpy references, checked against direct definitions and adjoint identities. |
| Provider adapter and engines | Host cases on jitKC's test kernel `rownorm`; `jitkc:rmsnorm`'s device suite plans and executes graphs against a host reference; lanes run hipDNN bundles, pinned by support claims. |
| KB | Drift checks against the source; content rules. |

**jkl semantics.** `semantics.expected` is the maintained jkl semantics record. A change to it is a language change,
and its commit explains which cases change and why. There is no Lua cross-check, not even as a dev check. Not yet
built: a commit-message check.

**torch references.** torch is a dev opt-in, never a prerequisite of a default tier. **Not yet built:**
- `--check auto` uses the CPU f64 numpy reference only; torch only on an explicit `--check torch`;
- `jitkc_refs_vs_torch`, registered only with `-DJITKC_TEST_TORCH=ON`: it cross-checks every `torch_reference` and
  the convolution references against CPU torch;
- a superbuild job that requires it when `tools/jitkc_run/refs.py` or `ops/*.json` change, and runs it nightly.

**Determinism.** Nondeterminism is a sampling problem: per-process state decides whether it shows.
- Built: `jitkc_determinism` and `jitkc_isa_listing` (`slow`, superbuild nightly).
- Not yet built: a quick determinism-and-listing check on superbuild PRs that touch `jitkc/src`, `jitkc/std`, kernel
  sources or the toolchain pin; a perturbed nightly sweep in the superbuild (16-32 processes per kernel and target,
  varying environment, argv, working directory, `MALLOC_PERTURB_`, thread counts, job order and cache state), capped
  to the superbuild nightly budget, which also runs at each toolchain bump. A failure saves both objects and their
  inputs.

**Cross-platform (N6).** Not yet built: the superbuild compiles the test kernels on Linux and Windows and compares
content keys and bytes.

**KB checks.** Structural rules run in `jitkc_check_kb` for every contributor. Built: machine-local paths. Not yet
built: hostnames against a public allowlist, ticket and job identifiers, unsourced provenance, history phrasing
outside changelogs, evidence labels, orphan pages, index currency. Private names stay in a terms file outside the
repository.

## Open

| Item | Registry |
|---|---|
| jitKC's slices of the HKP budgets, and a fifth Windows gfx1151 comprehensive shard | D37 |
| A packaged C++ smoke for TheRock quick at default-on | D39 |
| A CI GPU lane for jitKC's own GPU tests | D36 |
| A hook that keeps shipped kernels off std direction modules | D38 |
