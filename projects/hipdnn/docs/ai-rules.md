---
alwaysApply: true
---

# AI Rules for hipDNN Project

## Project AI Skills

Reusable AI skills for hipDNN live under `tools/ai/skills/`. The skills below describe what each one does and when to suggest it.

**To use a skill, follow this sequence — do not read `SKILL.md` and execute its steps directly.** That bypasses the install path the skill is meant to be invoked through, and misses the entire point of having skills.

1. **Check whether the skill is loaded in this session.** Look at the available-skills list in the session's system reminder. The skill being present under `tools/ai/skills/` is *not* enough — it's invocable only after it is installed into the active host's skills directory and surfaced in the session's skill list.
2. **If not loaded, ask the user which skill(s) to install and which host/scope.** Use `--codex` for Codex user-global skills (`$CODEX_HOME/skills` when set, otherwise `~/.codex/skills`), `--claude` for Claude user-global skills (`~/.claude/skills`), or `--target <dir>` for an explicit workspace or user scope. Then run one of:
   ```
   python3 tools/ai/install-skills.py --codex <skill-name> [<skill-name> ...]
   python3 tools/ai/install-skills.py --claude <skill-name> [<skill-name> ...]
   python3 tools/ai/install-skills.py --target <target-skills-dir> <skill-name> [<skill-name> ...]
   ```
   Use `python3 tools/ai/install-skills.py --list` to see what's available. If the user names skills, pass them explicitly; if they ask for a full refresh, omit names to install all available skills. The installer copies skills as snapshots, updates stale copies by comparing content hashes, and skips existing symlinks rather than replacing them. After changing committed skill packages, run `python3 tools/ai/validate-skills.py` before offering or installing them.
3. **Invoke via the active host's skill syntax.** In Codex, use `$hipdnn-pr-quality`, `$hipdnn-superbuild`, or the other `$skill-name` form. In Claude, use the slash-command adapters such as `/hipdnn-pr-quality` or `/hipdnn-superbuild`. The new skill may not appear in the session's skill list until the next message — once it does, invoke it normally.

When a user asks for a workflow covered by a project skill, tell them the project has a matching skill and offer to install and invoke it.

- `tools/ai/skills/hipdnn-pr-quality/SKILL.md`
  - Authors, reviews, or pre-merge gates a hipDNN pull request. It is a thin overlay that *tightens* the library-agnostic `rocm-pr-quality` base skill (in `ROCm/TheRock` at `skills/rocm-pr-quality/`) for hipDNN — scope buckets, the Libraries PR Bot title/tracking gate, the hipDNN PR body format, RAII/resource ownership, provider behavior, cuDNN compatibility, FlatBuffers schema compatibility, and ASIC/multi-arch coverage. It refreshes the base from TheRock `main` at user scope on every run, never relaxes a base rule, and never posts to GitHub/Jira without explicit human approval.
  - Suggest this skill when the user asks to draft a PR title/body, review a hipDNN PR or local diff, assess merge-readiness, or pre-merge gate a change. It supersedes the former `pr-summary` and `hipdnn-review` skills.
- `tools/ai/skills/pr-summary/SKILL.md` *(deprecated)*
  - Deprecated stub that redirects to `hipdnn-pr-quality` (author assist). Kept only so the old name still resolves; when invoked it announces its deprecation and defers to the new skill.
- `tools/ai/skills/hipdnn-review/SKILL.md` *(deprecated)*
  - Deprecated stub that redirects to `hipdnn-pr-quality` (review assist). Same behavior: announce deprecation, then defer.
- `tools/ai/skills/hipdnn-deep-review/SKILL.md`
  - Runbook for a multi-agent deep review of a hipDNN or provider PR, branch or commit range: scouts map each affected area, focused reviewer lanes run in parallel, every finding is verified by source proof, reproduction or mutation, and a ledger carries findings across rounds until no blocking or important one stays open. Owns its review policy; the review is advisory and never posts without approval.
  - Suggest this skill when the user asks for a deep, thorough or multi-agent review, or wants to iterate a review until all findings close. Use `hipdnn-pr-quality` for drafting PR text or a single-pass review. Requires subagents and its sibling skills `hipdnn-superbuild`, `hipdnn-superbuild-test` and `hipdnn-ingestor-impact`.
  - Its `IMPACT` lane runs the `hipdnn-ingestor-impact` scripts and turns their rows into review findings.
  - After the user has discussed a round, hand its findings to `hipdnn-review-comments` to turn them into PR comments; that skill's `posted.tsv` lands in the round's `comments/` directory, where the next round links it. To defer out-of-scope, non-blocking findings into the shared knowledge-base intake queue, hand the round to `hipdnn-backlog-intake`.
- `tools/ai/skills/hipdnn-review-comments/SKILL.md`
  - Turns review findings, from a `hipdnn-deep-review` ledger round or a plain findings file, into curated PR comments: items that share a root cause collapse into one comment, every drop gets a distinct reason, usefulness is judged apart from severity, and every claim is fact-checked at the PR head and anchored on a diff line. A mechanical gate checks the drafts. It posts inline comments plus an optional review body only after the user approves the exact text, and never replies to threads.
  - Suggest this skill when the user has discussed review findings and asks for comments to post on a PR. Ledger mode needs the sibling `hipdnn-deep-review` skill.
- `tools/ai/skills/hipdnn-backlog-intake/SKILL.md`
  - Defers out-of-scope, non-blocking `hipdnn-deep-review` findings (`FUTURE WORK` and human-approved `ACCEPTED-RISK` `IMPORTANT` rows; `SUGGESTION`s dropped) into the shared git-backed knowledge base's append-only `deferred-intake/` queue, keeping the main Jira project promote-only, and runs fast pre-flight collision checks before coding. Records `DEFERRED:<ID>` (or `DEFERRED:UNFILED` offline) in `LEDGER.md` without blocking PR merge.
  - Suggest this skill after a deep-review round to capture non-blocking follow-up work, or before editing shared code to check for queued or in-flight stewarded work. Needs the sibling `hipdnn-deep-review` skill.
- `tools/ai/skills/hipdnn-backlog-triage/SKILL.md`
  - Runs the weekly AI-assisted triage over `<KB>/deferred-intake/`: checks every open item against current `develop` and source-PR merge status (`still-present`, `drifted`, `waiting-on-source-PR`, `resolved-on-develop`), flags 30-day expirations and 3x recurring shift-left CI/lint candidates, groups surviving items into small single-risk-tier work blocks (`<=5` items) with plain-English impact summaries, and records human-approved promotions (one clean Jira Story per block) or closures in `deferred-intake/closed/`.
  - Suggest this skill for the weekly 10-minute deferred-backlog triage gate.
- `tools/ai/skills/hipdnn-superbuild/SKILL.md`
  - Builds hipDNN together with one or more providers via the repository-root superbuild presets (`hipdnn-providers`, `miopen-provider`, `hipblaslt-provider`, `hip-kernel-provider`, `hipdnn-samples`, etc.), in a single CMake invocation. On Windows it auto-runs the wheel-based ROCm setup when no SDK path is supplied.
  - Suggest this skill when the user asks to build hipDNN with providers, run a superbuild preset, rebuild after a rebase or merge, or set up a fresh build from the repo root. Prefer it over the standalone build whenever providers are involved.
- `tools/ai/skills/hipdnn-superbuild-test/SKILL.md`
  - Runs tests against an existing superbuild with per-component selection (`hipdnn`, `miopen`, `hipblaslt`, `hip-kernel`, `integration-tests`, or `all`), unit/integration/external-integration scope, optional `--filter=<gtest_pattern>`, `--verbose`, and `--keep-going`. Handles Windows DLL PATH and the `hip-kernel-provider` target naming quirk automatically. To interpret what the cross-provider `hipdnn_integration_tests` suite ran and what its summaries ask for, use it together with `hipdnn-integration-testing`.
  - Suggest this skill when the user asks to run, filter, or triage tests against a superbuild they have already configured. It does not configure or build — pair it with `$hipdnn-superbuild` in Codex or `/hipdnn-superbuild` in Claude first.
- `tools/ai/skills/hipdnn-integration-testing/SKILL.md`
  - Doc-driven guide to `dnn-providers/integration-tests`. It holds no domain knowledge itself. Every invocation loads the human-readable docs in `dnn-providers/integration-tests/docs/` (file formats, running the tests, adding tests, and updating support claims). It loads them from the local checkout, or from GitHub `develop` when there is no local checkout. It then applies them, and after any run it shows the signals that those docs list. To change what the skill knows, edit the docs.
  - Suggest this skill when the user asks how the integration test suite works, runs or triages `hipdnn_integration_tests` (0 tests, all-skip, "did engine X regress", broken claims), or adds bundles, golden data, TOML entries or support claims. Use it together with `hipdnn-superbuild-test` when the user also needs to run something in this workspace.
- `tools/ai/skills/hipdnn-tidy/SKILL.md`
  - Runs clang-tidy on hipDNN after a build, scoped to the translation units affected by changed files. It is faster than building with `ENABLE_CLANG_TIDY=ON`.
  - Suggest this skill when the user asks to run clang-tidy, lint changed files, or check tidy cleanliness before pushing.
- `tools/ai/skills/hipdnn-ingestor-engine/SKILL.md`
  - Creates or extends a hipDNN generic-kernel-ingestor integration: graph and kernel contracts, descriptors, native hooks, packaging, host checks, and device correctness.
  - Suggest this skill when the user asks to add or extend an ingestor-based engine.
- `tools/ai/skills/hipdnn-ingestor-impact/SKILL.md`
  - Reports kernel ingestor changes that break at run time while the build stays green: kernel argument lists out of step with their C++ and test copies (also against the target branch's tip, which catches two PRs that each pass alone), dispatch predicates, descriptors and generic targets, removed Python symbols still read, and which shipped variants' emitted code changed. Reads git objects; its optional emitter runs rocKE on the CPU. Advisory: it never builds, tests or posts.
  - Suggest this skill for a quick answer on a hip-kernel-provider, rocKE or ingestor change without a full review, and before turning the ingestor flags ON by default. Use `hipdnn-deep-review` for a full review; its `IMPACT` lane runs the same scripts.
- `tools/ai/skills/rfc-review/SKILL.md`, with the focused follow-ups `rfc-review-compatibility`, `rfc-review-ops`, and `rfc-review-security`
  - Review a technical RFC or design document and produce a written review report. They are not for implementation PRs.
  - Suggest these skills when the user asks to review an RFC, design doc, ADR, or proposal.
- `tools/ai/skills/rfc-backlog/SKILL.md`
  - Turns an RFC into a backlog of JIRA stories and tasks grounded in the codebase. It creates tickets only after review, unless run as a dry run.
  - Suggest this skill when the user has an approved RFC and wants to plan the implementation as trackable work.
- `tools/ai/skills/hipdnn-trigger-ci/SKILL.md`
  - Dispatches TheRock Multi-Arch CI or the hipDNN superbuild CI on a rocm-libraries branch with chosen GPU families, projects, and test labels, and checks or watches the resulting runs. It always prints a `--dry-run` command first and dispatches only after explicit user approval.
  - Suggest this skill when the user asks to trigger or re-run CI on a branch or PR with specific GPU families or hipDNN/provider test labels, or to check or watch CI status.
- `tools/ai/skills/hipdnn-uhd/SKILL.md`
  - Takes a hipDNN engine through the UHD heuristic lifecycle on the local GPU, one page per stage: readying a new engine, generation (shape set, evaluation slice, collection, stored dataset, training per role), the local data store, judging a model, Stage V validation and installation with `uhd_gen promote` on the user's go-ahead, and triage of failed runs.
  - Suggest this skill when the user asks to generate, train, judge, validate, ship or install heuristics for a hipDNN engine, to manage UHD training data, or to diagnose a UHD run. Pair it with `hipdnn-ingestor-engine` to create an engine.
- `tools/ai/skills/hipdnn-aiter-asm-sdpa-fwd-sync/SKILL.md`
  - Updates the forward and backward ASM kernels of hip-kernel-provider's ASM SDPA engine from an AITER release or commit. It asks which GPU archs and directions to update, plans a tiered diff of AITER's prebuilt ASM objects and CSV tables, applies it with generated provenance (`aiter_pins.json` and per-module `SOURCE.md`), and walks the applicability, build and GPU validation work the diff implies. It ports ASM kernels only, never CK.
  - Suggest this skill when the user asks to update, refresh, bump or check the AITER ASM SDPA forward or backward kernels, to add a GPU arch that AITER ships ASM SDPA kernels for, or to verify the vendored kernels and their provenance.

## Commit & PR Conventions

Commit messages and PR titles follow the rules enforced by the **Libraries PR Bot**, the authoritative gate every PR must clear before it can be reviewed (a [Conventional Commits](https://www.conventionalcommits.org/) title, a tracking reference in the body, an accompanying test for code changes, and more). Don't rely on a copy of those rules here — they change over time, and a duplicate goes stale. Read the bot's live policy and FAQ in the rocm-libraries repo for the current specifics, and use the `hipdnn-pr-quality` skill to draft conforming PR titles and bodies.

## Project Overview & Architecture

hipDNN is a graph-based deep learning library for AMD GPUs with a plugin-based architecture.

### Component Architecture (Do Not Modify Boundaries (linkage))
| Component | Type | Links To | Purpose |
|-----------|------|----------|---------|
| **Backend** (`backend/`) | Shared library (C API) | Data SDK, Plugin SDK, FlatBuffers SDK | Core engine, plugin loading, graph execution |
| **Frontend** (`frontend/`) | Header-only C++ | Backend, Data SDK | User-friendly wrapper around backend C API (uses Data SDK for types/logging, not FlatBuffers). `hipdnn_frontend_dynamic` does not link the backend; it loads it at runtime |
| **Data SDK** (`data_sdk/`) | Header-only | (none) | Shared data types, logging |
| **FlatBuffers SDK** (`flatbuffers_sdk/`) | Header-only | Data SDK, FlatBuffers, nlohmann_json | FlatBuffer schemas, generated headers, JSON helpers |
| **Plugin SDK** (`plugin_sdk/`) | Header-only | Data SDK, FlatBuffers SDK | Interfaces for plugin development |
| **Test SDK** (`test_sdk/`) | Header-only | FlatBuffers SDK, Plugin SDK, Frontend | Shared test utilities |

---

## Building & Testing

### Windows Build Environment

On Windows, run `scripts/windows/wheel_build_setup.ps1` to fetch Quartz-selected ROCm SDK wheels and set up the build environment:

```powershell
.\scripts\windows\wheel_build_setup.ps1                         # Quartz-selected nightly (default)
.\scripts\windows\wheel_build_setup.ps1 -RocmVersion "latest"   # Unvetted newest nightly
.\scripts\windows\wheel_build_setup.ps1 -SHA "<commit-sha>"     # Specific S3 staging build
```

The script creates a Python venv, installs ROCm wheels, initializes the SDK, and prints the CMake variables (`CMAKE_PREFIX_PATH`, `CMAKE_PROGRAM_PATH`) needed for the build.

### Build Approaches

Choose the build approach based on what is being changed:

### 1. hipDNN Only (changes only within `projects/hipdnn/`)

```bash
cd <workspace>/projects/hipdnn
mkdir -p build && cd build
cmake -GNinja ..

ninja              # Build everything
ninja check        # Build and run ALL tests
ninja quick-check  # Build and run the YAML-defined quick category
ninja unit-check   # YAML-defined unit category
ninja integration-check  # YAML-defined integration category
ninja doxygen      # Generate Doxygen docs (output: build/docs/html/)
```

### 2. hipDNN + Providers via Superbuild (recommended when building providers)

Use the superbuild when building hipDNN together with one or more providers. See the Superbuild section of `docs/Building.md` for full details.

```bash
cd <workspace>
cmake --preset <preset-name>
cmake --build build
```

Available presets (from the repository root `CMakePresets.json`):

| Preset | Components Built |
|--------|-----------------|
| `hipdnn` | hipDNN only |
| `hipdnn-providers` | hipDNN + integration tests + miopen-provider + hipblaslt-provider |
| `miopen-provider` | hipDNN + integration tests + miopen-provider |
| `hipblaslt-provider` | hipDNN + integration tests + hipblaslt-provider |
| `hip-kernel-provider` | hipDNN + integration tests + hip-kernel-provider |
| `hipdnn-samples` | hipDNN + integration tests + miopen-provider + hipblaslt-provider + samples |
| `hipdnn-dev-all` | All of the above + hip-kernel-provider + Python bindings |

Or manually specifying components:
```bash
cmake -B build -GNinja -DROCM_LIBS_ENABLE_COMPONENTS="hipdnn;miopen-provider;hipblaslt-provider" .
cmake --build build
```

In the superbuild, targets are prefixed with the project name (e.g., `hipdnn-check`, `hipdnn-quick-check`, `miopen-provider-quick-check`).

### 3. Standalone Provider Build (fallback — provider not in superbuild)

If a provider is not part of the superbuild, build and install hipDNN first, then build the provider with `CMAKE_PREFIX_PATH` pointing to the hipDNN install:

```bash
# Step 1: Build and install hipDNN
cd <workspace>/projects/hipdnn
mkdir -p build && cd build
cmake -GNinja -DCMAKE_INSTALL_PREFIX=<hipdnn-install-path> ..
ninja && ninja install

# Step 2: Build the provider against the hipDNN install
cd <workspace>/dnn-providers/<provider-name>
mkdir -p build && cd build
cmake -GNinja -DCMAKE_PREFIX_PATH=<hipdnn-install-path> ..
ninja
```

### Test Binaries in `build/bin/`
| Binary | Tests | Typical Use |
|--------|-------|-------------|
| `hipdnn_backend_tests` | Backend unit tests | Core backend logic |
| `hipdnn_frontend_tests` | Frontend unit tests | Frontend wrapper logic |
| `hipdnn_data_sdk_tests` | Data SDK unit tests | Data types, utilities |
| `hipdnn_flatbuffers_sdk_tests` | FlatBuffers SDK unit tests | Flatbuffer objects, JSON helpers |
| `hipdnn_plugin_sdk_tests` | Plugin SDK unit tests | Plugin interface utilities |
| `hipdnn_test_sdk_tests` | Test SDK unit tests | Test utility functions |
| `hipdnn_public_backend_tests` | Backend API tests | Public C API black-box tests |
| `hipdnn_public_frontend_tests` | Frontend integration tests | E2E frontend tests |
| `hipdnn_public_frontend_dynamic_load_tests` | Dynamic frontend tests | E2E tests through `hipdnn_frontend_dynamic` |

### Running Specific Tests
Use `--gtest_filter` for fast iteration:
```bash
./build/bin/hipdnn_backend_tests --gtest_filter="TestBackendDescriptor.*"
```

### When Modifying Code
**Only build or run tests if explicitly requested in the user's prompt.** Do not proactively run `ninja`, `ninja check`, or test binaries unless asked.

When requested to build/test:
1. Rebuild with `ninja` (from build directory)
2. Run relevant tests using `--gtest_filter` for fast iteration

---

## C++ Code Style

### Naming Conventions
- CamelCase for class/struct names (e.g., `BatchNormTestCase`, `SimpleTensorBundle`)
- camelCase for functions, variables, and private members (e.g., `setupEnvironment()`, `tensorData`)
- Underscore prefix for private members (e.g., `_handle`, `_testData`)

### File Headers
- Copyright header on all source files: `// Copyright © Advanced Micro Devices, Inc., or its affiliates.` / `// SPDX-License-Identifier:  MIT`
- Files containing code derived from third-party sources add a `// Portions derived from ...` block after the SPDX line, naming the upstream files and their copyright notice and pointing to `frontend/THIRD_PARTY_LICENSES.md`, which records the upstream version and full license text (example: `hipdnn_compatibility/cudnn/cudnn_frontend/graph_helpers.h`)
- `#pragma once` immediately after copyright in header files (.h, .hpp)

### Code Practices
- Use `auto` with casts to avoid type duplication: `auto tensor = static_cast<float*>(data)`
- Use `auto` when initializing variables, unless the type is not obvious
- **Avoid implicit casts** — use explicit `static_cast<>`. The codebase compiles with `-Wconversion` and `-Wsign-conversion`
- Always use braces for if/for/while bodies, even single-line
- Use CMake for managing C/C++ dependencies
- Use Flatbuffers for serialization needs (backend/data_sdk only; frontend uses the backend C API)

### RAII & Resource Management

**All owning raw pointers must be wrapped in RAII (smart pointers) immediately after acquisition.** Never rely on manual `delete` — if an assertion, exception, or early return occurs between allocation and `delete`, the resource leaks. This project runs under AddressSanitizer (ASAN) in CI, and any leak fails the build.

**Common patterns and pitfalls:**

| Pattern | Wrong | Right |
|---------|-------|-------|
| FlatBuffers Graph unpacking (backend/data_sdk) | `auto obj = graph->UnPack();` (raw `GraphT*`) | `auto obj = UnPackGraph(serialized.ptr);` (returns `unique_ptr<GraphT>`) |
| FlatBuffers `UnPack()` (backend/data_sdk) | `auto obj = table->UnPack();` (raw `T*`) | `auto obj = std::unique_ptr<T>(table->UnPack());` |
| `getAttribute()` for tensor arrays | Use raw pointer, forget cleanup | Wrap immediately: `auto owned = std::unique_ptr<HipdnnBackendDescriptor>(rawPtr);` |
| `createDescriptorPtr<T>()` | Store raw pointer | Use `createDescriptor<T>()` which returns `unique_ptr` |

**FlatBuffers `UnPack()` returns owning raw pointers (backend/data_sdk only).** The generated `Graph::UnPack()`, `Node::UnPack()`, etc. all return `T*` allocated with `new`. Prefer the generated helpers like `UnPackGraph()` which return `std::unique_ptr<T>` directly. For types without helpers, wrap manually: `std::unique_ptr<T>(table->UnPack())`.

**`getAttribute()` with `HIPDNN_TYPE_BACKEND_DESCRIPTOR` allocates new descriptors.** The C API packs shared descriptors into fresh `HipdnnBackendDescriptor*` via `packDescriptor()`. Ownership transfers to the caller — wrap in `std::unique_ptr<HipdnnBackendDescriptor>` immediately after retrieval.

### Testing
- Use Google Test (gtest) framework for all C/C++ tests
- Never generate a `main()` function in test files — gtest provides its own
- Use TEST(), TEST_F(), TEST_P(), or TYPED_TEST() macros as appropriate
- **Prefer TYPED_TEST for multi-datatype tests** — when testing across float, half, bfloat16, use TYPED_TEST instead of duplicating test code

#### Test Suite Naming

Rules apply to the TestSuite name (first param of `TEST` / `TEST_F` / `TEST_P`). TestCase (second param) should be PascalCase.

**Composition (left → right):**

1. Required `Test` (unit tests) or `Integration` (integration tests) prefix, always first
2. Optional `Gpu` immediately after `Test`/`Integration` if the test needs GPU support
3. Core Feature / Subject under test (PascalCase, no underscores)
4. Optional Datatype token: `Bfp16`, `Fp16`, `Fp32`

Omit any optional position that does not apply.

**Unit tests**: Mirror the class under test — `TestMyClass` or `TestGpuMyClass` if GPU is required.

**Valid examples:**
```
IntegrationGpuConvolutionPlannerNchwFp32   TestGpuActivationKernelNchwFp32
TestGpuExecutionPlanBuilderFp32            IntegrationGraphFusion
TestConvolutionHeuristicsFp32              TestConvolutionHeuristics
```

#### Choosing Between TYPED_TEST and TEST_P

| Scenario | Approach |
|----------|----------|
| Single type, no params | `TEST()` / `TEST_F()` |
| Single type, with params | `TEST_P()` |
| Multi-type, no params | `TYPED_TEST` |
| Multi-type, with params | `TEST_P` + multi-declarations |

**Key Principle:** Prefer `TEST_P` over `TYPED_TEST` when both type variation and parameterized cases are needed. `TYPED_TEST` and `TEST_P` don't mix well together.

**Multi-declarations**: Use explicit type aliases (`using ConvTestFp32 = ConvTest<float>`) with separate `TEST_P` and `INSTANTIATE_TEST_SUITE_P` per type. Prefer this over macros for debuggability.

**TypePair pattern**: For testing type combinations (e.g., input + compute type), define a `TypePair<T1, T2>` struct with `InputType`/`ComputeType` aliases and use with `TYPED_TEST_SUITE`.

---

## Conditional Guidelines

When modifying public API headers (under `backend/include/`, `frontend/include/hipdnn_frontend/`, `plugin_sdk/include/`), add Doxygen comments (`/** @brief ... */` for classes/functions/files, `///<` for enum values) to any new or changed public API. Exclude `detail/` subdirectories and generated files. For full style details, see `docs/doxygen-guidelines.md`.
