# CI Behavior Manipulation

rocm-libraries runs TheRock CI through
[`therock-multi-arch-ci.yml`](../.github/workflows/therock-multi-arch-ci.yml),
which calls TheRock's reusable multi-arch workflows. The labels and
`workflow_dispatch` inputs that control a run are therefore interpreted by
TheRock, and are documented there:

**[TheRock: CI Behavior Manipulation](https://github.com/ROCm/TheRock/blob/main/docs/development/ci_behavior_manipulation.md)**

That page is the authority for `ci:skip`, `ci:run-all-archs`, `ci:asan`,
`ci:gfx...`, `test:<project>`, `test_filter:<level>` and the rest, except
where the note below says otherwise. Keep it as
the single source of truth rather than restating the list here, which is how
this page went stale before.

Two rows below differ from TheRock's page, which still describes the behavior
of older TheRock commits: `test:<project>` adds to a scoped run rather than
limiting it, and `ci:host-asan` runs through this repo's
`therock-multi-arch-ci-asan.yml`. Both rows were checked against TheRock
`751be1d` (18 December 2026); drop this note once TheRock's page describes the
same behavior.

## rocm-libraries specifics

- `ci:native-linux-packages` opts a pull request into native Linux package
  builds. This label is read by `therock-multi-arch-ci.yml` in this repo, not
  by TheRock, and is spelled differently from TheRock's own
  `ci:build-native-linux`.
- Changed projects and the resulting test set are resolved by TheRock's
  [`configure_multi_arch_ci.py`](https://github.com/ROCm/TheRock/blob/main/build_tools/github_actions/configure_multi_arch_ci.py)
  against this repo's [`repos-config.json`](../.github/repos-config.json).
  Paths listed in [`skip-ci-config.toml`](../.github/skip-ci-config.toml) do
  not trigger a build.
- The scheduled nightly run is
  [TheRock Multi-Arch Nightly CI](https://github.com/ROCm/rocm-libraries/actions/workflows/therock-multi-arch-ci-nightly.yml);
  ASAN coverage runs in `therock-multi-arch-ci-asan*.yml`. On pull requests,
  `therock-multi-arch-ci-asan.yml` runs only with the `ci:host-asan` label. It
  builds host-ASAN for gfx90a and tests it, with no `ci:gfx90a` label needed. A
  `ci:gfx<family>` label builds another family without testing it. Full ASAN runs
  in the nightly and in a manual dispatch of that workflow with
  `build_variant=asan`.
- Python package, PyTorch, JAX and native Linux package builds are off by
  default on pull requests and pushes, and are enabled through
  [workflow dispatch](https://github.com/ROCm/rocm-libraries/actions/workflows/therock-multi-arch-ci.yml)
  inputs.

## Coming from math-ci

The math-ci (Jenkins) controls you may know have these TheRock CI
equivalents. See the TheRock page above for what each label does, except for
the two rows noted at the top of this page.

| math-ci | TheRock CI | Notes |
|---|---|---|
| `project: <name>` to test another library on a PR | Nothing to add | A PR tests the projects it changes and their direct consumers. On a scoped run, `test:<project>` adds the named project's tests to that scope. On an unscoped run, where `projects_to_test` is `*`, the `test:<project>` labels are the whole selection. `ci:no-downstream-test` skips the consumers. math-ci ran downstream libraries only after merge. |
| `ci:extended` | `test_filter:comprehensive` | The level applies to every project in the run, including direct consumers; `test:<project>` adds a project and does not narrow the run. Each library's test categories file sets what a level runs. For rocBLAS, `comprehensive` runs the `*nightly*` tests that `extended` ran. |
| `ci:smoke` | `test_filter:quick` | rocFFT and hipFFT run `--smoketest` at the `quick` level. |
| `ci:multi-gpu` | `test_filter:comprehensive` on a PR that changes rocFFT or hipFFT | Multi-GPU test jobs exist for rocFFT and hipFFT only, and run only at the `comprehensive` and `full` test levels, on gfx94X and gfx950. At those levels they run without `ci:run-multi-gpu`, and at lower levels that label does not add them. |
| (none) | `ci:host-asan` | Opts a pull request into `therock-multi-arch-ci-asan.yml`, which builds the changed projects with host-only ASAN (not GPU kernels). gfx90a is built and tested on every such pull request, with no `ci:gfx90a` label. Any other `ci:gfx<family>` label adds that family to the build without testing it. On a scoped run, `test:<project>` adds that project's tests; on an unscoped run the labels are the whole selection. ASAN builds are much slower, and not every component supports ASAN yet, so expect failures unrelated to your change. |
| (none) | `ci:asan` | Full ASAN, instrumenting host and device code (the `asan` build variant). It runs in the nightly, as `asan-debug` (with debug info), and in a manual dispatch of `therock-multi-arch-ci-asan.yml` with `build_variant=asan`. On a pull request, use `ci:host-asan` instead. |

A pull request that changes a library runs the `standard` test level, and the
nightly run uses `comprehensive`. Not every project has a `test:<project>`
label yet; for example, rocRAND, hipRAND, hipTensor, rocWMMA, rocALUTION and
TensileLite do not.

Pull request tests run on Linux gfx94X and Windows gfx110X by default. A pull
request that changes hipBLASLt or hipSPARSELt also tests on gfx950; this is a
temporary trial, see `therock-multi-arch-ci.yml`. Use these labels to test
other families:

| Label | Effect |
|---|---|
| `ci:gfx<family>` | Builds and tests the family. |
| `ci:build:gfx<family>` | Builds the family without testing it. |
| `ci:test:gfx<family>` | Tests a family that is already built. gfx950 and gfx90a are always built here, so `ci:test:gfx950` or `ci:test:gfx90a` is enough for them. |

math-ci jobs not listed here, such as `ci:weekly` and `ci:debug`, have no
TheRock CI equivalent yet.
