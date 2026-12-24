# Lane: author testing (`AUTH`)

Compare what the author tested against what the change requires. The first pass runs beside
`RUN` and needs nothing from it. The follow-up `AUTH-f1` reads the `AUTH` and `RUN`
reports after `RUN` returns and does only *Reconcile with `RUN`*.

## Method

1. **Claimed.** Extract every claim from the PR description. For a testing claim record command, suite, architecture, OS,
   configuration and result; flag claims with no command or arch. Whenever the PR description quotes a literal CLI smoke command
   with an observed exit code or output (such as a file size or summary line), record that exact command and claimed result as
   `pending RUN` for `AUTH-f1`. Confirm a claim from CI or the author's own log; report each claim neither confirms as a finding
   or as `pending RUN` for `AUTH-f1`; list each confirmed one under **Checked, no finding** with its evidence.
2. **Executed in CI.** For every check run at `$HEAD` that executes tests, record suite, arch, OS, and executed and skipped counts:
   `gh api --paginate "repos/<owner>/<repo>/commits/$HEAD/check-runs" --jq '.check_runs[] | [.name,.conclusion,.html_url] | @tsv'`;
   the run id is the `/runs/<id>/` segment of a check's `html_url`. Save each log, never print it:
   `mkdir -p "$EVIDENCE/r<N>/lanes/AUTH-evidence"; gh run view <id> -R <owner>/<repo> --log > "$EVIDENCE/r<N>/lanes/AUTH-evidence/run-<id>.log"`, then `"$GREP"` the file. With no PR or no checks, record "no CI"; absent CI is a finding only
   where step 3 requires an executed run. Sources:
   - `.github/workflows/component-ci-hipdnn-superbuild.yml` (via `component-ci.yml` on PRs touching `projects/hipdnn/**` or `dnn-providers/**`): ctest and pytest on one
     Linux and one Windows target. `GPU_TARGET` selects only the build target. The runners (`azure-*-scale-rocm`) have shown no GPU
     (`no ROCm-capable device is detected`), and ctest reports a self-skipping gtest as Passed. Credit an architecture only with a
     device line in the log or per-test output that is not `[  SKIPPED ]`.
   - `.github/workflows/component-ci-hipdnn-superbuild.yml`, job `HipDNN Linux L1 Census`: the host census of shipped heuristic models.
     Credit it only within the PR CI coverage that [build-validate.md](build-validate.md) *Shipped heuristic models* states.
   - `.github/workflows/therock-multi-arch-ci.yml`: read the setup job's `tests disabled (...)` lines; count a family only from
     executed test counts ([../policy.md](../policy.md) *Review rules*, green is not coverage).
     With no executed multi-arch run at `$HEAD` (a draft PR without `ci:run-on-draft` gets none), `AUTH` does not infer tested
     families from the workflow's family list (`linux_amdgpu_families`, `windows_amdgpu_families`): the workflow builds families
     PR CI does not test. For each family step 3 requires, it states whether PR CI tests that family: apply
     [therock.md](therock.md) section 2 **Families** to the pinned TheRock files fetched under *Red flags* and to the `$HEAD`
     caller workflow. A family answer that depends on an override `AUTH` cannot resolve from those files, or on a file the fetch
     reported `UNVERIFIED`, is `UNVERIFIED` (as in [therock.md](therock.md) **Tier**); with no `amdgpu_family_matrix.py` the
     supported families are `UNVERIFIED` too, and with no pin every family answer is. For a family PR CI does not test, it names
     the opt-in labels ([therock.md](therock.md) section 2 **Families**) or the off-CI run that would cover it. A skipped test job
     counts as not run.
     A required family with no executed run is a missing pair ([../policy.md](../policy.md) *Review rules*); a planned run is
     the step that closes it (*Red flags*), not coverage.
3. **Required.** Classify the diff: arch-independent → standard PR CI; behavior-shifting → multi-arch; arch-scoped → exactly
   those archs; support-surface expanding → every supported family. Take arch scope from the code (gfx names in paths,
   descriptors, kernel tables, `#if` guards, CMake arch lists). Do not over-escalate: tooling- or docs-only changes need only the
   author's run of that tooling. hipDNN adds:
   - Provider op or support-surface change under `dnn-providers/**` → full multi-arch sweep, or only the op's archs.
   - Newly enabled integration suite → every supported family, not the routine-CI subset.
4. **Compare.** Every required (arch, suite) pair needs a claimed or CI execution; report each missing pair. Reconcile against
   the PR body's `## ASIC Coverage` (or `## Device / Architecture Coverage`) section: report it missing or narrower than step 3.
   Green is not coverage for omitted census entries either. For each touched arch, compare the entries the author's census log
   shows with the entries that arch registers. `AUTH` runs no build, so read the registration from the CMake sources: the
   `hkp_register_census_tests` calls in `dnn-providers/hip-kernel-provider/src/tests/CMakeLists.txt` (their `SUITES`, their
   `ARCHES` and the `if()` around each), with entry names from `_hkp_add_census_entry` in
   `dnn-providers/hip-kernel-provider/descriptor-packaging/cmake/HkpPackaging.cmake`. A run that omits a registered entry is no
   evidence for it.
5. **M4, M5 and PR bot.** Resolve every tracker key and link in the description (`gh issue view`, `gh pr view`, HTTP HEAD). Read
   the `therock-pr-bot` check result and the policy under `tools/libraries_pr_bot/` at `$HEAD`. Give the M-lines in the
   format of [../findings.md](../findings.md) *Lane report* (`M4: ...`, `M5: ...`) and `PR bot: pass|fail|absent <rule>`. With no
   PR, `M4: N/A (no PR)` and `M5: N/A (no PR)`, each noting that it is settled at PR time; the PR bot line is `absent`.

**Capture evidence.** A CI or author log of a capture run is credited for a first-execute case only when it shows the
capture mode (Global, ThreadLocal or Relaxed) and whether the captured `execute()` was the plan's first execute. A warm-only
log (a capture after an eager run of the same plan, or one that does not show which) counts as warm coverage only, and a log
without the capture mode credits no mode. A log credits the restored-plan case only when it shows the plan was restored from
serialized data; a log of a freshly built plan credits none ([../policy.md](../policy.md) *Review rules*;
[test-breadth.md](test-breadth.md) *Execution state*).

## Reconcile with `RUN` (`AUTH-f1`)

Compare each `pending RUN` claim with the matching `RUN` suite row (selected, passed, skipped, failed, engine) and each literal
CLI smoke command with `RUN`'s verbatim execution result (exit code and output/size). Report any claim `RUN` contradicts or
could not execute (`process` at `IMPORTANT`). Standing check: every consumer in **Consumers** ([orient.md](orient.md); `CONTEXT.md`) needs an
executed test, from CI or `RUN`; report each one with none. Credit each flag `RUN` enabled (its `Flag:` lines under **Coverage**) against the
change's **Options and guards**: a changed file whose flag no run enabled is unexercised, at the tier [../policy.md](../policy.md)
*Review rules* gives it.

## Red flags

- Touched paths for several architectures, tested only one: `test-gap` IMPORTANT, listing each architecture in the step-3 required
  set that went untested.
- An author census log that omits registered census entries for a touched arch (for example only the `ServesStamped*` cases of
  `TestFlydslSdpaBwdPacks`, without `TestShippedEnginePredictors` and the `*ModelBinding` suites): one `test-gap` IMPORTANT per
  arch, listing each omitted entry. This is the only finding a filtered author log produces; `RUN` files a `process` finding
  only for an arch whose census it neither ran nor credited from PR CI ([build-validate.md](build-validate.md) *Shipped
  heuristic models*).
- Testing section absent, or "tested locally" without a command: `process` finding (IMPORTANT).
- Checklist items marked passed with no log or CI run: `process` finding (IMPORTANT).
- Results from a head other than `$HEAD` when the delta touches the tested code: `process` finding (IMPORTANT).
- Performance claims without method, baseline and hardware: `process` finding (SUGGESTION).

Close each gap with the suite, arch and run that covers it. For a family PR CI does not test, that is a `workflow_dispatch` of
`therock-multi-arch-ci.yml` (inputs `linux_amdgpu_families` and `pr_labels`, e.g. `test:hipdnn,test_filter:quick`; a
`test_filter:<tier>` label sets the tier, otherwise see [therock.md](therock.md) **Tier**; check the tests carry it) or the PR labels `ci:<family>` and `ci:test:<family>`, not a PR rerun. Take supported families from TheRock's
`build_tools/github_actions/amdgpu_family_matrix.py` at the pin, not the workflow's default build list; step 2 also reads
`build_tools/github_actions/configure_multi_arch_ci.py` (family overrides) and `build_tools/github_actions/fetch_test_configurations.py`
(each job's `exclude_family`) at the same pin. Fetch them without cloning TheRock (`AUTH` must not clone it), then `"$GREP"`
the saved files. A missing pin or a failed fetch prints an `UNVERIFIED:` line and the lane goes on (step 2):

```bash
. ./env.sh
ref=$(git -C "$CLONE" show "$HEAD:.github/actions/ci-env/action.yml" | "$GREP" -A2 'therock-ref:' | "$GREP" -oE '[0-9a-f]{40}' | head -n1)
if [ ${#ref} -ne 40 ]; then
  echo "UNVERIFIED: cannot read therock-ref at HEAD; no TheRock file fetched" >&2
else
  mkdir -p "$EVIDENCE/r<N>/lanes/AUTH-evidence"
  for f in amdgpu_family_matrix.py configure_multi_arch_ci.py fetch_test_configurations.py; do
    out="$EVIDENCE/r<N>/lanes/AUTH-evidence/$f"
    gh api "repos/ROCm/TheRock/contents/build_tools/github_actions/$f?ref=$ref" --jq .content | base64 -d > "$out"
    [ -s "$out" ] || { rm -f "$out"; echo "UNVERIFIED: cannot fetch $f at TheRock $ref" >&2; }
  done
fi
```
